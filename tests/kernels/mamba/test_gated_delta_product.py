# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused recurrent gated delta product kernel (decode and speculative
verification)."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip(reason="Triton kernels require CUDA.", allow_module_level=True)

from vllm.model_executor.layers.layernorm import RMSNormGated  # noqa: E402
from vllm.model_executor.layers.mamba.ops.gated_delta_product import (  # noqa: E402
    fused_recurrent_gated_delta_product,
    gated_group_rms_norm,
)
from vllm.third_party.flash_linear_attention.ops import (  # noqa: E402
    chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import (  # noqa: E402
    l2norm_fwd,
)
from vllm.third_party.flash_linear_attention.ops.utils import (  # noqa: E402
    FLA_CHUNK_SIZE,
)

# Dory2.0 4B shapes at TP 2: value heads, key groups, state (key) dim, value dim.
HV, H, K, V = 48, 4, 64, 32
NUM_SLOTS = 32


def reference(
    conv_out, b, a, A_log, dt_bias, ssm_state, m, indices, cu_seqlens, num_accepted
):
    """fp32 PyTorch version of the kernel contract (mutates ``ssm_state``)."""
    T = conv_out.shape[0]
    x = conv_out.float()
    values = x[:, : m * HV * V].view(T, m, HV, V)
    keys = x[:, m * HV * V : m * HV * V + m * H * K].view(T, m, H, K)
    query = x[:, m * HV * V + m * H * K :].view(T, H, K)
    keys = keys.repeat_interleave(HV // H, dim=2)
    query = query.repeat_interleave(HV // H, dim=1)
    keys = keys / torch.sqrt((keys * keys).sum(-1, keepdim=True) + 1e-6)
    query = query / torch.sqrt((query * query).sum(-1, keepdim=True) + 1e-6) * K**-0.5
    beta = torch.sigmoid(b.float()).view(T, m, HV)
    g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    out = torch.zeros(T, HV, V, dtype=conv_out.dtype, device=conv_out.device)
    starts = torch.arange(T + 1) if cu_seqlens is None else cu_seqlens.long().cpu()
    idx = indices.unsqueeze(1) if indices.ndim == 1 else indices
    for n in range(starts.shape[0] - 1):
        bos, eos = int(starts[n]), int(starts[n + 1])
        col = 0 if num_accepted is None else int(num_accepted[n]) - 1
        initial = int(idx[n, col])
        if eos == bos or initial <= 0:
            continue
        h = ssm_state[initial].float().clone()
        for t in range(bos, eos):
            h = h * torch.exp(g[t])[:, None, None]
            for s in range(m):
                k = keys[t, s]
                v = (values[t, s] - (h * k[:, None, :]).sum(-1)) * beta[t, s][:, None]
                h = h + v[:, :, None] * k[:, None, :]
            out[t] = (h * query[t][:, None, :]).sum(-1).to(out.dtype)
            final = int(idx[n, t - bos])
            if final > 0:
                ssm_state[final] = h.to(ssm_state.dtype)
    return out


def make_inputs(T, m, dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0, dt=dtype):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dt)

    conv_out = randn(T, m * HV * V + (m + 1) * H * K)
    b = randn(T, m * HV)
    a = randn(T, HV)
    A_log = randn(HV, scale=0.5, dt=torch.float32)
    dt_bias = randn(HV, scale=0.5, dt=torch.float32)
    ssm_state = randn(NUM_SLOTS, HV, V, K, scale=0.1)
    return conv_out, b, a, A_log, dt_bias, ssm_state


def run_kernel(conv_out, b, a, A_log, dt_bias, ssm_state, m, indices, cu, accepted):
    out = torch.zeros(conv_out.shape[0], HV, V, dtype=conv_out.dtype, device="cuda")
    fused_recurrent_gated_delta_product(
        conv_out,
        b,
        a,
        A_log,
        dt_bias,
        ssm_state,
        out,
        num_householder=m,
        num_groups=H,
        num_heads=HV,
        state_dim=K,
        head_dim=V,
        ssm_state_indices=indices,
        cu_seqlens=cu,
        num_accepted_tokens=accepted,
    )
    return out


def assert_close(actual, expected, dtype):
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("m", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_decode_matches_reference(m, dtype):
    """One token per request, one state slot each; slot 0 is the null slot."""
    T = 7
    inputs = make_inputs(T, m, dtype)
    indices = torch.tensor([3, 9, 0, 12, 5, 20, 31], dtype=torch.int32, device="cuda")
    state_ref = inputs[-1].clone()
    expected = reference(*inputs[:-1], state_ref, m, indices, None, None)
    state = inputs[-1].clone()
    out = run_kernel(*inputs[:-1], state, m, indices, None, None)
    assert_close(out, expected, dtype)
    assert out[2].abs().max() == 0  # null slot: zero output row
    assert_close(state, state_ref, dtype)


@pytest.mark.parametrize("m", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_spec_verify_matches_reference(m, dtype):
    """Variable-length requests on ``1 + num_spec`` slots, starting from the slot of
    their last accepted token; one request with a null initial slot, plus padding
    rows past the last request (CUDA graph padding) that must stay untouched."""
    num_spec = 3
    lens = [4, 2, 4, 1]
    T = sum(lens) + 3
    inputs = make_inputs(T, m, dtype, seed=1)
    cu = torch.tensor([0, 4, 6, 10, 11], dtype=torch.int32, device="cuda")
    slots = torch.arange(1, 1 + 4 * (num_spec + 1), dtype=torch.int32, device="cuda")
    slots = slots.view(4, num_spec + 1).contiguous()
    slots[3, 0] = 0
    accepted = torch.tensor([1, 3, 4, 1], dtype=torch.int32, device="cuda")
    state_ref = inputs[-1].clone()
    expected = reference(*inputs[:-1], state_ref, m, slots, cu, accepted)
    state = inputs[-1].clone()
    out = run_kernel(*inputs[:-1], state, m, slots, cu, accepted)
    assert_close(out, expected, dtype)
    assert out[10:].abs().max() == 0
    assert_close(state, state_ref, dtype)


@pytest.mark.parametrize("m", [1, 3])
def test_decode_chain_matches_chunked_prefill(m):
    """Token-by-token decode on a state slot reproduces the chunked gated delta rule run
    over the virtual sequence (``m`` steps per token), as used for prefill."""
    T, dtype = 37, torch.bfloat16
    conv_out, b, a, A_log, dt_bias, ssm_state = make_inputs(T, m, dtype, seed=2)

    # Chunked kernel over the virtual sequence, from the state in slot 4.
    pieces = conv_out.split([HV * V] * m + [H * K] * (m + 1), dim=-1)
    value = torch.stack([p.view(T, HV, V) for p in pieces[:m]], dim=1)
    key = torch.stack([p.view(T, H, K) for p in pieces[m : 2 * m]], dim=1)
    key = key.repeat_interleave(HV // H, dim=2)
    query = pieces[-1].reshape(T, H, K).repeat_interleave(HV // H, dim=1)
    key = l2norm_fwd(key.reshape(T * m, HV, K).contiguous())
    query = l2norm_fwd(query.contiguous())
    virtual_query = query.new_zeros(T, m, HV, K)
    virtual_query[:, -1] = query
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
    virtual_g = g.new_zeros(T, m, HV)
    virtual_g[:, 0] = g
    beta = torch.sigmoid(b.view(T, m, HV))
    cu = torch.tensor([0, T * m], dtype=torch.int32, device="cuda")
    chunk_out, final_state = chunk_gated_delta_rule(
        virtual_query.reshape(1, T * m, HV, K),
        key.unsqueeze(0),
        value.reshape(1, T * m, HV, V).contiguous(),
        virtual_g.reshape(1, T * m, HV),
        beta.reshape(1, T * m, HV).contiguous(),
        initial_state=ssm_state[4:5].contiguous(),
        output_final_state=True,
        cu_seqlens=cu,
        chunk_indices=prepare_chunk_indices(cu, FLA_CHUNK_SIZE),
        chunk_offsets=prepare_chunk_offsets(cu, FLA_CHUNK_SIZE),
    )
    expected = chunk_out.view(T, m, HV, V)[:, -1]

    state = ssm_state.clone()
    indices = torch.tensor([4], dtype=torch.int32, device="cuda")
    out = torch.cat(
        [
            run_kernel(
                conv_out[t : t + 1],
                b[t : t + 1],
                a[t : t + 1],
                A_log,
                dt_bias,
                state,
                m,
                indices,
                None,
                None,
            )
            for t in range(T)
        ]
    )
    assert_close(out, expected, dtype)
    assert_close(state[4], final_state[0].to(dtype), dtype)


@pytest.mark.parametrize("num_rows", [1, 64, 3000])
@pytest.mark.parametrize("group_size", [384, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gated_group_rms_norm(num_rows, group_size, dtype):
    """Matches RMSNormGated's native math (norm_before_gate=False), with the gate read
    as a column slice of a wider projection."""
    dim, eps = 3072, 1e-5
    gen = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(num_rows, dim, generator=gen, device="cuda").to(dtype)
    projection = torch.randn(num_rows, dim + 1000, generator=gen, device="cuda")
    z = projection.to(dtype)[:, 500 : 500 + dim]
    weight = (1 + 0.1 * torch.randn(dim, generator=gen, device="cuda")).to(dtype)
    expected = RMSNormGated.forward_static(
        x,
        z,
        weight,
        eps,
        dtype,
        group_size=group_size,
        norm_before_gate=False,
        activation="silu",
    )
    out = torch.empty_like(z)
    gated_group_rms_norm(x, z, weight, out, eps, group_size)
    assert out.is_contiguous()
    assert_close(out, expected, dtype)


def test_chunked_prefill_splits_large_batches(monkeypatch):
    """A prefill batch with more sequences than the kernels' grid allows runs in groups of
    sequences and gives the same outputs and final states as one call."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.gdn import gated_delta_product as gdp_layer

    m, dtype = 3, torch.bfloat16
    lengths = [5, 1, 9, 3, 1, 7, 2]
    T = sum(lengths)
    gen = torch.Generator(device="cuda").manual_seed(5)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen, dtype=dtype)

    q = randn(1, T * m, HV, K)
    k = l2norm_fwd(randn(1, T * m, HV, K))
    v = randn(1, T * m, HV, V)
    g = -torch.rand(1, T * m, HV, device="cuda", generator=gen)
    beta = torch.rand(1, T * m, HV, device="cuda", generator=gen, dtype=dtype)
    init = torch.randn(len(lengths), HV, V, K, device="cuda", generator=gen)
    query_start = torch.tensor(
        [0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device="cuda"
    )
    layer = SimpleNamespace(num_householder=m)
    whole_out, whole_final = gdp_layer.GatedDeltaProductAttention._chunked_prefill(
        layer, q, k, v, g, beta, init.clone(), query_start
    )
    monkeypatch.setattr(gdp_layer, "_GRID_AXIS_LIMIT", 3 * HV)  # 3 sequences per group
    split_out, split_final = gdp_layer.GatedDeltaProductAttention._chunked_prefill(
        layer, q, k, v, g, beta, init.clone(), query_start
    )
    torch.testing.assert_close(split_out, whole_out)
    torch.testing.assert_close(split_final, whole_final)
