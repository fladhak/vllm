# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated delta product (GDP) linear attention.

A gated delta product layer applies ``m = linear_num_householder`` delta-rule updates
per token: token ``t`` carries ``m`` key/value pairs and ``m`` write strengths ``beta``;
the state decays once (on the first update) and is read once, by the query, after the
last update. This is exactly a gated delta *rule* over a virtual sequence with ``m``
steps per token, which is how it runs here: on vLLM's gated delta rule kernels, with
zero decay on steps ``1..m-1`` and the query placed on step ``m-1``.

A layer can own several independent recurrent states (``cache_prefixes``), for models
that run the same weights more than once per token (looped models): one
``GatedDeltaProductCache`` per extra state registers it with the cache manager, and
``forward`` selects the state by index.
"""

import functools
import inspect
import math
import os
import weakref
from dataclasses import dataclass, replace

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import (
    MambaBase,
    get_mamba_prefill_checkpoint_alignment,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_mixer2 import mamba_v2_sharded_weight_loader
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d_prefill import (
    causal_conv1d_prefill,
)
from vllm.model_executor.layers.mamba.ops.gated_delta_product import (
    fused_recurrent_gated_delta_product,
    gated_group_rms_norm,
)
from vllm.model_executor.layers.mamba.ops.gdp_chunk_prefill import (
    gdp_chunk_prefill,
)
from vllm.model_executor.layers.mamba.ops.gdp_chunk_prefill import (
    supports as gdp_chunk_prefill_supports,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import chunk_fwd_o
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

logger = init_logger(__name__)


def _set_weight_loader(weight: torch.Tensor, loader) -> None:
    if hasattr(weight, "weight_loader"):
        delattr(weight, "weight_loader")
    set_weight_attrs(weight, {"weight_loader": loader})


# CUDA limits grid axes 1 and 2 to this many blocks.
_GRID_AXIS_LIMIT = 65535


def virtual_cu_seqlens(query_start_loc: torch.Tensor, m: int) -> torch.Tensor:
    """Real-token cumulative lengths -> cumulative lengths of the virtual sequence (m
    steps per token) the chunked kernel runs on.
    """
    return (query_start_loc * m).to(torch.int32)


# Prefill kernels: "fla" (default; vLLM's FLA gated delta rule kernels on the virtual
# sequence) or "gdp_attn" (the GDP forward and causal conv of the external gdp_attn
# package, SM100 only, which must be importable; it is not part of vLLM: per-token
# inputs, in-kernel L2 norm and gate, states and checkpoints read and written in the
# cache in place).
GDP_PREFILL_BACKEND_ENV = "VLLM_GDP_PREFILL_BACKEND"
# "0": run the decode rows of batches with prefills through the prefill kernels too.
GDP_SPLIT_MIXED_ENV = "VLLM_GDP_SPLIT_MIXED"
# "0": keep the FLA kernels behind the eager input preparation and vLLM's host-metadata
# conv. The default runs the same chunked gated delta rule on the layer's own Triton
# kernels (ops/gdp_chunk_prefill.py; needs key dim <= 64 and value dim <= 32).
GDP_FLA_FAST_ENV = "VLLM_GDP_FLA_FAST"

# gdp_attn per-sequence state plans of the latest prefill batches, shared by the layers
# whose metadata holds the same tensors: [(key tensors, plan)].
_gdp_plan_cache: list[tuple] = []
_GDP_PLAN_CACHE_SIZE = 8

# Virtual-sequence chunk metadata of the latest prefill batches, shared by every layer
# of a forward (each layer has its own metadata object, built from the same query
# starts): [(query starts on the host, m, device, (cu_seqlens, chunk_indices,
# chunk_offsets))], keyed by value.
_virtual_chunk_metadata_cache: list[tuple] = []
_VIRTUAL_CHUNK_METADATA_CACHE_SIZE = 4


def virtual_chunk_metadata(
    query_start_cpu: torch.Tensor | None, device: torch.device, m: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(cu_seqlens, chunk_indices, chunk_offsets) of a prefill batch's virtual
    sequences, built once per batch from the host copy of the query starts (no
    device-to-host sync) and reused by every layer. None without the host copy.
    """
    if query_start_cpu is None:
        return None
    for cached_query_start, cached_m, cached_device, cached in reversed(
        _virtual_chunk_metadata_cache
    ):
        if (
            cached_m == m
            and cached_device == device
            and torch.equal(cached_query_start, query_start_cpu)
        ):
            return cached
    cu_seqlens_cpu = virtual_cu_seqlens(query_start_cpu, m)
    result = (
        async_tensor_h2d(cu_seqlens_cpu, device=device),
        async_tensor_h2d(
            prepare_chunk_indices(cu_seqlens_cpu, FLA_CHUNK_SIZE), device=device
        ),
        async_tensor_h2d(
            prepare_chunk_offsets(cu_seqlens_cpu, FLA_CHUNK_SIZE), device=device
        ),
    )
    _virtual_chunk_metadata_cache.append((query_start_cpu.clone(), m, device, result))
    del _virtual_chunk_metadata_cache[:-_VIRTUAL_CHUNK_METADATA_CACHE_SIZE]
    return result


def chunk_gated_delta_rule_with_states(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``chunk_gated_delta_rule`` (same kernels, same arguments, final state on) that
    also returns ``h``, the state at the start of every chunk: ``[1, chunks, heads,
    head_v_dim, head_k_dim]`` in the dtype of ``k``, chunk ``chunk_offsets[i] + j``
    being sequence ``i``'s ``j``-th.
    """
    q, k, v, g, beta, initial_state = (
        x.contiguous() for x in (q, k, v, g, beta, initial_state)
    )
    g = chunk_local_cumsum(
        g, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype
    )
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=k.shape[-1] ** -0.5,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return o.to(q.dtype), final_state, h


@dataclass
class PrefillRows:
    """The rows of a non-speculative batch that run the chunked prefill kernels.

    In a batch with prefills, decode rows come first; they run the recurrent decode
    kernel (as in decode-only batches), so the prefill kernels only see the prefill
    rows: ``first`` rows and ``first_token`` tokens are skipped.
    """

    first: int
    first_token: int
    query_start: torch.Tensor  # [rows + 1], from 0
    query_start_cpu: torch.Tensor | None
    state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    checkpoint: MambaPrefillCheckpointMetadata | None
    # Identity key of the batch's rows, for caches built once per batch.
    key: tuple


def prefill_rows(metadata: GDNAttentionMetadata, split_decodes: bool) -> PrefillRows:
    """The prefill rows of a non-speculative batch with prefills: all rows, or (with
    ``split_decodes`` and decode rows present) the rows after the decodes."""
    query_start_cpu = metadata.non_spec_query_start_loc_cpu
    checkpoint = metadata.checkpoint
    num_decodes = metadata.num_decodes
    if (
        split_decodes
        and num_decodes > 0
        and metadata.spec_sequence_masks is None
        and metadata.prefill_query_start_loc is not None
    ):
        if query_start_cpu is not None:
            query_start_cpu = (
                query_start_cpu[num_decodes:] - query_start_cpu[num_decodes]
            )
        if checkpoint is not None:
            checkpoint = replace(
                checkpoint,
                checkpoint_offsets=checkpoint.checkpoint_offsets[num_decodes:],
                state_indices=checkpoint.state_indices[num_decodes:],
                offsets=None
                if checkpoint.offsets is None
                else checkpoint.offsets[num_decodes:],
                query_lens=None
                if checkpoint.query_lens is None
                else checkpoint.query_lens[num_decodes:],
                request_rows=None
                if checkpoint.request_rows is None
                else checkpoint.request_rows[num_decodes:],
                block_cols=None
                if checkpoint.block_cols is None
                else checkpoint.block_cols[num_decodes:],
            )
        return PrefillRows(
            first=num_decodes,
            first_token=metadata.num_decode_tokens,
            query_start=metadata.prefill_query_start_loc,
            query_start_cpu=query_start_cpu,
            state_indices=metadata.prefill_state_indices,
            has_initial_state=metadata.prefill_has_initial_state,
            checkpoint=checkpoint,
            key=(
                metadata.prefill_query_start_loc,
                metadata.prefill_state_indices,
                metadata.prefill_has_initial_state,
                metadata.checkpoint,
            ),
        )
    return PrefillRows(
        first=0,
        first_token=0,
        query_start=metadata.non_spec_query_start_loc,
        query_start_cpu=query_start_cpu,
        state_indices=metadata.non_spec_state_indices_tensor,
        has_initial_state=metadata.has_initial_state,
        checkpoint=checkpoint,
        key=(
            metadata.non_spec_query_start_loc,
            metadata.non_spec_state_indices_tensor,
            metadata.has_initial_state,
            metadata.checkpoint,
        ),
    )


class GatedDeltaProductCache(nn.Module, MambaBase):
    """An additional recurrent state of a ``GatedDeltaProductAttention`` layer.

    Registers itself under its own layer name so the cache manager allocates a state for
    it, and runs the owning layer's core on that state. Holds no weights.
    """

    def __init__(self, owner: "GatedDeltaProductAttention", prefix: str) -> None:
        super().__init__()
        object.__setattr__(self, "_owner_ref", weakref.ref(owner))
        self.prefix = prefix
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def owner(self) -> "GatedDeltaProductAttention":
        owner = self._owner_ref()
        if owner is None:
            raise RuntimeError(f"{self.prefix}: the owning layer was released")
        return owner

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return self.owner.mamba_type

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self.owner.get_state_dtype()

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.owner.get_state_shape()

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return self.owner.get_prefill_checkpoint_alignment()

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        return self.owner.get_kv_cache_spec(vllm_config)

    def _forward_core(self, **kwargs) -> None:
        self.owner._forward_core_on(self, **kwargs)


@PluggableLayer.register("gated_delta_product_attention")
class GatedDeltaProductAttention(GatedDeltaNetAttention):
    """Gated delta product linear attention on vLLM's gated delta rule kernels.

    Projections (one sharded GEMM): ``z`` (output gate), ``m`` value copies, ``m`` key
    copies, the query, ``m`` write strengths ``b`` and the decay input ``a``. ``v/k/q``
    pass a causal convolution; keys and query are L2-normalized; ``beta = sigmoid(b)``,
    ``g = -exp(A_log) * softplus(a + dt_bias)``; the output passes a gated RMSNorm
    (grouped by key group) and the output projection.

    Args:
        config: Model config with ``linear_*`` fields, ``hidden_size`` and
        ``rms_norm_eps``. vllm_config: vLLM config. prefix: Module prefix (weight
        names). cache_prefixes: Layer names of the layer's recurrent states (default:
        ``[prefix]``).

    """

    def get_state_shape(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return MambaStateShapeCalculator.gated_delta_product_state_shape(
            self.tp_size,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self.num_householder,
            self.conv_kernel_size,
            self.num_spec,
        )

    def __init__(
        self,
        config,
        vllm_config: VllmConfig,
        prefix: str = "",
        cache_prefixes: list[str] | None = None,
    ) -> None:
        cache_prefixes = list(cache_prefixes) if cache_prefixes else [prefix]
        super().__init__(config, vllm_config, prefix=cache_prefixes[0])
        if self.quant_config is not None:
            raise NotImplementedError(
                "Quantized gated delta product layers are not supported."
            )
        self.activation = "silu"  # convolution activation
        self.cache_prefixes = cache_prefixes
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_v_dim = config.linear_value_head_dim
        self.head_k_dim = config.linear_key_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = m = config.linear_num_householder
        if self.num_v_heads % self.tp_size or self.num_k_heads % self.tp_size:
            raise ValueError(
                f"linear_num_value_heads={self.num_v_heads} and "
                f"linear_num_key_heads={self.num_k_heads} must be divisible by "
                f"tensor parallel size {self.tp_size}"
            )
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.conv_dim = m * self.value_dim + (m + 1) * self.key_dim
        self.local_v_heads = self.num_v_heads // self.tp_size
        self.local_k_heads = self.num_k_heads // self.tp_size
        self.local_value_dim = self.value_dim // self.tp_size
        self.local_key_dim = self.key_dim // self.tp_size

        # Output sections: z, v_0..v_{m-1}, k_0..k_{m-1}, q, b_0..b_{m-1}, a.
        self.in_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [self.value_dim] * (m + 1)
            + [self.key_dim] * (m + 1)
            + [self.num_v_heads] * (m + 1),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.in_proj",
        )
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_kernel_size,
            output_size=self.conv_dim,
            bias=False,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        # Channels v_0..v_{m-1}, k_0..k_{m-1}, q, each sharded by heads / key groups.
        _set_weight_loader(
            self.conv1d.weight,
            mamba_v2_sharded_weight_loader(
                [(self.value_dim, 0, False)] * m + [(self.key_dim, 0, False)] * (m + 1),
                self.tp_size,
                self.tp_rank,
            ),
        )
        self.dt_bias = nn.Parameter(torch.ones(self.local_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        self.norm = RMSNormGated(
            self.local_value_dim,
            eps=config.rms_norm_eps,
            group_size=self.value_dim // self.num_k_heads,
            norm_before_gate=False,
            activation="silu",
            device=current_platform.current_device(),
        )
        _set_weight_loader(self.norm.weight, sharded_weight_loader(0))
        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=None,
            prefix=f"{prefix}.out_proj",
        )

        compilation_config = get_current_vllm_config().compilation_config
        if self.prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.prefix}")
        compilation_config.static_forward_context[self.prefix] = self
        self.extra_caches = nn.ModuleList(
            [GatedDeltaProductCache(self, p) for p in self.cache_prefixes[1:]]
        )
        self._prefill_kernels_warmed_up = False
        self.vllm_config = vllm_config
        # Decode rows of batches with prefills run the recurrent decode kernel.
        self.split_mixed_batches = os.environ.get(GDP_SPLIT_MIXED_ENV, "1") == "1"
        self.prefill_backend = os.environ.get(GDP_PREFILL_BACKEND_ENV, "fla")
        if self.prefill_backend not in ("fla", "gdp_attn"):
            raise ValueError(
                f"{GDP_PREFILL_BACKEND_ENV}={self.prefill_backend!r}: expected "
                "'fla' or 'gdp_attn'"
            )
        if self.prefill_backend == "gdp_attn":
            self._bind_gdp_attn(vllm_config)
        # The chunked gated delta rule on the layer's own kernels.
        self.fla_fast = (
            self.prefill_backend == "fla"
            and os.environ.get(GDP_FLA_FAST_ENV, "1") == "1"
            and gdp_chunk_prefill_supports(m, self.head_k_dim, self.head_v_dim)
        )
        # The device-only conv keeps the plain (width - 1) conv window; speculative
        # decoding widens the conv state by the draft length, so it keeps vLLM's conv.
        spec = vllm_config.speculative_config
        self.fla_fast_conv = (
            self.fla_fast
            and self.conv_kernel_size == 4
            and not (spec and spec.num_speculative_tokens)
        )
        # In align mode, prefills export the states at prefix-cache boundaries from
        # inside the prefill kernel (FLA: its chunk-start states), so the scheduler
        # need not end a prefill chunk at the last boundary. Checkpoints fall on chunk
        # starts: token offsets that are multiples of
        # FLA_CHUNK_SIZE / gcd(FLA_CHUNK_SIZE, m). FLA keeps the chunk-start states in
        # the activation dtype, so it exports them only into a state cache of that
        # dtype; gdp_attn writes any state dtype.
        self._checkpoint_alignment: int | None = None
        if vllm_config.cache_config.mamba_cache_mode == "align" and (
            self.prefill_backend == "gdp_attn"
            or self.get_state_dtype()[1] == vllm_config.model_config.dtype
        ):
            self._checkpoint_alignment = FLA_CHUNK_SIZE // math.gcd(FLA_CHUNK_SIZE, m)
            self._checkpoint_exporter = MambaPrefillCheckpointExporter(
                state_len=self.conv_kernel_size - 1
            )

    def _bind_gdp_attn(self, vllm_config: VllmConfig) -> None:
        """Bind the entry points of the external gdp_attn package."""
        try:
            from gdp_attn.conv import gdp_conv_prefill
            from gdp_attn.prefill import gdp_gate_params, gdp_prefill, gdp_prefill_plan
        except ImportError as e:
            raise ImportError(
                f"{GDP_PREFILL_BACKEND_ENV}=gdp_attn needs the gdp_attn package on the "
                "Python path, with gdp_attn.prefill.{gdp_prefill, gdp_prefill_plan, "
                "gdp_gate_params} and gdp_attn.conv.gdp_conv_prefill"
            ) from e
        if "balanced" not in inspect.signature(gdp_prefill_plan).parameters:
            raise ImportError(
                f"{GDP_PREFILL_BACKEND_ENV}=gdp_attn: this gdp_attn is too old "
                "(gdp_prefill_plan has no balanced work order)"
            )
        self._gdp_prefill = gdp_prefill
        self._gdp_prefill_plan = gdp_prefill_plan
        self._gdp_gate_params_fn = gdp_gate_params
        self._gdp_gate_params: torch.Tensor | None = None
        self._gdp_gate_version: tuple[int, int] | None = None
        # The device-only conv (conv state and checkpoint windows in place, gate and
        # beta in the same launch) keeps the plain (width - 1) conv window; speculative
        # decoding widens the conv state by the draft length, so it keeps vLLM's conv.
        spec = vllm_config.speculative_config
        self._gdp_conv_prefill = (
            None if spec and spec.num_speculative_tokens else gdp_conv_prefill
        )

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return self._checkpoint_alignment

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        if not self._exports_checkpoints or not isinstance(spec, MambaSpec):
            return spec
        return replace(
            spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=get_mamba_prefill_checkpoint_grid(vllm_config),
        )

    @functools.cached_property
    def _exports_checkpoints(self) -> bool:
        # Known only once every layer is built: if any Mamba layer cannot export
        # checkpoints, the scheduler splits prefills instead.
        return (
            self._checkpoint_alignment is not None
            and get_mamba_prefill_checkpoint_alignment(self.vllm_config) is not None
        )

    def add_cache(self, prefix: str) -> int:
        """Add a recurrent state registered under ``prefix``; returns its index."""
        self.extra_caches.append(GatedDeltaProductCache(self, prefix))
        self.cache_prefixes.append(prefix)
        return len(self.cache_prefixes) - 1

    def load_in_proj_weight(self, role: str, loaded_weight: torch.Tensor) -> None:
        """Load one per-role projection (``z``, ``v``, ``k``, ``q``, ``b`` or ``a``)
        into the merged input projection. ``v``, ``k`` and ``b`` hold their ``m`` copies
        stacked.
        """
        m = self.num_householder
        first_shard = {
            "z": 0,
            "v": 1,
            "k": m + 1,
            "q": 2 * m + 1,
            "b": 2 * m + 2,
            "a": 3 * m + 2,
        }
        pieces = loaded_weight.chunk(m) if role in ("v", "k", "b") else (loaded_weight,)
        loader = self.in_proj.weight.weight_loader
        for i, piece in enumerate(pieces):
            loader(self.in_proj.weight, piece, first_shard[role] + i)

    def forward(
        self, hidden_states: torch.Tensor, cache_index: int = 0
    ) -> torch.Tensor:
        """Run the layer on its recurrent state ``cache_index``."""
        num_tokens = hidden_states.shape[0]
        m = self.num_householder
        projected, _ = self.in_proj(hidden_states)
        conv_end = (
            self.local_value_dim
            + m * self.local_value_dim
            + (m + 1) * self.local_key_dim
        )
        z = projected[:, : self.local_value_dim]
        mixed_qkv = projected[:, self.local_value_dim : conv_end]
        b = projected[:, conv_end : conv_end + m * self.local_v_heads]
        a = projected[:, conv_end + m * self.local_v_heads :]
        core_attn_out = torch.zeros(
            num_tokens,
            self.local_v_heads,
            self.head_v_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops.vllm.gated_delta_product_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            _encode_layer_name(self.cache_prefixes[cache_index]),
        )
        # One fused kernel (opaque to the compiler) for the gated group norm: compiled
        # natively, some instances got a reduction layout with too few programs.
        normed = torch.empty_like(z)
        torch.ops.vllm.gated_delta_product_gated_norm(
            core_attn_out.view(num_tokens, self.local_value_dim),
            z,
            self.norm.weight,
            normed,
            self.norm.eps,
            self.norm.group_size,
        )
        output, _ = self.out_proj(normed)
        return output

    # ------------------------------------------------------------------ core

    def _forward_core(self, **kwargs) -> None:
        self._forward_core_on(self, **kwargs)

    def _forward_core_on(
        self,
        cache_layer: MambaBase,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        """Convolution and gated delta product on the recurrent state of
        ``cache_layer``."""
        attn_metadata: AttentionMetadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            # Profile run: tune the prefill kernels while memory is still free.
            self._warmup_prefill_kernels(mixed_qkv.dtype, mixed_qkv.device)
            return
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata.get(cache_layer.prefix)
        if metadata is None:
            # Dummy runs skip mamba-family metadata.
            return
        assert isinstance(metadata, GDNAttentionMetadata)
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return
        mixed_qkv, b, a = mixed_qkv[:num_tokens], b[:num_tokens], a[:num_tokens]
        conv_state = (
            cache_layer.kv_cache[0]
            if is_conv_state_dim_first()
            else cache_layer.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = cache_layer.kv_cache[1]
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        spec_masks = metadata.spec_sequence_masks
        has_non_spec = metadata.num_prefills > 0 or metadata.num_decodes > 0
        if spec_masks is None:
            spec, non_spec = None, (mixed_qkv, b, a)
        elif not has_non_spec:
            spec, non_spec = (mixed_qkv, b, a), None
        else:
            spec_index, non_spec_index = (
                metadata.spec_token_indx,
                metadata.non_spec_token_indx,
            )
            spec = tuple(x.index_select(0, spec_index) for x in (mixed_qkv, b, a))
            non_spec = tuple(
                x.index_select(0, non_spec_index) for x in (mixed_qkv, b, a)
            )

        # Unless both parts are present, the decode kernels write straight into the
        # output rows (zero-initialized by forward(); rows they skip stay zero).
        direct = (
            None
            if (spec is not None and non_spec is not None)
            else core_attn_out[:num_tokens]
        )
        out_spec = (
            self._forward_spec(
                metadata, *spec, conv_state, ssm_state, conv_weights, direct
            )
            if spec is not None
            else None
        )
        out_non_spec = (
            self._forward_non_spec(
                metadata, *non_spec, conv_state, ssm_state, conv_weights, direct
            )
            if non_spec is not None and has_non_spec
            else None
        )
        if out_spec is not None and out_non_spec is not None:
            merged = out_spec.new_empty(num_tokens, self.local_v_heads, self.head_v_dim)
            merged.index_copy_(0, metadata.spec_token_indx, out_spec)
            merged.index_copy_(0, metadata.non_spec_token_indx, out_non_spec)
            core_attn_out[:num_tokens] = merged
        elif out_spec is not None:
            core_attn_out[:num_tokens] = out_spec
        elif out_non_spec is not None:
            core_attn_out[:num_tokens] = out_non_spec

    def _virtual_inputs(
        self, conv_out: torch.Tensor, b: torch.Tensor, a: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """(q, k, v, g, beta) of the virtual gated delta rule sequence, ``m`` steps per
        token. Query and key keep their ``groups`` heads: the chunked kernels share each
        group across its ``heads // groups`` value heads (grouped value attention), so
        they are not repeated per value head."""
        num_tokens = conv_out.shape[0]
        m = self.num_householder
        heads, groups = self.local_v_heads, self.local_k_heads
        pieces = conv_out.split(
            [self.local_value_dim] * m + [self.local_key_dim] * (m + 1), dim=-1
        )
        value = torch.stack(
            [p.view(num_tokens, heads, self.head_v_dim) for p in pieces[:m]], dim=1
        ).reshape(num_tokens * m, heads, self.head_v_dim)
        key = torch.stack(
            [p.view(num_tokens, groups, self.head_k_dim) for p in pieces[m : 2 * m]],
            dim=1,
        ).reshape(num_tokens * m, groups, self.head_k_dim)
        query = pieces[-1].reshape(num_tokens, groups, self.head_k_dim)
        key = l2norm_fwd(key)
        query = l2norm_fwd(query.contiguous())
        # The query reads the state after the token's last step; the decay acts on its
        # first.
        virtual_query = query.new_zeros(num_tokens, m, groups, self.head_k_dim)
        virtual_query[:, -1] = query
        g = -self.A_log.float().exp() * nn.functional.softplus(
            a.float() + self.dt_bias.float()
        )
        virtual_g = g.new_zeros(num_tokens, m, heads)
        virtual_g[:, 0] = g
        beta = torch.sigmoid(b.view(num_tokens, m, heads))
        return (
            virtual_query.reshape(1, num_tokens * m, groups, self.head_k_dim),
            key.unsqueeze(0),
            value.unsqueeze(0).contiguous(),
            virtual_g.reshape(1, num_tokens * m, heads),
            beta.reshape(1, num_tokens * m, heads).contiguous(),
        )

    def _chunked_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor,
        query_start: torch.Tensor,
        chunk_metadata: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        checkpoint_offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The chunked gated delta rule over the virtual sequences of a prefill batch.

        The chunked kernels launch one block per (sequence, value head) on a grid axis
        limited to 65535 blocks, so a batch with more sequences than
        ``65535 // value_heads`` runs in groups of sequences (each group is a contiguous
        slice of the virtual tokens; inputs are ``[1, virtual tokens, heads, ...]``).
        ``chunk_metadata`` (see ``virtual_chunk_metadata``) is the whole batch's, used
        when it runs in one group.

        With ``checkpoint_offsets`` (each sequence's checkpoint offset in real tokens,
        0 for none; a multiple of ``get_prefill_checkpoint_alignment()``), also
        returns each sequence's state after that many tokens (``[sequences, heads,
        head_v_dim, head_k_dim]``; rows without a checkpoint hold an unused state).
        """
        m = self.num_householder
        num_seqs = query_start.shape[0] - 1
        # The grid axis is (sequence, value head); q/k carry only the key groups.
        max_seqs = _GRID_AXIS_LIMIT // v.shape[-2]

        def run(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            real_cu_seqlens,
            chunk_metadata=None,
            offsets=None,
        ):
            if chunk_metadata is None:
                cu_seqlens = virtual_cu_seqlens(real_cu_seqlens, m)
                chunk_metadata = (
                    cu_seqlens,
                    prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE),
                    prepare_chunk_offsets(cu_seqlens, FLA_CHUNK_SIZE),
                )
            cu_seqlens, chunk_indices, chunk_offsets = chunk_metadata
            if offsets is None:
                return (
                    *chunk_gated_delta_rule(
                        q=q,
                        k=k,
                        v=v,
                        g=g,
                        beta=beta,
                        initial_state=initial_state,
                        output_final_state=True,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        chunk_offsets=chunk_offsets,
                    ),
                    None,
                )
            out, final, h = chunk_gated_delta_rule_with_states(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
            )
            # The state after `offset` real tokens starts virtual chunk
            # offset * m / FLA_CHUNK_SIZE. Rows without a checkpoint (offset 0; empty
            # padding rows start past the last chunk) read some valid chunk instead.
            chunks = chunk_offsets[:-1] + offsets * m // FLA_CHUNK_SIZE
            chunks = chunks.clamp(max=h.shape[1] - 1)
            return out, final, h[0].index_select(0, chunks)

        if num_seqs <= max_seqs:
            return run(
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                query_start,
                chunk_metadata,
                checkpoint_offsets,
            )
        bounds = query_start.tolist()
        outs, finals, states = [], [], []
        for s0 in range(0, num_seqs, max_seqs):
            s1 = min(s0 + max_seqs, num_seqs)
            t0, t1 = bounds[s0] * m, bounds[s1] * m
            out, final, state = run(
                q[:, t0:t1],
                k[:, t0:t1],
                v[:, t0:t1],
                g[:, t0:t1],
                beta[:, t0:t1],
                initial_state[s0:s1],
                query_start[s0 : s1 + 1] - bounds[s0],
                offsets=None
                if checkpoint_offsets is None
                else checkpoint_offsets[s0:s1],
            )
            outs.append(out)
            finals.append(final)
            states.append(state)
        return (
            torch.cat(outs, dim=1),
            torch.cat(finals),
            None if checkpoint_offsets is None else torch.cat(states),
        )

    def _fla_prefill(
        self,
        rows: PrefillRows,
        mixed_qkv: torch.Tensor,
        conv_out: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill on vLLM's FLA gated delta rule kernels over the virtual sequence.
        Returns the per-token outputs."""
        m = self.num_householder
        q, k, v, g, beta = self._virtual_inputs(conv_out, b, a)
        initial_state = ssm_state[rows.state_indices].contiguous()
        # A broadcast mask, unlike boolean indexing, needs no device-to-host sync.
        initial_state.masked_fill_(~rows.has_initial_state.view(-1, 1, 1, 1), 0)
        checkpoint = rows.checkpoint
        out, final_state, checkpoint_states = self._chunked_prefill(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            rows.query_start,
            virtual_chunk_metadata(rows.query_start_cpu, rows.query_start.device, m),
            checkpoint.checkpoint_offsets if checkpoint is not None else None,
        )
        ssm_state[rows.state_indices] = final_state.to(ssm_state.dtype)
        if checkpoint is not None:
            self._export_checkpoints(
                checkpoint,
                mixed_qkv,
                rows.query_start,
                checkpoint_states,
                conv_state,
                ssm_state,
            )
        return self._token_outputs(out, conv_out.shape[0])

    def _fla_fast_prefill(
        self,
        rows: PrefillRows,
        mixed_qkv: torch.Tensor,
        conv_out: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Prefill on ``gdp_chunk_prefill``: states read from and written to
        ``ssm_state`` in place, recurrent checkpoints included, the per-token outputs
        straight into ``out``."""
        m = self.num_householder
        checkpoint = rows.checkpoint
        gdp_chunk_prefill(
            conv_out,
            b,
            a,
            self.A_log,
            self.dt_bias,
            ssm_state,
            rows.query_start,
            rows.state_indices,
            rows.has_initial_state,
            num_householder=m,
            num_heads=self.local_v_heads,
            num_groups=self.local_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            chunk_metadata=virtual_chunk_metadata(
                rows.query_start_cpu, rows.query_start.device, m
            ),
            checkpoint_offsets=None
            if checkpoint is None
            else checkpoint.checkpoint_offsets,
            checkpoint_indices=None if checkpoint is None else checkpoint.state_indices,
            out=out,
        )
        if checkpoint is not None and not self.fla_fast_conv:
            # The recurrent part was stored by the kernel; vLLM's conv leaves the
            # checkpoint conv windows to the exporter.
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=mixed_qkv,
                conv_state=conv_state,
                cu_seqlens=rows.query_start,
            )

    def _fla_fast_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """A batch with prefills on the fast FLA path: the conv over all rows, the
        recurrent decode kernel for the decode rows, ``gdp_chunk_prefill`` for the
        prefill rows; all outputs written in place into ``out`` (returns None) or into
        a new tensor (returned)."""
        num_tokens = mixed_qkv.shape[0]
        state_indices = metadata.non_spec_state_indices_tensor
        query_start = metadata.non_spec_query_start_loc
        if self.fla_fast_conv:
            # No contiguous copy of the input and no host-built metadata.
            checkpoint = metadata.checkpoint
            conv_out = causal_conv1d_prefill(
                mixed_qkv,
                conv_weights,
                conv_state,
                query_start,
                state_indices,
                metadata.has_initial_state,
                checkpoint_offsets=None
                if checkpoint is None
                else checkpoint.checkpoint_offsets,
                checkpoint_indices=None
                if checkpoint is None
                else checkpoint.state_indices,
            )
        else:
            conv_out = causal_conv1d_fn(
                mixed_qkv.contiguous().transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start,
                metadata=metadata,
            ).transpose(0, 1)
            if conv_out.stride(-1) != 1:
                conv_out = conv_out.contiguous()
        dst = out
        if dst is None:
            # Zero-initialized: the decode kernel skips rows on the null block.
            dst = conv_out.new_zeros(num_tokens, self.local_v_heads, self.head_v_dim)
        rows = prefill_rows(metadata, self.split_mixed_batches)
        t = rows.first_token
        if rows.first > 0:
            self._decode(
                conv_out[:t],
                b[:t],
                a[:t],
                ssm_state,
                dst[:t],
                state_indices[: rows.first],
            )
        self._fla_fast_prefill(
            rows,
            mixed_qkv[t:],
            conv_out[t:],
            b[t:],
            a[t:],
            conv_state,
            ssm_state,
            dst[t:num_tokens],
        )
        return None if out is not None else dst

    def _gdp_attn_prefill(
        self,
        rows: PrefillRows,
        mixed_qkv: torch.Tensor,
        conv_out: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill on the gdp_attn GDP forward: per-token inputs (the kernel runs the
        ``m`` steps of each token), in-kernel L2 norm of keys and query, states read
        from and written to ``ssm_state`` in place, recurrent checkpoints included.
        Returns the per-token outputs."""
        m = self.num_householder
        num_tokens = conv_out.shape[0]
        query_start = rows.query_start
        if conv_out.stride(-1) != 1:
            conv_out = conv_out.contiguous()
        value_end = m * self.local_value_dim
        key_end = value_end + m * self.local_key_dim
        # Raw a / b: the gate and beta are computed from them inside the kernel.
        out, _, _ = self._gdp_prefill(
            conv_out[:, key_end:],
            conv_out[:, value_end:key_end],
            conv_out[:, :value_end],
            a,
            b,
            query_start,
            num_householder=m,
            num_value_heads=self.local_v_heads,
            num_key_heads=self.local_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            l2norm=True,
            ssm_cache=ssm_state,
            plan=self._gdp_plan(rows, balanced=True),
            gate_params=self._gate_params(),
        )
        checkpoint = rows.checkpoint
        if checkpoint is not None:
            # The recurrent part was stored by the kernel; store the conv windows.
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=mixed_qkv,
                conv_state=conv_state,
                cu_seqlens=query_start,
            )
        return out.view(num_tokens, self.local_v_heads, self.head_v_dim)

    def _gate_params(self) -> torch.Tensor:
        """gdp_attn's fp32 [2, heads] gate parameters, rebuilt when A_log / dt_bias
        change in place (e.g. weight updates)."""
        version = (self.A_log._version, self.dt_bias._version)
        if self._gdp_gate_params is None or self._gdp_gate_version != version:
            self._gdp_gate_params = self._gdp_gate_params_fn(self.A_log, self.dt_bias)
            self._gdp_gate_version = version
        return self._gdp_gate_params

    def _gdp_attn_fused_prefill(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        conv_weights: torch.Tensor,
    ) -> torch.Tensor:
        """A batch with prefills on gdp_attn's device-only kernels: one causal conv
        over all non-spec rows (conv state and checkpoint conv windows in place, gate
        and beta in the same launch), the recurrent decode kernel for decode rows, the
        GDP prefill kernel for the prefill rows. Returns the per-token outputs."""
        m = self.num_householder
        all_rows = prefill_rows(metadata, False)
        conv_out, gate, beta = self._gdp_conv_prefill(
            mixed_qkv,
            conv_weights,
            conv_state,
            all_rows.query_start,
            self._gdp_plan(all_rows),
            a=a,
            b=b,
            gate_params=self._gate_params(),
        )
        rows = prefill_rows(metadata, self.split_mixed_batches)
        t = rows.first_token
        decode_out = None
        if rows.first > 0:
            decode_out = self._decode(
                conv_out[:t],
                b[:t],
                a[:t],
                ssm_state,
                None,
                metadata.non_spec_state_indices_tensor[: rows.first],
            )
        value_end = m * self.local_value_dim
        key_end = value_end + m * self.local_key_dim
        out, _, _ = self._gdp_prefill(
            conv_out[t:, key_end:],
            conv_out[t:, value_end:key_end],
            conv_out[t:, :value_end],
            gate[t:],
            beta[t:],
            rows.query_start,
            num_householder=m,
            num_value_heads=self.local_v_heads,
            num_key_heads=self.local_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            l2norm=True,
            ssm_cache=ssm_state,
            plan=self._gdp_plan(rows, balanced=True),
        )
        prefill_out = out.view(-1, self.local_v_heads, self.head_v_dim)
        if decode_out is None:
            return prefill_out
        return torch.cat((decode_out, prefill_out))

    def _gdp_plan(self, rows: PrefillRows, balanced: bool = False) -> torch.Tensor:
        """The gdp_attn per-sequence state plan of a prefill batch, built once per
        batch: keyed by the identity of the metadata tensors it is built from (held by
        the cache, so a later batch cannot reuse their identities)."""
        checkpoint = rows.checkpoint
        key = (*rows.key, balanced)
        for cached_key, plan in reversed(_gdp_plan_cache):
            if all(x is y for x, y in zip(cached_key, key)):
                return plan
        plan = self._gdp_prefill_plan(
            rows.query_start,
            state_indices=rows.state_indices,
            has_initial_state=rows.has_initial_state,
            checkpoint_slots=None if checkpoint is None else checkpoint.state_indices,
            checkpoint_offsets=None
            if checkpoint is None
            else checkpoint.checkpoint_offsets,
            balanced=balanced,
        )
        _gdp_plan_cache.append((key, plan))
        del _gdp_plan_cache[:-_GDP_PLAN_CACHE_SIZE]
        return plan

    def _export_checkpoints(
        self,
        checkpoint: MambaPrefillCheckpointMetadata,
        mixed_qkv: torch.Tensor,
        query_start: torch.Tensor,
        checkpoint_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> None:
        """Store each prefill checkpoint's convolution window (from the
        pre-convolution inputs) and recurrent state in its cache block."""
        assert checkpoint.checkpoint_offsets.numel() == query_start.numel() - 1
        assert checkpoint_states.dtype == ssm_state.dtype
        self._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=mixed_qkv,
            conv_state=conv_state,
            cu_seqlens=query_start,
            recurrent_checkpoint=checkpoint_states.flatten(1),
            recurrent_state=ssm_state,
        )

    def _token_outputs(
        self, virtual_out: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Per-token outputs: each token's last virtual step."""
        m = self.num_householder
        return virtual_out.reshape(num_tokens, m, self.local_v_heads, self.head_v_dim)[
            :, -1
        ]

    def _forward_non_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Prefill, or decode with one state slot per request. Decode writes into
        ``out`` (and returns None) when given.
        """
        num_tokens = mixed_qkv.shape[0]
        state_indices = metadata.non_spec_state_indices_tensor
        assert state_indices is not None
        if metadata.num_prefills > 0:
            query_start = metadata.non_spec_query_start_loc
            assert query_start is not None and metadata.has_initial_state is not None
            if (
                self.prefill_backend == "gdp_attn"
                and self._gdp_conv_prefill is not None
            ):
                return self._gdp_attn_fused_prefill(
                    metadata, mixed_qkv, b, a, conv_state, ssm_state, conv_weights
                )
            if self.fla_fast:
                return self._fla_fast_non_spec(
                    metadata, mixed_qkv, b, a, conv_state, ssm_state, conv_weights, out
                )
            conv_out = causal_conv1d_fn(
                mixed_qkv.contiguous().transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start,
                metadata=metadata,
            ).transpose(0, 1)
            rows = prefill_rows(metadata, self.split_mixed_batches)
            decode_out = None
            if rows.first > 0:
                t = rows.first_token
                decode_out = self._decode(
                    conv_out[:t].contiguous(),
                    b[:t],
                    a[:t],
                    ssm_state,
                    None,
                    state_indices[: rows.first],
                )
                mixed_qkv, conv_out, b, a = mixed_qkv[t:], conv_out[t:], b[t:], a[t:]
            if self.prefill_backend == "gdp_attn":
                prefill_out = self._gdp_attn_prefill(
                    rows, mixed_qkv, conv_out, b, a, conv_state, ssm_state
                )
            else:
                prefill_out = self._fla_prefill(
                    rows, mixed_qkv, conv_out, b, a, conv_state, ssm_state
                )
            if decode_out is None:
                return prefill_out
            return torch.cat((decode_out, prefill_out))

        conv_out = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            None,
            self.activation,
            conv_state_indices=state_indices[:num_tokens],
            validate_data=False,
        )
        return self._decode(conv_out, b, a, ssm_state, out, state_indices[:num_tokens])

    def _forward_spec(
        self,
        metadata: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Speculative verification: each request runs its accepted token and drafts on
        ``1 + num_spec`` state slots. Writes into ``out`` (and returns None) when given.
        """
        num_seqs = metadata.num_spec_decodes
        query_start = metadata.spec_query_start_loc
        slots = metadata.spec_state_indices_tensor
        num_accepted = metadata.num_accepted_tokens
        assert (
            query_start is not None and slots is not None and num_accepted is not None
        )
        query_start = query_start[: num_seqs + 1]
        slots = slots[:num_seqs]
        conv_out = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            None,
            self.activation,
            conv_state_indices=slots[:, 0],
            num_accepted_tokens=num_accepted,
            query_start_loc=query_start,
            max_query_len=slots.size(-1),
            validate_data=False,
        )
        return self._decode(
            conv_out,
            b,
            a,
            ssm_state,
            out,
            slots,
            cu_seqlens=query_start,
            num_accepted_tokens=num_accepted,
        )

    def _decode(
        self,
        conv_out: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None,
        state_indices: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Fused recurrent step(s) on the requests' state slots; output rows go to
        ``out`` (returns None) or to a new zero-initialized tensor (returned).
        """
        dst = out
        if dst is None:
            dst = conv_out.new_zeros(
                conv_out.shape[0], self.local_v_heads, self.head_v_dim
            )
        fused_recurrent_gated_delta_product(
            conv_out,
            b,
            a,
            self.A_log,
            self.dt_bias,
            ssm_state,
            dst,
            num_householder=self.num_householder,
            num_groups=self.local_k_heads,
            num_heads=self.local_v_heads,
            state_dim=self.head_k_dim,
            head_dim=self.head_v_dim,
            ssm_state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
        )
        return None if out is not None else dst

    def _warmup_gdp_attn(
        self, dtype: torch.dtype, state_dtype: torch.dtype, device: torch.device
    ) -> None:
        """Compile the gdp_attn kernel variants this layer runs (each compiles on its
        first call): the GDP forward with the balanced work order, on one and on two
        sequences, taking the conv's gate and beta (device-only conv), or, with
        speculative decoding (vLLM's conv), computing them from raw a / b in either
        place the kernel picks by batch size."""
        m, heads, chunk = self.num_householder, self.local_v_heads, FLA_CHUNK_SIZE
        value_end = m * self.local_value_dim
        key_end = value_end + m * self.local_key_dim
        conv_dim = key_end + self.local_key_dim
        a = torch.zeros(chunk, heads, dtype=dtype, device=device)
        b = torch.zeros(chunk, m * heads, dtype=dtype, device=device)
        gate_params = self._gdp_gate_params_fn(
            torch.zeros(heads, dtype=torch.float32, device=device),
            torch.zeros(heads, dtype=torch.float32, device=device),
        )
        common = dict(
            num_householder=m,
            num_value_heads=heads,
            num_key_heads=self.local_k_heads,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            l2norm=True,
        )
        for num_seqs in (1, 2):
            cu = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * (
                chunk // num_seqs
            )
            plan = self._gdp_prefill_plan(cu, balanced=True)
            state = torch.zeros(
                num_seqs,
                heads,
                self.head_v_dim,
                self.head_k_dim,
                dtype=state_dtype,
                device=device,
            )
            if self._gdp_conv_prefill is not None:
                conv_out, gate, beta = self._gdp_conv_prefill(
                    torch.zeros(chunk, conv_dim, dtype=dtype, device=device),
                    torch.zeros(
                        conv_dim, self.conv_kernel_size, dtype=dtype, device=device
                    ),
                    torch.zeros(
                        num_seqs,
                        conv_dim,
                        self.conv_kernel_size - 1,
                        dtype=dtype,
                        device=device,
                    ),
                    cu,
                    self._gdp_prefill_plan(cu),
                    a=a,
                    b=b,
                    gate_params=gate_params,
                )
                variants = [dict(gate=gate, beta=beta)]
            else:
                conv_out = torch.randn(chunk, conv_dim, dtype=dtype, device=device)
                variants = [
                    dict(gate=a, beta=b, gate_params=gate_params, gate_in_kernel=x)
                    for x in (True, False)
                ]
            for v in variants:
                gate, beta = v.pop("gate"), v.pop("beta")
                self._gdp_prefill(
                    conv_out[:, key_end:],
                    conv_out[:, value_end:key_end],
                    conv_out[:, :value_end],
                    gate,
                    beta,
                    cu,
                    initial_state=state,
                    plan=plan,
                    **common,
                    **v,
                )

    def _warmup_fla_fast(
        self, dtype: torch.dtype, state_dtype: torch.dtype, device: torch.device
    ) -> None:
        """Compile the fast path's kernels (fixed configurations, no autotuning) on a
        one-chunk sequence, with and without a checkpoint."""
        m, heads = self.num_householder, self.local_v_heads
        tokens = FLA_CHUNK_SIZE
        conv_dim = m * self.local_value_dim + (m + 1) * self.local_key_dim
        cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        slot = torch.ones(1, dtype=torch.int32, device=device)
        has_state = torch.zeros(1, dtype=torch.bool, device=device)
        virtual_cu = virtual_cu_seqlens(cu_seqlens, m)
        chunk_metadata = (
            virtual_cu,
            prepare_chunk_indices(virtual_cu, FLA_CHUNK_SIZE),
            prepare_chunk_offsets(virtual_cu, FLA_CHUNK_SIZE),
        )
        try:
            for checkpoints in ((None, None), (torch.zeros_like(slot), slot + 1)):
                conv_out = torch.randn(tokens, conv_dim, dtype=dtype, device=device)
                if self.fla_fast_conv:
                    conv_out = causal_conv1d_prefill(
                        conv_out,
                        torch.zeros(conv_dim, 4, dtype=dtype, device=device),
                        torch.zeros(3, conv_dim, 3, dtype=dtype, device=device),
                        cu_seqlens,
                        slot,
                        has_state,
                        checkpoint_offsets=checkpoints[0],
                        checkpoint_indices=checkpoints[1],
                    )
                gdp_chunk_prefill(
                    conv_out,
                    torch.zeros(tokens, m * heads, dtype=dtype, device=device),
                    torch.zeros(tokens, heads, dtype=dtype, device=device),
                    torch.zeros(heads, dtype=torch.float32, device=device),
                    torch.zeros(heads, dtype=self.dt_bias.dtype, device=device),
                    torch.zeros(
                        3,
                        heads,
                        self.head_v_dim,
                        self.head_k_dim,
                        dtype=state_dtype,
                        device=device,
                    ),
                    cu_seqlens,
                    slot,
                    has_state,
                    num_householder=m,
                    num_heads=heads,
                    num_groups=self.local_k_heads,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    chunk_metadata=chunk_metadata,
                    checkpoint_offsets=checkpoints[0],
                    checkpoint_indices=checkpoints[1],
                )
        except Exception:
            logger.warning(
                "Gated delta product prefill kernel warmup failed for %s; the first "
                "prefill will compile its kernels.",
                self.prefix,
                exc_info=True,
            )

    def _warmup_prefill_kernels(self, dtype: torch.dtype, device: torch.device) -> None:
        """Autotune the chunked kernels on a one-chunk sequence during the profile run,
        so the first real prefill does not need autotuning memory after the caches are
        allocated.
        """
        if self._prefill_kernels_warmed_up:
            return
        self._prefill_kernels_warmed_up = True
        heads, tokens = self.local_v_heads, FLA_CHUNK_SIZE * self.num_householder
        _, state_dtype = self.get_state_dtype()
        if self.prefill_backend == "gdp_attn":
            self._warmup_gdp_attn(dtype, state_dtype, device)
            return
        if self.fla_fast:
            self._warmup_fla_fast(dtype, state_dtype, device)
            return
        q = torch.randn(
            1, tokens, self.local_k_heads, self.head_k_dim, dtype=dtype, device=device
        )
        k = l2norm_fwd(torch.randn_like(q))
        v = torch.randn(1, tokens, heads, self.head_v_dim, dtype=dtype, device=device)
        g = torch.zeros(1, tokens, heads, dtype=torch.float32, device=device)
        beta = torch.sigmoid(torch.randn(1, tokens, heads, dtype=dtype, device=device))
        state = torch.zeros(
            1, heads, self.head_v_dim, self.head_k_dim, dtype=state_dtype, device=device
        )
        cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        try:
            chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=state,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE),
                chunk_offsets=prepare_chunk_offsets(cu_seqlens, FLA_CHUNK_SIZE),
            )
        except Exception:
            logger.warning(
                "Gated delta product prefill kernel warmup failed for %s; the first "
                "prefill may need additional autotuning memory.",
                self.prefix,
                exc_info=True,
            )


@eager_break_during_capture
def gated_delta_product_core(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Convolution and gated delta product of one layer's recurrent state
    (``layer_name``)."""
    forward_context: ForwardContext = get_forward_context()
    layer = forward_context.no_compile_layers[_resolve_layer_name(layer_name)]
    layer._forward_core(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)


direct_register_custom_op(
    op_name="gated_delta_product_core",
    op_func=gated_delta_product_core,
    mutates_args=["core_attn_out"],
)


def gated_delta_product_gated_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    group_size: int,
) -> None:
    gated_group_rms_norm(x, z, weight, out, eps, group_size)


direct_register_custom_op(
    op_name="gated_delta_product_gated_norm",
    op_func=gated_delta_product_gated_norm,
    mutates_args=["out"],
)
