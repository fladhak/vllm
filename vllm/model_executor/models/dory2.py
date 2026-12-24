# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Dory2.0: a looped hybrid of gated delta product and attention layers.

The layers split into an input block, a recurrent block and an output block (see
``Dory2Config``). The recurrent block runs ``n_recurrent_loops`` times per token on a latent
state, so each of its layers keeps one KV cache / recurrent state per loop. Every
recurrent- and output-block sublayer is conditioned on the loop (AdaLN); the
conditioning vectors depend only on the weights and the loop count, so they are
precomputed for every loop count after the weights load.

Each request may run its own loop count up to the engine's ``n_recurrent_loops``,
passed as ``SamplingParams.extra_args["num_loops"]`` (V2 model runner): every token
then runs a batch's largest loop count with its own conditioning, and its state stops changing after its
own loop count, so it gets exactly what an engine at that loop count computes.
"""

import math
import types
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.gated_delta_product import (
    GatedDeltaProductAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sampling_params import SamplingParams
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.dory2 import Dory2Config
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    direct_register_custom_op,
)
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_groups as default_get_kv_cache_groups,
    unify_kv_cache_spec_page_size,
)
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheSpec
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from .interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsKVCacheGrouping,
    SupportsLoopDraft,
    ValidatesRequestParams,
)
from .utils import extract_layer_index, make_layers, maybe_prefix


if TYPE_CHECKING:
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.nvfp4.marlin import MarlinNvFp4LinearKernel

GDP_PROJECTION_ROLES = ("z_proj", "v_proj", "k_proj", "q_proj", "b_proj", "a_proj")
QKV_PROJECTION_ROLES = ("q_proj", "k_proj", "v_proj")


class Dory2PackedMethod(LinearMethodBase):
    kernel: "MarlinMxfp8LinearKernel | MarlinNvFp4LinearKernel"

    def __init__(self, shape):
        self.shape = shape

    def create_weights(self, *args, **kwargs):
        raise RuntimeError(
            "Dory2.0 packed weights are installed before checkpoint load"
        )

    def process_weights_after_loading(self, layer):
        # Runs once: right after the checkpoint is loaded (the loop tables are built
        # from these layers), so vLLM's later pass over all modules is a no-op.
        if getattr(layer, "_dory2_packed_ready", False):
            return
        self._prepare(layer)
        layer.output_size_per_partition, layer.input_size_per_partition = self.shape
        layer.params_dtype = torch.bfloat16
        self.kernel.process_weights_after_loading(layer)
        layer._dory2_packed_ready = True

    def _prepare(self, layer):
        pass

    def apply(self, layer, x, bias=None):
        return self.kernel.apply_weights(layer, x, bias)


class Dory2MxFp8Method(Dory2PackedMethod):
    def __init__(self, shape):
        super().__init__(shape)
        from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
        from vllm.model_executor.kernels.linear.mxfp8.marlin import (
            MarlinMxfp8LinearKernel,
        )

        self.kernel = MarlinMxfp8LinearKernel(Mxfp8LinearLayerConfig(shape))


class Dory2NvFp4Method(Dory2PackedMethod):
    def __init__(self, shape):
        super().__init__(shape)
        from vllm.model_executor.kernels.linear.nvfp4 import NvFp4LinearLayerConfig
        from vllm.model_executor.kernels.linear.nvfp4.marlin import (
            MarlinNvFp4LinearKernel,
        )

        self.kernel = MarlinNvFp4LinearKernel(NvFp4LinearLayerConfig())

    def _prepare(self, layer):
        layer.register_parameter(
            "weight_global_scale", layer._parameters.pop("weight_scale_2")
        )


class Dory2PackedLinear(nn.Linear):
    def forward(self, x):
        return self.quant_method.apply(self, x, self.bias)


@dataclass(frozen=True)
class PackedFormat:
    block_size: int
    elements_per_byte: int
    weight_dtype: torch.dtype
    scale_dtype: torch.dtype
    method: type[Dory2PackedMethod]
    tensor_scale: bool = False


PACKED_FORMATS = {
    "MXFP8": PackedFormat(32, 1, torch.float8_e4m3fn, torch.uint8, Dory2MxFp8Method),
    "NVFP4": PackedFormat(
        16, 2, torch.uint8, torch.float8_e4m3fn, Dory2NvFp4Method, True
    ),
}


def install_packed_linear(module, fmt):
    """Allocate source-format storage while retaining vLLM parameter metadata."""
    spec = PACKED_FORMATS[fmt]
    w = module.weight
    n, k = w.shape
    if k % spec.block_size:
        raise ValueError(f"{fmt} block size does not divide input size {k}")
    w.requires_grad_(False)
    w.data = torch.empty(
        n, k // spec.elements_per_byte, dtype=spec.weight_dtype, device=w.device
    )
    module.register_parameter(
        "weight_scale",
        nn.Parameter(
            torch.empty(
                n, k // spec.block_size, dtype=spec.scale_dtype, device=w.device
            ),
            requires_grad=False,
        ),
    )
    if spec.tensor_scale:
        module.register_parameter(
            "weight_scale_2",
            nn.Parameter(
                torch.empty((), dtype=torch.float32, device=w.device),
                requires_grad=False,
            ),
        )
    module.quant_method = spec.method((n, k))
    if isinstance(module, nn.Linear):
        module.__class__ = Dory2PackedLinear


class SplitProjection(nn.Module):
    def __init__(self, roles, sizes, k):
        super().__init__()
        self.parts = nn.ModuleDict(
            {role: nn.Linear(k, n, bias=False) for role, n in zip(roles, sizes)}
        )

    def forward(self, x):
        return torch.cat([part(x) for part in self.parts.values()], dim=-1), None


def mapped_name(model, name):
    if name.startswith("model.layers.") and ".mixer." in name:
        stem, leaf = name.rsplit(".mixer.", 1)
        role, _, suffix = leaf.partition(".")
        kind = model.config.layer_types[int(stem.split(".")[-1])]
        if kind == "linear_attention" and role in GDP_PROJECTION_ROLES:
            return f"{stem}.mixer.in_proj.parts.{role}.{suffix}"
        if kind == "full_attention" and role in QKV_PROJECTION_ROLES:
            return f"{stem}.mixer.qkv_proj.parts.{role}.{suffix}"
    return name


def _install_per_matrix_weights(model, vllm_config):
    marker = model.config.per_tensor_quantization
    if (
        vllm_config.parallel_config.tensor_parallel_size != 1
        or vllm_config.parallel_config.pipeline_parallel_size != 1
    ):
        raise ValueError("Dory2.0 packed weights require TP=PP=1")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise ValueError("Dory2.0 packed weights require --dtype bfloat16")
    if model.config.tie_word_embeddings:
        raise ValueError("Per-matrix Dory2.0 checkpoints require untied embeddings")
    allocation = get_hf_file_to_dict(
        marker["allocation"],
        vllm_config.model_config.model,
        revision=vllm_config.model_config.revision,
    )
    if allocation is None:
        raise ValueError("Dory2.0 quantization allocation file was not found")
    if not isinstance(allocation, dict) or not isinstance(
        allocation.get("formats"), dict
    ):
        raise ValueError("Dory2.0 quantization allocation requires a formats mapping")
    for i, layer in enumerate(model.model.layers):
        mixer = layer.mixer
        kind = model.config.layer_types[i]
        if kind == "linear_attention":
            m = mixer.num_householder
            sizes = [
                mixer.value_dim,
                m * mixer.value_dim,
                m * mixer.key_dim,
                mixer.key_dim,
                m * mixer.num_v_heads,
                mixer.num_v_heads,
            ]
            mixer.in_proj = SplitProjection(
                GDP_PROJECTION_ROLES, sizes, model.config.hidden_size
            )
        elif kind == "full_attention":
            mixer.qkv_proj = SplitProjection(
                QKV_PROJECTION_ROLES,
                [mixer.q_size, mixer.kv_size, mixer.kv_size],
                model.config.hidden_size,
            )
    modules = dict(model.named_modules())
    for name, fmt in allocation["formats"].items():
        if fmt == "BF16":
            continue
        if fmt not in PACKED_FORMATS:
            raise ValueError(f"Unsupported Dory2.0 matrix format {fmt!r}: {name}")
        module = modules.get(mapped_name(model, name).rsplit(".", 1)[0])
        if (
            not name.endswith(".weight")
            or not isinstance(module, (nn.Linear, LinearBase, ParallelLMHead))
            or module.weight.ndim != 2
        ):
            raise ValueError(f"Dory2.0 can only pack linear matrix weights: {name}")
        install_packed_linear(module, fmt)


def _load_per_matrix_weights(model, weights):
    """Load a per-matrix quantized checkpoint: packed matrices and their scales are
    copied as stored, every other tensor goes through its parameter's weight loader."""
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())
    loaded = set()
    for name, value in weights:
        target = mapped_name(model, name)
        if target in loaded:
            raise ValueError(f"Duplicate source tensor {name}")
        if target not in params:
            raise ValueError(
                f"Unexpected checkpoint tensor or missing allocation: {name}"
            )
        p = params[target]
        module = modules.get(target.rsplit(".", 1)[0])
        if isinstance(getattr(module, "quant_method", None), Dory2PackedMethod):
            if value.shape != p.shape or value.dtype != p.dtype:
                raise ValueError(f"Packed shape/dtype mismatch: {name}")
            p.data.copy_(value)
        else:
            getattr(p, "weight_loader", default_weight_loader)(p, value)
        loaded.add(target)
    if loaded != set(params):
        raise ValueError(f"Incomplete checkpoint: missing {set(params) - loaded}")
    for module in modules.values():
        method = getattr(module, "quant_method", None)
        if isinstance(method, Dory2PackedMethod):
            method.process_weights_after_loading(module)
    return loaded


def dory2_cache_layer_indices(
    config: Dory2Config, layer_idx: int, num_loops: int | None = None, offset: int = 0
) -> list[int]:
    """Layer indices of the caches of layer ``layer_idx`` for a ``num_loops``-loop cache
    set (default ``n_recurrent_loops``) numbered from ``offset``: one per loop for the recurrent
    block, shifted past them for the output block, so every cache has a distinct index.
    Under ``recurrent_kv_cache_mode="last_loop"`` a recurrent attention layer has a single cache, with
    its last loop's index.
    """
    num_loops = config.n_recurrent_loops if num_loops is None else num_loops
    n_in, n_rec = config.n_input_layers, config.n_recurrent_layers
    if layer_idx < n_in:
        return [offset + layer_idx]
    if layer_idx < n_in + n_rec:
        if dory2_loop_shared_kv_cache(config, layer_idx):
            return [offset + layer_idx + (num_loops - 1) * n_rec]
        return [offset + layer_idx + loop * n_rec for loop in range(num_loops)]
    return [offset + layer_idx + (num_loops - 1) * n_rec]


def dory2_loop_shared_kv_cache(config: Dory2Config, layer_idx: int) -> bool:
    """Whether layer ``layer_idx`` is a recurrent attention layer whose loops share one
    KV cache (``recurrent_kv_cache_mode="last_loop"``)."""
    n_in, n_rec = config.n_input_layers, config.n_recurrent_layers
    return (
        config.recurrent_kv_cache_mode == "last_loop"
        and n_in <= layer_idx < n_in + n_rec
        and config.layer_types[layer_idx] == "full_attention"
    )


def dory2_hybrid_kv_cache(config: Dory2Config, layer_idx: int) -> bool:
    """Whether layer ``layer_idx`` is a recurrent attention layer using hybrid
    global (last-loop) + local (per-loop sliding-window) KV caching."""
    n_in, n_rec = config.n_input_layers, config.n_recurrent_layers
    return (
        config.recurrent_kv_cache_mode == "hybrid"
        and config.n_recurrent_loops > 1
        and n_in <= layer_idx < n_in + n_rec
        and config.layer_types[layer_idx] == "full_attention"
    )


_HYBRID_ALIASED_BT_BUFS: dict[str, torch.Tensor] = {}


def dory2_hybrid_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    global_layer_name: str,
    local_layer_name: str,
    local_window: int,
) -> None:
    """Zero-copy block-table-aliased hybrid global/local attention for earlier
    recurrent loops of Dory 2.0.

    ``Dory2ForCausalLM.get_kv_cache_groups`` aligns each earlier loop's sliding-window
    layers to the exact same byte offsets in the shared KV backing allocation as their
    corresponding last-loop global layers (``local_kv_cache.data_ptr() ==
    global_kv_cache.data_ptr()``). Because vLLM's ``SlidingWindowManager`` and
    ``BlockTables.gather_block_tables`` zero out evicted blocks below the local window,
    ``torch.where(local_bt != 0, local_bt, global_bt)`` splices global (last-loop)
    history and local (per-loop) tail blocks into one single block table for a single
    standard FlashAttention pass — zero LSE merge, zero extra kernel launches, and
    FULL CUDA-graph compatible.
    """
    del local_window
    from vllm.v1.attention.backends.flash_attn import flash_attn_varlen_func

    global_meta, global_layer, global_kv_cache, _ = get_attention_context(
        global_layer_name
    )
    local_meta, local_layer, local_kv_cache, local_slot_mapping = (
        get_attention_context(local_layer_name)
    )

    if local_meta is None or global_meta is None:
        output.fill_(0)
        return

    if not hasattr(global_layer.impl, "vllm_flash_attn_version"):
        raise RuntimeError(
            "Dory2.0 recurrent_kv_cache_mode='hybrid' requires the FlashAttention backend."
        )

    assert local_kv_cache.data_ptr() == global_kv_cache.data_ptr(), (
        f"Hybrid block-table aliasing requires matching tensor base pointers: "
        f"{local_layer_name} ({local_kv_cache.data_ptr()}) != "
        f"{global_layer_name} ({global_kv_cache.data_ptr()})"
    )

    if local_slot_mapping is not None:
        local_layer.impl.do_kv_cache_update(
            local_layer, key, value, local_kv_cache, local_slot_mapping
        )

    head_size = global_layer.impl.head_size
    k_cache, v_cache = global_kv_cache.transpose(1, 2).split(head_size, dim=-1)
    k_cache = canonicalize_singleton_dim_strides(k_cache)
    v_cache = canonicalize_singleton_dim_strides(v_cache)

    local_bt = local_meta.block_table
    global_bt = global_meta.block_table
    num_reqs, max_blocks = local_bt.shape
    buf = _HYBRID_ALIASED_BT_BUFS.get(local_layer_name)
    if buf is None or buf.shape[0] < num_reqs or buf.shape[1] < max_blocks:
        alloc_rows = max(num_reqs, 512)
        alloc_cols = max(max_blocks, 0 if buf is None else buf.shape[1])
        buf = torch.empty(
            (alloc_rows, alloc_cols), dtype=local_bt.dtype, device=local_bt.device
        )
        _HYBRID_ALIASED_BT_BUFS[local_layer_name] = buf
    bt_view = buf[:num_reqs, :max_blocks]
    torch.where(local_bt != 0, local_bt, global_bt, out=bt_view)

    num_actual_tokens = global_meta.num_actual_tokens
    flash_attn_varlen_func(
        q=query[:num_actual_tokens],
        k=k_cache,
        v=v_cache,
        out=output[:num_actual_tokens],
        cu_seqlens_q=global_meta.query_start_loc,
        max_seqlen_q=global_meta.max_query_len,
        seqused_k=global_meta.seq_lens,
        max_seqlen_k=global_meta.max_seq_len,
        softmax_scale=global_layer.impl.scale,
        causal=True,
        window_size=[-1, -1],
        block_table=bt_view,
        scheduler_metadata=global_meta.scheduler_metadata,
        fa_version=global_layer.impl.vllm_flash_attn_version,
    )


def dory2_hybrid_attention_with_output_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    global_layer_name: str,
    local_layer_name: str,
    local_window: int,
) -> None:
    return None


direct_register_custom_op(
    op_name="dory2_hybrid_attention_with_output",
    op_func=dory2_hybrid_attention_with_output,
    fake_impl=dory2_hybrid_attention_with_output_fake,
    mutates_args=["output"],
)


def dory2_num_cache_layers(config: Dory2Config, num_loops: int) -> int:
    """Number of cache layer indices a ``num_loops``-loop cache set uses."""
    return config.num_hidden_layers + (num_loops - 1) * config.n_recurrent_layers


def _cache_prefixes(prefix: str, layer_idx: int, indices: list[int]) -> list[str]:
    return [prefix.replace(f"layers.{layer_idx}.", f"layers.{i}.", 1) for i in indices]


NUM_LOOPS_ARG = "num_loops"
"""``SamplingParams.extra_args`` key of a request's loop count."""


def requested_num_loops(params: SamplingParams | None, default: int) -> int:
    extra = (params.extra_args if params is not None else None) or {}
    return int(extra.get(NUM_LOOPS_ARG, default))


# -----------------------------------------------------------------------------
# sublayers


class Dory2Attention(nn.Module):
    """Grouped-query attention without positional embedding, one KV cache per cache
    prefix.

    With ``loop_shared`` (``recurrent_kv_cache_mode="last_loop"``), all loops write and read one
    cache: each loop overwrites its tokens' slots before attending, so after the last
    loop they hold the last loop's keys and values. A token whose loop count is reached
    before a loop (a batch runs as many loops as its largest count needs) must keep its
    own last loop's values: it writes them again from ``self.stash``, which every loop
    updates with the active tokens' values."""

    def __init__(
        self,
        config: Dory2Config,
        vllm_config: VllmConfig,
        prefix: str,
        cache_prefixes: list[str],
        loop_shared: bool = False,
        hybrid_local_window: int | None = None,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            prefix=f"{prefix}.o_proj",
        )
        self.cache_config = vllm_config.cache_config
        self.hybrid_local_window = (
            hybrid_local_window
            if hybrid_local_window is not None and len(cache_prefixes) > 1
            else None
        )
        self.global_cache_idx = (
            len(cache_prefixes) - 1 if self.hybrid_local_window is not None else -1
        )
        self.attn = nn.ModuleList()
        for idx, cache_prefix in enumerate(cache_prefixes):
            sw = (
                self.hybrid_local_window
                if self.hybrid_local_window is not None and idx < self.global_cache_idx
                else None
            )
            self.add_cache(cache_prefix, sliding_window=sw)
        # Static (CUDA graphs): each token's keys and values of its last active loop. A
        # buffer, as the compiled loop stages update it in place.
        stash = None
        if loop_shared or self.hybrid_local_window is not None:
            stash = torch.zeros(
                vllm_config.scheduler_config.max_num_batched_tokens,
                2 * self.kv_size,
                dtype=vllm_config.model_config.dtype,
                device=self.qkv_proj.weight.device,
            )
        self.register_buffer("stash", stash, persistent=False)

    def add_cache(
        self, cache_prefix: str, sliding_window: int | None = None
    ) -> int:
        """Add a KV cache (registered as ``{cache_prefix}.attn``); returns its index."""
        self.attn.append(
            Attention(
                self.num_heads,
                self.head_dim,
                scale=1.0 / math.sqrt(self.head_dim),
                num_kv_heads=self.num_kv_heads,
                cache_config=self.cache_config,
                per_layer_sliding_window=sliding_window,
                prefix=f"{cache_prefix}.attn",
            )
        )
        return len(self.attn) - 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_index: int = 0,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``active``: the tokens whose loop count is not yet reached (needed with a
        loop-shared or hybrid KV cache)."""
        qkv, _ = self.qkv_proj(hidden_states)
        q, kv = qkv.split([self.q_size, 2 * self.kv_size], dim=-1)
        if self.hybrid_local_window is not None and cache_index < self.global_cache_idx:
            if self.stash is not None and active is not None:
                stash = self.stash[: kv.shape[0]]
                kv_stashed = torch.where(active.unsqueeze(-1), kv, stash)
                stash.copy_(kv_stashed)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            q_3d = q.view(-1, self.num_heads, self.head_dim)
            k_3d = k.view(-1, self.num_kv_heads, self.head_dim)
            v_3d = v.view(-1, self.num_kv_heads, self.head_dim)
            attn_out = torch.empty_like(q_3d)
            torch.ops.vllm.dory2_hybrid_attention_with_output(
                q_3d,
                k_3d,
                v_3d,
                attn_out,
                self.attn[self.global_cache_idx].layer_name,
                self.attn[cache_index].layer_name,
                self.hybrid_local_window,
            )
            output, _ = self.o_proj(attn_out.view(-1, self.q_size))
            return output
        if self.stash is not None and (
            self.hybrid_local_window is None or cache_index == self.global_cache_idx
        ):
            assert active is not None
            stash = self.stash[: kv.shape[0]]
            kv = torch.where(active.unsqueeze(-1), kv, stash)
            stash.copy_(kv)
        k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        output, _ = self.o_proj(self.attn[cache_index](q, k, v))
        return output


class Dory2MLP(nn.Module):
    """Squared-ReLU MLP."""

    def __init__(self, config: Dory2Config, prefix: str) -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.up_proj(hidden_states)
        hidden_states, _ = self.down_proj(F.relu(hidden_states).square())
        return hidden_states


# ----------------------------------------------------------------------------- loop
# conditioning


def _sinusoidal_embedding(value: float, dim: int, like: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(100.0)
        * torch.arange(half, device=like.device, dtype=torch.float32)
        / half
    )
    args = value * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)]).to(like.dtype)


class Dory2LoopConditioner(nn.Module):
    """``(progress, budget) -> c``: sinusoidal embeddings, Linear, SiLU, Linear."""

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(
            nn.Linear(2 * cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim)
        )

    def forward(self, progress: float, budget: float) -> torch.Tensor:
        # dtype/device reference: the bias, as the weight may be stored packed.
        like = self.mlp[0].bias
        return self.mlp(
            torch.cat(
                [
                    _sinusoidal_embedding(progress, self.cond_dim, like),
                    _sinusoidal_embedding(budget, self.cond_dim, like),
                ]
            )
        )


@dataclass
class Dory2SublayerVectors:
    """Conditioning of one sublayer for one loop: FiLM scale and shift of the pre-norm
    output, low-rank adapter gate, and the branch gate.
    """

    scale: torch.Tensor
    shift: torch.Tensor
    adapter_gate: torch.Tensor | None
    gate: torch.Tensor


@dataclass
class Dory2SeamVectors:
    """Conditioning of one loop's entry and exit."""

    entry_scale: torch.Tensor
    entry_shift: torch.Tensor
    input_mix: torch.Tensor | None
    exit_gate: torch.Tensor


class Dory2LoopConditioning(nn.Module):
    """Heads and low-rank adapter of one conditioned sublayer."""

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond, rank = (
            config.hidden_size,
            config.loop_conditioning_hidden_size,
            config.loop_adapter_rank,
        )
        self.gamma_head = nn.Linear(cond, hidden)
        self.beta_head = nn.Linear(cond, hidden)
        self.gate_head = nn.Linear(cond, hidden)
        self.up_proj = nn.Linear(rank, hidden, bias=False) if rank else None
        self.down_proj = nn.Linear(hidden, rank, bias=False) if rank else None
        self.adapter_gate = nn.Linear(cond, rank) if rank else None

    @torch.no_grad()
    def vectors(self, c: torch.Tensor) -> Dory2SublayerVectors:
        return Dory2SublayerVectors(
            scale=1 + self.gamma_head(c),
            shift=self.beta_head(c),
            adapter_gate=(
                self.adapter_gate(c) if self.adapter_gate is not None else None
            ),
            gate=1 + self.gate_head(c),
        )

    def modulate(self, normed: torch.Tensor, v: Dory2SublayerVectors) -> torch.Tensor:
        y = v.scale * normed + v.shift
        if self.up_proj is not None:
            y = y + self.up_proj(v.adapter_gate * self.down_proj(y))
        return y


class Dory2LoopSeam(nn.Module):
    """Loop entry (on re-entries: conditioned RMSNorm of the loop input plus a mix of
    the input block's output) and loop exit (gated blend from the pre-loop state).
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        self.entry_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.entry_gamma = nn.Linear(cond, hidden)
        self.entry_beta = nn.Linear(cond, hidden)
        self.exit_gate = nn.Linear(cond, hidden)
        self.input_mix = nn.Linear(cond, hidden) if config.loop_input_mixing else None

    @torch.no_grad()
    def vectors(self, c: torch.Tensor, loop: int) -> Dory2SeamVectors:
        # The first loop's exit starts open, later loops' exits start closed.
        prior = 1.0 if loop == 0 else 0.0
        return Dory2SeamVectors(
            entry_scale=1 + self.entry_gamma(c),
            entry_shift=self.entry_beta(c),
            input_mix=self.input_mix(c) if self.input_mix is not None else None,
            exit_gate=prior + self.exit_gate(c),
        )

    def entry(
        self, loop_input: torch.Tensor, input_h: torch.Tensor, v: Dory2SeamVectors
    ) -> torch.Tensor:
        out = v.entry_scale * self.entry_norm(loop_input) + v.entry_shift
        if v.input_mix is not None:
            out = out + v.input_mix * input_h
        return out

    @staticmethod
    def exit(
        state: torch.Tensor, new_state: torch.Tensor, v: Dory2SeamVectors
    ) -> torch.Tensor:
        return state + v.exit_gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    """``state + sigmoid(W x + b) * softplus(base_alpha_raw) * (new - state)``, with
    ``x`` the loop input."""

    def __init__(self, config: Dory2Config, prefix: str) -> None:
        super().__init__()
        self.proj = ReplicatedLinear(
            config.hidden_size, config.hidden_size, bias=True, prefix=f"{prefix}.proj"
        )
        self.base_alpha_raw = nn.Parameter(torch.empty(config.hidden_size))

    def forward(
        self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor
    ) -> torch.Tensor:
        logits, _ = self.proj(loop_input)
        beta = torch.sigmoid(logits) * F.softplus(self.base_alpha_raw)
        return state + beta * (new_state - state)


def loop_table_row(num_loops: int, step: int) -> int:
    """Row of the packed conditioning tables for loop ``step`` of a ``num_loops``-loop
    forward (``step == num_loops``: the output block). Rows are grouped by loop count,
    ``num_loops + 1`` per count."""
    return (num_loops - 1) * (num_loops + 2) // 2 + step


def _pack_sublayer(v: Dory2SublayerVectors) -> torch.Tensor:
    parts = [v.scale, v.shift, v.gate]
    if v.adapter_gate is not None:
        parts.append(v.adapter_gate)
    return torch.cat(parts)


def _unpack_sublayer(packed: torch.Tensor, hidden: int) -> Dory2SublayerVectors:
    """Views of packed rows ``[..., 3 * hidden (+ rank)]``."""
    return Dory2SublayerVectors(
        scale=packed[..., :hidden],
        shift=packed[..., hidden : 2 * hidden],
        gate=packed[..., 2 * hidden : 3 * hidden],
        adapter_gate=(
            packed[..., 3 * hidden :] if packed.shape[-1] > 3 * hidden else None
        ),
    )


def _pack_seam(v: Dory2SeamVectors) -> torch.Tensor:
    parts = [v.entry_scale, v.entry_shift, v.exit_gate]
    if v.input_mix is not None:
        parts.append(v.input_mix)
    return torch.cat(parts)


def _unpack_seam(packed: torch.Tensor, hidden: int) -> Dory2SeamVectors:
    """Views of packed rows ``[..., 3 * hidden (+ hidden)]``."""
    return Dory2SeamVectors(
        entry_scale=packed[..., :hidden],
        entry_shift=packed[..., hidden : 2 * hidden],
        exit_gate=packed[..., 2 * hidden : 3 * hidden],
        input_mix=packed[..., 3 * hidden :] if packed.shape[-1] > 3 * hidden else None,
    )


# ----------------------------------------------------------------------------- model


class Dory2DecoderLayer(nn.Module):
    """One pre-norm residual sublayer: gated delta product, attention or MLP."""

    def __init__(self, config: Dory2Config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.layer_idx = extract_layer_index(prefix)
        self.layer_type = config.layer_types[self.layer_idx]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        cache_prefixes = _cache_prefixes(
            f"{prefix}.mixer",
            self.layer_idx,
            dory2_cache_layer_indices(config, self.layer_idx),
        )
        if self.layer_type == "linear_attention":
            self.mixer = GatedDeltaProductAttention(
                config,
                vllm_config,
                prefix=f"{prefix}.mixer",
                cache_prefixes=cache_prefixes,
            )
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(
                config,
                vllm_config,
                f"{prefix}.mixer",
                cache_prefixes,
                loop_shared=dory2_loop_shared_kv_cache(config, self.layer_idx),
                hybrid_local_window=(
                    config.recurrent_kv_local_window
                    if dory2_hybrid_kv_cache(config, self.layer_idx)
                    else None
                ),
            )
        else:
            self.mixer = Dory2MLP(config, f"{prefix}.mixer")
        self.loop_conditioning = (
            Dory2LoopConditioning(config)
            if self.layer_idx >= config.n_input_layers
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_index: int = 0,
        cond: Dory2SublayerVectors | None = None,
        active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``active``: in a loop, the tokens whose loop count is not yet reached."""
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if cond is not None:
            hidden_states = self.loop_conditioning.modulate(hidden_states, cond)
        if self.layer_type == "mlp":
            hidden_states = self.mixer(hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.mixer(hidden_states, cache_index, active)
        else:
            hidden_states = self.mixer(hidden_states, cache_index)
        if cond is not None:
            hidden_states = hidden_states * cond.gate
        return residual + hidden_states


class Dory2LoopTables:
    """The precomputed loop conditioning, shared by the model's stages.

    One packed row per (loop count, loop) pair (``loop_table_row``); each token gathers
    the rows of its own loop count. ``update`` refreshes the rows in place after a
    weight load, so compiled stages and CUDA graphs keep valid addresses.
    """

    def __init__(self, hidden_size: int, max_loops: int) -> None:
        self.hidden_size = hidden_size
        self.max_loops = max_loops
        self.sublayer_tables: dict[int, torch.Tensor] = {}
        self.seam_table: torch.Tensor | None = None
        self.row_offsets: torch.Tensor | None = None

    def update(
        self, sublayer_tables: dict[int, torch.Tensor], seam_table: torch.Tensor
    ) -> None:
        if self.seam_table is not None:
            for i, table in sublayer_tables.items():
                self.sublayer_tables[i].copy_(table)
            self.seam_table.copy_(seam_table)
            return
        self.sublayer_tables = sublayer_tables
        self.seam_table = seam_table
        self.row_offsets = torch.tensor(
            [loop_table_row(k, 0) if k else 0 for k in range(self.max_loops + 1)],
            device=seam_table.device,
        )

    def first_rows(self, loop_counts: torch.Tensor) -> torch.Tensor:
        """Each token's row of loop 0."""
        assert self.row_offsets is not None
        return self.row_offsets.index_select(0, loop_counts)

    def sublayer(self, layer_idx: int, rows: torch.Tensor) -> Dory2SublayerVectors:
        table = self.sublayer_tables[layer_idx]
        return _unpack_sublayer(table.index_select(0, rows), self.hidden_size)

    def seam(self, rows: torch.Tensor) -> Dory2SeamVectors:
        assert self.seam_table is not None
        return _unpack_seam(self.seam_table.index_select(0, rows), self.hidden_size)


# The model runs as separately compiled stages driven from Python: the input block, one
# stage per loop (each on that loop's caches), and the output block. Stage inputs live
# in static buffers, as CUDA graphs require.


def _compiled_stage_class(cls: type[nn.Module], name: str) -> type[nn.Module]:
    """A subclass of a ``support_torch_compile`` stage class with its own copy of
    ``forward``'s code object and qualified name. vLLM keys compiled code by both
    (guards are not evaluated), so stage instances sharing them would all run the
    first instance's graph, which is bound to that instance's caches."""
    base = cls.forward
    forward = types.FunctionType(
        base.__code__.replace(co_qualname=f"{name}.forward"),
        base.__globals__,
        "forward",
        base.__defaults__,
        base.__closure__,
    )
    forward.__annotations__ = dict(base.__annotations__)
    return type(name, (cls,), {"forward": forward})


# The model runs as separately compiled stages driven from Python: the input block, one
# stage per loop, and the output block, each bound to one cache per layer
# (``cache_indices``: layer -> cache index of its mixer). Stage inputs live in static
# buffers, as CUDA graphs require.


@support_torch_compile
class Dory2InputBlock(nn.Module):
    """Embedding and the input-block layers."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        embed_tokens: nn.Module,
        layers: nn.ModuleList,
        cache_indices: dict[int, int],
    ) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.cache_indices = cache_indices
        self.input_layers = range(vllm_config.model_config.hf_config.n_input_layers)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        )
        for i in self.input_layers:
            hidden_states = self.layers[i](hidden_states, self.cache_indices[i])
        return hidden_states


@support_torch_compile
class Dory2Loop(nn.Module):
    """One loop of the recurrent block at each token's own loop count: re-entry, the
    recurrent layers, state update and exit. Tokens whose loop count is reached keep
    their state."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        loop: int,
        layers: nn.ModuleList,
        loop_seam: Dory2LoopSeam,
        state_update: Dory2StateUpdate,
        conditioning: Dory2LoopTables,
        cache_indices: dict[int, int],
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.loop = loop
        self.layers = layers
        self.loop_seam = loop_seam
        self.state_update = state_update
        self.conditioning = conditioning
        self.cache_indices = cache_indices
        self.recurrent_layers = range(
            config.n_input_layers,
            config.n_input_layers + config.n_recurrent_layers,
        )

    def forward(
        self,
        state: torch.Tensor,
        input_h: torch.Tensor,
        loop_counts: torch.Tensor,
    ) -> torch.Tensor:
        loop_counts = loop_counts.long()
        rows = (
            self.conditioning.first_rows(loop_counts)
            + loop_counts.clamp(max=self.loop + 1)
            - 1
        )
        seam = self.conditioning.seam(rows)
        active = loop_counts > self.loop
        loop_input = state + input_h
        x = loop_input
        if self.loop > 0:
            x = self.loop_seam.entry(loop_input, input_h, seam)
        for i in self.recurrent_layers:
            cond = self.conditioning.sublayer(i, rows)
            x = self.layers[i](x, self.cache_indices[i], cond, active)
        new_state = self.state_update(state, x, loop_input)
        new_state = self.loop_seam.exit(state, new_state, seam)
        return torch.where(active.unsqueeze(-1), new_state, state)


@support_torch_compile
class Dory2OutputBlock(nn.Module):
    """The output-block layers, conditioned on each token's loop count, and the final
    norm."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layers: nn.ModuleList,
        norm: RMSNorm,
        conditioning: Dory2LoopTables,
        cache_indices: dict[int, int],
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.layers = layers
        self.norm = norm
        self.conditioning = conditioning
        self.cache_indices = cache_indices
        self.output_layers = range(
            config.n_input_layers + config.n_recurrent_layers,
            config.num_hidden_layers,
        )

    def forward(self, state: torch.Tensor, loop_counts: torch.Tensor) -> torch.Tensor:
        loop_counts = loop_counts.long()
        rows = self.conditioning.first_rows(loop_counts) + loop_counts
        hidden_states = state
        for i in self.output_layers:
            cond = self.conditioning.sublayer(i, rows)
            hidden_states = self.layers[i](hidden_states, self.cache_indices[i], cond)
        return self.norm(hidden_states)


class Dory2Stages(nn.Module):
    """The compiled stages of the model on one cache set: ``cache_indices[loop][layer]``
    is the cache of each layer's mixer in that loop (input- and output-block layers use
    entry 0)."""

    def __init__(
        self,
        model: "Dory2Model",
        vllm_config: VllmConfig,
        prefix: str,
        name: str,
        cache_indices: list[dict[int, int]],
    ) -> None:
        super().__init__()
        # NOTE: imported here like gemma3n, whose stages are compiled the same way.
        from vllm.compilation.backends import set_model_tag

        with set_model_tag(f"{name}_input"):
            self.input_block = _compiled_stage_class(Dory2InputBlock, f"{name}_input")(
                vllm_config=vllm_config,
                prefix=f"{prefix}.input_block",
                embed_tokens=model.embed_tokens,
                layers=model.layers,
                cache_indices=cache_indices[0],
            )
        self.loops = nn.ModuleList()
        for loop, loop_cache_indices in enumerate(cache_indices):
            with set_model_tag(f"{name}_loop{loop}"):
                self.loops.append(
                    _compiled_stage_class(Dory2Loop, f"{name}_loop{loop}")(
                        vllm_config=vllm_config,
                        prefix=f"{prefix}.loops.{loop}",
                        loop=loop,
                        layers=model.layers,
                        loop_seam=model.loop_seam,
                        state_update=model.state_update,
                        conditioning=model.conditioning,
                        cache_indices=loop_cache_indices,
                    )
                )
        with set_model_tag(f"{name}_output"):
            self.output_block = _compiled_stage_class(Dory2OutputBlock, f"{name}_output")(
                vllm_config=vllm_config,
                prefix=f"{prefix}.output_block",
                layers=model.layers,
                norm=model.norm_f,
                conditioning=model.conditioning,
                cache_indices=cache_indices[0],
            )


class Dory2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Dory2Config = vllm_config.model_config.hf_config
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError("Dory2.0 does not support pipeline parallelism.")
        self.config = config
        self.prefix = prefix
        # The engine's default loop count is also the largest a request may select.
        self.num_loops = config.n_recurrent_loops
        self.max_loops = config.n_recurrent_loops
        # Parameters keep these names: the stages below refer to the same modules.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        _, _, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Dory2DecoderLayer(config, vllm_config, prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config, prefix=f"{prefix}.state_update")
        self.conditioning = Dory2LoopTables(config.hidden_size, self.max_loops)
        self.build_loop_tables()

        # The mixers' caches 0..max_loops-1 are the target's, one per loop (one in all,
        # cache 0, for a recurrent attention layer with a loop-shared KV cache).
        self.stages = Dory2Stages(
            self,
            vllm_config,
            f"{prefix}.stages",
            "dory2",
            [
                {
                    i: 0 if dory2_loop_shared_kv_cache(config, i) else loop
                    for i in range(config.num_hidden_layers)
                }
                for loop in range(self.max_loops)
            ],
        )
        self.draft_stages: Dory2Stages | None = None
        self.draft_loops = 0

        # Static stage inputs: the input block's output and the loop state.
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        dtype = self.embed_tokens.weight.dtype
        device = self.embed_tokens.weight.device
        self.input_h = torch.zeros(
            max_num_tokens, config.hidden_size, dtype=dtype, device=device
        )
        self.state = torch.zeros_like(self.input_h)
        self.default_loop_counts = torch.full(
            (max_num_tokens,), self.num_loops, dtype=torch.int32, device=device
        )
        self.draft_loop_counts: torch.Tensor | None = None

    def add_draft_cache_set(self, vllm_config: VllmConfig, draft_loops: int) -> None:
        """Add one cache per stateful layer and loop of a ``draft_loops``-loop forward
        (``forward_draft``), with layer indices past the target's, and compiled stages
        on them. The draft forward shares all weights with the model."""
        config = self.config
        if not 1 <= draft_loops <= self.max_loops:
            raise ValueError(f"draft_loops must be in [1, {self.max_loops}]")
        offset = dory2_num_cache_layers(config, self.max_loops)
        cache_indices: list[dict[int, int]] = [{} for _ in range(draft_loops)]
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "mlp":
                for loop_cache_indices in cache_indices:
                    loop_cache_indices[i] = 0
                continue
            indices = dory2_cache_layer_indices(config, i, draft_loops, offset)
            prefixes = _cache_prefixes(f"{layer.prefix}.mixer", i, indices)
            added = [layer.mixer.add_cache(p) for p in prefixes]
            for loop, loop_cache_indices in enumerate(cache_indices):
                loop_cache_indices[i] = added[loop] if len(added) > 1 else added[0]
        self.draft_stages = Dory2Stages(
            self, vllm_config, f"{self.prefix}.draft_stages", "dory2_draft", cache_indices
        )
        self.draft_loops = draft_loops
        self.draft_loop_counts = torch.full_like(self.default_loop_counts, draft_loops)

    @torch.no_grad()
    def build_loop_tables(self) -> None:
        """Precompute the conditioning vectors of every loop count from the current
        weights into ``self.conditioning`` (in place after the first call)."""
        config = self.config
        kmax = config.loop_conditioning_max_loops
        conds, steps = [], []
        for k in range(1, self.max_loops + 1):
            budget = min(k, kmax) / kmax
            for t in range(k + 1):
                conds.append(
                    self.loop_conditioner((t + 1) / k if t < k else 1.0, budget)
                )
                steps.append(t)
        sublayer_tables = {
            i: torch.stack(
                [_pack_sublayer(layer.loop_conditioning.vectors(c)) for c in conds]
            )
            for i, layer in enumerate(self.layers)
            if layer.loop_conditioning is not None
        }
        seam_table = torch.stack(
            [_pack_seam(self.loop_seam.vectors(c, t)) for c, t in zip(conds, steps)]
        )
        self.conditioning.update(sublayer_tables, seam_table)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _run(
        self,
        stages: Dory2Stages,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        loop_counts: torch.Tensor,
        num_loops: int,
    ) -> torch.Tensor:
        num_tokens = positions.shape[-1]
        hidden_states = stages.input_block(input_ids, positions, inputs_embeds)
        input_h = self.input_h[:num_tokens]
        state = self.state[:num_tokens]
        input_h.copy_(hidden_states)
        state.copy_(hidden_states)
        for loop in range(num_loops):
            state.copy_(stages.loops[loop](state, input_h, loop_counts))
        return stages.output_block(state, loop_counts)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_counts: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        """``loop_counts``: each token's loop count, or None to run every token at the
        engine-wide ``num_loops``. ``num_loops``: loops to run, at least the largest
        loop count (default: ``max_loops`` with ``loop_counts``).

        Loops past a token's own count leave its state unchanged. They run on its own
        (otherwise unused) per-loop caches, or, with loop-shared KV caches, rewrite its
        last loop's keys and values.
        """
        if loop_counts is None:
            loop_counts = self.default_loop_counts[: positions.shape[-1]]
            num_loops = self.num_loops
        elif num_loops is None:
            num_loops = self.max_loops
        return self._run(
            self.stages, input_ids, positions, inputs_embeds, loop_counts, num_loops
        )

    def forward_draft(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The model at ``draft_loops`` loops on the draft cache set."""
        assert self.draft_stages is not None and self.draft_loop_counts is not None
        loop_counts = self.draft_loop_counts[: positions.shape[-1]]
        return self._run(
            self.draft_stages,
            input_ids,
            positions,
            inputs_embeds,
            loop_counts,
            self.draft_loops,
        )


class Dory2ModelState(MambaHybridModelState):
    """Hybrid model state plus each request's loop count, delivered to the forward as
    a per-token ``loop_counts`` tensor (persistent, so CUDA graphs see each step's
    values)."""

    def __init__(self, vllm_config: VllmConfig, model: nn.Module, *args, **kwargs):
        super().__init__(vllm_config, model, *args, **kwargs)
        config = vllm_config.model_config.hf_config
        self.default_num_loops = config.n_recurrent_loops
        self.max_loops = config.n_recurrent_loops
        # Host copies, to pick each batch's loop count (the largest of its requests).
        self.num_loops_by_req: dict[str, int] = {}
        self.num_loops_by_slot_np = np.full(
            self.max_num_reqs, self.default_num_loops, dtype=np.int32
        )
        self.capture_num_loops = self.max_loops
        self.num_loops_by_slot = torch.full(
            (self.max_num_reqs,),
            self.default_num_loops,
            dtype=torch.int32,
            device=self.device,
        )
        self.loop_counts = torch.full(
            (self.max_num_tokens,),
            self.default_num_loops,
            dtype=torch.int32,
            device=self.device,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # Validated at admission (Dory2ForCausalLM.validate_sampling_params).
        num_loops = requested_num_loops(
            new_req_data.sampling_params, self.default_num_loops
        )
        self.num_loops_by_slot[req_index].fill_(num_loops)
        self.num_loops_by_slot_np[req_index] = num_loops
        self.num_loops_by_req[new_req_data.req_id] = num_loops

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.num_loops_by_req.pop(req_id, None)

    def cudagraph_variants(self) -> list[int]:
        # FULL graphs per loop count: a batch runs as many loops as its largest
        # loop count needs.
        return list(range(1, self.max_loops + 1))

    def cudagraph_variant(
        self, scheduler_output: SchedulerOutput, dummy_run: bool = False
    ) -> int:
        if dummy_run:
            return self.max_loops
        return max(
            (
                self.num_loops_by_req.get(req_id, self.default_num_loops)
                for req_id in scheduler_output.num_scheduled_tokens
            ),
            default=self.default_num_loops,
        )

    def prepare_capture_variant(self, variant: int) -> None:
        self.capture_num_loops = variant

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs, num_tokens = input_batch.num_reqs, input_batch.num_tokens
        slots = input_batch.idx_mapping_np[:num_reqs]
        loops = self.num_loops_by_slot_np[slots]
        if num_reqs and loops.min() == loops.max():
            # Every request runs the same loop count (the usual case): one fill
            # instead of an eager repeat_interleave (cumsum + gather) per step.
            self.loop_counts[:num_tokens].fill_(int(loops[0]))
        else:
            query_start_loc = input_batch.query_start_loc[: num_reqs + 1]
            self.loop_counts[:num_tokens] = torch.repeat_interleave(
                self.num_loops_by_slot[input_batch.idx_mapping[:num_reqs]],
                query_start_loc[1:] - query_start_loc[:-1],
                output_size=num_tokens,
            )
        # Padding tokens keep earlier (valid) loop counts.
        inputs["loop_counts"] = self.loop_counts[: input_batch.num_tokens_after_padding]
        inputs["num_loops"] = int(loops.max()) if num_reqs else self.default_num_loops
        return inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict:
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        inputs["loop_counts"] = self.loop_counts[:num_tokens]
        inputs["num_loops"] = self.capture_num_loops
        return inputs


class Dory2ForCausalLM(
    nn.Module,
    HasInnerState,
    IsHybrid,
    SupportsKVCacheGrouping,
    SupportsLoopDraft,
    ValidatesRequestParams,
):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    @classmethod
    def get_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec]:
        config: Dory2Config = vllm_config.model_config.hf_config
        if (
            config.recurrent_kv_cache_mode != "hybrid"
            or config.n_recurrent_loops <= 1
            or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        ):
            return default_get_kv_cache_groups(vllm_config, kv_cache_spec)

        # Unify page sizes across Mamba, FullAttention, and SlidingWindow layers.
        unified = unify_kv_cache_spec_page_size(dict(kv_cache_spec))

        n_in, n_rec, n_loops = (
            config.n_input_layers,
            config.n_recurrent_layers,
            config.n_recurrent_loops,
        )
        rec_attn_layers = [
            i
            for i in range(n_in, n_in + n_rec)
            if config.layer_types[i] == "full_attention"
        ]

        # Match layer names by their logical cache layer index (prefix-agnostic).
        by_layer_idx: dict[int, str] = {}
        for name in unified:
            if ".layers." in name and name.endswith(".mixer.attn"):
                by_layer_idx[extract_layer_index(name)] = name

        global_names = [
            by_layer_idx[i + (n_loops - 1) * n_rec] for i in rec_attn_layers
        ]
        local_groups: list[list[str]] = [
            [by_layer_idx[i + loop * n_rec] for i in rec_attn_layers]
            for loop in range(n_loops - 1)
        ]
        local_name_set = {n for grp in local_groups for n in grp}

        # Group all non-local layers (Mamba + FullAttention + optional draft) with
        # vLLM's standard planner, then place the global recurrent attention layers
        # at slots 0..len(rec_attn_layers)-1 so every local loop group overlays the
        # exact same byte offsets in the shared KV backing allocation.
        base_spec = {k: v for k, v in unified.items() if k not in local_name_set}
        base_groups = default_get_kv_cache_groups(vllm_config, base_spec)
        global_set = set(global_names)
        aligned_groups: list[KVCacheGroupSpec] = []
        aligned_found = False
        for g in base_groups:
            if global_set.issubset(g.layer_names):
                reordered = global_names + [
                    n for n in g.layer_names if n not in global_set
                ]
                aligned_groups.append(
                    KVCacheGroupSpec(
                        reordered,
                        g.kv_cache_spec,
                        role=g.role,
                        is_eagle_group=g.is_eagle_group,
                        host_resident=g.host_resident,
                    )
                )
                aligned_found = True
            else:
                aligned_groups.append(g)
        assert aligned_found, (
            "Failed to locate global recurrent attention layers in a single "
            "FullAttention KV cache group for hybrid block-table aliasing."
        )

        for grp_names in local_groups:
            aligned_groups.append(
                KVCacheGroupSpec(grp_names, unified[grp_names[0]])
            )
        return aligned_groups

    @staticmethod
    def get_model_state_cls() -> type[Dory2ModelState]:
        return Dory2ModelState

    @classmethod
    def validate_sampling_params(
        cls, params: SamplingParams, vllm_config: VllmConfig
    ) -> None:
        extra = params.extra_args or {}
        if NUM_LOOPS_ARG not in extra:
            return
        config = vllm_config.model_config.hf_config
        num_loops = extra[NUM_LOOPS_ARG]
        parameter = f"extra_args.{NUM_LOOPS_ARG}"
        if (
            isinstance(num_loops, bool)
            or not isinstance(num_loops, int)
            or not 1 <= num_loops <= config.n_recurrent_loops
        ):
            raise VLLMValidationError(
                f"{parameter} must be an integer in [1, {config.n_recurrent_loops}] "
                "(the engine's n_recurrent_loops).",
                parameter=parameter,
                value=num_loops,
            )
        if (
            num_loops != config.n_recurrent_loops
            and config.recurrent_kv_cache_mode == "hybrid"
        ):
            raise VLLMValidationError(
                f"Per-request {parameter} ({num_loops}) != n_recurrent_loops "
                f"({config.n_recurrent_loops}) is not yet supported with "
                "recurrent_kv_cache_mode='hybrid'.",
                parameter=parameter,
                value=num_loops,
            )
        if (
            num_loops != config.n_recurrent_loops
            and not vllm_config.use_v2_model_runner
        ):
            raise VLLMValidationError(
                f"{parameter} other than the engine's n_recurrent_loops "
                f"({config.n_recurrent_loops}) needs the V2 model runner.",
                parameter=parameter,
                value=num_loops,
            )

    @classmethod
    def prefix_cache_salt(
        cls, params: SamplingParams, vllm_config: VllmConfig
    ) -> str | None:
        # Cached states depend on the request's loop count.
        config = vllm_config.model_config.hf_config
        return f"dory2_loops={requested_num_loops(params, config.n_recurrent_loops)}"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Dory2Config = vllm_config.model_config.hf_config
        if vllm_config.cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Dory2.0 supports mamba_cache_mode 'none' and 'align', not 'all'."
            )
        if (
            config.recurrent_kv_cache_mode == "hybrid"
            and config.n_recurrent_loops > 1
            and vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        ):
            raise ValueError(
                "Dory2.0 recurrent_kv_cache_mode='hybrid' requires the hybrid KV "
                "cache manager (cannot be used with disable_hybrid_kv_cache_manager)."
            )
        self.config = config
        self.model = Dory2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            bias=False,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        if config.per_tensor_quantization:
            _install_per_matrix_weights(self, vllm_config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        loop_counts: torch.Tensor | None = None,
        num_loops: int | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            loop_counts,
            num_loops,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def add_draft_cache_set(self, vllm_config: VllmConfig, draft_loops: int) -> None:
        self.model.add_draft_cache_set(vllm_config, draft_loops)

    def forward_draft(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.forward_draft(input_ids, positions, inputs_embeds)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        config = vllm_config.model_config.hf_config
        spec = vllm_config.speculative_config
        return MambaStateShapeCalculator.gated_delta_product_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_num_householder,
            config.linear_conv_kernel_dim,
            spec.num_speculative_tokens if spec else 0,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.config.per_tensor_quantization:
            loaded = _load_per_matrix_weights(self, weights)
            self.model.build_loop_tables()
            return loaded
        params = dict(self.named_parameters())
        layer_types = self.config.layer_types
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith("model.layers.") and ".mixer." in name:
                layer_idx = extract_layer_index(name)
                layer_type = layer_types[layer_idx]
                stem, _, leaf = name.rpartition(".mixer.")
                role = leaf.split(".")[0]
                if (
                    layer_type == "linear_attention"
                    and role.endswith("_proj")
                    and role[0] in "zvkqba"
                    and len(role) == 6
                ):
                    mixer = self.model.layers[layer_idx].mixer
                    mixer.load_in_proj_weight(role[0], weight)
                    loaded.add(f"{stem}.mixer.in_proj.weight")
                    continue
                if layer_type == "full_attention" and role in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                ):
                    param_name = f"{stem}.mixer.qkv_proj.weight"
                    param = params[param_name]
                    param.weight_loader(param, weight, role[0])
                    loaded.add(param_name)
                    continue
            if name not in params:
                raise KeyError(
                    f"Checkpoint tensor {name} has no parameter in Dory2ForCausalLM."
                )
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        self.model.build_loop_tables()
        return loaded
