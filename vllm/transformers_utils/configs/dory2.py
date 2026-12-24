# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dory2.0: a looped (latent-recurrent) hybrid of gated delta product and attention
layers.

Dory2.0 stacks one residual sublayer per entry of ``layer_types`` (``linear_attention``:
gated delta product mixer, ``full_attention``: grouped-query attention without
positional embedding, ``mlp``: squared-ReLU MLP), split into an input block, a
recurrent block and an output block. The recurrent block runs ``n_recurrent_loops``
times on a latent state:

- the state starts as the input block's output ``h``; each loop runs the recurrent
  block on ``state + h`` (on loops after the first, through a conditioned RMSNorm
  entry, plus a conditioned mix of ``h``);
- the state update is ``state + beta * (out - state)`` with ``beta = sigmoid(W x + b) *
  softplus(base_alpha_raw)`` (``x`` = the loop input), followed by a conditioned exit
  gate;
- every recurrent- and output-block sublayer is loop-conditioned (AdaLN): its pre-norm
  output is scaled and shifted, mixed through a gated low-rank adapter
  (``loop_adapter_rank``), and its branch output is gated, all as functions of a
  conditioning vector of the loop's progress ``t / K`` and budget
  ``min(K, loop_conditioning_max_loops) / loop_conditioning_max_loops``.

``n_recurrent_loops`` is both the engine's default loop count and the largest loop
count a request may select (``SamplingParams.extra_args["num_loops"]``); it sizes the
per-loop caches. Raise it with ``hf_overrides`` to serve deeper requests.

``recurrent_kv_cache_mode``: which loops of the recurrent block's attention layers keep
a KV cache: ``"per_loop"`` (one cache per loop, exact) or ``"last_loop"`` (one cache,
holding the last loop's keys and values, so the KV cache has the same size at any loop
count).

Field names follow the canonical Dory2.0 checkpoint format; legacy checkpoints
(``hybrid_layer_pattern``, ``num_loops``, ``kv_cache_loops``, ``loop_cond_*``, ...) must be
converted to them.
"""

from typing import Any

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig

DORY2_LAYER_TYPES = ("linear_attention", "full_attention", "mlp")
DORY2_RECURRENT_KV_CACHE_MODES = ("per_loop", "last_loop", "hybrid")


@strict
class Dory2Config(PreTrainedConfig):
    model_type = "dory2"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] | None = None
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    recurrent_kv_cache_mode: str = "per_loop"
    recurrent_kv_local_window: int = 2048
    per_tensor_quantization: dict[str, Any] | None = None
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = False
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    pad_token_id: int | None = 11

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            pattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
            kinds = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
            self.layer_types = [kinds[kind] for kind in pattern]
        super().__post_init__(**kwargs)

    def validate_layer_type(self):
        if self.layer_types is None or len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - set(DORY2_LAYER_TYPES):
            raise ValueError(
                "Dory2.0 layers must be linear_attention, full_attention, or mlp"
            )

    def validate_architecture(self):
        legacy = {
            "hybrid_layer_pattern",
            "num_input_layers",
            "num_recurrent_layers",
            "num_output_layers",
            "num_loops",
            "max_loops",
            "kv_cache_loops",
            "loop_cond_dim",
            "loop_cond_max_loops",
            "loop_cond_lowrank_dim",
            "loop_cond_input_mix",
        }
        if legacy.intersection(vars(self)):
            raise ValueError(
                "Convert legacy configs to the canonical field names"
            )
        partitions = (
            self.n_input_layers,
            self.n_recurrent_layers,
            self.n_output_layers,
        )
        if min(partitions) < 0 or sum(partitions) != self.num_hidden_layers:
            raise ValueError("Dory2.0 layer partitions must sum to num_hidden_layers")
        if self.n_recurrent_layers < 1 or self.n_recurrent_loops < 1:
            raise ValueError(
                "n_recurrent_layers and n_recurrent_loops must be positive"
            )
        if self.recurrent_kv_cache_mode not in DORY2_RECURRENT_KV_CACHE_MODES:
            raise ValueError(
                "recurrent_kv_cache_mode must be per_loop, last_loop, or hybrid"
            )
        if (
            self.recurrent_kv_cache_mode == "hybrid"
            and self.recurrent_kv_local_window < 1
        ):
            raise ValueError(
                "recurrent_kv_local_window must be >= 1 when recurrent_kv_cache_mode is hybrid"
            )
        dimensions = (
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.linear_num_value_heads,
            self.linear_value_head_dim,
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            self.linear_num_householder,
            self.loop_conditioning_hidden_size,
            self.loop_conditioning_max_loops,
        )
        if min(dimensions) <= 0:
            raise ValueError("Dory2.0 dimensions must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            )
        if self.linear_conv_kernel_dim not in (2, 3, 4):
            raise ValueError("linear_conv_kernel_dim must be 2, 3, or 4")
        if self.loop_conditioning_hidden_size % 2 or self.loop_adapter_rank < 0:
            raise ValueError(
                "Loop conditioning size must be even and adapter rank nonnegative"
            )
        if self.hidden_act != "relu2" or self.rms_norm_eps <= 0:
            raise ValueError("Dory2.0 requires relu2 and positive rms_norm_eps")

    def validate_per_tensor_quantization(self):
        marker = self.per_tensor_quantization
        if marker is None:
            return
        if (
            type(marker.get("version")) is not int
            or marker["version"] != 1
            or not isinstance(marker.get("allocation"), str)
            or not marker["allocation"]
        ):
            raise ValueError(
                "per_tensor_quantization requires version 1 and an allocation filename"
            )
