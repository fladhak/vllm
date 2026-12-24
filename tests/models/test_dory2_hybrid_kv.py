# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.dory2 import (
    Dory2ForCausalLM,
    dory2_cache_layer_indices,
    dory2_hybrid_kv_cache,
)
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.configs.dory2 import Dory2Config
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    SlidingWindowSpec,
)


def _mock_vllm_config(
    n_recurrent_loops: int = 4,
    cache_mode: str = "hybrid",
    local_window: int = 512,
    disable_hybrid: bool = False,
) -> SimpleNamespace:
    hf_config = Dory2Config(
        n_recurrent_loops=n_recurrent_loops,
        recurrent_kv_cache_mode=cache_mode,
        recurrent_kv_local_window=local_window,
    )
    cache_cfg = CacheConfig(
        mamba_cache_mode="none",
        enable_prefix_caching=False,
    )
    cache_cfg.kv_cache_layout = "LBNHC"
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=disable_hybrid),
        cache_config=cache_cfg,
        compilation_config=SimpleNamespace(
            static_forward_context={},
        ),
    )


def test_dory2_hybrid_kv_cache_layer_selection():
    cfg = Dory2Config(n_recurrent_loops=4, recurrent_kv_cache_mode="hybrid")
    rec_attn = [
        i
        for i in range(cfg.num_hidden_layers)
        if dory2_hybrid_kv_cache(cfg, i)
    ]
    # Dory 2.0 has 3 recurrent full-attention layers inside [n_input, n_input + n_rec)
    assert len(rec_attn) == 3
    for i in rec_attn:
        assert cfg.n_input_layers <= i < cfg.n_input_layers + cfg.n_recurrent_layers
        assert cfg.layer_types[i] == "full_attention"
        # All 4 loop cache indices are created (0..2 local sliding window, 3 global)
        indices = dory2_cache_layer_indices(cfg, i, cfg.n_recurrent_loops)
        assert len(indices) == 4
        assert indices == [i + loop * cfg.n_recurrent_layers for loop in range(4)]

    # With n_recurrent_loops == 1, hybrid degrades cleanly (no local caches needed)
    cfg1 = Dory2Config(n_recurrent_loops=1, recurrent_kv_cache_mode="hybrid")
    assert not any(
        dory2_hybrid_kv_cache(cfg1, i) for i in range(cfg1.num_hidden_layers)
    )


def test_dory2_hybrid_kv_cache_groups_align_global_and_local_slots():
    vllm_config = _mock_vllm_config(
        n_recurrent_loops=4, cache_mode="hybrid", local_window=512
    )
    cfg: Dory2Config = vllm_config.model_config.hf_config
    n_in, n_rec, n_loops = (
        cfg.n_input_layers,
        cfg.n_recurrent_layers,
        cfg.n_recurrent_loops,
    )
    kv_spec: dict[str, object] = {}
    rec_attn_layers: list[int] = []

    for i, lt in enumerate(cfg.layer_types):
        if lt == "mlp":
            continue
        indices = dory2_cache_layer_indices(cfg, i, n_loops)
        if lt == "linear_attention":
            for idx in indices:
                kv_spec[f"model.layers.{idx}.mixer.attn"] = MambaSpec(
                    shapes=((4, 64), (16, 64, 32)),
                    dtypes=(torch.float32, torch.float32),
                    block_size=16,
                    mamba_type="mamba2",
                )
        elif dory2_hybrid_kv_cache(cfg, i):
            rec_attn_layers.append(i)
            for loop, idx in enumerate(indices):
                name = f"model.layers.{idx}.mixer.attn"
                if loop < n_loops - 1:
                    kv_spec[name] = SlidingWindowSpec(
                        block_size=16,
                        num_kv_heads=cfg.num_key_value_heads,
                        head_size=cfg.head_dim,
                        dtype=torch.bfloat16,
                        sliding_window=cfg.recurrent_kv_local_window,
                    )
                else:
                    kv_spec[name] = FullAttentionSpec(
                        block_size=16,
                        num_kv_heads=cfg.num_key_value_heads,
                        head_size=cfg.head_dim,
                        dtype=torch.bfloat16,
                    )
        else:
            for idx in indices:
                kv_spec[f"model.layers.{idx}.mixer.attn"] = FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_size=cfg.head_dim,
                    dtype=torch.bfloat16,
                )

    groups = Dory2ForCausalLM.get_kv_cache_groups(vllm_config, kv_spec)

    expected_global = [
        f"model.layers.{i + (n_loops - 1) * n_rec}.mixer.attn"
        for i in rec_attn_layers
    ]
    full_groups = [
        g for g in groups if isinstance(g.kv_cache_spec, FullAttentionSpec)
    ]
    sw_groups = [
        g for g in groups if isinstance(g.kv_cache_spec, SlidingWindowSpec)
    ]

    assert len(full_groups) == 1
    assert len(sw_groups) == n_loops - 1

    # Global recurrent layers MUST sit at positions 0..len(rec_attn)-1 of the full group
    # so every local sliding-window loop group aligns to the exact same byte offsets.
    assert full_groups[0].layer_names[: len(expected_global)] == expected_global
    for loop, grp in enumerate(sw_groups):
        expected_local = [
            f"model.layers.{i + loop * n_rec}.mixer.attn"
            for i in rec_attn_layers
        ]
        assert grp.layer_names == expected_local
        assert grp.kv_cache_spec.page_size_bytes == full_groups[0].kv_cache_spec.page_size_bytes


def test_dory2_hybrid_rejects_mismatched_per_request_num_loops():
    vllm_config = _mock_vllm_config(n_recurrent_loops=4, cache_mode="hybrid")
    # Matching default loop count passes
    Dory2ForCausalLM.validate_sampling_params(
        SamplingParams(extra_args={"num_loops": 4}), vllm_config
    )
    # Smaller loop count fails fast under hybrid mode
    with pytest.raises(VLLMValidationError, match="hybrid"):
        Dory2ForCausalLM.validate_sampling_params(
            SamplingParams(extra_args={"num_loops": 2}), vllm_config
        )
