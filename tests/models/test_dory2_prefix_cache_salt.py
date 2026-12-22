# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

from vllm.model_executor.models.dory2 import Dory2ForCausalLM
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.configs.dory2 import Dory2Config


def _vllm_config(n_recurrent_loops: int) -> SimpleNamespace:
    config = Dory2Config(n_recurrent_loops=n_recurrent_loops)
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=config))


def test_prefix_cache_salt_separates_loop_counts():
    vllm_config = _vllm_config(4)
    salts = {
        k: Dory2ForCausalLM.prefix_cache_salt(
            SamplingParams(extra_args={"num_loops": k}), vllm_config
        )
        for k in (1, 2, 3, 4)
    }
    assert len(set(salts.values())) == 4
    # A request without a loop count runs (and caches) at the engine's default.
    default = Dory2ForCausalLM.prefix_cache_salt(SamplingParams(), vllm_config)
    assert default == salts[4]
