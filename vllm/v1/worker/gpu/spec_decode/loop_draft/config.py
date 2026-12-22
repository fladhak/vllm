# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class LoopDraftSpeculatorConfig(SpeculatorConfig):
    """Self-speculation for looped models: the target drafts with its own weights
    at ``draft_loops`` loops, on a cache set of its own (no draft checkpoint, no
    draft KV cache from the runner, no extra lookahead slots)."""

    base_method = "loop_draft"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.loop_draft.speculator.LoopDraftSpeculator"
    )
    supported_options = frozenset(
        {"draft_loops", "loop_draft_fuse_drafts", "loop_draft_fuse_seed_metadata"}
    )

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if spec.draft_loops is None:
            spec.draft_loops = 1
        target = spec.target_model_config
        if target is None:
            # Leave automatic values unresolved until the target is available.
            return
        is_dory2 = target.hf_config.model_type == "dory2"
        for option in ("loop_draft_fuse_drafts", "loop_draft_fuse_seed_metadata"):
            value = getattr(spec, option)
            if value is None:
                setattr(spec, option, is_dory2)
            elif value and not is_dory2:
                raise ValueError(f"{option}=True requires a Dory2 target.")

    def hash_factors(self) -> list[bool | None]:
        # These switches change draft graph capture and recurrent metadata work.
        return [
            self.spec_config.loop_draft_fuse_drafts,
            self.spec_config.loop_draft_fuse_seed_metadata,
        ]
