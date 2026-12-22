# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Self-speculation for looped models (``method="loop_draft"``): the target model
drafts with its own weights at ``draft_loops`` loops, on a cache set of its own.

Drafting follows the schedule of ``TargetDependentARSpeculator``: a first pass over the
target's batch with the tokens shifted by one, then single-token steps. The first pass
therefore shares the target's batch shape and attention metadata, and both run in CUDA
graphs.

Recurrent (mamba-like) drafter layers keep the verified state for the next round: their
first pass leaves it where the target's own verification would (the state slot of the
last accepted position, and the conv window at that offset of the first slot), so the
single-token steps run on another slot ("chain slot") seeded from it.

With prefix caching (``mamba_cache_mode="align"``) a request's state slots are the
aligned window of its block table (the current state block, then one block per
speculative token), as the target's own spec decode uses them: the first pass runs on
the target's aligned indices, and the chain slot is one of the window's speculative
blocks, so drafting never writes the retained prefix-checkpoint blocks. The drafter's
recurrent states live in its own cache tensors, so drafts never touch the target's
states, and the outputs stay those of the target.
"""

from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.interfaces import SupportsLoopDraft, supports_loop_draft
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridAttnMetadata,
    MambaHybridModelState,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup


class LoopDraftModel(nn.Module):
    """The drafter: the target's draft forward. Holds the target without registering
    it, so its weights are neither duplicated nor reloaded."""

    def __init__(self, target: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "target", target)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.target.forward_draft(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.target.compute_logits(hidden_states)

    def embed_input_ids(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.target.embed_input_ids(input_ids)


class LoopDraftSpeculator(TargetDependentARSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_loops = self.speculative_config.draft_loops
        assert draft_loops is not None
        self.draft_loops = draft_loops
        mamba_cache_mode = vllm_config.cache_config.mamba_cache_mode
        if mamba_cache_mode not in (None, "none", "align"):
            raise NotImplementedError(
                f"loop_draft supports mamba_cache_mode 'none' and 'align', not "
                f"{mamba_cache_mode!r}."
            )
        # Prefix caching: state slots are each request's aligned block window.
        self.align_mode = mamba_cache_mode == "align"
        # Rows whose first pass ran as prefill (state in the first slot).
        self.is_prefill_row = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self.is_prefill_row_np = np.zeros(self.max_num_reqs, dtype=bool)
        # KV cache groups of recurrent drafter layers, with their chain block tables
        # (align mode: aligned state windows, [max_num_reqs, 1 + num_spec_blocks]).
        self.recurrent_layers: dict[int, list[AttentionLayerBase]] = {}
        self.chain_block_tables: dict[int, torch.Tensor] = {}
        self.fuse_seed_metadata = self.speculative_config.loop_draft_fuse_seed_metadata
        self.seed_metadata: dict[int, torch.Tensor] = {}
        # Align mode: the drafter's GDN metadata builders of each recurrent group.
        self.recurrent_builders: dict[int, list[Any]] = {}
        # Draft decode steps as single-token spec decodes with no drafts (one accepted
        # token, zero draft tokens per row): the layout their FULL graphs are captured
        # with (GDN's build_for_cudagraph_capture), so replay reads the buffers each
        # step's build fills. The recurrent state stays in each row's first slot.
        self.draft_step_metadata = MambaHybridAttnMetadata(
            is_prefilling=self.draft_is_prefilling,
            num_accepted_tokens=torch.ones(
                self.max_num_reqs, dtype=torch.int32, device=device
            ),
            num_decode_draft_tokens_cpu=torch.zeros(
                self.max_num_reqs, dtype=torch.int32
            ),
        )

    def _configure_decode_metadata_update(self) -> None:
        # Dory's single-token recurrent steps use one fixed chain slot. Refresh
        # their shared builder buffers inside the fused graph before the first
        # step, since draft prefill overwrites those buffers between rounds.
        if (
            not self.speculative_config.loop_draft_fuse_drafts
            or self.vllm_config.model_config.hf_config.model_type != "dory2"
        ):
            self.supports_decode_metadata_update = False
            return
        super()._configure_decode_metadata_update()

    def _generate_fused_drafts(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if attn_metadata is not None:
            seen: set[int] = set()
            for group_id in self.recurrent_layers:
                for group in self.attn_groups[group_id]:
                    metadata = attn_metadata[group.layer_names[0]]
                    if id(metadata) in seen:
                        continue
                    seen.add(id(metadata))
                    refresh_chain_decode_metadata(
                        metadata,
                        self.chain_block_tables[group_id],
                        self.input_buffers.query_start_loc,
                    )
        super()._generate_fused_drafts(
            num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs
        )

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        if not supports_loop_draft(target_model):
            raise ValueError(
                f"{type(target_model).__name__} does not support loop_draft "
                "(SupportsLoopDraft)."
            )
        target_loops = getattr(
            self.vllm_config.model_config.hf_config, "n_recurrent_loops", None
        )
        if target_loops is not None and self.draft_loops >= target_loops:
            raise ValueError(
                f"draft_loops ({self.draft_loops}) must be below the target's "
                f"n_recurrent_loops ({target_loops})."
            )
        # The draft caches are created like the model's own layers.
        with (
            set_current_vllm_config(self.vllm_config),
            set_default_torch_dtype(self.vllm_config.model_config.dtype),
            torch.device(self.device),
        ):
            cast(SupportsLoopDraft, target_model).add_draft_cache_set(
                self.vllm_config, self.draft_loops
            )
        return LoopDraftModel(target_model)

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
        )
        self.model_state = model_state
        layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            if not isinstance(group.kv_cache_spec, MambaSpec):
                continue
            names = [n for n in group.layer_names if n in self.draft_attn_layer_names]
            if names:
                self.recurrent_layers[group_id] = [layers[n] for n in names]
                table = block_tables.input_block_tables[group_id]
                if self.align_mode:
                    width = 1 + group.kv_cache_spec.num_speculative_blocks
                    table = table[:, :width]
                self.chain_block_tables[group_id] = torch.full_like(
                    table, NULL_BLOCK_ID
                )
                if self.fuse_seed_metadata:
                    self.seed_metadata[group_id] = torch.empty(
                        (4, table.shape[0]), dtype=torch.int64, device=table.device
                    )
                self.recurrent_builders[group_id] = [
                    builder
                    for attn_group in self.attn_groups[group_id]
                    for builder in attn_group.metadata_builders
                ]
        # Each recurrent group of the drafter builds its own metadata, into its own
        # FULL graph buffers: shared metadata re-gathers the other groups' state
        # indices outside those buffers, so draft decode graphs would replay them as
        # captured instead of on the chain slots.
        for attn_groups in self.attn_groups:
            for attn_group in attn_groups:
                if isinstance(attn_group.kv_cache_spec, MambaSpec):
                    for builder in attn_group.metadata_builders:
                        builder.supports_update_block_table = False
        if self.recurrent_layers and self.num_speculative_steps > 1:
            # The chain slot must differ from the first slot and the accepted one.
            num_slots = 1 + self.num_speculative_steps
            assert num_slots >= 3, num_slots

    @torch.inference_mode()
    def propose(self, input_batch: InputBatch, *args: Any, **kwargs: Any):
        num_reqs = input_batch.num_reqs
        if self.recurrent_layers:
            # Rows that ran as prefill in the target's recurrent metadata (as in
            # MambaHybridModelState.prepare_attn) keep their state in the first slot.
            prefill = input_batch.is_prefilling_np[:num_reqs].copy()
            if input_batch.prefill_runs_as_decode_np is not None:
                prefill &= ~input_batch.prefill_runs_as_decode_np[:num_reqs]
            self.is_prefill_row_np[:num_reqs] = prefill
            self.is_prefill_row_np[num_reqs:] = False
            self.is_prefill_row.copy_(torch.from_numpy(self.is_prefill_row_np))
        return super().propose(input_batch, *args, **kwargs)

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super()._prefill(num_reqs, num_tokens, attn_metadata, *args, **kwargs)
        # Dummy runs without attention (profiling) have no caches to seed.
        if (
            attn_metadata is not None
            and self.recurrent_layers
            and self.num_speculative_steps > 1
        ):
            self._seed_chain_slots(num_reqs)

    def _seed_chain_slots(self, num_reqs: int) -> None:
        """Copy each request's verified recurrent state (and conv window) into its
        chain slot, and point the chain block tables' first column at it."""
        if self.fuse_seed_metadata:
            self._seed_chain_slots_fused(num_reqs)
            return
        # Position of the last accepted token within each request's first pass
        # (0 for prefill rows, whose state is in the first slot; decode rows
        # without drafts have one token, so 0 as well).
        offsets = self.last_token_indices[
            :num_reqs
        ] - self.input_buffers.query_start_loc[:num_reqs].to(torch.int64)
        offsets = torch.where(self.is_prefill_row[:num_reqs], 0, offsets)
        # In range for real batches; keeps capture and dummy batches in bounds.
        offsets = offsets.clamp(0, self.num_speculative_steps)
        chain = torch.where(offsets == 1, 2, 1)
        real = self.idx_mapping[:num_reqs] >= 0
        aligned = self._aligned_state_indices(num_reqs) if self.align_mode else None
        for group_id, layers in self.recurrent_layers.items():
            if aligned is not None:
                # The aligned window the first pass ran on (the target's own).
                table = aligned[group_id]
            else:
                table = self.block_tables.input_block_tables[group_id][:num_reqs]
            chain_table = self.chain_block_tables[group_id]
            # Padding rows hold stale block ids: send them to the null block.
            accepted_slot = torch.where(
                real, table.gather(1, offsets[:, None]).squeeze(1), 0
            )
            first_slot = torch.where(real, table[:, 0], 0)
            chain_slot = torch.where(
                real, table.gather(1, chain[:, None]).squeeze(1), 0
            )
            chain_table[:num_reqs].copy_(table)
            chain_table[:num_reqs, 0] = chain_slot
            # The draft decode steps may pad past num_reqs (their graph sizes differ
            # from an eager first pass): send those rows to the null block too, not
            # to the slots of earlier batches, which may since belong to others.
            chain_table[num_reqs:] = NULL_BLOCK_ID
            for layer in layers:
                seed_chain_slot(
                    layer.kv_cache[0],
                    layer.kv_cache[1],
                    accepted_slot,
                    first_slot,
                    chain_slot,
                    offsets,
                    self.num_speculative_steps,
                )

    def _seed_chain_slots_fused(self, num_reqs: int) -> None:
        aligned = self._aligned_state_indices(num_reqs) if self.align_mode else None
        for group_id, layers in self.recurrent_layers.items():
            table = (
                aligned[group_id]
                if aligned is not None
                else self.block_tables.input_block_tables[group_id][:num_reqs]
            )
            metadata = self.seed_metadata[group_id]
            prepare_chain_slots(
                table,
                self.chain_block_tables[group_id],
                metadata,
                self.last_token_indices,
                self.input_buffers.query_start_loc,
                self.is_prefill_row,
                self.idx_mapping,
                num_reqs,
                self.num_speculative_steps,
            )
            for layer in layers:
                seed_chain_slot(
                    layer.kv_cache[0],
                    layer.kv_cache[1],
                    metadata[0, :num_reqs],
                    metadata[1, :num_reqs],
                    metadata[2, :num_reqs],
                    metadata[3, :num_reqs],
                    self.num_speculative_steps,
                )

    def _aligned_state_indices(self, num_reqs: int) -> dict[int, torch.Tensor]:
        """Each recurrent group's aligned state window of this step's batch, as the
        first pass used it (``MambaHybridModelState.prepare_attn`` computed it for this
        batch into a persistent buffer, so CUDA graphs read each step's values)."""
        model_state = self.model_state
        assert isinstance(model_state, MambaHybridModelState)
        ctx = model_state._mamba_ctx
        assert ctx is not None and ctx.aligned_state_indices is not None, (
            "loop_draft with mamba_cache_mode='align' needs the hybrid model state's "
            "aligned state indices"
        )
        group_ids = model_state._mamba_group_ids
        return {
            group_id: ctx.aligned_state_indices[group_ids.index(group_id), :num_reqs]
            for group_id in self.recurrent_layers
        }

    def _build_uniform_attn_metadata(self, *args: Any, **kwargs: Any):
        # Single-token draft steps: recurrent groups run on the chain slots.
        if self.align_mode:
            # The GDN builders read aligned windows instead of block tables.
            for group_id, builders in self.recurrent_builders.items():
                for builder in builders:
                    builder.mamba_aligned_state_indices = self.chain_block_tables[
                        group_id
                    ]
        elif self.chain_block_tables:
            kwargs["block_tables"] = [
                self.chain_block_tables.get(group_id, table)
                for group_id, table in enumerate(self.block_tables.input_block_tables)
            ]
        if self.recurrent_layers:
            kwargs["model_specific_attn_metadata"] = self.draft_step_metadata
        return super()._build_uniform_attn_metadata(*args, **kwargs)


@triton.jit
def _refresh_chain_decode_metadata_kernel(
    chain_table,
    query_start_loc,
    state_indices,
    sequence_masks,
    token_indices,
    spec_query_start_loc,
    accepted,
    TABLE_STRIDE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    NUM_COLS: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // NUM_COLS
    col = i % NUM_COLS
    state = tl.load(
        chain_table + row * TABLE_STRIDE + col, mask=row < NUM_ROWS, other=0
    )
    tl.store(state_indices + row * STATE_STRIDE + col, state, mask=row < NUM_ROWS)
    query = tl.load(query_start_loc + i, mask=i <= NUM_ROWS, other=0)
    next_query = tl.load(query_start_loc + i + 1, mask=i < NUM_ROWS, other=0)
    tl.store(spec_query_start_loc + i, query, mask=i <= NUM_ROWS)
    tl.store(sequence_masks + i, next_query > query, mask=i < NUM_ROWS)
    tl.store(accepted + i, 1, mask=i < NUM_ROWS)
    tl.store(token_indices + i, i, mask=i < NUM_TOKENS)


def refresh_chain_decode_metadata(
    metadata: Any,
    chain_table: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Restore the single-token GDN layout after draft prefill used its buffers."""
    assert metadata.num_prefills == 0 and metadata.num_decodes == 0
    assert metadata.uniform_spec_sequence_length == 1
    states = metadata.spec_state_indices_tensor
    assert states is not None and states.stride(1) == 1
    rows, cols = states.shape
    tokens = metadata.spec_token_indx.numel()
    block = 256
    _refresh_chain_decode_metadata_kernel[
        (triton.cdiv(max(rows * cols, rows + 1, tokens), block),)
    ](
        chain_table,
        query_start_loc,
        states,
        metadata.spec_sequence_masks,
        metadata.spec_token_indx,
        metadata.spec_query_start_loc,
        metadata.num_accepted_tokens,
        TABLE_STRIDE=chain_table.stride(0),
        STATE_STRIDE=states.stride(0),
        NUM_ROWS=rows,
        NUM_COLS=cols,
        NUM_TOKENS=tokens,
        BLOCK=block,
    )


@triton.jit
def _seed_chain_slot_kernel(
    ssm_state,
    conv_state,
    accepted_slot,
    first_slot,
    chain_slot,
    offsets,
    stride_ssm_slot,
    stride_conv_slot,
    stride_conv_dim,
    stride_conv_tok,
    SSM_NUMEL: tl.constexpr,
    CONV_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(accepted_slot + req).to(tl.int64)
    first = tl.load(first_slot + req).to(tl.int64)
    dst = tl.load(chain_slot + req).to(tl.int64)
    offset = tl.load(offsets + req).to(tl.int64)
    # Recurrent state: the accepted slot's, whole.
    m = idx < SSM_NUMEL
    v = tl.load(ssm_state + src * stride_ssm_slot + idx, mask=m)
    tl.store(ssm_state + dst * stride_ssm_slot + idx, v, mask=m)
    # Conv window: columns offset .. offset + WINDOW - 1 of the first slot.
    j = idx - SSM_NUMEL
    m = (j >= 0) & (j < CONV_DIM * WINDOW)
    d = j // WINDOW
    t = j % WINDOW
    v = tl.load(
        conv_state
        + first * stride_conv_slot
        + d * stride_conv_dim
        + (offset + t) * stride_conv_tok,
        mask=m,
    )
    tl.store(
        conv_state + dst * stride_conv_slot + d * stride_conv_dim + t * stride_conv_tok,
        v,
        mask=m,
    )


def seed_chain_slot(
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    accepted_slot: torch.Tensor,
    first_slot: torch.Tensor,
    chain_slot: torch.Tensor,
    offsets: torch.Tensor,
    num_speculative_tokens: int,
) -> None:
    """Seed each request's chain slot of one recurrent layer: the recurrent state of
    ``accepted_slot`` and the conv window at ``offsets`` of ``first_slot`` (spec-decode
    conv layout: ``width - 1 + num_speculative_tokens`` columns per slot)."""
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)  # [slots, dim, columns] view
    assert ssm_state[0].is_contiguous()
    num_reqs = accepted_slot.shape[0]
    ssm_numel = ssm_state[0].numel()
    conv_dim = conv_state.shape[1]
    window = conv_state.shape[2] - num_speculative_tokens
    block = 1024
    grid = (num_reqs, triton.cdiv(ssm_numel + conv_dim * window, block))
    _seed_chain_slot_kernel[grid](
        ssm_state,
        conv_state,
        accepted_slot,
        first_slot,
        chain_slot,
        offsets,
        ssm_state.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        SSM_NUMEL=ssm_numel,
        CONV_DIM=conv_dim,
        WINDOW=window,
        BLOCK=block,
    )


@triton.jit
def _prepare_chain_slots_kernel(
    table,
    chain_table,
    metadata,
    last_token_indices,
    query_start_loc,
    is_prefill_row,
    idx_mapping,
    num_reqs,
    table_stride,
    chain_stride,
    metadata_stride,
    WIDTH: tl.constexpr,
    GAMMA: tl.constexpr,
    NULL_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    present = req < num_reqs
    last = tl.load(last_token_indices + req, present, other=0).to(tl.int64)
    first_token = tl.load(query_start_loc + req, present, other=0).to(tl.int64)
    prefill = tl.load(is_prefill_row + req, present, other=False)
    real = present & (tl.load(idx_mapping + req, present, other=-1) >= 0)
    offset = tl.minimum(tl.maximum(tl.where(prefill, 0, last - first_token), 0), GAMMA)
    chain = tl.where(offset == 1, 2, 1)
    accepted_slot = tl.load(table + req * table_stride + offset, real, other=0)
    first_slot = tl.load(table + req * table_stride, real, other=0)
    chain_slot = tl.load(table + req * table_stride + chain, real, other=0)
    tl.store(metadata + req, accepted_slot, present)
    tl.store(metadata + metadata_stride + req, first_slot, present)
    tl.store(metadata + 2 * metadata_stride + req, chain_slot, present)
    tl.store(metadata + 3 * metadata_stride + req, offset, present)
    values = tl.load(
        table + req * table_stride + cols, present & (cols < WIDTH), other=NULL_ID
    )
    values = tl.where(present & (cols == 0), chain_slot, values)
    tl.store(chain_table + req * chain_stride + cols, values, cols < WIDTH)


def prepare_chain_slots(
    table: torch.Tensor,
    chain_table: torch.Tensor,
    metadata: torch.Tensor,
    last_token_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    is_prefill_row: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_reqs: int,
    num_speculative_tokens: int,
) -> None:
    """Compute chain tables and copy slots without per-step scratch allocation."""
    _prepare_chain_slots_kernel[(chain_table.shape[0],)](
        table,
        chain_table,
        metadata,
        last_token_indices,
        query_start_loc,
        is_prefill_row,
        idx_mapping,
        num_reqs,
        table.stride(0),
        chain_table.stride(0),
        metadata.stride(0),
        WIDTH=chain_table.shape[1],
        GAMMA=num_speculative_tokens,
        NULL_ID=NULL_BLOCK_ID,
        BLOCK=triton.next_power_of_2(chain_table.shape[1]),
    )
