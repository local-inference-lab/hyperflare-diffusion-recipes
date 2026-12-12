# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for Cosmos3-Super (`text+image -> text+image`) omni cores.

Prepares one unified `PreparedModel` per rank combining:
- Vision encoding graphs (`vision_p*`) running `Cosmos3VisionEncoder` (Qwen3-VL ViT +
  3 deepstack mergers) and publishing packed BF16 features into `VisionState.arena`.
- Autoregressive multimodal text graphs (`init_b*`, `restore_b*`, `snapshot_b*`, `resume_b*`,
  `prefill_t*`, `decode_b*`) with 3D interleaved mRoPE, per-row `rope_delta` in
  `CONTINUATION_STATE`, deepstack visual residual injection, and paged BF16 KV caches.
- Undistilled CFG diffusion graphs (`encode_b1_t*`, `denoise_b1_p*`, `decode_b1_{W}x{H}`)
  supporting text-to-image generation and vision-conditioned image editing (3-D mRoPE,
  3-layer deepstack visual injection from `VisionState.arena`, per-pass `mrope_offset`).
  The unconditional CFG prefix is derived on device inside `DIFFUSION_ENCODE` without
  negative-prompt host inputs (empty user turn for text-to-image, or `[image..., ""]`
  ending at `<|vision_end|>` followed by the assistant turn tail for image editing),
  paired with `guidance_scale` (`CORE_PARAMETER`, default 6.0, range `1.0..=12.0`),
  variable step counts (`1..=50`, default 35), and exact UniPC-BH2 order-2 stepping.

All graph families share one resident copy of `Cosmos3OmniTransformer` (MXFP8 or BF16),
`Qwen3VLVisionModel` (BF16), and `AutoencoderKLWan` decoder (BF16), with all weight
tensors declared via `declare_cosmos3_weights` so exported cores store weights under
`weights/` rather than `initial-state.safetensors`.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields as dataclass_fields, replace
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    prefill_capacities,
    request_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    PromptEncoder,
    frontend_assets,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from tokenizers import Tokenizer
import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    COSMOS3_SUPER_IMAGE_SPEC,
    Cosmos3VisionEncoder,
    Cosmos3VisionInputs,
    PreparedCosmos3VisionGeneration,
    load_cosmos3_vision_encoder,
)
from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.omni_text import (
    OmniTextPool,
    PreparedTextBatch,
    PreparedTextGeneration,
    PreparedTextMaintenance,
    PreparedTextResume,
    TextBatchInputs,
    continuation_layout,
    page_bytes,
)
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import diffusion_text_buckets
from hyperflare_diffusion_recipes.recipes.cosmos3_super.collectives import CFGBranch, PredictionGather
from hyperflare_diffusion_recipes.recipes.cosmos3_super.model import (
    Cosmos3SuperDenoiser,
    Cosmos3TextDecoder,
    Cosmos3TextPrefixEncoder,
    Cosmos3WanDecoder,
    DEFAULT_NUM_TRAIN_TIMESTEPS,
    DEFAULT_UNIPC_SIGMA_MAX,
    DEFAULT_UNIPC_SIGMA_MIN,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import (
    DEFAULT_CONTEXT,
    DEFAULT_GUIDANCE_SCALE,
    MAX_GUIDANCE_SCALE,
    MAX_STEPS,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    PAGE_TOKENS,
    PATCH_LATENT_DIM,
    RECIPE,
    VAE_SPATIAL_COMPRESSION,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    Cosmos3SuperParameters,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
    _OmniDiffusionDecodeForward,
    _cosmos3_checkpoint_encoding,
    _cosmos3_omni_frontend_contract,
    _estimate_decode_weight_bytes,
    _module_tensor_bytes,
    _move_module_persistent,
    _reset_request_state,
    _resolve_active_diffusion_rows,
    _resolve_eos_token_ids,
    _workspace_initial_bytes,
    annotate_qwen3_chat_template,
    declare_cosmos3_weights,
    extract_cosmos3_diffusion_splice_ids,
    is_cosmos3_quantized_linear_name,
    load_cosmos3_chat_template,
    load_cosmos3_transformer_streaming,
)

_SUPER_DIFFUSION_ENCODE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_token_ids",
    "diffusion_query_lengths",
    "diffusion_positions",
    "diffusion_vision_token_indices",
    "vision_feature_slot",
)
_SUPER_DIFFUSION_DENOISE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_step_index",
    "guidance_scale",
)
_SUPER_DIFFUSION_DECODE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
)


def extract_cosmos3_empty_prompt_body_ids(tokenizer_dir: str | Path) -> tuple[int, ...]:
    """Encode the empty Qwen3 user-turn body used as the unconditional CFG prompt for text-to-image.

    Produces the exact token IDs rendered by the Qwen3-VL chat template for
    `[{"role": "user", "content": ""}]` with `add_generation_prompt=True`
    (`<|im_start|>user\\n<|im_end|>\\n<|im_start|>assistant\\n`). When wrapped by
    `Cosmos3TextPrefixEncoder`'s constant system prefix and `<|im_end|><|vision_start|>`
    suffix, the result matches `Cosmos3OmniPipeline.tokenize_prompt(..., negative_prompt=None)`.
    """
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    empty_turn = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"
    ids = tuple(int(tok) for tok in tokenizer.encode(empty_turn, add_special_tokens=False).ids)
    if not ids:
        raise ValueError(f"empty Cosmos3 unconditional prompt encoded to empty token sequence in {tok_path}")
    return ids


def extract_cosmos3_vision_end_id(tokenizer_dir: str | Path, *, vocab_size: int | None = None) -> int:
    """Resolve the single `<|vision_end|>` token ID from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    encoded = tokenizer.encode("<|vision_end|>", add_special_tokens=False).ids
    if len(encoded) != 1:
        raise ValueError(
            f"tokenizer `<|vision_end|>` must encode to a single token ID in {tok_path}, got {encoded!r}"
        )
    token_id = int(encoded[0])
    if vocab_size is not None and not 0 <= token_id < vocab_size:
        raise ValueError(f"invalid `<|vision_end|>` token ID {token_id} for vocab_size={vocab_size}")
    return token_id


def extract_cosmos3_empty_turn_tail_ids(tokenizer_dir: str | Path) -> tuple[int, ...]:
    """Encode the Qwen3 turn-closing tail (`<|im_end|>\\n<|im_start|>assistant\\n`).

    Appended on device after the final image `<|vision_end|>` token to build the
    image-conditioned unconditional CFG body `[image..., ""]`.
    """
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    tail = "<|im_end|>\n<|im_start|>assistant\n"
    ids = tuple(int(tok) for tok in tokenizer.encode(tail, add_special_tokens=False).ids)
    if not ids:
        raise ValueError(f"Cosmos3 empty-turn tail encoded to empty token sequence in {tok_path}")
    return ids


def _resolve_image_token_id(frontend_dir: str | Path, *, vocab_size: int) -> int:
    """Resolve `<|image_pad|>` token ID from `config.json` and verify against `tokenizer.json`."""
    root = Path(frontend_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    image_token_id = cfg.get("image_token_id")
    if type(image_token_id) is not int or not 0 <= image_token_id < vocab_size:
        raise ValueError(f"invalid image_token_id {image_token_id!r} for vocab_size={vocab_size}")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    encoded = tokenizer.encode("<|image_pad|>", add_special_tokens=False).ids
    if encoded != [image_token_id]:
        raise ValueError(
            f"tokenizer `<|image_pad|>` encodes to {encoded!r}, expected [{image_token_id}] from config.json"
        )
    return image_token_id


@dataclass(frozen=True)
class _SuperDiffusionBuffers:
    """Dedicated CFG diffusion input/state buffers sharing frame, sequence, slot, and completion buffers with text."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    diffusion_state_rows: torch.Tensor
    diffusion_token_ids: torch.Tensor
    diffusion_query_lengths: torch.Tensor
    diffusion_positions: torch.Tensor
    diffusion_vision_token_indices: torch.Tensor
    diffusion_sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    guidance_scale: torch.Tensor
    arena: DiffusionStateArena
    rgb_outputs: dict[str, torch.Tensor]

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_diffusion_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "diffusion_state_pool": self.arena.backing,
            "diffusion_memory_capacity": self.arena.memory_capacity,
            "diffusion_state_rows": self.diffusion_state_rows,
            "diffusion_token_ids": self.diffusion_token_ids,
            "diffusion_query_lengths": self.diffusion_query_lengths,
            "diffusion_positions": self.diffusion_positions,
            "diffusion_vision_token_indices": self.diffusion_vision_token_indices,
            "diffusion_sampling_seed": self.diffusion_sampling_seed,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "guidance_scale": self.guidance_scale,
        }
        result.update(self.rgb_outputs)
        return result


class _SuperDiffusionEncodeForward(nn.Module):
    """CUDA-graph-capturable CFG `DIFFUSION_ENCODE` callable with on-device unconditional derivation."""

    def __init__(
        self,
        encoder: Cosmos3TextPrefixEncoder,
        buffers: _SuperDiffusionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        prompt_dtype: torch.dtype,
        empty_negative_body_ids: Sequence[int],
        vision_end_id: int,
        empty_turn_tail_ids: Sequence[int],
        vision_state: Any = None,
        deepstack_layers: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.diff_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.prompt_dtype = prompt_dtype
        self.vision_state = vision_state
        self.deepstack_layers = int(deepstack_layers)
        self.vision_end_id = int(vision_end_id)

        empty_ids = [int(tok) for tok in empty_negative_body_ids]
        if not empty_ids or len(empty_ids) > self.token_capacity:
            raise ValueError(
                f"empty_negative_body_ids length ({len(empty_ids)}) must lie in [1, {self.token_capacity}]"
            )
        tail_ids = [int(tok) for tok in empty_turn_tail_ids]
        if not tail_ids or len(tail_ids) > self.token_capacity:
            raise ValueError(
                f"empty_turn_tail_ids length ({len(tail_ids)}) must lie in [1, {self.token_capacity}]"
            )
        self.turn_tail_len = len(tail_ids)

        padded_empty = torch.zeros((self.token_capacity,), dtype=torch.int64)
        padded_empty[: len(empty_ids)] = torch.tensor(empty_ids, dtype=torch.int64)

        device = buffers.frame_index.device
        empty_positions = (
            torch.arange(self.token_capacity, dtype=torch.int32, device=device)
            .unsqueeze(1)
            .expand(self.token_capacity, 3)
            .contiguous()
        )
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer("zero_token", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("empty_neg_tokens", padded_empty.to(device=device), persistent=False)
        self.register_buffer(
            "empty_neg_length", torch.tensor([len(empty_ids)], dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer("empty_neg_positions", empty_positions, persistent=False)
        self.register_buffer(
            "empty_neg_vis_idx",
            torch.full((self.token_capacity,), -1, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "turn_tail_tokens", torch.tensor(tail_ids, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "vision_end_token", torch.tensor(self.vision_end_id, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False
        )

    def _derive_uncond_inputs(
        self,
        raw_ids: torch.Tensor,
        raw_length: torch.Tensor,
        raw_positions: torch.Tensor,
        raw_vis_indices: torch.Tensor,
        has_vision_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Derive unconditional CFG inputs on device (`[image..., ""]` or empty T2I turn)."""
        pos = self.token_positions
        is_vis = (pos < raw_length) & (raw_vis_indices >= 0)
        last_vis_pos = torch.where(is_vis, pos, -1).amax()
        has_image = (has_vision_slot.reshape(1) & (last_vis_pos >= 0)).reshape(1)

        after_vis_pos = (last_vis_pos + 1).to(torch.int64)
        safe_after_idx = after_vis_pos.clamp(0, self.token_capacity - 1).reshape(1)
        after_vis_token = raw_ids.index_select(0, safe_after_idx).squeeze(0)
        has_vision_end = (after_vis_pos < raw_length[0]) & (after_vis_token == self.vision_end_token)
        img_prefix_len = torch.where(has_vision_end, last_vis_pos + 2, last_vis_pos + 1).to(torch.int32)

        img_prefix_mask = pos < img_prefix_len
        tail_len = self.turn_tail_len
        tail_mask = (pos >= img_prefix_len) & (pos < img_prefix_len + tail_len)
        tail_idx = (pos - img_prefix_len).clamp(0, tail_len - 1).to(torch.int64)
        tail_tokens = self.turn_tail_tokens.index_select(0, tail_idx)

        img_uncond_ids = torch.where(
            img_prefix_mask, raw_ids, torch.where(tail_mask, tail_tokens, 0)
        )
        img_uncond_vis_idx = torch.where(img_prefix_mask, raw_vis_indices, -1)
        next_img_pos = (
            torch.where(img_prefix_mask.unsqueeze(1), raw_positions, -1).amax() + 1
        ).clamp_min(0).to(torch.int32)
        tail_pos = (
            (next_img_pos + (pos - img_prefix_len)).clamp_min(0).to(torch.int32).unsqueeze(1).expand(self.token_capacity, 3)
        )
        img_uncond_positions = torch.where(
            img_prefix_mask.unsqueeze(1), raw_positions, torch.where(tail_mask.unsqueeze(1), tail_pos, 0)
        )
        img_uncond_length = (img_prefix_len + tail_len).clamp(max=self.token_capacity).reshape(1).to(torch.int32)

        uncond_ids = torch.where(has_image, img_uncond_ids, self.empty_neg_tokens)
        uncond_length = torch.where(has_image, img_uncond_length, self.empty_neg_length)
        uncond_positions = torch.where(has_image.view(1, 1), img_uncond_positions, self.empty_neg_positions)
        uncond_vis_idx = torch.where(has_image, img_uncond_vis_idx, self.empty_neg_vis_idx)
        return uncond_ids, uncond_length, uncond_positions, uncond_vis_idx

    def _encode_one(
        self,
        raw_ids: torch.Tensor,
        raw_length: torch.Tensor,
        raw_positions: torch.Tensor,
        raw_vis_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_tokens = self.token_positions < raw_length
        input_ids = torch.where(valid_tokens, raw_ids, self.zero_token).unsqueeze(0)
        positions = torch.where(valid_tokens.unsqueeze(-1), raw_positions, 0).unsqueeze(0)
        vis_indices = torch.where(valid_tokens, raw_vis_indices, -1).unsqueeze(0)
        encoded, mrope_offset = self.encoder(
            input_ids,
            text_length=raw_length,
            positions=positions,
            vision_token_indices=vis_indices if self.vision_state is not None else None,
            vision_state=self.vision_state,
            deepstack_layers=self.deepstack_layers,
            return_mrope_offset=True,
        )
        encoded = encoded.to(dtype=self.prompt_dtype)
        effective_length = self.encoder.effective_text_length(
            raw_length, token_capacity=self.token_capacity
        ).reshape(1, 1)
        mrope_offset = mrope_offset.to(dtype=torch.int32).reshape(1, 1)
        if encoded.shape[1] < self.max_text_tokens:
            pad_len = self.max_text_tokens - encoded.shape[1]
            pad = torch.zeros((1, pad_len, *encoded.shape[2:]), dtype=self.prompt_dtype, device=encoded.device)
            prompt_embeds = torch.cat((encoded, pad), dim=1).contiguous()
        else:
            prompt_embeds = encoded[:, : self.max_text_tokens].contiguous()
        return prompt_embeds, effective_length, mrope_offset

    def forward(self) -> None:
        state_rows, _, active_i32 = _resolve_active_diffusion_rows(
            self.diff_buffers, batch_capacity=1, row_indices=self.row_indices
        )
        cond_raw_len = self.diff_buffers.diffusion_query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        cond_raw_ids = self.diff_buffers.diffusion_token_ids[: self.token_capacity].to(torch.long)
        cond_raw_pos = self.diff_buffers.diffusion_positions[: self.token_capacity].to(torch.int32)
        cond_raw_vis = self.diff_buffers.diffusion_vision_token_indices[: self.token_capacity].to(torch.int32)

        if self.vision_state is not None:
            fslot = self.vision_state.feature_slot.reshape(1)
            has_vision_slot = fslot >= 0
            raw_slot = self.diff_buffers.row_slot_ids[:1].to(torch.long)
            slot = raw_slot.clamp(0, self.diff_buffers.slots - 1)
            row_gen = self.diff_buffers.row_generations[:1].to(torch.int64)
            vision_owned = (
                (raw_slot >= 0)
                & (raw_slot < self.diff_buffers.slots)
                & (fslot < self.vision_state.arena.shape[0])
                & (self.vision_state.generation[slot] == row_gen)
                & (self.vision_state.count[slot] > 0)
            )
            cond_live = self.token_positions < cond_raw_len
            max_vis_features = self.vision_state.count[slot].clamp(0, self.vision_state.arena.shape[1])
            cond_vis_valid = (
                ~cond_live
                | (cond_raw_vis == -1)
                | (has_vision_slot & vision_owned & (cond_raw_vis >= 0) & (cond_raw_vis < max_vis_features))
            ).all()
            vision_valid = (~has_vision_slot | vision_owned) & cond_vis_valid
        else:
            has_vision_slot = torch.zeros((1,), dtype=torch.bool, device=cond_raw_ids.device)
            vision_valid = torch.ones((1,), dtype=torch.bool, device=cond_raw_ids.device)

        cond_safe_vis = torch.where(vision_valid, cond_raw_vis, -1)
        uncond_ids, uncond_len, uncond_pos, uncond_vis = self._derive_uncond_inputs(
            cond_raw_ids,
            cond_raw_len,
            cond_raw_pos,
            cond_safe_vis,
            has_vision_slot & vision_valid,
        )

        cond_embeds, cond_eff_len, cond_mrope_offset = self._encode_one(
            cond_raw_ids, cond_raw_len, cond_raw_pos, cond_safe_vis
        )
        uncond_embeds, uncond_eff_len, uncond_mrope_offset = self._encode_one(
            uncond_ids, uncond_len, uncond_pos, uncond_vis
        )

        seed = self.diff_buffers.diffusion_sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=cond_embeds.device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = self.diff_buffers.arena
        arena.scatter_region("prompt_embeds", cond_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_length", cond_eff_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("uncond_prompt_embeds", uncond_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("uncond_text_length", uncond_eff_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("cond_mrope_offset", cond_mrope_offset, state_rows, write_active, allow_zero=False)
        arena.scatter_region("uncond_mrope_offset", uncond_mrope_offset, state_rows, write_active, allow_zero=False)
        arena.scatter_region("step_index", zero_step, state_rows, write_active, allow_zero=False)
        arena.scatter_region("seed", seed, state_rows, write_active, allow_zero=False)

        write_diffusion_completion(
            completion_records=self.diff_buffers.completion_records,
            frame_index=self.diff_buffers.frame_index,
            submission_sequence=self.diff_buffers.submission_sequence,
            row_slot_ids=self.diff_buffers.row_slot_ids,
            row_generations=self.diff_buffers.row_generations,
            live_rows=self.diff_buffers.live_rows,
            consumed_tokens=self.diff_buffers.diffusion_query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=torch.where(vision_valid, self.status_running, self.status_error),
            error_code=torch.where(vision_valid, self.error_none, self.error_invalid_vision),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _SuperDiffusionDenoiseForward(nn.Module):
    """CUDA-graph-capturable CFG + UniPC-BH2 `DIFFUSION_DENOISE` callable."""

    def __init__(
        self,
        denoiser: Cosmos3SuperDenoiser,
        buffers: _SuperDiffusionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.diff_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        device = self.diff_buffers.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_diffusion_rows(
            self.diff_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        arena = self.diff_buffers.arena
        branch = self.denoiser.branch

        def prefix(rank, kv_name, length_name, offset_name):
            if branch is not None and branch.rank != rank:
                return None, None, None
            kv = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
            length = torch.empty((1, 1), dtype=torch.int32, device=device)
            offset = torch.empty_like(length)
            arena.gather_region(kv_name, safe_state_rows, kv)
            arena.gather_region(length_name, safe_state_rows, length)
            arena.gather_region(offset_name, safe_state_rows, offset)
            return kv, length.reshape(1), offset.reshape(1)

        cond_embeds, cond_len, cond_mrope_offset = prefix(0, "prompt_embeds", "text_length", "cond_mrope_offset")
        uncond_embeds, uncond_len, uncond_mrope_offset = prefix(
            1, "uncond_prompt_embeds", "uncond_text_length", "uncond_mrope_offset"
        )
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        stored_last_sample = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        stored_m0 = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        stored_m1 = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)

        arena.gather_region("latents", safe_state_rows, stored_latents)
        arena.gather_region("last_sample", safe_state_rows, stored_last_sample)
        arena.gather_region("model_output_0", safe_state_rows, stored_m0)
        arena.gather_region("model_output_1", safe_state_rows, stored_m1)

        step_index = self.diff_buffers.diffusion_step_index[:1]
        total_steps = self.diff_buffers.diffusion_step_count[:1]
        seed = self.diff_buffers.diffusion_sampling_seed[:1]
        is_first = (step_index == 0).view(1, 1, 1)

        initial_noise = self.noise(seed)
        zeros = torch.zeros_like(stored_latents)
        current_latents = torch.where(is_first, initial_noise, stored_latents)
        last_sample = torch.where(is_first, zeros, stored_last_sample)
        model_output_0 = torch.where(is_first, zeros, stored_m0)
        model_output_1 = torch.where(is_first, zeros, stored_m1)

        next_latents, new_last_sample, new_m0, new_m1 = self.denoiser(
            current_latents,
            cond_embeds,
            uncond_embeds,
            last_sample,
            model_output_0,
            model_output_1,
            step_index,
            total_steps,
            guidance_scale=self.diff_buffers.guidance_scale[:1],
            cond_text_length=cond_len,
            uncond_text_length=uncond_len,
            cond_mrope_offset=cond_mrope_offset,
            uncond_mrope_offset=uncond_mrope_offset,
            image_width=self.diff_buffers.image_width[:1],
            image_height=self.diff_buffers.image_height[:1],
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region("latents", next_latents, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("last_sample", new_last_sample, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("model_output_0", new_m0, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("model_output_1", new_m1, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.diff_buffers.completion_records,
            frame_index=self.diff_buffers.frame_index,
            submission_sequence=self.diff_buffers.submission_sequence,
            row_slot_ids=self.diff_buffers.row_slot_ids,
            row_generations=self.diff_buffers.row_generations,
            live_rows=self.diff_buffers.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _super_diffusion_contract_inputs(kind: str) -> dict[str, dict[str, Any]]:
    """Build semantic `ValueBinding` descriptors for Cosmos3-Super CFG diffusion input buffers."""
    b = contract_lib.binding
    values = [
        b("diffusion_state_rows", pb.LIVE_STATE_ROWS, pb.REQUEST_ROW),
        b("row_slot_ids", pb.REQUEST_SLOT, padding=-1),
        b("row_generations", pb.REQUEST_GENERATION),
        b("live_rows", pb.LIVE_ROWS, pb.SCALAR),
        b("diffusion_sampling_seed", pb.SAMPLING_SEED),
        b("image_width", pb.IMAGE_WIDTH),
        b("image_height", pb.IMAGE_HEIGHT),
        b("diffusion_step_count", pb.DIFFUSION_STEP_COUNT),
    ]
    if kind == "diffusion_encode":
        values.extend(
            (
                b("diffusion_token_ids", pb.PROMPT_TOKEN, pb.PACKED_TOKEN),
                b("diffusion_query_lengths", pb.QUERY_LENGTH),
                b("diffusion_positions", pb.PROMPT_POSITION, pb.PACKED_TOKEN),
                b("diffusion_vision_token_indices", pb.IMAGE_FEATURE_INDEX, pb.PACKED_TOKEN, padding=-1),
                b("vision_feature_slot", pb.IMAGE_FEATURE_SLOT, pb.SCALAR, padding=-1),
            )
        )
    elif kind == "diffusion_denoise":
        values.extend(
            (
                b("diffusion_step_index", pb.DIFFUSION_STEP_INDEX),
                b("guidance_scale", pb.CORE_PARAMETER, pb.SUBMISSION_ROW, parameter="guidance_scale"),
            )
        )
    return {entry["buffer"]: entry for entry in values}


def _cosmos3_super_identity(
    *,
    model_id: str,
    cfg: Any,
    vision_cfg: Any,
    quantization: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    context: int,
    prefill_chunk: int,
    max_text_tokens: int,
    patch_capacities: Sequence[int],
    features_per_request: int,
    default_steps: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.head_dim),
            "vocab_size": int(cfg.vocab_size),
            "vision_depth": int(vision_cfg.depth),
            "vision_hidden_size": int(vision_cfg.hidden_size),
            "vision_out_hidden_size": int(vision_cfg.out_hidden_size),
            "deepstack_indexes": [int(i) for i in vision_cfg.deepstack_visual_indexes],
            "patch_capacities": [int(c) for c in patch_capacities],
            "features_per_request": int(features_per_request),
            "quantization": quantization,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "default_steps": int(default_steps),
            "context": int(context),
            "prefill_chunk": int(prefill_chunk),
            "max_text_tokens": int(max_text_tokens),
            "page_tokens": PAGE_TOKENS,
            "contract": "cosmos3-super.v3",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for local Cosmos3-Super multimodal omni graph capture."""

    parameters: Cosmos3SuperParameters = field(default_factory=lambda: RECIPE.parameters)
    context: int = DEFAULT_CONTEXT
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    @property
    def devices(self) -> tuple[int, ...]:
        return (0, 1) if self.parameters.guidance.cfg_parallel else (self.device,)

    def rank_device(self, rank, group, storage) -> int:
        world = len(self.devices)
        if type(rank) is not int or not 0 <= rank < world:
            raise ValueError("Cosmos3-Super rank outside the local GPU group")
        if (group is None) != (world == 1) or (
            group is not None and (dist.get_rank(group), dist.get_world_size(group)) != (rank, world)
        ):
            raise ValueError("Cosmos3-Super control group does not match CFG placement")
        device = self.devices[rank]
        if storage is not None and (storage.rank, storage.world, storage.device) != (rank, world, device):
            raise ValueError("Cosmos3-Super CoreStorage does not match rank placement")
        return device

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Cosmos3SuperParameters):
            raise TypeError("Cosmos3-Super PreparationConfig requires Cosmos3SuperParameters")
        if self.parameters.tensor_parallel not in (None, len(self.devices)):
            raise ValueError("tensor parallel size does not match CFG placement")
        if self.parameters.guidance.cfg_parallel and self.dtype != torch.bfloat16:
            raise ValueError("Cosmos3-Super prediction exchange requires BF16")
        if type(self.context) is not int or self.context < PAGE_TOKENS or self.context % PAGE_TOKENS != 0:
            raise ValueError(f"Cosmos3-Super context must be a positive multiple of {PAGE_TOKENS}, got {self.context}")
        if self.prefill_chunk_size < PAGE_TOKENS or self.prefill_chunk_size % PAGE_TOKENS != 0:
            raise ValueError(
                f"Cosmos3-Super prefill_chunk_size must be a positive multiple of {PAGE_TOKENS}, "
                f"got {self.prefill_chunk_size}"
            )
        if self.prefill_chunk_size > self.context:
            raise ValueError(
                f"Cosmos3-Super prefill_chunk_size ({self.prefill_chunk_size}) cannot exceed context ({self.context})"
            )


@torch.no_grad()
def prepare_from_modules(
    *,
    transformer: Cosmos3OmniTransformer,
    vae: AutoencoderKLWan,
    vision_encoder: Qwen3VLVisionModel,
    frontend_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "nvidia/Cosmos3-Super",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    workspace_pool: MXFP8WorkspacePool | None = None,
    scheduler_sigma_min: float = DEFAULT_UNIPC_SIGMA_MIN,
    scheduler_sigma_max: float = DEFAULT_UNIPC_SIGMA_MAX,
    scheduler_num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
    exchange: PredictionGather | None = None,
    progress: Any = None,
) -> PreparedModel:
    """Capture unified vision, multimodal text, and CFG diffusion graphs over shared weights."""
    params = config.parameters
    if params.guidance.cfg_parallel != (exchange is not None):
        raise ValueError("CFG placement and prediction exchange must agree")
    rank = config.devices.index(config.device)
    branch = None if exchange is None else CFGBranch(rank, exchange)
    coordinator = None if exchange is None else exchange.coordinator
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    cfg = transformer.config
    vcfg = vision_encoder.config
    num_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    num_attention_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    patch_dim = int(cfg.patch_latent_dim)
    if branch is not None and patch_dim != PATCH_LATENT_DIM:
        raise ValueError(f"CFG prediction exchange requires {PATCH_LATENT_DIM} channels per patch")
    vocab_size = int(cfg.vocab_size)
    deepstack_layers = len(vcfg.deepstack_visual_indexes)
    patches_per_feature = int(vcfg.spatial_merge_size) ** 2
    pixel_width = int(vcfg.in_channels) * int(vcfg.temporal_patch_size) * int(vcfg.patch_size) * int(vcfg.patch_size)

    if int(vcfg.out_hidden_size) != hidden_size:
        raise ValueError(
            f"vision out_hidden_size ({int(vcfg.out_hidden_size)}) must match transformer hidden_size ({hidden_size})"
        )
    if patches_per_feature != VISION_PATCHES_PER_FEATURE:
        raise ValueError(
            f"Cosmos3-Super requires spatial_merge_size=2 ({VISION_PATCHES_PER_FEATURE} patches/feature), "
            f"got {patches_per_feature}"
        )

    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    if not resolved_patch_caps or any(c <= 0 or c % patches_per_feature != 0 for c in resolved_patch_caps):
        raise ValueError(f"invalid vision patch_capacities: {patch_capacities!r}")

    spatial_compression = int(vae.config.scale_factor_spatial)
    latent_patch_size = int(cfg.latent_patch_size)
    patch_stride = spatial_compression * latent_patch_size
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    if not resolutions:
        raise ValueError("Cosmos3-Super preparation requires at least one image resolution")

    max_text_tokens = params.max_text_tokens
    resolved_diff_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_diff_buckets or resolved_diff_buckets[-1] > max_text_tokens:
        raise ValueError("text_buckets must be nonempty and bounded by max_text_tokens")

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(slots, params.vision.image_concurrency)
    blocks = config.context // PAGE_TOKENS
    max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
    max_gemm_tokens = max(max_text_tokens, config.prefill_chunk_size, slots, max_patch_tokens)

    if params.quantization == "mxfp8":
        if workspace_pool is None:
            initial_bytes = _workspace_initial_bytes(
                hidden_size=hidden_size,
                intermediate_size=int(cfg.intermediate_size),
                num_attention_heads=num_attention_heads,
                head_dim=head_dim,
                max_tokens=max_gemm_tokens,
            )
            workspace_pool = MXFP8WorkspacePool(
                torch_device,
                initial_bytes=initial_bytes,
                core_storage=core_storage,
            )
            quantize_module_linears_to_mxfp8(
                transformer,
                workspace_pool=workspace_pool,
                predicate=lambda name, _mod: is_cosmos3_quantized_linear_name(name),
                core_storage=core_storage,
            )
        initial_ws_ptr = workspace_pool.buffer.untyped_storage().data_ptr()
    else:
        initial_ws_ptr = None

    if core_storage is not None:
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage, skip_resident=True)
        _move_module_persistent(vae.post_quant_conv, device=torch_device, core_storage=core_storage, skip_resident=True)
        _move_module_persistent(vae.decoder, device=torch_device, core_storage=core_storage, skip_resident=True)
        _move_module_persistent(vision_encoder, device=torch_device, core_storage=core_storage, skip_resident=True)
        transformer = transformer.eval()
        vae = vae.eval()
        vision_encoder = vision_encoder.eval()
    else:
        transformer = transformer.to(torch_device).eval()
        vae = vae.to(torch_device).eval()
        vision_encoder = vision_encoder.to(torch_device).eval()

    frontend_path = Path(frontend_dir)
    image_token_id = _resolve_image_token_id(frontend_path, vocab_size=vocab_size)
    vision_end_id = extract_cosmos3_vision_end_id(frontend_path, vocab_size=vocab_size)
    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(frontend_path)
    empty_neg_body_ids = extract_cosmos3_empty_prompt_body_ids(frontend_path)
    empty_turn_tail_ids = extract_cosmos3_empty_turn_tail_ids(frontend_path)

    # 1. Allocate text paged-KV + STATE_ROWS (with rope_delta) and Helios execution buffers.
    text_layout = continuation_layout(
        num_layers,
        hidden_size,
        num_kv_heads,
        head_dim,
        PAGE_TOKENS,
        kv_dtype=config.dtype,
        include_rope_delta=True,
    )
    kv_page_bytes = page_bytes(num_layers, num_kv_heads, head_dim, PAGE_TOKENS, kv_dtype=config.dtype)
    raw_snapshots = text_layout.snapshot_capacity(config.snapshot_budget_bytes)
    if raw_snapshots < 1:
        raise ValueError("snapshot budget must hold at least one Cosmos3-Super text continuation row")
    snapshots = min(raw_snapshots, max(256, 16 * slots))
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = torch.cuda.mem_get_info(torch_device)[1]
    maximum_pages = max(pages, total_memory // kv_page_bytes) if core_storage is not None else pages
    maximum_rows = (
        max(state_rows + 1, total_memory // text_layout.row_bytes) if core_storage is not None else state_rows + 1
    )
    backed_slots = min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else state_rows + 1

    text_pool = OmniTextPool.for_model(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        slots=state_rows + 1,
        pages=pages,
        device=torch_device,
        page_tokens=PAGE_TOKENS,
        kv_dtype=config.dtype,
        include_rope_delta=True,
        storage=core_storage,
        maximum_pages=maximum_pages,
        maximum_rows=maximum_rows,
        backed_slots=backed_slots,
    )
    requests = DeviceRequestState.allocate(torch_device, vocab_size=vocab_size, capacity=slots)
    text_inputs = TextBatchInputs.allocate(
        max(config.prefill_chunk_size, slots),
        blocks,
        torch_device,
        capacity=slots,
        position_dimensions=3,
    )
    prefill_vision = PrefillVisionInputs.allocate(max(config.prefill_chunk_size, slots), torch_device)
    vision_state = VisionState(
        text_inputs,
        prefill_vision,
        requests,
        image_token=image_token_id,
        features=features_per_request,
        hidden=(1 + deepstack_layers) * hidden_size,
        image_slots=image_slots,
    )
    vision_inputs = Cosmos3VisionInputs.allocate(
        torch_device,
        max_patches=resolved_patch_caps[-1],
        pixel_width=pixel_width,
    )
    admission = AdmissionBuffers.allocate(torch_device, vocab_size=vocab_size, capacity=slots)
    commands = StateCommands.allocate(torch_device, capacity=slots)
    frame = torch.zeros((1,), dtype=torch.int32, device=torch_device)
    sequence = torch.zeros((1,), dtype=torch.int64, device=torch_device)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=torch_device)

    # 2. Allocate fixed-size CFG + UniPC-BH2 diffusion arena and input buffers.
    prompt_shape = (max_text_tokens, num_layers, 2, num_kv_heads, head_dim)
    latent_shape = (max_patch_tokens, patch_dim)
    diff_layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("uncond_prompt_embeds", prompt_shape, config.dtype),
            ("uncond_text_length", (1,), torch.int32),
            ("cond_mrope_offset", (1,), torch.int32),
            ("uncond_mrope_offset", (1,), torch.int32),
            ("last_sample", latent_shape, torch.float32),
            ("model_output_0", latent_shape, torch.float32),
            ("model_output_1", latent_shape, torch.float32),
        ),
    )
    diff_arena = DiffusionStateArena.allocate(diff_layout, 1 + slots, torch_device, storage=None)
    diff_buffers = _SuperDiffusionBuffers(
        frame_index=frame,
        submission_sequence=sequence,
        completion_records=completion.records,
        row_slot_ids=text_inputs.row_slot_ids,
        row_generations=text_inputs.row_generations,
        live_rows=text_inputs.live_rows,
        diffusion_state_rows=torch.zeros((slots, 1), dtype=torch.int32, device=torch_device),
        diffusion_token_ids=torch.zeros((max_text_tokens,), dtype=torch.int32, device=torch_device),
        diffusion_query_lengths=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        diffusion_positions=torch.zeros((max_text_tokens, 3), dtype=torch.int32, device=torch_device),
        diffusion_vision_token_indices=torch.full((max_text_tokens,), -1, dtype=torch.int32, device=torch_device),
        diffusion_sampling_seed=torch.zeros((slots,), dtype=torch.int64, device=torch_device),
        image_width=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        image_height=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        diffusion_step_count=torch.full((slots,), params.steps, dtype=torch.int32, device=torch_device),
        diffusion_step_index=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        guidance_scale=torch.full((slots,), DEFAULT_GUIDANCE_SCALE, dtype=torch.float32, device=torch_device),
        arena=diff_arena,
        rgb_outputs={
            spec.output_buffer_name: torch.zeros((1, spec.height, spec.width, 3), dtype=torch.uint8, device=torch_device)
            for spec in resolutions
        },
    )

    # 3. Initialize RecordedPreparationSession and ScratchArena for b12x paged attention plans.
    identity = _cosmos3_super_identity(
        model_id=model_id,
        cfg=cfg,
        vision_cfg=vcfg,
        quantization=params.quantization,
        resolutions=resolutions,
        context=config.context,
        prefill_chunk=config.prefill_chunk_size,
        max_text_tokens=max_text_tokens,
        patch_capacities=resolved_patch_caps,
        features_per_request=features_per_request,
        default_steps=params.steps,
    )
    session = RecordedPreparationSession(
        coordinator=coordinator,
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=torch_device,
        checkpoint=identity,
        workload_schema="cosmos3-super",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()
    arena = ScratchArena(torch_device, overlap=False)
    session.register_scratch(arena)

    # 4. Construct unified graph catalog: vision + multimodal text + CFG diffusion.
    forwards: dict[str, Any] = {}
    signatures: dict[str, GraphSignature] = {}
    text_decoders: list[Cosmos3TextDecoder] = []
    vision_encoders: dict[int, Cosmos3VisionEncoder] = {}

    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)

    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")
    for cap in reversed(resolved_patch_caps):
        v_name = f"vision_p{cap}"
        v_enc = Cosmos3VisionEncoder(vision_encoder, patch_capacity=cap).to(torch_device).eval()
        vision_encoders[cap] = v_enc
        forwards[v_name] = PreparedCosmos3VisionGeneration(
            v_enc, vision_inputs, vision_state, completion, frame, sequence
        )
        signatures[v_name] = GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=vision_input_fields,
            speculation_enabled=False,
        )

    prefill_input_fields = (
        *text_inputs.buffers(),
        *prefill_vision.buffers(),
        "sampling_grammar_mask",
    )
    decode_input_fields = (
        *(name for name in text_inputs.buffers() if name not in ("token_ids", "prefill_positions")),
        "sampling_grammar_mask",
    )
    row_input_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(admission.__dataclass_fields__)
    command_fields = tuple(commands.buffers())

    for token_cap in reversed(prefill_sizes):
        name = f"prefill_t{token_cap}"
        decoder = Cosmos3TextDecoder(
            transformer,
            text_pool,
            tokens=token_cap,
            rows=1,
            blocks=blocks,
            mode="prefill",
            session=session,
            workspace=arena,
            name=name,
            tuning_page_count=pages,
            vision_state=vision_state,
            deepstack_layers=deepstack_layers,
        )
        text_decoders.append(decoder)
        batch = PreparedTextBatch(
            text_inputs,
            requests,
            rows=1,
            tokens=token_cap,
            mode="prefill",
            pool=text_pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=vocab_size,
            vision_state=vision_state,
        )
        forwards[name] = PreparedTextGeneration(decoder, batch, completion, frame, sequence, session=session)
        signatures[name] = GraphSignature(
            kind="prefill",
            batch_capacity=1,
            token_capacity=token_cap,
            inputs=prefill_input_fields,
            speculation_enabled=False,
        )

    for batch_size in reversed(batch_sizes):
        decode_name = f"decode_b{batch_size}"
        decoder = Cosmos3TextDecoder(
            transformer,
            text_pool,
            tokens=batch_size,
            rows=batch_size,
            blocks=blocks,
            mode="decode",
            session=session,
            workspace=arena,
            name=decode_name,
            tuning_page_count=pages,
        )
        text_decoders.append(decoder)
        batch = PreparedTextBatch(
            text_inputs,
            requests,
            rows=batch_size,
            tokens=batch_size,
            mode="decode",
            pool=text_pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=vocab_size,
        )
        forwards[decode_name] = PreparedTextGeneration(decoder, batch, completion, frame, sequence, session=session)
        signatures[decode_name] = GraphSignature(
            kind="decode",
            batch_capacity=batch_size,
            token_capacity=1,
            inputs=decode_input_fields,
            speculation_enabled=False,
        )

        resume_name = f"resume_b{batch_size}"
        forwards[resume_name] = PreparedTextResume(
            transformer.lm_head,
            requests,
            text_pool,
            text_inputs,
            completion,
            frame,
            sequence,
            rows=batch_size,
            session=session,
        )
        signatures[resume_name] = GraphSignature(
            kind="resume",
            batch_capacity=batch_size,
            token_capacity=1,
            inputs=(*row_input_fields, "sampling_grammar_mask"),
            speculation_enabled=False,
        )

        for maint_mode in ("init", "restore", "snapshot"):
            maint_name = f"{maint_mode}_b{batch_size}"
            forwards[maint_name] = PreparedTextMaintenance(
                maint_mode,
                requests,
                text_pool,
                commands,
                text_inputs,
                completion,
                frame,
                sequence,
                capacity=batch_size,
                admission_buffers=None if maint_mode == "snapshot" else admission,
            )
            base_fields = row_input_fields if maint_mode == "snapshot" else ("request_state_rows", *admission_fields)
            signatures[maint_name] = GraphSignature(
                kind=maint_mode,
                batch_capacity=batch_size,
                token_capacity=1,
                inputs=(*base_fields, "page_tables", *command_fields),
                speculation_enabled=False,
            )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    if exchange is not None:
        exchange.declare(session, resolutions_by_patches)
        # Functional sampling exchanges token decisions before updating either replica's history.
        for forward in forwards.values():
            if isinstance(forward, (PreparedTextGeneration, PreparedTextResume)):
                forward.sampling.attach_broadcast(branch.broadcast_sample)

    encode_stage = Cosmos3TextPrefixEncoder(
        transformer,
        max_text_tokens=max_text_tokens,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
    ).to(torch_device).eval()

    denoise_modules: dict[int, Cosmos3SuperDenoiser] = {
        patch_tokens: Cosmos3SuperDenoiser(
            transformer,
            branch=branch,
            width=group[0].width,
            height=group[0].height,
            text_seq_len=max_text_tokens,
            resolutions=tuple((r.width, r.height) for r in group),
            max_steps=MAX_STEPS,
            sigma_min=scheduler_sigma_min,
            sigma_max=scheduler_sigma_max,
            num_train_timesteps=scheduler_num_train_timesteps,
            vae_spatial_compression=spatial_compression,
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, Cosmos3WanDecoder] = {
        spec.label: Cosmos3WanDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            latent_patch_size=latent_patch_size,
            squeeze_batch=False,
        ).to(torch_device).eval()
        for spec in resolutions
    }

    encode_graph_buckets: dict[str, int] = {}
    for bucket in resolved_diff_buckets:
        name = f"encode_b1_t{bucket}"
        encode_graph_buckets[name] = bucket
        forwards[name] = _SuperDiffusionEncodeForward(
            encode_stage,
            diff_buffers,
            token_capacity=bucket,
            max_text_tokens=max_text_tokens,
            prompt_dtype=config.dtype,
            empty_negative_body_ids=empty_neg_body_ids,
            vision_end_id=vision_end_id,
            empty_turn_tail_ids=empty_turn_tail_ids,
            vision_state=vision_state,
            deepstack_layers=deepstack_layers,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_SUPER_DIFFUSION_ENCODE_INPUTS,
        )

    denoise_graph_resolutions: dict[str, DiffusionResolutionSpec] = {}
    for patch_tokens, group in resolutions_by_patches.items():
        name = f"denoise_b1_p{patch_tokens}"
        denoise_graph_resolutions[name] = group[0]
        forwards[name] = _SuperDiffusionDenoiseForward(
            denoise_modules[patch_tokens],
            diff_buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=patch_tokens,
            inputs=_SUPER_DIFFUSION_DENOISE_INPUTS,
        )

    decode_graph_resolutions: dict[str, DiffusionResolutionSpec] = {}
    diffusion_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_graph_resolutions[name] = spec
        forwards[name] = _OmniDiffusionDecodeForward(
            decode_modules[spec.label],
            diff_buffers,
            resolution=spec,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_SUPER_DIFFUSION_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        diffusion_outputs[name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.IMAGE_RGB_U8,
                default_variant=(index == 0),
            )
        ]

    # 5. Tune b12x paged attention plans, release preparation scratch, and capture all graphs.
    tuning = session.tune(show_progress=False)
    arena.release_preparation()

    all_buffers: dict[str, torch.Tensor] = dict(
        text_inputs.buffers(),
        **prefill_vision.buffers(),
        **vision_inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission_fields},
        state_pool=text_pool.backing,
        memory_capacity=text_pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
        **diff_buffers.as_diffusion_buffer_dict(),
    )

    numeric_tensors: list[torch.Tensor] = [
        text_pool.memory_capacity,
        diff_arena.memory_capacity,
        commands.errors,
        vision_state.generation,
        vision_state.count,
        *(getattr(requests, f.name) for f in dataclass_fields(requests)),
        *all_buffers.values(),
    ]
    register_numeric_buffers(numeric_tensors, core_storage=core_storage)
    module_list: list[nn.Module] = [
        transformer,
        vae,
        vision_encoder,
        encode_stage,
        *vision_encoders.values(),
        *denoise_modules.values(),
        *decode_modules.values(),
        *text_decoders,
        *(fwd for fwd in forwards.values() if isinstance(fwd, nn.Module)),
    ]
    register_module_numeric_buffers(module_list, core_storage=core_storage)
    if workspace_pool is not None:
        register_numeric_buffers(workspace_pool.numeric_tensors(), core_storage=core_storage)

    def seed_before_run(graph_name: str) -> None:
        kind = signatures[graph_name].kind
        if kind == "vision":
            frame.fill_(0)
            sequence.fill_(0)
            vision_inputs.vision_slot.fill_(-1)
            vision_inputs.vision_generation.fill_(0)
            vision_inputs.vision_num_patches.fill_(0)
            vision_inputs.vision_cu_seqlens.zero_()
            vision_inputs.vision_feature_offset.fill_(0)
            prefill_vision.vision_feature_slot.fill_(-1)
        elif kind.startswith("diffusion_"):
            res = (
                decode_graph_resolutions.get(graph_name)
                or denoise_graph_resolutions.get(graph_name)
                or resolutions[0]
            )
            bucket = encode_graph_buckets.get(graph_name, resolved_diff_buckets[0])
            frame.fill_(0)
            sequence.fill_(1)
            text_inputs.live_rows.fill_(1)
            text_inputs.row_slot_ids.fill_(-1)
            text_inputs.row_slot_ids[0] = 0
            text_inputs.row_generations.fill_(0)
            text_inputs.row_generations[0] = 1
            diff_buffers.diffusion_state_rows.fill_(0)
            diff_buffers.diffusion_state_rows[0, 0] = 1
            diff_buffers.diffusion_sampling_seed.fill_(0)
            diff_buffers.diffusion_sampling_seed[0] = 42
            diff_buffers.image_width.fill_(res.width)
            diff_buffers.image_height.fill_(res.height)
            diff_buffers.diffusion_step_count.fill_(params.steps)
            diff_buffers.diffusion_step_index.fill_(0)
            diff_buffers.guidance_scale.fill_(DEFAULT_GUIDANCE_SCALE)
            diff_buffers.diffusion_token_ids.fill_(1)
            diff_buffers.diffusion_query_lengths.fill_(min(8, bucket))
            pos_ramp = (
                torch.arange(max_text_tokens, dtype=torch.int32, device=torch_device)
                .unsqueeze(1)
                .expand(max_text_tokens, 3)
            )
            diff_buffers.diffusion_positions.copy_(pos_ramp)
            diff_buffers.diffusion_vision_token_indices.fill_(-1)
            prefill_vision.vision_feature_slot.fill_(-1)
        else:
            frame.fill_(0)
            sequence.fill_(0)
            text_inputs.live_rows.fill_(0)
            text_inputs.row_slot_ids.fill_(-1)
            text_inputs.row_generations.fill_(0)
            text_inputs.query_lengths.fill_(0)
            text_inputs.sample_enabled.fill_(0)
            if text_inputs.prefill_positions is not None:
                text_inputs.prefill_positions.zero_()
            prefill_vision.vision_token_indices.fill_(-1)
            prefill_vision.vision_feature_slot.fill_(-1)
            admission.admission_count.fill_(0)
            commands.num_ops.fill_(0)

    def materialize_clean() -> None:
        text_pool.clear_for_preparation()
        diff_arena.backing.zero_()
        vision_state.arena.zero_()
        vision_state.generation.zero_()
        vision_state.count.zero_()

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        coordinator=coordinator,
        session=session,
        device=torch_device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize_clean,
        warmup_storage=core_storage,
        before_run=seed_before_run,
        compile_kinds=(),
    )

    if workspace_pool is not None and workspace_pool.buffer.untyped_storage().data_ptr() != initial_ws_ptr:
        raise RuntimeError(
            "MXFP8 workspace buffer reallocated during warmup; increase initial workspace sizing "
            f"to at least {workspace_pool.nbytes} bytes so export_zero_ranges covers the active buffer"
        )

    session.freeze()
    text_pool.clear_for_preparation()
    diff_arena.backing.zero_()
    vision_state.arena.zero_()
    vision_state.generation.zero_()
    vision_state.count.zero_()
    _reset_request_state(requests)
    completion.records.zero_()
    completion.logprobs.zero_()
    for rgb_buf in diff_buffers.rgb_outputs.values():
        rgb_buf.zero_()
    seed_before_run(next(name for name, sig in signatures.items() if sig.kind == "vision"))
    seed_before_run(next(name for name, sig in signatures.items() if sig.kind == "init"))
    torch.cuda.synchronize(torch_device)

    # 6. Build Qwen3-VL frontend assets, EOS IDs, and unified multimodal ModelContract.
    raw_chat_template = load_cosmos3_chat_template(frontend_path)
    annotated_chat_template = annotate_qwen3_chat_template(raw_chat_template)
    eos_token_ids = _resolve_eos_token_ids(frontend_path, vocab_size=vocab_size)
    frontend = prepare_frontend(
        frontend_path,
        eos_token_ids=eos_token_ids,
        image_spec=COSMOS3_SUPER_IMAGE_SPEC,
        prompt_encoder=PromptEncoder[params.prompt_encoder],
    )
    assets = frontend_assets(
        frontend_path,
        prompt_encoder=PromptEncoder[params.prompt_encoder],
        chat_template=verified_text_asset(annotated_chat_template),
    )

    kv_regions = [
        contract_lib.history_region(all_buffers, f"cache.{name}", tensor, pb.PAGED_KEY_VALUE)
        for name, tensor in text_pool.pages.items()
    ]
    text_continuation = contract_lib.state_view("state_pool", text_layout.row_bytes)
    diff_continuation = contract_lib.state_view("diffusion_state_pool", diff_layout.row_bytes)
    pending_view = contract_lib.state_view("request_pending_token", 8)

    text_sigs = {
        name: sig
        for name, sig in signatures.items()
        if sig.kind != "vision" and not sig.kind.startswith("diffusion_")
    }
    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    text_input_map = {kind: contract_lib.text_inputs(kind) for kind in {sig.kind for sig in text_sigs.values()}}
    vision_input_map = {"vision": contract_lib.vision_inputs(vision_input_fields)}
    diff_input_map = {kind: _super_diffusion_contract_inputs(kind) for kind in {sig.kind for sig in diff_sigs.values()}}

    text_graph_contracts = contract_lib.graph_contracts(
        text_sigs,
        text_input_map,
        continuation=text_continuation,
        pending=pending_view,
        buffers=all_buffers,
    )
    vision_graph_contracts = contract_lib.graph_contracts(
        vision_sigs,
        vision_input_map,
        continuation=None,
        pending=None,
    )
    diff_graph_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=diff_continuation,
        pending=None,
        outputs=diffusion_outputs,
    )

    all_regions = [
        dict(kind=pb.CONTINUATION_STATE, storage=text_continuation, tokens_per_record=1, window_tokens=0),
        *kv_regions,
    ]
    model_contract = contract_lib.model_contract(
        vocabulary=vocab_size,
        input_vocabulary=vocab_size,
        vision=dict(
            features_per_request=features_per_request,
            max_images=max_images,
            patches_per_feature=patches_per_feature,
            patch_capacities=list(resolved_patch_caps),
            feature_slots=image_slots,
        ),
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=contract_lib.codec_layout(
            text_pool,
            kv_regions,
            all_buffers,
            field_encoding=_cosmos3_checkpoint_encoding,
        ),
        regions=all_regions,
        graphs=[*vision_graph_contracts, *text_graph_contracts, *diff_graph_contracts],
        frontend=_cosmos3_omni_frontend_contract(image_token_id=image_token_id),
        core_parameters=[
            contract_lib.core_parameter(
                "guidance_scale",
                default=DEFAULT_GUIDANCE_SCALE,
                minimum=MIN_GUIDANCE_SCALE,
                maximum=MAX_GUIDANCE_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    decode_weight_bytes = _estimate_decode_weight_bytes(transformer)
    server_config: dict[str, Any] = dict(
        identity=identity,
        model_id=model_id,
        max_active=config.max_active,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        page_tokens=PAGE_TOKENS,
        state_rows=state_rows,
        snapshots=snapshots,
        max_new_tokens=config.context,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        frontend=frontend,
        assets=assets,
        model_contract=model_contract,
        decode_weight_bytes=decode_weight_bytes,
    )
    if served_model_name:
        server_config["served_names"] = [served_model_name]

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    weights_bytes = (
        _module_tensor_bytes(transformer)
        + _module_tensor_bytes(vae)
        + _module_tensor_bytes(vision_encoder)
    )
    memory_report = dict(
        rank=rank,
        world_size=len(config.devices),
        device=config.device,
        weights_bytes=weights_bytes,
        decode_weight_bytes=decode_weight_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=text_pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(text_pool.memory_capacity[0].item()),
        preparation_state_bytes=int(text_pool.memory_capacity[0].item()) * text_layout.row_bytes,
        diffusion_state_rows=1 + slots,
        diffusion_state_row_bytes=diff_layout.row_bytes,
        diffusion_state_bytes=diff_arena.backing.nbytes,
        vision_feature_slots=image_slots,
        vision_arena_bytes=vision_state.arena.nbytes,
        pages=pages,
        page_bytes=kv_page_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * kv_page_bytes,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes + (0 if workspace_pool is None else workspace_pool.nbytes),
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        vision_patch_capacities=resolved_patch_caps,
        diffusion_text_buckets=resolved_diff_buckets,
        free_device_bytes=free_bytes,
        total_device_bytes=total_bytes,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=False,
        resolutions=[spec.label for spec in resolutions],
        steps=params.steps,
    )

    zero_tensors: list[torch.Tensor] = [
        arena.tensor,
        diff_arena.backing,
        vision_state.arena,
        vision_inputs.vision_pixel_values,
        vision_inputs.vision_interpolation_indices,
        vision_inputs.vision_interpolation_weights,
        vision_inputs.vision_position_ids,
        *diff_buffers.rgb_outputs.values(),
    ]
    if workspace_pool is not None:
        zero_tensors.append(workspace_pool.buffer)
    export_zero_ranges = (
        *storage_ranges(zero_tensors),
        *completion.zero_ranges(),
    )

    resources: tuple[Any, ...] = (
        transformer,
        vae,
        vision_encoder,
        *([] if workspace_pool is None else [workspace_pool]),
        text_pool,
        requests,
        text_inputs,
        prefill_vision,
        vision_state,
        vision_inputs,
        admission,
        commands,
        completion,
        diff_arena,
        diff_buffers,
        arena,
        encode_stage,
        vision_encoders,
        denoise_modules,
        decode_modules,
        text_decoders,
        forwards,
        compiled,
        stream,
        graph_pool,
        session,
    )
    rebuild_weights = declare_cosmos3_weights(transformer, vae, vision_encoder=vision_encoder)
    if exchange is not None:
        from ignition.preparation.rebuild_manifest import (
            Replicated,
            annotate_partition,
            declared_views,
        )

        for _, _, tensor, _, _ in declared_views(rebuild_weights):
            annotate_partition(tensor, Replicated())
    return PreparedModel(
        device=config.device,
        close_resources=() if exchange is None else (exchange.runtime,),
        graphs=graphs,
        buffers=all_buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        export_zero_ranges=export_zero_ranges,
        resources=resources,
        rebuild_weights=rebuild_weights,
    )


@with_autotune_effort
def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int = 0,
    group=None,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Stream Cosmos3-Super from `snapshot` and capture unified multimodal omni graphs."""
    config = replace(config, device=config.rank_device(rank, group, core_storage))
    snapshot_path = Path(snapshot)
    transformer_dir = snapshot_path / "transformer"
    vae_dir = snapshot_path / "vae"
    vision_dir = snapshot_path / "vision_encoder"
    scheduler_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"

    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    transformer_cfg = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
    vae_cfg_path = vae_dir / "config.json"
    vae_spatial_compression = (
        int(json.loads(vae_cfg_path.read_text(encoding="utf-8")).get("scale_factor_spatial", VAE_SPATIAL_COMPRESSION))
        if vae_cfg_path.is_file()
        else VAE_SPATIAL_COMPRESSION
    )
    patch_stride = vae_spatial_compression * int(transformer_cfg["latent_patch_size"])
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_tokens = max(
        params.max_text_tokens,
        config.prefill_chunk_size,
        request_capacity(config.max_active),
        max(spec.patch_tokens for spec in resolutions),
    )

    workspace_pool: MXFP8WorkspacePool | None = None
    if params.quantization == "mxfp8":
        initial_bytes = _workspace_initial_bytes(
            hidden_size=int(transformer_cfg["hidden_size"]),
            intermediate_size=int(transformer_cfg["intermediate_size"]),
            num_attention_heads=int(transformer_cfg["num_attention_heads"]),
            head_dim=int(transformer_cfg["head_dim"]),
            max_tokens=max_tokens,
        )
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=initial_bytes,
            core_storage=core_storage,
        )

    transformer = load_cosmos3_transformer_streaming(
        transformer_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        workspace_pool=workspace_pool,
        core_storage=core_storage,
    )

    vision_encoder = load_cosmos3_vision_encoder(
        vision_dir,
        device=torch_device,
        dtype=config.dtype,
        core_storage=core_storage,
    )

    vae = AutoencoderKLWan.from_pretrained(snapshot_path, subfolder="vae", torch_dtype=config.dtype)
    if hasattr(vae, "encoder"):
        del vae.encoder
    if hasattr(vae, "quant_conv"):
        del vae.quant_conv
    _move_module_persistent(vae.post_quant_conv, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae.decoder, device=torch_device, core_storage=core_storage)
    vae.eval()

    sigma_min = DEFAULT_UNIPC_SIGMA_MIN
    sigma_max = DEFAULT_UNIPC_SIGMA_MAX
    num_train_timesteps = DEFAULT_NUM_TRAIN_TIMESTEPS
    if scheduler_cfg_path.is_file():
        sched_cfg = json.loads(scheduler_cfg_path.read_text(encoding="utf-8"))
        if sched_cfg.get("sigma_min") is not None:
            sigma_min = float(sched_cfg["sigma_min"])
        if sched_cfg.get("sigma_max") is not None:
            sigma_max = float(sched_cfg["sigma_max"])
        if sched_cfg.get("num_train_timesteps") is not None:
            num_train_timesteps = int(sched_cfg["num_train_timesteps"])

    with ExitStack() as transport:
        exchange = None
        if group is not None:
            exchange = PredictionGather(group, torch_device, core_storage, max(r.patch_tokens for r in resolutions))
            transport.callback(exchange.runtime.close)
        prepared = prepare_from_modules(
            transformer=transformer,
            vae=vae,
            vision_encoder=vision_encoder,
            frontend_dir=snapshot_path,
            config=config,
            model_id="nvidia/Cosmos3-Super",
            core_storage=core_storage,
            workspace_pool=workspace_pool,
            scheduler_sigma_min=sigma_min,
            scheduler_sigma_max=sigma_max,
            scheduler_num_train_timesteps=num_train_timesteps,
            exchange=exchange,
            progress=progress,
        )
        # PreparedModel retains the channel through graph teardown and closes it before CoreStorage.
        transport.pop_all()
        return prepared
