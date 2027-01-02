# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared CUDA-graph-safe Qwen-layout (`ImageSettings::Qwen`) vision helpers.

Provides the device upload buffer contract (`QwenVisionInputs`), zero-sync
16x16 patch reconstruction and bilinear active-region resampling, and the
graph-capturable validation/publish wrapper (`PreparedQwenVisionGeneration`)
for Qwen-layout image editing recipes such as FLUX.2-klein.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)

# Max reconstructed patch grid side for 16x16 patches (2048 px supports even 3:1 aspect ratios).
QWEN_UNPATCH_MAX_GRID_SIDE = 128
QWEN_UNPATCH_PATCH_SIZE = 16
QWEN_UNPATCH_MAX_PIXELS_SIDE = QWEN_UNPATCH_MAX_GRID_SIDE * QWEN_UNPATCH_PATCH_SIZE
QWEN_VISION_PIXEL_WIDTH = 1536  # 3 * 2 * 16 * 16.
QWEN_VISION_PATCHES_PER_FEATURE = 4
QWEN_VISION_POSITION_EMBEDDINGS = 2304


@dataclass(frozen=True)
class QwenVisionInputs:
    """Device upload buffers matching Helios's `ImageLayoutKind::Qwen` vision contract."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = 16384,
        pixel_width: int = QWEN_VISION_PIXEL_WIDTH,
    ) -> QwenVisionInputs:
        if max_patches <= 0 or max_patches % QWEN_VISION_PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"max_patches must be a positive multiple of {QWEN_VISION_PATCHES_PER_FEATURE}, got {max_patches}"
            )
        if pixel_width <= 0:
            raise ValueError(f"pixel_width must be positive, got {pixel_width}")

        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, pixel_width), torch.float32),
            vision_interpolation_indices=zeros((max_patches, 4), torch.int64),
            vision_interpolation_weights=zeros((max_patches, 4), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    @property
    def max_patches(self) -> int:
        return int(self.vision_pixel_values.shape[0])

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    def seed_for_capture(self, token_capacity: int) -> None:
        """Populate valid single-image slot-0 upload tensors before CUDA graph warmup/capture."""
        n_patches = min(16, int(token_capacity))
        self.vision_slot.fill_(0)
        self.vision_generation.fill_(1)
        self.vision_num_patches.fill_(n_patches)
        self.vision_cu_seqlens[0] = 0
        self.vision_cu_seqlens[1] = n_patches
        self.vision_feature_offset.fill_(0)
        self.vision_pixel_values.zero_()
        self.vision_interpolation_indices.zero_()
        self.vision_interpolation_weights.zero_()
        self.vision_interpolation_weights[:n_patches, 0] = 1.0
        self.vision_position_ids.zero_()
        for idx in range(n_patches):
            self.vision_position_ids[idx, 0] = idx // 4
            self.vision_position_ids[idx, 1] = idx % 4

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return zero-initialized upload buffers omitted from core weight snapshots."""
        return (
            self.vision_pixel_values,
            self.vision_interpolation_indices,
            self.vision_interpolation_weights,
            self.vision_position_ids,
            self.vision_cu_seqlens,
            self.vision_num_patches,
            self.vision_generation,
            self.vision_feature_offset,
        )


def unpatch_qwen_patches_to_canvas(
    pixels: torch.Tensor,
    position_ids: torch.Tensor,
    num_patches: torch.Tensor,
    patch_arange: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter `[P, 1536]` symmetric `[-1, 1]` 16x16 patches into `[1, 3, 2048, 2048]`."""
    device = pixels.device
    patch_capacity = int(patch_arange.shape[0])
    valid = patch_arange < num_patches.reshape(1).to(torch.int64)
    rows = torch.where(valid, position_ids[:, 0].clamp(0, QWEN_UNPATCH_MAX_GRID_SIDE - 1), 0)
    cols = torch.where(valid, position_ids[:, 1].clamp(0, QWEN_UNPATCH_MAX_GRID_SIDE - 1), 0)
    grid_h = (rows.amax() + 1).clamp(1, QWEN_UNPATCH_MAX_GRID_SIDE)
    grid_w = (cols.amax() + 1).clamp(1, QWEN_UNPATCH_MAX_GRID_SIDE)

    # `pixels` layout per patch: [3 channels, 2 temporal (identical), 16 py, 16 px].
    frame0 = pixels.view(
        patch_capacity, 3, 2, QWEN_UNPATCH_PATCH_SIZE, QWEN_UNPATCH_PATCH_SIZE
    )[:, :, 0, :, :]
    frame0 = torch.where(valid.view(patch_capacity, 1, 1, 1), frame0, 0.0)

    # Slot `sink_cell` absorbs invalid/padded patches without touching active grid cells.
    sink_cell = QWEN_UNPATCH_MAX_GRID_SIDE * QWEN_UNPATCH_MAX_GRID_SIDE
    grid_buf = torch.zeros(
        (sink_cell + 1, 3, QWEN_UNPATCH_PATCH_SIZE, QWEN_UNPATCH_PATCH_SIZE),
        dtype=torch.float32,
        device=device,
    )
    cell_idx = torch.where(valid, rows * QWEN_UNPATCH_MAX_GRID_SIDE + cols, sink_cell)
    grid_buf.index_copy_(0, cell_idx, frame0)
    canvas = (
        grid_buf[:sink_cell]
        .view(
            QWEN_UNPATCH_MAX_GRID_SIDE,
            QWEN_UNPATCH_MAX_GRID_SIDE,
            3,
            QWEN_UNPATCH_PATCH_SIZE,
            QWEN_UNPATCH_PATCH_SIZE,
        )
        .permute(2, 0, 3, 1, 4)
        .reshape(1, 3, QWEN_UNPATCH_MAX_PIXELS_SIDE, QWEN_UNPATCH_MAX_PIXELS_SIDE)
        .contiguous()
    )
    act_h = (grid_h * QWEN_UNPATCH_PATCH_SIZE).to(torch.float32)
    act_w = (grid_w * QWEN_UNPATCH_PATCH_SIZE).to(torch.float32)
    return canvas, act_h, act_w


def sample_active_canvas_region(
    canvas: torch.Tensor,
    act_h: torch.Tensor,
    act_w: torch.Tensor,
    gy: torch.Tensor,
    gx: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync bilinear resample of `canvas[:, :, :act_h, :act_w]` onto normalized `(gy, gx)`."""
    max_side = float(QWEN_UNPATCH_MAX_PIXELS_SIDE)
    # Clamp pixel centers inside [0, act - 1] so upsampling never bleeds into zero-padded border pixels.
    iy = torch.minimum((gy * act_h - 0.5).clamp_min(0.0), (act_h - 1.0).clamp_min(0.0))
    ix = torch.minimum((gx * act_w - 0.5).clamp_min(0.0), (act_w - 1.0).clamp_min(0.0))
    norm_y = ((iy + 0.5) / max_side) * 2.0 - 1.0
    norm_x = ((ix + 0.5) / max_side) * 2.0 - 1.0
    h_out = gy.shape[1]
    w_out = gx.shape[2]
    grid = torch.stack(
        (norm_x.expand(1, h_out, w_out), norm_y.expand(1, h_out, w_out)),
        dim=-1,
    )
    return F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)


class PreparedQwenVisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout patches, run a recipe vision encoder, and publish completion.

    `state` must provide `feature_slots`, `feature_slot`, `generation`, `count`,
    `fslot_owner`, `fslot_generation`, and `write_feature_slot(fslot_mask, encoded_outputs)`.
    """

    def __init__(
        self,
        encoder: nn.Module,
        inputs: QwenVisionInputs,
        state: Any,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
        patches_per_feature: int = QWEN_VISION_PATCHES_PER_FEATURE,
        position_embeddings: int = QWEN_VISION_POSITION_EMBEDDINGS,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)
        self.patches_per_feature = int(patches_per_feature)
        self.position_embeddings = int(position_embeddings)

        device = frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("one_live", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "patch_arange", torch.arange(encoder.patch_capacity, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "fslot_arange",
            torch.arange(state.feature_slots, dtype=torch.int64, device=device),
            persistent=False,
        )

    def forward(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        capacity = int(e.patch_capacity)

        raw_slot = i.vision_slot.to(torch.int64).reshape(1)
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        gen = i.vision_generation.to(torch.int64).reshape(1)
        count = i.vision_num_patches.to(torch.int32).reshape(1)
        offset = i.vision_feature_offset.to(torch.int32).reshape(1)
        features = count // self.patches_per_feature
        fslot_raw = s.feature_slot.to(torch.int64).reshape(1)
        safe_fslot = fslot_raw.clamp(0, s.feature_slots - 1)

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (gen > 0)
            & (count > 0)
            & (count <= capacity)
            & (count % self.patches_per_feature == 0)
            & (offset == 0)
            & (i.vision_cu_seqlens[0] == 0)
            & (i.vision_cu_seqlens[1] == count[0])
            & (fslot_raw >= 0)
            & (fslot_raw < s.feature_slots)
        )

        live = self.patch_arange < count.to(torch.int64)
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]

        valid = valid & (~live[:, None] | torch.isfinite(pixels)).all()
        valid = valid & (~live[:, None] | ((indices >= 0) & (indices < self.position_embeddings))).all()
        valid = valid & (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid = valid & (~live[:, None] | ((positions >= 0) & (positions < QWEN_UNPATCH_MAX_GRID_SIDE))).all()

        safe_mask = valid & live[:, None]
        safe_pixels = torch.where(safe_mask, pixels, 0.0)
        safe_positions = torch.where(safe_mask, positions, 0)
        safe_count = torch.where(valid, count, torch.ones_like(count))

        encoded_outputs = e(safe_pixels, safe_positions, safe_count)
        ok = valid
        for tensor in encoded_outputs:
            if tensor.is_floating_point():
                ok = ok & torch.isfinite(tensor).all()

        fslot_mask = (self.fslot_arange == safe_fslot[0]) & ok[0]
        s.write_feature_slot(fslot_mask, encoded_outputs)
        s.fslot_owner.copy_(
            torch.where(fslot_mask, safe_slot.to(torch.int32).expand(s.feature_slots), s.fslot_owner)
        )
        s.fslot_generation.copy_(
            torch.where(fslot_mask, gen.expand(s.feature_slots), s.fslot_generation)
        )

        slot_mask = (self.slot_indices == safe_slot[0]) & ok[0]
        s.generation.copy_(torch.where(slot_mask, gen.expand(self.slots), s.generation))
        s.count.copy_(torch.where(slot_mask, features.expand(self.slots), s.count))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=i.vision_slot.reshape(1),
            row_generations=i.vision_generation.reshape(1),
            live_rows=self.one_live,
            consumed_tokens=self.zero_gen,
            generated_tokens=self.zero_gen,
            status_value=torch.where(ok, self.status_running, self.status_error),
            error_code=torch.where(ok, self.error_none, self.error_invalid),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )
