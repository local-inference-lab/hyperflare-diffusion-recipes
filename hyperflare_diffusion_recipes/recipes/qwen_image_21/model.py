# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and DECODE modules for Qwen-Image-2.1.

Each stage wraps upstream `transformers` (`Qwen3VLForConditionalGeneration`)
and `diffusers` (`QwenImage21Transformer2DModel`, `AutoencoderKLQwenImage21`,
`FlowMatchEulerDiscreteScheduler`) with static shapes, zero host
synchronization, and cross-step transformer prefix KV caching:

- `QwenImage21PrefixEncoder` (`ENCODE`): executes the Qwen3-VL text backbone
  without the vision tower, `lm_head`, or final `language_model.norm` to yield
  pre-norm `hidden_states[-1]`, drops the `drop_idx` leading system tokens, and
  runs `transformer.txt_in` plus all `num_layers` transformer blocks at `t = 0`
  under strictly causal self-attention to produce stacked post-RoPE prefix
  `(K, V)` tensors of shape `(B, T, num_layers, 2, num_heads, head_dim)`.
- `QwenImage21Denoiser` (`DENOISE`): computes 3-axis target-image complex RoPE
  on device with `frame_index = effective_text_len`, runs target image tokens
  through `transformer.img_in`, all `num_layers` blocks attending over
  `[prefix_k, target_k]` and `[prefix_v, target_v]` with a device key-validity
  mask, `norm_out`, `proj_out`, and an FP32 FlowMatch Euler step.
- `QwenImage21Decoder` (`DECODE`): unpacks `(B, H_lat * W_lat, C)` latents to
  `(B, C, 1, H_lat, W_lat)`, applies `latents_std`/`latents_mean`
  denormalization, runs the stateless single-frame `AutoencoderKLQwenImage21`
  decoder path, slices RGB channels from the decoded frame, and converts
  `[-1, 1]` pixels to contiguous `uint8` HWC RGB.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import (
    AutoencoderKLQwenImage21,
    _patchify,
    _unpatchify,
)
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    Cosmos3VisionEncoder,
    Cosmos3VisionMetadata,
)
from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    unit_range_rgb_to_uint8_hwc,
    unit_range_rgba_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    CONDITION_CANVASES,
    DEFAULT_DROP_IDX,
    DEFAULT_STEPS,
    MAX_REF_LATENT_TOKENS,
    MAX_TEXT_TOKENS,
    MAX_VIT_TOKENS,
    QWEN_IMAGE_21_SYSTEM_PROMPT,
    QWEN_IMAGE_TOKEN_ID,
    VAE_SPATIAL_COMPRESSION,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    VISION_POSITION_EMBEDDINGS,
)

# Max reconstructed 16x16 patch grid side for Helios Qwen vision patches at max_pixels = 1024*1024.
_UNPATCH_MAX_GRID_SIDE = 128
_UNPATCH_PATCH_SIZE = 16
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_PATCH_SIZE  # 2048 px.
_BLOCK_CAUSAL_QUERY_CHUNK = 1024


def compute_drop_idx(
    tokenizer_dir: str | Path,
    *,
    system_prompt: str = QWEN_IMAGE_21_SYSTEM_PROMPT,
) -> int:
    """Compute the number of leading system-message tokens dropped before transformer input.

    Tokenizes the exact `<|im_start|>system\\n{system_prompt}<|im_end|>\\n`
    prefix with `tokenizer.json` (`add_special_tokens=False`), matching
    `QwenImage21Pipeline._drop_idx`.
    """
    tok_path = Path(tokenizer_dir) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    prefix_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    return len(tokenizer.encode(prefix_text, add_special_tokens=False).ids)


def build_qwen_image_21_schedule(
    *,
    image_seq_len: int,
    num_steps: int = DEFAULT_STEPS,
    sample_sigmas: Sequence[float] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
) -> FixedSigmaSchedule:
    """Build a device-resident `FixedSigmaSchedule` matching `QwenImage21Pipeline`.

    Supports both fixed checkpoint `sample_sigmas` (such as Turbo's 8-step
    grid) and dynamic-shift `FlowMatchEulerDiscreteScheduler` schedules (such
    as base Qwen-Image-2.1 with `use_dynamic_shifting=True` and
    `shift_terminal=0.02`).
    """
    if type(image_seq_len) is not int or image_seq_len <= 0:
        raise ValueError(f"image_seq_len must be a positive integer, got {image_seq_len}")
    if type(num_steps) is not int or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps}")

    if scheduler_config is not None:
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(scheduler_config))
    elif sample_sigmas is not None:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=False,
            shift_terminal=None,
            base_image_seq_len=256,
            max_image_seq_len=8192,
            base_shift=0.5,
            max_shift=0.9,
            time_shift_type="exponential",
        )
    else:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=True,
            shift_terminal=0.02,
            base_image_seq_len=256,
            max_image_seq_len=8192,
            base_shift=0.5,
            max_shift=0.9,
            time_shift_type="exponential",
        )

    if sample_sigmas is not None:
        raw_sigmas = [float(s) for s in sample_sigmas]
        if len(raw_sigmas) != num_steps:
            raise ValueError(
                f"sample_sigmas length {len(raw_sigmas)} does not match num_steps {num_steps}"
            )
    else:
        raw_sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps).tolist()

    mu = calculate_shift(
        image_seq_len,
        base_seq_len=scheduler.config.get("base_image_seq_len", 256),
        max_seq_len=scheduler.config.get("max_image_seq_len", 4096),
        base_shift=scheduler.config.get("base_shift", 0.5),
        max_shift=scheduler.config.get("max_shift", 1.15),
    )
    scheduler.set_timesteps(sigmas=raw_sigmas, mu=mu)
    return FixedSigmaSchedule(
        scheduler.sigmas.clone(),
        scheduler.timesteps.clone(),
        data_ward=False,
    )


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex rotary embeddings to `(B, S, H, D)` query or key tensors."""
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_view = freqs_cis.unsqueeze(1) if freqs_cis.ndim == 2 else freqs_cis.unsqueeze(2)
    return torch.view_as_real(x_complex * freqs_view).flatten(3).type_as(x)


def _index_rope_freqs(freq_table: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Index a 1-D rotary table safely with negative coordinates (CUDA `index_select` parity)."""
    length = freq_table.shape[0]
    safe = torch.where(indices < 0, indices + length, indices).clamp(0, length - 1)
    return freq_table.index_select(0, safe)


@dataclass(frozen=True)
class QwenImage21VisionInputs:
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
        max_patches: int = 4096,
        pixel_width: int = VISION_PIXEL_WIDTH,
    ) -> QwenImage21VisionInputs:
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


@dataclass
class QwenImage21VisionState:
    """Recipe-private device storage for per-slot multi-image Qwen3-VL ViT + VAE reference encodings."""

    feature_slots: int
    request_slots: int
    max_images: int
    generation: torch.Tensor        # int64[request_slots]
    count: torch.Tensor             # int32[request_slots]
    feature_slot: torch.Tensor      # int32[1]
    vit_features: torch.Tensor      # bf16[feature_slots, max_images, max_vit_tokens, packed_vit_width]
    vit_grid: torch.Tensor          # int32[feature_slots, max_images, 2]
    vae_latents: torch.Tensor       # bf16[feature_slots, max_images, max_ref_tokens, z_dim]
    vae_grid: torch.Tensor          # int32[feature_slots, max_images, 2]
    raw_features: torch.Tensor      # int32[feature_slots, max_images]
    image_count: torch.Tensor       # int32[feature_slots]
    fslot_generation: torch.Tensor  # int64[feature_slots]
    fslot_owner: torch.Tensor       # int32[feature_slots]

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        device: torch.device | str,
        max_images: int = VISION_MAX_IMAGES,
        dtype: torch.dtype = torch.bfloat16,
        max_vit_tokens: int = MAX_VIT_TOKENS,
        packed_vit_width: int = 4 * 4096,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        latent_channels: int = 64,
    ) -> QwenImage21VisionState:
        if max_images < 1:
            raise ValueError(f"max_images must be at least 1, got {max_images}")
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            max_images=int(max_images),
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vit_features=torch.zeros(
                (feature_slots, max_images, max_vit_tokens, packed_vit_width),
                dtype=dtype,
                device=device,
            ),
            vit_grid=torch.zeros((feature_slots, max_images, 2), dtype=torch.int32, device=device),
            vae_latents=torch.zeros(
                (feature_slots, max_images, max_ref_tokens, latent_channels),
                dtype=dtype,
                device=device,
            ),
            vae_grid=torch.zeros((feature_slots, max_images, 2), dtype=torch.int32, device=device),
            raw_features=torch.zeros((feature_slots, max_images), dtype=torch.int32, device=device),
            image_count=torch.zeros((feature_slots,), dtype=torch.int32, device=device),
            fslot_generation=torch.zeros((feature_slots,), dtype=torch.int64, device=device),
            fslot_owner=torch.full((feature_slots,), -1, dtype=torch.int32, device=device),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.vit_features.zero_()
        self.vit_grid.zero_()
        self.vae_latents.zero_()
        self.vae_grid.zero_()
        self.raw_features.zero_()
        self.image_count.zero_()
        self.fslot_generation.zero_()
        self.fslot_owner.fill_(-1)

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.vit_features,
            self.vit_grid,
            self.vae_latents,
            self.vae_grid,
            self.raw_features,
            self.image_count,
            self.fslot_generation,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.feature_slot,
            self.vit_grid,
            self.vae_grid,
            self.raw_features,
            self.image_count,
            self.fslot_generation,
            self.fslot_owner,
        )


def _precompute_qwen3vl_vit_tables(
    canvases: tuple[tuple[int, int], ...],
    *,
    patch_size: int,
    merge_size: int,
    num_grid_per_side: int,
    interpolation_mode: str,
    interpolation_align_corners: bool,
    patch_capacity: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Precompute exact Qwen3-VL ViT interpolation, position, and merge-block gather tables."""
    num_canvases = len(canvases)
    interp_indices = torch.zeros((num_canvases, patch_capacity, 4), dtype=torch.int64)
    interp_weights = torch.zeros((num_canvases, patch_capacity, 4), dtype=torch.float32)
    pos_ids = torch.zeros((num_canvases, patch_capacity, 2), dtype=torch.int64)
    gather_rows = torch.zeros((num_canvases, patch_capacity), dtype=torch.int64)
    gather_cols = torch.zeros((num_canvases, patch_capacity), dtype=torch.int64)
    vit_grid_hw = torch.zeros((num_canvases, 2), dtype=torch.int32)
    vae_grid_hw = torch.zeros((num_canvases, 2), dtype=torch.int32)
    num_patches_t = torch.zeros((num_canvases,), dtype=torch.int32)

    for idx, (w, h) in enumerate(canvases):
        gh = h // patch_size
        gw = w // patch_size
        n_patches = gh * gw
        if n_patches > patch_capacity:
            raise ValueError(
                f"canvas {w}x{h} needs {n_patches} ViT patches > capacity {patch_capacity}"
            )
        if gh % merge_size != 0 or gw % merge_size != 0:
            raise ValueError(f"canvas {w}x{h} patch grid {gh}x{gw} must be divisible by merge_size={merge_size}")
        grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.long)
        ii, iw = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=num_grid_per_side,
            mode=interpolation_mode,
            align_corners=interpolation_align_corners,
            spatial_merge_size=merge_size,
        )
        pids = get_vision_position_ids(grid_thw, merge_size)
        interp_indices[idx, :n_patches] = ii
        interp_weights[idx, :n_patches] = iw.to(torch.float32)
        pos_ids[idx, :n_patches] = pids
        vit_grid_hw[idx, 0] = gh // merge_size
        vit_grid_hw[idx, 1] = gw // merge_size
        vae_grid_hw[idx, 0] = gh
        vae_grid_hw[idx, 1] = gw
        num_patches_t[idx] = n_patches

        p = 0
        for by in range(gh // merge_size):
            for bx in range(gw // merge_size):
                for dy in range(merge_size):
                    for dx in range(merge_size):
                        gather_rows[idx, p] = by * merge_size + dy
                        gather_cols[idx, p] = bx * merge_size + dx
                        p += 1

    return (
        interp_indices,
        interp_weights,
        pos_ids,
        gather_rows,
        gather_cols,
        vit_grid_hw,
        vae_grid_hw,
        num_patches_t,
    )


class QwenImage21VisionEncoder(nn.Module):
    """Coupled dual-branch CUDA-graph-safe encoder: Qwen3-VL ViT + `AutoencoderKLQwenImage21`.

    Because `QwenImage21Transformer2DModel` replaces each `<|image_pad|>` token with a 2x2
    group of unpatched VAE latent tokens, both the ViT and the VAE encode the same selected
    aspect-matched canvas `(W_c, H_c)` from `condition_canvases`.
    """

    def __init__(
        self,
        vision_model: nn.Module,
        vae: AutoencoderKLQwenImage21,
        *,
        patch_capacity: int,
        condition_canvases: tuple[tuple[int, int], ...] = CONDITION_CANVASES,
        vit_patch_capacity: int = MAX_REF_LATENT_TOKENS,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    ) -> None:
        super().__init__()
        if not condition_canvases:
            raise ValueError("QwenImage21VisionEncoder requires at least one condition canvas")
        self.patch_capacity = int(patch_capacity)
        self.vit_patch_capacity = int(vit_patch_capacity)
        self.max_ref_tokens = int(max_ref_tokens)
        self.condition_canvases = tuple((int(w), int(h)) for w, h in condition_canvases)
        self.spatial_compression = int(vae.spatial_compression_ratio)
        self.vae_in_channels = int(vae.config.in_channels)
        self.latent_channels = int(vae.config.z_dim)
        self.vae_patch_size = vae.config.patch_size

        self.vit_encoder = Cosmos3VisionEncoder(vision_model, patch_capacity=self.vit_patch_capacity)
        self.vae_encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.packed_vit_width = self.vit_encoder.packed_feature_width
        self.num_position_embeddings = self.vit_encoder.num_position_embeddings
        self.vit_patch_size = int(vision_model.config.patch_size)
        self.vit_merge_size = int(vision_model.config.spatial_merge_size)
        self.vit_pixel_width = self.vit_encoder.pixel_width

        device = self.quant_conv.weight.device
        dtype = self.quant_conv.weight.dtype
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=dtype, device=device).view(
                1, self.latent_channels, 1, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "latents_inv_std",
            (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32, device=device))
            .to(dtype=dtype)
            .view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "canvas_log_aspects",
            torch.tensor(
                [math.log(float(w) / float(h)) for w, h in self.condition_canvases],
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )

        (
            interp_indices,
            interp_weights,
            vit_pos_ids,
            gather_rows,
            gather_cols,
            vit_grid_hw,
            vae_grid_hw,
            num_patches_t,
        ) = _precompute_qwen3vl_vit_tables(
            self.condition_canvases,
            patch_size=self.vit_patch_size,
            merge_size=self.vit_merge_size,
            num_grid_per_side=int(vision_model.num_grid_per_side),
            interpolation_mode=str(vision_model.interpolation_mode),
            interpolation_align_corners=bool(vision_model.interpolation_align_corners),
            patch_capacity=self.vit_patch_capacity,
        )
        self.register_buffer("vit_interp_indices_table", interp_indices.to(device), persistent=False)
        self.register_buffer("vit_interp_weights_table", interp_weights.to(device), persistent=False)
        self.register_buffer("vit_pos_ids_table", vit_pos_ids.to(device), persistent=False)
        self.register_buffer("vit_rows_table", gather_rows.to(device), persistent=False)
        self.register_buffer("vit_cols_table", gather_cols.to(device), persistent=False)
        self.register_buffer("vit_grid_hw", vit_grid_hw.to(device), persistent=False)
        self.register_buffer("vae_grid_hw", vae_grid_hw.to(device), persistent=False)
        self.register_buffer("vit_num_patches_table", num_patches_t.to(device), persistent=False)

        for idx, (w, h) in enumerate(self.condition_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"canvas_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"canvas_gx_{idx}", gx.view(1, 1, w), persistent=False)

    def _unpatch_to_canvas(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pixels.device
        valid = self.patch_arange < num_patches.reshape(1).to(torch.int64)
        rows = torch.where(valid, position_ids[:, 0].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        cols = torch.where(valid, position_ids[:, 1].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        grid_h = (torch.where(valid, rows, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)
        grid_w = (torch.where(valid, cols, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)

        frame0 = pixels.view(self.patch_capacity, 3, 2, _UNPATCH_PATCH_SIZE, _UNPATCH_PATCH_SIZE)[:, :, 0, :, :]
        frame0 = torch.where(valid.view(self.patch_capacity, 1, 1, 1), frame0, 0.0)
        sink_cell = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_MAX_GRID_SIDE
        grid_buf = torch.zeros(
            (sink_cell + 1, 3, _UNPATCH_PATCH_SIZE, _UNPATCH_PATCH_SIZE),
            dtype=torch.float32,
            device=device,
        )
        cell_idx = torch.where(valid, rows * _UNPATCH_MAX_GRID_SIDE + cols, sink_cell)
        grid_buf.index_copy_(0, cell_idx, frame0)
        canvas = (
            grid_buf[:sink_cell]
            .view(
                _UNPATCH_MAX_GRID_SIDE,
                _UNPATCH_MAX_GRID_SIDE,
                3,
                _UNPATCH_PATCH_SIZE,
                _UNPATCH_PATCH_SIZE,
            )
            .permute(2, 0, 3, 1, 4)
            .reshape(1, 3, _UNPATCH_MAX_PIXELS_SIDE, _UNPATCH_MAX_PIXELS_SIDE)
            .contiguous()
        )
        act_h = (grid_h * _UNPATCH_PATCH_SIZE).to(torch.float32)
        act_w = (grid_w * _UNPATCH_PATCH_SIZE).to(torch.float32)
        return canvas, act_h, act_w

    def _sample_active_region(
        self,
        canvas: torch.Tensor,
        act_h: torch.Tensor,
        act_w: torch.Tensor,
        gy: torch.Tensor,
        gx: torch.Tensor,
    ) -> torch.Tensor:
        h_scale = act_h / float(_UNPATCH_MAX_PIXELS_SIDE)
        w_scale = act_w / float(_UNPATCH_MAX_PIXELS_SIDE)
        norm_y = (gy * h_scale) * 2.0 - 1.0
        norm_x = (gx * w_scale) * 2.0 - 1.0
        h_out = gy.shape[1]
        w_out = gx.shape[2]
        grid = torch.stack(
            (norm_x.expand(1, h_out, w_out), norm_y.expand(1, h_out, w_out)),
            dim=-1,
        )
        return F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def _encode_vae_canvas(self, img_m11: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 3, H, W]` in `[-1, 1]` through `AutoencoderKLQwenImage21` into `[max_ref_tokens, z_dim]`."""
        vae_dtype = self.quant_conv.weight.dtype
        img = img_m11.to(dtype=vae_dtype)
        if self.vae_in_channels == 4:
            # Helios uploads RGB patches; append an opaque alpha plane (+1.0 in [-1, 1]).
            alpha = torch.ones_like(img[:, :1])
            img = torch.cat((img, alpha), dim=1)
        x5 = img.unsqueeze(2).contiguous()
        if self.vae_patch_size is not None:
            x5 = _patchify(x5, patch_size=self.vae_patch_size)
        enc = self.quant_conv(self.vae_encoder(x5, feat_cache=None))
        mode = enc[:, : self.latent_channels]
        norm_latents = (mode - self.latents_mean) * self.latents_inv_std
        h_lat, w_lat = norm_latents.shape[3:]
        flat = norm_latents.view(self.latent_channels, h_lat * w_lat).transpose(0, 1).contiguous()
        n_tok = int(flat.shape[0])
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros(
                (self.max_ref_tokens - n_tok, self.latent_channels),
                dtype=flat.dtype,
                device=flat.device,
            )
            return torch.cat((flat, pad), dim=0)
        return flat[: self.max_ref_tokens]

    def _pack_qwen3vl_patches(self, img_m11: torch.Tensor, canvas_idx: int) -> torch.Tensor:
        """Pack `[1, 3, H, W]` in `[-1, 1]` into `[vit_patch_capacity, pixel_width]` merge-block order."""
        ps = self.vit_patch_size
        _, _, h, w = img_m11.shape
        gh = h // ps
        gw = w // ps
        patches = img_m11.squeeze(0).view(3, gh, ps, gw, ps).permute(1, 3, 0, 2, 4).contiguous()
        patches_t2 = patches.unsqueeze(3).expand(gh, gw, 3, 2, ps, ps).reshape(gh * gw, self.vit_pixel_width)
        n_patches = gh * gw
        rows = self.vit_rows_table[canvas_idx]
        cols = self.vit_cols_table[canvas_idx]
        flat_idx = (rows[:n_patches] * gw + cols[:n_patches]).clamp(0, n_patches - 1)
        ordered = patches_t2.index_select(0, flat_idx)
        if n_patches < self.vit_patch_capacity:
            pad = torch.zeros(
                (self.vit_patch_capacity - n_patches, self.vit_pixel_width),
                dtype=ordered.dtype,
                device=ordered.device,
            )
            return torch.cat((ordered, pad), dim=0)
        return ordered[: self.vit_patch_capacity]

    def forward(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one image into `(vit_features, vit_grid, vae_latents, vae_grid)`."""
        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, position_ids, num_patches)
        log_aspect = torch.log(act_w / act_h.clamp_min(1.0))
        best_idx = torch.argmin((self.canvas_log_aspects - log_aspect).abs()).reshape(1)

        vae_dtype = self.quant_conv.weight.dtype
        selected_vae = torch.zeros(
            (self.max_ref_tokens, self.latent_channels), dtype=vae_dtype, device=pixels.device
        )
        selected_vit_patches = torch.zeros(
            (self.vit_patch_capacity, self.vit_pixel_width), dtype=torch.float32, device=pixels.device
        )
        for idx in range(len(self.condition_canvases)):
            is_sel = (best_idx == idx).view(1, 1)
            img_m11 = self._sample_active_region(
                canvas,
                act_h,
                act_w,
                getattr(self, f"canvas_gy_{idx}"),
                getattr(self, f"canvas_gx_{idx}"),
            )
            vae_lat = self._encode_vae_canvas(img_m11)
            selected_vae = torch.where(is_sel, vae_lat, selected_vae)

            vit_p = self._pack_qwen3vl_patches(img_m11, idx)
            selected_vit_patches = torch.where(is_sel, vit_p, selected_vit_patches)

        vit_interp_idx = self.vit_interp_indices_table.index_select(0, best_idx).squeeze(0)
        vit_interp_w = self.vit_interp_weights_table.index_select(0, best_idx).squeeze(0)
        vit_pos = self.vit_pos_ids_table.index_select(0, best_idx).squeeze(0)
        vit_num = self.vit_num_patches_table.index_select(0, best_idx)
        cu_seqlens = torch.cat((torch.zeros((1,), dtype=torch.int32, device=pixels.device), vit_num), dim=0)
        vit_meta = Cosmos3VisionMetadata(
            interpolation_indices=vit_interp_idx,
            interpolation_weights=vit_interp_w,
            position_ids=vit_pos,
            cu_seqlens=cu_seqlens,
            num_patches=vit_num,
        )
        vit_features = self.vit_encoder(selected_vit_patches, vit_meta)
        vit_grid = self.vit_grid_hw.index_select(0, best_idx).squeeze(0)
        vae_grid = self.vae_grid_hw.index_select(0, best_idx).squeeze(0)
        return vit_features, vit_grid, selected_vae, vae_grid


class PreparedQwenImage21VisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout patches, run coupled ViT+VAE encoder, and publish slot state."""

    def __init__(
        self,
        encoder: QwenImage21VisionEncoder,
        inputs: QwenImage21VisionInputs,
        state: QwenImage21VisionState,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
        features_per_request: int = VISION_FEATURES_PER_REQUEST,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)
        self.features_per_request = int(features_per_request)

        device = frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("one_live", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("patch_arange", torch.arange(encoder.patch_capacity, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_arange", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "fslot_arange",
            torch.arange(state.feature_slots, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "img_arange",
            torch.arange(state.max_images, dtype=torch.int32, device=device),
            persistent=False,
        )

    def forward(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        capacity = e.patch_capacity

        raw_slot = i.vision_slot.to(torch.int64).reshape(1)
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        gen = i.vision_generation.to(torch.int64).reshape(1)
        count = i.vision_num_patches.to(torch.int32).reshape(1)
        offset = i.vision_feature_offset.to(torch.int32).reshape(1)
        features = count // VISION_PATCHES_PER_FEATURE
        fslot_raw = s.feature_slot.to(torch.int64).reshape(1)
        safe_fslot = fslot_raw.clamp(0, s.feature_slots - 1)

        slot_cur_gen = s.generation.index_select(0, safe_slot)
        slot_cur_cnt = s.count.index_select(0, safe_slot)
        fslot_cur_imgs = s.image_count.index_select(0, safe_fslot)
        fslot_cur_gen = s.fslot_generation.index_select(0, safe_fslot)
        fslot_cur_own = s.fslot_owner.index_select(0, safe_fslot).to(torch.int64)
        fslot_raw_feats = s.raw_features.index_select(0, safe_fslot).squeeze(0)
        prior_mask = self.img_arange < fslot_cur_imgs
        expected_fslot_off = torch.where(prior_mask, fslot_raw_feats, 0).sum().reshape(1).to(torch.int32)

        is_first = offset == 0
        seq_append_ok = (
            (offset > 0)
            & (slot_cur_gen == gen)
            & (slot_cur_cnt == offset)
            & (fslot_cur_gen == gen)
            & (fslot_cur_own == raw_slot)
            & (fslot_cur_imgs >= 1)
            & (fslot_cur_imgs < s.max_images)
            & (expected_fslot_off == offset)
        )

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (gen > 0)
            & (count > 0)
            & (count <= capacity)
            & (count % VISION_PATCHES_PER_FEATURE == 0)
            & (offset >= 0)
            & (offset.to(torch.int64) + features.to(torch.int64) <= self.features_per_request)
            & (is_first | seq_append_ok)
            & (i.vision_cu_seqlens[0:1] == 0)
            & (i.vision_cu_seqlens[1:2] == count)
            & (fslot_raw >= 0)
            & (fslot_raw < s.feature_slots)
        )

        live = self.patch_arange < count.to(torch.int64)
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]

        valid = valid & (~live[:, None] | torch.isfinite(pixels)).all()
        valid = valid & (~live[:, None] | ((indices >= 0) & (indices < VISION_POSITION_EMBEDDINGS))).all()
        valid = valid & (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid = valid & (~live[:, None] | ((positions >= 0) & (positions < _UNPATCH_MAX_GRID_SIDE))).all()

        safe_mask = valid & live[:, None]
        safe_pixels = torch.where(safe_mask, pixels, 0.0)
        safe_positions = torch.where(safe_mask, positions, 0)
        safe_count = torch.where(valid, count, torch.ones_like(count))

        vit_features, vit_grid, vae_latents, vae_grid = e(safe_pixels, safe_positions, safe_count)
        finite = torch.isfinite(vit_features).all() & torch.isfinite(vae_latents).all()
        ok = valid & finite

        img_idx = torch.where(is_first, torch.zeros_like(fslot_cur_imgs), fslot_cur_imgs)
        new_img_count = img_idx + 1
        new_total_feats = offset + features

        fslot_hit = (self.fslot_arange == safe_fslot[0]) & ok[0]
        target_img = self.img_arange == img_idx[0]
        clear_stale = is_first[0] & (self.img_arange > 0)
        write_mask_2d = fslot_hit[:, None] & target_img[None, :]
        clear_mask_2d = fslot_hit[:, None] & clear_stale[None, :]

        s.vit_features.copy_(
            torch.where(
                write_mask_2d[:, :, None, None],
                vit_features.view(1, 1, *vit_features.shape),
                torch.where(clear_mask_2d[:, :, None, None], 0, s.vit_features),
            )
        )
        s.vit_grid.copy_(
            torch.where(
                write_mask_2d[:, :, None],
                vit_grid.view(1, 1, 2),
                torch.where(clear_mask_2d[:, :, None], 0, s.vit_grid),
            )
        )
        s.vae_latents.copy_(
            torch.where(
                write_mask_2d[:, :, None, None],
                vae_latents.view(1, 1, *vae_latents.shape),
                torch.where(clear_mask_2d[:, :, None, None], 0, s.vae_latents),
            )
        )
        s.vae_grid.copy_(
            torch.where(
                write_mask_2d[:, :, None],
                vae_grid.view(1, 1, 2),
                torch.where(clear_mask_2d[:, :, None], 0, s.vae_grid),
            )
        )
        s.raw_features.copy_(
            torch.where(
                write_mask_2d,
                features.view(1, 1),
                torch.where(clear_mask_2d, 0, s.raw_features),
            )
        )
        s.image_count.copy_(torch.where(fslot_hit, new_img_count, s.image_count))
        s.fslot_generation.copy_(torch.where(fslot_hit, gen, s.fslot_generation))
        s.fslot_owner.copy_(torch.where(fslot_hit, raw_slot.to(torch.int32), s.fslot_owner))

        slot_hit = (self.slot_arange == safe_slot[0]) & ok[0]
        s.generation.copy_(torch.where(slot_hit, gen, s.generation))
        s.count.copy_(torch.where(slot_hit, new_total_feats, s.count))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=i.vision_slot.reshape(1),
            row_generations=i.vision_generation.reshape(1),
            live_rows=self.one_live,
            consumed_tokens=features.to(torch.int64),
            generated_tokens=self.zero_gen,
            status_value=torch.where(ok, self.status_running, self.status_error),
            error_code=torch.where(ok, self.error_none, self.error_invalid),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class QwenImage21PrefixEncoder(nn.Module):
    """Combined Qwen3-VL text encoder and causal transformer prefix KV extractor.

    Discards Qwen3-VL's vision tower, `lm_head`, and `language_model.norm` so
    the text backbone produces pre-final-norm `hidden_states[-1]`. Drops the
    `drop_idx` leading system tokens and runs the remaining prefix through
    `transformer.txt_in` and all `num_layers` transformer blocks at `t = 0`
    under strictly causal self-attention. Returns post-RoPE prefix `(K, V)`
    tensors of shape `(B, T, num_layers, 2, num_heads, head_dim)` with
    positions `>= T - drop_idx` zero-padded.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: QwenImage21Transformer2DModel,
        *,
        drop_idx: int = DEFAULT_DROP_IDX,
        max_prefix_tokens: int = MAX_TEXT_TOKENS,
        max_images: int = VISION_MAX_IMAGES,
        max_vit_tokens: int = MAX_VIT_TOKENS,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        num_deepstack: int = 3,
    ) -> None:
        super().__init__()
        if not transformer.config.causal_condition:
            raise ValueError(
                "QwenImage21PrefixEncoder requires transformer.config.causal_condition=True"
            )
        if type(drop_idx) is not int or drop_idx < 0:
            raise ValueError(f"drop_idx must be a non-negative integer, got {drop_idx}")
        if type(max_prefix_tokens) is not int or max_prefix_tokens <= 0:
            raise ValueError(f"max_prefix_tokens must be a positive integer, got {max_prefix_tokens}")

        language_model = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        if language_model is None or not hasattr(language_model, "layers"):
            raise TypeError(
                "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
            )

        self.drop_idx = drop_idx
        self.max_prefix_tokens = max_prefix_tokens
        self.max_images = int(max_images)
        self.max_vit_tokens = int(max_vit_tokens)
        self.image_token_id = int(image_token_id)
        self.num_deepstack = int(num_deepstack)
        self.hidden_size = int(language_model.config.hidden_size)
        self.num_text_heads = int(language_model.config.num_attention_heads)
        self.num_text_kv_heads = int(language_model.config.num_key_value_heads)
        self.text_head_dim = int(language_model.config.head_dim)
        self.embed_tokens = language_model.embed_tokens
        self.rotary_emb = language_model.rotary_emb
        self.layers = nn.ModuleList(list(language_model.layers))

        # Share transformer parameters directly with QwenImage21Denoiser without weight duplication.
        self.transformer = transformer
        self.num_layers = len(transformer.transformer_blocks)
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)

        # Legacy T2I `forward()` uses strictly sequential text positions up to the RoPE table limit (8192).
        t2i_rope_cap = min(max_prefix_tokens, 8192)
        pos = torch.arange(t2i_rope_cap, dtype=torch.long)
        prefix_freqs = torch.cat(
            [transformer.pos_embed.freqs[axis][pos] for axis in range(3)], dim=-1
        ).clone().contiguous()
        self.register_buffer("prefix_freqs", prefix_freqs, persistent=False)
        for axis in range(3):
            self.register_buffer(
                f"rope_freqs_{axis}",
                transformer.pos_embed.freqs[axis].clone().contiguous(),
                persistent=False,
            )
        self.register_buffer("zero_timestep", torch.zeros((1,), dtype=torch.float32), persistent=False)
        self.register_buffer("drop_idx_t", torch.tensor(drop_idx, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "position_arange",
            torch.arange(t2i_rope_cap + drop_idx, dtype=torch.long),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        transformer: QwenImage21Transformer2DModel,
        *,
        subfolder: str = "text_encoder",
        drop_idx: int | None = None,
        max_prefix_tokens: int = MAX_TEXT_TOKENS,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> QwenImage21PrefixEncoder:
        """Load `Qwen3VLForConditionalGeneration` and discard unused vision, head, and norm modules."""
        from transformers import Qwen3VLForConditionalGeneration

        snapshot_path = Path(snapshot)
        resolved_drop = drop_idx
        if resolved_drop is None:
            tok_dir = snapshot_path / "processor"
            if not tok_dir.is_dir():
                tok_dir = snapshot_path / "tokenizer"
            resolved_drop = compute_drop_idx(tok_dir if tok_dir.is_dir() else snapshot_path)

        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot_path, subfolder=subfolder, dtype=dtype
        )
        wrapper = cls(
            full_model,
            transformer,
            drop_idx=resolved_drop,
            max_prefix_tokens=max_prefix_tokens,
        )
        del full_model
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def encode_text_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, T)` token IDs into pre-final-norm Qwen3-VL `(B, T, hidden_size)` states."""
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        if seq_len <= self.position_arange.shape[0]:
            base_pos = self.position_arange[:seq_len]
        else:
            base_pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        text_position_ids = base_pos.unsqueeze(0).expand(batch_size, seq_len)
        mrope_position_ids = base_pos.view(1, 1, seq_len).expand(3, batch_size, seq_len)
        position_embeddings = self.rotary_emb(hidden_states, mrope_position_ids)

        causal_mask = None
        if attention_mask is not None:
            from transformers.masking_utils import create_causal_mask

            causal_mask = create_causal_mask(
                config=self.layers[0].self_attn.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=text_position_ids,
            )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=text_position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        text_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, T)` token IDs into stacked post-RoPE prefix KV states.

        Returns a contiguous tensor of shape
        `(B, T, num_layers, 2, num_heads, head_dim)` where valid causal prefix
        entries occupy `[:, :T - drop_idx]` and trailing positions are zero.
        """
        del text_length
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        prefix_len = seq_len - self.drop_idx
        if prefix_len <= 0:
            raise ValueError(
                f"input sequence length {seq_len} must exceed drop_idx {self.drop_idx}"
            )
        if prefix_len > self.prefix_freqs.shape[0]:
            raise ValueError(
                f"prefix length {prefix_len} exceeds precomputed prefix_freqs capacity {self.prefix_freqs.shape[0]}"
            )

        text_hidden = self.encode_text_hidden_states(input_ids, attention_mask=attention_mask)
        trimmed = text_hidden[:, self.drop_idx :, :]

        model_dtype = self.transformer.txt_in.in_layer.weight.dtype
        hidden_states = self.transformer.txt_in(trimmed.to(model_dtype))

        t_zero = self.zero_timestep.to(dtype=hidden_states.dtype).expand(batch_size)
        temb_zero = self.transformer.time_text_embed(t_zero, hidden_states)
        mod_zero = self.transformer.modulation(temb_zero)
        mod1, mod2 = mod_zero.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate1_tanh = gate1.unsqueeze(1).tanh()
        gate2_tanh = gate2.unsqueeze(1).tanh()

        prefix_rotary = self.prefix_freqs[:prefix_len]
        kv_layers: list[torch.Tensor] = []

        for layer_idx, block in enumerate(self.transformer.transformer_blocks):
            img_modulated = block.img_norm1(hidden_states) * (1 + scale1)
            attn = block.attn
            head_dim = attn.inner_dim // attn.heads
            key = attn.to_k(img_modulated).unflatten(-1, (-1, head_dim))
            value = attn.to_v(img_modulated).unflatten(-1, (-1, head_dim))
            key = attn.norm_k(key).to(value.dtype)
            key = _apply_rotary_emb(key, prefix_rotary)
            kv_layers.append(torch.stack((key, value), dim=2))

            # Prefix hidden states after the final block are discarded by target-only decoding.
            if layer_idx + 1 < self.num_layers:
                query = attn.to_q(img_modulated).unflatten(-1, (-1, head_dim))
                query = attn.norm_q(query).to(value.dtype)
                query = _apply_rotary_emb(query, prefix_rotary)

                attn_out = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                ).transpose(1, 2)
                attn_out = attn_out.flatten(2, 3).type_as(query)
                attn_out = attn.to_out[1](attn.to_out[0](attn_out))
                hidden_states = hidden_states + gate1_tanh * attn_out

                img_modulated2 = block.img_norm2(hidden_states) * (1 + scale2)
                hidden_states = hidden_states + gate2_tanh * block.img_mlp(img_modulated2)
                if hidden_states.dtype == torch.float16:
                    hidden_states = hidden_states.clip(-65504, 65504)

        prefix_kv = torch.stack(kv_layers, dim=2)
        if self.drop_idx > 0:
            pad = torch.zeros(
                (batch_size, self.drop_idx, self.num_layers, 2, self.num_heads, self.head_dim),
                dtype=prefix_kv.dtype,
                device=prefix_kv.device,
            )
            prefix_kv = torch.cat((prefix_kv, pad), dim=1)
        return prefix_kv.contiguous()

    def _run_qwen3vl_multimodal(
        self,
        vlm_ids: torch.Tensor,
        vlm_len: torch.Tensor,
        vlm_pos_3d: torch.Tensor,
        vlm_vit_idx: torch.Tensor,
        flat_vit: torch.Tensor,
    ) -> torch.Tensor:
        """Run pre-final-norm Qwen3-VL text layers with deepstack visual injection (B=1)."""
        seq_len = int(vlm_ids.shape[0])
        device = vlm_ids.device
        pos_arange = torch.arange(seq_len, dtype=torch.int64, device=device)
        live_len = vlm_len.to(device=device, dtype=torch.int64).reshape(1).clamp(1, seq_len)
        live_mask = pos_arange < live_len

        safe_ids = torch.where(live_mask, vlm_ids.clamp_min(0), 0)
        hidden_states = self.embed_tokens(safe_ids).unsqueeze(0)  # [1, S, H]

        vis_valid = live_mask & (vlm_vit_idx >= 0) & (vlm_vit_idx < flat_vit.shape[0])
        safe_vis_idx = vlm_vit_idx.clamp(0, max(0, flat_vit.shape[0] - 1))
        packed_vis = flat_vit.index_select(0, safe_vis_idx).view(
            seq_len, 1 + self.num_deepstack, self.hidden_size
        )
        hidden_states = torch.where(
            vis_valid.view(1, seq_len, 1),
            packed_vis[:, 0, :].unsqueeze(0).to(hidden_states.dtype),
            hidden_states,
        )

        mrope_pos = vlm_pos_3d.unsqueeze(1).contiguous()  # [3, 1, S]
        cos, sin = self.rotary_emb(hidden_states, mrope_pos)

        use_cuda_varlen = hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
        cu_seqlens: torch.Tensor | None = None
        cpu_causal_mask: torch.Tensor | None = None
        if use_cuda_varlen:
            cu_seqlens = torch.cat(
                (torch.zeros((1,), dtype=torch.int32, device=device), live_len.to(torch.int32)),
                dim=0,
            ).contiguous()
        else:
            eye = torch.eye(seq_len, dtype=torch.bool, device=device)
            tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
            cpu_causal_mask = ((live_mask[:, None] & live_mask[None, :] & tril) | eye).view(
                1, 1, seq_len, seq_len
            )

        enable_gqa = self.num_text_heads != self.num_text_kv_heads
        for layer_idx, layer in enumerate(self.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            attn = layer.self_attn
            q = attn.q_norm(
                attn.q_proj(normed).view(1, seq_len, self.num_text_heads, self.text_head_dim)
            ).transpose(1, 2)
            k = attn.k_norm(
                attn.k_proj(normed).view(1, seq_len, self.num_text_kv_heads, self.text_head_dim)
            ).transpose(1, 2)
            v = attn.v_proj(normed).view(1, seq_len, self.num_text_kv_heads, self.text_head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

            if use_cuda_varlen:
                from torch.nn.attention.varlen import varlen_attn_out

                q3 = q.squeeze(0).transpose(0, 1).contiguous()
                k3 = k.squeeze(0).transpose(0, 1).contiguous()
                v3 = v.squeeze(0).transpose(0, 1).contiguous()
                attn_out = torch.zeros_like(q3)
                varlen_attn_out(
                    attn_out,
                    q3,
                    k3,
                    v3,
                    cu_seqlens,
                    cu_seqlens,
                    seq_len,
                    seq_len,
                    window_size=(-1, 0),
                    enable_gqa=enable_gqa,
                )
                attn_flat = attn_out.reshape(1, seq_len, self.num_text_heads * self.text_head_dim)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=cpu_causal_mask,
                    is_causal=False,
                    enable_gqa=enable_gqa,
                )
                attn_out = torch.where(live_mask.view(1, 1, seq_len, 1), attn_out, 0)
                attn_flat = attn_out.transpose(1, 2).reshape(
                    1, seq_len, self.num_text_heads * self.text_head_dim
                ).contiguous()

            hidden_states = residual + attn.o_proj(attn_flat)
            hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

            if layer_idx < self.num_deepstack and layer_idx + 1 < len(self.layers):
                ds_slice = packed_vis[:, 1 + layer_idx, :].unsqueeze(0).to(hidden_states.dtype)
                hidden_states = hidden_states + torch.where(vis_valid.view(1, seq_len, 1), ds_slice, 0)

        return hidden_states

    def encode_edit_prefix(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis_idx: torch.Tensor,
        ref_count: torch.Tensor,
        vit_features: torch.Tensor,
        vit_grid: torch.Tensor,
        vae_latents: torch.Tensor,
        vae_grid: torch.Tensor,
        raw_features: torch.Tensor,
        *,
        max_vlm_tokens: int,
        dit_prefix_cap: int,
        causal_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compact multi-ref VLM inputs, expand 4x with VAE latents, and extract prefix KV.

        Returns `(prefix_kv [1, dit_prefix_cap, L, 2, H, D], effective_prefix_len [1, 1], target_frame_pos [1, 1])`.
        """
        device = raw_ids.device
        t_in = int(raw_ids.shape[0])
        in_pos = torch.arange(t_in, dtype=torch.int64, device=device)
        vlm_pos = torch.arange(max_vlm_tokens, dtype=torch.int64, device=device)
        dit_pos = torch.arange(dit_prefix_cap, dtype=torch.int64, device=device)
        zero_s = torch.zeros((), dtype=torch.int64, device=device)
        one_s = torch.ones((), dtype=torch.int64, device=device)
        big = torch.full_like(in_pos, t_in)

        raw_len_s = raw_len.to(torch.int64).reshape(())
        live_in = in_pos < raw_len_s
        num_imgs = ref_count.to(torch.int64).reshape(()).clamp(0, self.max_images)

        # 1. Locate raw `<|image_pad|>` spans `[raw_starts[m], raw_ends[m])`.
        raw_starts: list[torch.Tensor] = []
        raw_ends: list[torch.Tensor] = []
        has_span: list[torch.Tensor] = []
        vit_gws: list[torch.Tensor] = []
        n_vits: list[torch.Tensor] = []
        max_vit_hws: list[torch.Tensor] = []
        vae_hs: list[torch.Tensor] = []
        vae_ws: list[torch.Tensor] = []
        n_vaes: list[torch.Tensor] = []

        feat_off = zero_s
        prev_raw_end = zero_s
        for m in range(self.max_images):
            m_active = m < num_imgs
            f_m = torch.where(m_active, raw_features[m].to(torch.int64).clamp_min(0), zero_s)
            feat_end = feat_off + f_m
            is_vis_m = live_in & m_active & (raw_vis_idx >= feat_off) & (raw_vis_idx < feat_end)
            span_present = is_vis_m.any()

            s_raw = torch.where(is_vis_m, in_pos, big).amin()
            e_raw = torch.where(is_vis_m, in_pos + 1, torch.zeros_like(in_pos)).amax()
            s_m = torch.where(span_present, s_raw, raw_len_s).clamp(prev_raw_end, raw_len_s)
            e_m = torch.where(span_present, e_raw, raw_len_s).clamp(s_m, raw_len_s)
            prev_raw_end = e_m

            gh_m = torch.where(span_present, vit_grid[m, 0].to(torch.int64).clamp_min(1), one_s)
            gw_m = torch.where(span_present, vit_grid[m, 1].to(torch.int64).clamp_min(1), one_s)
            n_vit_m = torch.where(span_present, (gh_m * gw_m).clamp(0, self.max_vit_tokens), zero_s)

            vh_m = torch.where(span_present, vae_grid[m, 0].to(torch.int64).clamp_min(1), one_s)
            vw_m = torch.where(span_present, vae_grid[m, 1].to(torch.int64).clamp_min(1), one_s)
            n_vae_m = torch.where(span_present, (vh_m * vw_m).clamp(0, vae_latents.shape[1]), zero_s)

            raw_starts.append(s_m)
            raw_ends.append(e_m)
            has_span.append(span_present)
            vit_gws.append(gw_m)
            n_vits.append(n_vit_m)
            max_vit_hws.append(torch.where(span_present, torch.maximum(gh_m, gw_m), zero_s))
            vae_hs.append(vh_m)
            vae_ws.append(vw_m)
            n_vaes.append(n_vae_m)
            feat_off = feat_end

        # 2. Compact token IDs, ViT feature indices, and Qwen3-VL 3-D mRoPE positions.
        vlm_ids = torch.zeros_like(vlm_pos)
        vlm_vit_idx = torch.full_like(vlm_pos, -1)
        vlm_pos_t = torch.zeros_like(vlm_pos)
        vlm_pos_h = torch.zeros_like(vlm_pos)
        vlm_pos_w = torch.zeros_like(vlm_pos)
        txt_comp_starts: list[torch.Tensor] = []
        txt_lens: list[torch.Tensor] = []

        comp_cursor = zero_s
        mrope_cursor = zero_s
        for m in range(self.max_images + 1):
            t_start = zero_s if m == 0 else raw_ends[m - 1]
            t_end = raw_len_s if m == self.max_images else raw_starts[m]
            t_len = (t_end - t_start).clamp_min(0)
            txt_comp_starts.append(comp_cursor)
            txt_lens.append(t_len)

            in_txt = (vlm_pos >= comp_cursor) & (vlm_pos < comp_cursor + t_len)
            t_local = vlm_pos - comp_cursor
            t_src = (t_start + t_local).clamp(0, t_in - 1)
            t_toks = raw_ids.index_select(0, t_src)
            t_rope = mrope_cursor + t_local
            vlm_ids = torch.where(in_txt, t_toks, vlm_ids)
            vlm_pos_t = torch.where(in_txt, t_rope, vlm_pos_t)
            vlm_pos_h = torch.where(in_txt, t_rope, vlm_pos_h)
            vlm_pos_w = torch.where(in_txt, t_rope, vlm_pos_w)
            comp_cursor = comp_cursor + t_len
            mrope_cursor = mrope_cursor + t_len

            if m < self.max_images:
                in_vit = (vlm_pos >= comp_cursor) & (vlm_pos < comp_cursor + n_vits[m])
                vit_local = (vlm_pos - comp_cursor).clamp(0, self.max_vit_tokens - 1)
                vit_flat = m * self.max_vit_tokens + vit_local
                vit_y = vit_local // vit_gws[m]
                vit_x = vit_local % vit_gws[m]
                vlm_ids = torch.where(in_vit, self.image_token_id, vlm_ids)
                vlm_vit_idx = torch.where(in_vit, vit_flat, vlm_vit_idx)
                vlm_pos_t = torch.where(in_vit, mrope_cursor, vlm_pos_t)
                vlm_pos_h = torch.where(in_vit, mrope_cursor + vit_y, vlm_pos_h)
                vlm_pos_w = torch.where(in_vit, mrope_cursor + vit_x, vlm_pos_w)
                comp_cursor = comp_cursor + n_vits[m]
                mrope_cursor = mrope_cursor + max_vit_hws[m]

        vlm_len = comp_cursor.clamp(1, max_vlm_tokens)
        vlm_valid = vlm_pos < vlm_len
        vlm_ids = torch.where(vlm_valid, vlm_ids, 0)
        vlm_vit_idx = torch.where(vlm_valid, vlm_vit_idx, -1)
        vlm_pos_3d = torch.stack(
            (
                torch.where(vlm_valid, vlm_pos_t, 0),
                torch.where(vlm_valid, vlm_pos_h, 0),
                torch.where(vlm_valid, vlm_pos_w, 0),
            ),
            dim=0,
        )

        # 3. Run Qwen3-VL backbone + deepstack injection (pre-final-norm).
        flat_vit = vit_features.reshape(
            self.max_images * self.max_vit_tokens,
            (1 + self.num_deepstack) * self.hidden_size,
        )
        vlm_hidden = self._run_qwen3vl_multimodal(
            vlm_ids, vlm_len, vlm_pos_3d, vlm_vit_idx, flat_vit
        ).squeeze(0)  # [max_vlm_tokens, hidden_size]

        # 4. Project text through `txt_in` and reference VAE latents through `img_in`, then
        # assemble the expanded DiT prefix and exact QwenImage21Rope coordinates.
        model_dtype = self.transformer.txt_in.in_layer.weight.dtype
        txt_projected = self.transformer.txt_in(vlm_hidden.to(model_dtype))
        img_projected = self.transformer.img_in(
            vae_latents.reshape(-1, vae_latents.shape[-1]).to(model_dtype)
        ).view(self.max_images, vae_latents.shape[1], -1)
        dit_dim = txt_projected.shape[-1]

        hidden_states = torch.zeros((dit_prefix_cap, dit_dim), dtype=model_dtype, device=device)
        image_ids = torch.full((dit_prefix_cap,), -1, dtype=torch.int64, device=device)
        frame_idx = torch.zeros((dit_prefix_cap,), dtype=torch.int64, device=device)
        height_idx = torch.zeros((dit_prefix_cap,), dtype=torch.int64, device=device)
        width_idx = torch.zeros((dit_prefix_cap,), dtype=torch.int64, device=device)

        dit_cursor = zero_s
        rope_pos = zero_s
        drop_s = self.drop_idx_t
        for m in range(self.max_images + 1):
            raw_t_start = txt_comp_starts[m]
            raw_t_end = raw_t_start + txt_lens[m]
            eff_t_start = torch.maximum(raw_t_start, drop_s)
            eff_t_len = (raw_t_end - eff_t_start).clamp_min(0)

            in_dit_txt = (dit_pos >= dit_cursor) & (dit_pos < dit_cursor + eff_t_len)
            local_t = dit_pos - dit_cursor
            src_t = (eff_t_start + local_t).clamp(0, max_vlm_tokens - 1)
            gathered_txt = txt_projected.index_select(0, src_t)
            pos_t = rope_pos + local_t

            hidden_states = torch.where(in_dit_txt[:, None], gathered_txt, hidden_states)
            frame_idx = torch.where(in_dit_txt, pos_t, frame_idx)
            height_idx = torch.where(in_dit_txt, pos_t, height_idx)
            width_idx = torch.where(in_dit_txt, pos_t, width_idx)
            dit_cursor = dit_cursor + eff_t_len
            rope_pos = rope_pos + eff_t_len

            if m < self.max_images:
                n_img = n_vaes[m]
                vh = vae_hs[m]
                vw = vae_ws[m]
                in_dit_img = (dit_pos >= dit_cursor) & (dit_pos < dit_cursor + n_img)
                local_i = (dit_pos - dit_cursor).clamp(0, vae_latents.shape[1] - 1)
                gathered_img = img_projected[m].index_select(0, local_i)

                h_local = local_i // vw
                w_local = local_i % vw
                h_coord = h_local - (vh - vh // 2)
                w_coord = w_local - (vw - vw // 2)

                hidden_states = torch.where(in_dit_img[:, None], gathered_img, hidden_states)
                image_ids = torch.where(in_dit_img, torch.full_like(image_ids, m), image_ids)
                frame_idx = torch.where(in_dit_img, rope_pos, frame_idx)
                height_idx = torch.where(in_dit_img, h_coord, height_idx)
                width_idx = torch.where(in_dit_img, w_coord, width_idx)

                dit_cursor = dit_cursor + n_img
                rope_pos = rope_pos + torch.where(has_span[m], torch.maximum(vh, vw), zero_s)

        effective_prefix_len = dit_cursor.clamp(1, dit_prefix_cap)
        kv_valid = dit_pos < effective_prefix_len
        target_frame_pos = rope_pos.clamp(0, self.rope_freqs_0.shape[0] - 1)

        rotary = torch.cat(
            (
                _index_rope_freqs(self.rope_freqs_0, frame_idx),
                _index_rope_freqs(self.rope_freqs_1, height_idx),
                _index_rope_freqs(self.rope_freqs_2, width_idx),
            ),
            dim=-1,
        ).contiguous()

        # 5. Run all transformer blocks at t = 0 with block-causal attention.
        hidden_states = hidden_states.unsqueeze(0)
        t_zero = self.zero_timestep.to(dtype=hidden_states.dtype)
        temb_zero = self.transformer.time_text_embed(t_zero, hidden_states)
        mod_zero = self.transformer.modulation(temb_zero)
        mod1, mod2 = mod_zero.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate1_tanh = gate1.unsqueeze(1).tanh()
        gate2_tanh = gate2.unsqueeze(1).tanh()

        use_cuda_causal = (
            causal_only
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        cu_causal: torch.Tensor | None = None
        if use_cuda_causal:
            cu_causal = torch.cat(
                (torch.zeros((1,), dtype=torch.int32, device=device), effective_prefix_len.reshape(1).to(torch.int32)),
                dim=0,
            ).contiguous()

        kv_layers: list[torch.Tensor] = []
        for layer_idx, block in enumerate(self.transformer.transformer_blocks):
            img_modulated = block.img_norm1(hidden_states) * (1 + scale1)
            attn = block.attn
            head_dim = attn.inner_dim // attn.heads
            key = attn.to_k(img_modulated).unflatten(-1, (-1, head_dim))
            value = attn.to_v(img_modulated).unflatten(-1, (-1, head_dim))
            key = attn.norm_k(key).to(value.dtype)
            key = _apply_rotary_emb(key, rotary)
            kv_layers.append(torch.stack((key, value), dim=2))

            if layer_idx + 1 < self.num_layers:
                query = attn.to_q(img_modulated).unflatten(-1, (-1, head_dim))
                query = attn.norm_q(query).to(value.dtype)
                query = _apply_rotary_emb(query, rotary)

                if use_cuda_causal:
                    from torch.nn.attention.varlen import varlen_attn_out

                    q3 = query.squeeze(0).contiguous()
                    k3 = key.squeeze(0).contiguous()
                    v3 = value.squeeze(0).contiguous()
                    out3 = torch.zeros_like(q3)
                    varlen_attn_out(
                        out3,
                        q3,
                        k3,
                        v3,
                        cu_causal,
                        cu_causal,
                        dit_prefix_cap,
                        dit_prefix_cap,
                        window_size=(-1, 0),
                    )
                    attn_out = out3.unsqueeze(0)
                elif causal_only:
                    tril = torch.tril(
                        torch.ones((dit_prefix_cap, dit_prefix_cap), dtype=torch.bool, device=device)
                    )
                    eye = torch.eye(dit_prefix_cap, dtype=torch.bool, device=device)
                    mask = ((tril & kv_valid[None, :]) | eye).view(1, 1, dit_prefix_cap, dit_prefix_cap)
                    attn_out = F.scaled_dot_product_attention(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=False,
                    ).transpose(1, 2)
                else:
                    # Query-chunked block-causal SDPA bounds mask memory at L=12800.
                    q_t = query.transpose(1, 2)
                    k_t = key.transpose(1, 2)
                    v_t = value.transpose(1, 2)
                    chunks: list[torch.Tensor] = []
                    for q_start in range(0, dit_prefix_cap, _BLOCK_CAUSAL_QUERY_CHUNK):
                        q_end = min(q_start + _BLOCK_CAUSAL_QUERY_CHUNK, dit_prefix_cap)
                        q_idx = dit_pos[q_start:q_end]
                        q_img = image_ids[q_start:q_end]
                        same_img = (q_img[:, None] == image_ids[None, :]) & (q_img[:, None] >= 0)
                        allowed = ((q_idx[:, None] >= dit_pos[None, :]) | same_img) & kv_valid[None, :]
                        diag = q_idx[:, None] == dit_pos[None, :]
                        chunk_mask = (allowed | diag).view(1, 1, q_end - q_start, dit_prefix_cap)
                        chunk_out = F.scaled_dot_product_attention(
                            q_t[:, :, q_start:q_end],
                            k_t,
                            v_t,
                            attn_mask=chunk_mask,
                            dropout_p=0.0,
                            is_causal=False,
                        )
                        chunks.append(chunk_out)
                    attn_out = torch.cat(chunks, dim=2).transpose(1, 2)

                attn_out = attn_out.flatten(2, 3).type_as(query)
                attn_out = attn.to_out[1](attn.to_out[0](attn_out))
                hidden_states = hidden_states + gate1_tanh * attn_out

                img_modulated2 = block.img_norm2(hidden_states) * (1 + scale2)
                hidden_states = hidden_states + gate2_tanh * block.img_mlp(img_modulated2)
                if hidden_states.dtype == torch.float16:
                    hidden_states = hidden_states.clip(-65504, 65504)

        prefix_kv = torch.stack(kv_layers, dim=2).contiguous()
        return (
            prefix_kv,
            effective_prefix_len.to(torch.int32).reshape(1, 1),
            target_frame_pos.to(torch.int32).reshape(1, 1),
        )


class QwenImage21Denoiser(nn.Module):
    """Single-step CUDA-graph-safe Qwen-Image-2.1 denoiser over cached prefix KV states.

    Recomputes only target-image tokens at each denoising step, indexing device
    3-axis RoPE tables by `effective_text_len = (text_length - drop_idx).clamp(min=1)`
    and resolution `(image_width, image_height)`. Attends target queries over
    `[prefix_k, target_k]` and `[prefix_v, target_v]` with a device boolean key
    mask excluding right-padded prefix entries, then applies the FP32
    noise-ward FlowMatch Euler update:
        `x_next = x_t.float() + (sigma_next - sigma) * noise_pred.float()`.
    """

    def __init__(
        self,
        transformer: QwenImage21Transformer2DModel,
        *,
        width: int,
        height: int,
        max_text_tokens: int,
        max_prefix_tokens: int | None = None,
        drop_idx: int = DEFAULT_DROP_IDX,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        sample_sigmas: Sequence[float] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        if not transformer.config.causal_condition:
            raise ValueError(
                "QwenImage21Denoiser requires transformer.config.causal_condition=True"
            )
        if type(drop_idx) is not int or drop_idx < 0:
            raise ValueError(f"drop_idx must be a non-negative integer, got {drop_idx}")
        if type(max_text_tokens) is not int or max_text_tokens <= drop_idx:
            raise ValueError(
                f"max_text_tokens ({max_text_tokens}) must exceed drop_idx ({drop_idx})"
            )

        patch_size = int(transformer.config.patch_size)
        if patch_size != 1:
            raise ValueError(f"QwenImage21Denoiser requires patch_size=1, got {patch_size}")
        multiple = vae_spatial_compression * 2

        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        for res_w, res_h in canvas_list:
            if res_w % multiple or res_h % multiple:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {multiple}")

        resolved_prefix_tokens = max_text_tokens if max_prefix_tokens is None else int(max_prefix_tokens)
        if resolved_prefix_tokens < max_text_tokens:
            raise ValueError(
                f"max_prefix_tokens ({resolved_prefix_tokens}) must be >= max_text_tokens ({max_text_tokens})"
            )

        self.transformer = transformer
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.resolutions = canvas_list
        self.max_text_tokens = max_text_tokens
        self.max_prefix_tokens = resolved_prefix_tokens
        self.drop_idx = drop_idx
        self.max_effective_prefix_tokens = max_text_tokens - drop_idx
        self.vae_spatial_compression = vae_spatial_compression
        self.latent_channels = int(transformer.config.in_channels)
        self.num_layers = len(transformer.transformer_blocks)
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)
        self.latent_height = self.height // vae_spatial_compression
        self.latent_width = self.width // vae_spatial_compression
        self.num_image_tokens = self.latent_height * self.latent_width

        self.schedule = build_qwen_image_21_schedule(
            image_seq_len=self.num_image_tokens,
            num_steps=num_steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
        )

        # Dynamic exponential-shift parameters for runtime step counts differing from `len(sample_sigmas)`.
        sched_cfg = dict(scheduler_config or {})
        mu = calculate_shift(
            self.num_image_tokens,
            base_seq_len=sched_cfg.get("base_image_seq_len", 256),
            max_seq_len=sched_cfg.get("max_image_seq_len", 8192),
            base_shift=sched_cfg.get("base_shift", 0.5),
            max_shift=sched_cfg.get("max_shift", 0.9),
        )
        self.exp_mu = float(math.exp(mu))
        self.shift_terminal = float(sched_cfg.get("shift_terminal") or 0.02)
        self.default_steps = int(num_steps)

        # Precompute device frame and centered spatial complex RoPE tables matching QwenImage21Rope.
        # Positive positions occupy `[0, 8192)` before the 1,024 trailing negative coordinates.
        pos_limit = (
            len(transformer.pos_embed.freqs[0]) - 1024
            if len(transformer.pos_embed.freqs[0]) > 1024
            else len(transformer.pos_embed.freqs[0])
        )
        max_frame_pos = min(pos_limit, max(resolved_prefix_tokens + 1, 8192))
        frame_freqs = transformer.pos_embed.freqs[0][:max_frame_pos].clone().contiguous()

        spatial_freqs_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = res_h // vae_spatial_compression
            grid_w = res_w // vae_spatial_compression
            if grid_h * grid_w != self.num_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} tokens, expected {self.num_image_tokens}"
                )
            h_idx = torch.tensor(
                [h for h in range(-(grid_h - grid_h // 2), grid_h // 2) for _ in range(grid_w)],
                dtype=torch.long,
            )
            w_idx = torch.tensor(
                [w for _ in range(grid_h) for w in range(-(grid_w - grid_w // 2), grid_w // 2)],
                dtype=torch.long,
            )
            spatial = torch.cat(
                (transformer.pos_embed.freqs[1][h_idx], transformer.pos_embed.freqs[2][w_idx]),
                dim=-1,
            ).clone().contiguous()
            spatial_freqs_list.append(spatial)

        self.register_buffer("frame_freqs", frame_freqs, persistent=False)
        self.register_buffer("spatial_freqs", spatial_freqs_list[0], persistent=False)
        self.register_buffer(
            "spatial_freqs_table",
            torch.stack(spatial_freqs_list, dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "resolution_widths",
            torch.tensor([w for w, _ in canvas_list], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "resolution_heights",
            torch.tensor([h for _, h in canvas_list], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "prefix_indices", torch.arange(resolved_prefix_tokens, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "target_valid", torch.ones((1, self.num_image_tokens), dtype=torch.bool), persistent=False
        )
        self.register_buffer(
            "full_prefix_len",
            torch.tensor([self.max_effective_prefix_tokens], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "cu_q_target",
            torch.tensor([0, self.num_image_tokens], dtype=torch.int32),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        max_text_tokens: int,
        drop_idx: int | None = None,
        num_steps: int | None = None,
        subfolder: str = "transformer",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> QwenImage21Denoiser:
        """Load `QwenImage21Transformer2DModel` and checkpoint schedule metadata."""
        snapshot_path = Path(snapshot)
        sample_sigmas = None
        model_index_path = snapshot_path / "model_index.json"
        if model_index_path.is_file():
            model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
            if model_index.get("sample_sigmas") is not None:
                sample_sigmas = tuple(float(s) for s in model_index["sample_sigmas"])

        scheduler_config = None
        sched_path = snapshot_path / "scheduler" / "scheduler_config.json"
        if sched_path.is_file():
            scheduler_config = json.loads(sched_path.read_text(encoding="utf-8"))

        resolved_steps = num_steps
        if resolved_steps is None:
            resolved_steps = len(sample_sigmas) if sample_sigmas is not None else DEFAULT_STEPS

        resolved_drop = drop_idx
        if resolved_drop is None:
            tok_dir = snapshot_path / "processor"
            if not tok_dir.is_dir():
                tok_dir = snapshot_path / "tokenizer"
            resolved_drop = compute_drop_idx(tok_dir if tok_dir.is_dir() else snapshot_path)

        transformer = QwenImage21Transformer2DModel.from_pretrained(
            snapshot_path, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(
            transformer,
            width=width,
            height=height,
            max_text_tokens=max_text_tokens,
            drop_idx=resolved_drop,
            num_steps=resolved_steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
        )
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def _select_spatial_freqs(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return self.spatial_freqs
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        selected = self.spatial_freqs
        for idx in range(1, len(self.resolutions)):
            selected = torch.where(matches[idx], self.spatial_freqs_table[idx], selected)
        return selected

    def _dynamic_step_params(
        self,
        step_index: torch.Tensor,
        total_steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(timestep, sigma_curr, sigma_next)` on device using exponential shift."""
        n = total_steps.to(device=self.frame_freqs.device, dtype=torch.float32).reshape(1).clamp(min=1.0)
        k = step_index.to(device=self.frame_freqs.device, dtype=torch.float32).reshape(1).clamp(min=0.0)
        s_start = torch.ones_like(n)
        s_end = 1.0 / n
        base_curr = torch.where(n > 1.0, s_start + (s_end - s_start) * (k / (n - 1.0)), s_start)
        base_next = torch.where(n > 1.0, s_start + (s_end - s_start) * ((k + 1.0) / (n - 1.0)), s_end)

        def shift(t: torch.Tensor) -> torch.Tensor:
            return self.exp_mu / (self.exp_mu + (1.0 / t.clamp(min=1e-6) - 1.0))

        raw_first = shift(torch.ones_like(n))
        raw_last = shift(s_end)
        ratio = (1.0 - self.shift_terminal) / (1.0 - raw_last).clamp(min=1e-6)
        # Apply terminal stretch matching FlowMatchEulerDiscreteScheduler.stretch_shift_to_terminal.
        sig_curr = 1.0 - (raw_first - shift(base_curr)) * ratio
        sig_next_shifted = 1.0 - (raw_first - shift(base_next)) * ratio
        sig_next = torch.where(k + 1.0 >= n, torch.zeros_like(n), sig_next_shifted)
        return sig_curr * 1000.0, sig_curr, sig_next

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        target_frame_pos: torch.Tensor | None = None,
        total_steps: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        effective_prefix_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise-ward velocity for target-image latents using cached prefix KV."""
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (
            self.num_image_tokens,
            self.latent_channels,
        ):
            raise ValueError(
                f"expected packed latents (B, {self.num_image_tokens}, {self.latent_channels}), "
                f"got {tuple(latents.shape)}"
            )
        expected_kv_tail = (
            self.max_prefix_tokens,
            self.num_layers,
            2,
            self.num_heads,
            self.head_dim,
        )
        if prefix_kv.ndim != 6 or tuple(prefix_kv.shape[1:]) != expected_kv_tail:
            raise ValueError(
                f"expected prefix_kv (B, {', '.join(map(str, expected_kv_tail))}), "
                f"got {tuple(prefix_kv.shape)}"
            )

        batch_size = latents.shape[0]
        model_dtype = self.transformer.img_in.weight.dtype
        hidden_states = self.transformer.img_in(latents.to(model_dtype))

        # Match QwenImage21Pipeline's timestep scaling (`t.to(dtype) / 1000`).
        t_sched = self.schedule.timestep_at(step_index)
        if total_steps is not None:
            idx_t = (
                torch.full((1,), step_index, dtype=torch.long, device=hidden_states.device)
                if isinstance(step_index, int)
                else step_index.to(device=hidden_states.device, dtype=torch.long).reshape(1)
            )
            t_dyn, _, _ = self._dynamic_step_params(idx_t, total_steps)
            use_default = (total_steps.to(device=hidden_states.device, dtype=torch.int64).reshape(1) == self.default_steps)
            t_sched = torch.where(use_default, t_sched.reshape(1), t_dyn)
        if t_sched.numel() == 1:
            t_sched = t_sched.expand(batch_size)
        timestep = t_sched.to(model_dtype) / 1000

        temb = self.transformer.time_text_embed(timestep, hidden_states)
        modulation = self.transformer.modulation(temb)
        mod1, mod2 = modulation.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate1_tanh = gate1.unsqueeze(1).tanh()
        gate2_tanh = gate2.unsqueeze(1).tanh()

        spatial_freq = self._select_spatial_freqs(image_width, image_height)
        max_frame_idx = self.frame_freqs.shape[0] - 1

        if effective_prefix_len is not None:
            eff_len = effective_prefix_len.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
            if eff_len.numel() == 1:
                eff_len = eff_len.expand(batch_size)
            eff_len = eff_len.clamp(min=1, max=self.max_prefix_tokens)
        elif text_length is not None:
            raw_len = text_length.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
            if raw_len.numel() == 1:
                raw_len = raw_len.expand(batch_size)
            eff_len = (raw_len - self.drop_idx).clamp(min=1, max=self.max_prefix_tokens)
        else:
            eff_len = self.full_prefix_len.to(device=hidden_states.device).expand(batch_size)

        if target_frame_pos is not None:
            frame_pos = target_frame_pos.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
            if frame_pos.numel() == 1:
                frame_pos = frame_pos.expand(batch_size)
            frame_pos = frame_pos.clamp(min=0, max=max_frame_idx)
        else:
            frame_pos = eff_len.clamp(min=0, max=max_frame_idx)

        if batch_size == 1:
            frame_freq = self.frame_freqs.index_select(0, frame_pos).expand(self.num_image_tokens, -1)
            target_rotary = torch.cat((frame_freq, spatial_freq), dim=-1)
        else:
            frame_freq = (
                self.frame_freqs.index_select(0, frame_pos)
                .unsqueeze(1)
                .expand(batch_size, self.num_image_tokens, -1)
            )
            target_rotary = torch.cat(
                (frame_freq, spatial_freq.unsqueeze(0).expand(batch_size, -1, -1)),
                dim=-1,
            )

        # Place target tokens FIRST so active keys `[target, prefix[:eff_len]]` are contiguous for varlen_attn_out.
        use_cuda_varlen = (
            batch_size == 1
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        cu_q: torch.Tensor | None = None
        cu_k: torch.Tensor | None = None
        attn_mask: torch.Tensor | None = None
        max_k_len = self.num_image_tokens + self.max_prefix_tokens
        if use_cuda_varlen:
            cu_q = self.cu_q_target
            cu_k = torch.cat(
                (
                    torch.zeros((1,), dtype=torch.int32, device=hidden_states.device),
                    (self.num_image_tokens + eff_len[:1]).to(torch.int32),
                ),
                dim=0,
            ).contiguous()
        else:
            prefix_valid = self.prefix_indices.unsqueeze(0) < eff_len.unsqueeze(1)
            key_valid = torch.cat((self.target_valid.expand(batch_size, -1), prefix_valid), dim=1)
            attn_mask = key_valid[:, None, None, :]

        for layer_idx, block in enumerate(self.transformer.transformer_blocks):
            img_modulated = block.img_norm1(hidden_states) * (1 + scale1)
            attn = block.attn
            head_dim = attn.inner_dim // attn.heads
            query = attn.to_q(img_modulated).unflatten(-1, (-1, head_dim))
            key = attn.to_k(img_modulated).unflatten(-1, (-1, head_dim))
            value = attn.to_v(img_modulated).unflatten(-1, (-1, head_dim))

            query = attn.norm_q(query).to(value.dtype)
            key = attn.norm_k(key).to(value.dtype)
            query = _apply_rotary_emb(query, target_rotary)
            key = _apply_rotary_emb(key, target_rotary)

            cached_k = prefix_kv[:, :, layer_idx, 0].to(value.dtype)
            cached_v = prefix_kv[:, :, layer_idx, 1].to(value.dtype)
            full_k = torch.cat((key, cached_k), dim=1)
            full_v = torch.cat((value, cached_v), dim=1)

            if use_cuda_varlen:
                from torch.nn.attention.varlen import varlen_attn_out

                q3 = query.squeeze(0).contiguous()
                k3 = full_k.squeeze(0).contiguous()
                v3 = full_v.squeeze(0).contiguous()
                out3 = torch.zeros_like(q3)
                varlen_attn_out(
                    out3,
                    q3,
                    k3,
                    v3,
                    cu_q,
                    cu_k,
                    self.num_image_tokens,
                    max_k_len,
                )
                attn_out = out3.unsqueeze(0)
            else:
                attn_out = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    full_k.transpose(1, 2),
                    full_v.transpose(1, 2),
                    attn_mask=attn_mask,
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)
            attn_out = attn_out.flatten(2, 3).type_as(query)
            attn_out = attn.to_out[1](attn.to_out[0](attn_out))
            hidden_states = hidden_states + gate1_tanh * attn_out

            img_modulated2 = block.img_norm2(hidden_states) * (1 + scale2)
            hidden_states = hidden_states + gate2_tanh * block.img_mlp(img_modulated2)
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)

        hidden_states = self.transformer.norm_out(hidden_states, temb, target_token_mask=None)
        return self.transformer.proj_out(hidden_states)

    def forward(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        target_frame_pos: torch.Tensor | None = None,
        total_steps: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        effective_prefix_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise-ward velocity for `step_index` and return FP32 Euler-updated latents."""
        noise_pred = self.predict_velocity(
            latents,
            prefix_kv,
            step_index,
            text_length=text_length,
            target_frame_pos=target_frame_pos,
            total_steps=total_steps,
            image_width=image_width,
            image_height=image_height,
            effective_prefix_len=effective_prefix_len,
        )
        if total_steps is None:
            return self.schedule.step(latents, noise_pred, step_index, out_dtype=torch.float32)
        idx_t = (
            torch.full((1,), step_index, dtype=torch.long, device=latents.device)
            if isinstance(step_index, int)
            else step_index.to(device=latents.device, dtype=torch.long).reshape(1)
        )
        _, sig_curr, sig_next = self._dynamic_step_params(idx_t, total_steps)
        dyn_next = latents.float() + (sig_next - sig_curr).view(1, 1, 1) * noise_pred.float()
        sched_next = self.schedule.step(latents, noise_pred, step_index, out_dtype=torch.float32)
        use_default = (total_steps.to(device=latents.device, dtype=torch.int64).reshape(1) == self.default_steps)
        return torch.where(use_default.view(1, 1, 1), sched_next, dyn_next)


class QwenImage21Decoder(nn.Module):
    """Stateless single-frame `AutoencoderKLQwenImage21` decoder outputting `uint8` HWC RGB.

    Drops the VAE encoder and `quant_conv` weights unused in text-to-image
    serving, unpacks `(B, H_lat * W_lat, C)` latents to `(B, C, 1, H_lat, W_lat)`,
    applies `latents * latents_std + latents_mean` denormalization, executes
    `decoder(..., feat_cache=None, first_chunk=True)` without mutable cache
    state, slices the three RGB channels from the 4-channel RGBA (or 3-channel)
    decoded frame, and rounds `[-1, 1]` pixels to contiguous `uint8` HWC.
    """

    def __init__(
        self,
        vae: AutoencoderKLQwenImage21,
        *,
        width: int,
        height: int,
        squeeze_batch: bool = True,
        rgba: bool | None = None,
    ) -> None:
        super().__init__()
        self.spatial_compression_ratio = int(vae.spatial_compression_ratio)
        multiple = self.spatial_compression_ratio * 2
        if width % multiple or height % multiple:
            raise ValueError(f"canvas {width}x{height} must be divisible by {multiple}")
        vae_out_channels = int(vae.config.out_channels)
        if vae_out_channels < 3:
            raise ValueError(
                f"QwenImage21Decoder requires at least 3 VAE output channels, got {vae.config.out_channels}"
            )
        self.output_channels = 4 if (rgba is True or (rgba is None and vae_out_channels >= 4)) else 3
        if self.output_channels == 4 and vae_out_channels < 4:
            raise ValueError(
                f"QwenImage21Decoder rgba=True requires 4 VAE output channels, got {vae.config.out_channels}"
            )
        self.width = width
        self.height = height
        self.latent_channels = int(vae.config.z_dim)
        self.latent_height = height // self.spatial_compression_ratio
        self.latent_width = width // self.spatial_compression_ratio
        self.patch_size = vae.config.patch_size
        self.squeeze_batch = squeeze_batch

        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        subfolder: str = "vae",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        squeeze_batch: bool = True,
    ) -> QwenImage21Decoder:
        """Load `AutoencoderKLQwenImage21` from `vae` and discard encoder submodules."""
        vae = AutoencoderKLQwenImage21.from_pretrained(
            snapshot, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(vae, width=width, height=height, squeeze_batch=squeeze_batch)
        del vae
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D, 4-D, or 5-D latents into contiguous `uint8` HWC RGB."""
        if latents.ndim == 3:
            expected_tokens = self.latent_height * self.latent_width
            if tuple(latents.shape[1:]) != (expected_tokens, self.latent_channels):
                raise ValueError(
                    f"expected packed latents (B, {expected_tokens}, {self.latent_channels}), "
                    f"got {tuple(latents.shape)}"
                )
            batch_size = latents.shape[0]
            latents = latents.transpose(1, 2).reshape(
                batch_size, self.latent_channels, 1, self.latent_height, self.latent_width
            )
        elif latents.ndim == 4:
            latents = latents.unsqueeze(2)
        elif latents.ndim != 5:
            raise ValueError(f"expected 3-D, 4-D, or 5-D latents, got {tuple(latents.shape)}")

        decode_dtype = self.post_quant_conv.weight.dtype
        z = (
            latents.to(decode_dtype) * self.latents_std.to(decode_dtype)
            + self.latents_mean.to(decode_dtype)
        )
        x = self.post_quant_conv(z)
        decoded = self.decoder(x, feat_cache=None, first_chunk=True)
        if self.patch_size is not None:
            decoded = _unpatchify(decoded, patch_size=self.patch_size)
        decoded = torch.clamp(decoded, min=-1.0, max=1.0)
        pixels = decoded[:, : self.output_channels, 0]
        if self.output_channels == 4:
            hwc = unit_range_rgba_to_uint8_hwc(pixels, round_nearest=True)
        else:
            hwc = unit_range_rgb_to_uint8_hwc(pixels, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class QwenImage21Stages:
    """Loaded Qwen-Image-2.1 ENCODE, DENOISE, and DECODE modules for one resolution."""

    encode: QwenImage21PrefixEncoder
    denoise: QwenImage21Denoiser
    decode: QwenImage21Decoder


def load_qwen_image_21_stages(
    snapshot: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    max_text_tokens: int = 256,
    num_steps: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> QwenImage21Stages:
    """Load all three Qwen-Image-2.1 stages sharing one transformer weight instance."""
    denoise = QwenImage21Denoiser.from_pretrained(
        snapshot,
        width=width,
        height=height,
        max_text_tokens=max_text_tokens,
        num_steps=num_steps,
        dtype=dtype,
        device=device,
    )
    encode = QwenImage21PrefixEncoder.from_pretrained(
        snapshot,
        denoise.transformer,
        drop_idx=denoise.drop_idx,
        max_prefix_tokens=max_text_tokens,
        dtype=dtype,
        device=device,
    )
    decode = QwenImage21Decoder.from_pretrained(
        snapshot,
        width=width,
        height=height,
        dtype=dtype,
        device=device,
    )
    return QwenImage21Stages(encode=encode, denoise=denoise, decode=decode)
