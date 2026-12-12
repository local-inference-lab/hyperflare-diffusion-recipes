# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and DECODE modules for Qwen-Image-Edit-2509.

Each stage wraps upstream `transformers` (`Qwen2_5_VLForConditionalGeneration`)
and `diffusers` (`QwenImageTransformer2DModel`, `AutoencoderKLQwenImage`,
`FlowMatchEulerDiscreteScheduler`) with static shapes and zero host
synchronization:

- `QwenEditVisionState`: recipe-private device state storing per-slot Qwen2.5-VL
  384x384-area ViT features, aspect-matched ~1024x1024 VAE reference latents,
  grid metadata, and Helios slot-lifecycle generation/count trackers.
- `QwenEditVisionEncoder` + `PreparedQwenEditVisionGeneration` (`VISION`):
  un-patches Helios's `ImageSettings::Qwen` `[-1, 1]` 16x16 patches on device,
  resamples to aspect-matched ~1024x1024 VAE and ~384x384 Qwen2.5-VL ViT grids
  via zero-sync `F.grid_sample`, executes `AutoencoderKLQwenImage.encode` and
  `Qwen2_5_VisionTransformerPretrainedModel`, and publishes results into
  `QwenEditVisionState` plus 17-field `completion_records`.
- `QwenEditTextEncoder` (`DIFFUSION_ENCODE`): compacts full-res `<|image_pad|>`
  spans to exact `384x384` ViT spans on device, builds Qwen2.5-VL 3-D mRoPE
  positions, derives the unconditional empty-prompt prefix on device, runs the
  28-layer Qwen2.5-VL language backbone + final norm, and drops `drop_idx = 64`
  system tokens.
- `QwenEditDenoiser` (`DIFFUSION_DENOISE`): computes dynamic exponential-shift
  FlowMatch Euler sigmas on device for any `total_steps`, builds dynamic 3-axis
  `QwenEmbedRope` frequencies for output + reference VAE latents + text, runs
  60-layer `QwenImageTransformer2DModel` using compact `varlen_attn_out`
  FlashAttention over active tokens (avoiding masked SDPA fallback), applies
  2-pass True CFG with norm rescaling, and takes one FP32 Euler step.
- `QwenEditDecoder` (`DIFFUSION_DECODE`): unpacks `(B, H_lat*W_lat, 64)` latents,
  denormalizes via `latents_std`/`latents_mean`, runs stateless single-frame
  `AutoencoderKLQwenImage.decode`, and converts `[-1, 1]` RGB to contiguous
  `uint8[B, H, W, 3]`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_qwenimage import (
    QwenImageTransformer2DModel,
    apply_rotary_emb_qwen,
)
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VisionTransformerPretrainedModel,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
)

from hyperflare_diffusion_recipes.components.flow_matching import unit_range_rgb_to_uint8_hwc
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import (
    ENCODER_SEQ_LEN,
    MAX_REF_LATENT_TOKENS,
    MAX_VIT_TOKENS,
    PACKED_LATENT_DIM,
    PATCH_SIZE,
    PATCH_STRIDE,
    PROMPT_DROP_IDX,
    QWEN_IMAGE_TOKEN_ID,
    STORED_PROMPT_TOKENS,
    TEXT_EMBED_DIM,
    VAE_REFERENCE_CANVASES,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    VISION_POSITION_EMBEDDINGS,
    VIT_CONDITION_CANVASES,
    VIT_PATCH_CAPACITY,
)

# Qwen2.5-VL CLIP image normalization constants from processor/preprocessor_config.json.
_CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)

# Max reconstructed patch grid side for 16x16 patches at max_pixels = 1024*1024.
# Even an extreme 3:1 aspect ratio at 1024*1024 has max side ~1792 px = 112 patches.
_UNPATCH_MAX_GRID_SIDE = 128
_UNPATCH_PATCH_SIZE = 16
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_PATCH_SIZE  # 2048 px.


def pack_qwen_latents(latents: torch.Tensor) -> torch.Tensor:
    """Pack `(B, 16, 1, H, W)` VAE latents into `(B, (H//2)*(W//2), 64)` tokens."""
    b, c, _, h, w = latents.shape
    packed = latents.squeeze(2).view(b, c, h // 2, 2, w // 2, 2)
    packed = packed.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
    return packed.contiguous()


def unpack_qwen_latents(latents: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    """Unpack `(B, (H_lat//2)*(W_lat//2), 64)` tokens into `(B, 16, 1, H_lat, W_lat)`."""
    b, _, c4 = latents.shape
    h_lat = 2 * (int(height) // PATCH_STRIDE)
    w_lat = 2 * (int(width) // PATCH_STRIDE)
    unpacked = latents.view(b, h_lat // 2, w_lat // 2, c4 // 4, 2, 2)
    unpacked = unpacked.permute(0, 3, 1, 4, 2, 5).reshape(b, c4 // 4, 1, h_lat, w_lat)
    return unpacked.contiguous()


def _precompute_vit_patch_table(
    canvases: tuple[tuple[int, int], ...],
    *,
    patch_capacity: int,
    patch_size: int = 14,
    merge_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute `(pos_ids, gather_y, gather_x, grid_hw)` for fixed 28-multiple ViT canvases.

    For each canvas `(W, H)`, orders the `(H//14) * (W//14)` patches in Qwen2.5-VL merge-block
    order `(by, bx, dy, dx)` matching `Qwen2VLImageProcessorFast`, padded to `patch_capacity`.
    """
    num_canvases = len(canvases)
    pos_ids = torch.zeros((num_canvases, patch_capacity, 2), dtype=torch.int64)
    gather_rows = torch.zeros((num_canvases, patch_capacity), dtype=torch.int64)
    gather_cols = torch.zeros((num_canvases, patch_capacity), dtype=torch.int64)
    grid_hw = torch.zeros((num_canvases, 2), dtype=torch.int32)

    for idx, (w, h) in enumerate(canvases):
        gh = h // patch_size
        gw = w // patch_size
        num_patches = gh * gw
        if num_patches > patch_capacity:
            raise ValueError(f"ViT canvas {w}x{h} needs {num_patches} patches > capacity {patch_capacity}")
        grid_hw[idx, 0] = gh // merge_size
        grid_hw[idx, 1] = gw // merge_size
        p = 0
        for by in range(gh // merge_size):
            for bx in range(gw // merge_size):
                for dy in range(merge_size):
                    for dx in range(merge_size):
                        row = by * merge_size + dy
                        col = bx * merge_size + dx
                        pos_ids[idx, p, 0] = row
                        pos_ids[idx, p, 1] = col
                        gather_rows[idx, p] = row
                        gather_cols[idx, p] = col
                        p += 1
    return pos_ids, gather_rows, gather_cols, grid_hw


@dataclass
class QwenEditVisionState:
    """Recipe-private device storage for per-slot multi-image Qwen2.5-VL ViT + VAE reference encodings."""

    feature_slots: int
    request_slots: int
    max_images: int
    # Standard Helios vision-state trackers (generation & cumulative raw feature count per request slot).
    generation: torch.Tensor        # int64[request_slots]
    count: torch.Tensor             # int32[request_slots]
    feature_slot: torch.Tensor      # int32[1] (bound to ValueSource::ImageFeatureSlot)
    # Per-feature-slot committed image count (`0..max_images`).
    image_count: torch.Tensor       # int32[feature_slots]
    # Compacted 384x384-area Qwen2.5-VL ViT features and merged grid [gh_merged, gw_merged] per image.
    vit_features: torch.Tensor      # bf16[feature_slots, max_images, MAX_VIT_TOKENS, TEXT_EMBED_DIM]
    vit_grid: torch.Tensor          # int32[feature_slots, max_images, 2]
    # Aspect-matched ~1024x1024 packed VAE reference latents and packed grid [h_pack, w_pack] per image.
    vae_latents: torch.Tensor       # bf16[feature_slots, max_images, MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM]
    vae_grid: torch.Tensor          # int32[feature_slots, max_images, 2]
    # Per-image raw Helios feature counts written during the current vision epoch.
    raw_features: torch.Tensor      # int32[feature_slots, max_images]

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        max_images: int = VISION_MAX_IMAGES,
        max_vit_tokens: int = MAX_VIT_TOKENS,
        text_embed_dim: int = TEXT_EMBED_DIM,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        packed_latent_dim: int = PACKED_LATENT_DIM,
    ) -> QwenEditVisionState:
        m = int(max_images)
        if m <= 0:
            raise ValueError(f"max_images must be positive, got {m}")
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            max_images=m,
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            image_count=torch.zeros((feature_slots,), dtype=torch.int32, device=device),
            vit_features=torch.zeros(
                (feature_slots, m, max_vit_tokens, text_embed_dim), dtype=dtype, device=device
            ),
            vit_grid=torch.zeros((feature_slots, m, 2), dtype=torch.int32, device=device),
            vae_latents=torch.zeros(
                (feature_slots, m, max_ref_tokens, packed_latent_dim), dtype=dtype, device=device
            ),
            vae_grid=torch.zeros((feature_slots, m, 2), dtype=torch.int32, device=device),
            raw_features=torch.zeros((feature_slots, m), dtype=torch.int32, device=device),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.image_count.zero_()
        self.vit_features.zero_()
        self.vit_grid.zero_()
        self.vae_latents.zero_()
        self.vae_grid.zero_()
        self.raw_features.zero_()

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.feature_slot,
            self.image_count,
            self.vit_features,
            self.vit_grid,
            self.vae_latents,
            self.vae_grid,
            self.raw_features,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.feature_slot,
            self.image_count,
            self.vit_grid,
            self.vae_grid,
            self.raw_features,
        )

@dataclass(frozen=True)
class QwenEditVisionInputs:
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
    ) -> QwenEditVisionInputs:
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


class Qwen25VLVisionGraphRunner(nn.Module):
    """Static-capacity CUDA-graph-safe wrapper around `Qwen2_5_VisionTransformerPretrainedModel`.

    Computes exact windowed (`112x112` = `8x8` patch) and full-attention (`fullatt_block_indexes`)
    boolean masks directly from patch `(row, col)` coordinates with zero host sync or permutation.
    """

    def __init__(
        self,
        visual: Qwen2_5_VisionTransformerPretrainedModel,
        *,
        patch_capacity: int = VIT_PATCH_CAPACITY,
    ) -> None:
        super().__init__()
        cfg = visual.config
        self.patch_capacity = int(patch_capacity)
        self.patch_size = int(cfg.patch_size)
        self.spatial_merge_size = int(cfg.spatial_merge_size)
        self.patches_per_feature = self.spatial_merge_size * self.spatial_merge_size
        if self.patch_capacity % self.patches_per_feature != 0:
            raise ValueError("patch_capacity must be divisible by patches_per_feature")
        self.feature_capacity = self.patch_capacity // self.patches_per_feature
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.out_hidden_size = int(cfg.out_hidden_size)
        self.window_patches = int(cfg.window_size) // self.patch_size  # 112 // 14 = 8.
        self.fullatt_block_indexes = frozenset(int(i) for i in cfg.fullatt_block_indexes)

        self.patch_embed = visual.patch_embed
        self.rotary_pos_emb = visual.rotary_pos_emb
        self.blocks = visual.blocks
        self.merger = visual.merger

        device = self.patch_embed.proj.weight.device
        self.register_buffer(
            "patch_arange", torch.arange(self.patch_capacity, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "feat_arange", torch.arange(self.feature_capacity, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "eye_mask",
            torch.eye(self.patch_capacity, dtype=torch.bool, device=device),
            persistent=False,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[patch_capacity, 1176]` CLIP-normalized patches into `[feature_capacity, 3584]`."""
        target_dtype = self.patch_embed.proj.weight.dtype
        hidden = self.patch_embed(pixel_values.to(dtype=target_dtype))

        # Exact Qwen2.5-VL 2-D vision rotary embeddings (matching Qwen2_5_VLVisionRotaryEmbedding).
        inv_freq = self.rotary_pos_emb.inv_freq.to(device=hidden.device, dtype=torch.float32)
        pos_f = position_ids.to(device=hidden.device, dtype=torch.float32)
        freqs = torch.einsum("pi,j->pij", pos_f, inv_freq).flatten(1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=hidden.dtype)
        sin = emb.sin().to(dtype=hidden.dtype)

        valid = self.patch_arange < num_patches.reshape(1).to(torch.int64)
        full_mask = ((valid[:, None] & valid[None, :]) | self.eye_mask).view(
            1, 1, self.patch_capacity, self.patch_capacity
        )
        win_row = position_ids[:, 0] // self.window_patches
        win_col = position_ids[:, 1] // self.window_patches
        win_id = win_row * 1024 + win_col
        same_win = win_id[:, None] == win_id[None, :]
        win_mask = ((valid[:, None] & valid[None, :] & same_win) | self.eye_mask).view(
            1, 1, self.patch_capacity, self.patch_capacity
        )

        for layer_idx, blk in enumerate(self.blocks):
            normed = blk.norm1(hidden)
            qkv = blk.attn.qkv(normed).reshape(self.patch_capacity, 3, self.num_heads, self.head_dim)
            q, k = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], cos, sin)
            v = qkv[:, 2]
            mask = full_mask if layer_idx in self.fullatt_block_indexes else win_mask
            attn_out = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    attn_mask=mask,
                    is_causal=False,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(self.patch_capacity, self.hidden_size)
                .contiguous()
            )
            hidden = hidden + blk.attn.proj(attn_out)
            hidden = hidden + blk.mlp(blk.norm2(hidden))

        merged = self.merger(hidden).to(dtype=target_dtype)
        live_features = num_patches.reshape(1).to(torch.int64) // self.patches_per_feature
        feat_valid = self.feat_arange < live_features
        return torch.where(feat_valid[:, None], merged, 0).contiguous()


class QwenEditVisionEncoder(nn.Module):
    """Dual-branch CUDA-graph-safe encoder: aspect-matched ~1024px VAE + ~384px Qwen2.5-VL ViT.

    Accepts Helios `ImageSettings::Qwen` `[-1, 1]` 16x16 patches `(patch_capacity, 1536)` and
    `position_ids (patch_capacity, 2)`, reconstructs the full-res RGB image on device, selects
    the closest aspect-ratio bucket among `VAE_REFERENCE_CANVASES`, encodes clean normalized
    VAE reference latents `(MAX_REF_LATENT_TOKENS, 64)`, and encodes exact 384x384-area
    Qwen2.5-VL ViT features `(MAX_VIT_TOKENS, 3584)`.
    """

    def __init__(
        self,
        visual: Qwen2_5_VisionTransformerPretrainedModel,
        vae: AutoencoderKLQwenImage,
        *,
        patch_capacity: int,
        vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
        vit_canvases: tuple[tuple[int, int], ...] = VIT_CONDITION_CANVASES,
        vit_patch_capacity: int = VIT_PATCH_CAPACITY,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    ) -> None:
        super().__init__()
        if len(vae_canvases) != len(vit_canvases) or not vae_canvases:
            raise ValueError("vae_canvases and vit_canvases must be nonempty and same length")
        self.patch_capacity = int(patch_capacity)
        self.vit_patch_capacity = int(vit_patch_capacity)
        self.max_ref_tokens = int(max_ref_tokens)
        self.vae = vae
        self.vit_runner = Qwen25VLVisionGraphRunner(visual, patch_capacity=self.vit_patch_capacity)
        self.vae_canvases = tuple((int(w), int(h)) for w, h in vae_canvases)
        self.vit_canvases = tuple((int(w), int(h)) for w, h in vit_canvases)
        self.latent_channels = int(vae.config.z_dim)
        self.packed_latent_dim = self.latent_channels * PATCH_SIZE * PATCH_SIZE

        device = next(vae.parameters()).device
        dtype = next(vae.parameters()).dtype
        mean_vals = getattr(vae.config, "latents_mean", None) or [0.0] * self.latent_channels
        std_vals = getattr(vae.config, "latents_std", None) or [1.0] * self.latent_channels
        self.register_buffer(
            "latents_mean",
            torch.tensor(mean_vals, dtype=dtype, device=device).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_inv_std",
            (1.0 / torch.tensor(std_vals, dtype=dtype, device=device)).view(
                1, self.latent_channels, 1, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "clip_mean",
            torch.tensor(_CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_inv_std",
            (1.0 / torch.tensor(_CLIP_STD, dtype=torch.float32, device=device)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "canvas_log_aspects",
            torch.tensor(
                [math.log(float(w) / float(h)) for w, h in self.vae_canvases],
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "vae_packed_grids",
            torch.tensor(
                [[h // PATCH_STRIDE, w // PATCH_STRIDE] for w, h in self.vae_canvases],
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
        vit_pos, vit_rows, vit_cols, vit_grid_hw = _precompute_vit_patch_table(
            self.vit_canvases, patch_capacity=self.vit_patch_capacity
        )
        self.register_buffer("vit_pos_table", vit_pos.to(device=device), persistent=False)
        self.register_buffer("vit_rows_table", vit_rows.to(device=device), persistent=False)
        self.register_buffer("vit_cols_table", vit_cols.to(device=device), persistent=False)
        self.register_buffer("vit_grid_hw", vit_grid_hw.to(device=device), persistent=False)
        self.register_buffer(
            "vit_num_patches_table",
            torch.tensor(
                [(h // 14) * (w // 14) for w, h in self.vit_canvases],
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )
        # Precomputed base normalized grids in [0, 1] (pixel-center coordinates) for each canvas.
        for idx, (w, h) in enumerate(self.vae_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"vae_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"vae_gx_{idx}", gx.view(1, 1, w), persistent=False)
        for idx, (w, h) in enumerate(self.vit_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"vit_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"vit_gx_{idx}", gx.view(1, 1, w), persistent=False)

    def _unpatch_to_canvas(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scatter `[P, 1536]` symmetric `[-1, 1]` 16x16 patches into `[1, 3, 2048, 2048]`."""
        device = pixels.device
        valid = self.patch_arange < num_patches.reshape(1).to(torch.int64)
        rows = torch.where(valid, position_ids[:, 0].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        cols = torch.where(valid, position_ids[:, 1].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        grid_h = (torch.where(valid, rows, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)
        grid_w = (torch.where(valid, cols, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)

        # `pixels` layout per patch: [3 channels, 2 temporal (identical), 16 py, 16 px].
        frame0 = pixels.view(self.patch_capacity, 3, 2, _UNPATCH_PATCH_SIZE, _UNPATCH_PATCH_SIZE)[:, :, 0, :, :]
        frame0 = torch.where(valid.view(self.patch_capacity, 1, 1, 1), frame0, 0.0)
        # Scatter into flat grid `[G*G + 1, 3, 16, 16]` where slot 0..G*G-1 maps to (row, col)
        # and slot G*G is an isolated sink for invalid/padded patches.
        sink_cell = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_MAX_GRID_SIDE
        grid_buf = torch.zeros(
            (sink_cell + 1, 3, _UNPATCH_PATCH_SIZE, _UNPATCH_PATCH_SIZE),
            dtype=torch.float32,
            device=device,
        )
        cell_idx = torch.where(valid, rows * _UNPATCH_MAX_GRID_SIDE + cols, sink_cell)
        grid_buf.index_copy_(0, cell_idx, frame0)
        # Reshape `[G, G, 3, 16, 16]` -> `[1, 3, G*16, G*16]`.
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
        """Zero-sync bilinear resample of `canvas[:, :, :act_h, :act_w]` onto `(gy, gx)`."""
        # Map active-region pixel center `u in (0, 1)` to full-canvas align_corners=False coords in [-1, 1].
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
        """Encode `[1, 3, H, W]` in `[-1, 1]` through `AutoencoderKLQwenImage` into `[MAX_REF_LATENT_TOKENS, 64]`."""
        vae_dtype = self.latents_mean.dtype
        x5 = img_m11.to(dtype=vae_dtype).unsqueeze(2).contiguous()  # [1, 3, 1, H, W]
        raw_mu = self.vae.encode(x5).latent_dist.mode()
        norm_latents = (raw_mu - self.latents_mean) * self.latents_inv_std
        packed = pack_qwen_latents(norm_latents).squeeze(0)  # [N_tok, 64]
        n_tok = packed.shape[0]
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros(
                (self.max_ref_tokens - n_tok, self.packed_latent_dim),
                dtype=packed.dtype,
                device=packed.device,
            )
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_tokens]

    def _pack_clip_patches_14(self, img_m11: torch.Tensor, canvas_idx: int) -> torch.Tensor:
        """Convert `[1, 3, H, W]` in `[-1, 1]` into `[vit_patch_capacity, 1176]` CLIP patches."""
        img_01 = (img_m11 * 0.5 + 0.5).clamp(0.0, 1.0)
        clip = (img_01 - self.clip_mean) * self.clip_inv_std  # [1, 3, H, W]
        _, _, h, w = clip.shape
        gh = h // 14
        gw = w // 14
        # Patchify into [gh, gw, 3, 14, 14] and duplicate temporal axis -> [gh, gw, 3, 2, 14, 14].
        patches = clip.squeeze(0).view(3, gh, 14, gw, 14).permute(1, 3, 0, 2, 4).contiguous()
        patches_t2 = patches.unsqueeze(3).expand(gh, gw, 3, 2, 14, 14).reshape(gh * gw, 1176)
        rows = self.vit_rows_table[canvas_idx]
        cols = self.vit_cols_table[canvas_idx]
        n_patches = gh * gw
        flat_idx = (rows[:n_patches] * gw + cols[:n_patches]).clamp(0, n_patches - 1)
        ordered = patches_t2.index_select(0, flat_idx)
        if n_patches < self.vit_patch_capacity:
            pad = torch.zeros((self.vit_patch_capacity - n_patches, 1176), dtype=ordered.dtype, device=ordered.device)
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

        # 1. Aspect-matched VAE encoding across the fixed aspect buckets.
        vae_dtype = self.latents_mean.dtype
        selected_vae = torch.zeros((self.max_ref_tokens, self.packed_latent_dim), dtype=vae_dtype, device=pixels.device)
        selected_vit_patches = torch.zeros((self.vit_patch_capacity, 1176), dtype=torch.float32, device=pixels.device)
        for idx in range(len(self.vae_canvases)):
            is_sel = (best_idx == idx).view(1, 1)
            vae_img = self._sample_active_region(
                canvas, act_h, act_w, getattr(self, f"vae_gy_{idx}"), getattr(self, f"vae_gx_{idx}")
            )
            vae_lat = self._encode_vae_canvas(vae_img)
            selected_vae = torch.where(is_sel, vae_lat, selected_vae)

            vit_img = self._sample_active_region(
                canvas, act_h, act_w, getattr(self, f"vit_gy_{idx}"), getattr(self, f"vit_gx_{idx}")
            )
            vit_p = self._pack_clip_patches_14(vit_img, idx)
            selected_vit_patches = torch.where(is_sel, vit_p, selected_vit_patches)

        vit_pos = self.vit_pos_table.index_select(0, best_idx).squeeze(0)
        vit_num_patches = self.vit_num_patches_table.index_select(0, best_idx)
        vit_grid = self.vit_grid_hw.index_select(0, best_idx).squeeze(0)
        vae_grid = self.vae_packed_grids.index_select(0, best_idx).squeeze(0)

        # 2. Single static-shape Qwen2.5-VL ViT run on the selected 384x384-area grid.
        vit_features = self.vit_runner(selected_vit_patches, vit_pos, vit_num_patches)
        return vit_features, vit_grid, selected_vae, vae_grid


class PreparedQwenEditVisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout patches, run dual VAE+ViT encoder, and publish completion."""

    def __init__(
        self,
        encoder: QwenEditVisionEncoder,
        inputs: QwenEditVisionInputs,
        state: QwenEditVisionState,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
        max_features_per_request: int = VISION_FEATURES_PER_REQUEST,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)
        self.max_features_per_request = int(max_features_per_request)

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
            torch.arange(state.max_images, dtype=torch.int64, device=device),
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

        prev_gen = s.generation.index_select(0, safe_slot)
        prev_count = s.count.index_select(0, safe_slot)
        prev_img_count = s.image_count.index_select(0, safe_fslot)
        is_first = offset == 0
        is_continuation = (
            (~is_first)
            & (prev_gen == gen)
            & (offset == prev_count)
            & (prev_img_count > 0)
            & (prev_img_count < s.max_images)
        )
        new_total_features = offset + features
        target_img_idx = torch.where(is_first, torch.zeros_like(prev_img_count), prev_img_count).clamp(
            0, s.max_images - 1
        )
        new_img_count = target_img_idx + 1

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (gen > 0)
            & (count > 0)
            & (count <= capacity)
            & (count % VISION_PATCHES_PER_FEATURE == 0)
            & (is_first | is_continuation)
            & (new_total_features <= self.max_features_per_request)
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

        # Publish into QwenEditVisionState[safe_fslot, target_img_idx] and clear stale slots on first image.
        fslot_mask = (self.fslot_arange == safe_fslot[0]) & ok[0]
        img_match = self.img_arange == target_img_idx[0].to(torch.int64)
        stale_clear = fslot_mask.view(s.feature_slots, 1) & is_first[0] & (self.img_arange > 0).view(1, s.max_images)
        write_mask = fslot_mask.view(s.feature_slots, 1) & img_match.view(1, s.max_images)

        s.vit_features.copy_(
            torch.where(
                write_mask.view(s.feature_slots, s.max_images, 1, 1),
                vit_features.view(1, 1, *vit_features.shape),
                torch.where(stale_clear.view(s.feature_slots, s.max_images, 1, 1), 0, s.vit_features),
            )
        )
        s.vit_grid.copy_(
            torch.where(
                write_mask.view(s.feature_slots, s.max_images, 1),
                vit_grid.view(1, 1, 2),
                torch.where(stale_clear.view(s.feature_slots, s.max_images, 1), 0, s.vit_grid),
            )
        )
        s.vae_latents.copy_(
            torch.where(
                write_mask.view(s.feature_slots, s.max_images, 1, 1),
                vae_latents.view(1, 1, *vae_latents.shape),
                torch.where(stale_clear.view(s.feature_slots, s.max_images, 1, 1), 0, s.vae_latents),
            )
        )
        s.vae_grid.copy_(
            torch.where(
                write_mask.view(s.feature_slots, s.max_images, 1),
                vae_grid.view(1, 1, 2),
                torch.where(stale_clear.view(s.feature_slots, s.max_images, 1), 0, s.vae_grid),
            )
        )
        s.raw_features.copy_(
            torch.where(
                write_mask,
                features.view(1, 1).expand(s.feature_slots, s.max_images),
                torch.where(stale_clear, 0, s.raw_features),
            )
        )
        s.image_count.copy_(
            torch.where(fslot_mask, new_img_count.expand(s.feature_slots), s.image_count)
        )

        slot_mask = (self.slot_arange == safe_slot[0]) & ok[0]
        s.generation.copy_(torch.where(slot_mask, gen.expand(self.slots), s.generation))
        s.count.copy_(torch.where(slot_mask, new_total_features.expand(self.slots), s.count))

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


class QwenEditTextEncoder(nn.Module):
    """CUDA-graph-safe Qwen2.5-VL language backbone with on-device token compaction & 3-D mRoPE.

    Compacts Helios's full-res `<|image_pad|>` token span (`<= 1,024` tokens) down to the exact
    `384x384`-area ViT span (`<= 198` tokens), injects `QwenEditVisionState.vit_features`, builds
    exact Qwen2.5-VL 3-D mRoPE positions, derives the unconditional empty-prompt prefix on device,
    runs the 28-layer Qwen2.5-VL text backbone + final norm in `B=2` `[cond, uncond]`, and slices
    off the leading `drop_idx` system tokens.
    """

    def __init__(
        self,
        text_encoder: Qwen2_5_VLForConditionalGeneration,
        *,
        drop_idx: int = PROMPT_DROP_IDX,
        encoder_seq_len: int = ENCODER_SEQ_LEN,
        max_vit_tokens: int = MAX_VIT_TOKENS,
        max_images: int = VISION_MAX_IMAGES,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        vision_end_token_id: int = 151653,
        empty_t2i_token_ids: tuple[int, ...],
        empty_turn_tail_ids: tuple[int, ...],
    ) -> None:
        super().__init__()
        lm = text_encoder.model.language_model
        cfg = lm.config
        self.drop_idx = int(drop_idx)
        self.encoder_seq_len = int(encoder_seq_len)
        self.stored_prompt_tokens = self.encoder_seq_len - self.drop_idx
        if self.stored_prompt_tokens <= 0:
            raise ValueError(
                f"encoder_seq_len ({self.encoder_seq_len}) must exceed drop_idx ({self.drop_idx})"
            )
        self.image_token_id = int(image_token_id)
        self.vision_end_token_id = int(vision_end_token_id)
        self.max_vit_tokens = int(max_vit_tokens)
        self.max_images = int(max_images)
        if self.max_images <= 0:
            raise ValueError(f"max_images must be positive, got {self.max_images}")
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        mrope_section = (
            cfg.rope_parameters.get("mrope_section")
            if getattr(cfg, "rope_parameters", None)
            else None
        ) or (
            cfg.rope_scaling.get("mrope_section")
            if getattr(cfg, "rope_scaling", None)
            else None
        ) or [16, 24, 24]
        self.mrope_section = tuple(int(x) for x in mrope_section)

        self.embed_tokens = lm.embed_tokens
        self.layers = lm.layers
        self.norm = lm.norm
        inv_freq = lm.rotary_emb.inv_freq.detach().clone().to(dtype=torch.float32)

        device = self.embed_tokens.weight.device
        self.register_buffer("inv_freq", inv_freq.to(device=device), persistent=False)
        self.register_buffer(
            "enc_pos", torch.arange(self.encoder_seq_len, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "stored_pos", torch.arange(self.stored_prompt_tokens, dtype=torch.int64, device=device), persistent=False
        )
        # Precomputed causal lower-triangular mask for [encoder_seq_len, encoder_seq_len].
        causal = torch.tril(torch.ones((self.encoder_seq_len, self.encoder_seq_len), dtype=torch.bool, device=device))
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer(
            "eye_mask", torch.eye(self.encoder_seq_len, dtype=torch.bool, device=device), persistent=False
        )

        padded_empty = torch.zeros((self.encoder_seq_len,), dtype=torch.int64, device=device)
        padded_empty[: len(empty_t2i_token_ids)] = torch.tensor(empty_t2i_token_ids, dtype=torch.int64, device=device)
        self.register_buffer("empty_t2i_ids", padded_empty, persistent=False)
        self.register_buffer(
            "empty_t2i_len", torch.tensor([len(empty_t2i_token_ids)], dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer(
            "turn_tail_ids", torch.tensor(empty_turn_tail_ids, dtype=torch.int64, device=device), persistent=False
        )
        self.turn_tail_len = len(empty_turn_tail_ids)

    def _compute_mrope(self, pos_3d: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Qwen2.5-VL 3-D mRoPE `(cos, sin)` of shape `(B, S, head_dim)`."""
        # pos_3d: [3, B, S] -> freqs: [3, B, S, head_dim // 2].
        freqs = pos_3d.unsqueeze(-1).to(torch.float32) * self.inv_freq.view(1, 1, 1, -1)
        cos = freqs.cos()
        sin = freqs.sin()
        cos_parts = [m[i % 3] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))]
        sin_parts = [m[i % 3] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))]
        cos_cat = torch.cat(cos_parts, dim=-1)
        sin_cat = torch.cat(sin_parts, dim=-1)
        return (
            torch.cat((cos_cat, cos_cat), dim=-1).to(dtype=dtype),
            torch.cat((sin_cat, sin_cat), dim=-1).to(dtype=dtype),
        )

    def compact_and_build_cond_uncond(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis_idx: torch.Tensor,
        has_image: torch.Tensor,
        vit_grid: torch.Tensor,
        raw_features: torch.Tensor | None = None,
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
        """Compact raw tokens `[T_in]` -> `[T_enc]` for 0..max_images inputs and derive `[cond, uncond]`."""
        t_in = raw_ids.shape[0]
        device = raw_ids.device
        in_pos = torch.arange(t_in, dtype=torch.int64, device=device)
        raw_len_i64 = raw_len.to(torch.int64).reshape(1)
        live_in = in_pos < raw_len_i64

        vit_grids = vit_grid.unsqueeze(0) if vit_grid.ndim == 1 else vit_grid
        num_slots = int(vit_grids.shape[0])
        num_images = has_image.to(torch.int64).reshape(())
        big = torch.full_like(in_pos, t_in)
        zero_i64 = torch.zeros((), dtype=torch.int64, device=device)
        one_i64 = torch.ones((), dtype=torch.int64, device=device)

        ep = self.enc_pos
        cond_ids = torch.zeros((self.encoder_seq_len,), dtype=torch.int64, device=device)
        cond_vit_idx = torch.full((self.encoder_seq_len,), -1, dtype=torch.int64, device=device)
        cond_pos_t = torch.zeros((self.encoder_seq_len,), dtype=torch.int64, device=device)
        cond_pos_h = torch.zeros((self.encoder_seq_len,), dtype=torch.int64, device=device)
        cond_pos_w = torch.zeros((self.encoder_seq_len,), dtype=torch.int64, device=device)

        enc_cursor = zero_i64
        pos_cursor = zero_i64
        prev_raw_end = zero_i64
        raw_off = zero_i64
        any_vis = torch.zeros((), dtype=torch.bool, device=device)
        last_img_enc_end = zero_i64
        last_img_pos_end = zero_i64

        for img_idx in range(num_slots):
            slot_active = num_images > img_idx
            if raw_features is not None:
                feat_m = raw_features[img_idx].to(torch.int64)
                is_vis_m = (
                    live_in
                    & slot_active
                    & (feat_m > 0)
                    & (raw_vis_idx >= raw_off)
                    & (raw_vis_idx < raw_off + feat_m)
                )
            elif img_idx == 0:
                feat_m = zero_i64
                is_vis_m = live_in & slot_active & (raw_vis_idx >= 0)
            else:
                feat_m = zero_i64
                is_vis_m = torch.zeros_like(live_in)

            has_m = is_vis_m.any()
            any_vis = any_vis | has_m
            start_m = torch.where(has_m, torch.where(is_vis_m, in_pos, big).amin(), raw_len_i64[0])
            end_m = torch.where(has_m, torch.where(is_vis_m, in_pos + 1, zero_i64).amax(), raw_len_i64[0])

            txt_len_m = (start_m - prev_raw_end).clamp_min(0)
            is_txt_m = (ep >= enc_cursor) & (ep < enc_cursor + txt_len_m)
            txt_src = (prev_raw_end + (ep - enc_cursor)).clamp(0, t_in - 1)
            txt_toks = raw_ids.index_select(0, txt_src)
            txt_pos_1d = pos_cursor + (ep - enc_cursor)
            cond_ids = torch.where(is_txt_m, txt_toks, cond_ids)
            cond_pos_t = torch.where(is_txt_m, txt_pos_1d, cond_pos_t)
            cond_pos_h = torch.where(is_txt_m, txt_pos_1d, cond_pos_h)
            cond_pos_w = torch.where(is_txt_m, txt_pos_1d, cond_pos_w)
            enc_cursor = enc_cursor + txt_len_m
            pos_cursor = pos_cursor + txt_len_m

            vit_gh_m = torch.where(has_m, vit_grids[img_idx, 0].to(torch.int64).clamp_min(1), one_i64)
            vit_gw_m = torch.where(has_m, vit_grids[img_idx, 1].to(torch.int64).clamp_min(1), one_i64)
            n_vit_m = torch.where(has_m, vit_gh_m * vit_gw_m, zero_i64)
            max_hw_m = torch.where(has_m, torch.maximum(vit_gh_m, vit_gw_m), zero_i64)

            is_img_m = (ep >= enc_cursor) & (ep < enc_cursor + n_vit_m)
            vit_local = (ep - enc_cursor).clamp(0, self.max_vit_tokens - 1)
            vit_y = vit_local // vit_gw_m
            vit_x = vit_local % vit_gw_m

            cond_ids = torch.where(is_img_m, self.image_token_id, cond_ids)
            cond_vit_idx = torch.where(is_img_m, img_idx * self.max_vit_tokens + vit_local, cond_vit_idx)
            cond_pos_t = torch.where(is_img_m, pos_cursor, cond_pos_t)
            cond_pos_h = torch.where(is_img_m, pos_cursor + vit_y, cond_pos_h)
            cond_pos_w = torch.where(is_img_m, pos_cursor + vit_x, cond_pos_w)

            enc_cursor = enc_cursor + n_vit_m
            pos_cursor = pos_cursor + max_hw_m
            last_img_enc_end = torch.where(has_m, enc_cursor, last_img_enc_end)
            last_img_pos_end = torch.where(has_m, pos_cursor, last_img_pos_end)
            prev_raw_end = torch.where(has_m, end_m, raw_len_i64[0])
            raw_off = raw_off + feat_m

        suff_len = (raw_len_i64[0] - prev_raw_end).clamp_min(0)
        is_suff = (ep >= enc_cursor) & (ep < enc_cursor + suff_len)
        suff_src = (prev_raw_end + (ep - enc_cursor)).clamp(0, t_in - 1)
        suff_toks = raw_ids.index_select(0, suff_src)
        suff_pos_1d = pos_cursor + (ep - enc_cursor)
        cond_ids = torch.where(is_suff, suff_toks, cond_ids)
        cond_pos_t = torch.where(is_suff, suff_pos_1d, cond_pos_t)
        cond_pos_h = torch.where(is_suff, suff_pos_1d, cond_pos_h)
        cond_pos_w = torch.where(is_suff, suff_pos_1d, cond_pos_w)

        cond_len = (enc_cursor + suff_len).clamp(1, self.encoder_seq_len)
        cond_pos_3d = torch.stack((cond_pos_t, cond_pos_h, cond_pos_w), dim=0)

        is_keep = ep < last_img_enc_end
        is_vend = ep == last_img_enc_end
        tail_start = last_img_enc_end + 1
        img_uncond_len = (tail_start + self.turn_tail_len).clamp(1, self.encoder_seq_len)
        is_utail = (ep >= tail_start) & (ep < img_uncond_len)
        utail_idx = (ep - tail_start).clamp(0, self.turn_tail_len - 1)
        utail_toks = self.turn_tail_ids.index_select(0, utail_idx)

        img_uncond_ids = torch.where(
            is_keep,
            cond_ids,
            torch.where(is_vend, self.vision_end_token_id, torch.where(is_utail, utail_toks, 0)),
        )
        img_uncond_vit_idx = torch.where(is_keep, cond_vit_idx, -1)
        u_after_pos = last_img_pos_end + (ep - last_img_enc_end)
        u_after_mask = is_vend | is_utail
        img_u_t = torch.where(is_keep, cond_pos_t, torch.where(u_after_mask, u_after_pos, 0))
        img_u_h = torch.where(is_keep, cond_pos_h, torch.where(u_after_mask, u_after_pos, 0))
        img_u_w = torch.where(is_keep, cond_pos_w, torch.where(u_after_mask, u_after_pos, 0))
        img_uncond_pos_3d = torch.stack((img_u_t, img_u_h, img_u_w), dim=0)

        t2i_len_i64 = self.empty_t2i_len.to(torch.int64)[0]
        t2i_valid = ep < t2i_len_i64
        t2i_pos_1d = torch.where(t2i_valid, ep, 0)
        t2i_pos_3d = t2i_pos_1d.unsqueeze(0).expand(3, self.encoder_seq_len)
        t2i_vit_idx = torch.full_like(cond_vit_idx, -1)

        uncond_ids = torch.where(any_vis, img_uncond_ids, self.empty_t2i_ids)
        uncond_len = torch.where(any_vis, img_uncond_len, t2i_len_i64)
        uncond_pos_3d = torch.where(any_vis, img_uncond_pos_3d, t2i_pos_3d)
        uncond_vit_idx = torch.where(any_vis, img_uncond_vit_idx, t2i_vit_idx)

        return (
            cond_ids,
            cond_len.to(torch.int32).reshape(1),
            cond_pos_3d,
            cond_vit_idx,
            uncond_ids,
            uncond_len.to(torch.int32).reshape(1),
            uncond_pos_3d,
            uncond_vit_idx,
        )

    def _run_backbone(
        self,
        ids: torch.Tensor,
        lengths: torch.Tensor,
        pos_3d: torch.Tensor,
        vit_idx: torch.Tensor,
        vit_features: torch.Tensor,
    ) -> torch.Tensor:
        """Run 28-layer Qwen2.5-VL language backbone + final norm on `(B, T_enc)`."""
        bsz, seq_len = ids.shape
        hidden = self.embed_tokens(ids)
        vis_mask = vit_idx >= 0
        safe_idx = vit_idx.clamp(0, vit_features.shape[0] - 1)
        gathered_vis = vit_features.index_select(0, safe_idx.reshape(-1)).view(bsz, seq_len, self.hidden_size)
        hidden = torch.where(vis_mask.unsqueeze(-1), gathered_vis.to(dtype=hidden.dtype), hidden)

        cos, sin = self._compute_mrope(pos_3d, dtype=hidden.dtype)
        valid_k = self.enc_pos.unsqueeze(0) < lengths.to(torch.int64).unsqueeze(1)  # [B, S]
        attn_mask = (self.causal_mask.unsqueeze(0) & valid_k.unsqueeze(1)) | self.eye_mask.unsqueeze(0)
        attn_mask = attn_mask.unsqueeze(1)  # [B, 1, S, S]

        for layer in self.layers:
            residual = hidden
            normed = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(normed).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(self.num_kv_groups > 1),
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            hidden = residual + attn.o_proj(attn_out)

            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        return self.norm(hidden)

    def forward(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis_idx: torch.Tensor,
        has_image: torch.Tensor,
        vit_features: torch.Tensor,
        vit_grid: torch.Tensor,
        raw_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode cond & uncond prompts and return post-drop `(cond_emb, cond_len, uncond_emb, uncond_len)`."""
        (
            cond_ids,
            cond_len,
            cond_pos_3d,
            cond_vit_idx,
            uncond_ids,
            uncond_len,
            uncond_pos_3d,
            uncond_vit_idx,
        ) = self.compact_and_build_cond_uncond(
            raw_ids,
            raw_len,
            raw_vis_idx,
            has_image,
            vit_grid,
            raw_features=raw_features,
        )

        ids_2 = torch.stack((cond_ids, uncond_ids), dim=0)
        lens_2 = torch.cat((cond_len, uncond_len), dim=0)
        pos_2 = torch.stack((cond_pos_3d, uncond_pos_3d), dim=1)  # [3, 2, T_enc]
        vidx_2 = torch.stack((cond_vit_idx, uncond_vit_idx), dim=0)
        flat_vit = (
            vit_features.reshape(-1, self.hidden_size)
            if vit_features.ndim == 3
            else vit_features
        )

        full_hidden = self._run_backbone(ids_2, lens_2, pos_2, vidx_2, flat_vit)
        dropped = full_hidden[:, self.drop_idx :, :].contiguous()  # [2, STORED_PROMPT_TOKENS, 3584]

        cond_eff = (cond_len - self.drop_idx).clamp(1, self.stored_prompt_tokens)
        uncond_eff = (uncond_len - self.drop_idx).clamp(1, self.stored_prompt_tokens)

        cond_emb = torch.where((self.stored_pos < cond_eff[0]).view(1, -1, 1), dropped[0:1], 0).contiguous()
        uncond_emb = torch.where((self.stored_pos < uncond_eff[0]).view(1, -1, 1), dropped[1:2], 0).contiguous()
        return cond_emb, cond_eff.reshape(1, 1), uncond_emb, uncond_eff.reshape(1, 1)


class QwenEditDenoiser(nn.Module):
    """CUDA-graph-safe `QwenImageTransformer2DModel` step with FlashAttention (`varlen_attn_out`) + True CFG.

    Supports:
    - Multiple `(width, height)` canvases sharing the same `patch_tokens` (selected on device).
    - Dynamic `total_steps` exponential-shift FlowMatch Euler schedule with `shift_terminal = 0.02`.
    - Zero-sync dynamic 3-axis `QwenEmbedRope` for output latents (`frame=0`), optional reference
      VAE latents (`frame=1`), and text tokens starting at `max_vid_index`.
    - Compact active-token FlashAttention via `varlen_attn_out` over `[out_img, ref_img_valid, text_valid]`
      (avoiding PyTorch's slow masked-SDPA fallback) and 2-pass True CFG with norm rescaling.
    """

    def __init__(
        self,
        transformer: QwenImageTransformer2DModel,
        *,
        resolutions: tuple[tuple[int, int], ...],
        max_prompt_tokens: int = STORED_PROMPT_TOKENS,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        max_images: int = VISION_MAX_IMAGES,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
        shift_terminal: float = 0.02,
    ) -> None:
        super().__init__()
        if not resolutions:
            raise ValueError("QwenEditDenoiser requires at least one resolution")
        self.resolutions = tuple((int(w), int(h)) for w, h in resolutions)
        first_w, first_h = self.resolutions[0]
        self.out_tokens = (first_h // PATCH_STRIDE) * (first_w // PATCH_STRIDE)
        for w, h in self.resolutions:
            if w % 32 != 0 or h % 32 != 0:
                raise ValueError(f"resolution {w}x{h} must be divisible by 32")
            if (h // PATCH_STRIDE) * (w // PATCH_STRIDE) != self.out_tokens:
                raise ValueError("all resolutions in one denoiser group must share patch_tokens")

        self.transformer = transformer
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_ref_tokens = int(max_ref_tokens)
        self.max_images = int(max_images)
        if self.max_images <= 0:
            raise ValueError(f"max_images must be positive, got {self.max_images}")
        self.total_ref_tokens = self.max_images * self.max_ref_tokens
        self.total_img_tokens = self.out_tokens + self.total_ref_tokens
        self.total_seq_len = self.max_prompt_tokens + self.total_img_tokens
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.axes_half = tuple(int(x) // 2 for x in transformer.config.axes_dims_rope)

        # Dynamic shift exponential factor `exp(mu)` matching FlowMatchEulerDiscreteScheduler.
        self.mu = float(
            calculate_shift(
                self.out_tokens,
                base_seq_len=int(base_image_seq_len),
                max_seq_len=int(max_image_seq_len),
                base_shift=float(base_shift),
                max_shift=float(max_shift),
            )
        )
        self.exp_mu = math.exp(self.mu)
        self.shift_terminal = float(shift_terminal)

        device = next(transformer.parameters()).device
        # Precompute complex RoPE frequency tables as real `[L, half_dim, 2]` buffers so
        # Heliopause/export tracks them as ordinary float32 buffers without complex-buffer quirks.
        pos_freqs = transformer.pos_embed.pos_freqs.to(device=device)
        neg_freqs = transformer.pos_embed.neg_freqs.to(device=device)
        pos_splits = pos_freqs.split(self.axes_half, dim=1)
        neg_splits = neg_freqs.split(self.axes_half, dim=1)

        self.register_buffer("pos_freqs_real", torch.view_as_real(pos_freqs).contiguous(), persistent=False)
        self.register_buffer("pos_f0_real", torch.view_as_real(pos_splits[0]).contiguous(), persistent=False)
        self.register_buffer("pos_f1_real", torch.view_as_real(pos_splits[1]).contiguous(), persistent=False)
        self.register_buffer("neg_f1_real", torch.view_as_real(neg_splits[1]).contiguous(), persistent=False)
        self.register_buffer("pos_f2_real", torch.view_as_real(pos_splits[2]).contiguous(), persistent=False)
        self.register_buffer("neg_f2_real", torch.view_as_real(neg_splits[2]).contiguous(), persistent=False)

        # Precompute output-canvas RoPE frequencies for every (w, h) in `self.resolutions`.
        out_freqs_list: list[torch.Tensor] = []
        out_max_idx_list: list[int] = []
        for w, h in self.resolutions:
            gh = h // PATCH_STRIDE
            gw = w // PATCH_STRIDE
            f_out = transformer.pos_embed._compute_video_freqs(1, gh, gw, idx=0, device=device)
            out_freqs_list.append(torch.view_as_real(f_out).contiguous())
            out_max_idx_list.append(max(gh // 2, gw // 2))
        self.register_buffer("out_freqs_table", torch.stack(out_freqs_list, dim=0), persistent=False)
        self.register_buffer(
            "out_widths",
            torch.tensor([w for w, _ in self.resolutions], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "out_heights",
            torch.tensor([h for _, h in self.resolutions], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "out_max_idx_table",
            torch.tensor(out_max_idx_list, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "ref_arange", torch.arange(self.max_ref_tokens, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "txt_arange", torch.arange(self.max_prompt_tokens, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "total_arange", torch.arange(self.total_seq_len, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "zero_cu", torch.zeros((1,), dtype=torch.int32, device=device), persistent=False
        )

    def _compute_sigmas(
        self,
        step_index: torch.Tensor,
        total_steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(sigma_curr, sigma_next)` matching FlowMatchEulerDiscreteScheduler on device."""
        n = total_steps.to(torch.float32).clamp_min(1.0)
        i = step_index.to(torch.float32).clamp_min(0.0)
        # Raw linspace(1.0, 1.0 / N, N): t_k = 1.0 - k * (1.0 - 1.0/N) / max(N - 1, 1).
        denom = (n - 1.0).clamp_min(1.0)
        step_delta = (1.0 - 1.0 / n) / denom
        t_curr = (1.0 - i * step_delta).clamp(1e-6, 1.0)
        t_next = (1.0 - (i + 1.0) * step_delta).clamp(1e-6, 1.0)
        t_last = (1.0 / n).clamp(1e-6, 1.0)

        def shift_exp(t: torch.Tensor) -> torch.Tensor:
            return self.exp_mu / (self.exp_mu + (1.0 / t - 1.0))

        s_curr_raw = shift_exp(t_curr)
        s_next_raw = shift_exp(t_next)
        s_last_raw = shift_exp(t_last)

        scale_factor = (1.0 - s_last_raw) / (1.0 - self.shift_terminal)
        s_curr = torch.where(n <= 1.0, s_curr_raw, 1.0 - (1.0 - s_curr_raw) / scale_factor)
        s_next_stretched = torch.where(n <= 1.0, torch.zeros_like(s_next_raw), 1.0 - (1.0 - s_next_raw) / scale_factor)
        is_last = (step_index.to(torch.int64) + 1) >= total_steps.to(torch.int64)
        s_next = torch.where(is_last, torch.zeros_like(s_next_stretched), s_next_stretched)
        return s_curr, s_next

    def _normalize_ref_inputs(
        self,
        ref_latents: torch.Tensor,
        ref_grid: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize legacy 1-image or multi-image `(ref_latents, ref_grid, num_refs)` to `[1, M*R, 64]`, `[M, 2]`, scalar `num_refs`."""
        device = ref_latents.device
        num_refs = has_ref.to(torch.int64).reshape(()).clamp(0, self.max_images)

        if ref_grid.ndim == 1:
            grids = ref_grid.unsqueeze(0)
        elif ref_grid.ndim == 3:
            grids = ref_grid.squeeze(0)
        else:
            grids = ref_grid
        if grids.shape[0] < self.max_images:
            pad_g = torch.zeros((self.max_images - grids.shape[0], 2), dtype=grids.dtype, device=device)
            grids = torch.cat((grids, pad_g), dim=0)
        else:
            grids = grids[: self.max_images]

        if ref_latents.ndim == 3:
            bsz, ref_len, dim = ref_latents.shape
            if ref_len == self.total_ref_tokens:
                flat_ref = ref_latents
            elif ref_len == self.max_ref_tokens and self.max_images > 1:
                pad_r = torch.zeros(
                    (bsz, self.total_ref_tokens - ref_len, dim), dtype=ref_latents.dtype, device=device
                )
                flat_ref = torch.cat((ref_latents, pad_r), dim=1)
            else:
                flat_ref = ref_latents[:, : self.total_ref_tokens, :]
        else:
            bsz, slots_in, ref_len, dim = ref_latents.shape
            if slots_in < self.max_images:
                pad_r = torch.zeros(
                    (bsz, self.max_images - slots_in, ref_len, dim), dtype=ref_latents.dtype, device=device
                )
                ref_latents = torch.cat((ref_latents, pad_r), dim=1)
            flat_ref = ref_latents[:, : self.max_images, :, :].reshape(bsz, self.total_ref_tokens, dim)

        return flat_ref, grids, num_refs

    def _build_rope_freqs(
        self,
        width: torch.Tensor,
        height: torch.Tensor,
        ref_grids: torch.Tensor,
        num_refs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build complex `(img_freqs[N_out + M*N_ref, 64], txt_freqs[T_prompt, 64])` with `t_ref = 1..M`."""
        matches = (self.out_widths == width.reshape(1)) & (self.out_heights == height.reshape(1))
        has_match = matches.any()
        res_idx = torch.where(
            has_match, matches.to(torch.int64).argmax(), torch.zeros((), dtype=torch.int64, device=width.device)
        )

        out_freqs = torch.view_as_complex(self.out_freqs_table.index_select(0, res_idx.reshape(1)).squeeze(0))
        out_max_idx = self.out_max_idx_table.index_select(0, res_idx.reshape(1)).squeeze(0)

        grids = ref_grids.unsqueeze(0) if ref_grids.ndim == 1 else ref_grids
        if grids.shape[0] < self.max_images:
            pad_g = torch.zeros((self.max_images - grids.shape[0], 2), dtype=grids.dtype, device=width.device)
            grids = torch.cat((grids, pad_g), dim=0)
        num_refs_i64 = num_refs.to(torch.int64).reshape(())

        pos_f0 = torch.view_as_complex(self.pos_f0_real)
        pos_f1 = torch.view_as_complex(self.pos_f1_real)
        neg_f1 = torch.view_as_complex(self.neg_f1_real)
        pos_f2 = torch.view_as_complex(self.pos_f2_real)
        neg_f2 = torch.view_as_complex(self.neg_f2_real)

        freq_parts: list[torch.Tensor] = [out_freqs]
        max_vid_idx = out_max_idx
        for img_idx in range(self.max_images):
            ref_gh = grids[img_idx, 0].to(torch.int64).clamp(1, 256)
            ref_gw = grids[img_idx, 1].to(torch.int64).clamp(1, 256)
            ref_row = torch.minimum((self.ref_arange // ref_gw).clamp_min(0), ref_gh - 1)
            ref_col = self.ref_arange % ref_gw

            half_h = ref_gh // 2
            neg_h_count = ref_gh - half_h
            h_is_neg = ref_row < neg_h_count
            h_neg_idx = (4096 - neg_h_count + ref_row).clamp(0, 4095)
            h_pos_idx = (ref_row - neg_h_count).clamp(0, 4095)

            half_w = ref_gw // 2
            neg_w_count = ref_gw - half_w
            w_is_neg = ref_col < neg_w_count
            w_neg_idx = (4096 - neg_w_count + ref_col).clamp(0, 4095)
            w_pos_idx = (ref_col - neg_w_count).clamp(0, 4095)

            frame_t = img_idx + 1
            f0 = pos_f0[frame_t : frame_t + 1].expand(self.max_ref_tokens, -1)
            f1 = torch.where(h_is_neg.unsqueeze(-1), neg_f1.index_select(0, h_neg_idx), pos_f1.index_select(0, h_pos_idx))
            f2 = torch.where(w_is_neg.unsqueeze(-1), neg_f2.index_select(0, w_neg_idx), pos_f2.index_select(0, w_pos_idx))
            freq_parts.append(torch.cat((f0, f1, f2), dim=-1))

            ref_max_idx = torch.maximum(half_h, half_w)
            is_active = num_refs_i64 > img_idx
            max_vid_idx = torch.where(is_active, torch.maximum(max_vid_idx, ref_max_idx), max_vid_idx)

        img_freqs = torch.cat(freq_parts, dim=0)
        txt_pos = (max_vid_idx + self.txt_arange).clamp(0, 4095)
        txt_freqs = torch.view_as_complex(self.pos_freqs_real).index_select(0, txt_pos)
        return img_freqs, txt_freqs

    def _build_varlen_permutation(
        self,
        n_ref_acts: torch.Tensor,
        txt_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(gather_idx, scatter_idx, cu_seqlens)` packing `[out_img, ref_0..M-1_act, txt_act, pad]`."""
        t_cap = self.max_prompt_tokens
        n_out = self.out_tokens
        n_txt = txt_len.to(torch.int64).reshape(())
        acts = n_ref_acts.to(torch.int64).reshape(-1)
        if acts.numel() == 1 and self.max_images > 1:
            pad_a = torch.zeros((self.max_images - 1,), dtype=torch.int64, device=acts.device)
            acts = torch.cat((acts, pad_a), dim=0)

        p = self.total_arange
        gather_idx = torch.zeros_like(p)

        cursor = torch.full((), n_out, dtype=torch.int64, device=p.device)
        gather_idx = torch.where(p < cursor, t_cap + p, gather_idx)

        for m in range(self.max_images):
            act_m = acts[m]
            orig_base = t_cap + n_out + m * self.max_ref_tokens
            next_cursor = cursor + act_m
            in_seg = (p >= cursor) & (p < next_cursor)
            gather_idx = torch.where(in_seg, orig_base + (p - cursor), gather_idx)
            cursor = next_cursor

        end_txt = cursor + n_txt
        in_txt = (p >= cursor) & (p < end_txt)
        gather_idx = torch.where(in_txt, p - cursor, gather_idx)
        cursor = end_txt

        end_txt_pad = cursor + (t_cap - n_txt)
        in_txt_pad = (p >= cursor) & (p < end_txt_pad)
        gather_idx = torch.where(in_txt_pad, n_txt + (p - cursor), gather_idx)
        cursor = end_txt_pad

        for m in range(self.max_images):
            act_m = acts[m]
            pad_m = self.max_ref_tokens - act_m
            orig_pad_base = t_cap + n_out + m * self.max_ref_tokens + act_m
            next_cursor = cursor + pad_m
            in_pad = (p >= cursor) & (p < next_cursor)
            gather_idx = torch.where(in_pad, orig_pad_base + (p - cursor), gather_idx)
            cursor = next_cursor

        gather_idx = gather_idx.clamp(0, self.total_seq_len - 1)
        scatter_idx = torch.empty_like(gather_idx)
        scatter_idx.scatter_(0, gather_idx, p)

        cu = torch.cat((self.zero_cu, end_txt.to(torch.int32).reshape(1)), dim=0)
        return gather_idx, scatter_idx, cu

    def _run_transformer_single(
        self,
        latent_input: torch.Tensor,
        prompt_embeds: torch.Tensor,
        txt_len: torch.Tensor,
        n_ref_act: torch.Tensor,
        timestep: torch.Tensor,
        img_freqs: torch.Tensor,
        txt_freqs: torch.Tensor,
    ) -> torch.Tensor:
        """Run 60-layer `QwenImageTransformer2DModel` (`B=1`) using compact FlashAttention."""
        dit = self.transformer
        hidden_states = dit.img_in(latent_input)
        encoder_hidden_states = dit.txt_in(dit.txt_norm(prompt_embeds))
        temb = dit.time_text_embed(timestep.to(hidden_states.dtype), hidden_states)

        use_cuda_varlen = hidden_states.is_cuda
        varlen_attn_out = None
        if use_cuda_varlen:
            from torch.nn.attention.varlen import varlen_attn_out as _varlen_attn_out

            varlen_attn_out = _varlen_attn_out

        gather_idx, scatter_idx, cu_seqlens = self._build_varlen_permutation(n_ref_act, txt_len)
        seq_txt = self.max_prompt_tokens
        total_len = self.total_seq_len
        n_out = self.out_tokens

        cpu_mask: torch.Tensor | None = None
        if not use_cuda_varlen:
            active_len = cu_seqlens[1].to(torch.int64)
            valid = self.total_arange < active_len
            eye = torch.eye(total_len, dtype=torch.bool, device=hidden_states.device)
            cpu_mask = ((valid[:, None] & valid[None, :]) | eye).view(1, 1, total_len, total_len)

        for block in dit.transformer_blocks:
            img_mod1, img_mod2 = block.img_mod(temb).chunk(2, dim=-1)
            txt_mod1, txt_mod2 = block.txt_mod(temb).chunk(2, dim=-1)

            img_shift1, img_scale1, img_gate1 = img_mod1.chunk(3, dim=-1)
            img_modulated = block.img_norm1(hidden_states) * (1 + img_scale1.unsqueeze(1)) + img_shift1.unsqueeze(1)

            txt_shift1, txt_scale1, txt_gate1 = txt_mod1.chunk(3, dim=-1)
            txt_modulated = block.txt_norm1(encoder_hidden_states) * (1 + txt_scale1.unsqueeze(1)) + txt_shift1.unsqueeze(1)

            attn = block.attn
            img_q = attn.norm_q(attn.to_q(img_modulated).view(1, self.total_img_tokens, self.num_heads, self.head_dim))
            img_k = attn.norm_k(attn.to_k(img_modulated).view(1, self.total_img_tokens, self.num_heads, self.head_dim))
            img_v = attn.to_v(img_modulated).view(1, self.total_img_tokens, self.num_heads, self.head_dim)

            txt_q = attn.norm_added_q(attn.add_q_proj(txt_modulated).view(1, seq_txt, self.num_heads, self.head_dim))
            txt_k = attn.norm_added_k(attn.add_k_proj(txt_modulated).view(1, seq_txt, self.num_heads, self.head_dim))
            txt_v = attn.add_v_proj(txt_modulated).view(1, seq_txt, self.num_heads, self.head_dim)

            img_q = apply_rotary_emb_qwen(img_q, img_freqs, use_real=False)
            img_k = apply_rotary_emb_qwen(img_k, img_freqs, use_real=False)
            txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
            txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)

            joint_q = torch.cat((txt_q, img_q), dim=1).squeeze(0)  # [S, H, D]
            joint_k = torch.cat((txt_k, img_k), dim=1).squeeze(0)
            joint_v = torch.cat((txt_v, img_v), dim=1).squeeze(0)

            packed_q = joint_q.index_select(0, gather_idx).contiguous()
            packed_k = joint_k.index_select(0, gather_idx).contiguous()
            packed_v = joint_v.index_select(0, gather_idx).contiguous()

            if use_cuda_varlen:
                packed_out = torch.zeros_like(packed_q)
                assert varlen_attn_out is not None
                varlen_attn_out(
                    packed_out,
                    packed_q,
                    packed_k,
                    packed_v,
                    cu_seqlens,
                    cu_seqlens,
                    total_len,
                    total_len,
                )
            else:
                packed_out = (
                    F.scaled_dot_product_attention(
                        packed_q.transpose(0, 1).unsqueeze(0),
                        packed_k.transpose(0, 1).unsqueeze(0),
                        packed_v.transpose(0, 1).unsqueeze(0),
                        attn_mask=cpu_mask,
                        is_causal=False,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                )

            joint_out = packed_out.index_select(0, scatter_idx).reshape(1, total_len, self.inner_dim)
            txt_attn_out = attn.to_add_out(joint_out[:, :seq_txt, :].contiguous())
            img_attn_out = attn.to_out[0](joint_out[:, seq_txt:, :].contiguous())

            hidden_states = hidden_states + img_gate1.unsqueeze(1) * img_attn_out
            encoder_hidden_states = encoder_hidden_states + txt_gate1.unsqueeze(1) * txt_attn_out

            img_shift2, img_scale2, img_gate2 = img_mod2.chunk(3, dim=-1)
            img_mod_out2 = block.img_norm2(hidden_states) * (1 + img_scale2.unsqueeze(1)) + img_shift2.unsqueeze(1)
            hidden_states = hidden_states + img_gate2.unsqueeze(1) * block.img_mlp(img_mod_out2)

            txt_shift2, txt_scale2, txt_gate2 = txt_mod2.chunk(3, dim=-1)
            txt_mod_out2 = block.txt_norm2(encoder_hidden_states) * (1 + txt_scale2.unsqueeze(1)) + txt_shift2.unsqueeze(1)
            encoder_hidden_states = encoder_hidden_states + txt_gate2.unsqueeze(1) * block.txt_mlp(txt_mod_out2)

        out_hidden = dit.norm_out(hidden_states[:, :n_out, :], temb)
        return dit.proj_out(out_hidden)

    def forward(
        self,
        latents: torch.Tensor,
        ref_latents: torch.Tensor,
        ref_grid: torch.Tensor,
        has_ref: torch.Tensor,
        cond_prompt_embeds: torch.Tensor,
        cond_text_length: torch.Tensor,
        uncond_prompt_embeds: torch.Tensor,
        uncond_text_length: torch.Tensor,
        step_index: torch.Tensor,
        total_steps: torch.Tensor,
        width: torch.Tensor,
        height: torch.Tensor,
        true_cfg_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Run one True-CFG + norm-rescaled FlowMatch Euler denoising step in FP32."""
        sigma_curr, sigma_next = self._compute_sigmas(step_index, total_steps)
        timestep = sigma_curr.reshape(1)  # QwenImageTransformer2DModel expects t = sigma (timetep/1000).

        flat_ref_latents, ref_grids, num_refs = self._normalize_ref_inputs(ref_latents, ref_grid, has_ref)
        img_freqs, txt_freqs = self._build_rope_freqs(width, height, ref_grids, num_refs)
        slot_indices = torch.arange(self.max_images, dtype=torch.int64, device=latents.device)
        n_ref_acts = torch.where(
            slot_indices < num_refs,
            (ref_grids[:, 0].to(torch.int64) * ref_grids[:, 1].to(torch.int64)).clamp(0, self.max_ref_tokens),
            torch.zeros((self.max_images,), dtype=torch.int64, device=latents.device),
        )

        model_dtype = cond_prompt_embeds.dtype
        latent_input = torch.cat((latents.to(dtype=model_dtype), flat_ref_latents.to(dtype=model_dtype)), dim=1)

        cond_pred = self._run_transformer_single(
            latent_input, cond_prompt_embeds, cond_text_length, n_ref_acts, timestep, img_freqs, txt_freqs
        )
        uncond_pred = self._run_transformer_single(
            latent_input, uncond_prompt_embeds, uncond_text_length, n_ref_acts, timestep, img_freqs, txt_freqs
        )

        cfg = true_cfg_scale.to(torch.float32).reshape(1, 1, 1)
        cond_f32 = cond_pred.to(torch.float32)
        uncond_f32 = uncond_pred.to(torch.float32)
        comb = uncond_f32 + cfg * (cond_f32 - uncond_f32)
        cond_norm = torch.linalg.vector_norm(cond_f32, dim=-1, keepdim=True)
        comb_norm = torch.linalg.vector_norm(comb, dim=-1, keepdim=True).clamp_min(1e-6)
        guided = comb * (cond_norm / comb_norm)
        noise_pred = torch.where(cfg > 1.0, guided, cond_f32)

        dt = (sigma_next - sigma_curr).reshape(1, 1, 1)
        return (latents.to(torch.float32) + dt * noise_pred).contiguous()


class QwenEditDecoder(nn.Module):
    """CUDA-graph-safe stateless single-frame `AutoencoderKLQwenImage` decoder to `uint8[B, H, W, 3]`."""

    def __init__(
        self,
        vae: AutoencoderKLQwenImage,
        *,
        width: int,
        height: int,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.width = int(width)
        self.height = int(height)
        self.latent_channels = int(vae.config.z_dim)
        device = next(vae.parameters()).device
        dtype = next(vae.parameters()).dtype
        mean_vals = getattr(vae.config, "latents_mean", None) or [0.0] * self.latent_channels
        std_vals = getattr(vae.config, "latents_std", None) or [1.0] * self.latent_channels
        self.register_buffer(
            "latents_mean",
            torch.tensor(mean_vals, dtype=dtype, device=device).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(std_vals, dtype=dtype, device=device).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed `(B, H_lat*W_lat, 64)` latents into contiguous `uint8[B, H, W, 3]` RGB."""
        unpacked = unpack_qwen_latents(latents, height=self.height, width=self.width)
        denorm = unpacked.to(dtype=self.latents_mean.dtype) * self.latents_std + self.latents_mean
        decoded = self.vae.decode(denorm, return_dict=False)[0][:, :, 0, :, :]  # [B, 3, H, W]
        return unit_range_rgb_to_uint8_hwc(decoded)
