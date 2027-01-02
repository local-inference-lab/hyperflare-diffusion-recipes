# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and DECODE modules for MiniMax-H3-Image.

Wraps upstream `transformers` (`Qwen3VLForConditionalGeneration`) and `diffusers>=0.43.0`
(`MiniMaxH3ImageTransformer2DModel`, `AutoencoderKLMiniMaxH3Image`) with static shapes
and zero host-device synchronization across text-to-image and multi-reference editing:

- `MiniMaxH3ImageVisionInputs`, `MiniMaxH3ImageVisionState`,
  `MiniMaxH3ImageVisionEncoder`, `PreparedMiniMaxH3ImageVisionGeneration` (`VISION`):
  runs `Cosmos3VisionEncoder` directly on Helios `ImageLayoutKind::Qwen` patches for
  the Qwen3-VL ViT branch (`[merged, ds0, ds1, ds2]`), and independently unpatches and
  resamples onto the closest aspect-matched `REF_VAE_CANVASES` bucket for 4-D FP32
  `AutoencoderKLMiniMaxH3Image.encode` with deterministic posterior sampling, FP16
  rounding, and latent normalization.
- `MiniMaxH3ImageTextEncoder` (`ENCODE`): truncates `Qwen3VLForConditionalGeneration`
  to the first 50 pre-final-norm text decoder layers; preserves standalone `forward()`
  for raw layer-50 parity tests and adds `encode_and_refine()` with 3-D mRoPE,
  deepstack visual injection, causal `varlen_attn_out`, hoisted `context_embedder` +
  2-layer `token_refiner` (bidirectional `varlen_attn_out` masking padded keys), and
  per-row MiniMax-H3 modality tags (`0` on vision tokens, `1` on text tokens).
- `MiniMaxH3ImageDenoiser` (`DENOISE`): wraps `MiniMaxH3ImageTransformer2DModel` with
  stacked FP32 PDD output heads indexed by device `step_index`, fixed 6-step velocity-
  form Euler updates, and FlashInfer MXFP8 shared-activation helpers. Preserves
  standalone `forward()` (including masked padded prompt keys in `token_refiner`,
  matching PR #22) and adds `predict_velocity_refined()` / `forward_refined()` for
  compact contiguous `[target | active_text | active_refs]` multi-reference denoising.
- `MiniMaxH3ImageDecoder` (`DECODE`): wraps `AutoencoderKLMiniMaxH3Image`'s tiled
  decoder path with `latents_mean`/`latents_std` denormalization and ImageNet RGB
  truncation to contiguous `uint8` HWC pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3ImageTransformer2DModel,
    _apply_rotary_emb,
)
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    _frame_position_grid,
    patchify_video_latents,
)
from ignition.preparation.rebuild_manifest import declare_module_buffers
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    Cosmos3VisionEncoder,
    Cosmos3VisionMetadata,
)
from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    FixedSigmaSchedule,
    imagenet_rgb_to_uint8_hwc,
    minimax_h3_image_sigmas,
)
from hyperflare_diffusion_recipes.components.mxfp8 import FlashInferMXFP8Linear
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    CANVAS_MULTIPLE,
    MAX_INPUT_TOKENS,
    MAX_REF_PATCHES,
    MINIMAX_H3_IMAGE_TAG,
    MINIMAX_H3_TEXT_TAG,
    PATCH_SIZE,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VISION_END_TOKEN_ID,
    QWEN_VISION_START_TOKEN_ID,
    REF_VAE_CANVASES,
    REFERENCE_NOISE_AUG,
    TEXT_ENCODER_LAYER,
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
_REF_ENCODE_SEED = 42


def patchify_minimax_image_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Pack `(B, C, H_lat, W_lat)` latents into `(B, num_patches, C * pH * pW)` rows."""
    if latents.ndim != 4:
        raise ValueError(f"expected 4-D latents (B, C, H, W), got {tuple(latents.shape)}")
    batch_size = latents.shape[0]
    packed = patchify_video_latents(latents.unsqueeze(2), patch_size)
    return packed.reshape(batch_size, -1, packed.shape[-1]).contiguous()


def unpatchify_minimax_image_latents(
    packed_latents: torch.Tensor,
    *,
    latent_height: int,
    latent_width: int,
    latent_channels: int = 24,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Unpack `(B, num_patches, patch_dim)` rows back to `(B, C, H_lat, W_lat)`."""
    if packed_latents.ndim != 3:
        raise ValueError(f"expected 3-D packed latents (B, N, D), got {tuple(packed_latents.shape)}")
    _, patch_h, patch_w = patch_size
    if latent_height % patch_h or latent_width % patch_w:
        raise ValueError(
            f"latent size ({latent_height}, {latent_width}) must be divisible by patch {(patch_h, patch_w)}"
        )
    batch_size = packed_latents.shape[0]
    grid_h = latent_height // patch_h
    grid_w = latent_width // patch_w
    rows = packed_latents.reshape(batch_size, grid_h, grid_w, latent_channels, patch_h, patch_w)
    rows = rows.permute(0, 3, 1, 4, 2, 5)
    return rows.reshape(batch_size, latent_channels, latent_height, latent_width).contiguous()


def _project_qkv_shared(
    x: torch.Tensor,
    to_q: nn.Module,
    to_k: nn.Module,
    to_v: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `(to_q, to_k, to_v)` sharing one `flashinfer.mxfp8_quantize` when all three are MXFP8."""
    if (
        x.is_cuda
        and isinstance(to_q, FlashInferMXFP8Linear)
        and isinstance(to_k, FlashInferMXFP8Linear)
        and isinstance(to_v, FlashInferMXFP8Linear)
    ):
        import flashinfer

        orig_dtype = x.dtype
        leading_shape = tuple(x.shape[:-1])
        rows = x.numel() // to_q.in_features
        x_2d = x.reshape(rows, to_q.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x_2d = x_2d.contiguous()
        a_fp8, a_sf = flashinfer.mxfp8_quantize(x_2d, is_sf_swizzled_layout=True)
        return (
            to_q.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype),
            to_k.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype),
            to_v.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype),
        )
    return to_q(x), to_k(x), to_v(x)


def _project_gate_up_shared(
    x: torch.Tensor,
    gate_proj: nn.Module,
    up_proj: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `(gate_proj, up_proj)` sharing one `flashinfer.mxfp8_quantize` when both are MXFP8."""
    if (
        x.is_cuda
        and isinstance(gate_proj, FlashInferMXFP8Linear)
        and isinstance(up_proj, FlashInferMXFP8Linear)
    ):
        import flashinfer

        orig_dtype = x.dtype
        leading_shape = tuple(x.shape[:-1])
        rows = x.numel() // gate_proj.in_features
        x_2d = x.reshape(rows, gate_proj.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x_2d = x_2d.contiguous()
        a_fp8, a_sf = flashinfer.mxfp8_quantize(x_2d, is_sf_swizzled_layout=True)
        return (
            gate_proj.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype),
            up_proj.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype),
        )
    return gate_proj(x), up_proj(x)


def _run_swiglu_ff(ff: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Execute Diffusers `FeedForward(activation_fn='swiglu')` matching `SwiGLU.forward`."""
    proj = ff.net[0].proj
    out_proj = ff.net[2]
    projected = proj(hidden_states)
    value, gate = projected.chunk(2, dim=-1)
    return out_proj(value * F.silu(gate))


@dataclass(frozen=True)
class MiniMaxH3ImageVisionInputs:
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
    ) -> MiniMaxH3ImageVisionInputs:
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
class MiniMaxH3ImageVisionState:
    """Recipe-private device storage for per-slot multi-image Qwen3-VL ViT + VAE reference encodings."""

    feature_slots: int
    request_slots: int
    max_images: int
    generation: torch.Tensor        # int64[request_slots]
    count: torch.Tensor             # int32[request_slots]
    feature_slot: torch.Tensor      # int32[1]
    vit_features: torch.Tensor      # bf16[feature_slots, max_images, max_vit_tokens, packed_vit_width]
    ref_latents: torch.Tensor       # float32[feature_slots, max_images, max_ref_patches, patch_dim]
    ref_grid: torch.Tensor          # int32[feature_slots, max_images, 2] (lat_h, lat_w)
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
        max_vit_tokens: int = 1024,
        packed_vit_width: int = 4 * 5120,
        max_ref_patches: int = MAX_REF_PATCHES,
        patch_dim: int = 96,
        vit_dtype: torch.dtype = torch.bfloat16,
    ) -> MiniMaxH3ImageVisionState:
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
                dtype=vit_dtype,
                device=device,
            ),
            ref_latents=torch.zeros(
                (feature_slots, max_images, max_ref_patches, patch_dim),
                dtype=torch.float32,
                device=device,
            ),
            ref_grid=torch.zeros((feature_slots, max_images, 2), dtype=torch.int32, device=device),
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
        self.ref_latents.zero_()
        self.ref_grid.zero_()
        self.raw_features.zero_()
        self.image_count.zero_()
        self.fslot_generation.zero_()
        self.fslot_owner.fill_(-1)

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.vit_features,
            self.ref_latents,
            self.ref_grid,
            self.raw_features,
            self.image_count,
            self.fslot_generation,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.feature_slot,
            self.ref_grid,
            self.raw_features,
            self.image_count,
            self.fslot_generation,
            self.fslot_owner,
        )


class MiniMaxH3ImageVisionEncoder(nn.Module):
    """Dual-branch CUDA-graph-safe encoder: Qwen3-VL ViT + aspect-matched 4-D Image VAE.

    The ViT branch executes `Cosmos3VisionEncoder` directly on Helios's uploaded patches.
    The VAE branch unpatches RGB pixels, selects the closest `ref_vae_canvases` bucket,
    runs ImageNet-normalized 4-D `AutoencoderKLMiniMaxH3Image.encode`, samples with
    deterministic seed-42 noise, rounds `float16 -> float32`, normalizes by
    `(latents_mean, latents_std)`, and packs `(1, 2, 2)` patches.
    """

    def __init__(
        self,
        vision_model: nn.Module,
        vae: AutoencoderKLMiniMaxH3Image,
        *,
        patch_capacity: int,
        max_vit_tokens: int = 1024,
        ref_vae_canvases: tuple[tuple[int, int], ...] = REF_VAE_CANVASES,
        max_ref_patches: int = MAX_REF_PATCHES,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        encode_seed: int = _REF_ENCODE_SEED,
        pixel_mean: tuple[float, float, float] = IMAGENET_PIXEL_MEAN,
        pixel_std: tuple[float, float, float] = IMAGENET_PIXEL_STD,
    ) -> None:
        super().__init__()
        if not ref_vae_canvases:
            raise ValueError("MiniMaxH3ImageVisionEncoder requires at least one ref_vae_canvas")
        self.patch_capacity = int(patch_capacity)
        self.max_vit_tokens = int(max_vit_tokens)
        self.ref_vae_canvases = tuple((int(w), int(h)) for w, h in ref_vae_canvases)
        self.max_ref_patches = int(max_ref_patches)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.spatial_compression = int(vae.spatial_compression_ratio)
        self.latent_channels = int(vae.config.latent_channels)
        self.patch_dim = self.latent_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.vit_encoder = Cosmos3VisionEncoder(vision_model, patch_capacity=self.patch_capacity)
        self.vae_encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.packed_vit_width = self.vit_encoder.packed_feature_width
        self.patches_per_feature = self.vit_encoder.patches_per_feature
        self.num_position_embeddings = self.vit_encoder.num_position_embeddings

        device = next(vae.encoder.parameters()).device
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32, device=device).view(
                1, self.latent_channels, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "latents_inv_std",
            (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32, device=device)).view(
                1, self.latent_channels, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor(pixel_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_inv_std",
            (1.0 / torch.tensor(pixel_std, dtype=torch.float32, device=device)).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "canvas_log_aspects",
            torch.tensor(
                [math.log(float(w) / float(h)) for w, h in self.ref_vae_canvases],
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "ref_grid_table",
            torch.tensor(
                [[h // self.spatial_compression, w // self.spatial_compression] for w, h in self.ref_vae_canvases],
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

        for idx, (w, h) in enumerate(self.ref_vae_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"canvas_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"canvas_gx_{idx}", gx.view(1, 1, w), persistent=False)
            lat_h = h // self.spatial_compression
            lat_w = w // self.spatial_compression
            gen = torch.Generator(device="cpu").manual_seed(int(encode_seed))
            noise_cpu = torch.randn((1, self.latent_channels, lat_h, lat_w), generator=gen, dtype=torch.float32)
            self.register_buffer(f"encode_noise_{idx}", noise_cpu.to(device=device), persistent=False)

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

    def _encode_vae_canvas(self, img_m11: torch.Tensor, canvas_idx: int) -> torch.Tensor:
        """Encode `[1, 3, H, W]` in `[-1, 1]` through 4-D `AutoencoderKLMiniMaxH3Image.encoder`."""
        img_01 = (img_m11.to(torch.float32) * 0.5 + 0.5).clamp(0.0, 1.0)
        img_norm = (img_01 - self.imagenet_mean) * self.imagenet_inv_std
        enc_dtype = next(self.vae_encoder.parameters()).dtype
        h = self.vae_encoder(img_norm[:, :, None].to(dtype=enc_dtype))
        qc_dtype = self.quant_conv.weight.dtype
        moments = self.quant_conv(h.to(dtype=qc_dtype))[:, :, -1].to(torch.float32)
        mean, logvar = moments.chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
        fixed_noise = getattr(self, f"encode_noise_{canvas_idx}")
        sampled = mean + std * fixed_noise
        # Reproduce MiniMaxH3ImageEditVaeEncoderStep's FP16 rounding before normalization.
        rounded = sampled.to(torch.float16).to(torch.float32)
        normalized = (rounded - self.latents_mean) * self.latents_inv_std
        packed = patchify_minimax_image_latents(normalized, self.patch_size).squeeze(0)
        n_tok = int(packed.shape[0])
        if n_tok < self.max_ref_patches:
            pad = torch.zeros(
                (self.max_ref_patches - n_tok, self.patch_dim),
                dtype=torch.float32,
                device=packed.device,
            )
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_patches].contiguous()

    def forward(
        self,
        pixels: torch.Tensor,
        metadata: Cosmos3VisionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one image into `(vit_features [max_vit, 4*5120], ref_latents [max_ref, 96], ref_grid [2])`."""
        vit_raw = self.vit_encoder(pixels, metadata)
        feat_cap = int(vit_raw.shape[0])
        if feat_cap < self.max_vit_tokens:
            pad = torch.zeros(
                (self.max_vit_tokens - feat_cap, self.packed_vit_width),
                dtype=vit_raw.dtype,
                device=vit_raw.device,
            )
            vit_out = torch.cat((vit_raw, pad), dim=0).contiguous()
        else:
            vit_out = vit_raw[: self.max_vit_tokens].contiguous()

        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, metadata.position_ids, metadata.num_patches)
        log_aspect = torch.log(act_w / act_h.clamp_min(1.0))
        best_idx = torch.argmin((self.canvas_log_aspects - log_aspect).abs()).reshape(1)

        selected_vae = torch.zeros((self.max_ref_patches, self.patch_dim), dtype=torch.float32, device=pixels.device)
        for idx in range(len(self.ref_vae_canvases)):
            is_sel = (best_idx == idx).view(1, 1)
            img_m11 = self._sample_active_region(
                canvas,
                act_h,
                act_w,
                getattr(self, f"canvas_gy_{idx}"),
                getattr(self, f"canvas_gx_{idx}"),
            )
            vae_lat = self._encode_vae_canvas(img_m11, idx)
            selected_vae = torch.where(is_sel, vae_lat, selected_vae)

        ref_grid = self.ref_grid_table.index_select(0, best_idx).squeeze(0)
        return vit_out, selected_vae, ref_grid


class PreparedMiniMaxH3ImageVisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout image patches, run dual ViT+VAE encoder, and publish slot state."""

    def __init__(
        self,
        encoder: MiniMaxH3ImageVisionEncoder,
        inputs: MiniMaxH3ImageVisionInputs,
        state: MiniMaxH3ImageVisionState,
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
        metadata = Cosmos3VisionMetadata(
            interpolation_indices=torch.where(safe_mask, indices, 0),
            interpolation_weights=torch.where(safe_mask, weights, 0.0),
            position_ids=torch.where(safe_mask, positions, 0),
            cu_seqlens=torch.where(valid, i.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        safe_pixels = torch.where(safe_mask, pixels, 0.0)

        vit_features, ref_latents, ref_grid = e(safe_pixels, metadata)
        finite = torch.isfinite(vit_features).all() & torch.isfinite(ref_latents).all()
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
        s.ref_latents.copy_(
            torch.where(
                write_mask_2d[:, :, None, None],
                ref_latents.view(1, 1, *ref_latents.shape),
                torch.where(clear_mask_2d[:, :, None, None], 0, s.ref_latents),
            )
        )
        s.ref_grid.copy_(
            torch.where(
                write_mask_2d[:, :, None],
                ref_grid.view(1, 1, 2),
                torch.where(clear_mask_2d[:, :, None], 0, s.ref_grid),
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


class MiniMaxH3ImageTextEncoder(nn.Module):
    """Truncated Qwen3-VL layer-50 encoder with optional hoisted `context_embedder` + `token_refiner`.

    MiniMax-H3-Image conditions on `Qwen3VLModel(..., output_hidden_states=True).hidden_states[50]`,
    the output of decoder layer index 49 before `language_model.norm`.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        *,
        output_layer: int = TEXT_ENCODER_LAYER,
        vision_start_token_id: int = QWEN_VISION_START_TOKEN_ID,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        vision_end_token_id: int = QWEN_VISION_END_TOKEN_ID,
        num_deepstack: int = 3,
    ) -> None:
        super().__init__()
        inner = getattr(text_encoder, "model", text_encoder)
        language_model = getattr(inner, "language_model", None)
        if language_model is None:
            raise TypeError(
                "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
            )
        loaded_layers = len(language_model.layers)
        total_layers = int(getattr(language_model.config, "num_hidden_layers", loaded_layers))
        if not (1 <= output_layer < total_layers and output_layer <= loaded_layers):
            raise ValueError(
                f"output_layer must satisfy 1 <= output_layer < num_hidden_layers ({total_layers}) "
                f"and <= loaded layers ({loaded_layers}) so the extracted hidden state is pre-final-norm; "
                f"got {output_layer}"
            )
        self.output_layer = int(output_layer)
        self.hidden_size = int(language_model.config.hidden_size)
        self.num_attention_heads = int(language_model.config.num_attention_heads)
        self.num_key_value_heads = int(language_model.config.num_key_value_heads)
        self.head_dim = int(language_model.config.head_dim)
        self.num_deepstack = int(num_deepstack)
        self.vision_start_token_id = int(vision_start_token_id)
        self.image_token_id = int(image_token_id)
        self.vision_end_token_id = int(vision_end_token_id)

        self.embed_tokens = language_model.embed_tokens
        self.rotary_emb = language_model.rotary_emb
        self.layers = nn.ModuleList(list(language_model.layers[:output_layer]))

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        subfolder: str = "text_encoder",
        dtype: torch.dtype = torch.bfloat16,
        output_layer: int = TEXT_ENCODER_LAYER,
        device: torch.device | str | None = None,
    ) -> MiniMaxH3ImageTextEncoder:
        from transformers import Qwen3VLForConditionalGeneration

        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(full_model, output_layer=output_layer)
        del full_model
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, T)` verbatim token IDs into pre-final-norm `(B, T, hidden_size)` states."""
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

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

    def _run_qwen3vl_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        cpu_attn_mask: torch.Tensor | None,
        live_mask: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = int(hidden_states.shape[1])
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        attn = layer.self_attn
        q_raw, k_raw, v_raw = _project_qkv_shared(normed, attn.q_proj, attn.k_proj, attn.v_proj)
        q = attn.q_norm(q_raw.view(1, seq_len, self.num_attention_heads, self.head_dim)).transpose(1, 2)
        k = attn.k_norm(k_raw.view(1, seq_len, self.num_key_value_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(1, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        enable_gqa = self.num_attention_heads != self.num_key_value_heads
        if cu_seqlens is not None:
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
            attn_flat = attn_out.reshape(1, seq_len, self.num_attention_heads * self.head_dim)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=cpu_attn_mask, is_causal=False, enable_gqa=enable_gqa
            )
            attn_out = torch.where(live_mask.view(1, 1, seq_len, 1), attn_out, 0)
            attn_flat = attn_out.transpose(1, 2).reshape(
                1, seq_len, self.num_attention_heads * self.head_dim
            ).contiguous()

        hidden_states = residual + attn.o_proj(attn_flat)
        residual = hidden_states
        normed_mlp = layer.post_attention_layernorm(hidden_states)
        gate, up = _project_gate_up_shared(normed_mlp, layer.mlp.gate_proj, layer.mlp.up_proj)
        mlp_out = layer.mlp.down_proj(layer.mlp.act_fn(gate) * up)
        return residual + mlp_out

    def _run_refiner_block(
        self,
        block: nn.Module,
        hidden_states: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        cpu_attn_mask: torch.Tensor | None,
        live_mask: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = int(hidden_states.shape[1])
        residual = hidden_states
        normed = block.norm1(hidden_states)
        attn = block.attn
        q_raw, k_raw, v_raw = _project_qkv_shared(normed, attn.to_q, attn.to_k, attn.to_v)
        q = attn.norm_q(q_raw.unflatten(-1, (-1, attn.head_dim)))
        k = attn.norm_k(k_raw.unflatten(-1, (-1, attn.head_dim)))
        v = v_raw.unflatten(-1, (-1, attn.head_dim))

        if cu_seqlens is not None:
            from torch.nn.attention.varlen import varlen_attn_out

            q3 = q.squeeze(0).contiguous()
            k3 = k.squeeze(0).contiguous()
            v3 = v.squeeze(0).contiguous()
            attn_out = torch.zeros_like(q3)
            varlen_attn_out(attn_out, q3, k3, v3, cu_seqlens, cu_seqlens, seq_len, seq_len)
            attn_flat = attn_out.reshape(1, seq_len, -1)
        else:
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=cpu_attn_mask, is_causal=False
            )
            attn_out = torch.where(live_mask.view(1, 1, seq_len, 1), attn_out, 0)
            attn_flat = attn_out.transpose(1, 2).reshape(1, seq_len, -1).contiguous()

        hidden_states = residual + attn.to_out[0](attn_flat)
        return hidden_states + _run_swiglu_ff(block.ff, block.norm2(hidden_states))

    def encode_and_refine(
        self,
        input_ids: torch.Tensor,
        query_length: torch.Tensor,
        *,
        transformer: MiniMaxH3ImageTransformer2DModel,
        prefill_positions: torch.Tensor | None = None,
        vision_token_indices: torch.Tensor | None = None,
        vit_features: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
        raw_features: torch.Tensor | None = None,
        max_vit_tokens: int = 1024,
        max_cond_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode text+vision through Qwen3-VL layer 50 + hoisted `context_embedder` and `token_refiner`.

        `vit_features` may be flat `[F_total, (1+D)*H]` or per-image `[max_images, max_vit_tokens, (1+D)*H]`.
        Returns `(refined [1, T_out, hidden], tags [1, T_out], live_len [1, 1])`.
        """
        if input_ids.ndim == 2:
            input_ids = input_ids.squeeze(0)
        seq_len = int(input_ids.shape[0])
        out_len = seq_len if max_cond_tokens is None else int(max_cond_tokens)
        device = input_ids.device

        pos_arange = torch.arange(seq_len, dtype=torch.int64, device=device)
        live_len = query_length.to(device=device, dtype=torch.int64).reshape(1).clamp(1, seq_len)
        live_mask = pos_arange < live_len
        safe_ids = torch.where(live_mask, input_ids.to(torch.int64).clamp_min(0), 0)
        hidden_states = self.embed_tokens(safe_ids).unsqueeze(0)

        has_ref_bool = (
            has_ref_image.to(device=device, dtype=torch.bool).reshape(1)
            if has_ref_image is not None
            else torch.zeros((1,), dtype=torch.bool, device=device)
        )
        vis_valid: torch.Tensor | None = None
        packed_vis: torch.Tensor | None = None
        if vit_features is not None and vision_token_indices is not None:
            vis_idx = vision_token_indices[:seq_len].to(device=device, dtype=torch.int64)
            if vit_features.ndim == 3:
                # Map cumulative Helios feature index -> per-image flat slot (m * max_vit_tokens + local).
                max_imgs = int(vit_features.shape[0])
                flat_vit = vit_features.reshape(max_imgs * max_vit_tokens, vit_features.shape[-1])
                if raw_features is not None:
                    mapped_idx = torch.zeros_like(vis_idx)
                    cum = torch.zeros((), dtype=torch.int64, device=device)
                    for m in range(max_imgs):
                        fm = raw_features[m].to(torch.int64).clamp_min(0)
                        in_m = (vis_idx >= cum) & (vis_idx < cum + fm)
                        local_m = (vis_idx - cum).clamp(0, max_vit_tokens - 1)
                        mapped_idx = torch.where(in_m, m * max_vit_tokens + local_m, mapped_idx)
                        cum = cum + fm
                    vis_valid = has_ref_bool & live_mask & (vis_idx >= 0) & (vis_idx < cum)
                    safe_vis_idx = torch.where(vis_valid, mapped_idx, 0)
                else:
                    feat_cap = int(flat_vit.shape[0])
                    vis_valid = has_ref_bool & live_mask & (vis_idx >= 0) & (vis_idx < feat_cap)
                    safe_vis_idx = vis_idx.clamp(0, max(0, feat_cap - 1))
            else:
                flat_vit = vit_features
                feat_cap = int(flat_vit.shape[0])
                vis_valid = has_ref_bool & live_mask & (vis_idx >= 0) & (vis_idx < feat_cap)
                safe_vis_idx = vis_idx.clamp(0, max(0, feat_cap - 1))

            packed_vis = flat_vit.index_select(0, safe_vis_idx).view(
                seq_len, 1 + self.num_deepstack, self.hidden_size
            )
            hidden_states = torch.where(
                vis_valid.view(1, seq_len, 1),
                packed_vis[:, 0, :].unsqueeze(0).to(hidden_states.dtype),
                hidden_states,
            )

        if prefill_positions is not None:
            pos_3d = prefill_positions[:seq_len].to(device=device, dtype=torch.int64).clamp_min(0)
            mrope_pos = pos_3d.transpose(0, 1).unsqueeze(1).contiguous()
        else:
            mrope_pos = pos_arange.view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
        cos, sin = self.rotary_emb(hidden_states, mrope_pos)

        use_cuda_varlen = hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
        cu_seqlens: torch.Tensor | None = None
        cpu_causal_mask: torch.Tensor | None = None
        cpu_bidir_mask: torch.Tensor | None = None
        if use_cuda_varlen:
            cu_seqlens = torch.cat(
                (torch.zeros((1,), dtype=torch.int32, device=device), live_len.to(torch.int32)), dim=0
            ).contiguous()
        else:
            eye = torch.eye(seq_len, dtype=torch.bool, device=device)
            tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
            cpu_causal_mask = ((live_mask[:, None] & live_mask[None, :] & tril) | eye).view(1, 1, seq_len, seq_len)
            cpu_bidir_mask = ((live_mask[:, None] & live_mask[None, :]) | eye).view(1, 1, seq_len, seq_len)

        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = self._run_qwen3vl_layer(
                decoder_layer,
                hidden_states,
                cos,
                sin,
                cu_seqlens=cu_seqlens,
                cpu_attn_mask=cpu_causal_mask,
                live_mask=live_mask,
            )
            if (
                vis_valid is not None
                and packed_vis is not None
                and layer_idx < self.num_deepstack
                and layer_idx + 1 < self.output_layer
            ):
                ds_slice = packed_vis[:, 1 + layer_idx, :].unsqueeze(0).to(hidden_states.dtype)
                hidden_states = hidden_states + torch.where(vis_valid.view(1, seq_len, 1), ds_slice, 0)

        hidden_states = torch.where(live_mask.view(1, seq_len, 1), hidden_states, 0)
        ctx_dtype = transformer.context_embedder.weight.dtype
        refined = transformer.context_embedder(hidden_states.to(ctx_dtype))
        refined = torch.where(live_mask.view(1, seq_len, 1), refined, 0)
        for ref_block in transformer.token_refiner.refiner_blocks:
            refined = self._run_refiner_block(
                ref_block,
                refined,
                cu_seqlens=cu_seqlens,
                cpu_attn_mask=cpu_bidir_mask,
                live_mask=live_mask,
            )
        refined = transformer.token_refiner.final_norm(refined)
        refined = torch.where(live_mask.view(1, seq_len, 1), refined, 0)

        is_vision_token = (
            has_ref_bool
            & live_mask
            & (
                (safe_ids == self.vision_start_token_id)
                | (safe_ids == self.image_token_id)
                | (safe_ids == self.vision_end_token_id)
            )
        )
        tags = torch.where(
            is_vision_token,
            torch.full((seq_len,), MINIMAX_H3_IMAGE_TAG, dtype=torch.int32, device=device),
            torch.full((seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.int32, device=device),
        ).unsqueeze(0)

        if out_len > seq_len:
            pad_len = out_len - seq_len
            refined = F.pad(refined, (0, 0, 0, pad_len)).contiguous()
            tags = F.pad(tags, (0, pad_len), value=MINIMAX_H3_TEXT_TAG).contiguous()
        else:
            refined = refined.contiguous()
            tags = tags.contiguous()

        return refined, tags, live_len.to(torch.int32).reshape(1, 1)


class MiniMaxH3ImageDenoiser(nn.Module):
    """Single-step CUDA-graph-safe MiniMax-H3-Image denoiser with stacked PDD heads.

    Supports:
    - Standalone T2I `forward()` (including masked padded prompt keys in `token_refiner`).
    - Unified T2I + multi-reference edit `forward_refined()` consuming hoisted refined
      text embeddings, modality tags, and up to `max_images` reference latent sets held
      at `reference_noise_aug = 0.999`.
    """

    def __init__(
        self,
        transformer: MiniMaxH3ImageTransformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        ref_vae_canvases: tuple[tuple[int, int], ...] = REF_VAE_CANVASES,
        max_ref_patches: int = MAX_REF_PATCHES,
        max_images: int = VISION_MAX_IMAGES,
        reference_noise_aug: float = REFERENCE_NOISE_AUG,
        sample_sigmas: tuple[float, ...] = MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
        spatial_compression_ratio: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        patch_size = tuple(transformer.config.patch_size)
        multiple = spatial_compression_ratio * patch_size[2]
        if text_seq_len <= 0:
            raise ValueError(f"text_seq_len must be positive, got {text_seq_len}")
        if len(transformer.pdd_proj_out) != len(sample_sigmas) - 1:
            raise ValueError(
                f"transformer has {len(transformer.pdd_proj_out)} PDD heads, "
                f"expected {len(sample_sigmas) - 1} for sample_sigmas"
            )

        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        for res_w, res_h in canvas_list:
            if res_w % multiple or res_h % multiple:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {multiple}")

        self.transformer = transformer
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.resolutions = canvas_list
        self.text_seq_len = int(text_seq_len)
        self.max_images = int(max_images)
        self.max_ref_patches = int(max_ref_patches)
        self.reference_noise_aug = float(reference_noise_aug)
        self.patch_size = patch_size
        self.hidden_size = int(transformer.config.hidden_size)
        self.latent_height = self.height // spatial_compression_ratio
        self.latent_width = self.width // spatial_compression_ratio
        self.num_image_tokens = (self.latent_height // patch_size[1]) * (self.latent_width // patch_size[2])
        self.sequence_length = self.text_seq_len + self.num_image_tokens
        self.edit_sequence_length = (
            self.num_image_tokens + self.text_seq_len + self.max_images * self.max_ref_patches
        )

        sigmas, timesteps = minimax_h3_image_sigmas(sample_sigmas)
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

        pdd_weights = torch.stack([head.weight.detach() for head in transformer.pdd_proj_out], dim=0).contiguous()
        pdd_biases = torch.stack([head.bias.detach() for head in transformer.pdd_proj_out], dim=0).contiguous()
        self.register_buffer("pdd_weights", pdd_weights, persistent=False)
        self.register_buffer("pdd_biases", pdd_biases, persistent=False)

        # Target canvas spatial rotary grids (sharing `num_image_tokens`).
        pos_tables: list[torch.Tensor] = []
        target_hw_tables: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            lat_h = res_h // spatial_compression_ratio
            lat_w = res_w // spatial_compression_ratio
            patch_count = (lat_h // patch_size[1]) * (lat_w // patch_size[2])
            if patch_count != self.num_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {patch_count} patches, expected {self.num_image_tokens}"
                )
            frame_grid, _ = _frame_position_grid(lat_h, lat_w, patch_size[1], patch_size[2])
            pos = torch.zeros((self.sequence_length, 3), dtype=torch.float32)
            pos[: self.text_seq_len, 0] = torch.arange(self.text_seq_len, dtype=torch.float32)
            pos[self.text_seq_len :, 0] = float(self.text_seq_len)
            pos[self.text_seq_len :, 1:] = frame_grid.to(torch.float32)
            pos_tables.append(pos)
            target_hw_tables.append(frame_grid.to(torch.float32))

        # Reference canvas spatial rotary grids indexed by `ref_grid` (lat_h, lat_w).
        ref_hw_tables: list[torch.Tensor] = []
        ref_grid_dims: list[list[int]] = []
        ref_patch_counts: list[int] = []
        for rw, rh in ref_vae_canvases:
            lat_h = rh // spatial_compression_ratio
            lat_w = rw // spatial_compression_ratio
            pc = (lat_h // patch_size[1]) * (lat_w // patch_size[2])
            if pc > self.max_ref_patches:
                raise ValueError(f"ref canvas {rw}x{rh} has {pc} patches > max_ref_patches={self.max_ref_patches}")
            fg, _ = _frame_position_grid(lat_h, lat_w, patch_size[1], patch_size[2])
            padded_fg = torch.zeros((self.max_ref_patches, 2), dtype=torch.float32)
            padded_fg[:pc] = fg.to(torch.float32)
            ref_hw_tables.append(padded_fg)
            ref_grid_dims.append([lat_h, lat_w])
            ref_patch_counts.append(pc)

        text_indices = torch.arange(self.text_seq_len, dtype=torch.long)
        image_indices = torch.arange(self.text_seq_len, self.sequence_length, dtype=torch.long)
        token_tags = torch.empty((self.sequence_length,), dtype=torch.long)
        token_tags[text_indices] = MINIMAX_H3_TEXT_TAG
        token_tags[image_indices] = MINIMAX_H3_IMAGE_TAG
        timestep_indices = torch.zeros((self.sequence_length,), dtype=torch.long)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        self.register_buffer("base_position_ids", pos_tables[0], persistent=False)
        self.register_buffer("position_ids_table", torch.stack(pos_tables, dim=0).contiguous(), persistent=False)
        self.register_buffer("target_hw_table", torch.stack(target_hw_tables, dim=0).contiguous(), persistent=False)
        self.register_buffer("ref_hw_table", torch.stack(ref_hw_tables, dim=0).contiguous(), persistent=False)
        self.register_buffer("ref_grid_dims", torch.tensor(ref_grid_dims, dtype=torch.int32), persistent=False)
        self.register_buffer("ref_patch_counts", torch.tensor(ref_patch_counts, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer("text_indices", text_indices, persistent=False)
        self.register_buffer("image_indices", image_indices, persistent=False)
        self.register_buffer("timestep_indices", timestep_indices, persistent=False)
        self.register_buffer("adaln_indices", adaln_indices, persistent=False)
        self.register_buffer(
            "edit_arange", torch.arange(self.edit_sequence_length, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "zero_i32", torch.zeros((1,), dtype=torch.int32), persistent=False
        )
        # Match MiniMaxH3ImageEditPrepareLatentsStep float32 tensor rounding of 0.999.
        self.register_buffer(
            "ref_noise_aug_t", torch.tensor([self.reference_noise_aug], dtype=torch.float32), persistent=False
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        subfolder: str = "transformer_diffusers",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> MiniMaxH3ImageDenoiser:
        transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
            snapshot, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(transformer, width=width, height=height, text_seq_len=text_seq_len)
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def _select_res_index(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        device = self.resolution_widths.device
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return torch.zeros((1,), dtype=torch.int64, device=device)
        w = image_width.to(device=device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        return matches.to(torch.int32).argmax(dim=0, keepdim=True).to(torch.int64)

    def _select_position_ids(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return self.base_position_ids
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        selected = self.base_position_ids
        for idx in range(1, len(self.resolutions)):
            selected = torch.where(matches[idx], self.position_ids_table[idx], selected)
        return selected

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one standalone T2I transformer forward pass for `step_index` (PR #22 masked refiner)."""
        if latents.ndim != 3 or latents.shape[1] != self.num_image_tokens:
            raise ValueError(
                f"expected packed latents of shape (B, {self.num_image_tokens}, patch_dim), got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(
                f"expected prompt_embeds of shape (B, {self.text_seq_len}, text_dim), got {tuple(prompt_embeds.shape)}"
            )

        idx = (
            torch.full((1,), step_index, dtype=torch.long, device=self.pdd_weights.device)
            if isinstance(step_index, int)
            else step_index.to(device=self.pdd_weights.device, dtype=torch.long).reshape(1)
        )
        timestep = self.schedule.timestep_at(idx)

        position_ids = self._select_position_ids(image_width, image_height)
        attention_mask = None
        if text_length is not None:
            live_len = text_length.to(device=position_ids.device, dtype=torch.long).reshape(1)
            img_time = live_len.to(torch.float32).expand(self.num_image_tokens)
            pos_t = torch.cat((position_ids[: self.text_seq_len, 0], img_time), dim=0)
            position_ids = torch.stack((pos_t, position_ids[:, 1], position_ids[:, 2]), dim=-1)
            text_valid = self.text_indices < live_len
            valid_keys = torch.cat(
                (text_valid, torch.ones((self.num_image_tokens,), dtype=torch.bool, device=position_ids.device)),
                dim=0,
            )
            attention_mask = valid_keys.view(1, 1, 1, self.sequence_length)

        rotary_emb = self.transformer.rope(position_ids)

        proj_in_dtype = self.transformer.proj_in.weight.dtype
        context_dtype = self.transformer.context_embedder.weight.dtype
        image_embeds = self.transformer.proj_in(latents.to(proj_in_dtype))
        text_embeds = self.transformer.context_embedder(prompt_embeds.to(context_dtype))
        refiner = self.transformer.token_refiner
        if attention_mask is None:
            text_embeds = refiner(text_embeds)
        else:
            # Diffusers refines unpadded prompts; mask padded text keys explicitly.
            text_mask = attention_mask[..., : self.text_seq_len]
            for block in refiner.refiner_blocks:
                text_embeds = text_embeds + block.attn(block.norm1(text_embeds), attention_mask=text_mask)
                text_embeds = text_embeds + block.ff(block.norm2(text_embeds))
            text_embeds = refiner.final_norm(text_embeds)

        hidden_states = torch.cat((text_embeds, image_embeds.to(text_embeds.dtype)), dim=1)

        time_dtype = self.transformer.time_embedder.linear_1.weight.dtype
        temb = self.transformer.time_proj(timestep)
        temb = self.transformer.time_embedder(temb.to(time_dtype))

        for block in self.transformer.transformer_blocks:
            hidden_states = block(hidden_states, temb, self.adaln_indices, rotary_emb, attention_mask)

        normed = self.transformer.norm_out(hidden_states, temb, self.timestep_indices)
        head_weight = self.pdd_weights.index_select(0, idx).squeeze(0)
        head_bias = self.pdd_biases.index_select(0, idx).squeeze(0)
        projected = F.linear(normed.to(head_weight.dtype), head_weight, head_bias)
        return projected.index_select(1, self.image_indices)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        return self.schedule.step(latents, velocity, step_index, out_dtype=torch.float32)

    def predict_velocity_refined(
        self,
        target_latents: torch.Tensor,
        refined_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        text_length: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        ref_noise: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one unified T2I / multi-reference edit step using hoisted refined embeddings.

        Packs active tokens contiguously as `[target_rows | active_text | active_ref_0..K-1]`
        so CUDA `varlen_attn_out` performs zero work on padded text or inactive reference rows.
        """
        device = target_latents.device
        tr = self.transformer
        idx = (
            torch.full((1,), step_index, dtype=torch.long, device=self.pdd_weights.device)
            if isinstance(step_index, int)
            else step_index.to(device=self.pdd_weights.device, dtype=torch.long).reshape(1)
        )
        t_step = self.schedule.timestep_at(idx).to(torch.float32).reshape(1)
        timestep = torch.cat((t_step, self.ref_noise_aug_t), dim=0)  # [t_step, 0.999]
        time_dtype = tr.time_embedder.linear_1.weight.dtype
        temb = tr.time_embedder(tr.time_proj(timestep).to(time_dtype))

        block_dtype = refined_embeds.dtype
        proj_in_dtype = tr.proj_in.weight.dtype
        res_idx = self._select_res_index(image_width, image_height)
        target_hw = self.target_hw_table.index_select(0, res_idx).squeeze(0)
        target_embeds = tr.proj_in(target_latents.to(proj_in_dtype)).squeeze(0).to(block_dtype)

        live_text = text_length.to(device=device, dtype=torch.int64).reshape(()).clamp(1, self.text_seq_len)
        num_refs = (
            ref_count.to(device=device, dtype=torch.int64).reshape(()).clamp(0, self.max_images)
            if ref_count is not None
            else torch.zeros((), dtype=torch.int64, device=device)
        )

        # Assemble contiguous `[target | active_text | active_ref_0..K-1]`.
        seq_len = self.edit_sequence_length
        sp = self.edit_arange
        hidden = torch.zeros((seq_len, self.hidden_size), dtype=block_dtype, device=device)
        pos_ids = torch.zeros((seq_len, 3), dtype=torch.float32, device=device)
        token_tags = torch.full((seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.int64, device=device)
        t_indices = torch.zeros((seq_len,), dtype=torch.int64, device=device)

        # 1. Target image rows at [0 : N_tgt].
        n_tgt = self.num_image_tokens
        in_tgt = sp < n_tgt
        tgt_local = sp.clamp(0, n_tgt - 1)
        hidden = torch.where(in_tgt[:, None], target_embeds.index_select(0, tgt_local), hidden)
        tgt_time = (live_text + num_refs).to(torch.float32)
        tgt_hw = target_hw.index_select(0, tgt_local)
        pos_ids = torch.where(
            in_tgt[:, None],
            torch.stack((tgt_time.expand(seq_len), tgt_hw[:, 0], tgt_hw[:, 1]), dim=-1),
            pos_ids,
        )
        token_tags = torch.where(in_tgt, torch.full_like(token_tags, MINIMAX_H3_IMAGE_TAG), token_tags)
        cursor = torch.full((), n_tgt, dtype=torch.int64, device=device)

        # 2. Active text rows at [N_tgt : N_tgt + live_text].
        in_txt = (sp >= cursor) & (sp < cursor + live_text)
        txt_local = (sp - cursor).clamp(0, self.text_seq_len - 1)
        txt_emb_2d = refined_embeds.squeeze(0)
        txt_tags_1d = text_token_tags.reshape(self.text_seq_len).to(device=device, dtype=torch.int64)
        hidden = torch.where(in_txt[:, None], txt_emb_2d.index_select(0, txt_local), hidden)
        txt_pos = torch.stack(
            (txt_local.to(torch.float32), torch.zeros_like(txt_local, dtype=torch.float32), torch.zeros_like(txt_local, dtype=torch.float32)),
            dim=-1,
        )
        pos_ids = torch.where(in_txt[:, None], txt_pos, pos_ids)
        token_tags = torch.where(in_txt, txt_tags_1d.index_select(0, txt_local), token_tags)
        cursor = cursor + live_text

        # 3. Active reference images at [cursor ...] (noised to t=0.999).
        if ref_latents is not None and ref_grids is not None:
            ref_lat_3d = ref_latents.squeeze(0) if ref_latents.ndim == 4 else ref_latents
            ref_grid_2d = ref_grids.squeeze(0) if ref_grids.ndim == 3 else ref_grids
            t_aug = self.ref_noise_aug_t[0]
            one_m_aug = 1.0 - t_aug
            for m in range(self.max_images):
                m_active = m < num_refs
                rg = ref_grid_2d[m].to(torch.int32)
                matches = (self.ref_grid_dims == rg.unsqueeze(0)).all(dim=-1)
                c_idx = matches.to(torch.int32).argmax(dim=0, keepdim=True).to(torch.int64)
                n_ref_m = torch.where(
                    m_active, self.ref_patch_counts.index_select(0, c_idx).squeeze(0), 0
                )
                ref_hw_m = self.ref_hw_table.index_select(0, c_idx).squeeze(0)

                r_clean = ref_lat_3d[m].to(torch.float32)
                if ref_noise is not None:
                    r_noise = ref_noise[m].to(torch.float32)
                    r_in = t_aug * r_clean + one_m_aug * r_noise
                else:
                    r_in = r_clean
                r_emb = tr.proj_in(r_in.to(proj_in_dtype)).to(block_dtype)

                in_ref = (sp >= cursor) & (sp < cursor + n_ref_m)
                r_local = (sp - cursor).clamp(0, self.max_ref_patches - 1)
                hidden = torch.where(in_ref[:, None], r_emb.index_select(0, r_local), hidden)
                r_time = (live_text + m).to(torch.float32)
                r_hw = ref_hw_m.index_select(0, r_local)
                pos_ids = torch.where(
                    in_ref[:, None],
                    torch.stack((r_time.expand(seq_len), r_hw[:, 0], r_hw[:, 1]), dim=-1),
                    pos_ids,
                )
                token_tags = torch.where(in_ref, torch.full_like(token_tags, MINIMAX_H3_IMAGE_TAG), token_tags)
                t_indices = torch.where(in_ref, torch.ones_like(t_indices), t_indices)
                cursor = cursor + n_ref_m

        active_len = cursor.reshape(1).clamp(1, seq_len)
        active_mask = sp < active_len
        adaln_indices = t_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        rotary_emb = tr.rope(pos_ids)
        hidden_states = torch.where(active_mask[:, None], hidden, 0).unsqueeze(0)

        use_cuda_varlen = hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
        cu_seqlens: torch.Tensor | None = None
        cpu_attn_mask: torch.Tensor | None = None
        if use_cuda_varlen:
            cu_seqlens = torch.cat((self.zero_i32, active_len.to(torch.int32)), dim=0).contiguous()
        else:
            eye = torch.eye(seq_len, dtype=torch.bool, device=device)
            cpu_attn_mask = ((active_mask[:, None] & active_mask[None, :]) | eye).view(1, 1, seq_len, seq_len)

        mask3 = active_mask.view(1, seq_len, 1)
        for block in tr.transformer_blocks:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(temb)
            residual = hidden_states
            norm_h = block.norm1(hidden_states)
            norm_h = norm_h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(
                0, adaln_indices
            )
            norm_h = torch.where(mask3, norm_h, 0)

            attn = block.attn
            q_raw, k_raw, v_raw = _project_qkv_shared(norm_h, attn.to_q, attn.to_k, attn.to_v)
            q = attn.norm_q(q_raw.unflatten(-1, (-1, attn.head_dim)))
            k = attn.norm_k(k_raw.unflatten(-1, (-1, attn.head_dim)))
            v = v_raw.unflatten(-1, (-1, attn.head_dim))
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)

            if use_cuda_varlen:
                from torch.nn.attention.varlen import varlen_attn_out

                q3 = q.squeeze(0).contiguous()
                k3 = k.squeeze(0).contiguous()
                v3 = v.squeeze(0).contiguous()
                attn_out = torch.zeros_like(q3)
                varlen_attn_out(attn_out, q3, k3, v3, cu_seqlens, cu_seqlens, seq_len, seq_len)
                attn_flat = attn_out.reshape(1, seq_len, -1).type_as(q)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=cpu_attn_mask, is_causal=False
                ).transpose(1, 2)
                attn_out = torch.where(active_mask.view(1, seq_len, 1, 1), attn_out, 0)
                attn_flat = attn_out.flatten(2, 3).type_as(q)

            hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn.to_out[0](attn_flat)

            residual = hidden_states
            norm_h2 = block.norm2(hidden_states)
            norm_h2 = norm_h2 * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(
                0, adaln_indices
            )
            norm_h2 = torch.where(mask3, norm_h2, 0)
            hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * _run_swiglu_ff(block.ff, norm_h2)

        target_hidden = hidden_states[:, :n_tgt]
        target_t_idx = t_indices[:n_tgt]
        normed = tr.norm_out(target_hidden, temb, target_t_idx)
        head_weight = self.pdd_weights.index_select(0, idx).squeeze(0)
        head_bias = self.pdd_biases.index_select(0, idx).squeeze(0)
        return F.linear(normed.to(head_weight.dtype), head_weight, head_bias)

    def forward_refined(
        self,
        target_latents: torch.Tensor,
        refined_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        text_length: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        ref_noise: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        velocity = self.predict_velocity_refined(
            target_latents,
            refined_embeds,
            text_token_tags,
            text_length,
            step_index,
            ref_latents=ref_latents,
            ref_grids=ref_grids,
            ref_count=ref_count,
            ref_noise=ref_noise,
            image_width=image_width,
            image_height=image_height,
        )
        return self.schedule.step(target_latents, velocity, step_index, out_dtype=torch.float32)


declare_module_buffers(
    f"{MiniMaxH3ImageDenoiser.__module__}.{MiniMaxH3ImageDenoiser.__qualname__}",
    ("pdd_weights", "pdd_biases"),
)


class MiniMaxH3ImageDecoder(nn.Module):
    """MiniMax-H3-Image VAE decoder converting packed or 4-D latents to contiguous `uint8` RGB."""

    def __init__(
        self,
        vae: AutoencoderKLMiniMaxH3Image,
        *,
        width: int,
        height: int,
        pixel_mean: tuple[float, float, float] = IMAGENET_PIXEL_MEAN,
        pixel_std: tuple[float, float, float] = IMAGENET_PIXEL_STD,
        squeeze_batch: bool = True,
        tile_decode_batch_size: int = 32,
    ) -> None:
        super().__init__()
        if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
            raise ValueError(f"canvas {width}x{height} must be divisible by {CANVAS_MULTIPLE}")
        if tile_decode_batch_size <= 0:
            raise ValueError(f"tile_decode_batch_size must be positive, got {tile_decode_batch_size}")
        self.spatial_compression_ratio = int(vae.spatial_compression_ratio)
        self.latent_channels = int(vae.config.latent_channels)
        self.latent_height = height // self.spatial_compression_ratio
        self.latent_width = width // self.spatial_compression_ratio
        self.pixel_mean = pixel_mean
        self.pixel_std = pixel_std
        self.squeeze_batch = squeeze_batch
        self.use_tiling = bool(vae.use_tiling)
        self.tile_decode_batch_size = int(tile_decode_batch_size)
        self._tile_y_indices, self._tile_y_lengths, self._tile_y_overlaps = vae._split_tiles(
            height, int(vae.tile_sample_min_height), int(vae.tile_sample_min_overlap_height)
        )
        self._tile_x_indices, self._tile_x_lengths, self._tile_x_overlaps = vae._split_tiles(
            width, int(vae.tile_sample_min_width), int(vae.tile_sample_min_overlap_width)
        )

        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        subfolder: str = "vae_diffusers",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        squeeze_batch: bool = True,
        tile_decode_batch_size: int = 32,
    ) -> MiniMaxH3ImageDecoder:
        vae = AutoencoderKLMiniMaxH3Image.from_pretrained(snapshot, subfolder=subfolder, torch_dtype=dtype)
        wrapper = cls(
            vae,
            width=width,
            height=height,
            squeeze_batch=squeeze_batch,
            tile_decode_batch_size=tile_decode_batch_size,
        )
        del vae
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    @staticmethod
    def _blend(a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = (1 - positions / blend_extent).view(shape)
        weight_b = (positions / blend_extent).view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b

        if blend_extent == b.shape[dim]:
            return blended
        slice_rest = [slice(None)] * b.ndim
        slice_rest[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(slice_rest)]], dim=dim)

    @classmethod
    def _stitch_tiles(
        cls,
        tiles: list[list[torch.Tensor]],
        height_overlaps: list[int],
        width_overlaps: list[int],
    ) -> torch.Tensor:
        result_rows = []
        for i, row in enumerate(tiles):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = cls._blend(tiles[i - 1][j], tile, height_overlaps[i - 1], dim=-2)
                if j > 0:
                    tile = cls._blend(row[j - 1], tile, width_overlaps[j - 1], dim=-1)
                if i < len(tiles) - 1:
                    tile = tile[..., : -height_overlaps[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, : -width_overlaps[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim == 3:
            latents = unpatchify_minimax_image_latents(
                latents,
                latent_height=self.latent_height,
                latent_width=self.latent_width,
                latent_channels=self.latent_channels,
            )
        elif latents.ndim != 4:
            raise ValueError(f"expected 3-D packed or 4-D latents, got {tuple(latents.shape)}")

        denorm = latents.to(torch.float32) * self.latents_std + self.latents_mean
        decode_dtype = self.post_quant_conv.weight.dtype
        z = denorm.to(decode_dtype)
        if not self.use_tiling or (len(self._tile_y_indices) == 1 and len(self._tile_x_indices) == 1):
            rgb = self.decoder(self.post_quant_conv(z))
        else:
            ratio = self.spatial_compression_ratio
            tiles = [
                z[..., i_pos // ratio : (i_pos + i_len) // ratio, j_pos // ratio : (j_pos + j_len) // ratio]
                for i_pos, i_len in zip(self._tile_y_indices, self._tile_y_lengths)
                for j_pos, j_len in zip(self._tile_x_indices, self._tile_x_lengths)
            ]
            batch_size = z.shape[0]
            decoded: list[torch.Tensor] = []
            for start in range(0, len(tiles), self.tile_decode_batch_size):
                chunk = torch.cat(tiles[start : start + self.tile_decode_batch_size], dim=0)
                decoded.extend(self.decoder(self.post_quant_conv(chunk)).split(batch_size, dim=0))
            num_cols = len(self._tile_x_indices)
            rows = [decoded[start : start + num_cols] for start in range(0, len(decoded), num_cols)]
            rgb = self._stitch_tiles(rows, self._tile_y_overlaps, self._tile_x_overlaps)
        hwc = imagenet_rgb_to_uint8_hwc(rgb, mean=self.pixel_mean, std=self.pixel_std, truncate=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class MiniMaxH3ImageStages:
    encode: MiniMaxH3ImageTextEncoder
    denoise: MiniMaxH3ImageDenoiser
    decode: MiniMaxH3ImageDecoder


def load_minimax_h3_image_stages(
    snapshot: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    text_seq_len: int = MAX_INPUT_TOKENS,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> MiniMaxH3ImageStages:
    return MiniMaxH3ImageStages(
        encode=MiniMaxH3ImageTextEncoder.from_pretrained(snapshot, dtype=dtype, device=device),
        denoise=MiniMaxH3ImageDenoiser.from_pretrained(
            snapshot, width=width, height=height, text_seq_len=text_seq_len, dtype=dtype, device=device
        ),
        decode=MiniMaxH3ImageDecoder.from_pretrained(
            snapshot, width=width, height=height, dtype=dtype, device=device
        ),
    )
