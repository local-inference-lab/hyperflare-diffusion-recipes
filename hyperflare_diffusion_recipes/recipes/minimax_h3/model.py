# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and joint A/V DECODE modules for MiniMax-H3.

Wraps upstream `transformers` (`Qwen3VLForConditionalGeneration`) and `diffusers`
(`MiniMaxH3Transformer3DModel`, `AutoencoderKLMiniMaxH3`, `AutoencoderKLMiniMaxH3Audio`)
with static shapes and zero host-device synchronization across `T2VA` and first-frame
`FL2VA` workflows:

- `MiniMaxH3VisionState`, `MiniMaxH3VisionEncoder`, `PreparedMiniMaxH3VisionGeneration`
  (`VISION`): runs `Cosmos3VisionEncoder` (`Qwen3VLVisionModel` with deepstack layers
  `8, 16, 24`) directly on Helios `ImageLayoutKind::Qwen` patches, reconstructs the
  RGB image on device, bilinearly resamples onto each prepared `(width, height)` canvas,
  and runs single-frame tiled `AutoencoderKLMiniMaxH3.encode` with deterministic
  seed-42 posterior noise and FP16 rounding (`encode_vae_condition` parity).
- `MiniMaxH3TextEncoder` (`DIFFUSION_ENCODE`): runs the first 50 pre-final-norm
  `Qwen3-VL` text decoder layers with 3-D mRoPE (`prefill_positions`), deepstack visual
  injection into decoder layers `0, 1, 2`, causal FlashAttention (`varlen_attn_out`),
  per-token MiniMax-H3 modality tags (`0` on `<|vision_start|>`, `<|image_pad|>`,
  `<|vision_end|>`; `1` on text), and hoisted `context_embedder` + 2-layer
  `token_refiner` with bidirectional `varlen_attn_out`.
- `MiniMaxH3Denoiser` (`DIFFUSION_DENOISE`): packs `[target_audio | target_video |
  cond_block]` with contiguous active prefix, runs 50 `MiniMaxH3TransformerBlock`s
  using FlashInfer MXFP8 linears, BF16 AdaLN/refiner, and selectable SM120 attention
  (`skip-sparse`: ragged FP8 + Skip-SoftMax `0.1 / active_len`; `trtllm`: dense TRTLLM
  FMHA v2 FP8 + LSE tail cancellation; `sa3`: SM120 NVFP4 SageAttention3 + nat-log LSE
  tail cancellation), evaluates in-graph rectified-flow shifted Euler ("blend")
  schedules for video and audio (auto `flow_shift`: `6.0` at 4 steps, `12.0` otherwise,
  or explicit override), and updates video and audio latents in FP32.
- `MiniMaxH3AudioVideoDecoder` (`DIFFUSION_DECODE`): unpacks video and audio latents,
  decodes spatially tiled `AutoencoderKLMiniMaxH3` directly to BT.709 limited-range NV12
  `uint8[1, T, H * 3 // 2, W]`, and decodes weight-norm-folded FP32
  `AutoencoderKLMiniMaxH3Audio` directly to 32 kHz stereo `float32[1, 2, samples]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3Transformer3DModel,
    _apply_rotary_emb,
)
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    _frame_position_grid,
    _temporal_position_grid,
)
from ignition.preparation.rebuild_manifest import declare_module_buffers
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    Cosmos3VisionEncoder,
    Cosmos3VisionInputs,
    Cosmos3VisionMetadata,
)
from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
)
from hyperflare_diffusion_recipes.components.mxfp8 import FlashInferMXFP8Linear
from hyperflare_diffusion_recipes.components.nv12 import zero_one_rgb_to_nv12_bt709_limited
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.parameters import VideoVariant
from hyperflare_diffusion_recipes.recipes.minimax_h3.recipe import (
    ATTENTION_CHOICES,
    AUDIO_CHANNELS,
    AUDIO_HOP_LENGTH,
    AUDIO_LATENT_CHANNELS,
    AUDIO_LATENTS_PER_SECOND,
    AUTO_FLOW_SHIFT_4STEP,
    AUTO_FLOW_SHIFT_BASE,
    DEFAULT_ATTENTION,
    DEFAULT_AUDIO_FLOW_SHIFT,
    DEFAULT_FLOW_SHIFT,
    KEYFRAME_ENCODE_SEED,
    KEYFRAME_NOISE_AUG,
    MAX_FLOW_SHIFT,
    MIN_FLOW_SHIFT,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    PATCH_SIZE,
    TEXT_ENCODER_LAYER,
    VAE_CLIP_LENGTH,
    VAE_SPATIAL_COMPRESSION,
    VAE_TOKENS_CHUNK_SIZE,
    VIDEO_FPS,
    VIDEO_LATENT_CHANNELS,
    VIDEO_PACKED_DIM,
    VISION_FEATURES_PER_REQUEST,
    VISION_PATCH_SIZE,
    video_variant_audio_latents,
    video_variant_latent_frames,
    video_variant_spatial_patches,
)

# Register checkpoint-stored Kaiser-sinc filter buffers on BigVGAN decoder modules so
# `declared_views()` places them under `weights/` instead of `initial-state.safetensors`.
for _module_type, _buffer_names in (
    (
        "diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio.MiniMaxH3AudioLowPassFilter1d",
        ("filter",),
    ),
    (
        "diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio.MiniMaxH3AudioUpSample1d",
        ("filter",),
    ),
):
    declare_module_buffers(_module_type, _buffer_names)

# Max reconstructed 16x16 patch grid side for Helios Qwen vision patches at max_pixels = 768 * 1344
# (even a 4:1 image at 1,032,192 px has max side <= 2032 px = 127 patches <= 128).
_UNPATCH_MAX_GRID_SIDE = 128
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * VISION_PATCH_SIZE  # 2048 px.

# TRTLLM SM120 FMHA v2 E4M3 kernel scales softmax P by 256.0 before storing sum_exp in lse[..., 1].
_TRTLLM_FP8_LSE_P_SCALE = 256.0

# Default BLASST / FlashInfer Skip-SoftMax threshold scale factor (threshold = scale / active_len).
DEFAULT_SKIP_SOFTMAX_SCALE_FACTOR = 0.1
_DENOISER_ATTENTION_MODES: tuple[str, ...] = (*ATTENTION_CHOICES, "bf16")


def fold_minimax_audio_decoder_and_drop_encoder(audio_vae: AutoencoderKLMiniMaxH3Audio) -> int:
    """Drop unused audio encoder submodules and fold `weight_norm` across `audio_vae.decoder`.

    Eliminates per-replay `WeightNorm` forward pre-hooks and prevents derived non-parameter
    `weight` tensors from leaking out of `declared_views` into `initial-state.safetensors`.
    Returns the number of folded convolution modules.
    """
    for attr in ("encoder", "pre_block", "mean_proj", "logs_proj"):
        if hasattr(audio_vae, attr):
            setattr(audio_vae, attr, None)
    folded = 0
    if getattr(audio_vae, "decoder", None) is not None:
        for submodule in audio_vae.decoder.modules():
            params = getattr(submodule, "_parameters", None)
            if params is not None and "weight_g" in params:
                torch.nn.utils.remove_weight_norm(submodule)
                folded += 1
    return folded


def patchify_minimax_video_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Pack `(B, C, T, H, W)` video latents into `(B, num_patches, C * pT * pH * pW)` rows."""
    if latents.ndim != 5:
        raise ValueError(f"expected 5-D video latents (B, C, T, H, W), got {tuple(latents.shape)}")
    patch_t, patch_h, patch_w = patch_size
    b, c, t, h, w = latents.shape
    if t % patch_t or h % patch_h or w % patch_w:
        raise ValueError(f"latents {tuple(latents.shape)} are not divisible by patch_size {patch_size}")
    packed = latents.reshape(b, c, t // patch_t, patch_t, h // patch_h, patch_h, w // patch_w, patch_w)
    packed = packed.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return packed.reshape(b, -1, c * patch_t * patch_h * patch_w).contiguous()


def unpatchify_minimax_video_latents(
    packed: torch.Tensor,
    *,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    latent_channels: int = VIDEO_LATENT_CHANNELS,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Unpack `(B, num_patches, patch_dim)` video rows back to `(B, C, T_lat, H_lat, W_lat)`."""
    if packed.ndim != 3:
        raise ValueError(f"expected 3-D packed video latents (B, N, D), got {tuple(packed.shape)}")
    patch_t, patch_h, patch_w = patch_size
    b = packed.shape[0]
    rows = packed.reshape(
        b,
        num_latent_frames // patch_t,
        latent_height // patch_h,
        latent_width // patch_w,
        latent_channels,
        patch_t,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(b, latent_channels, num_latent_frames, latent_height, latent_width).contiguous()


def unpack_minimax_audio_latents(
    audio_rows: torch.Tensor,
    *,
    num_audio_latents: int,
    audio_channels: int = AUDIO_CHANNELS,
) -> torch.Tensor:
    """Unpack `(1, audio_channels * num_audio_latents, C)` channel-major rows into `(audio_channels, C, num_audio_latents)`."""
    if audio_rows.ndim == 3:
        if audio_rows.shape[0] != 1:
            raise ValueError(f"expected batch size 1 for audio_rows, got {tuple(audio_rows.shape)}")
        audio_rows = audio_rows.squeeze(0)
    if audio_rows.ndim != 2:
        raise ValueError(f"expected 2-D or 3-D audio_rows, got {tuple(audio_rows.shape)}")
    channels_dim = audio_rows.shape[-1]
    return audio_rows.reshape(audio_channels, num_audio_latents, channels_dim).permute(0, 2, 1).contiguous()


def resolve_video_flow_shift_on_device(
    flow_shift: torch.Tensor,
    total_steps: torch.Tensor,
) -> torch.Tensor:
    """Resolve auto (`<= 0`) or explicit positive video `flow_shift` on device without host sync.

    When `flow_shift <= 0.0` (default `-1.0`), selects `6.0` for `total_steps == 4`
    (LightX2V 4-step v1.3 768p Turbo LoRA) and `12.0` otherwise (base MiniMax-H3 and
    LightX2V 8-step v1.2 Turbo LoRA). Positive values are clamped to `[1.0, 20.0]`.
    """
    shift_f = flow_shift.to(torch.float32).reshape(-1)
    steps_i = total_steps.to(device=shift_f.device, dtype=torch.int64).reshape(-1)
    auto_shift = torch.where(
        steps_i == 4,
        torch.full_like(shift_f, AUTO_FLOW_SHIFT_4STEP),
        torch.full_like(shift_f, AUTO_FLOW_SHIFT_BASE),
    )
    return torch.where(shift_f > 0.0, shift_f.clamp(MIN_FLOW_SHIFT, MAX_FLOW_SHIFT), auto_shift)


def minimax_h3_sigma_pair_on_device(
    step_index: torch.Tensor,
    total_steps: torch.Tensor,
    shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP32 `(timestep, sigma_curr, sigma_next)` matching `MiniMaxH3Scheduler` on device.

    Evaluates `base[k] = 1 - k / N`, `sigma = s * base / (1 + (s - 1) * base)`, and
    `timestep = 1 - sigma_curr`, matching both `MiniMaxH3Scheduler.set_timesteps(N + 1)`
    and LightX2V Turbo 4-step / 8-step schedules with zero host synchronization.
    """
    n_f = total_steps.to(torch.float32).reshape(-1).clamp(min=1.0)
    k_f = torch.minimum(step_index.to(torch.float32).reshape(-1).clamp(min=0.0), n_f - 1.0)
    s_f = shift.to(device=n_f.device, dtype=torch.float32).reshape(-1).clamp(MIN_FLOW_SHIFT, MAX_FLOW_SHIFT)

    base_curr = (1.0 - k_f / n_f).clamp(0.0, 1.0)
    base_next = (1.0 - (k_f + 1.0) / n_f).clamp(0.0, 1.0)
    sigma_curr = s_f * base_curr / (1.0 + (s_f - 1.0) * base_curr)
    sigma_next = s_f * base_next / (1.0 + (s_f - 1.0) * base_next)
    timestep = 1.0 - sigma_curr
    return timestep, sigma_curr, sigma_next


def minimax_h3_euler_blend_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    sigma_curr: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    """Apply one FP32 data-ward Euler `"blend"` update matching `MiniMaxH3Scheduler.step`."""
    x = sample.to(torch.float32)
    v = velocity.to(torch.float32)
    t = timestep.to(device=x.device, dtype=torch.float32).reshape(-1)
    s_cur = sigma_curr.to(device=x.device, dtype=torch.float32).reshape(-1)
    s_nxt = sigma_next.to(device=x.device, dtype=torch.float32).reshape(-1)
    while t.ndim < x.ndim:
        t = t.unsqueeze(-1)
        s_cur = s_cur.unsqueeze(-1)
        s_nxt = s_nxt.unsqueeze(-1)
    sigma_from_t = 1.0 - t
    denoised = x + sigma_from_t * v
    ratio = s_nxt / s_cur.clamp_min(1e-12)
    return ratio * x + (1.0 - ratio) * denoised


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


def _is_sm12x_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))


@dataclass
class MiniMaxH3VisionState:
    """Recipe-private device storage for per-slot Qwen3-VL ViT + single-frame Video VAE reference latents."""

    feature_slots: int
    request_slots: int
    num_canvases: int
    features_per_request: int
    generation: torch.Tensor        # int64[request_slots]
    count: torch.Tensor             # int32[request_slots]
    feature_slot: torch.Tensor      # int32[1] (bound to ValueSource::ImageFeatureSlot)
    vit_features: torch.Tensor      # bf16[feature_slots, features_per_request, (1 + num_ds) * text_dim]
    ref_latents: torch.Tensor       # float32[feature_slots, num_canvases, max_spatial_patches, 96]

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        device: torch.device | str,
        features_per_request: int = VISION_FEATURES_PER_REQUEST,
        packed_vit_width: int = 4 * 5120,
        video_patch_dim: int = VIDEO_PACKED_DIM,
        vit_dtype: torch.dtype = torch.bfloat16,
    ) -> MiniMaxH3VisionState:
        num_canvases = len(canvases)
        if num_canvases < 1:
            raise ValueError("MiniMaxH3VisionState requires at least one canvas")
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            num_canvases=num_canvases,
            features_per_request=int(features_per_request),
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vit_features=torch.zeros(
                (feature_slots, features_per_request, packed_vit_width),
                dtype=vit_dtype,
                device=device,
            ),
            ref_latents=torch.zeros(
                (feature_slots, num_canvases, max_spatial_patches, video_patch_dim),
                dtype=torch.float32,
                device=device,
            ),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.vit_features.zero_()
        self.ref_latents.zero_()

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.vit_features, self.ref_latents)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.feature_slot)


class MiniMaxH3VisionEncoder(nn.Module):
    """Dual-branch CUDA-graph-safe encoder: Qwen3-VL ViT + per-canvas single-frame Video VAE encode.

    Accepts Helios `ImageLayoutKind::Qwen` `[-1, 1]` 16x16 patches `(patch_capacity, 1536)` and
    metadata:
    1. Runs `Cosmos3VisionEncoder` (`Qwen3VLVisionModel` with deepstack layers `8, 16, 24`) to emit
       packed `[merged, ds0, ds1, ds2]` BF16 visual features `(features_per_request, 4 * 5120)`.
    2. Reconstructs the RGB image on device from `pixels` + `position_ids`, bilinearly resamples
       onto each prepared `(width, height)` canvas, converts to ImageNet-normalized RGB, runs
       single-frame spatially tiled `AutoencoderKLMiniMaxH3.encode`, samples with precomputed
       seed-42 Gaussian noise, rounds through FP16, normalizes by `(latents_mean, latents_std)`,
       and packs into `(num_canvases, max_spatial_patches, 96)` FP32.
    """

    def __init__(
        self,
        vision_model: nn.Module,
        vae: AutoencoderKLMiniMaxH3,
        *,
        patch_capacity: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        features_per_request: int = VISION_FEATURES_PER_REQUEST,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        encode_seed: int = KEYFRAME_ENCODE_SEED,
        pixel_mean: tuple[float, float, float] = IMAGENET_PIXEL_MEAN,
        pixel_std: tuple[float, float, float] = IMAGENET_PIXEL_STD,
    ) -> None:
        super().__init__()
        self.patch_capacity = int(patch_capacity)
        self.features_per_request = int(features_per_request)
        self.canvases = tuple((int(w), int(h)) for w, h in canvases)
        if not self.canvases:
            raise ValueError("MiniMaxH3VisionEncoder requires at least one canvas")
        self.max_spatial_patches = int(max_spatial_patches)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.spatial_compression = int(vae.spatial_compression_ratio)
        self.latent_channels = int(vae.config.latent_channels)
        self.video_patch_dim = self.latent_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.vit_encoder = Cosmos3VisionEncoder(vision_model, patch_capacity=self.patch_capacity)
        self.vae = vae
        self.packed_vit_width = self.vit_encoder.packed_feature_width
        self.patches_per_feature = self.vit_encoder.patches_per_feature
        self.num_position_embeddings = self.vit_encoder.num_position_embeddings

        device = next(vae.parameters()).device
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32, device=device).view(
                1, self.latent_channels, 1, 1, 1
            ),
            persistent=False,
        )
        self.register_buffer(
            "latents_inv_std",
            (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32, device=device)).view(
                1, self.latent_channels, 1, 1, 1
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
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )

        # Precompute pixel-center resampling grids and deterministic seed-42 Gaussian draws per canvas.
        for idx, (w, h) in enumerate(self.canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"canvas_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"canvas_gx_{idx}", gx.view(1, 1, w), persistent=False)

            lat_h = h // self.spatial_compression
            lat_w = w // self.spatial_compression
            gen = torch.Generator(device="cpu").manual_seed(int(encode_seed))
            noise_cpu = torch.randn((1, self.latent_channels, 1, lat_h, lat_w), generator=gen, dtype=torch.float32)
            self.register_buffer(f"encode_noise_{idx}", noise_cpu.to(device=device), persistent=False)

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

        frame0 = pixels.view(self.patch_capacity, 3, 2, VISION_PATCH_SIZE, VISION_PATCH_SIZE)[:, :, 0, :, :]
        frame0 = torch.where(valid.view(self.patch_capacity, 1, 1, 1), frame0, 0.0)
        sink_cell = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_MAX_GRID_SIDE
        grid_buf = torch.zeros(
            (sink_cell + 1, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE),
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
                VISION_PATCH_SIZE,
                VISION_PATCH_SIZE,
            )
            .permute(2, 0, 3, 1, 4)
            .reshape(1, 3, _UNPATCH_MAX_PIXELS_SIDE, _UNPATCH_MAX_PIXELS_SIDE)
            .contiguous()
        )
        act_h = (grid_h * VISION_PATCH_SIZE).to(torch.float32)
        act_w = (grid_w * VISION_PATCH_SIZE).to(torch.float32)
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

    def _encode_single_frame_canvas(self, img_m11: torch.Tensor, canvas_idx: int) -> torch.Tensor:
        """Encode `[1, 3, H, W]` in `[-1, 1]` through `AutoencoderKLMiniMaxH3` into `[max_spatial_patches, 96]`."""
        img_01 = (img_m11.to(torch.float32) * 0.5 + 0.5).clamp(0.0, 1.0)
        img_norm = (img_01 - self.imagenet_mean) * self.imagenet_inv_std
        x5 = img_norm.unsqueeze(2).contiguous()  # [1, 3, 1, H, W]
        posterior = self.vae.encode(x5, return_dict=False)[0]
        fixed_noise = getattr(self, f"encode_noise_{canvas_idx}")
        sampled = posterior.mean.to(torch.float32) + posterior.std.to(torch.float32) * fixed_noise
        # Reproduce encode_vae_condition's FP16 rounding before latent normalization.
        rounded = sampled.to(torch.float16).to(torch.float32)
        normalized = (rounded - self.latents_mean) * self.latents_inv_std
        packed = patchify_minimax_video_latents(normalized, self.patch_size).squeeze(0)
        n_tok = int(packed.shape[0])
        if n_tok < self.max_spatial_patches:
            pad = torch.zeros(
                (self.max_spatial_patches - n_tok, self.video_patch_dim),
                dtype=torch.float32,
                device=packed.device,
            )
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_spatial_patches].contiguous()

    def forward(
        self,
        pixels: torch.Tensor,
        metadata: Cosmos3VisionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one image into `(vit_features [F_req, 4*5120], ref_latents [C, max_spatial_patches, 96])`."""
        vit_raw = self.vit_encoder(pixels, metadata)  # [feat_cap, 4 * 5120] bf16
        feat_cap = int(vit_raw.shape[0])
        if feat_cap < self.features_per_request:
            pad = torch.zeros(
                (self.features_per_request - feat_cap, self.packed_vit_width),
                dtype=vit_raw.dtype,
                device=vit_raw.device,
            )
            vit_out = torch.cat((vit_raw, pad), dim=0).contiguous()
        else:
            vit_out = vit_raw[: self.features_per_request].contiguous()

        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, metadata.position_ids, metadata.num_patches)
        encoded_canvases: list[torch.Tensor] = []
        for idx in range(len(self.canvases)):
            img_m11 = self._sample_active_region(
                canvas,
                act_h,
                act_w,
                getattr(self, f"canvas_gy_{idx}"),
                getattr(self, f"canvas_gx_{idx}"),
            )
            encoded_canvases.append(self._encode_single_frame_canvas(img_m11, idx))
        ref_latents = torch.stack(encoded_canvases, dim=0).contiguous()
        return vit_out, ref_latents


class PreparedMiniMaxH3VisionGeneration(nn.Module):
    """Validate uploaded Qwen-layout image patches, run dual ViT+VAE encoder, and publish slot state."""

    def __init__(
        self,
        encoder: MiniMaxH3VisionEncoder,
        inputs: Cosmos3VisionInputs,
        state: MiniMaxH3VisionState,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)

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

    def forward(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        capacity = e.patch_capacity

        raw_slot = i.vision_slot.to(torch.int64).reshape(1)
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        gen = i.vision_generation.to(torch.int64).reshape(1)
        count = i.vision_num_patches.to(torch.int32).reshape(1)
        offset = i.vision_feature_offset.to(torch.int32).reshape(1)
        features = count // e.patches_per_feature
        fslot_raw = s.feature_slot.to(torch.int64).reshape(1)
        safe_fslot = fslot_raw.clamp(0, s.feature_slots - 1)

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (gen > 0)
            & (count > 0)
            & (count <= capacity)
            & (count % e.patches_per_feature == 0)
            & (offset == 0)
            & (features <= s.features_per_request)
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
        valid = valid & (~live[:, None] | ((indices >= 0) & (indices < e.num_position_embeddings))).all()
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

        vit_features, ref_latents = e(safe_pixels, metadata)
        finite = torch.isfinite(vit_features).all() & torch.isfinite(ref_latents).all()
        ok = valid & finite

        fslot_hit = (self.fslot_arange == safe_fslot[0]) & ok[0]
        s.vit_features.copy_(
            torch.where(fslot_hit[:, None, None], vit_features.unsqueeze(0), s.vit_features)
        )
        s.ref_latents.copy_(
            torch.where(fslot_hit[:, None, None, None], ref_latents.unsqueeze(0), s.ref_latents)
        )

        slot_hit = (self.slot_arange == safe_slot[0]) & ok[0]
        s.generation.copy_(torch.where(slot_hit, gen[0], s.generation))
        s.count.copy_(torch.where(slot_hit, features[0], s.count))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=i.vision_slot.reshape(1).to(torch.int32),
            row_generations=gen,
            live_rows=self.one_live,
            consumed_tokens=features.to(torch.int64),
            generated_tokens=self.zero_gen,
            status_value=torch.where(ok, self.status_running, self.status_error),
            error_code=torch.where(ok, self.error_none, self.error_invalid),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class MiniMaxH3TextEncoder(nn.Module):
    """Truncated Qwen3-VL layer-50 text+vision conditioner + hoisted MiniMax-H3 token refiner.

    Runs `embed_tokens`, exact 3-D mRoPE from Helios `prefill_positions`, deepstack visual
    feature injection into decoder layers `0..num_deepstack - 1`, causal FlashAttention
    (`varlen_attn_out`) over `layers[:output_layer]` (pre-final-norm!), then projects and
    refines the conditioning sequence once per request through `transformer.context_embedder`
    and `transformer.token_refiner` using bidirectional `varlen_attn_out`.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: MiniMaxH3Transformer3DModel,
        *,
        output_layer: int = TEXT_ENCODER_LAYER,
        vision_start_token_id: int = 151652,
        image_token_id: int = 151655,
        vision_end_token_id: int = 151653,
        num_deepstack: int = 3,
    ) -> None:
        super().__init__()
        inner = getattr(text_encoder, "model", text_encoder)
        language_model = getattr(inner, "language_model", inner)
        if not hasattr(language_model, "layers") or not hasattr(language_model, "embed_tokens"):
            raise TypeError("expected Qwen3VLForConditionalGeneration or Qwen3VLTextModel")
        num_layers = len(language_model.layers)
        if not 1 <= output_layer <= num_layers:
            raise ValueError(
                f"output_layer must satisfy 1 <= output_layer <= num_hidden_layers ({num_layers}), got {output_layer}"
            )
        self.output_layer = int(output_layer)
        self.text_dim = int(language_model.config.hidden_size)
        self.num_attention_heads = int(language_model.config.num_attention_heads)
        self.num_key_value_heads = int(language_model.config.num_key_value_heads)
        self.head_dim = int(language_model.config.head_dim)
        self.num_deepstack = int(num_deepstack)
        self.vision_start_token_id = int(vision_start_token_id)
        self.image_token_id = int(image_token_id)
        self.vision_end_token_id = int(vision_end_token_id)

        self.embed_tokens = language_model.embed_tokens
        self.rotary_emb = language_model.rotary_emb
        self.layers = nn.ModuleList(list(language_model.layers[: self.output_layer]))

        self.context_embedder = transformer.context_embedder
        self.token_refiner = transformer.token_refiner
        self.hidden_size = int(transformer.config.hidden_size)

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
                enable_gqa=(self.num_attention_heads != self.num_key_value_heads),
            )
            attn_flat = attn_out.reshape(1, seq_len, self.num_attention_heads * self.head_dim)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=cpu_attn_mask,
                is_causal=False,
                enable_gqa=(self.num_attention_heads != self.num_key_value_heads),
            )
            attn_out = torch.where(live_mask.view(1, 1, seq_len, 1), attn_out, 0)
            attn_flat = attn_out.transpose(1, 2).reshape(1, seq_len, self.num_attention_heads * self.head_dim).contiguous()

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
            varlen_attn_out(
                attn_out,
                q3,
                k3,
                v3,
                cu_seqlens,
                cu_seqlens,
                seq_len,
                seq_len,
            )
            attn_flat = attn_out.reshape(1, seq_len, -1)
        else:
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=cpu_attn_mask,
                is_causal=False,
            )
            attn_out = torch.where(live_mask.view(1, 1, seq_len, 1), attn_out, 0)
            attn_flat = attn_out.transpose(1, 2).reshape(1, seq_len, -1).contiguous()

        hidden_states = residual + attn.to_out[0](attn_flat)
        hidden_states = hidden_states + block.ff(block.norm2(hidden_states))
        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        query_length: torch.Tensor,
        *,
        prefill_positions: torch.Tensor | None = None,
        vision_token_indices: torch.Tensor | None = None,
        vit_features: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
        max_cond_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[T]` token IDs into `(refined_embeds [1, T_out, 5376], token_tags [1, T_out], live_len [1, 1])`."""
        if input_ids.ndim == 2:
            if input_ids.shape[0] != 1:
                raise ValueError(f"MiniMaxH3TextEncoder expects batch size 1, got {tuple(input_ids.shape)}")
            input_ids = input_ids.squeeze(0)
        seq_len = int(input_ids.shape[0])
        out_len = seq_len if max_cond_tokens is None else int(max_cond_tokens)
        if out_len < seq_len:
            raise ValueError(f"max_cond_tokens ({out_len}) must be >= seq_len ({seq_len})")

        device = input_ids.device
        pos_arange = torch.arange(seq_len, dtype=torch.int64, device=device)
        live_len = query_length.to(device=device, dtype=torch.int64).reshape(1).clamp(0, seq_len)
        live_mask = pos_arange < live_len

        safe_ids = torch.where(live_mask, input_ids.to(torch.int64).clamp_min(0), 0)
        hidden_states = self.embed_tokens(safe_ids).unsqueeze(0)  # [1, T, 5120]

        has_ref_bool = (
            has_ref_image.to(device=device, dtype=torch.bool).reshape(1)
            if has_ref_image is not None
            else torch.zeros((1,), dtype=torch.bool, device=device)
        )
        vis_valid: torch.Tensor | None = None
        packed_vis: torch.Tensor | None = None
        if vit_features is not None and vision_token_indices is not None:
            vis_idx = vision_token_indices[:seq_len].to(device=device, dtype=torch.int64)
            feat_cap = int(vit_features.shape[0])
            vis_valid = has_ref_bool & live_mask & (vis_idx >= 0) & (vis_idx < feat_cap)
            safe_vis_idx = vis_idx.clamp(0, max(0, feat_cap - 1))
            packed_vis = vit_features.index_select(0, safe_vis_idx).view(
                seq_len, 1 + self.num_deepstack, self.text_dim
            )
            hidden_states = torch.where(
                vis_valid.view(1, seq_len, 1),
                packed_vis[:, 0, :].unsqueeze(0).to(hidden_states.dtype),
                hidden_states,
            )

        if prefill_positions is not None:
            pos_3d = prefill_positions[:seq_len].to(device=device, dtype=torch.int64).clamp_min(0)
            mrope_position_ids = pos_3d.transpose(0, 1).unsqueeze(1).contiguous()  # [3, 1, T]
        else:
            mrope_position_ids = pos_arange.view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
        cos, sin = self.rotary_emb(hidden_states, mrope_position_ids)

        use_cuda_varlen = hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16)
        cu_seqlens: torch.Tensor | None = None
        cpu_causal_mask: torch.Tensor | None = None
        cpu_bidir_mask: torch.Tensor | None = None
        if use_cuda_varlen:
            cu_seqlens = torch.cat(
                (torch.zeros((1,), dtype=torch.int32, device=device), live_len.to(torch.int32)),
                dim=0,
            ).contiguous()
        else:
            eye = torch.eye(seq_len, dtype=torch.bool, device=device)
            tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
            causal_ok = (live_mask[:, None] & live_mask[None, :] & tril) | eye
            bidir_ok = (live_mask[:, None] & live_mask[None, :]) | eye
            cpu_causal_mask = causal_ok.view(1, 1, seq_len, seq_len)
            cpu_bidir_mask = bidir_ok.view(1, 1, seq_len, seq_len)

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

        # Hoisted `context_embedder` + `token_refiner`: run once per request over active tokens only.
        hidden_states = torch.where(live_mask.view(1, seq_len, 1), hidden_states, 0)
        ctx_dtype = getattr(self.context_embedder, "weight", None)
        target_ctx_dtype = ctx_dtype.dtype if isinstance(ctx_dtype, torch.Tensor) else torch.bfloat16
        refined = self.context_embedder(hidden_states.to(target_ctx_dtype))
        refined = torch.where(live_mask.view(1, seq_len, 1), refined, 0)
        for ref_block in self.token_refiner.refiner_blocks:
            refined = self._run_refiner_block(
                ref_block,
                refined,
                cu_seqlens=cu_seqlens,
                cpu_attn_mask=cpu_bidir_mask,
                live_mask=live_mask,
            )
        refined = self.token_refiner.final_norm(refined)
        refined = torch.where(live_mask.view(1, seq_len, 1), refined, 0)

        # MiniMax-H3 per-row AdaLN modality tag: vision block tokens (<|vision_start|>, <|image_pad|>,
        # <|vision_end|>) carry VIDEO_TAG (0) on FL2VA; all other conditioning rows carry TEXT_TAG (1).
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
            torch.full((seq_len,), MINIMAX_H3_VIDEO_TAG, dtype=torch.int32, device=device),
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


class MiniMaxH3Denoiser(nn.Module):
    """Single-step CUDA-graph-safe MiniMax-H3 joint audio-video denoiser.

    Consolidates all variants sharing `(video_tokens, audio_rows, keyframe_tokens)` into one
    graph, packs `[target_audio (A) | target_video (V) | cond_block (F0 + T_max)]` so active
    tokens are strictly contiguous in `0..active_len`, runs all 50 `MiniMaxH3TransformerBlock`s
    with selectable SM120 attention (`skip-sparse`, `trtllm`, `sa3`, or `bf16` reference),
    and applies FP32 data-ward Euler `"blend"` steps to both video and audio latents.
    """

    def __init__(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        *,
        variants: Sequence[VideoVariant],
        max_cond_tokens: int,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        vae_clip_length: int = VAE_CLIP_LENGTH,
        vae_tokens_chunk_size: int = VAE_TOKENS_CHUNK_SIZE,
        fps: float = float(VIDEO_FPS),
        audio_latents_per_second: int = AUDIO_LATENTS_PER_SECOND,
        audio_channels: int = AUDIO_CHANNELS,
        keyframe_noise_aug: float = KEYFRAME_NOISE_AUG,
        attention: str = DEFAULT_ATTENTION,
        skip_softmax_scale_factor: float | None = DEFAULT_SKIP_SOFTMAX_SCALE_FACTOR,
    ) -> None:
        super().__init__()
        if not variants:
            raise ValueError("MiniMaxH3Denoiser requires at least one VideoVariant")
        if attention not in _DENOISER_ATTENTION_MODES:
            raise ValueError(
                f"MiniMaxH3Denoiser attention must be one of {_DENOISER_ATTENTION_MODES}, got {attention!r}"
            )
        self.transformer = transformer
        self.variants = tuple(variants)
        self.max_cond_tokens = int(max_cond_tokens)
        self.patch_size = tuple(int(p) for p in transformer.config.patch_size)
        self.keyframe_noise_aug = float(keyframe_noise_aug)
        self.attention = str(attention)
        self.skip_softmax_scale_factor = (
            float(skip_softmax_scale_factor)
            if skip_softmax_scale_factor is not None and float(skip_softmax_scale_factor) > 0.0
            else None
        )
        self.audio_channels = int(audio_channels)
        self.hidden_size = int(transformer.config.hidden_size)
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)
        self.video_patch_dim = (
            int(transformer.config.in_channels)
            * self.patch_size[0]
            * self.patch_size[1]
            * self.patch_size[2]
        )
        self.audio_channels_dim = int(transformer.config.audio_in_channels)

        v0 = self.variants[0]
        self.num_latent_frames = video_variant_latent_frames(
            v0, frames_per_chunk=vae_clip_length, latents_per_chunk=vae_tokens_chunk_size
        )
        self.keyframe_tokens = video_variant_spatial_patches(v0)
        self.video_tokens = self.num_latent_frames * self.keyframe_tokens
        self.num_audio_latents = video_variant_audio_latents(
            v0, fps=fps, latents_per_second=audio_latents_per_second
        )
        self.audio_rows = self.num_audio_latents * self.audio_channels
        self.cond_block_tokens = self.keyframe_tokens + self.max_cond_tokens
        self.sequence_length = self.audio_rows + self.video_tokens + self.cond_block_tokens

        # Precompute exact FP64 base spatial/temporal coordinates for every variant sharing this profile.
        # Media rows store their zero-origin `(t_offset, h, w)`; `live_len` is added to `t_offset` on device.
        audio_pos_list: list[torch.Tensor] = []
        video_pos_list: list[torch.Tensor] = []
        keyframe_pos_list: list[torch.Tensor] = []
        var_whf: list[list[int]] = []

        for v in self.variants:
            t_lat = video_variant_latent_frames(
                v, frames_per_chunk=vae_clip_length, latents_per_chunk=vae_tokens_chunk_size
            )
            f0_toks = video_variant_spatial_patches(v)
            v_toks = t_lat * f0_toks
            a_lat = video_variant_audio_latents(v, fps=fps, latents_per_second=audio_latents_per_second)
            a_rows = a_lat * self.audio_channels
            if (v_toks, a_rows, f0_toks) != (self.video_tokens, self.audio_rows, self.keyframe_tokens):
                raise ValueError(
                    f"variant {v.label} geometry {(v_toks, a_rows, f0_toks)} does not match profile "
                    f"{(self.video_tokens, self.audio_rows, self.keyframe_tokens)}"
                )
            lat_h = v.height // vae_spatial_compression
            lat_w = v.width // vae_spatial_compression
            frame_grid, width_grid = _frame_position_grid(
                lat_h, lat_w, self.patch_size[1], self.patch_size[2]
            )

            # Audio zero-origin positions: t = arange(a_lat).repeat(2), h = 0, w = [w_left..., w_right...].
            a_pos = torch.zeros((self.audio_rows, 3), dtype=torch.float64)
            a_time = torch.arange(self.num_audio_latents, dtype=torch.float64).repeat(self.audio_channels)
            a_pos[:, 0] = a_time
            a_pos[: self.num_audio_latents, 2] = float(width_grid[0])
            a_pos[self.num_audio_latents :, 2] = float(width_grid[-1])
            audio_pos_list.append(a_pos.to(torch.float32))

            # Video zero-origin positions: t = temporal_grid(t_lat, 0.0), (h, w) = frame_grid.
            v_pos = torch.empty((t_lat, f0_toks, 3), dtype=torch.float64)
            v_pos[:, :, 0] = _temporal_position_grid(t_lat, 0.0)[:, None]
            v_pos[:, :, 1:] = frame_grid[None]
            video_pos_list.append(v_pos.reshape(-1, 3).to(torch.float32))

            # First-frame keyframe anchor zero-origin positions: t = 0.0, (h, w) = frame_grid.
            k_pos = torch.zeros((f0_toks, 3), dtype=torch.float64)
            k_pos[:, 1:] = frame_grid
            keyframe_pos_list.append(k_pos.to(torch.float32))
            var_whf.append([v.width, v.height, v.frames])

        self.register_buffer("variant_whf", torch.tensor(var_whf, dtype=torch.int32), persistent=False)
        self.register_buffer("zero_i32", torch.zeros((1,), dtype=torch.int32), persistent=False)
        self.register_buffer(
            "skip_softmax_scale_t",
            torch.tensor([0.0 if self.skip_softmax_scale_factor is None else self.skip_softmax_scale_factor], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("noise_aug_t", torch.tensor(self.keyframe_noise_aug, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "one_minus_noise_aug_t",
            torch.tensor(1.0 - self.keyframe_noise_aug, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("audio_pos_table", torch.stack(audio_pos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("video_pos_table", torch.stack(video_pos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("keyframe_pos_table", torch.stack(keyframe_pos_list, dim=0).contiguous(), persistent=False)

        text_pos = torch.zeros((self.max_cond_tokens, 3), dtype=torch.float32)
        text_pos[:, 0] = torch.arange(self.max_cond_tokens, dtype=torch.float32)
        self.register_buffer("text_pos_base", text_pos, persistent=False)
        self.register_buffer("zero_f0_pos", torch.zeros((self.keyframe_tokens, 3), dtype=torch.float32), persistent=False)
        self.register_buffer("seq_arange", torch.arange(self.sequence_length, dtype=torch.int64), persistent=False)

        # Static tags and timestep indices for the audio and video prefixes plus keyframe/zero segments.
        # Timestep vector layout: [0] = t_video, [1] = t_audio, [2] = max(t_video, keyframe_noise_aug).
        self.register_buffer(
            "audio_tags", torch.full((self.audio_rows,), MINIMAX_H3_AUDIO_TAG, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "video_tags", torch.full((self.video_tokens,), MINIMAX_H3_VIDEO_TAG, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "keyframe_tags", torch.full((self.keyframe_tokens,), MINIMAX_H3_VIDEO_TAG, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "pad_f0_tags", torch.full((self.keyframe_tokens,), MINIMAX_H3_TEXT_TAG, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "audio_t_idx", torch.ones((self.audio_rows,), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "video_t_idx", torch.zeros((self.video_tokens,), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "keyframe_t_idx", torch.full((self.keyframe_tokens,), 2, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "cond_t_idx", torch.zeros((self.max_cond_tokens,), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "zero_f0_t_idx", torch.zeros((self.keyframe_tokens,), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "target_t_idx",
            torch.cat(
                (
                    torch.ones((self.audio_rows,), dtype=torch.int64),
                    torch.zeros((self.video_tokens,), dtype=torch.int64),
                ),
                dim=0,
            ),
            persistent=False,
        )

    def _select_variant_index(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
        video_frames: torch.Tensor | None,
    ) -> torch.Tensor:
        device = self.variant_whf.device
        if len(self.variants) == 1 or image_width is None or image_height is None or video_frames is None:
            return torch.zeros((1,), dtype=torch.int64, device=device)
        whf = torch.stack(
            (
                image_width.to(device=device, dtype=torch.int32).reshape(1),
                image_height.to(device=device, dtype=torch.int32).reshape(1),
                video_frames.to(device=device, dtype=torch.int32).reshape(1),
            ),
            dim=-1,
        )
        return (self.variant_whf == whf).all(dim=-1).to(torch.int32).argmax(dim=0, keepdim=True).to(torch.int64)

    def _resolved_attention_mode(self, device: torch.device, dtype: torch.dtype) -> str:
        """Resolve the runtime attention kernel for `(device, dtype, head_dim)`."""
        if self.attention != "bf16" and _is_sm12x_cuda(device) and dtype == torch.bfloat16:
            if self.attention == "skip-sparse" and self.head_dim in (64, 128):
                return "skip-sparse"
            if self.attention == "trtllm" and self.head_dim in (64, 128, 256):
                return "trtllm"
            if self.attention == "sa3" and self.head_dim in (64, 128):
                return "sa3"
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
            return "varlen"
        return "sdpa"

    def _run_block_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attn_mode: str,
        active_len: torch.Tensor,
        active_mask: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        skip_softmax_thr: torch.Tensor | None,
        cpu_attn_mask: torch.Tensor | None,
        lse_buf: torch.Tensor | None,
        out_buf: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run bidirectional self-attention over `[1, S, H, D]` using the selected backend."""
        seq_len = int(q.shape[1])
        if attn_mode == "skip-sparse":
            from flashinfer.attention.cute_dsl.sm120_fmha import sm120_fmha_fp8_ragged_prefill

            assert cu_seqlens is not None
            q3 = q.squeeze(0)
            k3 = k.squeeze(0)
            v3 = v.squeeze(0)
            # Q and K have passed per-head QK-RMSNorm + RoPE (staying well inside FP8 E4M3 range);
            # V has no norm and keeps dynamic per-tensor scaling folded back onto the BF16 output.
            q_fp8 = q3.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            k_fp8 = k3.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            v_act = torch.where(active_mask.view(seq_len, 1, 1), v3, 0)
            v_scale = (v_act.abs().amax().float() / 448.0).clamp_min(1e-12)
            v_fp8 = (v_act * (1.0 / v_scale).to(v3.dtype)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

            attn_out = out_buf if out_buf is not None else torch.empty_like(q3)
            attn_out.zero_()
            sm120_fmha_fp8_ragged_prefill(
                q_fp8,
                k_fp8,
                v_fp8,
                attn_out,
                cu_seqlens,
                cu_seqlens,
                max_seqlen_q=seq_len,
                is_causal=False,
                sm_scale=1.0 / math.sqrt(self.head_dim),
                v_scale=1.0,
                skip_softmax_threshold=skip_softmax_thr,
            )
            attn_out.mul_(v_scale.to(v3.dtype))
            return attn_out.unsqueeze(0)

        if attn_mode == "trtllm":
            from flashinfer.prefill import fmha_v2_prefill_sm120

            # Zero padded keys and values so every padded key yields logit 0 (exp(0) = 1)
            # and contributes 0 to the numerator, allowing exact algebraic cancellation via LSE.
            mask4 = active_mask.view(1, seq_len, 1, 1)
            q_act = torch.where(mask4, q, 0)
            k_act = torch.where(mask4, k, 0)
            v_act = torch.where(mask4, v, 0)

            q_scale = (q_act.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1)
            k_scale = (k_act.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1)
            v_scale = (v_act.abs().amax().float() / 448.0).clamp_min(1e-12).reshape(1)

            q_fp8 = (q_act.float() / q_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            k_fp8 = (k_act.float() / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            v_fp8 = (v_act.float() / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

            scale_bmm1_d = (q_scale * k_scale * (1.0 / math.sqrt(self.head_dim))).contiguous()
            scale_bmm2_d = v_scale.contiguous()
            attn_out = out_buf if out_buf is not None else torch.empty_like(q)
            lse = lse_buf if lse_buf is not None else torch.empty(
                (1, seq_len, self.num_heads, 2), dtype=torch.float32, device=q.device
            )

            fmha_v2_prefill_sm120(
                q_fp8,
                k_fp8,
                v_fp8,
                attn_out,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                seq_len=seq_len,
                scale_softmax=1.0,
                causal=False,
                return_lse=True,
                lse=lse,
                scale_bmm1_d=scale_bmm1_d,
                scale_bmm2_d=scale_bmm2_d,
            )

            n_pad = (seq_len - active_len.to(torch.int64)).to(torch.float32).clamp_min(0.0).reshape(1, 1, 1)
            sum_exp = (lse[:, :, :, 1] / _TRTLLM_FP8_LSE_P_SCALE).clamp_min(1e-30)
            z_live_ratio = (1.0 - n_pad * torch.exp(-lse[:, :, :, 0]) / sum_exp).clamp_min(1e-4)
            corrected = (attn_out.to(torch.float32) / z_live_ratio.unsqueeze(-1)).to(q.dtype)
            return torch.where(mask4, corrected, 0)

        if attn_mode == "sa3":
            from flashinfer.nvfp4_attention_sm120 import (
                nvfp4_attention_sm120_fwd,
                nvfp4_attention_sm120_quantize_qkv,
            )

            # Center K over active tokens only so its full-sequence mean is zero and
            # nvfp4_attention_sm120_quantize_qkv preserves exact zero padded K rows, enabling
            # exact nat-log LSE cancellation of the `seq_len - active_len` padded tail keys.
            mask_bhsd = active_mask.view(1, 1, seq_len, 1)
            q_bhsd = torch.where(mask_bhsd, q.transpose(1, 2), 0).contiguous()
            v_bhsd = torch.where(mask_bhsd, v.transpose(1, 2), 0).contiguous()
            k_act_raw = torch.where(mask_bhsd, k.transpose(1, 2), 0)
            active_len_f = active_len.to(torch.float32).clamp_min(1.0).view(1, 1, 1, 1)
            k_mean = k_act_raw.sum(dim=2, keepdim=True, dtype=torch.float32) / active_len_f
            k_bhsd = torch.where(mask_bhsd, (k_act_raw.to(torch.float32) - k_mean).to(k.dtype), 0).contiguous()

            q4, k4, v4t, qs4, ks4, vs4t, qkc = nvfp4_attention_sm120_quantize_qkv(
                q_bhsd, k_bhsd, v_bhsd, per_block_mean=True
            )
            sa3_out, sa3_lse = nvfp4_attention_sm120_fwd(
                q4,
                k4,
                v4t,
                qs4,
                ks4,
                vs4t,
                qkc,
                causal=False,
                per_block_mean=True,
                out=out_buf,
                lse=lse_buf,
                out_dtype=q.dtype,
                return_lse=True,
                unpadded_k_len=seq_len,
            )
            n_pad = (seq_len - active_len.to(torch.int64)).to(torch.float32).clamp_min(0.0).reshape(1, 1, 1)
            z_live_ratio = (1.0 - n_pad * torch.exp(-sa3_lse[:, :, :seq_len])).clamp_min(1e-4)
            corrected = (sa3_out[:, :, :seq_len].to(torch.float32) / z_live_ratio.unsqueeze(-1)).to(q.dtype)
            return torch.where(active_mask.view(1, seq_len, 1, 1), corrected.transpose(1, 2).contiguous(), 0)

        if attn_mode == "varlen":
            from torch.nn.attention.varlen import varlen_attn_out

            assert cu_seqlens is not None
            q3 = q.squeeze(0).contiguous()
            k3 = k.squeeze(0).contiguous()
            v3 = v.squeeze(0).contiguous()
            attn_out = torch.zeros_like(q3)
            varlen_attn_out(attn_out, q3, k3, v3, cu_seqlens, cu_seqlens, seq_len, seq_len)
            return attn_out.unsqueeze(0)

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=cpu_attn_mask,
            is_causal=False,
        ).transpose(1, 2)
        return torch.where(active_mask.view(1, seq_len, 1, 1), attn_out, 0)

    def predict_velocities(
        self,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor,
        cond_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        text_length: torch.Tensor,
        t_video: torch.Tensor,
        t_audio: torch.Tensor,
        *,
        ref_first_frame: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
        keyframe_noise: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        video_frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MiniMax-H3 transformer forward and return `(video_velocity, audio_velocity)` in FP32."""
        device = video_latents.device
        tr = self.transformer
        v_idx = self._select_variant_index(image_width, image_height, video_frames)
        live_text = text_length.to(device=device, dtype=torch.int64).reshape(1).clamp(0, self.max_cond_tokens)
        has_ref = (
            has_ref_image.to(device=device, dtype=torch.bool).reshape(1)
            if has_ref_image is not None
            else torch.zeros((1,), dtype=torch.bool, device=device)
        )
        active_len = self.audio_rows + self.video_tokens + torch.where(
            has_ref, self.keyframe_tokens + live_text, live_text
        )
        active_mask = self.seq_arange < active_len

        # 1. Select variant base rotary grids and shift media time origin by `live_text`.
        shift_t = live_text.to(torch.float32).view(1, 1)
        a_pos_base = self.audio_pos_table.index_select(0, v_idx).squeeze(0)
        v_pos_base = self.video_pos_table.index_select(0, v_idx).squeeze(0)
        k_pos_base = self.keyframe_pos_table.index_select(0, v_idx).squeeze(0)

        a_pos = torch.stack((a_pos_base[:, 0] + shift_t.squeeze(0), a_pos_base[:, 1], a_pos_base[:, 2]), dim=-1)
        v_pos = torch.stack((v_pos_base[:, 0] + shift_t.squeeze(0), v_pos_base[:, 1], v_pos_base[:, 2]), dim=-1)
        k_pos = torch.stack((k_pos_base[:, 0] + shift_t.squeeze(0), k_pos_base[:, 1], k_pos_base[:, 2]), dim=-1)

        cond_pos_ref = torch.cat((k_pos, self.text_pos_base), dim=0)
        cond_pos_noref = torch.cat((self.text_pos_base, self.zero_f0_pos), dim=0)
        cond_pos = torch.where(has_ref.view(1, 1), cond_pos_ref, cond_pos_noref)
        position_ids = torch.cat((a_pos, v_pos, cond_pos), dim=0)
        rotary_emb = tr.rope(position_ids)

        # 2. Build contiguous packed `[target_audio | target_video | cond_block]` embeddings, tags, timestep indices.
        proj_in_dtype = tr.proj_in.weight.dtype
        audio_in_dtype = tr.audio_proj_in.weight.dtype
        block_dtype = cond_embeds.dtype

        audio_embeds = tr.audio_proj_in(audio_latents.to(audio_in_dtype)).to(block_dtype)
        video_embeds = tr.proj_in(video_latents.to(proj_in_dtype)).to(block_dtype)

        if ref_first_frame is not None:
            ref_slice = ref_first_frame[:, : self.keyframe_tokens].to(torch.float32)
            if keyframe_noise is not None:
                noised_ref = self.noise_aug_t * ref_slice + self.one_minus_noise_aug_t * keyframe_noise[
                    :, : self.keyframe_tokens
                ].to(torch.float32)
            else:
                noised_ref = ref_slice
            keyframe_embeds = tr.proj_in(noised_ref.to(proj_in_dtype)).to(block_dtype)
        else:
            keyframe_embeds = torch.zeros((1, self.keyframe_tokens, self.hidden_size), dtype=block_dtype, device=device)

        zero_f0_embeds = torch.zeros((1, self.keyframe_tokens, self.hidden_size), dtype=block_dtype, device=device)
        cond_block_ref = torch.cat((keyframe_embeds, cond_embeds), dim=1)
        cond_block_noref = torch.cat((cond_embeds, zero_f0_embeds), dim=1)
        cond_block = torch.where(has_ref.view(1, 1, 1), cond_block_ref, cond_block_noref)

        hidden_states = torch.cat((audio_embeds, video_embeds, cond_block), dim=1)
        hidden_states = torch.where(active_mask.view(1, self.sequence_length, 1), hidden_states, 0)

        t_tags = text_token_tags.reshape(self.max_cond_tokens).to(device=device, dtype=torch.int64)
        cond_tags_ref = torch.cat((self.keyframe_tags, t_tags), dim=0)
        cond_tags_noref = torch.cat((t_tags, self.pad_f0_tags), dim=0)
        cond_tags = torch.where(has_ref, cond_tags_ref, cond_tags_noref)
        token_tags = torch.cat((self.audio_tags, self.video_tags, cond_tags), dim=0)

        cond_t_ref = torch.cat((self.keyframe_t_idx, self.cond_t_idx), dim=0)
        cond_t_noref = torch.cat((self.cond_t_idx, self.zero_f0_t_idx), dim=0)
        cond_t_idx = torch.where(has_ref, cond_t_ref, cond_t_noref)
        timestep_indices = torch.cat((self.audio_t_idx, self.video_t_idx, cond_t_idx), dim=0)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        # 3. Fixed 3-entry timestep embedding `[t_video, t_audio, max(t_video, keyframe_noise_aug)]`.
        tv = t_video.to(device=device, dtype=torch.float32).reshape(1)
        ta = t_audio.to(device=device, dtype=torch.float32).reshape(1)
        tk = torch.maximum(tv, torch.full_like(tv, self.keyframe_noise_aug))
        timestep = torch.cat((tv, ta, tk), dim=0)
        time_dtype = tr.time_embedder.linear_1.weight.dtype
        temb = tr.time_embedder(tr.time_proj(timestep).to(time_dtype))

        # 4. Run 50 transformer blocks with shared attention scratch buffers.
        attn_mode = self._resolved_attention_mode(device, hidden_states.dtype)
        cu_seqlens: torch.Tensor | None = None
        skip_softmax_thr: torch.Tensor | None = None
        cpu_attn_mask: torch.Tensor | None = None
        lse_buf: torch.Tensor | None = None
        attn_out_buf: torch.Tensor | None = None
        if attn_mode == "skip-sparse":
            cu_seqlens = torch.cat((self.zero_i32, active_len.to(torch.int32)), dim=0).contiguous()
            if self.skip_softmax_scale_factor is not None:
                skip_softmax_thr = (
                    self.skip_softmax_scale_t / active_len.to(torch.float32).clamp_min(1.0)
                ).reshape(1).contiguous()
            attn_out_buf = torch.empty(
                (self.sequence_length, self.num_heads, self.head_dim), dtype=hidden_states.dtype, device=device
            )
        elif attn_mode == "trtllm":
            lse_buf = torch.empty((1, self.sequence_length, self.num_heads, 2), dtype=torch.float32, device=device)
            attn_out_buf = torch.empty(
                (1, self.sequence_length, self.num_heads, self.head_dim), dtype=hidden_states.dtype, device=device
            )
        elif attn_mode == "sa3":
            padded_seq = ((self.sequence_length + 127) // 128) * 128
            lse_buf = torch.empty((1, self.num_heads, padded_seq), dtype=torch.float32, device=device)
            attn_out_buf = torch.empty(
                (1, self.num_heads, padded_seq, self.head_dim), dtype=hidden_states.dtype, device=device
            )
        elif attn_mode == "varlen":
            cu_seqlens = torch.cat((self.zero_i32, active_len.to(torch.int32)), dim=0).contiguous()
        else:
            eye = torch.eye(self.sequence_length, dtype=torch.bool, device=device)
            cpu_attn_mask = ((active_mask[:, None] & active_mask[None, :]) | eye).view(
                1, 1, self.sequence_length, self.sequence_length
            )

        mask3 = active_mask.view(1, self.sequence_length, 1)
        for block in tr.transformer_blocks:
            adaln_lin = block.adaln_proj.linear
            adaln_dtype = adaln_lin.weight.dtype if isinstance(getattr(adaln_lin, "weight", None), torch.Tensor) else block_dtype
            mod = adaln_lin(F.silu(temb).to(adaln_dtype)).view(-1, 6 * self.hidden_size)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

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

            attn_out = self._run_block_attention(
                q,
                k,
                v,
                attn_mode=attn_mode,
                active_len=active_len,
                active_mask=active_mask,
                cu_seqlens=cu_seqlens,
                skip_softmax_thr=skip_softmax_thr,
                cpu_attn_mask=cpu_attn_mask,
                lse_buf=lse_buf,
                out_buf=attn_out_buf,
            )
            attn_flat = attn_out.flatten(2, 3).type_as(q)
            attn_proj = attn.to_out[0](attn_flat)
            hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_proj

            residual = hidden_states
            norm_h2 = block.norm2(hidden_states)
            norm_h2 = norm_h2 * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(
                0, adaln_indices
            )
            norm_h2 = torch.where(mask3, norm_h2, 0)
            ff_out = block.ff(norm_h2)
            hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * ff_out

        # 5. Final norm and per-modality FP32 output heads on target audio/video rows only.
        target_hidden = hidden_states[:, : self.audio_rows + self.video_tokens]
        norm_out_lin = tr.norm_out.linear
        norm_out_dtype = (
            norm_out_lin.weight.dtype
            if isinstance(getattr(norm_out_lin, "weight", None), torch.Tensor)
            else block_dtype
        )
        out_shift, out_scale = norm_out_lin(F.silu(temb).to(norm_out_dtype)).chunk(2, dim=-1)
        normed_target = tr.norm_out.norm(target_hidden)
        normed_target = normed_target * (1.0 + out_scale.index_select(0, self.target_t_idx)) + out_shift.index_select(
            0, self.target_t_idx
        )
        head_dtype = tr.proj_out.weight.dtype
        normed_target = normed_target.to(head_dtype)
        audio_vel = tr.audio_proj_out(normed_target[:, : self.audio_rows]).to(torch.float32)
        video_vel = tr.proj_out(normed_target[:, self.audio_rows :]).to(torch.float32)
        return video_vel, audio_vel

    def forward(
        self,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor,
        cond_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        text_length: torch.Tensor,
        step_index: torch.Tensor,
        total_steps: torch.Tensor,
        *,
        flow_shift: float | torch.Tensor = DEFAULT_FLOW_SHIFT,
        audio_flow_shift: float | torch.Tensor = DEFAULT_AUDIO_FLOW_SHIFT,
        ref_first_frame: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
        keyframe_noise: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        video_frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict joint A/V velocities and apply one FP32 data-ward Euler `"blend"` step."""
        device = video_latents.device
        v_shift_raw = (
            flow_shift.to(device=device, dtype=torch.float32)
            if isinstance(flow_shift, torch.Tensor)
            else torch.full((1,), float(flow_shift), dtype=torch.float32, device=device)
        )
        a_shift = (
            audio_flow_shift.to(device=device, dtype=torch.float32)
            if isinstance(audio_flow_shift, torch.Tensor)
            else torch.full((1,), float(audio_flow_shift), dtype=torch.float32, device=device)
        )
        v_shift = resolve_video_flow_shift_on_device(v_shift_raw, total_steps)

        t_video, v_sig_cur, v_sig_nxt = minimax_h3_sigma_pair_on_device(step_index, total_steps, v_shift)
        t_audio, a_sig_cur, a_sig_nxt = minimax_h3_sigma_pair_on_device(step_index, total_steps, a_shift)

        video_vel, audio_vel = self.predict_velocities(
            video_latents,
            audio_latents,
            cond_embeds,
            text_token_tags,
            text_length,
            t_video,
            t_audio,
            ref_first_frame=ref_first_frame,
            has_ref_image=has_ref_image,
            keyframe_noise=keyframe_noise,
            image_width=image_width,
            image_height=image_height,
            video_frames=video_frames,
        )
        next_video = minimax_h3_euler_blend_step(video_latents, video_vel, t_video, v_sig_cur, v_sig_nxt)
        next_audio = minimax_h3_euler_blend_step(audio_latents, audio_vel, t_audio, a_sig_cur, a_sig_nxt)
        return next_video, next_audio


class MiniMaxH3AudioVideoDecoder(nn.Module):
    """Joint Video (`VIDEO_NV12_U8`) + 32 kHz Stereo Audio (`AUDIO_PCM_F32`) decoder for one variant."""

    def __init__(
        self,
        vae: AutoencoderKLMiniMaxH3,
        audio_vae: AutoencoderKLMiniMaxH3Audio,
        *,
        variant: VideoVariant,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        fps: float = float(VIDEO_FPS),
        pixel_mean: tuple[float, float, float] = IMAGENET_PIXEL_MEAN,
        pixel_std: tuple[float, float, float] = IMAGENET_PIXEL_STD,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.audio_vae = audio_vae
        self.variant = variant
        self.patch_size = tuple(int(p) for p in patch_size)
        self.spatial_compression = int(vae.spatial_compression_ratio)
        self.latent_channels = int(vae.config.latent_channels)
        self.latent_height = variant.height // self.spatial_compression
        self.latent_width = variant.width // self.spatial_compression
        self.num_latent_frames = video_variant_latent_frames(
            variant,
            frames_per_chunk=int(vae.config.clip_length),
            latents_per_chunk=int(vae.tokens_chunk_size),
        )
        self.video_tokens = (
            self.num_latent_frames
            * (self.latent_height // self.patch_size[1])
            * (self.latent_width // self.patch_size[2])
        )
        self.num_audio_latents = video_variant_audio_latents(
            variant, fps=fps, latents_per_second=AUDIO_LATENTS_PER_SECOND
        )
        self.audio_rows = self.num_audio_latents * AUDIO_CHANNELS
        self.audio_samples = self.num_audio_latents * int(getattr(audio_vae, "hop_length", AUDIO_HOP_LENGTH))

        device = next(vae.parameters()).device
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(vae.config.latents_std, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_mean",
            torch.tensor(pixel_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(pixel_std, dtype=torch.float32, device=device).view(1, 3, 1, 1, 1),
            persistent=False,
        )

        audio_mean = audio_vae.config.latents_mean or [0.0] * AUDIO_LATENT_CHANNELS
        audio_std = audio_vae.config.latents_std or [1.0] * AUDIO_LATENT_CHANNELS
        self.register_buffer(
            "audio_latents_mean",
            torch.tensor(audio_mean, dtype=torch.float32, device=device).view(1, -1, 1),
            persistent=False,
        )
        self.register_buffer(
            "audio_latents_std",
            torch.tensor(audio_std, dtype=torch.float32, device=device).view(1, -1, 1),
            persistent=False,
        )

    def forward(
        self,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode packed `(1, V, 96)` video and `(1, A, 32)` audio latents into `(nv12, pcm_f32)`."""
        z_video = unpatchify_minimax_video_latents(
            video_latents,
            num_latent_frames=self.num_latent_frames,
            latent_height=self.latent_height,
            latent_width=self.latent_width,
            latent_channels=self.latent_channels,
            patch_size=self.patch_size,
        )
        z_video = z_video.to(torch.float32) * self.latents_std + self.latents_mean
        rgb_imagenet = self.vae.decode(z_video, return_dict=False)[0]
        rgb_01 = (rgb_imagenet.to(torch.float32) * self.pixel_std + self.pixel_mean).clamp(0.0, 1.0)
        nv12 = zero_one_rgb_to_nv12_bt709_limited(rgb_01)

        z_audio = unpack_minimax_audio_latents(
            audio_latents,
            num_audio_latents=self.num_audio_latents,
            audio_channels=AUDIO_CHANNELS,
        )
        z_audio = z_audio.to(torch.float32) * self.audio_latents_std + self.audio_latents_mean
        wav_mono_batch = self.audio_vae.decode(z_audio, return_dict=False)[0]  # [2, 1, samples]
        pcm = wav_mono_batch.to(torch.float32).permute(1, 0, 2).contiguous()  # [1, 2, samples]
        return nv12, pcm
