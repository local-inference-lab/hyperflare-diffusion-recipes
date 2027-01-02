# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and joint A/V DECODE modules for LTX-2.5 (`/v1/videos`).

Wraps upstream `transformers` (`Gemma4UnifiedTextModel`) and `diffusers`
(`LTX2TextConnectors`, `LTX2VideoTransformer3DModel`, `AutoencoderKLLTX2Video`,
`AutoencoderKLLTX2Audio`, `LTX2VocoderWithBWE`, `FlowMatchEulerDiscreteScheduler`)
with static shapes and zero host-device synchronization:

- `LTX25VisionEncoder` + `PreparedLTX25VisionGeneration` (`VISION`): reconstructs
  Helios `MaxSidePatchMerge` `16x16` CHW `[-1, 1]` patches on device, resamples to
  each unique `(width, height)` video canvas via `F.grid_sample`, encodes the
  first-frame latent `z_0` through `AutoencoderKLLTX2Video.encode(...).latent_dist.mode()`,
  normalizes by `(z_0 - latents_mean) * scaling_factor / latents_std`, packs to
  `((H // 32) * (W // 32), video_patch_dim)`, and publishes into `LTX25VisionState`.
- `LTX25TextEncoder` (`DIFFUSION_ENCODE`): strips any row-broken `<|image*>`
  visual placeholder spans on device, left-pads surviving prompt tokens with
  `pad_token_id` (`0`) to `max_text_seq_len` (`1024`), runs the pruned text-only
  `Gemma4UnifiedTextModel` (`use_cache=False, output_hidden_states=True`), stacks
  and flattens all `num_layers + 1` hidden states, and runs `LTX2TextConnectors`
  (`padding_side="left"`) producing video and audio prompt conditioning.
- `LTX25Denoiser` (`DIFFUSION_DENOISE`): consolidates video variants sharing the
  same `(video_tokens, audio_tokens)` pair onto one graph, selects precomputed 3-D
  `video_coords` on device from `(image_width, image_height, video_frames)`,
  pins frame-0 video tokens to `z_0` and zeroes frame-0 `video_timestep` when
  `has_ref_image == 1`, runs single-pass unguided `LTX2VideoTransformer3DModel`
  (`use_cross_timestep=True`), and applies one exact FP32 Euler flow-matching step
  over `DISTILLED_SIGMA_VALUES` on both video and audio latents.
- `LTX25AudioVideoDecoder` (`DIFFUSION_DECODE`): denormalizes and decodes 3-D video
  latents through `AutoencoderKLLTX2Video.decode` into BT.709 limited-range NV12
  `uint8[1, T, H * 3 // 2, W]`, and denormalizes and decodes audio latents through
  `AutoencoderKLLTX2Audio.decode` + `LTX2VocoderWithBWE` into `48 kHz` stereo
  planar PCM `float32[1, 2, audio_samples]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from diffusers.models.autoencoders import (
    AutoencoderKLLTX2Audio,
    AutoencoderKLLTX2Video,
    LTX2Vocoder,
    LTX2VocoderWithBWE,
)
from diffusers.models.condition_embedders import LTX2TextConnectors
from diffusers.models.transformers import LTX2VideoTransformer3DModel
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextModel,
)

from hyperflare_diffusion_recipes.components.nv12 import (
    unit_range_rgb_to_nv12_bt709_limited,
)
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.parameters import VideoVariant
from hyperflare_diffusion_recipes.recipes.ltx25.recipe import (
    AUDIO_OUTPUT_SAMPLE_RATE,
    DISTILLED_SIGMA_VALUES,
    MAX_TEXT_SEQ_LEN,
    VIDEO_FPS,
    VIDEO_PACKED_DIM,
    VISION_PATCH_FEATURES,
    VISION_PATCH_SIZE,
    video_variant_audio_samples,
    video_variant_audio_tokens,
)

# Max patch grid side for 16x16 patches at max_image_size <= 1280 (`84 * 16 = 1344 px`).
_UNPATCH_MAX_GRID_SIDE = 84
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * VISION_PATCH_SIZE  # 1344 px.


def _normalize_step_index(step_index: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    if not isinstance(step_index, torch.Tensor):
        raise TypeError(f"step_index must be int or torch.Tensor, got {type(step_index).__name__}")
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


def pack_ltx2_video_latents(
    latents: torch.Tensor,
    *,
    patch_size: int = 1,
    patch_size_t: int = 1,
) -> torch.Tensor:
    """Pack `(B, C, F, H, W)` into `(B, (F // p_t) * (H // p) * (W // p), C * p_t * p * p)`.

    Matches `LTX2Pipeline._pack_latents` bit-for-bit.
    """
    if latents.ndim != 5:
        raise ValueError(f"expected 5-D LTX2 video latents (B, C, F, H, W), got {tuple(latents.shape)}")
    batch_size, num_channels, num_frames, height, width = latents.shape
    if num_frames % patch_size_t or height % patch_size or width % patch_size:
        raise ValueError(
            f"latent shape ({num_frames}, {height}, {width}) must be divisible by ({patch_size_t}, {patch_size}, {patch_size})"
        )
    ppf = num_frames // patch_size_t
    pph = height // patch_size
    ppw = width // patch_size
    return (
        latents.reshape(batch_size, num_channels, ppf, patch_size_t, pph, patch_size, ppw, patch_size)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .flatten(4, 7)
        .flatten(1, 3)
        .contiguous()
    )


def unpack_ltx2_video_latents(
    latents: torch.Tensor,
    *,
    num_frames: int,
    height: int,
    width: int,
    patch_size: int = 1,
    patch_size_t: int = 1,
) -> torch.Tensor:
    """Unpack `(B, S, D)` back into `(B, C, F, H, W)` matching `LTX2Pipeline._unpack_latents`.

    `num_frames`, `height`, and `width` denote post-patch token grid counts `(F // p_t, H // p, W // p)`.
    """
    if latents.ndim != 3:
        raise ValueError(f"expected 3-D packed LTX2 video latents, got {tuple(latents.shape)}")
    batch_size = latents.shape[0]
    return (
        latents.reshape(batch_size, num_frames, height, width, -1, patch_size_t, patch_size, patch_size)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .flatten(6, 7)
        .flatten(4, 5)
        .flatten(2, 3)
        .contiguous()
    )


def pack_ltx2_audio_latents(latents: torch.Tensor) -> torch.Tensor:
    """Pack `(B, C, L, M)` audio spectrogram latents into `(B, L, C * M)` matching `LTX2Pipeline._pack_audio_latents`."""
    if latents.ndim != 4:
        raise ValueError(f"expected 4-D LTX2 audio latents (B, C, L, M), got {tuple(latents.shape)}")
    return latents.transpose(1, 2).flatten(2, 3).contiguous()


def unpack_ltx2_audio_latents(
    latents: torch.Tensor,
    *,
    latent_length: int,
    num_mel_bins: int,
) -> torch.Tensor:
    """Unpack `(B, L, C * M)` audio latents into `(B, C, L, M)` matching `LTX2Pipeline._unpack_audio_latents`."""
    if latents.ndim != 3 or latents.shape[1] != latent_length:
        raise ValueError(
            f"expected 3-D packed audio latents (B, {latent_length}, C * {num_mel_bins}), got {tuple(latents.shape)}"
        )
    return latents.unflatten(2, (-1, num_mel_bins)).transpose(1, 2).contiguous()


def build_ltx25_distilled_schedule(
    sigmas: Sequence[float] = DISTILLED_SIGMA_VALUES,
    *,
    num_train_timesteps: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build float32 `(sigmas, timesteps)` matching `FlowMatchEulerDiscreteScheduler` (`use_dynamic_shifting=False`).

    `sigmas` has length `len(DISTILLED_SIGMA_VALUES) + 1` ending at `0.0`, and
    `timesteps` has length `len(DISTILLED_SIGMA_VALUES)` scaled by `num_train_timesteps`.
    """
    if len(sigmas) < 1:
        raise ValueError("sigmas must be non-empty")
    active = torch.tensor([float(s) for s in sigmas], dtype=torch.float32)
    full_sigmas = torch.cat((active, torch.zeros((1,), dtype=torch.float32)))
    timesteps = active * float(num_train_timesteps)
    return full_sigmas.contiguous(), timesteps.contiguous()


@dataclass
class LTX25VisionState:
    """Recipe-private device storage for per-slot normalized LTX-2.5 first-frame `z_0` latents."""

    feature_slots: int
    request_slots: int
    canvases: tuple[tuple[int, int], ...]
    generation: torch.Tensor     # int64[request_slots]
    count: torch.Tensor          # int32[request_slots]
    feature_slot: torch.Tensor   # int32[1] (bound to ValueSource::ImageFeatureSlot)
    # Pre-encoded normalized first-frame latents per prepared spatial (width, height) canvas:
    # bf16[feature_slots, num_canvases, max_spatial_patches, video_patch_dim].
    ref_latents: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        packed_latent_dim: int = VIDEO_PACKED_DIM,
    ) -> LTX25VisionState:
        canvas_tuple = tuple((int(w), int(h)) for w, h in canvases)
        if not canvas_tuple:
            raise ValueError("LTX25VisionState requires at least one spatial canvas")
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            canvases=canvas_tuple,
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            ref_latents=torch.zeros(
                (feature_slots, len(canvas_tuple), max_spatial_patches, packed_latent_dim),
                dtype=dtype,
                device=device,
            ),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.ref_latents.zero_()

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.feature_slot)


@dataclass(frozen=True)
class LTX25VisionInputs:
    """Device upload buffers matching Helios `ImageLayoutKind::RowBroken` (`MaxSidePatchMerge`)."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = 6400,
        patch_features: int = VISION_PATCH_FEATURES,
    ) -> LTX25VisionInputs:
        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, patch_features), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_num_features=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class LTX25VisionEncoder(nn.Module):
    """CUDA-graph-safe `AutoencoderKLLTX2Video` first-frame encoder over row-broken `16x16` CHW patches."""

    def __init__(
        self,
        vae: AutoencoderKLLTX2Video,
        *,
        patch_capacity: int,
        two_stage: bool = False,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        transformer_patch_size: int = 1,
        transformer_patch_size_t: int = 1,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.patch_capacity = int(patch_capacity)
        self.two_stage = two_stage
        self.canvases = tuple((int(w), int(h)) for w, h in canvases)
        self.max_spatial_patches = int(max_spatial_patches)
        self.transformer_patch_size = int(transformer_patch_size)
        self.transformer_patch_size_t = int(transformer_patch_size_t)
        self.scaling_factor = float(vae.config.scaling_factor)

        device = next(vae.encoder.parameters()).device
        self.register_buffer(
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )
        for idx, (w, h) in enumerate(self.canvases):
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
        """Scatter `[P, 768]` CHW `16x16` `[-1, 1]` patches into `[1, 3, 1344, 1344]` without host sync."""
        device = pixels.device
        valid = self.patch_arange < num_patches.reshape(1).to(torch.int64)
        rows = torch.where(valid, position_ids[:, 0].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        cols = torch.where(valid, position_ids[:, 1].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        grid_h = (torch.where(valid, rows, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)
        grid_w = (torch.where(valid, cols, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)

        patches = pixels.view(self.patch_capacity, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE)
        patches = torch.where(valid.view(self.patch_capacity, 1, 1, 1), patches, 0.0)
        sink_cell = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_MAX_GRID_SIDE
        grid_buf = torch.zeros(
            (sink_cell + 1, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE),
            dtype=torch.float32,
            device=device,
        )
        cell_idx = torch.where(valid, rows * _UNPATCH_MAX_GRID_SIDE + cols, sink_cell)
        grid_buf.index_copy_(0, cell_idx, patches)

        canvas = (
            grid_buf[:sink_cell]
            .view(_UNPATCH_MAX_GRID_SIDE, _UNPATCH_MAX_GRID_SIDE, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE)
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
        """Zero-sync bilinear resample of `canvas[:, :, :act_h, :act_w]` onto `(gy, gx)`."""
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

    def encode_single_frame_canvas(self, rgb_m11: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 3, H, W]` in `[-1, 1]` into padded `[max_spatial_patches, D_v]` normalized latents."""
        vae_dtype = next(self.vae.encoder.parameters()).dtype
        video_1f = rgb_m11.unsqueeze(2).to(dtype=vae_dtype)  # [1, 3, 1, H, W]
        z_mode = self.vae.encode(video_1f).latent_dist.mode().to(torch.float32)
        mean = self.vae.latents_mean.view(1, -1, 1, 1, 1).to(device=z_mode.device, dtype=torch.float32)
        std = self.vae.latents_std.view(1, -1, 1, 1, 1).to(device=z_mode.device, dtype=torch.float32)
        z_norm = (z_mode - mean) * self.scaling_factor / std
        packed = pack_ltx2_video_latents(
            z_norm,
            patch_size=self.transformer_patch_size,
            patch_size_t=self.transformer_patch_size_t,
        ).squeeze(0)
        if packed.shape[0] < self.max_spatial_patches:
            pad = packed.new_zeros((self.max_spatial_patches - packed.shape[0], packed.shape[1]))
            packed = torch.cat((packed, pad), dim=0)
        return packed[: self.max_spatial_patches].contiguous()

    def forward(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Stack normalized first-frame latents per canvas, with the optional coarse reference last."""
        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, position_ids, num_patches)
        encoded_per_canvas: list[torch.Tensor] = []
        for idx in range(len(self.canvases)):
            gy = getattr(self, f"canvas_gy_{idx}")
            gx = getattr(self, f"canvas_gx_{idx}")
            sampled = self._sample_active_region(canvas, act_h, act_w, gy, gx)
            encoded = self.encode_single_frame_canvas(sampled)
            if self.two_stage:
                # ENCODE releases the vision slot. Keep a separate VAE reference at each latent resolution.
                half = F.interpolate(sampled, scale_factor=0.5, mode="bilinear", align_corners=False)
                coarse = self.encode_single_frame_canvas(half)[: self.max_spatial_patches // 4]
                encoded = torch.cat((encoded, coarse), dim=0)
            encoded_per_canvas.append(encoded)
        return torch.stack(encoded_per_canvas, dim=0)


class PreparedLTX25VisionGeneration(nn.Module):
    """CUDA-graph-capturable `VISION` forward writing `LTX25VisionState` and completion records."""

    def __init__(
        self,
        encoder: LTX25VisionEncoder,
        inputs: LTX25VisionInputs,
        state: LTX25VisionState,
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
        self.register_buffer("live_one", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_i64", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("err_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("err_bad", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        inp = self.inputs
        st = self.state
        cap = self.encoder.patch_capacity

        raw_slot = inp.vision_slot.reshape(1).to(torch.long)
        raw_fslot = st.feature_slot.reshape(1).to(torch.long)
        gen = inp.vision_generation.reshape(1).to(torch.int64)
        num_p = inp.vision_num_patches.reshape(1).to(torch.int32)
        num_f = inp.vision_num_features.reshape(1).to(torch.int32)
        f_off = inp.vision_feature_offset.reshape(1).to(torch.int32)

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (raw_fslot >= 0)
            & (raw_fslot < st.feature_slots)
            & (gen > 0)
            & (num_p > 0)
            & (num_p <= cap)
            & (num_f > 0)
            & (f_off == 0)
        )
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        safe_fslot = raw_fslot.clamp(0, st.feature_slots - 1)

        encoded = self.encoder(
            inp.vision_pixel_values[:cap],
            inp.vision_position_ids[:cap],
            num_p.clamp(1, cap),
        ).to(dtype=st.ref_latents.dtype)

        cur_lat = st.ref_latents.index_select(0, safe_fslot)
        st.ref_latents.index_copy_(0, safe_fslot, torch.where(valid.view(1, 1, 1, 1), encoded.unsqueeze(0), cur_lat))

        cur_gen = st.generation.index_select(0, safe_slot)
        cur_cnt = st.count.index_select(0, safe_slot)
        st.generation.index_copy_(0, safe_slot, torch.where(valid, gen, cur_gen))
        st.count.index_copy_(0, safe_slot, torch.where(valid, num_f, cur_cnt))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=inp.vision_slot.reshape(1),
            row_generations=gen,
            live_rows=self.live_one,
            consumed_tokens=num_f.to(torch.int64),
            generated_tokens=self.zero_i64,
            status_value=torch.where(valid, self.status_running, self.status_error),
            error_code=torch.where(valid, self.err_none, self.err_bad),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def resolve_gemma4_language_model(
    text_encoder: Gemma4UnifiedForConditionalGeneration | Gemma4UnifiedTextModel | nn.Module,
) -> Gemma4UnifiedTextModel:
    """Extract the inner `Gemma4UnifiedTextModel` from a conditional-generation or base wrapper."""
    if isinstance(text_encoder, Gemma4UnifiedTextModel):
        return text_encoder
    inner = getattr(text_encoder, "model", None)
    if isinstance(inner, Gemma4UnifiedTextModel):
        return inner
    lm = getattr(inner, "language_model", None)
    if isinstance(lm, Gemma4UnifiedTextModel):
        return lm
    raise TypeError(f"unsupported Gemma4 text encoder wrapper {type(text_encoder).__name__}")


class LTX25TextEncoder(nn.Module):
    """Zero-sync CUDA-graph-safe `Gemma4UnifiedTextModel` + `LTX2TextConnectors` wrapper.

    Matches `LTX2Pipeline._get_gemma_prompt_embeds` followed by `LTX2TextConnectors(..., padding_side="left")`.
    """

    def __init__(
        self,
        text_encoder: Gemma4UnifiedForConditionalGeneration | Gemma4UnifiedTextModel | nn.Module,
        connectors: LTX2TextConnectors,
        *,
        max_text_seq_len: int = MAX_TEXT_SEQ_LEN,
        visual_strip_token_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.language_model = resolve_gemma4_language_model(text_encoder)
        self.connectors = connectors
        self.max_text_seq_len = int(max_text_seq_len)
        num_reg = connectors.video_connector.num_learnable_registers
        if num_reg is not None and self.max_text_seq_len % int(num_reg) != 0:
            raise ValueError(
                f"max_text_seq_len ({self.max_text_seq_len}) must be divisible by connector "
                f"num_learnable_registers ({num_reg})"
            )
        self.pad_token_id = int(self.language_model.config.pad_token_id or 0)
        self.video_text_dim = int(connectors.config.video_hidden_dim)
        self.audio_text_dim = int(connectors.config.audio_hidden_dim)

        device = self.language_model.embed_tokens.weight.device
        strip_ids = [int(t) for t in visual_strip_token_ids]
        self.register_buffer(
            "strip_ids",
            torch.tensor(strip_ids, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "out_positions",
            torch.arange(self.max_text_seq_len, dtype=torch.int32, device=device),
            persistent=False,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.strip_ids,) if self.strip_ids.numel() > 0 else ()

    def encode_left_padded(
        self,
        left_padded_ids: torch.Tensor,
        left_attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run `Gemma4UnifiedTextModel` (`use_cache=False`) + `LTX2TextConnectors` on `[B, S]` left-padded inputs."""
        lm_out = self.language_model(
            input_ids=left_padded_ids,
            attention_mask=left_attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        stacked = torch.stack(lm_out.hidden_states, dim=-1).flatten(2, 3)
        target_dtype = self.language_model.embed_tokens.weight.dtype
        video_embeds, audio_embeds, binary_mask = self.connectors(
            stacked.to(dtype=target_dtype),
            left_attention_mask,
            padding_side="left",
        )
        return video_embeds.contiguous(), audio_embeds.contiguous(), binary_mask.to(torch.int32).contiguous()

    def forward(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        vision_token_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strip visual placeholder tokens, left-pad to `max_text_seq_len`, and encode via Gemma4 + Connectors."""
        t_in = int(raw_ids.shape[0])
        s_max = self.max_text_seq_len
        device = raw_ids.device

        pos = torch.arange(t_in, dtype=torch.int32, device=device)
        live = pos < raw_len.reshape(1).to(torch.int32).clamp(0, t_in)
        is_vis = torch.zeros_like(live)
        if vision_token_indices is not None:
            is_vis = is_vis | (vision_token_indices[:t_in] >= 0)
        if self.strip_ids.numel() > 0:
            is_vis = is_vis | (raw_ids[:t_in].unsqueeze(-1) == self.strip_ids.unsqueeze(0)).any(dim=-1)

        keep = live & (~is_vis)
        order = torch.argsort((~keep).to(torch.int32), dim=0, stable=True)
        compacted = raw_ids.index_select(0, order).to(torch.long)

        s_src = min(t_in, s_max)
        clean_len = keep.sum(dtype=torch.int32).clamp(0, s_src)  # [1] if reshaped
        pad_len = s_max - clean_len
        is_valid = self.out_positions >= pad_len
        src_idx = (self.out_positions - pad_len).clamp(0, max(0, s_src - 1)).to(torch.long)
        gathered = compacted[:s_src].index_select(0, src_idx)

        left_ids = torch.where(is_valid, gathered, self.pad_token_id).unsqueeze(0)
        left_mask = is_valid.to(torch.long).unsqueeze(0)
        video_embeds, audio_embeds, conn_mask = self.encode_left_padded(left_ids, left_mask)
        return video_embeds, audio_embeds, conn_mask, clean_len.reshape(1, 1)


class LTX25Denoiser(nn.Module):
    """CUDA-graph-safe joint Audio+Video `LTX2VideoTransformer3DModel` distilled Euler denoiser."""

    def __init__(
        self,
        transformer: LTX2VideoTransformer3DModel,
        *,
        variants: Sequence[VideoVariant],
        max_spatial_patches: int,
        sigmas: Sequence[float] = DISTILLED_SIGMA_VALUES,
        num_train_timesteps: int = 1000,
        vae_spatial_compression: int = 32,
        vae_temporal_compression: int = 8,
        fps: float = float(VIDEO_FPS),
        audio_sample_rate: int = 16_000,
        audio_hop_length: int = 160,
        audio_temporal_compression: int = 4,
    ) -> None:
        super().__init__()
        if not variants:
            raise ValueError("LTX25Denoiser requires at least one VideoVariant")

        self.transformer = transformer
        self.variants = tuple(variants)
        self.max_spatial_patches = int(max_spatial_patches)
        self.fps = float(fps)

        cfg = transformer.config
        self.patch_size = int(cfg.patch_size)
        self.patch_size_t = int(cfg.patch_size_t)
        self.video_dim = int(cfg.in_channels)
        self.audio_dim = int(cfg.audio_in_channels)

        geoms: list[tuple[int, int]] = []
        for v in self.variants:
            t_lat = (v.frames - 1) // vae_temporal_compression + 1
            h_lat = v.height // vae_spatial_compression
            w_lat = v.width // vae_spatial_compression
            v_toks = (t_lat // self.patch_size_t) * (h_lat // self.patch_size) * (w_lat // self.patch_size)
            a_toks = video_variant_audio_tokens(
                v,
                fps=self.fps,
                audio_sample_rate=audio_sample_rate,
                audio_hop_length=audio_hop_length,
                audio_temporal_compression=audio_temporal_compression,
            )
            geoms.append((v_toks, a_toks))
        if len(set(geoms)) != 1:
            raise ValueError(f"all variants in one LTX25Denoiser must share (video_tokens, audio_tokens), got {geoms}")
        self.video_tokens, self.audio_tokens = geoms[0]

        device = next(transformer.parameters()).device
        sigmas_f32, timesteps_f32 = build_ltx25_distilled_schedule(
            sigmas=sigmas, num_train_timesteps=num_train_timesteps
        )
        self.num_steps = int(timesteps_f32.numel())
        self.register_buffer("sigmas", sigmas_f32.to(device=device), persistent=False)
        self.register_buffer("timesteps", timesteps_f32.to(device=device), persistent=False)

        v_coords_list: list[torch.Tensor] = []
        geom_rows: list[list[int]] = []
        f0_counts: list[int] = []
        for v in self.variants:
            t_lat = (v.frames - 1) // vae_temporal_compression + 1
            h_lat = v.height // vae_spatial_compression
            w_lat = v.width // vae_spatial_compression
            vc = transformer.rope.prepare_video_coords(1, t_lat, h_lat, w_lat, device, fps=self.fps)
            v_coords_list.append(vc.squeeze(0).contiguous())  # [3, video_tokens, 2]
            geom_rows.append([v.width, v.height, v.frames])
            f0_counts.append((h_lat // self.patch_size) * (w_lat // self.patch_size))

        ac = transformer.audio_rope.prepare_audio_coords(1, self.audio_tokens, device)
        self.register_buffer("video_coords_table", torch.stack(v_coords_list, dim=0), persistent=False)
        self.register_buffer("audio_coords", ac.contiguous(), persistent=False)
        self.register_buffer(
            "variant_geom",
            torch.tensor(geom_rows, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "variant_f0_tokens",
            torch.tensor(f0_counts, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "video_token_arange",
            torch.arange(self.video_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.variant_geom, self.variant_f0_tokens)

    def _select_variant_index(
        self,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
        video_frames: torch.Tensor,
    ) -> torch.Tensor:
        if len(self.variants) == 1:
            return torch.zeros((1,), dtype=torch.int64, device=image_width.device)
        target = torch.stack(
            (
                image_width.reshape(1).to(torch.int32),
                image_height.reshape(1).to(torch.int32),
                video_frames.reshape(1).to(torch.int32),
            ),
            dim=-1,
        )
        matches = (self.variant_geom == target).all(dim=-1).to(torch.int32)
        return matches.argmax(dim=0, keepdim=True).to(torch.int64)

    @staticmethod
    def _euler_step_ltx2(
        sample: torch.Tensor,
        velocity: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
    ) -> torch.Tensor:
        """Reproduce `LTX2Pipeline` FP32 `convert_velocity_to_x0 -> convert_x0_to_velocity -> scheduler.step`."""
        s_f32 = sample.to(torch.float32)
        v_f32 = velocity.to(torch.float32)
        sig = sigma.reshape(1, 1, 1)
        sig_next = sigma_next.reshape(1, 1, 1)
        x0 = s_f32 - v_f32 * sig
        v_rt = (s_f32 - x0) / sig
        return s_f32 + (sig_next - sig) * v_rt

    def forward(
        self,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor,
        ref_first_frame: torch.Tensor,
        has_ref_image: torch.Tensor,
        video_prompt_embeds: torch.Tensor,
        audio_prompt_embeds: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        step_index: int | torch.Tensor,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
        video_frames: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one distilled unguided joint Audio+Video DiT pass and FP32 Euler update."""
        device = video_latents.device
        model_dtype = video_prompt_embeds.dtype
        v_idx = self._select_variant_index(image_width, image_height, video_frames)
        v_coords = self.video_coords_table.index_select(0, v_idx)  # [1, 3, video_tokens, 2]
        f0_count = self.variant_f0_tokens.index_select(0, v_idx).reshape(1)

        is_i2v = has_ref_image.reshape(1) > 0
        is_frame0_tok = is_i2v.view(1, 1) & (self.video_token_arange.unsqueeze(0) < f0_count.unsqueeze(1))

        if ref_first_frame.shape[1] < self.video_tokens:
            ref_padded = F.pad(ref_first_frame, (0, 0, 0, self.video_tokens - ref_first_frame.shape[1]))
        else:
            ref_padded = ref_first_frame[:, : self.video_tokens]
        ref_padded_f32 = ref_padded.to(torch.float32)

        video_cur = torch.where(is_frame0_tok.unsqueeze(-1), ref_padded_f32, video_latents.to(torch.float32))
        audio_cur = audio_latents.to(torch.float32)

        idx = _normalize_step_index(step_index, device).clamp(0, self.num_steps - 1)
        t_scalar = self.timesteps.index_select(0, idx)  # [1]
        sigma_cur = self.sigmas.index_select(0, idx)
        sigma_next = self.sigmas.index_select(0, idx + 1)

        t_expanded = t_scalar.reshape(1, 1).expand(1, self.video_tokens)
        video_timestep = torch.where(is_frame0_tok, torch.zeros_like(t_expanded), t_expanded)
        attn_mask = prompt_attention_mask.to(torch.int64)

        vel_video, vel_audio = self.transformer(
            hidden_states=video_cur.to(dtype=model_dtype),
            audio_hidden_states=audio_cur.to(dtype=model_dtype),
            encoder_hidden_states=video_prompt_embeds,
            audio_encoder_hidden_states=audio_prompt_embeds.to(dtype=model_dtype),
            timestep=video_timestep,
            audio_timestep=t_scalar,
            sigma=t_scalar,
            encoder_attention_mask=attn_mask,
            audio_encoder_attention_mask=attn_mask,
            video_coords=v_coords,
            audio_coords=self.audio_coords,
            isolate_modalities=False,
            spatio_temporal_guidance_blocks=None,
            perturbation_mask=None,
            use_cross_timestep=True,
            return_dict=False,
        )

        stepped_video = self._euler_step_ltx2(video_cur, vel_video, sigma_cur, sigma_next)
        next_video = torch.where(is_frame0_tok.unsqueeze(-1), ref_padded_f32, stepped_video)
        next_audio = self._euler_step_ltx2(audio_cur, vel_audio, sigma_cur, sigma_next)
        return next_video.contiguous(), next_audio.contiguous()


class LTX25AudioVideoDecoder(nn.Module):
    """CUDA-graph-safe joint `AutoencoderKLLTX2Video` + `AutoencoderKLLTX2Audio` + `LTX2VocoderWithBWE` decoder."""

    def __init__(
        self,
        vae: AutoencoderKLLTX2Video,
        audio_vae: AutoencoderKLLTX2Audio,
        vocoder: LTX2Vocoder | LTX2VocoderWithBWE,
        *,
        variant: VideoVariant,
        transformer_patch_size: int = 1,
        transformer_patch_size_t: int = 1,
        fps: int = VIDEO_FPS,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.audio_vae = audio_vae
        self.vocoder = vocoder
        self.variant = variant
        self.patch_size = int(transformer_patch_size)
        self.patch_size_t = int(transformer_patch_size_t)
        self.fps = int(fps)

        v_spatial = int(vae.spatial_compression_ratio)
        v_temporal = int(vae.temporal_compression_ratio)
        self.t_lat = (variant.frames - 1) // v_temporal + 1
        self.h_lat = variant.height // v_spatial
        self.w_lat = variant.width // v_spatial
        self.ppf = self.t_lat // self.patch_size_t
        self.pph = self.h_lat // self.patch_size
        self.ppw = self.w_lat // self.patch_size
        self.f0_tokens = self.pph * self.ppw
        self.video_tokens = self.ppf * self.f0_tokens
        self.scaling_factor = float(vae.config.scaling_factor)

        a_sr = int(audio_vae.config.sample_rate)
        a_hop = int(audio_vae.config.mel_hop_length)
        a_tcomp = int(audio_vae.temporal_compression_ratio)
        a_mcomp = int(audio_vae.mel_compression_ratio)
        self.audio_tokens = video_variant_audio_tokens(
            variant,
            fps=float(self.fps),
            audio_sample_rate=a_sr,
            audio_hop_length=a_hop,
            audio_temporal_compression=a_tcomp,
        )
        self.latent_mel_bins = int(audio_vae.config.mel_bins) // a_mcomp
        self.output_sample_rate = int(getattr(vocoder.config, "output_sampling_rate", AUDIO_OUTPUT_SAMPLE_RATE))
        self.audio_samples = video_variant_audio_samples(
            variant,
            fps=self.fps,
            output_sample_rate=self.output_sample_rate,
        )

        device = next(vae.decoder.parameters()).device
        self.register_buffer(
            "video_token_arange",
            torch.arange(self.video_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )

    def decode_video_nv12(
        self,
        packed_video_latents: torch.Tensor,
        ref_first_frame: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode packed video latents into BT.709 limited-range NV12 `uint8[1, T, H * 3 // 2, W]`."""
        lat = packed_video_latents
        if ref_first_frame is not None and has_ref_image is not None:
            is_f0 = (has_ref_image.reshape(1, 1) > 0) & (self.video_token_arange.unsqueeze(0) < self.f0_tokens)
            if ref_first_frame.shape[1] < self.video_tokens:
                ref_pad = F.pad(ref_first_frame, (0, 0, 0, self.video_tokens - ref_first_frame.shape[1]))
            else:
                ref_pad = ref_first_frame[:, : self.video_tokens]
            lat = torch.where(is_f0.unsqueeze(-1), ref_pad.to(lat.dtype), lat)

        vae_dtype = next(self.vae.decoder.parameters()).dtype
        z_5d = unpack_ltx2_video_latents(
            lat.to(dtype=vae_dtype),
            num_frames=self.ppf,
            height=self.pph,
            width=self.ppw,
            patch_size=self.patch_size,
            patch_size_t=self.patch_size_t,
        )
        mean = self.vae.latents_mean.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=z_5d.dtype)
        std = self.vae.latents_std.view(1, -1, 1, 1, 1).to(device=z_5d.device, dtype=z_5d.dtype)
        z_denorm = (z_5d * std / self.scaling_factor + mean).to(dtype=vae_dtype)
        rgb_video = self.vae.decode(z_denorm, None, return_dict=False)[0]  # [1, 3, T, H, W] in [-1, 1]
        return unit_range_rgb_to_nv12_bt709_limited(rgb_video)

    def decode_audio_raw(self, packed_audio_latents: torch.Tensor) -> torch.Tensor:
        """Decode packed audio latents through `audio_vae.decode` + `vocoder` returning raw `float32[1, 2, S_voc]`."""
        audio_dtype = next(self.audio_vae.decoder.parameters()).dtype
        voc_dtype = next(self.vocoder.parameters()).dtype
        mean = self.audio_vae.latents_mean.to(
            device=packed_audio_latents.device, dtype=packed_audio_latents.dtype
        )
        std = self.audio_vae.latents_std.to(
            device=packed_audio_latents.device, dtype=packed_audio_latents.dtype
        )
        denorm = packed_audio_latents * std + mean
        z_audio = unpack_ltx2_audio_latents(
            denorm,
            latent_length=self.audio_tokens,
            num_mel_bins=self.latent_mel_bins,
        ).to(dtype=audio_dtype)
        mel = self.audio_vae.decode(z_audio, return_dict=False)[0]
        return self.vocoder(mel.to(dtype=voc_dtype)).to(torch.float32)

    def decode_audio_pcm(self, packed_audio_latents: torch.Tensor) -> torch.Tensor:
        """Decode packed audio latents and slice/pad to exact `float32[1, 2, audio_samples]`."""
        waveform = self.decode_audio_raw(packed_audio_latents)
        if waveform.shape[-1] < self.audio_samples:
            return F.pad(waveform, (0, self.audio_samples - waveform.shape[-1])).contiguous()
        return waveform[..., : self.audio_samples].contiguous()

    def forward(
        self,
        packed_video_latents: torch.Tensor,
        packed_audio_latents: torch.Tensor,
        ref_first_frame: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(nv12_video_u8, stereo_pcm_f32)` for `variant`."""
        nv12 = self.decode_video_nv12(packed_video_latents, ref_first_frame, has_ref_image)
        pcm = self.decode_audio_pcm(packed_audio_latents)
        return nv12, pcm
