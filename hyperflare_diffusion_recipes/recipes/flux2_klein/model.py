# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and DECODE modules for FLUX.2-klein-4B.

Each stage wraps upstream `transformers` (`Qwen3Model`) and `diffusers`
(`Flux2Transformer2DModel`, `AutoencoderKLFlux2`, `FlowMatchEulerDiscreteScheduler`)
in native BF16 with static tensor shapes and zero host-device synchronization:

- `Flux2KleinVisionState`, `Flux2KleinVisionEncoder` (`VISION`): un-patches
  Helios's `ImageSettings::Qwen` `[-1, 1]` 16x16 patches on device, resamples
  across the 3 fixed aspect-ratio reference canvases (`<= 2,304` packed tokens,
  capped at `768x768`), runs `AutoencoderKLFlux2.encode`, applies 2x2 patchify
  + BatchNorm normalization, and publishes `(vae_latents, vae_grid)` into
  `Flux2KleinVisionState` via shared `PreparedQwenVisionGeneration`.
- `Flux2KleinTextEncoder` (`ENCODE`): compacts away `<|image_pad|>` (and
  `<|vision_start|>`/`<|vision_end|>`) tokens on device so edit prompts produce
  the exact same `Qwen3-4B` embeddings as pure text prompts, truncates
  `Qwen3Model` to layers `0..max(out_layers) - 1` (`0..26` for `(9, 18, 27)`),
  pads right-side slots with `<|endoftext|>` (`151643`) under an additive float
  SDPA mask (or `is_causal=True` when unpadded), and concatenates hidden states
  from `(9, 18, 27)` into `(B, L, 7680)`.
- `Flux2KleinDenoiser` (`DENOISE`): wraps `Flux2Transformer2DModel` with
  precomputed 4-D RoPE `(cos, sin)` tables (`axes_dims_rope=[32, 32, 32, 32]`,
  `rope_theta=2000`), dynamic reference-image RoPE (`T=10`, `H=0..ref_h-1`,
  `W=0..ref_w-1`, `L=0`), unified contiguous-prefix attention (`varlen_attn_out`
  on CUDA FP16/BF16 `B=1`, `(B, 1, 1, S)` additive float mask otherwise) ensuring
  `has_ref=0` T2I invariance with zero leak from padded reference slots,
  resolution-dependent empirical `mu` exponential sigma schedules, and an
  in-graph FP32 noise-ward Euler update (`data_ward=False`).
- `Flux2KleinDecoder` (`DECODE`): unpacks `(B, H_p * W_p, 128)` latents into
  `(B, 128, H_p, W_p)`, applies `AutoencoderKLFlux2` BatchNorm un-normalization
  (`latents * sqrt(running_var + eps) + running_mean`) and 2x2 unpatchify into
  `(B, 32, 2*H_p, 2*W_p)`, runs `post_quant_conv` and `AutoencoderKLFlux2.decoder`,
  and converts `[-1, 1]` RGB to contiguous `uint8` HWC.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import (
    Flux2Modulation,
    Flux2Transformer2DModel,
)
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    _normalize_step_index,
    flow_match_shifted_sigmas,
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.components.qwen_vision import (
    sample_active_canvas_region,
    unpatch_qwen_patches_to_canvas,
)
from hyperflare_diffusion_recipes.recipes.flux2_klein.recipe import (
    DEFAULT_PAD_TOKEN_ID,
    DEFAULT_STEPS,
    MAX_REF_LATENT_TOKENS,
    PACKED_LATENT_DIM,
    PATCH_SIZE,
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VISION_END_TOKEN_ID,
    QWEN_VISION_START_TOKEN_ID,
    REF_IMAGE_T_SCALE,
    TEXT_OUT_LAYERS,
    VAE_REFERENCE_CANVASES,
    VAE_SPATIAL_COMPRESSION,
)

_MAX_REF_ROPE_COORD = 128
_SINGLE_BLOCK_CHUNK_TOKENS = 2048

try:
    from torch.nn.attention.varlen import varlen_attn_out as _VARLEN_ATTN_OUT
except ImportError:  # pragma: no cover - optional on older PyTorch builds.
    _VARLEN_ATTN_OUT = None


def _apply_rotary_emb_inplace_dtype(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Flux2 interleaved real RoPE `(cos, sin)` `[S, D]` to `[B, S, H, D]` with chunked scratch."""
    if x.shape[1] <= _SINGLE_BLOCK_CHUNK_TOKENS:
        return apply_rotary_emb(x, (cos, sin), sequence_dim=1)
    out = torch.empty_like(x)
    for s0 in range(0, x.shape[1], _SINGLE_BLOCK_CHUNK_TOKENS):
        s1 = min(s0 + _SINGLE_BLOCK_CHUNK_TOKENS, x.shape[1])
        out[:, s0:s1].copy_(apply_rotary_emb(x[:, s0:s1], (cos[s0:s1], sin[s0:s1]), sequence_dim=1))
    return out


def flux2_klein_sigmas(
    image_seq_len: int,
    num_inference_steps: int = DEFAULT_STEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FLUX.2-klein `(sigmas, model_timesteps)` matching `FlowMatchEulerDiscreteScheduler`."""
    mu = compute_empirical_mu(image_seq_len, num_inference_steps)
    sigmas, _ = flow_match_shifted_sigmas(num_inference_steps, use_dynamic_shifting=True, mu=mu)
    model_timesteps = (sigmas[:-1] * 1000.0) / 1000.0
    return sigmas, model_timesteps


def build_flux2_text_ids(text_seq_len: int) -> torch.Tensor:
    """Build 4-D `(text_seq_len, 4)` coordinate IDs `(T=0, H=0, W=0, L=0..text_seq_len-1)`."""
    if text_seq_len <= 0:
        raise ValueError(f"text_seq_len must be positive, got {text_seq_len}")
    return torch.cartesian_prod(
        torch.arange(1, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
        torch.arange(text_seq_len, dtype=torch.long),
    )


def build_flux2_latent_ids(grid_h: int, grid_w: int) -> torch.Tensor:
    """Build 4-D `(grid_h * grid_w, 4)` coordinate IDs `(T=0, H=0..grid_h-1, W=0..grid_w-1, L=0)`."""
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_h and grid_w must be positive, got ({grid_h}, {grid_w})")
    return torch.cartesian_prod(
        torch.arange(1, dtype=torch.long),
        torch.arange(grid_h, dtype=torch.long),
        torch.arange(grid_w, dtype=torch.long),
        torch.arange(1, dtype=torch.long),
    )


def patchify_flux2_latents(latents: torch.Tensor, *, patch_size: int = PATCH_SIZE) -> torch.Tensor:
    """Patchify `(B, C, H, W)` VAE latents into `(B, C*p*p, H//p, W//p)` matching `Flux2KleinPipeline`."""
    batch_size, channels, height, width = latents.shape
    p = int(patch_size)
    if height % p != 0 or width % p != 0:
        raise ValueError(f"latent spatial shape ({height}, {width}) must be divisible by patch_size={p}")
    return (
        latents.view(batch_size, channels, height // p, p, width // p, p)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(batch_size, channels * p * p, height // p, width // p)
        .contiguous()
    )


def pack_flux2_latents(latents: torch.Tensor) -> torch.Tensor:
    """Pack `(B, C_packed, H_p, W_p)` patchified latents into `(B, H_p * W_p, C_packed)`."""
    batch_size, channels, height, width = latents.shape
    return latents.reshape(batch_size, channels, height * width).permute(0, 2, 1).contiguous()


@dataclass
class Flux2KleinVisionState:
    """Recipe-private device storage for per-slot encoded FLUX.2 reference VAE latents."""

    feature_slots: int
    request_slots: int
    generation: torch.Tensor        # int64[request_slots]
    count: torch.Tensor             # int32[request_slots]
    feature_slot: torch.Tensor      # int32[1] (bound to ValueSource::ImageFeatureSlot)
    vae_latents: torch.Tensor       # bf16[feature_slots, max_ref_tokens, packed_latent_dim]
    vae_grid: torch.Tensor          # int32[feature_slots, 2] -> [ref_gh, ref_gw]
    fslot_generation: torch.Tensor  # int64[feature_slots]
    fslot_owner: torch.Tensor       # int32[feature_slots]

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        packed_latent_dim: int = PACKED_LATENT_DIM,
    ) -> Flux2KleinVisionState:
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vae_latents=torch.zeros((feature_slots, max_ref_tokens, packed_latent_dim), dtype=dtype, device=device),
            vae_grid=torch.zeros((feature_slots, 2), dtype=torch.int32, device=device),
            fslot_generation=torch.zeros((feature_slots,), dtype=torch.int64, device=device),
            fslot_owner=torch.full((feature_slots,), -1, dtype=torch.int32, device=device),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.vae_latents.zero_()
        self.vae_grid.zero_()
        self.fslot_generation.zero_()
        self.fslot_owner.fill_(-1)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.vae_grid,
            self.fslot_generation,
            self.fslot_owner,
        )

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.generation,
            self.count,
            self.vae_latents,
            self.vae_grid,
            self.fslot_generation,
        )

    def write_feature_slot(
        self,
        fslot_mask: torch.Tensor,
        encoded_outputs: tuple[torch.Tensor, ...],
    ) -> None:
        vae_latents, vae_grid = encoded_outputs
        self.vae_latents.copy_(
            torch.where(fslot_mask.view(self.feature_slots, 1, 1), vae_latents.unsqueeze(0), self.vae_latents)
        )
        self.vae_grid.copy_(
            torch.where(fslot_mask.view(self.feature_slots, 1), vae_grid.unsqueeze(0), self.vae_grid)
        )


class Flux2KleinVisionEncoder(nn.Module):
    """CUDA-graph-safe `AutoencoderKLFlux2` reference-image encoder for `/v1/images/edits`.

    Accepts Helios `ImageSettings::Qwen` `[-1, 1]` 16x16 patches `(patch_capacity, 1536)` and
    `position_ids (patch_capacity, 2)`, reconstructs the RGB image on device, evaluates the
    static 3-canvas aspect-ratio set (`vae_canvases`, capped at `768x768`), runs
    `AutoencoderKLFlux2.encode`, applies 2x2 patchify + BatchNorm normalization, packs into
    `(max_ref_tokens, 128)`, and returns `(vae_latents, vae_grid)` for the closest aspect match.
    """

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        patch_capacity: int,
        vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
        max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        if not vae_canvases:
            raise ValueError("vae_canvases must be nonempty")
        self.patch_capacity = int(patch_capacity)
        self.max_ref_tokens = int(max_ref_tokens)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.patch_stride = self.vae_spatial_compression * self.patch_size
        self.vae_canvases = tuple((int(w), int(h)) for w, h in vae_canvases)
        self.latent_channels = int(vae.config.latent_channels)
        self.packed_latent_dim = self.latent_channels * self.patch_size * self.patch_size
        self.batch_norm_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.bn = vae.bn

        for w, h in self.vae_canvases:
            if w % self.patch_stride != 0 or h % self.patch_stride != 0:
                raise ValueError(f"reference canvas {w}x{h} must be divisible by {self.patch_stride}")
            n_tok = (h // self.patch_stride) * (w // self.patch_stride)
            if n_tok > self.max_ref_tokens:
                raise ValueError(f"reference canvas {w}x{h} has {n_tok} tokens > max_ref_tokens={self.max_ref_tokens}")

        device = next(vae.encoder.parameters()).device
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
                [[h // self.patch_stride, w // self.patch_stride] for w, h in self.vae_canvases],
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
        for idx, (w, h) in enumerate(self.vae_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"vae_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"vae_gx_{idx}", gx.view(1, 1, w), persistent=False)

    def encode_image_tensor(self, img_m11: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 3, H, W]` in `[-1, 1]` into BN-normalized packed `(B, H_p*W_p, 128)` tokens."""
        vae_dtype = next(self.encoder.parameters()).dtype
        x = img_m11.to(dtype=vae_dtype).contiguous()
        h = self.encoder(x)
        if self.quant_conv is not None:
            h = self.quant_conv(h)
        raw_mu, _ = torch.chunk(h, 2, dim=1)
        patchified = patchify_flux2_latents(raw_mu, patch_size=self.patch_size)
        bn_mean = self.bn.running_mean.view(1, -1, 1, 1).to(device=patchified.device, dtype=patchified.dtype)
        bn_std = torch.sqrt(
            self.bn.running_var.view(1, -1, 1, 1).to(device=patchified.device, dtype=patchified.dtype)
            + self.batch_norm_eps
        )
        normed = (patchified - bn_mean) / bn_std
        return pack_flux2_latents(normed)

    def _encode_vae_canvas_padded(self, img_m11: torch.Tensor) -> torch.Tensor:
        packed = self.encode_image_tensor(img_m11).squeeze(0)
        n_tok = packed.shape[0]
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros(
                (self.max_ref_tokens - n_tok, self.packed_latent_dim),
                dtype=packed.dtype,
                device=packed.device,
            )
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_tokens]

    def forward(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one Qwen-layout image into `(vae_latents[max_ref_tokens, 128], vae_grid[2])`."""
        canvas, act_h, act_w = unpatch_qwen_patches_to_canvas(
            pixels, position_ids, num_patches, self.patch_arange
        )
        log_aspect = torch.log(act_w / act_h.clamp_min(1.0))
        best_idx = torch.argmin((self.canvas_log_aspects - log_aspect).abs()).reshape(1)

        vae_dtype = next(self.encoder.parameters()).dtype
        selected_vae = torch.zeros(
            (self.max_ref_tokens, self.packed_latent_dim), dtype=vae_dtype, device=pixels.device
        )
        for idx in range(len(self.vae_canvases)):
            is_sel = (best_idx == idx).view(1, 1)
            vae_img = sample_active_canvas_region(
                canvas, act_h, act_w, getattr(self, f"vae_gy_{idx}"), getattr(self, f"vae_gx_{idx}")
            )
            vae_lat = self._encode_vae_canvas_padded(vae_img)
            selected_vae = torch.where(is_sel, vae_lat, selected_vae)

        vae_grid = self.vae_packed_grids.index_select(0, best_idx).squeeze(0)
        return selected_vae, vae_grid


class Flux2KleinTextEncoder(nn.Module):
    """Qwen3 text encoder truncated to layers `0..max(out_layers) - 1` returning stacked hidden states.

    `Flux2KleinPipeline._get_qwen3_prompt_embeds` extracts `hidden_states[k]` for
    `k in (9, 18, 27)` (outputs of decoder layers `8, 17, 26`) and concatenates
    them along the channel dimension into `(B, seq_len, 3 * 2560 = 7680)`.
    Layers `27..35`, final `norm`, and `lm_head` are unused and omitted.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        *,
        out_layers: Sequence[int] = TEXT_OUT_LAYERS,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        image_token_id: int = QWEN_IMAGE_TOKEN_ID,
        vision_start_token_id: int | None = QWEN_VISION_START_TOKEN_ID,
        vision_end_token_id: int | None = QWEN_VISION_END_TOKEN_ID,
    ) -> None:
        super().__init__()
        backbone = text_encoder.model if hasattr(text_encoder, "model") else text_encoder
        if not hasattr(backbone, "layers") or not hasattr(backbone, "embed_tokens"):
            raise ValueError("Flux2KleinTextEncoder requires a Qwen3Model or Qwen3ForCausalLM")
        resolved_layers = tuple(int(k) for k in out_layers)
        if not resolved_layers or min(resolved_layers) < 1:
            raise ValueError(f"out_layers must contain positive 1-based layer indices, got {out_layers!r}")
        max_layer = max(resolved_layers)
        if len(backbone.layers) < max_layer:
            raise ValueError(
                f"Qwen3Model has {len(backbone.layers)} layers, fewer than required max out_layer {max_layer}"
            )
        self.out_layers = resolved_layers
        self._capture_zero_based = frozenset(k - 1 for k in resolved_layers)
        self.pad_token_id = int(pad_token_id)
        self.image_token_id = int(image_token_id)
        self.vision_start_token_id = None if vision_start_token_id is None else int(vision_start_token_id)
        self.vision_end_token_id = None if vision_end_token_id is None else int(vision_end_token_id)
        self.base_hidden_size = int(backbone.config.hidden_size)
        self.hidden_size = self.base_hidden_size * len(resolved_layers)
        self.embed_tokens = backbone.embed_tokens
        self.rotary_emb = backbone.rotary_emb
        self.layers = nn.ModuleList(list(backbone.layers[:max_layer]))

    def compact_input_ids(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis_idx: torch.Tensor | None = None,
        *,
        max_text_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strip `<|image_pad|>`/`<|vision_start|>`/`<|vision_end|>` tokens on device with zero sync."""
        ids_1d = raw_ids.reshape(-1).to(torch.long)
        t_in = ids_1d.shape[0]
        device = ids_1d.device
        in_pos = torch.arange(t_in, dtype=torch.int64, device=device)
        live = in_pos < raw_len.to(device=device, dtype=torch.int64).reshape(1)

        is_vision = ids_1d == self.image_token_id
        if self.vision_start_token_id is not None:
            is_vision = is_vision | (ids_1d == self.vision_start_token_id)
        if self.vision_end_token_id is not None:
            is_vision = is_vision | (ids_1d == self.vision_end_token_id)
        if raw_vis_idx is not None:
            is_vision = is_vision | (raw_vis_idx.reshape(-1).to(device=device) >= 0)

        keep = live & (~is_vision)
        dst_pos = torch.cumsum(keep.to(torch.int64), dim=0) - 1
        kept_len = keep.sum(dtype=torch.int64).clamp(0, int(max_text_tokens))

        compacted = torch.full((int(max_text_tokens) + 1,), self.pad_token_id, dtype=torch.long, device=device)
        valid_write = keep & (dst_pos < int(max_text_tokens))
        safe_dst = torch.where(valid_write, dst_pos.clamp(0, int(max_text_tokens) - 1), int(max_text_tokens))
        compacted.scatter_(0, safe_dst, ids_1d)
        clean_ids = compacted[: int(max_text_tokens)].unsqueeze(0).contiguous()
        clean_len = kept_len.clamp_min(1).to(torch.int32).reshape(1)
        return clean_ids, clean_len

    def forward(
        self,
        input_ids: torch.Tensor,
        text_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, L)` token IDs into `(B, L, len(out_layers) * hidden_size)` states."""
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, L), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(seq_len, device=device, dtype=torch.long)

        ids = input_ids
        valid_key: torch.Tensor | None = None
        if text_length is not None:
            lengths = text_length.to(device=device, dtype=torch.long).reshape(-1).clamp(1, seq_len)
            if lengths.numel() == 1 and batch_size > 1:
                lengths = lengths.expand(batch_size)
            valid_key = positions.unsqueeze(0) < lengths.unsqueeze(1)
            pad_id = torch.full((1,), self.pad_token_id, dtype=input_ids.dtype, device=device)
            ids = torch.where(valid_key, input_ids, pad_id)

        hidden_states = self.embed_tokens(ids)
        position_ids = positions.unsqueeze(0).expand(batch_size, seq_len)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Use native `is_causal=True` SDPA when unpadded, or a compact additive float
        # mask in `hidden_states.dtype` (0.0 / -inf) to avoid slow boolean SDPA fallback.
        causal_mask: torch.Tensor | None = None
        if valid_key is not None:
            causal = positions.unsqueeze(0) <= positions.unsqueeze(1)
            allowed = (causal.unsqueeze(0) & valid_key.unsqueeze(1)).unsqueeze(1)
            causal_mask = torch.zeros(allowed.shape, dtype=hidden_states.dtype, device=device).masked_fill(
                ~allowed, float("-inf")
            )

        captured: dict[int, torch.Tensor] = {}
        for idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            if idx in self._capture_zero_based:
                captured[idx + 1] = hidden_states

        stacked = torch.stack([captured[k] for k in self.out_layers], dim=1)
        return stacked.permute(0, 2, 1, 3).reshape(batch_size, seq_len, self.hidden_size).contiguous()


class Flux2KleinDenoiser(nn.Module):
    """Single-step CUDA-graph-safe FLUX.2-klein denoiser over static-shape tensors.

    Supports both pure T2I (`max_ref_tokens == 0`) and unified T2I + `/v1/images/edits`
    (`max_ref_tokens > 0`):
    - Precomputes exact 4-D RoPE `(cos, sin)` tables for every `(width, height)` canvas
      sharing `patch_tokens`, plus 4-axis lookup tables for dynamic reference-image grids
      at `T = ref_t_scale` (`10`) with zero runtime `float64` RoPE recomputation or host sync.
    - When `max_ref_tokens > 0`, concatenates `[target_latents, ref_latents]` and executes
      contiguous-prefix masked attention over `[0 .. text_seq_len + image_tokens + n_ref_act)`
      (`varlen_attn_out` FlashAttention on CUDA FP16/BF16 `B=1`, `(B, 1, 1, S)` additive mask
      otherwise) so `has_ref == 0` matches pure unpadded T2I with zero padded-ref leak.
    - Slices `output[:, :image_tokens, :]` and applies the noise-ward FP32 Euler update
      matching `FlowMatchEulerDiscreteScheduler`.
    """

    def __init__(
        self,
        transformer: Flux2Transformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        max_ref_tokens: int = 0,
        ref_t_scale: int = REF_IMAGE_T_SCALE,
    ) -> None:
        super().__init__()
        if text_seq_len <= 0:
            raise ValueError(f"text_seq_len must be positive, got {text_seq_len}")
        if max_ref_tokens < 0:
            raise ValueError(f"max_ref_tokens must be non-negative, got {max_ref_tokens}")
        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        patch_stride = int(vae_spatial_compression) * int(patch_size)
        for res_w, res_h in canvas_list:
            if res_w % patch_stride or res_h % patch_stride:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {patch_stride}")

        self.transformer = transformer
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.resolutions = canvas_list
        self.text_seq_len = int(text_seq_len)
        self.patch_stride = patch_stride
        self.packed_channels = int(transformer.config.in_channels)
        self.image_tokens = (self.height // self.patch_stride) * (self.width // self.patch_stride)
        self.max_ref_tokens = int(max_ref_tokens)
        self.ref_t_scale = int(ref_t_scale)
        self.total_seq_len = self.text_seq_len + self.image_tokens + self.max_ref_tokens
        self.axes_dims_rope = tuple(int(d) for d in transformer.config.axes_dims_rope)

        sigmas, timesteps = flux2_klein_sigmas(self.image_tokens, num_steps)
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=False)

        txt_ids = build_flux2_text_ids(self.text_seq_len)
        txt_cos, txt_sin = transformer.pos_embed(txt_ids)

        cos_list: list[torch.Tensor] = []
        sin_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = res_h // self.patch_stride
            grid_w = res_w // self.patch_stride
            if grid_h * grid_w != self.image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} patches, expected {self.image_tokens}"
                )
            img_ids = build_flux2_latent_ids(grid_h, grid_w)
            img_cos, img_sin = transformer.pos_embed(img_ids)
            cos_list.append(torch.cat((txt_cos, img_cos), dim=0))
            sin_list.append(torch.cat((txt_sin, img_sin), dim=0))

        self.register_buffer("rotary_cos_table", torch.stack(cos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("rotary_sin_table", torch.stack(sin_list, dim=0).contiguous(), persistent=False)
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )

        if self.max_ref_tokens > 0:
            max_coord = max(_MAX_REF_ROPE_COORD, self.ref_t_scale + 1)
            self.max_ref_coord = max_coord
            diag_ids = torch.arange(max_coord, dtype=torch.long).unsqueeze(1).expand(max_coord, 4)
            diag_cos, diag_sin = transformer.pos_embed(diag_ids)
            d0, d1, d2, d3 = self.axes_dims_rope
            c0, c1, c2, c3 = diag_cos.split((d0, d1, d2, d3), dim=-1)
            s0, s1, s2, s3 = diag_sin.split((d0, d1, d2, d3), dim=-1)
            self.register_buffer(
                "ref_t_cos", c0[self.ref_t_scale : self.ref_t_scale + 1].contiguous(), persistent=False
            )
            self.register_buffer(
                "ref_t_sin", s0[self.ref_t_scale : self.ref_t_scale + 1].contiguous(), persistent=False
            )
            self.register_buffer("ref_axis1_cos", c1.contiguous(), persistent=False)
            self.register_buffer("ref_axis1_sin", s1.contiguous(), persistent=False)
            self.register_buffer("ref_axis2_cos", c2.contiguous(), persistent=False)
            self.register_buffer("ref_axis2_sin", s2.contiguous(), persistent=False)
            self.register_buffer("ref_l0_cos", c3[0:1].contiguous(), persistent=False)
            self.register_buffer("ref_l0_sin", s3[0:1].contiguous(), persistent=False)
            self.register_buffer("ref_arange", torch.arange(self.max_ref_tokens, dtype=torch.int64), persistent=False)
            self.register_buffer("total_arange", torch.arange(self.total_seq_len, dtype=torch.int64), persistent=False)
            self.register_buffer("zero_cu", torch.zeros((1,), dtype=torch.int32), persistent=False)

    def _select_rotary_emb(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.rotary_cos_table[0]
        sin = self.rotary_sin_table[0]
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return cos, sin
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        for idx in range(1, len(self.resolutions)):
            cos = torch.where(matches[idx], self.rotary_cos_table[idx], cos)
            sin = torch.where(matches[idx], self.rotary_sin_table[idx], sin)
        return cos, sin

    def _build_ref_rotary_emb(self, ref_grid: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.ref_arange.device
        if ref_grid is None:
            ref_gh = torch.ones((), dtype=torch.int64, device=device)
            ref_gw = torch.ones((), dtype=torch.int64, device=device)
        else:
            rg = ref_grid.reshape(-1).to(device=device, dtype=torch.int64)
            if rg.numel() < 2:
                raise ValueError(f"expected ref_grid with at least 2 elements, got shape {tuple(ref_grid.shape)}")
            ref_gh = rg[0].clamp(1, self.max_ref_coord)
            ref_gw = rg[1].clamp(1, self.max_ref_coord)
        ref_h = torch.minimum(self.ref_arange // ref_gw, ref_gh - 1).clamp_min(0)
        ref_w = torch.minimum(self.ref_arange % ref_gw, ref_gw - 1).clamp_min(0)
        ref_cos = torch.cat(
            (
                self.ref_t_cos.expand(self.max_ref_tokens, -1),
                self.ref_axis1_cos.index_select(0, ref_h),
                self.ref_axis2_cos.index_select(0, ref_w),
                self.ref_l0_cos.expand(self.max_ref_tokens, -1),
            ),
            dim=-1,
        )
        ref_sin = torch.cat(
            (
                self.ref_t_sin.expand(self.max_ref_tokens, -1),
                self.ref_axis1_sin.index_select(0, ref_h),
                self.ref_axis2_sin.index_select(0, ref_w),
                self.ref_l0_sin.expand(self.max_ref_tokens, -1),
            ),
            dim=-1,
        )
        return ref_cos, ref_sin

    def _attend_unified(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        additive_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Execute contiguous-prefix masked attention over `(B, S, H, D)` tensors."""
        if cu_seqlens is not None and _VARLEN_ATTN_OUT is not None:
            q_3d = query.squeeze(0).contiguous()
            k_3d = key.squeeze(0).contiguous()
            v_3d = value.squeeze(0).contiguous()
            out_3d = torch.zeros_like(q_3d)
            _VARLEN_ATTN_OUT(
                out_3d,
                q_3d,
                k_3d,
                v_3d,
                cu_seqlens,
                cu_seqlens,
                self.total_seq_len,
                self.total_seq_len,
            )
            return out_3d.unsqueeze(0)
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=additive_mask,
            is_causal=False,
        ).transpose(1, 2)

    def _run_double_block_unified(
        self,
        block: nn.Module,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor,
        temb_mod_txt: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        *,
        cu_seqlens: torch.Tensor | None,
        additive_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(temb_mod_img, 2)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = Flux2Modulation.split(
            temb_mod_txt, 2
        )

        norm_hidden_states = block.norm1(hidden_states) * (1 + scale_msa) + shift_msa
        norm_encoder_hidden_states = block.norm1_context(encoder_hidden_states) * (1 + c_scale_msa) + c_shift_msa

        attn = block.attn
        query = attn.norm_q(attn.to_q(norm_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(attn.to_k(norm_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        value = attn.to_v(norm_hidden_states).unflatten(-1, (-1, attn.head_dim))

        enc_q = attn.norm_added_q(attn.add_q_proj(norm_encoder_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        enc_k = attn.norm_added_k(attn.add_k_proj(norm_encoder_hidden_states).unflatten(-1, (-1, attn.head_dim)))
        enc_v = attn.add_v_proj(norm_encoder_hidden_states).unflatten(-1, (-1, attn.head_dim))

        query = torch.cat((enc_q, query), dim=1)
        key = torch.cat((enc_k, key), dim=1)
        value = torch.cat((enc_v, value), dim=1)
        del enc_q, enc_k, enc_v, norm_hidden_states, norm_encoder_hidden_states

        cos_r, sin_r = image_rotary_emb
        query = _apply_rotary_emb_inplace_dtype(query, cos_r, sin_r)
        key = _apply_rotary_emb_inplace_dtype(key, cos_r, sin_r)

        joint_out = (
            self._attend_unified(query, key, value, cu_seqlens=cu_seqlens, additive_mask=additive_mask)
            .flatten(2, 3)
            .to(query.dtype)
        )
        del query, key, value

        txt_len = encoder_hidden_states.shape[1]
        enc_out, img_out = joint_out.split_with_sizes([txt_len, joint_out.shape[1] - txt_len], dim=1)
        enc_out = attn.to_add_out(enc_out)
        img_out = attn.to_out[1](attn.to_out[0](img_out))

        hidden_states = hidden_states + gate_msa * img_out
        norm_hidden_states = block.norm2(hidden_states) * (1 + scale_mlp) + shift_mlp
        hidden_states = hidden_states + gate_mlp * block.ff(norm_hidden_states)

        encoder_hidden_states = encoder_hidden_states + c_gate_msa * enc_out
        norm_encoder_hidden_states = block.norm2_context(encoder_hidden_states) * (1 + c_scale_mlp) + c_shift_mlp
        encoder_hidden_states = encoder_hidden_states + c_gate_mlp * block.ff_context(norm_encoder_hidden_states)
        return encoder_hidden_states, hidden_states

    def _run_single_block_unified(
        self,
        block: nn.Module,
        hidden_states: torch.Tensor,
        temb_mod: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        *,
        cu_seqlens: torch.Tensor | None,
        additive_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]
        norm_hidden_states = block.norm(hidden_states) * (1 + mod_scale) + mod_shift

        attn = block.attn
        batch_size, seq_len = norm_hidden_states.shape[:2]
        model_dtype = norm_hidden_states.dtype
        device = norm_hidden_states.device
        qkv_dim = 3 * attn.inner_dim
        num_heads = attn.inner_dim // attn.head_dim
        cos_r, sin_r = image_rotary_emb

        def _project_qkv_mlp(
            h_slice: torch.Tensor,
            c_slice: torch.Tensor,
            s_slice: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            proj = attn.to_qkv_mlp_proj(h_slice)
            qkv, mlp = torch.split(proj, [qkv_dim, proj.shape[-1] - qkv_dim], dim=-1)
            q, k, v = qkv.chunk(3, dim=-1)
            q = apply_rotary_emb(attn.norm_q(q.unflatten(-1, (-1, attn.head_dim))), (c_slice, s_slice), sequence_dim=1)
            k = apply_rotary_emb(attn.norm_k(k.unflatten(-1, (-1, attn.head_dim))), (c_slice, s_slice), sequence_dim=1)
            return q, k, v.unflatten(-1, (-1, attn.head_dim)), attn.mlp_act_fn(mlp)

        chunk = _SINGLE_BLOCK_CHUNK_TOKENS
        if seq_len > chunk:
            # Chunk fused QKV+MLP and output projections to bound peak activation scratch on long sequences.
            query = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            key = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            value = torch.empty((batch_size, seq_len, num_heads, attn.head_dim), dtype=model_dtype, device=device)
            mlp_out = torch.empty((batch_size, seq_len, attn.mlp_hidden_dim), dtype=model_dtype, device=device)
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                q_c, k_c, v_c, m_c = _project_qkv_mlp(norm_hidden_states[:, s0:s1, :], cos_r[s0:s1], sin_r[s0:s1])
                query[:, s0:s1].copy_(q_c)
                key[:, s0:s1].copy_(k_c)
                value[:, s0:s1].copy_(v_c)
                mlp_out[:, s0:s1].copy_(m_c)
        else:
            query, key, value, mlp_out = _project_qkv_mlp(norm_hidden_states, cos_r, sin_r)
        del norm_hidden_states

        attn_out = (
            self._attend_unified(query, key, value, cu_seqlens=cu_seqlens, additive_mask=additive_mask)
            .flatten(2, 3)
            .to(model_dtype)
        )
        del query, key, value

        if seq_len > chunk:
            out = torch.empty((batch_size, seq_len, attn.to_out.out_features), dtype=model_dtype, device=device)
            for s0 in range(0, seq_len, chunk):
                s1 = min(s0 + chunk, seq_len)
                out[:, s0:s1, :].copy_(attn.to_out(torch.cat((attn_out[:, s0:s1, :], mlp_out[:, s0:s1, :]), dim=-1)))
        else:
            out = attn.to_out(torch.cat((attn_out, mlp_out), dim=-1))
        del attn_out, mlp_out
        return hidden_states + mod_gate * out

    def _clamped_step_index(self, step_index: int | torch.Tensor) -> torch.Tensor:
        return _normalize_step_index(step_index, self.schedule.timesteps.device).clamp(
            0, self.schedule.num_steps - 1
        )

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grid: torch.Tensor | None = None,
        has_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one `Flux2Transformer2DModel` forward pass on packed 3-D latents."""
        del text_length  # Flux2KleinPipeline attends over all max_sequence_length prompt tokens.
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.image_tokens, self.packed_channels):
            raise ValueError(
                f"expected packed latents (B, {self.image_tokens}, {self.packed_channels}), "
                f"got {tuple(latents.shape)}"
            )

        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(
                f"expected prompt_embeds (B, {self.text_seq_len}, joint_attention_dim), got {tuple(prompt_embeds.shape)}"
            )

        batch_size = latents.shape[0]
        model_dtype = self.transformer.x_embedder.weight.dtype
        hidden_states = latents.to(model_dtype)
        encoder_hidden_states = prompt_embeds.to(model_dtype)

        safe_step = self._clamped_step_index(step_index)
        t_val = (self.schedule.timestep_at(safe_step) * 1000.0).to(hidden_states.dtype)
        if t_val.numel() == 1:
            t_val = t_val.expand(batch_size)
        temb = self.transformer.time_guidance_embed(t_val, None)

        double_stream_mod_img = self.transformer.double_stream_modulation_img(temb)
        double_stream_mod_txt = self.transformer.double_stream_modulation_txt(temb)
        single_stream_mod = self.transformer.single_stream_modulation(temb)

        base_cos, base_sin = self._select_rotary_emb(image_width, image_height)
        encoder_hidden_states = self.transformer.context_embedder(encoder_hidden_states)

        if self.max_ref_tokens == 0:
            hidden_states = self.transformer.x_embedder(hidden_states)
            concat_rotary_emb = (base_cos, base_sin)

            for block in self.transformer.transformer_blocks:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb_mod_img=double_stream_mod_img,
                    temb_mod_txt=double_stream_mod_txt,
                    image_rotary_emb=concat_rotary_emb,
                )

            hidden_states = torch.cat((encoder_hidden_states, hidden_states), dim=1)

            for block in self.transformer.single_transformer_blocks:
                hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=None,
                    temb_mod=single_stream_mod,
                    image_rotary_emb=concat_rotary_emb,
                )
        else:
            if batch_size != 1:
                raise ValueError(
                    f"Flux2KleinDenoiser with max_ref_tokens={self.max_ref_tokens} requires batch_size == 1, "
                    f"got {batch_size}"
                )
            device = hidden_states.device
            if ref_latents is None:
                ref_in = torch.zeros(
                    (batch_size, self.max_ref_tokens, self.packed_channels), dtype=model_dtype, device=device
                )
            else:
                if tuple(ref_latents.shape[1:]) != (self.max_ref_tokens, self.packed_channels):
                    raise ValueError(
                        f"expected ref_latents (B, {self.max_ref_tokens}, {self.packed_channels}), "
                        f"got {tuple(ref_latents.shape)}"
                    )
                ref_in = ref_latents.to(device=device, dtype=model_dtype)

            if has_ref is None or ref_latents is None or ref_grid is None:
                n_ref_act = torch.zeros((), dtype=torch.int64, device=device)
            else:
                if has_ref.numel() != 1:
                    raise ValueError(f"expected scalar has_ref (numel == 1), got shape {tuple(has_ref.shape)}")
                rg = ref_grid.reshape(-1).to(device=device, dtype=torch.int64)
                if rg.numel() < 2:
                    raise ValueError(f"expected ref_grid with at least 2 elements, got shape {tuple(ref_grid.shape)}")
                n_ref_raw = (rg[0].clamp(min=0) * rg[1].clamp(min=0)).clamp(max=self.max_ref_tokens)
                n_ref_act = torch.where(
                    has_ref.reshape(()).to(device=device).bool(),
                    n_ref_raw,
                    torch.zeros((), dtype=torch.int64, device=device),
                )

            hidden_states = torch.cat((hidden_states, ref_in), dim=1)
            hidden_states = self.transformer.x_embedder(hidden_states)

            active_ref_grid = None if (has_ref is None or ref_latents is None) else ref_grid
            ref_cos, ref_sin = self._build_ref_rotary_emb(active_ref_grid)
            concat_rotary_emb = (
                torch.cat((base_cos, ref_cos), dim=0),
                torch.cat((base_sin, ref_sin), dim=0),
            )

            active_len = (self.text_seq_len + self.image_tokens) + n_ref_act
            use_cuda_varlen = (
                hidden_states.is_cuda
                and hidden_states.dtype in (torch.float16, torch.bfloat16)
                and _VARLEN_ATTN_OUT is not None
            )
            cu_seqlens: torch.Tensor | None = None
            additive_mask: torch.Tensor | None = None
            if use_cuda_varlen:
                cu_seqlens = torch.cat((self.zero_cu, active_len.to(torch.int32).reshape(1)), dim=0)
            else:
                valid_k = self.total_arange < active_len
                additive_mask = torch.zeros(
                    (1, 1, 1, self.total_seq_len), dtype=model_dtype, device=device
                ).masked_fill(~valid_k, float("-inf"))

            for block in self.transformer.transformer_blocks:
                encoder_hidden_states, hidden_states = self._run_double_block_unified(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    double_stream_mod_img,
                    double_stream_mod_txt,
                    concat_rotary_emb,
                    cu_seqlens=cu_seqlens,
                    additive_mask=additive_mask,
                )

            hidden_states = torch.cat((encoder_hidden_states, hidden_states), dim=1)

            for block in self.transformer.single_transformer_blocks:
                hidden_states = self._run_single_block_unified(
                    block,
                    hidden_states,
                    single_stream_mod,
                    concat_rotary_emb,
                    cu_seqlens=cu_seqlens,
                    additive_mask=additive_mask,
                )

        hidden_states = hidden_states[:, self.text_seq_len : self.text_seq_len + self.image_tokens, ...]
        hidden_states = self.transformer.norm_out(hidden_states, temb)
        return self.transformer.proj_out(hidden_states).contiguous()

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grid: torch.Tensor | None = None,
        has_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity for `step_index` and return FP32 Euler-updated latents."""
        safe_step = self._clamped_step_index(step_index)
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            safe_step,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
            ref_latents=ref_latents,
            ref_grid=ref_grid,
            has_ref=has_ref,
        )
        return self.schedule.step(latents, velocity, safe_step, out_dtype=torch.float32)


class Flux2KleinDecoder(nn.Module):
    """FLUX.2 `AutoencoderKLFlux2` decoder outputting contiguous `uint8` HWC RGB."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        width: int,
        height: int,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        squeeze_batch: bool = True,
    ) -> None:
        super().__init__()
        self.latent_channels = int(vae.config.latent_channels)
        self.patch_size = int(patch_size)
        self.packed_channels = self.latent_channels * self.patch_size * self.patch_size
        self.vae_spatial_compression = int(vae_spatial_compression)
        patch_stride = self.vae_spatial_compression * self.patch_size
        if width <= 0 or height <= 0 or width % patch_stride != 0 or height % patch_stride != 0:
            raise ValueError(f"canvas {width}x{height} must be positive and divisible by {patch_stride}")
        self.batch_norm_eps = float(getattr(vae.config, "batch_norm_eps", 1e-4))
        self.width = int(width)
        self.height = int(height)
        self.grid_h = self.height // patch_stride
        self.grid_w = self.width // patch_stride
        self.squeeze_batch = squeeze_batch
        self.bn = vae.bn
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    def unnormalize_and_unpatchify(self, latents: torch.Tensor) -> torch.Tensor:
        """Apply Flux2 BN un-normalization and 2x2 unpatchify to packed 3-D latents."""
        expected_tokens = self.grid_h * self.grid_w
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (expected_tokens, self.packed_channels):
            raise ValueError(
                f"expected packed 3-D latents (B, {expected_tokens}, {self.packed_channels}), "
                f"got {tuple(latents.shape)}"
            )
        batch_size = latents.shape[0]
        latents_4d = (
            latents.view(batch_size, self.grid_h, self.grid_w, self.packed_channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        bn_mean = self.bn.running_mean.view(1, -1, 1, 1).to(device=latents_4d.device, dtype=latents_4d.dtype)
        bn_std = torch.sqrt(
            self.bn.running_var.view(1, -1, 1, 1).to(device=latents_4d.device, dtype=latents_4d.dtype)
            + self.batch_norm_eps
        )
        denorm = latents_4d * bn_std + bn_mean

        p = self.patch_size
        return (
            denorm.reshape(batch_size, self.latent_channels, p, p, self.grid_h, self.grid_w)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(batch_size, self.latent_channels, self.grid_h * p, self.grid_w * p)
            .contiguous()
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D FLUX.2 latents into contiguous `uint8` HWC RGB."""
        decode_dtype = next(self.decoder.parameters()).dtype
        unpatchified = self.unnormalize_and_unpatchify(latents).to(decode_dtype)
        scaled = self.post_quant_conv(unpatchified) if self.post_quant_conv is not None else unpatchified
        rgb = self.decoder(scaled)
        hwc = unit_range_rgb_to_uint8_hwc(rgb, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc
