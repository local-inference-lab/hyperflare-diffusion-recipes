# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, VISION, DENOISE, and DECODE modules for Ideogram 4.6 dev.

Wraps `transformers.Qwen3VLModel` and `diffusers>=0.44.0`
(`Ideogram46Transformer2DModel`, `AutoencoderKLFlux2`,
`FlowMatchEulerDiscreteScheduler`) with static shapes and zero host
synchronization:

- `Ideogram46TextEncoder`: drops Qwen3-VL's unused `visual` tower and final
  `language_model.norm`, taps the 13 configured decoder layers
  `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)` (matching
  `tie_last_hidden_states=False`), interleaves them into `53,248`-dim features,
  zeroes padding positions, and applies `transformer.llm_cond_norm` +
  `transformer.llm_cond_proj` once per request to store `(B, max_text_tokens, 4608)`
  in `state_pool`.
- `Ideogram46VisionEncoder`: unpatchifies Helios `ImageLayoutKind::Qwen`
  `[-1, 1]` 16x16 patches onto an aspect-matched bucket divisible by 32, encodes
  through `AutoencoderKLFlux2.encode`, normalizes with Flux2 BN stats in
  `(patch=2, patch=2, ae_channels)` layout, and packs with
  `reference_patch_size=4` into `(max_ref_tokens, 512)`.
- `Ideogram46Denoiser`: precomputes resolution-aware logit-normal flow-matching
  schedules (`mu=1.25, std=2.25, alpha=0.25`) across `1..=max_steps`, packs
  `[text | ref_1..N | image]` with FP32 `IMAGE_POSITION_OFFSET=65536` mRoPE and
  a block-diagonal `segment_ids` mask, invokes `Ideogram46Transformer2DModel`
  submodules directly (skipping the repeated `llm_cond_*` projection and host
  syncs), and takes one FP32 Euler update using `-v`.
- `Ideogram46Decoder`: denormalizes with Flux2 BN stats, unpacks to
  `(B, 32, H_lat, W_lat)`, runs `AutoencoderKLFlux2.decode`, and emits
  contiguous `uint8` HWC RGB.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_ideogram4_6 import (
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram46Transformer2DModel,
)
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import (
    _logit_normal_sigmas,
    _resolution_aware_mu,
)
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import unit_range_rgb_to_uint8_hwc
from hyperflare_diffusion_recipes.recipes.ideogram46.recipe import (
    AE_CHANNELS,
    BASE_RESOLUTION,
    DEFAULT_ALPHA,
    DEFAULT_MAX_TEXT_TOKENS,
    DEFAULT_MU,
    DEFAULT_STD,
    IMAGE_POSITION_OFFSET,
    MAX_REF_TOKENS_PER_IMAGE,
    MAX_STEPS,
    PATCH_SIZE,
    REF_CANVASES,
    REFERENCE_PATCH_SIZE,
    TEXT_ACTIVATION_LAYERS,
    VAE_SPATIAL_COMPRESSION,
)

# Verified Qwen2Tokenizer IDs from ideogram-ai/Ideogram-4.6-dev (`tokenizer/tokenizer.json`).
DEFAULT_PAD_TOKEN_ID = 151643
DEFAULT_ASSISTANT_SUFFIX_IDS: tuple[int, ...] = (151644, 77091, 198)  # "<|im_start|>assistant\n"

_UNPATCH_PATCH_SIZE = 16
_UNPATCH_MAX_GRID_SIDE = 128
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_PATCH_SIZE  # 2048


def build_ideogram46_schedule_tables(
    *,
    width: int,
    height: int,
    max_steps: int = MAX_STEPS,
    base_mu: float = DEFAULT_MU,
    std: float = DEFAULT_STD,
    alpha: float = DEFAULT_ALPHA,
    base_resolution: tuple[int, int] = BASE_RESOLUTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `(sigmas_table, t_model_table)` matching `Ideogram46Pipeline` for `1..=max_steps`.

    `sigmas_table[n, :n+1]` holds decreasing sigmas ending in `0.0`.
    `t_model_table[n, :n]` holds `1.0 - timesteps / 1000.0` (0 = noise, 1 = clean).
    """
    sched_mu = _resolution_aware_mu(
        height=int(height),
        width=int(width),
        base_mu=float(base_mu),
        alpha=float(alpha),
        base_resolution=base_resolution,
    )
    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False)
    num_train_timesteps = float(scheduler.config.num_train_timesteps)
    sigmas_table = torch.zeros((max_steps + 1, max_steps + 1), dtype=torch.float32)
    t_model_table = torch.zeros((max_steps + 1, max_steps), dtype=torch.float32)
    for n in range(1, max_steps + 1):
        sigmas = _logit_normal_sigmas(n, sched_mu, std=float(std))
        scheduler.set_timesteps(sigmas=sigmas.tolist())
        sigmas_table[n, : n + 1] = scheduler.sigmas.to(torch.float32)
        t_model_table[n, :n] = 1.0 - (scheduler.timesteps.to(torch.float32) / num_train_timesteps)
    return sigmas_table, t_model_table


def pack_ideogram_ref_latents(
    z: torch.Tensor,
    *,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    patch_size: int = PATCH_SIZE,
    reference_patch_size: int = REFERENCE_PATCH_SIZE,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """BN-normalize `(1, ae_c, H_lat, W_lat)` and pack into `(grid_h*grid_w, ae_c*ref_p*ref_p)`."""
    _, ae_c, latent_h, latent_w = z.shape
    z_f = z.to(torch.float32)
    shift = bn_mean.to(device=z.device, dtype=torch.float32).view(patch_size, patch_size, ae_c).permute(2, 0, 1)
    scale = bn_std.to(device=z.device, dtype=torch.float32).view(patch_size, patch_size, ae_c).permute(2, 0, 1)
    tiles = (1, latent_h // patch_size, latent_w // patch_size)
    z_norm = (z_f - shift.repeat(tiles)) / scale.repeat(tiles)
    grid_h = latent_h // reference_patch_size
    grid_w = latent_w // reference_patch_size
    packed = (
        z_norm.view(1, ae_c, grid_h, reference_patch_size, grid_w, reference_patch_size)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(grid_h * grid_w, ae_c * reference_patch_size * reference_patch_size)
        .contiguous()
    )
    return packed, (grid_h, grid_w)


def unpack_ideogram_latents(
    latents: torch.Tensor,
    *,
    grid_h: int,
    grid_w: int,
    bn_mean: torch.Tensor,
    bn_std: torch.Tensor,
    patch_size: int = PATCH_SIZE,
) -> torch.Tensor:
    """BN-denormalize `(B, grid_h*grid_w, ae_c*p*p)` and unpack to `(B, ae_c, grid_h*p, grid_w*p)`."""
    b, _, packed_dim = latents.shape
    ae_c = packed_dim // (patch_size * patch_size)
    mean = bn_mean.to(device=latents.device, dtype=torch.float32).view(1, 1, -1)
    std = bn_std.to(device=latents.device, dtype=torch.float32).view(1, 1, -1)
    z = latents.to(torch.float32) * std + mean
    return (
        z.view(b, grid_h, grid_w, patch_size, patch_size, ae_c)
        .permute(0, 5, 1, 3, 2, 4)
        .contiguous()
        .view(b, ae_c, grid_h * patch_size, grid_w * patch_size)
    )


class Ideogram46TextEncoder(nn.Module):
    """Truncated Qwen3-VL text encoder fused with `transformer.llm_cond_norm` + `llm_cond_proj`."""

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: Ideogram46Transformer2DModel,
        *,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        activation_layers: Sequence[int] = TEXT_ACTIVATION_LAYERS,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        assistant_suffix_ids: Sequence[int] = DEFAULT_ASSISTANT_SUFFIX_IDS,
    ) -> None:
        super().__init__()
        lm = getattr(text_encoder, "language_model", None) or getattr(
            getattr(text_encoder, "model", text_encoder), "language_model", None
        )
        if lm is None or not hasattr(lm, "layers"):
            raise TypeError("expected Qwen3VLModel with `language_model`")

        taps = tuple(int(i) for i in activation_layers)
        if not taps or min(taps) < 0 or max(taps) >= len(lm.layers):
            raise ValueError(
                f"activation_layers {taps!r} out of range for {len(lm.layers)} decoder layers"
            )

        self.activation_layers = taps
        self.activation_set = frozenset(taps)
        self.max_text_tokens = int(max_text_tokens)
        self.pad_token_id = int(pad_token_id)
        self.hidden_size = int(transformer.hidden_size)
        self.embed_tokens = lm.embed_tokens
        self.rotary_emb = lm.rotary_emb
        self.layers = nn.ModuleList(list(lm.layers[: max(taps) + 1]))

        # Share projection weights with the transformer so weights are not duplicated.
        self.llm_cond_norm = transformer.llm_cond_norm
        self.llm_cond_proj = transformer.llm_cond_proj

        suffix = tuple(int(t) for t in assistant_suffix_ids)
        self.suffix_len = len(suffix)
        self.register_buffer("suffix_ids", torch.tensor(suffix, dtype=torch.long), persistent=False)

    def encode_features(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        append_assistant_suffix: torch.Tensor | bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Qwen3-VL layers, return `(projected_embeds, valid_mask)` of length `seq_len`."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)

        if text_length is None:
            raw_len = torch.full((batch_size, 1), seq_len, dtype=torch.long, device=device)
        else:
            raw_len = text_length.to(device=device, dtype=torch.long).reshape(batch_size, 1).clamp(1, seq_len)

        if isinstance(append_assistant_suffix, bool):
            do_append = torch.full((batch_size, 1), append_assistant_suffix, dtype=torch.bool, device=device)
        else:
            do_append = append_assistant_suffix.to(device=device, dtype=torch.bool).reshape(batch_size, 1)

        eff_len = torch.where(
            do_append, (raw_len + self.suffix_len).clamp(max=seq_len), raw_len
        )
        valid_mask = pos < eff_len
        ids = torch.where(pos < raw_len, input_ids.to(torch.long), self.pad_token_id)

        if self.suffix_len > 0:
            for k in range(self.suffix_len):
                is_slot = do_append & (pos == raw_len + k) & (pos < seq_len)
                ids = torch.where(is_slot, self.suffix_ids[k], ids)

        pos_1d = (pos.expand(batch_size, -1) * valid_mask.to(torch.long)).clamp(min=0)
        mrope_pos = pos_1d.unsqueeze(0).expand(3, batch_size, -1)

        hidden = self.embed_tokens(ids)
        position_embeddings = self.rotary_emb(hidden, mrope_pos)

        seq_idx = torch.arange(seq_len, device=device, dtype=torch.long)
        causal = seq_idx.unsqueeze(0) <= seq_idx.unsqueeze(1)
        allow = causal.unsqueeze(0).unsqueeze(0) & valid_mask[:, None, None, :]
        allow = allow | torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn_bias = torch.zeros(
            (batch_size, 1, seq_len, seq_len), dtype=hidden.dtype, device=device
        ).masked_fill(~allow, torch.finfo(hidden.dtype).min)

        tapped: dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                attention_mask=attn_bias,
                position_ids=pos_1d,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            if idx in self.activation_set:
                tapped[idx] = hidden

        selected = [tapped[i] for i in self.activation_layers]
        # Exact interleaving from Ideogram46Pipeline.encode_prompt:
        # stack(L, B, T, D).permute(1, 2, 3, 0).reshape(B, T, D * L)
        features = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(batch_size, seq_len, -1)
        proj_dtype = self.llm_cond_proj.weight.dtype
        features = features.to(dtype=proj_dtype) * valid_mask.to(dtype=proj_dtype).unsqueeze(-1)
        projected = self.llm_cond_proj(self.llm_cond_norm(features))
        projected = projected * valid_mask.to(dtype=projected.dtype).unsqueeze(-1)
        return projected.contiguous(), valid_mask

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        append_assistant_suffix: torch.Tensor | bool = False,
    ) -> torch.Tensor:
        """Encode `(B, L_in)` into `(B, max_text_tokens, hidden_size)` projected text states."""
        projected, _ = self.encode_features(
            input_ids,
            text_length=text_length,
            append_assistant_suffix=append_assistant_suffix,
        )
        batch_size, seq_len, dim = projected.shape
        if seq_len < self.max_text_tokens:
            pad = torch.zeros(
                (batch_size, self.max_text_tokens - seq_len, dim),
                dtype=projected.dtype,
                device=projected.device,
            )
            return torch.cat((projected, pad), dim=1).contiguous()
        return projected[:, : self.max_text_tokens].contiguous()


class Ideogram46VisionEncoder(nn.Module):
    """Zero-sync `AutoencoderKLFlux2` reference-image encoder for Helios `ImageLayoutKind::Qwen`."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        patch_capacity: int,
        ref_canvases: tuple[tuple[int, int], ...] = REF_CANVASES,
        max_ref_tokens: int = MAX_REF_TOKENS_PER_IMAGE,
        patch_size: int = PATCH_SIZE,
        reference_patch_size: int = REFERENCE_PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.patch_capacity = int(patch_capacity)
        self.ref_canvases = tuple((int(w), int(h)) for w, h in ref_canvases)
        self.max_ref_tokens = int(max_ref_tokens)
        self.patch_size = int(patch_size)
        self.reference_patch_size = int(reference_patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.ae_channels = int(vae.config.latent_channels)
        self.ref_dim = self.ae_channels * self.reference_patch_size * self.reference_patch_size

        device = next(vae.parameters()).device
        bn_mean = vae.bn.running_mean.detach().to(device=device, dtype=torch.float32)
        bn_std = torch.sqrt(vae.bn.running_var.detach().to(device=device, dtype=torch.float32) + float(vae.config.batch_norm_eps))
        self.register_buffer("bn_mean", bn_mean, persistent=False)
        self.register_buffer("bn_std", bn_std, persistent=False)
        self.register_buffer(
            "canvas_log_aspects",
            torch.tensor([math.log(w / h) for w, h in self.ref_canvases], dtype=torch.float32, device=device),
            persistent=False,
        )
        ref_stride = self.vae_spatial_compression * self.reference_patch_size
        self.register_buffer(
            "ref_grids_table",
            torch.tensor([[h // ref_stride, w // ref_stride] for w, h in self.ref_canvases], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )
        for idx, (w, h) in enumerate(self.ref_canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"gx_{idx}", gx.view(1, 1, w), persistent=False)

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
            .view(_UNPATCH_MAX_GRID_SIDE, _UNPATCH_MAX_GRID_SIDE, 3, _UNPATCH_PATCH_SIZE, _UNPATCH_PATCH_SIZE)
            .permute(2, 0, 3, 1, 4)
            .reshape(1, 3, _UNPATCH_MAX_PIXELS_SIDE, _UNPATCH_MAX_PIXELS_SIDE)
            .contiguous()
        )
        return canvas, (grid_h * _UNPATCH_PATCH_SIZE).to(torch.float32), (grid_w * _UNPATCH_PATCH_SIZE).to(torch.float32)

    def _encode_canvas(self, img_m11: torch.Tensor) -> torch.Tensor:
        vae_dtype = next(self.vae.encoder.parameters()).dtype
        z = self.vae.encode(img_m11.to(dtype=vae_dtype)).latent_dist.mode()
        packed, _ = pack_ideogram_ref_latents(
            z,
            bn_mean=self.bn_mean,
            bn_std=self.bn_std,
            patch_size=self.patch_size,
            reference_patch_size=self.reference_patch_size,
        )
        n_tok = packed.shape[0]
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros((self.max_ref_tokens - n_tok, self.ref_dim), dtype=packed.dtype, device=packed.device)
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_tokens]

    def forward(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one image into `(ref_latents[max_ref_tokens, 512], ref_grid[2])`."""
        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, position_ids, num_patches)
        log_aspect = torch.log(act_w / act_h.clamp_min(1.0))
        best_idx = torch.argmin((self.canvas_log_aspects - log_aspect).abs()).reshape(1)

        h_scale = act_h / float(_UNPATCH_MAX_PIXELS_SIDE)
        w_scale = act_w / float(_UNPATCH_MAX_PIXELS_SIDE)
        out_lat = torch.zeros((self.max_ref_tokens, self.ref_dim), dtype=torch.float32, device=pixels.device)
        for idx, (cw, ch) in enumerate(self.ref_canvases):
            gy = getattr(self, f"gy_{idx}")
            gx = getattr(self, f"gx_{idx}")
            norm_y = (gy * h_scale) * 2.0 - 1.0
            norm_x = (gx * w_scale) * 2.0 - 1.0
            grid = torch.stack((norm_x.expand(1, ch, cw), norm_y.expand(1, ch, cw)), dim=-1)
            img = F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)
            encoded = self._encode_canvas(img)
            out_lat = torch.where((best_idx == idx).view(1, 1), encoded, out_lat)

        grid_hw = self.ref_grids_table.index_select(0, best_idx).squeeze(0)
        return out_lat, grid_hw


class Ideogram46Denoiser(nn.Module):
    """Single-step CUDA-graph-safe Ideogram 4.6 denoiser over pre-projected text + optional refs."""

    def __init__(
        self,
        transformer: Ideogram46Transformer2DModel,
        *,
        width: int,
        height: int,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        max_ref_images: int = 1,
        max_ref_tokens_per_image: int = MAX_REF_TOKENS_PER_IMAGE,
        resolutions: Sequence[tuple[int, int]] | None = None,
        max_steps: int = MAX_STEPS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        canvas_list = ((int(width), int(height)),) if resolutions is None else tuple((int(w), int(h)) for w, h in resolutions)
        stride = int(vae_spatial_compression) * int(patch_size)
        self.transformer = transformer
        self.resolutions = canvas_list
        self.width, self.height = canvas_list[0]
        self.grid_h = self.height // stride
        self.grid_w = self.width // stride
        self.num_image_tokens = self.grid_h * self.grid_w
        self.max_text_tokens = int(max_text_tokens)
        self.max_ref_images = int(max_ref_images)
        self.max_ref_tokens_per_image = int(max_ref_tokens_per_image)
        self.max_ref_tokens = self.max_ref_images * self.max_ref_tokens_per_image
        self.max_steps = int(max_steps)
        self.in_channels = int(transformer.config.in_channels)
        self.ref_in_channels = int(transformer.config.ref_in_channels)

        sig_tables: list[torch.Tensor] = []
        t_tables: list[torch.Tensor] = []
        img_pos_list: list[torch.Tensor] = []
        for rw, rh in canvas_list:
            gh, gw = rh // stride, rw // stride
            if gh * gw != self.num_image_tokens:
                raise ValueError(f"resolution {rw}x{rh} patch count {gh * gw} != {self.num_image_tokens}")
            st, tt = build_ideogram46_schedule_tables(width=rw, height=rh, max_steps=self.max_steps)
            sig_tables.append(st)
            t_tables.append(tt)
            h_idx = torch.arange(gh, dtype=torch.long).view(-1, 1).expand(gh, gw).reshape(-1)
            w_idx = torch.arange(gw, dtype=torch.long).view(1, -1).expand(gh, gw).reshape(-1)
            t_idx = torch.zeros_like(h_idx)
            img_pos_list.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET)

        self.register_buffer("sigmas_tables", torch.stack(sig_tables, dim=0).contiguous(), persistent=False)
        self.register_buffer("t_model_tables", torch.stack(t_tables, dim=0).contiguous(), persistent=False)
        self.register_buffer("image_pos_tables", torch.stack(img_pos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("res_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False)
        self.register_buffer("res_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False)
        self.register_buffer("text_arange", torch.arange(self.max_text_tokens, dtype=torch.long), persistent=False)
        if self.max_ref_tokens > 0:
            self.register_buffer("ref_arange", torch.arange(self.max_ref_tokens_per_image, dtype=torch.long), persistent=False)

    def _resolve_resolution_index(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        device = self.res_widths.device
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return torch.zeros((1,), dtype=torch.long, device=device)
        w = image_width.reshape(1).to(device=device, dtype=torch.int32)
        h = image_height.reshape(1).to(device=device, dtype=torch.int32)
        matches = (self.res_widths == w) & (self.res_heights == h)
        idx = torch.arange(len(self.resolutions), dtype=torch.long, device=device)
        return torch.where(matches, idx, torch.zeros_like(idx)).amax().reshape(1)

    def _build_ref_metadata(
        self,
        ref_grids: torch.Tensor | None,
        ref_count: torch.Tensor | None,
        text_len: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `(ref_pos[1, max_ref_tokens, 3], ref_valid[1, max_ref_tokens])` with zero host sync."""
        pos_out = torch.zeros((1, self.max_ref_tokens, 3), dtype=torch.long, device=device)
        valid_out = torch.zeros((1, self.max_ref_tokens), dtype=torch.bool, device=device)
        if self.max_ref_tokens == 0 or ref_grids is None or ref_count is None:
            return pos_out, valid_out

        rc = ref_count.reshape(1).to(device=device, dtype=torch.long)
        offset = text_len.reshape(1).to(device=device, dtype=torch.long)
        pos_parts: list[torch.Tensor] = []
        valid_parts: list[torch.Tensor] = []
        for i in range(self.max_ref_images):
            active_img = (rc > i).reshape(1)
            gh = ref_grids[i, 0].to(device=device, dtype=torch.long).clamp(min=0)
            gw = ref_grids[i, 1].to(device=device, dtype=torch.long).clamp(min=0)
            n_tok = (gh * gw).clamp(min=0, max=self.max_ref_tokens_per_image)
            slot_valid = active_img & (self.ref_arange < n_tok)
            safe_gw = gw.clamp(min=1)
            h_idx = self.ref_arange // safe_gw
            w_idx = self.ref_arange % safe_gw
            t_idx = torch.zeros_like(h_idx)
            # Match `_reference_position_ids`: ref 0 starts at text_len; ref i+1 adds max(gh, gw) + 1.
            img_pos = torch.stack([t_idx, h_idx, w_idx], dim=-1) + offset.view(1, 1)
            img_pos = torch.where(slot_valid.unsqueeze(-1), img_pos, torch.zeros_like(img_pos))
            pos_parts.append(img_pos)
            valid_parts.append(slot_valid)
            step = torch.maximum(gh, gw) + 1
            offset = torch.where(active_img, offset + step, offset)

        pos_out = torch.cat(pos_parts, dim=0).unsqueeze(0)
        valid_out = torch.cat(valid_parts, dim=0).unsqueeze(0)
        return pos_out, valid_out

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow-matching velocity for output image tokens `(B, N_img, in_channels)`."""
        batch_size = latents.shape[0]
        device = latents.device
        tr = self.transformer
        model_dtype = tr.input_proj.weight.dtype

        res_idx = self._resolve_resolution_index(image_width, image_height)
        if step_count is None:
            total = torch.full((1,), 12, dtype=torch.long, device=device)
        else:
            total = step_count.reshape(1).to(device=device, dtype=torch.long).clamp(1, self.max_steps)
        s_idx = step_index.reshape(1).to(device=device, dtype=torch.long).clamp(0, self.max_steps - 1)
        s_idx = torch.minimum(s_idx, total - 1)

        t_stride = self.t_model_tables.shape[2]
        t_res_stride = self.t_model_tables.shape[1] * t_stride
        t_pos = res_idx * t_res_stride + total * t_stride + s_idx
        t_model = self.t_model_tables.reshape(-1).index_select(0, t_pos).to(dtype=model_dtype).expand(batch_size)

        if text_length is None:
            t_len = torch.full((batch_size,), self.max_text_tokens, dtype=torch.long, device=device)
        else:
            t_len = text_length.reshape(-1).to(device=device, dtype=torch.long).clamp(1, self.max_text_tokens)
            if t_len.numel() == 1:
                t_len = t_len.expand(batch_size)

        text_valid = self.text_arange.unsqueeze(0) < t_len.unsqueeze(1)
        text_pos_1d = self.text_arange.unsqueeze(0).expand(batch_size, -1)
        text_pos = text_pos_1d.unsqueeze(-1).expand(batch_size, self.max_text_tokens, 3)

        img_pos = self.image_pos_tables.index_select(0, res_idx).expand(batch_size, -1, -1)
        img_valid = torch.ones((batch_size, self.num_image_tokens), dtype=torch.bool, device=device)

        h_text = prompt_embeds.to(dtype=model_dtype) * text_valid.to(dtype=model_dtype).unsqueeze(-1)
        h_img = tr.input_proj(latents.to(dtype=model_dtype))

        if self.max_ref_tokens > 0:
            ref_pos, ref_valid = self._build_ref_metadata(ref_grids, ref_count, t_len[0], device)
            ref_pos = ref_pos.expand(batch_size, -1, -1)
            ref_valid = ref_valid.expand(batch_size, -1)
            if ref_latents is None:
                ref_in = torch.zeros((batch_size, self.max_ref_tokens, self.ref_in_channels), dtype=model_dtype, device=device)
            else:
                ref_in = ref_latents.to(dtype=model_dtype)
            ref_mask = ref_valid.to(dtype=model_dtype).unsqueeze(-1)
            h_ref = tr.ref_latent_proj(ref_in * ref_mask) * ref_mask
            hidden = torch.cat((h_text, h_ref, h_img), dim=1)
            position_ids = torch.cat((text_pos, ref_pos, img_pos), dim=1)
            valid_all = torch.cat((text_valid, ref_valid, img_valid), dim=1)
            indicator = torch.cat(
                (
                    torch.where(text_valid, LLM_TOKEN_INDICATOR, SEQUENCE_PADDING_INDICATOR),
                    torch.where(ref_valid, INPUT_IMAGE_LATENT_INDICATOR, SEQUENCE_PADDING_INDICATOR),
                    torch.full((batch_size, self.num_image_tokens), OUTPUT_IMAGE_INDICATOR, dtype=torch.long, device=device),
                ),
                dim=1,
            )
            cond_len = self.max_text_tokens + self.max_ref_tokens
        else:
            hidden = torch.cat((h_text, h_img), dim=1)
            position_ids = torch.cat((text_pos, img_pos), dim=1)
            valid_all = torch.cat((text_valid, img_valid), dim=1)
            indicator = torch.cat(
                (
                    torch.where(text_valid, LLM_TOKEN_INDICATOR, SEQUENCE_PADDING_INDICATOR),
                    torch.full((batch_size, self.num_image_tokens), OUTPUT_IMAGE_INDICATOR, dtype=torch.long, device=device),
                ),
                dim=1,
            )
            cond_len = self.max_text_tokens

        hidden = hidden + tr.embed_image_indicator((indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long))
        hidden = hidden + tr.reference_latent_indicator((indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long))

        t_cond = tr.t_embedding(t_model)
        if t_model.dim() == 1:
            t_cond = t_cond.unsqueeze(1)
        adaln_input = F.silu(tr.adaln_proj(t_cond))

        cos, sin = tr.rotary_emb(position_ids)
        image_rotary_emb = (cos.to(dtype=model_dtype), sin.to(dtype=model_dtype))

        # Segment IDs: 1 for live tokens, -1 for padding. Keep diagonal self-attention valid for pad rows.
        seg = torch.where(valid_all, 1, -1)
        seq_len = seg.shape[1]
        attn_mask = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)
        attn_mask = attn_mask | torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)

        for block in tr.layers:
            hidden = block(hidden, attn_mask, image_rotary_emb, adaln_input)

        out = tr.final_layer(hidden, conditioning=adaln_input)
        return out[:, cond_len:].to(torch.float32)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance packed latents by one FP32 FlowMatch Euler step (`scheduler.step(-v, ...)`)."""
        device = latents.device
        res_idx = self._resolve_resolution_index(image_width, image_height)
        if step_count is None:
            total = torch.full((1,), 12, dtype=torch.long, device=device)
        else:
            total = step_count.reshape(1).to(device=device, dtype=torch.long).clamp(1, self.max_steps)
        s_idx = step_index.reshape(1).to(device=device, dtype=torch.long).clamp(0, self.max_steps - 1)
        s_idx = torch.minimum(s_idx, total - 1)

        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            ref_latents=ref_latents,
            ref_grids=ref_grids,
            ref_count=ref_count,
            image_width=image_width,
            image_height=image_height,
            step_count=step_count,
        )
        sig_stride = self.sigmas_tables.shape[2]
        sig_res_stride = self.sigmas_tables.shape[1] * sig_stride
        flat_sig = self.sigmas_tables.reshape(-1)
        sig_pos = res_idx * sig_res_stride + total * sig_stride + s_idx
        sigma = flat_sig.index_select(0, sig_pos).reshape(1, 1, 1)
        sigma_next = flat_sig.index_select(0, sig_pos + 1).reshape(1, 1, 1)
        dt = sigma_next - sigma
        return (latents.to(torch.float32) + dt * (-velocity)).contiguous()


class Ideogram46Decoder(nn.Module):
    """Stateless `AutoencoderKLFlux2` decoder emitting contiguous `uint8` HWC RGB."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        width: int,
        height: int,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        squeeze_batch: bool = False,
    ) -> None:
        super().__init__()
        stride = int(vae_spatial_compression) * int(patch_size)
        if width % stride or height % stride:
            raise ValueError(f"canvas {width}x{height} must be divisible by {stride}")
        self.width = int(width)
        self.height = int(height)
        self.grid_h = self.height // stride
        self.grid_w = self.width // stride
        self.patch_size = int(patch_size)
        self.squeeze_batch = bool(squeeze_batch)
        self.vae = vae

        self.register_buffer(
            "bn_mean",
            vae.bn.running_mean.detach().to(dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "bn_std",
            torch.sqrt(vae.bn.running_var.detach().to(dtype=torch.float32) + float(vae.config.batch_norm_eps)),
            persistent=False,
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        z = unpack_ideogram_latents(
            latents,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            bn_mean=self.bn_mean,
            bn_std=self.bn_std,
            patch_size=self.patch_size,
        )
        dec_dtype = next(self.vae.decoder.parameters()).dtype
        decoded = self.vae.decode(z.to(dtype=dec_dtype), return_dict=False)[0].to(torch.float32)
        hwc = unit_range_rgb_to_uint8_hwc((decoded * 0.5 + 0.5).clamp(0.0, 1.0), round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


__all__ = [
    "AE_CHANNELS",
    "DEFAULT_ASSISTANT_SUFFIX_IDS",
    "DEFAULT_PAD_TOKEN_ID",
    "Ideogram46Decoder",
    "Ideogram46Denoiser",
    "Ideogram46TextEncoder",
    "Ideogram46VisionEncoder",
    "build_ideogram46_schedule_tables",
    "pack_ideogram_ref_latents",
    "unpack_ideogram_latents",
]
