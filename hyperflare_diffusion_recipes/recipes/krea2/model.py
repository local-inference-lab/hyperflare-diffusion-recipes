# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and DECODE modules for Krea-2-Turbo.

Wraps upstream `transformers` (`Qwen3VLModel`) and `diffusers>=0.44.0`
(`Krea2Transformer2DModel`, `AutoencoderKLQwenImage`,
`FlowMatchEulerDiscreteScheduler`) with static shapes and zero host
synchronization:

- `Krea2TextEncoder` (`ENCODE`): drops Qwen3-VL's unused `visual` tower,
  final `language_model.layers[35]`, and `language_model.norm` (because Krea 2
  taps `hidden_states` up to index 35, the output of `layers[34]`), appends the
  5-token assistant suffix with middle-padded cumulative mRoPE `position_ids`
  and an explicit 4-D causal+padding mask, and executes `transformer.text_fusion`
  plus `transformer.txt_in` once per request to emit `(B, max_text_tokens, 6144)`
  fused conditioning states.
- `Krea2Denoiser` (`DENOISE`): precomputes static 3-axis `(freqs_cos, freqs_sin)`
  rotary tables per resolution sharing a latent patch count and precomputes
  exact distilled (`mu = 1.15`) FlowMatch Euler schedule tables across
  `1..=max_steps`, reconstructs the device text key mask from `text_length`,
  runs `Krea2Transformer2DModel`'s time embedding, transformer blocks, and
  final layer, and takes one FP32 FlowMatch Euler update.
- `Krea2Decoder` (`DECODE`): drops the unused `AutoencoderKLQwenImage` encoder
  and `quant_conv`, unpacks `(B, num_patches, 64)` latents into
  `(B, 16, 1, H_lat, W_lat)`, applies `latents * latents_std + latents_mean`,
  runs stateless single-frame `decoder(..., feat_cache=None)`,
  and converts `[-1, 1]` RGB to contiguous `uint8` HWC.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import math

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    Cosmos3VisionEncoder,
    Cosmos3VisionMetadata,
)
from hyperflare_diffusion_recipes.components.flow_matching import unit_range_rgb_to_uint8_hwc
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MAX_TEXT_TOKENS,
    DISTILLED_TIMESTEP_MU,
    MAX_REF_TOKENS_PER_IMAGE,
    MAX_STEPS,
    PATCH_SIZE,
    PROMPT_PREFIX_TOKENS,
    PROMPT_SUFFIX_TOKENS,
    REF_CANVASES,
    TEXT_SELECT_LAYERS,
    VAE_SPATIAL_COMPRESSION,
)

# Verified Qwen2Tokenizer IDs from krea/Krea-2-Turbo (`tokenizer/tokenizer.json`).
DEFAULT_PAD_TOKEN_ID = 151643
DEFAULT_SUFFIX_TOKEN_IDS: tuple[int, ...] = (151645, 198, 151644, 77091, 198)


def pack_krea2_latents(
    latents: torch.Tensor,
    *,
    patch_size: int = PATCH_SIZE,
) -> torch.Tensor:
    """Pack `(B, C, H_lat, W_lat)` into `(B, (H_lat//p)*(W_lat//p), C*p*p)` matching `Krea2Pipeline._pack_latents`."""
    if latents.ndim != 4:
        raise ValueError(f"expected 4-D latents (B, C, H_lat, W_lat), got {tuple(latents.shape)}")
    b, c, h, w = latents.shape
    p = int(patch_size)
    if h % p or w % p:
        raise ValueError(f"latent spatial dimensions ({h}, {w}) must be divisible by patch_size {p}")
    return (
        latents.view(b, c, h // p, p, w // p, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(b, (h // p) * (w // p), c * p * p)
        .contiguous()
    )


def unpack_krea2_latents(
    latents: torch.Tensor,
    *,
    height: int,
    width: int,
    patch_size: int = PATCH_SIZE,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
) -> torch.Tensor:
    """Unpack `(B, num_patches, C*p*p)` into `(B, C, 1, H_lat, W_lat)` matching `Krea2Pipeline._unpack_latents`."""
    if latents.ndim != 3:
        raise ValueError(f"expected 3-D packed latents (B, num_patches, C*p*p), got {tuple(latents.shape)}")
    b, _, c_pp = latents.shape
    p = int(patch_size)
    h_lat = p * (int(height) // (int(vae_spatial_compression) * p))
    w_lat = p * (int(width) // (int(vae_spatial_compression) * p))
    return (
        latents.view(b, h_lat // p, w_lat // p, c_pp // (p * p), p, p)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(b, c_pp // (p * p), 1, h_lat, w_lat)
        .contiguous()
    )


def build_krea2_schedule_tables(
    *,
    max_steps: int = MAX_STEPS,
    mu: float = DISTILLED_TIMESTEP_MU,
    is_distilled: bool = True,
    image_seq_len: int | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `(sigmas_table, timesteps_table)` for `Krea2Pipeline` across `1..=max_steps`.

    When `is_distilled=True`, uses fixed `mu` (`1.15`). When `is_distilled=False`,
    computes `calculate_shift(image_seq_len, ...)` matching `Krea2Pipeline`.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps}")

    if scheduler_config is not None:
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(scheduler_config))
    else:
        scheduler = FlowMatchEulerDiscreteScheduler(
            base_image_seq_len=256,
            max_image_seq_len=6400,
            base_shift=0.5,
            max_shift=1.15,
            num_train_timesteps=1000,
            shift=1.0,
            shift_terminal=None,
            time_shift_type="exponential",
            use_dynamic_shifting=True,
        )

    if is_distilled:
        eff_mu = float(mu)
    else:
        if image_seq_len is None or image_seq_len <= 0:
            raise ValueError("non-distilled Krea 2 schedule requires positive image_seq_len")
        eff_mu = float(
            calculate_shift(
                int(image_seq_len),
                scheduler.config.get("base_image_seq_len", 256),
                scheduler.config.get("max_image_seq_len", 6400),
                scheduler.config.get("base_shift", 0.5),
                scheduler.config.get("max_shift", 1.15),
            )
        )

    num_train_timesteps = float(scheduler.config.num_train_timesteps)
    sigmas_table = torch.zeros((max_steps + 1, max_steps + 1), dtype=torch.float32)
    timesteps_table = torch.zeros((max_steps + 1, max_steps), dtype=torch.float32)

    for n in range(1, max_steps + 1):
        raw_sigmas = np.linspace(1.0, 1.0 / n, n)
        scheduler.set_timesteps(n, sigmas=raw_sigmas, mu=eff_mu)
        sigmas_table[n, : n + 1] = scheduler.sigmas.to(torch.float32)
        timesteps_table[n, :n] = scheduler.timesteps.to(torch.float32) / num_train_timesteps

    return sigmas_table, timesteps_table


def _build_krea2_position_ids(text_seq_len: int, grid_height: int, grid_width: int) -> torch.Tensor:
    """Build `(text_seq_len + grid_height * grid_width, 3)` rotary coordinates matching `Krea2Pipeline`."""
    text_ids = torch.zeros((text_seq_len, 3), dtype=torch.float32)
    image_ids = torch.zeros((grid_height, grid_width, 3), dtype=torch.float32)
    image_ids[..., 1] = torch.arange(grid_height, dtype=torch.float32)[:, None]
    image_ids[..., 2] = torch.arange(grid_width, dtype=torch.float32)[None, :]
    return torch.cat((text_ids, image_ids.reshape(grid_height * grid_width, 3)), dim=0)


class Krea2TextEncoder(nn.Module):
    """Combined truncated Qwen3-VL text encoder and Krea 2 text-fusion stage.

    Discards Qwen3-VL's unused `visual` tower, trailing layers beyond
    `max(select_layers)`, and `language_model.norm`. For any input bucket length
    `L_in > prefix_len`, executes Qwen3-VL and `transformer.text_fusion` +
    `transformer.txt_in` over the compact `(L_in + suffix_len)` sequence with
    middle-padded cumulative mRoPE `position_ids` and an explicit 4-D
    causal+padding attention mask, then places the live user tokens at the front
    and the 5 assistant suffix tokens at `[-5:]` of `(B, max_text_tokens, hidden_size)`.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: Krea2Transformer2DModel,
        *,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        select_layers: Sequence[int] = TEXT_SELECT_LAYERS,
        prefix_len: int = PROMPT_PREFIX_TOKENS,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        suffix_token_ids: Sequence[int] = DEFAULT_SUFFIX_TOKEN_IDS,
    ) -> None:
        super().__init__()
        language_model = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        if language_model is None or not hasattr(language_model, "layers"):
            raise TypeError("expected Qwen3VLModel with `language_model`")

        taps = tuple(int(i) for i in select_layers)
        if not taps or min(taps) < 0:
            raise ValueError(f"select_layers must be non-empty non-negative indices, got {taps!r}")
        num_total_layers = len(language_model.layers)
        if max(taps) > num_total_layers:
            raise ValueError(
                f"select_layers max index {max(taps)} exceeds language_model layers {num_total_layers}"
            )
        if max(taps) == num_total_layers:
            raise ValueError(
                "select_layers includes post-norm final hidden_state; Krea 2 taps pre-final layers only"
            )
        suffix = tuple(int(t) for t in suffix_token_ids)
        if len(suffix) == 0:
            raise ValueError("suffix_token_ids must be non-empty")
        if max_text_tokens <= len(suffix):
            raise ValueError(f"max_text_tokens ({max_text_tokens}) must exceed suffix length ({len(suffix)})")

        # Keep only layers[0 .. max(taps) - 1]; layers[max(taps)..] and language_model.norm are unused.
        self.select_layers = taps
        self.select_set = frozenset(taps)
        self.prefix_len = int(prefix_len)
        self.suffix_len = len(suffix)
        self.max_text_tokens = int(max_text_tokens)
        self.max_middle_tokens = self.max_text_tokens - self.suffix_len
        self.pad_token_id = int(pad_token_id)
        self.text_hidden_dim = int(language_model.config.hidden_size)
        self.hidden_size = int(transformer.hidden_size)

        self.embed_tokens = language_model.embed_tokens
        self.rotary_emb = language_model.rotary_emb
        self.layers = nn.ModuleList(list(language_model.layers[: max(taps)]))

        # Share transformer.text_fusion and transformer.txt_in directly without duplicating weights.
        self.text_fusion = transformer.text_fusion
        self.txt_in = transformer.txt_in

        self.register_buffer("suffix_ids", torch.tensor(suffix, dtype=torch.long), persistent=False)

    def encode_tapped_hidden_states(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run truncated Qwen3-VL with middle-padded suffix and return `(tapped_post_prefix, key_mask)`.

        `input_ids` has shape `(B, L_in)` holding `[prefix | user_prompt | pad]`
        with `L_in > prefix_len`. Returns:
        - `tapped_post_prefix`: `(B, L_in - prefix_len + suffix_len, num_taps, text_hidden_dim)`
        - `key_mask`: `bool[B, L_in - prefix_len + suffix_len]` marking valid prefix-dropped
          user tokens and trailing suffix tokens.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, L_in), got {tuple(input_ids.shape)}")
        batch_size, bucket_len = input_ids.shape
        device = input_ids.device
        middle_cap = min(bucket_len, self.prefix_len + self.max_middle_tokens)
        if middle_cap <= self.prefix_len:
            raise ValueError(
                f"input bucket length {bucket_len} must exceed prefix_len {self.prefix_len}"
            )

        raw_middle = input_ids[:, :middle_cap].to(torch.long)
        pos_mid = torch.arange(middle_cap, device=device, dtype=torch.long).unsqueeze(0)
        if text_length is None:
            valid_mid = torch.ones((batch_size, middle_cap), dtype=torch.bool, device=device)
        else:
            live = text_length.to(device=device, dtype=torch.long).reshape(batch_size, 1)
            live = live.clamp(min=self.prefix_len, max=middle_cap)
            valid_mid = pos_mid < live

        middle_ids = torch.where(valid_mid, raw_middle, self.pad_token_id)
        suffix_ids = self.suffix_ids.unsqueeze(0).expand(batch_size, self.suffix_len)
        full_ids = torch.cat((middle_ids, suffix_ids), dim=1)

        suffix_valid = torch.ones((batch_size, self.suffix_len), dtype=torch.bool, device=device)
        full_mask = torch.cat((valid_mid, suffix_valid), dim=1)

        # Cumulative valid-token positions match Krea2Pipeline.get_text_hidden_states so the
        # trailing suffix tokens keep contiguous mRoPE phases despite middle padding.
        pos_1d = (full_mask.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0)
        mrope_pos = pos_1d.unsqueeze(0).expand(3, batch_size, -1)

        hidden_states = self.embed_tokens(full_ids)
        position_embeddings = self.rotary_emb(hidden_states, mrope_pos)

        seq_len = full_ids.shape[1]
        seq_idx = torch.arange(seq_len, device=device, dtype=torch.long)
        causal = seq_idx.unsqueeze(0) <= seq_idx.unsqueeze(1)
        allow = causal.unsqueeze(0).unsqueeze(0) & full_mask[:, None, None, :]
        # Keep the diagonal unmasked on padded query rows so softmax never yields NaN.
        allow = allow | torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn_bias = torch.zeros(
            (batch_size, 1, seq_len, seq_len), dtype=hidden_states.dtype, device=device
        ).masked_fill(~allow, torch.finfo(hidden_states.dtype).min)

        tapped: dict[int, torch.Tensor] = {}
        if 0 in self.select_set:
            tapped[0] = hidden_states
        for idx, layer in enumerate(self.layers, start=1):
            hidden_states = layer(
                hidden_states,
                attention_mask=attn_bias,
                position_ids=pos_1d,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            if idx in self.select_set:
                tapped[idx] = hidden_states

        stacked = torch.stack([tapped[i] for i in self.select_layers], dim=2)
        return stacked[:, self.prefix_len :, :, :], full_mask[:, self.prefix_len :]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, L_in)` into fused `(B, max_text_tokens, hidden_size)` transformer text states."""
        tapped, key_mask = self.encode_tapped_hidden_states(input_ids, text_length=text_length)
        fusion_dtype = self.txt_in.linear_1.weight.dtype
        text_attention_mask = key_mask[:, None, None, :]
        fused = self.text_fusion(tapped.to(fusion_dtype), attention_mask=text_attention_mask)
        projected = self.txt_in(fused)

        # Place live middle tokens in `[:, :live_cap]` and the 5 suffix tokens in `[:, -suffix_len:]`
        # so the output aligns identically with Krea 2's fixed `max_text_tokens` sequence layout.
        batch_size, compact_len, dim = projected.shape
        if compact_len == self.max_text_tokens:
            return projected.contiguous()

        middle_len = compact_len - self.suffix_len
        pad_len = self.max_text_tokens - compact_len
        if pad_len < 0:
            raise ValueError(
                f"compact encoded length {compact_len} exceeds max_text_tokens {self.max_text_tokens}"
            )
        middle_part = projected[:, :middle_len, :]
        suffix_part = projected[:, middle_len:, :]
        middle_pad = torch.zeros((batch_size, pad_len, dim), dtype=projected.dtype, device=projected.device)
        return torch.cat((middle_part, middle_pad, suffix_part), dim=1).contiguous()


class Krea2Denoiser(nn.Module):
    """Single-step CUDA-graph-safe Krea-2-Turbo denoiser over pre-fused text conditioning.

    Consumes `(B, num_patches, 64)` packed latents and `(B, max_text_tokens, 6144)`
    pre-fused `txt_in` states produced by `Krea2TextEncoder`, reconstructs the exact
    boolean text+image key mask on device from `text_length`, selects precomputed
    3-axis RoPE tables by `(image_width, image_height)`, runs `Krea2Transformer2DModel`'s
    time embedding, transformer blocks, and final layer, and applies an FP32
    FlowMatch Euler update indexed by `(step_count, step_index)`.
    """

    def __init__(
        self,
        transformer: Krea2Transformer2DModel,
        *,
        width: int,
        height: int,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        default_steps: int = 8,
        max_steps: int = MAX_STEPS,
        mu: float = DISTILLED_TIMESTEP_MU,
        scheduler_config: Mapping[str, Any] | None = None,
        prefix_len: int = PROMPT_PREFIX_TOKENS,
        suffix_len: int = PROMPT_SUFFIX_TOKENS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        multiple = int(vae_spatial_compression) * int(patch_size)
        for res_w, res_h in canvas_list:
            if res_w % multiple or res_h % multiple:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {multiple}")

        self.transformer = transformer
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.resolutions = canvas_list
        self.max_text_tokens = int(max_text_tokens)
        self.prefix_len = int(prefix_len)
        self.suffix_len = int(suffix_len)
        self.max_middle_tokens = self.max_text_tokens - self.suffix_len
        self.default_steps = int(default_steps)
        self.max_steps = int(max_steps)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.patch_dim = int(transformer.config.in_channels)
        self.grid_h = self.height // multiple
        self.grid_w = self.width // multiple
        self.num_image_tokens = self.grid_h * self.grid_w

        sigmas_table, timesteps_table = build_krea2_schedule_tables(
            max_steps=self.max_steps,
            mu=mu,
            scheduler_config=scheduler_config,
        )

        # Precompute static 3-axis RoPE `(freqs_cos, freqs_sin)` per resolution on CPU.
        cos_list: list[torch.Tensor] = []
        sin_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            gh = res_h // multiple
            gw = res_w // multiple
            if gh * gw != self.num_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {gh * gw} patches, expected {self.num_image_tokens}"
                )
            pos_ids = _build_krea2_position_ids(self.max_text_tokens, gh, gw)
            freqs_cos, freqs_sin = transformer.rotary_emb(pos_ids)
            cos_list.append(freqs_cos.to(torch.float32).contiguous())
            sin_list.append(freqs_sin.to(torch.float32).contiguous())

        self.register_buffer("sigmas_table", sigmas_table.contiguous(), persistent=False)
        self.register_buffer("timesteps_table", timesteps_table.contiguous(), persistent=False)
        self.register_buffer("freqs_cos_table", torch.stack(cos_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("freqs_sin_table", torch.stack(sin_list, dim=0).contiguous(), persistent=False)
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer("text_indices", torch.arange(self.max_text_tokens, dtype=torch.long), persistent=False)
        self.register_buffer(
            "image_valid", torch.ones((1, self.num_image_tokens), dtype=torch.bool), persistent=False
        )
        self.register_buffer(
            "default_steps_tensor", torch.tensor([self.default_steps], dtype=torch.long), persistent=False
        )

    def _select_rotary(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.freqs_cos_table[0]
        sin = self.freqs_sin_table[0]
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return cos, sin
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        for idx in range(1, len(self.resolutions)):
            cos = torch.where(matches[idx], self.freqs_cos_table[idx], cos)
            sin = torch.where(matches[idx], self.freqs_sin_table[idx], sin)
        return cos, sin

    def _resolve_schedule(
        self,
        step_index: int | torch.Tensor,
        step_count: int | torch.Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if step_count is None:
            total = self.default_steps_tensor.expand(batch_size)
        elif isinstance(step_count, int):
            total = torch.full((batch_size,), step_count, dtype=torch.long, device=device)
        else:
            total = step_count.to(device=device, dtype=torch.long).reshape(-1)
            if total.numel() == 1:
                total = total.expand(batch_size)
        total = total.clamp(1, self.max_steps)

        if isinstance(step_index, int):
            idx = torch.full((batch_size,), step_index, dtype=torch.long, device=device)
        else:
            idx = step_index.to(device=device, dtype=torch.long).reshape(-1)
            if idx.numel() == 1:
                idx = idx.expand(batch_size)
        idx = idx.clamp(min=0)
        idx = torch.minimum(idx, total - 1)

        timestep = self.timesteps_table[total, idx]
        sigma = self.sigmas_table[total, idx]
        sigma_next = self.sigmas_table[total, idx + 1]
        return timestep, sigma, sigma_next

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: int | torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow-matching velocity for packed `(B, num_patches, 64)` latents."""
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.num_image_tokens, self.patch_dim):
            raise ValueError(
                f"expected packed latents (B, {self.num_image_tokens}, {self.patch_dim}), "
                f"got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or tuple(prompt_embeds.shape[1:]) != (
            self.max_text_tokens,
            self.transformer.hidden_size,
        ):
            raise ValueError(
                f"expected fused prompt_embeds (B, {self.max_text_tokens}, {self.transformer.hidden_size}), "
                f"got {tuple(prompt_embeds.shape)}"
            )

        batch_size = latents.shape[0]
        device = latents.device
        model_dtype = self.transformer.img_in.weight.dtype

        timestep_f32, _, _ = self._resolve_schedule(
            step_index, step_count, batch_size=batch_size, device=device
        )
        timestep = timestep_f32.to(model_dtype)

        temb = self.transformer.time_embed(timestep, dtype=model_dtype)
        temb_mod = self.transformer.time_mod_proj(F.gelu(temb, approximate="tanh"))

        if encoder_attention_mask is not None:
            txt_mask = encoder_attention_mask.to(device=device, dtype=torch.bool)
        elif text_length is not None:
            raw_len = text_length.to(device=device, dtype=torch.long).reshape(-1)
            if raw_len.numel() == 1:
                raw_len = raw_len.expand(batch_size)
            live_user = (raw_len - self.prefix_len).clamp(min=0, max=self.max_middle_tokens)
            txt_mask = (self.text_indices.unsqueeze(0) < live_user.unsqueeze(1)) | (
                self.text_indices.unsqueeze(0) >= self.max_middle_tokens
            )
        else:
            txt_mask = torch.ones((batch_size, self.max_text_tokens), dtype=torch.bool, device=device)

        img_mask = self.image_valid.expand(batch_size, -1)
        attention_mask = torch.cat((txt_mask, img_mask), dim=1)[:, None, None, :]

        img_tokens = self.transformer.img_in(latents.to(model_dtype))
        hidden_states = torch.cat((prompt_embeds.to(model_dtype), img_tokens), dim=1)
        image_rotary_emb = self._select_rotary(image_width, image_height)

        for block in self.transformer.transformer_blocks:
            hidden_states = block(hidden_states, temb_mod, image_rotary_emb, attention_mask)

        hidden_states = hidden_states[:, self.max_text_tokens :]
        return self.transformer.final_layer(hidden_states, temb)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: int | torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity and return FP32 FlowMatch Euler-updated packed latents."""
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
            step_count=step_count,
            encoder_attention_mask=encoder_attention_mask,
        )
        _, sigma, sigma_next = self._resolve_schedule(
            step_index, step_count, batch_size=latents.shape[0], device=latents.device
        )
        dt = (sigma_next - sigma).view(-1, 1, 1)
        return (latents.to(torch.float32) + dt * velocity.to(torch.float32)).contiguous()


class Krea2Decoder(nn.Module):
    """Stateless single-frame `AutoencoderKLQwenImage` decoder outputting contiguous `uint8` HWC RGB."""

    def __init__(
        self,
        vae: AutoencoderKLQwenImage,
        *,
        width: int,
        height: int,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        squeeze_batch: bool = True,
    ) -> None:
        super().__init__()
        multiple = int(vae_spatial_compression) * int(patch_size)
        if width % multiple or height % multiple:
            raise ValueError(f"canvas {width}x{height} must be divisible by {multiple}")
        self.width = int(width)
        self.height = int(height)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.latent_channels = int(vae.config.z_dim)
        self.squeeze_batch = bool(squeeze_batch)

        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_inv_std",
            (1.0 / torch.tensor(vae.config.latents_std, dtype=torch.float32)).view(
                1, self.latent_channels, 1, 1, 1
            ),
            persistent=False,
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D `(B, num_patches, 64)` or 5-D `(B, 16, 1, H_lat, W_lat)` latents to `uint8` RGB."""
        if latents.ndim == 3:
            latents_5d = unpack_krea2_latents(
                latents,
                height=self.height,
                width=self.width,
                patch_size=self.patch_size,
                vae_spatial_compression=self.vae_spatial_compression,
            )
        elif latents.ndim == 5:
            latents_5d = latents
        else:
            raise ValueError(f"expected 3-D packed or 5-D VAE latents, got {tuple(latents.shape)}")

        decode_dtype = next(self.decoder.parameters()).dtype
        # Match Krea2Pipeline exactly: `latents = latents.to(vae.dtype) / inv_std + mean`.
        mean = self.latents_mean.to(dtype=decode_dtype)
        inv_std = self.latents_inv_std.to(dtype=decode_dtype)
        denorm = latents_5d.to(dtype=decode_dtype) / inv_std + mean
        if self.post_quant_conv is not None:
            denorm = self.post_quant_conv(denorm)
        decoded = self.decoder(denorm, feat_cache=None)[:, :, 0]
        hwc = unit_range_rgb_to_uint8_hwc(decoded, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class Krea2Stages:
    """Loaded Krea-2-Turbo ENCODE, DENOISE, and DECODE modules for one resolution."""

    encode: Krea2TextEncoder
    denoise: Krea2Denoiser
    decode: Krea2Decoder


def extract_krea2_tokenizer_ids(tokenizer_dir: str | Path) -> tuple[int, tuple[int, ...]]:
    """Read `(pad_token_id, suffix_token_ids)` directly from `tokenizer.json` / `tokenizer_config.json`."""
    tok_dir = Path(tokenizer_dir)
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.is_file():
        return DEFAULT_PAD_TOKEN_ID, DEFAULT_SUFFIX_TOKEN_IDS

    import json
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tok_json))
    pad_token_id = DEFAULT_PAD_TOKEN_ID
    cfg_path = tok_dir / "tokenizer_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        pad_tok = cfg.get("pad_token")
        if isinstance(pad_tok, str):
            resolved = tokenizer.token_to_id(pad_tok)
            if resolved is not None:
                pad_token_id = int(resolved)
    from hyperflare_diffusion_recipes.recipes.krea2.recipe import KREA2_PROMPT_SUFFIX

    suffix_ids = tuple(int(i) for i in tokenizer.encode(KREA2_PROMPT_SUFFIX, add_special_tokens=False).ids)
    if len(suffix_ids) != PROMPT_SUFFIX_TOKENS:
        raise ValueError(
            f"expected {PROMPT_SUFFIX_TOKENS} Krea 2 suffix tokens, got {len(suffix_ids)} ({suffix_ids!r})"
        )
    return pad_token_id, suffix_ids


_UNPATCH_PATCH_SIZE = 16
_UNPATCH_MAX_GRID_SIDE = 128
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_PATCH_SIZE  # 2048


class Krea2EditVisionEncoder(nn.Module):
    """Dual-branch zero-sync encoder: Qwen3-VL ViT (deepstack) + `AutoencoderKLQwenImage` reference latents."""

    def __init__(
        self,
        visual: nn.Module,
        vae: AutoencoderKLQwenImage,
        *,
        patch_capacity: int,
        ref_canvases: tuple[tuple[int, int], ...] = REF_CANVASES,
        max_ref_tokens: int = MAX_REF_TOKENS_PER_IMAGE,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        self.patch_capacity = int(patch_capacity)
        self.ref_canvases = tuple((int(w), int(h)) for w, h in ref_canvases)
        self.max_ref_tokens = int(max_ref_tokens)
        self.patch_size = int(patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.vit = Cosmos3VisionEncoder(visual, patch_capacity=self.patch_capacity)
        self.vae = vae
        self.latent_channels = int(vae.config.z_dim)
        self.packed_latent_dim = self.latent_channels * self.patch_size * self.patch_size
        stride = self.vae_spatial_compression * self.patch_size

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
            "canvas_log_aspects",
            torch.tensor([math.log(w / h) for w, h in self.ref_canvases], dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "ref_grids_table",
            torch.tensor([[h // stride, w // stride] for w, h in self.ref_canvases], dtype=torch.int32, device=device),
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

    def _encode_vae_canvas(self, img_m11: torch.Tensor) -> torch.Tensor:
        vae_dtype = self.latents_mean.dtype
        x5 = img_m11.to(dtype=vae_dtype).unsqueeze(2).contiguous()
        raw_mu = self.vae.encode(x5).latent_dist.mode()
        norm_lat = (raw_mu - self.latents_mean) * self.latents_inv_std
        packed = pack_krea2_latents(norm_lat.squeeze(2), patch_size=self.patch_size).squeeze(0)
        n_tok = packed.shape[0]
        if n_tok < self.max_ref_tokens:
            pad = torch.zeros((self.max_ref_tokens - n_tok, self.packed_latent_dim), dtype=packed.dtype, device=packed.device)
            return torch.cat((packed, pad), dim=0)
        return packed[: self.max_ref_tokens]

    def forward(
        self,
        pixels: torch.Tensor,
        metadata: Cosmos3VisionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one image into `(vit_features[F, (1+D)*H], vae_latents[max_ref, 64], vae_grid[2])`."""
        vit_features = self.vit(pixels, metadata)
        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, metadata.position_ids, metadata.num_patches)
        log_aspect = torch.log(act_w / act_h.clamp_min(1.0))
        best_idx = torch.argmin((self.canvas_log_aspects - log_aspect).abs()).reshape(1)

        h_scale = act_h / float(_UNPATCH_MAX_PIXELS_SIDE)
        w_scale = act_w / float(_UNPATCH_MAX_PIXELS_SIDE)
        vae_dtype = self.latents_mean.dtype
        out_lat = torch.zeros((self.max_ref_tokens, self.packed_latent_dim), dtype=vae_dtype, device=pixels.device)
        for idx, (cw, ch) in enumerate(self.ref_canvases):
            gy = getattr(self, f"gy_{idx}")
            gx = getattr(self, f"gx_{idx}")
            norm_y = (gy * h_scale) * 2.0 - 1.0
            norm_x = (gx * w_scale) * 2.0 - 1.0
            grid = torch.stack((norm_x.expand(1, ch, cw), norm_y.expand(1, ch, cw)), dim=-1)
            img = F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)
            encoded = self._encode_vae_canvas(img)
            out_lat = torch.where((best_idx == idx).view(1, 1), encoded, out_lat)

        grid_hw = self.ref_grids_table.index_select(0, best_idx).squeeze(0)
        return vit_features, out_lat, grid_hw


class Krea2EditTextEncoder(nn.Module):
    """Grounded Qwen3-VL text encoder with deepstack vision injection and `text_fusion` + `txt_in`."""

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: Krea2Transformer2DModel,
        *,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        select_layers: Sequence[int] = TEXT_SELECT_LAYERS,
        prefix_len: int = PROMPT_PREFIX_TOKENS,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        suffix_token_ids: Sequence[int] = DEFAULT_SUFFIX_TOKEN_IDS,
        num_deepstack_layers: int = 3,
    ) -> None:
        super().__init__()
        lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        if lm is None or not hasattr(lm, "layers"):
            raise TypeError("expected Qwen3VLModel with `language_model`")
        taps = tuple(int(i) for i in select_layers)
        if not taps or min(taps) < 0 or max(taps) >= len(lm.layers):
            raise ValueError(f"select_layers {taps!r} invalid for {len(lm.layers)} layers")

        self.select_layers = taps
        self.select_set = frozenset(taps)
        self.prefix_len = int(prefix_len)
        suffix = tuple(int(t) for t in suffix_token_ids)
        self.suffix_len = len(suffix)
        self.max_text_tokens = int(max_text_tokens)
        self.max_middle_tokens = self.max_text_tokens - self.suffix_len
        self.pad_token_id = int(pad_token_id)
        self.text_hidden_dim = int(lm.config.hidden_size)
        self.hidden_size = int(transformer.hidden_size)
        self.num_deepstack_layers = int(num_deepstack_layers)

        self.embed_tokens = lm.embed_tokens
        self.rotary_emb = lm.rotary_emb
        self.layers = nn.ModuleList(list(lm.layers[: max(taps)]))
        self.text_fusion = transformer.text_fusion
        self.txt_in = transformer.txt_in
        self.register_buffer("suffix_ids", torch.tensor(suffix, dtype=torch.long), persistent=False)

    def _run_grounded_pass(
        self,
        ids_mid: torch.Tensor,
        valid_mid: torch.Tensor,
        vis_mid: torch.Tensor,
        vit_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one grounded Qwen3-VL + `text_fusion` + `txt_in` pass returning `(embeds, raw_len)`."""
        device = ids_mid.device
        middle_cap = ids_mid.shape[0]
        suffix_valid = torch.ones((self.suffix_len,), dtype=torch.bool, device=device)
        full_ids = torch.cat((ids_mid, self.suffix_ids), dim=0)
        full_mask = torch.cat((valid_mid, suffix_valid), dim=0)
        full_vis = torch.cat((vis_mid, torch.full((self.suffix_len,), -1, dtype=torch.int32, device=device)), dim=0)

        emb = self.embed_tokens(full_ids.unsqueeze(0))  # (1, seq, D)
        seq_len = full_ids.shape[0]
        feat_cap = vit_features.shape[0]
        vis_hit = (full_vis >= 0) & full_mask
        safe_vis = full_vis.clamp(0, max(0, feat_cap - 1)).to(torch.long)
        d = self.text_hidden_dim
        if feat_cap > 0:
            merged_vis = vit_features[:, :d].to(dtype=emb.dtype).index_select(0, safe_vis).unsqueeze(0)
            emb = torch.where(vis_hit.view(1, seq_len, 1), merged_vis, emb)

        pos_1d = (full_mask.to(torch.long).cumsum(dim=-1) - 1).clamp(min=0).unsqueeze(0)
        mrope_pos = pos_1d.unsqueeze(0).expand(3, 1, -1)
        position_embeddings = self.rotary_emb(emb, mrope_pos)

        seq_idx = torch.arange(seq_len, device=device, dtype=torch.long)
        causal = seq_idx.unsqueeze(0) <= seq_idx.unsqueeze(1)
        allow = causal.unsqueeze(0).unsqueeze(0) & full_mask.view(1, 1, 1, seq_len)
        allow = allow | torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn_bias = torch.zeros((1, 1, seq_len, seq_len), dtype=emb.dtype, device=device).masked_fill(
            ~allow, torch.finfo(emb.dtype).min
        )

        hidden = emb
        tapped: dict[int, torch.Tensor] = {}
        if 0 in self.select_set:
            tapped[0] = hidden
        num_ds_available = (vit_features.shape[1] // d) - 1 if feat_cap > 0 else 0
        for idx, layer in enumerate(self.layers, start=1):
            hidden = layer(
                hidden,
                attention_mask=attn_bias,
                position_ids=pos_1d,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            # Qwen3-VL injects deepstack features after decoder layers 0, 1, 2 (idx 1, 2, 3).
            ds_slot = idx - 1
            if feat_cap > 0 and ds_slot < self.num_deepstack_layers and ds_slot < num_ds_available:
                ds_slice = vit_features[:, (1 + ds_slot) * d : (2 + ds_slot) * d].to(dtype=hidden.dtype)
                ds_gathered = ds_slice.index_select(0, safe_vis).unsqueeze(0)
                hidden = hidden + torch.where(vis_hit.view(1, seq_len, 1), ds_gathered, torch.zeros_like(ds_gathered))
            if idx in self.select_set:
                tapped[idx] = hidden

        stacked = torch.stack([tapped[i] for i in self.select_layers], dim=2)[:, self.prefix_len :, :, :]
        key_mask = full_mask[self.prefix_len :].unsqueeze(0)
        fusion_dtype = self.txt_in.linear_1.weight.dtype
        fused = self.text_fusion(stacked.to(fusion_dtype), attention_mask=key_mask[:, None, None, :])
        projected = self.txt_in(fused)

        # Pad middle between live user tokens and the 5 trailing suffix tokens.
        compact_len = projected.shape[1]
        if compact_len < self.max_text_tokens:
            mid_len = middle_cap - self.prefix_len
            pad_len = self.max_text_tokens - compact_len
            mid_part = projected[:, :mid_len, :]
            suf_part = projected[:, mid_len:, :]
            pad = torch.zeros((1, pad_len, projected.shape[-1]), dtype=projected.dtype, device=device)
            projected = torch.cat((mid_part, pad, suf_part), dim=1).contiguous()
        eff_len = valid_mid.sum().clamp(min=self.prefix_len, max=middle_cap).to(torch.int32).reshape(1, 1)
        return projected, eff_len

    def forward(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        raw_vis: torch.Tensor,
        vit_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(cond_embeds, cond_len, uncond_embeds, uncond_len)` with grounded unconditional CFG."""
        bucket_len = raw_ids.shape[0]
        device = raw_ids.device
        middle_cap = min(bucket_len, self.prefix_len + self.max_middle_tokens)
        pos_mid = torch.arange(middle_cap, device=device, dtype=torch.long)
        live = raw_len.reshape(()).to(device=device, dtype=torch.long).clamp(min=self.prefix_len, max=middle_cap)
        valid_mid = pos_mid < live
        ids_mid = torch.where(valid_mid, raw_ids[:middle_cap].to(torch.long), self.pad_token_id)
        vis_mid = torch.where(valid_mid, raw_vis[:middle_cap].to(torch.int32), -1)

        cond_emb, cond_len = self._run_grounded_pass(ids_mid, valid_mid, vis_mid, vit_features)

        # Grounded unconditional: keep prefix + vision tokens, drop user text tokens.
        is_uncond_keep = (pos_mid < self.prefix_len) | (vis_mid >= 0)
        uncond_valid = is_uncond_keep & valid_mid
        uncond_ids = torch.where(uncond_valid, ids_mid, self.pad_token_id)
        uncond_vis = torch.where(uncond_valid, vis_mid, -1)
        uncond_emb, uncond_len = self._run_grounded_pass(uncond_ids, uncond_valid, uncond_vis, vit_features)
        return cond_emb, cond_len, uncond_emb, uncond_len


class Krea2EditDenoiser(nn.Module):
    """In-context Krea 2 Edit denoiser: `[text | ref_1(frame=1) | ... | target(frame=0)]` with CFG."""

    def __init__(
        self,
        transformer: Krea2Transformer2DModel,
        *,
        width: int,
        height: int,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        max_ref_images: int = 1,
        max_ref_tokens_per_image: int = MAX_REF_TOKENS_PER_IMAGE,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        default_steps: int = 20,
        max_steps: int = MAX_STEPS,
        is_distilled: bool = False,
        mu: float = DISTILLED_TIMESTEP_MU,
        default_guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        scheduler_config: Mapping[str, Any] | None = None,
        prefix_len: int = PROMPT_PREFIX_TOKENS,
        suffix_len: int = PROMPT_SUFFIX_TOKENS,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        canvas_list = ((int(width), int(height)),) if resolutions is None else tuple((int(w), int(h)) for w, h in resolutions)
        multiple = int(vae_spatial_compression) * int(patch_size)
        self.transformer = transformer
        self.resolutions = canvas_list
        self.width, self.height = canvas_list[0]
        self.grid_h = self.height // multiple
        self.grid_w = self.width // multiple
        self.num_image_tokens = self.grid_h * self.grid_w
        self.max_text_tokens = int(max_text_tokens)
        self.max_ref_images = int(max_ref_images)
        self.max_ref_tokens_per_image = int(max_ref_tokens_per_image)
        self.max_ref_tokens = self.max_ref_images * self.max_ref_tokens_per_image
        self.prefix_len = int(prefix_len)
        self.suffix_len = int(suffix_len)
        self.max_middle_tokens = self.max_text_tokens - self.suffix_len
        self.default_steps = int(default_steps)
        self.max_steps = int(max_steps)
        self.default_guidance_scale = float(default_guidance_scale)
        self.patch_dim = int(transformer.config.in_channels)

        sigmas_table, timesteps_table = build_krea2_schedule_tables(
            max_steps=self.max_steps,
            mu=mu,
            is_distilled=is_distilled,
            image_seq_len=self.num_image_tokens,
            scheduler_config=scheduler_config,
        )
        self.register_buffer("sigmas_table", sigmas_table.contiguous(), persistent=False)
        self.register_buffer("timesteps_table", timesteps_table.contiguous(), persistent=False)
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "grid_hw_table",
            torch.tensor([[h // multiple, w // multiple] for w, h in canvas_list], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("text_indices", torch.arange(self.max_text_tokens, dtype=torch.long), persistent=False)
        self.register_buffer("ref_arange", torch.arange(self.max_ref_tokens_per_image, dtype=torch.long), persistent=False)
        self.register_buffer("img_arange", torch.arange(self.num_image_tokens, dtype=torch.long), persistent=False)
        self.register_buffer("image_valid", torch.ones((1, self.num_image_tokens), dtype=torch.bool), persistent=False)
        self.register_buffer("default_steps_tensor", torch.tensor([self.default_steps], dtype=torch.long), persistent=False)

    def _resolve_schedule_1d(
        self,
        step_index: int | torch.Tensor,
        step_count: int | torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total = (
            self.default_steps_tensor
            if step_count is None
            else (
                torch.full((1,), step_count, dtype=torch.long, device=device)
                if isinstance(step_count, int)
                else step_count.reshape(1).to(device=device, dtype=torch.long)
            )
        ).clamp(1, self.max_steps)
        idx = (
            torch.full((1,), step_index, dtype=torch.long, device=device)
            if isinstance(step_index, int)
            else step_index.reshape(1).to(device=device, dtype=torch.long)
        ).clamp(min=0)
        idx = torch.minimum(idx, total - 1)
        sig_stride = self.sigmas_table.shape[1]
        t_stride = self.timesteps_table.shape[1]
        flat_sig = self.sigmas_table.reshape(-1)
        sig_pos = total * sig_stride + idx
        sigma = flat_sig.index_select(0, sig_pos).reshape(())
        sigma_next = flat_sig.index_select(0, sig_pos + 1).reshape(())
        t_val = self.timesteps_table.reshape(-1).index_select(0, total * t_stride + idx).reshape(())
        return t_val, sigma, sigma_next

    def _build_positions_and_ref_mask(
        self,
        ref_grids: torch.Tensor | None,
        ref_count: torch.Tensor | None,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            th = self.grid_hw_table[0, 0]
            tw = self.grid_hw_table[0, 1]
        else:
            w = image_width.reshape(1).to(device=device, dtype=torch.int32)
            h = image_height.reshape(1).to(device=device, dtype=torch.int32)
            matches = (self.resolution_widths == w) & (self.resolution_heights == h)
            idx = torch.arange(len(self.resolutions), dtype=torch.long, device=device)
            sel = torch.where(matches, idx, torch.zeros_like(idx)).amax().reshape(1)
            hw = self.grid_hw_table.index_select(0, sel).squeeze(0)
            th, tw = hw[0], hw[1]

        txt_pos = torch.zeros((self.max_text_tokens, 3), dtype=torch.float32, device=device)
        rc = (
            torch.zeros((1,), dtype=torch.long, device=device)
            if ref_count is None
            else ref_count.reshape(1).to(device=device, dtype=torch.long)
        )
        ref_pos_parts: list[torch.Tensor] = []
        ref_valid_parts: list[torch.Tensor] = []
        for i in range(self.max_ref_images):
            active = (rc > i).reshape(1)
            if ref_grids is None:
                gh = torch.zeros((), dtype=torch.long, device=device)
                gw = torch.zeros((), dtype=torch.long, device=device)
            else:
                gh = ref_grids[i, 0].to(device=device, dtype=torch.long).clamp(min=0)
                gw = ref_grids[i, 1].to(device=device, dtype=torch.long).clamp(min=0)
            n_tok = (gh * gw).clamp(0, self.max_ref_tokens_per_image)
            slot_valid = active & (self.ref_arange < n_tok)
            safe_gw = gw.clamp(min=1)
            rh = (self.ref_arange // safe_gw).to(torch.float32)
            rw = (self.ref_arange % safe_gw).to(torch.float32)
            # Centered stride-1 offset matching comfyui-krea2edit `_imgids_offset`.
            off_h = ((th - gh.to(torch.float32)) * 0.5).clamp(min=0.0)
            off_w = ((tw - gw.to(torch.float32)) * 0.5).clamp(min=0.0)
            rf = torch.full_like(rh, float(i + 1))
            pos_i = torch.stack((rf, rh + off_h, rw + off_w), dim=-1)
            pos_i = torch.where(slot_valid.unsqueeze(-1), pos_i, torch.zeros_like(pos_i))
            ref_pos_parts.append(pos_i)
            ref_valid_parts.append(slot_valid)

        safe_tw = tw.to(torch.long).clamp(min=1)
        ih = (self.img_arange // safe_tw).to(torch.float32)
        iw = (self.img_arange % safe_tw).to(torch.float32)
        img_pos = torch.stack((torch.zeros_like(ih), ih, iw), dim=-1)

        pos_ids = torch.cat((txt_pos, *ref_pos_parts, img_pos), dim=0)
        ref_valid = torch.cat(ref_valid_parts, dim=0).unsqueeze(0)
        return pos_ids, ref_valid

    def _run_dit(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_length: torch.Tensor | None,
        ref_latents: torch.Tensor | None,
        ref_valid: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        timestep_f32: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = latents.shape[0]
        device = latents.device
        model_dtype = self.transformer.img_in.weight.dtype
        timestep = timestep_f32.reshape(1).expand(batch_size).to(model_dtype)
        temb = self.transformer.time_embed(timestep, dtype=model_dtype)
        temb_mod = self.transformer.time_mod_proj(F.gelu(temb, approximate="tanh"))

        if text_length is not None:
            raw_len = text_length.to(device=device, dtype=torch.long).reshape(-1)
            if raw_len.numel() == 1:
                raw_len = raw_len.expand(batch_size)
            live_user = (raw_len - self.prefix_len).clamp(min=0, max=self.max_middle_tokens)
            txt_mask = (self.text_indices.unsqueeze(0) < live_user.unsqueeze(1)) | (
                self.text_indices.unsqueeze(0) >= self.max_middle_tokens
            )
        else:
            txt_mask = torch.ones((batch_size, self.max_text_tokens), dtype=torch.bool, device=device)

        ref_in = (
            torch.zeros((batch_size, self.max_ref_tokens, self.patch_dim), dtype=model_dtype, device=device)
            if ref_latents is None
            else ref_latents.to(dtype=model_dtype)
        )
        ref_tokens = self.transformer.img_in(ref_in)
        img_tokens = self.transformer.img_in(latents.to(dtype=model_dtype))
        hidden = torch.cat((prompt_embeds.to(dtype=model_dtype), ref_tokens, img_tokens), dim=1)
        attn_mask = torch.cat((txt_mask, ref_valid.expand(batch_size, -1), self.image_valid.expand(batch_size, -1)), dim=1)[
            :, None, None, :
        ]

        for block in self.transformer.transformer_blocks:
            hidden = block(hidden, temb_mod, image_rotary_emb, attn_mask)

        target_hidden = hidden[:, self.max_text_tokens + self.max_ref_tokens :]
        return self.transformer.final_layer(target_hidden, temb).to(torch.float32)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        uncond_prompt_embeds: torch.Tensor | None = None,
        uncond_text_length: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: int | torch.Tensor | None = None,
        guidance_scale: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        device = latents.device
        t_val, _, _ = self._resolve_schedule_1d(step_index, step_count, device)
        pos_ids, ref_valid = self._build_positions_and_ref_mask(ref_grids, ref_count, image_width, image_height, device)
        cos, sin = self.transformer.rotary_emb(pos_ids)
        rotary = (cos.to(torch.float32), sin.to(torch.float32))
        v_cond = self._run_dit(latents, prompt_embeds, text_length, ref_latents, ref_valid, rotary, t_val)
        if uncond_prompt_embeds is None:
            return v_cond
        v_uncond = self._run_dit(latents, uncond_prompt_embeds, uncond_text_length, ref_latents, ref_valid, rotary, t_val)
        if guidance_scale is None:
            scale = v_cond.new_tensor(self.default_guidance_scale)
        elif isinstance(guidance_scale, (int, float)):
            scale = v_cond.new_tensor(float(guidance_scale))
        else:
            scale = guidance_scale.reshape(()).to(device=device, dtype=torch.float32)
        return v_uncond + scale * (v_cond - v_uncond)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        uncond_prompt_embeds: torch.Tensor | None = None,
        uncond_text_length: torch.Tensor | None = None,
        ref_latents: torch.Tensor | None = None,
        ref_grids: torch.Tensor | None = None,
        ref_count: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        step_count: int | torch.Tensor | None = None,
        guidance_scale: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            uncond_prompt_embeds=uncond_prompt_embeds,
            uncond_text_length=uncond_text_length,
            ref_latents=ref_latents,
            ref_grids=ref_grids,
            ref_count=ref_count,
            image_width=image_width,
            image_height=image_height,
            step_count=step_count,
            guidance_scale=guidance_scale,
        )
        _, sigma, sigma_next = self._resolve_schedule_1d(step_index, step_count, latents.device)
        dt = (sigma_next - sigma).view(1, 1, 1)
        return (latents.to(torch.float32) + dt * velocity).contiguous()
