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

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import unit_range_rgb_to_uint8_hwc
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    DEFAULT_MAX_TEXT_TOKENS,
    DISTILLED_TIMESTEP_MU,
    MAX_STEPS,
    PATCH_SIZE,
    PROMPT_PREFIX_TOKENS,
    PROMPT_SUFFIX_TOKENS,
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
    scheduler_config: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `(sigmas_table, timesteps_table)` for distilled `Krea2Pipeline` across `1..=max_steps`.

    Returns:
    - `sigmas_table`: `float32[max_steps + 1, max_steps + 1]` where row `n` holds
      `scheduler.sigmas` of length `n + 1` (ending in `0.0`).
    - `timesteps_table`: `float32[max_steps + 1, max_steps]` where row `n` holds
      `scheduler.timesteps / num_train_timesteps` in `[0, 1]`.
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

    num_train_timesteps = float(scheduler.config.num_train_timesteps)
    sigmas_table = torch.zeros((max_steps + 1, max_steps + 1), dtype=torch.float32)
    timesteps_table = torch.zeros((max_steps + 1, max_steps), dtype=torch.float32)

    for n in range(1, max_steps + 1):
        raw_sigmas = np.linspace(1.0, 1.0 / n, n)
        scheduler.set_timesteps(n, sigmas=raw_sigmas, mu=float(mu))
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
