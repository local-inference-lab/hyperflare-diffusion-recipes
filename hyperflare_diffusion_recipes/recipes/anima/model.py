# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and DECODE modules for Anima / AniSee.

Wraps `transformers.Qwen3Model`, `diffusers.AnimaTextConditioner`,
`diffusers.CosmosTransformer3DModel`, and `diffusers.AutoencoderKLQwenImage`
with static shapes and zero host synchronization:

- `AnimaTextEncoder` (`ENCODE`): encodes Qwen3-0.6B hidden states and maps
  Qwen token IDs to T5 token IDs on-device via a precomputed lookup table
  (`qwen_to_t5_table`) so `AnimaTextConditioner` executes inside CUDA graphs.
- `AnimaDenoiser` (`DENOISE`): precomputes FP32 `FlowMatchEulerDiscreteScheduler`
  (`shift=3.0`) schedule tables across `1..=max_steps`, runs single-frame
  `CosmosTransformer3DModel` with pre-sized zero `padding_mask`, applies runtime
  classifier-free guidance against baked negative embeddings when `guidance_scale > 1`,
  and performs one FP32 FlowMatch Euler step.
- `AnimaDecoder` (`DECODE`): unpacks `(B, num_patches, 64)` latents into
  `(B, 16, 1, H_lat, W_lat)`, applies `latents / (1 / std) + mean`, runs
  stateless single-frame `AutoencoderKLQwenImage.decode`, and emits contiguous
  `IMAGE_RGB_U8`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from diffusers.models import AnimaTextConditioner, CosmosTransformer3DModel
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import unit_range_rgb_to_uint8_hwc
from hyperflare_diffusion_recipes.recipes.anima.recipe import (
    DEFAULT_GUIDANCE_SCALE,
    FLOW_SHIFT,
    MAX_STEPS,
    MIN_COND_SEQ_LEN,
    PATCH_SIZE,
    VAE_SPATIAL_COMPRESSION,
    _COMFY_BLOCK_RE,
    _COMFY_BLOCK_SUBKEY_MAP,
    _COMFY_DIRECT_MAP,
)


def pack_anima_latents(
    latents: torch.Tensor,
    *,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Pack `(B, C, 1, H_lat, W_lat)` into `(B, (H_lat//p_h)*(W_lat//p_w), C*p_t*p_h*p_w)`."""
    if latents.ndim != 5:
        raise ValueError(f"expected 5-D latents (B, C, T, H, W), got {tuple(latents.shape)}")
    b, c, t, h, w = latents.shape
    p_t, p_h, p_w = (int(x) for x in patch_size)
    if t != p_t or h % p_h or w % p_w:
        raise ValueError(f"latent shape {tuple(latents.shape)} incompatible with patch_size={patch_size}")
    return (
        latents.view(b, c, t // p_t, p_t, h // p_h, p_h, w // p_w, p_w)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(b, (t // p_t) * (h // p_h) * (w // p_w), c * p_t * p_h * p_w)
        .contiguous()
    )


def unpack_anima_latents(
    latents: torch.Tensor,
    *,
    height: int,
    width: int,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
) -> torch.Tensor:
    """Unpack `(B, num_patches, C*p_t*p_h*p_w)` into `(B, C, 1, H_lat, W_lat)`."""
    if latents.ndim != 3:
        raise ValueError(f"expected 3-D packed latents (B, N, D), got {tuple(latents.shape)}")
    b, _, d = latents.shape
    p_t, p_h, p_w = (int(x) for x in patch_size)
    c = d // (p_t * p_h * p_w)
    h_lat = int(height) // int(vae_spatial_compression)
    w_lat = int(width) // int(vae_spatial_compression)
    return (
        latents.view(b, 1, h_lat // p_h, w_lat // p_w, c, p_t, p_h, p_w)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(b, c, p_t, h_lat, w_lat)
        .contiguous()
    )


def build_anima_schedule_tables(
    *,
    max_steps: int = MAX_STEPS,
    shift: float = FLOW_SHIFT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `(sigmas_table, timesteps_table)` using `FlowMatchEulerDiscreteScheduler`."""
    scheduler = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256,
        base_shift=0.5,
        invert_sigmas=False,
        max_image_seq_len=4096,
        max_shift=1.15,
        num_train_timesteps=1000,
        shift=float(shift),
        shift_terminal=None,
        stochastic_sampling=False,
        time_shift_type="exponential",
    )
    num_train_timesteps = float(scheduler.config.num_train_timesteps)
    sigmas_table = torch.zeros((max_steps + 1, max_steps + 1), dtype=torch.float32)
    timesteps_table = torch.zeros((max_steps + 1, max_steps), dtype=torch.float32)
    for n in range(1, max_steps + 1):
        scheduler.set_timesteps(n)
        sigmas_table[n, : n + 1] = scheduler.sigmas.to(torch.float32)
        timesteps_table[n, :n] = scheduler.timesteps.to(torch.float32) / num_train_timesteps
    return sigmas_table, timesteps_table


def build_qwen_to_t5_table(
    qwen_tokenizer: Any,
    t5_tokenizer: Any,
    *,
    qwen_vocab_size: int,
    t5_unk_id: int = 2,
) -> torch.Tensor:
    """Build an on-device `int64[qwen_vocab_size]` approximate token lookup from Qwen3 IDs to T5 IDs."""
    table = torch.full((int(qwen_vocab_size),), int(t5_unk_id), dtype=torch.int64)
    for qid in range(int(qwen_vocab_size)):
        try:
            piece = qwen_tokenizer.decode([qid], skip_special_tokens=True)
        except Exception:
            continue
        if not piece:
            continue
        try:
            t_ids = t5_tokenizer.encode(piece, add_special_tokens=False)
        except Exception:
            continue
        if t_ids:
            table[qid] = int(t_ids[0])
    return table


def load_anima_single_file_weights(
    safetensors_path: str | Path,
    transformer: CosmosTransformer3DModel,
    text_conditioner: AnimaTextConditioner,
) -> tuple[int, int]:
    """Load a ComfyUI single-file Anima/AniSee `.safetensors` into Diffusers modules in-place.

    Returns `(loaded_transformer_keys, loaded_conditioner_keys)`.
    """
    from safetensors import safe_open

    dit_sd: dict[str, torch.Tensor] = {}
    cond_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(safetensors_path), framework="pt") as f:
        for raw_key in f.keys():
            s = raw_key
            for prefix in ("model.diffusion_model.", "diffusion_model."):
                if s.startswith(prefix):
                    s = s[len(prefix) :]
                    break
            if s.startswith("llm_adapter."):
                cond_sd[s[len("llm_adapter.") :]] = f.get_tensor(raw_key)
                continue
            stem, _, suffix = s.rpartition(".")
            if stem in _COMFY_DIRECT_MAP:
                target_stem = _COMFY_DIRECT_MAP[stem].removeprefix("dit.")
                dit_sd[f"{target_stem}.{suffix}"] = f.get_tensor(raw_key)
                continue
            m = _COMFY_BLOCK_RE.fullmatch(stem)
            if m is not None:
                idx, sub = m.groups()
                mapped_sub = _COMFY_BLOCK_SUBKEY_MAP.get(sub)
                if mapped_sub is not None:
                    dit_sd[f"transformer_blocks.{idx}.{mapped_sub}.{suffix}"] = f.get_tensor(raw_key)
                    continue
            raise KeyError(f"Unmapped Anima single-file weight key: {raw_key!r}")

    transformer.load_state_dict(dit_sd, strict=True)
    text_conditioner.load_state_dict(cond_sd, strict=True)
    return len(dit_sd), len(cond_sd)


class AnimaTextEncoder(nn.Module):
    """Combined `Qwen3Model` + `AnimaTextConditioner` stage for CUDA-graph-safe `ENCODE`."""

    def __init__(
        self,
        text_encoder: nn.Module,
        text_conditioner: AnimaTextConditioner,
        *,
        qwen_to_t5_table: torch.Tensor | None = None,
        t5_eos_token_id: int = 1,
        t5_pad_token_id: int = 0,
        min_sequence_length: int = MIN_COND_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.text_conditioner = text_conditioner
        self.hidden_size = int(text_conditioner.config.target_dim)
        self.min_sequence_length = int(min_sequence_length)
        self.t5_eos_token_id = int(t5_eos_token_id)
        self.t5_pad_token_id = int(t5_pad_token_id)

        vocab_size = int(text_encoder.config.vocab_size)
        if qwen_to_t5_table is None:
            # Deterministic fallback identity modulo target vocab (used only by synthetic tests).
            t5_vocab = int(text_conditioner.config.target_vocab_size)
            qwen_to_t5_table = torch.arange(vocab_size, dtype=torch.int64) % max(1, t5_vocab)
        self.register_buffer("qwen_to_t5_table", qwen_to_t5_table.to(torch.int64).contiguous(), persistent=True)

    @torch.no_grad()
    def encode_direct(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        t5_input_ids: torch.Tensor,
        t5_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact forward pass accepting explicit `t5_input_ids` (used for parity tests and baked negatives)."""
        out_dtype = next(self.text_conditioner.parameters()).dtype
        qwen_out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        ).last_hidden_state.to(dtype=out_dtype)
        qwen_out = qwen_out * attention_mask.to(dtype=out_dtype).unsqueeze(-1)
        embeds = self.text_conditioner(
            source_hidden_states=qwen_out,
            target_input_ids=t5_input_ids,
            target_attention_mask=t5_attention_mask,
            source_attention_mask=attention_mask,
        )
        if embeds.shape[1] < self.min_sequence_length:
            embeds = F.pad(embeds, (0, 0, 0, self.min_sequence_length - embeds.shape[1]))
        return embeds[:, : self.min_sequence_length].to(dtype=out_dtype).contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor,
    ) -> torch.Tensor:
        """Encode padded Qwen token IDs `(B, L)` into `(B, min_sequence_length, target_dim)` with zero host sync."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        pos = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0)
        qlen = text_length.reshape(batch_size, 1).to(device=device, dtype=torch.int64).clamp(1, seq_len)
        attn_mask = (pos < qlen).to(torch.int64)

        safe_ids = torch.where(attn_mask.bool(), input_ids.to(torch.int64), 0)
        safe_ids = safe_ids.clamp(0, self.qwen_to_t5_table.shape[0] - 1)
        t5_ids = self.qwen_to_t5_table.index_select(0, safe_ids.reshape(-1)).view(batch_size, seq_len)
        t5_ids = torch.where(attn_mask.bool(), t5_ids, self.t5_pad_token_id)

        # Pad one slot for trailing T5 EOS when seq_len < min_sequence_length.
        t5_cap = max(seq_len, self.min_sequence_length)
        if seq_len < t5_cap:
            pad_tail = torch.full((batch_size, t5_cap - seq_len), self.t5_pad_token_id, dtype=torch.int64, device=device)
            t5_full = torch.cat((t5_ids, pad_tail), dim=1)
            mask_tail = torch.zeros((batch_size, t5_cap - seq_len), dtype=torch.int64, device=device)
            t5_mask = torch.cat((attn_mask, mask_tail), dim=1)
        else:
            t5_full = t5_ids[:, :t5_cap]
            t5_mask = attn_mask[:, :t5_cap]

        eos_pos = (qlen).clamp(0, t5_cap - 1)
        t5_full = t5_full.scatter(1, eos_pos, self.t5_eos_token_id)
        t5_mask = t5_mask.scatter(1, eos_pos, 1)

        # Cap sequence passed to conditioner to min_sequence_length for fixed graph shapes.
        t5_full = t5_full[:, : self.min_sequence_length]
        t5_mask = t5_mask[:, : self.min_sequence_length]
        return self.encode_direct(
            safe_ids,
            attn_mask,
            t5_full,
            t5_mask,
        )


class AnimaDenoiser(nn.Module):
    """Single-frame `CosmosTransformer3DModel` denoiser with runtime CFG and FP32 Euler step."""

    def __init__(
        self,
        transformer: CosmosTransformer3DModel,
        *,
        width: int,
        height: int,
        resolutions: Sequence[tuple[int, int]] | None = None,
        max_steps: int = MAX_STEPS,
        shift: float = FLOW_SHIFT,
        default_guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.width = int(width)
        self.height = int(height)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.h_lat = self.height // self.vae_spatial_compression
        self.w_lat = self.width // self.vae_spatial_compression
        self.in_channels = int(transformer.config.in_channels)
        self.max_steps = int(max_steps)
        self.default_guidance_scale = float(default_guidance_scale)
        # Single-pass capture when default_guidance_scale == 1.0 (turbo models); two-pass CFG otherwise.
        self.enable_cfg = self.default_guidance_scale > 1.0
        del resolutions

        sigmas_table, timesteps_table = build_anima_schedule_tables(max_steps=self.max_steps, shift=shift)
        self.register_buffer("sigmas_table", sigmas_table, persistent=False)
        self.register_buffer("timesteps_table", timesteps_table, persistent=False)
        self.register_buffer(
            "padding_mask",
            torch.zeros((1, 1, self.h_lat, self.w_lat), dtype=torch.float32),
            persistent=False,
        )

    def _predict_velocity(
        self,
        latents_5d: torch.Tensor,
        timestep_scalar: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        dit_dtype = next(self.transformer.parameters()).dtype
        bs = latents_5d.shape[0]
        t_arg = timestep_scalar.reshape(1).expand(bs).to(device=latents_5d.device, dtype=dit_dtype)
        pm = self.padding_mask.to(device=latents_5d.device, dtype=dit_dtype)
        out = self.transformer(
            hidden_states=latents_5d.to(dtype=dit_dtype),
            timestep=t_arg,
            encoder_hidden_states=encoder_hidden_states.to(dtype=dit_dtype),
            padding_mask=pm if bool(self.transformer.config.concat_padding_mask) else None,
            return_dict=False,
        )[0]
        return out.to(torch.float32)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: torch.Tensor,
        *,
        total_steps: torch.Tensor,
        neg_prompt_embeds: torch.Tensor | None = None,
        guidance_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance packed latents `(B, N, 64)` by one FlowMatch Euler step with optional CFG."""
        device = latents.device
        n_steps = total_steps.reshape(()).to(device=device, dtype=torch.int64).clamp(1, self.max_steps)
        s_idx = step_index.reshape(()).to(device=device, dtype=torch.int64).clamp(0, self.max_steps - 1)
        sigma_stride = self.sigmas_table.shape[1]
        t_stride = self.timesteps_table.shape[1]
        flat_sigma = self.sigmas_table.reshape(-1)
        sigma_pos = (n_steps * sigma_stride + s_idx).reshape(1)
        sigma = flat_sigma.index_select(0, sigma_pos).reshape(()).to(torch.float32)
        sigma_next = flat_sigma.index_select(0, sigma_pos + 1).reshape(()).to(torch.float32)
        t_pos = (n_steps * t_stride + s_idx).reshape(1)
        t_norm = self.timesteps_table.reshape(-1).index_select(0, t_pos).reshape(()).to(torch.float32)

        lat_5d = unpack_anima_latents(
            latents.to(torch.float32),
            height=self.height,
            width=self.width,
            patch_size=self.patch_size,
            vae_spatial_compression=self.vae_spatial_compression,
        )
        v_cond = self._predict_velocity(lat_5d, t_norm, prompt_embeds)
        if self.enable_cfg and neg_prompt_embeds is not None:
            v_uncond = self._predict_velocity(lat_5d, t_norm, neg_prompt_embeds)
            if guidance_scale is not None:
                scale = guidance_scale.reshape(()).to(device=device, dtype=torch.float32)
            else:
                scale = v_cond.new_tensor(self.default_guidance_scale)
            velocity = v_uncond + scale * (v_cond - v_uncond)
        else:
            velocity = v_cond

        dt = sigma_next - sigma
        next_5d = lat_5d + dt * velocity
        next_packed = pack_anima_latents(next_5d, patch_size=self.patch_size)
        return next_packed, latents.to(torch.float32), sigma.reshape(1)


class AnimaDecoder(nn.Module):
    """Stateless single-frame `AutoencoderKLQwenImage` decoder emitting contiguous `IMAGE_RGB_U8`."""

    def __init__(
        self,
        vae: AutoencoderKLQwenImage,
        *,
        width: int,
        height: int,
        patch_size: tuple[int, int, int] = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.width = int(width)
        self.height = int(height)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.vae_spatial_compression = int(vae_spatial_compression)
        z_dim = int(vae.config.z_dim)
        mean = torch.tensor(list(vae.config.latents_mean), dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        std = torch.tensor(list(vae.config.latents_std), dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        self.register_buffer("latents_mean", mean, persistent=False)
        self.register_buffer("latents_std", std, persistent=False)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed latents `(B, N, 64)` into `uint8[B, H, W, 3]`."""
        vae_dtype = next(self.vae.parameters()).dtype
        lat_5d = unpack_anima_latents(
            latents.to(torch.float32),
            height=self.height,
            width=self.width,
            patch_size=self.patch_size,
            vae_spatial_compression=self.vae_spatial_compression,
        )
        denorm = lat_5d * self.latents_std.to(lat_5d.device) + self.latents_mean.to(lat_5d.device)
        decoded = self.vae.decode(denorm.to(dtype=vae_dtype), return_dict=False)[0][:, :, 0].to(torch.float32)
        unit = (decoded * 0.5 + 0.5).clamp(0.0, 1.0)
        return unit_range_rgb_to_uint8_hwc(unit)
