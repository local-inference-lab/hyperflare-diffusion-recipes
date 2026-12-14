# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vanilla Diffusers ENCODE, DENOISE, and DECODE modules for Z-Image-Turbo.

Each stage wraps upstream `transformers` (`Qwen3Model`) and `diffusers>=0.43.0`
(`ZImageTransformer2DModel`, `AutoencoderKL`, `FlowMatchEulerDiscreteScheduler`)
without custom FlashInfer kernels while keeping tensor shapes static and
CUDA-graph-capturable:

- `ZImageTurboTextEncoder` (`ENCODE`): truncates `Qwen3Model` to `layers[:-1]`
  and omits final `norm`, returning exact `hidden_states[-2]`.
- `ZImageTurboDenoiser` (`DENOISE`): wraps `ZImageTransformer2DModel` with
  precomputed 3-axis rotary frequencies, static patchify/unpatchify, fixed
  shifted flow-matching sigmas (`shift=3.0`), and an in-graph FP32 Euler update.
- `ZImageTurboDecoder` (`DECODE`): wraps `AutoencoderKL`'s decoder path with
  `scaling_factor`/`shift_factor` denormalization and `[-1, 1]` -> contiguous
  `uint8[H, W, 3]` (or `uint8[B, H, W, 3]`) rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import SEQ_MULTI_OF, ZImageTransformer2DModel
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    flow_match_shifted_sigmas,
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_SHIFT,
    DEFAULT_STEPS,
    PATCH_SIZE,
    VAE_SPATIAL_COMPRESSION,
)


class PackedZImageAttention:
    """Z-Image single-stream attention with one joint QKV projection."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        query, key, value = (part.unflatten(-1, (attn.heads, -1)) for part in attn.to_qkv.project(hidden_states))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if freqs_cis is not None:
            def rotate(x):
                pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
                return torch.view_as_real(pairs * freqs_cis.unsqueeze(2)).flatten(-2).to(x.dtype)

            query, key = rotate(query), rotate(key)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        out = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        return attn.to_out[1](attn.to_out[0](out.flatten(2, 3).to(query.dtype)))


class ZImageTurboTextEncoder(nn.Module):
    """Qwen3 text encoder truncated to return exact penultimate `hidden_states[-2]`.

    `ZImagePipeline._encode_prompt` consumes `text_encoder(..., output_hidden_states=True).hidden_states[-2]`,
    which is the output of `layers[num_hidden_layers - 2]` before the last
    decoder layer and final RMSNorm. Dropping `layers[-1]` and `norm` produces
    bit-exact embeddings with lower device memory footprint.
    """

    def __init__(self, text_encoder: nn.Module) -> None:
        super().__init__()
        if not hasattr(text_encoder, "layers") or len(text_encoder.layers) < 2:
            raise ValueError("ZImageTurboTextEncoder requires a Qwen3Model with at least 2 layers")
        self.hidden_size = int(text_encoder.config.hidden_size)
        self.embed_tokens = text_encoder.embed_tokens
        self.rotary_emb = text_encoder.rotary_emb
        self.layers = nn.ModuleList(list(text_encoder.layers[:-1]))

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        subfolder: str = "text_encoder",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> ZImageTurboTextEncoder:
        """Load `Qwen3Model` from `text_encoder` and discard the unused final layer and norm."""
        from transformers import Qwen3Model

        full_model = Qwen3Model.from_pretrained(snapshot, subfolder=subfolder, torch_dtype=dtype)
        wrapper = cls(full_model)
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
        """Encode `(B, T)` token IDs into penultimate `(B, T, hidden_size)` states."""
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, seq_len)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        causal_mask = None
        if attention_mask is not None:
            from transformers.masking_utils import create_causal_mask

            causal_mask = create_causal_mask(
                config=self.layers[0].self_attn.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=position_ids,
            )

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
        return hidden_states


class ZImageTurboDenoiser(nn.Module):
    """Single-step CUDA-graph-safe Z-Image-Turbo denoiser over fixed-shape tensors.

    Executes the exact `ZImageTransformer2DModel` submodules on static-shape
    tensors with precomputed 3-axis complex RoPE tables, avoiding upstream
    `forward`'s per-call Python list packing and lazy CPU RoPE initialization.
    Applies the FP32 Euler update matching `FlowMatchEulerDiscreteScheduler`
    on `noise_pred = -model_out`:
        `x_next = x_t.float() + (sigma - sigma_next) * model_out.float()`.
    """

    def __init__(
        self,
        transformer: ZImageTransformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        shift: float = DEFAULT_SHIFT,
        patch_size: int = PATCH_SIZE,
        f_patch_size: int = 1,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        if text_seq_len <= 0 or text_seq_len % SEQ_MULTI_OF != 0:
            raise ValueError(f"text_seq_len must be a positive multiple of {SEQ_MULTI_OF}, got {text_seq_len}")
        if patch_size not in transformer.all_patch_size or f_patch_size not in transformer.all_f_patch_size:
            raise ValueError(f"patch ({patch_size}, {f_patch_size}) not configured in ZImageTransformer2DModel")

        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        for res_w, res_h in canvas_list:
            if res_w % CANVAS_MULTIPLE or res_h % CANVAS_MULTIPLE:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by {CANVAS_MULTIPLE}")

        self.transformer = transformer
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.resolutions = canvas_list
        self.text_seq_len = text_seq_len
        self.patch_size = patch_size
        self.f_patch_size = f_patch_size
        self.patch_key = f"{patch_size}-{f_patch_size}"
        self.latent_channels = int(transformer.in_channels)
        self.patch_dim = patch_size * patch_size * f_patch_size * self.latent_channels
        self.latent_height = self.height // vae_spatial_compression
        self.latent_width = self.width // vae_spatial_compression
        self.grid_h = self.latent_height // patch_size
        self.grid_w = self.latent_width // patch_size
        self.ori_image_tokens = self.grid_h * self.grid_w
        self.image_pad_len = (-self.ori_image_tokens) % SEQ_MULTI_OF
        self.total_image_tokens = self.ori_image_tokens + self.image_pad_len

        sigmas, timesteps = flow_match_shifted_sigmas(
            num_steps, shift=shift, use_dynamic_shifting=False
        )
        # ZImagePipeline negates transformer output before FlowMatchEulerDiscreteScheduler.step,
        # which algebraically equals a data-ward Euler step on the raw transformer output.
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

        # Precompute static 3-axis RoPE tables matching ZImageTransformer2DModel.patchify_and_embed.
        cap_pos_ids = ZImageTransformer2DModel.create_coordinate_grid(
            size=(text_seq_len, 1, 1), start=(1, 0, 0), device=torch.device("cpu")
        ).flatten(0, 2)
        freqs_table = transformer.rope_embedder.precompute_freqs_cis(
            transformer.rope_embedder.axes_dims,
            transformer.rope_embedder.axes_lens,
            theta=transformer.rope_embedder.theta,
        )
        cap_freqs = torch.cat([freqs_table[axis][cap_pos_ids[:, axis]] for axis in range(3)], dim=-1).unsqueeze(0)

        img_freqs_list: list[torch.Tensor] = []
        unified_freqs_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = (res_h // vae_spatial_compression) // patch_size
            grid_w = (res_w // vae_spatial_compression) // patch_size
            if grid_h * grid_w != self.ori_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} patches, expected {self.ori_image_tokens}"
                )
            ori_img_pos_ids = ZImageTransformer2DModel.create_coordinate_grid(
                size=(1, grid_h, grid_w), start=(text_seq_len + 1, 0, 0), device=torch.device("cpu")
            ).flatten(0, 2)
            if self.image_pad_len > 0:
                pad_pos_ids = torch.zeros((self.image_pad_len, 3), dtype=torch.int32)
                img_pos_ids = torch.cat((ori_img_pos_ids, pad_pos_ids), dim=0)
            else:
                img_pos_ids = ori_img_pos_ids
            entry_img_freqs = torch.cat(
                [freqs_table[axis][img_pos_ids[:, axis]] for axis in range(3)], dim=-1
            ).unsqueeze(0)
            img_freqs_list.append(entry_img_freqs)
            unified_freqs_list.append(torch.cat((entry_img_freqs, cap_freqs), dim=1))

        if self.image_pad_len > 0:
            img_pad_mask = torch.cat(
                (
                    torch.zeros((self.ori_image_tokens,), dtype=torch.bool),
                    torch.ones((self.image_pad_len,), dtype=torch.bool),
                ),
                dim=0,
            )
        else:
            img_pad_mask = torch.zeros((self.ori_image_tokens,), dtype=torch.bool)

        self.register_buffer("cap_freqs", cap_freqs.contiguous(), persistent=False)
        self.register_buffer("img_freqs", img_freqs_list[0].contiguous(), persistent=False)
        self.register_buffer("unified_freqs", unified_freqs_list[0].contiguous(), persistent=False)
        self.register_buffer("img_freqs_table", torch.cat(img_freqs_list, dim=0).contiguous(), persistent=False)
        self.register_buffer(
            "unified_freqs_table", torch.cat(unified_freqs_list, dim=0).contiguous(), persistent=False
        )
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer("img_pad_mask", img_pad_mask.view(1, -1, 1).contiguous(), persistent=False)
        self.register_buffer("cap_indices", torch.arange(text_seq_len, dtype=torch.long), persistent=False)

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        num_steps: int = DEFAULT_STEPS,
        shift: float = DEFAULT_SHIFT,
        subfolder: str = "transformer",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> ZImageTurboDenoiser:
        """Load `ZImageTransformer2DModel` from `transformer` and wrap for fixed-shape execution."""
        transformer = ZImageTransformer2DModel.from_pretrained(
            snapshot,
            subfolder=subfolder,
            torch_dtype=dtype,
        )
        wrapper = cls(
            transformer,
            width=width,
            height=height,
            text_seq_len=text_seq_len,
            num_steps=num_steps,
            shift=shift,
        )
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def _patchify(self, latents: torch.Tensor) -> torch.Tensor:
        """Patchify `(B, C, H_lat, W_lat)` into `(B, total_image_tokens, pH * pW * C)`."""
        batch_size, channels, _, _ = latents.shape
        p = self.patch_size
        patches = latents.view(batch_size, channels, 1, self.grid_h, p, self.grid_w, p)
        patches = patches.permute(0, 2, 3, 5, 4, 6, 1).reshape(
            batch_size, self.ori_image_tokens, p * p * channels
        )
        if self.image_pad_len > 0:
            tail = patches[:, -1:, :].expand(batch_size, self.image_pad_len, patches.shape[-1])
            patches = torch.cat((patches, tail), dim=1)
        return patches

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        """Unpatchify `(B, total_image_tokens, pH * pW * C)` back to `(B, C, H_lat, W_lat)`."""
        batch_size = tokens.shape[0]
        p = self.patch_size
        active = tokens[:, : self.ori_image_tokens, :]
        grid = active.view(batch_size, 1, self.grid_h, self.grid_w, 1, p, p, self.latent_channels)
        return grid.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            batch_size, self.latent_channels, self.latent_height, self.latent_width
        ).contiguous()

    def _select_freqs(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return self.img_freqs, self.unified_freqs
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        img_f = self.img_freqs
        uni_f = self.unified_freqs
        for idx in range(1, len(self.resolutions)):
            img_f = torch.where(matches[idx], self.img_freqs_table[idx : idx + 1], img_f)
            uni_f = torch.where(matches[idx], self.unified_freqs_table[idx : idx + 1], uni_f)
        return img_f, uni_f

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
        """Run one `ZImageTransformer2DModel` forward pass on 4-D or packed 3-D latents."""
        packed_input = latents.ndim == 3
        if packed_input:
            if tuple(latents.shape[1:]) != (self.ori_image_tokens, self.patch_dim):
                raise ValueError(
                    f"expected packed latents (B, {self.ori_image_tokens}, {self.patch_dim}), "
                    f"got {tuple(latents.shape)}"
                )
        elif latents.ndim != 4 or tuple(latents.shape[1:]) != (
            self.latent_channels,
            self.latent_height,
            self.latent_width,
        ):
            raise ValueError(
                f"expected latents (B, {self.latent_channels}, {self.latent_height}, {self.latent_width}), "
                f"got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(
                f"expected prompt_embeds (B, {self.text_seq_len}, cap_feat_dim), got {tuple(prompt_embeds.shape)}"
            )

        batch_size = latents.shape[0]
        model_dtype = self.transformer.all_x_embedder[self.patch_key].weight.dtype

        t_val = self.schedule.timestep_at(step_index)
        if t_val.numel() == 1:
            t_val = t_val.expand(batch_size)
        adaln_input = self.transformer.t_embedder(t_val * self.transformer.t_scale).to(model_dtype)

        # Patchify (when 4-D), pad to SEQ_MULTI_OF, project, and refine image tokens.
        if packed_input:
            x_patches = latents.to(model_dtype)
            if self.image_pad_len > 0:
                tail = x_patches[:, -1:, :].expand(batch_size, self.image_pad_len, self.patch_dim)
                x_patches = torch.cat((x_patches, tail), dim=1)
        else:
            x_patches = self._patchify(latents.to(model_dtype))

        img_freqs_base, unified_freqs_base = self._select_freqs(image_width, image_height)
        x = self.transformer.all_x_embedder[self.patch_key](x_patches)
        if self.image_pad_len > 0:
            x = torch.where(self.img_pad_mask, self.transformer.x_pad_token.to(x.dtype), x)
        x_freqs = img_freqs_base.expand(batch_size, -1, -1)
        for layer in self.transformer.noise_refiner:
            x = layer(x, None, x_freqs, adaln_input)

        # Project, apply learned pad token to right-padded positions if text_length is given, and refine caption tokens.
        cap = self.transformer.cap_embedder(prompt_embeds.to(model_dtype))
        if text_length is not None:
            live_len = text_length.to(device=cap.device, dtype=torch.long).reshape(-1)
            if live_len.numel() == 1:
                live_len = live_len.expand(batch_size)
            cap_pad_mask = (self.cap_indices.unsqueeze(0) >= live_len.unsqueeze(1)).unsqueeze(-1)
            cap = torch.where(cap_pad_mask, self.transformer.cap_pad_token.to(cap.dtype), cap)
        cap_freqs = self.cap_freqs.expand(batch_size, -1, -1)
        for layer in self.transformer.context_refiner:
            cap = layer(cap, None, cap_freqs)

        # Basic mode unified sequence order: [image_tokens, caption_tokens].
        unified = torch.cat((x, cap), dim=1)
        unified_freqs = unified_freqs_base.expand(batch_size, -1, -1)
        for layer in self.transformer.layers:
            unified = layer(unified, None, unified_freqs, adaln_input)

        unified = self.transformer.all_final_layer[self.patch_key](unified, c=adaln_input)
        if packed_input:
            return unified[:, : self.ori_image_tokens, :].contiguous()
        return self._unpatchify(unified[:, : self.total_image_tokens, :])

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
        """Predict velocity for `step_index` and return FP32 Euler-updated latents."""
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        return self.schedule.step(latents, velocity, step_index, out_dtype=torch.float32)


class ZImageTurboDecoder(nn.Module):
    """Z-Image-Turbo Flux-style `AutoencoderKL` decoder outputting contiguous `uint8` HWC RGB.

    Drops the VAE encoder weights unused in text-to-image serving, rescales
    latents by `(latents / scaling_factor) + shift_factor`, decodes `[-1, 1]`
    RGB, and rounds to contiguous `uint8[H, W, 3]` (when `squeeze_batch=True`
    and `B == 1`) or `uint8[B, H, W, 3]`. Accepts either 4-D `(B, C, H_lat, W_lat)`
    latents or 3-D packed `(B, num_patches, pH * pW * C)` latents when `width` and
    `height` are provided.
    """

    def __init__(
        self,
        vae: AutoencoderKL,
        *,
        width: int | None = None,
        height: int | None = None,
        patch_size: int = PATCH_SIZE,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        squeeze_batch: bool = True,
    ) -> None:
        super().__init__()
        self.scaling_factor = float(vae.config.scaling_factor)
        self.shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
        self.latent_channels = int(vae.config.latent_channels)
        self.patch_size = patch_size
        self.width = width
        self.height = height
        self.latent_height = None if height is None else height // vae_spatial_compression
        self.latent_width = None if width is None else width // vae_spatial_compression
        self.squeeze_batch = squeeze_batch
        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int | None = None,
        height: int | None = None,
        subfolder: str = "vae",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        squeeze_batch: bool = True,
    ) -> ZImageTurboDecoder:
        """Load `AutoencoderKL` from `vae` and discard encoder submodules."""
        vae = AutoencoderKL.from_pretrained(snapshot, subfolder=subfolder, torch_dtype=dtype)
        wrapper = cls(vae, width=width, height=height, squeeze_batch=squeeze_batch)
        del vae
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D or 4-D `(B, C, H_lat, W_lat)` latents into contiguous `uint8` HWC RGB."""
        if latents.ndim == 3:
            if self.latent_height is None or self.latent_width is None:
                raise ValueError("decoding packed 3-D Z-Image latents requires width and height on ZImageTurboDecoder")
            batch_size = latents.shape[0]
            p = self.patch_size
            grid_h = self.latent_height // p
            grid_w = self.latent_width // p
            latents = (
                latents.view(batch_size, 1, grid_h, grid_w, 1, p, p, self.latent_channels)
                .permute(0, 7, 1, 4, 2, 5, 3, 6)
                .reshape(batch_size, self.latent_channels, self.latent_height, self.latent_width)
                .contiguous()
            )
        elif latents.ndim != 4:
            raise ValueError(f"expected 3-D packed or 4-D latents, got {tuple(latents.shape)}")
        decode_dtype = next(self.decoder.parameters()).dtype
        scaled = (latents.to(decode_dtype) / self.scaling_factor) + self.shift_factor
        if self.post_quant_conv is not None:
            scaled = self.post_quant_conv(scaled)
        rgb = self.decoder(scaled)
        hwc = unit_range_rgb_to_uint8_hwc(rgb, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class ZImageTurboStages:
    """Loaded vanilla Diffusers ENCODE, DENOISE, and DECODE modules for one resolution."""

    encode: ZImageTurboTextEncoder
    denoise: ZImageTurboDenoiser
    decode: ZImageTurboDecoder


def load_z_image_turbo_stages(
    snapshot: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    text_seq_len: int = 512,
    num_steps: int = DEFAULT_STEPS,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> ZImageTurboStages:
    """Load all three Z-Image-Turbo stages from a local or cached Diffusers snapshot."""
    return ZImageTurboStages(
        encode=ZImageTurboTextEncoder.from_pretrained(snapshot, dtype=dtype, device=device),
        denoise=ZImageTurboDenoiser.from_pretrained(
            snapshot,
            width=width,
            height=height,
            text_seq_len=text_seq_len,
            num_steps=num_steps,
            dtype=dtype,
            device=device,
        ),
        decode=ZImageTurboDecoder.from_pretrained(snapshot, dtype=dtype, device=device),
    )
