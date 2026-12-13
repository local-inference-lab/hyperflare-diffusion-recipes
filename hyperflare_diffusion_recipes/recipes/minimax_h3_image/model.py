# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Vanilla Diffusers ENCODE, DENOISE, and DECODE modules for MiniMax-H3-Image.

Each stage wraps upstream `transformers` and `diffusers>=0.43.0` models without
custom FlashInfer kernels while remaining static-shape and CUDA-graph-safe:

- `MiniMaxH3ImageTextEncoder` (`ENCODE`): truncates `Qwen3VLForConditionalGeneration`
  to the first 50 text decoder layers pre-final-norm, omitting layers 50..63,
  `lm_head`, `language_model.norm`, and the vision tower for text-to-image.
- `MiniMaxH3ImageDenoiser` (`DENOISE`): wraps `MiniMaxH3ImageTransformer2DModel`
  with stacked FP32 PDD output heads indexed by device `step_index`, fixed 6-step
  `MiniMaxH3Scheduler` sigmas, and an in-graph FP32 data-ward Euler update.
- `MiniMaxH3ImageDecoder` (`DECODE`): wraps `AutoencoderKLMiniMaxH3Image`'s
  decoder path with `latents_mean`/`latents_std` denormalization and ImageNet
  RGB truncation to contiguous `uint8[H, W, 3]` (or `uint8[B, H, W, 3]`) pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import (
    MINIMAX_H3_IMAGE_TAG,
    MINIMAX_H3_TEXT_TAG,
)
from ignition.preparation.rebuild_manifest import declare_module_buffers
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    FixedSigmaSchedule,
    imagenet_rgb_to_uint8_hwc,
    minimax_h3_image_sigmas,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    CANVAS_MULTIPLE,
    TEXT_ENCODER_LAYER,
    VAE_SPATIAL_COMPRESSION,
)


def patchify_minimax_image_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = (1, 2, 2),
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
    patch_size: tuple[int, int, int] = (1, 2, 2),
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


class MiniMaxH3ImageTextEncoder(nn.Module):
    """Text-to-image Qwen3-VL encoder truncated to pre-final-norm layer `output_layer`.

    MiniMax-H3-Image conditions on `Qwen3VLModel(..., output_hidden_states=True).hidden_states[50]`,
    which is the output of decoder layer index 49 before `language_model.norm`.
    Truncating `layers` to `[:output_layer]` and discarding `layers[output_layer:]`,
    `norm`, `lm_head`, and `visual` yields bit-exact conditioning embeddings while
    dropping unused text layers and the vision tower from device memory.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        *,
        output_layer: int = TEXT_ENCODER_LAYER,
    ) -> None:
        super().__init__()
        language_model = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        if language_model is None:
            raise TypeError(
                "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
            )
        num_layers = len(language_model.layers)
        if not 1 <= output_layer < num_layers:
            raise ValueError(
                f"output_layer must satisfy 1 <= output_layer < num_hidden_layers ({num_layers}) "
                f"so the extracted hidden state is pre-final-norm; got {output_layer}"
            )
        self.output_layer = output_layer
        self.hidden_size = int(language_model.config.hidden_size)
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
        """Load `Qwen3VLForConditionalGeneration` and immediately drop unused T2I submodules."""
        from transformers import Qwen3VLForConditionalGeneration

        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot,
            subfolder=subfolder,
            torch_dtype=dtype,
        )
        wrapper = cls(full_model, output_layer=output_layer)
        # Release layers 50..63, final norm, lm_head, and visual tower.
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

        # Text-only Qwen3-VL uses identical sequential positions across the 3 MRoPE axes.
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


class MiniMaxH3ImageDenoiser(nn.Module):
    """Single-step CUDA-graph-safe MiniMax-H3-Image denoiser with stacked PDD heads.

    For a fixed canvas `(width, height)` and fixed padded text length `text_seq_len`,
    precomputes the packed `[text | image]` layout metadata and stacks the 6 FP32
    PDD output heads into contiguous tensors indexed by device `step_index`. Each
    call predicts the step's velocity and applies the FP32 data-ward Euler update
    `x_next = x_t.float() + (sigma - sigma_next) * v.float()`.
    """

    def __init__(
        self,
        transformer: MiniMaxH3ImageTransformer2DModel,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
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
        self.text_seq_len = text_seq_len
        self.patch_size = patch_size
        self.latent_height = self.height // spatial_compression_ratio
        self.latent_width = self.width // spatial_compression_ratio
        self.num_image_tokens = (self.latent_height // patch_size[1]) * (self.latent_width // patch_size[2])
        self.sequence_length = text_seq_len + self.num_image_tokens

        sigmas, timesteps = minimax_h3_image_sigmas(sample_sigmas)
        self.schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

        # Stack the 6 FP32 PDD output heads so device `step_index` selects one head without Python branching.
        pdd_weights = torch.stack([head.weight.detach() for head in transformer.pdd_proj_out], dim=0).contiguous()
        pdd_biases = torch.stack([head.bias.detach() for head in transformer.pdd_proj_out], dim=0).contiguous()
        self.register_buffer("pdd_weights", pdd_weights, persistent=False)
        self.register_buffer("pdd_biases", pdd_biases, persistent=False)

        # Precompute one static T2I packed layout per aspect ratio sharing `num_image_tokens`.
        pos_tables: list[torch.Tensor] = []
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
            pos[:text_seq_len, 0] = torch.arange(text_seq_len, dtype=torch.float32)
            pos[text_seq_len:, 0] = float(text_seq_len)
            pos[text_seq_len:, 1:] = frame_grid.to(torch.float32)
            pos_tables.append(pos)

        text_indices = torch.arange(text_seq_len, dtype=torch.long)
        image_indices = torch.arange(text_seq_len, self.sequence_length, dtype=torch.long)
        token_tags = torch.empty((self.sequence_length,), dtype=torch.long)
        token_tags[text_indices] = MINIMAX_H3_TEXT_TAG
        token_tags[image_indices] = MINIMAX_H3_IMAGE_TAG
        timestep_indices = torch.zeros((self.sequence_length,), dtype=torch.long)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        self.register_buffer("base_position_ids", pos_tables[0], persistent=False)
        self.register_buffer("position_ids_table", torch.stack(pos_tables, dim=0).contiguous(), persistent=False)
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
        """Load `MiniMaxH3ImageTransformer2DModel` from `transformer_diffusers` with FP32 modules intact."""
        transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
            snapshot,
            subfolder=subfolder,
            torch_dtype=dtype,
        )
        wrapper = cls(transformer, width=width, height=height, text_seq_len=text_seq_len)
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def _select_position_ids(
        self,
        batch: int,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        selected = self.base_position_ids.expand(batch, -1, -1)
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return selected
        w = image_width.to(self.resolution_widths).reshape(-1, 1)
        h = image_height.to(self.resolution_heights).reshape(-1, 1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        for idx in range(1, len(self.resolutions)):
            selected = torch.where(matches[:, idx, None, None], self.position_ids_table[idx], selected)
        return selected

    @staticmethod
    def _batched_block(block, hidden, temb, indices, rotary_emb, mask):
        # Diffusers shares one packed layout across the batch. Flatten only for
        # per-token modulation and RoPE; attention must see independent documents.
        batch, length, _ = hidden.shape
        shift, scale, gate, ff_shift, ff_scale, ff_gate = block.adaln_proj(temb)

        def tokens(table):
            return table.index_select(0, indices).view(batch, length, -1)

        x = block.norm1(hidden) * (1.0 + tokens(scale)) + tokens(shift)
        attn = block.attn
        if attn.fused_projections:
            q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(x), attn.to_k(x), attn.to_v(x)

        def rotate(projected, norm):
            heads = norm(projected.view(1, batch * length, -1, attn.head_dim))
            rotated = _apply_rotary_emb(heads, *rotary_emb)
            return rotated.view(batch, length, -1, attn.head_dim).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            rotate(q, attn.norm_q), rotate(k, attn.norm_k),
            v.unflatten(-1, (-1, attn.head_dim)).transpose(1, 2), attn_mask=mask,
        )
        output = attn.to_out[1](attn.to_out[0](output.transpose(1, 2).flatten(2)))
        hidden = hidden + tokens(gate) * output
        x = block.norm2(hidden) * (1.0 + tokens(ff_scale)) + tokens(ff_shift)
        return hidden + tokens(ff_gate) * block.ff(x)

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
        """Run one MiniMax-H3-Image transformer forward pass for `step_index`."""
        if latents.ndim != 3 or latents.shape[1] != self.num_image_tokens:
            raise ValueError(
                f"expected packed latents of shape (B, {self.num_image_tokens}, patch_dim), got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.text_seq_len:
            raise ValueError(
                f"expected prompt_embeds of shape (B, {self.text_seq_len}, text_dim), got {tuple(prompt_embeds.shape)}"
            )

        batch = latents.shape[0]
        idx = (
            torch.full((batch,), step_index, dtype=torch.long, device=self.pdd_weights.device)
            if isinstance(step_index, int)
            else step_index.to(device=self.pdd_weights.device, dtype=torch.long).reshape(-1).expand(batch)
        )
        timestep = self.schedule.timestep_at(idx)

        position_ids = self._select_position_ids(batch, image_width, image_height)
        attention_mask = None
        if text_length is not None:
            # Place image rotary time at the live prompt length and mask right-padded text positions.
            live_len = text_length.to(self.text_indices).reshape(-1, 1).expand(batch, 1)
            img_time = live_len.float().expand(batch, self.num_image_tokens)
            pos_t = torch.cat((position_ids[:, : self.text_seq_len, 0], img_time), dim=1)
            position_ids = torch.stack((pos_t, position_ids[:, :, 1], position_ids[:, :, 2]), dim=-1)
            valid_keys = F.pad(self.text_indices < live_len, (0, self.num_image_tokens), value=True)
            attention_mask = valid_keys.view(batch, 1, 1, self.sequence_length)

        rotary_emb = self.transformer.rope(position_ids.flatten(0, 1))

        proj_in_dtype = self.transformer.proj_in.weight.dtype
        context_dtype = self.transformer.context_embedder.weight.dtype
        image_embeds = self.transformer.proj_in(latents.to(proj_in_dtype))
        text_embeds = self.transformer.context_embedder(prompt_embeds.to(context_dtype))
        text_embeds = self.transformer.token_refiner(text_embeds)

        hidden_states = torch.cat((text_embeds, image_embeds.to(text_embeds.dtype)), dim=1)

        time_dtype = self.transformer.time_embedder.linear_1.weight.dtype
        temb = self.transformer.time_proj(timestep)
        temb = self.transformer.time_embedder(temb.to(time_dtype))

        if batch > 1:
            rows = torch.arange(batch, device=idx.device)
            indices = (rows[:, None] * MINIMAX_H3_MODALITY_NUM + self.adaln_indices).flatten()
            for block in self.transformer.transformer_blocks:
                hidden_states = self._batched_block(block, hidden_states, temb, indices, rotary_emb, attention_mask)

            images = hidden_states[:, self.text_seq_len:]
            # norm_out broadcasts its indexed modulation along the leading axis.
            normed = self.transformer.norm_out(images.transpose(0, 1), temb, rows).transpose(0, 1)
            weights = self.pdd_weights.index_select(0, idx)
            biases = self.pdd_biases.index_select(0, idx)
            return torch.baddbmm(
                biases.unsqueeze(1), normed.to(weights.dtype),
                weights.transpose(1, 2),
            )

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
        """Predict velocity for `step_index` and return FP32 Euler-updated packed latents."""
        velocity = self.predict_velocity(
            latents,
            prompt_embeds,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        return self.schedule.step(latents, velocity, step_index, out_dtype=torch.float32)


declare_module_buffers(
    f"{MiniMaxH3ImageDenoiser.__module__}.{MiniMaxH3ImageDenoiser.__qualname__}",
    ("pdd_weights", "pdd_biases"),
)


class MiniMaxH3ImageDecoder(nn.Module):
    """MiniMax-H3-Image VAE decoder converting packed or 4-D latents to contiguous `uint8` RGB.

    Drops the 3-D encoder and `quant_conv` weights that are unused during
    text-to-image serving, applies per-channel `latents_mean`/`latents_std`
    denormalization, decodes ImageNet-normalized RGB, and truncates to
    contiguous `uint8[H, W, 3]` (for batch 1 when `squeeze_batch=True`) or
    `uint8[B, H, W, 3]`.
    """

    def __init__(
        self,
        vae: AutoencoderKLMiniMaxH3Image,
        *,
        width: int,
        height: int,
        pixel_mean: tuple[float, float, float] = IMAGENET_PIXEL_MEAN,
        pixel_std: tuple[float, float, float] = IMAGENET_PIXEL_STD,
        squeeze_batch: bool = True,
    ) -> None:
        super().__init__()
        if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
            raise ValueError(f"canvas {width}x{height} must be divisible by {CANVAS_MULTIPLE}")
        self.spatial_compression_ratio = int(vae.spatial_compression_ratio)
        self.latent_channels = int(vae.config.latent_channels)
        self.latent_height = height // self.spatial_compression_ratio
        self.latent_width = width // self.spatial_compression_ratio
        self.pixel_mean = pixel_mean
        self.pixel_std = pixel_std
        self.squeeze_batch = squeeze_batch

        # Keep only the decoder path; discard encoder and quant_conv.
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
    ) -> MiniMaxH3ImageDecoder:
        """Load `AutoencoderKLMiniMaxH3Image` from `vae_diffusers` and drop encoder weights."""
        vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
            snapshot,
            subfolder=subfolder,
            torch_dtype=dtype,
        )
        wrapper = cls(vae, width=width, height=height, squeeze_batch=squeeze_batch)
        del vae
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed `(B, N, 96)` or `(B, 24, H_lat, W_lat)` latents into `uint8` HWC RGB."""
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
        rgb = self.decoder(self.post_quant_conv(denorm.to(decode_dtype)))
        hwc = imagenet_rgb_to_uint8_hwc(rgb, mean=self.pixel_mean, std=self.pixel_std, truncate=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class MiniMaxH3ImageStages:
    """Loaded vanilla Diffusers ENCODE, DENOISE, and DECODE modules for one resolution."""

    encode: MiniMaxH3ImageTextEncoder
    denoise: MiniMaxH3ImageDenoiser
    decode: MiniMaxH3ImageDecoder


def load_minimax_h3_image_stages(
    snapshot: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    text_seq_len: int = 512,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> MiniMaxH3ImageStages:
    """Load all three MiniMax-H3-Image stages from a diffusers-formatted checkpoint snapshot."""
    return MiniMaxH3ImageStages(
        encode=MiniMaxH3ImageTextEncoder.from_pretrained(snapshot, dtype=dtype, device=device),
        denoise=MiniMaxH3ImageDenoiser.from_pretrained(
            snapshot, width=width, height=height, text_seq_len=text_seq_len, dtype=dtype, device=device
        ),
        decode=MiniMaxH3ImageDecoder.from_pretrained(
            snapshot, width=width, height=height, dtype=dtype, device=device
        ),
    )
