# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and DECODE modules for Qwen-Image-2.1.

Each stage wraps upstream `transformers` (`Qwen3VLForConditionalGeneration`)
and `diffusers` (`QwenImage21Transformer2DModel`, `AutoencoderKLQwenImage21`,
`FlowMatchEulerDiscreteScheduler`) with static shapes, zero host
synchronization, and cross-step transformer prefix KV caching:

- `QwenImage21PrefixEncoder` (`ENCODE`): executes the Qwen3-VL text backbone
  without the vision tower, `lm_head`, or final `language_model.norm` to yield
  pre-norm `hidden_states[-1]`, drops the `drop_idx` leading system tokens, and
  runs `transformer.txt_in` plus all `num_layers` transformer blocks at `t = 0`
  under strictly causal self-attention to produce stacked post-RoPE prefix
  `(K, V)` tensors of shape `(B, T, num_layers, 2, num_heads, head_dim)`.
- `QwenImage21Denoiser` (`DENOISE`): computes 3-axis target-image complex RoPE
  on device with `frame_index = effective_text_len`, runs target image tokens
  through `transformer.img_in`, all `num_layers` blocks attending over
  `[prefix_k, target_k]` and `[prefix_v, target_v]` with a device key-validity
  mask, `norm_out`, `proj_out`, and an FP32 FlowMatch Euler step.
- `QwenImage21Decoder` (`DECODE`): unpacks `(B, H_lat * W_lat, C)` latents to
  `(B, C, 1, H_lat, W_lat)`, applies `latents_std`/`latents_mean`
  denormalization, runs the stateless single-frame `AutoencoderKLQwenImage21`
  decoder path, slices RGB channels from the decoded frame, and converts
  `[-1, 1]` pixels to contiguous `uint8` HWC RGB.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import (
    AutoencoderKLQwenImage21,
    _unpatchify,
)
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    DEFAULT_DROP_IDX,
    DEFAULT_STEPS,
    MAX_TEXT_TOKENS,
    QWEN_IMAGE_21_SYSTEM_PROMPT,
    VAE_SPATIAL_COMPRESSION,
)


def compute_drop_idx(
    tokenizer_dir: str | Path,
    *,
    system_prompt: str = QWEN_IMAGE_21_SYSTEM_PROMPT,
) -> int:
    """Compute the number of leading system-message tokens dropped before transformer input.

    Tokenizes the exact `<|im_start|>system\\n{system_prompt}<|im_end|>\\n`
    prefix with `tokenizer.json` (`add_special_tokens=False`), matching
    `QwenImage21Pipeline._drop_idx`.
    """
    tok_path = Path(tokenizer_dir) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    prefix_text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    return len(tokenizer.encode(prefix_text, add_special_tokens=False).ids)


def unconditional_prompt_ids(tokenizer_dir: str | Path, *, drop_idx: int, max_tokens: int) -> list[int]:
    """Match QwenImage21Pipeline's single-space substitution for an empty T2I prompt."""
    tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
    prompt = (
        f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n"
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not drop_idx < len(ids) <= max_tokens:
        raise ValueError("unconditional prompt must leave a nonempty prefix within the text capacity")
    return ids


def build_qwen_image_21_schedule(
    *,
    image_seq_len: int,
    num_steps: int = DEFAULT_STEPS,
    sample_sigmas: Sequence[float] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
) -> FixedSigmaSchedule:
    """Build a device-resident `FixedSigmaSchedule` matching `QwenImage21Pipeline`.

    Supports both fixed checkpoint `sample_sigmas` (such as Turbo's 8-step
    grid) and dynamic-shift `FlowMatchEulerDiscreteScheduler` schedules (such
    as base Qwen-Image-2.1 with `use_dynamic_shifting=True` and
    `shift_terminal=0.02`).
    """
    if type(image_seq_len) is not int or image_seq_len <= 0:
        raise ValueError(f"image_seq_len must be a positive integer, got {image_seq_len}")
    if type(num_steps) is not int or num_steps <= 0:
        raise ValueError(f"num_steps must be a positive integer, got {num_steps}")

    if scheduler_config is not None:
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(scheduler_config))
    elif sample_sigmas is not None:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=False,
            shift_terminal=None,
            base_image_seq_len=256,
            max_image_seq_len=8192,
            base_shift=0.5,
            max_shift=0.9,
            time_shift_type="exponential",
        )
    else:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=True,
            shift_terminal=0.02,
            base_image_seq_len=256,
            max_image_seq_len=8192,
            base_shift=0.5,
            max_shift=0.9,
            time_shift_type="exponential",
        )

    if sample_sigmas is not None:
        raw_sigmas = [float(s) for s in sample_sigmas]
        if len(raw_sigmas) != num_steps:
            raise ValueError(
                f"sample_sigmas length {len(raw_sigmas)} does not match num_steps {num_steps}"
            )
    else:
        raw_sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps).tolist()

    mu = calculate_shift(
        image_seq_len,
        base_seq_len=scheduler.config.get("base_image_seq_len", 256),
        max_seq_len=scheduler.config.get("max_image_seq_len", 4096),
        base_shift=scheduler.config.get("base_shift", 0.5),
        max_shift=scheduler.config.get("max_shift", 1.15),
    )
    scheduler.set_timesteps(sigmas=raw_sigmas, mu=mu)
    return FixedSigmaSchedule(
        scheduler.sigmas.clone(),
        scheduler.timesteps.clone(),
        data_ward=False,
    )


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex rotary embeddings to `(B, S, H, D)` query or key tensors."""
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_view = freqs_cis.unsqueeze(1) if freqs_cis.ndim == 2 else freqs_cis.unsqueeze(2)
    return torch.view_as_real(x_complex * freqs_view).flatten(3).type_as(x)


class QwenImage21PrefixEncoder(nn.Module):
    """Combined Qwen3-VL text encoder and causal transformer prefix KV extractor.

    Discards Qwen3-VL's vision tower, `lm_head`, and `language_model.norm` so
    the text backbone produces pre-final-norm `hidden_states[-1]`. Drops the
    `drop_idx` leading system tokens and runs the remaining prefix through
    `transformer.txt_in` and all `num_layers` transformer blocks at `t = 0`
    under strictly causal self-attention. Returns post-RoPE prefix `(K, V)`
    tensors of shape `(B, T, num_layers, 2, num_heads, head_dim)` with
    positions `>= T - drop_idx` zero-padded.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        transformer: QwenImage21Transformer2DModel,
        *,
        drop_idx: int = DEFAULT_DROP_IDX,
        max_prefix_tokens: int = MAX_TEXT_TOKENS,
    ) -> None:
        super().__init__()
        if not transformer.config.causal_condition:
            raise ValueError(
                "QwenImage21PrefixEncoder requires transformer.config.causal_condition=True"
            )
        if type(drop_idx) is not int or drop_idx < 0:
            raise ValueError(f"drop_idx must be a non-negative integer, got {drop_idx}")
        if type(max_prefix_tokens) is not int or max_prefix_tokens <= 0:
            raise ValueError(f"max_prefix_tokens must be a positive integer, got {max_prefix_tokens}")

        language_model = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
        if language_model is None or not hasattr(language_model, "layers"):
            raise TypeError(
                "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
            )

        self.drop_idx = drop_idx
        self.max_prefix_tokens = max_prefix_tokens
        self.hidden_size = int(language_model.config.hidden_size)
        self.embed_tokens = language_model.embed_tokens
        self.rotary_emb = language_model.rotary_emb
        self.layers = nn.ModuleList(list(language_model.layers))

        # Share transformer parameters directly with QwenImage21Denoiser without weight duplication.
        self.transformer = transformer
        self.num_layers = len(transformer.transformer_blocks)
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)

        pos = torch.arange(max_prefix_tokens, dtype=torch.long)
        prefix_freqs = torch.cat(
            [transformer.pos_embed.freqs[axis][pos] for axis in range(3)], dim=-1
        ).clone().contiguous()
        self.register_buffer("prefix_freqs", prefix_freqs, persistent=False)
        self.register_buffer("zero_timestep", torch.zeros((1,), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "position_arange",
            torch.arange(max_prefix_tokens + drop_idx, dtype=torch.long),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        transformer: QwenImage21Transformer2DModel,
        *,
        subfolder: str = "text_encoder",
        drop_idx: int | None = None,
        max_prefix_tokens: int = MAX_TEXT_TOKENS,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> QwenImage21PrefixEncoder:
        """Load `Qwen3VLForConditionalGeneration` and discard unused vision, head, and norm modules."""
        from transformers import Qwen3VLForConditionalGeneration

        snapshot_path = Path(snapshot)
        resolved_drop = drop_idx
        if resolved_drop is None:
            tok_dir = snapshot_path / "processor"
            if not tok_dir.is_dir():
                tok_dir = snapshot_path / "tokenizer"
            resolved_drop = compute_drop_idx(tok_dir if tok_dir.is_dir() else snapshot_path)

        full_model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot_path, subfolder=subfolder, dtype=dtype
        )
        wrapper = cls(
            full_model,
            transformer,
            drop_idx=resolved_drop,
            max_prefix_tokens=max_prefix_tokens,
        )
        del full_model
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def encode_text_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, T)` token IDs into pre-final-norm Qwen3-VL `(B, T, hidden_size)` states."""
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        if seq_len <= self.position_arange.shape[0]:
            base_pos = self.position_arange[:seq_len]
        else:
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        text_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, T)` token IDs into stacked post-RoPE prefix KV states.

        Returns a contiguous tensor of shape
        `(B, T, num_layers, 2, num_heads, head_dim)` where valid causal prefix
        entries occupy `[:, :T - drop_idx]` and trailing positions are zero.
        """
        del text_length
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        prefix_len = seq_len - self.drop_idx
        if prefix_len <= 0:
            raise ValueError(
                f"input sequence length {seq_len} must exceed drop_idx {self.drop_idx}"
            )
        if prefix_len > self.prefix_freqs.shape[0]:
            raise ValueError(
                f"prefix length {prefix_len} exceeds precomputed prefix_freqs capacity {self.prefix_freqs.shape[0]}"
            )

        text_hidden = self.encode_text_hidden_states(input_ids, attention_mask=attention_mask)
        trimmed = text_hidden[:, self.drop_idx :, :]

        model_dtype = self.transformer.txt_in.in_layer.weight.dtype
        hidden_states = self.transformer.txt_in(trimmed.to(model_dtype))

        t_zero = self.zero_timestep.to(dtype=hidden_states.dtype).expand(batch_size)
        temb_zero = self.transformer.time_text_embed(t_zero, hidden_states)
        mod_zero = self.transformer.modulation(temb_zero)
        mod1, mod2 = mod_zero.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate1_tanh = gate1.unsqueeze(1).tanh()
        gate2_tanh = gate2.unsqueeze(1).tanh()

        prefix_rotary = self.prefix_freqs[:prefix_len]
        kv_layers: list[torch.Tensor] = []

        for layer_idx, block in enumerate(self.transformer.transformer_blocks):
            img_modulated = block.img_norm1(hidden_states) * (1 + scale1)
            attn = block.attn
            head_dim = attn.inner_dim // attn.heads
            key = attn.to_k(img_modulated).unflatten(-1, (-1, head_dim))
            value = attn.to_v(img_modulated).unflatten(-1, (-1, head_dim))
            key = attn.norm_k(key).to(value.dtype)
            key = _apply_rotary_emb(key, prefix_rotary)
            kv_layers.append(torch.stack((key, value), dim=2))

            # Prefix hidden states after the final block are discarded by target-only decoding.
            if layer_idx + 1 < self.num_layers:
                query = attn.to_q(img_modulated).unflatten(-1, (-1, head_dim))
                query = attn.norm_q(query).to(value.dtype)
                query = _apply_rotary_emb(query, prefix_rotary)

                attn_out = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                ).transpose(1, 2)
                attn_out = attn_out.flatten(2, 3).type_as(query)
                attn_out = attn.to_out[1](attn.to_out[0](attn_out))
                hidden_states = hidden_states + gate1_tanh * attn_out

                img_modulated2 = block.img_norm2(hidden_states) * (1 + scale2)
                hidden_states = hidden_states + gate2_tanh * block.img_mlp(img_modulated2)
                if hidden_states.dtype == torch.float16:
                    hidden_states = hidden_states.clip(-65504, 65504)

        prefix_kv = torch.stack(kv_layers, dim=2)
        if self.drop_idx > 0:
            pad = torch.zeros(
                (batch_size, self.drop_idx, self.num_layers, 2, self.num_heads, self.head_dim),
                dtype=prefix_kv.dtype,
                device=prefix_kv.device,
            )
            prefix_kv = torch.cat((prefix_kv, pad), dim=1)
        return prefix_kv.contiguous()


class QwenImage21Denoiser(nn.Module):
    """Single-step CUDA-graph-safe Qwen-Image-2.1 denoiser over cached prefix KV states.

    Recomputes only target-image tokens at each denoising step, indexing device
    3-axis RoPE tables by `effective_text_len = (text_length - drop_idx).clamp(min=1)`
    and resolution `(image_width, image_height)`. Attends target queries over
    `[prefix_k, target_k]` and `[prefix_v, target_v]` with a device boolean key
    mask excluding right-padded prefix entries, then applies the FP32
    noise-ward FlowMatch Euler update:
        `x_next = x_t.float() + (sigma_next - sigma) * noise_pred.float()`.
    """

    def __init__(
        self,
        transformer: QwenImage21Transformer2DModel,
        *,
        width: int,
        height: int,
        max_text_tokens: int,
        drop_idx: int = DEFAULT_DROP_IDX,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        num_steps: int = DEFAULT_STEPS,
        sample_sigmas: Sequence[float] | None = None,
        scheduler_config: Mapping[str, Any] | None = None,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
        gather_predictions: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.gather_predictions = gather_predictions
        if not transformer.config.causal_condition:
            raise ValueError(
                "QwenImage21Denoiser requires transformer.config.causal_condition=True"
            )
        if type(drop_idx) is not int or drop_idx < 0:
            raise ValueError(f"drop_idx must be a non-negative integer, got {drop_idx}")
        if type(max_text_tokens) is not int or max_text_tokens <= drop_idx:
            raise ValueError(
                f"max_text_tokens ({max_text_tokens}) must exceed drop_idx ({drop_idx})"
            )

        patch_size = int(transformer.config.patch_size)
        if patch_size != 1:
            raise ValueError(f"QwenImage21Denoiser requires patch_size=1, got {patch_size}")
        multiple = vae_spatial_compression * 2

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
        self.max_text_tokens = max_text_tokens
        self.drop_idx = drop_idx
        self.max_effective_prefix_tokens = max_text_tokens - drop_idx
        self.vae_spatial_compression = vae_spatial_compression
        self.latent_channels = int(transformer.config.in_channels)
        self.num_layers = len(transformer.transformer_blocks)
        self.num_heads = int(transformer.config.num_attention_heads)
        self.head_dim = int(transformer.config.attention_head_dim)
        self.latent_height = self.height // vae_spatial_compression
        self.latent_width = self.width // vae_spatial_compression
        self.num_image_tokens = self.latent_height * self.latent_width

        self.schedule = build_qwen_image_21_schedule(
            image_seq_len=self.num_image_tokens,
            num_steps=num_steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
        )

        # Precompute device frame and centered spatial complex RoPE tables matching QwenImage21Rope.
        max_frame_pos = min(len(transformer.pos_embed.freqs[0]), max(max_text_tokens + 1, 1024))
        frame_freqs = transformer.pos_embed.freqs[0][:max_frame_pos].clone().contiguous()

        spatial_freqs_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = res_h // vae_spatial_compression
            grid_w = res_w // vae_spatial_compression
            if grid_h * grid_w != self.num_image_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} tokens, expected {self.num_image_tokens}"
                )
            h_idx = torch.tensor(
                [h for h in range(-(grid_h - grid_h // 2), grid_h // 2) for _ in range(grid_w)],
                dtype=torch.long,
            )
            w_idx = torch.tensor(
                [w for _ in range(grid_h) for w in range(-(grid_w - grid_w // 2), grid_w // 2)],
                dtype=torch.long,
            )
            spatial = torch.cat(
                (transformer.pos_embed.freqs[1][h_idx], transformer.pos_embed.freqs[2][w_idx]),
                dim=-1,
            ).clone().contiguous()
            spatial_freqs_list.append(spatial)

        self.register_buffer("frame_freqs", frame_freqs, persistent=False)
        self.register_buffer("spatial_freqs", spatial_freqs_list[0], persistent=False)
        self.register_buffer(
            "spatial_freqs_table",
            torch.stack(spatial_freqs_list, dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "resolution_widths",
            torch.tensor([w for w, _ in canvas_list], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "resolution_heights",
            torch.tensor([h for _, h in canvas_list], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer("prefix_indices", torch.arange(max_text_tokens, dtype=torch.long), persistent=False)
        self.register_buffer(
            "target_valid", torch.ones((1, self.num_image_tokens), dtype=torch.bool), persistent=False
        )
        self.register_buffer(
            "full_prefix_len",
            torch.tensor([self.max_effective_prefix_tokens], dtype=torch.long),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        max_text_tokens: int,
        drop_idx: int | None = None,
        num_steps: int | None = None,
        subfolder: str = "transformer",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> QwenImage21Denoiser:
        """Load `QwenImage21Transformer2DModel` and checkpoint schedule metadata."""
        snapshot_path = Path(snapshot)
        sample_sigmas = None
        model_index_path = snapshot_path / "model_index.json"
        if model_index_path.is_file():
            model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
            if model_index.get("sample_sigmas") is not None:
                sample_sigmas = tuple(float(s) for s in model_index["sample_sigmas"])

        scheduler_config = None
        sched_path = snapshot_path / "scheduler" / "scheduler_config.json"
        if sched_path.is_file():
            scheduler_config = json.loads(sched_path.read_text(encoding="utf-8"))

        resolved_steps = num_steps
        if resolved_steps is None:
            resolved_steps = len(sample_sigmas) if sample_sigmas is not None else DEFAULT_STEPS

        resolved_drop = drop_idx
        if resolved_drop is None:
            tok_dir = snapshot_path / "processor"
            if not tok_dir.is_dir():
                tok_dir = snapshot_path / "tokenizer"
            resolved_drop = compute_drop_idx(tok_dir if tok_dir.is_dir() else snapshot_path)

        transformer = QwenImage21Transformer2DModel.from_pretrained(
            snapshot_path, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(
            transformer,
            width=width,
            height=height,
            max_text_tokens=max_text_tokens,
            drop_idx=resolved_drop,
            num_steps=resolved_steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
        )
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def _select_spatial_freqs(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> torch.Tensor:
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return self.spatial_freqs
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        selected = self.spatial_freqs
        for idx in range(1, len(self.resolutions)):
            selected = torch.where(matches[idx], self.spatial_freqs_table[idx], selected)
        return selected

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise-ward velocity for target-image latents using cached prefix KV."""
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (
            self.num_image_tokens,
            self.latent_channels,
        ):
            raise ValueError(
                f"expected packed latents (B, {self.num_image_tokens}, {self.latent_channels}), "
                f"got {tuple(latents.shape)}"
            )
        expected_kv_tail = (
            self.max_text_tokens,
            self.num_layers,
            2,
            self.num_heads,
            self.head_dim,
        )
        if prefix_kv.ndim != 6 or tuple(prefix_kv.shape[1:]) != expected_kv_tail:
            raise ValueError(
                f"expected prefix_kv (B, {', '.join(map(str, expected_kv_tail))}), "
                f"got {tuple(prefix_kv.shape)}"
            )

        batch_size = latents.shape[0]
        model_dtype = self.transformer.img_in.weight.dtype
        hidden_states = self.transformer.img_in(latents.to(model_dtype))

        # Match QwenImage21Pipeline's timestep scaling (`t.to(dtype) / 1000`).
        t_sched = self.schedule.timestep_at(step_index)
        if t_sched.numel() == 1:
            t_sched = t_sched.expand(batch_size)
        timestep = t_sched.to(model_dtype) / 1000

        temb = self.transformer.time_text_embed(timestep, hidden_states)
        modulation = self.transformer.modulation(temb)
        mod1, mod2 = modulation.chunk(2, dim=-1)
        scale1, gate1 = mod1.chunk(2, dim=-1)
        scale2, gate2 = mod2.chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate1_tanh = gate1.unsqueeze(1).tanh()
        gate2_tanh = gate2.unsqueeze(1).tanh()

        spatial_freq = self._select_spatial_freqs(image_width, image_height)
        if text_length is not None:
            raw_len = text_length.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
            if raw_len.numel() == 1:
                raw_len = raw_len.expand(batch_size)
            effective_len = (raw_len - self.drop_idx).clamp(
                min=1, max=self.max_effective_prefix_tokens
            )
            if batch_size == 1:
                frame_freq = self.frame_freqs.index_select(0, effective_len).expand(
                    self.num_image_tokens, -1
                )
                target_rotary = torch.cat((frame_freq, spatial_freq), dim=-1)
            else:
                frame_freq = (
                    self.frame_freqs.index_select(0, effective_len)
                    .unsqueeze(1)
                    .expand(batch_size, self.num_image_tokens, -1)
                )
                target_rotary = torch.cat(
                    (frame_freq, spatial_freq.unsqueeze(0).expand(batch_size, -1, -1)),
                    dim=-1,
                )
            prefix_valid = self.prefix_indices.unsqueeze(0) < effective_len.unsqueeze(1)
            key_valid = torch.cat((prefix_valid, self.target_valid.expand(batch_size, -1)), dim=1)
            attn_mask: torch.Tensor | None = key_valid[:, None, None, :]
        else:
            frame_freq = self.frame_freqs.index_select(0, self.full_prefix_len).expand(
                self.num_image_tokens, -1
            )
            target_rotary = torch.cat((frame_freq, spatial_freq), dim=-1)
            if self.drop_idx > 0:
                prefix_valid = (
                    (self.prefix_indices < self.max_effective_prefix_tokens)
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )
                key_valid = torch.cat(
                    (prefix_valid, self.target_valid.expand(batch_size, -1)), dim=1
                )
                attn_mask = key_valid[:, None, None, :]
            else:
                attn_mask = None

        for layer_idx, block in enumerate(self.transformer.transformer_blocks):
            img_modulated = block.img_norm1(hidden_states) * (1 + scale1)
            attn = block.attn
            head_dim = attn.inner_dim // attn.heads
            query = attn.to_q(img_modulated).unflatten(-1, (-1, head_dim))
            key = attn.to_k(img_modulated).unflatten(-1, (-1, head_dim))
            value = attn.to_v(img_modulated).unflatten(-1, (-1, head_dim))

            query = attn.norm_q(query).to(value.dtype)
            key = attn.norm_k(key).to(value.dtype)
            query = _apply_rotary_emb(query, target_rotary)
            key = _apply_rotary_emb(key, target_rotary)

            cached_k = prefix_kv[:, :, layer_idx, 0].to(value.dtype)
            cached_v = prefix_kv[:, :, layer_idx, 1].to(value.dtype)
            full_k = torch.cat((cached_k, key), dim=1)
            full_v = torch.cat((cached_v, value), dim=1)

            attn_out = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                full_k.transpose(1, 2),
                full_v.transpose(1, 2),
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
            ).transpose(1, 2)
            attn_out = attn_out.flatten(2, 3).type_as(query)
            attn_out = attn.to_out[1](attn.to_out[0](attn_out))
            hidden_states = hidden_states + gate1_tanh * attn_out

            img_modulated2 = block.img_norm2(hidden_states) * (1 + scale2)
            hidden_states = hidden_states + gate2_tanh * block.img_mlp(img_modulated2)
            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)

        hidden_states = self.transformer.norm_out(hidden_states, temb, target_token_mask=None)
        return self.transformer.proj_out(hidden_states)

    def forward(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        true_cfg_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise-ward velocity for `step_index` and return FP32 Euler-updated latents."""
        if (self.gather_predictions is None) != (true_cfg_scale is None):
            raise ValueError("CFG requires both a prediction gather and true_cfg_scale")
        noise_pred = self.predict_velocity(
            latents,
            prefix_kv,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        if self.gather_predictions is not None:
            cond, uncond = self.gather_predictions(noise_pred).chunk(2, dim=0)
            # Match Diffusers' scalar multiplication and BF16 rounding before the FP32 Euler step.
            scale = true_cfg_scale.reshape(1, 1, 1)
            guided = uncond + ((cond - uncond) * scale).to(cond.dtype)
            noise_pred = torch.where(scale > 1, guided, cond)
        return self.schedule.step(latents, noise_pred, step_index, out_dtype=torch.float32)


class QwenImage21Decoder(nn.Module):
    """Stateless single-frame `AutoencoderKLQwenImage21` decoder outputting `uint8` HWC RGB.

    Drops the VAE encoder and `quant_conv` weights unused in text-to-image
    serving, unpacks `(B, H_lat * W_lat, C)` latents to `(B, C, 1, H_lat, W_lat)`,
    applies `latents * latents_std + latents_mean` denormalization, executes
    `decoder(..., feat_cache=None, first_chunk=True)` without mutable cache
    state, slices the three RGB channels from the 4-channel RGBA (or 3-channel)
    decoded frame, and rounds `[-1, 1]` pixels to contiguous `uint8` HWC.
    """

    def __init__(
        self,
        vae: AutoencoderKLQwenImage21,
        *,
        width: int,
        height: int,
        squeeze_batch: bool = True,
    ) -> None:
        super().__init__()
        self.spatial_compression_ratio = int(vae.spatial_compression_ratio)
        multiple = self.spatial_compression_ratio * 2
        if width % multiple or height % multiple:
            raise ValueError(f"canvas {width}x{height} must be divisible by {multiple}")
        if int(vae.config.out_channels) < 3:
            raise ValueError(
                f"QwenImage21Decoder requires at least 3 VAE output channels, got {vae.config.out_channels}"
            )
        self.width = width
        self.height = height
        self.latent_channels = int(vae.config.z_dim)
        self.latent_height = height // self.spatial_compression_ratio
        self.latent_width = width // self.spatial_compression_ratio
        self.patch_size = vae.config.patch_size
        self.squeeze_batch = squeeze_batch

        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder
        self.register_buffer(
            "latents_mean",
            torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, self.latent_channels, 1, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        snapshot: str | Path,
        *,
        width: int,
        height: int,
        subfolder: str = "vae",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        squeeze_batch: bool = True,
    ) -> QwenImage21Decoder:
        """Load `AutoencoderKLQwenImage21` from `vae` and discard encoder submodules."""
        vae = AutoencoderKLQwenImage21.from_pretrained(
            snapshot, subfolder=subfolder, torch_dtype=dtype
        )
        wrapper = cls(vae, width=width, height=height, squeeze_batch=squeeze_batch)
        del vae
        wrapper.eval()
        if device is not None:
            wrapper.to(device)
        return wrapper

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D, 4-D, or 5-D latents into contiguous `uint8` HWC RGB."""
        if latents.ndim == 3:
            expected_tokens = self.latent_height * self.latent_width
            if tuple(latents.shape[1:]) != (expected_tokens, self.latent_channels):
                raise ValueError(
                    f"expected packed latents (B, {expected_tokens}, {self.latent_channels}), "
                    f"got {tuple(latents.shape)}"
                )
            batch_size = latents.shape[0]
            latents = latents.transpose(1, 2).reshape(
                batch_size, self.latent_channels, 1, self.latent_height, self.latent_width
            )
        elif latents.ndim == 4:
            latents = latents.unsqueeze(2)
        elif latents.ndim != 5:
            raise ValueError(f"expected 3-D, 4-D, or 5-D latents, got {tuple(latents.shape)}")

        decode_dtype = self.post_quant_conv.weight.dtype
        z = (
            latents.to(decode_dtype) * self.latents_std.to(decode_dtype)
            + self.latents_mean.to(decode_dtype)
        )
        x = self.post_quant_conv(z)
        decoded = self.decoder(x, feat_cache=None, first_chunk=True)
        if self.patch_size is not None:
            decoded = _unpatchify(decoded, patch_size=self.patch_size)
        decoded = torch.clamp(decoded, min=-1.0, max=1.0)
        rgb = decoded[:, :3, 0]
        hwc = unit_range_rgb_to_uint8_hwc(rgb, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc


@dataclass
class QwenImage21Stages:
    """Loaded Qwen-Image-2.1 ENCODE, DENOISE, and DECODE modules for one resolution."""

    encode: QwenImage21PrefixEncoder
    denoise: QwenImage21Denoiser
    decode: QwenImage21Decoder


def load_qwen_image_21_stages(
    snapshot: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    max_text_tokens: int = 256,
    num_steps: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> QwenImage21Stages:
    """Load all three Qwen-Image-2.1 stages sharing one transformer weight instance."""
    denoise = QwenImage21Denoiser.from_pretrained(
        snapshot,
        width=width,
        height=height,
        max_text_tokens=max_text_tokens,
        num_steps=num_steps,
        dtype=dtype,
        device=device,
    )
    encode = QwenImage21PrefixEncoder.from_pretrained(
        snapshot,
        denoise.transformer,
        drop_idx=denoise.drop_idx,
        max_prefix_tokens=max_text_tokens,
        dtype=dtype,
        device=device,
    )
    decode = QwenImage21Decoder.from_pretrained(
        snapshot,
        width=width,
        height=height,
        dtype=dtype,
        device=device,
    )
    return QwenImage21Stages(encode=encode, denoise=denoise, decode=decode)
