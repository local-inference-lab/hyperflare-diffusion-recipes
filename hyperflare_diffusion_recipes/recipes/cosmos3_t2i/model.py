# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Omni text-generation decoder and split diffusion stages for Cosmos3.

Each stage wraps upstream `diffusers` (`Cosmos3OmniTransformer`, `AutoencoderKLWan`)
with static tensor shapes and zero host-device synchronization for CUDA graph capture
over one shared set of resident weights:

- `Cosmos3TextDecoder` (`PREFILL` / `DECODE`): executes only the causal understanding
  pathway (`embed_tokens`, `rotary_emb`, understanding attention/MLP layers, `norm`,
  `lm_head`) against paged BF16 KV caches via `b12x.attention`.
- `Cosmos3TextPrefixEncoder` (`DIFFUSION_ENCODE`): optionally splices the constant
  Cosmos3 image system prefix and `<|im_end|><|vision_start|>` suffix in-graph on GPU,
  runs only the causal understanding pathway, and packs per-layer `(k_und_for_gen, v_und)`
  KV tensors into `(B, T_out, num_layers, 2, num_kv_heads, head_dim)`.
- `Cosmos3DistilledDenoiser` (`DIFFUSION_DENOISE`): executes only the generation pathway
  with device-side 3D vision mRoPE and masked GQA cross-attention over cached text prefix
  KV, followed by a deterministic 4-step Philox SDE update matching
  `FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)`.
- `Cosmos3WanDecoder` (`DIFFUSION_DECODE`): unpatchifies packed 48-channel latents,
  applies per-channel `latents_mean`/`latents_std` denormalization, runs
  `AutoencoderKLWan`'s single-frame decoder without mutable `feat_cache` state, and
  outputs contiguous `uint8` HWC RGB.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    unpatchify as wan_unpatchify,
)
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from torch import nn

from hyperflare_diffusion_recipes.components.flow_matching import (
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.components.omni_text import (
    OmniTextPool,
    PreparedPagedAttention,
    PreparedPagedKVWriter,
    TextMetadata,
    compute_kv_write_slots_and_seqlens,
)
from hyperflare_diffusion_recipes.components.philox import (
    PhiloxGaussianNoise,
    philox_normal,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import (
    DEFAULT_MAX_TEXT_TOKENS,
    DISTILLED_SIGMAS,
    LATENT_PATCH_SIZE,
    VAE_SPATIAL_COMPRESSION,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the head dimension into the first with negation."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _normalize_step_index(step_index: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    if not isinstance(step_index, torch.Tensor):
        raise TypeError(f"step_index must be int or torch.Tensor, got {type(step_index).__name__}")
    if step_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_index tensor must be int32 or int64, got {step_index.dtype}")
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


def patchify_cosmos3_latents(
    latents: torch.Tensor,
    patch_size: int = LATENT_PATCH_SIZE,
) -> torch.Tensor:
    """Pack 5-D `(B, C, 1, H_lat, W_lat)` latents into `(B, grid_h * grid_w, p * p * C)`.

    Matches `Cosmos3OmniTransformer._patchify_and_pack_latents`'s `cthpwq -> thwpqc`
    permutation for single-frame image latents whose spatial dimensions are divisible
    by `patch_size`.
    """
    if latents.ndim != 5 or latents.shape[2] != 1:
        raise ValueError(f"expected 5-D single-frame latents (B, C, 1, H, W), got {tuple(latents.shape)}")
    batch_size, channels, _, latent_h, latent_w = latents.shape
    if latent_h % patch_size or latent_w % patch_size:
        raise ValueError(
            f"latent spatial dimensions ({latent_h}, {latent_w}) must be divisible by patch_size={patch_size}"
        )
    grid_h = latent_h // patch_size
    grid_w = latent_w // patch_size
    return (
        latents.reshape(batch_size, channels, 1, grid_h, patch_size, grid_w, patch_size)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .reshape(batch_size, grid_h * grid_w, patch_size * patch_size * channels)
        .contiguous()
    )


def unpatchify_cosmos3_latents(
    packed: torch.Tensor,
    *,
    latent_channels: int,
    grid_h: int,
    grid_w: int,
    patch_size: int = LATENT_PATCH_SIZE,
) -> torch.Tensor:
    """Unpack `(B, grid_h * grid_w, p * p * C)` tokens back to `(B, C, 1, H_lat, W_lat)`.

    Matches `Cosmos3OmniTransformer._unpatchify_and_unpack_latents`'s `thwpqc -> cthpwq`
    permutation for single-frame images.
    """
    expected_tokens = grid_h * grid_w
    expected_dim = patch_size * patch_size * latent_channels
    if packed.ndim != 3 or tuple(packed.shape[1:]) != (expected_tokens, expected_dim):
        raise ValueError(
            f"expected packed latents (B, {expected_tokens}, {expected_dim}), got {tuple(packed.shape)}"
        )
    batch_size = packed.shape[0]
    return (
        packed.reshape(batch_size, 1, grid_h, grid_w, patch_size, patch_size, latent_channels)
        .permute(0, 6, 1, 2, 4, 3, 5)
        .reshape(batch_size, latent_channels, 1, grid_h * patch_size, grid_w * patch_size)
        .contiguous()
    )


def cosmos3_distilled_sigmas(
    sample_sigmas: Sequence[float] = DISTILLED_SIGMAS,
    *,
    num_train_timesteps: int = 1000,
    timestep_scale: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build float32 `(sigmas, model_timesteps)` matching distilled Cosmos3 scheduling.

    Reproduces `FlowMatchEulerDiscreteScheduler.set_timesteps(sigmas=sample_sigmas)`
    with `shift=1.0`, appending terminal `0.0`, followed by `Cosmos3OmniTransformer`'s
    `vision_timesteps * timestep_scale`.
    """
    if not sample_sigmas:
        raise ValueError("sample_sigmas must be non-empty")
    sigmas_active = torch.tensor([float(s) for s in sample_sigmas], dtype=torch.float32)
    sigmas = torch.cat((sigmas_active, torch.zeros(1, dtype=torch.float32)))
    scheduler_timesteps = sigmas_active * float(num_train_timesteps)
    model_timesteps = scheduler_timesteps * float(timestep_scale)
    return sigmas, model_timesteps


class Cosmos3TextDecoder(nn.Module):
    """CUDA-graph-safe autoregressive text decoder sharing `Cosmos3OmniTransformer` weights.

    Executes only the causal understanding pathway (`embed_tokens`, 1-D FP32 RoPE from
    `rotary_emb.inv_freq`, each layer's understanding attention and MLP, final `norm`,
    and `lm_head`) over BF16 paged KV caches in `OmniTextPool`.
    """

    def __init__(
        self,
        transformer: Cosmos3OmniTransformer,
        pool: OmniTextPool,
        *,
        tokens: int,
        rows: int,
        blocks: int,
        mode: str,
        session: Any,
        workspace: Any,
        name: str,
        tuning_page_count: int | None = None,
        vision_state: Any = None,
        deepstack_layers: int = 0,
    ) -> None:
        super().__init__()
        if not hasattr(transformer, "norm") or not hasattr(transformer, "lm_head"):
            raise ValueError("Cosmos3TextDecoder requires transformer.norm and transformer.lm_head")
        cfg = transformer.config
        self.pool = pool
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_attention_heads = int(cfg.num_attention_heads)
        self.num_key_value_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.tokens = int(tokens)
        self.rows = int(rows)
        self.blocks = int(blocks)
        self.mode = mode
        self.vision_state = vision_state
        self.deepstack_layers = int(deepstack_layers)
        if self.deepstack_layers < 0 or self.deepstack_layers > self.num_layers:
            raise ValueError(
                f"deepstack_layers ({self.deepstack_layers}) must lie in [0, {self.num_layers}]"
            )
        if self.vision_state is not None and self.mode == "prefill":
            expected_width = (1 + self.deepstack_layers) * self.hidden_size
            actual_width = int(self.vision_state.arena.shape[2])
            if actual_width != expected_width:
                raise ValueError(
                    f"vision arena feature width ({actual_width}) must equal "
                    f"(1 + deepstack_layers) * hidden_size ({expected_width})"
                )

        self.embed_tokens = transformer.embed_tokens
        self.rotary_emb = transformer.rotary_emb
        self.layers = transformer.layers
        self.norm = transformer.norm
        self.lm_head = transformer.lm_head

        device = pool.backing.device
        dtype = self.embed_tokens.weight.dtype
        dummy_q = torch.empty((self.tokens, self.num_attention_heads, self.head_dim), dtype=dtype, device=device)
        dummy_k = torch.empty((self.tokens, self.num_key_value_heads, self.head_dim), dtype=dtype, device=device)
        dummy_v = torch.empty((self.tokens, self.num_key_value_heads, self.head_dim), dtype=dtype, device=device)
        dummy_o = torch.empty((self.tokens, self.num_attention_heads, self.head_dim), dtype=dtype, device=device)
        dummy_slots = torch.full((self.tokens,), -1, dtype=torch.int64, device=device)
        dummy_pages = torch.full((self.rows, self.blocks), -1, dtype=torch.int32, device=device)
        dummy_seqlens = torch.zeros((self.rows,), dtype=torch.int32, device=device)
        dummy_cu = torch.zeros((self.rows + 1,), dtype=torch.int32, device=device)

        backed_pages = int(pool.memory_capacity[1].item()) if tuning_page_count is None else int(tuning_page_count)
        self._kv_writers: list[Any] = []
        self._attns: list[Any] = []
        for layer_idx in range(self.num_layers):
            k_cache, v_cache = pool.attention_caches(layer_idx)
            writer = PreparedPagedKVWriter(
                dummy_k,
                dummy_v,
                k_cache,
                v_cache,
                dummy_slots,
                session=session,
                name=f"{name}.layer{layer_idx}.kv_write",
            ).functional()
            attn = PreparedPagedAttention(
                dummy_q,
                k_cache,
                v_cache,
                dummy_pages,
                dummy_seqlens,
                dummy_cu,
                dummy_o,
                mode=mode,
                session=session,
                workspace=workspace,
                name=f"{name}.layer{layer_idx}.attn",
                tuning_page_count=backed_pages,
            ).functional(
                session=session,
                cache_seqlens=None,
                page_table=None,
                cu_seqlens_q=None,
            )
            self._kv_writers.append(writer)
            self._attns.append(attn)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose integer paged-attention replay metadata for numeric-storage tagging."""
        result: list[torch.Tensor] = []
        for attn in self._attns:
            result.extend(attn.numeric_tensors())
        return tuple(result)

    def forward(self, metadata: TextMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one packed prefill or decode forward and return `(sampled_hidden, logits)`."""
        slots, seqlens = compute_kv_write_slots_and_seqlens(metadata, self.pool.page_tokens)
        hidden = self.embed_tokens(metadata.token_ids)
        target_dtype = hidden.dtype

        visual_mask: torch.Tensor | None = None
        packed_visual: torch.Tensor | None = None
        if self.vision_state is not None and self.mode == "prefill":
            arena = self.vision_state.arena
            index = self.vision_state.prefill.vision_token_indices[: self.tokens]
            fslot = self.vision_state.feature_slot.long().clamp(0, arena.shape[0] - 1)
            safe_idx = index.long().clamp(0, arena.shape[1] - 1)
            visual_mask = (
                (metadata.positions >= 0)
                & (index >= 0)
                & (index < arena.shape[1])
                & (self.vision_state.feature_slot >= 0)
                & (self.vision_state.feature_slot < arena.shape[0])
            )
            packed_visual = arena[fslot, safe_idx].view(
                self.tokens, 1 + self.deepstack_layers, self.hidden_size
            )
            hidden = torch.where(visual_mask[:, None], packed_visual[:, 0, :], hidden)

        if metadata.rope_positions is not None:
            pos_3d = metadata.rope_positions.clamp_min(0).transpose(0, 1).unsqueeze(1).to(torch.float32)
            cos_3d, sin_3d = self.rotary_emb(pos_3d, device=hidden.device, dtype=target_dtype)
            cos = cos_3d.squeeze(0).unsqueeze(1)
            sin = sin_3d.squeeze(0).unsqueeze(1)
        else:
            # For 1-D text positions, all three mRoPE axes carry the same scalar position,
            # so interleaved mRoPE equals standard 1-D RoPE over rotary_emb.inv_freq in FP32.
            safe_pos = metadata.positions.clamp_min(0).to(torch.float32)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                inv_freq = self.rotary_emb.inv_freq.to(device=hidden.device, dtype=torch.float32)
                freqs = safe_pos.unsqueeze(1) * inv_freq.unsqueeze(0)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(dtype=target_dtype).unsqueeze(1)
            sin = emb.sin().to(dtype=target_dtype).unsqueeze(1)

        for layer_idx, layer in enumerate(self.layers):
            normed = layer.input_layernorm(hidden)
            attn = layer.self_attn

            q = attn.to_q(normed).view(self.tokens, self.num_attention_heads, self.head_dim)
            k = attn.to_k(normed).view(self.tokens, self.num_key_value_heads, self.head_dim)
            v = attn.to_v(normed).view(self.tokens, self.num_key_value_heads, self.head_dim)

            q = attn.norm_q(q)
            k = attn.norm_k(k)
            q = (q * cos + _rotate_half(q) * sin).contiguous()
            k = (k * cos + _rotate_half(k) * sin).contiguous()
            v = v.contiguous()

            self._kv_writers[layer_idx](k, v, slots)
            attn_out = self._attns[layer_idx](
                q,
                cache_seqlens=seqlens,
                page_table=metadata.page_table,
                cu_seqlens_q=metadata.query_start_loc,
            )
            attn_out = attn_out.reshape(self.tokens, self.num_attention_heads * self.head_dim)
            hidden = hidden + attn.to_out(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

            if visual_mask is not None and packed_visual is not None and layer_idx < self.deepstack_layers:
                hidden = hidden + torch.where(visual_mask[:, None], packed_visual[:, 1 + layer_idx, :], 0)

        sampled_hidden = self.norm(hidden.index_select(0, metadata.sample_indices)).contiguous()
        logits = self.lm_head(sampled_hidden).contiguous()
        return sampled_hidden, logits


class Cosmos3TextPrefixEncoder(nn.Module):
    """Causal understanding-pathway prefix KV encoder for `Cosmos3OmniTransformer`.

    Runs only the understanding stream (`embed_tokens`, `rotary_emb`, and each layer's
    understanding attention and MLP) over static-shape `(B, T)` prompt token IDs and
    returns `(B, T_out, num_layers, 2, num_kv_heads, head_dim)` holding `(k_und_for_gen, v_und)`.
    When `prefix_ids` and/or `suffix_ids` are supplied, splices `prefix_ids` before
    `input_ids[:, :body_len]` and `suffix_ids` immediately after `input_ids[:, :body_len]`
    entirely on device with zero host sync so diffusion prompts share the unmodified
    Qwen3 chat frontend.
    """

    def __init__(
        self,
        transformer: Cosmos3OmniTransformer,
        *,
        max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
        prefix_ids: Sequence[int] | None = None,
        suffix_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        cfg = transformer.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_attention_heads = int(cfg.num_attention_heads)
        self.num_key_value_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.max_text_tokens = int(max_text_tokens)

        prefix_list = [] if prefix_ids is None else [int(tok) for tok in prefix_ids]
        suffix_list = [] if suffix_ids is None else [int(tok) for tok in suffix_ids]
        if len(prefix_list) + len(suffix_list) >= self.max_text_tokens:
            raise ValueError(
                f"spliced prefix ({len(prefix_list)}) + suffix ({len(suffix_list)}) must leave room inside "
                f"max_text_tokens={self.max_text_tokens}"
            )
        self.prefix_len = len(prefix_list)
        self.suffix_len = len(suffix_list)

        self.embed_tokens = transformer.embed_tokens
        self.rotary_emb = transformer.rotary_emb
        self.layers = transformer.layers
        self.register_buffer(
            "text_pos_base",
            torch.arange(self.max_text_tokens, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "prefix_tokens",
            torch.tensor(prefix_list, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "suffix_tokens",
            torch.tensor(suffix_list, dtype=torch.int64),
            persistent=False,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose integer splice token buffers for numeric-storage tagging."""
        return tuple(buf for buf in (self.prefix_tokens, self.suffix_tokens) if buf.numel() > 0)

    def spliced_length(self, token_capacity: int) -> int:
        """Static output sequence length produced for an input bucket of `token_capacity` tokens."""
        return min(int(token_capacity) + self.prefix_len + self.suffix_len, self.max_text_tokens)

    def effective_text_length(
        self,
        text_length: torch.Tensor,
        *,
        token_capacity: int,
    ) -> torch.Tensor:
        """Compute spliced effective prompt length clamped to `spliced_length(token_capacity)`."""
        out_len = self.spliced_length(token_capacity)
        if self.prefix_len == 0 and self.suffix_len == 0:
            return text_length.to(torch.int32).clamp(1, out_len)
        body_cap = min(int(token_capacity), max(0, out_len - self.prefix_len - self.suffix_len))
        body_len = text_length.to(torch.int32).clamp(0, body_cap)
        return (body_len + (self.prefix_len + self.suffix_len)).clamp(max=out_len).to(torch.int32)

    def splice_input_ids(
        self,
        input_ids: torch.Tensor,
        text_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splice constant prefix and suffix tokens around `input_ids[:, :body_len]` on device."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        out_len = self.spliced_length(seq_len)
        if text_length is None:
            raw_len = torch.full((batch_size,), seq_len, dtype=torch.int64, device=device)
        else:
            raw_len = text_length.to(device=device, dtype=torch.int64).reshape(-1)
            if raw_len.numel() == 1 and batch_size > 1:
                raw_len = raw_len.expand(batch_size)

        p_len = self.prefix_len
        s_len = self.suffix_len
        body_cap = min(seq_len, max(0, out_len - p_len - s_len))
        body_len = raw_len.clamp(0, body_cap).unsqueeze(1)
        pos = torch.arange(out_len, dtype=torch.int64, device=device).unsqueeze(0)

        out = torch.zeros((batch_size, out_len), dtype=torch.int64, device=device)
        if p_len > 0:
            pref_vals = self.prefix_tokens.to(device=device)[pos.clamp(0, p_len - 1)].expand(batch_size, out_len)
            out = torch.where(pos < p_len, pref_vals, out)
        body_mask = (pos >= p_len) & (pos < p_len + body_len)
        body_idx = (pos - p_len).clamp(0, max(seq_len - 1, 0)).expand(batch_size, out_len)
        body_vals = input_ids.to(torch.int64).gather(1, body_idx)
        out = torch.where(body_mask, body_vals, out)
        if s_len > 0:
            suff_mask = (pos >= p_len + body_len) & (pos < p_len + body_len + s_len)
            suff_idx = (pos - p_len - body_len).clamp(0, s_len - 1)
            suff_vals = self.suffix_tokens.to(device=device)[suff_idx]
            out = torch.where(suff_mask, suff_vals, out)
        effective_len = (body_len.squeeze(1) + p_len + s_len).clamp(max=out_len).to(torch.int32)
        return out, effective_len

    def forward(
        self,
        input_ids: torch.Tensor,
        text_length: torch.Tensor | None = None,
        *,
        positions: torch.Tensor | None = None,
        vision_token_indices: torch.Tensor | None = None,
        vision_state: Any = None,
        deepstack_layers: int = 3,
        return_mrope_offset: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, T)` token IDs into `(B, T_out, num_layers, 2, num_kv_heads, head_dim)` prefix KV.

        Optionally splices 3-D mRoPE `positions` `(B, T, 3)` and per-token `vision_token_indices`
        `(B, T)` around `prefix_ids` and `suffix_ids`, injects packed `VisionState.arena` features
        and `deepstack_layers` residual additions for live visual tokens, and returns
        `(prefix_kv, mrope_offset)` when `return_mrope_offset=True`.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"expected 2-D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, raw_seq_len = input_ids.shape
        device = input_ids.device

        if positions is not None and tuple(positions.shape) != (batch_size, raw_seq_len, 3):
            raise ValueError(
                f"expected 3-D positions ({batch_size}, {raw_seq_len}, 3), got {tuple(positions.shape)}"
            )
        if vision_token_indices is not None:
            if vision_token_indices.ndim != 2 or tuple(vision_token_indices.shape) != (batch_size, raw_seq_len):
                raise ValueError(
                    f"expected 2-D vision_token_indices ({batch_size}, {raw_seq_len}), "
                    f"got {tuple(vision_token_indices.shape)}"
                )
            if vision_state is None:
                raise ValueError("vision_token_indices requires vision_state")

        ds_layers = int(deepstack_layers)
        if vision_token_indices is not None:
            if ds_layers < 0 or ds_layers > self.num_layers:
                raise ValueError(f"deepstack_layers ({ds_layers}) must lie in [0, {self.num_layers}]")
            expected_width = (1 + ds_layers) * self.hidden_size
            actual_width = int(vision_state.arena.shape[2])
            if actual_width != expected_width:
                raise ValueError(
                    f"vision arena feature width ({actual_width}) must equal "
                    f"(1 + deepstack_layers) * hidden_size ({expected_width})"
                )

        p_len = self.prefix_len
        s_len = self.suffix_len
        if p_len > 0 or s_len > 0:
            spliced_ids, effective_len = self.splice_input_ids(input_ids, text_length)
            seq_len = spliced_ids.shape[1]
            body_cap = min(raw_seq_len, max(0, seq_len - p_len - s_len))
        else:
            spliced_ids = input_ids
            seq_len = raw_seq_len
            body_cap = raw_seq_len
            if text_length is None:
                effective_len = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
            else:
                raw_len_tmp = text_length.to(device=device, dtype=torch.int64).reshape(-1)
                if raw_len_tmp.numel() == 1 and batch_size > 1:
                    raw_len_tmp = raw_len_tmp.expand(batch_size)
                effective_len = raw_len_tmp.clamp(1, max(seq_len, 1)).to(torch.int32)

        if text_length is None:
            raw_len = torch.full((batch_size,), raw_seq_len, dtype=torch.int64, device=device)
        else:
            raw_len = text_length.to(device=device, dtype=torch.int64).reshape(-1)
            if raw_len.numel() == 1 and batch_size > 1:
                raw_len = raw_len.expand(batch_size)
        body_len = raw_len.clamp(0, body_cap).unsqueeze(1)

        und_seq = self.embed_tokens(spliced_ids)
        target_dtype = und_seq.dtype

        pos_seq: torch.Tensor | None = None
        body_mask: torch.Tensor | None = None
        body_idx: torch.Tensor | None = None
        if positions is not None or vision_token_indices is not None:
            pos_seq = torch.arange(seq_len, dtype=torch.int64, device=device).unsqueeze(0)
            body_mask = (pos_seq >= p_len) & (pos_seq < p_len + body_len)
            body_idx = (pos_seq - p_len).clamp(0, max(raw_seq_len - 1, 0))

        visual_mask: torch.Tensor | None = None
        packed_visual: torch.Tensor | None = None
        if vision_token_indices is not None and vision_state is not None:
            assert body_mask is not None and body_idx is not None
            arena = vision_state.arena
            vis_in = vision_token_indices.to(device=device, dtype=torch.int64)
            spliced_vis_idx = torch.full((batch_size, seq_len), -1, dtype=torch.int64, device=device)
            body_vis = vis_in.gather(1, body_idx.expand(batch_size, seq_len))
            spliced_vis_idx = torch.where(body_mask, body_vis, spliced_vis_idx)

            fslot_raw = vision_state.feature_slot.reshape(1)
            fslot = fslot_raw.long().clamp(0, arena.shape[0] - 1)
            safe_idx = spliced_vis_idx.clamp(0, arena.shape[1] - 1)
            fslot_valid = (fslot_raw >= 0) & (fslot_raw < arena.shape[0])
            visual_mask = (
                (spliced_vis_idx >= 0)
                & (spliced_vis_idx < arena.shape[1])
                & fslot_valid.view(1, 1)
            )
            packed_visual = arena[fslot.view(1, 1), safe_idx].view(
                batch_size, seq_len, 1 + ds_layers, self.hidden_size
            )
            if packed_visual.dtype != target_dtype:
                packed_visual = packed_visual.to(dtype=target_dtype)
            und_seq = torch.where(visual_mask.unsqueeze(-1), packed_visual[:, :, 0, :], und_seq)

        if positions is not None:
            assert pos_seq is not None and body_mask is not None and body_idx is not None
            pos_in = positions.to(device=device, dtype=torch.int64)
            if raw_seq_len > 0:
                in_idx = torch.arange(raw_seq_len, dtype=torch.int64, device=device).unsqueeze(0)
                valid_in = in_idx < body_len
                masked_in_pos = torch.where(valid_in.unsqueeze(-1), pos_in, -1)
                body_max_pos = masked_in_pos.amax(dim=(1, 2))
                next_body_offset = torch.where(body_len.squeeze(1) > 0, (body_max_pos + 1).clamp_min(0), 0)
            else:
                next_body_offset = torch.zeros((batch_size,), dtype=torch.int64, device=device)

            spliced_pos = torch.zeros((batch_size, seq_len, 3), dtype=torch.int64, device=device)
            if p_len > 0:
                pref_pos = pos_seq.unsqueeze(-1).expand(batch_size, seq_len, 3)
                spliced_pos = torch.where((pos_seq < p_len).unsqueeze(-1), pref_pos, spliced_pos)
            body_pos = pos_in.gather(1, body_idx.unsqueeze(-1).expand(batch_size, seq_len, 3)) + p_len
            spliced_pos = torch.where(body_mask.unsqueeze(-1), body_pos, spliced_pos)
            if s_len > 0:
                suff_mask = (pos_seq >= p_len + body_len) & (pos_seq < p_len + body_len + s_len)
                suff_val = (p_len + next_body_offset.unsqueeze(1) + (pos_seq - p_len - body_len)).unsqueeze(-1)
                spliced_pos = torch.where(suff_mask.unsqueeze(-1), suff_val, spliced_pos)
            spliced_pos = spliced_pos.clamp_min(0)
            position_ids = spliced_pos.permute(2, 0, 1).contiguous().to(torch.float32)
            mrope_offset = (p_len + next_body_offset + s_len).clamp_min(1).to(torch.int32)
        else:
            if seq_len <= self.text_pos_base.numel():
                base_pos = self.text_pos_base[:seq_len]
            else:
                base_pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            position_ids = base_pos.view(1, 1, seq_len).expand(3, batch_size, seq_len)
            mrope_offset = effective_len.clamp_min(1).to(torch.int32)

        cos_und, sin_und = self.rotary_emb(position_ids, device=device, dtype=target_dtype)
        cos_u = cos_und.unsqueeze(2)
        sin_u = sin_und.unsqueeze(2)

        layer_kvs: list[torch.Tensor] = []
        last_layer = self.num_layers - 1
        for layer_idx, layer in enumerate(self.layers):
            und_norm = layer.input_layernorm(und_seq)
            attn = layer.self_attn

            k_und = attn.to_k(und_norm).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            v_und = attn.to_v(und_norm).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
            k_und = attn.norm_k(k_und)

            if attn.k_norm_und_for_gen is not None:
                k_for_gen = attn.k_norm_und_for_gen(k_und)
                k_und_for_gen = k_for_gen * cos_u + _rotate_half(k_for_gen) * sin_u
            else:
                k_und_for_gen = k_und * cos_u + _rotate_half(k_und) * sin_u
            layer_kvs.append(torch.stack((k_und_for_gen, v_und), dim=2))

            if layer_idx == last_layer:
                # Generation cross-attention consumes only layer KV pairs; final understanding hidden states are unused.
                break

            q_und = attn.to_q(und_norm).view(batch_size, seq_len, self.num_attention_heads, self.head_dim)
            q_und = attn.norm_q(q_und)
            q_und = q_und * cos_u + _rotate_half(q_und) * sin_u
            k_causal = (
                k_und * cos_u + _rotate_half(k_und) * sin_u
                if attn.k_norm_und_for_gen is not None
                else k_und_for_gen
            )

            causal_out = F.scaled_dot_product_attention(
                q_und.transpose(1, 2),
                k_causal.transpose(1, 2),
                v_und.transpose(1, 2),
                is_causal=True,
                enable_gqa=True,
            )
            causal_out = causal_out.transpose(1, 2).reshape(
                batch_size, seq_len, self.num_attention_heads * self.head_dim
            )
            und_seq = und_seq + attn.to_out(causal_out)
            und_seq = und_seq + layer.mlp(layer.post_attention_layernorm(und_seq))

            if visual_mask is not None and packed_visual is not None and layer_idx < ds_layers:
                und_seq = torch.where(
                    visual_mask.unsqueeze(-1),
                    und_seq + packed_visual[:, :, 1 + layer_idx, :],
                    und_seq,
                )

        prefix_kv = torch.stack(layer_kvs, dim=2).contiguous()
        if return_mrope_offset:
            return prefix_kv, mrope_offset
        return prefix_kv


class Cosmos3VelocityPredictor(nn.Module):
    """Shared generation-pathway velocity predictor over cached understanding prefix KV.

    Consumes cached per-layer understanding KV tensors `(B, T_max, L, 2, H_kv, D)` from
    `Cosmos3TextPrefixEncoder` and executes only the generation stream (`proj_in`,
    `time_embedder`, generation projections/norms/MLPs, `norm_moe_gen`, `proj_out`) with
    device-side 3D vision mRoPE keyed by `text_length` and `(image_width, image_height)`.
    """

    def __init__(
        self,
        transformer: Cosmos3OmniTransformer,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__()
        if text_seq_len <= 0:
            raise ValueError(f"text_seq_len must be positive, got {text_seq_len}")
        cfg = transformer.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_attention_heads = int(cfg.num_attention_heads)
        self.num_key_value_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.latent_channels = int(cfg.latent_channel)
        self.latent_patch_size = int(cfg.latent_patch_size)
        self.patch_dim = int(cfg.patch_latent_dim)
        self.temporal_modality_margin = int(cfg.unified_3d_mrope_temporal_modality_margin)
        self.reset_spatial_ids = bool(cfg.unified_3d_mrope_reset_spatial_ids)
        self.timestep_scale = float(cfg.timestep_scale)
        self.vae_spatial_compression = int(vae_spatial_compression)
        self.text_seq_len = int(text_seq_len)

        patch_stride = self.vae_spatial_compression * self.latent_patch_size
        canvas_list = ((width, height),) if resolutions is None else tuple(resolutions)
        if not canvas_list:
            raise ValueError("resolutions must contain at least one (width, height) pair")
        for res_w, res_h in canvas_list:
            if res_w % patch_stride or res_h % patch_stride:
                raise ValueError(f"canvas {res_w}x{res_h} must be divisible by patch stride {patch_stride}")

        self.resolutions = canvas_list
        self.width = canvas_list[0][0]
        self.height = canvas_list[0][1]
        self.latent_height = self.height // self.vae_spatial_compression
        self.latent_width = self.width // self.vae_spatial_compression
        self.grid_h = self.latent_height // self.latent_patch_size
        self.grid_w = self.latent_width // self.latent_patch_size
        self.patch_tokens = self.grid_h * self.grid_w

        h_coords_list: list[torch.Tensor] = []
        w_coords_list: list[torch.Tensor] = []
        for res_w, res_h in canvas_list:
            grid_h = (res_h // self.vae_spatial_compression) // self.latent_patch_size
            grid_w = (res_w // self.vae_spatial_compression) // self.latent_patch_size
            if grid_h * grid_w != self.patch_tokens:
                raise ValueError(
                    f"resolution {res_w}x{res_h} has {grid_h * grid_w} patches, expected {self.patch_tokens}"
                )
            h_idx = torch.arange(grid_h, dtype=torch.float32).view(1, grid_h, 1).expand(1, grid_h, grid_w).flatten()
            w_idx = torch.arange(grid_w, dtype=torch.float32).view(1, 1, grid_w).expand(1, grid_h, grid_w).flatten()
            h_coords_list.append(h_idx)
            w_coords_list.append(w_idx)

        self.proj_in = transformer.proj_in
        self.proj_out = transformer.proj_out
        self.time_proj = transformer.time_proj
        self.time_embedder = transformer.time_embedder
        self.rotary_emb = transformer.rotary_emb
        self.layers = transformer.layers
        self.norm_moe_gen = transformer.norm_moe_gen

        self.register_buffer("h_coords_table", torch.stack(h_coords_list, dim=0).contiguous(), persistent=False)
        self.register_buffer("w_coords_table", torch.stack(w_coords_list, dim=0).contiguous(), persistent=False)
        self.register_buffer(
            "resolution_widths", torch.tensor([w for w, _ in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "resolution_heights", torch.tensor([h for _, h in canvas_list], dtype=torch.int32), persistent=False
        )
        self.register_buffer("text_positions", torch.arange(self.text_seq_len, dtype=torch.int32), persistent=False)
        self.register_buffer(
            "vision_valid_mask", torch.ones((1, self.patch_tokens), dtype=torch.bool), persistent=False
        )

    def _select_spatial_coords(
        self,
        image_width: torch.Tensor | None,
        image_height: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_coords = self.h_coords_table[0:1]
        w_coords = self.w_coords_table[0:1]
        if len(self.resolutions) == 1 or image_width is None or image_height is None:
            return h_coords, w_coords
        w = image_width.to(device=self.resolution_widths.device, dtype=torch.int32).reshape(1)
        h = image_height.to(device=self.resolution_heights.device, dtype=torch.int32).reshape(1)
        matches = (self.resolution_widths == w) & (self.resolution_heights == h)
        for idx in range(1, len(self.resolutions)):
            h_coords = torch.where(matches[idx], self.h_coords_table[idx : idx + 1], h_coords)
            w_coords = torch.where(matches[idx], self.w_coords_table[idx : idx + 1], w_coords)
        return h_coords, w_coords

    def predict_velocity_for_timestep(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        t_scaled: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        mrope_offset: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict vision velocity for pre-scaled float32 timestep `t_scaled`."""
        packed_input = latents.ndim == 3
        if packed_input:
            if tuple(latents.shape[1:]) != (self.patch_tokens, self.patch_dim):
                raise ValueError(
                    f"expected packed latents (B, {self.patch_tokens}, {self.patch_dim}), got {tuple(latents.shape)}"
                )
            x_patches = latents
        elif latents.ndim == 5 and tuple(latents.shape[1:]) == (
            self.latent_channels,
            1,
            self.latent_height,
            self.latent_width,
        ):
            x_patches = patchify_cosmos3_latents(latents, patch_size=self.latent_patch_size)
        else:
            raise ValueError(
                f"expected packed 3-D (B, {self.patch_tokens}, {self.patch_dim}) or 5-D "
                f"(B, {self.latent_channels}, 1, {self.latent_height}, {self.latent_width}) latents, "
                f"got {tuple(latents.shape)}"
            )

        expected_kv_tail = (self.num_layers, 2, self.num_key_value_heads, self.head_dim)
        if prefix_kv.ndim != 6 or tuple(prefix_kv.shape[2:]) != expected_kv_tail:
            raise ValueError(
                f"expected prefix_kv (B, T, {self.num_layers}, 2, {self.num_key_value_heads}, {self.head_dim}), "
                f"got {tuple(prefix_kv.shape)}"
            )

        batch_size = x_patches.shape[0]
        prefix_len = prefix_kv.shape[1]
        device = x_patches.device
        target_dtype = self.proj_in.weight.dtype
        time_embedder_dtype = next(self.time_embedder.parameters()).dtype

        t_vec = t_scaled.to(device=device, dtype=torch.float32).reshape(-1)
        if t_vec.numel() == 1:
            t_vec = t_vec.expand(batch_size)
        time_embed = self.time_embedder(self.time_proj(t_vec).to(time_embedder_dtype)).to(target_dtype)
        gen_seq = self.proj_in(x_patches.to(target_dtype)) + time_embed.unsqueeze(1)

        if text_length is not None:
            live_len = text_length.to(device=device, dtype=torch.int32).reshape(-1)
            if live_len.numel() == 1:
                live_len = live_len.expand(batch_size)
            default_offset = live_len.to(torch.float32)
            if prefix_len <= self.text_positions.numel():
                prefix_pos = self.text_positions[:prefix_len]
            else:
                prefix_pos = torch.arange(prefix_len, device=device, dtype=torch.int32)
            prefix_valid = prefix_pos.unsqueeze(0) < live_len.unsqueeze(1)
            vision_valid = self.vision_valid_mask.expand(batch_size, self.patch_tokens)
            key_valid_mask: torch.Tensor | None = torch.cat((prefix_valid, vision_valid), dim=1).view(
                batch_size, 1, 1, prefix_len + self.patch_tokens
            )
        else:
            default_offset = torch.full(
                (batch_size,),
                float(prefix_len),
                dtype=torch.float32,
                device=device,
            )
            key_valid_mask = None

        if mrope_offset is not None:
            mrope_vec = mrope_offset.to(device=device, dtype=torch.float32).reshape(-1)
            if mrope_vec.numel() == 1:
                mrope_vec = mrope_vec.expand(batch_size)
            temporal_offset = mrope_vec + float(self.temporal_modality_margin)
        else:
            temporal_offset = default_offset + float(self.temporal_modality_margin)

        h_coords, w_coords = self._select_spatial_coords(image_width, image_height)
        h_coords = h_coords.expand(batch_size, self.patch_tokens)
        w_coords = w_coords.expand(batch_size, self.patch_tokens)
        t_coords = temporal_offset.view(batch_size, 1).expand(batch_size, self.patch_tokens)
        if not self.reset_spatial_ids:
            h_coords = h_coords + temporal_offset.view(batch_size, 1)
            w_coords = w_coords + temporal_offset.view(batch_size, 1)

        vision_pos_ids = torch.stack((t_coords, h_coords, w_coords), dim=0)
        cos_gen, sin_gen = self.rotary_emb(vision_pos_ids, device=device, dtype=target_dtype)
        cos_g = cos_gen.unsqueeze(2)
        sin_g = sin_gen.unsqueeze(2)

        kv = prefix_kv if prefix_kv.dtype == target_dtype else prefix_kv.to(target_dtype)
        for layer_idx, layer in enumerate(self.layers):
            gen_norm = layer.input_layernorm_moe_gen(gen_seq)
            attn = layer.self_attn

            q_gen = attn.add_q_proj(gen_norm).view(batch_size, self.patch_tokens, self.num_attention_heads, self.head_dim)
            k_gen = attn.add_k_proj(gen_norm).view(batch_size, self.patch_tokens, self.num_key_value_heads, self.head_dim)
            v_gen = attn.add_v_proj(gen_norm).view(batch_size, self.patch_tokens, self.num_key_value_heads, self.head_dim)

            q_gen = attn.norm_added_q(q_gen)
            k_gen = attn.norm_added_k(k_gen)
            q_gen = q_gen * cos_g + _rotate_half(q_gen) * sin_g
            k_gen = k_gen * cos_g + _rotate_half(k_gen) * sin_g

            k_und = kv[:, :, layer_idx, 0, :, :]
            v_und = kv[:, :, layer_idx, 1, :, :]
            all_k = torch.cat((k_und, k_gen), dim=1)
            all_v = torch.cat((v_und, v_gen), dim=1)

            attn_out = F.scaled_dot_product_attention(
                q_gen.transpose(1, 2),
                all_k.transpose(1, 2),
                all_v.transpose(1, 2),
                attn_mask=key_valid_mask,
                is_causal=False,
                enable_gqa=True,
            )
            attn_out = attn_out.transpose(1, 2).reshape(
                batch_size, self.patch_tokens, self.num_attention_heads * self.head_dim
            )

            gen_seq = gen_seq + attn.to_add_out(attn_out)
            gen_seq = gen_seq + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen_seq))

        velocity_packed = self.proj_out(self.norm_moe_gen(gen_seq))
        if packed_input:
            return velocity_packed.contiguous()
        return unpatchify_cosmos3_latents(
            velocity_packed,
            latent_channels=self.latent_channels,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            patch_size=self.latent_patch_size,
        )


class Cosmos3DistilledDenoiser(Cosmos3VelocityPredictor):
    """Single-step CUDA-graph-safe generation-pathway denoiser with Philox SDE stepping.

    Extends `Cosmos3VelocityPredictor` with the 4-step distilled schedule and
    deterministic Philox SDE update `x0 = x - sigma * v`,
    `x_next = (1 - sigma_next) * x0 + sigma_next * eps`.
    """

    def __init__(
        self,
        transformer: Cosmos3OmniTransformer,
        *,
        width: int,
        height: int,
        text_seq_len: int,
        resolutions: tuple[tuple[int, int], ...] | None = None,
        distilled_sigmas: Sequence[float] = DISTILLED_SIGMAS,
        vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    ) -> None:
        super().__init__(
            transformer,
            width=width,
            height=height,
            text_seq_len=text_seq_len,
            resolutions=resolutions,
            vae_spatial_compression=vae_spatial_compression,
        )
        sigmas, model_timesteps = cosmos3_distilled_sigmas(
            distilled_sigmas,
            timestep_scale=self.timestep_scale,
        )
        self.num_steps = int(model_timesteps.numel())
        self.sde_noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32)

        self.register_buffer("sigmas", sigmas.contiguous(), persistent=False)
        self.register_buffer("model_timesteps", model_timesteps.contiguous(), persistent=False)
        self.register_buffer("zero_seed", torch.zeros((1,), dtype=torch.int64), persistent=False)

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
        """Predict vision velocity from packed 3-D or 5-D latents and cached text prefix KV."""
        step_idx = _normalize_step_index(step_index, self.model_timesteps.device)
        t_scaled = self.model_timesteps.index_select(0, step_idx)
        return self.predict_velocity_for_timestep(
            latents,
            prefix_kv,
            t_scaled,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )

    def sde_step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        seed: int | torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply one FP32 stochastic flow-matching update matching `FlowMatchEulerDiscreteScheduler`.

        Computes `x0 = latents - sigma * velocity` and
        `x_next = (1 - sigma_next) * x0 + sigma_next * eps`. When `noise` is omitted,
        `eps` is drawn from Philox 4x32-10 keyed by `seed` with `subsequence = step_index + 1`
        so re-noising streams are independent of `subsequence = 0` initial noise and of
        every other step.
        """
        idx = _normalize_step_index(step_index, self.sigmas.device)
        sigma = self.sigmas.index_select(0, idx).to(device=latents.device, dtype=torch.float32)
        sigma_next = self.sigmas.index_select(0, idx + 1).to(device=latents.device, dtype=torch.float32)

        if sigma.numel() == 1:
            sigma_view = sigma.reshape(1)
            sigma_next_view = sigma_next.reshape(1)
        else:
            broadcast = (latents.shape[0], *([1] * (latents.ndim - 1)))
            sigma_view = sigma.reshape(broadcast)
            sigma_next_view = sigma_next.reshape(broadcast)

        x0 = latents.to(torch.float32) - sigma_view * velocity.to(torch.float32)
        if noise is None:
            resolved_seed = self.zero_seed if seed is None else seed
            subsequence = idx + 1
            if latents.ndim == 3 and tuple(latents.shape) == (1, self.patch_tokens, self.patch_dim):
                step_noise = self.sde_noise(resolved_seed, subsequence=subsequence)
            else:
                step_noise = philox_normal(
                    tuple(latents.shape),
                    resolved_seed,
                    subsequence=subsequence,
                    dtype=torch.float32,
                    device=latents.device,
                )
        else:
            step_noise = noise.to(device=latents.device, dtype=torch.float32)

        return (1.0 - sigma_next_view) * x0 + sigma_next_view * step_noise

    def forward(
        self,
        latents: torch.Tensor,
        prefix_kv: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        image_width: torch.Tensor | None = None,
        image_height: torch.Tensor | None = None,
        seed: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict velocity for `step_index` and return FP32 SDE-updated latents."""
        velocity = self.predict_velocity(
            latents,
            prefix_kv,
            step_index,
            text_length=text_length,
            image_width=image_width,
            image_height=image_height,
        )
        return self.sde_step(latents, velocity, step_index, seed=seed)


class Cosmos3WanDecoder(nn.Module):
    """Single-frame `AutoencoderKLWan` decoder outputting contiguous `uint8` HWC RGB.

    Retains only `post_quant_conv` and `decoder` (dropping encoder weights), applies
    per-channel `(latents / latents_inv_std) + latents_mean` denormalization matching
    `Cosmos3OmniPipeline`, executes `WanDecoder3d` with `feat_cache=None` and
    `first_chunk=True` for CUDA-graph safety, and rounds `[-1, 1]` RGB to contiguous
    `uint8[H, W, 3]` (when `squeeze_batch=True` and `B == 1`) or `uint8[B, H, W, 3]`.
    """

    def __init__(
        self,
        vae: AutoencoderKLWan,
        *,
        width: int | None = None,
        height: int | None = None,
        latent_patch_size: int = LATENT_PATCH_SIZE,
        squeeze_batch: bool = True,
        tile_size: int = 0,
    ) -> None:
        super().__init__()
        cfg = vae.config
        self.latent_channels = int(cfg.z_dim)
        self.vae_patch_size = cfg.patch_size
        self.vae_spatial_compression = int(cfg.scale_factor_spatial)
        self.latent_patch_size = int(latent_patch_size)
        self.width = width
        self.height = height
        self.latent_height = None if height is None else height // self.vae_spatial_compression
        self.latent_width = None if width is None else width // self.vae_spatial_compression
        self.squeeze_batch = bool(squeeze_batch)
        if type(tile_size) is not int or tile_size < 0 or tile_size % (4 * self.vae_spatial_compression):
            raise ValueError("tile_size must be zero or a positive multiple of four latent pixels")
        self.tile_latents = tile_size // self.vae_spatial_compression

        self.post_quant_conv = vae.post_quant_conv
        self.decoder = vae.decoder

        vae_dtype = next(self.decoder.parameters()).dtype
        mean = torch.tensor(cfg.latents_mean, dtype=vae_dtype)
        inv_std = 1.0 / torch.tensor(cfg.latents_std, dtype=vae_dtype)
        if mean.numel() != self.latent_channels or inv_std.numel() != self.latent_channels:
            raise ValueError(
                f"AutoencoderKLWan latents_mean ({mean.numel()}) and latents_std ({inv_std.numel()}) "
                f"must match z_dim ({self.latent_channels})"
            )
        self.register_buffer("latents_mean", mean.view(1, self.latent_channels, 1, 1, 1).contiguous(), persistent=False)
        self.register_buffer(
            "latents_inv_std", inv_std.view(1, self.latent_channels, 1, 1, 1).contiguous(), persistent=False
        )

    @staticmethod
    def _blend(previous: torch.Tensor, tile: torch.Tensor, dim: int, overlap: int) -> None:
        """Apply Wan's linear overlap ramp, shortened at a partial edge tile."""
        extent = min(tile.shape[dim], overlap)
        left = previous.narrow(dim, previous.shape[dim] - extent, extent)
        right = tile.narrow(dim, 0, extent)
        shape = [1] * tile.ndim
        shape[dim] = extent
        ramp = torch.arange(extent + 1, device=tile.device, dtype=torch.float32) / extent
        # Match the two separately rounded scalar products in Diffusers blend_v and blend_h.
        a = (left * ramp.flip(0)[:extent].view(shape)).to(tile.dtype)
        b = (right * ramp[:extent].view(shape)).to(tile.dtype)
        right.copy_(a + b)

    def _decode_tiled(self, z: torch.Tensor) -> torch.Tensor:
        """Decode one frame in raster order, keeping only one row of neighboring tiles."""
        side = self.tile_latents
        stride = side * 3 // 4
        scale = self.vae_spatial_compression // (self.vae_patch_size or 1)
        overlap = (side - stride) * scale
        height, width = z.shape[-2:]
        output = z.new_empty((z.shape[0], 3 * (self.vae_patch_size or 1) ** 2, 1, height * scale, width * scale))
        neighbors: list[torch.Tensor] = []
        for y in range(0, height, stride):
            for column, x in enumerate(range(0, width, stride)):
                hidden = self.post_quant_conv(z[..., y : y + side, x : x + side])
                tile = self.decoder(hidden, feat_cache=None, first_chunk=True)
                # Wan blends vertically before horizontally, in packed pixel space.
                if y:
                    self._blend(neighbors[column], tile, -2, overlap)
                if column:
                    self._blend(neighbors[column - 1], tile, -1, overlap)
                if y:
                    neighbors[column] = tile
                else:
                    neighbors.append(tile)
                output[..., y * scale : (y + stride) * scale, x * scale : (x + stride) * scale].copy_(
                    tile[..., : stride * scale, : stride * scale]
                )
        return output

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed 3-D or 5-D `(B, z_dim, 1, H_lat, W_lat)` latents into `uint8` HWC RGB."""
        if latents.ndim == 3:
            if self.latent_height is None or self.latent_width is None:
                raise ValueError("decoding packed 3-D Cosmos3 latents requires width and height on Cosmos3WanDecoder")
            latents = unpatchify_cosmos3_latents(
                latents,
                latent_channels=self.latent_channels,
                grid_h=self.latent_height // self.latent_patch_size,
                grid_w=self.latent_width // self.latent_patch_size,
                patch_size=self.latent_patch_size,
            )
        elif latents.ndim != 5 or latents.shape[2] != 1:
            raise ValueError(f"expected packed 3-D or 5-D single-frame latents, got {tuple(latents.shape)}")

        decode_dtype = next(self.decoder.parameters()).dtype
        mean = self.latents_mean.to(device=latents.device, dtype=decode_dtype)
        inv_std = self.latents_inv_std.to(device=latents.device, dtype=decode_dtype)
        z_raw = latents.to(decode_dtype) / inv_std + mean

        if self.tile_latents and max(z_raw.shape[-2:]) > self.tile_latents:
            decoded = self._decode_tiled(z_raw)
        else:
            hidden = self.post_quant_conv(z_raw)
            decoded = self.decoder(hidden, feat_cache=None, first_chunk=True)
        if self.vae_patch_size is not None:
            decoded = wan_unpatchify(decoded, patch_size=self.vae_patch_size)
        decoded = torch.clamp(decoded, min=-1.0, max=1.0)

        rgb = decoded[:, :, 0]
        hwc = unit_range_rgb_to_uint8_hwc(rgb, round_nearest=True)
        if self.squeeze_batch and hwc.shape[0] == 1:
            return hwc.squeeze(0).contiguous()
        return hwc
