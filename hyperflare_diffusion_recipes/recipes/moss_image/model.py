# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Self-contained CUDA-graph-safe PyTorch modules for MOSS-Image text-to-image inference.

Implements:
- `moss_image_sigmas` / `build_moss_sigma_tables`: V2 nearest-grid rectified-flow schedules.
- `MOSSImageTransformer`: fused-`qkv` 42-layer DiT with `_situ`, FP32 4D split-half RoPE,
  dynamic fixed-bucket `text_length` masking, and optional layer skipping for CFG/SLG.
- `MOSSQwen35TextEncoder`: CUDA-graph-safe Qwen3.5 text tower wrapper using pure-PyTorch
  causal convolution and block-doubling UT triangular inversion for GatedDeltaNet.
- `MOSSImageDenoiser`: single-step CFG + uncond skip-layer guidance wrapper with FP32 Euler update.
- `MOSSImageDecoder`: FP32 `AutoencoderKLFlux2` decoder with BN denormalization and 2x2 unpatchify.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5TextModel,
    apply_mask_to_padding_states,
    l2norm,
)

from hyperflare_diffusion_recipes.components.flow_matching import (
    unit_range_rgb_to_uint8_hwc,
)
from hyperflare_diffusion_recipes.recipes.moss_image.recipe import (
    DEFAULT_FLOW_SHIFT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_PAD_TOKEN_ID,
    DEFAULT_TRAINING_SHIFT,
    MAX_STEPS,
    NUM_TRAIN_TIMESTEPS,
)


def moss_image_sigmas(
    num_inference_steps: int,
    *,
    shift: float = DEFAULT_FLOW_SHIFT,
    training_shift: float = DEFAULT_TRAINING_SHIFT,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build FP32 `(sigmas, timesteps)` matching `pipeline_moss_image.MOSSImageScheduler`."""
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError(
            f"num_inference_steps must be a positive integer, got {num_inference_steps}"
        )
    if shift <= 0 or training_shift <= 0:
        raise ValueError(
            f"shift ({shift}) and training_shift ({training_shift}) must be positive"
        )
    total = int(num_train_timesteps)

    def _grid(count: int, s: float) -> torch.Tensor:
        lower = s / (total + s - 1)
        values = torch.linspace(1.0, lower, count, dtype=torch.float32)
        return (s * values / (1.0 + (s - 1.0) * values)).to(torch.float32)

    raw_sigmas = _grid(num_inference_steps, float(shift))
    training = _grid(total, float(training_shift)).flip(0)
    upper = torch.searchsorted(training, raw_sigmas).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where(
        (raw_sigmas - training[lower]).abs() <= (training[upper] - raw_sigmas).abs(),
        lower,
        upper,
    )
    snapped = torch.unique_consecutive(training[nearest]).to(torch.float32)
    sigmas = torch.cat((snapped, torch.zeros(1, dtype=torch.float32)))
    timesteps = (snapped * float(total)).to(torch.float32)
    return sigmas, timesteps


def build_moss_sigma_tables(
    max_steps: int = MAX_STEPS,
    *,
    shift: float = DEFAULT_FLOW_SHIFT,
    training_shift: float = DEFAULT_TRAINING_SHIFT,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute FP32 `[max_steps+1, max_steps+1]` sigmas and `[max_steps+1, max_steps]` timesteps."""
    sigmas_table = torch.zeros((max_steps + 1, max_steps + 1), dtype=torch.float32)
    timesteps_table = torch.zeros((max_steps + 1, max_steps), dtype=torch.float32)
    for n in range(1, max_steps + 1):
        sigmas, timesteps = moss_image_sigmas(
            n,
            shift=shift,
            training_shift=training_shift,
            num_train_timesteps=num_train_timesteps,
        )
        count = int(timesteps.numel())
        sigmas_table[n, : count + 1] = sigmas
        timesteps_table[n, :count] = timesteps
    return sigmas_table, timesteps_table


def _normalize_step_index(
    step_index: int | torch.Tensor, device: torch.device
) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + self.eps
        )
        return y.to(x.dtype) * self.weight


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (
        25.0 * torch.tanh(hidden / 25.0)
    )


def _validate_skip_layers(
    layers: Sequence[int] | frozenset[int] | None, depth: int
) -> frozenset[int]:
    if layers is None:
        return frozenset()
    result = tuple(layers)
    if any(type(idx) is not int or not 0 <= idx < depth for idx in result):
        raise ValueError(
            f"skip_layers must contain integer block indices in [0, {depth})"
        )
    return frozenset(result)


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope: torch.Tensor,
    heads: int,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return (
        F.scaled_dot_product_attention(
            q.to(v.dtype), k.to(v.dtype), v, attn_mask=attn_mask
        )
        .transpose(1, 2)
        .flatten(2)
    )


class _TextBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = _RMSNorm(dim)
        self.norm2 = _RMSNorm(dim)
        self.q_norm = _RMSNorm(dim // heads)
        self.k_norm = _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_attention(q, k, v, rope, self.heads, attn_mask=attn_mask))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.proj(x.to(self.proj.weight.dtype))
        for block in self.blocks:
            x = block(x, rope, attn_mask=attn_mask)
        return x


class _Block(nn.Module):
    """Main DiT block using fused `proj.qkv` (`[3 * dim, dim]`, no bias)."""

    def __init__(self, dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = _RMSNorm(dim)
        self.norm2 = _RMSNorm(dim)
        self.q_norm = _RMSNorm(dim // heads)
        self.k_norm = _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict(
            {
                "qkv": nn.Linear(dim, 3 * dim, bias=False),
                "o": nn.Linear(dim, dim, bias=False),
                "ffn_up_gate": nn.Linear(dim, 2 * ffn_dim, bias=False),
                "ffn_down": nn.Linear(ffn_dim, dim, bias=False),
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        modulation: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = self.proj["qkv"].weight.dtype
        q, k, v = self.proj["qkv"](y.to(dtype)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = (
            x
            + self.proj["o"](_attention(q, k, v, rope, self.heads, attn_mask=attn_mask))
            * gate_a[:, None]
        )
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return x + self.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]


class _RoPE(nn.Module):
    """FP32 4D split-half RoPE `(r, f, h, w)` preserving precision across `.to(bfloat16)`."""

    def __init__(self, head_dim: int, base: float) -> None:
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = float(base)
        self.register_buffer(
            "bands", self._default_bands(torch.device("cpu")), persistent=False
        )

    def _default_bands(self, device: torch.device) -> torch.Tensor:
        exponent = (
            torch.arange(self.num_bands, device="cpu", dtype=torch.float32)
            / self.num_bands
        )
        return (1.0 / (self.base**exponent)).to(device)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        # Recompute bands in FP32 so casting the model to BF16 does not round frequencies.
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.bands = self._default_bands(self.bands.device)

    def forward_coords(
        self,
        h_coords: torch.Tensor,
        w_coords: torch.Tensor,
        text_bucket_len: int,
        image_f_coord: torch.Tensor,
        text_f_coords: torch.Tensor,
    ) -> torch.Tensor:
        device = h_coords.device
        bands = (
            self.bands
            if self.bands.dtype == torch.float32
            else self._default_bands(device)
        )
        n_img = int(h_coords.numel())
        image_r = torch.zeros((n_img,), dtype=torch.float32, device=device)
        image_f = (
            image_f_coord.to(device=device, dtype=torch.float32)
            .reshape(1)
            .expand(n_img)
        )
        image = torch.stack(
            (image_r, image_f, h_coords.float(), w_coords.float()), dim=-1
        )

        text_zeros = torch.zeros((text_bucket_len,), dtype=torch.float32, device=device)
        text = torch.stack(
            (
                text_zeros,
                text_f_coords.to(device=device, dtype=torch.float32),
                text_zeros,
                text_zeros,
            ),
            dim=-1,
        )
        phase = torch.cat((image, text), dim=0).unsqueeze(-1) * bands
        return torch.cat((phase.sin(), phase.cos()), dim=-2).flatten(-2).unsqueeze(0)

    def forward(
        self, height: int, width: int, text_length: int, device: torch.device
    ) -> torch.Tensor:
        h, w = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        h_coords = h.flatten().float() - (height - 1) / 2.0
        w_coords = w.flatten().float() - (width - 1) / 2.0
        image_f = torch.tensor(float(text_length), dtype=torch.float32, device=device)
        text_f = torch.arange(text_length, device=device, dtype=torch.float32)
        return self.forward_coords(h_coords, w_coords, text_length, image_f, text_f)


class MOSSImageTransformer(nn.Module):
    """MOSS-Image DiT with fused `proj.qkv` linear weights and dynamic fixed-bucket masking."""

    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 8192,
        num_heads: int = 24,
        num_layers: int = 42,
        text_dim: int = 4096,
        freq_dim: int = 256,
        latent_channels: int = 128,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError(
                "Require dim divisible by heads, head_dim divisible by 8, and even freq_dim."
            )
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.latent_channels = latent_channels
        self.rope_base = float(rope_base)

        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList(
            [_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)]
        )
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

        half = freq_dim // 2
        time_freqs = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
        self.register_buffer("time_freqs", time_freqs, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        half = self.freq_dim // 2
        self.time_freqs = (
            10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
        ).to(self.time_freqs.device)
        return self

    def load_split_qkv_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        strict: bool = True,
    ):
        """Load an OpenMOSS split-`q/k/v` state dict, concatenating into fused `proj.qkv`."""
        fused: dict[str, torch.Tensor] = {}
        qkv_parts: dict[str, dict[str, torch.Tensor]] = {}
        for key, value in state_dict.items():
            if key == "rope.bands":
                continue
            if key.startswith("layers.") and key.endswith(
                (".proj.q.weight", ".proj.k.weight", ".proj.v.weight")
            ):
                prefix, suffix = key.rsplit(".proj.", 1)
                part = suffix.split(".", 1)[0]
                qkv_parts.setdefault(prefix, {})[part] = value
                continue
            fused[key] = value
        for prefix, parts in qkv_parts.items():
            if set(parts.keys()) != {"q", "k", "v"}:
                raise ValueError(
                    f"incomplete split QKV weights for {prefix}: {sorted(parts.keys())}"
                )
            fused[f"{prefix}.proj.qkv.weight"] = torch.cat(
                (parts["q"], parts["k"], parts["v"]), dim=0
            )
        return self.load_state_dict(fused, strict=strict)

    def _compute_modulations(
        self,
        timestep: torch.Tensor,
        batch: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        times = (
            timestep.to(device=self.video_embedder.weight.device, dtype=torch.float32)
            .reshape(-1)
            .expand(batch)
        )
        freqs = self.time_freqs
        if freqs.dtype != torch.float64:
            half = self.freq_dim // 2
            freqs = (10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)).to(
                times.device
            )
        phase = times.double()[:, None] * freqs
        embedding = torch.cat((phase.cos(), phase.sin()), dim=-1).float()
        time = self.time_embedding(
            embedding.to(self.time_embedding[0].weight.dtype)
        ).float()
        mod = self.shared_block_modulation(
            time.to(self.shared_block_modulation.weight.dtype)
        ).view(batch, 6, -1)
        head = self.video_head_modulation(
            time.to(self.video_head_modulation.weight.dtype)
        ).view(batch, 2, -1)
        return mod, head

    def forward_packed(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        h_coords: torch.Tensor,
        w_coords: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
        text_f_coords: torch.Tensor | None = None,
        img_valid_mask: torch.Tensor | None = None,
        text_positions: torch.Tensor | None = None,
        skip_layers: frozenset[int] = frozenset(),
    ) -> torch.Tensor:
        """Run one single-sample `[1, N_img, C]` forward with optional dynamic `text_length` masking."""
        n_img = int(hidden_states.shape[1])
        text_bucket_len = int(encoder_hidden_states.shape[1])
        device = hidden_states.device

        mod, head = self._compute_modulations(timestep, batch=1)
        video = self.video_embedder(
            hidden_states.to(self.video_embedder.weight.dtype).contiguous()
        )

        if text_f_coords is None:
            text_f_coords = torch.arange(
                text_bucket_len, device=device, dtype=torch.float32
            )

        if text_length is not None:
            eff_len = (
                text_length.to(device=device, dtype=torch.int32)
                .clamp(1, text_bucket_len)
                .reshape(1)
            )
            image_f = eff_len.to(torch.float32)
            pos = (
                torch.arange(text_bucket_len, device=device, dtype=torch.int32)
                if text_positions is None
                else text_positions
            )
            text_valid = pos < eff_len[0]
            text_attn_mask = text_valid.view(1, 1, 1, text_bucket_len)
            img_ones = (
                torch.ones((n_img,), dtype=torch.bool, device=device)
                if img_valid_mask is None
                else img_valid_mask
            )
            joint_attn_mask = torch.cat((img_ones, text_valid), dim=0).view(
                1, 1, 1, n_img + text_bucket_len
            )
        else:
            image_f = torch.full(
                (1,), float(text_bucket_len), dtype=torch.float32, device=device
            )
            text_attn_mask = None
            joint_attn_mask = None

        rope = self.rope.forward_coords(
            h_coords, w_coords, text_bucket_len, image_f, text_f_coords
        ).to(video.dtype)
        text = self.text_embedder(
            encoder_hidden_states, rope[:, n_img:], attn_mask=text_attn_mask
        )
        x = torch.cat((video, text), dim=1)
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx not in skip_layers:
                x = layer(x, rope, mod, attn_mask=joint_attn_mask)
        x = self.final_norm_video(x[:, :n_img].to(self.final_norm_video.weight.dtype))
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        return self.final_linear_video(x.to(self.final_linear_video.weight.dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor | float,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        skip_layers: Sequence[int] | frozenset[int] | None = None,
    ) -> torch.Tensor:
        """Convenience `[B, C, H, W]` forward matching OpenMOSS `MOSSImageTransformer`."""
        skip = _validate_skip_layers(skip_layers, len(self.layers))
        batch, _, height, width = hidden_states.shape
        device = hidden_states.device
        times = (
            torch.as_tensor(timestep, device=device, dtype=torch.float32)
            .reshape(-1)
            .expand(batch)
        )
        h_grid, w_grid = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        h_coords = h_grid.flatten().float() - (height - 1) / 2.0
        w_coords = w_grid.flatten().float() - (width - 1) / 2.0

        outputs: list[torch.Tensor] = []
        for idx in range(batch):
            if encoder_attention_mask is not None:
                valid = encoder_attention_mask[idx].bool()
                context = encoder_hidden_states[idx : idx + 1, valid]
            else:
                context = encoder_hidden_states[idx : idx + 1]
            video = hidden_states[idx : idx + 1].flatten(2).transpose(1, 2)
            out = self.forward_packed(
                video,
                times[idx : idx + 1],
                context,
                h_coords,
                w_coords,
                skip_layers=skip,
            )
            outputs.append(
                out.transpose(1, 2).reshape(1, self.latent_channels, height, width)
            )
        return torch.cat(outputs, dim=0)


def _chunk_gated_delta_rule_cg(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = True,
    strictly_upper_mask: torch.Tensor | None = None,
    eye: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-graph-safe gated delta rule using 6-step block-doubling UT inversion (zero cuSOLVER)."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, _ = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * (query.shape[-1] ** -0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    if strictly_upper_mask is None:
        strictly_upper_mask = torch.ones(
            chunk_size, chunk_size, dtype=torch.bool, device=query.device
        ).triu(1)
    if eye is None:
        eye = torch.eye(chunk_size, dtype=torch.float32, device=query.device)

    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(
        strictly_upper_mask, float("-inf")
    ).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    # Exact inverse of unit lower-triangular (I + tril(ut_system, -1)) for chunk_size <= 64
    # via 6-step block doubling: (I - L)^{-1} = prod_{p=0..5} (I + L^{2^p}) since L^{64} = 0.
    nilp = -ut_system.tril(-1)
    inv_ut = eye + nilp
    iters = max(0, int(math.ceil(math.log2(max(2, chunk_size)))) - 1)
    for _ in range(iters):
        nilp = nilp @ nilp
        inv_ut = inv_ut + inv_ut @ nilp
    new_values = inv_ut @ v_beta
    k_cumdecay = inv_ut @ decayed_k_beta

    last_state = torch.zeros(
        (batch_size, num_v_heads, key.shape[-1], v_head_dim),
        dtype=torch.float32,
        device=new_values.device,
    )
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_state
        inter_chunk_attn = query[:, :, i] @ last_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_state = (
            last_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
        )

    core_attn_out = core_attn_out.reshape(batch_size, num_v_heads, -1, v_head_dim)[
        :, :, :sequence_length
    ]
    return core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )


def _gated_delta_net_forward_cg(
    layer: Qwen3_5GatedDeltaNet,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    strictly_upper_mask: torch.Tensor,
    eye: torch.Tensor,
) -> torch.Tensor:
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape

    mixed_qkv = layer.in_proj_qkv(hidden_states).transpose(1, 2)
    z = layer.in_proj_z(hidden_states).reshape(
        batch_size, seq_len, -1, layer.head_v_dim
    )
    b = layer.in_proj_b(hidden_states)
    a = layer.in_proj_a(hidden_states)

    conv_weight = layer.conv1d.weight.squeeze(1)
    padding = conv_weight.shape[-1] - 1
    mixed_qkv = F.conv1d(
        mixed_qkv.to(conv_weight.dtype),
        weight=conv_weight.unsqueeze(1),
        bias=layer.conv1d.bias,
        padding=padding,
        groups=mixed_qkv.shape[1],
    )[:, :, :seq_len]
    mixed_qkv = F.silu(mixed_qkv).to(hidden_states.dtype).transpose(1, 2)

    query, key, value = torch.split(
        mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1
    )
    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)

    beta = b.sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)

    core_attn_out = _chunk_gated_delta_rule_cg(
        query,
        key,
        value,
        g=g,
        beta=beta,
        chunk_size=64,
        use_qk_l2norm_in_kernel=True,
        strictly_upper_mask=strictly_upper_mask,
        eye=eye,
    )
    core_attn_out = layer.norm(
        core_attn_out.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim)
    )
    return layer.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


class MOSSQwen35TextEncoder(nn.Module):
    """CUDA-graph-safe Qwen3.5 text tower wrapper with causal padding invariance."""

    def __init__(
        self,
        text_model: Qwen3_5TextModel,
        *,
        max_text_tokens: int,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    ) -> None:
        super().__init__()
        self.text_model = text_model
        self.max_text_tokens = int(max_text_tokens)
        self.pad_token_id = int(pad_token_id)

        self.register_buffer(
            "gdn_upper_mask",
            torch.ones((64, 64), dtype=torch.bool).triu(1),
            persistent=False,
        )
        self.register_buffer(
            "gdn_eye", torch.eye(64, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "positions",
            torch.arange(self.max_text_tokens, dtype=torch.int32),
            persistent=False,
        )

    def _run_layers(
        self,
        input_ids: torch.Tensor,
        *,
        linear_mask_2d: torch.Tensor | None,
        full_mask_4d: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.text_model.embed_tokens(input_ids)
        seq_len = int(hidden_states.shape[1])
        pos_ids = (
            torch.arange(seq_len, device=hidden_states.device)
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
        position_embeddings = self.text_model.rotary_emb(hidden_states, pos_ids)

        for layer in self.text_model.layers:
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            if layer.block_type == "linear_attention":
                attn_out = _gated_delta_net_forward_cg(
                    layer.linear_attn,
                    normed,
                    linear_mask_2d,
                    strictly_upper_mask=self.gdn_upper_mask,
                    eye=self.gdn_eye,
                )
            else:
                attn_out, _ = layer.self_attn(
                    hidden_states=normed,
                    attention_mask=full_mask_4d,
                    position_ids=pos_ids[0],
                    past_key_values=None,
                    position_embeddings=position_embeddings,
                )
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = residual + layer.mlp(
                layer.post_attention_layernorm(hidden_states)
            )
        return self.text_model.norm(hidden_states)

    def encode_unpadded(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Encode one unpadded `[1, L]` prompt sequence (used for baking the negative prompt)."""
        return self._run_layers(
            input_ids.to(torch.long), linear_mask_2d=None, full_mask_4d=None
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        text_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a fixed-bucket `[1, S]` sequence with dynamic `text_length` masking."""
        ids = input_ids.to(torch.long)
        seq_len = int(ids.shape[1])
        if text_length is None:
            return self._run_layers(ids, linear_mask_2d=None, full_mask_4d=None)

        pos = self.positions[:seq_len]
        eff_len = (
            text_length.to(device=ids.device, dtype=torch.int32)
            .clamp(1, seq_len)
            .reshape(1)
        )
        valid_1d = pos < eff_len[0]
        masked_ids = torch.where(valid_1d.unsqueeze(0), ids, self.pad_token_id)

        linear_mask_2d = valid_1d.unsqueeze(0)
        i_idx = pos.view(seq_len, 1)
        j_idx = pos.view(1, seq_len)
        # Keep the diagonal unmasked on padded query rows so softmax never divides by zero.
        full_mask_4d = (
            ((j_idx <= i_idx) & valid_1d.view(1, seq_len)) | (j_idx == i_idx)
        ).view(1, 1, seq_len, seq_len)
        out = self._run_layers(
            masked_ids, linear_mask_2d=linear_mask_2d, full_mask_4d=full_mask_4d
        )
        return torch.where(
            valid_1d.view(1, seq_len, 1), out, torch.zeros_like(out)
        ).contiguous()


class MOSSImageDenoiser(nn.Module):
    """Single-step MOSS-Image CFG + skip-layer guidance denoiser with FP32 Euler update."""

    def __init__(
        self,
        transformer: MOSSImageTransformer,
        *,
        resolutions: Sequence[tuple[int, int]],
        uncond_prompt_embeds: torch.Tensor,
        patch_stride: int = 16,
        max_steps: int = MAX_STEPS,
        max_text_tokens: int = 512,
        flow_shift: float = DEFAULT_FLOW_SHIFT,
        training_shift: float = DEFAULT_TRAINING_SHIFT,
        num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
        uncond_skip_layers: Sequence[int] | frozenset[int] = (22,),
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.resolutions = tuple((int(w), int(h)) for w, h in resolutions)
        self.patch_stride = int(patch_stride)
        self.max_steps = int(max_steps)
        self.max_text_tokens = int(max_text_tokens)
        self.uncond_skip_layers = _validate_skip_layers(
            uncond_skip_layers, len(transformer.layers)
        )

        sigmas_table, timesteps_table = build_moss_sigma_tables(
            max_steps=self.max_steps,
            shift=flow_shift,
            training_shift=training_shift,
            num_train_timesteps=num_train_timesteps,
        )
        self.register_buffer("sigmas_table", sigmas_table, persistent=True)
        self.register_buffer("timesteps_table", timesteps_table, persistent=True)
        self.register_buffer(
            "uncond_prompt_embeds", uncond_prompt_embeds.contiguous(), persistent=True
        )

        h_rows: list[torch.Tensor] = []
        w_rows: list[torch.Tensor] = []
        wh_rows: list[list[int]] = []
        for width, height in self.resolutions:
            lh = height // self.patch_stride
            lw = width // self.patch_stride
            hg, wg = torch.meshgrid(torch.arange(lh), torch.arange(lw), indexing="ij")
            h_rows.append(hg.flatten().float() - (lh - 1) / 2.0)
            w_rows.append(wg.flatten().float() - (lw - 1) / 2.0)
            wh_rows.append([width, height])
        self.patch_tokens = int(h_rows[0].numel())
        self.register_buffer(
            "h_coords_table", torch.stack(h_rows, dim=0), persistent=False
        )
        self.register_buffer(
            "w_coords_table", torch.stack(w_rows, dim=0), persistent=False
        )
        self.register_buffer(
            "res_wh", torch.tensor(wh_rows, dtype=torch.int32), persistent=False
        )
        self.register_buffer(
            "text_positions",
            torch.arange(self.max_text_tokens, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "text_f_coords",
            torch.arange(self.max_text_tokens, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "img_valid_mask",
            torch.ones((self.patch_tokens,), dtype=torch.bool),
            persistent=False,
        )

    def _select_resolution_coords(
        self,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.resolutions) == 1:
            return self.h_coords_table[0], self.w_coords_table[0]
        target = torch.stack(
            (image_width.reshape(1), image_height.reshape(1)), dim=-1
        ).to(torch.int32)
        idx = (self.res_wh == target).all(dim=-1).to(torch.int32).argmax(dim=0)
        return self.h_coords_table.index_select(0, idx).squeeze(
            0
        ), self.w_coords_table.index_select(0, idx).squeeze(0)

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        text_length: torch.Tensor,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
        step_count: int | torch.Tensor,
        guidance_scale: float | torch.Tensor = DEFAULT_GUIDANCE_SCALE,
    ) -> torch.Tensor:
        """Predict combined CFG+SLG velocity and apply one FP32 Euler denoising step."""
        device = latents.device
        step_idx = _normalize_step_index(step_index, device).clamp(
            0, self.max_steps - 1
        )
        total_idx = _normalize_step_index(step_count, device).clamp(1, self.max_steps)

        timestep = self.timesteps_table[total_idx, step_idx].reshape(1)
        sigma = self.sigmas_table[total_idx, step_idx].reshape(1, 1, 1)
        sigma_next = self.sigmas_table[total_idx, step_idx + 1].reshape(1, 1, 1)

        h_coords, w_coords = self._select_resolution_coords(image_width, image_height)
        prompt_len = int(prompt_embeds.shape[1])

        v_cond = self.transformer.forward_packed(
            latents,
            timestep,
            prompt_embeds,
            h_coords,
            w_coords,
            text_length=text_length,
            text_f_coords=self.text_f_coords[:prompt_len],
            img_valid_mask=self.img_valid_mask,
            text_positions=self.text_positions[:prompt_len],
            skip_layers=frozenset(),
        ).float()

        if isinstance(guidance_scale, (int, float)):
            if float(guidance_scale) == 1.0:
                velocity = v_cond
            else:
                v_uncond = self.transformer.forward_packed(
                    latents,
                    timestep,
                    self.uncond_prompt_embeds,
                    h_coords,
                    w_coords,
                    text_length=None,
                    text_f_coords=self.text_f_coords[
                        : int(self.uncond_prompt_embeds.shape[1])
                    ],
                    skip_layers=self.uncond_skip_layers,
                ).float()
                velocity = v_uncond + float(guidance_scale) * (v_cond - v_uncond)
        else:
            v_uncond = self.transformer.forward_packed(
                latents,
                timestep,
                self.uncond_prompt_embeds,
                h_coords,
                w_coords,
                text_length=None,
                text_f_coords=self.text_f_coords[
                    : int(self.uncond_prompt_embeds.shape[1])
                ],
                skip_layers=self.uncond_skip_layers,
            ).float()
            scale = guidance_scale.to(device=device, dtype=torch.float32).reshape(
                1, 1, 1
            )
            velocity = torch.where(
                scale == 1.0, v_cond, v_uncond + scale * (v_cond - v_uncond)
            )

        return latents.to(torch.float32) + (sigma_next - sigma) * velocity


class MOSSImageDecoder(nn.Module):
    """FP32 `AutoencoderKLFlux2` decoder with BN denormalization and 2x2 unpatchify."""

    def __init__(
        self,
        vae: AutoencoderKLFlux2,
        *,
        width: int,
        height: int,
        patch_stride: int = 16,
        latent_channels: int = 128,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.width = int(width)
        self.height = int(height)
        self.latent_h = self.height // int(patch_stride)
        self.latent_w = self.width // int(patch_stride)
        self.latent_channels = int(latent_channels)
        self.eps = float(vae.config.batch_norm_eps)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode packed `[1, H*W, 128]` latents into contiguous `uint8[1, height, width, 3]`."""
        z = (
            latents.reshape(1, self.latent_h, self.latent_w, self.latent_channels)
            .permute(0, 3, 1, 2)
            .float()
        )
        bn = self.vae.bn
        std = torch.sqrt(bn.running_var.float() + self.eps).view(1, -1, 1, 1)
        mean = bn.running_mean.float().view(1, -1, 1, 1)
        z = z * std + mean
        c = self.latent_channels // 4
        z = (
            z.reshape(1, c, 2, 2, self.latent_h, self.latent_w)
            .permute(0, 1, 4, 2, 5, 3)
            .reshape(1, c, 2 * self.latent_h, 2 * self.latent_w)
        )
        # Keep decoder weights and activations in FP32 to match OpenMOSS default decoding.
        target_dtype = next(self.vae.decoder.parameters()).dtype
        decoded = self.vae.decode(z.to(target_dtype), return_dict=False)[0].clamp(
            -1.0, 1.0
        )
        return unit_range_rgb_to_uint8_hwc(decoded, round_nearest=True)
