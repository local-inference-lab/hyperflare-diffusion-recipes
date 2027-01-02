# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe flow-matching denoising step and RGB image output utilities.

All operations index device-resident schedule tables with device tensors so
captured denoising and decoding graphs perform zero host-device synchronization.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

# Fixed 6-step sampling sigma grid distilled into MiniMax-H3-Image's PDD heads.
MINIMAX_H3_IMAGE_SAMPLE_SIGMAS: tuple[float, ...] = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)

IMAGENET_PIXEL_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_PIXEL_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def minimax_h3_image_sigmas(
    sample_sigmas: Sequence[float] = MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the float32 `(sigmas, timesteps)` pair matching `MiniMaxH3ImageSetTimestepsStep`.

    Reproduces the float32 round-trip `timesteps = float32(1 - sigma)` and
    `sigmas = cat([1 - timesteps, 0])` used by `diffusers`'s `MiniMaxH3Scheduler`.
    """
    if len(sample_sigmas) < 2 or float(sample_sigmas[-1]) != 0.0:
        raise ValueError("sample_sigmas must contain at least two values ending at 0.0")
    timesteps = torch.tensor([1.0 - float(s) for s in sample_sigmas[:-1]], dtype=torch.float32)
    sigmas = torch.cat((1.0 - timesteps, torch.zeros(1, dtype=torch.float32)))
    return sigmas, timesteps


def flow_match_shifted_sigmas(
    num_inference_steps: int,
    *,
    shift: float = 3.0,
    use_dynamic_shifting: bool = False,
    mu: float | None = None,
    base_sigmas: Sequence[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build shifted rectified-flow `(sigmas, timesteps)` matching `FlowMatchEulerDiscreteScheduler`.

    `sigmas` has shape `(num_inference_steps + 1,)` in float32 ending at `0.0`.
    `timesteps` has shape `(num_inference_steps,)` in `[0, 1]` with `t = 1 - sigma`
    (`t = 0` is pure noise, `t = 1` is clean), matching `ZImagePipeline`'s
    `(1000 - scheduler_timestep) / 1000` convention.
    """
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be a positive integer, got {num_inference_steps}")
    # Diffusers rounds the input grid to float32 before applying the shift.
    if base_sigmas is None:
        raw = torch.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps, dtype=torch.float32)
    else:
        raw = torch.tensor(list(base_sigmas), dtype=torch.float32)
        if raw.ndim != 1 or raw.numel() != num_inference_steps:
            raise ValueError(f"base_sigmas must have length {num_inference_steps}")

    if use_dynamic_shifting:
        if mu is None:
            raise ValueError("mu is required when use_dynamic_shifting is True")
        exp_mu = torch.exp(torch.tensor(float(mu), dtype=torch.float64))
        shifted = exp_mu / (exp_mu + (1.0 / raw - 1.0))
    else:
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        s = float(shift)
        shifted = s * raw / (1.0 + (s - 1.0) * raw)

    sigmas = torch.cat((shifted, torch.zeros(1, dtype=torch.float32)))
    scheduler_timesteps = shifted * 1000.0
    model_timesteps = (1000.0 - scheduler_timesteps) / 1000.0
    return sigmas, model_timesteps


def _normalize_step_index(step_index: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    if not isinstance(step_index, torch.Tensor):
        raise TypeError(f"step_index must be int or torch.Tensor, got {type(step_index).__name__}")
    if step_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"step_index tensor must be int32 or int64, got {step_index.dtype}")
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


def euler_velocity_step(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigmas: torch.Tensor,
    step_index: int | torch.Tensor,
    *,
    data_ward: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Perform one CUDA-graph-safe FP32 rectified-flow Euler update.

    With `data_ward=True` (MiniMax-H3-Image and raw Z-Image transformer output):
        `x_next = x_t.float() + (sigma - sigma_next) * v.float()`
    With `data_ward=False` (standard noise-ward flow-matching prediction):
        `x_next = x_t.float() + (sigma_next - sigma) * v.float()`

    `step_index` may be a scalar or 1-D `(batch,)` device integer tensor; indexing
    `sigmas` stays strictly on device with no host synchronization.
    """
    idx = _normalize_step_index(step_index, sigmas.device)
    sigma = sigmas.index_select(0, idx).to(device=latents.device, dtype=torch.float32)
    sigma_next = sigmas.index_select(0, idx + 1).to(device=latents.device, dtype=torch.float32)
    dt = (sigma - sigma_next) if data_ward else (sigma_next - sigma)

    if dt.numel() == 1:
        dt_view = dt.reshape(1)
    else:
        if latents.ndim < 2 or dt.numel() != latents.shape[0]:
            raise ValueError(
                f"per-row step_index length {dt.numel()} does not match latents batch {latents.shape[0]}"
            )
        dt_view = dt.reshape(latents.shape[0], *([1] * (latents.ndim - 1)))

    x_next = latents.to(torch.float32) + dt_view * velocity.to(torch.float32)
    target_dtype = latents.dtype if out_dtype is None else out_dtype
    return x_next.to(dtype=target_dtype)


class FixedSigmaSchedule(nn.Module):
    """Device-resident sigma and timestep table for fixed-schedule denoising graphs."""

    def __init__(
        self,
        sigmas: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        data_ward: bool = True,
    ) -> None:
        super().__init__()
        if sigmas.ndim != 1 or timesteps.ndim != 1 or sigmas.numel() != timesteps.numel() + 1:
            raise ValueError("sigmas must have length len(timesteps) + 1")
        sigmas_f32 = sigmas.to(torch.float32).contiguous()
        timesteps_f32 = timesteps.to(torch.float32).contiguous()
        self.num_steps = int(timesteps_f32.numel())
        self.data_ward = bool(data_ward)
        self.register_buffer("sigmas", sigmas_f32, persistent=True)
        self.register_buffer("timesteps", timesteps_f32, persistent=True)

    def timestep_at(self, step_index: int | torch.Tensor) -> torch.Tensor:
        """Select timestep values for `step_index` without host synchronization."""
        idx = _normalize_step_index(step_index, self.timesteps.device)
        return self.timesteps.index_select(0, idx)

    def sigma_pair_at(self, step_index: int | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select `(sigma, sigma_next)` pairs for `step_index` on device."""
        idx = _normalize_step_index(step_index, self.sigmas.device)
        return self.sigmas.index_select(0, idx), self.sigmas.index_select(0, idx + 1)

    def step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        step_index: int | torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Apply one FP32 Euler denoising step using the stored sigma table."""
        return euler_velocity_step(
            latents,
            velocity,
            self.sigmas,
            step_index,
            data_ward=self.data_ward,
            out_dtype=out_dtype,
        )


def _format_hwc_uint8(unit_rgb: torch.Tensor, *, truncate: bool) -> torch.Tensor:
    """Convert `[0, 1]` FP32 RGB in `(3, H, W)` or `(B, 3, H, W)` to contiguous `uint8` HWC."""
    scaled = unit_rgb * 255.0
    if not truncate:
        scaled = scaled.round()
    quantized = scaled.clamp(0.0, 255.0).to(torch.uint8)
    if quantized.ndim == 3:
        return quantized.permute(1, 2, 0).contiguous()
    return quantized.permute(0, 2, 3, 1).contiguous()


def imagenet_rgb_to_uint8_hwc(
    image: torch.Tensor,
    mean: tuple[float, float, float] | torch.Tensor = IMAGENET_PIXEL_MEAN,
    std: tuple[float, float, float] | torch.Tensor = IMAGENET_PIXEL_STD,
    *,
    truncate: bool = True,
) -> torch.Tensor:
    """Revert ImageNet RGB normalization and pack contiguous `uint8` HWC pixels on device.

    Accepts `(3, H, W)` and returns `uint8[H, W, 3]`, or accepts `(B, 3, H, W)`
    and returns `uint8[B, H, W, 3]`. `truncate=True` matches
    `MiniMaxH3ImageDecodeStep`, which quantizes to 8 bits by truncation.
    """
    if image.ndim not in (3, 4) or image.shape[-3] != 3:
        raise ValueError(f"expected image shape (3, H, W) or (B, 3, H, W), got {tuple(image.shape)}")
    rgb = image.to(torch.float32)
    if isinstance(mean, torch.Tensor) and isinstance(std, torch.Tensor):
        view_shape = (3, 1, 1) if rgb.ndim == 3 else (1, 3, 1, 1)
        unit = (rgb * std.to(device=rgb.device, dtype=torch.float32).view(view_shape)
                + mean.to(device=rgb.device, dtype=torch.float32).view(view_shape)).clamp(0.0, 1.0)
    else:
        # Scalar per-channel arithmetic avoids host-to-device tensor copies inside CUDA graphs.
        c0, c1, c2 = rgb.unbind(dim=-3)
        unit = torch.stack(
            (
                c0 * float(std[0]) + float(mean[0]),
                c1 * float(std[1]) + float(mean[1]),
                c2 * float(std[2]) + float(mean[2]),
            ),
            dim=-3,
        ).clamp(0.0, 1.0)
    return _format_hwc_uint8(unit, truncate=truncate)


def unit_range_rgb_to_uint8_hwc(
    image: torch.Tensor,
    *,
    round_nearest: bool = True,
) -> torch.Tensor:
    """Convert `[-1, 1]` VAE RGB output to contiguous `uint8` HWC pixels on device.

    Accepts `(3, H, W)` and returns `uint8[H, W, 3]`, or accepts `(B, 3, H, W)`
    and returns `uint8[B, H, W, 3]`. `round_nearest=True` matches Diffusers'
    `VaeImageProcessor.denormalize` followed by `numpy_to_pil`.
    """
    if image.ndim not in (3, 4) or image.shape[-3] != 3:
        raise ValueError(f"expected image shape (3, H, W) or (B, 3, H, W), got {tuple(image.shape)}")
    unit = (image.to(torch.float32) * 0.5 + 0.5).clamp(0.0, 1.0)
    return _format_hwc_uint8(unit, truncate=not round_nearest)


def unit_range_rgba_to_uint8_hwc(
    image: torch.Tensor,
    *,
    round_nearest: bool = True,
) -> torch.Tensor:
    """Convert `[-1, 1]` VAE RGBA output to contiguous `uint8` HWC pixels on device.

    Accepts `(4, H, W)` and returns `uint8[H, W, 4]`, or accepts `(B, 4, H, W)`
    and returns `uint8[B, H, W, 4]`.
    """
    if image.ndim not in (3, 4) or image.shape[-3] != 4:
        raise ValueError(f"expected image shape (4, H, W) or (B, 4, H, W), got {tuple(image.shape)}")
    unit = (image.to(torch.float32) * 0.5 + 0.5).clamp(0.0, 1.0)
    return _format_hwc_uint8(unit, truncate=not round_nearest)


@dataclass(frozen=True)
class UniPCBH2Tables:
    """Precomputed FP32 UniPC-BH2 lookup tables indexed by `[total_steps, step_index]`."""

    model_timesteps: torch.Tensor
    sigmas: torch.Tensor
    use_corrector: torch.Tensor
    corr_x: torch.Tensor
    corr_m2: torch.Tensor
    corr_m1: torch.Tensor
    corr_m0: torch.Tensor
    pred_x: torch.Tensor
    pred_m1: torch.Tensor
    pred_m0: torch.Tensor
