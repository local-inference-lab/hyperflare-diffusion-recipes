# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe TaylorSeer-Lite burst velocity extrapolation for diffusion recipes.

Implements finite-difference velocity Taylor extrapolation (TaylorSeer,
arXiv:2503.06923) formatted as a zero-ABI burst schedule for Flare/Helios
static `DIFFUSION_DENOISE` graphs:

- Each `DIFFUSION_DENOISE` invocation executes one full DiT velocity evaluation
  at an anchor step followed by `0 .. interval - 1` Taylor-extrapolated Euler
  micro-steps in FP32 inside the same captured graph.
- Per-request cache tensors `(taylor_f, taylor_df, taylor_d2f)` live in
  fixed-shape `STATE_ROWS` regions of `DiffusionStateArena`, requiring zero
  Helios runtime or ABI changes.
- Non-uniform Newton divided differences over the schedule coordinate (`sigma`
  or `step`) keep extrapolation exact for polynomial velocity fields up to the
  configured order across shifted sigma schedules and warmup-to-burst
  transitions.
- Setting `interval=1` disables extrapolation, allocates zero extra
  `STATE_ROWS` storage, and reduces bit-exactly to `euler_velocity_step`.
  Distilled 4-to-8-step turbo models (`qwen-image-2.1-turbo`, `z-image-turbo`,
  `cosmos3-super-t2i-4step`, `minimax-h3-image`) keep `interval=1` by default
  because steep curvature across few steps limits safe extrapolation, whereas
  28-to-35-step base and edit models (`qwen-image-2.1`, `qwen-image-edit-2509`,
  `cosmos3-super`) can opt into `interval=2..4` to cut DiT evaluations by
  2.0x-2.8x.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    euler_velocity_step,
)
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    _resolve_active_state_rows,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.parameters import (
    STATE_ROW_ALIGNMENT,
    align_up,
    estimate_diffusion_state_row_bytes,
)

TAYLOR_SEER_REGION_NAMES: tuple[str, str, str] = ("taylor_f", "taylor_df", "taylor_d2f")
SUPPORTED_COORDINATES: tuple[str, str] = ("sigma", "step")

DEFAULT_BASE_MODEL_INTERVAL = 3
DEFAULT_BASE_MODEL_ORDER = 2
DEFAULT_BASE_MODEL_WARMUP = 4
DEFAULT_BASE_MODEL_TAIL = 1

# Distilled low-step turbo checkpoints default to interval=1 (disabled) because
# high velocity curvature across 4-8 steps makes multi-step extrapolation unsafe.
TURBO_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        "qwen-image-2.1-turbo",
        "z-image-turbo",
        "cosmos3-super-t2i-4step",
        "minimax-h3-image",
        "flux-schnell",
    }
)

# Multi-step base/edit checkpoints suited for opt-in burst extrapolation.
BASE_MODEL_ALIASES: frozenset[str] = frozenset(
    {
        "qwen-image-2.1",
        "qwen-image-edit-2509",
        "cosmos3-super",
    }
)


def _require_strict_int(value: object, *, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class TaylorSeerConfig:
    """Configuration for TaylorSeer-Lite burst velocity extrapolation.

    `interval=1` disables extrapolation and produces bit-exact FlowMatch Euler
    updates with zero additional `STATE_ROWS` storage.
    """

    num_steps: int
    interval: int = 1
    order: int = 2
    warmup_steps: int = DEFAULT_BASE_MODEL_WARMUP
    tail_steps: int = DEFAULT_BASE_MODEL_TAIL
    coordinate: str = "sigma"

    def __post_init__(self) -> None:
        num_steps = _require_strict_int(self.num_steps, name="num_steps")
        interval = _require_strict_int(self.interval, name="interval")
        order = _require_strict_int(self.order, name="order")
        warmup_steps = _require_strict_int(self.warmup_steps, name="warmup_steps")
        tail_steps = _require_strict_int(self.tail_steps, name="tail_steps")

        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if interval < 1:
            raise ValueError(f"interval must be >= 1, got {interval}")
        if order not in (0, 1, 2):
            raise ValueError(f"order must be 0, 1, or 2, got {order}")
        if warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}")
        if tail_steps < 0:
            raise ValueError(f"tail_steps must be >= 0, got {tail_steps}")
        if self.coordinate not in SUPPORTED_COORDINATES:
            raise ValueError(
                f"coordinate must be one of {SUPPORTED_COORDINATES}, got {self.coordinate!r}"
            )
        if interval > 1 and order >= 2 and warmup_steps < 3 and num_steps >= 3:
            raise ValueError(
                "order=2 with interval > 1 requires warmup_steps >= 3 so two divided "
                f"differences are populated before the first burst, got warmup_steps={warmup_steps}"
            )
        if interval > 1 and order == 1 and warmup_steps < 2 and num_steps >= 2:
            raise ValueError(
                "order=1 with interval > 1 requires warmup_steps >= 2 so the first "
                f"divided difference is populated before the first burst, got warmup_steps={warmup_steps}"
            )

    @property
    def enabled(self) -> bool:
        """Return True when multi-step burst extrapolation is active."""
        return self.interval > 1

    @property
    def cache_region_names(self) -> tuple[str, ...]:
        """Return the `STATE_ROWS` region names required for this configuration."""
        if not self.enabled:
            return ()
        return TAYLOR_SEER_REGION_NAMES[: self.order + 1]

    @classmethod
    def disabled(cls, num_steps: int) -> TaylorSeerConfig:
        """Build an inactive (`interval=1`) configuration with zero extra state."""
        return cls(
            num_steps=num_steps, interval=1, order=2, warmup_steps=1, tail_steps=0
        )

    @classmethod
    def for_base_model(
        cls,
        num_steps: int,
        *,
        interval: int = DEFAULT_BASE_MODEL_INTERVAL,
        order: int = DEFAULT_BASE_MODEL_ORDER,
        warmup_steps: int = DEFAULT_BASE_MODEL_WARMUP,
        tail_steps: int = DEFAULT_BASE_MODEL_TAIL,
        coordinate: str = "sigma",
    ) -> TaylorSeerConfig:
        """Build an opt-in burst configuration for 28-to-35-step base diffusion models."""
        return cls(
            num_steps=num_steps,
            interval=interval,
            order=order,
            warmup_steps=warmup_steps,
            tail_steps=tail_steps,
            coordinate=coordinate,
        )


def recommended_taylor_seer_config(
    model_alias: str,
    num_steps: int,
    *,
    interval: int | None = None,
    order: int = DEFAULT_BASE_MODEL_ORDER,
    warmup_steps: int = DEFAULT_BASE_MODEL_WARMUP,
    tail_steps: int = DEFAULT_BASE_MODEL_TAIL,
    coordinate: str = "sigma",
) -> TaylorSeerConfig:
    """Return a validated TaylorSeerConfig respecting turbo vs base-model defaults.

    Distilled 4-to-8-step turbo aliases default to `interval=1` (disabled) when
    `interval` is omitted. Multi-step base aliases default to `interval=3` when
    `num_steps >= 16` and `interval` is omitted. An explicit `interval` overrides
    the default for any alias.
    """
    alias = model_alias.strip().lower()
    if interval is None:
        if alias in TURBO_MODEL_ALIASES or num_steps < 16:
            return TaylorSeerConfig.disabled(num_steps)
        if alias in BASE_MODEL_ALIASES:
            return TaylorSeerConfig.for_base_model(
                num_steps,
                interval=DEFAULT_BASE_MODEL_INTERVAL,
                order=order,
                warmup_steps=warmup_steps,
                tail_steps=tail_steps,
                coordinate=coordinate,
            )
        return TaylorSeerConfig.disabled(num_steps)
    if interval == 1:
        return TaylorSeerConfig.disabled(num_steps)
    return TaylorSeerConfig(
        num_steps=num_steps,
        interval=interval,
        order=order,
        warmup_steps=warmup_steps,
        tail_steps=tail_steps,
        coordinate=coordinate,
    )


@dataclass(frozen=True)
class TaylorSeerBurstPlan:
    """Static partition of `num_steps` underlying solver steps into `num_bursts` calls."""

    config: TaylorSeerConfig
    anchor_steps: tuple[int, ...]
    burst_lengths: tuple[int, ...]

    @property
    def num_steps(self) -> int:
        return self.config.num_steps

    @property
    def num_bursts(self) -> int:
        return len(self.anchor_steps)

    @property
    def max_burst_length(self) -> int:
        return max(self.burst_lengths)

    @property
    def step_reduction_ratio(self) -> float:
        """Ratio of underlying solver steps to full DiT evaluations (`num_steps / num_bursts`)."""
        return float(self.num_steps) / float(self.num_bursts)

    def state_region_specs(
        self,
        latent_shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
        """Return typed `(name, shape, dtype)` tuples for `DiffusionStateLayout`."""
        shape = tuple(latent_shape)
        return tuple((name, shape, dtype) for name in self.config.cache_region_names)

    def state_region_specs_meta(
        self,
        latent_shape: tuple[int, ...],
        *,
        dtype_name: str = "float32",
    ) -> tuple[tuple[str, tuple[int, ...], str], ...]:
        """Return pure-Python metadata tuples for `estimate_diffusion_state_row_bytes`."""
        shape = tuple(latent_shape)
        return tuple(
            (name, shape, dtype_name) for name in self.config.cache_region_names
        )


def plan_taylor_seer_bursts(config: TaylorSeerConfig) -> TaylorSeerBurstPlan:
    """Partition `0 .. config.num_steps - 1` into warmup, burst, and tail calls.

    - Warmup prefix (`0 .. min(warmup_steps, num_steps) - 1`): one solver step
      per call so the Taylor cache populates from exact DiT evaluations.
    - Burst interior: chunks of up to `interval` solver steps per call (one full
      DiT evaluation at the chunk anchor plus `length - 1` extrapolated Euler
      micro-steps).
    - Tail suffix (final `tail_steps` steps): one solver step per call so final
      high-frequency refinement uses exact DiT evaluations.
    """
    n = config.num_steps
    if not config.enabled:
        return TaylorSeerBurstPlan(
            config=config,
            anchor_steps=tuple(range(n)),
            burst_lengths=(1,) * n,
        )

    warmup_end = min(config.warmup_steps, n)
    tail_start = max(warmup_end, n - config.tail_steps)

    anchors: list[int] = []
    lengths: list[int] = []

    for step in range(warmup_end):
        anchors.append(step)
        lengths.append(1)

    pos = warmup_end
    while pos < tail_start:
        span = min(config.interval, tail_start - pos)
        anchors.append(pos)
        lengths.append(span)
        pos += span

    for step in range(tail_start, n):
        anchors.append(step)
        lengths.append(1)

    return TaylorSeerBurstPlan(
        config=config,
        anchor_steps=tuple(anchors),
        burst_lengths=tuple(lengths),
    )


def estimate_taylor_seer_state_row_bytes(
    *,
    prompt_shape: tuple[int, ...],
    latent_shape: tuple[int, ...],
    config: TaylorSeerConfig,
    prompt_dtype: str = "bfloat16",
    latent_dtype: str = "float32",
    cache_dtype: str = "float32",
    extra_regions: tuple[tuple[str, tuple[int, ...], str], ...] = (),
) -> int:
    """Compute exact 256-byte-aligned `STATE_ROWS` stride including TaylorSeer cache regions."""
    plan = plan_taylor_seer_bursts(config)
    combined_extra = tuple(extra_regions) + plan.state_region_specs_meta(
        latent_shape, dtype_name=cache_dtype
    )
    return estimate_diffusion_state_row_bytes(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=prompt_dtype,
        latent_dtype=latent_dtype,
        extra_regions=combined_extra,
    )


def estimate_taylor_seer_extra_bytes(
    latent_shape: tuple[int, ...],
    config: TaylorSeerConfig,
    *,
    dtype_bytes: int = 4,
) -> int:
    """Return incremental 256-byte-aligned per-slot `STATE_ROWS` bytes added by TaylorSeer."""
    if not config.enabled:
        return 0
    region_elements = 1
    for dim in latent_shape:
        if type(dim) is not int or dim <= 0:
            raise ValueError(
                f"latent_shape dimensions must be positive ints, got {latent_shape!r}"
            )
        region_elements *= dim
    per_region = align_up(region_elements * dtype_bytes, STATE_ROW_ALIGNMENT)
    return per_region * len(config.cache_region_names)


def _normalize_burst_index(
    burst_index: int | torch.Tensor, device: torch.device
) -> torch.Tensor:
    if isinstance(burst_index, int):
        return torch.full((1,), burst_index, dtype=torch.int64, device=device)
    if not isinstance(burst_index, torch.Tensor):
        raise TypeError(
            f"burst_index must be int or torch.Tensor, got {type(burst_index).__name__}"
        )
    if burst_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"burst_index tensor must be int32 or int64, got {burst_index.dtype}"
        )
    return burst_index.to(device=device, dtype=torch.int64).reshape(-1)


def _broadcast_param(param: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if param.numel() == 1:
        return param.reshape(1)
    if target.ndim < 2 or param.numel() != target.shape[0]:
        raise ValueError(
            f"per-row burst_index length {param.numel()} does not match batch {target.shape[0]}"
        )
    return param.reshape(target.shape[0], *([1] * (target.ndim - 1)))


class TaylorSeerBurstStepper(nn.Module):
    """CUDA-graph-safe Newton divided-difference TaylorSeer burst Euler stepper.

    Precomputes all anchor indices, divided-difference reciprocals, micro-step
    extrapolation coefficients, and collapsed burst Euler weights into
    device-resident buffers. Forward execution performs zero host-device
    synchronizations and indexes strictly with device tensors.
    """

    def __init__(
        self,
        schedule: FixedSigmaSchedule,
        config: TaylorSeerConfig,
    ) -> None:
        super().__init__()
        if not isinstance(schedule, FixedSigmaSchedule):
            raise TypeError(
                f"schedule must be FixedSigmaSchedule, got {type(schedule).__name__}"
            )
        if schedule.num_steps != config.num_steps:
            raise ValueError(
                f"schedule.num_steps ({schedule.num_steps}) must match "
                f"config.num_steps ({config.num_steps})"
            )

        self.schedule = schedule
        self.config = config
        self.plan = plan_taylor_seer_bursts(config)
        self.num_bursts = self.plan.num_bursts
        self.interval = config.interval
        self.order = config.order

        sigmas_f64 = schedule.sigmas.detach().to(device="cpu", dtype=torch.float64)
        timesteps_f32 = schedule.timesteps.detach().to(
            device="cpu", dtype=torch.float32
        )

        if config.coordinate == "sigma":
            coords_f64 = sigmas_f64[:-1]
        else:
            coords_f64 = torch.arange(config.num_steps, dtype=torch.float64)

        m = self.plan.num_bursts
        stride = config.interval

        anchor_steps = torch.tensor(self.plan.anchor_steps, dtype=torch.int64)
        anchor_timesteps = timesteps_f32.index_select(0, anchor_steps)

        inv_h1 = torch.zeros((m,), dtype=torch.float64)
        inv_h12 = torch.zeros((m,), dtype=torch.float64)
        has_d1 = torch.zeros((m,), dtype=torch.bool)
        has_d2 = torch.zeros((m,), dtype=torch.bool)

        micro_step_indices = torch.zeros((m, stride), dtype=torch.int64)
        micro_dt = torch.zeros((m, stride), dtype=torch.float64)
        micro_c1 = torch.zeros((m, stride), dtype=torch.float64)
        micro_c2 = torch.zeros((m, stride), dtype=torch.float64)

        w_f = torch.zeros((m,), dtype=torch.float64)
        w_df = torch.zeros((m,), dtype=torch.float64)
        w_d2f = torch.zeros((m,), dtype=torch.float64)

        for b_idx, (start, length) in enumerate(
            zip(self.plan.anchor_steps, self.plan.burst_lengths, strict=True)
        ):
            u0 = float(coords_f64[start].item())
            u1 = (
                float(coords_f64[self.plan.anchor_steps[b_idx - 1]].item())
                if b_idx >= 1
                else u0
            )
            u2 = (
                float(coords_f64[self.plan.anchor_steps[b_idx - 2]].item())
                if b_idx >= 2
                else u1
            )

            if b_idx >= 1 and config.order >= 1:
                h1 = u0 - u1
                if abs(h1) == 0.0:
                    raise ValueError(
                        f"degenerate schedule coordinate spacing at burst {b_idx} (anchor {start})"
                    )
                inv_h1[b_idx] = 1.0 / h1
                has_d1[b_idx] = True

            if b_idx >= 2 and config.order >= 2:
                h12 = u0 - u2
                if abs(h12) == 0.0:
                    raise ValueError(
                        f"degenerate two-step schedule spacing at burst {b_idx} (anchor {start})"
                    )
                inv_h12[b_idx] = 1.0 / h12
                has_d2[b_idx] = True

            for j in range(stride):
                if j < length:
                    step_s = start + j
                    micro_step_indices[b_idx, j] = step_s
                    s_cur = float(sigmas_f64[step_s].item())
                    s_nxt = float(sigmas_f64[step_s + 1].item())
                    dt = (s_cur - s_nxt) if schedule.data_ward else (s_nxt - s_cur)
                    u_j = float(coords_f64[step_s].item())
                    c1 = (u_j - u0) if bool(has_d1[b_idx].item()) else 0.0
                    c2 = (
                        ((u_j - u0) * (u_j - u1)) if bool(has_d2[b_idx].item()) else 0.0
                    )
                    micro_dt[b_idx, j] = dt
                    micro_c1[b_idx, j] = c1
                    micro_c2[b_idx, j] = c2
                    w_f[b_idx] += dt
                    w_df[b_idx] += dt * c1
                    w_d2f[b_idx] += dt * c2
                else:
                    micro_step_indices[b_idx, j] = start + length - 1

        target_device = schedule.sigmas.device
        self.register_buffer(
            "anchor_step_indices", anchor_steps.to(target_device), persistent=True
        )
        self.register_buffer(
            "anchor_timesteps", anchor_timesteps.to(target_device), persistent=True
        )
        self.register_buffer(
            "inv_h1",
            inv_h1.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "inv_h12",
            inv_h12.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("has_d1", has_d1.to(target_device), persistent=True)
        self.register_buffer("has_d2", has_d2.to(target_device), persistent=True)
        self.register_buffer(
            "micro_step_indices", micro_step_indices.to(target_device), persistent=True
        )
        self.register_buffer(
            "micro_dt",
            micro_dt.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "micro_c1",
            micro_c1.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "micro_c2",
            micro_c2.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "w_f", w_f.to(device=target_device, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "w_df", w_df.to(device=target_device, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "w_d2f",
            w_d2f.to(device=target_device, dtype=torch.float32),
            persistent=True,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return integer and boolean schedule buffers for `CoreStorage` numeric tagging."""
        return (
            self.anchor_step_indices,
            self.has_d1,
            self.has_d2,
            self.micro_step_indices,
        )

    def anchor_step_at(self, burst_index: int | torch.Tensor) -> torch.Tensor:
        """Select underlying solver step index for `burst_index` on device."""
        idx = _normalize_burst_index(burst_index, self.anchor_step_indices.device)
        return self.anchor_step_indices.index_select(0, idx)

    def anchor_timestep_at(self, burst_index: int | torch.Tensor) -> torch.Tensor:
        """Select model timestep for `burst_index` on device without host sync."""
        idx = _normalize_burst_index(burst_index, self.anchor_timesteps.device)
        return self.anchor_timesteps.index_select(0, idx)

    def extrapolate_velocity(
        self,
        f0: torch.Tensor,
        df: torch.Tensor,
        d2f: torch.Tensor,
        burst_index: int | torch.Tensor,
        offset: int,
    ) -> torch.Tensor:
        """Evaluate the Newton-Taylor extrapolated FP32 velocity at micro-step `offset`."""
        if type(offset) is not int or not 0 <= offset < self.interval:
            raise ValueError(
                f"offset must be in [0, {self.interval - 1}], got {offset!r}"
            )
        idx = _normalize_burst_index(burst_index, self.micro_c1.device)
        c1 = _broadcast_param(self.micro_c1[:, offset].index_select(0, idx), f0).to(
            device=f0.device, dtype=torch.float32
        )
        c2 = _broadcast_param(self.micro_c2[:, offset].index_select(0, idx), f0).to(
            device=f0.device, dtype=torch.float32
        )
        out = f0.to(torch.float32)
        if self.order >= 1:
            out = out + c1 * df.to(torch.float32)
        if self.order >= 2:
            out = out + c2 * d2f.to(torch.float32)
        return out

    def _update_cache(
        self,
        velocity_f32: torch.Tensor,
        idx: torch.Tensor,
        prev_f: torch.Tensor | None,
        prev_df: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(velocity_f32)
        is_first = _broadcast_param(idx == 0, velocity_f32).to(
            device=velocity_f32.device
        )

        if self.order == 0:
            return velocity_f32, zeros, zeros

        prior_f = (
            zeros
            if prev_f is None
            else torch.where(is_first, zeros, prev_f.to(torch.float32))
        )
        inv_h1 = _broadcast_param(self.inv_h1.index_select(0, idx), velocity_f32).to(
            device=velocity_f32.device, dtype=torch.float32
        )
        d1_active = _broadcast_param(self.has_d1.index_select(0, idx), velocity_f32).to(
            device=velocity_f32.device
        )
        new_df = torch.where(d1_active, (velocity_f32 - prior_f) * inv_h1, zeros)

        if self.order == 1:
            return velocity_f32, new_df, zeros

        prior_df = (
            zeros
            if prev_df is None
            else torch.where(is_first, zeros, prev_df.to(torch.float32))
        )
        inv_h12 = _broadcast_param(self.inv_h12.index_select(0, idx), velocity_f32).to(
            device=velocity_f32.device, dtype=torch.float32
        )
        d2_active = _broadcast_param(self.has_d2.index_select(0, idx), velocity_f32).to(
            device=velocity_f32.device
        )
        new_d2f = torch.where(d2_active, (new_df - prior_df) * inv_h12, zeros)
        return velocity_f32, new_df, new_d2f

    def step_burst(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        burst_index: int | torch.Tensor,
        *,
        taylor_f: torch.Tensor | None = None,
        taylor_df: torch.Tensor | None = None,
        taylor_d2f: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        fused_micro_steps: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one burst (anchor Euler step + `0..interval-1` Taylor micro-steps).

        Returns `(next_latents, new_f, new_df, new_d2f)`. When `interval == 1`,
        `next_latents` is computed directly via `euler_velocity_step` so output
        is bit-exact with `FixedSigmaSchedule.step`.
        """
        del taylor_d2f  # Previous 2nd derivative is never needed to form the new divided differences.
        target_dtype = latents.dtype if out_dtype is None else out_dtype
        vel_f32 = velocity.to(torch.float32)

        if not self.config.enabled:
            next_latents = euler_velocity_step(
                latents,
                velocity,
                self.schedule.sigmas,
                burst_index,
                data_ward=self.schedule.data_ward,
                out_dtype=target_dtype,
            )
            zeros = torch.zeros_like(vel_f32)
            return next_latents, vel_f32, zeros, zeros

        idx = _normalize_burst_index(burst_index, self.w_f.device)
        new_f, new_df, new_d2f = self._update_cache(vel_f32, idx, taylor_f, taylor_df)

        x = latents.to(torch.float32)
        if fused_micro_steps:
            wf = _broadcast_param(self.w_f.index_select(0, idx), x).to(
                device=x.device, dtype=torch.float32
            )
            x = x + wf * new_f
            if self.order >= 1:
                wdf = _broadcast_param(self.w_df.index_select(0, idx), x).to(
                    device=x.device, dtype=torch.float32
                )
                x = x + wdf * new_df
            if self.order >= 2:
                wd2f = _broadcast_param(self.w_d2f.index_select(0, idx), x).to(
                    device=x.device, dtype=torch.float32
                )
                x = x + wd2f * new_d2f
        else:
            for offset in range(self.interval):
                dt = _broadcast_param(
                    self.micro_dt[:, offset].index_select(0, idx), x
                ).to(device=x.device, dtype=torch.float32)
                v_j = self.extrapolate_velocity(new_f, new_df, new_d2f, idx, offset)
                x = x + dt * v_j

        return x.to(dtype=target_dtype), new_f, new_df, new_d2f

    def step_burst_into(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        burst_index: int | torch.Tensor,
        *,
        out_latents: torch.Tensor,
        out_f: torch.Tensor,
        out_df: torch.Tensor,
        out_d2f: torch.Tensor,
        taylor_f: torch.Tensor | None = None,
        taylor_df: torch.Tensor | None = None,
        fused_micro_steps: bool = True,
    ) -> None:
        """Write burst update results directly into pre-allocated static buffers."""
        next_latents, new_f, new_df, new_d2f = self.step_burst(
            latents,
            velocity,
            burst_index,
            taylor_f=taylor_f,
            taylor_df=taylor_df,
            out_dtype=out_latents.dtype,
            fused_micro_steps=fused_micro_steps,
        )
        out_latents.copy_(next_latents)
        out_f.copy_(new_f.to(dtype=out_f.dtype))
        out_df.copy_(new_df.to(dtype=out_df.dtype))
        out_d2f.copy_(new_d2f.to(dtype=out_d2f.dtype))


class TaylorSeerBurstDenoiseForward(nn.Module):
    """Zero-ABI `DIFFUSION_DENOISE` graph callable using `TaylorSeerBurstStepper`.

    Wraps a velocity-predicting denoiser (`predict_velocity(latents,
    prompt_embeds, anchor_step_index, text_length=..., image_width=...,
    image_height=...)`) and stores `(taylor_f, taylor_df, taylor_d2f)` in
    fixed-shape `STATE_ROWS` regions of `DiffusionStateArena`. Pre-allocates all
    gather and scratch buffers as non-persistent module buffers so captured
    replays perform zero dynamic tensor allocations and zero host-device sync.
    """

    def __init__(
        self,
        velocity_predictor: Callable[..., torch.Tensor],
        stepper: TaylorSeerBurstStepper,
        buffers: DiffusionExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
        cache_dtype: torch.dtype = torch.float32,
        fused_micro_steps: bool = True,
    ) -> None:
        super().__init__()
        self.velocity_predictor = velocity_predictor
        self.stepper = stepper
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        self.cache_dtype = cache_dtype
        self.fused_micro_steps = bool(fused_micro_steps)

        if stepper.config.enabled:
            for region_name in stepper.config.cache_region_names:
                reg = buffers.arena.layout.region(region_name)
                expected_shape = (self.patch_tokens, self.patch_dim)
                if reg.shape != expected_shape:
                    raise ValueError(
                        f"STATE_ROWS region {region_name!r} shape {reg.shape} must match "
                        f"latent shape {expected_shape}"
                    )

        target_fn = (
            velocity_predictor.forward
            if isinstance(velocity_predictor, nn.Module)
            else velocity_predictor
        )
        params = inspect.signature(target_fn).parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        self._accepts_seed = "seed" in params or has_var_kw
        self._accepts_timestep = "timestep" in params or has_var_kw

        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise(
            (1, self.patch_tokens, self.patch_dim), dtype=torch.float32
        ).to(device)
        self.register_buffer(
            "row_indices",
            torch.arange(1, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "slot_indices",
            torch.arange(buffers.slots, dtype=torch.int64, device=device),
            persistent=False,
        )

        # Static gather and scratch buffers keep CUDA-graph replay allocation-free.
        self.register_buffer(
            "_buf_prompt_embeds",
            torch.empty((1, *self.prompt_shape), dtype=prompt_dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_buf_text_length",
            torch.empty((1, 1), dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_buf_stored_latents",
            torch.empty(
                (1, self.patch_tokens, self.patch_dim),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_buf_next_latents",
            torch.empty(
                (1, self.patch_tokens, self.patch_dim),
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        if stepper.config.enabled:
            self.register_buffer(
                "_buf_prev_f",
                torch.zeros(
                    (1, self.patch_tokens, self.patch_dim),
                    dtype=cache_dtype,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_prev_df",
                torch.zeros(
                    (1, self.patch_tokens, self.patch_dim),
                    dtype=cache_dtype,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_next_f",
                torch.zeros(
                    (1, self.patch_tokens, self.patch_dim),
                    dtype=cache_dtype,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_next_df",
                torch.zeros(
                    (1, self.patch_tokens, self.patch_dim),
                    dtype=cache_dtype,
                    device=device,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_buf_next_d2f",
                torch.zeros(
                    (1, self.patch_tokens, self.patch_dim),
                    dtype=cache_dtype,
                    device=device,
                ),
                persistent=False,
            )
        else:
            self._buf_prev_f = None
            self._buf_prev_df = None
            self._buf_next_f = None
            self._buf_next_df = None
            self._buf_next_d2f = None

    def forward(self) -> None:
        arena = self.exec_buffers.arena
        state_rows, safe_state_rows, active_i32 = _resolve_active_state_rows(
            self.exec_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        arena.gather_region("prompt_embeds", safe_state_rows, self._buf_prompt_embeds)
        arena.gather_region("text_length", safe_state_rows, self._buf_text_length)
        arena.gather_region("latents", safe_state_rows, self._buf_stored_latents)

        regions = self.stepper.config.cache_region_names
        if "taylor_f" in regions and self._buf_prev_f is not None:
            arena.gather_region("taylor_f", safe_state_rows, self._buf_prev_f)
        if "taylor_df" in regions and self._buf_prev_df is not None:
            arena.gather_region("taylor_df", safe_state_rows, self._buf_prev_df)

        raw_burst_index = self.exec_buffers.diffusion_step_index[:1]
        # Clamp before device table lookups so inactive rows with sentinel indices stay in-bounds.
        safe_burst_index = raw_burst_index.clamp(0, self.stepper.num_bursts - 1)
        seed = self.exec_buffers.sampling_seed[:1]
        initial_noise = self.noise(seed)
        is_first_burst = (safe_burst_index == 0).view(1, 1, 1)
        current_latents = torch.where(
            is_first_burst, initial_noise, self._buf_stored_latents
        )

        anchor_step = self.stepper.anchor_step_at(safe_burst_index).to(torch.int32)
        pred_kwargs: dict[str, Any] = {
            "text_length": self._buf_text_length.reshape(1),
            "image_width": self.exec_buffers.image_width[:1],
            "image_height": self.exec_buffers.image_height[:1],
        }
        if self._accepts_seed:
            pred_kwargs["seed"] = seed
        if self._accepts_timestep:
            pred_kwargs["timestep"] = self.stepper.anchor_timestep_at(safe_burst_index)

        velocity = self.velocity_predictor(
            current_latents,
            self._buf_prompt_embeds,
            anchor_step,
            **pred_kwargs,
        )

        if self.stepper.config.enabled:
            assert self._buf_next_f is not None
            assert self._buf_next_df is not None
            assert self._buf_next_d2f is not None
            self.stepper.step_burst_into(
                current_latents,
                velocity,
                safe_burst_index,
                out_latents=self._buf_next_latents,
                out_f=self._buf_next_f,
                out_df=self._buf_next_df,
                out_d2f=self._buf_next_d2f,
                taylor_f=self._buf_prev_f if "taylor_f" in regions else None,
                taylor_df=self._buf_prev_df if "taylor_df" in regions else None,
                fused_micro_steps=self.fused_micro_steps,
            )
        else:
            next_latents, _, _, _ = self.stepper.step_burst(
                current_latents,
                velocity,
                safe_burst_index,
                out_dtype=self._buf_next_latents.dtype,
            )
            self._buf_next_latents.copy_(next_latents)

        next_burst = (raw_burst_index + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region(
            "latents", self._buf_next_latents, state_rows, active_i32, allow_zero=False
        )
        arena.scatter_region(
            "step_index", next_burst, state_rows, active_i32, allow_zero=False
        )
        if "taylor_f" in regions and self._buf_next_f is not None:
            arena.scatter_region(
                "taylor_f", self._buf_next_f, state_rows, active_i32, allow_zero=False
            )
        if "taylor_df" in regions and self._buf_next_df is not None:
            arena.scatter_region(
                "taylor_df", self._buf_next_df, state_rows, active_i32, allow_zero=False
            )
        if "taylor_d2f" in regions and self._buf_next_d2f is not None:
            arena.scatter_region(
                "taylor_d2f",
                self._buf_next_d2f,
                state_rows,
                active_i32,
                allow_zero=False,
            )

        progress_steps = next_burst.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


__all__ = [
    "BASE_MODEL_ALIASES",
    "DEFAULT_BASE_MODEL_INTERVAL",
    "DEFAULT_BASE_MODEL_ORDER",
    "DEFAULT_BASE_MODEL_TAIL",
    "DEFAULT_BASE_MODEL_WARMUP",
    "SUPPORTED_COORDINATES",
    "TAYLOR_SEER_REGION_NAMES",
    "TURBO_MODEL_ALIASES",
    "TaylorSeerBurstDenoiseForward",
    "TaylorSeerBurstPlan",
    "TaylorSeerBurstStepper",
    "TaylorSeerConfig",
    "estimate_taylor_seer_extra_bytes",
    "estimate_taylor_seer_state_row_bytes",
    "plan_taylor_seer_bursts",
    "recommended_taylor_seer_config",
]
