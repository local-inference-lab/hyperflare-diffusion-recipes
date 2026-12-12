# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA-graph tests for TaylorSeer-Lite burst velocity extrapolation."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    flow_match_shifted_sigmas,
)
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    register_module_numeric_buffers,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.components.taylor_seer import (
    BASE_MODEL_ALIASES,
    TAYLOR_SEER_REGION_NAMES,
    TURBO_MODEL_ALIASES,
    TaylorSeerBurstDenoiseForward,
    TaylorSeerBurstStepper,
    TaylorSeerConfig,
    estimate_taylor_seer_extra_bytes,
    estimate_taylor_seer_state_row_bytes,
    plan_taylor_seer_bursts,
    recommended_taylor_seer_config,
)


def _make_schedule(
    num_steps: int,
    *,
    shift: float = 3.0,
    use_dynamic_shifting: bool = False,
    mu: float | None = None,
    data_ward: bool = True,
) -> FixedSigmaSchedule:
    sigmas, timesteps = flow_match_shifted_sigmas(
        num_steps,
        shift=shift,
        use_dynamic_shifting=use_dynamic_shifting,
        mu=mu,
    )
    return FixedSigmaSchedule(sigmas, timesteps, data_ward=data_ward)


def _run_euler_reference(
    x0: torch.Tensor,
    schedule: FixedSigmaSchedule,
    velocity_at_step,
) -> torch.Tensor:
    x = x0.clone()
    for step_idx in range(schedule.num_steps):
        v = velocity_at_step(step_idx, x)
        x = schedule.step(x, v, step_idx, out_dtype=torch.float32)
    return x


def _run_taylor_trajectory(
    x0: torch.Tensor,
    stepper: TaylorSeerBurstStepper,
    velocity_at_step,
    *,
    fused_micro_steps: bool = True,
) -> tuple[torch.Tensor, int]:
    x = x0.clone()
    f_cache: torch.Tensor | None = None
    df_cache: torch.Tensor | None = None
    d2f_cache: torch.Tensor | None = None
    eval_count = 0
    for b_idx in range(stepper.num_bursts):
        anchor_step = int(stepper.anchor_step_at(b_idx).item())
        v = velocity_at_step(anchor_step, x)
        eval_count += 1
        x, f_cache, df_cache, d2f_cache = stepper.step_burst(
            x,
            v,
            torch.tensor([b_idx], dtype=torch.int32),
            taylor_f=f_cache,
            taylor_df=df_cache,
            taylor_d2f=d2f_cache,
            out_dtype=torch.float32,
            fused_micro_steps=fused_micro_steps,
        )
    return x, eval_count


def test_config_validation_and_turbo_vs_base_defaults():
    with pytest.raises(TypeError, match="num_steps"):
        TaylorSeerConfig(num_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_steps"):
        TaylorSeerConfig(num_steps=0)
    with pytest.raises(ValueError, match="interval"):
        TaylorSeerConfig(num_steps=28, interval=0)
    with pytest.raises(ValueError, match="order"):
        TaylorSeerConfig(num_steps=28, interval=3, order=3)
    with pytest.raises(ValueError, match="warmup_steps"):
        TaylorSeerConfig(num_steps=28, interval=3, order=2, warmup_steps=2)
    with pytest.raises(ValueError, match="warmup_steps"):
        TaylorSeerConfig(num_steps=28, interval=3, order=1, warmup_steps=1)
    with pytest.raises(ValueError, match="tail_steps"):
        TaylorSeerConfig(num_steps=28, interval=3, tail_steps=-1)
    with pytest.raises(ValueError, match="coordinate"):
        TaylorSeerConfig(num_steps=28, interval=3, coordinate="logsnr")

    # Distilled 4-8 step turbo models keep interval=1 by default.
    for turbo in TURBO_MODEL_ALIASES:
        cfg = recommended_taylor_seer_config(turbo, num_steps=8)
        assert cfg.interval == 1
        assert cfg.enabled is False
        assert cfg.cache_region_names == ()

    # Multi-step base models opt into interval=3 by default when >= 16 steps.
    for base in BASE_MODEL_ALIASES:
        cfg = recommended_taylor_seer_config(base, num_steps=28)
        assert cfg.enabled is True
        assert cfg.interval == 3
        assert cfg.order == 2
        assert cfg.cache_region_names == TAYLOR_SEER_REGION_NAMES


def test_burst_plan_partitions_28_and_35_step_base_models():
    cfg_28_i3 = TaylorSeerConfig.for_base_model(
        28, interval=3, order=2, warmup_steps=4, tail_steps=1
    )
    plan_28_i3 = plan_taylor_seer_bursts(cfg_28_i3)
    assert sum(plan_28_i3.burst_lengths) == 28
    assert plan_28_i3.num_bursts == 13  # 4 warmup + ceil(23/3)=8 bursts + 1 tail
    assert plan_28_i3.burst_lengths[:4] == (1, 1, 1, 1)
    assert plan_28_i3.burst_lengths[-1] == 1
    assert plan_28_i3.step_reduction_ratio == pytest.approx(28.0 / 13.0)

    cfg_28_i4 = TaylorSeerConfig.for_base_model(
        28, interval=4, order=2, warmup_steps=4, tail_steps=1
    )
    plan_28_i4 = plan_taylor_seer_bursts(cfg_28_i4)
    assert sum(plan_28_i4.burst_lengths) == 28
    assert plan_28_i4.num_bursts == 11  # 4 warmup + ceil(23/4)=6 bursts + 1 tail
    assert plan_28_i4.step_reduction_ratio == pytest.approx(28.0 / 11.0)

    cfg_35_i3 = TaylorSeerConfig.for_base_model(
        35, interval=3, order=2, warmup_steps=4, tail_steps=1
    )
    plan_35_i3 = plan_taylor_seer_bursts(cfg_35_i3)
    assert sum(plan_35_i3.burst_lengths) == 35
    assert plan_35_i3.num_bursts == 15  # 4 warmup + 10*3 bursts + 1 tail
    assert plan_35_i3.step_reduction_ratio == pytest.approx(35.0 / 15.0)


@pytest.mark.parametrize("coordinate", ["sigma", "step"])
@pytest.mark.parametrize("data_ward", [True, False])
@pytest.mark.parametrize("order", [0, 1, 2])
def test_polynomial_velocity_exactness_on_nonuniform_shifted_schedule(
    coordinate: str,
    data_ward: bool,
    order: int,
):
    """Order-k TaylorSeer-Lite must be exact on degree-k polynomial velocity fields.

    Verified on a non-uniform shifted rectified-flow schedule (shift=3.0) across
    warmup-to-burst spacing transitions (`dt=1` -> `dt=3` -> `dt=1`).
    """
    num_steps = 28
    schedule = _make_schedule(num_steps, shift=3.0, data_ward=data_ward)
    cfg = TaylorSeerConfig(
        num_steps=num_steps,
        interval=3,
        order=order,
        warmup_steps=4,
        tail_steps=1,
        coordinate=coordinate,
    )
    stepper = TaylorSeerBurstStepper(schedule, cfg)

    gen = torch.Generator().manual_seed(100 + order)
    x0 = torch.randn((1, 32, 16), dtype=torch.float32, generator=gen)
    c0 = torch.randn((1, 32, 16), dtype=torch.float32, generator=gen)
    c1 = torch.randn((1, 32, 16), dtype=torch.float32, generator=gen) * 0.5
    c2 = torch.randn((1, 32, 16), dtype=torch.float32, generator=gen) * 0.25

    coords = (
        schedule.sigmas[:-1].to(torch.float64)
        if coordinate == "sigma"
        else torch.arange(num_steps, dtype=torch.float64)
    )
    # Normalize step coordinate to [0, 1] scale inside polynomial coefficients to keep FP32 well-conditioned.
    scale = 1.0 if coordinate == "sigma" else (1.0 / float(num_steps))

    def poly_velocity(step_idx: int, _x: torch.Tensor) -> torch.Tensor:
        u = float(coords[step_idx].item()) * scale
        v = c0.to(torch.float64)
        if order >= 1:
            v = v + c1.to(torch.float64) * u
        if order >= 2:
            v = v + c2.to(torch.float64) * (u * u)
        return v.to(torch.float32)

    ref_x = _run_euler_reference(x0, schedule, poly_velocity)
    got_fused, evals = _run_taylor_trajectory(
        x0, stepper, poly_velocity, fused_micro_steps=True
    )
    got_unfused, evals_u = _run_taylor_trajectory(
        x0, stepper, poly_velocity, fused_micro_steps=False
    )

    assert evals == stepper.num_bursts == 13
    assert evals_u == evals
    torch.testing.assert_close(got_fused, ref_x, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(got_unfused, ref_x, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(got_fused, got_unfused, atol=5e-6, rtol=1e-6)


def test_order_hierarchy_on_smooth_nonpolynomial_trajectory():
    """On a smooth non-polynomial trajectory, order=2 error << order=1 error << order=0 error."""
    num_steps = 35
    schedule = _make_schedule(
        num_steps, use_dynamic_shifting=True, mu=0.75, data_ward=False
    )
    gen = torch.Generator().manual_seed(42)
    x0 = torch.randn((1, 64, 32), dtype=torch.float32, generator=gen)
    a = torch.randn((1, 64, 32), dtype=torch.float32, generator=gen)
    b = torch.randn((1, 64, 32), dtype=torch.float32, generator=gen)
    sigmas = schedule.sigmas[:-1]

    def smooth_velocity(step_idx: int, _x: torch.Tensor) -> torch.Tensor:
        s = float(sigmas[step_idx].item())
        return a * math.sin(1.2 * s) + b * math.exp(-0.8 * s)

    ref_x = _run_euler_reference(x0, schedule, smooth_velocity)
    errors: dict[int, float] = {}
    for order in (0, 1, 2):
        cfg = TaylorSeerConfig.for_base_model(
            num_steps, interval=3, order=order, warmup_steps=4, tail_steps=1
        )
        stepper = TaylorSeerBurstStepper(schedule, cfg)
        got_x, evals = _run_taylor_trajectory(x0, stepper, smooth_velocity)
        assert evals == 15
        rel_l2 = float((got_x - ref_x).norm() / ref_x.norm())
        errors[order] = rel_l2

    assert errors[2] < errors[1] * 0.25
    assert errors[1] < errors[0] * 0.25
    assert errors[2] < 1e-3


def test_interval_one_matches_fixed_sigma_schedule_bit_for_bit():
    """With interval=1, TaylorSeerBurstStepper matches FixedSigmaSchedule.step bit-exactly."""
    num_steps = 28
    schedule = _make_schedule(num_steps, shift=3.0, data_ward=True)
    cfg = TaylorSeerConfig.disabled(num_steps)
    stepper = TaylorSeerBurstStepper(schedule, cfg)
    assert stepper.num_bursts == num_steps
    assert cfg.cache_region_names == ()

    gen = torch.Generator().manual_seed(777)
    x_ref = torch.randn((1, 16, 64), dtype=torch.float32, generator=gen)
    x_got = x_ref.clone()
    for step_idx in range(num_steps):
        vel = torch.randn((1, 16, 64), dtype=torch.bfloat16, generator=gen)
        step_t = torch.tensor([step_idx], dtype=torch.int32)
        x_ref = schedule.step(x_ref, vel, step_t, out_dtype=torch.float32)
        x_got, _, _, _ = stepper.step_burst(x_got, vel, step_t, out_dtype=torch.float32)
        assert torch.equal(x_got, x_ref)


def test_per_row_batch_indexing_and_step_burst_into():
    schedule = _make_schedule(28, shift=3.0, data_ward=True)
    cfg = TaylorSeerConfig.for_base_model(
        28, interval=3, order=2, warmup_steps=4, tail_steps=1
    )
    stepper = TaylorSeerBurstStepper(schedule, cfg)

    gen = torch.Generator().manual_seed(99)
    latents = torch.randn((2, 8, 16), dtype=torch.float32, generator=gen)
    vel = torch.randn((2, 8, 16), dtype=torch.float32, generator=gen)
    prev_f = torch.randn((2, 8, 16), dtype=torch.float32, generator=gen)
    prev_df = torch.randn((2, 8, 16), dtype=torch.float32, generator=gen)
    burst_idx = torch.tensor([0, 5], dtype=torch.int32)

    out_lat, out_f, out_df, out_d2f = stepper.step_burst(
        latents,
        vel,
        burst_idx,
        taylor_f=prev_f,
        taylor_df=prev_df,
        out_dtype=torch.float32,
    )
    # Row 0 is burst 0 (resets cache: df=0, d2f=0); row 1 is burst 5 (active 2nd-order burst).
    assert torch.equal(out_df[0], torch.zeros_like(out_df[0]))
    assert torch.equal(out_d2f[0], torch.zeros_like(out_d2f[0]))
    assert float(out_df[1].abs().max().item()) > 0.0
    assert float(out_d2f[1].abs().max().item()) > 0.0

    # Static pre-allocated in-place buffers produce identical values with preserved storage pointers.
    buf_lat = torch.empty_like(latents)
    buf_f = torch.empty_like(vel)
    buf_df = torch.empty_like(vel)
    buf_d2f = torch.empty_like(vel)
    ptrs = (buf_lat.data_ptr(), buf_f.data_ptr(), buf_df.data_ptr(), buf_d2f.data_ptr())
    stepper.step_burst_into(
        latents,
        vel,
        burst_idx,
        out_latents=buf_lat,
        out_f=buf_f,
        out_df=buf_df,
        out_d2f=buf_d2f,
        taylor_f=prev_f,
        taylor_df=prev_df,
    )
    assert (
        buf_lat.data_ptr(),
        buf_f.data_ptr(),
        buf_df.data_ptr(),
        buf_d2f.data_ptr(),
    ) == ptrs
    assert torch.equal(buf_lat, out_lat)
    assert torch.equal(buf_f, out_f)
    assert torch.equal(buf_df, out_df)
    assert torch.equal(buf_d2f, out_d2f)


def test_state_rows_byte_budget_and_zero_abi_denoise_forward_end_to_end():
    """Verify STATE_ROWS stride, exact arena trajectory, inactive-row isolation, and reset."""
    num_steps = 28
    patch_tokens, patch_dim = 16, 32
    prompt_shape = (8, 16)
    cfg = TaylorSeerConfig.for_base_model(
        num_steps, interval=3, order=2, warmup_steps=4, tail_steps=1
    )
    plan = plan_taylor_seer_bursts(cfg)
    schedule = _make_schedule(num_steps, shift=3.0, data_ward=True)
    stepper = TaylorSeerBurstStepper(schedule, cfg)

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=(patch_tokens, patch_dim),
        prompt_dtype=torch.bfloat16,
        latent_dtype=torch.float32,
        extra_regions=plan.state_region_specs(
            (patch_tokens, patch_dim), dtype=torch.float32
        ),
    )
    estimated = estimate_taylor_seer_state_row_bytes(
        prompt_shape=prompt_shape,
        latent_shape=(patch_tokens, patch_dim),
        config=cfg,
    )
    assert layout.row_bytes == estimated

    base_row_bytes = estimate_taylor_seer_state_row_bytes(
        prompt_shape=prompt_shape,
        latent_shape=(patch_tokens, patch_dim),
        config=TaylorSeerConfig.disabled(num_steps),
    )
    assert layout.row_bytes - base_row_bytes == estimate_taylor_seer_extra_bytes(
        (patch_tokens, patch_dim), cfg, dtype_bytes=4
    )

    # Build DiffusionExecutionBuffers on CPU (null slot 0 + active slot 1 + inactive slot 2).
    res = DiffusionResolutionSpec(width=64, height=64, patch_tokens=patch_tokens)
    arena = DiffusionStateArena.allocate(layout, slots=3, device="cpu")
    buffers = DiffusionExecutionBuffers(
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.ones((1,), dtype=torch.int64),
        completion_records=torch.zeros(
            (2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64
        ),
        request_state_rows=torch.tensor([[1], [2]], dtype=torch.int32),
        row_slot_ids=torch.tensor([0, -1], dtype=torch.int32),
        row_generations=torch.tensor([7, 0], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        sampling_seed=torch.tensor([12345, 0], dtype=torch.int64),
        image_width=torch.tensor([64, 64], dtype=torch.int32),
        image_height=torch.tensor([64, 64], dtype=torch.int32),
        diffusion_step_count=torch.tensor([stepper.num_bursts, 0], dtype=torch.int32),
        diffusion_step_index=torch.zeros((2,), dtype=torch.int32),
        token_ids=torch.ones((8,), dtype=torch.int32),
        query_lengths=torch.tensor([5, 0], dtype=torch.int32),
        arena=arena,
        rgb_outputs={
            res.output_buffer_name: torch.zeros((1, 64, 64, 3), dtype=torch.uint8)
        },
    )

    # Sentinel values in null slot 0 and inactive slot 2 must remain byte-for-byte untouched.
    arena.backing[0].fill_(0x5A)
    arena.backing[2].fill_(0xA5)
    slot0_before = arena.backing[0].clone()
    slot2_before = arena.backing[2].clone()

    gen = torch.Generator().manual_seed(314)
    c0 = torch.randn((1, patch_tokens, patch_dim), dtype=torch.float32, generator=gen)
    c1 = (
        torch.randn((1, patch_tokens, patch_dim), dtype=torch.float32, generator=gen)
        * 0.5
    )
    c2 = (
        torch.randn((1, patch_tokens, patch_dim), dtype=torch.float32, generator=gen)
        * 0.25
    )
    sigmas = schedule.sigmas[:-1]

    class _QuadraticVelocityModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[int] = []

        def forward(
            self,
            latents: torch.Tensor,
            prompt_embeds: torch.Tensor,
            step_index: torch.Tensor,
            *,
            text_length: torch.Tensor,
            image_width: torch.Tensor,
            image_height: torch.Tensor,
        ) -> torch.Tensor:
            del latents, prompt_embeds, text_length, image_width, image_height
            s_idx = int(step_index[0].item())
            self.calls.append(s_idx)
            u = float(sigmas[s_idx].item())
            return c0 + c1 * u + c2 * (u * u)

    model = _QuadraticVelocityModel()
    denoise_fn = TaylorSeerBurstDenoiseForward(
        model,
        stepper,
        buffers,
        patch_tokens=patch_tokens,
        patch_dim=patch_dim,
        prompt_dtype=torch.bfloat16,
    )

    # Numeric buffer registration tags integer/bool schedule tables cleanly.
    tagged: list[int] = []

    class _FakeNumeric:
        def record(self, tensor: torch.Tensor) -> None:
            tagged.append(tensor.data_ptr())

    class _FakeCoreStorage:
        numeric_storage = _FakeNumeric()

    register_module_numeric_buffers((denoise_fn,), core_storage=_FakeCoreStorage())
    for num_buf in stepper.numeric_tensors():
        assert num_buf.data_ptr() in tagged

    # Populate slot 1 prompt and pre-poison Taylor cache regions to verify burst 0 resets cleanly.
    arena.pack_slot(
        1,
        {
            "prompt_embeds": torch.ones(prompt_shape, dtype=torch.bfloat16),
            "text_length": 5,
            "taylor_f": torch.full(
                (patch_tokens, patch_dim), 999.0, dtype=torch.float32
            ),
            "taylor_df": torch.full(
                (patch_tokens, patch_dim), -777.0, dtype=torch.float32
            ),
            "taylor_d2f": torch.full(
                (patch_tokens, patch_dim), 555.0, dtype=torch.float32
            ),
        },
    )

    # Execute all M=13 bursts through the exact Helios DIFFUSION_DENOISE ABI contract.
    for b_idx in range(stepper.num_bursts):
        buffers.diffusion_step_index[0] = b_idx
        buffers.submission_sequence[0] = b_idx + 1
        denoise_fn()
        rec = buffers.completion_records[0, 0]
        assert int(rec[0].item()) == 7  # generation
        assert int(rec[1].item()) == b_idx + 1  # submission_sequence
        assert int(rec[2].item()) == b_idx + 1  # consumed_tokens
        assert int(rec[3].item()) == b_idx + 1  # generated_tokens
        assert int(rec[5].item()) == STATUS_RUNNING
        assert int(arena.slot_view(1, "step_index").item()) == b_idx + 1

    assert tuple(model.calls) == plan.anchor_steps
    assert len(model.calls) == 13  # 28 steps executed with 13 DiT calls (2.15x fewer)

    # Verify slot 1 final latent matches exact 28-step Euler reference from the same Philox noise.
    x0 = denoise_fn.noise(buffers.sampling_seed[:1])
    ref_x = _run_euler_reference(
        x0,
        schedule,
        lambda s, _x: (
            c0 + c1 * float(sigmas[s].item()) + c2 * (float(sigmas[s].item()) ** 2)
        ),
    )
    torch.testing.assert_close(
        arena.slot_view(1, "latents").unsqueeze(0), ref_x, atol=2e-5, rtol=1e-5
    )

    # Null slot 0 and inactive slot 2 must have zero bytes mutated.
    assert torch.equal(arena.backing[0], slot0_before)
    assert torch.equal(arena.backing[2], slot2_before)

    # Second request on the same slot (new seed, burst_index=0) must match a fresh trajectory.
    buffers.sampling_seed[0] = 98765
    model.calls.clear()
    for b_idx in range(stepper.num_bursts):
        buffers.diffusion_step_index[0] = b_idx
        denoise_fn()
    x0_second = denoise_fn.noise(buffers.sampling_seed[:1])
    ref_x_second = _run_euler_reference(
        x0_second,
        schedule,
        lambda s, _x: (
            c0 + c1 * float(sigmas[s].item()) + c2 * (float(sigmas[s].item()) ** 2)
        ),
    )
    torch.testing.assert_close(
        arena.slot_view(1, "latents").unsqueeze(0), ref_x_second, atol=2e-5, rtol=1e-5
    )

    # Inactive submission (live_rows=0) with sentinel step indices must never crash or mutate state.
    arena_snapshot = arena.backing.clone()
    buffers.live_rows[0] = 0
    for sentinel_idx in (-1, stepper.num_bursts, 999):
        buffers.diffusion_step_index[0] = sentinel_idx
        denoise_fn()
        assert torch.equal(arena.backing, arena_snapshot)
        assert int(buffers.completion_records[0, 0, 5].item()) == 0  # STATUS_INACTIVE


def test_denoise_forward_disabled_interval_one_allocates_zero_cache_buffers():
    """When interval=1, TaylorSeerBurstDenoiseForward allocates zero Taylor buffers and matches Euler bit-exactly."""
    num_steps = 8
    patch_tokens, patch_dim = 8, 16
    prompt_shape = (4, 8)
    cfg = TaylorSeerConfig.disabled(num_steps)
    schedule = _make_schedule(num_steps, shift=3.0, data_ward=True)
    stepper = TaylorSeerBurstStepper(schedule, cfg)

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=(patch_tokens, patch_dim),
        prompt_dtype=torch.bfloat16,
        latent_dtype=torch.float32,
    )
    res = DiffusionResolutionSpec(width=32, height=32, patch_tokens=patch_tokens)
    arena = DiffusionStateArena.allocate(layout, slots=2, device="cpu")
    buffers = DiffusionExecutionBuffers(
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.ones((1,), dtype=torch.int64),
        completion_records=torch.zeros(
            (2, 1, COMPLETION_RECORD_FIELDS), dtype=torch.int64
        ),
        request_state_rows=torch.tensor([[1]], dtype=torch.int32),
        row_slot_ids=torch.tensor([0], dtype=torch.int32),
        row_generations=torch.tensor([1], dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        sampling_seed=torch.tensor([7], dtype=torch.int64),
        image_width=torch.tensor([32], dtype=torch.int32),
        image_height=torch.tensor([32], dtype=torch.int32),
        diffusion_step_count=torch.tensor([num_steps], dtype=torch.int32),
        diffusion_step_index=torch.zeros((1,), dtype=torch.int32),
        token_ids=torch.ones((4,), dtype=torch.int32),
        query_lengths=torch.tensor([3], dtype=torch.int32),
        arena=arena,
        rgb_outputs={
            res.output_buffer_name: torch.zeros((1, 32, 32, 3), dtype=torch.uint8)
        },
    )
    gen = torch.Generator().manual_seed(55)
    fixed_vels = [
        torch.randn((1, patch_tokens, patch_dim), dtype=torch.bfloat16, generator=gen)
        for _ in range(num_steps)
    ]

    def predict_v(latents, prompt_embeds, step_index, **kwargs):
        del latents, prompt_embeds, kwargs
        return fixed_vels[int(step_index[0].item())]

    denoise_fn = TaylorSeerBurstDenoiseForward(
        predict_v,
        stepper,
        buffers,
        patch_tokens=patch_tokens,
        patch_dim=patch_dim,
        prompt_dtype=torch.bfloat16,
    )
    assert denoise_fn._buf_prev_f is None
    assert denoise_fn._buf_next_f is None

    for s in range(num_steps):
        buffers.diffusion_step_index[0] = s
        denoise_fn()

    x_ref = denoise_fn.noise(buffers.sampling_seed[:1])
    for s in range(num_steps):
        x_ref = schedule.step(
            x_ref,
            fixed_vels[s],
            torch.tensor([s], dtype=torch.int32),
            out_dtype=torch.float32,
        )
    assert torch.equal(arena.slot_view(1, "latents").unsqueeze(0), x_ref)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required for graph capture check"
)
def test_taylor_seer_burst_stepper_cuda_graph_safe():
    device = torch.device("cuda:0")
    schedule = _make_schedule(28, shift=3.0, data_ward=True).to(device)
    cfg = TaylorSeerConfig.for_base_model(
        28, interval=3, order=2, warmup_steps=4, tail_steps=1
    )
    stepper = TaylorSeerBurstStepper(schedule, cfg).to(device)

    latents = torch.ones((1, 32, 64), dtype=torch.float32, device=device)
    vel = torch.full((1, 32, 64), 0.25, dtype=torch.bfloat16, device=device)
    prev_f = torch.zeros((1, 32, 64), dtype=torch.float32, device=device)
    prev_df = torch.zeros((1, 32, 64), dtype=torch.float32, device=device)
    out_lat = torch.empty_like(latents)
    out_f = torch.empty((1, 32, 64), dtype=torch.float32, device=device)
    out_df = torch.empty((1, 32, 64), dtype=torch.float32, device=device)
    out_d2f = torch.empty((1, 32, 64), dtype=torch.float32, device=device)
    burst_buf = torch.tensor([0], dtype=torch.int32, device=device)

    stepper.step_burst_into(
        latents,
        vel,
        burst_buf,
        out_latents=out_lat,
        out_f=out_f,
        out_df=out_df,
        out_d2f=out_d2f,
        taylor_f=prev_f,
        taylor_df=prev_df,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stepper.step_burst_into(
            latents,
            vel,
            burst_buf,
            out_latents=out_lat,
            out_f=out_f,
            out_df=out_df,
            out_d2f=out_d2f,
            taylor_f=prev_f,
            taylor_df=prev_df,
        )

    for b_idx in range(stepper.num_bursts):
        burst_buf.fill_(b_idx)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_lat).all().item()
