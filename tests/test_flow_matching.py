# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for flow-matching sigma schedules, Euler steps, and RGB uint8 outputs."""

from __future__ import annotations

from diffusers import FlowMatchEulerDiscreteScheduler, MiniMaxH3Scheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.z_image.pipeline_z_image import get_default_z_image_sigmas
import numpy as np
import pytest
import torch

from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    FixedSigmaSchedule,
    euler_velocity_step,
    flow_match_shifted_sigmas,
    imagenet_rgb_to_uint8_hwc,
    minimax_h3_image_sigmas,
    unit_range_rgb_to_uint8_hwc,
    unit_range_rgba_to_uint8_hwc,
)


def test_minimax_h3_sigmas_and_euler_step_match_diffusers():
    sigmas, timesteps = minimax_h3_image_sigmas(MINIMAX_H3_IMAGE_SAMPLE_SIGMAS)
    schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

    ref_scheduler = MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")
    ref_scheduler.set_timesteps(sigmas=sigmas)
    assert torch.equal(schedule.sigmas, ref_scheduler.sigmas)
    assert torch.equal(schedule.timesteps, ref_scheduler.timesteps)

    latents_ours = torch.randn((1, 64, 96), dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    latents_ref = latents_ours.clone()

    for step_idx in range(schedule.num_steps):
        velocity = torch.randn((1, 64, 96), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(step_idx + 1))
        step_tensor = torch.tensor(step_idx, dtype=torch.int32)
        latents_ours = schedule.step(latents_ours, velocity, step_tensor, out_dtype=torch.float32)
        latents_ref = ref_scheduler.step(
            velocity.float(), ref_scheduler.timesteps[step_idx], latents_ref, return_dict=False
        )[0]
        assert torch.equal(latents_ours, latents_ref)


@pytest.mark.parametrize("num_steps", [8, 9])
def test_z_image_turbo_sigmas_and_euler_step_match_diffusers(num_steps):
    sigmas, timesteps = flow_match_shifted_sigmas(num_steps, shift=3.0, use_dynamic_shifting=False)
    schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True)

    ref_scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=False
    )
    ref_scheduler.set_timesteps(sigmas=get_default_z_image_sigmas(num_steps))
    ref_scheduler.set_begin_index(0)

    assert torch.equal(schedule.sigmas, ref_scheduler.sigmas)
    ref_model_timesteps = (1000.0 - ref_scheduler.timesteps) / 1000.0
    assert torch.equal(schedule.timesteps, ref_model_timesteps)

    latents_ours = torch.randn((1, 16, 8, 8), dtype=torch.float32, generator=torch.Generator().manual_seed(10))
    latents_ref = latents_ours.clone()

    for step_idx in range(num_steps):
        raw_model_out = torch.randn(
            (1, 16, 8, 8), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(step_idx + 20)
        )
        # ZImagePipeline negates model output before FlowMatchEulerDiscreteScheduler.step.
        noise_pred = -raw_model_out.float()
        latents_ref = ref_scheduler.step(
            noise_pred, ref_scheduler.timesteps[step_idx], latents_ref, return_dict=False
        )[0]
        latents_ours = schedule.step(
            latents_ours, raw_model_out, torch.tensor(step_idx, dtype=torch.int32), out_dtype=torch.float32
        )
        assert torch.allclose(latents_ours, latents_ref, atol=1e-6, rtol=0.0)


def test_euler_velocity_step_noise_ward_and_per_row_indices():
    sigmas = torch.tensor([1.0, 0.6, 0.2, 0.0], dtype=torch.float32)
    latents = torch.ones((2, 4), dtype=torch.float32)
    velocity = torch.full((2, 4), 2.0, dtype=torch.float32)
    indices = torch.tensor([0, 2], dtype=torch.int32)

    out = euler_velocity_step(latents, velocity, sigmas, indices, data_ward=False)
    # Row 0: 1 + (0.6 - 1.0) * 2 = 0.2; Row 1: 1 + (0.0 - 0.2) * 2 = 0.6.
    expected = torch.tensor([[0.2] * 4, [0.6] * 4], dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-6, rtol=0.0)


def test_imagenet_rgb_to_uint8_hwc_matches_minimax_truncation():
    rgb = torch.randn((1, 3, 16, 20), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
    actual = imagenet_rgb_to_uint8_hwc(rgb, truncate=True)
    assert actual.shape == (1, 16, 20, 3)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()

    mean = torch.tensor(IMAGENET_PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1)
    unit = (rgb.float() * std + mean).clamp(0.0, 1.0)
    expected = (unit * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    assert torch.equal(actual, expected)

    single = imagenet_rgb_to_uint8_hwc(rgb[0], truncate=True)
    assert single.shape == (16, 20, 3)
    assert torch.equal(single, actual[0])


def test_unit_range_rgb_to_uint8_hwc_matches_vae_image_processor():
    rgb = torch.linspace(-1.2, 1.2, steps=1 * 3 * 12 * 10, dtype=torch.float32).reshape(1, 3, 12, 10)
    actual = unit_range_rgb_to_uint8_hwc(rgb, round_nearest=True)
    assert actual.shape == (1, 12, 10, 3)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()

    denorm = VaeImageProcessor.denormalize(rgb)
    np_rgb = VaeImageProcessor.pt_to_numpy(denorm)
    expected = torch.from_numpy((np_rgb * 255.0).round().astype(np.uint8))
    assert torch.equal(actual, expected)

    single = unit_range_rgb_to_uint8_hwc(rgb[0], round_nearest=True)
    assert single.shape == (12, 10, 3)
    assert torch.equal(single, actual[0])


def test_unit_range_rgba_to_uint8_hwc():
    rgba = torch.tensor(
        [
            [
                [[-1.5, -1.0, 0.0], [0.5, 1.0, 1.5]],
                [[0.0, 0.25, -0.5], [1.0, -1.0, 0.0]],
                [[-1.0, 0.0, 1.0], [-0.25, 0.75, 0.5]],
                [[-1.0, 0.0, 1.0], [0.2, -0.4, 2.0]],
            ]
        ],
        dtype=torch.float32,
    )
    actual = unit_range_rgba_to_uint8_hwc(rgba, round_nearest=True)
    assert actual.shape == (1, 2, 3, 4)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()
    expected = torch.round((rgba * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(0, 2, 3, 1)
    assert torch.equal(actual, expected)

    trunc = unit_range_rgba_to_uint8_hwc(rgba, round_nearest=False)
    expected_trunc = ((rgba * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(0, 2, 3, 1)
    assert torch.equal(trunc, expected_trunc)

    single = unit_range_rgba_to_uint8_hwc(rgba[0], round_nearest=True)
    assert single.shape == (2, 3, 4)
    assert single.is_contiguous()
    assert torch.equal(single, actual[0])

    with pytest.raises(ValueError, match="expected image shape"):
        unit_range_rgba_to_uint8_hwc(torch.zeros((3, 4, 4), dtype=torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture check")
def test_fixed_sigma_schedule_cuda_graph_safe():
    device = torch.device("cuda:0")
    sigmas, timesteps = minimax_h3_image_sigmas()
    schedule = FixedSigmaSchedule(sigmas, timesteps, data_ward=True).to(device)

    latents_buf = torch.ones((1, 16, 96), dtype=torch.float32, device=device)
    vel_buf = torch.full((1, 16, 96), 0.5, dtype=torch.bfloat16, device=device)
    step_buf = torch.tensor([0], dtype=torch.int32, device=device)

    _ = schedule.step(latents_buf, vel_buf, step_buf, out_dtype=torch.float32)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = schedule.step(latents_buf, vel_buf, step_buf, out_dtype=torch.float32)

    for step_idx in range(schedule.num_steps):
        step_buf.fill_(step_idx)
        graph.replay()
        torch.cuda.synchronize(device)
        expected_delta = float((sigmas[step_idx] - sigmas[step_idx + 1]).item())
        assert torch.allclose(out.cpu(), torch.full((1, 16, 96), 1.0 + 0.5 * expected_delta), atol=1e-6)
