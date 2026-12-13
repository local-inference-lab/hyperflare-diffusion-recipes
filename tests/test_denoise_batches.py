# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for denoise graph capacities, submission order and slot isolation."""

from dataclasses import replace

import pytest
import torch
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.cli import parse_args
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope

from hyperflare_diffusion_recipes.components.flow_matching import (
    FixedSigmaSchedule,
    flow_match_shifted_sigmas,
)
from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    _DenoiseGraphForward,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import ZImageTurboDenoiser


@pytest.mark.parametrize("width", [1, 2, 4])
def test_z_image_batch_export_configuration(width):
    model = resolve("z-image-turbo")
    defaults = model.recipe.parameters
    context = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, defaults=defaults)
    flags = [] if width == 1 else ["--max-denoise-batch", str(width)]
    args = parse_args(["export", model.checkpoint.alias, *flags], recipes=recipes())
    params = defaults.resolve(args, None, model.checkpoint.alias, context)
    params.validate(context)
    assert ("max_denoise_batch", ParameterScope.COMBINE, width) in params.manifest_parameters(context)
    costs = model.recipe.ranks[1]
    planned = params.adjust_rank_costs(costs, context)
    assert planned.state_row_bytes == costs.state_row_bytes
    assert planned.graph_bytes == width * costs.graph_bytes
    if flags:
        repro = params.reproduction_args(context)
        assert repro[repro.index(flags[0]) + 1] == str(width)


@pytest.mark.parametrize("width,concurrency", [(0, 4), (3, 4), (8, 8), (2, 1), (4, 3), (True, 4)])
def test_z_image_rejects_unsupported_or_unreachable_batches(width, concurrency):
    recipe = resolve("z-image-turbo").recipe
    params = replace(recipe.parameters, max_denoise_batch=width, max_concurrency=concurrency)
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(ParameterContext(recipe=recipe))


@pytest.mark.parametrize("batch", [2, 4])
@torch.no_grad()
def test_z_image_mixed_canvas_batch_matches_individual_denoisers(batch):
    torch.manual_seed(42)
    transformer = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,), in_channels=4, dim=32,
        n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=2, cap_feat_dim=24,
        axes_dims=[4, 6, 6], axes_lens=[128, 32, 32],
    ).eval()
    canvases = ((64, 48), (48, 64))
    denoiser = ZImageTurboDenoiser(
        transformer, width=64, height=48, text_seq_len=32, num_steps=4, resolutions=canvases,
    ).eval()
    latents = torch.randn(batch, 12, 16)
    prompts = torch.randn(batch, 32, 24)
    lengths = torch.tensor([17, 32, 9, 24][:batch])
    steps = torch.tensor([0, 3, 2, 1][:batch], dtype=torch.int32)
    widths = torch.tensor([48, 64, 64, 48][:batch])
    heights = torch.tensor([64, 48, 48, 64][:batch])
    actual = denoiser(
        latents, prompts, steps, text_length=lengths, image_width=widths, image_height=heights,
    )
    for i in range(batch):
        single = ZImageTurboDenoiser(
            transformer, width=int(widths[i]), height=int(heights[i]), text_seq_len=32, num_steps=4,
        ).eval()
        expected = single(latents[i : i + 1], prompts[i : i + 1], steps[i], text_length=lengths[i])
        torch.testing.assert_close(actual[i], expected[0], atol=1e-5, rtol=1e-5)


class _ConstantVelocity(torch.nn.Module):
    """A flow with a closed-form update conditioned on each prompt and canvas."""

    def __init__(self):
        super().__init__()
        self.schedule = FixedSigmaSchedule(*flow_match_shifted_sigmas(4))

    def forward(self, latents, prompt_embeds, step_index, *, text_length, image_width, image_height):
        scale = (image_width - image_height) * text_length
        velocity = prompt_embeds[:, :1] * scale[:, None, None]
        return self.schedule.step(latents, velocity, step_index)


@pytest.mark.parametrize("batch,live", [(1, 1), (2, 2), (4, 4), (4, 3), (4, 0)])
def test_denoise_submission_matches_per_image_euler_steps(batch, live):
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(4, 3), latent_shape=(7, 3), prompt_dtype=torch.float32,
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=4, max_text_tokens=4, layout=layout, resolutions=(), device=torch.device("cpu"),
    )
    forward = _DenoiseGraphForward(
        _ConstantVelocity(), buffers, batch_capacity=batch, patch_tokens=5, patch_dim=3, prompt_dtype=torch.float32,
    )
    arena = buffers.arena
    arena.region("latents").copy_(torch.arange(105).reshape(5, 7, 3))
    arena.region("prompt_embeds").copy_(torch.arange(60).reshape(5, 4, 3) / 128)
    arena.region("text_length")[:, 0] = torch.tensor([0, 2, 4, 1, 3])
    buffers.request_state_rows[:, 0] = torch.tensor([1, 2, 3, 4])
    buffers.row_slot_ids[:] = torch.tensor([2, 0, 3, 1])
    buffers.row_generations[:] = torch.tensor([7, 11, 5, 13])
    buffers.live_rows.fill_(live)
    buffers.frame_index.fill_(1)
    buffers.submission_sequence.fill_(17)
    buffers.completion_records.fill_(-9)
    buffers.sampling_seed[:] = torch.tensor([-1, 0, 1, 2])
    buffers.diffusion_step_index[:] = torch.tensor([0, 0, 3, 1])
    buffers.diffusion_step_index[live:] = 999
    buffers.image_width[:] = torch.tensor([48, 64, 48, 64])
    buffers.image_height[:] = torch.tensor([64, 48, 64, 48])

    expected = replace(arena, backing=arena.backing.clone())
    sigmas, _ = flow_match_shifted_sigmas(4)
    records = torch.zeros_like(buffers.completion_records[1])
    for i in range(live):
        slot = int(buffers.row_slot_ids[i])
        state = expected.unpack_slot(slot + 1)
        step = int(buffers.diffusion_step_index[i])
        latent = state["latents"][:5]
        if step == 0:
            latent.copy_(philox_normal((5, 3), buffers.sampling_seed[i]))
        velocity = state["prompt_embeds"][0] * int(state["text_length"][0]) * (16 if i % 2 else -16)
        latent.add_((sigmas[step] - sigmas[step + 1]) * velocity)
        state["step_index"].fill_(step + 1)
        records[slot] = torch.tensor([
            int(buffers.row_generations[i]), 17, step + 1, step + 1, -1, STATUS_RUNNING,
            0, 0, 0, 0, 0, 0, -1, 0, 0, 1, -1,
        ])

    forward()
    assert torch.equal(arena.backing, expected.backing)
    assert torch.equal(buffers.completion_records[1], records)
    assert (buffers.completion_records[0] == -9).all()

    # Even with live_rows set, invalid slots and unmapped state must not advance.
    buffers.live_rows.fill_(batch)
    buffers.row_slot_ids[:] = torch.tensor([-1, 4, 2, 3])
    buffers.request_state_rows[:, 0] = torch.tensor([1, 2, 0, 5])
    buffers.diffusion_step_index.fill_(999)
    forward()
    assert torch.equal(arena.backing, expected.backing)
    assert not buffers.completion_records[1].any()
