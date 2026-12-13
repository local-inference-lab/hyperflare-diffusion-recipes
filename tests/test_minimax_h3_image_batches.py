# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax denoise planning and per-request PDD trajectories on CPU."""

from dataclasses import replace

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.cli import parse_args
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, plan

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    _DenoiseGraphForward,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import (
    PreparationConfig,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDenoiser,
)

MODEL = resolve("minimax-h3-image")
DEFAULTS = MODEL.recipe.parameters
CONTEXT = ParameterContext(recipe=MODEL.recipe, checkpoint=MODEL.checkpoint, defaults=DEFAULTS)
GPUS = tuple(Gpu(i, "SM120", f"GPU-{i}", 192 << 30, 190 << 30, (12, 0)) for i in range(4))


def _parse(*flags):
    args = parse_args(["export", MODEL.checkpoint.alias, *flags], recipes=recipes())
    return DEFAULTS.resolve(args, None, MODEL.checkpoint.alias, CONTEXT)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_export_batch_plan_and_manifest(batch):
    params = _parse("--max-denoise-batch", str(batch))
    selected = plan(MODEL.recipe, MODEL.checkpoint, GPUS, parameters=params)
    assert selected.world_size == 1
    base = plan(MODEL.recipe, MODEL.checkpoint, GPUS, selected=(0,))
    assert selected.graph_bytes == base.graph_bytes + (batch - 1) * MODEL.recipe.ranks[1].graph_bytes
    assert selected.weights_bytes == base.weights_bytes
    entries = [p for p in params.manifest_parameters(CONTEXT) if p[0] == "max_denoise_batch"]
    repro = params.reproduction_args(CONTEXT)
    if batch == 1:
        assert params == _parse() == DEFAULTS
        assert not entries and "--max-denoise-batch" not in repro
        assert "max_denoise_batch" not in params.to_dict()
    else:
        assert entries == [("max_denoise_batch", ParameterScope.COMBINE, batch)]
        assert repro[repro.index("--max-denoise-batch") + 1] == str(batch)
        assert params.to_dict()["max_denoise_batch"] == batch
        for world in (2, 4):
            with pytest.raises(UsageError, match="single GPU"):
                plan(MODEL.recipe, MODEL.checkpoint, GPUS, selected=tuple(range(world)), parameters=params)
            with pytest.raises(UsageError, match="single GPU"):
                PreparationConfig(parameters=replace(params, tensor_parallel=world))


@pytest.mark.parametrize("batch,concurrency", [(0, 4), (3, 4), (8, 8), (True, 4), (2, 1), (4, 3)])
def test_invalid_batch_or_concurrency(batch, concurrency):
    params = replace(DEFAULTS, denoise=replace(DEFAULTS.denoise, max_denoise_batch=batch), max_concurrency=concurrency)
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(CONTEXT)


def test_capacity_relief_does_not_suggest_unreachable_graphs():
    params = _parse("--max-denoise-batch", "4")
    with pytest.raises(CapacityError):
        plan(MODEL.recipe, MODEL.checkpoint, (replace(GPUS[0], free_bytes=32 << 30),), parameters=params)


@pytest.fixture
def denoiser():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        transformer = MiniMaxH3ImageTransformer2DModel(
            num_attention_heads=4, attention_head_dim=16, hidden_size=32, num_layers=2,
            num_refiner_layers=1, ffn_dim=64, in_channels=4, text_dim=24, freq_dim=16,
            time_embed_hidden_dim=32, time_embed_dim=16, rope_freq_dim=2, num_pdd_heads=6,
        ).eval()
    return MiniMaxH3ImageDenoiser(
        transformer, width=96, height=64, text_seq_len=8, resolutions=((96, 64), (64, 96)),
    ).eval()


@pytest.mark.parametrize("batch,live", [(1, 1), (2, 2), (4, 4), (4, 3), (4, 0)])
@torch.no_grad()
def test_mixed_submission_matches_serial_six_head_denoising(denoiser, batch, live):
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(8, 24), latent_shape=(9, 16), prompt_dtype=torch.float32,
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=4, max_text_tokens=8, layout=layout, resolutions=(), device=torch.device("cpu"),
    )
    forward = _DenoiseGraphForward(
        denoiser, buffers, batch_capacity=batch, patch_tokens=6, patch_dim=16, prompt_dtype=torch.float32,
    )
    arena = buffers.arena
    generator = torch.Generator().manual_seed(17)
    arena.region("prompt_embeds").normal_(generator=generator)
    arena.region("latents").normal_(generator=generator)
    arena.region("text_length")[:, 0] = torch.tensor([0, 1, 8, 3, 5])
    buffers.request_state_rows[:, 0] = torch.tensor([3, 4, 2, 1])
    buffers.row_slot_ids[:] = torch.tensor([2, 0, 3, 1])
    buffers.live_rows.fill_(live)
    buffers.sampling_seed[:] = torch.tensor([71, -3, 106, 9])
    buffers.image_width[:] = torch.tensor([64, 96, 96, 64])
    buffers.image_height[:] = torch.tensor([96, 64, 64, 96])
    singles = [MiniMaxH3ImageDenoiser(
        denoiser.transformer, width=int(buffers.image_width[i]), height=int(buffers.image_height[i]), text_seq_len=8,
    ).eval() for i in range(live)]
    expected = replace(arena, backing=arena.backing.clone())
    for offset in range(6):
        buffers.diffusion_step_index[:] = (torch.tensor([0, 5, 2, 0]) + offset) % 6
        buffers.diffusion_step_index[live:] = 99
        records = torch.zeros_like(buffers.completion_records[0, :, 2:6])
        for i, single in enumerate(singles):
            slot = int(buffers.row_slot_ids[i])
            row = int(buffers.request_state_rows[slot, 0])
            state = expected.unpack_slot(row)
            step = int(buffers.diffusion_step_index[i])
            latent = state["latents"][:6]
            if step == 0:
                latent.copy_(philox_normal((6, 16), buffers.sampling_seed[i]))
            latent.copy_(single(latent[None], state["prompt_embeds"][None], step, text_length=state["text_length"])[0])
            state["step_index"].fill_(step + 1)
            records[slot] = torch.tensor([step + 1, step + 1, -1, STATUS_RUNNING])
        forward()
        assert torch.equal(buffers.completion_records[0, :, 2:6], records)
        torch.testing.assert_close(arena.region("latents"), expected.region("latents"), atol=2e-6, rtol=1e-5)
        # Only the active latent prefixes permit floating-point differences.
        for i in range(live):
            row = int(buffers.request_state_rows[buffers.row_slot_ids[i], 0])
            expected.region("latents")[row, :6].copy_(arena.region("latents")[row, :6])
        assert torch.equal(arena.backing, expected.backing)
