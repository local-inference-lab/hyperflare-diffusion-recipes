# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen-Image-2.1 batch planning and CPU denoising with cached prefix KV."""

from dataclasses import replace

import pytest
import torch
from ignition.cli import parse_args
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    _DenoiseGraphForward,
    _EncodeGraphForward,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import recipes
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
    QwenImage21Denoiser,
    QwenImage21PrefixEncoder,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    RECIPE,
    TURBO_SAMPLE_SIGMAS,
)
from tests.test_qwen_image_21 import _build_synthetic_models


@pytest.mark.parametrize("checkpoint", RECIPE.checkpoints, ids=lambda c: c.alias)
@pytest.mark.parametrize("batch", [1, 2, 4])
def test_denoise_export(checkpoint, batch):
    defaults = RECIPE.parameters
    context = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, defaults=defaults)
    flags = [] if batch == 1 else ["--max-denoise-batch", str(batch)]
    args = parse_args(["export", checkpoint.alias, *flags], recipes=recipes())
    params = defaults.resolve(args, None, checkpoint.alias, context)
    params.validate(context)
    assert params.max_denoise_batch == batch
    entries = params.manifest_parameters(context)
    repro = params.reproduction_args(context)
    costs = RECIPE.ranks[1]
    if batch == 1:
        assert all(name != "max_denoise_batch" for name, _, _ in entries)
        assert "max_denoise_batch" not in params.to_dict(context)
        assert "--max-denoise-batch" not in repro
        assert params.adjust_rank_costs(costs, context) == costs
    else:
        assert ("max_denoise_batch", ParameterScope.COMBINE, batch) in entries
        assert params.to_dict(context)["max_denoise_batch"] == batch
        assert repro[repro.index(flags[0]) + 1] == str(batch)
        wide = replace(params, max_text_tokens=512, resolutions=replace(params.resolutions, catalog="2048x2048"))
        planned = wide.adjust_rank_costs(costs, context)
        assert planned.graph_bytes == costs.graph_bytes * batch
        assert planned.state_row_bytes == DiffusionStateLayout.from_diffusion_specs(
            prompt_shape=(512, 32, 2, 32, 128), latent_shape=(128 * 128, 64),
        ).row_bytes


@pytest.mark.parametrize("batch,concurrency", [(0, 4), (3, 4), (8, 8), (2, 1), (4, 3), (True, 4), (2.0, 4)])
def test_invalid_denoise_batch(batch, concurrency):
    params = replace(RECIPE.parameters, max_denoise_batch=batch, max_concurrency=concurrency)
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(ParameterContext(recipe=RECIPE))


@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("sigmas", [None, TURBO_SAMPLE_SIGMAS], ids=["dynamic", "turbo"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_mixed_canvas_trajectories(batch, sigmas, dtype):
    torch.manual_seed(731)
    text, transformer, _ = _build_synthetic_models(dtype=dtype)
    encoder = QwenImage21PrefixEncoder(text, transformer, drop_idx=2, max_prefix_tokens=16)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(16, 2, 2, 4, 16), latent_shape=(32, 4), prompt_dtype=dtype,
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=4, max_text_tokens=16, layout=layout, resolutions=(), device=torch.device("cpu"),
    )
    encode = _EncodeGraphForward(encoder, buffers, token_capacity=16, max_text_tokens=16, prompt_dtype=dtype)
    steps = len(sigmas) if sigmas else 4
    canvases = ((32, 16), (16, 32))
    singles = [
        QwenImage21Denoiser(
            transformer, width=w, height=h, max_text_tokens=16, drop_idx=2, vae_spatial_compression=4,
            num_steps=steps, sample_sigmas=sigmas,
        ) for w, h in canvases
    ]
    grouped = QwenImage21Denoiser(
        transformer, width=32, height=16, resolutions=canvases, max_text_tokens=16, drop_idx=2,
        vae_spatial_compression=4, num_steps=steps, sample_sigmas=sigmas,
    )
    denoise = _DenoiseGraphForward(
        grouped, buffers, batch_capacity=batch, patch_tokens=32, patch_dim=4, prompt_dtype=dtype,
    )
    buffers.request_state_rows[:, 0] = torch.tensor([3, 1, 4, 2])
    buffers.live_rows.fill_(1)
    buffers.diffusion_step_count.fill_(steps)
    seeds = [17, 17 + 2**40, -1, 0]
    lengths = [6, 16, 9, 13]
    rows = []
    serial = []
    for slot in range(batch):
        buffers.row_slot_ids[0] = slot
        buffers.token_ids.random_(1, 64)
        buffers.query_lengths[0] = lengths[slot]
        buffers.sampling_seed[0] = seeds[slot]
        encode()
        row = buffers.arena.unpack_slot(int(buffers.request_state_rows[slot, 0]))
        row["latents"].fill_(float("nan"))
        rows.append(row)
        serial.append(philox_normal((1, 32, 4), torch.tensor(seeds[slot])))

    # Without explicit text lengths every lane uses the full prefix, but not the same canvas.
    widths, heights = zip(*(canvases[i % 2] for i in range(batch)))
    prefix = torch.stack([row["prompt_embeds"] for row in rows])
    full = grouped(torch.cat(serial), prefix, 0, image_width=torch.tensor(widths), image_height=torch.tensor(heights))
    for i in range(batch):
        expected = singles[i % 2](serial[i], prefix[i : i + 1], 0)
        torch.testing.assert_close(full[i], expected[0], atol=1e-5, rtol=1e-5)

    # Stagger starts and change submission order. Inactive lanes carry invalid step indices.
    starts = [0, 1, 0, 2][:batch]
    for tick in range(steps + max(starts)):
        slots = [i for i in range(batch) if 0 <= tick - starts[i] < steps]
        if tick % 2:
            slots.reverse()
        buffers.live_rows.fill_(len(slots))
        buffers.diffusion_step_index.fill_(999)
        buffers.image_width.zero_()
        buffers.image_height.zero_()
        before = buffers.arena.backing.clone()
        for lane, slot in enumerate(slots):
            step = tick - starts[slot]
            buffers.row_slot_ids[lane] = slot
            buffers.diffusion_step_index[lane] = step
            buffers.sampling_seed[lane] = seeds[slot]
            buffers.image_width[lane], buffers.image_height[lane] = canvases[slot % 2]
            serial[slot] = singles[slot % 2](
                serial[slot], rows[slot]["prompt_embeds"].unsqueeze(0), step, text_length=torch.tensor([lengths[slot]]),
            )
        denoise()
        for slot in slots:
            progress = tick - starts[slot] + 1
            torch.testing.assert_close(rows[slot]["latents"], serial[slot][0], atol=1e-5, rtol=1e-5)
            assert rows[slot]["step_index"].item() == progress
            record = buffers.completion_records[0, slot]
            assert (record[2].item(), record[3].item(), record[5].item()) == (progress, progress, STATUS_RUNNING)
            state = int(buffers.request_state_rows[slot, 0])
            before[state].copy_(buffers.arena.backing[state])
        assert torch.equal(buffers.arena.backing, before)
        assert buffers.completion_records[0, :, 5].count_nonzero() == len(slots)
