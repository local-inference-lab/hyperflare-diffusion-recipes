# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3-Super denoise catalogs and mixed text-to-image and edit trajectories on CPU."""

from dataclasses import replace

import pytest
import torch
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, plan
from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as pb

from hyperflare_diffusion_recipes.components.omni_text import TextBatchInputs
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.cosmos3_super import RECIPE, bootstrap
from hyperflare_diffusion_recipes.recipes.cosmos3_super.model import (
    Cosmos3SuperDenoiser,
    Cosmos3TextPrefixEncoder,
)
from tests.test_cosmos3_super import _tiny_cosmos3_transformer


@pytest.mark.parametrize("width", [None, 1, 2, 4])
def test_export_denoise_batch(width):
    model = resolve("cosmos3-super")
    flags = [] if width is None else ["--max-denoise-batch", str(width)]
    args = parse_args(["export", model.checkpoint.alias, "--max-concurrency", "4", *flags], recipes=recipes())
    params = resolve_parameters(model, args)
    gpu = Gpu(0, "B300", "GPU-0", 144 << 30, 140 << 30, (10, 3))
    prepared = plan(RECIPE, model.checkpoint, (gpu,), parameters=params)
    context = prepared.parameter_context
    entries = prepared.parameters.manifest_parameters(context)
    repro = prepared.parameters.reproduction_args(context)
    base = plan(RECIPE, model.checkpoint, (gpu,), parameters=replace(RECIPE.parameters, max_concurrency=4))
    assert prepared.costs.state_row_bytes == base.costs.state_row_bytes
    assert prepared.costs.page_bytes == base.costs.page_bytes
    if width in (None, 1):
        assert all(key != "max_denoise_batch" for key, _, _ in entries)
        assert "max_denoise_batch" not in prepared.parameters.to_dict()
        assert "--max-denoise-batch" not in repro
        assert prepared.costs == base.costs
    else:
        assert ("max_denoise_batch", ParameterScope.COMBINE, width) in entries
        assert prepared.parameters.to_dict()["max_denoise_batch"] == width
        assert repro[repro.index("--max-denoise-batch") + 1] == str(width)
        assert prepared.graph_bytes > base.graph_bytes and prepared.pages < base.pages
        with pytest.raises(CapacityError):
            plan(RECIPE, model.checkpoint, (replace(gpu, free_bytes=64 << 30),), parameters=params)


@pytest.mark.parametrize("width,concurrency", [(0, 4), (3, 4), (8, 4), (True, 4), (2.0, 4), (2, 1), (4, 3)])
def test_invalid_denoise_batch(width, concurrency):
    params = replace(RECIPE.parameters, max_concurrency=concurrency, max_denoise_batch=width)
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(ParameterContext(recipe=RECIPE))
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        bootstrap.PreparationConfig(parameters=params)


@pytest.mark.parametrize("width", [2, 4])
def test_batched_denoise_requires_one_gpu(width):
    params = replace(RECIPE.parameters, max_concurrency=4, max_denoise_batch=width)
    with pytest.raises(UsageError, match="single-GPU"):
        params.validate(ParameterContext(recipe=RECIPE, world_size=2))
    with pytest.raises(UsageError, match="single-GPU"):
        replace(params, tensor_parallel=2).validate(ParameterContext(recipe=RECIPE))
    with pytest.raises(UsageError, match="single-GPU"):
        bootstrap.PreparationConfig(parameters=replace(params, multi_host=True))


_PLANES = ("latents", "last_sample", "model_output_0", "model_output_1")
_CANVASES = ((32, 16), (16, 32))
_SEEDS = (17, 17 + 2**40, -1, 0)


def _buffers(max_patches=16):
    prompt = (8, 1, 2, 2, 64)
    latent = (max_patches, 16)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt, latent_shape=latent,
        extra_regions=(
            ("uncond_prompt_embeds", prompt, torch.bfloat16), ("uncond_text_length", (1,), torch.int32),
            ("cond_mrope_offset", (1,), torch.int32), ("uncond_mrope_offset", (1,), torch.int32),
            *((name, latent, torch.float32) for name in _PLANES[1:]),
        ),
    )
    return bootstrap._SuperDiffusionBuffers(
        frame_index=torch.tensor([0], dtype=torch.int32), submission_sequence=torch.tensor([1]),
        completion_records=torch.zeros((2, 4, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        row_slot_ids=torch.full((4,), -1, dtype=torch.int32), row_generations=torch.zeros(4, dtype=torch.int64),
        live_rows=torch.tensor([1], dtype=torch.int32),
        diffusion_state_rows=torch.tensor([[3], [1], [4], [2]], dtype=torch.int32),
        diffusion_token_ids=torch.arange(2, 10, dtype=torch.int32), diffusion_query_lengths=torch.zeros(4, dtype=torch.int32),
        diffusion_positions=torch.arange(8, dtype=torch.int32)[:, None].repeat(1, 3),
        diffusion_vision_token_indices=torch.full((8,), -1, dtype=torch.int32),
        diffusion_sampling_seed=torch.zeros(4, dtype=torch.int64),
        image_width=torch.zeros(4, dtype=torch.int32), image_height=torch.zeros(4, dtype=torch.int32),
        diffusion_step_count=torch.zeros(4, dtype=torch.int32), diffusion_step_index=torch.zeros(4, dtype=torch.int32),
        guidance_scale=torch.zeros(4), arena=DiffusionStateArena.allocate(layout, 5, "cpu"), rgb_outputs={},
    )


def _encode(model, buffers, width):
    vision = VisionState(
        TextBatchInputs.allocate(8, 1, "cpu", capacity=4), PrefillVisionInputs.allocate(8, "cpu"),
        DeviceRequestState.allocate("cpu", vocab_size=512, capacity=4), features=2, hidden=256,
    )
    vision.arena.normal_()
    encode = bootstrap._SuperDiffusionEncodeForward(
        Cosmos3TextPrefixEncoder(model, max_text_tokens=8), buffers, token_capacity=8, max_text_tokens=8,
        prompt_dtype=torch.bfloat16, empty_negative_body_ids=(2, 9), vision_end_id=5,
        empty_turn_tail_ids=(9,), vision_state=vision, deepstack_layers=1,
    )
    for slot in range(width):
        edit = slot % 2 == 1
        buffers.row_slot_ids[0] = slot
        buffers.row_generations[0] = 11 + slot
        buffers.diffusion_sampling_seed[0] = _SEEDS[slot]
        buffers.diffusion_query_lengths[0] = (4, 7, 6, 8)[slot]
        buffers.diffusion_vision_token_indices.fill_(-1)
        vision.feature_slot.fill_(slot if edit else -1)
        if edit:
            vision.generation[slot] = 11 + slot
            vision.count[slot] = 2
            buffers.diffusion_vision_token_indices[1:3] = torch.arange(2)
        encode()
        state = buffers.arena.unpack_slot(int(buffers.diffusion_state_rows[slot, 0]))
        assert state["uncond_text_length"].item() == (5 if edit else 2)
        assert state["cond_mrope_offset"].item() != state["uncond_mrope_offset"].item()
        for name in _PLANES:
            state[name].fill_(float("nan"))


def _submit(buffers, lane, slot, step, total_steps):
    buffers.row_slot_ids[lane] = slot
    buffers.row_generations[lane] = 11 + slot
    buffers.diffusion_sampling_seed[lane] = _SEEDS[slot]
    buffers.diffusion_step_count[lane] = total_steps
    buffers.diffusion_step_index[lane] = step
    buffers.guidance_scale[lane] = (6.0, 12.0, 1.0, 3.5)[slot]
    buffers.image_width[lane], buffers.image_height[lane] = _CANVASES[slot % 2]


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("seed,counts", [(314, (5, 4, 1, 3)), (771122, (35, 50, 1, 5))])
@torch.no_grad()
def test_mixed_cfg_trajectory_matches_serial(width, seed, counts):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _tiny_cosmos3_transformer(num_hidden_layers=1)
        batch, serial = _buffers(), _buffers()
        _encode(model, batch, width)
    serial.arena.backing.copy_(batch.arena.backing)
    params = replace(RECIPE.parameters, max_concurrency=4, max_denoise_batch=width)
    config = bootstrap.PreparationConfig(parameters=params)
    denoisers = {
        8: Cosmos3SuperDenoiser(model, width=32, height=16, text_seq_len=8, resolutions=_CANVASES,
                               max_steps=max(counts), vae_spatial_compression=4),
        16: Cosmos3SuperDenoiser(model, width=32, height=32, text_seq_len=8, max_steps=5, vae_spatial_compression=4),
    }
    graphs = {name: (fwd, sig) for name, fwd, sig in bootstrap._denoise_graphs(denoisers, batch, config)}
    assert set(graphs) == {f"denoise_b{b}_p{p}" for b in (1, 2, 4) if b <= width for p in (8, 16)}
    denoise, signature = graphs[f"denoise_b{width}_p8"]
    assert (signature.batch_capacity, signature.token_capacity) == (width, 8)
    bindings = contract.graph_contracts(
        {"denoise": signature}, {signature.kind: bootstrap._super_diffusion_contract_inputs(signature.kind)},
        continuation=contract.state_view("diffusion_state_pool", batch.arena.layout.row_bytes),
    )[0]
    indexing = {v["buffer"]: v["indexing"] for v in bindings["inputs"]}
    assert indexing["diffusion_state_rows"] == pb.REQUEST_ROW
    assert all(indexing[k] == pb.SUBMISSION_ROW for k in ("guidance_scale", "diffusion_step_index", "diffusion_sampling_seed"))
    single = bootstrap._SuperDiffusionDenoiseForward(
        denoisers[8], serial, patch_tokens=8, patch_dim=16, prompt_dtype=torch.bfloat16,
    )
    starts = (0, 1, 1, 0)
    for tick in range(max(starts[i] + counts[i] for i in range(width))):
        slots = [s for s in range(width) if 0 <= tick - starts[s] < counts[s]]
        if tick % 2:
            slots.reverse()
        frame = tick % 2
        batch.frame_index.fill_(frame)
        batch.live_rows.fill_(len(slots))
        batch.submission_sequence.fill_(tick + 2)
        batch.row_slot_ids.fill_(0)  # A padded lane must not overwrite a live slot.
        batch.diffusion_step_index.fill_(999)
        batch.image_width.zero_()
        batch.image_height.zero_()
        expected_records = torch.zeros_like(batch.completion_records[frame])
        previous = batch.completion_records[1 - frame].clone()
        for lane, slot in enumerate(slots):
            step = tick - starts[slot]
            _submit(batch, lane, slot, step, counts[slot])
            _submit(serial, 0, slot, step, counts[slot])
            serial.submission_sequence.fill_(tick + 2)
            single()
            expected_records[slot] = serial.completion_records[0, slot]
            assert expected_records[slot, 5] == STATUS_RUNNING
            assert expected_records[slot, 2:4].tolist() == [step + 1, step + 1]
            row = serial.arena.unpack_slot(int(serial.diffusion_state_rows[slot, 0]))
            assert all(torch.isfinite(row[name][:8]).all() for name in _PLANES)
        denoise()
        assert torch.equal(batch.arena.backing, serial.arena.backing)
        assert torch.equal(batch.completion_records[frame], expected_records)
        assert torch.equal(batch.completion_records[1 - frame], previous)

    batch.live_rows.fill_(width)
    batch.row_slot_ids[:] = torch.tensor([-1, 4, 2, 3])
    batch.diffusion_state_rows[:, 0] = torch.tensor([3, 1, 0, 5])
    denoise()
    assert torch.equal(batch.arena.backing, serial.arena.backing)
    assert not batch.completion_records[0].any()
