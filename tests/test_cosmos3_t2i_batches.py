# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3 distilled denoising with mixed image shapes, schedules and omni request slots."""

from dataclasses import replace

import pytest
import torch
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.components.completion import CompletionOutputs
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as pb

from hyperflare_diffusion_recipes.components.omni_text import TextBatchInputs
from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i import bootstrap
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.model import (
    Cosmos3DistilledDenoiser,
    Cosmos3TextPrefixEncoder,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import RECIPE
from tests.test_cosmos3_t2i import _tiny_cosmos3_transformer


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_export_denoise_capacity(batch, tmp_path):
    checkpoint = RECIPE.checkpoints[0]
    ctx = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, defaults=RECIPE.parameters)
    config = tmp_path / "config.toml"
    config.touch()

    def options(*flags):
        args = parse_args(["export", checkpoint.alias, "--config", str(config), *flags], recipes=(RECIPE,))
        return resolve_parameters(resolve(checkpoint.alias), args)

    params = options("--max-denoise-batch", str(batch))
    manifest = params.manifest_parameters(ctx)
    repro = params.reproduction_args(ctx)
    assert options(*repro) == params
    if batch == 1:
        assert params == options()
        assert "--max-denoise-batch" not in repro
        assert "max_denoise_batch" not in params.to_dict(ctx)
        assert all(key != "max_denoise_batch" for key, _, _ in manifest)
    else:
        assert ("max_denoise_batch", ParameterScope.COMBINE, batch) in manifest
        assert params.to_dict(ctx)["max_denoise_batch"] == batch
        assert repro[repro.index("--max-denoise-batch") + 1] == str(batch)
    costs = RECIPE.ranks[1]
    assert params.adjust_rank_costs(costs, ctx) == replace(costs, graph_bytes=batch * costs.graph_bytes)
    config = bootstrap.PreparationConfig(parameters=params)
    assert bootstrap._max_gemm_tokens(config, 1024) == 1024 * batch
    assert bootstrap._max_gemm_tokens(config, 64) == 512
    if hasattr(params, "diffusion_prefix"):
        compact = replace(config, parameters=replace(params, diffusion_prefix="recompute"))
        assert bootstrap._max_gemm_tokens(compact, 64) == 512 * batch


@pytest.mark.parametrize("batch,concurrency", [(-1, 4), (0, 4), (3, 4), (8, 8), (True, 4), (2.0, 4), (2, 1), (4, 3)])
def test_invalid_batch_before_capture(batch, concurrency):
    params = replace(RECIPE.parameters, max_denoise_batch=batch, max_concurrency=concurrency)
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(ParameterContext(recipe=RECIPE))
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        bootstrap.PreparationConfig(parameters=params)


def test_batched_denoise_requires_one_rank():
    with pytest.raises(UsageError, match="single-GPU"):
        replace(RECIPE.parameters, max_denoise_batch=2).validate(ParameterContext(recipe=RECIPE, world_size=2))


_CANVASES = ((64, 32), (32, 64))


def _denoiser(transformer, canvases):
    return Cosmos3DistilledDenoiser(
        transformer, width=canvases[0][0], height=canvases[0][1], text_seq_len=32,
        resolutions=canvases, vae_spatial_compression=4,
    )


@torch.no_grad()
def test_mixed_canvas_and_step_noise_match_single_image_streams():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        transformer = _tiny_cosmos3_transformer()
        latents = torch.randn(4, 32, 16)
        kv = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32)(torch.randint(1, 64, (4, 32)))
    denoiser = _denoiser(transformer, _CANVASES)
    seeds = torch.tensor([17, 17 + 2**40, -1, 0])
    steps = torch.tensor([1, 1, 0, 3], dtype=torch.int32)
    lengths = torch.tensor([32, 23, 11, 7])
    canvases = _CANVASES * 2
    widths, heights = zip(*canvases)
    actual = denoiser(
        latents, kv, steps, seed=seeds, text_length=lengths,
        image_width=torch.tensor(widths), image_height=torch.tensor(heights),
    )
    for i, canvas in enumerate(canvases):
        single = _denoiser(transformer, (canvas,))
        x = latents[i : i + 1]
        velocity = single.predict_velocity(x, kv[i : i + 1], steps[i], text_length=lengths[i])
        noise = philox_normal(x.shape, seeds[i], subsequence=steps[i].long() + 1)
        expected = single.sde_step(x, velocity, steps[i], noise=noise)
        torch.testing.assert_close(actual[i], expected[0], atol=1e-5, rtol=1e-5)


def _omni_stages(transformer, *, recompute=False):
    cfg = transformer.config
    dtype = transformer.proj_in.weight.dtype
    text = TextBatchInputs.allocate(64, 2, "cpu", capacity=4)
    text.request_state_rows.fill_(37)
    completion = CompletionOutputs.allocate((2, 4, COMPLETION_RECORD_FIELDS), device="cpu")
    # Both orientations occupy only the first 32 patches of the maximum-size row.
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(32,) if recompute else (32, cfg.num_hidden_layers, 2, cfg.num_key_value_heads, cfg.head_dim),
        prompt_dtype=torch.int32 if recompute else dtype, latent_shape=(64, cfg.patch_latent_dim),
    )
    buffers = bootstrap._OmniDiffusionBuffers(
        frame_index=torch.tensor([0], dtype=torch.int32), submission_sequence=torch.tensor([13]),
        completion_records=completion.records, row_slot_ids=text.row_slot_ids, row_generations=text.row_generations,
        live_rows=text.live_rows, diffusion_state_rows=torch.tensor([[3], [1], [4], [2]], dtype=torch.int32),
        diffusion_token_ids=torch.arange(1, 33, dtype=torch.int32), diffusion_query_lengths=torch.zeros(4, dtype=torch.int32),
        diffusion_sampling_seed=torch.zeros(4, dtype=torch.int64), image_width=torch.zeros(4, dtype=torch.int32),
        image_height=torch.zeros(4, dtype=torch.int32), diffusion_step_count=torch.full((4,), 4, dtype=torch.int32),
        diffusion_step_index=torch.zeros(4, dtype=torch.int32), arena=DiffusionStateArena.allocate(layout, 5, "cpu"),
        rgb_outputs={},
    )
    encoder = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32, prefix_ids=(41, 42), suffix_ids=(43, 44))
    if hasattr(RECIPE.parameters, "diffusion_prefix"):
        encode_options = {"recompute_prefix": recompute}
        denoise_options = {"prefix_encoder": Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32) if recompute else None}
    else:
        encode_options = {"max_text_tokens": 32, "prompt_dtype": dtype}
        denoise_options = {"prompt_dtype": dtype}
    encode = bootstrap._OmniDiffusionEncodeForward(encoder, buffers, token_capacity=32, **encode_options)
    single = bootstrap._OmniDiffusionDenoiseForward(
        _denoiser(transformer, _CANVASES), buffers, patch_tokens=32, patch_dim=cfg.patch_latent_dim, **denoise_options,
    )
    return text, buffers, encode, single


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("recompute", [False, True] if hasattr(RECIPE.parameters, "diffusion_prefix") else [False])
@torch.no_grad()
def test_omni_graphs_match_staggered_serial_replay(batch, dtype, recompute):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        transformer = _tiny_cosmos3_transformer(dtype=dtype)
    text, bufs, encode, single = _omni_stages(transformer, recompute=recompute)
    _, serial, _, serial_step = _omni_stages(transformer, recompute=recompute)
    params = replace(RECIPE.parameters, max_denoise_batch=batch)
    graphs = {name: (forward, sig) for name, forward, sig in single.graphs(params)}
    assert set(graphs) == {f"denoise_b{b}_p32" for b in (1, 2, 4) if b <= batch}
    name = f"denoise_b{batch}_p32"
    forward, sig = graphs[name]
    assert (sig.batch_capacity, sig.token_capacity) == (batch, 32)
    (graph,) = contract.graph_contracts(
        {name: sig}, {sig.kind: bootstrap._omni_diffusion_contract_inputs(sig.kind)},
        continuation=contract.state_view("diffusion_state_pool", bufs.arena.layout.row_bytes),
    )
    bindings = {x["buffer"]: (x["source"], x["indexing"]) for x in graph["inputs"]}
    assert bindings["diffusion_state_rows"] == (pb.LIVE_STATE_ROWS, pb.REQUEST_ROW)
    assert bindings["diffusion_sampling_seed"] == (pb.SAMPLING_SEED, pb.SUBMISSION_ROW)
    assert bindings["diffusion_step_index"] == (pb.DIFFUSION_STEP_INDEX, pb.SUBMISSION_ROW)

    slots = [2, 0, 3, 1][:batch]
    seeds = [17, 17 + 2**40, -1, -(2**63)]
    bufs.live_rows.fill_(1)
    bufs.arena.region("latents")[1:].fill_(float("nan"))
    for i, slot in enumerate(slots):
        bufs.row_slot_ids[0] = slot
        bufs.diffusion_query_lengths[0] = [11, 27, 7, 32][i]
        bufs.diffusion_sampling_seed[0] = seeds[i]
        bufs.diffusion_token_ids.add_(1)
        encode()
    # Submission metadata, not a stale seed or step from the state pool, controls each replay.
    bufs.arena.region("seed")[1:].fill_(99)
    bufs.arena.region("step_index")[1:].fill_(99)
    serial.arena.backing.copy_(bufs.arena.backing)
    serial.live_rows.fill_(1)
    bufs.diffusion_token_ids.fill_(-1)
    bufs.completion_records.fill_(-9)
    for tick in range(4 + batch - 1):
        active = [i for i in range(batch) if 0 <= tick - i < 4]
        if tick % 2:
            active.reverse()
        frame = tick % 2
        bufs.frame_index.fill_(frame)
        bufs.submission_sequence.fill_(100 + tick)
        # An invalid slot can precede a live lane; a padded tail can still name a valid slot.
        offset = int(tick % 2 == 0 and len(active) < batch)
        bufs.live_rows.fill_(len(active) + offset)
        bufs.row_slot_ids.fill_(0)
        bufs.row_slot_ids[:offset].fill_(-1)
        bufs.diffusion_step_index.fill_(999)
        before = bufs.arena.backing.clone()
        records = bufs.completion_records.clone()
        records[frame].zero_()
        for lane, i in enumerate(active, start=offset):
            slot = slots[i]
            step = tick - i
            for target, row in ((bufs, lane), (serial, 0)):
                target.row_slot_ids[row] = slot
                target.row_generations[row] = 70 + slot
                target.diffusion_step_index[row] = step
                target.diffusion_sampling_seed[row] = seeds[i]
                target.image_width[row], target.image_height[row] = _CANVASES[i % 2]
            serial_step()
            records[frame, slot] = torch.tensor([
                70 + slot, 100 + tick, step + 1, step + 1, -1, STATUS_RUNNING, 0, 0, 0, 0, 0, 0, -1, 0, 0, 1, -1,
            ])
        forward()
        expected = replace(bufs.arena, backing=before)
        for i in active:
            state = int(bufs.diffusion_state_rows[slots[i], 0])
            actual = bufs.arena.slot_view(state, "latents")[:32]
            reference = serial.arena.slot_view(state, "latents")[:32]
            torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
            expected.slot_view(state, "latents")[:32].copy_(actual)
            expected.slot_view(state, "step_index").fill_(tick - i + 1)
        assert torch.equal(bufs.arena.backing, before)
        assert torch.equal(bufs.completion_records, records)
        assert (text.request_state_rows == 37).all()

    before = bufs.arena.backing.clone()
    bufs.live_rows.zero_()
    bufs.row_slot_ids.fill_(0)
    bufs.diffusion_step_index.fill_(999)
    forward()
    assert not bufs.completion_records[frame].any()
    assert torch.equal(bufs.arena.backing, before)

    bufs.live_rows.fill_(batch)
    bufs.row_slot_ids[:] = torch.tensor([-1, 4, 2, 3])
    bufs.diffusion_state_rows[:, 0] = torch.tensor([1, 2, 0, 5])
    bufs.diffusion_step_index.fill_(-1)
    forward()
    assert not bufs.completion_records[frame].any()
    assert torch.equal(bufs.arena.backing, before)
