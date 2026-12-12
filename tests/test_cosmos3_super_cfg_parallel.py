# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-rank Cosmos3-Super placement, sampling and committed UniPC trajectories."""

import os
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan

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
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.cosmos3_super.bootstrap import (
    PreparationConfig,
    _SuperDiffusionBuffers,
    _SuperDiffusionDenoiseForward,
    _SuperDiffusionEncodeForward,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.collectives import CFGBranch
from hyperflare_diffusion_recipes.recipes.cosmos3_super.model import (
    Cosmos3SuperDenoiser,
    Cosmos3TextPrefixEncoder,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import (
    PATCH_LATENT_DIM,
    RECIPE,
    CFGParallelParameters,
)


def test_super_cfg_placement(tmp_path):
    checkpoint = RECIPE.checkpoints[0]
    gpus = tuple(Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(2))
    single = plan(RECIPE, checkpoint, gpus)
    assert single.world_size == 1
    context = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, defaults=RECIPE.parameters)
    assert "cfg_parallel" not in {k for k, _, _ in single.parameters.manifest_parameters(context)}
    config = tmp_path / "config.toml"
    config.touch()
    args = parse_args(
        ["export", checkpoint.alias, "--config", str(config), "--gpus", "0,1", "--cfg-parallel"], recipes=recipes()
    )
    params = resolve_parameters(resolve(checkpoint.alias), args)
    pair = plan(RECIPE, checkpoint, gpus, selected=(0, 1), parameters=params)
    assert pair.world_size == 2 and pair.pages > 0 and pair.snapshots > 0
    assert pair.weights_bytes == single.weights_bytes == checkpoint.device_bytes
    assert pair.costs.page_bytes == single.costs.page_bytes
    assert pair.costs.state_row_bytes == single.costs.state_row_bytes
    assert pair.costs.graph_bytes > single.costs.graph_bytes
    assert "--cfg-parallel" in pair.parameters.reproduction_args(context)
    assert {k: v for k, _, v in pair.parameters.manifest_parameters(context)}["cfg_parallel"] is True
    assert not fit(RECIPE, checkpoint, gpus, parameters=replace(params, quantization="bf16")).fits
    large = replace(params, max_concurrency=4, max_text_tokens=2048)
    assert fit(RECIPE, checkpoint, gpus, parameters=large).graph_bytes > pair.graph_bytes
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, checkpoint, gpus, selected=(0, 1))
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, checkpoint, gpus, selected=(0,), parameters=params)
    with pytest.raises(UsageError, match="local"):
        replace(params, multi_host=True).validate(context)
    with pytest.raises(UsageError, match="SM120"):
        params.validate(replace(context, world_size=2, gpus=(gpus[0], replace(gpus[1], capability=(10, 3)))))
    with pytest.raises(ValueError, match="BF16"):
        PreparationConfig(parameters=params, dtype=torch.float32)
    with pytest.raises(ValueError, match="control group"):
        PreparationConfig(parameters=params).rank_device(0, None, None)
    with pytest.raises(ValueError, match="rank"):
        PreparationConfig(parameters=params).rank_device(2, None, None)


def _buffers():
    prompt = (8, 1, 2, 2, 64)
    latent = (8, PATCH_LATENT_DIM)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt, latent_shape=latent,
        extra_regions=(
            ("uncond_prompt_embeds", prompt, torch.bfloat16), ("uncond_text_length", (1,), torch.int32),
            ("cond_mrope_offset", (1,), torch.int32), ("uncond_mrope_offset", (1,), torch.int32),
            ("last_sample", latent, torch.float32), ("model_output_0", latent, torch.float32),
            ("model_output_1", latent, torch.float32),
        ),
    )
    arena = DiffusionStateArena.allocate(layout, 3, "cpu")
    arena.backing[1].fill_(57)
    return _SuperDiffusionBuffers(
        frame_index=torch.tensor([0]), submission_sequence=torch.tensor([9]),
        completion_records=torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        row_slot_ids=torch.tensor([0, -1]), row_generations=torch.tensor([7, 0]), live_rows=torch.tensor([1]),
        diffusion_state_rows=torch.tensor([[2], [1]], dtype=torch.int32),
        diffusion_token_ids=torch.tensor([2, 3, 4, 5, 6, 7, 8, 0]), diffusion_query_lengths=torch.tensor([7]),
        diffusion_positions=torch.arange(8, dtype=torch.int32)[:, None].repeat(1, 3),
        diffusion_vision_token_indices=torch.full((8,), -1, dtype=torch.int32), diffusion_sampling_seed=torch.tensor([0]),
        image_width=torch.tensor([32]), image_height=torch.tensor([16]), diffusion_step_count=torch.tensor([35]),
        diffusion_step_index=torch.tensor([0]), guidance_scale=torch.tensor([6.0]), arena=arena, rgb_outputs={},
    )


@torch.no_grad()
def _trajectory(rank):
    torch.manual_seed(314)
    config = PreparationConfig(parameters=replace(RECIPE.parameters, guidance=CFGParallelParameters(cfg_parallel=True)))
    assert config.rank_device(rank, dist.group.WORLD, None) == rank
    with pytest.raises(ValueError, match="control group"):
        config.rank_device(1 - rank, dist.group.WORLD, None)
    pairs = []

    def gather(local):
        assert local.dtype == torch.bfloat16 and local.shape[0] == 1 and local.shape[2] == PATCH_LATENT_DIM
        pair = local.new_empty((2, *local.shape[1:]))
        dist.all_gather_into_tensor(pair, local)
        pairs.append(pair)
        return pair

    branch = CFGBranch(rank, gather)
    root = (torch.tensor([0, 65537, 100001, -1], dtype=torch.int32), torch.tensor([True, False, True, False]),
            torch.tensor([-0.0, 0.5, -1.5, float("-inf")]), torch.arange(4, dtype=torch.float32)[:, None])
    sample = tuple(torch.zeros_like(t) if rank else t.clone() for t in root)
    branch.broadcast_sample(sample)
    for actual, expected in zip(sample, root, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    model = Cosmos3OmniTransformer(
        num_hidden_layers=1, hidden_size=128, intermediate_size=256, head_dim=64, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=512, rope_axes_dim=(12, 10, 10), latent_channel=48,
        latent_patch_size=2, patch_latent_dim=PATCH_LATENT_DIM,
    ).eval()
    inv_freq = model.rotary_emb.inv_freq.clone()
    model.bfloat16()
    model.time_embedder.float()
    model.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    geometry = {
        "width": 32, "height": 16, "text_seq_len": 8, "resolutions": ((32, 16), (16, 32)), "vae_spatial_compression": 4,
    }
    serial = Cosmos3SuperDenoiser(model, **geometry)
    parallel = Cosmos3SuperDenoiser(model, **geometry, branch=branch)
    b = _buffers()
    vision = VisionState(
        TextBatchInputs.allocate(8, 1, "cpu", capacity=2), PrefillVisionInputs.allocate(8, "cpu"),
        DeviceRequestState.allocate("cpu", vocab_size=512, capacity=2), features=2, hidden=256,
    )
    vision.arena.normal_()
    vision.generation[0] = 7
    vision.count[0] = 2
    encode = _SuperDiffusionEncodeForward(
        Cosmos3TextPrefixEncoder(model, max_text_tokens=8), b, token_capacity=8, max_text_tokens=8,
        prompt_dtype=torch.bfloat16, empty_negative_body_ids=(2, 9), vision_end_id=5,
        empty_turn_tail_ids=(9,), vision_state=vision, deepstack_layers=1,
    )
    denoise = _SuperDiffusionDenoiseForward(
        parallel, b, patch_tokens=8, patch_dim=PATCH_LATENT_DIM, prompt_dtype=torch.bfloat16
    )
    predictions = []
    model.proj_out.register_forward_hook(lambda module, args, result: predictions.append(result))
    untouched = b.arena.backing[:2].clone()
    state = b.arena.unpack_slot(2)
    planes = ("latents", "last_sample", "model_output_0", "model_output_1")
    results = []
    for seed, width, scale, edit, steps in (
        (17, 32, 6.0, False, 35), (17 + 2**40, 32, 6.0, False, 35), (17, 32, 6.0, False, 35),
        (0, 16, 1.0, True, 1), (23, 16, 12.0, True, 50),
    ):
        b.diffusion_sampling_seed.fill_(seed)
        b.image_width.fill_(width)
        b.image_height.fill_(48 - width)
        b.guidance_scale.fill_(scale)
        b.diffusion_step_count.fill_(steps)
        vision.feature_slot.fill_(0 if edit else -1)
        if edit:
            b.diffusion_vision_token_indices[1:3] = torch.arange(2)
        encode()
        assert state["uncond_text_length"].item() == (5 if edit else 2)
        assert state["cond_mrope_offset"].item() != state["uncond_mrope_offset"].item()
        for name in planes:
            state[name].fill_(float("nan"))
        initial = philox_normal((1, 8, PATCH_LATENT_DIM), seed)
        expected = (initial, *(torch.zeros_like(initial) for _ in range(3)))
        for step in range(steps):
            b.frame_index.fill_(step % 2)
            b.diffusion_step_index.fill_(step)
            predictions.clear()
            pairs.clear()
            expected = serial(
                expected[0], state["prompt_embeds"][None], state["uncond_prompt_embeds"][None], *expected[1:],
                b.diffusion_step_index, b.diffusion_step_count, guidance_scale=b.guidance_scale,
                cond_text_length=state["text_length"], uncond_text_length=state["uncond_text_length"],
                cond_mrope_offset=state["cond_mrope_offset"], uncond_mrope_offset=state["uncond_mrope_offset"],
                image_width=b.image_width, image_height=b.image_height,
            )
            assert len(predictions) == 2 and not torch.equal(*predictions)
            denoise()
            assert len(predictions) == 3 and torch.equal(predictions[2], predictions[rank])
            assert len(pairs) == 1 and torch.equal(pairs[0], torch.cat(predictions[:2]))
            for name, reference in zip(planes, expected, strict=True):
                assert torch.isfinite(reference).all()
                assert torch.equal(state[name].view(torch.uint8), reference[0].view(torch.uint8))
            assert state["step_index"].item() == step + 1 and state["seed"].item() == seed
            assert b.completion_records[step % 2, 0, 5].item() == STATUS_RUNNING
            assert torch.equal(b.arena.backing[:2], untouched)
        results.append(state["latents"].clone())
    assert torch.equal(results[0], results[2]) and not torch.equal(results[0], results[1])
    snapshot = b.arena.backing.clone()
    for live, slot in ((0, 0), (1, -1), (1, 2)):
        b.live_rows.fill_(live)
        b.row_slot_ids[0] = slot
        pairs.clear()
        denoise()
        assert len(pairs) == 1 and torch.equal(snapshot, b.arena.backing)
        assert not b.completion_records[b.frame_index.item(), :, 5].any()


def test_super_two_rank_cfg_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    rendezvous = (tmp_path / "gloo").as_uri()
    with subprocess.Popen([sys.executable, __file__, "1", rendezvous]) as peer:
        try:
            subprocess.run([sys.executable, __file__, "0", rendezvous], check=True, timeout=90)
            assert peer.wait(timeout=30) == 0
        finally:
            if peer.poll() is None:
                peer.kill()


if __name__ == "__main__":
    torch.set_num_threads(1)
    rank = int(sys.argv[1])
    dist.init_process_group("gloo", init_method=sys.argv[2], rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        _trajectory(rank)
    finally:
        dist.destroy_process_group()
