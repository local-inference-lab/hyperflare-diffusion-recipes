# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CFG placement, rank-local prediction and committed Qwen-Image-Edit trajectories."""

import os
import subprocess
import sys
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from diffusers.models.transformers.transformer_qwenimage import (
    QwenImageTransformer2DModel,
)
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan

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
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import (
    PreparationConfig,
    _QwenEditDenoiseForward,
    _QwenEditExecutionBuffers,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
    CFGBranch,
    QwenEditDenoiser,
    QwenEditVisionInputs,
    QwenEditVisionState,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import (
    RECIPE,
    CFGParallelParameters,
)


def test_cfg_parallel_placement_and_replication(tmp_path):
    checkpoint = RECIPE.checkpoints[0]
    gpus = tuple(Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(2))
    single = plan(RECIPE, checkpoint, gpus)
    assert single.world_size == 1
    context = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, defaults=RECIPE.parameters)
    assert "cfg_parallel" not in {key for key, _, _ in single.parameters.manifest_parameters(context)}
    (tmp_path / "config.toml").touch()
    args = parse_args(
        ["export", checkpoint.alias, "--config", str(tmp_path / "config.toml"), "--gpus", "0,1", "--cfg-parallel"],
        recipes=recipes(),
    )
    params = resolve_parameters(resolve(checkpoint.alias), args)
    pair = plan(RECIPE, checkpoint, gpus, parameters=params, selected=(0, 1))
    assert pair.world_size == 2 and pair.pages == 0
    assert RECIPE.weights_bytes(checkpoint, 2, pair.parameters) == checkpoint.device_bytes
    assert pair.costs.state_row_bytes == single.costs.state_row_bytes
    assert pair.costs.graph_bytes > single.costs.graph_bytes
    assert "--cfg-parallel" in pair.parameters.reproduction_args(context)
    assert {k: v for k, _, v in pair.parameters.manifest_parameters(context)}["cfg_parallel"] is True
    large = replace(params, resolutions=replace(params.resolutions, catalog="1536x1536"))
    assert plan(RECIPE, checkpoint, gpus, parameters=large).costs.state_row_bytes > pair.costs.state_row_bytes
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, checkpoint, gpus, selected=(0, 1))
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, checkpoint, gpus, parameters=params, selected=(0,))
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
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(8, 64), latent_shape=(24, 64),
        extra_regions=(
            ("uncond_prompt_embeds", (8, 64), torch.bfloat16),
            ("uncond_text_length", (1,), torch.int32),
            ("ref_latents", (24, 64), torch.bfloat16),
            ("ref_grid", (2,), torch.int32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    arena = DiffusionStateArena.allocate(layout, 3, "cpu")
    arena.backing[1].fill_(71)
    arena.pack_slot(2, {
        "prompt_embeds": torch.randn(8, 64), "text_length": 7,
        "uncond_prompt_embeds": torch.randn(8, 64), "uncond_text_length": 3,
        "ref_latents": torch.randn(24, 64), "ref_grid": torch.tensor([4, 4]),
    })
    return _QwenEditExecutionBuffers(
        frame_index=torch.tensor([0]), submission_sequence=torch.tensor([1]),
        completion_records=torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64),
        request_state_rows=torch.tensor([[2], [1]], dtype=torch.int32), row_slot_ids=torch.tensor([0, -1]),
        row_generations=torch.tensor([7, 0]), live_rows=torch.tensor([1]), sampling_seed=torch.tensor([0, 0]),
        image_width=torch.tensor([96]), image_height=torch.tensor([64]), diffusion_step_count=torch.tensor([4]),
        diffusion_step_index=torch.tensor([0]), true_cfg_scale=torch.tensor([4.0]),
        token_ids=torch.zeros(8, dtype=torch.int32), query_lengths=torch.tensor([7]),
        prefill_positions=torch.zeros((8, 3), dtype=torch.int32), vision_token_indices=torch.full((8,), -1),
        vision_inputs=QwenEditVisionInputs.allocate("cpu", max_patches=4),
        vision_state=QwenEditVisionState.allocate(
            feature_slots=1, request_slots=2, device="cpu", max_vit_tokens=4, text_embed_dim=64, max_ref_tokens=24
        ),
        arena=arena, rgb_outputs={},
    )


@torch.no_grad()
def _trajectory(rank):
    torch.manual_seed(731)
    params = replace(RECIPE.parameters, guidance=CFGParallelParameters(cfg_parallel=True))
    config = PreparationConfig(parameters=params)
    assert config.rank_device(rank, dist.group.WORLD, None) == rank
    with pytest.raises(ValueError, match="control group"):
        config.rank_device(1 - rank, dist.group.WORLD, None)
    dit = QwenImageTransformer2DModel(
        patch_size=2, in_channels=64, out_channels=16, num_layers=2, attention_head_dim=32,
        num_attention_heads=2, joint_attention_dim=64, axes_dims_rope=(8, 12, 12),
    ).bfloat16().eval()
    calls = []

    def gather(local):
        assert local.shape == (1, 24, 64) and local.dtype == torch.bfloat16
        pair = local.new_empty((2, 24, 64))
        dist.all_gather_into_tensor(pair, local)
        calls.append(pair)
        return pair

    geometry = {"resolutions": ((96, 64), (64, 96)), "max_prompt_tokens": 8, "max_ref_tokens": 24}
    serial = QwenEditDenoiser(dit, **geometry)
    parallel = QwenEditDenoiser(dit, **geometry, branch=CFGBranch(rank, gather))
    b = _buffers()
    forward = _QwenEditDenoiseForward(parallel, b, patch_tokens=24, patch_dim=64, prompt_dtype=torch.bfloat16)
    row = b.arena.unpack_slot(2)
    untouched = b.arena.backing[:2].clone()
    predictions = []
    dit.proj_out.register_forward_hook(lambda module, args, output: predictions.append(output))
    results = []
    for seed, width, scale, edit, steps in (
        (17, 96, 4.0, 1, 4), (17 + 2**40, 96, 4.0, 1, 4), (17, 96, 4.0, 1, 4),
        (0, 64, 1.0, 0, 1), (23, 64, 10.0, 0, 4),
    ):
        b.image_width.fill_(width)
        b.image_height.fill_(160 - width)
        b.diffusion_step_count.fill_(steps)
        b.sampling_seed[0] = seed
        b.true_cfg_scale.fill_(scale)
        row["has_ref_image"].fill_(edit)
        row["seed"].fill_(seed)
        row["latents"].fill_(float("nan"))
        expected = philox_normal((1, 24, 64), seed)
        for step in range(steps):
            b.diffusion_step_index.fill_(step)
            b.frame_index.fill_(step % 2)
            predictions.clear()
            calls.clear()
            expected = serial(
                expected, row["ref_latents"][None], row["ref_grid"], row["has_ref_image"],
                row["prompt_embeds"][None], row["text_length"], row["uncond_prompt_embeds"][None],
                row["uncond_text_length"], b.diffusion_step_index, b.diffusion_step_count,
                b.image_width, b.image_height, b.true_cfg_scale,
            )
            assert len(predictions) == 2 and not torch.equal(*predictions)
            forward()
            assert len(predictions) == 3 and torch.equal(predictions[2], predictions[rank])
            assert len(calls) == 1 and torch.equal(calls[0], torch.cat(predictions[:2]))
            assert torch.equal(row["latents"], expected[0])
            assert row["step_index"].item() == step + 1 and row["seed"].item() == seed
            assert b.completion_records[step % 2, 0, 5].item() == STATUS_RUNNING
            assert torch.equal(b.arena.backing[:2], untouched)
        results.append(row["latents"].clone())
    assert torch.equal(results[0], results[2]) and not torch.equal(results[0], results[1])
    snapshot = b.arena.backing.clone()
    for live, slot in ((0, 0), (1, -1), (1, 2)):
        b.live_rows.fill_(live)
        b.row_slot_ids[0] = slot
        calls.clear()
        forward()
        assert len(calls) == 1
        assert torch.equal(b.arena.backing, snapshot)
        assert not b.completion_records[b.frame_index.item(), :, 5].any()


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        _trajectory(rank)
    finally:
        dist.destroy_process_group()


def test_two_rank_cfg_state_and_seed_parity(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    # Run both ranks outside pytest's process group and importlib module namespace.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    rendezvous = (tmp_path / "gloo").as_uri()
    with subprocess.Popen([sys.executable, __file__, "1", rendezvous]) as peer:
        try:
            subprocess.run([sys.executable, __file__, "0", rendezvous], check=True, timeout=60)
            assert peer.wait(timeout=30) == 0
        finally:
            if peer.poll() is None:
                peer.kill()


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2])
