# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-rank Qwen-Image-2.1 placement and exact serial CFG trajectory comparisons."""

from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    _DecodeGraphForward,
    _DenoiseGraphForward,
    _EncodeGraphForward,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.qwen_image_21.bootstrap import (
    PreparationConfig,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
    QwenImage21Decoder,
    QwenImage21Denoiser,
    QwenImage21PrefixEncoder,
    compute_drop_idx,
    unconditional_prompt_ids,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    RECIPE,
    CFGParallelParameters,
)
from tests.test_qwen_image_21 import (
    _assert_completion_record,
    _build_synthetic_models,
    _build_synthetic_tokenizer,
    _SyntheticProcessor,
)


def test_cfg_placement_and_replica_costs(tmp_path):
    turbo, base = RECIPE.checkpoints
    gpus = tuple(Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(2))
    context = ParameterContext(recipe=RECIPE, checkpoint=base, defaults=RECIPE.parameters)
    for checkpoint in (turbo, base):
        single = plan(RECIPE, checkpoint, gpus)
        assert single.world_size == 1 and single.costs == RECIPE.ranks[1]
        assert "cfg_parallel" not in {k for k, _, _ in single.parameters.manifest_parameters(context)}
        assert "--cfg-parallel" not in single.parameters.reproduction_args(context)

    config = tmp_path / "config.toml"
    config.touch()
    args = parse_args(
        ["export", base.alias, "--config", str(config), "--gpus", "0,1", "--cfg-parallel"], recipes=recipes()
    )
    params = resolve_parameters(resolve(base.alias), args)
    pair = plan(RECIPE, base, gpus, selected=(0, 1), parameters=params)
    assert (pair.world_size, pair.pages, pair.snapshots) == (2, 0, 0)
    assert pair.weights_bytes == base.device_bytes == single.weights_bytes
    assert pair.costs.state_row_bytes == single.costs.state_row_bytes
    assert pair.costs.graph_bytes > single.costs.graph_bytes
    assert "--cfg-parallel" in pair.parameters.reproduction_args(context)
    assert {k: v for k, _, v in pair.parameters.manifest_parameters(context)}["cfg_parallel"] is True
    large = replace(params, max_text_tokens=512, resolutions=replace(params.resolutions, catalog="2048x2048"))
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(512, 32, 2, 32, 128), latent_shape=(128 * 128, 64)
    )
    assert plan(RECIPE, base, gpus, parameters=large).costs.state_row_bytes == layout.row_bytes
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, base, gpus, selected=(0, 1))
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, base, gpus, parameters=params, selected=(0,))
    with pytest.raises(UsageError, match="--cfg-parallel"):
        plan(RECIPE, turbo, gpus, parameters=params)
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


@torch.no_grad()
def _trajectory(rank, tmp_path):
    torch.manual_seed(731)
    params = replace(RECIPE.parameters, guidance=CFGParallelParameters(cfg_parallel=True))
    config = PreparationConfig(parameters=params)
    assert config.rank_device(rank, dist.group.WORLD, None) == rank
    with pytest.raises(ValueError, match="control group"):
        config.rank_device(1 - rank, dist.group.WORLD, None)

    tok_dir = tmp_path / f"processor-{rank}"
    tokenizer, hf_tokenizer = _build_synthetic_tokenizer(tok_dir)
    text, transformer, vae = _build_synthetic_models(dtype=torch.bfloat16)
    pipe = QwenImage21Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=text,
        processor=_SyntheticProcessor(hf_tokenizer), transformer=transformer,
    )
    drop = compute_drop_idx(tok_dir)
    encoder = QwenImage21PrefixEncoder(text, transformer, drop_idx=drop, max_prefix_tokens=32)
    ids = unconditional_prompt_ids(tok_dir, drop_idx=drop, max_tokens=32)
    assert ids == tokenizer.encode(pipe.prompt_template_t2i.format(" "), add_special_tokens=False).ids
    fixed = torch.tensor(ids) if rank == 1 else None
    geometry = {
        "width": 32, "height": 16, "resolutions": ((32, 16), (16, 32)), "num_steps": 4,
        "max_text_tokens": 32, "drop_idx": drop, "vae_spatial_compression": 4,
    }
    specs = [DiffusionResolutionSpec(w, h, 32) for w, h in geometry["resolutions"]]
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=(32, 2, 2, 4, 16), latent_shape=(32, 4))
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=2, max_text_tokens=32, layout=layout, resolutions=specs, device=torch.device("cpu")
    )
    buffers.arena.backing[1].fill_(71)
    untouched = buffers.arena.backing[:2].clone()
    buffers.row_slot_ids[0] = 0
    buffers.request_state_rows[0, 0] = 2
    buffers.live_rows.fill_(1)
    buffers.row_generations[0] = 7
    buffers.diffusion_step_count.fill_(4)
    row = buffers.arena.unpack_slot(2)
    scale_buffer = torch.ones(buffers.slots)
    gathered = []

    def gather(local):
        assert local.dtype == torch.bfloat16 and local.shape == (1, 32, 4)
        pair = local.new_empty((2, 32, 4))
        dist.all_gather_into_tensor(pair, local)
        gathered.append(pair)
        return pair

    serial = QwenImage21Denoiser(transformer, **geometry)
    parallel = QwenImage21Denoiser(transformer, **geometry, gather_predictions=gather)
    encode = _EncodeGraphForward(
        encoder, buffers, token_capacity=32, max_text_tokens=32, prompt_dtype=torch.bfloat16, fixed_prompt_ids=fixed
    )
    denoise = _DenoiseGraphForward(
        parallel, buffers, patch_tokens=32, patch_dim=4, max_text_tokens=32, text_embed_dim=24,
        prompt_dtype=torch.bfloat16, parameters={"true_cfg_scale": scale_buffer},
    )
    projections = []
    transformer.proj_out.register_forward_hook(lambda module, args, output: projections.append(output))

    def check_completion(consumed, generated, status):
        _assert_completion_record(
            buffers.completion_records, frame=int(buffers.frame_index[0]), slot=0, generation=7,
            sequence=int(buffers.submission_sequence[0]), consumed=consumed, generated=generated, status=status,
        )
        assert torch.equal(buffers.arena.backing[:2], untouched)

    results = []
    for seed, spec, scale, prompt in (
        (17, specs[0], 4.0, "a red fox"), (17 + 2**40, specs[0], 4.0, "a red fox"),
        (17, specs[0], 4.0, "a red fox"), (17, specs[0], 1.0, "a red fox"),
        (0, specs[1], 10.0, "blue owl"), (23, specs[1], 2.75, "a red fox jumps over snow"),
    ):
        tokens = tokenizer.encode(pipe.prompt_template_t2i.format(prompt), add_special_tokens=False).ids
        buffers.token_ids.fill_(37)
        buffers.token_ids[:len(tokens)] = torch.tensor(tokens)
        buffers.query_lengths[0] = len(tokens)
        buffers.sampling_seed[0] = seed
        buffers.image_width[0] = spec.width
        buffers.image_height[0] = spec.height
        buffers.submission_sequence.add_(1)
        scale_buffer[0] = scale
        row["latents"].fill_(float("nan"))
        encode()
        check_completion(len(tokens), 0, STATUS_RUNNING)
        assert row["step_index"].item() == 0 and row["seed"].item() == seed
        conditional = encoder(torch.tensor([tokens + [0] * (32 - len(tokens))]))
        unconditional = torch.zeros_like(conditional)
        unconditional[:, :len(ids)] = encoder(torch.tensor([ids]))
        assert row["text_length"].item() == (len(tokens), len(ids))[rank]
        assert torch.equal(row["prompt_embeds"], (conditional, unconditional)[rank][0])
        expected = philox_normal((1, 32, 4), seed)
        for step in range(4):
            buffers.frame_index.fill_(step % 2)
            buffers.submission_sequence.add_(1)
            buffers.diffusion_step_index.fill_(step)
            kwargs = {"image_width": buffers.image_width[:1], "image_height": buffers.image_height[:1]}
            cond = serial.predict_velocity(expected, conditional, step, text_length=torch.tensor([len(tokens)]), **kwargs)
            uncond = serial.predict_velocity(expected, unconditional, step, text_length=torch.tensor([len(ids)]), **kwargs)
            if scale == 1:
                expected = serial(expected, conditional, step, text_length=torch.tensor([len(tokens)]), **kwargs)
            else:
                expected = serial.schedule.step(expected, uncond + scale * (cond - uncond), step, out_dtype=torch.float32)
            projections.clear()
            gathered.clear()
            denoise()
            assert len(projections) == len(gathered) == 1
            assert torch.equal(projections[0], (cond, uncond)[rank])
            assert torch.equal(gathered[0], torch.cat((cond, uncond)))
            assert torch.equal(row["latents"].view(torch.int32), expected[0].view(torch.int32))
            assert row["step_index"].item() == step + 1
            check_completion(step + 1, step + 1, STATUS_RUNNING)
        results.append(expected.clone())
        decoder = QwenImage21Decoder(vae, width=spec.width, height=spec.height, squeeze_batch=False)
        decode = _DecodeGraphForward(decoder, buffers, resolution=spec, patch_dim=4)
        buffers.submission_sequence.add_(1)
        decode()
        check_completion(4, 4, STATUS_FINISHED)
        assert torch.equal(buffers.rgb_outputs[spec.output_buffer_name], decoder(expected))

    assert torch.equal(results[0], results[2])
    assert not torch.equal(results[0], results[1])
    assert not torch.equal(results[0], results[3])
    snapshot = buffers.arena.backing.clone()
    for live, slot in ((0, 0), (1, -1), (1, buffers.slots)):
        buffers.live_rows.fill_(live)
        buffers.row_slot_ids[0] = slot
        gathered.clear()
        encode()
        denoise()
        assert len(gathered) == 1
        assert torch.equal(buffers.arena.backing, snapshot)
        assert not buffers.completion_records[buffers.frame_index.item(), :, 5].any()


def _worker(rank, tmp_path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        _trajectory(rank, tmp_path)
    finally:
        dist.destroy_process_group()


def test_two_rank_cfg_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2)
