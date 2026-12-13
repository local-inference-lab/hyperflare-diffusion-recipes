# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3-Image projection precision, storage and single-rank planning."""

from dataclasses import replace

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, fit, plan
from ignition.preparation.bootstrap import common_preparation_kwargs
from ignition.preparation.rebuild_manifest import declared_views

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
)
from hyperflare_diffusion_recipes.components.preparation import DiffusionResolutionSpec
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.minimax_h3_image import bootstrap
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDenoiser,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import RECIPE


def _dit():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dit = MiniMaxH3ImageTransformer2DModel(
            num_attention_heads=4, attention_head_dim=32, hidden_size=128, num_layers=1,
            num_refiner_layers=1, ffn_dim=256, in_channels=4, text_dim=24, freq_dim=16,
            time_embed_hidden_dim=128, time_embed_dim=128, rope_freq_dim=4,
        ).eval().bfloat16()
    for name in dit._keep_in_fp32_modules:
        dit.get_submodule(name).float()
    return dit


def test_export_precision_and_rank_selection(tmp_path):
    model = resolve("minimax-h3-image")
    config = tmp_path / "config.toml"
    config.write_text("")

    def parse(*args):
        argv = ["export", "--config", str(config), model.checkpoint.alias, *args]
        return resolve_parameters(model, parse_args(argv, recipes=recipes()))

    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, defaults=RECIPE.parameters)
    default = parse()
    assert default == parse("--quantization", "bf16") == RECIPE.parameters
    assert not any(key == "quantization" for key, _, _ in default.manifest_parameters(ctx))
    packed = parse("--gpus", "0", "--quantization", "mxfp8")
    assert ("quantization", ParameterScope.TARGET_WEIGHT, "mxfp8") in packed.manifest_parameters(ctx)
    assert packed.to_dict() == default.to_dict() | {"quantization": "mxfp8"}
    assert parse(*packed.reproduction_args(ctx)).manifest_parameters(ctx) == packed.manifest_parameters(ctx)
    with pytest.raises(SystemExit):
        parse("--quantization", "fp16")
    with pytest.raises(UsageError, match="quantization"):
        replace(default, quantization="fp16").validate(ctx)

    gpus = tuple(Gpu(i, "SM120", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(4))
    for ranks in (2, 4):
        with pytest.raises(UsageError, match="one rank"):
            plan(RECIPE, model.checkpoint, gpus, selected=tuple(range(ranks)), parameters=packed)
    selected = plan(RECIPE, model.checkpoint, gpus, selected=(0,), parameters=packed)
    assert plan(RECIPE, model.checkpoint, gpus, parameters=packed).world_size == selected.world_size == 1
    kwargs = common_preparation_kwargs(selected, kernel_cache=None, retain_graphs=False)
    assert bootstrap.PreparationConfig(**kwargs).parameters.quantization == "mxfp8"

    with torch.device("meta"):
        dit = MiniMaxH3ImageTransformer2DModel()
    expected = {
        mod for name, mod in dit.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.startswith(("transformer_blocks.", "token_refiner.refiner_blocks."))
    }
    projections = [block.get_submodule(path) for block, path, _ in bootstrap._projection_paths(dit, 512, (4608,))]
    assert set(projections) == expected and len(projections) == len(expected)
    assert all(p.in_features % 128 == p.out_features % 128 == 0 for p in projections)
    elements = sum(p.weight.numel() for p in projections)
    bf16 = fit(RECIPE, model.checkpoint, gpus[:1])
    assert bf16.weights_bytes == model.checkpoint.device_bytes
    assert selected.weights_bytes == bf16.weights_bytes - elements + elements // 32
    assert selected.live_bytes == bf16.live_bytes
    assert selected.graph_bytes > bf16.graph_bytes
    assert selected.fixed_bytes < bf16.fixed_bytes
    assert not bf16.fits and selected.fits


@torch.no_grad()
def test_bf16_keeps_weight_and_trajectory_bytes():
    dit = _dit()
    denoise = MiniMaxH3ImageDenoiser(dit, width=64, height=64, text_seq_len=5)
    generator = torch.Generator().manual_seed(9)
    initial = torch.randn(1, 4, 16, generator=generator)
    text = torch.randn(1, 5, 24, dtype=torch.bfloat16, generator=generator)

    def trajectory():
        latents = initial
        steps = []
        for step in range(6):
            latents = denoise(latents, text, step)
            steps.append(latents)
        return torch.stack(steps).view(torch.uint8)

    before = {k: v.view(torch.uint8).clone() for k, v in dit.state_dict().items()}
    expected = trajectory()
    for params in (RECIPE.parameters, replace(RECIPE.parameters, quantization="bf16")):
        config = bootstrap.PreparationConfig(parameters=params)
        assert bootstrap._prepare_projections(dit, config, (), None) is None
        assert dit.state_dict().keys() == before.keys()
        for key, value in dit.state_dict().items():
            assert torch.equal(value.view(torch.uint8), before[key])
        assert torch.equal(trajectory(), expected)


def test_reject_incompatible_projection_before_conversion():
    dit = _dit()
    final = dit.transformer_blocks[-1].adaln_proj
    final.linear.float()
    before = tuple(dit.parameters())
    with pytest.raises(ValueError, match="BF16 linear at adaln_proj.linear"):
        config = bootstrap.PreparationConfig(parameters=replace(RECIPE.parameters, quantization="mxfp8"))
        bootstrap._prepare_projections(dit, config, (DiffusionResolutionSpec(512, 512, 256),), None)
    assert all(a is b for a, b in zip(before, dit.parameters(), strict=True))
    config = bootstrap.PreparationConfig(parameters=replace(RECIPE.parameters, quantization="mxfp8"), dtype=torch.float16)
    with pytest.raises(ValueError, match="BF16 weights"):
        bootstrap._prepare_projections(dit, config, (), None)


@torch.no_grad()
def test_cpu_mxfp8_reference_payload_and_weight_declaration():
    from b12x._lib.intrinsics.reference import quantize_grouped_mxfp8_torch
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization.mxfp8 import MXFP8Rows, materialize_mxfp8_scale_rows

    dit = _dit()
    pool = MXFP8WorkspacePool("cpu", initial_bytes=256)
    planes = set()
    for block, path, counts in bootstrap._projection_paths(dit, 64, (320, 192)):
        layer = block.get_submodule(path)
        inputs = layer.weight
        rows, cols = inputs.shape
        payload, scales = quantize_grouped_mxfp8_torch(inputs.unsqueeze(0), torch.tensor([rows]))
        values = payload.squeeze(-1).view(torch.float8_e4m3fn)
        packed = MXFP8Rows(values=values, scale_rows=None, scale_mma=scales)
        factors = materialize_mxfp8_scale_rows(packed).float().view(rows, -1, 1)
        recovered = (values.float().view(rows, -1, 32) * factors).view_as(inputs)
        assert (recovered - inputs.float()).norm() < 0.04 * inputs.float().norm()
        assert (values.nbytes + scales.nbytes) * 64 == inputs.nbytes * 33
        planes.update((values.data_ptr(), scales.data_ptr()))
        weight = MXFP8LinearWeight(packed, cols, cols, rows)
        block.set_submodule(path, MXFP8Linear(weight, bias=layer.bias, workspace_pool=pool))
        if path == "adaln_proj.linear":
            assert counts == (1,)
        else:
            assert counts == ((64,) if block in dit.token_refiner.refiner_blocks else (320, 192))

    declaration = bootstrap.declare_minimax_h3_image_weights(torch.nn.Identity(), dit, torch.nn.Identity())
    declared = {tensor.data_ptr() for _, _, tensor, _, _ in declared_views(declaration)}
    assert planes <= declared
    assert pool.buffer.data_ptr() not in declared
    assert all(p.data_ptr() in declared for p in dit.parameters())
