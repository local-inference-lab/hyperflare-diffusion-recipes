# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline language projection selection, precision and capacity tests."""

import argparse
from dataclasses import replace

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit
import pytest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3Model

from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear, quantize_diffusion_linears
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import ZImageTurboTextEncoder


# Per-layer dimensions of the seven retained language projections, independent of the planner.
ENCODERS = {
    "minimax-h3-image": (50, 5120, 8192, 1024, 25600),
    "qwen-image-2.1": (36, 4096, 4096, 1024, 12288),
    "qwen-image-2.1-turbo": (36, 4096, 4096, 1024, 12288),
    "qwen-image-edit-2509": (28, 3584, 3584, 512, 18944),
    "z-image-turbo": (35, 2560, 4096, 1024, 9728),
}


@pytest.mark.parametrize("alias", ENCODERS)
@pytest.mark.parametrize("dit,text,expected", [
    ("bf16", None, "bf16"), ("mxfp8", None, "mxfp8"), ("mxfp8", "auto", "mxfp8"),
    ("bf16", "mxfp8", "mxfp8"), ("mxfp8", "bf16", "bf16"),
])
def test_cli_and_resident_weights(alias, dit, text, expected):
    model = resolve(alias)
    recipe, checkpoint = model.recipe, model.checkpoint
    defaults = recipe.parameters
    context = ParameterContext(recipe=recipe, checkpoint=checkpoint, defaults=defaults, root=defaults)
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    argv = ["--quantization", dit]
    if text is not None:
        argv.extend(["--text-encoder-quantization", text])
    params = defaults.resolve(parser.parse_args(argv), None, alias, context)
    assert params.text_encoder_quantization == expected
    assert params.to_dict(context)["text_encoder_quantization"] == expected
    replay = params.reproduction_args(context)
    assert replay[replay.index("--text-encoder-quantization") + 1] == expected
    gpu = Gpu(index=0, name="RTX PRO 6000", uuid="GPU-0", total_bytes=96 << 30,
              free_bytes=94 << 30, capability=(12, 0))
    planned = fit(recipe, checkpoint, (gpu,), parameters=params)
    layers, hidden, query, kv, inner = ENCODERS[alias]
    elements = layers * sum(hidden * width for width in (query, kv, kv, query, inner, inner, inner))
    bf16 = recipe.weights_bytes(checkpoint, 1, replace(params, text_encoder_quantization="bf16"))
    assert planned.weights_bytes == bf16 - (elements // 32 * 31 if expected == "mxfp8" else 0)
    if dit == "bf16":
        assert bf16 == checkpoint.device_bytes
    else:
        assert bf16 < checkpoint.device_bytes
        if expected == "mxfp8":
            assert planned.fits
    with pytest.raises(UsageError, match="--text-encoder-quantization"):
        replace(params, text_encoder_quantization="nvfp4").validate(context)


def test_only_retained_aligned_language_projections_are_replaced():
    text = Qwen3Model(Qwen3Config(
        vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )).bfloat16()
    encoder = ZImageTurboTextEncoder(text)
    encoder.visual = nn.ModuleDict({"patch_embed": nn.Linear(128, 128), "merger": nn.Linear(128, 128)}).bfloat16()
    encoder.lm_head = nn.Linear(128, 64).bfloat16()
    encoder.layers[1].self_attn.k_proj = nn.Linear(127, 64).bfloat16()
    encoder.layers[1].self_attn.v_proj = nn.Linear(128, 63).bfloat16()
    encoder.layers[0].mlp.adapter = nn.Linear(128, 128).bfloat16()
    untouched = (encoder.embed_tokens, encoder.visual, encoder.lm_head, encoder.layers[0].input_layernorm,
                 encoder.layers[1].self_attn.k_proj, encoder.layers[1].self_attn.v_proj,
                 encoder.layers[0].mlp.adapter, text.layers[-1])
    weights = [p for module in untouched for p in module.parameters()]
    params = resolve("z-image-turbo").recipe.parameters
    quantize_diffusion_linears(replace(params, text_encoder_quantization="mxfp8"), encoder, device=torch.device("cpu"))
    converted = {name for name, mod in encoder.named_modules() if isinstance(mod, MXFP8Linear)}
    assert converted == {
        f"layers.{idx}.{projection}" for idx in range(2) for projection in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
        ) if not (idx == 1 and projection in ("self_attn.k_proj", "self_attn.v_proj"))
    }
    assert all(p.dtype == torch.bfloat16 for p in weights)
    assert [id(p) for module in untouched for p in module.parameters()] == list(map(id, weights))
    assert encoder.layers[0].self_attn.q_proj.mxfp8_weight.weight.values.dtype == torch.float8_e4m3fn
