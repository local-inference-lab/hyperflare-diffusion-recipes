# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planner, numerical parity, streaming loader, and CUDA capture tests for FLUX.2-klein-4B."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import io
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request

from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    Flux2KleinPipeline,
    compute_empirical_mu as ref_compute_empirical_mu,
)
from google.protobuf import json_format
from ignition.components.capacity import image_capacity
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.persistent import persistent_empty
from jinja2 import Template
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.components.cosmos3_vision import Cosmos3VisionInputs
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    _DenoiseGraphForward,
    _normalize_device,
    _tensor_in_persistent_storage,
    discover_component_shards,
    move_module_persistent,
    resolution_specs_from_canvas,
    seed_buffers_for_capture,
)
from hyperflare_diffusion_recipes.components.qwen_vision import (
    PreparedQwenVisionGeneration,
    QwenVisionInputs,
    sample_active_canvas_region,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.parameters import PROMPT_ENCODER_RAW_TEXT, DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.flux2_klein import (
    bootstrap as flux2_bootstrap,
    model as flux2_model,
    recipe as flux2_recipe,
)
from hyperflare_diffusion_recipes.recipes.flux2_klein.bootstrap import (
    PreparationConfig,
    build_flux2_edit_contract_and_config,
    build_flux2_edit_runtime_graph_modules,
    declare_flux2_klein_weights,
    extract_flux2_vision_token_ids,
    load_flux2_klein_components,
    load_flux2_vae_streaming,
    prepare_flux2_edit_frontend_and_assets,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.flux2_klein.model import (
    Flux2KleinDecoder,
    Flux2KleinDenoiser,
    Flux2KleinTextEncoder,
    Flux2KleinVisionEncoder,
    build_flux2_latent_ids,
    build_flux2_text_ids,
    compute_empirical_mu,
    flux2_klein_sigmas,
    pack_flux2_latents,
    patchify_flux2_latents,
)
from hyperflare_diffusion_recipes.recipes.flux2_klein.recipe import (
    _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES,
    _FLUX2_KLEIN_4B_VISION_BYTES,
    _FLUX2_KLEIN_4B_VISION_SLOT_BYTES,
    CANVAS_MULTIPLE,
    FLUX2_KLEIN_CHAT_TEMPLATE,
    MAX_REF_LATENT_TOKENS,
    RECIPE,
    VAE_REFERENCE_CANVASES_SMALL,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    Flux2KleinParameters,
)
from tests._paths import find_cached_snapshot, find_flare_bin
from tests.test_e2e_core_serve import _decode_b64_image, _free_port, _http_request, _wait_for_server
from tests.test_preparation_pipeline import _assert_completion_record
from tests.test_qwen_image_edit import _make_qwen_patches_from_rgb, _multipart_edit_request
from tests.test_recipes import _assert_weight_declaration_coverage

FLARE_BIN = find_flare_bin()

ALL_11_DEFAULT_RESOLUTIONS: tuple[tuple[int, int], ...] = tuple(
    (res.width, res.height) for res in RECIPE.parameters.resolutions.parsed()
)

_SYNTH_PAD_ID = 1
_SYNTH_IMAGE_TOKEN_ID = 56
_SYNTH_VIDEO_TOKEN_ID = 57
_SYNTH_VISION_START_ID = 58
_SYNTH_VISION_END_ID = 59
_SYNTH_IM_START_ID = 60
_SYNTH_IM_END_ID = 61
_SYNTH_THINK_START_ID = 62
_SYNTH_THINK_END_ID = 63


def _build_tiny_flux2_modules(
    seed: int = 19,
    *,
    dtype: torch.dtype = torch.bfloat16,
    qwen_hidden_size: int = 64,
    qwen_intermediate_size: int = 128,
    qwen_num_layers: int = 5,
    qwen_num_heads: int = 4,
    qwen_num_kv_heads: int = 2,
    qwen_head_dim: int = 16,
    num_single_layers: int = 2,
    vae_num_blocks: int = 2,
    init_bn: bool = True,
):
    torch.manual_seed(seed)
    qwen_cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=qwen_hidden_size,
        intermediate_size=qwen_intermediate_size,
        num_hidden_layers=qwen_num_layers,
        num_attention_heads=qwen_num_heads,
        num_key_value_heads=qwen_num_kv_heads,
        head_dim=qwen_head_dim,
    )
    qwen3 = Qwen3ForCausalLM(qwen_cfg).to(dtype).eval()
    transformer = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        num_layers=1,
        num_single_layers=num_single_layers,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=3 * qwen_hidden_size,
        timestep_guidance_channels=32,
        mlp_ratio=2.0,
        axes_dims_rope=(8, 8, 8, 8),
        rope_theta=2000,
        eps=1e-6,
        guidance_embeds=False,
    ).to(dtype).eval()
    vae = AutoencoderKLFlux2(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * vae_num_blocks,
        up_block_types=("UpDecoderBlock2D",) * vae_num_blocks,
        block_out_channels=(8,) * vae_num_blocks,
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        use_quant_conv=True,
        use_post_quant_conv=True,
        mid_block_add_attention=False,
        batch_norm_eps=1e-4,
        patch_size=(2, 2),
    ).to(dtype).eval()
    if init_bn:
        with torch.no_grad():
            vae.bn.running_mean.copy_(torch.linspace(-0.4, 0.4, 16, dtype=dtype))
            vae.bn.running_var.copy_(torch.linspace(0.5, 2.0, 16, dtype=dtype))
            vae.bn.num_batches_tracked.fill_(100)
    return qwen3, transformer, vae


def _build_synthetic_flux2_tokenizer_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0, "<|endoftext|>": _SYNTH_PAD_ID}
    words = [
        "user", "assistant", "system", "\n", " ", "make", "the", "sky", "sunset", "red", "fox", "blue", "hat",
    ]
    next_id = 2
    for w in words:
        if w not in vocab:
            vocab[w] = next_id
            next_id += 1
    for i in range(next_id, _SYNTH_IMAGE_TOKEN_ID):
        vocab[f"tok_{i}"] = i
    vocab["<|image_pad|>"] = _SYNTH_IMAGE_TOKEN_ID
    vocab["<|video_pad|>"] = _SYNTH_VIDEO_TOKEN_ID
    vocab["<|vision_start|>"] = _SYNTH_VISION_START_ID
    vocab["<|vision_end|>"] = _SYNTH_VISION_END_ID
    vocab["<|im_start|>"] = _SYNTH_IM_START_ID
    vocab["<|im_end|>"] = _SYNTH_IM_END_ID
    vocab["<think>"] = _SYNTH_THINK_START_ID
    vocab["</think>"] = _SYNTH_THINK_END_ID

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r"\n|\s+", behavior="isolated")
    tok.add_special_tokens(
        [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<think>",
            "</think>",
        ]
    )
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "clean_up_tokenization_spaces": False,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {str(_SYNTH_PAD_ID): {"content": "<|endoftext|>"}},
                "additional_special_tokens": [
                    "<|im_start|>",
                    "<|im_end|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                ],
            }
        ),
        encoding="utf-8",
    )
    return root


def _make_tiny_96x64_denoisers(
    seed: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    text_seq_len: int = 8,
    max_ref_tokens: int = 20,
) -> tuple[Flux2Transformer2DModel, Flux2KleinDenoiser, Flux2KleinDenoiser]:
    _, dit, _ = _build_tiny_flux2_modules(seed=seed, dtype=dtype)
    dit = dit.to(device).eval()
    common = dict(
        width=96,
        height=64,
        text_seq_len=text_seq_len,
        resolutions=((96, 64), (64, 96)),
        num_steps=4,
    )
    den_t2i = Flux2KleinDenoiser(dit, **common, max_ref_tokens=0).to(device).eval()
    den_uni = Flux2KleinDenoiser(dit, **common, max_ref_tokens=max_ref_tokens).to(device).eval()
    return dit, den_t2i, den_uni


def _make_flux2_reference_scheduler() -> FlowMatchEulerDiscreteScheduler:
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=3.0,
        use_dynamic_shifting=True,
        time_shift_type="exponential",
        base_image_seq_len=256,
        max_image_seq_len=4096,
        base_shift=0.5,
        max_shift=1.15,
    )


def _snapshot_vision_state(vs) -> tuple[torch.Tensor, ...]:
    return (
        vs.vae_latents.clone(),
        vs.generation.clone(),
        vs.count.clone(),
        vs.fslot_generation.clone(),
        vs.fslot_owner.clone(),
    )


def _assert_vision_state_unchanged(vs, snap: tuple[torch.Tensor, ...], label: str = "") -> None:
    for current, saved in zip(
        (vs.vae_latents, vs.generation, vs.count, vs.fslot_generation, vs.fslot_owner),
        snap,
        strict=True,
    ):
        assert torch.equal(current, saved), label


def _load_vision_buffers(
    bufs: dict[str, torch.Tensor],
    pixels: torch.Tensor,
    pos_ids: torch.Tensor,
    interp_idx: torch.Tensor,
    interp_w: torch.Tensor,
    n_patches: torch.Tensor,
    *,
    slot: int = 0,
    gen: int = 1,
    fslot: int = 0,
) -> None:
    cap = pixels.shape[0]
    dev = bufs["vision_pixel_values"].device
    bufs["vision_slot"].fill_(slot)
    bufs["vision_generation"].fill_(gen)
    bufs["vision_num_patches"].copy_(n_patches.to(dev))
    bufs["vision_cu_seqlens"][0] = 0
    bufs["vision_cu_seqlens"][1] = n_patches[0].to(dev)
    bufs["vision_feature_offset"].fill_(0)
    bufs["vision_pixel_values"][:cap].copy_(pixels.to(dev))
    bufs["vision_interpolation_indices"][:cap].copy_(interp_idx.to(dev))
    bufs["vision_interpolation_weights"][:cap].copy_(interp_w.to(dev))
    bufs["vision_position_ids"][:cap].copy_(pos_ids.to(dev))
    bufs["vision_feature_slot"].fill_(fslot)


def _compact_edit_prompt(
    enc: Flux2KleinTextEncoder,
    tok: Tokenizer,
    tmpl: Template,
    prompt: str,
    img_tid: int,
    *,
    n_img_tokens: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render an edit prompt, expand `<|image_pad|>`, and compact it via `Flux2KleinTextEncoder`."""
    rendered = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://0"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    raw_ids = tok.encode(rendered, add_special_tokens=False).ids
    pad_pos = raw_ids.index(img_tid)
    expanded = raw_ids[:pad_pos] + [img_tid] * n_img_tokens + raw_ids[pad_pos + 1 :]
    vis_idx = [-1] * pad_pos + list(range(n_img_tokens)) + [-1] * (len(raw_ids) - pad_pos - 1)
    return enc.compact_input_ids(
        torch.tensor(expanded, dtype=torch.long, device=device),
        torch.tensor([len(expanded)], dtype=torch.int32, device=device),
        torch.tensor(vis_idx, dtype=torch.int32, device=device),
        max_text_tokens=512,
    )


def _make_256_flux2_params(*, enable_edits: bool) -> Flux2KleinParameters:
    return Flux2KleinParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="256x256", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=2048
        ),
        steps=2,
        max_text_tokens=32,
        vision=VisionParameters(separable_encoder=True, language_model_only=not enable_edits),
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=1152 if enable_edits else 32,
    )


def _install_streamed_ptr_spy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    core_storage: CoreStorage | None = None,
) -> dict[str, int]:
    """Wrap `load_flux2_klein_components` to capture every streamed parameter's `data_ptr()`."""
    streamed_ptrs: dict[str, int] = {}
    orig_loader = flux2_bootstrap.load_flux2_klein_components

    def _spy_loader(*args, **kwargs):
        te, dit, vae = orig_loader(*args, **kwargs)
        streamed_ptrs.clear()
        for prefix, comp in (("te", te), ("dit", dit), ("vae", vae)):
            for name, param in comp.named_parameters():
                if not param.is_meta:
                    if core_storage is not None:
                        assert _tensor_in_persistent_storage(param, core_storage), f"{prefix}.{name} not persistent"
                    streamed_ptrs[f"{prefix}.{name}"] = param.data_ptr()
        return te, dit, vae

    monkeypatch.setattr(flux2_bootstrap, "load_flux2_klein_components", _spy_loader)
    return streamed_ptrs


def _assert_streamed_ptrs_retained(prepared, streamed_ptrs: dict[str, int]) -> None:
    assert streamed_ptrs
    retained_ptrs = {
        p.data_ptr()
        for res in prepared.resources
        if isinstance(res, nn.Module)
        for p in res.parameters()
        if not p.is_meta
    }
    assert set(streamed_ptrs.values()).issubset(retained_ptrs)


def test_flux2_klein_resolves_local_diffusers_snapshot(tmp_path: Path):
    """Verify `resolve(str(snapshot))` matches local Diffusers directories via `Flux2KleinPipeline`."""
    snapshot = tmp_path / "flux2-klein-4b-local"
    snapshot.mkdir()
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Flux2KleinPipeline",
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "text_encoder": ["transformers", "Qwen3ForCausalLM"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            }
        ),
        encoding="utf-8",
    )
    for subdir, filename in (
        ("transformer", "diffusion_pytorch_model.safetensors"),
        ("text_encoder", "model.safetensors"),
        ("vae", "diffusion_pytorch_model.safetensors"),
    ):
        comp_dir = snapshot / subdir
        comp_dir.mkdir()
        save_file({"w": torch.zeros((2, 2), dtype=torch.bfloat16)}, str(comp_dir / filename))

    resolved = resolve(str(snapshot))
    assert resolved.recipe.name == "flux2_klein"
    assert resolved.directory == snapshot
    assert resolved.checkpoint.architecture == "Flux2KleinPipeline"


def test_flux2_klein_cli_help_parser_and_validation(capsys):
    resolved = resolve("flux2-klein-4b")
    assert resolved.recipe.name == "flux2_klein"
    assert resolved.recipe.served_model_name == "FLUX.2-klein-4B"
    assert resolved.checkpoint.architecture == "Flux2KleinPipeline"
    assert resolved.recipe.parameters.steps == 4
    assert resolved.recipe.parameters.enable_edits is True
    assert resolved.recipe.max_images == 1

    with pytest.raises(SystemExit) as exc:
        cli_main(["export", "flux2-klein-4b", "--help"])
    assert exc.value.code == 0
    stdout = capsys.readouterr().out
    for flag in (
        "black-forest-labs/FLUX.2-klein-4B",
        "--resolutions",
        "--steps",
        "--max-text-tokens",
        "--image-concurrency",
        "--language-model-only",
    ):
        assert flag in stdout
    assert "--enable-edits" not in stdout
    assert "--no-enable-edits" not in stdout

    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    resolved.recipe.parameters.add_arguments(parser, ctx, include_multi_host=False)

    parsed_default = resolved.recipe.parameters.resolve(parser.parse_args([]), None, "flux2-klein-4b", ctx)
    assert parsed_default.enable_edits is True
    assert parsed_default.vision.language_model_only is False
    assert parsed_default.vision.effective_image_concurrency(parsed_default.max_concurrency) == 4
    parsed_default.validate(ctx)

    parsed_ic2 = resolved.recipe.parameters.resolve(
        parser.parse_args(["--image-concurrency", "2"]),
        None,
        "flux2-klein-4b",
        ctx,
    )
    assert parsed_ic2.enable_edits is True
    assert parsed_ic2.vision.image_concurrency == 2
    parsed_ic2.validate(ctx)

    parsed_lm_only = resolved.recipe.parameters.resolve(
        parser.parse_args(["--language-model-only", "--steps", "8", "--resolutions", "512x512"]),
        None,
        "flux2-klein-4b",
        ctx,
    )
    assert parsed_lm_only.enable_edits is False
    assert parsed_lm_only.vision.language_model_only is True
    assert parsed_lm_only.vision.effective_image_concurrency(parsed_lm_only.max_concurrency) == 0
    assert parsed_lm_only.steps == 8
    assert [r.label for r in parsed_lm_only.resolutions.parsed()] == ["512x512"]
    repro = parsed_lm_only.reproduction_args(ctx)
    assert repro.count("--language-model-only") == 1
    assert "--no-enable-edits" not in repro
    status = parsed_lm_only.status_parts(ctx)
    assert "images 0" in status and "language model only" in status
    parsed_lm_only.validate(ctx)

    with pytest.raises(UsageError, match="divisible by 16"):
        Flux2KleinParameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="1000x1000", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=2048
            )
        ).validate(ctx)

    with pytest.raises(UsageError, match="prompt_encoder"):
        Flux2KleinParameters(prompt_encoder=PROMPT_ENCODER_RAW_TEXT).validate(ctx)

    for bad_argv in (
        ["--steps", "0"],
        ["--steps", "51"],
        ["--max-text-tokens", "513"],
        ["--max-text-tokens", "1024"],
        ["--image-concurrency", "5"],
        ["--language-model-only", "--image-concurrency", "2"],
    ):
        with pytest.raises(UsageError):
            resolved.recipe.parameters.resolve(parser.parse_args(bad_argv), None, "flux2-klein-4b", ctx).validate(ctx)


def test_flux2_klein_bf16_planner_budgets():
    resolved = resolve("flux2-klein-4b")
    base_params = resolved.recipe.parameters
    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint)
    default_dims = ALL_11_DEFAULT_RESOLUTIONS

    # Verify `RECIPE.ranks[1]` stays unfolded and `adjust_rank_costs` folds image slots only when edits are enabled.
    base_costs = resolved.recipe.ranks[1]
    edit_costs = base_params.adjust_rank_costs(base_costs, ctx)
    t2i_params = replace(
        base_params,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
        prefill_chunk=512,
    )
    t2i_costs = t2i_params.adjust_rank_costs(base_costs, ctx)
    expected_base_edit_graph = flux2_recipe._estimate_bf16_graph_bytes(
        resolutions=default_dims, max_text_tokens=base_params.max_text_tokens, enable_edits=True
    )
    expected_vision_fold = _FLUX2_KLEIN_4B_VISION_BYTES + (
        image_capacity(base_params.max_concurrency) * _FLUX2_KLEIN_4B_VISION_SLOT_BYTES
    )
    assert base_costs.graph_bytes == expected_base_edit_graph
    assert edit_costs == base_costs.with_image_slots(image_capacity(base_params.max_concurrency))
    assert edit_costs.vision_bytes == _FLUX2_KLEIN_4B_VISION_BYTES
    assert edit_costs.vision_slot_bytes == _FLUX2_KLEIN_4B_VISION_SLOT_BYTES
    assert t2i_costs.vision_bytes == 0 and t2i_costs.vision_slot_bytes == 0
    assert edit_costs.state_row_bytes > t2i_costs.state_row_bytes
    assert edit_costs.graph_bytes == expected_base_edit_graph + expected_vision_fold

    gpu_8gb = Gpu(
        index=0, name="Small 8GB", uuid="GPU-8", total_bytes=8 << 30, free_bytes=7 << 30, capability=(12, 0)
    )
    gpu_20gb_under = Gpu(
        index=0, name="Under20GB", uuid="GPU-19", total_bytes=20 << 30, free_bytes=(20 << 30) - (1 << 20), capability=(12, 0)
    )
    assert not fit(resolved.recipe, resolved.checkpoint, (gpu_8gb,)).fits
    assert not fit(resolved.recipe, resolved.checkpoint, (gpu_20gb_under,)).fits
    assert not fit(resolved.recipe, resolved.checkpoint, (gpu_20gb_under,), parameters=t2i_params).fits

    gpu_24gb = Gpu(
        index=0, name="Blackwell 24GB", uuid="GPU-24", total_bytes=24 << 30, free_bytes=23 << 30, capability=(12, 0)
    )
    gpu_32gb = Gpu(
        index=0, name="RTX 5090 32GB", uuid="GPU-32", total_bytes=32 << 30, free_bytes=31 << 30, capability=(12, 0)
    )
    gpu_128gb = Gpu(
        index=0,
        name="GB10",
        uuid="GPU-GB10",
        total_bytes=128 << 30,
        free_bytes=120 << 30,
        capability=(12, 1),
        integrated=True,
    )

    fitted_edit = fit(resolved.recipe, resolved.checkpoint, (gpu_24gb,))
    assert fitted_edit.fits
    assert fit(resolved.recipe, resolved.checkpoint, (gpu_32gb,)).fits
    assert fitted_edit.image_concurrency == 4
    assert fitted_edit.max_images == 1
    assert fitted_edit.language_model_only is False
    assert "images 4" in fitted_edit.parameters.status_parts(fitted_edit.parameter_context)
    assert fitted_edit.weights_bytes == resolved.checkpoint.device_bytes
    assert fitted_edit.graph_bytes == edit_costs.graph_bytes
    assert fitted_edit.graph_bytes >= int(6.65 * (1 << 30))
    assert int(19.93 * (1 << 30)) <= fitted_edit.fixed_bytes <= (21 << 30)
    assert (fitted_edit.pages, fitted_edit.snapshots) == (0, 0)

    # Confirm `with_image_slots` scales `Plan.graph_bytes` with `max_concurrency` and `--image-concurrency`.
    edit_c1 = fit(resolved.recipe, resolved.checkpoint, (gpu_32gb,), parameters=replace(base_params, max_concurrency=1))
    assert edit_c1.image_concurrency == 1
    assert edit_c1.max_images == 1
    expected_slot_delta = (image_capacity(base_params.max_concurrency) - image_capacity(1)) * _FLUX2_KLEIN_4B_VISION_SLOT_BYTES
    assert expected_slot_delta > 0
    assert fitted_edit.graph_bytes - edit_c1.graph_bytes == expected_slot_delta

    edit_ic2 = fit(
        resolved.recipe,
        resolved.checkpoint,
        (gpu_32gb,),
        parameters=replace(base_params, vision=VisionParameters(separable_encoder=True, image_concurrency=2)),
    )
    assert edit_ic2.image_concurrency == 2
    assert edit_ic2.max_images == 1
    assert fitted_edit.graph_bytes - edit_ic2.graph_bytes == 2 * _FLUX2_KLEIN_4B_VISION_SLOT_BYTES

    planned_gb10 = plan(resolved.recipe, resolved.checkpoint, (gpu_128gb,), selected=(0,))
    assert planned_gb10.fits
    assert planned_gb10.weights_bytes == resolved.checkpoint.device_bytes
    assert planned_gb10.context == 1152
    assert planned_gb10.image_concurrency == 4
    assert planned_gb10.max_images == 1

    planned_t2i = plan(resolved.recipe, resolved.checkpoint, (gpu_32gb,), selected=(0,), parameters=t2i_params)
    assert planned_t2i.context == 512
    assert planned_t2i.image_concurrency == 0
    assert planned_t2i.max_images == 0
    assert planned_t2i.language_model_only is True
    assert "images 0" in planned_t2i.parameters.status_parts(planned_t2i.parameter_context)
    planned_256_edit = plan(
        resolved.recipe,
        resolved.checkpoint,
        (gpu_32gb,),
        selected=(0,),
        parameters=replace(base_params, max_text_tokens=256),
    )
    assert planned_256_edit.context == 256 + 576 + 64
    planned_256_t2i = plan(
        resolved.recipe,
        resolved.checkpoint,
        (gpu_32gb,),
        selected=(0,),
        parameters=replace(t2i_params, max_text_tokens=256, prefill_chunk=256),
    )
    assert planned_256_t2i.context == 256

    fitted_t2i = fit(resolved.recipe, resolved.checkpoint, (gpu_24gb,), parameters=t2i_params)
    assert fitted_t2i.fits
    assert fitted_t2i.image_concurrency == 0
    assert fitted_t2i.max_images == 0
    assert fitted_t2i.language_model_only is True
    assert fitted_t2i.weights_bytes == resolved.checkpoint.device_bytes - _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES
    assert fitted_t2i.graph_bytes == t2i_costs.graph_bytes
    assert fitted_t2i.graph_bytes >= int(6.16 * (1 << 30))
    assert int(19.36 * (1 << 30)) <= fitted_t2i.fixed_bytes <= (20 << 30)
    assert fitted_t2i.graph_bytes < fitted_edit.graph_bytes

    small_params = replace(
        base_params,
        resolutions=replace(base_params.resolutions, catalog="512x512"),
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
        max_concurrency=1,
        prefill_chunk=512,
    )
    large_params = replace(
        base_params,
        resolutions=replace(base_params.resolutions, catalog="2048x2048"),
        vision=VisionParameters(separable_encoder=True, language_model_only=False),
        max_concurrency=1,
    )
    fitted_small = fit(resolved.recipe, resolved.checkpoint, (gpu_24gb,), parameters=small_params)
    fitted_large = fit(resolved.recipe, resolved.checkpoint, (gpu_128gb,), parameters=large_params)
    assert fitted_small.fits and fitted_large.fits
    assert fitted_small.graph_bytes < fitted_t2i.graph_bytes < fitted_edit.graph_bytes < fitted_large.graph_bytes


def test_flux2_klein_9b_bf16_planner_budgets():
    resolved_4b = resolve("flux2-klein-4b")
    resolved_9b = resolve("flux2-klein-9b")
    assert resolved_9b.checkpoint.repository == "black-forest-labs/FLUX.2-klein-9B"
    assert resolved_9b.checkpoint.revision == "1498bcb8aaebb230bae82c34b02ecc4087beebac"
    assert resolved_9b.checkpoint.served_model_name == "FLUX.2-klein-9B"
    assert resolved_9b.recipe.name == resolved_4b.recipe.name == "flux2_klein"

    base_params = resolved_9b.recipe.parameters
    ctx_4b = ParameterContext(recipe=resolved_4b.recipe, checkpoint=resolved_4b.checkpoint)
    ctx_9b = ParameterContext(recipe=resolved_9b.recipe, checkpoint=resolved_9b.checkpoint)
    t2i_params = replace(
        base_params,
        vision=VisionParameters(separable_encoder=True, language_model_only=True),
        prefill_chunk=512,
    )

    costs_4b = base_params.adjust_rank_costs(resolved_4b.recipe.ranks[1], ctx_4b)
    costs_9b = base_params.adjust_rank_costs(resolved_9b.recipe.ranks[1], ctx_9b)
    expected_9b_unfolded = flux2_recipe._rank_costs_for(
        resolutions=ALL_11_DEFAULT_RESOLUTIONS,
        max_text_tokens=base_params.max_text_tokens,
        enable_edits=True,
        text_embed_dim=flux2_recipe.TEXT_EMBED_DIM_9B,
        is_9b=True,
    )
    assert costs_9b == expected_9b_unfolded.with_image_slots(image_capacity(base_params.max_concurrency))
    assert costs_9b.state_row_bytes > costs_4b.state_row_bytes
    assert costs_9b.graph_bytes > costs_4b.graph_bytes

    t2i_weights = t2i_params.adjust_weights_bytes(resolved_9b.checkpoint.device_bytes, ctx_9b)
    assert t2i_weights == resolved_9b.checkpoint.device_bytes - _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES
    assert t2i_weights == flux2_recipe._FLUX2_KLEIN_9B_T2I_DEVICE_BYTES

    gpu_32gb = Gpu(
        index=0, name="RTX 5090 32GB", uuid="GPU-32", total_bytes=32 << 30, free_bytes=31 << 30, capability=(12, 0)
    )
    gpu_48gb = Gpu(
        index=0, name="RTX 48GB", uuid="GPU-48", total_bytes=48 << 30, free_bytes=46 << 30, capability=(12, 0)
    )
    gpu_96gb = Gpu(
        index=0, name="RTX PRO 6000 96GB", uuid="GPU-96", total_bytes=96 << 30, free_bytes=94 << 30, capability=(12, 0)
    )
    gpu_128gb = Gpu(
        index=0,
        name="GB10",
        uuid="GPU-GB10",
        total_bytes=128 << 30,
        free_bytes=120 << 30,
        capability=(12, 1),
        integrated=True,
    )
    assert not fit(resolved_9b.recipe, resolved_9b.checkpoint, (gpu_32gb,)).fits
    for gpu in (gpu_48gb, gpu_96gb, gpu_128gb):
        fitted = fit(resolved_9b.recipe, resolved_9b.checkpoint, (gpu,))
        assert fitted.fits
        assert fitted.context == 1152
        assert fitted.image_concurrency == 4
        assert fitted.max_images == 1
        assert fitted.weights_bytes == resolved_9b.checkpoint.device_bytes
        assert fitted.graph_bytes == costs_9b.graph_bytes

    planned_t2i = plan(resolved_9b.recipe, resolved_9b.checkpoint, (gpu_48gb,), selected=(0,), parameters=t2i_params)
    assert planned_t2i.fits
    assert planned_t2i.context == 512
    assert planned_t2i.image_concurrency == 0
    assert planned_t2i.max_images == 0
    assert planned_t2i.weights_bytes == flux2_recipe._FLUX2_KLEIN_9B_T2I_DEVICE_BYTES


def test_flux2_klein_bf16_timestep_no_double_rounding():
    """Verify `predict_velocity` feeds exact `[1000.0, 960.0, 884.0, 716.0]` BF16 timesteps at 512x512."""
    _, dit_bf16, _ = _build_tiny_flux2_modules(seed=27, dtype=torch.bfloat16)
    # 512x512 with stride 16 -> 32x32 = 1024 image tokens.
    denoiser = Flux2KleinDenoiser(
        dit_bf16,
        width=512,
        height=512,
        text_seq_len=8,
        num_steps=4,
        max_ref_tokens=0,
    ).eval()

    observed: list[float] = []

    def _record_timestep(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        assert args[0].dtype == torch.bfloat16
        observed.append(float(args[0].item()))

    handle = dit_bf16.time_guidance_embed.register_forward_pre_hook(_record_timestep)
    latents = torch.zeros((1, 1024, 16), dtype=torch.float32)
    prompt_embeds = torch.zeros((1, 8, 192), dtype=torch.bfloat16)
    try:
        with torch.no_grad():
            for step in range(4):
                denoiser.predict_velocity(latents, prompt_embeds, step)
    finally:
        handle.remove()
    assert observed == [1000.0, 960.0, 884.0, 716.0]


@pytest.mark.parametrize("steps", [1, 4, 28, 50])
@pytest.mark.parametrize("width,height", ALL_11_DEFAULT_RESOLUTIONS)
def test_flux2_klein_4step_sigma_schedule_matches_diffusers(width, height, steps):
    image_seq_len = (width // CANVAS_MULTIPLE) * (height // CANVAS_MULTIPLE)
    mu_ours = compute_empirical_mu(image_seq_len, steps)
    mu_ref = ref_compute_empirical_mu(image_seq_len, steps)
    assert mu_ours == pytest.approx(mu_ref, abs=1e-12)

    sigmas_ours, timesteps_ours = flux2_klein_sigmas(image_seq_len, steps)
    scheduler = _make_flux2_reference_scheduler()
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu_ref)

    assert sigmas_ours.dtype == torch.float32
    assert timesteps_ours.dtype == torch.float32
    assert sigmas_ours.shape == (steps + 1,)
    assert timesteps_ours.shape == (steps,)
    assert float(sigmas_ours[-1]) == 0.0
    assert torch.allclose(sigmas_ours, scheduler.sigmas.to(torch.float32), atol=1e-6, rtol=0.0)
    assert torch.allclose(timesteps_ours, scheduler.timesteps.to(torch.float32) / 1000.0, atol=1e-6, rtol=0.0)


def test_flux2_klein_rope_ids_match_diffusers_pipeline():
    txt_ref = Flux2KleinPipeline._prepare_text_ids(torch.zeros((1, 16, 192)))[0]
    assert torch.equal(build_flux2_text_ids(16), txt_ref)

    lat_ref = Flux2KleinPipeline._prepare_latent_ids(torch.zeros((1, 128, 6, 8)))[0]
    assert torch.equal(build_flux2_latent_ids(6, 8), lat_ref)


def test_flux2_klein_text_encoder_parity_and_vision_compaction():
    qwen3_lm, _, _ = _build_tiny_flux2_modules(seed=23, dtype=torch.float32)
    pad_id = _SYNTH_PAD_ID
    out_layers = (1, 2, 3)

    wrapper = Flux2KleinTextEncoder(
        qwen3_lm,
        out_layers=out_layers,
        pad_token_id=pad_id,
        image_token_id=_SYNTH_IMAGE_TOKEN_ID,
        vision_start_token_id=_SYNTH_VISION_START_ID,
        vision_end_token_id=_SYNTH_VISION_END_ID,
    ).eval()
    assert len(wrapper.layers) == 3
    assert wrapper.hidden_size == 3 * 64

    # 1. Padded additive-float SDPA parity against HuggingFace Qwen3ForCausalLM.
    raw_ids = torch.tensor([[5, 11, 17, 23, 29, 0, 0, 0]], dtype=torch.long)
    padded_ref_ids = torch.tensor([[5, 11, 17, 23, 29, pad_id, pad_id, pad_id]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)

    with torch.no_grad():
        ref_out = qwen3_lm(
            input_ids=padded_ref_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        ref_embeds = torch.stack([ref_out.hidden_states[k] for k in out_layers], dim=1).permute(0, 2, 1, 3).reshape(1, 8, -1)

        got_with_len = wrapper(raw_ids, text_length=torch.tensor([5], dtype=torch.int32))

        # Unmasked fast `is_causal=True` path matches unpadded reference.
        full_ids = torch.tensor([[5, 11, 17, 23, 29, 31, 37, 41]], dtype=torch.long)
        ref_full_out = qwen3_lm(input_ids=full_ids, output_hidden_states=True, use_cache=False)
        ref_full = torch.stack([ref_full_out.hidden_states[k] for k in out_layers], dim=1).permute(0, 2, 1, 3).reshape(1, 8, -1)
        got_unmasked = wrapper(full_ids)

    assert torch.allclose(got_with_len, ref_embeds, atol=1e-6, rtol=0.0)
    assert torch.allclose(got_unmasked, ref_full, atol=1e-6, rtol=0.0)

    # 2. Edit compaction strips vision placeholder tokens so embeddings match pure text exactly.
    edit_ids = torch.tensor(
        [[5, 11, _SYNTH_VISION_START_ID, *([_SYNTH_IMAGE_TOKEN_ID] * 12), _SYNTH_VISION_END_ID, 17, 23, 29, 9, 9]],
        dtype=torch.long,
    )
    edit_vis = torch.tensor([[-1, -1, -1, *range(12), -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    edit_len = torch.tensor([19], dtype=torch.int32)
    with torch.no_grad():
        clean_ids, clean_len = wrapper.compact_input_ids(edit_ids, edit_len, edit_vis, max_text_tokens=8)
        assert torch.equal(clean_ids, padded_ref_ids)
        assert int(clean_len.item()) == 5
        got_edit = wrapper(clean_ids, text_length=clean_len)
    assert torch.allclose(got_edit, ref_embeds, atol=1e-6, rtol=0.0)


def test_flux2_klein_denoiser_t2i_and_edit_parity_plus_t2i_invariance():
    text_seq_len = 8
    transformer_f32, denoiser_t2i, denoiser_unified = _make_tiny_96x64_denoisers(
        seed=29, dtype=torch.float32, text_seq_len=text_seq_len
    )

    torch.manual_seed(30)
    latents_init = torch.randn((1, 24, 16), dtype=torch.float32)
    prompt_embeds = torch.randn((1, text_seq_len, 192), dtype=torch.float32)
    w_t = torch.tensor([64], dtype=torch.int32)
    h_t = torch.tensor([96], dtype=torch.int32)

    txt_ids = Flux2KleinPipeline._prepare_text_ids(prompt_embeds)
    target_img_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros((1, 16, 6, 4)))

    # 1. Exact T2I invariance even with huge non-zero garbage in unused `ref_latents`.
    garbage_ref = torch.randn((1, 20, 16), dtype=torch.float32) * 50.0
    ref_grid_unused = torch.tensor([4, 5], dtype=torch.int32)
    has_ref_zero = torch.tensor([0], dtype=torch.int32)
    with torch.no_grad():
        vel_t2i = denoiser_t2i.predict_velocity(latents_init, prompt_embeds, 0, image_width=w_t, image_height=h_t)
        vel_unified_t2i = denoiser_unified.predict_velocity(
            latents_init,
            prompt_embeds,
            0,
            image_width=w_t,
            image_height=h_t,
            ref_latents=garbage_ref,
            ref_grid=ref_grid_unused,
            has_ref=has_ref_zero,
        )
        assert float((vel_unified_t2i - vel_t2i).abs().max()) < 1e-5

    _, den_t2i_bf, den_uni_bf = _make_tiny_96x64_denoisers(seed=29, dtype=torch.bfloat16, text_seq_len=text_seq_len)
    with torch.no_grad():
        v_bf_t2i = den_t2i_bf.predict_velocity(
            latents_init, prompt_embeds.to(torch.bfloat16), 0, image_width=w_t, image_height=h_t
        )
        v_bf_uni = den_uni_bf.predict_velocity(
            latents_init,
            prompt_embeds.to(torch.bfloat16),
            0,
            image_width=w_t,
            image_height=h_t,
            ref_latents=garbage_ref.to(torch.bfloat16),
            ref_grid=ref_grid_unused,
            has_ref=has_ref_zero,
        )
        assert float((v_bf_uni.float() - v_bf_t2i.float()).abs().max()) < 1e-4

    # 2. Multi-step Edit parity vs upstream Flux2Transformer2DModel with padded ref tokens (12 < 20).
    ref_active_12 = torch.randn((1, 12, 16), dtype=torch.float32)
    ref_padded_20 = torch.cat((ref_active_12, torch.randn((1, 8, 16), dtype=torch.float32) * 50.0), dim=1)
    ref_grid_3x4 = torch.tensor([3, 4], dtype=torch.int32)
    has_ref_one = torch.tensor([1], dtype=torch.int32)
    ref_img_ids = Flux2KleinPipeline._prepare_image_ids([torch.zeros((1, 16, 3, 4))], scale=10)
    combined_img_ids = torch.cat((target_img_ids, ref_img_ids), dim=1)

    scheduler = _make_flux2_reference_scheduler()
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / 4, 4), mu=ref_compute_empirical_mu(24, 4))
    scheduler.set_begin_index(0)

    latents_ours = latents_init.clone()
    latents_ref = latents_init.clone()
    with torch.no_grad():
        for step_idx in range(4):
            t_sched = scheduler.timesteps[step_idx]
            noise_pred = transformer_f32(
                hidden_states=torch.cat((latents_ref, ref_active_12), dim=1),
                timestep=t_sched.expand(1) / 1000.0,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=txt_ids,
                img_ids=combined_img_ids,
                return_dict=False,
            )[0][:, :24, :]
            latents_ref = scheduler.step(noise_pred, t_sched, latents_ref, return_dict=False)[0]
            latents_ours = denoiser_unified(
                latents_ours,
                prompt_embeds,
                torch.tensor(step_idx, dtype=torch.int32),
                image_width=w_t,
                image_height=h_t,
                ref_latents=ref_padded_20,
                ref_grid=ref_grid_3x4,
                has_ref=has_ref_one,
            )
            assert torch.allclose(latents_ours, latents_ref, atol=1e-5, rtol=0.0)


def test_flux2_klein_denoiser_chunked_single_block_over_2048_tokens():
    """Exercise chunked single-stream DiT and chunked RoPE (`total_seq_len = 2112 > 2048`)."""
    torch.manual_seed(43)
    dit_f32 = Flux2Transformer2DModel(
        patch_size=1,
        in_channels=16,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=48,
        timestep_guidance_channels=16,
        mlp_ratio=2.0,
        axes_dims_rope=(4, 4, 4, 4),
        rope_theta=2000,
        eps=1e-6,
        guidance_embeds=False,
    ).eval()

    # 512x1024 with stride 16 -> 32x64 = 2048 image tokens + 32 text + 32 ref = 2112 > 2048.
    text_seq_len = 32
    max_ref_tokens = 32
    denoiser_uni = Flux2KleinDenoiser(
        dit_f32,
        width=512,
        height=1024,
        text_seq_len=text_seq_len,
        num_steps=4,
        max_ref_tokens=max_ref_tokens,
    ).eval()
    assert denoiser_uni.total_seq_len == 2112

    latents = torch.randn((1, 2048, 16), dtype=torch.float32)
    prompt_embeds = torch.randn((1, text_seq_len, 48), dtype=torch.float32)
    ref_active = torch.randn((1, 16, 16), dtype=torch.float32)
    ref_padded = torch.cat((ref_active, torch.randn((1, 16, 16), dtype=torch.float32) * 25.0), dim=1)
    ref_grid = torch.tensor([4, 4], dtype=torch.int32)
    has_ref_one = torch.tensor([1], dtype=torch.int32)

    txt_ids = Flux2KleinPipeline._prepare_text_ids(prompt_embeds)
    img_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros((1, 16, 64, 32)))
    ref_ids = Flux2KleinPipeline._prepare_image_ids([torch.zeros((1, 16, 4, 4))], scale=10)
    t_val = denoiser_uni.schedule.timestep_at(0)

    with torch.no_grad():
        ref_vel = dit_f32(
            hidden_states=torch.cat((latents, ref_active), dim=1),
            timestep=t_val,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=txt_ids,
            img_ids=torch.cat((img_ids, ref_ids), dim=1),
            return_dict=False,
        )[0][:, :2048, :]
        got_vel = denoiser_uni.predict_velocity(
            latents, prompt_embeds, 0, ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref_one
        )
        assert float((got_vel - ref_vel).abs().max()) <= 1e-5

    # BF16 has_ref=0 T2I invariance over chunked >2048 sequence.
    dit_bf16 = dit_f32.to(torch.bfloat16).eval()
    den_t2i_bf = Flux2KleinDenoiser(
        dit_bf16, width=512, height=1024, text_seq_len=text_seq_len, num_steps=4, max_ref_tokens=0
    ).eval()
    den_uni_bf = Flux2KleinDenoiser(
        dit_bf16, width=512, height=1024, text_seq_len=text_seq_len, num_steps=4, max_ref_tokens=max_ref_tokens
    ).eval()
    with torch.no_grad():
        v_t2i = den_t2i_bf.predict_velocity(latents, prompt_embeds.to(torch.bfloat16), 0)
        v_uni = den_uni_bf.predict_velocity(
            latents,
            prompt_embeds.to(torch.bfloat16),
            0,
            ref_latents=ref_padded.to(torch.bfloat16),
            ref_grid=ref_grid,
            has_ref=torch.tensor([0], dtype=torch.int32),
        )
        assert float((v_uni.float() - v_t2i.float()).abs().max()) < 1e-4
        # Negative `ref_grid` dimensions clamp individually to 0 rather than multiplying to positive tokens.
        v_neg_grid = den_uni_bf.predict_velocity(
            latents,
            prompt_embeds.to(torch.bfloat16),
            0,
            ref_latents=ref_padded.to(torch.bfloat16),
            ref_grid=torch.tensor([-4, -4], dtype=torch.int32),
            has_ref=torch.tensor([1], dtype=torch.int32),
        )
        assert torch.equal(v_neg_grid, v_uni)

    with pytest.raises(ValueError, match="batch_size == 1"):
        den_uni_bf.predict_velocity(latents.expand(2, -1, -1), prompt_embeds.to(torch.bfloat16).expand(2, -1, -1), 0)
    with pytest.raises(ValueError, match="numel == 1"):
        den_uni_bf.predict_velocity(
            latents,
            prompt_embeds.to(torch.bfloat16),
            0,
            ref_latents=ref_padded.to(torch.bfloat16),
            ref_grid=ref_grid,
            has_ref=torch.tensor([1, 0], dtype=torch.int32),
        )
    # Ignoring `ref_grid` when `has_ref is None` avoids an `IndexError`, while `_build_ref_rotary_emb` validates length.
    v_no_ref_bad_grid = den_uni_bf.predict_velocity(
        latents, prompt_embeds.to(torch.bfloat16), 0, ref_grid=torch.tensor([4], dtype=torch.int32), has_ref=None
    )
    assert torch.isfinite(v_no_ref_bad_grid).all()
    with pytest.raises(ValueError, match="at least 2 elements"):
        den_uni_bf._build_ref_rotary_emb(torch.tensor([4], dtype=torch.int32))


def test_flux2_klein_t2i_denoiser_and_denoise_graph_clamp_oob_step_index():
    """Verify `--language-model-only` denoiser and `_DenoiseGraphForward` clamp out-of-range `step_index`."""
    _, dit_f32, _ = _build_tiny_flux2_modules(seed=33, dtype=torch.float32)
    denoiser = Flux2KleinDenoiser(
        dit_f32,
        width=96,
        height=64,
        text_seq_len=8,
        resolutions=((96, 64), (64, 96)),
        num_steps=4,
        max_ref_tokens=0,
    ).eval()

    torch.manual_seed(34)
    latents = torch.randn((1, 24, 16), dtype=torch.float32)
    prompt_embeds = torch.randn((1, 8, 192), dtype=torch.float32)

    with torch.no_grad():
        vel_0 = denoiser.predict_velocity(latents, prompt_embeds, 0)
        vel_last = denoiser.predict_velocity(latents, prompt_embeds, 3)
        out_0 = denoiser(latents, prompt_embeds, torch.tensor([0], dtype=torch.int32))
        out_last = denoiser(latents, prompt_embeds, torch.tensor([3], dtype=torch.int32))

        for bad_step, ref_vel, ref_out in ((-1, vel_0, out_0), (999, vel_last, out_last)):
            bad_t = torch.tensor([bad_step], dtype=torch.int32)
            assert torch.equal(denoiser.predict_velocity(latents, prompt_embeds, bad_step), ref_vel)
            assert torch.equal(denoiser.predict_velocity(latents, prompt_embeds, bad_t), ref_vel)
            assert torch.equal(denoiser(latents, prompt_embeds, bad_t), ref_out)

    # Also exercise `_DenoiseGraphForward` (used by `--language-model-only` via `prepare_diffusion_model`).
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(8, 192), latent_shape=(24, 16), prompt_dtype=torch.float32, latent_dtype=torch.float32
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=2,
        max_text_tokens=8,
        layout=layout,
        resolutions=(DiffusionResolutionSpec(width=96, height=64, patch_tokens=24),),
        device=torch.device("cpu"),
    )
    graph_fwd = _DenoiseGraphForward(
        denoiser,
        buffers,
        patch_tokens=24,
        patch_dim=16,
        max_text_tokens=8,
        text_embed_dim=192,
        prompt_dtype=torch.float32,
    )
    buffers.frame_index.fill_(0)
    buffers.submission_sequence.fill_(1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations[0] = 1
    buffers.request_state_rows[0, 0] = 1
    buffers.image_width[0] = 96
    buffers.image_height[0] = 64
    buffers.arena.slot_view(1, "prompt_embeds").copy_(prompt_embeds.squeeze(0))
    buffers.arena.slot_view(1, "latents").copy_(latents.squeeze(0))

    saved_arena = buffers.arena.backing.clone()
    with torch.no_grad():
        for bad_step in (-1, 999):
            buffers.live_rows.fill_(0)
            buffers.diffusion_step_index[0] = bad_step
            graph_fwd()
            assert torch.equal(buffers.arena.backing, saved_arena)
            assert bool((buffers.completion_records[0, :, 5] == STATUS_INACTIVE).all())

            buffers.live_rows.fill_(1)
            graph_fwd()
            assert torch.isfinite(buffers.arena.slot_view(1, "latents")).all()
            buffers.arena.backing.copy_(saved_arena)

    # Verify `_DenoiseGraphForward` rejects `ref_latents` without companion `ref_grid`/`has_ref_image`.
    for partial_extra in (
        (("ref_latents", (4, 16), torch.bfloat16),),
        (("ref_latents", (4, 16), torch.bfloat16), ("ref_grid", (2,), torch.int32)),
    ):
        bad_layout = DiffusionStateLayout.from_diffusion_specs(
            prompt_shape=(8, 192),
            latent_shape=(24, 16),
            prompt_dtype=torch.float32,
            latent_dtype=torch.float32,
            extra_regions=partial_extra,
        )
        bad_buffers = DiffusionExecutionBuffers.allocate(
            max_active=2,
            max_text_tokens=8,
            layout=bad_layout,
            resolutions=(DiffusionResolutionSpec(width=96, height=64, patch_tokens=24),),
            device=torch.device("cpu"),
        )
        with pytest.raises(ValueError, match="also requires"):
            _DenoiseGraphForward(
                denoiser,
                bad_buffers,
                patch_tokens=24,
                patch_dim=16,
                max_text_tokens=8,
                text_embed_dim=192,
                prompt_dtype=torch.float32,
            )


def test_move_module_persistent_skips_persistent_regions_and_qwen_vision_max_patches(monkeypatch):
    """Verify `move_module_persistent` deduplicates via public `persistent_regions`, preserves aliasing, and normalizes `cuda`."""

    class _TwoTensorModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_in = nn.Parameter(torch.randn(4, 4), requires_grad=False)
            self.w_out = nn.Parameter(torch.randn(4, 4), requires_grad=False)
            self.w_tied = self.w_out
            self.register_buffer("b_in", torch.randn(4))
            self.register_buffer("b_out", torch.randn(4))
            self.register_buffer("b_tied", self.b_out)

    mod = _TwoTensorModule()
    orig_w_in = mod.w_in
    orig_w_out = mod.w_out
    orig_b_in = mod.b_in
    orig_b_out = mod.b_out

    fake_storage = SimpleNamespace(
        persistent_regions=(
            SimpleNamespace(address=orig_w_in.data_ptr(), nbytes=orig_w_in.nbytes),
            SimpleNamespace(address=orig_b_in.data_ptr(), nbytes=orig_b_in.nbytes),
        )
    )
    move_module_persistent(mod, device=torch.device("cpu"), core_storage=fake_storage)

    assert mod.w_in is orig_w_in
    assert mod.b_in is orig_b_in
    assert mod.w_out is not orig_w_out
    assert mod.w_tied is mod.w_out
    assert mod.b_tied is mod.b_out
    assert torch.equal(mod.w_out, orig_w_out)
    assert torch.equal(mod.b_out, orig_b_out)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert _normalize_device(torch.device("cuda")) == torch.device("cuda", 3)
    assert _normalize_device(torch.device("cuda", 1)) == torch.device("cuda", 1)
    assert _normalize_device("cpu") == torch.device("cpu")

    assert Cosmos3VisionInputs is QwenVisionInputs
    assert Cosmos3VisionInputs.allocate("cpu").max_patches == 16384
    vi = QwenVisionInputs.allocate("cpu", max_patches=64)
    assert vi.max_patches == 64
    with pytest.raises(ValueError, match="positive multiple"):
        QwenVisionInputs.allocate("cpu", max_patches=0)
    with pytest.raises(ValueError, match="positive multiple"):
        QwenVisionInputs.allocate("cpu", max_patches=10)
    with pytest.raises(ValueError, match="pixel_width"):
        QwenVisionInputs.allocate("cpu", max_patches=16, pixel_width=0)


def test_flux2_klein_vision_encoder_and_decoder_parity_with_diffusers():
    _, _, vae = _build_tiny_flux2_modules(seed=31, dtype=torch.float32)

    # Spatial compression 2 * patch_size 2 = stride 4 -> canvases (32x32 -> 64, 48x32 -> 96, 32x48 -> 96).
    width, height = 32, 24
    grid_h, grid_w = 6, 8
    vision_enc = Flux2KleinVisionEncoder(
        vae,
        patch_capacity=16,
        vae_canvases=((32, 32), (48, 32), (32, 48)),
        max_ref_tokens=112,
        patch_size=2,
        vae_spatial_compression=2,
    ).eval()

    torch.manual_seed(32)
    img_m11 = torch.rand((1, 3, height, width), dtype=torch.float32) * 2.0 - 1.0
    with torch.no_grad():
        actual_packed = vision_enc.encode_image_tensor(img_m11)
        ref_mu = vae.encode(img_m11).latent_dist.mode()
        ref_patch = Flux2KleinPipeline._patchify_latents(ref_mu)
        bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
        bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
        ref_norm = (ref_patch - bn_mean) / bn_std
        ref_packed = Flux2KleinPipeline._pack_latents(ref_norm)
        assert torch.allclose(actual_packed, ref_packed, atol=1e-6, rtol=0.0)
        assert torch.equal(patchify_flux2_latents(ref_mu), ref_patch)
        assert torch.equal(pack_flux2_latents(ref_norm), ref_packed)

    # 1. Square 32x32 Qwen-patch unpatch + encode parity + trailing zero verification.
    img_sq = torch.rand((3, 32, 32), dtype=torch.float32) * 2.0 - 1.0
    pixels, pos_ids, _, _, num_patches = _make_qwen_patches_from_rgb(img_sq, patch_capacity=16)
    with torch.no_grad():
        vae_latents, vae_grid = vision_enc(pixels, pos_ids, num_patches)
        direct_sq = vision_enc.encode_image_tensor(img_sq.unsqueeze(0)).squeeze(0)
        assert vae_latents.shape == (112, 16)
        assert vae_grid.tolist() == [8, 8]
        assert torch.allclose(vae_latents[:64], direct_sq, atol=1e-5, rtol=0.0)
        assert bool((vae_latents[64:] == 0).all())

    # 2. Landscape (64x32 -> bucket 48x32, grid 8x12=96) and portrait (32x64 -> bucket 32x48, grid 12x8=96)
    #    non-square aspect selection + trailing zero verification.
    img_land = torch.linspace(-0.8, 0.8, 3 * 32 * 64, dtype=torch.float32).view(3, 32, 64)
    pix_l, pos_l, _, _, np_l = _make_qwen_patches_from_rgb(img_land, patch_capacity=16)
    img_port = torch.linspace(-0.8, 0.8, 3 * 64 * 32, dtype=torch.float32).view(3, 64, 32)
    pix_p, pos_p, _, _, np_p = _make_qwen_patches_from_rgb(img_port, patch_capacity=16)
    with torch.no_grad():
        lat_l, grid_l = vision_enc(pix_l, pos_l, np_l)
        lat_p, grid_p = vision_enc(pix_p, pos_p, np_p)
        assert grid_l.tolist() == [8, 12]
        assert bool((lat_l[96:] == 0).all())
        assert float(lat_l[:96].abs().max()) > 0.0
        assert grid_p.tolist() == [12, 8]
        assert bool((lat_p[96:] == 0).all())
        assert float(lat_p[:96].abs().max()) > 0.0

        # Upsampling active region into a larger output grid must not bleed into zero-padded border pixels.
        canvas_ones = torch.zeros((1, 3, 2048, 2048), dtype=torch.float32)
        canvas_ones[:, :, :384, :384] = 1.0
        gy_up = ((torch.arange(512, dtype=torch.float32) + 0.5) / 512.0).view(1, 512, 1)
        gx_up = ((torch.arange(512, dtype=torch.float32) + 0.5) / 512.0).view(1, 1, 512)
        sampled = sample_active_canvas_region(
            canvas_ones, torch.tensor(384.0), torch.tensor(384.0), gy_up, gx_up
        )
        assert torch.allclose(sampled, torch.ones_like(sampled), atol=1e-6, rtol=0.0)

    # 3. Decoder BN un-normalization + 2x2 unpatchify + uint8 HWC parity.
    decoder = Flux2KleinDecoder(
        vae,
        width=width,
        height=height,
        patch_size=2,
        vae_spatial_compression=2,
        squeeze_batch=True,
    ).eval()
    packed_3d = torch.randn((1, grid_h * grid_w, 16), dtype=torch.float32)
    latent_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros((1, 16, grid_h, grid_w)))
    with torch.no_grad():
        actual_unpatch = decoder.unnormalize_and_unpatchify(packed_3d)
        ref_4d = Flux2KleinPipeline._unpack_latents_with_ids(packed_3d, latent_ids, grid_h, grid_w)
        ref_unpatch = Flux2KleinPipeline._unpatchify_latents(ref_4d * bn_std + bn_mean)
        assert torch.allclose(actual_unpatch, ref_unpatch, atol=1e-6, rtol=0.0)

        actual_rgb = decoder(packed_3d)
        ref_rgb_f = vae.decode(ref_unpatch, return_dict=False)[0]
        denorm = VaeImageProcessor.denormalize(ref_rgb_f)
        expected_rgb = torch.from_numpy((VaeImageProcessor.pt_to_numpy(denorm)[0] * 255.0).round().astype(np.uint8))
        assert actual_rgb.shape == (height, width, 3)
        assert actual_rgb.dtype == torch.uint8
        assert torch.equal(actual_rgb, expected_rgb)


def test_flux2_klein_unified_edit_contract_and_cpu_e2e_pipeline(tmp_path: Path):
    """Unmocked CPU contract, protobuf round-trip, VISION->ENCODE->DENOISE->DECODE, and error-path test."""
    tok_dir = _build_synthetic_flux2_tokenizer_dir(tmp_path / "tokenizer")
    qwen3, dit, vae = _build_tiny_flux2_modules(seed=37, dtype=torch.float32)

    image_tid, video_tid, vstart_tid, vend_tid = extract_flux2_vision_token_ids(tok_dir, vocab_size=64)
    assert (image_tid, video_tid, vstart_tid, vend_tid) == (
        _SYNTH_IMAGE_TOKEN_ID,
        _SYNTH_VIDEO_TOKEN_ID,
        _SYNTH_VISION_START_ID,
        _SYNTH_VISION_END_ID,
    )

    frontend, assets = prepare_flux2_edit_frontend_and_assets(
        tok_dir, image_token_id=image_tid, video_token_id=video_tid
    )
    assert frontend["image"] == {
        "qwen": {
            "min_pixels": VISION_MIN_PIXELS,
            "max_pixels": VISION_MAX_PIXELS,
            "position_side": 48,
            "image_token_id": image_tid,
            "video_token_id": video_tid,
        }
    }
    assert "tokenizer" in assets and "chat_template" in assets

    encode_stage = Flux2KleinTextEncoder(
        qwen3,
        out_layers=(1, 2, 3),
        pad_token_id=_SYNTH_PAD_ID,
        image_token_id=image_tid,
        vision_start_token_id=vstart_tid,
        vision_end_token_id=vend_tid,
    ).eval()

    res_params = DiffusionResolutionsParameters(
        catalog="32x32,32x24", spatial_multiple=4, min_side=16, max_side=64
    )
    resolutions = resolution_specs_from_canvas(res_params.parsed(), patch_stride=4)

    def _build_edit_pipeline(
        *,
        patch_capacities: tuple[int, ...] = (16, 64),
        vae_canvases: tuple[tuple[int, int], ...] = ((32, 32), (32, 24)),
        image_concurrency: int | None = None,
    ):
        built_mod = build_flux2_edit_runtime_graph_modules(
            encode_stage=encode_stage,
            transformer=dit,
            vae=vae,
            resolutions=resolutions,
            max_active=2,
            max_text_tokens=16,
            default_steps=2,
            prompt_dtype=torch.float32,
            device="cpu",
            patch_capacities=patch_capacities,
            features_per_request=16,
            vae_canvases=vae_canvases,
            vae_canvases_small=vae_canvases,
            max_ref_tokens=64,
            text_buckets=(16, 48),
            vae_spatial_compression=2,
            image_concurrency=image_concurrency,
        )
        cfg = build_flux2_edit_contract_and_config(
            built=built_mod,
            model_id="black-forest-labs/FLUX.2-klein-4B",
            served_model_name="FLUX.2-klein-4B",
            input_vocabulary=64,
            max_active=2,
            resolutions=resolutions,
            max_text_tokens=16,
            max_ref_tokens=64,
            features_per_request=16,
            max_images=VISION_MAX_IMAGES,
            image_token_id=image_tid,
            default_steps=2,
            frontend=frontend,
            assets=assets,
        )
        return built_mod, cfg

    built, server_config = _build_edit_pipeline()
    b = built.buffers
    model_contract = server_config["model_contract"]

    # 1. Validate protobuf wire schemas for ModelContract and FrontendSettings.
    wire_contract = json_format.ParseDict(server_config["model_contract"], pb.ModelContract())
    wire_frontend = json_format.ParseDict(server_config["frontend"], pb.FrontendSettings())
    assert wire_contract.vocabulary == 0
    assert wire_contract.input_vocabulary == 64
    assert wire_contract.cache.page_tokens == 0
    assert wire_contract.vision.max_images == 1
    assert wire_contract.vision.features_per_request == 16
    assert list(wire_contract.vision.patch_capacities) == [16, 64]
    assert wire_contract.frontend.image_preparation == pb.QWEN_IMAGE_PREPARATION
    assert wire_contract.frontend.image_layout == pb.QWEN_IMAGE_LAYOUT
    assert wire_contract.frontend.position_dimensions == 3
    assert wire_contract.frontend.image_tokens.feature_token == image_tid
    assert wire_contract.iteration_bounds.default_steps == 2
    assert wire_contract.iteration_bounds.min_steps == 2
    assert wire_contract.iteration_bounds.max_steps == 2
    assert wire_frontend.image.qwen.image_token_id == image_tid

    ops_by_name = {g["graph"]: g for g in model_contract["graphs"]}
    assert ops_by_name["vision_p64"]["kind"] == pb.VISION
    assert ops_by_name["vision_p16"]["kind"] == pb.VISION
    assert ops_by_name["encode_b1_t16"]["kind"] == pb.DIFFUSION_ENCODE
    assert ops_by_name["encode_b1_t48"]["kind"] == pb.DIFFUSION_ENCODE
    assert ops_by_name["denoise_b1_p64"]["kind"] == pb.DIFFUSION_DENOISE
    assert ops_by_name["decode_b1_32x32"]["kind"] == pb.DIFFUSION_DECODE
    assert ops_by_name["decode_b1_32x32"]["outputs"][0]["kind"] == pb.IMAGE_RGB_U8

    # 2. Full EDIT path on slot 0 (with slot 1 remaining inactive / zeroed).
    buf_dict = b.as_buffer_dict()
    vi = b.vision_inputs
    vs = b.vision_state
    forwards = built.forwards
    assert b.slots >= 2

    torch.manual_seed(38)
    ref_rgb = torch.rand((3, 32, 32), dtype=torch.float32) * 2.0 - 1.0
    pixels, pos_ids, interp_idx, interp_w, n_patches = _make_qwen_patches_from_rgb(ref_rgb, patch_capacity=16)

    with torch.no_grad():
        # Stage A: VISION
        b.frame_index.fill_(0)
        b.submission_sequence.fill_(10)
        _load_vision_buffers(buf_dict, pixels, pos_ids, interp_idx, interp_w, n_patches, slot=0, gen=1, fslot=0)
        forwards["vision_p16"]()
        _assert_completion_record(
            b.completion_records, frame=0, slot=0, generation=1, sequence=10, consumed=0, generated=0, status=STATUS_RUNNING
        )
        assert int(vs.generation[0].item()) == 1
        assert int(vs.count[0].item()) == 1
        assert int(vs.fslot_owner[0].item()) == 0
        assert int(vs.fslot_generation[0].item()) == 1
        assert vs.vae_grid[0].tolist() == [8, 8]

        # Stage B: DIFFUSION_ENCODE
        seed_buffers_for_capture(b, resolution=resolutions[0], token_capacity=48, steps=2)
        b.frame_index.fill_(1)
        b.submission_sequence.fill_(11)
        b.sampling_seed[0] = 77
        b.token_ids.zero_()
        b.vision_token_indices.fill_(-1)
        edit_toks = [_SYNTH_IM_START_ID, 2, 5, _SYNTH_IMAGE_TOKEN_ID, 7, 8, _SYNTH_IM_END_ID]
        b.token_ids[: len(edit_toks)] = torch.tensor(edit_toks, dtype=torch.int32)
        b.vision_token_indices[3] = 0
        b.query_lengths[0] = len(edit_toks)
        vs.feature_slot.fill_(0)
        forwards["encode_b1_t48"]()
        _assert_completion_record(
            b.completion_records,
            frame=1,
            slot=0,
            generation=1,
            sequence=11,
            consumed=len(edit_toks),
            generated=0,
            status=STATUS_RUNNING,
        )
        assert int(b.arena.slot_view(1, "has_ref_image").item()) == 1
        assert b.arena.slot_view(1, "ref_grid").tolist() == [8, 8]
        assert int(b.arena.slot_view(1, "text_length").item()) == len(edit_toks) - 1

        # Stage C: DIFFUSION_DENOISE (2 steps) + Stage D: DIFFUSION_DECODE
        for step in range(2):
            b.submission_sequence.fill_(12 + step)
            b.diffusion_step_index[0] = step
            forwards["denoise_b1_p64"]()
            _assert_completion_record(
                b.completion_records,
                frame=1,
                slot=0,
                generation=1,
                sequence=12 + step,
                consumed=step + 1,
                generated=step + 1,
                status=STATUS_RUNNING,
            )
        b.submission_sequence.fill_(14)
        forwards["decode_b1_32x32"]()
        _assert_completion_record(
            b.completion_records, frame=1, slot=0, generation=1, sequence=14, consumed=2, generated=2, status=STATUS_FINISHED
        )
        rgb_edit = b.rgb_outputs["rgb_output_32x32"].clone()
        assert rgb_edit.shape == (1, 32, 32, 3)

        # 3. T2I path on the same unified modules matches compacted prompt embeddings and diverges in RGB.
        edit_prompt_embeds = b.arena.slot_view(1, "prompt_embeds").clone()
        b.token_ids.zero_()
        b.vision_token_indices.fill_(-1)
        t2i_toks = [_SYNTH_IM_START_ID, 2, 5, 7, 8, _SYNTH_IM_END_ID]
        b.token_ids[: len(t2i_toks)] = torch.tensor(t2i_toks, dtype=torch.int32)
        b.query_lengths[0] = len(t2i_toks)
        vs.feature_slot.fill_(-1)
        forwards["encode_b1_t16"]()
        assert int(b.arena.slot_view(1, "has_ref_image").item()) == 0
        assert torch.equal(b.arena.slot_view(1, "prompt_embeds"), edit_prompt_embeds)
        assert float(b.arena.slot_view(1, "ref_latents").abs().max()) == 0.0
        for step in range(2):
            b.diffusion_step_index[0] = step
            forwards["denoise_b1_p64"]()
        forwards["decode_b1_32x32"]()
        rgb_t2i = b.rgb_outputs["rgb_output_32x32"].clone()
        assert not torch.equal(rgb_edit, rgb_t2i)

        # 4. Inactive-row & out-of-bounds isolation (plus out-of-range step_index clamping) across ENCODE/DENOISE/DECODE.
        saved_arena = b.arena.backing.clone()
        for live_val, bad_slot, bad_row, bad_step in (
            (0, 0, 1, -1),
            (0, 0, 1, 999),
            (1, -1, 1, 0),
            (1, b.slots + 3, 1, 0),
            (1, 0, 0, 0),
            (1, 0, 999, 0),
        ):
            b.live_rows.fill_(live_val)
            b.row_slot_ids[0] = bad_slot
            b.request_state_rows[0, 0] = bad_row
            b.diffusion_step_index[0] = bad_step
            for graph_name in ("encode_b1_t16", "denoise_b1_p64", "decode_b1_32x32"):
                forwards[graph_name]()
                assert torch.equal(b.arena.backing, saved_arena), f"{graph_name} mutated arena on inactive row"
                if live_val == 0 or bad_slot < 0 or bad_slot >= b.slots:
                    assert bool((b.completion_records[1, :, 5] == STATUS_INACTIVE).all())

        # Populate a second feature slot owned by slot=1 (gen=1) to verify cross-fslot spoofing rejection.
        b.frame_index.fill_(0)
        b.submission_sequence.fill_(15)
        _load_vision_buffers(buf_dict, pixels, pos_ids, interp_idx, interp_w, n_patches, slot=1, gen=1, fslot=1)
        forwards["vision_p16"]()
        assert int(vs.fslot_owner[1].item()) == 1
        assert int(vs.fslot_generation[1].item()) == 1

        # Restore valid slot/row for error-path checks.
        b.frame_index.fill_(1)
        b.live_rows.fill_(1)
        b.row_slot_ids[0] = 0
        b.row_generations[0] = 1
        b.request_state_rows[0, 0] = 1

        # 5. ENCODE validation errors: generation mismatch, cross-fslot spoofing, out-of-range
        #    vision_token_indices, missing vision_feature_slot, and missing live vision tokens.
        for mutate_label, mutate_fn in (
            ("gen_mismatch", lambda: (b.row_generations.__setitem__(0, 99), vs.feature_slot.fill_(0))),
            (
                "cross_fslot_spoof",
                lambda: (
                    b.row_generations.__setitem__(0, 1),
                    vs.feature_slot.fill_(1),
                    b.vision_token_indices.__setitem__(3, 0),
                ),
            ),
            (
                "oob_vis_idx",
                lambda: (
                    b.row_generations.__setitem__(0, 1),
                    vs.feature_slot.fill_(0),
                    b.vision_token_indices.__setitem__(3, 5),
                ),
            ),
            (
                "vis_idx_without_fslot",
                lambda: (
                    b.row_generations.__setitem__(0, 1),
                    vs.feature_slot.fill_(-1),
                    b.vision_token_indices.__setitem__(3, 0),
                ),
            ),
            (
                "fslot_without_live_vis_tokens",
                lambda: (
                    b.row_generations.__setitem__(0, 1),
                    vs.feature_slot.fill_(0),
                ),
            ),
        ):
            b.token_ids[: len(edit_toks)] = torch.tensor(edit_toks, dtype=torch.int32)
            b.query_lengths[0] = len(edit_toks)
            b.vision_token_indices.fill_(-1)
            mutate_fn()
            forwards["encode_b1_t48"]()
            assert int(b.completion_records[1, 0, 5].item()) == STATUS_ERROR, mutate_label
            assert int(b.completion_records[1, 0, 6].item()) == 1, mutate_label
            assert torch.equal(b.arena.backing, saved_arena), mutate_label

        # Stale fslot_generation (same slot, newer generation re-encoded onto another fslot) and
        # mismatched live vision-token count (< vs.count[slot]) must both fail with STATUS_ERROR.
        wide_rgb = torch.rand((3, 32, 64), dtype=torch.float32) * 2.0 - 1.0
        w_pix, w_pos, w_idx, w_w, w_n_p = _make_qwen_patches_from_rgb(wide_rgb, patch_capacity=16)
        assert w_n_p == 8  # 2 vision features.
        b.frame_index.fill_(0)
        b.submission_sequence.fill_(16)
        _load_vision_buffers(buf_dict, w_pix, w_pos, w_idx, w_w, w_n_p, slot=0, gen=2, fslot=1)
        forwards["vision_p16"]()
        assert int(vs.count[0].item()) == 2
        assert int(vs.fslot_owner[1].item()) == 0
        assert int(vs.fslot_generation[1].item()) == 2
        assert int(vs.fslot_generation[0].item()) == 1

        b.frame_index.fill_(1)
        b.row_slot_ids[0] = 0
        b.row_generations[0] = 2
        edit_toks_2 = [_SYNTH_IM_START_ID, 2, 5, _SYNTH_IMAGE_TOKEN_ID, _SYNTH_IMAGE_TOKEN_ID, 7, 8, _SYNTH_IM_END_ID]
        b.token_ids[: len(edit_toks_2)] = torch.tensor(edit_toks_2, dtype=torch.int32)
        b.query_lengths[0] = len(edit_toks_2)
        for mutate_label, fslot_val, vis_indices in (
            ("stale_fslot_generation", 0, (0, 1)),
            ("truncated_live_vis_count", 1, (0,)),
        ):
            b.vision_token_indices.fill_(-1)
            for offset, vis_val in enumerate(vis_indices):
                b.vision_token_indices[3 + offset] = vis_val
            vs.feature_slot.fill_(fslot_val)
            forwards["encode_b1_t48"]()
            assert int(b.completion_records[1, 0, 5].item()) == STATUS_ERROR, mutate_label
            assert int(b.completion_records[1, 0, 6].item()) == 1, mutate_label
            assert torch.equal(b.arena.backing, saved_arena), mutate_label

        # 6. PreparedQwenVisionGeneration validation error branches leave vision_state untouched.
        saved_vs = _snapshot_vision_state(vs)
        error_cases = [
            ("zero_gen", lambda: vi.vision_generation.fill_(0)),
            ("zero_count", lambda: (vi.vision_num_patches.fill_(0), vi.vision_cu_seqlens.__setitem__(1, 0))),
            ("over_capacity", lambda: (vi.vision_num_patches.fill_(20), vi.vision_cu_seqlens.__setitem__(1, 20))),
            ("non_mult4", lambda: (vi.vision_num_patches.fill_(6), vi.vision_cu_seqlens.__setitem__(1, 6))),
            ("nonzero_offset", lambda: vi.vision_feature_offset.fill_(1)),
            ("bad_cu_seqlens", lambda: vi.vision_cu_seqlens.__setitem__(1, 2)),
            ("bad_fslot", lambda: vs.feature_slot.fill_(vs.feature_slots)),
            ("nan_pixel", lambda: vi.vision_pixel_values.__setitem__((0, 0), float("nan"))),
            ("oob_interp_idx", lambda: vi.vision_interpolation_indices.__setitem__((0, 0), 99999)),
            ("oob_interp_w", lambda: vi.vision_interpolation_weights.__setitem__((0, 0), 1.5)),
            ("oob_position", lambda: vi.vision_position_ids.__setitem__((0, 0), 512)),
        ]
        for label, corrupt_fn in error_cases:
            b.frame_index.fill_(0)
            _load_vision_buffers(buf_dict, pixels, pos_ids, interp_idx, interp_w, n_patches, slot=0, gen=2, fslot=0)
            corrupt_fn()
            forwards["vision_p16"]()
            assert int(b.completion_records[0, 0, 5].item()) == STATUS_ERROR, label
            assert int(b.completion_records[0, 0, 6].item()) == 1, label
            _assert_vision_state_unchanged(vs, saved_vs, label)

        # Inactive vision_slot (-1) reports STATUS_INACTIVE and leaves vision_state untouched.
        b.frame_index.fill_(0)
        _load_vision_buffers(buf_dict, pixels, pos_ids, interp_idx, interp_w, n_patches, slot=-1, gen=2, fslot=0)
        forwards["vision_p16"]()
        assert bool((b.completion_records[0, :, 5] == STATUS_INACTIVE).all())
        _assert_vision_state_unchanged(vs, saved_vs, "inactive_vision_slot")

        # Non-finite vision encoder output is rejected cleanly with STATUS_ERROR without mutating vision_state.
        class _NanVisionEncoder(nn.Module):
            patch_capacity = 16

            def forward(
                self, pixel_values: torch.Tensor, position_ids: torch.Tensor, num_patches: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return (
                    torch.full_like(vs.vae_latents[0], float("nan")),
                    torch.zeros_like(vs.vae_grid[0]),
                )

        nan_vision_fwd = PreparedQwenVisionGeneration(
            _NanVisionEncoder(),
            vi,
            vs,
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            slots=b.slots,
        )
        b.frame_index.fill_(0)
        _load_vision_buffers(buf_dict, pixels, pos_ids, interp_idx, interp_w, n_patches, slot=0, gen=3, fslot=0)
        nan_vision_fwd()
        assert int(b.completion_records[0, 0, 5].item()) == STATUS_ERROR
        assert int(b.completion_records[0, 0, 6].item()) == 1
        _assert_vision_state_unchanged(vs, saved_vs, "nan_vision_output")

    # Verify explicit `image_concurrency` honors custom vision feature slot counts in runtime buffers & contract.
    built_ic1, cfg_ic1 = _build_edit_pipeline(
        patch_capacities=(16,),
        vae_canvases=((32, 32),),
        image_concurrency=1,
    )
    assert built_ic1.buffers.vision_state.feature_slots == 1
    assert cfg_ic1["model_contract"]["vision"]["feature_slots"] == 1


def test_flux2_klein_weight_declaration_full_coverage():
    """Verify exact coverage, uniqueness, and zero leaked/excluded weights for both edit & T2I modes."""
    qwen3, dit, vae = _build_tiny_flux2_modules(seed=41, dtype=torch.bfloat16)
    enc = Flux2KleinTextEncoder(qwen3, out_layers=(1, 2, 3), pad_token_id=_SYNTH_PAD_ID).eval()

    base_expected = {
        **{f"encode.{k}": p for k, p in enc.named_parameters()},
        **{f"transformer.{k}": p for k, p in dit.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in vae.decoder.named_parameters()},
        **{f"vae.post_quant_conv.{k}": p for k, p in vae.post_quant_conv.named_parameters()},
        "vae.bn.running_mean": vae.bn.running_mean,
        "vae.bn.running_var": vae.bn.running_var,
    }
    qwen_excluded = {
        **{f"qwen3.layer3.{k}": p for k, p in qwen3.model.layers[3].named_parameters()},
        **{f"qwen3.layer4.{k}": p for k, p in qwen3.model.layers[4].named_parameters()},
        **{f"qwen3.norm.{k}": p for k, p in qwen3.model.norm.named_parameters()},
        **{f"qwen3.lm_head.{k}": p for k, p in qwen3.lm_head.named_parameters()},
    }
    vae_enc_tensors = {
        **{f"vae.encoder.{k}": p for k, p in vae.encoder.named_parameters()},
        **{f"vae.quant_conv.{k}": p for k, p in vae.quant_conv.named_parameters()},
    }

    for include_enc in (True, False):
        expected = {**base_expected, **(vae_enc_tensors if include_enc else {})}
        excluded = {**qwen_excluded, **({} if include_enc else vae_enc_tensors)}
        decl = declare_flux2_klein_weights(enc, dit, vae, include_vae_encoder=include_enc)
        _assert_weight_declaration_coverage(decl, expected_tensors=expected, excluded_tensors=excluded)


def test_flux2_klein_streaming_bf16_loader_roundtrip(tmp_path: Path):
    """Verify shard-by-shard BF16 streaming skips unused layers/encoder and matches from_pretrained bit-for-bit."""
    from transformers import Qwen3Model

    src_dir = tmp_path / "bf16_flux2"
    qwen3_lm, dit_init, vae_init = _build_tiny_flux2_modules(seed=53, dtype=torch.bfloat16)
    qwen3_lm.save_pretrained(src_dir / "text_encoder", safe_serialization=True)
    dit_init.save_pretrained(src_dir / "transformer", safe_serialization=True)
    vae_init.save_pretrained(src_dir / "vae", safe_serialization=True)

    # Repack transformer into a 2-shard indexed safetensors layout to exercise `discover_component_shards`.
    dit_dir = src_dir / "transformer"
    (dit_dir / "diffusion_pytorch_model.safetensors").unlink()
    dit_sd = {k: v.contiguous() for k, v in dit_init.state_dict().items()}
    dit_keys = sorted(dit_sd)
    mid = len(dit_keys) // 2
    shard_1 = "diffusion_pytorch_model-00001-of-00002.safetensors"
    shard_2 = "diffusion_pytorch_model-00002-of-00002.safetensors"
    save_file({k: dit_sd[k] for k in dit_keys[:mid]}, str(dit_dir / shard_1))
    save_file({k: dit_sd[k] for k in dit_keys[mid:]}, str(dit_dir / shard_2))
    weight_map = {k: (shard_1 if idx < mid else shard_2) for idx, k in enumerate(dit_keys)}
    (dit_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    discovered = discover_component_shards(
        dit_dir, index_names=("diffusion_pytorch_model.safetensors.index.json",)
    )
    assert [p.name for p in discovered] == [shard_1, shard_2]

    qwen3_ref = Qwen3Model.from_pretrained(src_dir / "text_encoder", dtype=torch.bfloat16).eval()
    dit_ref = Flux2Transformer2DModel.from_pretrained(dit_dir, torch_dtype=torch.bfloat16).eval()
    vae_ref = AutoencoderKLFlux2.from_pretrained(src_dir / "vae", torch_dtype=torch.bfloat16).eval()

    # 1. Unified edit streaming load: keeps layers 0..2, transformer, and full VAE; skips layers 3..4 & norm.
    te_s, dit_s, vae_s = load_flux2_klein_components(
        src_dir, device="cpu", dtype=torch.bfloat16, include_vae_encoder=True, max_retained_layers=3
    )
    assert all(p.is_meta for p in te_s.layers[3].parameters())
    assert all(p.is_meta for p in te_s.layers[4].parameters())
    assert all(p.is_meta for p in te_s.norm.parameters())
    assert all(not p.is_meta for p in te_s.layers[2].parameters())

    ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31]], dtype=torch.long)
    latents = torch.randn((1, 24, 16), dtype=torch.float32)
    img_in = torch.rand((1, 3, 24, 32), dtype=torch.float32) * 2.0 - 1.0
    with torch.no_grad():
        p_ref = Flux2KleinTextEncoder(qwen3_ref, out_layers=(1, 2, 3), pad_token_id=_SYNTH_PAD_ID).eval()(ids)
        p_str = Flux2KleinTextEncoder(te_s, out_layers=(1, 2, 3), pad_token_id=_SYNTH_PAD_ID).eval()(ids)
        assert torch.equal(p_str, p_ref)

        d_ref = Flux2KleinDenoiser(dit_ref, width=96, height=64, text_seq_len=8, num_steps=4).eval()(
            latents, p_ref, torch.tensor(0, dtype=torch.int32)
        )
        d_str = Flux2KleinDenoiser(dit_s, width=96, height=64, text_seq_len=8, num_steps=4).eval()(
            latents, p_str, torch.tensor(0, dtype=torch.int32)
        )
        assert torch.equal(d_str, d_ref)

        v_ref = Flux2KleinVisionEncoder(
            vae_ref, patch_capacity=16, vae_canvases=((32, 24),), max_ref_tokens=48, vae_spatial_compression=2
        ).eval()
        v_str = Flux2KleinVisionEncoder(
            vae_s, patch_capacity=16, vae_canvases=((32, 24),), max_ref_tokens=48, vae_spatial_compression=2
        ).eval()
        assert torch.equal(v_str.encode_image_tensor(img_in), v_ref.encode_image_tensor(img_in))

        dec_ref = Flux2KleinDecoder(vae_ref, width=32, height=24, vae_spatial_compression=2).eval()
        dec_str = Flux2KleinDecoder(vae_s, width=32, height=24, vae_spatial_compression=2).eval()
        dec_lat = torch.randn((1, 48, 16), dtype=torch.float32)
        assert torch.equal(dec_str(dec_lat), dec_ref(dec_lat))

    # 2. T2I-only streaming load: omits vae.encoder & quant_conv completely.
    _, _, vae_t2i = load_flux2_klein_components(
        src_dir, device="cpu", dtype=torch.bfloat16, include_vae_encoder=False, max_retained_layers=3
    )
    assert vae_t2i.encoder is None
    assert vae_t2i.quant_conv is None
    with torch.no_grad():
        assert torch.equal(
            Flux2KleinDecoder(vae_t2i, width=32, height=24, vae_spatial_compression=2).eval()(dec_lat),
            dec_ref(dec_lat),
        )

    # 3. Missing shard in an indexed component raises FileNotFoundError; missing VAE encoder raises RuntimeError.
    (dit_dir / shard_2).unlink()
    with pytest.raises(FileNotFoundError, match="missing safetensors shard"):
        discover_component_shards(dit_dir, index_names=("diffusion_pytorch_model.safetensors.index.json",))

    stripped_vae = tmp_path / "stripped_vae"
    stripped_vae.mkdir()
    (stripped_vae / "config.json").write_text((src_dir / "vae" / "config.json").read_text(encoding="utf-8"))
    dec_only_sd = {
        k: v.contiguous()
        for k, v in vae_ref.state_dict().items()
        if not k.startswith(("encoder.", "quant_conv."))
    }
    save_file(dec_only_sd, str(stripped_vae / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(RuntimeError, match="--language-model-only"):
        load_flux2_vae_streaming(stripped_vae, device="cpu", include_encoder=True)


def test_flux2_klein_chat_template():
    tmpl = Template(FLUX2_KLEIN_CHAT_TEMPLATE)
    rendered_t2i = tmpl.render(
        messages=[{"role": "user", "content": "A red fox"}],
        add_generation_prompt=True,
    )
    assert rendered_t2i == "<|im_start|>user\nA red fox<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    rendered_edit = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://0"}},
                    {"type": "text", "text": "A red fox"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert (
        rendered_edit
        == "<|im_start|>user\n<|image_pad|>A red fox<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert RECIPE.checkpoints[0].architecture == "Flux2KleinPipeline"
    assert MAX_REF_LATENT_TOKENS == 2304
    assert VISION_PATCH_CAPACITIES == (1024, 2304)
    assert VISION_FEATURES_PER_REQUEST == 576


def test_real_checkpoint_bf16_planner_tokenizer_and_streaming_vae_parity():
    snapshot = find_cached_snapshot("black-forest-labs/FLUX.2-klein-4B", RECIPE.checkpoints[0].revision)
    if snapshot is None:
        pytest.skip("cached black-forest-labs/FLUX.2-klein-4B Hugging Face snapshot not present locally")

    # 1. Exact 0 B BF16 planner weight delta for unified and --language-model-only.
    ret_edit = 0
    vae_enc_bytes = 0
    for comp in ("text_encoder", "transformer", "vae"):
        for shard in sorted((snapshot / comp).glob("*.safetensors")):
            with shard.open("rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len))
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                nb = meta["data_offsets"][1] - meta["data_offsets"][0]
                if comp == "text_encoder":
                    nk = key.removeprefix("model.")
                    if nk.startswith(("norm.", "lm_head.")):
                        continue
                    if nk.startswith("layers.") and int(nk.split(".")[1]) >= 27:
                        continue
                elif comp == "vae" and key.startswith(("encoder.", "quant_conv.")):
                    vae_enc_bytes += nb
                ret_edit += nb

    resolved = resolve("flux2-klein-4b")
    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint)
    assert Flux2KleinParameters().adjust_weights_bytes(resolved.checkpoint.device_bytes, ctx) == ret_edit
    assert (
        Flux2KleinParameters(
            vision=VisionParameters(separable_encoder=True, language_model_only=True)
        ).adjust_weights_bytes(resolved.checkpoint.device_bytes, ctx)
        == ret_edit - vae_enc_bytes
    )

    # 2. Real Qwen3 tokenizer vision token IDs and `<|image_pad|>` stripping parity.
    img_tid, vid_tid, vs_tid, ve_tid = extract_flux2_vision_token_ids(snapshot / "tokenizer", vocab_size=151936)
    assert (img_tid, vid_tid, vs_tid, ve_tid) == (151655, 151656, 151652, 151653)
    tok = Tokenizer.from_file(str(snapshot / "tokenizer" / "tokenizer.json"))
    tmpl = Template(FLUX2_KLEIN_CHAT_TEMPLATE)
    qwen_tiny, _, _ = _build_tiny_flux2_modules(seed=70)
    dummy_enc = Flux2KleinTextEncoder(
        qwen_tiny,
        out_layers=(1, 2, 3),
        pad_token_id=151643,
        image_token_id=img_tid,
        vision_start_token_id=vs_tid,
        vision_end_token_id=ve_tid,
    )
    for prompt in ("make the sky sunset", "change the coat to red wool", ""):
        t2i_ids = tok.encode(
            tmpl.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True),
            add_special_tokens=False,
        ).ids
        clean_ids, clean_len = _compact_edit_prompt(dummy_enc, tok, tmpl, prompt, img_tid, n_img_tokens=576)
        assert int(clean_len.item()) == len(t2i_ids)
        assert clean_ids[0, : len(t2i_ids)].tolist() == t2i_ids

    # 3. Streaming BF16 AutoencoderKLFlux2 encode & decode parity vs Diffusers from_pretrained.
    vae_raw = AutoencoderKLFlux2.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.bfloat16).eval()
    vae_stream = load_flux2_vae_streaming(snapshot / "vae", device="cpu", dtype=torch.bfloat16, include_encoder=True)
    assert torch.equal(vae_stream.bn.running_mean, vae_raw.bn.running_mean)
    assert torch.equal(vae_stream.bn.running_var, vae_raw.bn.running_var)

    sample_img = snapshot / "editing.jpg"
    if sample_img.is_file():
        pil_img = Image.open(sample_img).convert("RGB").resize((256, 256))
        img_m11 = torch.from_numpy(np.asarray(pil_img, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)
    else:
        torch.manual_seed(72)
        img_m11 = torch.rand((1, 3, 256, 256), dtype=torch.float32) * 2.0 - 1.0

    vis_enc = Flux2KleinVisionEncoder(
        vae_stream, patch_capacity=256, vae_canvases=((256, 256),), max_ref_tokens=256
    ).eval()
    with torch.no_grad():
        got_packed = vis_enc.encode_image_tensor(img_m11)
        ref_mu = vae_raw.encode(img_m11.to(torch.bfloat16)).latent_dist.mode()
        ref_patch = Flux2KleinPipeline._patchify_latents(ref_mu)
        bn_mean = vae_raw.bn.running_mean.view(1, -1, 1, 1).to(ref_patch.dtype)
        bn_std = torch.sqrt(vae_raw.bn.running_var.view(1, -1, 1, 1).to(ref_patch.dtype) + vae_raw.config.batch_norm_eps)
        ref_packed = Flux2KleinPipeline._pack_latents((ref_patch - bn_mean) / bn_std)
        assert float(F.cosine_similarity(got_packed.float().reshape(-1), ref_packed.float().reshape(-1), dim=0)) > 0.9999

        torch.manual_seed(71)
        packed_lat = torch.randn((1, 64, 128), dtype=torch.float32) * 0.5
        dec_stream = Flux2KleinDecoder(vae_stream, width=128, height=128, squeeze_batch=True).eval()
        dec_raw = Flux2KleinDecoder(vae_raw, width=128, height=128, squeeze_batch=True).eval()
        assert torch.equal(dec_stream(packed_lat), dec_raw(packed_lat))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_flux2_klein_cuda_varlen_bf16_parity(monkeypatch):
    """Verify CUDA BF16 `varlen_attn_out` matches eager `Flux2Transformer2DModel` and SDPA fallback."""
    assert flux2_model._VARLEN_ATTN_OUT is not None, "CUDA build must expose torch.nn.attention.varlen.varlen_attn_out"
    device = torch.device("cuda", 0)
    text_seq_len = 8
    dit_bf16, den_t2i, den_uni = _make_tiny_96x64_denoisers(
        seed=59, dtype=torch.bfloat16, device=device, text_seq_len=text_seq_len
    )

    torch.manual_seed(60)
    latents = torch.randn((1, 24, 16), dtype=torch.float32, device=device)
    prompt_embeds = torch.randn((1, text_seq_len, 192), dtype=torch.bfloat16, device=device)
    w_t = torch.tensor([64], dtype=torch.int32, device=device)
    h_t = torch.tensor([96], dtype=torch.int32, device=device)

    ref_active = torch.randn((1, 12, 16), dtype=torch.bfloat16, device=device)
    ref_padded = torch.cat((ref_active, torch.randn((1, 8, 16), dtype=torch.bfloat16, device=device) * 50.0), dim=1)
    ref_grid = torch.tensor([3, 4], dtype=torch.int32, device=device)
    has_ref_one = torch.tensor([1], dtype=torch.int32, device=device)
    has_ref_zero = torch.tensor([0], dtype=torch.int32, device=device)

    txt_ids = Flux2KleinPipeline._prepare_text_ids(prompt_embeds).to(device)
    img_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros((1, 16, 6, 4))).to(device)
    ref_ids = Flux2KleinPipeline._prepare_image_ids([torch.zeros((1, 16, 3, 4))], scale=10).to(device)
    t_val = den_uni.schedule.timestep_at(0).to(torch.bfloat16)

    eager_edit = dit_bf16(
        hidden_states=torch.cat((latents.to(torch.bfloat16), ref_active), dim=1),
        timestep=t_val,
        guidance=None,
        encoder_hidden_states=prompt_embeds,
        txt_ids=txt_ids,
        img_ids=torch.cat((img_ids, ref_ids), dim=1),
        return_dict=False,
    )[0][:, :24, :]
    varlen_edit = den_uni.predict_velocity(
        latents, prompt_embeds, 0, image_width=w_t, image_height=h_t,
        ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref_one,
    )
    varlen_t2i = den_uni.predict_velocity(
        latents, prompt_embeds, 0, image_width=w_t, image_height=h_t,
        ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref_zero,
    )
    ref_t2i = den_t2i.predict_velocity(latents, prompt_embeds, 0, image_width=w_t, image_height=h_t)

    monkeypatch.setattr(flux2_model, "_VARLEN_ATTN_OUT", None)
    sdpa_edit = den_uni.predict_velocity(
        latents, prompt_embeds, 0, image_width=w_t, image_height=h_t,
        ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref_one,
    )
    sdpa_t2i = den_uni.predict_velocity(
        latents, prompt_embeds, 0, image_width=w_t, image_height=h_t,
        ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref_zero,
    )

    assert float((varlen_edit.float() - eager_edit.float()).abs().max()) < 2e-2
    assert float((varlen_edit.float() - sdpa_edit.float()).abs().max()) < 2e-2
    assert float((varlen_t2i.float() - ref_t2i.float()).abs().max()) < 2e-2
    assert float((varlen_t2i.float() - sdpa_t2i.float()).abs().max()) < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
@pytest.mark.parametrize("enable_edits", [True, False])
def test_flux2_klein_cuda_graph_capture_and_replay(enable_edits: bool, tmp_path: Path):
    """Capture and replay unified & T2I-only FLUX.2-klein CUDA graphs with scratch poisoning & determinism."""
    tok_dir = _build_synthetic_flux2_tokenizer_dir(tmp_path / f"tok_{enable_edits}")
    qwen3, dit, vae = _build_tiny_flux2_modules(seed=61, dtype=torch.bfloat16)

    params = Flux2KleinParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="32x32,32x24,24x32", spatial_multiple=4, min_side=16, max_side=64
        ),
        steps=3,
        max_text_tokens=16,
        vision=VisionParameters(separable_encoder=True, language_model_only=not enable_edits),
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=48 if enable_edits else 16,
    )
    config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
    prepared = prepare_from_modules(
        text_encoder=qwen3,
        transformer=dit,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        model_id="test/flux2-klein-synth",
        served_model_name="FLUX.2-klein-Synth",
        text_buckets=(16, 48) if enable_edits else (16,),
        patch_capacities=(16, 64),
        features_per_request=16,
        vae_canvases=((32, 32), (32, 24), (24, 32)),
        vae_canvases_small=((32, 32), (32, 24), (24, 32)),
        max_ref_tokens=64,
        vae_spatial_compression=2,
        out_layers=(1, 2, 3),
        pad_token_id=_SYNTH_PAD_ID,
    )
    try:
        mc = prepared.server_config["model_contract"]
        assert mc["iteration_bounds"] == {"default_steps": 3, "min_steps": 3, "max_steps": 3}
        base_graphs = {
            "encode_b1_t16",
            "denoise_b1_p64",
            "denoise_b1_p48",
            "decode_b1_32x32",
            "decode_b1_32x24",
            "decode_b1_24x32",
        }
        if not enable_edits:
            assert vae.encoder is None
            assert vae.quant_conv is None
            assert set(prepared.graphs) == base_graphs
        else:
            assert set(prepared.graphs) == base_graphs | {"vision_p16", "vision_p64", "encode_b1_t48"}
            assert int(prepared.buffers["vision_slot"].item()) == -1

        bufs = prepared.buffers
        exec_buffers = prepared.resources[0]
        device = torch.device("cuda", 0)

        # Verify `export_zero_ranges` covers zero-initialized I/O, completion, RGB, and vision buffers
        # while excluding dynamic `state_pool` (owned by CoreStorage STATE_ROWS).
        assert prepared.export_zero_ranges
        zero_intervals = [(int(r[0]), int(r[0]) + int(r[1])) for r in prepared.export_zero_ranges]
        expected_zero_tensors: list[tuple[str, torch.Tensor]] = [
            (key, bufs[key])
            for key in ("completion_records", "token_ids", "rgb_output_32x32", "rgb_output_32x24", "rgb_output_24x32")
        ]
        non_zero_tensors: list[torch.Tensor] = [bufs["state_pool"]]
        if enable_edits:
            expected_zero_tensors.extend(
                [
                    ("prefill_positions", bufs["prefill_positions"]),
                    ("vision_token_indices", bufs["vision_token_indices"]),
                    ("vision_pixel_values", bufs["vision_pixel_values"]),
                    ("vision_state.vae_latents", exec_buffers.vision_state.vae_latents),
                    ("vision_state.vae_grid", exec_buffers.vision_state.vae_grid),
                    ("vision_state.fslot_generation", exec_buffers.vision_state.fslot_generation),
                ]
            )
            non_zero_tensors.extend([bufs["vision_feature_slot"], exec_buffers.vision_state.fslot_owner])
        for name, t in expected_zero_tensors:
            start, end = int(t.data_ptr()), int(t.data_ptr()) + t.nbytes
            assert any(lo <= start and end <= hi for lo, hi in zero_intervals), f"{name} missing from export_zero_ranges"
        for t in non_zero_tensors:
            t_start, t_end = int(t.data_ptr()), int(t.data_ptr()) + t.nbytes
            assert not any(lo <= t_start and t_end <= hi for lo, hi in zero_intervals)

        def _bind_slot(
            *, slot: int, state_row: int, gen: int, seq: int | None = None, seed: int | None = None
        ) -> None:
            if seq is not None:
                bufs["frame_index"].fill_(0)
                bufs["submission_sequence"].fill_(seq)
                bufs["live_rows"].fill_(1)
            bufs["row_slot_ids"].fill_(-1)
            bufs["row_slot_ids"][0] = slot
            bufs["row_generations"].fill_(0)
            bufs["row_generations"][0] = gen
            bufs["request_state_rows"].fill_(0)
            bufs["request_state_rows"][slot, 0] = state_row
            if seed is not None:
                bufs["sampling_seed"][0] = seed

        def _stage_encode(
            *,
            slot: int,
            state_row: int,
            gen: int,
            fslot: int,
            seed: int,
            with_image: bool,
            width: int,
            height: int,
            prompt_toks: list[int],
            ref_rgb: torch.Tensor | None = None,
            vision_graph: str = "vision_p16",
        ) -> None:
            bufs["frame_index"].fill_(0)
            bufs["submission_sequence"].fill_(1)
            if with_image:
                patch_cap = 64 if vision_graph == "vision_p64" else 16
                if ref_rgb is None:
                    img_h, img_w = (64, 128) if vision_graph == "vision_p64" else (32, 32)
                    ref_rgb = torch.linspace(-0.5, 0.5, 3 * img_h * img_w, dtype=torch.float32).view(3, img_h, img_w)
                pix, pos, i_idx, i_w, n_p = _make_qwen_patches_from_rgb(ref_rgb, patch_capacity=patch_cap)
                _load_vision_buffers(bufs, pix, pos, i_idx, i_w, n_p, slot=slot, gen=gen, fslot=fslot)
                prepared.graphs[vision_graph].replay()

            patch_tokens = (width // 4) * (height // 4)
            seed_buffers_for_capture(
                exec_buffers,
                resolution=DiffusionResolutionSpec(width=width, height=height, patch_tokens=patch_tokens),
                token_capacity=48 if with_image else 16,
                steps=3,
            )
            _bind_slot(slot=slot, state_row=state_row, gen=gen, seed=seed)
            bufs["token_ids"].zero_()
            if with_image:
                n_features = int(n_p.item()) // 4
                img_pos = prompt_toks.index(_SYNTH_IMAGE_TOKEN_ID)
                expanded_toks = (
                    prompt_toks[:img_pos]
                    + [_SYNTH_IMAGE_TOKEN_ID] * n_features
                    + prompt_toks[img_pos + 1 :]
                )
                bufs["vision_token_indices"].fill_(-1)
                bufs["vision_token_indices"][img_pos : img_pos + n_features] = torch.arange(
                    n_features, dtype=torch.int32, device=device
                )
                bufs["vision_feature_slot"].fill_(fslot)
                enc_graph = "encode_b1_t48"
            else:
                expanded_toks = prompt_toks
                if enable_edits:
                    bufs["vision_token_indices"].fill_(-1)
                    bufs["vision_feature_slot"].fill_(-1)
                enc_graph = "encode_b1_t16"
            bufs["token_ids"][: len(expanded_toks)] = torch.tensor(expanded_toks, dtype=torch.int32, device=device)
            bufs["query_lengths"][0] = len(expanded_toks)
            prepared.graphs[enc_graph].replay()

        def _stage_denoise_step(
            *, slot: int, state_row: int, gen: int, seed: int, width: int, height: int, step: int
        ) -> None:
            patch_tokens = (width // 4) * (height // 4)
            _bind_slot(slot=slot, state_row=state_row, gen=gen, seq=step + 2, seed=seed)
            bufs["image_width"].fill_(width)
            bufs["image_height"].fill_(height)
            bufs["diffusion_step_index"][0] = step
            prepared.graphs[f"denoise_b1_p{patch_tokens}"].replay()

        def _stage_decode(*, slot: int, state_row: int, gen: int, width: int, height: int) -> torch.Tensor:
            _bind_slot(slot=slot, state_row=state_row, gen=gen, seq=10)
            out_key = f"rgb_output_{width}x{height}"
            bufs[out_key].fill_(123)
            prepared.graphs[f"decode_b1_{width}x{height}"].replay()
            torch.cuda.synchronize(device)
            assert int(bufs["completion_records"][0, slot, 5].item()) == STATUS_FINISHED
            return bufs[out_key].clone()

        def _run_once(
            seed: int,
            with_image: bool,
            *,
            width: int = 32,
            height: int = 32,
            vision_graph: str = "vision_p16",
            slot: int = 0,
            state_row: int = 1,
            gen: int = 1,
            fslot: int = 0,
            prompt_toks: list[int] | None = None,
            ref_rgb: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if prompt_toks is None:
                prompt_toks = (
                    [_SYNTH_IM_START_ID, 2, 5, _SYNTH_IMAGE_TOKEN_ID, 7, _SYNTH_IM_END_ID]
                    if with_image
                    else [_SYNTH_IM_START_ID, 2, 5, 7, _SYNTH_IM_END_ID]
                )
            _stage_encode(
                slot=slot,
                state_row=state_row,
                gen=gen,
                fslot=fslot,
                seed=seed,
                with_image=with_image,
                width=width,
                height=height,
                prompt_toks=prompt_toks,
                ref_rgb=ref_rgb,
                vision_graph=vision_graph,
            )
            for step in range(3):
                _stage_denoise_step(
                    slot=slot, state_row=state_row, gen=gen, seed=seed, width=width, height=height, step=step
                )
            return _stage_decode(slot=slot, state_row=state_row, gen=gen, width=width, height=height)

        out_a = _run_once(seed=42, with_image=enable_edits)
        # Verify zero steady-state CUDA allocation drift across repeated graph replays (Principle 12).
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        for _ in range(3):
            bufs["state_pool"].fill_(0x5A)
            out_repeat = _run_once(seed=42, with_image=enable_edits)
            assert torch.equal(out_a, out_repeat)
            del out_repeat
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before

        out_c = _run_once(seed=99, with_image=enable_edits)
        assert not torch.equal(out_a, out_c)

        # Verify 2-slot interleaved CUDA graph execution across (slot=0, row=1, fslot=0) and
        # (slot=1, row=2, fslot=1) with distinct prompts, reference images, and seeds (Principle 7).
        toks_0 = (
            [_SYNTH_IM_START_ID, 2, 5, _SYNTH_IMAGE_TOKEN_ID, 7, _SYNTH_IM_END_ID]
            if enable_edits
            else [_SYNTH_IM_START_ID, 2, 5, 7, _SYNTH_IM_END_ID]
        )
        toks_1 = (
            [_SYNTH_IM_START_ID, 3, 9, _SYNTH_IMAGE_TOKEN_ID, 11, 13, _SYNTH_IM_END_ID]
            if enable_edits
            else [_SYNTH_IM_START_ID, 3, 9, 11, 13, _SYNTH_IM_END_ID]
        )
        ref_0 = torch.linspace(-0.8, 0.2, 3 * 32 * 32, dtype=torch.float32).view(3, 32, 32)
        ref_1 = torch.linspace(0.9, -0.6, 3 * 32 * 32, dtype=torch.float32).view(3, 32, 32)
        iso_slot0 = _run_once(
            seed=101, with_image=enable_edits, slot=0, state_row=1, gen=11, fslot=0, prompt_toks=toks_0, ref_rgb=ref_0
        )
        iso_slot1 = _run_once(
            seed=202, with_image=enable_edits, slot=1, state_row=2, gen=12, fslot=1, prompt_toks=toks_1, ref_rgb=ref_1
        )
        assert not torch.equal(iso_slot0, iso_slot1)

        bufs["state_pool"].fill_(0x3C)
        _stage_encode(
            slot=0, state_row=1, gen=21, fslot=0, seed=101, with_image=enable_edits,
            width=32, height=32, prompt_toks=toks_0, ref_rgb=ref_0,
        )
        _stage_encode(
            slot=1, state_row=2, gen=22, fslot=1, seed=202, with_image=enable_edits,
            width=32, height=32, prompt_toks=toks_1, ref_rgb=ref_1,
        )
        for step in range(3):
            _stage_denoise_step(slot=0, state_row=1, gen=21, seed=101, width=32, height=32, step=step)
            _stage_denoise_step(slot=1, state_row=2, gen=22, seed=202, width=32, height=32, step=step)
        interleaved_slot0 = _stage_decode(slot=0, state_row=1, gen=21, width=32, height=32)
        interleaved_slot1 = _stage_decode(slot=1, state_row=2, gen=22, width=32, height=32)
        assert torch.equal(interleaved_slot0, iso_slot0)
        assert torch.equal(interleaved_slot1, iso_slot1)

        # Verify CUDA-graph inactive-row (`live_rows=0`) replay performs zero state mutation
        # across all stage graphs (including `encode_b1_t48` and invalid `vision_p16` when edits enabled).
        saved_state_pool = bufs["state_pool"].clone()
        bufs["live_rows"].fill_(0)
        iso_graphs = ("encode_b1_t16", "encode_b1_t48", "denoise_b1_p64", "decode_b1_32x32") if enable_edits else (
            "encode_b1_t16", "denoise_b1_p64", "decode_b1_32x32"
        )
        for graph_name in iso_graphs:
            prepared.graphs[graph_name].replay()
            torch.cuda.synchronize(device)
            assert torch.equal(bufs["state_pool"], saved_state_pool), f"{graph_name} mutated state_pool when live_rows=0"
            assert bool((bufs["completion_records"][0, :, 5] == STATUS_INACTIVE).all())

        if enable_edits:
            vs = exec_buffers.vision_state
            saved_vs = _snapshot_vision_state(vs)
            pix, pos, i_idx, i_w, n_p = _make_qwen_patches_from_rgb(ref_0, patch_capacity=16)
            _load_vision_buffers(bufs, pix, pos, i_idx, i_w, n_p, slot=0, gen=0, fslot=0)
            bufs["frame_index"].fill_(0)
            bufs["submission_sequence"].fill_(99)
            prepared.graphs["vision_p16"].replay()
            torch.cuda.synchronize(device)
            assert int(bufs["completion_records"][0, 0, 5].item()) == STATUS_ERROR
            assert int(bufs["completion_records"][0, 0, 6].item()) == 1
            _assert_vision_state_unchanged(vs, saved_vs, "cuda_vision_invalid_gen")

            # Exercise pure T2I (`with_image=False`) under `enable_edits=True` and larger `vision_p64` bucket.
            bufs["state_pool"].fill_(0x5A)
            t2i_a = _run_once(seed=42, with_image=False)
            bufs["state_pool"].fill_(0xA5)
            t2i_b = _run_once(seed=42, with_image=False)
            assert torch.equal(t2i_a, t2i_b)
            assert not torch.equal(t2i_a, out_a)

            out_v64 = _run_once(seed=42, with_image=True, width=32, height=24, vision_graph="vision_p64")
            assert out_v64.shape == (1, 24, 32, 3)

        # Exercise aspect-swapped canvases (`32x24` and `24x32`) sharing `denoise_b1_p48`.
        out_land = _run_once(seed=42, with_image=False, width=32, height=24)
        out_port = _run_once(seed=42, with_image=False, width=24, height=32)
        assert out_land.shape == (1, 24, 32, 3)
        assert out_port.shape == (1, 32, 24, 3)
        assert not torch.equal(out_land, out_port.transpose(1, 2))
    finally:
        prepared.close()

    if not enable_edits:
        # T2I-only `prepare_from_modules` rejects `text_buckets` entries != `max_text_tokens`.
        qwen3_b, dit_b, vae_b = _build_tiny_flux2_modules(seed=69, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="T2I-only FLUX.2-klein requires text_buckets"):
            prepare_from_modules(
                text_encoder=qwen3_b,
                transformer=dit_b,
                vae=vae_b,
                tokenizer_dir=tok_dir,
                config=config,
                text_buckets=(8, 16),
                vae_spatial_compression=2,
                out_layers=(1, 2, 3),
                pad_token_id=_SYNTH_PAD_ID,
            )


def _build_synthetic_flux2_full_stride_snapshot(root: Path, *, seed: int = 73) -> Path:
    """Write a minimal real-stride (stride=16, 28-layer Qwen3) synthetic FLUX.2-klein snapshot on disk."""
    _build_synthetic_flux2_tokenizer_dir(root / "tokenizer")
    qwen3, transformer, vae = _build_tiny_flux2_modules(
        seed=seed,
        dtype=torch.bfloat16,
        qwen_hidden_size=16,
        qwen_intermediate_size=32,
        qwen_num_layers=28,
        qwen_num_heads=2,
        qwen_num_kv_heads=1,
        qwen_head_dim=8,
        num_single_layers=1,
        vae_num_blocks=4,
        init_bn=False,
    )
    qwen3.save_pretrained(root / "text_encoder", safe_serialization=True)
    transformer.save_pretrained(root / "transformer", safe_serialization=True)
    vae.save_pretrained(root / "vae", safe_serialization=True)
    return root


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
@pytest.mark.parametrize("enable_edits", [True, False])
def test_flux2_klein_prepare_from_synthetic_snapshot_and_recipe_wrappers(
    enable_edits: bool, tmp_path: Path, monkeypatch
):
    """Exercise `bootstrap.prepare()`, `recipe.prepare()`, `recipe.usage()`, and zero weight reallocation."""
    snap_dir = _build_synthetic_flux2_full_stride_snapshot(tmp_path / f"snap_{enable_edits}")
    params = _make_256_flux2_params(enable_edits=enable_edits)
    streamed_ptrs = _install_streamed_ptr_spy(monkeypatch)

    # 1. Direct `bootstrap.prepare()` with explicit `model_id` and `served_model_name`.
    config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
    prepared = flux2_bootstrap.prepare(
        snap_dir, config, model_id="custom/flux2-synth", served_model_name="Custom-FLUX2"
    )
    try:
        assert prepared.server_config["model_id"] == "custom/flux2-synth"
        assert prepared.server_config["served_names"] == ["Custom-FLUX2"]
        _assert_streamed_ptrs_retained(prepared, streamed_ptrs)

        # 2. Verify `recipe.usage(prepared)` returns single-rank `RankUsage`.
        usages = flux2_recipe.usage(prepared)
        assert len(usages) == 1
        assert usages[0].pages == 0
        assert usages[0].free_bytes == prepared.memory_report["free_device_bytes"]
    finally:
        prepared.close()

    # 3. Exercise `recipe.prepare()` forwarding `plan.checkpoint.repository` and `served_model_name`.
    gpu_32gb = Gpu(
        index=0, name="RTX 5090", uuid="GPU-0", total_bytes=32 << 30, free_bytes=31 << 30, capability=(12, 0)
    )
    custom_ckpt = replace(RECIPE.checkpoints[0], repository="org/flux2-custom", served_model_name="FLUX2-Custom-API")
    fitted_plan = plan(RECIPE, custom_ckpt, (gpu_32gb,), selected=(0,), parameters=params)
    prepared_via_recipe = flux2_recipe.prepare(
        snap_dir,
        fitted_plan,
        compile_forwards=False,
        kernel_cache=None,
        progress=None,
        retain_graphs=True,
    )
    try:
        assert prepared_via_recipe.server_config["model_id"] == "org/flux2-custom"
        assert prepared_via_recipe.server_config["served_names"] == ["FLUX2-Custom-API"]
        assert ("vision_p2304" in prepared_via_recipe.graphs) is enable_edits
    finally:
        prepared_via_recipe.close()

    # Reject multi-GPU world_size != 1 cleanly.
    bad_plan = SimpleNamespace(world_size=2)
    with pytest.raises(ValueError, match="one local GPU"):
        flux2_recipe.prepare(snap_dir, bad_plan, compile_forwards=False, kernel_cache=None, progress=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_flux2_klein_cuda_real_core_storage_persistent_materialization(tmp_path: Path, monkeypatch):
    """Verify `move_module_persistent` and `bootstrap.prepare` against a real CUDA `CoreStorage`."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    snap_dir = _build_synthetic_flux2_full_stride_snapshot(tmp_path / "snap_core_storage")

    class _MixedPersistenceModule(nn.Module):
        def __init__(self, persistent_t: torch.Tensor, regular_t: torch.Tensor) -> None:
            super().__init__()
            self.w_persistent = nn.Parameter(persistent_t, requires_grad=False)
            self.w_regular = nn.Parameter(regular_t, requires_grad=False)
            self.register_buffer("b_regular", torch.linspace(-1.0, 1.0, 16, dtype=torch.bfloat16, device=device))

    storage = CoreStorage(world=1)
    with storage:
        # 1. Direct `move_module_persistent` check: preserve persistent tensors, relocate non-persistent CUDA tensors.
        p_tensor = persistent_empty((8, 8), torch.bfloat16, device)
        p_tensor.fill_(3.25)
        r_tensor = torch.arange(64, dtype=torch.bfloat16, device=device).view(8, 8)
        mod = _MixedPersistenceModule(p_tensor, r_tensor)
        orig_p_ptr = mod.w_persistent.data_ptr()
        orig_r_ptr = mod.w_regular.data_ptr()
        orig_b_ptr = mod.b_regular.data_ptr()
        orig_r_val = mod.w_regular.clone()
        orig_b_val = mod.b_regular.clone()

        assert _tensor_in_persistent_storage(mod.w_persistent, storage)
        assert not _tensor_in_persistent_storage(mod.w_regular, storage)
        assert not _tensor_in_persistent_storage(mod.b_regular, storage)

        move_module_persistent(mod, device=device, core_storage=storage)

        assert mod.w_persistent.data_ptr() == orig_p_ptr
        assert _tensor_in_persistent_storage(mod.w_persistent, storage)
        assert mod.w_regular.data_ptr() != orig_r_ptr
        assert _tensor_in_persistent_storage(mod.w_regular, storage)
        assert torch.equal(mod.w_regular, orig_r_val)
        assert mod.b_regular.data_ptr() != orig_b_ptr
        assert _tensor_in_persistent_storage(mod.b_regular, storage)
        assert torch.equal(mod.b_regular, orig_b_val)

        # 2. Full `bootstrap.prepare(..., core_storage=storage)` streams weights into `persistent_regions`
        #    and preserves exact `data_ptr()` through `prepare_from_modules` without reallocation.
        params = _make_256_flux2_params(enable_edits=True)
        streamed_ptrs = _install_streamed_ptr_spy(monkeypatch, core_storage=storage)
        config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
        prepared = flux2_bootstrap.prepare(snap_dir, config, core_storage=storage)
    try:
        _assert_streamed_ptrs_retained(prepared, streamed_ptrs)
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_real_checkpoint_gpu_diffusers_parity():
    """Real-checkpoint BF16 GPU parity vs eager `Flux2KleinPipeline` including `Flux2KleinVisionEncoder.forward()`."""
    snapshot = find_cached_snapshot("black-forest-labs/FLUX.2-klein-4B", RECIPE.checkpoints[0].revision)
    if snapshot is None:
        pytest.skip("cached black-forest-labs/FLUX.2-klein-4B Hugging Face snapshot not present locally")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    def _tensor_stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
        af = a.detach().float().reshape(-1)
        bf = b.detach().float().reshape(-1)
        diff = af - bf
        cos = float(F.cosine_similarity(af, bf, dim=0).item())
        rel_l2 = float(diff.norm().item() / max(bf.norm().item(), 1e-12))
        max_abs = float(diff.abs().max().item())
        return cos, rel_l2, max_abs

    def _rgb_stats(a_u8: torch.Tensor, b_u8: torch.Tensor) -> tuple[float, float, float, float]:
        af = a_u8.detach().cpu().float().reshape(-1)
        bf = b_u8.detach().cpu().float().reshape(-1)
        diff = (af - bf).abs()
        mae = float(diff.mean().item())
        max_abs = float(diff.max().item())
        mse = float(((af - bf) ** 2).mean().item())
        psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
        cos = float(F.cosine_similarity(af, bf, dim=0).item())
        return mae, max_abs, psnr, cos

    t2i_prompt = "A red fox wearing a wool scarf in a snowy pine forest, cinematic natural light"
    edit_prompt = "change the lighting to warm golden hour sunset"
    sample_img = snapshot / "editing.jpg"
    if sample_img.is_file():
        ref_pil = Image.open(sample_img).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
    else:
        rng = np.random.default_rng(42)
        ref_pil = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8), mode="RGB")
    ref_chw = torch.from_numpy(np.asarray(ref_pil, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)

    gen512 = torch.Generator(device="cpu").manual_seed(42)
    init_4d_512 = torch.randn((1, 128, 32, 32), generator=gen512, dtype=torch.bfloat16)
    init_packed_512 = Flux2KleinPipeline._pack_latents(init_4d_512).to(device)

    gen1024 = torch.Generator(device="cpu").manual_seed(42)
    init_4d_1024 = torch.randn((1, 128, 64, 64), generator=gen1024, dtype=torch.bfloat16)
    init_packed_1024 = Flux2KleinPipeline._pack_latents(init_4d_1024).to(device)

    def _run_parity() -> None:
        # 1. Upstream eager `diffusers.Flux2KleinPipeline` reference outputs.
        pipe = Flux2KleinPipeline.from_pretrained(str(snapshot), dtype=torch.bfloat16).to(device)
        ref_pe_t2i, ref_txt_ids = pipe.encode_prompt(
            prompt=t2i_prompt, device=device, num_images_per_prompt=1, max_sequence_length=512
        )
        ref_pe_edit, _ = pipe.encode_prompt(
            prompt=edit_prompt, device=device, num_images_per_prompt=1, max_sequence_length=512
        )
        lat_ids_512 = Flux2KleinPipeline._prepare_latent_ids(init_4d_512).to(device)
        _, ts_512_ref = flux2_klein_sigmas(1024, 4)
        t0_bf16 = (ts_512_ref[0] * 1000.0).to(device=device, dtype=torch.bfloat16).expand(1)
        ref_step0_vel = pipe.transformer(
            hidden_states=init_packed_512,
            timestep=t0_bf16 / 1000.0,
            guidance=None,
            encoder_hidden_states=ref_pe_t2i,
            txt_ids=ref_txt_ids,
            img_ids=lat_ids_512,
            return_dict=False,
        )[0].cpu()

        def _run_pipe(pipeline, *, prompt: str, width: int, height: int, init_4d: torch.Tensor, image=None):
            last_lat: list[torch.Tensor] = []

            def _cb(_p, _i, _t, cb_kwargs):
                last_lat.append(cb_kwargs["latents"].detach().cpu().clone())
                return cb_kwargs

            pil_img = pipeline(
                image=image,
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=4,
                latents=init_4d.clone(),
                output_type="pil",
                callback_on_step_end=_cb,
                return_dict=False,
            )[0][0]
            return last_lat[-1], torch.from_numpy(np.asarray(pil_img, dtype=np.uint8).copy())

        pipe_512_lat, pipe_512_rgb = _run_pipe(pipe, prompt=t2i_prompt, width=512, height=512, init_4d=init_4d_512)
        pipe_1024_lat, pipe_1024_rgb = _run_pipe(pipe, prompt=t2i_prompt, width=1024, height=1024, init_4d=init_4d_1024)
        pipe_edit_lat, pipe_edit_rgb = _run_pipe(
            pipe, prompt=edit_prompt, width=512, height=512, init_4d=init_4d_512, image=ref_pil
        )
        ref_pe_t2i_cpu = ref_pe_t2i.cpu()
        ref_pe_edit_cpu = ref_pe_edit.cpu()
        del pipe, ref_pe_t2i, ref_pe_edit, ref_txt_ids, lat_ids_512
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Streaming recipe modules on GPU.
        te_raw, dit_raw, vae_raw = load_flux2_klein_components(
            snapshot, device=device, dtype=torch.bfloat16, include_vae_encoder=True
        )
        img_tid, _, vs_tid, ve_tid = extract_flux2_vision_token_ids(snapshot / "tokenizer", vocab_size=151936)
        enc = Flux2KleinTextEncoder(
            te_raw,
            pad_token_id=151643,
            image_token_id=img_tid,
            vision_start_token_id=vs_tid,
            vision_end_token_id=ve_tid,
        ).to(device).eval()

        tok = Tokenizer.from_file(str(snapshot / "tokenizer" / "tokenizer.json"))
        tmpl = Template(FLUX2_KLEIN_CHAT_TEMPLATE)

        rendered_t2i = tmpl.render(messages=[{"role": "user", "content": t2i_prompt}], add_generation_prompt=True)
        t2i_ids = tok.encode(rendered_t2i, add_special_tokens=False).ids[:512]
        ours_pe_t2i = enc(
            torch.tensor([t2i_ids + [151643] * (512 - len(t2i_ids))], dtype=torch.long, device=device),
            text_length=torch.tensor([len(t2i_ids)], dtype=torch.int32, device=device),
        )

        clean_ids, clean_len = _compact_edit_prompt(
            enc, tok, tmpl, edit_prompt, img_tid, n_img_tokens=256, device=device
        )
        ours_pe_edit = enc(clean_ids, text_length=clean_len)

        assert _tensor_stats(ours_pe_t2i, ref_pe_t2i_cpu.to(device))[2] == 0.0
        assert _tensor_stats(ours_pe_edit, ref_pe_edit_cpu.to(device))[2] == 0.0

        den_512_t2i = Flux2KleinDenoiser(
            dit_raw, width=512, height=512, text_seq_len=512, num_steps=4, max_ref_tokens=0
        ).to(device).eval()
        den_512_uni = Flux2KleinDenoiser(
            dit_raw, width=512, height=512, text_seq_len=512, num_steps=4, max_ref_tokens=MAX_REF_LATENT_TOKENS
        ).to(device).eval()
        dec_512 = Flux2KleinDecoder(vae_raw, width=512, height=512, squeeze_batch=True).to(device).eval()

        garbage_ref = torch.randn((1, MAX_REF_LATENT_TOKENS, 128), dtype=torch.bfloat16, device=device) * 20.0
        v0_t2i = den_512_t2i.predict_velocity(init_packed_512.float(), ours_pe_t2i, 0)
        v0_uni = den_512_uni.predict_velocity(
            init_packed_512.float(),
            ours_pe_t2i,
            0,
            ref_latents=garbage_ref,
            ref_grid=torch.tensor([32, 32], dtype=torch.int32, device=device),
            has_ref=torch.tensor([0], dtype=torch.int32, device=device),
        )
        assert _tensor_stats(v0_t2i, ref_step0_vel.to(device))[2] == 0.0
        assert _tensor_stats(v0_uni, ref_step0_vel.to(device))[2] == 0.0
        assert _tensor_stats(v0_uni, v0_t2i)[2] == 0.0

        # 3. 4-step 512x512 T2I (exact BF16 timesteps + unified invariance + Diffusers parity).
        observed_ts: list[float] = []
        h_ts = dit_raw.time_guidance_embed.register_forward_pre_hook(
            lambda _m, a: observed_ts.append(float(a[0].item())) and None
        )
        lat_512_t2i = init_packed_512.float().clone()
        lat_512_uni = init_packed_512.float().clone()
        try:
            for step in range(4):
                st = torch.tensor([step], dtype=torch.int32, device=device)
                lat_512_t2i = den_512_t2i(lat_512_t2i, ours_pe_t2i, st)
        finally:
            h_ts.remove()
        assert observed_ts == [1000.0, 960.0, 884.0, 716.0]
        for step in range(4):
            st = torch.tensor([step], dtype=torch.int32, device=device)
            lat_512_uni = den_512_uni(
                lat_512_uni,
                ours_pe_t2i,
                st,
                ref_latents=garbage_ref,
                ref_grid=torch.tensor([32, 32], dtype=torch.int32, device=device),
                has_ref=torch.tensor([0], dtype=torch.int32, device=device),
            )
        rgb_512_t2i = dec_512(lat_512_t2i)
        rgb_512_uni = dec_512(lat_512_uni)
        assert torch.equal(rgb_512_uni.cpu(), rgb_512_t2i.cpu())
        cos_512, rl2_512, max_512 = _tensor_stats(lat_512_t2i, pipe_512_lat.to(device))
        mae_512, maxu_512, psnr_512, rcos_512 = _rgb_stats(rgb_512_t2i, pipe_512_rgb)
        print(
            f"REAL_PARITY_T2I_512: lat_cos={cos_512:.6f} rel_l2={rl2_512:.4f} max_abs={max_512:.4f} "
            f"mae_u8={mae_512:.2f} max_abs_u8={maxu_512:.1f} psnr_db={psnr_512:.2f} rgb_cos={rcos_512:.6f}"
        )
        assert cos_512 > 0.999 and psnr_512 > 40.0

        # 4. 4-step 1024x1024 T2I (unified invariance + Diffusers parity).
        den_1024_t2i = Flux2KleinDenoiser(
            dit_raw, width=1024, height=1024, text_seq_len=512, num_steps=4, max_ref_tokens=0
        ).to(device).eval()
        den_1024_uni = Flux2KleinDenoiser(
            dit_raw, width=1024, height=1024, text_seq_len=512, num_steps=4, max_ref_tokens=MAX_REF_LATENT_TOKENS
        ).to(device).eval()
        dec_1024 = Flux2KleinDecoder(vae_raw, width=1024, height=1024, squeeze_batch=True).to(device).eval()
        lat_1024_t2i = init_packed_1024.float().clone()
        lat_1024_uni = init_packed_1024.float().clone()
        for step in range(4):
            st = torch.tensor([step], dtype=torch.int32, device=device)
            lat_1024_t2i = den_1024_t2i(lat_1024_t2i, ours_pe_t2i, st)
            lat_1024_uni = den_1024_uni(
                lat_1024_uni,
                ours_pe_t2i,
                st,
                ref_latents=garbage_ref,
                ref_grid=torch.tensor([32, 32], dtype=torch.int32, device=device),
                has_ref=torch.tensor([0], dtype=torch.int32, device=device),
            )
        rgb_1024_t2i = dec_1024(lat_1024_t2i)
        rgb_1024_uni = dec_1024(lat_1024_uni)
        assert torch.equal(rgb_1024_uni.cpu(), rgb_1024_t2i.cpu())
        cos_1024, rl2_1024, max_1024 = _tensor_stats(lat_1024_t2i, pipe_1024_lat.to(device))
        mae_1024, maxu_1024, psnr_1024, rcos_1024 = _rgb_stats(rgb_1024_t2i, pipe_1024_rgb)
        print(
            f"REAL_PARITY_T2I_1024: lat_cos={cos_1024:.6f} rel_l2={rl2_1024:.4f} max_abs={max_1024:.4f} "
            f"mae_u8={mae_1024:.2f} max_abs_u8={maxu_1024:.1f} psnr_db={psnr_1024:.2f} rgb_cos={rcos_1024:.6f}"
        )
        assert cos_1024 > 0.999 and psnr_1024 > 40.0

        # 5. 4-step 512x512 Edit explicitly routed through `Flux2KleinVisionEncoder.forward()`
        #    (Qwen-patch unpatching + active-region resampling + 3-canvas aspect selection).
        vis_enc = Flux2KleinVisionEncoder(
            vae_raw,
            patch_capacity=1024,
            vae_canvases=VAE_REFERENCE_CANVASES_SMALL,
            max_ref_tokens=MAX_REF_LATENT_TOKENS,
        ).to(device).eval()
        qwen_pix, qwen_pos, _, _, qwen_n = _make_qwen_patches_from_rgb(ref_chw, patch_capacity=1024)
        ref_latents_2d, ref_grid = vis_enc(qwen_pix.to(device), qwen_pos.to(device), qwen_n.to(device))
        assert ref_grid.cpu().tolist() == [32, 32]
        ref_padded = ref_latents_2d.unsqueeze(0).to(torch.bfloat16)
        has_ref = torch.tensor([1], dtype=torch.int32, device=device)

        lat_edit = init_packed_512.float().clone()
        for step in range(4):
            st = torch.tensor([step], dtype=torch.int32, device=device)
            lat_edit = den_512_uni(
                lat_edit, ours_pe_edit, st, ref_latents=ref_padded, ref_grid=ref_grid, has_ref=has_ref
            )
        rgb_edit = dec_512(lat_edit)
        cos_ed, rl2_ed, max_ed = _tensor_stats(lat_edit, pipe_edit_lat.to(device))
        mae_ed, maxu_ed, psnr_ed, rcos_ed = _rgb_stats(rgb_edit, pipe_edit_rgb)
        print(
            f"REAL_PARITY_EDIT_512_VISION_FWD: lat_cos={cos_ed:.6f} rel_l2={rl2_ed:.4f} max_abs={max_ed:.4f} "
            f"mae_u8={mae_ed:.2f} max_abs_u8={maxu_ed:.1f} psnr_db={psnr_ed:.2f} rgb_cos={rcos_ed:.6f}"
        )
        assert cos_ed > 0.999 and psnr_ed > 40.0

    try:
        _run_parity()
    finally:
        gc.collect()
        torch.cuda.empty_cache()


_SYNTH_SERVE_EXPORT_HELPER = '''
from __future__ import annotations

import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ignition.parameters import VisionParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import torch

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.flux2_klein import bootstrap as flux2_bootstrap
from hyperflare_diffusion_recipes.recipes.flux2_klein.bootstrap import PreparationConfig
from hyperflare_diffusion_recipes.recipes.flux2_klein.recipe import CANVAS_MULTIPLE, Flux2KleinParameters


def main() -> None:
    snap_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    mode = sys.argv[3]
    key_hex = sys.argv[4]
    enable_edits = mode == "unified"

    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(key_hex))
    pub = Publisher(key, "local-development", "local-development", development=True)

    core_dir = out_dir / f"core_{mode}"
    cache_dir = out_dir / f"cache_{mode}"
    staging_dir = out_dir / f"staging_{mode}"
    params = Flux2KleinParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="256x256,256x192", spatial_multiple=CANVAS_MULTIPLE, min_side=128, max_side=2048
        ),
        steps=2,
        max_text_tokens=64,
        max_concurrency=2,
        prefill_chunk=64 + 576 + 64 if enable_edits else 64,
        vision=VisionParameters(
            separable_encoder=True,
            image_concurrency=1 if enable_edits else None,
            language_model_only=not enable_edits,
        ),
    )
    config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
    with ModuleImages() as images, export_options(cache_dir):
        torch.cuda.set_device(0)
        storage = CoreStorage(world=1)
        with storage:
            prepared = flux2_bootstrap.prepare(
                snap_dir,
                config,
                core_storage=storage,
                model_id=f"test/flux2-klein-synth-{mode}",
                served_model_name="FLUX.2-klein-4B-Synth",
            )
        with prepared:
            export_core(
                prepared,
                images,
                storage,
                core_dir,
                options={},
                publisher=pub,
                staging=staging_dir,
            )
    (out_dir / f"meta_{mode}.json").write_text(json.dumps({"core_dir": str(core_dir)}), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
def test_flux2_klein_synthetic_export_and_native_flare_serve(tmp_path: Path):
    """Export unified and T2I-only synthetic FLUX.2-klein cores, inspect, and serve via native `flare run`."""
    import hashlib

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = _build_synthetic_flux2_full_stride_snapshot(work_dir / "snapshot", seed=73)

    key = Ed25519PrivateKey.generate()
    key_hex = key.private_bytes_raw().hex()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub_file = work_dir / "publisher.json"
    pub_file.write_text(
        json.dumps(
            [
                {
                    "name": "Local Development",
                    "namespace": "local-development",
                    "public_key": list(pub_bytes),
                    "development": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    trust_file = work_dir / "trust.toml"

    helper = tmp_path / "export_flux2_klein.py"
    helper.write_text(_SYNTH_SERVE_EXPORT_HELPER, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])

    exported_cores: dict[str, Path] = {}
    for mode in ("unified", "t2i_only"):
        export_proc = subprocess.run(
            [sys.executable, str(helper), str(snap_dir), str(work_dir), mode, key_hex],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
        assert export_proc.returncode == 0, (
            f"synthetic FLUX.2-klein {mode} export failed (exit {export_proc.returncode})\n"
            f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
        )
        exported_cores[mode] = Path(json.loads((work_dir / f"meta_{mode}.json").read_text(encoding="utf-8"))["core_dir"])

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(64, 160, 220)).save(buf, format="PNG")
    ref_png_bytes = buf.getvalue()

    def _inspect_core(core_dir: Path) -> dict:
        weight_files = sorted((core_dir / "weights").rglob("*.safetensors"))
        assert weight_files, f"missing prepared weights under {core_dir / 'weights'}"
        assert sum(p.stat().st_size for p in weight_files) > 0
        init_state = list(core_dir.glob("deployments/*/rank-0/initial-state.safetensors"))
        assert len(init_state) == 1
        inspect_proc = subprocess.run(
            [
                str(FLARE_BIN),
                "inspect",
                "--json",
                "--all",
                "--publisher-keys",
                str(pub_file),
                "--trust-store",
                str(trust_file),
                str(core_dir),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert inspect_proc.returncode == 0, f"flare inspect failed:\n{inspect_proc.stdout}\n{inspect_proc.stderr}"
        payload = json.loads(inspect_proc.stdout)
        assert isinstance(payload, dict) and payload
        return payload

    def _start_server(core_dir: Path) -> tuple[str, subprocess.Popen]:
        port = _free_port()
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                str(FLARE_BIN),
                "run",
                str(core_dir),
                "--gpus",
                "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-advertise",
                "--publisher-keys",
                str(pub_file),
                "--trust-store",
                str(trust_file),
                "--dangerously-accept-publisher",
                "local-development",
                "--dangerously-approve-key",
                fingerprint,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=dict(os.environ),
        )
        return base, proc

    def _stop_server(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    unified_core = exported_cores["unified"]
    t2i_core = exported_cores["t2i_only"]
    _inspect_core(unified_core)
    _inspect_core(t2i_core)

    # 1. Unified core: `/v1/images/generations` and `/v1/images/edits` both succeed.
    base, proc = _start_server(unified_core)
    try:
        models_payload = _wait_for_server(base, proc)
        card = models_payload["data"][0]
        assert card["architecture"]["modality"] == "text+image->image"
        assert card["flare"]["image_editing"] is True
        assert card["flare"]["resolutions"] == ["256x256", "256x192"]
        assert card["flare"]["steps"] == {"default": 2, "min": 2, "max": 2}

        status, _, info_raw = _http_request(f"{base}/v1/model/info")
        assert status == 200
        info0 = json.loads(info_raw.decode("utf-8"))["data"][0]["model_info"]
        assert "/v1/images/generations" in info0["supported_endpoints"]
        assert "/v1/images/edits" in info0["supported_endpoints"]
        assert info0["supports_vision"] is True

        status, _, gen_raw = _http_request(
            f"{base}/v1/images/generations",
            {"prompt": "red fox", "size": "256x256", "output_format": "png", "seed": 77},
        )
        assert status == 200, gen_raw.decode("utf-8", errors="replace")
        unified_t2i_png = _decode_b64_image(json.loads(gen_raw.decode("utf-8"))["data"][0]["b64_json"])
        assert unified_t2i_png.shape == (256, 256, 3)

        edit_req = _multipart_edit_request(
            f"{base}/v1/images/edits",
            prompt="make the sky sunset",
            png_bytes=ref_png_bytes,
            extra_fields={"size": "256x192", "output_format": "png", "seed": "77"},
        )
        with urllib.request.urlopen(edit_req, timeout=30.0) as resp:
            assert resp.status == 200
            edit_body = json.loads(resp.read().decode("utf-8"))
        edit_png = _decode_b64_image(edit_body["data"][0]["b64_json"])
        assert edit_png.shape == (192, 256, 3)

        bad_status, _, _ = _http_request(
            f"{base}/v1/images/generations",
            {"prompt": "red fox", "negative_prompt": "blurry"},
        )
        assert bad_status == 400
    finally:
        _stop_server(proc)

    # 2. T2I-only (`--language-model-only`) core: `/v1/images/generations` succeeds, `/v1/images/edits` returns HTTP 400.
    base, proc = _start_server(t2i_core)
    try:
        models_payload = _wait_for_server(base, proc)
        card = models_payload["data"][0]
        assert card["flare"]["input_modalities"] == ["text"]
        assert card["flare"]["output_modalities"] == ["image"]
        assert card["flare"]["resolutions"] == ["256x256", "256x192"]

        status, _, gen_raw = _http_request(
            f"{base}/v1/images/generations",
            {"prompt": "red fox", "size": "256x256", "output_format": "png", "seed": 77},
        )
        assert status == 200, gen_raw.decode("utf-8", errors="replace")
        t2i_only_png = _decode_b64_image(json.loads(gen_raw.decode("utf-8"))["data"][0]["b64_json"])
        assert t2i_only_png.shape == (256, 256, 3)
        mae_u8 = float(np.abs(t2i_only_png.astype(np.float32) - unified_t2i_png.astype(np.float32)).mean())
        assert mae_u8 < 2.0, f"unified vs T2I-only synthetic PNG MAE too high: {mae_u8:.3f}"

        edit_req = _multipart_edit_request(
            f"{base}/v1/images/edits",
            prompt="make the sky sunset",
            png_bytes=ref_png_bytes,
            extra_fields={"size": "256x192", "output_format": "png"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(edit_req, timeout=15.0)
        assert exc_info.value.code == 400
    finally:
        _stop_server(proc)
