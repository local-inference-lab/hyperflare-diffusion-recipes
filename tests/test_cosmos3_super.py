# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Cosmos3-Super (`text+image -> text+image`): vision encoder, 3D mRoPE + deepstack, CFG UniPC-BH2, export, and native serve."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from diffusers import UniPCMultistepScheduler
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import (
    Cosmos3OmniPipeline,
    get_3d_mrope_ids_text_tokens,
    get_3d_mrope_ids_vae_tokens,
)
from google.protobuf import json_format
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import DeviceRequestState
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from hyperflare_diffusion_recipes.components.cosmos3_vision import (
    COSMOS3_SUPER_IMAGE_SPEC,
    Cosmos3VisionEncoder,
    Cosmos3VisionInputs,
    Cosmos3VisionMetadata,
    PreparedCosmos3VisionGeneration,
    load_cosmos3_vision_encoder,
)
from hyperflare_diffusion_recipes.components.omni_text import (
    OmniTextPool,
    PreparedTextBatch,
    TextBatchInputs,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters, PROMPT_ENCODER_JINJA
from hyperflare_diffusion_recipes.recipes.cosmos3_super.bootstrap import (
    PreparationConfig,
    _SuperDiffusionEncodeForward,
    extract_cosmos3_empty_prompt_body_ids,
    extract_cosmos3_empty_turn_tail_ids,
    extract_cosmos3_vision_end_id,
    prepare as prepare_from_snapshot,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.model import (
    Cosmos3SuperDenoiser,
    Cosmos3TextDecoder,
    Cosmos3TextPrefixEncoder,
    build_unipc_bh2_tables,
    patchify_cosmos3_latents,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_CONTEXT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MAX_TEXT_TOKENS,
    DEFAULT_STEPS,
    MAX_GUIDANCE_SCALE,
    MAX_STEPS,
    MAX_TEXT_TOKENS,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    PAGE_TOKENS,
    RECIPE,
    SYSTEM_PROMPT_IMAGE,
    Cosmos3SuperParameters,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
    annotate_qwen3_chat_template,
    extract_cosmos3_diffusion_splice_ids,
    load_cosmos3_chat_template,
)

from tests._paths import find_cached_snapshot, find_flare_bin

FLARE_BIN = find_flare_bin()
REAL_COSMOS3_SUPER_SNAPSHOT = find_cached_snapshot(
    "nvidia/Cosmos3-Super",
    "73d5746645961a0ec9607123a003bd9c1f8a0282",
)

_COSMOS3_SUPER_SCHEDULER_CONFIG = {
    "_class_name": "UniPCMultistepScheduler",
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "beta_start": 0.0001,
    "disable_corrector": [],
    "dynamic_thresholding_ratio": 0.995,
    "final_sigmas_type": "zero",
    "flow_shift": 1.0,
    "lower_order_final": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "rescale_betas_zero_snr": False,
    "sample_max_value": 1.0,
    "shift_terminal": None,
    "sigma_max": 200.0,
    "sigma_min": 0.147,
    "solver_order": 2,
    "solver_p": None,
    "solver_type": "bh2",
    "steps_offset": 0,
    "thresholding": False,
    "time_shift_type": "exponential",
    "timestep_spacing": "linspace",
    "trained_betas": None,
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_flow_sigmas": True,
    "use_karras_sigmas": True,
}

_SYNTHETIC_QWEN3_VL_CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role != 'system' -%}"
    "{{- '<|im_start|>' + message.role + '\\n' }}"
    "{%- if message.content is string -%}"
    "{{- message.content }}"
    "{%- else -%}"
    "{%- for content in message.content -%}"
    "{%- if content.type == 'image' or 'image' in content or 'image_url' in content -%}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{%- elif 'text' in content -%}"
    "{{- content.text }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)


def _tiny_cosmos3_config(
    *,
    vocab_size: int = 512,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    latent_channel: int = 4,
    latent_patch_size: int = 2,
    sound_gen: bool = False,
    action_gen: bool = False,
    omit_rope_axes_dim: bool = False,
) -> dict:
    rope_axes = [12, 10, 10] if head_dim == 64 else [24, 20, 20]
    cfg = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "base_fps": 24,
        "enable_fps_modulation": True,
        "head_dim": head_dim,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "latent_channel": latent_channel,
        "latent_patch_size": latent_patch_size,
        "num_attention_heads": num_attention_heads,
        "num_embodiment_domains": 4,
        "num_hidden_layers": num_hidden_layers,
        "num_key_value_heads": num_key_value_heads,
        "patch_latent_dim": latent_channel * latent_patch_size * latent_patch_size,
        "rms_norm_eps": 1e-6,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": rope_axes, "rope_type": "default"},
        "rope_theta": 5000000.0,
        "sound_dim": 16 if sound_gen else None,
        "sound_gen": sound_gen,
        "sound_latent_fps": 25.0,
        "action_dim": 8 if action_gen else None,
        "action_gen": action_gen,
        "timestep_scale": 0.001,
        "unified_3d_mrope_reset_spatial_ids": True,
        "unified_3d_mrope_temporal_modality_margin": 15000,
        "vocab_size": vocab_size,
    }
    if not omit_rope_axes_dim:
        cfg["rope_axes_dim"] = rope_axes
    return cfg


def _tiny_cosmos3_transformer(
    *,
    dtype: torch.dtype = torch.bfloat16,
    vocab_size: int = 512,
    num_hidden_layers: int = 4,
    head_dim: int = 64,
    sound_gen: bool = False,
    action_gen: bool = False,
) -> Cosmos3OmniTransformer:
    cfg = _tiny_cosmos3_config(
        vocab_size=vocab_size,
        num_hidden_layers=num_hidden_layers,
        head_dim=head_dim,
        sound_gen=sound_gen,
        action_gen=action_gen,
    )
    model = Cosmos3OmniTransformer(**cfg).eval()
    if dtype != torch.float32:
        orig_inv_freq = model.rotary_emb.inv_freq.clone()
        model.to(dtype=dtype)
        model.time_embedder.to(dtype=torch.float32)
        model.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)
    return model


def _tiny_wan_vae(*, z_dim: int = 4, dtype: torch.dtype = torch.bfloat16) -> AutoencoderKLWan:
    vae = AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=z_dim,
        dim_mult=[1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[True],
        dropout=0.0,
        latents_mean=[-0.2, 0.1, -0.15, 0.25][:z_dim],
        latents_std=[0.8, 1.1, 0.9, 1.2][:z_dim],
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_temporal=2,
        scale_factor_spatial=4,
    ).eval()
    if dtype != torch.float32:
        vae.to(dtype=dtype)
    return vae


def _tiny_vision_config(
    *,
    depth: int = 4,
    hidden_size: int = 64,
    num_heads: int = 4,
    intermediate_size: int = 128,
    out_hidden_size: int = 128,
    deepstack_visual_indexes: tuple[int, ...] = (0, 1, 2),
) -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(
        deepstack_visual_indexes=list(deepstack_visual_indexes),
        depth=depth,
        hidden_act="gelu_pytorch_tanh",
        hidden_size=hidden_size,
        in_channels=3,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
        num_position_embeddings=2304,
        out_hidden_size=out_hidden_size,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )


def _tiny_vision_encoder(
    *,
    dtype: torch.dtype = torch.bfloat16,
    out_hidden_size: int = 128,
    depth: int = 4,
    deepstack_visual_indexes: tuple[int, ...] = (0, 1, 2),
) -> Qwen3VLVisionModel:
    cfg = _tiny_vision_config(
        depth=depth,
        out_hidden_size=out_hidden_size,
        deepstack_visual_indexes=deepstack_visual_indexes,
    )
    model = Qwen3VLVisionModel(cfg).eval()
    if dtype != torch.float32:
        orig_inv = model.rotary_pos_emb.inv_freq.clone()
        model.to(dtype=dtype)
        model.rotary_pos_emb.register_buffer("inv_freq", orig_inv, persistent=False)
        model.rotary_pos_emb.register_buffer("original_inv_freq", orig_inv.clone(), persistent=False)
    return model


def _build_synthetic_cosmos3_super_frontend(root: Path, *, vocab_size: int = 512) -> tuple[Tokenizer, int, int]:
    """Create a complete Helios-compatible Cosmos3-Super frontend directory with Qwen image config."""
    root.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        SYSTEM_PROMPT_IMAGE,
        "system\nuser\nassistant\n",
        "a red fox jumps over alpine snow blurry low quality describe this image",
    ]
    special_tokens = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size - 2,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=special_tokens,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.add_tokens(["<tool_call>", "</tool_call>"])
    tok.save(str(root / "tokenizer.json"))

    image_token_id = tok.token_to_id("<|image_pad|>")
    video_token_id = tok.token_to_id("<|video_pad|>")
    im_end_id = tok.token_to_id("<|im_end|>")
    eos_text_id = tok.token_to_id("<|endoftext|>")
    assert image_token_id is not None and video_token_id is not None
    assert im_end_id is not None and eos_text_id is not None

    tok_cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": special_tokens[1:],
        "clean_up_tokenization_spaces": False,
    }
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    (root / "chat_template.json").write_text(
        json.dumps({"chat_template": _SYNTHETIC_QWEN3_VL_CHAT_TEMPLATE}),
        encoding="utf-8",
    )
    (root / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [im_end_id, eos_text_id]}),
        encoding="utf-8",
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cosmos3_omni",
                "image_token_id": image_token_id,
                "video_token_id": video_token_id,
                "vision_config": {
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "in_channels": 3,
                    "num_position_embeddings": 2304,
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
            }
        ),
        encoding="utf-8",
    )
    return tok, int(image_token_id), int(video_token_id)


def _run_upstream_cosmos3_step(
    transformer: Cosmos3OmniTransformer,
    *,
    input_ids_1d: torch.Tensor,
    latents_5d: torch.Tensor,
    timestep: float,
) -> torch.Tensor:
    cfg = transformer.config
    device = latents_5d.device
    und_len = int(input_ids_1d.numel())
    text_mrope_ids, next_offset = get_3d_mrope_ids_text_tokens(
        num_tokens=und_len,
        temporal_offset=0,
        use_float_positions=cfg.enable_fps_modulation,
    )
    vision_start_offset = next_offset + cfg.unified_3d_mrope_temporal_modality_margin
    _, _, latent_t, latent_h, latent_w = latents_5d.shape
    patch_h = latent_h // cfg.latent_patch_size
    patch_w = latent_w // cfg.latent_patch_size
    num_vision = latent_t * patch_h * patch_w
    vision_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
        grid_t=latent_t,
        grid_h=patch_h,
        grid_w=patch_w,
        temporal_offset=vision_start_offset,
        reset_spatial_indices=cfg.unified_3d_mrope_reset_spatial_ids,
        fps=24.0 if cfg.enable_fps_modulation else None,
        base_fps=float(cfg.base_fps),
        temporal_compression_factor=4,
    )
    position_ids = torch.cat((text_mrope_ids, vision_mrope_ids), dim=1).to(device)
    vision_timesteps = torch.full((num_vision,), float(timestep), dtype=torch.float32, device=device)
    vision_seq_idx = torch.arange(und_len, und_len + num_vision, dtype=torch.long, device=device)
    preds_vision, _, _ = transformer(
        input_ids=input_ids_1d.to(device=device, dtype=torch.long),
        text_indexes=torch.arange(und_len, dtype=torch.long, device=device),
        position_ids=position_ids,
        und_len=und_len,
        sequence_length=und_len + num_vision,
        vision_tokens=[latents_5d.to(dtype=transformer.proj_in.weight.dtype)],
        vision_token_shapes=[(latent_t, patch_h, patch_w)],
        vision_sequence_indexes=vision_seq_idx,
        vision_mse_loss_indexes=vision_seq_idx,
        vision_timesteps=vision_timesteps,
        vision_noisy_frame_indexes=[torch.tensor([0], dtype=torch.long, device=device)],
        return_dict=False,
    )
    return preds_vision[0]


def test_cosmos3_super_recipe_imports_without_gpu_or_diffusers():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes import recipes\n"
        "from hyperflare_diffusion_recipes.recipes.cosmos3_super import RECIPE, Cosmos3SuperParameters\n"
        "assert RECIPE.name == 'cosmos3_super'\n"
        "assert RECIPE.served_model_name == 'Cosmos3-Super'\n"
        "assert RECIPE.page_tokens == 64\n"
        "assert RECIPE.checkpoints[0].alias == 'cosmos3-super'\n"
        "assert RECIPE.checkpoints[0].repository == 'nvidia/Cosmos3-Super'\n"
        "assert isinstance(RECIPE.parameters, Cosmos3SuperParameters)\n"
        "assert any(r.name == 'cosmos3_super' for r in recipes())\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in cosmos3_super/recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cosmos3_super_parameters_planning_and_validation():
    ckpt = RECIPE.checkpoints[0]
    assert RECIPE.name == "cosmos3_super"
    assert RECIPE.served_model_name == "Cosmos3-Super"
    assert RECIPE.page_tokens == PAGE_TOKENS == 64
    assert RECIPE.context == DEFAULT_CONTEXT == 32768
    assert RECIPE.tensor_parallel == (1,)
    assert ckpt.alias == "cosmos3-super"
    assert ckpt.repository == "nvidia/Cosmos3-Super"
    assert ckpt.revision == "73d5746645961a0ec9607123a003bd9c1f8a0282"

    params = RECIPE.parameters
    assert isinstance(params, Cosmos3SuperParameters)
    assert params.steps == DEFAULT_STEPS == 35
    assert params.max_text_tokens == DEFAULT_MAX_TEXT_TOKENS == 1280
    assert MAX_TEXT_TOKENS == 2048
    assert params.max_concurrency == 2
    assert params.max_concurrency_limit == 4
    assert params.vision.effective_image_concurrency(params.max_concurrency) == 2
    assert params.quantization == "mxfp8"
    assert params.prompt_encoder == PROMPT_ENCODER_JINJA
    assert [r.label for r in params.resolutions.parsed()] == [
        "1024x1024",
        "1280x768",
        "768x1280",
        "768x768",
    ]

    # Single-GPU SM120 95.59 GiB planning fits shared MXFP8 transformer + vision + VAE + CFG state + KV pages.
    gpu = Gpu(
        index=0,
        name="RTX PRO 6000",
        uuid="GPU-0",
        total_bytes=int(95.59 * (1024**3)),
        free_bytes=int(94.0 * (1024**3)),
        capability=(12, 0),
    )
    fitted = fit(RECIPE, ckpt, (gpu,))
    assert fitted.fits
    assert RECIPE.max_images == 4
    assert fitted.max_images == 4
    assert fitted.minimum_pages == 256
    assert fitted.pages >= 512
    assert fitted.snapshots > 0
    planned = plan(RECIPE, ckpt, (gpu,), selected=(0,))
    assert planned.pages >= 512
    assert planned.snapshots > 0

    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)
    Cosmos3SuperParameters(steps=MIN_STEPS).validate(ctx)
    Cosmos3SuperParameters(steps=MAX_STEPS).validate(ctx)
    Cosmos3SuperParameters(max_text_tokens=MAX_TEXT_TOKENS).validate(ctx)
    Cosmos3SuperParameters(quantization="bf16").validate(ctx)

    with pytest.raises(UsageError, match="steps"):
        Cosmos3SuperParameters(steps=0).validate(ctx)
    with pytest.raises(UsageError, match="steps"):
        Cosmos3SuperParameters(steps=51).validate(ctx)
    with pytest.raises(UsageError, match="quantization"):
        Cosmos3SuperParameters(quantization="int4").validate(ctx)
    with pytest.raises(UsageError, match=f"multiple of {PAGE_TOKENS}"):
        Cosmos3SuperParameters(prefill_chunk=96).validate(ctx)
    with pytest.raises(UsageError, match="image-concurrency"):
        bad_params = Cosmos3SuperParameters(
            max_concurrency=2,
            max_concurrency_limit=4,
            vision=VisionParameters(image_concurrency=3),
        )
        bad_params.validate(ParameterContext(recipe=RECIPE, checkpoint=ckpt, root=bad_params))
    with pytest.raises(UsageError, match=f"divisible by {CANVAS_MULTIPLE}"):
        Cosmos3SuperParameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="1000x1000", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=1536
            )
        ).validate(ctx)


@pytest.mark.skipif(
    REAL_COSMOS3_SUPER_SNAPSHOT is None,
    reason="cached nvidia/Cosmos3-Super snapshot required",
)
def test_cosmos3_super_genuine_snapshot_frontend_image_spec_and_vision_loader():
    from transformers import AutoTokenizer

    # 1. COSMOS3_SUPER_IMAGE_SPEC validates genuine Cosmos3-Super config.json + preprocessor_config.json.
    frontend = prepare_frontend(
        REAL_COSMOS3_SUPER_SNAPSHOT,
        eos_token_ids=[151645, 151643],
        image_spec=COSMOS3_SUPER_IMAGE_SPEC,
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    assert frontend["image"] == {
        "qwen": {
            "min_pixels": 65536,
            "max_pixels": 16777216,
            "position_side": 48,
            "image_token_id": 151655,
            "video_token_id": 151656,
        }
    }

    # 2. Genuine chat_template.json annotates cleanly and matches Cosmos3OmniPipeline prompt & empty-negative splicing.
    raw_template = load_cosmos3_chat_template(REAL_COSMOS3_SUPER_SNAPSHOT)
    assert "<|image_pad|>" in raw_template
    assert "<tool_call>" in raw_template
    annotated = annotate_qwen3_chat_template(raw_template)
    assert annotated.count("{%- mark -%}") == 5
    assert annotated.replace("{%- mark -%}", "") == raw_template

    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(REAL_COSMOS3_SUPER_SNAPSHOT)
    empty_body_ids = extract_cosmos3_empty_prompt_body_ids(REAL_COSMOS3_SUPER_SNAPSHOT)
    tokenizer = AutoTokenizer.from_pretrained(REAL_COSMOS3_SUPER_SNAPSHOT / "text_tokenizer")

    class _StubPipe:
        config = type("_Cfg", (), {"default_use_system_prompt": True})()
        text_tokenizer = tokenizer
        llm_special_tokens = {
            "start_of_generation": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
            "eos_token_id": tokenizer.eos_token_id,
        }
        duration_template = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
        image_resolution_template = "This image is of {height}x{width} resolution."
        video_resolution_template = "This video is of {height}x{width} resolution."
        inverse_duration_template = "The video is not {duration:.1f} seconds long and is not of {fps:.0f} FPS."
        inverse_image_resolution_template = "This image is not of {height}x{width} resolution."
        inverse_video_resolution_template = "This video is not of {height}x{width} resolution."

    expected_cond, expected_uncond = Cosmos3OmniPipeline.tokenize_prompt(
        _StubPipe(),
        "A red fox sitting in fresh alpine snow.",
        negative_prompt=None,
        num_frames=1,
        use_system_prompt=True,
        add_resolution_template=False,
    )
    rendered_cond = tokenizer.apply_chat_template(
        [{"role": "user", "content": "A red fox sitting in fresh alpine snow."}],
        chat_template=raw_template,
        tokenize=False,
        add_generation_prompt=True,
    )
    assert [*prefix_ids, *tokenizer.encode(rendered_cond, add_special_tokens=False), *suffix_ids] == expected_cond
    assert [*prefix_ids, *empty_body_ids, *suffix_ids] == expected_uncond

    # 3. Genuine vision_encoder/model.safetensors (351 BF16 tensors) loads and matches Qwen3VLVisionModel.
    if torch.cuda.is_available() and (REAL_COSMOS3_SUPER_SNAPSHOT / "vision_encoder" / "model.safetensors").is_file():
        device = torch.device("cuda:0")
        vision_model = load_cosmos3_vision_encoder(
            REAL_COSMOS3_SUPER_SNAPSHOT / "vision_encoder", device=device, dtype=torch.bfloat16
        )
        assert sum(1 for _ in vision_model.parameters()) == 351
        torch.manual_seed(7)
        grid_thw = torch.tensor([[1, 16, 16]], dtype=torch.int64, device=device)
        pixels_live = torch.randn((256, 1536), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            ref = vision_model(pixels_live, grid_thw)
            ref_packed = torch.cat((ref.pooler_output, *ref.deepstack_features), dim=-1)
            interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
                grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
            )
            pos_ids = get_vision_position_ids(grid_thw, spatial_merge_size=2)
            enc = Cosmos3VisionEncoder(vision_model, patch_capacity=256).to(device).eval()
            meta = Cosmos3VisionMetadata(
                interpolation_indices=interp_idx,
                interpolation_weights=interp_w,
                position_ids=pos_ids,
                cu_seqlens=torch.tensor([0, 256], dtype=torch.int32, device=device),
                num_patches=torch.tensor([256], dtype=torch.int32, device=device),
            )
            actual = enc(pixels_live.float(), meta)
            cos = F.cosine_similarity(actual.float().flatten(), ref_packed.float().flatten(), dim=0).item()
            assert cos > 0.999, f"real Cosmos3-Super vision encoder cosine={cos:.6f}"
        del vision_model, enc
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for vision CUDA graph test")
def test_cosmos3_vision_encoder_parity_and_cuda_graph_publication():
    torch.manual_seed(11)
    device = torch.device("cuda:0")
    vision_model = _tiny_vision_encoder(dtype=torch.bfloat16, out_hidden_size=128).to(device).eval()
    encoder = Cosmos3VisionEncoder(vision_model, patch_capacity=256).to(device).eval()

    # Check exact parity vs Qwen3VLVisionModel for both a 16x16 grid (full bucket) and 8x12 grid (partial bucket).
    for grid_h, grid_w in ((16, 16), (8, 12)):
        n_patches = grid_h * grid_w
        n_feats = n_patches // 4
        grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.int64, device=device)
        pixels_live = torch.randn((n_patches, 1536), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            ref = vision_model(pixels_live, grid_thw)
            ref_packed = torch.cat((ref.pooler_output, *ref.deepstack_features), dim=-1)

            interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
                grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
            )
            pos_ids = get_vision_position_ids(grid_thw, spatial_merge_size=2)
            px_pad = torch.zeros((256, 1536), dtype=torch.float32, device=device)
            px_pad[:n_patches] = pixels_live.float()
            idx_pad = torch.zeros((256, 4), dtype=torch.int64, device=device)
            idx_pad[:n_patches] = interp_idx
            w_pad = torch.zeros((256, 4), dtype=torch.float32, device=device)
            w_pad[:n_patches] = interp_w
            pos_pad = torch.zeros((256, 2), dtype=torch.int64, device=device)
            pos_pad[:n_patches] = pos_ids
            meta = Cosmos3VisionMetadata(
                interpolation_indices=idx_pad,
                interpolation_weights=w_pad,
                position_ids=pos_pad,
                cu_seqlens=torch.tensor([0, n_patches], dtype=torch.int32, device=device),
                num_patches=torch.tensor([n_patches], dtype=torch.int32, device=device),
            )
            actual = encoder(px_pad, meta)
            assert actual.shape == (64, 512)
            assert actual.dtype == torch.bfloat16
            cos = F.cosine_similarity(actual[:n_feats].float().flatten(), ref_packed.float().flatten(), dim=0).item()
            assert cos > 0.999, f"grid={grid_h}x{grid_w}: cos={cos:.6f}"
            assert (actual[n_feats:] == 0).all()

    # Now capture PreparedCosmos3VisionGeneration into a CUDA graph and publish into VisionState.arena!
    slots = 2
    requests = DeviceRequestState.allocate(device, vocab_size=512, capacity=slots)
    text_inputs = TextBatchInputs.allocate(128, 2, device, capacity=slots, position_dimensions=3)
    prefill_vision = PrefillVisionInputs.allocate(128, device)
    vision_state = VisionState(
        text_inputs,
        prefill_vision,
        requests,
        image_token=5,
        features=256,
        hidden=4 * 128,
        image_slots=2,
    )
    vision_inputs = Cosmos3VisionInputs.allocate(device, max_patches=256)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    gen = PreparedCosmos3VisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)

    # Warmup and capture at idle state (vision_slot = -1, num_patches = 0).
    stream = torch.cuda.Stream(device=device)
    with torch.no_grad():
        with torch.cuda.stream(stream):
            gen()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gen()

        # Activate request slot 0 (generation 7, status RUNNING=1) and replay two images sequentially.
        requests.generation[0] = 7
        requests.status[0] = 1
        grid_thw = torch.tensor([[1, 8, 8]], dtype=torch.int64, device=device)
        n_patches = 64
        n_feats = 16
        pixels_img1 = torch.randn((n_patches, 1536), dtype=torch.bfloat16, device=device)
        ref1 = vision_model(pixels_img1, grid_thw)
        ref1_packed = torch.cat((ref1.pooler_output, *ref1.deepstack_features), dim=-1)
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
        )
        pos_ids = get_vision_position_ids(grid_thw, spatial_merge_size=2)

        vision_inputs.vision_pixel_values.zero_()
        vision_inputs.vision_pixel_values[:n_patches].copy_(pixels_img1.float())
        vision_inputs.vision_interpolation_indices.zero_()
        vision_inputs.vision_interpolation_indices[:n_patches].copy_(interp_idx)
        vision_inputs.vision_interpolation_weights.zero_()
        vision_inputs.vision_interpolation_weights[:n_patches].copy_(interp_w)
        vision_inputs.vision_position_ids.zero_()
        vision_inputs.vision_position_ids[:n_patches].copy_(pos_ids)
        vision_inputs.vision_cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
        vision_inputs.vision_num_patches.fill_(n_patches)
        vision_inputs.vision_slot.fill_(0)
        vision_inputs.vision_generation.fill_(7)
        vision_inputs.vision_feature_offset.fill_(0)
        prefill_vision.vision_feature_slot.fill_(1)
        frame.fill_(0)
        sequence.fill_(1)
        graph.replay()
        torch.cuda.synchronize(device)

        assert int(completion.records[0, 0, 5].item()) == 1  # RUNNING
        assert int(completion.records[0, 0, 6].item()) == 0  # error_code == 0
        assert int(vision_state.generation[0].item()) == 7
        assert int(vision_state.count[0].item()) == n_feats
        published1 = vision_state.arena[1, :n_feats]
        assert F.cosine_similarity(published1.float().flatten(), ref1_packed.float().flatten(), dim=0).item() > 0.999

        # Append a second image at offset=n_feats.
        pixels_img2 = torch.randn((n_patches, 1536), dtype=torch.bfloat16, device=device)
        ref2 = vision_model(pixels_img2, grid_thw)
        ref2_packed = torch.cat((ref2.pooler_output, *ref2.deepstack_features), dim=-1)
        vision_inputs.vision_pixel_values[:n_patches].copy_(pixels_img2.float())
        vision_inputs.vision_feature_offset.fill_(n_feats)
        frame.fill_(1)
        sequence.fill_(2)
        graph.replay()
        torch.cuda.synchronize(device)
        assert int(completion.records[1, 0, 5].item()) == 1
        assert int(completion.records[1, 0, 6].item()) == 0
        assert int(vision_state.count[0].item()) == 2 * n_feats
        published2 = vision_state.arena[1, n_feats : 2 * n_feats]
        assert F.cosine_similarity(published2.float().flatten(), ref2_packed.float().flatten(), dim=0).item() > 0.999

        # Invalid input (NaN pixel) must fail cleanly without corrupting arena and set error code >= 128.
        vision_inputs.vision_pixel_values[0, 0] = float("nan")
        vision_inputs.vision_feature_offset.fill_(2 * n_feats)
        frame.fill_(0)
        sequence.fill_(3)
        graph.replay()
        torch.cuda.synchronize(device)
        assert int(completion.records[0, 0, 5].item()) == 3  # ERROR
        assert int(completion.records[0, 0, 6].item()) >= 128
        assert int(requests.status[0].item()) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for 3D mRoPE + deepstack parity test")
def test_cosmos3_3d_mrope_rope_delta_and_deepstack_matches_qwen3vl_text_model():
    torch.manual_seed(19)
    device = torch.device("cuda:0")
    transformer = _tiny_cosmos3_transformer(
        dtype=torch.bfloat16, vocab_size=128, num_hidden_layers=4, head_dim=64
    ).to(device).eval()

    # Construct an exact Qwen3VLTextModel sharing the understanding-pathway weights of `transformer`.
    qwen_cfg = Qwen3VLTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        rope_theta=5000000.0,
        rope_scaling={"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
        attention_bias=False,
        attention_dropout=0.0,
    )
    ref_text = Qwen3VLTextModel(qwen_cfg).to(device=device, dtype=torch.bfloat16).eval()
    ref_text.rotary_emb.register_buffer("inv_freq", transformer.rotary_emb.inv_freq.clone(), persistent=False)
    with torch.no_grad():
        ref_text.embed_tokens.weight.copy_(transformer.embed_tokens.weight)
        ref_text.norm.weight.copy_(transformer.norm.weight)
        for ref_layer, cos_layer in zip(ref_text.layers, transformer.layers, strict=True):
            ref_layer.input_layernorm.weight.copy_(cos_layer.input_layernorm.weight)
            ref_layer.post_attention_layernorm.weight.copy_(cos_layer.post_attention_layernorm.weight)
            ref_layer.self_attn.q_proj.weight.copy_(cos_layer.self_attn.to_q.weight)
            ref_layer.self_attn.k_proj.weight.copy_(cos_layer.self_attn.to_k.weight)
            ref_layer.self_attn.v_proj.weight.copy_(cos_layer.self_attn.to_v.weight)
            ref_layer.self_attn.o_proj.weight.copy_(cos_layer.self_attn.to_out.weight)
            ref_layer.self_attn.q_norm.weight.copy_(cos_layer.self_attn.norm_q.weight)
            ref_layer.self_attn.k_norm.weight.copy_(cos_layer.self_attn.norm_k.weight)
            ref_layer.mlp.gate_proj.weight.copy_(cos_layer.mlp.gate_proj.weight)
            ref_layer.mlp.up_proj.weight.copy_(cos_layer.mlp.up_proj.weight)
            ref_layer.mlp.down_proj.weight.copy_(cos_layer.mlp.down_proj.weight)

    blocks = 2
    pages = 4
    slots = 2
    pool = OmniTextPool.for_model(
        num_layers=4,
        hidden_size=128,
        num_kv_heads=2,
        head_dim=64,
        slots=4,
        pages=pages,
        device=device,
        page_tokens=PAGE_TOKENS,
        kv_dtype=torch.bfloat16,
        include_rope_delta=True,
    )
    requests = DeviceRequestState.allocate(device, vocab_size=128, capacity=slots)
    inputs = TextBatchInputs.allocate(64, blocks, device, capacity=slots, position_dimensions=3)
    prefill_vision = PrefillVisionInputs.allocate(64, device)
    image_tok = 5
    vision_state = VisionState(
        inputs,
        prefill_vision,
        requests,
        image_token=image_tok,
        features=16,
        hidden=4 * 128,
        image_slots=2,
    )

    session = RecordedPreparationSession(
        autotune_effort="off",
        device=device,
        checkpoint="cosmos3-super-3d-mrope-parity",
        workload_schema="cosmos3-super",
        numerical_policy="default",
    )
    session.__enter__()
    try:
        arena = ScratchArena(device, overlap=False)
        session.register_scratch(arena)

        prefill_dec = Cosmos3TextDecoder(
            transformer,
            pool,
            tokens=64,
            rows=1,
            blocks=blocks,
            mode="prefill",
            session=session,
            workspace=arena,
            name="prefill_t64",
            tuning_page_count=pages,
            vision_state=vision_state,
            deepstack_layers=3,
        )
        decode_dec = Cosmos3TextDecoder(
            transformer,
            pool,
            tokens=1,
            rows=1,
            blocks=blocks,
            mode="decode",
            session=session,
            workspace=arena,
            name="decode_b1",
            tuning_page_count=pages,
        )
        prefill_batch = PreparedTextBatch(
            inputs,
            requests,
            rows=1,
            tokens=64,
            mode="prefill",
            pool=pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=128,
            vision_state=vision_state,
        )
        decode_batch = PreparedTextBatch(
            inputs,
            requests,
            rows=1,
            tokens=1,
            mode="decode",
            pool=pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=128,
        )

        session.tune(show_progress=False)
        arena.release_preparation()
        pool.clear_for_preparation()

        # Multimodal prompt: [t0, t1, img*6 (2x3 grid), t2, t3] -> len=10, rope_delta = (2 + 3 + 2) - 10 = -3!
        prompt_tokens = [10, 11, image_tok, image_tok, image_tok, image_tok, image_tok, image_tok, 12, 13]
        prompt_len = len(prompt_tokens)
        pos_3d_list = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
        ]
        vis_indices = [-1, -1, 0, 1, 2, 3, 4, 5, -1, -1]
        visual_packed = torch.randn((6, 4, 128), dtype=torch.bfloat16, device=device)

        with torch.no_grad():
            # Publish visual features into slot 0 / feature_slot 0.
            vision_state.arena[0, :6].copy_(visual_packed.reshape(6, 512))
            vision_state.generation[0] = 1
            vision_state.count[0] = 6

            requests.generation[0] = 1
            requests.status[0] = 1
            requests.consumed_tokens[0] = 0
            requests.pending_token[0] = -1

            inputs.request_state_rows[0, 0] = 1
            inputs.page_tables[0, 0] = 0
            inputs.page_tables[0, 1] = 1
            inputs.live_rows.fill_(1)
            inputs.row_slot_ids[0] = 0
            inputs.row_generations[0] = 1
            inputs.query_lengths[0] = prompt_len
            inputs.token_ids[:prompt_len].copy_(torch.tensor(prompt_tokens, dtype=torch.int64, device=device))
            assert inputs.prefill_positions is not None
            inputs.prefill_positions[:prompt_len].copy_(torch.tensor(pos_3d_list, dtype=torch.int64, device=device))
            prefill_vision.vision_token_indices.fill_(-1)
            prefill_vision.vision_token_indices[:prompt_len].copy_(
                torch.tensor(vis_indices, dtype=torch.int32, device=device)
            )
            prefill_vision.vision_feature_slot.fill_(0)

            bad_slots, present = prefill_batch.validate()
            assert not bool(bad_slots.any().item())
            meta_prefill = prefill_batch.begin(bad_slots, present=present)
            _, prefill_logits = prefill_dec(meta_prefill)
            prefill_batch.finish(meta_prefill)

            # Verify rope_delta stored in continuation row 1 equals -3, and survives SNAPSHOT -> RESTORE.
            assert int(pool.rope_delta[1, 0].item()) == -3
            from ignition.components.state import PreparedRequestHistory
            from ignition.components.state_transfer import PreparedStateTransfer, StateCommands

            commands = StateCommands.allocate(device, capacity=slots)
            transfer = PreparedStateTransfer(
                pool,
                commands,
                inputs.page_tables,
                pages=pool.partial_pages(),
                page_tokens=pool.page_tokens,
                state_rows=inputs.request_state_rows,
                requests=requests,
            )
            transfer.prepare()
            snap_history = PreparedRequestHistory(pool, requests, commands, snapshot=True)
            restore_history = PreparedRequestHistory(pool, requests, commands, snapshot=False)

            # Snapshot continuation row 1 -> immutable row 2.
            commands.num_ops[0] = 1
            commands.operation[0] = 0
            commands.source_slots[0] = 1
            commands.destination_slots[0] = 2
            commands.request_slots[0] = 0
            commands.expected_consumed[0] = prompt_len
            commands.errors.zero_()
            transfer.validate()
            assert int(commands.errors[0].item()) == 0
            snap_history()
            transfer.apply()
            assert int(pool.rope_delta[2, 0].item()) == -3

            # Restore immutable row 2 -> live row 3 for slot 0 and continue decode from row 3.
            inputs.request_state_rows[0, 0] = 3
            commands.num_ops[0] = 1
            commands.operation[0] = 0
            commands.source_slots[0] = 2
            commands.destination_slots[0] = 3
            commands.request_slots[0] = 0
            commands.expected_consumed[0] = prompt_len
            commands.errors.zero_()
            transfer.validate()
            assert int(commands.errors[0].item()) == 0
            transfer.apply()
            restore_history()
            assert int(pool.rope_delta[3, 0].item()) == -3

            # Compute exact Qwen3VLTextModel reference for prefill.
            ref_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
            ref_embeds = ref_text.embed_tokens(ref_ids)
            visual_mask = torch.tensor(
                [[idx >= 0 for idx in vis_indices]], dtype=torch.bool, device=device
            )
            ref_embeds[visual_mask] = visual_packed[:, 0, :]
            deepstack_list = [visual_packed[:, 1 + i, :] for i in range(3)]
            text_pos = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
            mrope_pos = torch.tensor(pos_3d_list, dtype=torch.long, device=device).transpose(0, 1).unsqueeze(1)
            pos_4d = torch.cat((text_pos.unsqueeze(0), mrope_pos), dim=0)
            ref_out = ref_text(
                inputs_embeds=ref_embeds,
                position_ids=pos_4d,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=deepstack_list,
                use_cache=False,
            )
            ref_prefill_logits = transformer.lm_head(ref_out.last_hidden_state[:, -1:, :]).squeeze(0)
            prefill_diff = (prefill_logits.float() - ref_prefill_logits.float()).abs().max().item()
            assert prefill_diff < 2e-2, f"multimodal prefill max_abs_diff={prefill_diff:.6e}"
            next_tok = int(prefill_logits[0].argmax().item())
            assert next_tok == int(ref_prefill_logits[0].argmax().item())

            # Run 4 autoregressive decode steps; verify rope_delta = -3 yields exact 3D mRoPE positions (7, 8, 9, 10)!
            seq_embeds = ref_embeds
            seq_mrope = mrope_pos
            seq_vis_mask = visual_mask
            for step in range(4):
                requests.pending_token[0] = next_tok
                inputs.query_lengths[0] = 1
                bad_d, pres_d = decode_batch.validate()
                assert not bool(bad_d.any().item())
                meta_decode = decode_batch.begin(bad_d, present=pres_d)
                expected_rope_pos = 7 + step
                assert meta_decode.rope_positions is not None
                assert meta_decode.rope_positions[0].cpu().tolist() == [expected_rope_pos] * 3
                _, dec_logits = decode_dec(meta_decode)
                decode_batch.finish(meta_decode)

                tok_emb = ref_text.embed_tokens(torch.tensor([[next_tok]], dtype=torch.long, device=device))
                seq_embeds = torch.cat((seq_embeds, tok_emb), dim=1)
                new_mrope = torch.full((3, 1, 1), expected_rope_pos, dtype=torch.long, device=device)
                seq_mrope = torch.cat((seq_mrope, new_mrope), dim=2)
                seq_vis_mask = torch.cat(
                    (seq_vis_mask, torch.zeros((1, 1), dtype=torch.bool, device=device)), dim=1
                )
                tpos = torch.arange(seq_embeds.shape[1], dtype=torch.long, device=device).unsqueeze(0)
                ref_step = ref_text(
                    inputs_embeds=seq_embeds,
                    position_ids=torch.cat((tpos.unsqueeze(0), seq_mrope), dim=0),
                    visual_pos_masks=seq_vis_mask,
                    deepstack_visual_embeds=deepstack_list,
                    use_cache=False,
                )
                ref_step_logits = transformer.lm_head(ref_step.last_hidden_state[:, -1:, :]).squeeze(0)
                step_diff = (dec_logits.float() - ref_step_logits.float()).abs().max().item()
                assert step_diff < 2e-2, f"decode step {step} max_abs_diff={step_diff:.6e}"
                actual_tok = int(dec_logits[0].argmax().item())
                ref_tok = int(ref_step_logits[0].argmax().item())
                assert actual_tok == ref_tok, f"decode step {step}: got {actual_tok}, expected {ref_tok}"
                next_tok = actual_tok
    finally:
        session.close()


def test_unipc_bh2_solver_and_cfg_parity_vs_diffusers():
    torch.manual_seed(23)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    transformer = _tiny_cosmos3_transformer(dtype=torch.float32, vocab_size=64, num_hidden_layers=2).to(device).eval()

    # 1. Standalone UniPC-BH2 step parity across variable total_steps in 1..=50.
    denoiser = Cosmos3SuperDenoiser(
        transformer,
        width=32,
        height=16,
        text_seq_len=32,
        resolutions=((32, 16), (16, 32)),
        max_steps=MAX_STEPS,
        vae_spatial_compression=4,
    ).to(device).eval()

    tables = build_unipc_bh2_tables(max_steps=MAX_STEPS)
    assert tables.sigmas.shape == (MAX_STEPS + 1, MAX_STEPS)

    for num_steps in (1, 2, 3, 4, 5, 10, 20, 35, 50):
        sched = UniPCMultistepScheduler.from_config(_COSMOS3_SUPER_SCHEDULER_CONFIG)
        sched.set_timesteps(num_steps, device=device)
        torch.manual_seed(100 + num_steps)
        x_init = torch.randn((1, 8, 16), dtype=torch.float32, device=device)
        vels = [torch.randn_like(x_init) for _ in range(num_steps)]

        x_ref = x_init.clone()
        for i, t in enumerate(sched.timesteps):
            x_ref = sched.step(vels[i], t, x_ref, return_dict=False)[0]

        x_ours = x_init.clone()
        last_s = torch.zeros_like(x_init)
        m0 = torch.zeros_like(x_init)
        m1 = torch.zeros_like(x_init)
        total_t = torch.tensor([num_steps], dtype=torch.int32, device=device)
        for i in range(num_steps):
            x_ours, last_s, m0, m1 = denoiser.unipc_step(
                x_ours, vels[i], last_s, m0, m1, torch.tensor([i], dtype=torch.int32, device=device), total_t
            )
        diff = (x_ours - x_ref).abs().max().item()
        assert diff < 1e-4, f"UniPC-BH2 N={num_steps}: max_abs_diff={diff:.6e}"

    # 2. Full 5-step CFG denoising trajectory matches upstream Cosmos3OmniTransformer + UniPCMultistepScheduler!
    cond_tokens = [2, 5, 9, 13, 17, 21]
    uncond_tokens = [2, 3, 4]
    encoder = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32).to(device).eval()
    cond_ids = torch.zeros((1, 32), dtype=torch.long, device=device)
    cond_ids[0, : len(cond_tokens)] = torch.tensor(cond_tokens, dtype=torch.long, device=device)
    uncond_ids = torch.zeros((1, 32), dtype=torch.long, device=device)
    uncond_ids[0, : len(uncond_tokens)] = torch.tensor(uncond_tokens, dtype=torch.long, device=device)

    with torch.no_grad():
        cond_kv = encoder(cond_ids, image_tokens=denoiser.patch_tokens)
        uncond_kv = encoder(uncond_ids, image_tokens=denoiser.patch_tokens)
        cond_len = torch.tensor([len(cond_tokens)], dtype=torch.int32, device=device)
        uncond_len = torch.tensor([len(uncond_tokens)], dtype=torch.int32, device=device)

        num_steps = 5
        guidance_scale = 6.0
        sched = UniPCMultistepScheduler.from_config(_COSMOS3_SUPER_SCHEDULER_CONFIG)
        sched.set_timesteps(num_steps, device=device)

        latents_5d_init = torch.randn((1, 4, 1, 4, 8), dtype=torch.float32, device=device)
        x_ref_5d = latents_5d_init.clone()
        for t in sched.timesteps:
            cond_v_5d = _run_upstream_cosmos3_step(
                transformer,
                input_ids_1d=torch.tensor(cond_tokens, dtype=torch.long, device=device),
                latents_5d=x_ref_5d,
                timestep=float(t.item()),
            ).float()
            uncond_v_5d = _run_upstream_cosmos3_step(
                transformer,
                input_ids_1d=torch.tensor(uncond_tokens, dtype=torch.long, device=device),
                latents_5d=x_ref_5d,
                timestep=float(t.item()),
            ).float()
            v_cfg_5d = uncond_v_5d + guidance_scale * (cond_v_5d - uncond_v_5d)
            x_ref_5d = sched.step(v_cfg_5d, t, x_ref_5d, return_dict=False)[0]
        ref_final_packed = patchify_cosmos3_latents(x_ref_5d, patch_size=2)

        x_ours = patchify_cosmos3_latents(latents_5d_init, patch_size=2)
        last_s = torch.zeros_like(x_ours)
        m0 = torch.zeros_like(x_ours)
        m1 = torch.zeros_like(x_ours)
        total_t = torch.tensor([num_steps], dtype=torch.int32, device=device)
        w_t = torch.tensor([32], dtype=torch.int32, device=device)
        h_t = torch.tensor([16], dtype=torch.int32, device=device)
        scale_t = torch.tensor([guidance_scale], dtype=torch.float32, device=device)
        for i in range(num_steps):
            x_ours, last_s, m0, m1 = denoiser(
                x_ours,
                cond_kv,
                uncond_kv,
                last_s,
                m0,
                m1,
                torch.tensor([i], dtype=torch.int32, device=device),
                total_t,
                guidance_scale=scale_t,
                cond_text_length=cond_len,
                uncond_text_length=uncond_len,
                image_width=w_t,
                image_height=h_t,
            )
        traj_diff = (x_ours - ref_final_packed).abs().max().item()
        assert traj_diff < 1e-4, f"5-step CFG UniPC-BH2 trajectory max_abs_diff={traj_diff:.6e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required for snapshot bootstrap test")
def test_cosmos3_super_prepare_from_synthetic_snapshot_directory(tmp_path: Path):
    torch.manual_seed(47)
    snap_dir = tmp_path / "cosmos3_super_snap"
    tx_dir = snap_dir / "transformer"
    vae_dir = snap_dir / "vae"
    vis_dir = snap_dir / "vision_encoder"
    sched_dir = snap_dir / "scheduler"
    tx_dir.mkdir(parents=True)
    vis_dir.mkdir(parents=True)
    sched_dir.mkdir(parents=True)

    _build_synthetic_cosmos3_super_frontend(snap_dir, vocab_size=512)
    (sched_dir / "scheduler_config.json").write_text(json.dumps(_COSMOS3_SUPER_SCHEDULER_CONFIG), encoding="utf-8")

    # Build a Cosmos3-Super-shaped transformer config (action_gen=True, sound_gen=True, no rope_axes_dim key!).
    cfg_build = _tiny_cosmos3_config(vocab_size=512, num_hidden_layers=4, sound_gen=True, action_gen=True)
    ref_tx = Cosmos3OmniTransformer(**cfg_build).eval()
    orig_inv_freq = ref_tx.rotary_emb.inv_freq.clone()
    ref_tx.to(dtype=torch.bfloat16)
    ref_tx.time_embedder.to(dtype=torch.float32)
    ref_tx.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)

    cfg_disk = dict(cfg_build)
    cfg_disk.pop("rope_axes_dim", None)
    (tx_dir / "config.json").write_text(json.dumps(cfg_disk), encoding="utf-8")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in ref_tx.state_dict().items()},
        str(tx_dir / "diffusion_pytorch_model.safetensors"),
    )

    vae = _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16)
    vae.save_pretrained(vae_dir)

    vis = _tiny_vision_encoder(dtype=torch.bfloat16, out_hidden_size=128)
    (vis_dir / "config.json").write_text(json.dumps(vis.config.to_dict()), encoding="utf-8")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in vis.state_dict().items()},
        str(vis_dir / "model.safetensors"),
    )

    params = Cosmos3SuperParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        steps=4,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=64,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=128, device=0, dtype=torch.bfloat16)
    prepared = prepare_from_snapshot(snap_dir, config)
    try:
        assert "vision_p256" in prepared.signatures
        assert "vision_p16384" in prepared.signatures
        assert "prefill_t64" in prepared.signatures
        assert "decode_b1" in prepared.signatures
        assert "encode_b1_t64" in prepared.signatures
        assert "denoise_b1_p32" in prepared.signatures
        assert "decode_b1_64x32" in prepared.signatures

        wire_contract = json_format.ParseDict(prepared.server_config["model_contract"], pb.ModelContract())
        assert wire_contract.frontend.tools.kind == pb.TAGGED_JSON
        assert wire_contract.frontend.tools.open == "<tool_call>"
        assert wire_contract.frontend.tools.close == "</tool_call>"
        assert wire_contract.frontend.tools.wrapping_newlines == 0
        assert wire_contract.frontend.tools.tag_separator == ""
        assert wire_contract.frontend.image_preparation == pb.QWEN_IMAGE_PREPARATION
        assert wire_contract.frontend.image_layout == pb.QWEN_IMAGE_LAYOUT
        assert wire_contract.frontend.position_dimensions == 3
        assert wire_contract.vision.features_per_request == 4096
        assert wire_contract.vision.feature_slots == 2
        assert wire_contract.iteration_bounds.default_steps == 4
        assert wire_contract.iteration_bounds.min_steps == MIN_STEPS
        assert wire_contract.iteration_bounds.max_steps == MAX_STEPS
        assert len(wire_contract.core_parameters) == 1
        assert wire_contract.core_parameters[0].name == "guidance_scale"
        assert wire_contract.core_parameters[0].default_value == DEFAULT_GUIDANCE_SCALE
        assert wire_contract.core_parameters[0].range.min == MIN_GUIDANCE_SCALE
        assert wire_contract.core_parameters[0].range.max == MAX_GUIDANCE_SCALE

        encode_contracts = [g for g in wire_contract.graphs if g.kind == pb.DIFFUSION_ENCODE]
        assert encode_contracts
        expected_encode_buffers = {
            "diffusion_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "diffusion_sampling_seed",
            "image_width",
            "image_height",
            "diffusion_step_count",
            "diffusion_token_ids",
            "diffusion_query_lengths",
            "diffusion_positions",
            "diffusion_vision_token_indices",
            "vision_feature_slot",
        }
        for enc_contract in encode_contracts:
            by_buf = {inp.buffer: inp for inp in enc_contract.inputs}
            assert set(by_buf) == expected_encode_buffers
            assert all("negative" not in name for name in by_buf)
            assert by_buf["diffusion_positions"].source == pb.PROMPT_POSITION
            assert by_buf["diffusion_positions"].indexing == pb.PACKED_TOKEN
            assert by_buf["diffusion_vision_token_indices"].source == pb.IMAGE_FEATURE_INDEX
            assert by_buf["diffusion_vision_token_indices"].indexing == pb.PACKED_TOKEN
            assert by_buf["diffusion_vision_token_indices"].padding == -1
            assert by_buf["vision_feature_slot"].source == pb.IMAGE_FEATURE_SLOT
            assert by_buf["vision_feature_slot"].indexing == pb.SCALAR
            assert by_buf["vision_feature_slot"].padding == -1
    finally:
        prepared.close()


def _rotate_half_ref(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _eager_prefix_kv_with_3d_mrope_and_deepstack(
    transformer: Cosmos3OmniTransformer,
    *,
    spliced_ids: torch.Tensor,
    spliced_pos_3d: torch.Tensor,
    visual_mask: torch.Tensor,
    packed_visual: torch.Tensor,
    deepstack_layers: int = 3,
) -> torch.Tensor:
    """Explicit unpadded eager reference for 3-D mRoPE + ViT feature + deepstack prefix KV."""
    batch_size, seq_len = spliced_ids.shape
    cfg = transformer.config
    und_seq = transformer.embed_tokens(spliced_ids)
    target_dtype = und_seq.dtype
    und_seq = torch.where(visual_mask.unsqueeze(-1), packed_visual[:, :, 0, :].to(target_dtype), und_seq)

    pos_3d = spliced_pos_3d.permute(2, 0, 1).contiguous().to(torch.float32)
    cos_u, sin_u = transformer.rotary_emb(pos_3d, device=und_seq.device, dtype=target_dtype)
    cos_u = cos_u.unsqueeze(2)
    sin_u = sin_u.unsqueeze(2)

    layer_kvs: list[torch.Tensor] = []
    last_layer = int(cfg.num_hidden_layers) - 1
    for layer_idx, layer in enumerate(transformer.layers):
        und_norm = layer.input_layernorm(und_seq)
        attn = layer.self_attn
        k_und = attn.norm_k(
            attn.to_k(und_norm).view(batch_size, seq_len, int(cfg.num_key_value_heads), int(cfg.head_dim))
        )
        v_und = attn.to_v(und_norm).view(batch_size, seq_len, int(cfg.num_key_value_heads), int(cfg.head_dim))
        if attn.k_norm_und_for_gen is not None:
            k_gen = attn.k_norm_und_for_gen(k_und)
            k_und_for_gen = k_gen * cos_u + _rotate_half_ref(k_gen) * sin_u
        else:
            k_und_for_gen = k_und * cos_u + _rotate_half_ref(k_und) * sin_u
        layer_kvs.append(torch.stack((k_und_for_gen, v_und), dim=2))
        if layer_idx == last_layer:
            break

        q_und = attn.norm_q(
            attn.to_q(und_norm).view(batch_size, seq_len, int(cfg.num_attention_heads), int(cfg.head_dim))
        )
        q_und = q_und * cos_u + _rotate_half_ref(q_und) * sin_u
        k_causal = (
            k_und * cos_u + _rotate_half_ref(k_und) * sin_u
            if attn.k_norm_und_for_gen is not None
            else k_und_for_gen
        )
        attn_out = F.scaled_dot_product_attention(
            q_und.transpose(1, 2),
            k_causal.transpose(1, 2),
            v_und.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, int(cfg.num_attention_heads) * int(cfg.head_dim))
        und_seq = und_seq + attn.to_out(attn_out)
        und_seq = und_seq + layer.mlp(layer.post_attention_layernorm(und_seq))
        if layer_idx < deepstack_layers:
            und_seq = torch.where(
                visual_mask.unsqueeze(-1),
                und_seq + packed_visual[:, :, 1 + layer_idx, :].to(target_dtype),
                und_seq,
            )
    return torch.stack(layer_kvs, dim=2).contiguous()


def test_cosmos3_prefix_encoder_3d_mrope_deepstack_parity_and_mrope_offset():
    torch.manual_seed(31)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    transformer = _tiny_cosmos3_transformer(
        dtype=torch.bfloat16, vocab_size=128, num_hidden_layers=4, head_dim=64
    ).to(device).eval()

    prefix_ids = [1, 2, 3, 4]
    suffix_ids = [5, 6]
    encoder = Cosmos3TextPrefixEncoder(
        transformer,
        max_text_tokens=64,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
    ).to(device).eval()

    class _MockVisionState:
        def __init__(self, arena: torch.Tensor, feature_slot: torch.Tensor) -> None:
            self.arena = arena
            self.feature_slot = feature_slot

    hidden_size = int(transformer.config.hidden_size)
    arena = torch.randn((2, 16, 4 * hidden_size), dtype=torch.bfloat16, device=device)
    feature_slot = torch.tensor([-1], dtype=torch.int32, device=device)
    vision_state = _MockVisionState(arena, feature_slot)

    with torch.no_grad():
        # 1. Text-only T2I path: legacy 1-value return and bit-for-bit invariance with feature_slot < 0.
        body_text = [10, 11, 12, 13, 14]
        bucket_len = 32
        ids_text = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
        ids_text[0, : len(body_text)] = torch.tensor(body_text, dtype=torch.long, device=device)
        len_text = torch.tensor([len(body_text)], dtype=torch.int32, device=device)
        pos_text = (
            torch.arange(bucket_len, dtype=torch.int32, device=device).view(1, bucket_len, 1).expand(1, bucket_len, 3)
        )
        vis_none = torch.full((1, bucket_len), -1, dtype=torch.int32, device=device)

        kv_legacy = encoder(ids_text, text_length=len_text)
        assert isinstance(kv_legacy, torch.Tensor)
        kv_t2i, offset_t2i = encoder(
            ids_text,
            text_length=len_text,
            positions=pos_text,
            vision_token_indices=vis_none,
            vision_state=vision_state,
            deepstack_layers=3,
            return_mrope_offset=True,
        )
        eff_text = len(prefix_ids) + len(body_text) + len(suffix_ids)
        assert int(offset_t2i.item()) == eff_text
        assert torch.equal(kv_t2i[..., :eff_text, :], kv_legacy[..., :eff_text, :])

        # Non-negative vision_token_indices with feature_slot = -1 must still keep visual_mask all-False.
        vis_ignored = vis_none.clone()
        vis_ignored[0, 1:4] = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        kv_ignored, offset_ignored = encoder(
            ids_text,
            text_length=len_text,
            positions=pos_text,
            vision_token_indices=vis_ignored,
            vision_state=vision_state,
            deepstack_layers=3,
            return_mrope_offset=True,
        )
        assert int(offset_ignored.item()) == eff_text
        assert torch.equal(kv_ignored[..., :eff_text, :], kv_legacy[..., :eff_text, :])

        # 2. Image+text path: 2 text tokens + 6 image tokens (2x3 grid) + 2 text tokens -> body_len=10, next_body=7.
        feature_slot.fill_(0)
        body_mm = [20, 21, 99, 99, 99, 99, 99, 99, 22, 23]
        body_pos_list = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
        ]
        body_vis_list = [-1, -1, 0, 1, 2, 3, 4, 5, -1, -1]

        ids_mm = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
        ids_mm[0, : len(body_mm)] = torch.tensor(body_mm, dtype=torch.long, device=device)
        pos_mm = torch.zeros((1, bucket_len, 3), dtype=torch.int32, device=device)
        pos_mm[0, : len(body_mm)] = torch.tensor(body_pos_list, dtype=torch.int32, device=device)
        vis_mm = torch.full((1, bucket_len), -1, dtype=torch.int32, device=device)
        vis_mm[0, : len(body_mm)] = torch.tensor(body_vis_list, dtype=torch.int32, device=device)
        len_mm = torch.tensor([len(body_mm)], dtype=torch.int32, device=device)

        kv_mm, offset_mm = encoder(
            ids_mm,
            image_tokens=8,
            text_length=len_mm,
            positions=pos_mm,
            vision_token_indices=vis_mm,
            vision_state=vision_state,
            deepstack_layers=3,
            return_mrope_offset=True,
        )
        eff_mm = len(prefix_ids) + len(body_mm) + len(suffix_ids)  # 4 + 10 + 2 = 16.
        expected_mrope_offset = len(prefix_ids) + 7 + len(suffix_ids)  # 4 + 7 + 2 = 13.
        assert int(offset_mm.item()) == expected_mrope_offset
        assert int(offset_mm.item()) < eff_mm

        spliced_ids_ref = torch.tensor([prefix_ids + body_mm + suffix_ids], dtype=torch.long, device=device)
        p_len = len(prefix_ids)
        spliced_pos_ref = torch.tensor(
            [
                [[i, i, i] for i in range(p_len)]
                + [[a + p_len, b + p_len, c + p_len] for a, b, c in body_pos_list]
                + [[p_len + 7 + j, p_len + 7 + j, p_len + 7 + j] for j in range(len(suffix_ids))]
            ],
            dtype=torch.int64,
            device=device,
        )
        spliced_vis_ref = [-1] * p_len + body_vis_list + [-1] * len(suffix_ids)
        visual_mask_ref = torch.tensor([[v >= 0 for v in spliced_vis_ref]], dtype=torch.bool, device=device)
        packed_ref = torch.zeros((1, eff_mm, 4, hidden_size), dtype=torch.bfloat16, device=device)
        for idx, feat_i in enumerate(spliced_vis_ref):
            if feat_i >= 0:
                packed_ref[0, idx].copy_(arena[0, feat_i].view(4, hidden_size))

        ref_kv = _eager_prefix_kv_with_3d_mrope_and_deepstack(
            transformer,
            spliced_ids=spliced_ids_ref,
            spliced_pos_3d=spliced_pos_ref,
            visual_mask=visual_mask_ref,
            packed_visual=packed_ref,
            deepstack_layers=3,
        )
        actual = kv_mm[..., :eff_mm, :].permute(2, 4, 0, 1, 3, 5)
        max_diff = (actual.float() - ref_kv.float()).abs().max().item()
        assert max_diff < 1e-3, f"3-D mRoPE + deepstack prefix KV max_abs_diff={max_diff:.6e}"

        # 3. Verify Cosmos3VelocityPredictor uses explicit mrope_offset while masking attention by text_length.
        denoiser = Cosmos3SuperDenoiser(
            transformer,
            width=32,
            height=16,
            text_seq_len=encoder.max_text_tokens,
            vae_spatial_compression=4,
        ).to(device).eval()
        latents = torch.randn((1, 8, 16), dtype=torch.float32, device=device)
        t_scaled = torch.tensor([0.5], dtype=torch.float32, device=device)
        eff_len_t = torch.tensor([eff_mm], dtype=torch.int32, device=device)
        vel_with_offset = denoiser.predict_velocity_for_timestep(
            latents, kv_mm, t_scaled, text_length=eff_len_t, mrope_offset=offset_mm
        )
        vel_default_offset = denoiser.predict_velocity_for_timestep(
            latents, kv_mm, t_scaled, text_length=eff_len_t, mrope_offset=None
        )
        vel_same_as_default = denoiser.predict_velocity_for_timestep(
            latents, kv_mm, t_scaled, text_length=eff_len_t, mrope_offset=eff_len_t
        )
        assert torch.equal(vel_default_offset, vel_same_as_default)
        assert (vel_with_offset.float() - vel_default_offset.float()).abs().max().item() > 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for vision lifecycle gating test")
def test_cosmos3_vision_generation_diffusion_and_text_lifecycle_gating():
    torch.manual_seed(37)
    device = torch.device("cuda:0")
    vision_model = _tiny_vision_encoder(dtype=torch.bfloat16, out_hidden_size=128).to(device).eval()
    encoder = Cosmos3VisionEncoder(vision_model, patch_capacity=256).to(device).eval()

    slots = 2
    requests = DeviceRequestState.allocate(device, vocab_size=512, capacity=slots)
    text_inputs = TextBatchInputs.allocate(128, 2, device, capacity=slots, position_dimensions=3)
    prefill_vision = PrefillVisionInputs.allocate(128, device)
    vision_state = VisionState(
        text_inputs,
        prefill_vision,
        requests,
        image_token=5,
        features=256,
        hidden=4 * 128,
        image_slots=2,
    )
    vision_inputs = Cosmos3VisionInputs.allocate(device, max_patches=256)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    sequence = torch.zeros((1,), dtype=torch.int64, device=device)
    gen = PreparedCosmos3VisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)

    stream = torch.cuda.Stream(device=device)
    with torch.no_grad():
        with torch.cuda.stream(stream):
            gen()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gen()

        grid_thw = torch.tensor([[1, 8, 8]], dtype=torch.int64, device=device)
        n_patches = 64
        n_feats = 16
        pixels = torch.randn((n_patches, 1536), dtype=torch.bfloat16, device=device)
        ref_out = vision_model(pixels, grid_thw)
        ref_packed = torch.cat((ref_out.pooler_output, *ref_out.deepstack_features), dim=-1)
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
        )
        pos_ids = get_vision_position_ids(grid_thw, spatial_merge_size=2)

        def stage_upload(*, slot: int, generation: int, offset: int, fslot: int, seq_num: int) -> tuple[int, int]:
            vision_inputs.vision_pixel_values.zero_()
            vision_inputs.vision_pixel_values[:n_patches].copy_(pixels.float())
            vision_inputs.vision_interpolation_indices.zero_()
            vision_inputs.vision_interpolation_indices[:n_patches].copy_(interp_idx)
            vision_inputs.vision_interpolation_weights.zero_()
            vision_inputs.vision_interpolation_weights[:n_patches].copy_(interp_w)
            vision_inputs.vision_position_ids.zero_()
            vision_inputs.vision_position_ids[:n_patches].copy_(pos_ids)
            vision_inputs.vision_cu_seqlens.copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            vision_inputs.vision_num_patches.fill_(n_patches)
            vision_inputs.vision_slot.fill_(slot)
            vision_inputs.vision_generation.fill_(generation)
            vision_inputs.vision_feature_offset.fill_(offset)
            prefill_vision.vision_feature_slot.fill_(fslot)
            frame_id = seq_num % 2
            frame.fill_(frame_id)
            sequence.fill_(seq_num)
            graph.replay()
            torch.cuda.synchronize(device)
            status = int(completion.records[frame_id, slot, 5].item())
            err = int(completion.records[frame_id, slot, 6].item())
            return status, err

        # 1. Diffusion admission on an untouched slot (requests.generation[0] == 0, status == 0): accepted.
        assert int(requests.generation[0].item()) == 0
        assert int(requests.status[0].item()) == 0
        status, err = stage_upload(slot=0, generation=1, offset=0, fslot=0, seq_num=1)
        assert (status, err) == (1, 0)
        assert int(vision_state.generation[0].item()) == 1
        assert int(vision_state.count[0].item()) == n_feats
        assert int(requests.generation[0].item()) == 0
        cos = F.cosine_similarity(
            vision_state.arena[0, :n_feats].float().flatten(), ref_packed.float().flatten(), dim=0
        ).item()
        assert cos > 0.999

        # 2. Multi-image diffusion append within the same generation: accepted.
        status, err = stage_upload(slot=0, generation=1, offset=n_feats, fslot=0, seq_num=2)
        assert (status, err) == (1, 0)
        assert int(vision_state.count[0].item()) == 2 * n_feats

        # 3. Active text request on slot 0 (generation == 5, status == 1): accepted.
        requests.generation[0] = 5
        requests.status[0] = 1
        status, err = stage_upload(slot=0, generation=5, offset=0, fslot=1, seq_num=3)
        assert (status, err) == (1, 0)
        assert int(vision_state.generation[0].item()) == 5

        # 4. Stale generation (< requests.generation[0]): rejected.
        status, err = stage_upload(slot=0, generation=4, offset=0, fslot=0, seq_num=4)
        assert status == 3 and err >= 128

        # 5. Non-positive generation (0 and -1): rejected.
        status, err = stage_upload(slot=0, generation=0, offset=0, fslot=0, seq_num=5)
        assert status == 3 and err >= 128
        status, err = stage_upload(slot=0, generation=-1, offset=0, fslot=0, seq_num=6)
        assert status == 3 and err >= 128

        # 6. Inactive / failed text request at equal generation (status == 2 or 3): rejected.
        for bad_status in (0, 2, 3):
            requests.status[0] = bad_status
            status, err = stage_upload(slot=0, generation=5, offset=0, fslot=0, seq_num=7 + bad_status)
            assert status == 3 and err >= 128

        # 7. Diffusion request superseding a completed/failed text request (generation 6 > 5): accepted.
        requests.status[0] = 2
        status, err = stage_upload(slot=0, generation=6, offset=0, fslot=0, seq_num=12)
        assert (status, err) == (1, 0)
        assert int(vision_state.generation[0].item()) == 6
        assert int(vision_state.count[0].item()) == n_feats
        assert int(requests.status[0].item()) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required for vision edit graph test")
def test_cosmos3_super_vision_edit_cuda_graph_pipeline(tmp_path: Path):
    torch.manual_seed(43)
    device = torch.device("cuda:0")
    frontend_dir = tmp_path / "frontend"
    tok, image_token_id, _ = _build_synthetic_cosmos3_super_frontend(frontend_dir, vocab_size=512)
    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(frontend_dir)

    transformer = _tiny_cosmos3_transformer(dtype=torch.bfloat16, vocab_size=512, num_hidden_layers=4, head_dim=64)
    vae = _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16)
    vision_encoder = _tiny_vision_encoder(dtype=torch.bfloat16, out_hidden_size=128)

    params = Cosmos3SuperParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=128,
        steps=4,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=64,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=128, device=0, dtype=torch.bfloat16, retain_graphs=True)
    prepared = prepare_from_modules(
        transformer=transformer,
        vae=vae,
        vision_encoder=vision_encoder,
        frontend_dir=frontend_dir,
        config=config,
        text_buckets=(32, 64),
        patch_capacities=(256,),
        features_per_request=256,
    )
    try:
        bufs = prepared.buffers
        # Locate DiffusionStateArena and VisionState from retained resources for direct state inspection.
        from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateArena

        diff_arena = next(r for r in prepared.resources if isinstance(r, DiffusionStateArena))
        vision_state = next(r for r in prepared.resources if isinstance(r, VisionState))

        # Build a 4x4 merged vision feature grid (8x8 patches -> 64 patches -> 16 features).
        grid_thw = torch.tensor([[1, 8, 8]], dtype=torch.int64, device=device)
        n_patches = 64
        n_feats = 16
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2
        )
        pos_ids = get_vision_position_ids(grid_thw, spatial_merge_size=2)

        def build_mm_body(prompt_text: str) -> tuple[list[int], list[list[int]], list[int], int]:
            # Layout: [t0, t1, <|image_pad|>*16 (4x4 grid at t=2, h=2..5, w=2..5), ...prompt_tokens]
            head = tok.encode("<|im_start|>user\n<|vision_start|>", add_special_tokens=False).ids
            tail = tok.encode(
                f"<|vision_end|>{prompt_text}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
            ).ids
            tokens = [*head, *([image_token_id] * n_feats), *tail]
            positions: list[list[int]] = []
            vis_indices: list[int] = []
            cursor = 0
            for _ in head:
                positions.append([cursor, cursor, cursor])
                vis_indices.append(-1)
                cursor += 1
            for h in range(4):
                for w in range(4):
                    positions.append([cursor, cursor + h, cursor + w])
                    vis_indices.append(h * 4 + w)
            cursor += 4
            for _ in tail:
                positions.append([cursor, cursor, cursor])
                vis_indices.append(-1)
                cursor += 1
            return tokens, positions, vis_indices, cursor

        cond_toks, cond_pos, cond_vis, cond_next_body = build_mm_body("red fox")
        uncond_toks, uncond_pos, uncond_vis, uncond_next_body = build_mm_body("")
        assert len(cond_toks) <= 64 and len(uncond_toks) <= 64

        assert all(not key.startswith("diffusion_negative_") for key in bufs)

        def run_vision_and_edit(
            *,
            pixels: torch.Tensor,
            slot: int,
            state_row: int,
            generation: int,
            seq_start: int,
        ) -> tuple[torch.Tensor, np.ndarray]:
            seq = seq_start
            bufs["vision_pixel_values"].zero_()
            bufs["vision_pixel_values"][:n_patches].copy_(pixels)
            bufs["vision_interpolation_indices"].zero_()
            bufs["vision_interpolation_indices"][:n_patches].copy_(interp_idx)
            bufs["vision_interpolation_weights"].zero_()
            bufs["vision_interpolation_weights"][:n_patches].copy_(interp_w)
            bufs["vision_position_ids"].zero_()
            bufs["vision_position_ids"][:n_patches].copy_(pos_ids)
            bufs["vision_cu_seqlens"].copy_(torch.tensor([0, n_patches], dtype=torch.int32, device=device))
            bufs["vision_num_patches"].fill_(n_patches)
            bufs["vision_slot"].fill_(slot)
            bufs["vision_generation"].fill_(generation)
            bufs["vision_feature_offset"].fill_(0)
            bufs["vision_feature_slot"].fill_(0)
            bufs["frame_index"].fill_(seq % 2)
            bufs["submission_sequence"].fill_(seq)
            prepared.graphs["vision_p256"].replay()
            torch.cuda.synchronize(device)
            assert int(bufs["completion_records"][seq % 2, slot, 5].item()) == 1
            assert int(bufs["completion_records"][seq % 2, slot, 6].item()) == 0
            assert int(vision_state.generation[slot].item()) == generation
            assert int(vision_state.count[slot].item()) == n_feats

            seq += 1
            bufs["live_rows"].fill_(1)
            bufs["row_slot_ids"].fill_(-1)
            bufs["row_slot_ids"][0] = slot
            bufs["row_generations"].fill_(0)
            bufs["row_generations"][0] = generation
            bufs["diffusion_state_rows"].fill_(0)
            bufs["diffusion_state_rows"][slot, 0] = state_row
            bufs["diffusion_sampling_seed"].fill_(0)
            bufs["diffusion_sampling_seed"][0] = 1234
            bufs["image_width"].fill_(64)
            bufs["image_height"].fill_(32)
            bufs["diffusion_step_count"].fill_(2)
            bufs["guidance_scale"].fill_(6.0)
            bufs["vision_feature_slot"].fill_(0)

            bufs["diffusion_token_ids"].zero_()
            bufs["diffusion_token_ids"][: len(cond_toks)].copy_(torch.tensor(cond_toks, dtype=torch.int32, device=device))
            bufs["diffusion_query_lengths"].fill_(len(cond_toks))
            bufs["diffusion_positions"].zero_()
            bufs["diffusion_positions"][: len(cond_pos)].copy_(torch.tensor(cond_pos, dtype=torch.int32, device=device))
            bufs["diffusion_vision_token_indices"].fill_(-1)
            bufs["diffusion_vision_token_indices"][: len(cond_vis)].copy_(
                torch.tensor(cond_vis, dtype=torch.int32, device=device)
            )

            bufs["frame_index"].fill_(seq % 2)
            bufs["submission_sequence"].fill_(seq)
            prepared.graphs["encode_b1_t64"].replay()
            torch.cuda.synchronize(device)
            assert int(bufs["completion_records"][seq % 2, slot, 5].item()) == 1
            assert int(bufs["completion_records"][seq % 2, slot, 6].item()) == 0

            expected_cond_eff = min(len(prefix_ids) + len(cond_toks) + len(suffix_ids), 64)
            expected_uncond_eff = min(len(prefix_ids) + len(uncond_toks) + len(suffix_ids), 64)
            expected_cond_mrope = len(prefix_ids) + cond_next_body + len(suffix_ids)
            expected_uncond_mrope = len(prefix_ids) + uncond_next_body + len(suffix_ids)
            assert int(diff_arena.slot_view(state_row, "text_length").item()) == expected_cond_eff
            assert int(diff_arena.slot_view(state_row, "uncond_text_length").item()) == expected_uncond_eff
            assert int(diff_arena.slot_view(state_row, "cond_mrope_offset").item()) == expected_cond_mrope
            assert int(diff_arena.slot_view(state_row, "uncond_mrope_offset").item()) == expected_uncond_mrope
            assert expected_cond_mrope < expected_cond_eff
            assert expected_uncond_mrope < expected_uncond_eff

            for step_idx in range(2):
                seq += 1
                bufs["frame_index"].fill_(seq % 2)
                bufs["submission_sequence"].fill_(seq)
                bufs["diffusion_step_index"].fill_(step_idx)
                prepared.graphs["denoise_b1_p32"].replay()

            seq += 1
            bufs["frame_index"].fill_(seq % 2)
            bufs["submission_sequence"].fill_(seq)
            prepared.graphs["decode_b1_64x32"].replay()
            torch.cuda.synchronize(device)
            latents = diff_arena.slot_view(state_row, "latents").clone()
            rgb = bufs["rgb_output_64x32"][0].cpu().numpy().copy()
            return latents, rgb

        with torch.no_grad():
            # 1. Image edit with image A vs image B: different ViT features produce different denoised latents.
            pixels_a = torch.randn((n_patches, 1536), dtype=torch.float32, device=device)
            pixels_b = torch.randn((n_patches, 1536), dtype=torch.float32, device=device) * 2.0 + 1.5
            latents_a, rgb_a = run_vision_and_edit(pixels=pixels_a, slot=0, state_row=1, generation=10, seq_start=1)
            latents_b, rgb_b = run_vision_and_edit(pixels=pixels_b, slot=0, state_row=1, generation=11, seq_start=10)
            assert torch.isfinite(latents_a).all() and torch.isfinite(latents_b).all()
            assert (latents_a - latents_b).abs().max().item() > 1e-3
            assert rgb_a.shape == (32, 64, 3) and rgb_b.shape == (32, 64, 3)

            # 2. T2I replay with vision_feature_slot = -1 derives the empty T2I unconditional prompt on device.
            t2i_ids = tok.encode("<|im_start|>user\nred fox<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
            empty_neg_ids = extract_cosmos3_empty_prompt_body_ids(frontend_dir)
            seq = 20
            bufs["live_rows"].fill_(1)
            bufs["row_slot_ids"].fill_(-1)
            bufs["row_slot_ids"][0] = 1
            bufs["row_generations"].fill_(0)
            bufs["row_generations"][0] = 12
            bufs["diffusion_state_rows"].fill_(0)
            bufs["diffusion_state_rows"][1, 0] = 2
            bufs["diffusion_sampling_seed"].fill_(0)
            bufs["diffusion_sampling_seed"][0] = 1234
            bufs["image_width"].fill_(64)
            bufs["image_height"].fill_(32)
            bufs["diffusion_step_count"].fill_(2)
            bufs["guidance_scale"].fill_(6.0)
            bufs["vision_feature_slot"].fill_(-1)
            bufs["diffusion_token_ids"].zero_()
            bufs["diffusion_token_ids"][: len(t2i_ids)].copy_(torch.tensor(t2i_ids, dtype=torch.int32, device=device))
            bufs["diffusion_query_lengths"].fill_(len(t2i_ids))
            bufs["diffusion_positions"].zero_()
            bufs["diffusion_positions"][: len(t2i_ids)].copy_(
                torch.arange(len(t2i_ids), dtype=torch.int32, device=device).unsqueeze(1).expand(-1, 3)
            )
            bufs["diffusion_vision_token_indices"].fill_(-1)
            bufs["frame_index"].fill_(seq % 2)
            bufs["submission_sequence"].fill_(seq)
            prepared.graphs["encode_b1_t64"].replay()
            torch.cuda.synchronize(device)

            assert int(bufs["completion_records"][seq % 2, 1, 5].item()) == 1
            assert int(bufs["completion_records"][seq % 2, 1, 6].item()) == 0
            expected_t2i_cond = len(prefix_ids) + len(t2i_ids) + len(suffix_ids)
            expected_t2i_uncond = len(prefix_ids) + len(empty_neg_ids) + len(suffix_ids)
            assert int(diff_arena.slot_view(2, "text_length").item()) == expected_t2i_cond
            assert int(diff_arena.slot_view(2, "cond_mrope_offset").item()) == expected_t2i_cond
            assert int(diff_arena.slot_view(2, "uncond_text_length").item()) == expected_t2i_uncond
            assert int(diff_arena.slot_view(2, "uncond_mrope_offset").item()) == expected_t2i_uncond

            for step_idx in range(2):
                seq += 1
                bufs["frame_index"].fill_(seq % 2)
                bufs["submission_sequence"].fill_(seq)
                bufs["diffusion_step_index"].fill_(step_idx)
                prepared.graphs["denoise_b1_p32"].replay()
            torch.cuda.synchronize(device)
            latents_t2i = diff_arena.slot_view(2, "latents").clone()
            assert torch.isfinite(latents_t2i).all()
            assert (latents_t2i - latents_a).abs().max().item() > 1e-3

            # 3. Device-side vision ownership failure (mismatched generation) marks ERROR (status=3, error_code=1)
            # without overwriting diff_arena row 1.
            row1_before = diff_arena.backing[1].clone()
            seq += 1
            bufs["row_slot_ids"][0] = 0
            bufs["row_generations"][0] = 999  # Does not match vision_state.generation[0] == 11.
            bufs["diffusion_state_rows"][0, 0] = 1
            bufs["vision_feature_slot"].fill_(0)
            bufs["frame_index"].fill_(seq % 2)
            bufs["submission_sequence"].fill_(seq)
            prepared.graphs["encode_b1_t64"].replay()
            torch.cuda.synchronize(device)
            assert int(bufs["completion_records"][seq % 2, 0, 5].item()) == 3
            assert int(bufs["completion_records"][seq % 2, 0, 6].item()) == 1
            assert torch.equal(diff_arena.backing[1], row1_before)
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for on-device uncond derivation test")
def test_cosmos3_super_on_device_uncond_derivation_matches_eager_qwen3vl(tmp_path: Path):
    torch.manual_seed(51)
    device = torch.device("cuda:0")
    frontend_dir = tmp_path / "frontend"
    tok, image_token_id, _ = _build_synthetic_cosmos3_super_frontend(frontend_dir, vocab_size=512)
    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(frontend_dir)
    empty_neg_body_ids = extract_cosmos3_empty_prompt_body_ids(frontend_dir)
    vision_end_id = extract_cosmos3_vision_end_id(frontend_dir, vocab_size=512)
    empty_turn_tail_ids = extract_cosmos3_empty_turn_tail_ids(frontend_dir)

    transformer = _tiny_cosmos3_transformer(dtype=torch.bfloat16, vocab_size=512, num_hidden_layers=4, head_dim=64)
    vae = _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16)
    vision_encoder = _tiny_vision_encoder(dtype=torch.bfloat16, out_hidden_size=128)

    max_text_tokens = 128
    params = Cosmos3SuperParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=128,
        steps=4,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=max_text_tokens,
        quantization="bf16",
    )
    config = PreparationConfig(parameters=params, context=128, device=0, dtype=torch.bfloat16, retain_graphs=True)
    prepared = prepare_from_modules(
        transformer=transformer,
        vae=vae,
        vision_encoder=vision_encoder,
        frontend_dir=frontend_dir,
        config=config,
        text_buckets=(128,),
        patch_capacities=(256,),
        features_per_request=256,
    )
    try:
        from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateArena

        bufs = prepared.buffers
        diff_arena = next(r for r in prepared.resources if isinstance(r, DiffusionStateArena))
        vision_state = next(r for r in prepared.resources if isinstance(r, VisionState))
        encode_stage = next(r for r in prepared.resources if isinstance(r, Cosmos3TextPrefixEncoder))
        forwards = next(
            r for r in prepared.resources if isinstance(r, dict) and "encode_b1_t128" in r
        )
        encode_fwd: _SuperDiffusionEncodeForward = forwards["encode_b1_t128"]

        def build_multi_image_body(
            image_grids: list[tuple[int, int]],
            prompt_text: str,
        ) -> tuple[list[int], list[list[int]], list[int], int]:
            # Matches Qwen3-VL chat template for N images followed by prompt_text.
            user_head = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
            vis_start = tok.encode("<|vision_start|>", add_special_tokens=False).ids
            vis_end = tok.encode("<|vision_end|>", add_special_tokens=False).ids
            prompt_toks = tok.encode(prompt_text, add_special_tokens=False).ids if prompt_text else []
            turn_tail = list(empty_turn_tail_ids)

            tokens: list[int] = []
            positions: list[list[int]] = []
            vis_indices: list[int] = []
            cursor = 0
            feat_cursor = 0

            for tok_id in user_head:
                tokens.append(tok_id)
                positions.append([cursor, cursor, cursor])
                vis_indices.append(-1)
                cursor += 1

            for grid_h, grid_w in image_grids:
                for tok_id in vis_start:
                    tokens.append(tok_id)
                    positions.append([cursor, cursor, cursor])
                    vis_indices.append(-1)
                    cursor += 1
                for h in range(grid_h):
                    for w in range(grid_w):
                        tokens.append(image_token_id)
                        positions.append([cursor, cursor + h, cursor + w])
                        vis_indices.append(feat_cursor)
                        feat_cursor += 1
                cursor += max(grid_h, grid_w)
                for tok_id in vis_end:
                    tokens.append(tok_id)
                    positions.append([cursor, cursor, cursor])
                    vis_indices.append(-1)
                    cursor += 1

            for tok_id in [*prompt_toks, *turn_tail]:
                tokens.append(tok_id)
                positions.append([cursor, cursor, cursor])
                vis_indices.append(-1)
                cursor += 1

            return tokens, positions, vis_indices, cursor

        with torch.no_grad():
            # Seed synthetic visual features for up to 28 features (4x4 + 3x4).
            total_feats = 28
            vision_state.arena[0, :total_feats].copy_(
                torch.randn((total_feats, vision_state.arena.shape[2]), dtype=torch.bfloat16, device=device)
            )
            vision_state.generation[0] = 7
            vision_state.count[0] = total_feats

            # Verify exact bitwise parity for both 1-image (4x4) and 2-image (4x4 + 3x4) edit prompts.
            for case_idx, grids in enumerate(([(4, 4)], [(4, 4), (3, 4)]), start=1):
                cond_ids, cond_pos, cond_vis, _ = build_multi_image_body(grids, "a red fox jumps over snow")
                ref_uncond_ids, ref_uncond_pos, ref_uncond_vis, ref_uncond_next = build_multi_image_body(grids, "")
                assert len(cond_ids) <= max_text_tokens

                cond_ids_t = torch.zeros((max_text_tokens,), dtype=torch.int64, device=device)
                cond_ids_t[: len(cond_ids)] = torch.tensor(cond_ids, dtype=torch.int64, device=device)
                cond_len_t = torch.tensor([len(cond_ids)], dtype=torch.int32, device=device)
                cond_pos_t = torch.zeros((max_text_tokens, 3), dtype=torch.int32, device=device)
                cond_pos_t[: len(cond_pos)] = torch.tensor(cond_pos, dtype=torch.int32, device=device)
                cond_vis_t = torch.full((max_text_tokens,), -1, dtype=torch.int32, device=device)
                cond_vis_t[: len(cond_vis)] = torch.tensor(cond_vis, dtype=torch.int32, device=device)

                # 1. Exact token-for-token, 3-D-mRoPE-for-3-D-mRoPE, and vis-index check on _derive_uncond_inputs.
                u_ids, u_len, u_pos, u_vis = encode_fwd._derive_uncond_inputs(
                    cond_ids_t,
                    cond_len_t,
                    cond_pos_t,
                    cond_vis_t,
                    torch.tensor([True], dtype=torch.bool, device=device),
                )
                expected_u_len = len(ref_uncond_ids)
                assert int(u_len.item()) == expected_u_len
                assert u_ids[:expected_u_len].cpu().tolist() == ref_uncond_ids
                assert u_pos[:expected_u_len].cpu().tolist() == ref_uncond_pos
                assert u_vis[:expected_u_len].cpu().tolist() == ref_uncond_vis
                assert (u_ids[expected_u_len:] == 0).all()
                assert (u_pos[expected_u_len:] == 0).all()
                assert (u_vis[expected_u_len:] == -1).all()

                # 2. Exact bitwise parity of encoded uncond_prompt_embeds + uncond_mrope_offset via CUDA graph replay.
                bufs["live_rows"].fill_(1)
                bufs["row_slot_ids"].fill_(-1)
                bufs["row_slot_ids"][0] = 0
                bufs["row_generations"].fill_(0)
                bufs["row_generations"][0] = 7
                bufs["diffusion_state_rows"].fill_(0)
                bufs["diffusion_state_rows"][0, 0] = 1
                bufs["vision_feature_slot"].fill_(0)
                bufs["diffusion_token_ids"].copy_(cond_ids_t.to(torch.int32))
                bufs["diffusion_query_lengths"].fill_(len(cond_ids))
                bufs["diffusion_positions"].copy_(cond_pos_t)
                bufs["diffusion_vision_token_indices"].copy_(cond_vis_t)
                bufs["frame_index"].fill_(case_idx % 2)
                bufs["submission_sequence"].fill_(case_idx)
                prepared.graphs["encode_b1_t128"].replay()
                torch.cuda.synchronize(device)

                assert int(bufs["completion_records"][case_idx % 2, 0, 5].item()) == 1
                assert int(bufs["completion_records"][case_idx % 2, 0, 6].item()) == 0

                ref_u_ids_pad = torch.zeros((1, max_text_tokens), dtype=torch.int64, device=device)
                ref_u_ids_pad[0, :expected_u_len] = torch.tensor(ref_uncond_ids, dtype=torch.int64, device=device)
                ref_u_pos_pad = torch.zeros((1, max_text_tokens, 3), dtype=torch.int32, device=device)
                ref_u_pos_pad[0, :expected_u_len] = torch.tensor(ref_uncond_pos, dtype=torch.int32, device=device)
                ref_u_vis_pad = torch.full((1, max_text_tokens), -1, dtype=torch.int32, device=device)
                ref_u_vis_pad[0, :expected_u_len] = torch.tensor(ref_uncond_vis, dtype=torch.int32, device=device)
                ref_u_len_t = torch.tensor([expected_u_len], dtype=torch.int32, device=device)
                ref_uncond_kv, ref_uncond_offset = encode_stage(
                    ref_u_ids_pad,
                    text_length=ref_u_len_t,
                    positions=ref_u_pos_pad,
                    vision_token_indices=ref_u_vis_pad,
                    vision_state=vision_state,
                    deepstack_layers=3,
                    return_mrope_offset=True,
                )
                expected_eff_u = min(len(prefix_ids) + expected_u_len + len(suffix_ids), max_text_tokens)
                expected_mrope_u = len(prefix_ids) + ref_uncond_next + len(suffix_ids)
                assert int(ref_uncond_offset.item()) == expected_mrope_u
                assert int(diff_arena.slot_view(1, "uncond_text_length").item()) == expected_eff_u
                assert int(diff_arena.slot_view(1, "uncond_mrope_offset").item()) == expected_mrope_u
                actual_uncond_kv = diff_arena.slot_view(1, "uncond_prompt_embeds")[..., :expected_eff_u, :]
                assert torch.equal(actual_uncond_kv, ref_uncond_kv[..., :expected_eff_u, :])

            # 3. Verify T2I (vision_feature_slot = -1) derives exact empty_neg_body_ids + bitwise identical prefix KV.
            t2i_ids = tok.encode("<|im_start|>user\na red fox<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
            t2i_ids_t = torch.zeros((max_text_tokens,), dtype=torch.int64, device=device)
            t2i_ids_t[: len(t2i_ids)] = torch.tensor(t2i_ids, dtype=torch.int64, device=device)
            t2i_pos_t = torch.arange(max_text_tokens, dtype=torch.int32, device=device).unsqueeze(1).expand(-1, 3)
            t2i_vis_t = torch.full((max_text_tokens,), -1, dtype=torch.int32, device=device)
            u_t2i_ids, u_t2i_len, u_t2i_pos, u_t2i_vis = encode_fwd._derive_uncond_inputs(
                t2i_ids_t,
                torch.tensor([len(t2i_ids)], dtype=torch.int32, device=device),
                t2i_pos_t,
                t2i_vis_t,
                torch.tensor([False], dtype=torch.bool, device=device),
            )
            assert int(u_t2i_len.item()) == len(empty_neg_body_ids)
            assert u_t2i_ids[: len(empty_neg_body_ids)].cpu().tolist() == list(empty_neg_body_ids)
            assert u_t2i_pos[: len(empty_neg_body_ids)].cpu().tolist() == [[i, i, i] for i in range(len(empty_neg_body_ids))]
            assert (u_t2i_vis == -1).all()

            bufs["vision_feature_slot"].fill_(-1)
            bufs["diffusion_token_ids"].copy_(t2i_ids_t.to(torch.int32))
            bufs["diffusion_query_lengths"].fill_(len(t2i_ids))
            bufs["diffusion_positions"].copy_(t2i_pos_t)
            bufs["diffusion_vision_token_indices"].fill_(-1)
            bufs["frame_index"].fill_(1)
            bufs["submission_sequence"].fill_(3)
            prepared.graphs["encode_b1_t128"].replay()
            torch.cuda.synchronize(device)

            ref_empty_ids = torch.zeros((1, max_text_tokens), dtype=torch.int64, device=device)
            ref_empty_ids[0, : len(empty_neg_body_ids)] = torch.tensor(empty_neg_body_ids, dtype=torch.int64, device=device)
            ref_empty_len = torch.tensor([len(empty_neg_body_ids)], dtype=torch.int32, device=device)
            ref_empty_kv, ref_empty_offset = encode_stage(
                ref_empty_ids,
                text_length=ref_empty_len,
                positions=t2i_pos_t.unsqueeze(0),
                vision_token_indices=t2i_vis_t.unsqueeze(0),
                vision_state=vision_state,
                deepstack_layers=3,
                return_mrope_offset=True,
            )
            expected_empty_eff = len(prefix_ids) + len(empty_neg_body_ids) + len(suffix_ids)
            assert int(ref_empty_offset.item()) == expected_empty_eff
            assert int(diff_arena.slot_view(1, "uncond_text_length").item()) == expected_empty_eff
            assert int(diff_arena.slot_view(1, "uncond_mrope_offset").item()) == expected_empty_eff
            assert torch.equal(
                diff_arena.slot_view(1, "uncond_prompt_embeds")[..., :expected_empty_eff, :],
                ref_empty_kv[..., :expected_empty_eff, :],
            )
            assert vision_end_id == tok.token_to_id("<|vision_end|>")
    finally:
        prepared.close()


_E2E_SUPER_EXPORT_HELPER = r'''
import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.cosmos3_super.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import (
    SYSTEM_PROMPT_IMAGE,
    Cosmos3SuperParameters,
)

CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role != 'system' -%}"
    "{{- '<|im_start|>' + message.role + '\\n' }}"
    "{%- if message.content is string -%}"
    "{{- message.content }}"
    "{%- else -%}"
    "{%- for content in message.content -%}"
    "{%- if content.type == 'image' or 'image' in content or 'image_url' in content -%}"
    "<|vision_start|><|image_pad|><|vision_end|>"
    "{%- elif 'text' in content -%}"
    "{{- content.text }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)


def build_frontend(root: Path) -> Tokenizer:
    root.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        SYSTEM_PROMPT_IMAGE,
        "system\nuser\nassistant\n",
        "a red fox jumps over snow blurry ugly describe this picture",
    ]
    special_tokens = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=510,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=special_tokens,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.add_tokens(["<tool_call>", "</tool_call>"])
    tok.save(str(root / "tokenizer.json"))
    image_token_id = tok.token_to_id("<|image_pad|>")
    video_token_id = tok.token_to_id("<|video_pad|>")
    im_end_id = tok.token_to_id("<|im_end|>")
    eos_text_id = tok.token_to_id("<|endoftext|>")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "additional_special_tokens": special_tokens[1:],
                "clean_up_tokenization_spaces": False,
            }
        ),
        encoding="utf-8",
    )
    (root / "chat_template.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE}), encoding="utf-8")
    (root / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [im_end_id, eos_text_id]}), encoding="utf-8"
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "cosmos3_omni",
                "image_token_id": image_token_id,
                "video_token_id": video_token_id,
                "vision_config": {
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "in_channels": 3,
                    "num_position_embeddings": 2304,
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "size": {"longest_edge": 16777216, "shortest_edge": 65536},
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "processor_class": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
            }
        ),
        encoding="utf-8",
    )
    return tok


def replay_cfg_diffusion(
    prepared,
    *,
    encode_graph: str,
    denoise_graph: str,
    decode_graph: str,
    slot: int,
    state_row: int,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    prompt_tokens: list[int],
    start_seq: int,
) -> np.ndarray:
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    seq = start_seq

    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = slot
    bufs["row_generations"].fill_(0)
    bufs["row_generations"][0] = 1
    bufs["diffusion_state_rows"].fill_(0)
    bufs["diffusion_state_rows"][slot, 0] = state_row
    bufs["diffusion_sampling_seed"].fill_(0)
    bufs["diffusion_sampling_seed"][0] = seed
    bufs["image_width"].fill_(width)
    bufs["image_height"].fill_(height)
    bufs["diffusion_step_count"].fill_(steps)
    bufs["guidance_scale"].fill_(guidance_scale)

    bufs["diffusion_token_ids"].zero_()
    bufs["diffusion_token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=device)
    )
    bufs["diffusion_query_lengths"].fill_(len(prompt_tokens))
    bufs["diffusion_positions"].zero_()
    if prompt_tokens:
        bufs["diffusion_positions"][: len(prompt_tokens)].copy_(
            torch.arange(len(prompt_tokens), dtype=torch.int32, device=device).unsqueeze(1).expand(-1, 3)
        )
    bufs["diffusion_vision_token_indices"].fill_(-1)
    bufs["vision_feature_slot"].fill_(-1)

    bufs["frame_index"].fill_(seq % 2)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[encode_graph].replay()

    for step_idx in range(steps):
        seq += 1
        bufs["frame_index"].fill_(seq % 2)
        bufs["submission_sequence"].fill_(seq)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs[denoise_graph].replay()

    seq += 1
    bufs["frame_index"].fill_(seq % 2)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[decode_graph].replay()
    torch.cuda.synchronize(device)

    out_name = prepared.signatures[decode_graph].output_bindings[0].buffer_name
    return bufs[out_name][0].cpu().numpy().copy()


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_text = "a red fox"

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    frontend_dir = out_dir / "frontend"
    tok = build_frontend(frontend_dir)
    prompt_ids = tok.encode(f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids

    torch.manual_seed(53)
    dtype = torch.bfloat16
    transformer = Cosmos3OmniTransformer(
        attention_bias=False,
        attention_dropout=0.0,
        base_fps=24,
        enable_fps_modulation=True,
        head_dim=64,
        hidden_size=128,
        intermediate_size=256,
        latent_channel=4,
        latent_patch_size=2,
        num_attention_heads=4,
        num_embodiment_domains=4,
        num_hidden_layers=4,
        num_key_value_heads=2,
        patch_latent_dim=16,
        rms_norm_eps=1e-6,
        rope_axes_dim=[12, 10, 10],
        rope_scaling={"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
        rope_theta=5000000.0,
        sound_dim=None,
        sound_gen=False,
        action_dim=None,
        action_gen=False,
        timestep_scale=0.001,
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        vocab_size=512,
    ).eval()
    orig_inv_freq = transformer.rotary_emb.inv_freq.clone()
    transformer.to(dtype=dtype)
    transformer.time_embedder.to(dtype=torch.float32)
    transformer.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)

    vae = AutoencoderKLWan(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=4,
        dim_mult=[1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[True],
        dropout=0.0,
        latents_mean=[-0.2, 0.1, -0.15, 0.25],
        latents_std=[0.8, 1.1, 0.9, 1.2],
        is_residual=True,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_temporal=2,
        scale_factor_spatial=4,
    ).eval()
    vae.to(dtype=dtype)

    vcfg = Qwen3VLVisionConfig(
        deepstack_visual_indexes=[0, 1, 2],
        depth=4,
        hidden_act="gelu_pytorch_tanh",
        hidden_size=64,
        in_channels=3,
        intermediate_size=128,
        num_heads=4,
        num_position_embeddings=2304,
        out_hidden_size=128,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    vision_encoder = Qwen3VLVisionModel(vcfg).eval()
    orig_v_inv = vision_encoder.rotary_pos_emb.inv_freq.clone()
    vision_encoder.to(dtype=dtype)
    vision_encoder.rotary_pos_emb.register_buffer("inv_freq", orig_v_inv, persistent=False)
    vision_encoder.rotary_pos_emb.register_buffer("original_inv_freq", orig_v_inv.clone(), persistent=False)

    params = Cosmos3SuperParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=256,
        steps=35,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=128,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=256, device=0, dtype=dtype, retain_graphs=True)

    core_dir = out_dir / "core"
    cache_dir = out_dir / "core_cache"
    staging_dir = out_dir / "staging"

    with ModuleImages() as images, export_options(cache_dir):
        torch.cuda.set_device(0)
        storage = CoreStorage(world=1)
        with storage:
            prepared = prepare_from_modules(
                transformer=transformer,
                vae=vae,
                vision_encoder=vision_encoder,
                frontend_dir=frontend_dir,
                config=config,
                core_storage=storage,
                text_buckets=(32, 64, 128),
                patch_capacities=(256, 1024),
                features_per_request=256,
            )
        with prepared:
            encode_name = "encode_b1_t32" if len(prompt_ids) <= 32 else "encode_b1_t64"
            ref_cfg_g75 = replay_cfg_diffusion(
                prepared,
                encode_graph=encode_name,
                denoise_graph="denoise_b1_p32",
                decode_graph="decode_b1_64x32",
                slot=0,
                state_row=1,
                seed=777,
                width=64,
                height=32,
                steps=3,
                guidance_scale=7.5,
                prompt_tokens=prompt_ids,
                start_seq=1,
            )
            ref_cfg_g60 = replay_cfg_diffusion(
                prepared,
                encode_graph=encode_name,
                denoise_graph="denoise_b1_p32",
                decode_graph="decode_b1_64x32",
                slot=1,
                state_row=2,
                seed=777,
                width=64,
                height=32,
                steps=4,
                guidance_scale=6.0,
                prompt_tokens=prompt_ids,
                start_seq=20,
            )
            prepared.buffers["diffusion_state_pool"].zero_()
            prepared.buffers["completion_records"].zero_()
            for name, buf in prepared.buffers.items():
                if name.startswith("rgb_output_"):
                    buf.zero_()
            torch.cuda.synchronize()
            np.save(out_dir / "ref_cfg_g75.npy", ref_cfg_g75)
            np.save(out_dir / "ref_cfg_g60.npy", ref_cfg_g60)
            export_core(
                prepared,
                images,
                storage,
                core_dir,
                options={},
                publisher=pub,
                staging=staging_dir,
            )

    meta = {
        "core_dir": str(core_dir),
        "publisher_json": str(pub_file),
        "fingerprint": fingerprint,
        "prompt": prompt_text,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_request(url: str, payload: dict | None = None, *, timeout: float = 30.0) -> tuple[int, dict[str, str], bytes]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _wait_for_server(base_url: str, proc: subprocess.Popen, *, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise AssertionError(
                f"flare run exited prematurely with code {proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
        try:
            status, _, body = _http_request(f"{base_url}/v1/models", timeout=2.0)
            if status == 200:
                return json.loads(body.decode("utf-8"))
            last_err = f"HTTP {status}: {body.decode('utf-8', errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.25)
    raise AssertionError(f"flare run did not become ready within {timeout}s; last error: {last_err}")


def _decode_b64_image(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _encode_test_png_data_url(width: int = 256, height: int = 256) -> str:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
def test_cosmos3_super_mxfp8_e2e_export_and_inspect(tmp_path: Path):
    helper_path = tmp_path / "export_cosmos3_super.py"
    helper_path.write_text(_E2E_SUPER_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "cosmos3_super_mxfp8"

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=240,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"Cosmos3-Super MXFP8 export helper failed (exit {export_proc.returncode})\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
    )

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"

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
    inspect_json = json.loads(inspect_proc.stdout)
    assert isinstance(inspect_json, dict) and inspect_json

    weights_dir = core_dir / "weights"
    assert weights_dir.is_dir(), f"exported core missing weights/ directory: {list(core_dir.iterdir())}"
    weight_files = sorted(weights_dir.rglob("*.safetensors"))
    assert weight_files, f"exported core has no safetensors payloads under {weights_dir}"
    weight_bytes = sum(path.stat().st_size for path in weight_files)

    initial_state_files = sorted(core_dir.glob("deployments/*/rank-0/initial-state.safetensors"))
    assert len(initial_state_files) == 1, f"expected one rank-0 initial-state.safetensors, found {initial_state_files}"
    initial_state_bytes = initial_state_files[0].stat().st_size

    assert weight_bytes > 1_000_000, f"unexpectedly small weights/ payload: {weight_bytes} B"
    assert weight_bytes > initial_state_bytes * 5, (
        f"model weights leaked into initial-state.safetensors: "
        f"weights={weight_bytes} B, initial_state={initial_state_bytes} B"
    )
    assert initial_state_bytes < 512 * 1024, (
        f"initial-state.safetensors too large ({initial_state_bytes} B); "
        f"expected tiny residual constants/zeros only (weights={weight_bytes} B)"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
@pytest.mark.skipif(
    not os.environ.get("FLARE_RUN_OMNI_SERVE_TEST"),
    reason="set FLARE_RUN_OMNI_SERVE_TEST=1 to run native flare serve integration test",
)
def test_cosmos3_super_mxfp8_native_flare_serve(tmp_path: Path):
    helper_path = tmp_path / "export_cosmos3_super.py"
    helper_path.write_text(_E2E_SUPER_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "cosmos3_super_mxfp8"

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=240,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"Cosmos3-Super MXFP8 export helper failed (exit {export_proc.returncode})\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
    )

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]
    prompt = meta["prompt"]
    ref_cfg_g75 = np.load(work_dir / "ref_cfg_g75.npy")
    ref_cfg_g60 = np.load(work_dir / "ref_cfg_g60.npy")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_proc = subprocess.Popen(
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
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ),
    )

    try:
        models_payload = _wait_for_server(base_url, server_proc, timeout=60.0)
        assert models_payload["data"]
        card = models_payload["data"][0]
        assert card["id"] == "Cosmos3-Super"
        flare_meta = card["flare"]
        assert set(flare_meta["input_modalities"]) == {"text", "image"}
        assert set(flare_meta["output_modalities"]) == {"text", "image"}
        assert flare_meta["resolutions"] == ["64x32", "32x64"]
        assert flare_meta["default_resolution"] == "64x32"
        assert "negative_prompt" not in flare_meta
        assert flare_meta["image_editing"] is True
        assert flare_meta["steps"] == {"default": DEFAULT_STEPS, "min": MIN_STEPS, "max": MAX_STEPS}
        assert flare_meta["core_parameters"] == [
            {
                "name": "guidance_scale",
                "default": DEFAULT_GUIDANCE_SCALE,
                "range": {"min": MIN_GUIDANCE_SCALE, "max": MAX_GUIDANCE_SCALE},
            }
        ]

        # 1. Text-only chat completion.
        status, _, body = _http_request(
            f"{base_url}/v1/chat/completions",
            {
                "model": "Cosmos3-Super",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert status == 200, f"text chat completion failed ({status}): {body.decode('utf-8', errors='replace')}"
        text_resp = json.loads(body.decode("utf-8"))
        assert text_resp["choices"]

        # 2. Multimodal chat completion WITH a PNG image_url (vision_p256 + 3D mRoPE + deepstack + rope_delta decode).
        png_data_url = _encode_test_png_data_url(256, 256)
        status, _, body = _http_request(
            f"{base_url}/v1/chat/completions",
            {
                "model": "Cosmos3-Super",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_data_url}},
                            {"type": "text", "text": "describe this picture"},
                        ],
                    }
                ],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert status == 200, f"vision chat completion failed ({status}): {body.decode('utf-8', errors='replace')}"
        vis_resp = json.loads(body.decode("utf-8"))
        assert vis_resp["choices"]
        assert vis_resp["usage"]["prompt_tokens"] >= 64

        # 3. CFG image generation with guidance_scale=7.5 + variable steps matches captured reference.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "guidance_scale": 7.5,
                "num_inference_steps": 3,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"CFG image generation failed ({status}): {body.decode('utf-8', errors='replace')}"
        cfg_resp = json.loads(body.decode("utf-8"))
        img_g75 = _decode_b64_image(cfg_resp["data"][0]["b64_json"])
        assert np.array_equal(img_g75, ref_cfg_g75)

        # 4. Default guidance_scale=6.0 matches captured reference, empty negative_prompt="" is accepted,
        # and nonempty negative_prompt returns HTTP 400 unsupported_feature.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "guidance_scale": 6.0,
                "num_inference_steps": 4,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"default CFG image generation failed ({status}): {body.decode('utf-8', errors='replace')}"
        omitted_img = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert np.array_equal(omitted_img, ref_cfg_g60)

        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "negative_prompt": "",
                "guidance_scale": 6.0,
                "num_inference_steps": 4,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"empty-string negative image generation failed ({status}): {body.decode('utf-8', errors='replace')}"
        explicit_empty_img = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert np.array_equal(explicit_empty_img, omitted_img)

        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "negative_prompt": "blurry",
                "guidance_scale": 6.0,
                "num_inference_steps": 4,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 400, f"expected HTTP 400 for nonempty negative_prompt, got {status}: {body.decode('utf-8', errors='replace')}"
        neg_err = json.loads(body.decode("utf-8"))
        assert neg_err["error"]["code"] == "unsupported_feature"

        # 5. Changing guidance_scale (7.5 vs 1.0) changes the rendered image via on-device 2-pass CFG.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "guidance_scale": 1.0,
                "num_inference_steps": 3,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"guidance_scale=1.0 generation failed ({status}): {body.decode('utf-8', errors='replace')}"
        img_g1 = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert not np.array_equal(img_g1, img_g75)

        # 6. Native POST /v1/images/edits (JSON data-URI + multipart/form-data) reusing Qwen3-VL ViT + CFG.
        def _png_bytes(fill_rgb: tuple[int, int, int], width: int = 256, height: int = 256) -> bytes:
            arr = np.empty((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = fill_rgb[0]
            arr[:, :, 1] = fill_rgb[1]
            arr[:, :, 2] = fill_rgb[2]
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
            return buf.getvalue()

        png_a = _png_bytes((220, 40, 60), 256, 256)
        png_b = _png_bytes((30, 90, 230), 256, 256)
        data_url_a = "data:image/png;base64," + base64.b64encode(png_a).decode("ascii")
        data_url_b = "data:image/png;base64," + base64.b64encode(png_b).decode("ascii")

        status, _, body = _http_request(
            f"{base_url}/v1/images/edits",
            {
                "prompt": prompt,
                "image": data_url_a,
                "guidance_scale": 6.0,
                "num_inference_steps": 4,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"JSON /v1/images/edits failed ({status}): {body.decode('utf-8', errors='replace')}"
        edit_a = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert edit_a.shape == (32, 64, 3)
        assert not np.array_equal(edit_a, omitted_img)

        status, _, body = _http_request(
            f"{base_url}/v1/images/edits",
            {
                "prompt": prompt,
                "image": data_url_b,
                "guidance_scale": 6.0,
                "num_inference_steps": 4,
                "size": "64x32",
                "output_format": "png",
                "seed": 777,
            },
        )
        assert status == 200, f"second JSON /v1/images/edits failed ({status}): {body.decode('utf-8', errors='replace')}"
        edit_b = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert edit_b.shape == (32, 64, 3)
        assert not np.array_equal(edit_a, edit_b)

        # Multipart/form-data upload matching OpenAI SDK / curl -F produces identical result to JSON upload.
        boundary = "----Cosmos3SuperEditBoundary"
        mp_parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{prompt}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"guidance_scale\"\r\n\r\n6.0\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"num_inference_steps\"\r\n\r\n4\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n64x32\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"output_format\"\r\n\r\npng\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"seed\"\r\n\r\n777\r\n".encode(),
            (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"image\"; filename=\"input.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n"
            ).encode()
            + png_a
            + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        mp_req = urllib.request.Request(
            f"{base_url}/v1/images/edits",
            data=b"".join(mp_parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(mp_req, timeout=60.0) as mp_resp:
            assert mp_resp.status == 200
            mp_payload = json.loads(mp_resp.read().decode("utf-8"))
        edit_a_mp = _decode_b64_image(mp_payload["data"][0]["b64_json"])
        assert np.array_equal(edit_a_mp, edit_a)

        # Subsequent VLM chat completion verifies vision feature slots were cleanly released after image edits.
        status, _, body = _http_request(
            f"{base_url}/v1/chat/completions",
            {
                "model": "Cosmos3-Super",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url_a}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert status == 200, f"post-edit vision chat failed ({status}): {body.decode('utf-8', errors='replace')}"
    finally:
        if server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)
        stdout, stderr = server_proc.communicate(timeout=20)

    assert server_proc.returncode == 0, (
        f"flare run did not exit cleanly on SIGTERM (code {server_proc.returncode})\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
