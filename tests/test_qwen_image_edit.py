# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Qwen-Image-Edit-2509 (`text+image -> image`): vision, text compaction, denoiser, graphs, and native serve."""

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

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import declared_views
from jinja2 import Environment
import numpy as np
from PIL import Image
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import (
    PreparationConfig,
    extract_qwen_edit_token_templates,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
    Qwen25VLVisionGraphRunner,
    QwenEditDecoder,
    QwenEditDenoiser,
    QwenEditTextEncoder,
    QwenEditVisionEncoder,
    pack_qwen_latents,
    unpack_qwen_latents,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import (
    DEFAULT_STEPS,
    DEFAULT_TRUE_CFG_SCALE,
    QWEN_IMAGE_EDIT_CHAT_TEMPLATE,
    QWEN_IMAGE_EDIT_SYSTEM_PROMPT,
    RECIPE,
    QwenImageEditParameters,
)

from tests._paths import find_flare_bin

FLARE_BIN = find_flare_bin()

_SYNTH_IMAGE_TOKEN_ID = 200
_SYNTH_VIDEO_TOKEN_ID = 201
_SYNTH_VISION_START_ID = 202
_SYNTH_VISION_END_ID = 203
_SYNTH_IM_START_ID = 204
_SYNTH_IM_END_ID = 205
_SYNTH_BOS_ID = 1
_SYNTH_EOS_ID = 205


def _build_synthetic_processor_dir(root: Path) -> Path:
    """Create minimal Qwen2.5-VL processor + config files accepted by Helios and Qwen-Image-Edit."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0, "<|endoftext|>": 1}
    words = [
        "system", "user", "assistant", "\n", "Picture", "1", "2", "3", ":", " ",
        "Describe", "key", "features", "edit", "blue", "bird", "sky", "make", "red",
        "the", "of", "input", "image", "a", "new",
    ]
    next_id = 2
    for w in words:
        if w not in vocab:
            vocab[w] = next_id
            next_id += 1
    for i in range(next_id, 200):
        vocab[f"tok_{i}"] = i
    vocab["<|image_pad|>"] = _SYNTH_IMAGE_TOKEN_ID
    vocab["<|video_pad|>"] = _SYNTH_VIDEO_TOKEN_ID
    vocab["<|vision_start|>"] = _SYNTH_VISION_START_ID
    vocab["<|vision_end|>"] = _SYNTH_VISION_END_ID
    vocab["<|im_start|>"] = _SYNTH_IM_START_ID
    vocab["<|im_end|>"] = _SYNTH_IM_END_ID
    for i in range(206, 256):
        vocab[f"extra_{i}"] = i

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r"\n|\s+", behavior="isolated")
    tok.add_special_tokens([
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ])
    tok.save(str(root / "tokenizer.json"))

    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "clean_up_tokenization_spaces": False,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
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
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "processor_class": "Qwen2VLProcessor",
                "patch_size": 14,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "do_resize": True,
                "do_rescale": True,
                "do_normalize": True,
                "do_convert_rgb": True,
                "resample": 3,
                "rescale_factor": 1.0 / 255.0,
            }
        ),
        encoding="utf-8",
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_vl",
                "vocab_size": 256,
                "image_token_id": _SYNTH_IMAGE_TOKEN_ID,
                "video_token_id": _SYNTH_VIDEO_TOKEN_ID,
                "vision_start_token_id": _SYNTH_VISION_START_ID,
                "vision_end_token_id": _SYNTH_VISION_END_ID,
                "vision_config": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "in_channels": 3,
                    "window_size": 112,
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_synthetic_modules(
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> tuple[Qwen2_5_VLForConditionalGeneration, QwenImageTransformer2DModel, AutoencoderKLQwenImage]:
    torch.manual_seed(seed)
    vl_cfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "rope_scaling": {"type": "default", "mrope_section": [2, 3, 3]},
            "layer_types": ["full_attention", "full_attention"],
            "bos_token_id": _SYNTH_BOS_ID,
            "eos_token_id": _SYNTH_EOS_ID,
        },
        vision_config={
            "depth": 4,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "window_size": 112,
            "fullatt_block_indexes": [1, 3],
        },
        image_token_id=_SYNTH_IMAGE_TOKEN_ID,
        video_token_id=_SYNTH_VIDEO_TOKEN_ID,
        vision_start_token_id=_SYNTH_VISION_START_ID,
        vision_end_token_id=_SYNTH_VISION_END_ID,
    )
    vl = Qwen2_5_VLForConditionalGeneration(vl_cfg).to(dtype=dtype).eval()
    dit = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=64,
        axes_dims_rope=(8, 12, 12),
    ).to(dtype=dtype).eval()
    vae = AutoencoderKLQwenImage(
        base_dim=16,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
    ).to(dtype=dtype).eval()
    return vl, dit, vae


def _make_qwen_patches_from_rgb(
    rgb_m11: torch.Tensor,
    *,
    patch_capacity: int,
    patch_size: int = 16,
    merge: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[3, H, W]` in `[-1, 1]` into Helios `ImageSettings::Qwen` patch tensors."""
    _, h, w = rgb_m11.shape
    gh = h // patch_size
    gw = w // patch_size
    n_patches = gh * gw
    assert n_patches <= patch_capacity

    pixels = torch.zeros((patch_capacity, 3 * 2 * patch_size * patch_size), dtype=torch.float32)
    pos_ids = torch.zeros((patch_capacity, 2), dtype=torch.int64)
    interp_idx = torch.zeros((patch_capacity, 4), dtype=torch.int64)
    interp_w = torch.zeros((patch_capacity, 4), dtype=torch.float32)
    interp_w[:n_patches, 0] = 1.0

    p = 0
    for by in range(gh // merge):
        for bx in range(gw // merge):
            for dy in range(merge):
                for dx in range(merge):
                    row = by * merge + dy
                    col = bx * merge + dx
                    pos_ids[p, 0] = row
                    pos_ids[p, 1] = col
                    patch = rgb_m11[
                        :, row * patch_size : (row + 1) * patch_size, col * patch_size : (col + 1) * patch_size
                    ]
                    patch_t2 = patch.unsqueeze(1).expand(3, 2, patch_size, patch_size).reshape(-1)
                    pixels[p] = patch_t2
                    p += 1
    return pixels, pos_ids, interp_idx, interp_w, torch.tensor([n_patches], dtype=torch.int32)


def test_recipe_registration_parameters_and_chat_template():
    assert "qwen-image-edit-2509" in aliases()
    resolved = resolve("qwen-image-edit-2509")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.repository == "Qwen/Qwen-Image-Edit-2509"
    assert RECIPE.parameters.steps == DEFAULT_STEPS
    assert RECIPE.parameters.max_concurrency == 2

    ctx = ParameterContext(world_size=1)
    RECIPE.parameters.validate(ctx)
    assert RECIPE.max_images == 3
    assert RECIPE.image_bytes == 64 << 20
    with pytest.raises(UsageError):
        QwenImageEditParameters(prompt_encoder="PROMPT_RAW_TEXT").validate(ctx)
    with pytest.raises(UsageError):
        QwenImageEditParameters(vision=VisionParameters(language_model_only=True)).validate(ctx)

    env = Environment()
    tmpl = env.from_string(QWEN_IMAGE_EDIT_CHAT_TEMPLATE)
    rendered_edit = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "text", "text": "Make the parrot blue."},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert rendered_edit == (
        f"<|im_start|>system\n{QWEN_IMAGE_EDIT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>"
        "Make the parrot blue.<|im_end|>\n<|im_start|>assistant\n"
    )

    rendered_t2i = tmpl.render(
        messages=[{"role": "user", "content": "A blue budgie on a branch."}],
        add_generation_prompt=True,
    )
    assert rendered_t2i == (
        f"<|im_start|>system\n{QWEN_IMAGE_EDIT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nA blue budgie on a branch.<|im_end|>\n<|im_start|>assistant\n"
    )


@torch.no_grad()
def test_qwen25_vl_vision_runner_matches_upstream():
    """Verify static-capacity windowed+fullatt Qwen25VLVisionGraphRunner matches transformers exactly."""
    vl, _, _ = _build_synthetic_modules(dtype=torch.float32, seed=7)
    visual = vl.model.visual

    # Use a 224x168 canvas -> 16x12 = 192 patches (2x2 merge -> 8x6 = 48 features, > 1 window of 8x8!).
    gh, gw = 16, 12
    n_patches = gh * gw
    patch_cap = 224
    patches = torch.randn(n_patches, 3 * 2 * 14 * 14, dtype=torch.float32)
    grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.int64)

    ref_out = visual(patches, grid_thw=grid_thw)
    if hasattr(ref_out, "pooler_output"):
        ref_out = ref_out.pooler_output
    elif isinstance(ref_out, tuple):
        ref_out = ref_out[0]

    pos_ids = torch.zeros((patch_cap, 2), dtype=torch.int64)
    p = 0
    for by in range(gh // 2):
        for bx in range(gw // 2):
            for dy in range(2):
                for dx in range(2):
                    pos_ids[p, 0] = by * 2 + dy
                    pos_ids[p, 1] = bx * 2 + dx
                    p += 1
    padded_patches = torch.zeros((patch_cap, 3 * 2 * 14 * 14), dtype=torch.float32)
    padded_patches[:n_patches] = patches

    runner = Qwen25VLVisionGraphRunner(visual, patch_capacity=patch_cap).eval()
    got = runner(padded_patches, pos_ids, torch.tensor([n_patches], dtype=torch.int32))
    assert got.shape == (patch_cap // 4, 64)
    assert torch.allclose(got[: n_patches // 4], ref_out, atol=1e-4, rtol=1e-4)
    assert (got[n_patches // 4 :] == 0).all()


@torch.no_grad()
def test_qwen_edit_vision_encoder_unpatch_and_aspect_buckets():
    """Verify QwenEditVisionEncoder unpatching recovers exact pixels and picks matching aspect bucket."""
    vl, _, vae = _build_synthetic_modules(dtype=torch.float32, seed=13)
    enc = QwenEditVisionEncoder(
        vl.model.visual,
        vae,
        patch_capacity=64,
        vae_canvases=((128, 128), (128, 64), (64, 128)),
        vit_canvases=((56, 56), (84, 56), (56, 84)),
        vit_patch_capacity=32,
        max_ref_tokens=64,
    ).eval()

    # Landscape 128x64 image (aspect 2.0) must match bucket 1 (128x64 -> packed grid 4x8, ViT grid 2x3).
    rgb_land = torch.linspace(-0.75, 0.75, 3 * 64 * 128, dtype=torch.float32).view(3, 64, 128)
    pix, pos, _, _, n_p = _make_qwen_patches_from_rgb(rgb_land, patch_capacity=64)
    canvas, act_h, act_w = enc._unpatch_to_canvas(pix, pos, n_p)
    assert int(act_h.item()) == 64 and int(act_w.item()) == 128
    assert torch.allclose(canvas[0, :, :64, :128], rgb_land, atol=1e-6)

    vit_feat, vit_grid, vae_lat, vae_grid = enc(pix, pos, n_p)
    assert vit_grid.tolist() == [2, 3]  # 56/28=2, 84/28=3.
    assert vae_grid.tolist() == [4, 8]  # 64/16=4, 128/16=8.
    assert vit_feat.shape == (8, 64)
    assert (vit_feat[6:] == 0).all()
    assert vae_lat.shape == (64, 64)
    assert (vae_lat[32:] == 0).all()

    # Exact identity-sampled VAE latents must match direct vae.encode(rgb_land).
    raw_mu = vae.encode(rgb_land.unsqueeze(0).unsqueeze(2)).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, 16, 1, 1, 1)
    ref_packed = pack_qwen_latents((raw_mu - mean) / std).squeeze(0)
    assert torch.allclose(vae_lat[:32], ref_packed, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_qwen_edit_text_encoder_compaction_mrope_and_upstream_parity(tmp_path: Path):
    """Verify QwenEditTextEncoder matches upstream Qwen2_5_VLTextModel with 3-D mRoPE & uncond derivation."""
    proc_dir = _build_synthetic_processor_dir(tmp_path / "proc")
    vl, _, _ = _build_synthetic_modules(dtype=torch.float32, seed=19)
    image_id, vend_id, drop_idx, empty_t2i_ids, tail_ids = extract_qwen_edit_token_templates(
        proc_dir, vocab_size=256
    )

    enc_len = 96
    max_vit = 24
    encoder = QwenEditTextEncoder(
        vl,
        drop_idx=drop_idx,
        encoder_seq_len=enc_len,
        max_vit_tokens=max_vit,
        image_token_id=image_id,
        vision_end_token_id=vend_id,
        empty_t2i_token_ids=empty_t2i_ids,
        empty_turn_tail_ids=tail_ids,
    ).eval()

    # Build a synthetic Helios edit sequence with 16 full-res `<|image_pad|>` tokens to compact down to 3x2=6 ViT tokens.
    prefix_tokens = list(empty_t2i_ids[:drop_idx]) + [6, 7, 8, _SYNTH_VISION_START_ID]
    raw_vis_count = 16
    suffix_tokens = [vend_id, 10, 11, 12, *tail_ids]
    raw_seq = prefix_tokens + [image_id] * raw_vis_count + suffix_tokens
    raw_len = len(raw_seq)
    t_in = 128

    raw_ids = torch.zeros((t_in,), dtype=torch.int64)
    raw_ids[:raw_len] = torch.tensor(raw_seq, dtype=torch.int64)
    raw_vis_idx = torch.full((t_in,), -1, dtype=torch.int32)
    vis_start = len(prefix_tokens)
    for k in range(raw_vis_count):
        raw_vis_idx[vis_start + k] = k

    vit_gh, vit_gw = 3, 2
    n_vit = vit_gh * vit_gw
    vit_feats = torch.randn((max_vit, 64), dtype=torch.float32)
    vit_grid = torch.tensor([vit_gh, vit_gw], dtype=torch.int32)

    cond_emb, cond_eff, uncond_emb, uncond_eff = encoder(
        raw_ids,
        torch.tensor([raw_len], dtype=torch.int32),
        raw_vis_idx,
        torch.tensor([True]),
        vit_feats,
        vit_grid,
    )

    expected_cond_seq = prefix_tokens + [image_id] * n_vit + suffix_tokens
    expected_uncond_seq = prefix_tokens + [image_id] * n_vit + [vend_id, *tail_ids]
    assert int(cond_eff.item()) == len(expected_cond_seq) - drop_idx
    assert int(uncond_eff.item()) == len(expected_uncond_seq) - drop_idx

    # Verify exact upstream Qwen2_5_VLTextModel output on both cond and uncond with HF 3-D position_ids.
    def upstream_ref(seq: list[int]) -> torch.Tensor:
        ids = torch.tensor([seq], dtype=torch.int64)
        inputs_embeds = vl.model.language_model.embed_tokens(ids).clone()
        inputs_embeds[0, vis_start : vis_start + n_vit] = vit_feats[:n_vit]
        pos_t, pos_h, pos_w = [], [], []
        for idx_p in range(vis_start):
            pos_t.append(idx_p)
            pos_h.append(idx_p)
            pos_w.append(idx_p)
        for k in range(n_vit):
            pos_t.append(vis_start)
            pos_h.append(vis_start + k // vit_gw)
            pos_w.append(vis_start + k % vit_gw)
        next_p = vis_start + max(vit_gh, vit_gw)
        for s_i in range(len(seq) - (vis_start + n_vit)):
            pos_t.append(next_p + s_i)
            pos_h.append(next_p + s_i)
            pos_w.append(next_p + s_i)
        pos_ids = torch.tensor([[pos_t], [pos_h], [pos_w]], dtype=torch.int64)
        out = vl.model.language_model(inputs_embeds=inputs_embeds, position_ids=pos_ids, use_cache=False)
        return out.last_hidden_state[:, drop_idx:, :]

    ref_cond = upstream_ref(expected_cond_seq)
    ref_uncond = upstream_ref(expected_uncond_seq)
    assert torch.allclose(cond_emb[:, : ref_cond.shape[1]], ref_cond, atol=1e-4, rtol=1e-4)
    assert torch.allclose(uncond_emb[:, : ref_uncond.shape[1]], ref_uncond, atol=1e-4, rtol=1e-4)
    assert (cond_emb[:, ref_cond.shape[1] :] == 0).all()
    assert (uncond_emb[:, ref_uncond.shape[1] :] == 0).all()


@torch.no_grad()
def test_qwen_edit_denoiser_sigmas_and_upstream_dit_parity():
    """Verify QwenEditDenoiser matches FlowMatchEulerDiscreteScheduler and QwenImageTransformer2DModel."""
    _, dit, _ = _build_synthetic_modules(dtype=torch.float32, seed=31)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dit = dit.to(device=device, dtype=dtype).eval()

    # 128x96 -> 8x6 = 48 packed tokens; 96x128 -> 6x8 = 48 packed tokens.
    denoiser = QwenEditDenoiser(
        dit,
        resolutions=((128, 96), (96, 128)),
        max_prompt_tokens=32,
        max_ref_tokens=64,
    ).to(device=device).eval()

    # 1. Exact FlowMatchEulerDiscreteScheduler sigma schedule parity for multiple step counts.
    s1_curr, s1_next = denoiser._compute_sigmas(
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
    )
    assert abs(s1_curr.item() - 1.0) < 1e-6 and abs(s1_next.item() - 0.0) < 1e-6

    for total_steps in (2, 4, 28, 40):
        sched = FlowMatchEulerDiscreteScheduler(
            base_image_seq_len=256,
            base_shift=0.5,
            max_image_seq_len=8192,
            max_shift=0.9,
            num_train_timesteps=1000,
            shift=1.0,
            shift_terminal=0.02,
            time_shift_type="exponential",
            use_dynamic_shifting=True,
        )
        mu = calculate_shift(denoiser.out_tokens, base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9)
        raw_sigmas = np.linspace(1.0, 1.0 / total_steps, total_steps)
        sched.set_timesteps(sigmas=raw_sigmas, device="cpu", mu=mu)
        ref_sigmas = sched.sigmas.to(torch.float32)

        for k in range(total_steps):
            s_curr, s_next = denoiser._compute_sigmas(
                torch.tensor([k], dtype=torch.int32, device=device),
                torch.tensor([total_steps], dtype=torch.int32, device=device),
            )
            assert abs(s_curr.item() - ref_sigmas[k].item()) < 1e-5, f"N={total_steps}, k={k}"
            assert abs(s_next.item() - ref_sigmas[k + 1].item()) < 1e-5, f"N={total_steps}, k={k}"

    # 2. Exact single-step parity against upstream QwenImageTransformer2DModel + True CFG norm rescaling.
    torch.manual_seed(99)
    latents = torch.randn((1, 48, 64), dtype=torch.float32, device=device)
    ref_gh, ref_gw = 6, 6  # 36 active ref tokens inside max_ref_tokens=64.
    ref_latents = torch.zeros((1, 64, 64), dtype=dtype, device=device)
    ref_latents[:, : ref_gh * ref_gw] = torch.randn((1, ref_gh * ref_gw, 64), dtype=dtype, device=device)
    ref_grid = torch.tensor([ref_gh, ref_gw], dtype=torch.int32, device=device)
    has_ref = torch.tensor([1], dtype=torch.int32, device=device)

    cond_len, uncond_len = 14, 9
    cond_prompt = torch.zeros((1, 32, 64), dtype=dtype, device=device)
    cond_prompt[:, :cond_len] = torch.randn((1, cond_len, 64), dtype=dtype, device=device)
    uncond_prompt = torch.zeros((1, 32, 64), dtype=dtype, device=device)
    uncond_prompt[:, :uncond_len] = torch.randn((1, uncond_len, 64), dtype=dtype, device=device)

    step_idx = torch.tensor([3], dtype=torch.int32, device=device)
    total_steps = torch.tensor([28], dtype=torch.int32, device=device)
    w_t = torch.tensor([96], dtype=torch.int32, device=device)
    h_t = torch.tensor([128], dtype=torch.int32, device=device)
    cfg_scale = torch.tensor([4.0], dtype=torch.float32, device=device)

    got_next = denoiser(
        latents,
        ref_latents,
        ref_grid,
        has_ref,
        cond_prompt,
        torch.tensor([cond_len], dtype=torch.int32, device=device),
        uncond_prompt,
        torch.tensor([uncond_len], dtype=torch.int32, device=device),
        step_idx,
        total_steps,
        w_t,
        h_t,
        cfg_scale,
    )

    # Upstream reference forward using exact unpadded active tensors.
    s_curr, s_next = denoiser._compute_sigmas(step_idx, total_steps)
    img_in = torch.cat((latents.to(dtype), ref_latents[:, : ref_gh * ref_gw]), dim=1)
    img_shapes = [[(1, 8, 6), (1, ref_gh, ref_gw)]]  # h_t=128 -> 8, w_t=96 -> 6.
    ref_cond = dit(
        hidden_states=img_in,
        timestep=s_curr.to(dtype),
        encoder_hidden_states=cond_prompt[:, :cond_len],
        encoder_hidden_states_mask=torch.ones((1, cond_len), dtype=torch.long, device=device),
        img_shapes=img_shapes,
        return_dict=False,
    )[0][:, :48].to(torch.float32)
    ref_uncond = dit(
        hidden_states=img_in,
        timestep=s_curr.to(dtype),
        encoder_hidden_states=uncond_prompt[:, :uncond_len],
        encoder_hidden_states_mask=torch.ones((1, uncond_len), dtype=torch.long, device=device),
        img_shapes=img_shapes,
        return_dict=False,
    )[0][:, :48].to(torch.float32)
    comb = ref_uncond + 4.0 * (ref_cond - ref_uncond)
    guided = comb * (
        torch.linalg.vector_norm(ref_cond, dim=-1, keepdim=True)
        / torch.linalg.vector_norm(comb, dim=-1, keepdim=True).clamp_min(1e-6)
    )
    ref_next = latents + (s_next - s_curr).view(1, 1, 1) * guided

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert torch.allclose(got_next, ref_next, atol=tol, rtol=tol), (
        f"max diff={(got_next - ref_next).abs().max().item()}"
    )


@torch.no_grad()
def test_qwen_edit_decoder_matches_upstream():
    _, _, vae = _build_synthetic_modules(dtype=torch.float32, seed=41)
    dec = QwenEditDecoder(vae, width=96, height=64).eval()
    packed = torch.randn((1, 24, 64), dtype=torch.float32)
    got = dec(packed)
    assert got.shape == (1, 64, 96, 3)
    assert got.dtype == torch.uint8

    unpacked = unpack_qwen_latents(packed, height=64, width=96)
    assert torch.allclose(pack_qwen_latents(unpacked), packed)
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, 16, 1, 1, 1)
    ref_f = vae.decode(unpacked * std + mean, return_dict=False)[0][:, :, 0, :, :]
    ref_u8 = ((ref_f.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    assert torch.equal(got, ref_u8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_synthetic_cuda_graph_capture_and_full_edit_t2i_replay(tmp_path: Path):
    """Capture VISION, ENCODE, DENOISE, and DECODE CUDA graphs and replay edit + T2I + error paths."""
    proc_dir = _build_synthetic_processor_dir(tmp_path / "proc")
    vl, dit, vae = _build_synthetic_modules(dtype=torch.bfloat16, seed=55)

    params = QwenImageEditParameters(
        resolutions=DiffusionResolutionsParameters(catalog="128x128,128x96", spatial_multiple=32, min_side=64, max_side=256),
        steps=4,
        max_concurrency=2,
        prefill_chunk=128,
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        dtype=torch.bfloat16,
        retain_graphs=True,
    )

    prepared = prepare_from_modules(
        text_encoder=vl,
        transformer=dit,
        vae=vae,
        processor_dir=proc_dir,
        model_config_dir=proc_dir,
        config=config,
        model_id="test/qwen-image-edit-synth",
        served_model_name="Qwen-Image-Edit-Synth",
        text_buckets=(64, 128),
        patch_capacities=(64, 128),
        features_per_request=32,
        max_images=1,
        vae_canvases=((128, 128), (128, 96)),
        vit_canvases=((56, 56), (84, 56)),
        vit_patch_capacity=32,
        encoder_seq_len=96,
    )

    # Check catalog & contract structure.
    assert set(prepared.graphs) == {
        "vision_p64",
        "vision_p128",
        "encode_b1_t64",
        "encode_b1_t128",
        "denoise_b1_p64",
        "denoise_b1_p48",
        "decode_b1_128x128",
        "decode_b1_128x96",
    }
    mc = prepared.server_config["model_contract"]
    assert mc["vocabulary"] == 0
    assert mc["input_vocabulary"] == 256
    assert mc["vision"]["max_images"] == 1
    assert mc["vision"]["patch_capacities"] == [64, 128]
    assert mc["frontend"]["image_preparation"] == pb.QWEN_IMAGE_PREPARATION
    assert mc["frontend"]["image_layout"] == pb.QWEN_IMAGE_LAYOUT
    assert mc["frontend"]["position_dimensions"] == 3
    assert mc["core_parameters"][0]["name"] == "true_cfg_scale"
    assert mc["iteration_bounds"]["default_steps"] == 4

    # Verify weight declaration covers every parameter across all four weight roots.
    weight_views = list(declared_views(prepared.rebuild_weights))
    declared_ptrs = {tensor.data_ptr() for _, _, tensor, _, _ in weight_views}
    for mod in (vl.model.visual, vl.model.language_model, dit, vae):
        for name, param in mod.named_parameters():
            assert param.data_ptr() in declared_ptrs, f"undeclared parameter {name}"

    bufs = prepared.buffers
    device = torch.device("cuda", 0)

    # 1. Image-edit flow: VISION -> ENCODE -> 4x DENOISE -> DECODE (128x96).
    rgb_in = torch.linspace(-0.8, 0.8, 3 * 96 * 128, dtype=torch.float32).view(3, 96, 128)
    pixels, pos_ids, interp_idx, interp_w, n_patches = _make_qwen_patches_from_rgb(rgb_in, patch_capacity=64)
    bufs["frame_index"].fill_(0)
    bufs["submission_sequence"].fill_(10)
    bufs["vision_slot"].fill_(0)
    bufs["vision_generation"].fill_(7)
    bufs["vision_feature_slot"].fill_(0)
    bufs["vision_feature_offset"].fill_(0)
    bufs["vision_num_patches"].copy_(n_patches.to(device))
    bufs["vision_cu_seqlens"].copy_(torch.tensor([0, int(n_patches.item())], dtype=torch.int32, device=device))
    bufs["vision_pixel_values"][:64].copy_(pixels.to(device))
    bufs["vision_position_ids"][:64].copy_(pos_ids.to(device))
    bufs["vision_interpolation_indices"][:64].copy_(interp_idx.to(device))
    bufs["vision_interpolation_weights"][:64].copy_(interp_w.to(device))

    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    rec = bufs["completion_records"][0, 0].cpu().tolist()
    assert rec[0] == 7 and rec[5] == STATUS_RUNNING and rec[6] == 0

    # ENCODE with 12 `<|image_pad|>` tokens referencing vision slot 0.
    _, vend_id, drop_idx, empty_t2i_ids, tail_ids = extract_qwen_edit_token_templates(proc_dir, vocab_size=256)
    prefix = list(empty_t2i_ids[:drop_idx]) + [6, 7, _SYNTH_VISION_START_ID]
    raw_vis_n = int(n_patches.item()) // 4  # 48 / 4 = 12 features.
    prompt_seq = prefix + [_SYNTH_IMAGE_TOKEN_ID] * raw_vis_n + [vend_id, 10, 11, *tail_ids]

    bufs["frame_index"].fill_(1)
    bufs["submission_sequence"].fill_(11)
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = 0
    bufs["row_generations"][0] = 7
    bufs["request_state_rows"][0, 0] = 1
    bufs["sampling_seed"][0] = 42
    bufs["image_width"][0] = 128
    bufs["image_height"][0] = 96
    bufs["diffusion_step_count"][0] = 4
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_seq)] = torch.tensor(prompt_seq, dtype=torch.int32, device=device)
    bufs["query_lengths"][0] = len(prompt_seq)
    bufs["vision_token_indices"].fill_(-1)
    for k in range(raw_vis_n):
        bufs["vision_token_indices"][len(prefix) + k] = k
    bufs["vision_feature_slot"].fill_(0)

    prepared.graphs["encode_b1_t128"].replay()
    torch.cuda.synchronize(device)
    rec = bufs["completion_records"][1, 0].cpu().tolist()
    assert rec[5] == STATUS_RUNNING and rec[6] == 0

    # 4 DENOISE steps on 128x96 (p48) with true_cfg_scale=4.0.
    bufs["true_cfg_scale"][0] = DEFAULT_TRUE_CFG_SCALE
    for step in range(4):
        bufs["frame_index"].fill_(step % 2)
        bufs["submission_sequence"].fill_(12 + step)
        bufs["diffusion_step_index"][0] = step
        prepared.graphs["denoise_b1_p48"].replay()
        torch.cuda.synchronize(device)
        rec = bufs["completion_records"][step % 2, 0].cpu().tolist()
        assert rec[5] == STATUS_RUNNING and rec[3] == step + 1

    # DECODE 128x96.
    bufs["frame_index"].fill_(0)
    bufs["submission_sequence"].fill_(20)
    prepared.graphs["decode_b1_128x96"].replay()
    torch.cuda.synchronize(device)
    rec = bufs["completion_records"][0, 0].cpu().tolist()
    assert rec[5] == STATUS_FINISHED and rec[6] == 0
    edit_rgb = bufs["rgb_output_128x96"][0].cpu().numpy().copy()
    assert edit_rgb.shape == (96, 128, 3) and edit_rgb.dtype == np.uint8

    # 2. T2I fallback (no image, vision_feature_slot = -1) must produce different RGB on 128x96.
    bufs["frame_index"].fill_(1)
    bufs["submission_sequence"].fill_(30)
    bufs["row_generations"][0] = 8
    t2i_seq = list(empty_t2i_ids[:drop_idx]) + [10, 11, *tail_ids]
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(t2i_seq)] = torch.tensor(t2i_seq, dtype=torch.int32, device=device)
    bufs["query_lengths"][0] = len(t2i_seq)
    bufs["vision_token_indices"].fill_(-1)
    bufs["vision_feature_slot"].fill_(-1)
    prepared.graphs["encode_b1_t64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][1, 0, 5].item() == STATUS_RUNNING

    for step in range(4):
        bufs["diffusion_step_index"][0] = step
        prepared.graphs["denoise_b1_p48"].replay()
    prepared.graphs["decode_b1_128x96"].replay()
    torch.cuda.synchronize(device)
    t2i_rgb = bufs["rgb_output_128x96"][0].cpu().numpy().copy()
    assert not np.array_equal(edit_rgb, t2i_rgb), "image-conditioned edit should differ from T2I fallback"

    # 3. Stale vision generation mismatch must emit STATUS_ERROR without crashing.
    bufs["frame_index"].fill_(0)
    bufs["row_generations"][0] = 999  # Vision state holds generation 7 for slot 0.
    bufs["vision_feature_slot"].fill_(0)
    bufs["vision_token_indices"][0] = 0
    prepared.graphs["encode_b1_t64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR
    assert bufs["completion_records"][0, 0, 6].item() != 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _multipart_edit_request(url: str, *, prompt: str, png_bytes: bytes, extra_fields: dict[str, str] | None = None):
    boundary = "----FlareQwenEditTestBoundary"
    body = io.BytesIO()

    def write_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(value.encode("utf-8"))
        body.write(b"\r\n")

    write_field("prompt", prompt)
    for key, val in (extra_fields or {}).items():
        write_field(key, val)
    body.write(f"--{boundary}\r\n".encode())
    body.write(b'Content-Disposition: form-data; name="image"; filename="in.png"\r\n')
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(png_bytes)
    body.write(f"\r\n--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        url,
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    return req


_E2E_EXPORT_HELPER = '''
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import torch

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import QwenImageEditParameters
from tests.test_qwen_image_edit import _build_synthetic_modules, _build_synthetic_processor_dir


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = _build_synthetic_processor_dir(out_dir / "proc")
    vl, dit, vae = _build_synthetic_modules(dtype=torch.bfloat16, seed=77)

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    params = QwenImageEditParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="128x128,128x96", spatial_multiple=32, min_side=64, max_side=256
        ),
        steps=2,
        max_concurrency=2,
        prefill_chunk=256,
    )
    config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
    core_dir = out_dir / "core"
    cache_dir = out_dir / "core_cache"
    staging_dir = out_dir / "staging"

    with ModuleImages() as images, export_options(cache_dir):
        torch.cuda.set_device(0)
        storage = CoreStorage(world=1)
        with storage:
            prepared = prepare_from_modules(
                text_encoder=vl,
                transformer=dit,
                vae=vae,
                processor_dir=proc_dir,
                model_config_dir=proc_dir,
                config=config,
                model_id="test/qwen-image-edit-synth",
                served_model_name="Qwen-Image-Edit-Synth",
                core_storage=storage,
                text_buckets=(128, 256),
                patch_capacities=(256, 512),
                features_per_request=128,
                max_images=1,
                vae_canvases=((128, 128), (128, 96)),
                vit_canvases=((56, 56), (84, 56)),
                vit_patch_capacity=32,
                encoder_seq_len=128,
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

    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "core_dir": str(core_dir),
                "publisher_json": str(pub_file),
                "fingerprint": fingerprint,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


@pytest.mark.skipif(
    not (torch.cuda.is_available() and FLARE_BIN is not None and os.environ.get("FLARE_RUN_QWEN_EDIT_SERVE_TEST") == "1"),
    reason="requires CUDA, flare binary (FLARE_BIN or PATH), and FLARE_RUN_QWEN_EDIT_SERVE_TEST=1",
)
def test_synthetic_export_and_native_flare_serve(tmp_path: Path):
    """Export synthetic Qwen-Image-Edit core and serve live `/v1/images/edits` + `/v1/images/generations` via `flare run`."""
    helper = tmp_path / "export_qwen_edit.py"
    helper.write_text(_E2E_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "work"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    export_proc = subprocess.run(
        [sys.executable, str(helper), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert export_proc.returncode == 0, f"export failed:\nSTDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]

    # Verify weights live under weights/ rather than bloating initial-state.safetensors.
    weight_bytes = sum(p.stat().st_size for p in (core_dir / "weights").rglob("*.safetensors"))
    init_state_files = list(core_dir.glob("deployments/*/rank-0/initial-state.safetensors"))
    assert len(init_state_files) == 1
    assert weight_bytes > 2_000_000
    assert init_state_files[0].stat().st_size < 10_000_000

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
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"flare run exited early ({proc.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(f"{base}/v1/models", timeout=2.0) as resp:
                    if resp.status == 200:
                        models_payload = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise AssertionError("timed out waiting for flare run /v1/models")

        m0 = models_payload["data"][0]
        assert m0["architecture"]["modality"] == "text+image->image"
        assert m0["flare"]["image_editing"] is True
        with urllib.request.urlopen(f"{base}/v1/model/info", timeout=5.0) as resp:
            assert resp.status == 200
            info_payload = json.loads(resp.read().decode("utf-8"))
        info0 = info_payload["data"][0]["model_info"]
        assert "/v1/images/edits" in info0["supported_endpoints"]
        assert "/v1/images/generations" in info0["supported_endpoints"]
        assert info0["supports_vision"] is True

        # Multipart /v1/images/edits with a real PNG.
        img_buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(64, 160, 220)).save(img_buf, format="PNG")
        req = _multipart_edit_request(
            f"{base}/v1/images/edits",
            prompt="make bird blue",
            png_bytes=img_buf.getvalue(),
            extra_fields={"size": "128x96", "response_format": "b64_json", "steps": "2"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                assert resp.status == 200
                edit_body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raise AssertionError(f"/v1/images/edits failed HTTP {err.code}: {err.read().decode('utf-8', 'replace')}") from err
        out_img = Image.open(io.BytesIO(base64.b64decode(edit_body["data"][0]["b64_json"])))
        assert out_img.size == (128, 96)

        # JSON /v1/images/generations T2I fallback.
        gen_req = urllib.request.Request(
            f"{base}/v1/images/generations",
            data=json.dumps({"prompt": "blue bird", "size": "128x128", "response_format": "b64_json"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(gen_req, timeout=30.0) as resp:
            assert resp.status == 200
            gen_body = json.loads(resp.read().decode("utf-8"))
        gen_img = Image.open(io.BytesIO(base64.b64decode(gen_body["data"][0]["b64_json"])))
        assert gen_img.size == (128, 128)

        # Unsupported negative_prompt must be rejected with HTTP 400.
        bad_req = urllib.request.Request(
            f"{base}/v1/images/generations",
            data=json.dumps({"prompt": "blue bird", "negative_prompt": "blurry"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=10.0)
        assert exc_info.value.code == 400
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_qwen_edit_vision_state_multi_image_sequential_uploads():
    """Verify PreparedQwenEditVisionGeneration handles 1, 2, and 3 sequential images and rejects overflow."""
    from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
        PreparedQwenEditVisionGeneration,
        QwenEditVisionInputs,
        QwenEditVisionState,
    )

    class _StubVisionEncoder(torch.nn.Module):
        def __init__(self, patch_capacity: int = 16) -> None:
            super().__init__()
            self.patch_capacity = patch_capacity
            self.call_count = 0

        def forward(self, pixels, positions, count):
            del pixels, positions, count
            self.call_count += 1
            val = float(self.call_count)
            vit_f = torch.full((8, 16), val, dtype=torch.bfloat16)
            vit_g = torch.tensor([2, 2 + self.call_count], dtype=torch.int32)
            vae_l = torch.full((16, 64), val, dtype=torch.bfloat16)
            vae_g = torch.tensor([2, 2 + self.call_count], dtype=torch.int32)
            return vit_f, vit_g, vae_l, vae_g

    state = QwenEditVisionState.allocate(
        feature_slots=2,
        request_slots=2,
        device="cpu",
        dtype=torch.bfloat16,
        max_images=3,
        max_vit_tokens=8,
        text_embed_dim=16,
        max_ref_tokens=16,
        packed_latent_dim=64,
    )
    inputs = QwenEditVisionInputs.allocate("cpu", max_patches=16)
    completion = torch.zeros((2, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    frame_index = torch.tensor([0], dtype=torch.int32)
    sub_seq = torch.tensor([1], dtype=torch.int64)
    enc = _StubVisionEncoder(patch_capacity=16)
    gen_stage = PreparedQwenEditVisionGeneration(
        enc,
        inputs,
        state,
        completion_records=completion,
        frame_index=frame_index,
        submission_sequence=sub_seq,
        slots=2,
        max_features_per_request=12,
    )

    def _upload(slot: int, gen_id: int, fslot: int, n_patches: int, offset: int) -> int:
        inputs.vision_slot.fill_(slot)
        inputs.vision_generation.fill_(gen_id)
        inputs.vision_num_patches.fill_(n_patches)
        inputs.vision_feature_offset.fill_(offset)
        inputs.vision_cu_seqlens[0] = 0
        inputs.vision_cu_seqlens[1] = n_patches
        inputs.vision_pixel_values.zero_()
        inputs.vision_interpolation_indices.zero_()
        inputs.vision_interpolation_weights.fill_(0.25)
        inputs.vision_position_ids.zero_()
        state.feature_slot.fill_(fslot)
        gen_stage()
        return int(completion[0, slot, 5].item())

    assert _upload(0, 10, 0, 8, 0) == STATUS_RUNNING
    assert int(state.image_count[0].item()) == 1 and int(state.count[0].item()) == 2
    assert _upload(0, 10, 0, 12, 2) == STATUS_RUNNING
    assert int(state.image_count[0].item()) == 2 and int(state.count[0].item()) == 5
    assert _upload(0, 10, 0, 16, 5) == STATUS_RUNNING
    assert int(state.image_count[0].item()) == 3 and int(state.count[0].item()) == 9
    assert state.raw_features[0].tolist() == [2, 3, 4]
    assert float(state.vae_latents[0, 0, 0, 0].item()) == 1.0
    assert float(state.vae_latents[0, 1, 0, 0].item()) == 2.0
    assert float(state.vae_latents[0, 2, 0, 0].item()) == 3.0

    # 4th image in same epoch must fail closed with STATUS_ERROR and leave state intact.
    assert _upload(0, 10, 0, 8, 9) == STATUS_ERROR
    assert int(state.image_count[0].item()) == 3 and int(state.count[0].item()) == 9

    # New request starting at offset=0 resets image_count to 1 and clears stale slots 1..2.
    assert _upload(0, 11, 0, 8, 0) == STATUS_RUNNING
    assert int(state.image_count[0].item()) == 1 and int(state.count[0].item()) == 2
    assert state.raw_features[0].tolist() == [2, 0, 0]
    assert state.vae_grid[0, 1].tolist() == [0, 0]
    assert state.vae_grid[0, 2].tolist() == [0, 0]


def test_qwen_edit_text_encoder_multi_image_compaction_and_mrope():
    """Verify QwenEditTextEncoder 2-image and 3-image compaction, 3-D mRoPE, and uncond derivation."""
    cfg = Qwen2_5_VLConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"type": "default", "mrope_section": [2, 3, 3]},
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "out_hidden_size": 64,
            "intermediate_size": 64,
            "num_heads": 4,
            "spatial_merge_size": 2,
            "patch_size": 14,
            "window_size": 28,
            "fullatt_block_indexes": [0],
        },
    )
    vl = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    encoder = QwenEditTextEncoder(
        vl,
        drop_idx=4,
        encoder_seq_len=64,
        max_vit_tokens=8,
        max_images=3,
        image_token_id=_SYNTH_IMAGE_TOKEN_ID,
        vision_end_token_id=_SYNTH_VISION_END_ID,
        empty_t2i_token_ids=(10, 11, 12, 13, 14),
        empty_turn_tail_ids=(_SYNTH_IM_END_ID, 20),
    ).eval()

    raw_ids = torch.zeros((48,), dtype=torch.long)
    raw_vis = torch.full((48,), -1, dtype=torch.int32)
    raw_ids[0:5] = torch.tensor([10, 11, 12, 13, _SYNTH_VISION_START_ID])
    raw_ids[5:11] = _SYNTH_IMAGE_TOKEN_ID
    raw_vis[5:11] = torch.arange(0, 6, dtype=torch.int32)
    raw_ids[11:14] = torch.tensor([_SYNTH_VISION_END_ID, 30, _SYNTH_VISION_START_ID])
    raw_ids[14:19] = _SYNTH_IMAGE_TOKEN_ID
    raw_vis[14:19] = torch.arange(6, 11, dtype=torch.int32)
    raw_ids[19:22] = torch.tensor([_SYNTH_VISION_END_ID, 31, _SYNTH_VISION_START_ID])
    raw_ids[22:26] = _SYNTH_IMAGE_TOKEN_ID
    raw_vis[22:26] = torch.arange(11, 15, dtype=torch.int32)
    raw_ids[26:30] = torch.tensor([_SYNTH_VISION_END_ID, 40, _SYNTH_IM_END_ID, 20])

    vit_grids = torch.tensor([[2, 2], [2, 3], [1, 3]], dtype=torch.int32)
    raw_features = torch.tensor([6, 5, 4], dtype=torch.int32)

    (
        cond_ids,
        cond_len,
        cond_pos,
        cond_vidx,
        uncond_ids,
        uncond_len,
        uncond_pos,
        uncond_vidx,
    ) = encoder.compact_and_build_cond_uncond(
        raw_ids,
        torch.tensor([30], dtype=torch.int32),
        raw_vis,
        torch.tensor([3], dtype=torch.int32),
        vit_grids,
        raw_features=raw_features,
    )
    assert int(cond_len.item()) == 28
    assert cond_vidx[5:9].tolist() == [0, 1, 2, 3]
    assert cond_vidx[12:18].tolist() == [8, 9, 10, 11, 12, 13]
    assert cond_vidx[21:24].tolist() == [16, 17, 18]
    assert cond_pos[:, 12].tolist() == [10, 10, 10]
    assert cond_pos[:, 17].tolist() == [10, 11, 12]
    assert cond_pos[:, 24].tolist() == [19, 19, 19]
    assert int(uncond_len.item()) == 27
    assert torch.equal(uncond_ids[:24], cond_ids[:24])
    assert int(uncond_ids[24].item()) == _SYNTH_VISION_END_ID
    assert uncond_vidx[21:24].tolist() == [16, 17, 18]
    assert uncond_pos[:, 24].tolist() == [19, 19, 19]

    vit_features = torch.randn((3, 8, 64), dtype=torch.float32)
    cond_emb, cond_eff, uncond_emb, uncond_eff = encoder(
        raw_ids,
        torch.tensor([30], dtype=torch.int32),
        raw_vis,
        torch.tensor([3], dtype=torch.int32),
        vit_features,
        vit_grids,
        raw_features=raw_features,
    )
    assert cond_emb.shape == (1, 60, 64) and int(cond_eff.item()) == 24
    assert uncond_emb.shape == (1, 60, 64) and int(uncond_eff.item()) == 23


def test_qwen_edit_denoiser_multi_image_rope_and_parity():
    """Verify QwenEditDenoiser matches upstream QwenImageTransformer2DModel for 0, 1, 2, and 3 reference images."""
    torch.manual_seed(77)
    dit = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=4,
        joint_attention_dim=64,
        axes_dims_rope=(4, 6, 6),
    ).eval()
    denoiser = QwenEditDenoiser(
        dit,
        resolutions=((64, 64),),
        max_prompt_tokens=16,
        max_ref_tokens=32,
        max_images=3,
    ).eval()

    latents = torch.randn((1, 16, 64), dtype=torch.float32)
    cond_emb = torch.randn((1, 16, 64), dtype=torch.float32)
    cond_len = torch.tensor([9], dtype=torch.int32)
    step_idx = torch.tensor([0], dtype=torch.int32)
    total_steps = torch.tensor([4], dtype=torch.int32)
    width = torch.tensor([64], dtype=torch.int32)
    height = torch.tensor([64], dtype=torch.int32)
    cfg_one = torch.tensor([1.0], dtype=torch.float32)

    all_grids = [(4, 4), (3, 4), (4, 5)]
    for num_refs in (0, 1, 2, 3):
        ref_latents = torch.zeros((1, 3, 32, 64), dtype=torch.float32)
        ref_grids = torch.zeros((3, 2), dtype=torch.int32)
        active_refs = []
        img_shapes = [(1, 4, 4)]
        for idx in range(num_refs):
            gh, gw = all_grids[idx]
            n_tok = gh * gw
            toks = torch.randn((1, n_tok, 64), dtype=torch.float32)
            ref_latents[:, idx, :n_tok] = toks
            ref_grids[idx, 0] = gh
            ref_grids[idx, 1] = gw
            active_refs.append(toks)
            img_shapes.append((1, gh, gw))

        sigma_curr, sigma_next = denoiser._compute_sigmas(step_idx, total_steps)
        actual_next = denoiser(
            latents,
            ref_latents,
            ref_grids,
            torch.tensor([num_refs], dtype=torch.int32),
            cond_emb,
            cond_len,
            cond_emb,
            cond_len,
            step_idx,
            total_steps,
            width,
            height,
            cfg_one,
        )

        upstream_in = torch.cat([latents, *active_refs], dim=1)
        upstream_out = dit(
            hidden_states=upstream_in,
            encoder_hidden_states=cond_emb[:, :9],
            encoder_hidden_states_mask=torch.ones((1, 9), dtype=torch.bool),
            timestep=sigma_curr.reshape(1),
            img_shapes=[img_shapes],
            return_dict=False,
        )[0][:, :16]
        expected_next = latents + (sigma_next - sigma_curr).reshape(1, 1, 1) * upstream_out
        torch.testing.assert_close(actual_next, expected_next, atol=1e-4, rtol=1e-4)
