# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for MiniMax-H3 (`/v1/videos` T2VA + FL2VA) and FlashInfer MXFP8/TRTLLM FP8 attention."""

from __future__ import annotations

from fnmatch import fnmatch
import json
import os
from pathlib import Path
import shutil
import subprocess

from diffusers import MiniMaxH3Scheduler
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    _frame_position_grid,
    _temporal_position_grid,
)
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation.rebuild_manifest import (
    MODULE_BUFFER_FIELDS,
    weight_payload_request,
)
from jinja2 import Environment
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.components.cosmos3_vision import Cosmos3VisionMetadata
from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
)
from hyperflare_diffusion_recipes.components.mxfp8 import (
    FlashInferMXFP8Linear,
    quantize_bf16_linear_as_flashinfer_mxfp8,
)
from hyperflare_diffusion_recipes.components.nv12 import zero_one_rgb_to_nv12_bt709_limited
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import (
    DiffusionVideoVariantsParameters,
    VideoVariant,
    parse_video_variants,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.minimax_h3.bootstrap import (
    PreparationConfig,
    _minimax_h3_identity,
    declare_minimax_h3_weights,
    extract_minimax_h3_token_ids,
    load_minimax_h3_text_encoder_streaming,
    load_minimax_h3_transformer_streaming,
    prepare_from_modules,
    prepare_minimax_h3_frontend_and_assets,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3.model import (
    MiniMaxH3AudioVideoDecoder,
    MiniMaxH3Denoiser,
    MiniMaxH3TextEncoder,
    MiniMaxH3VisionEncoder,
    fold_minimax_audio_decoder_and_drop_encoder,
    minimax_h3_euler_blend_step,
    minimax_h3_sigma_pair_on_device,
    patchify_minimax_video_latents,
    resolve_video_flow_shift_on_device,
    unpack_minimax_audio_latents,
    unpatchify_minimax_video_latents,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3.recipe import (
    ATTENTION_CHOICES,
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    AUTO_FLOW_SHIFT_4STEP,
    AUTO_FLOW_SHIFT_BASE,
    DEFAULT_ATTENTION,
    DEFAULT_AUDIO_FLOW_SHIFT,
    DEFAULT_FLOW_SHIFT,
    DEFAULT_STEPS,
    DEFAULT_VIDEO_VARIANTS,
    KEYFRAME_ENCODE_SEED,
    KEYFRAME_NOISE_AUG,
    MINIMAX_H3_ALLOW_PATTERNS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_CHAT_TEMPLATE,
    MINIMAX_H3_REPOSITORY,
    MINIMAX_H3_REVISION,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    NVENC_RESERVE_BYTES,
    VISION_POSITION_EMBEDDINGS,
    MiniMaxH3Parameters,
    encode_input_buckets,
    max_conditioning_tokens,
    video_variant_audio_latents,
    video_variant_audio_rows,
    video_variant_audio_samples,
    video_variant_latent_frames,
    video_variant_profile_tokens,
    video_variant_spatial_patches,
    video_variant_video_tokens,
)


def _build_synthetic_minimax_h3_tokenizer_and_processor(
    root: Path,
    *,
    vocab_size: int = 64,
) -> tuple[Path, Path, Path]:
    """Create minimal Qwen3-VL tokenizer, processor, and model config dirs for offline/GPU tests."""
    tok_dir = root / "tokenizer"
    proc_dir = root / "processor"
    cfg_dir = root / "text_encoder"
    tok_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    vision_start_id = vocab_size - 4
    vision_end_id = vocab_size - 3
    image_pad_id = vocab_size - 2
    video_pad_id = vocab_size - 1

    vocab: dict[str, int] = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    words = ["ocean", "waves", "crashing", "storm", "wind", "rain", "forest", "birds"]
    for idx, word in enumerate(words, start=3):
        vocab[word] = idx
    for idx in range(3 + len(words), vision_start_id):
        vocab[f"tok_{idx}"] = idx
    vocab["<|vision_start|>"] = vision_start_id
    vocab["<|vision_end|>"] = vision_end_id
    vocab["<|image_pad|>"] = image_pad_id
    vocab["<|video_pad|>"] = video_pad_id

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(
        [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    tok_cfg = {
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    proc_cfg = {
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }
    (proc_dir / "preprocessor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")

    model_cfg = {
        "model_type": "qwen3_vl",
        "image_token_id": image_pad_id,
        "video_token_id": video_pad_id,
        "vision_start_token_id": vision_start_id,
        "vision_end_token_id": vision_end_id,
        "vision_config": {
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": VISION_POSITION_EMBEDDINGS,
        },
    }
    (cfg_dir / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
    return tok_dir, proc_dir, cfg_dir


def _build_tiny_minimax_h3_modules(
    *,
    dtype: torch.dtype = torch.bfloat16,
    vocab_size: int = 64,
    num_text_layers: int = 4,
    aligned_128: bool = True,
) -> tuple[
    Qwen3VLForConditionalGeneration,
    MiniMaxH3Transformer3DModel,
    AutoencoderKLMiniMaxH3,
    AutoencoderKLMiniMaxH3Audio,
]:
    """Construct tiny 128-aligned MiniMax-H3 modules mirroring production dtypes and structure."""
    torch.manual_seed(17)
    text_dim = 128 if aligned_128 else 32
    text_inter = 256 if aligned_128 else 64
    text_heads = 4
    text_kv_heads = 2
    text_head_dim = 32 if aligned_128 else 8
    mrope_section = [8, 4, 4] if aligned_128 else [2, 1, 1]

    dit_hidden = 128 if aligned_128 else 32
    dit_heads = 2
    dit_head_dim = 64 if aligned_128 else 16
    dit_ffn = 256 if aligned_128 else 64
    dit_rope_freq = 8 if aligned_128 else 2

    vl_cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": text_dim,
            "intermediate_size": text_inter,
            "num_hidden_layers": num_text_layers,
            "num_attention_heads": text_heads,
            "num_key_value_heads": text_kv_heads,
            "head_dim": text_head_dim,
            "rope_scaling": {
                "mrope_interleaved": True,
                "mrope_section": mrope_section,
                "rope_type": "default",
            },
        },
        vision_config={
            "depth": 3,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": text_dim,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "num_position_embeddings": VISION_POSITION_EMBEDDINGS,
            "deepstack_visual_indexes": [0, 1, 2],
        },
        image_token_id=vocab_size - 2,
        video_token_id=vocab_size - 1,
        vision_start_token_id=vocab_size - 4,
        vision_end_token_id=vocab_size - 3,
    )
    text_encoder = Qwen3VLForConditionalGeneration(vl_cfg).to(dtype).eval()

    transformer = MiniMaxH3Transformer3DModel(
        num_attention_heads=dit_heads,
        attention_head_dim=dit_head_dim,
        hidden_size=dit_hidden,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=dit_ffn,
        in_channels=4,
        audio_in_channels=8,
        patch_size=(1, 2, 2),
        text_dim=text_dim,
        freq_dim=32,
        time_embed_hidden_dim=128 if aligned_128 else 32,
        time_embed_dim=128 if aligned_128 else 16,
        rope_freq_dim=dit_rope_freq,
        rope_theta=10000.0,
    ).to(dtype).eval()
    for fp32_attr in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out", "rope"):
        getattr(transformer, fp32_attr).to(torch.float32)

    # Spatial compression 2*2*2*2 = 16, temporal 1*2*2 = 4 (clip_length=17, token_drop=3 -> tokens_chunk_size=5).
    vae = AutoencoderKLMiniMaxH3(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 8, 8, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 2, 2, 2),
        temporal_downsample_factors=(1, 2, 2, 1),
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
        decoder_num_register_tokens=2,
        decoder_ffn_mult=2,
        clip_length=17,
        token_drop=3,
        latents_mean=[0.1, -0.2, 0.3, -0.1],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).to(dtype).eval()
    for name, sub in vae.named_modules():
        if any(part in ("encoder", "quant_conv", "norm1", "norm2", "norm_out") for part in name.split(".")):
            sub.to(torch.float32)
        for p_name in ("scale1", "scale2"):
            if p_name in sub._parameters and sub._parameters[p_name] is not None:
                sub._parameters[p_name] = torch.nn.Parameter(
                    sub._parameters[p_name].data.to(torch.float32), requires_grad=False
                )

    # Audio VAE: decoder_rates = [5, 5, 2, 2, 2, 2, 2] -> hop_length = 800, 32 kHz stereo (batch=2).
    audio_vae = AutoencoderKLMiniMaxH3Audio(
        encoder_dim=8,
        encoder_rates=(2, 4, 4, 5, 5),
        latent_dim=16,
        latent_channels=8,
        decoder_dim=256,
        decoder_rates=(5, 5, 2, 2, 2, 2, 2),
        decoder_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
        num_attention_heads=2,
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 3),),
        sampling_rate=AUDIO_SAMPLE_RATE,
        latents_mean=[0.05] * 8,
        latents_std=[1.05] * 8,
    ).to(torch.float32).eval()

    return text_encoder, transformer, vae, audio_vae


def test_minimax_h3_recipe_parameters_geometry_allow_patterns_and_budgets():
    model = resolve("minimax-h3")
    assert model.recipe.name == "minimax_h3"
    assert model.checkpoint.repository == MINIMAX_H3_REPOSITORY
    assert model.checkpoint.revision == MINIMAX_H3_REVISION
    assert model.recipe.page_tokens == 0
    assert model.recipe.sampling_defaults is None
    assert isinstance(model.recipe.parameters, MiniMaxH3Parameters)
    assert model.recipe.parameters.steps == DEFAULT_STEPS
    assert model.recipe.parameters.quantization == "mxfp8"
    assert model.recipe.parameters.attention == DEFAULT_ATTENTION
    assert ATTENTION_CHOICES == ("trtllm", "sa3", "skip-sparse")
    assert model.recipe.parameters.vae_tiling is True

    # Validate --attention choices and fail-closed rejection.
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint)
    for attn_mode in ATTENTION_CHOICES:
        p_attn = MiniMaxH3Parameters(attention=attn_mode)
        p_attn.validate(ctx)
        assert p_attn.to_dict()["attention"] == attn_mode
        assert dict((k, v) for k, _, v in p_attn.manifest_parameters(ctx))["attention"] == attn_mode
    with pytest.raises(UsageError, match="attention"):
        MiniMaxH3Parameters(attention="unknown").validate(ctx)

    # Distinct --attention backends produce distinct core identities.
    identities = {
        _minimax_h3_identity(
            model_id=MINIMAX_H3_REPOSITORY,
            variants=parse_video_variants(
                DEFAULT_VIDEO_VARIANTS,
                spatial_multiple=32,
                min_side=256,
                max_side=1920,
                temporal_stride=17,
                temporal_remainder=5,
                min_frames=124,
                max_frames=345,
            ),
            quantization="mxfp8",
            attention=attn_mode,
            vae_tiling=True,
            enable_vision=True,
            patch_capacities=(256, 1024, 4096),
            text_buckets=(128, 256, 512, 1024, 1536),
            default_steps=DEFAULT_STEPS,
            max_cond_tokens=1536,
            audio_sample_rate=AUDIO_SAMPLE_RATE,
        )
        for attn_mode in ATTENTION_CHOICES
    }
    assert len(identities) == len(ATTENTION_CHOICES)

    # Default variants: 832x480x124 and 480x832x124 share one consolidated denoise profile.
    variants = parse_video_variants(
        DEFAULT_VIDEO_VARIANTS,
        spatial_multiple=32,
        min_side=256,
        max_side=1920,
        temporal_stride=17,
        temporal_remainder=5,
        min_frames=124,
        max_frames=345,
    )
    assert [v.label for v in variants] == ["832x480x124", "480x832x124"]
    for v in variants:
        assert video_variant_latent_frames(v) == 37
        assert video_variant_spatial_patches(v) == 390
        assert video_variant_video_tokens(v) == 14_430
        assert video_variant_audio_latents(v) == 207
        assert video_variant_audio_rows(v) == 414
        assert video_variant_audio_samples(v) == 165_600
        assert video_variant_profile_tokens(v) == 14_844

    # 17n + 5 validation rejects Wan/LTX 4k+1 / 8k+1 counts such as 49 or 121.
    with pytest.raises(UsageError, match="17k \\+ 5"):
        parse_video_variants(
            "832x480x121",
            spatial_multiple=32,
            min_side=256,
            max_side=1920,
            temporal_stride=17,
            temporal_remainder=5,
            min_frames=22,
            max_frames=345,
        )

    assert max_conditioning_tokens(512, enable_vision=True) == 1536
    assert max_conditioning_tokens(512, enable_vision=False) == 512
    assert encode_input_buckets(512, enable_vision=True) == (128, 256, 512, 1024, 1536)
    assert encode_input_buckets(512, enable_vision=False) == (128, 256, 512)

    # Allow patterns keep root Diffusers components and exclude duplicate FL2VA/Ref2VA/transformer_ref.
    def _allowed(rel_path: str) -> bool:
        return any(fnmatch(rel_path, pat) for pat in MINIMAX_H3_ALLOW_PATTERNS)

    for required in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "audio_scheduler/scheduler_config.json",
        "tokenizer/tokenizer.json",
        "processor/preprocessor_config.json",
        "text_encoder/model-00001-of-00014.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
        "audio_vae/diffusion_pytorch_model.safetensors",
    ):
        assert _allowed(required), f"expected {required} to be allowed"
    for excluded in (
        "FL2VA/dit/model.safetensors",
        "Ref2VA/dit/model.safetensors",
        "transformer_ref/diffusion_pytorch_model-00001-of-00014.safetensors",
    ):
        assert not _allowed(excluded), f"expected {excluded} to be excluded"

    # Memory planning reflects quantization choice cleanly.
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint)
    base_bytes = model.checkpoint.device_bytes
    bf16_bytes = MiniMaxH3Parameters(quantization="bf16").adjust_weights_bytes(base_bytes, ctx)
    dit_bytes = MiniMaxH3Parameters(quantization="mxfp8_dit").adjust_weights_bytes(base_bytes, ctx)
    mxfp8_bytes = MiniMaxH3Parameters(quantization="mxfp8").adjust_weights_bytes(base_bytes, ctx)
    assert mxfp8_bytes < dit_bytes < bf16_bytes
    assert mxfp8_bytes < (85 << 30)  # Fits comfortably on one 96 GiB GPU.


def test_minimax_h3_chat_template_renders_t2va_and_fl2va():
    tmpl = Environment().from_string(MINIMAX_H3_CHAT_TEMPLATE)
    t2va = tmpl.render(messages=[{"role": "user", "content": "Ocean waves crashing on dark cliffs."}])
    assert t2va == "Ocean waves crashing on dark cliffs."

    fl2va = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "text", "text": "The camera pans slowly upward."},
                ],
            }
        ]
    )
    assert fl2va == "<Picture 1>: <|vision_start|><|image_pad|><|vision_end|>The camera pans slowly upward."


def test_minimax_h3_auto_flow_shift_and_scheduler_parity():
    # Auto flow_shift (-1.0) selects 6.0 at steps==4 and 12.0 otherwise; explicit positive values win.
    assert resolve_video_flow_shift_on_device(torch.tensor([-1.0]), torch.tensor([4])).item() == pytest.approx(
        AUTO_FLOW_SHIFT_4STEP
    )
    assert resolve_video_flow_shift_on_device(torch.tensor([0.0]), torch.tensor([4])).item() == pytest.approx(
        AUTO_FLOW_SHIFT_4STEP
    )
    assert resolve_video_flow_shift_on_device(torch.tensor([-1.0]), torch.tensor([8])).item() == pytest.approx(
        AUTO_FLOW_SHIFT_BASE
    )
    assert resolve_video_flow_shift_on_device(torch.tensor([-1.0]), torch.tensor([50])).item() == pytest.approx(
        AUTO_FLOW_SHIFT_BASE
    )
    assert resolve_video_flow_shift_on_device(torch.tensor([9.5]), torch.tensor([4])).item() == pytest.approx(9.5)
    assert resolve_video_flow_shift_on_device(torch.tensor([25.0]), torch.tensor([4])).item() == pytest.approx(20.0)

    # Exact parity against upstream Diffusers MiniMaxH3Scheduler across 4, 8, and 50 steps.
    torch.manual_seed(0)
    for steps, shift in ((4, 6.0), (8, 12.0), (50, 12.0), (4, 3.0), (50, 3.0)):
        ref_sched = MiniMaxH3Scheduler(shift=shift, stochastic_sampling=False, euler_update_form="blend")
        ref_sched.set_timesteps(steps + 1)
        x_ref = torch.randn((1, 8, 16), dtype=torch.float32)
        x_ours = x_ref.clone()
        for k in range(steps):
            vel = torch.randn_like(x_ref)
            t_ours, s_cur, s_nxt = minimax_h3_sigma_pair_on_device(
                torch.tensor([k], dtype=torch.int32),
                torch.tensor([steps], dtype=torch.int32),
                torch.tensor([shift], dtype=torch.float32),
            )
            assert torch.allclose(t_ours.squeeze(), ref_sched.timesteps[k].float(), atol=1e-6, rtol=0.0)
            x_ref = ref_sched.step(vel, ref_sched.timesteps[k], x_ref, return_dict=False)[0]
            x_ours = minimax_h3_euler_blend_step(x_ours, vel, t_ours, s_cur, s_nxt)
            assert torch.allclose(x_ours, x_ref, atol=1e-5, rtol=0.0)


def test_minimax_h3_text_encoder_matches_qwen3vl_and_refiner_for_t2va_and_fl2va():
    text_encoder, transformer, _, _ = _build_tiny_minimax_h3_modules(
        dtype=torch.float32,
        vocab_size=64,
        num_text_layers=5,
        aligned_128=False,
    )
    output_layer = 4
    v_start, img_pad, v_end = 60, 62, 61
    wrapper = MiniMaxH3TextEncoder(
        text_encoder,
        transformer,
        output_layer=output_layer,
        vision_start_token_id=v_start,
        image_token_id=img_pad,
        vision_end_token_id=v_end,
        num_deepstack=3,
    ).eval()
    assert len(wrapper.layers) == output_layer

    # 1. T2VA parity with padded bucket tail (`live_len=6 < seq_len=10 < max_cond_tokens=14`).
    input_ids = torch.tensor([5, 7, 9, 11, 13, 15, 0, 0, 0, 0], dtype=torch.long)
    live_len = torch.tensor([6], dtype=torch.int32)
    with torch.no_grad():
        actual, tags, out_len = wrapper(input_ids, live_len, max_cond_tokens=14)
        ref_h = text_encoder.model(
            input_ids=input_ids[:6].unsqueeze(0),
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states[output_layer]
        ref_refined = transformer.token_refiner(transformer.context_embedder(ref_h))

    assert out_len.item() == 6
    assert actual.shape == (1, 14, 32)
    assert torch.allclose(actual[:, :6], ref_refined, atol=1e-5, rtol=0.0)
    assert torch.equal(actual[:, 6:], torch.zeros_like(actual[:, 6:]))
    assert torch.equal(tags, torch.full((1, 14), MINIMAX_H3_TEXT_TAG, dtype=torch.int32))

    # 2. FL2VA parity with vision features + 3 deepstack layers + 3-D mRoPE + vision modality tags.
    # Sequence: [tok3, <|vision_start|>, <|image_pad|>, <|image_pad|>, <|vision_end|>, tok8, pad, pad].
    fl2va_ids = torch.tensor([3, v_start, img_pad, img_pad, v_end, 8, 0, 0], dtype=torch.long)
    vis_indices = torch.tensor([-1, -1, 0, 1, -1, -1, -1, -1], dtype=torch.int32)
    prefill_pos = torch.tensor(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [3, 3, 3], [4, 4, 4], [0, 0, 0], [0, 0, 0]],
        dtype=torch.int32,
    )
    vit_features = torch.randn((4, 4 * 32), dtype=torch.float32)  # [merged, ds0, ds1, ds2].
    with torch.no_grad():
        actual_v, tags_v, out_len_v = wrapper(
            fl2va_ids,
            torch.tensor([6], dtype=torch.int32),
            prefill_positions=prefill_pos,
            vision_token_indices=vis_indices,
            vit_features=vit_features,
            has_ref_image=torch.tensor([True]),
            max_cond_tokens=10,
        )
        # Reference forward through Qwen3VLTextModel with inputs_embeds + deepstack_visual_embeds + 3-D position_ids.
        lm = text_encoder.model.language_model
        ref_embeds = lm.embed_tokens(fl2va_ids[:6].unsqueeze(0)).clone()
        ref_embeds[0, 2] = vit_features[0, :32]
        ref_embeds[0, 3] = vit_features[1, :32]
        visual_pos_masks = torch.tensor([[False, False, True, True, False, False]])
        deepstack_list = [
            vit_features[:2, 32:64],
            vit_features[:2, 64:96],
            vit_features[:2, 96:128],
        ]
        ref_out = lm(
            inputs_embeds=ref_embeds,
            position_ids=prefill_pos[:6].to(torch.long).transpose(0, 1).unsqueeze(1),
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_list,
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states[output_layer]
        ref_v_refined = transformer.token_refiner(transformer.context_embedder(ref_out))

    assert out_len_v.item() == 6
    assert torch.allclose(actual_v[:, :6], ref_v_refined, atol=1e-5, rtol=0.0)
    assert torch.equal(actual_v[:, 6:], torch.zeros_like(actual_v[:, 6:]))
    expected_tags = torch.tensor(
        [[1, 0, 0, 0, 0, 1, 1, 1, 1, 1]],
        dtype=torch.int32,
    )
    assert torch.equal(tags_v, expected_tags)


@pytest.mark.parametrize("has_ref", [False, True])
def test_minimax_h3_denoiser_matches_diffusers_transformer_t2va_and_fl2va(has_ref: bool):
    _, transformer, _, _ = _build_tiny_minimax_h3_modules(
        dtype=torch.float32,
        vocab_size=64,
        num_text_layers=4,
        aligned_128=False,
    )
    # 64x32x22: T_lat = 7 (17*1 + 5 = 22 -> 5*1 + 2 = 7), H_lat = 2, W_lat = 4 -> 2 spatial patches/frame -> 14 video tokens.
    variant = VideoVariant(width=64, height=32, frames=22)
    max_cond = 8
    denoiser = MiniMaxH3Denoiser(
        transformer,
        variants=(variant,),
        max_cond_tokens=max_cond,
        attention="bf16",
    ).eval()

    live_text = 5
    raw_text = torch.randn((1, live_text, 32), dtype=torch.float32)
    refined_live = transformer.token_refiner(transformer.context_embedder(raw_text))
    cond_padded = F.pad(refined_live, (0, 0, 0, max_cond - live_text))
    text_tags_live = (
        torch.tensor([1, 0, 0, 0, 1], dtype=torch.long)
        if has_ref
        else torch.full((live_text,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    )
    text_tags_padded = F.pad(text_tags_live.to(torch.int32), (0, max_cond - live_text), value=MINIMAX_H3_TEXT_TAG)

    v_lat = torch.randn((1, denoiser.video_tokens, denoiser.video_patch_dim), dtype=torch.float32)
    a_lat = torch.randn((1, denoiser.audio_rows, denoiser.audio_channels_dim), dtype=torch.float32)
    ref_f0 = torch.randn((1, denoiser.keyframe_tokens, denoiser.video_patch_dim), dtype=torch.float32)
    kf_noise = torch.randn_like(ref_f0)

    t_video = torch.tensor([0.35], dtype=torch.float32)
    t_audio = torch.tensor([0.55], dtype=torch.float32)

    with torch.no_grad():
        v_vel_ours, a_vel_ours = denoiser.predict_velocities(
            v_lat,
            a_lat,
            cond_padded,
            text_tags_padded.unsqueeze(0),
            torch.tensor([live_text], dtype=torch.int32),
            t_video,
            t_audio,
            ref_first_frame=ref_f0,
            has_ref_image=torch.tensor([int(has_ref)], dtype=torch.int32),
            keyframe_noise=kf_noise,
        )

        # Build exact upstream packed sequence layout for MiniMaxH3Transformer3DModel.
        frame_grid, width_grid = _frame_position_grid(2, 4, 2, 2)
        t_pos = torch.zeros((live_text, 3), dtype=torch.float32)
        t_pos[:, 0] = torch.arange(live_text, dtype=torch.float32)

        v_pos = torch.empty((denoiser.num_latent_frames, denoiser.keyframe_tokens, 3), dtype=torch.float32)
        v_pos[:, :, 0] = _temporal_position_grid(denoiser.num_latent_frames, float(live_text))[:, None].float()
        v_pos[:, :, 1:] = frame_grid[None].float()
        v_pos = v_pos.reshape(-1, 3)

        a_pos = torch.zeros((denoiser.audio_rows, 3), dtype=torch.float32)
        a_pos[:, 0] = (
            torch.arange(denoiser.num_audio_latents, dtype=torch.float32).repeat(AUDIO_CHANNELS) + float(live_text)
        )
        a_pos[: denoiser.num_audio_latents, 2] = float(width_grid[0])
        a_pos[denoiser.num_audio_latents :, 2] = float(width_grid[-1])

        if has_ref:
            k_pos = torch.zeros((denoiser.keyframe_tokens, 3), dtype=torch.float32)
            k_pos[:, 0] = float(live_text)
            k_pos[:, 1:] = frame_grid.float()
            pos_all = torch.cat((t_pos, k_pos, v_pos, a_pos), dim=0)
            tags_all = torch.cat(
                (
                    text_tags_live,
                    torch.full((denoiser.keyframe_tokens,), MINIMAX_H3_VIDEO_TAG, dtype=torch.long),
                    torch.full((denoiser.video_tokens,), MINIMAX_H3_VIDEO_TAG, dtype=torch.long),
                    torch.full((denoiser.audio_rows,), MINIMAX_H3_AUDIO_TAG, dtype=torch.long),
                )
            )
            t_idx_all = torch.cat(
                (
                    torch.zeros((live_text,), dtype=torch.long),
                    torch.full((denoiser.keyframe_tokens,), 2, dtype=torch.long),
                    torch.zeros((denoiser.video_tokens,), dtype=torch.long),
                    torch.ones((denoiser.audio_rows,), dtype=torch.long),
                )
            )
            text_indices = torch.arange(0, live_text, dtype=torch.long)
            video_indices = torch.arange(live_text, live_text + denoiser.keyframe_tokens + denoiser.video_tokens, dtype=torch.long)
            audio_indices = torch.arange(
                live_text + denoiser.keyframe_tokens + denoiser.video_tokens,
                pos_all.shape[0],
                dtype=torch.long,
            )
            noised_ref = KEYFRAME_NOISE_AUG * ref_f0 + (1.0 - KEYFRAME_NOISE_AUG) * kf_noise
            hidden_in = torch.cat((noised_ref, v_lat), dim=1)
            timesteps = torch.tensor([t_video.item(), t_audio.item(), max(t_video.item(), KEYFRAME_NOISE_AUG)])
        else:
            pos_all = torch.cat((t_pos, v_pos, a_pos), dim=0)
            tags_all = torch.cat(
                (
                    text_tags_live,
                    torch.full((denoiser.video_tokens,), MINIMAX_H3_VIDEO_TAG, dtype=torch.long),
                    torch.full((denoiser.audio_rows,), MINIMAX_H3_AUDIO_TAG, dtype=torch.long),
                )
            )
            t_idx_all = torch.cat(
                (
                    torch.zeros((live_text,), dtype=torch.long),
                    torch.zeros((denoiser.video_tokens,), dtype=torch.long),
                    torch.ones((denoiser.audio_rows,), dtype=torch.long),
                )
            )
            text_indices = torch.arange(0, live_text, dtype=torch.long)
            video_indices = torch.arange(live_text, live_text + denoiser.video_tokens, dtype=torch.long)
            audio_indices = torch.arange(live_text + denoiser.video_tokens, pos_all.shape[0], dtype=torch.long)
            hidden_in = v_lat
            timesteps = torch.tensor([t_video.item(), t_audio.item()])

        v_vel_ref_all, a_vel_ref = transformer(
            hidden_states=hidden_in,
            audio_hidden_states=a_lat,
            encoder_hidden_states=raw_text,
            timestep=timesteps,
            timestep_indices=t_idx_all,
            token_tags=tags_all,
            position_ids=pos_all,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            return_dict=False,
        )
        v_vel_ref = v_vel_ref_all[:, denoiser.keyframe_tokens :] if has_ref else v_vel_ref_all

    assert torch.allclose(v_vel_ours, v_vel_ref, atol=1e-5, rtol=0.0)
    assert torch.allclose(a_vel_ours, a_vel_ref, atol=1e-5, rtol=0.0)


def test_minimax_h3_audio_video_decoder_and_weight_norm_folding_parity():
    _, _, vae, audio_vae = _build_tiny_minimax_h3_modules(dtype=torch.float32, aligned_128=False)
    vae.disable_tiling()
    variant = VideoVariant(width=64, height=32, frames=22)

    packed_v = torch.randn((1, 7 * 2, 16), dtype=torch.float32)
    packed_a = torch.randn((1, 37 * 2, 8), dtype=torch.float32)

    # Compare audio decoder output BEFORE vs AFTER folding weight_norm and dropping encoder.
    z_a = unpack_minimax_audio_latents(packed_a, num_audio_latents=37, audio_channels=2)
    a_mean = torch.tensor(audio_vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1)
    a_std = torch.tensor(audio_vae.config.latents_std, dtype=torch.float32).view(1, -1, 1)
    with torch.no_grad():
        wav_before = audio_vae.decode(z_a * a_std + a_mean, return_dict=False)[0]

    folded = fold_minimax_audio_decoder_and_drop_encoder(audio_vae)
    assert folded > 0
    assert audio_vae.encoder is None
    assert audio_vae.pre_block is None
    assert audio_vae.mean_proj is None
    assert audio_vae.logs_proj is None

    decoder = MiniMaxH3AudioVideoDecoder(vae, audio_vae, variant=variant).eval()
    with torch.no_grad():
        nv12_actual, pcm_actual = decoder(packed_v, packed_a)

        z_v = unpatchify_minimax_video_latents(
            packed_v, num_latent_frames=7, latent_height=2, latent_width=4, latent_channels=4
        )
        v_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
        v_std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)
        rgb = vae.decode(z_v * v_std + v_mean, return_dict=False)[0]
        p_mean = torch.tensor(IMAGENET_PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        p_std = torch.tensor(IMAGENET_PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        nv12_expected = zero_one_rgb_to_nv12_bt709_limited((rgb * p_std + p_mean).clamp(0.0, 1.0))

    assert nv12_actual.shape == (1, 22, 48, 64)
    assert nv12_actual.dtype == torch.uint8
    assert torch.equal(nv12_actual, nv12_expected)

    assert pcm_actual.shape == (1, 2, 37 * 800)
    assert pcm_actual.dtype == torch.float32
    assert torch.allclose(pcm_actual, wav_before.permute(1, 0, 2), atol=1e-5, rtol=0.0)


def test_minimax_h3_vision_encoder_single_frame_vae_matches_encode_vae_condition():
    text_encoder, _, vae, _ = _build_tiny_minimax_h3_modules(dtype=torch.float32, aligned_128=False)
    vae.disable_tiling()
    encoder = MiniMaxH3VisionEncoder(
        text_encoder.model.visual,
        vae,
        patch_capacity=16,
        canvases=((64, 32),),
        max_spatial_patches=2,
        features_per_request=4,
        encode_seed=KEYFRAME_ENCODE_SEED,
    ).eval()

    # Create a 64x32 uint8 RGB image (4x2 patches of 16x16 = 8 patches).
    torch.manual_seed(9)
    rgb_u8 = torch.randint(0, 256, (1, 3, 32, 64), dtype=torch.uint8)
    rgb_m11 = (rgb_u8.float() / 255.0 - 0.5) / 0.5  # [-1, 1]

    # Pack into 8 Qwen-layout 16x16x2 patches + 8 padded rows.
    pixels = torch.zeros((16, 3 * 2 * 16 * 16), dtype=torch.float32)
    pos_ids = torch.zeros((16, 2), dtype=torch.int64)
    interp_idx = torch.zeros((16, 4), dtype=torch.int64)
    interp_w = torch.zeros((16, 4), dtype=torch.float32)
    interp_w[:8, 0] = 1.0
    p_idx = 0
    for r in range(2):
        for c in range(4):
            patch = rgb_m11[0, :, r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16]
            patch_t2 = patch.unsqueeze(1).expand(3, 2, 16, 16).contiguous()
            pixels[p_idx] = patch_t2.reshape(-1)
            pos_ids[p_idx, 0] = r
            pos_ids[p_idx, 1] = c
            p_idx += 1

    meta = Cosmos3VisionMetadata(
        interpolation_indices=interp_idx,
        interpolation_weights=interp_w,
        position_ids=pos_ids,
        cu_seqlens=torch.tensor([0, 8], dtype=torch.int32),
        num_patches=torch.tensor([8], dtype=torch.int32),
    )

    with torch.no_grad():
        vit_out, ref_latents = encoder(pixels, meta)
        ref_expected_5d = encode_vae_condition(
            vae,
            rgb_u8.unsqueeze(2),
            IMAGENET_PIXEL_MEAN,
            IMAGENET_PIXEL_STD,
            encode_seed=KEYFRAME_ENCODE_SEED,
        )
        ref_expected_packed = patchify_minimax_video_latents(ref_expected_5d, (1, 2, 2))

    assert vit_out.shape == (4, 4 * 32)
    assert torch.equal(vit_out[2:], torch.zeros_like(vit_out[2:]))
    assert ref_latents.shape == (1, 2, 16)
    assert torch.allclose(ref_latents, ref_expected_packed, atol=1e-4, rtol=0.0)


def test_minimax_h3_weight_declaration_coverage_and_streaming_loaders(tmp_path: Path):
    text_encoder, transformer, vae, audio_vae = _build_tiny_minimax_h3_modules(
        dtype=torch.bfloat16,
        vocab_size=64,
        num_text_layers=4,
        aligned_128=False,
    )
    fold_minimax_audio_decoder_and_drop_encoder(audio_vae)
    text_stage = MiniMaxH3TextEncoder(text_encoder, transformer, output_layer=3)

    decl = declare_minimax_h3_weights(
        text_stage,
        transformer,
        vae,
        audio_vae,
        visual=text_encoder.model.visual,
        include_vae_encoder=True,
    )
    req = weight_payload_request(decl)
    assert req is not None
    views = req["views"]
    names = [v["name"] for v in views]
    addrs = [v["address"] for v in views]
    assert len(names) == len(set(names))
    assert len(addrs) == len(set(addrs))

    addr_set = set(addrs)
    # Active parameters and audio filter buffers must all be covered.
    for p in text_stage.embed_tokens.parameters():
        assert p.data_ptr() in addr_set
    for p in text_stage.layers.parameters():
        assert p.data_ptr() in addr_set
    for p in text_encoder.model.visual.parameters():
        assert p.data_ptr() in addr_set
    for p in transformer.parameters():
        assert p.data_ptr() in addr_set
    for p in vae.parameters():
        assert p.data_ptr() in addr_set
    for p in audio_vae.parameters():
        assert p.data_ptr() in addr_set
    filter_bufs = [
        b
        for sub in audio_vae.decoder.modules()
        if f"{type(sub).__module__}.{type(sub).__qualname__}" in MODULE_BUFFER_FIELDS
        for b in sub._buffers.values()
        if b is not None
    ]
    assert filter_bufs
    for buf in filter_bufs:
        assert buf.data_ptr() in addr_set

    # Dropped layers, final norm, and lm_head must NEVER leak into declared weight views.
    for p in text_encoder.model.language_model.layers[3].parameters():
        assert p.data_ptr() not in addr_set
    for p in text_encoder.model.language_model.norm.parameters():
        assert p.data_ptr() not in addr_set
    for p in text_encoder.lm_head.parameters():
        assert p.data_ptr() not in addr_set

    # Verify streaming loaders reproduce exact CPU tensors while dropping unused tail layers.
    te_dir = tmp_path / "text_encoder"
    tr_dir = tmp_path / "transformer"
    te_dir.mkdir()
    tr_dir.mkdir()
    (te_dir / "config.json").write_text(text_encoder.config.to_json_string(), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in text_encoder.state_dict().items()}, str(te_dir / "model.safetensors"))
    (tr_dir / "config.json").write_text(json.dumps(dict(transformer.config)), encoding="utf-8")
    save_file(
        {k: v.contiguous() for k, v in transformer.state_dict().items()},
        str(tr_dir / "diffusion_pytorch_model.safetensors"),
    )

    loaded_te = load_minimax_h3_text_encoder_streaming(
        te_dir, device="cpu", dtype=torch.bfloat16, quantization="bf16", enable_vision=True, output_layer=3
    )
    assert len(loaded_te.model.language_model.layers) == 3
    assert loaded_te.model.language_model.norm is None
    assert not hasattr(loaded_te, "lm_head")
    assert torch.equal(
        loaded_te.model.language_model.layers[2].self_attn.q_proj.weight,
        text_encoder.model.language_model.layers[2].self_attn.q_proj.weight,
    )

    loaded_tr = load_minimax_h3_transformer_streaming(
        tr_dir, device="cpu", dtype=torch.bfloat16, quantization="bf16"
    )
    assert loaded_tr.proj_in.weight.dtype == torch.float32
    assert loaded_tr.audio_proj_out.weight.dtype == torch.float32
    assert loaded_tr.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.bfloat16
    assert torch.equal(loaded_tr.proj_in.weight, transformer.proj_in.weight)


def test_minimax_h3_frontend_and_token_ids(tmp_path: Path):
    tok_dir, proc_dir, cfg_dir = _build_synthetic_minimax_h3_tokenizer_and_processor(tmp_path, vocab_size=64)
    v_start, img_id, v_end = extract_minimax_h3_token_ids(tok_dir, vocab_size=64)
    assert (v_start, img_id, v_end) == (60, 62, 61)

    frontend, assets = prepare_minimax_h3_frontend_and_assets(
        tok_dir,
        processor_dir=proc_dir,
        model_config_dir=cfg_dir,
        enable_vision=True,
    )
    assert "image" in frontend
    assert frontend["image"]["qwen"]["image_token_id"] == 62
    assert frontend["image"]["qwen"]["max_pixels"] == 768 * 1344
    assert "chat_template" in assets


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for FlashInfer MXFP8")
def test_flashinfer_mxfp8_chunked_quant_and_shared_activation_parity():
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip("FlashInfer MXFP8 requires SM120+")

    import flashinfer

    device = torch.device("cuda:0")
    torch.manual_seed(31)
    w = torch.randn((512, 256), dtype=torch.bfloat16, device=device)
    b = torch.randn((512,), dtype=torch.bfloat16, device=device)

    # Chunked quantization (128-row chunks) must be bit-identical to whole-matrix flashinfer.mxfp8_quantize.
    q_vals_chunked, q_sf_chunked = quantize_bf16_linear_as_flashinfer_mxfp8(w, rows_per_chunk=128)
    q_vals_full, q_sf_full = flashinfer.mxfp8_quantize(w, is_sf_swizzled_layout=True)
    assert torch.equal(q_vals_chunked.view(torch.uint8), q_vals_full.view(torch.uint8))
    assert torch.equal(q_sf_chunked, q_sf_full.view(torch.uint8).reshape(-1))

    x = torch.randn((2, 33, 256), dtype=torch.bfloat16, device=device)
    ref = F.linear(x, w, b)

    fi_mxfp8 = FlashInferMXFP8Linear(q_vals_chunked, q_sf_chunked, bias=b, backend="b12x")

    with torch.no_grad():
        out_mxfp8 = fi_mxfp8(x)
        a_fp8, a_sf = flashinfer.mxfp8_quantize(x.reshape(-1, 256).contiguous(), is_sf_swizzled_layout=True)
        out_mxfp8_shared = fi_mxfp8.forward_quantized(a_fp8, a_sf, leading_shape=(2, 33))

    assert torch.equal(out_mxfp8, out_mxfp8_shared)
    assert F.cosine_similarity(ref.flatten().float(), out_mxfp8.flatten().float(), dim=0).item() > 0.998


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for SM120 attention backends")
@pytest.mark.parametrize(
    ("attention", "min_cos"),
    [
        ("skip-sparse", 0.995),
        ("trtllm", 0.995),
        ("sa3", 0.985),
    ],
)
def test_minimax_h3_denoiser_sm120_attention_backends_parity(attention: str, min_cos: float):
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip("SM120 attention backends require SM120+")

    device = torch.device("cuda:0")
    _, transformer, _, _ = _build_tiny_minimax_h3_modules(dtype=torch.bfloat16, aligned_128=True)
    transformer = transformer.to(device).eval()
    for fp32_attr in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out", "rope"):
        getattr(transformer, fp32_attr).to(torch.float32)

    variant = VideoVariant(width=64, height=32, frames=22)
    # Large max_cond_tokens with small live_text exercises ragged omission (`skip-sparse`) and
    # LSE tail cancellation (`trtllm` and `sa3`).
    denoiser_fast = MiniMaxH3Denoiser(
        transformer,
        variants=(variant,),
        max_cond_tokens=128,
        attention=attention,
    ).to(device).eval()
    denoiser_bf16 = MiniMaxH3Denoiser(
        transformer, variants=(variant,), max_cond_tokens=128, attention="bf16"
    ).to(device).eval()

    torch.manual_seed(41)
    v_lat = torch.randn((1, denoiser_fast.video_tokens, denoiser_fast.video_patch_dim), dtype=torch.float32, device=device)
    a_lat = torch.randn((1, denoiser_fast.audio_rows, denoiser_fast.audio_channels_dim), dtype=torch.float32, device=device)
    cond = torch.zeros((1, 128, 128), dtype=torch.bfloat16, device=device)
    cond[:, :12] = torch.randn((1, 12, 128), dtype=torch.bfloat16, device=device)
    tags = torch.full((1, 128), MINIMAX_H3_TEXT_TAG, dtype=torch.int32, device=device)
    t_len = torch.tensor([12], dtype=torch.int32, device=device)
    t_v = torch.tensor([0.4], dtype=torch.float32, device=device)
    t_a = torch.tensor([0.6], dtype=torch.float32, device=device)

    with torch.no_grad():
        vv_fast, av_fast = denoiser_fast.predict_velocities(v_lat, a_lat, cond, tags, t_len, t_v, t_a)
        vv_ref, av_ref = denoiser_bf16.predict_velocities(v_lat, a_lat, cond, tags, t_len, t_v, t_a)

    cos_v = F.cosine_similarity(vv_fast.flatten(), vv_ref.flatten(), dim=0).item()
    cos_a = F.cosine_similarity(av_fast.flatten(), av_ref.flatten(), dim=0).item()
    assert cos_v > min_cos, f"SM120 {attention} video velocity cosine too low: {cos_v}"
    assert cos_a > min_cos, f"SM120 {attention} audio velocity cosine too low: {cos_a}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for MiniMax-H3 graph capture")
@pytest.mark.parametrize(
    ("quantization", "attention"),
    [
        ("bf16", "skip-sparse"),
        ("mxfp8", "skip-sparse"),
        ("mxfp8", "trtllm"),
        ("mxfp8", "sa3"),
    ],
)
def test_minimax_h3_cuda_graph_prepare_replay_t2va_and_fl2va(tmp_path: Path, quantization: str, attention: str):
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12 and quantization != "bf16":
        pytest.skip("FlashInfer MXFP8 requires SM120+")

    tok_dir, proc_dir, cfg_dir = _build_synthetic_minimax_h3_tokenizer_and_processor(
        tmp_path / f"tok_{quantization}_{attention}", vocab_size=64
    )
    text_encoder, transformer, vae, audio_vae = _build_tiny_minimax_h3_modules(
        dtype=torch.bfloat16,
        vocab_size=64,
        num_text_layers=4,
        aligned_128=True,
    )

    params = MiniMaxH3Parameters(
        video_variants=DiffusionVideoVariantsParameters(
            catalog="64x32x22,32x64x22",
            spatial_multiple=32,
            min_side=32,
            max_side=256,
            temporal_stride=17,
            temporal_remainder=5,
            min_frames=22,
            max_frames=39,
        ),
        steps=4,
        max_text_tokens=64,
        quantization=quantization,
        attention=attention,
        vae_tiling=False,
        max_concurrency=2,
        vision=VisionParameters(),
    )
    cfg = PreparationConfig(parameters=params, retain_graphs=True)
    prepared = prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        audio_vae=audio_vae,
        tokenizer_dir=tok_dir,
        processor_dir=proc_dir,
        model_config_dir=cfg_dir,
        config=cfg,
        output_layer=3,
        text_buckets=(16, 32),
        patch_capacities=(16, 32),
        features_per_request=8,
    )

    # 1. Verify quantization layout matches specification.
    if quantization == "mxfp8":
        assert isinstance(transformer.transformer_blocks[0].attn.to_q, FlashInferMXFP8Linear)
        assert isinstance(transformer.transformer_blocks[0].ff.net[2], FlashInferMXFP8Linear)
        assert isinstance(transformer.transformer_blocks[0].adaln_proj.linear, torch.nn.Linear)
        assert transformer.transformer_blocks[0].adaln_proj.linear.weight.dtype == torch.bfloat16
        assert isinstance(transformer.token_refiner.refiner_blocks[0].attn.to_q, torch.nn.Linear)
        assert transformer.token_refiner.refiner_blocks[0].attn.to_q.weight.dtype == torch.bfloat16
        assert isinstance(text_encoder.model.language_model.layers[0].self_attn.q_proj, FlashInferMXFP8Linear)
    else:
        assert not any(isinstance(m, FlashInferMXFP8Linear) for m in transformer.modules())

    # 2. Verify contract declares core_parameters flow_shift & audio_flow_shift + NV12 & PCM outputs.
    contract = prepared.server_config["model_contract"]
    param_map = {p["name"]: p for p in contract["core_parameters"]}
    assert param_map["flow_shift"]["default_value"] == pytest.approx(DEFAULT_FLOW_SHIFT)
    assert param_map["audio_flow_shift"]["default_value"] == pytest.approx(DEFAULT_AUDIO_FLOW_SHIFT)
    assert "denoise_b1_p88" in prepared.graphs  # 14 video + 74 audio rows = 88!
    assert "decode_b1_64x32x22" in prepared.graphs
    assert "decode_b1_32x64x22" in prepared.graphs
    assert "vision_p16" in prepared.graphs
    assert prepared.server_config["reserve_bytes"] == NVENC_RESERVE_BYTES
    assert prepared.memory_report["attention"] == attention

    # 3. Verify zero-sync CUDA graph replay for both T2VA and FL2VA plus live_rows == 0 isolation.
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    arena = prepared.resources[0].arena

    def _replay_zero_sync(graph_name: str) -> None:
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            prepared.graphs[graph_name].replay()
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        torch.cuda.synchronize(device)

    # Run FL2VA: vision -> encode -> 4 denoise steps (auto flow_shift = -1.0 -> 6.0) -> decode.
    bufs["frame_index"].fill_(0)
    bufs["submission_sequence"].fill_(1)
    bufs["vision_slot"].fill_(0)
    bufs["vision_generation"].fill_(7)
    bufs["vision_num_patches"].fill_(8)
    bufs["vision_cu_seqlens"][0] = 0
    bufs["vision_cu_seqlens"][1] = 8
    bufs["vision_feature_offset"].fill_(0)
    bufs["vision_feature_slot"].fill_(0)
    bufs["vision_pixel_values"].zero_()
    bufs["vision_interpolation_indices"].zero_()
    bufs["vision_interpolation_weights"].zero_()
    bufs["vision_interpolation_weights"][:8, 0] = 1.0
    bufs["vision_position_ids"].zero_()
    for idx in range(8):
        bufs["vision_position_ids"][idx, 0] = idx // 4
        bufs["vision_position_ids"][idx, 1] = idx % 4
    _replay_zero_sync("vision_p16")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING

    bufs["submission_sequence"].fill_(2)
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = 0
    bufs["row_generations"][0] = 7
    bufs["request_state_rows"][0, 0] = 1
    bufs["sampling_seed"][0] = 123
    bufs["image_width"][0] = 64
    bufs["image_height"][0] = 32
    bufs["video_frames"][0] = 22
    bufs["diffusion_step_count"][0] = 4
    bufs["token_ids"][:6].copy_(torch.tensor([3, 60, 62, 62, 61, 8], dtype=torch.int32, device=device))
    bufs["query_lengths"][0] = 6
    bufs["vision_token_indices"].fill_(-1)
    bufs["vision_token_indices"][2] = 0
    bufs["vision_token_indices"][3] = 1
    bufs["prefill_positions"].zero_()
    for pos in range(6):
        bufs["prefill_positions"][pos].fill_(pos)
    _replay_zero_sync("encode_b1_t16")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING
    assert arena.slot_view(1, "has_ref_image").item() == 1

    bufs["flow_shift"].fill_(DEFAULT_FLOW_SHIFT)
    bufs["audio_flow_shift"].fill_(DEFAULT_AUDIO_FLOW_SHIFT)
    for step in range(4):
        bufs["submission_sequence"].fill_(3 + step)
        bufs["diffusion_step_index"][0] = step
        _replay_zero_sync("denoise_b1_p88")
        assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING

    bufs["submission_sequence"].fill_(10)
    _replay_zero_sync("decode_b1_64x32x22")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_FINISHED
    nv12 = bufs["nv12_output_64x32x22"]
    pcm = bufs["pcm_output_64x32x22"]
    assert nv12.shape == (1, 22, 48, 64)
    assert pcm.shape == (1, 2, 37 * 800)
    assert torch.isfinite(pcm).all()

    # Verify T2VA replay (no reference image) on the consolidated 32x64x22 variant.
    bufs["submission_sequence"].fill_(11)
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = 0
    bufs["row_generations"][0] = 8
    bufs["request_state_rows"][0, 0] = 1
    bufs["sampling_seed"][0] = 456
    bufs["image_width"][0] = 32
    bufs["image_height"][0] = 64
    bufs["video_frames"][0] = 22
    bufs["diffusion_step_count"][0] = 4
    bufs["token_ids"][:4].copy_(torch.tensor([3, 4, 5, 6], dtype=torch.int32, device=device))
    bufs["query_lengths"][0] = 4
    bufs["vision_feature_slot"].fill_(-1)
    bufs["vision_token_indices"].fill_(-1)
    bufs["prefill_positions"].zero_()
    for pos in range(4):
        bufs["prefill_positions"][pos].fill_(pos)
    _replay_zero_sync("encode_b1_t16")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING
    assert arena.slot_view(1, "has_ref_image").item() == 0

    for step in range(4):
        bufs["submission_sequence"].fill_(12 + step)
        bufs["diffusion_step_index"][0] = step
        _replay_zero_sync("denoise_b1_p88")
        assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING

    bufs["submission_sequence"].fill_(16)
    _replay_zero_sync("decode_b1_32x64x22")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_FINISHED
    nv12_portrait = bufs["nv12_output_32x64x22"]
    pcm_portrait = bufs["pcm_output_32x64x22"]
    assert nv12_portrait.shape == (1, 22, 96, 32)
    assert pcm_portrait.shape == (1, 2, 37 * 800)
    assert torch.isfinite(pcm_portrait).all()

    # Verify live_rows == 0 does not clobber slot 1 state on either encode or denoise.
    saved_prompt = arena.slot_view(1, "prompt_embeds").clone()
    saved_latents = arena.slot_view(1, "latents").clone()
    bufs["submission_sequence"].fill_(17)
    bufs["live_rows"].fill_(0)
    bufs["query_lengths"][0] = 0
    _replay_zero_sync("encode_b1_t16")
    assert torch.equal(arena.slot_view(1, "prompt_embeds"), saved_prompt)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_INACTIVE

    bufs["submission_sequence"].fill_(18)
    bufs["diffusion_step_index"][0] = 0
    _replay_zero_sync("denoise_b1_p88")
    assert torch.equal(arena.slot_view(1, "latents"), saved_latents)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_INACTIVE

    # Verify mismatched vision generation fails closed with STATUS_ERROR.
    bufs["submission_sequence"].fill_(19)
    bufs["live_rows"].fill_(1)
    bufs["row_generations"][0] = 999
    bufs["vision_feature_slot"].fill_(0)
    bufs["query_lengths"][0] = 6
    _replay_zero_sync("encode_b1_t16")
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for core export test")
def test_minimax_h3_synthetic_heliopause_export_and_inspect(tmp_path: Path):
    """Export a tiny MXFP8 (b12x) + skip-sparse MiniMax-H3 core through Heliopause and verify `flare inspect`."""
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip("SM120+ required for FlashInfer MXFP8 and SM120 FP8 attention")

    flare_bin = os.environ.get("FLARE_BIN") or shutil.which("flare")
    if not flare_bin:
        pytest.skip("FLARE_BIN or flare on PATH required for flare inspect verification")

    out_dir = tmp_path / "core_mxfp8"
    pub_file = tmp_path / "publisher.json"
    script = f"""
import json
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import torch
from ignition.parameters import VisionParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
from hyperflare_diffusion_recipes.parameters import DiffusionVideoVariantsParameters
from hyperflare_diffusion_recipes.recipes.minimax_h3.bootstrap import PreparationConfig, prepare_from_modules
from hyperflare_diffusion_recipes.recipes.minimax_h3.recipe import MiniMaxH3Parameters
from tests.test_minimax_h3 import _build_synthetic_minimax_h3_tokenizer_and_processor, _build_tiny_minimax_h3_modules

root = Path({str(tmp_path)!r})
tok_dir, proc_dir, cfg_dir = _build_synthetic_minimax_h3_tokenizer_and_processor(root / "tok", vocab_size=64)
text_encoder, transformer, vae, audio_vae = _build_tiny_minimax_h3_modules(dtype=torch.bfloat16, vocab_size=64, num_text_layers=4, aligned_128=True)
key = Ed25519PrivateKey.generate()
pub_bytes = key.public_key().public_bytes_raw()
pub = Publisher(key, "local-development", "local-development", development=True)
Path({str(pub_file)!r}).write_text(
    json.dumps([{{
        "name": "Local Development",
        "namespace": "local-development",
        "public_key": list(pub_bytes),
        "development": True,
    }}]),
    encoding="utf-8",
)
params = MiniMaxH3Parameters(
    video_variants=DiffusionVideoVariantsParameters(
        catalog="64x32x22",
        spatial_multiple=32,
        min_side=32,
        max_side=256,
        temporal_stride=17,
        temporal_remainder=5,
        min_frames=22,
        max_frames=39,
    ),
    steps=4,
    max_text_tokens=64,
    quantization="mxfp8",
    vae_tiling=False,
    max_concurrency=2,
    vision=VisionParameters(),
)
cfg = PreparationConfig(parameters=params, retain_graphs=True)
cache_dir = root / "cache"
staging_dir = root / "staging"
with ModuleImages() as images, export_options(cache_dir):
    torch.cuda.set_device(0)
    storage = CoreStorage(world=1)
    with storage:
        prepared = prepare_from_modules(
            text_encoder=text_encoder,
            transformer=transformer,
            vae=vae,
            audio_vae=audio_vae,
            tokenizer_dir=tok_dir,
            processor_dir=proc_dir,
            model_config_dir=cfg_dir,
            config=cfg,
            output_layer=3,
            text_buckets=(16,),
            patch_capacities=(16,),
            features_per_request=8,
            core_storage=storage,
        )
    with prepared:
        export_core(prepared, images, storage, Path({str(out_dir)!r}), options={{}}, publisher=pub, staging=staging_dir)
print("EXPORT_OK")
"""
    import sys

    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "EXPORT_OK" in proc.stdout

    inspect_proc = subprocess.run(
        [flare_bin, "inspect", "--all", "--publisher-keys", str(pub_file), "--json", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert inspect_proc.returncode == 0, f"flare inspect failed:\n{inspect_proc.stdout}\n{inspect_proc.stderr}"
    info = json.loads(inspect_proc.stdout)
    assert isinstance(info, dict) and info
    assert MINIMAX_H3_REPOSITORY in inspect_proc.stdout
    assert "flow_shift" in inspect_proc.stdout
    assert "audio_flow_shift" in inspect_proc.stdout

    # Confirm model weights serialize under weights/ rather than leaking into initial-state.safetensors.
    weight_files = list((out_dir / "weights").glob("*.safetensors"))
    assert weight_files
    weights_bytes = sum(p.stat().st_size for p in weight_files)
    init_state_files = list(out_dir.glob("deployments/*/rank-0/initial-state.safetensors"))
    assert len(init_state_files) == 1
    assert init_state_files[0].stat().st_size < weights_bytes // 10
