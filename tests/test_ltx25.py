# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for LTX-2.5 (`/v1/videos` joint Audio+Video T2V + I2V) and `NVFP4Linear` preparation."""

from __future__ import annotations

from dataclasses import replace
from fnmatch import fnmatch
import json
from pathlib import Path

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video
from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
from diffusers.models.autoencoders.vocoder_ltx2 import LTX2VocoderWithBWE
from diffusers.models.condition_embedders import LTX2TextConnectors
from diffusers.models.latent_upscaler.latent_upscaler_ltx2 import LTX2LatentUpsamplerModel
from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2.utils import (
    DISTILLED_SIGMA_VALUES as UPSTREAM_DISTILLED_SIGMA_VALUES,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import (
    MODULE_BUFFER_FIELDS,
    declared_views,
    rebuild_weights_metadata,
    weight_container,
    weight_payload_request,
)
from jinja2 import Environment
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4_unified.configuration_gemma4_unified import (
    Gemma4UnifiedAudioConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    Gemma4UnifiedVisionConfig,
)
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
)

from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear
from hyperflare_diffusion_recipes.components.nv12 import (
    unit_range_rgb_to_nv12_bt709_limited,
)
from hyperflare_diffusion_recipes.components.nvfp4 import (
    NVFP4Linear,
    NVFP4WorkspacePool,
    quantize_module_linears_to_nvfp4,
)
from hyperflare_diffusion_recipes.components.philox import philox_normal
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
from hyperflare_diffusion_recipes.recipes.ltx25.bootstrap import (
    PreparationConfig,
    _ltx25_identity,
    extract_ltx25_token_ids,
    prepare_from_modules,
    prepare_ltx25_frontend_and_assets,
    prune_ltx25_unused_submodules,
)
from hyperflare_diffusion_recipes.recipes.ltx25.model import (
    LTX25AudioVideoDecoder,
    LTX25Denoiser,
    LTX25TextEncoder,
    build_ltx25_distilled_schedule,
    pack_ltx2_audio_latents,
    pack_ltx2_video_latents,
    unpack_ltx2_audio_latents,
    unpack_ltx2_video_latents,
)
from hyperflare_diffusion_recipes.recipes.ltx25.recipe import (
    AUDIO_OUTPUT_SAMPLE_RATE,
    DEFAULT_VIDEO_VARIANTS,
    DISTILLED_SIGMA_VALUES,
    FIXED_DISTILLED_STEPS,
    LTX25_ALLOW_PATTERNS,
    LTX25_CHAT_TEMPLATE,
    LTX25_IMAGE_BREAK_TOKEN,
    LTX25_IMAGE_END_TOKEN,
    LTX25_IMAGE_TOKEN,
    LTX25_REPOSITORY,
    LTX25_REVISION,
    LTX25Parameters,
    NVENC_RESERVE_BYTES,
    RECIPE,
    REFINEMENT_SIGMAS,
    UPSAMPLER_DEVICE_BYTES,
    VIDEO_FPS,
    video_variant_audio_samples,
    video_variant_audio_tokens,
    video_variant_profile_tokens,
    video_variant_video_tokens,
)
from hyperflare_diffusion_recipes.recipes.ltx25.refinement import LatentRefinement, load_upsampler


def _build_synthetic_gemma4_tokenizer_dir(root: Path) -> Path:
    """Create a minimal Gemma 4 tokenizer directory with `<pad>` = 0 and atomic `<|image*>` tokens."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    words = ["cinematic", "ocean", "waves", "crashing", "against", "cliffs", "thunder", "seagulls"]
    for idx, word in enumerate(words, start=4):
        vocab[word] = idx
    for idx in range(4 + len(words), 61):
        vocab[f"tok_{idx}"] = idx
    vocab[LTX25_IMAGE_BREAK_TOKEN] = 61
    vocab[LTX25_IMAGE_END_TOKEN] = 62
    vocab[LTX25_IMAGE_TOKEN] = 63

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(
        [
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            LTX25_IMAGE_TOKEN,
            LTX25_IMAGE_BREAK_TOKEN,
            LTX25_IMAGE_END_TOKEN,
        ]
    )
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": False,
                "add_eos_token": False,
                "clean_up_tokenization_spaces": False,
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
                "padding_side": "left",
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_tiny_ltx25_modules(
    dtype: torch.dtype = torch.bfloat16,
    *,
    include_gemma_vision: bool = True,
) -> tuple[
    Gemma4UnifiedForConditionalGeneration,
    LTX2TextConnectors,
    LTX2VideoTransformer3DModel,
    AutoencoderKLLTX2Video,
    AutoencoderKLLTX2Audio,
    LTX2VocoderWithBWE,
]:
    """Construct tiny 128-aligned LTX-2.5 modules mirroring the production checkpoint structure."""
    torch.manual_seed(11)
    text_cfg = Gemma4UnifiedTextConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        layer_types=["sliding_attention", "full_attention"],
        pad_token_id=0,
    )
    vision_cfg = (
        Gemma4UnifiedVisionConfig(
            patch_size=16,
            pooling_kernel_size=1,
            mm_embed_dim=128,
            mm_posemb_size=64,
            output_proj_dims=128,
        )
        if include_gemma_vision
        else None
    )
    audio_cfg = (
        Gemma4UnifiedAudioConfig(audio_embed_dim=64)
        if include_gemma_vision
        else None
    )
    gemma_cfg = Gemma4UnifiedConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        audio_config=audio_cfg,
        boi_token_id=61,
        eoi_token_id=62,
        image_token_id=63,
        video_token_id=60,
        boa_token_id=58,
        eoa_token_index=59,
        audio_token_id=57,
    )
    text_encoder = Gemma4UnifiedForConditionalGeneration(gemma_cfg).to(dtype).eval()

    # 2 Gemma4 layers + embedding -> 3 hidden states of width 128 -> flattened width 384 (128-aligned).
    connectors = LTX2TextConnectors(
        caption_channels=128,
        text_proj_in_factor=3,
        per_modality_projections=True,
        proj_bias=True,
        rope_type="split",
        video_hidden_dim=128,
        audio_hidden_dim=128,
        video_connector_num_attention_heads=2,
        video_connector_attention_head_dim=64,
        video_connector_num_layers=1,
        video_connector_num_learnable_registers=4,
        video_gated_attn=True,
        audio_connector_num_attention_heads=2,
        audio_connector_attention_head_dim=64,
        audio_connector_num_layers=1,
        audio_connector_num_learnable_registers=4,
        audio_gated_attn=True,
    ).to(dtype).eval()

    transformer = LTX2VideoTransformer3DModel(
        in_channels=16,
        out_channels=16,
        patch_size=1,
        patch_size_t=1,
        num_attention_heads=2,
        attention_head_dim=64,
        cross_attention_dim=128,
        vae_scale_factors=(8, 32, 32),
        gated_attn=True,
        cross_attn_mod=True,
        ff_bias=False,
        audio_in_channels=32,
        audio_out_channels=32,
        audio_patch_size=1,
        audio_patch_size_t=1,
        audio_num_attention_heads=2,
        audio_attention_head_dim=64,
        audio_cross_attention_dim=128,
        audio_scale_factor=4,
        audio_sampling_rate=16000,
        audio_hop_length=160,
        audio_gated_attn=True,
        audio_cross_attn_mod=True,
        audio_ff_bias=True,
        num_layers=2,
        caption_channels=128,
        rope_type="split",
        perturbed_attn=True,
        use_keyframes_abs_pos_embedding=True,
        use_prompt_adaln_single=True,
        use_prompt_embeddings=False,
    ).to(dtype).eval()

    vae = AutoencoderKLLTX2Video(
        in_channels=3,
        out_channels=3,
        latent_channels=16,
        block_out_channels=(16, 32, 64, 64),
        decoder_block_out_channels=(16, 32, 32, 64),
        layers_per_block=(1, 1, 1, 1, 1),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
        spatio_temporal_scaling=(True, True, True, True),
        decoder_spatio_temporal_scaling=(True, True, True, True),
        decoder_inject_noise=(False, False, False, False, False),
        downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
        upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        upsample_residual=(False, False, False, False),
        upsample_factor=(2, 2, 1, 2),
        patch_size=4,
        patch_size_t=1,
        encoder_causal=True,
        decoder_causal=False,
        encoder_spatial_padding_mode="zeros",
        decoder_spatial_padding_mode="zeros",
        spatial_compression_ratio=32,
        temporal_compression_ratio=8,
    ).to(dtype).eval()
    vae.latents_mean.normal_(0.0, 0.1)
    vae.latents_std.uniform_(0.8, 1.2)

    # base_channels == latent_channels * (mel_bins // 4) == 8 * 4 == 32 matching production AudioVAE invariant.
    audio_vae = AutoencoderKLLTX2Audio(
        base_channels=32,
        output_channels=2,
        ch_mult=(1, 2, 4),
        num_res_blocks=1,
        in_channels=2,
        latent_channels=8,
        mel_bins=16,
        sample_rate=16000,
        mel_hop_length=160,
    ).to(dtype).eval()
    audio_vae.latents_mean.normal_(0.0, 0.1)
    audio_vae.latents_std.uniform_(0.8, 1.2)

    vocoder = LTX2VocoderWithBWE(
        in_channels=32,
        hidden_channels=128,
        out_channels=2,
        upsample_kernel_sizes=[11, 4, 4, 4, 4, 4],
        upsample_factors=[5, 2, 2, 2, 2, 2],
        resnet_kernel_sizes=[3],
        resnet_dilations=[[1, 3, 5]],
        bwe_in_channels=32,
        bwe_hidden_channels=64,
        bwe_out_channels=2,
        bwe_upsample_kernel_sizes=[12, 11, 4, 4, 4],
        bwe_upsample_factors=[6, 5, 2, 2, 2],
        bwe_resnet_kernel_sizes=[3],
        bwe_resnet_dilations=[[1, 3, 5]],
        filter_length=64,
        hop_length=80,
        window_length=64,
        num_mel_channels=16,
        input_sampling_rate=16000,
        output_sampling_rate=48000,
    ).to(dtype).eval()
    vocoder.mel_stft.mel_basis.uniform_(0.01, 0.2)
    vocoder.mel_stft.stft_fn.forward_basis.normal_(0.0, 0.05)

    return text_encoder, connectors, transformer, vae, audio_vae, vocoder


def test_ltx25_recipe_parameters_allow_patterns_and_memory_budgets():
    model = resolve("ltx-2.5")
    assert model.recipe.name == "ltx25"
    assert model.checkpoint.repository == LTX25_REPOSITORY
    assert model.checkpoint.revision == LTX25_REVISION
    assert model.recipe.page_tokens == 0
    assert model.recipe.sampling_defaults is None

    def _allowed(rel_path: str) -> bool:
        return any(fnmatch(rel_path, pattern) for pattern in LTX25_ALLOW_PATTERNS)

    for required in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer.json",
        "processor/preprocessor_config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "audio_vae/diffusion_pytorch_model.safetensors",
        "vocoder/diffusion_pytorch_model.safetensors",
        "duration_head/model.safetensors",
        "text_encoder/model-00001-of-00005.safetensors",
        "connectors/config.json",
        "connectors/diffusion_pytorch_model.safetensors.index.json",
        "connectors/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model-00004-of-00004.safetensors",
    ):
        assert _allowed(required), f"expected {required} to match LTX25_ALLOW_PATTERNS"

    for excluded in (
        "transformer_full/diffusion_pytorch_model-00001-of-00008.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00008.safetensors",
        "connectors/diffusion_pytorch_model.safetensors",
        "prompt_enhancer/model-00001-of-00005.safetensors",
        "diffusion_decoder/diffusion_pytorch_model.safetensors",
        "latent_upsampler/diffusion_pytorch_model.safetensors",
        "ltx-2.3-22b-distilled-lora-384.safetensors",
    ):
        assert not _allowed(excluded), f"expected {excluded} to be excluded by LTX25_ALLOW_PATTERNS"

    variants = parse_video_variants(
        DEFAULT_VIDEO_VARIANTS,
        spatial_multiple=32,
        min_side=64,
        max_side=1920,
        temporal_stride=8,
        min_frames=9,
        max_frames=241,
    )
    assert [v.label for v in variants] == [
        "832x480x49",
        "480x832x49",
        "1280x704x49",
        "704x1280x49",
    ]
    assert video_variant_video_tokens(variants[0]) == video_variant_video_tokens(variants[1]) == 2730
    assert video_variant_video_tokens(variants[2]) == video_variant_video_tokens(variants[3]) == 6160
    assert all(video_variant_audio_tokens(v) == 51 for v in variants)
    assert video_variant_profile_tokens(variants[0]) == video_variant_profile_tokens(variants[1]) == 2781
    assert video_variant_profile_tokens(variants[2]) == video_variant_profile_tokens(variants[3]) == 6211
    assert all(video_variant_audio_samples(v) == 98000 for v in variants)

    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint)
    bf16_bytes = LTX25Parameters(quantization="bf16").adjust_weights_bytes(model.checkpoint.device_bytes, ctx)
    mxfp8_bytes = LTX25Parameters(quantization="mxfp8").adjust_weights_bytes(model.checkpoint.device_bytes, ctx)
    nvfp4_bytes = LTX25Parameters(quantization="nvfp4").adjust_weights_bytes(model.checkpoint.device_bytes, ctx)
    assert bf16_bytes > 60 * (1024**3)
    assert nvfp4_bytes < mxfp8_bytes < bf16_bytes
    assert nvfp4_bytes < 24 * (1024**3)  # Fits strictly within 32 GiB RTX 5090 VRAM with >8 GiB headroom.

    with pytest.raises(UsageError, match="fixed 8-step"):
        LTX25Parameters(steps=4).validate(ctx)

    bad_spatial = LTX25Parameters(
        video_variants=DiffusionVideoVariantsParameters(
            catalog="848x480x49",
            spatial_multiple=32,
            temporal_stride=8,
            min_frames=9,
            max_frames=241,
        )
    )
    with pytest.raises(UsageError, match="divisible by 32"):
        bad_spatial.validate(ctx)

    bad_temporal = LTX25Parameters(
        video_variants=DiffusionVideoVariantsParameters(
            catalog="832x480x50",
            spatial_multiple=32,
            temporal_stride=8,
            min_frames=9,
            max_frames=241,
        )
    )
    with pytest.raises(UsageError, match="stride 8"):
        bad_temporal.validate(ctx)


def test_two_stage_planning_and_core_identity(tmp_path: Path):
    model = resolve("ltx-2.5")
    direct = replace(
        RECIPE.parameters, quantization="mxfp8",
        video_variants=replace(RECIPE.parameters.video_variants, catalog="1280x704x49,1280x704x121"),
    )
    staged = replace(direct, two_stage=True)
    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, root=staged)
    staged.validate(ctx)
    assert not direct.two_stage
    manifest = staged.manifest_parameters(ctx)
    assert ("two_stage", ParameterScope.COMBINE, True) in manifest
    assert direct.from_manifest({k: value for k, _, value in manifest}).two_stage
    assert "--two-stage" in staged.reproduction_args(ctx)
    assert "--two-stage" not in direct.reproduction_args(ctx)
    assert staged.adjust_weights_bytes(0, ctx) == direct.adjust_weights_bytes(0, ctx) + UPSAMPLER_DEVICE_BYTES
    costs = staged.adjust_rank_costs(RECIPE.ranks[1], ctx)
    assert costs.graph_bytes >= 10 << 30
    assert costs.vision_slot_bytes >= RECIPE.ranks[1].vision_slot_bytes + 1100 * 128 * 2
    assert costs.state_row_bytes == 14_736_384  # 3,520 coarse tokens, 126 audio tokens, 1,100 reference tokens.

    settings = dict(
        model_id=LTX25_REPOSITORY, variants=staged.video_variants.parsed(), quantization="mxfp8",
        vae_tiling=True, enable_vision=True, patch_capacities=(16,), text_buckets=(32,),
        steps=FIXED_DISTILLED_STEPS, audio_sample_rate=AUDIO_OUTPUT_SAMPLE_RATE,
    )
    assert _ltx25_identity(**settings) == _ltx25_identity(**settings, two_stage=False)
    assert _ltx25_identity(**settings) != _ltx25_identity(**settings, two_stage=True)
    for quantization in ("bf16", "nvfp4"):
        with pytest.raises(UsageError, match="--quantization mxfp8"):
            replace(staged, quantization=quantization).validate(ctx)
    for catalog, reason in (("832x480x49", "divisible"), ("1280x704x129", "budgeted"), ("1280x768x49", "budgeted")):
        with pytest.raises(UsageError, match=reason):
            replace(staged, video_variants=replace(staged.video_variants, catalog=catalog)).validate(ctx)
    with pytest.raises(FileNotFoundError, match="latent_upsampler"):
        load_upsampler(tmp_path)
    (tmp_path / "latent_upsampler").mkdir()
    (tmp_path / "latent_upsampler/diffusion_pytorch_model.safetensors").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_upsampler(tmp_path)


def test_ltx25_jinja_chat_template_and_frontend_assets(tmp_path: Path):
    env = Environment()
    tmpl = env.from_string(LTX25_CHAT_TEMPLATE)

    t2v_rendered = tmpl.render(
        messages=[{"role": "user", "content": "  cinematic ocean waves crashing  "}]
    )
    assert t2v_rendered == "cinematic ocean waves crashing"

    i2v_rendered = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "text", "text": "  ocean waves with thunder  "},
                ],
            }
        ]
    )
    assert i2v_rendered == f"{LTX25_IMAGE_TOKEN}ocean waves with thunder"

    tok_dir = _build_synthetic_gemma4_tokenizer_dir(tmp_path / "tok")
    assert extract_ltx25_token_ids(tok_dir, vocab_size=64) == (63, 61, 62)

    frontend, assets = prepare_ltx25_frontend_and_assets(tok_dir, enable_vision=True)
    assert "max_side_patch_merge" in frontend["image"]
    assert "tokenizer" in assets
    assert "chat_template" in assets

    frontend_no_vis, _ = prepare_ltx25_frontend_and_assets(tok_dir, enable_vision=False)
    assert "image" not in frontend_no_vis


def test_ltx25_distilled_schedule_and_latent_pack_unpack_roundtrip():
    assert tuple(float(s) for s in UPSTREAM_DISTILLED_SIGMA_VALUES) == DISTILLED_SIGMA_VALUES
    sigmas, timesteps = build_ltx25_distilled_schedule()
    assert sigmas.shape == (FIXED_DISTILLED_STEPS + 1,)
    assert timesteps.shape == (FIXED_DISTILLED_STEPS,)
    assert float(sigmas[-1].item()) == 0.0

    ref_sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False)
    ref_sched.set_timesteps(sigmas=list(DISTILLED_SIGMA_VALUES), device="cpu")
    assert torch.allclose(sigmas, ref_sched.sigmas.to(torch.float32), atol=1e-7, rtol=0.0)
    assert torch.allclose(timesteps, ref_sched.timesteps.to(torch.float32), atol=1e-5, rtol=0.0)

    v_lat = torch.randn((1, 16, 2, 2, 4), dtype=torch.float32)
    v_packed = pack_ltx2_video_latents(v_lat, patch_size=1, patch_size_t=1)
    assert v_packed.shape == (1, 16, 16)
    v_unpacked = unpack_ltx2_video_latents(v_packed, num_frames=2, height=2, width=4, patch_size=1, patch_size_t=1)
    assert torch.equal(v_unpacked, v_lat)

    a_lat = torch.randn((1, 8, 9, 4), dtype=torch.float32)
    a_packed = pack_ltx2_audio_latents(a_lat)
    assert a_packed.shape == (1, 9, 32)
    a_unpacked = unpack_ltx2_audio_latents(a_packed, latent_length=9, num_mel_bins=4)
    assert torch.equal(a_unpacked, a_lat)


def test_ltx25_prune_and_text_encoder_matches_gemma4_and_connectors():
    text_encoder, connectors, _, vae, audio_vae, _ = _build_tiny_ltx25_modules(
        dtype=torch.float32,
        include_gemma_vision=True,
    )
    assert text_encoder.lm_head is not None
    assert text_encoder.model.embed_vision is not None
    assert text_encoder.model.embed_audio is not None
    assert audio_vae.encoder is not None

    lm = prune_ltx25_unused_submodules(text_encoder, vae, audio_vae, enable_vision=True)
    assert text_encoder.lm_head is None
    assert text_encoder.model.embed_vision is None
    assert getattr(text_encoder.model, "vision_embedder", None) is None
    assert text_encoder.model.embed_audio is None
    assert audio_vae.encoder is None
    assert vae.encoder is not None

    max_seq = 12  # Divisible by num_learnable_registers == 4.
    wrapper = LTX25TextEncoder(
        lm,
        connectors,
        max_text_seq_len=max_seq,
        visual_strip_token_ids=(63, 61, 62),
    ).eval()

    # Reference eager path matching `LTX2Pipeline._get_gemma_prompt_embeds` (left-padded with pad_token_id=0).
    prompt_tokens = [4, 5, 6, 7, 8]
    left_ids = torch.tensor([[0] * (max_seq - len(prompt_tokens)) + prompt_tokens], dtype=torch.long)
    left_mask = torch.tensor([[0] * (max_seq - len(prompt_tokens)) + [1] * len(prompt_tokens)], dtype=torch.long)
    with torch.no_grad():
        ref_hidden = lm(
            input_ids=left_ids,
            attention_mask=left_mask,
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states
        ref_stacked = torch.stack(ref_hidden, dim=-1).flatten(2, 3)
        ref_v, ref_a, ref_m = connectors(ref_stacked, left_mask, padding_side="left")

        # 1. T2V forward (no visual tokens).
        t2v_raw = torch.zeros((20,), dtype=torch.int32)
        t2v_raw[: len(prompt_tokens)] = torch.tensor(prompt_tokens, dtype=torch.int32)
        act_v, act_a, act_m, act_len = wrapper(t2v_raw, torch.tensor([len(prompt_tokens)], dtype=torch.int32))
        assert int(act_len.item()) == len(prompt_tokens)
        assert torch.equal(act_v, ref_v)
        assert torch.equal(act_a, ref_a)
        assert torch.equal(act_m, ref_m.to(torch.int32))

        # 2. I2V forward: row-broken visual tokens `<|image|>, <|image|>, <|image>, <|image|>, <image|>` stripped.
        i2v_seq = [63, 63, 61, 63, 62, *prompt_tokens]
        i2v_raw = torch.zeros((20,), dtype=torch.int32)
        i2v_raw[: len(i2v_seq)] = torch.tensor(i2v_seq, dtype=torch.int32)
        vis_idx = torch.full((20,), -1, dtype=torch.int32)
        vis_idx[0] = 0
        vis_idx[1] = 1
        vis_idx[3] = 2
        i2v_v, i2v_a, i2v_m, i2v_len = wrapper(
            i2v_raw,
            torch.tensor([len(i2v_seq)], dtype=torch.int32),
            vis_idx,
        )
        assert int(i2v_len.item()) == len(prompt_tokens)
        assert torch.equal(i2v_v, ref_v)
        assert torch.equal(i2v_a, ref_a)
        assert torch.equal(i2v_m, ref_m.to(torch.int32))


@pytest.mark.parametrize("sigmas", [DISTILLED_SIGMA_VALUES, REFINEMENT_SIGMAS])
def test_ltx25_denoiser_matches_diffusers_t2v_and_i2v_loops(sigmas):
    _, _, transformer, _, _, _ = _build_tiny_ltx25_modules(
        dtype=torch.float32,
        include_gemma_vision=False,
    )
    variants = (
        VideoVariant(width=128, height=64, frames=9),
        VideoVariant(width=64, height=128, frames=9),
    )
    denoiser = LTX25Denoiser(
        transformer,
        variants=variants,
        max_spatial_patches=8,
        sigmas=sigmas,
    ).eval()
    assert denoiser.video_tokens == 16
    assert denoiser.audio_tokens == 9

    v_prompt = torch.randn((1, 12, 128), dtype=torch.float32)
    a_prompt = torch.randn((1, 12, 128), dtype=torch.float32)
    p_mask = torch.ones((1, 12), dtype=torch.int32)
    ref_first = torch.randn((1, 8, 16), dtype=torch.float32)

    for variant in variants:
        t_lat = (variant.frames - 1) // 8 + 1
        h_lat = variant.height // 32
        w_lat = variant.width // 32
        f0_tokens = h_lat * w_lat
        v_coords = transformer.rope.prepare_video_coords(1, t_lat, h_lat, w_lat, torch.device("cpu"), fps=24.0)
        a_coords = transformer.audio_rope.prepare_audio_coords(1, 9, torch.device("cpu"))

        for has_ref in (0, 1):
            v_sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False)
            a_sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False)
            v_sched.set_timesteps(sigmas=list(sigmas), device="cpu")
            a_sched.set_timesteps(sigmas=list(sigmas), device="cpu")
            v_ours = torch.randn((1, 16, 16), dtype=torch.float32)
            a_ours = torch.randn((1, 9, 32), dtype=torch.float32)
            v_ref = v_ours.clone()
            a_ref = a_ours.clone()
            if has_ref:
                v_ref[:, :f0_tokens] = ref_first

            with torch.no_grad():
                for step_idx in range(len(sigmas)):
                    t_val = v_sched.timesteps[step_idx].reshape(1)
                    v_t = t_val.expand(1, 16).clone()
                    if has_ref:
                        v_t[:, :f0_tokens] = 0.0
                    vel_v, vel_a = transformer(
                        hidden_states=v_ref,
                        audio_hidden_states=a_ref,
                        encoder_hidden_states=v_prompt,
                        audio_encoder_hidden_states=a_prompt,
                        timestep=v_t,
                        audio_timestep=t_val,
                        sigma=t_val,
                        encoder_attention_mask=p_mask.to(torch.int64),
                        audio_encoder_attention_mask=p_mask.to(torch.int64),
                        video_coords=v_coords,
                        audio_coords=a_coords,
                        use_cross_timestep=True,
                        return_dict=False,
                    )
                    v_ref = v_sched.step(vel_v, v_sched.timesteps[step_idx], v_ref, return_dict=False)[0]
                    if has_ref:
                        v_ref[:, :f0_tokens] = ref_first
                    a_ref = a_sched.step(vel_a, a_sched.timesteps[step_idx], a_ref, return_dict=False)[0]

                    v_ours, a_ours = denoiser(
                        v_ours,
                        a_ours,
                        ref_first,
                        torch.tensor([has_ref], dtype=torch.int32),
                        v_prompt,
                        a_prompt,
                        p_mask,
                        torch.tensor([step_idx], dtype=torch.int32),
                        torch.tensor([variant.width], dtype=torch.int32),
                        torch.tensor([variant.height], dtype=torch.int32),
                        torch.tensor([variant.frames], dtype=torch.int32),
                    )
                    assert torch.allclose(v_ours, v_ref, atol=1e-5, rtol=0.0)
                    assert torch.allclose(a_ours, a_ref, atol=1e-5, rtol=0.0)


def _tiny_upsampler() -> LTX2LatentUpsamplerModel:
    return LTX2LatentUpsamplerModel(
        in_channels=16, mid_channels=32, num_blocks_per_stage=1, use_rational_resampler=False
    ).to(dtype=torch.bfloat16).eval()


@torch.no_grad()
def test_joint_refinement_matches_eager_upsampling_and_independent_noise():
    _, _, transformer, vae, audio_vae, vocoder = _build_tiny_ltx25_modules(
        dtype=torch.float32, include_gemma_vision=False
    )
    variant = VideoVariant(128, 64, 9)
    decoder = LTX25AudioVideoDecoder(vae, audio_vae, vocoder, variant=variant, fps=VIDEO_FPS).eval()
    denoiser = LTX25Denoiser(
        transformer, variants=(variant,), max_spatial_patches=8, sigmas=REFINEMENT_SIGMAS,
    ).eval()
    upsampler = _tiny_upsampler()
    stage = LatentRefinement(denoiser, upsampler, 16, 32, torch.device("cpu"))
    vae.latents_mean.fill_(0.25)
    vae.latents_std.fill_(1.5)
    decoder.scaling_factor = 0.75
    coarse = torch.randn(1, 4, 16)
    audio = torch.randn(1, 9, 32)
    ref = torch.randn(1, 8, 16)
    prompt = (torch.randn(1, 12, 128), torch.randn(1, 12, 128), torch.ones(1, 12, dtype=torch.int32))
    dims = tuple(torch.tensor([n], dtype=torch.int32) for n in (128, 64, 9))
    seed = torch.tensor([8123])
    raw = coarse.transpose(1, 2).reshape(1, 16, 2, 1, 2) * 2 + 0.25
    normalized = (upsampler(raw.bfloat16()).float() - 0.25) / 2
    expected = normalized.flatten(2).transpose(1, 2)
    torch.testing.assert_close(stage.upscale(decoder, coarse), expected)
    assert REFINEMENT_SIGMAS == (0.85, 0.725, 0.421875)
    for conditioned in (0, 1):
        has_ref = torch.tensor([conditioned], dtype=torch.int32)
        video_ref = 0.15 * expected + 0.85 * philox_normal(expected.shape, seed, subsequence=2)
        audio_ref = 0.15 * audio + 0.85 * philox_normal(audio.shape, seed, subsequence=3)
        for step in range(3):
            video_ref, audio_ref = denoiser(video_ref, audio_ref, ref, has_ref, *prompt, step, *dims)
        video_out, audio_out = stage(decoder, coarse, audio, ref, has_ref, seed, *prompt, *dims)
        torch.testing.assert_close(video_out, video_ref)
        torch.testing.assert_close(audio_out, audio_ref)


def test_ltx25_audio_video_decoder_matches_diffusers_vaes_and_vocoder():
    _, _, _, vae, audio_vae, vocoder = _build_tiny_ltx25_modules(
        dtype=torch.float32,
        include_gemma_vision=False,
    )
    variant = VideoVariant(width=128, height=64, frames=9)
    decoder = LTX25AudioVideoDecoder(
        vae,
        audio_vae,
        vocoder,
        variant=variant,
        fps=VIDEO_FPS,
    ).eval()

    packed_v = torch.randn((1, 16, 16), dtype=torch.float32)
    packed_a = torch.randn((1, 9, 32), dtype=torch.float32)
    ref_first = torch.randn((1, 8, 16), dtype=torch.float32)

    with torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
        nv12_actual, pcm_actual = decoder(
            packed_v,
            packed_a,
            ref_first,
            torch.tensor([1], dtype=torch.int32),
        )

        expected_v_packed = packed_v.clone()
        expected_v_packed[:, :8] = ref_first
        z_5d = unpack_ltx2_video_latents(expected_v_packed, num_frames=2, height=2, width=4)
        v_mean = vae.latents_mean.view(1, -1, 1, 1, 1)
        v_std = vae.latents_std.view(1, -1, 1, 1, 1)
        rgb_ref = vae.decode(z_5d * v_std / float(vae.config.scaling_factor) + v_mean, None, return_dict=False)[0]
        nv12_expected = unit_range_rgb_to_nv12_bt709_limited(rgb_ref)

        a_denorm = packed_a * audio_vae.latents_std + audio_vae.latents_mean
        z_audio = unpack_ltx2_audio_latents(a_denorm, latent_length=9, num_mel_bins=4)
        mel_ref = audio_vae.decode(z_audio, return_dict=False)[0]
        wav_raw = vocoder(mel_ref).to(torch.float32)
        target_samples = video_variant_audio_samples(variant)
        pcm_expected = (
            F.pad(wav_raw, (0, target_samples - wav_raw.shape[-1]))
            if wav_raw.shape[-1] < target_samples
            else wav_raw[..., :target_samples]
        )

    assert nv12_actual.shape == (1, 9, 96, 128)
    assert nv12_actual.dtype == torch.uint8
    assert torch.equal(nv12_actual, nv12_expected)

    assert pcm_actual.shape == (1, 2, 18000)
    assert pcm_actual.dtype == torch.float32
    assert torch.allclose(pcm_actual, pcm_expected, atol=1e-6, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for NVFP4 b12x GEMM")
def test_nvfp4_linear_parity_cuda_graph_zero_sync_and_declared_views():
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip("b12x NVFP4 blockscaled GEMM requires SM120+")

    device = torch.device("cuda:0")
    torch.manual_seed(21)
    pool = NVFP4WorkspacePool(device, initial_bytes=4 << 20)

    # Exercise both 64-aligned (128) and 16-aligned non-64-aligned (144 -> padded 192) input widths.
    @weight_container(("proj_a", "proj_b"))
    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_a = nn.Linear(128, 192, bias=True, device=device, dtype=torch.bfloat16)
            self.proj_b = nn.Linear(144, 128, bias=False, device=device, dtype=torch.bfloat16)

    block = _ToyBlock().eval()
    x_a = torch.randn((3, 17, 128), device=device, dtype=torch.bfloat16)
    x_b = torch.randn((29, 144), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_a = block.proj_a(x_a)
        ref_b = block.proj_b(x_b)

    replaced = quantize_module_linears_to_nvfp4(block, workspace_pool=pool)
    assert replaced == 2
    assert isinstance(block.proj_a, NVFP4Linear)
    assert isinstance(block.proj_b, NVFP4Linear)
    assert block.proj_a.weight is None
    assert block.proj_b.padded_in_features == 192

    with torch.no_grad():
        out_a = block.proj_a(x_a)
        out_b = block.proj_b(x_b)

    cos_a = F.cosine_similarity(ref_a.flatten().float(), out_a.flatten().float(), dim=0).item()
    cos_b = F.cosine_similarity(ref_b.flatten().float(), out_b.flatten().float(), dim=0).item()
    assert cos_a > 0.99
    assert cos_b > 0.99

    # Verify declared_views covers packed FP4 values, swizzled scales, global_scale, and bias without workspace leakage.
    from ignition.preparation.rebuild_manifest import declare_weights

    decl = declare_weights({"block": block}, components={"block": "transformer"})
    req = weight_payload_request(decl)
    assert req is not None
    view_names = {v["name"] for v in req["views"]}
    view_addrs = {v["address"] for v in req["views"]}
    assert "block.proj_a.nvfp4_weight.values" in view_names
    assert "block.proj_a.nvfp4_weight.scale_mma" in view_names
    assert "block.proj_a.nvfp4_weight.global_scale" in view_names
    assert "block.proj_a.bias" in view_names
    assert "block.proj_b.nvfp4_weight.values" in view_names
    assert pool.buffer.data_ptr() not in view_addrs

    # Verify CUDA graph capture and zero host-device synchronization on replay.
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        _ = block.proj_a(x_a)
        _ = block.proj_b(x_b)
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph):
            g_a = block.proj_a(x_a)
            g_b = block.proj_b(x_b)
        torch.cuda.synchronize(device)
        prev_sync = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.replay()
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)
        torch.cuda.synchronize(device)

    assert torch.equal(g_a, out_a)
    assert torch.equal(g_b, out_b)


def _expected_ltx25_weight_tensors(prepared, upsampler=None) -> tuple[dict[str, torch.Tensor], set[int]]:
    """Collect every expected live weight/buffer pointer and workspace scratch pointer from `prepared.resources`."""
    (
        buffers,
        mxfp8_pool,
        nvfp4_pool,
        language_model,
        connectors,
        transformer,
        vae,
        audio_vae,
        vocoder,
        *_rest,
    ) = prepared.resources

    expected: dict[str, torch.Tensor] = {}
    for root_name, root_mod in (
        ("text_encoder", language_model),
        ("connectors", connectors),
        ("dit", transformer),
        ("vae", vae),
        ("audio_vae", audio_vae),
        ("vocoder", vocoder),
        *([("upsampler", upsampler)] if upsampler is not None else []),
    ):
        for sub_name, sub in root_mod.named_modules():
            prefix = f"{root_name}.{sub_name}" if sub_name else root_name
            if isinstance(sub, MXFP8Linear):
                expected[f"{prefix}.mxfp8_weight.weight.values"] = sub.mxfp8_weight.weight.values
                expected[f"{prefix}.mxfp8_weight.weight.scale_mma"] = sub.mxfp8_weight.weight.scale_mma
                if sub.bias is not None:
                    expected[f"{prefix}.bias"] = sub.bias
                continue
            if isinstance(sub, NVFP4Linear):
                expected[f"{prefix}.nvfp4_weight.values"] = sub.nvfp4_weight.values
                expected[f"{prefix}.nvfp4_weight.scale_mma"] = sub.nvfp4_weight.scale_mma
                expected[f"{prefix}.nvfp4_weight.global_scale"] = sub.nvfp4_weight.global_scale
                if sub.bias is not None:
                    expected[f"{prefix}.bias"] = sub.bias
                continue
            type_key = f"{type(sub).__module__}.{type(sub).__qualname__}"
            declared_bufs = MODULE_BUFFER_FIELDS.get(type_key, frozenset())
            for p_name, param in sub._parameters.items():
                if param is not None:
                    expected[f"{prefix}.{p_name}"] = param
            for b_name in declared_bufs:
                buf = sub._buffers.get(b_name)
                if buf is not None:
                    expected[f"{prefix}.{b_name}"] = buf

    excluded_ptrs = {t.data_ptr() for t in prepared.buffers.values()}
    if buffers.vision_state is not None:
        excluded_ptrs.add(buffers.vision_state.ref_latents.data_ptr())
    if mxfp8_pool is not None:
        excluded_ptrs.add(mxfp8_pool.buffer.data_ptr())
    if nvfp4_pool is not None:
        excluded_ptrs.add(nvfp4_pool.buffer.data_ptr())
    return expected, excluded_ptrs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for LTX-2.5 graph capture")
@pytest.mark.parametrize(
    ("quantization", "vae_tiling", "two_stage"),
    [
        ("bf16", False, False),
        ("mxfp8", False, False),
        ("mxfp8", True, True),
        ("nvfp4", False, False),
        ("nvfp4", True, False),
    ],
)
def test_ltx25_cuda_graph_prepare_replay_zero_sync_and_coemitted_outputs(
    tmp_path: Path,
    quantization: str,
    vae_tiling: bool,
    two_stage: bool,
):
    if quantization in ("mxfp8", "nvfp4"):
        major, _ = torch.cuda.get_device_capability(0)
        if major < 12:
            pytest.skip(f"{quantization} blockscaled b12x GEMM requires SM120+")

    tok_dir = _build_synthetic_gemma4_tokenizer_dir(tmp_path / f"tok_{quantization}_{int(vae_tiling)}")
    text_encoder, connectors, transformer, vae, audio_vae, vocoder = _build_tiny_ltx25_modules(
        dtype=torch.bfloat16,
        include_gemma_vision=True,
    )

    params = LTX25Parameters(
        video_variants=DiffusionVideoVariantsParameters(
            catalog="128x64x9,64x128x9",
            spatial_multiple=32,
            min_side=64,
            max_side=256,
            temporal_stride=8,
            min_frames=9,
            max_frames=17,
        ),
        steps=FIXED_DISTILLED_STEPS,
        quantization=quantization,
        vae_tiling=vae_tiling,
        two_stage=two_stage,
        max_concurrency=2,
        vision=VisionParameters(),
    )
    cfg = PreparationConfig(parameters=params, retain_graphs=True)
    upsampler = _tiny_upsampler() if two_stage else None
    prepared = prepare_from_modules(
        upsampler=upsampler,
        text_encoder=text_encoder,
        connectors=connectors,
        transformer=transformer,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        tokenizer_dir=tok_dir,
        config=cfg,
        text_buckets=(16, 32),
        patch_capacities=(16, 32),
        features_per_request=8,
        max_text_seq_len=12,
    )

    # 1. Quantization coverage across Gemma4 text layers, LTX2TextConnectors, and LTX2VideoTransformer3DModel.
    lm = prepared.resources[3]
    if quantization == "bf16":
        assert not any(isinstance(m, (MXFP8Linear, NVFP4Linear)) for m in transformer.modules())
    elif quantization == "mxfp8":
        assert any(isinstance(m, MXFP8Linear) for m in lm.layers.modules())
        assert any(isinstance(m, MXFP8Linear) for m in connectors.modules())
        assert any(isinstance(m, MXFP8Linear) for m in transformer.transformer_blocks.modules())
        assert isinstance(transformer.proj_in, nn.Linear)
        assert isinstance(transformer.proj_out, nn.Linear)
    else:
        assert any(isinstance(m, NVFP4Linear) for m in lm.layers.modules())
        assert any(isinstance(m, NVFP4Linear) for m in connectors.modules())
        assert any(isinstance(m, NVFP4Linear) for m in transformer.transformer_blocks.modules())
        assert isinstance(transformer.proj_in, nn.Linear)
        assert isinstance(transformer.proj_out, nn.Linear)

    # 2. Aspect-ratio consolidation + co-emitted VIDEO_NV12_U8 & AUDIO_PCM_F32 contract.
    # 128x64x9 and 64x128x9 both have 16 video tokens + 9 audio tokens = 25 joint tokens -> one denoise_b1_p25 graph.
    assert "denoise_b1_p25" in prepared.graphs
    assert prepared.forwards["denoise_b1_p25"].video_tokens == (4 if two_stage else 16)
    if two_stage:
        assert prepared.forwards["decode_b1_128x64x9"].refinement.denoiser.num_steps == 3
    assert len([name for name in prepared.graphs if name.startswith("denoise_")]) == 1
    assert "decode_b1_128x64x9" in prepared.graphs
    assert "decode_b1_64x128x9" in prepared.graphs
    assert "vision_p16" in prepared.graphs

    contract = prepared.server_config["model_contract"]
    assert contract["frontend"]["position_dimensions"] == 0
    assert contract["frontend"]["image_tokens"] == {"feature_token": 63, "span": None}
    assert contract["iteration_bounds"] == {
        "default_steps": FIXED_DISTILLED_STEPS,
        "min_steps": FIXED_DISTILLED_STEPS,
        "max_steps": FIXED_DISTILLED_STEPS,
    }
    assert prepared.server_config["reserve_bytes"] >= NVENC_RESERVE_BYTES

    for idx, variant_label in enumerate(("128x64x9", "64x128x9")):
        graph_name = f"decode_b1_{variant_label}"
        sig = prepared.signatures[graph_name]
        assert sig.token_capacity == 25
        assert len(sig.output_bindings) == 2
        assert all(binding.rank_zero_only for binding in sig.output_bindings)

        outs = [
            out
            for g in contract["graphs"]
            if g["graph"] == graph_name
            for out in g["outputs"]
        ]
        assert len(outs) == 2
        assert outs[0]["kind"] == pb.VIDEO_NV12_U8
        assert outs[0]["rate_hz"] == VIDEO_FPS
        assert outs[0]["default_variant"] is (idx == 0)
        assert outs[1]["kind"] == pb.AUDIO_PCM_F32
        assert outs[1]["rate_hz"] == AUDIO_OUTPUT_SAMPLE_RATE
        assert outs[1]["default_variant"] is False

    # 3. Complete `declared_views` / `weight_payload_request` coverage with zero unavailable or leaked views.
    meta = rebuild_weights_metadata(prepared.rebuild_weights)
    assert meta["unavailable"] == []
    req = weight_payload_request(prepared.rebuild_weights)
    assert req is not None
    views = req["views"]
    assert len(views) == len(list(declared_views(prepared.rebuild_weights)))
    names = [v["name"] for v in views]
    addrs = [v["address"] for v in views]
    assert len(names) == len(set(names))
    assert len(addrs) == len(set(addrs))

    expected_weights, excluded_ptrs = _expected_ltx25_weight_tensors(prepared, upsampler)
    addr_set = set(addrs)
    missing = [k for k, t in expected_weights.items() if t.data_ptr() not in addr_set]
    unexpected = [v["name"] for v in views if v["address"] not in {t.data_ptr() for t in expected_weights.values()}]
    leaked = [v["name"] for v in views if v["address"] in excluded_ptrs]
    assert not missing, f"missing declared weight views: {missing[:10]}"
    assert not unexpected, f"unexpected declared weight views: {unexpected[:10]}"
    assert not leaked, f"runtime/workspace buffers leaked into declared weights: {leaked}"

    # 4. Zero-host-sync T2V replay (`vision_feature_slot = -1`) producing valid NV12 + 48 kHz stereo PCM.
    b = prepared.buffers

    def _replay_zero_sync(graph_names: list[str], *, run_denoise: bool = False) -> None:
        torch.cuda.synchronize()
        prev_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for g_name in graph_names:
                if g_name == "__denoise_loop__":
                    if run_denoise:
                        for step in range(FIXED_DISTILLED_STEPS):
                            b["diffusion_step_index"].fill_(step)
                            prepared.graphs["denoise_b1_p25"].replay()
                else:
                    prepared.graphs[g_name].replay()
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
        torch.cuda.synchronize()

    b["frame_index"].fill_(0)
    b["submission_sequence"].fill_(10)
    b["live_rows"].fill_(1)
    b["row_slot_ids"].fill_(-1)
    b["row_slot_ids"][0] = 0
    b["row_generations"].fill_(0)
    b["row_generations"][0] = 3
    b["request_state_rows"].fill_(0)
    b["request_state_rows"][0, 0] = 1
    b["sampling_seed"][0] = 2026
    b["image_width"].fill_(128)
    b["image_height"].fill_(64)
    b["video_frames"].fill_(9)
    b["diffusion_step_count"].fill_(FIXED_DISTILLED_STEPS)
    b["vision_feature_slot"].fill_(-1)
    b["vision_token_indices"].fill_(-1)
    b["token_ids"].zero_()
    b["token_ids"][:5] = torch.tensor([4, 5, 6, 7, 8], dtype=torch.int32, device="cuda")
    b["query_lengths"].fill_(5)

    _replay_zero_sync(["encode_b1_t16"])
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_RUNNING

    _replay_zero_sync(["__denoise_loop__", "decode_b1_128x64x9"], run_denoise=True)
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_FINISHED

    nv12_t2v = b["nv12_output_128x64x9"].clone()
    pcm_t2v = b["pcm_output_128x64x9"].clone()
    assert tuple(nv12_t2v.shape) == (1, 9, 96, 128)
    assert int(nv12_t2v[:, :, :64, :].min().item()) >= 16
    assert int(nv12_t2v[:, :, :64, :].max().item()) <= 235
    assert int(nv12_t2v[:, :, 64:, :].min().item()) >= 16
    assert int(nv12_t2v[:, :, 64:, :].max().item()) <= 240

    assert tuple(pcm_t2v.shape) == (1, 2, 18000)
    assert pcm_t2v.dtype == torch.float32
    assert bool(torch.isfinite(pcm_t2v).all())
    assert float(pcm_t2v.abs().max().item()) <= 1.0

    if two_stage:
        # Decode reads the committed seed and leaves both the state row and arena allocation intact.
        saved_state = b["state_pool"].clone()
        b["sampling_seed"][0] = 123
        prepared.resources[1].buffer.fill_(0xFF)
        allocated = torch.cuda.memory_allocated()
        _replay_zero_sync(["decode_b1_128x64x9"])
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(b["state_pool"], saved_state)
        assert torch.equal(nv12_t2v, b["nv12_output_128x64x9"])
        assert torch.equal(pcm_t2v, b["pcm_output_128x64x9"])
        _replay_zero_sync(["encode_b1_t16", "__denoise_loop__", "decode_b1_128x64x9"], run_denoise=True)
        assert not torch.equal(pcm_t2v, b["pcm_output_128x64x9"])
        b["sampling_seed"][0] = 2026

    # 5. Zero-host-sync I2V replay (`vision_p16` -> `encode_b1_t16` -> `denoise_b1_p25` -> both aspect ratios).
    b["vision_slot"].fill_(0)
    b["vision_generation"].fill_(4)
    b["vision_feature_slot"].fill_(0)
    b["vision_num_patches"].fill_(8)
    b["vision_num_features"].fill_(2)
    b["vision_cu_seqlens"][0] = 0
    b["vision_cu_seqlens"][1] = 8
    b["vision_feature_offset"].fill_(0)
    b["vision_pixel_values"][:8].fill_(0.85)
    for idx in range(8):
        b["vision_position_ids"][idx, 0] = idx // 4
        b["vision_position_ids"][idx, 1] = idx % 4

    _replay_zero_sync(["vision_p16"])
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_RUNNING

    b["row_generations"][0] = 4
    b["vision_feature_slot"].fill_(0)
    b["token_ids"][:8] = torch.tensor([63, 63, 62, 4, 5, 6, 7, 8], dtype=torch.int32, device="cuda")
    b["vision_token_indices"].fill_(-1)
    b["vision_token_indices"][:2] = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    b["query_lengths"].fill_(8)

    _replay_zero_sync(["encode_b1_t16", "__denoise_loop__", "decode_b1_128x64x9"], run_denoise=True)
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_FINISHED
    if two_stage:
        arena = prepared.resources[0].arena
        reference = arena.slot_view(1, "ref_first_frame")
        assert reference.shape == (10, 16)
        assert reference[:8].abs().max() > 0
        assert reference[8:].abs().max() > 0
        torch.testing.assert_close(arena.slot_view(1, "latents")[:2], reference[8:].float(), atol=0, rtol=0)
    nv12_i2v = b["nv12_output_128x64x9"].clone()
    assert not torch.equal(nv12_t2v, nv12_i2v)

    # Second consolidated aspect ratio (64x128x9) sharing `denoise_b1_p25`.
    b["image_width"].fill_(64)
    b["image_height"].fill_(128)
    _replay_zero_sync(["encode_b1_t16", "__denoise_loop__", "decode_b1_64x128x9"], run_denoise=True)
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_FINISHED
    nv12_portrait = b["nv12_output_64x128x9"].clone()
    pcm_portrait = b["pcm_output_64x128x9"].clone()
    assert tuple(nv12_portrait.shape) == (1, 9, 192, 64)
    assert tuple(pcm_portrait.shape) == (1, 2, 18000)

    # 6. Invalid vision generation reports STATUS_ERROR without mutating state_pool, and live_rows=0 is isolated.
    saved_state = b["state_pool"].clone()
    b["row_generations"][0] = 99
    _replay_zero_sync(["encode_b1_t16"])
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_ERROR
    assert torch.equal(b["state_pool"], saved_state)

    b["live_rows"].fill_(0)
    b["row_generations"][0] = 4
    b["vision_feature_slot"].fill_(-1)
    _replay_zero_sync(["encode_b1_t16"])
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_INACTIVE
    assert torch.equal(b["state_pool"], saved_state)
    if two_stage:
        for graph in ("denoise_b1_p25", "decode_b1_64x128x9"):
            _replay_zero_sync([graph])
            assert int(b["completion_records"][0, 0, 5].item()) == STATUS_INACTIVE
            assert torch.equal(b["state_pool"], saved_state)
