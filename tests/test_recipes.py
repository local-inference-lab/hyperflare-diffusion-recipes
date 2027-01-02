# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for diffusion recipe declarations, CLI help, and vanilla Diffusers stage wrappers."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, MiniMaxH3Scheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    build_image_packed_sequence,
)
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import (
    MINIMAX_H3_IMAGE_TAG,
    MINIMAX_H3_TEXT_TAG,
)
from diffusers.pipelines.z_image.pipeline_z_image import get_default_z_image_sigmas
import numpy as np
import pytest
from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3Model, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.rebuild_manifest import weight_payload_request

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.components.flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
    minimax_h3_image_sigmas,
)
from hyperflare_diffusion_recipes.components.preparation import prepare_diffusion_model
from hyperflare_diffusion_recipes.parameters import PROMPT_ENCODER_JINJA, PROMPT_ENCODER_RAW_TEXT
from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.acestep_v15.bootstrap import declare_acestep_weights
from hyperflare_diffusion_recipes.recipes.acestep_v15.model import fold_oobleck_decoder_and_drop_encoder
from hyperflare_diffusion_recipes.recipes.acestep_v15.recipe import AceStepParameters
from hyperflare_diffusion_recipes.recipes.krea2.bootstrap import declare_krea2_weights
from hyperflare_diffusion_recipes.recipes.krea2.model import Krea2TextEncoder
from hyperflare_diffusion_recipes.recipes.krea2.recipe import Krea2Parameters
from hyperflare_diffusion_recipes.recipes.ltx25.recipe import FIXED_DISTILLED_STEPS, LTX25Parameters
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import declare_minimax_h3_image_weights
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDecoder,
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
    patchify_minimax_image_latents,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    MiniMaxH3ImageParameters,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.bootstrap import declare_qwen_image_21_weights
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import QwenImage21PrefixEncoder
from hyperflare_diffusion_recipes.recipes.z_image_turbo.bootstrap import declare_z_image_turbo_weights
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import ZImageTurboParameters


def test_recipe_modules_import_without_gpu_or_diffusers():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes import aliases, recipes, resolve\n"
        "assert 'acestep-v15-xl-turbo' in aliases()\n"
        "assert 'cosmos3-super' in aliases()\n"
        "assert 'cosmos3-super-t2i-4step' in aliases()\n"
        "assert 'flux2-klein-4b' in aliases()\n"
        "assert 'krea-2-turbo' in aliases()\n"
        "assert 'ltx-2.5' in aliases()\n"
        "assert 'minimax-h3' in aliases()\n"
        "assert 'minimax-h3-image' in aliases()\n"
        "assert 'moss-image-sft' in aliases()\n"
        "assert 'moss-image-base' in aliases()\n"
        "assert 'qwen-image-2.1-turbo' in aliases()\n"
        "assert 'qwen-image-edit-2509' in aliases()\n"
        "assert 'wan2.2-ti2v-5b' in aliases()\n"
        "assert 'z-image-turbo' in aliases()\n"
        "assert len(recipes()) == 13\n"
        "assert resolve('acestep-v15-xl-turbo').checkpoint.repository == 'ACE-Music/acestep-v15-xl-turbo-diffusers'\n"
        "assert resolve('cosmos3-super').checkpoint.repository == 'nvidia/Cosmos3-Super'\n"
        "assert resolve('cosmos3-super-t2i-4step').checkpoint.repository == 'nvidia/Cosmos3-Super-Text2Image-4Step'\n"
        "assert resolve('flux2-klein-4b').checkpoint.repository == 'black-forest-labs/FLUX.2-klein-4B'\n"
        "assert resolve('krea-2-turbo').checkpoint.repository == 'krea/Krea-2-Turbo'\n"
        "assert resolve('ltx-2.5').checkpoint.repository == 'Lightricks/LTX-2.5-Diffusers'\n"
        "assert resolve('minimax-h3').checkpoint.repository == 'MiniMaxAI/MiniMax-H3'\n"
        "assert resolve('minimax-h3-image').checkpoint.repository == 'MiniMaxAI/MiniMax-H3-Image'\n"
        "assert resolve('moss-image-sft').checkpoint.repository == 'OpenMOSS-Team/MOSS-Image-SFT'\n"
        "assert resolve('moss-image-base').checkpoint.repository == 'OpenMOSS-Team/MOSS-Image-Base'\n"
        "assert resolve('qwen-image-2.1-turbo').checkpoint.repository == 'Qwen/Qwen-Image-2.1-Turbo'\n"
        "assert resolve('qwen-image-edit-2509').checkpoint.repository == 'Qwen/Qwen-Image-Edit-2509'\n"
        "assert resolve('wan2.2-ti2v-5b').checkpoint.repository == 'Wan-AI/Wan2.2-TI2V-5B-Diffusers'\n"
        "assert resolve('z-image-turbo').checkpoint.repository == 'Tongyi-MAI/Z-Image-Turbo'\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'flashinfer', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_recipe_catalog_resolution_and_parameters():
    assert aliases() == (
        "acestep-v15-xl-turbo",
        "cosmos3-super",
        "cosmos3-super-t2i-4step",
        "flux2-klein-4b",
        "krea-2-turbo",
        "ltx-2.5",
        "minimax-h3",
        "minimax-h3-image",
        "moss-image-sft",
        "moss-image-base",
        "qwen-image-2.1-turbo",
        "qwen-image-2.1",
        "qwen-image-edit-2509",
        "wan2.2-ti2v-5b",
        "z-image-turbo",
    )

    acestep = resolve("acestep-v15-xl-turbo")
    assert acestep.recipe.name == "acestep_v15"
    assert acestep.recipe.sampling_defaults is None
    assert acestep.recipe.page_tokens == 0
    assert acestep.checkpoint.repository == "ACE-Music/acestep-v15-xl-turbo-diffusers"
    assert isinstance(acestep.recipe.parameters, AceStepParameters)
    assert acestep.recipe.parameters.parsed_durations() == (30,)
    assert acestep.recipe.parameters.steps == 8
    assert acestep.recipe.parameters.quantization == "bf16"
    assert acestep.recipe.parameters.prompt_encoder == PROMPT_ENCODER_JINJA

    ltx25 = resolve("ltx-2.5")
    assert ltx25.recipe.name == "ltx25"
    assert ltx25.recipe.sampling_defaults is None
    assert ltx25.recipe.page_tokens == 0
    assert ltx25.checkpoint.repository == "Lightricks/LTX-2.5-Diffusers"
    assert isinstance(ltx25.recipe.parameters, LTX25Parameters)
    assert ltx25.recipe.parameters.steps == FIXED_DISTILLED_STEPS
    assert ltx25.recipe.parameters.prompt_encoder == PROMPT_ENCODER_JINJA
    assert [v.label for v in ltx25.recipe.parameters.video_variants.parsed()] == [
        "832x480x49",
        "480x832x49",
        "1280x704x49",
        "704x1280x49",
    ]

    minimax = resolve("minimax-h3-image")
    assert minimax.recipe.name == "minimax_h3_image"
    assert minimax.recipe.sampling_defaults is None
    assert minimax.recipe.page_tokens == 0
    assert minimax.checkpoint.repository == "MiniMaxAI/MiniMax-H3-Image"
    assert isinstance(minimax.recipe.parameters, MiniMaxH3ImageParameters)
    assert minimax.recipe.parameters.steps == FIXED_PDD_STEPS
    assert minimax.recipe.parameters.prompt_encoder == PROMPT_ENCODER_RAW_TEXT
    assert [r.label for r in minimax.recipe.parameters.resolutions.parsed()] == [
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "2048x2048",
    ]

    zimage = resolve("z-image-turbo")
    assert zimage.recipe.name == "z_image_turbo"
    assert zimage.recipe.sampling_defaults is None
    assert zimage.recipe.page_tokens == 0
    assert zimage.checkpoint.repository == "Tongyi-MAI/Z-Image-Turbo"
    assert zimage.recipe.tensor_parallel == (1,)
    assert isinstance(zimage.recipe.parameters, ZImageTurboParameters)
    assert zimage.recipe.parameters.steps == 8
    assert zimage.recipe.parameters.prompt_encoder == PROMPT_ENCODER_JINJA

    krea2 = resolve("krea-2-turbo")
    assert krea2.recipe.name == "krea2"
    assert krea2.recipe.sampling_defaults is None
    assert krea2.recipe.page_tokens == 0
    assert krea2.checkpoint.repository == "krea/Krea-2-Turbo"
    assert krea2.checkpoint.architecture == "Krea2Pipeline"
    assert krea2.recipe.tensor_parallel == (1,)
    assert isinstance(krea2.recipe.parameters, Krea2Parameters)
    assert krea2.recipe.parameters.steps == 8
    assert krea2.recipe.parameters.max_text_tokens == 512
    assert krea2.recipe.parameters.prompt_encoder == PROMPT_ENCODER_JINJA
    assert [r.label for r in krea2.recipe.parameters.resolutions.parsed()] == [
        "1024x1024",
        "1280x768",
        "768x1280",
        "1344x768",
        "768x1344",
    ]

    bad_minimax = MiniMaxH3ImageParameters(steps=4)
    with pytest.raises(UsageError, match="fixed 6-step PDD"):
        bad_minimax.validate(ParameterContext(recipe=minimax.recipe, checkpoint=minimax.checkpoint))

    bad_res = MiniMaxH3ImageParameters(
        resolutions=minimax.recipe.parameters.resolutions.__class__(
            catalog="1000x1000", spatial_multiple=32, min_side=512, max_side=4096
        )
    )
    with pytest.raises(UsageError, match="divisible by 32"):
        bad_res.validate(ParameterContext(recipe=minimax.recipe, checkpoint=minimax.checkpoint))


def test_z_image_turbo_resolves_local_diffusers_snapshot(tmp_path: Path):
    snapshot = tmp_path / "z-image-turbo-local"
    snapshot.mkdir()
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ZImagePipeline",
                "transformer": ["diffusers", "ZImageTransformer2DModel"],
                "text_encoder": ["transformers", "Qwen3Model"],
                "vae": ["diffusers", "AutoencoderKL"],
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
    assert resolved.recipe.name == "z_image_turbo"
    assert resolved.directory == snapshot
    assert resolved.checkpoint.architecture == "ZImagePipeline"
    assert resolve("z-image-turbo").checkpoint.architecture == "ZImagePipeline"


def test_krea2_resolves_local_diffusers_snapshot(tmp_path: Path):
    snapshot = tmp_path / "krea-2-turbo-local"
    snapshot.mkdir()
    (snapshot / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Krea2Pipeline",
                "transformer": ["diffusers", "Krea2Transformer2DModel"],
                "text_encoder": ["transformers", "Qwen3VLModel"],
                "vae": ["diffusers", "AutoencoderKLQwenImage"],
                "is_distilled": True,
                "patch_size": 2,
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
    assert resolved.recipe.name == "krea2"
    assert resolved.directory == snapshot
    assert resolved.checkpoint.architecture == "Krea2Pipeline"


@pytest.mark.parametrize(
    ("argv", "expected_substrings"),
    [
        (
            ["export", "--help"],
            (
                "acestep-v15-xl-turbo",
                "cosmos3-super-t2i-4step",
                "flux2-klein-4b",
                "krea-2-turbo",
                "ltx-2.5",
                "minimax-h3",
                "minimax-h3-image",
                "qwen-image-2.1-turbo",
                "qwen-image-edit-2509",
                "z-image-turbo",
            ),
        ),
        (
            ["export", "krea-2-turbo", "--help"],
            ("krea/Krea-2-Turbo", "--resolutions", "--steps", "--max-text-tokens"),
        ),
        (
            ["export", "acestep-v15-xl-turbo", "--help"],
            ("ACE-Music/acestep-v15-xl-turbo-diffusers", "--durations", "--steps", "--quantization"),
        ),
        (
            ["export", "ltx-2.5", "--help"],
            ("Lightricks/LTX-2.5-Diffusers", "--video-variants", "--quantization", "--vae-tiling"),
        ),
        (
            ["export", "minimax-h3", "--help"],
            ("MiniMaxAI/MiniMax-H3", "--video-variants", "--steps", "--quantization", "--attention", "--vae-tiling"),
        ),
        (
            ["export", "minimax-h3-image", "--help"],
            ("MiniMaxAI/MiniMax-H3-Image", "--resolutions", "--max-text-tokens"),
        ),
        (
            ["export", "z-image-turbo", "--help"],
            ("Tongyi-MAI/Z-Image-Turbo", "--resolutions", "--steps", "--max-text-tokens"),
        ),
    ],
)
def test_cli_offline_help(argv, expected_substrings, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(argv)
    assert exc.value.code == 0
    stdout = capsys.readouterr().out
    for text in expected_substrings:
        assert text in stdout


def test_minimax_h3_image_text_encoder_matches_full_qwen3vl_layer():
    cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
        },
    )
    full = Qwen3VLForConditionalGeneration(cfg).eval()
    wrapper = MiniMaxH3ImageTextEncoder(full, output_layer=4).eval()
    assert len(wrapper.layers) == 4
    assert not hasattr(wrapper, "visual")
    assert not hasattr(wrapper, "lm_head")

    input_ids = torch.tensor([[3, 7, 11, 15, 2]], dtype=torch.long)
    with torch.no_grad():
        ref = full.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            output_hidden_states=True,
        ).hidden_states[4]
        actual = wrapper(input_ids)
    assert torch.equal(actual, ref)


def test_minimax_h3_image_denoiser_matches_diffusers_transformer_and_scheduler():
    torch.manual_seed(0)
    transformer = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        patch_size=(1, 2, 2),
        text_dim=24,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
        num_pdd_heads=6,
    ).eval()

    # Canvas 64x64 with spatial compression 16 -> latent 4x4 -> 2x2 = 4 image patches.
    text_seq_len = 5
    denoiser = MiniMaxH3ImageDenoiser(
        transformer,
        width=64,
        height=64,
        text_seq_len=text_seq_len,
        spatial_compression_ratio=16,
    ).eval()

    latents_4d = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    packed_ours = patchify_minimax_image_latents(latents_4d, patch_size=(1, 2, 2))
    packed_ref = packed_ours.clone()
    prompt_embeds = torch.randn((1, text_seq_len, 24), dtype=torch.float32)

    text_tags = torch.full((text_seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    position_ids, token_tags, image_indices, text_indices, _ = build_image_packed_sequence(
        text_tags, [], 4, 4, (1, 2, 2), MINIMAX_H3_IMAGE_TAG
    )
    sigmas, _ = minimax_h3_image_sigmas()
    scheduler = MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")
    scheduler.set_timesteps(sigmas=sigmas)
    timestep_indices = torch.zeros((position_ids.shape[0],), dtype=torch.long)

    with torch.no_grad():
        for step_idx in range(FIXED_PDD_STEPS):
            t_val = scheduler.timesteps[step_idx]
            ref_vel = transformer(
                hidden_states=packed_ref,
                encoder_hidden_states=prompt_embeds,
                timestep=t_val.reshape(1),
                timestep_indices=timestep_indices,
                token_tags=token_tags,
                position_ids=position_ids.to(torch.float32),
                image_indices=image_indices,
                text_indices=text_indices,
                pdd_step_index=step_idx,
                return_dict=False,
            )[0]
            packed_ref = scheduler.step(ref_vel.float(), t_val, packed_ref, return_dict=False)[0]
            packed_ours = denoiser(packed_ours, prompt_embeds, torch.tensor(step_idx, dtype=torch.int32))
            assert torch.allclose(packed_ours, packed_ref, atol=1e-5, rtol=0.0)


def test_minimax_h3_image_decoder_matches_diffusers_vae():
    torch.manual_seed(1)
    vae = AutoencoderKLMiniMaxH3Image(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 2),
        temporal_downsample_factors=(1, 1),
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
        decoder_num_register_tokens=2,
        decoder_ffn_mult=2,
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).eval()

    # Spatial compression ratio = 2 * 2 = 4; latent 8x8 -> pixel 32x32.
    decoder = MiniMaxH3ImageDecoder(vae, width=32, height=32, squeeze_batch=True).eval()
    assert not hasattr(decoder, "encoder")

    latents_4d = torch.randn((1, 4, 8, 8), dtype=torch.float32)
    packed = patchify_minimax_image_latents(latents_4d, patch_size=(1, 2, 2))
    with torch.no_grad():
        actual = decoder(packed)
        mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1)
        rgb = vae.decode(latents_4d * std + mean, return_dict=False)[0]
        p_mean = torch.tensor(IMAGENET_PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        p_std = torch.tensor(IMAGENET_PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1)
        unit = (rgb.float() * p_std + p_mean).clamp(0.0, 1.0)
        expected = (unit * 255.0).clamp(0.0, 255.0).to(torch.uint8)[0].permute(1, 2, 0).contiguous()

    assert actual.shape == (32, 32, 3)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


def test_minimax_h3_image_decoder_tiled_matches_diffusers():
    torch.manual_seed(2)
    vae = AutoencoderKLMiniMaxH3Image(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 8),
        layers_per_block=1,
        spatial_downsample_factors=(2, 2),
        temporal_downsample_factors=(1, 1),
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=16,
        decoder_num_register_tokens=2,
        decoder_ffn_mult=2,
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).eval()

    # Transformer residual scales default to zero; enable them so attention and RoPE affect output.
    for block in vae.decoder.transformer_blocks:
        torch.nn.init.normal_(block.scale1, std=0.5)
        torch.nn.init.normal_(block.scale2, std=0.5)

    # Spatial compression ratio = 4; 16x16 tiles with 4px overlap yield a 3x3 (9-tile) grid on 32x32.
    vae.use_tiling = True
    vae.tile_sample_min_height = 16
    vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = 4
    vae.tile_sample_min_overlap_width = 4
    vae.tile_decode_batch_size = 1

    latents_4d = torch.randn((1, 4, 8, 8), dtype=torch.float32)
    packed = patchify_minimax_image_latents(latents_4d, patch_size=(1, 2, 2))
    mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, -1, 1, 1)
    p_mean = torch.tensor(IMAGENET_PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    p_std = torch.tensor(IMAGENET_PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def to_hwc_u8(rgb: torch.Tensor) -> torch.Tensor:
        unit = (rgb.float() * p_std + p_mean).clamp(0.0, 1.0)
        return (unit * 255.0).clamp(0.0, 255.0).to(torch.uint8)[0].permute(1, 2, 0).contiguous()

    dec_b1 = MiniMaxH3ImageDecoder(vae, width=32, height=32, squeeze_batch=True, tile_decode_batch_size=1).eval()
    dec_b4 = MiniMaxH3ImageDecoder(vae, width=32, height=32, squeeze_batch=True, tile_decode_batch_size=4).eval()
    assert len(dec_b1._tile_y_indices) == 3 and len(dec_b1._tile_x_indices) == 3

    with torch.no_grad():
        actual_b1 = dec_b1(packed)
        actual_b4 = dec_b4(packed)
        expected_tiled = to_hwc_u8(vae.decode(latents_4d * std + mean, return_dict=False)[0])

        vae.use_tiling = False
        dec_untiled = MiniMaxH3ImageDecoder(vae, width=32, height=32, squeeze_batch=True).eval()
        actual_untiled = dec_untiled(packed)
        expected_untiled = to_hwc_u8(vae.decode(latents_4d * std + mean, return_dict=False)[0])

    assert actual_b1.shape == (32, 32, 3) and actual_b1.dtype == torch.uint8 and actual_b1.is_contiguous()
    assert actual_b4.shape == (32, 32, 3) and actual_b4.dtype == torch.uint8 and actual_b4.is_contiguous()
    assert torch.equal(actual_b1, expected_tiled)
    assert (actual_b4.int() - expected_tiled.int()).abs().max().item() <= 1
    assert torch.equal(actual_untiled, expected_untiled)
    assert not torch.equal(actual_b1, actual_untiled)


def test_z_image_turbo_text_encoder_matches_qwen3_penultimate():
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    full = Qwen3Model(cfg).eval()
    wrapper = ZImageTurboTextEncoder(full).eval()
    assert len(wrapper.layers) == 3

    input_ids = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.long)
    with torch.no_grad():
        ref = full(input_ids=input_ids, output_hidden_states=True).hidden_states[-2]
        actual = wrapper(input_ids)
    assert torch.equal(actual, ref)


def test_z_image_turbo_denoiser_matches_diffusers_transformer_and_scheduler():
    torch.manual_seed(2)
    transformer = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=4,
        dim=32,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=24,
        axes_dims=[4, 6, 6],
        axes_lens=[128, 32, 32],
    ).eval()

    # Canvas 64x48 (divisible by 16): latent 8x6 -> 4x3 = 12 patches (padded to 32 by SEQ_MULTI_OF).
    text_seq_len = 32
    denoiser = ZImageTurboDenoiser(
        transformer,
        width=64,
        height=48,
        text_seq_len=text_seq_len,
        num_steps=4,
        shift=3.0,
    ).eval()

    latents_ours = torch.randn((1, 4, 6, 8), dtype=torch.float32)
    latents_ref = latents_ours.clone()
    prompt_embeds = torch.randn((1, text_seq_len, 24), dtype=torch.float32)

    ref_scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=False
    )
    ref_scheduler.set_timesteps(sigmas=get_default_z_image_sigmas(4))
    ref_scheduler.set_begin_index(0)

    with torch.no_grad():
        for step_idx in range(4):
            t_sched = ref_scheduler.timesteps[step_idx]
            t_model = (1000.0 - t_sched.expand(1)) / 1000.0
            ref_list = transformer(
                [latents_ref[0].unsqueeze(1)],
                t_model,
                [prompt_embeds[0]],
                return_dict=False,
            )[0]
            noise_pred = -ref_list[0].float().squeeze(1).unsqueeze(0)
            latents_ref = ref_scheduler.step(noise_pred, t_sched, latents_ref, return_dict=False)[0]
            latents_ours = denoiser(latents_ours, prompt_embeds, torch.tensor(step_idx, dtype=torch.int32))
            assert torch.allclose(latents_ours, latents_ref, atol=1e-5, rtol=0.0)


def test_z_image_turbo_decoder_matches_diffusers_vae():
    torch.manual_seed(3)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 8),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    decoder = ZImageTurboDecoder(vae, squeeze_batch=True).eval()
    assert not hasattr(decoder, "encoder")

    latents = torch.randn((1, 4, 8, 8), dtype=torch.float32)
    with torch.no_grad():
        actual = decoder(latents)
        rgb = vae.decode((latents / vae.config.scaling_factor) + vae.config.shift_factor, return_dict=False)[0]
        denorm = VaeImageProcessor.denormalize(rgb)
        expected = torch.from_numpy((VaeImageProcessor.pt_to_numpy(denorm)[0] * 255.0).round().astype(np.uint8))

    assert actual.shape == (16, 16, 3)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture check")
def test_denoiser_and_decoder_cuda_graph_capture_and_replay():
    device = torch.device("cuda:0")
    torch.manual_seed(4)

    # MiniMax-H3-Image denoiser: single CUDA graph serving all 6 PDD heads via device step_index.
    mm_transformer = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        patch_size=(1, 2, 2),
        text_dim=24,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
        num_pdd_heads=6,
    ).to(device).eval()
    mm_denoiser = MiniMaxH3ImageDenoiser(
        mm_transformer, width=64, height=64, text_seq_len=8, spatial_compression_ratio=16
    ).to(device).eval()

    mm_latents = torch.randn((1, 4, 16), dtype=torch.float32, device=device)
    mm_prompt = torch.randn((1, 8, 24), dtype=torch.float32, device=device)
    mm_step = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.no_grad():
        eager_0 = mm_denoiser(mm_latents, mm_prompt, mm_step)
        torch.cuda.synchronize(device)
        mm_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mm_graph):
            mm_out = mm_denoiser(mm_latents, mm_prompt, mm_step)
        mm_graph.replay()
        torch.cuda.synchronize(device)
        assert torch.allclose(mm_out, eager_0, atol=1e-5, rtol=0.0)

        mm_step.fill_(5)
        mm_graph.replay()
        torch.cuda.synchronize(device)
        eager_5 = mm_denoiser(mm_latents, mm_prompt, torch.tensor([5], dtype=torch.int32, device=device))
        assert torch.allclose(mm_out, eager_5, atol=1e-5, rtol=0.0)

    # Z-Image-Turbo denoiser: single CUDA graph serving all steps via device step_index.
    zi_transformer = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=4,
        dim=32,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=24,
        axes_dims=[4, 6, 6],
        axes_lens=[128, 32, 32],
    ).to(device).eval()
    zi_denoiser = ZImageTurboDenoiser(
        zi_transformer, width=64, height=48, text_seq_len=32, num_steps=4, shift=3.0
    ).to(device).eval()

    zi_latents = torch.randn((1, 4, 6, 8), dtype=torch.float32, device=device)
    zi_prompt = torch.randn((1, 32, 24), dtype=torch.float32, device=device)
    zi_step = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.no_grad():
        zi_eager_0 = zi_denoiser(zi_latents, zi_prompt, zi_step)
        torch.cuda.synchronize(device)
        zi_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(zi_graph):
            zi_out = zi_denoiser(zi_latents, zi_prompt, zi_step)
        zi_graph.replay()
        torch.cuda.synchronize(device)
        assert torch.allclose(zi_out, zi_eager_0, atol=1e-5, rtol=0.0)

        zi_step.fill_(3)
        zi_graph.replay()
        torch.cuda.synchronize(device)
        zi_eager_3 = zi_denoiser(zi_latents, zi_prompt, torch.tensor([3], dtype=torch.int32, device=device))
        assert torch.allclose(zi_out, zi_eager_3, atol=1e-5, rtol=0.0)


def _assert_weight_declaration_coverage(
    declaration,
    *,
    expected_tensors: dict[str, torch.Tensor],
    excluded_tensors: dict[str, torch.Tensor],
) -> dict:
    request = weight_payload_request(declaration)
    assert request is not None
    assert request["version"] == 1
    views = request["views"]
    assert views

    names = [view["name"] for view in views]
    addresses = [view["address"] for view in views]
    assert len(names) == len(set(names)), "duplicate declared weight view names"
    assert len(addresses) == len(set(addresses)), "duplicate declared weight addresses"

    address_set = set(addresses)
    expected_addresses = {tensor.data_ptr() for tensor in expected_tensors.values()}
    missing = [name for name, tensor in expected_tensors.items() if tensor.data_ptr() not in address_set]
    leaked = [name for name, tensor in excluded_tensors.items() if tensor.data_ptr() in address_set]
    unexpected = [view["name"] for view in views if view["address"] not in expected_addresses]
    assert not missing, f"missing expected weight tensors: {missing}"
    assert not leaked, f"excluded tensors leaked into weight views: {leaked}"
    assert not unexpected, f"unexpected tensors in weight views: {unexpected}"

    groups = {view["group"] for view in views}
    assert "misc" in groups
    assert "layer-000" in groups
    return request


def test_diffusion_recipes_declare_weights_cover_active_parameters():
    assert "rebuild_weights" in inspect.signature(prepare_diffusion_model).parameters

    # 1. Z-Image-Turbo: with and without `post_quant_conv`.
    qwen3 = Qwen3Model(
        Qwen3Config(
            vocab_size=64,
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    z_encode = ZImageTurboTextEncoder(qwen3)
    z_transformer = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=4,
        dim=32,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=24,
        axes_dims=[4, 6, 6],
        axes_lens=[128, 32, 32],
    )
    for use_post_quant_conv in (False, True):
        z_vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            block_out_channels=(8, 8),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=4,
            use_quant_conv=use_post_quant_conv,
            use_post_quant_conv=use_post_quant_conv,
        )
        z_expected = {
            **{f"encode.{k}": p for k, p in z_encode.named_parameters()},
            **{f"transformer.{k}": p for k, p in z_transformer.named_parameters()},
            **{f"vae.decoder.{k}": p for k, p in z_vae.decoder.named_parameters()},
        }
        if z_vae.post_quant_conv is not None:
            z_expected.update({f"vae.post_quant_conv.{k}": p for k, p in z_vae.post_quant_conv.named_parameters()})
        z_excluded = {
            **{f"qwen3.last.{k}": p for k, p in qwen3.layers[-1].named_parameters()},
            **{f"qwen3.norm.{k}": p for k, p in qwen3.norm.named_parameters()},
            **{f"vae.encoder.{k}": p for k, p in z_vae.encoder.named_parameters()},
        }
        if z_vae.quant_conv is not None:
            z_excluded.update({f"vae.quant_conv.{k}": p for k, p in z_vae.quant_conv.named_parameters()})
        _assert_weight_declaration_coverage(
            declare_z_image_turbo_weights(z_encode, z_transformer, z_vae),
            expected_tensors=z_expected,
            excluded_tensors=z_excluded,
        )

    # Shared tiny Qwen3-VL backbone for Qwen-Image-2.1 and MiniMax-H3-Image.
    qwen3_vl = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 12,
                "rope_scaling": {"mrope_section": [2, 2, 2]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 24,
            },
        )
    )

    # 2. Qwen-Image-2.1: `encode_stage.transformer` alias must not duplicate `dit` views.
    q21_transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=4,
        out_channels=4,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        context_in_dim=24,
        axes_dims_rope=(2, 2, 4),
    )
    q21_encode = QwenImage21PrefixEncoder(qwen3_vl, q21_transformer, drop_idx=2, max_prefix_tokens=16)
    q21_vae = AutoencoderKLQwenImage21(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temperal_downsample=[False],
    )
    q21_expected = {
        **{f"encode.embed_tokens.{k}": p for k, p in q21_encode.embed_tokens.named_parameters()},
        **{f"encode.layers.{k}": p for k, p in q21_encode.layers.named_parameters()},
        **{f"transformer.{k}": p for k, p in q21_transformer.named_parameters()},
        **{f"vae.post_quant_conv.{k}": p for k, p in q21_vae.post_quant_conv.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in q21_vae.decoder.named_parameters()},
    }
    q21_excluded = {
        **{f"vl.visual.{k}": p for k, p in qwen3_vl.model.visual.named_parameters()},
        **{f"vl.lm_head.{k}": p for k, p in qwen3_vl.lm_head.named_parameters()},
        **{f"vl.norm.{k}": p for k, p in qwen3_vl.model.language_model.norm.named_parameters()},
        **{f"vae.encoder.{k}": p for k, p in q21_vae.encoder.named_parameters()},
        **{f"vae.quant_conv.{k}": p for k, p in q21_vae.quant_conv.named_parameters()},
    }
    _assert_weight_declaration_coverage(
        declare_qwen_image_21_weights(q21_encode, q21_transformer, q21_vae),
        expected_tensors=q21_expected,
        excluded_tensors=q21_excluded,
    )

    # 3. MiniMax-H3-Image: stacked PDD head buffers on denoiser and fallback without denoise_modules.
    mm_encode = MiniMaxH3ImageTextEncoder(qwen3_vl, output_layer=2)
    mm_transformer = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=4,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        patch_size=(1, 2, 2),
        text_dim=24,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
        num_pdd_heads=6,
    )
    mm_denoiser = MiniMaxH3ImageDenoiser(
        mm_transformer, width=64, height=64, text_seq_len=8, spatial_compression_ratio=16
    )
    mm_vae = AutoencoderKLMiniMaxH3Image(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 8),
        layers_per_block=1,
        norm_num_groups=4,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    )
    mm_common_excluded = {
        **{f"vl.layer2.{k}": p for k, p in qwen3_vl.model.language_model.layers[2].named_parameters()},
        **{f"vl.visual.{k}": p for k, p in qwen3_vl.model.visual.named_parameters()},
        **{f"vl.lm_head.{k}": p for k, p in qwen3_vl.lm_head.named_parameters()},
        **{f"vl.norm.{k}": p for k, p in qwen3_vl.model.language_model.norm.named_parameters()},
        **{f"vae.encoder.{k}": p for k, p in mm_vae.encoder.named_parameters()},
        **{f"vae.quant_conv.{k}": p for k, p in mm_vae.quant_conv.named_parameters()},
    }
    mm_expected_with_denoisers = {
        **{f"encode.{k}": p for k, p in mm_encode.named_parameters()},
        **{f"transformer.{k}": p for k, p in mm_transformer.named_parameters() if not k.startswith("pdd_proj_out.")},
        "denoiser_p4.pdd_weights": mm_denoiser.pdd_weights,
        "denoiser_p4.pdd_biases": mm_denoiser.pdd_biases,
        **{f"vae.post_quant_conv.{k}": p for k, p in mm_vae.post_quant_conv.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in mm_vae.decoder.named_parameters()},
    }
    mm_excluded_with_denoisers = {
        **mm_common_excluded,
        **{f"transformer.pdd_proj_out.{k}": p for k, p in mm_transformer.pdd_proj_out.named_parameters()},
    }
    _assert_weight_declaration_coverage(
        declare_minimax_h3_image_weights(mm_encode, mm_transformer, mm_vae, denoise_modules={4: mm_denoiser}),
        expected_tensors=mm_expected_with_denoisers,
        excluded_tensors=mm_excluded_with_denoisers,
    )

    mm_expected_without_denoisers = {
        **{f"encode.{k}": p for k, p in mm_encode.named_parameters()},
        **{f"transformer.{k}": p for k, p in mm_transformer.named_parameters()},
        **{f"vae.post_quant_conv.{k}": p for k, p in mm_vae.post_quant_conv.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in mm_vae.decoder.named_parameters()},
    }
    mm_excluded_without_denoisers = {
        **mm_common_excluded,
        "denoiser_p4.pdd_weights": mm_denoiser.pdd_weights,
        "denoiser_p4.pdd_biases": mm_denoiser.pdd_biases,
    }
    _assert_weight_declaration_coverage(
        declare_minimax_h3_image_weights(mm_encode, mm_transformer, mm_vae),
        expected_tensors=mm_expected_without_denoisers,
        excluded_tensors=mm_excluded_without_denoisers,
    )

    # 4. ACE-Step v1.5 XL Turbo: condition_encoder.silence_latent declared, vae.encoder dropped & weight_norm folded.
    from diffusers.models.autoencoders.autoencoder_oobleck import AutoencoderOobleck
    from diffusers.models.condition_embedders.condition_embedder_ace_step import AceStepConditionEncoder
    from diffusers.models.transformers.ace_step_transformer import AceStepTransformer1DModel

    ace_cond = AceStepConditionEncoder(
        hidden_size=32,
        intermediate_size=64,
        text_hidden_dim=24,
        timbre_hidden_dim=8,
        num_lyric_encoder_hidden_layers=2,
        num_timbre_encoder_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=4,
    )
    ace_dit = AceStepTransformer1DModel(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        in_channels=24,
        audio_acoustic_hidden_dim=8,
        patch_size=2,
        sliding_window=4,
        encoder_hidden_size=32,
        is_turbo=True,
        model_version="turbo",
    )
    with torch.backends.mkldnn.flags(enabled=False):
        ace_vae = AutoencoderOobleck(
            encoder_hidden_size=16,
            downsampling_ratios=[4, 6, 8, 10],
            channel_multiples=[1, 1, 2, 2],
            decoder_channels=8,
            decoder_input_channels=8,
            audio_channels=2,
            sampling_rate=48000,
        )
    ace_excluded = {f"vae.encoder.{k}": p for k, p in ace_vae.encoder.named_parameters()}
    fold_oobleck_decoder_and_drop_encoder(ace_vae)
    ace_expected = {
        **{f"qwen3.{k}": p for k, p in qwen3.named_parameters()},
        **{f"cond.{k}": p for k, p in ace_cond.named_parameters()},
        "cond.silence_latent": ace_cond.silence_latent,
        **{f"dit.{k}": p for k, p in ace_dit.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in ace_vae.decoder.named_parameters()},
    }
    _assert_weight_declaration_coverage(
        declare_acestep_weights(qwen3, ace_cond, ace_dit, ace_vae),
        expected_tensors=ace_expected,
        excluded_tensors=ace_excluded,
    )

    # 5. Krea-2-Turbo: encode_stage shares transformer.text_fusion/txt_in without duplicating dit views,
    # and drops Qwen3-VL visual tower, language_model.layers[2], language_model.norm, and VAE encoder/quant_conv.
    krea_dit = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        timestep_embed_dim=16,
        text_hidden_dim=24,
        num_text_layers=2,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=48,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
    )
    krea_encode = Krea2TextEncoder(
        qwen3_vl,
        krea_dit,
        max_text_tokens=32,
        select_layers=(1, 2),
        prefix_len=4,
        suffix_token_ids=(1, 2, 3),
    )
    krea_vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temperal_downsample=[False],
    )
    krea_expected = {
        **{f"encode.embed_tokens.{k}": p for k, p in krea_encode.embed_tokens.named_parameters()},
        **{f"encode.layers.{k}": p for k, p in krea_encode.layers.named_parameters()},
        **{f"transformer.{k}": p for k, p in krea_dit.named_parameters()},
        **{f"vae.post_quant_conv.{k}": p for k, p in krea_vae.post_quant_conv.named_parameters()},
        **{f"vae.decoder.{k}": p for k, p in krea_vae.decoder.named_parameters()},
    }
    krea_excluded = {
        **{f"vl.layer2.{k}": p for k, p in qwen3_vl.model.language_model.layers[2].named_parameters()},
        **{f"vl.visual.{k}": p for k, p in qwen3_vl.model.visual.named_parameters()},
        **{f"vl.lm_head.{k}": p for k, p in qwen3_vl.lm_head.named_parameters()},
        **{f"vl.norm.{k}": p for k, p in qwen3_vl.model.language_model.norm.named_parameters()},
        **{f"vae.encoder.{k}": p for k, p in krea_vae.encoder.named_parameters()},
        **{f"vae.quant_conv.{k}": p for k, p in krea_vae.quant_conv.named_parameters()},
    }
    _assert_weight_declaration_coverage(
        declare_krea2_weights(krea_encode, krea_dit, krea_vae),
        expected_tensors=krea_expected,
        excluded_tensors=krea_excluded,
    )


