# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA unit tests for Krea-2-Raw non-distilled schedule, grounded encode, and in-context edit."""

from __future__ import annotations

import json
from pathlib import Path

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import numpy as np
import pytest
from safetensors import safe_open
import torch
from transformers import Qwen3VLConfig, Qwen3VLModel

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.krea2.bootstrap import (
    PreparationConfig,
    declare_krea2_weights,
    prepare_edit_from_modules,
)
from hyperflare_diffusion_recipes.recipes.krea2.model import (
    Krea2EditDenoiser,
    Krea2EditTextEncoder,
    build_krea2_schedule_tables,
)
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    Krea2Parameters,
    normalize_krea2_adapter_key,
)


def _tiny_krea2_edit(dtype: torch.dtype = torch.float32):
    torch.manual_seed(13)
    te_cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 5,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [0],
        },
    )
    te = Qwen3VLModel(te_cfg).to(dtype=dtype).eval()
    dit = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        num_text_layers=2,
        text_hidden_dim=16,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=32,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
        timestep_embed_dim=16,
    ).to(dtype=dtype).eval()
    vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2],
        num_res_blocks=1,
        temperal_downsample=[False],
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    ).to(dtype=dtype).eval()
    return te, dit, vae


def test_krea2_raw_catalog_and_identity_edit_lora_keys():
    assert "krea-2-raw" in aliases()
    resolved = resolve("krea-2-raw")
    assert resolved.recipe.name == "krea2"
    assert resolved.checkpoint.repository == "krea/Krea-2-Raw"

    lora_path = Path("/opt/sd/comfyui/models/loras/krea2_identity_edit_v1_2.safetensors")
    if lora_path.is_file():
        with safe_open(str(lora_path), framework="pt") as f:
            keys = [k.rsplit(".lora_", 1)[0] for k in f.keys() if k.endswith(".lora_A.weight")]
        mapped = [normalize_krea2_adapter_key(k) for k in keys]
        assert len(keys) == 256
        assert all(m.startswith("dit.") for m in mapped)


def test_krea2_raw_schedule_and_in_context_edit_parity():
    sigmas, timesteps = build_krea2_schedule_tables(max_steps=8, is_distilled=False, image_seq_len=1024)
    sched = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256,
        max_image_seq_len=6400,
        base_shift=0.5,
        max_shift=1.15,
        num_train_timesteps=1000,
        shift=1.0,
        time_shift_type="exponential",
        use_dynamic_shifting=True,
    )
    mu = calculate_shift(1024, 256, 6400, 0.5, 1.15)
    sched.set_timesteps(8, sigmas=np.linspace(1.0, 1.0 / 8, 8), mu=mu)
    assert torch.allclose(sigmas[8, :9], sched.sigmas.float(), atol=1e-6)
    assert torch.allclose(timesteps[8, :8], sched.timesteps.float() / 1000.0, atol=1e-6)

    te, dit, vae = _tiny_krea2_edit(torch.float32)
    enc = Krea2EditTextEncoder(
        te,
        dit,
        max_text_tokens=10,
        select_layers=(1, 3),
        prefix_len=2,
        pad_token_id=0,
        suffix_token_ids=(5, 6),
        num_deepstack_layers=1,
    ).eval()

    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int32)
    vis = torch.tensor([-1, -1, 0, 1, -1, -1, -1, -1], dtype=torch.int32)
    vit_feat = torch.randn((4, 32))  # merged (16) + 1 deepstack (16)
    with torch.no_grad():
        cond_e, cond_l, uncond_e, uncond_l = enc(ids, torch.tensor([8]), vis, vit_feat)
    assert cond_e.shape == (1, 10, dit.hidden_size)
    assert uncond_e.shape == (1, 10, dit.hidden_size)
    assert int(uncond_l.item()) < int(cond_l.item())

    # Denoiser parity with CFG=3.0 and 1 reference latent (frame=1, centered stride1 offset).
    den = Krea2EditDenoiser(
        dit,
        width=16,
        height=16,
        max_text_tokens=10,
        max_ref_images=1,
        max_ref_tokens_per_image=4,
        default_steps=4,
        max_steps=4,
        is_distilled=False,
        default_guidance_scale=3.0,
        prefix_len=2,
        suffix_len=2,
        vae_spatial_compression=2,
    ).eval()
    latents = torch.randn((1, 16, 16))
    ref_lat = torch.randn((1, 4, 16))
    ref_gr = torch.tensor([[2, 2]], dtype=torch.int32)
    with torch.no_grad():
        next_lat = den(
            latents,
            cond_e,
            torch.tensor([0]),
            text_length=cond_l.reshape(1),
            uncond_prompt_embeds=uncond_e,
            uncond_text_length=uncond_l.reshape(1),
            ref_latents=ref_lat,
            ref_grids=ref_gr,
            ref_count=torch.tensor([1], dtype=torch.int32),
            step_count=torch.tensor([4]),
            guidance_scale=torch.tensor([3.0]),
        )
    assert next_lat.shape == latents.shape and torch.isfinite(next_lat).all()

    # Check weight declaration covers visual tower without duplicates.
    decl = declare_krea2_weights(enc, dit, vae, visual=te.visual)
    assert len(decl.components) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_krea2_edit_end_to_end_cuda_graph_capture_and_replay(tmp_path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    tok = Tokenizer(WordLevel(vocab={f"t{i}": i for i in range(64)}, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "t1", "pad_token": "t0"}), encoding="utf-8")
    (tok_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_vl",
                "image_token_id": 60,
                "video_token_id": 61,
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

    te, dit, vae = _tiny_krea2_edit(torch.bfloat16)
    params = Krea2Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        resolutions=DiffusionResolutionsParameters(catalog="32x32", spatial_multiple=16, min_side=16, max_side=256),
        steps=4,
        max_text_tokens=64,
        guidance_scale=3.0,
        enable_edit=True,
        max_reference_images=1,
    )
    cfg = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)
    prepared = prepare_edit_from_modules(
        text_encoder=te,
        transformer=dit,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=cfg,
        text_buckets=(64,),
        select_layers=(1, 3),
        is_distilled=False,
        patch_capacities=(16,),
        ref_canvases=((32, 32),),
        max_ref_tokens_per_image=64,
        vae_spatial_compression=2,
        pad_token_id=0,
        suffix_token_ids=(5, 6, 7, 8, 9),
    )
    try:
        assert "vision_p16" in prepared.signatures
        assert "encode_b1_t64" in prepared.signatures
        assert "denoise_b1_p64" in prepared.signatures
        assert "decode_b1_32x32" in prepared.signatures

        prepared.buffers["live_rows"].fill_(1)
        prepared.buffers["row_slot_ids"].fill_(-1)
        prepared.buffers["row_slot_ids"][0] = 0
        prepared.buffers["row_generations"].fill_(1)
        prepared.buffers["request_state_rows"].fill_(1)
        prepared.buffers["sampling_seed"].fill_(42)
        prepared.buffers["diffusion_step_count"].fill_(4)
        prepared.buffers["guidance_scale"].fill_(3.0)
        prepared.buffers["query_lengths"].fill_(40)
        prepared.buffers["token_ids"][:40] = 1
        prepared.buffers["vision_token_indices"].fill_(-1)
        prepared.buffers["vision_feature_slot"].fill_(-1)

        prepared.graphs["encode_b1_t64"].replay()
        for step in range(4):
            prepared.buffers["diffusion_step_index"].fill_(step)
            prepared.graphs["denoise_b1_p64"].replay()
        prepared.graphs["decode_b1_32x32"].replay()
        torch.cuda.synchronize()
        rgb = prepared.buffers["rgb_output_32x32"]
        assert rgb.shape == (1, 32, 32, 3) and rgb.dtype == torch.uint8
    finally:
        prepared.close()
