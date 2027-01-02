# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA unit tests for the Ideogram 4.6 dev recipe."""

from __future__ import annotations

import json
from pathlib import Path

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_ideogram4_6 import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    Ideogram46Transformer2DModel,
)
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import (
    _logit_normal_sigmas,
    _reference_position_ids,
    _resolution_aware_mu,
)
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLModel

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.ideogram46.bootstrap import (
    PreparationConfig,
    declare_ideogram46_weights,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.ideogram46.model import (
    Ideogram46Decoder,
    Ideogram46Denoiser,
    Ideogram46TextEncoder,
    pack_ideogram_ref_latents,
)
from hyperflare_diffusion_recipes.recipes.ideogram46.recipe import Ideogram46Parameters


def _tiny_ideogram46(dtype: torch.dtype = torch.float32):
    torch.manual_seed(11)
    te_cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "deepstack_visual_indexes": [0],
        },
    )
    te = Qwen3VLModel(te_cfg).to(dtype=dtype).eval()
    te.visual = None
    # 2 activation layers * hidden_size 16 = 32 llm_features_dim
    # ae_channels=4, patch=2 -> in_channels=16, ref_patch=4 -> ref_in_channels=64
    dit = Ideogram46Transformer2DModel(
        in_channels=16,
        ref_in_channels=64,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        intermediate_size=64,
        adaln_dim=16,
        llm_features_dim=32,
        rope_theta=5_000_000,
        mrope_section=(4, 2, 2),
    ).to(dtype=dtype).eval()
    vae = AutoencoderKLFlux2(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 8),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        patch_size=(2, 2),
        use_quant_conv=True,
        use_post_quant_conv=True,
    ).to(dtype=dtype).eval()
    vae.bn.running_mean.zero_()
    vae.bn.running_var.fill_(1.0)
    return te, dit, vae


def test_ideogram46_catalog_and_weights():
    assert "ideogram-4.6-dev" in aliases()
    resolved = resolve("ideogram-4.6-dev")
    assert resolved.recipe.name == "ideogram46"
    assert isinstance(resolved.recipe.parameters, Ideogram46Parameters)

    te, dit, vae = _tiny_ideogram46(torch.float32)
    enc = Ideogram46TextEncoder(te, dit, max_text_tokens=16, activation_layers=(1, 3), pad_token_id=0)
    decl = declare_ideogram46_weights(enc, dit, vae)
    names = [v.name for v in decl.views] if hasattr(decl, "views") else []
    assert len(names) == len(set(names))
    assert len(decl.components) > 0


def test_ideogram46_text_and_denoiser_t2i_and_ref_parity():
    te, dit, vae = _tiny_ideogram46(torch.float32)
    taps = (1, 3)
    enc = Ideogram46TextEncoder(te, dit, max_text_tokens=12, activation_layers=taps, pad_token_id=0, assistant_suffix_ids=(5, 6)).eval()

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask = torch.ones_like(ids)
    pos = torch.arange(4, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        te.language_model.config.tie_last_hidden_states = False
        ref_hs = te(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True).hidden_states
        selected = [ref_hs[i + 1] for i in taps]
        feats = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(1, 4, -1)
        ref_proj = dit.llm_cond_proj(dit.llm_cond_norm(feats))
        got_proj, got_mask = enc.encode_features(ids, text_length=torch.tensor([4]), append_assistant_suffix=False)
    assert got_mask.all()
    assert torch.allclose(got_proj, ref_proj, atol=1e-5)

    # 1-ref edit denoiser parity (width=32, height=32, vae_spatial_compression=2, patch=2 -> 8x8=64 image patches)
    # ref latent (1, 4, 4, 4) -> ref_patch=4 -> 1x1=1 ref token of dim 64
    denoiser = Ideogram46Denoiser(
        dit,
        width=32,
        height=32,
        max_text_tokens=6,
        max_ref_images=1,
        max_ref_tokens_per_image=4,
        max_steps=4,
        vae_spatial_compression=2,
    ).eval()

    text_len = 4
    prompt_emb = torch.zeros((1, 6, 32))
    prompt_emb[:, :text_len] = ref_proj
    raw_ref_z = torch.randn((1, 4, 4, 4))
    bn_mean = vae.bn.running_mean
    bn_std = torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps)
    ref_tok, ref_grid = pack_ideogram_ref_latents(raw_ref_z, bn_mean=bn_mean, bn_std=bn_std)
    ref_buf = torch.zeros((1, 4, 64))
    ref_buf[0, :1] = ref_tok
    latents = torch.randn((1, 64, 16))

    mu = _resolution_aware_mu(height=32, width=32, base_mu=1.25, alpha=0.25)
    sigmas = _logit_normal_sigmas(4, mu, std=2.25)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, use_dynamic_shifting=False)
    sched.set_timesteps(sigmas=sigmas.tolist())
    t_sched = sched.timesteps[0]
    t_model = (1.0 - t_sched.float() / 1000.0).reshape(1)

    # Direct reference pipeline call on compact [text(4) | ref(1) | image(64)]
    cond_len = text_len + 1
    packed_ref = torch.cat((torch.zeros((1, cond_len, 16)), latents), dim=1)
    ref_h = torch.zeros((1, cond_len, 64))
    ref_h[0, text_len:cond_len] = ref_tok
    t_pos = torch.arange(text_len).unsqueeze(1).expand(text_len, 3)
    r_pos = _reference_position_ids([ref_grid], start_position=text_len)
    gh = gw = 8
    hi = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    wi = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    i_pos = torch.stack([torch.zeros_like(hi), hi, wi], dim=1) + IMAGE_POSITION_OFFSET
    pos_ids = torch.cat((t_pos, r_pos, i_pos), dim=0).unsqueeze(0)
    ind = torch.cat(
        (
            torch.full((1, text_len), LLM_TOKEN_INDICATOR, dtype=torch.long),
            torch.full((1, 1), INPUT_IMAGE_LATENT_INDICATOR, dtype=torch.long),
            torch.full((1, 64), OUTPUT_IMAGE_INDICATOR, dtype=torch.long),
        ),
        dim=1,
    )
    seg = torch.full((1, cond_len + 64), 1, dtype=torch.long)
    with torch.no_grad():
        ref_v = dit(
            hidden_states=packed_ref,
            timestep=t_model,
            encoder_hidden_states=feats,
            reference_hidden_states=ref_h,
            position_ids=pos_ids,
            segment_ids=seg,
            indicator=ind,
            return_dict=False,
        )[0][:, cond_len:]
        ref_next = sched.step(-ref_v, t_sched, latents, return_dict=False)[0]
        got_next = denoiser(
            latents,
            prompt_emb,
            torch.tensor([0]),
            text_length=torch.tensor([text_len]),
            ref_latents=ref_buf,
            ref_grids=torch.tensor([[ref_grid[0], ref_grid[1]]], dtype=torch.int32),
            ref_count=torch.tensor([1], dtype=torch.int32),
            step_count=torch.tensor([4]),
        )
    assert torch.allclose(got_next, ref_next, atol=1e-4, rtol=0.0)

    # Also verify unused pad mask doesn't leak NaNs (no reference, short text).
    with torch.no_grad():
        got_t2i = denoiser(
            latents,
            prompt_emb,
            torch.tensor([0]),
            text_length=torch.tensor([2]),
            ref_latents=torch.zeros_like(ref_buf),
            ref_grids=torch.zeros((1, 2), dtype=torch.int32),
            ref_count=torch.tensor([0], dtype=torch.int32),
            step_count=torch.tensor([4]),
        )
    assert torch.isfinite(got_t2i).all()

    dec = Ideogram46Decoder(vae, width=32, height=32, vae_spatial_compression=2).eval()
    with torch.no_grad():
        rgb = dec(latents)
    assert rgb.shape == (1, 32, 32, 3) and rgb.dtype == torch.uint8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ideogram46_end_to_end_cuda_graph_capture_and_replay(tmp_path: Path):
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

    te, dit, vae = _tiny_ideogram46(torch.bfloat16)
    params = Ideogram46Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        resolutions=DiffusionResolutionsParameters(catalog="32x32", spatial_multiple=16, min_side=16, max_side=256),
        steps=4,
        max_text_tokens=64,
        max_reference_images=1,
    )
    cfg = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)
    prepared = prepare_from_modules(
        text_encoder=te,
        transformer=dit,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=cfg,
        text_buckets=(64,),
        patch_capacities=(16,),
        activation_layers=(1, 3),
        pad_token_id=0,
        assistant_suffix_ids=(5, 6),
        ref_canvases=((32, 32),),
        max_ref_tokens_per_image=4,
        vae_spatial_compression=2,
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
        prepared.buffers["sampling_seed"].fill_(7)
        prepared.buffers["diffusion_step_count"].fill_(4)
        prepared.buffers["query_lengths"].fill_(4)
        prepared.buffers["token_ids"][:4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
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
