# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA unit tests for the Anima / AniSee (`CosmosTransformer3DModel`) recipe."""

from __future__ import annotations

import json
from pathlib import Path

from diffusers.models import AnimaTextConditioner, CosmosTransformer3DModel
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import pytest
from safetensors import safe_open
import torch
from transformers import Qwen3Config, Qwen3Model

from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.anima.bootstrap import (
    PreparationConfig,
    declare_anima_weights,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.anima.model import (
    AnimaDecoder,
    AnimaDenoiser,
    AnimaTextEncoder,
    pack_anima_latents,
)
from hyperflare_diffusion_recipes.recipes.anima.recipe import (
    FLOW_SHIFT,
    AnimaParameters,
    normalize_anima_adapter_key,
)


def _tiny_anima_modules(dtype: torch.dtype = torch.float32):
    torch.manual_seed(7)
    te = Qwen3Model(
        Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    ).to(dtype=dtype).eval()
    cond = AnimaTextConditioner(
        source_dim=32,
        target_dim=32,
        model_dim=32,
        num_layers=1,
        num_attention_heads=4,
        mlp_ratio=2.0,
        target_vocab_size=64,
        min_sequence_length=16,
    ).to(dtype=dtype).eval()
    dit = CosmosTransformer3DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=1,
        mlp_ratio=2.0,
        text_embed_dim=32,
        adaln_lora_dim=16,
        max_size=(8, 32, 32),
        patch_size=(1, 2, 2),
        rope_scale=(1.0, 4.0, 4.0),
        concat_padding_mask=True,
        extra_pos_embed_type=None,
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
    return te, cond, dit, vae


def test_anima_catalog_and_key_normalization():
    assert "anima-base" in aliases()
    resolved = resolve("anima-base")
    assert resolved.recipe.name == "anima"
    assert isinstance(resolved.recipe.parameters, AnimaParameters)

    assert (
        normalize_anima_adapter_key("diffusion_model.blocks.0.self_attn.q_proj")
        == "dit.transformer_blocks.0.attn1.to_q"
    )
    assert (
        normalize_anima_adapter_key("lora_unet_blocks_9_self_attn_v_proj")
        == "dit.transformer_blocks.9.attn1.to_v"
    )
    assert (
        normalize_anima_adapter_key("diffusion_model.blocks.3.adaln_modulation_mlp.1")
        == "dit.transformer_blocks.3.norm3.linear_1"
    )
    assert (
        normalize_anima_adapter_key("model.diffusion_model.llm_adapter.blocks.0.self_attn.o_proj")
        == "text_conditioner.blocks.0.self_attn.o_proj"
    )

    real_lora = Path("/opt/sd/comfyui/models/loras/nyalia_anima_v13_000001000.safetensors")
    if real_lora.is_file():
        with safe_open(str(real_lora), framework="pt") as f:
            sample_keys = [k.rsplit(".lora_", 1)[0] for k in f.keys() if k.endswith(".lora_A.weight")]
        mapped = [normalize_anima_adapter_key(k) for k in sample_keys]
        assert all(m.startswith("dit.transformer_blocks.") for m in mapped)


def test_anima_text_encoder_and_denoiser_parity():
    te, cond, dit, vae = _tiny_anima_modules(torch.float32)
    stage = AnimaTextEncoder(te, cond, min_sequence_length=16).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    mask = torch.ones_like(input_ids)
    with torch.no_grad():
        ref_q = te(input_ids=input_ids, attention_mask=mask).last_hidden_state
        ref_c = cond(
            source_hidden_states=ref_q,
            target_input_ids=input_ids,
            target_attention_mask=mask,
            source_attention_mask=mask,
        )
        got_c = stage.encode_direct(input_ids, mask, input_ids, mask)
    assert torch.allclose(got_c, ref_c, atol=1e-5)

    # Denoiser parity (CFG=4.0)
    denoiser = AnimaDenoiser(
        dit,
        width=64,
        height=64,
        max_steps=10,
        shift=FLOW_SHIFT,
        default_guidance_scale=4.0,
        vae_spatial_compression=2,
    ).eval()
    lat_5d = torch.randn((1, 4, 1, 32, 32))
    packed = pack_anima_latents(lat_5d)
    neg_c = torch.zeros_like(got_c)
    sched = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256,
        base_shift=0.5,
        invert_sigmas=False,
        max_image_seq_len=4096,
        max_shift=1.15,
        num_train_timesteps=1000,
        shift=FLOW_SHIFT,
        shift_terminal=None,
        stochastic_sampling=False,
        time_shift_type="exponential",
    )
    sched.set_timesteps(4)
    with torch.no_grad():
        t_norm = (sched.timesteps[0] / 1000.0).reshape(1)
        pm = torch.zeros((1, 1, 32, 32))
        v_c = dit(hidden_states=lat_5d, timestep=t_norm, encoder_hidden_states=got_c, padding_mask=pm, return_dict=False)[0]
        v_u = dit(hidden_states=lat_5d, timestep=t_norm, encoder_hidden_states=neg_c, padding_mask=pm, return_dict=False)[0]
        v_ref = v_u + 4.0 * (v_c - v_u)
        expected_next = lat_5d + (sched.sigmas[1] - sched.sigmas[0]) * v_ref
        got_next, _, _ = denoiser(
            packed,
            got_c,
            torch.tensor([0]),
            total_steps=torch.tensor([4]),
            neg_prompt_embeds=neg_c,
            guidance_scale=torch.tensor([4.0]),
        )
    assert torch.allclose(got_next, pack_anima_latents(expected_next), atol=1e-4)

    # Decoder output shape/dtype
    dec = AnimaDecoder(vae, width=16, height=16, vae_spatial_compression=2).eval()
    p_small = pack_anima_latents(torch.randn((1, 4, 1, 8, 8)))
    with torch.no_grad():
        rgb = dec(p_small)
    assert rgb.shape == (1, 16, 16, 3) and rgb.dtype == torch.uint8

    # Weight declaration coverage
    decl = declare_anima_weights(te, cond, dit, vae)
    assert len(decl.components) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_anima_end_to_end_cuda_graph_capture_and_replay(tmp_path: Path):
    from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    tok = Tokenizer(WordLevel(vocab={f"t{i}": i for i in range(64)}, unk_token="t0"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "t1"}), encoding="utf-8")

    te, cond, dit, vae = _tiny_anima_modules(torch.bfloat16)
    params = AnimaParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x64", spatial_multiple=16, min_side=16, max_side=256
        ),
        steps=4,
        max_text_tokens=64,
        guidance_scale=4.0,
    )
    cfg = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)
    prepared = prepare_from_modules(
        text_encoder=te,
        text_conditioner=cond,
        transformer=dit,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=cfg,
        text_buckets=(64,),
    )
    try:
        assert set(prepared.signatures) == {"encode_b1_t64", "denoise_b1_p256", "decode_b1_64x64"}
        prepared.buffers["live_rows"].fill_(1)
        prepared.buffers["row_slot_ids"].fill_(-1)
        prepared.buffers["row_slot_ids"][0] = 0
        prepared.buffers["row_generations"].fill_(1)
        prepared.buffers["request_state_rows"].fill_(1)
        prepared.buffers["sampling_seed"].fill_(42)
        prepared.buffers["diffusion_step_count"].fill_(4)
        prepared.buffers["guidance_scale"].fill_(4.0)
        prepared.buffers["query_lengths"].fill_(4)
        prepared.buffers["token_ids"][:4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")

        prepared.graphs["encode_b1_t64"].replay()
        for step in range(4):
            prepared.buffers["diffusion_step_index"].fill_(step)
            prepared.graphs["denoise_b1_p256"].replay()
        prepared.graphs["decode_b1_64x64"].replay()
        torch.cuda.synchronize()
        rgb = prepared.buffers["rgb_output_64x64"]
        assert rgb.shape == (1, 64, 64, 3) and rgb.dtype == torch.uint8
    finally:
        prepared.close()
