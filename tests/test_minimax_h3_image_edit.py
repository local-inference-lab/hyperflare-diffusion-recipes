# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for unified MiniMax-H3-Image T2I, multi-reference editing, and MXFP8 planning."""

from __future__ import annotations

from dataclasses import replace

from diffusers import MiniMaxH3Scheduler
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan
from ignition.preparation.rebuild_manifest import weight_payload_request
import jinja2
import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.components.flow_matching import minimax_h3_image_sigmas
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import (
    declare_minimax_h3_image_weights,
    is_minimax_h3_image_dit_mxfp8_linear,
    is_minimax_h3_image_text_mxfp8_linear,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
    MiniMaxH3ImageVisionEncoder,
    MiniMaxH3ImageVisionInputs,
    MiniMaxH3ImageVisionState,
    PreparedMiniMaxH3ImageVisionGeneration,
    patchify_minimax_image_latents,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    MINIMAX_H3_IMAGE_CHAT_TEMPLATE,
    MINIMAX_H3_IMAGE_TAG,
    MINIMAX_H3_TEXT_TAG,
    RECIPE,
    REFERENCE_NOISE_AUG,
)


def _tiny_qwen3vl() -> Qwen3VLForConditionalGeneration:
    return Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 6,
                "max_position_embeddings": 256,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [1, 1, 1], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "in_channels": 3,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "out_hidden_size": 24,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [0],
            },
            image_token_id=4,
            video_token_id=5,
        )
    ).eval()


def _tiny_dit() -> MiniMaxH3ImageTransformer2DModel:
    return MiniMaxH3ImageTransformer2DModel(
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


def test_minimax_h3_image_chat_template_t2i_and_multiref():
    tpl = jinja2.Template(MINIMAX_H3_IMAGE_CHAT_TEMPLATE)
    assert tpl.render(messages=[{"role": "user", "content": "a red fox"}], add_generation_prompt=True) == "a red fox"
    edit1 = tpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "a"}},
                    {"type": "text", "text": "Put <Picture 1> on the moon"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert edit1 == "Picture 1: <|vision_start|><|image_pad|><|vision_end|>Put <Picture 1> on the moon"
    edit2 = tpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "a"}},
                    {"type": "image_url", "image_url": {"url": "b"}},
                    {"type": "text", "text": "Combine <Picture 1> and <Picture 2>"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert edit2 == (
        "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
        "Picture 2: <|vision_start|><|image_pad|><|vision_end|>"
        "Combine <Picture 1> and <Picture 2>"
    )


def test_minimax_h3_image_mxfp8_planner_and_rank_filtering():
    model = resolve("minimax-h3-image")
    gpus = tuple(Gpu(i, "SM120", f"GPU-{i}", 96 << 30, 94 << 30, (12, 0)) for i in range(4))
    bf16_params = RECIPE.parameters
    mxfp8_params = replace(RECIPE.parameters, quantization="mxfp8")

    ctx = ParameterContext(recipe=RECIPE, checkpoint=model.checkpoint, defaults=RECIPE.parameters)
    mxfp8_params.validate(replace(ctx, world_size=1))
    with pytest.raises(UsageError, match="one rank"):
        mxfp8_params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="one rank"):
        plan(RECIPE, model.checkpoint, gpus, selected=(0, 1), parameters=mxfp8_params)

    bf16_fit = fit(RECIPE, model.checkpoint, gpus[:1], parameters=bf16_params)
    mxfp8_fit = fit(RECIPE, model.checkpoint, gpus[:1], parameters=mxfp8_params)
    assert not bf16_fit.fits
    assert mxfp8_fit.fits
    assert mxfp8_fit.weights_bytes < bf16_fit.weights_bytes

    lin128 = torch.nn.Linear(128, 256, bias=False)
    assert is_minimax_h3_image_text_mxfp8_linear("layers.0.self_attn.q_proj", lin128)
    assert not is_minimax_h3_image_text_mxfp8_linear("embed_tokens", lin128)
    assert is_minimax_h3_image_dit_mxfp8_linear("transformer_blocks.0.attn.to_q", lin128)
    assert is_minimax_h3_image_dit_mxfp8_linear("token_refiner.refiner_blocks.0.ff.net.2", lin128)
    assert not is_minimax_h3_image_dit_mxfp8_linear("transformer_blocks.0.adaln_proj.linear", lin128)


@pytest.mark.parametrize("text_capacity", [5, 32])
def test_minimax_h3_image_padded_prompt_refiner_parity(text_capacity: int):
    torch.manual_seed(0)
    dit = _tiny_dit()
    denoiser = MiniMaxH3ImageDenoiser(
        dit, width=64, height=64, text_seq_len=text_capacity, spatial_compression_ratio=16
    ).eval()
    text_seq_len = 5
    latents_4d = torch.randn((1, 4, 4, 4), dtype=torch.float32)
    packed_ours = patchify_minimax_image_latents(latents_4d)
    packed_ref = packed_ours.clone()
    prompt_embeds = torch.randn((1, text_seq_len, 24), dtype=torch.float32)
    padded_prompt = torch.nn.functional.pad(prompt_embeds, (0, 0, 0, text_capacity - text_seq_len))
    text_length = torch.tensor([text_seq_len], dtype=torch.int32) if text_capacity > text_seq_len else None

    text_tags = torch.full((text_seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
    pos_ids, tok_tags, img_idx, txt_idx, _ = build_image_packed_sequence(
        text_tags, [], 4, 4, (1, 2, 2), MINIMAX_H3_IMAGE_TAG
    )
    sigmas, _ = minimax_h3_image_sigmas()
    sched = MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")
    sched.set_timesteps(sigmas=sigmas)
    t_idx = torch.zeros((pos_ids.shape[0],), dtype=torch.long)

    with torch.no_grad():
        for step_idx in range(FIXED_PDD_STEPS):
            t_val = sched.timesteps[step_idx]
            ref_vel = dit(
                hidden_states=packed_ref,
                encoder_hidden_states=prompt_embeds,
                timestep=t_val.reshape(1),
                timestep_indices=t_idx,
                token_tags=tok_tags,
                position_ids=pos_ids.to(torch.float32),
                image_indices=img_idx,
                text_indices=txt_idx,
                pdd_step_index=step_idx,
                return_dict=False,
            )[0]
            packed_ref = sched.step(ref_vel.float(), t_val, packed_ref, return_dict=False)[0]
            packed_ours = denoiser(packed_ours, padded_prompt, torch.tensor(step_idx, dtype=torch.int32), text_length=text_length)
            torch.testing.assert_close(packed_ours, packed_ref, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("num_refs", [0, 1, 2])
def test_minimax_h3_image_refined_edit_matches_diffusers_transformer(num_refs: int):
    torch.manual_seed(7)
    vl = _tiny_qwen3vl()
    dit = _tiny_dit()
    enc = MiniMaxH3ImageTextEncoder(
        vl, output_layer=2, vision_start_token_id=2, image_token_id=4, vision_end_token_id=3, num_deepstack=1
    ).eval()

    max_tokens = 24
    max_vit = 2
    ref_canvases = ((64, 64),)
    max_ref_patches = 4
    # Build raw ids: for each ref, [10 (label), 2 (vstart), 4 (img), 3 (vend)], then [11, 12] prompt.
    seq: list[int] = []
    vis_list: list[int] = []
    f_idx = 0
    for _ in range(num_refs):
        seq.extend([10, 2, 4, 3])
        vis_list.extend([-1, -1, f_idx, -1])
        f_idx += 1
    seq.extend([11, 12])
    vis_list.extend([-1, -1])
    live_len = len(seq)

    input_ids = torch.zeros((max_tokens,), dtype=torch.long)
    input_ids[:live_len] = torch.tensor(seq, dtype=torch.long)
    vis_idx = torch.full((max_tokens,), -1, dtype=torch.int32)
    vis_idx[:live_len] = torch.tensor(vis_list, dtype=torch.int32)
    vit_features = torch.randn((3, max_vit, 2 * 24))
    raw_features = torch.zeros((3,), dtype=torch.int32)
    raw_features[:num_refs] = 1
    has_ref = torch.tensor([num_refs > 0], dtype=torch.bool)

    with torch.no_grad():
        refined, tags, q_len = enc.encode_and_refine(
            input_ids,
            torch.tensor([live_len], dtype=torch.int32),
            transformer=dit,
            vision_token_indices=vis_idx,
            vit_features=vit_features,
            has_ref_image=has_ref,
            raw_features=raw_features,
            max_vit_tokens=max_vit,
            max_cond_tokens=max_tokens,
        )
        assert int(q_len.item()) == live_len

        # Verify raw unrefined Qwen3-VL layer-2 embeddings + reference MiniMaxH3ImageTransformer2DModel.
        raw_hidden = enc.embed_tokens(input_ids[:live_len]).unsqueeze(0)
        for p in range(live_len):
            if vis_list[p] >= 0:
                raw_hidden[0, p] = vit_features[vis_list[p], 0, :24]
        pos_1d = torch.arange(live_len, dtype=torch.long)
        cos, sin = enc.rotary_emb(raw_hidden, pos_1d.view(1, 1, live_len).expand(3, 1, live_len))
        mask = torch.tril(torch.ones((live_len, live_len), dtype=torch.bool)).view(1, 1, live_len, live_len)
        lm = torch.ones((live_len,), dtype=torch.bool)
        for l_idx, layer in enumerate(enc.layers):
            raw_hidden = enc._run_qwen3vl_layer(layer, raw_hidden, cos, sin, cu_seqlens=None, cpu_attn_mask=mask, live_mask=lm)
            if l_idx == 0 and num_refs > 0:
                for p in range(live_len):
                    if vis_list[p] >= 0:
                        raw_hidden[0, p] = raw_hidden[0, p] + vit_features[vis_list[p], 0, 24:]

        denoiser = MiniMaxH3ImageDenoiser(
            dit,
            width=64,
            height=64,
            text_seq_len=max_tokens,
            ref_vae_canvases=ref_canvases,
            max_ref_patches=max_ref_patches,
            max_images=3,
            spatial_compression_ratio=16,
        ).eval()

        target_latents = torch.randn((1, 4, 16), dtype=torch.float32)
        ref_clean = torch.randn((3, max_ref_patches, 16), dtype=torch.float32)
        ref_noise = torch.randn((3, max_ref_patches, 16), dtype=torch.float32)
        t_aug = torch.tensor(REFERENCE_NOISE_AUG, dtype=torch.float32)
        ref_noised = t_aug * ref_clean + (1.0 - t_aug) * ref_noise
        ref_grids = torch.zeros((3, 2), dtype=torch.int32)
        ref_grids[:num_refs] = 4

        ours_vel = denoiser.predict_velocity_refined(
            target_latents,
            refined,
            tags,
            q_len,
            0,
            ref_latents=ref_noised.unsqueeze(0),
            ref_grids=ref_grids.unsqueeze(0),
            ref_count=torch.tensor([num_refs], dtype=torch.int32),
            ref_noise=None,
        )

        # Reference transformer call using unrefined `raw_hidden` and `[ref_0..ref_{K-1}, target]`.
        ref_tags_1d = tags[0, :live_len].to(torch.long)
        pos_ids, tok_tags, img_idx, txt_idx, n_ref_rows = build_image_packed_sequence(
            ref_tags_1d, [(4, 4)] * num_refs, 4, 4, (1, 2, 2), MINIMAX_H3_IMAGE_TAG
        )
        t_step = denoiser.schedule.timestep_at(0).reshape(1)
        if num_refs > 0:
            row_ts = torch.full((pos_ids.shape[0],), float(t_step.item()), dtype=torch.float32)
            row_ts[img_idx[:n_ref_rows]] = REFERENCE_NOISE_AUG
            unique_ts, t_indices = torch.unique(row_ts, sorted=True, return_inverse=True)
            joint_latents = torch.cat((ref_noised[:num_refs].reshape(1, -1, 16), target_latents), dim=1)
        else:
            unique_ts = t_step
            t_indices = torch.zeros((pos_ids.shape[0],), dtype=torch.long)
            joint_latents = target_latents

        ref_vel = dit(
            hidden_states=joint_latents,
            encoder_hidden_states=raw_hidden,
            timestep=unique_ts,
            timestep_indices=t_indices,
            token_tags=tok_tags,
            position_ids=pos_ids.to(torch.float32),
            image_indices=img_idx,
            text_indices=txt_idx,
            pdd_step_index=0,
            return_dict=False,
        )[0][:, n_ref_rows:]
        torch.testing.assert_close(ours_vel, ref_vel, atol=1e-5, rtol=1e-5)


def test_minimax_h3_image_vision_encoder_offsets_and_weights():
    torch.manual_seed(2)
    vl = _tiny_qwen3vl()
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
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    ).eval()
    enc = MiniMaxH3ImageVisionEncoder(
        vl.model.visual,
        vae,
        patch_capacity=16,
        max_vit_tokens=4,
        ref_vae_canvases=((16, 16),),
        max_ref_patches=4,
    ).eval()
    inputs = MiniMaxH3ImageVisionInputs.allocate("cpu", max_patches=16, pixel_width=1536)
    state = MiniMaxH3ImageVisionState.allocate(
        feature_slots=1,
        request_slots=2,
        device="cpu",
        max_images=2,
        max_vit_tokens=4,
        packed_vit_width=2 * 24,
        max_ref_patches=4,
        patch_dim=16,
        vit_dtype=torch.float32,
    )
    completion = torch.zeros((1, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    prep = PreparedMiniMaxH3ImageVisionGeneration(
        enc,
        inputs,
        state,
        completion_records=completion,
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.ones((1,), dtype=torch.int64),
        slots=2,
        features_per_request=8,
    )

    def fill(offset: int) -> None:
        inputs.vision_slot.fill_(0)
        inputs.vision_generation.fill_(1)
        inputs.vision_num_patches.fill_(4)
        inputs.vision_cu_seqlens[0] = 0
        inputs.vision_cu_seqlens[1] = 4
        inputs.vision_feature_offset.fill_(offset)
        inputs.vision_pixel_values.zero_()
        inputs.vision_interpolation_indices.zero_()
        inputs.vision_interpolation_weights.zero_()
        inputs.vision_interpolation_weights[:4, 0] = 1.0
        for i in range(4):
            inputs.vision_position_ids[i, 0] = i // 2
            inputs.vision_position_ids[i, 1] = i % 2
        state.feature_slot.fill_(0)

    fill(0)
    prep()
    assert int(state.image_count[0].item()) == 1
    assert int(completion[0, 0, 5].item()) == STATUS_RUNNING
    fill(2)
    prep()
    assert int(state.image_count[0].item()) == 1
    assert int(completion[0, 0, 5].item()) != STATUS_RUNNING
    fill(1)
    prep()
    assert int(state.image_count[0].item()) == 2
    assert int(completion[0, 0, 5].item()) == STATUS_RUNNING
    assert torch.isfinite(state.ref_latents[0, :2]).all()

    dit = _tiny_dit()
    txt = MiniMaxH3ImageTextEncoder(vl, output_layer=2)
    decl = declare_minimax_h3_image_weights(txt, dit, vae, visual=vl.model.visual)
    req = weight_payload_request(decl)
    addrs = {v["address"] for v in req["views"]}
    assert all(p.data_ptr() in addrs for p in vl.model.visual.parameters())
    assert all(p.data_ptr() in addrs for p in vae.encoder.parameters())
    assert all(p.data_ptr() in addrs for p in dit.parameters())
