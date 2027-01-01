# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Krea-2-Turbo BF16 text-to-image diffusion recipe."""

from __future__ import annotations

import base64
from dataclasses import replace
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

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm, Krea2Transformer2DModel
from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline
from google.protobuf import json_format
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import OutputReadback
import numpy as np
from PIL import Image
import pytest
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
import torch
from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLModel

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    PROMPT_ENCODER_RAW_TEXT,
    DiffusionResolutionsParameters,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.krea2.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.krea2.model import (
    Krea2Decoder,
    Krea2Denoiser,
    Krea2TextEncoder,
    build_krea2_schedule_tables,
    extract_krea2_tokenizer_ids,
    pack_krea2_latents,
    unpack_krea2_latents,
)
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    DEFAULT_MAX_TEXT_TOKENS,
    DEFAULT_STEPS,
    DISTILLED_TIMESTEP_MU,
    KREA2_CHAT_TEMPLATE,
    KREA2_PROMPT_PREFIX,
    KREA2_PROMPT_SUFFIX,
    KREA2_TURBO_REPOSITORY,
    KREA2_TURBO_REVISION,
    MAX_STEPS,
    MIN_STEPS,
    PROMPT_PREFIX_TOKENS,
    PROMPT_SUFFIX_TOKENS,
    Krea2Parameters,
    krea2_input_token_capacity,
    krea2_text_buckets,
    normalize_krea2_adapter_key,
)

from tests._paths import find_cached_snapshot, find_flare_bin

FLARE_BIN = find_flare_bin()
KREA2_SNAPSHOT = find_cached_snapshot(KREA2_TURBO_REPOSITORY, KREA2_TURBO_REVISION)

# Synthetic Krea 2 prefix and suffix that match KREA2_PROMPT_PREFIX / KREA2_PROMPT_SUFFIX
# token structure while keeping vocab tiny for fast deterministic tests.
_SYNTH_PREFIX = "<|im_start|>system\nDescribe the image:<|im_end|>\n<|im_start|>user\n"
_SYNTH_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\nDescribe the image:<|im_end|>\\n<|im_start|>user\\n' -}}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' and message.content -%}{{- message.content -}}{%- endif -%}"
    "{%- endfor -%}"
)


def _build_synthetic_tokenizer(tok_dir: Path) -> tuple[Tokenizer, PreTrainedTokenizerFast, int, int, tuple[int, ...]]:
    """Build a deterministic WordLevel tokenizer preserving newlines and ChatML special tokens."""
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "\n": 4,
        "system": 5,
        "Describe": 6,
        "the": 7,
        "image:": 8,
        "user": 9,
        "assistant": 10,
        "a": 11,
        "red": 12,
        "fox": 13,
        "jumps": 14,
        "over": 15,
        "snow": 16,
        "blue": 17,
        "owl": 18,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    # Split out special tokens, newlines, and non-whitespace words so `<|im_end|>\n<|im_start|>assistant\n`
    # yields exactly 5 tokens matching Krea 2's Qwen2Tokenizer layout.
    tok.pre_tokenizer = Split(pattern=Regex(r"\n|[^\s]+"), behavior="isolated")
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tok_json = tok_dir / "tokenizer.json"
    tok.save(str(tok_json))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": False,
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
    )
    prefix_len = len(tok.encode(_SYNTH_PREFIX, add_special_tokens=False).ids)
    pad_id, suffix_ids = extract_krea2_tokenizer_ids(tok_dir)
    assert pad_id == 1
    assert len(suffix_ids) == PROMPT_SUFFIX_TOKENS
    return tok, hf_tok, prefix_len, pad_id, suffix_ids


def _keep_krea2_norms_fp32(transformer: Krea2Transformer2DModel) -> None:
    """Mirror `Krea2Transformer2DModel._keep_in_fp32_modules` after casting synthetic weights to BF16."""
    for mod in transformer.modules():
        if isinstance(mod, Krea2RMSNorm):
            mod.to(dtype=torch.float32)


def _build_synthetic_models(
    *,
    vocab_size: int = 32,
    dtype: torch.dtype = torch.float32,
) -> tuple[Qwen3VLModel, Krea2Transformer2DModel, AutoencoderKLQwenImage]:
    text_encoder = Qwen3VLModel(
        Qwen3VLConfig(
            text_config={
                "vocab_size": vocab_size,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 32,
                "deepstack_visual_indexes": [0],
            },
        )
    ).eval()
    # Small Krea 2 DiT with 4 latent channels * 2x2 patch = 16 in_channels, 2 tapped text layers.
    transformer = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        timestep_embed_dim=16,
        text_hidden_dim=32,
        num_text_layers=2,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=64,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
        rope_theta=1000.0,
        norm_eps=1e-5,
    ).eval()
    # 3 spatial downsample stages (`len(temperal_downsample) == 3`) -> vae_scale_factor = 8,
    # matching the real Krea-2-Turbo AutoencoderKLQwenImage compression ratio (8 * patch_size 2 = 16).
    vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, False, False],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).eval()
    if dtype != torch.float32:
        text_encoder.to(dtype=dtype)
        transformer.to(dtype=dtype)
        _keep_krea2_norms_fp32(transformer)
        vae.to(dtype=dtype)
    return text_encoder, transformer, vae


def _assert_completion_record(
    records: torch.Tensor,
    *,
    frame: int,
    slot: int,
    generation: int,
    sequence: int,
    consumed: int,
    generated: int,
    status: int,
) -> None:
    assert records.shape[2] == COMPLETION_RECORD_FIELDS
    row = records[frame, slot].cpu().tolist()
    assert row == [
        generation,
        sequence,
        consumed,
        generated,
        -1,
        status,
        0,
        0,
        0,
        0,
        0,
        0,
        -1,
        0,
        0,
        1,
        -1,
    ]
    for other_slot in range(records.shape[1]):
        if other_slot != slot:
            assert records[frame, other_slot].cpu().tolist() == [0] * COMPLETION_RECORD_FIELDS


def _run_captured_request(
    prepared,
    *,
    encode_graph: str,
    denoise_graph: str,
    decode_graph: str,
    slot: int,
    state_row: int,
    generation: int,
    seed: int,
    width: int,
    height: int,
    steps: int,
    prompt_tokens: list[int],
    start_seq: int = 1,
) -> torch.Tensor:
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    seq = start_seq

    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = slot
    bufs["row_generations"].fill_(0)
    bufs["row_generations"][0] = generation
    bufs["request_state_rows"].fill_(0)
    bufs["request_state_rows"][slot, 0] = state_row
    bufs["sampling_seed"].fill_(0)
    bufs["sampling_seed"][0] = seed
    bufs["image_width"].fill_(width)
    bufs["image_height"].fill_(height)
    bufs["diffusion_step_count"].fill_(steps)

    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=device)
    )
    bufs["query_lengths"].fill_(len(prompt_tokens))
    frame = seq % 2
    bufs["frame_index"].fill_(frame)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[encode_graph].replay()
    torch.cuda.synchronize(device)
    _assert_completion_record(
        bufs["completion_records"],
        frame=frame,
        slot=slot,
        generation=generation,
        sequence=seq,
        consumed=len(prompt_tokens),
        generated=0,
        status=STATUS_RUNNING,
    )

    for step_idx in range(steps):
        seq += 1
        frame = seq % 2
        bufs["frame_index"].fill_(frame)
        bufs["submission_sequence"].fill_(seq)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs[denoise_graph].replay()
        torch.cuda.synchronize(device)
        _assert_completion_record(
            bufs["completion_records"],
            frame=frame,
            slot=slot,
            generation=generation,
            sequence=seq,
            consumed=step_idx + 1,
            generated=step_idx + 1,
            status=STATUS_RUNNING,
        )

    seq += 1
    frame = seq % 2
    bufs["frame_index"].fill_(frame)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[decode_graph].replay()
    torch.cuda.synchronize(device)
    _assert_completion_record(
        bufs["completion_records"],
        frame=frame,
        slot=slot,
        generation=generation,
        sequence=seq,
        consumed=steps,
        generated=steps,
        status=STATUS_FINISHED,
    )

    out_name = prepared.signatures[decode_graph].output_bindings[0].buffer_name
    return bufs[out_name].clone()


def test_krea2_parameters_and_planning():
    resolved = resolve("krea-2-turbo")
    assert resolved.recipe.sampling_defaults is None
    assert resolved.recipe.page_tokens == 0
    assert resolved.recipe.parameters.prompt_encoder == PROMPT_ENCODER_JINJA
    assert krea2_input_token_capacity(DEFAULT_MAX_TEXT_TOKENS) == 544
    assert krea2_text_buckets(DEFAULT_MAX_TEXT_TOKENS) == (128, 256, 512, 544)

    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint)
    resolved.recipe.parameters.validate(ctx)

    with pytest.raises(UsageError, match="steps"):
        Krea2Parameters(steps=0).validate(ctx)
    with pytest.raises(UsageError, match="steps"):
        Krea2Parameters(steps=MAX_STEPS + 1).validate(ctx)
    with pytest.raises(UsageError, match="quantization"):
        Krea2Parameters(quantization="int4").validate(ctx)
    with pytest.raises(UsageError, match="prompt_encoder"):
        Krea2Parameters(prompt_encoder=PROMPT_ENCODER_RAW_TEXT).validate(ctx)
    with pytest.raises(UsageError, match="divisible by 16"):
        Krea2Parameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="1000x1024", spatial_multiple=16, min_side=256, max_side=2048
            )
        ).validate(ctx)

    gpu = Gpu(
        index=0,
        name="RTX PRO 6000",
        uuid="GPU-0",
        total_bytes=96 << 30,
        free_bytes=94 << 30,
        capability=(12, 0),
    )
    fitted = fit(resolved.recipe, resolved.checkpoint, (gpu,))
    assert fitted.fits
    assert (fitted.pages, fitted.snapshots, fitted.demand_pages, fitted.minimum_pages) == (0, 0, 0, 0)
    planned = plan(resolved.recipe, resolved.checkpoint, (gpu,), selected=(0,))
    assert (planned.pages, planned.snapshots) == (0, 0)

    # Online MXFP8 quantization reduces planned device weight footprint cleanly for 24 GiB GPUs.
    gpu_24g = Gpu(
        index=0,
        name="RTX 4090",
        uuid="GPU-24G",
        total_bytes=24 << 30,
        free_bytes=23 << 30,
        capability=(12, 0),
    )
    mxfp8_params = replace(resolved.recipe.parameters, quantization="mxfp8")
    mxfp8_ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint, world_size=1)
    bf16_weights = resolved.recipe.parameters.adjust_weights_bytes(
        resolved.checkpoint.device_bytes, mxfp8_ctx
    )
    mxfp8_weights = mxfp8_params.adjust_weights_bytes(
        resolved.checkpoint.device_bytes, mxfp8_ctx
    )
    assert mxfp8_weights < bf16_weights
    assert mxfp8_weights < (19 << 30)
    mxfp8_fit = fit(resolved.recipe, resolved.checkpoint, (gpu_24g,), parameters=mxfp8_params)
    assert mxfp8_fit.fits


def test_krea2_schedule_tables_match_diffusers_scheduler():
    sigmas_table, timesteps_table = build_krea2_schedule_tables(
        max_steps=MAX_STEPS, mu=DISTILLED_TIMESTEP_MU
    )
    assert sigmas_table.shape == (MAX_STEPS + 1, MAX_STEPS + 1)
    assert timesteps_table.shape == (MAX_STEPS + 1, MAX_STEPS)

    ref_scheduler = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256,
        max_image_seq_len=6400,
        base_shift=0.5,
        max_shift=1.15,
        num_train_timesteps=1000,
        shift=1.0,
        shift_terminal=None,
        time_shift_type="exponential",
        use_dynamic_shifting=True,
    )
    for steps in (1, 4, 8, 16, 28, MAX_STEPS):
        raw = np.linspace(1.0, 1.0 / steps, steps)
        ref_scheduler.set_timesteps(steps, sigmas=raw, mu=DISTILLED_TIMESTEP_MU)
        assert torch.equal(sigmas_table[steps, : steps + 1], ref_scheduler.sigmas.to(torch.float32))
        assert torch.equal(
            timesteps_table[steps, :steps],
            ref_scheduler.timesteps.to(torch.float32) / 1000.0,
        )

    if KREA2_SNAPSHOT is not None:
        sched_cfg = json.loads((KREA2_SNAPSHOT / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
        snap_sigmas, snap_timesteps = build_krea2_schedule_tables(
            max_steps=DEFAULT_STEPS, mu=DISTILLED_TIMESTEP_MU, scheduler_config=sched_cfg
        )
        assert torch.equal(snap_sigmas[DEFAULT_STEPS], sigmas_table[DEFAULT_STEPS, : DEFAULT_STEPS + 1])
        assert torch.equal(snap_timesteps[DEFAULT_STEPS], timesteps_table[DEFAULT_STEPS, :DEFAULT_STEPS])


def test_krea2_chat_template_and_cached_tokenizer():
    from jinja2 import Template

    rendered = Template(KREA2_CHAT_TEMPLATE).render(
        messages=[{"role": "user", "content": "a red fox in snow"}]
    )
    assert rendered == KREA2_PROMPT_PREFIX + "a red fox in snow"

    if KREA2_SNAPSHOT is not None:
        tok_dir = KREA2_SNAPSHOT / "tokenizer"
        tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        prefix_ids = tok.encode(KREA2_PROMPT_PREFIX, add_special_tokens=False).ids
        assert len(prefix_ids) == PROMPT_PREFIX_TOKENS
        pad_id, suffix_ids = extract_krea2_tokenizer_ids(tok_dir)
        assert pad_id == 151643
        assert len(suffix_ids) == PROMPT_SUFFIX_TOKENS
        assert suffix_ids == tuple(tok.encode(KREA2_PROMPT_SUFFIX, add_special_tokens=False).ids)


def test_krea2_pack_unpack_roundtrip():
    torch.manual_seed(0)
    for width, height in ((64, 64), (96, 64), (64, 96)):
        h_lat = height // 8
        w_lat = width // 8
        latents = torch.randn((2, 16, h_lat, w_lat), dtype=torch.float32)
        packed = pack_krea2_latents(latents)
        assert packed.shape == (2, (h_lat // 2) * (w_lat // 2), 64)
        unpacked = unpack_krea2_latents(packed, height=height, width=width)
        assert unpacked.shape == (2, 16, 1, h_lat, w_lat)
        assert torch.equal(unpacked[:, :, 0], latents)


def test_krea2_normalize_adapter_key():
    # ComfyUI/native dotted transformer and text_fusion projections.
    assert (
        normalize_krea2_adapter_key("diffusion_model.blocks.0.attn.wq")
        == "dit.transformer_blocks.0.attn.to_q"
    )
    assert (
        normalize_krea2_adapter_key("diffusion_model.blocks.31.attn.wo")
        == "dit.transformer_blocks.31.attn.to_out.0"
    )
    assert (
        normalize_krea2_adapter_key("diffusion_model.blocks.12.attn.gate")
        == "dit.transformer_blocks.12.attn.to_gate"
    )
    assert (
        normalize_krea2_adapter_key("diffusion_model.blocks.7.mlp.up")
        == "dit.transformer_blocks.7.ff.up"
    )
    assert (
        normalize_krea2_adapter_key("diffusion_model.txtfusion.layerwise_blocks.0.attn.wk")
        == "dit.text_fusion.layerwise_blocks.0.attn.to_k"
    )
    assert (
        normalize_krea2_adapter_key("diffusion_model.txtfusion.refiner_blocks.2.mlp.down")
        == "dit.text_fusion.refiner_blocks.2.ff.down"
    )
    # Kohya-flattened transformer, text_fusion, and top-level Krea 2 projections.
    assert (
        normalize_krea2_adapter_key("lora_unet_blocks_15_attn_wv")
        == "dit.transformer_blocks.15.attn.to_v"
    )
    assert (
        normalize_krea2_adapter_key("lora_unet_txtfusion_refiner_blocks_1_attn_wo")
        == "dit.text_fusion.refiner_blocks.1.attn.to_out.0"
    )
    assert normalize_krea2_adapter_key("lora_unet_first") == "dit.img_in"
    assert normalize_krea2_adapter_key("lora_unet_last_linear") == "dit.final_layer.linear"
    assert normalize_krea2_adapter_key("lora_unet_tmlp_0") == "dit.time_embed.linear_1"
    assert normalize_krea2_adapter_key("lora_unet_tmlp_2") == "dit.time_embed.linear_2"
    assert normalize_krea2_adapter_key("lora_unet_tproj_1") == "dit.time_mod_proj"
    assert normalize_krea2_adapter_key("lora_unet_txtmlp_1") == "dit.txt_in.linear_1"
    assert normalize_krea2_adapter_key("lora_unet_txtmlp_3") == "dit.txt_in.linear_2"
    assert (
        normalize_krea2_adapter_key("lora_unet_txtfusion_projector")
        == "dit.text_fusion.projector"
    )
    # Canonical Diffusers paths pass through unchanged.
    canonical = "transformer.transformer_blocks.0.attn.to_q"
    assert normalize_krea2_adapter_key(canonical) == canonical


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("steps", [4, 8])
def test_krea2_stages_match_upstream_pipeline(tmp_path: Path, dtype: torch.dtype, steps: int):
    torch.manual_seed(11)
    tok_dir = tmp_path / "tokenizer"
    _, hf_tok, prefix_len, pad_id, suffix_ids = _build_synthetic_tokenizer(tok_dir)
    text_encoder, transformer, vae = _build_synthetic_models(vocab_size=32, dtype=dtype)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    text_encoder.to(device)
    transformer.to(device)
    vae.to(device)

    scheduler_cfg = {
        "base_image_seq_len": 256,
        "max_image_seq_len": 6400,
        "base_shift": 0.5,
        "max_shift": 1.15,
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "time_shift_type": "exponential",
        "use_dynamic_shifting": True,
    }
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
    select_layers = (1, 3)
    pipe = Krea2Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=hf_tok,
        transformer=transformer,
        text_encoder_select_layers=select_layers,
        is_distilled=True,
        patch_size=2,
    )
    pipe.prompt_template_encode_prefix = _SYNTH_PREFIX
    pipe.prompt_template_encode_suffix = KREA2_PROMPT_SUFFIX
    pipe.prompt_template_encode_start_idx = prefix_len
    pipe.prompt_template_encode_num_suffix_tokens = len(suffix_ids)

    max_text_tokens = 48
    encoder = Krea2TextEncoder(
        text_encoder,
        transformer,
        max_text_tokens=max_text_tokens,
        select_layers=select_layers,
        prefix_len=prefix_len,
        pad_token_id=pad_id,
        suffix_token_ids=suffix_ids,
    ).to(device).eval()
    assert len(encoder.layers) == max(select_layers)
    assert not hasattr(encoder, "visual")
    assert not hasattr(encoder, "norm")

    # 64x32 and 32x64 share patch_tokens = (64/16)*(32/16) = 8.
    denoiser = Krea2Denoiser(
        transformer,
        width=64,
        height=32,
        max_text_tokens=max_text_tokens,
        resolutions=((64, 32), (32, 64)),
        default_steps=DEFAULT_STEPS,
        max_steps=MAX_STEPS,
        mu=DISTILLED_TIMESTEP_MU,
        scheduler_config=scheduler_cfg,
        prefix_len=prefix_len,
        suffix_len=len(suffix_ids),
    ).to(device).eval()

    decoder_land = Krea2Decoder(vae, width=64, height=32, squeeze_batch=True).to(device).eval()
    decoder_port = Krea2Decoder(vae, width=32, height=64, squeeze_batch=True).to(device).eval()
    assert not hasattr(decoder_land, "encoder")
    assert not hasattr(decoder_land, "quant_conv")

    prompt = "a red fox jumps over snow"
    rendered = _SYNTH_PREFIX + prompt
    raw_ids = hf_tok.encode(rendered, add_special_tokens=False)

    with torch.no_grad():
        ref_tapped, ref_mask = pipe.get_text_hidden_states(
            prompt, max_sequence_length=max_text_tokens, device=device
        )
        ref_fused = transformer.txt_in(
            transformer.text_fusion(ref_tapped, attention_mask=ref_mask[:, None, None, :])
        )

        # Verify both compact bucket (< max_text_tokens) and full-capacity bucket match upstream on live tokens.
        for bucket_len in (24, max_text_tokens + prefix_len):
            assert len(raw_ids) <= bucket_len
            padded_ids = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
            padded_ids[0, : len(raw_ids)] = torch.tensor(raw_ids, dtype=torch.long, device=device)
            text_len_t = torch.tensor([len(raw_ids)], dtype=torch.int32, device=device)

            ours_fused = encoder(padded_ids, text_length=text_len_t)
            assert ours_fused.shape == (1, max_text_tokens, transformer.hidden_size)
            live_mask = ref_mask[0]
            fused_diff = (ours_fused[0, live_mask] - ref_fused[0, live_mask]).abs().max().item()
            assert fused_diff <= (2e-5 if dtype == torch.float32 else 6e-2), (
                f"fused text diff (bucket={bucket_len}, dtype={dtype}): {fused_diff}"
            )

        # Run full denoising and VAE decode across both landscape (64x32) and portrait (32x64).
        compact_ids = torch.zeros((1, 24), dtype=torch.long, device=device)
        compact_ids[0, : len(raw_ids)] = torch.tensor(raw_ids, dtype=torch.long, device=device)
        text_len_t = torch.tensor([len(raw_ids)], dtype=torch.int32, device=device)
        ours_fused = encoder(compact_ids, text_length=text_len_t)

        for width, height, decoder in ((64, 32, decoder_land), (32, 64, decoder_port)):
            init_latents_f32 = philox_normal((1, 8, 16), seed=42, dtype=torch.float32, device=device)
            ref_latents = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=0.0,
                latents=init_latents_f32.to(dtype).clone(),
                output_type="latent",
                max_sequence_length=max_text_tokens,
                return_dict=False,
            )[0]

            latents_ours = init_latents_f32.clone()
            img_w_t = torch.tensor([width], dtype=torch.int32, device=device)
            img_h_t = torch.tensor([height], dtype=torch.int32, device=device)
            step_count_t = torch.tensor([steps], dtype=torch.int32, device=device)
            for step_idx in range(steps):
                latents_ours = denoiser(
                    latents_ours,
                    ours_fused,
                    torch.tensor([step_idx], dtype=torch.int32, device=device),
                    text_length=text_len_t,
                    image_width=img_w_t,
                    image_height=img_h_t,
                    step_count=step_count_t,
                )

            latent_diff = (latents_ours.float() - ref_latents.float()).abs().max().item()
            assert latent_diff <= (1e-4 if dtype == torch.float32 else 5e-2), (
                f"denoised latent diff ({width}x{height}, steps={steps}, dtype={dtype}): {latent_diff}"
            )

            ref_np = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=0.0,
                latents=init_latents_f32.to(dtype).clone(),
                output_type="np",
                max_sequence_length=max_text_tokens,
                return_dict=False,
            )[0][0]
            ref_rgb_u8 = np.rint(ref_np * 255.0).clip(0, 255).astype(np.uint8)

            ours_from_ref = decoder(ref_latents.float()).cpu().numpy()
            assert ours_from_ref.shape == (height, width, 3)
            assert ours_from_ref.dtype == np.uint8
            dec_diff = int(np.abs(ours_from_ref.astype(np.int16) - ref_rgb_u8.astype(np.int16)).max())
            assert dec_diff <= (1 if dtype == torch.float32 else 2), (
                f"VAE decode diff ({width}x{height}, dtype={dtype}): {dec_diff}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_krea2_graph_capture_and_multi_slot_replay(tmp_path: Path):
    torch.manual_seed(19)
    tok_dir = tmp_path / "tokenizer"
    tok, _, prefix_len, pad_id, suffix_ids = _build_synthetic_tokenizer(tok_dir)
    text_encoder, transformer, vae = _build_synthetic_models(vocab_size=32, dtype=torch.bfloat16)

    params = Krea2Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=96,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64,32x32", spatial_multiple=16, min_side=32, max_side=256
        ),
        steps=4,
        max_text_tokens=64,
    )
    config = PreparationConfig(parameters=params, context=96, device=0, dtype=torch.bfloat16)

    prepared = prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 96),
        select_layers=(1, 3),
        prefix_len=prefix_len,
        pad_token_id=pad_id,
        suffix_token_ids=suffix_ids,
        chat_template_override=_SYNTH_CHAT_TEMPLATE,
    )
    try:
        assert prepared.completion_token_capacity == 1
        assert "completion_logprobs" not in prepared.buffers
        assert set(prepared.signatures) == {
            "encode_b1_t32",
            "encode_b1_t96",
            "denoise_b1_p8",
            "denoise_b1_p4",
            "decode_b1_64x32",
            "decode_b1_32x64",
            "decode_b1_32x32",
        }
        assert prepared.signatures["decode_b1_64x32"].output_bindings == (
            OutputReadback(buffer_name="rgb_output_64x32", rank_zero_only=True),
        )
        assert prepared.signatures["decode_b1_32x64"].token_capacity == 8
        assert prepared.signatures["decode_b1_32x32"].token_capacity == 4

        # Verify transformer.text_fusion / txt_in are shared without duplicating weights.
        encode_mod = prepared.forwards["encode_b1_t32"].encoder
        denoise_mod = prepared.forwards["denoise_b1_p8"].denoiser
        assert encode_mod.text_fusion is denoise_mod.transformer.text_fusion
        assert encode_mod.txt_in is denoise_mod.transformer.txt_in

        zero_starts = {start for start, _ in prepared.export_zero_ranges}
        for name in ("rgb_output_64x32", "rgb_output_32x64", "rgb_output_32x32", "completion_records"):
            assert prepared.buffers[name].untyped_storage().data_ptr() in zero_starts

        server = prepared.server_config
        assert (server["pages"], server["page_tokens"], server["snapshots"], server["prefill_chunk_size"]) == (
            0,
            0,
            0,
            0,
        )
        assert "sampling_defaults" not in server
        assert set(server["assets"]) == {"tokenizer", "chat_template"}
        assert "Describe the image:" in server["assets"]["chat_template"]["text"]

        wire_contract = json_format.ParseDict(server["model_contract"], pb.ModelContract())
        decoded = pb.ModelContract()
        decoded.ParseFromString(wire_contract.SerializeToString())
        assert decoded.vocabulary == 0
        assert decoded.input_vocabulary == 32
        assert decoded.iteration_bounds.default_steps == 4
        assert decoded.iteration_bounds.min_steps == MIN_STEPS
        assert decoded.iteration_bounds.max_steps == MAX_STEPS

        wire_frontend = json_format.ParseDict(server["frontend"], pb.FrontendSettings())
        assert wire_frontend.prompt_encoder == pb.PROMPT_JINJA
        assert list(wire_frontend.eos_token_ids) == []

        prompt_ids = tok.encode(_SYNTH_PREFIX + "a red fox", add_special_tokens=False).ids

        rgb_slot0 = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=10,
            seed=777,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=1,
        )
        assert rgb_slot0.shape == (1, 32, 64, 3)
        assert rgb_slot0.dtype == torch.uint8
        assert rgb_slot0.is_contiguous()

        # Portrait aspect ratio via larger text bucket sharing denoise_b1_p8.
        rgb_port = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t96",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_32x64",
            slot=1,
            state_row=2,
            generation=11,
            seed=777,
            width=32,
            height=64,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=20,
        )
        assert rgb_port.shape == (1, 64, 32, 3)

        # Bit-exact repeatability across slots for identical bucket + prompt + seed + steps.
        rgb_slot1_repeat = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=1,
            state_row=2,
            generation=12,
            seed=777,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=40,
        )
        assert torch.equal(rgb_slot0, rgb_slot1_repeat)

        # Cross-bucket equivalence (encode_b1_t96 vs encode_b1_t32) within BF16 GEMM rounding.
        rgb_slot1_t96 = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t96",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=1,
            state_row=2,
            generation=13,
            seed=777,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=55,
        )
        assert int((rgb_slot0.int() - rgb_slot1_t96.int()).abs().max().item()) <= 2

        # Variable step count (6 != default 4) produces a distinct image cleanly.
        rgb_6steps = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=13,
            seed=777,
            width=64,
            height=32,
            steps=6,
            prompt_tokens=prompt_ids,
            start_seq=60,
        )
        assert not torch.equal(rgb_slot0, rgb_6steps)

        # Different seed produces a distinct image.
        rgb_other_seed = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=14,
            seed=778,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=80,
        )
        assert not torch.equal(rgb_slot0, rgb_other_seed)

        # Inactive-row isolation: live_rows=0 must not overwrite state_pool or emit completions.
        bufs = prepared.buffers
        state_before = bufs["state_pool"].clone()
        bufs["live_rows"].fill_(0)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(100)
        prepared.graphs["encode_b1_t32"].replay()
        prepared.graphs["denoise_b1_p8"].replay()
        torch.cuda.synchronize()
        assert torch.equal(bufs["state_pool"], state_before)
        assert bufs["completion_records"][0].abs().sum().item() == 0
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_krea2_mxfp8_graph_capture_and_parity(tmp_path: Path):
    from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear

    torch.manual_seed(23)
    tok_dir = tmp_path / "tokenizer"
    tok, _, prefix_len, pad_id, suffix_ids = _build_synthetic_tokenizer(tok_dir)

    # 128-aligned synthetic Krea 2 + Qwen3-VL so MXFP8 quantization replaces every block linear.
    text_encoder = Qwen3VLModel(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [8, 4, 4], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_heads": 2,
                "out_hidden_size": 128,
                "deepstack_visual_indexes": [0],
            },
        )
    ).to(dtype=torch.bfloat16).eval()
    transformer = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=256,
        timestep_embed_dim=128,
        text_hidden_dim=128,
        num_text_layers=2,
        text_num_attention_heads=4,
        text_num_key_value_heads=4,
        text_intermediate_size=256,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(8, 12, 12),
        rope_theta=1000.0,
        norm_eps=1e-5,
    ).to(dtype=torch.bfloat16).eval()
    _keep_krea2_norms_fp32(transformer)
    vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, False, False],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).to(dtype=torch.bfloat16).eval()

    params = Krea2Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32", spatial_multiple=16, min_side=32, max_side=256
        ),
        steps=2,
        max_text_tokens=32,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)
    prepared = prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
        select_layers=(1, 2),
        prefix_len=prefix_len,
        pad_token_id=pad_id,
        suffix_token_ids=suffix_ids,
        chat_template_override=_SYNTH_CHAT_TEMPLATE,
    )
    try:
        # 2 transformer_blocks * 8 linears + 2 text_fusion blocks * 8 linears = 32 DiT MXFP8 linears.
        dit_mxfp8 = [n for n, m in transformer.named_modules() if isinstance(m, MXFP8Linear)]
        assert len(dit_mxfp8) == 32
        assert not isinstance(transformer.img_in, MXFP8Linear)
        assert not isinstance(transformer.final_layer.linear, MXFP8Linear)
        assert not isinstance(transformer.time_mod_proj, MXFP8Linear)

        # 2 kept Qwen3-VL layers * 7 linears = 14 text encoder MXFP8 linears.
        encode_mod = prepared.forwards["encode_b1_t32"].encoder
        te_mxfp8 = [n for n, m in encode_mod.layers.named_modules() if isinstance(m, MXFP8Linear)]
        assert len(te_mxfp8) == 14

        prompt_ids = tok.encode(_SYNTH_PREFIX + "a red fox", add_special_tokens=False).ids
        rgb_a = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=1,
            seed=42,
            width=64,
            height=32,
            steps=2,
            prompt_tokens=prompt_ids,
            start_seq=1,
        )
        rgb_b = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p8",
            decode_graph="decode_b1_64x32",
            slot=1,
            state_row=2,
            generation=2,
            seed=42,
            width=64,
            height=32,
            steps=2,
            prompt_tokens=prompt_ids,
            start_seq=10,
        )
        assert rgb_a.shape == (1, 32, 64, 3)
        assert torch.equal(rgb_a, rgb_b)
    finally:
        prepared.close()


_EXPORT_HELPER = r'''
import copy
import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm, Krea2Transformer2DModel
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import numpy as np
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
import torch
from transformers import Qwen3VLConfig, Qwen3VLModel

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.krea2.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.krea2.model import extract_krea2_tokenizer_ids
from hyperflare_diffusion_recipes.recipes.krea2.recipe import Krea2Parameters

SYNTH_PREFIX = "<|im_start|>system\nDescribe the image:<|im_end|>\n<|im_start|>user\n"
SYNTH_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\nDescribe the image:<|im_end|>\\n<|im_start|>user\\n' -}}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' and message.content -%}{{- message.content -}}{%- endif -%}"
    "{%- endfor -%}"
)


def build_tokenizer(tok_dir: Path):
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "\n": 4,
        "system": 5,
        "Describe": 6,
        "the": 7,
        "image:": 8,
        "user": 9,
        "assistant": 10,
        "a": 11,
        "red": 12,
        "fox": 13,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Split(pattern=Regex(r"\n|[^\s]+"), behavior="isolated")
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": False,
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    prefix_len = len(tok.encode(SYNTH_PREFIX, add_special_tokens=False).ids)
    pad_id, suffix_ids = extract_krea2_tokenizer_ids(tok_dir)
    return tok, prefix_len, pad_id, suffix_ids


def replay_captured_python(
    prepared,
    *,
    prompt_ids: list[int],
    slot: int,
    state_row: int,
    seed: int,
    width: int,
    height: int,
    steps: int,
) -> np.ndarray:
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = slot
    bufs["row_generations"].fill_(0)
    bufs["row_generations"][0] = 1
    bufs["request_state_rows"].fill_(0)
    bufs["request_state_rows"][slot, 0] = state_row
    bufs["sampling_seed"].fill_(0)
    bufs["sampling_seed"][0] = seed
    bufs["image_width"].fill_(width)
    bufs["image_height"].fill_(height)
    bufs["diffusion_step_count"].fill_(steps)

    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_ids)].copy_(torch.tensor(prompt_ids, dtype=torch.int32, device=device))
    bufs["query_lengths"].fill_(len(prompt_ids))
    bufs["frame_index"].fill_(0)
    bufs["submission_sequence"].fill_(1)
    prepared.graphs["encode_b1_t32"].replay()

    for step_idx in range(steps):
        bufs["frame_index"].fill_((step_idx + 1) % 2)
        bufs["submission_sequence"].fill_(step_idx + 2)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs["denoise_b1_p8"].replay()

    bufs["frame_index"].fill_((steps + 1) % 2)
    bufs["submission_sequence"].fill_(steps + 2)
    decode_name = f"decode_b1_{width}x{height}"
    prepared.graphs[decode_name].replay()
    torch.cuda.synchronize(device)
    out_name = prepared.signatures[decode_name].output_bindings[0].buffer_name
    return bufs[out_name][0].cpu().numpy().copy()


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "tokenizer"
    tok, prefix_len, pad_id, suffix_ids = build_tokenizer(tok_dir)

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    torch.manual_seed(31)
    dtype = torch.bfloat16
    default_steps = 4
    prompt_text = "a red fox"
    prompt_ids = tok.encode(SYNTH_PREFIX + prompt_text, add_special_tokens=False).ids

    text_encoder = Qwen3VLModel(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 32,
                "deepstack_visual_indexes": [0],
            },
        )
    ).to(dtype=dtype).eval()
    transformer = Krea2Transformer2DModel(
        in_channels=16,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        timestep_embed_dim=16,
        text_hidden_dim=32,
        num_text_layers=2,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=64,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
        rope_theta=1000.0,
        norm_eps=1e-5,
    ).to(dtype=dtype).eval()
    for mod in transformer.modules():
        if isinstance(mod, Krea2RMSNorm):
            mod.to(dtype=torch.float32)
    vae = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, False, False],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
    ).to(dtype=dtype).eval()

    ref_text_encoder = copy.deepcopy(text_encoder)
    ref_transformer = copy.deepcopy(transformer)
    ref_vae = copy.deepcopy(vae)

    params = Krea2Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=96,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64", spatial_multiple=16, min_side=32, max_side=256
        ),
        steps=default_steps,
        max_text_tokens=64,
    )
    config = PreparationConfig(parameters=params, context=96, device=0, dtype=dtype, retain_graphs=True)

    core_dir = out_dir / "core"
    cache_dir = out_dir / "core_cache"
    staging_dir = out_dir / "staging"

    with ModuleImages() as images, export_options(cache_dir):
        torch.cuda.set_device(0)
        storage = CoreStorage(world=1)
        with storage:
            prepared = prepare_from_modules(
                text_encoder=text_encoder,
                transformer=transformer,
                vae=vae,
                tokenizer_dir=tok_dir,
                config=config,
                core_storage=storage,
                text_buckets=(32, 96),
                select_layers=(1, 3),
                prefix_len=prefix_len,
                pad_token_id=pad_id,
                suffix_token_ids=suffix_ids,
                chat_template_override=SYNTH_CHAT_TEMPLATE,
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

    ref_prepared = prepare_from_modules(
        text_encoder=ref_text_encoder,
        transformer=ref_transformer,
        vae=ref_vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 96),
        select_layers=(1, 3),
        prefix_len=prefix_len,
        pad_token_id=pad_id,
        suffix_token_ids=suffix_ids,
        chat_template_override=SYNTH_CHAT_TEMPLATE,
    )
    try:
        ref_777 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=0, state_row=1, seed=777, width=64, height=32, steps=default_steps
        )
        ref_778 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=1, state_row=2, seed=778, width=64, height=32, steps=default_steps
        )
        ref_port_777 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=0, state_row=1, seed=777, width=32, height=64, steps=default_steps
        )
        ref_6steps = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=0, state_row=1, seed=777, width=64, height=32, steps=6
        )
    finally:
        ref_prepared.close()

    np.save(out_dir / "ref_777.npy", ref_777)
    np.save(out_dir / "ref_778.npy", ref_778)
    np.save(out_dir / "ref_port_777.npy", ref_port_777)
    np.save(out_dir / "ref_6steps.npy", ref_6steps)

    meta = {
        "core_dir": str(core_dir),
        "publisher_json": str(pub_file),
        "fingerprint": fingerprint,
        "size": "64x32",
        "portrait_size": "32x64",
        "resolutions": ["64x32", "32x64"],
        "steps": default_steps,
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


def _parse_sse(raw: bytes) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    text = raw.decode("utf-8")
    for block in text.split("\n\n"):
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
def test_krea2_e2e_export_inspect_and_native_flare_serve(tmp_path: Path):
    helper_path = tmp_path / "export_krea2.py"
    helper_path.write_text(_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "krea2"

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"export helper failed (exit {export_proc.returncode})\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
    )

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]
    size = meta["size"]
    portrait_size = meta["portrait_size"]
    steps = meta["steps"]
    prompt = meta["prompt"]
    ref_777 = np.load(work_dir / "ref_777.npy")
    ref_778 = np.load(work_dir / "ref_778.npy")
    ref_port_777 = np.load(work_dir / "ref_port_777.npy")
    ref_6steps = np.load(work_dir / "ref_6steps.npy")

    # Verify prepared weights live in weights/ shards rather than leaking into initial-state.
    weight_files = sorted((core_dir / "weights").glob("*.safetensors"))
    assert weight_files, "expected prepared weight shards under core/weights/"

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
        flare_meta = models_payload["data"][0]["flare"]
        assert flare_meta["input_modalities"] == ["text"]
        assert flare_meta["output_modalities"] == ["image"]
        assert flare_meta["resolutions"] == meta["resolutions"]
        assert flare_meta["default_resolution"] == meta["resolutions"][0]
        assert flare_meta["steps"] == {"default": steps, "min": MIN_STEPS, "max": MAX_STEPS}

        # Non-streaming PNG: bit-exact comparison against captured Python replay.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"PNG request failed ({status}): {body.decode('utf-8', errors='replace')}"
        served_png = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert served_png.shape == ref_777.shape
        assert int(np.abs(served_png.astype(np.int16) - ref_777.astype(np.int16)).max()) == 0

        # Non-default step count (6 steps): bit-exact comparison against captured Python replay.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "seed": 777,
                "num_inference_steps": 6,
            },
        )
        assert status == 200, f"6-step request failed ({status}): {body.decode('utf-8', errors='replace')}"
        served_6 = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert int(np.abs(served_6.astype(np.int16) - ref_6steps.astype(np.int16)).max()) == 0

        # Multi-image `n: 2` exercises slots 0 (seed 777) and 1 (seed 778) bit-exactly.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "n": 2,
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"n=2 request failed ({status}): {body.decode('utf-8', errors='replace')}"
        multi = json.loads(body.decode("utf-8"))
        assert len(multi["data"]) == 2
        img_0 = _decode_b64_image(multi["data"][0]["b64_json"])
        img_1 = _decode_b64_image(multi["data"][1]["b64_json"])
        assert int(np.abs(img_0.astype(np.int16) - ref_777.astype(np.int16)).max()) == 0
        assert int(np.abs(img_1.astype(np.int16) - ref_778.astype(np.int16)).max()) == 0

        # Portrait aspect ratio sharing denoise_b1_p8: bit-exact comparison.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": portrait_size,
                "output_format": "png",
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"portrait request failed ({status}): {body.decode('utf-8', errors='replace')}"
        served_port = _decode_b64_image(json.loads(body.decode("utf-8"))["data"][0]["b64_json"])
        assert int(np.abs(served_port.astype(np.int16) - ref_port_777.astype(np.int16)).max()) == 0

        # Streaming SSE progress + completion bit-exact match.
        status, headers, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "stream": True,
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"SSE request failed ({status}): {body.decode('utf-8', errors='replace')}"
        assert "text/event-stream" in headers.get("content-type", "").lower()
        events = _parse_sse(body)
        assert len(events) == steps + 1
        for step in range(1, steps + 1):
            ev_name, ev_data = events[step - 1]
            assert ev_name == "image_generation.progress"
            assert ev_data["step"] == step
            assert ev_data["total_steps"] == steps
        comp_name, comp_data = events[-1]
        assert comp_name == "image_generation.completed"
        assert (
            int(np.abs(_decode_b64_image(comp_data["b64_json"]).astype(np.int16) - ref_777.astype(np.int16)).max())
            == 0
        )
    finally:
        if server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)
        stdout, stderr = server_proc.communicate(timeout=20)

    assert server_proc.returncode == 0, (
        f"flare run did not exit cleanly on SIGTERM (code {server_proc.returncode})\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
