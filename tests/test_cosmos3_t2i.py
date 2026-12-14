# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Cosmos3 omni (text + image) recipe, split stages, paged text decoder, MXFP8 loader, and export."""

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

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import (
    Cosmos3OmniPipeline,
    get_3d_mrope_ids_text_tokens,
    get_3d_mrope_ids_vae_tokens,
)
from diffusers.video_processor import VideoProcessor
from google.protobuf import json_format
from ignition.components.sampling import RequestAdmission
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear, MXFP8WorkspacePool
from hyperflare_diffusion_recipes.components.omni_text import OmniTextPool, TextMetadata
from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters, PROMPT_ENCODER_JINJA
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
    PreparationConfig,
    _load_packed_groups,
    annotate_qwen3_chat_template,
    extract_cosmos3_diffusion_splice_ids,
    load_cosmos3_chat_template,
    load_cosmos3_transformer_streaming,
    prepare as prepare_from_snapshot,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.model import (
    Cosmos3DistilledDenoiser,
    Cosmos3TextDecoder,
    Cosmos3TextPrefixEncoder,
    Cosmos3WanDecoder,
    cosmos3_distilled_sigmas,
    patchify_cosmos3_latents,
    unpatchify_cosmos3_latents,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_CONTEXT,
    DISTILLED_SIGMAS,
    FIXED_DISTILLED_STEPS,
    PAGE_TOKENS,
    RECIPE,
    SYSTEM_PROMPT_IMAGE,
    Cosmos3T2IParameters,
)

from tests._paths import find_cached_snapshot, find_flare_bin

FLARE_BIN = find_flare_bin()
_REAL_COSMOS3_SNAPSHOT = find_cached_snapshot(
    "nvidia/Cosmos3-Super-Text2Image-4Step",
    "9bd20f4d5a59a90c43a26acbf94806555c0ca885",
)
REAL_COSMOS3_TOKENIZER_DIR = (
    _REAL_COSMOS3_SNAPSHOT / "text_tokenizer" if _REAL_COSMOS3_SNAPSHOT is not None else None
)

_SYNTHETIC_QWEN3_CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role != 'system' -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)


def _tiny_cosmos3_config(
    *,
    vocab_size: int = 64,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    latent_channel: int = 4,
    latent_patch_size: int = 2,
    sound_gen: bool = False,
    action_gen: bool = False,
) -> dict:
    if head_dim == 64:
        rope_axes = [12, 10, 10]
    elif head_dim == 32:
        rope_axes = [6, 5, 5]
    else:
        third = (head_dim // 2) // 3
        rope_axes = [head_dim // 2 - 2 * third, third, third]
    return {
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
        "rope_axes_dim": rope_axes,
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


def _tiny_cosmos3_transformer(
    *,
    dtype: torch.dtype = torch.float32,
    head_dim: int = 64,
    sound_gen: bool = False,
    action_gen: bool = False,
) -> Cosmos3OmniTransformer:
    cfg = _tiny_cosmos3_config(head_dim=head_dim, sound_gen=sound_gen, action_gen=action_gen)
    model = Cosmos3OmniTransformer(**cfg).eval()
    if dtype != torch.float32:
        orig_inv_freq = model.rotary_emb.inv_freq.clone()
        model.to(dtype=dtype)
        # Preserve FP32 time_embedder and exact FP32 rotary inv_freq matching Cosmos3OmniTransformer.
        model.time_embedder.to(dtype=torch.float32)
        model.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)
    return model


def _tiny_wan_vae(*, z_dim: int = 4, dtype: torch.dtype = torch.float32) -> AutoencoderKLWan:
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


def _build_synthetic_cosmos3_tokenizer(tok_dir: Path) -> Tokenizer:
    tok_dir.mkdir(parents=True, exist_ok=True)
    words = [
        "<unk>",
        "<|endoftext|>",
        "system",
        "user",
        "assistant",
        "You",
        "are",
        "a",
        "helpful",
        "who",
        "will",
        "generate",
        "images",
        "from",
        "give",
        "prompt.",
        "red",
        "fox",
        "jumps",
        "over",
        "snow",
    ]
    vocab = {word: idx for idx, word in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|vision_start|>", special=True),
        ]
    )
    tok.add_tokens(
        [
            AddedToken("<tool_call>", special=False),
            AddedToken("</tool_call>", special=False),
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<|vision_start|>"],
        "clean_up_tokenization_spaces": False,
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text(_SYNTHETIC_QWEN3_CHAT_TEMPLATE, encoding="utf-8")
    return tok


def _eager_understanding_logits(transformer: Cosmos3OmniTransformer, input_ids_1d: torch.Tensor) -> torch.Tensor:
    """Reference eager causal understanding pathway + `norm` + `lm_head` returning `(T, V)` logits."""
    cfg = transformer.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    seq_len = int(input_ids_1d.numel())
    device = input_ids_1d.device

    hidden = transformer.embed_tokens(input_ids_1d.unsqueeze(0))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device).view(1, 1, seq_len).expand(3, 1, seq_len)
    cos, sin = transformer.rotary_emb(pos, device=device, dtype=hidden.dtype)
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    for layer in transformer.layers:
        normed = layer.input_layernorm(hidden)
        attn = layer.self_attn
        if hasattr(attn, "to_qkv"):
            q, k, v = attn.to_qkv(normed).split((num_heads * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim), -1)
        else:
            q, k, v = attn.to_q(normed), attn.to_k(normed), attn.to_v(normed)
        q = attn.norm_q(q.view(1, seq_len, num_heads, head_dim))
        k = attn.norm_k(k.view(1, seq_len, num_kv_heads, head_dim))
        v = v.view(1, seq_len, num_kv_heads, head_dim)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        out = out.transpose(1, 2).reshape(1, seq_len, num_heads * head_dim)
        hidden = hidden + attn.to_out(out)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    return transformer.lm_head(transformer.norm(hidden)).squeeze(0)


def _run_upstream_cosmos3_step(
    transformer: Cosmos3OmniTransformer,
    *,
    input_ids_1d: torch.Tensor,
    latents_5d: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Invoke upstream `Cosmos3OmniTransformer.forward` for one T2I sample."""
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
    timestep = float(torch.tensor(sigma, dtype=torch.float32) * 1000.0)
    vision_timesteps = torch.full((num_vision,), timestep, dtype=torch.float32, device=device)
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


def _assert_diffusion_completion_record(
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


def _run_omni_diffusion_request(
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
    bufs["diffusion_state_rows"].fill_(0)
    bufs["diffusion_state_rows"][slot, 0] = state_row
    bufs["diffusion_sampling_seed"].fill_(0)
    bufs["diffusion_sampling_seed"][0] = seed
    bufs["image_width"].fill_(width)
    bufs["image_height"].fill_(height)
    bufs["diffusion_step_count"].fill_(steps)

    bufs["diffusion_token_ids"].zero_()
    bufs["diffusion_token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=device)
    )
    bufs["diffusion_query_lengths"].fill_(len(prompt_tokens))
    frame = seq % 2
    bufs["frame_index"].fill_(frame)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[encode_graph].replay()
    torch.cuda.synchronize(device)
    _assert_diffusion_completion_record(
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
        _assert_diffusion_completion_record(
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
    _assert_diffusion_completion_record(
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


def _stage_text_admission(
    prepared,
    *,
    row: int,
    slot: int,
    state_row: int,
    generation: int,
    prompt_ids: list[int],
    max_new_tokens: int = 8,
    source_state_row: int = -1,
    expected_consumed: int = 0,
    page_ids: list[int] = (0,),
    seed: int = 123,
) -> None:
    """Populate admission + state-transfer staging buffers for one text slot."""
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    vocab = int(bufs["admission_histogram"].shape[1])
    admission = RequestAdmission(
        generation=generation,
        seed=seed,
        max_new_tokens=max_new_tokens,
        temperature=1e-5,
        top_k=1,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        eos_token_ids=(),
    )
    admission.validate(vocab)
    bufs["request_state_rows"][slot, 0] = state_row
    bufs["page_tables"][slot].fill_(-1)
    bufs["page_tables"][slot, : len(page_ids)].copy_(torch.tensor(page_ids, dtype=torch.int32, device=device))

    bufs["admission_slots"][row] = slot
    bufs["admission_generations"][row] = generation
    bufs["admission_seed_bits"][row : row + 1].copy_(torch.tensor([seed], dtype=torch.uint64).view(torch.int64))
    bufs["admission_parameters"][row].copy_(
        torch.tensor(
            (
                admission.temperature,
                admission.top_p,
                admission.min_p,
                admission.repetition_penalty,
                admission.presence_penalty,
                admission.frequency_penalty,
            ),
            dtype=torch.float32,
            device=device,
        )
    )
    bufs["admission_top_k"][row] = admission.top_k
    bufs["admission_max_new_tokens"][row] = admission.max_new_tokens
    bufs["admission_eos_token_ids"][row].fill_(-1)
    bufs["admission_eos_count"][row] = 0
    ids_cpu = torch.tensor(prompt_ids, dtype=torch.int64)
    bufs["admission_histogram"][row].copy_(torch.bincount(ids_cpu, minlength=vocab).to(torch.int32))
    bufs["admission_grammar_mask"][row].fill_(-1)
    bufs["admission_grammar_enabled"][row] = 0

    bufs["state_request_slots"][row] = slot
    bufs["state_source_slots"][row] = source_state_row
    bufs["state_destination_slots"][row] = state_row
    bufs["state_operation"][row] = 1 if source_state_row == -1 else 0
    bufs["state_expected_consumed"][row] = expected_consumed


def test_cosmos3_recipe_imports_without_gpu_or_diffusers():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes.cosmos3_t2i import RECIPE, Cosmos3T2IParameters\n"
        "assert RECIPE.name == 'cosmos3_t2i'\n"
        "assert RECIPE.served_model_name == 'Cosmos3-Super-Text2Image-4Step'\n"
        "assert RECIPE.page_tokens == 64\n"
        "assert RECIPE.sampling_defaults is not None\n"
        "assert RECIPE.checkpoints[0].alias == 'cosmos3-super-t2i-4step'\n"
        "assert RECIPE.checkpoints[0].repository == 'nvidia/Cosmos3-Super-Text2Image-4Step'\n"
        "assert isinstance(RECIPE.parameters, Cosmos3T2IParameters)\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in cosmos3_t2i/recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cosmos3_recipe_parameters_planning_and_validation():
    ckpt = RECIPE.checkpoints[0]
    assert RECIPE.name == "cosmos3_t2i"
    assert RECIPE.served_model_name == "Cosmos3-Super-Text2Image-4Step"
    assert RECIPE.sampling_defaults is not None
    assert RECIPE.sampling_defaults.temperature == 0.7
    assert RECIPE.sampling_defaults.top_p == 0.8
    assert RECIPE.sampling_defaults.top_k == 20
    assert RECIPE.page_tokens == PAGE_TOKENS == 64
    assert RECIPE.context == DEFAULT_CONTEXT == 32768
    assert RECIPE.tensor_parallel == (1,)
    assert ckpt.alias == "cosmos3-super-t2i-4step"
    assert ckpt.repository == "nvidia/Cosmos3-Super-Text2Image-4Step"
    assert ckpt.revision == "9bd20f4d5a59a90c43a26acbf94806555c0ca885"
    assert ckpt.architecture == "Cosmos3OmniTransformer"
    assert ckpt.decode_weight_bytes > 0

    params = RECIPE.parameters
    assert isinstance(params, Cosmos3T2IParameters)
    assert params.steps == FIXED_DISTILLED_STEPS == 4
    assert params.max_text_tokens == 512
    assert params.prefill_chunk == 512
    assert params.quantization == "mxfp8"
    assert params.prompt_encoder == PROMPT_ENCODER_JINJA
    assert [r.label for r in params.resolutions.parsed()] == [
        "1024x1024",
        "1280x768",
        "768x1280",
        "768x768",
    ]

    # Single-GPU SM120 95.59 GiB planning fits shared MXFP8 omni weights plus paged KV cache.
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
    assert fitted.pages >= fitted.minimum_pages >= 512
    assert fitted.snapshots > 0
    planned = plan(RECIPE, ckpt, (gpu,), selected=(0,))
    assert planned.pages >= 512
    assert planned.snapshots > 0

    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt)
    Cosmos3T2IParameters(quantization="bf16").validate(ctx)

    with pytest.raises(UsageError, match="fixed 4-step distilled"):
        Cosmos3T2IParameters(steps=8).validate(ctx)

    with pytest.raises(UsageError, match="quantization"):
        Cosmos3T2IParameters(quantization="int4").validate(ctx)

    with pytest.raises(UsageError, match=f"multiple of {PAGE_TOKENS}"):
        Cosmos3T2IParameters(prefill_chunk=96).validate(ctx)

    with pytest.raises(UsageError, match=f"divisible by {CANVAS_MULTIPLE}"):
        Cosmos3T2IParameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="1000x1000", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=1536
            )
        ).validate(ctx)

    with pytest.raises(UsageError, match="outside supported bounds"):
        Cosmos3T2IParameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="2048x2048", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=1536
            )
        ).validate(ctx)


@pytest.mark.skipif(
    REAL_COSMOS3_TOKENIZER_DIR is None or not REAL_COSMOS3_TOKENIZER_DIR.is_dir(),
    reason="cached nvidia/Cosmos3-Super-Text2Image-4Step text_tokenizer required",
)
def test_cosmos3_genuine_chat_template_and_splicing_matches_pipeline_exact():
    from transformers import AutoTokenizer

    raw_template = load_cosmos3_chat_template(REAL_COSMOS3_TOKENIZER_DIR)
    assert SYSTEM_PROMPT_IMAGE not in raw_template
    assert "<tool_call>" in raw_template
    annotated = annotate_qwen3_chat_template(raw_template)
    assert "{%- mark -%}" in annotated
    assert annotated.replace("{%- mark -%}", "") == raw_template

    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(REAL_COSMOS3_TOKENIZER_DIR)
    assert len(prefix_ids) == 19
    assert suffix_ids == (151645, 151652)

    tokenizer = AutoTokenizer.from_pretrained(REAL_COSMOS3_TOKENIZER_DIR)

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

    stub = _StubPipe()
    prompts = [
        "A red fox sitting in fresh alpine snow at dawn.",
        "",
        "Studio macro photograph of a brushed titanium watch on dark slate, f/2.8.",
        json.dumps({"description": "A red fox on snow", "resolution": {"H": 768, "W": 768}}),
    ]
    for prompt in prompts:
        expected_ids, _ = Cosmos3OmniPipeline.tokenize_prompt(
            stub,
            prompt,
            num_frames=1,
            use_system_prompt=True,
            add_resolution_template=False,
        )
        # Standard Qwen3 chat rendering (no Cosmos3 image override) + in-graph prefix/suffix splice.
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            chat_template=raw_template,
            tokenize=False,
            add_generation_prompt=True,
        )
        body_ids = tokenizer.encode(rendered, add_special_tokens=False)
        spliced = [*prefix_ids, *body_ids, *suffix_ids]
        assert spliced == expected_ids, f"spliced token mismatch for prompt={prompt!r}"


def test_patchify_unpatchify_matches_upstream_cosmos3():
    torch.manual_seed(5)
    transformer = _tiny_cosmos3_transformer(dtype=torch.float32)
    latents_5d = torch.randn((1, 4, 1, 8, 12), dtype=torch.float32)

    packed_ours = patchify_cosmos3_latents(latents_5d, patch_size=2)
    packed_ref, orig_shapes = transformer._patchify_and_pack_latents([latents_5d])
    assert torch.equal(packed_ours[0], packed_ref)

    unpacked_ours = unpatchify_cosmos3_latents(packed_ours, latent_channels=4, grid_h=4, grid_w=6, patch_size=2)
    unpacked_ref = transformer._unpatchify_and_unpack_latents(
        packed_ref,
        token_shapes_vision=[(1, 4, 6)],
        noisy_frame_indexes_vision=[torch.tensor([0], dtype=torch.long)],
        original_latent_shapes=orig_shapes,
    )[0]
    assert torch.equal(unpacked_ours, unpacked_ref)
    assert torch.equal(unpacked_ours, latents_5d)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_prefix_kv_encode_and_denoise_match_upstream_transformer(dtype: torch.dtype):
    torch.manual_seed(13)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    transformer = _tiny_cosmos3_transformer(dtype=dtype).to(device).eval()

    max_text_tokens = 32
    bucket_len = 16
    real_tokens = [2, 5, 9, 13, 17, 21, 25, 29, 33]
    text_len = len(real_tokens)

    encoder = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=max_text_tokens).to(device).eval()
    denoiser = Cosmos3DistilledDenoiser(
        transformer,
        width=32,
        height=16,
        text_seq_len=max_text_tokens,
        resolutions=((32, 16), (16, 32)),
        vae_spatial_compression=4,
    ).to(device).eval()

    padded_ids = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
    padded_ids[0, :text_len] = torch.tensor(real_tokens, dtype=torch.long, device=device)
    padded_ids[0, text_len:] = 42

    with torch.no_grad():
        prefix_kv = encoder(padded_ids, image_tokens=denoiser.patch_tokens)
        assert prefix_kv.shape == (2, 2, 1, 2, max_text_tokens + denoiser.patch_tokens, 64)
        assert not prefix_kv[..., bucket_len:, :].count_nonzero()
        prefix_kv[..., bucket_len:, :].fill_(99)
        text_len_t = torch.tensor([text_len], dtype=torch.int32, device=device)

        for width, height in ((32, 16), (16, 32)):
            latent_h = height // 4
            latent_w = width // 4
            latents_5d = torch.randn((1, 4, 1, latent_h, latent_w), dtype=torch.float32, device=device)
            latents_packed = patchify_cosmos3_latents(latents_5d, patch_size=2)
            w_t = torch.tensor([width], dtype=torch.int32, device=device)
            h_t = torch.tensor([height], dtype=torch.int32, device=device)

            for step_idx, sigma in enumerate(DISTILLED_SIGMAS):
                ref_vel_5d = _run_upstream_cosmos3_step(
                    transformer,
                    input_ids_1d=torch.tensor(real_tokens, dtype=torch.long, device=device),
                    latents_5d=latents_5d,
                    sigma=sigma,
                )
                ref_vel_packed = patchify_cosmos3_latents(ref_vel_5d, patch_size=2)
                actual_vel_packed = denoiser.predict_velocity(
                    latents_packed,
                    prefix_kv,
                    torch.tensor([step_idx], dtype=torch.int32, device=device),
                    text_length=text_len_t,
                    image_width=w_t,
                    image_height=h_t,
                )
                max_diff = (actual_vel_packed.float() - ref_vel_packed.float()).abs().max().item()
                tol = 1e-4 if dtype == torch.float32 else 1e-2
                assert max_diff < tol, (
                    f"dtype={dtype} canvas={width}x{height} step={step_idx}: max_abs_diff={max_diff:.6e} >= {tol}"
                )


def test_cpu_streaming_packs_siblings_split_across_shards(tmp_path):
    cfg = _tiny_cosmos3_config(num_hidden_layers=1)
    cfg["attention_bias"] = True
    source = Cosmos3OmniTransformer(**cfg).bfloat16()
    state = source.state_dict()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for parity in range(2):
        save_file({k: v for i, (k, v) in enumerate(state.items()) if i % 2 == parity},
                  str(tmp_path / f"shard-{parity}.safetensors"))
    packed = load_cosmos3_transformer_streaming(
        tmp_path, device="cpu", quantization="mxfp8", workspace_pool=MXFP8WorkspacePool("cpu", initial_bytes=256),
    )
    attn = packed.layers[0].self_attn
    original = source.layers[0].self_attn
    assert torch.equal(attn.to_qkv.bias, torch.cat([original.to_q.bias, original.to_k.bias, original.to_v.bias]))
    assert attn.to_added_qkv.widths == (256, 128, 128)
    assert isinstance(packed.layers[0].mlp.gate_up, MXFP8Linear)
    assert isinstance(packed.layers[0].mlp_moe_gen.down_proj, MXFP8Linear)
    assert torch.equal(packed.embed_tokens.weight, source.embed_tokens.weight)


def test_cpu_streaming_leaves_unaligned_groups_for_shard_materialization(tmp_path):
    # Q has 96 rows, but K and V have 48. Both MLPs have an unaligned intermediate width.
    cfg = _tiny_cosmos3_config(num_hidden_layers=1, head_dim=24, intermediate_size=144)
    cfg["attention_bias"] = True
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        source = Cosmos3OmniTransformer(**cfg)
    state = source.state_dict()
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    shards = [tmp_path / f"{name}.safetensors" for name in ("weights", "biases")]
    for biases, path in enumerate(shards):
        save_file({k: v for k, v in state.items() if k.endswith(".bias") == bool(biases)}, str(path))

    pool = MXFP8WorkspacePool("cpu", initial_bytes=256)
    with torch.device("meta"):
        skeleton = Cosmos3OmniTransformer(**cfg)
    assert not _load_packed_groups(skeleton, shards, pool)
    assert all(param.is_meta for param in skeleton.layers[0].parameters())

    loaded = load_cosmos3_transformer_streaming(tmp_path, device="cpu", quantization="mxfp8", workspace_pool=pool)
    layer = loaded.layers[0]
    assert isinstance(layer.self_attn.to_q, MXFP8Linear)
    assert torch.equal(layer.self_attn.to_q.bias, source.layers[0].self_attn.to_q.bias.bfloat16())
    for path in (
        "self_attn.to_k", "self_attn.to_v", "self_attn.add_k_proj", "self_attn.add_v_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        "mlp_moe_gen.gate_proj", "mlp_moe_gen.up_proj", "mlp_moe_gen.down_proj",
    ):
        linear = layer.get_submodule(path)
        assert isinstance(linear, torch.nn.Linear)
        for name, param in linear.named_parameters():
            assert param.device.type == "cpu" and param.dtype == torch.bfloat16
            assert torch.equal(param, state[f"layers.0.{path}.{name}"].bfloat16())


def test_prefix_encoder_in_graph_splicing_matches_unsplit_transformer_exact():
    torch.manual_seed(17)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    transformer = _tiny_cosmos3_transformer(dtype=torch.bfloat16).to(device).eval()

    prefix_ids = (21, 2, 5, 6, 7, 8, 22)
    suffix_ids = (22, 23)
    body_tokens = [21, 3, 16, 17, 22, 21, 4]
    max_text_tokens = 64
    bucket_len = 32

    spliced_encoder = Cosmos3TextPrefixEncoder(
        transformer,
        max_text_tokens=max_text_tokens,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
    ).to(device).eval()
    plain_encoder = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=max_text_tokens).to(device).eval()

    body_padded = torch.full((1, bucket_len), 55, dtype=torch.long, device=device)
    body_padded[0, : len(body_tokens)] = torch.tensor(body_tokens, dtype=torch.long, device=device)
    body_len = torch.tensor([len(body_tokens)], dtype=torch.int32, device=device)

    full_tokens = [*prefix_ids, *body_tokens, *suffix_ids]
    out_len = spliced_encoder.spliced_length(bucket_len)
    assert out_len == bucket_len + len(prefix_ids) + len(suffix_ids)
    ref_padded = torch.zeros((1, out_len), dtype=torch.long, device=device)
    ref_padded[0, : len(full_tokens)] = torch.tensor(full_tokens, dtype=torch.long, device=device)

    with torch.no_grad():
        spliced_ids, effective_len = spliced_encoder.splice_input_ids(body_padded, body_len)
        assert int(effective_len.item()) == len(full_tokens)
        assert torch.equal(spliced_ids, ref_padded)

        actual_kv = spliced_encoder(body_padded, text_length=body_len)
        expected_kv = plain_encoder(ref_padded)
        max_diff = (actual_kv[..., :len(full_tokens), :].float() - expected_kv[..., :len(full_tokens), :].float()).abs().max().item()
        assert max_diff == 0.0, f"expected bit-exact spliced prefix KV, got max_abs_diff={max_diff:.6e}"

        # Truncation near max_text_tokens always preserves the trailing suffix tokens.
        long_body = torch.arange(1, 65, dtype=torch.long, device=device).unsqueeze(0) % 60
        trunc_ids, trunc_len = spliced_encoder.splice_input_ids(
            long_body, torch.tensor([64], dtype=torch.int32, device=device)
        )
        assert trunc_ids.shape == (1, max_text_tokens)
        assert int(trunc_len.item()) == max_text_tokens
        assert trunc_ids[0, : len(prefix_ids)].cpu().tolist() == list(prefix_ids)
        assert trunc_ids[0, -len(suffix_ids) :].cpu().tolist() == list(suffix_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for paged text decoder parity")
def test_cosmos3_text_decoder_paged_kv_matches_eager_understanding_pathway():
    torch.manual_seed(29)
    device = torch.device("cuda:0")
    transformer = _tiny_cosmos3_transformer(dtype=torch.bfloat16, head_dim=64).to(device).eval()

    blocks = 2
    pages = 4
    pool = OmniTextPool.for_model(
        num_layers=2,
        hidden_size=128,
        num_kv_heads=2,
        head_dim=64,
        slots=4,
        pages=pages,
        device=device,
        page_tokens=PAGE_TOKENS,
        kv_dtype=torch.bfloat16,
    )

    session = RecordedPreparationSession(
        autotune_effort="off",
        device=device,
        checkpoint="cosmos3-text-parity",
        workload_schema="cosmos3-omni",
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

        session.tune(show_progress=False)
        arena.release_preparation()
        pool.clear_for_preparation()

        prompt = [21, 3, 16, 17, 18, 19, 20, 22, 21, 4]
        prompt_len = len(prompt)

        with torch.no_grad():
            # Prefill prompt in one chunk of capacity 64.
            tok_buf = torch.zeros((64,), dtype=torch.int64, device=device)
            tok_buf[:prompt_len] = torch.tensor(prompt, dtype=torch.int64, device=device)
            pos_buf = torch.full((64,), -1, dtype=torch.int64, device=device)
            pos_buf[:prompt_len] = torch.arange(prompt_len, dtype=torch.int64, device=device)
            page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
            meta_prefill = TextMetadata(
                token_ids=tok_buf,
                sample_indices=torch.tensor([prompt_len - 1], dtype=torch.int64, device=device),
                query_start_loc=torch.tensor([0, prompt_len], dtype=torch.int32, device=device),
                state_rows=torch.tensor([1], dtype=torch.int64, device=device),
                starts=torch.tensor([0], dtype=torch.int64, device=device),
                lengths=torch.tensor([prompt_len], dtype=torch.int32, device=device),
                requests=torch.zeros((64,), dtype=torch.int64, device=device),
                positions=pos_buf,
                page_table=page_table,
                token_page_table=page_table.expand(64, -1),
                live_counts=torch.tensor([prompt_len, 1], dtype=torch.int32, device=device),
                max_query_tokens=64,
            )
            _, prefill_logits = prefill_dec(meta_prefill)
            ref_logits = _eager_understanding_logits(
                transformer, torch.tensor(prompt, dtype=torch.long, device=device)
            )[-1:]
            prefill_diff = (prefill_logits.float() - ref_logits.float()).abs().max().item()
            assert prefill_diff < 1e-2, f"prefill logits max_abs_diff={prefill_diff:.6e}"
            next_tok = int(prefill_logits[0].argmax().item())
            assert next_tok == int(ref_logits[0].argmax().item())

            # Run 5 autoregressive paged decode steps and compare every step against full eager reference.
            sequence = [*prompt, next_tok]
            for step in range(5):
                pos = prompt_len + step
                meta_decode = TextMetadata(
                    token_ids=torch.tensor([next_tok], dtype=torch.int64, device=device),
                    sample_indices=torch.tensor([0], dtype=torch.int64, device=device),
                    query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
                    state_rows=torch.tensor([1], dtype=torch.int64, device=device),
                    starts=torch.tensor([pos], dtype=torch.int64, device=device),
                    lengths=torch.tensor([1], dtype=torch.int32, device=device),
                    requests=torch.zeros((1,), dtype=torch.int64, device=device),
                    positions=torch.tensor([pos], dtype=torch.int64, device=device),
                    page_table=page_table,
                    token_page_table=page_table,
                    live_counts=torch.tensor([1, 1], dtype=torch.int32, device=device),
                    max_query_tokens=1,
                )
                _, dec_logits = decode_dec(meta_decode)
                ref_step_logits = _eager_understanding_logits(
                    transformer, torch.tensor(sequence, dtype=torch.long, device=device)
                )[-1:]
                step_diff = (dec_logits.float() - ref_step_logits.float()).abs().max().item()
                assert step_diff < 1e-2, f"decode step {step} logits max_abs_diff={step_diff:.6e}"
                actual_tok = int(dec_logits[0].argmax().item())
                ref_tok = int(ref_step_logits[0].argmax().item())
                assert actual_tok == ref_tok, f"decode step {step}: got {actual_tok}, expected {ref_tok}"
                next_tok = actual_tok
                sequence.append(next_tok)
    finally:
        session.close()


def test_distilled_sde_step_matches_flow_match_scheduler_and_philox_independence():
    torch.manual_seed(19)
    transformer = _tiny_cosmos3_transformer(dtype=torch.float32)
    denoiser = Cosmos3DistilledDenoiser(
        transformer, width=32, height=16, text_seq_len=16, vae_spatial_compression=4
    ).eval()

    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=False,
        stochastic_sampling=True,
    )
    scheduler.set_timesteps(sigmas=list(DISTILLED_SIGMAS))
    sigmas, model_timesteps = cosmos3_distilled_sigmas()
    assert torch.equal(sigmas, scheduler.sigmas)
    assert torch.allclose(model_timesteps, scheduler.timesteps * 0.001, atol=0.0, rtol=0.0)

    latents = torch.randn((1, 8, 16), dtype=torch.float32)
    velocity = torch.randn((1, 8, 16), dtype=torch.float32)

    for step_idx in range(FIXED_DISTILLED_STEPS):
        gen_ref = torch.Generator(device="cpu").manual_seed(100 + step_idx)
        gen_ours = torch.Generator(device="cpu").manual_seed(100 + step_idx)
        expected_noise = torch.randn(latents.shape, generator=gen_ours, dtype=torch.float32)
        ref_next = scheduler.step(
            velocity, scheduler.timesteps[step_idx], latents, generator=gen_ref, return_dict=False
        )[0]
        actual_next = denoiser.sde_step(latents, velocity, step_idx, noise=expected_noise)
        assert torch.allclose(actual_next, ref_next, atol=1e-6, rtol=0.0)

    step3_a = denoiser.sde_step(latents, velocity, 3, seed=111)
    step3_b = denoiser.sde_step(latents, velocity, 3, seed=222)
    expected_x0 = latents - sigmas[3] * velocity
    assert torch.equal(step3_a, step3_b)
    assert torch.allclose(step3_a, expected_x0, atol=1e-6, rtol=0.0)

    seed_t = torch.tensor([777], dtype=torch.int64)
    init_noise = philox_normal(latents.shape, seed_t, subsequence=0, dtype=torch.float32)
    s0_a = denoiser.sde_step(latents, velocity, 0, seed=seed_t)
    s0_b = denoiser.sde_step(latents, velocity, 0, seed=seed_t)
    s0_other_seed = denoiser.sde_step(latents, velocity, 0, seed=torch.tensor([778], dtype=torch.int64))
    assert torch.equal(s0_a, s0_b)
    assert not torch.equal(s0_a, s0_other_seed)
    step0_noise = denoiser.sde_noise(seed_t, subsequence=torch.tensor([1], dtype=torch.int64))
    step1_noise = denoiser.sde_noise(seed_t, subsequence=torch.tensor([2], dtype=torch.int64))
    assert not torch.equal(init_noise, step0_noise)
    assert not torch.equal(step0_noise, step1_noise)


def test_wan_decoder_matches_diffusers_vae_and_cuda_graph_replay():
    torch.manual_seed(23)
    vae = _tiny_wan_vae(z_dim=4, dtype=torch.float32)
    decoder = Cosmos3WanDecoder(vae, width=32, height=16, latent_patch_size=2, squeeze_batch=True).eval()
    assert not hasattr(decoder, "encoder")
    assert not hasattr(decoder, "quant_conv")

    latents_5d = torch.randn((1, 4, 1, 4, 8), dtype=torch.float32)
    packed = patchify_cosmos3_latents(latents_5d, patch_size=2)
    with torch.no_grad():
        actual = decoder(packed)
        mean = torch.tensor(vae.config.latents_mean, dtype=vae.dtype).view(1, -1, 1, 1, 1)
        inv_std = (1.0 / torch.tensor(vae.config.latents_std, dtype=vae.dtype)).view(1, -1, 1, 1, 1)
        z_raw = latents_5d.to(vae.dtype) / inv_std + mean
        decoded = vae.decode(z_raw).sample.float()
        video_proc = VideoProcessor(vae_scale_factor=4, resample="bilinear")
        pil_frame = video_proc.postprocess_video(decoded, output_type="pil")[0][0]
        expected = torch.from_numpy(np.array(pil_frame, dtype=np.uint8, copy=True))

    assert actual.shape == (16, 32, 3)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        decoder_cuda = Cosmos3WanDecoder(
            _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16),
            width=32,
            height=16,
            latent_patch_size=2,
            squeeze_batch=False,
        ).to(device).eval()
        packed_cuda = packed.to(device)
        with torch.no_grad():
            eager = decoder_cuda(packed_cuda)
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                _ = decoder_cuda(packed_cuda)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = decoder_cuda(packed_cuda)
            graph.replay()
            torch.cuda.synchronize(device)
        assert torch.equal(captured, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required for streaming MXFP8 test")
def test_streaming_safetensors_loader_bf16_and_mxfp8(tmp_path: Path):
    torch.manual_seed(31)
    device = torch.device("cuda:0")
    cfg = _tiny_cosmos3_config(sound_gen=True, action_gen=True)
    ref_transformer = Cosmos3OmniTransformer(**cfg).eval()
    orig_inv_freq = ref_transformer.rotary_emb.inv_freq.clone()
    ref_transformer.to(dtype=torch.bfloat16)
    ref_transformer.time_embedder.to(dtype=torch.float32)
    ref_transformer.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)

    tx_dir = tmp_path / "transformer"
    tx_dir.mkdir()
    (tx_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    state = {k: v.detach().cpu().contiguous() for k, v in ref_transformer.state_dict().items()}
    keys = sorted(state.keys())
    mid = len(keys) // 2
    shard_1_name = "diffusion_pytorch_model-00001-of-00002.safetensors"
    shard_2_name = "diffusion_pytorch_model-00002-of-00002.safetensors"
    save_file({k: state[k] for k in keys[:mid]}, str(tx_dir / shard_1_name))
    save_file({k: state[k] for k in keys[mid:]}, str(tx_dir / shard_2_name))
    weight_map = {k: (shard_1_name if i < mid else shard_2_name) for i, k in enumerate(keys)}
    (tx_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    # 1. BF16 streaming load: keeps lm_head and norm, strips only audio_* and action_*.
    bf16_loaded = load_cosmos3_transformer_streaming(
        tx_dir, device=device, dtype=torch.bfloat16, quantization="bf16"
    )
    assert hasattr(bf16_loaded, "lm_head")
    assert hasattr(bf16_loaded, "norm")
    assert isinstance(bf16_loaded.lm_head, torch.nn.Linear)
    assert bf16_loaded.lm_head.weight.dtype == torch.bfloat16
    for unused in (
        "audio_proj_in",
        "audio_proj_out",
        "audio_modality_embed",
        "action_proj_in",
        "action_proj_out",
        "action_modality_embed",
    ):
        assert not hasattr(bf16_loaded, unused)
    assert next(bf16_loaded.time_embedder.parameters()).dtype == torch.float32
    assert bf16_loaded.rotary_emb.inv_freq.dtype == torch.float32

    # Each pathway stores four packed projections covering seven source matrices.
    ws_pool = MXFP8WorkspacePool(device, initial_bytes=4 << 20)
    mxfp8_loaded = load_cosmos3_transformer_streaming(
        tx_dir, device=device, dtype=torch.bfloat16, quantization="mxfp8", workspace_pool=ws_pool
    )
    mxfp8_names = [name for name, mod in mxfp8_loaded.named_modules() if isinstance(mod, MXFP8Linear)]
    assert set(mxfp8_names) == {
        f"layers.{i}.{name}" for i in range(cfg["num_hidden_layers"]) for name in (
            "self_attn.to_qkv", "self_attn.to_added_qkv", "self_attn.to_out", "self_attn.to_add_out",
            "mlp.gate_up", "mlp.down_proj", "mlp_moe_gen.gate_up", "mlp_moe_gen.down_proj",
        )
    }
    assert isinstance(mxfp8_loaded.lm_head, torch.nn.Linear)
    assert mxfp8_loaded.lm_head.weight.dtype == torch.bfloat16
    assert isinstance(mxfp8_loaded.proj_in, torch.nn.Linear)
    assert isinstance(mxfp8_loaded.proj_out, torch.nn.Linear)
    assert not any(p.is_meta for p in mxfp8_loaded.parameters())

    ref_gpu = ref_transformer.to(device).eval()
    ids = torch.tensor([[2, 5, 9, 13, 17, 21, 0, 0]], dtype=torch.long, device=device)
    text_len = torch.tensor([6], dtype=torch.int32, device=device)
    latents = torch.randn((1, 8, 16), dtype=torch.float32, device=device)

    with torch.no_grad():
        # Verify text logits match exact (BF16) and tightly (MXFP8).
        ref_logits = _eager_understanding_logits(ref_gpu, ids[0, :6])
        bf16_logits = _eager_understanding_logits(bf16_loaded, ids[0, :6])
        mxfp8_logits = _eager_understanding_logits(mxfp8_loaded, ids[0, :6])
        assert torch.equal(bf16_logits, ref_logits)
        assert torch.isfinite(mxfp8_logits).all()
        text_cos = F.cosine_similarity(mxfp8_logits.float().flatten(), ref_logits.float().flatten(), dim=0).item()
        assert text_cos > 0.98, f"unexpectedly low MXFP8 text logits cosine similarity: {text_cos:.4f}"

        # Verify diffusion prefix KV and velocity match.
        ref_kv = Cosmos3TextPrefixEncoder(ref_gpu, max_text_tokens=16).to(device).eval()(ids, image_tokens=8)
        bf16_kv = Cosmos3TextPrefixEncoder(bf16_loaded, max_text_tokens=16).to(device).eval()(ids, image_tokens=8)
        mxfp8_kv = Cosmos3TextPrefixEncoder(mxfp8_loaded, max_text_tokens=16).to(device).eval()(ids, image_tokens=8)
        assert torch.equal(bf16_kv, ref_kv)

        ref_den = Cosmos3DistilledDenoiser(ref_gpu, width=32, height=16, text_seq_len=16, vae_spatial_compression=4).to(device).eval()
        bf16_den = Cosmos3DistilledDenoiser(bf16_loaded, width=32, height=16, text_seq_len=16, vae_spatial_compression=4).to(device).eval()
        mxfp8_den = Cosmos3DistilledDenoiser(mxfp8_loaded, width=32, height=16, text_seq_len=16, vae_spatial_compression=4).to(device).eval()

        ref_v = ref_den.predict_velocity(latents, ref_kv, 0, text_length=text_len)
        bf16_v = bf16_den.predict_velocity(latents, bf16_kv, 0, text_length=text_len)
        mxfp8_v = mxfp8_den.predict_velocity(latents, mxfp8_kv, 0, text_length=text_len)

        assert torch.equal(bf16_v, ref_v)
        assert torch.isfinite(mxfp8_v).all()
        cos_sim = F.cosine_similarity(mxfp8_v.float().flatten(), ref_v.float().flatten(), dim=0).item()
        rel_l2 = ((mxfp8_v.float() - ref_v.float()).norm() / (ref_v.float().norm() + 1e-8)).item()
        assert cos_sim > 0.98, f"unexpectedly low MXFP8 vs BF16 cosine similarity: {cos_sim:.4f}"
        assert rel_l2 < 0.20, f"unexpectedly high MXFP8 vs BF16 relative L2 error: {rel_l2:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for omni graph capture test")
def test_cosmos3_omni_mxfp8_graph_capture_and_interleaved_replay(tmp_path: Path):
    torch.manual_seed(37)
    tok_dir = tmp_path / "cosmos3_tok"
    _build_synthetic_cosmos3_tokenizer(tok_dir)

    transformer = _tiny_cosmos3_transformer(dtype=torch.bfloat16, head_dim=64)
    vae = _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16)

    params = Cosmos3T2IParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64,32x32", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=64,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=128, device=0, dtype=torch.bfloat16)

    prepared = prepare_from_modules(
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
    )
    try:
        assert prepared.completion_token_capacity == 1
        assert "completion_logprobs" in prepared.buffers
        assert "diffusion_state_pool" in prepared.buffers
        assert "state_pool" in prepared.buffers

        expected_graphs = {
            "init_b1",
            "init_b2",
            "restore_b1",
            "restore_b2",
            "snapshot_b1",
            "snapshot_b2",
            "resume_b1",
            "resume_b2",
            "prefill_t64",
            "decode_b1",
            "decode_b2",
            "encode_b1_t32",
            "encode_b1_t64",
            "denoise_b1_p32",
            "denoise_b1_p16",
            "decode_b1_64x32",
            "decode_b1_32x64",
            "decode_b1_32x32",
        }
        assert set(prepared.signatures) == expected_graphs

        # Verify shared resident weights (zero duplication across text decoders and diffusion stages).
        tx_res = next(res for res in prepared.resources if isinstance(res, Cosmos3OmniTransformer))
        encode_res = next(res for res in prepared.resources if isinstance(res, Cosmos3TextPrefixEncoder))
        text_decs = next(
            res for res in prepared.resources if isinstance(res, list) and res and isinstance(res[0], Cosmos3TextDecoder)
        )
        denoise_res = next(
            res for res in prepared.resources if isinstance(res, dict) and res and isinstance(next(iter(res.values())), Cosmos3DistilledDenoiser)
        )
        assert encode_res.layers is tx_res.layers
        assert encode_res.embed_tokens is tx_res.embed_tokens
        for td in text_decs:
            assert td.layers is tx_res.layers
            assert td.embed_tokens is tx_res.embed_tokens
            assert td.norm is tx_res.norm
            assert td.lm_head is tx_res.lm_head
        for dn in denoise_res.values():
            assert dn.layers is tx_res.layers

        # Verify disposable/zero-initialized spans include workspace, diffusion_state_pool, outputs, completions.
        ws_pools = [res for res in prepared.resources if isinstance(res, MXFP8WorkspacePool)]
        assert len(ws_pools) == 1
        zero_starts = {start for start, _ in prepared.export_zero_ranges}
        assert ws_pools[0].buffer.untyped_storage().data_ptr() in zero_starts
        assert prepared.buffers["diffusion_state_pool"].untyped_storage().data_ptr() in zero_starts
        for name in ("rgb_output_64x32", "rgb_output_32x64", "rgb_output_32x32", "completion_records", "completion_logprobs"):
            assert prepared.buffers[name].untyped_storage().data_ptr() in zero_starts

        # Verify server_config and ModelContract protobuf round-trip declare BOTH TEXT_TOKENS and IMAGE_RGB_U8.
        server = prepared.server_config
        assert server["page_tokens"] == PAGE_TOKENS == 64
        assert server["pages"] > 0
        assert server["snapshots"] > 0
        assert server["prefill_chunk_size"] == 64
        assert server["sampling_defaults"]["temperature"] == 0.7
        assert set(server["assets"]) == {"tokenizer", "chat_template"}
        assert "{%- mark -%}" in server["assets"]["chat_template"]["text"]
        assert SYSTEM_PROMPT_IMAGE not in server["assets"]["chat_template"]["text"]

        wire_contract = json_format.ParseDict(server["model_contract"], pb.ModelContract())
        decoded_contract = pb.ModelContract()
        decoded_contract.ParseFromString(wire_contract.SerializeToString())
        assert decoded_contract.vocabulary == 64
        assert decoded_contract.input_vocabulary == 64
        assert decoded_contract.cache.page_tokens == 64
        assert decoded_contract.iteration_bounds.default_steps == FIXED_DISTILLED_STEPS
        assert decoded_contract.iteration_bounds.min_steps == FIXED_DISTILLED_STEPS
        assert decoded_contract.iteration_bounds.max_steps == FIXED_DISTILLED_STEPS
        assert decoded_contract.frontend.tools.kind == pb.TAGGED_JSON
        assert decoded_contract.frontend.tools.wrapping_newlines == 0
        assert decoded_contract.frontend.tools.tag_separator == ""
        assert decoded_contract.frontend.tools.open == "<tool_call>"
        assert decoded_contract.frontend.tools.close == "</tool_call>"
        assert not decoded_contract.frontend.HasField("reasoning")
        assert decoded_contract.frontend.assistant_marker == "<|im_start|>assistant\n"
        assert list(decoded_contract.frontend.message_end_markers) == ["<|im_end|>"]

        contract_by_name = {g.graph: g for g in decoded_contract.graphs}
        for text_fwd in ("prefill_t64", "decode_b1", "decode_b2", "resume_b1", "resume_b2"):
            out_kinds = {o.kind for o in contract_by_name[text_fwd].outputs}
            assert out_kinds == {pb.TEXT_TOKENS, pb.LOGPROBS}
        assert contract_by_name["decode_b1_64x32"].outputs[0].kind == pb.IMAGE_RGB_U8
        assert contract_by_name["decode_b1_64x32"].outputs[0].default_variant is True
        assert contract_by_name["decode_b1_32x64"].outputs[0].default_variant is False

        bufs = prepared.buffers
        device = bufs["frame_index"].device
        prompt_ids = [21, 3, 16, 17, 18, 19, 22, 21, 4]

        # Compute exact eager greedy reference sequence over the same MXFP8 transformer
        # using the prepared 64-token causal shape while the preparation session is frozen.
        with torch.no_grad():
            ref_seq = list(prompt_ids)
            ref_emitted: list[int] = []
            for _ in range(4):
                padded_ref = torch.zeros((64,), dtype=torch.long, device=device)
                padded_ref[: len(ref_seq)] = torch.tensor(ref_seq, dtype=torch.long, device=device)
                logits = _eager_understanding_logits(tx_res, padded_ref)
                tok = int(logits[len(ref_seq) - 1].argmax().item())
                ref_emitted.append(tok)
                ref_seq.append(tok)

        # 1. Text INIT + PREFILL on slot 0 (state_row=1, page=0).
        _stage_text_admission(
            prepared,
            row=0,
            slot=0,
            state_row=1,
            generation=1,
            prompt_ids=prompt_ids,
            max_new_tokens=8,
            page_ids=[0, 1],
        )
        bufs["admission_count"].fill_(1)
        bufs["state_num_ops"].fill_(1)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(1)
        prepared.graphs["init_b1"].replay()
        torch.cuda.synchronize(device)
        assert int(bufs["completion_records"][0, 0, 5].item()) == STATUS_RUNNING
        assert int(bufs["completion_records"][0, 0, 6].item()) == 0

        bufs["live_rows"].fill_(1)
        bufs["row_slot_ids"].fill_(-1)
        bufs["row_slot_ids"][0] = 0
        bufs["row_generations"].fill_(0)
        bufs["row_generations"][0] = 1
        bufs["token_ids"].zero_()
        bufs["token_ids"][: len(prompt_ids)].copy_(torch.tensor(prompt_ids, dtype=torch.int64, device=device))
        bufs["query_lengths"].fill_(0)
        bufs["query_lengths"][0] = len(prompt_ids)
        bufs["sample_enabled"].fill_(0)
        bufs["sample_enabled"][0] = 1
        bufs["frame_index"].fill_(1)
        bufs["submission_sequence"].fill_(2)
        prepared.graphs["prefill_t64"].replay()
        torch.cuda.synchronize(device)
        tok0 = int(bufs["completion_records"][1, 0, 4].item())
        assert int(bufs["completion_records"][1, 0, 2].item()) == len(prompt_ids)
        assert int(bufs["completion_records"][1, 0, 3].item()) == 1
        assert int(bufs["completion_records"][1, 0, 5].item()) == STATUS_RUNNING
        assert tok0 == ref_emitted[0], f"prefill greedy token {tok0} != eager ref {ref_emitted[0]}"

        # 2. Text DECODE step 1 on slot 0.
        bufs["query_lengths"][0] = 1
        bufs["sample_enabled"][0] = 1
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(3)
        prepared.graphs["decode_b1"].replay()
        torch.cuda.synchronize(device)
        tok1 = int(bufs["completion_records"][0, 0, 4].item())
        assert int(bufs["completion_records"][0, 0, 2].item()) == len(prompt_ids) + 1
        assert tok1 == ref_emitted[1], f"decode step 1 token {tok1} != eager ref {ref_emitted[1]}"

        # 3. Interleave a complete DIFFUSION image generation on slot 0 + slot 1 between text decode steps.
        rgb_slot0_a = _run_omni_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=10,
            seed=12345,
            width=64,
            height=32,
            steps=FIXED_DISTILLED_STEPS,
            prompt_tokens=[21, 3, 16, 17, 22, 21, 4],
            start_seq=10,
        )
        assert rgb_slot0_a.shape == (1, 32, 64, 3)
        assert rgb_slot0_a.dtype == torch.uint8

        rgb_slot1_port = _run_omni_diffusion_request(
            prepared,
            encode_graph="encode_b1_t64",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_32x64",
            slot=1,
            state_row=2,
            generation=11,
            seed=12345,
            width=32,
            height=64,
            steps=FIXED_DISTILLED_STEPS,
            prompt_tokens=[21, 3, 16, 17, 22, 21, 4],
            start_seq=20,
        )
        assert rgb_slot1_port.shape == (1, 64, 32, 3)

        rgb_slot1_same = _run_omni_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=1,
            state_row=2,
            generation=12,
            seed=12345,
            width=64,
            height=32,
            steps=FIXED_DISTILLED_STEPS,
            prompt_tokens=[21, 3, 16, 17, 22, 21, 4],
            start_seq=30,
        )
        assert torch.equal(rgb_slot0_a, rgb_slot1_same)

        rgb_other_seed = _run_omni_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=13,
            seed=99999,
            width=64,
            height=32,
            steps=FIXED_DISTILLED_STEPS,
            prompt_tokens=[21, 3, 16, 17, 22, 21, 4],
            start_seq=40,
        )
        assert not torch.equal(rgb_slot0_a, rgb_other_seed)

        # Resume text decode on slot 0 after interleaved diffusion without changing its state.
        bufs["live_rows"].fill_(1)
        bufs["row_slot_ids"].fill_(-1)
        bufs["row_slot_ids"][0] = 0
        bufs["row_generations"].fill_(0)
        bufs["row_generations"][0] = 1
        bufs["query_lengths"][0] = 1
        bufs["sample_enabled"][0] = 1
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(50)
        prepared.graphs["decode_b1"].replay()
        torch.cuda.synchronize(device)
        tok2 = int(bufs["completion_records"][0, 0, 4].item())
        assert tok2 == ref_emitted[2], f"post-diffusion text decode token {tok2} != eager ref {ref_emitted[2]}"

        # 5. SNAPSHOT slot 0 (row 1 -> snapshot row 3), RESTORE into slot 1 (row 3 -> row 2, page=2), RESUME + DECODE_B2!
        consumed_so_far = len(prompt_ids) + 2
        bufs["state_request_slots"][0] = 0
        bufs["state_source_slots"][0] = 1
        bufs["state_destination_slots"][0] = 3
        bufs["state_operation"][0] = 0
        bufs["state_expected_consumed"][0] = consumed_so_far
        bufs["state_num_ops"].fill_(1)
        bufs["frame_index"].fill_(1)
        bufs["submission_sequence"].fill_(51)
        prepared.graphs["snapshot_b1"].replay()
        torch.cuda.synchronize(device)
        assert int(bufs["completion_records"][1, 0, 5].item()) == STATUS_RUNNING
        assert int(bufs["completion_records"][1, 0, 6].item()) == 0

        _stage_text_admission(
            prepared,
            row=0,
            slot=1,
            state_row=2,
            generation=2,
            prompt_ids=[*prompt_ids, tok0, tok1],
            max_new_tokens=8,
            source_state_row=3,
            expected_consumed=consumed_so_far,
            page_ids=[2, 3],
        )
        bufs["admission_count"].fill_(1)
        bufs["state_num_ops"].fill_(1)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(52)
        prepared.graphs["restore_b1"].replay()
        torch.cuda.synchronize(device)
        assert int(bufs["completion_records"][0, 1, 2].item()) == consumed_so_far
        assert int(bufs["completion_records"][0, 1, 5].item()) == STATUS_RUNNING
        assert int(bufs["completion_records"][0, 1, 6].item()) == 0

        bufs["live_rows"].fill_(1)
        bufs["row_slot_ids"].fill_(-1)
        bufs["row_slot_ids"][0] = 1
        bufs["row_generations"].fill_(0)
        bufs["row_generations"][0] = 2
        bufs["frame_index"].fill_(1)
        bufs["submission_sequence"].fill_(53)
        prepared.graphs["resume_b1"].replay()
        torch.cuda.synchronize(device)
        resumed_tok = int(bufs["completion_records"][1, 1, 4].item())
        assert resumed_tok == tok2, f"resumed slot 1 token {resumed_tok} != slot 0 token {tok2}"

        # Simultaneous batch=2 text decode on slots 0 and 1.
        bufs["live_rows"].fill_(2)
        bufs["row_slot_ids"][0] = 0
        bufs["row_slot_ids"][1] = 1
        bufs["row_generations"][0] = 1
        bufs["row_generations"][1] = 2
        bufs["query_lengths"][:2].fill_(1)
        bufs["sample_enabled"][:2].fill_(1)
        bufs["frame_index"].fill_(0)
        bufs["submission_sequence"].fill_(54)
        prepared.graphs["decode_b2"].replay()
        torch.cuda.synchronize(device)
        slot0_tok3 = int(bufs["completion_records"][0, 0, 4].item())
        slot1_tok3 = int(bufs["completion_records"][0, 1, 4].item())
        assert slot0_tok3 == ref_emitted[3]
        assert slot1_tok3 == ref_emitted[3]
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required for snapshot bootstrap test")
def test_bootstrap_prepare_from_synthetic_snapshot_directory(tmp_path: Path):
    torch.manual_seed(43)
    snap_dir = tmp_path / "snapshot"
    tx_dir = snap_dir / "transformer"
    vae_dir = snap_dir / "vae"
    tok_dir = snap_dir / "text_tokenizer"
    tx_dir.mkdir(parents=True)

    cfg = _tiny_cosmos3_config(head_dim=64, sound_gen=True, action_gen=False)
    ref_tx = Cosmos3OmniTransformer(**cfg).eval()
    orig_inv_freq = ref_tx.rotary_emb.inv_freq.clone()
    ref_tx.to(dtype=torch.bfloat16)
    ref_tx.time_embedder.to(dtype=torch.float32)
    ref_tx.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)

    (tx_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    state = {k: v.detach().cpu().contiguous() for k, v in ref_tx.state_dict().items()}
    keys = sorted(state.keys())
    mid = len(keys) // 2
    s1 = "diffusion_pytorch_model-00001-of-00002.safetensors"
    s2 = "diffusion_pytorch_model-00002-of-00002.safetensors"
    save_file({k: state[k] for k in keys[:mid]}, str(tx_dir / s1))
    save_file({k: state[k] for k in keys[mid:]}, str(tx_dir / s2))
    (tx_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: (s1 if i < mid else s2) for i, k in enumerate(keys)}}),
        encoding="utf-8",
    )

    vae = _tiny_wan_vae(z_dim=4, dtype=torch.bfloat16)
    vae.save_pretrained(vae_dir)
    _build_synthetic_cosmos3_tokenizer(tok_dir)

    params = Cosmos3T2IParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=64,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)

    prepared = prepare_from_snapshot(snap_dir, config)
    try:
        assert {
            "init_b1",
            "init_b2",
            "restore_b1",
            "restore_b2",
            "snapshot_b1",
            "snapshot_b2",
            "resume_b1",
            "resume_b2",
            "prefill_t64",
            "decode_b1",
            "decode_b2",
            "encode_b1_t64",
            "denoise_b1_p32",
            "decode_b1_64x32",
        } == set(prepared.signatures)
        rgb = _run_omni_diffusion_request(
            prepared,
            encode_graph="encode_b1_t64",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=1,
            seed=555,
            width=64,
            height=32,
            steps=FIXED_DISTILLED_STEPS,
            prompt_tokens=[21, 3, 16, 17, 22, 21, 4],
            start_seq=1,
        )
        assert rgb.shape == (1, 32, 64, 3)
        assert rgb.dtype == torch.uint8
        assert rgb.is_contiguous()
    finally:
        prepared.close()


_E2E_EXPORT_HELPER = r'''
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

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import (
    FIXED_DISTILLED_STEPS,
    Cosmos3T2IParameters,
)

CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if message.role != 'system' -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif -%}"
)


def build_tokenizer(tok_dir: Path) -> Tokenizer:
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "You are a helpful assistant who will generate images from a given prompt.",
        "system\nuser\nassistant\n",
        "a red fox jumps over snow",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=384,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.add_tokens(["<tool_call>", "</tool_call>"])
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<|vision_start|>"],
        "clean_up_tokenization_spaces": False,
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
    return tok


def replay_captured(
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
    bufs["diffusion_step_count"].fill_(FIXED_DISTILLED_STEPS)

    bufs["diffusion_token_ids"].zero_()
    bufs["diffusion_token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=device)
    )
    bufs["diffusion_query_lengths"].fill_(len(prompt_tokens))
    bufs["frame_index"].fill_(seq % 2)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[encode_graph].replay()

    for step_idx in range(FIXED_DISTILLED_STEPS):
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

    tok_dir = out_dir / "tokenizer"
    tok = build_tokenizer(tok_dir)
    rendered = f"<|im_start|>user\n{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = tok.encode(rendered, add_special_tokens=False).ids

    torch.manual_seed(41)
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
        num_hidden_layers=2,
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

    params = Cosmos3T2IParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64", spatial_multiple=32, min_side=32, max_side=256
        ),
        max_text_tokens=64,
        quantization="mxfp8",
    )
    config = PreparationConfig(parameters=params, context=128, device=0, dtype=dtype, retain_graphs=True)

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
                tokenizer_dir=tok_dir,
                config=config,
                core_storage=storage,
                text_buckets=(32, 64),
            )
        with prepared:
            encode_name = "encode_b1_t32" if len(prompt_ids) <= 32 else "encode_b1_t64"
            ref_land_777 = replay_captured(
                prepared,
                encode_graph=encode_name,
                denoise_graph="denoise_b1_p32",
                decode_graph="decode_b1_64x32",
                slot=0,
                state_row=1,
                seed=777,
                width=64,
                height=32,
                prompt_tokens=prompt_ids,
                start_seq=1,
            )
            ref_land_778 = replay_captured(
                prepared,
                encode_graph=encode_name,
                denoise_graph="denoise_b1_p32",
                decode_graph="decode_b1_64x32",
                slot=1,
                state_row=2,
                seed=778,
                width=64,
                height=32,
                prompt_tokens=prompt_ids,
                start_seq=20,
            )
            ref_port_777 = replay_captured(
                prepared,
                encode_graph=encode_name,
                denoise_graph="denoise_b1_p32",
                decode_graph="decode_b1_32x64",
                slot=1,
                state_row=2,
                seed=777,
                width=32,
                height=64,
                prompt_tokens=prompt_ids,
                start_seq=40,
            )
            prepared.buffers["diffusion_state_pool"].zero_()
            prepared.buffers["completion_records"].zero_()
            for name, buf in prepared.buffers.items():
                if name.startswith("rgb_output_"):
                    buf.zero_()
            torch.cuda.synchronize()
            np.save(out_dir / "ref_land_777.npy", ref_land_777)
            np.save(out_dir / "ref_land_778.npy", ref_land_778)
            np.save(out_dir / "ref_port_777.npy", ref_port_777)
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
        "resolutions": ["64x32", "32x64"],
        "steps": FIXED_DISTILLED_STEPS,
        "prompt": prompt_text,
        "prompt_token_count": len(prompt_ids),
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120 device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
def test_cosmos3_omni_mxfp8_e2e_export_and_inspect(tmp_path: Path):
    helper_path = tmp_path / "export_cosmos3.py"
    helper_path.write_text(_E2E_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "cosmos3_mxfp8"

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"Cosmos3 omni MXFP8 export helper failed (exit {export_proc.returncode})\n"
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

    assert weight_bytes > 500_000, f"unexpectedly tiny weights/ payload: {weight_bytes} B"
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
def test_cosmos3_omni_mxfp8_native_flare_serve(tmp_path: Path):
    helper_path = tmp_path / "export_cosmos3.py"
    helper_path.write_text(_E2E_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "cosmos3_mxfp8"

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"Cosmos3 omni MXFP8 export helper failed (exit {export_proc.returncode})\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
    )

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]
    steps = meta["steps"]
    prompt = meta["prompt"]
    ref_land_777 = np.load(work_dir / "ref_land_777.npy")
    ref_land_778 = np.load(work_dir / "ref_land_778.npy")
    ref_port_777 = np.load(work_dir / "ref_port_777.npy")

    # Launch native `flare run` and test `/v1/models`, `/v1/chat/completions`, and `/v1/images/generations`.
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
        assert models_payload["data"][0]["id"] == "Cosmos3-Super-Text2Image-4Step"
        flare_meta = models_payload["data"][0]["flare"]
        assert flare_meta["input_modalities"] == ["text"]
        assert set(flare_meta["output_modalities"]) == {"text", "image"}
        assert flare_meta["resolutions"] == ["64x32", "32x64"]
        assert flare_meta["default_resolution"] == "64x32"
        assert flare_meta["steps"] == {"default": 4, "min": 4, "max": 4}

        # Text chat completion over the shared resident weights.
        status, _, body = _http_request(
            f"{base_url}/v1/chat/completions",
            {
                "model": "Cosmos3-Super-Text2Image-4Step",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert status == 200, f"chat completion failed ({status}): {body.decode('utf-8', errors='replace')}"
        chat_resp = json.loads(body.decode("utf-8"))
        assert chat_resp["choices"]

        # Slot 0 + Slot 1 (`n=2`, seeds 777 & 778): exact bit-for-bit match vs captured Python replay.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": "64x32",
                "output_format": "png",
                "n": 2,
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"n=2 PNG request failed ({status}): {body.decode('utf-8', errors='replace')}"
        multi_resp = json.loads(body.decode("utf-8"))
        assert len(multi_resp["data"]) == 2
        img_0 = _decode_b64_image(multi_resp["data"][0]["b64_json"])
        img_1 = _decode_b64_image(multi_resp["data"][1]["b64_json"])
        assert np.array_equal(img_0, ref_land_777)
        assert np.array_equal(img_1, ref_land_778)
        assert not np.array_equal(img_0, img_1)

        # Portrait 32x64 sharing denoise_b1_p32: exact bit-for-bit match vs captured Python replay.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": "32x64",
                "output_format": "png",
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"portrait PNG request failed ({status}): {body.decode('utf-8', errors='replace')}"
        port_resp = json.loads(body.decode("utf-8"))
        assert np.array_equal(_decode_b64_image(port_resp["data"][0]["b64_json"]), ref_port_777)

        # Streaming SSE: 4 ordered progress events + completed PNG matching slot 0 reference.
        status, headers, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": "64x32",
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
        assert np.array_equal(_decode_b64_image(comp_data["b64_json"]), ref_land_777)
    finally:
        if server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)
        stdout, stderr = server_proc.communicate(timeout=20)

    assert server_proc.returncode == 0, (
        f"flare run did not exit cleanly on SIGTERM (code {server_proc.returncode})\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )


def test_estimate_decode_weight_bytes_handles_packed_qkv_and_gate_up():
    import torch.nn as nn
    from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8WorkspacePool, pack_mxfp8_gate_up, pack_mxfp8_qkv
    from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import _estimate_decode_weight_bytes

    class _Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            self.to_k = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
            self.to_v = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
            self.norm_q = nn.RMSNorm(128, dtype=torch.bfloat16)
            self.norm_k = nn.RMSNorm(128, dtype=torch.bfloat16)
            self.to_out = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    class _Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256, dtype=torch.bfloat16)
            self.self_attn = _Attn()
            self.post_attention_layernorm = nn.RMSNorm(256, dtype=torch.bfloat16)
            self.mlp = _Mlp()

    class _Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer()])
            self.norm = nn.RMSNorm(256, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    model = _Transformer()
    unpacked_bytes = _estimate_decode_weight_bytes(model)
    pool = MXFP8WorkspacePool(device=torch.device("cpu"))
    pack_mxfp8_qkv(model.layers[0].self_attn, pool)
    pack_mxfp8_gate_up(model.layers[0].mlp, ("gate_proj", "up_proj", "down_proj"), pool)
    assert hasattr(model.layers[0].self_attn, "to_qkv")
    assert not hasattr(model.layers[0].self_attn, "to_q")
    packed_bytes = _estimate_decode_weight_bytes(model)
    assert 0 < packed_bytes < unpacked_bytes
