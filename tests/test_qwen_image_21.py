# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Qwen-Image-2.1 prefix-KV-cached diffusion recipe."""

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
from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
    QwenImage21Pipeline,
    calculate_shift,
)
from google.protobuf import json_format
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import OutputReadback
import numpy as np
from PIL import Image
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
import torch
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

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
from hyperflare_diffusion_recipes.recipes.qwen_image_21.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
    QwenImage21Decoder,
    QwenImage21Denoiser,
    QwenImage21PrefixEncoder,
    build_qwen_image_21_schedule,
    compute_drop_idx,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_DROP_IDX,
    DEFAULT_MAX_TEXT_TOKENS,
    DEFAULT_STEPS,
    QWEN_IMAGE_21_CHAT_TEMPLATE,
    QWEN_IMAGE_21_SYSTEM_PROMPT,
    RECIPE,
    TURBO_SAMPLE_SIGMAS,
    QwenImage21Parameters,
)

from tests._paths import find_cached_snapshot, find_flare_bin

FLARE_BIN = find_flare_bin()
TURBO_SNAPSHOT = find_cached_snapshot(
    "Qwen/Qwen-Image-2.1-Turbo",
    "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
)
BASE_SNAPSHOT = find_cached_snapshot(
    "Qwen/Qwen-Image-2.1",
    "d26bb61231c349cf6b7896fa83353113880e1ba3",
)


class _SyntheticProcessor:
    """Minimal Qwen3VLProcessor-compatible adapter for eager QwenImage21Pipeline parity tests."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        self.tokenizer = tokenizer

    def apply_chat_template(
        self,
        conversation: list[dict],
        *,
        tokenize: bool = True,
        return_dict: bool = False,
    ):
        del return_dict
        parts: list[str] = []
        for msg in conversation:
            content = msg["content"]
            if isinstance(content, list):
                text = "".join(item.get("text", "") for item in content)
            else:
                text = str(content)
            parts.append(f"<|im_start|>{msg['role']}\n{text}<|im_end|>\n")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return [self.tokenizer.encode(rendered, add_special_tokens=False)]

    def __call__(
        self,
        *,
        text: list[str],
        padding: bool = True,
        padding_side: str = "left",
        return_tensors: str = "pt",
    ):
        self.tokenizer.padding_side = padding_side
        return self.tokenizer(
            text,
            padding=padding,
            return_tensors=return_tensors,
            add_special_tokens=False,
        )


def _build_synthetic_tokenizer(tok_dir: Path) -> tuple[Tokenizer, PreTrainedTokenizerFast]:
    """Create a deterministic tokenizers.json + PreTrainedTokenizerFast with ChatML special tokens."""
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "<|image_pad|>": 4,
        "system": 5,
        "user": 6,
        "assistant": 7,
        "Comprehend": 8,
        "and": 9,
        "analyze": 10,
        "the": 11,
        "provided": 12,
        "prompt.": 13,
        "a": 14,
        "red": 15,
        "fox": 16,
        "jumps": 17,
        "over": 18,
        "snow": 19,
        "blue": 20,
        "owl": 21,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|endoftext|>"])
    tok_json = tok_dir / "tokenizer.json"
    tok.save(str(tok_json))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": False,
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>", "<|image_pad|>"],
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
    )
    return tok, hf_tok


def _build_synthetic_models(
    *,
    vocab_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> tuple[Qwen3VLForConditionalGeneration, QwenImage21Transformer2DModel, AutoencoderKLQwenImage21]:
    text_encoder = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": vocab_size,
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 6,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [1, 1, 1], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 24,
                "deepstack_visual_indexes": [0],
            },
        )
    ).eval()
    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=4,
        out_channels=4,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        context_in_dim=24,
        mlp_ratio=2,
        axes_dims_rope=(4, 6, 6),
        eps=1e-6,
        causal_condition=True,
    ).eval()
    # Spatial compression 4 (dim_mult=[1, 2, 2] has 2 upsampling stages) with 4-channel RGBA output.
    vae = AutoencoderKLQwenImage21(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
        is_residual=True,
        in_channels=4,
        out_channels=4,
        patch_size=None,
        scale_factor_temporal=2,
        scale_factor_spatial=4,
    ).eval()
    if dtype != torch.float32:
        text_encoder.to(dtype=dtype)
        transformer.to(dtype=dtype)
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


def test_recipe_imports_without_gpu_or_diffusers():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes.qwen_image_21 import RECIPE, QwenImage21Parameters\n"
        "assert RECIPE.name == 'qwen_image_21'\n"
        "assert RECIPE.served_model_name == 'Qwen-Image-2.1-Turbo'\n"
        "assert isinstance(RECIPE.parameters, QwenImage21Parameters)\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_recipe_declaration_parameters_and_planning():
    assert RECIPE.name == "qwen_image_21"
    assert RECIPE.served_model_name == "Qwen-Image-2.1-Turbo"
    assert RECIPE.sampling_defaults is None
    assert RECIPE.page_tokens == 0
    assert RECIPE.tensor_parallel == (1,)

    by_alias = {ckpt.alias: ckpt for ckpt in RECIPE.checkpoints}
    assert set(by_alias) == {"qwen-image-2.1-turbo", "qwen-image-2.1"}
    turbo = by_alias["qwen-image-2.1-turbo"]
    base = by_alias["qwen-image-2.1"]
    assert turbo.repository == "Qwen/Qwen-Image-2.1-Turbo"
    assert turbo.revision == "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
    assert turbo.architecture == "QwenImage21Transformer2DModel"
    assert turbo.stored_bytes == 32_440_133_648
    assert base.repository == "Qwen/Qwen-Image-2.1"
    assert base.revision == "d26bb61231c349cf6b7896fa83353113880e1ba3"
    assert base.served_model_name == "Qwen-Image-2.1"

    params = RECIPE.parameters
    assert isinstance(params, QwenImage21Parameters)
    assert params.steps == DEFAULT_STEPS == 8
    assert params.max_text_tokens == DEFAULT_MAX_TEXT_TOKENS == 256
    assert params.prompt_encoder == PROMPT_ENCODER_JINJA
    parsed_res = params.resolutions.parsed()
    assert [r.label for r in parsed_res] == [
        "1024x1024",
        "1280x768",
        "768x1280",
        "1344x768",
        "768x1344",
    ]
    assert all(r.width % CANVAS_MULTIPLE == 0 and r.height % CANVAS_MULTIPLE == 0 for r in parsed_res)

    # State row budget: 6.25 GiB unified prefix KV cache (12,800 tokens x 32 layers) + latents + scalars.
    row_bytes = RECIPE.ranks[1].state_row_bytes
    assert (6 << 30) < row_bytes < (7 << 30)
    assert RECIPE.max_images == 3
    assert RECIPE.context == 4096

    # Reject non-32-aligned resolutions and invalid prompt_encoder.
    bad_res = QwenImage21Parameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="1008x1008", spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=2048
        )
    )
    with pytest.raises(UsageError, match="divisible by 32"):
        bad_res.validate(ParameterContext(recipe=RECIPE, checkpoint=turbo))

    bad_encoder = QwenImage21Parameters(prompt_encoder=PROMPT_ENCODER_RAW_TEXT)
    with pytest.raises(UsageError, match="PROMPT_JINJA"):
        bad_encoder.validate(ParameterContext(recipe=RECIPE, checkpoint=turbo))

    # Zero-KV single-GPU planning succeeds on a 96 GiB GPU.
    gpu = Gpu(
        index=0,
        name="RTX PRO 6000",
        uuid="GPU-0",
        total_bytes=96 << 30,
        free_bytes=94 << 30,
        capability=(12, 0),
    )
    fitted = fit(RECIPE, turbo, (gpu,))
    assert fitted.fits
    assert (fitted.pages, fitted.snapshots, fitted.demand_pages, fitted.minimum_pages) == (0, 0, 0, 0)
    planned = plan(RECIPE, turbo, (gpu,), selected=(0,))
    assert (planned.pages, planned.snapshots) == (0, 0)


@pytest.mark.skipif(TURBO_SNAPSHOT is None, reason="cached Qwen-Image-2.1-Turbo snapshot required")
def test_real_checkpoint_prompt_template_drop_idx_and_schedules():
    import jinja2
    from transformers import Qwen3VLProcessor

    processor_dir = TURBO_SNAPSHOT / "processor"
    proc = Qwen3VLProcessor.from_pretrained(TURBO_SNAPSHOT, subfolder="processor")

    # 1. drop_idx matches QwenImage21Pipeline's system message token count (14).
    sys_message = [{"role": "system", "content": [{"type": "text", "text": QWEN_IMAGE_21_SYSTEM_PROMPT}]}]
    expected_sys_tokens = proc.apply_chat_template(sys_message, tokenize=True, return_dict=False)[0]
    drop_idx = compute_drop_idx(processor_dir)
    assert drop_idx == len(expected_sys_tokens) == DEFAULT_DROP_IDX == 14

    # 2. Inline Jinja template renders byte- and token-for-token identical prompts.
    template = jinja2.Template(QWEN_IMAGE_21_CHAT_TEMPLATE)
    pipeline_template = (
        f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{{}}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    raw_tok = Tokenizer.from_file(str(processor_dir / "tokenizer.json"))
    for prompt in [
        "a red fox",
        "A capybara wearing a wizard hat, reading a book by candlelight, oil painting",
        "",
    ]:
        rendered = template.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True)
        expected_str = pipeline_template.format(" " if not prompt else prompt)
        assert rendered == expected_str
        proc_ids = proc(text=[expected_str], padding=True, padding_side="left", return_tensors="pt").input_ids[0].tolist()
        raw_ids = raw_tok.encode(rendered, add_special_tokens=False).ids
        assert raw_ids == proc_ids

    # 3. Turbo fixed sample_sigmas schedule matches FlowMatchEulerDiscreteScheduler bit-for-bit.
    turbo_index = json.loads((TURBO_SNAPSHOT / "model_index.json").read_text(encoding="utf-8"))
    assert tuple(turbo_index["sample_sigmas"]) == TURBO_SAMPLE_SIGMAS
    turbo_sched_cfg = json.loads((TURBO_SNAPSHOT / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
    ours_turbo = build_qwen_image_21_schedule(
        image_seq_len=4096,
        num_steps=len(TURBO_SAMPLE_SIGMAS),
        sample_sigmas=TURBO_SAMPLE_SIGMAS,
        scheduler_config=turbo_sched_cfg,
    )
    ref_turbo = FlowMatchEulerDiscreteScheduler.from_config(turbo_sched_cfg)
    ref_turbo.set_timesteps(
        sigmas=list(TURBO_SAMPLE_SIGMAS),
        mu=calculate_shift(4096, 256, 8192, 0.5, 0.9),
    )
    assert torch.equal(ours_turbo.sigmas, ref_turbo.sigmas)
    assert torch.equal(ours_turbo.timesteps, ref_turbo.timesteps)

    # 4. Base dynamic-shift schedule (shift_terminal=0.02) matches FlowMatchEulerDiscreteScheduler bit-for-bit.
    if BASE_SNAPSHOT is not None:
        base_sched_cfg = json.loads((BASE_SNAPSHOT / "scheduler" / "scheduler_config.json").read_text(encoding="utf-8"))
        ours_base = build_qwen_image_21_schedule(
            image_seq_len=4096,
            num_steps=40,
            sample_sigmas=None,
            scheduler_config=base_sched_cfg,
        )
        ref_base = FlowMatchEulerDiscreteScheduler.from_config(base_sched_cfg)
        ref_base.set_timesteps(
            sigmas=np.linspace(1.0, 1.0 / 40, 40).tolist(),
            mu=calculate_shift(4096, 256, 8192, 0.5, 0.9),
        )
        assert torch.equal(ours_base.sigmas, ref_base.sigmas)
        assert torch.equal(ours_base.timesteps, ref_base.timesteps)


@pytest.mark.parametrize("use_dynamic_shift", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stages_match_upstream_qwen_image_21_pipeline_with_kv_cache(
    tmp_path: Path,
    dtype: torch.dtype,
    use_dynamic_shift: bool,
):
    torch.manual_seed(7)
    tok_dir = tmp_path / "processor"
    _, hf_tok = _build_synthetic_tokenizer(tok_dir)
    processor = _SyntheticProcessor(hf_tok)
    text_encoder, transformer, vae = _build_synthetic_models(vocab_size=64, dtype=dtype)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    text_encoder.to(device)
    transformer.to(device)
    vae.to(device)

    steps = 4
    sample_sigmas = None if use_dynamic_shift else (1.0, 0.85, 0.6, 0.3)
    if use_dynamic_shift:
        scheduler_cfg = {
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "use_dynamic_shifting": True,
            "shift_terminal": 0.02,
            "base_image_seq_len": 256,
            "max_image_seq_len": 8192,
            "base_shift": 0.5,
            "max_shift": 0.9,
            "time_shift_type": "exponential",
        }
    else:
        scheduler_cfg = {
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "use_dynamic_shifting": False,
            "shift_terminal": None,
            "base_image_seq_len": 256,
            "max_image_seq_len": 8192,
            "base_shift": 0.5,
            "max_shift": 0.9,
            "time_shift_type": "exponential",
        }
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
    pipe = QwenImage21Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        processor=processor,
        transformer=transformer,
        sample_sigmas=list(sample_sigmas) if sample_sigmas is not None else None,
    )
    # Match synthetic VAE's 4x spatial compression (real checkpoint uses 16x).
    pipe.vae_scale_factor = int(vae.spatial_compression_ratio)

    drop_idx = compute_drop_idx(tok_dir)
    assert drop_idx == pipe._drop_idx

    width, height = 32, 16  # latent 8x4 = 32 tokens
    max_text_tokens = 32
    bucket_len = 32

    encoder = QwenImage21PrefixEncoder(
        text_encoder, transformer, drop_idx=drop_idx, max_prefix_tokens=max_text_tokens
    ).to(device).eval()
    assert not hasattr(encoder, "visual")
    assert not hasattr(encoder, "lm_head")
    assert not hasattr(encoder, "norm")

    denoiser = QwenImage21Denoiser(
        transformer,
        width=width,
        height=height,
        max_text_tokens=max_text_tokens,
        drop_idx=drop_idx,
        resolutions=((32, 16), (16, 32)),
        num_steps=steps,
        sample_sigmas=sample_sigmas,
        scheduler_config=scheduler_cfg,
        vae_spatial_compression=int(vae.spatial_compression_ratio),
    ).to(device).eval()

    decoder = QwenImage21Decoder(vae, width=width, height=height, squeeze_batch=True).to(device).eval()
    assert not hasattr(decoder, "encoder")
    assert not hasattr(decoder, "quant_conv")

    prompt = "a red fox jumps"
    rendered = pipe.prompt_template_t2i.format(prompt)
    raw_ids = hf_tok.encode(rendered, add_special_tokens=False)
    assert len(raw_ids) <= bucket_len

    init_latents_f32 = philox_normal((1, 32, 4), seed=123, dtype=torch.float32, device=device)

    with torch.no_grad():
        # 1. Verify pre-norm Qwen3-VL hidden states match pipeline._get_qwen_prompt_embeds exactly.
        ref_prompt_embeds, _, _ = pipe._get_qwen_prompt_embeds(prompt, image=None, device=device)
        padded_ids = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
        padded_ids[0, : len(raw_ids)] = torch.tensor(raw_ids, dtype=torch.long, device=device)
        ours_hidden = encoder.encode_text_hidden_states(padded_ids)
        ours_trimmed = ours_hidden[:, drop_idx : len(raw_ids), :]
        hidden_max_diff = (ours_trimmed - ref_prompt_embeds).abs().max().item()
        assert hidden_max_diff <= (1e-5 if dtype == torch.float32 else 2e-2), (
            f"text hidden diff ({dtype}): {hidden_max_diff}"
        )

        # 2. Verify extracted prefix KV cache matches transformer kv_cache_mode="extract".
        ours_prefix_kv = encoder(padded_ids)
        eff_len = len(raw_ids) - drop_idx
        ref_cache = QwenImage21KVCache(len(transformer.transformer_blocks))
        ref_img_mask = torch.cat(
            [
                torch.zeros((1, eff_len), dtype=torch.bool, device=device),
                torch.ones((1, 32 // 4), dtype=torch.bool, device=device),
            ],
            dim=1,
        )
        _ = transformer(
            hidden_states=init_latents_f32.to(dtype),
            timestep=torch.tensor([1.0], dtype=dtype, device=device),
            encoder_hidden_states=ref_prompt_embeds,
            img_shapes=[[(1, 4, 8)]],
            img_mask=ref_img_mask,
            kv_cache=ref_cache,
            kv_cache_mode="extract",
            return_dict=False,
        )
        kv_max_diff = 0.0
        for layer_idx in range(len(transformer.transformer_blocks)):
            ref_k, ref_v = ref_cache.get_layer(layer_idx).get()
            our_k = ours_prefix_kv[:, :eff_len, layer_idx, 0]
            our_v = ours_prefix_kv[:, :eff_len, layer_idx, 1]
            kv_max_diff = max(
                kv_max_diff,
                (our_k - ref_k).abs().max().item(),
                (our_v - ref_v).abs().max().item(),
            )
        assert kv_max_diff <= (1e-5 if dtype == torch.float32 else 5e-2), (
            f"prefix KV diff ({dtype}): {kv_max_diff}"
        )

        # 3. Verify full multi-step denoising against upstream QwenImage21Pipeline(use_kv_cache=True).
        ref_latents = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            latents=init_latents_f32.to(dtype).clone(),
            output_type="latent",
            use_kv_cache=True,
            return_dict=False,
        )[0]

        latents_ours = init_latents_f32.clone()
        text_len_t = torch.tensor([len(raw_ids)], dtype=torch.int32, device=device)
        img_w_t = torch.tensor([width], dtype=torch.int32, device=device)
        img_h_t = torch.tensor([height], dtype=torch.int32, device=device)
        for step_idx in range(steps):
            latents_ours = denoiser(
                latents_ours,
                ours_prefix_kv,
                torch.tensor([step_idx], dtype=torch.int32, device=device),
                text_length=text_len_t,
                image_width=img_w_t,
                image_height=img_h_t,
            )

        latent_max_diff = (latents_ours.float() - ref_latents.float()).abs().max().item()
        assert latent_max_diff <= (1e-4 if dtype == torch.float32 else 5e-2), (
            f"denoised latent diff ({dtype}, dynamic_shift={use_dynamic_shift}): {latent_max_diff}"
        )

        # 4. Verify VAE decoder against upstream QwenImage21Pipeline image decode (RGB channels).
        ref_np = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            latents=init_latents_f32.to(dtype).clone(),
            output_type="np",
            use_kv_cache=True,
            return_dict=False,
        )[0][0]
        ref_rgb_u8 = np.rint(ref_np[:, :, :3] * 255.0).clip(0, 255).astype(np.uint8)

        # Direct decode of identical ref_latents checks decoder parity independent of denoiser BF16 rounding.
        ours_decoded_from_ref = decoder(ref_latents.float()).cpu().numpy()
        assert ours_decoded_from_ref.shape == (height, width, decoder.output_channels)
        assert ours_decoded_from_ref.dtype == np.uint8
        dec_diff = int(
            np.abs(ours_decoded_from_ref[:, :, :3].astype(np.int16) - ref_rgb_u8.astype(np.int16)).max()
        )
        assert dec_diff <= (0 if dtype == torch.float32 else 1), (
            f"VAE decode RGB diff ({dtype}): {dec_diff}"
        )

        # End-to-end RGB check from our denoised latents (FP32 allows 1 LSB at rounding boundaries).
        ours_e2e_rgb = decoder(latents_ours).cpu().numpy()
        e2e_diff = int(np.abs(ours_e2e_rgb[:, :, :3].astype(np.int16) - ref_rgb_u8.astype(np.int16)).max())
        assert e2e_diff <= (1 if dtype == torch.float32 else 5), (
            f"end-to-end RGB diff ({dtype}, dynamic_shift={use_dynamic_shift}): {e2e_diff}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_qwen_image_21_graph_capture_and_multi_slot_replay(tmp_path: Path):
    torch.manual_seed(19)
    tok_dir = tmp_path / "processor"
    tok, _ = _build_synthetic_tokenizer(tok_dir)
    text_encoder, transformer, vae = _build_synthetic_models(vocab_size=64, dtype=torch.bfloat16)

    # Spatial compression 4, patch_size 1 -> 32x16 and 16x32 share 32 tokens; 16x16 has 16 tokens.
    params = QwenImage21Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="32x16,16x32,16x16", spatial_multiple=8, min_side=8, max_side=256
        ),
        steps=4,
        max_text_tokens=64,
    )
    config = PreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)
    sample_sigmas = (1.0, 0.85, 0.6, 0.3)

    prepared = prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
        sample_sigmas=sample_sigmas,
    )
    try:
        assert prepared.completion_token_capacity == 1
        assert "completion_logprobs" not in prepared.buffers
        assert set(prepared.signatures) == {
            "encode_b1_t32",
            "encode_b1_t64",
            "denoise_b1_p32",
            "denoise_b1_p16",
            "decode_b1_32x16",
            "decode_b1_16x32",
            "decode_b1_16x16",
        }
        assert prepared.signatures["decode_b1_32x16"].output_bindings == (
            OutputReadback(buffer_name="rgb_output_32x16", rank_zero_only=True),
        )
        assert prepared.signatures["decode_b1_16x32"].token_capacity == 32
        assert prepared.signatures["decode_b1_16x16"].token_capacity == 16

        # Verify shared transformer weights are not duplicated across encode and denoise modules.
        encode_mod = prepared.forwards["encode_b1_t32"].encoder
        denoise_mod = prepared.forwards["denoise_b1_p32"].denoiser
        assert encode_mod.transformer is denoise_mod.transformer

        zero_starts = {start for start, _ in prepared.export_zero_ranges}
        for name in ("rgb_output_32x16", "rgb_output_16x32", "rgb_output_16x16", "completion_records"):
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
        assert QWEN_IMAGE_21_SYSTEM_PROMPT in server["assets"]["chat_template"]["text"]

        wire_contract = json_format.ParseDict(server["model_contract"], pb.ModelContract())
        decoded = pb.ModelContract()
        decoded.ParseFromString(wire_contract.SerializeToString())
        assert decoded.vocabulary == 0
        assert decoded.input_vocabulary == 64
        assert decoded.iteration_bounds.default_steps == 4
        assert decoded.iteration_bounds.min_steps == 4
        assert decoded.iteration_bounds.max_steps == 4

        wire_frontend = json_format.ParseDict(server["frontend"], pb.FrontendSettings())
        assert wire_frontend.prompt_encoder == pb.PROMPT_JINJA
        assert list(wire_frontend.eos_token_ids) == []

        rendered = (
            f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\na red fox<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prompt_ids = tok.encode(rendered, add_special_tokens=False).ids

        rgb_slot0 = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_32x16",
            slot=0,
            state_row=1,
            generation=10,
            seed=777,
            width=32,
            height=16,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=1,
        )
        assert rgb_slot0.shape == (1, 16, 32, 3)
        assert rgb_slot0.dtype == torch.uint8
        assert rgb_slot0.is_contiguous()

        rgb_slot1_port = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t64",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_16x32",
            slot=1,
            state_row=2,
            generation=11,
            seed=777,
            width=16,
            height=32,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=20,
        )
        assert rgb_slot1_port.shape == (1, 32, 16, 3)

        # Bit-exact repeatability across slots for identical prompt + seed.
        rgb_slot1_repeat = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_32x16",
            slot=1,
            state_row=2,
            generation=12,
            seed=777,
            width=32,
            height=16,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=40,
        )
        assert torch.equal(rgb_slot0, rgb_slot1_repeat)

        rgb_other_seed = _run_captured_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_32x16",
            slot=0,
            state_row=1,
            generation=13,
            seed=778,
            width=32,
            height=16,
            steps=4,
            prompt_tokens=prompt_ids,
            start_seq=60,
        )
        assert not torch.equal(rgb_slot0, rgb_other_seed)
    finally:
        prepared.close()


_EXPORT_HELPER = r'''
import copy
import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.qwen_image_21.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    QWEN_IMAGE_21_SYSTEM_PROMPT,
    QwenImage21Parameters,
)


def build_tokenizer(tok_dir: Path) -> Tokenizer:
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "<|image_pad|>": 4,
        "system": 5,
        "user": 6,
        "assistant": 7,
        "Comprehend": 8,
        "and": 9,
        "analyze": 10,
        "the": 11,
        "provided": 12,
        "prompt.": 13,
        "a": 14,
        "red": 15,
        "fox": 16,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|endoftext|>"])
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "clean_up_tokenization_spaces": False,
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>", "<|image_pad|>"],
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tok


def replay_captured_python(prepared, *, prompt_ids, slot, state_row, seed, width, height, steps):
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
    torch.cuda.synchronize(device)

    for step_idx in range(steps):
        bufs["frame_index"].fill_((step_idx + 1) % 2)
        bufs["submission_sequence"].fill_(step_idx + 2)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs["denoise_b1_p32"].replay()
        torch.cuda.synchronize(device)

    bufs["frame_index"].fill_((steps + 1) % 2)
    bufs["submission_sequence"].fill_(steps + 2)
    decode_name = f"decode_b1_{width}x{height}"
    prepared.graphs[decode_name].replay()
    torch.cuda.synchronize(device)
    out_name = prepared.signatures[decode_name].output_bindings[0].buffer_name
    return bufs[out_name][0].cpu().numpy().copy()


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_text = "a red fox"
    steps = 4
    sample_sigmas = (1.0, 0.85, 0.6, 0.3)

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    tok_dir = out_dir / "processor"
    tok = build_tokenizer(tok_dir)
    rendered = (
        f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    prompt_ids = tok.encode(rendered, add_special_tokens=False).ids

    torch.manual_seed(41)
    dtype = torch.bfloat16
    text_encoder = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 6,
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [1, 1, 1], "rope_type": "default"},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 24,
                "deepstack_visual_indexes": [0],
            },
        )
    ).to(dtype=dtype).eval()
    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=4,
        out_channels=4,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=4,
        context_in_dim=24,
        mlp_ratio=2,
        axes_dims_rope=(4, 6, 6),
        eps=1e-6,
        causal_condition=True,
    ).to(dtype=dtype).eval()
    vae = AutoencoderKLQwenImage21(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.1, 0.9, 1.2, 0.8],
        is_residual=True,
        in_channels=4,
        out_channels=4,
        patch_size=None,
        scale_factor_temporal=2,
        scale_factor_spatial=4,
    ).to(dtype=dtype).eval()

    ref_text_encoder = copy.deepcopy(text_encoder)
    ref_transformer = copy.deepcopy(transformer)
    ref_vae = copy.deepcopy(vae)

    params = QwenImage21Parameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="32x16,16x32", spatial_multiple=8, min_side=8, max_side=256
        ),
        steps=steps,
        max_text_tokens=64,
    )
    config = PreparationConfig(parameters=params, context=64, device=0, dtype=dtype, retain_graphs=True)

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
                text_buckets=(32, 64),
                sample_sigmas=sample_sigmas,
            )
        with prepared:
            export_core(
                prepared, images, storage, core_dir,
                options={}, publisher=pub, staging=staging_dir,
            )

    # Replay captured Python CUDA graphs after export finishes so CUPTI only tracks export cubins.
    ref_prepared = prepare_from_modules(
        text_encoder=ref_text_encoder,
        transformer=ref_transformer,
        vae=ref_vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
        sample_sigmas=sample_sigmas,
    )
    try:
        ref_slot0_777 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=0, state_row=1, seed=777, width=32, height=16, steps=steps
        )
        ref_slot1_778 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=1, state_row=2, seed=778, width=32, height=16, steps=steps
        )
        ref_port_777 = replay_captured_python(
            ref_prepared, prompt_ids=prompt_ids, slot=0, state_row=1, seed=777, width=16, height=32, steps=steps
        )
    finally:
        ref_prepared.close()

    np.save(out_dir / "ref_777.npy", ref_slot0_777)
    np.save(out_dir / "ref_778.npy", ref_slot1_778)
    np.save(out_dir / "ref_port_777.npy", ref_port_777)

    meta = {
        "core_dir": str(core_dir),
        "publisher_json": str(pub_file),
        "fingerprint": fingerprint,
        "size": "32x16",
        "portrait_size": "16x32",
        "resolutions": ["32x16", "16x32"],
        "steps": steps,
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
def test_qwen_image_21_e2e_export_inspect_and_native_flare_serve(tmp_path: Path):
    helper_path = tmp_path / "export_qwen_image_21.py"
    helper_path.write_text(_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "qwen_image_21"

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

    # 1. Verify `flare inspect --json --all` on the exported core.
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

    # 2. Launch native `flare run` and test `/v1/models` + `/v1/images/generations`.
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
        assert flare_meta["steps"] == {"default": steps, "min": steps, "max": steps}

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
        max_abs_diff = int(np.abs(served_png.astype(np.int16) - ref_777.astype(np.int16)).max())
        assert max_abs_diff == 0, f"PNG max_abs_diff vs captured Python replay: {max_abs_diff}"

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

        # Portrait aspect ratio sharing denoise_b1_p32: bit-exact comparison.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": portrait_size,
                "output_format": "webp",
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
        assert int(
            np.abs(_decode_b64_image(comp_data["b64_json"]).astype(np.int16) - ref_777.astype(np.int16)).max()
        ) == 0
    finally:
        if server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)
        stdout, stderr = server_proc.communicate(timeout=20)

    assert server_proc.returncode == 0, (
        f"flare run did not exit cleanly on SIGTERM (code {server_proc.returncode})\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )


def test_qwen_image_21_decoder_rgba_channel_selection():
    def _make_vae(out_channels: int) -> AutoencoderKLQwenImage21:
        return AutoencoderKLQwenImage21(
            base_dim=8,
            decoder_base_dim=8,
            z_dim=4,
            dim_mult=[1, 2, 2],
            num_res_blocks=1,
            attn_scales=[],
            temperal_downsample=[False, True],
            latents_mean=[0.1, -0.2, 0.3, -0.4],
            latents_std=[1.1, 0.9, 1.2, 0.8],
            is_residual=True,
            in_channels=out_channels,
            out_channels=out_channels,
            patch_size=None,
            scale_factor_temporal=2,
            scale_factor_spatial=4,
        ).eval()

    torch.manual_seed(0)
    vae4 = _make_vae(4)
    vae3 = _make_vae(3)
    # Unpacked latents: width=32, height=16, spatial_compression=4 -> 8x4 = 32 tokens, z_dim=4.
    latents = torch.randn(1, 32, 4, dtype=torch.float32)

    with torch.no_grad():
        dec4_auto = QwenImage21Decoder(vae4, width=32, height=16, squeeze_batch=True, rgba=None)
        assert dec4_auto.output_channels == 4
        out4 = dec4_auto(latents)
        assert out4.shape == (16, 32, 4)
        assert out4.dtype == torch.uint8
        assert out4.is_contiguous()

        dec4_rgb = QwenImage21Decoder(vae4, width=32, height=16, squeeze_batch=True, rgba=False)
        assert dec4_rgb.output_channels == 3
        out4_rgb = dec4_rgb(latents)
        assert out4_rgb.shape == (16, 32, 3)
        assert out4_rgb.dtype == torch.uint8

        dec3_auto = QwenImage21Decoder(vae3, width=32, height=16, squeeze_batch=True, rgba=None)
        assert dec3_auto.output_channels == 3
        out3 = dec3_auto(latents)
        assert out3.shape == (16, 32, 3)
        assert out3.dtype == torch.uint8

    with pytest.raises(ValueError, match="requires 4 VAE output channels"):
        QwenImage21Decoder(vae3, width=32, height=16, squeeze_batch=True, rgba=True)


def test_qwen_image_21_chat_template_renders_t2i_and_multiref_edit():
    import jinja2

    template = jinja2.Template(QWEN_IMAGE_21_CHAT_TEMPLATE)
    t2i = template.render(messages=[{"role": "user", "content": "a red fox"}], add_generation_prompt=True)
    assert t2i == (
        f"<|im_start|>system\n{QWEN_IMAGE_21_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\na red fox<|im_end|>\n<|im_start|>assistant\n"
    )
    edit1 = template.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "text", "text": "make blue"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert "<image1><|vision_start|><|image_pad|><|vision_end|>make blue<|im_end|>" in edit1
    edit2 = template.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "a"}},
                    {"type": "image_url", "image_url": {"url": "b"}},
                    {"type": "text", "text": "combine them"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert (
        "<image1><|vision_start|><|image_pad|><|vision_end|> "
        "<image2><|vision_start|><|image_pad|><|vision_end|>combine them"
    ) in edit2


@pytest.mark.parametrize("num_refs", [1, 2])
def test_qwen_image_21_edit_prefix_and_denoiser_match_upstream_transformer(num_refs: int):
    """Verify multi-ref 4x expansion, max(H, W) RoPE cursor, block-causal KV, and [target, prefix] attention."""
    torch.manual_seed(11)
    text_encoder = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 6,
                "max_position_embeddings": 256,
                "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 1]},
            },
            vision_config={
                "depth": 2,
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
    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=4,
        out_channels=4,
        num_layers=2,
        attention_head_dim=8,
        num_attention_heads=2,
        context_in_dim=24,
        mlp_ratio=2,
        axes_dims_rope=(2, 4, 2),
        causal_condition=True,
    ).eval()

    # Build a synthetic sequence with 14 system tokens + 1 or 2 refs (each 2x2=4 latent tokens = 1 ViT token) + text.
    drop_idx = 14
    max_vit_tokens = 2
    max_ref_tokens = 8
    dit_prefix_cap = 64
    max_vlm_tokens = 32
    sys_ids = [2, 5, 8, 9, 10, 11, 12, 13, 3, 1, 2, 6, 1, 1]  # 14 tokens.
    user_ids = [4, 4, 14, 4, 4, 15, 3] if num_refs == 2 else [4, 4, 14, 15, 3]
    raw_len_val = len(sys_ids) + len(user_ids)
    raw_ids = torch.zeros((max_vlm_tokens,), dtype=torch.long)
    raw_ids[:raw_len_val] = torch.tensor(sys_ids + user_ids, dtype=torch.long)
    raw_vis_idx = torch.full((max_vlm_tokens,), -1, dtype=torch.int32)
    raw_vis_idx[drop_idx : drop_idx + 2] = torch.tensor([0, 1], dtype=torch.int32)
    if num_refs == 2:
        raw_vis_idx[drop_idx + 3 : drop_idx + 5] = torch.tensor([2, 3], dtype=torch.int32)

    vit_features = torch.randn((3, max_vit_tokens, 2 * 24))
    vit_grid = torch.zeros((3, 2), dtype=torch.int32)
    vit_grid[:num_refs] = torch.tensor([1, 1], dtype=torch.int32)
    vae_latents = torch.randn((3, max_ref_tokens, 4))
    vae_grid = torch.zeros((3, 2), dtype=torch.int32)
    vae_grid[:num_refs] = torch.tensor([2, 2], dtype=torch.int32)
    raw_features = torch.zeros((3,), dtype=torch.int32)
    raw_features[:num_refs] = 2

    prefix_encoder = QwenImage21PrefixEncoder(
        text_encoder,
        transformer,
        drop_idx=drop_idx,
        max_prefix_tokens=dit_prefix_cap,
        max_images=3,
        max_vit_tokens=max_vit_tokens,
        image_token_id=4,
        num_deepstack=1,
    ).eval()
    prefix_kv, eff_len, target_frame_pos = prefix_encoder.encode_edit_prefix(
        raw_ids,
        torch.tensor([raw_len_val], dtype=torch.int32),
        raw_vis_idx,
        torch.tensor([num_refs], dtype=torch.int32),
        vit_features,
        vit_grid,
        vae_latents,
        vae_grid,
        raw_features,
        max_vlm_tokens=max_vlm_tokens,
        dit_prefix_cap=dit_prefix_cap,
    )
    # 1 ref: 4 image + 3 text = 7; 2 refs: 4 + 1 + 4 + 2 = 11.
    expected_prefix = 7 if num_refs == 1 else 11
    assert int(eff_len.item()) == expected_prefix
    # Text advances by 1 per token; each 2x2 image block advances frame cursor by max(2, 2) = 2.
    expected_target_pos = (3 + 2) if num_refs == 1 else (3 + 4)
    assert int(target_frame_pos.item()) == expected_target_pos

    # Run reference QwenImage21Transformer2DModel directly on the same compacted VLM embeddings.
    vlm_compacted = [4, 14, 15, 3] if num_refs == 1 else [4, 14, 4, 15, 3]
    vlm_full = torch.tensor([sys_ids + vlm_compacted], dtype=torch.long)
    pos_1d = torch.arange(vlm_full.shape[1], dtype=torch.long)
    vlm_hidden = prefix_encoder._run_qwen3vl_multimodal(
        vlm_full[0],
        torch.tensor([vlm_full.shape[1]], dtype=torch.int32),
        pos_1d.unsqueeze(0).expand(3, -1).contiguous(),
        torch.tensor(
            [-1] * drop_idx
            + ([0, -1, -1, -1] if num_refs == 1 else [0, -1, max_vit_tokens, -1, -1]),
            dtype=torch.int64,
        ),
        vit_features.reshape(3 * max_vit_tokens, 2 * 24),
    )[:, drop_idx:]

    target_latents = torch.randn((1, 4, 4))
    ref_cat = torch.cat([vae_latents[i : i + 1, :4] for i in range(num_refs)], dim=1)
    joint_latents = torch.cat((ref_cat, target_latents), dim=1)
    img_mask = torch.tensor(
        [[True, False, False, False, True] if num_refs == 1 else [True, False, True, False, False, True]],
        dtype=torch.bool,
    )
    img_shapes = [[*([(1, 2, 2)] * num_refs), (1, 2, 2)]]

    denoiser = QwenImage21Denoiser(
        transformer,
        width=32,
        height=32,
        max_text_tokens=max_vlm_tokens,
        max_prefix_tokens=dit_prefix_cap,
        drop_idx=drop_idx,
        num_steps=4,
    ).eval()
    t_val = denoiser.schedule.timestep_at(0)
    with torch.no_grad():
        ref_out = transformer(
            hidden_states=joint_latents,
            encoder_hidden_states=vlm_hidden,
            timestep=t_val.expand(1) / 1000.0,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0][:, -4:]
        ours_out = denoiser.predict_velocity(
            target_latents,
            prefix_kv,
            0,
            effective_prefix_len=eff_len,
            target_frame_pos=target_frame_pos,
        )
    torch.testing.assert_close(ours_out, ref_out, atol=1e-5, rtol=1e-5)


def test_qwen_image_21_vision_encoder_and_state_offsets():
    """Verify QwenImage21VisionEncoder appends opaque alpha for 4-ch VAE and validates sequential offsets."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
        PreparedQwenImage21VisionGeneration,
        QwenImage21VisionEncoder,
        QwenImage21VisionInputs,
        QwenImage21VisionState,
    )

    torch.manual_seed(3)
    visual = Qwen3VLVisionModel(
        Qwen3VLVisionConfig(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=24,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        )
    ).eval()
    vae = AutoencoderKLQwenImage21(
        base_dim=8,
        decoder_base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True],
        in_channels=4,
        out_channels=4,
        is_residual=True,
        patch_size=None,
        scale_factor_temporal=2,
        scale_factor_spatial=16,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    ).eval()
    enc = QwenImage21VisionEncoder(
        visual,
        vae,
        patch_capacity=16,
        condition_canvases=((32, 32),),
        vit_patch_capacity=4,
        max_ref_tokens=64,
    ).eval()
    inputs = QwenImage21VisionInputs.allocate("cpu", max_patches=16, pixel_width=1536)
    state = QwenImage21VisionState.allocate(
        feature_slots=1,
        request_slots=2,
        device="cpu",
        max_images=2,
        dtype=torch.float32,
        max_vit_tokens=1,
        packed_vit_width=2 * 24,
        max_ref_tokens=64,
        latent_channels=4,
    )
    completion = torch.zeros((1, 2, COMPLETION_RECORD_FIELDS), dtype=torch.int64)
    prep = PreparedQwenImage21VisionGeneration(
        enc,
        inputs,
        state,
        completion_records=completion,
        frame_index=torch.zeros((1,), dtype=torch.int32),
        submission_sequence=torch.ones((1,), dtype=torch.int64),
        slots=2,
        features_per_request=4,
    )

    def fill_upload(slot: int, gen: int, offset: int) -> None:
        inputs.vision_slot.fill_(slot)
        inputs.vision_generation.fill_(gen)
        inputs.vision_num_patches.fill_(4)
        inputs.vision_cu_seqlens[0] = 0
        inputs.vision_cu_seqlens[1] = 4
        inputs.vision_feature_offset.fill_(offset)
        inputs.vision_pixel_values.zero_()
        inputs.vision_interpolation_indices.zero_()
        inputs.vision_interpolation_weights.zero_()
        inputs.vision_interpolation_weights[:4, 0] = 1.0
        for idx in range(4):
            inputs.vision_position_ids[idx, 0] = idx // 2
            inputs.vision_position_ids[idx, 1] = idx % 2
        state.feature_slot.fill_(0)

    # First image accepted at offset 0.
    fill_upload(0, 1, 0)
    prep()
    assert int(state.image_count[0].item()) == 1
    assert int(state.count[0].item()) == 1
    assert int(completion[0, 0, 5].item()) == STATUS_RUNNING

    # Bad offset (2 instead of 1) rejected.
    fill_upload(0, 1, 2)
    prep()
    assert int(state.image_count[0].item()) == 1
    assert int(completion[0, 0, 5].item()) != STATUS_RUNNING

    # Second image accepted at sequential offset 1.
    fill_upload(0, 1, 1)
    prep()
    assert int(state.image_count[0].item()) == 2
    assert int(state.count[0].item()) == 2
    assert int(completion[0, 0, 5].item()) == STATUS_RUNNING
    assert torch.isfinite(state.vae_latents[0, :2]).all()
    assert torch.isfinite(state.vit_features[0, :2]).all()
