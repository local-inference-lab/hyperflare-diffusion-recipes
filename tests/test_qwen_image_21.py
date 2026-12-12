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
    assert params.quantization == "bf16"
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

    # State row budget: 128 MiB prefix KV cache + 1 MiB latents + aligned scalars.
    row_bytes = RECIPE.ranks[1].state_row_bytes
    assert (128 << 20) < row_bytes < (130 << 20)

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

    bad_quant = QwenImage21Parameters(quantization="int4")
    with pytest.raises(UsageError, match="quantization"):
        bad_quant.validate(ParameterContext(recipe=RECIPE, checkpoint=turbo))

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
        assert ours_decoded_from_ref.shape == (height, width, 3)
        assert ours_decoded_from_ref.dtype == np.uint8
        dec_diff = int(
            np.abs(ours_decoded_from_ref.astype(np.int16) - ref_rgb_u8.astype(np.int16)).max()
        )
        assert dec_diff <= (0 if dtype == torch.float32 else 1), (
            f"VAE decode RGB diff ({dtype}): {dec_diff}"
        )

        # End-to-end RGB check from our denoised latents (FP32 allows 1 LSB at rounding boundaries).
        ours_e2e_rgb = decoder(latents_ours).cpu().numpy()
        e2e_diff = int(np.abs(ours_e2e_rgb.astype(np.int16) - ref_rgb_u8.astype(np.int16)).max())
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


def test_qwen_image_21_denoiser_uses_additive_float_sdpa_key_mask(monkeypatch):
    """QwenImage21Denoiser passes a zero-copy additive float key mask rather than bool to SDPA."""
    import torch.nn.functional as F

    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=16,
        out_channels=16,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=2,
        context_in_dim=32,
        mlp_ratio=2,
        axes_dims_rope=(8, 12, 12),
    ).eval()
    denoiser = QwenImage21Denoiser(
        transformer,
        width=64,
        height=64,
        max_text_tokens=16,
        drop_idx=4,
        num_steps=2,
        sample_sigmas=(1.0, 0.5),
        vae_spatial_compression=16,
    ).eval()

    captured_masks: list[tuple[torch.dtype, tuple[int, ...], tuple[int, ...], torch.Tensor]] = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(query, key, value, attn_mask=None, **kwargs):
        if attn_mask is not None:
            captured_masks.append((attn_mask.dtype, tuple(attn_mask.shape), tuple(attn_mask.stride()), attn_mask.detach().clone()))
        return orig_sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)
    torch.manual_seed(7)
    latents = torch.randn(1, denoiser.num_image_tokens, denoiser.latent_channels, dtype=torch.float32)
    prefix_kv = torch.randn(
        1, 16, len(transformer.transformer_blocks), 2, transformer.config.num_attention_heads, transformer.config.attention_head_dim
    )
    text_length = torch.tensor([9], dtype=torch.int32)  # effective prefix len = 9 - 4 = 5

    with torch.no_grad():
        vel_additive = denoiser.predict_velocity(latents, prefix_kv, 0, text_length=text_length)

    assert len(captured_masks) == len(transformer.transformer_blocks)
    for mask_dtype, mask_shape, mask_stride, mask_tensor in captured_masks:
        assert mask_dtype == latents.dtype
        assert mask_dtype != torch.bool
        assert mask_shape == (1, 1, denoiser.num_image_tokens, 16 + denoiser.num_image_tokens)
        assert mask_stride[2] == 0, "query axis must be a zero-copy broadcast view"
        row = mask_tensor[0, 0, 0]
        assert torch.all(row[:5] == 0.0)
        assert torch.all(torch.isneginf(row[5:16]))
        assert torch.all(row[16:] == 0.0)

    # Verify exact numerical parity against boolean-mask SDPA.
    def bool_mask_sdpa(query, key, value, attn_mask=None, **kwargs):
        if attn_mask is not None:
            attn_mask = attn_mask == 0.0
        return orig_sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", bool_mask_sdpa)
    with torch.no_grad():
        vel_bool = denoiser.predict_velocity(latents, prefix_kv, 0, text_length=text_length)

    torch.testing.assert_close(vel_additive, vel_bool, atol=1e-6, rtol=1e-6)


def test_qwen_image_21_mxfp8_predicate_and_bootstrap_wiring(monkeypatch, tmp_path):
    """Qwen-Image-2.1 MXFP8 quantization selects block attention/SwiGLU linears and wires pool metadata."""
    from types import SimpleNamespace
    import torch.nn as nn

    from hyperflare_diffusion_recipes.components import mxfp8 as mxfp8_mod
    from hyperflare_diffusion_recipes.recipes.qwen_image_21 import bootstrap as q_boot
    from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import QwenImage21Parameters

    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=64,
        out_channels=64,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        context_in_dim=128,
        mlp_ratio=3,
        axes_dims_rope=(8, 12, 12),
    )
    selected = sorted(
        name
        for name, mod in transformer.named_modules()
        if isinstance(mod, nn.Linear) and q_boot.is_qwen_image_21_quantized_linear_name(name)
    )
    # 2 transformer blocks x 7 projections (to_q, to_k, to_v, to_out.0, img_mlp.{proj,out,gate_layer}).
    assert len(selected) == 14
    assert all(name.startswith("transformer_blocks.") for name in selected)
    for excluded in (
        "time_text_embed.timestep_embedder.linear_1",
        "txt_in.in_layer",
        "img_in",
        "modulation.1",
        "norm_out.linear",
        "proj_out",
    ):
        assert not q_boot.is_qwen_image_21_quantized_linear_name(excluded)

    qwen3_vl = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(
            text_config={
                "vocab_size": 64,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "rope_scaling": {"mrope_section": [4, 6, 6]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 128,
            },
        )
    )
    vae = AutoencoderKLQwenImage21(
        base_dim=8,
        z_dim=64,
        dim_mult=[1, 1],
        num_res_blocks=1,
        temperal_downsample=[False],
        patch_size=2,
    )

    class _FakePool:
        def __init__(self, device, *, initial_bytes, core_storage=None):
            self.device = device
            self.nbytes = int(initial_bytes)
            self.buffer = torch.empty((256,), dtype=torch.uint8)
            self.core_storage = core_storage

    recorded: dict[str, object] = {}

    def _fake_quantize(module, *, workspace_pool, predicate=None, core_storage=None):
        del workspace_pool, core_storage
        matched = [
            name
            for name, mod in module.named_modules()
            if isinstance(mod, nn.Linear)
            and mod.in_features % 32 == 0
            and (predicate is None or predicate(name, mod))
        ]
        recorded["matched"] = matched
        return len(matched)

    def _fake_prepare_diffusion_model(**kwargs):
        recorded["prepare_kwargs"] = kwargs
        if recorded.get("force_realloc"):
            kwargs["extra_resources"][-1].buffer = torch.empty((512,), dtype=torch.uint8)
        return SimpleNamespace(memory_report={})

    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(mxfp8_mod, "MXFP8WorkspacePool", _FakePool)
    monkeypatch.setattr(mxfp8_mod, "quantize_module_linears_to_mxfp8", _fake_quantize)
    monkeypatch.setattr(q_boot, "prepare_diffusion_frontend_and_assets", lambda *_a, **_kw: ({}, {}))
    monkeypatch.setattr(q_boot, "prepare_diffusion_model", _fake_prepare_diffusion_model)

    bf16_cfg = q_boot.PreparationConfig(
        parameters=QwenImage21Parameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="256x256", spatial_multiple=32, min_side=256, max_side=2048
            ),
            quantization="bf16",
        ),
    )
    bf16_prepared = q_boot.prepare_from_modules(
        text_encoder=qwen3_vl,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tmp_path,
        config=bf16_cfg,
        drop_idx=4,
    )
    assert bf16_prepared.memory_report["quantization"] == "bf16"
    assert "matched" not in recorded
    assert recorded["prepare_kwargs"]["identity"] is None
    assert recorded["prepare_kwargs"]["zero_ranges_extra"] == ()

    mxfp8_cfg = q_boot.PreparationConfig(
        parameters=QwenImage21Parameters(
            resolutions=DiffusionResolutionsParameters(
                catalog="256x256", spatial_multiple=32, min_side=256, max_side=2048
            ),
            quantization="mxfp8",
        ),
    )
    mxfp8_prepared = q_boot.prepare_from_modules(
        text_encoder=qwen3_vl,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tmp_path,
        config=mxfp8_cfg,
        drop_idx=4,
    )
    assert mxfp8_prepared.memory_report["quantization"] == "mxfp8"
    assert mxfp8_prepared.memory_report["mxfp8_quantized_linears"] == 14
    assert mxfp8_prepared.memory_report["mxfp8_workspace_bytes"] >= (4 << 20)
    prep_kw = recorded["prepare_kwargs"]
    assert prep_kw["identity"] is not None
    assert len(prep_kw["zero_ranges_extra"]) == 1
    assert isinstance(prep_kw["extra_resources"][-1], _FakePool)
    assert prep_kw["zero_ranges_extra"][0] is prep_kw["extra_resources"][-1].buffer

    # Fail closed if warmup reallocates the workspace buffer.
    recorded["force_realloc"] = True
    with pytest.raises(RuntimeError, match="reallocated"):
        q_boot.prepare_from_modules(
            text_encoder=qwen3_vl,
            transformer=transformer,
            vae=vae,
            tokenizer_dir=tmp_path,
            config=mxfp8_cfg,
            drop_idx=4,
        )

    # Fail closed if zero linears match quantization.
    recorded["force_realloc"] = False
    monkeypatch.setattr(mxfp8_mod, "quantize_module_linears_to_mxfp8", lambda *_a, **_kw: 0)
    with pytest.raises(ValueError, match="matched zero"):
        q_boot.prepare_from_modules(
            text_encoder=qwen3_vl,
            transformer=transformer,
            vae=vae,
            tokenizer_dir=tmp_path,
            config=mxfp8_cfg,
            drop_idx=4,
        )
