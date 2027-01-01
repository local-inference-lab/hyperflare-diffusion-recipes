# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU MiniMax-H3 joint audio-video (`/v1/videos`) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` supporting both text-to-video+audio
(`T2VA`) and first-frame image-to-video+audio (`FL2VA` via `input_reference`) with:

- Optional `VISION` graphs (`vision_p*`) running `Qwen3VLVisionModel` (deepstack layers
  `8, 16, 24`) and single-frame tiled `AutoencoderKLMiniMaxH3.encode` directly on Helios
  `ImageLayoutKind::Qwen` patches.
- `DIFFUSION_ENCODE` graphs (`encode_b1_t*`) running the first 50 pre-final-norm
  `Qwen3-VL` text decoder layers (online FlashInfer MXFP8 in `--quantization mxfp8`)
  with 3-D mRoPE and deepstack injection, followed by hoisted `context_embedder` and
  2-layer `token_refiner` in BF16.
- `DIFFUSION_DENOISE` graphs (`denoise_b1_p*`) consolidated per
  `(video_tokens, audio_rows, keyframe_tokens)` profile, running 50
  `MiniMaxH3TransformerBlock`s (online FlashInfer MXFP8 `attn`/`ff`, BF16 `adaln_proj`,
  selectable SM120 attention via `--attention {skip-sparse,trtllm,sa3}`) and in-graph
  dual rectified-flow Euler `"blend"` schedules (`flow_shift` auto `-1.0` -> `6.0` at
  4 steps / `12.0` otherwise, `audio_flow_shift` default `3.0`).
- `DIFFUSION_DECODE` graphs (`decode_b1_{W}x{H}x{F}`) co-emitting `VIDEO_NV12_U8`
  (24 fps BT.709 limited-range NV12) and `AUDIO_PCM_F32` (32 kHz stereo float32 PCM).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3Transformer3DModel,
)
from ignition.components.capacity import image_capacity, request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    ImageProcessorSpec,
    PromptEncoder,
    frontend_assets,
    image_settings,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    MODULE_BUFFER_FIELDS,
    WeightDeclaration,
    declare_weights,
)
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionRotaryEmbedding,
)

from hyperflare_diffusion_recipes.components.cosmos3_vision import Cosmos3VisionInputs
from hyperflare_diffusion_recipes.components.mxfp8 import (
    FlashInferMXFP8Linear,
    quantize_module_linears_to_flashinfer_mxfp8,
)
from hyperflare_diffusion_recipes.components.nv12 import zero_kv_media_server_config
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionSession,
    register_module_numeric_buffers,
    register_numeric_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import VideoVariant
from hyperflare_diffusion_recipes.recipes.minimax_h3.model import (
    MiniMaxH3AudioVideoDecoder,
    MiniMaxH3Denoiser,
    MiniMaxH3TextEncoder,
    MiniMaxH3VisionEncoder,
    MiniMaxH3VisionState,
    PreparedMiniMaxH3VisionGeneration,
    fold_minimax_audio_decoder_and_drop_encoder,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3.recipe import (
    ATTENTION_CHOICES,
    AUDIO_CHANNELS,
    AUDIO_HOP_LENGTH,
    AUDIO_LATENTS_PER_SECOND,
    AUDIO_SAMPLE_RATE,
    DEFAULT_AUDIO_FLOW_SHIFT,
    DEFAULT_FLOW_SHIFT,
    DEFAULT_QUANTIZATION,
    KEYFRAME_ENCODE_SEED,
    KEYFRAME_NOISE_AUG,
    MAX_FLOW_SHIFT,
    MAX_STEPS,
    MIN_FLOW_SHIFT,
    MIN_FLOW_SHIFT_PARAM,
    MIN_STEPS,
    MINIMAX_H3_CHAT_TEMPLATE,
    MINIMAX_H3_REPOSITORY,
    NVENC_RESERVE_BYTES,
    QUANTIZATION_CHOICES,
    RECIPE,
    TEXT_ENCODER_LAYER,
    VIDEO_FPS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_POSITION_EMBEDDINGS,
    MiniMaxH3Parameters,
    encode_input_buckets,
    max_conditioning_tokens,
    video_variant_audio_rows,
    video_variant_audio_samples,
    video_variant_video_tokens,
)

_ENCODE_INPUTS_WITH_VISION: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
    "prefill_positions",
    "vision_token_indices",
    "vision_feature_slot",
)
_ENCODE_INPUTS_TEXT_ONLY: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
)
_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "diffusion_step_index",
    "flow_shift",
    "audio_flow_shift",
)
_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
)

_DIT_FP32_PREFIXES: tuple[str, ...] = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "rope",
)

_QWEN3_VL_OPTIONAL_PROCESSOR_FIELDS: dict[str, Any] = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}


def _extract_minimax_h3_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image
    return {
        "min_pixels": VISION_MIN_PIXELS,
        "max_pixels": VISION_MAX_PIXELS,
        "position_side": 48,
        "image_token_id": int(model["image_token_id"]),
        "video_token_id": int(model["video_token_id"]),
    }


MINIMAX_H3_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="MiniMax-H3",
    image_processor_fields={
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields=_QWEN3_VL_OPTIONAL_PROCESSOR_FIELDS,
    size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
    model_fields={"model_type": "qwen3_vl"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": VISION_POSITION_EMBEDDINGS,
    },
    extract=_extract_minimax_h3_image_payload,
)


def is_minimax_h3_text_mxfp8_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned `language_model.layers.*` linear projections."""
    return (
        module_name.startswith("layers.")
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def is_minimax_h3_dit_mxfp8_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned `transformer_blocks.*.(attn|ff).*` projections (excluding AdaLN)."""
    return (
        module_name.startswith("transformer_blocks.")
        and ".adaln_proj." not in module_name
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def _is_dit_fp32_module(module_path: str) -> bool:
    return any(
        module_path == prefix or module_path.startswith(f"{prefix}.")
        for prefix in _DIT_FP32_PREFIXES
    )


def _discover_component_safetensors(component_dir: Path) -> list[Path]:
    """Resolve ordered safetensors shard paths inside a Transformers or Diffusers component directory."""
    for index_name in (
        "diffusion_pytorch_model.safetensors.index.json",
        "model.safetensors.index.json",
    ):
        index_path = component_dir / index_name
        if index_path.is_file():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            if not shard_names:
                raise FileNotFoundError(f"safetensors index {index_path} lists no weight shards")
            shards = [component_dir / name for name in shard_names]
            missing = [str(p) for p in shards if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"missing safetensors shard(s) in {component_dir}: {missing}")
            return shards

    for single_name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        single_file = component_dir / single_name
        if single_file.is_file():
            return [single_file]

    discovered = sorted(component_dir.glob("*.safetensors"))
    if not discovered:
        raise FileNotFoundError(f"no .safetensors files found in {component_dir}")
    return discovered


def _normalize_qwen3_vl_checkpoint_key(
    raw_key: str,
    *,
    output_layer: int,
    enable_vision: bool,
) -> str | None:
    """Map Qwen3-VL safetensors keys onto `Qwen3VLForConditionalGeneration` while dropping unused tail layers."""
    if raw_key.startswith(("lm_head.", "model.language_model.lm_head.", "language_model.lm_head.")):
        return None
    if raw_key.startswith("visual."):
        key = f"model.{raw_key}"
    elif raw_key.startswith(("model.visual.", "model.language_model.")):
        key = raw_key
    elif raw_key.startswith("model."):
        key = f"model.language_model.{raw_key.removeprefix('model.')}"
    elif raw_key.startswith(("embed_tokens.", "layers.", "norm.")):
        key = f"model.language_model.{raw_key}"
    else:
        key = raw_key

    if key.startswith("model.visual.") and not enable_vision:
        return None
    if key.startswith("model.language_model.norm."):
        return None
    if key.startswith("model.language_model.layers."):
        rest = key.removeprefix("model.language_model.layers.")
        layer_str, _, _ = rest.partition(".")
        if layer_str.isdigit() and int(layer_str) >= output_layer:
            return None
    return key


def _materialize_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
    use_persistent: bool = True,
) -> torch.Tensor:
    contiguous = src.detach().to(dtype=dtype).contiguous()
    if use_persistent and core_storage is not None and device.type == "cuda":
        dst = persistent_empty(contiguous.shape, dtype, device)
        dst.copy_(contiguous)
        return dst
    return contiguous.to(device=device)


def _move_module_persistent(
    module: nn.Module,
    *,
    device: torch.device,
    core_storage: Any,
) -> None:
    """Materialize unquantized parameters into persistent storage and buffers per `MODULE_BUFFER_FIELDS`."""
    for sub in module.modules():
        if isinstance(sub, FlashInferMXFP8Linear):
            continue
        sub_type_key = f"{type(sub).__module__}.{type(sub).__qualname__}"
        declared_bufs = MODULE_BUFFER_FIELDS.get(sub_type_key, frozenset())
        for name, p_val in list(sub._parameters.items()):
            if p_val is None:
                continue
            dst = _materialize_tensor(
                p_val.data,
                device=device,
                dtype=p_val.dtype,
                core_storage=core_storage,
                use_persistent=True,
            )
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, b_val in list(sub._buffers.items()):
            if b_val is None:
                continue
            sub._buffers[name] = _materialize_tensor(
                b_val.data,
                device=device,
                dtype=b_val.dtype,
                core_storage=core_storage,
                use_persistent=(name in declared_bufs),
            )


def load_minimax_h3_text_encoder_streaming(
    text_encoder_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    enable_vision: bool = True,
    output_layer: int = TEXT_ENCODER_LAYER,
    mxfp8_backend: str = "b12x",
    core_storage: Any = None,
) -> Qwen3VLForConditionalGeneration:
    """Stream `Qwen3VLForConditionalGeneration` shards onto `device`, dropping layers `>= output_layer`, `norm`, and `lm_head`.

    When `quantization == "mxfp8"`, quantizes 128-aligned `language_model.layers[:output_layer]`
    linears online into `FlashInferMXFP8Linear` while keeping `embed_tokens` and `visual` in BF16.
    """
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")

    directory = Path(text_encoder_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Qwen3-VL text_encoder config: {config_path}")
    vl_cfg = Qwen3VLConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))

    torch_device = torch.device(device)
    with torch.device("meta"):
        text_encoder = Qwen3VLForConditionalGeneration(vl_cfg)
    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")
    lang_model = text_encoder.model.language_model
    if hasattr(lang_model, "norm"):
        lang_model.norm = None
    lang_model.layers = nn.ModuleList(list(lang_model.layers[:output_layer]))
    if not enable_vision and hasattr(text_encoder.model, "visual"):
        text_encoder.model.visual = None

    lang_model.rotary_emb = Qwen3VLTextRotaryEmbedding(vl_cfg.text_config)
    _move_module_persistent(lang_model.rotary_emb, device=torch_device, core_storage=core_storage)
    if enable_vision and text_encoder.model.visual is not None:
        text_encoder.model.visual.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(vl_cfg.vision_config)
        _move_module_persistent(
            text_encoder.model.visual.rotary_pos_emb, device=torch_device, core_storage=core_storage
        )

    quantize_text = quantization == "mxfp8" and torch_device.type == "cuda"
    shards = _discover_component_safetensors(directory)
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for raw_key in reader.keys():
                key = _normalize_qwen3_vl_checkpoint_key(
                    raw_key, output_layer=output_layer, enable_vision=enable_vision
                )
                if key is None:
                    continue
                module_path, attr_name = key.rsplit(".", 1) if "." in key else ("", key)
                parent_path, _, child_attr = module_path.rpartition(".")
                parent_mod = text_encoder.get_submodule(parent_path) if parent_path else text_encoder
                target_mod = getattr(parent_mod, child_attr) if child_attr else text_encoder

                lm_rel = (
                    module_path.removeprefix("model.language_model.")
                    if module_path.startswith("model.language_model.")
                    else ""
                )
                is_quant_target = quantize_text and (
                    isinstance(target_mod, FlashInferMXFP8Linear)
                    or (
                        isinstance(target_mod, nn.Linear)
                        and bool(lm_rel)
                        and is_minimax_h3_text_mxfp8_linear(lm_rel, target_mod)
                    )
                )

                if is_quant_target:
                    cpu_tensor = reader.get_tensor(raw_key)
                    if attr_name == "weight":
                        if not isinstance(target_mod, nn.Linear):
                            raise RuntimeError(
                                f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}"
                            )
                        if tuple(cpu_tensor.shape) != tuple(target_mod.weight.shape):
                            raise RuntimeError(
                                f"shape mismatch for {raw_key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                                f"model expects {tuple(target_mod.weight.shape)}"
                            )
                        quantized = FlashInferMXFP8Linear.from_bf16_tensor(
                            cpu_tensor,
                            bias=None,
                            device=torch_device,
                            backend=mxfp8_backend,
                            core_storage=core_storage,
                        )
                        del cpu_tensor
                        deferred_bias = pending_biases.pop(module_path, None)
                        if deferred_bias is not None:
                            quantized.bias = nn.Parameter(deferred_bias, requires_grad=False)
                        setattr(parent_mod, child_attr, quantized)
                        continue
                    if attr_name == "bias":
                        bias_tensor = _materialize_tensor(
                            cpu_tensor,
                            device=torch_device,
                            dtype=torch.bfloat16,
                            core_storage=core_storage,
                            use_persistent=True,
                        )
                        del cpu_tensor
                        if isinstance(target_mod, FlashInferMXFP8Linear):
                            target_mod.bias = nn.Parameter(bias_tensor, requires_grad=False)
                        else:
                            pending_biases[module_path] = bias_tensor
                        continue

                owner = text_encoder.get_submodule(module_path) if module_path else text_encoder
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(
                        f"unexpected checkpoint parameter {raw_key!r} (mapped to {key!r}) on Qwen3VLForConditionalGeneration"
                    )
                cpu_tensor = reader.get_tensor(raw_key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {raw_key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                materialized = _materialize_tensor(
                    cpu_tensor,
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                    use_persistent=True,
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized text-encoder linear biases arrived without weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in text_encoder.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in text_encoder.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on Qwen3VLForConditionalGeneration: "
            f"params={meta_params}, buffers={meta_buffers}"
        )

    text_encoder.eval()
    return text_encoder


def load_minimax_h3_transformer_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    mxfp8_backend: str = "b12x",
    core_storage: Any = None,
) -> MiniMaxH3Transformer3DModel:
    """Stream `MiniMaxH3Transformer3DModel` shards onto `device`, preserving FP32 heads and BF16 AdaLN/refiner.

    When `quantization in ("mxfp8", "mxfp8_dit")`, quantizes 128-aligned
    `transformer_blocks.*.(attn|ff).*` linears online into `FlashInferMXFP8Linear` while
    keeping `adaln_proj.linear`, `token_refiner`, `context_embedder`, and `norm_out.linear`
    in BF16.
    """
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")

    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing MiniMaxH3Transformer3DModel config: {config_path}")
    dit_cfg = json.loads(config_path.read_text(encoding="utf-8"))

    torch_device = torch.device(device)
    with torch.device("meta"):
        transformer = MiniMaxH3Transformer3DModel.from_config(dit_cfg)

    transformer.rope = MiniMaxH3RotaryPosEmbed(
        rope_freq_dim=int(transformer.config.rope_freq_dim),
        rope_theta=float(transformer.config.rope_theta),
    )
    _move_module_persistent(transformer.rope, device=torch_device, core_storage=core_storage)

    quantize_dit = quantization in ("mxfp8", "mxfp8_dit") and torch_device.type == "cuda"
    shards = _discover_component_safetensors(directory)
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                module_path, attr_name = key.rsplit(".", 1) if "." in key else ("", key)
                parent_path, _, child_attr = module_path.rpartition(".")
                parent_mod = transformer.get_submodule(parent_path) if parent_path else transformer
                target_mod = getattr(parent_mod, child_attr) if child_attr else transformer

                is_quant_target = quantize_dit and (
                    isinstance(target_mod, FlashInferMXFP8Linear)
                    or (
                        isinstance(target_mod, nn.Linear)
                        and is_minimax_h3_dit_mxfp8_linear(module_path, target_mod)
                    )
                )

                if is_quant_target:
                    cpu_tensor = reader.get_tensor(key)
                    if attr_name == "weight":
                        if not isinstance(target_mod, nn.Linear):
                            raise RuntimeError(
                                f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}"
                            )
                        if tuple(cpu_tensor.shape) != tuple(target_mod.weight.shape):
                            raise RuntimeError(
                                f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                                f"model expects {tuple(target_mod.weight.shape)}"
                            )
                        quantized = FlashInferMXFP8Linear.from_bf16_tensor(
                            cpu_tensor,
                            bias=None,
                            device=torch_device,
                            backend=mxfp8_backend,
                            core_storage=core_storage,
                        )
                        del cpu_tensor
                        deferred_bias = pending_biases.pop(module_path, None)
                        if deferred_bias is not None:
                            quantized.bias = nn.Parameter(deferred_bias, requires_grad=False)
                        setattr(parent_mod, child_attr, quantized)
                        continue
                    if attr_name == "bias":
                        bias_tensor = _materialize_tensor(
                            cpu_tensor,
                            device=torch_device,
                            dtype=torch.bfloat16,
                            core_storage=core_storage,
                            use_persistent=True,
                        )
                        del cpu_tensor
                        if isinstance(target_mod, FlashInferMXFP8Linear):
                            target_mod.bias = nn.Parameter(bias_tensor, requires_grad=False)
                        else:
                            pending_biases[module_path] = bias_tensor
                        continue

                owner = transformer.get_submodule(module_path) if module_path else transformer
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(
                        f"unexpected checkpoint parameter {key!r} not present on MiniMaxH3Transformer3DModel"
                    )
                cpu_tensor = reader.get_tensor(key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                target_dtype = torch.float32 if _is_dit_fp32_module(module_path) else dtype
                materialized = _materialize_tensor(
                    cpu_tensor,
                    device=torch_device,
                    dtype=target_dtype,
                    core_storage=core_storage,
                    use_persistent=True,
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized DiT linear biases arrived without weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in transformer.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in transformer.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on MiniMaxH3Transformer3DModel: "
            f"params={meta_params}, buffers={meta_buffers}"
        )

    transformer.eval()
    return transformer


class _TextEncoderWeightRoot(nn.Module):
    """Lightweight view exposing only active `embed_tokens` and `layers[:output_layer]` to `declare_weights`."""

    def __init__(self, embed_tokens: nn.Module, layers: nn.ModuleList) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.layers = layers


def declare_minimax_h3_weights(
    text_stage: MiniMaxH3TextEncoder,
    transformer: nn.Module,
    vae: nn.Module,
    audio_vae: nn.Module,
    *,
    visual: nn.Module | None = None,
    include_vae_encoder: bool = True,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for MiniMax-H3 visual, text, DiT, video VAE, and audio VAE."""
    text_root = _TextEncoderWeightRoot(text_stage.embed_tokens, text_stage.layers)
    roots: dict[str, object] = {
        "text_encoder": text_root,
        "dit": transformer,
        "vae": vae,
        "audio_vae": audio_vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.proj_in": "transformer",
        "dit.audio_proj_in": "transformer",
        "dit.context_embedder": "transformer",
        "dit.token_refiner": "transformer",
        "dit.time_embedder": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out": "transformer",
        "dit.audio_proj_out": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
        "audio_vae.dec_in_proj": "audio_vae",
        "audio_vae.decoder": "audio_vae",
    }
    if visual is not None:
        roots["visual"] = visual
        components.update(
            {
                "visual.patch_embed": "visual",
                "visual.pos_embed": "visual",
                "visual.merger": "visual",
                "visual.deepstack_merger_list": "visual",
            }
        )
    if include_vae_encoder and getattr(vae, "encoder", None) is not None:
        components["vae.encoder"] = "vae"
        if getattr(vae, "quant_conv", None) is not None:
            components["vae.quant_conv"] = "vae"
    return declare_weights(roots, components=components, layers=("blocks", "layers", "transformer_blocks"))


def extract_minimax_h3_token_ids(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, int, int]:
    """Extract atomic `(vision_start_id, image_pad_id, vision_end_id)` IDs from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def single_id(token: str) -> int:
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"token {token!r} must encode to one atomic ID in {tok_path}, got {ids!r}")
        tid = int(ids[0])
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")
        return tid

    return (
        single_id("<|vision_start|>"),
        single_id("<|image_pad|>"),
        single_id("<|vision_end|>"),
    )


def prepare_minimax_h3_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    processor_dir: str | Path | None = None,
    model_config_dir: str | Path | None = None,
    enable_vision: bool = True,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = MINIMAX_H3_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Validate MiniMax-H3 frontend metadata and return `(frontend, assets)` for Helios."""
    tok_path = Path(tokenizer_dir)
    proc_path = tok_path if processor_dir is None else Path(processor_dir)
    cfg_path = proc_path if model_config_dir is None else Path(model_config_dir)
    encoder = (
        prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    )
    frontend = prepare_frontend(
        tok_path,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )
    if enable_vision:
        proc_cfg = json.loads((proc_path / "preprocessor_config.json").read_text(encoding="utf-8"))
        model_cfg = json.loads((cfg_path / "config.json").read_text(encoding="utf-8"))
        frontend["image"] = image_settings(proc_cfg, model_cfg, MINIMAX_H3_IMAGE_SPEC)
    assets = frontend_assets(
        tok_path,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(chat_template),
    )
    return frontend, assets


def _minimax_h3_frontend_contract(
    *,
    enable_vision: bool,
    image_token_id: int,
) -> dict[str, Any]:
    """Build pure-diffusion `FrontendContract` with optional Qwen3-VL FL2VA conditioning."""
    if not enable_vision:
        return dict(
            tools=None,
            reasoning=None,
            image_preparation=None,
            image_layout=None,
            position_dimensions=0,
            rejected_tokens=[],
            assistant_marker="",
            message_end_markers=[],
            prefix_boundary=None,
            image_tokens=None,
        )
    return dict(
        tools=None,
        reasoning=None,
        image_preparation=pb.QWEN_IMAGE_PREPARATION,
        image_layout=pb.QWEN_IMAGE_LAYOUT,
        position_dimensions=3,
        rejected_tokens=[],
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=dict(feature_token=int(image_token_id), span=None),
    )


def _video_output_buffer_name(variant: VideoVariant) -> str:
    return f"nv12_output_{variant.label}"


def _audio_output_buffer_name(variant: VideoVariant) -> str:
    return f"pcm_output_{variant.label}"


@dataclass(frozen=True)
class _MiniMaxH3ExecutionBuffers:
    """Contiguous CUDA execution buffers registered in `PreparedModel.buffers`."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    video_frames: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    flow_shift: torch.Tensor
    audio_flow_shift: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    prefill_positions: torch.Tensor | None
    vision_token_indices: torch.Tensor | None
    vision_inputs: Cosmos3VisionInputs | None
    vision_state: MiniMaxH3VisionState | None
    arena: DiffusionStateArena
    nv12_outputs: Mapping[str, torch.Tensor]
    pcm_outputs: Mapping[str, torch.Tensor]

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "request_state_rows": self.request_state_rows,
            "row_slot_ids": self.row_slot_ids,
            "row_generations": self.row_generations,
            "live_rows": self.live_rows,
            "sampling_seed": self.sampling_seed,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "video_frames": self.video_frames,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "flow_shift": self.flow_shift,
            "audio_flow_shift": self.audio_flow_shift,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        if self.prefill_positions is not None:
            result["prefill_positions"] = self.prefill_positions
        if self.vision_token_indices is not None:
            result["vision_token_indices"] = self.vision_token_indices
        if self.vision_state is not None and self.vision_inputs is not None:
            result["vision_feature_slot"] = self.vision_state.feature_slot
            result.update(self.vision_inputs.buffers())
        result.update(self.nv12_outputs)
        result.update(self.pcm_outputs)
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        zero_tensors: list[torch.Tensor] = [
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.request_state_rows,
            self.row_slot_ids,
            self.row_generations,
            self.live_rows,
            self.sampling_seed,
            self.image_width,
            self.image_height,
            self.video_frames,
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.flow_shift,
            self.audio_flow_shift,
            self.token_ids,
            self.query_lengths,
            *self.nv12_outputs.values(),
            *self.pcm_outputs.values(),
        ]
        if self.prefill_positions is not None:
            zero_tensors.append(self.prefill_positions)
        if self.vision_token_indices is not None:
            zero_tensors.append(self.vision_token_indices)
        if self.vision_inputs is not None:
            zero_tensors.extend(
                [
                    self.vision_inputs.vision_pixel_values,
                    self.vision_inputs.vision_interpolation_indices,
                    self.vision_inputs.vision_interpolation_weights,
                    self.vision_inputs.vision_position_ids,
                    self.vision_inputs.vision_cu_seqlens,
                    self.vision_inputs.vision_num_patches,
                    self.vision_inputs.vision_generation,
                    self.vision_inputs.vision_feature_offset,
                ]
            )
        if self.vision_state is not None:
            zero_tensors.extend(self.vision_state.zero_tensors())
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _MiniMaxH3ExecutionBuffers,
    *,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slots = buffers.slots
    slot_ids = buffers.row_slot_ids[:1].to(torch.long)
    safe_slots = slot_ids.clamp(0, slots - 1)
    state_rows = buffers.request_state_rows.index_select(0, safe_slots).squeeze(1).to(torch.long)
    live = buffers.live_rows[0].to(torch.long)
    limit = buffers.arena.memory_capacity[0].to(torch.long)
    active = (
        (row_indices < live)
        & (slot_ids >= 0)
        & (slot_ids < slots)
        & (state_rows > 0)
        & (state_rows < limit)
    )
    safe_state_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_state_rows, active.to(torch.int32)


class _MiniMaxH3EncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one conditioning-token bucket."""

    def __init__(
        self,
        encoder: MiniMaxH3TextEncoder,
        buffers: _MiniMaxH3ExecutionBuffers,
        *,
        token_capacity: int,
        max_cond_tokens: int,
        features_per_request: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        video_patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_cond_tokens = int(max_cond_tokens)
        self.features_per_request = int(features_per_request)
        self.canvases = tuple((int(w), int(h)) for w, h in canvases)
        self.max_spatial_patches = int(max_spatial_patches)
        self.video_patch_dim = int(video_patch_dim)
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer(
            "canvas_wh",
            torch.tensor([[w, h] for w, h in self.canvases], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.canvas_wh,)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        raw_len = b.query_lengths[:1].clamp(0, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
        prefill_pos = (
            b.prefill_positions[: self.token_capacity] if b.prefill_positions is not None else None
        )

        if b.vision_state is not None and b.vision_token_indices is not None:
            vs = b.vision_state
            raw_vis = b.vision_token_indices[: self.token_capacity].to(torch.int32)
            fslot = vs.feature_slot.reshape(1).to(torch.long)
            has_vision_slot = fslot >= 0
            raw_slot = b.row_slot_ids[:1].to(torch.long)
            slot = raw_slot.clamp(0, b.slots - 1)
            row_gen = b.row_generations[:1].to(torch.int64)

            vision_owned = (
                (raw_slot >= 0)
                & (raw_slot < b.slots)
                & (fslot < vs.feature_slots)
                & (vs.generation[slot] == row_gen)
                & (vs.count[slot] > 0)
            )
            cond_live = self.token_positions < raw_len
            max_vis = vs.count[slot].clamp(0, self.features_per_request)
            vis_indices_valid = (
                ~cond_live
                | (raw_vis == -1)
                | (has_vision_slot & vision_owned & (raw_vis >= 0) & (raw_vis < max_vis))
            ).all()
            vision_valid = (~has_vision_slot | vision_owned) & vis_indices_valid
            has_ref_image = (has_vision_slot & vision_valid & (cond_live & (raw_vis >= 0)).any()).reshape(1)

            target_wh = torch.stack(
                (b.image_width[:1].reshape(1), b.image_height[:1].reshape(1)), dim=-1
            ).to(torch.int32)
            c_idx = (self.canvas_wh == target_wh).all(dim=-1).to(torch.int32).argmax(dim=0, keepdim=True)
            safe_fslot = fslot.clamp(0, vs.feature_slots - 1)
            vit_features = vs.vit_features.index_select(0, safe_fslot).squeeze(0)  # [F_req, 4*5120]
            per_canvas = vs.ref_latents.index_select(0, safe_fslot).squeeze(0)     # [C, P, 96]
            chosen_ref = per_canvas.index_select(0, c_idx.to(torch.int64))         # [1, P, 96]
            ref_first = torch.where(has_ref_image.view(1, 1, 1), chosen_ref, 0.0).to(torch.float32).contiguous()
            safe_vis = torch.where(has_ref_image, raw_vis, -1)
        else:
            vision_valid = torch.ones((1,), dtype=torch.bool, device=device)
            has_ref_image = torch.zeros((1,), dtype=torch.bool, device=device)
            vit_features = None
            ref_first = torch.zeros(
                (1, self.max_spatial_patches, self.video_patch_dim),
                dtype=torch.float32,
                device=device,
            )
            safe_vis = None

        refined_embeds, text_tags, text_len = self.encoder(
            raw_ids,
            raw_len,
            prefill_positions=prefill_pos,
            vision_token_indices=safe_vis,
            vit_features=vit_features,
            has_ref_image=has_ref_image,
            max_cond_tokens=self.max_cond_tokens,
        )
        refined_embeds = refined_embeds.to(dtype=self.prompt_dtype).contiguous()

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        arena.scatter_region("prompt_embeds", refined_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_token_tags", text_tags, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_length", text_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_first_frame", ref_first, state_rows, write_active, allow_zero=False)
        arena.scatter_region(
            "has_ref_image", has_ref_image.to(torch.int32).reshape(1, 1), state_rows, write_active, allow_zero=False
        )
        arena.scatter_region("step_index", zero_step, state_rows, write_active, allow_zero=False)
        arena.scatter_region("seed", seed, state_rows, write_active, allow_zero=False)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=torch.where(vision_valid, self.status_running, self.status_error),
            error_code=torch.where(vision_valid, self.error_none, self.error_invalid_vision),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _MiniMaxH3DenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one `(video_tokens, audio_rows, keyframe_tokens)` profile."""

    def __init__(
        self,
        denoiser: MiniMaxH3Denoiser,
        buffers: _MiniMaxH3ExecutionBuffers,
        *,
        max_video_tokens: int,
        max_audio_rows: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.video_tokens = int(denoiser.video_tokens)
        self.video_patch_dim = int(denoiser.video_patch_dim)
        self.max_video_tokens = int(max_video_tokens)
        self.audio_rows = int(denoiser.audio_rows)
        self.audio_channels_dim = int(denoiser.audio_channels_dim)
        self.max_audio_rows = int(max_audio_rows)
        self.keyframe_tokens = int(denoiser.keyframe_tokens)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.tags_shape = buffers.arena.layout.region("text_token_tags").shape
        self.ref_shape = buffers.arena.layout.region("ref_first_frame").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.video_noise = PhiloxGaussianNoise(
            (1, self.video_tokens, self.video_patch_dim), dtype=torch.float32
        ).to(device)
        self.audio_noise = PhiloxGaussianNoise(
            (1, self.audio_rows, self.audio_channels_dim), dtype=torch.float32
        ).to(device)
        self.keyframe_noise = PhiloxGaussianNoise(
            (1, self.keyframe_tokens, self.video_patch_dim), dtype=torch.float32
        ).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def _pad_video(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.video_tokens < self.max_video_tokens:
            return F.pad(tensor, (0, 0, 0, self.max_video_tokens - self.video_tokens)).contiguous()
        return tensor.contiguous()

    def _pad_audio(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.audio_rows < self.max_audio_rows:
            return F.pad(tensor, (0, 0, 0, self.max_audio_rows - self.audio_rows)).contiguous()
        return tensor.contiguous()

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        arena = b.arena
        cond_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        text_tags = torch.empty((1, *self.tags_shape), dtype=torch.int32, device=device)
        text_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        ref_first = torch.empty((1, *self.ref_shape), dtype=torch.float32, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        full_v_latents = torch.empty(
            (1, self.max_video_tokens, self.video_patch_dim), dtype=torch.float32, device=device
        )
        full_a_latents = torch.empty(
            (1, self.max_audio_rows, self.audio_channels_dim), dtype=torch.float32, device=device
        )

        arena.gather_region("prompt_embeds", safe_state_rows, cond_embeds)
        arena.gather_region("text_token_tags", safe_state_rows, text_tags)
        arena.gather_region("text_length", safe_state_rows, text_len)
        arena.gather_region("ref_first_frame", safe_state_rows, ref_first)
        arena.gather_region("has_ref_image", safe_state_rows, has_ref)
        arena.gather_region("latents", safe_state_rows, full_v_latents)
        arena.gather_region("audio_latents", safe_state_rows, full_a_latents)

        step_index = b.diffusion_step_index[:1]
        total_steps = b.diffusion_step_count[:1]
        seed = b.sampling_seed[:1]
        is_first = (step_index == 0).view(1, 1, 1)

        init_v = self.video_noise(seed, subsequence=0)
        init_a = self.audio_noise(seed, subsequence=1)
        kf_noise = self.keyframe_noise(seed, subsequence=2)
        cur_v = torch.where(is_first, init_v, full_v_latents[:, : self.video_tokens])
        cur_a = torch.where(is_first, init_a, full_a_latents[:, : self.audio_rows])

        next_v, next_a = self.denoiser(
            cur_v,
            cur_a,
            cond_embeds,
            text_tags,
            text_len,
            step_index,
            total_steps,
            flow_shift=b.flow_shift[:1],
            audio_flow_shift=b.audio_flow_shift[:1],
            ref_first_frame=ref_first,
            has_ref_image=has_ref,
            keyframe_noise=kf_noise,
            image_width=b.image_width[:1],
            image_height=b.image_height[:1],
            video_frames=b.video_frames[:1],
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region("latents", self._pad_video(next_v), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("audio_latents", self._pad_audio(next_a), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _MiniMaxH3DecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable co-emitting NV12 video + 32 kHz stereo PCM."""

    def __init__(
        self,
        decoder: MiniMaxH3AudioVideoDecoder,
        buffers: _MiniMaxH3ExecutionBuffers,
        *,
        variant: VideoVariant,
        max_video_tokens: int,
        video_patch_dim: int,
        max_audio_rows: int,
        audio_channels_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.variant = variant
        self.video_tokens = int(decoder.video_tokens)
        self.audio_rows = int(decoder.audio_rows)
        self.max_video_tokens = int(max_video_tokens)
        self.video_patch_dim = int(video_patch_dim)
        self.max_audio_rows = int(max_audio_rows)
        self.audio_channels_dim = int(audio_channels_dim)
        self.nv12_output = buffers.nv12_outputs[_video_output_buffer_name(variant)]
        self.pcm_output = buffers.pcm_outputs[_audio_output_buffer_name(variant)]

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_state_rows, _ = _resolve_active_rows(b, row_indices=self.row_indices)

        full_v = torch.empty((1, self.max_video_tokens, self.video_patch_dim), dtype=torch.float32, device=device)
        full_a = torch.empty((1, self.max_audio_rows, self.audio_channels_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("latents", safe_state_rows, full_v)
        b.arena.gather_region("audio_latents", safe_state_rows, full_a)

        nv12, pcm = self.decoder(
            full_v[:, : self.video_tokens],
            full_a[:, : self.audio_rows],
        )
        self.nv12_output.copy_(nv12)
        self.pcm_output.copy_(pcm)

        step_count = b.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _minimax_h3_identity(
    *,
    model_id: str,
    variants: Sequence[VideoVariant],
    quantization: str,
    attention: str,
    vae_tiling: bool,
    enable_vision: bool,
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    default_steps: int,
    max_cond_tokens: int,
    audio_sample_rate: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "variants": [[v.width, v.height, v.frames, VIDEO_FPS, audio_sample_rate] for v in variants],
            "quantization": quantization,
            "attention": attention,
            "vae_tiling": bool(vae_tiling),
            "enable_vision": bool(enable_vision),
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "default_steps": int(default_steps),
            "max_cond_tokens": int(max_cond_tokens),
            "contract": "minimax-h3.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU MiniMax-H3 joint Audio+Video graph capture."""

    parameters: MiniMaxH3Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MiniMaxH3Parameters):
            raise TypeError("MiniMax-H3 PreparationConfig requires MiniMaxH3Parameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: Qwen3VLForConditionalGeneration | nn.Module,
    transformer: MiniMaxH3Transformer3DModel,
    vae: AutoencoderKLMiniMaxH3,
    audio_vae: AutoencoderKLMiniMaxH3Audio,
    tokenizer_dir: str | Path,
    processor_dir: str | Path | None = None,
    model_config_dir: str | Path | None = None,
    config: PreparationConfig,
    model_id: str = MINIMAX_H3_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    output_layer: int = TEXT_ENCODER_LAYER,
    text_buckets: tuple[int, ...] | None = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    mxfp8_backend: str = "b12x",
    attention: str | None = None,
    already_materialized: bool = False,
    progress: Any = None,
) -> PreparedModel:
    """Capture MiniMax-H3 `VISION` (optional), `ENCODE`, `DENOISE`, and joint A/V `DECODE` CUDA graphs."""
    del progress
    params = config.parameters
    quantization = params.quantization
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    resolved_attention = params.attention if attention is None else attention
    if resolved_attention not in (*ATTENTION_CHOICES, "bf16"):
        raise ValueError(
            f"unsupported attention {resolved_attention!r}; expected one of {ATTENTION_CHOICES}"
        )

    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    variants = params.video_variants.parsed()
    if not variants:
        raise ValueError("MiniMax-H3 requires at least one video variant")

    enable_vision = not params.vision.language_model_only
    inner = getattr(text_encoder, "model", text_encoder)
    language_model = getattr(inner, "language_model", inner)
    visual = getattr(inner, "visual", None) if enable_vision else None
    if enable_vision and visual is None:
        raise ValueError("enable_vision=True requires Qwen3VLForConditionalGeneration with model.visual")

    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")
    if hasattr(language_model, "norm"):
        language_model.norm = None
    if len(language_model.layers) > output_layer:
        language_model.layers = nn.ModuleList(list(language_model.layers[:output_layer]))
    if not enable_vision:
        if hasattr(inner, "visual"):
            inner.visual = None
        if hasattr(vae, "encoder"):
            vae.encoder = None
        if hasattr(vae, "quant_conv"):
            vae.quant_conv = None

    fold_minimax_audio_decoder_and_drop_encoder(audio_vae)
    if params.vae_tiling:
        vae.enable_tiling()
    else:
        vae.disable_tiling()

    if not already_materialized:
        if quantization == "mxfp8":
            quantize_module_linears_to_flashinfer_mxfp8(
                language_model,
                device=torch_device,
                predicate=is_minimax_h3_text_mxfp8_linear,
                backend=mxfp8_backend,
                core_storage=core_storage,
            )
        if quantization in ("mxfp8", "mxfp8_dit"):
            quantize_module_linears_to_flashinfer_mxfp8(
                transformer,
                device=torch_device,
                predicate=is_minimax_h3_dit_mxfp8_linear,
                backend=mxfp8_backend,
                core_storage=core_storage,
            )
        _move_module_persistent(language_model, device=torch_device, core_storage=core_storage)
        if visual is not None:
            _move_module_persistent(visual, device=torch_device, core_storage=core_storage)
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
        _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
        _move_module_persistent(audio_vae, device=torch_device, core_storage=core_storage)
        gc.collect()

    language_model.eval()
    if visual is not None:
        visual.eval()
    transformer.eval()
    vae.eval()
    audio_vae.eval()

    vocab_size = int(language_model.config.vocab_size)
    dit_hidden_size = int(transformer.config.hidden_size)
    patch_size = tuple(int(p) for p in transformer.config.patch_size)
    video_patch_dim = int(transformer.config.in_channels) * patch_size[0] * patch_size[1] * patch_size[2]
    audio_channels_dim = int(transformer.config.audio_in_channels)
    v_spatial = int(vae.spatial_compression_ratio)
    v_clip = int(vae.config.clip_length)
    v_chunk = int(vae.tokens_chunk_size)
    audio_sr = int(getattr(audio_vae.config, "sampling_rate", AUDIO_SAMPLE_RATE))
    audio_hop = int(getattr(audio_vae, "hop_length", AUDIO_HOP_LENGTH))

    resolved_buckets = (
        tuple(sorted(set(int(b) for b in text_buckets)))
        if text_buckets is not None
        else encode_input_buckets(params.max_text_tokens, enable_vision=enable_vision)
    )
    max_cond = (
        resolved_buckets[-1]
        if text_buckets is not None
        else max_conditioning_tokens(params.max_text_tokens, enable_vision=enable_vision)
    )
    max_input_tokens = resolved_buckets[-1]
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities))) if enable_vision else ()

    def _v_toks(v: VideoVariant) -> int:
        return video_variant_video_tokens(v, frames_per_chunk=v_clip, latents_per_chunk=v_chunk)

    def _f0_toks(v: VideoVariant) -> int:
        return (v.height // (v_spatial * patch_size[1])) * (v.width // (v_spatial * patch_size[2]))

    def _a_rows(v: VideoVariant) -> int:
        return video_variant_audio_rows(
            v, fps=float(VIDEO_FPS), latents_per_second=AUDIO_LATENTS_PER_SECOND, audio_channels=AUDIO_CHANNELS
        )

    max_video_tokens = max(_v_toks(v) for v in variants)
    max_spatial_patches = max(_f0_toks(v) for v in variants)
    max_audio_rows = max(_a_rows(v) for v in variants)

    unique_canvases: list[tuple[int, int]] = []
    for v in variants:
        wh = (v.width, v.height)
        if wh not in unique_canvases:
            unique_canvases.append(wh)

    vision_start_id, image_token_id, vision_end_id = extract_minimax_h3_token_ids(
        tokenizer_dir, vocab_size=vocab_size
    )
    num_deepstack = len(getattr(visual.config, "deepstack_visual_indexes", ())) if visual is not None else 0
    text_stage = MiniMaxH3TextEncoder(
        text_encoder,
        transformer,
        output_layer=output_layer,
        vision_start_token_id=vision_start_id,
        image_token_id=image_token_id,
        vision_end_token_id=vision_end_id,
        num_deepstack=num_deepstack,
    ).to(torch_device).eval()

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active) if enable_vision else 0
    state_rows = 1 + slots

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_cond, dit_hidden_size),
        latent_shape=(max_video_tokens, video_patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("text_token_tags", (max_cond,), torch.int32),
            ("audio_latents", (max_audio_rows, audio_channels_dim), torch.float32),
            ("ref_first_frame", (max_spatial_patches, video_patch_dim), torch.float32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    arena = DiffusionStateArena.allocate(
        layout,
        state_rows,
        torch_device,
        storage=core_storage,
        backed_slots=state_rows,
    )

    vision_inputs: Cosmos3VisionInputs | None = None
    vision_state: MiniMaxH3VisionState | None = None
    vision_encoders: dict[int, MiniMaxH3VisionEncoder] = {}
    if enable_vision and visual is not None:
        pixel_width = (
            int(visual.config.in_channels)
            * int(visual.config.temporal_patch_size)
            * int(visual.config.patch_size)
            * int(visual.config.patch_size)
        )
        packed_vit_width = (1 + num_deepstack) * int(visual.config.out_hidden_size)
        vision_inputs = Cosmos3VisionInputs.allocate(
            torch_device,
            max_patches=resolved_patch_caps[-1],
            pixel_width=pixel_width,
        )
        vision_state = MiniMaxH3VisionState.allocate(
            feature_slots=image_slots,
            request_slots=slots,
            canvases=unique_canvases,
            max_spatial_patches=max_spatial_patches,
            device=torch_device,
            features_per_request=features_per_request,
            packed_vit_width=packed_vit_width,
            video_patch_dim=video_patch_dim,
            vit_dtype=config.dtype,
        )
        vision_encoders = {
            cap: MiniMaxH3VisionEncoder(
                visual,
                vae,
                patch_capacity=cap,
                canvases=unique_canvases,
                max_spatial_patches=max_spatial_patches,
                features_per_request=features_per_request,
                patch_size=patch_size,
                encode_seed=KEYFRAME_ENCODE_SEED,
            ).to(torch_device).eval()
            for cap in resolved_patch_caps
        }

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _MiniMaxH3ExecutionBuffers(
        frame_index=zeros((1,), torch.int32),
        submission_sequence=zeros((1,), torch.int64),
        completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
        request_state_rows=zeros((slots, 1), torch.int32),
        row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=torch_device),
        row_generations=zeros((slots,), torch.int64),
        live_rows=zeros((1,), torch.int32),
        sampling_seed=zeros((slots,), torch.int64),
        image_width=zeros((slots,), torch.int32),
        image_height=zeros((slots,), torch.int32),
        video_frames=zeros((slots,), torch.int32),
        diffusion_step_count=torch.full((slots,), params.steps, dtype=torch.int32, device=torch_device),
        diffusion_step_index=zeros((slots,), torch.int32),
        flow_shift=torch.full((slots,), DEFAULT_FLOW_SHIFT, dtype=torch.float32, device=torch_device),
        audio_flow_shift=torch.full((slots,), DEFAULT_AUDIO_FLOW_SHIFT, dtype=torch.float32, device=torch_device),
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
        prefill_positions=zeros((max_input_tokens, 3), torch.int32) if enable_vision else None,
        vision_token_indices=(
            torch.full((max_input_tokens,), -1, dtype=torch.int32, device=torch_device)
            if enable_vision
            else None
        ),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
        arena=arena,
        nv12_outputs={
            _video_output_buffer_name(v): zeros((1, v.frames, v.height * 3 // 2, v.width), torch.uint8)
            for v in variants
        },
        pcm_outputs={
            _audio_output_buffer_name(v): zeros(
                (
                    1,
                    AUDIO_CHANNELS,
                    video_variant_audio_samples(
                        v,
                        fps=float(VIDEO_FPS),
                        latents_per_second=AUDIO_LATENTS_PER_SECOND,
                        hop_length=audio_hop,
                    ),
                ),
                torch.float32,
            )
            for v in variants
        },
    )

    variants_by_profile: dict[int, list[VideoVariant]] = {}
    for v in variants:
        profile_toks = _v_toks(v) + _a_rows(v)
        variants_by_profile.setdefault(profile_toks, []).append(v)

    denoise_modules: dict[int, MiniMaxH3Denoiser] = {
        ptoks: MiniMaxH3Denoiser(
            transformer,
            variants=group,
            max_cond_tokens=max_cond,
            vae_spatial_compression=v_spatial,
            vae_clip_length=v_clip,
            vae_tokens_chunk_size=v_chunk,
            fps=float(VIDEO_FPS),
            audio_latents_per_second=AUDIO_LATENTS_PER_SECOND,
            audio_channels=AUDIO_CHANNELS,
            keyframe_noise_aug=KEYFRAME_NOISE_AUG,
            attention=resolved_attention,
        ).to(torch_device).eval()
        for ptoks, group in variants_by_profile.items()
    }
    decode_modules: dict[str, MiniMaxH3AudioVideoDecoder] = {
        v.label: MiniMaxH3AudioVideoDecoder(
            vae,
            audio_vae,
            variant=v,
            patch_size=patch_size,
            fps=float(VIDEO_FPS),
        ).to(torch_device).eval()
        for v in variants
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields: tuple[str, ...] = ()
    if enable_vision and vision_inputs is not None and vision_state is not None:
        vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")
        for cap in reversed(resolved_patch_caps):
            name = f"vision_p{cap}"
            forwards[name] = PreparedMiniMaxH3VisionGeneration(
                vision_encoders[cap],
                vision_inputs,
                vision_state,
                completion_records=buffers.completion_records,
                frame_index=buffers.frame_index,
                submission_sequence=buffers.submission_sequence,
                slots=slots,
            )
            signatures[name] = GraphSignature(
                kind="vision",
                batch_capacity=1,
                token_capacity=cap,
                inputs=vision_input_fields,
                speculation_enabled=False,
            )

    encode_inputs = _ENCODE_INPUTS_WITH_VISION if enable_vision else _ENCODE_INPUTS_TEXT_ONLY
    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _MiniMaxH3EncodeForward(
            text_stage,
            buffers,
            token_capacity=bucket,
            max_cond_tokens=max_cond,
            features_per_request=features_per_request,
            canvases=unique_canvases,
            max_spatial_patches=max_spatial_patches,
            video_patch_dim=video_patch_dim,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=encode_inputs,
        )

    for ptoks, denoise_mod in denoise_modules.items():
        name = f"denoise_b1_p{ptoks}"
        forwards[name] = _MiniMaxH3DenoiseForward(
            denoise_mod,
            buffers,
            max_video_tokens=max_video_tokens,
            max_audio_rows=max_audio_rows,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=ptoks,
            inputs=_DENOISE_INPUTS,
        )

    decode_variants: dict[str, VideoVariant] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, v in enumerate(variants):
        name = f"decode_b1_{v.label}"
        video_buf = _video_output_buffer_name(v)
        audio_buf = _audio_output_buffer_name(v)
        dec_mod = decode_modules[v.label]
        profile_toks = dec_mod.video_tokens + dec_mod.audio_rows
        decode_variants[name] = v
        forwards[name] = _MiniMaxH3DecodeForward(
            dec_mod,
            buffers,
            variant=v,
            max_video_tokens=max_video_tokens,
            video_patch_dim=video_patch_dim,
            max_audio_rows=max_audio_rows,
            audio_channels_dim=audio_channels_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=profile_toks,
            inputs=_DECODE_INPUTS,
            output_bindings=(
                OutputReadback(buffer_name=video_buf, rank_zero_only=True),
                OutputReadback(buffer_name=audio_buf, rank_zero_only=True),
            ),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                video_buf,
                pb.VIDEO_NV12_U8,
                rate_hz=VIDEO_FPS,
                default_variant=(index == 0),
            ),
            contract_lib.output_binding(
                audio_buf,
                pb.AUDIO_PCM_F32,
                rate_hz=audio_sr,
                default_variant=False,
            ),
        ]

    buffer_dict = buffers.as_buffer_dict()

    def _seed_for_graph(graph_name: str) -> None:
        sig = signatures[graph_name]
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
        if sig.kind == "vision" and vision_inputs is not None and vision_state is not None:
            vision_inputs.vision_slot.fill_(0)
            vision_inputs.vision_generation.fill_(1)
            n_p = min(16, sig.token_capacity)
            vision_inputs.vision_num_patches.fill_(n_p)
            vision_inputs.vision_cu_seqlens[0] = 0
            vision_inputs.vision_cu_seqlens[1] = n_p
            vision_inputs.vision_feature_offset.fill_(0)
            vision_inputs.vision_pixel_values.zero_()
            vision_inputs.vision_interpolation_indices.zero_()
            vision_inputs.vision_interpolation_weights.zero_()
            vision_inputs.vision_interpolation_weights[:n_p, 0] = 1.0
            vision_inputs.vision_position_ids.zero_()
            for idx in range(n_p):
                vision_inputs.vision_position_ids[idx, 0] = idx // 4
                vision_inputs.vision_position_ids[idx, 1] = idx % 4
            vision_state.feature_slot.fill_(0)
            return

        if sig.kind == "diffusion_decode":
            sample_var = decode_variants[graph_name]
            sample_tok = resolved_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_var = variants_by_profile[sig.token_capacity][0]
            sample_tok = resolved_buckets[0]
        else:
            sample_var = variants[0]
            sample_tok = sig.token_capacity

        buffers.live_rows.fill_(1)
        buffers.row_slot_ids.fill_(-1)
        buffers.row_slot_ids[0] = 0
        buffers.row_generations.fill_(0)
        buffers.row_generations[0] = 1
        buffers.request_state_rows.fill_(0)
        buffers.request_state_rows[0, 0] = 1
        buffers.sampling_seed.fill_(0)
        buffers.sampling_seed[0] = 42
        buffers.image_width.fill_(sample_var.width)
        buffers.image_height.fill_(sample_var.height)
        buffers.video_frames.fill_(sample_var.frames)
        buffers.diffusion_step_count.fill_(params.steps)
        buffers.diffusion_step_index.fill_(0)
        buffers.flow_shift.fill_(DEFAULT_FLOW_SHIFT)
        buffers.audio_flow_shift.fill_(DEFAULT_AUDIO_FLOW_SHIFT)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(8, sample_tok))
        if buffers.prefill_positions is not None:
            buffers.prefill_positions.zero_()
        if buffers.vision_token_indices is not None:
            buffers.vision_token_indices.fill_(-1)
        if vision_state is not None:
            vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "text_token_tags").fill_(1)
        arena.slot_view(1, "has_ref_image").fill_(0)

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    effective_retain = bool(config.retain_graphs or core_storage is not None)

    with torch.no_grad(), torch.cuda.device(torch_device):
        for name, forward_mod in forwards.items():
            _seed_for_graph(name)
            with torch.cuda.stream(stream):
                forward_mod()
                forward_mod()
        stream.synchronize()

        numeric_list: list[torch.Tensor] = [*buffer_dict.values(), arena.memory_capacity]
        if vision_state is not None:
            numeric_list.extend(vision_state.numeric_tensors())
        register_numeric_buffers(numeric_list, core_storage=core_storage)
        register_module_numeric_buffers(
            [
                language_model,
                *([visual] if visual is not None else []),
                transformer,
                vae,
                audio_vae,
                text_stage,
                *vision_encoders.values(),
                *denoise_modules.values(),
                *decode_modules.values(),
                *forwards.values(),
            ],
            core_storage=core_storage,
        )

        for name, forward_mod in forwards.items():
            _seed_for_graph(name)
            graph = capture_graph(retain_graphs=effective_retain)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                forward_mod()

            if core_storage is not None:
                has_metadata = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = (
                    None
                    if (has_metadata or not effective_retain)
                    else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                )
                graph = record_export_graph(
                    graph,
                    core_storage,
                    owners=(forward_mod,),
                    instantiation_flags=inst_flags,
                )
            elif effective_retain:
                instantiate_graph(graph)
            graphs[name] = graph

        arena.backing.zero_()
        if vision_state is not None:
            vision_state.clear()
        buffers.completion_records.zero_()
        for nv12_buf in buffers.nv12_outputs.values():
            nv12_buf.zero_()
        for pcm_buf in buffers.pcm_outputs.values():
            pcm_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_minimax_h3_frontend_and_assets(
        tokenizer_dir,
        processor_dir=processor_dir,
        model_config_dir=model_config_dir,
        enable_vision=enable_vision,
        prompt_encoder=params.prompt_encoder,
    )

    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    vision_contracts: list[dict[str, Any]] = []
    if enable_vision and vision_sigs:
        vision_input_map = {"vision": contract_lib.vision_inputs(vision_input_fields)}
        vision_contracts = contract_lib.graph_contracts(
            vision_sigs,
            vision_input_map,
            continuation=None,
            pending=None,
        )

    diff_input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise",
            core_parameters=("flow_shift", "audio_flow_shift"),
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )

    vision_cap = (
        dict(
            features_per_request=features_per_request,
            max_images=VISION_MAX_IMAGES,
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(resolved_patch_caps),
            feature_slots=image_slots,
        )
        if enable_vision
        else contract_lib.disabled_vision()
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=vocab_size,
        vision=vision_cap,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=_minimax_h3_frontend_contract(
            enable_vision=enable_vision,
            image_token_id=image_token_id,
        ),
        core_parameters=[
            contract_lib.core_parameter(
                "flow_shift",
                default=DEFAULT_FLOW_SHIFT,
                minimum=MIN_FLOW_SHIFT_PARAM,
                maximum=MAX_FLOW_SHIFT,
            ),
            contract_lib.core_parameter(
                "audio_flow_shift",
                default=DEFAULT_AUDIO_FLOW_SHIFT,
                minimum=MIN_FLOW_SHIFT,
                maximum=MAX_FLOW_SHIFT,
            ),
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _minimax_h3_identity(
        model_id=model_id,
        variants=variants,
        quantization=quantization,
        attention=resolved_attention,
        vae_tiling=params.vae_tiling,
        enable_vision=enable_vision,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_buckets,
        default_steps=params.steps,
        max_cond_tokens=max_cond,
        audio_sample_rate=audio_sr,
    )
    server_config = zero_kv_media_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_input_tokens,
        state_rows=slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
        reserve_bytes=NVENC_RESERVE_BYTES,
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "quantization": quantization,
        "attention": resolved_attention,
        "vae_tiling": params.vae_tiling,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": image_slots,
        "vision_vit_bytes": 0 if vision_state is None else vision_state.vit_features.nbytes,
        "vision_ref_bytes": 0 if vision_state is None else vision_state.ref_latents.nbytes,
        "nv12_output_bytes": sum(t.nbytes for t in buffers.nv12_outputs.values()),
        "pcm_output_bytes": sum(t.nbytes for t in buffers.pcm_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "video_variants": [v.label for v in variants],
        "text_buckets": list(resolved_buckets),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": max(config.headroom_bytes, NVENC_RESERVE_BYTES),
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_minimax_h3_weights(
        text_stage,
        transformer,
        vae,
        audio_vae,
        visual=visual,
        include_vae_encoder=enable_vision,
    )

    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=buffers.zero_ranges(),
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            language_model,
            *([visual] if visual is not None else []),
            transformer,
            vae,
            audio_vae,
            text_stage,
            vision_encoders,
            denoise_modules,
            decode_modules,
            forwards,
            stream,
            graph_pool,
            session,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = MINIMAX_H3_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Stream `MiniMaxAI/MiniMax-H3` components from `snapshot` with online FlashInfer MXFP8 quantization."""
    snapshot_path = Path(snapshot)
    params = config.parameters
    quantization = params.quantization
    enable_vision = not params.vision.language_model_only
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    text_encoder_dir = snapshot_path / "text_encoder"
    transformer_dir = snapshot_path / "transformer"

    text_encoder = load_minimax_h3_text_encoder_streaming(
        text_encoder_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=quantization,
        enable_vision=enable_vision,
        output_layer=TEXT_ENCODER_LAYER,
        core_storage=core_storage,
    )
    gc.collect()

    transformer = load_minimax_h3_transformer_streaming(
        transformer_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=quantization,
        core_storage=core_storage,
    )
    gc.collect()

    vae = AutoencoderKLMiniMaxH3.from_pretrained(
        snapshot_path,
        subfolder="vae",
        torch_dtype=config.dtype,
    )
    if not enable_vision:
        vae.encoder = None
        vae.quant_conv = None
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()

    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        snapshot_path,
        subfolder="audio_vae",
        torch_dtype=torch.float32,
    )
    fold_minimax_audio_decoder_and_drop_encoder(audio_vae)
    _move_module_persistent(audio_vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    if quantization != "bf16":
        torch.cuda.empty_cache()

    tokenizer_dir = snapshot_path / "tokenizer"
    if not (tokenizer_dir / "tokenizer.json").is_file():
        tokenizer_dir = snapshot_path / "processor"
    processor_dir = snapshot_path / "processor"
    if not processor_dir.is_dir():
        processor_dir = tokenizer_dir

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        audio_vae=audio_vae,
        tokenizer_dir=tokenizer_dir,
        processor_dir=processor_dir,
        model_config_dir=text_encoder_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        already_materialized=True,
        progress=progress,
    )
