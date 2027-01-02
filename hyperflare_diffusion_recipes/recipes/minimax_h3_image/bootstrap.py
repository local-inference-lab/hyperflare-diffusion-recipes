# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU unified MiniMax-H3-Image (T2I + Edit + MXFP8) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` supporting text-to-image on
`POST /v1/images/generations`, 1 to 3 `<Picture i>` reference images on
`POST /v1/images/edits`, and online streaming `--quantization bf16|mxfp8`:

- Vision encoding graphs (`vision_p*`) running `Cosmos3VisionEncoder` directly on
  Helios `ImageLayoutKind::Qwen` patches for the Qwen3-VL ViT branch (`[merged, ds0,
  ds1, ds2]`) and 4-D FP32 `AutoencoderKLMiniMaxH3Image.encode` on the closest
  aspect-matched `REF_VAE_CANVASES` bucket.
- Prompt encoding graphs (`encode_b1_t*`) running truncated 50-layer pre-final-norm
  Qwen3-VL with 3-D mRoPE, deepstack injection, causal `varlen_attn_out`, hoisted
  `context_embedder` + 2-layer `token_refiner` (bidirectional `varlen_attn_out` masking
  padded prompt keys), per-token MiniMax-H3 modality tags (`0` on vision tokens, `1` on
  text tokens), and fixed `t = 0.999` reference-latent noising into `state_pool`.
- Denoising graphs (`denoise_b1_p*`) packing contiguous `[target | active_text |
  active_refs]`, running 50 `MiniMaxH3ImageTransformerBlock`s with stacked FP32 PDD
  heads selected by `step_index`, and taking one FP32 velocity-form Euler step.
- Decode graphs (`decode_b1_{W}x{H}`) running tiled `AutoencoderKLMiniMaxH3Image`
  decode to contiguous `uint8[1, H, W, 3]` (`IMAGE_RGB_U8`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageRotaryPosEmbed,
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.components.capacity import image_capacity, request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.components.state import scatter_rows
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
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
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionRotaryEmbedding,
)

from hyperflare_diffusion_recipes.components.mxfp8 import FlashInferMXFP8Linear
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
    DiffusionSession,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDecoder,
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
    MiniMaxH3ImageVisionEncoder,
    MiniMaxH3ImageVisionInputs,
    MiniMaxH3ImageVisionState,
    PreparedMiniMaxH3ImageVisionGeneration,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    DEFAULT_QUANTIZATION,
    FIXED_PDD_STEPS,
    INPUT_TEXT_BUCKETS,
    MAX_REF_PATCHES,
    MINIMAX_H3_IMAGE_CHAT_TEMPLATE,
    QUANTIZATION_CHOICES,
    RECIPE,
    REF_VAE_CANVASES,
    REFERENCE_NOISE_AUG,
    TEXT_ENCODER_LAYER,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    VISION_POSITION_EMBEDDINGS,
    MiniMaxH3ImageParameters,
)

_ENCODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
    "prefill_positions",
    "vision_token_indices",
    "vision_feature_slot",
)
_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_step_index",
)
_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
)

_DIT_FP32_PREFIXES: tuple[str, ...] = (
    "proj_in",
    "time_embedder",
    "pdd_proj_out",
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
    label="MiniMax-H3-Image",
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


def is_minimax_h3_image_text_mxfp8_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned `language_model.layers.*` linear projections."""
    return (
        module_name.startswith("layers.")
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def is_minimax_h3_image_dit_mxfp8_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned DiT and refiner attention/FFN projections (excluding AdaLN)."""
    in_block = module_name.startswith("transformer_blocks.") or module_name.startswith(
        "token_refiner.refiner_blocks."
    )
    return (
        in_block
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


def load_minimax_h3_image_text_encoder_streaming(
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
    """Stream `Qwen3VLForConditionalGeneration` shards onto `device`, dropping layers `>= output_layer`, `norm`, and `lm_head`."""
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
                        and is_minimax_h3_image_text_mxfp8_linear(lm_rel, target_mod)
                    )
                )

                if is_quant_target:
                    cpu_tensor = reader.get_tensor(raw_key)
                    if attr_name == "weight":
                        if not isinstance(target_mod, nn.Linear):
                            raise RuntimeError(f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}")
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
                            cpu_tensor, device=torch_device, dtype=torch.bfloat16, core_storage=core_storage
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
                materialized = _materialize_tensor(
                    cpu_tensor, device=torch_device, dtype=dtype, core_storage=core_storage
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized text-encoder biases arrived without weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in text_encoder.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in text_encoder.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on Qwen3VLForConditionalGeneration: "
            f"params={meta_params}, buffers={meta_buffers}"
        )
    text_encoder.eval()
    return text_encoder


def load_minimax_h3_image_transformer_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    mxfp8_backend: str = "b12x",
    core_storage: Any = None,
) -> MiniMaxH3ImageTransformer2DModel:
    """Stream `MiniMaxH3ImageTransformer2DModel` shards onto `device`, preserving FP32 modules and quantizing blocks/refiner."""
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")

    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing MiniMaxH3ImageTransformer2DModel config: {config_path}")
    dit_cfg = json.loads(config_path.read_text(encoding="utf-8"))

    torch_device = torch.device(device)
    with torch.device("meta"):
        transformer = MiniMaxH3ImageTransformer2DModel.from_config(dit_cfg)

    transformer.rope = MiniMaxH3ImageRotaryPosEmbed(
        rope_freq_dim=int(transformer.config.rope_freq_dim),
        rope_theta=float(transformer.config.rope_theta),
    )
    _move_module_persistent(transformer.rope, device=torch_device, core_storage=core_storage)

    quantize_dit = quantization == "mxfp8" and torch_device.type == "cuda"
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
                        and is_minimax_h3_image_dit_mxfp8_linear(module_path, target_mod)
                    )
                )

                if is_quant_target:
                    cpu_tensor = reader.get_tensor(key)
                    if attr_name == "weight":
                        if not isinstance(target_mod, nn.Linear):
                            raise RuntimeError(f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}")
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
                            cpu_tensor, device=torch_device, dtype=torch.bfloat16, core_storage=core_storage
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
                        f"unexpected checkpoint parameter {key!r} not present on MiniMaxH3ImageTransformer2DModel"
                    )
                cpu_tensor = reader.get_tensor(key)
                target_dtype = torch.float32 if _is_dit_fp32_module(module_path) else dtype
                materialized = _materialize_tensor(
                    cpu_tensor, device=torch_device, dtype=target_dtype, core_storage=core_storage
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized DiT biases arrived without weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in transformer.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in transformer.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on MiniMaxH3ImageTransformer2DModel: "
            f"params={meta_params}, buffers={meta_buffers}"
        )
    transformer.eval()
    return transformer


class _TextEncoderWeightRoot(nn.Module):
    def __init__(self, embed_tokens: nn.Module, layers: nn.ModuleList) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.layers = layers


def declare_minimax_h3_image_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    visual: nn.Module | None = None,
    denoise_modules: Mapping[int, nn.Module] | None = None,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for MiniMax-H3-Image visual, text, DiT, PDD heads, and VAE."""
    text_root = (
        _TextEncoderWeightRoot(encode_stage.embed_tokens, encode_stage.layers)
        if hasattr(encode_stage, "embed_tokens") and hasattr(encode_stage, "layers")
        else encode_stage
    )
    roots: dict[str, object] = {
        "text_encoder": text_root,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.proj_in": "transformer",
        "dit.context_embedder": "transformer",
        "dit.time_embedder": "transformer",
        "dit.token_refiner": "transformer",
        "dit.norm_out": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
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
        if getattr(vae, "encoder", None) is not None:
            components["vae.encoder"] = "vae"
        if getattr(vae, "quant_conv", None) is not None:
            components["vae.quant_conv"] = "vae"
    if denoise_modules:
        for patch_tokens, denoiser in sorted(denoise_modules.items()):
            key = f"denoiser_p{patch_tokens}"
            roots[key] = denoiser
            components[f"{key}.pdd_weights"] = "pdd_heads"
            components[f"{key}.pdd_biases"] = "pdd_heads"
    else:
        components["dit.pdd_proj_out"] = "pdd_heads"
    return declare_weights(roots, components=components, layers=("blocks", "layers", "transformer_blocks"))


def extract_minimax_h3_image_token_ids(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, int, int]:
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def single_id(token: str) -> int:
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"token {token!r} must encode to one ID in {tok_path}, got {ids!r}")
        tid = int(ids[0])
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")
        return tid

    return single_id("<|vision_start|>"), single_id("<|image_pad|>"), single_id("<|vision_end|>")


def prepare_minimax_h3_image_frontend_and_assets(
    processor_dir: str | Path,
    *,
    model_config_dir: str | Path | None = None,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = MINIMAX_H3_IMAGE_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    proc_path = Path(processor_dir)
    cfg_path = proc_path if model_config_dir is None else Path(model_config_dir)
    encoder = prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    frontend = prepare_frontend(
        proc_path,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )
    proc_cfg = json.loads((proc_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((cfg_path / "config.json").read_text(encoding="utf-8"))
    frontend["image"] = image_settings(proc_cfg, model_cfg, MINIMAX_H3_IMAGE_SPEC)
    assets = frontend_assets(
        proc_path,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(chat_template),
    )
    return frontend, assets


def _minimax_h3_image_frontend_contract(*, image_token_id: int) -> dict[str, Any]:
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


@dataclass(frozen=True)
class _MiniMaxH3ImageExecutionBuffers:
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
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    prefill_positions: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: MiniMaxH3ImageVisionInputs
    vision_state: MiniMaxH3ImageVisionState
    arena: DiffusionStateArena
    rgb_outputs: Mapping[str, torch.Tensor]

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
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "prefill_positions": self.prefill_positions,
            "vision_token_indices": self.vision_token_indices,
            "vision_feature_slot": self.vision_state.feature_slot,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.vision_inputs.buffers())
        result.update(self.rgb_outputs)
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
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.token_ids,
            self.query_lengths,
            self.prefill_positions,
            self.vision_token_indices,
            self.vision_inputs.vision_pixel_values,
            self.vision_inputs.vision_interpolation_indices,
            self.vision_inputs.vision_interpolation_weights,
            self.vision_inputs.vision_position_ids,
            self.vision_inputs.vision_cu_seqlens,
            self.vision_inputs.vision_num_patches,
            self.vision_inputs.vision_generation,
            self.vision_inputs.vision_feature_offset,
            *self.vision_state.zero_tensors(),
            *self.rgb_outputs.values(),
        ]
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _MiniMaxH3ImageExecutionBuffers,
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


class _MiniMaxH3ImageEncodeForward(nn.Module):
    def __init__(
        self,
        encoder: MiniMaxH3ImageTextEncoder,
        transformer: MiniMaxH3ImageTransformer2DModel,
        buffers: _MiniMaxH3ImageExecutionBuffers,
        *,
        token_capacity: int,
        features_per_request: int,
        max_vit_tokens: int,
        max_ref_patches: int,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.transformer = transformer
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.features_per_request = int(features_per_request)
        self.max_vit_tokens = int(max_vit_tokens)

        device = buffers.frame_index.device
        self.ref_noise = PhiloxGaussianNoise(
            (1, buffers.vision_state.max_images, max_ref_patches, patch_dim),
            dtype=torch.float32,
        ).to(device)
        self.register_buffer("ref_noise_aug_t", torch.tensor([REFERENCE_NOISE_AUG], dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer(
            "img_arange",
            torch.arange(buffers.vision_state.max_images, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer("status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        vs = b.vision_state
        state_rows, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
        raw_pos = b.prefill_positions[: self.token_capacity].to(torch.long)
        raw_vis = b.vision_token_indices[: self.token_capacity].to(torch.int32)

        fslot = vs.feature_slot.reshape(1).to(torch.long)
        has_vision_slot = fslot >= 0
        raw_slot = b.row_slot_ids[:1].to(torch.long)
        slot = raw_slot.clamp(0, b.slots - 1)
        row_gen = b.row_generations[:1].to(torch.int64)
        safe_fslot = fslot.clamp(0, vs.feature_slots - 1)

        slot_gen = vs.generation.index_select(0, slot)
        slot_cnt = vs.count.index_select(0, slot)
        fslot_imgs = vs.image_count.index_select(0, safe_fslot)
        fslot_gen = vs.fslot_generation.index_select(0, safe_fslot)
        fslot_own = vs.fslot_owner.index_select(0, safe_fslot).to(torch.long)

        vision_owned = (
            (raw_slot >= 0)
            & (raw_slot < b.slots)
            & (fslot < vs.feature_slots)
            & (slot_gen == row_gen)
            & (slot_cnt > 0)
            & (fslot_gen == row_gen)
            & (fslot_own == raw_slot)
            & (fslot_imgs >= 1)
            & (fslot_imgs <= vs.max_images)
        )
        cond_live = self.token_positions < raw_len
        max_vis = slot_cnt.clamp(0, self.features_per_request)
        vis_indices_valid = (
            ~cond_live
            | (raw_vis == -1)
            | (has_vision_slot & vision_owned & (raw_vis >= 0) & (raw_vis < max_vis))
        ).all()
        num_vis_tokens = (cond_live & (raw_vis >= 0)).sum().reshape(1)
        vis_count_matches = (~has_vision_slot & (num_vis_tokens == 0)) | (
            has_vision_slot & (num_vis_tokens == slot_cnt.to(torch.int64))
        )
        vision_valid = (~has_vision_slot | vision_owned) & vis_indices_valid & vis_count_matches

        has_any_ref = (has_vision_slot & vision_valid & (num_vis_tokens > 0)).reshape(1)
        ref_count = torch.where(has_any_ref, fslot_imgs, torch.zeros_like(fslot_imgs)).to(torch.int32)
        active_imgs = self.img_arange < ref_count

        vit_features = torch.where(
            active_imgs.view(vs.max_images, 1, 1),
            vs.vit_features.index_select(0, safe_fslot).squeeze(0),
            0,
        )
        raw_features = torch.where(
            active_imgs,
            vs.raw_features.index_select(0, safe_fslot).squeeze(0),
            0,
        )
        clean_refs = torch.where(
            active_imgs.view(1, vs.max_images, 1, 1),
            vs.ref_latents.index_select(0, safe_fslot),
            0,
        )
        ref_grids = torch.where(
            active_imgs.view(1, vs.max_images, 1),
            vs.ref_grid.index_select(0, safe_fslot),
            0,
        ).to(torch.int32).contiguous()

        safe_vis = torch.where(has_any_ref, raw_vis, -1)
        refined, tags, live_len = self.encoder.encode_and_refine(
            raw_ids,
            raw_len,
            transformer=self.transformer,
            prefill_positions=raw_pos,
            vision_token_indices=safe_vis,
            vit_features=vit_features,
            has_ref_image=has_any_ref,
            raw_features=raw_features,
            max_vit_tokens=self.max_vit_tokens,
            max_cond_tokens=self.token_capacity,
        )

        # Noise active reference latents once at encode time to fixed t = 0.999.
        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        noise_draw = self.ref_noise(b.sampling_seed[:1])
        t_aug = self.ref_noise_aug_t[0]
        noised_refs = (t_aug * clean_refs + (1.0 - t_aug) * noise_draw).contiguous()
        noised_refs = torch.where(active_imgs.view(1, vs.max_images, 1, 1), noised_refs, 0).contiguous()

        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=refined.device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        scatter_rows(
            refined,
            state_rows,
            arena.region("prompt_embeds"),
            write_active,
            memory_capacity=arena.memory_capacity,
            allow_zero=False,
        )
        scatter_rows(
            tags,
            state_rows,
            arena.region("text_token_tags"),
            write_active,
            memory_capacity=arena.memory_capacity,
            allow_zero=False,
        )
        arena.scatter_region("text_length", live_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_latents", noised_refs, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_grids", ref_grids, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_count", ref_count.reshape(1, 1), state_rows, write_active, allow_zero=False)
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


class _MiniMaxH3ImageDenoiseForward(nn.Module):
    def __init__(
        self,
        denoiser: MiniMaxH3ImageDenoiser,
        buffers: _MiniMaxH3ImageExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.tags_shape = buffers.arena.layout.region("text_token_tags").shape
        self.ref_shape = buffers.arena.layout.region("ref_latents").shape
        self.ref_grids_shape = buffers.arena.layout.region("ref_grids").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        arena = b.arena
        refined = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        tags = torch.empty((1, *self.tags_shape), dtype=torch.int32, device=device)
        live_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        ref_latents = torch.empty((1, *self.ref_shape), dtype=torch.float32, device=device)
        ref_grids = torch.empty((1, *self.ref_grids_shape), dtype=torch.int32, device=device)
        ref_count = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)

        arena.gather_region("prompt_embeds", safe_state_rows, refined)
        arena.gather_region("text_token_tags", safe_state_rows, tags)
        arena.gather_region("text_length", safe_state_rows, live_len)
        arena.gather_region("ref_latents", safe_state_rows, ref_latents)
        arena.gather_region("ref_grids", safe_state_rows, ref_grids)
        arena.gather_region("ref_count", safe_state_rows, ref_count)
        arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = b.diffusion_step_index[:1]
        seed = b.sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)

        next_latents = self.denoiser.forward_refined(
            current_latents,
            refined,
            tags,
            live_len.reshape(1),
            step_index,
            ref_latents=ref_latents,
            ref_grids=ref_grids,
            ref_count=ref_count.reshape(1),
            ref_noise=None,
            image_width=b.image_width[:1],
            image_height=b.image_height[:1],
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region("latents", next_latents, state_rows, active_i32, allow_zero=False)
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


class _MiniMaxH3ImageDecodeForward(nn.Module):
    def __init__(
        self,
        decoder: MiniMaxH3ImageDecoder,
        buffers: _MiniMaxH3ImageExecutionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.rgb_output = buffers.rgb_outputs[resolution.output_buffer_name]

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_state_rows, _ = _resolve_active_rows(b, row_indices=self.row_indices)

        latents = torch.empty((1, self.resolution.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("latents", safe_state_rows, latents)
        rgb = self.decoder(latents)
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        self.rgb_output.copy_(rgb)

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


def _minimax_h3_image_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    max_images: int,
    quantization: str,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "steps": FIXED_PDD_STEPS,
            "max_images": int(max_images),
            "quantization": str(quantization),
            "contract": "minimax-h3-image-edit.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU MiniMax-H3-Image unified graph capture."""

    parameters: MiniMaxH3ImageParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16
    text_encoder_layer: int = TEXT_ENCODER_LAYER

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MiniMaxH3ImageParameters):
            raise TypeError("MiniMax-H3-Image PreparationConfig requires MiniMaxH3ImageParameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: MiniMaxH3ImageTransformer2DModel,
    vae: AutoencoderKLMiniMaxH3Image,
    tokenizer_dir: str | Path,
    processor_dir: str | Path | None = None,
    model_config_dir: str | Path | None = None,
    config: PreparationConfig,
    model_id: str = "MiniMaxAI/MiniMax-H3-Image",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] = INPUT_TEXT_BUCKETS,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    ref_vae_canvases: tuple[tuple[int, int], ...] = REF_VAE_CANVASES,
    max_ref_patches: int = MAX_REF_PATCHES,
    streamed_persistent: bool = False,
) -> PreparedModel:
    """Capture MiniMax-H3-Image `VISION`, `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    params = config.parameters
    patch_size = tuple(transformer.config.patch_size)
    spatial_compression = int(vae.spatial_compression_ratio)
    patch_stride = spatial_compression * patch_size[2]
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    patch_dim = int(transformer.config.in_channels) * patch_size[0] * patch_size[1] * patch_size[2]
    dit_hidden_size = int(transformer.config.hidden_size)

    inner = getattr(text_encoder, "model", text_encoder)
    lm = getattr(inner, "language_model", None)
    visual = getattr(inner, "visual", None)
    if lm is None:
        raise TypeError("expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`")
    if visual is None:
        raise TypeError("unified MiniMax-H3-Image preparation requires `text_encoder.model.visual`")
    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")

    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    input_vocabulary = int(lm.config.vocab_size)
    resolved_buckets = tuple(sorted(set(int(b) for b in text_buckets)))
    max_input_tokens = resolved_buckets[-1]
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    max_patches = resolved_patch_caps[-1]
    max_vit_tokens = max_patches // VISION_PATCHES_PER_FEATURE
    packed_vit_width = (1 + len(visual.config.deepstack_visual_indexes)) * int(visual.config.out_hidden_size)
    max_out_tokens = max(r.patch_tokens for r in resolutions)

    if not streamed_persistent:
        _move_module_persistent(visual, device=torch_device, core_storage=core_storage)
        _move_module_persistent(lm, device=torch_device, core_storage=core_storage)
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    visual.eval()
    lm.eval()
    transformer.eval()
    vae.eval()

    vision_start_id, image_token_id, vision_end_id = extract_minimax_h3_image_token_ids(
        tokenizer_dir, vocab_size=input_vocabulary
    )

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active)
    state_rows = 1 + slots

    prompt_shape = (max_input_tokens, dit_hidden_size)
    latent_shape = (max_out_tokens, patch_dim)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("text_token_tags", (max_input_tokens,), torch.int32),
            ("ref_latents", (int(max_images), int(max_ref_patches), patch_dim), torch.float32),
            ("ref_grids", (int(max_images), 2), torch.int32),
            ("ref_count", (1,), torch.int32),
        ),
    )
    arena = DiffusionStateArena.allocate(
        layout,
        state_rows,
        torch_device,
        storage=core_storage,
        backed_slots=state_rows,
    )
    vision_inputs = MiniMaxH3ImageVisionInputs.allocate(
        torch_device, max_patches=max_patches, pixel_width=VISION_PIXEL_WIDTH
    )
    vision_state = MiniMaxH3ImageVisionState.allocate(
        feature_slots=image_slots,
        request_slots=slots,
        max_images=int(max_images),
        device=torch_device,
        max_vit_tokens=max_vit_tokens,
        packed_vit_width=packed_vit_width,
        max_ref_patches=int(max_ref_patches),
        patch_dim=patch_dim,
        vit_dtype=config.dtype,
    )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _MiniMaxH3ImageExecutionBuffers(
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
        diffusion_step_count=torch.full((slots,), FIXED_PDD_STEPS, dtype=torch.int32, device=torch_device),
        diffusion_step_index=zeros((slots,), torch.int32),
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
        prefill_positions=zeros((max_input_tokens, 3), torch.int32),
        vision_token_indices=torch.full((max_input_tokens,), -1, dtype=torch.int32, device=torch_device),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
        arena=arena,
        rgb_outputs={
            spec.output_buffer_name: zeros((1, spec.height, spec.width, 3), torch.uint8)
            for spec in resolutions
        },
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    vision_encoders: dict[int, MiniMaxH3ImageVisionEncoder] = {
        cap: MiniMaxH3ImageVisionEncoder(
            visual,
            vae,
            patch_capacity=cap,
            max_vit_tokens=max_vit_tokens,
            ref_vae_canvases=ref_vae_canvases,
            max_ref_patches=int(max_ref_patches),
            patch_size=patch_size,
        ).to(torch_device).eval()
        for cap in resolved_patch_caps
    }
    encode_stage = MiniMaxH3ImageTextEncoder(
        text_encoder,
        output_layer=min(config.text_encoder_layer, len(lm.layers)),
        vision_start_token_id=vision_start_id,
        image_token_id=image_token_id,
        vision_end_token_id=vision_end_id,
        num_deepstack=len(visual.config.deepstack_visual_indexes),
    ).to(torch_device).eval()
    denoise_modules: dict[int, MiniMaxH3ImageDenoiser] = {
        patch_tokens: MiniMaxH3ImageDenoiser(
            transformer,
            width=group[0].width,
            height=group[0].height,
            text_seq_len=max_input_tokens,
            resolutions=tuple((r.width, r.height) for r in group),
            ref_vae_canvases=ref_vae_canvases,
            max_ref_patches=int(max_ref_patches),
            max_images=int(max_images),
            spatial_compression_ratio=spatial_compression,
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, MiniMaxH3ImageDecoder] = {
        spec.label: MiniMaxH3ImageDecoder(
            vae, width=spec.width, height=spec.height, squeeze_batch=False
        ).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")

    for cap in reversed(resolved_patch_caps):
        name = f"vision_p{cap}"
        forwards[name] = PreparedMiniMaxH3ImageVisionGeneration(
            vision_encoders[cap],
            vision_inputs,
            vision_state,
            completion_records=buffers.completion_records,
            frame_index=buffers.frame_index,
            submission_sequence=buffers.submission_sequence,
            slots=slots,
            features_per_request=features_per_request,
        )
        signatures[name] = GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=vision_input_fields,
            speculation_enabled=False,
        )

    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _MiniMaxH3ImageEncodeForward(
            encode_stage,
            transformer,
            buffers,
            token_capacity=bucket,
            features_per_request=features_per_request,
            max_vit_tokens=max_vit_tokens,
            max_ref_patches=int(max_ref_patches),
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )

    for patch_tokens in resolutions_by_patches:
        name = f"denoise_b1_p{patch_tokens}"
        forwards[name] = _MiniMaxH3ImageDenoiseForward(
            denoise_modules[patch_tokens],
            buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=patch_tokens,
            inputs=_DENOISE_INPUTS,
        )

    decode_resolutions: dict[str, DiffusionResolutionSpec] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = _MiniMaxH3ImageDecodeForward(
            decode_modules[spec.label],
            buffers,
            resolution=spec,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.IMAGE_RGB_U8,
                default_variant=(index == 0),
            )
        ]

    buffer_dict = buffers.as_buffer_dict()

    def _seed_for_graph(graph_name: str) -> None:
        sig = signatures[graph_name]
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
        if sig.kind == "vision":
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
            sample_res = decode_resolutions[graph_name]
            sample_tok = resolved_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_res = resolutions_by_patches[sig.token_capacity][0]
            sample_tok = resolved_buckets[0]
        else:
            sample_res = resolutions[0]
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
        buffers.image_width.fill_(sample_res.width)
        buffers.image_height.fill_(sample_res.height)
        buffers.diffusion_step_count.fill_(FIXED_PDD_STEPS)
        buffers.diffusion_step_index.fill_(0)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(16, sample_tok))
        buffers.prefill_positions.zero_()
        buffers.vision_token_indices.fill_(-1)
        vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "ref_count").fill_(0)
        arena.slot_view(1, "ref_grids").fill_(ref_vae_canvases[0][0] // spatial_compression)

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

        register_numeric_buffers(
            [
                *buffer_dict.values(),
                arena.memory_capacity,
                *vision_state.numeric_tensors(),
            ],
            core_storage=core_storage,
        )
        register_module_numeric_buffers(
            [
                visual,
                lm,
                transformer,
                vae,
                encode_stage,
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
        vision_state.clear()
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_minimax_h3_image_frontend_and_assets(
        processor_dir or tokenizer_dir,
        model_config_dir=model_config_dir,
        prompt_encoder=params.prompt_encoder,
    )

    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}
    vision_input_map = {"vision": contract_lib.vision_inputs(vision_input_fields)}
    diff_input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise"),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    vision_contracts = contract_lib.graph_contracts(
        vision_sigs, vision_input_map, continuation=None, pending=None
    )
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs, diff_input_map, continuation=continuation, rows=1, outputs=graph_outputs
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        vision=dict(
            features_per_request=features_per_request,
            max_images=int(max_images),
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(resolved_patch_caps),
            feature_slots=image_slots,
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=_minimax_h3_image_frontend_contract(image_token_id=image_token_id),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=FIXED_PDD_STEPS,
            min_steps=FIXED_PDD_STEPS,
            max_steps=FIXED_PDD_STEPS,
        ),
    )

    identity = _minimax_h3_image_identity(
        model_id=model_id,
        resolutions=resolutions,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_buckets,
        max_images=int(max_images),
        quantization=params.quantization,
    )
    server_config = diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_input_tokens,
        state_rows=slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "quantization": params.quantization,
        "max_images": int(max_images),
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": image_slots,
        "vision_vit_bytes": vision_state.vit_features.nbytes,
        "vision_vae_bytes": vision_state.ref_latents.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(resolved_buckets),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_minimax_h3_image_weights(
        encode_stage,
        transformer,
        vae,
        visual=visual,
        denoise_modules=denoise_modules,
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
            visual,
            lm,
            transformer,
            vae,
            encode_stage,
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
    model_id: str = "MiniMaxAI/MiniMax-H3-Image",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Stream `MiniMaxAI/MiniMax-H3-Image` components from `snapshot` and capture unified CUDA graphs."""
    del progress
    snapshot_path = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    text_encoder_dir = snapshot_path / "text_encoder"
    transformer_dir = snapshot_path / "transformer_diffusers"
    if not transformer_dir.is_dir():
        transformer_dir = snapshot_path / "transformer"
    vae_dir = snapshot_path / "vae_diffusers"
    if not vae_dir.is_dir():
        vae_dir = snapshot_path / "vae"

    text_encoder = load_minimax_h3_image_text_encoder_streaming(
        text_encoder_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        enable_vision=True,
        output_layer=config.text_encoder_layer,
        core_storage=core_storage,
    )
    gc.collect()

    transformer = load_minimax_h3_image_transformer_streaming(
        transformer_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        core_storage=core_storage,
    )
    gc.collect()

    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        snapshot_path,
        subfolder=vae_dir.name,
        torch_dtype=config.dtype,
    )

    processor_dir = snapshot_path / "processor"
    if not processor_dir.is_dir():
        processor_dir = snapshot_path / "tokenizer"
    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = processor_dir

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        processor_dir=processor_dir,
        model_config_dir=text_encoder_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        streamed_persistent=True,
    )
