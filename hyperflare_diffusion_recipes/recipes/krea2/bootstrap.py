# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Krea-2-Turbo BF16 and MXFP8 diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES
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
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.cosmos3_vision import Cosmos3VisionMetadata
from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
    DiffusionSession,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.recipes.krea2.model import (
    Krea2Decoder,
    Krea2Denoiser,
    Krea2EditDenoiser,
    Krea2EditTextEncoder,
    Krea2EditVisionEncoder,
    Krea2TextEncoder,
    extract_krea2_tokenizer_ids,
)
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    DISTILLED_TIMESTEP_MU,
    KREA2_CHAT_TEMPLATE,
    KREA2_EDIT_CHAT_TEMPLATE,
    KREA2_TURBO_REPOSITORY,
    MAX_GUIDANCE_SCALE,
    MAX_REF_TOKENS_PER_IMAGE,
    MAX_STEPS,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    PATCH_SIZE,
    PROMPT_INPUT_OVERHEAD,
    PROMPT_PREFIX_TOKENS,
    QUANTIZATION_CHOICES,
    RECIPE,
    REF_CANVASES,
    TEXT_SELECT_LAYERS,
    VAE_SPATIAL_COMPRESSION,
    Krea2Parameters,
    krea2_input_token_capacity,
    krea2_text_buckets,
)


def is_krea2_dit_quantized_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned `transformer_blocks.*` and `text_fusion` block projections."""
    return (
        module_name.startswith(
            (
                "transformer_blocks.",
                "text_fusion.layerwise_blocks.",
                "text_fusion.refiner_blocks.",
            )
        )
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def is_krea2_text_quantized_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned Qwen3-VL `layers.*` projections."""
    return (
        module_name.startswith("layers.")
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def _materialize_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
) -> torch.Tensor:
    contiguous = src.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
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
    """Materialize every unquantized parameter and buffer of `module` onto `device`."""
    for sub in module.modules():
        if isinstance(sub, MXFP8Linear):
            continue
        for name, param in list(sub._parameters.items()):
            if param is None or param.device == device:
                continue
            dst = _materialize_tensor(param.data, device=device, dtype=param.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None or buf.device == device:
                continue
            sub._buffers[name] = _materialize_tensor(
                buf.data, device=device, dtype=buf.dtype, core_storage=core_storage
            )


def _warmup_mxfp8_linears(module: nn.Module, row_counts: Sequence[int], device: torch.device) -> None:
    """Compile and cache `b12x` blockscaled MXFP8 plans for every captured token count."""
    unique_rows = tuple(sorted({int(r) for r in row_counts if int(r) > 0}))
    with torch.no_grad():
        for sub in module.modules():
            if not isinstance(sub, MXFP8Linear):
                continue
            for rows in unique_rows:
                dummy = torch.zeros((rows, sub.in_features), dtype=torch.bfloat16, device=device)
                _ = sub(dummy)


def _krea2_workspace_initial_bytes(
    *,
    max_tokens: int,
    max_k: int,
) -> int:
    return max(128 << 20, int(max_tokens) * int(max_k) * 2) if max_k >= 1024 else max(8 << 20, int(max_tokens) * int(max_k) * 4)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Krea-2-Turbo BF16 and MXFP8 graph capture."""

    parameters: Krea2Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Krea2Parameters):
            raise TypeError("Krea-2-Turbo PreparationConfig requires Krea2Parameters")


def declare_krea2_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    visual: nn.Module | None = None,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Krea-2 text encoder, optional visual tower, DiT, and VAE."""
    text_root = nn.Module()
    text_root.embed_tokens = encode_stage.embed_tokens
    text_root.layers = encode_stage.layers

    roots: dict[str, object] = {
        "text_encoder": text_root,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.img_in": "transformer",
        "dit.time_embed": "transformer",
        "dit.time_mod_proj": "transformer",
        "dit.text_fusion": "transformer",
        "dit.txt_in": "transformer",
        "dit.final_layer": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if visual is not None:
        roots["visual"] = visual
        components["visual.patch_embed"] = "vision"
        components["visual.pos_embed"] = "vision"
        components["visual.merger"] = "vision"
        components["visual.deepstack_merger_list"] = "vision"
        components["vae.encoder"] = "vae"
        components["vae.quant_conv"] = "vae"
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks", "blocks"))


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: Krea2Transformer2DModel,
    vae: AutoencoderKLQwenImage,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = KREA2_TURBO_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: Sequence[int] | None = None,
    select_layers: Sequence[int] = TEXT_SELECT_LAYERS,
    scheduler_config: Mapping[str, Any] | None = None,
    prefix_len: int = PROMPT_PREFIX_TOKENS,
    pad_token_id: int | None = None,
    suffix_token_ids: Sequence[int] | None = None,
    chat_template_override: str | None = KREA2_CHAT_TEMPLATE,
) -> PreparedModel:
    """Capture Krea-2-Turbo CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    if params.quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"unsupported quantization {params.quantization!r}; expected one of {QUANTIZATION_CHOICES}"
        )
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)
    patch_stride = VAE_SPATIAL_COMPRESSION * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    input_token_capacity = krea2_input_token_capacity(max_text_tokens)
    patch_dim = int(transformer.config.in_channels)

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    if lm is None:
        raise TypeError("expected Qwen3VLModel with `language_model`")
    input_vocabulary = int(lm.config.vocab_size)

    resolved_buckets = (
        krea2_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_buckets or resolved_buckets[0] <= prefix_len:
        raise ValueError(
            f"smallest text bucket ({resolved_buckets[0] if resolved_buckets else None}) "
            f"must exceed prefix_len ({prefix_len})"
        )
    if resolved_buckets[-1] > input_token_capacity:
        raise ValueError(
            f"largest text bucket ({resolved_buckets[-1]}) exceeds input_token_capacity ({input_token_capacity})"
        )

    detected_pad, detected_suffix = extract_krea2_tokenizer_ids(tokenizer_dir)
    resolved_pad = detected_pad if pad_token_id is None else int(pad_token_id)
    resolved_suffix = detected_suffix if suffix_token_ids is None else tuple(int(t) for t in suffix_token_ids)

    # Select cuDNN SDPA when running BF16/FP16 with cuDNN-aligned head dimensions (1.9x faster on SM120
    # with Krea 2's boolean text-padding key mask than PyTorch's default MemEfficient/Flash fallback).
    text_head_dim = int(transformer.config.text_hidden_dim) // int(transformer.config.text_num_attention_heads)
    dit_head_dim = int(transformer.config.attention_head_dim)
    if (
        config.dtype in (torch.bfloat16, torch.float16)
        and dit_head_dim % 8 == 0
        and text_head_dim % 8 == 0
        and hasattr(transformer, "set_attention_backend")
    ):
        transformer.set_attention_backend("_native_cudnn")

    encode_stage = Krea2TextEncoder(
        text_encoder,
        transformer,
        max_text_tokens=max_text_tokens,
        select_layers=select_layers,
        prefix_len=prefix_len,
        pad_token_id=resolved_pad,
        suffix_token_ids=resolved_suffix,
    )

    # Drop unused VAE encoder / quant_conv before moving active modules to device.
    if hasattr(vae, "encoder"):
        vae.encoder = None
    if hasattr(vae, "quant_conv"):
        vae.quant_conv = None
    gc.collect()

    workspace_pool: MXFP8WorkspacePool | None = None
    extra_resources: list[Any] = [transformer, vae]
    zero_ranges_extra: list[torch.Tensor] = []

    if params.quantization == "mxfp8":
        max_middle = max_text_tokens - len(resolved_suffix)
        max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
        max_dit_tokens = max_text_tokens + max_patch_tokens
        max_layerwise_tokens = len(select_layers) * max_text_tokens
        max_k = max(
            int(transformer.config.intermediate_size),
            int(transformer.hidden_size),
            int(lm.config.intermediate_size),
        )
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_krea2_workspace_initial_bytes(
                max_tokens=max(max_dit_tokens, max_layerwise_tokens),
                max_k=max_k,
            ),
            core_storage=core_storage,
        )
        quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=workspace_pool,
            predicate=is_krea2_dit_quantized_linear,
            core_storage=core_storage,
        )
        quantize_module_linears_to_mxfp8(
            encode_stage,
            workspace_pool=workspace_pool,
            predicate=is_krea2_text_quantized_linear,
            core_storage=core_storage,
        )
        gc.collect()
        _move_module_persistent(encode_stage, device=torch_device, core_storage=core_storage)
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
        _move_module_persistent(vae, device=torch_device, core_storage=core_storage)

        # Warm up every MXFP8 projection shape before graph capture so plans and workspace
        # capacity settle prior to numeric/zero-range registration.
        te_rows = [min(b, prefix_len + max_middle) + len(resolved_suffix) for b in resolved_buckets]
        compact_rows = [min(b, prefix_len + max_middle) - prefix_len + len(resolved_suffix) for b in resolved_buckets]
        layerwise_rows = [len(select_layers) * c for c in compact_rows]
        dit_rows = [max_text_tokens + spec.patch_tokens for spec in resolutions]
        _warmup_mxfp8_linears(encode_stage.layers, te_rows, torch_device)
        _warmup_mxfp8_linears(transformer.text_fusion.layerwise_blocks, layerwise_rows, torch_device)
        _warmup_mxfp8_linears(transformer.text_fusion.refiner_blocks, compact_rows, torch_device)
        _warmup_mxfp8_linears(transformer.transformer_blocks, dit_rows, torch_device)
        torch.cuda.synchronize(torch_device)
        extra_resources.append(workspace_pool)
        zero_ranges_extra.append(workspace_pool.buffer)

    def build_denoiser(
        patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]
    ) -> Krea2Denoiser:
        del patch_tokens
        return Krea2Denoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            max_text_tokens=max_text_tokens,
            resolutions=group_resolutions,
            default_steps=params.steps,
            max_steps=MAX_STEPS,
            mu=DISTILLED_TIMESTEP_MU,
            scheduler_config=scheduler_config,
            prefix_len=prefix_len,
            suffix_len=len(resolved_suffix),
            patch_size=PATCH_SIZE,
            vae_spatial_compression=VAE_SPATIAL_COMPRESSION,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> Krea2Decoder:
        return Krea2Decoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=VAE_SPATIAL_COMPRESSION,
            squeeze_batch=False,
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template_override=chat_template_override,
    )

    return prepare_diffusion_model(
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        max_text_tokens=input_token_capacity,
        text_embed_dim=int(transformer.hidden_size),
        patch_dim=patch_dim,
        resolutions=resolutions,
        default_steps=params.steps,
        min_steps=MIN_STEPS,
        max_steps=MAX_STEPS,
        encode_module=encode_stage,
        denoise_builder=build_denoiser,
        decode_builder=build_decoder,
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=resolved_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        headroom_bytes=config.headroom_bytes,
        extra_resources=tuple(extra_resources),
        prompt_shape=(max_text_tokens, int(transformer.hidden_size)),
        zero_ranges_extra=tuple(zero_ranges_extra),
        rebuild_weights=declare_krea2_weights(encode_stage, transformer, vae),
    )


def _extract_krea2_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    size = image.get("size", {})
    return {
        "min_pixels": int(size.get("shortest_edge", 65536)),
        "max_pixels": int(size.get("longest_edge", 262144)),
        "position_side": 48,
        "image_token_id": int(model.get("image_token_id", 151655)),
        "video_token_id": int(model.get("video_token_id", 151656)),
    }


KREA2_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="Krea-2-Edit",
    image_processor_fields={
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields={
        "resample": 3,
        "rescale_factor": 1 / 255,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    },
    size_fields={"shortest_edge": 65536, "longest_edge": 262144},
    model_fields={"model_type": "qwen3_vl"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
    },
    extract=_extract_krea2_image_payload,
)

_EDIT_VISION_PATCH_CAPS: tuple[int, ...] = (1024,)
_EDIT_VISION_FEATURES_PER_REQUEST = 1024
_EDIT_VISION_PATCHES_PER_FEATURE = 4
_EDIT_VISION_PIXEL_WIDTH = 1536

_EDIT_ENCODE_INPUTS: tuple[str, ...] = (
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
    "vision_token_indices",
    "vision_feature_slot",
)
_EDIT_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_step_index",
    "guidance_scale",
)
_EDIT_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
)


def _ensure_krea2_preprocessor_dir(tokenizer_dir: Path, text_encoder_dir: Path) -> Path:
    if (tokenizer_dir / "preprocessor_config.json").is_file():
        return tokenizer_dir
    tmp_dir = Path(tempfile.mkdtemp(prefix="krea2-edit-proc-"))
    for item in tokenizer_dir.iterdir():
        target = tmp_dir / item.name
        if not target.exists():
            target.symlink_to(item.resolve())
    proc_cfg = {
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "processor_class": "Qwen3VLProcessor",
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "size": {"shortest_edge": 65536, "longest_edge": 262144},
        "resample": 3,
        "rescale_factor": 1 / 255,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "do_convert_rgb": True,
    }
    (tmp_dir / "preprocessor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")
    if not (tmp_dir / "config.json").is_file() and (text_encoder_dir / "config.json").is_file():
        (tmp_dir / "config.json").symlink_to((text_encoder_dir / "config.json").resolve())
    return tmp_dir


@dataclass(frozen=True)
class _Krea2EditVisionInputs:
    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    def buffers(self) -> tuple[str, ...]:
        return (
            "vision_pixel_values",
            "vision_interpolation_indices",
            "vision_interpolation_weights",
            "vision_position_ids",
            "vision_cu_seqlens",
            "vision_num_patches",
            "vision_slot",
            "vision_generation",
            "vision_feature_offset",
        )

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {n: getattr(self, n) for n in self.buffers()}

    def all_tensors(self) -> list[torch.Tensor]:
        return [getattr(self, n) for n in self.buffers()]


@dataclass(frozen=True)
class _Krea2EditVisionState:
    feature_slot: torch.Tensor
    generation: torch.Tensor
    count: torch.Tensor
    fslot_generation: torch.Tensor
    fslot_owner: torch.Tensor
    image_count: torch.Tensor
    raw_features: torch.Tensor
    vit_features: torch.Tensor
    ref_latents: torch.Tensor
    ref_grids: torch.Tensor
    feature_slots: int
    max_images: int

    def zero_tensors(self) -> list[torch.Tensor]:
        return [
            self.feature_slot,
            self.generation,
            self.count,
            self.fslot_generation,
            self.fslot_owner,
            self.image_count,
            self.raw_features,
            self.vit_features,
            self.ref_latents,
            self.ref_grids,
        ]


@dataclass(frozen=True)
class _Krea2EditBuffers:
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
    guidance_scale: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: _Krea2EditVisionInputs
    vision_state: _Krea2EditVisionState
    arena: DiffusionStateArena
    rgb_outputs: Mapping[str, torch.Tensor]
    slots: int

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {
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
            "guidance_scale": self.guidance_scale,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "vision_token_indices": self.vision_token_indices,
            "vision_feature_slot": self.vision_state.feature_slot,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        d.update(self.vision_inputs.as_dict())
        d.update(self.rgb_outputs)
        return d

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return storage_ranges(
            [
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
                self.guidance_scale,
                self.token_ids,
                self.query_lengths,
                self.vision_token_indices,
                *self.vision_inputs.all_tensors(),
                *self.vision_state.zero_tensors(),
                *self.rgb_outputs.values(),
            ]
        )


def _krea2_edit_active_row(b: _Krea2EditBuffers) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    limit = b.arena.memory_capacity[0].to(torch.int64)
    state_rows = b.request_state_rows[:1, 0].to(torch.int64)
    live = b.live_rows[0].to(torch.int64)
    active = (live > 0) & (state_rows > 0) & (state_rows < limit)
    safe_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_rows, active.to(torch.int32)


class _PreparedKrea2VisionForward(nn.Module):
    def __init__(
        self,
        encoder: Krea2EditVisionEncoder,
        inputs: _Krea2EditVisionInputs,
        state: _Krea2EditVisionState,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)
        device = frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("one_live", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("error_invalid", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("img_arange", torch.arange(state.max_images, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("feat_arange", torch.arange(state.vit_features.shape[1], dtype=torch.int32, device=device), persistent=False)

    def forward(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        cap = e.patch_capacity
        raw_slot = i.vision_slot.to(torch.int64).reshape(1)
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        gen = i.vision_generation.to(torch.int64).reshape(1)
        count = i.vision_num_patches.to(torch.int32).reshape(1)
        offset = i.vision_feature_offset.to(torch.int32).reshape(1)
        features = count // _EDIT_VISION_PATCHES_PER_FEATURE
        fslot_raw = s.feature_slot.to(torch.int64).reshape(1)
        safe_fslot = fslot_raw.clamp(0, s.feature_slots - 1)

        slot_cur_gen = s.generation.index_select(0, safe_slot)
        slot_cur_cnt = s.count.index_select(0, safe_slot)
        fslot_cur_imgs = s.image_count.index_select(0, safe_fslot)
        fslot_cur_gen = s.fslot_generation.index_select(0, safe_fslot)
        fslot_cur_own = s.fslot_owner.index_select(0, safe_fslot).to(torch.int64)
        fslot_rf = s.raw_features.index_select(0, safe_fslot).squeeze(0)
        expected_off = torch.where(self.img_arange < fslot_cur_imgs, fslot_rf, 0).sum().reshape(1).to(torch.int32)
        is_first = offset == 0
        seq_ok = (
            (offset > 0)
            & (slot_cur_gen == gen)
            & (slot_cur_cnt == offset)
            & (fslot_cur_gen == gen)
            & (fslot_cur_own == raw_slot)
            & (fslot_cur_imgs >= 1)
            & (fslot_cur_imgs < s.max_images)
            & (expected_off == offset)
        )
        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (gen > 0)
            & (fslot_raw >= 0)
            & (fslot_raw < s.feature_slots)
            & (count > 0)
            & (count <= cap)
            & ((count % _EDIT_VISION_PATCHES_PER_FEATURE) == 0)
            & (is_first | seq_ok)
        )
        safe_count = torch.where(valid, count, torch.full_like(count, _EDIT_VISION_PATCHES_PER_FEATURE))
        img_idx = torch.where(is_first, torch.zeros_like(fslot_cur_imgs), fslot_cur_imgs).clamp(0, s.max_images - 1)
        new_img_count = torch.where(is_first, torch.ones_like(fslot_cur_imgs), fslot_cur_imgs + 1)
        new_total = offset + features

        meta = Cosmos3VisionMetadata(
            interpolation_indices=i.vision_interpolation_indices[:cap].to(torch.int64),
            interpolation_weights=i.vision_interpolation_weights[:cap],
            position_ids=i.vision_position_ids[:cap].to(torch.int64),
            cu_seqlens=i.vision_cu_seqlens,
            num_patches=safe_count,
        )
        vit_feat, vae_lat, vae_grid = e(i.vision_pixel_values[:cap], meta)

        s.generation.index_copy_(0, safe_slot, torch.where(valid, gen, slot_cur_gen))
        s.count.index_copy_(0, safe_slot, torch.where(valid, new_total, slot_cur_cnt))
        s.fslot_generation.index_copy_(0, safe_fslot, torch.where(valid, gen, fslot_cur_gen))
        s.fslot_owner.index_copy_(
            0, safe_fslot, torch.where(valid, raw_slot.to(torch.int32), s.fslot_owner.index_select(0, safe_fslot))
        )
        s.image_count.index_copy_(0, safe_fslot, torch.where(valid, new_img_count, fslot_cur_imgs))
        upd_rf = torch.where(self.img_arange == img_idx, features, torch.where(is_first, 0, fslot_rf))
        s.raw_features.index_copy_(0, safe_fslot, torch.where(valid, upd_rf, fslot_rf).unsqueeze(0))

        # Write vit_features into feature slot range [offset : offset + features].
        cur_vit = s.vit_features.index_select(0, safe_fslot).squeeze(0)
        base_vit = torch.where(is_first.view(1, 1), torch.zeros_like(cur_vit), cur_vit)
        in_range = (self.feat_arange >= offset) & (self.feat_arange < offset + features)
        src_idx = (self.feat_arange - offset).clamp(0, vit_feat.shape[0] - 1).to(torch.long)
        gathered_vit = vit_feat.to(dtype=cur_vit.dtype).index_select(0, src_idx)
        upd_vit = torch.where(in_range.unsqueeze(-1), gathered_vit, base_vit)
        s.vit_features.index_copy_(0, safe_fslot, torch.where(valid.view(1, 1), upd_vit, cur_vit).unsqueeze(0))

        cur_lat = s.ref_latents.index_select(0, safe_fslot).squeeze(0)
        upd_lat = torch.where(
            (self.img_arange == img_idx).view(s.max_images, 1, 1),
            vae_lat.to(dtype=cur_lat.dtype).unsqueeze(0).expand_as(cur_lat),
            torch.where(is_first.view(1, 1, 1), torch.zeros_like(cur_lat), cur_lat),
        )
        s.ref_latents.index_copy_(0, safe_fslot, torch.where(valid.view(1, 1, 1), upd_lat, cur_lat).unsqueeze(0))

        cur_gr = s.ref_grids.index_select(0, safe_fslot).squeeze(0)
        upd_gr = torch.where(
            (self.img_arange == img_idx).view(s.max_images, 1),
            vae_grid.unsqueeze(0).expand_as(cur_gr),
            torch.where(is_first.view(1, 1), torch.zeros_like(cur_gr), cur_gr),
        )
        s.ref_grids.index_copy_(0, safe_fslot, torch.where(valid.view(1, 1), upd_gr, cur_gr).unsqueeze(0))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=i.vision_slot.reshape(1),
            row_generations=i.vision_generation.reshape(1),
            live_rows=self.one_live,
            consumed_tokens=features.to(torch.int64).reshape(1),
            generated_tokens=self.zero_gen,
            status_value=torch.where(valid, self.status_running, self.status_error),
            error_code=torch.where(valid, self.error_none, self.error_invalid),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Krea2EditEncodeForward(nn.Module):
    def __init__(self, encoder: Krea2EditTextEncoder, buffers: _Krea2EditBuffers, *, token_capacity: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_step", torch.zeros((1, 1), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("img_arange", torch.arange(buffers.vision_state.max_images, dtype=torch.int32, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        vs = b.vision_state
        state_rows, _, active_i32 = _krea2_edit_active_row(b)
        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity]
        raw_vis = b.vision_token_indices[: self.token_capacity]

        fslot = vs.feature_slot.reshape(1).to(torch.int64)
        safe_fslot = fslot.clamp(0, vs.feature_slots - 1)
        slot = b.row_slot_ids[:1].to(torch.int64).clamp(0, b.slots - 1)
        row_gen = b.row_generations[:1].to(torch.int64)
        has_vis = (
            (fslot >= 0)
            & (fslot < vs.feature_slots)
            & (vs.generation.index_select(0, slot) == row_gen)
            & (vs.count.index_select(0, slot) > 0)
            & (vs.fslot_generation.index_select(0, safe_fslot) == row_gen)
        )
        fslot_imgs = vs.image_count.index_select(0, safe_fslot)
        ref_count = torch.where(has_vis, fslot_imgs, torch.zeros_like(fslot_imgs)).to(torch.int32)
        active_imgs = self.img_arange < ref_count
        vit_features = torch.where(
            has_vis.view(1, 1),
            vs.vit_features.index_select(0, safe_fslot).squeeze(0),
            torch.zeros_like(vs.vit_features.index_select(0, safe_fslot).squeeze(0)),
        )
        ref_latents = torch.where(
            active_imgs.view(1, vs.max_images, 1, 1),
            vs.ref_latents.index_select(0, safe_fslot),
            0,
        ).reshape(1, vs.max_images * vs.ref_latents.shape[2], -1).contiguous()
        ref_grids = torch.where(
            active_imgs.view(1, vs.max_images, 1),
            vs.ref_grids.index_select(0, safe_fslot),
            0,
        ).to(torch.int32).contiguous()

        safe_vis = torch.where(has_vis, raw_vis, -1)
        cond_emb, cond_len, uncond_emb, uncond_len = self.encoder(raw_ids, raw_len, safe_vis, vit_features)

        arena = b.arena
        arena.scatter_region("prompt_embeds", cond_emb, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("text_length", cond_len, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("uncond_prompt_embeds", uncond_emb, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("uncond_text_length", uncond_len, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("ref_latents", ref_latents, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("ref_grids", ref_grids, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("ref_count", ref_count.reshape(1, 1), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("step_index", self.zero_step, state_rows, active_i32, allow_zero=False)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=raw_len.to(torch.int64),
            generated_tokens=self.zero_gen,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Krea2EditDenoiseForward(nn.Module):
    def __init__(
        self,
        denoiser: Krea2EditDenoiser,
        buffers: _Krea2EditBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = buffers.arena.layout.region("prompt_embeds").dtype
        self.ref_shape = buffers.arena.layout.region("ref_latents").shape
        self.ref_grids_shape = buffers.arena.layout.region("ref_grids").shape
        self.max_out_tokens = buffers.arena.layout.region("latents").shape[0]
        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_rows, active_i32 = _krea2_edit_active_row(b)
        arena = b.arena

        cond_emb = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        uncond_emb = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        cond_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        uncond_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        ref_lat = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        ref_gr = torch.empty((1, *self.ref_grids_shape), dtype=torch.int32, device=device)
        ref_cnt = torch.empty((1, 1), dtype=torch.int32, device=device)
        full_lat = torch.empty((1, self.max_out_tokens, self.patch_dim), dtype=torch.float32, device=device)
        arena.gather_region("prompt_embeds", safe_rows, cond_emb)
        arena.gather_region("text_length", safe_rows, cond_len)
        arena.gather_region("uncond_prompt_embeds", safe_rows, uncond_emb)
        arena.gather_region("uncond_text_length", safe_rows, uncond_len)
        arena.gather_region("ref_latents", safe_rows, ref_lat)
        arena.gather_region("ref_grids", safe_rows, ref_gr)
        arena.gather_region("ref_count", safe_rows, ref_cnt)
        arena.gather_region("latents", safe_rows, full_lat)

        step_idx = b.diffusion_step_index[:1]
        cur_lat = torch.where((step_idx == 0).view(1, 1, 1), self.noise(b.sampling_seed[:1]), full_lat[:, : self.patch_tokens])
        next_lat = self.denoiser(
            cur_lat,
            cond_emb,
            step_idx,
            text_length=cond_len.reshape(1),
            uncond_prompt_embeds=uncond_emb,
            uncond_text_length=uncond_len.reshape(1),
            ref_latents=ref_lat,
            ref_grids=ref_gr.squeeze(0),
            ref_count=ref_cnt.reshape(1),
            image_width=b.image_width[:1],
            image_height=b.image_height[:1],
            step_count=b.diffusion_step_count[:1],
            guidance_scale=b.guidance_scale[:1],
        )
        if self.patch_tokens < self.max_out_tokens:
            pad = torch.zeros((1, self.max_out_tokens - self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
            full_next = torch.cat((next_lat, pad), dim=1)
        else:
            full_next = next_lat
        next_step = (step_idx + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region("latents", full_next, state_rows, active_i32, allow_zero=False)
        arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)
        progress = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=progress,
            generated_tokens=progress,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Krea2EditDecodeForward(nn.Module):
    def __init__(self, decoder: Krea2Decoder, buffers: _Krea2EditBuffers, *, resolution: DiffusionResolutionSpec, patch_dim: int) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.max_out_tokens = buffers.arena.layout.region("latents").shape[0]
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_rows, _ = _krea2_edit_active_row(b)
        full_lat = torch.empty((1, self.max_out_tokens, self.patch_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("latents", safe_rows, full_lat)
        rgb = self.decoder(full_lat[:, : self.resolution.patch_tokens])
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        b.rgb_outputs[self.resolution.output_buffer_name].copy_(rgb)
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


def _krea2_edit_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    text_buckets: Sequence[int],
    default_steps: int,
    guidance_scale: float,
    max_ref_images: int,
    quantization: str,
) -> str:
    payload = {
        "recipe": "krea2_edit",
        "model_id": model_id,
        "resolutions": [r.label for r in resolutions],
        "text_buckets": list(text_buckets),
        "default_steps": int(default_steps),
        "guidance_scale": float(guidance_scale),
        "max_ref_images": int(max_ref_images),
        "quantization": quantization,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@torch.no_grad()
def prepare_edit_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: Krea2Transformer2DModel,
    vae: AutoencoderKLQwenImage,
    tokenizer_dir: str | Path,
    text_encoder_dir: str | Path | None = None,
    config: PreparationConfig,
    model_id: str = KREA2_TURBO_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: Sequence[int] | None = None,
    select_layers: Sequence[int] = TEXT_SELECT_LAYERS,
    scheduler_config: Mapping[str, Any] | None = None,
    is_distilled: bool = False,
    patch_capacities: tuple[int, ...] = _EDIT_VISION_PATCH_CAPS,
    ref_canvases: tuple[tuple[int, int], ...] = REF_CANVASES,
    max_ref_tokens_per_image: int = MAX_REF_TOKENS_PER_IMAGE,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    pad_token_id: int | None = None,
    suffix_token_ids: Sequence[int] | None = None,
) -> PreparedModel:
    """Capture unified grounded `VISION`, `ENCODE`, `DENOISE`, and `DECODE` graphs for Krea 2 Edit."""
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)
    patch_stride = int(vae_spatial_compression) * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    max_ref_images = int(params.max_reference_images)
    input_token_capacity = max(
        krea2_input_token_capacity(max_text_tokens),
        max_text_tokens + PROMPT_INPUT_OVERHEAD + max_ref_images * 256,
    ) if text_buckets is None else krea2_input_token_capacity(max_text_tokens)
    patch_dim = int(transformer.config.in_channels)

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    visual = getattr(getattr(text_encoder, "model", text_encoder), "visual", None)
    if lm is None or visual is None:
        raise TypeError("Krea 2 Edit requires Qwen3VLModel with both `language_model` and `visual`")
    input_vocabulary = int(lm.config.vocab_size)
    num_ds = len(getattr(visual.config, "deepstack_visual_indexes", ()))
    packed_vit_dim = (1 + num_ds) * int(visual.config.out_hidden_size)

    resolved_buckets = (
        tuple(sorted({*krea2_text_buckets(max_text_tokens), input_token_capacity}))
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if pad_token_id is None or suffix_token_ids is None:
        detected_pad, detected_suffix = extract_krea2_tokenizer_ids(tokenizer_dir)
    else:
        detected_pad, detected_suffix = int(pad_token_id), tuple(int(t) for t in suffix_token_ids)
    resolved_pad = detected_pad if pad_token_id is None else int(pad_token_id)
    resolved_suffix = detected_suffix if suffix_token_ids is None else tuple(int(t) for t in suffix_token_ids)

    encode_stage = Krea2EditTextEncoder(
        text_encoder,
        transformer,
        max_text_tokens=max_text_tokens,
        select_layers=select_layers,
        prefix_len=PROMPT_PREFIX_TOKENS,
        pad_token_id=resolved_pad,
        suffix_token_ids=resolved_suffix,
        num_deepstack_layers=num_ds,
    )
    visual = visual.to(torch_device, dtype=config.dtype).eval()
    encode_stage = encode_stage.to(torch_device, dtype=config.dtype).eval()
    transformer = transformer.to(torch_device, dtype=config.dtype).eval()
    vae = vae.to(torch_device, dtype=config.dtype).eval()

    workspace_pool: MXFP8WorkspacePool | None = None
    extra_resources: list[Any] = [transformer, vae, visual]
    zero_ranges_extra: list[torch.Tensor] = []
    if params.quantization == "mxfp8":
        max_patch_tokens = max(s.patch_tokens for s in resolutions)
        max_seq = max_text_tokens + max_ref_images * max_ref_tokens_per_image + max_patch_tokens
        max_k = max(
            int(transformer.config.intermediate_size),
            int(transformer.hidden_size),
            int(lm.config.intermediate_size),
        )
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_krea2_workspace_initial_bytes(max_tokens=max_seq, max_k=max_k),
            core_storage=core_storage,
        )
        quantize_module_linears_to_mxfp8(
            transformer, workspace_pool=workspace_pool, predicate=is_krea2_dit_quantized_linear, core_storage=core_storage
        )
        quantize_module_linears_to_mxfp8(
            encode_stage, workspace_pool=workspace_pool, predicate=is_krea2_text_quantized_linear, core_storage=core_storage
        )
        _move_module_persistent(encode_stage, device=torch_device, core_storage=core_storage)
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
        extra_resources.append(workspace_pool)
        zero_ranges_extra.append(workspace_pool.buffer)

    slots = request_capacity(config.max_active)
    state_rows = 1 + slots
    max_out_tokens = max(r.patch_tokens for r in resolutions)
    total_ref_tokens = max_ref_images * max_ref_tokens_per_image
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_text_tokens, int(transformer.hidden_size)),
        latent_shape=(max_out_tokens, patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("uncond_prompt_embeds", (max_text_tokens, int(transformer.hidden_size)), config.dtype),
            ("uncond_text_length", (1,), torch.int32),
            ("ref_latents", (total_ref_tokens, patch_dim), config.dtype),
            ("ref_grids", (max_ref_images, 2), torch.int32),
            ("ref_count", (1,), torch.int32),
        ),
    )
    arena = DiffusionStateArena.allocate(layout, state_rows, torch_device, storage=core_storage, backed_slots=state_rows)

    def z(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    resolved_caps = tuple(sorted({int(c) for c in patch_capacities}))
    max_cap = resolved_caps[-1]
    image_slots = max(1, slots)
    vit_feat_cap = _EDIT_VISION_FEATURES_PER_REQUEST
    vision_inputs = _Krea2EditVisionInputs(
        vision_pixel_values=z((max_cap, _EDIT_VISION_PIXEL_WIDTH), torch.float32),
        vision_interpolation_indices=z((max_cap, 4), torch.int64),
        vision_interpolation_weights=z((max_cap, 4), torch.float32),
        vision_position_ids=z((max_cap, 2), torch.int64),
        vision_cu_seqlens=z((2,), torch.int32),
        vision_num_patches=z((1,), torch.int32),
        vision_slot=torch.full((1,), -1, dtype=torch.int32, device=torch_device),
        vision_generation=z((1,), torch.int64),
        vision_feature_offset=z((1,), torch.int32),
    )
    vision_state = _Krea2EditVisionState(
        feature_slot=torch.full((1,), -1, dtype=torch.int32, device=torch_device),
        generation=z((slots,), torch.int64),
        count=z((slots,), torch.int32),
        fslot_generation=z((image_slots,), torch.int64),
        fslot_owner=torch.full((image_slots,), -1, dtype=torch.int32, device=torch_device),
        image_count=z((image_slots,), torch.int32),
        raw_features=z((image_slots, max_ref_images), torch.int32),
        vit_features=z((image_slots, vit_feat_cap, packed_vit_dim), config.dtype),
        ref_latents=z((image_slots, max_ref_images, max_ref_tokens_per_image, patch_dim), config.dtype),
        ref_grids=z((image_slots, max_ref_images, 2), torch.int32),
        feature_slots=image_slots,
        max_images=max_ref_images,
    )
    buffers = _Krea2EditBuffers(
        frame_index=z((1,), torch.int32),
        submission_sequence=z((1,), torch.int64),
        completion_records=z((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
        request_state_rows=z((slots, 1), torch.int32),
        row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=torch_device),
        row_generations=z((slots,), torch.int64),
        live_rows=z((1,), torch.int32),
        sampling_seed=z((slots,), torch.int64),
        image_width=z((slots,), torch.int32),
        image_height=z((slots,), torch.int32),
        diffusion_step_count=torch.full((slots,), params.steps, dtype=torch.int32, device=torch_device),
        diffusion_step_index=z((slots,), torch.int32),
        guidance_scale=torch.full((slots,), params.guidance_scale, dtype=torch.float32, device=torch_device),
        token_ids=z((input_token_capacity,), torch.int32),
        query_lengths=z((slots,), torch.int32),
        vision_token_indices=torch.full((input_token_capacity,), -1, dtype=torch.int32, device=torch_device),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
        arena=arena,
        rgb_outputs={s.output_buffer_name: z((1, s.height, s.width, 3), torch.uint8) for s in resolutions},
        slots=slots,
    )

    vision_encoders = {
        cap: Krea2EditVisionEncoder(
            visual,
            vae,
            patch_capacity=cap,
            ref_canvases=ref_canvases,
            max_ref_tokens=max_ref_tokens_per_image,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
        ).to(torch_device).eval()
        for cap in resolved_caps
    }
    res_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        res_by_patches.setdefault(spec.patch_tokens, []).append(spec)
    denoise_modules = {
        p: Krea2EditDenoiser(
            transformer,
            width=grp[0].width,
            height=grp[0].height,
            max_text_tokens=max_text_tokens,
            max_ref_images=max_ref_images,
            max_ref_tokens_per_image=max_ref_tokens_per_image,
            resolutions=tuple((r.width, r.height) for r in grp),
            default_steps=params.steps,
            max_steps=MAX_STEPS,
            is_distilled=is_distilled,
            mu=DISTILLED_TIMESTEP_MU,
            default_guidance_scale=params.guidance_scale,
            scheduler_config=scheduler_config,
            prefix_len=PROMPT_PREFIX_TOKENS,
            suffix_len=len(resolved_suffix),
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
        ).to(torch_device).eval()
        for p, grp in res_by_patches.items()
    }
    decode_modules = {
        spec.label: Krea2Decoder(
            vae, width=spec.width, height=spec.height, patch_size=PATCH_SIZE, vae_spatial_compression=vae_spatial_compression
        ).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")
    for cap in reversed(resolved_caps):
        name = f"vision_p{cap}"
        forwards[name] = _PreparedKrea2VisionForward(
            vision_encoders[cap],
            vision_inputs,
            vision_state,
            completion_records=buffers.completion_records,
            frame_index=buffers.frame_index,
            submission_sequence=buffers.submission_sequence,
            slots=slots,
        )
        signatures[name] = GraphSignature(
            kind="vision", batch_capacity=1, token_capacity=cap, inputs=vision_input_fields, speculation_enabled=False
        )
    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Krea2EditEncodeForward(encode_stage, buffers, token_capacity=bucket)
        signatures[name] = GraphSignature(kind="diffusion_encode", batch_capacity=1, token_capacity=bucket, inputs=_EDIT_ENCODE_INPUTS)
    for p in res_by_patches:
        name = f"denoise_b1_p{p}"
        forwards[name] = _Krea2EditDenoiseForward(denoise_modules[p], buffers, patch_tokens=p, patch_dim=patch_dim)
        signatures[name] = GraphSignature(kind="diffusion_denoise", batch_capacity=1, token_capacity=p, inputs=_EDIT_DENOISE_INPUTS)
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for idx, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        forwards[name] = _Krea2EditDecodeForward(decode_modules[spec.label], buffers, resolution=spec, patch_dim=patch_dim)
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_EDIT_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(spec.output_buffer_name, pb.IMAGE_RGB_U8, default_variant=(idx == 0))
        ]

    buffer_dict = buffers.as_buffer_dict()

    def _seed(gname: str) -> None:
        sig = signatures[gname]
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
        if sig.kind == "vision":
            vision_inputs.vision_slot.fill_(0)
            vision_inputs.vision_generation.fill_(1)
            vision_inputs.vision_feature_offset.fill_(0)
            vision_inputs.vision_num_patches.fill_(4)
            vision_state.feature_slot.fill_(0)
            vision_inputs.vision_position_ids.zero_()
            vision_inputs.vision_position_ids[1, 1] = 1
            vision_inputs.vision_position_ids[2, 0] = 1
            vision_inputs.vision_position_ids[3] = 1
            vision_inputs.vision_cu_seqlens[0] = 0
            vision_inputs.vision_cu_seqlens[1] = 4
            vision_inputs.vision_cu_seqlens[1:] = 4
        else:
            buffers.live_rows.fill_(1)
            buffers.row_slot_ids.fill_(-1)
            buffers.row_slot_ids[0] = 0
            buffers.row_generations.fill_(1)
            buffers.request_state_rows.fill_(1)
            buffers.sampling_seed.fill_(42)
            buffers.image_width.fill_(resolutions[0].width)
            buffers.image_height.fill_(resolutions[0].height)
            buffers.diffusion_step_count.fill_(params.steps)
            buffers.diffusion_step_index.fill_(0)
            buffers.guidance_scale.fill_(params.guidance_scale)
            buffers.token_ids.fill_(1)
            buffers.query_lengths.fill_(min(max(PROMPT_PREFIX_TOKENS + 2, 8), resolved_buckets[0]))
            buffers.vision_token_indices.fill_(-1)
            vision_state.feature_slot.fill_(-1)

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    effective_retain = bool(config.retain_graphs or core_storage is not None)

    with torch.no_grad(), torch.cuda.device(torch_device):
        for gname, fmod in forwards.items():
            _seed(gname)
            with torch.cuda.stream(stream):
                fmod()
                fmod()
        stream.synchronize()

        register_numeric_buffers([*buffer_dict.values(), arena.memory_capacity, *zero_ranges_extra], core_storage=core_storage)
        register_module_numeric_buffers(
            [encode_stage, *vision_encoders.values(), *denoise_modules.values(), *decode_modules.values(), *forwards.values()],
            core_storage=core_storage,
        )
        for gname, fmod in forwards.items():
            _seed(gname)
            graph = capture_graph(retain_graphs=effective_retain)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                fmod()
            if core_storage is not None:
                has_meta = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = None if (has_meta or not effective_retain) else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                graph = record_export_graph(graph, core_storage, owners=(fmod,), instantiation_flags=inst_flags)
            elif effective_retain:
                instantiate_graph(graph)
            graphs[gname] = graph

        arena.backing.zero_()
        for t in vision_state.zero_tensors():
            t.zero_()
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    tok_path = Path(tokenizer_dir)
    te_dir = tok_path if text_encoder_dir is None else Path(text_encoder_dir)
    proc_path = _ensure_krea2_preprocessor_dir(tok_path, te_dir)
    frontend = prepare_frontend(proc_path, eos_token_ids=(), prompt_encoder=PromptEncoder.PROMPT_JINJA, encode_only=True)
    proc_cfg = json.loads((proc_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((proc_path / "config.json").read_text(encoding="utf-8")) if (proc_path / "config.json").is_file() else {}
    frontend["image"] = image_settings(proc_cfg, model_cfg, KREA2_IMAGE_SPEC)
    assets = frontend_assets(
        proc_path,
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
        chat_template=verified_text_asset(KREA2_EDIT_CHAT_TEMPLATE),
    )

    vision_sigs = {k: v for k, v in signatures.items() if v.kind == "vision"}
    diff_sigs = {k: v for k, v in signatures.items() if v.kind.startswith("diffusion_")}
    vision_contracts = contract_lib.graph_contracts(
        vision_sigs, {"vision": contract_lib.vision_inputs(vision_input_fields)}, continuation=None, pending=None
    )
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        {
            "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
            "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise", core_parameters=("guidance_scale",)),
            "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
        },
        continuation=contract_lib.state_view("state_pool", layout.row_bytes),
        rows=1,
        outputs=graph_outputs,
    )
    image_token_id = int(model_cfg.get("image_token_id", 151655))
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        vision=dict(
            features_per_request=vit_feat_cap,
            max_images=max_ref_images,
            patches_per_feature=_EDIT_VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(resolved_caps),
            feature_slots=image_slots,
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=dict(
            tools=None,
            reasoning=None,
            image_preparation=pb.QWEN_IMAGE_PREPARATION,
            image_layout=pb.QWEN_IMAGE_LAYOUT,
            position_dimensions=3,
            rejected_tokens=[],
            assistant_marker="",
            message_end_markers=[],
            prefix_boundary=None,
            image_tokens=dict(feature_token=image_token_id, span=None),
        ),
        core_parameters=[
            contract_lib.core_parameter(
                "guidance_scale",
                default=float(params.guidance_scale),
                minimum=MIN_GUIDANCE_SCALE,
                maximum=MAX_GUIDANCE_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(default_steps=params.steps, min_steps=MIN_STEPS, max_steps=MAX_STEPS),
    )
    identity = _krea2_edit_identity(
        model_id=model_id,
        resolutions=resolutions,
        text_buckets=resolved_buckets,
        default_steps=params.steps,
        guidance_scale=params.guidance_scale,
        max_ref_images=max_ref_images,
        quantization=params.quantization,
    )
    server_config = diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=input_token_capacity,
        state_rows=slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
    )
    server_config["max_body_bytes"] = 64 * 1024 * 1024
    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "free_device_bytes": int(free_bytes),
        "total_device_bytes": int(total_bytes),
    }
    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=config.max_active,
        session=DiffusionSession(),
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=buffers.zero_ranges(),
        rebuild_weights=declare_krea2_weights(encode_stage, transformer, vae, visual=visual),
        resources=(buffers, encode_stage, vision_encoders, denoise_modules, decode_modules, forwards, stream, graph_pool, *extra_resources),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = KREA2_TURBO_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load Krea-2 (Turbo or Raw) BF16 from `snapshot` and capture its CUDA graphs."""
    del progress
    from transformers import Qwen3VLModel

    snapshot_path = Path(snapshot)
    select_layers: tuple[int, ...] = TEXT_SELECT_LAYERS
    is_distilled = True
    model_index_path = snapshot_path / "model_index.json"
    if model_index_path.is_file():
        model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
        if model_index.get("is_distilled") is False:
            is_distilled = False
        raw_layers = model_index.get("text_encoder_select_layers")
        if isinstance(raw_layers, list) and raw_layers:
            select_layers = tuple(int(i) for i in raw_layers)

    scheduler_config: dict[str, Any] | None = None
    scheduler_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if scheduler_cfg_path.is_file():
        scheduler_config = json.loads(scheduler_cfg_path.read_text(encoding="utf-8"))

    text_encoder = Qwen3VLModel.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    transformer = Krea2Transformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=config.dtype
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
    )

    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    if config.parameters.enable_edit:
        return prepare_edit_from_modules(
            text_encoder=text_encoder,
            transformer=transformer,
            vae=vae,
            tokenizer_dir=tokenizer_dir,
            text_encoder_dir=snapshot_path / "text_encoder",
            config=config,
            model_id=model_id,
            served_model_name=served_model_name,
            core_storage=core_storage,
            select_layers=select_layers,
            scheduler_config=scheduler_config,
            is_distilled=is_distilled,
        )

    # Release unused Qwen3-VL vision tower before GPU capture materializes weights.
    if hasattr(text_encoder, "visual"):
        text_encoder.visual = None
    gc.collect()

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        select_layers=select_layers,
        scheduler_config=scheduler_config,
    )
