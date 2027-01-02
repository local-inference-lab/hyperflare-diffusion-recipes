# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU LTX-2.5 (`text[+image] -> video+audio`) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` exposing Helios `/v1/videos`
(both text-to-video and `input_reference` image-to-video) co-emitting GPU-direct
`VIDEO_NV12_U8` (24 fps BT.709 limited-range NV12) and `AUDIO_PCM_F32` (48 kHz
stereo planar float32 PCM) output buffers for rank-0 hardware NVENC H.264 + AAC/PCM
MP4 muxing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders import (
    AutoencoderKLLTX2Audio,
    AutoencoderKLLTX2Video,
    LTX2Vocoder,
    LTX2VocoderWithBWE,
)
from diffusers.models.condition_embedders import LTX2TextConnectors
from diffusers.models.transformers import LTX2VideoTransformer3DModel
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
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from tokenizers import Tokenizer
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
from transformers.models.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForConditionalGeneration,
    Gemma4UnifiedTextModel,
)

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.nv12 import zero_kv_media_server_config
from hyperflare_diffusion_recipes.components.nvfp4 import (
    NVFP4Linear,
    NVFP4WorkspacePool,
    quantize_module_linears_to_nvfp4,
)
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
from hyperflare_diffusion_recipes.recipes.ltx25.model import (
    LTX25AudioVideoDecoder,
    LTX25Denoiser,
    LTX25TextEncoder,
    LTX25VisionEncoder,
    LTX25VisionInputs,
    LTX25VisionState,
    PreparedLTX25VisionGeneration,
    resolve_gemma4_language_model,
)
from hyperflare_diffusion_recipes.recipes.ltx25.recipe import (
    AUDIO_OUTPUT_CHANNELS,
    AUDIO_OUTPUT_SAMPLE_RATE,
    DISTILLED_SIGMA_VALUES,
    FIXED_DISTILLED_STEPS,
    INPUT_TEXT_BUCKETS,
    LTX25_CHAT_TEMPLATE,
    LTX25_IMAGE_BREAK_TOKEN,
    LTX25_IMAGE_END_TOKEN,
    LTX25_IMAGE_TOKEN,
    LTX25_REPOSITORY,
    LTX25Parameters,
    MAX_TEXT_SEQ_LEN,
    NVENC_RESERVE_BYTES,
    RECIPE,
    REFINEMENT_SIGMAS,
    VIDEO_FPS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGE_SIZE,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCH_SIZE,
    VISION_PATCHES_PER_FEATURE,
    VISION_SPATIAL_MERGE_SIZE,
    video_variant_audio_samples,
    video_variant_audio_tokens,
)
from hyperflare_diffusion_recipes.recipes.ltx25.refinement import (
    UPSAMPLER_SHA256,
    LatentRefinement,
    load_upsampler,
)

# Register checkpoint-stored module buffers on Gemma4 text layers, LTX2 VAEs, and
# `LTX2VocoderWithBWE` so `declared_views()` classifies every persistent weight and
# filter/STFT buffer under `weights/` with zero leakage into `initial-state.safetensors`.
for _module_type, _buffer_names in (
    (
        "transformers.models.gemma4_unified.modeling_gemma4_unified.Gemma4UnifiedTextDecoderLayer",
        ("layer_scalar",),
    ),
    (
        "diffusers.models.autoencoders.autoencoder_kl_ltx2.AutoencoderKLLTX2Video",
        ("latents_mean", "latents_std"),
    ),
    (
        "diffusers.models.autoencoders.autoencoder_kl_ltx2_audio.AutoencoderKLLTX2Audio",
        ("latents_mean", "latents_std"),
    ),
    ("diffusers.models.autoencoders.vocoder_ltx2.DownSample1d", ("filter",)),
    ("diffusers.models.autoencoders.vocoder_ltx2.UpSample1d", ("filter",)),
    ("diffusers.models.autoencoders.vocoder_ltx2.MelSTFT", ("mel_basis",)),
    ("diffusers.models.autoencoders.vocoder_ltx2.CausalSTFT", ("forward_basis", "inverse_basis")),
):
    declare_module_buffers(_module_type, _buffer_names)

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

_DIT_UNQUANTIZED_PREFIXES: tuple[str, ...] = (
    "proj_in",
    "audio_proj_in",
    "proj_out",
    "audio_proj_out",
    "time_embed",
    "audio_time_embed",
    "av_cross_attn_",
    "prompt_adaln",
    "audio_prompt_adaln",
    "caption_projection",
    "audio_caption_projection",
)


def _extract_ltx25_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image, model
    return {
        "patch_size": VISION_PATCH_SIZE,
        "spatial_merge_size": VISION_SPATIAL_MERGE_SIZE,
        "max_image_size": VISION_MAX_IMAGE_SIZE,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_token": LTX25_IMAGE_TOKEN,
        "image_break_token": LTX25_IMAGE_BREAK_TOKEN,
        "image_end_token": LTX25_IMAGE_END_TOKEN,
    }


LTX25_IMAGE_SPEC = ImageProcessorSpec(
    profile="max_side_patch_merge",
    label="LTX-2.5",
    requires_preprocessor=False,
    extract=_extract_ltx25_image_payload,
)


def prune_ltx25_unused_submodules(
    text_encoder: nn.Module,
    vae: AutoencoderKLLTX2Video,
    audio_vae: AutoencoderKLLTX2Audio,
    *,
    enable_vision: bool = True,
) -> Gemma4UnifiedTextModel:
    """Drop unused Gemma4 vision/audio/`lm_head` and VAE encoder submodules before GPU materialization."""
    if hasattr(text_encoder, "lm_head"):
        text_encoder.lm_head = None
    inner = getattr(text_encoder, "model", None)
    if inner is not None:
        for attr in ("embed_vision", "vision_embedder", "embed_audio"):
            if hasattr(inner, attr):
                setattr(inner, attr, None)
    # LTX-2.5 generates audio from Gaussian latents and never encodes input waveforms.
    if hasattr(audio_vae, "encoder"):
        audio_vae.encoder = None
    if not enable_vision and hasattr(vae, "encoder"):
        vae.encoder = None
    gc.collect()
    lang_model = resolve_gemma4_language_model(text_encoder)
    if hasattr(lang_model, "config") and lang_model.config is not None:
        lang_model.config.allow_global_per_layer_attribute_access = True
    return lang_model


def _should_quantize_gemma4_linear(_name: str, lin: nn.Linear) -> bool:
    return (
        lin.weight.dtype == torch.bfloat16
        and lin.in_features % 128 == 0
        and lin.out_features >= 64
        and lin.out_features % 64 == 0
    )


def _should_quantize_connector_linear(name: str, lin: nn.Linear) -> bool:
    if name.endswith("to_gate_logits"):
        return False
    return (
        lin.weight.dtype == torch.bfloat16
        and lin.in_features % 128 == 0
        and lin.out_features >= 64
        and lin.out_features % 64 == 0
    )


def _should_quantize_dit_linear(name: str, lin: nn.Linear) -> bool:
    if name.endswith("to_gate_logits") or name.startswith(_DIT_UNQUANTIZED_PREFIXES):
        return False
    return (
        lin.weight.dtype == torch.bfloat16
        and lin.in_features % 128 == 0
        and lin.out_features >= 64
        and lin.out_features % 64 == 0
    )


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
    """Materialize unquantized parameters into persistent storage and buffers according to declaration."""
    for sub in module.modules():
        if isinstance(sub, (MXFP8Linear, NVFP4Linear)):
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


def _quantize_and_move_component(
    module: nn.Module,
    *,
    quantization: str,
    predicate: Any,
    target_submodules: Sequence[nn.Module] | None = None,
    mxfp8_pool: MXFP8WorkspacePool | None,
    nvfp4_pool: NVFP4WorkspacePool | None,
    device: torch.device,
    core_storage: Any,
) -> None:
    """Stream online MXFP8 or NVFP4 conversion on `module` before moving remaining weights to `device`."""
    quant_targets = (module,) if target_submodules is None else tuple(target_submodules)
    if quantization == "mxfp8":
        assert mxfp8_pool is not None
        for target in quant_targets:
            quantize_module_linears_to_mxfp8(
                target,
                workspace_pool=mxfp8_pool,
                predicate=predicate,
                core_storage=core_storage,
            )
        gc.collect()
    elif quantization == "nvfp4":
        assert nvfp4_pool is not None
        for target in quant_targets:
            quantize_module_linears_to_nvfp4(
                target,
                workspace_pool=nvfp4_pool,
                predicate=predicate,
                core_storage=core_storage,
            )
        gc.collect()
    _move_module_persistent(module, device=device, core_storage=core_storage)
    gc.collect()


def _warmup_quantized_linears(module: nn.Module, row_counts: Sequence[int], device: torch.device) -> None:
    """Prepare and cache `b12x` blockscaled GEMM plans for every captured token count `M`."""
    unique_rows = tuple(sorted({int(r) for r in row_counts if int(r) > 0}))
    for sub in module.modules():
        if not isinstance(sub, (MXFP8Linear, NVFP4Linear)):
            continue
        for rows in unique_rows:
            dummy = torch.zeros((rows, sub.in_features), dtype=torch.bfloat16, device=device)
            _ = sub(dummy)


def declare_ltx25_weights(
    language_model: nn.Module,
    connectors: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    audio_vae: nn.Module,
    vocoder: nn.Module,
    *,
    upsampler: nn.Module | None = None,
    include_vae_encoder: bool = True,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for LTX-2.5 Gemma4, Connectors, DiT, VAEs, and Vocoder."""
    lm = resolve_gemma4_language_model(language_model)
    roots: dict[str, object] = {
        "text_encoder": lm,
        "connectors": connectors,
        "dit": transformer,
        "vae": vae,
        "audio_vae": audio_vae,
        "vocoder": vocoder,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "text_encoder.norm": "text_encoder",
        "connectors": "connectors",
        "dit.proj_in": "transformer",
        "dit.audio_proj_in": "transformer",
        "dit.time_embed": "transformer",
        "dit.audio_time_embed": "transformer",
        "dit.av_cross_attn_video_scale_shift": "transformer",
        "dit.av_cross_attn_audio_scale_shift": "transformer",
        "dit.av_cross_attn_video_a2v_gate": "transformer",
        "dit.av_cross_attn_audio_v2a_gate": "transformer",
        "dit.scale_shift_table": "transformer",
        "dit.audio_scale_shift_table": "transformer",
        "dit.proj_out": "transformer",
        "dit.audio_proj_out": "transformer",
        "vae.latents_mean": "vae",
        "vae.latents_std": "vae",
        "vae.decoder": "vae",
        "audio_vae.latents_mean": "audio_vae",
        "audio_vae.latents_std": "audio_vae",
        "audio_vae.decoder": "audio_vae",
        "vocoder": "vocoder",
    }
    for opt_dit_attr in (
        "keyframes_abs_pos_embedding",
        "prompt_adaln",
        "audio_prompt_adaln",
        "caption_projection",
        "audio_caption_projection",
    ):
        if getattr(transformer, opt_dit_attr, None) is not None:
            components[f"dit.{opt_dit_attr}"] = "transformer"
    if include_vae_encoder and getattr(vae, "encoder", None) is not None:
        components["vae.encoder"] = "vae"
    if upsampler is not None:
        roots["upsampler"] = upsampler
        components["upsampler"] = "upsampler"
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks"))


def extract_ltx25_token_ids(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, int, int]:
    """Extract atomic `(image_id, break_id, end_id)` sentinel IDs from `tokenizer.json`."""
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
        single_id(LTX25_IMAGE_TOKEN),
        single_id(LTX25_IMAGE_BREAK_TOKEN),
        single_id(LTX25_IMAGE_END_TOKEN),
    )


def prepare_ltx25_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    enable_vision: bool = True,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = LTX25_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Build Helios frontend settings and verified tokenizer/chat-template assets for LTX-2.5."""
    tok_path = Path(tokenizer_dir)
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
        frontend["image"] = image_settings({}, {}, LTX25_IMAGE_SPEC)
    assets = frontend_assets(
        tok_path,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(chat_template),
    )
    return frontend, assets


def _ltx25_frontend_contract(
    *,
    enable_vision: bool,
    image_id: int,
) -> dict[str, Any]:
    """Build pure-diffusion `FrontendContract` with optional row-broken I2V conditioning."""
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
        image_preparation=pb.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION,
        image_layout=pb.ROW_BROKEN_IMAGE_LAYOUT,
        position_dimensions=0,
        rejected_tokens=[],
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=dict(
            feature_token=int(image_id),
            span=None,
        ),
    )


def _video_output_buffer_name(variant: VideoVariant) -> str:
    return f"nv12_output_{variant.label}"


def _audio_output_buffer_name(variant: VideoVariant) -> str:
    return f"pcm_output_{variant.label}"


@dataclass(frozen=True)
class _LTX25ExecutionBuffers:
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
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    vision_token_indices: torch.Tensor | None
    vision_inputs: LTX25VisionInputs | None
    vision_state: LTX25VisionState | None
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
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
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
            self.token_ids,
            self.query_lengths,
            *self.nv12_outputs.values(),
            *self.pcm_outputs.values(),
        ]
        if self.vision_token_indices is not None:
            zero_tensors.append(self.vision_token_indices)
        if self.vision_inputs is not None:
            zero_tensors.extend(
                [
                    self.vision_inputs.vision_pixel_values,
                    self.vision_inputs.vision_position_ids,
                    self.vision_inputs.vision_cu_seqlens,
                    self.vision_inputs.vision_num_patches,
                    self.vision_inputs.vision_num_features,
                    self.vision_inputs.vision_generation,
                    self.vision_inputs.vision_feature_offset,
                ]
            )
        if self.vision_state is not None:
            zero_tensors.extend(
                [
                    self.vision_state.generation,
                    self.vision_state.count,
                    self.vision_state.ref_latents,
                ]
            )
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _LTX25ExecutionBuffers,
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


class _LTX25EncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one input-token bucket."""

    def __init__(
        self,
        encoder: LTX25TextEncoder,
        buffers: _LTX25ExecutionBuffers,
        *,
        token_capacity: int,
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
            per_canvas = vs.ref_latents.index_select(0, safe_fslot).squeeze(0)  # [C, P, D_v]
            chosen_ref = per_canvas.index_select(0, c_idx.to(torch.int64))      # [1, P, D_v]
            ref_first = torch.where(has_ref_image.view(1, 1, 1), chosen_ref, 0).to(self.prompt_dtype).contiguous()
            safe_vis = torch.where(has_ref_image, raw_vis, -1)
        else:
            vision_valid = torch.ones((1,), dtype=torch.bool, device=device)
            has_ref_image = torch.zeros((1,), dtype=torch.bool, device=device)
            ref_first = torch.zeros(
                (1, self.max_spatial_patches, self.video_patch_dim),
                dtype=self.prompt_dtype,
                device=device,
            )
            safe_vis = None

        video_embeds, audio_embeds, conn_mask, text_len = self.encoder(raw_ids, raw_len, safe_vis)
        video_embeds = video_embeds.to(dtype=self.prompt_dtype).contiguous()
        audio_embeds = audio_embeds.to(dtype=self.prompt_dtype).contiguous()

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        arena.scatter_region("prompt_embeds", video_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("audio_prompt_embeds", audio_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("prompt_attention_mask", conn_mask, state_rows, write_active, allow_zero=False)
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


class _LTX25DenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one `(video_tokens, audio_tokens)` profile."""

    def __init__(
        self,
        denoiser: LTX25Denoiser,
        buffers: _LTX25ExecutionBuffers,
        *,
        two_stage: bool,
        video_tokens: int,
        video_patch_dim: int,
        max_video_tokens: int,
        audio_tokens: int,
        audio_patch_dim: int,
        max_audio_tokens: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.two_stage = two_stage
        self.exec_buffers = buffers
        self.video_tokens = int(video_tokens)
        self.video_patch_dim = int(video_patch_dim)
        self.max_video_tokens = int(max_video_tokens)
        self.audio_tokens = int(audio_tokens)
        self.audio_patch_dim = int(audio_patch_dim)
        self.max_audio_tokens = int(max_audio_tokens)
        self.video_prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.audio_prompt_shape = buffers.arena.layout.region("audio_prompt_embeds").shape
        self.mask_shape = buffers.arena.layout.region("prompt_attention_mask").shape
        self.ref_shape = buffers.arena.layout.region("ref_first_frame").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.video_noise = PhiloxGaussianNoise(
            (1, self.video_tokens, self.video_patch_dim), dtype=torch.float32
        ).to(device)
        self.audio_noise = PhiloxGaussianNoise(
            (1, self.audio_tokens, self.audio_patch_dim), dtype=torch.float32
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
        if self.audio_tokens < self.max_audio_tokens:
            return F.pad(tensor, (0, 0, 0, self.max_audio_tokens - self.audio_tokens)).contiguous()
        return tensor.contiguous()

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        arena = b.arena
        v_prompt = torch.empty((1, *self.video_prompt_shape), dtype=self.prompt_dtype, device=device)
        a_prompt = torch.empty((1, *self.audio_prompt_shape), dtype=self.prompt_dtype, device=device)
        p_mask = torch.empty((1, *self.mask_shape), dtype=torch.int32, device=device)
        ref_first = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        full_v_latents = torch.empty(
            (1, self.max_video_tokens, self.video_patch_dim), dtype=torch.float32, device=device
        )
        full_a_latents = torch.empty(
            (1, self.max_audio_tokens, self.audio_patch_dim), dtype=torch.float32, device=device
        )

        arena.gather_region("prompt_embeds", safe_state_rows, v_prompt)
        arena.gather_region("audio_prompt_embeds", safe_state_rows, a_prompt)
        arena.gather_region("prompt_attention_mask", safe_state_rows, p_mask)
        arena.gather_region("ref_first_frame", safe_state_rows, ref_first)
        arena.gather_region("has_ref_image", safe_state_rows, has_ref)
        arena.gather_region("latents", safe_state_rows, full_v_latents)
        arena.gather_region("audio_latents", safe_state_rows, full_a_latents)

        step_index = b.diffusion_step_index[:1]
        seed = b.sampling_seed[:1]
        is_first = (step_index == 0).view(1, 1, 1)

        init_v = self.video_noise(seed, subsequence=0)
        init_a = self.audio_noise(seed, subsequence=1)
        cur_v = torch.where(is_first, init_v, full_v_latents[:, : self.video_tokens])
        cur_a = torch.where(is_first, init_a, full_a_latents[:, : self.audio_tokens])

        width, height = b.image_width[:1], b.image_height[:1]
        if self.two_stage:
            width, height = width // 2, height // 2
            ref_first = ref_first[:, -self.denoiser.max_spatial_patches :]
        next_v, next_a = self.denoiser(
            cur_v,
            cur_a,
            ref_first,
            has_ref.reshape(1),
            v_prompt,
            a_prompt,
            p_mask,
            step_index,
            width,
            height,
            b.video_frames[:1],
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


class _LTX25DecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable co-emitting NV12 video + 48 kHz stereo PCM."""

    def __init__(
        self,
        decoder: LTX25AudioVideoDecoder,
        refinement: LatentRefinement | None,
        buffers: _LTX25ExecutionBuffers,
        *,
        variant: VideoVariant,
        max_video_tokens: int,
        video_patch_dim: int,
        max_audio_tokens: int,
        audio_patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.refinement = refinement
        self.exec_buffers = buffers
        self.variant = variant
        self.video_tokens = int(decoder.video_tokens)
        self.audio_tokens = int(decoder.audio_tokens)
        self.max_video_tokens = int(max_video_tokens)
        self.video_patch_dim = int(video_patch_dim)
        self.max_audio_tokens = int(max_audio_tokens)
        self.audio_patch_dim = int(audio_patch_dim)
        self.prompt_dtype = prompt_dtype
        self.ref_shape = buffers.arena.layout.region("ref_first_frame").shape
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
        full_a = torch.empty((1, self.max_audio_tokens, self.audio_patch_dim), dtype=torch.float32, device=device)
        ref_first = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        b.arena.gather_region("latents", safe_state_rows, full_v)
        b.arena.gather_region("audio_latents", safe_state_rows, full_a)
        b.arena.gather_region("ref_first_frame", safe_state_rows, ref_first)
        b.arena.gather_region("has_ref_image", safe_state_rows, has_ref)

        audio = full_a[:, : self.audio_tokens]
        if self.refinement is None:
            video = full_v[:, : self.video_tokens]
        else:
            def gather(name: str, dtype: torch.dtype) -> torch.Tensor:
                shape = b.arena.layout.region(name).shape
                value = torch.empty((1, *shape), dtype=dtype, device=device)
                b.arena.gather_region(name, safe_state_rows, value)
                return value

            ref_first = ref_first[:, : self.decoder.f0_tokens]
            video, audio = self.refinement(
                self.decoder,
                full_v[:, : self.video_tokens // 4],
                audio,
                ref_first,
                has_ref.reshape(1),
                gather("seed", torch.int64).reshape(1),
                gather("prompt_embeds", self.prompt_dtype),
                gather("audio_prompt_embeds", self.prompt_dtype),
                gather("prompt_attention_mask", torch.int32),
                b.image_width[:1],
                b.image_height[:1],
                b.video_frames[:1],
            )
        nv12, pcm = self.decoder(video, audio, ref_first, has_ref)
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


def _ltx25_identity(
    *,
    model_id: str,
    variants: Sequence[VideoVariant],
    quantization: str,
    vae_tiling: bool,
    enable_vision: bool,
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    steps: int,
    audio_sample_rate: int,
    two_stage: bool = False,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "variants": [[v.width, v.height, v.frames, VIDEO_FPS, audio_sample_rate] for v in variants],
            "quantization": quantization,
            "vae_tiling": bool(vae_tiling),
            "enable_vision": bool(enable_vision),
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "steps": int(steps),
            "sigmas": list(DISTILLED_SIGMA_VALUES),
            "contract": "ltx-2.5-distilled.v1",
            **({"refinement_sigmas": REFINEMENT_SIGMAS, "spatial_upscaler": UPSAMPLER_SHA256} if two_stage else {}),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU LTX-2.5 joint Audio+Video graph capture."""

    parameters: LTX25Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, LTX25Parameters):
            raise TypeError("LTX-2.5 PreparationConfig requires LTX25Parameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: Gemma4UnifiedForConditionalGeneration | Gemma4UnifiedTextModel | nn.Module,
    connectors: LTX2TextConnectors,
    transformer: LTX2VideoTransformer3DModel,
    vae: AutoencoderKLLTX2Video,
    audio_vae: AutoencoderKLLTX2Audio,
    vocoder: LTX2Vocoder | LTX2VocoderWithBWE,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = LTX25_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    scheduler_config: Mapping[str, Any] | None = None,
    text_buckets: tuple[int, ...] = INPUT_TEXT_BUCKETS,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_text_seq_len: int = MAX_TEXT_SEQ_LEN,
    mxfp8_pool: MXFP8WorkspacePool | None = None,
    nvfp4_pool: NVFP4WorkspacePool | None = None,
    upsampler: nn.Module | None = None,
    already_materialized: bool = False,
    progress: Any = None,
) -> PreparedModel:
    """Capture LTX-2.5 `VISION` (optional), `ENCODE`, `DENOISE`, and joint A/V `DECODE` CUDA graphs."""
    del progress
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    variants = params.video_variants.parsed()
    if not variants:
        raise ValueError("LTX-2.5 requires at least one video variant")

    enable_vision = not params.vision.language_model_only
    language_model = prune_ltx25_unused_submodules(
        text_encoder,
        vae,
        audio_vae,
        enable_vision=enable_vision,
    )

    if params.vae_tiling:
        vae.enable_tiling()
    else:
        vae.disable_tiling()

    vocab_size = int(language_model.config.vocab_size)
    video_text_dim = int(connectors.config.video_hidden_dim)
    audio_text_dim = int(connectors.config.audio_hidden_dim)
    video_patch_dim = int(transformer.config.in_channels)
    audio_patch_dim = int(transformer.config.audio_in_channels)
    tr_patch_size = int(transformer.config.patch_size)
    tr_patch_size_t = int(transformer.config.patch_size_t)
    v_spatial = int(vae.spatial_compression_ratio)
    v_temporal = int(vae.temporal_compression_ratio)
    a_sr = int(audio_vae.config.sample_rate)
    a_hop = int(audio_vae.config.mel_hop_length)
    a_tcomp = int(audio_vae.temporal_compression_ratio)
    out_audio_sr = int(getattr(vocoder.config, "output_sampling_rate", AUDIO_OUTPUT_SAMPLE_RATE))
    out_audio_ch = int(getattr(vocoder.config, "out_channels", AUDIO_OUTPUT_CHANNELS))

    def _v_toks(v: VideoVariant) -> int:
        t_lat = (v.frames - 1) // v_temporal + 1
        h_lat = v.height // v_spatial
        w_lat = v.width // v_spatial
        return (t_lat // tr_patch_size_t) * (h_lat // tr_patch_size) * (w_lat // tr_patch_size)

    def _v_f0_toks(v: VideoVariant) -> int:
        return ((v.height // v_spatial) // tr_patch_size) * ((v.width // v_spatial) // tr_patch_size)

    def _a_toks(v: VideoVariant) -> int:
        return video_variant_audio_tokens(
            v,
            fps=float(VIDEO_FPS),
            audio_sample_rate=a_sr,
            audio_hop_length=a_hop,
            audio_temporal_compression=a_tcomp,
        )

    resolved_text_buckets = tuple(sorted(set(int(b) for b in text_buckets)))
    max_input_tokens = resolved_text_buckets[-1]
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities))) if enable_vision else ()
    if params.two_stage != (upsampler is not None):
        raise ValueError("--two-stage and the spatial upsampler must be supplied together")
    if params.two_stage and (v_spatial, v_temporal, tr_patch_size, tr_patch_size_t) != (32, 8, 1, 1):
        raise ValueError("LTX-2.5 spatial upsampling requires 32×8 VAE compression and unit transformer patches")

    def denoise_variant(v: VideoVariant) -> VideoVariant:
        return VideoVariant(v.width // 2, v.height // 2, v.frames) if params.two_stage else v

    max_video_tokens = max(_v_toks(denoise_variant(v)) for v in variants)
    max_spatial_patches = max(_v_f0_toks(v) for v in variants)
    denoise_patches = max(_v_f0_toks(denoise_variant(v)) for v in variants)
    reference_tokens = max_spatial_patches + denoise_patches if params.two_stage else max_spatial_patches
    max_audio_tokens = max(_a_toks(v) for v in variants)

    unique_canvases: list[tuple[int, int]] = []
    for v in variants:
        wh = (v.width, v.height)
        if wh not in unique_canvases:
            unique_canvases.append(wh)

    if params.quantization == "mxfp8" and mxfp8_pool is None:
        mxfp8_pool = MXFP8WorkspacePool(torch_device, initial_bytes=32 << 20, core_storage=core_storage)
    elif params.quantization == "nvfp4" and nvfp4_pool is None:
        nvfp4_pool = NVFP4WorkspacePool(torch_device, initial_bytes=32 << 20, core_storage=core_storage)

    if not already_materialized:
        _quantize_and_move_component(
            language_model,
            quantization=params.quantization,
            predicate=_should_quantize_gemma4_linear,
            target_submodules=(language_model.layers,),
            mxfp8_pool=mxfp8_pool,
            nvfp4_pool=nvfp4_pool,
            device=torch_device,
            core_storage=core_storage,
        )
        _quantize_and_move_component(
            connectors,
            quantization=params.quantization,
            predicate=_should_quantize_connector_linear,
            mxfp8_pool=mxfp8_pool,
            nvfp4_pool=nvfp4_pool,
            device=torch_device,
            core_storage=core_storage,
        )
        _quantize_and_move_component(
            transformer,
            quantization=params.quantization,
            predicate=_should_quantize_dit_linear,
            mxfp8_pool=mxfp8_pool,
            nvfp4_pool=nvfp4_pool,
            device=torch_device,
            core_storage=core_storage,
        )
        if params.quantization in ("mxfp8", "nvfp4"):
            torch.cuda.empty_cache()
        for media_mod in (vae, audio_vae, vocoder):
            _move_module_persistent(media_mod, device=torch_device, core_storage=core_storage)
        gc.collect()

    if upsampler is not None:
        upsampler.eval()
        _move_module_persistent(upsampler, device=torch_device, core_storage=core_storage)
    language_model.eval()
    connectors.eval()
    transformer.eval()
    vae.eval()
    audio_vae.eval()
    vocoder.eval()

    if mxfp8_pool is not None or nvfp4_pool is not None:
        _warmup_quantized_linears(language_model, (max_text_seq_len,), torch_device)
        _warmup_quantized_linears(connectors, (max_text_seq_len,), torch_device)
        dit_rows = (
            {max_text_seq_len}
            | {_v_toks(v) for v in variants}
            | {_v_toks(denoise_variant(v)) for v in variants}
            | {_a_toks(v) for v in variants}
        )
        _warmup_quantized_linears(transformer, tuple(dit_rows), torch_device)

    image_id, break_id, end_id = extract_ltx25_token_ids(tokenizer_dir, vocab_size=vocab_size)
    strip_ids = (image_id, break_id, end_id) if enable_vision else ()
    text_stage = LTX25TextEncoder(
        language_model,
        connectors,
        max_text_seq_len=max_text_seq_len,
        visual_strip_token_ids=strip_ids,
    ).to(torch_device).eval()

    sched_cfg = dict(scheduler_config or {})
    num_train_timesteps = int(sched_cfg.get("num_train_timesteps", 1000))

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active) if enable_vision else 0
    state_rows = 1 + slots

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_text_seq_len, video_text_dim),
        latent_shape=(max_video_tokens, video_patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("audio_prompt_embeds", (max_text_seq_len, audio_text_dim), config.dtype),
            ("prompt_attention_mask", (max_text_seq_len,), torch.int32),
            ("audio_latents", (max_audio_tokens, audio_patch_dim), torch.float32),
            ("ref_first_frame", (reference_tokens, video_patch_dim), config.dtype),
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

    vision_inputs: LTX25VisionInputs | None = None
    vision_state: LTX25VisionState | None = None
    if enable_vision:
        vision_inputs = LTX25VisionInputs.allocate(
            torch_device,
            max_patches=resolved_patch_caps[-1],
            patch_features=VISION_PATCH_FEATURES,
        )
        vision_state = LTX25VisionState.allocate(
            feature_slots=image_slots,
            request_slots=slots,
            canvases=unique_canvases,
            max_spatial_patches=reference_tokens,
            device=torch_device,
            dtype=config.dtype,
            packed_latent_dim=video_patch_dim,
        )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _LTX25ExecutionBuffers(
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
        diffusion_step_count=torch.full((slots,), FIXED_DISTILLED_STEPS, dtype=torch.int32, device=torch_device),
        diffusion_step_index=zeros((slots,), torch.int32),
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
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
                (1, out_audio_ch, video_variant_audio_samples(v, fps=VIDEO_FPS, output_sample_rate=out_audio_sr)),
                torch.float32,
            )
            for v in variants
        },
    )

    variants_by_profile: dict[int, list[VideoVariant]] = {}
    for v in variants:
        profile_toks = _v_toks(v) + _a_toks(v)
        variants_by_profile.setdefault(profile_toks, []).append(v)

    vision_encoders: dict[int, LTX25VisionEncoder] = {}
    if enable_vision:
        vision_encoders = {
            cap: LTX25VisionEncoder(
                vae,
                two_stage=params.two_stage,
                patch_capacity=cap,
                canvases=unique_canvases,
                max_spatial_patches=max_spatial_patches,
                transformer_patch_size=tr_patch_size,
                transformer_patch_size_t=tr_patch_size_t,
            ).to(torch_device).eval()
            for cap in resolved_patch_caps
        }

    def make_denoiser(group: Sequence[VideoVariant], sigmas: Sequence[float], patches: int) -> LTX25Denoiser:
        return LTX25Denoiser(
            transformer,
            variants=group,
            max_spatial_patches=patches,
            sigmas=sigmas,
            num_train_timesteps=num_train_timesteps,
            vae_spatial_compression=v_spatial,
            vae_temporal_compression=v_temporal,
            fps=float(VIDEO_FPS),
            audio_sample_rate=a_sr,
            audio_hop_length=a_hop,
            audio_temporal_compression=a_tcomp,
        ).to(torch_device).eval()

    # Both graphs retain the output profile key so the scheduler can pair denoise and decode.
    denoise_modules = {
        ptoks: make_denoiser([denoise_variant(v) for v in group], DISTILLED_SIGMA_VALUES, denoise_patches)
        for ptoks, group in variants_by_profile.items()
    }
    decode_modules: dict[str, LTX25AudioVideoDecoder] = {
        v.label: LTX25AudioVideoDecoder(
            vae,
            audio_vae,
            vocoder,
            variant=v,
            transformer_patch_size=tr_patch_size,
            transformer_patch_size_t=tr_patch_size_t,
            fps=VIDEO_FPS,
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
            forwards[name] = PreparedLTX25VisionGeneration(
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
    for bucket in resolved_text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _LTX25EncodeForward(
            text_stage,
            buffers,
            token_capacity=bucket,
            features_per_request=features_per_request,
            canvases=unique_canvases,
            max_spatial_patches=reference_tokens,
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
        forwards[name] = _LTX25DenoiseForward(
            denoise_mod,
            buffers,
            two_stage=params.two_stage,
            video_tokens=denoise_mod.video_tokens,
            video_patch_dim=video_patch_dim,
            max_video_tokens=max_video_tokens,
            audio_tokens=denoise_mod.audio_tokens,
            audio_patch_dim=audio_patch_dim,
            max_audio_tokens=max_audio_tokens,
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
        profile_toks = dec_mod.video_tokens + dec_mod.audio_tokens
        decode_variants[name] = v
        refinement = None
        if upsampler is not None:
            high = make_denoiser((v,), REFINEMENT_SIGMAS, dec_mod.f0_tokens)
            refinement = LatentRefinement(high, upsampler, video_patch_dim, audio_patch_dim, torch_device)
        forwards[name] = _LTX25DecodeForward(
            dec_mod,
            refinement,
            buffers,
            variant=v,
            max_video_tokens=max_video_tokens,
            video_patch_dim=video_patch_dim,
            max_audio_tokens=max_audio_tokens,
            audio_patch_dim=audio_patch_dim,
            prompt_dtype=config.dtype,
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
                rate_hz=out_audio_sr,
                default_variant=False,
            ),
        ]

    buffer_dict = buffers.as_buffer_dict()
    numeric_list: list[torch.Tensor] = [*buffer_dict.values(), arena.memory_capacity]
    if vision_state is not None:
        numeric_list.extend(vision_state.numeric_tensors())
    if mxfp8_pool is not None:
        numeric_list.extend(mxfp8_pool.numeric_tensors())
    if nvfp4_pool is not None:
        numeric_list.extend(nvfp4_pool.numeric_tensors())
    register_numeric_buffers(numeric_list, core_storage=core_storage)
    register_module_numeric_buffers(
        [
            language_model,
            connectors,
            transformer,
            vae,
            audio_vae,
            vocoder,
            text_stage,
            *vision_encoders.values(),
            *denoise_modules.values(),
            *decode_modules.values(),
            *forwards.values(),
        ],
        core_storage=core_storage,
    )

    def _seed_for_graph(graph_name: str) -> None:
        sig = signatures[graph_name]
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
        if sig.kind == "vision" and vision_inputs is not None and vision_state is not None:
            vision_inputs.vision_slot.fill_(0)
            vision_inputs.vision_generation.fill_(1)
            n_p = min(16, sig.token_capacity)
            vision_inputs.vision_num_patches.fill_(n_p)
            vision_inputs.vision_num_features.fill_(max(1, n_p // VISION_PATCHES_PER_FEATURE))
            vision_inputs.vision_cu_seqlens[0] = 0
            vision_inputs.vision_cu_seqlens[1] = n_p
            vision_inputs.vision_feature_offset.fill_(0)
            vision_inputs.vision_pixel_values.zero_()
            vision_inputs.vision_position_ids.zero_()
            for idx in range(n_p):
                vision_inputs.vision_position_ids[idx, 0] = idx // 4
                vision_inputs.vision_position_ids[idx, 1] = idx % 4
            vision_state.feature_slot.fill_(0)
            return

        if sig.kind == "diffusion_decode":
            sample_var = decode_variants[graph_name]
            sample_tok = resolved_text_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_var = variants_by_profile[sig.token_capacity][0]
            sample_tok = resolved_text_buckets[0]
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
        buffers.diffusion_step_count.fill_(FIXED_DISTILLED_STEPS)
        buffers.diffusion_step_index.fill_(0)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(8, sample_tok))
        if buffers.vision_token_indices is not None:
            buffers.vision_token_indices.fill_(-1)
        if vision_state is not None:
            vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "prompt_attention_mask").fill_(1)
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

    frontend, assets = prepare_ltx25_frontend_and_assets(
        tokenizer_dir,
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
        "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise"),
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
            patch_features=VISION_PATCH_FEATURES,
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
        frontend=_ltx25_frontend_contract(
            enable_vision=enable_vision,
            image_id=image_id,
        ),
        core_parameters=[],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=FIXED_DISTILLED_STEPS,
            min_steps=FIXED_DISTILLED_STEPS,
            max_steps=FIXED_DISTILLED_STEPS,
        ),
    )

    identity = _ltx25_identity(
        model_id=model_id,
        variants=variants,
        quantization=params.quantization,
        vae_tiling=params.vae_tiling,
        enable_vision=enable_vision,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_text_buckets,
        steps=FIXED_DISTILLED_STEPS,
        audio_sample_rate=out_audio_sr,
        two_stage=params.two_stage,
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
        "quantization": params.quantization,
        "vae_tiling": params.vae_tiling,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": image_slots,
        "vision_ref_bytes": 0 if vision_state is None else vision_state.ref_latents.nbytes,
        "nv12_output_bytes": sum(t.nbytes for t in buffers.nv12_outputs.values()),
        "pcm_output_bytes": sum(t.nbytes for t in buffers.pcm_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "video_variants": [v.label for v in variants],
        "text_buckets": list(resolved_text_buckets),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": max(config.headroom_bytes, NVENC_RESERVE_BYTES),
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_ltx25_weights(
        language_model,
        connectors,
        transformer,
        vae,
        audio_vae,
        vocoder,
        upsampler=upsampler,
        include_vae_encoder=enable_vision,
    )

    export_zero_ranges = buffers.zero_ranges()
    if mxfp8_pool is not None:
        export_zero_ranges = export_zero_ranges + storage_ranges((mxfp8_pool.buffer,))
    if nvfp4_pool is not None:
        export_zero_ranges = export_zero_ranges + storage_ranges((nvfp4_pool.buffer,))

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
        export_zero_ranges=export_zero_ranges,
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            mxfp8_pool,
            nvfp4_pool,
            language_model,
            connectors,
            transformer,
            vae,
            audio_vae,
            vocoder,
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
    model_id: str = LTX25_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load `Lightricks/LTX-2.5-Diffusers` from `snapshot` with bounded streaming quantization."""
    snapshot_path = Path(snapshot)
    params = config.parameters
    upsampler = load_upsampler(snapshot_path) if params.two_stage else None
    enable_vision = not params.vision.language_model_only
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    scheduler_config: dict[str, Any] | None = None
    sched_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if sched_cfg_path.is_file():
        scheduler_config = json.loads(sched_cfg_path.read_text(encoding="utf-8"))

    mxfp8_pool: MXFP8WorkspacePool | None = None
    nvfp4_pool: NVFP4WorkspacePool | None = None
    if params.quantization == "mxfp8":
        mxfp8_pool = MXFP8WorkspacePool(torch_device, initial_bytes=32 << 20, core_storage=core_storage)
    elif params.quantization == "nvfp4":
        nvfp4_pool = NVFP4WorkspacePool(torch_device, initial_bytes=32 << 20, core_storage=core_storage)

    # Strip unused vision/audio configs before `from_pretrained` so Gemma4 vision/audio
    # embedders are never instantiated in host DRAM, then drop `lm_head` and stream
    # quantization before loading the 35.4 GiB BF16 DiT shards (Principle 8).
    te_cfg = Gemma4UnifiedConfig.from_pretrained(snapshot_path / "text_encoder")
    te_cfg.vision_config = None
    te_cfg.audio_config = None
    if getattr(te_cfg, "text_config", None) is not None:
        te_cfg.text_config.allow_global_per_layer_attribute_access = True
    text_encoder = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        snapshot_path,
        subfolder="text_encoder",
        config=te_cfg,
        dtype=config.dtype,
    )
    text_encoder.lm_head = None
    language_model = resolve_gemma4_language_model(text_encoder)
    del text_encoder
    gc.collect()
    _quantize_and_move_component(
        language_model,
        quantization=params.quantization,
        predicate=_should_quantize_gemma4_linear,
        target_submodules=(language_model.layers,),
        mxfp8_pool=mxfp8_pool,
        nvfp4_pool=nvfp4_pool,
        device=torch_device,
        core_storage=core_storage,
    )

    connectors = LTX2TextConnectors.from_pretrained(
        snapshot_path,
        subfolder="connectors",
        torch_dtype=config.dtype,
    )
    _quantize_and_move_component(
        connectors,
        quantization=params.quantization,
        predicate=_should_quantize_connector_linear,
        mxfp8_pool=mxfp8_pool,
        nvfp4_pool=nvfp4_pool,
        device=torch_device,
        core_storage=core_storage,
    )

    transformer = LTX2VideoTransformer3DModel.from_pretrained(
        snapshot_path,
        subfolder="transformer",
        torch_dtype=config.dtype,
    )
    _quantize_and_move_component(
        transformer,
        quantization=params.quantization,
        predicate=_should_quantize_dit_linear,
        mxfp8_pool=mxfp8_pool,
        nvfp4_pool=nvfp4_pool,
        device=torch_device,
        core_storage=core_storage,
    )
    if params.quantization in ("mxfp8", "nvfp4"):
        torch.cuda.empty_cache()

    vae = AutoencoderKLLTX2Video.from_pretrained(
        snapshot_path,
        subfolder="vae",
        torch_dtype=config.dtype,
    )
    if not enable_vision and hasattr(vae, "encoder"):
        vae.encoder = None
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)

    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(
        snapshot_path,
        subfolder="audio_vae",
        torch_dtype=config.dtype,
    )
    if hasattr(audio_vae, "encoder"):
        audio_vae.encoder = None
    _move_module_persistent(audio_vae, device=torch_device, core_storage=core_storage)

    vocoder = LTX2VocoderWithBWE.from_pretrained(
        snapshot_path,
        subfolder="vocoder",
        torch_dtype=config.dtype,
    )
    _move_module_persistent(vocoder, device=torch_device, core_storage=core_storage)
    gc.collect()

    return prepare_from_modules(
        text_encoder=language_model,
        connectors=connectors,
        transformer=transformer,
        vae=vae,
        audio_vae=audio_vae,
        vocoder=vocoder,
        tokenizer_dir=snapshot_path / "tokenizer",
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        scheduler_config=scheduler_config,
        mxfp8_pool=mxfp8_pool,
        nvfp4_pool=nvfp4_pool,
        upsampler=upsampler,
        already_materialized=True,
        progress=progress,
    )
