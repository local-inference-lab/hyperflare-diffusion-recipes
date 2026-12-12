# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for Qwen-Image-Edit-2509 (`text+image -> image`) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` combining:
- Vision encoding graphs (`vision_p*`) accepting Helios `ImageSettings::Qwen` `[-1, 1]`
  16x16 patches, reconstructing the RGB image on device, encoding both aspect-matched
  ~1024px `AutoencoderKLQwenImage` reference latents and ~384px Qwen2.5-VL ViT features,
  and publishing into `QwenEditVisionState`.
- Prompt encoding graphs (`encode_b1_t*`) compacting `<|image_pad|>` spans to exact
  384x384 ViT spans on device, computing Qwen2.5-VL 3-D mRoPE, deriving the unconditional
  CFG prompt on device without negative-prompt host inputs, running the 28-layer
  Qwen2.5-VL language backbone + final norm, dropping the 64-token system prefix, and
  copying reference VAE latents into `state_pool`.
- Iterative denoising graphs (`denoise_b1_p*`) running 60-layer
  `QwenImageTransformer2DModel` with compact `varlen_attn_out` FlashAttention, dynamic
  exponential-shift FlowMatch Euler sigmas (`1..=64` steps, default `28`), and 2-pass
  True CFG with norm rescaling (`true_cfg_scale` `CORE_PARAMETER`, default `4.0`, range
  `1.0..=10.0`).
- Image decode graphs (`decode_b1_{W}x{H}`) running stateless single-frame
  `AutoencoderKLQwenImage.decode` to contiguous `uint8[1, H, W, 3]`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from ignition.components.capacity import image_capacity, request_capacity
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
from ignition.preparation.rebuild_manifest import Replicated, WeightDeclaration, annotate_partition, declare_weights, declared_views
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from tokenizers import Tokenizer
import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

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
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.collectives import PredictionGather
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
    CFGBranch,
    PreparedQwenEditVisionGeneration,
    QwenEditDecoder,
    QwenEditDenoiser,
    QwenEditTextEncoder,
    QwenEditVisionEncoder,
    QwenEditVisionInputs,
    QwenEditVisionState,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import (
    DEFAULT_TRUE_CFG_SCALE,
    ENCODER_SEQ_LEN,
    INPUT_TEXT_BUCKETS,
    MAX_STEPS,
    MAX_TRUE_CFG_SCALE,
    MIN_STEPS,
    MIN_TRUE_CFG_SCALE,
    PATCH_STRIDE,
    QWEN_IMAGE_EDIT_CHAT_TEMPLATE,
    QWEN_IMAGE_EDIT_SYSTEM_PROMPT,
    RECIPE,
    VAE_REFERENCE_CANVASES,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    VIT_CONDITION_CANVASES,
    VIT_PATCH_CAPACITY,
    QwenImageEditParameters,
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
    "true_cfg_scale",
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

_QWEN_EDIT_OPTIONAL_PROCESSOR_FIELDS: dict[str, Any] = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}


def _extract_qwen_edit_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image
    return {
        "min_pixels": VISION_MIN_PIXELS,
        "max_pixels": VISION_MAX_PIXELS,
        "position_side": 48,
        "image_token_id": int(model["image_token_id"]),
        "video_token_id": int(model["video_token_id"]),
    }


QWEN_IMAGE_EDIT_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="Qwen-Image-Edit",
    image_processor_fields={
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "processor_class": "Qwen2VLProcessor",
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields=_QWEN_EDIT_OPTIONAL_PROCESSOR_FIELDS,
    model_fields={"model_type": "qwen2_5_vl"},
    vision_fields={
        "patch_size": 14,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
    },
    extract=_extract_qwen_edit_image_payload,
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
    """Materialize every parameter and buffer of `module` onto `device` (persistent when exporting)."""
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            dst = _materialize_tensor(param.data, device=device, dtype=param.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            sub._buffers[name] = _materialize_tensor(buf.data, device=device, dtype=buf.dtype, core_storage=core_storage)


def declare_qwen_image_edit_weights(
    visual: nn.Module,
    language_model: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Qwen-Image-Edit-2509 visual, text, DiT, and VAE weights."""
    roots: dict[str, object] = {
        "visual": visual,
        "text_encoder": language_model,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "visual.patch_embed": "visual",
        "visual.merger": "visual",
        "text_encoder.embed_tokens": "text_encoder",
        "text_encoder.norm": "text_encoder",
        "dit.time_text_embed": "transformer",
        "dit.txt_norm": "transformer",
        "dit.txt_in": "transformer",
        "dit.img_in": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out": "transformer",
        "vae.encoder": "vae",
        "vae.quant_conv": "vae",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("blocks", "layers", "transformer_blocks"))


def extract_qwen_edit_token_templates(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, int, int, tuple[int, ...], tuple[int, ...]]:
    """Extract `(image_token_id, vision_end_id, drop_idx, empty_t2i_ids, empty_turn_tail_ids)` from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def single_id(token: str) -> int:
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"tokenizer {token!r} must encode to one token ID in {tok_path}, got {ids!r}")
        tid = int(ids[0])
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")
        return tid

    image_token_id = single_id("<|image_pad|>")
    vision_end_id = single_id("<|vision_end|>")

    system_prefix = f"<|im_start|>system\n{QWEN_IMAGE_EDIT_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    drop_idx = len(tokenizer.encode(system_prefix, add_special_tokens=False).ids)
    empty_turn_tail = "<|im_end|>\n<|im_start|>assistant\n"
    empty_turn_tail_ids = tuple(int(t) for t in tokenizer.encode(empty_turn_tail, add_special_tokens=False).ids)
    empty_t2i_ids = tuple(
        int(t) for t in tokenizer.encode(system_prefix + empty_turn_tail, add_special_tokens=False).ids
    )
    if not empty_turn_tail_ids or not empty_t2i_ids:
        raise ValueError(f"Qwen-Image-Edit unconditional token templates encoded empty in {tok_path}")
    return image_token_id, vision_end_id, drop_idx, empty_t2i_ids, empty_turn_tail_ids


def prepare_qwen_edit_frontend_and_assets(
    processor_dir: str | Path,
    *,
    model_config_dir: str | Path | None = None,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = QWEN_IMAGE_EDIT_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Validate Qwen-Image-Edit frontend metadata and return `(frontend, assets)` for Helios."""
    proc_path = Path(processor_dir)
    cfg_path = proc_path if model_config_dir is None else Path(model_config_dir)
    encoder = (
        prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    )
    frontend = prepare_frontend(
        proc_path,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )
    proc_cfg = json.loads((proc_path / "preprocessor_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((cfg_path / "config.json").read_text(encoding="utf-8"))
    frontend["image"] = image_settings(proc_cfg, model_cfg, QWEN_IMAGE_EDIT_IMAGE_SPEC)
    assets = frontend_assets(
        proc_path,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(chat_template),
    )
    return frontend, assets


def _qwen_edit_frontend_contract(*, image_token_id: int) -> dict[str, Any]:
    """Build the pure-diffusion `FrontendContract` enabling Helios `Qwen` image preparation."""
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
class _QwenEditExecutionBuffers:
    """Contiguous CUDA execution buffers bound into `PreparedModel` for Qwen-Image-Edit."""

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
    true_cfg_scale: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    prefill_positions: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: QwenEditVisionInputs
    vision_state: QwenEditVisionState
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
            "true_cfg_scale": self.true_cfg_scale,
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
            self.true_cfg_scale,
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
            self.vision_state.generation,
            self.vision_state.count,
            self.vision_state.vit_features,
            self.vision_state.vit_grid,
            self.vision_state.vae_latents,
            self.vision_state.vae_grid,
            self.vision_state.raw_features,
            *self.rgb_outputs.values(),
        ]
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _QwenEditExecutionBuffers,
    *,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(state_rows, safe_state_rows, active_int32)` for batch_capacity=1 on device."""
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


class _QwenEditEncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable with on-device vision compaction & uncond."""

    def __init__(
        self,
        encoder: QwenEditTextEncoder,
        buffers: _QwenEditExecutionBuffers,
        *,
        token_capacity: int,
        features_per_request: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.features_per_request = int(features_per_request)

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
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        vs = b.vision_state
        state_rows, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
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
        safe_fslot = fslot.clamp(0, vs.feature_slots - 1)
        vit_features = vs.vit_features.index_select(0, safe_fslot).squeeze(0)
        vit_grid = vs.vit_grid.index_select(0, safe_fslot).squeeze(0)
        ref_latents = vs.vae_latents.index_select(0, safe_fslot)
        ref_grid = vs.vae_grid.index_select(0, safe_fslot)

        ref_latents = torch.where(has_ref_image.view(1, 1, 1), ref_latents, 0).contiguous()
        ref_grid = torch.where(has_ref_image.view(1, 1), ref_grid, 0).to(torch.int32).contiguous()

        safe_vis = torch.where(has_ref_image, raw_vis, -1)
        cond_emb, cond_eff, uncond_emb, uncond_eff = self.encoder(
            raw_ids,
            raw_len,
            safe_vis,
            has_ref_image,
            vit_features,
            vit_grid,
        )

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=cond_emb.device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        arena.scatter_region("prompt_embeds", cond_emb, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_length", cond_eff, state_rows, write_active, allow_zero=False)
        arena.scatter_region("uncond_prompt_embeds", uncond_emb, state_rows, write_active, allow_zero=False)
        arena.scatter_region("uncond_text_length", uncond_eff, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_latents", ref_latents, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_grid", ref_grid, state_rows, write_active, allow_zero=False)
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


class _QwenEditDenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one patch-token bucket."""

    def __init__(
        self,
        denoiser: QwenEditDenoiser,
        buffers: _QwenEditExecutionBuffers,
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
        self.ref_shape = buffers.arena.layout.region("ref_latents").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        arena = b.arena
        cond_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        uncond_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        cond_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        uncond_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        ref_latents = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        ref_grid = torch.empty((1, 2), dtype=torch.int32, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)

        arena.gather_region("prompt_embeds", safe_state_rows, cond_embeds)
        arena.gather_region("text_length", safe_state_rows, cond_len)
        arena.gather_region("uncond_prompt_embeds", safe_state_rows, uncond_embeds)
        arena.gather_region("uncond_text_length", safe_state_rows, uncond_len)
        arena.gather_region("ref_latents", safe_state_rows, ref_latents)
        arena.gather_region("ref_grid", safe_state_rows, ref_grid)
        arena.gather_region("has_ref_image", safe_state_rows, has_ref)
        arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = b.diffusion_step_index[:1]
        total_steps = b.diffusion_step_count[:1]
        seed = b.sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)

        next_latents = self.denoiser(
            current_latents,
            ref_latents,
            ref_grid.squeeze(0),
            has_ref.reshape(1),
            cond_embeds,
            cond_len.reshape(1),
            uncond_embeds,
            uncond_len.reshape(1),
            step_index,
            total_steps,
            b.image_width[:1],
            b.image_height[:1],
            b.true_cfg_scale[:1],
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


class _QwenEditDecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable for one output `(width, height)`."""

    def __init__(
        self,
        decoder: QwenEditDecoder,
        buffers: _QwenEditExecutionBuffers,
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
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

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


def _qwen_edit_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    default_steps: int,
    encoder_seq_len: int,
    drop_idx: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "default_steps": int(default_steps),
            "encoder_seq_len": int(encoder_seq_len),
            "drop_idx": int(drop_idx),
            "contract": "qwen-image-edit-2509.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Placement and precision for local Qwen-Image-Edit-2509 graph capture."""

    parameters: QwenImageEditParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16
    revision: str = RECIPE.checkpoints[0].revision

    @property
    def devices(self) -> tuple[int, ...]:
        return (0, 1) if self.parameters.guidance.cfg_parallel else (self.device,)

    def rank_device(self, rank: int, group, storage) -> int:
        world = len(self.devices)
        if type(rank) is not int or not 0 <= rank < world:
            raise ValueError("Qwen-Image-Edit rank outside the local GPU group")
        if (group is None) != (world == 1):
            raise ValueError("a control group is required exactly for CFG parallelism")
        if group is not None and (dist.get_rank(group), dist.get_world_size(group)) != (rank, world):
            raise ValueError("CFG placement does not match the control group")
        device = self.devices[rank]
        if storage is not None and (storage.rank, storage.world, storage.device) != (rank, world, device):
            raise ValueError("Qwen-Image-Edit rank placement does not match CoreStorage")
        return device

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, QwenImageEditParameters):
            raise TypeError("Qwen-Image-Edit PreparationConfig requires QwenImageEditParameters")

        if self.parameters.tensor_parallel not in (None, len(self.devices)):
            raise ValueError("tensor parallel size does not match CFG placement")
        if self.parameters.guidance.cfg_parallel and self.dtype != torch.bfloat16:
            raise ValueError("CFG prediction exchange requires BF16")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: Qwen2_5_VLForConditionalGeneration,
    transformer: QwenImageTransformer2DModel,
    vae: AutoencoderKLQwenImage,
    processor_dir: str | Path,
    model_config_dir: str | Path | None = None,
    config: PreparationConfig,
    model_id: str = "Qwen/Qwen-Image-Edit-2509",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    scheduler_config: Mapping[str, Any] | None = None,
    exchange: PredictionGather | None = None,
    text_buckets: tuple[int, ...] = INPUT_TEXT_BUCKETS,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
    vit_canvases: tuple[tuple[int, int], ...] = VIT_CONDITION_CANVASES,
    vit_patch_capacity: int = VIT_PATCH_CAPACITY,
    encoder_seq_len: int = ENCODER_SEQ_LEN,
    drop_idx_override: int | None = None,
    progress: Any = None,
) -> PreparedModel:
    """Capture Qwen-Image-Edit `VISION`, `ENCODE`, `DENOISE`, and `DECODE` graphs over shared weights."""
    del progress
    params = config.parameters
    if params.guidance.cfg_parallel != (exchange is not None):
        raise ValueError("CFG placement and prediction exchange must agree")
    rank = config.devices.index(config.device)
    branch = None if exchange is None else CFGBranch(rank, exchange)
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    # Drop unused autoregressive lm_head before moving resident weights to GPU.
    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")

    visual = text_encoder.model.visual
    language_model = text_encoder.model.language_model
    vocab_size = int(language_model.config.vocab_size)
    text_embed_dim = int(language_model.config.hidden_size)
    patch_dim = int(transformer.config.in_channels)

    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=PATCH_STRIDE)
    if not resolutions:
        raise ValueError("Qwen-Image-Edit requires at least one output resolution")

    resolved_text_buckets = tuple(sorted(set(int(b) for b in text_buckets)))
    max_input_tokens = resolved_text_buckets[-1]
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    max_patches = resolved_patch_caps[-1]
    max_ref_tokens = max(max((h // PATCH_STRIDE) * (w // PATCH_STRIDE) for w, h in vae_canvases), max(r.patch_tokens for r in resolutions))
    max_vit_tokens = int(vit_patch_capacity) // VISION_PATCHES_PER_FEATURE

    # Materialize weights onto target CUDA device (persistent storage during export).
    _move_module_persistent(visual, device=torch_device, core_storage=core_storage)
    _move_module_persistent(language_model, device=torch_device, core_storage=core_storage)
    _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    visual.eval()
    language_model.eval()
    transformer.eval()
    vae.eval()

    image_token_id, vision_end_id, tok_drop_idx, empty_t2i_ids, empty_turn_tail_ids = (
        extract_qwen_edit_token_templates(processor_dir, vocab_size=vocab_size)
    )
    drop_idx = tok_drop_idx if drop_idx_override is None else int(drop_idx_override)
    stored_prompt_tokens = int(encoder_seq_len) - drop_idx
    if stored_prompt_tokens <= 0:
        raise ValueError(f"encoder_seq_len ({encoder_seq_len}) must exceed drop_idx ({drop_idx})")

    sched_cfg = dict(scheduler_config or {})
    base_image_seq_len = int(sched_cfg.get("base_image_seq_len", 256))
    max_image_seq_len = int(sched_cfg.get("max_image_seq_len", 8192))
    base_shift = float(sched_cfg.get("base_shift", 0.5))
    max_shift = float(sched_cfg.get("max_shift", 0.9))
    shift_terminal = float(sched_cfg.get("shift_terminal", 0.02))

    # Allocate execution buffers, diffusion STATE_ROWS arena, and vision state.
    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active)
    state_rows = 1 + slots

    prompt_shape = (stored_prompt_tokens, text_embed_dim)
    latent_shape = (max_ref_tokens, patch_dim)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("uncond_prompt_embeds", prompt_shape, config.dtype),
            ("uncond_text_length", (1,), torch.int32),
            ("ref_latents", (max_ref_tokens, patch_dim), config.dtype),
            ("ref_grid", (2,), torch.int32),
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
    vision_inputs = QwenEditVisionInputs.allocate(
        torch_device,
        max_patches=max_patches,
        pixel_width=VISION_PIXEL_WIDTH,
    )
    vision_state = QwenEditVisionState.allocate(
        feature_slots=image_slots,
        request_slots=slots,
        device=torch_device,
        dtype=config.dtype,
        max_vit_tokens=max_vit_tokens,
        text_embed_dim=text_embed_dim,
        max_ref_tokens=max_ref_tokens,
        packed_latent_dim=patch_dim,
    )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _QwenEditExecutionBuffers(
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
        diffusion_step_count=torch.full((slots,), params.steps, dtype=torch.int32, device=torch_device),
        diffusion_step_index=zeros((slots,), torch.int32),
        true_cfg_scale=torch.full((slots,), DEFAULT_TRUE_CFG_SCALE, dtype=torch.float32, device=torch_device),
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

    # Build stage modules sharing resident weights.
    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    vision_encoders: dict[int, QwenEditVisionEncoder] = {
        cap: QwenEditVisionEncoder(
            visual,
            vae,
            patch_capacity=cap,
            vae_canvases=vae_canvases,
            vit_canvases=vit_canvases,
            vit_patch_capacity=vit_patch_capacity,
            max_ref_tokens=max_ref_tokens,
        ).to(torch_device).eval()
        for cap in resolved_patch_caps
    }
    text_stage = QwenEditTextEncoder(
        text_encoder,
        drop_idx=drop_idx,
        encoder_seq_len=encoder_seq_len,
        max_vit_tokens=max_vit_tokens,
        image_token_id=image_token_id,
        vision_end_token_id=vision_end_id,
        empty_t2i_token_ids=empty_t2i_ids,
        empty_turn_tail_ids=empty_turn_tail_ids,
    ).to(torch_device).eval()

    denoise_modules: dict[int, QwenEditDenoiser] = {
        patch_tokens: QwenEditDenoiser(
            transformer,
            resolutions=tuple((r.width, r.height) for r in group),
            max_prompt_tokens=stored_prompt_tokens,
            max_ref_tokens=max_ref_tokens,
            base_image_seq_len=base_image_seq_len,
            max_image_seq_len=max_image_seq_len,
            base_shift=base_shift,
            max_shift=max_shift,
            shift_terminal=shift_terminal,
            branch=branch,
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, QwenEditDecoder] = {
        spec.label: QwenEditDecoder(vae, width=spec.width, height=spec.height).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")

    for cap in reversed(resolved_patch_caps):
        name = f"vision_p{cap}"
        forwards[name] = PreparedQwenEditVisionGeneration(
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

    for bucket in resolved_text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _QwenEditEncodeForward(
            text_stage,
            buffers,
            token_capacity=bucket,
            features_per_request=features_per_request,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )

    for patch_tokens in resolutions_by_patches:
        name = f"denoise_b1_p{patch_tokens}"
        forwards[name] = _QwenEditDenoiseForward(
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
        forwards[name] = _QwenEditDecodeForward(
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

    # Register integer/byte execution and module buffers as numeric storage.
    buffer_dict = buffers.as_buffer_dict()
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
            language_model,
            transformer,
            vae,
            text_stage,
            *vision_encoders.values(),
            *denoise_modules.values(),
            *decode_modules.values(),
            *forwards.values(),
        ],
        core_storage=core_storage,
    )

    def _seed_for_graph(graph_name: str) -> None:
        if exchange is not None:
            exchange.barrier(f"warmup {graph_name}")
            with torch.cuda.stream(stream):
                _seed_inputs(graph_name)
        else:
            _seed_inputs(graph_name)

    def _seed_inputs(graph_name: str) -> None:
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
            sample_tok = resolved_text_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_res = resolutions_by_patches[sig.token_capacity][0]
            sample_tok = resolved_text_buckets[0]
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
        buffers.diffusion_step_count.fill_(params.steps)
        buffers.diffusion_step_index.fill_(0)
        buffers.true_cfg_scale.fill_(DEFAULT_TRUE_CFG_SCALE)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(max(drop_idx + 4, 8), sample_tok))
        buffers.prefill_positions.zero_()
        buffers.vision_token_indices.fill_(-1)
        vision_state.feature_slot.fill_(-1)
        # Seed valid lengths in state_pool row 1 so DENOISE warmup/capture has valid text_length >= 1.
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "uncond_text_length").fill_(4)
        arena.slot_view(1, "has_ref_image").fill_(0)
        arena.slot_view(1, "ref_grid").fill_(1)

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    if exchange is not None:
        stream.wait_stream(torch.cuda.current_stream())
        # Warm the complete collective catalog before any graph retains a transport slot.
        with torch.cuda.stream(stream):
            for name, forward in forwards.items():
                _seed_for_graph(name)
                forward()
        stream.synchronize()

    effective_retain = bool(config.retain_graphs or core_storage is not None)
    with torch.no_grad(), torch.cuda.device(torch_device):
        for name, forward_mod in forwards.items():
            _seed_for_graph(name)
            with torch.cuda.stream(stream):
                forward_mod()
                forward_mod()
            stream.synchronize()

            graph = capture_graph(retain_graphs=effective_retain)
            capture = nullcontext() if exchange is None else exchange.capture(name)
            with capture as tracker, torch.cuda.graph(graph, pool=graph_pool, stream=stream):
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
            if tracker is not None and tracker["min_compute_sms"]:
                graph._flare_min_compute_sms = tracker["min_compute_sms"]
            graphs[name] = graph

        # Reset mutable device state cleanly after warmup & capture.
        arena.backing.zero_()
        vision_state.clear()
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_qwen_edit_frontend_and_assets(
        processor_dir,
        model_config_dir=model_config_dir,
        prompt_encoder=params.prompt_encoder,
    )

    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    vision_input_map = {"vision": contract_lib.vision_inputs(vision_input_fields)}
    diff_input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise", core_parameters=("true_cfg_scale",)
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    vision_contracts = contract_lib.graph_contracts(
        vision_sigs,
        vision_input_map,
        continuation=None,
        pending=None,
    )
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=vocab_size,
        vision=dict(
            features_per_request=features_per_request,
            max_images=max_images,
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(resolved_patch_caps),
            feature_slots=image_slots,
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=_qwen_edit_frontend_contract(image_token_id=image_token_id),
        core_parameters=[
            contract_lib.core_parameter(
                "true_cfg_scale",
                default=DEFAULT_TRUE_CFG_SCALE,
                minimum=MIN_TRUE_CFG_SCALE,
                maximum=MAX_TRUE_CFG_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _qwen_edit_identity(
        model_id=model_id,
        resolutions=resolutions,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_text_buckets,
        default_steps=params.steps,
        encoder_seq_len=encoder_seq_len,
        drop_idx=drop_idx,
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
        "rank": rank,
        "world_size": len(config.devices),
        "device": config.device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": image_slots,
        "vision_vit_bytes": vision_state.vit_features.nbytes,
        "vision_vae_bytes": vision_state.vae_latents.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(resolved_text_buckets),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession() if exchange is None else exchange.session
    session.freeze()
    rebuild_weights = declare_qwen_image_edit_weights(visual, language_model, transformer, vae)

    if exchange is not None:
        for _, _, tensor, _, _ in declared_views(rebuild_weights):
            annotate_partition(tensor, Replicated())

    return PreparedModel(
        device=config.device,
        close_resources=() if exchange is None else (exchange.runtime,),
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
            language_model,
            transformer,
            vae,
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
    rank: int = 0,
    group=None,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "Qwen/Qwen-Image-Edit-2509",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load `Qwen/Qwen-Image-Edit-2509` from `snapshot` and prepare its captured CUDA graphs."""
    config = replace(config, device=config.rank_device(rank, group, core_storage))
    snapshot_path = Path(snapshot)
    scheduler_config: dict[str, Any] | None = None
    sched_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if sched_cfg_path.is_file():
        scheduler_config = json.loads(sched_cfg_path.read_text(encoding="utf-8"))

    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snapshot_path,
        subfolder="text_encoder",
        dtype=config.dtype,
    )
    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")
    gc.collect()

    transformer = QwenImageTransformer2DModel.from_pretrained(
        snapshot_path,
        subfolder="transformer",
        torch_dtype=config.dtype,
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        snapshot_path,
        subfolder="vae",
        torch_dtype=config.dtype,
    )

    processor_dir = snapshot_path / "processor"
    if not processor_dir.is_dir():
        processor_dir = snapshot_path / "tokenizer"
    model_config_dir = snapshot_path / "text_encoder"
    if not (model_config_dir / "config.json").is_file():
        model_config_dir = processor_dir

    with ExitStack() as owners:
        exchange = None
        if group is not None:
            from b12x.preparation import autotune_effort
            from ignition.preparation.graphs import capture_capabilities

            torch.cuda.set_device(config.device)
            owners.enter_context(autotune_effort(config.autotune_effort))
            owners.enter_context(capture_capabilities(((12, 0),)))
        with ExitStack() as transport:
            if group is not None:
                exchange = PredictionGather(config, group, core_storage, transport)
            prepared = prepare_from_modules(
                text_encoder=text_encoder,
                transformer=transformer,
                vae=vae,
                processor_dir=processor_dir,
                model_config_dir=model_config_dir,
                config=config,
                model_id=model_id,
                served_model_name=served_model_name,
                core_storage=core_storage,
                scheduler_config=scheduler_config,
                exchange=exchange,
                progress=progress,
            )
            # PreparedModel closes the session and channel after graph reset, before CoreStorage.
            transport.pop_all()
            return prepared
