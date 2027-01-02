# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU unified Qwen-Image-2.1 (T2I + Edit + RGBA) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` supporting text-to-image on
`POST /v1/images/generations`, 1 to 3 condition images on `POST /v1/images/edits`,
native 4-channel `IMAGE_RGBA_U8` output when the VAE emits 4 channels, and
prefix-KV-cached transformer denoising:

- Vision encoding graphs (`vision_p*`) running coupled `AutoencoderKLQwenImage21`
  encoder (appending opaque alpha `+1.0` when `in_channels == 4`) and Qwen3-VL ViT
  (`Cosmos3VisionEncoder` with deepstack layers `8, 16, 24`) on the same selected
  aspect-matched canvas from `CONDITION_CANVASES`, publishing into
  `QwenImage21VisionState` with sequential multi-image offset validation.
- Prefix encoding graphs (`encode_b1_t*`) compacting up to 3 `<|image_pad|>` spans,
  running pre-final-norm Qwen3-VL text layers with deepstack visual injection,
  dropping `drop_idx` leading system tokens, expanding each vision span 4x with its
  coupled VAE reference latents, and running all transformer blocks at `t = 0` under
  block-causal attention to populate `prefix_kv`, `effective_prefix_len`, and
  `target_frame_pos` in `state_pool`.
- Denoising graphs (`denoise_b1_p*`) placing target tokens ahead of the cached
  prefix KV so active keys are contiguous for `varlen_attn_out`, indexing 3-axis
  target RoPE from `target_frame_pos`, supporting Turbo fixed `sample_sigmas` and
  runtime `diffusion_step_count` via dynamic exponential shift, and taking one
  FP32 noise-ward Euler step.
- Decode graphs (`decode_b1_{W}x{H}`) running stateless single-frame
  `AutoencoderKLQwenImage21` decode to `IMAGE_RGBA_U8` (4-channel) or `IMAGE_RGB_U8`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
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
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
import torch
import torch.nn as nn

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
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
    PreparedQwenImage21VisionGeneration,
    QwenImage21Decoder,
    QwenImage21Denoiser,
    QwenImage21PrefixEncoder,
    QwenImage21VisionEncoder,
    QwenImage21VisionInputs,
    QwenImage21VisionState,
    compute_drop_idx,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    CONDITION_CANVASES,
    DIT_PREFIX_CAPS,
    INPUT_TEXT_BUCKETS,
    MAX_PREFIX_KV_TOKENS,
    MAX_STEPS,
    MIN_STEPS,
    QWEN_IMAGE_21_CHAT_TEMPLATE,
    RECIPE,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    VISION_POSITION_EMBEDDINGS,
    QwenImage21Parameters,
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

_QWEN3_VL_OPTIONAL_PROCESSOR_FIELDS: dict[str, Any] = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}


def _extract_qwen21_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image
    return {
        "min_pixels": VISION_MIN_PIXELS,
        "max_pixels": VISION_MAX_PIXELS,
        "position_side": 48,
        "image_token_id": int(model["image_token_id"]),
        "video_token_id": int(model["video_token_id"]),
    }


def _build_qwen21_image_spec(*, nested_image_processor: bool) -> ImageProcessorSpec:
    image_fields: dict[str, Any] = {
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    }
    processor_fields: dict[str, Any] = {}
    if nested_image_processor:
        processor_fields["processor_class"] = "Qwen3VLProcessor"
    else:
        image_fields["processor_class"] = "Qwen3VLProcessor"

    return ImageProcessorSpec(
        profile="qwen",
        label="Qwen-Image-2.1",
        processor_fields=processor_fields,
        image_processor_key="image_processor" if nested_image_processor else None,
        image_processor_fields=image_fields,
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
        extract=_extract_qwen21_image_payload,
    )


def prepare_qwen_image_21_frontend_and_assets(
    processor_dir: str | Path,
    *,
    model_config_dir: str | Path | None = None,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str | None = QWEN_IMAGE_21_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Validate Qwen-Image-2.1 processor/model metadata and return `(frontend, assets)`."""
    proc_path = Path(processor_dir)
    cfg_path = proc_path if model_config_dir is None else Path(model_config_dir)
    encoder = prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    frontend = prepare_frontend(
        proc_path,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )

    preproc_file = proc_path / "preprocessor_config.json"
    proc_file = proc_path / "processor_config.json"
    if preproc_file.is_file():
        proc_cfg = json.loads(preproc_file.read_text(encoding="utf-8"))
        nested = isinstance(proc_cfg.get("image_processor"), dict)
    elif proc_file.is_file():
        proc_cfg = json.loads(proc_file.read_text(encoding="utf-8"))
        nested = isinstance(proc_cfg.get("image_processor"), dict)
    else:
        raise FileNotFoundError(
            f"missing preprocessor_config.json or processor_config.json in {proc_path}"
        )
    model_cfg = json.loads((cfg_path / "config.json").read_text(encoding="utf-8"))
    spec = _build_qwen21_image_spec(nested_image_processor=nested)
    frontend["image"] = image_settings(proc_cfg, model_cfg, spec)

    chat_asset = None if chat_template is None else verified_text_asset(chat_template)
    assets = frontend_assets(
        proc_path,
        prompt_encoder=encoder,
        chat_template=chat_asset,
    )
    return frontend, assets


def _qwen21_frontend_contract(*, image_token_id: int) -> dict[str, Any]:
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
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Qwen-Image-2.1 unified graph capture."""

    parameters: QwenImage21Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, QwenImage21Parameters):
            raise TypeError("Qwen-Image-2.1 PreparationConfig requires QwenImage21Parameters")


def declare_qwen_image_21_weights(
    visual: nn.Module,
    language_model: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Qwen-Image-2.1 visual, text, DiT, and VAE weights."""
    roots: dict[str, object] = {
        "visual": visual,
        "text_encoder": language_model,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "visual.patch_embed": "visual",
        "visual.pos_embed": "visual",
        "visual.merger": "visual",
        "visual.deepstack_merger_list": "visual",
        "text_encoder.embed_tokens": "text_encoder",
        "dit.time_text_embed": "transformer",
        "dit.txt_in": "transformer",
        "dit.img_in": "transformer",
        "dit.modulation": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out": "transformer",
        "vae.encoder": "vae",
        "vae.quant_conv": "vae",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("blocks", "layers", "transformer_blocks"))


@dataclass(frozen=True)
class _Qwen21ExecutionBuffers:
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
    vision_inputs: QwenImage21VisionInputs
    vision_state: QwenImage21VisionState
    arena: DiffusionStateArena
    pixel_outputs: Mapping[str, torch.Tensor]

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
        result.update(self.pixel_outputs)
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
            *self.pixel_outputs.values(),
        ]
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _Qwen21ExecutionBuffers,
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


class _Qwen21EncodeForward(nn.Module):
    def __init__(
        self,
        encoder: QwenImage21PrefixEncoder,
        buffers: _Qwen21ExecutionBuffers,
        *,
        token_capacity: int,
        dit_prefix_cap: int,
        features_per_request: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.dit_prefix_cap = int(dit_prefix_cap)
        self.features_per_request = int(features_per_request)

        device = buffers.frame_index.device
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
        vit_grids = torch.where(
            active_imgs.view(vs.max_images, 1),
            vs.vit_grid.index_select(0, safe_fslot).squeeze(0),
            0,
        )
        raw_features = torch.where(
            active_imgs,
            vs.raw_features.index_select(0, safe_fslot).squeeze(0),
            0,
        )
        vae_latents = torch.where(
            active_imgs.view(vs.max_images, 1, 1),
            vs.vae_latents.index_select(0, safe_fslot).squeeze(0),
            0,
        )
        vae_grids = torch.where(
            active_imgs.view(vs.max_images, 1),
            vs.vae_grid.index_select(0, safe_fslot).squeeze(0),
            0,
        )

        safe_vis = torch.where(has_any_ref, raw_vis, -1)
        prefix_kv, eff_prefix_len, target_frame_pos = self.encoder.encode_edit_prefix(
            raw_ids,
            raw_len,
            safe_vis,
            ref_count,
            vit_features,
            vit_grids,
            vae_latents,
            vae_grids,
            raw_features,
            max_vlm_tokens=self.token_capacity,
            dit_prefix_cap=self.dit_prefix_cap,
            causal_only=False,
        )

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=prefix_kv.device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        # Scatter only the bucket's dit_prefix_cap slice into the full STATE_ROWS prefix_kv region.
        scatter_rows(
            prefix_kv,
            state_rows,
            arena.region("prompt_embeds"),
            write_active,
            memory_capacity=arena.memory_capacity,
            allow_zero=False,
        )
        arena.scatter_region("text_length", eff_prefix_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("target_frame_pos", target_frame_pos, state_rows, write_active, allow_zero=False)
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


class _Qwen21DenoiseForward(nn.Module):
    def __init__(
        self,
        denoiser: QwenImage21Denoiser,
        buffers: _Qwen21ExecutionBuffers,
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
        prefix_kv = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        eff_prefix_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        target_frame_pos = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)

        arena.gather_region("prompt_embeds", safe_state_rows, prefix_kv)
        arena.gather_region("text_length", safe_state_rows, eff_prefix_len)
        arena.gather_region("target_frame_pos", safe_state_rows, target_frame_pos)
        arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = b.diffusion_step_index[:1]
        total_steps = b.diffusion_step_count[:1]
        seed = b.sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)

        next_latents = self.denoiser(
            current_latents,
            prefix_kv,
            step_index,
            effective_prefix_len=eff_prefix_len.reshape(1),
            target_frame_pos=target_frame_pos.reshape(1),
            total_steps=total_steps,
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


class _Qwen21DecodeForward(nn.Module):
    def __init__(
        self,
        decoder: QwenImage21Decoder,
        buffers: _Qwen21ExecutionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.pixel_output = buffers.pixel_outputs[resolution.output_buffer_name]

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_state_rows, _ = _resolve_active_rows(b, row_indices=self.row_indices)

        latents = torch.empty((1, self.resolution.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("latents", safe_state_rows, latents)
        pixels = self.decoder(latents)
        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        self.pixel_output.copy_(pixels)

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


def _qwen21_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    dit_prefix_caps: Sequence[int],
    default_steps: int,
    drop_idx: int,
    max_images: int,
    output_channels: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "dit_prefix_caps": [int(d) for d in dit_prefix_caps],
            "default_steps": int(default_steps),
            "drop_idx": int(drop_idx),
            "max_images": int(max_images),
            "output_channels": int(output_channels),
            "contract": "qwen-image-2.1-edit.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
            sub._buffers[name] = _materialize_tensor(
                buf.data, device=device, dtype=buf.dtype, core_storage=core_storage
            )


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: QwenImage21Transformer2DModel,
    vae: AutoencoderKLQwenImage21,
    tokenizer_dir: str | Path,
    model_config_dir: str | Path | None = None,
    config: PreparationConfig,
    model_id: str = "Qwen/Qwen-Image-2.1-Turbo",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] = INPUT_TEXT_BUCKETS,
    dit_prefix_caps: tuple[int, ...] = DIT_PREFIX_CAPS,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    condition_canvases: tuple[tuple[int, int], ...] = CONDITION_CANVASES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    sample_sigmas: Sequence[float] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
    drop_idx: int | None = None,
    chat_template_override: str | None = QWEN_IMAGE_21_CHAT_TEMPLATE,
) -> PreparedModel:
    """Capture Qwen-Image-2.1 `VISION`, `ENCODE`, `DENOISE`, and `DECODE` graphs over shared weights."""
    params = config.parameters
    spatial_compression = int(vae.spatial_compression_ratio)
    patch_size = int(transformer.config.patch_size)
    if patch_size != 1:
        raise ValueError(f"Qwen-Image-2.1 expects patch_size=1, got {patch_size}")
    patch_stride = spatial_compression * patch_size
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    patch_dim = int(transformer.config.in_channels) * patch_size * patch_size

    inner = getattr(text_encoder, "model", text_encoder)
    lm = getattr(inner, "language_model", None)
    visual = getattr(inner, "visual", None)
    if lm is None:
        raise TypeError("expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`")
    if visual is None:
        raise TypeError("unified Qwen-Image-2.1 edit preparation requires `text_encoder.model.visual`")
    if hasattr(text_encoder, "lm_head"):
        delattr(text_encoder, "lm_head")

    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    input_vocabulary = int(lm.config.vocab_size)
    image_token_id = int(getattr(getattr(text_encoder, "config", None), "image_token_id", 151655))
    resolved_drop_idx = compute_drop_idx(tokenizer_dir) if drop_idx is None else int(drop_idx)

    if len(text_buckets) != len(dit_prefix_caps) or not text_buckets:
        raise ValueError("text_buckets and dit_prefix_caps must be non-empty and equal length")
    bucket_pairs = tuple(sorted(zip((int(b) for b in text_buckets), (int(d) for d in dit_prefix_caps))))
    resolved_buckets = tuple(b for b, _ in bucket_pairs)
    resolved_prefix_caps = tuple(d for _, d in bucket_pairs)
    max_input_tokens = resolved_buckets[-1]
    max_prefix_tokens = max(max(resolved_prefix_caps), MAX_PREFIX_KV_TOKENS if max_images >= 3 else 0)
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    max_patches = resolved_patch_caps[-1]

    max_ref_tokens = max((h // patch_stride) * (w // patch_stride) for w, h in condition_canvases)
    max_out_tokens = max(r.patch_tokens for r in resolutions)
    max_latent_tokens = max(max_ref_tokens, max_out_tokens)
    max_vit_patches = max(
        (h // int(visual.config.patch_size)) * (w // int(visual.config.patch_size))
        for w, h in condition_canvases
    )
    max_vit_tokens = max_vit_patches // (int(visual.config.spatial_merge_size) ** 2)
    packed_vit_width = (1 + len(visual.config.deepstack_visual_indexes)) * int(visual.config.out_hidden_size)

    num_layers = len(transformer.transformer_blocks)
    num_heads = int(transformer.config.num_attention_heads)
    head_dim = int(transformer.config.attention_head_dim)
    output_channels = 4 if int(vae.config.out_channels) >= 4 else 3

    # Materialize weights onto target CUDA device once (persistent when exporting) and share across stages.
    _move_module_persistent(visual, device=torch_device, core_storage=core_storage)
    _move_module_persistent(lm, device=torch_device, core_storage=core_storage)
    _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    visual.eval()
    lm.eval()
    transformer.eval()
    vae.eval()

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active)
    state_rows = 1 + slots

    prompt_shape = (max_prefix_tokens, num_layers, 2, num_heads, head_dim)
    latent_shape = (max_latent_tokens, patch_dim)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(("target_frame_pos", (1,), torch.int32),),
    )
    arena = DiffusionStateArena.allocate(
        layout,
        state_rows,
        torch_device,
        storage=core_storage,
        backed_slots=state_rows,
    )
    vision_inputs = QwenImage21VisionInputs.allocate(
        torch_device,
        max_patches=max_patches,
        pixel_width=VISION_PIXEL_WIDTH,
    )
    vision_state = QwenImage21VisionState.allocate(
        feature_slots=image_slots,
        request_slots=slots,
        max_images=int(max_images),
        device=torch_device,
        dtype=config.dtype,
        max_vit_tokens=max_vit_tokens,
        packed_vit_width=packed_vit_width,
        max_ref_tokens=max_ref_tokens,
        latent_channels=patch_dim,
    )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _Qwen21ExecutionBuffers(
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
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
        prefill_positions=zeros((max_input_tokens, 3), torch.int32),
        vision_token_indices=torch.full((max_input_tokens,), -1, dtype=torch.int32, device=torch_device),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
        arena=arena,
        pixel_outputs={
            spec.output_buffer_name: zeros((1, spec.height, spec.width, output_channels), torch.uint8)
            for spec in resolutions
        },
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    vision_encoders: dict[int, QwenImage21VisionEncoder] = {
        cap: QwenImage21VisionEncoder(
            visual,
            vae,
            patch_capacity=cap,
            condition_canvases=condition_canvases,
            vit_patch_capacity=max_vit_patches,
            max_ref_tokens=max_ref_tokens,
        ).to(torch_device).eval()
        for cap in resolved_patch_caps
    }
    encode_stage = QwenImage21PrefixEncoder(
        text_encoder,
        transformer,
        drop_idx=resolved_drop_idx,
        max_prefix_tokens=max_prefix_tokens,
        max_images=int(max_images),
        max_vit_tokens=max_vit_tokens,
        image_token_id=image_token_id,
        num_deepstack=len(visual.config.deepstack_visual_indexes),
    ).to(torch_device).eval()
    denoise_modules: dict[int, QwenImage21Denoiser] = {
        patch_tokens: QwenImage21Denoiser(
            transformer,
            width=group[0].width,
            height=group[0].height,
            max_text_tokens=max_input_tokens,
            max_prefix_tokens=max_prefix_tokens,
            drop_idx=resolved_drop_idx,
            resolutions=tuple((r.width, r.height) for r in group),
            num_steps=params.steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
            vae_spatial_compression=spatial_compression,
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, QwenImage21Decoder] = {
        spec.label: QwenImage21Decoder(
            vae,
            width=spec.width,
            height=spec.height,
            squeeze_batch=False,
            rgba=(output_channels == 4),
        ).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")

    for cap in reversed(resolved_patch_caps):
        name = f"vision_p{cap}"
        forwards[name] = PreparedQwenImage21VisionGeneration(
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

    for bucket, dit_cap in bucket_pairs:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Qwen21EncodeForward(
            encode_stage,
            buffers,
            token_capacity=bucket,
            dit_prefix_cap=dit_cap,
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
        forwards[name] = _Qwen21DenoiseForward(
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
    pixel_output_kind = pb.IMAGE_RGBA_U8 if output_channels == 4 else pb.IMAGE_RGB_U8
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = _Qwen21DecodeForward(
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
                pixel_output_kind,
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
        buffers.diffusion_step_count.fill_(params.steps)
        buffers.diffusion_step_index.fill_(0)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(max(resolved_drop_idx + 4, 8), sample_tok))
        buffers.prefill_positions.zero_()
        buffers.vision_token_indices.fill_(-1)
        vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "target_frame_pos").fill_(4)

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
        for px_buf in buffers.pixel_outputs.values():
            px_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_qwen_image_21_frontend_and_assets(
        tokenizer_dir,
        model_config_dir=model_config_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template=chat_template_override,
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
        frontend=_qwen21_frontend_contract(image_token_id=image_token_id),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _qwen21_identity(
        model_id=model_id,
        resolutions=resolutions,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_buckets,
        dit_prefix_caps=resolved_prefix_caps,
        default_steps=params.steps,
        drop_idx=resolved_drop_idx,
        max_images=int(max_images),
        output_channels=output_channels,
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
        "max_images": int(max_images),
        "output_channels": output_channels,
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
        "pixel_output_bytes": sum(t.nbytes for t in buffers.pixel_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(resolved_buckets),
        "dit_prefix_caps": list(resolved_prefix_caps),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_qwen_image_21_weights(visual, lm, transformer, vae)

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
    model_id: str = "Qwen/Qwen-Image-2.1-Turbo",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load Qwen-Image-2.1 from `snapshot` and capture its unified `VISION`, `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from transformers import Qwen3VLForConditionalGeneration

    snapshot_path = Path(snapshot)
    sample_sigmas: tuple[float, ...] | None = None
    model_index_path = snapshot_path / "model_index.json"
    if model_index_path.is_file():
        model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
        raw_sigmas = model_index.get("sample_sigmas")
        if raw_sigmas is not None:
            sample_sigmas = tuple(float(s) for s in raw_sigmas)

    scheduler_config: dict[str, Any] | None = None
    scheduler_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if scheduler_cfg_path.is_file():
        scheduler_config = json.loads(scheduler_cfg_path.read_text(encoding="utf-8"))

    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=config.dtype
    )
    vae = AutoencoderKLQwenImage21.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
    )
    tokenizer_dir = snapshot_path / "processor"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    model_config_dir = snapshot_path / "text_encoder"
    if not (model_config_dir / "config.json").is_file():
        model_config_dir = tokenizer_dir

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        model_config_dir=model_config_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        sample_sigmas=sample_sigmas,
        scheduler_config=scheduler_config,
    )
