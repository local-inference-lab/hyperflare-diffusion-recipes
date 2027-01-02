# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and CUDA-graph capture for single-GPU Anima / AniSee."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models import AnimaTextConditioner, CosmosTransformer3DModel
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder, frontend_assets, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3Model

from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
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
from hyperflare_diffusion_recipes.parameters import diffusion_text_buckets
from hyperflare_diffusion_recipes.recipes.anima.model import (
    AnimaDecoder,
    AnimaDenoiser,
    AnimaTextEncoder,
    build_qwen_to_t5_table,
    load_anima_single_file_weights,
)
from hyperflare_diffusion_recipes.recipes.anima.recipe import (
    FLOW_SHIFT,
    MAX_GUIDANCE_SCALE,
    MAX_STEPS,
    MIN_COND_SEQ_LEN,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    PATCH_SIZE,
    RECIPE,
    VAE_SPATIAL_COMPRESSION,
    AnimaParameters,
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
    "guidance_scale",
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


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Anima / AniSee graph capture."""

    parameters: AnimaParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, AnimaParameters):
            raise TypeError("Anima PreparationConfig requires AnimaParameters")


def declare_anima_weights(
    text_encoder: nn.Module,
    text_conditioner: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Anima / AniSee adapter export."""
    roots: dict[str, object] = {
        "text_encoder": text_encoder,
        "text_conditioner": text_conditioner,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "text_conditioner.embed": "text_conditioner",
        "text_conditioner.in_proj": "text_conditioner",
        "text_conditioner.out_proj": "text_conditioner",
        "text_conditioner.norm": "text_conditioner",
        "dit.patch_embed": "dit",
        "dit.time_embed": "dit",
        "dit.norm_out": "dit",
        "dit.proj_out": "dit",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("blocks", "layers", "transformer_blocks"))


@dataclass(frozen=True)
class _AnimaExecutionBuffers:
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
    arena: DiffusionStateArena
    rgb_outputs: Mapping[str, torch.Tensor]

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
            "guidance_scale": self.guidance_scale,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.rgb_outputs)
        return result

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
                *self.rgb_outputs.values(),
            ]
        )


def _resolve_active_row(buffers: _AnimaExecutionBuffers) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    limit = buffers.arena.memory_capacity[0].to(torch.int64)
    state_rows = buffers.request_state_rows[:1, 0].to(torch.int64)
    live = buffers.live_rows[0].to(torch.int64)
    active = (live > 0) & (state_rows > 0) & (state_rows < limit)
    safe_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_rows, active.to(torch.int32)


class _AnimaEncodeForward(nn.Module):
    def __init__(
        self,
        encoder: AnimaTextEncoder,
        buffers: _AnimaExecutionBuffers,
        *,
        token_capacity: int,
        neg_prompt_embeds: torch.Tensor,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        device = buffers.frame_index.device
        slots = buffers.completion_records.shape[1]
        self.register_buffer("neg_prompt_embeds", neg_prompt_embeds.clone().contiguous(), persistent=True)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("zero_step", torch.zeros((1, 1), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_gen", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        state_rows, _, active_i32 = _resolve_active_row(b)
        qlen = b.query_lengths[:1].to(torch.int64).clamp(1, self.token_capacity)
        prompt_embeds = self.encoder(
            b.token_ids[: self.token_capacity].unsqueeze(0),
            text_length=qlen,
        )
        b.arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("neg_prompt_embeds", self.neg_prompt_embeds, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("step_index", self.zero_step, state_rows, active_i32, allow_zero=False)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=qlen,
            generated_tokens=self.zero_gen,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _AnimaDenoiseForward(nn.Module):
    def __init__(
        self,
        denoiser: AnimaDenoiser,
        buffers: _AnimaExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        device = buffers.frame_index.device
        slots = buffers.completion_records.shape[1]
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = buffers.arena.layout.region("prompt_embeds").dtype
        self.max_out_tokens = buffers.arena.layout.region("latents").shape[0]
        self.philox = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_rows, active_i32 = _resolve_active_row(b)
        step_idx = b.diffusion_step_index[:1].to(torch.int64)
        total_steps = b.diffusion_step_count[:1].to(torch.int64)

        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        neg_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        full_lat = torch.empty((1, self.max_out_tokens, self.patch_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("prompt_embeds", safe_rows, prompt_embeds)
        b.arena.gather_region("neg_prompt_embeds", safe_rows, neg_embeds)
        b.arena.gather_region("latents", safe_rows, full_lat)

        latents = full_lat[:, : self.patch_tokens]
        noise = self.philox(b.sampling_seed[:1])
        latents = torch.where((step_idx == 0).view(1, 1, 1), noise, latents)

        next_latents, _, _ = self.denoiser(
            latents,
            prompt_embeds,
            step_idx,
            total_steps=total_steps,
            neg_prompt_embeds=neg_embeds,
            guidance_scale=b.guidance_scale[:1],
        )
        if self.patch_tokens < self.max_out_tokens:
            pad = torch.zeros(
                (1, self.max_out_tokens - self.patch_tokens, self.patch_dim),
                dtype=torch.float32,
                device=device,
            )
            full_next = torch.cat((next_latents, pad), dim=1)
        else:
            full_next = next_latents
        next_step = (step_idx + 1).reshape(1, 1).to(torch.int32)
        b.arena.scatter_region("latents", full_next, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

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


class _AnimaDecodeForward(nn.Module):
    def __init__(
        self,
        decoder: AnimaDecoder,
        buffers: _AnimaExecutionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.max_out_tokens = buffers.arena.layout.region("latents").shape[0]
        device = buffers.frame_index.device
        slots = buffers.completion_records.shape[1]
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(slots, dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_rows, _ = _resolve_active_row(b)
        full_lat = torch.empty((1, self.max_out_tokens, self.patch_dim), dtype=torch.float32, device=device)
        b.arena.gather_region("latents", safe_rows, full_lat)
        latents = full_lat[:, : self.resolution.patch_tokens]
        rgb = self.decoder(latents)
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


def _anima_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    text_buckets: Sequence[int],
    default_steps: int,
    default_guidance_scale: float,
    transformer_weights: str,
) -> str:
    payload = {
        "recipe": "anima",
        "model_id": model_id,
        "resolutions": [r.label for r in resolutions],
        "text_buckets": list(text_buckets),
        "default_steps": int(default_steps),
        "default_guidance_scale": float(default_guidance_scale),
        "transformer_weights": transformer_weights,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    text_conditioner: AnimaTextConditioner,
    transformer: CosmosTransformer3DModel,
    vae: AutoencoderKLQwenImage,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    qwen_to_t5_table: torch.Tensor | None = None,
    neg_prompt_embeds: torch.Tensor | None = None,
    model_id: str = "circlestone-labs/Anima-Base-v1.0-Diffusers",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
) -> PreparedModel:
    """Capture Anima / AniSee `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs."""
    params = config.parameters
    dim_mult = getattr(vae.config, "dim_mult", None)
    vae_spatial_compression = (
        2 ** (len(dim_mult) - 1) if dim_mult else VAE_SPATIAL_COMPRESSION
    )
    patch_stride = vae_spatial_compression * PATCH_SIZE[2]
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    patch_dim = int(transformer.config.in_channels) * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]
    cond_dim = int(text_conditioner.config.target_dim)
    max_text_tokens = int(params.max_text_tokens)
    resolved_buckets = (
        tuple(sorted(set(int(x) for x in text_buckets)))
        if text_buckets is not None
        else diffusion_text_buckets(max_text_tokens, min_bucket=64)
    )
    max_input_tokens = resolved_buckets[-1]
    max_out_tokens = max(r.patch_tokens for r in resolutions)

    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    encode_stage = AnimaTextEncoder(
        text_encoder,
        text_conditioner,
        qwen_to_t5_table=qwen_to_t5_table,
        min_sequence_length=MIN_COND_SEQ_LEN,
    ).to(torch_device, dtype=config.dtype).eval()
    transformer = transformer.to(torch_device, dtype=config.dtype).eval()
    vae = vae.to(torch_device, dtype=config.dtype).eval()

    if neg_prompt_embeds is None:
        empty_ids = torch.zeros((1, 1), dtype=torch.int64, device=torch_device)
        empty_mask = torch.ones((1, 1), dtype=torch.int64, device=torch_device)
        empty_t5 = torch.full((1, 1), encode_stage.t5_eos_token_id, dtype=torch.int64, device=torch_device)
        neg_prompt_embeds = encode_stage.encode_direct(empty_ids, empty_mask, empty_t5, empty_mask)
    else:
        neg_prompt_embeds = neg_prompt_embeds.to(device=torch_device, dtype=config.dtype).contiguous()

    slots = request_capacity(config.max_active)
    state_rows = 1 + slots
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(MIN_COND_SEQ_LEN, cond_dim),
        latent_shape=(max_out_tokens, patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("neg_prompt_embeds", (MIN_COND_SEQ_LEN, cond_dim), config.dtype),
        ),
    )
    arena = DiffusionStateArena.allocate(layout, state_rows, torch_device, storage=core_storage, backed_slots=state_rows)

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _AnimaExecutionBuffers(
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
        guidance_scale=torch.full((slots,), params.guidance_scale, dtype=torch.float32, device=torch_device),
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
        arena=arena,
        rgb_outputs={
            spec.output_buffer_name: zeros((1, spec.height, spec.width, 3), torch.uint8)
            for spec in resolutions
        },
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    denoise_modules = {
        p: AnimaDenoiser(
            transformer,
            width=grp[0].width,
            height=grp[0].height,
            resolutions=tuple((r.width, r.height) for r in grp),
            max_steps=MAX_STEPS,
            shift=FLOW_SHIFT,
            default_guidance_scale=params.guidance_scale,
            vae_spatial_compression=vae_spatial_compression,
        ).to(torch_device).eval()
        for p, grp in resolutions_by_patches.items()
    }
    decode_modules = {
        spec.label: AnimaDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            vae_spatial_compression=vae_spatial_compression,
        ).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _AnimaEncodeForward(
            encode_stage,
            buffers,
            token_capacity=bucket,
            neg_prompt_embeds=neg_prompt_embeds,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )
    for patch_tokens in resolutions_by_patches:
        name = f"denoise_b1_p{patch_tokens}"
        forwards[name] = _AnimaDenoiseForward(
            denoise_modules[patch_tokens],
            buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=patch_tokens,
            inputs=_DENOISE_INPUTS,
        )
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for idx, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        forwards[name] = _AnimaDecodeForward(
            decode_modules[spec.label], buffers, resolution=spec, patch_dim=patch_dim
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
                default_variant=(idx == 0),
            )
        ]

    buffer_dict = buffers.as_buffer_dict()

    def _seed() -> None:
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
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
        buffers.query_lengths.fill_(min(8, resolved_buckets[0]))

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    effective_retain = bool(config.retain_graphs or core_storage is not None)

    with torch.no_grad(), torch.cuda.device(torch_device):
        for forward_mod in forwards.values():
            _seed()
            with torch.cuda.stream(stream):
                forward_mod()
                forward_mod()
        stream.synchronize()

        register_numeric_buffers([*buffer_dict.values(), arena.memory_capacity], core_storage=core_storage)
        register_module_numeric_buffers(
            [
                encode_stage,
                *denoise_modules.values(),
                *decode_modules.values(),
                *forwards.values(),
            ],
            core_storage=core_storage,
        )

        for name, forward_mod in forwards.items():
            _seed()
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
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    tok_path = Path(tokenizer_dir)
    frontend = prepare_frontend(
        tok_path,
        eos_token_ids=(),
        prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT,
        encode_only=True,
    )
    assets = frontend_assets(tok_path, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT)

    input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise", core_parameters=("guidance_scale",)
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=int(text_encoder.config.vocab_size),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=contract_lib.graph_contracts(
            signatures, input_map, continuation=continuation, rows=1, outputs=graph_outputs
        ),
        frontend=contract_lib.diffusion_frontend(),
        core_parameters=[
            contract_lib.core_parameter(
                "guidance_scale",
                default=float(params.guidance_scale),
                minimum=MIN_GUIDANCE_SCALE,
                maximum=MAX_GUIDANCE_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _anima_identity(
        model_id=model_id,
        resolutions=resolutions,
        text_buckets=resolved_buckets,
        default_steps=params.steps,
        default_guidance_scale=params.guidance_scale,
        transformer_weights=params.transformer_weights,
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
    session = DiffusionSession()
    rebuild_weights = declare_anima_weights(text_encoder, text_conditioner, transformer, vae)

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
            encode_stage,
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
    model_id: str = "circlestone-labs/Anima-Base-v1.0-Diffusers",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load `Anima-Base-v1.0-Diffusers` (with optional single-file ComfyUI weights) and capture CUDA graphs."""
    del progress
    snap = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)

    text_encoder = Qwen3Model.from_pretrained(snap, subfolder="text_encoder", torch_dtype=config.dtype)
    text_conditioner = AnimaTextConditioner.from_pretrained(snap, subfolder="text_conditioner", torch_dtype=config.dtype)
    transformer = CosmosTransformer3DModel.from_pretrained(snap, subfolder="transformer", torch_dtype=config.dtype)
    vae = AutoencoderKLQwenImage.from_pretrained(snap, subfolder="vae", torch_dtype=config.dtype)

    if params.transformer_weights:
        load_anima_single_file_weights(params.transformer_weights, transformer, text_conditioner)

    qwen_tok = AutoTokenizer.from_pretrained(snap / "tokenizer")
    t5_tok = AutoTokenizer.from_pretrained(snap / "t5_tokenizer")
    qwen_to_t5 = build_qwen_to_t5_table(
        qwen_tok,
        t5_tok,
        qwen_vocab_size=int(text_encoder.config.vocab_size),
        t5_unk_id=int(getattr(t5_tok, "unk_token_id", 2) or 2),
    )

    neg_prompt_embeds: torch.Tensor | None = None
    if params.default_negative_prompt:
        q_enc = qwen_tok([params.default_negative_prompt], return_tensors="pt", truncation=True, max_length=params.max_text_tokens)
        t_enc = t5_tok([params.default_negative_prompt], return_tensors="pt", truncation=True, max_length=params.max_text_tokens)
        stage = AnimaTextEncoder(
            text_encoder.to(torch_device),
            text_conditioner.to(torch_device),
            qwen_to_t5_table=qwen_to_t5,
            t5_eos_token_id=int(getattr(t5_tok, "eos_token_id", 1) or 1),
            t5_pad_token_id=int(getattr(t5_tok, "pad_token_id", 0) or 0),
        ).eval()
        with torch.no_grad():
            neg_prompt_embeds = stage.encode_direct(
                q_enc.input_ids.to(torch_device),
                q_enc.attention_mask.to(torch_device),
                t_enc.input_ids.to(torch_device),
                t_enc.attention_mask.to(torch_device),
            ).detach()

    return prepare_from_modules(
        text_encoder=text_encoder,
        text_conditioner=text_conditioner,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=snap / "tokenizer",
        config=config,
        qwen_to_t5_table=qwen_to_t5,
        neg_prompt_embeds=neg_prompt_embeds,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
    )
