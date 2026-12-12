# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable CUDA-graph capture and `PreparedModel` builder for diffusion recipes.

Wires vanilla Diffusers `ENCODE`, `DENOISE`, and `DECODE` stage modules into
Flare's native two-frame execution ABI (`PreparedExecution` / `PreparedModel`),
`Capacity::STATE_ROWS` slot storage, 17-field `completion_records`,
`ModelContract`, and zero-KV `diffusion_server_config`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    PromptEncoder,
    frontend_assets,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import Replicated, annotate_partition, declared_views
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.cfg_parallel import PredictionGather
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import Resolution, diffusion_text_buckets

COMPLETION_RECORD_FIELDS = 17  # 16 header/vector metadata fields + 1 token slot (token_capacity = 1).
STATUS_INACTIVE = 0
STATUS_RUNNING = 1
STATUS_FINISHED = 2
STATUS_ERROR = 3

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


class DiffusionSession:
    """Minimal preparation session lifecycle adapter required by `PreparedModel`."""

    def __init__(self) -> None:
        self.frozen = False
        self.closed = False

    def freeze(self) -> None:
        self.frozen = True

    def close(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class DiffusionResolutionSpec:
    """One prepared output canvas and its latent patch token geometry."""

    width: int
    height: int
    patch_tokens: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def output_buffer_name(self) -> str:
        return f"rgb_output_{self.width}x{self.height}"


@dataclass(frozen=True)
class DiffusionExecutionBuffers:
    """Contiguous CUDA execution buffers bound into `PreparedExecution`."""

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
    arena: DiffusionStateArena
    rgb_outputs: Mapping[str, torch.Tensor]

    @classmethod
    def allocate(
        cls,
        *,
        max_active: int,
        max_text_tokens: int,
        layout: DiffusionStateLayout,
        resolutions: Sequence[DiffusionResolutionSpec],
        device: torch.device,
        core_storage: Any = None,
    ) -> DiffusionExecutionBuffers:
        slots = request_capacity(max_active)
        state_rows = 1 + slots
        arena = DiffusionStateArena.allocate(
            layout,
            state_rows,
            device,
            storage=core_storage,
            backed_slots=state_rows,
        )

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        rgb_outputs = {
            spec.output_buffer_name: zeros((1, spec.height, spec.width, 3), torch.uint8)
            for spec in resolutions
        }
        return cls(
            frame_index=zeros((1,), torch.int32),
            submission_sequence=zeros((1,), torch.int64),
            completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
            request_state_rows=zeros((slots, 1), torch.int32),
            row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=device),
            row_generations=zeros((slots,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            sampling_seed=zeros((slots,), torch.int64),
            image_width=zeros((slots,), torch.int32),
            image_height=zeros((slots,), torch.int32),
            diffusion_step_count=zeros((slots,), torch.int32),
            diffusion_step_index=zeros((slots,), torch.int32),
            token_ids=zeros((max_text_tokens,), torch.int32),
            query_lengths=zeros((slots,), torch.int32),
            arena=arena,
            rgb_outputs=rgb_outputs,
        )

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        """Return all contiguous device buffers registered in `PreparedModel.buffers`."""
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
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.rgb_outputs)
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return disposable / zero-initialized storage spans omitted from core weight snapshots."""
        # `state_pool` is dynamic STATE_ROWS storage owned by CoreStorage; inputs,
        # completion_records, and rgb_output buffers are zero-initialized at startup.
        zero_tensors = [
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
            *self.rgb_outputs.values(),
        ]
        return storage_ranges(zero_tensors)


def register_numeric_buffers(
    tensors: Sequence[torch.Tensor],
    *,
    core_storage: Any = None,
) -> None:
    """Register integer and byte tensors as numeric storage to prevent pointer-scan false positives."""
    numeric_storage = None if core_storage is None else getattr(core_storage, "numeric_storage", None)
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.is_floating_point() or tensor.is_complex():
            continue
        if tensor.is_meta or tensor.numel() == 0:
            continue
        record_numeric_tensor(tensor)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def register_module_numeric_buffers(
    modules: Sequence[nn.Module],
    *,
    core_storage: Any = None,
) -> None:
    """Register every integer, byte, boolean, or quantized payload tensor on `modules` as numeric storage."""
    collected: list[torch.Tensor] = []
    numeric_storage = None if core_storage is None else getattr(core_storage, "numeric_storage", None)
    for module in modules:
        for buf in module.buffers():
            if not buf.is_floating_point() and not buf.is_complex():
                collected.append(buf)
        for sub in module.modules():
            getter = getattr(sub, "numeric_tensors", None)
            if callable(getter):
                for tensor in getter():
                    if isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.numel() > 0:
                        record_numeric_tensor(tensor)
                        if numeric_storage is not None:
                            numeric_storage.record(tensor)
    register_numeric_buffers(collected, core_storage=core_storage)


def write_diffusion_completion(
    *,
    completion_records: torch.Tensor,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    consumed_tokens: torch.Tensor,
    generated_tokens: torch.Tensor,
    status_value: int | torch.Tensor,
    batch_capacity: int,
    row_indices: torch.Tensor,
    slot_indices: torch.Tensor,
    error_code: int | torch.Tensor = 0,
) -> None:
    """Write 17-field Helios `completion_records` for the active frame without host sync.

    Active submission rows scatter into their target request slot with:
    - `token_id = -1`, `emitted_count = 0`, `offered_drafts = 0`, `accepted_drafts = 0`
    - `copy_offered_mask = 0`, `model_reserved = -1`, `draft_cache_consumed = 0`
    - `verification_width = 1`, `tokens[0] = -1`, `error_code = error_code`
    - `status = status_value` (`1` running for ENCODE/DENOISE, `2` finished for DECODE,
      `3` error on device-side validation failure).
    Inactive request slots are zeroed (`status = 0`).
    """
    device = completion_records.device
    slots = completion_records.shape[1]

    slot_ids = row_slot_ids[:batch_capacity].to(torch.int64)
    generations = row_generations[:batch_capacity].to(torch.int64)
    live = live_rows[0].to(torch.int64)
    active = (row_indices < live) & (slot_ids >= 0) & (slot_ids < slots)

    seq = submission_sequence[0].to(torch.int64).expand(batch_capacity)
    consumed = consumed_tokens[:batch_capacity].to(torch.int64)
    generated = generated_tokens[:batch_capacity].to(torch.int64)
    zeros = torch.zeros((batch_capacity,), dtype=torch.int64, device=device)
    neg_ones = torch.full((batch_capacity,), -1, dtype=torch.int64, device=device)
    ones = torch.ones((batch_capacity,), dtype=torch.int64, device=device)
    if isinstance(status_value, torch.Tensor):
        status = status_value.to(device=device, dtype=torch.int64).reshape(-1)
        if status.numel() == 1:
            status = status.expand(batch_capacity)
        else:
            status = status[:batch_capacity]
    else:
        status = torch.full((batch_capacity,), int(status_value), dtype=torch.int64, device=device)
    if isinstance(error_code, torch.Tensor):
        err = error_code.to(device=device, dtype=torch.int64).reshape(-1)
        if err.numel() == 1:
            err = err.expand(batch_capacity)
        else:
            err = err[:batch_capacity]
    else:
        err = torch.full((batch_capacity,), int(error_code), dtype=torch.int64, device=device)

    # Exact 17-word CompletionRecord wire layout matching helios/src/execution/transport.rs.
    candidates = torch.stack(
        (
            generations,  # 0: generation
            seq,  # 1: submission_sequence
            consumed,  # 2: consumed_tokens
            generated,  # 3: generated_tokens
            neg_ones,  # 4: token_id (-1 when emitted_count == 0)
            status,  # 5: status (1 running / 2 finished / 3 error)
            err,  # 6: error_code
            zeros,  # 7: reserved
            zeros,  # 8: emitted_count
            zeros,  # 9: offered_drafts
            zeros,  # 10: accepted_drafts
            zeros,  # 11: copy_offered_mask
            neg_ones,  # 12: model_reserved
            zeros,  # 13: draft_cache_consumed
            zeros,  # 14: vector reserved
            ones,  # 15: verification_width
            neg_ones,  # 16: tokens[0]
        ),
        dim=-1,
    )

    match = active.unsqueeze(1) & (slot_ids.unsqueeze(1) == slot_indices.unsqueeze(0))
    per_slot = torch.where(match.unsqueeze(-1), candidates.unsqueeze(1), 0).sum(dim=0)
    frame = frame_index.to(torch.long).reshape(1)
    completion_records.index_copy_(0, frame, per_slot.unsqueeze(0))


def _resolve_active_state_rows(
    buffers: DiffusionExecutionBuffers,
    *,
    batch_capacity: int,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(state_rows, safe_state_rows, active_int32)` for `batch_capacity` rows on device."""
    slots = buffers.slots
    slot_ids = buffers.row_slot_ids[:batch_capacity].to(torch.long)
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


class _EncodeGraphForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one text-length bucket."""

    def __init__(
        self,
        encoder: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        prompt_dtype: torch.dtype,
        fixed_prompt_ids: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.register_buffer("fixed_prompt_ids", fixed_prompt_ids, persistent=False)
        self.exec_buffers = buffers
        self.token_capacity = token_capacity
        self.max_text_tokens = max_text_tokens
        self.prompt_dtype = prompt_dtype
        enc_params = inspect.signature(encoder.forward).parameters
        self._accepts_text_length = "text_length" in enc_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in enc_params.values()
        )
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(token_capacity, dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer("zero_token", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        state_rows, _, active_i32 = _resolve_active_state_rows(
            self.exec_buffers, batch_capacity=1, row_indices=self.row_indices
        )
        if self.fixed_prompt_ids is None:
            text_length = self.exec_buffers.query_lengths[:1].clamp(1, self.token_capacity).reshape(1, 1).to(torch.int32)
            raw_ids = self.exec_buffers.token_ids[: self.token_capacity].to(torch.long)
            valid_tokens = self.token_positions < text_length.reshape(1)
            input_ids = torch.where(valid_tokens, raw_ids, self.zero_token).unsqueeze(0)
        else:
            # The branch caches its own length but acknowledges the submitted prompt on both ranks.
            input_ids = self.fixed_prompt_ids.reshape(1, -1)
            text_length = self.exec_buffers.query_lengths.new_full((1, 1), input_ids.shape[1])
        if self._accepts_text_length:
            encoded = self.encoder(input_ids, text_length=text_length.reshape(1)).to(dtype=self.prompt_dtype)
        else:
            encoded = self.encoder(input_ids).to(dtype=self.prompt_dtype)
        if encoded.shape[1] < self.max_text_tokens:
            pad_len = self.max_text_tokens - encoded.shape[1]
            pad_shape = (1, pad_len, *encoded.shape[2:])
            pad = torch.zeros(pad_shape, dtype=self.prompt_dtype, device=encoded.device)
            prompt_embeds = torch.cat((encoded, pad), dim=1).contiguous()
        else:
            prompt_embeds = encoded[:, : self.max_text_tokens].contiguous()

        seed = self.exec_buffers.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=encoded.device)

        self.exec_buffers.arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("text_length", text_length, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("step_index", zero_step, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("seed", seed, state_rows, active_i32, allow_zero=False)

        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=self.exec_buffers.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _DenoiseGraphForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one patch-token profile."""

    def __init__(
        self,
        denoiser: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        max_text_tokens: int,
        text_embed_dim: int,
        prompt_dtype: torch.dtype,
        parameters: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.parameter_rows = {name: tensor[:1] for name, tensor in (parameters or {}).items()}
        self.exec_buffers = buffers
        self.patch_tokens = patch_tokens
        self.patch_dim = patch_dim
        self.max_text_tokens = max_text_tokens
        self.text_embed_dim = text_embed_dim
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        den_params = inspect.signature(denoiser.forward).parameters
        self._accepts_seed = "seed" in den_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in den_params.values()
        )
        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, patch_tokens, patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_state_rows(
            self.exec_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        text_length = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        self.exec_buffers.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        self.exec_buffers.arena.gather_region("text_length", safe_state_rows, text_length)
        self.exec_buffers.arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = self.exec_buffers.diffusion_step_index[:1]
        seed = self.exec_buffers.sampling_seed[:1]
        initial_noise = self.noise(seed)
        is_first_step = (step_index == 0).view(1, 1, 1)
        current_latents = torch.where(is_first_step, initial_noise, stored_latents)

        denoise_kwargs: dict[str, Any] = {
            "text_length": text_length.reshape(1),
            "image_width": self.exec_buffers.image_width[:1],
            "image_height": self.exec_buffers.image_height[:1],
        }
        if self._accepts_seed:
            denoise_kwargs["seed"] = seed
        next_latents = self.denoiser(
            current_latents,
            prompt_embeds,
            step_index,
            **denoise_kwargs,
            **self.parameter_rows,
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        self.exec_buffers.arena.scatter_region("latents", next_latents, state_rows, active_i32, allow_zero=False)
        self.exec_buffers.arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _DecodeGraphForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable for one output `(width, height)`."""

    def __init__(
        self,
        decoder: nn.Module,
        buffers: DiffusionExecutionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.resolution = resolution
        self.patch_dim = patch_dim
        self.rgb_output = buffers.rgb_outputs[resolution.output_buffer_name]
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        device = self.exec_buffers.frame_index.device
        _, safe_state_rows, _ = _resolve_active_state_rows(
            self.exec_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        latents = torch.empty(
            (1, self.resolution.patch_tokens, self.patch_dim), dtype=torch.float32, device=device
        )
        self.exec_buffers.arena.gather_region("latents", safe_state_rows, latents)
        rgb = self.decoder(latents)
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        self.rgb_output.copy_(rgb)

        step_count = self.exec_buffers.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=self.exec_buffers.completion_records,
            frame_index=self.exec_buffers.frame_index,
            submission_sequence=self.exec_buffers.submission_sequence,
            row_slot_ids=self.exec_buffers.row_slot_ids,
            row_generations=self.exec_buffers.row_generations,
            live_rows=self.exec_buffers.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def prepare_diffusion_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    prompt_encoder: PromptEncoder | str,
    chat_template_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Prepare Helios frontend metadata and verified tokenizer/template assets for diffusion.

    For `PROMPT_RAW_TEXT`, only `tokenizer.json` is collected. For `PROMPT_JINJA`,
    uses `chat_template_override` when supplied, otherwise `chat_template.jinja`
    or the embedded `chat_template` string from `tokenizer_config.json`.
    """
    tok_path = Path(tokenizer_dir)
    encoder = (
        prompt_encoder
        if isinstance(prompt_encoder, PromptEncoder)
        else PromptEncoder[prompt_encoder]
    )
    if encoder == PromptEncoder.PROMPT_RAW_TEXT:
        frontend = prepare_frontend(tok_path, eos_token_ids=(), prompt_encoder=encoder)
        assets = frontend_assets(tok_path, prompt_encoder=encoder)
        return frontend, assets

    frontend = prepare_frontend(tok_path, eos_token_ids=(), prompt_encoder=encoder, encode_only=True)
    chat_template_asset = None
    if chat_template_override is not None:
        chat_template_asset = verified_text_asset(chat_template_override)
    else:
        template_file = tok_path / "chat_template.jinja"
        if not template_file.is_file():
            cfg_file = tok_path / "tokenizer_config.json"
            if cfg_file.is_file():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                raw_template = cfg.get("chat_template")
                if isinstance(raw_template, str) and raw_template:
                    chat_template_asset = verified_text_asset(raw_template)
    assets = frontend_assets(tok_path, prompt_encoder=encoder, chat_template=chat_template_asset)
    return frontend, assets


def _snapshot_identity(model_id: str, resolutions: Sequence[DiffusionResolutionSpec], steps: int) -> str:
    payload = f"{model_id}:{steps}:" + ",".join(f"{r.width}x{r.height}:{r.patch_tokens}" for r in resolutions)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _seed_buffers_for_capture(
    buffers: DiffusionExecutionBuffers,
    *,
    resolution: DiffusionResolutionSpec,
    token_capacity: int,
    steps: int,
) -> None:
    """Populate valid slot 0 -> state row 1 inputs before warmup and graph capture."""
    buffers.frame_index.fill_(0)
    buffers.submission_sequence.fill_(1)
    buffers.live_rows.fill_(1)
    buffers.row_slot_ids.fill_(-1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations.fill_(0)
    buffers.row_generations[0] = 1
    buffers.request_state_rows.fill_(0)
    buffers.request_state_rows[0, 0] = 1
    buffers.sampling_seed.fill_(0)
    buffers.sampling_seed[0] = 42
    buffers.image_width.fill_(resolution.width)
    buffers.image_height.fill_(resolution.height)
    buffers.diffusion_step_count.fill_(steps)
    buffers.diffusion_step_index.fill_(0)
    buffers.token_ids.fill_(1)
    buffers.query_lengths.fill_(min(8, token_capacity))


def prepare_diffusion_model(
    *,
    model_id: str,
    served_model_name: str,
    input_vocabulary: int,
    max_active: int,
    max_text_tokens: int,
    text_embed_dim: int,
    patch_dim: int,
    resolutions: Sequence[DiffusionResolutionSpec],
    default_steps: int,
    min_steps: int,
    max_steps: int,
    encode_module: nn.Module,
    denoise_builder: Callable[[int, tuple[tuple[int, int], ...]], nn.Module],
    decode_builder: Callable[[DiffusionResolutionSpec], nn.Module],
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    device: int = 0,
    prompt_dtype: torch.dtype = torch.bfloat16,
    text_buckets: Sequence[int] | None = None,
    core_storage: Any = None,
    retain_graphs: bool = False,
    identity: str | None = None,
    headroom_bytes: int = 0,
    extra_resources: Sequence[Any] = (),
    prompt_shape: tuple[int, ...] | None = None,
    zero_ranges_extra: Sequence[torch.Tensor] = (),
    rebuild_weights: Any = None,
    fixed_prompt_ids: Sequence[int] | None = None,
    denoise_parameters: Sequence[dict[str, Any]] = (),
    exchange: PredictionGather | None = None,
) -> PreparedModel:
    """Capture `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs and assemble a `PreparedModel`.

    Groups `resolutions` by unique `patch_tokens` to build one `DIFFUSION_DENOISE`
    graph per patch-token capacity, captures one `DIFFUSION_ENCODE` graph per
    prompt-token bucket, and captures one `DIFFUSION_DECODE` graph per declared
    `(width, height)` resolution writing into its registered `uint8` output buffer.
    """
    if not resolutions:
        raise ValueError("prepare_diffusion_model requires at least one resolution")
    torch_device = torch.device("cuda", device)
    torch.cuda.set_device(torch_device)

    resolved_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_buckets or resolved_buckets[-1] > max_text_tokens:
        raise ValueError("text_buckets must be nonempty and bounded by max_text_tokens")

    max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
    resolved_prompt_shape = (
        (max_text_tokens, text_embed_dim) if prompt_shape is None else tuple(prompt_shape)
    )
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=resolved_prompt_shape,
        latent_shape=(max_patch_tokens, patch_dim),
        prompt_dtype=prompt_dtype,
        latent_dtype=torch.float32,
    )

    buffers = DiffusionExecutionBuffers.allocate(
        max_active=max_active,
        max_text_tokens=max_text_tokens,
        layout=layout,
        resolutions=resolutions,
        device=torch_device,
        core_storage=core_storage,
    )

    # Group resolutions sharing patch_tokens so one DENOISE graph serves every matching aspect ratio.
    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    encode_module = encode_module.to(torch_device).eval()
    denoise_modules: dict[int, nn.Module] = {
        patch_tokens: denoise_builder(
            patch_tokens, tuple((r.width, r.height) for r in group)
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, nn.Module] = {
        spec.label: decode_builder(spec).to(torch_device).eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    fixed_ids = None if fixed_prompt_ids is None else torch.tensor(fixed_prompt_ids, device=torch_device, dtype=torch.long)
    parameter_buffers = {
        p["name"]: torch.full((buffers.slots,), p["default_value"], device=torch_device, dtype=torch.float32)
        for p in denoise_parameters
    }

    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _EncodeGraphForward(
            encode_module,
            buffers,
            token_capacity=bucket,
            max_text_tokens=max_text_tokens,
            prompt_dtype=prompt_dtype,
            fixed_prompt_ids=fixed_ids,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )

    for patch_tokens, group in resolutions_by_patches.items():
        name = f"denoise_b1_p{patch_tokens}"
        forwards[name] = _DenoiseGraphForward(
            denoise_modules[patch_tokens],
            buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
            max_text_tokens=max_text_tokens,
            text_embed_dim=text_embed_dim,
            prompt_dtype=prompt_dtype,
            parameters=parameter_buffers,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=patch_tokens,
            inputs=(*_DENOISE_INPUTS, *parameter_buffers),
        )

    decode_resolutions: dict[str, DiffusionResolutionSpec] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = _DecodeGraphForward(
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

    # Register all uint8/integer execution and module buffers as numeric storage.
    buffer_dict = buffers.as_buffer_dict()
    buffer_dict.update(parameter_buffers)
    register_numeric_buffers(
        [*buffer_dict.values(), buffers.arena.memory_capacity],
        core_storage=core_storage,
    )
    register_module_numeric_buffers(
        [encode_module, *denoise_modules.values(), *decode_modules.values(), *forwards.values()],
        core_storage=core_storage,
    )

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    def seed(name: str) -> None:
        sig = signatures[name]
        if sig.kind == "diffusion_decode":
            sample_res = decode_resolutions[name]
        elif sig.kind == "diffusion_denoise":
            sample_res = resolutions_by_patches[sig.token_capacity][0]
        else:
            sample_res = resolutions[0]
        sample_tok = sig.token_capacity if sig.kind == "diffusion_encode" else resolved_buckets[0]
        _seed_buffers_for_capture(buffers, resolution=sample_res, token_capacity=sample_tok, steps=default_steps)

    with torch.no_grad(), torch.cuda.device(torch_device):
        stream.wait_stream(torch.cuda.current_stream())
        if exchange is not None:
            # Warm every collective shape before the first capture retains channel storage.
            with torch.cuda.stream(stream):
                for name, forward_mod in forwards.items():
                    exchange.barrier(f"warmup {name}")
                    seed(name)
                    forward_mod()
            stream.synchronize()

        for name, forward_mod in forwards.items():
            if exchange is not None:
                exchange.barrier(f"prime {name}")
            with torch.cuda.stream(stream):
                seed(name)
                forward_mod()
                forward_mod()
            stream.synchronize()

            graph = capture_graph(retain_graphs=retain_graphs)
            capture = nullcontext() if exchange is None else exchange.capture(name)
            with capture as tracker, torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                forward_mod()

            if core_storage is not None:
                has_metadata = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = (
                    None
                    if (has_metadata or not retain_graphs)
                    else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                )
                graph = record_export_graph(
                    graph,
                    core_storage,
                    owners=(forward_mod,),
                    instantiation_flags=inst_flags,
                )
            elif retain_graphs:
                instantiate_graph(graph)
            if tracker is not None and tracker["min_compute_sms"]:
                graph._flare_min_compute_sms = tracker["min_compute_sms"]
            graphs[name] = graph

        # Reset mutable buffers to clean zero state after capture warmups.
        buffers.arena.backing.zero_()
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    diffusion_input_table = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise", core_parameters=denoise_parameters),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    graph_contract_list = contract_lib.graph_contracts(
        signatures,
        diffusion_input_table,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )
    iter_bounds = contract_lib.iteration_bounds(
        default_steps=default_steps,
        min_steps=min_steps,
        max_steps=max_steps,
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graph_contract_list,
        frontend=contract_lib.diffusion_frontend(),
        core_parameters=denoise_parameters,
        iteration_bounds=iter_bounds,
    )
    resolved_identity = identity or _snapshot_identity(model_id, resolutions, default_steps)
    if exchange is not None:
        resolved_identity = hashlib.sha256(f"{resolved_identity}:cfg-parallel".encode()).hexdigest()
    server_config = diffusion_server_config(
        model_id=model_id,
        identity=resolved_identity,
        model_contract=model_contract,
        max_sequence_tokens=max_text_tokens,
        state_rows=buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=(served_model_name,),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0 if exchange is None else exchange.rank,
        "world_size": 1 if exchange is None else len(exchange.coordinator.ranks),
        "device": device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": buffers.slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": buffers.arena.backing.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(resolved_buckets),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": headroom_bytes,
    }

    session = DiffusionSession() if exchange is None else exchange.session
    session.freeze()
    export_zero = buffers.zero_ranges()
    if zero_ranges_extra or parameter_buffers:
        export_zero += storage_ranges([*zero_ranges_extra, *parameter_buffers.values()])
    resolved_rebuild_weights = (
        rebuild_weights(encode_module, denoise_modules, decode_modules)
        if callable(rebuild_weights)
        else rebuild_weights
    )
    if exchange is not None:
        for _, _, tensor, _, _ in declared_views(resolved_rebuild_weights):
            annotate_partition(tensor, Replicated())
    return PreparedModel(
        device=device,
        close_resources=() if exchange is None else (exchange.runtime,),
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=export_zero,
        rebuild_weights=resolved_rebuild_weights,
        resources=(
            buffers,
            encode_module,
            denoise_modules,
            decode_modules,
            forwards,
            stream,
            graph_pool,
            session,
            *extra_resources,
        ),
    )


def resolution_specs_from_canvas(
    resolutions: Sequence[Resolution],
    *,
    patch_stride: int,
) -> tuple[DiffusionResolutionSpec, ...]:
    """Convert parsed `(width, height)` `Resolution` entries into `DiffusionResolutionSpec`s."""
    specs: list[DiffusionResolutionSpec] = []
    for res in resolutions:
        if res.width % patch_stride or res.height % patch_stride:
            raise ValueError(f"resolution {res.label} must be divisible by patch stride {patch_stride}")
        patch_tokens = (res.width // patch_stride) * (res.height // patch_stride)
        specs.append(DiffusionResolutionSpec(width=res.width, height=res.height, patch_tokens=patch_tokens))
    return tuple(specs)
