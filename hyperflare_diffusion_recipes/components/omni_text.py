# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Self-contained single-GPU paged-KV text serving components for omni recipes.

Implements Helios's autoregressive execution ABI over `ignition.components` and
`b12x.attention` (`paged`, `paged_decode`, `paged_kv_write`):

- `OmniTextPool`: `STATE_ROWS` continuation storage (`last_hidden`, `consumed_tokens`,
  and partial physical KV pages) paired with `KV_PAGES` paged BF16 key/value caches.
- `TextBatchInputs`, `TextMetadata`, `PreparedTextTokenState`, `PreparedTextBatch`:
  request-row validation, zero-sync batch packing, and consumed-token updates.
- `PreparedPagedKVWriter`, `PreparedPagedAttention`: CUDA-graph-safe `b12x` paged KV
  cache writes and GQA attention registered on `RecordedPreparationSession` / `ScratchArena`.
- `PreparedTextGeneration`, `PreparedTextMaintenance`, `PreparedTextResume`: captured
  `PREFILL`/`DECODE`, `INIT`/`RESTORE`/`SNAPSHOT`, and `RESUME` graph callables.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from b12x.attention import paged, paged_decode, paged_kv_write
from b12x.preparation import PreparedCall
from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    INVALID_CONSUMPTION,
    RUNNING,
    AdmissionBuffers,
    DeviceRequestState,
    PreparedAdmission,
    PreparedSampling,
    _check_tensor,
)
from ignition.components.state import (
    PreparedRequestHistory,
    StateLayout,
    StateStorage,
    gather_rows,
    save_hidden,
    scatter_rows,
)
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import planned_scratch, prime_owners
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import benchmark_resource, declare, register_finalizer
import torch
import triton

DEFAULT_PAGE_TOKENS = 64
_BOUND_OPERAND = object()


def _scratch(specs: Any, workspace: Any) -> list[torch.Tensor]:
    specs = tuple(specs)
    if not specs:
        return []
    values = planned_scratch(specs, workspace)
    return list(values) if isinstance(values, tuple) else [values]


def page_specs(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    *,
    kv_dtype: torch.dtype = torch.bfloat16,
) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Yield `(region_name, (page_plane_bytes,))` for every layer's key and value page plane."""
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0 or page_tokens <= 0:
        raise ValueError("paged KV geometry parameters must be positive integers")
    plane_bytes = int(page_tokens) * int(num_kv_heads) * int(head_dim) * kv_dtype.itemsize
    for layer_idx in range(num_layers):
        for field in ("key", "value"):
            yield f"layer{layer_idx}.{field}", (plane_bytes,)


def page_bytes(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    *,
    kv_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Total physical bytes per logical KV cache page across all layers."""
    return sum(
        shape[0]
        for _, shape in page_specs(
            num_layers, num_kv_heads, head_dim, page_tokens, kv_dtype=kv_dtype
        )
    )


def continuation_layout(
    num_layers: int,
    hidden_size: int,
    num_kv_heads: int,
    head_dim: int,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    *,
    kv_dtype: torch.dtype = torch.bfloat16,
    include_rope_delta: bool = False,
) -> StateLayout:
    """Build the 256-byte-aligned continuation-row `StateLayout` for autoregressive text."""
    regions: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        (name, shape, torch.uint8)
        for name, shape in page_specs(
            num_layers, num_kv_heads, head_dim, page_tokens, kv_dtype=kv_dtype
        )
    ]
    regions.append(("last_hidden", (int(hidden_size),), torch.bfloat16))
    regions.append(("consumed_tokens", (1,), torch.int64))
    if include_rope_delta:
        regions.append(("rope_delta", (1,), torch.int64))
    return StateLayout.from_specs(
        regions,
        rotary_region="rope_delta" if include_rope_delta else None,
    )


@dataclass(frozen=True)
class OmniTextPool(StateStorage):
    """Device-resident continuation rows (`STATE_ROWS`) and paged KV planes (`KV_PAGES`)."""

    pages: dict[str, torch.Tensor]
    reserved_backing: torch.Tensor
    page_tokens: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: torch.dtype

    @classmethod
    def allocate(
        cls,
        layout: StateLayout,
        specs: Any,
        slots: int,
        pages: int,
        device: torch.device | str,
        *,
        page_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        kv_dtype: torch.dtype = torch.bfloat16,
        storage: Any = None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> OmniTextPool:
        if type(pages) is not int or pages <= 0:
            raise ValueError("cache requires positive logical page capacity")
        maximum = pages if storage is None else maximum_pages
        if type(maximum) is not int or maximum < pages:
            raise ValueError("virtual cache extent must cover prepared physical pages")
        spec_list = tuple(specs)
        backing = StateStorage.allocate(
            layout,
            slots,
            device,
            storage=storage,
            maximum_slots=maximum_rows,
            backed_slots=backed_slots,
        )
        regions: dict[str, torch.Tensor] = {}
        for name, shape in spec_list:
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name,
                    (maximum, *shape),
                    torch.uint8,
                    group="KV_PAGES",
                    maximum=maximum,
                    units=pages,
                )
            )
        backing.memory_capacity[1] = pages
        reserved = backing.backing
        if storage is not None:
            from b12x.sequence import tensor_from_pointer as _tensor_from_pointer

            region = next(r for r in storage.dynamic_regions if r.address == backing.backing.data_ptr())
            reserved = _tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=backing.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )
        return cls(
            backing=backing.backing,
            layout=backing.layout,
            memory_capacity=backing.memory_capacity,
            pages=regions,
            reserved_backing=reserved,
            page_tokens=int(page_tokens),
            num_kv_heads=int(num_kv_heads),
            head_dim=int(head_dim),
            kv_dtype=kv_dtype,
        )

    @classmethod
    def for_model(
        cls,
        *,
        num_layers: int,
        hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        slots: int,
        pages: int,
        device: torch.device | str,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        kv_dtype: torch.dtype = torch.bfloat16,
        include_rope_delta: bool = False,
        storage: Any = None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> OmniTextPool:
        layout = continuation_layout(
            num_layers,
            hidden_size,
            num_kv_heads,
            head_dim,
            page_tokens,
            kv_dtype=kv_dtype,
            include_rope_delta=include_rope_delta,
        )
        specs = tuple(page_specs(num_layers, num_kv_heads, head_dim, page_tokens, kv_dtype=kv_dtype))
        return cls.allocate(
            layout,
            specs,
            slots,
            pages,
            device,
            page_tokens=page_tokens,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_dtype=kv_dtype,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )

    def reserved_region(self, name: str) -> torch.Tensor:
        """Expose reserved rows to kernels whose admission checks bound physical rows."""
        region = self.layout.region(name)
        return (
            self.reserved_backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(self.reserved_backing.shape[0], *region.shape)
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.reserved_region("last_hidden")

    @property
    def has_rope_delta(self) -> bool:
        return self.layout.rotary_region == "rope_delta"

    @property
    def rope_delta(self) -> torch.Tensor:
        return self.reserved_region("rope_delta")

    def partial_pages(self) -> tuple[tuple[str, torch.Tensor], ...]:
        return tuple(self.pages.items())

    def attention_caches(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return typed `(k_cache, v_cache)` views of shape `(pages, page_tokens, num_kv_heads, head_dim)`."""
        shape = (-1, self.page_tokens, self.num_kv_heads, self.head_dim)
        return (
            self.pages[f"layer{layer}.key"].view(self.kv_dtype).view(shape),
            self.pages[f"layer{layer}.value"].view(self.kv_dtype).view(shape),
        )

    def clear_for_preparation(self) -> None:
        """Zero backed continuation rows and physical KV pages."""
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        page_count = int(self.memory_capacity[1].item())
        for plane in self.pages.values():
            plane[:page_count].zero_()


@dataclass(frozen=True)
class TextBatchInputs:
    """Contiguous device upload buffers matching Helios's `text_inputs` contract."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    prefill_positions: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device: torch.device | str,
        *,
        capacity: int,
        position_dimensions: int = 0,
    ) -> TextBatchInputs:
        if position_dimensions not in (0, 3):
            raise ValueError(f"position_dimensions must be 0 or 3, got {position_dimensions}")

        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            request_state_rows=zeros((capacity, 8), torch.int64),
            row_slot_ids=zeros(capacity) - 1,
            row_generations=zeros(capacity, torch.int64),
            live_rows=zeros(1),
            query_lengths=zeros(capacity),
            token_ids=zeros(tokens, torch.int64),
            page_tables=zeros((capacity, blocks)) - 1,
            sample_enabled=zeros(capacity),
            prefill_positions=zeros((tokens, 3), torch.int64) if position_dimensions == 3 else None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: tensor
            for name in self.__dataclass_fields__
            if (tensor := getattr(self, name)) is not None
        }


@dataclass(frozen=True)
class TextMetadata:
    """Packed per-forward token, position, and page-table metadata."""

    token_ids: torch.Tensor
    sample_indices: torch.Tensor
    query_start_loc: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    requests: torch.Tensor
    positions: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    live_counts: torch.Tensor
    max_query_tokens: int
    rope_positions: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        rows: int,
        blocks: int,
        device: torch.device | str,
        *,
        samples: int | None = None,
        max_query_tokens: int | None = None,
        position_dimensions: int = 0,
    ) -> TextMetadata:
        query_capacity = (tokens + rows - 1) // rows if max_query_tokens is None else max_query_tokens
        if type(query_capacity) is not int or query_capacity < 1:
            raise ValueError("per-request query capacity must be a positive integer")
        if position_dimensions not in (0, 3):
            raise ValueError(f"position_dimensions must be 0 or 3, got {position_dimensions}")

        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        pages = zeros((rows, blocks)).fill_(-1)
        per_token = pages.expand(tokens, -1) if rows == 1 else zeros((tokens, blocks)).fill_(-1)
        return cls(
            token_ids=zeros(tokens, torch.int64),
            sample_indices=zeros(rows if samples is None else samples, torch.int64),
            query_start_loc=zeros(rows + 1),
            state_rows=zeros(rows, torch.int64),
            starts=zeros(rows, torch.int64),
            lengths=zeros(rows),
            requests=zeros(tokens, torch.int64),
            positions=zeros(tokens, torch.int64).fill_(-1),
            page_table=pages,
            token_page_table=per_token,
            live_counts=zeros(2),
            max_query_tokens=query_capacity,
            rope_positions=zeros((tokens, 3), torch.int64).fill_(-1) if position_dimensions == 3 else None,
        )


def compute_kv_write_slots_and_seqlens(
    metadata: TextMetadata,
    page_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute physical KV cache write slots `(tokens,)` and `cache_seqlens` `(rows,)`."""
    columns = (metadata.positions.clamp_min(0) // page_tokens).clamp(max=metadata.token_page_table.shape[1] - 1)
    token_rows = torch.arange(metadata.positions.numel(), device=metadata.positions.device)
    pages = metadata.token_page_table[token_rows, columns]
    slots = torch.where(
        (metadata.positions >= 0) & (pages >= 0),
        pages.long() * page_tokens + metadata.positions.remainder(page_tokens),
        -1,
    )
    seqlens = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
    return slots, seqlens


class PreparedTextTokenState:
    """Gather packed decode inputs and commit consumed prefill/decode spans on device."""

    def __init__(
        self,
        state: DeviceRequestState,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        live_rows: torch.Tensor,
        *,
        token_capacity: int,
    ) -> None:
        rows = row_slot_ids.numel()
        device = state.generation.device
        if device.type != "cuda" or not 1 <= rows <= state.capacity or token_capacity <= 0:
            raise ValueError("token state requires CUDA storage, valid rows, and positive token capacity")
        for tensor, shape, dtype, name in (
            (row_slot_ids, (rows,), torch.int32, "row_slot_ids"),
            (row_generations, (rows,), torch.int64, "row_generations"),
            (live_rows, (1,), torch.int32, "live_rows"),
        ):
            _check_tensor(tensor, shape, dtype, device, name)
        self.state = state
        self.row_slot_ids = row_slot_ids
        self.row_generations = row_generations
        self.live_rows = live_rows
        self.rows = rows
        self.token_capacity = int(token_capacity)

    def gather(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pending_tokens, positions, active)` for the packed submission rows."""
        r = self.state
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slots = self.row_slot_ids.long()
        safe = slots.clamp(0, r.capacity - 1)
        valid = (row_ids < self.live_rows) & (slots >= 0) & (slots < r.capacity)
        valid = valid & (r.generation[safe] == self.row_generations) & (r.status[safe] == RUNNING)
        pending = torch.where(valid, r.pending_token[safe], -1)
        positions = torch.where(valid, r.consumed_tokens[safe], 0)
        active = valid.to(torch.int32)
        return pending, positions, active

    def consume(self, token_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> None:
        """Advance `consumed_tokens` and clear `pending_token` for valid running slots."""
        r = self.state
        device = r.generation.device
        slot_ids = torch.arange(r.capacity, device=device)
        row_ids = torch.arange(self.rows, device=device)
        live = row_ids < self.live_rows
        matches = live[None, :] & (self.row_slot_ids.long()[None, :] == slot_ids[:, None])
        matches = matches & (self.row_generations[None, :] == r.generation[:, None])
        match_count = matches.sum(dim=1)
        is_running = r.status == RUNNING

        dup_err = is_running & (match_count > 1)
        matched_row = (matches.to(torch.int64) * row_ids[None, :]).amax(dim=1)
        start = cu_seqlens[matched_row].long()
        end = cu_seqlens[matched_row + 1].long()
        length = end - start
        pending = r.pending_token
        safe_start = start.clamp(0, self.token_capacity - 1)
        first = torch.where((start >= 0) & (start < self.token_capacity), token_ids[safe_start], -1)
        valid_span = (start >= 0) & (end <= self.token_capacity) & (end >= start)
        valid_span = valid_span & ((length == 0) | (pending < 0) | ((length == 1) & (first == pending)))

        single_running = is_running & (match_count == 1)
        span_err = single_running & ~valid_span
        commit = single_running & valid_span & (length > 0)

        r.status.copy_(torch.where(dup_err | span_err, ERROR, r.status))
        r.error_code.copy_(
            torch.where(
                dup_err,
                DUPLICATE_SLOT,
                torch.where(span_err, INVALID_CONSUMPTION, r.error_code),
            )
        )
        r.consumed_tokens.copy_(torch.where(commit, r.consumed_tokens + length, r.consumed_tokens))
        r.pending_token.copy_(torch.where(commit, -1, r.pending_token))


class PreparedTextBatch:
    """Single-GPU request validation and packed metadata construction for prefill and decode."""

    def __init__(
        self,
        inputs: TextBatchInputs,
        requests: DeviceRequestState,
        *,
        rows: int,
        tokens: int,
        mode: str,
        pool: OmniTextPool,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        input_vocabulary: int | None = None,
        vision_state: Any = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError("PreparedTextBatch requires mode 'prefill' or 'decode'")
        if mode == "prefill" and rows != 1:
            raise ValueError("PreparedTextBatch prefill supports batch size 1")
        self.inputs = inputs
        self.requests = requests
        self.rows = int(rows)
        self.tokens = int(tokens)
        self.mode = mode
        self.pool = pool
        self.page_tokens = int(page_tokens)
        self.input_vocabulary = requests.vocab_size if input_vocabulary is None else int(input_vocabulary)
        self.vision_state = vision_state
        self.max_query_tokens = (self.tokens + self.rows - 1) // self.rows
        self.token_state = PreparedTextTokenState(
            requests,
            inputs.row_slot_ids[: self.rows],
            inputs.row_generations[: self.rows],
            inputs.live_rows,
            token_capacity=self.tokens,
        )

    def validate(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate live submission rows without host sync and return `(bad_slots, present_slots)`."""
        b = self.inputs
        r = self.requests
        device = r.generation.device
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(r.capacity, device=device)
        block_ids = torch.arange(b.page_tables.shape[1], device=device)

        slots = b.row_slot_ids[: self.rows].long()
        safe = slots.clamp(0, r.capacity - 1)
        submitted = row_ids < b.live_rows
        resident = submitted & (slots >= 0) & (slots < r.capacity)
        resident = resident & (b.row_generations[: self.rows] == r.generation[safe])
        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1

        lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones_like(safe, dtype=torch.int32)
        )
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        position = r.consumed_tokens[safe]
        end = position + lengths_i64
        capacity = self.tokens if self.mode == "prefill" else 1
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= capacity)
        if self.mode == "decode":
            offered = torch.where(resident & (r.status[safe] == RUNNING), nonneg_lengths, 0)
            valid = valid & (offered.sum() <= self.rows)
        valid = valid & (position >= 0) & (end <= b.page_tables.shape[1] * self.page_tokens)

        pages = b.page_tables[safe]
        needed_pages = (end[:, None] + self.page_tokens - 1) // self.page_tokens
        valid = valid & (
            ((pages >= 0) & (pages < self.pool.memory_capacity[1])) | (block_ids >= needed_pages)
        ).all(1)
        state = b.request_state_rows[safe, 0]
        valid = valid & (state > 0) & (state < self.pool.memory_capacity[0])

        pending = r.pending_token[safe]
        if self.mode == "prefill":
            tokens = b.token_ids[: self.tokens]
            offsets = torch.arange(self.tokens, device=device)
            token_invalid = ((tokens < 0) | (tokens >= self.input_vocabulary)) & (offsets < nonneg_lengths[0])
            valid = valid & (pending < 0) & ~token_invalid.any()
            if b.prefill_positions is not None:
                pos3 = b.prefill_positions[: self.tokens]
                pos_invalid = (pos3 < 0).any(dim=1) & (offsets < nonneg_lengths[0])
                valid = valid & ~pos_invalid.any()
            if self.vision_state is not None:
                valid = valid & self.vision_state.validate_prefill(tokens, lengths)
        else:
            valid = valid & (pending >= 0) & (pending < r.vocab_size)

        present = resident & (r.status[safe] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        return bad_slots, present_slots

    def begin(self, bad_slots: torch.Tensor, *, present: torch.Tensor) -> TextMetadata:
        """Apply validation errors and construct packed forward metadata."""
        b = self.inputs
        r = self.requests
        device = r.generation.device
        bad = present & bad_slots
        r.status.copy_(torch.where(bad, ERROR, r.status))
        r.error_code.copy_(torch.where(bad, 32, r.error_code))

        pending_tokens, positions, active_i32 = self.token_state.gather()
        active = active_i32.bool()
        slots = b.row_slot_ids[: self.rows].long().clamp(0, r.capacity - 1)
        raw_lengths = (
            b.query_lengths[: self.rows]
            if self.mode == "prefill"
            else torch.ones((self.rows,), dtype=torch.int32, device=device)
        )
        lengths = torch.where(active, raw_lengths, 0)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        offsets = torch.arange(self.tokens, device=device)
        request = (offsets[:, None] >= ends[None, :]).sum(1).clamp(max=self.rows - 1)
        live = offsets < ends[-1]
        pages = torch.where(active[:, None], b.page_tables[slots], -1)
        within = offsets - starts[request]
        tokens = b.token_ids[: self.tokens] if self.mode == "prefill" else pending_tokens[request]
        token_positions = torch.where(live, positions[request] + within, -1)
        state_rows = torch.where(active, b.request_state_rows[slots, 0], 0)
        rope_positions: torch.Tensor | None = None
        if self.pool.has_rope_delta or b.prefill_positions is not None:
            if self.mode == "prefill" and b.prefill_positions is not None:
                rope_positions = torch.where(live[:, None], b.prefill_positions[: self.tokens], 0)
            else:
                if self.pool.has_rope_delta:
                    delta_buf = torch.empty((self.rows, 1), dtype=torch.int64, device=device)
                    gather_rows(self.pool.rope_delta, state_rows, delta_buf)
                    delta = delta_buf.squeeze(1)
                else:
                    delta = torch.zeros((self.rows,), dtype=torch.int64, device=device)
                rope_1d = torch.where(live, (positions[request] + within + delta[request]).clamp_min(0), 0)
                rope_positions = rope_1d[:, None].expand(self.tokens, 3).contiguous()
        return TextMetadata(
            token_ids=torch.where(live, tokens, 0),
            sample_indices=(ends - 1).clamp(0, self.tokens - 1).to(torch.int64),
            query_start_loc=torch.cat((torch.zeros(1, dtype=torch.int32, device=device), ends)),
            state_rows=state_rows,
            starts=positions,
            lengths=lengths,
            requests=request,
            positions=token_positions,
            page_table=pages,
            token_page_table=pages.expand(self.tokens, -1) if self.rows == 1 else pages[request],
            live_counts=torch.cat((ends[-1:], b.live_rows.clamp(0, self.rows))),
            max_query_tokens=self.max_query_tokens,
            rope_positions=rope_positions,
        )

    def finish(self, metadata: TextMetadata) -> None:
        if self.mode == "prefill" and self.pool.has_rope_delta and metadata.rope_positions is not None:
            device = metadata.starts.device
            old_delta = torch.empty((self.rows, 1), dtype=torch.int64, device=device)
            gather_rows(self.pool.rope_delta, metadata.state_rows, old_delta)
            old_next = metadata.starts + old_delta.squeeze(1)
            offsets = torch.arange(self.tokens, device=device)
            live_mask = (offsets < metadata.lengths[0])[:, None]
            max_rope = torch.where(live_mask, metadata.rope_positions, -1).amax().reshape(1)
            next_pos = torch.maximum(old_next, max_rope + 1)
            new_delta = (next_pos - (metadata.starts + metadata.lengths.to(torch.int64))).unsqueeze(1)
            active = (metadata.lengths > 0) & (metadata.state_rows > 0)
            scatter_rows(
                new_delta,
                metadata.state_rows,
                self.pool.rope_delta,
                active.to(torch.int32),
                memory_capacity=self.pool.memory_capacity,
                allow_zero=False,
            )
        self.token_state.consume(metadata.token_ids, metadata.query_start_loc)


class PreparedPagedKVWriter:
    """Prepared `b12x.attention.paged_kv_write` plan registered on a preparation session."""

    def __init__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slots: torch.Tensor,
        *,
        session: Any,
        name: str,
        caller_owned_placeholders: bool = True,
    ) -> None:
        self.arguments: dict[str, Any] = dict(
            key=key,
            value=value,
            k_cache=key_cache,
            v_cache=value_cache,
            slot_mapping=slots,
            k_scale=None,
            v_scale=None,
        )
        if caller_owned_placeholders:
            self.arguments["dummy_scale"] = torch.empty((1,), dtype=torch.float32, device=key.device)
        self.plan = paged_kv_write.plan(
            paged_kv_write.Caps(
                device=key.device,
                num_kv_heads=key.shape[1],
                head_dim_k=key.shape[2],
                head_dim_v=value.shape[2],
                page_size=key_cache.shape[1],
                kv_dtype=key_cache.dtype,
                caller_owned_placeholders=caller_owned_placeholders,
            )
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(run=lambda: state.run(**self.arguments)),
                ),
            ),
        )

    def functional(
        self,
        *,
        k_cache: Any = _BOUND_OPERAND,
        v_cache: Any = _BOUND_OPERAND,
    ) -> _FunctionalPagedKVWriter:
        operation = _FunctionalPagedKVWriter(self)
        if k_cache is not _BOUND_OPERAND:
            operation.arguments["k_cache"] = k_cache
        if v_cache is not _BOUND_OPERAND:
            operation.arguments["v_cache"] = v_cache
        return operation


class _FunctionalPagedKVWriter:
    def __init__(self, prepared: PreparedPagedKVWriter) -> None:
        self.plan = prepared.plan
        self.arguments = {
            name: value
            for name, value in prepared.arguments.items()
            if name not in ("key", "value", "slot_mapping", "dummy_scale")
        }
        self.caller_owned_placeholders = "dummy_scale" in prepared.arguments

    def __call__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        slots: torch.Tensor,
        *,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> None:
        arguments = dict(self.arguments)
        if k_cache is not None:
            arguments["k_cache"] = k_cache
        if v_cache is not None:
            arguments["v_cache"] = v_cache
        dummy_scale = (
            torch.empty((1,), dtype=torch.float32, device=key.device)
            if self.caller_owned_placeholders
            else None
        )
        paged_kv_write.run(
            self.plan,
            key=key,
            value=value,
            slot_mapping=slots,
            dummy_scale=dummy_scale,
            **arguments,
        )


class PreparedPagedAttention:
    """Prepared `b12x` causal GQA over paged KV caches (`paged_decode` for decode, `paged` for prefill)."""

    def __init__(
        self,
        q: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        pages: torch.Tensor,
        lengths: torch.Tensor,
        cu: torch.Tensor,
        output: torch.Tensor,
        *,
        mode: str,
        session: Any,
        workspace: Any,
        name: str,
        tuning_page_count: int | None = None,
        caller_owned_placeholders: bool = True,
    ) -> None:
        if mode not in ("prefill", "extend", "decode"):
            raise ValueError(f"unsupported paged attention mode {mode!r}")
        if tuning_page_count is None:
            tuning_page_count = min(key.shape[0], value.shape[0])
        if type(tuning_page_count) is not int or not 0 < tuning_page_count <= min(key.shape[0], value.shape[0]):
            raise ValueError("attention tuning requires a positive backed page count within both cache views")
        self.tuning_page_count = tuning_page_count
        self.workspace = workspace
        self.decode = mode == "decode" and paged_decode.supports(
            num_q_heads=q.shape[1],
            num_kv_heads=key.shape[2],
            head_dim_qk=q.shape[2],
            head_dim_vo=value.shape[3],
            page_size=key.shape[1],
            kv_dtype=key.dtype,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            has_sinks=False,
            has_relative_bias=False,
            sink_layout="head",
            tail_pages_per_request=0,
        )
        self.compact_decode: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if not self.decode and mode == "decode":
            self.compact_decode = (q, output, cu)
            q, output = torch.zeros_like(q), torch.zeros_like(output)
            cu = torch.arange(pages.shape[0] + 1, dtype=torch.int32, device=q.device)
        self.arguments: dict[str, Any] = dict(
            q=q,
            k_cache=key,
            v_cache=value,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=cu,
            output=output,
            attention_sink_bias=None,
            k_descale=None,
            v_descale=None,
            relative_attention_bias=None,
        )
        if self.decode:
            self.arguments.update(tail_k_cache=None, tail_v_cache=None)
            self.plan = paged_decode.plan(
                paged_decode.Caps(
                    device=q.device,
                    num_q_heads=q.shape[1],
                    num_kv_heads=key.shape[2],
                    head_dim_qk=q.shape[2],
                    head_dim_vo=value.shape[3],
                    page_size=key.shape[1],
                    max_batch=pages.shape[0],
                    max_q_per_req=1,
                    window_left=-1,
                    has_sinks=False,
                    causal=True,
                    kv_dtype=key.dtype,
                    caller_owned_placeholders=caller_owned_placeholders,
                    has_relative_bias=False,
                    sink_layout="head",
                    tail_pages_per_request=0,
                )
            )
        else:
            self.arguments.update(relative_bias_factors=None, relative_bias_projection=None)
            geometry = dict(
                device=q.device,
                q_dtype=q.dtype,
                kv_dtype=key.dtype,
                num_q_heads=q.shape[1],
                num_kv_heads=key.shape[2],
                head_dim_qk=q.shape[2],
                head_dim_vo=value.shape[3],
                page_size=key.shape[1],
                batch=pages.shape[0],
                max_cache_page_count=pages.shape[1],
                window_left=-1,
            )
            if mode == "decode":
                capacity = paged.decode_graph_capacity(**geometry)
            else:
                capacity = paged.extend_graph_capacity(**geometry, total_q_capacity=q.shape[0])
            caps = paged.Caps(
                device=q.device,
                mode="decode" if mode == "decode" else "extend",
                dtype=q.dtype,
                kv_dtype=key.dtype,
                num_q_heads=q.shape[1],
                num_kv_heads=key.shape[2],
                head_dim_qk=q.shape[2],
                head_dim_vo=value.shape[3],
                page_size=key.shape[1],
                max_total_q=q.shape[0],
                max_batch=pages.shape[0],
                max_page_table_width=pages.shape[1],
                num_cache_pages=key.shape[0],
                max_work_items=capacity.max_work_items,
                max_partial_rows=getattr(capacity, "max_partial_rows", 0),
                use_cuda_graph=True,
                copy_runtime_metadata=not all(
                    t.dtype == torch.int32 and t.is_contiguous() for t in (pages, lengths, cu)
                ),
            )
            invocation = dict(paged.invocation_from_tensors(caps, **self.arguments), window_left=-1)
            self.plan = paged.plan(caps, invocation=invocation)

        def prepared_call(state: Any, arguments: dict[str, Any]) -> PreparedCall:
            from b12x.attention.paged_decode import scratch_specs

            specs = (
                scratch_specs(state.query, state.config, q.device)
                if self.decode
                else state.scratch_plan.scratch_specs()
            )
            scratch = _scratch(specs, workspace)
            kwargs = {"plan": self.plan} if self.decode else {"window_left": -1}
            binding = state.bind(scratch=scratch, **arguments, **kwargs)
            return PreparedCall(
                run=lambda: state.run(binding),
                produce=lambda: state.bind(scratch=scratch, **arguments, **kwargs),
                owners=prime_owners(workspace, scratch, binding),
            )

        def benchmark(state: Any) -> PreparedCall:
            def inputs() -> tuple[dict[str, Any], torch.Tensor]:
                arguments = dict(self.arguments)
                for field in ("q", "page_table", "cache_seqlens", "cu_seqlens_q", "output"):
                    val = arguments[field]
                    arguments[field] = torch.empty_strided(
                        val.shape, val.stride(), dtype=val.dtype, device=val.device
                    )
                arguments["q"].normal_(std=0.2)
                extent = min(max(256, q.shape[0]), pages.shape[1] * key.shape[1])
                pages_per_row = triton.cdiv(extent, key.shape[1])
                page_ids = (
                    torch.arange(pages.shape[0], device=pages.device, dtype=torch.int64)[:, None] * pages_per_row
                    + torch.arange(pages.shape[1], device=pages.device, dtype=torch.int64)
                )
                arguments["page_table"].copy_((page_ids % self.tuning_page_count).to(pages.dtype))
                arguments["cache_seqlens"].fill_(extent)
                arguments["cu_seqlens_q"].copy_(
                    (torch.arange(cu.numel(), device=cu.device, dtype=torch.int64) * q.shape[0] // pages.shape[0]).to(
                        cu.dtype
                    )
                )
                return arguments, arguments["q"].clone()

            operands, seed = benchmark_resource(session, ("omni_paged_attention", name), inputs)
            call = prepared_call(state, operands)

            def produce() -> None:
                operands["q"].copy_(seed)
                call.produce()

            return PreparedCall(
                run=call.run,
                produce=produce,
                owners=(*call.owners, operands, seed),
                output=operands["output"],
            )

        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: prepared_call(state, self.arguments),
                    benchmark_call=benchmark,
                ),
            ),
        )
        register_finalizer(session, self.rebind, workspace=workspace)

    def rebind(self) -> None:
        self.scratch = _scratch(self.plan.scratch_specs(), self.workspace)
        if not self.decode:
            paged.bind(self.plan, scratch=self.scratch, **self.arguments, window_left=-1)

    def functional(
        self,
        *,
        session: Any,
        k_cache: Any = _BOUND_OPERAND,
        v_cache: Any = _BOUND_OPERAND,
        cache_seqlens: Any = _BOUND_OPERAND,
        page_table: Any = _BOUND_OPERAND,
        cu_seqlens_q: Any = _BOUND_OPERAND,
    ) -> _FunctionalPagedAttention:
        operation = _FunctionalPagedAttention(self)
        for name, value in (
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("cache_seqlens", cache_seqlens),
            ("page_table", page_table),
            ("cu_seqlens_q", cu_seqlens_q),
        ):
            if value is not _BOUND_OPERAND:
                operation.arguments[name] = value
        if cu_seqlens_q is None and operation.compact_decode is not None:
            operation.compact_decode = None
        register_finalizer(session, operation.bind)
        if not operation.decode:
            self.workspace.register_preparation_release(operation.release_metadata)
        return operation


class _FunctionalPagedAttention:
    def __init__(self, prepared: PreparedPagedAttention) -> None:
        self.plan = prepared.plan
        self.decode = prepared.decode
        q = prepared.arguments["q"]
        output = prepared.arguments["output"]
        self.kernel_output_shape = tuple(output.shape)
        self.arguments = {
            name: value
            for name, value in prepared.arguments.items()
            if name not in ("q", "output")
        }
        self.compact_decode: torch.Tensor | None = None
        if prepared.compact_decode is not None:
            q, output, cu = prepared.compact_decode
            self.compact_decode = cu
        self.query_shape, self.query_dtype = tuple(q.shape), q.dtype
        self.output_shape, self.output_dtype = tuple(output.shape), output.dtype
        self.scratch_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...] | None = None
        self.metadata_seeds: tuple[torch.Tensor, ...] = ()
        self.chunk_pages_lut: torch.Tensor | None = None
        self.live_metadata = False

    def bind(self) -> None:
        self.scratch_layout = tuple((tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs())
        if not self.decode:
            metadata = paged.replay_metadata(self.plan)
            self.metadata_seeds = metadata.tensors
            self.chunk_pages_lut = metadata.chunk_pages_lut
            self.live_metadata = metadata.live

    def release_metadata(self) -> None:
        copied_seeds: list[torch.Tensor] = []
        for value in self.metadata_seeds:
            copied = persistent_copy(value)
            if not copied.is_floating_point() and not copied.is_complex() and copied.numel() > 0:
                record_numeric_tensor(copied)
            copied_seeds.append(copied)
        self.metadata_seeds = tuple(copied_seeds)
        if self.chunk_pages_lut is not None:
            copied_lut = persistent_copy(self.chunk_pages_lut)
            if not copied_lut.is_floating_point() and not copied_lut.is_complex() and copied_lut.numel() > 0:
                record_numeric_tensor(copied_lut)
            self.chunk_pages_lut = copied_lut
        paged.release_replay_metadata(self.plan)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        result: list[torch.Tensor] = [
            t for t in self.metadata_seeds if not t.is_floating_point() and not t.is_complex()
        ]
        if (
            self.chunk_pages_lut is not None
            and not self.chunk_pages_lut.is_floating_point()
            and not self.chunk_pages_lut.is_complex()
        ):
            result.append(self.chunk_pages_lut)
        return tuple(result)

    def __call__(
        self,
        q: torch.Tensor,
        *,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        cache_seqlens: torch.Tensor | None = None,
        page_table: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.scratch_layout is None:
            raise RuntimeError("functional paged attention requires finalized preparation")
        if tuple(q.shape) != self.query_shape or q.dtype != self.query_dtype:
            raise ValueError("functional paged attention query differs from prepared geometry")
        a = self.arguments
        key = a["k_cache"] if k_cache is None else k_cache
        value = a["v_cache"] if v_cache is None else v_cache
        lengths = a["cache_seqlens"] if cache_seqlens is None else cache_seqlens
        pages = a["page_table"] if page_table is None else page_table
        cu = a["cu_seqlens_q"] if cu_seqlens_q is None else cu_seqlens_q
        if key is None or value is None or lengths is None or pages is None or cu is None:
            raise ValueError("functional paged attention requires cache tensors and metadata at invocation")

        output = torch.zeros(self.kernel_output_shape, dtype=self.output_dtype, device=q.device)
        scratch = [torch.empty(shape, dtype=dtype, device=q.device) for shape, dtype in self.scratch_layout]

        orig_cu = cu
        if self.compact_decode is not None:
            indices = orig_cu[:-1].long().clamp(0, q.shape[0] - 1)
            active = orig_cu[1:] > orig_cu[:-1]
            q = torch.where(active[:, None, None], q[indices], 0)
            cu = a["cu_seqlens_q"]

        arguments: dict[str, Any] = dict(
            q=q,
            k_cache=key,
            v_cache=value,
            page_table=pages,
            cache_seqlens=lengths,
            cu_seqlens_q=cu,
            attention_sink_bias=None,
            output=output,
            scratch=scratch,
            k_descale=None,
            v_descale=None,
            relative_attention_bias=None,
        )
        if self.decode:
            arguments.update(tail_k_cache=None, tail_v_cache=None)
            paged_decode.run(paged_decode.bind(self.plan, **arguments))
        else:
            arguments.update(relative_bias_factors=None, relative_bias_projection=None)
            if self.metadata_seeds:
                live_metadata = (
                    tuple(val.clone() for val in self.metadata_seeds)
                    if self.live_metadata
                    else self.metadata_seeds
                )
                arguments["replay_metadata"] = paged.ReplayMetadata(live_metadata, self.chunk_pages_lut)
            paged.run(binding=paged.bind(self.plan, **arguments, window_left=-1), plan=self.plan)

        if self.compact_decode is not None:
            positions = torch.arange(self.output_shape[0], device=output.device)
            requests = (positions[:, None] >= orig_cu[None, 1:]).sum(1).clamp_max(orig_cu.numel() - 2)
            return torch.where((positions < orig_cu[-1])[:, None, None], output[requests], 0)
        return output


class PreparedTextGeneration:
    """Single-GPU `PREFILL` or `DECODE` graph callable with hidden save and stochastic sampling."""

    def __init__(
        self,
        decoder: Any,
        batch: PreparedTextBatch,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        session: Any,
    ) -> None:
        self.decoder = decoder
        self.batch = batch
        b = batch.inputs
        rows = batch.rows
        device = b.frame_index.device if hasattr(b, "frame_index") else frame.device
        dummy_logits = torch.empty((rows, batch.requests.vocab_size), dtype=torch.bfloat16, device=device)
        self.sampling = PreparedSampling(
            dummy_logits,
            batch.requests,
            b.row_slot_ids[:rows],
            b.row_generations[:rows],
            b.live_rows,
            completion,
            frame,
            sequence,
            sample_enabled=b.sample_enabled[:rows],
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        del dummy_logits

    def __call__(self) -> None:
        bad_slots, present = self.batch.validate()
        metadata = self.batch.begin(bad_slots, present=present)
        hidden, logits = self.decoder(metadata)
        save_hidden(
            hidden,
            self.decoder.pool.last_hidden,
            metadata.state_rows,
            metadata.lengths > 0,
        )
        self.batch.finish(metadata)
        self.sampling.run(logits)


def _write_maintenance_completion(
    *,
    records: torch.Tensor,
    frame: torch.Tensor,
    sequence: torch.Tensor,
    slots_in: torch.Tensor,
    epochs_in: torch.Tensor,
    count_in: torch.Tensor,
    errors: torch.Tensor,
    requests: DeviceRequestState,
    capacity: int,
) -> None:
    """Write Helios 17-field completion records after `INIT`, `RESTORE`, or `SNAPSHOT`."""
    device = records.device
    num_slots = requests.capacity
    record_fields = records.shape[2]
    row_ids = torch.arange(num_slots, device=device)
    slot_ids = torch.arange(num_slots, device=device)

    count = count_in[0]
    matches = (row_ids[None, :] < capacity) & (row_ids[None, :] < count) & (slots_in[None, :].long() == slot_ids[:, None])
    active = matches.any(dim=1)
    matched_row = torch.where(matches, row_ids[None, :], num_slots).amin(dim=1).clamp(0, num_slots - 1)

    epoch = torch.where(active, epochs_in[matched_row], 0)
    err = torch.where(active, errors[matched_row], 0)
    same_epoch = epoch == requests.generation
    consumed = torch.where(active & same_epoch, requests.consumed_tokens, 0)
    generated = torch.where(active & same_epoch, requests.generated_tokens, 0)
    status = torch.where(active & same_epoch, requests.status, 0)
    code = torch.where(active & same_epoch, requests.error_code, 0)

    has_err = active & (err != 0)
    status = torch.where(has_err, ERROR, status)
    code = torch.where(has_err, 64 + err, code)
    consumed = torch.where(has_err, 0, consumed)
    generated = torch.where(has_err, 0, generated)

    seq_val = torch.where(active, sequence[0].expand(num_slots), 0)
    zeros = torch.zeros((num_slots,), dtype=torch.int64, device=device)
    neg_ones = torch.full((num_slots,), -1, dtype=torch.int64, device=device)
    ones = torch.ones((num_slots,), dtype=torch.int64, device=device)
    draft_consumed = torch.where(active, (consumed - 1).clamp_min(0), 0)

    head = torch.stack(
        (
            epoch.to(torch.int64),
            seq_val.to(torch.int64),
            consumed.to(torch.int64),
            generated.to(torch.int64),
            neg_ones,
            status.to(torch.int64),
            code.to(torch.int64),
            zeros,
            zeros,
            zeros,
            zeros,
            zeros,
            neg_ones,
            draft_consumed.to(torch.int64),
            zeros,
            ones,
        ),
        dim=-1,
    )
    tail = torch.full((num_slots, record_fields - VECTOR_TOKENS_FIELD), -1, dtype=torch.int64, device=device)
    frame_rows = torch.cat((head, tail), dim=-1)
    records.index_copy_(0, frame.to(torch.long).reshape(1), frame_rows.unsqueeze(0))


class PreparedTextMaintenance:
    """Single-GPU `INIT`, `RESTORE`, or `SNAPSHOT` graph callable over `OmniTextPool`."""

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: OmniTextPool,
        commands: StateCommands,
        inputs: TextBatchInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        capacity: int,
        admission_buffers: AdmissionBuffers | None = None,
    ) -> None:
        if mode not in ("init", "restore", "snapshot") or capacity not in BATCH_CAPACITIES or capacity > requests.capacity:
            raise ValueError("maintenance requires a supported mode and batch capacity within request slots")
        self.mode = mode
        self.requests = requests
        self.pool = pool
        self.commands = commands
        self.inputs = inputs
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.capacity = int(capacity)
        self.slots = requests.capacity
        self.snapshot = mode == "snapshot"

        if self.snapshot:
            self.slots_in = inputs.row_slot_ids
            self.epochs_in = inputs.row_generations
            self.count_in = inputs.live_rows
            self.admission: PreparedAdmission | None = None
        else:
            if admission_buffers is None:
                raise ValueError("init and restore require admission_buffers")
            self.slots_in = admission_buffers.admission_slots
            self.epochs_in = admission_buffers.admission_generations
            self.count_in = admission_buffers.admission_count
            self.admission = PreparedAdmission(
                requests,
                admission_buffers,
                completion,
                frame,
                sequence,
                capacity=self.capacity,
            )
            self.admission.prepare()
            self.admission.functional()

        self.transfer = PreparedStateTransfer(
            pool,
            commands,
            inputs.page_tables,
            pages=pool.partial_pages(),
            page_tokens=pool.page_tokens,
            state_rows=inputs.request_state_rows,
            requests=requests,
        )
        self.transfer.prepare()
        self.history = PreparedRequestHistory(pool, requests, commands, snapshot=self.snapshot)

    def __call__(self) -> None:
        c = self.commands
        r = self.requests
        device = r.generation.device
        self.transfer.validate()
        admission_errors = (
            self.admission.validate()
            if self.admission is not None
            else torch.zeros(self.slots, dtype=torch.int32, device=device)
        )

        row_ids = torch.arange(self.slots, device=device)
        count = self.count_in[0]
        state_count = c.num_ops[0]
        source = c.source_slots
        destination = c.destination_slots
        operation = c.operation
        slot = self.slots_in.long()
        epoch = self.epochs_in
        present = (row_ids < count) | (row_ids < state_count)
        valid_slot = (slot >= 0) & (slot < self.slots)
        safe_slot = slot.clamp(0, self.slots - 1)
        valid = (count >= 0) & (count <= self.capacity) & (count == state_count) & valid_slot & (epoch > 0)
        state = self.inputs.request_state_rows[safe_slot, 0]
        valid = valid & (state > 0) & (c.request_slots == slot)

        if self.snapshot:
            valid = valid & (operation == 0) & (source == state) & (destination > 0) & (destination != source)
            valid = valid & (epoch == r.generation[safe_slot])
            status = r.status[safe_slot]
            valid = valid & ((status == RUNNING) | (status == 2))
            duplicates = ((row_ids[None, :] < count) & (slot[None, :] == slot[:, None])).sum(dim=1)
            valid = valid & (duplicates == 1)
        else:
            expected_op = 1 if self.mode == "init" else 0
            valid = valid & (destination == state) & (operation == expected_op)
            if self.mode == "init":
                valid = valid & (source == -1)
            else:
                valid = valid & (source > 0) & (source != destination)
            valid = valid & (admission_errors == 0)

        bad = (c.errors != 0) | (present & ~valid)
        error = torch.where(bad, 8, 0).to(torch.int32)
        c.errors.copy_(error)

        if self.snapshot:
            self.history()
            self.transfer.apply()
        else:
            self.transfer.apply()
            self.history()
            assert self.admission is not None
            self.admission.apply(error << 8)

        _write_maintenance_completion(
            records=self.completion.records,
            frame=self.frame,
            sequence=self.sequence,
            slots_in=self.slots_in,
            epochs_in=self.epochs_in,
            count_in=self.count_in,
            errors=c.errors,
            requests=r,
            capacity=self.capacity,
        )


class PreparedTextResume:
    """Single-GPU `RESUME` graph callable sampling from cached `last_hidden` without consuming a token."""

    def __init__(
        self,
        lm_head: Callable[[torch.Tensor], torch.Tensor],
        requests: DeviceRequestState,
        pool: OmniTextPool,
        inputs: TextBatchInputs,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        rows: int,
        session: Any,
    ) -> None:
        if not 1 <= rows <= requests.capacity:
            raise ValueError("resume rows must lie within request capacity")
        self.lm_head = lm_head
        self.requests = requests
        self.pool = pool
        self.slots = inputs.row_slot_ids[:rows]
        self.epochs = inputs.row_generations[:rows]
        self.count = inputs.live_rows
        self.state_rows = inputs.request_state_rows
        self.rows = int(rows)
        self.capacity = requests.capacity
        self.hidden_size = int(pool.last_hidden.shape[1])

        device = pool.backing.device
        dummy_logits = torch.empty((self.rows, requests.vocab_size), dtype=torch.bfloat16, device=device)
        self.sampling = PreparedSampling(
            dummy_logits,
            requests,
            self.slots,
            self.epochs,
            self.count,
            completion,
            frame,
            sequence,
        )
        self.sampling.prepare()
        self.sampling.functional(session=session)
        del dummy_logits

    def __call__(self) -> None:
        r = self.requests
        device = r.generation.device
        slots = self.slots.long()
        row_ids = torch.arange(self.rows, device=device)
        slot_ids = torch.arange(self.capacity, device=device)
        safe = slots.clamp(0, self.capacity - 1)

        present = (row_ids < self.count) & (slots >= 0) & (slots < self.capacity)
        present = present & (self.epochs == r.generation[safe]) & (r.status[safe] == RUNNING)
        duplicate = ((slots[:, None] == slots[None, :]) & present[:, None] & present[None, :]).sum(1) > 1
        valid = (self.count <= self.rows) & ~duplicate
        valid = valid & (r.consumed_tokens[safe] > 0) & (r.pending_token[safe] < 0)

        slot_rows = slot_ids[:, None] == slots[None, :]
        bad = (slot_rows & (present & ~valid)[None, :]).any(1)
        r.status.copy_(torch.where(bad, ERROR, r.status))
        r.error_code.copy_(torch.where(bad, 33, r.error_code))

        active = (row_ids < self.count) & (self.slots >= 0) & (self.slots < self.capacity)
        active = active & (self.epochs == r.generation[safe]) & (r.status[safe] == RUNNING)
        hidden = torch.empty((self.rows, self.hidden_size), dtype=torch.bfloat16, device=device)
        gather_rows(self.pool.last_hidden, self.state_rows[safe, 0], hidden)
        hidden.masked_fill_(~active[:, None], 0)
        logits = self.lm_head(hidden).to(torch.bfloat16).contiguous()
        self.sampling.run(logits)
