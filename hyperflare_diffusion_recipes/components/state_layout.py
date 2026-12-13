# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Flat `STATE_ROWS` byte-row layout and arena views for diffusion request slots.

Each diffusion request slot occupies one fixed-stride row in a `uint8[rows,
row_bytes]` device arena compatible with Flare's `Capacity::STATE_ROWS` and
`ignition.components.state.StateLayout`. Every region starts on a 256-byte
boundary and slot `0` is reserved as the immutable null slot.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

from hyperflare_diffusion_recipes.parameters import STATE_ROW_ALIGNMENT, align_up


@dataclass(frozen=True)
class DiffusionStateRegion:
    """One 256-byte-aligned typed region within a diffusion `STATE_ROWS` row."""

    name: str
    offset: int
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True)
class DiffusionStateLayout:
    """Fixed-stride byte layout for conditioning, latents, and step buffers per slot."""

    regions: tuple[DiffusionStateRegion, ...]
    row_bytes: int

    @classmethod
    def from_specs(
        cls,
        specifications: Sequence[tuple[str, tuple[int, ...], torch.dtype]],
    ) -> DiffusionStateLayout:
        """Pack named `(name, shape, dtype)` specifications with 256-byte alignment."""
        regions: list[DiffusionStateRegion] = []
        seen: set[str] = set()
        offset = 0
        for name, shape, dtype in specifications:
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError("diffusion state region names must be non-empty and unique")
            shape = tuple(shape)
            if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
                raise ValueError(f"region {name!r} extents must be positive integers, got {shape!r}")
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"region {name!r} requires a torch.dtype")
            offset = align_up(offset, STATE_ROW_ALIGNMENT)
            region = DiffusionStateRegion(name=name, offset=offset, shape=shape, dtype=dtype)
            regions.append(region)
            seen.add(name)
            offset += region.nbytes
        if not regions:
            raise ValueError("diffusion state layout requires at least one region")
        return cls(regions=tuple(regions), row_bytes=align_up(offset, STATE_ROW_ALIGNMENT))

    @classmethod
    def from_diffusion_specs(
        cls,
        *,
        prompt_shape: tuple[int, ...],
        latent_shape: tuple[int, ...],
        prompt_dtype: torch.dtype = torch.bfloat16,
        latent_dtype: torch.dtype = torch.float32,
        extra_regions: Sequence[tuple[str, tuple[int, ...], torch.dtype]] = (),
    ) -> DiffusionStateLayout:
        """Build the standard diffusion slot layout for conditioning, latents, and step state."""
        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
            ("prompt_embeds", tuple(prompt_shape), prompt_dtype),
            ("text_length", (1,), torch.int32),
            ("latents", tuple(latent_shape), latent_dtype),
            ("step_index", (1,), torch.int32),
            ("seed", (1,), torch.int64),
        ]
        specs.extend(extra_regions)
        return cls.from_specs(specs)

    def region(self, name: str) -> DiffusionStateRegion:
        """Look up a region by name."""
        for item in self.regions:
            if item.name == name:
                return item
        raise KeyError(name)

    def to_ignition_layout(self):
        """Construct an identical `ignition.components.state.StateLayout` for core export."""
        from ignition.components.state import StateLayout

        return StateLayout.from_specs(
            [(r.name, r.shape, r.dtype) for r in self.regions]
        )


@dataclass(frozen=True)
class DiffusionStateArena:
    """Typed zero-copy views and slot packers over a `uint8[slots, row_bytes]` buffer."""

    backing: torch.Tensor
    layout: DiffusionStateLayout
    memory_capacity: torch.Tensor

    def __post_init__(self) -> None:
        if self.backing.ndim != 2 or self.backing.dtype != torch.uint8:
            raise ValueError(
                f"backing must be a 2-D uint8 tensor, got shape={tuple(self.backing.shape)} dtype={self.backing.dtype}"
            )
        if self.backing.shape[0] < 2:
            raise ValueError("diffusion state arena requires at least null slot 0 and one live slot")
        if self.backing.shape[1] != self.layout.row_bytes:
            raise ValueError(
                f"backing row stride {self.backing.shape[1]} does not match layout row_bytes {self.layout.row_bytes}"
            )

    @property
    def slots(self) -> int:
        return int(self.backing.shape[0])

    @classmethod
    def allocate(
        cls,
        layout: DiffusionStateLayout,
        slots: int,
        device: torch.device | str,
        *,
        storage: Any = None,
        maximum_slots: int | None = None,
        backed_slots: int | None = None,
    ) -> DiffusionStateArena:
        """Allocate a `STATE_ROWS`-compatible `uint8[slots, row_bytes]` arena."""
        if type(slots) is not int or slots < 2:
            raise ValueError("diffusion state arena requires at least two slots (null slot 0 plus live slots)")
        backed = slots if backed_slots is None else backed_slots
        if type(backed) is not int or not 2 <= backed <= slots or (backed != slots and storage is None):
            raise ValueError("partial state backing requires dynamic storage and 2..slots backed rows")
        if maximum_slots is None and storage is not None:
            maximum_slots = torch.cuda.mem_get_info(device)[1] // layout.row_bytes
        if maximum_slots is not None and (type(maximum_slots) is not int or maximum_slots < slots):
            raise ValueError("maximum_slots must cover all prepared slots")

        if storage is None:
            backing = torch.zeros((slots, layout.row_bytes), dtype=torch.uint8, device=device)
        else:
            backing = storage.device_allocate(
                "continuations",
                (slots, layout.row_bytes),
                torch.uint8,
                group="STATE_ROWS",
                maximum=maximum_slots,
                units=backed,
            )
        capacity = torch.tensor([backed, 0], dtype=torch.int64, device=device)
        return cls(backing=backing, layout=layout, memory_capacity=capacity)

    def region(self, name: str) -> torch.Tensor:
        """Return a zero-copy typed view of shape `(slots, *region.shape)` for `name`."""
        reg = self.layout.region(name)
        raw = self.backing[:, reg.offset : reg.offset + reg.nbytes]
        return raw.view(reg.dtype).view(self.backing.shape[0], *reg.shape)

    def slot_view(self, slot: int, name: str) -> torch.Tensor:
        """Return a zero-copy typed view of region `name` within one slot row."""
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise IndexError(f"slot {slot} out of bounds for {self.slots} slots")
        return self.region(name)[slot]

    def pack_slot(
        self,
        slot: int,
        values: Mapping[str, torch.Tensor | int],
        *,
        allow_zero: bool = False,
    ) -> None:
        """Copy named tensors or integer scalars into `slot` without allocating a new arena."""
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise IndexError(f"slot {slot} out of bounds for {self.slots} slots")
        if slot == 0 and not allow_zero:
            raise ValueError("slot 0 is the reserved null slot; pass allow_zero=True to write it explicitly")
        for name, value in values.items():
            target = self.slot_view(slot, name)
            if isinstance(value, int):
                if target.numel() != 1:
                    raise ValueError(f"cannot assign scalar int to non-scalar region {name!r} of shape {tuple(target.shape)}")
                target.fill_(value)
            else:
                if tuple(value.shape) != tuple(target.shape):
                    raise ValueError(
                        f"region {name!r} expects shape {tuple(target.shape)}, got {tuple(value.shape)}"
                    )
                target.copy_(value.to(device=target.device, dtype=target.dtype))

    def unpack_slot(self, slot: int) -> dict[str, torch.Tensor]:
        """Return zero-copy typed views of all regions stored in `slot`."""
        if type(slot) is not int or not 0 <= slot < self.slots:
            raise IndexError(f"slot {slot} out of bounds for {self.slots} slots")
        return {reg.name: self.slot_view(slot, reg.name) for reg in self.layout.regions}

    def pack_row_bytes(self, values: Mapping[str, torch.Tensor | int], *, device: torch.device | str | None = None) -> torch.Tensor:
        """Pack a complete mapping of region values into one flat `uint8[row_bytes]` vector."""
        target_device = self.backing.device if device is None else torch.device(device)
        row = torch.zeros((self.layout.row_bytes,), dtype=torch.uint8, device=target_device)
        for reg in self.layout.regions:
            if reg.name not in values:
                continue
            value = values[reg.name]
            view = row[reg.offset : reg.offset + reg.nbytes].view(reg.dtype).view(*reg.shape)
            if isinstance(value, int):
                if view.numel() != 1:
                    raise ValueError(f"cannot assign scalar int to non-scalar region {reg.name!r}")
                view.fill_(value)
            else:
                if tuple(value.shape) != reg.shape:
                    raise ValueError(f"region {reg.name!r} expects shape {reg.shape}, got {tuple(value.shape)}")
                view.copy_(value.to(device=target_device, dtype=reg.dtype))
        return row

    def unpack_row_bytes(self, row: torch.Tensor) -> dict[str, torch.Tensor]:
        """Unpack a flat `uint8[row_bytes]` or `uint8[B, row_bytes]` buffer into typed views."""
        if row.dtype != torch.uint8 or row.shape[-1] != self.layout.row_bytes or row.ndim not in (1, 2):
            raise ValueError(
                f"expected uint8 tensor of shape ({self.layout.row_bytes},) or (B, {self.layout.row_bytes}), "
                f"got {tuple(row.shape)} {row.dtype}"
            )
        if row.ndim == 1:
            return {
                reg.name: row[reg.offset : reg.offset + reg.nbytes].view(reg.dtype).view(*reg.shape)
                for reg in self.layout.regions
            }
        batch = row.shape[0]
        return {
            reg.name: row[:, reg.offset : reg.offset + reg.nbytes].view(reg.dtype).view(batch, *reg.shape)
            for reg in self.layout.regions
        }

    def gather_region(self, name: str, rows: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
        """Gather selected slot rows for region `name` into `destination`."""
        source = self.region(name)
        if source.is_cuda:
            from ignition.components.state import gather_rows

            return gather_rows(source, rows, destination)
        idx = rows.to(device=source.device, dtype=torch.int64)
        # Smaller patch profiles occupy a prefix of each maximum-size latent row.
        torch.index_select(source[:, : destination.shape[1]], 0, idx, out=destination)
        return destination

    def scatter_region(
        self,
        name: str,
        source: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
        *,
        allow_zero: bool = False,
    ) -> None:
        """Scatter active rows into region `name`, preserving inactive rows and null slot 0."""
        destination = self.region(name)
        if destination.is_cuda:
            from ignition.components.state import scatter_rows

            scatter_rows(
                source,
                rows,
                destination,
                active,
                memory_capacity=self.memory_capacity,
                allow_zero=allow_zero,
            )
            return
        limit = int(self.memory_capacity[0].item())
        idx = rows.to(device=destination.device, dtype=torch.int64)
        in_bounds = (idx >= 0) if allow_zero else (idx > 0)
        mask = active.to(device=destination.device).bool() & in_bounds & (idx < limit)
        if mask.any():
            values = source.to(device=destination.device, dtype=destination.dtype)
            destination[idx[mask], : values.shape[1]] = values[mask]
