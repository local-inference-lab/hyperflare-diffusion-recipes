# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, CUDA-graph-safe Philox 4x32-10 Gaussian noise generation.

Captured graphs replayed directly by Helios cannot rely on PyTorch's
`torch.Generator` state because raw CUDA graph replay bypasses PyTorch's
per-replay RNG offset bookkeeping. This module implements the counter-based
Philox 4x32-10 bijection and Box-Muller transform purely with stateless tensor
operations keyed by explicit `uint64` seeds, subsequences, and offsets.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Standard Random123 Philox 4x32-10 multipliers and Weyl key increments.
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10

_M0_LO = PHILOX_M0 & 0xFFFF
_M0_HI = PHILOX_M0 >> 16
_M1_LO = PHILOX_M1 & 0xFFFF
_M1_HI = PHILOX_M1 >> 16
_MASK32 = 0xFFFFFFFF
_INV_2_24 = 1.0 / 16777216.0
_TWO_PI = 2.0 * math.pi


def _mulhilo32(x: torch.Tensor, mult_lo: int, mult_hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unsigned 32x32 -> `(hi, lo)` in signed `int64` without overflow.

    `x` holds non-negative integers in `[0, 2^32 - 1]`. Splitting the 32-bit
    constant into 16-bit halves keeps every intermediate strictly below `2^49`.
    """
    p_lo = x * mult_lo
    p_hi = x * mult_hi
    combined = p_lo + ((p_hi & 0xFFFF) << 16)
    lo = combined & _MASK32
    hi = ((p_hi >> 16) + (combined >> 32)) & _MASK32
    return hi, lo


def philox4x32_10_uint32(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 10 rounds of Philox 4x32 over `int64` tensors holding uint32 words.

    All inputs must be `torch.int64` tensors with values in `[0, 2^32 - 1]`,
    broadcastable to a common shape. Returns four `torch.int64` tensors whose
    entries match the Random123 Philox 4x32-10 reference bit-for-bit.
    """
    x0 = c0 & _MASK32
    x1 = c1 & _MASK32
    x2 = c2 & _MASK32
    x3 = c3 & _MASK32
    key0 = k0 & _MASK32
    key1 = k1 & _MASK32

    for _ in range(PHILOX_ROUNDS):
        hi0, lo0 = _mulhilo32(x0, _M0_LO, _M0_HI)
        hi1, lo1 = _mulhilo32(x2, _M1_LO, _M1_HI)
        x0 = hi1 ^ x1 ^ key0
        x1 = lo1
        x2 = hi0 ^ x3 ^ key1
        x3 = lo0
        key0 = (key0 + PHILOX_W0) & _MASK32
        key1 = (key1 + PHILOX_W1) & _MASK32

    return x0, x1, x2, x3


def unpack_uint64_words(value: int | torch.Tensor, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a 64-bit integer or `int64`/`uint64` tensor into `(lo32, hi32)` `int64` words.

    Viewing each value as two little-endian `int32` words avoids host
    synchronization and handles unsigned 64-bit patterns with bit 63 set.
    """
    if isinstance(value, int):
        if not 0 <= value < (1 << 64):
            raise ValueError(f"64-bit Philox parameter must be in [0, 2^64), got {value}")
        lo = torch.full((1,), value & _MASK32, dtype=torch.int64, device=device)
        hi = torch.full((1,), (value >> 32) & _MASK32, dtype=torch.int64, device=device)
        return lo, hi
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected int or torch.Tensor, got {type(value).__name__}")
    if value.dtype == torch.int32:
        flat = value.to(device=device, dtype=torch.int64).reshape(-1)
        return flat & _MASK32, torch.zeros_like(flat)
    if value.dtype not in (torch.int64, torch.uint64):
        raise TypeError(f"expected int32, int64, or uint64 tensor, got {value.dtype}")
    # The dtype view needs a unit final stride even for a single strided seed.
    words = value.to(device=device).reshape(-1).unsqueeze(-1).view(torch.int32)
    lo = words[:, 0].to(torch.int64) & _MASK32
    hi = words[:, 1].to(torch.int64) & _MASK32
    return lo, hi


def _box_muller_pair(u_a: torch.Tensor, u_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform two uint32 word tensors into two independent `N(0, 1)` FP32 tensors.

    Uses the top 24 bits of each 32-bit word so every numerator is exact in
    IEEE 754 float32: `u1` lies in `[2^-24, 1.0]` (never `0.0`, preventing
    `log(0)`) and `u2` lies in `[0, 1 - 2^-24]`.
    """
    u1 = ((u_a >> 8).to(torch.float32) + 1.0) * _INV_2_24
    u2 = (u_b >> 8).to(torch.float32) * _INV_2_24
    radius = torch.sqrt(-2.0 * torch.log(u1))
    angle = _TWO_PI * u2
    return radius * torch.cos(angle), radius * torch.sin(angle)


def philox_normal(
    shape: tuple[int, ...],
    seed: int | torch.Tensor,
    *,
    subsequence: int | torch.Tensor = 0,
    offset: int | torch.Tensor = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Generate deterministic `N(0, 1)` Gaussian noise without `torch.Generator` state.

    When `seed` is a 1-D tensor of length `B == shape[0]` with `len(shape) >= 2`,
    each batch row draws an independent stream keyed by `seed[b]` using identical
    per-element counters `(block_index, offset, subsequence)`. Scalar seeds apply
    one stream across the entire tensor.
    """
    shape = tuple(shape)
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError(f"shape must contain positive integers, got {shape!r}")
    if device is None:
        device = seed.device if isinstance(seed, torch.Tensor) else torch.device("cpu")
    else:
        device = torch.device(device)

    k0, k1 = unpack_uint64_words(seed, device=device)
    batch_keyed = isinstance(seed, torch.Tensor) and seed.ndim == 1 and seed.numel() > 1
    if batch_keyed:
        if len(shape) < 2 or seed.numel() != shape[0]:
            raise ValueError(
                f"batched seed of length {seed.numel()} requires shape[0] == {seed.numel()} with ndim >= 2, got {shape}"
            )
        batch_size = shape[0]
        elems_per_row = math.prod(shape[1:])
    else:
        if k0.numel() != 1:
            raise ValueError(f"expected scalar or single-element seed, got shape {tuple(seed.shape)}")
        batch_size = 1
        elems_per_row = math.prod(shape)

    num_blocks = (elems_per_row + 3) // 4
    block_indices = torch.arange(num_blocks, dtype=torch.int64, device=device)
    off_lo, off_hi = unpack_uint64_words(offset, device=device)
    sub_lo, sub_hi = unpack_uint64_words(subsequence, device=device)

    # Counter words: (c0, c1) = 64-bit (block_index + offset), (c2, c3) = 64-bit subsequence.
    c0_full = block_indices.unsqueeze(0) + off_lo.reshape(-1, 1)
    carry = c0_full >> 32
    c0 = c0_full & _MASK32
    c1 = (off_hi.reshape(-1, 1) + carry) & _MASK32
    c2 = sub_lo.reshape(-1, 1).expand(batch_size, num_blocks)
    c3 = sub_hi.reshape(-1, 1).expand(batch_size, num_blocks)

    r0, r1, r2, r3 = philox4x32_10_uint32(
        c0.expand(batch_size, num_blocks),
        c1.expand(batch_size, num_blocks),
        c2,
        c3,
        k0.reshape(batch_size, 1),
        k1.reshape(batch_size, 1),
    )

    z0, z1 = _box_muller_pair(r0, r1)
    z2, z3 = _box_muller_pair(r2, r3)
    stacked = torch.stack((z0, z1, z2, z3), dim=-1).reshape(batch_size, num_blocks * 4)
    trimmed = stacked[:, :elems_per_row].reshape(shape)
    return trimmed.to(dtype=dtype)


class PhiloxGaussianNoise(nn.Module):
    """Fixed-shape CUDA-graph-safe Gaussian noise generator using Philox 4x32-10.

    Precomputes block counter indices as a non-persistent device buffer so
    captured CUDA graphs allocate zero counter tensors during replay.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        batched_seed: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        shape = tuple(shape)
        if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"shape must contain positive integers, got {shape!r}")
        if batched_seed and len(shape) < 2:
            raise ValueError("batched_seed requires shape with ndim >= 2")
        self.shape = shape
        self.batched_seed = batched_seed
        self.dtype = dtype
        self.batch_size = shape[0] if batched_seed else 1
        self.elems_per_row = math.prod(shape[1:]) if batched_seed else math.prod(shape)
        self.num_blocks = (self.elems_per_row + 3) // 4
        self.register_buffer(
            "block_indices",
            torch.arange(self.num_blocks, dtype=torch.int64).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "zero_word",
            torch.zeros((1,), dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        seed: torch.Tensor,
        *,
        subsequence: int | torch.Tensor = 0,
        offset: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        device = self.block_indices.device
        k0, k1 = unpack_uint64_words(seed, device=device)
        if k0.numel() != self.batch_size:
            raise ValueError(f"expected {self.batch_size} seed element(s), got {k0.numel()}")
        if isinstance(offset, int) and offset == 0:
            off_lo = off_hi = self.zero_word
        else:
            off_lo, off_hi = unpack_uint64_words(offset, device=device)
        if isinstance(subsequence, int) and subsequence == 0:
            sub_lo = sub_hi = self.zero_word
        else:
            sub_lo, sub_hi = unpack_uint64_words(subsequence, device=device)

        c0_full = self.block_indices + off_lo.reshape(-1, 1)
        carry = c0_full >> 32
        c0 = (c0_full & _MASK32).expand(self.batch_size, self.num_blocks)
        c1 = ((off_hi.reshape(-1, 1) + carry) & _MASK32).expand(self.batch_size, self.num_blocks)
        c2 = sub_lo.reshape(-1, 1).expand(self.batch_size, self.num_blocks)
        c3 = sub_hi.reshape(-1, 1).expand(self.batch_size, self.num_blocks)

        r0, r1, r2, r3 = philox4x32_10_uint32(
            c0, c1, c2, c3, k0.reshape(self.batch_size, 1), k1.reshape(self.batch_size, 1)
        )
        z0, z1 = _box_muller_pair(r0, r1)
        z2, z3 = _box_muller_pair(r2, r3)
        stacked = torch.stack((z0, z1, z2, z3), dim=-1).reshape(self.batch_size, self.num_blocks * 4)
        return stacked[:, : self.elems_per_row].reshape(self.shape).to(dtype=self.dtype)
