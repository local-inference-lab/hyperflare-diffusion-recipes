# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused BF16 modulation and residual producers for blockscaled diffusion projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_rows(x, scale, shift, values, scales, scale_stride: tl.constexpr, shift_stride: tl.constexpr,
                M: tl.constexpr, T: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    batch = row // T
    col = tl.arange(0, BLOCK)
    live = (col < K) & (row < M)
    src = tl.load(x + row * K + col, live, 0).to(tl.float32)
    mean = tl.sum(src, 0) / K
    centered = tl.where(live, src - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / K
    norm = (centered * tl.rsqrt(variance + EPS)).to(tl.bfloat16)
    gain = (1.0 + tl.load(scale + batch * scale_stride + col, live, 0).to(tl.float32)).to(tl.bfloat16)
    mod = (norm * gain).to(tl.bfloat16)
    if shift is not None:
        mod = (mod + tl.load(shift + batch * shift_stride + col, live, 0)).to(tl.bfloat16)
    blocks = tl.reshape(mod.to(tl.float32), (BLOCK // 32, 32))
    peak = tl.max(tl.abs(blocks), 1)
    # ceil(log2(peak / 448)) for BF16 inputs, with an exact boundary at mantissa 1.75.
    bits = peak.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 135 + ((bits & 0x7fffff) > 0x600000).to(tl.int32)
    exponent = tl.where(peak == 0, 0, tl.maximum(-127, exponent))
    inverse = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    encoded = tl.reshape(blocks * inverse[:, None], (BLOCK,))
    tl.store(values + row * K + col, tl.maximum(-448.0, tl.minimum(448.0, encoded)).to(tl.float8e4nv), live)
    # F8_128x4 physical order [M/128, K/128, 32, 4, 4]. Padded rows carry unit scales.
    chunk = tl.arange(0, BLOCK // 32)
    tile = row // 128 * (K // 128) + chunk // 4
    address = tile * 512 + row % 32 * 16 + (row % 128) // 32 * 4 + chunk % 4
    tl.store(scales + address, (exponent + 127).to(tl.uint8), chunk < K // 32)


def adaln_rows(x, scale, shift, eps, values, scales):
    batch, tokens, width = x.shape
    rows = batch * tokens
    padded_rows = triton.cdiv(rows, 128) * 128
    _adaln_rows[(padded_rows,)](
        x, scale, shift, values, scales, scale.stride(0), 0 if shift is None else shift.stride(0),
        rows, tokens, width, eps, triton.next_power_of_2(width), num_warps=8, enable_fp_fusion=False,
    )


@triton.jit
def _gated_residual(x, gate, update, out, stride: tl.constexpr, T: tl.constexpr,
                    K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row * K + col
    mask = col < K
    base = tl.load(x + idx, mask, 0)
    g = tl.load(gate + row // T * stride + col, mask, 0)
    delta = tl.load(update + idx, mask, 0)
    tl.store(out + idx, base + (g * delta).to(base.dtype), mask)


def gated_residual(x, gate, update):
    batch, tokens, width = x.shape
    out = torch.empty_like(x)
    _gated_residual[(batch * tokens, triton.cdiv(width, 512))](
        x, gate, update, out, gate.stride(0), tokens, width, 512, enable_fp_fusion=False,
    )
    return out
