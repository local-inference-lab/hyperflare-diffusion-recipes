# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layer-major prefix storage and SDPA image staging for captured diffusion graphs."""

import torch
import triton
import triton.language as tl


def prefix_buffer(source, layers, heads, dim, text_tokens, image_tokens=0):
    """Allocate contiguous K and V planes with zero padding for short text buckets."""
    return source.new_zeros((layers, 2, source.shape[0], heads, text_tokens + image_tokens, dim))


@triton.jit
def _transfer_prefix(pool, buffer, row, active, capacity, row_stride: tl.constexpr,
                     pool_width: tl.constexpr, buffer_width: tl.constexpr, text_width: tl.constexpr,
                     SCATTER: tl.constexpr, BLOCK: tl.constexpr):
    slot = tl.load(row).to(tl.int64)
    if SCATTER:
        if (tl.load(active) == 0) | (slot <= 0) | (slot >= tl.load(capacity)):
            return
    plane = tl.program_id(1).to(tl.int64)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = pool + slot * row_stride + plane * pool_width + x
    dst = buffer + plane * buffer_width + x
    if SCATTER:
        tl.store(src, tl.load(dst, mask=x < text_width, other=0), mask=x < text_width)
    else:
        tl.store(dst, tl.load(src, mask=x < text_width, other=0), mask=x < text_width)


def _transfer(arena, name, row, buffer, text_tokens, active=None):
    pool = arena.region(name)
    if (row.numel() != 1 or not buffer.is_contiguous() or buffer.dtype != pool.dtype
            or buffer.shape[:-2] != pool.shape[1:-2] or buffer.shape[-1] != pool.shape[-1]
            or not (0 < text_tokens <= buffer.shape[-2] and text_tokens <= pool.shape[-2])):
        raise ValueError("prefix transfer requires compatible layer-major planes with room for the text prefix")
    if pool.is_cuda:
        width = text_tokens * pool.shape[-1]
        planes = buffer.numel() // buffer.stride(-3)
        _transfer_prefix[(triton.cdiv(width, 512), planes)](
            pool, buffer, row, active, arena.memory_capacity, pool.stride(0), pool.stride(-3),
            buffer.stride(-3), width, active is not None, 512,
        )
    else:
        slot = int(row.item())
        if active is None:
            buffer[..., :text_tokens, :].copy_(pool[slot, ..., :text_tokens, :])
        elif active.item() and 0 < slot < arena.memory_capacity[0].item():
            pool[slot, ..., :text_tokens, :].copy_(buffer[..., :text_tokens, :])


def scatter_prefix(arena, name, row, active, encoded):
    """Commit the entire text capacity, including masked positions, only for a live request."""
    _transfer(arena, name, row, encoded, encoded.shape[-2], active)


def gather_prefix(arena, name, safe_row, text_tokens, image_tokens):
    """Resolve the device-selected slot once; SDPA needs a static address during replay."""
    region = arena.layout.region(name)
    shape = (*region.shape[:-2], text_tokens + image_tokens, region.shape[-1])
    buffer = torch.empty(shape, dtype=region.dtype, device=arena.backing.device)
    _transfer(arena, name, safe_row, buffer, text_tokens)
    return buffer


@triton.jit
def _stage_qk(q, k, v, qw, kw, cos, sin, out, pool,
              qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr, fs: tl.constexpr,
              H: tl.constexpr, KV: tl.constexpr, T: tl.constexpr, S: tl.constexpr,
              D: tl.constexpr, B: tl.constexpr, EPS: tl.constexpr,
              INTERLEAVED: tl.constexpr, ROUND_NORM: tl.constexpr):
    # One program owns a complete query or key head and, for keys, its matching value.
    token = tl.program_id(0)
    batch = tl.program_id(2)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    if h < H:
        x = tl.load(q + batch * qs[0] + token * qs[1] + h * D + d)
        w = tl.load(qw + d)
    else:
        x = tl.load(k + batch * ks[0] + token * ks[1] + (h - H) * D + d)
        w = tl.load(kw + d)
    f = x.to(tl.float32)
    unit = f * tl.rsqrt(tl.sum(f * f, 0) / D + EPS)
    if ROUND_NORM:
        unit = unit.to(x.dtype).to(tl.float32)
    y = (unit * w.to(tl.float32)).to(x.dtype)
    freq = batch * fs[0] + token * fs[1]
    if INTERLEAVED:
        c = tl.load(cos + freq + (d // 2) * fs[2])
        s = tl.load(sin + freq + (d // 2) * fs[2])
        other = tl.gather(y, d ^ 1, axis=0)
        rotated = tl.where(d % 2 == 0, -other, other)
        result = y.to(tl.float32) * c + rotated.to(tl.float32) * s
    else:
        c = tl.load(cos + freq + d * fs[2])
        s = tl.load(sin + freq + d * fs[2])
        other = tl.gather(y, d ^ (D // 2), axis=0)
        rotated = tl.where(d < D // 2, -other, other)
        result = (y * c).to(x.dtype) + (rotated * s).to(x.dtype)
    if h < H:
        tl.store(out + ((batch * H + h) * T + token) * D + d, result)
    else:
        dest = ((batch * KV + h - H) * S + S - T + token) * D + d
        tl.store(pool + dest, result)
        value = tl.load(v + batch * vs[0] + token * vs[1] + (h - H) * D + d)
        tl.store(pool + B * KV * S * D + dest, value)


def qk_rmsnorm_3d_rope_kv_stage(query, key, value, norm_q, norm_k, rotary, pool):
    """Return head-major Q and write post-RoPE K and unmodified V into the image tail.

    Qwen rotates adjacent pairs in FP32. Cosmos rotates half-head pairs and rounds
    both products in the activation dtype. Projection views may share a packed stride.
    """
    batch, tokens, heads, dim = query.shape
    kv_heads = key.shape[2]
    total = pool.shape[-2]
    if (pool.shape != (2, batch, kv_heads, total, dim) or total < tokens
            or not pool.is_contiguous() or pool.dtype != value.dtype
            or key.shape != value.shape or key.shape != (batch, tokens, kv_heads, dim)):
        raise ValueError("expected contiguous SDPA K/V planes with room for the image tokens")
    interleaved = isinstance(rotary, torch.Tensor)
    if query.is_cuda:
        if interleaved:
            freqs = rotary.expand(batch, tokens, dim // 2)
            cos, sin = freqs.real, freqs.imag
        else:
            cos, sin = rotary
        if (dim & (dim - 1) or norm_q.eps != norm_k.eps or cos.stride() != sin.stride()
                or any(x.stride()[-2:] != (dim, 1) for x in (query, key, value))):
            raise ValueError("fused QK staging needs dense power-of-two heads and matching rotary strides and eps")
        out = query.new_empty((batch, heads, tokens, dim))
        _stage_qk[(tokens, heads + kv_heads, batch)](
            query, key, value, norm_q.weight, norm_k.weight, cos, sin, out, pool,
            query.stride(), key.stride(), value.stride(), cos.stride(), heads, kv_heads,
            tokens, total, dim, batch, norm_q.eps, interleaved, hasattr(norm_q, "elementwise_affine"),
            num_warps=1, enable_fp_fusion=False,
        )
        return out

    def rotate(x):
        if interleaved:
            pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
            return torch.view_as_real(pairs * rotary.unsqueeze(-2)).flatten(-2).to(x.dtype)
        cos, sin = rotary
        first, second = x.chunk(2, dim=-1)
        return x * cos.unsqueeze(2) + torch.cat((-second, first), dim=-1) * sin.unsqueeze(2)

    q = rotate(norm_q(query).to(value.dtype))
    k = rotate(norm_k(key).to(value.dtype))
    pool[0, ..., -tokens:, :].copy_(k.movedim(2, 1))
    pool[1, ..., -tokens:, :].copy_(value.movedim(2, 1))
    return q.movedim(2, 1).contiguous()
