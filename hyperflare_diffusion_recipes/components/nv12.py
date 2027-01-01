# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe BT.709 limited-range NV12 conversion and zero-KV media server config.

Converts `[-1, 1]` VAE RGB video tensors directly on device into contiguous
`uint8[B, T, H * 3 // 2, W]` NV12 buffers matching Helios `OutputKind::VideoNv12U8`
and rank-0 hardware NVENC H.264 encoding (`tinymp4::Nv12ClipInput`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from ignition.preparation import runtime_core_pb2 as pb

_ZERO_KV_MEDIA_OUTPUT_KINDS = frozenset({
    pb.IMAGE_RGB_U8,
    pb.IMAGE_RGBA_U8,
    pb.VIDEO_NV12_U8,
    pb.AUDIO_PCM_F32,
    "IMAGE_RGB_U8",
    "IMAGE_RGBA_U8",
    "VIDEO_NV12_U8",
    "AUDIO_PCM_F32",
})

# ITU-R BT.709 studio-swing (8-bit limited-range) coefficients:
# Y'  = 0.2126 R + 0.7152 G + 0.0722 B          -> Y  = round(16  + 219 * Y')  in [16, 235]
# Cb' = (B - Y') / (2 * (1 - 0.0722))           -> Cb = round(128 + 224 * Cb') in [16, 240]
# Cr' = (R - Y') / (2 * (1 - 0.2126))           -> Cr = round(128 + 224 * Cr') in [16, 240]
_BT709_KR = 0.2126
_BT709_KG = 0.7152
_BT709_KB = 0.0722
_BT709_CB_R = -_BT709_KR / (2.0 * (1.0 - _BT709_KB))
_BT709_CB_G = -_BT709_KG / (2.0 * (1.0 - _BT709_KB))
_BT709_CB_B = 0.5
_BT709_CR_R = 0.5
_BT709_CR_G = -_BT709_KG / (2.0 * (1.0 - _BT709_KR))
_BT709_CR_B = -_BT709_KB / (2.0 * (1.0 - _BT709_KR))


def zero_one_rgb_to_nv12_bt709_limited(video_rgb: torch.Tensor) -> torch.Tensor:
    """Convert `[0, 1]` RGB `(B, 3, T, H, W)` on device to BT.709 limited-range NV12 `uint8[B, T, H * 3 // 2, W]`.

    Performs zero host-device synchronization. `H` and `W` must be positive even integers.
    For each frame, the top `H` rows hold the full-resolution luma plane `Y` in `[16, 235]`
    and the bottom `H // 2` rows hold `2x2`-averaged interleaved `CbCr` chroma pairs in `[16, 240]`.
    """
    if video_rgb.ndim != 5 or video_rgb.shape[1] != 3:
        raise ValueError(
            f"expected 5-D RGB video tensor (B, 3, T, H, W), got {tuple(video_rgb.shape)}"
        )
    batch, _, frames, height, width = video_rgb.shape
    if frames <= 0 or height <= 0 or width <= 0 or (height % 2) != 0 or (width % 2) != 0:
        raise ValueError(
            f"NV12 conversion requires positive frames and even spatial dimensions, got T={frames}, H={height}, W={width}"
        )

    unit = video_rgb.to(torch.float32).clamp(0.0, 1.0)
    r, g, b = unit.unbind(dim=1)

    y_f = 16.0 + 219.0 * (_BT709_KR * r + _BT709_KG * g + _BT709_KB * b)
    y_u8 = y_f.round().clamp(16.0, 235.0).to(torch.uint8)

    # 2x2 box-averaged sRGB chroma subsampling for 4:2:0 NV12.
    sub = unit.reshape(batch, 3, frames, height // 2, 2, width // 2, 2).mean(dim=(4, 6))
    r_sub, g_sub, b_sub = sub.unbind(dim=1)

    cb_f = 128.0 + 224.0 * (_BT709_CB_R * r_sub + _BT709_CB_G * g_sub + _BT709_CB_B * b_sub)
    cr_f = 128.0 + 224.0 * (_BT709_CR_R * r_sub + _BT709_CR_G * g_sub + _BT709_CR_B * b_sub)
    cb_u8 = cb_f.round().clamp(16.0, 240.0).to(torch.uint8)
    cr_u8 = cr_f.round().clamp(16.0, 240.0).to(torch.uint8)

    uv_u8 = torch.stack((cb_u8, cr_u8), dim=-1).reshape(batch, frames, height // 2, width)
    return torch.cat((y_u8, uv_u8), dim=-2).contiguous()


def unit_range_rgb_to_nv12_bt709_limited(video_rgb: torch.Tensor) -> torch.Tensor:
    """Convert `[-1, 1]` RGB `(B, 3, T, H, W)` on device to BT.709 limited-range NV12 `uint8[B, T, H * 3 // 2, W]`.

    Performs zero host-device synchronization. `H` and `W` must be positive even integers.
    """
    return zero_one_rgb_to_nv12_bt709_limited(video_rgb.to(torch.float32) * 0.5 + 0.5)


def zero_kv_media_server_config(
    *,
    model_id: str,
    identity: str,
    model_contract: Mapping[str, Any],
    max_sequence_tokens: int,
    state_rows: int,
    frontend: Mapping[str, Any],
    assets: Mapping[str, Any],
    max_active: int | None = None,
    served_names: Sequence[str] = (),
    reserve_bytes: int = 0,
) -> dict[str, Any]:
    """Build a zero-KV Helios `server_config` for image, video (`VIDEO_NV12_U8`), or diffusion-audio (`AUDIO_PCM_F32`) cores."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("zero_kv_media_server_config requires a nonempty model_id")
    if not isinstance(identity, str) or not identity:
        raise ValueError("zero_kv_media_server_config requires a nonempty identity")
    if not isinstance(model_contract, Mapping) or not isinstance(
        model_contract.get("iteration_bounds"), Mapping
    ):
        raise ValueError("zero_kv_media_server_config requires a model_contract with iteration_bounds")
    graphs = model_contract.get("graphs") or ()
    has_media_output = any(
        isinstance(output, Mapping) and output.get("kind") in _ZERO_KV_MEDIA_OUTPUT_KINDS
        for graph in graphs
        if isinstance(graph, Mapping)
        for output in (graph.get("outputs") or ())
    )
    if not has_media_output:
        raise ValueError(
            "zero_kv_media_server_config requires at least one graph declaring an image, VIDEO_NV12_U8, or AUDIO_PCM_F32 output"
        )
    if type(max_sequence_tokens) is not int or max_sequence_tokens <= 0:
        raise ValueError("max_sequence_tokens must be a positive integer")
    if type(state_rows) is not int or state_rows <= 0:
        raise ValueError("state_rows must be a positive integer")
    if max_active is not None and (type(max_active) is not int or max_active <= 0):
        raise ValueError("max_active must be a positive integer or None")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a non-negative integer")

    config: dict[str, Any] = {
        "model_id": model_id,
        "identity": identity,
        "model_contract": dict(model_contract),
        "max_sequence_tokens": max_sequence_tokens,
        "prefill_chunk_size": 0,
        "pages": 0,
        "state_rows": state_rows,
        "snapshots": 0,
        "page_tokens": 0,
        "frontend": dict(frontend),
        "assets": dict(assets),
    }
    if max_active is not None:
        config["max_active"] = max_active
    if served_names:
        config["served_names"] = list(served_names)
    if reserve_bytes > 0:
        config["reserve_bytes"] = reserve_bytes
    return config
