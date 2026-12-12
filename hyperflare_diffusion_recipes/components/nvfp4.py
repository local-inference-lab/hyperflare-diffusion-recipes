# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Online NVFP4 (W4A4 / W4A16) linear quantization and b12x blockscaled GEMM execution.

Converts BF16 ``nn.Linear`` weights to packed ``b12x`` NVFP4 storage (Float4 E2M1
nibbles with 16-element E4M3 block scales and an FP32 weight gain) during
loading, and executes dynamically scaled FP4 activations (W4A4) or BF16
activations (W4A16) through ``b12x.gemm.blockscaled`` for SM120/SM121 CUDA-graph
capture and export.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    declare_container_fields,
    weight_container,
)
from ignition.preparation.tensor_metadata import record_numeric_tensor
from torch import nn

NVFP4_GROUP_SIZE = 16
NVFP4_K_ALIGNMENT = 128
NVFP4_N_ALIGNMENT = 8
NVFP4_ACTIVATION_MODES: tuple[str, ...] = ("quantized", "auto", "a16")

_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_E2M1_BOUNDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_LUT: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Declare weight-bearing fields of b12x NVFP4 packed containers so `declared_views()`
# classifies packed E2M1 nibbles, E4M3 scales, and FP32 global scales as stored weights
# while excluding shared workspace scratch.
declare_container_fields(
    "b12x.gemm.blockscaled._a16.NVFP4LinearWeight",
    ("values", "scale_mma", "global_scale", "activation_global_scale"),
)


def _record_tensor(tensor: torch.Tensor | None, *, core_storage: Any = None) -> None:
    if (
        tensor is None
        or not isinstance(tensor, torch.Tensor)
        or tensor.is_meta
        or tensor.numel() == 0
    ):
        return
    record_numeric_tensor(tensor)
    if core_storage is not None:
        numeric_storage = getattr(core_storage, "numeric_storage", None)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


@torch.no_grad()
def quantize_tensor_to_nvfp4_blocks(
    weight: torch.Tensor,
    *,
    rows_per_chunk: int = 1024,
    allocate_values: Callable[..., torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Quantize a 2-D weight matrix to packed NVFP4 nibbles, E4M3 16-scales, and FP32 gain.

    Works on both CPU and CUDA for offline unit validation and online GPU
    loading. Input widths are zero-padded up to ``NVFP4_K_ALIGNMENT`` (128) so
    the resulting layout satisfies SM120 W4A4 quantized GEMM alignment rules.

    Returns ``(values_u8, scales_e4m3, weight_gain_f32, padded_in_features)``
    using multiplier semantics: ``reconstructed = E2M1 * E4M3 * weight_gain_f32``.
    """
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError(
            f"rows_per_chunk must be a positive integer, got {rows_per_chunk!r}"
        )
    if (
        weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or min(weight.shape) <= 0
        or weight.shape[0] % NVFP4_N_ALIGNMENT != 0
        or weight.shape[1] % NVFP4_GROUP_SIZE != 0
    ):
        raise ValueError(
            "NVFP4 conversion requires a 2-D floating-point weight matrix with "
            f"{NVFP4_N_ALIGNMENT}-aligned rows and {NVFP4_GROUP_SIZE}-aligned columns, "
            f"got shape={tuple(weight.shape)} dtype={weight.dtype}"
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("NVFP4 conversion requires finite weights")

    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    padded = _align_up(columns, NVFP4_K_ALIGNMENT)
    device = weight.device

    max_abs = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        max_abs = torch.maximum(max_abs, weight[start:end].abs().amax().float())

    global_scale = (_E2M1_MAX * _E4M3_MAX) / max_abs.clamp_min(1e-8)
    alloc = torch.empty if allocate_values is None else allocate_values
    values = alloc((rows, padded // 2), dtype=torch.uint8, device=device)
    scales = torch.empty(
        (rows, padded // NVFP4_GROUP_SIZE), dtype=torch.float8_e4m3fn, device=device
    )
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32, device=device)

    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        chunk = weight[start:end].float()
        if padded != columns:
            chunk = F.pad(chunk, (0, padded - columns))
        block = chunk.view(-1, padded // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
        block_scale = (
            (block.abs().amax(-1) / _E2M1_MAX * global_scale)
            .clamp(max=_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        effective = block_scale.float() / global_scale
        safe_effective = torch.where(
            effective > 0, effective, torch.ones_like(effective)
        ).unsqueeze(-1)
        quantized = block / safe_effective
        codes = torch.bucketize(quantized.abs(), bounds, out_int32=True).to(
            torch.uint8
        ) | ((quantized < 0).to(torch.uint8) << 3)
        codes = codes.view(-1, padded)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = block_scale.view(-1, padded // NVFP4_GROUP_SIZE)

    gain = (1.0 / global_scale).reshape(1).float().contiguous()
    return values, scales, gain, padded


@torch.no_grad()
def dequantize_nvfp4_blocks(
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    in_features: int | None = None,
) -> torch.Tensor:
    """Reconstruct FP32 weights from packed NVFP4 nibbles, E4M3 16-scales, and multiplier gain."""
    if values.ndim != 2 or values.dtype != torch.uint8:
        raise ValueError(
            f"expected 2-D uint8 packed NVFP4 values, got {tuple(values.shape)} {values.dtype}"
        )
    rows, half_k = int(values.shape[0]), int(values.shape[1])
    padded_k = half_k * 2
    if scales.shape != (rows, padded_k // NVFP4_GROUP_SIZE):
        raise ValueError(
            f"expected scales shape {(rows, padded_k // NVFP4_GROUP_SIZE)}, got {tuple(scales.shape)}"
        )
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=values.device)
    lo = values & 0x0F
    hi = (values >> 4) & 0x0F
    codes = torch.stack((lo, hi), dim=-1).reshape(rows, padded_k)
    mags = lut[(codes & 0x07).long()]
    signs = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    scale_expanded = scales.float().repeat_interleave(NVFP4_GROUP_SIZE, dim=-1)
    reconstructed = mags * signs * scale_expanded * global_scale.float().reshape(1, 1)
    if in_features is not None:
        return reconstructed[:, : int(in_features)]
    return reconstructed


@torch.no_grad()
def quantize_bf16_linear_as_nvfp4(
    weight: torch.Tensor,
    *,
    activation_global_scale: torch.Tensor | None = None,
    rows_per_chunk: int = 1024,
    core_storage: Any = None,
) -> Any:
    """Convert a 2-D BF16 CUDA projection matrix to packed ``b12x`` NVFP4 storage."""
    from b12x.gemm.blockscaled import pack_weight, weight_parts
    from b12x.quantization import swizzle_block_scale

    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or min(weight.shape) <= 0
        or weight.shape[0] % NVFP4_N_ALIGNMENT != 0
        or weight.shape[1] % NVFP4_GROUP_SIZE != 0
    ):
        raise ValueError(
            "NVFP4 conversion requires a 2-D BF16 CUDA weight matrix with "
            f"{NVFP4_N_ALIGNMENT}-aligned rows and {NVFP4_GROUP_SIZE}-aligned columns, "
            f"got shape={tuple(weight.shape)} dtype={weight.dtype} device={weight.device}"
        )

    values, scales, gain_tmp, _ = quantize_tensor_to_nvfp4_blocks(
        weight,
        rows_per_chunk=rows_per_chunk,
        allocate_values=persistent_empty,
    )
    scale_mma = swizzle_block_scale(scales, allocate=persistent_empty)
    del scales
    gain = persistent_empty((1,), dtype=torch.float32, device=weight.device)
    gain.copy_(gain_tmp)
    del gain_tmp

    act_gs: torch.Tensor | None = None
    if activation_global_scale is not None:
        if activation_global_scale.numel() != 1:
            raise ValueError("activation_global_scale must be a scalar tensor")
        act_val = (
            activation_global_scale.detach()
            .to(device=weight.device, dtype=torch.float32)
            .reshape(1)
        )
        if not bool(torch.isfinite(act_val).all()) or not bool((act_val > 0).all()):
            raise ValueError(
                "activation_global_scale must be finite and strictly positive"
            )
        act_gs = persistent_empty((1,), dtype=torch.float32, device=weight.device)
        act_gs.copy_(act_val)

    packed = pack_weight(
        values,
        scale_mma,
        recipe="nvfp4",
        global_scale=gain,
        global_scale_kind="multiplier",
        activation_global_scale=act_gs,
        allocate=persistent_empty,
    )
    packed_values, packed_scales, packed_gain, _ = weight_parts(packed)
    for tensor in (
        packed_values,
        packed_scales,
        packed_gain,
        packed.activation_global_scale,
    ):
        _record_tensor(tensor, core_storage=core_storage)
    return packed


class NVFP4WorkspacePool:
    """Shared reusable CUDA scratch buffer for sequential ``b12x`` NVFP4 GEMMs.

    All ``NVFP4Linear`` modules in one model execute sequentially inside a CUDA
    graph and safely reuse one scratch allocation sized to the maximum
    ``scratch_nbytes`` required by any prepared plan. Call ``reserve(nbytes)``
    during warmup before CUDA-graph capture begins.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        initial_bytes: int = 16 << 20,
        core_storage: Any = None,
    ) -> None:
        self.device = torch.device(device)
        self.core_storage = core_storage
        self._nbytes = max(256, int(initial_bytes))
        self._buffer = torch.empty(
            (self._nbytes,), dtype=torch.uint8, device=self.device
        )
        _record_tensor(self._buffer, core_storage=core_storage)

    @property
    def buffer(self) -> torch.Tensor:
        return self._buffer

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def reserve(self, required_bytes: int) -> torch.Tensor:
        """Ensure the shared workspace holds at least ``required_bytes`` bytes."""
        needed = max(256, int(required_bytes))
        if needed <= self._nbytes:
            return self._buffer
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"NVFP4 workspace ({self._nbytes} B) too small for {needed} B during CUDA graph capture; "
                "warm up all NVFP4 projections before capture or increase initial_bytes"
            )
        self._nbytes = needed
        self._buffer = torch.empty(
            (self._nbytes,), dtype=torch.uint8, device=self.device
        )
        _record_tensor(self._buffer, core_storage=self.core_storage)
        return self._buffer

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._buffer,)


@weight_container(("nvfp4_weight", "bias"))
class NVFP4Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by ``b12x.gemm.blockscaled`` NVFP4.

    Stores packed ``NVFP4LinearWeight`` operands (Float4 E2M1 nibbles, swizzled
    16-element E4M3 scales, and FP32 weight gain) plus optional BF16 bias.
    Default ``activation_mode="quantized"`` executes SM120 Blackwell W4A4
    Tensor Core GEMMs using either an attached static ``activation_global_scale``
    or a zero-host-sync dynamic per-call device scale computed from the BF16
    activation tensor; ``activation_mode="a16"`` executes W4A16 inline dequant.
    """

    def __init__(
        self,
        weight: Any,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: NVFP4WorkspacePool,
        in_features: int | None = None,
        activation_mode: str = "quantized",
        core_storage: Any = None,
        allow_bf16_atomic_reduction: bool = True,
    ) -> None:
        super().__init__()
        if activation_mode not in NVFP4_ACTIVATION_MODES:
            raise ValueError(
                f"activation_mode must be one of {NVFP4_ACTIVATION_MODES}, got {activation_mode!r}"
            )
        self.nvfp4_weight = weight
        self.padded_in_features = int(weight.padded_in_features)
        self.in_features = (
            int(weight.in_features) if in_features is None else int(in_features)
        )
        if not 0 < self.in_features <= self.padded_in_features:
            raise ValueError(
                f"logical in_features ({self.in_features}) must lie in (0, {self.padded_in_features}]"
            )
        self.out_features = int(weight.out_features)
        self.workspace_pool = workspace_pool
        self.activation_mode = activation_mode
        self.core_storage = core_storage
        self.allow_bf16_atomic_reduction = bool(allow_bf16_atomic_reduction)
        self._plans: dict[int, tuple[Any, int]] = {}
        if bias is not None:
            bias_bf16 = bias.detach().to(dtype=torch.bfloat16).contiguous()
            if core_storage is not None and workspace_pool.device.type == "cuda":
                bias_dst = persistent_empty(
                    bias_bf16.shape, torch.bfloat16, workspace_pool.device
                )
                bias_dst.copy_(bias_bf16)
            else:
                bias_dst = bias_bf16.to(device=workspace_pool.device)
            self.bias: nn.Parameter | None = nn.Parameter(bias_dst, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_bf16_tensor(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: NVFP4WorkspacePool,
        activation_mode: str = "quantized",
        activation_global_scale: torch.Tensor | None = None,
        core_storage: Any = None,
    ) -> NVFP4Linear:
        """Quantize a CPU or CUDA BF16 weight matrix straight into packed NVFP4 storage."""
        logical_in = int(weight.shape[1]) if weight.ndim == 2 else None
        weight_cuda = (
            weight.detach()
            .to(device=workspace_pool.device, dtype=torch.bfloat16)
            .contiguous()
        )
        packed = quantize_bf16_linear_as_nvfp4(
            weight_cuda,
            activation_global_scale=activation_global_scale,
            core_storage=core_storage,
        )
        del weight_cuda
        return cls(
            packed,
            bias=bias,
            workspace_pool=workspace_pool,
            in_features=logical_in,
            activation_mode=activation_mode,
            core_storage=core_storage,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        workspace_pool: NVFP4WorkspacePool,
        activation_mode: str = "quantized",
        activation_global_scale: torch.Tensor | None = None,
        core_storage: Any = None,
    ) -> NVFP4Linear:
        """Convert an existing ``nn.Linear`` module to ``NVFP4Linear``."""
        return cls.from_bf16_tensor(
            linear.weight,
            bias=linear.bias,
            workspace_pool=workspace_pool,
            activation_mode=activation_mode,
            activation_global_scale=activation_global_scale,
            core_storage=core_storage,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return every packed FP4/scale/gain/workspace tensor that must be tagged numeric."""
        from b12x.gemm.blockscaled import weight_parts

        values, scales, gain, _ = weight_parts(self.nvfp4_weight)
        tensors = [
            t
            for t in (
                values,
                scales,
                gain,
                getattr(self.nvfp4_weight, "activation_global_scale", None),
            )
            if isinstance(t, torch.Tensor)
        ]
        tensors.append(self.workspace_pool.buffer)
        return tuple(tensors)

    def _activation_global_scale(self, source_2d: torch.Tensor) -> torch.Tensor | None:
        if self.activation_mode == "a16":
            return None
        static_scale = getattr(self.nvfp4_weight, "activation_global_scale", None)
        if static_scale is not None:
            return static_scale
        # Dynamic per-tensor activation multiplier computed entirely on-device (no host sync).
        amax = source_2d.abs().amax().float().clamp_min(1e-8)
        return ((_E2M1_MAX * _E4M3_MAX) / amax).reshape(1).contiguous()

    def _plan_for_rows(
        self,
        rows: int,
        source_2d: torch.Tensor,
        out_2d: torch.Tensor,
        activation_scale: torch.Tensor | None,
    ) -> tuple[Any, int]:
        cached = self._plans.get(rows)
        if cached is not None:
            return cached
        from b12x.gemm import blockscaled

        query = blockscaled.query_from_call(
            source_2d,
            self.nvfp4_weight,
            out=out_2d,
            activation_mode=self.activation_mode,
            activation_global_scale=activation_scale,
            allow_bf16_atomic_reduction=self.allow_bf16_atomic_reduction,
            workspace=None,
        )
        query = replace(query, workspace_form="provided", workspace_nbytes=None)
        plan = blockscaled.plan(query)
        scratch_nbytes = int(plan.memory_requirements().scratch_nbytes)
        self.workspace_pool.reserve(scratch_nbytes)
        self._plans[rows] = (plan, scratch_nbytes)
        return plan, scratch_nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import blockscaled

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"NVFP4Linear expected trailing width {self.in_features}, got {tuple(x.shape)}"
            )
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        x_2d = x.reshape(rows, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if self.padded_in_features != self.in_features:
            x_2d = F.pad(x_2d, (0, self.padded_in_features - self.in_features))
        x_2d = x_2d.contiguous()

        act_scale = self._activation_global_scale(x_2d)
        out_2d = torch.empty(
            (rows, self.out_features), dtype=torch.bfloat16, device=x_2d.device
        )
        plan, scratch_nbytes = self._plan_for_rows(rows, x_2d, out_2d, act_scale)
        ws = self.workspace_pool.buffer[: max(256, scratch_nbytes)]
        blockscaled.mm(
            x_2d,
            self.nvfp4_weight,
            out=out_2d,
            plan=plan,
            workspace=ws,
            activation_global_scale=act_scale,
        )
        if self.bias is not None:
            out_2d = out_2d + self.bias
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


PreparedNVFP4Linear = NVFP4Linear


def quantize_module_linears_to_nvfp4(
    module: nn.Module,
    *,
    workspace_pool: NVFP4WorkspacePool,
    activation_mode: str = "quantized",
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    core_storage: Any = None,
) -> int:
    """Replace matching ``nn.Linear`` submodules of ``module`` with ``NVFP4Linear`` in place.

    Returns the number of quantized linear layers. By default replaces every
    ``nn.Linear`` whose input width is divisible by 16 and output width is
    divisible by 8.
    """
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        if (
            child.in_features % NVFP4_GROUP_SIZE != 0
            or child.out_features % NVFP4_N_ALIGNMENT != 0
        ):
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, full_name, child))

    for parent, attr, _, linear in replacements:
        quantized = NVFP4Linear.from_linear(
            linear,
            workspace_pool=workspace_pool,
            activation_mode=activation_mode,
            core_storage=core_storage,
        )
        setattr(parent, attr, quantized)
    return len(replacements)


__all__ = [
    "NVFP4_ACTIVATION_MODES",
    "NVFP4_GROUP_SIZE",
    "NVFP4_K_ALIGNMENT",
    "NVFP4_N_ALIGNMENT",
    "NVFP4Linear",
    "NVFP4WorkspacePool",
    "PreparedNVFP4Linear",
    "dequantize_nvfp4_blocks",
    "quantize_bf16_linear_as_nvfp4",
    "quantize_module_linears_to_nvfp4",
    "quantize_tensor_to_nvfp4_blocks",
]
