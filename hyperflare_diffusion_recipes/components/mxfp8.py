# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Online MXFP8 linear quantization and b12x blockscaled GEMM execution.

Converts BF16 `nn.Linear` weights to packed `b12x` MXFP8 storage during loading
and executes quantized activations against packed E4M3/UE8M0 weights through
`b12x.gemm.blockscaled`, matching `hyperflare-recipes` for SM120/SM121 export
and CUDA-graph capture.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_container_fields, weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import torch.nn as nn
import torch.nn.functional as F

# Declare weight-bearing fields of b12x MXFP8 packed containers so `declared_views()`
# classifies packed FP8 values and scales as stored weights while excluding workspace scratch.
declare_container_fields("b12x.gemm.blockscaled._linear.MXFP8LinearWeight", ("weight",))
declare_container_fields(
    "b12x.gemm._shared.wo_mxfp8.MXFP8Rows",
    ("values", "scale_mma", "scale_rows", "values_tiled"),
)


def _record_tensor(tensor: torch.Tensor | None, *, core_storage: Any = None) -> None:
    if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.is_meta or tensor.numel() == 0:
        return
    record_numeric_tensor(tensor)
    if core_storage is not None:
        numeric_storage = getattr(core_storage, "numeric_storage", None)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def quantize_bf16_linear_as_mxfp8(
    weight: torch.Tensor,
    *,
    retain_scale_rows: bool = False,
    core_storage: Any = None,
) -> Any:
    """Convert a 2-D BF16 CUDA projection matrix to packed `b12x` MXFP8 storage."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight, weight_parts
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or min(weight.shape) <= 0
        or weight.shape[1] % 32 != 0
    ):
        raise ValueError(
            "MXFP8 conversion requires a 2-D BF16 CUDA weight matrix with 32-aligned input width, "
            f"got shape={tuple(weight.shape)} dtype={weight.dtype} device={weight.device}"
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("MXFP8 conversion requires finite BF16 weights")

    rows, columns = weight.shape
    padded = (columns + 127) // 128 * 128
    source = weight if columns == padded else F.pad(weight, (0, padded - columns))
    def _allocate_mxfp8_plane(shape: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        # quantize_mxfp8_rows_torch allocates transient 3-D scale_rows before packing 6-D scale_mma.
        if not retain_scale_rows and dtype == torch.float8_e8m0fnu and len(shape) == 3:
            return torch.empty(shape, dtype=dtype, device=device)
        return persistent_empty(shape, dtype=dtype, device=device)

    packed_rows = quantize_mxfp8_rows_torch(
        source,
        retain_scale_rows=retain_scale_rows,
        allocate=_allocate_mxfp8_plane,
    )
    packed = MXFP8LinearWeight(packed_rows, columns, padded, rows)
    values, scales, gain, _ = weight_parts(packed)
    for tensor in (values, scales, gain, packed_rows.scale_rows, packed_rows.values_tiled):
        _record_tensor(tensor, core_storage=core_storage)
    return packed


class MXFP8WorkspacePool:
    """Shared reusable CUDA scratch buffer for sequential `b12x` MXFP8 GEMMs.

    All `MXFP8Linear` modules in one model execute sequentially inside a CUDA
    graph and can safely reuse one scratch allocation sized to the maximum
    `scratch_nbytes` required by any prepared plan. Call `reserve(nbytes)`
    during plan preparation or warmup before CUDA-graph capture begins.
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
        self._buffer = torch.empty((self._nbytes,), dtype=torch.uint8, device=self.device)
        _record_tensor(self._buffer, core_storage=core_storage)

    @property
    def buffer(self) -> torch.Tensor:
        return self._buffer

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def reserve(self, required_bytes: int) -> torch.Tensor:
        """Ensure the shared workspace holds at least `required_bytes` bytes."""
        needed = max(256, int(required_bytes))
        if needed <= self._nbytes:
            return self._buffer
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MXFP8 workspace ({self._nbytes} B) too small for {needed} B during CUDA graph capture; "
                "warm up all MXFP8 projections before capture or increase initial_bytes"
            )
        self._nbytes = needed
        self._buffer = torch.empty((self._nbytes,), dtype=torch.uint8, device=self.device)
        _record_tensor(self._buffer, core_storage=self.core_storage)
        return self._buffer

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._buffer,)


@weight_container(("mxfp8_weight", "bias"))
class MXFP8Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by `b12x.gemm.blockscaled` MXFP8.

    Stores packed `MXFP8LinearWeight` operands (`float8_e4m3fn` values and
    `float8_e8m0fnu` MMA-layout scales) plus optional BF16 bias. Plans are
    cached per flattened token count (`M`) during eager warmup prior to CUDA
    graph capture so captured forwards allocate no plan metadata or workspaces.
    """

    def __init__(
        self,
        weight: Any,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: MXFP8WorkspacePool,
        core_storage: Any = None,
        allow_bf16_atomic_reduction: bool = False,
    ) -> None:
        super().__init__()
        self.mxfp8_weight = weight
        self.in_features = int(weight.in_features)
        self.padded_in_features = int(weight.padded_in_features)
        self.out_features = int(weight.out_features)
        self.workspace_pool = workspace_pool
        self.core_storage = core_storage
        self.allow_bf16_atomic_reduction = bool(allow_bf16_atomic_reduction)
        self._plans: dict[int, tuple[Any, int]] = {}
        if bias is not None:
            bias_bf16 = bias.detach().to(dtype=torch.bfloat16).contiguous()
            if core_storage is not None and workspace_pool.device.type == "cuda":
                bias_dst = persistent_empty(bias_bf16.shape, torch.bfloat16, workspace_pool.device)
                bias_dst.copy_(bias_bf16)
            else:
                bias_dst = bias_bf16.to(device=workspace_pool.device)
            self.bias: nn.Parameter | None = nn.Parameter(bias_dst, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> None:
        """Expose `weight = None` for upstream modules checking `isinstance(layer.weight, Tensor)`."""
        return None

    @classmethod
    def from_bf16_tensor(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: MXFP8WorkspacePool,
        core_storage: Any = None,
    ) -> MXFP8Linear:
        """Quantize a CPU or CUDA BF16 weight matrix straight into packed MXFP8 storage."""
        weight_cuda = weight.detach().to(device=workspace_pool.device, dtype=torch.bfloat16).contiguous()
        packed = quantize_bf16_linear_as_mxfp8(weight_cuda, core_storage=core_storage)
        del weight_cuda
        return cls(packed, bias=bias, workspace_pool=workspace_pool, core_storage=core_storage)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        workspace_pool: MXFP8WorkspacePool,
        core_storage: Any = None,
    ) -> MXFP8Linear:
        """Convert an existing `nn.Linear` module to `MXFP8Linear`."""
        return cls.from_bf16_tensor(
            linear.weight,
            bias=linear.bias,
            workspace_pool=workspace_pool,
            core_storage=core_storage,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return every packed FP8/scale/workspace tensor that must be tagged numeric."""
        from b12x.gemm.blockscaled import weight_parts

        values, scales, gain, _ = weight_parts(self.mxfp8_weight)
        packed_rows = self.mxfp8_weight.weight
        tensors = [
            t
            for t in (values, scales, gain, packed_rows.scale_rows, packed_rows.values_tiled)
            if isinstance(t, torch.Tensor)
        ]
        tensors.append(self.workspace_pool.buffer)
        return tuple(tensors)

    def _plan_for_rows(self, rows: int, source_2d: torch.Tensor, out_2d: torch.Tensor) -> tuple[Any, int]:
        cached = self._plans.get(rows)
        if cached is not None:
            return cached
        from b12x.gemm import blockscaled

        query = blockscaled.query_from_call(
            source_2d,
            self.mxfp8_weight,
            out=out_2d,
            activation_mode="quantized",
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
            raise ValueError(f"MXFP8Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        x_2d = x.reshape(rows, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        # b12x takes logical input rows and pads them during activation packing.
        x_2d = x_2d.contiguous()

        out_2d = torch.empty((rows, self.out_features), dtype=torch.bfloat16, device=x_2d.device)
        plan, scratch_nbytes = self._plan_for_rows(rows, x_2d, out_2d)
        ws = self.workspace_pool.buffer[: max(256, scratch_nbytes)]
        blockscaled.mm(x_2d, self.mxfp8_weight, out=out_2d, plan=plan, workspace=ws)
        if self.bias is not None:
            out_2d = out_2d + self.bias
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def quantize_module_linears_to_mxfp8(
    module: nn.Module,
    *,
    workspace_pool: MXFP8WorkspacePool,
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    core_storage: Any = None,
) -> int:
    """Replace matching `nn.Linear` submodules of `module` with `MXFP8Linear` in place.

    Returns the number of quantized linear layers. By default replaces every
    `nn.Linear` whose input width is divisible by 32.
    """
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        if child.in_features % 32 != 0:
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, full_name, child))

    for parent, attr, _, linear in replacements:
        quantized = MXFP8Linear.from_linear(
            linear,
            workspace_pool=workspace_pool,
            core_storage=core_storage,
        )
        setattr(parent, attr, quantized)
    return len(replacements)


_DEFAULT_FLASHINFER_MXFP8_CHUNK_ROWS = 4096


@torch.no_grad()
def quantize_bf16_linear_as_flashinfer_mxfp8(
    weight: torch.Tensor,
    *,
    rows_per_chunk: int = _DEFAULT_FLASHINFER_MXFP8_CHUNK_ROWS,
    core_storage: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D BF16 CUDA weight matrix into persistent FlashInfer MXFP8 `(values, scales)`.

    Requires `out_features % 128 == 0` and `in_features % 128 == 0` so each 128-row-aligned
    chunk produces an exact contiguous slice of FlashInfer's F8_128x4 swizzled UE8M0 scale
    layout while bounding transient conversion VRAM for large matrices.
    """
    import flashinfer

    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or min(weight.shape) <= 0
        or weight.shape[0] % 128 != 0
        or weight.shape[1] % 128 != 0
    ):
        raise ValueError(
            "FlashInfer MXFP8 conversion requires a 2-D BF16 CUDA matrix with 128-aligned rows and "
            f"columns, got shape={tuple(weight.shape)} dtype={weight.dtype} device={weight.device}"
        )
    if type(rows_per_chunk) is not int or rows_per_chunk < 128 or rows_per_chunk % 128 != 0:
        raise ValueError(f"rows_per_chunk must be a positive multiple of 128, got {rows_per_chunk!r}")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("FlashInfer MXFP8 conversion requires finite BF16 weights")

    rows, cols = weight.shape
    scale_cols = cols // 32
    device = weight.device

    if core_storage is not None and device.type == "cuda":
        values = persistent_empty((rows, cols), torch.float8_e4m3fn, device)
        scales = persistent_empty((rows * scale_cols,), torch.uint8, device)
    else:
        values = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty((rows * scale_cols,), dtype=torch.uint8, device=device)

    for start in range(0, rows, rows_per_chunk):
        end = min(start + rows_per_chunk, rows)
        chunk = weight[start:end].contiguous()
        q_vals, q_sf = flashinfer.mxfp8_quantize(chunk, is_sf_swizzled_layout=True)
        values[start:end].copy_(q_vals)
        scales[start * scale_cols : end * scale_cols].copy_(q_sf.view(torch.uint8).reshape(-1))

    _record_tensor(values, core_storage=core_storage)
    _record_tensor(scales, core_storage=core_storage)
    return values, scales


@weight_container(("weight_values", "weight_scales", "bias"))
class FlashInferMXFP8Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by `flashinfer.mm_mxfp8`.

    Stores persistent `float8_e4m3fn[out_features, in_features]` weights and 1-D F8_128x4
    swizzled `uint8` UE8M0 block scales alongside an optional BF16 bias. Defaults to
    `backend="b12x"` so workspaces allocate through PyTorch's `CoreStorage`-backed CUDA
    allocator during Heliopause core export. Exposes `forward_quantized` so sibling
    projections sharing an input (such as Q, K, V) can quantize activations once via
    `flashinfer.mxfp8_quantize`.
    """

    def __init__(
        self,
        weight_values: torch.Tensor,
        weight_scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        backend: str = "b12x",
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        if weight_values.ndim != 2 or weight_values.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"weight_values must be 2-D float8_e4m3fn, got shape={tuple(weight_values.shape)} dtype={weight_values.dtype}"
            )
        if weight_scales.ndim != 1 or weight_scales.dtype != torch.uint8:
            raise ValueError(
                f"weight_scales must be 1-D uint8 swizzled scales, got shape={tuple(weight_scales.shape)} dtype={weight_scales.dtype}"
            )
        self.weight_values = weight_values
        self.weight_scales = weight_scales
        self.out_features = int(weight_values.shape[0])
        self.in_features = int(weight_values.shape[1])
        self.backend = str(backend)
        self.core_storage = core_storage
        if bias is not None:
            bias_bf16 = bias.detach().to(dtype=torch.bfloat16).contiguous()
            if core_storage is not None and weight_values.device.type == "cuda":
                bias_dst = persistent_empty(bias_bf16.shape, torch.bfloat16, weight_values.device)
                bias_dst.copy_(bias_bf16)
            else:
                bias_dst = bias_bf16.to(device=weight_values.device)
            self.bias: nn.Parameter | None = nn.Parameter(bias_dst, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> None:
        """Expose `weight = None` for upstream modules checking `isinstance(layer.weight, Tensor)`."""
        return None

    @classmethod
    def from_bf16_tensor(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        device: torch.device | str,
        backend: str = "b12x",
        rows_per_chunk: int = _DEFAULT_FLASHINFER_MXFP8_CHUNK_ROWS,
        core_storage: Any = None,
    ) -> FlashInferMXFP8Linear:
        """Quantize a CPU or CUDA BF16 weight matrix directly into persistent FlashInfer MXFP8 storage."""
        torch_device = torch.device(device)
        weight_cuda = weight.detach().to(device=torch_device, dtype=torch.bfloat16).contiguous()
        values, scales = quantize_bf16_linear_as_flashinfer_mxfp8(
            weight_cuda,
            rows_per_chunk=rows_per_chunk,
            core_storage=core_storage,
        )
        del weight_cuda
        return cls(values, scales, bias=bias, backend=backend, core_storage=core_storage)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        device: torch.device | str,
        backend: str = "b12x",
        rows_per_chunk: int = _DEFAULT_FLASHINFER_MXFP8_CHUNK_ROWS,
        core_storage: Any = None,
    ) -> FlashInferMXFP8Linear:
        """Convert an existing `nn.Linear` module to `FlashInferMXFP8Linear`."""
        return cls.from_bf16_tensor(
            linear.weight,
            bias=linear.bias,
            device=device,
            backend=backend,
            rows_per_chunk=rows_per_chunk,
            core_storage=core_storage,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        tensors: list[torch.Tensor] = [self.weight_values, self.weight_scales]
        if self.bias is not None:
            tensors.append(self.bias)
        return tuple(tensors)

    def forward_quantized(
        self,
        a_fp8: torch.Tensor,
        a_sf: torch.Tensor,
        *,
        leading_shape: tuple[int, ...],
        orig_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Execute `flashinfer.mm_mxfp8` against pre-quantized 2-D activation `(a_fp8, a_sf)`."""
        import flashinfer

        rows = int(a_fp8.shape[0])
        out_2d = torch.empty((rows, self.out_features), dtype=torch.bfloat16, device=a_fp8.device)
        flashinfer.mm_mxfp8(
            a_fp8,
            self.weight_values.T,
            a_sf,
            self.weight_scales,
            out=out_2d,
            out_dtype=torch.bfloat16,
            backend=self.backend,
        )
        if self.bias is not None:
            out_2d = out_2d + self.bias
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import flashinfer

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"FlashInferMXFP8Linear expected trailing width {self.in_features}, got {tuple(x.shape)}"
            )
        orig_dtype = x.dtype
        leading_shape = tuple(x.shape[:-1])
        rows = x.numel() // self.in_features
        x_2d = x.reshape(rows, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x_2d = x_2d.contiguous()
        a_fp8, a_sf = flashinfer.mxfp8_quantize(x_2d, is_sf_swizzled_layout=True)
        return self.forward_quantized(a_fp8, a_sf, leading_shape=leading_shape, orig_dtype=orig_dtype)


def quantize_module_linears_to_flashinfer_mxfp8(
    module: nn.Module,
    *,
    device: torch.device | str,
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    backend: str = "b12x",
    rows_per_chunk: int = _DEFAULT_FLASHINFER_MXFP8_CHUNK_ROWS,
    core_storage: Any = None,
) -> int:
    """Replace matching 128-aligned `nn.Linear` submodules with `FlashInferMXFP8Linear` in place."""
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        if child.in_features % 128 != 0 or child.out_features % 128 != 0:
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, full_name, child))

    for parent, attr, _, linear in replacements:
        quantized = FlashInferMXFP8Linear.from_linear(
            linear,
            device=device,
            backend=backend,
            rows_per_chunk=rows_per_chunk,
            core_storage=core_storage,
        )
        setattr(parent, attr, quantized)
    return len(replacements)
