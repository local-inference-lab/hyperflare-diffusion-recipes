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


def mxfp8_rows_reference(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference for E4M3 rows with compact, per-32 UE8M0 scales."""
    if not source.numel() or source.shape[-1] % 32:
        raise ValueError("MXFP8 requires nonempty rows of 32-value blocks")
    blocks = source.float().reshape(-1, source.shape[-1] // 32, 32)
    peak = blocks.abs().amax(-1)
    exponent = torch.where(peak > 0, (peak / 448).log2().ceil(), 0).clamp(-127, 127)
    scales = (exponent + 127).byte().view(torch.float8_e8m0fnu)
    values = (blocks / scales.float().unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return values.flatten(1), scales


def _swizzle_scales(scales):
    rows, chunks = scales.shape
    storage = F.pad(scales.view(torch.uint8), (0, 0, 0, -rows % 128), value=127)
    return storage.view(1, -1, 4, 32, chunks // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().view(torch.float8_e8m0fnu)


def _encoded_nbytes(rows, width):
    # One byte per value and one scale per 32 values, with complete 128-row scale tiles.
    return rows * width + ((rows + 127) // 128) * 128 * (width // 32)


def _encoded_operands(rows, width, device, workspace=None):
    nbytes = _encoded_nbytes(rows, width)
    if workspace is None:
        workspace = torch.empty(nbytes, dtype=torch.uint8, device=device)
    elif (workspace.device != device or workspace.dtype != torch.uint8 or not workspace.is_contiguous()
          or workspace.shape != (nbytes,)):
        raise ValueError(f"encoded MXFP8 operands require {nbytes} contiguous workspace bytes on {device}")
    values = workspace[:rows * width].view(torch.float8_e4m3fn).view(rows, width)
    scales = workspace[rows * width:].view(torch.float8_e8m0fnu)
    return values, scales


def fused_adaln_mxfp8_quantize(x, scale, shift=None, *, eps=1e-6, workspace=None):
    """LayerNorm with per-example modulation, producing E4M3 rows and F8_128x4 scales."""
    if x.ndim != 3 or x.shape[-1] % 128 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("AdaLN requires contiguous BF16 [batch, tokens, width] with 128-aligned width")
    for tensor in (scale, shift):
        if tensor is not None and (tensor.shape != (x.size(0), 1, x.size(2)) or tensor.stride(-1) != 1
                                   or tensor.device != x.device or tensor.dtype != x.dtype):
            raise ValueError("AdaLN requires matching [batch, 1, width] modulation vectors")
    rows, width = x.shape[0] * x.shape[1], x.shape[2]
    if x.is_cuda:
        from .mxfp8_kernels import adaln_rows

        values, scales = _encoded_operands(rows, width, x.device, workspace)
        adaln_rows(x, scale, shift, eps, values, scales.view(torch.uint8))
        return values, scales
    modulated = F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale)
    if shift is not None:
        modulated = modulated + shift
    values, scales = mxfp8_rows_reference(modulated)
    scales = _swizzle_scales(scales).flatten()
    if workspace is None:
        return values, scales
    dst_values, dst_scales = _encoded_operands(rows, width, x.device, workspace)
    return dst_values.copy_(values), dst_scales.copy_(scales)


def fused_gated_residual(x, gate, update):
    """Keep the BF16 product rounding before the residual addition."""
    if (x.is_cuda and x.dtype == gate.dtype == update.dtype == torch.bfloat16 and x.ndim == 3
            and gate.shape == (x.shape[0], 1, x.shape[-1]) and x.shape == update.shape
            and x.is_contiguous() and update.is_contiguous() and gate.stride(-1) == 1):
        from .mxfp8_kernels import gated_residual

        return gated_residual(x, gate, update)
    return x + gate * update


def _reference_weight(source: torch.Tensor, columns: int):
    """Build the b12x weight layout for offline checks without invoking a CUDA operator."""
    from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    rows, padded = source.shape
    values, scales = mxfp8_rows_reference(source)
    mma = _swizzle_scales(scales).permute(3, 4, 1, 5, 2, 0)
    return MXFP8LinearWeight(MXFP8Rows(values, None, mma), columns, padded, rows)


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
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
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
        self._declared = False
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
        source = weight.detach().to(device=workspace_pool.device, dtype=torch.bfloat16).contiguous()
        if source.device.type == "cpu":
            packed = _reference_weight(F.pad(source, (0, -source.shape[1] % 128)), source.shape[1])
        else:
            packed = quantize_bf16_linear_as_mxfp8(source, core_storage=core_storage)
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
        if self._declared:
            raise RuntimeError(f"MXFP8 shape with {rows} rows has no finalized plan")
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
        # b12x takes the logical width and pads to the packed K during activation quantization.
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
    # Keep only names so each discarded BF16 matrix can be released before the next conversion.
    names = [
        name for name, child in module.named_modules()
        if name and isinstance(child, nn.Linear) and child.in_features % 32 == 0
        and (predicate is None or predicate(name, child))
    ]
    for name in names:
        module.set_submodule(name, MXFP8Linear.from_linear(
            module.get_submodule(name), workspace_pool=workspace_pool, core_storage=core_storage,
        ))
    return len(names)


def _projection_query(projection, rows, *, encoded):
    from b12x.gemm import blockscaled

    if encoded:
        return blockscaled.FixedBlockscaledQuery(
            recipe="mxfp8", call_kind="packed", max_rows=rows, expected_m=rows,
            in_features=projection.in_features, padded_in_features=projection.padded_in_features,
            out_features=projection.out_features, input_dtype="float8_e4m3fn", output_dtype="bfloat16",
            source_scale_form="swizzled",
        )
    return blockscaled.BlockscaledQuery(
        recipe="mxfp8", num_tokens=rows, in_features=projection.in_features,
        padded_in_features=projection.padded_in_features, out_features=projection.out_features,
        activation_mode="quantized", global_scale_kind="none", output_mode="provided",
        allow_bf16_atomic_reduction=projection.allow_bf16_atomic_reduction, workspace_form="provided",
    )


def _projection_request(session, plan, projection, name, scratch):
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall
    from ignition.preparation.tuning import benchmark_resource

    weight = projection.mxfp8_weight.weight
    query = plan.query
    encoded = isinstance(query, blockscaled.FixedBlockscaledQuery)

    def operands():
        if encoded:
            values, scales = _encoded_operands(query.max_rows, query.in_features, weight.values.device)
            values.view(torch.uint8).fill_(0x38)  # E4M3 unit values.
            scales.view(torch.uint8).fill_(127)
            return values, scales
        source = torch.ones((query.num_tokens, query.in_features), dtype=torch.bfloat16, device=weight.values.device)
        output = source.new_empty((query.num_tokens, query.out_features))
        return source, output

    def call(state):
        example = benchmark_resource(session, name, operands)
        if encoded:
            values, scales = example

            def run_encoded():
                return state.run_mxfp8(
                    values, weight.values, weight.scale_mma, source_scale=scales, out_dtype=torch.bfloat16, stream=None,
                )

            return PreparedCall(run=run_encoded, priming_owners=example)
        x, out = example
        workspace = scratch.reserve(state.required_workspace)

        def run():
            return state.run(x, weight.values, weight.scale_mma, None, out=out, workspace=workspace)

        return PreparedCall(run=run, output=out, priming_owners=(x, out, workspace))

    return plan.request(name=name, prepare_call=call, benchmark_call=call)


def declare_mxfp8_linears(session, catalog, scratch):
    """Declare each shape and activation format once and bind plans before graph warmup.

    The caller owns the session and candidate scratch. Without a session the linear
    builds a default plan from each actual warmup call.
    """
    if session is None:
        return
    from b12x.gemm import blockscaled
    from ignition.preparation.tuning import declare, register_finalizer

    requests = {}
    bindings = []
    for projection, capacities in catalog:
        packed = isinstance(projection, PackedMXFP8Linear) and projection.in_features % 128 == 0
        for rows in sorted(set(capacities), reverse=True):
            for encoded in ((False, True) if packed else (False,)):
                mode = "encoded" if encoded else projection.allow_bf16_atomic_reduction
                key = (rows, projection.out_features, projection.in_features, mode)
                if key not in requests:
                    query = _projection_query(projection, rows, encoded=encoded)
                    name = "diffusion.mxfp8." + ".".join(map(str, key))
                    requests[key] = _projection_request(session, blockscaled.plan(query), projection, name, scratch)
                cache = projection._encoded_plans if encoded else projection._plans
                bindings.append((projection, cache, rows, requests[key].plan))

    def bind():
        sizes = {}
        for req in requests.values():
            query = req.plan.query
            if isinstance(query, blockscaled.FixedBlockscaledQuery):
                sizes[req.plan] = _encoded_nbytes(query.max_rows, query.in_features)
            else:
                sizes[req.plan] = req.plan.memory_requirements().scratch_nbytes
        pool_sizes = {}
        for projection, _, _, plan in bindings:
            pool = projection.workspace_pool
            pool_sizes[pool] = max(pool_sizes.get(pool, 0), sizes[plan])
        for pool, nbytes in pool_sizes.items():
            pool.reserve(nbytes)
        for _, cache, rows, plan in bindings:
            cache[rows] = (plan, sizes[plan])

    if requests:
        declare(session, tuple(requests.values()))
        for projection, cache, _, _ in bindings:
            if cache:
                cache.clear()
            projection._declared = True
        register_finalizer(session, bind)


def mxfp8_aligned(linear: nn.Linear | MXFP8Linear) -> bool:
    return linear.in_features % 32 == 0 and linear.out_features % 32 == 0


@weight_container(("mxfp8_weight", "bias"))
class PackedMXFP8Linear(MXFP8Linear):
    """One blockscaled GEMM for projections with identical input rows."""

    widths: tuple[int, ...]

    @classmethod
    def pack(cls, *projections: nn.Linear, workspace_pool: MXFP8WorkspacePool):
        first = projections[0]
        if any(p.in_features != first.in_features or not mxfp8_aligned(p)
               or (p.bias is None) != (first.bias is None) for p in projections):
            raise ValueError("packed projections need aligned widths, equal inputs and matching bias policy")
        bias = None if first.bias is None else torch.cat([p.bias.detach() for p in projections])
        # Concatenating rows before conversion never moves a value across a scale block.
        packed = cls.from_bf16_tensor(
            torch.cat([p.weight.detach() for p in projections]), bias,
            workspace_pool=workspace_pool, core_storage=workspace_pool.core_storage,
        )
        packed.widths = tuple(p.out_features for p in projections)
        packed._encoded_plans = {}
        return packed

    def project(self, x: torch.Tensor, *, norm=None, scale=None, shift=None) -> tuple[torch.Tensor, ...]:
        if norm is None:
            return self(x).split(self.widths, dim=-1)
        if (not isinstance(norm, nn.LayerNorm) or norm.elementwise_affine or self.in_features % 128
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return self(_modulate(norm, x, scale, shift)).split(self.widths, dim=-1)
        from b12x.gemm import blockscaled

        if x.shape[-1] != self.in_features:
            raise ValueError(f"MXFP8Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        rows = x.numel() // self.in_features
        cached = self._encoded_plans.get(rows)
        if cached is None:
            if self._declared:
                raise RuntimeError(f"MXFP8 shape with {rows} rows has no finalized plan")
            plan = blockscaled.plan(_projection_query(self, rows, encoded=True))
            nbytes = _encoded_nbytes(rows, self.in_features)
            self.workspace_pool.reserve(nbytes)
            cached = self._encoded_plans[rows] = (plan, nbytes)
        plan, nbytes = cached
        # Fixed MXFP8 accepts the encoded operands, not a separate workspace argument.
        source = fused_adaln_mxfp8_quantize(
            x, scale, shift, eps=norm.eps, workspace=self.workspace_pool.buffer[:nbytes],
        )
        out = blockscaled.mm(source, self.mxfp8_weight, plan=plan, bias=self.bias)
        return out.view(*x.shape[:-1], self.out_features).split(self.widths, dim=-1)


class PackedGatedMLP(nn.Module):
    """SwiGLU with gate and up rows stored in activation order."""

    def __init__(self, gate_up: PackedMXFP8Linear, down: nn.Module):
        super().__init__()
        self.gate_up = gate_up
        self.down_proj = down

    def forward(self, x, *, norm=None, scale=None):
        gate, up = self.gate_up.project(x, norm=norm, scale=scale)
        return self.down_proj(F.silu(gate) * up)


def pack_mxfp8_qkv(attn, pool, *, added=False):
    names = ("add_q_proj", "add_k_proj", "add_v_proj") if added else ("to_q", "to_k", "to_v")
    projections = [getattr(attn, name, None) for name in names]
    if not all(isinstance(p, nn.Linear) and mxfp8_aligned(p) for p in projections):
        return
    packed = PackedMXFP8Linear.pack(*projections, workspace_pool=pool)
    setattr(attn, "to_added_qkv" if added else "to_qkv", packed)
    for name in names:
        delattr(attn, name)


def pack_mxfp8_gate_up(mlp, names, pool):
    gate, up, down = (getattr(mlp, name) for name in names)
    if not (mxfp8_aligned(gate) and mxfp8_aligned(up)):
        return mlp
    if gate.in_features != up.in_features or gate.out_features != up.out_features:
        raise ValueError("SwiGLU gate and up projections must have identical dimensions")
    return PackedGatedMLP(PackedMXFP8Linear.pack(gate, up, workspace_pool=pool), down)


def _modulate(norm, x, scale, shift):
    result = norm(x) * (1 + scale)
    return result if shift is None else result + shift


def project_qkv(attn, x, *, added=False, norm=None, scale=None, shift=None, kv_only=False):
    packed = getattr(attn, "to_added_qkv" if added else "to_qkv", None)
    if isinstance(packed, PackedMXFP8Linear):
        return packed.project(x, norm=norm, scale=scale, shift=shift)
    if norm is not None:
        x = _modulate(norm, x, scale, shift)
    if added:
        return attn.add_q_proj(x), attn.add_k_proj(x), attn.add_v_proj(x)
    return None if kv_only else attn.to_q(x), attn.to_k(x), attn.to_v(x)


def modulated_mlp(mlp, x, norm, scale):
    if isinstance(mlp, PackedGatedMLP):
        return mlp(x, norm=norm, scale=scale)
    return mlp(_modulate(norm, x, scale, None))


_LANGUAGE_PROJECTIONS = frozenset({
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
})


def quantize_diffusion_linears(
    params, encoder: nn.Module, *block_groups: nn.Module, device: torch.device, core_storage=None,
) -> MXFP8WorkspacePool | None:
    """Convert only retained decoder blocks and DiT projections before device placement."""
    if params.text_format != "mxfp8" and params.quantization != "mxfp8":
        return None
    pool = MXFP8WorkspacePool(device, core_storage=core_storage)
    if params.text_format == "mxfp8":
        quantize_module_linears_to_mxfp8(
            encoder.layers, workspace_pool=pool, core_storage=core_storage,
            predicate=lambda name, layer: name.partition(".")[2] in _LANGUAGE_PROJECTIONS
            and layer.out_features % 32 == 0,
        )
    if params.quantization == "mxfp8":
        for group in block_groups:
            for block in group:
                if hasattr(block, "attn"):
                    pack_mxfp8_qkv(block.attn, pool)
                    pack_mxfp8_qkv(block.attn, pool, added=True)
                    if hasattr(block, "ff") and isinstance(getattr(block.attn, "to_qkv", None), PackedMXFP8Linear):
                        block.attn.fused_projections = True
                    if hasattr(getattr(block, "img_mlp", None), "gate_layer"):
                        block.img_mlp = pack_mxfp8_gate_up(block.img_mlp, ("gate_layer", "proj", "out"), pool)
                elif hasattr(block, "attention"):
                    pack_mxfp8_qkv(block.attention, pool)
                    block.feed_forward = pack_mxfp8_gate_up(block.feed_forward, ("w1", "w3", "w2"), pool)
            quantize_module_linears_to_mxfp8(
                group, workspace_pool=pool, core_storage=core_storage,
                predicate=lambda name, layer: name.split(".")[1] in {
                    "attn", "attention", "img_mlp", "txt_mlp", "ff", "feed_forward",
                } and layer.out_features % 32 == 0,
            )
    return pool
