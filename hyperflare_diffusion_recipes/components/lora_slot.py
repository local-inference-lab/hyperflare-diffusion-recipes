# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-VA dynamic LoRA adapter slot pool for zero-recapture CUDA graphs.

Pre-allocates static-shape adapter slot pools ``lora_a: [S, R, K]`` and
``lora_b: [S, R, N]`` alongside device-resident ``slot_indices`` and
``lora_scales`` control tensors. Swapping active adapters, disabling LoRA, or
staging new safetensors weights into an idle slot mutates only existing device
buffers in-place, requiring zero CUDA-graph recapture.

When ``b12x.gemm._fused_lora_slot_epilogue`` is available on SM12x hardware,
each linear epilogue dispatches to the single-launch fused SM12x kernel;
otherwise an exact FP32-accumulated PyTorch fallback preserves identical
``slot < 0 | slot >= S | scale == 0.0`` bit-exact bypass semantics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

SUPPORTED_LORA_RANKS: tuple[int, ...] = (4, 8, 16, 32, 64)
MAX_LORA_SLOTS: int = 1024
MAX_LORA_FEATURES: int = 65536
DISABLED_LORA_SLOT: int = -1
SUPPORTED_LORA_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)

_A_SUFFIXES: tuple[str, ...] = (".lora_A.weight", ".lora_down.weight")
_B_SUFFIXES: tuple[str, ...] = (".lora_B.weight", ".lora_up.weight")
_ALPHA_SUFFIXES: tuple[str, ...] = (".alpha", ".lora_alpha")


def _record_numeric(tensor: torch.Tensor, *, core_storage: Any = None) -> None:
    """Register fixed-VA pool buffers with Ignition metadata when available."""
    if tensor.is_meta or tensor.numel() == 0:
        return
    try:
        from ignition.preparation.tensor_metadata import record_numeric_tensor
    except ImportError:
        record_numeric_tensor = None
    if record_numeric_tensor is not None:
        record_numeric_tensor(tensor)
    if core_storage is not None:
        numeric_storage = getattr(core_storage, "numeric_storage", None)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def _validate_positive_int(name: str, value: int, *, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an int in [1, {maximum}], got {value!r}")
    return value


def _validate_rank(rank: int) -> int:
    if type(rank) is not int or rank not in SUPPORTED_LORA_RANKS:
        raise ValueError(
            f"max_rank must be an int in {SUPPORTED_LORA_RANKS}, got {rank!r}"
        )
    return rank


def _validate_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in SUPPORTED_LORA_DTYPES:
        raise TypeError(f"dtype must be torch.bfloat16 or torch.float16, got {dtype!r}")
    return dtype


def _resolve_b12x_fused_op(
    device: torch.device | str | int | None = None,
) -> Any | None:
    """Return the b12x fused LoRA slot epilogue entrypoint if available and supported."""
    try:
        from b12x.gemm._fused_lora_slot_epilogue import (
            fused_lora_slot_epilogue,
            is_supported,
        )
    except ImportError:
        return None
    try:
        if not is_supported(device):
            return None
    except (RuntimeError, TypeError, ValueError):
        return None
    return fused_lora_slot_epilogue


def b12x_lora_slot_available(device: torch.device | str | int | None = None) -> bool:
    """Return whether the SM12x b12x fused LoRA slot epilogue is importable and supported."""
    return _resolve_b12x_fused_op(device) is not None


@dataclass(frozen=True)
class LoraLayerSpec:
    """Static geometry for one LoRA-enabled linear projection."""

    name: str
    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("layer name must be a non-empty string")
        _validate_positive_int(
            "in_features", self.in_features, maximum=MAX_LORA_FEATURES
        )
        _validate_positive_int(
            "out_features", self.out_features, maximum=MAX_LORA_FEATURES
        )


@dataclass(frozen=True)
class LoraSlotMetadata:
    """Host-side lifecycle metadata for one pre-allocated adapter slot."""

    slot_index: int
    adapter_id: str | None = None
    rank: int = 0
    alpha: float = 0.0
    generation: int = 0
    active_layers: tuple[str, ...] = ()

    @property
    def is_loaded(self) -> bool:
        return self.adapter_id is not None


def _torch_lora_slot_epilogue(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_indices: torch.Tensor,
    lora_scales: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated PyTorch fallback with NaN-safe disabled bypass."""
    rows, out_features = base_out.shape
    num_slots = lora_a.shape[0]
    in_place = out is not None and (
        out.data_ptr() == base_out.data_ptr()
        and out.dtype == base_out.dtype
        and out.shape == base_out.shape
        and out.stride() == base_out.stride()
    )
    if out is None:
        target = base_out.clone()
    elif in_place:
        target = out
    else:
        target = out
        target.copy_(base_out)

    if rows == 0:
        return target

    slots = (
        slot_indices.expand(rows) if slot_indices.shape[0] == 1 else slot_indices
    ).to(torch.int64)
    scales = (
        lora_scales.expand(rows) if lora_scales.shape[0] == 1 else lora_scales
    ).to(torch.float32)

    active_mask = (slots >= 0) & (slots < num_slots) & (scales != 0.0)
    active_rows = torch.nonzero(active_mask, as_tuple=False).flatten()
    if active_rows.numel() == 0:
        return target

    x_f32 = x.index_select(0, active_rows).to(torch.float32)
    base_f32 = base_out.index_select(0, active_rows).to(torch.float32)
    active_slots = slots.index_select(0, active_rows)
    active_scales = scales.index_select(0, active_rows).unsqueeze(1)

    a_sel = lora_a.index_select(0, active_slots).to(torch.float32)
    b_sel = lora_b.index_select(0, active_slots).to(torch.float32)
    hidden = (
        torch.bmm(x_f32.unsqueeze(1), a_sel.transpose(1, 2)).squeeze(1) * active_scales
    )
    delta = torch.bmm(hidden.unsqueeze(1), b_sel).squeeze(1)
    updated = (base_f32 + delta).to(base_out.dtype)
    if updated.shape != (active_rows.shape[0], out_features):
        raise RuntimeError("unexpected LoRA delta shape")
    target.index_copy_(0, active_rows, updated)
    return target


def _normalize_control_vector(
    tensor: torch.Tensor,
    *,
    name: str,
    expected_dtype: torch.dtype,
    device: torch.device,
    rows: int,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    if tensor.ndim != 1 or tensor.dtype != expected_dtype:
        raise ValueError(
            f"{name} must be a rank-1 {expected_dtype} tensor, got shape={tuple(tensor.shape)} dtype={tensor.dtype}"
        )
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")
    if rows == 0:
        if tensor.shape[0] not in (0, 1, orig_shape[0]):
            raise ValueError(
                f"{name} length {tensor.shape[0]} incompatible with empty input shape {orig_shape}"
            )
        return tensor
    if tensor.shape[0] in (1, rows):
        return tensor
    if len(orig_shape) == 3 and tensor.shape[0] == orig_shape[0]:
        return tensor.repeat_interleave(orig_shape[1]).contiguous()
    raise ValueError(
        f"{name} length {tensor.shape[0]} must be 1, {rows}"
        + (f", or batch size {orig_shape[0]}" if len(orig_shape) == 3 else "")
    )


def apply_lora_slot_epilogue(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_indices: torch.Tensor,
    lora_scales: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_pdl: bool | None = None,
    prefer_b12x: bool = True,
) -> torch.Tensor:
    """Apply ``base_out + scale * ((x @ A[slot]^T) @ B[slot])`` for 2-D or 3-D tensors.

    Requires contiguous ``[M, N]`` or ``[B, S, N]`` activations (flattening
    leading batch/sequence dimensions via zero-copy ``.view(...)``) and
    dispatches to the SM12x b12x fused kernel when available on CUDA, falling
    back to exact PyTorch math on CPU or when b12x is unavailable.
    """
    if base_out.ndim not in (2, 3):
        raise ValueError(
            f"base_out must be rank 2 or 3, got shape {tuple(base_out.shape)}"
        )
    _validate_dtype(base_out.dtype)
    if not base_out.is_contiguous():
        raise ValueError("base_out must be contiguous")
    if x.ndim != base_out.ndim or x.shape[:-1] != base_out.shape[:-1]:
        raise ValueError(
            f"x leading dimensions {tuple(x.shape[:-1])} must match base_out {tuple(base_out.shape[:-1])}"
        )
    if (
        x.dtype != base_out.dtype
        or x.device != base_out.device
        or not x.is_contiguous()
    ):
        raise ValueError("x must be contiguous with matching dtype and device")
    if out is not None and (
        out.shape != base_out.shape
        or out.dtype != base_out.dtype
        or out.device != base_out.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous with matching shape, dtype, and device"
        )

    in_features = x.shape[-1]
    out_features = base_out.shape[-1]
    if lora_a.ndim != 3 or lora_b.ndim != 3:
        raise ValueError("lora_a and lora_b must be rank-3 tensors")
    num_slots, rank, a_in = lora_a.shape
    if lora_b.shape != (num_slots, rank, out_features) or a_in != in_features:
        raise ValueError(
            f"lora_a {tuple(lora_a.shape)} and lora_b {tuple(lora_b.shape)} incompatible "
            f"with in_features={in_features}, out_features={out_features}"
        )
    _validate_positive_int("num_slots", num_slots, maximum=MAX_LORA_SLOTS)
    _validate_rank(rank)
    for name, tensor in (("lora_a", lora_a), ("lora_b", lora_b)):
        if (
            tensor.dtype != base_out.dtype
            or tensor.device != base_out.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous with matching dtype and device"
            )

    orig_shape = base_out.shape
    if base_out.ndim == 3:
        rows = orig_shape[0] * orig_shape[1]
        base_2d = base_out.view(rows, orig_shape[2])
        x_2d = x.view(rows, x.shape[2])
        out_2d = None if out is None else out.view(rows, orig_shape[2])
    else:
        rows = orig_shape[0]
        base_2d = base_out
        x_2d = x
        out_2d = out

    slots_1d = _normalize_control_vector(
        slot_indices,
        name="slot_indices",
        expected_dtype=torch.int32,
        device=base_out.device,
        rows=rows,
        orig_shape=orig_shape,
    )
    scales_1d = _normalize_control_vector(
        lora_scales,
        name="lora_scales",
        expected_dtype=torch.float32,
        device=base_out.device,
        rows=rows,
        orig_shape=orig_shape,
    )

    fused_op = (
        _resolve_b12x_fused_op(base_2d.device)
        if (prefer_b12x and base_2d.is_cuda)
        else None
    )
    if fused_op is not None:
        result_2d = fused_op(
            base_2d,
            x_2d,
            lora_a,
            lora_b,
            slots_1d,
            scales_1d,
            out=out_2d,
            use_pdl=use_pdl,
        )
    else:
        result_2d = _torch_lora_slot_epilogue(
            base_2d,
            x_2d,
            lora_a,
            lora_b,
            slots_1d,
            scales_1d,
            out=out_2d,
        )

    if base_out.ndim == 3:
        return result_2d.view(orig_shape)
    return result_2d


class LoraLayerSlotBuffer:
    """Fixed-VA ``lora_a [S, R, K]`` and ``lora_b [S, R, N]`` pool for one projection."""

    def __init__(
        self,
        spec: LoraLayerSpec,
        *,
        num_slots: int,
        max_rank: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        core_storage: Any = None,
    ) -> None:
        self.spec = spec
        self.num_slots = _validate_positive_int(
            "num_slots", num_slots, maximum=MAX_LORA_SLOTS
        )
        self.max_rank = _validate_rank(max_rank)
        self.dtype = _validate_dtype(dtype)
        self.device = torch.device(device)
        self.lora_a = torch.zeros(
            (self.num_slots, self.max_rank, spec.in_features),
            dtype=self.dtype,
            device=self.device,
        )
        self.lora_b = torch.zeros(
            (self.num_slots, self.max_rank, spec.out_features),
            dtype=self.dtype,
            device=self.device,
        )
        _record_numeric(self.lora_a, core_storage=core_storage)
        _record_numeric(self.lora_b, core_storage=core_storage)

    @property
    def a_data_ptr(self) -> int:
        return int(self.lora_a.data_ptr())

    @property
    def b_data_ptr(self) -> int:
        return int(self.lora_b.data_ptr())

    @property
    def nbytes(self) -> int:
        return int(self.lora_a.nbytes + self.lora_b.nbytes)

    def clear_slot(self, slot_index: int) -> None:
        """Zero one adapter slot in-place without changing buffer addresses."""
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be in [0, {self.num_slots}), got {slot_index!r}"
            )
        self.lora_a[slot_index].zero_()
        self.lora_b[slot_index].zero_()

    def validate_slot_inputs(
        self,
        slot_index: int,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        *,
        alpha: float | None = None,
        b_transposed: bool = False,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Validate weight tensors and alpha before mutating any device buffers."""
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be in [0, {self.num_slots}), got {slot_index!r}"
            )
        if weight_a.ndim != 2 or weight_b.ndim != 2:
            raise ValueError("weight_a and weight_b must be 2-D tensors")
        rank, in_features = weight_a.shape
        if in_features != self.spec.in_features:
            raise ValueError(
                f"layer {self.spec.name!r} weight_a in_features {in_features} != {self.spec.in_features}"
            )
        if not 1 <= rank <= self.max_rank:
            raise ValueError(
                f"layer {self.spec.name!r} adapter rank {rank} exceeds pool max_rank {self.max_rank}"
            )
        b_mat = weight_b if b_transposed else weight_b.transpose(0, 1)
        if b_mat.shape != (rank, self.spec.out_features):
            raise ValueError(
                f"layer {self.spec.name!r} weight_b shape {tuple(weight_b.shape)} incompatible "
                f"with rank={rank}, out_features={self.spec.out_features} (b_transposed={b_transposed})"
            )
        if alpha is not None:
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
                raise TypeError("alpha must be a finite real scalar or None")
            if not math.isfinite(alpha):
                raise ValueError(f"alpha must be finite, got {alpha!r}")
        return int(rank), weight_a.detach(), b_mat.detach()

    def load_slot(
        self,
        slot_index: int,
        weight_a: torch.Tensor,
        weight_b: torch.Tensor,
        *,
        alpha: float | None = None,
        b_transposed: bool = False,
        non_blocking: bool = False,
    ) -> int:
        """Copy LoRA weights into ``slot_index`` in-place, returning the loaded rank.

        ``weight_a`` must have shape ``[r, in_features]``. By default ``weight_b``
        uses the Diffusers/PEFT layout ``[out_features, r]`` and is transposed to
        ``[r, out_features]`` for coalesced SM12x loads; set ``b_transposed=True``
        when ``weight_b`` is already ``[r, out_features]``. When ``alpha`` is
        provided, the standard ``alpha / r`` factor is folded into ``lora_b`` so
        mixed-rank adapters share a uniform runtime scale knob.
        """
        rank, a_src, b_src = self.validate_slot_inputs(
            slot_index,
            weight_a,
            weight_b,
            alpha=alpha,
            b_transposed=b_transposed,
        )
        if alpha is not None:
            scale_factor = float(alpha) / float(rank)
            b_src = b_src.to(torch.float32) * scale_factor

        a_cast = a_src.to(dtype=self.dtype).contiguous()
        b_cast = b_src.to(dtype=self.dtype).contiguous()

        self.lora_a[slot_index, :rank].copy_(a_cast, non_blocking=non_blocking)
        self.lora_b[slot_index, :rank].copy_(b_cast, non_blocking=non_blocking)
        if rank < self.max_rank:
            self.lora_a[slot_index, rank:].zero_()
            self.lora_b[slot_index, rank:].zero_()
        return rank


def _extract_layer_weights(
    state_dict: Mapping[str, torch.Tensor],
    layer_names: set[str],
) -> tuple[
    dict[str, tuple[torch.Tensor, torch.Tensor, float | None]],
    list[str],
]:
    """Parse Diffusers/PEFT LoRA A/B/alpha tensors keyed by layer name."""
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    alpha_map: dict[str, float] = {}
    unknown_keys: list[str] = []

    for raw_key, tensor in state_dict.items():
        matched = False
        for suffix in _A_SUFFIXES:
            if raw_key.endswith(suffix):
                prefix = raw_key[: -len(suffix)]
                if prefix in layer_names:
                    a_map[prefix] = tensor
                    matched = True
                break
        if matched:
            continue
        for suffix in _B_SUFFIXES:
            if raw_key.endswith(suffix):
                prefix = raw_key[: -len(suffix)]
                if prefix in layer_names:
                    b_map[prefix] = tensor
                    matched = True
                break
        if matched:
            continue
        for suffix in _ALPHA_SUFFIXES:
            if raw_key.endswith(suffix):
                prefix = raw_key[: -len(suffix)]
                if prefix in layer_names:
                    alpha_map[prefix] = float(tensor.detach().reshape(()).item())
                    matched = True
                break
        if not matched:
            unknown_keys.append(raw_key)

    incomplete = set(a_map) ^ set(b_map)
    if incomplete:
        missing_desc = ", ".join(sorted(incomplete))
        raise ValueError(
            f"incomplete LoRA A/B weight pair for layer(s): {missing_desc}"
        )

    parsed: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]] = {}
    for layer_name in sorted(a_map):
        parsed[layer_name] = (
            a_map[layer_name],
            b_map[layer_name],
            alpha_map.get(layer_name),
        )
    return parsed, unknown_keys


class LoraAdapterPool:
    """Multi-layer fixed-VA LoRA slot pool with zero-recapture CUDA graph switching."""

    def __init__(
        self,
        layer_specs: Sequence[LoraLayerSpec],
        *,
        num_slots: int,
        max_rank: int,
        batch_capacity: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        core_storage: Any = None,
    ) -> None:
        if not layer_specs:
            raise ValueError("layer_specs must contain at least one LoraLayerSpec")
        self.num_slots = _validate_positive_int(
            "num_slots", num_slots, maximum=MAX_LORA_SLOTS
        )
        self.max_rank = _validate_rank(max_rank)
        self.batch_capacity = _validate_positive_int(
            "batch_capacity", batch_capacity, maximum=MAX_LORA_FEATURES
        )
        self.dtype = _validate_dtype(dtype)
        self.device = torch.device(device)

        buffers: dict[str, LoraLayerSlotBuffer] = {}
        for spec in layer_specs:
            if spec.name in buffers:
                raise ValueError(f"duplicate LoraLayerSpec name {spec.name!r}")
            buffers[spec.name] = LoraLayerSlotBuffer(
                spec,
                num_slots=self.num_slots,
                max_rank=self.max_rank,
                dtype=self.dtype,
                device=self.device,
                core_storage=core_storage,
            )
        self._layers = buffers
        self.slot_indices = torch.full(
            (self.batch_capacity,),
            DISABLED_LORA_SLOT,
            dtype=torch.int32,
            device=self.device,
        )
        self.lora_scales = torch.zeros(
            (self.batch_capacity,),
            dtype=torch.float32,
            device=self.device,
        )
        _record_numeric(self.slot_indices, core_storage=core_storage)
        _record_numeric(self.lora_scales, core_storage=core_storage)

        self._metadata: list[LoraSlotMetadata] = [
            LoraSlotMetadata(slot_index=idx) for idx in range(self.num_slots)
        ]
        self._active_slots: set[int] = set()

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(self._layers)

    @property
    def active_slots(self) -> frozenset[int]:
        return frozenset(self._active_slots)

    def layer(self, layer_name: str) -> LoraLayerSlotBuffer:
        try:
            return self._layers[layer_name]
        except KeyError as exc:
            raise KeyError(f"unknown LoRA layer {layer_name!r}") from exc

    def metadata(self, slot_index: int) -> LoraSlotMetadata:
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be in [0, {self.num_slots}), got {slot_index!r}"
            )
        return self._metadata[slot_index]

    def find_idle_slot(self) -> int | None:
        """Return an unoccupied non-active slot, or a loaded non-active eviction slot."""
        for idx, meta in enumerate(self._metadata):
            if not meta.is_loaded and idx not in self._active_slots:
                return idx
        for idx in range(self.num_slots):
            if idx not in self._active_slots:
                return idx
        return None

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        tensors: list[torch.Tensor] = [self.slot_indices, self.lora_scales]
        for buf in self._layers.values():
            tensors.append(buf.lora_a)
            tensors.append(buf.lora_b)
        return tuple(tensors)

    def total_bytes(self) -> int:
        return int(sum(t.nbytes for t in self.numeric_tensors()))

    def load_adapter_dict(
        self,
        slot_index: int,
        adapter_id: str,
        state_dict: Mapping[str, torch.Tensor],
        *,
        alpha: float | None = None,
        allow_partial: bool = True,
        allow_unknown_keys: bool = True,
        allow_overwrite_active: bool = False,
        b_transposed: bool = False,
        non_blocking: bool = False,
    ) -> LoraSlotMetadata:
        """Stage a LoRA state dict into fixed-VA ``slot_index`` without reallocating."""
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be in [0, {self.num_slots}), got {slot_index!r}"
            )
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            raise ValueError("adapter_id must be a non-empty string")
        if slot_index in self._active_slots and not allow_overwrite_active:
            raise RuntimeError(
                f"refusing to overwrite active slot {slot_index}; stage into an idle slot "
                "or disable/switch active rows first"
            )

        parsed, unknown_keys = _extract_layer_weights(state_dict, set(self._layers))
        if unknown_keys and not allow_unknown_keys:
            raise ValueError(
                f"unexpected LoRA keys not matching pool layers: {unknown_keys[:5]}"
            )
        if not parsed:
            raise ValueError("state_dict contains no matching LoRA layer pairs")
        if not allow_partial and set(parsed) != set(self._layers):
            missing = sorted(set(self._layers) - set(parsed))
            raise ValueError(
                f"state_dict missing layers with allow_partial=False: {missing}"
            )

        # Validate all parsed layers BEFORE clearing or copying any buffer so
        # a validation error never leaves the slot half-mutated.
        validated_alphas: dict[str, float | None] = {}
        for name, (w_a, w_b, key_alpha) in parsed.items():
            layer_alpha = alpha if alpha is not None else key_alpha
            self._layers[name].validate_slot_inputs(
                slot_index,
                w_a,
                w_b,
                alpha=layer_alpha,
                b_transposed=b_transposed,
            )
            validated_alphas[name] = layer_alpha

        # Clear layers absent from this adapter so prior slot weights never leak.
        for name, buf in self._layers.items():
            if name not in parsed:
                buf.clear_slot(slot_index)

        loaded_ranks: list[int] = []
        effective_alpha = 0.0
        for name, (w_a, w_b, _key_alpha) in parsed.items():
            layer_alpha = validated_alphas[name]
            loaded_rank = self._layers[name].load_slot(
                slot_index,
                w_a,
                w_b,
                alpha=layer_alpha,
                b_transposed=b_transposed,
                non_blocking=non_blocking,
            )
            loaded_ranks.append(loaded_rank)
            if layer_alpha is not None:
                effective_alpha = float(layer_alpha)

        prev = self._metadata[slot_index]
        meta = LoraSlotMetadata(
            slot_index=slot_index,
            adapter_id=adapter_id,
            rank=max(loaded_ranks),
            alpha=effective_alpha,
            generation=prev.generation + 1,
            active_layers=tuple(sorted(parsed)),
        )
        self._metadata[slot_index] = meta
        return meta

    def load_safetensors(
        self,
        slot_index: int,
        adapter_id: str,
        path: str | Path,
        *,
        alpha: float | None = None,
        allow_partial: bool = True,
        allow_unknown_keys: bool = True,
        allow_overwrite_active: bool = False,
        b_transposed: bool = False,
        non_blocking: bool = False,
    ) -> LoraSlotMetadata:
        """Load a LoRA ``.safetensors`` checkpoint into fixed-VA ``slot_index``."""
        from safetensors.torch import load_file

        state_dict = load_file(str(path), device="cpu")
        return self.load_adapter_dict(
            slot_index,
            adapter_id,
            state_dict,
            alpha=alpha,
            allow_partial=allow_partial,
            allow_unknown_keys=allow_unknown_keys,
            allow_overwrite_active=allow_overwrite_active,
            b_transposed=b_transposed,
            non_blocking=non_blocking,
        )

    def unload_slot(
        self, slot_index: int, *, allow_unload_active: bool = False
    ) -> LoraSlotMetadata:
        """Zero all layer tensors for ``slot_index`` and mark the slot idle."""
        if type(slot_index) is not int or not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be in [0, {self.num_slots}), got {slot_index!r}"
            )
        if slot_index in self._active_slots and not allow_unload_active:
            raise RuntimeError(
                f"refusing to unload active slot {slot_index}; disable or switch first"
            )
        for buf in self._layers.values():
            buf.clear_slot(slot_index)
        prev = self._metadata[slot_index]
        meta = LoraSlotMetadata(
            slot_index=slot_index,
            adapter_id=None,
            rank=0,
            alpha=0.0,
            generation=prev.generation + 1,
            active_layers=(),
        )
        self._metadata[slot_index] = meta
        return meta

    def select_slot(
        self,
        slot_index: int,
        *,
        scale: float = 1.0,
    ) -> None:
        """Select one uniform slot and scale across the pool in-place (zero recapture)."""
        if type(slot_index) is not int:
            raise TypeError(f"slot_index must be an int, got {slot_index!r}")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise TypeError(f"scale must be a finite real scalar, got {scale!r}")
        if not math.isfinite(scale):
            raise ValueError(f"scale must be finite, got {scale!r}")
        if slot_index != DISABLED_LORA_SLOT and not 0 <= slot_index < self.num_slots:
            raise ValueError(
                f"slot_index must be {DISABLED_LORA_SLOT} or in [0, {self.num_slots}), got {slot_index}"
            )

        self.slot_indices.fill_(slot_index)
        self.lora_scales.fill_(float(scale))
        if slot_index >= 0 and scale != 0.0:
            self._active_slots = {slot_index}
        else:
            self._active_slots = set()

    def select_batch_slots(
        self,
        slot_indices: Sequence[int],
        lora_scales: Sequence[float],
    ) -> None:
        """Update per-row ``slot_indices`` and ``lora_scales`` in-place (zero recapture)."""
        if (
            len(slot_indices) != self.batch_capacity
            or len(lora_scales) != self.batch_capacity
        ):
            raise ValueError(
                f"expected length {self.batch_capacity}, got "
                f"slots={len(slot_indices)} scales={len(lora_scales)}"
            )
        active: set[int] = set()
        for slot, scale in zip(slot_indices, lora_scales, strict=True):
            if type(slot) is not int:
                raise TypeError(f"slot index must be an int, got {slot!r}")
            if slot != DISABLED_LORA_SLOT and not 0 <= slot < self.num_slots:
                raise ValueError(
                    f"slot index must be {DISABLED_LORA_SLOT} or in [0, {self.num_slots}), got {slot}"
                )
            if isinstance(scale, bool) or not isinstance(scale, (int, float)):
                raise TypeError(f"scale must be a real scalar, got {scale!r}")
            if not math.isfinite(scale):
                raise ValueError(f"scale must be finite, got {scale!r}")
            if slot >= 0 and scale != 0.0:
                active.add(slot)

        slot_src = torch.tensor(list(slot_indices), dtype=torch.int32)
        scale_src = torch.tensor([float(s) for s in lora_scales], dtype=torch.float32)
        # Keep synchronous copy for temporary pageable CPU staging tensors.
        self.slot_indices.copy_(slot_src, non_blocking=False)
        self.lora_scales.copy_(scale_src, non_blocking=False)
        self._active_slots = active

    def disable(self) -> None:
        """Disable all LoRA slots in-place, activating the zero-touch fast bypass."""
        self.select_slot(DISABLED_LORA_SLOT, scale=0.0)

    def apply_layer(
        self,
        layer_name: str,
        base_out: torch.Tensor,
        x: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        use_pdl: bool | None = None,
        prefer_b12x: bool = True,
    ) -> torch.Tensor:
        """Apply the active LoRA slot for ``layer_name`` onto ``base_out``."""
        buf = self.layer(layer_name)
        return apply_lora_slot_epilogue(
            base_out,
            x,
            buf.lora_a,
            buf.lora_b,
            self.slot_indices,
            self.lora_scales,
            out=out,
            use_pdl=use_pdl,
            prefer_b12x=prefer_b12x,
        )


class LoraSlotLinear(nn.Module):
    """CUDA-graph-safe wrapper combining a base linear projection with a LoRA slot pool."""

    def __init__(
        self,
        base_linear: nn.Module,
        *,
        pool: LoraAdapterPool,
        layer_name: str,
        in_place: bool = True,
        use_pdl: bool | None = None,
        prefer_b12x: bool = True,
    ) -> None:
        super().__init__()
        pool.layer(layer_name)
        self.base_linear = base_linear
        self.pool = pool
        self.layer_name = layer_name
        self.in_place = bool(in_place)
        self.use_pdl = use_pdl
        self.prefer_b12x = bool(prefer_b12x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        return self.pool.apply_layer(
            self.layer_name,
            base_out,
            x,
            out=base_out if self.in_place else None,
            use_pdl=self.use_pdl,
            prefer_b12x=self.prefer_b12x,
        )


__all__ = [
    "DISABLED_LORA_SLOT",
    "MAX_LORA_FEATURES",
    "MAX_LORA_SLOTS",
    "SUPPORTED_LORA_DTYPES",
    "SUPPORTED_LORA_RANKS",
    "LoraAdapterPool",
    "LoraLayerSlotBuffer",
    "LoraLayerSpec",
    "LoraSlotLinear",
    "LoraSlotMetadata",
    "apply_lora_slot_epilogue",
    "b12x_lora_slot_available",
]
