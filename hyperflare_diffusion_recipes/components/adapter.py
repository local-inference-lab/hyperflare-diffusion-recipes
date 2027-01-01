# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline preparation and signed core export for diffusion LoRA and LoKR adapters."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
from typing import Any
import zlib

from ignition.errors import PreparationError, UsageError
from ignition.preparation import contract as contract_mod
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import (
    AliasedFixedVaGuard,
    CoreStorage,
    choose_disjoint_device_window,
)
from ignition.preparation.execution import GraphSignature, PreparedExecution
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.persistent import persistent_empty, tensor_from_pointer
from ignition.preparation.prepared_weights import PreparedWeightImporter, PreparedWeightViewSpec
import torch

_FLOAT_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

_FP8_E4M3_MAX = 448.0
_MXFP8_SCALE_VEC_SIZE = 32
_MXFP8_ROW_TILE = 128
_MXFP8_K_TILE = 4
_NVFP4_SCALE_VEC_SIZE = 16
_NVFP4_MIN_AMAX = 1e-8
_QUANT_VIEW_SUFFIXES: tuple[tuple[str, str, bool], ...] = (
    (".values", "values", False),
    (".scale_mma", "scale_mma", False),
    (".global_scale", "global_scale", False),
    (".activation_global_scale", "activation_global_scale", False),
    (".weight_values", "values", True),
    (".weight_scales", "scale_mma", True),
)
_MXFP8_AUX_SUFFIXES: tuple[str, ...] = (".scale_rows", ".values_tiled")
_QUANT_CONTAINER_SUFFIXES: tuple[str, ...] = (
    ".mxfp8_weight.weight",
    ".mxfp8_weight",
    ".nvfp4_weight.weight",
    ".nvfp4_weight",
    ".weight",
)

_COMPONENT_PREFIX_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dit.", ("transformer.", "diffusion_model.", "unet.", "model.diffusion_model.", "")),
    ("transformer.", ("dit.", "diffusion_model.", "unet.", "")),
    ("text_encoder.", ("te.", "te1.", "text_encoder_1.")),
    ("text_encoder_2.", ("te2.",)),
)

_KOHYA_PREFIXES: tuple[tuple[str, str], ...] = (
    ("lora_transformer_", "dit."),
    ("lora_unet_", "dit."),
    ("lycoris_", "dit."),
    ("lora_te1_", "text_encoder."),
    ("lora_te2_", "text_encoder_2."),
    ("lora_te_", "text_encoder."),
)


@dataclass(frozen=True)
class LoraPatch:
    """Normalized low-rank additive weight delta `alpha_scale * (B @ A)`."""

    target_key: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    alpha_scale: float

    @property
    def delta_shape(self) -> tuple[int, ...]:
        if self.lora_b.ndim == 2 and self.lora_a.ndim == 2:
            return (int(self.lora_b.shape[0]), int(self.lora_a.shape[1]))
        if self.lora_b.ndim == 4 and self.lora_a.ndim == 4:
            return (
                int(self.lora_b.shape[0]),
                int(self.lora_a.shape[1]),
                int(self.lora_a.shape[2]),
                int(self.lora_a.shape[3]),
            )
        raise ValueError(
            f"unsupported LoRA tensor ranks for {self.target_key!r}: "
            f"A={tuple(self.lora_a.shape)}, B={tuple(self.lora_b.shape)}"
        )


@dataclass(frozen=True)
class LokrPatch:
    """Normalized Kronecker-product additive weight delta `alpha_scale * kron(W1, W2)`."""

    target_key: str
    w1: torch.Tensor | None
    w1_a: torch.Tensor | None
    w1_b: torch.Tensor | None
    w2: torch.Tensor | None
    w2_a: torch.Tensor | None
    w2_b: torch.Tensor | None
    t2: torch.Tensor | None
    alpha_scale: float

    @property
    def w1_shape(self) -> tuple[int, int]:
        if self.w1 is not None:
            return (int(self.w1.shape[0]), int(self.w1.shape[1]))
        assert self.w1_a is not None and self.w1_b is not None
        return (int(self.w1_a.shape[0]), int(self.w1_b.shape[1]))

    @property
    def w2_shape(self) -> tuple[int, ...]:
        if self.w2 is not None:
            return tuple(int(d) for d in self.w2.shape)
        if self.t2 is not None:
            assert self.w2_a is not None and self.w2_b is not None
            return (
                int(self.w2_a.shape[0]),
                int(self.w2_b.shape[0]),
                int(self.t2.shape[2]),
                int(self.t2.shape[3]),
            )
        assert self.w2_a is not None and self.w2_b is not None
        return (int(self.w2_a.shape[0]), int(self.w2_b.shape[1]))

    @property
    def delta_shape(self) -> tuple[int, ...]:
        m1, n1 = self.w1_shape
        w2_s = self.w2_shape
        if len(w2_s) == 2:
            return (m1 * w2_s[0], n1 * w2_s[1])
        if len(w2_s) == 4:
            return (m1 * w2_s[0], n1 * w2_s[1], w2_s[2], w2_s[3])
        raise ValueError(
            f"unsupported LoKR W2 rank for {self.target_key!r}: W1={self.w1_shape}, W2={w2_s}"
        )


AdapterPatch = LoraPatch | LokrPatch


@dataclass(frozen=True)
class BaseWeightSpan:
    """One verified fixed-VA byte span inside a base core allocation."""

    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int


@dataclass(frozen=True)
class MatchedMxfp8Target:
    """Paired packed MXFP8 (`values` + `scale_mma`) base-weight metadata."""

    values_view: Mapping[str, Any]
    scale_mma_view: Mapping[str, Any]
    scale_mma_span: BaseWeightSpan
    in_features: int
    padded_in_features: int
    out_features: int


@dataclass(frozen=True)
class MatchedNvfp4Target:
    """Grouped packed NVFP4 (`values` + `scale_mma` + `global_scale`) base-weight metadata."""

    values_view: Mapping[str, Any]
    scale_mma_view: Mapping[str, Any]
    scale_mma_span: BaseWeightSpan
    global_scale_span: BaseWeightSpan
    in_features: int
    padded_in_features: int
    out_features: int


@dataclass(frozen=True)
class MatchedPatch:
    """Adapter patch bound to one verified dense, MXFP8, or NVFP4 base core weight."""

    patch: AdapterPatch
    view: Mapping[str, Any]
    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    mxfp8: MatchedMxfp8Target | None = None
    nvfp4: MatchedNvfp4Target | None = None

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        primary = BaseWeightSpan(
            allocation_name=self.allocation_name,
            allocation_fixed_va=self.allocation_fixed_va,
            byte_offset=self.byte_offset,
            byte_length=self.byte_length,
            base_va=self.base_va,
        )
        if self.mxfp8 is not None:
            return (primary, self.mxfp8.scale_mma_span)
        if self.nvfp4 is not None:
            return (primary, self.nvfp4.scale_mma_span, self.nvfp4.global_scale_span)
        return (primary,)


def _strip_peft_wrappers(key: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return key


def _split_adapter_tensor_key(raw_key: str) -> tuple[str, str]:
    """Classify one safetensors key into `(module_key, role)`."""
    key = _strip_peft_wrappers(raw_key)
    patterns: tuple[tuple[str, str], ...] = (
        (r"\.lora_A(?:\.[^.]+)?\.weight$", "lora_a"),
        (r"\.lora_B(?:\.[^.]+)?\.weight$", "lora_b"),
        (r"\.lora_down(?:\.[^.]+)?\.weight$", "lora_a"),
        (r"\.lora_up(?:\.[^.]+)?\.weight$", "lora_b"),
        (r"\.lokr_w1$", "lokr_w1"),
        (r"\.lokr_w1_a$", "lokr_w1_a"),
        (r"\.lokr_w1_b$", "lokr_w1_b"),
        (r"\.lokr_w2$", "lokr_w2"),
        (r"\.lokr_w2_a$", "lokr_w2_a"),
        (r"\.lokr_w2_b$", "lokr_w2_b"),
        (r"\.lokr_t2$", "lokr_t2"),
        (r"\.alpha$", "alpha"),
    )
    for pattern, role in patterns:
        match = re.search(pattern, key)
        if match is not None:
            return key[: match.start()], role
    raise UsageError(f"unsupported adapter tensor key {raw_key!r}")


def parse_adapter_state_dict(
    tensors: Mapping[str, torch.Tensor],
    *,
    default_alpha: float | None = None,
) -> list[AdapterPatch]:
    """Parse LoRA and LoKR tensors into normalized additive patch descriptors."""
    if default_alpha is not None and not math.isfinite(default_alpha):
        raise UsageError(f"adapter metadata alpha must be finite, got {default_alpha!r}")
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in sorted(tensors.items()):
        module_key, role = _split_adapter_tensor_key(raw_key)
        bucket = grouped.setdefault(module_key, {})
        if role in bucket:
            raise UsageError(f"duplicate adapter tensor role {role!r} for module {module_key!r}")
        bucket[role] = tensor

    patches: list[AdapterPatch] = []
    for module_key, roles in sorted(grouped.items()):
        alpha_tensor = roles.pop("alpha", None)
        alpha_val = float(alpha_tensor.item()) if alpha_tensor is not None else default_alpha
        if alpha_val is not None and not math.isfinite(alpha_val):
            raise UsageError(f"adapter alpha for {module_key!r} must be finite")

        role_names = set(roles.keys())
        if role_names == {"lora_a", "lora_b"}:
            lora_a = roles["lora_a"]
            lora_b = roles["lora_b"]
            if lora_a.ndim not in (2, 4) or lora_a.ndim != lora_b.ndim:
                raise UsageError(
                    f"LoRA {module_key!r} expects matching 2D or 4D tensors, got "
                    f"A={tuple(lora_a.shape)} and B={tuple(lora_b.shape)}"
                )
            rank = int(lora_a.shape[0])
            if rank <= 0 or int(lora_b.shape[1]) != rank:
                raise UsageError(
                    f"LoRA {module_key!r} rank mismatch: A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
                )
            if lora_b.ndim == 4 and tuple(lora_b.shape[2:]) != (1, 1):
                raise UsageError(
                    f"4D LoRA {module_key!r} expects B kernel shape (1, 1), got {tuple(lora_b.shape)}"
                )
            scale = 1.0 if alpha_val is None else (alpha_val / float(rank))
            patches.append(LoraPatch(module_key, lora_a, lora_b, scale))
            continue

        lokr_allowed = {"lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2"}
        if role_names and role_names <= lokr_allowed:
            w1 = roles.get("lokr_w1")
            w1_a = roles.get("lokr_w1_a")
            w1_b = roles.get("lokr_w1_b")
            w2 = roles.get("lokr_w2")
            w2_a = roles.get("lokr_w2_a")
            w2_b = roles.get("lokr_w2_b")
            t2 = roles.get("lokr_t2")

            if (w1 is None) == (w1_a is None and w1_b is None):
                raise UsageError(f"LoKR {module_key!r} must provide either lokr_w1 or (lokr_w1_a, lokr_w1_b)")
            if (w1_a is None) != (w1_b is None):
                raise UsageError(f"LoKR {module_key!r} requires both lokr_w1_a and lokr_w1_b")
            if (w2 is None) == (w2_a is None and w2_b is None):
                raise UsageError(f"LoKR {module_key!r} must provide either lokr_w2 or (lokr_w2_a, lokr_w2_b)")
            if (w2_a is None) != (w2_b is None):
                raise UsageError(f"LoKR {module_key!r} requires both lokr_w2_a and lokr_w2_b")
            if t2 is not None and (w2 is not None or w2_a is None or w2_b is None):
                raise UsageError(f"LoKR {module_key!r} lokr_t2 requires factorized (lokr_w2_a, lokr_w2_b)")

            if w1 is not None and w1.ndim != 2:
                raise UsageError(f"LoKR {module_key!r} lokr_w1 must be 2D, got {tuple(w1.shape)}")
            if w1_a is not None and w1_b is not None:
                if w1_a.ndim != 2 or w1_b.ndim != 2 or int(w1_a.shape[1]) != int(w1_b.shape[0]):
                    raise UsageError(
                        f"LoKR {module_key!r} W1 factor mismatch: {tuple(w1_a.shape)} vs {tuple(w1_b.shape)}"
                    )
            if w2 is not None and w2.ndim not in (2, 4):
                raise UsageError(f"LoKR {module_key!r} lokr_w2 must be 2D or 4D, got {tuple(w2.shape)}")
            if t2 is not None:
                assert w2_a is not None and w2_b is not None
                if (
                    t2.ndim != 4
                    or w2_a.ndim != 2
                    or w2_b.ndim != 2
                    or int(w2_a.shape[1]) != int(t2.shape[0])
                    or int(w2_b.shape[1]) != int(t2.shape[1])
                ):
                    raise UsageError(
                        f"LoKR {module_key!r} Tucker shape mismatch: "
                        f"t2={tuple(t2.shape)}, w2_a={tuple(w2_a.shape)}, w2_b={tuple(w2_b.shape)}"
                    )
            elif w2_a is not None and w2_b is not None:
                if w2_a.ndim != 2 or w2_b.ndim != 2 or int(w2_a.shape[1]) != int(w2_b.shape[0]):
                    raise UsageError(
                        f"LoKR {module_key!r} W2 factor mismatch: {tuple(w2_a.shape)} vs {tuple(w2_b.shape)}"
                    )

            # Follow LyCORIS scaling: full (w1, w2) uses scale 1.0; factorized factors scale by alpha / rank.
            factor_rank: int | None = None
            if w2_b is not None:
                factor_rank = int(t2.shape[0]) if t2 is not None else int(w2_b.shape[0])
            elif w1_b is not None:
                factor_rank = int(w1_b.shape[0])
            if factor_rank is None or alpha_val is None:
                scale = 1.0
            else:
                scale = alpha_val / float(factor_rank)
            patches.append(
                LokrPatch(
                    target_key=module_key,
                    w1=w1,
                    w1_a=w1_a,
                    w1_b=w1_b,
                    w2=w2,
                    w2_a=w2_a,
                    w2_b=w2_b,
                    t2=t2,
                    alpha_scale=scale,
                )
            )
            continue

        raise UsageError(
            f"unsupported or incomplete adapter tensor group for {module_key!r}: {sorted(role_names)}"
        )

    if not patches:
        raise UsageError("adapter checkpoint contains no supported LoRA or LoKR patches")
    return patches


def resolve_adapter_checkpoint(
    source: str | Path,
    *,
    hub_cache: Path | None = None,
    filename: str | None = None,
) -> tuple[Path, str]:
    """Resolve a local safetensors file, local directory, or Hugging Face repo to `(safetensors_path, default_name)`."""
    raw = Path(source)
    if raw.is_file():
        if raw.suffix != ".safetensors":
            raise UsageError(f"adapter file must be .safetensors, got {raw}")
        return raw.resolve(), raw.stem
    if raw.is_dir():
        st_files = sorted(p for p in raw.glob("*.safetensors") if p.is_file())
        if filename is not None:
            candidate = raw / filename
            if not candidate.is_file():
                raise UsageError(f"adapter weight file {filename!r} not found in {raw}")
            return candidate.resolve(), candidate.stem
        if len(st_files) != 1:
            raise UsageError(
                f"expected exactly one .safetensors file in {raw}, found {len(st_files)}; pass --weight-name"
            )
        return st_files[0].resolve(), raw.name

    # Treat `org/repo` as a Hugging Face repository ID.
    spec = str(source).strip()
    if "/" not in spec:
        raise UsageError(f"adapter source {source!r} does not exist and is not a Hugging Face repo ID")
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    cache_str = None if hub_cache is None else str(hub_cache)
    if filename is not None:
        downloaded = Path(hf_hub_download(repo_id=spec, filename=filename, cache_dir=cache_str))
        return downloaded.resolve(), spec
    # Prefer already-cached snapshot files if present, otherwise download safetensors from the Hub.
    try:
        snap = Path(
            snapshot_download(
                repo_id=spec,
                allow_patterns=["*.safetensors"],
                cache_dir=cache_str,
                local_files_only=True,
            )
        )
    except Exception:
        snap = Path(
            snapshot_download(
                repo_id=spec,
                allow_patterns=["*.safetensors"],
                cache_dir=cache_str,
            )
        )
    st_files = sorted(p for p in snap.glob("*.safetensors") if p.is_file())
    if len(st_files) != 1:
        if not st_files:
            files = [f for f in HfApi().list_repo_files(spec) if f.endswith(".safetensors")]
            raise UsageError(f"no .safetensors adapter file found in {spec} (available: {files})")
        raise UsageError(
            f"multiple .safetensors files in {spec}: {[p.name for p in st_files]}; pass --weight-name"
        )
    return st_files[0].resolve(), spec


def load_adapter_patches(safetensors_path: Path) -> list[AdapterPatch]:
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    default_alpha: float | None = None
    raw_alpha = metadata.get("alpha")
    if raw_alpha is not None and str(raw_alpha).strip():
        try:
            default_alpha = float(raw_alpha)
        except ValueError as exc:
            raise UsageError(f"invalid adapter metadata alpha {raw_alpha!r}") from exc
    return parse_adapter_state_dict(tensors, default_alpha=default_alpha)


def _as_view_dict(view: PreparedWeightViewSpec | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(view, PreparedWeightViewSpec):
        return {
            "name": view.name,
            "dtype": view.dtype,
            "shape": view.shape,
            "stride": view.stride,
            "allocation_name": view.allocation_name,
            "memory": view.memory,
            "offset": view.offset,
            "nbytes": view.nbytes,
            "storage_class": view.storage_class,
            "packing": None if view.packing is None else view.packing.format,
        }
    return view


def _packing_format(raw_packing: Any) -> str:
    if raw_packing is None:
        return ""
    if isinstance(raw_packing, str):
        return raw_packing
    if isinstance(raw_packing, Mapping):
        return str(raw_packing.get("format", ""))
    return str(getattr(raw_packing, "format", ""))


def _canonical_view_key(view_name: str) -> str:
    """Convert `dit.transformer_blocks[0].attn.to_q.weight` to `dit.transformer_blocks.0.attn.to_q`."""
    normalized = re.sub(r"\[(\d+)\]", r".\1", view_name)
    if normalized.endswith(".weight"):
        normalized = normalized[: -len(".weight")]
    return normalized


def _quant_module_key_from_stem(stem: str) -> str:
    """Convert a normalized MXFP8/NVFP4 container stem into its canonical module target key."""
    for suffix in _QUANT_CONTAINER_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _is_nvfp4_group(
    stem: str,
    members: Mapping[str, Mapping[str, Any]],
    *,
    is_flashinfer_mxfp8: bool,
) -> bool:
    if "global_scale" in members or "activation_global_scale" in members:
        return True
    if is_flashinfer_mxfp8 or stem.endswith((".mxfp8_weight", ".mxfp8_weight.weight")):
        return False
    if stem.endswith((".nvfp4_weight", ".nvfp4_weight.weight")):
        return True
    values_view = members.get("values")
    if values_view is not None and (
        _packing_format(values_view.get("packing")) == "nvfp4"
        or str(values_view.get("dtype", "")) == "uint8"
    ):
        return True
    scale_view = members.get("scale_mma")
    if scale_view is not None and (
        _packing_format(scale_view.get("packing")) == "nvfp4"
        or str(scale_view.get("dtype", "")) == "float8_e4m3fn"
    ):
        return True
    return False


def _validate_2d_values_view(
    values_view: Mapping[str, Any],
    alloc_by_name: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    expected_dtype: str,
    patch: AdapterPatch,
    k_align: int,
    elements_per_byte: int,
) -> tuple[BaseWeightSpan, tuple[int, int], tuple[int, int], int, int, int]:
    values_name = str(values_view["name"])
    val_packing = _packing_format(values_view.get("packing"))
    if val_packing not in ("", label.lower()):
        raise UsageError(f"{label} values view {values_name!r} has unsupported packing {val_packing!r}")
    if str(values_view["dtype"]) != expected_dtype:
        raise UsageError(
            f"{label} values view {values_name!r} expected dtype {expected_dtype!r}, got {values_view['dtype']!r}"
        )
    values_span = _validate_device_weight_view(values_view, alloc_by_name)
    delta_shape = patch.delta_shape
    if len(delta_shape) != 2:
        raise UsageError(
            f"{label} patching requires 2-D linear deltas for {patch.target_key!r}, got shape {delta_shape}"
        )
    out_features, in_features = delta_shape
    values_shape = tuple(int(d) for d in values_view["shape"])
    values_stride = tuple(int(s) for s in values_view["stride"])
    if len(values_shape) != 2:
        raise UsageError(f"{label} values view {values_name!r} must be 2-D, got shape {values_shape}")
    val_m, val_k_stored = values_shape
    val_k_pad = val_k_stored * elements_per_byte
    expected_k_pad = ((in_features + k_align - 1) // k_align) * k_align
    if val_m != out_features or val_k_pad != expected_k_pad:
        expected_cols = expected_k_pad // elements_per_byte
        raise UsageError(
            f"adapter target {patch.target_key!r} delta shape {delta_shape} does not match "
            f"{label} base weight {values_name!r} shape {values_shape} "
            f"(expected ({out_features}, {expected_cols}))"
        )
    if values_stride != (val_k_stored, 1) or values_span.byte_length != val_m * val_k_stored:
        raise UsageError(
            f"{label} values view {values_name!r} must be contiguous row-major "
            f"(stride={values_stride}, nbytes={values_span.byte_length})"
        )
    return values_span, values_shape, values_stride, out_features, in_features, val_k_pad


def _validate_f8_128x4_scale_view(
    scale_view: Mapping[str, Any],
    alloc_by_name: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    allowed_dtypes: tuple[str, ...],
    val_m: int,
    val_k_pad: int,
    scale_vec_size: int,
) -> BaseWeightSpan:
    scale_name = str(scale_view["name"])
    scale_packing = _packing_format(scale_view.get("packing"))
    if scale_packing not in ("", label.lower()):
        raise UsageError(f"{label} scale_mma view {scale_name!r} has unsupported packing {scale_packing!r}")
    if str(scale_view["dtype"]) not in allowed_dtypes:
        expected = " or ".join(repr(d) for d in allowed_dtypes)
        raise UsageError(
            f"{label} scale_mma view {scale_name!r} expected dtype {expected}, got {scale_view['dtype']!r}"
        )
    scale_span = _validate_device_weight_view(scale_view, alloc_by_name)
    m_tiles = math.ceil(val_m / _MXFP8_ROW_TILE)
    k_tiles = math.ceil(val_k_pad / (scale_vec_size * _MXFP8_K_TILE))
    expected_scale_bytes = m_tiles * k_tiles * 512
    expected_b12x_shape = (32, 4, m_tiles, 4, k_tiles, 1)
    expected_b12x_stride = (16, 4, k_tiles * 512, 1, 512, expected_scale_bytes)
    expected_flat_shape = (expected_scale_bytes,)
    expected_flat_stride = (1,)
    scale_shape = tuple(int(d) for d in scale_view["shape"])
    scale_stride = tuple(int(s) for s in scale_view["stride"])
    is_b12x = scale_shape == expected_b12x_shape and scale_stride == expected_b12x_stride
    is_flat = scale_shape == expected_flat_shape and scale_stride == expected_flat_stride
    if not (is_b12x or is_flat):
        raise UsageError(
            f"{label} scale view {scale_name!r} layout mismatch: "
            f"got shape={scale_shape} stride={scale_stride}, "
            f"expected b12x ({expected_b12x_shape}, {expected_b12x_stride}) "
            f"or flat F8_128x4 ({expected_flat_shape}, {expected_flat_stride})"
        )
    if scale_span.byte_length != expected_scale_bytes:
        raise UsageError(
            f"{label} scale_mma view {scale_name!r} byte length {scale_span.byte_length} "
            f"does not match expected {expected_scale_bytes}"
        )
    return scale_span


def _validate_device_weight_view(
    view: Mapping[str, Any],
    alloc_by_name: Mapping[str, Mapping[str, Any]],
) -> BaseWeightSpan:
    view_name = str(view["name"])
    if str(view.get("memory", "")) != "device":
        raise UsageError(f"base weight {view_name!r} is not stored in device memory")
    storage_class = str(view.get("storage_class", ""))
    if storage_class not in ("weights", "tuned_weights", "mixed"):
        raise UsageError(
            f"base weight {view_name!r} has storage_class {storage_class!r} (expected payload-backed weights)"
        )
    alloc_name = str(view["allocation_name"])
    alloc = alloc_by_name.get(alloc_name)
    if alloc is None or alloc.get("address") is None:
        raise PreparationError(
            f"base core allocation {alloc_name!r} lacks a fixed virtual address"
        )
    fixed_va = int(alloc["address"])
    byte_offset = int(view["offset"])
    byte_length = int(view["nbytes"])
    return BaseWeightSpan(
        allocation_name=alloc_name,
        allocation_fixed_va=fixed_va,
        byte_offset=byte_offset,
        byte_length=byte_length,
        base_va=fixed_va + byte_offset,
    )


def resolve_base_views(
    patches: Sequence[AdapterPatch],
    base_views: Sequence[PreparedWeightViewSpec | Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
    *,
    key_normalizer: Callable[[str], str] | None = None,
) -> list[MatchedPatch]:
    """Bind every adapter patch to a unique dense, MXFP8, or NVFP4 base weight in `PreparedWeightCatalog`."""
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    normalized_views = [_as_view_dict(view) for view in base_views]

    # Index blockscaled weight view groups (`<stem>.values` + `<stem>.scale_mma` [+ `<stem>.global_scale`]
    # or FlashInfer `<stem>.weight_values` + `<stem>.weight_scales`) and any auxiliary copies.
    quant_groups: dict[str, dict[str, Mapping[str, Any]]] = {}
    quant_aux_stems: dict[str, list[str]] = {}
    quant_member_names: set[str] = set()
    flashinfer_mxfp8_stems: set[str] = set()
    for view in normalized_views:
        raw_name = str(view["name"])
        norm_name = re.sub(r"\[(\d+)\]", r".\1", raw_name)
        matched_quant = False
        for suffix, member_key, is_fi_mxfp8 in _QUANT_VIEW_SUFFIXES:
            if norm_name.endswith(suffix):
                stem = norm_name[: -len(suffix)]
                quant_groups.setdefault(stem, {})[member_key] = view
                if is_fi_mxfp8:
                    flashinfer_mxfp8_stems.add(stem)
                quant_member_names.add(raw_name)
                matched_quant = True
                break
        if not matched_quant:
            for aux_suffix in _MXFP8_AUX_SUFFIXES:
                if norm_name.endswith(aux_suffix):
                    stem = norm_name[: -len(aux_suffix)]
                    quant_aux_stems.setdefault(stem, []).append(raw_name)
                    quant_member_names.add(raw_name)
                    break

    # Build lookup entries: `("dense", view)`, `("mxfp8", ...)`, `("nvfp4", ...)`, or `("nvfp4_incomplete", ...)`.
    dotted_index: dict[str, list[tuple[str, Any]]] = {}
    underscore_index: dict[str, list[tuple[str, Any]]] = {}

    def _register_entry(canon: str, entry: tuple[str, Any]) -> None:
        dotted_index.setdefault(canon, []).append(entry)
        underscore_index.setdefault(canon.replace(".", "_"), []).append(entry)

    for stem, members in sorted(quant_groups.items()):
        canon = _quant_module_key_from_stem(stem)
        if _is_nvfp4_group(stem, members, is_flashinfer_mxfp8=stem in flashinfer_mxfp8_stems):
            missing = tuple(k for k in ("values", "scale_mma", "global_scale") if k not in members)
            if missing:
                _register_entry(canon, ("nvfp4_incomplete", (stem, missing)))
            else:
                _register_entry(
                    canon,
                    ("nvfp4", (stem, members["values"], members["scale_mma"], members["global_scale"])),
                )
        elif "values" in members and "scale_mma" in members:
            _register_entry(canon, ("mxfp8", (stem, members["values"], members["scale_mma"])))

    for view in normalized_views:
        raw_name = str(view["name"])
        if raw_name in quant_member_names:
            continue
        canon = _canonical_view_key(raw_name)
        _register_entry(canon, ("dense", view))

    def _entry_label(entry: tuple[str, Any]) -> str:
        kind, payload = entry
        if kind == "dense":
            return str(payload["name"])
        if kind == "nvfp4_incomplete":
            return str(payload[0])
        return str(payload[1]["name"])

    def _lookup(target_key: str) -> tuple[str, Any]:
        clean = re.sub(r"\[(\d+)\]", r".\1", target_key)
        if clean.endswith(".weight"):
            clean = clean[: -len(".weight")]
        seeds: list[str] = [clean]
        if key_normalizer is not None:
            normalized = key_normalizer(clean)
            if normalized and normalized != clean:
                norm_clean = re.sub(r"\[(\d+)\]", r".\1", normalized)
                if norm_clean.endswith(".weight"):
                    norm_clean = norm_clean[: -len(".weight")]
                seeds.insert(0, norm_clean)
        candidates: list[str] = []
        for seed in seeds:
            candidates.append(seed)
            for canonical_prefix, aliases in _COMPONENT_PREFIX_ALIASES:
                for alias in aliases:
                    if alias and seed.startswith(alias):
                        candidates.append(canonical_prefix + seed[len(alias) :])
                    elif not alias and "." in seed:
                        candidates.append(canonical_prefix + seed)
        for cand in candidates:
            hits = dotted_index.get(cand)
            if hits:
                if len(hits) > 1:
                    raise UsageError(
                        f"adapter target {target_key!r} matched multiple base views: "
                        f"{[_entry_label(h) for h in hits]}"
                    )
                return hits[0]
        # Kohya/LyCORIS underscore-flattened keys (e.g. lora_unet_transformer_blocks_0_attn_to_q).
        for kohya_prefix, canonical_prefix in _KOHYA_PREFIXES:
            if clean.startswith(kohya_prefix):
                flat = canonical_prefix.replace(".", "_") + clean[len(kohya_prefix) :]
                hits = underscore_index.get(flat)
                if hits:
                    if len(hits) > 1:
                        raise UsageError(
                            f"adapter target {target_key!r} matched multiple base views: "
                            f"{[_entry_label(h) for h in hits]}"
                        )
                    return hits[0]
        flat_direct = clean.replace(".", "_")
        hits = underscore_index.get(flat_direct)
        if hits:
            if len(hits) > 1:
                raise UsageError(
                    f"adapter target {target_key!r} matched multiple base views: "
                    f"{[_entry_label(h) for h in hits]}"
                )
            return hits[0]
        raise UsageError(
            f"adapter target {target_key!r} does not match any prepared weight view in the base core"
        )

    matched: list[MatchedPatch] = []
    seen_views: set[str] = set()
    for patch in patches:
        kind, payload = _lookup(patch.target_key)
        if kind == "dense":
            view = payload
            view_name = str(view["name"])
            if view_name in seen_views:
                raise UsageError(f"multiple adapter patches target the same base weight {view_name!r}")
            seen_views.add(view_name)

            packing_fmt = _packing_format(view.get("packing"))
            if packing_fmt:
                raise UsageError(
                    f"base weight {view_name!r} uses packed/quantized layout {packing_fmt!r}; "
                    "unquantized floating-point, paired MXFP8, or grouped NVFP4 base weights are required for patching"
                )
            dtype_name = str(view["dtype"])
            torch_dtype = _FLOAT_DTYPES.get(dtype_name)
            if torch_dtype is None:
                raise UsageError(
                    f"base weight {view_name!r} has unsupported dtype {dtype_name!r} for additive patching "
                    "(supported: bfloat16, float16, float32, paired MXFP8, or grouped NVFP4)"
                )
            span = _validate_device_weight_view(view, alloc_by_name)
            view_shape = tuple(int(d) for d in view["shape"])
            view_stride = tuple(int(s) for s in view["stride"])
            if patch.delta_shape != view_shape:
                raise UsageError(
                    f"adapter target {patch.target_key!r} delta shape {patch.delta_shape} does not match "
                    f"base weight {view_name!r} shape {view_shape}"
                )
            matched.append(
                MatchedPatch(
                    patch=patch,
                    view=view,
                    allocation_name=span.allocation_name,
                    allocation_fixed_va=span.allocation_fixed_va,
                    byte_offset=span.byte_offset,
                    byte_length=span.byte_length,
                    base_va=span.base_va,
                    dtype=torch_dtype,
                    shape=view_shape,
                    stride=view_stride,
                )
            )
            continue

        if kind == "nvfp4_incomplete":
            stem, missing = payload
            raise UsageError(
                f"incomplete NVFP4 base weight group {stem!r}: missing {', '.join(missing)}"
            )

        assert kind in ("mxfp8", "nvfp4")
        if kind == "nvfp4":
            stem, values_view, scale_mma_view, global_scale_view = payload
            label = "NVFP4"
            values_dtype, k_align, elems_per_byte = "uint8", 64, 2
            scale_dtypes, scale_vec_size = ("float8_e4m3fn", "uint8"), _NVFP4_SCALE_VEC_SIZE
        else:
            stem, values_view, scale_mma_view = payload
            global_scale_view = None
            label = "MXFP8"
            values_dtype, k_align, elems_per_byte = "float8_e4m3fn", 128, 1
            scale_dtypes, scale_vec_size = ("float8_e8m0fnu", "uint8"), _MXFP8_SCALE_VEC_SIZE

        values_name = str(values_view["name"])
        if values_name in seen_views:
            raise UsageError(f"multiple adapter patches target the same base weight {values_name!r}")
        seen_views.add(values_name)

        aux = quant_aux_stems.get(stem)
        if aux:
            raise UsageError(
                f"{label} base weight {values_name!r} retains auxiliary views {aux!r} that would become stale "
                f"under in-place {label} patching"
            )
        values_span, values_shape, values_stride, out_features, in_features, val_k_pad = (
            _validate_2d_values_view(
                values_view,
                alloc_by_name,
                label=label,
                expected_dtype=values_dtype,
                patch=patch,
                k_align=k_align,
                elements_per_byte=elems_per_byte,
            )
        )
        scale_span = _validate_f8_128x4_scale_view(
            scale_mma_view,
            alloc_by_name,
            label=label,
            allowed_dtypes=scale_dtypes,
            val_m=out_features,
            val_k_pad=val_k_pad,
            scale_vec_size=scale_vec_size,
        )

        mxfp8_target: MatchedMxfp8Target | None = None
        nvfp4_target: MatchedNvfp4Target | None = None
        if global_scale_view is not None:
            gs_name = str(global_scale_view["name"])
            gs_packing = _packing_format(global_scale_view.get("packing"))
            if gs_packing not in ("", "nvfp4"):
                raise UsageError(
                    f"NVFP4 global_scale view {gs_name!r} has unsupported packing {gs_packing!r}"
                )
            if str(global_scale_view["dtype"]) != "float32":
                raise UsageError(
                    f"NVFP4 global_scale view {gs_name!r} expected dtype 'float32', got {global_scale_view['dtype']!r}"
                )
            gs_span = _validate_device_weight_view(global_scale_view, alloc_by_name)
            gs_shape = tuple(int(d) for d in global_scale_view["shape"])
            if gs_shape not in ((), (1,)) or gs_span.byte_length != 4:
                raise UsageError(
                    f"NVFP4 global_scale view {gs_name!r} must be a scalar float32 "
                    f"(got shape={gs_shape}, nbytes={gs_span.byte_length})"
                )
            nvfp4_target = MatchedNvfp4Target(
                values_view=values_view,
                scale_mma_view=scale_mma_view,
                scale_mma_span=scale_span,
                global_scale_span=gs_span,
                in_features=in_features,
                padded_in_features=val_k_pad,
                out_features=out_features,
            )
        else:
            mxfp8_target = MatchedMxfp8Target(
                values_view=values_view,
                scale_mma_view=scale_mma_view,
                scale_mma_span=scale_span,
                in_features=in_features,
                padded_in_features=val_k_pad,
                out_features=out_features,
            )

        matched.append(
            MatchedPatch(
                patch=patch,
                view=values_view,
                allocation_name=values_span.allocation_name,
                allocation_fixed_va=values_span.allocation_fixed_va,
                byte_offset=values_span.byte_offset,
                byte_length=values_span.byte_length,
                base_va=values_span.base_va,
                dtype=torch.bfloat16,
                shape=values_shape,
                stride=values_stride,
                mxfp8=mxfp8_target,
                nvfp4=nvfp4_target,
            )
        )

    matched.sort(key=lambda m: (m.allocation_name, m.byte_offset))
    return matched


def _kronecker_product(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    if w2.ndim == 2:
        m1, n1 = w1.shape
        m2, n2 = w2.shape
        return (w1[:, None, :, None] * w2[None, :, None, :]).reshape(m1 * m2, n1 * n2)
    if w2.ndim == 4:
        m1, n1 = w1.shape
        m2, n2, kh, kw = w2.shape
        return (
            w1[:, None, :, None, None, None] * w2[None, :, None, :, :, :]
        ).reshape(m1 * m2, n1 * n2, kh, kw)
    raise ValueError(f"unsupported LoKR W2 rank {w2.ndim}")


def _encode_adapter_cache_key(name: str) -> str:
    """Encode an adapter identifier into a portable single-component directory name matching Helios `model_key`."""
    cleaned = name.strip()
    if not cleaned:
        raise UsageError("adapter name must be nonempty")
    encoded = cleaned.replace("/", "--")
    if encoded in (".", "..") or any(sep in encoded for sep in ("/", "\\", "\0")):
        raise UsageError(f"adapter name {name!r} is not a valid cache key")
    return encoded


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _mxfp8_begin_to_staging(
    values_src: torch.Tensor,
    scale_mma_phys_src: torch.Tensor,
    staged_2d: torch.Tensor,
) -> None:
    """Dequantize one MXFP8 weight matrix directly into FP32 `staged_2d` (zero full-matrix temp)."""
    out_features, padded_in = values_src.shape
    k_blocks = padded_in // _MXFP8_SCALE_VEC_SIZE
    m_tiles = math.ceil(out_features / _MXFP8_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _MXFP8_K_TILE)

    scale_rows_f32 = (
        scale_mma_phys_src.permute(0, 1, 4, 3, 2, 5)
        .reshape(m_tiles * _MXFP8_ROW_TILE, k_tiles * _MXFP8_K_TILE)[:out_features, :k_blocks]
        .view(torch.float8_e8m0fnu)
        .to(torch.float32)
    )
    staged_2d.copy_(values_src)
    staged_2d.view(out_features, k_blocks, _MXFP8_SCALE_VEC_SIZE).mul_(scale_rows_f32.unsqueeze(-1))


def _mxfp8_accumulate_to_staging(
    staged_2d: torch.Tensor,
    delta: torch.Tensor,
    adapter_scale: torch.Tensor,
    in_features: int,
) -> None:
    """Accumulate `adapter_scale * delta` in FP32 directly into `staged_2d[:, :in_features]`."""
    padded_in = staged_2d.shape[1]
    if in_features == padded_in:
        staged_2d.addcmul_(delta, adapter_scale)
    else:
        staged_2d[:, :in_features].addcmul_(delta, adapter_scale)


_MXFP8_COMMIT_DEFAULT_SEED = 0x5F3759DF
_MXFP8_COMMIT_TRITON_KERNEL: Any | None = None


def _mxfp8_commit_seed(target_key: str) -> int:
    """Derive a deterministic 31-bit per-target stochastic-rounding seed."""
    return (zlib.crc32(target_key.encode("utf-8")) ^ _MXFP8_COMMIT_DEFAULT_SEED) & 0x7FFFFFFF


def _get_mxfp8_commit_sr_kernel() -> Any:
    """Lazily construct the fused Triton MXFP8 stochastic-rounding commit kernel."""
    global _MXFP8_COMMIT_TRITON_KERNEL
    if _MXFP8_COMMIT_TRITON_KERNEL is not None:
        return _MXFP8_COMMIT_TRITON_KERNEL

    import triton
    import triton.language as tl

    @triton.jit
    def _mxfp8_commit_sr_kernel(
        staged_ptr,
        values_ptr,
        scale_ptr,
        out_features,
        in_features,
        padded_in,
        k_blocks,
        k_tiles,
        seed,
        BLOCK_ROWS: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_kt = tl.program_id(1)

        rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_valid = rows < out_features

        kb_local = tl.arange(0, 4)
        kb = pid_kt * 4 + kb_local
        kb_valid = kb < k_blocks

        lane = tl.arange(0, 32)
        cols = kb[:, None] * 32 + lane[None, :]
        col_valid = cols < in_features

        offsets = rows[:, None, None] * padded_in + cols[None, :, :]
        load_mask = row_valid[:, None, None] & col_valid[None, :, :]
        vals = tl.load(staged_ptr + offsets, mask=load_mask, other=0.0).to(tl.float32)

        # Block-32 UE8M0 scale matching b12x.quantization.mxfp8.quantize_mxfp8_rows_torch.
        max_abs = tl.max(tl.abs(vals), axis=2)
        safe = tl.where(max_abs > 0.0, max_abs / 448.0, 1.0)
        exponent = tl.clamp(tl.ceil(tl.log2(safe)), -127.0, 127.0)
        scale_u8_raw = (exponent + 127.0).to(tl.uint8)
        scale_u8 = tl.where(
            row_valid[:, None] & kb_valid[None, :],
            scale_u8_raw,
            tl.full([BLOCK_ROWS, 4], 127, tl.uint8),
        )

        # Pack F8_128x4 scale tile directly into physical (1, m_tiles, k_tiles, 32, 4, 4) layout.
        m_tile = rows // 128
        r_in_tile = rows % 128
        r_hi = r_in_tile // 32
        r_lo = r_in_tile % 32
        scale_off = ((m_tile * k_tiles + pid_kt) * 512 + r_lo * 16 + r_hi * 4)[:, None] + kb_local[None, :]
        tl.store(scale_ptr + scale_off, scale_u8)

        # Scale into [-448, 448] and stochastically round onto the two bracketing E4M3fn codes.
        scale_f32 = tl.exp2(exponent)
        x = tl.clamp(vals / scale_f32[:, :, None], -448.0, 448.0)

        q0_fp8 = x.to(tl.float8e4nv)
        q0 = q0_fp8.to(tl.float32)
        diff = x - q0

        q0_u8_b = q0_fp8.to(tl.uint8, bitcast=True)
        q0_i32 = q0_u8_b.to(tl.int32)
        sign_bit = q0_i32 & 0x80
        mag = q0_i32 & 0x7F
        is_zero = mag == 0
        nonzero_diff = diff != 0.0
        same_sign = ((diff > 0.0) & (sign_bit == 0)) | ((diff < 0.0) & (sign_bit != 0))

        q1_sign = tl.where(is_zero & (diff < 0.0), 0x80, tl.where(is_zero & (diff > 0.0), 0, sign_bit))
        q1_mag = tl.where(
            is_zero,
            tl.where(nonzero_diff, 1, 0),
            tl.where(
                same_sign,
                tl.minimum(mag + 1, 126),
                tl.where(nonzero_diff, tl.maximum(mag - 1, 0), mag),
            ),
        )
        q1_u8_b = (q1_sign | q1_mag).to(tl.uint8)
        q1_fp8 = q1_u8_b.to(tl.float8e4nv, bitcast=True)
        q1 = q1_fp8.to(tl.float32)

        span = tl.abs(q1 - q0)
        prob = tl.where(span > 0.0, tl.abs(diff) / tl.maximum(span, 1e-30), 0.0)

        # Stateless deterministic 32-bit hash over (row, col, seed) -> uniform [0, 1).
        h = (
            rows[:, None, None].to(tl.uint32) * padded_in.to(tl.uint32) + cols[None, :, :].to(tl.uint32)
        ) ^ seed.to(tl.uint32)
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = h ^ (h >> 16)
        u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)

        chosen_u8 = tl.where(u < prob, q1_u8_b, q0_u8_b)
        store_mask = row_valid[:, None, None] & (cols[None, :, :] < padded_in)
        tl.store(values_ptr + offsets, chosen_u8, mask=store_mask)

    _MXFP8_COMMIT_TRITON_KERNEL = _mxfp8_commit_sr_kernel
    return _MXFP8_COMMIT_TRITON_KERNEL


def _mxfp8_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    in_features: int,
    *,
    seed: int = _MXFP8_COMMIT_DEFAULT_SEED,
) -> None:
    """Requantize FP32 `staged_2d` into MXFP8 `values_dst` and `scale_mma_phys_dst` in one kernel.

    Computes `b12x`-compatible block-32 UE8M0 scales in `F8_128x4` physical layout and applies
    deterministic stochastic rounding onto the two bracketing FP8 E4M3fn grid points so sub-ULP
    adapter deltas retain unit expected gain instead of attenuating inside the round-to-nearest
    dead zone, with zero scratch allocations and exact preservation of untouched grid points.
    """
    out_features, padded_in = values_dst.shape
    k_blocks = padded_in // _MXFP8_SCALE_VEC_SIZE
    m_tiles = math.ceil(out_features / _MXFP8_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _MXFP8_K_TILE)
    block_rows = 4
    grid = ((m_tiles * _MXFP8_ROW_TILE) // block_rows, k_tiles)
    kernel = _get_mxfp8_commit_sr_kernel()
    kernel[grid](
        staged_2d,
        values_dst.view(torch.uint8),
        scale_mma_phys_dst.view(-1),
        out_features,
        in_features,
        padded_in,
        k_blocks,
        k_tiles,
        int(seed) & 0x7FFFFFFF,
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )


def _apply_mxfp8_patch_inplace(
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    delta: torch.Tensor,
    adapter_scale: torch.Tensor,
    in_features: int,
    *,
    seed: int = _MXFP8_COMMIT_DEFAULT_SEED,
) -> None:
    """Single-tensor helper executing begin + accumulate + commit via a local staging buffer."""
    staged = torch.empty(values_dst.shape, dtype=torch.float32, device=values_dst.device)
    _mxfp8_begin_to_staging(values_dst, scale_mma_phys_dst, staged)
    _mxfp8_accumulate_to_staging(staged, delta, adapter_scale, in_features)
    _mxfp8_commit_from_staging(staged, values_dst, scale_mma_phys_dst, in_features, seed=seed)


_NVFP4_BEGIN_TRITON_KERNEL: Any | None = None
_NVFP4_COMMIT_TRITON_KERNEL: Any | None = None


def _get_nvfp4_begin_kernel() -> Any:
    """Lazily construct the fused Triton NVFP4 dequantization kernel into FP32 staging."""
    global _NVFP4_BEGIN_TRITON_KERNEL
    if _NVFP4_BEGIN_TRITON_KERNEL is not None:
        return _NVFP4_BEGIN_TRITON_KERNEL

    import triton
    import triton.language as tl

    @triton.jit
    def _nvfp4_begin_kernel(
        values_ptr,
        scale_ptr,
        global_scale_ptr,
        staged_ptr,
        out_features,
        padded_in,
        k_blocks,
        k_tiles,
        BLOCK_ROWS: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_kt = tl.program_id(1)

        rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_valid = rows < out_features

        kb_local = tl.arange(0, 4)
        kb = pid_kt * 4 + kb_local
        kb_valid = kb < k_blocks

        m_tile = rows // 128
        r_in_tile = rows % 128
        r_hi = r_in_tile // 32
        r_lo = r_in_tile % 32
        scale_off = ((m_tile * k_tiles + pid_kt) * 512 + r_lo * 16 + r_hi * 4)[:, None] + kb_local[None, :]
        scale_u8 = tl.load(scale_ptr + scale_off, mask=row_valid[:, None] & kb_valid[None, :], other=0).to(
            tl.uint8
        )
        scale_f32 = scale_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        gain_f32 = tl.load(global_scale_ptr).to(tl.float32)
        eff = scale_f32 * gain_f32

        packed_k = padded_in // 2
        byte_cols = kb[:, None] * 8 + tl.arange(0, 8)[None, :]
        byte_off = rows[:, None, None] * packed_k + byte_cols[None, :, :]
        packed = tl.load(
            values_ptr + byte_off,
            mask=row_valid[:, None, None] & (byte_cols[None, :, :] < packed_k),
            other=0,
        ).to(tl.uint8)

        nib = tl.reshape(tl.join(packed & 0x0F, packed >> 4), (BLOCK_ROWS, 4, 16))
        mag_code = nib & 7
        mag = tl.where(
            mag_code <= 4,
            mag_code.to(tl.float32) * 0.5,
            tl.where(mag_code == 5, 3.0, tl.where(mag_code == 6, 4.0, 6.0)),
        )
        out_block = tl.where(((nib & 8) != 0) & (mag_code != 0), -mag, mag) * eff[:, :, None]

        cols = kb[:, None] * 16 + tl.arange(0, 16)[None, :]
        out_off = rows[:, None, None] * padded_in + cols[None, :, :]
        tl.store(
            staged_ptr + out_off,
            out_block,
            mask=row_valid[:, None, None] & (cols[None, :, :] < padded_in),
        )

    _NVFP4_BEGIN_TRITON_KERNEL = _nvfp4_begin_kernel
    return _NVFP4_BEGIN_TRITON_KERNEL


def _nvfp4_begin_to_staging(
    values_src: torch.Tensor,
    scale_mma_phys_src: torch.Tensor,
    global_scale_src: torch.Tensor,
    staged_2d: torch.Tensor,
) -> None:
    """Dequantize one NVFP4 weight matrix (`values`, `scale_mma`, `global_scale`) into FP32 `staged_2d`."""
    out_features, padded_in = staged_2d.shape
    k_blocks = padded_in // _NVFP4_SCALE_VEC_SIZE
    m_tiles = math.ceil(out_features / _MXFP8_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _MXFP8_K_TILE)
    block_rows = 4
    grid = ((m_tiles * _MXFP8_ROW_TILE) // block_rows, k_tiles)
    kernel = _get_nvfp4_begin_kernel()
    kernel[grid](
        values_src.view(torch.uint8),
        scale_mma_phys_src.view(torch.uint8).view(-1),
        global_scale_src.view(-1),
        staged_2d,
        out_features,
        padded_in,
        k_blocks,
        k_tiles,
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )


def _get_nvfp4_commit_sr_kernel() -> Any:
    """Lazily construct the fused Triton NVFP4 stochastic-rounding commit kernel."""
    global _NVFP4_COMMIT_TRITON_KERNEL
    if _NVFP4_COMMIT_TRITON_KERNEL is not None:
        return _NVFP4_COMMIT_TRITON_KERNEL

    import triton
    import triton.language as tl

    @triton.jit
    def _nvfp4_commit_sr_kernel(
        staged_ptr,
        values_ptr,
        scale_ptr,
        global_scale_ptr,
        chosen_g_ptr,
        same_g_ptr,
        out_features,
        in_features,
        padded_in,
        k_blocks,
        k_tiles,
        seed,
        BLOCK_ROWS: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_kt = tl.program_id(1)

        rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_valid = rows < out_features

        kb_local = tl.arange(0, 4)
        kb = pid_kt * 4 + kb_local
        kb_valid = kb < k_blocks

        lane = tl.arange(0, 16)
        cols = kb[:, None] * 16 + lane[None, :]
        col_valid = cols < in_features

        offsets = rows[:, None, None] * padded_in + cols[None, :, :]
        load_mask = row_valid[:, None, None] & col_valid[None, :, :]
        vals = tl.load(staged_ptr + offsets, mask=load_mask, other=0.0).to(tl.float32)

        gain = tl.load(chosen_g_ptr).to(tl.float32)
        if pid_r == 0 and pid_kt == 0:
            tl.store(global_scale_ptr, gain)
        inv_gain = tl.div_rn(1.0, gain)
        same_g = tl.load(same_g_ptr) != 0

        abs_vals = tl.abs(vals)
        amax = tl.max(abs_vals, axis=2)
        s_new_f8 = tl.minimum((amax * (1.0 / 6.0)) * inv_gain, 448.0).to(tl.float8e4nv)
        s_new_u8 = s_new_f8.to(tl.uint8, bitcast=True)

        m_tile = rows // 128
        r_in_tile = rows % 128
        r_hi = r_in_tile // 32
        r_lo = r_in_tile % 32
        scale_off = ((m_tile * k_tiles + pid_kt) * 512 + r_lo * 16 + r_hi * 4)[:, None] + kb_local[None, :]

        old_s_u8 = tl.load(scale_ptr + scale_off, mask=row_valid[:, None] & kb_valid[None, :], other=0).to(
            tl.uint8
        )
        old_s_f32 = old_s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        old_eff = old_s_f32 * gain
        old_valid = same_g & (old_s_u8 != 0x7F) & (old_s_u8 != 0xFF) & (old_eff > 0.0)
        keep_old_s = old_valid & (amax <= 6.0 * old_eff * (1.0 + 1e-5)) & (amax >= 0.5 * old_eff)

        chosen_s_u8_raw = tl.where(keep_old_s, old_s_u8, s_new_u8)
        chosen_s_u8 = tl.where(
            row_valid[:, None] & kb_valid[None, :],
            chosen_s_u8_raw,
            tl.zeros([BLOCK_ROWS, 4], tl.uint8),
        )
        tl.store(scale_ptr + scale_off, chosen_s_u8)

        eff = chosen_s_u8_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * gain
        safe_eff = tl.where(eff > 0.0, eff, 1.0)
        z = tl.where(
            eff[:, :, None] > 0.0,
            tl.minimum(tl.div_rn(abs_vals, safe_eff[:, :, None]), 6.0),
            0.0,
        )

        idx_lo = (
            (z > 0.5).to(tl.int32)
            + (z > 1.0).to(tl.int32)
            + (z > 1.5).to(tl.int32)
            + (z > 2.0).to(tl.int32)
            + (z > 3.0).to(tl.int32)
            + (z > 4.0).to(tl.int32)
        )
        lo_val = tl.where(idx_lo <= 4, idx_lo.to(tl.float32) * 0.5, tl.where(idx_lo == 5, 3.0, 4.0))
        hi_val = tl.where(
            idx_lo <= 3,
            (idx_lo + 1).to(tl.float32) * 0.5,
            tl.where(idx_lo == 4, 3.0, tl.where(idx_lo == 5, 4.0, 6.0)),
        )
        prob_raw = tl.div_rn(z - lo_val, hi_val - lo_val)
        prob = tl.where(prob_raw < 1e-6, 0.0, tl.where(prob_raw > 1.0 - 1e-6, 1.0, prob_raw))

        h = (
            rows[:, None, None].to(tl.uint32) * padded_in.to(tl.uint32) + cols[None, :, :].to(tl.uint32)
        ) ^ seed.to(tl.uint32)
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = (h ^ (h >> 16)) * 0x45D9F3B
        h = h ^ (h >> 16)
        u = (h & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)

        mag_code = tl.where(u < prob, idx_lo + 1, idx_lo).to(tl.uint8)
        sign_bit = tl.where((vals < 0.0) & (mag_code != 0), 8, 0).to(tl.uint8)
        code = tl.where(col_valid[None, :, :], mag_code | sign_bit, 0).to(tl.uint8)

        pair = tl.reshape(code, (BLOCK_ROWS, 4, 8, 2))
        lo_nib, hi_nib = tl.split(pair)
        packed = (lo_nib | (hi_nib << 4)).to(tl.uint8)

        packed_k = padded_in // 2
        byte_cols = kb[:, None] * 8 + tl.arange(0, 8)[None, :]
        byte_off = rows[:, None, None] * packed_k + byte_cols[None, :, :]
        tl.store(
            values_ptr + byte_off,
            packed,
            mask=row_valid[:, None, None] & (byte_cols[None, :, :] < packed_k),
        )

    _NVFP4_COMMIT_TRITON_KERNEL = _nvfp4_commit_sr_kernel
    return _NVFP4_COMMIT_TRITON_KERNEL


def _nvfp4_commit_from_staging(
    staged_2d: torch.Tensor,
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    global_scale_dst: torch.Tensor,
    in_features: int,
    *,
    seed: int = _MXFP8_COMMIT_DEFAULT_SEED,
) -> None:
    """Requantize FP32 `staged_2d` into NVFP4 `values_dst`, `scale_mma_phys_dst`, and `global_scale_dst`.

    Updates the scalar FP32 `global_scale_dst` multiplier (`max_abs / (6 * 448)`) inside the
    commit kernel (avoiding a `CU_GRAPH_NODE_TYPE_MEMCPY` write to the external base-core fixed VA)
    when the patched tensor's range leaves the base multiplier's envelope, preserves existing E4M3
    block scales when blocks remain within range, and applies deterministic stochastic rounding
    onto the two bracketing E2M1 levels so sub-ULP adapter deltas keep unit expected gain while
    untouched base weights stay exact at `scale == 0`.
    """
    out_features, padded_in = staged_2d.shape
    k_blocks = padded_in // _NVFP4_SCALE_VEC_SIZE
    m_tiles = math.ceil(out_features / _MXFP8_ROW_TILE)
    k_tiles = math.ceil(k_blocks / _MXFP8_K_TILE)

    active = staged_2d if in_features == padded_in else staged_2d[:, :in_features]
    max_abs = torch.maximum(active.amax(), -active.amin()).clamp_min(_NVFP4_MIN_AMAX)
    old_g = global_scale_dst.reshape(()).to(torch.float32)
    new_g = max_abs * (1.0 / (6.0 * _FP8_E4M3_MAX))
    old_cap = old_g * (6.0 * _FP8_E4M3_MAX)
    keep_old_g = (
        torch.isfinite(old_g)
        & (old_g > 0.0)
        & (max_abs <= old_cap * (1.0 + 1e-5))
        & (max_abs >= old_cap * 0.25)
    )
    chosen_g = torch.where(keep_old_g, old_g, new_g).reshape(1)
    same_g_flag = keep_old_g.to(torch.uint8).reshape(1)
    block_rows = 4
    grid = ((m_tiles * _MXFP8_ROW_TILE) // block_rows, k_tiles)
    kernel = _get_nvfp4_commit_sr_kernel()
    kernel[grid](
        staged_2d,
        values_dst.view(torch.uint8),
        scale_mma_phys_dst.view(torch.uint8).view(-1),
        global_scale_dst.view(-1),
        chosen_g,
        same_g_flag,
        out_features,
        in_features,
        padded_in,
        k_blocks,
        k_tiles,
        int(seed) & 0x7FFFFFFF,
        BLOCK_ROWS=block_rows,
        num_warps=4,
    )


def _apply_nvfp4_patch_inplace(
    values_dst: torch.Tensor,
    scale_mma_phys_dst: torch.Tensor,
    global_scale_dst: torch.Tensor,
    delta: torch.Tensor,
    adapter_scale: torch.Tensor,
    in_features: int,
    *,
    seed: int = _MXFP8_COMMIT_DEFAULT_SEED,
) -> None:
    """Single-tensor helper executing NVFP4 begin + accumulate + commit via a local staging buffer."""
    out_features, packed_in = values_dst.shape
    staged = torch.empty((out_features, packed_in * 2), dtype=torch.float32, device=values_dst.device)
    _nvfp4_begin_to_staging(values_dst, scale_mma_phys_dst, global_scale_dst, staged)
    _mxfp8_accumulate_to_staging(staged, delta, adapter_scale, in_features)
    _nvfp4_commit_from_staging(
        staged, values_dst, scale_mma_phys_dst, global_scale_dst, in_features, seed=seed
    )


def _staged_tensor_elems(matched: MatchedPatch) -> int:
    """Return FP32 staging elements (`out_features * padded_in_features`) for one staged target."""
    target = matched.mxfp8 if matched.mxfp8 is not None else matched.nvfp4
    return 0 if target is None else target.out_features * target.padded_in_features


def _view_tensor_at_va(
    matched: MatchedPatch,
    cuda_device: torch.device,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    if matched.mxfp8 is not None or matched.nvfp4 is not None:
        target = matched.mxfp8 if matched.mxfp8 is not None else matched.nvfp4
        assert target is not None
        is_nvfp4 = matched.nvfp4 is not None
        values_t = tensor_from_pointer(
            matched.base_va,
            shape=matched.shape,
            dtype=torch.uint8 if is_nvfp4 else torch.float8_e4m3fn,
            device=cuda_device,
            nbytes=matched.byte_length,
        )
        scale_vec_size = _NVFP4_SCALE_VEC_SIZE if is_nvfp4 else _MXFP8_SCALE_VEC_SIZE
        m_tiles = math.ceil(target.out_features / _MXFP8_ROW_TILE)
        k_tiles = math.ceil(target.padded_in_features / (scale_vec_size * _MXFP8_K_TILE))
        scale_phys_t = tensor_from_pointer(
            target.scale_mma_span.base_va,
            shape=(1, m_tiles, k_tiles, 32, 4, 4),
            dtype=torch.uint8,
            device=cuda_device,
            nbytes=target.scale_mma_span.byte_length,
        )
        if matched.nvfp4 is None:
            return (values_t, scale_phys_t)
        global_scale_t = tensor_from_pointer(
            matched.nvfp4.global_scale_span.base_va,
            shape=(1,),
            dtype=torch.float32,
            device=cuda_device,
            nbytes=matched.nvfp4.global_scale_span.byte_length,
        )
        return (values_t, scale_phys_t, global_scale_t)
    tensor = tensor_from_pointer(
        matched.base_va,
        shape=matched.shape,
        dtype=matched.dtype,
        device=cuda_device,
        nbytes=matched.byte_length,
    )
    if tuple(tensor.stride()) != matched.stride:
        tensor = tensor.as_strided(matched.shape, matched.stride)
    return tensor


def resolve_recipe_key_normalizer(
    preparation: Mapping[str, Any] | None,
    model_identity: str,
) -> Callable[[str], str] | None:
    """Resolve a diffusion-recipe adapter key normalizer matching the base core metadata."""
    from hyperflare_diffusion_recipes.recipes import recipes
    from hyperflare_diffusion_recipes.recipes.krea2.recipe import normalize_krea2_adapter_key

    normalizers: Mapping[str, Callable[[str], str]] = {
        "krea2": normalize_krea2_adapter_key,
    }
    recipe_name = str(preparation.get("recipe", "")) if isinstance(preparation, Mapping) else ""
    if recipe_name and recipe_name in normalizers:
        return normalizers[recipe_name]
    if model_identity:
        for recipe in recipes():
            fn = normalizers.get(recipe.name)
            if fn is None:
                continue
            for ckpt in recipe.checkpoints:
                if model_identity in (ckpt.repository, ckpt.revision, ckpt.alias):
                    return fn
    return None


def export_adapter_core(
    *,
    base_core: str | Path,
    adapter_source: str | Path,
    publisher: Any,
    source_profiles: Sequence[Mapping[str, Any]],
    output_path: Path | None = None,
    core_cache: Path | None = None,
    hub_cache: Path | None = None,
    staging: Path | None = None,
    adapter_name: str | None = None,
    default_scale: float = 1.0,
    weight_name: str | None = None,
    deployment: str | None = None,
    device: int = 0,
    form: str = "directory",
    progress: Any = None,
    console: Any = None,
    key_normalizer: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Prepare and export a signed weight-patching adapter core bound to `base_core`."""
    if not math.isfinite(default_scale):
        raise UsageError("default_scale must be a finite float")
    if output_path is None and core_cache is None:
        raise UsageError("export-adapter requires either --output or a configured core cache")

    safetensors_path, inferred_name = resolve_adapter_checkpoint(
        adapter_source,
        hub_cache=hub_cache,
        filename=weight_name,
    )
    resolved_name = (adapter_name or inferred_name).strip()
    if not resolved_name:
        raise UsageError("adapter name must be nonempty")
    patches = load_adapter_patches(safetensors_path)

    with PreparedWeightImporter.open(
        base_core,
        profiles=source_profiles,
        cache=core_cache,
        deployment=deployment,
        verify_payloads=False,
        load_payloads=False,
        load_ranks=True,
    ) as importer:
        tp = importer.tensor_parallel
        if tp != 1:
            raise UsageError(
                f"offline adapter export currently supports TP=1 base cores (base core has TP={tp})"
            )
        base_allocations = importer.rank_allocations(0)
        base_reservations = importer.rank_reservations(0)
        base_views = tuple(importer.rank_catalog(0).views.values())
        base_model_identity = importer.model_identity
        base_core_id_hex = importer.core_id
        base_hardware = importer.hardware_identity or "adapter"
        if not base_allocations:
            raise PreparationError(
                "base core metadata lacks allocation addresses; rebuild flare_heliopause"
            )

        resolved_normalizer = (
            key_normalizer
            if key_normalizer is not None
            else resolve_recipe_key_normalizer(importer.preparation, base_model_identity)
        )
        matched = resolve_base_views(
            patches, base_views, base_allocations, key_normalizer=resolved_normalizer
        )
        adapter_base_spans: list[dict[str, Any]] = []
        for item in matched:
            for span in item.base_spans:
                digest = importer.adapter_span_commitment(
                    0, span.allocation_name, span.byte_offset, span.byte_length
                )
                adapter_base_spans.append(
                    {
                        "allocation": span.allocation_name,
                        "fixed_va": span.allocation_fixed_va,
                        "byte_offset": span.byte_offset,
                        "byte_length": span.byte_length,
                        "base_payload_sha256": base64.b64encode(digest).decode("ascii"),
                    }
                )

    if output_path is not None:
        destination = Path(output_path)
        update_adapter_ref: tuple[Path, str] | None = None
    else:
        assert core_cache is not None
        adapter_key = _encode_adapter_cache_key(resolved_name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        entry_id = f"{base_hardware}-tp1-{stamp}"
        destination = Path(core_cache) / "adapters" / adapter_key / entry_id
        update_adapter_ref = (Path(core_cache) / "adapters" / "refs" / adapter_key, entry_id)

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    adapter_window = choose_disjoint_device_window(base_allocations, base_reservations)
    cuda_dev = torch.device("cuda", device)
    touched_va_spans = [
        (span.base_va, span.base_va + span.byte_length)
        for item in matched
        for span in item.base_spans
    ]

    alias_guard: AliasedFixedVaGuard | None = None
    storage: CoreStorage | None = None
    prepared: PreparedExecution | None = None

    with ModuleImages() as images:
        try:
            torch.cuda.set_device(device)
            torch.cuda.init()
            # Reserve and alias touched base fixed VAs BEFORE CoreStorage so CUDA places
            # the base 1 GiB reservations at their exact fixed addresses.
            alias_guard = AliasedFixedVaGuard(device, touched_va_spans)
            storage = CoreStorage(device=device, device_window=adapter_window)
            with storage:
                def _persist_tensor(src: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
                    contig = src.to(dtype=target_dtype).contiguous()
                    dst = persistent_empty(contig.shape, target_dtype, cuda_dev)
                    dst.copy_(contig)
                    storage.numeric_storage.record(dst)
                    return dst

                adapter_scale = _persist_tensor(torch.ones((1,), dtype=torch.float32), torch.float32)

                # Materialize adapter parameters into one contiguous persistent device allocation
                # (avoiding hundreds of 2 MiB caching-allocator segments during VMM remaps), pre-baking
                # static alpha / rank scaling in FP32 before casting to each target weight's dtype.
                dense_ops: list[tuple[str, torch.Tensor, tuple[torch.Tensor, ...]]] = []
                staged_ops: list[
                    tuple[
                        str,
                        str,
                        str,
                        tuple[int, int, int],
                        tuple[torch.Tensor, ...],
                        tuple[torch.Tensor, ...],
                    ]
                ] = []
                owned_tensors: list[torch.Tensor] = [adapter_scale]

                for item in matched:
                    base_target_gpu = _view_tensor_at_va(item, cuda_dev)
                    patch = item.patch
                    if isinstance(patch, LoraPatch):
                        a_gpu = _persist_tensor(patch.lora_a, item.dtype)
                        b_scaled = _persist_tensor(
                            patch.lora_b.to(dtype=torch.float32) * patch.alpha_scale, item.dtype
                        )
                        owned_tensors.extend((a_gpu, b_scaled))
                        op_kind = "lora_2d" if a_gpu.ndim == 2 else "lora_4d"
                        params: tuple[torch.Tensor, ...] = (a_gpu, b_scaled)
                    else:
                        assert isinstance(patch, LokrPatch)
                        scale = patch.alpha_scale
                        if patch.w1 is not None:
                            w1_gpu = _persist_tensor(
                                patch.w1.to(dtype=torch.float32) * scale, item.dtype
                            )
                            owned_tensors.append(w1_gpu)
                            w1_tensors: tuple[torch.Tensor, ...] = (w1_gpu,)
                        else:
                            assert patch.w1_a is not None and patch.w1_b is not None
                            w1_a_gpu = _persist_tensor(
                                patch.w1_a.to(dtype=torch.float32) * scale, item.dtype
                            )
                            w1_b_gpu = _persist_tensor(patch.w1_b, item.dtype)
                            owned_tensors.extend((w1_a_gpu, w1_b_gpu))
                            w1_tensors = (w1_a_gpu, w1_b_gpu)

                        if patch.w2 is not None:
                            w2_gpu = _persist_tensor(patch.w2, item.dtype)
                            owned_tensors.append(w2_gpu)
                            w2_tensors: tuple[torch.Tensor, ...] = (w2_gpu,)
                            w2_mode = "full"
                        elif patch.t2 is not None:
                            assert patch.w2_a is not None and patch.w2_b is not None
                            t2_gpu = _persist_tensor(patch.t2, item.dtype)
                            w2_a_gpu = _persist_tensor(patch.w2_a, item.dtype)
                            w2_b_gpu = _persist_tensor(patch.w2_b, item.dtype)
                            owned_tensors.extend((t2_gpu, w2_a_gpu, w2_b_gpu))
                            w2_tensors = (t2_gpu, w2_a_gpu, w2_b_gpu)
                            w2_mode = "tucker"
                        else:
                            assert patch.w2_a is not None and patch.w2_b is not None
                            w2_a_gpu = _persist_tensor(patch.w2_a, item.dtype)
                            w2_b_gpu = _persist_tensor(patch.w2_b, item.dtype)
                            owned_tensors.extend((w2_a_gpu, w2_b_gpu))
                            w2_tensors = (w2_a_gpu, w2_b_gpu)
                            w2_mode = "factor"
                        op_kind = f"lokr_{len(w1_tensors)}_{w2_mode}"
                        params = w1_tensors + w2_tensors

                    if item.mxfp8 is not None or item.nvfp4 is not None:
                        assert isinstance(base_target_gpu, tuple)
                        quant_kind = "mxfp8" if item.mxfp8 is not None else "nvfp4"
                        target = item.mxfp8 if item.mxfp8 is not None else item.nvfp4
                        assert target is not None
                        staged_ops.append(
                            (
                                quant_kind,
                                str(item.view["name"]),
                                op_kind,
                                (target.out_features, target.padded_in_features, target.in_features),
                                base_target_gpu,
                                params,
                            )
                        )
                    else:
                        assert isinstance(base_target_gpu, torch.Tensor)
                        dense_ops.append((op_kind, base_target_gpu, params))

                def _compute_delta(
                    op_kind: str,
                    params: tuple[torch.Tensor, ...],
                    target_shape: tuple[int, ...] | None = None,
                ) -> torch.Tensor:
                    if op_kind == "lora_2d":
                        a_t, b_t = params
                        return torch.mm(b_t, a_t)
                    if op_kind == "lora_4d":
                        a_t, b_t = params
                        assert target_shape is not None
                        return torch.mm(b_t.flatten(1), a_t.flatten(1)).reshape(target_shape)
                    _, w1_count_s, w2_mode = op_kind.split("_", 2)
                    w1_count = int(w1_count_s)
                    w1_parts = params[:w1_count]
                    w2_parts = params[w1_count:]
                    w1_mat = w1_parts[0] if w1_count == 1 else torch.mm(w1_parts[0], w1_parts[1])
                    if w2_mode == "full":
                        w2_mat = w2_parts[0]
                    elif w2_mode == "factor":
                        w2_mat = torch.mm(w2_parts[0], w2_parts[1])
                    else:
                        t2_t, w2_a_t, w2_b_t = w2_parts
                        w2_mat = torch.einsum("ijkl,oi,pj->opkl", t2_t, w2_a_t, w2_b_t)
                    return _kronecker_product(w1_mat, w2_mat)

                def _apply_dense() -> None:
                    scale_by_dtype: dict[torch.dtype, torch.Tensor] = {}
                    for op_kind, base_target, params in dense_ops:
                        delta = _compute_delta(op_kind, params, base_target.shape)
                        sc = scale_by_dtype.get(base_target.dtype)
                        if sc is None:
                            sc = adapter_scale.to(base_target.dtype)
                            scale_by_dtype[base_target.dtype] = sc
                        base_target.addcmul_(delta, sc)
                        del delta

                # Allocate one dedicated zero-payload fixed-VA staging buffer when any target
                # requires staged dequant -> accumulate -> requant across stacked adapters.
                staging_pool: Any = None
                adapter_staging: torch.Tensor | None = None
                export_zero_ranges: list[tuple[int, int]] = []
                buffers: dict[str, torch.Tensor] = {"adapter_scale": adapter_scale}
                staging_buffer_name = ""

                if staged_ops:
                    max_staging_elems = max(_staged_tensor_elems(item) for item in matched)
                    adapter_staging, staging_zero_range, staging_pool = storage.isolated_zero_buffer(
                        (max_staging_elems,), torch.float32
                    )
                    owned_tensors.append(adapter_staging)
                    export_zero_ranges.append(staging_zero_range)
                    buffers["adapter_staging"] = adapter_staging
                    staging_buffer_name = "adapter_staging"

                staged_begin: dict[str, Callable[..., None]] = {
                    "mxfp8": _mxfp8_begin_to_staging,
                    "nvfp4": _nvfp4_begin_to_staging,
                }
                staged_commit: dict[str, Callable[..., None]] = {
                    "mxfp8": _mxfp8_commit_from_staging,
                    "nvfp4": _nvfp4_commit_from_staging,
                }

                # Eager warmup to compile cuBLAS/PyTorch/Triton kernels before graph capture.
                capture_stream = torch.cuda.Stream(device=cuda_dev)
                graphs: dict[str, torch.cuda.CUDAGraph] = {}
                signatures: dict[str, GraphSignature] = {}
                patch_targets: dict[str, str] = {}

                with torch.no_grad():
                    with torch.cuda.stream(capture_stream):
                        with torch.cuda.use_mem_pool(storage.warmup_pool()):
                            if dense_ops:
                                _apply_dense()
                            for quant_kind, target_key, op_kind, (out_f, k_pad, in_f), base_tensors, params in staged_ops:
                                assert adapter_staging is not None
                                staged_2d = adapter_staging[: out_f * k_pad].view(out_f, k_pad)
                                staged_begin[quant_kind](*base_tensors, staged_2d)
                                delta = _compute_delta(op_kind, params)
                                _mxfp8_accumulate_to_staging(staged_2d, delta, adapter_scale, in_f)
                                del delta
                                staged_commit[quant_kind](
                                    staged_2d, *base_tensors, in_f, seed=_mxfp8_commit_seed(target_key)
                                )
                    capture_stream.synchronize()
                    torch.cuda.synchronize(device)

                    if dense_ops:
                        dense_graph = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(dense_graph, pool=storage.graph_pool, stream=capture_stream):
                            _apply_dense()
                        dense_graph.instantiate()
                        graphs["patch_accumulate"] = dense_graph
                        signatures["patch_accumulate"] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )

                    for idx, (quant_kind, target_key, op_kind, (out_f, k_pad, in_f), base_tensors, params) in enumerate(
                        staged_ops
                    ):
                        assert adapter_staging is not None
                        staged_2d = adapter_staging[: out_f * k_pad].view(out_f, k_pad)

                        g_begin = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_begin, pool=storage.graph_pool, stream=capture_stream):
                            staged_begin[quant_kind](*base_tensors, staged_2d)
                        g_begin.instantiate()
                        begin_name = f"patch_begin_{idx}"
                        graphs[begin_name] = g_begin
                        signatures[begin_name] = GraphSignature(
                            kind="patch_begin",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=(),
                        )
                        patch_targets[begin_name] = target_key

                        g_acc = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_acc, pool=storage.graph_pool, stream=capture_stream):
                            delta = _compute_delta(op_kind, params)
                            _mxfp8_accumulate_to_staging(staged_2d, delta, adapter_scale, in_f)
                            del delta
                        g_acc.instantiate()
                        acc_name = f"patch_accumulate_{idx}"
                        graphs[acc_name] = g_acc
                        signatures[acc_name] = GraphSignature(
                            kind="patch_accumulate",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=("adapter_scale",),
                        )
                        patch_targets[acc_name] = target_key

                        g_commit = torch.cuda.CUDAGraph(keep_graph=True)
                        with torch.cuda.graph(g_commit, pool=storage.graph_pool, stream=capture_stream):
                            staged_commit[quant_kind](
                                staged_2d, *base_tensors, in_f, seed=_mxfp8_commit_seed(target_key)
                            )
                        g_commit.instantiate()
                        commit_name = f"patch_commit_{idx}"
                        graphs[commit_name] = g_commit
                        signatures[commit_name] = GraphSignature(
                            kind="patch_commit",
                            batch_capacity=1,
                            token_capacity=1,
                            inputs=(),
                        )
                        patch_targets[commit_name] = target_key

                    torch.cuda.synchronize(device)

                patch_input_map = {
                    "patch_begin": {},
                    "patch_accumulate": contract_mod.patch_inputs(),
                    "patch_commit": {},
                }
                graph_contracts = contract_mod.graph_contracts(
                    signatures,
                    patch_input_map,
                    continuation=None,
                    patch_targets=patch_targets,
                )
                mc = contract_mod.model_contract(
                    vocabulary=0,
                    input_vocabulary=0,
                    page_tokens=0,
                    graphs=graph_contracts,
                    frontend=None,
                )

                class _AdapterPreparedExecution(PreparedExecution):
                    def close(self) -> None:
                        for g in self.graphs.values():
                            reset = getattr(g, "reset", None)
                            if callable(reset):
                                reset()
                        if alias_guard is not None:
                            alias_guard.close()

                resources: list[Any] = list(owned_tensors)
                if staging_pool is not None:
                    resources.append(staging_pool)
                prepared = _AdapterPreparedExecution(
                    device=device,
                    graphs=graphs,
                    buffers=buffers,
                    signatures=signatures,
                    max_active=1,
                    resources=tuple(resources),
                    export_zero_ranges=tuple(export_zero_ranges),
                    export_excluded_external_ranges=alias_guard.reservation_ranges,
                )
                adapter_meta: dict[str, Any] = {
                    "adapter_name": resolved_name,
                    "base_model_identity": base_model_identity,
                    "source_base_core_id": base64.b64encode(
                        bytes.fromhex(base_core_id_hex)
                    ).decode("ascii"),
                    "default_scale": float(default_scale),
                }
                if staging_buffer_name:
                    adapter_meta["staging_buffer"] = staging_buffer_name
                prepared.server_config = {
                    "model_id": resolved_name,
                    "assets": {},
                    "model_contract": mc,
                    "adapter": adapter_meta,
                    "adapter_base_spans": adapter_base_spans,
                }
                prepared.core_data = None
                prepared.rebuild_weights = None

                with export_options(core_cache):
                    export_result = export_core(
                        prepared,
                        images,
                        storage,
                        destination,
                        options={},
                        publisher=publisher,
                        progress=progress,
                        console=console,
                        staging=staging,
                        form=form,
                        use_cache=False,
                    )
        finally:
            if alias_guard is not None:
                alias_guard.close()
            if storage is not None:
                storage.close()

    if update_adapter_ref is not None:
        ref_path, entry_id = update_adapter_ref
        _atomic_write_text(ref_path, f"{entry_id}\n")

    return {
        "adapter_name": resolved_name,
        "base_model_identity": base_model_identity,
        "base_core_id": base_core_id_hex,
        "path": str(destination),
        "patched_weights": len(matched),
        "touched_bytes": sum(span.byte_length for item in matched for span in item.base_spans),
        "form": export_result.form,
    }


def cli_export_adapter(args) -> int:
    """CLI handler for `ignition-diffusion export-adapter`."""
    from ignition.cli.config import Configuration
    from ignition.cli.publishing import public_profiles
    from ignition.cli.serve import signing_publisher

    configuration = Configuration.load(args.config)
    profiles = public_profiles(args, configuration)
    publisher = signing_publisher(configuration, args)
    core_cache = configuration.directory("core_cache")
    hub_cache = configuration.directory("hub_cache")
    staging = configuration.directory("export_staging")
    result = export_adapter_core(
        base_core=args.base_core,
        adapter_source=args.adapter,
        publisher=publisher,
        source_profiles=profiles,
        output_path=args.output,
        core_cache=core_cache,
        hub_cache=hub_cache,
        staging=staging,
        adapter_name=args.name,
        default_scale=args.default_scale,
        weight_name=args.weight_name,
        deployment=args.deployment,
        device=args.gpu,
        form=args.form,
    )
    touched_mib = result["touched_bytes"] / (1024 * 1024)
    print(
        f"Exported adapter '{result['adapter_name']}' -> {result['path']} "
        f"({result['patched_weights']} weights, {touched_mib:.2f} MiB touched)"
    )
    return 0
