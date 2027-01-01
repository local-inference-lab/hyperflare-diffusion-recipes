# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python diffusion preparation parameters and state-row size helpers.

This module imports no GPU, PyTorch, or Diffusers libraries so recipe
declarations and CLI help load offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import ClassVar

from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    param,
)

STATE_ROW_ALIGNMENT = 256

# Prompt encoder identifiers matching Helios frontend contracts.
PROMPT_ENCODER_JINJA = "PROMPT_JINJA"
PROMPT_ENCODER_RAW_TEXT = "PROMPT_RAW_TEXT"

_DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}


def align_up(value: int, alignment: int = STATE_ROW_ALIGNMENT) -> int:
    """Round a non-negative byte offset up to the next multiple of `alignment`."""
    if type(value) is not int or value < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(alignment) is not int or alignment <= 0:
        raise ValueError("alignment must be a positive integer")
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class Resolution:
    """One prepared output canvas expressed as `(width, height)` in pixels."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width <= 0 or type(self.height) is not int or self.height <= 0:
            raise ValueError(f"resolution dimensions must be positive integers, got {self.width}x{self.height}")

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def area(self) -> int:
        return self.width * self.height


def parse_resolution(spec: str) -> Resolution:
    """Parse one `WIDTHxHEIGHT` resolution token."""
    if not isinstance(spec, str):
        raise UsageError(f"resolution must be a WIDTHxHEIGHT string, got {spec!r}")
    token = spec.strip().lower()
    parts = token.split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise UsageError(f"invalid resolution {spec!r}; expected WIDTHxHEIGHT such as 1024x1024")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise UsageError(f"resolution dimensions must be positive: {spec!r}")
    return Resolution(width=width, height=height)


def parse_resolutions(spec: str, *, multiple: int = 16, min_side: int = 64, max_side: int = 4096) -> tuple[Resolution, ...]:
    """Parse and validate a comma-separated list of unique `WIDTHxHEIGHT` canvases."""
    if not isinstance(spec, str) or not spec.strip():
        raise UsageError("resolutions must be a non-empty comma-separated list of WIDTHxHEIGHT entries")
    seen: set[Resolution] = set()
    parsed: list[Resolution] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            raise UsageError(f"empty entry in resolution list {spec!r}")
        res = parse_resolution(item)
        if res.width < min_side or res.height < min_side or res.width > max_side or res.height > max_side:
            raise UsageError(
                f"resolution {res.label} is outside supported bounds [{min_side}, {max_side}]"
            )
        if res.width % multiple or res.height % multiple:
            raise UsageError(
                f"resolution {res.label} must have width and height divisible by {multiple}"
            )
        if res not in seen:
            seen.add(res)
            parsed.append(res)
    return tuple(parsed)


def format_resolutions(resolutions: tuple[Resolution, ...]) -> str:
    """Format a tuple of resolutions into a canonical comma-separated string."""
    return ",".join(res.label for res in resolutions)


def diffusion_text_buckets(max_text_tokens: int, *, min_bucket: int = 64) -> tuple[int, ...]:
    """Return ascending prompt token capacities up to `max_text_tokens`."""
    if type(max_text_tokens) is not int or max_text_tokens <= 0:
        raise ValueError(f"max_text_tokens must be positive, got {max_text_tokens}")
    if type(min_bucket) is not int or min_bucket <= 0:
        raise ValueError(f"min_bucket must be positive, got {min_bucket}")
    buckets: list[int] = []
    size = min_bucket
    while size < max_text_tokens:
        buckets.append(size)
        size *= 2
    buckets.append(max_text_tokens)
    return tuple(buckets)


def estimate_diffusion_state_row_bytes(
    *,
    prompt_shape: tuple[int, ...],
    latent_shape: tuple[int, ...],
    prompt_dtype: str = "bfloat16",
    latent_dtype: str = "float32",
    extra_regions: tuple[tuple[str, tuple[int, ...], str], ...] = (),
) -> int:
    """Compute the 256-byte-aligned `STATE_ROWS` stride for one diffusion request slot.

    The region order and alignment match `DiffusionStateLayout.from_diffusion_specs`
    and `ignition.components.state.StateLayout.from_specs`: `prompt_embeds`,
    `text_length` (`int32[1]`), `latents`, `step_index` (`int32[1]`), `seed`
    (`int64[1]`), followed by any `extra_regions`.
    """
    specs: list[tuple[str, tuple[int, ...], str]] = [
        ("prompt_embeds", tuple(prompt_shape), prompt_dtype),
        ("text_length", (1,), "int32"),
        ("latents", tuple(latent_shape), latent_dtype),
        ("step_index", (1,), "int32"),
        ("seed", (1,), "int64"),
    ]
    specs.extend(extra_regions)
    offset = 0
    for name, shape, dtype_name in specs:
        if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"state region {name!r} requires positive integer extents, got {shape!r}")
        if dtype_name not in _DTYPE_BYTES:
            raise ValueError(f"unsupported state region dtype {dtype_name!r}")
        offset = align_up(offset, STATE_ROW_ALIGNMENT)
        offset += math.prod(shape) * _DTYPE_BYTES[dtype_name]
    return align_up(offset, STATE_ROW_ALIGNMENT)


def resolve_ignition_prompt_encoder(name: str):
    """Return the matching `ignition.preparation.frontend.PromptEncoder` member when defined."""
    from ignition.preparation.frontend import PromptEncoder

    return getattr(PromptEncoder, name, name)


@dataclass(frozen=True)
class DiffusionResolutionsParameters(ParameterGroup):
    """Prepared output canvas catalog for captured diffusion graphs."""

    default_group: ClassVar[str | None] = "diffusion options"

    catalog: str = param(
        "1024x1024",
        flag="--resolutions",
        metavar="WxH[,WxH...]",
        manifest_key="resolutions",
        dict_key="resolutions",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="comma-separated output WIDTHxHEIGHT resolutions to capture",
        status_label=lambda v: f"resolutions {v}",
    )

    # Recipe domain constraints (never CLI flags or manifest entries).
    spatial_multiple: int = 16
    min_side: int = 256
    max_side: int = 4096

    def parsed(self) -> tuple[Resolution, ...]:
        """Parse and validate the configured resolution list."""
        return parse_resolutions(
            self.catalog,
            multiple=self.spatial_multiple,
            min_side=self.min_side,
            max_side=self.max_side,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        self.parsed()


@dataclass(frozen=True)
class VideoVariant:
    """One prepared video output variant expressed as `(width, height, frames)`."""

    width: int
    height: int
    frames: int

    def __post_init__(self) -> None:
        if (
            type(self.width) is not int
            or self.width <= 0
            or type(self.height) is not int
            or self.height <= 0
            or type(self.frames) is not int
            or self.frames <= 0
        ):
            raise ValueError(
                f"video variant dimensions must be positive integers, got {self.width}x{self.height}x{self.frames}"
            )

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}x{self.frames}"

    @property
    def size_label(self) -> str:
        return f"{self.width}x{self.height}"


def parse_video_variant(spec: str) -> VideoVariant:
    """Parse one `WIDTHxHEIGHTxFRAMES` video variant token."""
    if not isinstance(spec, str):
        raise UsageError(f"video variant must be a WIDTHxHEIGHTxFRAMES string, got {spec!r}")
    token = spec.strip().lower()
    parts = token.split("x")
    if len(parts) != 3 or any(not part.isdigit() for part in parts):
        raise UsageError(
            f"invalid video variant {spec!r}; expected WIDTHxHEIGHTxFRAMES such as 832x480x49"
        )
    width, height, frames = (int(part) for part in parts)
    if width <= 0 or height <= 0 or frames <= 0:
        raise UsageError(f"video variant dimensions must be positive: {spec!r}")
    return VideoVariant(width=width, height=height, frames=frames)


def parse_video_variants(
    spec: str,
    *,
    spatial_multiple: int = 32,
    min_side: int = 64,
    max_side: int = 4096,
    temporal_stride: int = 4,
    temporal_remainder: int = 1,
    min_frames: int = 5,
    max_frames: int = 241,
) -> tuple[VideoVariant, ...]:
    """Parse and validate a comma-separated list of unique `WIDTHxHEIGHTxFRAMES` variants."""
    if not isinstance(spec, str) or not spec.strip():
        raise UsageError(
            "video variants must be a non-empty comma-separated list of WIDTHxHEIGHTxFRAMES entries"
        )
    seen: set[VideoVariant] = set()
    parsed: list[VideoVariant] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            raise UsageError(f"empty entry in video variant list {spec!r}")
        variant = parse_video_variant(item)
        if (
            variant.width < min_side
            or variant.height < min_side
            or variant.width > max_side
            or variant.height > max_side
        ):
            raise UsageError(
                f"video variant {variant.label} spatial dimensions are outside [{min_side}, {max_side}]"
            )
        if variant.width % spatial_multiple or variant.height % spatial_multiple:
            raise UsageError(
                f"video variant {variant.label} width and height must be divisible by {spatial_multiple}"
            )
        if variant.frames < min_frames or variant.frames > max_frames:
            raise UsageError(
                f"video variant {variant.label} frames must lie in [{min_frames}, {max_frames}]"
            )
        if temporal_stride > 1 and (variant.frames - temporal_remainder) % temporal_stride != 0:
            raise UsageError(
                f"video variant {variant.label} frame count must satisfy "
                f"{temporal_stride}k + {temporal_remainder} (stride {temporal_stride})"
            )
        if variant not in seen:
            seen.add(variant)
            parsed.append(variant)
    return tuple(parsed)


def format_video_variants(variants: tuple[VideoVariant, ...]) -> str:
    """Format a tuple of video variants into a canonical comma-separated string."""
    return ",".join(v.label for v in variants)


@dataclass(frozen=True)
class DiffusionVideoVariantsParameters(ParameterGroup):
    """Prepared `WIDTHxHEIGHTxFRAMES` output catalog for captured video diffusion graphs."""

    default_group: ClassVar[str | None] = "diffusion options"

    catalog: str = param(
        "832x480x49",
        flag="--video-variants",
        metavar="WxHxT[,WxHxT...]",
        manifest_key="video_variants",
        dict_key="video_variants",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="comma-separated output WIDTHxHEIGHTxFRAMES video variants to capture",
        status_label=lambda v: f"video variants {v}",
    )

    spatial_multiple: int = 32
    min_side: int = 64
    max_side: int = 4096
    temporal_stride: int = 4
    temporal_remainder: int = 1
    min_frames: int = 5
    max_frames: int = 241

    def parsed(self) -> tuple[VideoVariant, ...]:
        """Parse and validate the configured video variant list."""
        return parse_video_variants(
            self.catalog,
            spatial_multiple=self.spatial_multiple,
            min_side=self.min_side,
            max_side=self.max_side,
            temporal_stride=self.temporal_stride,
            temporal_remainder=self.temporal_remainder,
            min_frames=self.min_frames,
            max_frames=self.max_frames,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        self.parsed()

