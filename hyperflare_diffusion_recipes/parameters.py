# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python diffusion preparation parameters and state-row size helpers.

This module imports no GPU, PyTorch, or Diffusers libraries so recipe
declarations and CLI help load offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import ClassVar

from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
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


def omni_prefix_costs(costs, params, *, copies, layers, heads, head_dim, stride, default_rows, default_text):
    """Replace the fixed text-only pool estimate and account for one active SDPA buffer per branch."""
    from ignition.components.capacity import request_capacity

    patches = max(r.width * r.height for r in params.resolutions.parsed()) // stride**2
    slots = 1 + request_capacity(params.max_concurrency)
    planes = copies * layers * 2 * heads * head_dim * 2
    pool_delta = slots * params.max_text_tokens - default_rows * default_text
    scratch_tokens = params.max_text_tokens + patches
    return replace(costs, graph_bytes=costs.graph_bytes + (pool_delta + scratch_tokens) * planes)


def text_projection_elements(*, layers: int, hidden: int, query: int, kv: int, intermediate: int) -> int:
    """Count the retained Q/K/V/O and gate/up/down matrices, excluding bias and normalization."""
    return layers * hidden * (2 * (query + kv) + 3 * intermediate)


@dataclass(frozen=True)
class DiffusionQuantizationParameters(RecipeParameters):
    """Independent formats for a diffusion transformer and its language encoder."""

    text_elements: ClassVar[int]
    dit_elements: ClassVar[int]
    quantization: str = param(
        "bf16", flag="--quantization", group="diffusion options", choices=("bf16", "mxfp8"),
        manifest_key="quantization", dict_key="quantization", scope=ParameterScope.COMBINE,
        repro_always=True, help="weight format for diffusion attention and feed-forward projections",
        status_label=lambda v: f"quantization {v}",
    )
    text_encoder_quantization: str = param(
        "auto", flag="--text-encoder-quantization", group="diffusion options",
        choices=("auto", "mxfp8", "bf16"), manifest_key="text_encoder_quantization",
        dict_key="text_encoder_quantization", scope=ParameterScope.COMBINE, repro_always=True,
        help="language projection format (auto selects MXFP8 only with --quantization mxfp8)",
        status_label=lambda v: f"text encoder quantization {v}",
    )

    @property
    def text_format(self) -> str:
        if self.text_encoder_quantization == "auto":
            return "mxfp8" if self.quantization == "mxfp8" else "bf16"
        return self.text_encoder_quantization

    def resolve(self, args, configuration, alias, context):
        resolved = super().resolve(args, configuration, alias, context)
        return replace(resolved, text_encoder_quantization=resolved.text_format)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        base = super().adjust_weights_bytes(weights_bytes, context)
        elements = self.text_elements if self.text_format == "mxfp8" else 0
        if self.quantization == "mxfp8":
            elements += self.dit_elements
        # The declared matrices tile exactly: 32 BF16 values become 32 E4M3 bytes and one scale.
        return base - (elements // 32 * 31) // (context.world_size or 1)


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
