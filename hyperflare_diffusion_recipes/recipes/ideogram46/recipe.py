# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ideogram 4.6 dev single-GPU recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

IDEOGRAM46_REPOSITORY = "ideogram-ai/Ideogram-4.6-dev"
IDEOGRAM46_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"

DEFAULT_RESOLUTIONS = "1024x1024,1536x1024,1024x1536,2048x2048"
DEFAULT_STEPS = 12
MIN_STEPS = 1
MAX_STEPS = 50
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25
BASE_RESOLUTION: tuple[int, int] = (512, 512)

CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
REFERENCE_PATCH_SIZE = 4
REFERENCE_PIXEL_MULTIPLE = VAE_SPATIAL_COMPRESSION * REFERENCE_PATCH_SIZE  # 32
AE_CHANNELS = 32
IN_CHANNELS = AE_CHANNELS * PATCH_SIZE * PATCH_SIZE  # 128
REF_IN_CHANNELS = AE_CHANNELS * REFERENCE_PATCH_SIZE * REFERENCE_PATCH_SIZE  # 512
HIDDEN_SIZE = 4608  # 18 heads * 256 head_dim
TEXT_HIDDEN_DIM = 4096
TEXT_ACTIVATION_LAYERS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
IMAGE_POSITION_OFFSET = 65536

DEFAULT_MAX_TEXT_TOKENS = 512
MIN_TEXT_TOKENS = 64
MAX_TEXT_TOKENS = 1024
TEXT_TOKEN_MULTIPLE = 64
DEFAULT_MAX_REF_IMAGES = 1
MAX_REF_IMAGES_LIMIT = 2
REF_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1024),  # 32x32 = 1024 reference tokens
    (1280, 768),  # 40x24 = 960 reference tokens
    (768, 1280),  # 24x40 = 960 reference tokens
)
MAX_REF_TOKENS_PER_IMAGE = 1024

# Exact `<|im_start|>user\n{prompt}<|im_end|>\n` template; `Ideogram46TextEncoder` appends
# `<|im_start|>assistant\n` (`[151644, 77091, 198]`) when `ref_count == 0` (T2I mode).
IDEOGRAM46_CHAT_TEMPLATE = (
    "{{- '<|im_start|>user\\n' -}}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' and message.content -%}"
    "{%- if message.content is string -%}"
    "{{- message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '<|image_pad|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{- '<|im_end|>\\n' -}}"
)

# Safetensors sizes in ideogram-ai/Ideogram-4.6-dev (excluding assets/, magic_prompt_lora/):
# text_encoder (~16.3 GB) + transformer (~18.6 GB) + vae (~0.17 GB) = ~35.0 GB.
_IDEOGRAM46_STORED_BYTES = 35_000_000_000
_IDEOGRAM46_DEVICE_BYTES = 34_000_000_000

_DEFAULT_MAX_PATCH_TOKENS = (2048 // CANVAS_MULTIPLE) * (2048 // CANVAS_MULTIPLE)
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, HIDDEN_SIZE),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, IN_CHANNELS),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("ref_latents", (DEFAULT_MAX_REF_IMAGES * MAX_REF_TOKENS_PER_IMAGE, REF_IN_CHANNELS), "bfloat16"),
        ("ref_grids", (DEFAULT_MAX_REF_IMAGES, 2), "int32"),
        ("ref_count", (1,), "int32"),
    ),
)


def ideogram46_text_buckets(max_text_tokens: int) -> tuple[int, ...]:
    """Return increasing text-encoder token buckets covering `max_text_tokens`."""
    cap = int(max_text_tokens)
    buckets = [b for b in (128, 256, 512, 768) if b < cap]
    buckets.append(cap)
    return tuple(buckets)


@dataclass(frozen=True)
class Ideogram46Parameters(RecipeParameters):
    """Preparation parameters for single-GPU Ideogram 4.6 dev serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=4096,
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=MIN_STEPS,
        max_value=MAX_STEPS,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="default logit-normal flow-matching Euler step count (default: 12; runtime range 1..=50)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=MIN_TEXT_TOKENS,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=TEXT_TOKEN_MULTIPLE,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum prompt token sequence length encoded by Qwen3-VL (default: 512)",
        status_label=lambda v: f"max text tokens {v}",
    )
    max_reference_images: int = param(
        DEFAULT_MAX_REF_IMAGES,
        flag="--max-reference-images",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=0,
        max_value=MAX_REF_IMAGES_LIMIT,
        manifest_key="max_reference_images",
        dict_key="max_reference_images",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum reference images per edit request (0 disables VISION graph; default: 1)",
        status_label=lambda v: f"max refs {v}",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(f"ideogram-4.6-dev steps must be in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}")
        if not 0 <= self.max_reference_images <= MAX_REF_IMAGES_LIMIT:
            raise UsageError(
                f"ideogram-4.6-dev max_reference_images must be in [0, {MAX_REF_IMAGES_LIMIT}], "
                f"got {self.max_reference_images}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"ideogram-4.6-dev requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del context
        parsed = self.resolutions.parsed()
        max_patches = max(
            (res.width // CANVAS_MULTIPLE) * (res.height // CANVAS_MULTIPLE) for res in parsed
        )
        extra_regions: tuple[tuple[str, tuple[int, ...], str], ...] = ()
        if self.max_reference_images > 0:
            extra_regions = (
                (
                    "ref_latents",
                    (self.max_reference_images * MAX_REF_TOKENS_PER_IMAGE, REF_IN_CHANNELS),
                    "bfloat16",
                ),
                ("ref_grids", (self.max_reference_images, 2), "int32"),
                ("ref_count", (1,), "int32"),
            )
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens, HIDDEN_SIZE),
            latent_shape=(max_patches, IN_CHANNELS),
            prompt_dtype="bfloat16",
            latent_dtype="float32",
            extra_regions=extra_regions,
        )
        return replace(costs, state_row_bytes=row_bytes)


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare captured graphs for single-GPU Ideogram 4.6 dev."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Ideogram 4.6 dev preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        model_id=plan.checkpoint.repository,
        served_model_name=plan.checkpoint.served_model_name or RECIPE.served_model_name,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="ideogram46",
    served_model_name="Ideogram-4.6-dev",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="ideogram-4.6-dev",
            repository=IDEOGRAM46_REPOSITORY,
            revision=IDEOGRAM46_REVISION,
            architecture="Ideogram46Pipeline",
            stored_bytes=_IDEOGRAM46_STORED_BYTES,
            device_bytes=_IDEOGRAM46_DEVICE_BYTES,
            served_model_name="Ideogram-4.6-dev",
        ),
    ),
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=Ideogram46Parameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=4 << 30,
            ),
        }
    ),
)
