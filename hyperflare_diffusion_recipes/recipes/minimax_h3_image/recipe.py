# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3-Image text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition import parameters
from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    DENOISE_BATCH_CAPACITIES,
    PROMPT_ENCODER_RAW_TEXT,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1536x1024,1024x1536,2048x2048"
FIXED_PDD_STEPS = 6
CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
PATCH_SIZE = (1, 2, 2)
LATENT_CHANNELS = 24
TEXT_EMBED_DIM = 5120
TEXT_ENCODER_LAYER = 50
MAX_SEQUENCE_LENGTH = 4096
DEFAULT_MAX_TEXT_TOKENS = 512


@dataclass(frozen=True)
class DenoiseBatchParameters(parameters.ParameterGroup):
    """Capture single-rank denoising graphs up to the requested batch capacity."""

    max_denoise_batch: int = param(
        1,
        flag="--max-denoise-batch",
        group="diffusion options",
        value_type=int,
        choices=DENOISE_BATCH_CAPACITIES,
        scope=ParameterScope.COMBINE,
        help="largest denoise batch to capture, up to --max-concurrency (above 1 requires a single GPU)",
        status_label=lambda v: f"max denoise batch {v}" if v > 1 else None,
    )

    def validate(self, context: ParameterContext) -> None:
        batch = self.max_denoise_batch
        if type(batch) is not int or batch not in DENOISE_BATCH_CAPACITIES:
            raise UsageError(f"--max-denoise-batch must be one of {DENOISE_BATCH_CAPACITIES}")
        if batch > context.root.max_concurrency:
            raise UsageError("--max-denoise-batch cannot exceed --max-concurrency")
        if batch > 1 and (context.world_size not in (None, 1) or context.root.tensor_parallel not in (None, 1)):
            raise UsageError("--max-denoise-batch above 1 requires a single GPU")

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        return tuple(n for n in world_sizes if n == 1) if self.max_denoise_batch > 1 else world_sizes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if self.max_denoise_batch == 1:
            return costs
        # Serialized graphs share peak scratch. Each request retains just one state row.
        params = context.root
        patches = max(r.area for r in params.resolutions.parsed()) // CANVAS_MULTIPLE**2
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(params.max_text_tokens, TEXT_EMBED_DIM), latent_shape=(patches, _PATCH_DIM)
        )
        return replace(costs, state_row_bytes=row_bytes, graph_bytes=costs.graph_bytes * self.max_denoise_batch)

    def manifest_parameters(self, context: ParameterContext):
        return super().manifest_parameters(context) if self.max_denoise_batch > 1 else []

    def to_dict(self, context: ParameterContext | None = None):
        return super().to_dict(context) if self.max_denoise_batch > 1 else {}


# Diffusers-formatted component safetensors bytes in MiniMaxAI/MiniMax-H3-Image:
# text_encoder (66,714,912,872) + transformer_diffusers (66,289,430,576) + vae_diffusers (2,336,973,400).
_MINIMAX_H3_IMAGE_STORED_BYTES = 135_341_316_848
# Resident T2I device weights after dropping Qwen3-VL layers 50..63, lm_head, visual tower, and VAE encoder.
_MINIMAX_H3_IMAGE_DEVICE_BYTES = 123_500_000_000

# Worst-case default slot row size at 2048x2048 (64x64 patches = 4,096 rows of 96 FP32 values)
# plus 512 BF16 prompt embedding vectors of width 5,120.
_DEFAULT_MAX_IMAGE_TOKENS = (2048 // CANVAS_MULTIPLE) * (2048 // CANVAS_MULTIPLE)
_PATCH_DIM = LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, TEXT_EMBED_DIM),
    latent_shape=(_DEFAULT_MAX_IMAGE_TOKENS, _PATCH_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


@dataclass(frozen=True)
class MiniMaxH3ImageParameters(RecipeParameters):
    """Preparation parameters for MiniMax-H3-Image text-to-image serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=512,
        max_side=4096,
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=64,
        max_value=MAX_SEQUENCE_LENGTH,
        multiple_of=64,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum verbatim prompt tokens encoded by Qwen3-VL layer 50",
        status_label=lambda v: f"max text tokens {v}",
    )
    denoise: DenoiseBatchParameters = DenoiseBatchParameters()
    # Fixed by the distilled 6-head PDD checkpoint; kept read-only in the manifest.
    steps: int = param(
        FIXED_PDD_STEPS,
        cli=False,
        value_type=int,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
    )
    # MiniMax-H3-Image tokenizes prompts verbatim with no chat template or special tokens.
    prompt_encoder: str = param(
        PROMPT_ENCODER_RAW_TEXT,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def capacity_relief_options(self, attempt, context: ParameterContext) -> list[str]:
        return super().capacity_relief_options(
            lambda p: attempt(p) if p.max_concurrency >= self.denoise.max_denoise_batch else None, context
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steps != FIXED_PDD_STEPS:
            raise UsageError(
                f"minimax-h3-image uses a fixed {FIXED_PDD_STEPS}-step PDD schedule, got {self.steps}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_RAW_TEXT:
            raise UsageError(
                f"minimax-h3-image requires prompt_encoder={PROMPT_ENCODER_RAW_TEXT!r}, got {self.prompt_encoder!r}"
            )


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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for MiniMax-H3-Image."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise NotImplementedError(
            "MiniMax-H3-Image multi-rank tensor-parallel capture is not implemented yet; "
            "single-rank preparation runs via bootstrap.prepare(...)"
        )
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report per-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="minimax_h3_image",
    served_model_name="MiniMax-H3-Image",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="minimax-h3-image",
            repository="MiniMaxAI/MiniMax-H3-Image",
            revision="8ced60068623def5b74b4d10558117cb61d6482d",
            architecture="MiniMaxH3ImageTransformer2DModel",
            stored_bytes=_MINIMAX_H3_IMAGE_STORED_BYTES,
            device_bytes=_MINIMAX_H3_IMAGE_DEVICE_BYTES,
        ),
    ),
    context=MAX_SEQUENCE_LENGTH,
    page_tokens=0,
    parameters=MiniMaxH3ImageParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {1: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30)} |
        {
            2: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
            4: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
            8: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
        }
    ),
)
