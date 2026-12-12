# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3-Image text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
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

# Diffusers-formatted component safetensors bytes in MiniMaxAI/MiniMax-H3-Image:
# text_encoder (66,714,912,872) + transformer_diffusers (66,289,430,576) + vae_diffusers (2,336,973,400).
_MINIMAX_H3_IMAGE_STORED_BYTES = 135_341_316_848
# Resident T2I device weights after dropping Qwen3-VL layers 50..63, lm_head, visual tower, and VAE encoder.
_MINIMAX_H3_IMAGE_DEVICE_BYTES = 123_500_000_000

TP_SIZES = (1, 2, 4)
# Only the BF16 projection matrices are partitioned. The 50 packed blocks and
# two text refiners share the attention and SwiGLU geometry. Only packed blocks
# project the timestep to six modulation vectors for each of three modalities.
_DIT_WIDTH = 5376
_SHARDED_BYTES = 2 * _DIT_WIDTH * (
    (50 + 2) * (4 * 56 * 128 + 3 * 14336) + 50 * 6 * 3 * 2688
)
_REPLICATED_BYTES = _MINIMAX_H3_IMAGE_DEVICE_BYTES - _SHARDED_BYTES

_DEFAULT_CANVASES = DiffusionResolutionsParameters(
    catalog=DEFAULT_RESOLUTIONS,
    spatial_multiple=CANVAS_MULTIPLE,
    min_side=512,
    max_side=4096,
)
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

    resolutions: DiffusionResolutionsParameters = _DEFAULT_CANVASES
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

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if context.world_size is not None and (type(context.world_size) is not int or context.world_size not in TP_SIZES):
            raise UsageError(f"minimax-h3-image requires 1, 2 or 4 ranks, got {context.world_size}")
        if self.steps != FIXED_PDD_STEPS:
            raise UsageError(
                f"minimax-h3-image uses a fixed {FIXED_PDD_STEPS}-step PDD schedule, got {self.steps}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_RAW_TEXT:
            raise UsageError(
                f"minimax-h3-image requires prompt_encoder={PROMPT_ENCODER_RAW_TEXT!r}, got {self.prompt_encoder!r}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        # Ignition divides the full resident estimate evenly before calling this hook.
        world = context.world_size or 1
        return super().adjust_weights_bytes(weights_bytes, context) + _REPLICATED_BYTES * (world - 1) // world

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        canvases = self.resolutions.parsed()
        patches = max(res.area for res in canvases) // CANVAS_MULTIPLE**2
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens, TEXT_EMBED_DIM), latent_shape=(patches, _PATCH_DIM)
        )
        world = context.world_size or 1
        graph_bytes = costs.graph_bytes + sum(3 * res.area for res in canvases)
        if world > 1:
            # Two PCIe slots, each with up to world pull and payload shards,
            # two tagged shards per peer, and a two-shot payload plus result.
            payload = (self.max_text_tokens + patches) * _DIT_WIDTH * 2
            graph_bytes += 8 * world * payload
        return replace(costs, state_row_bytes=row_bytes, graph_bytes=graph_bytes)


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
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_rank

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        revision=plan.checkpoint.revision,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
        ranks=ranks, checkpoint=plan.checkpoint,
    )


def usage(prepared):
    """Report per-rank device memory usage after preparation."""
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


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
        {
            world: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30)
            for world in TP_SIZES
        }
    ),
)
