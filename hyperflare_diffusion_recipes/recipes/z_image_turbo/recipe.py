# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Z-Image-Turbo single-GPU text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.parameters import ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    DENOISE_BATCH_CAPACITIES,
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1280x720,720x1280,1536x1024,1024x1536"
DEFAULT_STEPS = 8
DEFAULT_SHIFT = 3.0
CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
SEQ_MULTI_OF = 32
LATENT_CHANNELS = 16
TEXT_EMBED_DIM = 2560
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 1024

# Exact safetensors bytes in Tongyi-MAI/Z-Image-Turbo:
# text_encoder (8,044,982,000) + transformer (24,619,690,888) + vae (167,666,902).
_Z_IMAGE_TURBO_STORED_BYTES = 32_832_339_790
# Single-GPU BF16 resident weights after dropping Qwen3 final layer/norm and VAE encoder.
_Z_IMAGE_TURBO_DEVICE_BYTES = 32_600_000_000

# Worst-case default slot row size at 1536x1024 (6,144 packed 2x2 patches of 16 channels = 64 FP32 values)
# plus 512 BF16 prompt embedding vectors of width 2,560.
_DEFAULT_MAX_PATCH_TOKENS = (1536 // CANVAS_MULTIPLE) * (1024 // CANVAS_MULTIPLE)
_PATCH_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, TEXT_EMBED_DIM),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, _PATCH_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


@dataclass(frozen=True)
class ZImageTurboParameters(RecipeParameters):
    """Preparation parameters for single-GPU Z-Image-Turbo text-to-image serving."""

    def adjust_rank_costs(self, costs: RankCosts, context) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        # Serialized graphs share one pool. Budget its peak at the widest batch,
        # not the sum of the widths. Each request still owns one state row.
        return replace(costs, graph_bytes=costs.graph_bytes * self.max_denoise_batch)

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
    )
    max_denoise_batch: int = param(
        1,
        flag="--max-denoise-batch",
        group="diffusion options",
        value_type=int,
        choices=DENOISE_BATCH_CAPACITIES,
        min_value=1,
        max_attr="max_concurrency",
        manifest_key="max_denoise_batch",
        dict_key="max_denoise_batch",
        scope=ParameterScope.COMBINE,
        help="largest denoise batch to capture, up to --max-concurrency (default: 1)",
        status_label=lambda v: f"max denoise batch {v}",
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=50,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="number of rectified-flow Euler denoising steps (default: 8 for Z-Image-Turbo)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=SEQ_MULTI_OF,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=SEQ_MULTI_OF,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum chat-templated prompt tokens encoded by Qwen3 penultimate layer",
        status_label=lambda v: f"max text tokens {v}",
    )
    shift: float = param(
        DEFAULT_SHIFT,
        cli=False,
        value_type=float,
        manifest_key="flow_shift",
        dict_key="flow_shift",
        scope=ParameterScope.COMBINE,
    )
    # ZImagePipeline formats prompts with Qwen3's chat template (add_generation_prompt=True, enable_thinking=True).
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for Z-Image-Turbo."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Z-Image-Turbo preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="z_image_turbo",
    served_model_name="Z-Image-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="z-image-turbo",
            repository="Tongyi-MAI/Z-Image-Turbo",
            revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            architecture="ZImageTransformer2DModel",
            stored_bytes=_Z_IMAGE_TURBO_STORED_BYTES,
            device_bytes=_Z_IMAGE_TURBO_DEVICE_BYTES,
        ),
    ),
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=ZImageTurboParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
        }
    ),
)
