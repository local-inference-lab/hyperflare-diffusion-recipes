# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3-Super-Text2Image-4Step single-GPU omni (text + image) recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.

The omni transformer and Wan decoder stay resident across all stages. The
MXFP8 estimate for the transformer linears alone is about 60 GiB. Neither
prefix recomputation nor VAE tiling makes this an 8 GiB checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.components.capacity import request_capacity
from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    STATE_ROW_ALIGNMENT,
    DiffusionResolutionsParameters,
    align_up,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,768x768"
FIXED_DISTILLED_STEPS = 4
DISTILLED_SIGMAS: tuple[float, ...] = (
    1.0,
    0.9375,
    0.8333333333333334,
    0.625,
)
CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
LATENT_PATCH_SIZE = 2
LATENT_CHANNELS = 48
PATCH_LATENT_DIM = LATENT_CHANNELS * LATENT_PATCH_SIZE * LATENT_PATCH_SIZE
NUM_HIDDEN_LAYERS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_SIZE = 5120
PAGE_TOKENS = 64
DEFAULT_CONTEXT = 32768
DEFAULT_PREFILL_CHUNK = 512
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 1024
TEXT_TOKEN_MULTIPLE = 32
DEFAULT_QUANTIZATION = "mxfp8"
QUANTIZATION_CHOICES: tuple[str, ...] = ("mxfp8", "bf16")
DIFFUSION_PREFIX_CHOICES = ("cached", "recompute")

SYSTEM_PROMPT_IMAGE = "You are a helpful assistant who will generate images from a give prompt."

# Exact safetensors bytes in nvidia/Cosmos3-Super-Text2Image-4Step (revision 9bd20f4d5a59a90c43a26acbf94806555c0ca885):
# transformer (127,997,348,864 B) + vae (1,409,400,600 B).
_COSMOS3_T2I_STORED_BYTES = 129_406_749_464

# Single-GPU omni MXFP8 resident footprint keeping lm_head and norm (dropping only audio/action heads and VAE encoder):
# 64 layers of MXFP8 understanding + generation attention/MLP linears (~59.94 GiB)
# + BF16 embed_tokens (~1.45 GiB) + BF16 lm_head (~1.45 GiB) + BF16/FP32 norms/heads (~12 MiB)
# + BF16 Wan VAE decoder (~1.03 GiB) + fixed 5-row diffusion_state_pool (~643.75 MiB) + MXFP8 workspace (~100 MiB).
_COSMOS3_T2I_DEVICE_BYTES = 69_750_000_000

# Understanding-pathway weights read per text decode token:
# 64 layers of MXFP8 understanding attention/MLP (~29.97 GiB) + BF16 lm_head (~1.45 GiB) + norms (~1 MiB).
_COSMOS3_T2I_DECODE_WEIGHT_BYTES = 33_740_000_000


def _estimate_text_page_bytes(
    *,
    num_layers: int = NUM_HIDDEN_LAYERS,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    page_tokens: int = PAGE_TOKENS,
    dtype_bytes: int = 2,
) -> int:
    return num_layers * 2 * page_tokens * num_kv_heads * head_dim * dtype_bytes


def _estimate_text_state_row_bytes(
    *,
    num_layers: int = NUM_HIDDEN_LAYERS,
    hidden_size: int = HIDDEN_SIZE,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    page_tokens: int = PAGE_TOKENS,
    kv_dtype_bytes: int = 2,
) -> int:
    plane_bytes = page_tokens * num_kv_heads * head_dim * kv_dtype_bytes
    offset = 0
    for _ in range(num_layers * 2):
        offset = align_up(offset, STATE_ROW_ALIGNMENT) + plane_bytes
    offset = align_up(offset, STATE_ROW_ALIGNMENT) + hidden_size * 2  # last_hidden (BF16).
    offset = align_up(offset, STATE_ROW_ALIGNMENT) + 8  # consumed_tokens (int64).
    return align_up(offset, STATE_ROW_ALIGNMENT)


_DEFAULT_PAGE_BYTES = _estimate_text_page_bytes()
_DEFAULT_TEXT_STATE_ROW_BYTES = _estimate_text_state_row_bytes()
_DEFAULT_CANVASES = DiffusionResolutionsParameters(
    catalog=DEFAULT_RESOLUTIONS, spatial_multiple=CANVAS_MULTIPLE, min_side=256, max_side=1536,
)


@dataclass(frozen=True)
class Cosmos3T2IParameters(RecipeParameters):
    """Preparation parameters for single-GPU Cosmos3-Super-Text2Image-4Step omni serving."""

    resolutions: DiffusionResolutionsParameters = _DEFAULT_CANVASES
    steps: int = param(
        FIXED_DISTILLED_STEPS,
        cli=False,
        value_type=int,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=TEXT_TOKEN_MULTIPLE,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=TEXT_TOKEN_MULTIPLE,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum spliced prompt tokens cached in the diffusion understanding KV prefix",
        status_label=lambda v: f"max text tokens {v}",
    )
    quantization: str = param(
        DEFAULT_QUANTIZATION,
        flag="--quantization",
        group="diffusion options",
        metavar="MODE",
        choices=QUANTIZATION_CHOICES,
        manifest_key="quantization",
        dict_key="quantization",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="transformer layer linear weight format: mxfp8 (default) or bf16",
        status_label=lambda v: f"quantization {v}",
    )
    diffusion_prefix: str = param(
        "cached",
        flag="--diffusion-prefix",
        group="diffusion options",
        choices=DIFFUSION_PREFIX_CHOICES,
        manifest_key="diffusion_prefix",
        dict_key="diffusion_prefix",
        scope=ParameterScope.COMBINE,
        help="cache prefix KV (cached) or store token IDs and rerun the text encoder at each step (recompute)",
    )
    vae_tile_size: int = param(
        0,
        flag="--vae-tile-size",
        group="diffusion options",
        metavar="PIXELS",
        value_type=int,
        min_value=0,
        max_value=1536,
        multiple_of=256,
        manifest_key="vae_tile_size",
        dict_key="vae_tile_size",
        scope=ParameterScope.COMBINE,
        help="Wan decode tile side in pixels with one-quarter overlap (0: full frame); tiling can change pixels",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def diffusion_state_bytes(self) -> int:
        """Size the fixed image pool, including the null row and padded request slots."""
        patch_stride = VAE_SPATIAL_COMPRESSION * LATENT_PATCH_SIZE
        patches = max(r.area for r in self.resolutions.parsed()) // patch_stride**2
        recompute = self.diffusion_prefix == "recompute"
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens,) if recompute else (
                self.max_text_tokens, NUM_HIDDEN_LAYERS, 2, NUM_KV_HEADS, HEAD_DIM
            ),
            prompt_dtype="int32" if recompute else "bfloat16",
            latent_shape=(patches, PATCH_LATENT_DIM),
        )
        return (1 + request_capacity(self.max_concurrency)) * row_bytes

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        """Replace the default image pool in the resident estimate, not the paged text row cost."""
        base = super().adjust_weights_bytes(weights_bytes, context)
        if self.quantization == "bf16":
            # Budget the full checkpoint for BF16 rather than crediting MXFP8 compression.
            return context.checkpoint.stored_bytes + self.diffusion_state_bytes()
        return base - _DEFAULT_DIFFUSION_STATE_BYTES + self.diffusion_state_bytes()

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steps != FIXED_DISTILLED_STEPS:
            raise UsageError(
                f"cosmos3-super-t2i-4step uses a fixed {FIXED_DISTILLED_STEPS}-step distilled schedule, got {self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"cosmos3-super-t2i-4step quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"cosmos3-super-t2i-4step requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )
        if self.prefill_chunk < PAGE_TOKENS or self.prefill_chunk % PAGE_TOKENS != 0:
            raise UsageError(
                f"cosmos3-super-t2i-4step prefill_chunk must be a positive multiple of {PAGE_TOKENS}, got {self.prefill_chunk}"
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
    """Prepare captured autoregressive text and diffusion image graphs for Cosmos3-Super-Text2Image-4Step."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Cosmos3-Super-Text2Image-4Step preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="cosmos3_t2i",
    served_model_name="Cosmos3-Super-Text2Image-4Step",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="cosmos3-super-t2i-4step",
            repository="nvidia/Cosmos3-Super-Text2Image-4Step",
            revision="9bd20f4d5a59a90c43a26acbf94806555c0ca885",
            architecture="Cosmos3OmniTransformer",
            stored_bytes=_COSMOS3_T2I_STORED_BYTES,
            device_bytes=_COSMOS3_T2I_DEVICE_BYTES,
            decode_weight_bytes=_COSMOS3_T2I_DECODE_WEIGHT_BYTES,
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=PAGE_TOKENS,
    parameters=Cosmos3T2IParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=DEFAULT_PREFILL_CHUNK,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_TEXT_STATE_ROW_BYTES,
                page_bytes=_DEFAULT_PAGE_BYTES,
                graph_bytes=4 << 30,
            ),
        }
    ),
)
_DEFAULT_DIFFUSION_STATE_BYTES = RECIPE.parameters.diffusion_state_bytes()
