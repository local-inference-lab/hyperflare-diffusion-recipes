# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3-Image unified text-to-image and multi-reference edit recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1536x1024,1024x1536,2048x2048"
FIXED_PDD_STEPS = 6
MIN_STEPS = FIXED_PDD_STEPS
MAX_STEPS = FIXED_PDD_STEPS
DEFAULT_QUANTIZATION = "bf16"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8")

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
PATCH_SIZE = (1, 2, 2)
LATENT_CHANNELS = 24
PACKED_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 96
TEXT_EMBED_DIM = 5120
DIT_HIDDEN_SIZE = 5376
TEXT_ENCODER_LAYER = 50
MAX_SEQUENCE_LENGTH = 4096
DEFAULT_MAX_TEXT_TOKENS = 512

# Input token buckets cover text-only (256, 512) and 1-to-3 reference images plus prompt (1536, 3584).
INPUT_TEXT_BUCKETS: tuple[int, ...] = (256, 512, 1536, 3584)
MAX_INPUT_TOKENS = 3584

# Helios Qwen3-VL vision upload contract (`16x16` patches, `2x2` spatial merge, `[-1, 1]` pixels).
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2560, 4096)
VISION_FEATURES_PER_REQUEST = 3072
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 3
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 1024 * 1024
VISION_PIXEL_WIDTH = 1536
VISION_POSITION_EMBEDDINGS = 2304
QWEN_VISION_START_TOKEN_ID = 151652
QWEN_IMAGE_TOKEN_ID = 151655
QWEN_VISION_END_TOKEN_ID = 151653

# Aspect-matched VAE reference canvases (all multiples of 32, <= 1,536 packed (1,2,2) patches).
REF_VAE_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1024),  # 32x32 = 1024 patches
    (1280, 768),   # 40x24 = 960 patches
    (768, 1280),   # 24x40 = 960 patches
    (1536, 1024),  # 48x32 = 1536 patches
    (1024, 1536),  # 32x48 = 1536 patches
)
MAX_REF_PATCHES = 1536
REFERENCE_NOISE_AUG = 0.999
MINIMAX_H3_IMAGE_TAG = 0
MINIMAX_H3_TEXT_TAG = 1

# Inline Jinja template matching MiniMaxH3ImageModularPipeline byte-for-byte:
# - String user messages (text2image): emit prompt verbatim with no chat tokens.
# - Multimodal messages (image_conditioned): emit `Picture {i}: <|vision_start|><|image_pad|><|vision_end|>`
#   for each reference image followed by the verbatim prompt text.
MINIMAX_H3_IMAGE_CHAT_TEMPLATE = (
    "{%- set img_idx = namespace(value=0) -%}"
    "{%- for message in messages -%}"
    "{%- if message.content is string -%}"
    "{{- message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{%- set img_idx.value = img_idx.value + 1 -%}"
    "{{- 'Picture ' ~ img_idx.value ~ ': <|vision_start|><|image_pad|><|vision_end|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

# Diffusers-formatted component safetensors bytes in MiniMaxAI/MiniMax-H3-Image:
# text_encoder (66,714,912,872) + transformer_diffusers (66,289,430,576) + vae_diffusers (2,336,973,400).
_MINIMAX_H3_IMAGE_STORED_BYTES = 135_341_316_848
# Resident unified BF16 device weights keeping Qwen3-VL layers 0..49 + visual + DiT + full VAE.
_MINIMAX_H3_IMAGE_DEVICE_BYTES = 125_700_000_000
# Single-GPU online FlashInfer MXFP8: Qwen3-VL layers 0..49 (~29 GB) + DiT blocks/refiner (~34.5 GB)
# + visual tower (~1.1 GB) + AdaLN/heads (~0.6 GB) + full VAE (~2.3 GB).
_MINIMAX_H3_IMAGE_ONLINE_QUANTIZED_DEVICE_BYTES = MappingProxyType(
    {
        "mxfp8": 67_500_000_000,
    }
)

# Worst-case default slot row size at 2048x2048 (64x64 = 4,096 FP32 patches of 96 values)
# plus 3,584 hoisted refined BF16 embeddings of width 5,376, tags, and up to 3 reference latents.
_DEFAULT_MAX_IMAGE_TOKENS = (2048 // CANVAS_MULTIPLE) * (2048 // CANVAS_MULTIPLE)
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(MAX_INPUT_TOKENS, DIT_HIDDEN_SIZE),
    latent_shape=(_DEFAULT_MAX_IMAGE_TOKENS, PACKED_LATENT_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("text_token_tags", (MAX_INPUT_TOKENS,), "int32"),
        ("ref_latents", (VISION_MAX_IMAGES, MAX_REF_PATCHES, PACKED_LATENT_DIM), "float32"),
        ("ref_grids", (VISION_MAX_IMAGES, 2), "int32"),
        ("ref_count", (1,), "int32"),
    ),
)


@dataclass(frozen=True)
class MiniMaxH3ImageParameters(RecipeParameters):
    """Preparation parameters for MiniMax-H3-Image T2I and multi-reference edit serving."""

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
        help="maximum prompt tokens in the text-only baseline bucket (default: 512)",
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
        scope=ParameterScope.TARGET_WEIGHT,
        repro_always=True,
        help="linear projection precision for Qwen3-VL layers 0..49 and DiT/refiner blocks: bf16 or mxfp8 (single GPU)",
        status_label=lambda v: None if v == "bf16" else f"quantization {v}",
    )
    vision: VisionParameters = VisionParameters()
    # Fixed by the distilled 6-head PDD checkpoint; kept read-only in the manifest.
    steps: int = param(
        FIXED_PDD_STEPS,
        cli=False,
        value_type=int,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
    )
    # Inline Jinja template reproduces raw T2I text and `Picture i:` edit prefixes verbatim.
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steps != FIXED_PDD_STEPS:
            raise UsageError(
                f"minimax-h3-image uses a fixed {FIXED_PDD_STEPS}-step PDD schedule, got {self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"minimax-h3-image quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.quantization == "mxfp8" and (
            context.world_size not in (None, 1) or self.tensor_parallel not in (None, 1)
        ):
            raise UsageError("minimax-h3-image MXFP8 requires one rank")
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"minimax-h3-image requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        return tuple(size for size in sizes if size == 1) if self.quantization == "mxfp8" else sizes

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if (
            self.quantization == "bf16"
            or context.recipe is None
            or context.checkpoint is None
            or context.world_size is None
        ):
            return weights_bytes
        quantized_map = getattr(context.checkpoint, "online_quantized_device_bytes", None)
        if not quantized_map:
            return weights_bytes
        quantized_device = quantized_map.get(self.quantization)
        if quantized_device is None:
            return weights_bytes
        base = context.recipe.base_weights_bytes(
            context.checkpoint, context.world_size, self.speculation
        )
        reduced = context.recipe.base_weights_bytes(
            context.checkpoint,
            context.world_size,
            self.speculation,
            device_bytes=quantized_device,
        )
        return weights_bytes - base + reduced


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
    """Prepare captured VISION, ENCODE, DENOISE, and DECODE graphs for MiniMax-H3-Image."""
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
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        model_id=plan.checkpoint.repository,
        served_model_name=plan.checkpoint.served_model_name or RECIPE.served_model_name,
    )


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
            online_quantized_device_bytes=_MINIMAX_H3_IMAGE_ONLINE_QUANTIZED_DEVICE_BYTES,
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=MiniMaxH3ImageParameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=MAX_INPUT_TOKENS,
        vision=VisionParameters(),
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=5 << 30,
                vision_bytes=32 << 20,
                vision_slot_bytes=6 << 20,
            ),
            2: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
            4: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
            8: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
