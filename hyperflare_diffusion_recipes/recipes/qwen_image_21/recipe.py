# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen-Image-2.1 single-GPU text-to-image recipe declaration.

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

DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,1344x768,768x1344"
DEFAULT_STEPS = 8
MIN_STEPS = 1
MAX_STEPS = 64
# Fixed 8-step sampling sigma grid shipped in Qwen/Qwen-Image-2.1-Turbo model_index.json.
TURBO_SAMPLE_SIGMAS: tuple[float, ...] = (
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
)
CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
PATCH_SIZE = 1
LATENT_CHANNELS = 64
NUM_TRANSFORMER_LAYERS = 32
NUM_ATTENTION_HEADS = 32
ATTENTION_HEAD_DIM = 128
TEXT_EMBED_DIM = 4096
TEXT_BUCKET_MULTIPLE = 64
DEFAULT_MAX_TEXT_TOKENS = 256
MAX_TEXT_TOKENS = 512
DEFAULT_DROP_IDX = 14

# Unified T2I + multi-reference edit geometry.
# Input token buckets cover pure text / tiny image (256 -> up to 1280 expanded DiT tokens),
# single-reference edit (1536 -> 4608), and up to three 1024-token condition images plus
# prompt text (4096 -> 12800). Each vision token expands 4x into unpatched VAE latent tokens
# inside the transformer prefix KV cache.
INPUT_TEXT_BUCKETS: tuple[int, ...] = (256, 1536, 4096)
DIT_PREFIX_CAPS: tuple[int, ...] = (1280, 4608, 12800)
MAX_INPUT_TOKENS = 4096
MAX_PREFIX_KV_TOKENS = 12800

CONDITION_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1248, 832),
    (832, 1248),
    (1280, 768),
    (768, 1280),
)
MAX_REF_LATENT_TOKENS = 4096
MAX_VIT_TOKENS = 1024
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2560, 4096)
VISION_FEATURES_PER_REQUEST = 3072
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 3
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 1024 * 1024
VISION_PIXEL_WIDTH = 1536
VISION_POSITION_EMBEDDINGS = 2304
QWEN_IMAGE_TOKEN_ID = 151655
QWEN_VIDEO_TOKEN_ID = 151656

QWEN_IMAGE_21_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
# Inline ChatML template matching QwenImage21Pipeline.prompt_template_t2i for string
# user messages and prompt_template_ti2i (`<image1><|vision_start|><|image_pad|><|vision_end|> ...`)
# for multimodal user messages containing condition images.
QWEN_IMAGE_21_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\n"
    + QWEN_IMAGE_21_SYSTEM_PROMPT
    + "<|im_end|>\\n' -}}"
    "{%- set img_idx = namespace(value=0) -%}"
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' -}}"
    "{%- if message.content is string -%}"
    "{%- if message.content -%}{{- message.content -}}{%- else -%}{{- ' ' -}}{%- endif -%}"
    "{%- else -%}"
    "{%- set has_text = namespace(value=false) -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{%- set img_idx.value = img_idx.value + 1 -%}"
    "{%- if img_idx.value > 1 -%}{{- ' ' -}}{%- endif -%}"
    "{{- '<image' ~ img_idx.value ~ '><|vision_start|><|image_pad|><|vision_end|>' -}}"
    "{%- elif 'text' in item -%}"
    "{%- if item.text -%}{%- set has_text.value = true -%}{{- item.text -}}{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if not has_text.value -%}{{- ' ' -}}{%- endif -%}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)

# Exact safetensors bytes in Qwen/Qwen-Image-2.1-Turbo:
# text_encoder (17,534,340,584) + transformer (14,230,284,408) + vae (675,508,656).
_QWEN_IMAGE_21_STORED_BYTES = 32_440_133_648
# Resident BF16 device weights keeping Qwen3-VL vision tower and VAE encoder/quant_conv
# for unified text-to-image and multi-reference editing (dropping only lm_head and final norm).
_QWEN_IMAGE_21_DEVICE_BYTES = 31_400_000_000

# Worst-case default slot row size at 1024x1024 (64x64 = 4,096 unpatched 64-channel FP32 latents)
# plus 12,800 cached prefix KV positions across 32 transformer layers (2 x 32 heads x 128 BF16 = 6.25 GiB).
_DEFAULT_MAX_IMAGE_TOKENS = (1024 // VAE_SPATIAL_COMPRESSION) * (1024 // VAE_SPATIAL_COMPRESSION)
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(
        MAX_PREFIX_KV_TOKENS,
        NUM_TRANSFORMER_LAYERS,
        2,
        NUM_ATTENTION_HEADS,
        ATTENTION_HEAD_DIM,
    ),
    latent_shape=(_DEFAULT_MAX_IMAGE_TOKENS, LATENT_CHANNELS),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(("target_frame_pos", (1,), "int32"),),
)


@dataclass(frozen=True)
class QwenImage21Parameters(RecipeParameters):
    """Preparation parameters for single-GPU Qwen-Image-2.1 T2I and multi-reference edit serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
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
        help="default number of rectified-flow Euler denoising steps (default: 8 for Qwen-Image-2.1-Turbo)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=TEXT_BUCKET_MULTIPLE,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=TEXT_BUCKET_MULTIPLE,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum text-only prompt tokens cached in the smallest transformer prefix KV bucket",
        status_label=lambda v: f"max text tokens {v}",
    )
    vision: VisionParameters = VisionParameters()
    # QwenImage21Pipeline formats T2I and TI2I prompts with the system/user/assistant ChatML template.
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"qwen-image-2.1 requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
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
    """Prepare captured VISION, ENCODE, DENOISE, and DECODE graphs for Qwen-Image-2.1."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen-Image-2.1 preparation supports one local GPU")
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
    name="qwen_image_21",
    served_model_name="Qwen-Image-2.1-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="qwen-image-2.1-turbo",
            repository="Qwen/Qwen-Image-2.1-Turbo",
            revision="fc13ba1986fcb905854dc8de2f52eee395f49b5b",
            architecture="QwenImage21Transformer2DModel",
            stored_bytes=_QWEN_IMAGE_21_STORED_BYTES,
            device_bytes=_QWEN_IMAGE_21_DEVICE_BYTES,
            served_model_name="Qwen-Image-2.1-Turbo",
        ),
        Checkpoint(
            alias="qwen-image-2.1",
            repository="Qwen/Qwen-Image-2.1",
            revision="d26bb61231c349cf6b7896fa83353113880e1ba3",
            architecture="QwenImage21Transformer2DModel",
            stored_bytes=_QWEN_IMAGE_21_STORED_BYTES,
            device_bytes=_QWEN_IMAGE_21_DEVICE_BYTES,
            served_model_name="Qwen-Image-2.1",
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=QwenImage21Parameters(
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
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
