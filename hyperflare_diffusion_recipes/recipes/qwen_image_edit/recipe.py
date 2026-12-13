# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen-Image-Edit-2509 single-GPU image editing recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterGroup, ParameterScope, RecipeParameters, VisionParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    DENOISE_BATCH_CAPACITIES,
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

# Output canvases (all multiples of 32; 1248x832 and 832x1248 share 4056 latent patches,
# 1280x768 and 768x1280 share 3840 latent patches, 1024x1024 is 4096, 768x768 is 2304).
DEFAULT_RESOLUTIONS = "1024x1024,1248x832,832x1248,1280x768,768x1280,768x768"
DEFAULT_STEPS = 28
MIN_STEPS = 1
MAX_STEPS = 64
DEFAULT_TRUE_CFG_SCALE = 4.0
MIN_TRUE_CFG_SCALE = 1.0
MAX_TRUE_CFG_SCALE = 10.0

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
PATCH_STRIDE = VAE_SPATIAL_COMPRESSION * PATCH_SIZE  # 16 px per packed 2x2 latent token.
LATENT_CHANNELS = 16
PACKED_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE  # 64.
TEXT_EMBED_DIM = 3584

# Input token budget received from Helios (`ImageSettings::Qwen` at max_pixels = 1024*1024
# emits at most 1,024 `<|image_pad|>` tokens plus system/prompt overhead).
INPUT_TEXT_BUCKETS: tuple[int, ...] = (128, 512, 1536)
MAX_INPUT_TOKENS = 1536

# Compacted Qwen2.5-VL encoder sequence capacity after replacing full-res `<|image_pad|>` spans
# with exact 384x384-area ViT spans (<= 198 tokens), and stored conditioning length after
# dropping the 64-token system prefix.
ENCODER_SEQ_LEN = 640
PROMPT_DROP_IDX = 64
STORED_PROMPT_TOKENS = ENCODER_SEQ_LEN - PROMPT_DROP_IDX  # 576.

# Vision graph geometry for Helios's native `qwen` image processor (`16x16` patches,
# `2x2` spatial merge, symmetric `[-1, 1]` normalization matching Wan/QwenImage VAE range).
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2560, 4096)
VISION_FEATURES_PER_REQUEST = 1024
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 1
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 1024 * 1024
VISION_PIXEL_WIDTH = 1536  # 3 * 2 * 16 * 16.
VISION_POSITION_EMBEDDINGS = 2304
QWEN_IMAGE_TOKEN_ID = 151655
QWEN_VIDEO_TOKEN_ID = 151656

# Aspect-matched VAE reference canvases (all <= 4096 packed 2x2 latent tokens) and their
# paired 384x384-area Qwen2.5-VL ViT grids (all multiples of 28 px, <= 792 patches / 198 tokens).
VAE_REFERENCE_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1024),  # 1.000 -> 64x64 = 4096 packed latent tokens.
    (1248, 832),   # 1.500 -> 78x52 = 4056 packed latent tokens.
    (832, 1248),   # 0.667 -> 52x78 = 4056 packed latent tokens.
    (1280, 768),   # 1.667 -> 80x48 = 3840 packed latent tokens.
    (768, 1280),   # 0.600 -> 48x80 = 3840 packed latent tokens.
)
VIT_CONDITION_CANVASES: tuple[tuple[int, int], ...] = (
    (392, 392),  # 1.000 -> 28x28 = 784 patches -> 14x14 = 196 merged tokens.
    (476, 308),  # 1.545 -> 34x22 = 748 patches -> 17x11 = 187 merged tokens.
    (308, 476),  # 0.647 -> 22x34 = 748 patches -> 11x17 = 187 merged tokens.
    (504, 308),  # 1.636 -> 36x22 = 792 patches -> 18x11 = 198 merged tokens.
    (308, 504),  # 0.611 -> 22x36 = 792 patches -> 11x18 = 198 merged tokens.
)
MAX_REF_LATENT_TOKENS = 4096
VIT_PATCH_CAPACITY = 800
MAX_VIT_TOKENS = VIT_PATCH_CAPACITY // 4  # 200.

QWEN_IMAGE_EDIT_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. Generate a new "
    "image that meets the user's requirements while maintaining consistency with the original input "
    "where appropriate."
)

# Inline Jinja chat template matching QwenImageEditPlusPipeline.prompt_template_encode with
# "Picture 1: <|vision_start|><|image_pad|><|vision_end|>" for image edit requests and plain
# text user turns for image generation requests.
QWEN_IMAGE_EDIT_CHAT_TEMPLATE = (
    '{{- "<|im_start|>system\\n'
    + QWEN_IMAGE_EDIT_SYSTEM_PROMPT
    + '<|im_end|>\\n" -}}'
    "{%- set img_idx = namespace(value=0) -%}"
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' -}}"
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
    "{{- '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)


@dataclass(frozen=True)
class DenoiseBatchParameters(ParameterGroup):
    """Capture single-rank denoising graphs up to the selected batch capacity."""

    max_denoise_batch: int = param(
        1,
        flag="--max-denoise-batch",
        group="diffusion options",
        value_type=int,
        choices=DENOISE_BATCH_CAPACITIES,
        scope=ParameterScope.COMBINE,
        help="largest single-GPU denoise batch to capture, up to --max-concurrency",
        status_label=lambda v: f"max denoise batch {v}" if v > 1 else None,
    )

    def validate(self, context: ParameterContext) -> None:
        params = context.root
        batch = self.max_denoise_batch
        if type(batch) is not int or batch not in DENOISE_BATCH_CAPACITIES:
            raise UsageError(f"--max-denoise-batch must be one of {DENOISE_BATCH_CAPACITIES}")
        if batch > params.max_concurrency:
            raise UsageError("--max-denoise-batch cannot exceed --max-concurrency")
        if batch > 1 and (
            context.world_size not in (None, 1) or params.tensor_parallel not in (None, 1)
            or not params.filter_world_sizes((1,), context)
        ):
            raise UsageError("--max-denoise-batch above 1 requires single-GPU preparation")

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if self.max_denoise_batch == 1:
            return costs
        # Captures share the widest workspace. Each slot still holds one FP32 sample
        # and BF16 references, all sized for the largest reference or output grid.
        patches = max(r.area for r in context.root.resolutions.parsed()) // PATCH_STRIDE**2
        extra = max(0, patches - MAX_REF_LATENT_TOKENS) * PACKED_LATENT_DIM * (4 + 2 * VISION_MAX_IMAGES)
        return replace(
            costs,
            state_row_bytes=costs.state_row_bytes + extra,
            graph_bytes=costs.graph_bytes + (self.max_denoise_batch - 1) * context.recipe.ranks[1].graph_bytes,
        )

    def manifest_parameters(self, context: ParameterContext):
        return super().manifest_parameters(context) if self.max_denoise_batch > 1 else []

    def to_dict(self, context: ParameterContext | None = None):
        return super().to_dict(context) if self.max_denoise_batch > 1 else {}


# Checkpoint sizes in Qwen/Qwen-Image-Edit-2509 (53.76 GiB stored BF16 safetensors;
# ~52.7 GiB resident after dropping unused text_encoder.lm_head).
_QWEN_IMAGE_EDIT_STORED_BYTES = 57_725_000_000
_QWEN_IMAGE_EDIT_DEVICE_BYTES = 56_800_000_000

_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(STORED_PROMPT_TOKENS, TEXT_EMBED_DIM),
    latent_shape=(MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("uncond_prompt_embeds", (STORED_PROMPT_TOKENS, TEXT_EMBED_DIM), "bfloat16"),
        ("uncond_text_length", (1,), "int32"),
        ("ref_latents", (MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM), "bfloat16"),
        ("ref_grid", (2,), "int32"),
        ("has_ref_image", (1,), "int32"),
    ),
)


@dataclass(frozen=True)
class QwenImageEditParameters(RecipeParameters):
    """Preparation parameters for single-GPU Qwen-Image-Edit-2509 serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=1536,
    )
    denoise: DenoiseBatchParameters = DenoiseBatchParameters()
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
        help="default number of FlowMatch Euler denoising steps (default: 28; runtime range 1..64)",
        status_label=lambda v: f"steps {v}",
    )
    vision: VisionParameters = VisionParameters()
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.vision.language_model_only:
            raise UsageError("qwen-image-edit requires image input support (omit --language-model-only)")
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"qwen-image-edit requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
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
    """Prepare captured VISION, ENCODE, DENOISE, and DECODE graphs for Qwen-Image-Edit-2509."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Qwen-Image-Edit preparation supports one local GPU")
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
    name="qwen_image_edit",
    served_model_name="Qwen-Image-Edit-2509",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="qwen-image-edit-2509",
            repository="Qwen/Qwen-Image-Edit-2509",
            revision="d3968ef930e841f4c73640fb8afa3b306a78167e",
            architecture="QwenImageTransformer2DModel",
            stored_bytes=_QWEN_IMAGE_EDIT_STORED_BYTES,
            device_bytes=_QWEN_IMAGE_EDIT_DEVICE_BYTES,
            served_model_name="Qwen-Image-Edit-2509",
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=QwenImageEditParameters(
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
                vision_slot_bytes=4 << 20,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
