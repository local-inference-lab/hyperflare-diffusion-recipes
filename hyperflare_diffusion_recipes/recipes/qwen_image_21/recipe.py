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
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    DENOISE_BATCH_CAPACITIES,
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,1344x768,768x1344"
DEFAULT_STEPS = 8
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

QWEN_IMAGE_21_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
# Inline T2I chat template matching QwenImage21Pipeline.prompt_template_t2i when Helios
# renders a single user message with add_generation_prompt=true.
QWEN_IMAGE_21_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\n"
    + QWEN_IMAGE_21_SYSTEM_PROMPT
    + "<|im_end|>\\n' -}}"
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' -}}"
    "{%- if message.content -%}{{- message.content -}}{%- else -%}{{- ' ' -}}{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)

# Exact safetensors bytes in Qwen/Qwen-Image-2.1-Turbo:
# text_encoder (17,534,340,584) + transformer (14,230,284,408) + vae (675,508,656).
_QWEN_IMAGE_21_STORED_BYTES = 32_440_133_648
# Resident BF16 device weights after dropping Qwen3-VL vision tower, lm_head,
# language_model.norm, and VAE encoder/quant_conv (29,885,148,712 tensor bytes).
_QWEN_IMAGE_21_DEVICE_BYTES = 29_900_000_000

# Worst-case default slot row size at 1024x1024 (64x64 = 4,096 unpatched 64-channel FP32 latents)
# plus 256 cached prefix KV positions across 32 transformer layers (2 x 32 heads x 128 BF16 = 128 MiB).
_DEFAULT_MAX_IMAGE_TOKENS = (1024 // VAE_SPATIAL_COMPRESSION) * (1024 // VAE_SPATIAL_COMPRESSION)
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(
        DEFAULT_MAX_TEXT_TOKENS,
        NUM_TRANSFORMER_LAYERS,
        2,
        NUM_ATTENTION_HEADS,
        ATTENTION_HEAD_DIM,
    ),
    latent_shape=(_DEFAULT_MAX_IMAGE_TOKENS, LATENT_CHANNELS),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


@dataclass(frozen=True)
class QwenImage21Parameters(RecipeParameters):
    """Preparation parameters for single-GPU Qwen-Image-2.1 text-to-image serving."""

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
        multiple_of=1,
        max_attr="max_concurrency",
        scope=ParameterScope.COMBINE,
        help="largest denoise batch to capture, up to --max-concurrency (default: 1)",
        status_label=lambda v: f"max denoise batch {v}" if v > 1 else None,
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=64,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="number of rectified-flow Euler denoising steps (default: 8 for Qwen-Image-2.1-Turbo)",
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
        help="maximum chat-templated prompt tokens cached in transformer prefix KV state",
        status_label=lambda v: f"max text tokens {v}",
    )
    # QwenImage21Pipeline formats T2I prompts with the system/user/assistant ChatML template.
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        from dataclasses import replace

        costs = super().adjust_rank_costs(costs, context)
        if self.max_denoise_batch == 1:
            return costs
        # Serialized captures share the peak workspace. Prefix KV and latents remain per request.
        patches = max(r.area for r in self.resolutions.parsed()) // VAE_SPATIAL_COMPRESSION**2
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens, NUM_TRANSFORMER_LAYERS, 2, NUM_ATTENTION_HEADS, ATTENTION_HEAD_DIM),
            latent_shape=(patches, LATENT_CHANNELS),
        )
        return replace(costs, state_row_bytes=row_bytes, graph_bytes=costs.graph_bytes * self.max_denoise_batch)

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        # Preserve the single-image preparation manifest for existing cores.
        if self.max_denoise_batch == 1:
            return [entry for entry in entries if entry[0] != "max_denoise_batch"]
        return entries

    def to_dict(self, context: ParameterContext | None = None):
        values = super().to_dict(context)
        if self.max_denoise_batch == 1:
            values.pop("max_denoise_batch")
        return values

    def validate(self, context: ParameterContext) -> None:
        if self.max_denoise_batch != 1 and (
            context.world_size not in (None, 1) or not self.filter_world_sizes((1,), context)
        ):
            raise UsageError("--max-denoise-batch above 1 requires single-GPU preparation")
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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for Qwen-Image-2.1."""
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
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=QwenImage21Parameters(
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
