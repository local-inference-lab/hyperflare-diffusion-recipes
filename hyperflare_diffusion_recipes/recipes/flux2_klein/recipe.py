# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""FLUX.2-klein (4B/9B) single-GPU unified text-to-image and image-editing recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, VisionParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    align_up,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = (
    "512x512,768x768,1024x1024,1280x720,720x1280,"
    "1344x768,768x1344,640x1408,1344x576,1536x864,864x1536"
)
DEFAULT_STEPS = 4
MIN_STEPS = 1
MAX_STEPS = 50
CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
SEQ_MULTI_OF = 32
LATENT_CHANNELS = 32
PACKED_LATENT_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS  # 128.
TEXT_HIDDEN_SIZE = 2560
TEXT_HIDDEN_SIZE_9B = 4096
TEXT_OUT_LAYERS: tuple[int, ...] = (9, 18, 27)
TEXT_EMBED_DIM = len(TEXT_OUT_LAYERS) * TEXT_HIDDEN_SIZE  # 7680.
TEXT_EMBED_DIM_9B = len(TEXT_OUT_LAYERS) * TEXT_HIDDEN_SIZE_9B  # 12288.
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 512
DEFAULT_PAD_TOKEN_ID = 151643  # Qwen3 `<|endoftext|>` pad token in FLUX.2-klein (4B/9B).

# Vision graph geometry for Helios's native `qwen` image processor (`16x16` patches,
# `2x2` spatial merge, symmetric `[-1, 1]` normalization matching AutoencoderKLFlux2).
# Capped at 768x768 = 589,824 px (2,304 patches / 576 merged features) so every
# aspect-matched reference canvas stays <= 2,304 packed latent tokens.
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2304)
VISION_FEATURES_PER_REQUEST = 576  # 2304 // 4.
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 1
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 768 * 768  # 589,824 px.
VISION_PIXEL_WIDTH = 1536  # 3 * 2 * 16 * 16.
QWEN_VISION_START_TOKEN_ID = 151652
QWEN_VISION_END_TOKEN_ID = 151653
QWEN_IMAGE_TOKEN_ID = 151655

# Input token budget received from Helios when `/v1/images/edits` is enabled:
# 576 `<|image_pad|>` tokens + 64 Helios admission headroom + 512 prompt tokens = 1,152.
MAX_INPUT_TOKENS = MAX_TEXT_TOKENS + VISION_FEATURES_PER_REQUEST + 64  # 1,152.

# Aspect-matched AutoencoderKLFlux2 reference canvases (multiples of 16 px, <= 2,304
# packed 2x2 latent tokens) and compact <= 1,024-token set for `vision_p1024`.
VAE_REFERENCE_CANVASES_SMALL: tuple[tuple[int, int], ...] = (
    (512, 512),  # 1.000 -> 32x32 = 1024 packed ref tokens.
    (640, 384),  # 1.667 -> 40x24 = 960 packed ref tokens.
    (384, 640),  # 0.600 -> 24x40 = 960 packed ref tokens.
)
VAE_REFERENCE_CANVASES: tuple[tuple[int, int], ...] = (
    (768, 768),   # 1.000 -> 48x48 = 2304 packed ref tokens.
    (1024, 576),  # 1.778 -> 64x36 = 2304 packed ref tokens.
    (576, 1024),  # 0.562 -> 36x64 = 2304 packed ref tokens.
)
MAX_REF_LATENT_TOKENS = 2304
REF_IMAGE_T_SCALE = 10  # First reference image T-coordinate in Flux2KleinPipeline._prepare_image_ids.

# Inline Jinja chat template matching `Flux2KleinPipeline._get_qwen3_prompt_embeds`,
# formatting plain-text `/v1/images/generations` turns identically to `enable_thinking=False`
# and inserting `<|image_pad|>` placeholders for `/v1/images/edits` image items
# (which `Flux2KleinTextEncoder` strips on device before Qwen3 layers 0..26).
FLUX2_KLEIN_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'system' -%}"
    "{{- '<|im_start|>system\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- elif message.role == 'user' -%}"
    "{{- '<|im_start|>user\\n' -}}"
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
    "{{- '<|im_end|>\\n' -}}"
    "{%- elif message.role == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}"
    "{%- endif -%}"
)

# Exact safetensors bytes in black-forest-labs/FLUX.2-klein-4B
# (revision e7b7dc27f91deacad38e78976d1f2b499d76a294):
# text_encoder (8,044,981,992) + transformer (7,751,109,744) + vae (168,120,878).
_FLUX2_KLEIN_4B_STORED_BYTES = 15_964_212_614
# Exact BF16 resident tensor bytes after dropping Qwen3 layers 27..35, final norm, and lm_head:
# text_encoder (6,228,176,384) + transformer (7,751,089,152) + vae_decoder/bn (99,241,038)
# = 14,078,506,574 B for T2I-only, plus 68,851,712 B for vae.encoder + quant_conv when edits enabled.
_FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES = 68_851_712
_FLUX2_KLEIN_4B_T2I_DEVICE_BYTES = 14_078_506_574
_FLUX2_KLEIN_4B_DEVICE_BYTES = _FLUX2_KLEIN_4B_T2I_DEVICE_BYTES + _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES
# Calibrated against SM120 captured CUDA graph pools on the default 11-resolution catalog:
# unified (default): 6.65 GiB pool, 19.93 GiB device_bytes, 20.51 GiB live flare run VRAM;
# T2I-only (`--language-model-only`): 6.16 GiB pool, 19.36 GiB device_bytes, 19.89 GiB live flare run VRAM.
_FLUX2_KLEIN_4B_GRAPH_OVERHEAD_BYTES = 4352 << 20
_FLUX2_KLEIN_4B_EDIT_GRAPH_OVERHEAD_BYTES = 320 << 20
_FLUX2_KLEIN_4B_PER_RESOLUTION_GRAPH_BYTES = 64 << 20
# Exact safetensors bytes in black-forest-labs/FLUX.2-klein-9B
# (revision 1498bcb8aaebb230bae82c34b02ecc4087beebac, diffusers layout):
# text_encoder (16,381,470,720) + transformer (18,157,162,496) + vae (168,120,878).
_FLUX2_KLEIN_9B_STORED_BYTES = 34_706_828_582
# Exact BF16 resident tensor bytes after dropping Qwen3-8B layers 27..35, norm, and lm_head:
# text_encoder (11,663,767,040) + transformer (18,157,162,496) + vae_decoder/bn (99,241,038).
_FLUX2_KLEIN_9B_T2I_DEVICE_BYTES = 29_920_170_574
_FLUX2_KLEIN_9B_DEVICE_BYTES = 29_989_022_286
_FLUX2_KLEIN_9B_GRAPH_OVERHEAD_BYTES = 7168 << 20
_FLUX2_KLEIN_9B_EDIT_GRAPH_OVERHEAD_BYTES = 512 << 20
_FLUX2_KLEIN_9B_PER_RESOLUTION_GRAPH_BYTES = 96 << 20
_FLUX2_KLEIN_4B_VISION_BYTES = 16 << 20
_FLUX2_KLEIN_4B_VISION_SLOT_BYTES = 1 << 20

_EDIT_EXTRA_REGIONS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("ref_latents", (MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM), "bfloat16"),
    ("ref_grid", (2,), "int32"),
    ("has_ref_image", (1,), "int32"),
)


def _max_latent_patches(resolutions: tuple[tuple[int, int], ...]) -> int:
    return max((w // CANVAS_MULTIPLE) * (h // CANVAS_MULTIPLE) for w, h in resolutions)


def _estimate_bf16_graph_bytes(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    enable_edits: bool,
    is_9b: bool = False,
) -> int:
    """Calibrated CUDA graph pool and workspace byte estimate for native BF16 execution."""
    max_patches = _max_latent_patches(resolutions)
    max_pixels = max(w * h for w, h in resolutions)
    vae_decode_peak_bytes = max_pixels * 128 * 2 * 4
    vae_encode_peak_bytes = (VISION_MAX_PIXELS * 128 * 2 * 4) if enable_edits else 0
    ref_tokens = MAX_REF_LATENT_TOKENS if enable_edits else 0
    denoise_peak_bytes = (max_patches + ref_tokens + max_text_tokens) * 192 * 1024
    rgb_outputs_bytes = sum(w * h * 3 for w, h in resolutions)
    per_res_const = (
        _FLUX2_KLEIN_9B_PER_RESOLUTION_GRAPH_BYTES if is_9b else _FLUX2_KLEIN_4B_PER_RESOLUTION_GRAPH_BYTES
    )
    overhead_const = _FLUX2_KLEIN_9B_GRAPH_OVERHEAD_BYTES if is_9b else _FLUX2_KLEIN_4B_GRAPH_OVERHEAD_BYTES
    edit_const = _FLUX2_KLEIN_9B_EDIT_GRAPH_OVERHEAD_BYTES if is_9b else _FLUX2_KLEIN_4B_EDIT_GRAPH_OVERHEAD_BYTES
    per_resolution_bytes = len(resolutions) * per_res_const
    edit_overhead_bytes = edit_const if enable_edits else 0
    return align_up(
        max(vae_decode_peak_bytes, vae_encode_peak_bytes, denoise_peak_bytes)
        + rgb_outputs_bytes
        + per_resolution_bytes
        + overhead_const
        + edit_overhead_bytes,
        1 << 20,
    )


def _rank_costs_for(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    enable_edits: bool,
    text_embed_dim: int = TEXT_EMBED_DIM,
    is_9b: bool = False,
) -> RankCosts:
    """Build unfolded single-rank state, vision, and calibrated graph costs."""
    max_patches = _max_latent_patches(resolutions)
    state_row_bytes = estimate_diffusion_state_row_bytes(
        prompt_shape=(max_text_tokens, text_embed_dim),
        latent_shape=(max_patches, PACKED_LATENT_DIM),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
        extra_regions=_EDIT_EXTRA_REGIONS if enable_edits else (),
    )
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=0,
        graph_bytes=_estimate_bf16_graph_bytes(
            resolutions=resolutions,
            max_text_tokens=max_text_tokens,
            enable_edits=enable_edits,
            is_9b=is_9b,
        ),
        vision_bytes=_FLUX2_KLEIN_4B_VISION_BYTES if enable_edits else 0,
        vision_slot_bytes=_FLUX2_KLEIN_4B_VISION_SLOT_BYTES if enable_edits else 0,
    )


@dataclass(frozen=True)
class Flux2KleinParameters(RecipeParameters):
    """Preparation parameters for single-GPU BF16 FLUX.2-klein (4B/9B) unified T2I and image editing."""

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
        help="fixed number of rectified-flow Euler denoising steps (default: 4 for distilled FLUX.2-klein)",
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
        help="maximum chat-templated prompt tokens encoded by Qwen3 layers (9, 18, 27)",
        status_label=lambda v: f"max text tokens {v}",
    )
    vision: VisionParameters = VisionParameters(separable_encoder=True)
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    @property
    def enable_edits(self) -> bool:
        """Return True when `/v1/images/edits` vision graphs are enabled."""
        return not self.vision.language_model_only

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"flux2-klein-4b requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        """Align declared `Plan.context` with exported `ModelContract.max_sequence_tokens`."""
        del context_tokens, context
        return self.max_text_tokens + VISION_FEATURES_PER_REQUEST + 64 if self.enable_edits else self.max_text_tokens

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        """Subtract omitted `AutoencoderKLFlux2` encoder weights when `--language-model-only` is set."""
        del context
        if not self.enable_edits:
            return max(0, weights_bytes - _FLUX2_KLEIN_4B_VAE_ENCODER_BF16_BYTES)
        return weights_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        """Adjust per-slot state row bytes, vision storage, and calibrated graph pool bytes."""
        del costs
        is_9b = context.checkpoint is not None and "9b" in context.checkpoint.alias.lower()
        dims = tuple((res.width, res.height) for res in self.resolutions.parsed())
        unfolded = _rank_costs_for(
            resolutions=dims,
            max_text_tokens=self.max_text_tokens,
            enable_edits=self.enable_edits,
            text_embed_dim=TEXT_EMBED_DIM_9B if is_9b else TEXT_EMBED_DIM,
            is_9b=is_9b,
        )
        return super().adjust_rank_costs(unfolded, replace(context, root=self))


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
    """Prepare captured VISION (when edits enabled), ENCODE, DENOISE, and DECODE graphs for FLUX.2-klein (4B/9B)."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("FLUX.2-klein preparation supports one local GPU")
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


_DEFAULT_PARAMETERS = Flux2KleinParameters(
    max_concurrency=4,
    max_concurrency_limit=16,
    prefill_chunk=MAX_INPUT_TOKENS,
    vision=VisionParameters(separable_encoder=True),
)

RECIPE = Recipe(
    name="flux2_klein",
    served_model_name="FLUX.2-klein-4B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="flux2-klein-4b",
            repository="black-forest-labs/FLUX.2-klein-4B",
            revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
            architecture="Flux2KleinPipeline",
            stored_bytes=_FLUX2_KLEIN_4B_STORED_BYTES,
            device_bytes=_FLUX2_KLEIN_4B_DEVICE_BYTES,
        ),
        Checkpoint(
            alias="flux2-klein-9b",
            repository="black-forest-labs/FLUX.2-klein-9B",
            revision="1498bcb8aaebb230bae82c34b02ecc4087beebac",
            architecture="Flux2KleinPipeline",
            stored_bytes=_FLUX2_KLEIN_9B_STORED_BYTES,
            device_bytes=_FLUX2_KLEIN_9B_DEVICE_BYTES,
            served_model_name="FLUX.2-klein-9B",
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=_DEFAULT_PARAMETERS,
    ranks=MappingProxyType(
        {
            1: _rank_costs_for(
                resolutions=tuple((res.width, res.height) for res in _DEFAULT_PARAMETERS.resolutions.parsed()),
                max_text_tokens=_DEFAULT_PARAMETERS.max_text_tokens,
                enable_edits=_DEFAULT_PARAMETERS.enable_edits,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=_FLUX2_KLEIN_4B_VISION_BYTES,
)
