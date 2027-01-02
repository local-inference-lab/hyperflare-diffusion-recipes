# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MOSS-Image single-GPU unified text-to-image and image-editing recipe declaration.

Imports no GPU, PyTorch, Diffusers, or Transformers modules so CLI help,
resolution, and memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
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
    align_up,
    estimate_diffusion_state_row_bytes,
)

MOSS_IMAGE_SFT_REPOSITORY = "OpenMOSS-Team/MOSS-Image-SFT"
MOSS_IMAGE_SFT_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
MOSS_IMAGE_BASE_REPOSITORY = "OpenMOSS-Team/MOSS-Image-Base"
MOSS_IMAGE_BASE_REVISION = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"

DEFAULT_RESOLUTIONS = (
    "512x512,768x768,1024x1024,1152x896,896x1152,1280x768,768x1280,1344x768,768x1344"
)
DEFAULT_STEPS = 28
MIN_STEPS = 1
MAX_STEPS = 64
DEFAULT_FLOW_SHIFT = 5.0
DEFAULT_TRAINING_SHIFT = 1.0
NUM_TRAIN_TIMESTEPS = 1000
DEFAULT_GUIDANCE_SCALE = 3.0
MIN_GUIDANCE_SCALE = 1.0
MAX_GUIDANCE_SCALE = 10.0
DEFAULT_UNCOND_SKIP_LAYERS = "22"
DEFAULT_NEGATIVE_PROMPT = ""

CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
LATENT_CHANNELS = 32
PACKED_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE  # 128.
TEXT_EMBED_DIM = 4096
DEFAULT_MAX_TEXT_TOKENS = 512
MIN_TEXT_TOKENS = 64
MAX_TEXT_TOKENS = 512
TEXT_TOKEN_MULTIPLE = 64
NUM_DIT_LAYERS = 42
DEFAULT_PAD_TOKEN_ID = 248044
DEFAULT_EOS_TOKEN_ID = 248046

# Vision graph geometry for Helios's native `qwen` image processor (`16x16` patches,
# `2x2` spatial merge, symmetric `[-1, 1]` normalization matching AutoencoderKLFlux2).
# Official `Moss-Image-Edit` LoRA uses `ref-prefix-only-t0__target-text-original-moss-v1`
# (`vision=False` in the Qwen3.5 text encoder; image tokens are stripped before encoding).
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 2304)
VISION_FEATURES_PER_REQUEST = 576  # 2304 // 4.
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 1
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 768 * 768  # 589,824 px.
VISION_PIXEL_WIDTH = 1536  # 3 * 2 * 16 * 16.
QWEN35_VISION_START_TOKEN_ID = 248053
QWEN35_VISION_END_TOKEN_ID = 248054
QWEN35_IMAGE_TOKEN_ID = 248056
QWEN35_VIDEO_TOKEN_ID = 248057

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
    (768, 768),  # 1.000 -> 48x48 = 2304 packed ref tokens.
    (1024, 576),  # 1.778 -> 64x36 = 2304 packed ref tokens.
    (576, 1024),  # 0.562 -> 36x64 = 2304 packed ref tokens.
)
MAX_REF_LATENT_TOKENS = 2304

# Inline Jinja template matching `tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
# tokenize=False, add_generation_prompt=True, enable_thinking=True)` for plain-text T2I turns,
# and emitting `<|image_pad|>` placeholders for `/v1/images/edits` image items (which
# `MOSSQwen35TextEncoder.compact_input_ids` strips on device before Qwen3.5 encoding).
MOSS_IMAGE_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' -%}"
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
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n<think>\\n' -}}"
    "{%- endif -%}"
)

# Exact safetensors bytes in OpenMOSS-Team/MOSS-Image-SFT and OpenMOSS-Team/MOSS-Image-Base:
# text_encoder (16,785,478,992) + transformer (10,164,664,216) + vae (249,521,372).
_MOSS_IMAGE_STORED_BYTES = 27_199_664_580
# Resident device weights for T2I-only (dropping Qwen3.5 vision tower and AutoencoderKLFlux2
# encoder/quant_conv while keeping the small decoder in FP32 and text tower + DiT in BF16).
_MOSS_IMAGE_T2I_DEVICE_BYTES = 26_177_084_248
# FP32 AutoencoderKLFlux2 `encoder` + `quant_conv` weights retained when `/v1/images/edits` is enabled.
_MOSS_IMAGE_VAE_ENCODER_FP32_BYTES = 137_703_424
_MOSS_IMAGE_DEVICE_BYTES = (
    _MOSS_IMAGE_T2I_DEVICE_BYTES + _MOSS_IMAGE_VAE_ENCODER_FP32_BYTES
)
_MOSS_IMAGE_GRAPH_OVERHEAD_BYTES = 4096 << 20
_MOSS_IMAGE_EDIT_GRAPH_OVERHEAD_BYTES = 512 << 20
_MOSS_IMAGE_PER_RESOLUTION_GRAPH_BYTES = 64 << 20
_MOSS_IMAGE_VISION_BYTES = 16 << 20
_MOSS_IMAGE_VISION_SLOT_BYTES = 1 << 20

_EDIT_EXTRA_REGIONS: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("ref_latents", (MAX_REF_LATENT_TOKENS, PACKED_LATENT_DIM), "bfloat16"),
    ("ref_grid", (2,), "int32"),
    ("has_ref_image", (1,), "int32"),
)

_KOHYA_LAYER_PROJ_RE = re.compile(
    r"^layers_(\d+)_proj_(qkv|q|k|v|o|ffn_up_gate|ffn_down)$"
)
_KOHYA_TEXT_BLOCK_RE = re.compile(
    r"^text_embedder_blocks_(\d+)_(qkv|proj|ffn_gate|ffn_up|ffn_down)$"
)
_KOHYA_TIME_EMBED_RE = re.compile(r"^time_embedding_(\d+)$")
_KOHYA_DIRECT_MODULES = frozenset(
    {
        "shared_block_modulation",
        "video_head_modulation",
        "video_embedder",
        "final_linear_video",
    }
)


def moss_image_text_buckets(max_text_tokens: int) -> tuple[int, ...]:
    """Return sorted prompt-token buckets bounded by `max_text_tokens`."""
    cap = int(max_text_tokens)
    if cap > 128:
        return (128, cap)
    return (cap,)


def moss_image_edit_text_buckets(max_text_tokens: int) -> tuple[int, ...]:
    """Return sorted encode-input token buckets including the multimodal edit bucket."""
    edit_bucket = int(max_text_tokens) + VISION_FEATURES_PER_REQUEST + 64
    return tuple(sorted({*moss_image_text_buckets(max_text_tokens), edit_bucket}))


def parse_uncond_skip_layers(
    raw: str,
    *,
    num_layers: int = NUM_DIT_LAYERS,
) -> tuple[int, ...]:
    """Parse and validate comma-separated 0-based DiT layer indices skipped on the uncond branch."""
    stripped = str(raw).strip()
    if not stripped:
        return ()
    indices: list[int] = []
    seen: set[int] = set()
    for token in stripped.split(","):
        part = token.strip()
        if not part:
            raise UsageError(f"invalid empty entry in uncond_skip_layers={raw!r}")
        if not part.isdigit():
            raise UsageError(
                f"uncond_skip_layers entries must be non-negative integers, got {part!r} in {raw!r}"
            )
        idx = int(part)
        if not 0 <= idx < num_layers:
            raise UsageError(
                f"uncond_skip_layers index {idx} out of range [0, {num_layers})"
            )
        if idx in seen:
            raise UsageError(
                f"duplicate layer index {idx} in uncond_skip_layers={raw!r}"
            )
        seen.add(idx)
        indices.append(idx)
    return tuple(sorted(indices))


def normalize_moss_image_adapter_key(key: str) -> str:
    """Map ComfyUI, Diffusers, and Kohya MOSS-Image adapter keys to canonical `dit.*` paths."""
    s = key
    for prefix in (
        "diffusion_model.",
        "model.diffusion_model.",
        "transformer.",
        "dit.",
    ):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break

    for kohya in ("lora_unet_", "lora_transformer_", "lycoris_"):
        if s.startswith(kohya):
            body = s[len(kohya) :]
            if body in _KOHYA_DIRECT_MODULES:
                return f"dit.{body}"
            if body == "text_embedder_proj":
                return "dit.text_embedder.proj"
            match = _KOHYA_TIME_EMBED_RE.fullmatch(body)
            if match is not None:
                return f"dit.time_embedding.{match.group(1)}"
            match = _KOHYA_LAYER_PROJ_RE.fullmatch(body)
            if match is not None:
                return f"dit.layers.{match.group(1)}.proj.{match.group(2)}"
            match = _KOHYA_TEXT_BLOCK_RE.fullmatch(body)
            if match is not None:
                return f"dit.text_embedder.blocks.{match.group(1)}.{match.group(2)}"
            return key

    if (
        s.startswith("layers.")
        or s.startswith("text_embedder.")
        or s.startswith("time_embedding.")
        or s in _KOHYA_DIRECT_MODULES
    ):
        return f"dit.{s}"
    return key


def _max_latent_patches(resolutions: tuple[tuple[int, int], ...]) -> int:
    return max((w // CANVAS_MULTIPLE) * (h // CANVAS_MULTIPLE) for w, h in resolutions)


def _estimate_graph_bytes(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    enable_edits: bool = True,
) -> int:
    max_patches = _max_latent_patches(resolutions)
    max_pixels = max(w * h for w, h in resolutions)
    vae_decode_peak_bytes = max_pixels * 128 * 4 * 2
    vae_encode_peak_bytes = (VISION_MAX_PIXELS * 128 * 4 * 2) if enable_edits else 0
    ref_tokens = MAX_REF_LATENT_TOKENS if enable_edits else 0
    denoise_peak_bytes = (max_patches + ref_tokens + max_text_tokens) * 192 * 1024
    rgb_outputs_bytes = sum(w * h * 3 for w, h in resolutions)
    per_resolution_bytes = len(resolutions) * _MOSS_IMAGE_PER_RESOLUTION_GRAPH_BYTES
    edit_overhead_bytes = _MOSS_IMAGE_EDIT_GRAPH_OVERHEAD_BYTES if enable_edits else 0
    return align_up(
        max(vae_decode_peak_bytes, vae_encode_peak_bytes, denoise_peak_bytes)
        + rgb_outputs_bytes
        + per_resolution_bytes
        + _MOSS_IMAGE_GRAPH_OVERHEAD_BYTES
        + edit_overhead_bytes,
        1 << 20,
    )


def _rank_costs_for(
    *,
    resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    enable_edits: bool = True,
) -> RankCosts:
    max_patches = _max_latent_patches(resolutions)
    state_row_bytes = estimate_diffusion_state_row_bytes(
        prompt_shape=(max_text_tokens, TEXT_EMBED_DIM),
        latent_shape=(max_patches, PACKED_LATENT_DIM),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
        extra_regions=_EDIT_EXTRA_REGIONS if enable_edits else (),
    )
    return RankCosts(
        state_row_bytes=state_row_bytes,
        page_bytes=0,
        graph_bytes=_estimate_graph_bytes(
            resolutions=resolutions,
            max_text_tokens=max_text_tokens,
            enable_edits=enable_edits,
        ),
        vision_bytes=_MOSS_IMAGE_VISION_BYTES if enable_edits else 0,
        vision_slot_bytes=_MOSS_IMAGE_VISION_SLOT_BYTES if enable_edits else 0,
    )


@dataclass(frozen=True)
class MOSSImageParameters(RecipeParameters):
    """Preparation parameters for single-GPU unified MOSS-Image serving."""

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
        help="default Euler denoising step count (runtime accepts 1..=64; default: 28)",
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
        help="maximum chat-templated prompt tokens encoded by Qwen3.5-9B (default: 512)",
        status_label=lambda v: f"max text tokens {v}",
    )
    negative_prompt: str = param(
        DEFAULT_NEGATIVE_PROMPT,
        flag="--negative-prompt",
        group="diffusion options",
        metavar="TEXT",
        value_type=str,
        manifest_key="negative_prompt",
        dict_key="negative_prompt",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="unconditional negative prompt baked into the core during export (default: empty string)",
    )
    uncond_skip_layers: str = param(
        DEFAULT_UNCOND_SKIP_LAYERS,
        flag="--uncond-skip-layers",
        group="diffusion options",
        metavar="LAYERS",
        value_type=str,
        manifest_key="uncond_skip_layers",
        dict_key="uncond_skip_layers",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="comma-separated 0-based DiT block indices skipped on the uncond CFG branch (default: 22; empty disables)",
        status_label=lambda v: f"skip layers {v or 'none'}",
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
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(
                f"moss-image steps must lie in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}"
            )
        if (
            not MIN_TEXT_TOKENS <= self.max_text_tokens <= MAX_TEXT_TOKENS
            or self.max_text_tokens % TEXT_TOKEN_MULTIPLE != 0
        ):
            raise UsageError(
                f"moss-image max_text_tokens must be a multiple of {TEXT_TOKEN_MULTIPLE} in "
                f"[{MIN_TEXT_TOKENS}, {MAX_TEXT_TOKENS}], got {self.max_text_tokens}"
            )
        parse_uncond_skip_layers(self.uncond_skip_layers, num_layers=NUM_DIT_LAYERS)
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"moss-image requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

    def adjust_context(self, context_tokens: int, context: ParameterContext) -> int:
        del context_tokens, context
        return (
            self.max_text_tokens + VISION_FEATURES_PER_REQUEST + 64
            if self.enable_edits
            else self.max_text_tokens
        )

    def adjust_weights_bytes(
        self, weights_bytes: int, context: ParameterContext
    ) -> int:
        """Subtract omitted `AutoencoderKLFlux2` encoder weights when `--language-model-only` is set."""
        del context
        if not self.enable_edits:
            return max(0, weights_bytes - _MOSS_IMAGE_VAE_ENCODER_FP32_BYTES)
        return weights_bytes

    def adjust_rank_costs(
        self, costs: RankCosts, context: ParameterContext
    ) -> RankCosts:
        del costs
        dims = tuple((res.width, res.height) for res in self.resolutions.parsed())
        unfolded = _rank_costs_for(
            resolutions=dims,
            max_text_tokens=self.max_text_tokens,
            enable_edits=self.enable_edits,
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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for MOSS-Image."""
    from .preparation import PreparationConfig
    from .preparation import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("MOSS-Image preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan,
        compile_forwards=compile_forwards,
        kernel_cache=kernel_cache,
        retain_graphs=retain_graphs,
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
    return (
        RankUsage(
            prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]
        ),
    )


_DEFAULT_PARAMETERS = MOSSImageParameters(
    max_concurrency=4,
    max_concurrency_limit=16,
    prefill_chunk=MAX_INPUT_TOKENS,
    vision=VisionParameters(separable_encoder=True),
)

RECIPE = Recipe(
    name="moss_image",
    served_model_name="MOSS-Image-SFT",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="moss-image-sft",
            repository=MOSS_IMAGE_SFT_REPOSITORY,
            revision=MOSS_IMAGE_SFT_REVISION,
            architecture="MOSSImagePipeline",
            stored_bytes=_MOSS_IMAGE_STORED_BYTES,
            device_bytes=_MOSS_IMAGE_DEVICE_BYTES,
            served_model_name="MOSS-Image-SFT",
        ),
        Checkpoint(
            alias="moss-image-base",
            repository=MOSS_IMAGE_BASE_REPOSITORY,
            revision=MOSS_IMAGE_BASE_REVISION,
            architecture="MOSSImagePipeline",
            stored_bytes=_MOSS_IMAGE_STORED_BYTES,
            device_bytes=_MOSS_IMAGE_DEVICE_BYTES,
            served_model_name="MOSS-Image-Base",
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=_DEFAULT_PARAMETERS,
    ranks=MappingProxyType(
        {
            1: _rank_costs_for(
                resolutions=tuple(
                    (res.width, res.height)
                    for res in _DEFAULT_PARAMETERS.resolutions.parsed()
                ),
                max_text_tokens=_DEFAULT_PARAMETERS.max_text_tokens,
                enable_edits=_DEFAULT_PARAMETERS.enable_edits,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=_MOSS_IMAGE_VISION_BYTES,
)
