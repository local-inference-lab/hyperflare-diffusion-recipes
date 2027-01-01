# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 single-GPU joint audio-video (`/v1/videos` T2VA + FL2VA) recipe declaration.

Imports no GPU, PyTorch, Diffusers, Transformers, Triton, FlashInfer, or `b12x`
modules so CLI help, checkpoint resolution, and memory planning run offline
without a CUDA runtime.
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
    DiffusionVideoVariantsParameters,
    VideoVariant,
    diffusion_text_buckets,
    estimate_diffusion_state_row_bytes,
)

# Pinned MiniMaxAI/MiniMax-H3 revision and T2VA/FL2VA Diffusers allowlist.
# Excludes duplicate `FL2VA/`, `Ref2VA/`, and `transformer_ref/` partitions so
# downloads pull the 134.13 GiB `transformer/` + `text_encoder/` + `vae/` + `audio_vae/` set.
MINIMAX_H3_REPOSITORY = "MiniMaxAI/MiniMax-H3"
MINIMAX_H3_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
MINIMAX_H3_ALLOW_PATTERNS: tuple[str, ...] = (
    "model_index.json",
    "modular_model_index.json",
    "scheduler/*",
    "audio_scheduler/*",
    "tokenizer/*",
    "processor/*",
    "text_encoder/*",
    "transformer/*",
    "vae/*",
    "audio_vae/*",
)

# Default 32-aligned 24 fps video variants (`frames = 17 * n + 5`, 124 frames = 5.17 s):
# - 832x480x124 and 480x832x124 share 37 * 15 * 26 = 14,430 video tokens + 414 audio rows + 390 keyframe rows.
DEFAULT_VIDEO_VARIANTS = "832x480x124,480x832x124"
VIDEO_FPS = 24

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
VAE_CLIP_LENGTH = 17
VAE_TOKENS_CHUNK_SIZE = 5
VAE_TOKEN_DROP = 3
PATCH_SIZE: tuple[int, int, int] = (1, 2, 2)
SPATIAL_PATCH_STRIDE = VAE_SPATIAL_COMPRESSION * PATCH_SIZE[1]  # 32 px per video DiT token.
VIDEO_LATENT_CHANNELS = 24
VIDEO_PACKED_DIM = VIDEO_LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 96.

# Audio VAE (`32 kHz`, `hop_length = 800` -> 40 audio latents/s, mono decoder taking stereo as batch=2).
AUDIO_SAMPLE_RATE = 32_000
AUDIO_HOP_LENGTH = 800
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_LATENT_CHANNELS = 32
AUDIO_CHANNELS = 2

# Qwen3-VL text backbone (64 layers, hidden_size=5120; conditions on pre-final-norm hidden_states[50])
# and hoisted transformer token refiner (`hidden_size = 5376`, 2 blocks + final RMSNorm).
TEXT_ENCODER_LAYER = 50
TEXT_EMBED_DIM = 5120
TRANSFORMER_HIDDEN_SIZE = 5376
DEFAULT_MAX_TEXT_TOKENS = 512
MIN_MAX_TEXT_TOKENS = 64
MAX_TEXT_TOKENS_LIMIT = 1024

# Rectified-flow Euler ("blend") dual-schedule defaults (`MiniMaxH3Scheduler`).
# `flow_shift = -1.0` selects auto shift on device: `6.0` at `steps == 4` (LightX2V
# 4-step v1.3 768p Turbo) and `12.0` otherwise (base MiniMax-H3 and LightX2V 8-step v1.2).
DEFAULT_STEPS = 50
MIN_STEPS = 1
MAX_STEPS = 60
DEFAULT_FLOW_SHIFT = -1.0
AUTO_FLOW_SHIFT_BASE = 12.0
AUTO_FLOW_SHIFT_4STEP = 6.0
DEFAULT_AUDIO_FLOW_SHIFT = 3.0
MIN_FLOW_SHIFT = 1.0
MAX_FLOW_SHIFT = 20.0
MIN_FLOW_SHIFT_PARAM = -1.0

# Keyframe conditioning contract from MiniMaxH3ModularPipeline.
KEYFRAME_ENCODE_SEED = 42
KEYFRAME_NOISE_AUG = 0.999

# Per-row AdaLN modality tags matching MiniMaxH3Transformer3DModel.
MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2
MINIMAX_H3_MODALITY_NUM = 3

# Weight quantization choices:
# - `mxfp8`: online FlashInfer MXFP8 on Qwen3-VL 50 text layers + 50 DiT block attn/ff linears;
#   AdaLN, token_refiner, context_embedder, embed_tokens, visual, and video VAE stay BF16 (~75.75 GiB, 1x 96 GiB GPU).
# - `mxfp8_dit`: online FlashInfer MXFP8 on 50 DiT block attn/ff linears only; Qwen3-VL text encoder,
#   AdaLN, token_refiner, and video VAE stay BF16 (~97.74 GiB, >=141 GiB GPUs).
# - `bf16`: unquantized BF16 text encoder + transformer + video VAE decoder (~115.12 GiB, >=141 GiB GPUs).
DEFAULT_QUANTIZATION = "mxfp8"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8", "mxfp8_dit")

# SM120 DiT self-attention backend choices:
# - `skip-sparse`: CuTe-DSL SM120 ragged FP8 TMA with dynamic `cu_seqlens` and Skip-SoftMax (`0.1 / active_len`).
# - `trtllm`: dense TRT-LLM FMHA v2 SM120 FP8 with dynamic Q/K/V per-tensor scales and algebraic LSE tail cancellation.
# - `sa3`: SM120 NVFP4 SageAttention3 (`nvfp4_attention_sm120`) with active-mean K centering and nat-log LSE tail cancellation.
DEFAULT_ATTENTION = "skip-sparse"
ATTENTION_CHOICES: tuple[str, ...] = ("trtllm", "sa3", "skip-sparse")

# Hardware NVENC transient VRAM headroom matching Helios runtime_core::memory.
NVENC_RESERVE_BYTES = 256 << 20

# Vision preprocessing geometry (`ImageSettings::Qwen` matching Qwen3VLProcessor):
# 16x16 patches, 2x2 spatial merge -> 32 px per merged vision token; max_pixels = 768 * 1344 = 1,032,192
# matches MiniMax-H3's canvas_max_pixels and yields at most 1,024 merged vision features (4,096 patches).
VISION_PATCH_SIZE = 16
VISION_TEMPORAL_PATCH_SIZE = 2
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE  # 4.
VISION_PIXEL_WIDTH = 3 * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 1536.
VISION_POSITION_EMBEDDINGS = 2304
VISION_DEEPSTACK_INDEXES: tuple[int, ...] = (8, 16, 24)
VISION_MIN_PIXELS = 65_536
VISION_MAX_PIXELS = 768 * 1344  # 1,032,192.
VISION_PATCH_CAPACITIES: tuple[int, ...] = (256, 1024, 4096)
VISION_FEATURES_PER_REQUEST = 1024
VISION_MAX_IMAGES = 1

# Inline Jinja template matching MiniMaxH3TextEncoderStep (verbatim prompt on T2VA) and
# MiniMaxH3FL2VATextEncoderStep (`"<Picture 1>: <|vision_start|><|image_pad|><|vision_end|>"`
# followed by verbatim prompt on FL2VA).
MINIMAX_H3_CHAT_TEMPLATE = (
    "{%- set img_idx = namespace(value=0) -%}"
    "{%- for message in messages -%}"
    "{%- if message.content is string -%}"
    "{{- message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{%- set img_idx.value = img_idx.value + 1 -%}"
    "{{- '<Picture ' ~ img_idx.value ~ '>: <|vision_start|><|image_pad|><|vision_end|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def video_variant_latent_frames(
    variant: VideoVariant,
    *,
    frames_per_chunk: int = VAE_CLIP_LENGTH,
    latents_per_chunk: int = VAE_TOKENS_CHUNK_SIZE,
) -> int:
    """Return the video VAE latent frame count `5 * n + 2` for `17 * n + 5` pixel frames."""
    if (variant.frames - latents_per_chunk) % frames_per_chunk != 0:
        raise ValueError(
            f"MiniMax-H3 frame count must satisfy {frames_per_chunk}n + {latents_per_chunk}, got {variant.frames}"
        )
    return ((variant.frames - latents_per_chunk) // frames_per_chunk) * latents_per_chunk + 2


def video_variant_spatial_patches(variant: VideoVariant) -> int:
    """Return the single-frame spatial patch count `(H // 32) * (W // 32)` for `variant`."""
    return (variant.height // SPATIAL_PATCH_STRIDE) * (variant.width // SPATIAL_PATCH_STRIDE)


def video_variant_video_tokens(
    variant: VideoVariant,
    *,
    frames_per_chunk: int = VAE_CLIP_LENGTH,
    latents_per_chunk: int = VAE_TOKENS_CHUNK_SIZE,
) -> int:
    """Return the 3-D video DiT patch-token count `(5n + 2) * (H // 32) * (W // 32)`."""
    return video_variant_latent_frames(
        variant,
        frames_per_chunk=frames_per_chunk,
        latents_per_chunk=latents_per_chunk,
    ) * video_variant_spatial_patches(variant)


def video_variant_audio_latents(
    variant: VideoVariant,
    *,
    fps: float = float(VIDEO_FPS),
    latents_per_second: int = AUDIO_LATENTS_PER_SECOND,
) -> int:
    """Return the per-channel audio latent frame count `round(frames / fps * 40)`."""
    return max(1, int(round(float(variant.frames) / float(fps) * float(latents_per_second))))


def video_variant_audio_rows(
    variant: VideoVariant,
    *,
    fps: float = float(VIDEO_FPS),
    latents_per_second: int = AUDIO_LATENTS_PER_SECOND,
    audio_channels: int = AUDIO_CHANNELS,
) -> int:
    """Return the channel-major stereo audio row count `2 * audio_latents`."""
    return video_variant_audio_latents(
        variant, fps=fps, latents_per_second=latents_per_second
    ) * int(audio_channels)


def video_variant_audio_samples(
    variant: VideoVariant,
    *,
    fps: float = float(VIDEO_FPS),
    latents_per_second: int = AUDIO_LATENTS_PER_SECOND,
    hop_length: int = AUDIO_HOP_LENGTH,
) -> int:
    """Return the exact per-channel 32 kHz PCM sample count `audio_latents * 800`."""
    return video_variant_audio_latents(variant, fps=fps, latents_per_second=latents_per_second) * int(hop_length)


def video_variant_profile_tokens(variant: VideoVariant) -> int:
    """Return total target audio+video DiT tokens keying `DIFFUSION_DENOISE`."""
    return video_variant_video_tokens(variant) + video_variant_audio_rows(variant)


def max_conditioning_tokens(max_text_tokens: int, *, enable_vision: bool) -> int:
    """Return the static conditioning token capacity (text + optional FL2VA vision block)."""
    if not enable_vision:
        return int(max_text_tokens)
    # 768x1344 max_pixels yields <= 1,008 vision pad tokens + 8 wrapper tokens ("<Picture 1>: " + start/end).
    # Adding VISION_FEATURES_PER_REQUEST (1024) covers 1,008 + 8 + max_text_tokens and keeps 128-alignment.
    return int(max_text_tokens) + VISION_FEATURES_PER_REQUEST


def encode_input_buckets(max_text_tokens: int, *, enable_vision: bool) -> tuple[int, ...]:
    """Return ascending 128-aligned token capacities for `DIFFUSION_ENCODE` graphs."""
    max_cond = max_conditioning_tokens(max_text_tokens, enable_vision=enable_vision)
    return diffusion_text_buckets(max_cond, min_bucket=128)


# Default catalog maximums (`832x480x124`: 14,430 video tokens, 414 audio rows, 390 keyframe tokens, 1,536 cond tokens).
_DEFAULT_MAX_VIDEO_TOKENS = 14_430
_DEFAULT_MAX_AUDIO_ROWS = 414
_DEFAULT_MAX_SPATIAL_PATCHES = 390
_DEFAULT_MAX_COND_TOKENS = max_conditioning_tokens(DEFAULT_MAX_TEXT_TOKENS, enable_vision=True)

# Safetensors bytes in MiniMaxAI/MiniMax-H3 (`12253298adb81e36757eabebb81d2ba1c0cc70cc`) under MINIMAX_H3_ALLOW_PATTERNS:
# text_encoder (62.14 GiB) + transformer (61.73 GiB) + vae (9.70 GiB) + audio_vae (572 MiB) = 134.13 GiB.
_MINIMAX_H3_STORED_BYTES = 144_020_000_000
# Resident single-GPU device weights after dropping Qwen3-VL layers[50:]/norm/lm_head and AudioVAE encoder:
# - BF16 (`115.12 GiB`): text_encoder BF16 (47.97 GiB) + transformer BF16/FP32 (61.72 GiB) + VAEs (5.43 GiB).
# - MXFP8 DiT only (`97.74 GiB`): DiT attn+ff MXFP8 (18.51 GiB), AdaLN+refiner BF16 (25.71 GiB), text_encoder BF16.
# - MXFP8 (`75.75 GiB`): Qwen3-VL 50 layers MXFP8 (23.41 GiB) + embed/visual BF16 (2.56 GiB) +
#   DiT attn+ff MXFP8 (18.51 GiB) + AdaLN+refiner BF16 (25.71 GiB) + FP32 heads (0.12 GiB) + Video/Audio VAEs (5.43 GiB).
_MINIMAX_H3_BF16_DEVICE_BYTES = 123_610_000_000
_MINIMAX_H3_MXFP8_DIT_DEVICE_BYTES = 104_950_000_000
_MINIMAX_H3_MXFP8_DEVICE_BYTES = 81_340_000_000

_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(_DEFAULT_MAX_COND_TOKENS, TRANSFORMER_HIDDEN_SIZE),
    latent_shape=(_DEFAULT_MAX_VIDEO_TOKENS, VIDEO_PACKED_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("text_token_tags", (_DEFAULT_MAX_COND_TOKENS,), "int32"),
        ("audio_latents", (_DEFAULT_MAX_AUDIO_ROWS, AUDIO_LATENT_CHANNELS), "float32"),
        ("ref_first_frame", (_DEFAULT_MAX_SPATIAL_PATCHES, VIDEO_PACKED_DIM), "float32"),
        ("has_ref_image", (1,), "int32"),
    ),
)


@dataclass(frozen=True)
class MiniMaxH3Parameters(RecipeParameters):
    """Preparation parameters for single-GPU MiniMax-H3 joint audio-video `/v1/videos` serving."""

    video_variants: DiffusionVideoVariantsParameters = DiffusionVideoVariantsParameters(
        catalog=DEFAULT_VIDEO_VARIANTS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=1920,
        temporal_stride=VAE_CLIP_LENGTH,
        temporal_remainder=VAE_TOKENS_CHUNK_SIZE,
        min_frames=124,
        max_frames=345,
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
        help="default rectified-flow Euler denoising steps (default: 50; runtime range 1..=60)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=MIN_MAX_TEXT_TOKENS,
        max_value=MAX_TEXT_TOKENS_LIMIT,
        multiple_of=64,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum prompt text tokens (excluding FL2VA vision block tokens)",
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
        help="linear precision: mxfp8 (text encoder + DiT attn/ff MXFP8, AdaLN/refiner/VAE BF16, ~75.8 GiB), mxfp8_dit (DiT attn/ff MXFP8 only), or bf16",
        status_label=lambda v: f"quantization {v}",
    )
    attention: str = param(
        DEFAULT_ATTENTION,
        flag="--attention",
        group="diffusion options",
        metavar="MODE",
        choices=ATTENTION_CHOICES,
        manifest_key="attention",
        dict_key="attention",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help=(
            "SM120 DiT self-attention backend: skip-sparse (ragged FP8 + Skip-SoftMax 0.1/active_len), "
            "trtllm (dense TRTLLM FMHA v2 FP8), or sa3 (SM120 NVFP4 SageAttention3)"
        ),
        status_label=lambda v: f"attention {v}",
    )
    vae_tiling: bool = param(
        True,
        flag="--vae-tiling",
        group="diffusion options",
        manifest_key="vae_tiling",
        dict_key="vae_tiling",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="keep AutoencoderKLMiniMaxH3 256x256 spatial tiling enabled (upstream default; disabling changes pixels)",
    )
    vision: VisionParameters = VisionParameters()
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        ckpt = context.checkpoint
        if self.quantization != "bf16" and ckpt is not None:
            quantized = ckpt.online_quantized_device_bytes.get(self.quantization)
            if quantized is not None:
                return quantized
        return weights_bytes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(f"minimax-h3 steps must lie in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}")
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"minimax-h3 quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.attention not in ATTENTION_CHOICES:
            raise UsageError(
                f"minimax-h3 attention must be one of {ATTENTION_CHOICES}, got {self.attention!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"minimax-h3 requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )
        profile_geoms: dict[int, tuple[int, int, int]] = {}
        for variant in self.video_variants.parsed():
            geom = (
                video_variant_video_tokens(variant),
                video_variant_audio_rows(variant),
                video_variant_spatial_patches(variant),
            )
            profile = geom[0] + geom[1]
            existing = profile_geoms.get(profile)
            if existing is not None and existing != geom:
                raise UsageError(
                    f"video variant {variant.label} joint token count {profile} collides with distinct "
                    f"(video_tokens, audio_rows, keyframe_tokens) geometry {existing} != {geom}"
                )
            profile_geoms[profile] = geom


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
    """Prepare captured VISION, ENCODE, DENOISE, and joint A/V DECODE graphs for MiniMax-H3."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("MiniMax-H3 preparation supports one local GPU (world_size == 1)")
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


_CHECKPOINT_EXTRA_KWARGS = (
    {"allow_patterns": MINIMAX_H3_ALLOW_PATTERNS}
    if "allow_patterns" in Checkpoint.__dataclass_fields__
    else {}
)

RECIPE = Recipe(
    name="minimax_h3",
    served_model_name="MiniMax-H3",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="minimax-h3",
            repository=MINIMAX_H3_REPOSITORY,
            revision=MINIMAX_H3_REVISION,
            architecture="MiniMaxH3ModularPipeline",
            stored_bytes=_MINIMAX_H3_STORED_BYTES,
            device_bytes=_MINIMAX_H3_BF16_DEVICE_BYTES,
            online_quantized_device_bytes={
                "mxfp8": _MINIMAX_H3_MXFP8_DEVICE_BYTES,
                "mxfp8_dit": _MINIMAX_H3_MXFP8_DIT_DEVICE_BYTES,
            },
            served_model_name="MiniMax-H3",
            **_CHECKPOINT_EXTRA_KWARGS,
        ),
    ),
    context=_DEFAULT_MAX_COND_TOKENS,
    page_tokens=0,
    parameters=MiniMaxH3Parameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=_DEFAULT_MAX_COND_TOKENS,
        vision=VisionParameters(),
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=6 << 30,
                vision_bytes=64 << 20,
                vision_slot_bytes=8 << 20,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
