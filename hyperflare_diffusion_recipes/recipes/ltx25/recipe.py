# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""LTX-2.5 distilled single-GPU joint audio-video (`/v1/videos` T2V + I2V) recipe declaration.

Imports no GPU, PyTorch, Diffusers, Transformers, Triton, or `b12x` modules so CLI
help, checkpoint resolution, and memory planning run offline without a CUDA runtime.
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
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionVideoVariantsParameters,
    VideoVariant,
    estimate_diffusion_state_row_bytes,
)

# Pinned Lightricks/LTX-2.5-Diffusers revision and distilled-only allowlist.
# Excludes unused `transformer_full/`, `prompt_enhancer/`, `diffusion_decoder/`,
# `latent_upsampler/`, `temporal_latent_upsampler/`, duplicate `-of-00008`
# transformer shards, duplicate monolithic `connectors/diffusion_pytorch_model.safetensors`,
# and root LoRA weights so distilled downloads fetch 65.25 GiB rather than >160 GiB.
LTX25_REPOSITORY = "Lightricks/LTX-2.5-Diffusers"
LTX25_REVISION = "6c8059af7e66620e0c6bab3237cd591e2fdf61b7"
LTX25_ALLOW_PATTERNS: tuple[str, ...] = (
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "processor/*",
    "vae/*",
    "audio_vae/*",
    "vocoder/*",
    "duration_head/*",
    "text_encoder/*",
    "connectors/config.json",
    "connectors/diffusion_pytorch_model.safetensors.index.json",
    "connectors/diffusion_pytorch_model-*-of-00002.safetensors",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer/diffusion_pytorch_model-*-of-00004.safetensors",
)

# Fixed 8-step distilled flow-matching sigma schedule (`CFG = 1.0`, `STG = 0.0`,
# `modality_scale = 1.0`, single DiT evaluation per step).
DISTILLED_SIGMA_VALUES: tuple[float, ...] = (
    1.0,
    0.99375,
    0.9875,
    0.98125,
    0.975,
    0.909375,
    0.725,
    0.421875,
)
FIXED_DISTILLED_STEPS = len(DISTILLED_SIGMA_VALUES)
REFINEMENT_SIGMAS = (0.85, 0.725, 0.421875)
# The optional spatial upsampler has 497,867,904 BF16 parameters in the pinned snapshot.
UPSAMPLER_DEVICE_BYTES = 497_867_904 * 2

# Native 32-aligned 24 fps video variants (`frames % 8 == 1`, aligned 1-to-1 with Wan2.2-TI2V-5B):
# - 832x480x49 and 480x832x49 share 7 * 15 * 26 = 2,730 video tokens + 51 audio tokens (2,781 joint tokens).
# - 1280x704x49 and 704x1280x49 share 7 * 22 * 40 = 6,160 video tokens + 51 audio tokens (6,211 joint tokens).
DEFAULT_VIDEO_VARIANTS = "832x480x49,480x832x49,1280x704x49,704x1280x49"
VIDEO_FPS = 24

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 32
VAE_TEMPORAL_COMPRESSION = 8
VIDEO_PATCH_SIZE = 1
VIDEO_PATCH_SIZE_T = 1
SPATIAL_PATCH_STRIDE = VAE_SPATIAL_COMPRESSION * VIDEO_PATCH_SIZE  # 32 px per video DiT token.
VIDEO_LATENT_CHANNELS = 128
VIDEO_PACKED_DIM = VIDEO_LATENT_CHANNELS * VIDEO_PATCH_SIZE_T * VIDEO_PATCH_SIZE * VIDEO_PATCH_SIZE  # 128.

# Audio VAE (`16 kHz`, `hop_length=160`, `temporal_compression=4` -> 25 audio latent frames/s)
# and `LTX2VocoderWithBWE` (`48 kHz` stereo `float32` PCM output).
AUDIO_VAE_SAMPLE_RATE = 16_000
AUDIO_VAE_HOP_LENGTH = 160
AUDIO_VAE_TEMPORAL_COMPRESSION = 4
AUDIO_VAE_MEL_COMPRESSION = 4
AUDIO_MEL_BINS = 64
AUDIO_LATENT_MEL_BINS = AUDIO_MEL_BINS // AUDIO_VAE_MEL_COMPRESSION  # 16.
AUDIO_LATENT_CHANNELS = 8
AUDIO_PACKED_DIM = AUDIO_LATENT_CHANNELS * AUDIO_LATENT_MEL_BINS  # 128.
AUDIO_OUTPUT_SAMPLE_RATE = 48_000
AUDIO_OUTPUT_CHANNELS = 2

# Gemma 4 12B text backbone (`hidden_size=3840`, 48 layers + embedding = 49 states)
# projected by `LTX2TextConnectors` (`video_hidden_dim=4096`, `audio_hidden_dim=2048`,
# `num_learnable_registers=128`, `tokenizer_max_length=1024`).
VIDEO_TEXT_DIM = 4096
AUDIO_TEXT_DIM = 2048
MAX_TEXT_SEQ_LEN = 1024

DEFAULT_QUANTIZATION = "bf16"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8", "nvfp4")

# Hardware NVENC transient VRAM headroom matching Helios runtime_core::memory.
NVENC_RESERVE_BYTES = 256 << 20

# Input token capacities accepted by `DIFFUSION_ENCODE`:
# On I2V requests (`MaxSidePatchMerge` 16x16 patches with 2x2 merge up to max_image_size = 1280),
# an image expands to at most 40 * (40 + 1) = 1,640 row-broken tokens plus <= 1,024 text tokens.
INPUT_TEXT_BUCKETS: tuple[int, ...] = (256, 1024, 2816)
MAX_INPUT_TOKENS = 2816

# Vision preprocessing geometry (`MaxSidePatchMerge` + `RowBroken`, 16x16 CHW patches in [-1, 1]).
VISION_PATCH_SIZE = 16
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE  # 4.
VISION_MAX_IMAGE_SIZE = 1280
VISION_PATCH_FEATURES = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 768.
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 3584, 6400)
VISION_FEATURES_PER_REQUEST = 1600
VISION_MAX_IMAGES = 1

# Atomic Gemma 4 multimodal sentinel tokens from `tokenizer/tokenizer.json`
# (`<|image|>` = 258880, `<|image>` = 255999, `<image|>` = 258882).
LTX25_IMAGE_TOKEN = "<|image|>"
LTX25_IMAGE_BREAK_TOKEN = "<|image>"
LTX25_IMAGE_END_TOKEN = "<image|>"

# Jinja template matching `LTX2Pipeline._get_gemma_prompt_embeds` (`prompt.strip()` with
# `GemmaTokenizer` `add_bos_token=False, add_eos_token=False`) on T2V and prefixing `<|image|>`
# on I2V for row-broken vision expansion followed by on-device visual-token stripping and
# left-padding inside `DIFFUSION_ENCODE`.
LTX25_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.content is string -%}"
    "{{- message.content | trim -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '" + LTX25_IMAGE_TOKEN + "' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text | trim -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def video_variant_video_tokens(variant: VideoVariant) -> int:
    """Return the 3-D video DiT patch-token count `((T - 1) // 8 + 1) * (H // 32) * (W // 32)`."""
    t_lat = (variant.frames - 1) // VAE_TEMPORAL_COMPRESSION + 1
    h_lat = variant.height // SPATIAL_PATCH_STRIDE
    w_lat = variant.width // SPATIAL_PATCH_STRIDE
    return (t_lat // VIDEO_PATCH_SIZE_T) * (h_lat // VIDEO_PATCH_SIZE) * (w_lat // VIDEO_PATCH_SIZE)


def video_variant_spatial_patches(variant: VideoVariant) -> int:
    """Return the single-frame spatial patch count `(H // 32) * (W // 32)` for `variant`."""
    return (variant.height // SPATIAL_PATCH_STRIDE) * (variant.width // SPATIAL_PATCH_STRIDE)


def video_variant_audio_tokens(
    variant: VideoVariant,
    *,
    fps: float = float(VIDEO_FPS),
    audio_sample_rate: int = AUDIO_VAE_SAMPLE_RATE,
    audio_hop_length: int = AUDIO_VAE_HOP_LENGTH,
    audio_temporal_compression: int = AUDIO_VAE_TEMPORAL_COMPRESSION,
) -> int:
    """Return the audio latent frame count `round((T / fps) * (sr / hop / compression))`."""
    duration_s = float(variant.frames) / float(fps)
    audio_latents_per_second = (
        float(audio_sample_rate) / float(audio_hop_length) / float(audio_temporal_compression)
    )
    return max(1, round(duration_s * audio_latents_per_second))


def video_variant_profile_tokens(variant: VideoVariant) -> int:
    """Return total joint DiT tokens (`video_tokens + audio_tokens`) keying `DIFFUSION_DENOISE`."""
    return video_variant_video_tokens(variant) + video_variant_audio_tokens(variant)


def video_variant_audio_samples(
    variant: VideoVariant,
    *,
    fps: int = VIDEO_FPS,
    output_sample_rate: int = AUDIO_OUTPUT_SAMPLE_RATE,
) -> int:
    """Return exact per-channel PCM sample count `round(T / fps * output_sample_rate)` for MP4 muxing."""
    return max(16, round(float(variant.frames) * float(output_sample_rate) / float(fps)))


# Default catalog maximums (`1280x704x49` -> 6,160 video tokens, 880 single-frame tokens, 51 audio tokens).
_DEFAULT_MAX_VIDEO_TOKENS = 6_160
_DEFAULT_MAX_SPATIAL_PATCHES = 880
_DEFAULT_MAX_AUDIO_TOKENS = 51

# Exact safetensors bytes across the 15 distilled component files in `LTX25_ALLOW_PATTERNS`
# (`Lightricks/LTX-2.5-Diffusers` @ `6c8059af7e66620e0c6bab3237cd591e2fdf61b7`):
# transformer (37,976,221,088 B) + text_encoder (23,919,548,424 B) + connectors (6,344,489,096 B)
# + vae (1,452,233,194 B) + vocoder (258,305,056 B) + audio_vae (106,507,972 B) + duration_head (3,808,466 B).
_LTX25_STORED_BYTES = 70_061_113_296
# Resident BF16 device weights after pruning unused Gemma4 vision/audio/lm_head and AudioVAE encoder:
# Gemma4 12B text (~22.12 GiB) + connectors (~5.91 GiB) + 22B DiT (~35.37 GiB) + VideoVAE (~1.35 GiB)
# + AudioVAE decoder (~0.05 GiB) + VocoderWithBWE (~0.24 GiB) = ~65.04 GiB (~69.85 GB).
_LTX25_BF16_DEVICE_BYTES = 69_850_000_000
# Online-quantized resident device weights:
# - MXFP8 (~35.48 GiB / ~38.10 GB): 128-aligned Gemma4, connector, and DiT linears in MXFP8 (1.03125 B/param).
# - NVFP4 (~21.23 GiB / ~22.80 GB): 128-aligned Gemma4 (~5.68 GiB), connector (~1.66 GiB), and DiT (~9.80 GiB)
#   linears in NVFP4 (0.5625 B/param) + BF16 embed_tokens/heads/VAEs/vocoder (~4.09 GiB), fitting RTX 5090 (32 GiB).
_LTX25_MXFP8_DEVICE_BYTES = 38_100_000_000
_LTX25_NVFP4_DEVICE_BYTES = 22_800_000_000


def _state_row_bytes(video_tokens: int, audio_tokens: int, reference_tokens: int) -> int:
    return estimate_diffusion_state_row_bytes(
        prompt_shape=(MAX_TEXT_SEQ_LEN, VIDEO_TEXT_DIM),
        latent_shape=(video_tokens, VIDEO_PACKED_DIM),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
        extra_regions=(
            ("audio_prompt_embeds", (MAX_TEXT_SEQ_LEN, AUDIO_TEXT_DIM), "bfloat16"),
            ("prompt_attention_mask", (MAX_TEXT_SEQ_LEN,), "int32"),
            ("audio_latents", (audio_tokens, AUDIO_PACKED_DIM), "float32"),
            ("ref_first_frame", (reference_tokens, VIDEO_PACKED_DIM), "bfloat16"),
            ("has_ref_image", (1,), "int32"),
        ),
    )


@dataclass(frozen=True)
class LTX25Parameters(RecipeParameters):
    """Preparation parameters for single-GPU LTX-2.5 joint audio-video `/v1/videos` serving."""

    video_variants: DiffusionVideoVariantsParameters = DiffusionVideoVariantsParameters(
        catalog=DEFAULT_VIDEO_VARIANTS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=64,
        max_side=1920,
        temporal_stride=VAE_TEMPORAL_COMPRESSION,
        min_frames=9,
        max_frames=241,
    )
    steps: int = param(
        FIXED_DISTILLED_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="distilled flow-matching denoising steps (fixed at 8 for DISTILLED_SIGMA_VALUES)",
        status_label=lambda v: f"steps {v}",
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
        help="Gemma4, connector, and DiT linear weight format: bf16 (96 GB GPUs), mxfp8, or nvfp4 (32 GB RTX 5090)",
        status_label=lambda v: f"quantization {v}",
    )
    two_stage: bool = param(
        False,
        flag="--two-stage",
        group="diffusion options",
        manifest_key="two_stage",
        dict_key="two_stage",
        scope=ParameterScope.COMBINE,
        help="denoise at half width and height, upscale latents and refine for three steps during decode (MXFP8)",
    )
    vae_tiling: bool = param(
        False,
        flag="--vae-tiling",
        group="diffusion options",
        manifest_key="vae_tiling",
        dict_key="vae_tiling",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="enable spatial tiling in AutoencoderKLLTX2Video 3-D decode to bound peak scratch VRAM",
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
                weights_bytes = quantized
        return weights_bytes + (UPSAMPLER_DEVICE_BYTES if self.two_stage else 0)

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        costs = super().adjust_rank_costs(costs, context)
        if not self.two_stage:
            return costs
        variants = self.video_variants.parsed()
        # Only the coarse video latents cross graph boundaries. Both reference encodings survive VISION.
        video = max(map(video_variant_video_tokens, variants)) // 4
        audio = max(map(video_variant_audio_tokens, variants))
        refs = max(map(video_variant_spatial_patches, variants)) * 5 // 4
        canvases = len({(v.width, v.height) for v in variants})
        # Tiled 1280x704 with 49 and 121 frames uses a 9.02 GiB capture pool on GB10.
        outputs = sum(v.width * v.height * v.frames * 3 // 2 + video_variant_audio_samples(v) * 8 for v in variants)
        return replace(
            costs,
            state_row_bytes=_state_row_bytes(video, audio, refs),
            graph_bytes=max(costs.graph_bytes, (10 << 30) + outputs),
            vision_slot_bytes=costs.vision_slot_bytes + canvases * refs * VIDEO_PACKED_DIM * 2,
        )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steps != FIXED_DISTILLED_STEPS:
            raise UsageError(
                f"ltx-2.5 uses a fixed {FIXED_DISTILLED_STEPS}-step distilled sigma schedule, got --steps={self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"ltx-2.5 quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"ltx-2.5 requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )
        if self.two_stage and self.quantization != "mxfp8":
            raise UsageError("--two-stage requires --quantization mxfp8")
        profile_geoms: dict[int, tuple[int, int]] = {}
        for variant in self.video_variants.parsed():
            if self.two_stage:
                if variant.width % (2 * SPATIAL_PATCH_STRIDE) or variant.height % (2 * SPATIAL_PATCH_STRIDE):
                    raise UsageError(f"--two-stage requires both dimensions divisible by 64, got {variant.label}")
                if variant.width * variant.height > 1280 * 704 or variant.frames > 121:
                    raise UsageError("--two-stage preparation is budgeted for at most 1280 × 704 pixels and 121 frames")
            geom = (video_variant_video_tokens(variant), video_variant_audio_tokens(variant))
            profile = geom[0] + geom[1]
            existing = profile_geoms.get(profile)
            if existing is not None and existing != geom:
                raise UsageError(
                    f"video variant {variant.label} joint token count {profile} collides with distinct "
                    f"(video_tokens, audio_tokens) geometry {existing} != {geom}"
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
    """Prepare captured VISION, ENCODE, DENOISE, and joint A/V DECODE graphs for LTX-2.5."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("LTX-2.5 preparation supports one local GPU")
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
    {"allow_patterns": LTX25_ALLOW_PATTERNS}
    if "allow_patterns" in Checkpoint.__dataclass_fields__
    else {}
)

RECIPE = Recipe(
    name="ltx25",
    served_model_name="LTX-2.5",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="ltx-2.5",
            repository=LTX25_REPOSITORY,
            revision=LTX25_REVISION,
            architecture="LTX2VideoTransformer3DModel",
            stored_bytes=_LTX25_STORED_BYTES,
            device_bytes=_LTX25_BF16_DEVICE_BYTES,
            online_quantized_device_bytes={
                "mxfp8": _LTX25_MXFP8_DEVICE_BYTES,
                "nvfp4": _LTX25_NVFP4_DEVICE_BYTES,
            },
            served_model_name="LTX-2.5",
            **_CHECKPOINT_EXTRA_KWARGS,
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=LTX25Parameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=MAX_INPUT_TOKENS,
        vision=VisionParameters(),
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_state_row_bytes(
                    _DEFAULT_MAX_VIDEO_TOKENS, _DEFAULT_MAX_AUDIO_TOKENS, _DEFAULT_MAX_SPATIAL_PATCHES
                ),
                page_bytes=0,
                graph_bytes=5 << 30,
                vision_bytes=24 << 20,
                vision_slot_bytes=2 << 20,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
