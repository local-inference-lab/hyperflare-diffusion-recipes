# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Krea 2 Turbo single-GPU text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import re
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

KREA2_TURBO_REPOSITORY = "krea/Krea-2-Turbo"
KREA2_TURBO_REVISION = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
KREA2_RAW_REPOSITORY = "krea/Krea-2-Raw"
KREA2_RAW_REVISION = "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603"

# Five aspect ratios sharing three patch-token denoise profiles (4096, 3840, 4032).
DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,1344x768,768x1344"
DEFAULT_STEPS = 8
MIN_STEPS = 1
MAX_STEPS = 50
DISTILLED_TIMESTEP_MU = 1.15
DEFAULT_GUIDANCE_SCALE = 1.0
MIN_GUIDANCE_SCALE = 1.0
MAX_GUIDANCE_SCALE = 10.0
DEFAULT_MAX_REF_IMAGES = 1
MAX_REF_IMAGES_LIMIT = 2
MAX_REF_TOKENS_PER_IMAGE = 1024
REF_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1280, 768),
    (768, 1280),
)
DEFAULT_QUANTIZATION = "bf16"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8")

CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
LATENT_CHANNELS = 16
PATCH_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE  # 64
HIDDEN_SIZE = 6144  # 48 attention heads * 128 head_dim.
TEXT_HIDDEN_DIM = 2560
TEXT_SELECT_LAYERS: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)

# Krea2Pipeline prepends a 34-token system/user header, middle-pads the prompt to
# `max_text_tokens - 5`, and appends the 5-token `<|im_end|>\n<|im_start|>assistant\n` suffix.
PROMPT_PREFIX_TOKENS = 34
PROMPT_SUFFIX_TOKENS = 5
PROMPT_INPUT_OVERHEAD = 32  # Covers 34 prefix tokens minus 5 suffix tokens (29 <= 32).
DEFAULT_MAX_TEXT_TOKENS = 512
MIN_TEXT_TOKENS = 64
MAX_TEXT_TOKENS = 1024
TEXT_TOKEN_MULTIPLE = 32

KREA2_PROMPT_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
KREA2_PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
# Inline Jinja template emitting the exact 34-token Krea 2 prefix plus the user prompt;
# Krea2TextEncoder appends the 5-token assistant suffix after middle-padding on device.
KREA2_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\\n<|im_start|>user\\n' -}}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' and message.content -%}{{- message.content -}}{%- endif -%}"
    "{%- endfor -%}"
)

KREA2_EDIT_CHAT_TEMPLATE = (
    "{{- '<|im_start|>system\\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\\n<|im_start|>user\\n' -}}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' and message.content -%}"
    "{%- if message.content is string -%}"
    "{{- message.content -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '<|vision_start|><|image_pad|><|vision_end|>' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

# Exact Diffusers component safetensors bytes in krea/Krea-2-Turbo (excluding root turbo.safetensors):
# text_encoder (8,875,715,136) + transformer shards (26,283,288,880) + vae (507,591,892).
_KREA2_TURBO_STORED_BYTES = 35_666_644_396
# Resident BF16 device weights after dropping Qwen3-VL vision tower, language_model.layers[35],
# language_model.norm, and AutoencoderKLQwenImage encoder/quant_conv (~31.7 GiB), and online
# MXFP8 device weights after quantizing DiT, text_fusion, and Qwen3-VL block linears (~17.1 GiB).
_KREA2_TURBO_DEVICE_BYTES = 34_100_000_000
_KREA2_TURBO_ONLINE_QUANTIZED_DEVICE_BYTES = MappingProxyType(
    {
        "mxfp8": 18_600_000_000,
    }
)

_DEFAULT_MAX_PATCH_TOKENS = (1024 // CANVAS_MULTIPLE) * (1024 // CANVAS_MULTIPLE)
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, HIDDEN_SIZE),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, PATCH_LATENT_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


def krea2_input_token_capacity(max_text_tokens: int) -> int:
    """Return the Helios prompt-token buffer extent covering prefix + user prompt."""
    return int(max_text_tokens) + PROMPT_INPUT_OVERHEAD


def krea2_text_buckets(max_text_tokens: int) -> tuple[int, ...]:
    """Return increasing prompt-input buckets strictly above `PROMPT_PREFIX_TOKENS`."""
    cap = krea2_input_token_capacity(max_text_tokens)
    candidates = [b for b in (128, 256, 512, 768) if b > PROMPT_PREFIX_TOKENS and b < cap]
    candidates.append(cap)
    return tuple(candidates)


_KREA2_NATIVE_DIRECT_MAP: Mapping[str, str] = MappingProxyType(
    {
        "first": "dit.img_in",
        "last.linear": "dit.final_layer.linear",
        "tmlp.0": "dit.time_embed.linear_1",
        "tmlp.2": "dit.time_embed.linear_2",
        "tproj.1": "dit.time_mod_proj",
        "txtfusion.projector": "dit.text_fusion.projector",
        "txtmlp.1": "dit.txt_in.linear_1",
        "txtmlp.3": "dit.txt_in.linear_2",
    }
)
_KREA2_NATIVE_ATTN_MAP: Mapping[str, str] = MappingProxyType(
    {
        "wq": "to_q",
        "wk": "to_k",
        "wv": "to_v",
        "wo": "to_out.0",
        "gate": "to_gate",
    }
)
_KREA2_NATIVE_BLOCK_RE = re.compile(
    r"(?:blocks\.(\d+)|txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+))"
    r"\.(attn|mlp)\.(wq|wk|wv|wo|gate|up|down)$"
)


def normalize_krea2_adapter_key(key: str) -> str:
    """Map Krea 2 native/ComfyUI dotted or Kohya-flattened module keys to Diffusers `dit.*` paths."""
    s = key
    for prefix in ("diffusion_model.", "model.diffusion_model.", "transformer.", "dit."):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break
    for kohya in ("lora_unet_", "lora_transformer_", "lycoris_"):
        if s.startswith(kohya):
            s = s[len(kohya) :]
            s = re.sub(r"^blocks_(\d+)_", r"blocks.\1.", s)
            s = re.sub(r"^txtfusion_(layerwise|refiner)_blocks_(\d+)_", r"txtfusion.\1_blocks.\2.", s)
            s = s.replace("txtfusion_projector", "txtfusion.projector")
            s = s.replace("last_linear", "last.linear")
            s = re.sub(r"^(tmlp|tproj|txtmlp)_(\d+)$", r"\1.\2", s)
            s = re.sub(r"\.(attn|mlp)_(wq|wk|wv|wo|gate|up|down)$", r".\1.\2", s)
            break

    mapped = _KREA2_NATIVE_DIRECT_MAP.get(s)
    if mapped is not None:
        return mapped

    match = _KREA2_NATIVE_BLOCK_RE.fullmatch(s)
    if match is None:
        return key
    block_idx, tf_kind, tf_idx, branch, proj = match.groups()
    prefix = (
        f"dit.transformer_blocks.{block_idx}"
        if block_idx is not None
        else f"dit.text_fusion.{tf_kind}.{tf_idx}"
    )
    if branch == "attn":
        return f"{prefix}.attn.{_KREA2_NATIVE_ATTN_MAP[proj]}"
    return f"{prefix}.ff.{proj}"


@dataclass(frozen=True)
class Krea2Parameters(RecipeParameters):
    """Preparation parameters for single-GPU Krea-2-Turbo text-to-image serving."""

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
        help="default rectified-flow Euler denoising step count (runtime accepts 1..=50; default: 8)",
        status_label=lambda v: f"default steps {v}",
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
        help="fixed post-fusion text conditioning length fed into the Krea 2 DiT (default: 512)",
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
        help="DiT, text-fusion, and Qwen3-VL block linear weight format: bf16 (default) or mxfp8",
        status_label=lambda v: f"quantization {v}",
    )
    guidance_scale: float = param(
        DEFAULT_GUIDANCE_SCALE,
        flag="--guidance-scale",
        group="diffusion options",
        metavar="SCALE",
        value_type=float,
        min_value=MIN_GUIDANCE_SCALE,
        max_value=MAX_GUIDANCE_SCALE,
        manifest_key="guidance_scale",
        dict_key="guidance_scale",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="default standard CFG scale (1.0 disables CFG blend; 3.0 typical for krea-2-raw edit)",
        status_label=lambda v: f"guidance {v}",
    )
    enable_edit: bool = param(
        False,
        flag="--enable-edit",
        group="diffusion options",
        manifest_key="enable_edit",
        dict_key="enable_edit",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="enable Qwen3-VL grounded VISION graph, in-context source latents, and runtime CFG",
        status_label=lambda v: "edit enabled" if v else "t2i only",
    )
    max_reference_images: int = param(
        DEFAULT_MAX_REF_IMAGES,
        flag="--max-reference-images",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=MAX_REF_IMAGES_LIMIT,
        manifest_key="max_reference_images",
        dict_key="max_reference_images",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum reference images when --enable-edit is set (1 or 2; default: 1)",
        status_label=lambda v: f"max refs {v}",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(
                f"krea-2-turbo steps must be in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"krea-2-turbo quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if not MIN_GUIDANCE_SCALE <= self.guidance_scale <= MAX_GUIDANCE_SCALE:
            raise UsageError(
                f"krea2 guidance_scale must be in [{MIN_GUIDANCE_SCALE}, {MAX_GUIDANCE_SCALE}], "
                f"got {self.guidance_scale}"
            )
        if not 1 <= self.max_reference_images <= MAX_REF_IMAGES_LIMIT:
            raise UsageError(
                f"krea2 max_reference_images must be in [1, {MAX_REF_IMAGES_LIMIT}], "
                f"got {self.max_reference_images}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"krea-2-turbo requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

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

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del context
        parsed = self.resolutions.parsed()
        max_patches = max(
            (res.width // CANVAS_MULTIPLE) * (res.height // CANVAS_MULTIPLE) for res in parsed
        )
        extra_regions: tuple[tuple[str, tuple[int, ...], str], ...] = ()
        if self.enable_edit:
            extra_regions = (
                ("uncond_prompt_embeds", (self.max_text_tokens, HIDDEN_SIZE), "bfloat16"),
                ("uncond_text_length", (1,), "int32"),
                (
                    "ref_latents",
                    (self.max_reference_images * MAX_REF_TOKENS_PER_IMAGE, PATCH_LATENT_DIM),
                    "bfloat16",
                ),
                ("ref_grids", (self.max_reference_images, 2), "int32"),
                ("ref_count", (1,), "int32"),
            )
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens, HIDDEN_SIZE),
            latent_shape=(max_patches, PATCH_LATENT_DIM),
            prompt_dtype="bfloat16",
            latent_dtype="float32",
            extra_regions=extra_regions,
        )
        return replace(costs, state_row_bytes=row_bytes)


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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for Krea-2-Turbo."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Krea-2-Turbo preparation supports one local GPU")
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
    name="krea2",
    served_model_name="Krea-2-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="krea-2-turbo",
            repository=KREA2_TURBO_REPOSITORY,
            revision=KREA2_TURBO_REVISION,
            architecture="Krea2Pipeline",
            stored_bytes=_KREA2_TURBO_STORED_BYTES,
            device_bytes=_KREA2_TURBO_DEVICE_BYTES,
            online_quantized_device_bytes=_KREA2_TURBO_ONLINE_QUANTIZED_DEVICE_BYTES,
            served_model_name="Krea-2-Turbo",
        ),
        Checkpoint(
            alias="krea-2-raw",
            repository=KREA2_RAW_REPOSITORY,
            revision=KREA2_RAW_REVISION,
            architecture="Krea2Pipeline",
            stored_bytes=_KREA2_TURBO_STORED_BYTES,
            device_bytes=_KREA2_TURBO_DEVICE_BYTES,
            online_quantized_device_bytes=_KREA2_TURBO_ONLINE_QUANTIZED_DEVICE_BYTES,
            served_model_name="Krea-2-Raw",
        ),
    ),
    context=krea2_input_token_capacity(MAX_TEXT_TOKENS),
    page_tokens=0,
    parameters=Krea2Parameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=krea2_input_token_capacity(DEFAULT_MAX_TEXT_TOKENS),
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=4 << 30,
            ),
        }
    ),
)
