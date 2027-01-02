# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Anima / AniSee single-GPU diffusion recipe declaration.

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
    PROMPT_ENCODER_RAW_TEXT,
    DiffusionResolutionsParameters,
    estimate_diffusion_state_row_bytes,
)

ANIMA_BASE_REPOSITORY = "circlestone-labs/Anima-Base-v1.0-Diffusers"
ANIMA_BASE_REVISION = "073c3a9db359c31ad0e8aa268d15775473c2176c"

DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,1152x896,896x1152,1344x768,768x1344"
DEFAULT_STEPS = 28
MIN_STEPS = 1
MAX_STEPS = 60
DEFAULT_GUIDANCE_SCALE = 4.0
MIN_GUIDANCE_SCALE = 1.0
MAX_GUIDANCE_SCALE = 10.0
FLOW_SHIFT = 3.0

CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE: tuple[int, int, int] = (1, 2, 2)
LATENT_CHANNELS = 16
TEXT_CONDITIONER_DIM = 1024
MIN_COND_SEQ_LEN = 512
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 1024
TEXT_TOKEN_MULTIPLE = 64

# Safetensors bytes in circlestone-labs/Anima-Base-v1.0-Diffusers:
# text_encoder (1.19 GB) + text_conditioner (0.27 GB) + transformer (3.91 GB) + vae (0.25 GB) = ~5.62 GB.
_ANIMA_STORED_BYTES = 5_630_000_000
_ANIMA_DEVICE_BYTES = 5_600_000_000

_DEFAULT_MAX_PATCH_TOKENS = (1024 // CANVAS_MULTIPLE) * (1024 // CANVAS_MULTIPLE)
_PATCH_DIM = LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 64
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(MIN_COND_SEQ_LEN, TEXT_CONDITIONER_DIM),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, _PATCH_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("neg_prompt_embeds", (MIN_COND_SEQ_LEN, TEXT_CONDITIONER_DIM), "bfloat16"),
    ),
)

_COMFY_DIRECT_MAP: Mapping[str, str] = MappingProxyType(
    {
        "x_embedder.proj.1": "dit.patch_embed.proj",
        "t_embedder.1.linear_1": "dit.time_embed.t_embedder.linear_1",
        "t_embedder.1.linear_2": "dit.time_embed.t_embedder.linear_2",
        "t_embedding_norm": "dit.time_embed.norm",
        "final_layer.adaln_modulation.1": "dit.norm_out.linear_1",
        "final_layer.adaln_modulation.2": "dit.norm_out.linear_2",
        "final_layer.linear": "dit.proj_out",
    }
)
_COMFY_BLOCK_SUBKEY_MAP: Mapping[str, str] = MappingProxyType(
    {
        "adaln_modulation_self_attn.1": "norm1.linear_1",
        "adaln_modulation_self_attn.2": "norm1.linear_2",
        "adaln_modulation_cross_attn.1": "norm2.linear_1",
        "adaln_modulation_cross_attn.2": "norm2.linear_2",
        "adaln_modulation_mlp.1": "norm3.linear_1",
        "adaln_modulation_mlp.2": "norm3.linear_2",
        "self_attn.q_proj": "attn1.to_q",
        "self_attn.k_proj": "attn1.to_k",
        "self_attn.v_proj": "attn1.to_v",
        "self_attn.output_proj": "attn1.to_out.0",
        "self_attn.q_norm": "attn1.norm_q",
        "self_attn.k_norm": "attn1.norm_k",
        "cross_attn.q_proj": "attn2.to_q",
        "cross_attn.k_proj": "attn2.to_k",
        "cross_attn.v_proj": "attn2.to_v",
        "cross_attn.output_proj": "attn2.to_out.0",
        "cross_attn.q_norm": "attn2.norm_q",
        "cross_attn.k_norm": "attn2.norm_k",
        "mlp.layer1": "ff.net.0.proj",
        "mlp.layer2": "ff.net.2",
    }
)
_COMFY_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")
_KOHYA_BLOCK_RE = re.compile(r"^blocks_(\d+)_(.+)$")


def _normalize_kohya_subkey(subkey: str) -> str:
    replacements = (
        ("adaln_modulation_self_attn_", "adaln_modulation_self_attn."),
        ("adaln_modulation_cross_attn_", "adaln_modulation_cross_attn."),
        ("adaln_modulation_mlp_", "adaln_modulation_mlp."),
        ("self_attn_", "self_attn."),
        ("cross_attn_", "cross_attn."),
        ("mlp_", "mlp."),
    )
    for src, dst in replacements:
        if subkey.startswith(src):
            return dst + subkey[len(src) :]
    return subkey


def normalize_anima_adapter_key(key: str) -> str:
    """Map ComfyUI dotted or Kohya-flattened Anima/AniSee LoRA keys to Diffusers `dit.*` paths."""
    s = key
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer.", "dit."):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            break

    is_kohya = False
    for kohya in ("lora_unet_", "lora_transformer_", "lycoris_"):
        if s.startswith(kohya):
            s = s[len(kohya) :]
            is_kohya = True
            break

    direct = _COMFY_DIRECT_MAP.get(s)
    if direct is not None:
        return direct

    m = _KOHYA_BLOCK_RE.fullmatch(s) if is_kohya else _COMFY_BLOCK_RE.fullmatch(s)
    if m is not None:
        idx, sub = m.groups()
        if is_kohya:
            sub = _normalize_kohya_subkey(sub)
        mapped_sub = _COMFY_BLOCK_SUBKEY_MAP.get(sub)
        if mapped_sub is not None:
            return f"dit.transformer_blocks.{idx}.{mapped_sub}"

    if s.startswith("llm_adapter."):
        return f"text_conditioner.{s[len('llm_adapter.'):]}"

    return key


@dataclass(frozen=True)
class AnimaParameters(RecipeParameters):
    """Preparation parameters for single-GPU Anima / AniSee text-to-image serving."""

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
        help="default FlowMatch Euler denoising steps (default: 28; runtime range 1..=60)",
        status_label=lambda v: f"steps {v}",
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
        help="maximum prompt tokens encoded by Qwen3-0.6B and AnimaTextConditioner",
        status_label=lambda v: f"max text tokens {v}",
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
        help="default classifier-free guidance scale (default: 4.0; 1.0 disables unconditional blend)",
        status_label=lambda v: f"guidance {v}",
    )
    default_negative_prompt: str = param(
        "",
        flag="--default-negative-prompt",
        group="diffusion options",
        metavar="TEXT",
        value_type=str,
        manifest_key="default_negative_prompt",
        dict_key="default_negative_prompt",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="static negative prompt baked into the CFG unconditional conditioning buffer",
    )
    transformer_weights: str = param(
        "",
        flag="--transformer-weights",
        group="diffusion options",
        metavar="PATH",
        value_type=str,
        manifest_key="transformer_weights",
        dict_key="transformer_weights",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="optional ComfyUI single-file Anima/AniSee .safetensors checkpoint overriding transformer + text_conditioner",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_RAW_TEXT,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(f"anima steps must lie in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}")
        if not MIN_GUIDANCE_SCALE <= self.guidance_scale <= MAX_GUIDANCE_SCALE:
            raise UsageError(
                f"anima guidance_scale must lie in [{MIN_GUIDANCE_SCALE}, {MAX_GUIDANCE_SCALE}], "
                f"got {self.guidance_scale}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_RAW_TEXT:
            raise UsageError(
                f"anima requires prompt_encoder={PROMPT_ENCODER_RAW_TEXT!r}, got {self.prompt_encoder!r}"
            )

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        del context
        parsed = self.resolutions.parsed()
        max_patches = max(
            (res.width // CANVAS_MULTIPLE) * (res.height // CANVAS_MULTIPLE) for res in parsed
        )
        row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(MIN_COND_SEQ_LEN, TEXT_CONDITIONER_DIM),
            latent_shape=(max_patches, _PATCH_DIM),
            prompt_dtype="bfloat16",
            latent_dtype="float32",
            extra_regions=(
                ("neg_prompt_embeds", (MIN_COND_SEQ_LEN, TEXT_CONDITIONER_DIM), "bfloat16"),
            ),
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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for Anima / AniSee."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Anima preparation supports one local GPU (world_size == 1)")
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
    name="anima",
    served_model_name="Anima-Base-v1.0",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="anima-base",
            repository=ANIMA_BASE_REPOSITORY,
            revision=ANIMA_BASE_REVISION,
            architecture="AnimaModularPipeline",
            stored_bytes=_ANIMA_STORED_BYTES,
            device_bytes=_ANIMA_DEVICE_BYTES,
            served_model_name="Anima-Base-v1.0",
        ),
    ),
    context=DEFAULT_MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=AnimaParameters(
        max_concurrency=4,
        max_concurrency_limit=8,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=2 << 30,
            ),
        }
    ),
)
