# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cosmos3-Super multimodal omni (`text+image -> text+image`) recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.components.capacity import request_capacity
from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    STATE_ROW_ALIGNMENT,
    DiffusionResolutionsParameters,
    align_up,
)

DEFAULT_RESOLUTIONS = "1024x1024,1280x768,768x1280,768x768"
DEFAULT_STEPS = 35
MIN_STEPS = 1
MAX_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 6.0
MIN_GUIDANCE_SCALE = 1.0
MAX_GUIDANCE_SCALE = 12.0

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
LATENT_PATCH_SIZE = 2
LATENT_CHANNELS = 48
PATCH_LATENT_DIM = LATENT_CHANNELS * LATENT_PATCH_SIZE * LATENT_PATCH_SIZE
NUM_HIDDEN_LAYERS = 64
NUM_KV_HEADS = 8
HEAD_DIM = 128
HIDDEN_SIZE = 5120
PAGE_TOKENS = 64
DEFAULT_CONTEXT = 32768
DEFAULT_PREFILL_CHUNK = 512
DEFAULT_MAX_TEXT_TOKENS = 1280
MAX_TEXT_TOKENS = 2048
TEXT_TOKEN_MULTIPLE = 32
DEFAULT_QUANTIZATION = "mxfp8"
QUANTIZATION_CHOICES: tuple[str, ...] = ("mxfp8", "bf16")

VISION_PATCH_CAPACITIES: tuple[int, ...] = (256, 1024, 4096, 16384)
VISION_FEATURES_PER_REQUEST = 4096
VISION_PATCHES_PER_FEATURE = 4
VISION_MAX_IMAGES = 4
VISION_DEEPSTACK_LAYERS = 3
# One feature slot holds 4096 * (4 * 5120) BF16 elements = 160 MiB.
VISION_SLOT_BYTES = VISION_FEATURES_PER_REQUEST * (1 + VISION_DEEPSTACK_LAYERS) * HIDDEN_SIZE * 2
# Fixed vision upload buffers for up to 16384 Qwen patches (~97.25 MiB).
VISION_STAGING_BYTES = 98 << 20

SYSTEM_PROMPT_IMAGE = "You are a helpful assistant who will generate images from a give prompt."

# Exact safetensors bytes in nvidia/Cosmos3-Super (revision 73d5746645961a0ec9607123a003bd9c1f8a0282):
# transformer (128,039,634,416 B) + vae (1,409,400,600 B) + vision_encoder (1,190,568,352 B).
_COSMOS3_SUPER_STORED_BYTES = 130_639_603_368

# Single-GPU omni MXFP8 resident footprint:
# 64 layers MXFP8 understanding + generation linears (~59.94 GiB) + BF16 embed_tokens (~1.45 GiB)
# + BF16 lm_head (~1.45 GiB) + norms/heads (~12 MiB) + BF16 Wan VAE decoder (~1.03 GiB)
# + BF16 Qwen3-VL vision encoder (~1.11 GiB) + fixed 3-row CFG diffusion_state_pool (~1.88 GiB at 1280 text tokens)
# + MXFP8 workspace (~100 MiB). Vision feature slots and staging are accounted on RankCosts.
_COSMOS3_SUPER_DEVICE_BYTES = 72_250_000_000

# Understanding-pathway weights read per text decode token:
# 64 layers MXFP8 understanding attention/MLP (~29.97 GiB) + BF16 lm_head (~1.45 GiB) + norms (~1 MiB).
_COSMOS3_SUPER_DECODE_WEIGHT_BYTES = 33_740_000_000


def _estimate_text_page_bytes(
    *,
    num_layers: int = NUM_HIDDEN_LAYERS,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    page_tokens: int = PAGE_TOKENS,
    dtype_bytes: int = 2,
) -> int:
    return num_layers * 2 * page_tokens * num_kv_heads * head_dim * dtype_bytes


def _estimate_text_state_row_bytes(
    *,
    num_layers: int = NUM_HIDDEN_LAYERS,
    hidden_size: int = HIDDEN_SIZE,
    num_kv_heads: int = NUM_KV_HEADS,
    head_dim: int = HEAD_DIM,
    page_tokens: int = PAGE_TOKENS,
    kv_dtype_bytes: int = 2,
) -> int:
    plane_bytes = page_tokens * num_kv_heads * head_dim * kv_dtype_bytes
    offset = 0
    for _ in range(num_layers * 2):
        offset = align_up(offset, STATE_ROW_ALIGNMENT) + plane_bytes
    offset = align_up(offset, STATE_ROW_ALIGNMENT) + hidden_size * 2  # last_hidden (BF16).
    offset = align_up(offset, STATE_ROW_ALIGNMENT) + 8  # consumed_tokens (int64).
    offset = align_up(offset, STATE_ROW_ALIGNMENT) + 8  # rope_delta (int64).
    return align_up(offset, STATE_ROW_ALIGNMENT)


_DEFAULT_PAGE_BYTES = _estimate_text_page_bytes()
_DEFAULT_TEXT_STATE_ROW_BYTES = _estimate_text_state_row_bytes()


@dataclass(frozen=True)
class CFGParallelParameters(ParameterGroup):
    """Split generation passes while replicating the omni model on both ranks."""

    cfg_parallel: bool = param(
        False,
        flag="--cfg-parallel",
        group="diffusion options",
        scope=ParameterScope.DEPLOYMENT,
        help="run conditional and unconditional predictions on two local SM120 GPUs",
    )

    @property
    def ranks(self) -> int:
        return 2 if self.cfg_parallel else 1

    def filter_world_sizes(self, world_sizes, context):
        return tuple(size for size in world_sizes if size == self.ranks)

    def validate(self, context: ParameterContext) -> None:
        if type(self.cfg_parallel) is not bool:
            raise UsageError("cfg_parallel must be a boolean")
        if context.world_size is not None and context.world_size != self.ranks:
            raise UsageError("Cosmos3-Super requires one GPU by default or two with --cfg-parallel")
        if self.cfg_parallel and context.world_size is not None and any(g.capability != (12, 0) for g in context.gpus):
            raise UsageError("--cfg-parallel requires two SM120 GPUs")

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        # Undo the planner's division before applying any per-replica quantization savings.
        if self.cfg_parallel and context.root.quantization == "bf16":
            return _COSMOS3_SUPER_STORED_BYTES
        return weights_bytes * (context.world_size or 1)

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if not self.cfg_parallel:
            return costs
        params = context.root
        slots = request_capacity(params.max_concurrency) + 1
        # Two BF16 KV prefixes per diffusion row, including the null row. The MXFP8
        # estimate already includes three default rows. BF16 storage covers weights only.
        prefix_bytes = 2 * 2 * NUM_HIDDEN_LAYERS * NUM_KV_HEADS * HEAD_DIM * 2
        included = 0 if params.quantization == "bf16" else 3 * DEFAULT_MAX_TEXT_TOKENS
        extra = max(0, slots * params.max_text_tokens - included) * prefix_bytes
        patches = max(r.area for r in params.resolutions.parsed()) // CANVAS_MULTIPLE**2
        # Four FP32 solver planes per row, plus IPC staging, signals and the gathered pair.
        extra += slots * patches * PATCH_LATENT_DIM * 4 * 4 + (8 << 20)
        return replace(costs, graph_bytes=costs.graph_bytes + extra)

    def manifest_parameters(self, context: ParameterContext):
        return super().manifest_parameters(context) if self.cfg_parallel else []


@dataclass(frozen=True)
class Cosmos3SuperParameters(RecipeParameters):
    """Preparation parameters for Cosmos3-Super multimodal omni serving."""

    guidance: CFGParallelParameters = CFGParallelParameters()

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=1536,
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
        help="default UniPC-BH2 denoising step count for image generation (runtime accepts 1..=50)",
        status_label=lambda v: f"default steps {v}",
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
        help="maximum spliced prompt tokens cached in each conditional/unconditional diffusion KV prefix",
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
        help="transformer layer linear weight format: mxfp8 (default) or bf16",
        status_label=lambda v: f"quantization {v}",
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
        if self.multi_host or self.roce_ring or self.roce_chain:
            raise UsageError("Cosmos3-Super requires local GPUs")
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(
                f"cosmos3-super steps must be in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"cosmos3-super quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"cosmos3-super requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )
        if self.prefill_chunk < PAGE_TOKENS or self.prefill_chunk % PAGE_TOKENS != 0:
            raise UsageError(
                f"cosmos3-super prefill_chunk must be a positive multiple of {PAGE_TOKENS}, got {self.prefill_chunk}"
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
    """Prepare captured vision, autoregressive text, and CFG diffusion graphs for Cosmos3-Super."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if ranks is not None or plan.world_size != plan.parameters.guidance.ranks:
        raise ValueError("Cosmos3-Super local GPU count does not match CFG placement")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    if plan.world_size == 2:
        from ignition.preparation.rank_group import prepare_group

        config = replace(config, preparation_capabilities=((12, 0),))
        return prepare_group(snapshot, config, prepare_model, progress=progress, core_storage=core_storage)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report the full paged cache and remaining memory on each replica."""
    report = prepared.memory_report
    return tuple(RankUsage(r["pages"], r["free_device_bytes"]) for r in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="cosmos3_super",
    served_model_name="Cosmos3-Super",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    ),
    checkpoints=(
        Checkpoint(
            alias="cosmos3-super",
            repository="nvidia/Cosmos3-Super",
            revision="73d5746645961a0ec9607123a003bd9c1f8a0282",
            architecture="Cosmos3OmniTransformer",
            stored_bytes=_COSMOS3_SUPER_STORED_BYTES,
            device_bytes=_COSMOS3_SUPER_DEVICE_BYTES,
            decode_weight_bytes=_COSMOS3_SUPER_DECODE_WEIGHT_BYTES,
        ),
    ),
    context=DEFAULT_CONTEXT,
    page_tokens=PAGE_TOKENS,
    parameters=Cosmos3SuperParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=DEFAULT_PREFILL_CHUNK,
        vision=VisionParameters(),
    ),
    ranks=MappingProxyType(
        dict.fromkeys(
            (1, 2),
            RankCosts(
                state_row_bytes=_DEFAULT_TEXT_STATE_ROW_BYTES,
                page_bytes=_DEFAULT_PAGE_BYTES,
                graph_bytes=4 << 30,
                vision_bytes=VISION_STAGING_BYTES,
                vision_slot_bytes=VISION_SLOT_BYTES,
            ),
        )
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
