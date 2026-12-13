# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for MiniMax-H3-Image diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    _snapshot_identity,
    prepare_diffusion_frontend_and_assets,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.components.preparation import (
    prepare_diffusion_model as capture_diffusion_model,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDecoder,
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    QUANTIZATION_CHOICES,
    RECIPE,
    TEXT_ENCODER_LAYER,
    MiniMaxH3ImageParameters,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for MiniMax-H3-Image graph capture."""

    parameters: MiniMaxH3ImageParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16
    text_encoder_layer: int = TEXT_ENCODER_LAYER

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MiniMaxH3ImageParameters):
            raise TypeError("MiniMax-H3-Image PreparationConfig requires MiniMaxH3ImageParameters")


def declare_minimax_h3_image_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    denoise_modules: Mapping[int, nn.Module] | None = None,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for MiniMax-H3-Image text encoder, transformer, PDD heads, and VAE decoder."""
    # Name the transformer root `dit` rather than `transformer` so `declared_views`
    # does not also resolve `dit.*` through each denoiser's `.transformer` alias.
    roots: dict[str, object] = {
        "text_encoder": encode_stage,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.proj_in": "transformer",
        "dit.context_embedder": "transformer",
        "dit.time_embedder": "transformer",
        "dit.token_refiner": "transformer",
        "dit.norm_out": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if denoise_modules:
        # Captured DENOISE graphs execute the stacked FP32 `pdd_weights` / `pdd_biases` buffers
        # on each denoiser rather than the unstacked `transformer.pdd_proj_out` modules.
        for patch_tokens, denoiser in sorted(denoise_modules.items()):
            key = f"denoiser_p{patch_tokens}"
            roots[key] = denoiser
            components[f"{key}.pdd_weights"] = "pdd_heads"
            components[f"{key}.pdd_biases"] = "pdd_heads"
    else:
        components["dit.pdd_proj_out"] = "pdd_heads"
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks"))


_BLOCK_PROJECTIONS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


def _projection_paths(transformer, text_tokens, packed_rows):
    """Yield the projection owner, path and flattened token counts used by the denoiser."""
    if not transformer.transformer_blocks:
        raise ValueError("MiniMax-H3-Image MXFP8 requires transformer blocks")
    for blocks, rows in (
        (transformer.token_refiner.refiner_blocks, (text_tokens,)),
        (transformer.transformer_blocks, packed_rows),
    ):
        for block in blocks:
            if block.attn.fused_projections:
                raise ValueError("MiniMax-H3-Image MXFP8 requires unfused attention")
            for path in _BLOCK_PROJECTIONS:
                yield block, path, rows
            if blocks is transformer.transformer_blocks:
                yield block, "adaln_proj.linear", (1,)


@torch.no_grad()
def _pack_projections(transformer, text_tokens, resolutions, device, core_storage):
    from hyperflare_diffusion_recipes.components.mxfp8 import (
        MXFP8Linear,
        MXFP8WorkspacePool,
    )

    rows = tuple(sorted({text_tokens + spec.patch_tokens for spec in resolutions}, reverse=True))
    paths = tuple(_projection_paths(transformer, text_tokens, rows))
    # A sharded linear can own a reduction. Replacing it would silently drop the collective.
    for block, path, _ in paths:
        linear = block.get_submodule(path)
        if (
            type(linear) is not nn.Linear
            or linear.weight.dtype != torch.bfloat16
            or linear.in_features % 128
            or linear.out_features % 128
        ):
            raise ValueError(f"MiniMax-H3-Image MXFP8 requires an unsharded 128-aligned BF16 linear at {path}")

    with torch.cuda.device(device):
        pool = MXFP8WorkspacePool(device, initial_bytes=256, core_storage=core_storage)
        for block, path, _ in paths:
            packed = MXFP8Linear.from_linear(block.get_submodule(path), workspace_pool=pool, core_storage=core_storage)
            block.set_submodule(path, packed)

        # Shared preparation captures one resolution at a time. Resolve every plan
        # before the first graph can retain a pointer into the growable workspace.
        elements = max(max(counts) * block.get_submodule(path).in_features for block, path, counts in paths)
        example = torch.zeros(elements, dtype=torch.bfloat16, device=device)
        for block, path, counts in paths:
            linear = block.get_submodule(path)
            for count in counts:
                linear(example[:count * linear.in_features].view(count, linear.in_features))
    return pool


def _prepare_projections(transformer, config, resolutions, core_storage):
    params = config.parameters
    if params.quantization == "bf16":
        return None
    if params.quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"MiniMax-H3-Image quantization must be one of {QUANTIZATION_CHOICES}")
    placements = getattr(config, "placements", (config.device,))
    if len(placements) != 1 or params.tensor_parallel not in (None, 1) or config.dtype != torch.bfloat16:
        raise ValueError("MiniMax-H3-Image MXFP8 requires one rank and BF16 weights")
    target = torch.device("cuda", placements[0])
    return _pack_projections(transformer, params.max_text_tokens, resolutions, target, core_storage)


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: MiniMaxH3ImageTransformer2DModel,
    vae: AutoencoderKLMiniMaxH3Image,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "MiniMaxAI/MiniMax-H3-Image",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
) -> PreparedModel:
    """Capture MiniMax-H3-Image CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    patch_size = tuple(transformer.config.patch_size)
    spatial_compression = int(vae.spatial_compression_ratio)
    patch_stride = spatial_compression * patch_size[2]
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = int(transformer.config.in_channels) * patch_size[0] * patch_size[1] * patch_size[2]

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    if lm is None:
        raise TypeError("expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`")
    input_vocabulary = int(lm.config.vocab_size)
    pool = _prepare_projections(transformer, config, resolutions, core_storage)

    encode_stage = MiniMaxH3ImageTextEncoder(text_encoder, output_layer=config.text_encoder_layer)
    text_embed_dim = encode_stage.hidden_size

    def build_denoiser(patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]) -> MiniMaxH3ImageDenoiser:
        del patch_tokens
        return MiniMaxH3ImageDenoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            text_seq_len=max_text_tokens,
            resolutions=group_resolutions,
            spatial_compression_ratio=spatial_compression,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> MiniMaxH3ImageDecoder:
        return MiniMaxH3ImageDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            squeeze_batch=False,
        )

    prepare_diffusion_model = capture_diffusion_model
    if pool is not None:
        from functools import partial

        prepare_diffusion_model = partial(
            capture_diffusion_model,
            identity=_snapshot_identity(f"{model_id}:mxfp8", resolutions, FIXED_PDD_STEPS),
            zero_ranges_extra=(pool.buffer,),
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir, prompt_encoder=params.prompt_encoder
    )

    return prepare_diffusion_model(
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        text_embed_dim=text_embed_dim,
        patch_dim=patch_dim,
        resolutions=resolutions,
        default_steps=FIXED_PDD_STEPS,
        min_steps=FIXED_PDD_STEPS,
        max_steps=FIXED_PDD_STEPS,
        encode_module=encode_stage,
        denoise_builder=build_denoiser,
        decode_builder=build_decoder,
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=text_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        headroom_bytes=config.headroom_bytes,
        extra_resources=(transformer, vae),
        rebuild_weights=lambda _enc, denoise_mods, _dec: declare_minimax_h3_image_weights(
            encode_stage,
            transformer,
            vae,
            denoise_modules=denoise_mods,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load MiniMax-H3-Image from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from transformers import Qwen3VLForConditionalGeneration

    snapshot_path = Path(snapshot)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot_path, subfolder="text_encoder", torch_dtype=config.dtype
    )
    transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer_diffusers", torch_dtype=config.dtype
    )
    vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
        snapshot_path, subfolder="vae_diffusers", torch_dtype=config.dtype
    )
    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=snapshot_path.name,
        core_storage=core_storage,
    )
