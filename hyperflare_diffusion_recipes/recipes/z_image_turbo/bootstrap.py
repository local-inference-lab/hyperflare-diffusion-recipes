# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Z-Image-Turbo diffusion cores."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.nn as nn
from transformers import Qwen3Model

from hyperflare_diffusion_recipes.components.mxfp8 import quantize_diffusion_linears
from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    PackedZImageAttention,
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import (
    PATCH_SIZE,
    RECIPE,
    ZImageTurboParameters,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Z-Image-Turbo graph capture."""

    parameters: ZImageTurboParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, ZImageTurboParameters):
            raise TypeError("Z-Image-Turbo PreparationConfig requires ZImageTurboParameters")


def declare_z_image_turbo_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Z-Image-Turbo text encoder, transformer, and VAE decoder."""
    roots: dict[str, object] = {
        "text_encoder": encode_stage,
        "transformer": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "transformer.x_pad_token": "transformer",
        "transformer.cap_pad_token": "transformer",
        "transformer.all_x_embedder": "transformer",
        "transformer.all_final_layer": "transformer",
        "transformer.noise_refiner": "transformer",
        "transformer.context_refiner": "transformer",
        "transformer.t_embedder": "transformer",
        "transformer.cap_embedder": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers",))


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: ZImageTransformer2DModel,
    vae: AutoencoderKL,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "Tongyi-MAI/Z-Image-Turbo",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    vae_spatial_compression: int = 8,
) -> PreparedModel:
    """Capture Z-Image-Turbo CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = PATCH_SIZE * PATCH_SIZE * int(transformer.in_channels)
    input_vocabulary = int(text_encoder.config.vocab_size)

    encode_stage = ZImageTurboTextEncoder(text_encoder)
    groups = (transformer.layers, transformer.noise_refiner, transformer.context_refiner)
    workspace = quantize_diffusion_linears(
        params, encode_stage, *groups, device=torch.device("cuda", config.device), core_storage=core_storage,
    )
    if params.quantization == "mxfp8":
        for group in groups:
            for block in group:
                if hasattr(block.attention, "to_qkv"):
                    block.attention.set_processor(PackedZImageAttention())
    text_embed_dim = encode_stage.hidden_size

    def build_denoiser(patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]) -> ZImageTurboDenoiser:
        del patch_tokens
        return ZImageTurboDenoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            text_seq_len=max_text_tokens,
            resolutions=group_resolutions,
            num_steps=params.steps,
            shift=params.shift,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> ZImageTurboDecoder:
        return ZImageTurboDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            squeeze_batch=False,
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
        default_steps=params.steps,
        min_steps=1,
        max_steps=params.steps,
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
        workspace=workspace,
        weight_formats=(params.quantization, params.text_format),
        rebuild_weights=declare_z_image_turbo_weights(encode_stage, transformer, vae),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load Z-Image-Turbo from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    snapshot_path = Path(snapshot)
    text_encoder = Qwen3Model.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    transformer = ZImageTransformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=config.dtype
    )
    vae = AutoencoderKL.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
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
        model_id="Tongyi-MAI/Z-Image-Turbo",
        core_storage=core_storage,
    )
