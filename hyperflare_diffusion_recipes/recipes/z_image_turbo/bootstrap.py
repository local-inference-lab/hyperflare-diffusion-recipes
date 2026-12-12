# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Z-Image-Turbo diffusion cores."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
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

from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import (
    PATCH_SIZE,
    QUANTIZATION_CHOICES,
    RECIPE,
    SEQ_MULTI_OF,
    ZImageTurboParameters,
)

_Z_IMAGE_QUANTIZED_BLOCK_PREFIXES: tuple[str, ...] = (
    "layers.",
    "noise_refiner.",
    "context_refiner.",
)
_Z_IMAGE_QUANTIZED_LEAF_SUFFIXES: tuple[str, ...] = (
    ".attention.to_q",
    ".attention.to_k",
    ".attention.to_v",
    ".attention.to_out.0",
    ".feed_forward.w1",
    ".feed_forward.w2",
    ".feed_forward.w3",
)


def is_z_image_quantized_linear_name(name: str) -> bool:
    """Return True for Z-Image transformer block attention and SwiGLU linear projections."""
    return name.startswith(_Z_IMAGE_QUANTIZED_BLOCK_PREFIXES) and name.endswith(
        _Z_IMAGE_QUANTIZED_LEAF_SUFFIXES
    )


def _z_image_workspace_initial_bytes(transformer: nn.Module, *, max_tokens: int) -> int:
    """Size the shared MXFP8 scratch pool to avoid reallocation during Z-Image graph capture."""
    max_k = max(
        (
            mod.in_features
            for name, mod in transformer.named_modules()
            if isinstance(mod, nn.Linear)
            and is_z_image_quantized_linear_name(name)
            and mod.in_features % 32 == 0
        ),
        default=int(getattr(getattr(transformer, "config", None), "dim", 3840)),
    )
    if max_k >= 2048:
        return max(64 << 20, int(max_tokens) * max_k * 2)
    return max(4 << 20, int(max_tokens) * max_k * 4)


def _quantized_snapshot_identity(
    model_id: str,
    resolutions: tuple[DiffusionResolutionSpec, ...],
    steps: int,
    quantization: str,
) -> str:
    payload = (
        f"{model_id}:{steps}:quant={quantization}:"
        + ",".join(f"{r.width}x{r.height}:{r.patch_tokens}" for r in resolutions)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    if params.quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"z-image-turbo quantization must be one of {QUANTIZATION_CHOICES}, got {params.quantization!r}"
        )
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = PATCH_SIZE * PATCH_SIZE * int(transformer.in_channels)
    input_vocabulary = int(text_encoder.config.vocab_size)

    workspace_pool: Any = None
    initial_ws_ptr: int | None = None
    quantized_linears = 0
    if params.quantization == "mxfp8":
        from hyperflare_diffusion_recipes.components.mxfp8 import (
            MXFP8WorkspacePool,
            quantize_module_linears_to_mxfp8,
        )

        torch_device = torch.device("cuda", config.device)
        torch.cuda.set_device(torch_device)
        max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
        max_seq_tokens = max_patch_tokens + max_text_tokens + 2 * SEQ_MULTI_OF
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_z_image_workspace_initial_bytes(transformer, max_tokens=max_seq_tokens),
            core_storage=core_storage,
        )
        initial_ws_ptr = workspace_pool.buffer.untyped_storage().data_ptr()
        quantized_linears = quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=workspace_pool,
            predicate=lambda name, _mod: is_z_image_quantized_linear_name(name),
            core_storage=core_storage,
        )
        if quantized_linears == 0:
            raise ValueError(
                "quantization='mxfp8' matched zero 32-aligned Z-Image transformer block linears"
            )

    encode_stage = ZImageTurboTextEncoder(text_encoder)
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

    extra_resources: tuple[Any, ...] = (
        (transformer, vae) if workspace_pool is None else (transformer, vae, workspace_pool)
    )
    zero_ranges_extra: tuple[torch.Tensor, ...] = (
        () if workspace_pool is None else (workspace_pool.buffer,)
    )
    identity = (
        None
        if params.quantization == "bf16"
        else _quantized_snapshot_identity(model_id, resolutions, params.steps, params.quantization)
    )
    prepared = prepare_diffusion_model(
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
        identity=identity,
        headroom_bytes=config.headroom_bytes,
        extra_resources=extra_resources,
        zero_ranges_extra=zero_ranges_extra,
        rebuild_weights=declare_z_image_turbo_weights(encode_stage, transformer, vae),
    )
    if (
        workspace_pool is not None
        and initial_ws_ptr is not None
        and workspace_pool.buffer.untyped_storage().data_ptr() != initial_ws_ptr
    ):
        raise RuntimeError(
            "MXFP8 workspace buffer reallocated during warmup; increase initial workspace sizing "
            f"to at least {workspace_pool.nbytes} bytes so export_zero_ranges covers the active buffer"
        )
    prepared.memory_report["quantization"] = params.quantization
    if workspace_pool is not None:
        prepared.memory_report["mxfp8_workspace_bytes"] = workspace_pool.nbytes
        prepared.memory_report["mxfp8_quantized_linears"] = quantized_linears
    return prepared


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
