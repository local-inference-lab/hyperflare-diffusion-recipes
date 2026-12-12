# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Qwen-Image-2.1 diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.parameters import diffusion_text_buckets
from hyperflare_diffusion_recipes.recipes.qwen_image_21.model import (
    QwenImage21Decoder,
    QwenImage21Denoiser,
    QwenImage21PrefixEncoder,
    compute_drop_idx,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    QUANTIZATION_CHOICES,
    QWEN_IMAGE_21_CHAT_TEMPLATE,
    RECIPE,
    QwenImage21Parameters,
)

_QWEN_IMAGE_21_QUANTIZED_LEAF_SUFFIXES: tuple[str, ...] = (
    ".attn.to_q",
    ".attn.to_k",
    ".attn.to_v",
    ".attn.to_out.0",
    ".img_mlp.proj",
    ".img_mlp.out",
    ".img_mlp.gate_layer",
)


def is_qwen_image_21_quantized_linear_name(name: str) -> bool:
    """Return True for Qwen-Image-2.1 transformer block attention and SwiGLU linear projections."""
    return name.startswith("transformer_blocks.") and name.endswith(
        _QWEN_IMAGE_21_QUANTIZED_LEAF_SUFFIXES
    )


def _qwen_image_21_workspace_initial_bytes(transformer: nn.Module, *, max_tokens: int) -> int:
    """Size the shared MXFP8 scratch pool to avoid reallocation during Qwen-Image-2.1 graph capture."""
    default_dim = int(getattr(getattr(transformer, "config", None), "num_attention_heads", 32)) * int(
        getattr(getattr(transformer, "config", None), "attention_head_dim", 128)
    )
    max_k = max(
        (
            mod.in_features
            for name, mod in transformer.named_modules()
            if isinstance(mod, nn.Linear)
            and is_qwen_image_21_quantized_linear_name(name)
            and mod.in_features % 32 == 0
        ),
        default=default_dim,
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
    """Preparation settings for Qwen-Image-2.1 graph capture."""

    parameters: QwenImage21Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, QwenImage21Parameters):
            raise TypeError("Qwen-Image-2.1 PreparationConfig requires QwenImage21Parameters")


def declare_qwen_image_21_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Qwen-Image-2.1 text encoder, transformer, and VAE decoder."""
    # Name the transformer root `dit` rather than `transformer` so `declared_views`
    # does not also resolve `dit.*` through the `encode_stage.transformer` alias.
    roots: dict[str, object] = {
        "text_encoder": encode_stage,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.time_text_embed": "transformer",
        "dit.txt_in": "transformer",
        "dit.img_in": "transformer",
        "dit.modulation": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks"))


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: QwenImage21Transformer2DModel,
    vae: AutoencoderKLQwenImage21,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "Qwen/Qwen-Image-2.1-Turbo",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    sample_sigmas: Sequence[float] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
    drop_idx: int | None = None,
    chat_template_override: str | None = QWEN_IMAGE_21_CHAT_TEMPLATE,
) -> PreparedModel:
    """Capture Qwen-Image-2.1 CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    if params.quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"qwen-image-2.1 quantization must be one of {QUANTIZATION_CHOICES}, got {params.quantization!r}"
        )
    spatial_compression = int(vae.spatial_compression_ratio)
    patch_size = int(transformer.config.patch_size)
    if patch_size != 1:
        raise ValueError(f"Qwen-Image-2.1 expects patch_size=1, got {patch_size}")
    patch_stride = spatial_compression * patch_size
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = int(transformer.config.in_channels) * patch_size * patch_size

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    if lm is None:
        raise TypeError(
            "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
        )
    input_vocabulary = int(lm.config.vocab_size)

    resolved_drop_idx = compute_drop_idx(tokenizer_dir) if drop_idx is None else int(drop_idx)
    resolved_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_buckets or resolved_buckets[0] <= resolved_drop_idx:
        raise ValueError(
            f"smallest text bucket ({resolved_buckets[0] if resolved_buckets else None}) "
            f"must exceed drop_idx ({resolved_drop_idx})"
        )

    num_layers = len(transformer.transformer_blocks)
    num_heads = int(transformer.config.num_attention_heads)
    head_dim = int(transformer.config.attention_head_dim)
    prompt_shape = (max_text_tokens, num_layers, 2, num_heads, head_dim)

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
        max_rows = max(max(spec.patch_tokens for spec in resolutions), max_text_tokens)
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_qwen_image_21_workspace_initial_bytes(transformer, max_tokens=max_rows),
            core_storage=core_storage,
        )
        initial_ws_ptr = workspace_pool.buffer.untyped_storage().data_ptr()
        quantized_linears = quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=workspace_pool,
            predicate=lambda name, _mod: is_qwen_image_21_quantized_linear_name(name),
            core_storage=core_storage,
        )
        if quantized_linears == 0:
            raise ValueError(
                "quantization='mxfp8' matched zero 32-aligned Qwen-Image-2.1 transformer block linears"
            )

    encode_stage = QwenImage21PrefixEncoder(
        text_encoder,
        transformer,
        drop_idx=resolved_drop_idx,
        max_prefix_tokens=max_text_tokens,
    )
    text_embed_dim = encode_stage.hidden_size

    def build_denoiser(
        patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]
    ) -> QwenImage21Denoiser:
        del patch_tokens
        return QwenImage21Denoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            max_text_tokens=max_text_tokens,
            drop_idx=resolved_drop_idx,
            resolutions=group_resolutions,
            num_steps=params.steps,
            sample_sigmas=sample_sigmas,
            scheduler_config=scheduler_config,
            vae_spatial_compression=spatial_compression,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> QwenImage21Decoder:
        return QwenImage21Decoder(
            vae,
            width=spec.width,
            height=spec.height,
            squeeze_batch=False,
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template_override=chat_template_override,
    )

    extra_resources: tuple[Any, ...] = (
        (transformer,) if workspace_pool is None else (transformer, workspace_pool)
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
        min_steps=params.steps,
        max_steps=params.steps,
        encode_module=encode_stage,
        denoise_builder=build_denoiser,
        decode_builder=build_decoder,
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=resolved_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        identity=identity,
        headroom_bytes=config.headroom_bytes,
        extra_resources=extra_resources,
        prompt_shape=prompt_shape,
        zero_ranges_extra=zero_ranges_extra,
        rebuild_weights=declare_qwen_image_21_weights(encode_stage, transformer, vae),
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
    model_id: str = "Qwen/Qwen-Image-2.1-Turbo",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load Qwen-Image-2.1 from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from transformers import Qwen3VLForConditionalGeneration

    snapshot_path = Path(snapshot)
    sample_sigmas: tuple[float, ...] | None = None
    model_index_path = snapshot_path / "model_index.json"
    if model_index_path.is_file():
        model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
        raw_sigmas = model_index.get("sample_sigmas")
        if raw_sigmas is not None:
            sample_sigmas = tuple(float(s) for s in raw_sigmas)

    scheduler_config: dict[str, Any] | None = None
    scheduler_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if scheduler_cfg_path.is_file():
        scheduler_config = json.loads(scheduler_cfg_path.read_text(encoding="utf-8"))

    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=config.dtype
    )
    vae = AutoencoderKLQwenImage21.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
    )
    tokenizer_dir = snapshot_path / "processor"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        sample_sigmas=sample_sigmas,
        scheduler_config=scheduler_config,
    )
