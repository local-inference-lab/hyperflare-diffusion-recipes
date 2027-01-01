# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Krea-2-Turbo BF16 and MXFP8 diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.recipes.krea2.model import (
    Krea2Decoder,
    Krea2Denoiser,
    Krea2TextEncoder,
    extract_krea2_tokenizer_ids,
)
from hyperflare_diffusion_recipes.recipes.krea2.recipe import (
    DISTILLED_TIMESTEP_MU,
    KREA2_CHAT_TEMPLATE,
    KREA2_TURBO_REPOSITORY,
    MAX_STEPS,
    MIN_STEPS,
    PATCH_SIZE,
    PROMPT_PREFIX_TOKENS,
    QUANTIZATION_CHOICES,
    RECIPE,
    TEXT_SELECT_LAYERS,
    VAE_SPATIAL_COMPRESSION,
    Krea2Parameters,
    krea2_input_token_capacity,
    krea2_text_buckets,
)


def is_krea2_dit_quantized_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned `transformer_blocks.*` and `text_fusion` block projections."""
    return (
        module_name.startswith(
            (
                "transformer_blocks.",
                "text_fusion.layerwise_blocks.",
                "text_fusion.refiner_blocks.",
            )
        )
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def is_krea2_text_quantized_linear(module_name: str, linear: nn.Linear) -> bool:
    """Return True for 128-aligned Qwen3-VL `layers.*` projections."""
    return (
        module_name.startswith("layers.")
        and linear.in_features % 128 == 0
        and linear.out_features % 128 == 0
    )


def _materialize_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
) -> torch.Tensor:
    contiguous = src.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(contiguous.shape, dtype, device)
        dst.copy_(contiguous)
        return dst
    return contiguous.to(device=device)


def _move_module_persistent(
    module: nn.Module,
    *,
    device: torch.device,
    core_storage: Any,
) -> None:
    """Materialize every unquantized parameter and buffer of `module` onto `device`."""
    for sub in module.modules():
        if isinstance(sub, MXFP8Linear):
            continue
        for name, param in list(sub._parameters.items()):
            if param is None or param.device == device:
                continue
            dst = _materialize_tensor(param.data, device=device, dtype=param.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None or buf.device == device:
                continue
            sub._buffers[name] = _materialize_tensor(
                buf.data, device=device, dtype=buf.dtype, core_storage=core_storage
            )


def _warmup_mxfp8_linears(module: nn.Module, row_counts: Sequence[int], device: torch.device) -> None:
    """Compile and cache `b12x` blockscaled MXFP8 plans for every captured token count."""
    unique_rows = tuple(sorted({int(r) for r in row_counts if int(r) > 0}))
    with torch.no_grad():
        for sub in module.modules():
            if not isinstance(sub, MXFP8Linear):
                continue
            for rows in unique_rows:
                dummy = torch.zeros((rows, sub.in_features), dtype=torch.bfloat16, device=device)
                _ = sub(dummy)


def _krea2_workspace_initial_bytes(
    *,
    max_tokens: int,
    max_k: int,
) -> int:
    return max(128 << 20, int(max_tokens) * int(max_k) * 2) if max_k >= 1024 else max(8 << 20, int(max_tokens) * int(max_k) * 4)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Krea-2-Turbo BF16 and MXFP8 graph capture."""

    parameters: Krea2Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Krea2Parameters):
            raise TypeError("Krea-2-Turbo PreparationConfig requires Krea2Parameters")


def declare_krea2_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Krea-2-Turbo text encoder, DiT, and VAE decoder."""
    # Declare `text_encoder` directly on the truncated Qwen3-VL submodules (`embed_tokens` + `layers`)
    # so `encode_stage.text_fusion` / `encode_stage.txt_in` aliases do not duplicate `dit` paths.
    text_root = nn.Module()
    text_root.embed_tokens = encode_stage.embed_tokens
    text_root.layers = encode_stage.layers

    roots: dict[str, object] = {
        "text_encoder": text_root,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "dit.img_in": "transformer",
        "dit.time_embed": "transformer",
        "dit.time_mod_proj": "transformer",
        "dit.text_fusion": "transformer",
        "dit.txt_in": "transformer",
        "dit.final_layer": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks"))


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: Krea2Transformer2DModel,
    vae: AutoencoderKLQwenImage,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = KREA2_TURBO_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: Sequence[int] | None = None,
    select_layers: Sequence[int] = TEXT_SELECT_LAYERS,
    scheduler_config: Mapping[str, Any] | None = None,
    prefix_len: int = PROMPT_PREFIX_TOKENS,
    pad_token_id: int | None = None,
    suffix_token_ids: Sequence[int] | None = None,
    chat_template_override: str | None = KREA2_CHAT_TEMPLATE,
) -> PreparedModel:
    """Capture Krea-2-Turbo CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    if params.quantization not in QUANTIZATION_CHOICES:
        raise ValueError(
            f"unsupported quantization {params.quantization!r}; expected one of {QUANTIZATION_CHOICES}"
        )
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)
    patch_stride = VAE_SPATIAL_COMPRESSION * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    input_token_capacity = krea2_input_token_capacity(max_text_tokens)
    patch_dim = int(transformer.config.in_channels)

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    if lm is None:
        raise TypeError("expected Qwen3VLModel with `language_model`")
    input_vocabulary = int(lm.config.vocab_size)

    resolved_buckets = (
        krea2_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_buckets or resolved_buckets[0] <= prefix_len:
        raise ValueError(
            f"smallest text bucket ({resolved_buckets[0] if resolved_buckets else None}) "
            f"must exceed prefix_len ({prefix_len})"
        )
    if resolved_buckets[-1] > input_token_capacity:
        raise ValueError(
            f"largest text bucket ({resolved_buckets[-1]}) exceeds input_token_capacity ({input_token_capacity})"
        )

    detected_pad, detected_suffix = extract_krea2_tokenizer_ids(tokenizer_dir)
    resolved_pad = detected_pad if pad_token_id is None else int(pad_token_id)
    resolved_suffix = detected_suffix if suffix_token_ids is None else tuple(int(t) for t in suffix_token_ids)

    # Select cuDNN SDPA when running BF16/FP16 with cuDNN-aligned head dimensions (1.9x faster on SM120
    # with Krea 2's boolean text-padding key mask than PyTorch's default MemEfficient/Flash fallback).
    text_head_dim = int(transformer.config.text_hidden_dim) // int(transformer.config.text_num_attention_heads)
    dit_head_dim = int(transformer.config.attention_head_dim)
    if (
        config.dtype in (torch.bfloat16, torch.float16)
        and dit_head_dim % 8 == 0
        and text_head_dim % 8 == 0
        and hasattr(transformer, "set_attention_backend")
    ):
        transformer.set_attention_backend("_native_cudnn")

    encode_stage = Krea2TextEncoder(
        text_encoder,
        transformer,
        max_text_tokens=max_text_tokens,
        select_layers=select_layers,
        prefix_len=prefix_len,
        pad_token_id=resolved_pad,
        suffix_token_ids=resolved_suffix,
    )

    # Drop unused VAE encoder / quant_conv before moving active modules to device.
    if hasattr(vae, "encoder"):
        vae.encoder = None
    if hasattr(vae, "quant_conv"):
        vae.quant_conv = None
    gc.collect()

    workspace_pool: MXFP8WorkspacePool | None = None
    extra_resources: list[Any] = [transformer, vae]
    zero_ranges_extra: list[torch.Tensor] = []

    if params.quantization == "mxfp8":
        max_middle = max_text_tokens - len(resolved_suffix)
        max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
        max_dit_tokens = max_text_tokens + max_patch_tokens
        max_layerwise_tokens = len(select_layers) * max_text_tokens
        max_k = max(
            int(transformer.config.intermediate_size),
            int(transformer.hidden_size),
            int(lm.config.intermediate_size),
        )
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_krea2_workspace_initial_bytes(
                max_tokens=max(max_dit_tokens, max_layerwise_tokens),
                max_k=max_k,
            ),
            core_storage=core_storage,
        )
        quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=workspace_pool,
            predicate=is_krea2_dit_quantized_linear,
            core_storage=core_storage,
        )
        quantize_module_linears_to_mxfp8(
            encode_stage,
            workspace_pool=workspace_pool,
            predicate=is_krea2_text_quantized_linear,
            core_storage=core_storage,
        )
        gc.collect()
        _move_module_persistent(encode_stage, device=torch_device, core_storage=core_storage)
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
        _move_module_persistent(vae, device=torch_device, core_storage=core_storage)

        # Warm up every MXFP8 projection shape before graph capture so plans and workspace
        # capacity settle prior to numeric/zero-range registration.
        te_rows = [min(b, prefix_len + max_middle) + len(resolved_suffix) for b in resolved_buckets]
        compact_rows = [min(b, prefix_len + max_middle) - prefix_len + len(resolved_suffix) for b in resolved_buckets]
        layerwise_rows = [len(select_layers) * c for c in compact_rows]
        dit_rows = [max_text_tokens + spec.patch_tokens for spec in resolutions]
        _warmup_mxfp8_linears(encode_stage.layers, te_rows, torch_device)
        _warmup_mxfp8_linears(transformer.text_fusion.layerwise_blocks, layerwise_rows, torch_device)
        _warmup_mxfp8_linears(transformer.text_fusion.refiner_blocks, compact_rows, torch_device)
        _warmup_mxfp8_linears(transformer.transformer_blocks, dit_rows, torch_device)
        torch.cuda.synchronize(torch_device)
        extra_resources.append(workspace_pool)
        zero_ranges_extra.append(workspace_pool.buffer)

    def build_denoiser(
        patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]
    ) -> Krea2Denoiser:
        del patch_tokens
        return Krea2Denoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            max_text_tokens=max_text_tokens,
            resolutions=group_resolutions,
            default_steps=params.steps,
            max_steps=MAX_STEPS,
            mu=DISTILLED_TIMESTEP_MU,
            scheduler_config=scheduler_config,
            prefix_len=prefix_len,
            suffix_len=len(resolved_suffix),
            patch_size=PATCH_SIZE,
            vae_spatial_compression=VAE_SPATIAL_COMPRESSION,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> Krea2Decoder:
        return Krea2Decoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=VAE_SPATIAL_COMPRESSION,
            squeeze_batch=False,
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template_override=chat_template_override,
    )

    return prepare_diffusion_model(
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        max_text_tokens=input_token_capacity,
        text_embed_dim=int(transformer.hidden_size),
        patch_dim=patch_dim,
        resolutions=resolutions,
        default_steps=params.steps,
        min_steps=MIN_STEPS,
        max_steps=MAX_STEPS,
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
        headroom_bytes=config.headroom_bytes,
        extra_resources=tuple(extra_resources),
        prompt_shape=(max_text_tokens, int(transformer.hidden_size)),
        zero_ranges_extra=tuple(zero_ranges_extra),
        rebuild_weights=declare_krea2_weights(encode_stage, transformer, vae),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = KREA2_TURBO_REPOSITORY,
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load Krea-2-Turbo BF16 from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from transformers import Qwen3VLModel

    snapshot_path = Path(snapshot)
    select_layers: tuple[int, ...] = TEXT_SELECT_LAYERS
    model_index_path = snapshot_path / "model_index.json"
    if model_index_path.is_file():
        model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
        if model_index.get("is_distilled") is False:
            raise ValueError(
                "krea2 recipe requires a distilled Krea-2-Turbo checkpoint (`is_distilled=true`); "
                "non-distilled CFG checkpoints are not supported"
            )
        raw_layers = model_index.get("text_encoder_select_layers")
        if isinstance(raw_layers, list) and raw_layers:
            select_layers = tuple(int(i) for i in raw_layers)

    scheduler_config: dict[str, Any] | None = None
    scheduler_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if scheduler_cfg_path.is_file():
        scheduler_config = json.loads(scheduler_cfg_path.read_text(encoding="utf-8"))

    text_encoder = Qwen3VLModel.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    transformer = Krea2Transformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=config.dtype
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
    )

    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    # Release unused Qwen3-VL vision tower before GPU capture materializes weights.
    if hasattr(text_encoder, "visual"):
        text_encoder.visual = None
    gc.collect()

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        select_layers=select_layers,
        scheduler_config=scheduler_config,
    )
