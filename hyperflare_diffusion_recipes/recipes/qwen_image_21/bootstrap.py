# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for Qwen-Image-2.1 diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.contract import core_parameter
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
import torch
import torch.distributed as dist
import torch.nn as nn

from hyperflare_diffusion_recipes.components.cfg_parallel import PredictionGather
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
    unconditional_prompt_ids,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_21.recipe import (
    QWEN_IMAGE_21_CHAT_TEMPLATE,
    RECIPE,
    QwenImage21Parameters,
)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Qwen-Image-2.1 graph capture."""

    parameters: QwenImage21Parameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16
    revision: str = RECIPE.checkpoints[1].revision

    @property
    def devices(self) -> tuple[int, ...]:
        return (0, 1) if self.parameters.guidance.cfg_parallel else (self.device,)

    def rank_device(self, rank: int, group, storage) -> int:
        world = len(self.devices)
        if type(rank) is not int or not 0 <= rank < world:
            raise ValueError("Qwen-Image-2.1 rank outside the local GPU group")
        if (group is None) != (world == 1) or (
            group is not None and (dist.get_rank(group), dist.get_world_size(group)) != (rank, world)
        ):
            raise ValueError("Qwen-Image-2.1 control group does not match CFG placement")
        device = self.devices[rank]
        if storage is not None and (storage.rank, storage.world, storage.device) != (rank, world, device):
            raise ValueError("Qwen-Image-2.1 CoreStorage does not match rank placement")
        return device

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, QwenImage21Parameters):
            raise TypeError("Qwen-Image-2.1 PreparationConfig requires QwenImage21Parameters")
        if self.parameters.tensor_parallel not in (None, len(self.devices)):
            raise ValueError("tensor parallel size does not match CFG placement")
        if self.parameters.guidance.cfg_parallel and self.dtype != torch.bfloat16:
            raise ValueError("CFG prediction exchange requires BF16")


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
    exchange: PredictionGather | None = None,
    text_buckets: tuple[int, ...] | None = None,
    sample_sigmas: Sequence[float] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
    drop_idx: int | None = None,
    chat_template_override: str | None = QWEN_IMAGE_21_CHAT_TEMPLATE,
) -> PreparedModel:
    """Capture Qwen-Image-2.1 CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    spatial_compression = int(vae.spatial_compression_ratio)
    patch_size = int(transformer.config.patch_size)
    if patch_size != 1:
        raise ValueError(f"Qwen-Image-2.1 expects patch_size=1, got {patch_size}")
    patch_stride = spatial_compression * patch_size
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = int(transformer.config.in_channels) * patch_size * patch_size
    if params.guidance.cfg_parallel != (exchange is not None):
        raise ValueError("CFG placement and prediction exchange must agree")

    lm = getattr(getattr(text_encoder, "model", text_encoder), "language_model", None)
    if lm is None:
        raise TypeError(
            "expected Qwen3VLForConditionalGeneration or Qwen3VLModel with `language_model`"
        )
    input_vocabulary = int(lm.config.vocab_size)

    resolved_drop_idx = compute_drop_idx(tokenizer_dir) if drop_idx is None else int(drop_idx)
    fixed_prompt_ids = None
    denoise_parameters = ()
    if exchange is not None:
        if exchange.rank == 1:
            fixed_prompt_ids = unconditional_prompt_ids(
                tokenizer_dir, drop_idx=resolved_drop_idx, max_tokens=max_text_tokens
            )
        denoise_parameters = (core_parameter("true_cfg_scale", default=1.0, minimum=1.0, maximum=10.0),)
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
            gather_predictions=exchange,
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
        min_steps=params.steps,
        max_steps=params.steps,
        encode_module=encode_stage,
        denoise_builder=build_denoiser,
        exchange=exchange,
        fixed_prompt_ids=fixed_prompt_ids,
        denoise_parameters=denoise_parameters,
        decode_builder=build_decoder,
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=resolved_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        headroom_bytes=config.headroom_bytes,
        extra_resources=(transformer,),
        prompt_shape=prompt_shape,
        rebuild_weights=declare_qwen_image_21_weights(encode_stage, transformer, vae),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int = 0,
    group=None,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "Qwen/Qwen-Image-2.1-Turbo",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load Qwen-Image-2.1 from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from dataclasses import replace

    from transformers import Qwen3VLForConditionalGeneration

    config = replace(config, device=config.rank_device(rank, group, core_storage))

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

    with ExitStack() as scopes, ExitStack() as transport:
        exchange = None
        if group is not None:
            from b12x.preparation import autotune_effort
            from ignition.preparation.graphs import capture_capabilities

            torch.cuda.set_device(config.device)
            scopes.enter_context(autotune_effort(config.autotune_effort))
            scopes.enter_context(capture_capabilities(((12, 0),)))
            stride = int(vae.spatial_compression_ratio)
            exchange = PredictionGather(
                config, group, core_storage, transport,
                sizes={r.area // stride**2 for r in config.parameters.resolutions.parsed()},
                patch_dim=int(transformer.config.in_channels),
            )
        prepared = prepare_from_modules(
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
            exchange=exchange,
        )
        # PreparedModel closes the session and transport after graph drain, before CoreStorage.
        transport.pop_all()
        return prepared
