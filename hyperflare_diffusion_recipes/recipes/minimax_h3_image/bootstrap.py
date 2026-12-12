# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for MiniMax-H3-Image diffusion cores."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import (
    AutoencoderKLMiniMaxH3Image,
)
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import (
    WeightDeclaration,
    declare_weights,
    declared_views,
)
from torch import nn

from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDecoder,
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
    shard_transformer,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    RECIPE,
    TEXT_ENCODER_LAYER,
    TP_SIZES,
    MiniMaxH3ImageParameters,
)

from .collectives import DenoiseReductions


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for MiniMax-H3-Image graph capture."""

    parameters: MiniMaxH3ImageParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16
    text_encoder_layer: int = TEXT_ENCODER_LAYER
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    revision: str = RECIPE.checkpoints[0].revision

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MiniMaxH3ImageParameters):
            raise TypeError("MiniMax-H3-Image PreparationConfig requires MiniMaxH3ImageParameters")
        validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        devices = self.placements
        if not isinstance(devices, tuple) or len(devices) not in TP_SIZES:
            raise ValueError("MiniMax-H3-Image requires 1, 2 or 4 ranks")
        if self.parameters.tensor_parallel not in (None, len(devices)):
            raise ValueError("MiniMax-H3-Image tensor parallel size does not match device count")
        if any(type(d) is not int or d < 0 for d in devices):
            raise ValueError("MiniMax-H3-Image requires nonnegative CUDA device ordinals")
        if self.hosts is None:
            if len(set(devices)) != len(devices):
                raise ValueError("local ranks require distinct CUDA devices")
        elif len(devices) == 1 or len(self.hosts) != len(devices) or len(set(self.hosts)) != len(devices):
            raise ValueError("multi-host preparation requires one rank per distinct host")
        if len(devices) > 1 and self.dtype != torch.bfloat16:
            raise ValueError("MiniMax-H3-Image tensor parallel reductions require BF16")

    @property
    def placements(self) -> tuple[int, ...]:
        return (self.device,) if self.devices is None else self.devices

    def rank_device(self, rank: int, group, core_storage) -> int:
        world = len(self.placements)
        if type(rank) is not int or not 0 <= rank < world:
            raise ValueError(f"rank {rank} is outside a group of size {world}")
        if (group is None) != (world == 1):
            raise ValueError("a control group is required exactly for multi-rank preparation")
        if group is not None and (dist.get_rank(group), dist.get_world_size(group)) != (rank, world):
            raise ValueError("control group rank or size does not match MiniMax-H3-Image placement")
        device = self.placements[rank]
        if core_storage is not None and (core_storage.rank, core_storage.world, core_storage.device) != (rank, world, device):
            raise ValueError("CoreStorage does not match MiniMax-H3-Image rank placement")
        return device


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
        seen_heads = set()
        for patch_tokens, denoiser in sorted(denoise_modules.items()):
            if id(denoiser.pdd_weights) in seen_heads:
                continue
            seen_heads.add(id(denoiser.pdd_weights))
            key = f"denoiser_p{patch_tokens}"
            roots[key] = denoiser
            components[f"{key}.pdd_weights"] = "pdd_heads"
            components[f"{key}.pdd_biases"] = "pdd_heads"
    else:
        components["dit.pdd_proj_out"] = "pdd_heads"
    return declare_weights(roots, components=components, layers=("layers", "transformer_blocks"))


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
    rank: int = 0,
    group=None,
    snapshot: Path | None = None,
) -> PreparedModel:
    """Partition the DiT before materializing checkpoint or preloaded modules on this rank."""
    device = config.rank_device(rank, group, core_storage)
    world = len(config.placements)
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

    encode_stage = MiniMaxH3ImageTextEncoder(text_encoder, output_layer=config.text_encoder_layer)
    text_embed_dim = encode_stage.hidden_size
    reductions = None if world == 1 else DenoiseReductions(transformer, resolutions, max_text_tokens)
    shard_transformer(
        transformer, rank=rank, world_size=world,
        all_reduce=None if reductions is None else reductions.all_reduce,
    )
    pdd_heads = None
    torch_device = torch.device("cuda", device)
    if reductions is not None:
        torch.cuda.set_device(torch_device)
    if snapshot is not None:
        from .weights import load_rank_weights

        pdd_heads = load_rank_weights(snapshot, encode_stage, transformer, vae, torch_device, config.dtype)

    def build_denoiser(patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]) -> MiniMaxH3ImageDenoiser:
        del patch_tokens
        return MiniMaxH3ImageDenoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            text_seq_len=max_text_tokens,
            resolutions=group_resolutions,
            spatial_compression_ratio=spatial_compression,
            pdd_heads=pdd_heads,
        )

    def build_decoder(spec: DiffusionResolutionSpec) -> MiniMaxH3ImageDecoder:
        return MiniMaxH3ImageDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            squeeze_batch=False,
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir, prompt_encoder=params.prompt_encoder
    )

    capture = (
        nullcontext() if reductions is None
        else reductions.capture(config, group, torch_device, core_storage)
    )
    with capture:
        prepared = prepare_diffusion_model(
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
            device=device,
            prompt_dtype=config.dtype,
            text_buckets=text_buckets,
            core_storage=core_storage,
            retain_graphs=config.retain_graphs,
            headroom_bytes=config.headroom_bytes,
            extra_resources=(transformer, vae),
            rebuild_weights=lambda _enc, denoise_mods, _dec: declare_minimax_h3_image_weights(
                encode_stage, transformer, vae, denoise_modules=denoise_mods,
            ),
        )
    if reductions is not None:
        reductions.attach(prepared)
    prepared.memory_report.update(
        rank=rank, world_size=world,
        weights_bytes=sum(tensor.nbytes for _, _, tensor, _, _ in declared_views(prepared.rebuild_weights)),
    )
    return prepared


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    rank: int = 0,
    group=None,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load MiniMax-H3-Image and capture the three diffusion stages on one rank."""
    del progress
    config.rank_device(rank, group, core_storage)
    snapshot_path = Path(snapshot)
    if group is None:
        from transformers import Qwen3VLForConditionalGeneration

        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot_path, subfolder="text_encoder", torch_dtype=config.dtype
        )
        transformer = MiniMaxH3ImageTransformer2DModel.from_pretrained(
            snapshot_path, subfolder="transformer_diffusers", torch_dtype=config.dtype
        )
        vae = AutoencoderKLMiniMaxH3Image.from_pretrained(
            snapshot_path, subfolder="vae_diffusers", torch_dtype=config.dtype
        )
    else:
        from .weights import checkpoint_modules

        text_encoder, transformer, vae = checkpoint_modules(snapshot_path)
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
        rank=rank,
        group=group,
        snapshot=snapshot_path if group is not None else None,
    )
