# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load only the MiniMax-H3-Image tensors executed by one diffusion rank."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import (
    AutoencoderKLMiniMaxH3Image,
)
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import (
    MiniMaxH3ImageRotaryPosEmbed as DecoderRotaryEmbedding,
)
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageRotaryPosEmbed,
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.preparation import checkpoint
from ignition.preparation.checkpoint_source import source_for
from ignition.preparation.persistent import persistent_empty
from torch import nn

from .model import MiniMaxH3ImageTextEncoder, ParallelLinear


def checkpoint_modules(snapshot: Path):
    """Construct parameter shapes without materializing the unpartitioned checkpoint."""
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextRotaryEmbedding,
    )

    text_config = Qwen3VLConfig.from_pretrained(snapshot / "text_encoder")
    dit_config = MiniMaxH3ImageTransformer2DModel.load_config(snapshot / "transformer_diffusers")
    vae_config = AutoencoderKLMiniMaxH3Image.load_config(snapshot / "vae_diffusers")
    with torch.device("meta"):
        text = Qwen3VLForConditionalGeneration(text_config)
        dit = MiniMaxH3ImageTransformer2DModel.from_config(dit_config)
        vae = AutoencoderKLMiniMaxH3Image.from_config(vae_config)
    vae.encoder = vae.quant_conv = None
    # Non-persistent frequency tables are not in the safetensors shards.
    text.model.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(text_config.text_config)
    dit.rope = MiniMaxH3ImageRotaryPosEmbed(dit.config.rope_freq_dim, dit.config.rope_theta)
    vae.decoder.rope = DecoderRotaryEmbedding(
        int(vae.config.decoder_attention_head_dim * vae.config.decoder_rope_dim_ratio),
        theta=vae.config.decoder_rope_theta, num_axes=2,
    )
    return text, dit, vae


def _diffusers_manifest(directory: Path) -> checkpoint.IndexedCheckpoint:
    # Diffusers uses a different basename from Transformers, with the same
    # safetensors header and index format, including on metadata-only peers.
    filename = "diffusion_pytorch_model.safetensors"
    index = directory / f"{filename}.index.json"
    if index.is_file():
        return checkpoint._inspect_indexed_checkpoint(directory, checkpoint._parse_json(index.read_bytes(), index.name))
    shard, tensors = checkpoint._read_header(directory / filename, filename)
    return checkpoint.IndexedCheckpoint(directory, tensors, (shard,))


def _load_component(module, manifest, device, dtype, *, prefix="", stacked=None):
    from b12x.loader import DirectWeightSession
    from ignition.preparation.remote_weights import RemoteWeightSession

    source = source_for(manifest.snapshot)
    reader = (
        DirectWeightSession(device=device.index, read_mode="bounce") if source is None
        else RemoteWeightSession(source, manifest, device=device.index)
    )
    with reader:
        tensors = dict(reader.weights(manifest.shard_paths, prefixes=(prefix,)))
        load_parameters(module, tensors, device, dtype, reader, prefix=prefix, stacked=stacked)


def load_parameters(module, tensors, device, dtype, copy, *, prefix="", stacked=None):
    """Route checkpoint views into persistent destinations, preserving FP32 islands."""
    keep_fp32 = getattr(module, "_keep_in_fp32_modules", ())
    for name, parameter in module.named_parameters():
        key = prefix + name
        if key not in tensors:
            raise ValueError(f"missing MiniMax-H3-Image checkpoint parameter {key}")
        source = tensors[key]
        path, _, field = name.rpartition(".")
        owner = module.get_submodule(path)
        if source.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported MiniMax-H3-Image checkpoint dtype {source.dtype} for {key}")
        if isinstance(owner, ParallelLinear):
            source = owner.local_view(field, source)
        if source.shape != parameter.shape and not (isinstance(owner, ParallelLinear) and owner.packed):
            raise ValueError(f"shape mismatch for {key}: {tuple(source.shape)} does not match {tuple(parameter.shape)}")
        if stacked is not None and name.startswith("pdd_proj_out."):
            dest = stacked[field][int(path.split(".")[1])]
        else:
            target_dtype = torch.float32 if any(part in keep_fp32 for part in path.split(".")) else dtype
            dest = persistent_empty(parameter.shape, target_dtype, device)
        # Preserve the two strided source spans of packed SwiGLU until the
        # reader has routed both into consecutive halves of the destination.
        copy(dest.view(source.shape), source)
        setattr(owner, field, nn.Parameter(dest, requires_grad=False))


def load_rank_weights(
    snapshot: Path,
    encoder: MiniMaxH3ImageTextEncoder,
    transformer: MiniMaxH3ImageTransformer2DModel,
    vae: AutoencoderKLMiniMaxH3Image,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill sharded modules and one shared, step-indexed pair of output tables."""
    _load_component(
        encoder, checkpoint.inspect_indexed_checkpoint(snapshot / "text_encoder"), device, dtype,
        prefix="model.language_model.",
    )
    heads = transformer.pdd_proj_out
    stacked = {
        name: persistent_empty((len(heads), *param.shape), torch.float32, device)
        for name, param in heads[0].named_parameters()
    }
    _load_component(
        transformer, _diffusers_manifest(snapshot / "transformer_diffusers"), device, dtype, stacked=stacked
    )
    _load_component(vae, _diffusers_manifest(snapshot / "vae_diffusers"), device, dtype)
    return stacked["weight"], stacked["bias"]
