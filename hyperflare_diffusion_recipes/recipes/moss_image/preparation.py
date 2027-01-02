# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and streaming loader for single-GPU MOSS-Image cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from ignition.components.capacity import request_capacity
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    DIFFUSION_DECODE_INPUTS,
    DIFFUSION_DENOISE_INPUTS,
    DIFFUSION_ENCODE_INPUTS,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    DiffusionSession,
    _DecodeGraphForward,
    _resolve_active_state_rows,
    capture_prepared_graphs,
    diffusion_capture_sort_key,
    discover_component_shards,
    drop_file_page_cache,
    materialize_tensor,
    move_module_persistent,
    prepare_diffusion_frontend_and_assets,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    seed_diffusion_graph_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes.moss_image.model import (
    MOSSImageDecoder,
    MOSSImageDenoiser,
    MOSSImageTransformer,
    MOSSQwen35TextEncoder,
    build_moss_sigma_tables,
)
from hyperflare_diffusion_recipes.recipes.moss_image.recipe import (
    CANVAS_MULTIPLE,
    DEFAULT_FLOW_SHIFT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_PAD_TOKEN_ID,
    DEFAULT_TRAINING_SHIFT,
    MAX_GUIDANCE_SCALE,
    MAX_STEPS,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    MOSS_IMAGE_CHAT_TEMPLATE,
    NUM_TRAIN_TIMESTEPS,
    RECIPE,
    MOSSImageParameters,
    moss_image_text_buckets,
    parse_uncond_skip_layers,
)

_MOSS_DENOISE_INPUTS: tuple[str, ...] = (*DIFFUSION_DENOISE_INPUTS, "guidance_scale")


class _MOSSUncondHolder(nn.Module):
    """Persistent container holding the baked negative-prompt embedding and sigma schedule tables."""

    def __init__(
        self,
        uncond_prompt_embeds: torch.Tensor,
        sigmas_table: torch.Tensor,
        timesteps_table: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "uncond_prompt_embeds", uncond_prompt_embeds.contiguous(), persistent=True
        )
        self.register_buffer("sigmas_table", sigmas_table.contiguous(), persistent=True)
        self.register_buffer(
            "timesteps_table", timesteps_table.contiguous(), persistent=True
        )


def declare_moss_image_weights(
    text_encoder: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    uncond_holder: nn.Module | None = None,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for MOSS-Image Qwen3.5, DiT, VAE, and baked CFG tables."""
    roots: dict[str, object] = {
        "text_encoder": text_encoder,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "text_encoder.norm": "text_encoder",
        "dit.video_embedder": "transformer",
        "dit.text_embedder": "transformer",
        "dit.time_embedding": "transformer",
        "dit.shared_block_modulation": "transformer",
        "dit.final_norm_video": "transformer",
        "dit.final_linear_video": "transformer",
        "dit.video_head_modulation": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
        "vae.bn": "vae",
    }
    if uncond_holder is not None:
        roots["uncond"] = uncond_holder
        components["uncond"] = "uncond"
    return declare_weights(roots, components=components, layers=("layers",))


def _assign_module_tensor(
    root: nn.Module,
    key: str,
    cpu_tensor: torch.Tensor,
    *,
    component_label: str,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any = None,
) -> None:
    module_path, attr_name = key.rsplit(".", 1) if "." in key else ("", key)
    owner = root.get_submodule(module_path) if module_path else root
    is_param = owner._parameters.get(attr_name) is not None
    if not is_param and attr_name not in owner._buffers:
        raise KeyError(f"unexpected {component_label} tensor {key!r}")
    existing = owner._parameters[attr_name] if is_param else owner._buffers[attr_name]
    if existing is not None and tuple(cpu_tensor.shape) != tuple(existing.shape):
        kind = "param" if is_param else "buffer"
        raise RuntimeError(
            f"shape mismatch for {component_label} {kind} {key!r}: checkpoint has "
            f"{tuple(cpu_tensor.shape)}, model expects {tuple(existing.shape)}"
        )
    target_dtype = (
        dtype if (is_param or cpu_tensor.is_floating_point()) else cpu_tensor.dtype
    )
    materialized = materialize_tensor(
        cpu_tensor, device=device, dtype=target_dtype, core_storage=core_storage
    )
    if is_param:
        owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
    else:
        owner._buffers[attr_name] = materialized


def _assert_no_meta_tensors(module: nn.Module, *, label: str) -> None:
    meta_params = [name for name, p in module.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in module.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on {label}: params={meta_params}, buffers={meta_buffers}"
        )


def load_moss_text_encoder_streaming(
    text_encoder_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    core_storage: Any = None,
) -> Qwen3_5TextModel:
    """Stream `Qwen3_5Model` text tower (`language_model.*`) onto `device`, dropping `visual.*`."""
    directory = Path(text_encoder_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Qwen3.5 text_encoder config: {config_path}")
    raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    text_cfg_dict = dict(raw_cfg.get("text_config", raw_cfg))
    text_cfg_dict["use_cache"] = False
    text_cfg = Qwen3_5TextConfig(**text_cfg_dict)
    torch_device = torch.device(device)
    with torch.device("meta"):
        model = Qwen3_5TextModel(text_cfg)
    # Recompute rotary inv_freq on device in FP32 (`persistent=False`).
    model.rotary_emb.inv_freq, model.rotary_emb.attention_scaling = (
        model.rotary_emb.compute_default_rope_parameters(text_cfg, device=torch_device)
    )
    model.rotary_emb.original_inv_freq = model.rotary_emb.inv_freq.clone()

    shards = discover_component_shards(
        directory,
        index_names=("model.safetensors.index.json",),
    )
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith("visual.") or key.startswith("model.visual."):
                    continue
                if key.startswith("lm_head.") or key.startswith("mtp."):
                    continue
                norm_key = key.removeprefix("model.").removeprefix("language_model.")
                cpu_tensor = reader.get_tensor(key)
                _assign_module_tensor(
                    model,
                    norm_key,
                    cpu_tensor,
                    component_label="Qwen3_5TextModel",
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
        drop_file_page_cache(shard_path)
    _assert_no_meta_tensors(model, label="Qwen3_5TextModel")
    model.eval()
    return model


def load_moss_transformer_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    core_storage: Any = None,
) -> MOSSImageTransformer:
    """Stream OpenMOSS `MOSSImageTransformer` shards, fusing split `proj.{q,k,v}` into `proj.qkv`."""
    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing MOSSImageTransformer config: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    torch_device = torch.device(device)
    with torch.device("meta"):
        model = MOSSImageTransformer(
            dim=int(cfg.get("dim", 3072)),
            ffn_dim=int(cfg.get("ffn_dim", 8192)),
            num_heads=int(cfg.get("num_heads", 24)),
            num_layers=int(cfg.get("num_layers", 42)),
            text_dim=int(cfg.get("text_dim", 4096)),
            freq_dim=int(cfg.get("freq_dim", 256)),
            latent_channels=int(cfg.get("latent_channels", 128)),
            rope_base=float(cfg.get("rope_base", 10000.0)),
        )
    # Recompute derived FP32 RoPE bands and FP64 timestep frequencies on device.
    model.rope.bands = model.rope._default_bands(torch_device)
    half = model.freq_dim // 2
    model.time_freqs = (
        10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    ).to(torch_device)

    shards = discover_component_shards(
        directory,
        index_names=("diffusion_pytorch_model.safetensors.index.json",),
    )
    pending_qkv: dict[str, dict[str, torch.Tensor]] = {}
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key == "rope.bands":
                    continue
                if key.startswith("layers.") and key.endswith(
                    (".proj.q.weight", ".proj.k.weight", ".proj.v.weight")
                ):
                    prefix, suffix = key.rsplit(".proj.", 1)
                    part = suffix.split(".", 1)[0]
                    parts = pending_qkv.setdefault(prefix, {})
                    parts[part] = reader.get_tensor(key)
                    if len(parts) == 3:
                        fused_qkv = torch.cat(
                            (parts["q"], parts["k"], parts["v"]), dim=0
                        )
                        _assign_module_tensor(
                            model,
                            f"{prefix}.proj.qkv.weight",
                            fused_qkv,
                            component_label="MOSSImageTransformer",
                            device=torch_device,
                            dtype=dtype,
                            core_storage=core_storage,
                        )
                        del fused_qkv, pending_qkv[prefix]
                    continue
                cpu_tensor = reader.get_tensor(key)
                _assign_module_tensor(
                    model,
                    key,
                    cpu_tensor,
                    component_label="MOSSImageTransformer",
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
        drop_file_page_cache(shard_path)

    if pending_qkv:
        raise RuntimeError(
            f"incomplete split QKV weights remaining in {directory}: {sorted(pending_qkv)}"
        )
    _assert_no_meta_tensors(model, label="MOSSImageTransformer")
    model.eval()
    return model


def load_moss_vae_streaming(
    vae_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    core_storage: Any = None,
) -> AutoencoderKLFlux2:
    """Stream `AutoencoderKLFlux2` decoder, `post_quant_conv`, and `bn` onto `device` in FP32."""
    directory = Path(vae_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing AutoencoderKLFlux2 config: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    torch_device = torch.device(device)
    with torch.device("meta"):
        vae = AutoencoderKLFlux2.from_config(cfg)
    vae.encoder = None
    vae.quant_conv = None

    shards = discover_component_shards(
        directory,
        index_names=("diffusion_pytorch_model.safetensors.index.json",),
    )
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith("encoder.") or key.startswith("quant_conv."):
                    continue
                cpu_tensor = reader.get_tensor(key)
                _assign_module_tensor(
                    vae,
                    key,
                    cpu_tensor,
                    component_label="AutoencoderKLFlux2",
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
        drop_file_page_cache(shard_path)
    _assert_no_meta_tensors(vae, label="AutoencoderKLFlux2")
    vae.eval()
    return vae


def _render_moss_chat_prompt(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def _resolve_pad_token_id(tokenizer_dir: Path) -> int:
    tok_json = tokenizer_dir / "tokenizer.json"
    if tok_json.is_file():
        tokenizer = Tokenizer.from_file(str(tok_json))
        tid = tokenizer.token_to_id("<|endoftext|>")
        if isinstance(tid, int) and tid >= 0:
            return tid
    return DEFAULT_PAD_TOKEN_ID


def _tokenize_negative_prompt(
    tokenizer_dir: Path,
    negative_prompt: str,
    *,
    max_text_tokens: int,
) -> list[int]:
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    rendered = _render_moss_chat_prompt(negative_prompt)
    ids = [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False).ids]
    if not ids:
        raise ValueError("MOSS-Image rendered negative prompt encoded to zero tokens")
    return ids[:max_text_tokens]


def _moss_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    default_steps: int,
    max_text_tokens: int,
    uncond_skip_layers: Sequence[int],
    negative_prompt: str,
    flow_shift: float,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "default_steps": int(default_steps),
            "max_text_tokens": int(max_text_tokens),
            "uncond_skip_layers": [int(i) for i in uncond_skip_layers],
            "negative_prompt_sha256": hashlib.sha256(
                negative_prompt.encode("utf-8")
            ).hexdigest(),
            "flow_shift": float(flow_shift),
            "contract": "moss-image.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _MOSSExecutionBuffers:
    """Contiguous CUDA execution buffers for MOSS-Image including `guidance_scale`."""

    base: DiffusionExecutionBuffers
    guidance_scale: torch.Tensor

    @property
    def slots(self) -> int:
        return self.base.slots

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result = self.base.as_buffer_dict()
        result["guidance_scale"] = self.guidance_scale
        return result

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (*self.base.zero_tensors(), self.guidance_scale)

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        from ignition.preparation.disposable import storage_ranges

        return storage_ranges(list(self.zero_tensors()))


class _MOSSEncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one MOSS-Image text bucket."""

    def __init__(
        self,
        encoder: MOSSQwen35TextEncoder,
        buffers: _MOSSExecutionBuffers,
        *,
        token_capacity: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.prompt_seq_len = int(
            buffers.base.arena.layout.region("prompt_embeds").shape[0]
        )
        self.prompt_dtype = prompt_dtype
        device = buffers.base.frame_index.device
        self.register_buffer(
            "row_indices",
            torch.arange(1, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "slot_indices",
            torch.arange(buffers.slots, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "zero_generated",
            torch.zeros((1,), dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "token_positions",
            torch.arange(self.token_capacity, dtype=torch.int32, device=device),
            persistent=False,
        )

    def forward(self) -> None:
        b = self.exec_buffers.base
        state_rows, _, active_i32 = _resolve_active_state_rows(
            b, batch_capacity=1, row_indices=self.row_indices
        )
        text_length = (
            b.query_lengths[:1]
            .clamp(1, self.token_capacity)
            .reshape(1, 1)
            .to(torch.int32)
        )
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
        valid_tokens = self.token_positions < text_length.reshape(1)
        input_ids = torch.where(
            valid_tokens, raw_ids, self.encoder.pad_token_id
        ).unsqueeze(0)

        encoded = self.encoder(input_ids, text_length=text_length.reshape(1)).to(
            dtype=self.prompt_dtype
        )
        if encoded.shape[1] < self.prompt_seq_len:
            pad_len = self.prompt_seq_len - encoded.shape[1]
            pad = torch.zeros(
                (1, pad_len, *encoded.shape[2:]),
                dtype=self.prompt_dtype,
                device=encoded.device,
            )
            prompt_embeds = torch.cat((encoded, pad), dim=1).contiguous()
        else:
            prompt_embeds = encoded[:, : self.prompt_seq_len].contiguous()

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=encoded.device)

        b.arena.scatter_region(
            "prompt_embeds", prompt_embeds, state_rows, active_i32, allow_zero=False
        )
        b.arena.scatter_region(
            "text_length", text_length, state_rows, active_i32, allow_zero=False
        )
        b.arena.scatter_region(
            "step_index", zero_step, state_rows, active_i32, allow_zero=False
        )
        b.arena.scatter_region("seed", seed, state_rows, active_i32, allow_zero=False)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _MOSSDenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one MOSS-Image patch-token count."""

    def __init__(
        self,
        denoiser: MOSSImageDenoiser,
        buffers: _MOSSExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.base.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        device = buffers.base.frame_index.device
        self.noise = PhiloxGaussianNoise(
            (1, self.patch_tokens, self.patch_dim), dtype=torch.float32
        ).to(device)
        self.register_buffer(
            "row_indices",
            torch.arange(1, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "slot_indices",
            torch.arange(buffers.slots, dtype=torch.int64, device=device),
            persistent=False,
        )

    def forward(self) -> None:
        b = self.exec_buffers.base
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_state_rows(
            b, batch_capacity=1, row_indices=self.row_indices
        )

        prompt_embeds = torch.empty(
            (1, *self.prompt_shape), dtype=self.prompt_dtype, device=device
        )
        text_length = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty(
            (1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device
        )
        b.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        b.arena.gather_region("text_length", safe_state_rows, text_length)
        b.arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = b.diffusion_step_index[:1]
        seed = b.sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where(
            (step_index == 0).view(1, 1, 1), initial_noise, stored_latents
        )

        next_latents = self.denoiser(
            current_latents,
            prompt_embeds,
            step_index,
            text_length=text_length.reshape(1),
            image_width=b.image_width[:1],
            image_height=b.image_height[:1],
            step_count=b.diffusion_step_count[:1],
            guidance_scale=self.exec_buffers.guidance_scale[:1],
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        b.arena.scatter_region(
            "latents", next_latents, state_rows, active_i32, allow_zero=False
        )
        b.arena.scatter_region(
            "step_index", next_step, state_rows, active_i32, allow_zero=False
        )

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU MOSS-Image graph capture."""

    parameters: MOSSImageParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, MOSSImageParameters):
            raise TypeError("MOSS-Image PreparationConfig requires MOSSImageParameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: Qwen3_5TextModel,
    transformer: MOSSImageTransformer,
    vae: AutoencoderKLFlux2,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "OpenMOSS-Team/MOSS-Image-SFT",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    scheduler_config: Mapping[str, Any] | None = None,
    progress: Any = None,
) -> PreparedModel:
    """Capture MOSS-Image `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs and assemble `PreparedModel`."""
    del progress
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    skip_layers = parse_uncond_skip_layers(
        params.uncond_skip_layers, num_layers=len(transformer.layers)
    )
    resolutions = resolution_specs_from_canvas(
        params.resolutions.parsed(), patch_stride=CANVAS_MULTIPLE
    )
    if not resolutions:
        raise ValueError("MOSS-Image requires at least one resolution")

    max_text_tokens = int(params.max_text_tokens)
    resolved_buckets = moss_image_text_buckets(max_text_tokens)
    max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
    text_embed_dim = int(text_encoder.config.hidden_size)
    vocab_size = int(text_encoder.config.vocab_size)
    patch_dim = int(transformer.latent_channels)
    tok_dir = Path(tokenizer_dir)
    pad_token_id = _resolve_pad_token_id(tok_dir)

    sched_cfg = dict(scheduler_config or {})
    flow_shift = float(sched_cfg.get("shift", DEFAULT_FLOW_SHIFT))
    training_shift = float(sched_cfg.get("training_shift", DEFAULT_TRAINING_SHIFT))
    num_train_timesteps = int(sched_cfg.get("num_train_timesteps", NUM_TRAIN_TIMESTEPS))

    if hasattr(vae, "encoder") and vae.encoder is not None:
        vae.encoder = None
    if hasattr(vae, "quant_conv") and vae.quant_conv is not None:
        vae.quant_conv = None

    move_module_persistent(text_encoder, device=torch_device, core_storage=core_storage)
    move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    text_encoder.eval()
    transformer.eval()
    vae.eval()

    text_stage = (
        MOSSQwen35TextEncoder(
            text_encoder,
            max_text_tokens=max_text_tokens,
            pad_token_id=pad_token_id,
        )
        .to(torch_device)
        .eval()
    )

    # Pre-encode the baked negative prompt once at export time without padding.
    neg_ids = _tokenize_negative_prompt(
        tok_dir, params.negative_prompt, max_text_tokens=max_text_tokens
    )
    neg_tensor = torch.tensor([neg_ids], dtype=torch.long, device=torch_device)
    uncond_prompt_embeds = (
        text_stage.encode_unpadded(neg_tensor).to(dtype=config.dtype).contiguous()
    )
    sigmas_table, timesteps_table = build_moss_sigma_tables(
        max_steps=MAX_STEPS,
        shift=flow_shift,
        training_shift=training_shift,
        num_train_timesteps=num_train_timesteps,
    )
    uncond_holder = _MOSSUncondHolder(
        uncond_prompt_embeds, sigmas_table, timesteps_table
    )
    move_module_persistent(
        uncond_holder, device=torch_device, core_storage=core_storage
    )
    uncond_holder.eval()

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_text_tokens, text_embed_dim),
        latent_shape=(max_patch_tokens, patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
    )
    base_buffers = DiffusionExecutionBuffers.allocate(
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        layout=layout,
        resolutions=resolutions,
        device=torch_device,
        core_storage=core_storage,
    )
    slots = request_capacity(config.max_active)
    guidance_scale_buf = torch.full(
        (slots,), DEFAULT_GUIDANCE_SCALE, dtype=torch.float32, device=torch_device
    )
    buffers = _MOSSExecutionBuffers(
        base=base_buffers, guidance_scale=guidance_scale_buf
    )

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    denoise_modules: dict[int, MOSSImageDenoiser] = {}
    for ptoks, group in resolutions_by_patches.items():
        denoiser = (
            MOSSImageDenoiser(
                transformer,
                resolutions=tuple((r.width, r.height) for r in group),
                uncond_prompt_embeds=uncond_holder.uncond_prompt_embeds,
                patch_stride=CANVAS_MULTIPLE,
                max_steps=MAX_STEPS,
                max_text_tokens=max_text_tokens,
                flow_shift=flow_shift,
                training_shift=training_shift,
                num_train_timesteps=num_train_timesteps,
                uncond_skip_layers=skip_layers,
            )
            .to(torch_device)
            .eval()
        )
        # Share the persistent schedule buffers owned by `uncond_holder` to avoid duplication.
        denoiser.sigmas_table = uncond_holder.sigmas_table
        denoiser.timesteps_table = uncond_holder.timesteps_table
        denoiser.uncond_prompt_embeds = uncond_holder.uncond_prompt_embeds
        denoise_modules[ptoks] = denoiser

    decode_modules: dict[str, MOSSImageDecoder] = {
        spec.label: MOSSImageDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_stride=CANVAS_MULTIPLE,
            latent_channels=patch_dim,
        )
        .to(torch_device)
        .eval()
        for spec in resolutions
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _MOSSEncodeForward(
            text_stage,
            buffers,
            token_capacity=bucket,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=DIFFUSION_ENCODE_INPUTS,
        )

    for ptoks in resolutions_by_patches:
        name = f"denoise_b1_p{ptoks}"
        forwards[name] = _MOSSDenoiseForward(
            denoise_modules[ptoks],
            buffers,
            patch_tokens=ptoks,
            patch_dim=patch_dim,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=ptoks,
            inputs=_MOSS_DENOISE_INPUTS,
        )

    decode_resolutions: dict[str, DiffusionResolutionSpec] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = _DecodeGraphForward(
            decode_modules[spec.label],
            base_buffers,
            resolution=spec,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=DIFFUSION_DECODE_INPUTS,
            output_bindings=(
                OutputReadback(
                    buffer_name=spec.output_buffer_name, rank_zero_only=True
                ),
            ),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.IMAGE_RGB_U8,
                default_variant=(index == 0),
            )
        ]

    buffer_dict = buffers.as_buffer_dict()
    register_numeric_buffers(
        [*buffer_dict.values(), base_buffers.arena.memory_capacity],
        core_storage=core_storage,
    )
    register_module_numeric_buffers(
        [
            text_encoder,
            transformer,
            vae,
            uncond_holder,
            text_stage,
            *denoise_modules.values(),
            *decode_modules.values(),
            *forwards.values(),
        ],
        core_storage=core_storage,
    )

    def _seed_graph(name: str) -> None:
        sample_tok = seed_diffusion_graph_buffers(
            base_buffers,
            graph_name=name,
            signature=signatures[name],
            resolutions=resolutions,
            resolutions_by_patches=resolutions_by_patches,
            decode_resolutions=decode_resolutions,
            text_buckets=resolved_buckets,
            steps=params.steps,
        )
        buffers.guidance_scale.fill_(DEFAULT_GUIDANCE_SCALE)
        base_buffers.arena.slot_view(1, "text_length").fill_(min(8, sample_tok))

    ordered_forwards = sorted(
        forwards.items(),
        key=lambda item: diffusion_capture_sort_key(
            item[0], signatures, decode_resolutions
        ),
    )
    gc.collect()
    torch.cuda.empty_cache()

    effective_retain = bool(config.retain_graphs or core_storage is not None)
    graphs, stream, graph_pool = capture_prepared_graphs(
        ordered_forwards,
        seed_for_graph=_seed_graph,
        torch_device=torch_device,
        core_storage=core_storage,
        retain_graphs=effective_retain,
    )

    with torch.no_grad(), torch.cuda.device(torch_device):
        base_buffers.arena.backing.zero_()
        base_buffers.completion_records.zero_()
        for rgb_buf in base_buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tok_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template_override=MOSS_IMAGE_CHAT_TEMPLATE,
    )

    diffusion_input_table = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise", core_parameters=("guidance_scale",)
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    graph_contract_list = contract_lib.graph_contracts(
        signatures,
        diffusion_input_table,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=vocab_size,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graph_contract_list,
        frontend=contract_lib.diffusion_frontend(),
        core_parameters=[
            contract_lib.core_parameter(
                "guidance_scale",
                default=DEFAULT_GUIDANCE_SCALE,
                minimum=MIN_GUIDANCE_SCALE,
                maximum=MAX_GUIDANCE_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _moss_identity(
        model_id=model_id,
        resolutions=resolutions,
        default_steps=params.steps,
        max_text_tokens=max_text_tokens,
        uncond_skip_layers=skip_layers,
        negative_prompt=params.negative_prompt,
        flow_shift=flow_shift,
    )
    server_config = diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_text_tokens,
        state_rows=base_buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": base_buffers.slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": base_buffers.arena.backing.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in base_buffers.rgb_outputs.values()),
        "completion_output_bytes": base_buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(resolved_buckets),
        "uncond_skip_layers": list(skip_layers),
        "negative_prompt_tokens": len(neg_ids),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_moss_image_weights(
        text_encoder, transformer, vae, uncond_holder
    )

    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=buffers.zero_ranges(),
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            text_encoder,
            transformer,
            vae,
            uncond_holder,
            text_stage,
            denoise_modules,
            decode_modules,
            forwards,
            stream,
            graph_pool,
            session,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "OpenMOSS-Team/MOSS-Image-SFT",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Stream MOSS-Image components from `snapshot` and capture its CUDA graphs."""
    snapshot_path = Path(snapshot)
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    scheduler_config: dict[str, Any] | None = None
    sched_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if sched_cfg_path.is_file():
        scheduler_config = json.loads(sched_cfg_path.read_text(encoding="utf-8"))

    text_encoder = load_moss_text_encoder_streaming(
        snapshot_path / "text_encoder",
        device=torch_device,
        dtype=config.dtype,
        core_storage=core_storage,
    )
    gc.collect()
    transformer = load_moss_transformer_streaming(
        snapshot_path / "transformer",
        device=torch_device,
        dtype=config.dtype,
        core_storage=core_storage,
    )
    gc.collect()
    vae = load_moss_vae_streaming(
        snapshot_path / "vae",
        device=torch_device,
        dtype=torch.float32,
        core_storage=core_storage,
    )
    gc.collect()

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=snapshot_path / "tokenizer",
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        scheduler_config=scheduler_config,
        progress=progress,
    )
