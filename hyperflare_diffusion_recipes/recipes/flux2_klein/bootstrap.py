# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and BF16 streaming loader for single-GPU FLUX.2-klein-4B cores.

Supports both:
- Unified `/v1/images/generations` + `/v1/images/edits` (`enable_edits=True`, default):
  prepares captured `VISION` (`vision_p1024`, `vision_p2304`), `DIFFUSION_ENCODE`
  (`encode_b1_t512`, `encode_b1_t1152`), `DIFFUSION_DENOISE` (`denoise_b1_p*`), and
  `DIFFUSION_DECODE` (`decode_b1_{W}x{H}`) graphs over shared BF16 weights with Helios
  `ImageSettings::Qwen` frontend metadata and zero Helios runtime changes.
- Text-to-image only (`--language-model-only`): omits `AutoencoderKLFlux2.encoder` and
  `quant_conv` during streaming load and preparation, and prepares `DIFFUSION_ENCODE` /
  `DIFFUSION_DENOISE` / `DIFFUSION_DECODE` graphs via `prepare_diffusion_model`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from ignition.components.capacity import image_capacity
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    ImageProcessorSpec,
    PromptEncoder,
    image_settings,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from hyperflare_diffusion_recipes.components.preparation import (
    DIFFUSION_DECODE_INPUTS,
    DIFFUSION_DENOISE_INPUTS,
    DIFFUSION_ENCODE_INPUTS,
    STATUS_ERROR,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    DiffusionSession,
    _DecodeGraphForward,
    _DenoiseGraphForward,
    _resolve_active_state_rows,
    capture_prepared_graphs,
    diffusion_capture_sort_key,
    discover_component_shards,
    drop_file_page_cache,
    materialize_tensor,
    move_module_persistent,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    qwen_image_frontend_contract,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    seed_diffusion_graph_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.qwen_vision import (
    PreparedQwenVisionGeneration,
    QwenVisionInputs,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes.flux2_klein.model import (
    Flux2KleinDecoder,
    Flux2KleinDenoiser,
    Flux2KleinTextEncoder,
    Flux2KleinVisionEncoder,
    Flux2KleinVisionState,
)
from hyperflare_diffusion_recipes.recipes.flux2_klein.recipe import (
    DEFAULT_PAD_TOKEN_ID,
    FLUX2_KLEIN_CHAT_TEMPLATE,
    MAX_REF_LATENT_TOKENS,
    PATCH_SIZE,
    RECIPE,
    REF_IMAGE_T_SCALE,
    TEXT_OUT_LAYERS,
    VAE_REFERENCE_CANVASES,
    VAE_REFERENCE_CANVASES_SMALL,
    VAE_SPATIAL_COMPRESSION,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
    VISION_PATCH_CAPACITIES,
    VISION_PATCHES_PER_FEATURE,
    VISION_PIXEL_WIDTH,
    Flux2KleinParameters,
)

_EDIT_ENCODE_INPUTS: tuple[str, ...] = (
    *DIFFUSION_ENCODE_INPUTS,
    "prefill_positions",
    "vision_token_indices",
    "vision_feature_slot",
)


def _extract_flux2_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image
    return {
        "min_pixels": VISION_MIN_PIXELS,
        "max_pixels": VISION_MAX_PIXELS,
        "position_side": 48,
        "image_token_id": int(model["image_token_id"]),
        "video_token_id": int(model["video_token_id"]),
    }


FLUX2_KLEIN_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="FLUX.2-klein",
    extract=_extract_flux2_image_payload,
)


def _resolve_pad_token_id(snapshot_path: Path) -> int:
    tok_cfg = snapshot_path / "tokenizer" / "tokenizer_config.json"
    if not tok_cfg.is_file():
        tok_cfg = snapshot_path / "tokenizer_config.json"
    if not tok_cfg.is_file():
        return DEFAULT_PAD_TOKEN_ID
    raw = json.loads(tok_cfg.read_text(encoding="utf-8"))
    pad_tok = raw.get("pad_token")
    if isinstance(pad_tok, str):
        for tok_id_str, meta in raw.get("added_tokens_decoder", {}).items():
            if isinstance(meta, dict) and meta.get("content") == pad_tok and tok_id_str.isdigit():
                return int(tok_id_str)
    return DEFAULT_PAD_TOKEN_ID


def extract_flux2_vision_token_ids(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, int, int | None, int | None]:
    """Extract `(image_token_id, video_token_id, vision_start_id, vision_end_id)` from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def _single_token_id(token: str, *, required: bool) -> int | None:
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        tid = int(ids[0]) if len(ids) == 1 else None
        if tid is not None and (vocab_size is None or 0 <= tid < vocab_size):
            if required or tokenizer.token_to_id(token) == tid:
                return tid
        if not required:
            return None
        if len(ids) != 1:
            raise ValueError(f"tokenizer {token!r} must encode to one token ID in {tok_path}, got {ids!r}")
        raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")

    image_token_id = _single_token_id("<|image_pad|>", required=True)
    video_token_id = _single_token_id("<|video_pad|>", required=True)
    assert image_token_id is not None and video_token_id is not None
    if image_token_id == video_token_id:
        raise ValueError(f"<|image_pad|> and <|video_pad|> must map to distinct token IDs in {tok_path}")
    vision_start_id = _single_token_id("<|vision_start|>", required=False)
    vision_end_id = _single_token_id("<|vision_end|>", required=False)
    return image_token_id, video_token_id, vision_start_id, vision_end_id


def prepare_flux2_edit_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    image_token_id: int,
    video_token_id: int,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = FLUX2_KLEIN_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Build Helios `frontend` (with `ImageSettings::Qwen`) and `assets` for unified FLUX.2-klein."""
    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir,
        prompt_encoder=prompt_encoder,
        chat_template_override=chat_template,
    )
    frontend["image"] = image_settings(
        {},
        {"image_token_id": int(image_token_id), "video_token_id": int(video_token_id)},
        FLUX2_KLEIN_IMAGE_SPEC,
    )
    return frontend, assets


def _stream_component_weights(
    root: nn.Module,
    shards: Sequence[Path],
    *,
    component_label: str,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any = None,
    is_dropped_key: Callable[[str], bool] | None = None,
    strip_prefix: str = "",
) -> None:
    """Stream safetensors shards directly onto `device` (or persistent arenas) with page-cache eviction."""
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                norm_key = key.removeprefix(strip_prefix) if strip_prefix else key
                if is_dropped_key is not None and is_dropped_key(norm_key):
                    continue
                module_path, attr_name = norm_key.rsplit(".", 1) if "." in norm_key else ("", norm_key)
                owner = root.get_submodule(module_path) if module_path else root
                is_param = owner._parameters.get(attr_name) is not None
                if not is_param and attr_name not in owner._buffers:
                    raise KeyError(f"unexpected {component_label} tensor {key!r}")
                existing = owner._parameters[attr_name] if is_param else owner._buffers[attr_name]
                cpu_tensor = reader.get_tensor(key)
                if existing is not None and tuple(cpu_tensor.shape) != tuple(existing.shape):
                    kind = "param" if is_param else "buffer"
                    raise RuntimeError(
                        f"shape mismatch for {component_label} {kind} {key!r}: checkpoint has "
                        f"{tuple(cpu_tensor.shape)}, model expects {tuple(existing.shape)}"
                    )
                target_dtype = dtype if (is_param or cpu_tensor.is_floating_point()) else cpu_tensor.dtype
                materialized = materialize_tensor(
                    cpu_tensor, device=device, dtype=target_dtype, core_storage=core_storage
                )
                del cpu_tensor
                if is_param:
                    owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
                else:
                    owner._buffers[attr_name] = materialized
        drop_file_page_cache(shard_path)


def _load_streaming_component(
    component_dir: str | Path,
    *,
    component_label: str,
    model_label: str,
    build_meta: Callable[[Path], nn.Module],
    index_names: tuple[str, ...],
    device: torch.device | str,
    dtype: torch.dtype,
    core_storage: Any = None,
    is_dropped_key: Callable[[str], bool] | None = None,
    strip_prefix: str = "",
    post_meta: Callable[[nn.Module, torch.device], None] | None = None,
    post_stream: Callable[[nn.Module, Path], None] | None = None,
    assert_ignore: Callable[[str], bool] | None = None,
) -> Any:
    """Instantiate a component on `meta`, stream its safetensors shards onto `device`, and validate."""
    directory = Path(component_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {model_label} config: {config_path}")
    torch_device = torch.device(device)
    with torch.device("meta"):
        module = build_meta(config_path)
    if post_meta is not None:
        post_meta(module, torch_device)
    shards = discover_component_shards(directory, index_names=index_names)
    _stream_component_weights(
        module,
        shards,
        component_label=component_label,
        device=torch_device,
        dtype=dtype,
        core_storage=core_storage,
        is_dropped_key=is_dropped_key,
        strip_prefix=strip_prefix,
    )
    if post_stream is not None:
        post_stream(module, directory)
    meta_params = [
        name for name, p in module.named_parameters() if p.is_meta and (assert_ignore is None or not assert_ignore(name))
    ]
    meta_buffers = [
        name for name, b in module.named_buffers() if b.is_meta and (assert_ignore is None or not assert_ignore(name))
    ]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on {model_label}: params={meta_params}, buffers={meta_buffers}"
        )
    module.eval()
    return module


def load_flux2_vae_streaming(
    vae_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    include_encoder: bool = True,
    core_storage: Any = None,
) -> AutoencoderKLFlux2:
    """Stream `AutoencoderKLFlux2` shards (`decoder`, `post_quant_conv`, `bn`, and optionally `encoder`/`quant_conv`)."""
    skip_prefix: tuple[str, ...] = () if include_encoder else ("encoder.", "quant_conv.")

    def _post_stream(vae: nn.Module, directory: Path) -> None:
        if include_encoder:
            meta_enc = [n for n, p in vae.named_parameters() if p.is_meta and n.startswith(("encoder.", "quant_conv."))]
            if meta_enc:
                raise RuntimeError(
                    f"AutoencoderKLFlux2 encoder weights are missing in {directory} ({len(meta_enc)} meta tensors); "
                    "pass `--language-model-only` for T2I-only export"
                )
        else:
            vae.encoder = None
            vae.quant_conv = None

    return _load_streaming_component(
        vae_dir,
        component_label="vae",
        model_label="AutoencoderKLFlux2",
        build_meta=lambda cfg: AutoencoderKLFlux2.from_config(json.loads(cfg.read_text(encoding="utf-8"))),
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
        device=device,
        dtype=dtype,
        core_storage=core_storage,
        is_dropped_key=(lambda k: k.startswith(skip_prefix)) if skip_prefix else None,
        post_stream=_post_stream,
    )


def load_flux2_klein_components(
    snapshot: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    include_vae_encoder: bool = True,
    max_retained_layers: int = max(TEXT_OUT_LAYERS),
    core_storage: Any = None,
) -> tuple[Qwen3Model, Flux2Transformer2DModel, AutoencoderKLFlux2]:
    """Stream BF16 `text_encoder` (layers `0..26`), `transformer`, and `vae` directly onto `device`."""
    snapshot_path = Path(snapshot)

    def _is_dropped_qwen_key(norm_key: str) -> bool:
        if norm_key.startswith(("norm.", "lm_head.")):
            return True
        if norm_key.startswith("layers."):
            parts = norm_key.split(".")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= max_retained_layers:
                return True
        return False

    def _init_qwen_rotary(model: nn.Module, torch_device: torch.device) -> None:
        rotary_emb = Qwen3RotaryEmbedding(config=model.config)
        move_module_persistent(rotary_emb, device=torch_device, core_storage=core_storage)
        model.rotary_emb = rotary_emb

    text_encoder = _load_streaming_component(
        snapshot_path / "text_encoder",
        component_label="text_encoder",
        model_label=f"Qwen3Model (layers 0..{max_retained_layers - 1})",
        build_meta=lambda cfg: Qwen3Model(Qwen3Config.from_json_file(str(cfg))),
        index_names=("model.safetensors.index.json", "pytorch_model.safetensors.index.json"),
        device=device,
        dtype=dtype,
        core_storage=core_storage,
        is_dropped_key=_is_dropped_qwen_key,
        strip_prefix="model.",
        post_meta=_init_qwen_rotary,
        assert_ignore=_is_dropped_qwen_key,
    )
    transformer = _load_streaming_component(
        snapshot_path / "transformer",
        component_label="transformer",
        model_label="Flux2Transformer2DModel",
        build_meta=lambda cfg: Flux2Transformer2DModel.from_config(json.loads(cfg.read_text(encoding="utf-8"))),
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
        device=device,
        dtype=dtype,
        core_storage=core_storage,
    )
    gc.collect()
    vae = load_flux2_vae_streaming(
        snapshot_path / "vae",
        device=device,
        dtype=dtype,
        include_encoder=include_vae_encoder,
        core_storage=core_storage,
    )
    return text_encoder, transformer, vae


@dataclass(frozen=True)
class _Flux2EditExecutionBuffers(DiffusionExecutionBuffers):
    """Contiguous device execution buffers bound into `PreparedModel` for unified FLUX.2-klein."""

    prefill_positions: torch.Tensor
    vision_token_indices: torch.Tensor
    vision_inputs: QwenVisionInputs
    vision_state: Flux2KleinVisionState

    @classmethod
    def allocate_edit(
        cls,
        *,
        max_active: int,
        max_input_tokens: int,
        max_patches: int,
        default_steps: int,
        layout: DiffusionStateLayout,
        resolutions: Sequence[DiffusionResolutionSpec],
        device: torch.device,
        prompt_dtype: torch.dtype,
        max_ref_tokens: int,
        patch_dim: int,
        image_slots: int,
        core_storage: Any = None,
    ) -> _Flux2EditExecutionBuffers:
        base = DiffusionExecutionBuffers.allocate(
            max_active=max_active,
            max_text_tokens=max_input_tokens,
            layout=layout,
            resolutions=resolutions,
            device=device,
            core_storage=core_storage,
        )
        base.diffusion_step_count.fill_(default_steps)
        vision_inputs = QwenVisionInputs.allocate(
            device, max_patches=max_patches, pixel_width=VISION_PIXEL_WIDTH
        )
        vision_state = Flux2KleinVisionState.allocate(
            feature_slots=image_slots,
            request_slots=base.slots,
            device=device,
            dtype=prompt_dtype,
            max_ref_tokens=max_ref_tokens,
            packed_latent_dim=patch_dim,
        )
        return cls(
            **{name: getattr(base, name) for name in DiffusionExecutionBuffers.__dataclass_fields__},
            prefill_positions=torch.zeros((max_input_tokens, 3), dtype=torch.int32, device=device),
            vision_token_indices=torch.full((max_input_tokens,), -1, dtype=torch.int32, device=device),
            vision_inputs=vision_inputs,
            vision_state=vision_state,
        )

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result = super().as_buffer_dict()
        result.update(
            {
                "prefill_positions": self.prefill_positions,
                "vision_token_indices": self.vision_token_indices,
                "vision_feature_slot": self.vision_state.feature_slot,
                **self.vision_inputs.buffers(),
            }
        )
        return result

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *super().zero_tensors(),
            self.prefill_positions,
            self.vision_token_indices,
            *self.vision_inputs.zero_tensors(),
            *self.vision_state.zero_tensors(),
        )


class _Flux2EditEncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable handling both T2I and `/v1/images/edits`."""

    def __init__(
        self,
        encoder: Flux2KleinTextEncoder,
        buffers: _Flux2EditExecutionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        features_per_request: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.features_per_request = int(features_per_request)

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        vs = b.vision_state
        state_rows, _, active_i32 = _resolve_active_state_rows(b, batch_capacity=1, row_indices=self.row_indices)

        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)
        raw_vis = b.vision_token_indices[: self.token_capacity].to(torch.int32)

        fslot = vs.feature_slot.reshape(1).to(torch.long)
        has_vision_slot = fslot >= 0
        raw_slot = b.row_slot_ids[:1].to(torch.long)
        slot = raw_slot.clamp(0, b.slots - 1)
        row_gen = b.row_generations[:1].to(torch.int64)
        safe_fslot = fslot.clamp(0, vs.feature_slots - 1)

        slot_gen = vs.generation.index_select(0, slot)
        slot_cnt = vs.count.index_select(0, slot)
        fslot_gen = vs.fslot_generation.index_select(0, safe_fslot)
        fslot_own = vs.fslot_owner.index_select(0, safe_fslot).to(torch.long)

        vision_owned = (
            (raw_slot >= 0)
            & (raw_slot < b.slots)
            & (fslot < vs.feature_slots)
            & (slot_gen == row_gen)
            & (slot_cnt > 0)
            & (fslot_gen == row_gen)
            & (fslot_own == raw_slot)
        )
        cond_live = self.token_positions < raw_len
        max_vis = slot_cnt.clamp(0, self.features_per_request)
        vis_indices_valid = (
            ~cond_live
            | (raw_vis == -1)
            | (has_vision_slot & vision_owned & (raw_vis >= 0) & (raw_vis < max_vis))
        ).all()
        num_vis_tokens = (cond_live & (raw_vis >= 0)).sum().reshape(1)
        vis_count_matches = (~has_vision_slot & (num_vis_tokens == 0)) | (
            has_vision_slot & (num_vis_tokens == slot_cnt.to(torch.int64))
        )
        vision_valid = (~has_vision_slot | vision_owned) & vis_indices_valid & vis_count_matches

        has_ref_image = (has_vision_slot & vision_valid & (num_vis_tokens > 0)).reshape(1)
        ref_latents = vs.vae_latents.index_select(0, safe_fslot)
        ref_grid = vs.vae_grid.index_select(0, safe_fslot)

        ref_latents = torch.where(has_ref_image.view(1, 1, 1), ref_latents, 0).contiguous()
        ref_grid = torch.where(has_ref_image.view(1, 1), ref_grid, 0).to(torch.int32).contiguous()

        safe_vis = torch.where(has_ref_image, raw_vis, -1)
        clean_ids, clean_len = self.encoder.compact_input_ids(
            raw_ids, raw_len, safe_vis, max_text_tokens=self.max_text_tokens
        )
        arena = b.arena
        prompt_embeds = self.encoder(clean_ids, text_length=clean_len).to(
            dtype=arena.layout.region("prompt_embeds").dtype
        )

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=prompt_embeds.device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_length", clean_len.reshape(1, 1), state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_latents", ref_latents, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_grid", ref_grid, state_rows, write_active, allow_zero=False)
        arena.scatter_region(
            "has_ref_image", has_ref_image.to(torch.int32).reshape(1, 1), state_rows, write_active, allow_zero=False
        )
        arena.scatter_region("step_index", zero_step, state_rows, write_active, allow_zero=False)
        arena.scatter_region("seed", seed, state_rows, write_active, allow_zero=False)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=torch.where(vision_valid, self.status_running, self.status_error),
            error_code=torch.where(vision_valid, self.error_none, self.error_invalid_vision),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _flux2_edit_identity(
    *,
    model_id: str,
    resolutions: Sequence[DiffusionResolutionSpec],
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    max_text_tokens: int,
    max_ref_tokens: int,
    default_steps: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "max_text_tokens": int(max_text_tokens),
            "max_ref_tokens": int(max_ref_tokens),
            "default_steps": int(default_steps),
            "contract": "flux2-klein-4b-edit.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_flux2_denoiser(
    transformer: Flux2Transformer2DModel,
    *,
    group_resolutions: tuple[tuple[int, int], ...],
    max_text_tokens: int,
    num_steps: int,
    vae_spatial_compression: int,
    max_ref_tokens: int,
) -> Flux2KleinDenoiser:
    return Flux2KleinDenoiser(
        transformer,
        width=group_resolutions[0][0],
        height=group_resolutions[0][1],
        text_seq_len=max_text_tokens,
        resolutions=group_resolutions,
        num_steps=num_steps,
        patch_size=PATCH_SIZE,
        vae_spatial_compression=vae_spatial_compression,
        max_ref_tokens=max_ref_tokens,
        ref_t_scale=REF_IMAGE_T_SCALE,
    )


@dataclass(frozen=True)
class Flux2EditRuntimeGraphs:
    """Allocated buffers, forwards, and signatures for unified FLUX.2-klein."""

    buffers: _Flux2EditExecutionBuffers
    forwards: dict[str, nn.Module]
    signatures: dict[str, GraphSignature]
    decode_resolutions: dict[str, DiffusionResolutionSpec]
    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]]
    graph_outputs: dict[str, list[dict[str, Any]]]
    patch_capacities: tuple[int, ...]
    text_buckets: tuple[int, ...]


def build_flux2_edit_contract_and_config(
    *,
    built: Flux2EditRuntimeGraphs,
    model_id: str,
    served_model_name: str,
    input_vocabulary: int,
    max_active: int,
    resolutions: Sequence[DiffusionResolutionSpec],
    max_text_tokens: int,
    max_ref_tokens: int,
    features_per_request: int,
    max_images: int,
    image_token_id: int,
    default_steps: int,
    frontend: dict[str, Any],
    assets: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Build Helios `server_config` (including `ModelContract`) for unified FLUX.2-klein T2I + Edit."""
    vision_sigs = {name: sig for name, sig in built.signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in built.signatures.items() if sig.kind.startswith("diffusion_")}

    vision_input_map = {
        "vision": contract_lib.vision_inputs((*built.buffers.vision_inputs.buffers(), "vision_feature_slot"))
    }
    diff_input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs("diffusion_denoise"),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", built.buffers.arena.layout.row_bytes)
    vision_contracts = contract_lib.graph_contracts(
        vision_sigs,
        vision_input_map,
        continuation=None,
        pending=None,
    )
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=continuation,
        rows=1,
        outputs=dict(built.graph_outputs),
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        vision=dict(
            features_per_request=int(features_per_request),
            max_images=int(max_images),
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=[int(c) for c in built.patch_capacities],
            feature_slots=int(built.buffers.vision_state.feature_slots),
        ),
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=qwen_image_frontend_contract(image_token_id=image_token_id),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=default_steps,
            min_steps=default_steps,
            max_steps=default_steps,
        ),
    )
    identity = _flux2_edit_identity(
        model_id=model_id,
        resolutions=resolutions,
        patch_capacities=built.patch_capacities,
        text_buckets=built.text_buckets,
        max_text_tokens=max_text_tokens,
        max_ref_tokens=max_ref_tokens,
        default_steps=default_steps,
    )
    return diffusion_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max(built.text_buckets),
        state_rows=built.buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=max_active,
        served_names=(served_model_name,),
    )


def build_flux2_edit_runtime_graph_modules(
    *,
    encode_stage: Flux2KleinTextEncoder,
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    resolutions: Sequence[DiffusionResolutionSpec],
    max_active: int,
    max_text_tokens: int,
    default_steps: int,
    prompt_dtype: torch.dtype,
    device: torch.device | str,
    core_storage: Any = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
    vae_canvases_small: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES_SMALL,
    max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    text_buckets: tuple[int, ...] | None = None,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    image_concurrency: int | None = None,
) -> Flux2EditRuntimeGraphs:
    """Allocate execution buffers and build `VISION`, `ENCODE`, `DENOISE`, and `DECODE` forwards."""
    torch_device = torch.device(device)
    patch_dim = int(transformer.config.in_channels)
    text_embed_dim = encode_stage.hidden_size
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities)))
    max_patches = resolved_patch_caps[-1]

    if text_buckets is None:
        edit_bucket = max_text_tokens + int(features_per_request) + 64
        resolved_text_buckets = tuple(sorted({int(max_text_tokens), int(edit_bucket)}))
    else:
        resolved_text_buckets = tuple(sorted(set(int(b) for b in text_buckets)))
    max_input_tokens = resolved_text_buckets[-1]

    image_slots = image_capacity(max_active, image_concurrency)
    max_out_patches = max(r.patch_tokens for r in resolutions)

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_text_tokens, text_embed_dim),
        latent_shape=(max_out_patches, patch_dim),
        prompt_dtype=prompt_dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("ref_latents", (max_ref_tokens, patch_dim), prompt_dtype),
            ("ref_grid", (2,), torch.int32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    buffers = _Flux2EditExecutionBuffers.allocate_edit(
        max_active=max_active,
        max_input_tokens=max_input_tokens,
        max_patches=max_patches,
        default_steps=default_steps,
        layout=layout,
        resolutions=resolutions,
        device=torch_device,
        prompt_dtype=prompt_dtype,
        max_ref_tokens=max_ref_tokens,
        patch_dim=patch_dim,
        image_slots=image_slots,
        core_storage=core_storage,
    )
    slots = buffers.slots
    vision_inputs = buffers.vision_inputs
    vision_state = buffers.vision_state

    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")

    for cap in reversed(resolved_patch_caps):
        name = f"vision_p{cap}"
        canvases = vae_canvases_small if (cap <= 1024 and vae_canvases_small) else vae_canvases
        forwards[name] = PreparedQwenVisionGeneration(
            Flux2KleinVisionEncoder(
                vae,
                patch_capacity=cap,
                vae_canvases=canvases,
                max_ref_tokens=max_ref_tokens,
                patch_size=PATCH_SIZE,
                vae_spatial_compression=vae_spatial_compression,
            )
            .to(torch_device)
            .eval(),
            vision_inputs,
            vision_state,
            completion_records=buffers.completion_records,
            frame_index=buffers.frame_index,
            submission_sequence=buffers.submission_sequence,
            slots=slots,
        )
        signatures[name] = GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=vision_input_fields,
            speculation_enabled=False,
        )

    for bucket in resolved_text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Flux2EditEncodeForward(
            encode_stage,
            buffers,
            token_capacity=bucket,
            max_text_tokens=max_text_tokens,
            features_per_request=features_per_request,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_EDIT_ENCODE_INPUTS,
        )

    for patch_tokens, group in resolutions_by_patches.items():
        name = f"denoise_b1_p{patch_tokens}"
        forwards[name] = _DenoiseGraphForward(
            _build_flux2_denoiser(
                transformer,
                group_resolutions=tuple((r.width, r.height) for r in group),
                max_text_tokens=max_text_tokens,
                num_steps=default_steps,
                vae_spatial_compression=vae_spatial_compression,
                max_ref_tokens=max_ref_tokens,
            )
            .to(torch_device)
            .eval(),
            buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
            max_text_tokens=max_text_tokens,
            text_embed_dim=text_embed_dim,
            prompt_dtype=prompt_dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=patch_tokens,
            inputs=DIFFUSION_DENOISE_INPUTS,
        )

    decode_resolutions: dict[str, DiffusionResolutionSpec] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_resolutions[name] = spec
        forwards[name] = _DecodeGraphForward(
            Flux2KleinDecoder(
                vae,
                width=spec.width,
                height=spec.height,
                vae_spatial_compression=vae_spatial_compression,
                squeeze_batch=False,
            )
            .to(torch_device)
            .eval(),
            buffers,
            resolution=spec,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=DIFFUSION_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.IMAGE_RGB_U8,
                default_variant=(index == 0),
            )
        ]

    return Flux2EditRuntimeGraphs(
        buffers=buffers,
        forwards=forwards,
        signatures=signatures,
        decode_resolutions=decode_resolutions,
        resolutions_by_patches=resolutions_by_patches,
        graph_outputs=graph_outputs,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_text_buckets,
    )


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for FLUX.2-klein-4B graph capture."""

    parameters: Flux2KleinParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Flux2KleinParameters):
            raise TypeError("FLUX.2-klein-4B PreparationConfig requires Flux2KleinParameters")


def declare_flux2_klein_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    include_vae_encoder: bool,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for FLUX.2-klein text encoder, transformer, and VAE."""
    roots: dict[str, object] = {
        "text_encoder": encode_stage,
        "transformer": transformer,
        "vae": vae,
        "vae_bn": vae.bn,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "transformer.time_guidance_embed": "transformer",
        "transformer.double_stream_modulation_img": "transformer",
        "transformer.double_stream_modulation_txt": "transformer",
        "transformer.single_stream_modulation": "transformer",
        "transformer.x_embedder": "transformer",
        "transformer.context_embedder": "transformer",
        "transformer.norm_out": "transformer",
        "transformer.proj_out": "transformer",
        "vae_bn.running_mean": "vae",
        "vae_bn.running_var": "vae",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if include_vae_encoder:
        components["vae.encoder"] = "vae"
        if getattr(vae, "quant_conv", None) is not None:
            components["vae.quant_conv"] = "vae"
    return declare_weights(
        roots,
        components=components,
        layers=("layers", "transformer_blocks", "single_transformer_blocks"),
    )


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: Flux2Transformer2DModel,
    vae: AutoencoderKLFlux2,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "black-forest-labs/FLUX.2-klein-4B",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_images: int = VISION_MAX_IMAGES,
    vae_canvases: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES,
    vae_canvases_small: tuple[tuple[int, int], ...] = VAE_REFERENCE_CANVASES_SMALL,
    max_ref_tokens: int = MAX_REF_LATENT_TOKENS,
    vae_spatial_compression: int = VAE_SPATIAL_COMPRESSION,
    out_layers: Sequence[int] = TEXT_OUT_LAYERS,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
) -> PreparedModel:
    """Capture FLUX.2-klein CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = int(transformer.config.in_channels)
    backbone = text_encoder.model if hasattr(text_encoder, "model") else text_encoder
    input_vocabulary = int(backbone.config.vocab_size)

    if params.enable_edits:
        image_token_id, video_token_id, vision_start_id, vision_end_id = extract_flux2_vision_token_ids(
            tokenizer_dir, vocab_size=input_vocabulary
        )
        encode_stage = Flux2KleinTextEncoder(
            text_encoder,
            out_layers=out_layers,
            pad_token_id=pad_token_id,
            image_token_id=image_token_id,
            vision_start_token_id=vision_start_id,
            vision_end_token_id=vision_end_id,
        )
    else:
        encode_stage = Flux2KleinTextEncoder(text_encoder, out_layers=out_layers, pad_token_id=pad_token_id)
        # Drop unused encoder submodules before persistent materialization and graph capture.
        vae.encoder = None
        vae.quant_conv = None

    text_embed_dim = encode_stage.hidden_size
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)
    move_module_persistent(encode_stage, device=torch_device, core_storage=core_storage)
    move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    encode_stage.eval()
    transformer.eval()
    vae.eval()

    if not params.enable_edits:
        frontend, assets = prepare_diffusion_frontend_and_assets(
            tokenizer_dir,
            prompt_encoder=params.prompt_encoder,
            chat_template_override=FLUX2_KLEIN_CHAT_TEMPLATE,
        )
        if text_buckets is None:
            resolved_text_buckets = (max_text_tokens,)
        else:
            resolved_text_buckets = tuple(sorted({int(b) for b in text_buckets}))
            if resolved_text_buckets != (max_text_tokens,):
                raise ValueError(
                    f"T2I-only FLUX.2-klein requires text_buckets=({max_text_tokens},), got {text_buckets!r}"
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
            denoise_builder=lambda _pt, grp: _build_flux2_denoiser(
                transformer,
                group_resolutions=grp,
                max_text_tokens=max_text_tokens,
                num_steps=params.steps,
                vae_spatial_compression=vae_spatial_compression,
                max_ref_tokens=0,
            ),
            decode_builder=lambda spec: Flux2KleinDecoder(
                vae,
                width=spec.width,
                height=spec.height,
                vae_spatial_compression=vae_spatial_compression,
                squeeze_batch=False,
            ),
            frontend=frontend,
            assets=assets,
            device=config.device,
            prompt_dtype=config.dtype,
            text_buckets=resolved_text_buckets,
            core_storage=core_storage,
            retain_graphs=bool(config.retain_graphs or core_storage is not None),
            headroom_bytes=config.headroom_bytes,
            extra_resources=(transformer, vae),
            rebuild_weights=declare_flux2_klein_weights(
                encode_stage, transformer, vae, include_vae_encoder=False
            ),
        )

    built = build_flux2_edit_runtime_graph_modules(
        encode_stage=encode_stage,
        transformer=transformer,
        vae=vae,
        resolutions=resolutions,
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        default_steps=params.steps,
        prompt_dtype=config.dtype,
        device=torch_device,
        core_storage=core_storage,
        patch_capacities=patch_capacities,
        features_per_request=features_per_request,
        vae_canvases=vae_canvases,
        vae_canvases_small=vae_canvases_small,
        max_ref_tokens=max_ref_tokens,
        text_buckets=text_buckets,
        vae_spatial_compression=vae_spatial_compression,
        image_concurrency=params.vision.image_concurrency,
    )

    buffers = built.buffers
    arena = buffers.arena
    vision_inputs = buffers.vision_inputs
    vision_state = buffers.vision_state

    buffer_dict = buffers.as_buffer_dict()
    register_numeric_buffers(
        [*buffer_dict.values(), *vision_state.numeric_tensors()],
        core_storage=core_storage,
    )
    register_module_numeric_buffers(
        [
            encode_stage,
            transformer,
            vae,
            *built.forwards.values(),
        ],
        core_storage=core_storage,
    )

    def _seed_for_graph(graph_name: str) -> None:
        sig = built.signatures[graph_name]
        if sig.kind == "vision":
            buffers.frame_index.fill_(0)
            buffers.submission_sequence.fill_(1)
            vision_inputs.seed_for_capture(sig.token_capacity)
            vision_state.feature_slot.fill_(0)
            return

        seed_diffusion_graph_buffers(
            buffers,
            graph_name=graph_name,
            signature=sig,
            resolutions=resolutions,
            resolutions_by_patches=built.resolutions_by_patches,
            decode_resolutions=built.decode_resolutions,
            text_buckets=built.text_buckets,
            steps=params.steps,
        )
        buffers.prefill_positions.zero_()
        buffers.vision_token_indices.fill_(-1)
        vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "has_ref_image").fill_(0)
        arena.slot_view(1, "ref_grid").fill_(1)

    ordered_forwards = sorted(
        built.forwards.items(),
        key=lambda item: diffusion_capture_sort_key(item[0], built.signatures, built.decode_resolutions),
    )
    gc.collect()
    torch.cuda.empty_cache()

    graphs, stream, graph_pool = capture_prepared_graphs(
        ordered_forwards,
        seed_for_graph=_seed_for_graph,
        torch_device=torch_device,
        core_storage=core_storage,
        retain_graphs=bool(config.retain_graphs or core_storage is not None),
    )
    with torch.no_grad(), torch.cuda.device(torch_device):
        arena.backing.zero_()
        vision_state.clear()
        vision_inputs.vision_slot.fill_(-1)
        buffers.completion_records.zero_()
        for rgb_buf in buffers.rgb_outputs.values():
            rgb_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_flux2_edit_frontend_and_assets(
        tokenizer_dir,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        prompt_encoder=params.prompt_encoder,
    )
    server_config = build_flux2_edit_contract_and_config(
        built=built,
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        resolutions=resolutions,
        max_text_tokens=max_text_tokens,
        max_ref_tokens=max_ref_tokens,
        features_per_request=features_per_request,
        max_images=max_images,
        image_token_id=image_token_id,
        default_steps=params.steps,
        frontend=frontend,
        assets=assets,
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
        "state_rows": buffers.slots,
        "state_row_bytes": arena.layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": built.buffers.vision_state.feature_slots,
        "vision_vae_bytes": vision_state.vae_latents.nbytes,
        "rgb_output_bytes": sum(t.nbytes for t in buffers.rgb_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "resolutions": [spec.label for spec in resolutions],
        "text_buckets": list(built.text_buckets),
        "vision_patch_capacities": list(built.patch_capacities),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_flux2_klein_weights(
        encode_stage, transformer, vae, include_vae_encoder=True
    )

    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=built.signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=built.forwards,
        export_zero_ranges=buffers.zero_ranges(),
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            encode_stage,
            transformer,
            vae,
            built.forwards,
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
    model_id: str = "black-forest-labs/FLUX.2-klein-4B",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Stream FLUX.2-klein-4B BF16 weights from `snapshot` and capture unified or T2I-only CUDA graphs."""
    del progress
    snapshot_path = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    text_encoder, transformer, vae = load_flux2_klein_components(
        snapshot_path,
        device=torch_device,
        dtype=config.dtype,
        include_vae_encoder=params.enable_edits,
        core_storage=core_storage,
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
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        pad_token_id=_resolve_pad_token_id(snapshot_path),
    )
