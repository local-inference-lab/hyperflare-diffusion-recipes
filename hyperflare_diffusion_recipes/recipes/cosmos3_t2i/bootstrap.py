# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and streaming online MXFP8 loader for Cosmos3 omni cores.

Prepares one unified single-GPU `PreparedModel` combining:
- Autoregressive text graphs (`init_b*`, `restore_b*`, `snapshot_b*`, `resume_b*`,
  `prefill_t*`, `decode_b*`) over dynamic `STATE_ROWS` continuation storage and
  `KV_PAGES` BF16 paged KV caches, emitting `TEXT_TOKENS` and `LOGPROBS`.
- Diffusion image graphs (`encode_b1_t*`, `denoise_b1_p*`, `decode_b1_{W}x{H}`) over
  a fixed-size `diffusion_state_pool` and dedicated diffusion input buffers, emitting
  `IMAGE_RGB_U8`.

Both graph families share one resident copy of `embed_tokens`, the 64-layer
`Cosmos3OmniTransformer` (MXFP8 attention/MLP linears or BF16), `norm`, `lm_head`,
and `AutoencoderKLWan` decoder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields as dataclass_fields
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3OmniTransformer
from ignition.components.capacity import batch_capacities, prefill_capacities, request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import ParameterContext
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    PromptEncoder,
    frontend_assets,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.omni_text import (
    OmniTextPool,
    PreparedTextBatch,
    PreparedTextGeneration,
    PreparedTextMaintenance,
    PreparedTextResume,
    TextBatchInputs,
    continuation_layout,
    page_bytes,
)
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    _DenoiseGraphForward,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import diffusion_text_buckets
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.model import (
    Cosmos3DistilledDenoiser,
    Cosmos3TextDecoder,
    Cosmos3TextPrefixEncoder,
    Cosmos3WanDecoder,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import (
    DEFAULT_CONTEXT,
    DEFAULT_QUANTIZATION,
    DISTILLED_SIGMAS,
    FIXED_DISTILLED_STEPS,
    PAGE_TOKENS,
    QUANTIZATION_CHOICES,
    RECIPE,
    SYSTEM_PROMPT_IMAGE,
    VAE_SPATIAL_COMPRESSION,
    Cosmos3T2IParameters,
)

_COSMOS3_QUANTIZED_ATTN_PROJS = frozenset(
    {"to_q", "to_k", "to_v", "to_out", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"}
)
_COSMOS3_QUANTIZED_MLP_PROJS = frozenset({"gate_proj", "up_proj", "down_proj"})
_UNUSED_OMNI_ATTRS = (
    "audio_proj_in",
    "audio_proj_out",
    "audio_modality_embed",
    "action_proj_in",
    "action_proj_out",
    "action_modality_embed",
)

_OMNI_DIFFUSION_ENCODE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_token_ids",
    "diffusion_query_lengths",
)
_OMNI_DIFFUSION_DENOISE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
    "diffusion_step_index",
)
_OMNI_DIFFUSION_DECODE_INPUTS: tuple[str, ...] = (
    "diffusion_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "diffusion_sampling_seed",
    "image_width",
    "image_height",
    "diffusion_step_count",
)
_MESSAGE_END_EMIT_PATTERN = re.compile(r"(<\|im_end\|>\\n['\"]\s*-?\}\})")


def is_cosmos3_quantized_linear_name(module_name: str) -> bool:
    """Return True when `module_name` identifies a Cosmos3 decoder-layer attention or MLP linear."""
    parts = module_name.split(".")
    if len(parts) != 4 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    if parts[2] == "self_attn":
        return parts[3] in _COSMOS3_QUANTIZED_ATTN_PROJS
    if parts[2] in ("mlp", "mlp_moe_gen"):
        return parts[3] in _COSMOS3_QUANTIZED_MLP_PROJS
    return False


def _is_unused_cosmos3_key(key: str) -> bool:
    """Return True for audio and action weights excluded from text+image omni serving."""
    return key.startswith(("audio_", "action_"))


def _strip_unused_omni_submodules(transformer: Cosmos3OmniTransformer) -> None:
    """Delete audio and action submodules while retaining `norm` and `lm_head`."""
    for attr in _UNUSED_OMNI_ATTRS:
        if hasattr(transformer, attr):
            delattr(transformer, attr)


def _materialize_tensor(
    cpu_tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
) -> torch.Tensor:
    """Copy a CPU tensor to `device` in `dtype`, using packed persistent storage when exporting."""
    src = cpu_tensor.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(src.shape, dtype, device)
        dst.copy_(src)
        return dst
    return src.to(device=device)


def _materialize_rotary_inv_freq(
    transformer: Cosmos3OmniTransformer,
    *,
    device: torch.device,
    core_storage: Any,
) -> None:
    """Populate the non-persistent FP32 `rotary_emb.inv_freq` buffer on `device`."""
    cfg = transformer.config
    head_dim = int(cfg.head_dim)
    rope_theta = float(cfg.rope_theta)
    inv_freq_cpu = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_freq = _materialize_tensor(inv_freq_cpu, device=device, dtype=torch.float32, core_storage=core_storage)
    transformer.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)


def _discover_safetensors_shards(transformer_dir: Path) -> list[Path]:
    """Resolve ordered safetensors shard paths inside a Diffusers component directory."""
    index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        if not shard_names:
            raise FileNotFoundError(f"safetensors index {index_path} lists no weight shards")
        shards = [transformer_dir / name for name in shard_names]
        missing = [str(p) for p in shards if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing transformer safetensors shard(s): {missing}")
        return shards

    single_file = transformer_dir / "diffusion_pytorch_model.safetensors"
    if single_file.is_file():
        return [single_file]

    discovered = sorted(transformer_dir.glob("*.safetensors"))
    if not discovered:
        raise FileNotFoundError(f"no .safetensors files found in {transformer_dir}")
    return discovered


def _workspace_initial_bytes(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    head_dim: int,
    max_tokens: int,
) -> int:
    """Size the shared `MXFP8WorkspacePool` to cover all text and diffusion GEMM shapes without reallocation."""
    max_k = max(int(hidden_size), int(intermediate_size), int(num_attention_heads) * int(head_dim))
    if max_k >= 4096:
        return max(64 << 20, int(max_tokens) * max_k * 2)
    return max(4 << 20, int(max_tokens) * max_k * 4)


def _move_module_persistent(
    module: nn.Module,
    *,
    device: torch.device,
    core_storage: Any,
    skip_resident: bool = False,
) -> None:
    """Materialize every parameter and buffer of `module` onto `device` (in persistent storage when exporting)."""
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            if skip_resident and param.device == device:
                continue
            dst = _materialize_tensor(param.data, device=device, dtype=param.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            if skip_resident and buf.device == device:
                continue
            sub._buffers[name] = _materialize_tensor(buf.data, device=device, dtype=buf.dtype, core_storage=core_storage)


def declare_cosmos3_weights(
    transformer: nn.Module,
    vae: nn.Module,
    *,
    vision_encoder: nn.Module | None = None,
) -> Any:
    """Declare semantic prepared-weight groups for Cosmos3 transformer, Wan VAE decoder, and optional vision encoder."""
    roots: dict[str, object] = {
        "transformer": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "transformer.embed_tokens": "embedding",
        "transformer.norm": "norm",
        "transformer.lm_head": "head",
        "transformer.proj_in": "diffusion",
        "transformer.proj_out": "diffusion",
        "transformer.norm_moe_gen": "diffusion",
        "transformer.time_embedder": "diffusion",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if vision_encoder is not None:
        roots["vision_encoder"] = vision_encoder
        components["vision_encoder"] = "vision"
    return declare_weights(roots, components=components, layers=("layers",))


def load_cosmos3_transformer_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    workspace_pool: MXFP8WorkspacePool | None = None,
    core_storage: Any = None,
) -> Cosmos3OmniTransformer:
    """Stream `Cosmos3OmniTransformer` shards from CPU directly into single-GPU MXFP8 or BF16 storage.

    Constructs the module graph on the `meta` device, drops only audio (`audio_*`) and
    action (`action_*`) heads while keeping `norm` and `lm_head` for autoregressive text
    generation, then streams safetensors shards one tensor at a time. When
    `quantization == "mxfp8"`, every decoder-layer understanding and generation attention/MLP
    `nn.Linear` is replaced immediately with `MXFP8Linear` while `embed_tokens`, `norm`,
    `lm_head`, `proj_in`, `proj_out`, and `norm_moe_gen` remain BF16 and `time_embedder`
    remains FP32.
    """
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    if quantization == "mxfp8" and workspace_pool is None:
        raise ValueError("load_cosmos3_transformer_streaming requires workspace_pool when quantization='mxfp8'")

    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Cosmos3 transformer config: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config = dict(raw_config)
    model_config["action_gen"] = False
    model_config["sound_gen"] = False
    if not model_config.get("rope_axes_dim"):
        rope_scaling = model_config.get("rope_scaling")
        if isinstance(rope_scaling, dict) and rope_scaling.get("mrope_section"):
            model_config["rope_axes_dim"] = list(rope_scaling["mrope_section"])

    torch_device = torch.device(device)
    with torch.device("meta"):
        transformer = Cosmos3OmniTransformer.from_config(model_config)
    _strip_unused_omni_submodules(transformer)
    _materialize_rotary_inv_freq(transformer, device=torch_device, core_storage=core_storage)

    shards = _discover_safetensors_shards(directory)
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if _is_unused_cosmos3_key(key):
                    continue
                if "." in key:
                    module_path, attr_name = key.rsplit(".", 1)
                else:
                    module_path, attr_name = "", key

                if quantization == "mxfp8" and is_cosmos3_quantized_linear_name(module_path):
                    parent_path, _, linear_attr = module_path.rpartition(".")
                    parent_mod = transformer.get_submodule(parent_path) if parent_path else transformer
                    target_mod = getattr(parent_mod, linear_attr)
                    cpu_tensor = reader.get_tensor(key)

                    if attr_name == "weight":
                        if not isinstance(target_mod, nn.Linear):
                            raise RuntimeError(
                                f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}"
                            )
                        if tuple(cpu_tensor.shape) != tuple(target_mod.weight.shape):
                            raise RuntimeError(
                                f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                                f"model expects {tuple(target_mod.weight.shape)}"
                            )
                        quantized = MXFP8Linear.from_bf16_tensor(
                            cpu_tensor,
                            bias=None,
                            workspace_pool=workspace_pool,
                            core_storage=core_storage,
                        )
                        del cpu_tensor
                        deferred_bias = pending_biases.pop(module_path, None)
                        if deferred_bias is not None:
                            quantized.bias = nn.Parameter(deferred_bias, requires_grad=False)
                        setattr(parent_mod, linear_attr, quantized)
                        continue

                    if attr_name == "bias":
                        bias_tensor = _materialize_tensor(
                            cpu_tensor, device=torch_device, dtype=torch.bfloat16, core_storage=core_storage
                        )
                        del cpu_tensor
                        if isinstance(target_mod, MXFP8Linear):
                            target_mod.bias = nn.Parameter(bias_tensor, requires_grad=False)
                        else:
                            pending_biases[module_path] = bias_tensor
                        continue

                owner = transformer.get_submodule(module_path) if module_path else transformer
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(f"unexpected checkpoint parameter {key!r} not present on Cosmos3OmniTransformer")

                cpu_tensor = reader.get_tensor(key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                param_dtype = torch.float32 if key.startswith("time_embedder.") else dtype
                materialized = _materialize_tensor(
                    cpu_tensor,
                    device=torch_device,
                    dtype=param_dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized linear bias keys arrived without matching weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in transformer.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in transformer.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on Cosmos3OmniTransformer: "
            f"params={meta_params}, buffers={meta_buffers}"
        )

    transformer.eval()
    return transformer


def annotate_qwen3_chat_template(template: str) -> str:
    """Insert Helios `{%- mark -%}` message-boundary annotations after every `<|im_end|>\\n` turn."""
    if "{%- mark -%}" in template or "{% mark %}" in template:
        return template
    annotated, count = _MESSAGE_END_EMIT_PATTERN.subn(r"\1{%- mark -%}", template)
    if count == 0:
        raise ValueError("Qwen3 chat template lacks `<|im_end|>\\n` message boundaries for Helios mark annotation")
    return annotated


def load_cosmos3_chat_template(tokenizer_dir: str | Path) -> str:
    """Load the genuine Qwen3 chat template from a Cosmos3 tokenizer or checkpoint directory."""
    tok_path = Path(tokenizer_dir)
    jinja_file = tok_path / "chat_template.jinja"
    if jinja_file.is_file():
        return jinja_file.read_text(encoding="utf-8")
    for candidate in (tok_path / "chat_template.json", tok_path.parent / "chat_template.json"):
        if candidate.is_file():
            raw = json.loads(candidate.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(raw, str) and raw:
                return raw
    cfg_file = tok_path / "tokenizer_config.json"
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8")).get("chat_template")
        if isinstance(raw, str) and raw:
            return raw
    raise FileNotFoundError(
        f"no Qwen3 chat template found in {tok_path} (checked chat_template.jinja, chat_template.json, tokenizer_config.json)"
    )


def extract_cosmos3_diffusion_splice_ids(tokenizer_dir: str | Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Extract constant `(prefix_ids, suffix_ids)` spliced in-graph during `DIFFUSION_ENCODE`.

    `prefix_ids` encodes `<|im_start|>system\\n{SYSTEM_PROMPT_IMAGE}<|im_end|>\\n` and
    `suffix_ids` holds `(<|im_end|>, <|vision_start|>)`, reproducing
    `Cosmos3OmniPipeline.tokenize_prompt` when Helios renders standard Qwen3 chat prompts.
    """
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    prefix_text = f"<|im_start|>system\n{SYSTEM_PROMPT_IMAGE}<|im_end|>\n"
    prefix_ids = tuple(int(tok) for tok in tokenizer.encode(prefix_text, add_special_tokens=False).ids)
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    vision_start_id = tokenizer.token_to_id("<|vision_start|>")
    if im_end_id is None or vision_start_id is None:
        raise ValueError(
            f"Cosmos3 tokenizer at {tok_path} must define `<|im_end|>` and `<|vision_start|>` tokens"
        )
    if not prefix_ids:
        raise ValueError(f"Cosmos3 image system prefix encoded to empty token sequence in {tok_path}")
    return prefix_ids, (int(im_end_id), int(vision_start_id))


def _resolve_eos_token_ids(tokenizer_dir: str | Path, *, vocab_size: int) -> list[int]:
    """Resolve distinct in-vocabulary EOS token IDs from `generation_config.json` and `tokenizer_config.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))
    eos_ids: list[int] = []

    for gen_cfg_path in (tok_path.parent / "generation_config.json", tok_path / "generation_config.json"):
        if gen_cfg_path.is_file():
            raw_eos = json.loads(gen_cfg_path.read_text(encoding="utf-8")).get("eos_token_id")
            if isinstance(raw_eos, int):
                eos_ids.append(raw_eos)
            elif isinstance(raw_eos, list):
                eos_ids.extend(int(v) for v in raw_eos if isinstance(v, int))
            break

    tok_cfg_path = tok_path / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        eos_token = tok_cfg.get("eos_token")
        if isinstance(eos_token, dict):
            eos_token = eos_token.get("content")
        if isinstance(eos_token, str):
            tok_id = tokenizer.token_to_id(eos_token)
            if tok_id is not None:
                eos_ids.append(int(tok_id))

    deduped = [tok for tok in dict.fromkeys(eos_ids) if 0 <= tok < vocab_size]
    if not deduped or len(deduped) > 8:
        raise ValueError(f"Cosmos3 requires 1..8 valid EOS token IDs in [0, {vocab_size}), resolved {deduped!r}")
    return deduped


def _module_tensor_bytes(module: nn.Module) -> int:
    """Count unique resident device bytes owned by parameters, buffers, and MXFP8 weight tensors."""
    seen: set[int] = set()
    total = 0

    def add(tensor: Any) -> None:
        nonlocal total
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta or tensor.numel() == 0:
            return
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr and ptr not in seen:
            seen.add(ptr)
            total += int(storage.nbytes())

    for p in module.parameters():
        add(p)
    for b in module.buffers():
        add(b)
    for sub in module.modules():
        if isinstance(sub, MXFP8Linear):
            for t in sub.numeric_tensors():
                if t is not sub.workspace_pool.buffer:
                    add(t)
    return total


def _estimate_decode_weight_bytes(transformer: Cosmos3OmniTransformer) -> int:
    """Count resident bytes read per text decode token across understanding layers, `norm`, and `lm_head`."""
    seen: set[int] = set()
    total = 0

    def add_module(mod: nn.Module) -> None:
        nonlocal total
        for p in mod.parameters():
            if not p.is_meta and p.numel() > 0:
                storage = p.untyped_storage()
                ptr = storage.data_ptr()
                if ptr and ptr not in seen:
                    seen.add(ptr)
                    total += int(storage.nbytes())
        for sub in mod.modules():
            if isinstance(sub, MXFP8Linear):
                for t in sub.numeric_tensors():
                    if t is not sub.workspace_pool.buffer and t.numel() > 0:
                        storage = t.untyped_storage()
                        ptr = storage.data_ptr()
                        if ptr and ptr not in seen:
                            seen.add(ptr)
                            total += int(storage.nbytes())

    for layer in transformer.layers:
        add_module(layer.input_layernorm)
        attn = layer.self_attn
        for attr in ("to_q", "to_k", "to_v", "norm_q", "norm_k", "to_out"):
            add_module(getattr(attn, attr))
        add_module(layer.post_attention_layernorm)
        add_module(layer.mlp)
    add_module(transformer.norm)
    add_module(transformer.lm_head)
    return total


@dataclass(frozen=True)
class _OmniDiffusionBuffers:
    """Dedicated diffusion input/state buffers sharing frame, sequence, slot, and completion buffers with text."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    diffusion_state_rows: torch.Tensor
    diffusion_token_ids: torch.Tensor
    diffusion_query_lengths: torch.Tensor
    diffusion_sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    arena: DiffusionStateArena
    rgb_outputs: dict[str, torch.Tensor]

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def denoise_view(self) -> DiffusionExecutionBuffers:
        """Bind the shared denoise forward to the image pool, not the text continuation rows."""
        return DiffusionExecutionBuffers(
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            completion_records=self.completion_records,
            request_state_rows=self.diffusion_state_rows,
            row_slot_ids=self.row_slot_ids,
            row_generations=self.row_generations,
            live_rows=self.live_rows,
            sampling_seed=self.diffusion_sampling_seed,
            image_width=self.image_width,
            image_height=self.image_height,
            diffusion_step_count=self.diffusion_step_count,
            diffusion_step_index=self.diffusion_step_index,
            token_ids=self.diffusion_token_ids,
            query_lengths=self.diffusion_query_lengths,
            arena=self.arena,
            rgb_outputs=self.rgb_outputs,
        )

    def as_diffusion_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "diffusion_state_pool": self.arena.backing,
            "diffusion_memory_capacity": self.arena.memory_capacity,
            "diffusion_state_rows": self.diffusion_state_rows,
            "diffusion_token_ids": self.diffusion_token_ids,
            "diffusion_query_lengths": self.diffusion_query_lengths,
            "diffusion_sampling_seed": self.diffusion_sampling_seed,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
        }
        result.update(self.rgb_outputs)
        return result


def _resolve_active_diffusion_rows(
    buffers: _OmniDiffusionBuffers,
    *,
    batch_capacity: int,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slots = buffers.slots
    slot_ids = buffers.row_slot_ids[:batch_capacity].to(torch.long)
    safe_slots = slot_ids.clamp(0, slots - 1)
    state_rows = buffers.diffusion_state_rows.index_select(0, safe_slots).squeeze(1).to(torch.long)
    live = buffers.live_rows[0].to(torch.long)
    limit = buffers.arena.memory_capacity[0].to(torch.long)
    active = (
        (row_indices < live)
        & (slot_ids >= 0)
        & (slot_ids < slots)
        & (state_rows > 0)
        & (state_rows < limit)
    )
    safe_state_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_state_rows, active.to(torch.int32)


class _OmniDiffusionEncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable with in-graph prompt splicing."""

    def __init__(
        self,
        encoder: Cosmos3TextPrefixEncoder,
        buffers: _OmniDiffusionBuffers,
        *,
        token_capacity: int,
        max_text_tokens: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.diff_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.max_text_tokens = int(max_text_tokens)
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False
        )
        self.register_buffer("zero_token", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        state_rows, _, active_i32 = _resolve_active_diffusion_rows(
            self.diff_buffers, batch_capacity=1, row_indices=self.row_indices
        )
        raw_length = self.diff_buffers.diffusion_query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = self.diff_buffers.diffusion_token_ids[: self.token_capacity].to(torch.long)
        valid_tokens = self.token_positions < raw_length
        input_ids = torch.where(valid_tokens, raw_ids, self.zero_token).unsqueeze(0)

        encoded = self.encoder(input_ids, text_length=raw_length).to(dtype=self.prompt_dtype)
        effective_length = self.encoder.effective_text_length(
            raw_length, token_capacity=self.token_capacity
        ).reshape(1, 1)

        if encoded.shape[1] < self.max_text_tokens:
            pad_len = self.max_text_tokens - encoded.shape[1]
            pad = torch.zeros((1, pad_len, *encoded.shape[2:]), dtype=self.prompt_dtype, device=encoded.device)
            prompt_embeds = torch.cat((encoded, pad), dim=1).contiguous()
        else:
            prompt_embeds = encoded[:, : self.max_text_tokens].contiguous()

        seed = self.diff_buffers.diffusion_sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=encoded.device)

        self.diff_buffers.arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, active_i32, allow_zero=False)
        self.diff_buffers.arena.scatter_region("text_length", effective_length, state_rows, active_i32, allow_zero=False)
        self.diff_buffers.arena.scatter_region("step_index", zero_step, state_rows, active_i32, allow_zero=False)
        self.diff_buffers.arena.scatter_region("seed", seed, state_rows, active_i32, allow_zero=False)

        write_diffusion_completion(
            completion_records=self.diff_buffers.completion_records,
            frame_index=self.diff_buffers.frame_index,
            submission_sequence=self.diff_buffers.submission_sequence,
            row_slot_ids=self.diff_buffers.row_slot_ids,
            row_generations=self.diff_buffers.row_generations,
            live_rows=self.diff_buffers.live_rows,
            consumed_tokens=self.diff_buffers.diffusion_query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _DenoiseFromTokenIds(nn.Module):
    """Rebuild KV from already spliced IDs for all submitted rows in one encoder call."""

    def __init__(self, encoder: Cosmos3TextPrefixEncoder, denoiser: Cosmos3DistilledDenoiser) -> None:
        super().__init__()
        self.encoder = encoder
        self.denoiser = denoiser

    def forward(self, latents, token_ids, step_index, *, text_length, **kwargs):
        prefix = self.encoder(token_ids, text_length=text_length)
        return self.denoiser(latents, prefix, step_index, text_length=text_length, **kwargs)


class _OmniDiffusionDenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable over `diffusion_state_pool`."""

    def __init__(
        self,
        denoiser: Cosmos3DistilledDenoiser,
        buffers: _OmniDiffusionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.diff_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype
        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def graphs(self, params: Cosmos3T2IParameters):
        """Keep the single-image capture and share its weights across wider variants."""
        if params.max_denoise_batch > 1:
            buffers = self.diff_buffers.denoise_view()
            prompt = buffers.arena.layout.region("prompt_embeds")
            encoder = getattr(self, "prefix_encoder", None)
            denoiser = self.denoiser if encoder is None else _DenoiseFromTokenIds(encoder, self.denoiser)

        for batch in params.denoise_batches:
            forward = self if batch == 1 else _DenoiseGraphForward(
                denoiser,
                buffers,
                batch_capacity=batch,
                patch_tokens=self.patch_tokens,
                patch_dim=self.patch_dim,
                prompt_dtype=prompt.dtype,
            )
            yield f"denoise_b{batch}_p{self.patch_tokens}", forward, GraphSignature(
                kind="diffusion_denoise",
                batch_capacity=batch,
                token_capacity=self.patch_tokens,
                inputs=_OMNI_DIFFUSION_DENOISE_INPUTS,
            )

    def forward(self) -> None:
        device = self.diff_buffers.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_diffusion_rows(
            self.diff_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        text_length = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty((1, self.patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        self.diff_buffers.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        self.diff_buffers.arena.gather_region("text_length", safe_state_rows, text_length)
        self.diff_buffers.arena.gather_region("latents", safe_state_rows, stored_latents)

        active = active_i32.bool()
        step_index = torch.where(active, self.diff_buffers.diffusion_step_index[:1], 0)
        seed = self.diff_buffers.diffusion_sampling_seed[:1]
        initial_noise = self.noise(seed)
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)

        next_latents = self.denoiser(
            current_latents,
            prompt_embeds,
            step_index,
            text_length=text_length.reshape(1),
            image_width=self.diff_buffers.image_width[:1],
            image_height=self.diff_buffers.image_height[:1],
            seed=seed,
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        self.diff_buffers.arena.scatter_region("latents", next_latents, state_rows, active_i32, allow_zero=False)
        self.diff_buffers.arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=self.diff_buffers.completion_records,
            frame_index=self.diff_buffers.frame_index,
            submission_sequence=self.diff_buffers.submission_sequence,
            row_slot_ids=torch.where(active, self.diff_buffers.row_slot_ids[:1], -1),
            row_generations=self.diff_buffers.row_generations,
            live_rows=self.diff_buffers.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _OmniDiffusionDecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable writing into `rgb_output_{W}x{H}`."""

    def __init__(
        self,
        decoder: Cosmos3WanDecoder,
        buffers: _OmniDiffusionBuffers,
        *,
        resolution: DiffusionResolutionSpec,
        patch_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.diff_buffers = buffers
        self.resolution = resolution
        self.patch_dim = int(patch_dim)
        self.rgb_output = buffers.rgb_outputs[resolution.output_buffer_name]
        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        device = self.diff_buffers.frame_index.device
        _, safe_state_rows, _ = _resolve_active_diffusion_rows(
            self.diff_buffers, batch_capacity=1, row_indices=self.row_indices
        )

        latents = torch.empty(
            (1, self.resolution.patch_tokens, self.patch_dim), dtype=torch.float32, device=device
        )
        self.diff_buffers.arena.gather_region("latents", safe_state_rows, latents)
        rgb = self.decoder(latents)
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        self.rgb_output.copy_(rgb)

        step_count = self.diff_buffers.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=self.diff_buffers.completion_records,
            frame_index=self.diff_buffers.frame_index,
            submission_sequence=self.diff_buffers.submission_sequence,
            row_slot_ids=self.diff_buffers.row_slot_ids,
            row_generations=self.diff_buffers.row_generations,
            live_rows=self.diff_buffers.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _omni_diffusion_contract_inputs(kind: str) -> dict[str, dict[str, Any]]:
    """Build semantic `ValueBinding` descriptors for dedicated omni diffusion input buffers."""
    b = contract_lib.binding
    values = [
        b("diffusion_state_rows", pb.LIVE_STATE_ROWS, pb.REQUEST_ROW),
        b("row_slot_ids", pb.REQUEST_SLOT, padding=-1),
        b("row_generations", pb.REQUEST_GENERATION),
        b("live_rows", pb.LIVE_ROWS, pb.SCALAR),
        b("diffusion_sampling_seed", pb.SAMPLING_SEED),
        b("image_width", pb.IMAGE_WIDTH),
        b("image_height", pb.IMAGE_HEIGHT),
        b("diffusion_step_count", pb.DIFFUSION_STEP_COUNT),
    ]
    if kind == "diffusion_encode":
        values.extend(
            (
                b("diffusion_token_ids", pb.PROMPT_TOKEN, pb.PACKED_TOKEN),
                b("diffusion_query_lengths", pb.QUERY_LENGTH),
            )
        )
    elif kind == "diffusion_denoise":
        values.append(b("diffusion_step_index", pb.DIFFUSION_STEP_INDEX))
    return {entry["buffer"]: entry for entry in values}


def _cosmos3_checkpoint_encoding(name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> contract_lib.CodecEncoding:
    """Lossless checkpoint codec encoding for Cosmos3 BF16 KV planes and continuation fields."""
    base = name.removeprefix("cache.")
    if str(dtype) == "torch.uint8" and base.endswith((".key", ".value")):
        return contract_lib.CodecEncoding.BFLOAT16
    return contract_lib.default_field_encoding(name, dtype, shape)


def _cosmos3_omni_frontend_contract(
    *,
    image_token_id: int | None = None,
) -> dict[str, Any]:
    """Qwen3-VL chat and tagged-JSON tool-calling `FrontendContract` with optional Qwen vision."""
    vision_enabled = image_token_id is not None
    return dict(
        tools=dict(
            kind=pb.TAGGED_JSON,
            wrapping_newlines=0,
            tag_separator="",
            open="<tool_call>",
            close="</tool_call>",
        ),
        reasoning=None,
        image_preparation=pb.QWEN_IMAGE_PREPARATION if vision_enabled else None,
        image_layout=pb.QWEN_IMAGE_LAYOUT if vision_enabled else None,
        position_dimensions=3 if vision_enabled else 0,
        rejected_tokens=[],
        assistant_marker="<|im_start|>assistant\n",
        message_end_markers=["<|im_end|>"],
        prefix_boundary=contract_lib.prefix_boundary(
            ["system", "developer"],
            append_role="user",
            minimum_messages=0,
            required_start="<|im_start|>system\n",
            required_marker="<|im_end|>",
        ),
        image_tokens=dict(feature_token=int(image_token_id), span=None) if vision_enabled else None,
    )


def _cosmos3_omni_identity(
    *,
    model_id: str,
    cfg: Any,
    quantization: str,
    max_denoise_batch: int = 1,
    resolutions: Sequence[DiffusionResolutionSpec],
    context: int,
    prefill_chunk: int,
    max_text_tokens: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.head_dim),
            "vocab_size": int(cfg.vocab_size),
            "quantization": quantization,
            **({"max_denoise_batch": max_denoise_batch} if max_denoise_batch > 1 else {}),
            "resolutions": [[r.width, r.height, r.patch_tokens] for r in resolutions],
            "steps": FIXED_DISTILLED_STEPS,
            "context": int(context),
            "prefill_chunk": int(prefill_chunk),
            "max_text_tokens": int(max_text_tokens),
            "page_tokens": PAGE_TOKENS,
            "contract": "cosmos3-omni.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _reset_request_state(requests: DeviceRequestState) -> None:
    """Restore `DeviceRequestState` to clean post-preparation defaults."""
    requests.generation.zero_()
    requests.consumed_tokens.zero_()
    requests.generated_tokens.zero_()
    requests.pending_token.fill_(-1)
    requests.status.zero_()
    requests.error_code.zero_()
    requests.seed.zero_()
    requests.rng_counter.zero_()
    requests.histogram.zero_()
    requests.parameters.zero_()
    requests.top_k.zero_()
    requests.max_new_tokens.zero_()
    requests.eos_token_ids.fill_(-1)
    requests.eos_count.zero_()
    requests.grammar_mask.fill_(-1)
    requests.grammar_enabled.zero_()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Cosmos3 omni graph capture."""

    parameters: Cosmos3T2IParameters = field(default_factory=lambda: RECIPE.parameters)
    context: int = DEFAULT_CONTEXT
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Cosmos3T2IParameters):
            raise TypeError("Cosmos3-Super-Text2Image-4Step PreparationConfig requires Cosmos3T2IParameters")
        self.parameters.validate_fields(
            ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=self.parameters)
        )
        if type(self.context) is not int or self.context < PAGE_TOKENS or self.context % PAGE_TOKENS != 0:
            raise ValueError(f"Cosmos3 context must be a positive multiple of {PAGE_TOKENS}, got {self.context}")
        if self.prefill_chunk_size < PAGE_TOKENS or self.prefill_chunk_size % PAGE_TOKENS != 0:
            raise ValueError(
                f"Cosmos3 prefill_chunk_size must be a positive multiple of {PAGE_TOKENS}, got {self.prefill_chunk_size}"
            )
        if self.prefill_chunk_size > self.context:
            raise ValueError(
                f"Cosmos3 prefill_chunk_size ({self.prefill_chunk_size}) cannot exceed context ({self.context})"
            )


def _max_gemm_tokens(config: PreparationConfig, max_patch_tokens: int) -> int:
    """Bound flattened projection rows for text and the widest image or prefix batch."""
    params = config.parameters
    prefix_batch = params.max_denoise_batch if getattr(params, "diffusion_prefix", "cached") == "recompute" else 1
    return max(
        config.prefill_chunk_size,
        request_capacity(config.max_active),
        prefix_batch * params.max_text_tokens,
        params.max_denoise_batch * max_patch_tokens,
    )


@torch.no_grad()
def prepare_from_modules(
    *,
    transformer: Cosmos3OmniTransformer,
    vae: AutoencoderKLWan,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "nvidia/Cosmos3-Super-Text2Image-4Step",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    workspace_pool: MXFP8WorkspacePool | None = None,
    progress: Any = None,
) -> PreparedModel:
    """Capture unified autoregressive text and diffusion image CUDA graphs sharing one set of weights."""
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    cfg = transformer.config
    num_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    num_attention_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    patch_dim = int(cfg.patch_latent_dim)
    vocab_size = int(cfg.vocab_size)
    spatial_compression = int(vae.config.scale_factor_spatial)
    latent_patch_size = int(cfg.latent_patch_size)
    patch_stride = spatial_compression * latent_patch_size
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    if not resolutions:
        raise ValueError("Cosmos3 preparation requires at least one image resolution")

    max_text_tokens = params.max_text_tokens
    resolved_diff_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(text_buckets)))
    )
    if not resolved_diff_buckets or resolved_diff_buckets[-1] > max_text_tokens:
        raise ValueError("text_buckets must be nonempty and bounded by max_text_tokens")

    slots = request_capacity(config.max_active)
    blocks = config.context // PAGE_TOKENS
    max_patch_tokens = max(spec.patch_tokens for spec in resolutions)
    max_gemm_tokens = _max_gemm_tokens(config, max_patch_tokens)

    if params.quantization == "mxfp8":
        if workspace_pool is None:
            initial_bytes = _workspace_initial_bytes(
                hidden_size=hidden_size,
                intermediate_size=int(cfg.intermediate_size),
                num_attention_heads=num_attention_heads,
                head_dim=head_dim,
                max_tokens=max_gemm_tokens,
            )
            workspace_pool = MXFP8WorkspacePool(
                torch_device,
                initial_bytes=initial_bytes,
                core_storage=core_storage,
            )
            quantize_module_linears_to_mxfp8(
                transformer,
                workspace_pool=workspace_pool,
                predicate=lambda name, _mod: is_cosmos3_quantized_linear_name(name),
                core_storage=core_storage,
            )
        initial_ws_ptr = workspace_pool.buffer.untyped_storage().data_ptr()
    else:
        initial_ws_ptr = None

    if core_storage is not None:
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage, skip_resident=True)
        _move_module_persistent(vae.post_quant_conv, device=torch_device, core_storage=core_storage, skip_resident=True)
        _move_module_persistent(vae.decoder, device=torch_device, core_storage=core_storage, skip_resident=True)
        transformer = transformer.eval()
        vae = vae.eval()
    else:
        transformer = transformer.to(torch_device).eval()
        vae = vae.to(torch_device).eval()

    # 1. Allocate text paged-KV + STATE_ROWS storage and Helios execution buffers.
    text_layout = continuation_layout(
        num_layers, hidden_size, num_kv_heads, head_dim, PAGE_TOKENS, kv_dtype=config.dtype
    )
    kv_page_bytes = page_bytes(num_layers, num_kv_heads, head_dim, PAGE_TOKENS, kv_dtype=config.dtype)
    raw_snapshots = text_layout.snapshot_capacity(config.snapshot_budget_bytes)
    if raw_snapshots < 1:
        raise ValueError("snapshot budget must hold at least one Cosmos3 text continuation row")
    snapshots = min(raw_snapshots, max(256, 16 * slots))
    state_rows = slots + snapshots
    pages = config.prefill_chunk_size // PAGE_TOKENS + 2 * slots
    total_memory = torch.cuda.mem_get_info(torch_device)[1]
    maximum_pages = max(pages, total_memory // kv_page_bytes) if core_storage is not None else pages
    maximum_rows = max(state_rows + 1, total_memory // text_layout.row_bytes) if core_storage is not None else state_rows + 1
    backed_slots = min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else state_rows + 1

    text_pool = OmniTextPool.for_model(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        slots=state_rows + 1,
        pages=pages,
        device=torch_device,
        page_tokens=PAGE_TOKENS,
        kv_dtype=config.dtype,
        storage=core_storage,
        maximum_pages=maximum_pages,
        maximum_rows=maximum_rows,
        backed_slots=backed_slots,
    )
    requests = DeviceRequestState.allocate(torch_device, vocab_size=vocab_size, capacity=slots)
    text_inputs = TextBatchInputs.allocate(
        max(config.prefill_chunk_size, slots), blocks, torch_device, capacity=slots
    )
    admission = AdmissionBuffers.allocate(torch_device, vocab_size=vocab_size, capacity=slots)
    commands = StateCommands.allocate(torch_device, capacity=slots)
    frame = torch.zeros((1,), dtype=torch.int32, device=torch_device)
    sequence = torch.zeros((1,), dtype=torch.int64, device=torch_device)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 1), device=torch_device)

    # 2. Allocate fixed-size diffusion slot arena and dedicated diffusion input buffers.
    prompt_shape = (max_text_tokens, num_layers, 2, num_kv_heads, head_dim)
    diff_layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=(max_patch_tokens, patch_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
    )
    # Allocate diffusion_state_pool in fixed storage (storage=None) rather than dynamic STATE_ROWS
    # so text continuation snapshots stay compact and independent of 128 MiB diffusion slots.
    diff_arena = DiffusionStateArena.allocate(diff_layout, 1 + slots, torch_device, storage=None)
    diff_buffers = _OmniDiffusionBuffers(
        frame_index=frame,
        submission_sequence=sequence,
        completion_records=completion.records,
        row_slot_ids=text_inputs.row_slot_ids,
        row_generations=text_inputs.row_generations,
        live_rows=text_inputs.live_rows,
        diffusion_state_rows=torch.zeros((slots, 1), dtype=torch.int32, device=torch_device),
        diffusion_token_ids=torch.zeros((max_text_tokens,), dtype=torch.int32, device=torch_device),
        diffusion_query_lengths=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        diffusion_sampling_seed=torch.zeros((slots,), dtype=torch.int64, device=torch_device),
        image_width=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        image_height=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        diffusion_step_count=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        diffusion_step_index=torch.zeros((slots,), dtype=torch.int32, device=torch_device),
        arena=diff_arena,
        rgb_outputs={
            spec.output_buffer_name: torch.zeros((1, spec.height, spec.width, 3), dtype=torch.uint8, device=torch_device)
            for spec in resolutions
        },
    )

    # 3. Extract diffusion prompt splice IDs from the checkpoint tokenizer.
    prefix_ids, suffix_ids = extract_cosmos3_diffusion_splice_ids(tokenizer_dir)

    # 4. Initialize RecordedPreparationSession and ScratchArena for b12x paged attention plans.
    identity = _cosmos3_omni_identity(
        model_id=model_id,
        cfg=cfg,
        quantization=params.quantization,
        max_denoise_batch=params.max_denoise_batch,
        resolutions=resolutions,
        context=config.context,
        prefill_chunk=config.prefill_chunk_size,
        max_text_tokens=max_text_tokens,
    )
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=torch_device,
        checkpoint=identity,
        workload_schema="cosmos3-omni",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()
    arena = ScratchArena(torch_device, overlap=False)
    session.register_scratch(arena)

    # 5. Construct unified graph catalog: autoregressive text graphs + diffusion image graphs.
    forwards: dict[str, Any] = {}
    signatures: dict[str, GraphSignature] = {}
    text_decoders: list[Cosmos3TextDecoder] = []

    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)

    prefill_input_fields = (*text_inputs.buffers(), "sampling_grammar_mask")
    decode_input_fields = tuple(name for name in prefill_input_fields if name != "token_ids")
    row_input_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(admission.__dataclass_fields__)
    command_fields = tuple(commands.buffers())

    for token_cap in reversed(prefill_sizes):
        name = f"prefill_t{token_cap}"
        decoder = Cosmos3TextDecoder(
            transformer,
            text_pool,
            tokens=token_cap,
            rows=1,
            blocks=blocks,
            mode="prefill",
            session=session,
            workspace=arena,
            name=name,
            tuning_page_count=pages,
        )
        text_decoders.append(decoder)
        batch = PreparedTextBatch(
            text_inputs,
            requests,
            rows=1,
            tokens=token_cap,
            mode="prefill",
            pool=text_pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=vocab_size,
        )
        forwards[name] = PreparedTextGeneration(decoder, batch, completion, frame, sequence, session=session)
        signatures[name] = GraphSignature(
            kind="prefill",
            batch_capacity=1,
            token_capacity=token_cap,
            inputs=prefill_input_fields,
            speculation_enabled=False,
        )

    for batch_size in reversed(batch_sizes):
        decode_name = f"decode_b{batch_size}"
        decoder = Cosmos3TextDecoder(
            transformer,
            text_pool,
            tokens=batch_size,
            rows=batch_size,
            blocks=blocks,
            mode="decode",
            session=session,
            workspace=arena,
            name=decode_name,
            tuning_page_count=pages,
        )
        text_decoders.append(decoder)
        batch = PreparedTextBatch(
            text_inputs,
            requests,
            rows=batch_size,
            tokens=batch_size,
            mode="decode",
            pool=text_pool,
            page_tokens=PAGE_TOKENS,
            input_vocabulary=vocab_size,
        )
        forwards[decode_name] = PreparedTextGeneration(decoder, batch, completion, frame, sequence, session=session)
        signatures[decode_name] = GraphSignature(
            kind="decode",
            batch_capacity=batch_size,
            token_capacity=1,
            inputs=decode_input_fields,
            speculation_enabled=False,
        )

        resume_name = f"resume_b{batch_size}"
        forwards[resume_name] = PreparedTextResume(
            transformer.lm_head,
            requests,
            text_pool,
            text_inputs,
            completion,
            frame,
            sequence,
            rows=batch_size,
            session=session,
        )
        signatures[resume_name] = GraphSignature(
            kind="resume",
            batch_capacity=batch_size,
            token_capacity=1,
            inputs=(*row_input_fields, "sampling_grammar_mask"),
            speculation_enabled=False,
        )

        for maint_mode in ("init", "restore", "snapshot"):
            maint_name = f"{maint_mode}_b{batch_size}"
            forwards[maint_name] = PreparedTextMaintenance(
                maint_mode,
                requests,
                text_pool,
                commands,
                text_inputs,
                completion,
                frame,
                sequence,
                capacity=batch_size,
                admission_buffers=None if maint_mode == "snapshot" else admission,
            )
            base_fields = row_input_fields if maint_mode == "snapshot" else ("request_state_rows", *admission_fields)
            signatures[maint_name] = GraphSignature(
                kind=maint_mode,
                batch_capacity=batch_size,
                token_capacity=1,
                inputs=(*base_fields, "page_tables", *command_fields),
                speculation_enabled=False,
            )

    # Diffusion stages sharing the exact same resident transformer and Wan VAE decoder.
    resolutions_by_patches: dict[int, list[DiffusionResolutionSpec]] = {}
    for spec in resolutions:
        resolutions_by_patches.setdefault(spec.patch_tokens, []).append(spec)

    encode_stage = Cosmos3TextPrefixEncoder(
        transformer,
        max_text_tokens=max_text_tokens,
        prefix_ids=prefix_ids,
        suffix_ids=suffix_ids,
    ).to(torch_device).eval()

    denoise_modules: dict[int, Cosmos3DistilledDenoiser] = {
        patch_tokens: Cosmos3DistilledDenoiser(
            transformer,
            width=group[0].width,
            height=group[0].height,
            text_seq_len=max_text_tokens,
            resolutions=tuple((r.width, r.height) for r in group),
            distilled_sigmas=DISTILLED_SIGMAS,
            vae_spatial_compression=spatial_compression,
        ).to(torch_device).eval()
        for patch_tokens, group in resolutions_by_patches.items()
    }
    decode_modules: dict[str, Cosmos3WanDecoder] = {
        spec.label: Cosmos3WanDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            latent_patch_size=latent_patch_size,
            squeeze_batch=False,
        ).to(torch_device).eval()
        for spec in resolutions
    }

    encode_graph_buckets: dict[str, int] = {}
    for bucket in resolved_diff_buckets:
        name = f"encode_b1_t{bucket}"
        encode_graph_buckets[name] = bucket
        forwards[name] = _OmniDiffusionEncodeForward(
            encode_stage,
            diff_buffers,
            token_capacity=bucket,
            max_text_tokens=max_text_tokens,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_OMNI_DIFFUSION_ENCODE_INPUTS,
        )

    denoise_graph_resolutions: dict[str, DiffusionResolutionSpec] = {}
    for patch_tokens, group in resolutions_by_patches.items():
        single = _OmniDiffusionDenoiseForward(
            denoise_modules[patch_tokens],
            diff_buffers,
            patch_tokens=patch_tokens,
            patch_dim=patch_dim,
            prompt_dtype=config.dtype,
        )
        for name, forward, signature in single.graphs(params):
            denoise_graph_resolutions[name] = group[0]
            forwards[name] = forward
            signatures[name] = signature

    decode_graph_resolutions: dict[str, DiffusionResolutionSpec] = {}
    diffusion_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, spec in enumerate(resolutions):
        name = f"decode_b1_{spec.label}"
        decode_graph_resolutions[name] = spec
        forwards[name] = _OmniDiffusionDecodeForward(
            decode_modules[spec.label],
            diff_buffers,
            resolution=spec,
            patch_dim=patch_dim,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_OMNI_DIFFUSION_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        diffusion_outputs[name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.IMAGE_RGB_U8,
                default_variant=(index == 0),
            )
        ]

    # 6. Tune b12x paged attention plans, release preparation scratch, and capture all graphs.
    tuning = session.tune(show_progress=False)
    arena.release_preparation()

    # Tag all integer/byte non-pointer buffers and quantized weights as numeric before capture/export.
    all_buffers: dict[str, torch.Tensor] = dict(
        text_inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission_fields},
        state_pool=text_pool.backing,
        memory_capacity=text_pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
        **diff_buffers.as_diffusion_buffer_dict(),
    )

    numeric_tensors: list[torch.Tensor] = [
        text_pool.memory_capacity,
        diff_arena.memory_capacity,
        commands.errors,
        *(getattr(requests, f.name) for f in dataclass_fields(requests)),
        *all_buffers.values(),
    ]
    register_numeric_buffers(numeric_tensors, core_storage=core_storage)
    module_list: list[nn.Module] = [
        transformer,
        vae,
        encode_stage,
        *denoise_modules.values(),
        *decode_modules.values(),
        *text_decoders,
        *(fwd for fwd in forwards.values() if isinstance(fwd, nn.Module)),
    ]
    register_module_numeric_buffers(module_list, core_storage=core_storage)
    if workspace_pool is not None:
        register_numeric_buffers(workspace_pool.numeric_tensors(), core_storage=core_storage)

    def seed_before_run(graph_name: str) -> None:
        kind = signatures[graph_name].kind
        if kind.startswith("diffusion_"):
            res = (
                decode_graph_resolutions.get(graph_name)
                or denoise_graph_resolutions.get(graph_name)
                or resolutions[0]
            )
            bucket = encode_graph_buckets.get(graph_name, resolved_diff_buckets[0])
            frame.fill_(0)
            sequence.fill_(1)
            batch = signatures[graph_name].batch_capacity
            text_inputs.live_rows.fill_(batch)
            text_inputs.row_slot_ids.fill_(-1)
            text_inputs.row_generations.fill_(0)
            diff_buffers.diffusion_state_rows.fill_(0)
            diff_buffers.diffusion_sampling_seed.fill_(0)
            for row in range(batch):
                text_inputs.row_slot_ids[row] = row
                text_inputs.row_generations[row] = 1
                diff_buffers.diffusion_state_rows[row, 0] = row + 1
                diff_buffers.diffusion_sampling_seed[row] = 42 + row
            diff_buffers.image_width.fill_(res.width)
            diff_buffers.image_height.fill_(res.height)
            diff_buffers.diffusion_step_count.fill_(FIXED_DISTILLED_STEPS)
            diff_buffers.diffusion_step_index.fill_(0)
            diff_buffers.diffusion_token_ids.fill_(1)
            diff_buffers.diffusion_query_lengths.fill_(min(8, bucket))
        else:
            frame.fill_(0)
            sequence.fill_(0)
            text_inputs.live_rows.fill_(0)
            text_inputs.row_slot_ids.fill_(-1)
            text_inputs.row_generations.fill_(0)
            text_inputs.query_lengths.fill_(0)
            text_inputs.sample_enabled.fill_(0)
            admission.admission_count.fill_(0)
            commands.num_ops.fill_(0)

    def materialize_clean() -> None:
        text_pool.clear_for_preparation()
        diff_arena.backing.zero_()

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs, compiled = capture_forwards(
        forwards,
        signatures,
        session=session,
        device=torch_device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=materialize_clean,
        warmup_storage=core_storage,
        before_run=seed_before_run,
        compile_kinds=(),
    )

    if workspace_pool is not None and workspace_pool.buffer.untyped_storage().data_ptr() != initial_ws_ptr:
        raise RuntimeError(
            "MXFP8 workspace buffer reallocated during warmup; increase initial workspace sizing "
            f"to at least {workspace_pool.nbytes} bytes so export_zero_ranges covers the active buffer"
        )

    session.freeze()
    text_pool.clear_for_preparation()
    diff_arena.backing.zero_()
    _reset_request_state(requests)
    completion.records.zero_()
    completion.logprobs.zero_()
    for rgb_buf in diff_buffers.rgb_outputs.values():
        rgb_buf.zero_()
    seed_before_run(next(name for name, sig in signatures.items() if sig.kind == "init"))
    torch.cuda.synchronize(torch_device)

    # 7. Build genuine Qwen3 frontend assets, EOS IDs, and unified omni ModelContract.
    raw_chat_template = load_cosmos3_chat_template(tokenizer_dir)
    annotated_chat_template = annotate_qwen3_chat_template(raw_chat_template)
    eos_token_ids = _resolve_eos_token_ids(tokenizer_dir, vocab_size=vocab_size)
    frontend = prepare_frontend(
        tokenizer_dir,
        eos_token_ids=eos_token_ids,
        prompt_encoder=PromptEncoder[params.prompt_encoder],
    )
    assets = frontend_assets(
        tokenizer_dir,
        prompt_encoder=PromptEncoder[params.prompt_encoder],
        chat_template=verified_text_asset(annotated_chat_template),
    )

    kv_regions = [
        contract_lib.history_region(all_buffers, f"cache.{name}", tensor, pb.PAGED_KEY_VALUE)
        for name, tensor in text_pool.pages.items()
    ]
    text_continuation = contract_lib.state_view("state_pool", text_layout.row_bytes)
    diff_continuation = contract_lib.state_view("diffusion_state_pool", diff_layout.row_bytes)
    pending_view = contract_lib.state_view("request_pending_token", 8)

    text_sigs = {name: sig for name, sig in signatures.items() if not sig.kind.startswith("diffusion_")}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    text_input_map = {kind: contract_lib.text_inputs(kind) for kind in {sig.kind for sig in text_sigs.values()}}
    diff_input_map = {kind: _omni_diffusion_contract_inputs(kind) for kind in {sig.kind for sig in diff_sigs.values()}}

    text_graph_contracts = contract_lib.graph_contracts(
        text_sigs,
        text_input_map,
        continuation=text_continuation,
        pending=pending_view,
        buffers=all_buffers,
    )
    diff_graph_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=diff_continuation,
        pending=None,
        outputs=diffusion_outputs,
    )

    all_regions = [
        dict(kind=pb.CONTINUATION_STATE, storage=text_continuation, tokens_per_record=1, window_tokens=0),
        *kv_regions,
    ]
    model_contract = contract_lib.model_contract(
        vocabulary=vocab_size,
        input_vocabulary=vocab_size,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=contract_lib.codec_layout(
            text_pool,
            kv_regions,
            all_buffers,
            field_encoding=_cosmos3_checkpoint_encoding,
        ),
        regions=all_regions,
        graphs=[*text_graph_contracts, *diff_graph_contracts],
        frontend=_cosmos3_omni_frontend_contract(),
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=FIXED_DISTILLED_STEPS,
            min_steps=FIXED_DISTILLED_STEPS,
            max_steps=FIXED_DISTILLED_STEPS,
        ),
    )

    decode_weight_bytes = _estimate_decode_weight_bytes(transformer)
    server_config: dict[str, Any] = dict(
        identity=identity,
        model_id=model_id,
        max_active=config.max_active,
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        page_tokens=PAGE_TOKENS,
        state_rows=state_rows,
        snapshots=snapshots,
        max_new_tokens=config.context,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        frontend=frontend,
        assets=assets,
        model_contract=model_contract,
        decode_weight_bytes=decode_weight_bytes,
    )
    if served_model_name:
        server_config["served_names"] = [served_model_name]

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    weights_bytes = _module_tensor_bytes(transformer) + _module_tensor_bytes(vae)
    memory_report = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights_bytes,
        decode_weight_bytes=decode_weight_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=text_pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(text_pool.memory_capacity[0].item()),
        preparation_state_bytes=int(text_pool.memory_capacity[0].item()) * text_layout.row_bytes,
        diffusion_state_rows=1 + slots,
        diffusion_state_row_bytes=diff_layout.row_bytes,
        diffusion_state_bytes=diff_arena.backing.nbytes,
        pages=pages,
        page_bytes=kv_page_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * kv_page_bytes,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes + (0 if workspace_pool is None else workspace_pool.nbytes),
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        diffusion_text_buckets=resolved_diff_buckets,
        free_device_bytes=free_bytes,
        total_device_bytes=total_bytes,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=False,
        resolutions=[spec.label for spec in resolutions],
        steps=FIXED_DISTILLED_STEPS,
    )

    if params.max_denoise_batch > 1:
        memory_report["denoise_batches"] = list(params.denoise_batches)

    zero_tensors: list[torch.Tensor] = [
        arena.tensor,
        diff_arena.backing,
        *diff_buffers.rgb_outputs.values(),
    ]
    if workspace_pool is not None:
        zero_tensors.append(workspace_pool.buffer)
    export_zero_ranges = (
        *storage_ranges(zero_tensors),
        *completion.zero_ranges(),
    )

    resources: tuple[Any, ...] = (
        transformer,
        vae,
        *([] if workspace_pool is None else [workspace_pool]),
        text_pool,
        requests,
        text_inputs,
        admission,
        commands,
        completion,
        diff_arena,
        diff_buffers,
        arena,
        encode_stage,
        denoise_modules,
        decode_modules,
        text_decoders,
        forwards,
        compiled,
        stream,
        graph_pool,
        session,
    )
    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=all_buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        export_zero_ranges=export_zero_ranges,
        resources=resources,
        rebuild_weights=declare_cosmos3_weights(transformer, vae),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Stream Cosmos3-Super-Text2Image-4Step from `snapshot` and capture unified omni graphs."""
    snapshot_path = Path(snapshot)
    transformer_dir = snapshot_path / "transformer"
    vae_dir = snapshot_path / "vae"
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    transformer_cfg = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
    vae_cfg_path = vae_dir / "config.json"
    vae_spatial_compression = (
        int(json.loads(vae_cfg_path.read_text(encoding="utf-8")).get("scale_factor_spatial", VAE_SPATIAL_COMPRESSION))
        if vae_cfg_path.is_file()
        else VAE_SPATIAL_COMPRESSION
    )
    patch_stride = vae_spatial_compression * int(transformer_cfg["latent_patch_size"])
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_tokens = _max_gemm_tokens(config, max(spec.patch_tokens for spec in resolutions))

    workspace_pool: MXFP8WorkspacePool | None = None
    if params.quantization == "mxfp8":
        initial_bytes = _workspace_initial_bytes(
            hidden_size=int(transformer_cfg["hidden_size"]),
            intermediate_size=int(transformer_cfg["intermediate_size"]),
            num_attention_heads=int(transformer_cfg["num_attention_heads"]),
            head_dim=int(transformer_cfg["head_dim"]),
            max_tokens=max_tokens,
        )
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=initial_bytes,
            core_storage=core_storage,
        )

    transformer = load_cosmos3_transformer_streaming(
        transformer_dir,
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        workspace_pool=workspace_pool,
        core_storage=core_storage,
    )

    vae = AutoencoderKLWan.from_pretrained(snapshot_path, subfolder="vae", torch_dtype=config.dtype)
    if hasattr(vae, "encoder"):
        del vae.encoder
    if hasattr(vae, "quant_conv"):
        del vae.quant_conv
    _move_module_persistent(vae.post_quant_conv, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae.decoder, device=torch_device, core_storage=core_storage)
    vae.eval()

    tokenizer_dir = snapshot_path / "text_tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    return prepare_from_modules(
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id="nvidia/Cosmos3-Super-Text2Image-4Step",
        core_storage=core_storage,
        workspace_pool=workspace_pool,
        progress=progress,
    )
