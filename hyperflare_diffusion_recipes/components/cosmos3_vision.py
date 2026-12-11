# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe Qwen3-VL vision encoder and deepstack feature publication for Cosmos3-Super.

Wraps `transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel` with static
patch-bucket capacities and zero host-device synchronization:

- `COSMOS3_SUPER_IMAGE_SPEC`: recipe-owned `ImageProcessorSpec` for Helios's native
  `qwen` image processor (`16x16` patches, `2x2` spatial merge, `48x48` learned
  position grid, symmetric `[-1, 1]` normalization).
- `Cosmos3VisionInputs`: device upload buffers matching `ImageLayoutKind::Qwen`.
- `Cosmos3VisionEncoder`: executes patch embedding, bilinear learned position
  interpolation, 2-D axial rotary embeddings, varlen FlashAttention across 27 blocks,
  final patch merger, and deepstack mergers, packing `[merged, deepstack_0, ...]`
  along the trailing feature axis.
- `PreparedCosmos3VisionGeneration`: validates and sanitizes uploaded inputs on device,
  executes `Cosmos3VisionEncoder`, checks finite outputs, and publishes packed features
  into `VisionState.arena` via `PreparedFeaturePublication`.
- `load_cosmos3_vision_encoder`: loads `vision_encoder/config.json` and
  `vision_encoder/model.safetensors` directly onto the target CUDA device (using
  persistent storage when exporting).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.frontend import ImageProcessorSpec
from ignition.preparation.persistent import persistent_empty
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel,
    apply_rotary_pos_emb_vision,
)

COSMOS3_VISION_PATCH_CAPACITIES: tuple[int, ...] = (256, 1024, 4096, 16384)
COSMOS3_VISION_FEATURES_PER_REQUEST = 4096
COSMOS3_VISION_PATCHES_PER_FEATURE = 4
COSMOS3_VISION_MAX_IMAGES = 4
COSMOS3_VISION_PIXEL_WIDTH = 1536
COSMOS3_VISION_POSITION_EMBEDDINGS = 2304
COSMOS3_VISION_DEEPSTACK_INDEXES: tuple[int, ...] = (8, 16, 24)
COSMOS3_IMAGE_TOKEN_ID = 151655
COSMOS3_VIDEO_TOKEN_ID = 151656

_QWEN_OPTIONAL_PROCESSOR_FIELDS: dict[str, Any] = {
    "resample": 3,
    "rescale_factor": 1 / 255,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": True,
}


def _extract_cosmos3_qwen(image: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    size = image.get("size", {})
    return {
        "min_pixels": int(size.get("shortest_edge", 65536)),
        "max_pixels": int(size.get("longest_edge", 16777216)),
        "position_side": 48,
        "image_token_id": model["image_token_id"],
        "video_token_id": model["video_token_id"],
    }


COSMOS3_SUPER_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="",
    image_processor_fields={
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "processor_class": "Qwen3VLProcessor",
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
    },
    image_processor_optional_fields=_QWEN_OPTIONAL_PROCESSOR_FIELDS,
    size_fields={"shortest_edge": 65536, "longest_edge": 16777216},
    model_fields={"model_type": "cosmos3_omni"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": COSMOS3_VISION_POSITION_EMBEDDINGS,
    },
    extract=_extract_cosmos3_qwen,
)


@dataclass(frozen=True)
class Cosmos3VisionMetadata:
    """Sanitized fixed-capacity patch metadata passed into `Cosmos3VisionEncoder`."""

    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor


@dataclass(frozen=True)
class Cosmos3VisionInputs:
    """Device upload buffers matching Helios's `ImageLayoutKind::Qwen` vision contract."""

    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = COSMOS3_VISION_PATCH_CAPACITIES[-1],
        pixel_width: int = COSMOS3_VISION_PIXEL_WIDTH,
    ) -> Cosmos3VisionInputs:
        if max_patches <= 0 or max_patches % COSMOS3_VISION_PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"max_patches must be a positive multiple of {COSMOS3_VISION_PATCHES_PER_FEATURE}, got {max_patches}"
            )
        if pixel_width <= 0:
            raise ValueError(f"pixel_width must be positive, got {pixel_width}")

        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, pixel_width), torch.float32),
            vision_interpolation_indices=zeros((max_patches, 4), torch.int64),
            vision_interpolation_weights=zeros((max_patches, 4), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    @property
    def max_patches(self) -> int:
        return int(self.vision_pixel_values.shape[0])

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class Cosmos3VisionEncoder(nn.Module):
    """Static-capacity CUDA-graph-safe wrapper around `Qwen3VLVisionModel`.

    Shares all resident weights of `vision_model` without copying and outputs packed
    BF16 features of shape `(patch_capacity // patches_per_feature, (1 + num_deepstack) * out_hidden_size)`
    containing `[merged_hidden_states, *deepstack_features]`.
    """

    def __init__(
        self,
        vision_model: Qwen3VLVisionModel,
        *,
        patch_capacity: int,
    ) -> None:
        super().__init__()
        cfg = vision_model.config
        self.spatial_merge_size = int(cfg.spatial_merge_size)
        self.patches_per_feature = self.spatial_merge_size * self.spatial_merge_size
        self.patch_capacity = int(patch_capacity)
        if self.patch_capacity <= 0 or self.patch_capacity % self.patches_per_feature != 0:
            raise ValueError(
                f"patch_capacity ({self.patch_capacity}) must be a positive multiple of {self.patches_per_feature}"
            )
        self.feature_capacity = self.patch_capacity // self.patches_per_feature
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.out_hidden_size = int(cfg.out_hidden_size)
        self.num_position_embeddings = int(cfg.num_position_embeddings)
        self.pixel_width = int(cfg.in_channels) * int(cfg.temporal_patch_size) * int(cfg.patch_size) * int(cfg.patch_size)
        self.deepstack_visual_indexes = tuple(int(idx) for idx in cfg.deepstack_visual_indexes)
        self._deepstack_index_map = {layer_idx: i for i, layer_idx in enumerate(self.deepstack_visual_indexes)}
        self.packed_feature_width = (1 + len(self.deepstack_visual_indexes)) * self.out_hidden_size

        self.patch_embed = vision_model.patch_embed
        self.pos_embed = vision_model.pos_embed
        self.rotary_pos_emb = vision_model.rotary_pos_emb
        self.blocks = vision_model.blocks
        self.merger = vision_model.merger
        self.deepstack_merger_list = vision_model.deepstack_merger_list

    def forward(
        self,
        pixels: torch.Tensor,
        metadata: Cosmos3VisionMetadata,
    ) -> torch.Tensor:
        """Encode `[patch_capacity, pixel_width]` patches into `[feature_capacity, packed_feature_width]` BF16."""
        if tuple(pixels.shape) != (self.patch_capacity, self.pixel_width):
            raise ValueError(
                f"expected pixels ({self.patch_capacity}, {self.pixel_width}), got {tuple(pixels.shape)}"
            )
        device = pixels.device
        target_dtype = self.patch_embed.proj.weight.dtype

        hidden = self.patch_embed(pixels.to(dtype=target_dtype))
        pos_embeds = (
            self.pos_embed(metadata.interpolation_indices) * metadata.interpolation_weights[:, :, None]
        ).sum(1)
        hidden = hidden + pos_embeds.to(dtype=hidden.dtype)
        cos, sin = self.rotary_pos_emb(hidden, metadata.position_ids)

        deepstack_outputs: list[torch.Tensor | None] = [None] * len(self.deepstack_visual_indexes)
        use_cuda_varlen = hidden.is_cuda
        varlen_attn_out = None
        cpu_attn_mask: torch.Tensor | None = None
        cpu_valid: torch.Tensor | None = None
        if use_cuda_varlen:
            from torch.nn.attention.varlen import varlen_attn_out as _varlen_attn_out

            varlen_attn_out = _varlen_attn_out
        else:
            pos = torch.arange(self.patch_capacity, device=device)
            cpu_valid = pos < metadata.num_patches[0]
            eye = torch.eye(self.patch_capacity, dtype=torch.bool, device=device)
            cpu_attn_mask = ((cpu_valid[None, :] & cpu_valid[:, None]) | eye).view(
                1, 1, self.patch_capacity, self.patch_capacity
            )

        for layer_num, blk in enumerate(self.blocks):
            normed = blk.norm1(hidden)
            qkv = blk.attn.qkv(normed).reshape(self.patch_capacity, 3, self.num_heads, self.head_dim)
            q, k = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], cos, sin)
            q = q.contiguous()
            k = k.contiguous()
            v = qkv[:, 2].contiguous()

            if use_cuda_varlen:
                attn_out = torch.zeros_like(q)
                assert varlen_attn_out is not None
                varlen_attn_out(
                    attn_out,
                    q,
                    k,
                    v,
                    metadata.cu_seqlens,
                    metadata.cu_seqlens,
                    self.patch_capacity,
                    self.patch_capacity,
                )
            else:
                attn_out = (
                    F.scaled_dot_product_attention(
                        q.transpose(0, 1).unsqueeze(0),
                        k.transpose(0, 1).unsqueeze(0),
                        v.transpose(0, 1).unsqueeze(0),
                        attn_mask=cpu_attn_mask,
                        is_causal=False,
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                )
                assert cpu_valid is not None
                attn_out = torch.where(cpu_valid[:, None, None], attn_out, 0)

            hidden = hidden + blk.attn.proj(attn_out.reshape(self.patch_capacity, self.hidden_size))
            hidden = hidden + blk.mlp(blk.norm2(hidden))

            ds_idx = self._deepstack_index_map.get(layer_num)
            if ds_idx is not None:
                deepstack_outputs[ds_idx] = self.deepstack_merger_list[ds_idx](hidden)

        merged = self.merger(hidden)
        parts: list[torch.Tensor] = [merged]
        for ds_out in deepstack_outputs:
            assert ds_out is not None
            parts.append(ds_out)
        packed = torch.cat(parts, dim=-1).to(torch.bfloat16)

        live_features = metadata.num_patches // self.patches_per_feature
        feature_rows = torch.arange(self.feature_capacity, device=device)
        packed = torch.where((feature_rows < live_features)[:, None], packed, 0)
        return packed.contiguous()


class PreparedCosmos3VisionGeneration:
    """Validate/sanitize uploaded Qwen-layout image patches, encode with deepstack, and publish."""

    def __init__(
        self,
        encoder: Cosmos3VisionEncoder,
        inputs: Cosmos3VisionInputs,
        state: Any,
        completion: Any,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ) -> None:
        expected_width = encoder.packed_feature_width
        if int(state.arena.shape[2]) != expected_width:
            raise ValueError(
                f"VisionState arena width ({int(state.arena.shape[2])}) must equal "
                f"Cosmos3VisionEncoder packed feature width ({expected_width})"
            )
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        e, i, s = self.encoder, self.inputs, self.state
        r = s.requests
        capacity = e.patch_capacity
        patches_per_feature = e.patches_per_feature
        max_patches = i.max_patches

        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count = i.vision_num_patches
        offset = i.vision_feature_offset
        features = count // patches_per_feature

        slot_gen = r.generation[slot]
        text_current = (i.vision_generation == slot_gen) & (r.status[slot] == 1)
        diffusion_current = i.vision_generation > slot_gen
        current = (
            (i.vision_slot >= 0)
            & (i.vision_slot < r.capacity)
            & (i.vision_generation > 0)
            & (text_current | diffusion_current)
        )
        valid = current & (count > 0) & (count <= capacity) & (count % patches_per_feature == 0)
        valid = valid & (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        same_epoch = s.generation[slot] == i.vision_generation
        # Allow both sequential feature append within an epoch and rolling window reset to offset 0.
        valid = valid & ((offset == 0) | (same_epoch & (s.count[slot] == offset)))
        valid = valid & (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid = valid & (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]

        valid = valid & (~live[:, None] | torch.isfinite(pixels)).all()
        valid = valid & (~live[:, None] | ((indices >= 0) & (indices < e.num_position_embeddings))).all()
        valid = valid & (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid = valid & (~live[:, None] | ((positions >= 0) & (positions < max_patches))).all()

        errors = (~valid).to(torch.int32)
        safe_mask = valid & live[:, None]
        metadata = Cosmos3VisionMetadata(
            interpolation_indices=torch.where(safe_mask, indices, 0),
            interpolation_weights=torch.where(safe_mask, weights, 0.0),
            position_ids=torch.where(safe_mask, positions, 0),
            cu_seqlens=torch.where(valid, i.vision_cu_seqlens, 0),
            num_patches=torch.where(valid, count, 0),
        )
        safe_pixels = torch.where(safe_mask, pixels, 0.0)
        output = e(safe_pixels, metadata)

        live_features = metadata.num_patches // patches_per_feature
        feature_live = torch.arange(e.feature_capacity, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64

        self.publish(output, live_features, errors)
        return output, errors


def _materialize_vision_tensor(
    cpu_tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
) -> torch.Tensor:
    src = cpu_tensor.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(src.shape, dtype, device)
        dst.copy_(src)
        return dst
    return src.to(device=device)


def load_cosmos3_vision_encoder(
    vision_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    core_storage: Any = None,
) -> Qwen3VLVisionModel:
    """Stream `vision_encoder/model.safetensors` into a resident `Qwen3VLVisionModel`.

    Supports checkpoints whose keys carry no prefix (`patch_embed.*`, `pos_embed.*`,
    `blocks.*`, `merger.*`, `deepstack_merger_list.*`, matching `nvidia/Cosmos3-Super`)
    as well as `model.visual.`-prefixed checkpoints.
    """
    directory = Path(vision_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Cosmos3 vision encoder config: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    vision_cfg = Qwen3VLVisionConfig.from_dict(raw_config)

    torch_device = torch.device(device)
    with torch.device("meta"):
        model = Qwen3VLVisionModel(vision_cfg)

    inv_freq_cpu, _ = model.rotary_pos_emb.compute_axial_rope_parameters(vision_cfg, device="cpu")
    inv_freq = _materialize_vision_tensor(
        inv_freq_cpu, device=torch_device, dtype=torch.float32, core_storage=core_storage
    )
    orig_inv_freq = _materialize_vision_tensor(
        inv_freq_cpu.clone(), device=torch_device, dtype=torch.float32, core_storage=core_storage
    )
    model.rotary_pos_emb.register_buffer("inv_freq", inv_freq, persistent=False)
    model.rotary_pos_emb.register_buffer("original_inv_freq", orig_inv_freq, persistent=False)

    single_file = directory / "model.safetensors"
    if single_file.is_file():
        shards = [single_file]
    else:
        shards = sorted(directory.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no .safetensors files found in {directory}")

    loaded_keys: set[str] = set()
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for raw_key in reader.keys():
                key = raw_key.removeprefix("model.visual.")
                if "." in key:
                    module_path, attr_name = key.rsplit(".", 1)
                else:
                    module_path, attr_name = "", key
                owner = model.get_submodule(module_path) if module_path else model
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(
                        f"unexpected Cosmos3 vision checkpoint parameter {raw_key!r} not present on Qwen3VLVisionModel"
                    )
                cpu_tensor = reader.get_tensor(raw_key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {raw_key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                materialized = _materialize_vision_tensor(
                    cpu_tensor,
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
                loaded_keys.add(key)

    meta_params = [name for name, p in model.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in model.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on Qwen3VLVisionModel: "
            f"params={meta_params}, buffers={meta_buffers}"
        )

    model.eval()
    return model
