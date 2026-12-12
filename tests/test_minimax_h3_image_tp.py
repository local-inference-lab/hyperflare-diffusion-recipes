# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU parity and storage checks for MiniMax-H3-Image tensor parallelism."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import partial
from threading import Barrier

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import (
    AutoencoderKLMiniMaxH3Image,
)
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageTransformer2DModel,
)
from ignition.errors import UsageError
from ignition.planning import Gpu, fit, plan
from ignition.preparation.rebuild_manifest import weight_payload_request
from safetensors.torch import load_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_FINISHED,
    STATUS_INACTIVE,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    _DecodeGraphForward,
    _DenoiseGraphForward,
    _EncodeGraphForward,
    _seed_buffers_for_capture,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import (
    PreparationConfig,
    declare_minimax_h3_image_weights,
    prepare,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.collectives import (
    DenoiseReductions,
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
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.weights import (
    _diffusers_manifest,
    checkpoint_modules,
    load_parameters,
)


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


def _dit(**options):
    config = {
        "num_attention_heads": 4, "attention_head_dim": 16, "hidden_size": 32, "num_layers": 2,
        "num_refiner_layers": 1, "ffn_dim": 48, "in_channels": 4, "text_dim": 24, "freq_dim": 16,
        "time_embed_hidden_dim": 32, "time_embed_dim": 16, "rope_freq_dim": 2, "num_pdd_heads": 6,
    }
    return MiniMaxH3ImageTransformer2DModel(**(config | options)).eval()


def _text():
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 64, "hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 3,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 6,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [1, 1, 1], "rope_type": "default"},
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 24,
            "deepstack_visual_indexes": [0],
        },
    )
    return Qwen3VLForConditionalGeneration(config).eval()


def _vae():
    return AutoencoderKLMiniMaxH3Image(
        latent_channels=4, block_out_channels=(8, 8), layers_per_block=1,
        spatial_downsample_factors=(2, 2), temporal_downsample_factors=(1, 1),
        norm_num_groups=4, decoder_num_layers=1, decoder_num_attention_heads=2,
        decoder_attention_head_dim=16, decoder_num_register_tokens=2, decoder_ffn_mult=2,
        latents_mean=[0.1, -0.2, 0.3, -0.4], latents_std=[1.1, 0.9, 1.2, 0.8],
    ).eval()


class _RankSum:
    """Sum the actual projection outputs from all rank threads in rank order."""

    def __init__(self, world):
        self.inputs = [None] * world
        self.rows = []
        self.barrier = Barrier(world, action=self._sum, timeout=10)

    def _sum(self):
        self.result = torch.stack(self.inputs).sum(dim=0, dtype=torch.float32).to(self.inputs[0].dtype)
        self.rows.append(self.result.numel() // 32)

    def reduce(self, rank, value):
        self.inputs[rank] = value
        self.barrier.wait()
        return self.result


def _gpus(world, gib):
    return tuple(
        Gpu(index=i, name="SM120", uuid=f"GPU-{i}", total_bytes=gib << 30, free_bytes=gib << 30, capability=(12, 0))
        for i in range(world)
    )


@pytest.mark.parametrize("world", [1, 2, 4])
def test_plan_matches_actual_sharded_projection_volume(world):
    checkpoint = RECIPE.checkpoints[0]
    assert RECIPE.tensor_parallel == (1, 2, 4)
    params = replace(
        RECIPE.parameters, max_text_tokens=1024,
        resolutions=replace(RECIPE.parameters.resolutions, catalog="1024x1536,1536x1024,4096x4096"),
    )
    selected = plan(RECIPE, checkpoint, _gpus(world, 160), selected=tuple(range(world)), parameters=params)
    assert selected.world_size == selected.parameters.tensor_parallel == world
    assert selected.pages == selected.snapshots == 0
    assert selected.parameters.steps == 6
    assert selected.costs.state_row_bytes == DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(1024, 5120), latent_shape=(16384, 96)
    ).row_bytes
    with torch.device("meta"):
        transformer = MiniMaxH3ImageTransformer2DModel()
    before = sum(p.numel() for p in transformer.parameters())
    shard_transformer(transformer, rank=0, world_size=world, all_reduce=partial(_RankSum(world).reduce, 0))
    removed = before - sum(p.numel() for p in transformer.parameters())
    assert selected.weights_bytes == checkpoint.device_bytes - 2 * removed
    if world > 1:
        # A naive split of the text encoder and VAE would admit these plans.
        assert not fit(RECIPE, checkpoint, _gpus(world, 72)).fits
        assert selected.graph_bytes > RECIPE.ranks[world].graph_bytes


@pytest.mark.parametrize("world", [3, 8])
def test_reject_unsupported_plans(world):
    with pytest.raises(UsageError, match="1, 2 or 4"):
        plan(RECIPE, RECIPE.checkpoints[0], _gpus(world, 160), selected=tuple(range(world)))


def test_bootstrap_rejects_inconsistent_placement_before_checkpoint_access(tmp_path):
    assert PreparationConfig(device=3).rank_device(0, None, None) == 3
    assert PreparationConfig(devices=(0, 0), hosts=("a", "b")).placements == (0, 0)
    with pytest.raises(ValueError, match="distinct CUDA"):
        PreparationConfig(devices=(0, 0))
    with pytest.raises(ValueError, match="distinct host"):
        PreparationConfig(devices=(0, 0), hosts=("a",))
    with pytest.raises(ValueError, match="nonnegative"):
        PreparationConfig(devices=(-1, 0))
    with pytest.raises(ValueError, match="1, 2 or 4"):
        PreparationConfig(devices=tuple(range(8)))
    with pytest.raises(ValueError, match="device count"):
        PreparationConfig(parameters=replace(RECIPE.parameters, tensor_parallel=4), devices=(0, 1))
    with pytest.raises(ValueError, match="BF16"):
        PreparationConfig(devices=(0, 1), dtype=torch.float32)
    with pytest.raises(ValueError, match="control group"):
        prepare(tmp_path, PreparationConfig(devices=(0, 1)))
    with pytest.raises(ValueError, match="outside"):
        prepare(tmp_path, PreparationConfig(devices=(0, 1)), rank=2)


@pytest.mark.parametrize(
    "kwargs,reason",
    [({"num_attention_heads": 6}, "attention heads"), ({"ffn_dim": 50}, "SwiGLU"), ({"time_embed_dim": 18}, "AdaLN")],
)
def test_invalid_partitions_do_not_mutate_the_refiner_or_blocks(kwargs, reason):
    model = _dit(**kwargs)
    before = dict(model.named_parameters())
    with pytest.raises(ValueError, match=reason):
        shard_transformer(model, rank=1, world_size=4, all_reduce=_RankSum(4).reduce)
    assert all(before[name] is value for name, value in model.named_parameters())


def test_reject_invalid_or_repeated_sharding():
    model = _dit()
    for rank, world, reason in ((0, 8, "1, 2 or 4"), (-1, 2, "outside"), (4, 4, "outside")):
        with pytest.raises(ValueError, match=reason):
            shard_transformer(model, rank=rank, world_size=world, all_reduce=None)
    with pytest.raises(TypeError, match="all-reduce"):
        shard_transformer(model, rank=0, world_size=2, all_reduce=None)
    reduce = partial(_RankSum(2).reduce, 0)
    shard_transformer(model, rank=0, world_size=2, all_reduce=reduce)
    with pytest.raises(ValueError, match="unsharded"):
        shard_transformer(model, rank=0, world_size=2, all_reduce=reduce)


_CANVASES = (DiffusionResolutionSpec(64, 32, 32), DiffusionResolutionSpec(32, 64, 32))


@torch.no_grad()
def _trajectory(encoder, dit, vae):
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(8, 24), latent_shape=(32, 16), prompt_dtype=torch.float32
    )
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=2, max_text_tokens=8, layout=layout, resolutions=_CANVASES, device=torch.device("cpu")
    )
    encode = _EncodeGraphForward(encoder, buffers, token_capacity=8, max_text_tokens=8, prompt_dtype=torch.float32)
    denoiser = MiniMaxH3ImageDenoiser(
        dit, width=64, height=32, text_seq_len=8, spatial_compression_ratio=4,
        resolutions=tuple((s.width, s.height) for s in _CANVASES),
    )
    denoise = _DenoiseGraphForward(
        denoiser, buffers, patch_tokens=32, patch_dim=16, max_text_tokens=8, text_embed_dim=24,
        prompt_dtype=torch.float32,
    )
    outputs = []
    for index, spec in enumerate(_CANVASES):
        _seed_buffers_for_capture(buffers, resolution=spec, token_capacity=8, steps=6)
        buffers.token_ids[:4] = torch.tensor([3, 7, 5, 9])
        buffers.query_lengths[0] = 4
        buffers.sampling_seed[0] = 173 + index
        encode()
        steps = []
        for step in range(FIXED_PDD_STEPS):
            buffers.diffusion_step_index[0] = step
            denoise()
            assert buffers.arena.slot_view(1, "step_index").item() == step + 1
            steps.append(buffers.arena.slot_view(1, "latents").clone())
        decoder = MiniMaxH3ImageDecoder(vae, width=spec.width, height=spec.height, squeeze_batch=False)
        _DecodeGraphForward(decoder, buffers, resolution=spec, patch_dim=16)()
        assert buffers.completion_records[0, 0, 5] == STATUS_FINISHED
        outputs.append((torch.stack(steps), buffers.rgb_outputs[spec.output_buffer_name]))
        before = buffers.arena.backing.clone()
        buffers.live_rows.zero_()
        denoise()
        assert torch.equal(buffers.arena.backing, before)
        assert buffers.completion_records[0, 0, 5] == STATUS_INACTIVE
        assert not buffers.arena.backing[0].any()
    return outputs


@pytest.mark.parametrize("world", [1, 2, 4])
def test_all_ranks_match_dense_encode_six_steps_and_decode(world):
    encoder = MiniMaxH3ImageTextEncoder(_text(), output_layer=2).eval()
    dit = _dit()
    vae = _vae()
    reference = _trajectory(encoder, dit, vae)
    collective = _RankSum(world)
    catalog = DenoiseReductions(dit, _CANVASES, 8)
    shards = [deepcopy(dit) for _ in range(world)]
    for rank, shard in enumerate(shards):
        shard_transformer(shard, rank=rank, world_size=world, all_reduce=partial(collective.reduce, rank))
    with ThreadPoolExecutor(max_workers=world) as pool:
        ranks = list(pool.map(lambda shard: _trajectory(encoder, shard, vae), shards))
    if world == 1:
        assert not collective.rows
    else:
        # Two projection sums per refiner, three per packed block, including
        # inactive calls. No rank can skip a collective based on device data.
        assert collective.rows == [8, 8, 18, 40, 40, 18, 40, 40] * (2 * 7)
        assert sorted(set(collective.rows)) == list(catalog.rows)
    for rank in ranks:
        for i, ((latents, rgb), (expected, pixels)) in enumerate(zip(rank, reference, strict=True)):
            assert torch.equal(latents, ranks[0][i][0])
            assert torch.equal(rgb, ranks[0][i][1])
            torch.testing.assert_close(latents, expected, rtol=0, atol=0 if world == 1 else 1e-5)
            torch.testing.assert_close(rgb, pixels, rtol=0, atol=0 if world == 1 else 1)


@pytest.mark.parametrize("world", [2, 4])
def test_sharded_checkpoint_routes_packed_halves_and_declares_only_local_storage(tmp_path, world):
    text, dit, vae = _text(), _dit(), _vae()
    text.config.save_pretrained(tmp_path / "text_encoder")
    dit.save_pretrained(tmp_path / "transformer_diffusers", max_shard_size="64KB")
    vae.save_pretrained(tmp_path / "vae_diffusers")
    tensors = {}
    for path in _diffusers_manifest(tmp_path / "transformer_diffusers").shard_paths:
        tensors.update(load_file(path))
    vae_tensors = load_file(_diffusers_manifest(tmp_path / "vae_diffusers").shard_paths[0])
    collective = _RankSum(world)
    shards = []
    for rank in range(world):
        raw_text, local, decoder = checkpoint_modules(tmp_path)
        encoder = MiniMaxH3ImageTextEncoder(raw_text, output_layer=2)
        shard_transformer(local, rank=rank, world_size=world, all_reduce=partial(collective.reduce, rank))
        stacked = {name: torch.empty((6, *p.shape)) for name, p in dit.pdd_proj_out[0].named_parameters()}
        for module, weights, options in (
            (encoder, text.state_dict(), {"prefix": "model.language_model."}),
            (local, tensors, {"stacked": stacked}),
            (decoder, vae_tensors, {}),
        ):
            load_parameters(module, weights, torch.device("cpu"), torch.bfloat16, torch.Tensor.copy_, **options)
            assert not any(t.is_meta for t in (*module.parameters(), *module.buffers()))
        assert torch.equal(encoder.embed_tokens.weight, text.model.language_model.embed_tokens.weight.bfloat16())
        assert torch.equal(local.time_embedder.linear_1.weight, dit.time_embedder.linear_1.weight)
        assert torch.equal(local.proj_in.weight, dit.proj_in.weight)
        assert torch.equal(local.rope.inv_freq, dit.rope.inv_freq)
        assert torch.equal(decoder.decoder.rope.inv_freq, vae.decoder.rope.inv_freq)
        assert torch.equal(stacked["weight"], torch.stack([p.weight for p in dit.pdd_proj_out]))
        assert torch.equal(stacked["bias"], torch.stack([p.bias for p in dit.pdd_proj_out]))
        variants = {
            patches: MiniMaxH3ImageDenoiser(
                local, width=width, height=32, text_seq_len=8, spatial_compression_ratio=4,
                pdd_heads=(stacked["weight"], stacked["bias"]),
            ) for patches, width in ((16, 32), (32, 64))
        }
        declaration = declare_minimax_h3_image_weights(encoder, local, decoder, denoise_modules=variants)
        views = weight_payload_request(declaration)["views"]
        expected = [*encoder.parameters(), *decoder.parameters(), *stacked.values()]
        expected.extend(p for name, p in local.named_parameters() if not name.startswith("pdd_proj_out."))
        assert sorted(v["address"] for v in views) == sorted(t.data_ptr() for t in expected)
        for tensor in expected:
            assert tensor.is_contiguous() and tensor.untyped_storage().nbytes() == tensor.nbytes
        shards.append(local)

    for key, value in tensors.items():
        parts = [s.get_parameter(key) for s in shards]
        if key.endswith("ff.net.0.proj.weight"):
            merged = torch.cat([p.unflatten(0, (2, -1)) for p in parts], 1).flatten(0, 1)
        elif key.endswith(("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight")):
            merged = torch.cat(parts, 0)
        elif key.endswith(("attn.to_out.0.weight", "ff.net.2.weight", "adaln_proj.linear.weight")):
            merged = torch.cat(parts, 1)
        else:
            assert all(torch.equal(p, parts[0]) for p in parts)
            merged = parts[0]
        assert torch.equal(merged, value.to(merged.dtype)), key

    # Exercise the routed BF16 matrices with the checkpoint's FP32 islands.
    for module in (dit.context_embedder, dit.token_refiner, dit.transformer_blocks, dit.norm_out):
        module.bfloat16()
    latents = torch.randn(1, 16, 16)
    prompt = torch.randn(1, 8, 24, dtype=torch.bfloat16)

    @torch.no_grad()
    def velocities(model):
        denoiser = MiniMaxH3ImageDenoiser(model, width=32, height=32, text_seq_len=8, spatial_compression_ratio=4)
        return torch.stack([denoiser.predict_velocity(latents, prompt, i) for i in (0, 3, 5)])

    reference = velocities(dit)
    with ThreadPoolExecutor(max_workers=world) as pool:
        for result in pool.map(velocities, shards):
            torch.testing.assert_close(result, reference, rtol=0, atol=0.03)


def test_rank_loader_rejects_missing_and_misshaped_weights():
    dense = _dit()
    local = deepcopy(dense)
    shard_transformer(local, rank=0, world_size=2, all_reduce=partial(_RankSum(2).reduce, 0))
    state = dense.state_dict()
    key = "transformer_blocks.0.attn.to_q.weight"
    state[key] = torch.cat([state[key], state[key]])
    with pytest.raises(ValueError, match="shape mismatch"):
        load_parameters(local, state, torch.device("cpu"), torch.bfloat16, torch.Tensor.copy_)
    del state[key]
    with pytest.raises(ValueError, match="missing .*to_q.weight"):
        load_parameters(local, state, torch.device("cpu"), torch.bfloat16, torch.Tensor.copy_)
