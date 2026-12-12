# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU planning, fixed-slot replay and tiled Wan parity for Cosmos3-Super-Text2Image-4Step."""

from dataclasses import replace

import pytest
import torch
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, fit

from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateArena
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
    PreparationConfig,
    _cosmos3_omni_identity,
    _diffusion_state_layout,
    _OmniDiffusionBuffers,
    _OmniDiffusionDecodeForward,
    _OmniDiffusionDenoiseForward,
    _OmniDiffusionEncodeForward,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.model import (
    Cosmos3DistilledDenoiser,
    Cosmos3TextPrefixEncoder,
    Cosmos3WanDecoder,
    patchify_cosmos3_latents,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import RECIPE
from tests.test_cosmos3_t2i import (
    _assert_diffusion_completion_record,
    _tiny_cosmos3_transformer,
    _tiny_wan_vae,
)


def test_cosmos_memory_options_round_trip_and_account_for_padded_slots(tmp_path):
    checkpoint = RECIPE.checkpoints[0]
    model = resolve(checkpoint.alias)
    config = tmp_path / "config.toml"
    config.touch()
    base = ["export", checkpoint.alias, "--config", str(config)]

    def options(*flags):
        return resolve_parameters(model, parse_args([*base, *flags], recipes=(RECIPE,)))

    defaults = options()
    assert defaults.diffusion_prefix == "cached" and defaults.vae_tile_size == 0
    assert defaults.quantization == "mxfp8"
    compact = options("--diffusion-prefix", "recompute", "--vae-tile-size", "512", "--max-concurrency", "3")
    ctx = ParameterContext(recipe=RECIPE, checkpoint=checkpoint, defaults=RECIPE.parameters)
    manifest = compact.manifest_parameters(ctx)
    assert ("diffusion_prefix", ParameterScope.COMBINE, "recompute") in manifest
    assert ("vae_tile_size", ParameterScope.COMBINE, 512) in manifest
    assert options(*compact.reproduction_args(ctx)) == compact

    gpu = Gpu(index=0, name="SM120", uuid="GPU-0", total_bytes=8 << 30, free_bytes=8 << 30, capability=(12, 0))
    cached_plan = fit(RECIPE, checkpoint, (gpu,), parameters=defaults)
    compact_plan = fit(RECIPE, checkpoint, (gpu,), parameters=compact)
    assert cached_plan.weights_bytes == checkpoint.device_bytes
    assert not compact_plan.fits and compact_plan.weights_bytes > 8 << 30
    assert compact_plan.costs == cached_plan.costs  # Text continuation and page geometry are independent.
    # Three live requests still require four physical slots and the reserved null slot.
    kv_bytes = 512 * 64 * 2 * 8 * 128 * 2
    assert cached_plan.weights_bytes - compact_plan.weights_bytes == 5 * (kv_bytes - 512 * 4)
    assert compact.diffusion_state_bytes() == 5 * (512 * 4 + 1024 * 192 * 4 + 3 * 256)
    bf16 = replace(compact, quantization="bf16")
    assert fit(RECIPE, checkpoint, (gpu,), parameters=bf16).weights_bytes >= checkpoint.stored_bytes


@pytest.mark.parametrize("kwargs", [
    {"diffusion_prefix": "compressed"}, {"vae_tile_size": -256}, {"vae_tile_size": 257}, {"vae_tile_size": 1792},
])
def test_invalid_memory_options(kwargs):
    with pytest.raises(UsageError):
        replace(RECIPE.parameters, **kwargs).validate(ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0]))
    with pytest.raises(UsageError):
        PreparationConfig(parameters=replace(RECIPE.parameters, **kwargs))


def _stages(transformer, vae, *, mode, resolution, bucket, tile_size):
    params = replace(RECIPE.parameters, diffusion_prefix=mode, max_text_tokens=32)
    cfg = transformer.config
    layout = _diffusion_state_layout(params, cfg, resolution.patch_tokens, transformer.proj_in.weight.dtype)
    buffers = _OmniDiffusionBuffers(
        frame_index=torch.tensor([0], dtype=torch.int32),
        submission_sequence=torch.tensor([17]),
        completion_records=torch.zeros(2, 2, COMPLETION_RECORD_FIELDS, dtype=torch.int64),
        row_slot_ids=torch.tensor([1, -1], dtype=torch.int32),
        row_generations=torch.tensor([3, 0]),
        live_rows=torch.tensor([1], dtype=torch.int32),
        diffusion_state_rows=torch.tensor([[2], [1]], dtype=torch.int32),
        diffusion_token_ids=torch.arange(1, 33, dtype=torch.int32),
        diffusion_query_lengths=torch.tensor([bucket, 0], dtype=torch.int32),
        diffusion_sampling_seed=torch.tensor([1234, 0]),
        image_width=torch.tensor([resolution.width, 0], dtype=torch.int32),
        image_height=torch.tensor([resolution.height, 0], dtype=torch.int32),
        diffusion_step_count=torch.tensor([4, 0], dtype=torch.int32),
        diffusion_step_index=torch.zeros(2, dtype=torch.int32),
        arena=DiffusionStateArena.allocate(layout, 3, "cpu"),
        rgb_outputs={resolution.output_buffer_name: torch.empty(1, resolution.height, resolution.width, 3, dtype=torch.uint8)},
    )
    encoder = Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32, prefix_ids=(41, 42), suffix_ids=(43, 44))
    encode = _OmniDiffusionEncodeForward(encoder, buffers, token_capacity=bucket, recompute_prefix=mode == "recompute")
    denoiser = Cosmos3DistilledDenoiser(
        transformer, width=resolution.width, height=resolution.height, text_seq_len=32, vae_spatial_compression=4,
    )
    denoise = _OmniDiffusionDenoiseForward(
        denoiser, buffers, patch_tokens=resolution.patch_tokens, patch_dim=cfg.patch_latent_dim,
        prefix_encoder=Cosmos3TextPrefixEncoder(transformer, max_text_tokens=32) if mode == "recompute" else None,
    )
    decoder = Cosmos3WanDecoder(
        vae, width=resolution.width, height=resolution.height, squeeze_batch=False, tile_size=tile_size,
    )
    decode = _OmniDiffusionDecodeForward(decoder, buffers, resolution=resolution, patch_dim=cfg.patch_latent_dim)
    return buffers, encode, denoise, decode


@pytest.mark.parametrize("width,height,bucket,length", [(64, 32, 16, 7), (32, 64, 32, 32)])
@torch.no_grad()
def test_recomputed_prefix_matches_cached_steps_and_preserves_inactive_slots(width, height, bucket, length):
    torch.manual_seed(47)
    transformer = _tiny_cosmos3_transformer()
    vae = _tiny_wan_vae()
    resolution = DiffusionResolutionSpec(width, height, width * height // 64)
    args = {"resolution": resolution, "bucket": bucket, "tile_size": 32}
    cached, encode_kv, denoise_kv, decode_kv = _stages(transformer, vae, mode="cached", **args)
    compact, encode_ids, denoise_ids, decode_ids = _stages(transformer, vae, mode="recompute", **args)
    assert compact.arena.backing.nbytes < cached.arena.backing.nbytes
    for buffers, encode in ((cached, encode_kv), (compact, encode_ids)):
        buffers.diffusion_query_lengths[0] = length
        buffers.arena.backing[2].fill_(89)
        encode()
        buffers.diffusion_token_ids.fill_(-1)  # The next submission owns the input buffer.
        assert buffers.arena.slot_view(1, "seed").item() == 1234
        assert buffers.arena.slot_view(1, "text_length").item() == min(length + 4, 32)
    expected = [41, 42, *range(1, min(length, 28) + 1), 43, 44]
    assert compact.arena.slot_view(1, "prompt_embeds").tolist() == expected + [0] * (32 - len(expected))

    for step in range(4):
        for buffers, denoise in ((cached, denoise_kv), (compact, denoise_ids)):
            buffers.diffusion_step_index[0] = step
            denoise()
            assert buffers.arena.slot_view(1, "step_index").item() == step + 1
            _assert_diffusion_completion_record(
                buffers.completion_records, frame=0, slot=1, generation=3, sequence=17,
                consumed=step + 1, generated=step + 1, status=STATUS_RUNNING,
            )
        torch.testing.assert_close(compact.arena.slot_view(1, "latents"), cached.arena.slot_view(1, "latents"))
        if step == 0:
            first = compact.arena.slot_view(1, "latents").clone()
    decode_kv()
    decode_ids()
    assert torch.equal(decode_kv.rgb_output, decode_ids.rgb_output)
    _assert_diffusion_completion_record(
        compact.completion_records, frame=0, slot=1, generation=3, sequence=17, consumed=4, generated=4,
        status=STATUS_FINISHED,
    )
    assert not compact.arena.backing[0].any()
    assert (compact.arena.backing[2] == 89).all()
    compact.diffusion_step_index[0] = 0
    denoise_ids()
    assert torch.equal(first, compact.arena.slot_view(1, "latents"))
    compact.diffusion_sampling_seed[0] = 4321
    denoise_ids()
    assert not torch.equal(first, compact.arena.slot_view(1, "latents"))
    before = compact.arena.backing.clone()
    compact.diffusion_token_ids.fill_(5)
    for live, slot in ((0, 1), (1, -1), (1, 2)):
        compact.live_rows.fill_(live)
        compact.row_slot_ids[0] = slot
        for stage in (encode_ids, denoise_ids, decode_ids):
            stage()
            assert not compact.completion_records[0].any()
            assert torch.equal(compact.arena.backing, before)


def test_memory_modes_separate_core_identities():
    cfg = _tiny_cosmos3_transformer().config
    args = {
        "model_id": RECIPE.checkpoints[0].repository,
        "cfg": cfg,
        "quantization": "mxfp8",
        "context": 128,
        "prefill_chunk": 64,
        "max_text_tokens": 32,
        "resolutions": (DiffusionResolutionSpec(64, 32, 32),),
    }
    identities = {
        _cosmos3_omni_identity(**args, diffusion_prefix=mode, vae_tile_size=side)
        for mode in ("cached", "recompute") for side in (0, 512)
    }
    assert len(identities) == 4


@pytest.mark.parametrize("width,height", [(64, 64), (104, 56), (56, 104), (104, 120)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_wan_tiles_match_diffusers_including_partial_edges(width, height, dtype):
    torch.manual_seed(53)
    vae = _tiny_wan_vae(dtype=dtype)
    latents = torch.randn(1, 4, 1, height // 4, width // 4)
    packed = patchify_cosmos3_latents(latents)
    decoder = Cosmos3WanDecoder(vae, width=width, height=height, tile_size=64, squeeze_batch=False)
    actual = decoder(packed)
    vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64,
                      tile_sample_stride_height=48, tile_sample_stride_width=48)
    z = latents.to(dtype) / decoder.latents_inv_std + decoder.latents_mean
    reference = vae.decode(z).sample[:, :, 0].float()
    expected = ((reference * 0.5 + 0.5) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
    if max(width, height) > 64:
        full_frame = Cosmos3WanDecoder(vae, width=width, height=height, squeeze_batch=False)
        assert not torch.equal(actual, full_frame(packed))


def test_tile_stride_must_cover_whole_latent_pixels():
    with pytest.raises(ValueError, match="tile_size"):
        Cosmos3WanDecoder(_tiny_wan_vae(), tile_size=20)
