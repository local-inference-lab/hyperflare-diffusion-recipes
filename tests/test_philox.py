# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for deterministic, CUDA-graph-safe Philox 4x32-10 Gaussian noise generation."""

from __future__ import annotations

import pytest
import torch

from hyperflare_diffusion_recipes.components.philox import (
    PhiloxGaussianNoise,
    philox4x32_10_uint32,
    philox_normal,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)


@pytest.mark.parametrize(
    ("ctr", "key", "expected"),
    [
        # Published Random123 Philox 4x32-10 known-answer test vectors.
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (0xFFFFFFFF, 0xFFFFFFFF),
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox4x32_10_random123_kat(ctr, key, expected):
    tensors = [torch.tensor([word], dtype=torch.int64) for word in (*ctr, *key)]
    out = philox4x32_10_uint32(*tensors)
    actual = tuple(int(word.item()) for word in out)
    assert actual == expected


def test_philox_normal_distribution_and_finiteness():
    samples = philox_normal((4, 16, 64, 64), seed=42)
    assert samples.shape == (4, 16, 64, 64)
    assert samples.dtype == torch.float32
    assert torch.isfinite(samples).all()

    mean = samples.mean().item()
    std = samples.std(unbiased=False).item()
    skew = (((samples - mean) / std) ** 3).mean().item()
    kurtosis = (((samples - mean) / std) ** 4).mean().item()
    assert abs(mean) < 0.01
    assert abs(std - 1.0) < 0.01
    assert abs(skew) < 0.03
    assert abs(kurtosis - 3.0) < 0.06


def test_philox_normal_determinism_and_high_bit_uint64_seed():
    high_seed_int = (1 << 63) + 0x123456789ABCDEF
    high_seed_u64 = torch.tensor([high_seed_int], dtype=torch.uint64)
    high_seed_i64 = high_seed_u64.view(torch.int64)

    a = philox_normal((2, 17, 19), seed=high_seed_int)
    b = philox_normal((2, 17, 19), seed=high_seed_u64)
    c = philox_normal((2, 17, 19), seed=high_seed_i64)
    assert torch.equal(a, b)
    assert torch.equal(a, c)

    different_seed = philox_normal((2, 17, 19), seed=high_seed_int - 1)
    different_sub = philox_normal((2, 17, 19), seed=high_seed_int, subsequence=1)
    different_off = philox_normal((2, 17, 19), seed=high_seed_int, offset=1)
    assert not torch.equal(a, different_seed)
    assert not torch.equal(a, different_sub)
    assert not torch.equal(a, different_off)


def test_philox_single_seed_from_strided_state_rows():
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=(4, 8), latent_shape=(2, 4, 4))
    arena = DiffusionStateArena.allocate(layout, slots=2, device="cpu")
    seed = 0x123456789ABCDEF
    arena.pack_slot(1, {"seed": seed})
    live_seeds = arena.region("seed")[1:, 0]

    shape = (1, 2, 4, 4)
    noise = PhiloxGaussianNoise(shape, batched_seed=True)
    assert torch.equal(noise(live_seeds), philox_normal(shape, seed))


def test_philox_normal_batched_seed_matches_independent_rows():
    seeds = torch.tensor([11, 29, 999999999999], dtype=torch.int64)
    batched = philox_normal((3, 8, 8), seed=seeds)
    for row, seed in enumerate(seeds.tolist()):
        single = philox_normal((1, 8, 8), seed=seed)
        assert torch.equal(batched[row : row + 1], single)


def test_philox_module_matches_functional():
    module = PhiloxGaussianNoise((1, 24, 16, 16), dtype=torch.float32)
    seed = torch.tensor([123456789], dtype=torch.int64)
    expected = philox_normal((1, 24, 16, 16), seed=seed, subsequence=7, offset=3)
    actual = module(seed, subsequence=7, offset=3)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture check")
def test_philox_cuda_graph_capture_and_bit_exact_replay():
    device = torch.device("cuda:0")
    shape = (1, 16, 64, 64)
    generator_mod = PhiloxGaussianNoise(shape, dtype=torch.float32).to(device)
    seed_buf = torch.tensor([42], dtype=torch.int64, device=device)

    # Warm up before capture.
    warmup = generator_mod(seed_buf)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = generator_mod(seed_buf)

    graph.replay()
    torch.cuda.synchronize(device)
    replay_1 = captured_out.clone()

    graph.replay()
    torch.cuda.synchronize(device)
    replay_2 = captured_out.clone()

    # Bit-exact repeatability across replays and against CPU reference.
    cpu_ref = philox_normal(shape, seed=42, device="cpu")
    assert torch.equal(warmup, replay_1)
    assert torch.equal(replay_1, replay_2)
    assert torch.allclose(replay_1.cpu(), cpu_ref, atol=1e-6, rtol=0.0)

    # Updating the seed buffer in-place produces the new seed's exact stream on replay.
    seed_buf.fill_(987654321)
    graph.replay()
    torch.cuda.synchronize(device)
    cpu_ref_new = philox_normal(shape, seed=987654321, device="cpu")
    assert not torch.equal(captured_out, replay_1)
    assert torch.allclose(captured_out.cpu(), cpu_ref_new, atol=1e-6, rtol=0.0)
