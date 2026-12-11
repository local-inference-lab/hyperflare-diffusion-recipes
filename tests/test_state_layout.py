# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `STATE_ROWS`-compatible diffusion slot byte-row layout and arena views."""

from __future__ import annotations

import pytest
import torch

from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import (
    STATE_ROW_ALIGNMENT,
    estimate_diffusion_state_row_bytes,
)


def test_layout_alignment_and_ignition_parity():
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(64, 128),
        latent_shape=(16, 32, 32),
        prompt_dtype=torch.bfloat16,
        latent_dtype=torch.float32,
        extra_regions=(("velocity", (16, 32, 32), torch.float32),),
    )

    assert layout.row_bytes % STATE_ROW_ALIGNMENT == 0
    for region in layout.regions:
        assert region.offset % STATE_ROW_ALIGNMENT == 0

    # Pure-Python estimator used by recipe.py must match DiffusionStateLayout byte-for-byte.
    estimated = estimate_diffusion_state_row_bytes(
        prompt_shape=(64, 128),
        latent_shape=(16, 32, 32),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
        extra_regions=(("velocity", (16, 32, 32), "float32"),),
    )
    assert layout.row_bytes == estimated

    # Ignition StateLayout must agree on every region offset and total row stride.
    ignition_layout = layout.to_ignition_layout()
    assert ignition_layout.row_bytes == layout.row_bytes
    for reg, ign_reg in zip(layout.regions, ignition_layout.regions, strict=True):
        assert (reg.name, reg.offset, reg.shape, reg.dtype) == (
            ign_reg.name,
            ign_reg.offset,
            ign_reg.shape,
            ign_reg.dtype,
        )


def test_arena_pack_unpack_and_slot_isolation():
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(8, 16),
        latent_shape=(4, 4, 4),
    )
    arena = DiffusionStateArena.allocate(layout, slots=4, device="cpu")
    assert arena.backing.shape == (4, layout.row_bytes)
    assert arena.backing.dtype == torch.uint8

    with pytest.raises(ValueError, match="reserved null slot"):
        arena.pack_slot(0, {"step_index": 1})

    prompt_1 = torch.randn((8, 16), dtype=torch.bfloat16)
    latent_1 = torch.randn((4, 4, 4), dtype=torch.float32)
    arena.pack_slot(
        1,
        {
            "prompt_embeds": prompt_1,
            "text_length": 5,
            "latents": latent_1,
            "step_index": 2,
            "seed": 1234567890123,
        },
    )

    # Zero-copy views reflect packed bytes directly and leave null slot 0 and slot 2 untouched.
    unpacked_1 = arena.unpack_slot(1)
    assert torch.equal(unpacked_1["prompt_embeds"], prompt_1)
    assert int(unpacked_1["text_length"].item()) == 5
    assert torch.equal(unpacked_1["latents"], latent_1)
    assert int(unpacked_1["step_index"].item()) == 2
    assert int(unpacked_1["seed"].item()) == 1234567890123

    assert torch.count_nonzero(arena.backing[0]) == 0
    assert torch.count_nonzero(arena.backing[2]) == 0

    # Round-trip flat byte vector pack/unpack.
    flat = arena.pack_row_bytes(
        {
            "prompt_embeds": prompt_1,
            "text_length": 5,
            "latents": latent_1,
            "step_index": 2,
            "seed": 1234567890123,
        }
    )
    assert torch.equal(flat, arena.backing[1])
    roundtrip = arena.unpack_row_bytes(flat)
    assert torch.equal(roundtrip["latents"], latent_1)
    assert int(roundtrip["seed"].item()) == 1234567890123


@pytest.mark.parametrize(
    "device_str",
    ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []),
)
def test_arena_gather_and_scatter_respect_null_slot_and_active_mask(device_str):
    device = torch.device(device_str)
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=(4, 8), latent_shape=(2, 4, 4))
    arena = DiffusionStateArena.allocate(layout, slots=4, device=device)

    src = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32, device=device).reshape(2, 2, 4, 4) + 1.0
    rows = torch.tensor([0, 2], dtype=torch.int64, device=device)
    active = torch.tensor([1, 1], dtype=torch.int32, device=device)

    # Row 0 targets null slot 0 and must be ignored when allow_zero=False; row 1 writes slot 2.
    arena.scatter_region("latents", src, rows, active, allow_zero=False)
    assert torch.count_nonzero(arena.slot_view(0, "latents")) == 0
    assert torch.equal(arena.slot_view(2, "latents"), src[1])

    gathered = torch.empty((2, 2, 4, 4), dtype=torch.float32, device=device)
    arena.gather_region("latents", torch.tensor([2, 0], dtype=torch.int64, device=device), gathered)
    assert torch.equal(gathered[0], src[1])
    assert torch.count_nonzero(gathered[1]) == 0
