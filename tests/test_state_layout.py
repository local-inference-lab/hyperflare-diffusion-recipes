# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `STATE_ROWS`-compatible diffusion slot byte-row layout and arena views."""

from __future__ import annotations

from dataclasses import replace

from ignition.parameters import ParameterContext
import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from hyperflare_diffusion_recipes.components.prefix_kv import _transfer, _transfer_prefix, gather_prefix, scatter_prefix
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import (
    STATE_ROW_ALIGNMENT,
    estimate_diffusion_state_row_bytes,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super.recipe import RECIPE as SUPER
from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.recipe import RECIPE as T2I


def test_prefix_rows_preserve_inactive_slots_and_gather_wider_image_profiles():
    shape = (3, 2, 1, 4, 7, 8)
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=shape, latent_shape=(10, 4))
    arena = DiffusionStateArena.allocate(layout, slots=4, device="cpu")
    arena.backing.fill_(99)
    before = arena.backing.clone()
    prefix = torch.arange(3 * 2 * 4 * 7 * 8).reshape(3, 2, 1, 4, 7, 8).bfloat16()
    for slot, active in ((0, 1), (3, 0), (4, 1), (-1, 1)):
        scatter_prefix(arena, "prompt_embeds", torch.tensor([slot]), torch.tensor([active]), prefix)
    assert torch.equal(arena.backing, before)
    row = torch.tensor([2])
    scatter_prefix(arena, "prompt_embeds", row, torch.tensor([1]), prefix)
    for patches in (3, 10):
        planes = gather_prefix(arena, "prompt_embeds", row, 7, patches)
        assert planes.is_contiguous() and planes.shape[-2] == 7 + patches
        assert torch.equal(planes[..., :7, :], prefix)
        planes[..., 7:, :].fill_(42)
    assert torch.equal(arena.backing[[0, 1, 3]], before[[0, 1, 3]])
    assert torch.equal(arena.slot_view(2, "prompt_embeds"), prefix)
    assert (arena.slot_view(2, "latents").view(torch.uint8) == 99).all()
    with pytest.raises(ValueError, match="text prefix"):
        gather_prefix(arena, "prompt_embeds", row, 8, 1)
    with pytest.raises(ValueError, match="text prefix"):
        _transfer(arena, "prompt_embeds", row, prefix[..., :6, :].contiguous(), 7)


@pytest.mark.parametrize("triton_kernel", [False, True])
def test_prefix_transfer_copies_only_text_across_different_plane_strides(triton_kernel):
    text, dim = 9, 64
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=(2, 2, 1, 2, text, dim), latent_shape=(4, 8))
    arena = DiffusionStateArena.allocate(layout, slots=3, device="cpu")
    pool = arena.region("prompt_embeds")
    row, active = torch.tensor([1]), torch.tensor([1])
    buffer = torch.arange(8 * 13 * dim).reshape(2, 2, 1, 2, 13, dim).bfloat16()
    prefix = buffer[..., :text, :].clone()
    for scatter in (True, False):
        if not scatter:
            buffer.fill_(-1)
        mask = active if scatter else None
        if triton_kernel:
            InterpretedFunction(_transfer_prefix.fn)[(2, 8)](
                pool, buffer, row, mask, arena.memory_capacity, pool.stride(0), pool.stride(-3),
                buffer.stride(-3), text * dim, scatter, 512,
            )
        else:
            _transfer(arena, "prompt_embeds", row, buffer, text, mask)
        assert torch.equal(pool[1], prefix)
    assert torch.equal(buffer[..., :text, :], prefix)
    assert (buffer[..., text:, :] == -1).all()
    assert not arena.slot_view(1, "latents").count_nonzero()
    assert not arena.backing[[0, 2]].count_nonzero()


@pytest.mark.parametrize("recipe,copies,default_rows", [(T2I, 1, 5), (SUPER, 2, 3)])
@pytest.mark.parametrize("custom", [False, True])
def test_cosmos_costs_charge_text_per_slot_and_one_sdpa_buffer_per_branch(recipe, copies, default_rows, custom):
    defaults = recipe.parameters
    params = defaults
    if custom:
        params = replace(defaults, max_concurrency=3, max_text_tokens=256,
                         resolutions=replace(defaults.resolutions, catalog="768x768,1536x1024"))
    base = recipe.ranks[1]
    costs = params.adjust_rank_costs(base, ParameterContext(recipe=recipe, root=params))
    rows = 5 if custom else default_rows
    patches = 48 * 32 if custom else 32 * 32
    kv_bytes = copies * 64 * 2 * 8 * 128 * 2
    pool_delta = (rows * params.max_text_tokens - default_rows * defaults.max_text_tokens) * kv_bytes
    scratch = (params.max_text_tokens + patches) * kv_bytes
    assert costs.graph_bytes == base.with_image_slots(params.max_concurrency).graph_bytes + pool_delta + scratch
    assert costs.state_row_bytes == base.state_row_bytes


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
