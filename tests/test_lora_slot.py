# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for fixed-VA dynamic LoRA adapter slot pooling and epilogue dispatch."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from hyperflare_diffusion_recipes.components import lora_slot
from hyperflare_diffusion_recipes.components.lora_slot import (
    DISABLED_LORA_SLOT,
    LoraAdapterPool,
    LoraLayerSpec,
    LoraSlotLinear,
    apply_lora_slot_epilogue,
)


def _reference_linear_lora(
    base_out: torch.Tensor,
    x: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    *,
    scale: float,
    alpha: float | None = None,
) -> torch.Tensor:
    rank = w_a.shape[0]
    eff_scale = scale * (float(alpha) / float(rank) if alpha is not None else 1.0)
    delta = (x.to(torch.float32) @ w_a.to(torch.float32).T) @ w_b.to(torch.float32).T
    return (base_out.to(torch.float32) + eff_scale * delta).to(base_out.dtype)


def test_lora_pool_fixed_va_hotswap_and_exact_bypass():
    specs = (
        LoraLayerSpec("blocks.0.to_q", in_features=32, out_features=24),
        LoraLayerSpec("blocks.0.to_v", in_features=32, out_features=16),
    )
    pool = LoraAdapterPool(
        specs,
        num_slots=3,
        max_rank=16,
        batch_capacity=1,
        dtype=torch.bfloat16,
        device="cpu",
    )

    # Record initial virtual addresses and total physical bytes.
    q_buf = pool.layer("blocks.0.to_q")
    v_buf = pool.layer("blocks.0.to_v")
    initial_ptrs = (
        pool.slot_indices.data_ptr(),
        pool.lora_scales.data_ptr(),
        q_buf.a_data_ptr,
        q_buf.b_data_ptr,
        v_buf.a_data_ptr,
        v_buf.b_data_ptr,
    )
    assert pool.total_bytes() == sum(t.nbytes for t in pool.numeric_tensors())
    assert pool.find_idle_slot() == 0

    gen = torch.Generator(device="cpu").manual_seed(2026)
    a0_q = torch.randn(8, 32, generator=gen) * 0.1
    b0_q = torch.randn(24, 8, generator=gen) * 0.1
    a0_v = torch.randn(8, 32, generator=gen) * 0.1
    b0_v = torch.randn(16, 8, generator=gen) * 0.1

    meta0 = pool.load_adapter_dict(
        0,
        "style-cyberpunk",
        {
            "blocks.0.to_q.lora_A.weight": a0_q,
            "blocks.0.to_q.lora_B.weight": b0_q,
            "blocks.0.to_v.lora_down.weight": a0_v,
            "blocks.0.to_v.lora_up.weight": b0_v,
        },
        alpha=16.0,
    )
    assert meta0.is_loaded
    assert meta0.rank == 8
    assert meta0.alpha == 16.0
    assert meta0.generation == 1
    assert meta0.active_layers == ("blocks.0.to_q", "blocks.0.to_v")

    # Load a partial rank-16 adapter into slot 1 (only to_q; to_v must remain zero).
    a1_q = torch.randn(16, 32, generator=gen) * 0.1
    b1_q = torch.randn(24, 16, generator=gen) * 0.1
    meta1 = pool.load_adapter_dict(
        1,
        "style-sketch",
        {
            "blocks.0.to_q.lora_A.weight": a1_q,
            "blocks.0.to_q.lora_B.weight": b1_q,
            "blocks.0.to_q.alpha": torch.tensor(8.0),
        },
    )
    assert meta1.rank == 16
    assert meta1.active_layers == ("blocks.0.to_q",)
    assert torch.count_nonzero(v_buf.lora_a[1]) == 0
    assert torch.count_nonzero(v_buf.lora_b[1]) == 0

    x = (torch.randn(2, 4, 32, generator=gen) * 0.5).to(torch.bfloat16)
    base_q = (torch.randn(2, 4, 24, generator=gen) * 0.5).to(torch.bfloat16)
    base_v = (torch.randn(2, 4, 16, generator=gen) * 0.5).to(torch.bfloat16)

    # Default state is disabled -> bit-exact preservation even with NaN in x!
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    out_disabled = pool.apply_layer("blocks.0.to_q", base_q, x_nan)
    assert torch.equal(out_disabled, base_q)

    # Activate slot 0 -> matches rank-8 alpha=16 reference.
    pool.select_slot(0, scale=0.75)
    assert pool.active_slots == frozenset({0})
    assert pool.find_idle_slot() == 2

    # Refuses overwriting active slot 0 unless explicitly overridden.
    with pytest.raises(RuntimeError, match="active slot 0"):
        pool.load_adapter_dict(
            0,
            "bad-overwrite",
            {"blocks.0.to_q.lora_A.weight": a0_q, "blocks.0.to_q.lora_B.weight": b0_q},
        )

    got_q0 = pool.apply_layer("blocks.0.to_q", base_q, x)
    exp_q0 = _reference_linear_lora(base_q, x, a0_q, b0_q, scale=0.75, alpha=16.0)
    torch.testing.assert_close(got_q0, exp_q0, rtol=2e-2, atol=2e-2)

    got_v0 = pool.apply_layer("blocks.0.to_v", base_v, x)
    exp_v0 = _reference_linear_lora(base_v, x, a0_v, b0_v, scale=0.75, alpha=16.0)
    torch.testing.assert_close(got_v0, exp_v0, rtol=2e-2, atol=2e-2)

    # Hot-switch to slot 1 -> to_q updates, partial to_v is exact zero delta.
    pool.select_slot(1, scale=1.0)
    assert pool.active_slots == frozenset({1})
    got_q1 = pool.apply_layer("blocks.0.to_q", base_q, x)
    exp_q1 = _reference_linear_lora(base_q, x, a1_q, b1_q, scale=1.0, alpha=8.0)
    torch.testing.assert_close(got_q1, exp_q1, rtol=2e-2, atol=2e-2)
    got_v1 = pool.apply_layer("blocks.0.to_v", base_v, x)
    assert torch.equal(got_v1, base_v)

    # Disable via scale=0.0 and via disable() -> exact in-place preservation.
    pool.select_slot(1, scale=0.0)
    inplace_q = base_q.clone()
    ret = pool.apply_layer("blocks.0.to_q", inplace_q, x_nan, out=inplace_q)
    assert ret.data_ptr() == inplace_q.data_ptr()
    assert torch.equal(inplace_q, base_q)

    pool.disable()
    assert pool.active_slots == frozenset()
    assert int(pool.slot_indices[0].item()) == DISABLED_LORA_SLOT
    assert float(pool.lora_scales[0].item()) == 0.0

    # Unload slot 0 clears memory in-place without changing any data_ptr.
    meta0_cleared = pool.unload_slot(0)
    assert not meta0_cleared.is_loaded
    assert meta0_cleared.generation == 2
    assert torch.count_nonzero(q_buf.lora_a[0]) == 0

    # Fixed-VA invariant across the entire lifecycle!
    final_ptrs = (
        pool.slot_indices.data_ptr(),
        pool.lora_scales.data_ptr(),
        q_buf.a_data_ptr,
        q_buf.b_data_ptr,
        v_buf.a_data_ptr,
        v_buf.b_data_ptr,
    )
    assert final_ptrs == initial_ptrs


def test_lora_pool_per_row_heterogeneous_batch_and_linear_module():
    gen = torch.Generator(device="cpu").manual_seed(99)
    base_linear = nn.Linear(16, 16, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        base_linear.weight.copy_(
            (torch.randn(16, 16, generator=gen) * 0.2).to(torch.bfloat16)
        )
        base_linear.bias.copy_(
            (torch.randn(16, generator=gen) * 0.1).to(torch.bfloat16)
        )

    pool = LoraAdapterPool(
        (LoraLayerSpec("proj", in_features=16, out_features=16),),
        num_slots=2,
        max_rank=8,
        batch_capacity=4,
        dtype=torch.bfloat16,
        device="cpu",
    )
    a0 = torch.randn(4, 16, generator=gen) * 0.15
    b0 = torch.randn(16, 4, generator=gen) * 0.15
    a1 = torch.randn(8, 16, generator=gen) * 0.15
    b1 = torch.randn(16, 8, generator=gen) * 0.15
    pool.load_adapter_dict(
        0, "a0", {"proj.lora_A.weight": a0, "proj.lora_B.weight": b0}
    )
    pool.load_adapter_dict(
        1, "a1", {"proj.lora_A.weight": a1, "proj.lora_B.weight": b1}
    )

    pool.select_batch_slots([0, DISABLED_LORA_SLOT, 1, 0], [1.0, 1.0, 0.5, 0.0])
    assert pool.active_slots == frozenset({0, 1})

    layer = LoraSlotLinear(base_linear, pool=pool, layer_name="proj", in_place=True)
    x = (torch.randn(4, 16, generator=gen) * 0.5).to(torch.bfloat16)
    base_out = base_linear(x)
    got = layer(x)

    # Row 0: slot 0 active; Row 1: slot -1 disabled; Row 2: slot 1 scale 0.5; Row 3: scale 0.0.
    torch.testing.assert_close(
        got[0:1],
        _reference_linear_lora(base_out[0:1], x[0:1], a0, b0, scale=1.0),
        rtol=2e-2,
        atol=2e-2,
    )
    assert torch.equal(got[1], base_out[1])
    torch.testing.assert_close(
        got[2:3],
        _reference_linear_lora(base_out[2:3], x[2:3], a1, b1, scale=0.5),
        rtol=2e-2,
        atol=2e-2,
    )
    assert torch.equal(got[3], base_out[3])


def test_lora_pool_validation_and_b12x_dispatch_hook(monkeypatch):
    with pytest.raises(ValueError, match="at least one"):
        LoraAdapterPool((), num_slots=1, max_rank=8)
    with pytest.raises(ValueError, match="max_rank"):
        LoraAdapterPool((LoraLayerSpec("p", 16, 16),), num_slots=1, max_rank=12)
    with pytest.raises(TypeError, match="dtype"):
        LoraAdapterPool(
            (LoraLayerSpec("p", 16, 16),),
            num_slots=1,
            max_rank=8,
            dtype=torch.float32,
        )

    pool = LoraAdapterPool(
        (LoraLayerSpec("p", 16, 16),), num_slots=2, max_rank=8, device="cpu"
    )
    with pytest.raises(ValueError, match="incomplete LoRA A/B"):
        pool.load_adapter_dict(0, "broken", {"p.lora_A.weight": torch.zeros(4, 16)})
    with pytest.raises(ValueError, match="exceeds pool max_rank"):
        pool.load_adapter_dict(
            0,
            "too-wide",
            {
                "p.lora_A.weight": torch.zeros(16, 16),
                "p.lora_B.weight": torch.zeros(16, 16),
            },
        )
    with pytest.raises(ValueError, match="finite"):
        pool.select_slot(0, scale=float("nan"))

    # Verify b12x dispatch path is invoked when prefer_b12x=True on CUDA tensors.
    called: list[tuple[tuple[int, ...], bool | None]] = []

    def _fake_b12x(base_2d, x_2d, a, b, slots, scales, *, out=None, use_pdl=None):
        called.append((tuple(base_2d.shape), use_pdl))
        return base_2d if out is None else out

    seen_devices: list[object] = []

    def _fake_resolve(device=None):
        seen_devices.append(device)
        return _fake_b12x

    monkeypatch.setattr(lora_slot, "_resolve_b12x_fused_op", _fake_resolve)
    assert lora_slot.b12x_lora_slot_available("cuda:0") is True
    assert seen_devices == ["cuda:0"]

    # Non-contiguous 3-D out must be rejected rather than silently copying.
    non_contig_out = torch.zeros(2, 16, 3, dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="out must be contiguous"):
        pool.apply_layer(
            "p",
            torch.zeros(2, 3, 16, dtype=torch.bfloat16),
            torch.zeros(2, 3, 16, dtype=torch.bfloat16),
            out=non_contig_out,
        )

    # 3-D [B, S, N] with per-batch-item control tensors of length B works cleanly,
    # while mismatched lengths raise ValueError.
    pool_b2 = LoraAdapterPool(
        (LoraLayerSpec("p", 16, 16),), num_slots=2, max_rank=8, batch_capacity=2
    )
    a0 = torch.randn(4, 16) * 0.1
    b0 = torch.randn(16, 4) * 0.1
    pool_b2.load_adapter_dict(0, "a0", {"p.lora_A.weight": a0, "p.lora_B.weight": b0})
    pool_b2.select_batch_slots([0, DISABLED_LORA_SLOT], [1.0, 1.0])
    base_3d = torch.randn(2, 3, 16).to(torch.bfloat16)
    x_3d = torch.randn(2, 3, 16).to(torch.bfloat16)
    got_3d = pool_b2.apply_layer("p", base_3d, x_3d)
    torch.testing.assert_close(
        got_3d[0],
        _reference_linear_lora(base_3d[0], x_3d[0], a0, b0, scale=1.0),
        rtol=2e-2,
        atol=2e-2,
    )
    assert torch.equal(got_3d[1], base_3d[1])
    with pytest.raises(ValueError, match="slot_indices length"):
        apply_lora_slot_epilogue(
            base_3d,
            x_3d,
            pool_b2.layer("p").lora_a,
            pool_b2.layer("p").lora_b,
            torch.zeros(5, dtype=torch.int32),
            torch.ones(1, dtype=torch.float32),
        )

    # Atomic load_adapter_dict: validation error on layer #2 leaves slot untouched!
    pool_two = LoraAdapterPool(
        (
            LoraLayerSpec("l0", 16, 16),
            LoraLayerSpec("l1", 16, 16),
        ),
        num_slots=2,
        max_rank=8,
    )
    good_a = torch.full((4, 16), 0.25)
    good_b = torch.full((16, 4), 0.5)
    pool_two.load_adapter_dict(
        0,
        "initial",
        {
            "l0.lora_A.weight": good_a,
            "l0.lora_B.weight": good_b,
            "l1.lora_A.weight": good_a,
            "l1.lora_B.weight": good_b,
        },
    )
    snap_l0_a = pool_two.layer("l0").lora_a[0].clone()
    snap_l1_a = pool_two.layer("l1").lora_a[0].clone()
    with pytest.raises(ValueError, match="exceeds pool max_rank"):
        pool_two.load_adapter_dict(
            0,
            "bad-second-layer",
            {
                "l0.lora_A.weight": torch.zeros(4, 16),
                "l0.lora_B.weight": torch.zeros(16, 4),
                "l1.lora_A.weight": torch.zeros(16, 16),
                "l1.lora_B.weight": torch.zeros(16, 16),
            },
        )
    assert torch.equal(pool_two.layer("l0").lora_a[0], snap_l0_a)
    assert torch.equal(pool_two.layer("l1").lora_a[0], snap_l1_a)
    assert pool_two.metadata(0).adapter_id == "initial"

    # CPU tensor still uses PyTorch fallback (never routes CPU tensor to b12x).
    base_cpu = torch.zeros(2, 3, 16, dtype=torch.bfloat16)
    x_cpu = torch.zeros(2, 3, 16, dtype=torch.bfloat16)
    ret_cpu = apply_lora_slot_epilogue(
        base_cpu,
        x_cpu,
        pool.layer("p").lora_a,
        pool.layer("p").lora_b,
        pool.slot_indices,
        pool.lora_scales,
        use_pdl=True,
    )
    assert ret_cpu.shape == (2, 3, 16)
    assert called == []

    # Empty batch (M=0) returns empty tensor cleanly without touching weights.
    empty_base = torch.empty(0, 16, dtype=torch.bfloat16)
    empty_x = torch.empty(0, 16, dtype=torch.bfloat16)
    empty_out = pool.apply_layer("p", empty_base, empty_x)
    assert empty_out.shape == (0, 16)
    assert empty_out.dtype == torch.bfloat16


def test_lora_pool_load_safetensors_roundtrip(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    pool = LoraAdapterPool(
        (LoraLayerSpec("blocks.0.to_q", 16, 24),),
        num_slots=2,
        max_rank=8,
        dtype=torch.bfloat16,
        device="cpu",
    )
    ckpt = tmp_path / "adapter.safetensors"
    a_w = torch.randn(4, 16) * 0.1
    b_w = torch.randn(24, 4) * 0.1
    safetensors_torch.save_file(
        {
            "blocks.0.to_q.lora_A.weight": a_w,
            "blocks.0.to_q.lora_B.weight": b_w,
            "blocks.0.to_q.alpha": torch.tensor(8.0),
        },
        str(ckpt),
    )
    meta = pool.load_safetensors(0, "disk-adapter", ckpt)
    assert meta.adapter_id == "disk-adapter"
    assert meta.rank == 4
    assert meta.alpha == 8.0
    pool.select_slot(0, scale=1.0)
    x = torch.randn(3, 16).to(torch.bfloat16)
    base = torch.randn(3, 24).to(torch.bfloat16)
    got = pool.apply_layer("blocks.0.to_q", base, x)
    exp = _reference_linear_lora(base, x, a_w, b_w, scale=1.0, alpha=8.0)
    torch.testing.assert_close(got, exp, rtol=2e-2, atol=2e-2)
