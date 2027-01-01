# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for diffusion LoRA/LoKR adapter parsing, view matching, MXFP8/NVFP4 patching, and CLI."""

from __future__ import annotations

import math

from ignition.errors import UsageError
from ignition.preparation.prepared_weights import PreparedWeightViewSpec
import pytest
import torch
import torch.nn.functional as F

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.cli import parse_args
from hyperflare_diffusion_recipes.components.adapter import (
    LokrPatch,
    LoraPatch,
    _apply_mxfp8_patch_inplace,
    _apply_nvfp4_patch_inplace,
    _kronecker_product,
    _mxfp8_accumulate_to_staging,
    _mxfp8_begin_to_staging,
    _mxfp8_commit_from_staging,
    _nvfp4_begin_to_staging,
    _nvfp4_commit_from_staging,
    _staged_tensor_elems,
    _view_tensor_at_va,
    load_adapter_patches,
    parse_adapter_state_dict,
    resolve_base_views,
    resolve_recipe_key_normalizer,
)


def test_parse_lora_variants_and_scaling():
    tensors = {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.randn(16, 64),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.randn(128, 16),
        "base_model.model.transformer.img_in.lora_A.default.weight": torch.randn(8, 32),
        "base_model.model.transformer.img_in.lora_B.default.weight": torch.randn(64, 8),
        "lora_unet_final_layer_linear.lora_down.weight": torch.randn(8, 64),
        "lora_unet_final_layer_linear.lora_up.weight": torch.randn(32, 8),
        "lora_unet_final_layer_linear.alpha": torch.tensor(4.0),
    }
    patches = {p.target_key: p for p in parse_adapter_state_dict(tensors)}
    assert len(patches) == 3

    p0 = patches["transformer.transformer_blocks.0.attn.to_q"]
    assert isinstance(p0, LoraPatch)
    assert p0.delta_shape == (128, 64)
    assert p0.alpha_scale == 1.0

    p1 = patches["transformer.img_in"]
    assert isinstance(p1, LoraPatch)
    assert p1.delta_shape == (64, 32)
    assert p1.alpha_scale == 1.0

    p2 = patches["lora_unet_final_layer_linear"]
    assert isinstance(p2, LoraPatch)
    assert p2.delta_shape == (32, 64)
    assert p2.alpha_scale == pytest.approx(0.5)


def test_parse_lokr_full_factorized_and_tucker_math():
    w1_full = torch.randn(4, 4)
    w2_full = torch.randn(16, 8)
    w1_a = torch.randn(4, 2)
    w1_b = torch.randn(2, 4)
    w2_a = torch.randn(16, 4)
    w2_b = torch.randn(4, 8)
    t2_core = torch.randn(4, 4, 3, 3)
    t2_a = torch.randn(8, 4)
    t2_b = torch.randn(6, 4)

    tensors = {
        "transformer.img_in.lokr_w1": w1_full,
        "transformer.img_in.lokr_w2": w2_full,
        "transformer.txt_in.linear_1.lokr_w1_a": w1_a,
        "transformer.txt_in.linear_1.lokr_w1_b": w1_b,
        "transformer.txt_in.linear_1.lokr_w2_a": w2_a,
        "transformer.txt_in.linear_1.lokr_w2_b": w2_b,
        "transformer.txt_in.linear_1.alpha": torch.tensor(2.0),
        "transformer.conv_in.lokr_w1": w1_full,
        "transformer.conv_in.lokr_w2_a": t2_a,
        "transformer.conv_in.lokr_w2_b": t2_b,
        "transformer.conv_in.lokr_t2": t2_core,
        "transformer.conv_in.alpha": torch.tensor(4.0),
    }
    patches = {p.target_key: p for p in parse_adapter_state_dict(tensors)}
    assert len(patches) == 3

    p_full = patches["transformer.img_in"]
    assert isinstance(p_full, LokrPatch)
    assert p_full.delta_shape == (64, 32)
    assert p_full.alpha_scale == 1.0
    assert torch.allclose(_kronecker_product(w1_full, w2_full), torch.kron(w1_full, w2_full))

    p_fact = patches["transformer.txt_in.linear_1"]
    assert isinstance(p_fact, LokrPatch)
    assert p_fact.delta_shape == (64, 32)
    assert p_fact.alpha_scale == pytest.approx(0.5)
    got_fact = _kronecker_product(w1_a @ w1_b, w2_a @ w2_b)
    assert torch.allclose(got_fact, torch.kron(w1_a @ w1_b, w2_a @ w2_b))

    p_tucker = patches["transformer.conv_in"]
    assert isinstance(p_tucker, LokrPatch)
    assert p_tucker.delta_shape == (32, 24, 3, 3)
    assert p_tucker.alpha_scale == pytest.approx(1.0)
    w2_tucker = torch.einsum("ijkl,oi,pj->opkl", t2_core, t2_a, t2_b)
    got_conv = _kronecker_product(w1_full, w2_tucker)
    assert got_conv.shape == (32, 24, 3, 3)


def test_parse_adapter_rejects_malformed_tensors():
    with pytest.raises(UsageError, match="unsupported adapter tensor key"):
        parse_adapter_state_dict({"transformer.img_in.weight": torch.zeros(4, 4)})
    with pytest.raises(UsageError, match="rank mismatch"):
        parse_adapter_state_dict({
            "transformer.img_in.lora_A.weight": torch.zeros(8, 16),
            "transformer.img_in.lora_B.weight": torch.zeros(32, 4),
        })
    with pytest.raises(UsageError, match="incomplete"):
        parse_adapter_state_dict({"transformer.img_in.lora_A.weight": torch.zeros(8, 16)})


def test_resolve_base_views_maps_canonical_and_kohya_and_fails_closed():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    base_views = [
        PreparedWeightViewSpec(
            name="dit.transformer_blocks[0].attn.to_q.weight",
            group="dit",
            dtype="bfloat16",
            element_bytes=2,
            shape=(128, 64),
            stride=(64, 1),
            layout_type="dense",
            allocation=0,
            allocation_name="device-0",
            memory="device",
            offset=0,
            nbytes=128 * 64 * 2,
            storage_class="weights",
            packing=None,
        ),
        {
            "name": "dit.final_layer.linear.weight",
            "dtype": "bfloat16",
            "shape": [32, 64],
            "stride": [64, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 16384,
            "nbytes": 32 * 64 * 2,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.quantized.weight",
            "dtype": "float8_e4m3fn",
            "shape": [32, 64],
            "stride": [64, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 32768,
            "nbytes": 32 * 64,
            "storage_class": "weights",
            "packing": {"format": "mxfp8"},
        },
    ]
    patches = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(8, 64),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(128, 8),
        "lora_unet_final_layer_linear.lora_down.weight": torch.zeros(4, 64),
        "lora_unet_final_layer_linear.lora_up.weight": torch.zeros(32, 4),
    })
    matched = resolve_base_views(patches, base_views, base_allocs)
    assert [m.view["name"] for m in matched] == [
        "dit.transformer_blocks[0].attn.to_q.weight",
        "dit.final_layer.linear.weight",
    ]
    assert matched[0].base_va == 0x800_0000_0000
    assert matched[1].base_va == 0x800_0000_0000 + 16384

    bad_quant = parse_adapter_state_dict({
        "transformer.quantized.lora_A.weight": torch.zeros(4, 64),
        "transformer.quantized.lora_B.weight": torch.zeros(32, 4),
    })
    with pytest.raises(UsageError, match="packed/quantized"):
        resolve_base_views(bad_quant, base_views, base_allocs)

    bad_shape = parse_adapter_state_dict({
        "transformer.final_layer.linear.lora_A.weight": torch.zeros(4, 32),
        "transformer.final_layer.linear.lora_B.weight": torch.zeros(32, 4),
    })
    with pytest.raises(UsageError, match="does not match"):
        resolve_base_views(bad_shape, base_views, base_allocs)

    bad_missing = parse_adapter_state_dict({
        "transformer.does_not_exist.lora_A.weight": torch.zeros(4, 64),
        "transformer.does_not_exist.lora_B.weight": torch.zeros(32, 4),
    })
    with pytest.raises(UsageError, match="does not match any prepared weight view"):
        resolve_base_views(bad_missing, base_views, base_allocs)


def test_resolve_base_views_mxfp8_paired_and_fail_closed():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    # 256 x 384 MXFP8 (padded from 256 x 320): m_tiles = 2, k_tiles = 3, scale_mma bytes = 2 * 3 * 512 = 3072.
    base_views = [
        {
            "name": "dit.transformer_blocks[0].attn.to_q.mxfp8_weight.weight.values",
            "dtype": "float8_e4m3fn",
            "shape": [256, 384],
            "stride": [384, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 0,
            "nbytes": 256 * 384,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.transformer_blocks[0].attn.to_q.mxfp8_weight.weight.scale_mma",
            "dtype": "float8_e8m0fnu",
            "shape": [32, 4, 2, 4, 3, 1],
            "stride": [16, 4, 1536, 1, 512, 3072],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 256 * 384,
            "nbytes": 3072,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.img_in.weight",
            "dtype": "bfloat16",
            "shape": [128, 64],
            "stride": [64, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 200_000,
            "nbytes": 128 * 64 * 2,
            "storage_class": "weights",
            "packing": None,
        },
    ]
    patches = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(8, 320),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(256, 8),
        "transformer.img_in.lora_A.weight": torch.zeros(4, 64),
        "transformer.img_in.lora_B.weight": torch.zeros(128, 4),
    })
    matched = resolve_base_views(patches, base_views, base_allocs)
    assert len(matched) == 2

    mx_item = matched[0]
    assert mx_item.mxfp8 is not None
    assert mx_item.mxfp8.in_features == 320
    assert mx_item.mxfp8.padded_in_features == 384
    assert mx_item.mxfp8.out_features == 256
    assert len(mx_item.base_spans) == 2
    assert mx_item.base_spans[0].byte_length == 256 * 384
    assert mx_item.base_spans[1].byte_length == 3072
    assert mx_item.base_spans[1].base_va == 0x800_0000_0000 + 256 * 384

    dense_item = matched[1]
    assert dense_item.mxfp8 is None
    assert len(dense_item.base_spans) == 1

    with_aux = [
        *base_views,
        {
            "name": "dit.transformer_blocks[0].attn.to_q.mxfp8_weight.weight.values_tiled",
            "dtype": "float8_e4m3fn",
            "shape": [256, 384],
            "stride": [384, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 300_000,
            "nbytes": 256 * 384,
            "storage_class": "weights",
            "packing": None,
        },
    ]
    with pytest.raises(UsageError, match="auxiliary views"):
        resolve_base_views(patches, with_aux, base_allocs)

    bad_width = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(8, 256),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(256, 8),
    })
    with pytest.raises(UsageError, match="does not match"):
        resolve_base_views(bad_width, base_views, base_allocs)


def test_parse_adapter_metadata_alpha_fallback_and_per_module_precedence(tmp_path):
    from safetensors.torch import save_file

    tensors = {
        "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.randn(128, 32),
        "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.randn(64, 128),
        "transformer_blocks.0.adaln_proj.linear.lora_A.default.weight": torch.randn(16, 32),
        "transformer_blocks.0.adaln_proj.linear.lora_B.default.weight": torch.randn(64, 16),
        "transformer_blocks.0.adaln_proj.linear.alpha": torch.tensor(16.0),
    }
    st_path = tmp_path / "turbo_lora.safetensors"
    save_file(tensors, str(st_path), metadata={"alpha": "8", "key_format": "diffusers"})
    patches = {p.target_key: p for p in load_adapter_patches(st_path)}
    assert patches["transformer_blocks.0.attn.to_q"].alpha_scale == pytest.approx(8.0 / 128.0)
    assert patches["transformer_blocks.0.adaln_proj.linear"].alpha_scale == pytest.approx(1.0)

    bad_path = tmp_path / "bad_alpha.safetensors"
    save_file(tensors, str(bad_path), metadata={"alpha": "not-a-number"})
    with pytest.raises(UsageError, match="invalid adapter metadata alpha"):
        load_adapter_patches(bad_path)


def test_resolve_base_views_flashinfer_mxfp8_flat_scales():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 30}]
    # 256 x 384 FlashInferMXFP8Linear: m_tiles = 2, k_tiles = 3, flat scales = (3072,).
    base_views = [
        {
            "name": "dit.transformer_blocks[0].attn.to_q.weight_values",
            "dtype": "float8_e4m3fn",
            "shape": [256, 384],
            "stride": [384, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 0,
            "nbytes": 256 * 384,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.transformer_blocks[0].attn.to_q.weight_scales",
            "dtype": "uint8",
            "shape": [3072],
            "stride": [1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 256 * 384,
            "nbytes": 3072,
            "storage_class": "weights",
            "packing": None,
        },
    ]
    patches = parse_adapter_state_dict({
        "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.zeros(16, 384),
        "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.zeros(256, 16),
    })
    matched = resolve_base_views(patches, base_views, base_allocs)
    assert len(matched) == 1
    assert matched[0].mxfp8 is not None
    assert matched[0].mxfp8.in_features == 384
    assert matched[0].mxfp8.padded_in_features == 384
    assert matched[0].mxfp8.out_features == 256
    assert matched[0].mxfp8.scale_mma_span.byte_length == 3072

    bad_views = [
        base_views[0],
        {**base_views[1], "shape": [2048], "nbytes": 2048},
    ]
    with pytest.raises(UsageError, match="layout mismatch"):
        resolve_base_views(patches, bad_views, base_allocs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_mxfp8_patch_inplace_graph_capture_and_roundtrip():
    device = torch.device("cuda:0")
    for out_f, in_f in ((256, 256), (192, 320)):
        k_pad = ((in_f + 127) // 128) * 128
        m_tiles = math.ceil(out_f / 128)
        k_tiles = math.ceil(k_pad / 128)
        torch.manual_seed(17)
        w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.1
        w0_pad = w0 if in_f == k_pad else F.pad(w0, (0, k_pad - in_f))

        vals = torch.zeros((out_f, k_pad), dtype=torch.float8_e4m3fn, device=device)
        s_phys = torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device)
        _apply_mxfp8_patch_inplace(vals, s_phys, w0, torch.tensor([1.0], device=device), in_f)

        a = torch.randn((16, in_f), dtype=torch.bfloat16, device=device) * 0.05
        b = torch.randn((out_f, 16), dtype=torch.bfloat16, device=device) * 0.05
        scale_buf = torch.tensor([0.6], dtype=torch.float32, device=device)

        vals_graph = vals.clone()
        s_graph = s_phys.clone()
        vals_ref = vals.clone()
        s_ref = s_phys.clone()

        _apply_mxfp8_patch_inplace(vals_ref, s_ref, torch.mm(b, a), scale_buf, in_f)

        stream = torch.cuda.Stream(device=device)
        vals_warm = vals.clone()
        s_warm = s_phys.clone()
        with torch.cuda.stream(stream):
            _apply_mxfp8_patch_inplace(vals_warm, s_warm, torch.mm(b, a), scale_buf, in_f)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _apply_mxfp8_patch_inplace(vals_graph, s_graph, torch.mm(b, a), scale_buf, in_f)
        torch.cuda.synchronize(device)

        vals_graph.copy_(vals)
        s_graph.copy_(s_phys)
        graph.replay()
        torch.cuda.synchronize(device)

        assert torch.equal(vals_graph.view(torch.uint8), vals_ref.view(torch.uint8))
        assert torch.equal(s_graph, s_ref)

        k_blocks = k_pad // 32
        s_rows = (
            s_graph.permute(0, 1, 4, 3, 2, 5)
            .reshape(m_tiles * 128, k_tiles * 4)[:out_f, :k_blocks]
            .view(torch.float8_e8m0fnu)
            .to(torch.float32)
        )
        deq = (vals_graph.float().reshape(out_f, k_blocks, 32) * s_rows.unsqueeze(-1)).reshape(out_f, k_pad)
        expected = w0_pad.float()
        expected[:, :in_f] += 0.6 * torch.mm(b, a).float()
        rel_err = (deq[:, :in_f] - expected[:, :in_f]).norm() / expected[:, :in_f].norm()
        assert rel_err.item() < 0.06
        if in_f < k_pad:
            assert deq[:, in_f:].abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_mxfp8_staged_multi_adapter_matches_single_requant_bit_exact():
    device = torch.device("cuda:0")
    out_f, in_f = 256, 320
    k_pad = ((in_f + 127) // 128) * 128
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil(k_pad / 128)
    torch.manual_seed(31)

    w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.1
    vals_base = torch.zeros((out_f, k_pad), dtype=torch.float8_e4m3fn, device=device)
    s_base = torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device)
    _apply_mxfp8_patch_inplace(vals_base, s_base, w0, torch.tensor([1.0], device=device), in_f)

    adapters = [
        (
            torch.randn((8, in_f), dtype=torch.bfloat16, device=device) * 0.03,
            torch.randn((out_f, 8), dtype=torch.bfloat16, device=device) * 0.03,
            0.2 + 0.1 * i,
        )
        for i in range(6)
    ]

    vals_staged = vals_base.clone()
    s_staged = s_base.clone()
    shared_staging = torch.empty((out_f * k_pad,), dtype=torch.float32, device=device)
    staged_2d = shared_staging.view(out_f, k_pad)

    _mxfp8_begin_to_staging(vals_staged, s_staged, staged_2d)
    for a, b, scale in adapters:
        delta = torch.mm(b, a)
        _mxfp8_accumulate_to_staging(staged_2d, delta, torch.tensor([scale], device=device), in_f)
    _mxfp8_commit_from_staging(staged_2d, vals_staged, s_staged, in_f)

    vals_ref = vals_base.clone()
    s_ref = s_base.clone()
    ref_staging = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_ref, s_ref, ref_staging)
    for a, b, scale in adapters:
        ref_staging[:, :in_f].addcmul_(torch.mm(b, a), torch.tensor([scale], device=device))
    _mxfp8_commit_from_staging(ref_staging, vals_ref, s_ref, in_f)

    assert torch.equal(vals_staged.view(torch.uint8), vals_ref.view(torch.uint8))
    assert torch.equal(s_staged, s_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_mxfp8_stochastic_commit_unbiased_for_sub_ulp_deltas_and_exact_at_zero():
    device = torch.device("cuda:0")
    out_f, in_f = 2048, 2048
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil(in_f / 128)
    torch.manual_seed(91)

    w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.045
    vals_base = torch.zeros((out_f, in_f), dtype=torch.float8_e4m3fn, device=device)
    s_base = torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device)
    _apply_mxfp8_patch_inplace(vals_base, s_base, w0, torch.tensor([1.0], device=device), in_f)

    # Zero-scale patch preserves already-quantized MXFP8 weights bit-exact in value.
    vals_zero = vals_base.clone()
    s_zero = s_base.clone()
    a = torch.randn((32, in_f), dtype=torch.bfloat16, device=device) * 0.012
    b = torch.randn((out_f, 32), dtype=torch.bfloat16, device=device) * 0.004
    delta = torch.mm(b, a)
    _apply_mxfp8_patch_inplace(vals_zero, s_zero, delta, torch.tensor([0.0], device=device), in_f)

    w_deq0 = torch.empty((out_f, in_f), dtype=torch.float32, device=device)
    w_deq_zero = torch.empty((out_f, in_f), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_base, s_base, w_deq0)
    _mxfp8_begin_to_staging(vals_zero, s_zero, w_deq_zero)
    assert torch.equal(w_deq_zero, w_deq0)

    # Sub-ULP LoRA delta (~0.6% of base weight std) retains ~1.0 projection gain under stochastic rounding
    # instead of attenuating to ~0.3-0.5 inside the FP8 E4M3 round-to-nearest dead zone.
    vals_patched = vals_base.clone()
    s_patched = s_base.clone()
    _apply_mxfp8_patch_inplace(vals_patched, s_patched, delta, torch.tensor([1.0], device=device), in_f)
    assert not torch.isnan(vals_patched.float()).any()

    w_deq1 = torch.empty((out_f, in_f), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_patched, s_patched, w_deq1)
    eff_delta = w_deq1 - w_deq0
    true_delta = delta.float()
    proj_gain = (eff_delta * true_delta).sum().item() / (true_delta * true_delta).sum().item()
    assert 0.95 <= proj_gain <= 1.05, f"expected unbiased unit gain, got {proj_gain:.4f}"


def _make_view(
    name: str, dtype: str, shape: list[int], stride: list[int],
    offset: int, nbytes: int, *, packing: dict[str, str] | None = None,
) -> dict:
    """Build a synthetic `PreparedWeightCatalog` device weight view dictionary."""
    return {
        "name": name, "dtype": dtype, "shape": shape, "stride": stride,
        "allocation_name": "device-0", "memory": "device",
        "offset": offset, "nbytes": nbytes, "storage_class": "weights", "packing": packing,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_mxfp8_view_at_va_and_staged_unpacking():
    device = torch.device("cuda:0")
    out_f, in_f = 192, 320
    k_pad = ((in_f + 127) // 128) * 128
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil(k_pad / 128)
    torch.manual_seed(53)

    w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.1
    vals_gpu = torch.zeros((out_f, k_pad), dtype=torch.float8_e4m3fn, device=device)
    s_phys_gpu = torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device)
    _apply_mxfp8_patch_inplace(vals_gpu, s_phys_gpu, w0, torch.tensor([1.0], device=device), in_f)

    min_ptr = min(vals_gpu.data_ptr(), s_phys_gpu.data_ptr())
    max_end = max(vals_gpu.data_ptr() + vals_gpu.nbytes, s_phys_gpu.data_ptr() + s_phys_gpu.nbytes)
    base_allocs = [{"index": 0, "name": "device-0", "address": min_ptr, "nbytes": max_end - min_ptr}]
    base_views = [
        _make_view(
            "dit.transformer_blocks[0].attn.to_q.mxfp8_weight.weight.values",
            "float8_e4m3fn", [out_f, k_pad], [k_pad, 1], vals_gpu.data_ptr() - min_ptr, vals_gpu.nbytes,
        ),
        _make_view(
            "dit.transformer_blocks[0].attn.to_q.mxfp8_weight.weight.scale_mma",
            "float8_e8m0fnu", [32, 4, m_tiles, 4, k_tiles, 1],
            [16, 4, k_tiles * 512, 1, 512, m_tiles * k_tiles * 512],
            s_phys_gpu.data_ptr() - min_ptr, s_phys_gpu.nbytes,
        ),
    ]
    patches = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(8, in_f),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(out_f, 8),
    })
    matched = resolve_base_views(patches, base_views, base_allocs)
    assert len(matched) == 1
    assert matched[0].mxfp8 is not None and matched[0].nvfp4 is None
    assert _staged_tensor_elems(matched[0]) == out_f * k_pad

    va_tensors = _view_tensor_at_va(matched[0], device)
    assert isinstance(va_tensors, tuple) and len(va_tensors) == 2
    v_va, s_va = va_tensors
    assert (
        v_va.shape == (out_f, k_pad)
        and v_va.dtype == torch.float8_e4m3fn
        and v_va.data_ptr() == vals_gpu.data_ptr()
    )
    assert (
        s_va.shape == (1, m_tiles, k_tiles, 32, 4, 4)
        and s_va.dtype == torch.uint8
        and s_va.data_ptr() == s_phys_gpu.data_ptr()
    )

    # Unpack `*va_tensors` directly into the staged begin/commit call sites matching `export_adapter_core`.
    a = torch.randn((8, in_f), dtype=torch.bfloat16, device=device) * 0.05
    b = torch.randn((out_f, 8), dtype=torch.bfloat16, device=device) * 0.05
    delta = torch.mm(b, a)
    scale_buf = torch.tensor([0.75], dtype=torch.float32, device=device)

    vals_ref, s_ref = vals_gpu.clone(), s_phys_gpu.clone()
    _apply_mxfp8_patch_inplace(vals_ref, s_ref, delta, scale_buf, in_f, seed=42)

    staged = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(*va_tensors, staged)
    _mxfp8_accumulate_to_staging(staged, delta, scale_buf, in_f)
    _mxfp8_commit_from_staging(staged, *va_tensors, in_f, seed=42)

    assert torch.equal(vals_gpu.view(torch.uint8), vals_ref.view(torch.uint8))
    assert torch.equal(s_phys_gpu, s_ref)

    deq = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(*va_tensors, deq)
    expected = w0.float() + 0.75 * delta.float()
    rel_err = (deq[:, :in_f] - expected).norm() / expected.norm()
    assert rel_err.item() < 0.06
    assert deq[:, in_f:].abs().max().item() == 0.0


def test_resolve_recipe_key_normalizer_and_custom_hook():
    normalizer = resolve_recipe_key_normalizer({"recipe": "krea2"}, "krea/Krea-2-Turbo")
    assert normalizer is not None
    assert normalizer("diffusion_model.blocks.0.attn.wq") == "dit.transformer_blocks.0.attn.to_q"

    by_identity = resolve_recipe_key_normalizer(None, "krea/Krea-2-Turbo")
    assert by_identity is normalizer

    assert resolve_recipe_key_normalizer({"recipe": "unknown"}, "unknown/model") is None

    tensors = {
        "diffusion_model.blocks.0.attn.wq.lora_A.weight": torch.randn(4, 32),
        "diffusion_model.blocks.0.attn.wq.lora_B.weight": torch.randn(64, 4),
    }
    patches = parse_adapter_state_dict(tensors)
    base_allocations = [{"name": "device-0", "address": 0x400_0000_0000, "nbytes": 1 << 20}]
    base_views = [
        {
            "name": "dit.transformer_blocks[0].attn.to_q.weight",
            "memory": "device",
            "allocation_name": "device-0",
            "offset": 0,
            "nbytes": 64 * 32 * 2,
            "dtype": "bfloat16",
            "shape": [64, 32],
            "stride": [32, 1],
            "storage_class": "weights",
            "packing": None,
        }
    ]
    matched = resolve_base_views(patches, base_views, base_allocations, key_normalizer=normalizer)
    assert len(matched) == 1
    assert matched[0].view["name"] == "dit.transformer_blocks[0].attn.to_q.weight"
    assert matched[0].base_va == 0x400_0000_0000


def test_cli_export_adapter_parsing_and_help(capsys):
    args = parse_args([
        "export-adapter",
        "--base-core", "/tmp/base",
        "--adapter", "example-org/style-lora",
        "--name", "style-a",
        "--default-scale", "0.8",
        "--gpu", "0",
    ])
    assert args.command == "export-adapter"
    assert args.base_core == "/tmp/base"
    assert args.adapter == "example-org/style-lora"
    assert args.name == "style-a"
    assert args.default_scale == pytest.approx(0.8)
    assert args.gpu == 0

    with pytest.raises(SystemExit) as exc:
        cli_main(["export-adapter", "--help"])
    assert exc.value.code == 0
    stdout = capsys.readouterr().out
    assert "--base-core" in stdout
    assert "--adapter" in stdout


def test_cli_export_adapter_help_imports_no_heavy_modules():
    import subprocess
    import sys

    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.cli import main\n"
        "for argv in (['--help'], ['export-adapter', '--help']):\n"
        "    try:\n"
        "        main(argv)\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "export-adapter" in proc.stdout


def _make_nvfp4_views(
    stem: str,
    out_features: int,
    padded_in: int,
    base_offset: int,
    *,
    flat_scales: bool = False,
    scalar_gain: bool = False,
    include_activation_scale: bool = False,
    packing: dict[str, str] | None = None,
) -> tuple[list[dict], int]:
    """Build synthetic `PreparedWeightCatalog` NVFP4 view dicts matching `NVFP4Linear`."""
    packed_k = padded_in // 2
    values_nbytes = out_features * packed_k
    m_tiles = math.ceil(out_features / 128)
    k_tiles = math.ceil((padded_in // 16) / 4)
    scale_nbytes = m_tiles * k_tiles * 512
    scale_off = base_offset + values_nbytes
    gain_off = scale_off + scale_nbytes
    views: list[dict] = [
        _make_view(
            f"{stem}.values", "uint8", [out_features, packed_k], [packed_k, 1],
            base_offset, values_nbytes, packing=packing,
        ),
        _make_view(
            f"{stem}.scale_mma",
            "uint8" if flat_scales else "float8_e4m3fn",
            [scale_nbytes] if flat_scales else [32, 4, m_tiles, 4, k_tiles, 1],
            [1] if flat_scales else [16, 4, k_tiles * 512, 1, 512, scale_nbytes],
            scale_off, scale_nbytes, packing=packing,
        ),
        _make_view(
            f"{stem}.global_scale", "float32",
            [] if scalar_gain else [1], [] if scalar_gain else [1],
            gain_off, 4, packing=packing,
        ),
    ]
    next_off = gain_off + 16
    if include_activation_scale:
        views.append(
            _make_view(f"{stem}.activation_global_scale", "float32", [1], [1], next_off, 4, packing=packing)
        )
        next_off += 16
    return views, next_off


def _cuda_graph_node_types(graph: torch.cuda.CUDAGraph) -> list[int]:
    """Return CUDA driver `CUgraphNodeType` integer codes for every node in a retained graph."""
    from cuda.bindings import driver as cuda_driver

    raw = int(graph.raw_cuda_graph())
    assert raw != 0
    err, _, count = cuda_driver.cuGraphGetNodes(raw)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, count = cuda_driver.cuGraphGetNodes(raw, count)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS and len(nodes) == count > 0
    node_types = []
    for node in nodes:
        err, ntype = cuda_driver.cuGraphNodeGetType(node)
        assert err == cuda_driver.CUresult.CUDA_SUCCESS
        node_types.append(int(ntype))
    return node_types


def _require_sm120() -> None:
    major, _ = torch.cuda.get_device_capability(0)
    if major < 12:
        pytest.skip("b12x NVFP4 blockscaled GEMM requires SM120+")


def _dequant_nvfp4(
    vals: torch.Tensor,
    scales: torch.Tensor,
    gain: torch.Tensor,
) -> torch.Tensor:
    out_f, packed_k = vals.shape
    staged = torch.empty((out_f, packed_k * 2), dtype=torch.float32, device=vals.device)
    _nvfp4_begin_to_staging(vals, scales, gain, staged)
    return staged


def _nvfp4_parts_from_bf16(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from b12x.gemm.blockscaled import scale_storage, weight_parts
    from hyperflare_diffusion_recipes.components.nvfp4 import quantize_bf16_linear_as_nvfp4

    packed = quantize_bf16_linear_as_nvfp4(weight)
    vals, scales_mma, gain, _ = weight_parts(packed)
    out_f, k_pad = packed.out_features, packed.padded_in_features
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil((k_pad // 16) / 4)
    s_phys = scale_storage(scales_mma, out_f, k_pad, 16).view(1, m_tiles, k_tiles, 32, 4, 4)
    return vals, s_phys, gain


def test_resolve_base_views_nvfp4_grouped_and_fail_closed():
    base_va = 0x800_0000_0000
    base_allocs = [{"index": 0, "name": "device-0", "address": base_va, "nbytes": 1 << 30}]

    # LTX-2.5 DiT NVFP4 linear (192 x 304 padded to 320), Qwen-Image-Edit DiT NVFP4 linear (256 x 256
    # with flat scales + scalar global_scale + optional untouched activation_global_scale),
    # a text-encoder NVFP4 linear, a generic `.weight` stem NVFP4 linear, an MXFP8 sibling, and a dense BF16 sibling.
    ltx_views, off = _make_nvfp4_views(
        "dit.transformer_blocks[0].attn1.to_q.nvfp4_weight", 192, 320, 0, packing={"format": "nvfp4"},
    )
    qwen_views, off = _make_nvfp4_views(
        "dit.transformer_blocks[0].attn.to_q.nvfp4_weight", 256, 256, off,
        flat_scales=True, scalar_gain=True, include_activation_scale=True,
    )
    te_views, off = _make_nvfp4_views("text_encoder.layers[0].self_attn.q_proj.nvfp4_weight", 128, 192, off)
    generic_views, off = _make_nvfp4_views("dit.transformer_blocks[2].attn.to_v.weight", 128, 128, off)
    mxfp8_views = [
        _make_view(
            "dit.transformer_blocks[1].attn.to_k.mxfp8_weight.weight.values",
            "float8_e4m3fn", [128, 256], [256, 1], off, 128 * 256,
        ),
        _make_view(
            "dit.transformer_blocks[1].attn.to_k.mxfp8_weight.weight.scale_mma",
            "float8_e8m0fnu", [32, 4, 1, 4, 2, 1], [16, 4, 1024, 1, 512, 1024], off + 128 * 256, 1024,
        ),
    ]
    dense_view = _make_view("dit.proj_in.weight", "bfloat16", [128, 64], [64, 1], off + 65536, 128 * 64 * 2)
    all_views = [*ltx_views, *qwen_views, *te_views, *generic_views, *mxfp8_views, dense_view]

    patches = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(8, 304),
        "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(192, 8),
        "transformer_blocks.0.attn.to_q.lora_A.default.weight": torch.zeros(4, 256),
        "transformer_blocks.0.attn.to_q.lora_B.default.weight": torch.zeros(256, 4),
        "lora_te_layers_0_self_attn_q_proj.lora_down.weight": torch.zeros(4, 192),
        "lora_te_layers_0_self_attn_q_proj.lora_up.weight": torch.zeros(128, 4),
        "transformer.transformer_blocks.2.attn.to_v.lora_A.weight": torch.zeros(4, 128),
        "transformer.transformer_blocks.2.attn.to_v.lora_B.weight": torch.zeros(128, 4),
        "transformer.transformer_blocks.1.attn.to_k.lora_A.weight": torch.zeros(4, 256),
        "transformer.transformer_blocks.1.attn.to_k.lora_B.weight": torch.zeros(128, 4),
        "transformer.proj_in.lora_A.weight": torch.zeros(4, 64),
        "transformer.proj_in.lora_B.weight": torch.zeros(128, 4),
    })
    matched = resolve_base_views(patches, all_views, base_allocs)
    assert len(matched) == 6

    ltx_m = matched[0]
    assert ltx_m.nvfp4 is not None and ltx_m.mxfp8 is None
    assert ltx_m.nvfp4.in_features == 304
    assert ltx_m.nvfp4.padded_in_features == 320
    assert ltx_m.nvfp4.out_features == 192
    assert len(ltx_m.base_spans) == 3
    assert [s.byte_length for s in ltx_m.base_spans] == [192 * 160, 2 * 5 * 512, 4]
    assert ltx_m.base_spans[0].base_va == base_va
    assert ltx_m.base_spans[1].base_va == base_va + 192 * 160
    assert ltx_m.base_spans[2].base_va == base_va + 192 * 160 + 2 * 5 * 512

    qwen_m = matched[1]
    assert qwen_m.nvfp4 is not None
    assert len(qwen_m.base_spans) == 3
    assert qwen_m.base_spans[2].byte_length == 4

    te_m = matched[2]
    assert te_m.nvfp4 is not None
    assert te_m.nvfp4.values_view["name"] == "text_encoder.layers[0].self_attn.q_proj.nvfp4_weight.values"

    generic_m = matched[3]
    assert generic_m.nvfp4 is not None and generic_m.mxfp8 is None
    assert len(generic_m.base_spans) == 3
    assert generic_m.nvfp4.values_view["name"] == "dit.transformer_blocks[2].attn.to_v.weight.values"

    assert matched[4].mxfp8 is not None and matched[4].nvfp4 is None
    assert matched[5].mxfp8 is None and matched[5].nvfp4 is None

    # Verify production staging buffer sizing accounts for unpacked K (2 elements per NVFP4 byte).
    assert _staged_tensor_elems(ltx_m) == 192 * 320
    assert _staged_tensor_elems(qwen_m) == 256 * 256
    assert _staged_tensor_elems(te_m) == 128 * 192
    assert _staged_tensor_elems(generic_m) == 128 * 128
    assert _staged_tensor_elems(matched[4]) == 128 * 256
    assert _staged_tensor_elems(matched[5]) == 0

    # Generic `.weight` stem without `.nvfp4_weight` or explicit packing detects NVFP4 via dtypes
    # (`uint8` values or `float8_e4m3fn` scale_mma) and fails closed when `global_scale` is missing.
    generic_patch = parse_adapter_state_dict({
        "transformer.transformer_blocks.2.attn.to_v.lora_A.weight": torch.zeros(4, 128),
        "transformer.transformer_blocks.2.attn.to_v.lora_B.weight": torch.zeros(128, 4),
    })
    with pytest.raises(UsageError, match="incomplete NVFP4.*global_scale"):
        resolve_base_views(generic_patch, generic_views[:2], base_allocs)
    with pytest.raises(UsageError, match="incomplete NVFP4.*values"):
        resolve_base_views(generic_patch, [generic_views[1]], base_allocs)

    # Optional activation_global_scale is excluded from dense lookup.
    act_patch = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.nvfp4_weight.activation_global_scale.lora_A.weight": torch.zeros(1, 1),
        "transformer.transformer_blocks.0.attn.to_q.nvfp4_weight.activation_global_scale.lora_B.weight": torch.zeros(1, 1),
    })
    with pytest.raises(UsageError, match="does not match any prepared weight view"):
        resolve_base_views(act_patch, qwen_views, base_allocs)

    # Incomplete NVFP4 groups (missing global_scale, scale_mma, or values) fail closed.
    single_patch = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(8, 304),
        "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(192, 8),
    })
    for drop_idx, missing_name in ((2, "global_scale"), (1, "scale_mma"), (0, "values")):
        incomplete = [v for i, v in enumerate(ltx_views) if i != drop_idx]
        with pytest.raises(UsageError, match=f"incomplete NVFP4.*{missing_name}"):
            resolve_base_views(single_patch, incomplete, base_allocs)

    # Ambiguous NVFP4 + dense weight under the same module fails closed.
    ambiguous = [
        *ltx_views,
        _make_view(
            "dit.transformer_blocks[0].attn1.to_q.weight", "bfloat16", [192, 304], [304, 1], 500_000, 192 * 304 * 2,
        ),
    ]
    with pytest.raises(UsageError, match="matched multiple base views"):
        resolve_base_views(single_patch, ambiguous, base_allocs)

    # Stale auxiliary views fail closed.
    with_aux = [
        *ltx_views,
        _make_view(
            "dit.transformer_blocks[0].attn1.to_q.nvfp4_weight.scale_rows",
            "float8_e4m3fn", [192, 20], [20, 1], 600_000, 192 * 20,
        ),
    ]
    with pytest.raises(UsageError, match="auxiliary views"):
        resolve_base_views(single_patch, with_aux, base_allocs)

    # Wrong dtype, wrong packing, wrong global_scale shape, wrong width, and 4-D delta all fail closed.
    for idx, overrides, pattern in (
        (0, {"dtype": "float8_e4m3fn"}, "expected dtype 'uint8'"),
        (1, {"dtype": "float8_e8m0fnu"}, "expected dtype 'float8_e4m3fn' or 'uint8'"),
        (2, {"dtype": "bfloat16"}, "expected dtype 'float32'"),
        (2, {"shape": [2], "nbytes": 8}, "scalar float32"),
        (0, {"packing": {"format": "mxfp8"}}, "unsupported packing"),
        (1, {"packing": {"format": "mxfp8"}}, "scale_mma.*unsupported packing"),
        (1, {"shape": [512], "stride": [1], "nbytes": 512}, "layout mismatch"),
        (2, {"packing": {"format": "mxfp8"}}, "global_scale.*unsupported packing"),
    ):
        mutated = [{**v, **overrides} if i == idx else v for i, v in enumerate(ltx_views)]
        with pytest.raises(UsageError, match=pattern):
            resolve_base_views(single_patch, mutated, base_allocs)
    bad_width = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(8, 256),
        "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(192, 8),
    })
    with pytest.raises(UsageError, match="does not match"):
        resolve_base_views(bad_width, ltx_views, base_allocs)
    conv_patch = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.zeros(4, 304, 3, 3),
        "transformer.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.zeros(192, 4, 1, 1),
    })
    with pytest.raises(UsageError, match="2-D linear deltas"):
        resolve_base_views(conv_patch, ltx_views, base_allocs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for NVFP4 tests")
def test_nvfp4_patch_roundtrip_lora_lokr_stacked_and_gain_shift():
    _require_sm120()
    device = torch.device("cuda:0")
    torch.manual_seed(23)
    out_f, in_f = 192, 304
    k_pad = ((in_f + 63) // 64) * 64  # 320

    w_bf16 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.08
    vals_base, s_base, gain_base = _nvfp4_parts_from_bf16(w_bf16)

    w_deq_base = _dequant_nvfp4(vals_base, s_base, gain_base)
    assert w_deq_base[:, in_f:].abs().max().item() == 0.0

    # 1. Zero-scale patch preserves MSE-quantized base NVFP4 weights bit-exact in value and scales
    # (only canonicalizing negative-zero E2M1 nibbles 0x8 -> 0x0).
    vals_zero, s_zero, gain_zero = vals_base.clone(), s_base.clone(), gain_base.clone()
    a = torch.randn((16, in_f), dtype=torch.bfloat16, device=device) * 0.06
    b = torch.randn((out_f, 16), dtype=torch.bfloat16, device=device) * 0.06
    lora_delta = torch.mm(b, a)
    _apply_nvfp4_patch_inplace(
        vals_zero, s_zero, gain_zero, lora_delta, torch.tensor([0.0], device=device), in_f
    )
    assert torch.equal(s_zero, s_base)
    assert torch.equal(gain_zero, gain_base)
    assert torch.equal(_dequant_nvfp4(vals_zero, s_zero, gain_zero), w_deq_base)
    lo_base, hi_base = vals_base & 0x0F, (vals_base >> 4) & 0x0F
    lo_canon = torch.where(lo_base == 0x8, torch.zeros_like(lo_base), lo_base)
    hi_canon = torch.where(hi_base == 0x8, torch.zeros_like(hi_base), hi_base)
    assert torch.equal(vals_zero, lo_canon | (hi_canon << 4))

    # 2. LoRA patch with non-128-aligned rows (192) and padded K (304 -> 320).
    vals_lora, s_lora, gain_lora = vals_base.clone(), s_base.clone(), gain_base.clone()
    _apply_nvfp4_patch_inplace(
        vals_lora, s_lora, gain_lora, lora_delta, torch.tensor([0.75], device=device), in_f
    )
    deq_lora = _dequant_nvfp4(vals_lora, s_lora, gain_lora)
    expected_lora = w_deq_base[:, :in_f] + 0.75 * lora_delta.float()
    rel_err = (deq_lora[:, :in_f] - expected_lora).norm() / expected_lora.norm()
    assert rel_err.item() < 0.16
    assert deq_lora[:, in_f:].abs().max().item() == 0.0
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil((k_pad // 16) / 4)
    s_unswiz = s_lora.permute(0, 1, 4, 3, 2, 5).reshape(m_tiles * 128, k_tiles * 4)
    assert s_unswiz[out_f:, :].max().item() == 0

    # 3. LoKR patch via Kronecker product.
    w1 = torch.randn((12, 16), dtype=torch.bfloat16, device=device) * 0.15
    w2 = torch.randn((16, 19), dtype=torch.bfloat16, device=device) * 0.15
    lokr_delta = _kronecker_product(w1, w2)
    assert lokr_delta.shape == (out_f, in_f)
    vals_lokr, s_lokr, gain_lokr = vals_base.clone(), s_base.clone(), gain_base.clone()
    _apply_nvfp4_patch_inplace(
        vals_lokr, s_lokr, gain_lokr, lokr_delta, torch.tensor([1.0], device=device), in_f
    )
    deq_lokr = _dequant_nvfp4(vals_lokr, s_lokr, gain_lokr)
    expected_lokr = w_deq_base[:, :in_f] + lokr_delta.float()
    assert ((deq_lokr[:, :in_f] - expected_lokr).norm() / expected_lokr.norm()).item() < 0.16

    # 4. Stacked multi-adapter staging matches single-commit sum bit-exact.
    vals_stack, s_stack, gain_stack = vals_base.clone(), s_base.clone(), gain_base.clone()
    staged = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _nvfp4_begin_to_staging(vals_stack, s_stack, gain_stack, staged)
    _mxfp8_accumulate_to_staging(staged, lora_delta, torch.tensor([0.4], device=device), in_f)
    _mxfp8_accumulate_to_staging(staged, lokr_delta, torch.tensor([0.6], device=device), in_f)
    _nvfp4_commit_from_staging(staged, vals_stack, s_stack, gain_stack, in_f, seed=12345)

    vals_ref, s_ref, gain_ref = vals_base.clone(), s_base.clone(), gain_base.clone()
    ref_staged = w_deq_base.clone()
    ref_staged[:, :in_f].addcmul_(lora_delta, torch.tensor([0.4], device=device))
    ref_staged[:, :in_f].addcmul_(lokr_delta, torch.tensor([0.6], device=device))
    _nvfp4_commit_from_staging(ref_staged, vals_ref, s_ref, gain_ref, in_f, seed=12345)
    assert torch.equal(vals_stack, vals_ref)
    assert torch.equal(s_stack, s_ref)
    assert torch.equal(gain_stack, gain_ref)

    # 5. Upward global_scale shift when patched weights exceed the base envelope.
    vals_big, s_big, gain_big = vals_base.clone(), s_base.clone(), gain_base.clone()
    big_delta = lora_delta * 20.0
    _apply_nvfp4_patch_inplace(
        vals_big, s_big, gain_big, big_delta, torch.tensor([1.0], device=device), in_f
    )
    assert gain_big.item() > gain_base.item() * 2.0
    assert not torch.equal(s_big, s_base)
    assert not torch.equal(vals_big, vals_base)
    deq_big = _dequant_nvfp4(vals_big, s_big, gain_big)
    assert torch.isfinite(deq_big).all()
    expected_big = w_deq_base[:, :in_f] + big_delta.float()
    assert ((deq_big[:, :in_f] - expected_big).norm() / expected_big.norm()).item() < 0.16

    # 6. Downward gain shrink (max_abs < old_cap * 0.25), invalid old_g, and all-zero staged_2d.
    vals_shrink, s_shrink, gain_shrink = vals_base.clone(), s_base.clone(), gain_base.clone()
    staged_shrink = w_deq_base * 0.05
    _nvfp4_commit_from_staging(staged_shrink, vals_shrink, s_shrink, gain_shrink, in_f, seed=321)
    assert gain_shrink.item() < gain_base.item() * 0.25
    deq_shrink = _dequant_nvfp4(vals_shrink, s_shrink, gain_shrink)
    assert torch.isfinite(deq_shrink).all()
    assert ((deq_shrink[:, :in_f] - staged_shrink[:, :in_f]).norm() / staged_shrink[:, :in_f].norm()).item() < 0.16

    for bad_old_g in (0.0, float("nan")):
        vals_bad, s_bad = vals_base.clone(), s_base.clone()
        gain_bad = torch.tensor([bad_old_g], dtype=torch.float32, device=device)
        _nvfp4_commit_from_staging(w_deq_base.clone(), vals_bad, s_bad, gain_bad, in_f, seed=322)
        assert torch.isfinite(gain_bad).all() and gain_bad.item() > 0.0
        deq_bad = _dequant_nvfp4(vals_bad, s_bad, gain_bad)
        assert ((deq_bad[:, :in_f] - w_deq_base[:, :in_f]).norm() / w_deq_base[:, :in_f].norm()).item() < 0.16

    vals_zeros, s_zeros, gain_zeros = vals_base.clone(), s_base.clone(), gain_base.clone()
    _nvfp4_commit_from_staging(
        torch.zeros((out_f, k_pad), dtype=torch.float32, device=device),
        vals_zeros,
        s_zeros,
        gain_zeros,
        in_f,
        seed=323,
    )
    assert torch.isfinite(gain_zeros).all() and gain_zeros.item() > 0.0
    assert _dequant_nvfp4(vals_zeros, s_zeros, gain_zeros).abs().max().item() == 0.0

    # 7. Sub-ULP LoRA delta retains unbiased unit projection gain under deterministic SR.
    torch.manual_seed(97)
    w_big = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.045
    vb, sb, gb = _nvfp4_parts_from_bf16(w_big)
    deq0 = _dequant_nvfp4(vb, sb, gb)
    a_small = torch.randn((16, 512), dtype=torch.bfloat16, device=device) * 0.008
    b_small = torch.randn((512, 16), dtype=torch.bfloat16, device=device) * 0.008
    d_small = torch.mm(b_small, a_small)
    vp, sp, gp = vb.clone(), sb.clone(), gb.clone()
    _apply_nvfp4_patch_inplace(vp, sp, gp, d_small, torch.tensor([1.0], device=device), 512)
    deq1 = _dequant_nvfp4(vp, sp, gp)
    eff_d = deq1 - deq0
    true_d = d_small.float()
    proj_gain = (eff_d * true_d).sum().item() / (true_d * true_d).sum().item()
    assert 0.90 <= proj_gain <= 1.10, f"expected unbiased unit gain, got {proj_gain:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM120+ device required for NVFP4 tests")
def test_nvfp4_view_at_va_cuda_graph_capture_and_linear_forward():
    _require_sm120()
    from b12x.gemm.blockscaled import scale_storage, weight_parts
    from cuda.bindings import driver as cuda_driver
    from hyperflare_diffusion_recipes.components.nvfp4 import NVFP4Linear, NVFP4WorkspacePool

    device = torch.device("cuda:0")
    torch.manual_seed(41)
    out_f, in_f = 192, 304
    k_pad = ((in_f + 63) // 64) * 64
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil((k_pad // 16) / 4)

    w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.08
    bias = torch.randn((out_f,), dtype=torch.bfloat16, device=device) * 0.02
    pool = NVFP4WorkspacePool(device)
    layer = NVFP4Linear.from_bf16_tensor(w0, bias=bias, workspace_pool=pool)

    vals_gpu, scales_mma, gain_gpu, _ = weight_parts(layer.nvfp4_weight)
    s_phys_gpu = scale_storage(scales_mma, out_f, k_pad, 16).view(1, m_tiles, k_tiles, 32, 4, 4)

    # 1. Exercise production `_view_tensor_at_va` and `_staged_tensor_elems` against real CUDA pointers.
    ptrs = (vals_gpu.data_ptr(), s_phys_gpu.data_ptr(), gain_gpu.data_ptr())
    min_ptr = min(ptrs)
    max_end = max(
        vals_gpu.data_ptr() + vals_gpu.nbytes,
        s_phys_gpu.data_ptr() + s_phys_gpu.nbytes,
        gain_gpu.data_ptr() + gain_gpu.nbytes,
    )
    nv_views, _ = _make_nvfp4_views("dit.transformer_blocks[0].attn.to_q.nvfp4_weight", out_f, k_pad, 0)
    nv_views[0]["offset"] = vals_gpu.data_ptr() - min_ptr
    nv_views[1]["offset"] = s_phys_gpu.data_ptr() - min_ptr
    nv_views[2]["offset"] = gain_gpu.data_ptr() - min_ptr
    base_allocs = [{"index": 0, "name": "device-0", "address": min_ptr, "nbytes": max_end - min_ptr}]
    patches = parse_adapter_state_dict({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(8, in_f),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(out_f, 8),
    })
    matched = resolve_base_views(patches, nv_views, base_allocs)
    assert len(matched) == 1
    assert _staged_tensor_elems(matched[0]) == out_f * k_pad
    va_tensors = _view_tensor_at_va(matched[0], device)
    assert isinstance(va_tensors, tuple) and len(va_tensors) == 3
    v_va, s_va, g_va = va_tensors
    assert v_va.shape == (out_f, k_pad // 2) and v_va.dtype == torch.uint8 and v_va.data_ptr() == vals_gpu.data_ptr()
    assert (
        s_va.shape == (1, m_tiles, k_tiles, 32, 4, 4)
        and s_va.dtype == torch.uint8
        and s_va.data_ptr() == s_phys_gpu.data_ptr()
    )
    assert g_va.shape == (1,) and g_va.dtype == torch.float32 and g_va.data_ptr() == gain_gpu.data_ptr()

    # 2. Capture separate patch_begin / patch_accumulate / patch_commit graphs with zero host sync,
    # poison staging with NaNs before replay, and verify replay across scale=0.0 and scale=1.5.
    deq_base = _dequant_nvfp4(vals_gpu, s_phys_gpu, gain_gpu)
    a = torch.randn((16, in_f), dtype=torch.bfloat16, device=device) * 0.2
    b = torch.randn((out_f, 16), dtype=torch.bfloat16, device=device) * 0.2
    delta = torch.mm(b, a)
    scale_buf = torch.tensor([1.5], dtype=torch.float32, device=device)

    vals_eager, s_eager, gain_eager = vals_gpu.clone(), s_phys_gpu.clone(), gain_gpu.clone()
    _apply_nvfp4_patch_inplace(vals_eager, s_eager, gain_eager, delta, scale_buf, in_f, seed=77)

    vals_graph, s_graph, gain_graph = vals_gpu.clone(), s_phys_gpu.clone(), gain_gpu.clone()
    staged_graph = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    stream = torch.cuda.Stream(device=device)
    vals_warm, s_warm, gain_warm = vals_gpu.clone(), s_phys_gpu.clone(), gain_gpu.clone()
    with torch.cuda.stream(stream):
        _nvfp4_begin_to_staging(vals_warm, s_warm, gain_warm, staged_graph)
        _mxfp8_accumulate_to_staging(staged_graph, torch.mm(b, a), scale_buf, in_f)
        _nvfp4_commit_from_staging(staged_graph, vals_warm, s_warm, gain_warm, in_f, seed=77)
    stream.synchronize()

    g_begin = torch.cuda.CUDAGraph(keep_graph=True)
    g_acc = torch.cuda.CUDAGraph(keep_graph=True)
    g_commit = torch.cuda.CUDAGraph(keep_graph=True)
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(g_begin, stream=stream):
            _nvfp4_begin_to_staging(vals_graph, s_graph, gain_graph, staged_graph)
        with torch.cuda.graph(g_acc, stream=stream):
            _mxfp8_accumulate_to_staging(staged_graph, torch.mm(b, a), scale_buf, in_f)
        with torch.cuda.graph(g_commit, stream=stream):
            _nvfp4_commit_from_staging(staged_graph, vals_graph, s_graph, gain_graph, in_f, seed=77)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize(device)

    for graph in (g_begin, g_acc, g_commit):
        node_types = _cuda_graph_node_types(graph)
        assert node_types and int(cuda_driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY) not in node_types

    def _replay(scale: float) -> None:
        vals_graph.copy_(vals_gpu)
        s_graph.copy_(s_phys_gpu)
        gain_graph.copy_(gain_gpu)
        staged_graph.fill_(float("nan"))
        scale_buf.fill_(scale)
        g_begin.replay()
        g_acc.replay()
        g_commit.replay()
        torch.cuda.synchronize(device)

    # Replay at scale = 0.0 with NaN-poisoned staging (verifies same_g/keep_old_s in captured graphs).
    _replay(0.0)
    assert torch.equal(s_graph, s_phys_gpu)
    assert torch.equal(gain_graph, gain_gpu)
    assert torch.equal(_dequant_nvfp4(vals_graph, s_graph, gain_graph), deq_base)

    # Replay at scale = 1.5 with NaN-poisoned staging matches eager bit-for-bit.
    _replay(1.5)
    assert torch.equal(vals_graph, vals_eager)
    assert torch.equal(s_graph, s_eager)
    assert torch.equal(gain_graph, gain_eager)
    assert gain_graph.item() > gain_gpu.item()

    # 3. Warm and capture NVFP4Linear forward BEFORE patching, then patch in place and replay the
    # already-captured graph to prove b12x W4A16 reads updated values/scale_mma/global_scale.
    x = torch.randn((32, in_f), dtype=torch.bfloat16, device=device)
    y_out = torch.empty((32, out_f), dtype=torch.bfloat16, device=device)
    with torch.cuda.stream(stream):
        y_out.copy_(layer(x))
    stream.synchronize()

    fwd_graph = torch.cuda.CUDAGraph()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(fwd_graph, stream=stream):
            y_out.copy_(layer(x))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize(device)

    fwd_graph.replay()
    torch.cuda.synchronize(device)
    y_before = y_out.clone()
    y_base_ref = F.linear(x.float(), deq_base[:, :in_f], bias.float())
    assert ((y_before.float() - y_base_ref).norm() / y_base_ref.norm()).item() < 0.02

    old_gain = gain_gpu.item()
    big_delta = delta * 8.0
    _apply_nvfp4_patch_inplace(
        vals_gpu, s_phys_gpu, gain_gpu, big_delta, torch.tensor([1.0], device=device), in_f, seed=99
    )
    assert gain_gpu.item() > old_gain * 1.5

    fwd_graph.replay()
    torch.cuda.synchronize(device)
    assert not torch.allclose(y_out, y_before, atol=1e-2)

    deq_patched = _dequant_nvfp4(vals_gpu, s_phys_gpu, gain_gpu)
    y_deq = F.linear(x.float(), deq_patched[:, :in_f], bias.float())
    y_expected = F.linear(x.float(), deq_base[:, :in_f] + big_delta.float(), bias.float())
    assert ((y_out.float() - y_deq).norm() / y_deq.norm()).item() < 0.02
    assert ((y_out.float() - y_expected).norm() / y_expected.norm()).item() < 0.16
