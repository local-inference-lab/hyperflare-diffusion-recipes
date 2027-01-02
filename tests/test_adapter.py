# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for diffusion LoRA/LoKR adapter parsing, view matching, MXFP8 patching, and CLI."""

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
    DiffPatch,
    LokrPatch,
    LoraPatch,
    _apply_dora_dense_inplace,
    _apply_mxfp8_patch_inplace,
    _kronecker_product,
    _mxfp8_accumulate_to_staging,
    _mxfp8_begin_to_staging,
    _mxfp8_commit_from_staging,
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


def test_parse_dora_variants_and_fail_closed():
    tensors = {
        "diffusion_model.blocks.0.attn.gate.lora_A.weight": torch.randn(8, 32),
        "diffusion_model.blocks.0.attn.gate.lora_B.weight": torch.randn(64, 8),
        "diffusion_model.blocks.0.attn.gate.magnitude": torch.rand(64) + 0.5,
        "transformer.img_in.lora_down.weight": torch.randn(4, 16),
        "transformer.img_in.lora_up.weight": torch.randn(32, 4),
        "transformer.img_in.dora_scale": torch.rand(32, 1) + 0.5,
        "base_model.model.transformer.conv_in.lora_A.default.weight": torch.randn(4, 8, 1, 1),
        "base_model.model.transformer.conv_in.lora_B.default.weight": torch.randn(16, 4, 1, 1),
        "base_model.model.transformer.conv_in.lora_magnitude_vector.default.weight": torch.rand(16, 1, 1, 1) + 0.5,
        "transformer.proj.lokr_w1": torch.randn(2, 2),
        "transformer.proj.lokr_w2": torch.randn(8, 4),
        "transformer.proj.dora_scale": torch.rand(16) + 0.5,
    }
    patches = {p.target_key: p for p in parse_adapter_state_dict(tensors)}
    assert len(patches) == 4
    assert isinstance(patches["diffusion_model.blocks.0.attn.gate"], LoraPatch)
    assert patches["diffusion_model.blocks.0.attn.gate"].dora_scale is not None
    assert patches["diffusion_model.blocks.0.attn.gate"].dora_scale.shape == (64,)
    assert patches["transformer.img_in"].dora_scale is not None
    assert patches["transformer.img_in"].dora_scale.shape == (32,)
    assert patches["transformer.conv_in"].dora_scale is not None
    assert patches["transformer.conv_in"].dora_scale.shape == (16,)
    assert isinstance(patches["transformer.proj"], LokrPatch)
    assert patches["transformer.proj"].dora_scale is not None
    assert patches["transformer.proj"].dora_scale.shape == (16,)

    # Orphan magnitude without weight patch
    with pytest.raises(UsageError, match="requires a LoRA or LoKR weight patch"):
        parse_adapter_state_dict({"transformer.img_in.magnitude": torch.ones(32)})
    # Length mismatch
    with pytest.raises(UsageError, match="does not match delta output dimension"):
        parse_adapter_state_dict({
            "transformer.img_in.lora_A.weight": torch.zeros(4, 16),
            "transformer.img_in.lora_B.weight": torch.zeros(32, 4),
            "transformer.img_in.magnitude": torch.ones(16),
        })
    # Non-singleton trailing dimension
    with pytest.raises(UsageError, match="broadcastable"):
        parse_adapter_state_dict({
            "transformer.img_in.lora_A.weight": torch.zeros(4, 16),
            "transformer.img_in.lora_B.weight": torch.zeros(32, 4),
            "transformer.img_in.dora_scale": torch.ones(32, 2),
        })
    # DoRA magnitude on full weight diff
    with pytest.raises(UsageError, match="not supported on full weight-diff"):
        parse_adapter_state_dict({
            "transformer.img_in.diff": torch.zeros(32, 16),
            "transformer.img_in.magnitude": torch.ones(32),
        })


def test_parse_diff_and_diff_b_standalone_and_paired():
    tensors = {
        "diffusion_model.first.diff_b": torch.randn(64),
        "diffusion_model.blocks.0.attn.wq.lora_down.weight": torch.randn(8, 32),
        "diffusion_model.blocks.0.attn.wq.lora_up.weight": torch.randn(64, 8),
        "diffusion_model.blocks.0.attn.wq.diff_b": torch.randn(64),
        "transformer.out.diff": torch.randn(16, 32),
    }
    patches = parse_adapter_state_dict(tensors)
    by_key_param = {(p.target_key, p.target_param): p for p in patches}
    assert len(by_key_param) == 4

    bias_only = by_key_param[("diffusion_model.first", "bias")]
    assert isinstance(bias_only, DiffPatch)
    assert bias_only.dora_scale is None
    assert bias_only.delta_shape == (64,)

    paired_w = by_key_param[("diffusion_model.blocks.0.attn.wq", "weight")]
    paired_b = by_key_param[("diffusion_model.blocks.0.attn.wq", "bias")]
    assert isinstance(paired_w, LoraPatch)
    assert paired_w.target_param == "weight"
    assert isinstance(paired_b, DiffPatch)
    assert paired_b.delta_shape == (64,)

    diff_w = by_key_param[("transformer.out", "weight")]
    assert isinstance(diff_w, DiffPatch)
    assert diff_w.delta_shape == (16, 32)

    with pytest.raises(UsageError, match="unsupported DiffPatch target_param"):
        DiffPatch("transformer.first", torch.zeros(16), target_param="invalid")

    with pytest.raises(UsageError, match="at least 1D"):
        parse_adapter_state_dict({"transformer.first.diff_b": torch.tensor(1.0)})
    with pytest.raises(UsageError, match="alpha tensor is not supported for bias-diff-only"):
        parse_adapter_state_dict({
            "transformer.first.diff_b": torch.zeros(16),
            "transformer.first.alpha": torch.tensor(8.0),
        })
    with pytest.raises(UsageError, match="alpha tensor is not supported for weight-diff"):
        parse_adapter_state_dict({
            "transformer.first.diff": torch.zeros(16, 8),
            "transformer.first.alpha": torch.tensor(8.0),
        })


def test_resolve_base_views_diff_b_and_paired_lora_with_krea2_normalizer():
    base_allocs = [{"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 24}]
    base_views = [
        {
            "name": "dit.img_in.bias",
            "dtype": "bfloat16",
            "shape": [64],
            "stride": [1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 0,
            "nbytes": 64 * 2,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.transformer_blocks[0].attn.to_q.weight",
            "dtype": "bfloat16",
            "shape": [64, 32],
            "stride": [32, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 4096,
            "nbytes": 64 * 32 * 2,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.transformer_blocks[0].attn.to_q.bias",
            "dtype": "bfloat16",
            "shape": [64],
            "stride": [1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 16384,
            "nbytes": 64 * 2,
            "storage_class": "weights",
            "packing": None,
        },
    ]
    patches = parse_adapter_state_dict({
        "diffusion_model.first.diff_b": torch.randn(64),
        "diffusion_model.blocks.0.attn.wq.lora_down.weight": torch.randn(4, 32),
        "diffusion_model.blocks.0.attn.wq.lora_up.weight": torch.randn(64, 4),
        "diffusion_model.blocks.0.attn.wq.diff_b": torch.randn(64),
    })
    normalizer = resolve_recipe_key_normalizer({"recipe": "krea2"}, "krea/Krea-2-Turbo")
    matched = resolve_base_views(patches, base_views, base_allocs, key_normalizer=normalizer)
    assert [m.view["name"] for m in matched] == [
        "dit.img_in.bias",
        "dit.transformer_blocks[0].attn.to_q.weight",
        "dit.transformer_blocks[0].attn.to_q.bias",
    ]


def test_apply_dora_dense_inplace_cpu_math():
    torch.manual_seed(7)
    for shape in ((64, 32), (16, 8, 3, 3)):
        w0 = torch.randn(shape, dtype=torch.float32) * 0.1
        # Include an exact zero row to verify clamp_min(1e-8) avoids NaN/Inf.
        w0[0].zero_()
        delta = torch.randn(shape, dtype=torch.float32) * 0.03
        delta[0].zero_()
        m = w0.flatten(1).norm(dim=1) + torch.rand(shape[0]) * 0.2
        m[0] = 0.0

        v = w0 + delta
        v_norm = torch.linalg.vector_norm(v.flatten(1), dim=1).clamp_min(1e-8)
        dora_full = v * (m / v_norm).reshape(shape[0], *([1] * (len(shape) - 1)))

        for s in (0.0, 0.5, 1.0, -0.5):
            got = w0.clone()
            delta_before = delta.clone()
            _apply_dora_dense_inplace(got, delta, m, torch.tensor([s], dtype=torch.float32))
            assert torch.equal(delta, delta_before)
            expected = w0 + s * (dora_full - w0)
            assert torch.isfinite(got).all()
            if s == 0.0:
                assert torch.equal(got, w0)
            else:
                assert torch.allclose(got, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_dense_dora_and_diff_cuda_graph_capture_and_replay():
    import ctypes

    libcuda = ctypes.CDLL("libcuda.so.1")
    libcuda.cuGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    libcuda.cuGraphGetNodes.restype = ctypes.c_int
    libcuda.cuGraphNodeGetType.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    libcuda.cuGraphNodeGetType.restype = ctypes.c_int
    device = torch.device("cuda:0")
    torch.manual_seed(23)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        w0 = torch.randn((128, 64), dtype=dtype, device=device) * 0.1
        b0 = torch.randn((128,), dtype=dtype, device=device) * 0.1
        a = torch.randn((8, 64), dtype=dtype, device=device) * 0.05
        b = torch.randn((128, 8), dtype=dtype, device=device) * 0.05
        m = (w0.float().norm(dim=1) * 1.15).contiguous()
        diff_b = torch.randn((128,), dtype=dtype, device=device) * 0.02
        scale_buf = torch.tensor([0.85], dtype=torch.float32, device=device)

        w_graph = w0.clone()
        b_graph = b0.clone()

        def _run():
            _apply_dora_dense_inplace(w_graph, torch.mm(b, a), m, scale_buf)
            b_graph.addcmul_(diff_b, scale_buf.to(dtype))

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            _run()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            _run()
        torch.cuda.synchronize(device)

        # Ensure every captured node is a kernel node (type 0): memcpy/memset nodes cannot
        # target excluded external base-core VAs during heliopause graph export.
        raw_graph = ctypes.c_void_p(graph.raw_cuda_graph())
        node_count = ctypes.c_size_t(0)
        assert libcuda.cuGraphGetNodes(raw_graph, None, ctypes.byref(node_count)) == 0
        nodes = (ctypes.c_void_p * node_count.value)()
        assert libcuda.cuGraphGetNodes(raw_graph, nodes, ctypes.byref(node_count)) == 0
        node_types = []
        for idx in range(node_count.value):
            node_type = ctypes.c_int(0)
            assert libcuda.cuGraphNodeGetType(nodes[idx], ctypes.byref(node_type)) == 0
            node_types.append(node_type.value)
        assert node_types and all(t == 0 for t in node_types), f"{dtype}: unexpected graph node types {node_types}"

        for s in (0.0, 0.5, 1.0, -0.5):
            w_graph.copy_(w0)
            b_graph.copy_(b0)
            scale_buf.fill_(s)
            graph.replay()
            torch.cuda.synchronize(device)

            w_ref = w0.clone()
            b_ref = b0.clone()
            _apply_dora_dense_inplace(w_ref, torch.mm(b, a), m, torch.tensor([s], device=device))
            b_ref.addcmul_(diff_b, torch.tensor([s], dtype=dtype, device=device))
            assert torch.equal(w_graph, w_ref)
            assert torch.equal(b_graph, b_ref)
            if s == 0.0:
                assert torch.equal(w_graph, w0)
                assert torch.equal(b_graph, b0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_mxfp8_staged_dora_and_lora_graph_capture_and_parity():
    device = torch.device("cuda:0")
    out_f, in_f = 256, 320
    k_pad = ((in_f + 127) // 128) * 128
    m_tiles = math.ceil(out_f / 128)
    k_tiles = math.ceil(k_pad / 128)
    torch.manual_seed(41)

    w0 = torch.randn((out_f, in_f), dtype=torch.bfloat16, device=device) * 0.1
    vals_base = torch.zeros((out_f, k_pad), dtype=torch.float8_e4m3fn, device=device)
    s_base = torch.full((1, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8, device=device)
    _apply_mxfp8_patch_inplace(vals_base, s_base, w0, torch.tensor([1.0], device=device), in_f)

    a_lora = torch.randn((8, in_f), dtype=torch.bfloat16, device=device) * 0.02
    b_lora = torch.randn((out_f, 8), dtype=torch.bfloat16, device=device) * 0.02
    a_dora = torch.randn((8, in_f), dtype=torch.bfloat16, device=device) * 0.02
    b_dora = torch.randn((out_f, 8), dtype=torch.bfloat16, device=device) * 0.02
    m_dora = (w0.float().norm(dim=1) * 1.1).contiguous()
    scale_lora = torch.tensor([0.5], dtype=torch.float32, device=device)
    scale_dora = torch.tensor([0.75], dtype=torch.float32, device=device)

    shared_staging = torch.empty((out_f * k_pad,), dtype=torch.float32, device=device)
    staged_2d = shared_staging.view(out_f, k_pad)

    vals_g = vals_base.clone()
    s_g = s_base.clone()

    def _run_staged():
        _mxfp8_begin_to_staging(vals_g, s_g, staged_2d)
        _mxfp8_accumulate_to_staging(staged_2d, torch.mm(b_lora, a_lora), scale_lora, in_f)
        _mxfp8_accumulate_to_staging(staged_2d, torch.mm(b_dora, a_dora), scale_dora, in_f, m_dora)
        _mxfp8_commit_from_staging(staged_2d, vals_g, s_g, in_f)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        _run_staged()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run_staged()
    torch.cuda.synchronize(device)

    # Zero-scale parity: preserves base MXFP8 weights bit-exact in dequantized value.
    vals_g.copy_(vals_base)
    s_g.copy_(s_base)
    scale_lora.fill_(0.0)
    scale_dora.fill_(0.0)
    graph.replay()
    torch.cuda.synchronize(device)

    deq_base = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    deq_zero = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_base, s_base, deq_base)
    _mxfp8_begin_to_staging(vals_g, s_g, deq_zero)
    assert torch.equal(deq_zero, deq_base)

    # Stacked LoRA + DoRA graph replay matches an independent FP32 reference (and differs from LoRA-only).
    vals_g.copy_(vals_base)
    s_g.copy_(s_base)
    scale_lora.fill_(0.5)
    scale_dora.fill_(0.75)
    graph.replay()
    torch.cuda.synchronize(device)

    ref_stage = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_base, s_base, ref_stage)
    ref_stage[:, :in_f] += 0.5 * torch.mm(b_lora, a_lora).float()

    vals_lora_only = vals_base.clone()
    s_lora_only = s_base.clone()
    _mxfp8_commit_from_staging(ref_stage, vals_lora_only, s_lora_only, in_f)
    assert not torch.equal(vals_g.view(torch.uint8), vals_lora_only.view(torch.uint8))

    w_sl = ref_stage[:, :in_f]
    v_ref = w_sl + torch.mm(b_dora, a_dora).float()
    v_norm = torch.linalg.vector_norm(v_ref, dim=1).clamp_min(1e-8)
    dora_full = v_ref * (m_dora / v_norm).unsqueeze(1)
    ref_stage[:, :in_f] = w_sl + 0.75 * (dora_full - w_sl)

    assert torch.allclose(staged_2d, ref_stage, atol=1e-5, rtol=1e-5)

    deq_g = torch.empty((out_f, k_pad), dtype=torch.float32, device=device)
    _mxfp8_begin_to_staging(vals_g, s_g, deq_g)
    rel_err = (deq_g[:, :in_f] - ref_stage[:, :in_f]).norm() / ref_stage[:, :in_f].norm()
    assert rel_err.item() < 0.06
    assert deq_g[:, in_f:].abs().max().item() == 0.0
