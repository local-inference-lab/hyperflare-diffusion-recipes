# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for optional upstream SageAttention and SDPA diffusion attention helpers."""

from __future__ import annotations

import sys
import types
import warnings

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from hyperflare_diffusion_recipes.components import attention as attn_mod
from hyperflare_diffusion_recipes.components.attention import (
    ATTENTION_BACKENDS,
    SageFluxAttnProcessor,
    SageZImageAttnProcessor,
    diffusion_attention,
    install_flux_sage_attention,
    install_z_image_sage_attention,
    key_valid_additive_mask,
    resolve_attention_backend,
    sage_attention_available,
)


def _make_fake_sageattention_module(calls: list[tuple[str, dict]]):
    mod = types.ModuleType("sageattention")

    def _run(name: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs):
        calls.append((name, dict(kwargs)))
        assert kwargs["tensor_layout"] == "NHD"
        assert kwargs["is_causal"] is False
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=False,
            scale=kwargs.get("sm_scale"),
            enable_gqa=(q.shape[2] != k.shape[2]),
        )
        return out.transpose(1, 2)

    mod.sageattn = lambda q, k, v, **kw: _run("sageattn", q, k, v, **kw)
    mod.sageattn_qk_int8_pv_fp8_cuda = lambda q, k, v, **kw: _run(
        "sageattn_qk_int8_pv_fp8_cuda", q, k, v, **kw
    )
    mod.sageattn_qk_int8_pv_fp8_cuda_sm90 = lambda q, k, v, **kw: _run(
        "sageattn_qk_int8_pv_fp8_cuda_sm90", q, k, v, **kw
    )
    mod.sageattn_qk_int8_pv_fp16_cuda = lambda q, k, v, **kw: _run(
        "sageattn_qk_int8_pv_fp16_cuda", q, k, v, **kw
    )
    return mod


def test_key_valid_additive_mask_matches_boolean_sdpa():
    torch.manual_seed(7)
    b, s_q, s_kv, heads, dim = 2, 19, 23, 4, 64
    q = torch.randn(b, s_q, heads, dim, dtype=torch.float32)
    k = torch.randn(b, s_kv, heads, dim, dtype=torch.float32)
    v = torch.randn(b, s_kv, heads, dim, dtype=torch.float32)
    key_valid = torch.ones(b, s_kv, dtype=torch.bool)
    key_valid[0, 14:] = False
    key_valid[1, 18:] = False

    mask = key_valid_additive_mask(key_valid, dtype=q.dtype)
    assert mask.shape == (b, 1, 1, s_kv)
    assert mask.dtype == q.dtype

    got = diffusion_attention(q, k, v, backend="sdpa", key_valid=key_valid)
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=key_valid[:, None, None, :],
        is_causal=False,
    ).transpose(1, 2)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_resolve_attention_backend_validation_and_fallback(monkeypatch):
    assert ATTENTION_BACKENDS == ("sdpa", "sage", "sage_fp8", "sage_fp16")
    assert resolve_attention_backend("sdpa") == "sdpa"

    with pytest.raises(ValueError, match="attention_backend"):
        resolve_attention_backend("unknown")

    monkeypatch.setattr(attn_mod, "_import_sageattention", lambda: None)
    assert sage_attention_available() is False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_attention_backend("sage", fallback_to_sdpa=True) == "sdpa"
    assert len(caught) == 1
    assert "sageattention" in str(caught[0].message)

    with pytest.raises(RuntimeError, match="sageattention"):
        resolve_attention_backend("sage", fallback_to_sdpa=False)


def test_diffusion_attention_input_validation_and_mask_guards():
    q = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    mask = torch.ones(1, 8, dtype=torch.bool)

    with pytest.raises(ValueError, match="at most one"):
        diffusion_attention(q, k, v, key_valid=mask, attn_mask=mask[:, None, None, :])
    with pytest.raises(ValueError, match="4-D"):
        diffusion_attention(q[0], k, v)
    with pytest.raises(ValueError, match="divisible"):
        diffusion_attention(q, k[:, :, :3, :], v[:, :, :3, :])
    with pytest.raises(ValueError, match="key_valid shape"):
        diffusion_attention(q, k, v, key_valid=torch.ones(1, 7, dtype=torch.bool))
    with pytest.raises(ValueError, match="does not accept padding"):
        diffusion_attention(
            q, k, v, backend="sage", key_valid=mask, fallback_to_sdpa=False
        )
    # CPU tensor with fallback_to_sdpa=True transparently uses SDPA.
    out = diffusion_attention(q, k, v, backend="sage", fallback_to_sdpa=True)
    ref = diffusion_attention(q, k, v, backend="sdpa")
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_upstream_sage_dispatch_contract_and_sm120_fp8_kwargs(monkeypatch):
    calls: list[tuple[str, dict]] = []
    fake_mod = _make_fake_sageattention_module(calls)
    monkeypatch.setitem(sys.modules, "sageattention", fake_mod)
    monkeypatch.setattr(attn_mod, "_cuda_capability", lambda device=None: (12, 0))

    assert sage_attention_available(backend="sage") is True
    assert sage_attention_available(backend="sage_fp8") is True
    assert sage_attention_available(backend="sage_fp16") is True
    assert resolve_attention_backend("sage_fp8", fallback_to_sdpa=False) == "sage_fp8"

    # Exercise _call_upstream_sage directly for each upstream backend variant.
    torch.manual_seed(11)
    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    ref = diffusion_attention(q, k, v, backend="sdpa", scale=0.125)

    for backend, expected_fn in (
        ("sage", "sageattn"),
        ("sage_fp8", "sageattn_qk_int8_pv_fp8_cuda"),
        ("sage_fp16", "sageattn_qk_int8_pv_fp16_cuda"),
    ):
        calls.clear()
        out = attn_mod._call_upstream_sage(
            q, k, v, backend=backend, scale=0.125, smooth_k=True
        )
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        assert len(calls) == 1
        fn_name, kwargs = calls[0]
        assert fn_name == expected_fn
        assert kwargs["tensor_layout"] == "NHD"
        assert kwargs["is_causal"] is False
        assert kwargs["sm_scale"] == 0.125
        assert kwargs["smooth_k"] is True
        if backend == "sage_fp8":
            assert kwargs["qk_quant_gran"] == "per_warp"
            assert kwargs["pv_accum_dtype"] == "fp32+fp16"
        elif backend == "sage_fp16":
            assert kwargs["pv_accum_dtype"] == "fp32"

    # SM90 routes sage_fp8 to sageattn_qk_int8_pv_fp8_cuda_sm90 with fp32+fp32 accum.
    monkeypatch.setattr(attn_mod, "_cuda_capability", lambda device=None: (9, 0))
    assert sage_attention_available(backend="sage_fp8") is True
    calls.clear()
    out_sm90 = attn_mod._call_upstream_sage(
        q, k, v, backend="sage_fp8", scale=0.125, smooth_k=True
    )
    torch.testing.assert_close(out_sm90, ref, atol=0, rtol=0)
    assert calls == [
        (
            "sageattn_qk_int8_pv_fp8_cuda_sm90",
            {
                "tensor_layout": "NHD",
                "is_causal": False,
                "sm_scale": 0.125,
                "smooth_k": True,
                "pv_accum_dtype": "fp32+fp32",
            },
        )
    ]

    # SM80 supports sage and sage_fp16, not sage_fp8.
    monkeypatch.setattr(attn_mod, "_cuda_capability", lambda device=None: (8, 0))
    assert sage_attention_available(backend="sage") is True
    assert sage_attention_available(backend="sage_fp16") is True
    assert sage_attention_available(backend="sage_fp8") is False


class _DummyAttention(nn.Module):
    def __init__(self, dim: int, heads: int, *, with_added: bool = False):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.norm_q = None
        self.norm_k = None
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.processor = None
        if with_added:
            self.add_q_proj = nn.Linear(dim, dim, bias=False)
            self.add_k_proj = nn.Linear(dim, dim, bias=False)
            self.add_v_proj = nn.Linear(dim, dim, bias=False)
            self.norm_added_q = None
            self.norm_added_k = None
            self.to_add_out = nn.Linear(dim, dim, bias=False)

    def set_processor(self, processor):
        self.processor = processor


def test_z_image_and_flux_processors_install_and_match_sdpa():
    torch.manual_seed(17)
    dim, heads = 128, 2

    z_block = types.SimpleNamespace(attention=_DummyAttention(dim, heads))
    z_transformer = types.SimpleNamespace(noise_refiner=[z_block], layers=[z_block])
    assert install_z_image_sage_attention(z_transformer, min_seq_len=8) == 2
    assert isinstance(z_block.attention.processor, SageZImageAttnProcessor)

    x = torch.randn(1, 16, dim, dtype=torch.bfloat16)
    mask = torch.ones(1, 16, dtype=torch.bool)
    mask[0, 12:] = False
    z_block.attention.to(torch.bfloat16)
    out_sage = z_block.attention.processor(z_block.attention, x, attention_mask=mask)
    sdpa_proc = SageZImageAttnProcessor(backend="sdpa", min_seq_len=8)
    out_sdpa = sdpa_proc(z_block.attention, x, attention_mask=mask)
    torch.testing.assert_close(out_sage, out_sdpa, atol=0, rtol=0)

    flux_block = types.SimpleNamespace(
        attn=_DummyAttention(dim, heads, with_added=True).to(torch.bfloat16)
    )
    flux_transformer = types.SimpleNamespace(
        transformer_blocks=[flux_block], single_transformer_blocks=[]
    )
    assert install_flux_sage_attention(flux_transformer, min_seq_len=8) == 1
    assert isinstance(flux_block.attn.processor, SageFluxAttnProcessor)

    enc = torch.randn(1, 8, dim, dtype=torch.bfloat16)
    img_out, enc_out = flux_block.attn.processor(
        flux_block.attn, x, encoder_hidden_states=enc
    )
    ref_img, ref_enc = SageFluxAttnProcessor(backend="sdpa", min_seq_len=8)(
        flux_block.attn, x, encoder_hidden_states=enc
    )
    torch.testing.assert_close(img_out, ref_img, atol=0, rtol=0)
    torch.testing.assert_close(enc_out, ref_enc, atol=0, rtol=0)
