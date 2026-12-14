# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU references for staged attention, blockscaled operands and preparation declarations."""

from b12x.gemm import blockscaled
from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows
from b12x.preparation import PreparationSession
from b12x.preparation.device import DetectedDevice
from b12x.preparation.types import DeviceIdentity
from diffusers.models.normalization import RMSNorm
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8WorkspacePool,
    PackedMXFP8Linear,
    declare_mxfp8_linears,
    fused_adaln_mxfp8_quantize,
    fused_gated_residual,
)
from hyperflare_diffusion_recipes.components.prefix_kv import gather_prefix, qk_rmsnorm_3d_rope_kv_stage, scatter_prefix
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateArena, DiffusionStateLayout


@pytest.mark.parametrize("interleaved,heads,kv_heads", [(True, 4, 4), (False, 4, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_staged_attention_matches_concatenation(interleaved, heads, kv_heads, dtype):
    gen = torch.Generator().manual_seed(73)
    batch, text, image, dim = 2, 7, 5, 32
    prefix = torch.randn((batch, text, 3, 2, kv_heads, dim), dtype=dtype, generator=gen)
    encoded = prefix.permute(2, 3, 0, 4, 1, 5).contiguous()
    layout = DiffusionStateLayout.from_diffusion_specs(prompt_shape=encoded.shape, prompt_dtype=dtype,
                                                       latent_shape=(image, dim))
    arena = DiffusionStateArena.allocate(layout, slots=2, device="cpu")
    row = torch.tensor([1])
    scatter_prefix(arena, "prompt_embeds", row, torch.tensor([1]), encoded)
    buffer = gather_prefix(arena, "prompt_embeds", row, text, image)
    address = buffer.data_ptr()
    valid = torch.tensor([[True] * 5 + [False] * 2 + [True] * image, [True] * (text + image)])[:, None, None]
    angle = torch.randn((batch, image, dim // 2), generator=gen)
    if interleaved:
        rotary = torch.polar(torch.ones_like(angle), angle)

        def rotate(x):
            cmplx = torch.view_as_complex(x.float().reshape(batch, image, -1, dim // 2, 2))
            return torch.view_as_real(cmplx * rotary.unsqueeze(2)).flatten(-2).to(dtype)
    else:
        angle = torch.cat((angle, angle), dim=-1)
        rotary = angle.cos().to(dtype), angle.sin().to(dtype)

        def rotate(x):
            return x * rotary[0].unsqueeze(2) + torch.cat((-x[..., 16:], x[..., :16]), -1) * rotary[1].unsqueeze(2)

    q_norm, k_norm = RMSNorm(dim, eps=1e-6).to(dtype), RMSNorm(dim, eps=1e-6).to(dtype)
    q_norm.weight.copy_(torch.linspace(0.25, 1.75, dim))
    k_norm.weight.copy_(q_norm.weight.flip(0))
    for _step in range(3):
        buffer[..., text:, :].fill_(float("nan"))
        for layer in range(3):
            packed = torch.randn((batch, image, heads + 2 * kv_heads, dim), dtype=dtype, generator=gen)
            q, k, v = packed.split((heads, kv_heads, kv_heads), dim=2)
            expected_q = rotate(q_norm(q)).transpose(1, 2)
            expected_k = torch.cat((prefix[:, :, layer, 0], rotate(k_norm(k))), dim=1).transpose(1, 2)
            expected_v = torch.cat((prefix[:, :, layer, 1], v), dim=1).transpose(1, 2)
            ref = F.scaled_dot_product_attention(expected_q, expected_k, expected_v, attn_mask=valid, enable_gqa=True)
            actual_q = qk_rmsnorm_3d_rope_kv_stage(q, k, v, q_norm, k_norm, rotary, buffer[layer])
            actual_k, actual_v = buffer[layer]
            for actual, expected in ((actual_q, expected_q), (actual_k, expected_k), (actual_v, expected_v)):
                assert actual.is_contiguous() and torch.equal(actual, expected)
            out = F.scaled_dot_product_attention(actual_q, actual_k, actual_v, attn_mask=valid, enable_gqa=True)
            assert torch.equal(out, ref)
        assert buffer.data_ptr() == address
        assert torch.equal(buffer[..., :text, :], encoded)
        assert torch.equal(arena.slot_view(1, "prompt_embeds"), encoded)


def _oracle(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1)
    fraction, exponent = torch.frexp(peak)
    power = torch.where(peak == 0, 0, exponent - 9 + (fraction > 0.875)).clamp(-127, 127)
    values = torch.ldexp(blocks, -power[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return values.flatten(-2), (power + 127).byte()


def _expand(values, scales):
    return torch.ldexp(values.float().unflatten(-1, (-1, 32)), (scales.int() - 127)[..., None]).flatten(-2)


@pytest.mark.parametrize("widths,bias", [((128, 64, 64), True), ((128, 128, 128), False), ((256, 256), False)])
@torch.no_grad()
def test_horizontal_projection_preserves_weight_blocks_and_output_order(widths, bias):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        layers = [nn.Linear(128, n, bias=bias, dtype=torch.bfloat16) for n in widths]
        x = torch.randn((5, 128), dtype=torch.bfloat16)
    packed = PackedMXFP8Linear.pack(*layers, workspace_pool=MXFP8WorkspacePool("cpu", initial_bytes=256))
    rows = packed.mxfp8_weight.weight
    scales = materialize_mxfp8_scale_rows(rows)[0].view(torch.uint8)
    actual_weights = _expand(rows.values, scales)
    inputs = _expand(*_oracle(x))
    output = F.linear(inputs, actual_weights).bfloat16()
    if bias:
        output += packed.bias
    for part, layer, weights in zip(output.split(packed.widths, -1), layers, actual_weights.split(widths), strict=True):
        reference = _expand(*_oracle(layer.weight))
        assert torch.equal(weights, reference)
        expected = F.linear(inputs, reference).bfloat16()
        if bias:
            expected += layer.bias
        assert torch.equal(part, expected)
    assert rows.scale_rows is None
    assert rows.values.shape == (sum(widths), 128)


@pytest.mark.parametrize("shifted", [True, False])
def test_adaln_and_gated_residual_preserve_bf16_rounding(shifted):
    gen = torch.Generator().manual_seed(91)
    x = torch.randn((2, 67, 384), dtype=torch.bfloat16, generator=gen)
    x[:, 0] = 2
    scale, shift, gate = torch.randn((2, 1, 3 * 384), dtype=x.dtype, generator=gen).chunk(3, -1)
    normed = F.layer_norm(x, (384,), eps=1e-5)
    modulated = normed * (1 + scale)
    if shifted:
        modulated += shift
    ref, scales = _oracle(modulated.flatten(0, 1))
    actual, swizzled = fused_adaln_mxfp8_quantize(x, scale, shift if shifted else None, eps=1e-5)
    decoded = swizzled.view(torch.uint8).view(2, 3, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(256, 12)
    assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(decoded[:134], scales)
    assert (decoded[134:] == 127).all()
    assert torch.equal(fused_gated_residual(x, gate, modulated), x + gate * modulated)
    with pytest.raises(ValueError, match="128-aligned"):
        fused_adaln_mxfp8_quantize(x[..., :96].contiguous(), scale[..., :96])


@pytest.fixture
def session():
    # Exercise the real collection methods without initializing a CUDA compiler toolchain.
    session = RecordedPreparationSession.__new__(RecordedPreparationSession)
    PreparationSession.__init__(session, device=DetectedDevice(None, None), compile_workers=0, prime=False)
    session._tune_status = "collecting"
    session._recorded_requests = {}
    session._finalizers = []
    return session


def test_recorded_blockscaled_catalog_deduplicates_shapes_and_requires_finalization(session):
    arena = ScratchArena("cpu", overlap=False)
    pool = MXFP8WorkspacePool("cpu", initial_bytes=256)
    layers = [nn.Linear(128, n, bias=False) for n in (128, 64, 64)]
    first, second = [PackedMXFP8Linear.pack(*layers, workspace_pool=pool) for _ in range(2)]
    declare_mxfp8_linears(None, [(first, (5,))], arena)
    declare_mxfp8_linears(session, [(first, (5, 64)), (second, (64, 5, 5))], arena)
    requests = tuple(session._recorded_requests.values())
    regular = [r.plan.query for r in requests if isinstance(r.plan.query, blockscaled.BlockscaledQuery)]
    encoded = [r.plan.query for r in requests if isinstance(r.plan.query, blockscaled.FixedBlockscaledQuery)]
    assert [(q.num_tokens, q.out_features) for q in regular] == [(64, 256), (5, 256)]
    assert [q.max_rows for q in encoded] == [64, 5]
    for query in regular:
        assert query.activation_mode == "quantized" and not query.allow_bf16_atomic_reduction
        assert query.output_mode == query.workspace_form == "provided"
    for query in encoded:
        x = torch.ones(1, query.max_rows, 128, dtype=torch.bfloat16)
        source = fused_adaln_mxfp8_quantize(x, x[:, :1])
        assert query == blockscaled.query_from_call(source, first.mxfp8_weight)
    for request in requests:
        assert request.benchmark_call is not None and not request.retain_benchmark_call
    assert len(session._finalizers) == 1
    with pytest.raises(RuntimeError, match="no finalized plan"):
        first(torch.zeros(5, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unique"):
        declare_mxfp8_linears(session, [(second, (5,))], arena)
    x = torch.zeros(1, 5, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="5 rows has no finalized plan"):
        second.project(x, norm=nn.LayerNorm(128, elementwise_affine=False), scale=x[:, :1])


@pytest.mark.parametrize("declared", [False, True])
def test_encoded_projection_shares_workspace_and_freezes_declared_rows(session, monkeypatch, declared):
    pool = MXFP8WorkspacePool("cpu", initial_bytes=256)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        x = torch.randn(2, 67, 128, dtype=torch.bfloat16)
        packed = PackedMXFP8Linear.pack(nn.Linear(128, 64), nn.Linear(128, 64), workspace_pool=pool)
    norm = nn.LayerNorm(128, elementwise_affine=False)
    scale = x[:, :1]
    if declared:
        declare_mxfp8_linears(session, [(packed, (134,))], ScratchArena("cpu", overlap=False))
        # Resolve the real plan's memory requirements from offline device geometry.
        target = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000"))
        with monkeypatch.context() as metadata:
            metadata.setattr("b12x.preparation.device.detect_device", lambda device: target)
            session._finalizers[0]()
        with pytest.raises(RuntimeError, match="132 rows has no finalized plan"):
            packed.project(x[:, :66].contiguous(), norm=norm, scale=scale)

    expected = fused_adaln_mxfp8_quantize(x, scale, eps=norm.eps)
    mm = blockscaled.mm
    calls = []

    def observe(source, weight, **kwargs):
        for tensor, reference in zip(source, expected, strict=True):
            assert tensor.untyped_storage().data_ptr() == pool.buffer.data_ptr()
            assert torch.equal(tensor.view(torch.uint8), reference.view(torch.uint8))
        plan = kwargs["plan"]
        assert plan.query == blockscaled.query_from_call(source, weight)
        calls.append(plan)
        return mm(source, weight, **kwargs)

    monkeypatch.setattr(blockscaled, "mm", observe)
    for poison in (0, 255):
        pool.buffer.fill_(poison)
        # The real packed wrapper validates its arguments before GPU dispatch.
        with pytest.raises(ValueError, match="source must be on CUDA"):
            packed.project(x, norm=norm, scale=scale)
    assert calls[0] is calls[1]
    if declared:
        assert any(request.plan is calls[0] for request in session._recorded_requests.values())
