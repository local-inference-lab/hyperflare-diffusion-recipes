# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and SM120 CUDA tests for NVFP4 (W4A4 / W4A16) DiT quantization and Cosmos3-Super wiring."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from hyperflare_diffusion_recipes.components import nvfp4 as nvfp4_mod
from hyperflare_diffusion_recipes.components.nvfp4 import (
    NVFP4_ACTIVATION_MODES,
    NVFP4_GROUP_SIZE,
    NVFP4_K_ALIGNMENT,
    NVFP4_N_ALIGNMENT,
    NVFP4Linear,
    NVFP4WorkspacePool,
    PreparedNVFP4Linear,
    dequantize_nvfp4_blocks,
    quantize_bf16_linear_as_nvfp4,
    quantize_module_linears_to_nvfp4,
    quantize_tensor_to_nvfp4_blocks,
)
from hyperflare_diffusion_recipes.recipes.cosmos3_super import (
    recipe as cosmos3_super_recipe,
)


def _is_sm120_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) in ((12, 0), (12, 1))


@dataclass(frozen=True)
class _FakeNVFP4Weight:
    values: torch.Tensor
    scale_mma: torch.Tensor
    global_scale: torch.Tensor
    global_scale_kind: str
    in_features: int
    out_features: int
    activation_global_scale: torch.Tensor | None = None

    @property
    def padded_in_features(self) -> int:
        return int(self.values.shape[1]) * 2


def test_nvfp4_block_quantization_accuracy_padding_and_guards():
    torch.manual_seed(42)
    # Test both 128-aligned width and padded (192 -> 256) width.
    for out_features, in_features in ((64, 256), (24, 192)):
        w = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.15
        values, scales, gain, padded = quantize_tensor_to_nvfp4_blocks(
            w, rows_per_chunk=16
        )
        expected_padded = (
            (in_features + NVFP4_K_ALIGNMENT - 1) // NVFP4_K_ALIGNMENT
        ) * NVFP4_K_ALIGNMENT
        assert padded == expected_padded
        assert values.shape == (out_features, expected_padded // 2)
        assert values.dtype == torch.uint8
        assert scales.shape == (out_features, expected_padded // NVFP4_GROUP_SIZE)
        assert scales.dtype == torch.float8_e4m3fn
        assert gain.shape == (1,)
        assert gain.dtype == torch.float32
        assert float(gain.item()) > 0.0

        recon = dequantize_nvfp4_blocks(values, scales, gain, in_features=in_features)
        assert recon.shape == (out_features, in_features)
        cos = F.cosine_similarity(recon.flatten(), w.float().flatten(), dim=0).item()
        assert cos > 0.99, f"expected NVFP4 cosine similarity > 0.99, got {cos:.4f}"

        # Compression ratio vs BF16 (2 B/elem) is 0.5625 B/elem (3.56x) on aligned widths.
        if in_features == expected_padded:
            bf16_bytes = out_features * in_features * 2
            nvfp4_bytes = values.numel() + scales.numel() + gain.numel() * 4
            assert bf16_bytes / nvfp4_bytes > 3.5

    # All-zero matrix stays finite and reconstructs cleanly to zeros.
    zeros = torch.zeros(16, 128, dtype=torch.bfloat16)
    z_vals, z_scales, z_gain, _ = quantize_tensor_to_nvfp4_blocks(zeros)
    z_recon = dequantize_nvfp4_blocks(z_vals, z_scales, z_gain, in_features=128)
    assert torch.isfinite(z_recon).all()
    assert torch.equal(z_recon, torch.zeros_like(z_recon))

    # Guard rails: non-finite, unaligned N/K, invalid chunk size, CPU-only CUDA wrapper.
    bad = torch.randn(16, 128, dtype=torch.bfloat16)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        quantize_tensor_to_nvfp4_blocks(bad)
    with pytest.raises(ValueError, match="8-aligned rows"):
        quantize_tensor_to_nvfp4_blocks(torch.randn(12, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="16-aligned columns"):
        quantize_tensor_to_nvfp4_blocks(torch.randn(16, 120, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="rows_per_chunk"):
        quantize_tensor_to_nvfp4_blocks(
            torch.randn(16, 128, dtype=torch.bfloat16), rows_per_chunk=0
        )
    with pytest.raises(ValueError, match="CUDA"):
        quantize_bf16_linear_as_nvfp4(torch.randn(16, 128, dtype=torch.bfloat16))


def test_nvfp4_workspace_pool_growth_and_capture_guard(monkeypatch):
    pool = NVFP4WorkspacePool("cpu", initial_bytes=1024)
    assert pool.nbytes == 1024
    buf0 = pool.buffer
    assert pool.numeric_tensors() == (buf0,)

    # Request within capacity reuses exact buffer.
    assert pool.reserve(512) is buf0
    assert pool.nbytes == 1024

    # Growth outside capture reallocates cleanly.
    buf1 = pool.reserve(4096)
    assert buf1 is not buf0
    assert pool.nbytes == 4096
    assert pool.numeric_tensors() == (buf1,)

    # Growth during CUDA graph capture fails closed.
    pool.device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert pool.reserve(4096) is buf1
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        pool.reserve(8192)


def test_nvfp4_linear_w4a4_and_a16_dispatch_contract_cpu(monkeypatch):
    assert PreparedNVFP4Linear is NVFP4Linear
    assert NVFP4_ACTIVATION_MODES == ("quantized", "auto", "a16")

    torch.manual_seed(9)
    out_features, in_features = 16, 192
    w_bf16 = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.2
    bias = torch.randn(out_features, dtype=torch.bfloat16) * 0.05
    values, scales, gain, padded = quantize_tensor_to_nvfp4_blocks(w_bf16)
    fake_weight = _FakeNVFP4Weight(
        values=values,
        scale_mma=scales,
        global_scale=gain,
        global_scale_kind="multiplier",
        in_features=padded,
        out_features=out_features,
    )

    recorded: list[dict] = []

    @dataclass(frozen=True)
    class _FakeQuery:
        rows: int
        activation_mode: str
        has_act_scale: bool
        allow_bf16_atomic_reduction: bool
        workspace_form: str = "owned"
        workspace_nbytes: int | None = None

    class _FakePlan:
        def __init__(self, query: _FakeQuery) -> None:
            self.query = query

        def memory_requirements(self):
            return SimpleNamespace(scratch_nbytes=2048)

    fake_blockscaled = SimpleNamespace(
        weight_parts=lambda w: (w.values, w.scale_mma, w.global_scale, True),
        query_from_call=lambda src, weight, **kw: _FakeQuery(
            rows=src.shape[0],
            activation_mode=kw["activation_mode"],
            has_act_scale=kw["activation_global_scale"] is not None,
            allow_bf16_atomic_reduction=kw["allow_bf16_atomic_reduction"],
        ),
        plan=lambda q: _FakePlan(q),
        mm=lambda x_2d, weight, *, out, plan, workspace, activation_global_scale=None: (
            recorded.append(
                {
                    "x_shape": tuple(x_2d.shape),
                    "out_shape": tuple(out.shape),
                    "ws_bytes": int(workspace.numel()),
                    "activation_mode": plan.query.activation_mode,
                    "allow_bf16_atomic_reduction": plan.query.allow_bf16_atomic_reduction,
                    "workspace_form": plan.query.workspace_form,
                    "act_scale": None
                    if activation_global_scale is None
                    else float(activation_global_scale.item()),
                }
            ),
            out.copy_(
                (
                    x_2d.float()
                    @ dequantize_nvfp4_blocks(
                        weight.values, weight.scale_mma, weight.global_scale
                    ).t()
                ).to(torch.bfloat16)
            ),
        ),
    )
    import sys

    import b12x.gemm as b12x_gemm

    monkeypatch.setattr(b12x_gemm, "blockscaled", fake_blockscaled)
    monkeypatch.setitem(sys.modules, "b12x.gemm.blockscaled", fake_blockscaled)

    pool = NVFP4WorkspacePool("cpu", initial_bytes=512)
    layer = NVFP4Linear(
        fake_weight,
        bias=bias,
        workspace_pool=pool,
        in_features=in_features,
        activation_mode="quantized",
    )
    assert layer.in_features == in_features
    assert layer.padded_in_features == padded
    assert layer.allow_bf16_atomic_reduction is True
    assert any(t is pool.buffer for t in layer.numeric_tensors())

    x = torch.randn(2, 5, in_features, dtype=torch.bfloat16)
    y = layer(x)
    assert y.shape == (2, 5, out_features)
    assert y.dtype == torch.bfloat16
    assert pool.nbytes == 2048
    assert len(recorded) == 1
    assert recorded[0]["x_shape"] == (10, padded)
    assert recorded[0]["activation_mode"] == "quantized"
    assert recorded[0]["allow_bf16_atomic_reduction"] is True
    assert recorded[0]["workspace_form"] == "provided"
    assert recorded[0]["act_scale"] is not None and recorded[0]["act_scale"] > 0.0

    ref = (
        x.float()
        @ dequantize_nvfp4_blocks(values, scales, gain, in_features=in_features).t()
        + bias.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(y, ref, atol=1e-2, rtol=1e-2)

    # Second call with same flattened M reuses cached plan.
    layer(x)
    assert list(layer._plans.keys()) == [10]

    # W4A16 mode passes activation_global_scale=None.
    layer_a16 = NVFP4Linear(
        fake_weight,
        bias=None,
        workspace_pool=pool,
        in_features=in_features,
        activation_mode="a16",
    )
    layer_a16(x)
    assert recorded[-1]["activation_mode"] == "a16"
    assert recorded[-1]["act_scale"] is None

    # Bad activation_mode or trailing dim raises ValueError.
    with pytest.raises(ValueError, match="activation_mode"):
        NVFP4Linear(fake_weight, workspace_pool=pool, activation_mode="bad")
    with pytest.raises(ValueError, match="trailing width"):
        layer(torch.randn(1, 3, in_features + 1, dtype=torch.bfloat16))


def test_quantize_module_linears_to_nvfp4_filtering_and_rebuild_manifest(monkeypatch):
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS

    assert "b12x.gemm.blockscaled._a16.NVFP4LinearWeight" in CONTAINER_FIELDS
    assert set(CONTAINER_FIELDS["b12x.gemm.blockscaled._a16.NVFP4LinearWeight"]) == {
        "values",
        "scale_mma",
        "global_scale",
        "activation_global_scale",
    }
    linear_key = f"{NVFP4Linear.__module__}.{NVFP4Linear.__qualname__}"
    assert linear_key in CONTAINER_FIELDS
    assert set(CONTAINER_FIELDS[linear_key]) == {"nvfp4_weight", "bias"}

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.keep_q = nn.Linear(128, 64, bias=False)
            self.skip_pred = nn.Linear(128, 64, bias=False)
            self.skip_k = nn.Linear(12, 64, bias=False)
            self.skip_n = nn.Linear(128, 6, bias=False)

    def _fake_pack(weight, *, activation_global_scale=None, core_storage=None):
        del activation_global_scale, core_storage
        vals, scales, gain, padded = quantize_tensor_to_nvfp4_blocks(weight)
        return _FakeNVFP4Weight(
            values=vals,
            scale_mma=scales,
            global_scale=gain,
            global_scale_kind="multiplier",
            in_features=padded,
            out_features=weight.shape[0],
        )

    monkeypatch.setattr(nvfp4_mod, "quantize_bf16_linear_as_nvfp4", _fake_pack)
    pool = NVFP4WorkspacePool("cpu", initial_bytes=512)
    model = _ToyModel().to(torch.bfloat16)
    count = quantize_module_linears_to_nvfp4(
        model,
        workspace_pool=pool,
        predicate=lambda name, _m: name != "skip_pred",
    )
    assert count == 1
    assert isinstance(model.keep_q, NVFP4Linear)
    assert isinstance(model.skip_pred, nn.Linear)
    assert isinstance(model.skip_k, nn.Linear)
    assert isinstance(model.skip_n, nn.Linear)
    assert NVFP4_N_ALIGNMENT == 8


def test_cosmos3_super_nvfp4_parameters_planning_and_streaming_guards(tmp_path):
    from ignition.parameters import ParameterContext

    assert cosmos3_super_recipe.DEFAULT_QUANTIZATION == "mxfp8"
    assert cosmos3_super_recipe.QUANTIZATION_CHOICES == ("mxfp8", "nvfp4", "bf16")

    ctx = ParameterContext(
        recipe=cosmos3_super_recipe.RECIPE,
        checkpoint=cosmos3_super_recipe.RECIPE.checkpoints[0],
    )
    default_params = cosmos3_super_recipe.Cosmos3SuperParameters()
    nvfp4_params = cosmos3_super_recipe.Cosmos3SuperParameters(quantization="nvfp4")
    bf16_params = cosmos3_super_recipe.Cosmos3SuperParameters(quantization="bf16")
    default_params.validate(ctx)
    nvfp4_params.validate(ctx)
    bf16_params.validate(ctx)

    base_bytes = cosmos3_super_recipe.RECIPE.checkpoints[0].device_bytes
    assert default_params.adjust_weights_bytes(base_bytes, ctx) == base_bytes
    assert bf16_params.adjust_weights_bytes(base_bytes, ctx) == base_bytes
    nvfp4_bytes = nvfp4_params.adjust_weights_bytes(base_bytes, ctx)
    assert nvfp4_bytes < base_bytes
    assert (
        base_bytes - nvfp4_bytes
        == cosmos3_super_recipe._COSMOS3_SUPER_NVFP4_SAVINGS_BYTES
    )

    from hyperflare_diffusion_recipes.recipes.cosmos3_t2i.bootstrap import (
        load_cosmos3_transformer_streaming,
    )

    with pytest.raises(ValueError, match="workspace_pool"):
        load_cosmos3_transformer_streaming(
            tmp_path, device="cpu", quantization="nvfp4", workspace_pool=None
        )
    with pytest.raises(ValueError, match="unsupported quantization"):
        load_cosmos3_transformer_streaming(
            tmp_path, device="cpu", quantization="int3", workspace_pool=None
        )


@pytest.mark.skipif(
    not _is_sm120_cuda(),
    reason="CUDA SM120/SM121 GPU required for live b12x NVFP4 W4A4 tests",
)
def test_nvfp4_linear_sm120_w4a4_parity_and_cuda_graph_replay():
    device = torch.device("cuda")
    torch.manual_seed(123)
    pool = NVFP4WorkspacePool(device, initial_bytes=64 << 20)
    ws_ptr_before = pool.buffer.untyped_storage().data_ptr()

    # Cosmos3 DiT representative shapes: hidden=5120, ffn=20480.
    w = (
        torch.randn(5120, 5120, device=device, dtype=torch.bfloat16) * 0.02
    ).contiguous()
    b = (torch.randn(5120, device=device, dtype=torch.bfloat16) * 0.01).contiguous()
    x = (
        torch.randn(1024, 5120, device=device, dtype=torch.bfloat16) * 0.5
    ).contiguous()

    ref = (x.float() @ w.float().t() + b.float()).to(torch.bfloat16)

    for mode in ("quantized", "a16"):
        layer = NVFP4Linear.from_bf16_tensor(
            w, bias=b, workspace_pool=pool, activation_mode=mode
        )
        eager = layer(x)
        cos = F.cosine_similarity(
            eager.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.985, f"mode={mode} cosine similarity too low: {cos:.5f}"

        # Capture and replay inside a CUDA graph (zero host sync, zero reallocation).
        static_x = x.clone()
        static_y = torch.empty_like(eager)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_y.copy_(layer(static_x))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(static_y, eager, atol=0.0, rtol=0.0)

    assert pool.buffer.untyped_storage().data_ptr() == ws_ptr_before
