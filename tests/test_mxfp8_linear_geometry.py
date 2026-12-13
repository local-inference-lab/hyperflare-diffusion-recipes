# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for MXFP8 activation and packed weight geometry."""

import pytest
import torch
from b12x._lib.intrinsics.reference import quantize_grouped_mxfp8_torch
from b12x.gemm.blockscaled import MXFP8LinearWeight
from b12x.preparation import Plan
from b12x.quantization.mxfp8 import MXFP8Rows

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
)


@pytest.mark.parametrize("width", [96, 128])
def test_mxfp8_linear_preserves_logical_width_in_blockscaled_plan(monkeypatch, width):
    weights = torch.zeros(1, 128, 128, dtype=torch.bfloat16)
    weights[:, :, :width] = 1
    payload, scales = quantize_grouped_mxfp8_torch(weights, torch.tensor([128]))
    packed = MXFP8Rows(values=payload.squeeze(-1).view(torch.float8_e4m3fn), scale_rows=None, scale_mma=scales)
    weight = MXFP8LinearWeight(packed, in_features=width, padded_in_features=128, out_features=128)
    layer = MXFP8Linear(weight, workspace_pool=MXFP8WorkspacePool("cpu", initial_bytes=256))

    class PlanDeclared(Exception):
        pass

    def stop_before_device_selection(plan):
        raise PlanDeclared(plan.query)

    # b12x validates the operands and declares the plan before sizing device scratch.
    monkeypatch.setattr(Plan, "memory_requirements", stop_before_device_selection)
    with pytest.raises(PlanDeclared) as declared:
        layer(torch.ones(2, 3, width, dtype=torch.bfloat16))
    query = declared.value.args[0]
    assert (query.num_tokens, query.in_features, query.padded_in_features) == (6, width, 128)
