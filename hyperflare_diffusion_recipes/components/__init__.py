# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable diffusion preparation components for Flare/Helios."""

from .flow_matching import (
    IMAGENET_PIXEL_MEAN,
    IMAGENET_PIXEL_STD,
    MINIMAX_H3_IMAGE_SAMPLE_SIGMAS,
    FixedSigmaSchedule,
    euler_velocity_step,
    flow_match_shifted_sigmas,
    imagenet_rgb_to_uint8_hwc,
    minimax_h3_image_sigmas,
    unit_range_rgb_to_uint8_hwc,
)
from .philox import (
    PHILOX_M0,
    PHILOX_M1,
    PHILOX_ROUNDS,
    PHILOX_W0,
    PHILOX_W1,
    PhiloxGaussianNoise,
    philox4x32_10_uint32,
    philox_normal,
    unpack_uint64_words,
)
from .preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    DiffusionSession,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    register_module_numeric_buffers,
    register_numeric_buffers,
    resolution_specs_from_canvas,
    write_diffusion_completion,
)
from .state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
    DiffusionStateRegion,
)

__all__ = [
    "COMPLETION_RECORD_FIELDS",
    "DiffusionExecutionBuffers",
    "DiffusionResolutionSpec",
    "DiffusionSession",
    "DiffusionStateArena",
    "DiffusionStateLayout",
    "DiffusionStateRegion",
    "FixedSigmaSchedule",
    "IMAGENET_PIXEL_MEAN",
    "IMAGENET_PIXEL_STD",
    "MINIMAX_H3_IMAGE_SAMPLE_SIGMAS",
    "PHILOX_M0",
    "PHILOX_M1",
    "PHILOX_ROUNDS",
    "PHILOX_W0",
    "PHILOX_W1",
    "PhiloxGaussianNoise",
    "STATUS_FINISHED",
    "STATUS_INACTIVE",
    "STATUS_RUNNING",
    "euler_velocity_step",
    "flow_match_shifted_sigmas",
    "imagenet_rgb_to_uint8_hwc",
    "minimax_h3_image_sigmas",
    "philox4x32_10_uint32",
    "philox_normal",
    "prepare_diffusion_frontend_and_assets",
    "prepare_diffusion_model",
    "register_module_numeric_buffers",
    "register_numeric_buffers",
    "resolution_specs_from_canvas",
    "unit_range_rgb_to_uint8_hwc",
    "unpack_uint64_words",
    "write_diffusion_completion",
]
