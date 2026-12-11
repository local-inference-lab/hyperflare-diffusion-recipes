# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Diffusion model recipes and checkpoint catalog."""

from pathlib import Path

from ignition.declaration import Recipe
from ignition.registry import (
    ResolvedModel,
    aliases as _aliases,
    resolve as _resolve,
)


def recipes() -> tuple[Recipe, ...]:
    from .cosmos3_super.recipe import RECIPE as cosmos3_super
    from .cosmos3_t2i.recipe import RECIPE as cosmos3_t2i
    from .minimax_h3_image.recipe import RECIPE as minimax_h3_image
    from .qwen_image_21.recipe import RECIPE as qwen_image_21
    from .qwen_image_edit.recipe import RECIPE as qwen_image_edit
    from .z_image_turbo.recipe import RECIPE as z_image_turbo

    return cosmos3_super, cosmos3_t2i, minimax_h3_image, qwen_image_21, qwen_image_edit, z_image_turbo


def aliases() -> tuple[str, ...]:
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    return _resolve(model, hub_cache, recipes=recipes())
