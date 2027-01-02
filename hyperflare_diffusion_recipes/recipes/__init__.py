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
    from .acestep_v15.recipe import RECIPE as acestep_v15
    from .cosmos3_super.recipe import RECIPE as cosmos3_super
    from .cosmos3_t2i.recipe import RECIPE as cosmos3_t2i
    from .flux2_klein.recipe import RECIPE as flux2_klein
    from .krea2.recipe import RECIPE as krea2
    from .ltx25.recipe import RECIPE as ltx25
    from .minimax_h3.recipe import RECIPE as minimax_h3
    from .minimax_h3_image.recipe import RECIPE as minimax_h3_image
    from .moss_image.recipe import RECIPE as moss_image
    from .qwen_image_21.recipe import RECIPE as qwen_image_21
    from .qwen_image_edit.recipe import RECIPE as qwen_image_edit
    from .wan22_ti2v.recipe import RECIPE as wan22_ti2v
    from .z_image_turbo.recipe import RECIPE as z_image_turbo

    return (
        acestep_v15,
        cosmos3_super,
        cosmos3_t2i,
        flux2_klein,
        krea2,
        ltx25,
        minimax_h3,
        minimax_h3_image,
        moss_image,
        qwen_image_21,
        qwen_image_edit,
        wan22_ti2v,
        z_image_turbo,
    )


def aliases() -> tuple[str, ...]:
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    return _resolve(model, hub_cache, recipes=recipes())
