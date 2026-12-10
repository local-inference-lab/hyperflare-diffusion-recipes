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
    return ()


def aliases() -> tuple[str, ...]:
    return _aliases(recipes())


def resolve(model: str, hub_cache: Path | None = None) -> ResolvedModel:
    return _resolve(model, hub_cache, recipes=recipes())
