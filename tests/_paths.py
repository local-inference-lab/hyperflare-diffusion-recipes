# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared binary and local Hugging Face cache discovery helpers for tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil


def find_flare_bin() -> Path | None:
    """Return the configured `flare` binary path from `FLARE_BIN` or `PATH`, if present."""
    configured = os.environ.get("FLARE_BIN")
    if configured:
        candidate = Path(configured)
        return candidate if candidate.is_file() else None
    found = shutil.which("flare")
    return Path(found) if found else None


def find_cached_snapshot(repo_id: str, revision: str) -> Path | None:
    """Return a locally cached Hugging Face snapshot directory without network access."""
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id, revision=revision, local_files_only=True)
    except Exception:
        return None
    resolved = Path(path)
    return resolved if resolved.is_dir() else None
