# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for Hyperflare diffusion model recipes."""

from pathlib import Path

from ignition.cli import main as ignition_main
from ignition.cli import parse_args as ignition_parse_args

from .recipes import recipes


def _export_adapter_handler(args) -> int:
    from .components.adapter import cli_export_adapter

    return cli_export_adapter(args)


def register_export_adapter_command(add_command) -> None:
    """Register the offline LoRA/LoKR/DoRA/diff `export-adapter` subcommand on `ignition-diffusion`."""
    exporting_adapter = add_command(
        "export-adapter",
        _export_adapter_handler,
        "prepare and export a signed LoRA, LoKR, DoRA, or diff weight-patching adapter core for a prepared base core",
    )
    exporting_adapter.add_argument(
        "--base-core",
        required=True,
        metavar="CORE",
        help="prepared signed base core directory, file, or cache entry",
    )
    exporting_adapter.add_argument(
        "--adapter",
        required=True,
        metavar="SOURCE",
        help="local .safetensors file, directory, or Hugging Face adapter repository ID",
    )
    exporting_adapter.add_argument(
        "--name",
        metavar="ID",
        help="adapter identifier exposed by GET /v1/adapters (default: derived from --adapter)",
    )
    exporting_adapter.add_argument(
        "--weight-name",
        metavar="FILE",
        help="specific .safetensors filename when --adapter directory or repo holds multiple files",
    )
    exporting_adapter.add_argument(
        "--default-scale",
        type=float,
        default=1.0,
        metavar="FLOAT",
        help="default adapter scale when requests omit scale (default: 1.0)",
    )
    exporting_adapter.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="explicit destination directory or packed file (default: <core_cache>/adapters/<name>/<entry>)",
    )
    exporting_adapter.add_argument(
        "--form",
        choices=("directory", "packed"),
        default="directory",
        help="payload container form (default: directory)",
    )
    exporting_adapter.add_argument(
        "--deployment",
        metavar="ID",
        help="select one deployment from a multi-deployment base core",
    )
    exporting_adapter.add_argument(
        "--gpu",
        type=int,
        default=0,
        metavar="INDEX",
        help="process-local GPU ordinal used to capture the adapter patch graph (default: 0)",
    )
    exporting_adapter.add_argument(
        "--official-source",
        metavar="URL",
        help="published repository URL when signing with a production key",
    )
    exporting_adapter.add_argument(
        "--publisher-key",
        dest="publisher_keys",
        action="append",
        type=Path,
        default=[],
        help="trusted public publisher profile authenticating the base core; repeatable",
    )
    exporting_adapter.add_argument(
        "--development-publisher",
        type=Path,
        help="source development public profile (default: beside config)",
    )


def parse_args(argv=None):
    """Parse `ignition-diffusion` CLI arguments including diffusion-owned commands."""
    return ignition_parse_args(
        argv,
        recipes=recipes(),
        prog="ignition-diffusion",
        extra_commands=(register_export_adapter_command,),
    )


def main(argv=None) -> int:
    package_root = Path(__file__).resolve().parent
    return ignition_main(
        argv,
        recipes=recipes(),
        prog="ignition-diffusion",
        source_roots=(("hyperflare_diffusion_recipes", package_root),),
        extra_commands=(register_export_adapter_command,),
    )


if __name__ == "__main__":
    raise SystemExit(main())
