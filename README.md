# Hyperflare Diffusion Recipes

Diffusers-based diffusion model recipes and preparation components for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Layout

- `hyperflare_diffusion_recipes/recipes/` — diffusion model recipes registered
  with `ignition.cli.main`.
- `hyperflare_diffusion_recipes/components/` — reusable PyTorch and Diffusers
  preparation components for captured CUDA-graph export.
- `hyperflare_diffusion_recipes/cli.py` — `ignition-diffusion` CLI entrypoint
  wrapping `ignition.cli.main`.

## Development

This repository resolves `ignition` and `flare-heliopause` against the sibling
`../flare-diffusion` worktree and uses upstream `diffusers` without a separate
FlashInfer checkout.

```sh
uv sync --extra test
.venv/bin/ignition-diffusion --help
```

## License

Licensed under the [Apache License 2.0](LICENSE).
