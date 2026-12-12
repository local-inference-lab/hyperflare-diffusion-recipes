> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Diffusion Recipes

Diffusers-based diffusion and multimodal omni model recipes and preparation
components for [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
(Flare / Helios).

## Recipes

| Alias | Checkpoint | Modality | GPUs | Default steps |
|---|---|---|---|---|
| `cosmos3-super` | `nvidia/Cosmos3-Super` | Text + image → text + image (omni, MXFP8/BF16, CFG) | 1 | 35 (1–50) |
| `cosmos3-super-t2i-4step` | `nvidia/Cosmos3-Super-Text2Image-4Step` | Text → text + image (omni, MXFP8/BF16) | 1 | 4 (fixed) |
| `qwen-image-2.1-turbo` | `Qwen/Qwen-Image-2.1-Turbo` | Text → image | 1 | 8 (1–64) |
| `qwen-image-2.1` | `Qwen/Qwen-Image-2.1` | Text → image | 1 | 8 (1–64) |
| `qwen-image-edit-2509` | `Qwen/Qwen-Image-Edit-2509` | Text + image → image (1 input image per edit) | 1 or 2 | 28 (1 to 64) |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | Text → image | 1 | 8 (1–50) |
| `minimax-h3-image` | `MiniMaxAI/MiniMax-H3-Image` | Text → image (declaration + single-rank modules; multi-rank TP capture not implemented) | 2 / 4 / 8 | 6 (fixed) |

`ignition-diffusion export qwen-image-edit-2509 --gpus 0,1 --cfg-parallel`
assigns the conditional prediction to rank 0 and the unconditional prediction
to rank 1. Both local SM120 GPUs must fit the full weights and request state.
Each step gathers the two predictions before applying guidance and the Euler
update on both ranks. Single-GPU execution remains the default. Two-GPU CUDA
replay, image quality and serving performance are not qualified.

## Repository layout

- `hyperflare_diffusion_recipes/recipes/` — model recipes registered with
  `ignition.cli.main`.
- `hyperflare_diffusion_recipes/components/` — reusable CUDA-graph-safe
  preparation components (`flow_matching`, `philox`, `preparation`,
  `state_layout`, `mxfp8`, `omni_text`, `cosmos3_vision`).
- `hyperflare_diffusion_recipes/parameters.py`,
  `hyperflare_diffusion_recipes/cli.py` — offline-importable resolution and
  state-row helpers and the `ignition-diffusion` CLI entrypoint.
- `tests/` — CPU contract/unit tests and CUDA/serving integration tests.

## Usage

Install dependencies (resolving `ignition[prepare]` from
`NVIDIA/hyperflare-inference` and `flashinfer-python[b12x]` from
`local-inference-lab/flashinfer`) and export a runtime core:

```sh
uv sync --extra test
.venv/bin/ignition-diffusion export z-image-turbo --gpus 0
```

Serve the exported core with the native `flare` binary from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

Run the CPU test suite:

```sh
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

GPU and native serving tests require a CUDA device, a `flare` binary on `PATH`
(or set via `FLARE_BIN`), and the test opt-in environment variables checked in
each suite.

## Licensing and contributions

Project code is licensed under the [Apache License 2.0](LICENSE). Contributions
require Developer Certificate of Origin sign-off per
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review per
[docs/design-review.md](docs/design-review.md). Unresolved recipe work is
tracked in [docs/TODO.txt](docs/TODO.txt).
