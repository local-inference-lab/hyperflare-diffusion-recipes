> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Diffusion Recipes

Diffusers-based diffusion and multimodal omni model recipes and preparation
components for [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
(Flare / Helios).

## Recipes

| Alias | Checkpoint | Modality | GPUs | Default steps |
|---|---|---|---|---|
| `acestep-v15-xl-turbo` | `ACE-Music/acestep-v15-xl-turbo-diffusers` | Text (+ optional lyrics) → 48 kHz stereo audio (`/v1/audio/speech`, BF16/MXFP8) | 1 | 8 (1–32) |
| `cosmos3-super` | `nvidia/Cosmos3-Super` | Text + image → text + image (omni, MXFP8/BF16, CFG) | 1 | 35 (1–50) |
| `cosmos3-super-t2i-4step` | `nvidia/Cosmos3-Super-Text2Image-4Step` | Text → text + image (omni, MXFP8/BF16) | 1 | 4 (fixed) |
| `flux2-klein-4b` | `black-forest-labs/FLUX.2-klein-4B` | Text + image → image (unified T2I + 1-image edit, BF16; `--language-model-only` for T2I-only) | 1 | 4 (1–50 at export; fixed per core) |
| `krea-2-turbo` | `krea/Krea-2-Turbo` | Text → image (BF16/MXFP8, distilled) | 1 | 8 (1–50) |
| `ltx-2.5` | `Lightricks/LTX-2.5-Diffusers` | Text + image → video + audio (distilled, BF16/MXFP8/NVFP4) | 1 | 8 (fixed) |
| `minimax-h3` | `MiniMaxAI/MiniMax-H3` | Text (+ optional first frame) → video + 32 kHz stereo audio (`/v1/videos`, MXFP8/BF16, `--attention {skip-sparse,trtllm,sa3}`) | 1 | 50 (1–60) |
| `moss-image-sft` | `OpenMOSS-Team/MOSS-Image-SFT` | Text + image → image (unified T2I + 1-image edit, BF16; `--language-model-only` for T2I-only, baked `--negative-prompt`) | 1 | 28 (1–64) |
| `moss-image-base` | `OpenMOSS-Team/MOSS-Image-Base` | Text + image → image (unified T2I + 1-image edit, BF16; `--language-model-only` for T2I-only, baked `--negative-prompt`) | 1 | 28 (1–64) |
| `qwen-image-2.1-turbo` | `Qwen/Qwen-Image-2.1-Turbo` | Text → image | 1 | 8 (1–64) |
| `qwen-image-2.1` | `Qwen/Qwen-Image-2.1` | Text → image | 1 | 8 (1–64) |
| `qwen-image-edit-2509` | `Qwen/Qwen-Image-Edit-2509` | Text + image → image (1–3 input images per edit, BF16/MXFP8/NVFP4, CFG) | 1 | 28 (1–64) |
| `wan2.2-ti2v-5b` | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Text (+ optional image) → video (`/v1/videos`, BF16/MXFP8, 24 fps NV12 → NVENC MP4) | 1 | 30 (1–50) |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | Text → image | 1 | 8 (1–50) |
| `minimax-h3-image` | `MiniMaxAI/MiniMax-H3-Image` | Text → image (declaration + single-rank modules; multi-rank TP capture not implemented) | 2 / 4 / 8 | 6 (fixed) |

## Repository layout

- `hyperflare_diffusion_recipes/recipes/` — model recipes registered with
  `ignition.cli.main`.
- `hyperflare_diffusion_recipes/components/` — reusable CUDA-graph-safe
  preparation components (`adapter`, `flow_matching`, `nv12`, `philox`,
  `preparation`, `qwen_vision`, `state_layout`, `mxfp8`, `nvfp4`, `omni_text`,
  `cosmos3_vision`).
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
.venv/bin/ignition-diffusion export-adapter --base-core CORE --adapter SOURCE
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
