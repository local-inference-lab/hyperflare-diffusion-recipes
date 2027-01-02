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
| `krea-2-turbo` | `krea/Krea-2-Turbo` | Text → image (BF16/MXFP8, distilled) | 1 | 8 (1–50) |
| `ltx-2.5` | `Lightricks/LTX-2.5-Diffusers` | Text + image → video + audio (distilled, BF16/MXFP8/NVFP4) | 1 | 8 (fixed) |
| `minimax-h3` | `MiniMaxAI/MiniMax-H3` | Text (+ optional first frame) → video + 32 kHz stereo audio (`/v1/videos`, MXFP8/BF16, `--attention {skip-sparse,trtllm,sa3}`) | 1 | 50 (1–60) |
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
  `preparation`, `state_layout`, `mxfp8`, `nvfp4`, `omni_text`,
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

### LTX-2.5 two-stage MXFP8 export

The default LTX-2.5 recipe denoises at the output resolution. For two-stage
rendering, cache the optional BF16 spatial upsampler in the same Hugging Face
Hub cache as the distilled checkpoint. The example uses the default
`paths.hub_cache` and requires access to `Lightricks/LTX-2.5-Diffusers`.

```sh
.venv/bin/hf download Lightricks/LTX-2.5-Diffusers \
  latent_upsampler/diffusion_pytorch_model.safetensors \
  --revision 6c8059af7e66620e0c6bab3237cd591e2fdf61b7 \
  --cache-dir "$HOME/.cache/huggingface/hub"
.venv/bin/ignition-diffusion export ltx-2.5 --gpus 0 --max-concurrency 1 \
  --quantization mxfp8 --two-stage --vae-tiling \
  --video-variants 1280x704x49,1280x704x121
```

The upsampler adds about 950 MiB of weights. Both output dimensions must
be divisible by 64. The preparation budget covers up to 901,120 pixels per
frame and 121 frames. Specify the variants explicitly because the default
catalog includes 480-pixel sides.

The eight scheduled iterations run at half width and height. For image
input, the vision graph encodes the reference at both resolutions. The
decode graph upsamples the video latents, adds seeded noise to both streams
and runs three joint refinement steps at output resolution before producing
NV12 video and stereo PCM. These steps change the sampled motion and framing.
The API still takes eight steps. Progress can stay at 99% during decode,
and cancelling a request can leave its decode graph running. Wait for
`completed` before retrieving the video.

## Licensing and contributions

Project code is licensed under the [Apache License 2.0](LICENSE). Contributions
require Developer Certificate of Origin sign-off per
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review per
[docs/design-review.md](docs/design-review.md). Unresolved recipe work is
tracked in [docs/TODO.txt](docs/TODO.txt).
