# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPU integration test: CoreStorage export -> `flare inspect` -> `flare run` -> HTTP `/v1/images/generations`."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest
import torch

from tests._paths import find_flare_bin

FLARE_BIN = find_flare_bin()

_EXPORT_HELPER = r'''
import copy
import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import Qwen3Config, Qwen3Model, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import (
    PreparationConfig as MiniMaxPreparationConfig,
    prepare_from_modules as prepare_minimax_from_modules,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.model import (
    MiniMaxH3ImageDecoder,
    MiniMaxH3ImageDenoiser,
    MiniMaxH3ImageTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    MiniMaxH3ImageParameters,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.bootstrap import (
    PreparationConfig as ZImagePreparationConfig,
    prepare_from_modules as prepare_z_image_from_modules,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import ZImageTurboParameters


def build_tokenizer(tok_dir: Path, *, jinja: bool) -> Tokenizer:
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "<|im_end|>": 2,
        "a": 3,
        "red": 4,
        "fox": 5,
        "jumps": 6,
        "over": 7,
        "snow": 8,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {"eos_token": "<|im_end|>", "clean_up_tokenization_spaces": True}
    if jinja:
        cfg["chat_template"] = "{%- for m in messages -%}{{ m['content'] }}{%- mark -%}{%- endfor -%}"
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return tok


def compute_eager_reference(
    *,
    encode_mod,
    denoise_mod,
    decode_mod,
    token_ids: list[int],
    max_text_tokens: int,
    bucket_len: int,
    patch_tokens: int,
    patch_dim: int,
    width: int,
    height: int,
    steps: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> np.ndarray:
    with torch.no_grad():
        ids = torch.zeros((1, bucket_len), dtype=torch.long, device=device)
        ids[0, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long, device=device)
        encoded = encode_mod(ids).to(dtype=dtype)
        if bucket_len < max_text_tokens:
            pad = torch.zeros((1, max_text_tokens - bucket_len, encoded.shape[-1]), dtype=dtype, device=device)
            prompt_embeds = torch.cat((encoded, pad), dim=1)
        else:
            prompt_embeds = encoded
        text_length = torch.tensor([len(token_ids)], dtype=torch.int32, device=device)
        img_w = torch.tensor([width], dtype=torch.int32, device=device)
        img_h = torch.tensor([height], dtype=torch.int32, device=device)

        latents = philox_normal((1, patch_tokens, patch_dim), seed=seed, dtype=torch.float32, device=device)
        for step_idx in range(steps):
            latents = denoise_mod(
                latents,
                prompt_embeds,
                torch.tensor([step_idx], dtype=torch.int32, device=device),
                text_length=text_length,
                image_width=img_w,
                image_height=img_h,
            )
        rgb = decode_mod(latents)
        if rgb.ndim == 4:
            rgb = rgb.squeeze(0)
        return rgb.cpu().numpy()


def main() -> None:
    variant = sys.argv[1]
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_text = "a red fox"

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    tok_dir = out_dir / "tokenizer"
    tok = build_tokenizer(tok_dir, jinja=(variant == "z_image_turbo"))
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False).ids

    torch.manual_seed(17 if variant == "z_image_turbo" else 29)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    core_dir = out_dir / "core"
    cache_dir = out_dir / "core_cache"
    staging_dir = out_dir / "staging"

    if variant == "z_image_turbo":
        text_encoder = Qwen3Model(
            Qwen3Config(
                vocab_size=64,
                hidden_size=24,
                intermediate_size=48,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=6,
            )
        ).eval()
        transformer = ZImageTransformer2DModel(
            all_patch_size=(2,),
            all_f_patch_size=(1,),
            in_channels=4,
            dim=32,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=2,
            n_kv_heads=2,
            cap_feat_dim=24,
            axes_dims=[4, 6, 6],
            axes_lens=[128, 32, 32],
        ).eval()
        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            block_out_channels=(8, 8),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=4,
            scaling_factor=0.3611,
            shift_factor=0.1159,
            use_quant_conv=False,
            use_post_quant_conv=False,
        ).eval()

        text_encoder.to(dtype=dtype)
        transformer.to(dtype=dtype)
        vae.to(dtype=dtype)
        ref_text_encoder = copy.deepcopy(text_encoder)
        ref_transformer = copy.deepcopy(transformer)
        ref_vae = copy.deepcopy(vae)

        params = ZImageTurboParameters(
            max_concurrency=4,
            max_denoise_batch=4,
            max_concurrency_limit=4,
            prefill_chunk=64,
            resolutions=DiffusionResolutionsParameters(
                catalog="64x32,32x64", spatial_multiple=16, min_side=16, max_side=256
            ),
            steps=4,
            max_text_tokens=64,
        )
        config = ZImagePreparationConfig(parameters=params, context=64, device=0, dtype=dtype, retain_graphs=True)

        with ModuleImages() as images, export_options(cache_dir):
            torch.cuda.set_device(0)
            storage = CoreStorage(world=1)
            with storage:
                prepared = prepare_z_image_from_modules(
                    text_encoder=text_encoder,
                    transformer=transformer,
                    vae=vae,
                    tokenizer_dir=tok_dir,
                    config=config,
                    core_storage=storage,
                    text_buckets=(32, 64),
                    vae_spatial_compression=2,
                )
            with prepared:
                assert {
                    (sig.batch_capacity, sig.token_capacity)
                    for sig in prepared.signatures.values() if sig.kind == "diffusion_denoise"
                } == {(1, 128), (2, 128), (4, 128)}
                export_core(
                    prepared, images, storage, core_dir,
                    options={}, publisher=pub, staging=staging_dir,
                )

        # Compute eager reference on CUDA after ModuleImages/export finishes so CUPTI captures every cubin.
        ref_encode = ZImageTurboTextEncoder(ref_text_encoder).to(device=device).eval()
        ref_denoise = ZImageTurboDenoiser(
            ref_transformer, width=64, height=32, text_seq_len=64,
            resolutions=((64, 32), (32, 64)), num_steps=4, shift=3.0, vae_spatial_compression=2,
        ).to(device=device).eval()
        ref_decode = ZImageTurboDecoder(ref_vae, width=64, height=32, vae_spatial_compression=2, squeeze_batch=True).to(device=device).eval()
        for seed in range(777, 781):
            ref_rgb = compute_eager_reference(
                encode_mod=ref_encode, denoise_mod=ref_denoise, decode_mod=ref_decode,
                token_ids=prompt_ids, max_text_tokens=64, bucket_len=32,
                patch_tokens=128, patch_dim=16, width=64, height=32, steps=4, seed=seed,
                dtype=dtype, device=device,
            )
            np.save(out_dir / f"ref_{seed}.npy", ref_rgb)
        meta = {
            "core_dir": str(core_dir),
            "publisher_json": str(pub_file),
            "fingerprint": fingerprint,
            "size": "64x32",
            "resolutions": ["64x32", "32x64"],
            "steps": 4,
            "prompt": prompt_text,
        }
    else:
        text_encoder = Qwen3VLForConditionalGeneration(
            Qwen3VLConfig(
                text_config={
                    "vocab_size": 64,
                    "hidden_size": 24,
                    "intermediate_size": 48,
                    "num_hidden_layers": 5,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 6,
                    "rope_scaling": {"mrope_interleaved": True, "mrope_section": [1, 1, 1], "rope_type": "default"},
                },
                vision_config={
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "out_hidden_size": 24,
                    "deepstack_visual_indexes": [0],
                },
            )
        ).eval()
        transformer = MiniMaxH3ImageTransformer2DModel(
            num_attention_heads=4,
            attention_head_dim=16,
            hidden_size=32,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=64,
            in_channels=4,
            patch_size=(1, 2, 2),
            text_dim=24,
            freq_dim=16,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=2,
            num_pdd_heads=FIXED_PDD_STEPS,
        ).eval()
        vae = AutoencoderKLMiniMaxH3Image(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(8, 8),
            layers_per_block=1,
            spatial_downsample_factors=(2, 2),
            temporal_downsample_factors=(1, 1),
            norm_num_groups=4,
            decoder_num_layers=1,
            decoder_num_attention_heads=2,
            decoder_attention_head_dim=16,
            decoder_num_register_tokens=2,
            decoder_ffn_mult=2,
            latents_mean=[0.1, -0.2, 0.3, -0.4],
            latents_std=[1.1, 0.9, 1.2, 0.8],
        ).eval()

        text_encoder.to(dtype=dtype)
        # Keep MiniMax FP32 modules in float32 while block stack runs in BF16.
        transformer.to(dtype=dtype)
        for mod_name in ("proj_in", "time_embedder", "pdd_proj_out", "rope"):
            getattr(transformer, mod_name).to(dtype=torch.float32)
        vae.to(dtype=dtype)
        ref_text_encoder = copy.deepcopy(text_encoder)
        ref_transformer = copy.deepcopy(transformer)
        ref_vae = copy.deepcopy(vae)

        params = MiniMaxH3ImageParameters(
            max_concurrency=2,
            max_concurrency_limit=4,
            prefill_chunk=64,
            resolutions=DiffusionResolutionsParameters(
                catalog="64x32,32x64", spatial_multiple=32, min_side=32, max_side=256
            ),
            max_text_tokens=64,
        )
        config = MiniMaxPreparationConfig(
            parameters=params, context=64, device=0, dtype=dtype,
            text_encoder_layer=3, retain_graphs=True,
        )

        with ModuleImages() as images, export_options(cache_dir):
            torch.cuda.set_device(0)
            storage = CoreStorage(world=1)
            with storage:
                prepared = prepare_minimax_from_modules(
                    text_encoder=text_encoder,
                    transformer=transformer,
                    vae=vae,
                    tokenizer_dir=tok_dir,
                    config=config,
                    core_storage=storage,
                    text_buckets=(32, 64),
                )
            with prepared:
                export_core(
                    prepared, images, storage, core_dir,
                    options={}, publisher=pub, staging=staging_dir,
                )

        ref_encode = MiniMaxH3ImageTextEncoder(ref_text_encoder, output_layer=3).to(device=device).eval()
        ref_denoise = MiniMaxH3ImageDenoiser(
            ref_transformer, width=64, height=32, text_seq_len=64,
            resolutions=((64, 32), (32, 64)), spatial_compression_ratio=4,
        ).to(device=device).eval()
        ref_decode = MiniMaxH3ImageDecoder(ref_vae, width=64, height=32, squeeze_batch=True).to(device=device).eval()
        for seed in (777, 778):
            ref_rgb = compute_eager_reference(
                encode_mod=ref_encode, denoise_mod=ref_denoise, decode_mod=ref_decode,
                token_ids=prompt_ids, max_text_tokens=64, bucket_len=32,
                patch_tokens=32, patch_dim=16, width=64, height=32, steps=FIXED_PDD_STEPS, seed=seed,
                dtype=dtype, device=device,
            )
            np.save(out_dir / f"ref_{seed}.npy", ref_rgb)
        meta = {
            "core_dir": str(core_dir),
            "publisher_json": str(pub_file),
            "fingerprint": fingerprint,
            "size": "64x32",
            "resolutions": ["64x32", "32x64"],
            "steps": FIXED_PDD_STEPS,
            "prompt": prompt_text,
        }

    (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_request(url: str, payload: dict | None = None, *, timeout: float = 30.0) -> tuple[int, dict[str, str], bytes]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _wait_for_server(base_url: str, proc: subprocess.Popen, *, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise AssertionError(
                f"flare run exited prematurely with code {proc.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
        try:
            status, _, body = _http_request(f"{base_url}/v1/models", timeout=2.0)
            if status == 200:
                return json.loads(body.decode("utf-8"))
            last_err = f"HTTP {status}: {body.decode('utf-8', errors='replace')}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.25)
    raise AssertionError(f"flare run did not become ready within {timeout}s; last error: {last_err}")


def _decode_b64_image(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _parse_sse(raw: bytes) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    text = raw.decode("utf-8")
    for block in text.split("\n\n"):
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.skipif(FLARE_BIN is None, reason="flare binary required (set FLARE_BIN or install on PATH)")
@pytest.mark.parametrize("variant", ["minimax_h3_image", "z_image_turbo"])
def test_e2e_export_inspect_and_serve_images(variant: str, tmp_path: Path):
    helper_path = tmp_path / "export_helper.py"
    helper_path.write_text(_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / variant

    export_proc = subprocess.run(
        [sys.executable, str(helper_path), variant, str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ),
    )
    assert export_proc.returncode == 0, (
        f"export helper failed for {variant} (exit {export_proc.returncode})\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
    )

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]
    size = meta["size"]
    steps = meta["steps"]
    prompt = meta["prompt"]
    ref_777 = np.load(work_dir / "ref_777.npy")

    # 1. Verify `flare inspect --json --all` on the exported core.
    inspect_proc = subprocess.run(
        [
            str(FLARE_BIN),
            "inspect",
            "--json",
            "--all",
            "--publisher-keys",
            str(pub_file),
            "--trust-store",
            str(trust_file),
            str(core_dir),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert inspect_proc.returncode == 0, f"flare inspect failed:\n{inspect_proc.stdout}\n{inspect_proc.stderr}"
    inspect_json = json.loads(inspect_proc.stdout)
    assert isinstance(inspect_json, dict) and inspect_json

    # 2. Launch native `flare run` and test HTTP `/v1/models` + `/v1/images/generations`.
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    server_proc = subprocess.Popen(
        [
            str(FLARE_BIN),
            "run",
            str(core_dir),
            "--gpus",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-advertise",
            "--publisher-keys",
            str(pub_file),
            "--trust-store",
            str(trust_file),
            "--dangerously-accept-publisher",
            "local-development",
            "--dangerously-approve-key",
            fingerprint,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ),
    )

    try:
        models_payload = _wait_for_server(base_url, server_proc, timeout=60.0)
        assert models_payload["data"], f"empty /v1/models payload: {models_payload}"
        flare_meta = models_payload["data"][0]["flare"]
        assert flare_meta["input_modalities"] == ["text"]
        assert flare_meta["output_modalities"] == ["image"]
        assert flare_meta["resolutions"] == meta["resolutions"]
        assert flare_meta["default_resolution"] == meta["resolutions"][0]
        assert flare_meta["steps"]["default"] == steps
        assert "negative_prompt" not in flare_meta
        assert "core_parameters" in flare_meta

        # Non-streaming PNG: bit-exact RGB comparison against eager PyTorch reference.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"PNG request failed ({status}): {body.decode('utf-8', errors='replace')}"
        png_resp = json.loads(body.decode("utf-8"))
        assert png_resp["output_format"] == "png"
        assert png_resp["size"] == size
        served_png = _decode_b64_image(png_resp["data"][0]["b64_json"])
        assert served_png.shape == ref_777.shape
        png_max_diff = int(np.abs(served_png.astype(np.int16) - ref_777.astype(np.int16)).max())
        assert png_max_diff == 0, f"{variant} PNG max pixel diff vs eager PyTorch: {png_max_diff}"

        # Non-streaming lossless WebP: bit-exact RGB comparison against eager PyTorch reference.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "webp",
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"WebP request failed ({status}): {body.decode('utf-8', errors='replace')}"
        webp_resp = json.loads(body.decode("utf-8"))
        assert webp_resp["output_format"] == "webp"
        served_webp = _decode_b64_image(webp_resp["data"][0]["b64_json"])
        assert np.array_equal(served_webp, ref_777)

        # Non-streaming JPEG: valid decodable image close to eager reference.
        status, _, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "jpeg",
                "output_compression": 95,
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"JPEG request failed ({status}): {body.decode('utf-8', errors='replace')}"
        jpg_resp = json.loads(body.decode("utf-8"))
        assert jpg_resp["output_format"] == "jpeg"
        served_jpg = _decode_b64_image(jpg_resp["data"][0]["b64_json"])
        assert served_jpg.shape == ref_777.shape
        jpg_max_diff = int(np.abs(served_jpg.astype(np.int16) - ref_777.astype(np.int16)).max())
        assert jpg_max_diff < 25, f"JPEG max diff unexpectedly high: {jpg_max_diff}"

        # Streaming SSE: ordered `image_generation.progress` (1..steps) then `image_generation.completed`.
        status, headers, body = _http_request(
            f"{base_url}/v1/images/generations",
            {
                "prompt": prompt,
                "size": size,
                "output_format": "png",
                "stream": True,
                "seed": 777,
                "num_inference_steps": steps,
            },
        )
        assert status == 200, f"SSE request failed ({status}): {body.decode('utf-8', errors='replace')}"
        assert "text/event-stream" in headers.get("content-type", "").lower()
        events = _parse_sse(body)
        assert len(events) == steps + 1, f"expected {steps} progress + 1 completed, got {events}"
        for step in range(1, steps + 1):
            ev_name, ev_data = events[step - 1]
            assert ev_name == "image_generation.progress"
            assert ev_data["type"] == "image_generation.progress"
            assert ev_data["index"] == 0
            assert ev_data["step"] == step
            assert ev_data["total_steps"] == steps
        comp_name, comp_data = events[-1]
        assert comp_name == "image_generation.completed"
        assert comp_data["type"] == "image_generation.completed"
        assert comp_data["index"] == 0
        assert comp_data["size"] == size
        assert comp_data["output_format"] == "png"
        served_sse_png = _decode_b64_image(comp_data["b64_json"])
        assert np.array_equal(served_sse_png, ref_777)

        # Each image must match its individual seed in request order, regardless of scheduling.
        for count in ((2, 4) if variant == "z_image_turbo" else (2,)):
            status, _, body = _http_request(
                f"{base_url}/v1/images/generations",
                {
                    "prompt": prompt,
                    "size": size,
                    "output_format": "png",
                    "n": count,
                    "seed": 777,
                    "num_inference_steps": steps,
                },
            )
            assert status == 200, f"n={count} request failed ({status}): {body.decode('utf-8', errors='replace')}"
            images = json.loads(body)["data"]
            assert len(images) == count
            for i, image in enumerate(images):
                expected = np.load(work_dir / f"ref_{777 + i}.npy")
                assert np.array_equal(_decode_b64_image(image["b64_json"]), expected)
    finally:
        if server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)
        stdout, stderr = server_proc.communicate(timeout=20)

    assert server_proc.returncode == 0, (
        f"flare run did not exit cleanly on SIGTERM (code {server_proc.returncode})\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    )
