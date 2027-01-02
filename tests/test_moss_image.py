# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, adapter-merging, and CUDA-graph tests for the MOSS-Image recipe."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
import pytest
from safetensors.torch import save_file
import torch

from hyperflare_diffusion_recipes.components.adapter import (
    LoraPatch,
    load_adapter_patches,
    merge_split_qkv_lora_patches,
    parse_adapter_state_dict,
    resolve_base_views,
    resolve_recipe_key_normalizer,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.moss_image.model import (
    MOSSImageTransformer,
    MOSSQwen35TextEncoder,
    build_moss_sigma_tables,
    moss_image_sigmas,
)
from hyperflare_diffusion_recipes.recipes.moss_image.preparation import (
    _MOSSUncondHolder,
    declare_moss_image_weights,
)
from hyperflare_diffusion_recipes.recipes.moss_image.recipe import (
    DEFAULT_RESOLUTIONS,
    DEFAULT_STEPS,
    DEFAULT_UNCOND_SKIP_LAYERS,
    MOSS_IMAGE_BASE_REPOSITORY,
    MOSS_IMAGE_BASE_REVISION,
    MOSS_IMAGE_CHAT_TEMPLATE,
    MOSS_IMAGE_SFT_REPOSITORY,
    MOSS_IMAGE_SFT_REVISION,
    RECIPE,
    MOSSImageParameters,
    moss_image_text_buckets,
    normalize_moss_image_adapter_key,
    parse_uncond_skip_layers,
)

_CACHED_MOSS_SNAPSHOT = Path(
    "/opt/textllm/cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Image-SFT/snapshots"
    f"/{MOSS_IMAGE_SFT_REVISION}"
)


def _load_upstream_pipeline_module():
    path = _CACHED_MOSS_SNAPSHOT / "pipeline_moss_image.py"
    if not path.is_file():
        pytest.skip(f"cached MOSS-Image reference not found at {path}")
    spec = importlib.util.spec_from_file_location("upstream_pipeline_moss_image", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_moss_image_recipe_imports_offline():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes.moss_image import MOSSImageParameters, RECIPE\n"
        "assert RECIPE.name == 'moss_image'\n"
        "assert RECIPE.sampling_defaults is None\n"
        "assert RECIPE.page_tokens == 0\n"
        "assert len(RECIPE.checkpoints) == 2\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'flashinfer', 'b12x'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports: {sorted(loaded)}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_moss_image_resolution_and_parameter_validation():
    sft = resolve("moss-image-sft")
    base = resolve("moss-image-base")
    assert sft.checkpoint.repository == MOSS_IMAGE_SFT_REPOSITORY
    assert sft.checkpoint.revision == MOSS_IMAGE_SFT_REVISION
    assert base.checkpoint.repository == MOSS_IMAGE_BASE_REPOSITORY
    assert base.checkpoint.revision == MOSS_IMAGE_BASE_REVISION
    assert sft.recipe.name == base.recipe.name == "moss_image"
    assert isinstance(sft.recipe.parameters, MOSSImageParameters)
    assert sft.recipe.parameters.steps == DEFAULT_STEPS
    assert sft.recipe.parameters.uncond_skip_layers == DEFAULT_UNCOND_SKIP_LAYERS
    assert sft.recipe.parameters.resolutions.catalog == DEFAULT_RESOLUTIONS
    assert moss_image_text_buckets(512) == (128, 512)
    assert moss_image_text_buckets(128) == (128,)
    assert parse_uncond_skip_layers("22") == (22,)
    assert parse_uncond_skip_layers("24, 22") == (22, 24)
    assert parse_uncond_skip_layers("") == ()

    ctx = ParameterContext(recipe=RECIPE, checkpoint=sft.checkpoint)
    sft.recipe.parameters.validate(ctx)
    with pytest.raises(UsageError, match="steps"):
        MOSSImageParameters(steps=0).validate(ctx)
    with pytest.raises(UsageError, match="out of range"):
        MOSSImageParameters(uncond_skip_layers="42").validate(ctx)
    with pytest.raises(UsageError, match="duplicate"):
        MOSSImageParameters(uncond_skip_layers="22,22").validate(ctx)
    with pytest.raises(UsageError, match="non-negative integers"):
        MOSSImageParameters(uncond_skip_layers="abc").validate(ctx)
    with pytest.raises(UsageError, match="--max-text-tokens"):
        MOSSImageParameters(max_text_tokens=100).validate(ctx)

    # Check inline Jinja renders identically to MOSS-Image chat prompt format.
    from jinja2 import Template

    rendered = Template(MOSS_IMAGE_CHAT_TEMPLATE).render(
        messages=[{"role": "user", "content": "A cat"}],
        add_generation_prompt=True,
    )
    assert (
        rendered
        == "<|im_start|>user\nA cat<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )


def test_moss_image_scheduler_matches_upstream():
    upstream = _load_upstream_pipeline_module()
    ref_sched = upstream.MOSSImageScheduler(
        num_train_timesteps=1000, shift=5.0, training_shift=1.0
    )
    sigmas_table, timesteps_table = build_moss_sigma_tables(
        max_steps=64, shift=5.0, training_shift=1.0
    )

    for steps in (1, 4, 8, 28, 50, 64):
        ref_sched.set_timesteps(steps)
        sigmas, timesteps = moss_image_sigmas(steps, shift=5.0, training_shift=1.0)
        assert torch.allclose(sigmas, ref_sched.sigmas.float(), atol=0.0, rtol=0.0)
        assert torch.allclose(
            timesteps, ref_sched.timesteps.float(), atol=0.0, rtol=0.0
        )
        assert torch.allclose(
            sigmas_table[steps, : steps + 1], sigmas, atol=0.0, rtol=0.0
        )
        assert torch.allclose(
            timesteps_table[steps, :steps], timesteps, atol=0.0, rtol=0.0
        )


def test_moss_image_transformer_parity_padding_and_skip_layers():
    upstream = _load_upstream_pipeline_module()
    torch.manual_seed(7)
    cfg = dict(
        dim=128,
        ffn_dim=256,
        num_heads=4,
        num_layers=4,
        text_dim=64,
        freq_dim=32,
        latent_channels=16,
    )

    ref = upstream.MOSSImageTransformer(**cfg).eval()
    ours = MOSSImageTransformer(**cfg).eval()
    ours.load_split_qkv_state_dict(ref.state_dict(), strict=True)

    latents = torch.randn(1, 16, 4, 6, dtype=torch.float32)
    timestep = torch.tensor([717.0], dtype=torch.float32)
    true_len = 7
    bucket_len = 16
    context_valid = torch.randn(1, true_len, 64, dtype=torch.float32)
    context_padded = torch.cat(
        (context_valid, torch.full((1, bucket_len - true_len, 64), 1e3)), dim=1
    )
    mask = torch.zeros(1, bucket_len, dtype=torch.bool)
    mask[:, :true_len] = True

    hg, wg = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
    h_coords = hg.flatten().float() - 1.5
    w_coords = wg.flatten().float() - 2.5
    video = latents.flatten(2).transpose(1, 2)

    with torch.no_grad():
        for skip in ((), (2,)):
            ref_out = ref(
                latents,
                timestep,
                context_padded,
                encoder_attention_mask=mask,
                skip_layers=skip,
            ).sample
            ours_unpad = ours(latents, timestep, context_valid, skip_layers=skip)
            ours_packed = ours.forward_packed(
                video,
                timestep,
                context_padded,
                h_coords,
                w_coords,
                text_length=torch.tensor([true_len], dtype=torch.int32),
                skip_layers=frozenset(skip),
            )
            ours_packed = ours_packed.transpose(1, 2).reshape(1, 16, 4, 6)
            assert (ours_unpad - ref_out).abs().max().item() < 1e-5
            assert (ours_packed - ref_out).abs().max().item() < 1e-5


def test_moss_adapter_key_normalizer_and_split_qkv_merge(tmp_path: Path):
    assert (
        normalize_moss_image_adapter_key("diffusion_model.layers.3.proj.qkv")
        == "dit.layers.3.proj.qkv"
    )
    assert (
        normalize_moss_image_adapter_key("lora_unet_layers_12_proj_ffn_up_gate")
        == "dit.layers.12.proj.ffn_up_gate"
    )
    assert (
        normalize_moss_image_adapter_key("lora_unet_layers_0_proj_k")
        == "dit.layers.0.proj.k"
    )
    assert (
        normalize_moss_image_adapter_key("diffusion_model.shared_block_modulation")
        == "dit.shared_block_modulation"
    )
    assert (
        normalize_moss_image_adapter_key("diffusion_model.time_embedding.2")
        == "dit.time_embedding.2"
    )
    assert (
        normalize_moss_image_adapter_key("diffusion_model.video_head_modulation")
        == "dit.video_head_modulation"
    )
    assert (
        resolve_recipe_key_normalizer({"recipe": "moss_image"}, "")
        is normalize_moss_image_adapter_key
    )

    dim = 32
    base_allocs = [
        {"index": 0, "name": "device-0", "address": 0x800_0000_0000, "nbytes": 1 << 20}
    ]
    base_views = [
        {
            "name": "dit.layers[0].proj.qkv.weight",
            "dtype": "bfloat16",
            "shape": [3 * dim, dim],
            "stride": [dim, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 0,
            "nbytes": 3 * dim * dim * 2,
            "storage_class": "weights",
            "packing": None,
        },
        {
            "name": "dit.layers[1].proj.qkv.weight",
            "dtype": "bfloat16",
            "shape": [3 * dim, dim],
            "stride": [dim, 1],
            "allocation_name": "device-0",
            "memory": "device",
            "offset": 65536,
            "nbytes": 3 * dim * dim * 2,
            "storage_class": "weights",
            "packing": None,
        },
    ]

    torch.manual_seed(11)
    aq, bq = torch.randn(4, dim), torch.randn(dim, 4)
    ak, bk = torch.randn(6, dim), torch.randn(dim, 6)
    av, bv = torch.randn(8, dim), torch.randn(dim, 8)
    aq1, bq1 = torch.randn(4, dim), torch.randn(dim, 4)
    av1, bv1 = torch.randn(4, dim), torch.randn(dim, 4)

    # Full split q/k/v with Kohya keys + per-module alpha, plus partial q/v subset with lora_A/lora_B + ss_network_alpha.
    st_path = tmp_path / "split_moss.safetensors"
    save_file(
        {
            "lora_unet_layers_0_proj_q.lora_down.weight": aq,
            "lora_unet_layers_0_proj_q.lora_up.weight": bq,
            "lora_unet_layers_0_proj_q.alpha": torch.tensor(8.0),
            "lora_unet_layers_0_proj_k.lora_down.weight": ak,
            "lora_unet_layers_0_proj_k.lora_up.weight": bk,
            "lora_unet_layers_0_proj_k.alpha": torch.tensor(3.0),
            "lora_unet_layers_0_proj_v.lora_down.weight": av,
            "lora_unet_layers_0_proj_v.lora_up.weight": bv,
            "lora_unet_layers_0_proj_v.alpha": torch.tensor(4.0),
            "diffusion_model.layers.1.proj.q.lora_A.weight": aq1,
            "diffusion_model.layers.1.proj.q.lora_B.weight": bq1,
            "diffusion_model.layers.1.proj.v.lora_A.weight": av1,
            "diffusion_model.layers.1.proj.v.lora_B.weight": bv1,
        },
        str(st_path),
        metadata={"ss_network_alpha": "2.0"},
    )
    patches = load_adapter_patches(st_path)
    matched = resolve_base_views(
        patches,
        base_views,
        base_allocs,
        key_normalizer=normalize_moss_image_adapter_key,
    )
    assert [m.view["name"] for m in matched] == [
        "dit.layers[0].proj.qkv.weight",
        "dit.layers[1].proj.qkv.weight",
    ]
    p0 = matched[0].patch
    assert isinstance(p0, LoraPatch) and p0.alpha_scale == 1.0
    got0 = p0.lora_b @ p0.lora_a
    exp0 = torch.cat(
        ((8.0 / 4.0) * (bq @ aq), (3.0 / 6.0) * (bk @ ak), (4.0 / 8.0) * (bv @ av)),
        dim=0,
    )
    assert (got0 - exp0).abs().max().item() < 1e-5

    p1 = matched[1].patch
    assert isinstance(p1, LoraPatch) and p1.alpha_scale == 1.0
    got1 = p1.lora_b @ p1.lora_a
    exp1 = torch.cat(
        ((2.0 / 4.0) * (bq1 @ aq1), torch.zeros(dim, dim), (2.0 / 4.0) * (bv1 @ av1)),
        dim=0,
    )
    assert (got1 - exp1).abs().max().item() < 1e-5

    # Reject conflicting fused + split patches.
    conflict = parse_adapter_state_dict(
        {
            "diffusion_model.layers.0.proj.qkv.lora_A.weight": torch.zeros(4, dim),
            "diffusion_model.layers.0.proj.qkv.lora_B.weight": torch.zeros(3 * dim, 4),
            "diffusion_model.layers.0.proj.q.lora_A.weight": torch.zeros(4, dim),
            "diffusion_model.layers.0.proj.q.lora_B.weight": torch.zeros(dim, 4),
        }
    )
    with pytest.raises(UsageError, match="both fused"):
        merge_split_qkv_lora_patches(
            conflict, base_views, key_normalizer=normalize_moss_image_adapter_key
        )

    # Reject non-LoRA split patch.
    split_lokr = parse_adapter_state_dict(
        {
            "diffusion_model.layers.0.proj.q.lokr_w1": torch.zeros(4, 4),
            "diffusion_model.layers.0.proj.q.lokr_w2": torch.zeros(8, 8),
        }
    )
    with pytest.raises(UsageError, match="non-LoRA"):
        merge_split_qkv_lora_patches(
            split_lokr, base_views, key_normalizer=normalize_moss_image_adapter_key
        )

    # Fused LoKR passes through untouched and resolves directly.
    fused_lokr = parse_adapter_state_dict(
        {
            "diffusion_model.layers.0.proj.qkv.lokr_w1": torch.randn(4, 4),
            "diffusion_model.layers.0.proj.qkv.lokr_w2": torch.randn(
                3 * dim // 4, dim // 4
            ),
            "diffusion_model.layers.0.proj.qkv.alpha": torch.tensor(9999220736.0),
        }
    )
    matched_lokr = resolve_base_views(
        fused_lokr,
        base_views,
        base_allocs,
        key_normalizer=normalize_moss_image_adapter_key,
    )
    assert len(matched_lokr) == 1
    assert matched_lokr[0].view["name"] == "dit.layers[0].proj.qkv.weight"
    assert matched_lokr[0].patch.alpha_scale == 1.0


def test_declare_moss_image_weights_covers_all_active_tensors():
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    te_cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    te = Qwen3_5TextModel(te_cfg)
    dit = MOSSImageTransformer(
        dim=64,
        ffn_dim=128,
        num_heads=2,
        num_layers=2,
        text_dim=64,
        freq_dim=32,
        latent_channels=16,
    )
    vae = AutoencoderKLFlux2(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(16,),
        decoder_block_out_channels=(16,),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        patch_size=(2, 2),
    )
    vae.encoder = None
    vae.quant_conv = None
    uncond = _MOSSUncondHolder(
        torch.zeros(1, 4, 64), torch.zeros(2, 2), torch.zeros(2, 1)
    )
    decl = declare_moss_image_weights(te, dit, vae, uncond)
    assert set(decl.roots.keys()) == {"text_encoder", "dit", "vae", "uncond"}
    covered_prefixes = {path for path, _ in decl.components}
    for root_name, root_mod in decl.roots.items():
        for pname, _ in root_mod.named_parameters():
            full = f"{root_name}.{pname}"
            top = f"{root_name}.{pname.split('.', 1)[0]}"
            assert (
                root_name in covered_prefixes
                or top in covered_prefixes
                or any(
                    full.startswith(f"{root_name}.{lf}.") for lf in decl.layer_fields
                )
            ), f"parameter {full!r} is not covered by declare_moss_image_weights"


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for graph capture test"
)
def test_moss_qwen35_text_encoder_cuda_graph_and_padding_invariance():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    te = Qwen3_5TextModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    enc = (
        MOSSQwen35TextEncoder(te, max_text_tokens=128, pad_token_id=5).to("cuda").eval()
    )

    ids = torch.randint(10, 1000, (1, 128), device="cuda", dtype=torch.long)
    len_buf = torch.tensor([12], device="cuda", dtype=torch.int32)

    stream = torch.cuda.Stream()
    with torch.no_grad():
        with torch.cuda.stream(stream):
            _ = enc(ids, text_length=len_buf)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = enc(ids, text_length=len_buf)
        stream.synchronize()

        for length in (12, 27, 73):
            len_buf.fill_(length)
            graph.replay()
            stream.synchronize()
            ref = te(input_ids=ids[:, :length], use_cache=False).last_hidden_state
            cos = torch.nn.functional.cosine_similarity(
                out[:, :length].float().flatten(),
                ref.float().flatten(),
                dim=0,
            ).item()
            assert cos > 0.9999, f"length={length} cosine={cos}"
            assert out[:, length:].abs().max().item() == 0.0
