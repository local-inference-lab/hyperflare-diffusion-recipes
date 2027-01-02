# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, adapter-merging, and CUDA-graph tests for the MOSS-Image recipe."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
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
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
)
from hyperflare_diffusion_recipes.components.qwen_vision import (
    PreparedQwenVisionGeneration,
    QwenVisionInputs,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.moss_image.model import (
    MOSSImageDenoiser,
    MOSSImageTransformer,
    MOSSImageVisionEncoder,
    MOSSImageVisionState,
    MOSSQwen35TextEncoder,
    _attention,
    _rotate,
    build_moss_sigma_tables,
    moss_image_sigmas,
)
from hyperflare_diffusion_recipes.recipes.moss_image.preparation import (
    _MOSSEditEncodeForward,
    _MOSSExecutionBuffers,
    _MOSSUncondHolder,
    declare_moss_image_weights,
)
from hyperflare_diffusion_recipes.recipes.moss_image.recipe import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_RESOLUTIONS,
    DEFAULT_STEPS,
    DEFAULT_UNCOND_SKIP_LAYERS,
    MAX_INPUT_TOKENS,
    MAX_TEXT_TOKENS,
    MOSS_IMAGE_BASE_REPOSITORY,
    MOSS_IMAGE_BASE_REVISION,
    MOSS_IMAGE_CHAT_TEMPLATE,
    MOSS_IMAGE_SFT_REPOSITORY,
    MOSS_IMAGE_SFT_REVISION,
    QWEN35_IMAGE_TOKEN_ID,
    QWEN35_VISION_END_TOKEN_ID,
    QWEN35_VISION_START_TOKEN_ID,
    RECIPE,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_PIXEL_WIDTH,
    _MOSS_IMAGE_VAE_ENCODER_FP32_BYTES,
    MOSSImageParameters,
    moss_image_edit_text_buckets,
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
    rendered_edit = Template(MOSS_IMAGE_CHAT_TEMPLATE).render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Change the sky to sunset"},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert (
        rendered_edit
        == "<|im_start|>user\n<|image_pad|>Change the sky to sunset<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )

    # Unified edit defaults vs `--language-model-only` T2I-only planning.
    unified_params = MOSSImageParameters(
        vision=VisionParameters(separable_encoder=True)
    )
    t2i_params = MOSSImageParameters(
        vision=VisionParameters(separable_encoder=True, language_model_only=True)
    )
    assert unified_params.enable_edits is True
    assert t2i_params.enable_edits is False
    assert RECIPE.max_images == VISION_MAX_IMAGES == 1
    assert RECIPE.context == MAX_INPUT_TOKENS == 1152
    assert unified_params.adjust_context(0, ctx) == MAX_INPUT_TOKENS
    assert t2i_params.adjust_context(0, ctx) == MAX_TEXT_TOKENS
    assert moss_image_edit_text_buckets(512) == (128, 512, 1152)
    assert moss_image_edit_text_buckets(128) == (128, 768)
    base_w = sft.checkpoint.device_bytes
    assert unified_params.adjust_weights_bytes(base_w, ctx) == base_w
    assert (
        t2i_params.adjust_weights_bytes(base_w, ctx)
        == base_w - _MOSS_IMAGE_VAE_ENCODER_FP32_BYTES
    )
    u_costs = unified_params.adjust_rank_costs(RECIPE.ranks[1], ctx)
    t_costs = t2i_params.adjust_rank_costs(RECIPE.ranks[1], ctx)
    assert u_costs.vision_bytes > 0
    assert t_costs.vision_bytes == 0
    assert u_costs.state_row_bytes > t_costs.state_row_bytes
    assert u_costs.graph_bytes > t_costs.graph_bytes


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

    # Suffix-less `.lora_A` / `.lora_B` keys (matching `moss_image_edit_lora_rank_64_bf16`).
    suffixless = parse_adapter_state_dict(
        {
            "layers.0.proj.q.lora_A": aq,
            "layers.0.proj.q.lora_B": bq,
            "layers.0.proj.k.lora_A": ak,
            "layers.0.proj.k.lora_B": bk,
            "layers.0.proj.v.lora_A": av,
            "layers.0.proj.v.lora_B": bv,
        }
    )
    matched_edit = resolve_base_views(
        suffixless,
        base_views,
        base_allocs,
        key_normalizer=normalize_moss_image_adapter_key,
    )
    assert [m.view["name"] for m in matched_edit] == ["dit.layers[0].proj.qkv.weight"]
    pe = matched_edit[0].patch
    assert isinstance(pe, LoraPatch) and pe.alpha_scale == 1.0
    assert torch.allclose(
        pe.lora_b @ pe.lora_a,
        torch.cat((bq @ aq, bk @ ak, bv @ av), dim=0),
        atol=1e-5,
    )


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

    # Also verify unified edit mode covers vae.encoder and vae.quant_conv.
    vae_edit = AutoencoderKLFlux2(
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
    decl_edit = declare_moss_image_weights(
        te, dit, vae_edit, uncond, include_vae_encoder=True
    )
    edit_covered = {path for path, _ in decl_edit.components}
    assert "vae.encoder" in edit_covered
    assert "vae.quant_conv" in edit_covered
    for pname, _ in vae_edit.named_parameters():
        full = f"vae.{pname}"
        top = f"vae.{pname.split('.', 1)[0]}"
        assert top in edit_covered, (
            f"parameter {full!r} is not covered by include_vae_encoder=True"
        )


def test_moss_compact_input_ids_strips_vision_tokens():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    te_cfg = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        layer_types=["full_attention"],
    )
    te = Qwen3_5TextModel(te_cfg)
    enc = MOSSQwen35TextEncoder(te, max_text_tokens=16, pad_token_id=7)

    raw_ids = torch.tensor(
        [
            10,
            QWEN35_VISION_START_TOKEN_ID,
            QWEN35_IMAGE_TOKEN_ID,
            QWEN35_IMAGE_TOKEN_ID,
            QWEN35_VISION_END_TOKEN_ID,
            20,
            99,
            30,
            0,
            0,
        ],
        dtype=torch.long,
    )
    raw_vis = torch.tensor([-1, -1, 0, 1, -1, -1, 2, -1, -1, -1], dtype=torch.int32)
    clean_ids, clean_len = enc.compact_input_ids(
        raw_ids, torch.tensor([8], dtype=torch.int32), raw_vis, max_text_tokens=8
    )
    assert int(clean_len.item()) == 3
    assert clean_ids[0, :3].tolist() == [10, 20, 30]
    assert clean_ids[0, 3:].tolist() == [7, 7, 7, 7, 7]


def test_moss_ref_kv_matches_comfyui_contract_and_t2i_invariance():
    """Verify `ref-prefix-only-t0` reference-latent attention matches ComfyUI and preserves T2I."""
    torch.manual_seed(19)
    cfg = dict(
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=4,
        text_dim=32,
        freq_dim=32,
        latent_channels=16,
    )
    model = MOSSImageTransformer(**cfg).eval()

    img_h, img_w = 3, 4
    n_img = img_h * img_w
    true_len = 5
    bucket_len = 12
    ref_gh, ref_gw = 2, 3
    n_ref = ref_gh * ref_gw
    max_ref_tokens = 10

    hg, wg = torch.meshgrid(torch.arange(img_h), torch.arange(img_w), indexing="ij")
    h_coords = hg.flatten().float() - (img_h - 1) / 2.0
    w_coords = wg.flatten().float() - (img_w - 1) / 2.0
    video = torch.randn(1, n_img, 16, dtype=torch.float32)
    timestep = torch.tensor([512.0], dtype=torch.float32)
    context_valid = torch.randn(1, true_len, 32, dtype=torch.float32)
    context_padded = torch.cat(
        (context_valid, torch.full((1, bucket_len - true_len, 32), 1e3)), dim=1
    )

    ref_valid_toks = torch.randn(1, n_ref, 16, dtype=torch.float32)
    ref_padded = torch.cat(
        (ref_valid_toks, torch.full((1, max_ref_tokens - n_ref, 16), 1e3)), dim=1
    )
    ref_grid = torch.tensor([ref_gh, ref_gw], dtype=torch.int32)

    def _comfy_reference(skip_layers: frozenset[int]) -> torch.Tensor:
        rhg, rwg = torch.meshgrid(
            torch.arange(ref_gh), torch.arange(ref_gw), indexing="ij"
        )
        rh = rhg.flatten().float() - (ref_gh - 1) / 2.0
        rw = rwg.flatten().float() - (ref_gw - 1) / 2.0
        pe_ref = model.rope.forward_ref_coords(rh, rw)
        ref_mod, _ = model._compute_modulations(torch.zeros_like(timestep), batch=1)
        x_ref = model.video_embedder(ref_valid_toks)
        ref_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in model.layers:
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = ref_mod.unbind(1)
            y = layer.norm1(x_ref) * (1 + scale_a[:, None]) + shift_a[:, None]
            q, k, v = layer.proj["qkv"](y).chunk(3, -1)
            q = layer.q_norm(q.unflatten(-1, (layer.heads, -1))).flatten(2)
            k = layer.k_norm(k.unflatten(-1, (layer.heads, -1))).flatten(2)
            ref_kv.append((k, v))
            x_ref = (
                x_ref
                + layer.proj["o"](_attention(q, k, v, pe_ref, layer.heads))
                * gate_a[:, None]
            )
            y = layer.norm2(x_ref) * (1 + scale_f[:, None]) + shift_f[:, None]
            h_f, g_f = layer.proj["ffn_up_gate"](y).chunk(2, -1)
            x_ref = (
                x_ref
                + layer.proj["ffn_down"](
                    (4.0 * torch.tanh(g_f / 4.0) * torch.sigmoid(g_f))
                    * (25.0 * torch.tanh(h_f / 25.0))
                )
                * gate_f[:, None]
            )

        mod, head = model._compute_modulations(timestep, batch=1)
        vid_e = model.video_embedder(video)
        pe_main = model.rope.forward_coords(
            h_coords,
            w_coords,
            true_len,
            torch.tensor([float(true_len)]),
            torch.arange(true_len, dtype=torch.float32),
        )
        txt_e = model.text_embedder(context_valid, pe_main[:, n_img:])
        x = torch.cat((vid_e, txt_e), dim=1)
        for idx, layer in enumerate(model.layers):
            if idx in skip_layers:
                continue
            rk, rv = ref_kv[idx]
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
            y = layer.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
            q, k, v = layer.proj["qkv"](y).chunk(3, -1)
            q = layer.q_norm(q.unflatten(-1, (layer.heads, -1))).flatten(2)
            k = layer.k_norm(k.unflatten(-1, (layer.heads, -1))).flatten(2)
            shape_m = (*q.shape[:2], layer.heads, q.shape[-1] // layer.heads)
            shape_r = (*rk.shape[:2], layer.heads, rk.shape[-1] // layer.heads)
            qh = _rotate(q.reshape(shape_m), pe_main).transpose(1, 2)
            kh = torch.cat(
                (
                    _rotate(k.reshape(shape_m), pe_main),
                    _rotate(rk.reshape(shape_r), pe_ref),
                ),
                dim=1,
            ).transpose(1, 2)
            vh = torch.cat((v.reshape(shape_m), rv.reshape(shape_r)), dim=1).transpose(
                1, 2
            )
            ao = (
                torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)
                .transpose(1, 2)
                .flatten(2)
            )
            x = x + layer.proj["o"](ao) * gate_a[:, None]
            y = layer.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
            h_f, g_f = layer.proj["ffn_up_gate"](y).chunk(2, -1)
            x = (
                x
                + layer.proj["ffn_down"](
                    (4.0 * torch.tanh(g_f / 4.0) * torch.sigmoid(g_f))
                    * (25.0 * torch.tanh(h_f / 25.0))
                )
                * gate_f[:, None]
            )
        x = model.final_norm_video(x[:, :n_img])
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        return model.final_linear_video(x)

    with torch.no_grad():
        for skip in (frozenset(), frozenset({2})):
            ref_out = _comfy_reference(skip)
            ours_edit = model.forward_packed(
                video,
                timestep,
                context_padded,
                h_coords,
                w_coords,
                text_length=torch.tensor([true_len], dtype=torch.int32),
                ref_latents=ref_padded,
                ref_grid=ref_grid,
                has_ref_image=torch.tensor([1], dtype=torch.int32),
                skip_layers=skip,
            )
            assert (ours_edit - ref_out).abs().max().item() < 1e-5

            # T2I invariance when has_ref_image=0 even with garbage ref_latents.
            t2i_plain = model.forward_packed(
                video,
                timestep,
                context_padded,
                h_coords,
                w_coords,
                text_length=torch.tensor([true_len], dtype=torch.int32),
                skip_layers=skip,
            )
            garbage_ref = torch.full((1, max_ref_tokens, 16), 1e3, dtype=torch.float32)
            t2i_with_ref_buf = model.forward_packed(
                video,
                timestep,
                context_padded,
                h_coords,
                w_coords,
                text_length=torch.tensor([true_len], dtype=torch.int32),
                ref_latents=garbage_ref,
                ref_grid=torch.tensor([0, 0], dtype=torch.int32),
                has_ref_image=torch.tensor([0], dtype=torch.int32),
                skip_layers=skip,
            )
            assert (t2i_with_ref_buf - t2i_plain).abs().max().item() < 1e-5
            assert torch.isfinite(t2i_with_ref_buf).all()
            assert (ours_edit - t2i_plain).abs().max().item() > 1e-3


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for edit graph capture test"
)
def test_moss_edit_cuda_graph_capture_and_invalid_vision_rejection():
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    torch.manual_seed(3)
    device = torch.device("cuda")
    patch_cap = 64
    max_ref_tokens = 16
    text_dim = 64
    max_text_tokens = 32
    input_cap = 48
    latent_ch = 16
    res = DiffusionResolutionSpec(width=64, height=64, patch_tokens=16)

    vae = (
        AutoencoderKLFlux2(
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
        .to(device=device, dtype=torch.float32)
        .eval()
    )
    te_cfg = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=text_dim,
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
    te = Qwen3_5TextModel(te_cfg).to(device=device, dtype=torch.bfloat16).eval()
    enc = MOSSQwen35TextEncoder(te, max_text_tokens=max_text_tokens, pad_token_id=5).to(
        device
    )
    dit = (
        MOSSImageTransformer(
            dim=64,
            ffn_dim=128,
            num_heads=4,
            num_layers=3,
            text_dim=text_dim,
            freq_dim=32,
            latent_channels=latent_ch,
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_text_tokens, text_dim),
        latent_shape=(res.patch_tokens, latent_ch),
        prompt_dtype=torch.bfloat16,
        latent_dtype=torch.float32,
        extra_regions=(
            ("ref_latents", (max_ref_tokens, latent_ch), torch.bfloat16),
            ("ref_grid", (2,), torch.int32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    base_buf = DiffusionExecutionBuffers.allocate(
        max_active=2,
        max_text_tokens=input_cap,
        layout=layout,
        resolutions=(res,),
        device=device,
    )
    vision_inputs = QwenVisionInputs.allocate(
        device, max_patches=patch_cap, pixel_width=VISION_PIXEL_WIDTH
    )
    vision_state = MOSSImageVisionState.allocate(
        feature_slots=2,
        request_slots=base_buf.slots,
        device=device,
        dtype=torch.bfloat16,
        max_ref_tokens=max_ref_tokens,
        packed_latent_dim=latent_ch,
    )
    buffers = _MOSSExecutionBuffers(
        base=base_buf,
        guidance_scale=torch.full(
            (base_buf.slots,),
            DEFAULT_GUIDANCE_SCALE,
            dtype=torch.float32,
            device=device,
        ),
        prefill_positions=torch.zeros((input_cap, 3), dtype=torch.int32, device=device),
        vision_token_indices=torch.full(
            (input_cap,), -1, dtype=torch.int32, device=device
        ),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
    )

    # Tiny 1-down-block VAE has spatial compression 1, patch_size 2 -> stride 2.
    vision_enc = MOSSImageVisionEncoder(
        vae,
        patch_capacity=patch_cap,
        vae_canvases=((8, 8), (8, 4), (4, 8)),
        max_ref_tokens=max_ref_tokens,
        patch_size=2,
        vae_spatial_compression=1,
        output_dtype=torch.bfloat16,
    ).to(device)
    vision_fwd = PreparedQwenVisionGeneration(
        vision_enc,
        vision_inputs,
        vision_state,
        completion_records=base_buf.completion_records,
        frame_index=base_buf.frame_index,
        submission_sequence=base_buf.submission_sequence,
        slots=base_buf.slots,
    )
    encode_fwd = _MOSSEditEncodeForward(
        enc,
        buffers,
        token_capacity=input_cap,
        max_text_tokens=max_text_tokens,
        features_per_request=VISION_FEATURES_PER_REQUEST,
        prompt_dtype=torch.bfloat16,
    )
    denoiser = (
        MOSSImageDenoiser(
            dit,
            resolutions=((64, 64),),
            uncond_prompt_embeds=torch.zeros(
                (1, 4, text_dim), dtype=torch.bfloat16, device=device
            ),
            patch_stride=16,
            max_steps=8,
            max_text_tokens=max_text_tokens,
            max_ref_tokens=max_ref_tokens,
            uncond_skip_layers=(1,),
        )
        .to(device)
        .eval()
    )

    stream = torch.cuda.Stream()
    with torch.no_grad():
        vision_inputs.seed_for_capture(patch_cap)
        vision_state.feature_slot.fill_(0)
        base_buf.frame_index.fill_(0)
        base_buf.submission_sequence.fill_(1)
        with torch.cuda.stream(stream):
            vision_fwd()
        stream.synchronize()
        g_vis = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_vis, stream=stream):
            vision_fwd()
        stream.synchronize()

        base_buf.live_rows.fill_(1)
        base_buf.row_slot_ids.fill_(0)
        base_buf.row_generations.fill_(1)
        base_buf.request_state_rows.fill_(1)
        base_buf.query_lengths.fill_(6)
        base_buf.token_ids[:6].copy_(
            torch.tensor([10, 20, 30, 40, 50, 60], device=device)
        )
        buffers.vision_token_indices.fill_(-1)
        vision_state.feature_slot.fill_(-1)
        with torch.cuda.stream(stream):
            encode_fwd()
        stream.synchronize()
        g_enc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_enc, stream=stream):
            encode_fwd()
        stream.synchronize()

        # Verify invalid vision slot returns STATUS_ERROR without mutating state.
        base_buf.arena.slot_view(1, "text_length").fill_(42)
        vision_state.feature_slot.fill_(0)
        vision_state.fslot_owner.fill_(99)
        buffers.vision_token_indices[0] = 0
        g_enc.replay()
        stream.synchronize()
        assert int(base_buf.completion_records[0, 0, 5].item()) == STATUS_ERROR
        assert int(base_buf.arena.slot_view(1, "text_length").item()) == 42

        # Valid vision slot succeeds.
        vision_state.generation[0] = 1
        vision_state.count[0] = 1
        vision_state.fslot_generation[0] = 1
        vision_state.fslot_owner[0] = 0
        vision_state.vae_grid[0].copy_(torch.tensor([2, 4], device=device))
        vision_state.vae_latents[0, :8].normal_()
        g_enc.replay()
        stream.synchronize()
        assert int(base_buf.completion_records[0, 0, 5].item()) == STATUS_RUNNING
        assert int(base_buf.arena.slot_view(1, "has_ref_image").item()) == 1
        assert int(base_buf.arena.slot_view(1, "text_length").item()) == 5

        lat_in = torch.randn(1, 16, latent_ch, dtype=torch.float32, device=device)
        pe_in = torch.randn(
            1, max_text_tokens, text_dim, dtype=torch.bfloat16, device=device
        )
        tlen_in = torch.tensor([5], dtype=torch.int32, device=device)
        iw_in = torch.tensor([64], dtype=torch.int32, device=device)
        ih_in = torch.tensor([64], dtype=torch.int32, device=device)
        sc_in = torch.tensor([4], dtype=torch.int32, device=device)
        si_in = torch.tensor([0], dtype=torch.int32, device=device)
        gs_in = torch.tensor([3.0], dtype=torch.float32, device=device)
        ref_in = torch.randn(
            1, max_ref_tokens, latent_ch, dtype=torch.bfloat16, device=device
        )
        grid_in = torch.tensor([4, 4], dtype=torch.int32, device=device)
        has_in = torch.tensor([1], dtype=torch.int32, device=device)

        with torch.cuda.stream(stream):
            _ = denoiser(
                lat_in,
                pe_in,
                si_in,
                text_length=tlen_in,
                image_width=iw_in,
                image_height=ih_in,
                step_count=sc_in,
                guidance_scale=gs_in,
                ref_latents=ref_in,
                ref_grid=grid_in,
                has_ref_image=has_in,
            )
        stream.synchronize()
        g_den = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_den, stream=stream):
            out_den = denoiser(
                lat_in,
                pe_in,
                si_in,
                text_length=tlen_in,
                image_width=iw_in,
                image_height=ih_in,
                step_count=sc_in,
                guidance_scale=gs_in,
                ref_latents=ref_in,
                ref_grid=grid_in,
                has_ref_image=has_in,
            )
        stream.synchronize()

        for g_h, g_w, has_val in ((4, 4, 1), (2, 4, 1), (0, 0, 0)):
            grid_in.copy_(torch.tensor([g_h, g_w], dtype=torch.int32, device=device))
            has_in.fill_(has_val)
            g_den.replay()
            stream.synchronize()
            assert torch.isfinite(out_den).all(), (
                f"non-finite for grid=({g_h},{g_w}) has={has_val}"
            )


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
