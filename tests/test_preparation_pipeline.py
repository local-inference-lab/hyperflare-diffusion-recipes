# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPU graph capture, `PreparedModel`, and replay tests for diffusion recipes."""

from __future__ import annotations

from contextlib import contextmanager
import json
from types import SimpleNamespace

from diffusers import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_image import AutoencoderKLMiniMaxH3Image
from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from google.protobuf import json_format
from ignition.planning import Gpu, fit, plan
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import PromptEncoder
import pytest
import torch
from transformers import Qwen3Config, Qwen3Model, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from hyperflare_diffusion_recipes.components import preparation as preparation_mod
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
    capture_prepared_graphs,
    diffusion_capture_sort_key,
    discover_component_shards,
    prepare_diffusion_model,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.bootstrap import (
    PreparationConfig as MiniMaxPreparationConfig,
    prepare_from_modules as prepare_minimax_from_modules,
)
from hyperflare_diffusion_recipes.recipes.minimax_h3_image.recipe import (
    FIXED_PDD_STEPS,
    MiniMaxH3ImageParameters,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.bootstrap import (
    PreparationConfig as ZImagePreparationConfig,
    prepare_from_modules as prepare_z_image_from_modules,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import ZImageTurboParameters


def _assert_completion_record(
    records: torch.Tensor,
    *,
    frame: int,
    slot: int,
    generation: int,
    sequence: int,
    consumed: int,
    generated: int,
    status: int,
) -> None:
    """Validate all 17 fields of `completion_records[frame, slot]` against Helios rules."""
    assert records.shape[2] == COMPLETION_RECORD_FIELDS
    row = records[frame, slot].cpu().tolist()
    assert row == [
        generation,  # 0: generation
        sequence,  # 1: submission_sequence
        consumed,  # 2: consumed_tokens
        generated,  # 3: generated_tokens
        -1,  # 4: token_id
        status,  # 5: status
        0,  # 6: error_code
        0,  # 7: reserved
        0,  # 8: emitted_count
        0,  # 9: offered_drafts
        0,  # 10: accepted_drafts
        0,  # 11: copy_offered_mask
        -1,  # 12: model_reserved
        0,  # 13: draft_cache_consumed
        0,  # 14: vector reserved
        1,  # 15: verification_width
        -1,  # 16: tokens[0]
    ]
    for other_slot in range(records.shape[1]):
        if other_slot != slot:
            assert records[frame, other_slot].cpu().tolist() == [0] * COMPLETION_RECORD_FIELDS


def _run_diffusion_request(
    prepared,
    *,
    encode_graph: str,
    denoise_graph: str,
    decode_graph: str,
    slot: int,
    state_row: int,
    generation: int,
    seed: int,
    width: int,
    height: int,
    steps: int,
    prompt_tokens: list[int],
    start_seq: int = 1,
) -> torch.Tensor:
    """Drive captured ENCODE -> DENOISE[0..steps-1] -> DECODE graphs and validate completions."""
    bufs = prepared.buffers
    device = bufs["frame_index"].device
    seq = start_seq

    # Shared request metadata.
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = slot
    bufs["row_generations"].fill_(0)
    bufs["row_generations"][0] = generation
    bufs["request_state_rows"].fill_(0)
    bufs["request_state_rows"][slot, 0] = state_row
    bufs["sampling_seed"].fill_(0)
    bufs["sampling_seed"][0] = seed
    bufs["image_width"].fill_(width)
    bufs["image_height"].fill_(height)
    bufs["diffusion_step_count"].fill_(steps)

    # 1. ENCODE.
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_tokens)].copy_(
        torch.tensor(prompt_tokens, dtype=torch.int32, device=device)
    )
    bufs["query_lengths"].fill_(len(prompt_tokens))
    frame = seq % 2
    bufs["frame_index"].fill_(frame)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[encode_graph].replay()
    torch.cuda.synchronize(device)
    _assert_completion_record(
        bufs["completion_records"],
        frame=frame,
        slot=slot,
        generation=generation,
        sequence=seq,
        consumed=len(prompt_tokens),
        generated=0,
        status=STATUS_RUNNING,
    )

    # 2. DENOISE steps 0..steps-1.
    for step_idx in range(steps):
        seq += 1
        frame = seq % 2
        bufs["frame_index"].fill_(frame)
        bufs["submission_sequence"].fill_(seq)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs[denoise_graph].replay()
        torch.cuda.synchronize(device)
        _assert_completion_record(
            bufs["completion_records"],
            frame=frame,
            slot=slot,
            generation=generation,
            sequence=seq,
            consumed=step_idx + 1,
            generated=step_idx + 1,
            status=STATUS_RUNNING,
        )

    # 3. DECODE.
    seq += 1
    frame = seq % 2
    bufs["frame_index"].fill_(frame)
    bufs["submission_sequence"].fill_(seq)
    prepared.graphs[decode_graph].replay()
    torch.cuda.synchronize(device)
    _assert_completion_record(
        bufs["completion_records"],
        frame=frame,
        slot=slot,
        generation=generation,
        sequence=seq,
        consumed=steps,
        generated=steps,
        status=STATUS_FINISHED,
    )

    out_name = prepared.signatures[decode_graph].output_bindings[0].buffer_name
    return bufs[out_name].clone()


def test_diffusion_recipes_plan_with_zero_kv_and_no_sampling_defaults():
    zimage = resolve("z-image-turbo")
    assert zimage.recipe.sampling_defaults is None
    assert zimage.recipe.page_tokens == 0

    gpu = Gpu(index=0, name="RTX PRO 6000", uuid="GPU-0", total_bytes=96 << 30, free_bytes=94 << 30, capability=(12, 0))
    fitted = fit(zimage.recipe, zimage.checkpoint, (gpu,))
    assert fitted.fits
    assert (fitted.pages, fitted.snapshots, fitted.demand_pages, fitted.minimum_pages) == (0, 0, 0, 0)
    planned = plan(zimage.recipe, zimage.checkpoint, (gpu,), selected=(0,))
    assert (planned.pages, planned.snapshots) == (0, 0)

    minimax = resolve("minimax-h3-image")
    assert minimax.recipe.sampling_defaults is None
    assert minimax.recipe.page_tokens == 0
    gpus = tuple(
        Gpu(index=i, name="RTX PRO 6000", uuid=f"GPU-{i}", total_bytes=96 << 30, free_bytes=94 << 30, capability=(12, 0))
        for i in range(2)
    )
    mm_fitted = fit(minimax.recipe, minimax.checkpoint, gpus)
    assert mm_fitted.fits
    assert (mm_fitted.pages, mm_fitted.snapshots) == (0, 0)


def test_discover_component_shards_prefers_canonical_single_file_over_variants(tmp_path):
    """Verify canonical single-file safetensors take precedence over variant files in the same directory."""
    diff_dir = tmp_path / "transformer"
    diff_dir.mkdir()
    canonical_diff = diff_dir / "diffusion_pytorch_model.safetensors"
    variant_diff = diff_dir / "diffusion_pytorch_model.fp16.safetensors"
    canonical_diff.write_bytes(b"")
    variant_diff.write_bytes(b"")
    assert discover_component_shards(
        diff_dir, index_names=("diffusion_pytorch_model.safetensors.index.json",)
    ) == [canonical_diff]

    model_dir = tmp_path / "text_encoder"
    model_dir.mkdir()
    canonical_model = model_dir / "model.safetensors"
    variant_model = model_dir / "model.fp16.safetensors"
    canonical_model.write_bytes(b"")
    variant_model.write_bytes(b"")
    assert discover_component_shards(model_dir, index_names=("model.safetensors.index.json",)) == [canonical_model]

    fallback_dir = tmp_path / "custom"
    fallback_dir.mkdir()
    shard_b = fallback_dir / "weights-00002.safetensors"
    shard_a = fallback_dir / "weights-00001.safetensors"
    shard_b.write_bytes(b"")
    shard_a.write_bytes(b"")
    assert discover_component_shards(fallback_dir, index_names=("model.safetensors.index.json",)) == [
        shard_a,
        shard_b,
    ]


def test_diffusion_capture_sort_key_orders_largest_first():
    """Verify `diffusion_capture_sort_key` orders denoise, vision, decode, then encode largest-first."""
    signatures = {
        "encode_small": GraphSignature(kind="diffusion_encode", batch_capacity=1, token_capacity=512),
        "encode_large": GraphSignature(kind="diffusion_encode", batch_capacity=1, token_capacity=1152),
        "vision_small": GraphSignature(kind="vision", batch_capacity=1, token_capacity=1024),
        "vision_large": GraphSignature(kind="vision", batch_capacity=1, token_capacity=2304),
        "denoise_small": GraphSignature(kind="diffusion_denoise", batch_capacity=1, token_capacity=1024),
        "denoise_large": GraphSignature(kind="diffusion_denoise", batch_capacity=1, token_capacity=4096),
        "decode_small": GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=1024,
            output_bindings=(OutputReadback(buffer_name="rgb_output_512x512", rank_zero_only=True),),
        ),
        "decode_large": GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=4096,
            output_bindings=(OutputReadback(buffer_name="rgb_output_1024x1024", rank_zero_only=True),),
        ),
    }
    decode_resolutions = {
        "decode_small": DiffusionResolutionSpec(width=512, height=512, patch_tokens=1024),
        "decode_large": DiffusionResolutionSpec(width=1024, height=1024, patch_tokens=4096),
    }
    ordered = sorted(
        signatures,
        key=lambda name: diffusion_capture_sort_key(name, signatures, decode_resolutions),
    )
    assert ordered == [
        "denoise_large",
        "denoise_small",
        "vision_large",
        "vision_small",
        "decode_large",
        "decode_small",
        "encode_large",
        "encode_small",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture pipeline test")
def test_prepare_diffusion_model_seeds_arena_text_length_before_denoise_capture():
    """Verify `_seed_graph` seeds `arena.slot_view(1, 'text_length') > 0` before `diffusion_denoise` capture."""

    class _Encode(torch.nn.Module):
        def forward(self, token_ids: torch.Tensor, text_length: torch.Tensor) -> torch.Tensor:
            return torch.zeros((1, token_ids.shape[1], 8), dtype=torch.bfloat16, device=token_ids.device)

    class _SpyDenoise(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("observed_text_length", torch.zeros((1,), dtype=torch.int32), persistent=False)

        def forward(
            self,
            latents: torch.Tensor,
            prompt_embeds: torch.Tensor,
            step_index: torch.Tensor,
            *,
            text_length: torch.Tensor,
            image_width: torch.Tensor,
            image_height: torch.Tensor,
        ) -> torch.Tensor:
            self.observed_text_length.copy_(text_length)
            return latents

    class _Decode(torch.nn.Module):
        def forward(self, latents: torch.Tensor) -> torch.Tensor:
            return torch.zeros((1, 16, 16, 3), dtype=torch.uint8, device=latents.device)

    spy = _SpyDenoise()
    prepared = prepare_diffusion_model(
        model_id="test/seed-text-length",
        served_model_name="seed-text-length",
        input_vocabulary=32,
        max_active=2,
        max_text_tokens=16,
        text_embed_dim=8,
        patch_dim=4,
        resolutions=(DiffusionResolutionSpec(width=16, height=16, patch_tokens=4),),
        default_steps=2,
        min_steps=1,
        max_steps=2,
        encode_module=_Encode(),
        denoise_builder=lambda _p, _dims: spy,
        decode_builder=lambda _spec: _Decode(),
        frontend={"prompt_encoder": int(PromptEncoder.PROMPT_RAW_TEXT), "eos_token_ids": []},
        assets={},
        text_buckets=(4, 16),
    )
    try:
        assert int(spy.observed_text_length.item()) == 4
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture pipeline test")
def test_capture_prepared_graphs_runs_seed_on_capture_stream(monkeypatch):
    """Verify `capture_prepared_graphs` seeds on the capture stream and empties cache before capture."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    default_stream = torch.cuda.default_stream(device)
    seen_streams: dict[str, int] = {}
    events: list[str] = []
    buf = torch.zeros((4,), dtype=torch.float32, device=device)

    orig_empty_cache = torch.cuda.empty_cache

    def _spy_empty_cache() -> None:
        events.append("empty_cache")
        orig_empty_cache()

    monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)

    class _AddOne(torch.nn.Module):
        def forward(self) -> None:
            seen_streams["forward"] = torch.cuda.current_stream(device).cuda_stream
            events.append("forward")
            buf.add_(1.0)

    def _seed(_name: str) -> None:
        seen_streams["seed"] = torch.cuda.current_stream(device).cuda_stream
        events.append("seed")
        buf.zero_()

    graphs, stream, _pool = capture_prepared_graphs(
        [("unit", _AddOne())],
        seed_for_graph=_seed,
        torch_device=device,
    )
    assert seen_streams["seed"] == stream.cuda_stream
    assert seen_streams["forward"] == stream.cuda_stream
    assert seen_streams["seed"] != default_stream.cuda_stream
    assert events[:5] == ["seed", "forward", "forward", "empty_cache", "seed"]
    assert events[-1] == "forward"
    graphs["unit"].replay()
    torch.cuda.synchronize(device)
    assert float(buf[0].item()) == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture pipeline test")
def test_capture_prepared_graphs_isolates_all_transient_warmups_before_capture(monkeypatch):
    """Verify every stage completes `core_storage.transient()` warmup and cache release before any capture starts."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    events: list[str] = []
    stage_bufs = {
        "stage_a": torch.zeros((4,), dtype=torch.float32, device=device),
        "stage_b": torch.zeros((4,), dtype=torch.float32, device=device),
    }

    orig_empty_cache = torch.cuda.empty_cache
    orig_cuda_graph = torch.cuda.graph

    def _spy_empty_cache() -> None:
        events.append("empty_cache")
        orig_empty_cache()

    @contextmanager
    def _spy_cuda_graph(*args, **kwargs):
        events.append("capture_enter")
        with orig_cuda_graph(*args, **kwargs):
            yield
        events.append("capture_exit")

    class _CoreStorageStub:
        def __init__(self) -> None:
            self.graph_pool = SimpleNamespace(id=torch.cuda.graph_pool_handle())

        @contextmanager
        def transient(self):
            events.append("transient_enter")
            try:
                yield
            finally:
                events.append("transient_exit")

    monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)
    monkeypatch.setattr(torch.cuda, "graph", _spy_cuda_graph)
    monkeypatch.setattr(
        preparation_mod,
        "record_export_graph",
        lambda graph, _cs, **_kwargs: (events.append("record_export_graph"), graph)[1],
    )

    class _StageAdd(torch.nn.Module):
        def __init__(self, name: str, delta: float) -> None:
            super().__init__()
            self.name = name
            self.delta = delta

        def forward(self) -> None:
            events.append(f"forward:{self.name}")
            stage_bufs[self.name].add_(self.delta)

    def _seed(name: str) -> None:
        events.append(f"seed:{name}")
        stage_bufs[name].zero_()

    storage_stub = _CoreStorageStub()
    graphs, _stream, _pool = capture_prepared_graphs(
        [("stage_a", _StageAdd("stage_a", 1.0)), ("stage_b", _StageAdd("stage_b", 2.0))],
        seed_for_graph=_seed,
        torch_device=device,
        core_storage=storage_stub,
    )
    assert list(graphs) == ["stage_a", "stage_b"]
    first_capture_idx = events.index("capture_enter")
    assert events[:first_capture_idx] == [
        "transient_enter",
        "seed:stage_a",
        "forward:stage_a",
        "forward:stage_a",
        "transient_exit",
        "empty_cache",
        "transient_enter",
        "seed:stage_b",
        "forward:stage_b",
        "forward:stage_b",
        "transient_exit",
        "empty_cache",
        "seed:stage_a",
    ]
    capture_events = [event for event in events[first_capture_idx:] if event != "empty_cache"]
    assert capture_events == [
        "capture_enter",
        "forward:stage_a",
        "capture_exit",
        "record_export_graph",
        "seed:stage_b",
        "capture_enter",
        "forward:stage_b",
        "capture_exit",
        "record_export_graph",
    ]
    assert "transient_enter" not in events[first_capture_idx:]
    assert "transient_exit" not in events[first_capture_idx:]
    graphs["stage_a"].replay()
    graphs["stage_b"].replay()
    torch.cuda.synchronize(device)
    assert float(stage_bufs["stage_a"][0].item()) == 1.0
    assert float(stage_bufs["stage_b"][0].item()) == 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture pipeline test")
def test_z_image_turbo_end_to_end_graph_capture_and_replay(tmp_path):
    torch.manual_seed(11)
    tok_dir = tmp_path / "zimage_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "clean_up_tokenization_spaces": True,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )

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

    # Use spatial compression 2 (2-block synthetic VAE) -> patch stride = 2 * 2 = 4.
    # 64x32 and 32x64 share patch_tokens = 16 * 8 = 128; 32x32 has patch_tokens = 64.
    params = ZImageTurboParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=64,
        resolutions=DiffusionResolutionsParameters(
            catalog="64x32,32x64,32x32", spatial_multiple=16, min_side=16, max_side=256
        ),
        steps=4,
        max_text_tokens=64,
    )
    config = ZImagePreparationConfig(parameters=params, context=64, device=0, dtype=torch.bfloat16)

    prepared = prepare_z_image_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
        vae_spatial_compression=2,
    )
    try:
        assert prepared.completion_token_capacity == 1
        assert "completion_logprobs" not in prepared.buffers
        assert set(prepared.signatures) == {
            "encode_b1_t32",
            "encode_b1_t64",
            "denoise_b1_p128",
            "denoise_b1_p64",
            "decode_b1_64x32",
            "decode_b1_32x64",
            "decode_b1_32x32",
        }
        assert prepared.signatures["decode_b1_64x32"].output_bindings == (
            OutputReadback(buffer_name="rgb_output_64x32", rank_zero_only=True),
        )
        assert prepared.signatures["decode_b1_32x64"].output_bindings == (
            OutputReadback(buffer_name="rgb_output_32x64", rank_zero_only=True),
        )
        assert prepared.signatures["decode_b1_64x32"].token_capacity == 128
        assert prepared.signatures["decode_b1_32x64"].token_capacity == 128
        assert prepared.signatures["decode_b1_32x32"].token_capacity == 64

        # Every rgb_output buffer must be uint8 and covered by export_zero_ranges.
        zero_starts = {start for start, _ in prepared.export_zero_ranges}
        for name in ("rgb_output_64x32", "rgb_output_32x64", "rgb_output_32x32", "completion_records"):
            buf = prepared.buffers[name]
            assert buf.untyped_storage().data_ptr() in zero_starts

        # Verify server_config and ModelContract / FrontendSettings protobuf round-trip.
        server = prepared.server_config
        assert (server["pages"], server["page_tokens"], server["snapshots"], server["prefill_chunk_size"]) == (0, 0, 0, 0)
        assert "sampling_defaults" not in server
        assert server["state_rows"] == 2
        assert prepared.buffers["state_pool"].shape[0] == server["state_rows"] + 1
        assert tuple(prepared.buffers["memory_capacity"].shape) == (2,)
        assert set(server["assets"]) == {"tokenizer", "chat_template"}
        assert "text" in server["assets"]["chat_template"]

        wire_contract = json_format.ParseDict(server["model_contract"], pb.ModelContract())
        decoded_contract = pb.ModelContract()
        decoded_contract.ParseFromString(wire_contract.SerializeToString())
        assert decoded_contract.vocabulary == 0
        assert decoded_contract.input_vocabulary == 64
        assert decoded_contract.cache.page_tokens == 0
        assert decoded_contract.iteration_bounds.default_steps == 4
        assert decoded_contract.iteration_bounds.min_steps == 1
        assert decoded_contract.iteration_bounds.max_steps == 4
        decode_outputs = [
            output
            for graph in decoded_contract.graphs
            if graph.kind == pb.DIFFUSION_DECODE
            for output in graph.outputs
        ]
        assert len(decode_outputs) == 3
        assert all(output.kind == pb.IMAGE_RGB_U8 for output in decode_outputs)
        assert [output.default_variant for output in decode_outputs] == [True, False, False]

        wire_frontend = json_format.ParseDict(server["frontend"], pb.FrontendSettings())
        assert wire_frontend.prompt_encoder == pb.PROMPT_JINJA
        assert list(wire_frontend.eos_token_ids) == []

        # Replay full ENCODE -> DENOISE (4 steps) -> DECODE on both 64x32 and 32x64 sharing denoise_b1_p128.
        rgb_land_1 = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p128",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=10,
            seed=12345,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=[3, 7, 11, 15, 19],
            start_seq=1,
        )
        assert rgb_land_1.shape == (1, 32, 64, 3)
        assert rgb_land_1.dtype == torch.uint8
        assert rgb_land_1.is_contiguous()

        rgb_port = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t64",
            denoise_graph="denoise_b1_p128",
            decode_graph="decode_b1_32x64",
            slot=1,
            state_row=2,
            generation=11,
            seed=12345,
            width=32,
            height=64,
            steps=4,
            prompt_tokens=[3, 7, 11, 15, 19],
            start_seq=10,
        )
        assert rgb_port.shape == (1, 64, 32, 3)
        assert rgb_port.dtype == torch.uint8
        assert rgb_port.is_contiguous()

        # Bit-exact repeatability with the same seed and distinct output with a different seed.
        rgb_land_2 = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p128",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=12,
            seed=12345,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=[3, 7, 11, 15, 19],
            start_seq=20,
        )
        assert torch.equal(rgb_land_1, rgb_land_2)

        rgb_land_other_seed = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p128",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=13,
            seed=99999,
            width=64,
            height=32,
            steps=4,
            prompt_tokens=[3, 7, 11, 15, 19],
            start_seq=30,
        )
        assert not torch.equal(rgb_land_1, rgb_land_other_seed)
    finally:
        prepared.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture pipeline test")
def test_minimax_h3_image_end_to_end_graph_capture_and_replay(tmp_path):
    torch.manual_seed(23)
    tok_dir = tmp_path / "minimax_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "clean_up_tokenization_spaces": True}),
        encoding="utf-8",
    )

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

    # Spatial compression 4 * patch 2 = 8 -> 64x32 and 32x64 both have 32 patches.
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
        parameters=params,
        context=64,
        device=0,
        dtype=torch.bfloat16,
        text_encoder_layer=3,
    )

    prepared = prepare_minimax_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(32, 64),
    )
    try:
        assert prepared.completion_token_capacity == 1
        assert "completion_logprobs" not in prepared.buffers
        assert set(prepared.signatures) == {
            "encode_b1_t32",
            "encode_b1_t64",
            "denoise_b1_p32",
            "decode_b1_64x32",
            "decode_b1_32x64",
        }

        server = prepared.server_config
        assert (server["pages"], server["page_tokens"], server["snapshots"], server["prefill_chunk_size"]) == (0, 0, 0, 0)
        assert "sampling_defaults" not in server
        assert server["frontend"]["prompt_encoder"] == int(PromptEncoder.PROMPT_RAW_TEXT)
        assert server["frontend"]["eos_token_ids"] == []
        assert set(server["assets"]) == {"tokenizer"}

        wire_contract = json_format.ParseDict(server["model_contract"], pb.ModelContract())
        decoded_contract = pb.ModelContract()
        decoded_contract.ParseFromString(wire_contract.SerializeToString())
        assert decoded_contract.vocabulary == 0
        assert decoded_contract.input_vocabulary == 64
        assert decoded_contract.iteration_bounds.default_steps == FIXED_PDD_STEPS
        assert decoded_contract.iteration_bounds.min_steps == FIXED_PDD_STEPS
        assert decoded_contract.iteration_bounds.max_steps == FIXED_PDD_STEPS
        decode_outputs = [
            output
            for graph in decoded_contract.graphs
            if graph.kind == pb.DIFFUSION_DECODE
            for output in graph.outputs
        ]
        assert len(decode_outputs) == 2
        assert all(output.kind == pb.IMAGE_RGB_U8 for output in decode_outputs)
        assert [output.default_variant for output in decode_outputs] == [True, False]

        wire_frontend = json_format.ParseDict(server["frontend"], pb.FrontendSettings())
        assert wire_frontend.prompt_encoder == pb.PROMPT_RAW_TEXT

        # Replay full ENCODE -> 6 PDD DENOISE steps -> DECODE.
        rgb_1 = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=1,
            seed=777,
            width=64,
            height=32,
            steps=FIXED_PDD_STEPS,
            prompt_tokens=[4, 8, 12, 16],
            start_seq=1,
        )
        assert rgb_1.shape == (1, 32, 64, 3)
        assert rgb_1.dtype == torch.uint8
        assert rgb_1.is_contiguous()

        rgb_2 = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t32",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_64x32",
            slot=0,
            state_row=1,
            generation=2,
            seed=777,
            width=64,
            height=32,
            steps=FIXED_PDD_STEPS,
            prompt_tokens=[4, 8, 12, 16],
            start_seq=20,
        )
        assert torch.equal(rgb_1, rgb_2)

        rgb_portrait = _run_diffusion_request(
            prepared,
            encode_graph="encode_b1_t64",
            denoise_graph="denoise_b1_p32",
            decode_graph="decode_b1_32x64",
            slot=1,
            state_row=2,
            generation=3,
            seed=888,
            width=32,
            height=64,
            steps=FIXED_PDD_STEPS,
            prompt_tokens=[4, 8, 12, 16, 20, 24],
            start_seq=40,
        )
        assert rgb_portrait.shape == (1, 64, 32, 3)
        assert rgb_portrait.dtype == torch.uint8
        assert rgb_portrait.is_contiguous()
    finally:
        prepared.close()
