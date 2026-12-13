# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU edit trajectories with independent image, prompt, schedule and slot geometry."""

from dataclasses import replace

import pytest
import torch
from ignition.cli import parse_args
from ignition.cli.preparation import resolve_parameters
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as pb

from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_RUNNING,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
)
from hyperflare_diffusion_recipes.components.state_layout import DiffusionStateLayout
from hyperflare_diffusion_recipes.recipes import recipes, resolve
from hyperflare_diffusion_recipes.recipes.qwen_image_edit import bootstrap as edit
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
    PreparedQwenEditVisionGeneration,
    QwenEditDenoiser,
    QwenEditTextEncoder,
    QwenEditVisionEncoder,
    QwenEditVisionInputs,
    QwenEditVisionState,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import RECIPE
from tests.test_qwen_image_edit import (
    _SYNTH_VISION_START_ID,
    _build_synthetic_modules,
    _build_synthetic_processor_dir,
    _make_qwen_patches_from_rgb,
)

_CANVASES = ((96, 64), (64, 96), (192, 32), (64, 96))
_SEEDS = (17, 17 + 2**40, -1, 0)
_STEPS = (5, 3, 2, 1)
_SCALES = (4.0, 1.0, 10.0, 2.5)


def _resolve(*flags):
    model = resolve("qwen-image-edit-2509")
    args = parse_args(["export", model.checkpoint.alias, *flags], recipes=recipes())
    return resolve_parameters(model, args)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_edit_export_catalog_and_budget(batch):
    params = _resolve("--max-concurrency", "4", "--max-denoise-batch", str(batch))
    context = ParameterContext(recipe=RECIPE, checkpoint=RECIPE.checkpoints[0], root=params, defaults=RECIPE.parameters)
    repro = params.reproduction_args(context)
    entries = params.manifest_parameters(context)
    assert _resolve(*repro).manifest_parameters(context) == entries
    if batch == 1:
        assert params == _resolve("--max-concurrency", "4")
        assert "--max-denoise-batch" not in repro
        assert "max_denoise_batch" not in params.to_dict(context)
        assert all(name != "max_denoise_batch" for name, _, _ in entries)
    else:
        assert ("max_denoise_batch", ParameterScope.COMBINE, batch) in entries
        assert params.to_dict(context)["max_denoise_batch"] == batch
        with pytest.raises(UsageError, match="single-GPU|one GPU"):
            params.validate(replace(context, world_size=2))
        with pytest.raises(UsageError, match="single-GPU"):
            replace(params, tensor_parallel=2).validate(context)

    costs = RECIPE.ranks[1]
    planned = params.adjust_rank_costs(costs, context)
    serial = _resolve("--max-concurrency", "4")
    base = serial.adjust_rank_costs(costs, replace(context, root=serial))
    assert planned.state_row_bytes == base.state_row_bytes
    assert planned.graph_bytes == base.graph_bytes + (batch - 1) * costs.graph_bytes
    if batch > 1:
        large = replace(params, resolutions=replace(params.resolutions, catalog="1536x1536"))
        extra = (96 * 96 - 4096) * 64 * (4 + 2 * RECIPE.max_images)
        assert large.adjust_rank_costs(costs, replace(context, root=large)).state_row_bytes == base.state_row_bytes + extra


@pytest.mark.parametrize("batch,concurrency", [(0, 4), (3, 4), (8, 8), (2, 1), (4, 3), (True, 4), (2.0, 4)])
def test_unavailable_edit_batch(batch, concurrency):
    params = replace(RECIPE.parameters, max_concurrency=concurrency,
                     denoise=replace(RECIPE.parameters.denoise, max_denoise_batch=batch))
    with pytest.raises(UsageError, match="--max-denoise-batch"):
        params.validate(ParameterContext(recipe=RECIPE))


def _buffers(dtype):
    state = QwenEditVisionState.allocate(
        feature_slots=1, request_slots=4, device="cpu", dtype=dtype,
        max_vit_tokens=8, text_embed_dim=64, max_ref_tokens=32,
    )
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(48, 64), prompt_dtype=dtype, latent_shape=(32, 64),
        extra_regions=(
            ("uncond_prompt_embeds", (48, 64), dtype),
            ("uncond_text_length", (1,), torch.int32),
            ("ref_latents", state.vae_latents.shape[1:], dtype),
            ("ref_grid", state.vae_grid.shape[1:], torch.int32),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    common = DiffusionExecutionBuffers.allocate(
        max_active=4, max_text_tokens=128, layout=layout, device=torch.device("cpu"),
        resolutions=(DiffusionResolutionSpec(128, 64, 32), DiffusionResolutionSpec(64, 128, 32)),
    )
    return edit._QwenEditExecutionBuffers(
        **vars(common), true_cfg_scale=torch.ones(4), prefill_positions=torch.zeros(128, 3, dtype=torch.int32),
        vision_token_indices=torch.full((128,), -1, dtype=torch.int32),
        vision_inputs=QwenEditVisionInputs.allocate("cpu", max_patches=32), vision_state=state,
    )


def _encode_requests(b, vl, vae, tmp_path):
    proc = _build_synthetic_processor_dir(tmp_path / "processor")
    image_id, end_id, drop, empty, tail = edit.extract_qwen_edit_token_templates(proc, vocab_size=256)
    text = QwenEditTextEncoder(
        vl, drop_idx=drop, encoder_seq_len=drop + 48, max_vit_tokens=8, image_token_id=image_id,
        vision_end_token_id=end_id, empty_t2i_token_ids=empty, empty_turn_tail_ids=tail,
    )
    encode = edit._QwenEditEncodeForward(text, b, token_capacity=128, features_per_request=32)
    refs = ((128, 64), (64, 128), (64, 64))
    visual = QwenEditVisionEncoder(
        vl.model.visual, vae, patch_capacity=32, vae_canvases=refs,
        vit_canvases=((84, 56), (56, 84), (56, 56)), vit_patch_capacity=32, max_ref_tokens=32,
    )
    inputs = b.vision_inputs
    vision = PreparedQwenEditVisionGeneration(
        visual, inputs, b.vision_state, completion_records=b.completion_records, frame_index=b.frame_index,
        submission_sequence=b.submission_sequence, slots=b.slots,
    )
    b.request_state_rows[:, 0] = torch.tensor([3, 1, 4, 2])
    b.live_rows.fill_(1)
    for slot, count in enumerate((1, 0, min(2, RECIPE.max_images), RECIPE.max_images)):
        b.row_slot_ids[0] = slot
        b.row_generations[0] = slot + 7
        b.sampling_seed[0] = _SEEDS[slot]
        b.vision_state.feature_slot.fill_(0 if count else -1)
        b.vision_token_indices.fill_(-1)
        tokens = list(empty[:drop])
        offset = 0
        for image in range(count):
            width, height = refs[(slot + image) % len(refs)]
            rgb = torch.linspace(-0.8, 0.8, 3 * height * width).view(3, height, width)
            pixels, pos, idx, weights, n = _make_qwen_patches_from_rgb(rgb, patch_capacity=32)
            inputs.vision_slot.fill_(slot)
            inputs.vision_generation.fill_(slot + 7)
            inputs.vision_feature_offset.fill_(offset)
            inputs.vision_pixel_values.copy_(pixels)
            inputs.vision_position_ids.copy_(pos)
            inputs.vision_interpolation_indices.copy_(idx)
            inputs.vision_interpolation_weights.copy_(weights)
            inputs.vision_num_patches.copy_(n)
            inputs.vision_cu_seqlens[1] = n[0]
            vision()
            assert b.completion_records[0, slot, 5] == STATUS_RUNNING
            features = n.item() // 4
            tokens.extend([6, 7, _SYNTH_VISION_START_ID])
            b.vision_token_indices[len(tokens):len(tokens) + features] = torch.arange(offset, offset + features)
            tokens.extend([image_id] * features + [end_id])
            offset += features
        tokens.extend([10] * (slot + 1) + list(tail))
        b.token_ids[:len(tokens)] = torch.tensor(tokens)
        b.query_lengths[0] = len(tokens)
        encode()
        assert b.completion_records[0, slot, 5] == STATUS_RUNNING
        row = b.arena.unpack_slot(b.request_state_rows[slot, 0].item())
        assert row["has_ref_image"].item() == count
        assert bool(row["ref_latents"].count_nonzero()) == bool(count)
        assert row["text_length"].item() > row["uncond_text_length"].item()
    # The scheduler can recycle vision storage as soon as encoding completes.
    b.vision_state.clear()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2, 4])
@torch.no_grad()
def test_mixed_edit_trajectories(tmp_path, batch, dtype):
    with torch.random.fork_rng(devices=[]):
        vl, dit, vae = _build_synthetic_modules(dtype=dtype, seed=731)
    b = _buffers(dtype)
    _encode_requests(b, vl, vae, tmp_path)
    params = _resolve("--max-concurrency", "4", "--max-denoise-batch", str(batch))
    config = edit.PreparationConfig(parameters=params, dtype=dtype)
    geometry = {"max_prompt_tokens": 48, "max_ref_tokens": 32}
    modules = {
        24: QwenEditDenoiser(dit, resolutions=_CANVASES[:3], **geometry),
        32: QwenEditDenoiser(dit, resolutions=((128, 64),), **geometry),
    }
    catalog = {name: (fwd, sig) for name, fwd, sig in edit._denoise_graphs(modules, b, config)}
    assert set(catalog) == {f"denoise_b{n}_p{p}" for n in (1, 2, 4) if n <= batch for p in modules}
    inputs = contract.diffusion_inputs("diffusion_denoise", core_parameters=("true_cfg_scale",))
    for name, (_, sig) in catalog.items():
        assert name == f"denoise_b{sig.batch_capacity}_p{sig.token_capacity}"
        binding, = contract.graph_contracts(
            {name: sig}, {"diffusion_denoise": inputs}, continuation=contract.state_view("state_pool", b.arena.layout.row_bytes),
        )
        assert binding["kind"] == pb.DIFFUSION_DENOISE and binding["state_rows_per_request"] == 1
        assert {v["buffer"]: v for v in binding["inputs"]} == inputs
        assert not binding["outputs"]

    denoise, _ = catalog[f"denoise_b{batch}_p24"]
    rows = [b.arena.unpack_slot(i) for i in b.request_state_rows[:, 0].tolist()]
    singles = [QwenEditDenoiser(dit, resolutions=(canvas,), **geometry) for canvas in _CANVASES]
    serial = [philox_normal((1, 24, 64), seed % (1 << 64)) for seed in _SEEDS]
    b.arena.region("latents")[1:].fill_(float("nan"))
    starts = (0, 1, 0, 1)
    for tick in range(max(_STEPS)):
        order = [i for i in (2, 0, 3, 1) if 0 <= tick - starts[i] < _STEPS[i]]
        if tick % 2:
            order.reverse()
        for start in range(0, len(order), batch):
            slots = order[start:start + batch]
            b.frame_index.fill_(tick % 2)
            b.submission_sequence.add_(1)
            b.live_rows.fill_(len(slots))
            b.diffusion_step_index.fill_(999)
            b.row_slot_ids.fill_(0)
            before = b.arena.backing.clone()
            expected = b.arena.unpack_row_bytes(before)
            for lane, slot in enumerate(slots):
                step = tick - starts[slot]
                b.row_slot_ids[lane] = slot
                b.row_generations[lane] = slot + 7
                b.diffusion_step_index[lane] = step
                b.diffusion_step_count[lane] = _STEPS[slot]
                b.image_width[lane], b.image_height[lane] = _CANVASES[slot]
                b.sampling_seed[lane] = _SEEDS[slot]
                b.true_cfg_scale[lane] = _SCALES[slot]
                row = rows[slot]
                serial[slot] = singles[slot](
                    serial[slot], row["ref_latents"][None], row["ref_grid"], row["has_ref_image"],
                    row["prompt_embeds"][None], row["text_length"], row["uncond_prompt_embeds"][None],
                    row["uncond_text_length"], torch.tensor([step]), torch.tensor([_STEPS[slot]]),
                    *[torch.tensor([side]) for side in _CANVASES[slot]], torch.tensor([_SCALES[slot]]),
                )
            denoise()
            records = b.completion_records[tick % 2]
            assert records[:, 5].count_nonzero() == len(slots)
            for slot in slots:
                step = tick - starts[slot]
                assert records[slot, :6].tolist() == [
                    slot + 7, b.submission_sequence.item(), step + 1, step + 1, -1, STATUS_RUNNING,
                ]
                actual = rows[slot]["latents"][:24]
                tol = 0 if batch == 1 else (2e-2 if dtype == torch.bfloat16 else 1e-5)
                torch.testing.assert_close(actual, serial[slot][0], atol=tol, rtol=tol)
                index = b.request_state_rows[slot, 0]
                expected["latents"][index, :24].copy_(actual)
                expected["step_index"][index] = step + 1
            assert torch.equal(before, b.arena.backing)

    before = b.arena.backing.clone()
    b.request_state_rows[:2, 0] = torch.tensor([0, b.arena.slots])
    b.row_slot_ids[:] = torch.tensor([0, 1, -1, b.slots])
    for live in (batch, 0):
        b.live_rows.fill_(live)
        denoise()
        assert torch.equal(before, b.arena.backing)
        assert not b.completion_records[b.frame_index.item()].any()
