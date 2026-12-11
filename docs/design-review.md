# Commit design review

Every commit requires reviewing its staged diff and final commit message against
this self-contained checklist. Full architectural rationale lives in
[`NVIDIA/hyperflare-inference/docs/core-principles.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md)
and [AGENTS.md](../AGENTS.md).

Helios's shared runtime policy and separation from model computation are
non-negotiable across repositories. Reject violating changes even when tests
pass, performance improves, or the change is labeled temporary. Delivery
pressure, feature requests, and design acknowledgments do not waive
architectural invariants.

## Principles

1. **Minimal, domain-agnostic Helios primitives.** Model execution, composition,
   state-update algorithms, and all diffusion domain math—stateless Philox noise
   generation, sigma/timestep schedules, Euler or multistep solvers,
   classifier-free guidance (CFG) and unconditional baseline synthesis, 2D/3D
   rotary indexing, latent patchification, and VAE RGB uint8 conversion—belong
   in recipes, shared components, and captured CUDA graphs, never in Helios. New
   captured-graph operation families or changed operation contracts require
   prior explicit approval from project owner **Luke Alonso
   `<lalonso@gmail.com>`** (resolution, step-count, or batch variants of an
   unchanged contract do not). Never rely on hardcoded resolution, step-count,
   or graph-shape lists in Helios.
2. **Python prepares; Rust serves captured graphs.** Serving has no Python
   callbacks, eager fallback, runtime compilation, recapture, host-device sync
   inside captured graphs, or steady-state GPU allocation. Every diffusion stage
   (`DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, `DIFFUSION_DECODE`) and any omni
   text or `VISION` graph must capture with zero CPU/GPU synchronization,
   indexing device-resident schedule tables and per-slot state with device
   tensors. Reject unsupported features and capacities explicitly at admission.
3. **Shared mechanisms and canonical semantics.** Reuse upstream Diffusers and
   Transformers forwards where dataflow fits; replace the smallest coherent
   module needed for static shapes, CUDA-graph safety, or layout control.
   Recipes in `hyperflare_diffusion_recipes/recipes/` own model composition,
   checkpoint mapping, prompt templates, and graph preparation; reusable
   diffusion, vision, MXFP8, and omni-text blocks belong in
   `hyperflare_diffusion_recipes/components/`. Core `ignition/components/` in
   `NVIDIA/hyperflare-inference` stays limited to the 12 Helios-ABI interface
   modules, and this repository stays independent of `hyperflare-recipes` (do
   not import `hyperflare_recipes`). Native transport, scheduling, cache
   ownership, input packing, frontend, and request handling stay shared—never
   rely on model-identity dispatch, `supports_*`/`can_*` allowlists, or metadata
   fields acting as hidden model allowlists.
4. **Direct FlashInfer/b12x and NVIDIA coupling.** Target SM103/SM120/SM121
   directly, use `b12x` / FlashInfer operators (such as blockscaled MXFP8 GEMMs
   and paged attention for omni models) where warranted, and reject
   interchangeable backends or device portability layers.
5. **Finish preparation before capture.** Constructors declare operations and
   weight groups; tune complete shape catalogs before capture; size scratch from
   tuned plans, refresh bindings, register numeric non-weight buffers with
   `CoreStorage`, compile complete forwards where used, and warm every variant
   before capture. Keep recipe declaration modules (`recipe.py`, `parameters.py`)
   free of GPU, PyTorch, Diffusers, Transformers, Triton, or `b12x` imports so
   CLI help, resolution, and memory planning run offline without a CUDA runtime.
6. **Explicit storage and lifetimes.** Concurrent work uses disjoint scratch
   with preserved fork/join dependencies; values crossing graph boundaries live
   in persistent storage (`STATE_ROWS` via `DiffusionStateArena`, fixed-size
   omni diffusion pools, `KV_PAGES`, or `VisionState.arena`). Declare every bulk
   device output through `GraphContract.outputs` (`OutputBinding`) paired with
   `ExecutionGraph.output_bindings` (`OutputReadback`), with `shape[0] ==
   batch_capacity` and no overlap with input buffers. Keep persistent weight
   arenas within Heliopause's 64 GiB single-blob publish limit (`CoreStorage`
   multi-slab persistent storage). Never reuse inputs, vision feature slots,
   pages, or state rows while queued work or readbacks reference them.
7. **Complete committed state.** Iterative diffusion state (`prompt_embeds`,
   cached prefix KV, `latents`, `step_index`, `seed`, reference latents,
   unconditional CFG conditioning) and omni autoregressive state (paged KV,
   partial pages, saved hidden vectors, `rope_delta`, snapshot/restore) must
   preserve exact per-slot semantics across graph boundaries. Inactive rows
   (`row >= live_rows` or out-of-bounds slots) must perform zero state mutation
   and write `STATUS_INACTIVE` completion records.
8. **Lifecycle physical memory budgeting.** Bound loading, quantization, tuning,
   compilation, capture, and serving storage. Unified CPU/GPU DRAM is one
   physical budget. Drop unused checkpoint modules before materializing weights
   (such as unused VAE encoders, `lm_head` on diffusion-only text encoders, or
   unused decoder layers), stream online quantization (such as BF16 → MXFP8)
   without retaining duplicate full-precision copies, and report accurate
   `stored_bytes`, `device_bytes`, and `RankCosts` (`state_row_bytes`,
   `page_bytes`, `graph_bytes`, `vision_bytes`, `vision_slot_bytes`).
9. **Checkpoint precision and numerical contracts.** Preserve checkpoint
   precision by default; online quantization (such as MXFP8 on Cosmos 3) must be
   declared explicitly through `RecipeParameters` (`--quantization`) and never
   applied silently. State transfers, Philox RNG streams, sigma schedules, and
   metadata are bit-exact; floating-point denoiser, VAE, text-encoder, and
   vision outputs must match eager Diffusers/Transformers references within
   operator-specific precision tolerances.
10. **Explicit configuration and verified defaults.** Settings belong in
    `RecipeParameters`, `config.toml`, CLI flags (`--resolutions`, `--steps`,
    `--max-text-tokens`, `--quantization`), or declared runtime
    `core_parameters` (such as `guidance_scale` or `true_cfg_scale`); explicit
    user values win over defaults. Never read environment variables as feature
    toggles, tuning overrides, or debug switches outside documented
    CUDA/credential/terminal/temp policies
    ([`cli-design.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md));
    test opt-in variables must not alter code under test. Pure-diffusion recipes
    set `sampling_defaults=None`; omni recipes producing text must verify
    `sampling_defaults` manually from the model card. User-supplied
    `negative_prompt` is intentionally unsupported—undistilled CFG recipes
    synthesize their unconditional baseline internally inside
    `DIFFUSION_ENCODE`. Keep seed request-controlled.
11. **Complete GPU optimization.** Avoid slow masked-SDPA or host-synchronized
    paths in captured encoders, denoisers, and vision towers (use compact
    varlen FlashAttention / `b12x` kernels and pre-indexed device schedules).
    Keep resolution buckets sharing latent token counts consolidated onto shared
    `DIFFUSION_DENOISE` graphs where geometries match. Let `b12x` autotune
    rather than pinning plans to hide bugs.
12. **Real-path validation and honest evidence.** Exercise affected resolutions,
    step boundaries (step `0`, interior steps, final step `N-1`), inactive rows,
    CFG / reference-image edit paths, omni text+image interleaving, scratch
    poisoning, and allocation stability. Comparative serving benchmarks must use
    exported cores through `flare run` (`ignition-diffusion debug-serve` is
    strictly diagnostic). Correctness failures block performance claims; report
    raw metrics, skipped tests, missing checkpoints/hardware, and material
    limitations honestly. Satisfy the [testing hierarchy](#testing-hierarchy).
13. **Permanent model core compatibility.** Exported cores must satisfy the
    declared Helios core contract (`ModelContract`, `OutputBinding`,
    `IterationBounds`, `OutputReadback`, `PromptEncoder`) without breaking prior
    core layouts. Keep `WeightDeclaration` complete so model weights serialize
    under `weights/` rather than leaking into `initial-state.safetensors`.
14. **Restricted CUDA kernel and optimization authorship.** Claude Opus, Fable,
    Sonnet, and Haiku models must not design or implement low-level CUDA kernels
    (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing model fusion and
    GPU execution optimizations (projection packing, fused arithmetic, stream
    overlap, scratch aliasing in optimized paths), nor may their generated
    changes to those mechanisms be incorporated through another contributor.
    General PyTorch modeling, Diffusers/Transformers recipe integration,
    checkpoint loading, frontend processing, preparation orchestration, CLI,
    tests, and docs are permitted when outside those restricted mechanisms.
15. **Reject scope expansion and weakened constraints.** Single-host and
    cross-node TP diffusion/omni preparation on NVIDIA GPUs are in scope.
    CPU/non-NVIDIA execution, interchangeable backends, training/fine-tuning,
    multi-model hosting/routing, unrelated service APIs, and general-purpose
    cluster orchestration require an explicit maintainer decision first. Never
    bypass validation, conceal unsupported behavior, weaken bounds/guarantees,
    or weaken a governing rule to accept a contribution.
16. **Write without hidden context and required four-part explanation.** Apply
    [repo-prose/SKILL.md](../.agents/skills/repo-prose/SKILL.md) to all changed
    prose, commit messages, PR descriptions, comments, and reports. Commit
    message bodies and PR descriptions must explicitly answer, in order:
    **(1) why the change is needed and why this approach; (2) what exactly
    changed (explicit before/after); (3) the claimed benefit or result
    (distinguishing expectation from measurement); and (4) the supporting
    evidence and material limitations.** Reject implicit, out-of-order, or
    unsupported explanations; scale length to the change.
17. **Discord contact line on PRs and issues.** Every PR and issue description
    ends after the technical explanation with `Discord: <username>` (no leading
    `@`) or `Discord: no username provided`. Agents state the opener's username
    (ask if unknown; never guess or use agent identity).

## Testing hierarchy

Every affected verification layer is mandatory; passing a lower layer never
substitutes for a higher one. Disclosing an unrun check does not excuse skipping
runnable CPU checks.

1. **CPU unit, offline-import, planning, schedule, and contract tests.** Run
   `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q` and
   `uvx ruff check hyperflare_diffusion_recipes/ tests/`. Verify recipe
   declaration modules import without GPU/PyTorch/Diffusers/Transformers/b12x,
   schedule and Philox math match references, `PreparedContract` and
   `OutputReadback` metadata validate, and invalid parameters are rejected
   without partial mutation. Avoid source-text-only checks or bypassing mocks.
2. **CUDA graph capture and eager Diffusers numerical parity tests.** Run the
   affected recipe CUDA suites on SM103/SM120/SM121 hardware covering
   zero-host-sync graph capture, replay determinism across seed/step updates,
   eager Diffusers/Transformers reference parity (text encoder, denoiser, VAE,
   vision encoder, omni text decoder), inactive-row isolation, disposable
   scratch poisoning, and allocation stability.
3. **Exported-core inspection and native serving qualification.** Recipe
   execution, weight-declaration, memory-planning, or frontend changes require
   `ignition-diffusion export`, `flare inspect` (confirming weights stay in
   `weights/` and do not leak into `initial-state.safetensors`), and live
   `flare run CORE` validation over `/v1/images/generations`, `/v1/images/edits`,
   `/v1/chat/completions` (for omni cores), and `/v1/models` on target hardware.
   Report missing hardware, checkpoints, or unrun checks explicitly.

Pure documentation and formatting edits require inspection and applicable CPU
checks; they do not require GPU or export runs.

## Review and acknowledgment

1. Inspect `git diff --cached`, resolve any principle violation, obtain any
   required graph-family approval, and complete all applicable verification
   layers.
2. Read the staged checklist (`git show :docs/design-review.md`) and prose skill
   (`git show :.agents/skills/repo-prose/SKILL.md`). When changing this file,
   stage the intended version before reviewing and acknowledging it.
3. Verify the final commit message body satisfies principle 16 independently of
   the diff. Do not add the acknowledgment until it passes.
4. Compute the first four lowercase hex digits of the SHA-256 digest of the
   staged checklist bytes:

   ```sh
   python3 - <<'PY'
   import hashlib, subprocess
   print(hashlib.sha256(subprocess.check_output(["git", "show", ":docs/design-review.md"])).hexdigest()[:4])
   PY
   ```

5. Add exactly one trailer in the final commit-message trailer block (separated
   from the body by a blank line):

   ```text
   Design-Signed-Off-By: <reviewer identity>; design-review=<four lowercase hex digits>
   ```

   Use the reviewing agent's name and model, or the human reviewer's identity.
   The trailer attests that you read the staged checklist and prose skill,
   reviewed the staged diff and commit message against every applicable
   principle, verified the four-part explanation order, found no unapproved
   violations, and disclosed validation and limitations accurately. **Never sign
   off on a change that violates a core principle**—refuse, report the concrete
   violation, and wait until resolved or explicitly owner-approved.

## Hook installation

Cloning carries `.githooks/` without activating it. Check activation on entering
a clone/worktree and after pulling changes (`git config --show-origin --get
core.hooksPath` and `git rev-parse --git-path hooks`). If no existing hooks need
preserving, activate with:

```sh
git config --local core.hooksPath .githooks
```

Otherwise integrate `.githooks/commit-msg` into the active hook setup without
overwriting it. The hook requires Python 3 and Git, rejects absent or mismatched
acknowledgments without printing the expected digest, and leaves the message
untouched. Local hooks can be bypassed with `--no-verify`; the acknowledgment is
an attention check, not proof of review.
