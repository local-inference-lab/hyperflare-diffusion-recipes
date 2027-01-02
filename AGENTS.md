# Working on Hyperflare Diffusion Recipes

Hyperflare Diffusion Recipes (`local-inference-lab/hyperflare-diffusion-recipes`)
holds Diffusers-based diffusion and multimodal omni model recipes, reusable
CUDA-graph-safe preparation components, and test suites for
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).
Repository layout:

- `hyperflare_diffusion_recipes/recipes/`: 13 model recipes across 15 checkpoints
  (`acestep_v15`, `cosmos3_super`, `cosmos3_t2i`, `flux2_klein`, `krea2`,
  `ltx25`, `minimax_h3`, `minimax_h3_image`, `moss_image` including
  `moss-image-sft` and `moss-image-base`, `qwen_image_21` including
  `qwen-image-2.1-turbo` and `qwen-image-2.1`, `qwen_image_edit`, `wan22_ti2v`,
  and `z_image_turbo`).
- `hyperflare_diffusion_recipes/components/`: reusable CUDA-graph-safe
  preparation components (`adapter`, `flow_matching`, `nv12`, `philox`,
  `preparation`, `qwen_vision`, `state_layout`, `mxfp8`, `nvfp4`, `omni_text`,
  `cosmos3_vision`).
- `hyperflare_diffusion_recipes/parameters.py`,
  `hyperflare_diffusion_recipes/cli.py`: offline-importable resolution and
  `STATE_ROWS` planning helpers, shared `DiffusionResolutionsParameters`, and
  the `ignition-diffusion` CLI entrypoint wrapping `ignition.cli.main(...)`
  from `NVIDIA/hyperflare-inference`.
- `tests/`: CPU unit, contract, and planning tests plus CUDA graph capture,
  Diffusers parity, and native `flare run` integration suites.
- `NVIDIA/hyperflare-inference` owns the Helios Rust runtime (`helios/`), `flare`
  and `flare-cli` binaries, `flare_heliopause` (`heliopause/`), and recipe-free
  core `ignition/` (including the 12 Helios-ABI modules in `ignition/components/`).

## Required setup, commit review, and prose rules

On entering a clone or worktree, and after pulling changes, read this file,
[docs/design-review.md](docs/design-review.md), and
[.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md). Enable
`.githooks/commit-msg` per
[hook installation](docs/design-review.md#hook-installation) while preserving
any active hooks, and complete the staged-diff review before every commit.

Apply [.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md)
to all documentation, comments, docstrings, names, errors, commits, PRs,
issue/review comments, plans, and agent reports. Every repository document has
one or both purposes: specifying architecture or instructing agents how to work
in the repository. Mark unimplemented specs `designed, not implemented`, state
support as present qualification, track unresolved recipe/component work in
[docs/TODO.txt](docs/TODO.txt), and never add defect reports, investigation
logs, run journals, or development audit/receipt/provenance bundles.

Every delegated task must include the resolved absolute path of
`.agents/skills/repo-prose/SKILL.md`, require the delegate to read and follow
it, and pass that requirement to further delegates. Review returned prose before
incorporating or publishing it.

## Required PR descriptions and contact

Every PR description (and commit body per
[design-review.md](docs/design-review.md)) must stand on its own without the
diff or conversation and answer four questions **in this exact order**:

1. **Why is this change proposed?** State the affected workflow, concrete
   defect/cost/missing capability, why it matters, and the
   dataflow/ownership/execution constraint making this approach valid.
2. **What exactly changed?** Name affected components and give an explicit
   before/after description of behavior, numerical, compatibility, and lifetime
   changes.
3. **What benefit or result is claimed?** Distinguish expectations from
   measurements; state headline comparisons, metric direction, scope, and
   limitations without attributing combined-stack gains to one PR.
4. **What evidence supports those claims?** Connect each material claim to
   tested behavior, baseline/reference, configuration, results, skipped checks,
   and concrete reproduction commands. Never invent evidence.

Keep a clear hierarchy (central design and principal risks before details; avoid
exhaustive file/buffer/test inventories), resolve internal shorthand and
stacked-PR dependencies, and omit empty process assurances ("reviewed", "ready
to ship"). Scale length to the change; fixed headings are not required.

End every PR and issue description after the technical explanation with a
contact line giving the opener's Discord username without a leading `@` (for
example `Discord: example_user`) or `Discord: no username provided`. Never omit
the line; an agent uses the person it acts for (asking when unknown, never
guessing or using its own identity).

## Scope, architecture, and boundaries

Hyperflare Diffusion Recipes prepares Diffusers-based diffusion and multimodal
omni checkpoints on NVIDIA SM103/SM120/SM121 GPUs through PyTorch, Diffusers,
Transformers, and FlashInfer/b12x into captured CUDA graphs served natively by
Helios. Both single-host and cross-node TP preparation are in scope. Every
contribution must address an explicit maintainer request, demonstrated defect,
measured performance/memory issue, or inaccurate documentation.

- **Non-negotiable boundaries:** Follow all seven architectural principles in
  [`NVIDIA/hyperflare-inference/docs/core-principles.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/core-principles.md):
  minimal domain-agnostic Helios primitives, Python prepares / Rust serves
  captured graphs (no Python callbacks, eager fallback, runtime compilation,
  recapture, host-device synchronization during capture/replay, or steady-state
  GPU allocation), declarative `PreparedContract` with shared runtime policy and
  no `supports_*`/`can_*` or hidden model allowlists, explicit
  state/lifetimes/unified DRAM budgets, direct SM103/SM120/SM121 +
  FlashInfer/b12x coupling, permanent backward model core compatibility, and
  explicit configuration. Reject unapproved scope expansion (CPU/non-NVIDIA
  backends, interchangeable backends, training/fine-tuning, multi-model
  hosting/routing, unrelated APIs, general cluster orchestration), weakened
  guarantees, unsupported abstractions/churn, and mock/source-text-only tests.
  Neither feature requests, passing tests, flags, temporary paths, nor design
  acknowledgments waive architectural invariants; recommend rejection rather than
  rescuing violations.
- **Diffusion and omni recipe boundaries:**
  - All diffusion domain math—stateless Philox Gaussian RNG, noise/sigma
    schedules, Euler or UniPC solvers, classifier-free guidance (CFG) and
    internal unconditional baseline synthesis, 2D/3D rotary embeddings, latent
    patchification, and VAE RGB uint8 conversion—must live inside recipe modules
    and captured `DIFFUSION_ENCODE` / `DIFFUSION_DENOISE` / `DIFFUSION_DECODE`
    graphs, never in Helios.
  - User-supplied `negative_prompt` is intentionally unsupported in Helios
    ([`docs/api.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md#image-generation-and-editing)).
    Undistilled CFG recipes synthesize their unconditional conditioning
    internally inside `DIFFUSION_ENCODE` and expose guidance strength through
    declared `core_parameters` (such as `guidance_scale` or `true_cfg_scale`).
  - Keep `recipe.py` and `parameters.py` free of GPU, PyTorch, Diffusers,
    Transformers, Triton, and `b12x` imports so CLI help, resolution, and memory
    planning run offline without a CUDA runtime.
  - Declare every weight group in `WeightDeclaration` and every numeric
    non-weight tensor with `CoreStorage` so weights serialize under `weights/`
    rather than leaking into `initial-state.safetensors`, and keep persistent
    arenas within Heliopause's 64 GiB per-blob publish limit.
  - Pure-diffusion recipes set `sampling_defaults=None` and `page_tokens=0`;
    omni recipes that also generate text declare verified `sampling_defaults`
    from the model card and share weights without duplication between text and
    diffusion graphs.
- **Repository boundaries:**
  - New captured-graph operation families or changed operation contracts require
    prior explicit approval from project owner Luke Alonso (`lalonso@gmail.com`).
  - Keep model-specific composition, checkpoint mapping, state layouts, and
    graph preparation in `hyperflare_diffusion_recipes/recipes/` and reusable
    diffusion/omni components in `hyperflare_diffusion_recipes/components/`.
    Core `ignition` in `NVIDIA/hyperflare-inference` stays recipe-free
    (`ignition/components/` holds only the 12 Helios-ABI modules). Do not add a
    dependency on `hyperflare_recipes`; keep this repository standalone.
  - Never read environment variables as feature toggles, tuning overrides, or
    debug switches; configuration lives in `RecipeParameters`, `config.toml`,
    CLI flags, or declared `core_parameters`
    ([CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md)).
    Test variables (such as `FLARE_BIN`, `FLARE_RUN_OMNI_SERVE_TEST`,
    `FLARE_RUN_QWEN_EDIT_SERVE_TEST`) must only gate tests and never alter code
    under test.

## CUDA kernel and model optimization authorship

Claude Opus, Fable, Sonnet, and Haiku models are not reliable for low-level
kernel changes in this project. Do not use them to design or implement low-level
CUDA kernels (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing model
fusion and GPU execution optimizations (projection packing, fused arithmetic,
stream overlap, scratch aliasing in optimized model paths), and do not
incorporate their generated changes to those mechanisms through another
contributor or agent. General PyTorch modeling, Diffusers/Transformers recipe
integration, checkpoint loading, frontend processing, preparation orchestration,
CLI work, tests, and documentation are permitted outside those restricted
mechanisms.

## Choose guidance by task

Read the guidance for every affected task before implementing or running work:

| Task | Required guidance |
|---|---|
| Set up `.venv`, export, or serve a diffusion or omni model | [README.md](README.md), [`flare` model preparation](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-preparation.md), and [`flare` CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md); [`direct-execution.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/direct-execution.md) for `--direct` fault reproduction |
| Add or change a diffusion/omni recipe, `RecipeParameters`, or shared component | [docs/design-review.md](docs/design-review.md), [`flare` model development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md), [`flare` preparation development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/preparation-development.md), and [`helios/model-contract.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/model-contract.md) |
| Diagnose or optimize GPU performance, scratch reuse, or fixed VRAM | [`flare` GPU performance work](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md) and [`flare` cross-model scratch planning](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/performance-work.md#cross-model-scratch-planning) |
| Change HTTP `/v1/images/*`, discovery, Helios runtime, core format, or core `ignition` | Work in [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) following its `AGENTS.md`, [`docs/api.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md), [`helios/model-contract.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/model-contract.md), and [`helios/manifest.md`](https://github.com/NVIDIA/hyperflare-inference/blob/main/helios/manifest.md) |

Sampling, chat-template, or prompt-renderer changes must satisfy
[`flare` sampling and frontend metadata](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#sampling-and-frontend-metadata)
and
[`flare` prompt renderers and checkpoint boundaries](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/model-development.md#prompt-renderers-and-checkpoint-boundaries).

## Build, export, and test

Synchronize the environment from the repository root (`pyproject.toml` resolves
`ignition[prepare]` from `NVIDIA/hyperflare-inference`, `flashinfer-python[b12x]`
from `local-inference-lab/flashinfer`, and upstream `diffusers`):

```sh
uv sync --extra test
.venv/bin/ignition-diffusion export MODEL --gpus 0
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
uvx ruff@0.15.8 check hyperflare_diffusion_recipes/ tests/
```

Serve exported cores with the native `flare` binary built from
`NVIDIA/hyperflare-inference` (`flare run CORE`). `ignition-diffusion debug-serve`
(native, `--direct`, or `--eager`) is strictly diagnostic—never use it for
production serving or comparative runtime benchmarks.

CUDA tests skip when no GPU is visible (`CUDA_VISIBLE_DEVICES=""`); native
serving integration tests skip unless `flare` is available via `FLARE_BIN` or
`PATH` and the suite's opt-in variable (such as `FLARE_RUN_OMNI_SERVE_TEST=1` or
`FLARE_RUN_QWEN_EDIT_SERVE_TEST=1`) is set; real-checkpoint parity tests skip
unless the pinned Hugging Face snapshot is cached locally. Always report skipped
tests as unrun checks.

When a correctness, fixed-VRAM, or performance deficiency appears in one recipe,
inspect shared components (`hyperflare_diffusion_recipes/components/`) and
equivalent paths across every affected recipe before scoping the fix. Track
recipe/component follow-ups in [docs/TODO.txt](docs/TODO.txt); core runtime,
Helios, Heliopause, Selene, Orbit, CLI, and packaging items belong in
`NVIDIA/hyperflare-inference`'s `docs/TODO.txt`.
