# infr docs

The index of everything under `docs/`. The project overview, install steps and
headline numbers are in the root [`README.md`](../README.md); these pages are
the deeper reference.

## How these docs are organized

- **A topic has one owner.** Facts, measurements, decisions and declined ideas
  live in the doc that owns the topic; other docs link to it. They do not live
  in the backlog or in a plan.
- **`backlog/` holds only open work**, one file per item: what was raised and
  not done, and the decisions waiting on the owner. A shipped or closed item is
  deleted, not annotated; `git log` is the history.
- **A plan is deleted when it ships.** What it left undone goes to the backlog,
  what it established goes to the owning reference doc, and its line in
  `plan/README.md` is marked done without a link. A reference doc does not
  depend on a plan's slice ids.
- **Device pages are owned by the machine they describe.** Only that machine
  edits a page under `perf/devices/`, only a measurement from it goes there, and
  the pages hold perf data only (see `perf/README.md`).
- **A dated account keeps the names of its day.** A paragraph or table that
  records a run (a date, sha or driver with its command) spells settings as they
  were then; live instructions and reference follow a rename.
- **Moves are kept apart from content edits.** A move-only commit changes no
  wording; links and indexes are updated in the same commit.

Where things live: `contributing/` (project-wide commands, workflow, engineering
rules, and lessons learned linked from `AGENTS.md`), `models/` (one doc per
model family and the recipe for a new one), `backends/` (the Vulkan, CPU, Metal,
and integrated-GPU pages), `perf/` (measurements, benchmarking and the
per-device pages), `internals/` (machinery shared across backends), `testing/`
(the tolerance gate, fixtures, oracles, CI), `plan/` (plans still to build) and,
at the top level, `setup.md`, `architecture.md`, `config.md`, `kernel-tuning.md`
(with `kernel-tuning/`), `server.md` (user-facing reference) and
`sponsoring.md`.

## When something fails

- [known-issues.md](known-issues.md): faults in compilers, build tools, CI
  runners, drivers, operating systems and dependencies that we meet and cannot
  fix here.

## Getting started

- [setup.md](setup.md): build and run infr on Linux, macOS and Windows,
  including prerequisites, picking a GPU (an iGPU too) and running the tests.
- [feature-gates.md](feature-gates.md): Cargo feature flags across the
  workspace, pure CPU-only builds (`--no-default-features`), and the internal
  `vulkan_backend`/`metal_backend` cfgs.
- [screenshots.md](screenshots.md): terminal screenshots of `infr launch`,
  `infr pull`, and interactive `infr run` sessions.
- [config.md](config.md): the configuration reference, covering the layers
  (defaults, config file, `INFR_*` env, CLI flags) and what each section tunes.
- [kernel-tuning.md](kernel-tuning.md): the Vulkan kernel tuning parameters (hub
  and per-area docs under `kernel-tuning/`), how their values resolve, and
  `infr tune`.
- [server.md](server.md): the HTTP server reference, covering routes, request
  fields, tokenization, `logprobs`, status codes, authentication, `/metrics` and
  `/status`.
- [systemd.md](systemd.md): Linux socket activation, the user units under
  `pkg/systemd`, and the Unix-socket `Host` check.
- [architecture.md](architecture.md): the whole-system shape, with the seams,
  the crate layout, the CLI surface and the standing risks.

## Models

- [models/README.md](models/README.md): the full 85-architecture support matrix
  with CPU, Vulkan, and Metal coverage and per-family links.
- [models/adding-an-architecture.md](models/adding-an-architecture.md): the
  step-by-step recipe for adding a model architecture.
- [models/bitnet.md](models/bitnet.md): BitNet b1.58, `bitnet` and Microsoft's
  `bitnet-b1.58`: what differs and what each is checked against.
- [models/qwen35.md](models/qwen35.md): Qwen3.5 / Qwen3.6 / Qwen3.8-27B, the
  gated-DeltaNet hybrid.
- [models/qwen4exp.md](models/qwen4exp.md): Qwen4-35B-A3B and Qwen3.8-Flash-Next
  (`qwen4exp`), gated-DeltaNet + QSA + PLE + hyper-connections.
- [models/deepseek.md](models/deepseek.md): the DeepSeek family port, V1 to V3.2
  (stages 0-3); V4 is in deepseek-v4.md.
- [models/deepseek-v4.md](models/deepseek-v4.md): `deepseek4` (V4-Flash and
  V4-Pro): status, what a layer computes, the contracts the emit keeps.
- [models/deepseek-v4-oracle.md](models/deepseek-v4-oracle.md): the llama.cpp
  oracle for DeepSeek V4 and what it found.
- [models/deepseek-v4-prefill.md](models/deepseek-v4-prefill.md): DeepSeek V4
  batched and layer-major prefill.
- [models/diffusion-gemma.md](models/diffusion-gemma.md): DiffusionGemma block
  text-diffusion on the unified seam.
- [models/gpt-oss.md](models/gpt-oss.md): OpenAI gpt-oss-20b / 120b, what runs,
  how it was compared with llama.cpp and what refuses.
- [models/mtp.md](models/mtp.md): multi-token prediction (`qwen35`) and unified
  speculative decoding (`SpecChat` for draft models, `eagle3`/`dflash`/
  `gemma4-assistant`, and `--spec-ngram`) across CPU, Vulkan, and Metal.
- [models/bonsai.md](models/bonsai.md): Prism ML's Bonsai models, the fork's
  weight formats and the `prism.hadamard` contract, as built and checked.

## Backends

- Vulkan is the default backend on Linux and Windows: the CLI picks the first
  discrete Vulkan GPU unless `--dev` or `INFR_DEV` says otherwise. Its tuning is
  in [kernel-tuning.md](kernel-tuning.md); its performance analyses are the
  `perf/vulkan-*.md` docs, indexed in [perf/README.md](perf/README.md).
- Metal is the default backend on macOS (where `infr-vulkan` is not built),
  selectable explicitly with `--dev metal`, `INFR_DEV=metal` or
  `[device] dev = "metal"`; see below.
- [hardware-features.md](hardware-features.md): hardware features, extensions,
  and ISA tiers across Vulkan, Metal, and CPU — support status, target hardware,
  tuning flags, and testing status.
- [backends/vulkan.md](backends/vulkan.md): the Vulkan GPU backend
  (`infr-vulkan`) architecture — capability probing, BDA arenas and UMA
  placement, submit/work-bound splitting, decode replay, shaders, tuning, and
  multi-GPU.
- [backends/cpu.md](backends/cpu.md): the CPU reference and production backend
  (`infr-cpu`) — zero-copy mmap and bounded arena paging, SIMD tiers and the
  `CAPPED` bit-identity contract, `Q8`/`Q8x32` outlier splitting, `SpinPool`,
  and prefill cache blocking.
- [backends/metal.md](backends/metal.md): the Apple GPU backend (`infr-metal`)
  architecture and its decode-parity campaign.
- [backends/igpu.md](backends/igpu.md): the integrated-GPU correctness campaign,
  covering UMA and the per-submit watchdog fix.

## Performance

- [perf/README.md](perf/README.md): the performance index, covering results,
  benchmarking, the optimization playbook, kernel coverage, per-device pages and
  the per-topic analyses. Start there.
- [perf/results.md](perf/results.md): find your GPU in its Devices table, which
  links the per-device numbers.
- [perf/benchmarking.md](perf/benchmarking.md): how to produce the numbers
  yourself with `infr bench` and `infr compare`.
- [perf/kernel-optimization-loop.md](perf/kernel-optimization-loop.md): the
  continuous five-step kernel, shader, and runtime optimization loop (audit,
  batch plan, light-gated slices, end-of-plan full gate and ABBA benchmarks,
  repeat).

## Testing

- [testing/gpu-tolerance.md](testing/gpu-tolerance.md): how a GPU is held to the
  CPU reference, with its metrics, per-model tolerances, and focused sub-docs
  under `testing/gpu-tolerance/`.
- [testing/synthetic-models.md](testing/synthetic-models.md): the rules for fake
  in-repo GGUF fixtures that stand in for real models.
- [testing/reference-implementations.md](testing/reference-implementations.md):
  the gitignored `ref/` oracle checkouts and the Python environments that run
  them.
- [testing/ci-matrix.md](testing/ci-matrix.md): the three-platform CI matrix and
  the traps to know before editing the workflow.

## Internals

- [internals/disk-streaming.md](internals/disk-streaming.md): tiered weight
  paging (VRAM, DRAM, disk) for models that do not fit.
- [internals/cpu-activations.md](internals/cpu-activations.md): the CPU int8
  activation quantization and the first-token defect it fixed.
- [internals/int8-activations.md](internals/int8-activations.md): the GPU int8
  activation quantization (`quant_q8`, outlier split, two-code `-DLO`, and f16
  subnormal scales).
- [internals/math.md](internals/math.md): `infr_core::math`, the correctly
  rounded math functions that give the same bits on every platform.
- [internals/dispatch.md](internals/dispatch.md): how the Vulkan backend cuts a
  forward into submits under the watchdog and the work budget.
- [internals/infr-plat.md](internals/infr-plat.md): the platform seam, the one
  crate allowed to touch the operating system directly.
- [internals/model-formats.md](internals/model-formats.md): how safetensors and
  EXL3 model directories are read and run.
- [internals/shader-guidelines.md](internals/shader-guidelines.md): the eight
  Vulkan shader rules for performance, portability, occupancy and determinism,
  and the gaps found on one backend to look for on the others.
- [internals/vulkan-memory.md](internals/vulkan-memory.md): who allocates Vulkan
  memory, and what was decided about it.

## Plans and backlog

- [plan/README.md](plan/README.md): the plans, one file per plan, grouped by
  track, in build order within each.
- [backlog/](backlog/README.md): open work only, one file per item: what was
  raised and not done, with the reason, plus decisions waiting on the owner.

## Contributing

Guides for everyone working on `infr` (people and agents alike):

- [contributing/commands-and-tests.md](contributing/commands-and-tests.md):
  `infr` command reference, profiling (`INFR_PROF_*`), `infr compare` modes,
  tolerance gate, and shell/local GPU test rules.
- [contributing/workflow-and-delivery.md](contributing/workflow-and-delivery.md):
  branch and `CHANGELOG.md` rules, light/full gates, cross-machine
  orchestration, memory placement, pull request rules, and performance-claim
  reporting.
- [contributing/engineering-rules.md](contributing/engineering-rules.md): work
  priorities, accuracy/performance/kernel rules, `ref/` oracle references,
  naming (`INFR_*`, shaders, `exp_`), file size, and splitting/moving code.
- [contributing/lessons-learned.md](contributing/lessons-learned.md): hard-won
  lessons on correctness verification, builds/scripts, CI, the tolerance gate,
  and timings.

## Sponsoring

- [sponsoring.md](sponsoring.md): the hardware the project lacks, what each
  piece unblocks, and how to sponsor.
