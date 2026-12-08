# infr docs

Design docs, backend architecture, performance playbooks, and campaign logs for
the `infr` inference engine. The top-level project overview lives in the root
[`README.md`](../README.md); everything here is deeper reference.

## Using infr

- [setup.md](setup.md) — setting up on Linux, macOS and Windows: prerequisites
  per OS (Rust, `glslc`, a GPU driver, MSVC Build Tools on Windows), building,
  picking a GPU including an iGPU, running the tests, and where the platforms
  differ.

- [config.md](config.md) — the configuration reference: the four layers
  (defaults < config file < `INFR_*` env < CLI flags) and their precedence, the
  TOML file format and lookup order, `--set`, and a per-section walkthrough of
  what is tunable. Start here before reaching for an `INFR_*` variable.
- [kernel-tuning.md](kernel-tuning.md) — the Vulkan kernel tuning parameters:
  how `family.param` values resolve (generic default, table rows, tuning file,
  config, `INFR_TUNE`, `--set`), ladder values, `queue.family` and `infr tune`.

## Performance

Everything performance-related lives under **[perf/](perf/README.md)** — start
at that index. It holds:

- [perf/results.md](perf/results.md) — the index: what a row means, how to rerun
  a sweep, one summary per device. The full tables are
  [perf/devices/](perf/devices/), one file per device (an RX 7900 XTX on RADV so
  far), with per-row footnotes for each kernel slice that moved a column.
- [perf/benchmarking.md](perf/benchmarking.md) — how to produce them:
  `infr bench` / `infr compare --sweep` against `llama-bench`, per-op GPU
  profiling, shape-itemised buckets, CPU `samply`.
- [perf/playbook.md](perf/playbook.md) — the optimization method and the
  recorded dead ends. Read before starting a perf slice.
- [perf/kernels.md](perf/kernels.md) — cross-backend fast-kernel coverage (24/24
  quant formats on CPU / Vulkan / Metal) and each backend's decode strategy.
- [perf/cpu.md](perf/cpu.md) — the CPU backend's perf notes and results.
- [perf/vulkan-review.md](perf/vulkan-review.md) — multi-vendor review: what is
  RDNA3-tuned versus portable, and the per-vendor gaps.

## Backends

- [backends/metal.md](backends/metal.md) — Apple GPU backend (`infr-metal`)
  architecture: the `DEC16` decode kernels, decode-parity campaign, multi-slot
  serve, native-read KV, MTP, and the replay-tape correctness fix.
- [backends/igpu.md](backends/igpu.md) — integrated-GPU correctness campaign
  (AMD APU / Intel iGPU / Strix Halo class): the UMA heap-table insight, the
  per-submit watchdog root-cause + submit-splitter fix, and the model survey.
  Correctness done; iGPU perf is `backlog.md` B99.

- [testing/gpu-tolerance.md](testing/gpu-tolerance.md) — how a GPU is held to
  the CPU reference: the teacher-forced comparison, its metrics, the per-model
  tolerance table, the bugs it catches and the ones it cannot see.

## Models & architectures

- [models/qwen35.md](models/qwen35.md) — Qwen3.5 / Qwen3.6 (`qwen35`): the
  gated-DeltaNet linear-attention + full-attention hybrid, and the interleaved
  q+gate trap.
- [plan/33-qwen38-support.md](plan/33-qwen38-support.md) — Qwen3.8 support plan.
  One release name, three archs: the dense 27B is `qwen35` and may already run,
  the 2.4T is `qwen35moe`, and Flash-Next is a net-new `qwen4exp`
  (hyper-connections, n-gram PLE, block-sparse QSA) that reuses DeepSeek V4's
  compressed-KV machinery.
- [models/diffusion-gemma.md](models/diffusion-gemma.md) — DiffusionGemma design
  for the unified seam: block text-diffusion, the canvas denoise graph, and
  self-conditioning.
- [models/mtp.md](models/mtp.md) — multi-token prediction (MTP) speculative
  decoding for qwen35's single NextN head (issue #33). Built, then **parked**:
  `INFR_MTP=1` is ignored; the doc says why and keeps the design record.
- [models/deepseek.md](models/deepseek.md) — the DeepSeek family port plan (V1 →
  V2/V3 → V3.2 → V4), staged around the fact that only the first two stages have
  a model small enough to develop against. Stages 0-3: V2/V3 (`deepseek2`, which
  is also what published V3.2 files declare) and the V3.2 indexer path
  (`deepseek32`, synthetic fixtures only) generate. Stage 4 is
  [models/deepseek-v4.md](models/deepseek-v4.md).
- [models/deepseek-v4.md](models/deepseek-v4.md) — Stage 4 of the DeepSeek plan,
  `deepseek4` (V4-Flash / V4-Pro): the per-slice account of the ratio-0, HCA and
  CSA tiers (all generate on the CPU backend), hash routing, batched and
  layer-major prefill, the compressed-KV state machine, and the V4-only open
  questions. The tier design and oracle numbers are also in
  [plan/09](plan/09-deepseek-v4-compressed.md).

- [models/adding-an-architecture.md](models/adding-an-architecture.md) — the
  step-by-step recipe for adding a model architecture: dump, diff against a
  family infr runs, declare, load, graph, verify against the oracle.

## Roadmaps & history

- [plan/](plan/00-index.md) — the phase plans: new model families, streaming for
  any model size, pager eviction. One file per phase, indexed in `00-index.md`.
- [architecture.md](architecture.md) — the whole-system shape in one place: what
  shipped against the original MVP, the seams, the crate layout, the CLI surface
  and the standing risks.
- [internals/disk-streaming.md](internals/disk-streaming.md) — tiered weight
  paging (VRAM → DRAM → disk): phases 0–3 landed and engage automatically when a
  model does not fit; phase 4 (Metal) unbuilt; open items in `backlog.md`
  B35/B36.
- [plan/34-training.md](plan/34-training.md) — LLM training support plan (not
  yet built).

## Testing & CI

- [testing/synthetic-models.md](testing/synthetic-models.md) — plan to give
  every architecture a fake in-repo GGUF fixture, so real multi-GB models can be
  deleted without losing coverage. Why token-hash goldens are not portable, why
  a golden must be blessed against an external oracle, and which archs are dark
  today.
- [internals/infr-plat.md](internals/infr-plat.md) — the platform seam, as
  shipped: `infr-plat` owns every direct use of an operating system (file locks,
  positional IO, memory query, signals, process liveness, config/cache dirs,
  interruptible stdin), and a test forbids any other crate from depending on
  `libc` or `windows`. Read it before adding platform-specific code.
- [testing/reference-implementations.md](testing/reference-implementations.md) —
  the gitignored `ref/` checkouts (llama.cpp, transformers, diffusers, MLX,
  ExLlamaV3, stable-diffusion.cpp) that are the oracles, and how to recreate the
  Python environments that run them.
- [testing/ci-matrix.md](testing/ci-matrix.md) — the three-platform CI matrix,
  as shipped: what runs natively on Linux, macOS and Windows, which jobs stay
  single-platform and why, and the `target-cpu=native` and `msvc`-vs-`gnu` traps
  to know before editing the workflow.

## Audit

- [backlog.md](backlog.md) — triaged work that is deliberately not done, with
  why (blocked on hardware, scoped out, or declined), plus withdrawn findings
  recorded so they are not rediscovered. The whole-tree correctness reviews that
  used to live in `code-review.md` were folded into it on 2026-08-03 and that
  file deleted: the re-verified findings are B19–B26, and the reviews' cleared /
  hardening / coverage lists are B27–B29. The 2026-07-21 module audit
  (`audit.md`) was retired the same way on 2026-11-10: its four deferred
  findings are B98.
