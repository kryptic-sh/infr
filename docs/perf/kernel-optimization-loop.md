# Kernel optimization loop

The continuous five-step workflow for optimizing Vulkan GLSL shaders, Metal MSL
shaders, CPU SIMD kernels, and `infr` host/runtime code in focused batches. Read
this before starting a performance optimization wave, alongside
[playbook.md](playbook.md) (exclusive device access, bottleneck taxonomy,
single-lever profiling, and dead ends) and [benchmarking.md](benchmarking.md)
(`infr bench` / `infr compare` flags and workloads).

Two invariants hold throughout every wave:

- **Exclusive device access:** run builds, tests, profiles, and benchmarks
  serially, one at a time ([playbook.md](playbook.md)).
- **Accuracy first:** never widen a tolerance bound to fit a speedup. Every
  change stays bit-identical or passes the three accuracy gates
  ([engineering-rules](../contributing/engineering-rules.md#what-to-work-on)).

## Step 1 — Audit

Review the full performance surface to identify gaps and optimization
opportunities before writing code. Start from the gaps already found on one
backend
([shader-guidelines.md](../internals/shader-guidelines.md#9-gaps-found-on-one-backend-to-look-for-on-the-others)),
then cover:

- **Vulkan GLSL shaders** (`crates/infr-vulkan/shaders/`) against
  [shader-guidelines.md](../internals/shader-guidelines.md) (subgroup-first
  reductions, coalesced wide loads, scalar-base BDA, dispatch and barrier
  amortization, occupancy and specialization, deterministic math, measured
  hardware choices, and single-body `#ifdef` parity).
- **Metal MSL shaders** (`crates/infr-metal/shaders/`) for kernel coverage,
  memory access patterns, and decode/prefill parity.
- **CPU SIMD kernels** (`crates/infr-cpu/`) for blocking, vectorization, and
  quant-format coverage.
- **Host and runtime code** across `infr` (graph emit, command recording,
  staging, memory allocation/paging, and serving paths).

Ground the audit in measurements:

- Per-op GPU profiles (`INFR_PROF_OPS=1`, `INFR_PROF_OP_SHAPES=1`, plus
  `INFR_SEAM_REPLAY=0` for decode op times), host stage timings
  (`INFR_PROF_STAGES=1`), and CPU profiles (`samply`; see
  [benchmarking.md](benchmarking.md)).
- Comparisons via `infr compare` against upstream `llama.cpp` (`ref/llama.cpp`),
  the Bonsai fork (`ref/llama.cpp-bonsai` for Prism ML Bonsai models), and any
  other compared inference engine. Prioritize the biggest gaps and deep-context
  workloads.

## Step 2 — Plan

Write a batch optimization plan under `docs/plan/<kebab-name>.md` and list it in
[docs/plan/README.md](../plan/README.md):

- Break the wave into ordered, focused slices — one clear lever, kernel family,
  or host path per slice.
- Sequence prerequisites and refactors first so later slices do not re-test
  moving ground.
- Expose new GPU kernel variants, tile geometries, split-K or chunking policies,
  and dispatch thresholds through `crates/infr-vulkan/src/tuning/` rather than
  hardcoding them to one device class, keeping safe defaults for untested GPUs.

## Step 3 — Land slices with light gates

Implement and land each slice sequentially:

- Run each slice through a coder agent and an independent reviewer agent until
  there are zero blockers and zero nits.
- Verify each intermediate slice with **light gates only** so the batch moves
  quickly without running redundant full-workspace and GPU suites on every
  intermediate slice:
  - Formatting: `cargo fmt --all -- --check`
  - Scoped clippy on the touched crates (for example
    `cargo clippy -p <crate> --all-targets --locked -- -D warnings`, plus
    feature- or target-gated checks when touching those paths)
  - Targeted unit tests for the touched crates
    (`cargo nextest run -p <crate> --locked` or `cargo test -p <crate>`)
  - Shader token snapshots: refresh with `INFR_TEST_TOKENS_UPDATE=1` and verify
    snapshot parity whenever shader tokens change.
- **Targeted perf check before flipping defaults:** for a direct performance
  change (a new kernel, fusion, or tuning parameter whose default is being
  enabled or raised), run a short targeted ABBA check on its affected shape(s)
  before setting it as default, even while the full-matrix sweep is deferred to
  Step 4. This keeps defaults backed by measurement without blocking on a full
  sweep.
- **Record the slice's speed:** once it has landed, put the new infr figures of
  the cells it touches on the card's page ([README.md](README.md#device-pages),
  "After a slice"). llama.cpp is not run again until Step 4.

## Step 4 — End-of-plan full gate, GPU parity, ABBA benchmarks & per-device doc update

Once **all** slices of the plan are landed, run the full verification and
measurement pass once for the whole wave:

1. **Full workspace gate:** run `cargo fmt --all -- --check`,
   `cargo clippy --workspace --all-targets --locked -- -D warnings`, and
   `cargo test --workspace` (or `cargo nextest run --workspace --locked`), along
   with the remaining workspace checks CI runs (feature-matrix clippy, intra-doc
   links, `cargo audit`, and `cargo machete`; see `AGENTS.md`).
2. **GPU parity and tolerance checks:** run the GPU seam tolerance suite
   serially on the target device (`INFR_DEV=<dev>`, `INFR_TEST_REQUIRE_MODELS=1`
   so missing models fail instead of skipping; see
   [gpu-tolerance.md](../testing/gpu-tolerance.md)).
3. **ABBA performance benchmarks:** warm up the GPU, then run alternating ABBA
   timings (baseline commit vs. new build, built in separate target directories
   so cargo cannot reuse stale artifacts) to measure the net speedup without
   thermal or clock-ramp bias. Run `infr compare` against `llama.cpp`, the
   Bonsai fork (`--llama-bench` built from `ref/llama.cpp-bonsai` for Bonsai
   models), and any other compared inference engine across the tested model set
   (shallow and at depth).
4. **Update per-device and topic docs:**
   - Update the per-device page under `docs/perf/devices/<card>.md` (edited only
     by the machine that owns the card) with the latest summary tables (lagging
     cells above, winning cells below) and its bullet-only `Runs` provenance
     list, replacing superseded rows in place. Device pages hold only the latest
     state — no old perf history and no dated A/B sections (see
     [README.md](README.md)).
   - Record tuning evidence, parameter behavior, and technical findings in the
     owning topic doc (such as [kernel-tuning.md](../kernel-tuning.md) or
     `docs/perf/vulkan-*.md`).
5. **Retire the completed plan:** move any small leftover items to
   `docs/backlog/`, delete the plan file, and mark its line done without a link
   in [docs/plan/README.md](../plan/README.md).

## Step 5 — Repeat

Start a fresh full audit of all Vulkan shaders, Metal shaders, CPU SIMD kernels,
and host/runtime code against the new baseline to plan the next optimization
wave.
