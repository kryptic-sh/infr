# 50 — Metal kernel speed, KV parity, and segmented benchmarks

**Status:** not started (2026-12-25): S0 can land via CI without a Mac; S1–S5
wait on real Apple Silicon hardware

## Goal

Bring the Metal backend (`crates/infr-metal`) onto the shared segmented
benchmark seam, establish fresh Apple Silicon performance numbers against
llama.cpp's Metal backend (including 16k and 32k depth), and work through the
measured prefill and quantized-KV speed levers in priority order.

### Boundaries with Plans 39 and 48

- **[Plan 39](39-metal-parity-through-ci.md)** owns CI-verifiable correctness
  and feature parity on GitHub's `macos-15` paravirtual Metal runner (kernel
  compilation, CPU-reference logit parity, whole-model checks, host mappings,
  and missing format/op coverage).
- **[Plan 48](48-shader-guidelines-rollout.md)** focuses on Vulkan shaders. Plan
  50 takes over the hardware-gated Metal follow-ups (`metal-kv-quant-prepass`
  and `metal-prefill-levers`) previously noted in Plan 48 S12.
- **Plan 50** owns benchmark-runner infrastructure prep (S0, CI-verifiable) and
  hardware-gated performance, timeout calibration, quantized-KV prefill
  evaluation, and Apple Silicon architecture levers (S1–S5) that cannot be
  measured on the paravirtual CI device.

## Gap matrix and dependencies

| Area                   | Open gap                                                                              | Hardware / dependency                                  | Slice |
| ---------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------ | ----- |
| Segmented bench runner | Metal benches run on host clock without GPU-time segmentation or bypass guard         | None — CI-verifiable via `.github/workflows/metal.yml` | S0    |
| Perf sweep & timeouts  | Only July 2026 M3 Pro table exists; no device page, no `results.md` row, no Mac probe | Real Apple Silicon Mac; **must precede S2–S5**         | S1    |
| Prefill GEMM tile      | Prefill ran at 0.80–0.92× llama.cpp (~53% of f16 `simdgroup_matrix` peak)             | Depends on S1 + Xcode shader profiler                  | S2    |
| Quantized KV prefill   | `Q4_1`, `Q5_0`, `Q5_1` take f16 prepass (~3× slower in decode; prefill unmeasured)    | Depends on S1; measure d16k/d32k first                 | S3    |
| Int8 activation path   | `i8_dot: false`, `coopmat_i8: None`; all quantized GEMV/GEMM run float                | Depends on S1; audit hardware + llama.cpp first        | S4    |
| Metal 4 tensor ops     | `has tensor = false` on M3; M5+ hardware capability path not wired                    | M5+ Apple Silicon hardware                             | S5    |

## Ordered slices

### S0 — Pre-Mac bench-runner prep (CI-verifiable)

Unify bandwidth-reporting helpers and move GPU-time segmentation onto the shared
seam so Metal benches get the same watchdog-safe runner and bypass guard as
Vulkan, verifiable on CI before a Mac is available.

- **Targets:**
  - `crates/infr-vulkan/tests/bandwidth_probe.rs` and
    `crates/infr-vulkan/tests/interconnect_probe.rs` (replace custom `gbs`
    helpers with `infr_testkit::bench::gbps`)
  - `crates/infr-vulkan/src/bench.rs` → `crates/infr-core` (move `segment_cut`
    into `infr-core` so both Vulkan and Metal share one segmentation policy)
  - `crates/infr-metal` (segmented runner over `infr_testkit::bench` policy
    reporting GPU time per segment, wired into `tests/gemv_bw.rs`,
    `tests/moe_bw.rs`, `tests/deltanet_bw.rs`, and `tests/dispatch_overhead.rs`)
  - Metal bypass guard test (mirroring `crates/infr-vulkan/tests/bench_seam.rs`,
    verified to fail on a planted raw bench)
  - `.github/workflows/metal.yml` (verify Metal bench targets and guard pass on
    the macOS CI runner)
- **Verification:**
  - Workspace unit/integration tests pass; bypass guard is seen to fail on a
    planted raw Metal bench before passing on the real tree.
  - `.github/workflows/metal.yml` passes cleanly on `macos-15`.
- **Tracks:** [`metal-bench-runner`](../backlog/metal-bench-runner.md).

### S1 — Fresh Apple Silicon perf sweep & timeout calibration

Establish an authoritative, reproducible Apple Silicon baseline and measure real
macOS compute timeout limits before tuning any Metal kernel. **Must precede
S2–S5.**

- **Targets:**
  - New device page `docs/perf/devices/<mac>.md` (following
    `docs/perf/README.md` and Plan 40/44 provenance rules)
  - `docs/perf/results.md` (add Metal rows)
  - `docs/backends/metal.md` (remove the stale 2026-07-05 table and its
    provenance note once fresh numbers land)
  - Metal equivalent of `crates/infr-vulkan/tests/dispatch_budget_probe.rs` to
    calibrate macOS compute timeouts and validate the S0 segmented-runner budget
- **Verification:**
  - Run `infr compare --sweep --dev MTL0` plus the Plan 40 / Plan 44 standard
    set against llama.cpp Metal, including 16k and 32k depth cells, recording
    both tools' raw `t/s`.
  - Record measured macOS compute timeout budget and verify the S0 runner stays
    safely underneath it.
- **Tracks:** [`metal-perf-sweep`](../backlog/metal-perf-sweep.md),
  [`dispatch-seam-unknowns`](../backlog/dispatch-seam-unknowns.md).

### S2 — Metal prefill GEMM tile (`linear_*_cmm` / `_hmm`)

Close the prefill gap against llama.cpp's Metal `mul_mm` kernels (historically
0.80–0.92× at ~53% of f16 `simdgroup_matrix` peak).

- **Targets:**
  - `crates/infr-metal` `linear_*_cmm` and `linear_*_hmm` Metal shaders, tile
    staging, and dispatch selection in `crates/infr-metal/src/policy.rs` /
    `crates/infr-metal/src/exec.rs`
- **Verification:**
  - Profile `linear_*_cmm` and `_hmm` with Xcode's per-line shader profiler
    side-by-side against `ref/llama.cpp/ggml/src/ggml-metal` `mul_mm` before
    editing.
  - CPU-reference tolerance parity on all touched formats and shapes.
  - Before/after prefill A/B (`pp512`, `pp2048`, and depth turns) recorded on
    the Mac device page.
- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).

### S3 — In-kernel quantized KV prefill (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`)

Evaluate in-kernel dequantization in Metal's `attnflash2` prefill path against
the current f16 prepass for `Q4_1`, `Q5_0`, and `Q5_1` (and `Q4_0` where not
already inline). Turbo KV formats are explicitly out of scope (they degrade
small models on every backend).

- **Targets:**
  - `crates/infr-metal` `attnflash2` kernels and `MetalCfg` switch (off by
    default unless measurements justify flipping it; replaces an existing GPU
    path)
- **Verification:**
  - Measure `attnflash2` in-kernel dequant vs f16 prepass at `d16384` and
    `d32768` first; only keep the kernel path if it beats the prepass.
  - Do not build an in-kernel decode path unless a separate measurement shows it
    beats the prepass (on Vulkan RX 7900 XTX, `kv.inline_decode` ties the
    prepass at best).
  - Tolerance parity across all quantized KV dtypes.
- **Tracks:** [`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md).

### S4 — Metal int8 activation path evaluation

Determine whether Apple Silicon hardware instructions make quantized int8
activations beat Metal's float dequant path for GEMV/GEMM.

- **Targets:**
  - Audit of Apple Silicon instruction support and
    `ref/llama.cpp/ggml/src/ggml-metal`
  - Only if measurements beat float: int8 activation kernels and policy wiring
    in `crates/infr-metal/src/policy.rs`
- **Verification:**
  - Documented audit and microbenchmark comparison against the float path; if
    float wins, record the declined result in `docs/backends/metal.md` and close
    the item without adding dead kernels.
- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).

### S5 — Metal 4 tensor operations (M5+)

Add a capability-gated Metal 4 tensor-operations GEMM path for M5+ Apple Silicon
while keeping the `simdgroup_matrix` GEMM as the fallback for earlier chips.

- **Targets:**
  - `crates/infr-metal/src/policy.rs` (capability detection and path selection)
  - Metal 4 tensor GEMM shaders and pipeline wiring in `crates/infr-metal`
- **Verification:**
  - Verified fallback to `simdgroup_matrix` on pre-M5 hardware and CI
    paravirtual Metal.
  - Tolerance parity and prefill/decode A/B on M5+ hardware.
- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).
