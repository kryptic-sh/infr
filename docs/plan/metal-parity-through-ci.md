# Metal and macOS: parity, op fusions, and kernel speed

**Status:** in progress. Part 1 (parity, checked by CI without a Mac): S1, S4 to
S6 and S9 to S21 are built and their tests pass in the macOS CI job since
2027-01-01 (`91554a7c8`); S2's gate, most of S3, S7's `cargo doc`, S8 and the
leftovers under "Built, with something left" are open. Part 2 (op fusions) and
Part 3 (speed) are not started, except for the tuning the DiffusionGemma plan
and contributors brought in between.

## Why

CI's `macos-15` runner has a real Metal device ("Apple Paravirtual device"), so
a Metal kernel can be written without a Mac and still be checked: correctness
yes, speed no.

**What CI can prove:** that a kernel compiles, that its output matches the CPU
reference within a stated bound, that a whole small model's logits match, that a
host-side mapping (an error status, a name table) is right. **What it cannot:**
timings, counter sampling, occupancy, watchdog behaviour, memory pressure, Metal
4 tensor ops, and anything the paravirtual device caps differently from real
Apple silicon. A kernel that needs more threads per threadgroup than the runner
allows is not tested there: the executor falls back, so a green test may have
run the fallback. Route assertions make that visible, and
`docs/backends/metal.md` lists the runner's 20 SHORT kernels.

## Decided by the owner (2026-12-13)

- **Defaults.** A GPU kernel that replaces a host fallback lands ON by default
  once it passes parity. It lands OFF by default only when it replaces another
  GPU kernel, and the switch stays so users can try it. This puts on: the Q2_K,
  Q3_K and Q5_K gather kernels and S10 (each replaces a refusal), S11 to S15,
  S17 and S18, and in S16 the `RmsNormAdd` half (it replaces a host loop). It
  puts OFF by default S16's plain-`Rope` half, which replaces the static
  `rope_f32` GPU dispatch with a taped one; its switch stays for users to try.
- **Whole-model check.** It runs on pushes to `main`, in `ci.yml`'s macOS job.
- **Bandwidth probes.** `tests/gemv_bw.rs`, `deltanet_bw.rs`, `moe_bw.rs` and
  `dispatch_overhead.rs` move out of the default macOS job into the dispatch
  workflow. In run 49049926541 they dominate the test step, not the job, whose
  time is the cold build.
- **Order.** Verification first, then Gemma 4's head width 512 (S10), then the
  other features.
- **Blind, verified on CI.** Metal parity is done without a Mac in the loop.

## The CI loop

`.github/workflows/metal.yml` runs a branch's Metal tests
([`ci-matrix.md`](../testing/ci-matrix.md)):
`gh workflow run metal.yml --ref <branch> -f filter=...`. Its `clippy` input is
the only Apple lint of `infr-llama` before a slice lands, since `ci.yml` does
not run on a branch push. Two parts are open:

- **The whole-model leg** (`whole_model`) fails on purpose until S2 is built. It
  restores its models with `actions/cache/restore` only, from the key the
  `macos` job saves on `main`; on a miss it downloads and does not save, and
  `INFR_TEST_REQUIRE_MODELS=1` makes a missing model fail instead of skip.
- **Design point:** a reusable workflow (`workflow_call` plus dispatch) called
  from `ci.yml` would share the steps instead of copying them, but changes the
  check's name, which branch protection may match. See the open questions.

## Rules for every slice

- **Red first, on CI.** Commit A carries the test only; dispatch it and see it
  fail for the stated reason. Commit B carries the fix; dispatch it and see it
  green. Both run ids go in commit B's body. A test never seen red is not a
  check. Wait for commit A's red verdict before pushing B: a run that has not
  finished is not yet a red one, and the fix proves nothing before it has.
- **Route assertions.** Every kernel test asserts the kernel it names was
  dispatched (S1's helper), or prints `not exercised on this device` and does
  not count as a pass. A fallback must not pass for the kernel. Where the
  runner's device facts (`docs/backends/metal.md`) show a kernel's thread need
  exceeds the runner's cap, the slice says the kernel is untestable there and
  which Mac evidence it waits for.
- **Where a switch lives.** A Metal switch is a `MetalCfg` field
  (`crates/infr-core/src/config/kernels.rs`, with `env.rs`, `manifest.rs`,
  `docs/config.md` under `[kernels.metal]` and `infr.example.toml`). Thresholds
  live in `crates/infr-metal/src/policy.rs`. Every new `INFR_*` name goes
  through the config layer's guards, as `AGENTS.md` says.
- **Light gate, locally.**
  `cargo clippy -p infr-metal [-p infr-core -p infr-testkit] --all-targets --locked --target aarch64-apple-darwin -- -D warnings`
  plus `rustfmt` on touched files. `infr-llama` and `infr-cli` cannot be linted
  for Apple from Linux (`ring`; `docs/testing/ci-matrix.md`); the dispatch
  workflow's `clippy` input covers them.
- **Docs in the same commit:** `docs/backends/metal.md`, the owning backlog
  entry (deleted when the slice ships), and `CHANGELOG.md` where a user sees the
  change.
- **Branches** are `mac/<slice>` (`mac/s3-embed-gather`), as `AGENTS.md` names
  hand-over branches. `ci.yml` does not run on a branch push (only on `main`,
  tags and pull requests), so a branch's full macOS check is
  `gh workflow run ci.yml --ref mac/<slice>`, or a pull request. A slice lands
  on `main` once its dispatch run and that full macOS run are green.

## Slices, in build order

### S2 — the whole-model arm, dense

- **Does:** a Metal arm in the teacher-forced tolerance comparison, scoring
  against the CPU reference, for dense models only (MoE waits for S9). The run
  and its measurement are done: `ForcedOn::Metal`, `forced_run_metal` with the
  dispatched kernels, `measure_metal_tolerance` and a red proof of it on a
  scaled weight (`crates/infr-llama/tests/support/metal.rs`). They hold Metal to
  no bound. The gate is left:
  - `check_cached` (`tolerance/gate/verdict.rs`) hard-codes `ForcedOn::Vulkan`
    today; it takes `on`. `tests/support/forced.rs` gets Metal's counterpart of
    `resident_device_for`. The Vulkan-only parts each get a decision:
    `check_cached`'s `greedy()` calls `SeamModel::greedy_tail_vulkan`, so Metal
    gets a greedy-tail arm or the greedy rows are skipped as `not_exercised`
    (the slice names which, and a skip is red on a filtered run);
    `forced_ctx_vulkan`'s context probe and `checked_device` (host-room and
    resident-VRAM checks on a Vulkan device) get a Metal counterpart reading the
    runner's working-set figure (`docs/backends/metal.md`), or a `not_exercised`
    skip; `settle` only formats a verdict and needs no change. Precision stays
    `None` until S8.
  - Which bounds hold on Metal is the maintainer's decision: the table's rows
    come from other GPUs.
  - Run lists `metal` (the Float row) and `metal-kv-q8` (the KvQ8 row); no Int8
    rows. Of S2's models, only Qwen3-0.6B has a KvQ8 row (`TABLE` and
    `DEEP_TABLE`); Qwen3.5-0.8B has Float and Int8 rows only, and the synthetic
    models Float only, so `metal-kv-q8` runs on Qwen3-0.6B alone.
  - Tests in `crates/infr-llama/tests/gpu_tolerance.rs`, each
    `#[cfg(target_os = "macos")] #[ignore]`:
    `metal_seam_tolerance_synthetic_f32`, `_synthetic_f16`, `_qwen3` and
    `_qwen35`, and a red proof,
    `metal_seam_tolerance_goes_red_on_a_scaled_weight`.
- **Models:** the synthetic f32 and f16 models, then Qwen3-0.6B Q4_K_M and
  Qwen3.5-0.8B Q4_K_M, which the macOS cache already holds and which have
  `forced::MODELS` cases and Float rows in `tolerance/table.rs` (the KvQ8 row is
  Qwen3-0.6B's alone). Not on CI: Qwen3-1.7B (size) and a real MoE.
- **Blockers named:** the shadow gate's emulated mode is vacuous without a
  precision report, so S2 forces the table-with-shadow mode or fails on "not
  exercised", and once [tolerance-by-data-type](tolerance-by-data-type.md) S9
  retires the table Metal has no gate until S8 lands (an open question below).
  Build and memory cost are unmeasured: run with `--test-threads=1` and record
  the runner's peak RSS in the dispatch workflow's step summary.
- **Runner caps:** the `attnvec_*` kernels at head widths 64 and 128 are SHORT
  on the runner, so a model with heads that wide takes the fallback for decode
  attention on CI, and `attnsplit32_*` (SHORT too) falls back to the 8-wide
  `attnsplit_*`. The route assertion says which kernel ran; the SHORT kernels
  wait on the SHORT-kernel line under "Blocked on a Mac".
- **Verified by:** red proof above; the leg then runs on every `main` push in
  `ci.yml`'s macOS job (owner decision).

### S3 — per-op coverage

- **Done:** the embed gather of the float types, the K-quants, `Q5_0`, `Q8_0`,
  `IQ4_XS` and the seven grid formats (`embed_gather_matches_cpu`,
  `embed_gather_grid_iquant_matches_cpu`), `RmsNormAdd`, a masked and a plain
  `TopkMask`, and `Softmax` with a scale buffer.
- **Left:** the embed gather of every other dtype that `metal_embed_gather_kern`
  names (`Q4_0`, `Q4_1`, `Q5_1`, `IQ4_NL`, the FP4, ternary and Bonsai formats),
  built with `infr_testkit::synth_weight`; parity tests for `Hadamard`,
  `HadamardPerm`, `CopyStrided`, `MulVec` past its empty-tensor case, the wide
  and the host `Softmax` paths on their own, and the ops of S12 and S18. Ops of
  the newer families are
  [`metal-new-model-parity`](../backlog/metal-new-model-parity.md).
- **Verified by:** route assertions on the kernels. The wide softmax kernel
  falls back to the host below its thread need; the runner's caps say which runs
  (`softmax_wide_f32` is within them).

### S7 — review leftovers

- **Does:** add `cargo doc` for the Apple target to the `metal-check` job.
- **Not compared** in the 2026-12-09 read of the Metal KV code: ggml-metal,
  `math::softplus` against `deltanet_gates_f32`'s formula, and the Metal test
  code.

### S8 — the precision report

- **Does:** give Metal an `op_phase` and a `ForcedLogits::precision`, so the
  shadow gate can build its emulated reference for a Metal run. Records
  precision on Metal; with S2 the gate runs on Metal as far as CI can.
- **Porting it** takes `Backend::op_phase` on the Metal backend, an op opened
  per graph op with its index where `exec.rs` walks the graph, and a `Precision`
  or `Rounds` mark where `exec.rs` and `exec/` pick each kernel, with the same
  buffer check as Vulkan's
  (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision
  report"). Read from the shaders on 2026-12-06 and not run: the quantized
  `linear_*` GEMVs sum in f32 over exactly decoded weights; `HGEMM_KERNEL` takes
  f16 activations and f16-staged weights with f32 accumulation;
  `attnflash_f16kv` has an f16 Q, K and V with f32 accumulation; no
  int8-activation kernel was found. The gate on Metal is done when a shadow
  sweep has run on a Mac and its findings are filed, as for other devices.
- **Verified by:** the mechanism, not the number: a precision report whose
  phases are named is asserted non-empty, and the gate goes red when a phase is
  unreported (red first). Which rows Metal is scored against is an open
  question.

### Built, with something left

What these slices built is in the code, its tests and
[`backends/metal.md`](../backends/metal.md). Left of them:

- **S4, command-buffer status:** nothing makes a command buffer fail
  ([`metal-command-buffer-errors`](../backlog/metal-command-buffer-errors.md)).
- **S6, the masked key's V:** `attnvec_*` at head widths 64 and 128 are SHORT on
  the runner, so their guard waits for a Mac, as does what the other guards
  cost.
- **S9, `Op::MoeRoute`:** add `SYNTHETIC_MOE` to S2's whole-model list once S2
  lands.
- **S10, head width 512:** static attention takes it
  (`attention_causal_hd512_decode_and_prefill_parity`, `attention_bidir_hd512`).
  `replay_shape` and `dyn_attnvec_kern` admit only 64, 128 and 256, so a Gemma 4
  layer of 512 decodes without the tape.
- **S12, `Op::MoeSharedExpertAdd`, and S18, `Op::GatherI32` and
  `Attention { comp }`:** built with no parity test. Still refused:
  `AttnMask::Canvas` over a `Q8_0` cache, and decode replay for `comp` and
  `sinks`.
- **S13, dense EXL3:** no whole EXL3 model has run
  ([model-formats](model-formats.md) S7e); Qwen3-0.6B rides on S2.
- **S15, the sliding-window ring cache:** no whole Gemma 3 1B check.
- **S16, plain `Op::Rope` in the tape:** it is on, with no switch
  (`replay_shape` admits `Op::Rope`), where the owner's decision above asked for
  off by default behind one. See the open questions.

S5, S11, S14, S17 and S19 to S21 are finished.

## Blocked on a Mac

Listed, not sliced; each needs numbers or hardware a runner cannot give. The M3
Pro standard sweep landed in
[`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md) (leaving
[`metal-perf-sweep`](../backlog/metal-perf-sweep.md) for `Q2_K` and `Q3_K`
`kernels.metal.kquant_native` on and off); next are
[`metal-prefill-levers`](../backlog/metal-prefill-levers.md), Metal 4 tensor ops
([`metal-prefill-levers`](../backlog/metal-prefill-levers.md)), native mixed and
quantized KV ([`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md):
the dequant prepass stays off the tape),
[`metal-shader-front-end-cost`](../backlog/metal-shader-front-end-cost.md), the
Metal part of [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md), the
measurements that flip an off-by-default switch, a forced GPU error for S4, and
Metal paging ([`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md)
phase 4, which also waits on `docs/internals/disk-streaming.md` §7).
[`metal-bench-runner`](../backlog/metal-bench-runner.md) (no segmented bench
runner) is CI-checkable in part (K0), and the timings wait. CI covers only the
fallbacks of the SHORT kernels; on a contributor's M3 Pro the tests launched all
of them.

## Risks

- **CI is not a Mac.** Caps and compiler may differ from real hardware. S1's
  route assertions make a fallback visible, the runner's caps are recorded, and
  a kernel the runner cannot take is not called verified.
- **Blind iteration is slow:** each loop is a build, a queue wait and a run (the
  figures in run 49049926541 are one sample, not a bound).
- **[tolerance-by-data-type](tolerance-by-data-type.md) S9 could leave Metal
  with no gate** if it retires the table before S8.
- **The model cache** is near its limit; the whole-model leg must not add a
  model without checking the budget. Runner memory is shared; S2 measures peak
  RSS.
- **A paravirtual device** may take different code paths than Apple silicon; the
  front-end figures from that run
  ([`metal-shader-front-end-cost`](../backlog/metal-shader-front-end-cost.md))
  are not representative either.

## Open questions for the owner

1. **Which rows score Metal?** Score it against the Float and KvQ8 rows measured
   on Vulkan, or give Metal rows of its own? Metal's rounding differs, and
   borrowed rows hide that; own rows need a Mac to measure honestly.
2. **Is S8 a prerequisite of [tolerance-by-data-type](tolerance-by-data-type.md)
   S9?** If the table retires first, Metal has no gate in between.
3. **Copy the `macos` job's Metal steps, or a reusable workflow?** A reusable
   workflow changes the check's name; does branch protection match it?
4. **Does [pq2_0m-kv-cache](pq2_0m-kv-cache.md) S4** (Metal `PQ2_0M`) wait for
   S2 and S8? Its op-level check may need only S1 and a Metal write and read;
   its whole-model check would need S2, and the shadow gate S8. Decide, then
   [pq2_0m-kv-cache](pq2_0m-kv-cache.md) can say so.
5. **May S16's taped plain `Rope` stay on without a switch?** The decision of
   2026-12-13 wanted it off by default. It gives the static kernel's bits
   (`plain_rope_dyn_replay_is_bit_identical_to_static`), and without it every
   llama-shaped model decodes off the tape. Recommended: keep it on.

## Part 2 — Metal op-fusion parity with Vulkan

Fusions already wired in `infr-core::fusion` and Vulkan that `crates/infr-metal`
does not yet implement (`fusion_cfg` in `crates/infr-metal/src/exec.rs` enables
only the decode `linear_add` for the K-quants Q4_K and Q6_K and the legacy
formats, and `KvWriteMode::RopeF16`):

### F1 — `Add + RmsNorm`, `MoeFfn + Add`, `Iq4Nl` `Linear + Add`, and `deltanet_strided`

- Enable `add_rms_norm: true` (`add_rmsnorm` MSL kernel), `moe_add: true`
  (`moe_reduce` residual epilogue), `Iq4Nl` in `linear_add_weight_ok`, and
  `Backend::deltanet_strided()` in `crates/infr-metal` (1–3 dispatches saved per
  layer; CI-verifiable via `.github/workflows/metal.yml`).

### F2 — Prefill `Linear(m > 1) + Add` and `KvWriteMode::Full`

- Add residual epilogues to Metal multi-row/tiled GEMMs (`allow_prefill: true`,
  2 dispatches saved per layer in prefill) and `KvWriteMode::Full` (`Q8_0`
  K-cache, Gemma4 V-norm + `Copy` fold, Llama4 `Rope → QkNorm → WriteKv`, 1–3
  dispatches saved per layer).

## Part 3 — Apple Silicon kernel speed, KV parity, and segmented benchmarks

Folded from the former Metal kernel speed plan. Brings `crates/infr-metal` onto
the shared segmented benchmark seam, establishes fresh Apple Silicon performance
numbers against llama.cpp's Metal backend (including 16k and 32k depth), and
works through the measured prefill and quantized-KV speed levers in priority
order.

| Area                   | Open gap                                                                                                             | Hardware / dependency                                  | Slice |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | ----- |
| Segmented bench runner | Metal benches run on host clock without GPU-time segmentation or bypass guard                                        | None — CI-verifiable via `.github/workflows/metal.yml` | K0    |
| Perf sweep & timeouts  | M3 Pro `--standard` landed (`apple-m3-pro-metal.md`); `Q2_K`/`Q3_K` `kquant_native` A/B and Mac timeout probe remain | Real Apple Silicon Mac; **must precede K2–K5**         | K1    |
| Prefill GEMM tile      | Prefill ran at 0.80–0.92× llama.cpp (~53% of f16 `simdgroup_matrix` peak)                                            | Depends on K1 + Xcode shader profiler                  | K2    |
| Quantized KV prefill   | `Q4_1`, `Q5_0`, `Q5_1` take f16 prepass (~3× slower in decode; prefill unmeasured)                                   | Depends on K1; measure d16k/d32k first                 | K3    |
| Int8 activation path   | `i8_dot: false`, `coopmat_i8: None`; all quantized GEMV/GEMM run float                                               | Depends on K1; audit hardware + llama.cpp first        | K4    |
| Metal 4 tensor ops     | `has tensor = false` on M3; M5+ hardware capability path not wired                                                   | M5+ Apple Silicon hardware                             | K5    |

### K0 — Pre-Mac bench-runner prep (CI-verifiable)

Unify bandwidth-reporting helpers and move GPU-time segmentation onto the shared
seam so Metal benches get the same watchdog-safe runner and bypass guard as
Vulkan, verifiable on CI before a Mac is available.

- **Targets:**
  `crates/infr-vulkan/tests/{bandwidth_probe,interconnect_probe}.rs`
  (`infr_testkit::bench::gbps`), move `segment_cut` from
  `crates/infr-vulkan/src/bench.rs` to `crates/infr-core`, wire the segmented
  GPU-time runner into
  `crates/infr-metal/tests/{gemv_bw,moe_bw,deltanet_bw,dispatch_overhead}.rs`,
  add a Metal bypass guard test mirroring
  `crates/infr-vulkan/tests/bench_seam.rs`, and verify via
  `.github/workflows/metal.yml`.
- **Tracks:** [`metal-bench-runner`](../backlog/metal-bench-runner.md).

### K1 — Fresh Apple Silicon perf sweep & timeout calibration

The M3 Pro `--standard` baseline has landed in
[`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md) and
`docs/perf/results.md` (replacing the July 2026 `docs/backends/metal.md` table);
measuring `Q2_K`/`Q3_K` `kquant_native` on/off and real macOS compute timeout
limits remain before tuning Metal kernels. **Must precede K2–K5.**

- **Targets:** add `Q2_K`/`Q3_K` `kernels.metal.kquant_native` on/off rows to
  [`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md) and add a
  Metal equivalent of `crates/infr-vulkan/tests/dispatch_budget_probe.rs`.
- **Verification:** `infr compare --standard --dev MTL0` on `Q2_K` and `Q3_K`
  files against llama.cpp Metal (following `docs/perf/benchmarking.md`), plus
  the Mac dispatch budget probe.
- **Tracks:** [`metal-perf-sweep`](../backlog/metal-perf-sweep.md),
  [`dispatch-seam-unknowns`](../backlog/dispatch-seam-unknowns.md).

### K2 — Metal prefill GEMM tile (`linear_*_cmm` / `_hmm`)

Close the prefill gap against llama.cpp's Metal `mul_mm` kernels (historically
0.80–0.92× at ~53% of f16 `simdgroup_matrix` peak). Profile `linear_*_cmm` and
`_hmm` with Xcode's per-line shader profiler side-by-side against
`ref/llama.cpp/ggml/src/ggml-metal` `mul_mm` before editing; verify tolerance
parity and before/after prefill A/B (`pp512`, `pp2048`, and depth turns).

- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).

### K3 — In-kernel quantized KV prefill (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`)

Evaluate in-kernel dequantization in Metal's `attnflash2` prefill path against
the current f16 prepass at `d16384` and `d32768` (Turbo KV formats out of
scope). Keep only if measurements beat the prepass; do not build an in-kernel
decode path unless a separate measurement beats the prepass.

- **Tracks:** [`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md).

### K4 — Metal int8 activation path evaluation

Audit Apple Silicon instruction support and `ref/llama.cpp/ggml/src/ggml-metal`
to determine whether quantized int8 activations beat Metal's float dequant path;
if float wins, record the declined result in `docs/backends/metal.md` and close
without adding dead kernels.

- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).

### K5 — Metal 4 tensor operations (M5+)

Add a capability-gated Metal 4 tensor-operations GEMM path for M5+ Apple Silicon
while keeping `simdgroup_matrix` as the fallback for earlier chips and CI
paravirtual Metal.

- **Tracks:** [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).

## When it ships

Each slice deletes its backlog entries as it lands. Leftovers go to
`docs/backlog/`; this file is deleted when S2, S3, S7, S8, F1–F2, K0–K5, and the
open questions are done, and what it established moves to
`docs/backends/metal.md` and `docs/testing/gpu-tolerance.md`.
