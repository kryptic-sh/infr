# Metal and macOS: parity, op fusions, and kernel speed

**Status:** unified Mac/Metal plan (2026-12-26; folds in Metal kernel speed, KV
parity, segmented benchmarks, and Metal op-fusion parity). Part 1 (CI parity):
approved 2026-12-13; S0 and S1 done (`docs/backends/metal.md`), S4 done but for
its test; S2 and S3 next. Parts 2 (op fusions) and 3 (Apple Silicon kernel speed
& segmented benchmarks): not started (Part 3 bench-runner prep is CI-verifiable;
kernel speed slices wait on real Apple Silicon hardware).

Source: a read-only survey of the Metal backend against Vulkan, read from the
code at 23a7096c, plus CI run 49049926541 (job `test-macos`). Every code claim
below was re-read on that tree when this plan was written; a claim that did not
hold was left out. Nothing here was run on a Mac when it was written.

## Why

This plan was written without a Mac. A contributor has since run the tests on an
M3 Pro (`docs/backends/metal.md`, "Runs on Apple hardware"), but no push is
checked there. Most of what the Metal backend (`crates/infr-metal`) lacks waits
on hardware. But CI's `macos-15` runner has a real Metal device: run 49049926541
reports "Apple Paravirtual device". That run was a cold build ("No cache found";
`cargo build` 2m08s) and took about 4.5 minutes in all. Its test step took about
90 s: the 211 parity tests finished in 18.30 s, and the bandwidth probes took
about 64 s of the rest (the longest binary alone, 58.76 s). The `_cmm`
simdgroup-matrix probes and the `MTLBinaryArchive` cache both worked. So a Metal
kernel can be written blind and still checked: correctness yes, speed no.

**What CI can prove:** that a kernel compiles, that its output matches the CPU
reference within a stated bound, that a whole small model's logits match, that a
host-side mapping (an error status, a name table) is right. **What it cannot:**
timings, counter sampling, occupancy, watchdog behaviour, memory pressure, Metal
4 tensor ops, and anything the paravirtual device caps differently from real
Apple silicon. A kernel that needs more threads per threadgroup than the runner
allows is not tested there: the executor checks
`max_total_threads_per_threadgroup` per pipeline and falls back, so a green test
may have run the fallback. S1 makes that visible, and `docs/backends/metal.md`
records what the runner allows.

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
  workflow. In run 49049926541 they dominate the test step (see Why), not the
  job, whose time is the cold build.
- **Order.** Verification first, then Gemma 4's head width 512 (S10), then the
  other features.
- **Blind, verified on CI.** Metal parity is done without a Mac in the loop.

## The CI loop

Slice work needs a fast loop that does not run the whole workspace. This is it,
and it is built.

- **A dispatch workflow,** `.github/workflows/metal.yml`, `workflow_dispatch`
  only. GitHub offers a dispatch only for a workflow on the default branch, so
  it lands on `main` first; after that
  `gh workflow run metal.yml --ref <branch> -f filter=...` runs a branch.
- **Same steps as the Metal steps of `ci.yml`'s `macos` job,** with the same
  pinned action SHAs: checkout, `kryptic-sh/actions/rust-setup` (follows
  `rust-toolchain.toml`'s `stable`, synced to the latest release;
  `cache: false`, `-D warnings`), `Swatinem/rust-cache`. The job id is `macos`,
  as in `ci.yml`, so the rust-cache key matches the cache `main` saves. The key
  also hashes the `CARGO_*` and `RUST*` environment, so the workflow-level `env`
  is copied from `ci.yml` exactly, and the `env` input must not set a `CARGO_*`
  or `RUST*` variable before the rust-cache step (it applies to the test step
  only). The dispatch workflow uses `save-if: false`, so a partial `target/` is
  never saved under `main`'s key.
- **Skip what an `infr-metal`-only run does not need:**
  `cargo build --workspace`, and `install-glslc` unless `whole_model` or
  `clippy` is set: `infr-llama` depends on `infr-vulkan`, whose build script
  (`build/`) runs `glslc`, so either input needs it and an `infr-metal`-only run
  does not.
- **Inputs reach the shell through `env:`,** never interpolated into `run:`:
  `filter`, `tests` (default
  `--lib --test parity --test shared_decode_parity --test kernel_names --test backend --test device_facts --test policy`,
  run as
  `cargo test -p infr-metal --locked <tests> -- --include-ignored --nocapture`
  with `filter` appended), `probes`, `env` (KEY=VALUE lines), `whole_model`,
  `clippy`
  (`cargo clippy -p infr-metal -p infr-llama --all-targets --locked -- -D warnings`)
  and `test_threads`. `ci.yml`'s clippy matrix also lints `infr-llama` in its
  `macos` job (`docs/testing/ci-matrix.md`), but it does not run on a branch
  push; so for a `mac/<slice>` branch the `clippy` input is the only Apple lint
  of `infr-llama` before the slice lands.
- **Guards:** the run fails when the summed "N passed" is zero, so a filter
  matching nothing is red. That guard cannot see a test that returns early with
  `not exercised on this device` (it still counts as passed), so a filtered run
  also fails when its output has any `not exercised` line, and the step summary
  lists every such line; test result lines and device facts go to
  `$GITHUB_STEP_SUMMARY`; `timeout-minutes` bounds it;
  `concurrency: metal-${{ github.run_id }}` gives every dispatch a group of its
  own, so none is cancelled by another.
- **Models for the whole-model leg:** restored with `actions/cache/restore`
  only, from the key the `macos` job saves on `main`
  (`hf-goldens-os-qwen3-06b_qwen35-08b-q4km-v1-${{ runner.os }}`: Qwen3-0.6B
  Q4_K_M and Qwen3.5-0.8B Q4_K_M from `unsloth`). On a miss the leg downloads
  with the fetch retry helper and does not save, and
  `INFR_TEST_REQUIRE_MODELS=1` makes a missing model fail instead of skip.
- **Open design point:** a reusable workflow (`workflow_call` plus dispatch)
  called from `ci.yml` would share the steps instead of copying them, but
  changes the check's name, which branch protection may match. See the open
  questions.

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
  for Apple from Linux (`ring`, `onig_sys`; `docs/testing/ci-matrix.md`); the
  dispatch workflow's `clippy` input covers them.
- **Docs in the same commit:** `docs/backends/metal.md`, the owning backlog
  entry (deleted when the slice ships), and `CHANGELOG.md` where a user sees the
  change.
- **Branches** are `mac/<slice>` (`mac/s3-embed-gather`), as `AGENTS.md` names
  hand-over branches. `ci.yml` does not run on a branch push (only on `main`,
  tags and pull requests), so a branch's full macOS check is
  `gh workflow run ci.yml --ref mac/<slice>`, or a pull request. A slice lands
  on `main` once its dispatch run and that full macOS run are green.

## Slices, in build order

### S1 — route observation

Done (`f96a26e8`): `docs/backends/metal.md`, "Tests".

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

- **Does:** add a test that sweeps every dtype in
  `infr_core::tensor::EMBED_GATHER_DTYPES` plus every dtype
  `metal_embed_gather_kern` names beyond it (MXFP4, NVFP4, TQ2_0, TQ1_0) on the
  GPU, using `infr_testkit::synth_weight`. It builds F16 and BF16 with
  `f16_bytes` and `bf16_bytes`, since random bits include NaN and infinity. Add
  parity tests for the ops with none: Softmax (the wide and the host paths),
  Hadamard, MulVec, CopyStrided, TopkMask and RmsNormAdd.
- **Verified by:** route assertions on the kernels. The wide softmax kernel
  falls back to the host below its thread need; the runner's caps say which runs
  (`softmax_wide_f32` is within them).
- **Stale text fixed here:** the `docs/backends/metal.md` claim that the parity
  tests cover every op.

### S4 — command-buffer status

Done (`eadf0b79`, `wait_checked` in `exec/submit.rs`), but for a test: nothing
makes a command buffer fail.

### S5 — RoPE accuracy

- **Does:** `rope_ffn.metal` computes the frequency in the shader with `pow`.
  Vulkan takes host `rope_freqs` and `rope_angle.glsl`. Bind the host table and
  port `rope_angle.glsl` to MSL, including the MLA rope in `attention.metal`.
  Fast math is already off (`Pipelines::build` calls
  `set_fast_math_enabled(false)`), so the defect is the `pow` and the sine and
  cosine accuracy, not the compiler flag.
- **Verified by:** a Metal counterpart of Vulkan's
  `ops::tests::rope_angle_matches_f64`, red first against the current shader.
  The bound is Vulkan's criterion: the frequency bit-identical to the host
  `rope_freqs`, and sine and cosine matching f64. If today's shader already
  passes it, the test stays as a guard that can fail, the red step is shown with
  a planted fault, and the slice closes as "no defect found" rather than as a
  fix.

### S6 — the masked key's V

- **Does:** a masked key's V multiplied by p = 0 spreads NaN or infinity into
  the sum (`attnvec_body`, `attnvec_q_body`, the flash diagonal). The shapes
  that reach it: a window edge inside the 32-key block (`attnvec_body`), more
  than one row past a row's causal end (`attnvec_q_body`), and the 8-row flash
  diagonal. A causal single-row decode never reads a masked key. Guard the
  product (read the Vulkan side's fix first and follow it). The Metal part of
  [`masked-v-nan-left`](../backlog/masked-v-nan-left.md).
- **Verified by:** a parity test with a non-finite V under a masked key, at head
  width 256 (within the shader's `MAX_HD`), one case per shape above, red first.
  The occupancy cost of the guard waits for a Mac. The `attnvec_*` kernels at
  head widths 64 and 128 are SHORT on the runner (need 1024), so a masked-V case
  for them is untestable on CI and waits on the SHORT-kernel line under "Blocked
  on a Mac".

### S7 — review leftovers

- **Does:** add `cargo doc` for the Apple target to the `metal-check` job.
- **Stale text fixed here:** `docs/backends/metal.md` saying the tape
  fingerprint uses bound-buffer addresses (it uses buffer uids, `replay_fp`) and
  calling the llama family "replay-safe" (plain `Rope` never tapes, see S16).
- **Not compared** in the 2026-12-09 read of the Metal KV code: ggml-metal,
  `math::softplus` against `deltanet_gates_f32`'s formula, and the Metal test
  code.
- **Verified by:** deletion and docs, checked by the build and `cargo doc`.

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

### S9 — `Op::MoeRoute`, and the MoE panics become errors

- **Does:** implement `Op::MoeRoute` (the exec arm refuses it today, which
  blocks the tolerance comparison for MoE models, and the arm's own comment says
  a Metal arm in `forced_logits` is what would call it). Change the `assert!`s
  in the `Op::MoeFfn` arm (non-softmax gating, `norm_w` false, `weight_before`,
  expert groups above one, and `expert_ids` with `exp_probs_b`) into
  `Error::Unsupported`, so a model with such a config fails with a message
  instead of a panic. The features in S11 then lift them one by one.
- **Verified by:** red first: a graph with each refused configuration expects
  `Unsupported`, not a panic. A MoE whole-model case (`SYNTHETIC_MOE`) joins
  S2's list.

### S10 — head width 512 (Gemma 4), early

- **Does:** `MAX_HD` in `shaders/attention.metal` caps `acc[]`, and the executor
  refuses larger heads ("exceeds MAX_HD 256"). Gemma 4 alternates head widths
  256 and 512 (the sliding layers and the global ones), so every Gemma 4 model
  fails on Metal today. Vulkan's `ATTN_KV_MAX_HD` (`adapter/lower/attention.rs`)
  bounds `attn_kv.comp`, and its `hd512` cases
  (`crates/infr-vulkan/src/kernel_precision/attention/decode.rs`) test the
  `attn_decode` kernel: two Vulkan kernels, neither the Metal one. Raise the
  Metal cap, write Metal cases at both widths modeled on those, and keep the
  loud refusal above the new cap.
- **Why here:** the owner moved it ahead of the other features: Gemma 4 is the
  family it unblocks.
- **Default:** replaces a refusal, not a GPU kernel; it is on.
- **Verified by:** parity cases at head widths 256 and 512 with route
  assertions. The tape's `attnvec_dyn_*` kernels need 512 threads at head width
  256 and 1024 at the narrower widths, and `replay_shape` and `replay_blocker`
  admit only head widths 64, 128 and 256. So S10 runs on the static attention
  path unless it also extends `replay_shape` and `dyn_attnvec_kern` to 512
  (which the slice may leave to a later one, saying so). Which kernel CI runs is
  decided by the static kernels' own cap checks against the runner's caps; if
  the runner's cap is too low the slice says so and the head-512 kernel waits
  for a Mac, with the refusal lifted only after a run that took the kernel. S10
  adds no head width 64 or 128 cases, so the runner's SHORT kernels do not
  affect it.
- **Also unblocks:** `Op::RmsNormAdd`'s host loop matters for Gemma 4 E2B (S16);
  unreachable until this slice.

### Features, after S10 (all on by default per the owner, unless they replace a GPU kernel)

- **S11 — MoE gating.** Sigmoid and square-root-softplus gating, `norm_w` false,
  `weight_before`, and expert groups above one in the `Op::MoeFfn` arm; today
  they are refused (S9 makes that an error). `moe_topk.comp` is the Vulkan
  reference. Group-limited routing masks all but the top `n_expert_groups_used`
  groups, scored by their top-2 sum. V2-Lite (`norm_topk_prob = false`), V3
  (sigmoid) and llama4 need these; the softmax bias is held by
  `moe_ffn_softmax_bias_device_parity` and `_host_parity`.
- **S12 — `Op::MoeSharedExpertAdd`.** Refused today (qwen35moe).
- **S13 — EXL3, dense.** Refused today (`Exl3Weights::Refused`, `seam/exl3.rs`'s
  `refuse_unsupported`); the `DenseF16Unpadded` route is nearly free.
  [model-formats](model-formats.md) S7e. A synthetic EXL3 weight checks it on
  CI; the whole-model case (Qwen3-0.6B EXL3) rides S2.
- **S14 — MoE expert coverage.** `moe_ffn_on_device` takes the device path only
  for Q4_K and Q6_K expert banks, separate gate and up, no per-expert down
  scale, `router_x == x`, `n_used <= 16` and widths that are multiples of 256.
  Lift each limit that a Vulkan kernel already passes.
  [`metal-diffusion-gemma-unvalidated`](../backlog/metal-diffusion-gemma-unvalidated.md).
- **S15 — the SWA ring KV.** `kv_swa_ring: false` in the Metal capabilities.
  Per-op parity first, then Gemma 3 1B as the whole-model case. Replaces nothing
  on the GPU, so it is on when it passes.
- **S16 — `Op::RmsNormAdd` and plain `Op::Rope` in the tape.** `RmsNormAdd` runs
  on the host and `replay_shape` refuses it: its kernel replaces a host loop, so
  it is on. Plain `Rope` is refused until an i32-positions `rope_f32` variant
  exists; that variant replaces the static `rope_f32` GPU dispatch, so under the
  owner's rule it is off by default behind a switch. The llama family tapes only
  with the plain-`Rope` switch on. Gemma 4 E2B tapes only once `replay_shape`
  and `dyn_attnvec_kern` admit head width 512 (its global layers), through S10
  or the slice it defers that to; `RmsNormAdd` alone does not put it on the
  tape. The taped `attnvec_dyn_*` kernels at head widths 64 and 128 are SHORT on
  the runner (need 1024), so a tape test at those widths is untestable on CI and
  waits on the SHORT-kernel line under "Blocked on a Mac".
- **S17 — multi-row argmax and `ArgmaxProb`.** MTP needs `ArgmaxProb`.
- **S18 — DeepSeek V4.** `Op::GatherI32` (hash routing) and `Op::Attention` with
  compressed keys are refused. Sinks and the key bias exist only on coupled
  caches and are not taped, and a canvas mask over Q8_0 is refused: DeepSeek V4
  and DiffusionGemma only, and not in the backlog today; S18 files them. The
  `attention_canvas32_*` kernels are SHORT on the runner (need 1024, cap 704),
  so a canvas-mask case that reaches them takes `attention_canvas_*` there:
  untestable on CI, and it waits on the SHORT-kernel line under "Blocked on a
  Mac".

## Blocked on a Mac

Listed, not sliced; each needs numbers or hardware a runner cannot give.
[`metal-perf-sweep`](../backlog/metal-perf-sweep.md) first, since every other
perf item needs its numbers, then
[`metal-prefill-levers`](../backlog/metal-prefill-levers.md),
[`metal-prefill-levers`](../backlog/metal-prefill-levers.md), Metal 4 tensor ops
([`metal-prefill-levers`](../backlog/metal-prefill-levers.md)), native mixed and
quantized KV ([`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md):
the dequant prepass stays off the tape),
[`metal-shader-front-end-cost`](../backlog/metal-shader-front-end-cost.md), the
Metal part of [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md), the
measurements that flip an off-by-default switch, a forced GPU error for S4, the
occupancy cost of S6, and Metal paging
([`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md) phase 4, which
also waits on `docs/internals/disk-streaming.md` §7).
[`metal-replay-notice`](../backlog/metal-replay-notice.md) (replays are not
counted; `note_untimed_replay` is never called) and
[`metal-bench-runner`](../backlog/metal-bench-runner.md) (no segmented bench
runner) are CI-checkable in part: a guard test can assert the counter and the
driver's refusal, and the timings wait. The runner is SHORT on 20 kernels
(listed in `docs/backends/metal.md`), so CI covers their fallbacks only. On a
contributor's M3 Pro the tests launch all 20.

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
4. **[`macos-default-backend`](../backlog/macos-default-backend.md):** should a
   Mac with no `--dev` default to Metal? Today `resolve_backend` falls back to
   `Vulkan(None)` with no device.
5. **Does [pq2_0m-kv-cache](pq2_0m-kv-cache.md) S4** (Metal `PQ2_0M`) wait for
   S2 and S8? Its op-level check may need only S1 and a Metal write and read;
   its whole-model check would need S2, and the shadow gate S8. Decide, then
   [pq2_0m-kv-cache](pq2_0m-kv-cache.md) can say so.

## Part 2 — Metal op-fusion parity with Vulkan

Fusions already wired in `infr-core::fusion` and Vulkan that `crates/infr-metal`
does not yet implement (currently Metal enables only decode `linear_add` for a
subset of dtypes and `kv_write: Some(KvWriteMode::RopeF16)`):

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

| Area                   | Open gap                                                                              | Hardware / dependency                                  | Slice |
| ---------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------ | ----- |
| Segmented bench runner | Metal benches run on host clock without GPU-time segmentation or bypass guard         | None — CI-verifiable via `.github/workflows/metal.yml` | K0    |
| Perf sweep & timeouts  | Only July 2026 M3 Pro table exists; no device page, no `results.md` row, no Mac probe | Real Apple Silicon Mac; **must precede K2–K5**         | K1    |
| Prefill GEMM tile      | Prefill ran at 0.80–0.92× llama.cpp (~53% of f16 `simdgroup_matrix` peak)             | Depends on K1 + Xcode shader profiler                  | K2    |
| Quantized KV prefill   | `Q4_1`, `Q5_0`, `Q5_1` take f16 prepass (~3× slower in decode; prefill unmeasured)    | Depends on K1; measure d16k/d32k first                 | K3    |
| Int8 activation path   | `i8_dot: false`, `coopmat_i8: None`; all quantized GEMV/GEMM run float                | Depends on K1; audit hardware + llama.cpp first        | K4    |
| Metal 4 tensor ops     | `has tensor = false` on M3; M5+ hardware capability path not wired                    | M5+ Apple Silicon hardware                             | K5    |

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

Establish an authoritative, reproducible Apple Silicon baseline and measure real
macOS compute timeout limits before tuning any Metal kernel. **Must precede
K2–K5.**

- **Targets:** new device page `docs/perf/devices/<mac>.md` (following
  `docs/perf/README.md` and [benchmark-standard](benchmark-standard.md) /
  [self-describing-runs](self-describing-runs.md) provenance rules),
  `docs/perf/results.md` Metal rows, drop the stale 2026-07-05 table in
  `docs/backends/metal.md`, and a Metal equivalent of
  `crates/infr-vulkan/tests/dispatch_budget_probe.rs`.
- **Verification:** `infr compare --sweep --dev MTL0` plus the
  [benchmark-standard](benchmark-standard.md) /
  [self-describing-runs](self-describing-runs.md) standard set against llama.cpp
  Metal, including 16k and 32k depth cells.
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
`docs/backlog/`; this file is deleted when S18, F1–F2, K0–K5, and the open
questions are done, and what it established moves to `docs/backends/metal.md`
and `docs/testing/gpu-tolerance.md`.
