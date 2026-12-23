# 39 — Metal parity through CI

**Status:** approved by the owner 2026-12-13; S0 done (the dispatch workflow and
the runner's device facts, recorded in `docs/backends/metal.md`); S1 onward
after the queued CPU-only work (owner, 2026-12-13).

Source: a read-only survey of the Metal backend against Vulkan, read from the
code at 23a7096c, plus CI run 49049926541 (job `test-macos`). Every code claim
below was re-read on that tree when this plan was written; a claim that did not
hold was left out. Nothing here was run on a Mac.

## Why

Nobody on the project has a Mac (`docs/setup.md`, and the `macos` job's comment
in `.github/workflows/ci.yml`). `B-MAC-PARITY` indexes what the Metal backend
(`crates/infr-metal`) lacks, and most of it waits on hardware. But CI's
`macos-15` runner has a real Metal device: run 49049926541 reports "Apple
Paravirtual device". That run was a cold build ("No cache found"; `cargo build`
2m08s) and took about 4.5 minutes in all. Its test step took about 90 s: the 211
parity tests finished in 18.30 s, and the bandwidth probes took about 64 s of
the rest (the longest binary alone, 58.76 s). The `_cmm` simdgroup-matrix probes
and the `MTLBinaryArchive` cache both worked. So a Metal kernel can be written
blind and still checked: correctness yes, speed no.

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
  GPU kernel, and the switch stays so users can try it. This puts on: S3's new
  gather kernels (they replace a refusal), S10 (it replaces a refusal), S11 to
  S15, S17 and S18, and in S16 the `RmsNormAdd` half (it replaces a host loop).
  It puts OFF by default S16's plain-`Rope` half, which replaces the static
  `rope_f32` GPU dispatch with a taped one; its switch stays for users to try.
- **Whole-model check.** It runs on every push to `main`, in `ci.yml`'s macOS
  job.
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
  (`crates/infr-core/src/config/mod.rs`, with `env.rs`, `manifest.rs`,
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

### S1 — route observation, and the vacuous replay test

- **Does:** `MetalBackend::dispatched_kernel_names()`. Record the kernel name at
  every `set_compute_pipeline_state` site under `exec/`: `dispatch()`, the
  encoders behind the `encode*` paths, the `advance_position_i32` encoder and
  `encode_tape`. Only the `advance_position_i32` site has the name in hand:
  `dispatch()` and the `encode*` helpers take a `&ComputePipelineState`, and
  `TapeEntry` carries none. So the name must be carried through: a `name` on
  `TapeEntry` plus the `encode*` helpers taking it, or `Pipelines::get`
  returning a handle that holds it, or a PSO-to-name map in `Pipelines` that the
  dispatch sites look up. S1 picks one. The list is kernel names, not PSO
  labels; `Pipelines::get` does not record, since it also serves lookups that
  never run. A route-assertion helper in the tests builds on it. Then rewrite
  `replay_gpu_decode_ops_observe_dynamic_inputs` (`exec_tests.rs`).
- **Built:** the second way. `Pipelines::get` returns a `Pso` (the pipeline and
  its kernel name, dereferencing to the pipeline); the `dispatch` and `encode*`
  helpers and `TapeEntry` take and hold a `Pso`, so a dispatch site cannot lack
  the name, and the `advance_position_i32` site records its own. Only the
  `set_compute_pipeline_state` sites record, each through `note_dispatch`
  (`src/route.rs`); the log is off until `observe_dispatches(true)`, so decode
  pays one relaxed load per dispatch. `replayed_kernel_names()` lists what
  `encode_tape` re-encoded, so a test can tell a replay from a re-record. The
  helper is `kernel_fits` (returns the reason as `Err` when the pipeline cap is
  under the need; it prints nothing, since infr-metal is a library) and
  `infr_testkit::not_exercised`, which the caller reports it through (the
  `not exercised on this device` line), plus `assert_kernel_dispatched` /
  `assert_kernel_replayed`. A test in `tests/device_facts.rs` counts the binding
  sites and checks each is preceded by `note_dispatch`.
- **Why:** the test builds `Op::Rope`, which `replay_shape` refuses (a plain
  `Rope` reads a fresh f32 positions copy, so a tape would freeze token 0's
  angle), and it has no `Op::QkNormRope`, so `replay_capable` is false on every
  device and the test returns at its early exit. The decode tape, which is the
  production decode path, has no working test. B150 records that no test
  observes a kernel being taken.
- **Verified by:** red first: the rewritten test asserts `replay_capable` before
  anything else and goes red on the current graph; the rewrite uses
  `QkNormRope`. Its head width comes from the runner's caps: the tape needs a
  pipeline that allows the threads its `attnvec_dyn_*` kernel needs, and head
  width 256 needs the fewest (512, against 1024 for the narrower widths), so the
  test uses 256, which the runner takes (cap 576, need 512). If the runner's cap
  were short for every admitted width, the test would print a loud
  `not exercised on this device` (which the dispatch workflow's guard turns red
  on a filtered run) and the tape's test would be blocked on a Mac. The
  `attnvec_dyn_*` kernels at head widths 64 and 128 are SHORT on the runner
  (need 1024, caps 512 to 896): untestable on CI at that thread need, and they
  wait on the SHORT-kernel line under "Blocked on a Mac".

### S2 — the whole-model arm, dense

- **Does:** a Metal arm in the teacher-forced tolerance comparison, scoring
  against the CPU reference, for dense models only (MoE waits for S9).
  - `ForcedOn` (`crates/infr-llama/src/seam/forced.rs`) has `CpuReference`,
    `Cpu` and `Vulkan`; add `Metal` (the variant is not `cfg`-gated, so it
    compiles on Linux).
  - `SeamModel::forced_logits` (`seam/model/forced.rs`) gets the arm, and
    `forced_run_metal` (`seam/forced.rs`) is modeled on `forced_run_vulkan`:
    `MetalBackend::new_with`, `metal_upload_bind`, the forced run with
    `route_scores = false`, and the dispatched-kernel list from S1 where Vulkan
    reads its own. Precision stays `None` until S8.
  - `check_cached` (`tolerance/gate/verdict.rs`) hard-codes `ForcedOn::Vulkan`
    today; it takes `on`. `tests/support/forced.rs` gets Metal's counterpart of
    `resident_device_for`. The Vulkan-only parts each get a decision:
    `check_cached`'s `greedy()` calls `SeamModel::greedy_tail_vulkan`, so Metal
    gets a greedy-tail arm or the greedy rows are skipped as `not_exercised`
    (the slice names which, and a skip is red on a filtered run);
    `forced_ctx_vulkan`'s context probe and `checked_device` (host-room and
    resident-VRAM checks on a Vulkan device) get a Metal counterpart reading the
    runner's working-set figure (`docs/backends/metal.md`), or a `not_exercised`
    skip; `settle` only formats a verdict and needs no change. The kernel list
    comes from S1's dispatched names, where Vulkan's `forced_run_vulkan` reads
    `built_kernel_names()`, which lists kernels built, not dispatched.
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
  exercised", and once plan 23 S9 retires the table Metal has no gate until S8
  lands (an open question below). Build and memory cost are unmeasured: run with
  `--test-threads=1` and record the runner's peak RSS in the dispatch workflow's
  step summary.
- **Runner caps:** the `attnvec_*` kernels at head widths 64 and 128 are SHORT
  on the runner, so a model with heads that wide takes the fallback for decode
  attention on CI, and `attnsplit32_*` (SHORT too) falls back to the 8-wide
  `attnsplit_*`. The route assertion says which kernel ran; the SHORT kernels
  wait on the SHORT-kernel line under "Blocked on a Mac".
- **Verified by:** red proof above; the leg then runs on every `main` push in
  `ci.yml`'s macOS job (owner decision). Closes `B-METAL-WHOLE-MODEL-CI`.

### S3 — per-op coverage, and the Q2_K, Q3_K, Q5_K embed fix

- **Does:** `metal_embed_gather_kern` (`exec.rs`) has no entry for Q2_K, Q3_K or
  Q5_K, though `infr_core::tensor::EMBED_GATHER_DTYPES` lists them, so
  `Op::EmbedGather` returns `Error::Unsupported` for such a `token_embd` at the
  first token. Add `embed_gather_q2k`, `_q3k` and `_q5k` to
  `shaders/embed_gather.metal`, reusing the `DEC16_*` decoders in
  `linear_decode.metal`. Add a test that sweeps every dtype in
  `EMBED_GATHER_DTYPES` using `infr_testkit::synth_weight` (it covers every
  dtype in `EMBED_GATHER_DTYPES`; the existing `embed_gather_matches_cpu` covers
  7 of the 20 formats `metal_embed_gather_kern` names). The sweep covers
  `EMBED_GATHER_DTYPES` plus every dtype `metal_embed_gather_kern` names, since
  MXFP4, NVFP4, TQ2_0 and TQ1_0 are not on the list. It builds F16 and BF16 with
  `f16_bytes` and `bf16_bytes`, not `synth_weight`, since random bits include
  NaN and infinity. Add parity tests for the ops with none: Softmax (the wide
  and the host paths), Hadamard, MulVec, CopyStrided, TopkMask and RmsNormAdd.
- **Verified by:** red first: the sweep fails on the three dtypes. Route
  assertions on the new kernels. Note the wide softmax kernel falls back to the
  host below its thread need; the runner's caps say which runs
  (`softmax_wide_f32` is within them).
- **Stale text fixed here:** the `docs/backends/metal.md` claim of "94 GPU
  parity tests ... every op" (the CI run executed 211), and the comment above
  `combined_gu: true` in `lib.rs`, which calls the fused gate/up form
  Vulkan-only two lines before turning it on.

### S4 — command-buffer status

- **Does:** after each `wait_until_completed` under `exec/`, read the command
  buffer's status and error and return `Error::Backend` with the mapping held in
  `policy.rs`. Closes `B-METAL-CMDBUF-ERROR-UNCHECKED`. Today nothing in
  `exec.rs` reads either.
- **Verified by:** a host unit test of the mapping in `tests/policy.rs` (CI
  cannot make a command buffer fail on demand; a forced GPU error waits for a
  Mac). Red first: the mapping test fails against a table that maps nothing.

### S5 — RoPE accuracy

- **Does:** `rope_ffn.metal` computes the frequency in the shader with `pow`.
  Vulkan takes host `rope_freqs` and `rope_angle.glsl`. Bind the host table and
  port `rope_angle.glsl` to MSL, including the MLA rope in `attention.metal`.
  Fast math is already off (`Pipelines::build` calls
  `set_fast_math_enabled(false)`), so the defect is the `pow` and the sine and
  cosine accuracy, not the compiler flag. Closes `B-METAL-ROPE-BUILTINS`.
- **Verified by:** a Metal counterpart of Vulkan's
  `ops::tests::rope_angle_matches_f64`, red first against the current shader.
  The bound is Vulkan's criterion: the frequency bit-identical to the host
  `rope_freqs`, and sine and cosine matching f64. If today's shader already
  passes it, the test stays as a guard that can fail, the red step is shown with
  a planted fault, and `B-METAL-ROPE-BUILTINS` closes as "no defect found"
  rather than as a fix.

### S6 — the masked key's V

- **Does:** a masked key's V multiplied by p = 0 spreads NaN or infinity into
  the sum (`attnvec_body`, `attnvec_q_body`, the flash diagonal). The shapes
  that reach it: a window edge inside the 32-key block (`attnvec_body`), more
  than one row past a row's causal end (`attnvec_q_body`), and the 8-row flash
  diagonal. A causal single-row decode never reads a masked key. Guard the
  product (read the Vulkan side's fix first and follow it). The Metal part of
  `B-MASKED-V-NAN`.
- **Verified by:** a parity test with a non-finite V under a masked key, at head
  width 256 (within the shader's `MAX_HD`), one case per shape above, red first.
  The occupancy cost of the guard waits for a Mac. The `attnvec_*` kernels at
  head widths 64 and 128 are SHORT on the runner (need 1024), so a masked-V case
  for them is untestable on CI and waits on the SHORT-kernel line under "Blocked
  on a Mac".

### S7 — review leftovers

- **Does:** the replayed `WriteKv` position is not bounds-checked
  (`writekv_dyn_*`; `B-METAL-SHADER-REVIEW`): add the capacity check, testable
  once S1 makes tapes record on CI. Delete the dead `linear_q4k_mr` and
  `linear_q6k_mr` kernels (the executor names only the `_mrv` forms). Add
  `cargo doc` for the Apple target to the `metal-check` job. Move the
  `native_kern` match (a local in `weight_qui`) into `policy.rs` and build the
  `weight_buf` refusal message from it (closing
  `B-METAL-DEQUANT-CACHE-MESSAGE`), since its doc comment still says the IQ2,
  IQ3, TQ and fp4 formats "fall here" though they have native kernels.
- **Stale text fixed here:** the `MetalCfg` doc in
  `crates/infr-core/src/config/mod.rs` naming `x86_64-apple-darwin`;
  `docs/backends/metal.md` saying the tape fingerprint uses bound-buffer
  addresses (it uses buffer uids, `replay_fp`) and calling the llama family
  "replay-safe" (plain `Rope` never tapes, see S16).
- **Verified by:** red first for the capacity check; the rest is deletion and
  docs, checked by the build and `cargo doc`.

### S8 — the precision report

- **Does:** give Metal an `op_phase` and a `ForcedLogits::precision`, so the
  shadow gate can build its emulated reference for a Metal run. Closes
  `B-METAL-PRECISION`; with S2 it closes `B-METAL-TOLERANCE-GATE` as far as CI
  can.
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
  bounds `attn_kv.comp`, and its `hd512` parity cases
  (`crates/infr-vulkan/tests/attn_decode_parity.rs`) test the `attn_decode`
  kernel: two Vulkan kernels, neither the Metal one. Raise the Metal cap, write
  Metal cases at both widths modeled on those, and keep the loud refusal above
  the new cap. Closes `B-METAL-HEAD-DIM-256` (rewritten: the entry's claim that
  no family needs it was wrong).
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
  reference. Update `B50`.
- **S12 — `Op::MoeSharedExpertAdd`.** Refused today (qwen35moe).
- **S13 — EXL3, dense.** Refused today (`Exl3Weights::Refused`, `seam/exl3.rs`'s
  `refuse_unsupported`); the `DenseF16Unpadded` route is nearly free. Plan 31
  S7e. A synthetic EXL3 weight checks it on CI; the whole-model case (Qwen3-0.6B
  EXL3) rides S2.
- **S14 — MoE expert coverage.** `moe_ffn_on_device` takes the device path only
  for Q4_K and Q6_K expert banks, separate gate and up, no per-expert down
  scale, `router_x == x`, `n_used <= 16` and widths that are multiples of 256.
  Lift each limit that a Vulkan kernel already passes. `B-METAL-MOE-COVERAGE`,
  `B100`.
- **S15 — the SWA ring KV.** `kv_swa_ring: false` in the Metal capabilities.
  Per-op parity first, then Gemma 3 1B as the whole-model case.
  `B-METAL-SWA-RING`. Replaces nothing on the GPU, so it is on when it passes.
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
- **S17 — multi-row argmax and `ArgmaxProb`.** `B-METAL-ARGMAX-ROWS`; MTP needs
  `ArgmaxProb`.
- **S18 — DeepSeek V4.** `Op::GatherI32` (hash routing) and `Op::Attention` with
  compressed keys are refused (`B-METAL-DSV4-COMPRESSED-ATTN`). Sinks and the
  key bias exist only on coupled caches and are not taped, and a canvas mask
  over Q8_0 is refused: DeepSeek V4 and DiffusionGemma only, and not in the
  backlog today; S18 files them. The `attention_canvas32_*` kernels are SHORT on
  the runner (need 1024, cap 704), so a canvas-mask case that reaches them takes
  `attention_canvas_*` there: untestable on CI, and it waits on the SHORT-kernel
  line under "Blocked on a Mac".

## Blocked on a Mac

Listed, not sliced; each needs numbers or hardware a runner cannot give.
`B-METAL-PERF-SWEEP` first, since every other perf item needs its numbers, then
`B-METAL-INT8-PATH`, `B-METAL-PREFILL-TILE-FLOOR`, Metal 4 tensor ops
(`B-METAL-TENSOR-OPS`), native mixed and quantized KV
(`B-METAL-KV-QUANT-NATIVE`: the dequant prepass stays off the tape),
`B-METAL-SHADER-FRONTEND-CACHE`, the Metal part of `B-BONSAI-GPU-OPT`, the
measurements that flip an off-by-default switch, a forced GPU error for S4, the
occupancy cost of S6, and Metal paging (`B35` phase 4, which also waits on plan
05's section 7). `B-PROF-METAL-TAPE` (replays are not counted;
`note_untimed_replay` is never called) and `B-METAL-BENCH-DRIVER` (no segmented
bench runner) are CI-checkable in part: a guard test can assert the counter and
the driver's refusal, and the timings wait. The 20 kernels the runner is SHORT
on (listed in `docs/backends/metal.md`) need their parity and route tests run on
a device whose `maxTotalThreadsPerThreadgroup` is at least 1024 for them; until
then CI covers their fallbacks only.

## Risks

- **CI is not a Mac.** Caps and compiler may differ from real hardware. S1's
  route assertions make a fallback visible, the runner's caps are recorded, and
  a kernel the runner cannot take is not called verified.
- **Blind iteration is slow:** each loop is a build, a queue wait and a run (the
  figures in run 49049926541 are one sample, not a bound).
- **Plan 23 S9 could leave Metal with no gate** if it retires the table before
  S8.
- **The model cache** is near its limit; the whole-model leg must not add a
  model without checking the budget. Runner memory is shared; S2 measures peak
  RSS.
- **A paravirtual device** may take different code paths than Apple silicon; the
  front-end figures from that run (`B-METAL-SHADER-FRONTEND-CACHE`) are not
  representative either.

## Open questions for the owner

1. **Which rows score Metal?** Score it against the Float and KvQ8 rows measured
   on Vulkan, or give Metal rows of its own? Metal's rounding differs, and
   borrowed rows hide that; own rows need a Mac to measure honestly.
2. **Is S8 a prerequisite of plan 23 S9?** If the table retires first, Metal has
   no gate in between.
3. **Copy the `macos` job's Metal steps, or a reusable workflow?** A reusable
   workflow changes the check's name; does branch protection match it?
4. **`B-MACOS-DEFAULT-BACKEND`:** should a Mac with no `--dev` default to Metal?
   Today `resolve_backend` falls back to `Vulkan(None)` with no device.
5. **Does plan 38 S4** (Metal `PQ2_0M`) wait for S2 and S8? Its op-level check
   may need only S1 and a Metal write and read; its whole-model check would need
   S2, and the shadow gate S8. Decide, then plan 38 can say so.

## When it ships

Each slice deletes its backlog entries as it lands. Leftovers go to
`docs/backlog.md`; this file is deleted when S18 and the open questions are
done, and what it established moves to `docs/backends/metal.md` and
`docs/testing/gpu-tolerance.md`.
