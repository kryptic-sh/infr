# Metal and macOS: parity, op fusions, and kernel speed

**Status:** unified Mac/Metal plan (2026-12-26; folds in Metal kernel speed, KV
parity, segmented benchmarks, and Metal op-fusion parity; extended 2026-12-30
with full MoE device-path coverage in S14 and S19–S21). Part 1 (CI parity):
approved 2026-12-13; S0, S1, S4 (code), S5 (host `rope_freqs` + MSL
`exact_div`/`rope_sincos` code), S6 (Metal masked-V `pw != 0` vector & 8-row
flash diagonal guards code), S9 (`Op::MoeRoute` + MoE error hygiene code), S10
(`MAX_HD = 512`), S11 (MoE gating code), S12 (`Op::MoeSharedExpertAdd`), S13
(`Exl3Weights::DenseF16Unpadded`), S14 (full MoE device-path expansion +
`gpt-oss` biases code), S15 (SWA ring KV `kv_swa_ring: true` code), S16
(`RmsNormAdd` + plain `Op::Rope` `rope_f32_dyn` in decode replay tape code), S17
(multi-row `Argmax` + `ArgmaxProb` code), S18 (`GatherI32` + compressed
`Attention` code), S19 (`half`-cast prefill GEMM row-scale overflow protection
code), S20 (`embed_gather` 7 grid-table IQ + expanded `_mrv` multi-row GEMV
code), and S21 (`_dyn` decode-replay coverage + strided inputs +
`Softmax { scale_buf }` + `Penalties` code) landed in `crates/infr-metal`
(awaiting real Apple Silicon / macOS CI verification). Parts 2 (op fusions) and
3 (Apple Silicon kernel speed & segmented benchmarks): not started (Part 3
bench-runner prep is CI-verifiable; kernel speed slices wait on real Apple
Silicon hardware).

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

### S5 — RoPE accuracy (code done; macOS CI verification open)

- **Implemented (`crates/infr-metal/shaders/{common,rope_ffn,attention}.metal`,
  `src/lib.rs`, `src/exec/{norm_rope,attention_mla}.rs`,
  `tests/parity/norm_rope.rs`, `tests/policy.rs`):** ported `exact_div.glsl` and
  `rope_angle.glsl` (`exact_div`, `rope_two_prod`, `rope_pio2_rem`,
  `rope_sincos` with `ROPE_SINCOS_MAX == infr_core::math::ROPE_ANGLE_MAX`) to
  `common.metal`, added cached host `MetalBackend::rope_freq_table` buffers, and
  bound the host `rope_freqs` table across `rope_f32`, `rope_f32_dyn`,
  `qknormrope_f32`, `qknormrope_wide_f32`, and all 8 `mla_f16kv*` kernels (no
  shader `pow(p.theta, ...)` remains). Added Metal's `rope_angle_matches_f64`
  and `rope_high_position_accuracy_parity` tests in
  `crates/infr-metal/tests/parity/norm_rope.rs`.
- **Remaining:** macOS CI verification.

### S6 — the masked key's V (code done; macOS CI verification open)

- **Implemented (`crates/infr-metal/shaders/{attention,kv_cache}.metal`,
  `tests/parity/attention.rs`, `docs/backlog/masked-v-nan-left.md`):** guarded
  masked-key V loads and products (`if (pw != 0.0f)`) in `attnvec_body`,
  `attnvec_q_body`, `ATTN_BIAS_KERNEL`, `ATTN_SINKS_BIAS_KERNEL`, and on edge
  and 8-row diagonal blocks in `attnflash_f16kv`, `attnflash2_f16kv_t`, and
  `attnflash2_q8kv_t` (keeping interior flash blocks on the fast
  `simdgroup_matrix` MMA path). Added head-width-256 non-finite V parity tests
  (`attention_masked_nonfinite_v_hd256_vec_and_diagonal`) covering window edges
  inside a 32-key block, multi-row past-causal keys, and the 8-row flash causal
  and window diagonals, and trimmed the closed Metal items from
  [`masked-v-nan-left`](../backlog/masked-v-nan-left.md).
- **Remaining:** macOS CI verification (`attnvec_*` at head widths 64 and 128
  remain SHORT on the runner and wait for a real Mac; occupancy of the other
  guards waits for a Mac).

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

### S9 — `Op::MoeRoute`, and the MoE panics become errors (code done; macOS CI open)

- **Implemented (`crates/infr-metal/shaders/moe.metal`, `exec/moe.rs`,
  `policy.rs`):** `Op::MoeRoute` (with `dst_scores: Some(_)` and `None`, across
  all four `MoeGating` modes, optional `router_b`, optional `exp_probs_b`, and
  group-limited `-inf` masking, sharing `moe_softmax_stats`, `moe_group_mask`,
  and `moe_select_topk` with `moe_topk` plus a host fallback past 1024 experts /
  64 groups), and MoE error hygiene turning unbound/bad-shape MoE panics into
  clean `Error::Unsupported` / `Error::Backend` refusals, with parity tests in
  `crates/infr-metal/tests/parity/moe.rs`.
- **Remaining:** macOS CI verification and adding `SYNTHETIC_MOE` to S2's
  whole-model list once S2 lands.

### S10 — head width 512 (Gemma 4), `replay_shape` hd512 & CI verification (`MAX_HD = 512` implemented)

- **Implemented (`crates/infr-metal/shaders/attention.metal`,
  `exec/attention.rs`, `exec/msa.rs`):** `MAX_HD` is raised to `512` and static
  attention / MSA accept `head_dim <= 512` while refusing larger heads.
- **Remaining:** `replay_shape` and `dyn_attnvec_kern` still admit only head
  widths 64, 128, and 256 (so `head_dim == 512` stays on static attention unless
  extended), and macOS CI parity (`head_dim = 256` and `512` with route
  assertions; `head_dim = 512` may require a real Mac if the runner's thread cap
  falls short).

### Features, after S10 (all on by default per the owner, unless they replace a GPU kernel)

- **S11 — MoE gating (implemented for `MoeGating`, `norm_w`,
  `n_expert_groups > 1`; CI open).**
  `MoeGating::{Sigmoid, SqrtSoftplus, SoftmaxWeight}`, `norm_w: false`, and
  `n_expert_groups > 1` are implemented in `shaders/moe.metal`, `policy.rs`, and
  `exec/moe.rs`; `weight_before: true` still falls back to `moe_ffn_host` via
  `moe_ffn_on_device`. Remaining: macOS CI verification and a device path for
  `weight_before` if needed.
- **S12 — `Op::MoeSharedExpertAdd` (implemented; CI open).** Implemented in
  `shaders/moe.metal`, `policy.rs`, `exec.rs`, `exec/moe.rs`, and
  `exec/replay.rs`; macOS CI verification remains.
- **S13 — EXL3, dense (code done; macOS CI verification open).** Enabled
  `Capabilities::exl3 = Exl3Weights::DenseF16Unpadded` (`policy::EXL3_WEIGHTS`)
  in `crates/infr-metal/src/lib.rs` (admitted cleanly by `seam/exl3.rs`), with
  policy and backend unit tests in
  `crates/infr-metal/tests/{policy,backend}.rs`.
  [model-formats](model-formats.md) S7e. Remaining: macOS CI verification and
  whole-model Qwen3-0.6B EXL3 check riding S2.
- **S14 — MoE expert coverage (code done; macOS CI verification open).**
  `moe_expert_kerns` and `shaders/moe.metal` now cover 25 on-device formats
  (`Q4K`, `Q6K`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2K`, `Q3K`, `Q5K`,
  `MXFP4`, `NVFP4`, `IQ4_NL`, `IQ4_XS`, `IQ2_S`, `IQ3_S`, Bonsai `Q2_0`/`PQ2_0`/
  `TQ2_0`/`Q1_0`/`PQ1_0`/`TQ1_0`/`PTQ1_0`, `F16`, and `BF16`);
  `moe_ffn_on_device` lifts `fused_gate_up` (Gemma 4 MoE, DiffusionGemma,
  `gpt-oss` — see
  [`metal-diffusion-gemma-unvalidated`](../backlog/metal-diffusion-gemma-unvalidated.md)),
  `ungated` (`nemotron_h_moe`), `weight_before` (`llama4`), `down_scale`,
  non-256-multiple `ne`/`n_ff_exp` (per-format block alignment with bounds
  guards), `router_ne != ne`, and `n_used > 16`; and `policy.rs` + `exec/moe.rs`
  lift the compile-time refusal of `Op::MoeFfn` `router_b`, `gate_exps_b`,
  `up_exps_b`, and `down_exps_b` on both the GPU (`moe_act_f32` / `moe_reduce` /
  `add_bias_f32`) and host fallback paths. Remaining: verify each lifted format,
  layout, and bias path on macOS CI with the route-asserted parity tests in
  `crates/infr-metal/tests/parity/moe.rs`.
- **S15 — the SWA ring KV (code done; macOS CI verification open).** Enabled
  `Capabilities::kv_swa_ring = true` in `crates/infr-metal/src/lib.rs` with
  modulo-`cap_rows` ring addressing across `WriteKv` (all static and `_dyn`
  formats in `shaders/kv_cache.metal` and `exec/kv_write.rs`), fused
  `Rope`/`QkNormRope` → `WriteKv` (`shaders/rope_ffn.metal`,
  `exec/norm_rope.rs`), and `Attention` (plain, split, vector flash, `_dyn`
  replay, sinks/bias, compressed, Q8, and decoupled-quant prepass in
  `shaders/attention.metal`, `shaders/kv_cache.metal`, and `exec/attention.rs`),
  plus ring-aware `policy::check_decode_position` and CPU parity tests in
  `crates/infr-metal/tests/parity/swa_ring.rs` covering prefill wrap-around,
  multi-step decode wrap, fused rope writes, and `_dyn` decode replay.
  Remaining: macOS CI verification and Gemma 3 1B whole-model check.
- **S16 — plain `Op::Rope` in the tape (`Op::RmsNormAdd` + `rope_f32_dyn` code
  done; macOS CI verification open).** `Op::RmsNormAdd` and single-row plain
  `Op::Rope` (`rope_f32_dyn` in `shaders/rope_ffn.metal`, `exec/norm_rope.rs`,
  and `exec/replay.rs`) are admitted by `replay_shape` and
  `execute_graph_chain`, with unit tests in `crates/infr-metal/tests/policy.rs`
  and `exec/exec_tests.rs` and bit-identical `_dyn` vs static parity tests in
  `crates/infr-metal/tests/parity/decode_tape_dyn.rs` (NORM/NEOX, partial
  `rope_dim`, `freq_factors`, `backward`). The taped `attnvec_dyn_*` kernels at
  head widths 64 and 128 remain SHORT on the CI runner (need 1024), while
  `hd = 256` (512 threads) and MLA/MSA anchors run on CI. Remaining: macOS CI
  verification.
- **S17 — multi-row argmax and `ArgmaxProb` (code done; macOS CI open).**
  Implemented multi-row `Op::Argmax` (`rows >= 1`, single-stage `argmax_f32` and
  two-stage `argmax_f32_stage1`/`2`) and fused `Op::ArgmaxProb`
  (`argmax_prob_f32`, `argmax_prob_f32_stage1`/`2` with NaN-safe online-softmax
  reduction) in `shaders/elementwise_norms.metal`, `exec/sample.rs`,
  `exec/replay.rs` (admitting `Op::ArgmaxProb` to decode replay and chains), and
  `lib.rs` (`Capabilities::argmax_rows = true`, `argmax_prob = true`), with
  route-asserted CPU parity tests in
  `crates/infr-metal/tests/parity/resident_decode.rs`. Remaining: Apple Silicon
  CI verification.
- **S18 — DeepSeek V4 (`Op::GatherI32` & compressed `Attention` implemented;
  remaining exclusions & CI open).** `Op::GatherI32`
  (`shaders/elementwise_norms.metal`, `exec/data_movement.rs`, `exec/replay.rs`)
  and `Op::Attention { comp: Some(_) }` (`attention_comp_f16kv`,
  `attention_comp_f32` in `shaders/attention.metal`, `exec/attention.rs`) are
  implemented and `refuse_dsv4_compressed_on_gpu` allows Metal. Remaining:
  `AttnMask::Canvas` over a `Q8_0` KV cache (`exec/attention.rs`) and decode
  replay for `comp` / `sinks` remain refused, and macOS CI parity remains open
  (`attention_canvas32_*` kernels are SHORT on the runner, needing 1024 vs cap
  704).
- **S19 — Large-activation overflow protection (`half`-cast prefill GEMMs; code
  done, awaiting Apple Silicon CI).** Added power-of-two per-row activation
  scaling (`row_scale_f16` and `cast_f32_f16_srow` in `shaders/linear.metal`)
  across all four `half`-cast prefill GEMM paths (`MOE_CMM_KERNEL`,
  `CMM_KERNEL`, `CMMKS_KERNEL` + `cmm_ks_reduce`, and `HGEMM_KERNEL`), keeping
  normal-range rows (`<= 65504.0`) bit-identical and avoiding `half` overflow
  past `65504.0`, plus Metal parity tests in
  `crates/infr-metal/tests/parity/{linear,moe}.rs`, cross-linking
  [`gpu-large-activation-overflow`](../backlog/gpu-large-activation-overflow.md).
  Remaining: Apple Silicon CI verification.
- **S20 — Multi-row GEMV (`_mrv`, `m = 2..=8`) and `embed_gather` IQ parity
  (code done, awaiting Apple Silicon CI).** Expanded Metal's token-parallel
  multi-row GEMV (`_mrv`, `m = 2..=8`) via single-body MSL macros
  (`MRV_BODY_KERNEL`, `MRV_DEC16_KERNEL`, `MRV_FLOAT_KERNEL` in
  `shaders/linear.metal`) and wired them in `exec/linear.rs` across `Q4_0`,
  `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q5_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`,
  `MXFP4`, `NVFP4`, `F16`, `BF16`, and `F32` (alongside `Q4K`/`Q6K`), and added
  route-asserted CPU parity tests for both the expanded `_mrv` suite and all 7
  grid-table IQ `embed_gather` kernels (`Iq1S`, `Iq1M`, `Iq2Xxs`, `Iq2Xs`,
  `Iq2S`, `Iq3Xxs`, `Iq3S` in `shaders/embed_gather.metal` and
  `exec/embed_kernels.rs`). Remaining: Apple Silicon CI verification.
- **S21 — Metal `_dyn` decode-replay coverage (code done, awaiting Apple Silicon
  CI).** Closed the remaining `_dyn` decode-replay exclusions in
  `crates/infr-metal/src/exec/replay.rs` and `policy.rs`: added single-body
  `writekv_dyn_{q4_1,q5_0,q5_1,bf16,f32}` kernels in `shaders/kv_cache.metal`,
  `penalties_f32` / `penalties_f32_dyn` / `hist_log_f32`
  (`gpu_penalties: true`), `attn_temp_f32_dyn`, `ssmax_f32_dyn`,
  `mla_f16kv*_dyn`, `topk_mask_*_dyn`, `lightning_indexer_f16kv_dyn`,
  `lightning_indexer_cand_{src,dst}_f16kv_dyn`, `msa_indexer_{f32,f16kv}_dyn`,
  `msa_attention_{f32,f16kv}_dyn`, `index_pool_select_f32_dyn`, live `i32`
  positions + strided inputs on `QkNorm`, `Rope`, `QkNormRope`, `WriteKv`, and
  `DeltaNet`, and `Softmax { scale_buf }`, plus `policy.rs` bounds validation
  and record-once replay parity tests in
  `crates/infr-metal/tests/parity/decode_tape_dyn.rs`. Remaining: Apple Silicon
  CI verification.

## Blocked on a Mac

Listed, not sliced; each needs numbers or hardware a runner cannot give. The
M3 Pro standard sweep landed in
[`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md) (leaving
[`metal-perf-sweep`](../backlog/metal-perf-sweep.md) for `Q2_K` and `Q3_K`
`kernels.metal.kquant_native` on and off); next are
[`metal-prefill-levers`](../backlog/metal-prefill-levers.md), Metal 4 tensor ops
([`metal-prefill-levers`](../backlog/metal-prefill-levers.md)), native mixed and
quantized KV ([`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md):
the dequant prepass stays off the tape),
[`metal-shader-front-end-cost`](../backlog/metal-shader-front-end-cost.md), the
Metal part of [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md), the
measurements that flip an off-by-default switch, a forced GPU error for S4, the
occupancy cost of S6's other guards, and Metal paging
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
4. **Resolved:** on macOS with no `--dev`, `resolve_backend` now defaults to
   `Backend::Metal`, and `infr-vulkan` / `glslc` are decoupled from macOS
   builds.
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
`docs/backlog/`; this file is deleted when S21, F1–F2, K0–K5, and the open
questions are done, and what it established moves to `docs/backends/metal.md`
and `docs/testing/gpu-tolerance.md`.
