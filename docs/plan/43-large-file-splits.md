# 43 — Large files into modules

**Status:** planned 2026-12-21 on the owner's request (seams that are fine but
sit in files that should be broken up); what is left is below. The standing rule
is `AGENTS.md`'s "File size"; this plan is the work for the files already past
its limits. The owner put this work, with the accuracy and performance work,
ahead of new model support (2026-12-21). Behaviour changes that some splits need
first are plan 42's; "Build order and sequencing with plan 42" orders the two.

## Why

The busiest files are the largest. As of 2026-12-21 (`wc -l` split into
production and the `#[cfg(test)] mod` blocks or test files,
`git log --name-only` since 2026-11-21):

| File                              | Production | Tests  | Commits in 30 days |
| --------------------------------- | ---------- | ------ | ------------------ |
| `infr-vulkan/src/recorder.rs`     | 14,277     | 9,081  | 124                |
| `infr-vulkan/src/adapter.rs`      | 9,676      | 10,712 | 127                |
| `infr-vulkan/src/lib.rs`          | 9,281      | 3,880  | 124                |
| `infr-vulkan/src/tuning/tests.rs` | none       | 3,935  | 95                 |
| `infr-llama/src/seam/mod.rs`      | 7,931      | 6,436  | 84                 |
| `infr-vulkan/build.rs`            | 5,423      | none   | 76                 |
| `infr-llama/src/seam/runner.rs`   | 7,725      | 5,939  | 75                 |
| `infr-vulkan/src/gemm.rs`         | 5,305      | 1,383  | 68                 |
| `infr-llama/src/seam/model.rs`    | 3,694      | 672    | 58                 |
| `infr-cli/src/main.rs`            | 4,869      | 3,196  | 53                 |
| `infr-cpu/src/lib.rs`             | 5,647      | 2,620  | 37                 |
| `infr-llama/tests/cpu_backend.rs` | none       | 6,569  | 37                 |
| `infr-llama/src/config.rs`        | 3,263      | 3,535  | 24                 |
| `infr-server/src/lib.rs`          | 3,602      | 4,186  | 19                 |
| `infr-metal/src/exec.rs`          | 5,760      | 966    | 14                 |
| `infr-cpu/src/kernels.rs`         | 7,443      | 3,818  | 9                  |

The survey of the rest of the tree added these, all past the limits in
`AGENTS.md`:

| File                                              | Production | Tests |
| ------------------------------------------------- | ---------- | ----- |
| `infr-vulkan/src/pager.rs`                        | 2,849      | 689   |
| `infr-llama/src/mtp/mod.rs`                       | 2,889      | 366   |
| `infr-core/src/graph.rs`                          | 2,260      | 1,425 |
| `infr-llama/src/tolerance/gate.rs`                | 1,843      | 523   |
| `infr-vulkan/src/kernel_precision/elementwise.rs` | none       | 3,398 |
| `infr-llama/tests/synthetic_deepseek2.rs`         | none       | 4,399 |
| `infr-llama/tests/seam_op_parity.rs`              | none       | 9,243 |
| `infr-metal/tests/parity.rs`                      | none       | 6,610 |
| `infr-llama/src/seam/model/vram_limit_tests.rs`   | none       | 3,389 |
| `infr-vulkan/src/kernel_precision.rs`             | none       | 3,098 |

Every change to one of these makes a reader or a model load thousands of lines
to touch a few, reviews read less of what they are shown, and two sessions
editing one file collide.

## Rules for every slice

**A split is a move, and a move here can still change behaviour.** `AGENTS.md`'s
"File size" section holds the standing checks (profiler sites, the source
scanners, the `nextest list` inventory, the `--color-moved` diff and the
dedent/rustfmt identity check for moved test modules); each slice's review
checks them by name. What is specific to this plan:

- The raw-end allowlist in `infr-vulkan`'s `lib_tests/staging.rs` names the file
  of the method holding a raw end; a move of such a method updates it in the
  same commit.
- `infr-llama` has a `config/` beside `infr-core`'s. In
  `infr-core/src/config/tests.rs`, the unprefixed-name guard
  (`scan_trees_for_unprefixed_env_names`) and
  `every_allowed_foreign_env_name_is_still_read` skip any path ending
  `config/tests.rs`; the `INFR_*` env-read guard and `scan_for_keys` do not. So
  that directory's tests stay in `config/config_tests.rs` and
  `config/config_tests/`, which every scan reads, and no file there is named
  `tests.rs`.

Then:

- **Split along the seams the code already has**: one responsibility per module,
  named for what it owns. Never by line count. The same op families have the
  same module names in every crate: `attention`, `linear`, `moe`, `norm_rope`,
  `recurrent` (DeltaNet and short conv), `sample`, `misc`.
- **The public surface stays where it was.** Items that move out of a module
  callers use are re-exported from it, so no caller changes in a move commit.
- **Visibility widens only as far as needed**: `pub(super)` or `pub(crate)`,
  never `pub`.
- **A step that is not a move lands on its own**: a context struct that lets a
  long function be cut is a refactor commit, reviewed as one, before the moves
  that use it.
- **The gate:** the full gate; the mutations clippy and tests where the moved
  code has `feature = "mutations"` arms; CI's macOS leg where it has
  `target_os = "macos"` arms; the Windows cross-check clippy for `infr-vulkan`.
  For the GPU crates, the tolerance gate on the RX 7900 XTX for one model per
  architecture the moved code serves, because CI runs no GPU. A move in a crate
  listed in `REFERENCE_CRATES` (`infr-llama/build.rs`) invalidates the CPU
  reference cache, so that run recomputes its references: plan the time.
- **Freeze, split, rebase, per slice.** A split rewrites a file other sessions
  edit, and git does not follow code into new files on a rebase. Before a slice,
  the orchestrator asks every session with open work in that file to land or
  park it. The slice's move commits are pushed together, so one CI run covers
  them; the sessions rebase onto it. A slice whose review finds a problem it
  cannot fix within the sitting is dropped and redone, rather than holding the
  file frozen. Plans with open work in these files: 23 (S10), 39 (Metal
  `exec.rs`) and 41 (from S0a). The orchestrator checks each before a slice.

## Slices, in build order

### M16 — `tolerance/gate.rs` to `tolerance/gate/`

Before plan 41's S4 and plan 39's `check_cached` change. These unlanded branches
touch the file: `intel/tolerance-stack`, `windows-9060xt/refcache-floor-entries`
and `xtx-win/s6-pq2_0m-kv-parked`. `gate.rs` becomes:

- `mod.rs`: `Event`, `Log`, the prompt and depth constants (`N_DECODE`,
  `SMALL_UBATCH`, `PROMPTS`, `DEEP_DEPTH`, `DEEP_TAIL`, `DEEP_TEXT_SHA256`,
  `DEEP_CANARY_TOKENS`), `deep_prompt_len`, `Case`, `real_prompts`, `argmax`;
- `configs.rs`: `GpuConfig`, `GPU_CONFIGS`, `gpu_config`, `vulkan_float*`,
  `kv_types`, `Overridden`, `overridden`, `TUNE_PATH`, `tune_slots`;
- `runs.rs`: `entry`, the `*_RUNS` tables, `runs_for`, `deep_runs_for`,
  `KEPT_UNDER_YARN`, `RopeRuns`, `runs_under_rope`, `capacity_verdict`,
  `FileIdentity`, `check_file`;
- `reference.rs`: `forced*` (including `forced_reference`), `check_along`,
  `Reference`;
- `evaluate.rs`: `Scored`, `try_score*`, `score_routing`, `EmulatedOutcome`,
  `GateMode`, `RunOutcome`, `Evaluation`, `Comparison`, `evaluate_with*`, and
  the private helpers after `evaluate_with_emulation`
  (`classify_emulated_error`, `emulated_lines`, `tail_without_boundary`,
  `without_int8_kernels`);
- `verdict.rs`: `Verdict`, `check`, `check_cached`.

Cutting `evaluate_with_emulation` at its steps is a separate refactor commit
after the moves. Gate: the full gate, and one model through the XTX tolerance
gate printing the same verdict lines, on a cold cache.

### M5 — `seam/runner.rs`, the second cut

The session start, the mixer emits, the weight loading, the batched prefill and
the decode loop are in `seam/runner/`. `generate_dense_backend_bound` still
holds the session set-up, the per-layer `build` closure, the DiffusionGemma
denoise and the speculative verify, and `runner.rs` is still past the file-size
limit. Its `feature = "mutations"` arms and `cfg(test)` items move with their
code; the gate includes the mutations clippy and tests.

### M8 — `new_selected`

`new_selected` in `infr-vulkan/src/init.rs`, cut along its feature-chain,
extension-list and capability phases. A step that is not a move, so it lands on
its own.

### M14 — `infr-cpu/src/kernels.rs`, only when it is next worked on

Dot-product kernels by format, each module holding its format's one-row and
batch variants:

- root `kernels.rs`: the SIMD load helpers, `vec_dot_q8_any`, the activations;
- `q2k`, `q3k`, `q4k`, `q5k`, `q6k`, `q8_0`, `iq4xs`;
- `iquant`: iq1s, iq1m, iq2\*, iq3\*;
- `ternary`: tq1_0, tq2_0, ptq1_0, q1_0, q2_0, and `vec_dot_i8_blocks_q8x32`,
  the scalar helper only the `q1_0` and `ptq1_0` batch paths call;
- `block32`: q4_0, q4_1, q5_0, q5_1, q8_0_32, q32_batch8;
- `fp4`: iq4nl, mxfp4, nvfp4;
- `dots`: `Dots`, `fma_twin!`, the f16 dots, axpy, narrow.

`hi`, `tier_tests`, `batch_tier_tests`, `neon` and `rows` reach the tier
functions through `super::`, so those become `pub(super)` with a glob `use`. The
macros (`fma_twin!`, the `dot_*_body!` family) must stay defined before the
modules using them. It is the riskiest move here (dense `cfg` arms by
instruction set) on the least-edited file, so it is not scheduled: the next
slice that needs to change it does this split first.

It ends by splitting its tests (`kernels/kernel_tests.rs`) along the same seams.

### M20 — `infr-metal/shaders/linear.metal`, decoders apart

The lowest priority, and Metal-only (compiled only by CI's macOS leg).
`linear.metal` (2,209 lines) holds two things: the per-format `DEC16_*` decoder
macros and their block constants (everything between the f32/f16/bf16 kernels
and the first GEMV macro), and the GEMV, row-tiled, GEMM, multi-row and
half-fragment kernels those macros instantiate. The decoders go to
`linear_decode.metal`, listed ahead of `linear.metal` in `MSL_PARTS`
(`infr-metal/src/shaders.rs`), whose order is load-bearing (MSL needs define
before use; `embed_gather.metal` must stay after both), which gains one more
entry. `infr-metal/tests/kernel_names.rs` has five
`include_str!("../shaders/linear.metal")` sites; only two need the decoder file:
`q5k_reconstructs_four_codes_per_word` (the `uint packed = …` check) and
`q4k_q5k_use_wide_headers_only_for_cooperative_prefill` (`load_k4_header`,
`decode16_q4k`, `DEC16_Q4K`). Those two read the concatenation of both files;
the other three stay on `linear.metal`. Plan 39's S3 adds embed-gather kernels
that reuse these decoders, so M20 goes after S3, and plan 39's wording ("the
`DEC16_*` decoders in `linear.metal`") changes to `linear_decode.metal` when M20
lands. Gate: the macOS leg, whose verdict is awaited before the next Metal
slice.

### Left by the earlier splits

Not scheduled.

- `adapter/lower/attention.rs` is past the file-size limit. `mla`,
  `lightning_indexer`, `topk_mask`, `compress_pool` and `gather_rows`, with the
  two MLA bounds, leave it for a module of their own, and the `attention`
  function, most of the file, needs a refactor slice of its own. Keep one
  function per op, so `lower_op` stays exhaustive over `Op`, and no `instrument`
  attribute on them, so each op records one profiler site. A baseline for that:
  after the move into `adapter/lower/`, 23 of the 26 `gpu_seam_tolerance` tests
  passed on the RX 7900 XTX (RADV, Mesa 26.3.2); `bonsai2`, `exl3_qwen3` and
  `qwen3` failed on the same lines at `e179c15e`, the tree before the move, and
  every figure `qwen3` printed was the same on both.
- `adapter/linear_route.rs` is past the file-size limit.
- `MoePagerSession` stays one module with its types (`pager/moe.rs`); its role
  seams (setup and registration, staging, fills, stats) are where a follow-up
  would cut.
- `generate_mtp_spec_core` (`mtp/spec.rs`) is still one long function; cutting
  it is a refactor.
- `infr-vulkan/src/recorder.rs` (2,156 lines) and `infr-metal/src/exec.rs`
  (1,866) are still past the file-size limit; no seam is chosen yet.

## Build order and sequencing with plan 42

M16, M5, M8, M14, then M20 (after plan 39's S3). This plan is cleanup, behind
the accuracy and speed work (owner, 2026-12-22).

Constraints:

- M16 before plan 41's S4 and plan 39's `check_cached` change.
- M5 before R9, which edits the runner's denoise branch.
- M20 after plan 39's S3.

## Left as they are

By decision, with the reason:

- `infr-core/src/iquant_grids.rs`: lookup tables from llama.cpp.
- `infr-core/src/graph/op.rs`: above the split threshold on purpose. `Op` is one
  enum with its `kind` and `io`, and stays whole.
- `infr-vulkan/src/tuning/families.rs`: one `PARAMS` list. Splitting it is not a
  move, since it needs a compile-time rebuild of the list; left as one list, and
  the owner may revisit.
- `infr-llama/src/tolerance/known_defects/defects.rs` and
  `infr-vulkan/src/precision_table.rs`: declarative tables.
- `infr-vulkan/shaders/native_decode.glsl`: one block per format, and a build
  reads one of them.
- The Metal `.metal` sources other than `linear.metal` (M20): each is at most
  1,354 lines, one domain per file, already concatenated by `MSL_PARTS`.
- `infr-hub/src/pull.rs`: 1,056 production lines of one responsibility (pulling
  a repo's files into the HF cache), inside the 1,500-line split line.
- The test-only `kernel_precision` harnesses: split by family, and
  `kernel_precision.rs` is under the test-file limit since plan 41's S0a.
- The test files under 3,000 lines.

## Risks

- **Collisions with other sessions.** A split rewrites a file others edit.
  Handled by the freeze, split, rebase rule; the cost is a rebase per open
  branch right after each slice.
- **A move that changes behaviour.** The checks in `AGENTS.md`'s "File size"
  section are what catch it; the GPU run covers only the architectures it runs.
- **`cfg` arms compiled only in CI.** The Apple-target and aarch64 clippy
  locally where they cover the crate; a slice with macOS arms waits for that
  leg's verdict before the next slice of the same file.
