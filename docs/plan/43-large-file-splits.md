# 43 — Large files into modules

**Status:** planned 2026-12-21 on the owner's request (seams that are fine but
sit in files that should be broken up). Not started. The owner put this work,
with the accuracy and performance work, ahead of new model support (2026-12-21).
Behaviour changes that some splits need first are plan 42's; "Sequencing with
plan 42" orders the two. The runner split that `B190` tracked is M5.

## Why

The busiest files are the largest. As of 2026-12-21 (`wc -l`, the
`#[cfg(test)] mod` blocks, `git log --name-only` since 2026-11-21):

| File                              | Lines  | Inline tests | Commits in 30 days |
| --------------------------------- | ------ | ------------ | ------------------ |
| `infr-vulkan/src/recorder.rs`     | 23,407 | 9,131        | 126                |
| `infr-vulkan/src/adapter.rs`      | 20,443 | 10,762       | 125                |
| `infr-vulkan/src/lib.rs`          | 13,164 | 3,878        | 123                |
| `infr-vulkan/src/tuning/tests.rs` | 3,935  | all          | 96                 |
| `infr-llama/src/seam/mod.rs`      | 14,377 | 6,432        | 84                 |
| `infr-vulkan/build.rs`            | 5,423  | none         | 78                 |
| `infr-llama/src/seam/runner.rs`   | 13,663 | 5,938        | 75                 |
| `infr-vulkan/src/gemm.rs`         | 6,688  | 1,382        | 70                 |
| `infr-llama/src/seam/model.rs`    | 4,367  | 665          | 57                 |
| `infr-cli/src/main.rs`            | 8,026  | 3,171        | 51                 |
| `infr-cpu/src/lib.rs`             | 8,268  | 2,618        | 36                 |
| `infr-llama/tests/cpu_backend.rs` | 6,572  | all          | 36                 |
| `infr-llama/src/config.rs`        | 6,776  | 3,534        | 23                 |
| `infr-server/src/lib.rs`          | 7,787  | 4,185        | 19                 |
| `infr-metal/src/exec.rs`          | 6,726  | 965          | 14                 |
| `infr-cpu/src/kernels.rs`         | 11,261 | 3,817        | 9                  |

Every change to one of these makes a reader or a model load thousands of lines
to touch a few, reviews read less of what they are shown, and two sessions
editing one file collide. Over 50k of these lines are inline test modules, which
can move out without touching production code.

## Rules for every slice

**A split is a move, and a move here can still change behaviour.** Each slice
checks these, by name, in its review:

- **Profiler sites.** `infr_prof::instrument` names each site with
  `module_path!()`, so a moved function's profiler name changes; and an `impl`
  block carrying `#[cfg_attr(feature = "profile", infr_prof::instrument)]` that
  is split into child-module blocks loses instrumentation unless each new block
  carries the attribute. Every new `impl` block copies it, and `docs/perf/` text
  naming a moved site is updated.
- **Source scanners.** Tests that read source files by path: the env-read guard
  and key scans in `config/tests.rs` (they read `src/`, `tests/` and
  `build.rs`), `precision.rs`'s `recorder_sources` (it reads `recorder/*.rs` and
  skips stems ending `_tests`), and the raw-end allowlist in `infr-vulkan`'s
  `lib.rs` tests (it names `recorder.rs`). A slice that moves code those scan
  updates the scanner in the same commit and shows the scan still covers the
  moved code.
- **Test inventory.** A forgotten `mod x;` drops a file's tests with a green
  gate. Every slice compares `cargo nextest list --workspace --run-ignored all`
  before and after: the same tests, by name, unless the slice renames test paths
  on purpose; then it lists the renames, and updates every exact-name filter
  (`ci.yml`'s `test(=…)` expressions).
- **The diff.** Production moves are checked with
  `git diff --color-moved=dimmed-zebra --color-moved-ws=allow-indentation-change`:
  every changed line is a move, a `mod`, `use` or visibility line, a new `impl`
  header for a split block, or a copied profiler attribute. Test modules moved
  to their own file lose one indent level, and rustfmt then rejoins lines, so
  for them: dedent the old block mechanically, run rustfmt on both sides, and
  the two must be identical.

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
  long function be cut (adapter's `lower_op`, the CPU's `execute_with`, Metal's
  `run_op`, `config.rs`'s `from_gguf_file`) is a refactor commit, reviewed as
  one, before the moves that use it.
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
  file frozen. Plans with open work in these files: 23 (S10), 36 (the S4d
  check), 39 (Metal `exec.rs`) and 41 (from S0a). The orchestrator checks each
  before a slice.

## Slices, in build order

### M0 — Tests out of the production files

For each file in the table with inline tests, and `pool.rs`,
`infr-hub/src/pull.rs` and `infr-gguf/src/lib.rs`, each inline test module moves
to its own file. The module keeps its name, so no test path changes, and points
at the file with `#[path]`
(`#[cfg(test)] #[path = "adapter/adapter_tests.rs"] mod tests;`). A child module
keeps the same privacy, so no visibility changes. File names:

- a module's tests go under the module's directory, named `<module>_tests.rs`
  (`adapter/adapter_tests.rs`, `seam/seam_tests.rs` for `seam/mod.rs`) (the
  existing pattern: `recorder/exl3_tests.rs`, `seam/model/vram_limit_tests.rs`),
  so the `_tests` stem keeps `recorder_sources` and similar scanners skipping
  them;
- a crate root's tests go to `src/lib_tests.rs` or `src/main_tests.rs`;
- a file with several inline test modules (`seam/mod.rs`, `seam/model.rs`,
  `recorder.rs`) gets one file per module; modules already named `*_tests` keep
  their names.

One commit per file, ordered by the table's commit count, so the busiest files
gain first. adapter.rs and recorder.rs wait for office-infr's
`intel/int8-warp-gemv` to land (agreed 2026-12-21).

### M1 — `tuning/tests.rs` by section

Test-only, and edited by every tuning commit. It already has section headers.
Split into `tuning/tests/{mod,fixtures,table,params,defaults,resolution}.rs` and
`tuning/tests/{report,inventory,ranges,precedence,audit}.rs`, with the
row-match-key section split per tuning family to match `families.rs`. Child
modules see `tests/mod.rs`'s private helpers, so no visibility changes. Test
paths change on purpose: the slice lists them.

### M2 — `recorder.rs` by op family

Its one `impl Recorder` block moves into `impl<'a> Recorder<'a>` blocks in child
modules by op family: `recorder/{linear,matmul,attention}.rs` and
`recorder/{norm_rope,recurrent,moe,sample,submit}.rs`, plus `recorder/choose.rs`
for the free kernel choosers (`moe_mmq_desc` and the rest). `Recorder`,
`FlashStage` and `PendingSegment` stay in `recorder.rs`. One family per commit,
in one slice.

### M3 — `adapter.rs` by function group

Whole-function groups: `adapter/replay.rs` (decode replay), `adapter/exec.rs`
(`execute`, `execute_plan`, `execute_chain`, `execute_static`),
`adapter/linear_route.rs` (`NcTier`, `quant_linear`, `nc_prefill_gemm`,
`float_linear`), `adapter/paged_moe.rs` (`stage_and_window`,
`execute_paged_moe`) and `adapter/choose.rs` (the kernel choosers and their
constants).

### M4 — The three op executors by op family

adapter's `lower_op`, `infr-cpu`'s `execute_with` and `infr-metal`'s `run_op`
are the same shape: one match over `Op`. Each gets a context struct for the
state its arms share (its own commit), then
`{adapter/lower,exec}/{attention,linear,moe,norm_rope,recurrent,sample,misc}.rs`.

- adapter: after M3. The `LowerCtx` step runs the XTX tolerance gate on more
  than one architecture, since the arms share mutable state (the pool, the
  dynamic arguments, the quant memo).
- CPU: its SIMD and architecture `cfg` arms and its `const CAP` generic go
  through every piece; locally the `aarch64-unknown-linux-gnu` and Apple-target
  clippy, then the macOS leg (CI's only aarch64 leg on a push).
- Metal: compiled only by CI's macOS leg. Its slice is one batch of move commits
  and one macOS run. If the leg gets no runner, the slice is pushed to a branch
  and kept off `main` until it does; `exec.rs` is not held frozen meanwhile, and
  the slice is redone if `exec.rs` moves.

### M5 — `seam/runner.rs`

After plan 42's R4. Almost all of its production code is
`generate_dense_backend_bound`. Its seams:

- **Session start**: prefix reuse, the recurrent-state rules (extend, resume
  from the snapshot, zero), `ring_keeps` and the fallbacks. Pure over the cached
  length, the written end, the snapshot length and the ring geometry, so it
  becomes a function with unit tests of its own: the extraction in one commit,
  the tests in the next.
- **Mixer emits**: the `MixerW::Attn`, `DeltaNet`, `ShortConv`, `Mla` and `Dsv4`
  arms of the per-layer build, a module each.
- **Weight loading**: the `wload` sequence and its `wpush` mirror, side by side
  in one module, since they must stay in the same order.
- **The decode loop**: the chain, per-token and replay paths.

Its `feature = "mutations"` arms and the `cfg(test)` items inside
`generate_dense_backend_bound` move with their code; the gate includes the
mutations clippy and tests.

### M6 — `seam/mod.rs` by responsibility

After R4. `seam/{host_tier,placement,kv_size,stream_fit}.rs`,
`seam/{moe_promote,verify,forced}.rs` and
`seam/binders/{moe,tp,ep,pipeline}.rs`. It has `target_os` arms: the macOS leg.

### M7 — `seam/model.rs` by backend

After R5. `impl SeamModel` blocks in `model/{vulkan,metal,cpu,multi_gpu}.rs` and
`model/{forced,diffusion_gemma,spec}.rs`. Its `target_os` arms move with the
Metal code (the macOS leg) and its `mutations` arm with its code. The
token-streaming wrapper repeated across the file (`StreamOffsets`,
`stream_token`, `finish_stream`) becomes one helper: a change, in its own commit
after the moves.

### M8 — `infr-vulkan/src/lib.rs`

`shared.rs` (`VulkanShared`), `buffer.rs` (`VkBuffer`, `Backing`), `vram.rs`
(`VramInfo`, the checkpoints, the budget readings), `device_select.rs`,
`init.rs` (`new_selected`, cut along its feature-chain, extension-list and
capability phases), `probes.rs`, `telemetry.rs`, `alloc.rs` and `pagers.rs`.
Public types stay re-exported from the crate root. The WDDM budget logic is
chosen at run time, so it compiles everywhere; the Windows-only test module
(`wddm_probe`) moves with its code.

### M9 — `build.rs` and `gemm.rs`

With plan 42's R11. `build = "build/main.rs"`, with the `builds` table in
`build/shaders/{attn,gemm,mmv,moe,norm,sample,misc}.rs`, codegen in
`build/codegen.rs` and the glslc driver in `build/glslc.rs`. The config tests'
source scan, which reads `build.rs`, is pointed at `build/`. The generated files
(`built_stems.rs` and the others) are diffed before and after: identical. Once
R11 generates the accessors, what is left of `gemm.rs` (the variant tables and
the attention, KV and sampling choosers) splits into
`kernels/{gemm,mmv,attn,kv,sample}.rs`.

### M10 — The CLI

`cli.rs` (the clap definitions), `cmd/{run,bench,tune,devices}.rs`, `cmd/serve/`
(the serve request handling plan 42 leaves in this crate: `SeamGenerator`,
`ParallelGenerator`, `run_prepared`, `ConstrainedReply`, `forced_tool_call`,
`finish_reason`, the logprob resolution) and `sampling_defaults.rs`. Its
`target_os` arms: the macOS leg. `ci.yml` filters `infr-cli` tests by exact path
(`test(=tests::…)`): the slice updates them.

### M11 — The server

`request.rs`, `stop.rs`, `stats.rs`, `chat.rs` (the handlers and streaming) and
`oai.rs` (content parsing), beside the existing `completions`, `logprobs`,
`metrics` and `status` modules. `ChatGenerator`, `ChatRequest`, `GenParams`,
`build_router` and `flatten_content` stay re-exported from the crate root.

### M12 — `config.rs`

A parsing-context struct for `from_gguf_file`'s shared locals first (its own
commit), then `config/{rope,moe,deepseek,qwen35}.rs` and
`config/{gemma,lfm3,ernie,refusals}.rs`, one reader per architecture.
`MoeConfig` (from plan 42's R2) lands in `config/moe.rs`. Its `mutations` arms:
the mutations gate.

### M13 — The large test crates and test modules

`infr-llama/tests/cpu_backend.rs`, `tests/seam_op_parity.rs` and
`infr-metal/tests/parity.rs` split into topic modules under one test crate each
(`tests/<name>/main.rs` plus modules), not into several `tests/*.rs` files, each
of which would link its own binary. `ci.yml`'s exact-name filters on
`--test cpu_backend` are updated. The source module
`seam/model/vram_limit_tests.rs` splits by topic beside itself.

### M14 — `infr-cpu/src/kernels.rs`, only when it is next worked on

Dot-product kernels by format: `kernels/{q4k,q5k,q6k,round,iquant,f16}.rs`. The
riskiest move here (dense `cfg` arms by instruction set, and macros that must
stay defined before the modules using them) on the least-edited file, so it is
not scheduled: the next slice that needs to change it does this split first.

## Sequencing with plan 42

- M0 before R4, so R4's diff is not buried in test code.
- R4 before M5 and M6; R5 before M7; R11 with M9.
- M3, M4 and M8 before R9 and R10, which then edit the split files; M5 before
  R9, which edits the runner's denoise branch.

## Left as they are

`pool.rs` and `infr-hub/src/pull.rs` and `infr-gguf/src/lib.rs` (mostly tests:
M0 only), the `synthetic_deepseek2.rs` test (split only if it grows),
`infr-core/src/graph.rs` (`Op` is one enum and stays whole; its `check_*`
validators can move to `graph/check.rs` when next touched), `pager.rs` (little
churn), the test-only `kernel_precision` harnesses (already split by family),
`mtp/mod.rs` (parked, see `B-MTP-UNPARK`) and the generated `iquant_grids.rs`.

## Risks

- **Collisions with other sessions.** The three Vulkan files take most of every
  session's commits. Handled by the freeze, split, rebase rule; the cost is a
  rebase per open branch right after each slice.
- **A move that changes behaviour.** The four checks in the rules (profiler
  sites, scanners, test inventory, the diff) are what catch it; the GPU run
  covers only the architectures it runs.
- **`cfg` arms compiled only in CI.** The Apple-target and aarch64 clippy
  locally where they cover the crate; a slice with macOS arms waits for that
  leg's verdict before the next slice of the same file.
