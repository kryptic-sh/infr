# 43 — Large files into modules

**Status:** M0 done for `adapter.rs` and `recorder.rs` (2026-12-21); the rest
planned. The standing rule is `AGENTS.md`'s "File size"; this plan is the work
for the files already past its limits. Planned 2026-12-21 on the owner's request
(seams that are fine but sit in files that should be broken up). The owner put
this work, with the accuracy and performance work, ahead of new model support
(2026-12-21). Behaviour changes that some splits need first are plan 42's;
"Build order and sequencing with plan 42" orders the two.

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

For `recorder.rs` and `adapter.rs` the tests are the sibling files M0 made
(`recorder_tests.rs` with `chunk_math_tests.rs`, and `adapter_tests.rs`). The
survey of the rest of the tree added these, all past the limits in `AGENTS.md`:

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
editing one file collide. 66,669 lines of the first table are test code (the sum
of its Tests column); the inline ones can move out without touching production
code.

## Rules for every slice

**A split is a move, and a move here can still change behaviour.** `AGENTS.md`'s
"File size" section holds the standing checks (profiler sites, the source
scanners, the `nextest list` inventory, the `--color-moved` diff and the
dedent/rustfmt identity check for moved test modules); each slice's review
checks them by name. What is specific to this plan:

- The raw-end allowlist in `infr-vulkan`'s `lib.rs` tests names `recorder.rs`:
  M2 updates it in the same commit.
- M12 creates an `infr-llama` `config/` beside `infr-core`'s. In
  `infr-core/src/config/tests.rs`, the unprefixed-name guard
  (`scan_trees_for_unprefixed_env_names`) and
  `every_allowed_foreign_env_name_is_still_read` skip any path ending
  `config/tests.rs`; the `INFR_*` env-read guard and `scan_for_keys` do not. So
  the new directory's tests go in `config/config_tests.rs`, which every scan
  reads, and no file there is named `tests.rs`.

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
  file frozen. Plans with open work in these files: 23 (S10), 39 (Metal
  `exec.rs`) and 41 (from S0a), and `B-S4D-RECYCLER-OTHER-MACHINES`, whose
  timing check can still remove `kernels.vulkan.act_recycle_mb` and so edit
  `pool.rs` and `lib.rs` of `infr-vulkan` and the config files. The orchestrator
  checks each before a slice.

## Slices, in build order

### M0 — Tests out of the production files

For each file in the table with inline tests, and `infr-hub/src/pull.rs`,
`infr-gguf/src/lib.rs` and `infr-vulkan/src/pool.rs`, each inline test module
moves to its own file. The module keeps its name, so no test path changes, and
points at the file with `#[path]`
(`#[cfg(test)] #[path = "adapter/adapter_tests.rs"] mod tests;`). A child module
keeps the same privacy, so no visibility changes. File names:

- a module's tests go under the module's directory, named `<module>_tests.rs`
  (`adapter/adapter_tests.rs`, `seam/seam_tests.rs` for `seam/mod.rs`) (the
  existing pattern: `recorder/exl3_tests.rs`, `seam/model/vram_limit_tests.rs`),
  so the `_tests` stem keeps `recorder_sources` and similar scanners skipping
  them;
- a crate root's tests go to `src/lib_tests.rs` or `src/main_tests.rs`;
- a file with several inline test modules (`seam/mod.rs`, `seam/model.rs`) gets
  one file per module; modules already named `*_tests` keep their names.

One commit per file, ordered by the table's commit count, so the busiest files
gain first.

**Done:** `adapter.rs` (`d6c5941c`) and `recorder.rs` (`e47a61b1`), with the
`no_platform_libm` scanner made to honour `#[path]` first (`1b6be8e6`). The rest
of the list is still to do.

The test files M0 creates are big: `seam/mod.rs`'s largest module (6,045 lines),
the runner's (5,939), the server's (4,186), `kernels.rs`'s (3,818),
`infr-vulkan`'s `lib.rs` (3,676), `config.rs`'s (3,535) and the CLI's (3,196).
Nothing splits them yet, so each production slice (M5, M6, M8, M10, M11, M12,
M14) ends by splitting its tests along the same seams, as `AGENTS.md` asks of a
test file past 3,000 lines.

### M0b — Tests out of the mid-size files

The same move for the files whose inline tests are larger than their production
code (production/test lines, measured 2026-12-21):

| File                                 | Production | Tests |
| ------------------------------------ | ---------- | ----- |
| `infr-cpu/src/emulation.rs`          | 1,093      | 1,792 |
| `infr-llama/src/grammar.rs`          | 686        | 2,132 |
| `infr-llama/src/sampling.rs`         | 1,141      | 1,654 |
| `infr-vulkan/src/caps.rs`            | 1,301      | 1,477 |
| `infr-chat/src/stream.rs`            | 881        | 1,451 |
| `infr-vulkan/src/precision.rs`       | 681        | 1,376 |
| `infr-llama/src/tolerance/shadow.rs` | 1,016      | 1,032 |
| `infr-llama/src/tokenizer.rs`        | 653        | 1,239 |
| `infr-core/src/hostpager.rs`         | 820        | 853   |
| `infr-server/src/completions.rs`     | 485        | 778   |
| `infr-core/src/blockio.rs`           | 512        | 696   |
| `infr-hub/src/store.rs`              | 451        | 666   |
| `infr-vulkan/src/work.rs`            | 457        | 577   |
| `infr-cli/src/tune_check.rs`         | 467        | 499   |
| `infr-metal/src/policy.rs`           | 308        | 526   |
| `infr-cpu/src/attn_emu.rs`           | 276        | 510   |
| `infr-core/src/pager/sim.rs`         | 360        | 424   |

Ordering and gate notes:

- `sampling.rs` before R7, and `emulation.rs` before plan 41's slices after S0a.
- `precision.rs`'s `recorder_sources` has `include_str!("recorder.rs")`; once
  the tests move into `precision/` it becomes `"../recorder.rs"`.
- `policy.rs` has Apple arms: the Apple-target clippy locally, then the macOS
  leg.
- The `infr-core`, `infr-cpu`, `infr-llama` and `infr-chat` files are in
  `REFERENCE_CRATES`, so the full gate on them recomputes the CPU reference
  cache.

### M1 — `tuning/tests.rs` by section

Test-only, and edited by every tuning commit. It already has section headers.
Split into `tuning/tests/{mod,fixtures,table,params,defaults,resolution}.rs` and
`tuning/tests/{report,inventory,ranges,precedence,audit}.rs`, with the
row-match-key section split per tuning family to match `families.rs`. Child
modules see `tests/mod.rs`'s private helpers, so no visibility changes. Test
paths change on purpose: the slice lists them.

### M15 — `infr-core/src/graph.rs` to `graph/`

After M0 and before R9. `graph.rs` (2,260 production lines, 1,425 of tests)
becomes:

- `mod.rs`: `Graph`, `TensorKind`, `TensorDecl`, `OpsMemo`, `WeightReuse`;
- `op.rs`: `Op` whole with its `kind` and `io`, `AttnMask`, `Activation`,
  `MoeGating`, `HyperGates`, `CompSegment`, `swiglu_clamp` with
  `SWIGLU_CLAMP_MIN`, `HYPER_CONNECT_MAX_MULT`, `HADAMARD_MAX_BLOCK`,
  `comp_visible`, `hadamard_block`;
- `check.rs`: the five `check_*` validators.

Everything is re-exported from `graph`. `impl Op` and `impl Graph` each carry
`#[cfg_attr(feature = "profile", infr_prof::instrument)]`, which moves with its
block. `xtx-win/s6-pq2_0m-kv-parked` will need a rebase. Gate: the full gate,
the Apple and Windows cross clippy, a cold reference cache (`infr-core` is in
`REFERENCE_CRATES`); no GPU run.

### M16 — `tolerance/gate.rs` to `tolerance/gate/`

Before plan 41's S4 and plan 39's `check_cached` change. Ask office-infr first:
`office/s9-row-floor` and `office/xe1-localize` touch the file. Also
`windows-9060xt/refcache-floor-entries` (the 9060 XT machine's) and
`xtx-win/s6-pq2_0m-kv-parked`. `gate.rs` (1,843 production lines) becomes:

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

### M2 — `recorder.rs` by op family

Its one `impl Recorder` block moves into `impl<'a> Recorder<'a>` blocks in child
modules by op family: `recorder/{linear,matmul,attention}.rs` and
`recorder/{norm_rope,recurrent,moe,sample,submit}.rs`, plus `recorder/choose.rs`
for the free kernel choosers (`moe_mmq_desc` and the rest). `Recorder`,
`FlashStage` and `PendingSegment` stay in `recorder.rs`. One family per commit,
in one slice. The modules stay flat files in `recorder/`, because
`recorder_sources` reads only the top-level `.rs` files there and a subdirectory
would drop its code from the scans.

### M2t — `recorder/recorder_tests.rs` by topic

Right after M2. `recorder/recorder_tests.rs` (8,822 lines) becomes
`recorder/recorder_tests/`, a directory the scanner does not read (it skips
`_tests` stems and subdirectories):

- `mod.rs`: `be_with`, the downloads, `wide_grid`, the CPU references;
- `shader_consts`, `grids`, `attention_kv` (with the mrows cases);
- `attention_flash`, `attention_nc_fa`, `attention_nonfa`;
- `matmul`: the native GEMMs, projections, split-K, chunked GEMV, tile choice;
- `moe`: topk, coopvec, the EP band, the mmq table;
- `norm_rope`, `embed` (the embed gather and Hadamard), `mla`.

Gate: the test inventory with the renames listed, the Windows clippy.

### M3 — `adapter.rs` by function group

Whole-function groups: `adapter/replay.rs` (decode replay), `adapter/exec.rs`
(`execute`, `execute_plan`, `execute_chain`, `execute_static`),
`adapter/linear_route.rs` (`NcTier`, `quant_linear`, `nc_prefill_gemm`,
`float_linear`), `adapter/paged_moe.rs` (`stage_and_window`,
`execute_paged_moe`) and `adapter/choose.rs` (the kernel choosers and their
constants).

### M3t — `adapter/adapter_tests.rs` by topic

After M4's adapter part. `adapter/adapter_tests.rs` (10,712 lines) becomes
`adapter/adapter_tests/`:

- `mod.rs`, plus `quant_blocks` (the `q8_0` to `deq_q3_k` synthesisers);
- `attn_choice`;
- `linear_route`: kq_fma, kq_warp and q2_warp, the split-K plans, the coopmat
  switches, int8 and untiled GEMV, mrow, the mmv choice;
- `host_parity`: the `*_graph_matches_host` tests;
- `moe`, `replay`, `refusals`.

Its 17 `include_str!` paths gain a `../`. Gate: the test inventory with the
renames listed, the Windows clippy.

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
capability phases), `probes.rs`, `telemetry.rs`, `alloc.rs` and `residency.rs`
(the backend's pager entry points: `init_moe_pager`, `register_paged_expert`,
`promote_moe_layer`, `retire_pager`; named so it does not sit beside M17's
`pager/`). Public types stay re-exported from the crate root. The WDDM budget
logic is chosen at run time, so it compiles everywhere; the Windows-only test
module (`wddm_probe`) moves with its code.

### M17 — `infr-vulkan/src/pager.rs` to `pager/`

After M8, before R10. `pager.rs` (2,849 production lines) becomes `pager/`, with
`pub mod pager` keeping the re-exports:

- `mod.rs`: `GpuPager`, `validate_pager_dims`, `apply_placement`, the copy
  helpers (`par_copy_to_mapped`, `copy_block`, `copy_into_slot`) and the items
  both sessions share (`buffer_identity`, `expert_bytes`, `flush_traces`,
  `stats_suffix`);
- `moe.rs`: `Role`, `ExpertBytes`, `ExpertSource`, `Pool`, `Registrations`,
  `MoePoolSpec`, `MoePagerLayout`, `WeightAliases`, `commit_promotion`,
  `MoePagerSession`, `MoePagerCell`;
- `fill.rs`: `FILL_AHEAD_BYTES`, `fill_slot_count`, `FillFrom`, `FillReader`,
  `FillQueue`, `FillShared`, `FillJob`, `FillReady`, `FillMemory`, `SlotBase`,
  `Fills`, `LayerFill`, `StoppedFillReader`;
- `dense.rs`: the `Dense*` types and `DensePagerSession`;
- `pager_tests.rs`.

`MoePagerSession`'s `impl` is about 970 lines. It stays one module with its
types (`moe.rs`, about 1,300 lines, under the split line) until a follow-up; its
role seams (setup and registration, staging, fills, stats) are where that
follow-up would cut.

Gate: the full gate, the Windows clippy, `moe_fill_parity`, `pager_gemv_parity`,
the paging cases of `vram_limit_tests`, and the XTX tolerance gate on one
paged-MoE and one dense-streamed model. No reference-cache invalidation
(`infr-vulkan` is not in `REFERENCE_CRATES`).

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
`MoeConfig` (from plan 42's R2) lands in `config/moe.rs`. This creates
`infr-llama/src/config/`; see the Rules for the scan caveat. Its `mutations`
arms: the mutations gate.

### M13 — The large test crates and test modules

`infr-llama/tests/cpu_backend.rs`, `tests/seam_op_parity.rs`,
`tests/synthetic_deepseek2.rs` and `infr-metal/tests/parity.rs` split into topic
modules under one test crate each (`tests/<name>/main.rs` plus modules), not
into several `tests/*.rs` files, each of which would link its own binary.
`ci.yml`'s exact-name filters on `--test cpu_backend` are updated. Module lists:

- `seam_op_parity/`: `main.rs` (the harness), `elementwise`, `norm_rope`,
  `attention` (sinks, key bias, alias, comp segment), `mla`, `indexer`,
  `recurrent`, `moe`, `hyper_connect`, `compress_pool` (with `gather_rows`),
  `linear` (K-quant int8 bounds, the memo), `hadamard`.
- `synthetic_deepseek2/` (4,399 lines): `main.rs` (the harness and the deepseek2
  model), `deepseek2`, `deepseek32`, `vulkan`, `deepseek4` (ratio 0 and hash
  routing), `mla_magnitude`, `mistral_large3`.
- Metal `parity/`: `main.rs`, `quant_synth`, `linear`, `linear_iquant`,
  `split_k`, `norm_rope`, `attention`, `attention_kv`, `gated`, `moe`,
  `recurrent`, `resident_decode` (argmax, sample, embed gather), `mla`,
  `indexer`, `hyper_connect`, `compress_pool`. `--test parity` keeps its name.
  The Apple clippy runs locally on it.
- `seam/model/vram_limit_tests.rs`, split by topic beside itself: `harness`,
  `clamp`, `load_checks`, `spill`, `streamed_tiers`. It goes before R10.

The moves break module paths: `cpu_backend.rs`'s four `#[path = "support/…"]`
lines need `../`, and `synthetic_deepseek2`'s `mod dsv4_fixture;` needs
`#[path = "../dsv4_fixture/mod.rs"]`.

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

### M18 — `infr-llama/src/mtp/mod.rs`

Beside the existing `backends.rs`; after R4 and R6, and the lowest priority of
the plan. `mod.rs` (2,889 production lines) becomes:

- `mod.rs`: `mtp_enabled`, `should_use_mtp`, `has_mtp_head`, the re-exports;
- `weights.rs`: `MtpHeadWeights`, `load_mtp_head`, the tensor lookups,
  `upload_mtp_head_bufs`, `build_embed_chain_buf`;
- `graph.rs`: `build_mtp_graph`, `build_mtp_draft_chain_graph` and their
  handles;
- `session.rs`: `MtpHeadSession`, with its macOS `new_metal`;
- `draft.rs`: `catch_up`, `draft`, `draft_stochastic`, `top1_softmax`;
- `spec.rs`: `run_verify*`, `MtpTiming`, `Leading`, `generate_mtp_spec_core`.
  Cutting that function is a later refactor.

Gate: the full gate, the macOS leg, the test inventory, a cold reference cache;
the profiler site names cited in `docs/perf` are checked and updated.

### M19 — `kernel_precision/elementwise.rs` to `elementwise/`

After plan 41's S0a, before its S2a to S2d. `elementwise.rs` (3,398 lines, all
tests) splits along its section headers:

- `mod.rs`: allowances, cases, running a graph, plumbing;
- `norms.rs`, `activations.rs`;
- `rope.rs`: rope plus the measured rope workaround;
- `softmax.rs`: softcap, softmax, argmax;
- `planted.rs`, `orders.rs`, `host_checks.rs`.

Test paths change: the slice lists the renames and updates the docs that cite
`kernel_precision::` paths. Gate: the test inventory with the renames, the
Windows clippy, and the ignored elementwise cases once on the XTX.
`kernel_precision.rs` itself (3,098 test lines) is re-measured after S0a, which
rewrites it, and split then if it is still past the limit.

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

### M21 — `infr-gguf/src/lib.rs`

After M0 (1,694 test lines out). What is left is 1,502 production lines with two
responsibilities beside the `Gguf` reader itself: `reader.rs` (`Reader`,
`gguf_type_name`, `min_encoded_size` and the metadata limits) and `layout.rs`
(`ggml_type_to_dtype`, `block_layout`, `nbytes`, `checked_tensor_nbytes`,
`tensor_nbytes`, `i2s_stored_nbytes`, `check_tensor_layout` and the legacy Q2_0
hint). `block_layout` and `nbytes` stay re-exported from the crate root.
`infr-gguf` is in `REFERENCE_CRATES`: cold reference cache. After plan 42's R8,
which edits `ggml_type_to_dtype` and the block-size code this moves into
`layout.rs`.

## Build order and sequencing with plan 42

Build order:

1. M0 and M0b for the remaining files, which depend on nothing else.
2. Right after office-infr's `intel/int8-warp-gemv` lands (it is office's local
   branch, not yet on the remote), the owner's expedite for `adapter.rs` and
   `recorder.rs`: M2, M2t, M3, M4's adapter part, then M3t. It goes ahead of the
   `quant_q8` fusion and the F16 GEMV work in those files, and ahead of M1, M15
   and M16 (2026-12-21).
3. M1, M15, M16.
4. M4's CPU and Metal parts, M5, M6, M7, M8, M17, M9, M10, M11, M12, M13, M14,
   M18, then M20 (after plan 39's S3) and M21 (after plan 42's R8).
5. M19 slots in by plan 41's S0a (below), outside this sequence.

Constraints:

- M0 and M0b before R4, so R4's diff is not buried in test code; `sampling.rs`
  (M0b) before R7; `emulation.rs` (M0b) before the plan 41 slices after S0a.
- M15 before R9. M16 before plan 41's S4 and plan 39's `check_cached` change.
- R4 before M5 and M6; R5 before M7; R11 with M9.
- M3, M4 and M8 before R9 and R10, which then edit the split files; M5 before
  R9, which edits the runner's denoise branch.
- M17 and M13's `vram_limit_tests` split before R10.
- M18 after R4 and R6.
- M20 after plan 39's S3; M21 after R8.
- M19 after plan 41's S0a and before its S2a to S2d.

## Left as they are

By decision, with the reason:

- `infr-core/src/iquant_grids.rs`: lookup tables from llama.cpp.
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
  a repo's files into the HF cache), inside the 1,500-line split line; M0 only.
- The test-only `kernel_precision` harnesses other than `elementwise.rs` (M19):
  already split by family.
- The test files under 3,000 lines.

## Risks

- **Collisions with other sessions.** The three Vulkan files take most of every
  session's commits. Handled by the freeze, split, rebase rule; the cost is a
  rebase per open branch right after each slice.
- **A move that changes behaviour.** The checks in `AGENTS.md`'s "File size"
  section are what catch it; the GPU run covers only the architectures it runs.
- **`cfg` arms compiled only in CI.** The Apple-target and aarch64 clippy
  locally where they cover the crate; a slice with macOS arms waits for that
  leg's verdict before the next slice of the same file.
