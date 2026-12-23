# Backlog

Known work that is deliberately not done, with enough context to pick it up
cold.

Everything here has been triaged: it is either blocked on something, scoped out
of the slice that surfaced it, or waiting on hardware. Items that were merely
_unfinished_ do not belong here — they get done. An item leaves this file when
it lands or when it is withdrawn; anything still worth knowing moves to the doc
that owns its topic first, and `git log` is the history.

A `**Tag:**` line names where an item came from. `CR-*` tags are the whole-tree
correctness reviews (2026-08); the tag is a historical marker, not a link.

---

## Open

### B-HANDOFF — where the work stands, for the next session or model (2026-12-21)

Read this first when picking up the project. Replace it, don't append to it,
whenever the state below changes.

**State (2026-12-22).** v0.9.1 is the latest release. mxaddict-pc (the
orchestrator: RX 7900 XTX `Vulkan0`, Raphael iGPU `Vulkan1`, RADV Mesa 26.3.2)
is in normal compute mode. The machine-agnostic work the RX 9060 XT machines
took over stays with them.

**Priority (owner, 2026-12-22).** What blocks other work, then wrong results,
then the biggest speed gaps, then cleanup. A free machine takes its highest
item; a lower tier does not wait for every item above it.

1. **Unblock:** plan 23's S9 (`intel/tolerance-stack`: the Intel laptop's full
   accuracy runs are left); then plan 41's S1.
2. **Accuracy:** `B-MX550-BONSAI2-UB32-DECODE`.
3. **Biggest speed gaps:** Bonsai against the fork (`B-BONSAI-GPU-OPT`);
   `B-RADV-RDNA3-FLASH-FEW-ROWS`; `B-F16-GEMV-STRUCTURE` S1; the full float
   kernel lineup for GPUs without fast int8 (plan 16, S1 and S3 to S6: full
   coverage, no benchmark here, then the RX 580's owner tests it; owner,
   2026-12-22), and every subgroup width (plan 10, S6 onwards, and what S4 still
   owes; the width that matches the hardware becomes the default once it has
   passed its accuracy checks on a GPU running it, and a card and driver where
   another native width measures faster gets a tuning row; owner, 2026-12-22);
   the `PTQ1_0` and `Q1_0` int8 tiers (`B-BONSAI-GPU-OPT`, Slice E); the short
   Bonsai turns on the Xe1 (`B-XE1-MX550-BEAT-LLAMA`, Slice 17).
4. **Smaller or unproven gains:** `B-ACT-RETAIN-WDDM`; plan 46's S0;
   `B-DECODE-QUANT-Q8-FUSION`; `B-F16-GEMV-STRUCTURE` S2 and S3; the parked RX
   9060 XT tuning.
5. **Cleanup:** the rest of plan 43, the WDDM budget plan, `--man-dir`, plan 44
   after plan 40's S2.
6. **New model support**, after all of these.

**heapr:** plan 36 (`docs/plan/36-heapr.md`, Status) has S1 to S5 on `main`. One
check is left, on a Raphael with the separate 256 MiB heap under the AMD Windows
driver (`B-IGPU-STAGED-UPLOAD-CORRUPT`; also `B-HEAPR-S5-UNRUN`).

**Kernel slices of plans 10 and 16** (owner, 2026-12-22: move faster). A slice
is the kernels, their precision rows and their per-kernel tests, with no
routing, so several machines write them at once, each owning the shader files it
names. It lands off by default, once its accuracy cases pass on one of our GPUs
with the width or the lineup forced; speed is measured later. The width
mechanism is in the tree (`docs/kernel-tuning.md`, "Subgroup width and rows of a
`params.glsl` kernel"); the orchestrator splits the rest. Widths 8 and 16 are
checked on infr-linux-intel-xe1-mx550, 64 on any of the AMD GPUs.

**Machines.** One orchestrating session decides what each does; a device page
under `docs/perf/devices/` is edited only by its own machine. Rules for sessions
are in `AGENTS.md`.

- **mxaddict-pc** (orchestrator). Queue, in order: plan 41's S1;
  `B-RADV-RDNA3-FLASH-FEW-ROWS` (the owner's call, 2026-12-20: diagnose the Int8
  amplification at ub5 and 32k first, re-propose the row only if a fix holds
  over the whole spread); `B-F16-GEMV-STRUCTURE` S1 (what is left is the routing
  in `adapter/linear_route/`, which this machine edits from now on);
  `B-DECODE-QUANT-Q8-FUSION`; F16 S2 and S3; a fresh `infr compare --standard`
  baseline on Raphael, whose last sweep is partial, and on the XTX; the RDNA3
  (XTX) `fresh_acc` + fold + few-rows tolerance spread (no entry holds it; what
  is left of the RDNA4 question it waited on is in
  `B-FLASH-FRESH-ACC-RDNA4-ROW`); its Windows-boot device pages
  (`docs/perf/devices/rx7900xtx-amdwin.md`,
  `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`) and, under the same
  boot, `B-IGPU-STAGED-UPLOAD-CORRUPT`'s before and after heapr check.
- **infr-linux-intel-xe1-mx550** (office-infr in older text; Intel Xe1 ANV +
  NVIDIA MX550): works only on Intel/NVIDIA kernels and plan 41 (owner,
  2026-12-15 and 2026-12-21). Queue, in order: plan 23's S9 for its two GPUs,
  which stops `TABLE` binding on a switched card (`intel/tolerance-stack`; what
  is left is its full accuracy runs. On the RX 7900 XTX its
  `gpu_seam_tolerance_exl3_qwen3` fails only on the stale
  `exl3-qwen3-gpu-ub32-tail-conflict-rdna3-radv` entry, deleted when it lands);
  the short Bonsai turns on the Xe1 (`B-XE1-MX550-BEAT-LLAMA`, Slice 17);
  `B-QWEN35-KQ-WARP-DECODE-MIXED`, `B-QWEN35-MX550-Q8_0-PREFILL-MIXED` and
  `B-EXP-KQ-WARP-INT8`.
- **infr-windows-9060xt** (windows-9060xt-infr in older text; RX 9060 XT +
  Raphael, AMD Windows). Queue, in order: the Bonsai slices in the order
  `B-BONSAI-GPU-OPT` gives (int8 tiers and warp builds); the parked
  reference-cache branch `windows-9060xt/refcache-floor-entries`, rebased once
  S9 and its `TABLE` slice are on `main`, since they edit the same files;
  `B-ACT-RETAIN-WDDM`; plan 46's S0; `B-AMDWIN-UB-SPREAD-PARKED` and
  `B-GQA-FOLD-AMDWIN-AB-PARKED`; the WDDM reservation run and plan below;
  `--man-dir` (`B-MAN-COMPLETIONS-CHANNELS`).
- **infr-linux-9060xt** (linux-9060xt-infr in older text; RX 9060 XT + Ryzen 5
  7600 iGPU, RADV). Queue, in order: the RDNA4 tolerance reruns;
  `B-FLOAT-TILE-32-PARKED`; the Bonsai benchmark on the RX 9060 XT; plan 16's S1
  and the routing of the float kernels; `B-RADV-RDNA4-FLASH-FEW-ROWS`;
  `B-RDNA4-ROUTE-TESTS-IGNORE-DEVICE-ROWS`; `B-RDNA4-RADV-MROWS-MIN-ROWS`, with
  the rest of its Raphael A/B; `B-DELTANET-LAYER-MAJOR-UNTESTED`;
  `B-FLASH-FRESH-ACC-RDNA4-ROW`.

**Parked branches on `origin`.** Each is named in its own entry; grep the
backlog for the name. `rdna4-linux/flash-few-rows`, `rdna4-linux/fa-capture`,
`rdna4-linux/mrows-min-rows-3-wip`, `rdna4-linux/b108-gqa-share`;
`windows-9060xt/ub-spread-parked`, `windows-9060xt/refcache-floor-entries`;
`xtx-win/coopmat-neg-zero-parked`, `xtx-win/s6-pq2_0m-kv-parked`. Open outside
pull requests are under `pr/*`.

**Handed over (2026-12-23), mxaddict-pc is paused.** infr-linux-9060xt takes:

- `xtx/int8-amplification` (`9e5c035d`): plan 41 S1's measurement of how far the
  int8 path amplifies small differences. The noise model (per op, forward and
  row), the cumulative and scaled sets and the op tap's exception for a prefill
  GEMM without a declared order are written; none of it has run. Left: the
  crates' checks, `gpu_int8_amplification`, `gpu_op_tap`, a red run for each new
  assertion, then the doc figures (the ones there come from the earlier noise
  model), and another review.

**The exl3 `gpu-ub32` tail conflict** (`B-EMULATION-S3B-GAPS`) has one
`exl3-qwen3-gpu-ub32-tail-conflict-*` known-defect entry per f16 coopmat device
class, none for RDNA4 RADV. When a class's exl3 run
(`gpu_seam_tolerance_exl3_qwen3`) reports its entry stale, delete the entry and
its row in
`the_exl3_tail_conflict_entries_cover_every_coopmat_class_but_rdna4_radv`
(`known_defects/tests.rs`); the `rdna4-amd-windows` entry is also replayed by
`the_amd_windows_cells_are_all_accounted_for`, and a prune lowers the count in
`the_amd_windows_entries_stay_scoped_to_their_devices`. Confirmed on RDNA3 RADV
and RDNA4 AMD Windows; never seen on RDNA4 RADV; NVIDIA, AMDVLK and NVK
unconfirmed and stay until someone with that hardware runs exl3.

**Decided by the owner, not yet in the code:**

- **The router's f32 is not an accuracy hack.** llama.cpp's quantizer never
  quantizes `ffn_gate_inp.weight` (`llama-quant.cpp`), so every GGUF ships an
  f32 router. The hack is `mmv_mw.moe_float` (`B-ACCURACY-HACKS-AFTER-PLAN-23`,
  which holds the rest: removal is the default, judged per item).
- **WDDM budget (2026-12-13):** replace the fixed `memory.wddm_budget_pct` with
  a budget read from DXGI (`IDXGIAdapter3::QueryVideoMemoryInfo`), with
  `SetVideoMemoryReservation` and the budget-change notification, the adapter
  matched by LUID. The probe ran on both AMD Windows devices
  ([`perf/vulkan-uma-memory.md`](perf/vulkan-uma-memory.md), "The WDDM
  video-memory budget probe"). Left, on windows-9060xt: one fill with a
  reservation held, to see whether it stops the budget contracting, then the
  plan. On the RX 9060 XT `heapBudget` equalled DXGI's figure, so the plan puts
  to the owner whether DXGI is needed beyond the notification. Until then
  `memory.wddm_budget_pct` stays in effect; NVIDIA and Intel in
  `B-WDDM-CAP-NVIDIA-INTEL`.
- PQ2_0M KV cache: `docs/plan/38-pq2_0m-kv-cache.md`. Native CUDA, ROCm and MLX
  backends: `B-NATIVE-BACKENDS-LATER`.

**Waiting on the owner** (asked 2026-12-22, to answer on return; nothing here
blocks the queue; delete each once answered):

1. **Does heapr count as done?** Its tests passed on every machine planned. The
   one check left needs a Windows boot of mxaddict-pc, and the bug it is about
   (`B-IGPU-STAGED-UPLOAD-CORRUPT`) predates heapr. Recommended: yes, with the
   check kept in that entry.
2. **When can mxaddict-pc boot into Windows?** For that check, and for its two
   AMD Windows device pages.
3. **Make `CI verdict` a required status check on `main`?** Recommended: no,
   since work is pushed to `main` directly and the check runs after the push.
4. **Bonsai's MTP draft head** (`docs/models/bonsai.md`, "What the fork adds"):
   build it or decline it? Recommended: decline for now; it is speed on top of
   kernels that are not tuned yet.
5. **`B-PR-AUDIT-2026-11-26` item 10:** edit the released 0.4.0 changelog's MTP
   claims?
6. **The top-word check where the reference itself is undecided.** Gemma-3-1b's
   mixed decode on the MX550 misses the emulated reference's top word at five
   rows, by up to 0.976 nats against a 0.25 margin. At four of them the GPU
   picks the plain CPU's word and the emulated run differs; the emulated runs,
   which differ only in summation order, also disagree with each other at all
   five. On the Xe1 it misses one row, by 0.567 nats, where two emulated runs
   also leave the reference's word; whether summation order is why the GPU does
   is not known. Options: (a) keep the check and list such cells as known
   defects per card; (b) give a mixed decode after an Int8 prefill the wider
   1.50 margin; (c) skip a miss only at rows where the emulated runs disagree on
   the top word by more than the margin. (c) needs one of two rules: measured by
   the reference run's own lead it skips all six rows; by the dissenting run's
   lead it does not skip the Xe1's (0.093 and 0.148 nats), and the MX550's are
   not worked out. Recommended: (a) now, and (c) once the count of rows it would
   skip is known and a planted fault still fails. (b) loosens every row.

### B-HUB-STUCK-PARTIAL — a ranged partial of the wrong length fails every rerun (2026-12-24)

Found by reading `infr-hub`, not run. `ranged::run` ends by comparing the
partial's length with the size in its plan and returns `RangedError::Fatal` on a
mismatch, and `download::fetch_ranged` keeps both files on `Fatal`. A partial
longer than its plan, or shorter with every cell marked done, therefore loads
again on the next run, passes `reconcile` (the object did not change), has no
cell to fetch for the bytes in question and fails the same way until the user
deletes `.dlr-*` and its `.plan`. Only something outside infr should leave one.
A fix discards the partial for this mismatch only: it must keep the length check
(a file with no sha256 has no later gate, so truncating to fit is not safe) and
must keep partials on a transport error or a Ctrl-C.

Also: `scope.spawn` in `fetch::fetch_all` and `ranged::spawn_worker` panics when
the OS refuses a thread; `std::thread::Builder::spawn_scoped` returns the error.

### B-RECORDER-ARG-STRUCTS — two buffers of a `Recorder` call can be swapped unnoticed (2026-12-24)

The `Recorder`'s dispatch methods (`crates/infr-vulkan/src/recorder/`) take
their bindings and push constants as one positional list each, and expect
`clippy::too_many_arguments` for it; nearly all of them take two or more
`&dyn Buffer`, and the longest, `attn_kv_split_at`, takes 26 parameters. The
compiler accepts two buffers, or two `usize` dimensions, in the wrong order, and
only a GPU run can show it. Argument structs with named fields, per family
(attention split-K, GEMV, GEMM, rope), would close that. It touches the
adapter's call sites and the recorder tests too, moves how the host code is
compiled, and so needs the GPU suites on the changed routes and a speed check of
the recording cost. Declined for the shared-rules slice (plan 47), which changes
nothing a GPU runs.

### B-CPU-MIRI-SPINPOOL-ONE-THREAD — the Miri job reaches `collect` and `for_chunk_runs_mut` on one thread only (2026-12-24)

`.github/workflows/cron.yml` says its Miri run checks `SpinPool`'s raw base
pointer crossed between threads. Read in `infr-cpu/src/pool.rs`, not run:
`SpinPool::new` takes rayon's thread count and Miri reports one CPU, so it has
no worker and `run` is a serial loop. The tests built with `with_threads` call
only `run`, so `SendPtr`, `for_chunk_runs_mut`, `collect` and `CollectGuard`
never see a second thread. Building `spin_pool_chunks_and_collect`,
`spin_pool_chunk_runs_cover_the_data_once` and
`collect_drops_completed_values_when_another_task_panics` with `with_threads`
would close it. Verifying needs a nightly toolchain with Miri.

### B-GPU-CPU-FORMULA-SPLITS — three ops the GPU computes by another formula than the CPU reference (2026-12-23)

In these a GPU kernel and the CPU reference differ in the formula, not only in a
summation order, so they cannot be bit-equal however the sums are modelled. Read
in the code:

- **The sigmoid gate.** `mul_sigmoid.comp` computes `a / (1.0 + exp(-g))`, with
  one rounding after the denominator. The CPU's `gated_act_row`
  (`infr-cpu/src/kernels.rs`) takes `math::sigmoid_slice`, whose
  `sigmoid_finish` (`infr-core/src/math.rs`) rounds `1.0 / (1.0 + e)`, and then
  multiplies by `a`.
- **DeltaNet's softplus.** `deltanet.comp` and `deltanet_gates_seq.comp` compute
  `log(1.0 + exp(-abs(x)))`; the CPU's `math::softplus` uses `ln_1p`.
  `deltanet_gates.comp` and `deltanet_chunked.comp`, on the other prefill
  routes, and `deltanet_strided.comp`, a decode build that is off by default,
  write it as the first two do.
- **DeltaNet's normalization of `q` and `k`.** In prefill `deltanet_norm.comp`
  forms a reciprocal (`kinv = 1.0 / sqrt(..)`, `qinv = qscale / sqrt(..)`) and
  multiplies by it, as `deltanet_prep.comp` and `deltanet_chunked.comp` do.
  Decode's `deltanet.comp` (and `deltanet_strided.comp`) and the CPU's
  `deltanet_scan` (`infr-cpu/src/exec/recurrent.rs`) divide, `x / n * qscale`.
  So the GPU's prefill and decode differ from each other too.

**Neither side changes now.** Which side the emulation follows is decided in
`docs/plan/41-gpu-order-emulation.md`, "Goal and acceptance".

**Open:** Ternary-Bonsai-2's kernels have to be added to plan 41's inventory and
given slices. DeltaNet is out of scope there until an inventory names it, and
`mul_sigmoid` is in no slice. DeltaNet, the convolution, `mul_sigmoid` and the
F32-weight Linears are the ones to add.

**Effect: not measured separately.** The op tap's worst blocks for these ops
(DeltaNet and the activations) are in `docs/testing/gpu-tolerance.md`, "The op
tap"; each such figure also holds the op's other differences.

### B-ACT-RETAIN-WDDM — keeping more activation memory may speed up prefill under WDDM (2026-12-22)

With the activation recycler on, Qwen3-8B Q4_K_M `pp2048@d0` on the RX 9060 XT
under AMD Windows still opens 28 blocks over 11 forwards: an activation of
`DEDICATED_MIN` or more is dedicated, and the recycler never holds it. Turning
the recycler off (48 opens) costs about 25 ms per pp2048 there and nothing under
RADV, so an open looks expensive under WDDM. Not measured: whether removing the
rest helps.

- **First, on windows-9060xt, no code:** defaults against
  `memory.act_pool_max_mib=512`, the same with `memory.retain_mib=512`, and the
  recycler off, on Qwen3-0.6B and 8B, and on Qwen3-30B-A3B streamed. On the RX
  7900 XTX (RADV) the first two moved speed by about 1% or less, and the second
  cost about 320 MiB more at peak (`docs/plan/36-heapr.md`, S4d).
- **If it wins:** a driver-scoped row, and it counts towards building plan 46,
  the activation arena.

### B-KQ-FMA-12TOK-COST — what `gemm.kq_fma` costs a 12-token prefill is half recorded (2026-12-22)

`docs/kernel-tuning.md` gives the profiler's device time with `kq_f32_prefill`
(60.3 ms on LFM3-Q4, 67.8 ms on Qwen3-1.7B-Q6_K, RX 9060 XT RADV, one rep). It
used to say 68.6 and 68.0 ms, against 11.0 and 12.1 ms before, "about 6x"; none
of the run's own output held those. To do, on linux-9060xt: profile both arms at
12 tokens and state both. In the same pass, recompute the fma row of the
run-length table in "The coopmat accumulate bias and the fresh accumulators,
measured" (about 0 / 0.46), which nothing on record produced; it is a CPU model,
described above that table.

### B-AMDWIN-UB-SPREAD-PARKED — the rule (c) ub spread for the AMD Windows mrows row: 23 of 28 runs done, parked (2026-12-15)

**For B-MROWS-UB4-DEEP-DECODE-SENSITIVITY.** The spread that rule (c) asks for
ran on windows-9060xt:

- `measure_gpu_tolerance` on `caa5c9be` (run each owed run under its own
  `gatr job`):
  `cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)'`;
- `Vulkan0` (`INFR_DEV=Vulkan0`), RX 9060 XT, AMD Windows 26.11.2;
- `INFR_TOL_MODELS=qwen3-0.6b`,
  `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`,
  `INFR_TOL_REFCACHE=on`;
- `INFR_TOL_DEPTH=16384` or `4096`, and `INFR_TOL_UBATCH` 2 to 7 or unset (the
  default height);
- the default arm (`INFR_TUNE` unset) and the row arm
  (`INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096`).

It stopped when windows-9060xt wound down its non-heapr work.

**Done (23 runs):**

- d4096: heights 2 to 7 and the default, both arms (14 runs).
- d16384: the default height and ub2 to ub4, both arms, plus ub5 default (9
  runs).

Every run's test passed. The restricted d16384 runs took 2555 to 4001 s each.

**Owed (5 runs):** d16384 ub5 row, then ub6 default and row, then ub7 default
and row.

**Not done:** the rule (c) judgement itself. Read each gated check's `TOL` lines
against `DEEP_TABLE` over the full spread (`docs/testing/gpu-tolerance.md`,
"Gating a route change at depth").

**Where the data is:** branch `windows-9060xt/ub-spread-parked` (`d085d12e`,
based on `caa5c9be`):

- `parked/ub-spread/`: the output of the 23 finished runs, with their `TOL`
  lines, plus one killed partial run of d16384 ub2 default,
  `spread-d16384-ub2-def.killed.log` (6 of its 8 `TOL` lines). That run was
  rerun in full; ignore the partial one.
- The test binary's sha256 was
  `4864e80dc211709fd9ae32bdf66444365b887d3dcffd5ebf5638dcb3c7522005`. A resume
  must rebuild it from `caa5c9be` and should check that the hash matches. If it
  doesn't, all 28 runs are needed on one build, since the rule needs one build.
- The original binary and its build directory are gone, and
  `parked/ub-spread/spread2.sh` hardcodes their paths, so it cannot resume the
  queue as written.
- The branch also holds the scratch behind the ub4 records (route A/Bs,
  profiles, unrestricted runs) and that day's gate runs, including the fresh_acc
  gate on `9f42c778` (5/5), which the fresh_acc A/B wants as evidence.

Delete this entry once the spread is finished and judged, or moved to another
machine.

### B-GQA-FOLD-AMDWIN-AB-PARKED — the `attn_flash.gqa_fold` A/B on the RX 9060 XT under AMD Windows: scripted, not run (2026-12-15)

`attn_flash.gqa_fold` has rows for discrete RDNA3
(`amd-proprietary-rdna3-flash-gqa-fold` and `radv-rdna3-flash-gqa-fold`), so it
is off on RDNA4. The queued A/B:

- `Vulkan0`, RX 9060 XT, AMD Windows;
- Qwen3 0.6B, 1.7B and 8B Q4_K_M;
- cells: pp8 and pp16 at d16384 and d32768, and pp512 at d0 and d16384;
- one release build of main with the parameter alternated false/true/true/false
  per cell, `-r 3` after bench's untimed warm-up, under `gatr perf`, raw t/s;
- each run is
  `INFR_DEV=Vulkan0 infr bench --config <empty.toml> unsloth/Qwen3-<size>-GGUF:Q4_K_M -p <P> -n 0 -d <D> -r 3 --ctx <D+P+256> --json --set kernels.vulkan.tune.attn_flash.gqa_fold=<false|true>`,
  taking `avg_ts`, with a 2400 s timeout (`not-run` past it);
- CPU utilisation read before each cell, and the matched `attn_flash` values
  from `infr tune show --dev Vulkan0` recorded once.

Nothing was measured. Bench's refill-per-rep cost (plan 40 S2) makes the d32768
cells slow there too. Delete this entry once the A/B is run and recorded on the
device page, or moved to another machine.

### Owner decisions pending

The owner's rule (2026-12-06): a question that would block the session is
recorded here instead, with the options and a recommendation, and work carries
on with everything else. When the owner decides, the decision moves into the
entry or doc it concerns and the line here is deleted.

- **Bespoke-crate ranking (undecided, 2026-12-09).** Proposed priority order for
  replacing external dependencies with bespoke crates: tokenizer, then the
  allocator (`docs/plan/36-heapr.md`), then `llguidance`, then Metal bindings.
  Waiting on owner confirmation.
- **Provisional: the stuck-grammar status codes (2026-12-08, in effect).** Kept
  what shipped in `c7a2b623`: 500 when a grammar gets stuck mid-generation, 400
  at compile for a schema that accepts nothing, `finish_reason: "length"` when
  the token budget runs out. Revisit: confirm (delete the line) or overrule.
- **Bonsai: the fork's MTP draft head (undecided, 2026-12-15).** The Prism fork
  runs Bonsai 2's MTP draft head (`nextn.draft_head`) and its `dspark` /
  `dflash` drafters; infr refuses the MTP head of a `prism.hadamard`-folded
  model (`load_mtp_head`, `B-BONSAI-FULL-SUPPORT`), and its own qwen35 MTP path
  is parked (`mtp_enabled()` returns `false`, `docs/models/mtp.md`). Options:
  (a) decline until MTP is unparked; (b) wire the folded head into the parked
  path, which no user can run while it is parked; (c) port the fork's drafters
  as new code, size not scoped. The trade-off: llama.cpp reports MTP at about
  1.5 to 2 times generation speed, against work on a parked feature while
  accuracy and perf fixes come first (owner, 2026-12-12). Recommended: (a). From
  phase 28's S7 (`docs/models/bonsai.md`).
- **Bonsai: K-cache mean-centering (undecided, 2026-12-15).** The fork's
  `--kv-mean-center` centres a `q4_0` K cache before quantizing it; infr has no
  such option. Options: (a) an opt-in KV setting for `q4_0` K on CPU, Vulkan and
  Metal, with a tolerance row showing what it buys; (b) decline, recorded with
  the reason; (c) take it up with `B-KV-ATTN-ROT` (llama.cpp rotates every
  quantized KV cache; infr rotates none), since both change how a quantized K is
  formed. The fork's `--kv-mean-center FNAME` is not a switch: it reads a
  per-model bias file (GGUF) made by a separate calibration tool
  (`tools/kv-mean-center`), whose basis depends on whether the fork's Hadamard K
  rotation was on, and the loader refuses a file whose recorded rotation
  (`kv_mean_center.k_rot`) does not match the run (`docs/kv-mean-center.md` in
  `ref/llama.cpp-bonsai`). That raises (a)'s cost (a calibration tool and a
  bias-file format besides the kernels) and strengthens (c), since in the common
  case (`q4_0` K, head width a multiple of 64) the bias is defined in the
  rotated basis. The trade-off: a possible accuracy gain on a 4-bit K cache, not
  measured in infr, against one more KV path on three backends. Recommended:
  (c). From phase 28's S7.
- **Bonsai: the reasoning-effort fallback in `infr serve` (undecided,
  2026-12-15).** The fork adds `--reasoning-effort-allow/-fallback` because
  Bonsai 2's chat template raises on `high`. `infr serve` reads no
  `reasoning_effort` request field today (none in `crates/` or
  `docs/server.md`), so the template never sees one and nothing fails yet.
  Options: (a) decline until `reasoning_effort` is supported; (b) when it is,
  map an effort the template refuses to an allowed fallback, as the fork does;
  (c) when it is, answer 400 naming the efforts the template allows. The
  trade-off: (b) never fails a request but silently changes it, (c) is explicit
  but breaks clients that always send `high`. Recommended: (a) now, and (c) over
  (b) when the field lands. From phase 28's S7.

### B-CRATES-PUBLISH-VERSIONED-DEV-DEP — drop explicit `crates:` in `publish-crates` once versioned dev-deps are ordered (2026-12-18)

**Kind:** CI work, unassigned.

`kryptic-sh/actions/crates-publish@v0.6.4` omits `kind == "dev"` edges during
auto-tsort (`publish.sh`), so in `v0.9.0` it ordered `infr-metal` ahead of
`infr-cpu`, even though `crates/infr-metal/Cargo.toml` declares
`infr-cpu.workspace = true` (a versioned dev-dependency that Cargo retains in
published manifests rather than stripping like path-only dev-deps).
`.github/workflows/ci.yml` passes an explicit `crates:` list as a workaround;
remove it once `crates-publish` includes versioned workspace dev-dependency
edges in its topological sort (or `infr`'s internal dev-dependencies become
path-only).

### B-MX550-UNTILED-INT8-MARGIN — the `mmv_mrow.untiled_int8` row for the MX550 is held: one prefill cell goes from 28.9% to 92.4% of its bound (2026-12-21)

**Kind:** measurement (office-infr, MX550), then owner decision.

With `mmv_mrow.untiled_int8=true`, `gpu_seam_tolerance_qwen35` on the MX550
(NVIDIA 620.85.02) passes, but `gpu-ub32` prompt 2 prefill [Int8] `kl_max`
against the emulated reference is 9.2400e-3 against a bound of 1.0000e-2
(92.4%), where `false` had 3.8110e-3 against 1.3198e-2 (28.9%). One run per arm,
so the spread is unknown. Both the bound and `kl_max` moved: the bound is
`max(offset * 2.5, 1.0e-2)`, the `false` offset 5.2791e-3 gives 1.3198e-2, the
`true` offset 3.4861e-3 gives 8.715e-3, under the Int8 floor, so 1.0000e-2; and
`kl_max` rose 2.4 times. (The `false` arm's lifted row, position 155, raises
only that row's own bound.) The A/B (+1.8% to +7.0% prefill) is on the device
page; the accuracy record is in `docs/kernel-tuning.md` under
`mmv_mrow.untiled_int8`.

- **Likely cause (untested):** GPU-order effects the emulation does not track:
  the int8 GEMV's lane layouts and, per `B-INT8-FLOOR-GPU-SPREAD`, mainly the
  ops outside the int8 Linears (attention, norms), whose last bits flip int8
  codes downstream. That evidence comes from the XTX and Raphael under RADV, not
  the MX550, and needs re-checking (`B-INT8-FLOOR-GPU-SPREAD`).
- **What would clear it:** repeat runs of the cell in both arms that show the
  spread, or plan 41's GPU-order emulation.
- **Decision:** whether to restore the `nvidia-mx550-mrow-untiled-int8` row
  (`mmv_mrow.untiled_int8 = true`, device `0x1f9f`) once one of those lands. The
  held row: id `nvidia-mx550-mrow-untiled-int8`,
  `match = { vendor = "nvidia", driver = "NVIDIA_PROPRIETARY", device_id = "0x1f9f" }`,
  param `mmv_mrow.untiled_int8 = true`.

### B-RDNA4-RADV-MROWS-MIN-ROWS — an RDNA4 RADV row for `attn_mrows.min_rows = 3`, written and held on a branch (2026-12-14)

**What it is.** On the RX 9060 XT (RADV), 2- to 4-token turns deep in the cache
trail llama.cpp badly (0.40x to 0.70x at 16k and 32k in the 2026-12-13 sweep,
`docs/perf/devices/rx9060xt-radv.md`). The rows-batched split-K tier serves
those shapes once `attn_mrows.min_rows` admits them; the profile behind it is in
`docs/kernel-tuning.md`, under `attn_mrows.min_rows`.

**Decision (orchestrator, 2026-12-14):** an RDNA4 + `MESA_RADV` class row in
`crates/infr-vulkan/src/tuning/table.toml` setting `attn_mrows.min_rows = 3`
(`min_kv` stays 8192), not 2: at 2 the Qwen3-8B loses 6 to 9% on 2-token turns
at depth, and depth on the bigger model outweighs the small models' 2-token
gain.

**Measured:** the per-cell t/s of the default against `min_rows = 2` and against
3 are on the 9060 XT device page, `docs/perf/devices/rx9060xt-radv.md`
("2026-12-14: `attn_mrows.min_rows`, default against 2" and "... against 3").

**Status: held, not landed.** The row (`radv-rdna4-mrows-min-rows` in
`table.toml`, its snapshot, tuning test, `docs/kernel-tuning.md`, the 9060 XT
device page, `infr.example.toml` and the CHANGELOG entry) is written and parked
on `rdna4-linux/mrows-min-rows-3-wip` (`23faec42`, rebased onto `3bdc1019` on
2026-12-22; not built since, and its snapshot hash needs
`INFR_TUNING_SNAPSHOT_UPDATE`). It does not land while one deep-case cell is
over its row (`docs/testing/gpu-tolerance.md`, "The RDNA4 RADV mrows row, ub3 to
ub7"). The speedups on the device page stand.

**To land the row:** the owner's rule (c) (2026-12-14) applies, as for the AMD
Windows row (`B-MROWS-UB4-DEEP-DECODE-SENSITIVITY`); the rule, check by check,
is in `docs/testing/gpu-tolerance.md` ("Gating a route change at depth").

**Related, not this row.** The RX 7900 XTX A/B of a lower `attn_mrows.min_rows`
default (12, 4, 3 and 2, at pp2 and pp4 at d0, d16384 and d32768) is done and
the XTX loses on the batched path (pp2 with `2`, pp4 at d32768 and on the small
models at d16384), so no lower default (`docs/perf/devices/rx7900xtx-radv.md`,
"2026-12-20: `attn_mrows.min_rows` A/B (Qwen3)"). What stays open is the Raphael
iGPU (RADV) A/B, which would only inform a per-device row for it, not a default.
A partial run on Qwen3-0.6B points at `min_rows = 3` there (`3` runs `12`'s
route at pp2 and `2`'s at pp3 and up; not run as an arm): `2` loses at pp2 and
wins at pp3 and pp4@d16384. That is the same conclusion as the RX 9060 XT's, not
the same reason: there `2` wins pp2 on 0.6B and 1.7B, and `3` was picked because
8B loses at pp2. See `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`,
"2026-12-20: `attn_mrows.min_rows` A/B (Qwen3-0.6B, partial)". Owed before a
row: the `pp4@d32768` cell (where the XTX lost most), a `pp6` or `pp8` cell (`3`
would move `pp5` to `pp11` onto the batched tier, none measured), Qwen3-1.7B
(and 8B if it runs), and the deep tolerance gate under the owner's rule (c). The
existing rows choose differently: Xe1 (ANV) sets 2 with `min_kv` 2048, RDNA2
under the AMD Windows driver sets 4 with `min_kv` 2048, and the MX550 sets 2
with `min_kv` 1024. Two-token turns at depth trail llama.cpp on the RX 9060 XT
(1.7B pp2@16k 105 against 161 t/s) and are the next diagnosis on that card.

The deep-decode accuracy finding on AMD Windows, which bears on how any row for
this knob is gated, is `B-MROWS-UB4-DEEP-DECODE-SENSITIVITY` (below).

### B-RADV-RDNA4-FLASH-FEW-ROWS — a flash-prefill row for 2 to 7 query rows at depth is over the tolerance gate with it on (2026-12-14)

A row for RDNA4 + `MESA_RADV` setting `attn_flash.min_rows = 2`,
`attn_flash.min_head_rows = 16` and `attn_flash.gqa_fold = true` sends 2 to 7
query rows over a deep cache to the flash builds (`attn_flash_sg`, and the
folded `attn_flash_own` at the 16-row tile) instead of the per-row split-K pass.
Qwen3-1.7B at depth 16384 on the RX 9060 XT: 224 us a layer for
`attn_flash_own_fold_bm16` at 4 rows against 880 for `attn_partial_bda`, and 244
against 493 for `attn_flash_sg` at 2 rows (one INFR_PROF_OPS profile, not a
throughput measurement). The row is parked on branch
`rdna4-linux/flash-few-rows` (`5d26aec8`, rebased onto `3bdc1019` on 2026-12-22;
not built since, and its snapshot hash needs `INFR_TUNING_SNAPSHOT_UPDATE`) and
does not ship. Its accuracy tests are on `main` in a newer form
(`attn_flash_few_rows_tests.rs`), so the branch holds the row, its tuning tests
and one plan check.

**Why it is held.** `measure_gpu_tolerance` on config `gpu-float`, Qwen3-0.6B,
depth 16384, `INFR_TOL_UBATCH=5` with the row on gave a prefill `kl_max` of
2.241e-4, over the `DEEP_TABLE` Float bound of 2.0e-4
(`crates/infr-llama/src/tolerance/table.rs`). Ub5 is the case that dispatches
`attn_flash_own_fold_bm16`: the KERNELS line of that run's tolerance log lists
`attn_flash_own_fold_bm16` and `attn_flash_sg`. The run, on linux-9060xt
(`Vulkan0`, RX 9060 XT, RADV):
`INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_DEPTH=16384 INFR_TOL_ONLY=gpu-float INFR_TOL_ROWS=1 INFR_TOL_UBATCH=5 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(=measure_gpu_tolerance)'`
under `gatr job`. The command sets no tuning: the tree it ran on carried the row
`radv-rdna4-flash-few-rows` as its default (the row is parked on
`rdna4-linux/flash-few-rows`), and that tree's sha was not recorded. The row
does not ship while it is over.

**Owner's decision (rule "(c)").** A small-chunk route change passes if, for
each gated `DEEP_TABLE` cell, its worst result over a ub2 to ub7 spread is no
worse than the default route's worst over the same spread, on one build; the
bounds stay as they are. This row fails (c) today: the ub5 prefill `kl_max` is
2.241e-4 against the default's worst of 1.19e-4. A one-build rerun showed it
deterministic: 2.2407e-4 in both reps, and 4.8550e-5 with the row off.

**16k spread, done (linux-9060xt, 2026-12-15).** On the RX 9060 XT (RADV
GFX1200, Mesa 26.3.1), Qwen3-0.6B `gpu-float` at 16k with `attn_flash.fresh_acc`
on in both arms: ub8, ub16 and the default ubatch are inside every `DEEP_TABLE`
bound. The route switch was confirmed per cell: the row runs
`attn_flash_own_fold_bm16_fa` at ub8 and `_bm32_fa` at ub16, while the default
runs `attn_flash_sg_fa`, and the default ubatch is bit-identical. Perf, reported
then: pp2 to pp4 1.4 to 3.5x, pp8 1.05 to 1.37x, pp512 flat.

**32k, half done.** Only the row arm at ub8 ran, on linux-9060xt, with
`attn_flash.fresh_acc` on (its default is `false`; the flash kernel was
`attn_flash_own_fold_bm16_fa`), so the matching default arm needs it on too. Its
prefill is over the Qwen3-0.6B Float `DEEP_TABLE` row: `kl_max` 5.6264e-4 (bound
2.0e-4), `kl_mean` 1.6393e-5 (1.4e-5), `cos_min` 0.999556 (0.9998), `dev_max`
5.4611e-3 (2.5e-3), rank 1, top1 127/128. Its decode is inside (KL 5.83e-5, dev
1.71e-3). Rule (c) cannot be judged until the default arm runs at the same depth
and ubatch. The default route was already over the 16k dev bound at d8192 (up to
4.356e-3), so it may be over too; that default overshoot wants its own entry
once confirmed.

**Next.** At `INFR_TOL_DEPTH=32768`, run the default arm at ub8, both arms at
ub16 and at the default ubatch, and judge each check by (c). Then the row slice:
the row with its evidence (the 1.312e-2 outlier, and that `min_head_rows=16` is
what matters), with its PROVISIONAL `command` text replaced. Whether to spread
ub2 to ub7 at 32k is the orchestrator's call after that. Its `gqa_fold` half
also wants the A/B in B-PLAN27-S5-GQA-FOLD.

### B-RADV-RDNA3-FLASH-FEW-ROWS — an XTX row for flash prefill at 4 to 7 query rows fails rule (c) on one Int8 cell (2026-12-20)

On the RX 7900 XTX (RADV, Mesa 26.3.1), a row setting `attn_flash.min_rows = 4`
and `attn_flash.min_head_rows = 16` (arm C) sends chunks of 4 to 7 query rows
over a deep cache to the flash prefill builds, instead of the per-row split-K
pass. Under `gatr perf` (ABAB, `-r 3`, start load 0.13), pp4 goes from 511.54 to
716.34 t/s on Qwen3-0.6B at 16k, 313.94 to 484.92 at 32k, 524.87 to 594.01 and
300.97 to 407.62 on 1.7B, and 207.34 to 308.38 and 113.03 to 251.54 on 8B. pp2,
pp8 and pp512 do not move. The row is not written.

**Why it is held.** The rule (c) spread: `measure_gpu_tolerance`, Qwen3-0.6B,
`INFR_TOL_REFCACHE=on`, depths 16384 and 32768, ub2 to ub7 plus the default,
both arms, on bcc8dcdd. One gated cell fails: Int8 (`gpu`) prefill at 32k, ub5,
with `kl_max` 5.2263e-2 and `kl_mean` 2.7402e-3. The default arm's worst over
the spread is 3.1044e-2 and 2.6610e-3, and the bounds are 4.0e-2 and 2.4e-3.
Every other gated check is inside its bound or no worse than the default's
worst. Float prefill at that same cell is more accurate with the row (`kl_max`
8.7057e-5, against 1.9446e-4 for the default), and so is Float at 32k
throughout. KV-q8 prefill at 32k is also better: 0.240 for the row, 0.595 for
the default. Ub2 and ub3 are bit-identical between the arms, so these runs are
deterministic.

**Guess, not verified.** The flash route itself looks correct, and Int8 seems to
amplify a small change in the attention output. No `min_rows` setting keeps 4
rows and leaves out 5.

**Next (owner's call, 2026-12-20):** diagnose the Int8 amplification at ub5 and
32k first; re-propose the row only if a fix holds over the whole spread.

### B-FLASH-FRESH-ACC-RDNA4-ROW — `attn_flash.fresh_acc` has no speed measurement, so no row turns it on (2026-12-22)

The twins' accuracy was held in question because Qwen3-1.7B read further from
the CPU reference around 16k with them on. The kernel half is answered: in the
captured layers they lower the bias. At model level no loss is resolved from the
spread across split counts, and one is not excluded, least of all in decode at
d16384 (`docs/testing/gpu-tolerance.md`, "`attn_flash.fresh_acc` at 16k on
Qwen3-1.7B").

**Left, for an RDNA4 RADV row:**

- the throughput of the twins against the plain builds under `gatr perf` (none
  is recorded; `docs/kernel-tuning.md`, `attn_flash.fresh_acc`), pp512 at d0,
  d16384 and d32768 on Qwen3 0.6B, 1.7B and 8B;
- Qwen3-1.7B decode at d16384 over several prompts, both arms: one position of
  the one prompt used carries most of that cell;
- the tolerance gate with the row on.

**Considered and declined: landing the capture harness.** It copies a real
layer's Q, K and V out of the CPU backend and replays them through the flash
prefill. It adds a feature and an attention capture to `infr-cpu`'s op tap and
five settings, its GPU test asserts only that it ran, and
`attn_flash_few_rows_tests` already gates the twins' bias on synthetic inputs.
The branch `rdna4-linux/fa-capture` keeps it, on a tree from before plan 43 M3.

### B-MROWS-UB4-DEEP-DECODE-SENSITIVITY — the AMD Windows mrows row waits on its ubatch spread, judged by rule (c) (2026-12-14)

**Where it stands.** At ub4, deep decode KL moves with the route (default
against the row). Every run in that record was at ub4, so only the route effect
was measured on this machine; linux-9060xt's finding that its off arm alone
moves about 2x with chunk height (below) points at summation order. The owner
decided how such a row is gated (option (c), 2026-12-14, over (a) gating only at
the shipped heights and (b) requiring every cell of a spread to pass): over
chunk heights 2 to 7 plus the default, on one build, each gated cell's checks
must stay within `DEEP_TABLE`'s bounds, or where one is over, be no worse than
the default route's worst over the same spread; the bounds do not change. The
rule, check by check, is in `docs/testing/gpu-tolerance.md` ("Gating a route
change at depth"). The default route's own overshoot at ub4 is
B-AMDWIN-DEEP-FLOAT-DECODE-UB4.

**Setup and measured tables.** In `docs/testing/gpu-tolerance.md`, "The AMD
Windows mrows row at ub4 (2026-12-14)", after "Gating a route change at depth":
the build, the commands, the `DEEP_TABLE` rows the runs were scored against and
the default-against-row tables at d16384 and d4096. The findings below read
them.

**Findings.**

- At d16384, the default's `gpu-float` decode is over on `kl_max` and `cos_min`
  (worst KL position 16461). With the row, every gated cell passes.
- At d4096, the row's `gpu` decode logit `dev_max` is over 2.9e-2 (3.1543e-2).
  The default passes everything.
- Which half of the row matters: the tier is admitted only when
  `kv_len >= attn_mrows.min_kv && rows >= attn_mrows.min_rows`
  (`batched_attn_ok` in `crates/infr-vulkan/src/adapter/choose.rs`). At ub4 a
  chunk has 4 rows and the default `attn_mrows.min_rows` is 12. At d16384 only
  the `min_rows=3` half matters, since the default `min_kv` 8192 already admits
  those chunks. At d4096 both halves are needed, and they affect only the
  prefill chunks at `kv_len` of 4096 or more, the last 65 or so tokens of the
  4161-token prompt. The same holds for `gpu-kv-q8-float`: for any multi-row
  chunk the q8 cache is dequantized to f16 (`deq_k` and `k_q8_eff` in
  `adapter/lower/attention/route.rs`, where the effective q8 flags are false by
  construction), so its prefill reaches the mrows tier exactly like the other
  runs. Decode, at 1 row, never takes the tier on either arm, so the decode
  differences can only come through the prefill history, unless a run differs
  from itself; run-to-run reproducibility was not checked.
- linux-9060xt reported the `gpu-float` decode cell going the other way on RADV
  (row over, default under at ub4), and found its off arm alone moving about 2x
  with chunk height. That is reported by linux-9060xt, not measured here.

**What is open.**

- The spread rule (c) asks for, on this machine: `measure_gpu_tolerance` on one
  build (main at `caa5c9be`), d4096 and d16384, ub 2 to 7 plus the default, both
  arms, restricted with
  `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`: 28 runs. It is
  partly run: 23 runs are done and 5 are owed (`B-AMDWIN-UB-SPREAD-PARKED`,
  which has the restricted runs' times). The ub4 runs
  (`docs/testing/gpu-tolerance.md`, "The AMD Windows mrows row at ub4") were on
  `3dee7434`; the spread has since rerun them on its own build. The unrestricted
  d16384 runs took about 6600 s here (6821.331 s default and 6597.491 s row) and
  the d4096 ones 804.522 s and 861.364 s.
- The AMD Windows mrows row is held until the spread passes rule (c).

### B-AMDWIN-DEEP-FLOAT-DECODE-UB4 — the default route's `gpu-float` decode is over `DEEP_TABLE`'s Float row at d16384 with `INFR_TOL_UBATCH=4` on AMD Windows (2026-12-14)

**What was measured.** Qwen3-0.6B, `measure_gpu_tolerance` at
`INFR_TOL_DEPTH=16384`, `INFR_TOL_UBATCH=4`, `INFR_TUNE` unset, on origin/main
at `3dee7434`; RX 9060 XT, AMD Windows driver 26.11.2 (2.0.416),
AMD_PROPRIETARY, `Vulkan0`; `INFR_TOL_REFCACHE=on`, under `gatr job`. The
`gpu-float` decode's worst KL is 2.6575e-4 (position 16461) against the Float
row's 2.0e-4, and its `topk_cos_min` is 0.999735 against 0.9998. `gpu-float`
prefill passes (kl_max 3.2742e-5), and so does every other gated cell of that
run. Scored by hand against `DEEP_TABLE`, as the ub4 record in
`docs/testing/gpu-tolerance.md` describes. The shipped gate does not see it:
`deep_runs_for` runs the default chunk height and ub32 only.

**Why it matters.** It is the default route, no tuning row: a user who sets
`device.ubatch` to 4 on this card gets decode at 16K past the bound the deep
case holds every other configuration to. It also sets the bar rule (c) holds
tuning rows to on this device, so closing it tightens that bar too.

**What is not known.** The cause. Decode at 1 row never takes the mrows tier, so
the chunk height can reach decode only through the K/V the prefill wrote
(summation order in the small-chunk prefill attention is the guess, from
linux-9060xt's report that its off arm moves about 2x with chunk height on
RADV). Whether it reproduces run to run, at other heights (the spread in
B-MROWS-UB4-DEEP-DECODE-SENSITIVITY will show 2 to 7 on this device), on other
devices, or on RADV for the same card, was not checked.

**Next.** Read the spread's default arm for which heights are over; then a
per-op diff of the prefill K/V at ub4 against the CPU reference's (or against
ub32 on the same device) to find the first layer that moves.

### B-REFCACHE-FINGERPRINT-CHURN — a gate-table bound edit still opens a cold reference-cache generation, and the S9 floor's working set overflows its cap (2026-12-13)

- **Bound edits still churn the fingerprint.** `table.rs` stays in the hash:
  `FIRST_ROWS` splits scored rows into phases (the gate, `offsets/`) and
  `MIN_TOP1_SCORED` is a verdict check; neither builds a query, but both are
  imported by the files that do (`gate/`, `offsets/`), and the bound rows share
  the file. Editing a bound in `TABLE` or `DEEP_TABLE` therefore still opens a
  cold generation; splitting the two constants out of the rows would let the
  rows join `fingerprint::EXCLUDED`.
- **`shadow.rs` and `shadow/` may be able to leave the hash.** They pick which
  summation orders the gate computes (`ShadowClass::report_takes_order_floor`);
  that cannot make an entry stale, because each order is keyed through
  `Emulation::fingerprint`'s `sum_order` line, so they are candidates to leave
  once someone has read them end to end. `metrics.rs` and `metrics/`, also
  verdict-side, stay in under "when in doubt, stay in" and have not been read
  for exclusion.
- **The cap overflows.** The S9 floor's working set is at least 952 entries,
  54.43 GB across `Vulkan0` and `Vulkan1`, against `Limits::DEFAULT.size_cap` of
  16 GB, so a warm run gets no cross-run hits; the table and the analysis are in
  `docs/testing/gpu-tolerance.md`, "The reference cache".

**Direction (owner, 2026-12-13):** store only what the checks read, kept exact;
never evict the current generation mid-run; then size the cap from the measured
slim working set for a two-GPU machine, with margin, recorded in
`docs/testing/gpu-tolerance.md`. Owner: windows-9060xt-infr.

**Parked (2026-12-14):** branch `windows-9060xt/refcache-floor-entries`
(`c19810f7`, rebased onto linux-9060xt's Int8 order-floor commit, which landed
on `main` as `9a619d9f`). Its changes to `tolerance/gate.rs` now belong in
`tolerance/gate/reference.rs`. It replaces the non-Forward emulated sum-order
runs with an order-floor entry (each pair's per-row KL as exact f64 bits,
payload tag `INFRFLR1`, served by `Oracle::order_pair_kls`) for every run that
takes the floor, and cleanup rule 3 no longer evicts the current generation. It
includes the Int8 case and an ignored Llama-3.2-1B Int8 identity test
(`an_int8_floor_on_a_real_model_is_the_largest_pair_kl`). Its last review round
found nothing; the full gate on `c19810f7` was green (nextest
`2920 tests run: 2920 passed`); the Int8 identity test and
`planted_gemma3_bugs_fail_the_fine_row_on_the_cpu` (`--features mutations`)
passed with `INFR_TEST_REQUIRE_MODELS=1`. Left to do, in order:

1. Rebase onto `main` (the Int8 floor landed as `9a619d9f`, and the XTX run's
   fix as `d8c11a26`, "count floor losses only past clean rows"), rerun the full
   gate, and ask the orchestrator before pushing.
2. Measure: a cold then warm full gate on both devices with snapshots, to get
   the working set under floor entries and the warm hit rate; set
   `Limits::DEFAULT.size_cap` from it and record the figure in
   `docs/testing/gpu-tolerance.md`.

### B-NONFINITE-BIT-TESTS-UNVERIFIED-NVIDIA — other shaders that test for NaN/Inf, and two masked-V tests that skip on both GPUs (2026-12-14)

**Kind:** coverage gap, found while fixing `attn_nc_fa`'s masked-V NaN on the
MX550 (the NVIDIA driver gave a bit-pattern test for a non-finite sum a result
that never fired). Vulkan does not guarantee NaN and Inf survive without
`shaderSignedZeroInfNanPreserve`, so any shader that depends on observing one is
driver-dependent.

- `exact_div.glsl` compares the operand bits (`xa > EXACT_DIV_INF`) to route
  NaN, Inf and zero. Its behaviour on the MX550 for non-finite operands is
  unverified (no test feeds it one there). It is included by `quant_q8.comp`,
  `quant_q8_row.comp`, `quant_f8_row.comp`, `quant_kv.comp`, `quant_turbo.comp`,
  `store_q8.comp`, `native_mmv_mrow.comp` and `rope_angle.glsl` (so `rope.comp`,
  `qk_norm_rope.comp`, `qk_norm_rope_interleaved.comp`, `mla.comp` and
  `rope_angle_test.comp`). Check: run a non-finite input through each family on
  Vulkan1 and compare with the host.
- `attn_partial_mrows.comp` still re-sums a row whose sum is not finite, tested
  on the exponent bits (`equal` form), so it is the one masked-V path that
  depends on seeing a NaN. `attn_kv_split_mrows_masked_nonfinite_v` passed on
  the MX550 with the batched kernel dispatched (it asserts
  `attn_partial_mrows_c256` ran), so the `equal` form worked on that driver;
  what is left open is only the dependence on observing a NaN. The known fix is
  `attn_nc_fa`'s: select 0 for a masked key's V in every block that holds one,
  and accumulate with an explicit `fma`.
- Bit identity of `attn_nc_fa`'s finite output with the previous release is
  verified only on the Xe1 (Mesa ANV 26.3.1) and the MX550 (620.85.02), whose
  compilers fused the old `part += S * V`. glslang emits a separate multiply and
  add without `NoContraction`, so on a driver that did not fuse it the explicit
  `fma` can move a term by an ulp: unverified there, within tolerance expected.
- `attention_prefill_flash_masked_nonfinite_v` and
  `attention_prefill_nonfa_masked_nonfinite_v` both print
  `skip: ... needs the 16x16x16 f16 cooperative matrix tier` on the MX550
  (Vulkan1) and the Xe1 (Vulkan0), so the coopmat flash and non-fa prefill
  kernels' masked-V handling is not exercised by any device here. It needs a
  device with that tier.

### B-DISK-STREAMING-CROSSOVER — Unattributed crossover figure in `docs/internals/disk-streaming.md` §1.3 (2026-12-13)

**Kind:** perf measurement · **Found by:** the S10 review of `docs/config.md`
(plan 37).

`docs/internals/disk-streaming.md` §1.3's "measured crossover" (about a quarter
of Qwen3-14B Q8_0 overflowing, where streaming starts to beat the CPU backend)
comes from the README section added in `9bfd76df` (2026-07-11), which does not
name the device. A re-measurement on a named device, recorded on its page under
`docs/perf/devices/`, would replace it.

### B-NATIVE-BACKENDS-LATER — CUDA, ROCm and MLX: revisit once the hardware is on the project (2026-12-15)

**Kind:** deferred decision · **Blocked on:** a real NVIDIA card (for CUDA) and
a Mac (for MLX's kernels). Owner, 2026-12-15: not now; look at it again once the
hardware is here.

- **ROCm: no.** infr had a native ROCm backend until 2026-07-31 and deleted it
  (`a922820`): a second AMD seam cost more to maintain than it returned. The
  wins in that campaign came from our own kernels' memory traffic and loads, not
  from the API, and Vulkan reaches the AMD features infr uses (cooperative
  matrix, int8 dot, subgroups). Revisit only if a measured AMD gap is traced to
  a feature Vulkan cannot reach.
- **CUDA: likely headroom on NVIDIA, deferred.** CUDA exposes more than Vulkan
  does there (the full tensor-core instruction set, asynchronous copies into
  shared memory, larger shared memory, FP8/FP4); llama.cpp's own CUDA backend is
  reported to be faster than its Vulkan one on NVIDIA, prefill above all (not
  measured here). Not taken now: the only NVIDIA card is the 2 GB MX550, so CUDA
  kernels would ship untuned, and a second backend doubles every kernel and its
  accuracy gates. The Vulkan route (office-infr's NVIDIA kernels,
  cooperative-matrix-2) comes first. Revisit when infr matches llama.cpp's
  Vulkan backend on NVIDIA and a real NVIDIA card can be measured.
- **MLX: no backend; its kernels as the Metal reference.** MLX runs its own
  Metal kernels, so as a backend it adds a C++ dependency and no hardware access
  the Metal backend lacks. Its tiled and quantized matrix multiplies, its
  attention and its use of Apple's Metal tensor APIs (MIT, already in `ref/mlx`)
  are the reference for tuning `infr-metal` once a Mac is here (see
  `B-MAC-PARITY`). Loading MLX-format models is plans 29 to 31, separately.

### B-MAC-PARITY — the Metal backend's gaps against Vulkan, as one index (2026-12-12)

**Kind:** index of Mac work · **Blocked on:** a Mac on the project. Nobody runs
one today (the `macos` job's comment in `.github/workflows/ci.yml`, and
`docs/setup.md`), so every item here that needs hardware evidence waits for one.
CI's `macos-15` runner does have a Metal device and runs `infr-metal`'s tests on
it, so correctness items that a test can check (parity, kernel names) do not
wait for a Mac; timings and whole-model runs there are not trustworthy enough to
replace one.

This is the map of what the Metal backend (`crates/infr-metal`) lacks compared
with Vulkan, collected on 2026-12-12 from a read of the code and the docs. Each
gap has its own entry: the new ones below, and the older entries named here.
When an entry ships, delete it and its line here.

**Order of the CI-verifiable items:** `docs/plan/39-metal-parity-through-ci.md`
(approved 2026-12-13) sequences the items below that CI can check: the dispatch
workflow, route observation, the whole-model arm, per-op coverage, the
command-buffer status check (S4), RoPE accuracy, the masked-V NaN (S6), the
review leftovers (S7), the precision report, `Op::MoeRoute` and the MoE panics
(S9), and then the features, with Gemma 4's head width 512 first among them.
This index stays the list of everything, including what waits for a Mac.

**Owner priority (2026-12-12):** accuracy and performance first, features after.
In that order:

- **Accuracy, verification:** `B-METAL-TOLERANCE-GATE`, `B-METAL-ROPE-BUILTINS`,
  `B-METAL-PRECISION`, `B-METAL-CMDBUF-ERROR-UNCHECKED`, `B-MASKED-V-NAN` (its
  Metal part), `B-METAL-WHOLE-MODEL-CI`, `B125`, `B150`,
  `B-METAL-SHADER-REVIEW`, `B100`.
- **Performance:** `B-METAL-PERF-SWEEP` (first, since every other perf item
  needs its numbers), `B-METAL-INT8-PATH`, `B-METAL-PREFILL-TILE-FLOOR`,
  `B-METAL-KV-QUANT-NATIVE`, `B-METAL-SHADER-FRONTEND-CACHE`,
  `B-METAL-TENSOR-OPS`, `B-PROF-METAL-TAPE`, `B-BONSAI-GPU-OPT` (its Metal
  part).
- **Features, after the above:** `B-METAL-MOE-COVERAGE`, `B50`,
  `B-METAL-DSV4-COMPRESSED-ATTN`, `B35` (Metal paging, phase 4),
  `B-METAL-SWA-RING`, `B-METAL-HEAD-DIM-256`, `B-METAL-ARGMAX-ROWS`, EXL3 on
  Metal (plan 31 S7e), the Metal bench driver (`B-METAL-BENCH-DRIVER`),
  `B-MACOS-DEFAULT-BACKEND`, `B68`.
- **CI and housekeeping:** `B143`, `B196`.

**Declined:** multi-GPU (tensor, expert or pipeline parallel) on Metal. Apple
Silicon has one GPU per machine, so `tp*.rs`, `ep.rs` and `p2p.rs` have nothing
to serve there.

### B-METAL-TOLERANCE-GATE — plan 23's accuracy gate has never run on Metal (2026-12-12)

**Tag:** metal · accuracy · **Blocked on:** a Mac

The whole-model tolerance gate (`crates/infr-llama/tests/gpu_tolerance.rs`,
`tolerance::shadow`) is Vulkan-only. `docs/testing/gpu-tolerance.md` says the
harness drives the CPU and Vulkan seams only ("Not measured", Metal), and that a
Metal run reports `precision: None`. A Metal run needs a `ForcedOn::Metal` arm,
and the gate's routing readback, `Op::MoeRoute`, is refused by Metal's executor
(`exec/moe.rs`, "the tolerance comparison's routing readback"), so MoE models
need that op first. Metal also files no precision report (`B-METAL-PRECISION`),
so the shadow gate cannot build its emulated reference for a Metal run. Do the
two together. Done when the S7 shadow sweep runs on a Mac with its findings
filed in `B-PLAN23-S7-FINDINGS`, as the other devices' runs were.

### B-METAL-WHOLE-MODEL-CI — no whole model runs on Metal in CI (2026-12-12)

**Tag:** metal · ci · accuracy

CI's `macos` job runs `infr-metal`'s test targets
(`--include-ignored --nocapture`, an explicit list in `ci.yml`): per-op parity
against the CPU reference (`tests/parity/`) plus the crate's other tests
(`kernel_names.rs`, `pcache.rs`, `device_facts.rs`); the bandwidth probes run
only from the `probes` input of the dispatch workflow `metal.yml`. It downloads
no model, so no forward pass of any family is checked end to end on Metal
(`B125` notes there is no llama-family model test and points here; the
2026-11-11 test review found, by reading, that the Metal sampling test uses
Qwen3 and compares Metal with Metal, and that the Llama test is greedy). The
other macOS steps run CPU goldens, not Metal. Add a small-model run on the macOS
runner: one small GGUF from the listed sources, scored against the CPU reference
within a stated bound, not a golden hash. Mind the runner's GPU working set
(`recommendedMaxWorkingSetSize` 5010800640 bytes, about 4.67 GiB, from the
`device_facts` run 49101996049 at `e7af6dd7`; see `docs/backends/metal.md`):
pick a model well under it. Doable on CI without a Mac, so it is the one Mac
accuracy item no hardware blocks.

### B-METAL-PERF-SWEEP — Metal's only numbers are from July, with no device page (2026-12-12)

**Tag:** metal · perf · **Blocked on:** a Mac

The only Metal figures are in `docs/backends/metal.md` ("Numbers (M3 Pro
18-core, `infr compare --sweep --dev MTL0`)", state as of 2026-07-05): decode
about 0.89–1.00× of llama.cpp's Metal backend, prefill 0.80–0.92×. They carry no
per-row date, there is no Mac page under `docs/perf/devices/` and no Metal row
in `docs/perf/results.md`, and five months of changes have landed since. Owed:
an `infr compare --sweep` on a Mac against llama.cpp Metal, with the 16k and 32k
depth cells and both tools' raw t/s, recorded on a new device page and in
`results.md`. The goal (beat llama.cpp on every supported model) cannot be
judged on Metal without it. When fresh numbers land, drop the provenance note
above the table in `docs/backends/metal.md` along with the old table.

### B-METAL-INT8-PATH — Metal has no integer-dot path (2026-12-12)

**Tag:** metal · perf · **Blocked on:** a Mac

Metal's `Capabilities` set `i8_dot: false` and `coopmat_i8: None`
(`crates/infr-metal/src/lib.rs`). Every quantized GEMV and GEMM runs float,
where Vulkan has the dp4a and int8-coopmat families (`native_gemm_dp4a_kq`,
`native_gemm_mmq_*`, `native_gemm_i8cm_*`), which carry much of its prefill and
decode speed. Whether Apple hardware has an instruction that makes a
quantized-activation path pay (read what `ref/llama.cpp/ggml/src/ggml-metal`
does, and check `simdgroup_matrix` int8 support) is the first question; the
float path may win. Measure before building. Needs `B-METAL-PERF-SWEEP` first.

### B-METAL-PREFILL-TILE-FLOOR — Metal prefill sits at about 53% of f16 simdgroup peak (2026-12-12)

**Tag:** metal · perf · **Blocked on:** a Mac

`docs/backends/metal.md` records prefill (pp512) at 0.80–0.92× of llama.cpp
(Qwen3.5-4B 0.80×, gemma3-1b 0.82×) and decomposes it by ablation to a tile
floor of about 6.9 TFLOPS, about 53% of the f16 `simdgroup_matrix` peak, for the
`linear_*_cmm` / `_hmm` GEMMs. The doc calls that about llama.cpp's own
effective rate, so "what remains is MMA/tile scheduling margin, not an
addressable component", and names Xcode's per-line shader profiler (not
installed on the dev box) as the next instrument for the last 10-15%. These are
the biggest recorded Metal gaps. Re-measure first (`B-METAL-PERF-SWEEP`), then
profile the GEMM with that instrument against llama.cpp's Metal `mul_mm`
kernels.

### B-METAL-TENSOR-OPS — Metal 4 tensor ops are unused (2026-12-12)

**Tag:** metal · perf · **Blocked on:** a Mac with an M5 (or later) GPU

`docs/backends/metal.md` lists Metal 4 tensor operations as a remaining lever,
likely M5-only (the doc: `has tensor = false` on M3). Nothing uses them. Like
Vulkan's coopmat tiers, it would be a capability-gated path with the
`simdgroup_matrix` GEMM kept as the fallback, chosen by the selection logic in
`policy.rs`.

### B-METAL-KV-QUANT-NATIVE — Q4_1, Q5_0 and Q5_1 KV prefill has no in-kernel decode on Metal; the decode prepass is slow on both backends (2026-12-12)

**Tag:** metal · perf · **Blocked on:** a Mac for the measurement

Metal reads f16, f32, Q8_0 and the coupled Q4_0 / IQ4_NL KV caches natively.
Q4_1, Q5_0, Q5_1, bf16, turbo2/3/4 and any mixed K/V pair go through a
dequant-to-f16 prepass (`docs/backends/metal.md`, which calls it "the Vulkan
model"), measured there at about 3× slower than f16 at d4096.

Vulkan uses the same prepass model, so most of this is not a Metal-only gap:
turbo2/3/4 expand through `dequant_turbo_f16.comp`, and Q4_1/Q5_0/Q5_1 take
`dequant_kv_f16` for token decode as well
(`crates/infr-vulkan/src/adapter/lower/attention/record.rs`, the attention KV
expansion, `rec.dequant_kv_f16`). The one difference is in PREFILL: Vulkan's
coopmat flash prefill decodes Q4_0/Q4_1/Q5_0/Q5_1 in-kernel when the flash
geometry holds, K and V share the format and `attn_flash.dequant` is on
(`flash_dequant_fmt`), skipping the prepass. So the parity gap is that prefill
decode, for Q4_1, Q5_0 and Q5_1 (Q4_0 is already native on Metal). Whether
Metal's `attnflash2` kernels can take it, and what it is worth, needs a
measurement at d16384 and d32768 (the doc's figure is at d4096 and is for
decode); start from `B-METAL-PERF-SWEEP`. The decode cost of the prepass, which
re-expands the whole prefix every token, is a lever for both backends, not a
parity gap. Vulkan already built that lever as an opt-in, `kv.inline_decode`
(`INFR_KV_INLINE`, gated by `is_kv_inline_decode` for Q4_0/Q4_1/Q5_0/Q5_1), and
it does not win. Commit `633a4864` replaced the per-element decode with a
coalesced, block-amortized vec4 decoder (`dqv4`) and measured it on the RX 7900
XTX, Qwen3-8B, inline against prepass: Q4_0 0.98x / 1.00x / 1.00x and Q5_0 0.97x
/ 0.97x / 0.95x at d1024 / d4096 / d8192. It erased the earlier per-element
regression (0.52-0.86x) but ties the prepass at best, which is why the switch
stays off. So block-at-a-time in-kernel decode is not a known win on RDNA3, and
for Metal an in-kernel decode of these formats is not a known win either;
measure before building one. The doc also says turbo2/3/4 destroy small models
on every backend, so they are not a target.

### B-METAL-SHADER-FRONTEND-CACHE — every launch recompiles the MSL front end (2026-12-12)

**Tag:** metal · startup perf · **Blocked on:** a Mac to measure

Metal caches pipeline states in an `MTLBinaryArchive` (`src/pcache.rs`), but the
MSL source is compiled to a library again on every launch
(`newLibraryWithSource:` over the assembled `msl_source()`).
`docs/backends/metal.md` ("Shader compilation and the on-disk pipeline cache")
says an `MTLLibrary` cannot be serialized, and the only supported way to persist
a `.metallib` is `xcrun metal` ahead of time, which would make Xcode's
command-line tools a runtime dependency; the fix it names is a build-time
`.metallib` shipped in the release artifact, and only if the front end dominates
a warm start. CI's `tests/pcache.rs` prints a cold-vs-warm table that times the
front-end compile against pipeline creation on the macOS runner, into the CI
log. The front end's share of a real launch on real hardware is unmeasured. Read
that log first; build the `.metallib` only if the front end dominates a warm
start.

One table has been read, from a paravirtual CI device and three kernels, which
is not representative; its figures and source are in `docs/backends/metal.md`
("Shader compilation and the on-disk pipeline cache"). The real-hardware
measurement is still owed.

### B-METAL-MOE-COVERAGE — Metal runs MoE on the device only for Q4_K/Q6_K experts of one shape (2026-12-12)

**Tag:** metal · feature (after accuracy/perf)

`moe_ffn_on_device` (`crates/infr-metal/src/exec.rs`) takes the device path only
when every expert bank is Q4_K or Q6_K (`moe_expert_kerns`), `n_used <= 16`,
`ne` and `n_ff_exp` are multiples of 256, the router reads the same activation
as the experts (`router_x == x`), gate and up are separate banks, there is no
per-expert down scale, and the `moe` switch (`INFR_METAL_MOE=0`) is not set.
Everything else runs the experts on the host, and such a graph is also kept off
the replay tape. Also refused outright: `Op::MoeSharedExpertAdd` (qwen35moe's
shared expert, so Qwen3.6-MoE cannot run on Metal at all). DeepSeek's routing is
`B50`. Owed: expert kernels for the other quant formats, the fused gate_up and
down-scale shapes (DiffusionGemma, `B100`), and the shared-expert op.

### B-METAL-DSV4-COMPRESSED-ATTN — DeepSeek V4's compressed attention is refused on Metal (2026-12-12)

**Tag:** metal · feature (after accuracy/perf)

`Op::Attention` with a compressed key segment (`comp`) has no Metal kernel
(`exec/attention.rs`), and `Op::GatherI32` (V4's `ffn_gate_tid2eid` hash
routing) is refused too (`exec/misc.rs`). So DeepSeek V4 cannot run on Metal, on
top of `B50`'s MoE gap. Port the Vulkan kernels. Low priority unless someone
asks for V4 on a Mac.

### B-METAL-SWA-RING — Metal allocates full-context KV for sliding-window layers (2026-12-12)

**Tag:** metal · memory · feature

Metal's `Capabilities` set `kv_swa_ring: false` (`lib.rs`), so SWA layers (Gemma
3, Gemma 4) get a full-context KV cache where Vulkan keeps a window-sized ring.
That wastes memory on long contexts on exactly the models that use SWA. Teach
the Metal attention and KV-write kernels the ring wrap, then flip the
capability.

### B-METAL-HEAD-DIM-256 — Metal attention refuses head_dim above 256 (2026-12-12)

**Tag:** metal · feature · **Plan:** `docs/plan/39-metal-parity-through-ci.md`
(S10, early)

The Metal attention kernels cap `head_dim` at `MAX_HD` (in
`shaders/attention.metal`), the size of their `acc[]` array, and refuse larger
heads ("exceeds MAX_HD 256"). Gemma 4 alternates head widths 256 and 512, so
every Gemma 4 model fails on Metal. Vulkan's `ATTN_KV_MAX_HD`
(`crates/infr-vulkan/src/adapter/lower/attention.rs`) bounds `attn_kv.comp`, and
its `hd512` parity cases (`crates/infr-vulkan/tests/attn_decode_parity.rs`) test
the `attn_decode` kernel, so neither is the Metal kernel's counterpart
one-to-one. Lift the Metal cap to cover Gemma 4's global head width, and keep
the loud refusal above it. Whether CI can run the kernel or only its fallback
depends on the runner's per-pipeline thread cap, which `docs/backends/metal.md`
("CI runner device facts") records: the static `attnvec_*` kernels at head
widths 64 and 128 are SHORT there, and head width 256 is not.

### B-METAL-ARGMAX-ROWS — Metal has no multi-row argmax or argmax-with-probability (2026-12-12)

**Tag:** metal · feature · perf

`argmax_rows: false` and `argmax_prob: false` (`lib.rs`). The runner never
builds a multi-row argmax for Metal, and the MTP driver never builds
`ArgmaxProb`, so both ops are refused (`exec/sample.rs`). MTP is parked on every
backend (`docs/models/mtp.md`), and the doc puts it net-negative on Metal
(acceptance 0.82 there, against about 0.95 on Vulkan). Add both ops when MTP is
revisited; they are small kernels and parity-testable in CI.

### B-MTP-VERIFY-BIT-IDENTITY — what keeps an MTP verify batch off the decode step's bits (2026-12-14)

**Tag:** vulkan · mtp · correctness

MTP is parked (`infr_llama::mtp::mtp_enabled` returns false, as it did at
v0.7.0), so no shipped CLI or server build reaches this. Related entries:
B-METAL-ARGMAX-ROWS (MTP on Metal), and the bullet on MTP verify on a MoE model
with `mmv_mw.moe_float` in B-DECISIONS-2026-11-26, the same decode/verify
bit-identity class on the Linear side. When MTP is revisited, a verify batch
(`Graph::mtp_verify`) has to score its rows as the decode step does. Keeping a
batch below `SPLIT_K_END_ROWS` rows off flash, nc_fa and the rows-batched tier
(`flash_prefill_admits`, `nc_fa_admits`, `batched_attn_ok`) is done, see
`docs/models/mtp.md`, "How infr runs it". What is left:

- **Left as it was, by design:** a verify batch of `SPLIT_K_END_ROWS` rows or
  more (the MTP prime, one un-chunked verify over the whole prompt) still takes
  flash or non-FA, and differs from decode there. The decode floor serves only
  the rows `split_ok` takes, and non-FA's score scratch grows with the square of
  the prompt.
- **Gap, no end-to-end test:** `mtp_spec_matches_target_only_greedy`
  (`crates/infr-llama/tests/cpu_backend/mtp.rs`) never reaches 8192 keys, so it
  exercises none of those guards, and it already fails at shallow depth on int8
  decode noise (its own doc). Nothing runs MTP against plain greedy at depth.
- **Not fixed, can still break bit-identity** (reviewer's findings, not
  confirmed on a device): with a Q8 KV cache, decode reads Q8 natively while a
  verify batch dequantizes it to f16 first; and the chunk shape differs, since
  decode under replay uses `baked_min_chunk` with a live chunk while verify uses
  `static_chunk`.

### B-EXL3-CPU-NATIVE — the EXL3 CPU path keeps a dense F16 copy of every weight (2026-12-08)

Plan 31 S7c dequantizes each EXL3 linear once at load (`seam/exl3.rs`, `wload`),
so the dense F16 weight, `16 / K` times the packed trellis, sits in RAM
(measured: peak RSS was 2,153,216 KiB (about 2.05 GiB), about 3.7 times the
594,777,400-byte `model.safetensors`, against 471,608 KiB, about 1.2 times the
396,705,472-byte file, for the same model as a Q4_K_M GGUF (unsloth). One run
each, on an i7-1355U laptop under Linux, a release build, peak RSS from the
kernel's maxrss for the child, command
`infr run <model> "The capital of France is" --dev cpu --ctx 512 --max-new 4 --temp 0 --no-think`.).
The packed bytes stay mapped. Finishing it: a CPU trellis dot that keeps the
weight packed, over activations rotated with `Op::Hadamard` (`x · diag(suh)`,
the left Hadamard, the product with `W_hat`, the right Hadamard, `· diag(svh)`),
held to the dense path's logits (the synthetic twin test, then the S7a dump).
Not started; the native dot would need its own bound, since it sums in a
different order. The tolerance harness's reference is not this path: in
reference mode the CPU takes the unrounded f32 `W` (plan 31 S7d-1). Coverage
gap: the S7a model has no padded width, so the padding slice is checked only by
the synthetic twin test, whose twin is built with the same formula as the slice;
no real padded EXL3 model was run. Also open: the padded weight's price in
`weights::tensor_resident_bytes` counts the stored (padded) shape.

### B-EXL3-VULKAN-NATIVE — the native EXL3 Vulkan path: what is left after S7d-3 (2026-12-08)

Plan 31 S7d-3 landed the native path (`exl3.native`, default on): the packed
trellis stays in VRAM, `exl3_mmv` serves one row, `exl3_dequant` plus the f16
GEMM serve more, the rotations are graph ops (`seam::exl3::Rotations`), and the
LM head stays a dense F16 weight. The measured dispatch cost, the VRAM fit, the
`exl3.prefill_coopmat` finding and the dense fallback's looser bound are in
`docs/plan/31-model-formats.md` (S7d-3, "Measurements and gaps"). What is left:

- **The LM head is dense.** Its trellis (117 MB for this model) would need a
  `W_hat` scratch as large as the dense head (311 MB) at every multi-row
  dispatch, and chunking by output columns takes `exl3_dequant` a tile-range
  parameter (a trellis tile index is `kt * tn + nt`, so a column chunk is
  strided across tiles); no GEMM writes a dst column slice either. The
  tile-range parameter (a first and a count of tile columns, with the matching
  `exl3_mmv` window) was not built; a column-chunked head with it is the way to
  put the trellis head back. Not measured against a column-chunked head.
- **Open from S7d-2.** `exl3_mmv` still reads each position's window with two
  word loads. `exl3_linear` refuses a trellis past `maxStorageBufferRange`
  rather than chunking it; no trellis of this model comes near it (the largest
  projection's is 1.2 MB). The decode GEMV parameters `exl3_mmv.warps`,
  `exl3_mmv.split_k` and `exl3_dequant.tiles` are guesses, unmeasured.
  `exl3_mmv` takes one activation row with no offset, so there is no row-count
  threshold: more than one row dequantizes, and a row-batched GEMV (spec-verify
  at two to eight rows) is a new kernel.
- **The `W_hat` scratch is allocated at the first compile of a multi-row graph,
  not at load.** `adapter::compile` provisions it
  (`VulkanBackend::provision_exl3_scratch`), and the runner compiles each
  prefill chunk's graph (`pf_plan = be.compile(&pf_g)` in `dispatch` of
  `seam/runner/prefill.rs`, called from the chunk loop), so an allocation
  failure is an error before any recording, but after the model has loaded. The
  fit already prices the scratch, so it is not expected to fail; allocating it
  at load needs a backend hook the runner calls after placement, which does not
  exist. It is freed when the backend drops and never shrinks while the model
  lives.
- **Padded widths on the GPU.** Refused (`seam::exl3::refuse_padded`), though
  the dense path could slice them. The native path needs a zero pad of the
  activations before the left rotation and a slice after the right one. No real
  padded EXL3 model has been run on any backend.
- **Other architectures.** Native mode refuses an EXL3 weight that is not a
  dense transformer's attention or feed-forward projection or the head
  (`refuse_unrotated`), and `check_rotated` refuses a graph that reads a trellis
  outside its rotations; MoE, MLA, DeltaNet and the like run on the dense
  fallback or the CPU.
- **Multi-device wrappers refuse EXL3** (`Exl3Weights::Refused`): sharding a
  trellis or a rotated activation across ranks is untested, and no multi-GPU
  machine is available here.
- **The dense fallback is not gated.** The gate runs the native path only, so
  the fallback's looser bound (about twice the native path's) is an accuracy gap
  that is not checked by a test of its own.
- **Prefill cost of the fma GEMM on the RX 9060 XT** (the route
  `exl3.prefill_coopmat` off sends the native linear to) is not measured here.
  The opt-in coopmat route waits on plan 23 S7's f16-operand tier against the
  emulated reference. The RX 9060 XT under AMD Windows takes the fma route
  pending a confirming run on windows-9060xt.
- **`infr bench -d 4096` on the MX550** is refused by the VRAM guard while
  `infr run` holds 0.92 GiB at a context of 1024; the gap is not investigated.

### B-EXL3-NATIVE-SPEED — win back the native EXL3 path's prefill and decode dispatch cost (2026-12-08)

**Native stays the default on every Vulkan device, and no tuning row may turn
`exl3.native` off, even where a fast card measures it slower** (orchestrator,
2026-12-08): it is about twice as close to the f32 reference as the dense route
(`B-EXL3-VULKAN-NATIVE`, tolerance). A measured regression is this slice, not a
row. What to build, in the order the evidence points:

- **(c) The native prefill gap.** The Xe1 and RX 7900 XTX figures and the
  profile shares are in `docs/kernel-tuning.md`, `exl3.native`.

  Plan, in this order:

  1. **Fold the rotations into their neighbours**: the forward one into the
     preceding norm's output or the dequant-GEMM's activation load, the inverse
     into the GEMM's epilogue, which removes two dispatches and two activation
     round trips per linear. This touches the GEMM, which on an f16-coopmat
     device must stay on f32 activations (`exl3.prefill_coopmat`, `18d0cdb9`):
     the coopmat GEMM failed the tolerance row on the RX 7900 XTX at position 0.
  2. **Dequantize less**: reuse a weight's `W_hat` across a prompt's chunks
     instead of once per linear per chunk. At most the 7.6% `exl3_dequant_t4`
     share (`docs/kernel-tuning.md`, `exl3.native`); a scratch per weight costs
     the dense weights back (what the format saves), so a cache keyed to the
     room left, or a larger default chunk for a native model, trades the two.

- **Fuse the gate/up and q/k/v linears of the trellis path.** They are separate
  because each has its own `suh` and `svh`; their forward rotations read the
  same input, so one input rotation per distinct `suh` is still needed, but the
  trellis GEMVs of a group can be one dispatch over a concatenated output.
- **Cut the dispatches per linear (part done).** When `exl3_mmv.fuse_had` is on,
  the one-row projection is two dispatches: the forward `Hadamard` is folded
  into `exl3_mmv`'s activation read (`exl3_mmv_had_w*`) and the `splitk_reduce`
  and inverse `Hadamard` are one kernel (`exl3_reduce_had`), bit for bit the
  four it replaced (`the_rotated_gemv_is_the_four_dispatches_bit_for_bit`). The
  `splitk_reduce` pass was already skipped at `exl3_mmv.split_k` 1 and the fused
  reduce is the inverse rotation alone there, so that skip is moot on the fused
  path. What is left: the gate/up and q/k/v fusion, in the item above.
- **Open from the rotation fold.** Each `exl3_mmv_had` workgroup rotates the
  128-blocks of its k range itself, so every workgroup of a split repeats the
  same rotation (the price of no extra dispatch and no intermediate write); a
  range that is not a whole number of 128-blocks rotates the blocks it overlaps
  and reads only its own tiles, so any `exl3_mmv.split_k` stays bit-identical.
  The blocks per shared-memory pass (`EXL3_HAD_CHUNK` in `exl3_mmv.comp`) is a
  fixed constant, not tuned.
- **The fold loses on slow/bandwidth-bound GPUs and wins on RX 7900 XTX; gated
  behind `exl3_mmv.fuse_had` (done 2026-12-10):** recorded in
  `docs/kernel-tuning.md`, `exl3_mmv.fuse_had`. The MX550's EXL3 tg128 at d2048
  failed in every arm; the cause is not diagnosed. Follow-up alternatives to
  investigate later (not blocking): keeping a separate forward rotation dispatch
  when `exl3_mmv.split_k > 1` while folding only the inverse
  (`exl3_reduce_had`), or tuning `exl3_mmv.split_k` / `exl3_mmv.warps` per
  device. Unmeasured: RX 9060 XT (RDNA4), Windows drivers, Intel Arc, newer
  NVIDIA.

- **Fused trellis GEMM for prefill.** Prefill currently runs `exl3_dequant` into
  the `W_hat` scratch buffer followed by a separate F16 GEMM (`(c)` above).
  Fusing trellis dequantization into the prefill GEMM would avoid the separate
  `exl3_dequant` dispatch and `W_hat` scratch round trip. For native EXL3 on the
  CPU (today dequantized to dense F16 at load), see `B-EXL3-CPU-NATIVE`. Rough
  cross-run figures (not a controlled A/B): EXL3 runs at about 0.2 to 0.4 times
  GGUF Q4_K_M on Qwen3-0.6B.

### B-MX550-BONSAI2-UB32-DECODE — Bonsai-2 Q2_0's `gpu-ub32` decode is past its old row on the MX550 and the RX 7900 XTX under RADV (2026-12-09, updated 2026-12-22)

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** plan 23 S7/S9 (emulated
reference for qwen35 / DeltaNet); diagnosed

`gpu_seam_tolerance_bonsai2` (`Ternary-Bonsai-2-2B-Q2_0.gguf`, prism-ml) fails
on the MX550 (Vulkan1, NVIDIA 620.85.02) in one configuration, `gpu-ub32` prompt
2 decode: KL 9.2740e-3 at position 183 against 5.9000e-3, and mean KL 3.6126e-4
against 3.4000e-4. Every other configuration and prompt passes there, and the
whole gate passes on the Xe1 (Vulkan0, Mesa ANV), as do the PQ2_0 and PTQ1_0
gates on both devices. It fails with the same figures to every digit on
`17cf6224` and on `3c7658c2` (the faster `hadamard.comp`), so it predates that
change, which is bit-identical. The rows were set from the RX 7900 XTX and the
Raphael iGPU under AMD's Windows driver only (`9dd0e102`, the comment on the
Bonsai-2-2B rows in `tolerance/table.rs`): those two AMD devices ran with
`mmv_mw.q2_warp=off` (the default on AMD), and neither NVIDIA nor `cpuprod` was
in the measured set. Command:
`INFR_DEV=Vulkan1 INFR_TOL_REFCACHE=on INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored only --test-threads 1 -E 'test(=gpu_seam_tolerance_bonsai2)'`.

Recorded in `docs/testing/gpu-tolerance.md`, "The table".

The RX 7900 XTX under RADV (Mesa 26.3.2) fails in the same cell: KL 8.3623e-3 at
position 183 (`d74f845f`, 2026-12-22). Both cards pass it against the emulated
reference, bound 1.0000e-2: 4.1856e-3 on the MX550 (`9471140f`), 3.5490e-3 on
the RX 7900 XTX.

**Resolution (owner, 2026-12-22):** the old row stops binding on a card once it
is switched over (plan 23, S9). The row is not widened and
`nvidia-mx550-mmv-q2-warp` stays. Left: that slice for the MX550, and the switch
of the RX 7900 XTX. The test stays red until then.

### B-METAL-SHADER-REVIEW — first read of the Metal KV writers, indexer, norms and DeltaNet (2026-12-09)

**Tag:** review · metal · **Blocked on:** nothing; small fixes

One read-only pass over the Metal code "Review coverage as of 2026-11-12" listed
as unread: the f16/f32 writers in `kv_cache.metal`, `topk_mask_f32` and
`lightning_indexer_f16kv` in `attention.metal`, the rest of
`elementwise_norms.metal` and `deltanet.metal`. Each was compared with the CPU
reference and the matching Vulkan shader, and its host binding in
`crates/infr-metal/src/exec.rs` was read; nothing was built or run, and no Metal
device ran them. No wrong math or precision defect was found. What is left:

- **A replayed tape's `WriteKv` position is unchecked.** The tape reads the
  position from the positions buffer on the GPU, so `check_kv_write` can only
  require `rows <= cap` at record time; a replayed position past the cache end
  writes out of bounds. Options, not a decision: a capacity check in the replay
  driver before each replay, or a clamp or early return in the `writekv_dyn_*`
  kernels.
- **Nits:** the writers' `base` and `n` go to the kernel as `u32` (a cache of
  2^32 elements wraps, as on Vulkan); `topk_mask_f32` fills `kv_len` slots in
  one thread per row (correct, slow at long context; Vulkan spreads it over 256
  lanes); the decode, prefill and host causal-conv kernels sum in different
  orders (last-bit differences only).

Read clean: the f16 KV write rounding and overflow, the writer args structs and
bindings, the indexer's score (ReLU inside the head sum, scale on the weight),
its causal bound and tie order against `lightning_indexer.comp`, the top-k
mask's fill and scatter, every norm's epsilon placement and f32 accumulation,
the hyper-connection kernels, and the DeltaNet recurrence's gate, decay, beta
and state-update order and GQA mapping. Not compared: ggml-metal (no reference
read), `math::softplus` against `deltanet_gates_f32`'s formula, and the Metal
test code.

### B-PROF-TESTKIT-REVIEW — first read of `infr-prof`, `infr-prof-rt` and `infr-testkit` (2026-12-08)

**Tag:** review · coverage

One read-only pass over the three crates no earlier review covered; nothing was
built or run.

Read clean: the profiler's nesting and self-time accounting and its threading,
`nan_max`/`nan_max64` and `CaseReport::ok` (NaN and zero oracles fail),
`settle.rs`, `run_headless`, and the GGUF writer's layout against the v3 spec.
Not read: `infr_core::decode_spec` and the `infr_gguf` internals the test kit
calls, and the `#[infr_prof::instrument]` call sites beyond a grep.

### B-IGPU-FLOAT-PREFILL-SLOW — the Raphael iGPU's float prefill is about 19× slower than its int8 prefill, cause not found (2026-12-11)

**Kind:** open performance finding; nothing broken.

On the Raphael iGPU (`Vulkan1`, RADV with Mesa 26.3.1), gemma-3-1b-it Q4_K_M
with int8 and coopmat masked (`INFR_I8_DOT=0 INFR_COOPMAT=0`, the fp32 K-quant
tile on through `INFR_TUNE=gemm.kq_fma=true`) runs pp512 at about 24 t/s,
against about 457 t/s with the int8 dot on. The `native_gemm_kq_fma` tiles are
only about 2-4% of that run's time (the plan 23 S10 A/B in
`docs/testing/gpu-tolerance.md`, "The fp32 K-quant prefill GEMM in the float
runs"), so they do not explain the gap, and what does is not identified yet.
Owed: a read of an `INFR_PROF_OPS=1` profile of that run, including its rows
printed in seconds, to name the dominant kernels; then whether the float lineup
(plan 16) has a faster kernel for them.

### B-PLAN23-S7-FINDINGS — ranked shadow whole-model gate findings from RADV RX 7900 XTX & Raphael iGPU (2026-12-11)

Recorded in `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device".

**Still open for the XTX and the iGPU:** the XTX has no ERNIE-Q4 entries left
and the `-rdna4` entries are unchanged. Still unentered are Raphael's ERNIE-Q4
cells (the `Vulkan1` runs) and the XTX's and Raphael's LFM3-Q4 and Qwen3.5 cells
(the mixed-phase and `NotEmulated` families of that subsection). When those are
entered, rewrite the RDNA4 entries' `note` strings: they say the model has never
been run on another device and wait on a cross-check on Linux RADV (XTX, Raphael
iGPU), which the 2026-12-13 runs answered.

**Still owed for S7:**

- Shadow runs on the RX 7900 XTX under Windows. The RX 9060 XT Linux run, ERNIE,
  LFM3 and Qwen3.5 on the RX 7900 XTX and Raphael iGPU on Linux, and the AMD
  Windows RX 9060 XT and Raphael runs (the "windows-9060xt-infr" subsection of
  `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device") are done.
- Widening the RDNA4 S8 entries for ERNIE, LFM3-Q4 and Qwen3.5 to the XTX and
  the Raphael iGPU, with their `note` strings rewritten (the paragraph above).
- The full live RX 9060 XT rerun with the new S8 entries, expecting 0
  `UNEXPECTED` and 0 `STALE` lines in the log, was to follow office-infr's S9
  per-row order floor, which has landed on `main` (`66199bc8`): one rerun
  covering the new S8 entries and the floor is still owed (orchestrator's
  decision, 2026-12-12).

### B-LFM3-F16-COOPMAT-PREFILL-FIRST — LFM3 first-position KL far past the emulated offset on F16-operand prefill (2026-12-12)

Found by the S7 shadow sweep on the RX 9060 XT (RADV, Mesa 26.3.1, `main` at
`c3367895`): on F16-operand (coopmat) prefill the GPU sits farther from the
reference than the emulation predicts at position 0, in the `first` phase only.
The figures are in `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device",
subsection "linux-9060xt" (`lfm3-f16` prompt 0, `gpu`, `gpu-ub32`,
`gpu-float-static`, and `lfm3-q4` prompt 0, `gpu-float`, `gpu-float-ub32`,
`gpu-float-static`). The per-kernel cases and the `gemm.float_coopmat` A/B that
located it in the coopmat GEMMs are in `docs/kernel-tuning.md`
(`gemm.float_coopmat`; "The coopmat accumulate bias and the fresh accumulators,
measured").

**Also on RDNA3 (RX 7900 XTX, 2026-12-13).** The XTX shows the same
first-position excess on `lfm3-f16`, and `lfm3-q4` does not repeat it (figures
in the "linux-xtx" subsection of `docs/testing/gpu-tolerance.md`). On RDNA3 RADV
the float coopmat GEMMs are off by the row `radv-rdna3-float-coopmat-off`
(`docs/kernel-tuning.md`, `gemm.float_coopmat`); what still has no explanation
is why the F16 coopmat GEMM sits that far from the reference on either
architecture (item 2, below).

**Decision (owner, 2026-12-12): accuracy.** F16 and BF16 float GEMMs take the
fma GEMM by default on RDNA4 under RADV, on RDNA4 under the AMD Windows driver
and on RDNA3 under RADV (rows `radv-rdna4-float-coopmat-off`,
`amd-proprietary-rdna4-float-coopmat-off`, `radv-rdna3-float-coopmat-off`,
`crates/infr-vulkan/src/tuning/table.toml`; figures in `docs/kernel-tuning.md`
and the device pages). All speed and accuracy figures are from F16 models; BF16
takes the same route and is unmeasured. One-row decode is unchanged, but
multi-row float Linears (an MTP verify, `m` of 2 or more) take the fma GEMM too,
and decode throughput was not measured.

**What remains**, in the owner's order:

1. **K-quant coopmat switch (exists; measured in `docs/kernel-tuning.md`,
   `gemm.quant_coopmat`).** The tuning parameter `gemm.quant_coopmat` (default
   `true`, no row) sends quantized-weight prefill Linears to the non-coopmat
   tier when `false`, with attention and float weights unchanged
   (`gemm_route_caps` in `adapter/linear_route/nc_tier.rs`;
   `INFR_TUNE=gemm.quant_coopmat=false`, ignored GPU test
   `adapter::tests::gemm_dispatch::quant_coopmat_switch_flips_the_quant_gemm`,
   model `qwen3-1.7b-q6k` in `forced::MODELS`). Owner decision (2026-12-13):
   keep coopmat as the K-quant default and fix the bias in the kernel
   (`gemm.coopmat_fresh_acc`, `docs/kernel-tuning.md`). The known-defect scope
   carries `gemm.quant_coopmat` and `gemm.coopmat_fresh_acc` (`RunEnv`,
   `DeviceScope::Targeted`). The three `lfm3-q4` `gpu-float`, `gpu-float-ub32`
   and `gpu-float-static` prompt 0 first `kl_mean` `-nofa` entries (2.8232e-5
   over 2.0000e-5, emulated offset 4.5143e-6; they replaced the entries the
   `radv-rdna4-coopmat-fresh-acc` row closed) apply only with the row overridden
   off (`INFR_TUNE=gemm.coopmat_fresh_acc=false`) and `gemm.quant_coopmat` on;
   the replay check is
   `the_lfm3_q4_first_kl_mean_cells_follow_the_fresh_acc_setting`. The other
   K-quant entries are not scoped on `gemm.quant_coopmat`: a gate run with it
   off would report them stale, and `forced::settle` panics on a stale entry, so
   any default that turns it off needs that scoping first. A whole gate run with
   fresh accumulators off still fails the `qwen3-1.7b` `gpu-float` prompt 2
   first row (7.212e-6 over 7.0e-6): that is a correct failure of that
   configuration, which no known defect can excuse (a table-row miss comes from
   `Tolerance::violations`, and rows are keyed by table and class, not tuning),
   so an A/B of the switch goes through `measure_gpu_tolerance`.
2. **Win the speed back with the bias contained.** `gemm.coopmat_fresh_acc` is
   on by default only through the row `radv-rdna4-coopmat-fresh-acc` (RDNA4
   RADV, K-quants; `docs/kernel-tuning.md`, `gemm.coopmat_fresh_acc`; accuracy
   runs in `docs/testing/gpu-tolerance.md`, "The fresh-accumulator row on the RX
   9060 XT, accuracy runs").

   **LFM3-F16 under float coopmat stays open, unexplained.** RX 9060 XT RADV,
   `gemm.float_coopmat=true` (`fa312854`, arm B), LFM3-F16 prompt 0: first
   GPU-vs-f32 kl_max 1.38e-4, emulated-vs-f32 offset 1.68e-5 (GPU-vs-f32 8.2x
   the offset), GPU-vs-emulated 1.92e-4; prefill GPU-vs-f32 kl_max 2.8058e-5
   against an offset of 6.7531e-6 (4.2x). The GPU-vs-f32 figures are from
   `measure_gpu_tolerance` (`INFR_TOL_REFCACHE=on`), the emulated offsets and
   GPU-vs-emulated values from the shadow run of `gpu_seam_tolerance_lfm3`, both
   on `Vulkan0` with `INFR_TUNE=gemm.float_coopmat=true` at `fa312854`. F16
   weights are exact and the activations are declared F16 (`om::f16_operand`),
   and the per-kernel harness checks accumulation only. Hypotheses, none tested:
   K-order or tile-boundary effects at a 12-token prompt; the staging rounding
   mode (RTE against the emulation's); an undeclared conversion. With
   `gemm.coopmat_fresh_acc` on top (arm C) LFM3-F16 first stays 2.00e-4 against
   B's 1.91e-4 (`measure_gpu_tolerance` with
   `INFR_TUNE=gemm.float_coopmat=true,gemm.coopmat_fresh_acc=true`; kl_max, the
   maximum over the three prompts, which is the p1 cell, whereas the figures
   above are prompt 0 of arm B), so the excess is not the floor bias, and the RX
   7900 XTX (RDNA3) shows it too ("Also on RDNA3", above). The F16 and BF16
   cells need no row for this on RDNA4 RADV: `radv-rdna4-float-coopmat-off`
   keeps them on the fma GEMM.

   Still to do: flip `radv-rdna3-float-coopmat-off`,
   `radv-rdna4-float-coopmat-off` and `amd-proprietary-rdna4-float-coopmat-off`
   back (delete them) only when a coopmat variant lands within the fma path's
   accuracy class: the per-kernel harness error (`docs/kernel-tuning.md`) is
   still one-signed (means −0.79 to −1.00 against the fma GEMM's about 0), and
   the F16 excess just above is unexplained. Other formats (Q4_0, Q5_0, Q5_1,
   Q8_0, the i-quants) and the `_cm8` and `_bf16cm` tiles have no twin.

### B-RDNA4-COOPMAT-ACCUM — RDNA4's WMMA accumulate, fitted bit for bit; modelled as `CoopmatUnit::Rdna4` (2026-12-12)

Recorded in `docs/testing/gpu-tolerance.md`, "The RDNA4 cooperative-matrix
accumulate".

**Unresolved edge:** 1 output of the 139264 in the f16 dumps (`p331_f16`; row 8,
column 119) did not match, and the same output in its bf16 twin `p331_bf16`: a
2^22 product at K = 31 after an accumulator of −0.01068 left by K = 3, 31
binades below `E`. The GPU dropped the accumulator to 0 where the rule floors it
to −Q (`E` and `Q` as the fitted rule defines them:
`docs/testing/gpu-tolerance.md`, "The RDNA4 cooperative-matrix accumulate"). One
sample, not fitted; it may be a limit on how far the accumulator is shifted.

**Not probed:** f16 overflow, f32-subnormal accumulators (the model asserts a
normal f32 or zero accumulator), −0 operands, the GEMM rule bit for bit on other
drivers (keyed on the architecture, not the driver), and other tiles
(`native_gemm_warp_f16`, `native_gemm_ab_f16`, `native_gemm_warp_bf16cm`, the
staged K-quant `native_gemm_*` tiles). For the attention tiles the evidence so
far is matching mismatch counts under AMD Windows, output bits not compared and
Q zero in those inputs (`docs/testing/gpu-tolerance.md`, "The flash emulation
cases on the RX 9060 XT under AMD Windows"). Next: a bit-for-bit comparison with
non-zero Q, before `CoopmatUnit::Rdna4` is wired into the attention floor, which
still floors `attn_flash` as sequential; sequenced with plan 41. A coopmat
device of any other architecture is still unmodelled.

**Consequence (2026-12-12):** the owner chose accuracy over the prefill speed,
so RDNA4 RADV runs F16 and BF16 GEMMs on the fma path by default
(`radv-rdna4-float-coopmat-off`); a mitigation that contains the floor bias in
the coopmat GEMMs is what flips it back (`B-LFM3-F16-COOPMAT-PREFILL-FIRST`,
"What remains").

**K-quant three-arm measurement (2026-12-13):** recorded in
`docs/kernel-tuning.md`, "The K-quant three-arm measurement in full".

Open finding, inferred from the code and not reproduced: the mixed-phase
decision (`prefill_is_f32_only`, `kq_f32_prefill`) is made per `Graph`, so per
layer span (layer-major prefill) and per multi-GPU segment, not per forward.
With `gemm.kq_fma` on, a span with no uncovered Linear runs f32 while a span
holding one (a Q8_0 or Q5_0 weight at m 9 to 16, say) stays int8: a mixed phase
inside one forward. Chunked prefill has a related case, an int8 512-row chunk
beside an all-f32 tail chunk of 3 to 8 rows. The old tile gate already split per
span for m > 16, so the class predates this change; this change widens it to m 3
to 16. Closing it needs a forward-level signal analogous to `part_of_routed`,
which the span graphs would read instead of judging themselves.

**Speed to win back, AMD Windows (2026-12-13).** The row
`amd-proprietary-rdna4-float-coopmat-off` costs F16 prefill on the RX 9060 XT
(AMD Software 26.11.2, `3760c705`, ON then OFF mean t/s): LFM3-1.7B-F16 pp512
2003.82 to 1498.58 (-25.2%), pp2048 2293.57 to 1492.45 (-34.9%), pp512@d16384
1822.97 to 1418.96 (-22.2%), pp512@d32768 1729.27 to 1342.61 (-22.4%);
ERNIE-4.5-0.3B-PT-F16 pp512 15955.56 to 8300.37 (-48.0%), pp2048 15479.57 to
8363.34 (-46.0%), pp512@d16384 5219.39 to 3989.36 (-23.6%), pp512@d32768 3175.06
to 2682.81 (-15.5%). All runs and the KL table are in
`docs/perf/devices/rx9060xt-amdwin.md`. The target is a coopmat variant (or a
faster fma GEMM) inside the fma path's accuracy class on both drivers; the deep
cells lose least. BF16 is unmeasured.

**Discriminators, not built.** The fitted RDNA4 rule in this entry has one K=16
WMMA step as four 4-key groups, each flooring every product and the incoming
accumulator. A block's fresh tile therefore takes 16 accumulator floors (four
groups in each of four steps) plus the one-signed floors of every product, and
the product floors do not depend on the accumulator at all: they are per key,
and flat in the keys per split, which fits the data and makes them a candidate
for the residual beside the ones above. A per-step fresh accumulator (a zeroed
tile per MMA step, not per block) still leaves 3 accumulator floors per step and
all the product floors, so its gain does not follow from the fitted rule; no
gain is claimed, and its cost (3 more f32 adds per O fragment per block, and the
VGPR, occupancy and spill check) is only worth paying if the data say the
accumulator floors dominate. The cheapest discriminator is on the CPU, with no
kernel: the existing per-kernel harness model (`coopmat_rdna4_dot` in
`infr_core::emulate::order`, `CoopmatUnit::Rdna4` in
`kernel_precision/floor.rs`) can predict the `_fa` P.V residual on these exact
inputs. If it reproduces about -1.5e-7 to -4e-7, the P.V side is confirmed and
the score side is not needed; if it falls well short, look at the score
accumulate, the f16 rounding of P and exp. That is the next step, not built in
this slice. Two more, cheaper than a kernel family: P carried as an f16 hi/lo
split for the P.V MMA (a coopmat A operand must be f16) separates the f16
rounding of P, and an f32-exp variant separates exp.

**What the gate can and cannot say.** The `_fa` builds are asserted per (build,
depth) to satisfy `|mean(flash - per-row)| <= T + 4 standard errors`, with `T`
derived from the twin's structure (`fresh_accumulate_term` and
`signed_mean_term` in `attn_flash_few_rows_tests.rs`: one block's directed chain
over `KV_BLOCK` keys, one f32 add per block, the per-block correction and exp,
the combine, doubled for `l`, plus the flash and per-row score terms and the
per-row pass's weight-sum error). It is a worst case over the signs of the
products and it is wide: 4.4e-4 to 1.24e-3 in the pinned `_fa` cells and 4.5e-4
to 6.5e-4 in the pooled policy cells, against measured `_fa` values of 5e-8 to
5.6e-7. It grows with depth mostly through the per-row route's worst-case weight
error (`route_weight_err`) and the score terms, not through the twin's own
depth. It does not resolve the residual, and the plain bias (1.5e-6 to 4.4e-5)
passes it too.

What catches what. On RDNA4, a broken twin is red through `bias_gate`: the
twin's mean error against f64 must read below the plain build's (the plain
build's mean error is past 4 standard errors of zero there, so the gate is
asserted, and the test requires every cell to have been asserted). A scale break
of 1.2e-4 was red under the earlier, narrower guard (8.5e-5); under the present
guard it would pass it, and be caught by `bias_gate`. On a device that rounds to
nearest there is no resolved plain bias and `bias_gate` is printed, not
asserted: a broken twin there is caught only by the guard (above about 4.4e-4),
the f64 mean check (about 1.7e-4, a scale break of 3e-4 failed it) and the
elementwise bounds. Blind spot: a partly broken twin whose residual lands
between about 1e-6 and the plain level, for example a tile reset only every few
blocks, passes the guard and `bias_gate` alike. A tighter derived bound would
need the sign structure of the sums, which is data, not structure.

**Known risk: the gate's margin on other RDNA4 cards.** `bias_gate` needs the
twin below the plain build by more than 4 standard errors of both, and the test
requires that of every cell on RDNA4. The margin shrinks where the plain bias
shrinks. A device with more compute units makes the fold pick more splits (a
shorter run per split), which lowers the plain bias; a correct twin could then
land where the plain bias is resolved and the margin is not met, and the test
would read red. On the RX 9060 XT the smallest margin of the policy cells is
5.3e-7 (the fold at 8269 keys), and `sg` pinned to 8 splits at 8269 keys is down
to about 1.8e-7 (plain 1.51e-6, twin 2.06e-7, 1.4e-7 each). Only this one device
has run it; other RDNA4 cards are unmeasured.

No built-in row sets it: the twins' throughput against the plain builds is not
measured, so a perf A/B (pp512 and the 16k and 32k deep cells, on RDNA4 and one
other device class) comes first, then a row for RDNA4 under RADV, then the ub5
rerun in `B-RADV-RDNA4-FLASH-FEW-ROWS`. On the RX 9060 XT under RADV
(`RADV_DEBUG=shaderstats`, caches off) every twin has the same VGPR count,
occupancy and LDS as its plain build and no spills; code size is smaller. Gaps
that stay open: hd other than 128 (Gemma's 256, on `attn_flash_partial` or the
fused kernel) keeps the plain accumulate; the dequant-in-flash
`attn_flash_warp_deq_*` builds and the staged `attn_flash_partial_stage*` builds
have no twin (the warp shader's STAGE arm has no `FRESH_ACC` code), and
`attn_flash_cm2` keeps its own accumulate. The score accumulate (`Q.K^T`, an
8-step chain, left plain) is biased the same way but only shows where V
correlates with the score, which the noisy inputs do not exercise; a test with
correlated V is owed before the score side is called clean. The per-kernel
harness has no case for a `_fa` flash build
(`kernel_precision/attention/cases.rs` pins `attn_flash.fresh_acc` off, and the
precision table lists the twins under "no per-kernel case yet"), so their
accumulation order is not modelled. `attention_prefill_flash_masked_nonfinite_v`
covers the warp, bm32, BDA and sg builds, plain and `_fa`, but not the
`attn_flash_own*` or GQA-fold builds, plain or `_fa` (its closures pin
`attn_flash.row_own` and `attn_flash.gqa_fold` off): the `_fa` masked-V arm of
those builds runs only in their bit-identity and tolerance tests.

### B-ATTN-MROWS-NOISY-SEED-REUSE — `noisy_inputs` seeds every case from the seed alone, so the pairwise test's cases are correlated (2026-12-14)

`noisy_inputs` (`crates/infr-vulkan/src/attn_mrows_tests.rs`) builds its `Rng`
from `seed` only. Every case on one seed reads shifted slices of one stream: the
rows=3 case reuses rows=2's Q and its K and V are offset by two positions, and a
32/8-head case at rows=2 gets the bytes of the 16/8-head case at rows=4.
`attn_partial_mrows_matches_per_row_route_on_noisy_inputs` pools the cases' z
scores as independent (their sum over the square root of their number), so its
pooled z has a wider null spread than it claims. The test is green with margin
(max |z| 2.80 in the 2026-12-14 run), so nothing is known to be wrong; the
pooled check is weaker than stated. Fixing it takes a per-case seed mixed from
the seed, shape, rows and depth, as `case_seed` in
`attn_flash_few_rows_tests.rs` does, passed from that test's call site, and a
rerun to see the pooled z move.

### B-ROWS-X-NOHD-UNTESTED — the row-major split-K builds are not tested above head size 128, nor without the head-size specialization (2026-12-22)

`attn_partial_rows_x_matches_bitwise`
(`recorder/recorder_tests/attention_split_kv.rs`) compares `attn_split.rows_x`
on with off bit for bit, and the mrows tests hold `attn_partial_bda_rx` to their
bound, but every case has head size 128 or less. Not covered by any kernel-level
GPU test, found by reading:

- `attn_partial_nohd_rx` and `attn_partial_nohd_bda_rx`, which the recorder
  dispatches when `kernels.vulkan.attn_hd_spec` is off (`INFR_ATTN_HD_SPEC=0`;
  on by default) and `attn_split.rows_x` is on;
- head sizes 256 and 512 on the `_rx` builds. gemma-3 1B has 256, and the
  MX550's row turns the setting on. Whether that model's tolerance gate reaches
  them there was not checked.

To do: add 256 and 512 cases to the bitwise test, and run it with `attn_hd_spec`
off as well. Nothing is known to be wrong.

### B-ROPE-SCALING — what is left of applying every rope scaling our architectures' models declare (owner, 2026-12-06)

The owner put this ahead of Bonsai and right after plan 23 (2026-12-06). The
loader refuses, and the archs apply, the rope formats real models declare; the
survey and the refusal rules are in `docs/config.md` ("Rope scaling a model file
declares"), the checks against llama.cpp in `docs/testing/gpu-tolerance.md`
("Against llama.cpp: rope scaling a file declares"). Code cites this id
(`refuse_unapplied_rope` and its errors in
`crates/infr-llama/src/config/refusals.rs`), so the heading stays while any
refusal names it. Owner's rule (2026-12-06): refuse flat out any rope format
infr does not apply, and support every format real models of the listed
architectures use.

**Decision, for the owner: DeepSeek and the keys llama.cpp now reads for every
arch.** `llama_model_base::load_hparams` at `89a6a470` (upstream #33032) reads
`rope.scaling.yarn_beta_fast` / `_slow` / `yarn_ext_factor` / `yarn_attn_factor`
for every arch, deepseek2 and deepseek32 included; B160's "llama.cpp ignores the
betas on deepseek2" held for the older loaders it was read from, and
`deepseek2_yarn_knobs_match_the_reference` pins the old behaviour. infr's
DeepSeek path still ignores them (corners 32 / 1, full ramp, `Config`'s
`rope_yarn_beta_fast` / `_slow`), so it differs from the current reference only
for a file declaring them, which B160 says exist (Mistral-converted
`deepseek2`). Following the new reference means `Config::from_gguf` reading them
for deepseek2 / deepseek32 through `Yarn::declared`'s helpers and that test
changing; not done, because it flips a recorded decision.

**Owed:**

- **Run-time opt-in YaRN against llama.cpp** (`rope.scaling = yarn`,
  `docs/config.md`, `[rope]`): the comparison at an extended context on the CPU
  and on Vulkan (`cpu_act_quant`'s `llama_cpp_last_row_against_the_reference`
  takes the `INFR_ROPE_*` variables), for qwen3 and for smollm3, whose per-layer
  gain has been checked against `smollm3.cpp` and `get_rope_params` by reading
  only.
- **A dedicated `--rope-scaling` / `--rope-scale` / `--yarn-orig-ctx` CLI flag**
  (none in `crates/infr-cli/src` today; `--set rope.…` covers it).
- **The gemma-3 4B tolerance row:** the next `measure_gpu_tolerance` run adds
  `gemma-3-4b-it-Q4_K_M.gguf` on Vulkan0 and Vulkan1 and a gate for it (no row
  reads a `linear` file today).
- **Not checked for YaRN files:** how the gap grows with depth (the ramp touches
  the low-frequency pairs, which matter more as positions grow); one more YaRN
  model of another arch (qwen2 and qwen3moe share the path and have only the
  config tests; no real file of either declaring YaRN is cached); Metal on a
  YaRN file or a `linear` file at all (Vulkan is checked; the divisors ride the
  `rope_freqs` Input, which gemma4 and llama already exercise on both). For
  gemma-3's `linear`, how the gap grows with depth (the global layers see the
  full context).
- **The Raphael iGPU's fourfold rise** under YaRN on the Bonsai-1.7B tolerance
  row is unexplained (the iGPU never takes flash, so the score-scale change
  cannot move it); the row stands (`docs/testing/gpu-tolerance.md`).

### B-SPLITK-PARTIALS-BINDING-RANGE — split-K prefill partials pass `maxStorageBufferRange` at about 131k keys on the 512 chunk (2026-12-14)

**Tag:** limits · vulkan · not a regression

A prefill chunk on the split-K tier (a ring past its wrap, or a short cache)
pools `split_pacc` as `rows * nh * n_chunks * hd * 4` bytes in
`adapter/lower/attention/record.rs`, with the fixed 512-key chunk
(`adapter/lower/attention/route.rs`) for 64 or more rows. For a 1024-row chunk
at 16 heads and head dim 256 that passes a 4 GiB binding range at 131,072 keys
(256 chunks). The failure is an allocation error, read from the code and not
run: `pooled` calls `alloc_uninit`, whose `make_alloc` runs
`check_bindable_size` for activation buffers and returns an `Err` naming
`maxStorageBufferRange`, host-side before any dispatch is recorded, so not a
device loss. Options: split the chunk's rows across several split-K dispatches
so each partials buffer fits, or bound the prefill microbatch by depth where the
placement reserve is computed. Not decided.

The route the non-flash coopmat tier takes for a chunk whose non-flash score
tile does not bind is in `docs/kernel-tuning.md` (`nonfa_route`, beside
`attn_nonfa`). What is left (none of it a new error):

- **Slower, unmeasured:** a chunk whose tile fit the old 2-byte score layout but
  not the 4-byte one, and whose split-K partials bind, used to take the
  non-flash tier and takes split-K (1024 rows, head dim 256: 65,536 to 130,816
  padded keys for 16 heads, 43,776 to 87,296 for 24). Split-K is probably slower
  there, and more accurate. Nothing deeper than d32k is measured.
- **Unverified on a device:** the f16-score build of the non-flash tier serves
  1024 rows of 16 heads at head dim 512 from 130,049 to 130,816 keys, and chunks
  of 64 rows past 1,048,576 keys (to 2,096,896 at 16 heads), where split-K
  cannot bind or stage. It is built, its precision table row and tokens are
  checked, and the routing is tested, but no GPU ran the 130k/1M-key fallback
  route end-to-end when it landed; its accuracy is the tier's before the 4-byte
  tile, being the same kernel. Past a million keys only an `INFR_KV_OVERFLOW`
  context reaches it.

### B-TOL-QWEN3-UB32-XTX — `gpu_seam_tolerance_qwen3` misses one prefill KL bound on the RX 7900 XTX (2026-12-07)

On the RX 7900 XTX (RADV), `gpu_seam_tolerance_qwen3` fails one row: run
`gpu-float-ub32`, prompt 2, prefill "KL 8.7249e-5 at position 155 over
8.5000e-5", a 3% miss. Every other qwen3 row passes. It fails identically at
`15c82e28` (after the interval in the bisect in `docs/testing/gpu-tolerance.md`,
"The table"), before the KV row alignment fix, so that fix did not cause it. The
same test passed on the RX 9060 XT under AMD's Windows driver on `d57944e4`
code, so it may be specific to the XTX, or to RADV.

It is not RADV-wide: on the RX 9060 XT under RADV, at `8478dd8e` (with the KV
row alignment fix) and `INFR_TOL_REFCACHE=verify`, the same row passes with its
worst KL 4.118e-5 at the same position 155 (mean 3.57e-6), about half the XTX's
figure. The bound stays as it is: find the cause, don't widen the row.

Recorded in `docs/testing/gpu-tolerance.md`, "The table".

The 8.5e-5 bound passed when it was set (3.093270e-5 at 4c4ccb89, by the bisect
in `docs/testing/gpu-tolerance.md`, "The table") and the failure came with a
commit in that interval. The F16 operand class's real spread at position 155
runs from 2.3e-5 to 8.7e-5 with the summation order. Lowering `max_splits` only
picks a better draw and costs pp512. The resolution is plan 23's: S7's shadow
gate judges the GPU against the emulated reference (f16 operands simulated),
where this noise belongs to the class, and S9 replaces the hand-set rows. Until
then the row stays failing on the XTX and is not widened. Not tested: why
`gemm.kq_fma` (the f32-operand K-quant tile) is never dispatched in
`gpu-float-ub32` on the XTX.

The bound stays as it is.

### B-FIT-RESIDENT-CLAMPS-CTX — a resident placement clamps the context below the request where streaming would hold it (2026-12-07)

When the weights only just fit resident, the dense placement picks resident and
the measured fit then clamps the context below the request, rather than
streaming the weights at the full requested context. More free VRAM can then
mean less context: a run that streamed fine fails once the device has room for
the weights.

Evidence, RX 7900 XTX (RADV Mesa 26.3.1), `gemma-4-31B-it-UD-Q5_K_XL.gguf`,
`INFR_PROF_VRAM=1 infr bench <gguf> --dev Vulkan0 --pg 16384,64 -r 1`:

- With another process holding about 1.7 GiB of VRAM (driver budget 22774.2 MiB
  at the post-fit checkpoint), `7772c0f1` printed "dense streaming: 350 weight
  blocks across 16 pools, 266 slots cached (15.69 GB arena + 2.15 GB ring;
  budget 18.26 GB; ctx=16464; chunk=128)" and ran pg16384+64 at 270.5 t/s.
- With the device free (budget 24518.7 MiB), the same `7772c0f1` binary and
  `35a96771` both print "dense placement: resident with a 256-row prefill
  chunk", then "ctx clamp (measured): 16464 -> 13312 tokens against the 2.69 GiB
  the device reports free after the weights are resident", and the run ends
  "prompt 16384 + gen 64 exceeds the session KV capacity 13312".

Not a regression: the two binaries agree on the same free VRAM. The MX550 shows
the same boundary in small (Qwen3-1.7B on `7772c0f1`: the pre-load fit chose
streamed at 3072, the post-load fit refused it).

Proposed rule: honour an explicit context request (`--ctx`, or a bench shape
that sizes it) over residency, streaming rather than clamping below what was
asked, and keep "resident, clamp the default context" when no size was asked
for, since resident is faster for short work. The slice states the stream's cost
at that context, measured at both ends (pp and tg, shallow and deep), on the XTX
and the MX550.

Sequencing: its own slice, after the small-heap reserves work (S2a, S3), not
folded into it. S2a and S3 move the boundary where "resident fits" ends, so
policy evidence taken earlier would need retaking, and accounting and policy are
reviewed separately. Assigned to office-infr after S3; the XTX evidence comes
from the XTX session on request.

### B-POOL-GROWING-BLOCKS — what the pool's growing blocks leave open (2026-12-07)

The pool (`heapr` over `heapr_vulkan`, since plan 36's S2) sizes each memory
type's next shared block from `MIN_DEVICE_BLOCK` / `MIN_HOST_BLOCK`, doubling up
to `MAX_DEVICE_BLOCK` / `MAX_HOST_BLOCK` (`crates/infr-vulkan/src/pool.rs`), the
schedule gpu-allocator 0.28 had; a block is capped at its heap, and the
activation cache that keeps the churn away is `kernels.vulkan.act_recycle_mib`
(`crates/infr-vulkan/src/recycle.rs`, `docs/config.md`). What is open here (the
growth that sizes a block past its request near the budget) is plan 36's S4
(block policy near the budget, and trimming the retained last block). S4c now
sizes a refused block-opening request to the request itself (plan 36, S4c; the
MX550 run that decides the reserve is still owed, and
B-POOL-FIT-REQUEST-UNTRACKED lists what it leaves open).

Measured with `INFR_PROF_VRAM=1 infr bench <gguf> --pg 4096,64 -r 1`, Qwen3-0.6B
and gemma-3-1b-it Q4_K_M: open pool blocks went from 320 to 8 MiB on the MX550
(`Vulkan1`, NVIDIA 620.85.02) and from 384 to 12 MiB on the Xe1 (`Vulkan0`,
ANV), the sub-allocated bytes unchanged. Without the cache a forward opened and
destroyed 5 blocks on Qwen3.5-0.8B and 3 on gemma3-1b on the Xe1 (2 to 5% of
prefill).

Open:

- **Behaviour that is new and not a bug:** the pool gives a request its own
  block when it is larger than the type's current block size, so while few
  blocks are open a pooled buffer below `DEDICATED_MIN` but above the current
  block gets its own `VkDeviceMemory`, freed when it drops. The guard charges it
  as `Commit::Own` (a personal block).
- **Not measured:** the RX 7900 XTX and Raphael (where the old blocks were a far
  smaller share of the heap) and any Windows driver; and whether a workload that
  allocates many such mid-size pooled buffers at once comes near
  `maxMemoryAllocationCount` or pays for the extra allocations in time. The
  cache's throughput effect is measured on the Xe1 and the MX550 only.
- **Not covered by any test of the cache:** a buffer with an allocation of its
  own (a dedicated one, or a pooled request larger than the block its type would
  open; the cache does not hold them, since each holds a whole `VkDeviceMemory`
  and the budget is for the small transient set), and every non-`Activations`
  usage. A unified-memory spill decision with held bytes in a retained block
  (where freeing the cache returns no memory) has no test: `device_local_room`
  ignores `kernels.vulkan.max_vram`, so forcing the decision means filling the
  device-local heap. The pool's unit tests run with the cache off
  (`test_config`) so they keep counting frees; only the tests in `pool.rs`'s
  `gpu_tests` that name it run with it on.

### B-POOL-FIT-REQUEST-UNTRACKED — what a request-sized block near the budget leaves unchecked (2026-12-16)

**Tag:** vulkan · pool · **Kind:** consequence of plan 36's S4c, not a bug found
**Evidence:** read from the code (`allocate_fitted`, `Commit::checked`,
`BlockPolicy::block_size` in `crates/infr-vulkan/src/pool.rs`); no run measured
it

When the guard refuses a block that a pooled `GpuOnly` request opens and that is
bigger than the request, the pool plans the allocation again with a shared block
holding exactly the request. One thing is left open that nothing tracks (the
near-budget opens and live-block count question was measured and ruled out on
the MX550; see `docs/plan/36-heapr.md`, S4c):

- **A right-sized block below `VRAM_GUARD_MIN_ALLOC` is admitted without a
  budget reading.** `Commit::checked` lets a commitment below that size through
  unasked, so after the schedule's block was refused, a request under it opens
  its own block with no check against the budget, as the small allocations of
  their own already are. The overshoot is at most one such block per refused
  opening. Settled by: deciding whether the second attempt should ask the guard
  whatever the size.

### B-UMA-SPILL-RELEASE-WAIT — a unified-memory spill near the edge can wait on the driver every forward (2026-12-15)

Since plan 36's S4b, `VulkanShared::release_recycled` waits for the signed
headroom (`heapBudget - heapUsage`) over the heaps the allocation guard counts
to show the blocks it destroyed (at most `RELEASE_SETTLE`, in `recycle.rs`). The
unified-memory spill check in `make_buf_ex_once` calls it whenever a `GpuOnly`
buffer fits the device-local heap only with the held activations and empty
blocks counted (`VulkanShared::reclaimable`). A run whose device-local heap sits
at that edge can take that path on every forward: the release frees the cache
and the kept blocks, the forward reallocates them, and the next forward's spill
check releases again. Each time it pays the wait: up to `RELEASE_SETTLE` when
the driver's figure lags the release, a few milliseconds or less when it does
not. The 2.6 to 3.7 ms for a whole KV allocation was measured on the RX 7900
XTX, a discrete card that never takes this spill path, with the earlier
device-local reading, so the cost on unified memory is unmeasured. It comes on
top of the block churn, which predates S4b (`docs/plan/36-heapr.md`, S4d). The
wait is bounded, so this is a cost, not a hang. Not observed in a run; inferred
from the code. To act on it: measure a run pinned at the edge on Raphael
(`INFR_PROF_VRAM=1`'s `opened` count per forward and the forward time), and if
it shows, stop releasing for a spill decision more than once per forward, or
decide the spill without the wait.

On Windows a wait that loops costs more per poll: `thread::sleep` of
`RELEASE_POLL` (1 ms) typically sleeps about 15 ms there, the timer's resolution
(windows-9060xt, 2026-12-16). Its probe found no wait that looped on AMD Windows
at S4b or S4c, so this has not cost anything yet. If the wait above shows up on
a Windows APU, poll with a finer timer or by a count of reads.

### B-SETTLE-GONE-UNLOCKED-READINGS — the settle's destroyed-bytes figure can undercount under concurrent allocation (2026-12-16)

`VulkanShared::release_recycled` (`recycle.rs`) sizes its wait from `gone`, the
difference of two `Pool::block_bytes` readings taken before and after the
release. Each reading takes the pool's lock on its own, so the two are not one
snapshot: a block another thread opens between them raises the second reading
and lowers `gone`, possibly to 0, which skips the wait. The wait is then missed
for that release and the retry is judged on the driver's figure as it reads. It
predates the settle's move onto the guard's heap set (the earlier device-local
reading was taken the same way). Not observed in a run; inferred from the code.
To act on it: have the pool report the bytes of the blocks its frees and trim
destroyed, counted inside each locked call, instead of differencing two
readings.

### B-FLASH-SCORE-SCALE — what the score-scale input to the flash kernels left (2026-12-07)

The flash prefill kernels (`attn_flash`, `attn_flash_partial`,
`attn_flash_warp`, `attn_flash_own`, `attn_flash_sg`, `attn_flash_cm2`) take the
score scale as a push constant (`0.0` = their own `1/√hd`), so a YaRN file's
`gain/√hd` takes the flash route (`flash_geom` in
`crates/infr-vulkan/src/adapter/lower/attention/route.rs` no longer tests the
scale). Left:

- **`attn_flash_cm2` ran on no device here.** It reads the scale like the other
  builds, but needs `VK_NV_cooperative_matrix2`, which neither RADV GPU has, so
  `attention_prefill_flash_coopmat2_matches_cpu` skips here, and
  `attention_prefill_flash_takes_any_score_scale` has no coopmat2 route. Owed to
  a device with coopmat2.
- **`attn_flash_reg` keeps its fixed `1/√hd`.** `attention_prefill_flash_reg`
  has no production caller (tests only), so a scale input was not added; it
  needs one before anything routes a non-default scale to it.
- **gemma4's scale of 1.0 does not reach flash.** The flash tiers are
  `hd == 128`, and gemma4's head widths are 256 and 512, so removing the scale
  condition changes nothing for it; those take the non-flash coopmat tier
  (`attn_qk` → `attn_pv`, `hd % 64 == 0 && hd <= 512`). A flash kernel for `hd`
  256 / 512 is a separate kernel build, not a scale change. No gemma4 file is in
  the Hugging Face cache, so none was measured.
- **Not measured:** the Raphael iGPU (no f16 coopmat, so it never takes flash)
  and GPUs other than the RX 7900 XTX and RX 9060 XT. A YaRN prefill past depth
  32768 was not run.

### B-KV-ATTN-ROT — llama.cpp rotates every quantized KV cache; infr rotates none on main (2026-12-06)

**Kind:** accuracy, needs measurement and a decision. llama.cpp (upstream and
the Prism fork) rotates Q and K after RoPE, V before the cache write and the
attention output after it, by an orthonormal Sylvester Hadamard matrix
(`build_attn` in `llama-graph.cpp`, with the rotation inputs `self_k_rot` and
`self_v_rot`). **The fork's rule**, read in `src/llama-kv-cache.cpp` on
2026-12-13: K is rotated (`attn_rot_k`) when rotation is not disabled
(`LLAMA_ATTN_ROT_DISABLE=1`, or the per-model switch `llama_model_set_attn_rot`
setting `model.attn_rot` false), `n_embd_head_k_all > 0`, `type_k` is quantized
(`ggml_is_quantized`) and `hparams.n_embd_head_k()` (layer `il = 0`'s width) is
a multiple of 64; V (`attn_rot_v`) likewise with `n_embd_head_v_all` and
`n_embd_head_v()`. `n_embd_head_k_all` is the head width shared by every layer
of that cache, or -1 when its layers differ, so a sliding-window model's two
caches each rotate at their own width (gemma4: 256 and 512). K's block is the
widest power of two dividing that width, from 64 up; V's is 64 (the widening is
commented out). The DeepSeek 3.2, V4, GLM-DSA and dots3 architectures also set
`attn_rot_k` when the full K head width equals the indexer head size.

On `main` infr rotates no quantized cache. The parked pq2_0m branch (plan 38)
rotates only a session that names pq2_0m (`crate::seam::AttnRot`; in such a
session a quantized other side is rotated too). So even on the branch, a session
without pq2_0m leaves its q8_0, q4_0, q4_1, q5_0, q5_1 and iq4_nl caches
unrotated, where llama.cpp rotates them.

What the fork's CPU build measured on 2026-12-06 (branch
`xtx-win/s6-pq2_0m-kv-parked`, `B-KV-ATTN-ROT`; not re-run), one 1258-token
prompt, KL of the last row's next-token distribution from the same build's f16
cache, both sides at the named type:

| KV   | Bonsai 2 2B, rot | Bonsai 2 2B, off | Qwen3.5-0.8B, rot | Qwen3.5-0.8B, off |
| ---- | ---------------: | ---------------: | ----------------: | ----------------: |
| q8_0 |          2.08e-6 |          1.49e-6 |           2.10e-4 |           1.89e-4 |
| q5_1 |          8.67e-6 |          5.57e-6 |           4.19e-4 |           1.92e-3 |
| q5_0 |          4.99e-6 |          3.87e-6 |           1.05e-3 |           6.42e-4 |
| q4_1 |          2.43e-5 |          1.13e-5 |           5.96e-4 |           2.69e-3 |
| q4_0 |          1.50e-5 |          3.90e-5 |           1.67e-3 |           1.78e-3 |

One row is too noisy to decide on: the differences go both ways and stay small,
unlike pq2_0m's (5.5e-4 against 2.4e-2 on Bonsai 2). To decide, score both with
and without the rotation over many rows (the `kv_check_prompt` rows, or
`measure_gpu_tolerance`'s prompts) and at depth, where a cache's error
accumulates. If it helps, widening `attn_rot` to every quantized format is a
change to `attn_rot_named` on the parked branch (which asks for pq2_0m on either
side), plus the `Kv8` profile's `offsets.toml` entries and the `SHADOW_FLOORS`
of every KV class it moves, re-measured. Two things it must keep: the rotation
is decided per layer (`attn_rot` takes the layer), since the reference rotates a
sliding-window model's two caches each at its own head width (gemma4: 256 and
512); and TurboQuant (turbo2/3/4), infr's own format with its own rotation and
no reference, stays out of the `quantized` test, so a turbo side is never
rotated twice.

Not measured on `main`; no decision.

### B-BONSAI-FULL-SUPPORT — support everything the Prism llama.cpp fork supports for Bonsai (owner, 2026-12-06)

**Kind:** new formats and model support; queued after `B-TUNABLE-KERNEL-SHAPES`
slice 3. Reference: the fork at `ref/llama.cpp-bonsai` (branch `prism`,
`ba8becb` on 2026-12-06), built for CPU (`build/`) and Vulkan (outside the tree;
see `docs/models/bonsai.md`). **What was built is `docs/models/bonsai.md`**
(phase 28 of the plans, last present at `90540239`), which lists what the fork
adds; its slices S1 to S5 are done, S6 is plan 38, S7 is under "Owner decisions
pending".

- **Formats infr does not recognise at all** (no `DType` in `infr_core::tensor`,
  no mapping in `infr-gguf`'s type table, read 2026-12-06): the KV-only `PQ2_0M`
  (145). A file in it is refused on load.
- **`prism.hadamard` beyond S2b** (`docs/models/bonsai.md`) (S2a and S2b run it
  on `qwen35`, with tolerance rows for Ternary-Bonsai-2-2B and the
  `Op::Hadamard` butterfly):
  - **Metal never ran it.** `hadamard_f32` (`elementwise_norms.metal`) was
    written beside the Vulkan kernel and not compiled or run on this Windows
    box; macOS CI compiles the library. No Metal run of a Bonsai 2 model, or of
    `Op::Hadamard` against the CPU, exists.
  - **Decode still loses 6-8% to the transform** on the RX 7900 XTX: tg128 385.7
    t/s with `Op::Hadamard` against 418.7 with the transform removed (wrong
    output), and 295.6 against 314.1 at depth 16384; prefill is within 1-4%
    (`docs/models/bonsai.md`, S2b, has the table). Each folded input is one more
    dispatch (up to one per `Site` per layer, plus the head's and the
    embedding's inverse). Fusing the signs and butterfly into the op that writes
    the activation (the RMSNorm before `attn_*`/`ffn_*`, the gated activation
    before `ffn_down`) would remove them; not tried.
  - **`Op::Hadamard`'s kernels reserve the widest block's shared memory at every
    block above 128.** `hadamard.comp` has a narrow build for blocks up to 128
    (EXL3's) that holds only 128 floats; every wider block, the Bonsai 2 files'
    512 among them, takes the build that declares a `HADAMARD_MAX_BLOCK` f32
    array (16 KiB, and a workgroup of it takes one block, so the array is sized
    for the widest block whatever the block is), where 512 needs 2 KiB.
    `hadamard_f32` (Metal) still declares that array at every block. A build or
    array sized per block (a specialization constant on Vulkan, a function
    constant on Metal) would let more workgroups share a compute unit, which may
    recover part of the decode loss above. Unmeasured.
  - **`gdn_v_grouped` regrouping is one `Op::CopyStrided` per key head per value
    head of a group** (`HadamardOps::forward_grouped`), so `nk·rep` ops per
    DeltaNet layer (48 on a 48-value-head, 16-key-head model). Not measured; a
    single permute op (or folding it into `Op::Hadamard` as an input
    permutation) is the fix if it shows.
  - **Refused, not wired:** every arch but `qwen35` (the fork also allows
    `llama`, `qwen3`, `qwen3moe`, `qwen35moe`, `qwen3next`, `gemma4`), folded
    expert weights (`*_exps`, `*_shexp`: `ffn_down_exps` reads an activation
    inside `Op::MoeFfn`), the MTP draft head, and the MTP head of a folded model
    (`load_mtp_head`).
  - **`gdn_v_grouped` with more than one value head per key head** is tested
    only on a synthetic model; no real file with it was run.
  - **DeltaNet q/k normalization: needs a decision.** The fork keeps
    `x / max(‖x‖, eps)` (`ggml_l2_norm`, `src/models/qwen35.cpp`); infr and
    upstream compute `x / sqrt(‖x‖² + eps)`. On Ternary-Bonsai-2-2B (CPU, the
    13-token fork dump) swapping infr's CPU to the fork's form moved the top
    logit by 0.013 and left the fork gap where it was (max |Δlogit| 0.124 →
    0.131, probability cosine 0.9999959 → 0.9999960). Matching it means a gated
    flag through `Op::DeltaNet` on all three backends for no measured gain; not
    done.
- **Each format needs:** the `DType` and GGUF mapping, `dequant_block`, its
  `decode_spec`, a CPU kernel (AVX-512 VNNI, AVX2, NEON, scalar oracle), Vulkan
  and Metal kernels, and a tolerance row on a real model compared with the
  fork's logits. Follow how `Q2_0` was wired in.
- **Beyond formats:** inventory every Bonsai-specific change the fork makes over
  upstream (architectures, GGUF metadata keys, tokenizer or chat-template
  handling, sampling) and support each one, or record here why not.

### B-BITNET-B158-ACTIVATION — `bitnet-b1.58` runs its FFN with SiLU (2026-12-24)

**Tag:** bitnet · correctness · **Waits for:** the refactor landing

infr treats `bitnet` and `bitnet-b1.58` as one architecture (`is_bitnet` and the
doc of `BITNET_B158` in `crates/infr-llama/src/arch.rs`) and runs the FFN with
SiLU (`act` in `crates/infr-llama/src/seam/runner/setup.rs`). The llama.cpp fork
Microsoft's files are made for uses a gated squared ReLU for `bitnet-b1.58`
(`build_bitnet_158`, `LLM_FFN_RELU_SQR`), and the model's `config.json` says
`hidden_act: relu2`.

- **Evidence.** Last-position logits of infr on
  `microsoft/bitnet-b1.58-2B-4T-gguf` (`i2_s`) on the CPU at 6, 64 and 512
  tokens, against transformers 5.27.1's BitNet (float32,
  `microsoft/bitnet-b1.58-2B-4T` at `04c3b9ad`): with SiLU the cosine is -0.478,
  -0.029 and -0.638. With squared ReLU in a throwaway build infr matches the
  reference without its 8-bit input rounding at 0.9999973, 0.9999612 and
  0.9999980, so the rest of the graph is right on the CPU. "The capital of
  France is" then completes " Paris. Paris is a city". Not run: a GPU.
- **Other architectures.** Every other one in `arch::ALL` agrees with llama.cpp
  `d8c5a344f` on the FFN activation, except that `diffusion-gemma` has no file
  there and is not checked.
- **What it takes.** An `Activation` variant on CPU, Vulkan and Metal with a
  decision at every match; the two architectures kept apart; and
  `cpu_backend/bitnet.rs` moved from an individual's upload to Microsoft's file.
- **Also open.** With that file's own chat template, which ends the prompt with
  the end-of-text token, `infr run` replies without regard to the question. Not
  looked into.

### B-BITNET-INPUT-ROUNDING — BitNet's linear inputs are not rounded to 8 bits (2026-12-24)

**Tag:** bitnet · accuracy defect, to close · **Next:** right after the refactor
lands

The published model rounds the input of every ternary linear layer to 8 bits per
token, scaled by that token's largest absolute value (`ActQuant` in
transformers' `integrations/bitnet.py`), because it was trained that way. infr
uses float inputs.

- **Evidence.** With the right activation (B-BITNET-B158-ACTIVATION), against
  the published reference at 6, 64 and 512 tokens: cosine 0.99514, 0.93350 and
  0.99981, largest logit differences 0.90, 1.47 and 0.56. The top token agrees
  in all three.
- **What it takes.** The rounding before each BitNet linear on CPU, Vulkan and
  Metal, measured for speed as well.

### B-CHAT-TEMPLATE-FILE — no way to give a model another chat template (2026-12-24)

**Tag:** chat · cli · config · **Kind:** feature, approved (owner, 2026-12-24):
to be built once all the refactors are in · **Waits for:** the refactor landing

infr reads the chat template from the GGUF only. A file with a wrong template
cannot be used with `infr run` or `/v1/chat/completions`; the way around it is
`/v1/completions` with the prompt written out by hand.

- **The case that shows it.** `microsoft/bitnet-b1.58-2B-4T-gguf`: its template
  ends the prompt with `<|end_of_text|>`, and transformers' own model then
  starts a new text too. With the template of Microsoft's original repository
  the same model answers "The capital of France is Paris.".
- **What it takes.** A path to a Jinja file as a config key and as a flag of
  `infr run` and `infr serve`, like llama.cpp's `--chat-template-file`; an error
  that names the file when it cannot be read or parsed; `docs/config.md`,
  `infr.example.toml` and `docs/server.md`; a test that the given template
  replaces the file's own.

### B-BITNET-TL2-ID-CLASH — BitNet's `TL2` shares type id 42 with `Q2_0` (2026-12-06)

**Kind:** considered, not fixed. BitNet's ggml (the llama.cpp microsoft/BitNet
pins as `3rdparty/llama.cpp`, isHuangXin/llama.cpp `390c3077`,
`ggml/include/ggml.h`) defines `GGML_TYPE_TL2 = 42`, the id infr's
`ggml_type_to_dtype` maps to `DType::Q2_0` (and `TL1 = 38`, which infr does not
map, so a `TL1` file is refused as an unsupported type).

- **What happens:** a BitNet `TL2` file parses as `Q2_0`. Since S1 of
  `docs/models/bonsai.md`, `check_tensor_layout` sizes it as `Q2_0`, and `TL2`'s
  size (BitNet's `ggml_nbytes` special case) differs, so in practice the file is
  refused on a tensor offset or on running past the end of the file instead of
  decoding garbage. Not guaranteed: a file whose `TL2` tensors happened to size
  the same as `Q2_0` would still load. No `TL2` file was tried.
- **Why not fixed:** nothing in a tensor's type id tells the two apart, and
  supporting `TL2` (a lookup-table kernel format) is not planned.
- **What a fix needs:** a signal to tell them apart before mapping id 42 — a
  metadata key or value the BitNet converter writes (to be found in its
  converter, not assumed), or the tensor sizes themselves — then a clear "BitNet
  `TL2` is not supported" error, with a test on a synthetic file.

### B-BONSAI2-ATTN-AT-DEPTH — Ternary-Bonsai-2-2B's attention is a third of its deep prefill on the RX 9060 XT (2026-12-22)

On the RX 9060 XT (AMD Windows 26.11.2, `e154a719`, `INFR_PROF_OPS=1`), pp4k at
depth 16384 spends 31 to 32% of device time in `attn_qk_warp` / `attn_softmax` /
`attn_pv_warp` against 55% in `native_gemm_q2_0`, so GEMM work alone cannot
close the cell: 2664 t/s against 6057 t/s for the Prism ML fork (`ba8becb`). It
takes those and not the flash tile because its head dim is 256: the GGUF's
`qwen35.attention.key_length` = 256 in Ternary-Bonsai-2-2B `Q2_0`. The adapter's
`flash_geom` requires 128; at 64 rows or more, `nonfa_shape_ok` takes any
multiple of 64 up to 512. Open: whether an hd 256 flash build, or a faster
non-FA tier, closes the attention part.

### B-BONSAI-CPU-OPT — optimize the CPU path for every Bonsai / ternary format (owner, 2026-12-06)

**Kind:** CPU performance; queued after `B-BONSAI-FULL-SUPPORT`. Covers `Q2_0`,
`TQ2_0`, `TQ1_0` and the new `Q1_0` / `PQ2_0` / `PTQ1_0` as they land.

- **Baseline, 2026-12-06:** recorded in `docs/perf/cpu.md`, "Ternary-Bonsai-1.7B
  Q2_0 against llama.cpp".

- **`PTQ1_0` (`docs/models/bonsai.md` S4, 2026-12-06) has a scalar kernel
  only:** `vec_dot_ptq1_0_batch` (the `Q8x32` activation, as the fork pairs it
  with `Q8_0`) expands each row through `tq1_0_expand_row::<128>` into a fresh
  `Vec` per row and runs plain `i32` dots, at one row and at several; it has no
  SIMD tier, as `TQ1_0`'s kernels have none. Not measured: no `PTQ1_0` CPU
  throughput against the fork yet.
- **`Q1_0` and `PQ1_0` (`docs/models/bonsai.md` S5, 2026-12-06) share that
  scalar path:** `vec_dot_q1_0_batch::<QK>` expands the signs to `±1` bytes per
  row (`q1_0_expand_row`) and runs `vec_dot_i8_blocks_q8x32`, the dot `PTQ1_0`
  uses. No SIMD tier. Not measured against the fork.
- **Read in the code, not measured (2026-12-06):** `vec_dot_q2_0_batch` serves
  decode and prefill; its AVX2 and VNNI arms call `q2_0_expand_codes`, which
  allocates two `Vec`s and writes every 2-bit code out as a byte for every row
  on every call, so a decode token pays a heap allocation and 4× the row's bytes
  per weight row. Each 32-element sub-block ends in a horizontal add and a
  scalar float multiply-add. There is no NEON arm (aarch64 runs the scalar
  oracle). `TQ2_0`'s `vec_dot_tq2_0` also expands the row (`tq2_0_expand_row`)
  per call.
- **Fix directions:** unpack in registers (shift / mask / `pshufb`) with no
  allocation; keep vector accumulators across blocks (changes the float
  summation order, so held to the tolerance rows instead of bit identity); a
  NEON arm; a repacked or decode-once layout if the measurement says decode is
  not bandwidth-bound.
- **Prioritized Slice F (CPU Bonsai SIMD + 256-bit `avxvnni`, audited
  2026-12-10):**
  - Eliminate per-row heap `Vec` allocations in `q2_0_expand_codes`
    (`vec_dot_q2_0_batch_avx2`).
  - Add a 256-bit `avxvnni` (`vpdpbusd`) dispatch tier in
    `crates/infr-cpu/src/simd.rs` (for Intel 12th–14th Gen / i7-1355U CPUs that
    have `avxvnni` without AVX-512).
  - Add AVX2 / AVX-VNNI SIMD kernels for `PTQ1_0` / `TQ1_0` / `Q1_0` / `PQ1_0` /
    `TQ2_0`.

### B-BONSAI-GPU-OPT — optimize the Vulkan and Metal kernels for every Bonsai format (owner, 2026-12-06)

**Kind:** GPU performance; queued after `B-BONSAI-FULL-SUPPORT`. Covers the same
formats as `B-BONSAI-CPU-OPT`, on every device we have: the RX 7900 XTX and the
Raphael iGPU here (AMD Windows driver), plus Xe1 / MX550 / RDNA4 through the
other sessions.

- **Open for `Q2_0`:** Raphael `Bonsai-1.7B` `pp2@8k` / `pp8@8k` / `tg`, and
  testing the 1-warp `Q2_0` GEMV `706a435c` on Raphael; and
  `B-XE1-MX550-BEAT-LLAMA` Slice 17 (Bonsai short turns on Xe1, MX550 `tg128`,
  the remaining ~2%).
- **Gaps on the RX 9060 XT (AMD Windows, `e154a719` against fork `ba8becb`,
  2026-12-22), biggest first; owner of the work: infr-windows-9060xt.**
  - **`PTQ1_0` decode and short turns:** tg128 54.4 / 332 t/s (0.164), pp2 39.2
    / 492 (0.080), measured before the run decode: re-measure against the fork.
    With it, `pp512` is 0.854 of the fork at d16k and 0.688 at d32k
    ([what infr gained](perf/devices/rx9060xt-amdwin.md)). It runs the float
    `native_ptq1_0`, 28 us a dispatch (profiled) where `Q2_0`'s int8 kernel
    takes 19. `Q1_0` runs the same way. Slice E below.
  - **Prefill, `Q2_0` / `PQ2_0`:** 0.37 to 0.64 from pp512 up. The plain
    `native_gemm_*` tile is 79% (2-2B) to 89% (1.7B) of pp512's device time;
    `native_gemm_warp.comp` has no Bonsai build. At d16k it is only 55% on 2-2B,
    so the warp tile alone cannot close that cell.
  - **`Q1_0`, everything:** pp512 616 / 9479 (0.065), pp2 13.0 / 520 (0.025),
    tg128 114 / 340 (0.334) on 1.7B, all measured before the run decode
    (`dqblk`): re-measure against the fork. With it, `pp512@d16k` is 0.693 of
    the fork ([A/B](perf/devices/rx9060xt-amdwin.md)).
  - **Order:** Slice E for `PTQ1_0`; Slice E for `Q1_0` / `PQ1_0`; warp builds
    for `Q2_0` / `PQ2_0`; warp builds for `PTQ1_0`, then `Q1_0` / `PQ1_0`.
- **Gaps on the RX 7900 XTX (RADV, `6101a09f` against fork `ba8becb`,
  [`devices/rx7900xtx-radv.md`](perf/devices/rx7900xtx-radv.md), run 6).** Its
  `PTQ1_0` and `Q1_0` figures predate the run decode. The same order as above
  fits:
  - **`PTQ1_0`:** 0.10 to 0.15 on pp2 to pp8 at d0, 0.29 to 0.36 on decode, 0.38
    to 0.62 on prefill from pp512 up.
  - **`Q1_0`:** 0.14 to 0.35 on pp2 to pp16 at d0, 0.40 on pp512 and tg128.
  - **Prefill of `Q2_0`, `PQ2_0` and `Q2_0_g64` at d0:** 0.46 to 0.50 on pp512.
    At depth the short turns are ahead of the fork (1.03 to 4.05).
- **`infr compare` prints no quant for `PTQ1_0` and `PQ2_0`:** the model name
  keeps the suffix and the `Quant` column reads `-`.
- **New formats:** each new format's first Vulkan / Metal kernel lands correct
  first (tolerance rows), then is tuned against the fork's Vulkan build, with
  any new shape or threshold exposed through `crates/infr-vulkan/src/tuning/`.
- **Slice A — `PQ2_0` full int8 `dp4a` Vulkan tier (DONE, 2026-12-10):**
  parameterized all 6 int8 shaders (`native_mmv_q2_warp`,
  `native_mmv_q2_warp_mrow`, `native_mmv_mrow`, `native_gemm_mmq_q2_0`,
  `native_gemm_mmq_wide`, `kq_stage.glsl` / `native_gemm_i8cm_kq`) on
  `-DQ2_0_QK=128u`, added all 29 `pq2_0` stems, added `DType::Pq2_0` to
  `MOE_MMQ_DTYPES` / `MOE_MMQ_PAGED_DTYPES` / `MMV_MW_DTYPES`
  (`mmv_mw.decode_int8@pq2_0 = true`), added `Int8` + `KvQ8` tolerance rows for
  `Ternary-Bonsai-2-2B-PQ2_0.gguf`, and verified parity, `kernel_precision`, and
  `gpu_seam_tolerance_bonsai2_pq2_0` on both Intel Xe1 (`Vulkan0`) and NVIDIA
  MX550 (`Vulkan1`). Measured under `gatr perf` (2026-12-10,
  `Ternary-Bonsai-2-2B-PQ2_0.gguf`, alternated int8 default vs
  `kernels.vulkan.i8_dot=false`, raw `t/s`, see `docs/perf/devices/xe1-anv.md`
  and `docs/perf/devices/mx550.md`):
  - Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `ubatch 256`): `pp512`
    `15.30 → 366.19` (`23.9×`), `pp2048` `16.30 → 376.13` (`23.1×`), `tg128`
    `8.43 → 28.32 t/s` (`3.36×`, `decode_int8@pq2_0=false` `8.53`).
  - NVIDIA MX550 (`Vulkan1`, driver 620.85.02, `ubatch 1024`): `pp512`
    `9.89 → 1156.46` (`116.9×`), `pp2048` `9.89 → 1104.53` (`111.7×`), `tg128`
    `7.12 → 111.11 t/s` (`15.6×`, `decode_int8@pq2_0=false` `7.06`, +3.1% over
    same-binary `Q2_0` `107.82 t/s`).
  - Remaining for `PQ2_0`: measure `native_gemm_i8cm_pq2_0_{l,m}` on an int8
    coopmat GPU (RX 7900 XTX / RX 9060 XT).
- **Prioritized remaining GPU slices (audited 2026-12-10):**
  - **Slice B (`Q2_0`/`PQ2_0` short turns + 1-warp decode cleanup):** remaining
    open items after reverting the conditional BDA load / `-DNO_SHARED` and
    `mmv_mrow.q2_warp_max_m` experiments (measurements in
    `docs/perf/playbook.md`, "Reverted `Q2_0`/`PQ2_0` decode and small-m prefill
    experiments"): per-dtype `m16_wide_out_f_max` (for MX550 `+9%`), and a full
    1-lane-per-64-elem block refactor of `native_mmv_q2_warp.comp` only if it
    avoids conditional loads (plus optional precomputed `sum_a` for `NR >= 2`).
  - **Slice C (64×64 `mmq_q2_0` SWAR):** vectorize 64×64
    `native_gemm_mmq_q2_0.comp` for `m = 17..64` (SWAR unpack replacing
    byte-at-a-time `rb()`).
  - **Slice D (`Bonsai-2`/`2.5` `qwen35` graph & recurrent ops):** fold
    `gdn_v_grouped` `[hd, nk, rep] -> [hd, rep, nk]` permutation into
    `hadamard.comp` (eliminating 2,304 `Op::CopyStrided` dispatches/fwd on
    `Ternary-Bonsai-2.5-27B`), add `HAD_S = {512, 1024}` builds (currently
    forces 16 KiB `HAD_S = 4096`) + `subgroupShuffleXor` inner stages (cut 9
    barriers → 4–5) + fused `hadamard_quant_q8` (-96 dispatches/token on
    `Bonsai-2-2B`), and add a 0-LDS 0-barrier single-warp register-resident
    `deltanet_decode` kernel for `rows == 1`.
  - **Slice E (`PTQ1_0` & `Q1_0`/`PQ1_0` int8 `dp4a` Vulkan tiers):** SWAR
    base-3 unpack (even/odd byte `u32 * 3u`) → `dp4a` for 4-byte-aligned
    `PTQ1_0` (`28 B/128 elems`) + `TQ1_0`, and 5-op SWAR sign unpack → `dp4a`
    for 1-bit `Q1_0`/`PQ1_0`, and measured `Int8` tolerance rows.
- **`PTQ1_0` (`docs/models/bonsai.md` S4, 2026-12-06) has the kernels `TQ1_0`
  has and no more:** the dense GEMV (`native_ptq1_0`), coopmat GEMM, the expert
  GEMVs and the embedding gather, all `native_decode.glsl`'s `TQ1_0` decode at
  `TQ1_0_QK = 128`, and on Metal `DEC16_TQ1_0_CODEC` at 128. No multi-row GEMV
  and no int8 tier exists for either format.
- **`Q1_0` and `PQ1_0` (`docs/models/bonsai.md` S5, 2026-12-06) have only the
  float decode:** the dense GEMV, coopmat GEMM, the expert GEMVs and the
  embedding gather from `native_decode.glsl`'s `FMT_Q1_0` at `Q1_0_QK` 128 and
  64, and Metal's `DEC16_Q1_0_CODEC`; no multi-row GEMV and no int8 tier (a
  sign-bit dp4a decode would be cheap).
- Measure shallow and deep cells (16k and 32k) on Raphael under RADV, raw `t/s`
  beside every ratio.

### B-RUN-DECODE-OTHER-DRIVERS — the run decode is not fully checked off AMD Windows (2026-12-22)

Owed on ANV and NVIDIA: the old-against-new kernel output comparison
(`crates/infr-vulkan/tests/decode_output_dump.rs`, its doc gives the commands)
and `run_decode_of_every_byte_matches_host_exactly`.

Owed on ANV, NVIDIA, the RX 7900 XTX and Raphael (RADV):
`gpu_seam_tolerance_bonsai_q1_0` and `gpu_seam_tolerance_bonsai2_ptq1_0`. On the
RX 7900 XTX the `PTQ1_0` run was stopped in its last greedy prompt, with every
distance and top-1 check before it within its bound; `Q1_0` did not run.

Owed on the RX 7900 XTX: old against new t/s for both models, at depth too,
beside the Bonsai fork.

`PQ1_0`, `TQ1_0`, `TQ2_0` and `MXFP4` have no tolerance gate, so the comparison
is their only check of kernel outputs on other drivers.

### B-PAGED-GEMV-MULTI-ROW-TESTS — the paged expert GEMVs are tested at one row (2026-12-22)

`linear_native_id_paged` and `linear_native_id_multi_paged` are tested at
`rows = 1` only, while short turns on a paged MoE use 2 rows and up. Nothing
refuses an `ids` or `y` buffer too short for the rows and slots asked for.

### B-NVFP4-RUN-DECODE — NVFP4 still decodes per element (2026-12-22)

`native_decode.glsl`'s `FMT_NVFP4` has no `dqblk`, so it loops `dq()`. A run
decode (two group scales from the block's scale word, 16 nibble bytes as one
`NW4`) decodes every byte value exactly as `infr_gguf` does, on both GPUs here,
but moves the expert and dense GEMVs' output on the Raphael iGPU (AMD Windows
26.11.2): by up to 5e-6 absolute on outputs up to 36 (1.5e-4 relative on small
ones), on synthetic banks of 768 by 192. The GEMM and the RX 9060 XT were bit
identical. The likely cause, not shown, is the driver factoring a group's shared
scale out of the accumulation. Decide: accept the shift, with tolerance rows for
an NVFP4 model (none is cached here), or leave the format on the fallback.

### B-LM-HEAD-VRAM-WRITE-REPLAY — why the LM head's VRAM write loses its overlap under replay on the RX 7900 XTX (2026-12-07)

`HostLogits` (8915c110) gives the decode logits row a device-local buffer where
the `Readback` buffer is not mapped device-local memory. On the RX 7900 XTX
(`Vulkan0`, RADV, Mesa 26.3.1) it costs `tg128` d0 on Qwen3-0.6B `Q4_K_M` 653.45
(`abdda370`) → 618.75 t/s (-5.3%) (`docs/perf/devices/rx7900xtx-radv.md`,
"2026-12-07: `logits.decode_row`, auto against direct");
`logits.decode_row = direct` (row `radv-rx7900xtx-logits-direct`) puts it back
at 653.96 t/s. The mechanism is not found, which is why the row exists as a
tuning parameter and not as a rule.

The evidence from the diagnosis is under `logits.decode_row` in
`docs/kernel-tuning.md`. On the other cards: the RX 9060 XT under RADV flat
(-0.6 to +0.6%; the per-run figures are in `docs/perf/vulkan-decode.md`, "Decode
logits on device, `8915c110` against `abdda370` (2026-12-07)"); AMD Windows
driver on the RX 9060 XT below in every decode cell, by under 1% (-0.76% at
depth 0, about -0.25% at depth; `direct` itself not yet measured there, an A/B
owed by its session); the MX550 (no ReBAR) gains +11.4%; the Intel Xe1 iGPU's
`Readback` is mapped device-local, so `auto` writes it directly; Raphael's
(RADV) is not, so `auto` copies there, at no measured cost (tg128 67.98 against
68.08 t/s with and without the device row; abdda370 68.05).

To find: why a VRAM-writing LM head does not overlap with the next dispatch
under replay on RDNA3 (a barrier or cache-flush the VRAM write brings, a
write-combining or L2 effect, the head's scattered 151,936-float write pattern
against the host path's), by a per-dispatch GPU timestamp trace of the replayed
tape with the row in each place. If a kernel-side fix (a coalesced write, a
barrier placed later) makes VRAM as fast, `auto` can be the rule again and the
row can go. Not reviewed: the 7900 XTX under the AMD Windows driver with a
larger model, and any RDNA3 part besides the XTX.

### B-XE1-MX550-BEAT-LLAMA — Beat llama.cpp across remaining Xe1 & MX550 shapes (2026-12-06)

**Kind:** Vulkan kernel + tuning optimization campaign for Intel Xe1 iGPU
(`Vulkan0`, Mesa ANV 26.3.1) and NVIDIA GeForce MX550 (`Vulkan1`, driver
620.85.02), closing every remaining loss cell vs `llama.cpp` (`d8c5a344f`)
documented in `docs/perf/devices/{xe1-anv,mx550}.md`. The Raphael RADV
`min_head_rows` figures and the S2a post-load fit measurements are in
`docs/kernel-tuning.md` ("The MX550's reserves, measured" and the
`attn_nc_fa.min_head_rows` paragraph).

#### Open

- **`attn_nc_fa.min_head_rows`, Raphael iGPU under the AMD Windows driver is not
  measured.** Under RADV it is; the generic default `24` is what Windows takes.
  Owed: the cells and command the rows
  `intel-xe-lp-anv-integrated-nc-fa-head-rows` and
  `nvidia-mx550-nc-fa-head-rows` record, with `min_head_rows={1,16,24,32}`, 3
  interleaved rounds under `gatr perf`. Add a row for that class if `24` loses.
- **Only one-KV-head shapes were measured** (`gemma-3-1b-it`). Models with 2 KV
  heads cross the default floor `24` at 12 rows and 3-head ones at 8 rows; none
  was benchmarked.
- **MX550 `load@4k` attention gap.** At the default chunk it is -16% against
  `llama.cpp` (1,237 vs 1,479 t/s) and it is attention
  (`docs/perf/devices/mx550.md`, "2026-12-13: `load@4k` at the default chunk").
  The P·V reorder and the f16 K/V staging (`e3157fa9`) landed after that
  profile: re-measure the gap and the `attn_nc_fa_hd128_g2` op profile, and
  `gemma-3-1b-it` `load@8k` (-53% was taken on a 128-row chunk). Further
  options, each needing tolerance rows first: a subgroup variant of
  `attn_nc_fa`, and f16 math.
- **`attn_nc_fa.comp` levers `e3157fa9` did not ship** (the diagnosis is in
  `docs/kernel-tuning.md`, the `attn_nc_fa` paragraphs): `BN = 32` (about 22.4
  KB shared, 2 WGs/SM on the MX550, a figure from before `e3157fa9`, which cut
  the hd=128 BM=32 tile to 27,520 bytes; `BN` is still `64u` in
  `attn_nc_fa.comp`), 4–5 barriers per block instead of 15 (also a
  pre-`e3157fa9` figure), and higher `4×4`/`4×8` register blocking. Also the Xe1
  cell `gemma-3-1b-it` `load@16k`, which still loses (-7%,
  `docs/perf/devices/xe1-anv.md`).
- **The post-KV margin lost the ring's padding in S2a.** The re-clamp now has
  `POST_KV_DEVICE_RESERVE` alone; the gemma-4-31B `INFR_MAX_VRAM`-tight re-check
  on the RX 7900 XTX is owed before the reserve is resized
  (`B-MX550-VRAM-RESERVES`).
- **Test mirrors outside the seam still add the whole upload ring:**
  `MOE_UPLOAD_STAGING` in `crates/infr-llama/tests/cpu_backend/main.rs`
  (`resident_run_need`), `OpenedRoom::staging` in
  `crates/infr-llama/tests/support/hostroom.rs` and the resident floor in
  `tests/support/placement_room.rs`. They overstate a run's need by the ring, so
  they skip or pick rooms conservatively.

#### Slice 15 follow-ups (the decode row, `docs/perf/devices/mx550.md`, "LM head logits in device memory")

- **One-shot scopes price the decode row even where it is placed direct.**
  `PlacementPins::logits_direct` is set only on a session's own pins
  (`with_decode_logits_of`); `enter_backend_scope`, `PlacementPins::default()`
  scopes and the multi-device wrappers have no `VulkanBackend` to ask, so
  `logits_row_bytes` charges the row there. It errs safe, but two entry points
  can fit the same model differently on the RX 7900 XTX. Fix: carry the choice
  on the `Backend` (a trait method, or the capabilities) so every scope can read
  it.
- **The MTP head and MTP verify paths have no test** that their logits are the
  step's own: no MTP model was in the HF cache on the machine that wrote the
  change. Both read through `HostLogits::read`.
- **Per-call logits outputs still write host memory:** the MTP verify batch, the
  prefill logits tap and the MTP head (`HostLogits::direct`). A device buffer of
  that size is priced by no reserve; bounded device-side staging (a fixed number
  of rows per copy) would give them the decode row's speedup.
- **Multi-device backends keep the direct write:** a tensor, expert or pipeline
  parallel backend's buffers are not plain Vulkan buffers, so
  `infr_vulkan::mapped_device_local` returns `None` and the decode row writes
  host memory on ranks that are discrete Vulkan devices. The pipeline backend's
  `copy_buffer` does not copy across its devices, so the fix there needs the
  copy on the rank that holds the LM head.
- **The DiffusionGemma denoise LM head** still writes its CPU/Metal `Readback`
  `logits_buf` directly (on Vulkan it writes the `sc_ping` pair).
- **`lm_head` grid:** its 75,968 workgroups go out as a 65535×2 grid, leaving
  55,102 idle; an even split in `Recorder::wide_grid` is bit-identical and took
  `lin_vocab_out` from 2.37 to 2.2 ms (one profile, while the host write still
  dominated). Re-measure after the decode-row fix.

#### Slice 16 — `attn_partial_mrows.comp` (`Xe1` & `MX550` `pp2`/`pp4`/`pp8@depth`, -11% to -49%)

Evidence: `INFR_PROF_OPS=1` on `Xe1 Q17 pp4@8k`: `attn_partial_mrows_c256_bda`
is 67.6% of GPU time (4.4 ms/layer). `attn_mrows.gqa_heads` and
`attn_mrows.subgroup` are in `docs/kernel-tuning.md`.

- `attn_mrows.gqa_heads` (default 1): the same A/B on other devices, the RX 7900
  XTX under RADV among them; d32768, which was not run; and `gqa_heads` 4 beyond
  the two cards measured.
- Why pp8@d8192 is flat on the Xe1 under `gqa_heads` when pp4 loses most of its
  rate. Whether pp8 takes this tier at all at that depth was not checked.
- `attn_partial` could share heads the same way, bit-identically. At the
  defaults (`attn_mrows.min_rows` 12, `attn_mrows.min_kv` 8192), rows 2-11 at
  depth, and every row count below 64 at shallow kv, take `attn_partial`; a
  device row that lowers `min_rows` to 4 leaves only rows 2-3 there. Decode is
  covered only where `attn_decode`'s `-DGQA_G` builds reach: hd 128 without a
  window (`attn_split.decode_gqa_heads`). Sharing in `attn_partial` would need
  its own parameter, `attn_split.gqa_heads`, over the f16 static hd=128 builds
  (bound and `_bda`). Lowering `attn_mrows.min_rows` so 2-3 rows take the shared
  mrows builds is not worth trying while sharing loses on the measured devices.

#### Slice 17 — Bonsai short turns & MX550 `B17` decode (`Xe1 B17 pp2/pp4/pp8@d0` -11% to -33%, `MX550 B17 tg128` -2.0%)

`INFR_PROF_OPS=1` on `Xe1 B17 pp4@d0` and `pp8@d0`: 93.7%–94.0% of GPU time is
in `native_mmv_mrow_q2_0_o4`. Allow `native_mmv_q2_warp_mrow.comp` (built and
verified bit-exact) to serve ordinary `m = 2..8` `Q2_0` prefills under a tuning
gate, and squeeze +3% out of `native_mmv_q2_warp_k16_nr1` on the MX550 to flip
`B17 tg128` (`124.4` vs `127`), `tg64@2k` (`93.9` vs `94.36`) and `tg256@2k`
(`92.8` vs `95`) into wins.

#### Slice 18 — Intel Xe1 `pp512` (`-10.5%` to `-33%`) and a full fresh re-sweep

Profile `native_gemm_mmq_wide.comp` `-DACT_LO` (`B-DP4A-GEMMA3-INT8`) on Intel
Xe1 against `llama.cpp` to close the remaining `pp512` gaps without compromising
`gemma-3` accuracy; re-sweep all cells (including stale `‡` Bonsai rows) and
update `docs/perf/devices/{xe1-anv,mx550}.md` and `docs/perf/results.md`.

### B-NEXTGEN-VULKAN-CAPS — audit existing capability usage and add next-gen NVIDIA/AMD probes & opt-in kernels (2026-12-05)

**Kind:** Vulkan capability detection + opt-in next-gen math kernels (off by
default behind tuning parameters where unmeasured, per `AGENTS.md`).

From the 2026-12-05 `infr-vulkan` capability audit:

The capability probes and the opt-in kernels `gemv.bf16_dot`,
`gemv.subgroup_rotate`, `gemm_f8cm.coopmat2`, `attn_flash.coopmat2`,
`gemv.coopvec` and `moe.coopvec` are on `main`, default off
(`docs/kernel-tuning.md`); what is owed is hardware validation.

**Working rule (owner, 2026-12-06):** one writer at a time on these opt-in
kernels. Build them all here, compile-checked and `spirv-val`-validated with
gating and parity tests, off by default, and test and tune them on the real
hardware later. Also owed: a measurement of `gemv.bf16_dot` and
`gemv.subgroup_rotate` on the RX 7900 XTX, which reports both.

**Next-gen NVIDIA (Ada/Hopper/Blackwell) & AMD (RDNA4+) opt-in kernels, still
owed:**

- **Remaining opt-in kernel ports**:
  - **P1 `VK_NV_cooperative_matrix2` follow-ons**: hardware validation of
    `gemm_f8cm.coopmat2` and of `attn_flash.coopmat2` on NVIDIA Ada/Blackwell.
    `attn_flash.coopmat2` (2026-12-06, `attn_flash_cm2.comp`: workgroup-scope
    S/P/O, in-fragment softmax, clamped tensor-layout Q/K/V loads, the usual
    split partials) is compile-checked and `spirv-val`'d only; run the ignored
    `attention_prefill_flash_coopmat2_matches_cpu` on a `cm2:y` device, then
    measure it against `attn_flash_warp` / `attn_flash_sg` at pp512 and at depth
    16k/32k. Not covered by the build: other head dims, the BDA / staged /
    dequant-in-flash paths, and the GQA fold (which it overrides). Coverage gap:
    the `cm2` routing in `Recorder::attention_prefill_flash` (its precedence
    over the fold, `sg_rows` and `row_own`, and the 64-row tile pick) is
    exercised only by that ignored GPU test, which skips on every device here;
    the unit test covers the gate function `flash_coopmat2_ok`, not the routing.
  - **Naming nit, not fixed:** `native_gemm_f8cm_q8_0.comp`'s `-DUSE_CM2`
    per-element callback `descaleElem` lacks the domain prefix `AGENTS.md` asks
    of GLSL helpers (it would be `gemm_f8cm_descale`); left for a change that
    touches that shader anyway.
  - **P3 `VK_NV_cooperative_vector` follow-ons**: RADV does not expose the
    extension (checked on Mesa 26.1.4 in default and driconf modes, per the
    former whole-system plan doc's "GPU / driver leads"; re-check with
    `vulkaninfo` when Mesa moves, not measured since), so AMD cannot run these
    kernels; hardware validation of `gemv.coopvec` and `moe.coopvec` on NVIDIA
    Ada/Blackwell. `moe.coopvec` (2026-12-06, `native_gemv_id_f16_coopvec.comp`:
    the F16 expert-bank id GEMV for decode and small-batch MoE, swapped in by
    `Recorder::linear_native_id_multi_at`) is compile-checked and `spirv-val`'d
    only; run the ignored `moe_f16_coopvec_gemv_matches_host` on a device with
    the extension, then measure against `native_idm_f16`. Not covered: quantized
    expert banks (coopvec takes f16 / fp8 / int8 matrices, so a Q8_0 or K-quant
    bank would need a repack or an int8 coopvec path), the paged pager arena,
    and the single-slot `linear_native_id`. Known gaps in both coopvec kernels
    (`gemv.coopvec`, `moe.coopvec`), to settle on hardware:
    - **The mapping, not the primitive, is the likely cost.** Each invocation
      points `coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor`
      layout, not one shared matrix in `InferencingOptimal` layout (which needs
      a `vkConvertCooperativeVectorMatrixNV` repack at load). A slow result
      should be read as "this mapping is slow" and measured against a
      shared-matrix, `InferencingOptimal` layout before concluding coopvec does
      not pay.
    - **f16 activation range.** `x` is rounded to f16 on the way in, so an
      activation past 65504 becomes inf; the down projection's input is not
      normalised, so a large-activation model can hit it where the float path
      does not. A scaled input (or an F32-input entry, where a device lists one)
      would close it.
    - **Unprobed on hardware:** `probe_coopvec_combos`
      (`vkGetPhysicalDeviceCooperativeVectorPropertiesNV`) and the
      `caps.coopvec_f16_f32` gate (the F16-input / F32-result entry and
      `vulkanMemoryModel`) have only run their extension-absent path here.
  - **P5 Native FP4 (`E2M1`) coopmat kernels — blocked on the shader toolchain
    (checked 2026-12-06):** an opt-in FP4 coopmat GEMM for MXFP4 / NVFP4 weights
    (whose nibbles are already E2M1 codes) cannot be written in GLSL yet.
    `GL_EXT_float_e2m1` (`GL_EXT_ocp_microscaling_types`) adds `floate2m1_t`,
    but forbids it in buffer and shared memory, has no conversion from wider
    floats (only constants and the `unpackFloat*xfe2m1` intrinsics), and says
    nothing about cooperative matrices; glslang (shaderc v2026.3 in Vulkan SDK
    1.4.357.0, and upstream `ParseHelper.cpp` on 2026-12-06) rejects
    `coopmat<floate2m1_t, ...>` with "coopmat invalid basic type" (the coopmat
    component whitelist stops at `floate4m3_t` / `floate5m2_t`). Only a
    hand-built SPIR-V type through `GL_EXT_spirv_intrinsics` would get past it,
    which was declined as unverifiable without hardware. Resume when glslang
    accepts E2M1 coopmat components. **Re-checked 2026-12-15: still blocked.**
    glslang `main` at `235879694a` (2026-12-12) has the same coopmat whitelist
    in `ParseHelper.cpp`. Its PR #4570 (merged 2026-12-11, "various fixes for
    `GL_EXT_ocp_microscaling_types`") adds error checks for `floate2m1_t`,
    `coopvecNV<floate2m1_t, N>` included, not coopmat support. No open or merged
    pull request or issue in KhronosGroup/glslang or KhronosGroup/GLSL mentions
    E2M1 or FP4 cooperative matrices. The one FP4 matrix change found upstream
    is SPIRV-Headers #648 (merged 2026-11-25), FP4 and FP8 for
    `SPV_INTEL_subgroup_matrix_multiply_accumulate`, an Intel extension that no
    Vulkan GLSL path here uses. Searched with `gh search prs` and
    `gh search issues` for `e2m1`, `floate2m1`, `fp4` and `microscaling`. Design
    notes for then: both operands must be E2M1 (the probe requires it), so
    activations need per-block (block = 32 for MXFP4, 16 for NVFP4) scales and
    every K-block's sub-product needs the outer-product rescale
    `s_act[row] * s_w[col]`, which a plain coopmat cannot apply in-fragment
    without a known accumulator layout (store to shared and read back per block,
    or use `coopMatPerElementNV` where coopmat2 exists). The probe also only
    records `f4_coopmat: bool`, not the tile shape, and FP4 hardware tiles
    likely have K = 32 or 64 (wider than one NVFP4 scale block), so the
    capability needs to carry the shape before a kernel can be gated on it.

### B-CROSS-TIER-DEFAULTS — the XTX `attn_mrows` A/B and the `row_own`/`sg_rows` promotion (2026-12-05)

**Kind:** cross-machine tuning handoff under the `AGENTS.md` rule ("Promote
cross-tier tuning wins to defaults"). Open, on the RX 7900 XTX:

- `attn_mrows.min_kv` / `attn_flash.min_kv_deep`: the A/B that would let a
  default replace the per-device rows (Intel Xe1, Raphael iGPU AMD Windows and
  the MX550 each set their own in `crates/infr-vulkan/src/tuning/table.toml`).
  Not measured. The XTX `attn_mrows.min_rows` A/B is done and keeps 12, so no
  default replaces the per-device rows for `min_rows`
  (`docs/perf/devices/rx7900xtx-radv.md`).
- Coopmat-only (`f16cm`, N/A on Intel Xe1 & MX550): `attn_flash.row_own` and
  `attn_flash.sg_rows` are proven bit-identical wins on the devices with rows in
  `table.toml`: `row_own` on RDNA3 RADV and RDNA3 AMD Windows
  (`radv-rdna3-flash-row-own`, `amd-proprietary-rdna3-flash-row-own`), `sg_rows`
  on those two (`radv-rdna3-flash-sg-rows`,
  `amd-proprietary-rdna3-flash-sg-rows`) and on RDNA4 RADV
  (`radv-rdna4-flash-sg-rows`). Promote them to defaults once the coopmat
  devices without a row are measured: RDNA4 RADV for `row_own`, RDNA4 AMD
  Windows for both, and non-AMD coopmat. `attn_flash.gqa_fold` is tracked in
  `B-GQA-FOLD-AMDWIN-AB-PARKED` and item 1 of `B-PLAN27-S5-GQA-FOLD`.

### B-LLC-SWEEP-LEFT — what `device.llc_bytes` (plan 26 S1) leaves (2026-12-02)

**Kind:** measurements owed by other machines, and coverage gaps of S1
(`crates/infr-vulkan/src/llc.rs`; the design and results are in
`plan/26-cache-aware-gpu-sizing.md`, "S1, as built"; the Xe1 and MX550 sweeps of
2026-12-10 are in `docs/perf/devices/xe1-anv.md` and
`docs/perf/devices/mx550.md`).

- **Sweep runs owed, with the rows bypassed:** the RX 9060 XT under RADV (the
  Linux 9060 XT box) and under the AMD Windows driver (the Windows 9060 XT box),
  the knee against the published 32 MiB. Run `llc::tests::llc_sweep`
  (`INFR_DEV=VulkanN cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- --ignored --nocapture`),
  which bypasses every row giving the figure and turns the store off, so it
  always measures. Its rows are the published figure only.
- **Few runs per device.** The run-to-run spread rests on five XTX runs and six
  Raphael runs, no more, both under the AMD Windows driver. The AMD Windows run
  list, sweep times and rates are in `plan/26-cache-aware-gpu-sizing.md`, "S1,
  as built", until the plan closes.
- **No forcing switch.** Measuring again means deleting the kept file
  (`vk-llc-<vendor>-<device>-<name-hash>.bin` in the infr cache directory);
  there is no `INFR_TUNE`-style switch to force a sweep.
- **Sweeps that keep nothing** (refused for memory that is not device-local, cut
  short of the fixed limits by free memory, or no knee; `Sweep::to_keep`) repeat
  in every later process. Not seen on the devices measured so far (XTX, Raphael,
  Xe1 ANV, and MX550 after `FIXED_HEAP_SHARE = 5` all show clear knees and reach
  `full = true`); an unmeasured device that never shows a knee would pay the
  sweep in every such process.
- **`infr tune check` and `infr multi` repeat the file-level warning.** The
  listing warns once for the whole listing, but `infr tune check` opens a
  backend (which warns) and then lists devices (which warns again), so a
  conflicting tuning-file row prints twice; `infr multi` prints it once plus
  once per hosted model. Process-wide once needs `check_file` lifted to the
  listing command and dropped from `enumerate_devices`; not done.
- **The warning-count fix has no test.** Nothing in the suite observes it: the
  workspace has no tracing capture (`tracing_subscriber` is only installed in
  the CLI), so a later change could reintroduce a per-device warning with every
  test still green. Stated as unverified rather than covered.

### B-LLC-DECODE-GQA-CELLS — the cache-aware decode ladder's cells owed (2026-12-02)

**Kind:** measurements owed by other machines and a slow local cell; plan 26 S2
(`plan/26-cache-aware-gpu-sizing.md`, "S2, as built";
`docs/perf/vulkan-decode.md`, "Cache-aware decode grouping").

`attn_split.decode_gqa_heads` defaults to `2` across all devices (promoted from
`auto` on 2026-12-05 after a bit-identical cross-tier win); `auto` selects the
built-in ladder `1@0;2@1;4@4` over a layer's K and V bytes against
`device.llc_bytes`, with the G=4 step at four caches (`DECODE_GQA_G4_AT_LLC`),
so testing `auto` on any device requires
`INFR_TUNE=attn_split.decode_gqa_heads=auto`. The RX 7900 XTX, RX 9060 XT RADV,
Intel Xe1 ANV, NVIDIA MX550 and the Raphael iGPU at depth 0 are measured (the
Xe1 and MX550 cells of 2026-12-10, which ship the `1@0;2@1` rows
`intel-xe-lp-anv-integrated-decode-gqa-ladder` and
`nvidia-mx550-decode-gqa-ladder`, are in `docs/perf/devices/xe1-anv.md` and
`docs/perf/devices/mx550.md`). Owed:

- **Raphael iGPU at d32768.** Not measured: one `-r 1` `auto` run did not finish
  inside 30 minutes on the Windows box. The depth-0 cells are level between 1
  and 2 (19.5 t/s for Qwen3-1.7B, 3.2–3.4 for Qwen3-8B across the run's spread),
  so the staircase's first step is right there; the deep cells are still
  unknown. Fixed G=2's d8192 profile there already shows the gain on Qwen3-8B
  (4.1 to 2.7 ms a layer; one d8192 run takes 14 minutes). A smaller model or a
  shorter `-n` would make it finish.
- **Ignored probe/bench tests record a decode attention without settling the
  figure.** `attn_decode_parity.rs` (both recorders), `attn_ktile_probe.rs`,
  `gemm_bench.rs` and `kv_q8_roundtrip.rs` call `attn_kv_split*` /
  `attn_live_prologue` without `let _ = be.llc();` first (read in the code
  2026-12-13: none of the four calls `llc()`). Where a ladder value is in force
  with no kept figure or row (`INFR_TUNE=attn_split.decode_gqa_heads=auto`, or
  the built-in `"1@0;2@1"` rows on Intel Xe1 ANV and NVIDIA MX550, which have no
  `device.llc_bytes` row), the figure is settled, and so swept, inside the open
  recording, charging the sweep to it and skewing a timing probe;
  `attn_decode_parity.rs` and `gemm_bench.rs` pin fixed integer values so they
  bypass `be.llc()` regardless. The production path settles in
  `execute`/`execute_chain` (`settle_llc_for_decode` in `adapter/exec.rs`); the
  fix is to settle before recording, as `attn_split_host`, `kv_addr_parity` and
  `attn_dsplit_probe.rs` already do.
- **`execute_chain`'s ladder-band decline is untested.** The ignored GPU test
  `a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band`
  covers the per-token `execute` re-record; the chain branch (`execute_chain`'s
  `stale_gqa` → `Ok(None)`) has no test, and the new test ran on the RX 7900 XTX
  only, not the Raphael.
- **The ladder as a shared mechanism.** `attn_nc_fa.gqa_heads` (still a fixed
  `Set(&[1, 2, 4])` default of 2, no ladder) is the named next adopter (prefill;
  the prefix length and layer dims are known before recording, and a prefill
  forward has no replay tape to re-record). Wiring it is the proof that the
  mechanism is generic, and then the decode chunk and the GEMM split-K picks can
  follow (plan 10 §3.7).

### B-RX9060XT-GQA-LADDER-OTHER-RDNA4 — the 9060 XT decode ladder is one card's (2026-12-07)

**Kind:** measurement owed by other hardware, and one unmeasured variant. The
row `radv-rx9060xt-decode-gqa-ladder` sets `attn_split.decode_gqa_heads` to
`2@0;4@4` on the RX 9060 XT under RADV (`device_id = 0x7590`) only. Measured on
that one card (Mesa 26.3.1, release `7fca4085`); its only clear win is Qwen3-8B
tg64 at d32768, +2.7% over `2` (`perf/devices/rx9060xt-radv.md`).

- **Other RDNA4 cards.** The ladder's steps are in units of `device.llc_bytes`
  (the card's 32 MiB), so the same ladder may carry to 9070-class RDNA4 under
  RADV. That is a guess: nothing but the 9060 XT was measured. Before widening
  the match (for example to `arch = "AmdRdna4"`), A/B
  `attn_split.decode_gqa_heads=2` against `2@0;4@4` on a 9070-class card, in the
  same cells: tg128 d0 and tg64 at d4096, d16384 and d32768, on Qwen3-1.7B and
  Qwen3-8B, `-r 3` with the arms alternated, under the lock, and record raw t/s
  per run.
- **A `1` step below `2` is unmeasured.** In the first run (two rounds)
  `decode_gqa_heads=1` beat `2` on Qwen3-8B tg64 at d16384 (40.63 against 39.05
  t/s, +4.1%, ranges 40.59 to 40.68 and 39.02 to 39.10) and at d4096 (53.91
  against 53.28, +1.2%), and lost 20.5% at d32768. The ladder keeps `2` through
  those depths. A ladder such as `1@x;2@y;4@4` could take the d16384 gain; its
  thresholds are not measured, and the d16384 gap is from two rounds of one run.
- **Not run:** a deep tolerance run with the ladder. The SmolLM3 d32768 run of
  `measure_gpu_tolerance` was stopped unfinished, so no figure of it is
  recorded; the depth evidence is the bit-identity of `attn_decode_g4` at
  Qwen3-8B's d32768 shape (`attn_decode_gqa_heads_are_bit_identical`).

### B-LLC-S3-S5-LEFT — plan 26 S3 has no profile to size against; S5's `fixed_grid` default is a revisit (2026-12-02)

**Kind:** plan 26 slices using `device.llc_bytes`; not started.

- **S3, the decode attention chunk sized from `llc_bytes`.** Its premise is that
  the chunk matters at depth, but the one depth finding we have says it does
  not: on the Intel Xe1 both builds run one chunk plan and the replay gap is
  elsewhere (`B-DECODE-ATTN-REPLAY-DEPTH`). No device here has shown a depth
  profile where the decode chunk is the lever, so there is nothing to size
  against and no way to measure a win on the XTX or Raphael. Revisit if a depth
  profile (an ignored probe or `INFR_PROF_OPS`) shows the chunk moving the rate
  at depth on a device we have, or if the Xe1 slow replay build at depth
  (`B-DECODE-ATTN-REPLAY-DEPTH`) is fixed and re-probed.
- **S5, GEMM split-K and tile defaults from `llc_bytes`: not supported by the
  measurement.** The figures and the owner's decision (2026-12-02) are in
  `docs/perf/vulkan-long-context.md`, "Split-K window and tile defaults". Open:
  once the current kernel work is in, re-measure `split_k.fixed_grid` 128 / 256
  / 512 on more than one model and decide; any move needs the tolerance gate.

### B-SWEEP-9060XT-IGPU-AMDWIN-OWED — the 2026-12-08 AMD Windows sweep: the 7600 iGPU's depth rows and two RX 9060 XT profiles still owed (2026-12-09)

**Kind:** owed work, parked at a wrap-up. The sweep's measured figures are on
the device pages, with the build, the commands and the load: run 3 of
`docs/perf/devices/rx9060xt-amdwin.md` (the RX 9060 XT, `Qwen3-8B` `Q6_K`) and
run 1 of `docs/perf/devices/raphael-amdwin-ddr5-5600-32gb.md` (the iGPU).
`Qwen3-30B-A3B` was left out of the sweep: it needs 18.56 GB and `C:` had about
27 GB free (orchestrator-agreed).

**Owed.**

- The iGPU depth rows for all three models. The depth run was stopped at the
  wrap-up partway through Qwen3-0.6B, after about 5 hours; the rows it finished
  are on the iGPU's page. 0.6B took over 5 hours for part of its rows, so the 8B
  32k cells may need a narrower method; plan the run before starting it.
- Two `INFR_PROF_OPS=1` profiles on the RX 9060 XT under `gatr perf`, which
  never quote t/s:
  - (a) Qwen3-8B Q6_K pp512: which GEMM kernel Q6_K prefill takes and its share
    (`B-RDNA4-Q6K-PREFILL`);
  - (b) Qwen3-0.6B pp4 at depth 32768: attention against the rest
    (`B-SHORT-TURN-DEPTH`).

### B-RDNA4-Q6K-PREFILL — Qwen3-8B Q6_K prefill on the RX 9060 XT under AMD Windows is 0.74–0.76× of llama.cpp (2026-12-09)

**Kind:** measured, not diagnosed.

**Figures** (infr / llama.cpp t/s, from run 3 of
`docs/perf/devices/rx9060xt-amdwin.md`; the 2026-12-14 sweep ran Q4_K_M only):
pp512 1365/1804 (0.76x), pp16384 976/1318 (0.74x), pp32768 783/1031 (0.76x). The
Q4_K_M models' prefill on the same card is 0.79–0.89x at those three shapes (the
2026-12-14 sweep, same page, runs 1 and 2).

No earlier backlog entry covers GPU Q6_K prefill. The related open RDNA4 entries
are `B-AMDWIN-Q4K-GEMV` (decode), `B-RADV-RDNA4-FLASH` and
`B-RDNA4-I8CM-LAYOUT`.

**First step:** profile (a) in `B-SWEEP-9060XT-IGPU-AMDWIN-OWED`, to find which
GEMM Q6_K prefill takes and its share.

### B-SHORT-TURN-DEPTH — the 2–4-row turns at 32k depth are still behind llama.cpp (2026-12-03)

**Kind:** the rows below the flash tier's floor and the remaining MoE gap are
open.

**What is open** (`docs/perf/devices/rx7900xtx-radv.md`, runs 2, 4 and 5):

- `pp4@d32k` is behind on every model: Qwen3-0.6B 0.857, 1.7B 0.905, 8B Q4_K_M
  0.600, 8B Q6_K 0.61, MoE 0.61.
- `pp2@d32k` is behind on 8B (Q4_K_M 0.883, Q6_K 0.79) and the MoE (0.65); 0.6B
  and 1.7B are ahead (1.405, 1.356).
- The MoE's cells at depth (`pp2`–`pp16` at 16k and 32k) run 0.55–0.90, `B184`'s
  gap under RADV where the experts' int8 prefill tier stays off.
- The RX 9060 XT under AMD Windows (`docs/perf/devices/rx9060xt-amdwin.md`, runs
  2 and 3): `pp2@d32k` 0.53–0.67× (0.6B 0.53, 1.7B 0.57, 8B Q4_K_M 0.57 on
  2026-12-14; 8B Q6_K 0.67 on 2026-12-08), against the XTX's 0.79–1.405×;
  `pp4@d32k` 0.31–0.43×, against the XTX's 0.600–0.905×.

**Evidence.** The 2- and 4-row cells stay on the split-K partial
(`attn_partial_bda`) because the other routes lose there: the page's 2026-12-20
`attn_mrows.min_rows` A/B (`12` default against `4`/`3`/`2`) has the batched
route at 0.847–0.869 of the default on `pp4@d32768` for 0.6B and 1.7B
(0.956–0.963 for 8B) and `min_rows=2` at 0.514–0.612 on `pp2@d32768`. The
remaining cost is the partial kernel's per-chunk time. Indirect evidence for it
is `a1381780`'s profile (2026-12-03, Qwen3-1.7B at 8 rows and 32k, before 8 rows
moved to flash): 1.5 ms per dispatch against llama.cpp's 11.7 ms for the same
prefill (0.42 ms a layer), in `docs/perf/vulkan-long-context.md`, "The split-K
partial's cost per dispatch at 32k".

**What it would take:** a kernel slice, `attn_partial.comp`'s score and P·V
loops without cooperative matrices, and K/V re-read per chunk on a span far past
the 96 MiB LLC. Profile (b) in `B-SWEEP-9060XT-IGPU-AMDWIN-OWED` (Qwen3-0.6B pp4
at depth 32768, attention against the rest) is owed and says whether
`attn_partial_bda` is the whole gap on the RX 9060 XT too.

### B-TOLERANCE-SHORT-SUFFIX-DEPTH — no tolerance row exercises an 8–23-row prefill at depth (2026-12-03)

**Kind:** coverage gap, not a defect; opened while landing the flash-tier row
floor.

`infr tune check` and the deep gate both feed prompts whose prefill is one wide
batch, so the shape the flash-tier change moves (8–23 query rows over a cache
already thousands of tokens deep) — and `14430f2a`'s 8-row `attn_partial_mrows`
admission below the flash floor — are scored by neither. `infr tune check` on
Qwen3-0.6B and -1.7B is byte-identical with `attn_flash.min_rows` at 8 and at 24
— evidence the change does not move what the rows cover, and equally evidence
that they do not cover it. Qwen3-8B Q6_K has no row at all (`infr tune check`
refuses it), so its depth cells rest on the deep gate only.

**To close:** a tolerance row measured on a suffix prefill at depth (or a
`tune check` case with one), then the row's own planted-bug run. Until then a
change to this tier is held only by its perf numbers and a unit test of the
predicate.

### B-PLAN27-S5-GQA-FOLD — Linux RADV A/B of the GQA-folded flash tile, and the sub-64 `rows * nkv` shapes (2026-12-04)

**Kind:** the fold landed on `main` (`amd-proprietary-rdna3-flash-gqa-fold`,
`radv-rdna3-flash-gqa-fold`; `docs/plan/27-attention-at-depth.md` S5,
`docs/perf/vulkan-long-context.md`, `docs/perf/devices/rx7900xtx-radv.md`).
Open:

1. A/B `attn_flash.gqa_fold` on RDNA4 Linux Mesa RADV (discrete RDNA3 RADV is
   done via `radv-rdna3-flash-gqa-fold`, +20.5% to +139.2% on pp8/pp16 at
   d16384/d32768 across Qwen3 0.6B/1.7B/8B). The RX 9060 XT run was queued and
   never ran: under `gatr perf`, Qwen3 0.6B/1.7B/8B, pp512 at d0/16k and
   pp8/pp16 at 16k/32k, off against on. B-RADV-RDNA4-FLASH-FEW-ROWS's row sets
   `gqa_fold=true` with only the few-rows perf behind that half.
2. Consider a GQA-grouped non-coopmat split-K kernel for `rows * nkv < 64` (e.g.
   `8B pp2@32k`), where the fold costs -23% on `8B pp2@32k` and -15% on
   `30B pp8@16k` and so stays on `attn_partial`; also tracked in
   `B-XE1-MX550-BEAT-LLAMA` Slice 16.

### B-TUNABLE-KERNEL-SHAPES — the XTX and Raphael cells still behind llama.cpp, the owed reruns, and `attn_flash_reg.force_br64` (2026-12-05)

**Owed (from the 2026-12-06 Windows → Linux handoff):**

1. The biggest-gap-first targets on the XTX and the Raphael iGPU. The cells at
   or below -10% against llama.cpp are in the summary tables of
   `docs/perf/devices/rx7900xtx-radv.md` and
   `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md`, each with both tools' t/s
   and the ratio, so the order, worst first, is derivable from the ratios. The
   2026-12-12 list this entry carried is in `docs/backlog.md` at `c9230ca6`.

   A near-threshold target, just outside it: the XTX's Qwen3-8B `Q6_K` context
   load, `pp16k@d0` 0.95 and `pp32k@d0` 0.91 (-9%; run 2 on
   `docs/perf/devices/rx7900xtx-radv.md`).

   The 2026-12-06 list's other targets (Raphael `Qwen3-30B-A3B` `-41%` to
   `-23%`; Raphael `Bonsai-1.7B Q2_0` `pp2@8k`/`pp8@8k`/`tg`, testing `706a435c`
   there) are not in the 2026-12-12 sweep and were not re-measured.

**Still owed from the 2026-12-12 sweep** (the 2026-12-12 raw files and commands
are in `docs/perf/devices/rx7900xtx-radv.md`'s `Runs` list, and in
`docs/perf/devices/raphael-radv-ddr5-6000-64gb.md` at `d05d32ad`):

- The Raphael iGPU runs for `Qwen3-1.7B` (`pp2`–`pp16@d0` and depth),
  `Qwen3-8B`, `Qwen3-30B-A3B`, and the remaining `Qwen3-0.6B` depth cells (the
  2026-12-17 clean-load ABBA sweep at `d05d32ad`,
  `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md` Run 1, covered `Qwen3-0.6B`
  shallow + `pp512@d16k`/`tg128@d16k` and `Qwen3-1.7B` shallow). Run the 0.6B
  deep cells at 16k only, with `-r 1`: a 32k run is reported to have timed out
  on the iGPU (that report is not in the raw files).
- The XTX `Qwen3-0.6B` `pg8192,512@d16k` cell (Run 3 in
  `docs/perf/devices/rx7900xtx-radv.md`), rerun at a 1-minute load below 1: the
  recorded run started at load 9.95.

**Moved out (2026-12-06):** `attn_decode.{dsw, wg}`, `deltanet_seq.ncol` and
`rmsnorm_add.wide` each need a new kernel build, not a shape exposure, and are
in `B-KERNEL-SHAPE-BUILDS`.

**Not exposed:**

- **`attn_flash_reg.force_br64`** — not exposed (2026-12-06): the register-O
  flash prefill (`Recorder::attention_prefill_flash_reg`, tile picked by
  `flash_reg_br`) has no production caller; only the recorder's GPU tests run
  it. A tuning parameter there would change nothing a user runs. Expose it in
  the same change that routes a production prefill to `attn_flash_reg`.

### B-EDITION-2024 — move the workspace to Rust edition 2024 (owner, 2026-12-06)

**Kind:** deferred, not queued. hrdr and hudr build on edition 2024; infr is
on 2021. For a workspace this size it is a migration (`cargo fix --edition`, the
edition's lint and behaviour changes across every crate, the GPU tests rerun),
not a one-line edit, so it is its own slice when the owner queues it.

### B-SHADER-INCREMENTAL — compile only the shaders whose inputs changed (2026-12-06)

**Kind:** deferred; issue #101 (closed 2026-12-06) asked for it, and its author
is publishing their `spv-hoard` tool as a separate crate rather than a pull
request, so we build it ourselves if we take it up.

Today `crates/infr-vulkan/build/main.rs` reruns on any change under `shaders/`
and recompiles every variant with `glslc` (in parallel across cargo's jobs, no
per-shader cache), so one shader edit, a fresh checkout or `cargo clean` pays
for the whole set. A content-addressed cache inside the build is the shape
agreed in #101, with three requirements from its review:

- a key wide enough (or the inputs stored and compared on a hit) that a
  collision cannot silently return the wrong SPIR-V;
- the include list taken from `glslc -MD`, not by scanning for `#include`;
- an unreadable input fails the build rather than hashing as a constant.

Open: where the cache lives so CI can keep it between runs.

### B-KERNEL-SHAPE-BUILDS — shapes that need a new kernel build before they can be tuned (2026-12-06)

**Kind:** performance work, behind the accuracy and perf fixes in `B-HANDOFF`;
split out of `B-TUNABLE-KERNEL-SHAPES`, where exposing a shape that has only one
build would change nothing.

- **`attn_decode.{dsw, wg}` are `fixed`, not settable** (2026-12-06): every
  `attn_decode.comp` build reduces a key's dot over the whole 32-lane subgroup
  with a plain `subgroupAdd` in a 64-thread workgroup, and that is what keeps it
  bit-identical to `attn_partial`. The `attn_partial_dsplit` probe that covered
  `DSW` 1..32 × `DWG` 64/128 is a separate, probe-only kernel. Making them
  settable means porting `-DDSW`/`-DDWG` into `attn_decode.comp` for every build
  (hd 128/256/512, SWA, GQA, dynac), giving up bit identity for `DSW < 32` (a
  clustered reduction, so tolerance rows instead) and choosing the width from
  the workgroup count (the B7 "(b)" lever); the probe found narrow widths win
  only at 512–1024 workgroups and lose at 2048.
- **`deltanet_seq.ncol` is `fixed` at 2** (2026-12-06; considered for slice 3b
  and declined there: it needs a new kernel, not a shape exposure, so it is its
  own item, not part of slice 3): only the `NCOL = 2` build exists. Making it
  settable means `deltanet_seq` builds at other `NCOL` values (the `DN_SEQ_NCOL`
  doc records 1, 4 and 8 measured slower on Ornith-35B pp512 on the RX 7900
  XTX), a host gate on `head_v % ncol`, and a bit-identity test against the
  `NCOL = 2` build (each column's math is independent of `NCOL`, so they should
  match bit for bit — not yet shown).
- **`rmsnorm_add.wide`** — not exposed (2026-12-06): `rmsnorm.comp` builds
  `-DADD` and `-DWIDE` as mutually exclusive variants, so there is no wide
  `rmsnorm_add` build to choose; the plain decode norm's wide build is already
  `rmsnorm.wide` / `rmsnorm.wide_min_dim`. Exposing it means a new `ADD + WIDE`
  build with a parity test against `rmsnorm_add`, and a measurement on the E2B
  per-layer projection tail it serves.

### B-DN-CHUNKED-SPLIT-TOL — `deltanet.prefill_mode = chunked_split` misses the Qwen3.5-0.8B tolerance row on the RX 7900 XTX (2026-12-06)

**Kind:** accuracy defect on a non-default DeltaNet prefill route; no shipped
configuration is affected.

**What was measured:** RX 7900 XTX (`Vulkan0`, AMD Windows),
`INFR_DEV=Vulkan0 INFR_TUNE=deltanet.prefill_mode=chunked_split cargo nextest run --release --locked -p infr-llama --test gpu_tolerance --run-ignored ignored-only -E "test(=gpu_seam_tolerance_qwen35)"`,
reference cache on (the default), two runs with identical figures. The
`gpu-float` and `gpu-float-static` configurations fail prompt 2 (180 tokens)
prefill: KL worst 2.358887e-5 at position 155 (mean 1.824208e-6) against the
1.8e-5 bound. The default `seq`, and the other non-default modes `chunked` and
`serial`, pass on the same device and tree.

**Pre-existing, newly reachable:** the old switch for this route
(`INFR_DN_CHUNK_SCAN`, `kernels.vulkan.dn_chunk_scan`) never reached the
tolerance harness. `infr_testkit::env_device_config` carries only the device,
the GPU masks, the tuning-resolution settings and `INFR_TUNE`, so a gate run
with the old variable set measured `seq`, and the route was never gated. Slice
3b of `B-TUNABLE-KERNEL-SHAPES` made it a tuning parameter, which `INFR_TUNE`
does carry. The route itself (`deltanet_chunked_split`: `deltanet_prep.comp`'s
coopmat D/Dq contractions, the gates pass and the chunked scan) is unchanged by
that slice.

**Next:** find the accumulation the split path does differently from the CPU
reference (the coopmat prep contractions and the chunked scan's triangular solve
are the candidates; the monolithic `chunked` kernel passes), and close it. The
bound is not widened.

### B-UMA-PROBE-LEFT — what the placement probe leaves (2026-12-01)

**Kind:** open items of plan 25's S0 probe (`uma_probe.rs`). The measurements,
the decision they support (add both parameters, every path kept, rows from this
probe) and the zero-copy requirements are in `perf/vulkan-uma-memory.md`.

- **Unexplained: the MX550's `device_local/staged_today` arm reads at 68.3 GB/s
  inside the timed rounds**, against 86.6 to 91.5 in the workgroup sweep on the
  same arm before them and 88.5 for the same buffer kind in
  `device_local/staged`. Its GEMVs match. Not investigated.
- **Unexplained: the XTX's f32 GEMV is 1.2 to 2.1 times faster on the
  `device_local/staged` arm's buffer** than on the `staged_today` and `direct`
  arms' (same kernel, bit-identical output, every round). Allocating an extra 1
  GiB of weights first changed nothing, so it is not arena-block order. The int8
  path decode takes on that card is not affected. Not investigated further.
- **Owed:** an NVIDIA integrated GPU; Intel under its Windows driver or the `xe`
  kernel driver; other RADV integrated GPUs (one Raphael measured); whether
  importing a copy-on-write mapping pins private copies of its pages, doubling
  the model's memory (not measured). The XTX drives the desktop, so its read
  spreads reached 49%.

### B-MULTI-GPU-GAPS — multi-GPU modes infr does not have yet (2026-12-02)

**Kind:** features to support later (owner, 2026-12-02: "we will need to support
those later as well"). **Blocked on:** the owner's order: multi-GPU work starts
after the single-GPU performance and correctness work is closed (owner,
2026-12-02). Each item is then its own plan.

What infr has (Vulkan only): pipeline layer split (`multi.pipeline`), tensor
parallel (`multi.tensor_parallel`), expert parallel with a replicated router and
one all-reduce per MoE layer (`multi.expert_parallel`), and `infr multi`, which
hosts several models, each on its own device, routed by model id. Transport is
dma-buf P2P with a host-RAM fallback. What the common serving stacks (vLLM,
SGLang, TensorRT-LLM; llama.cpp locally) do that infr does not, from general
knowledge as of 2026-12, not re-checked against their current releases:

- **Tensor parallel has never run end to end in a test** (B4): a two-GPU smoke
  run is owed; this box has the RX 7900 XTX and the Raphael iGPU, on one driver.
- **Data-parallel replicas of one model behind one endpoint.** `infr multi`
  routes a request by its `model` field to one entry (`AppState::multi`); no
  load balancing across several copies of the same model was found (read in
  code, not run). Wanted: N replicas on N devices, a router spreading requests
  by load, and later by KV-prefix locality (send a request where its prefix is
  already cached).
- **Prefill/decode disaggregation:** prefill on one device or pool, decode on
  another, with the KV cache moved between them over P2P.
- **All-to-all MoE dispatch:** expert parallel that sends each token only to the
  ranks owning its experts, instead of replicating attention and routing on
  every rank; scales further at the cost of dispatch traffic.
- **Context / sequence parallel:** one very long sequence's attention split
  across devices.
- **Host stalls in the all-reduce:** where a device pair lacks the external
  semaphore path, tensor parallel host-waits twice a layer
  (`AllReduceMode::P2pHostFence`, `tp_allreduce.rs`).
- **Mixed devices:** plans 25 and 26 resolve memory paths and cache sizing per
  device; each mode above must keep doing so (no figure of one card applied to
  another), and a multi-model or multi-device run is part of their gates.

### B-IGPU-STAGED-UPLOAD-CORRUPT — large staged uploads land wrong on the Raphael iGPU (2026-12-01)

**Kind:** data corruption, pre-existing, cause not proven. **Blocked on:** the
owner's choice of fix and the memory-placement probe (`umaprobe`).

On the Raphael iGPU under the AMD Windows driver, a 40 MiB `Backend::upload`
(above `DEDICATED_MIN`) comes back wrong in 19 to 20 of 40 upload-then-download
iterations, with one backend and no compute: a 2 MiB block of the source lands
64 KiB (or 1.6 MiB) further into the buffer. A second download and a GPU copy
into a readback buffer return the same bad bytes, so the stored data is wrong:
the upload, not the readback. Never seen on the RX 7900 XTX.

- **What decides it:** observed under gpu-allocator, which put `upload`'s
  `CpuToGpu` staging in its preferred type (device-local + host-visible +
  coherent): on this iGPU, memory type 2 on a 256 MiB heap. Taking the staging
  from host RAM (`GpuToCpu`, type 3) instead took it to 0 of 40, alone and with
  two backends. The pool is a heapr pool now and picks the same preferred type
  for `CpuToGpu` (`crates/infr-vulkan/src/pool.rs` module doc,
  `heapr_vulkan::memory_type_for`).
- **Ruled out, recorded:** `docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD
  Windows driver" ("Recorded 2026-12-01").
- **Exposure:** the decode-attention parity binary holds two GPU tests since the
  grouped decode landed, and fails on Raphael when they run in parallel. Weight
  loads use the staging ring, also `CpuToGpu`; no corruption was shown there,
  and the tolerance gate passes on Raphael, but that is unproven.
- **Not under RADV (2026-12-02):** on the same Raphael iGPU under RADV (Mesa
  25.3.5) the parity binary passes in parallel, 6 of 6, and the placement
  probe's 40 MiB round trip came back right 20 of 20; there RADV's device-local
  host-visible type covers the whole device-local heap rather than a 256 MiB
  window. So the corruption is tied to the AMD Windows driver's small heap,
  which supports the driver reading.
- **Options:** (a) on integrated devices take staging from system RAM (the same
  DRAM), with the 40 MiB round-trip as a test that is red today; (b) find the
  cause first: RADV on the Raphael (above) points at the driver, so a minimal
  reproduction would go to AMD. The iGPU zero-copy placement work (plan 25) may
  remove staging on integrated devices under the AMD Windows driver, where file
  mappings import; under RADV they are refused, so staging stays there.
- **The placement probe did not reproduce it:** in `uma_probe.rs` the staging
  ring in type 2 (6 fills of 512 MiB, every read checked) and the 40 MiB
  one-shot round trip (20 of 20 right) were clean on Raphael, so the trigger
  depends on state the probe does not set up.
- **Owed: the before and after heapr check on mxaddict-pc's Raphael under a
  Windows boot**, the one with the separate 256 MiB heap: the 40 MiB upload and
  download round trip, 40 iterations, every read checked, on both builds
  (`docs/plan/36-heapr.md`, S2). infr-windows-9060xt's Raphael, which has no
  such heap, read 0 bad on both builds, so its result neither clears nor blames
  heapr (`docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD Windows driver").

### B-VRAM-LIMIT-REFUSES-STREAM — spill/rung-pin follow-ups and AMD Windows Raphael rows after `INFR_VRAM_LIMIT` streaming (2026-12-02)

**Kind:** MoE and dense streaming at the default context are fixed
(`docs/config.md`, `kernels.vulkan.max_vram`;
`docs/internals/disk-streaming.md`, "3.8 Placement"); the tests that cite this
id are in `crates/infr-llama/src/seam/model/max_vram_tests/`. Open: the two
minor follow-ups below and the AMD Windows driver's Raphael rows (the streaming
fix is measured under RADV only).

- **A `StreamedLayers` retake that reaches `Spill` is priced optimistically.**
  It prices the streamed footprint, but dense placement tries its resident-spill
  rung first and its residency predicate is weaker than the fit's (it omits the
  staging, the reserve and the arena rounding), so placement can still keep the
  weights resident. The post-load re-clamp re-checks against the measured room
  and refuses before any KV buffer is allocated, so the cost is a wasted weight
  load, never a wrong session.
- **The fit's rung pin pre-empts the residency sweeps' chunk.** A session that
  placement could otherwise keep resident at a taller chunk now runs at the
  fit's rung; a shorter rung is always admissible, so this is throughput, not
  correctness. Related: a context admitted by the _resident_ fit can still end
  paged when the arena-floor rounding is the deciding byte — narrow and safe in
  the same direction, the paged footprint being smaller.

### B-MEMPATH-S1-LEFT — what plan 25 S1 leaves (2026-12-01)

**Kind:** coverage gaps and follow-ups of the host-barrier, staging-ring,
coherence and `Readback` changes (plan 25, "S1, as built").

- **The host-read dependency is not observable here.** The AMD Windows driver
  gives the right bytes without it on both GPUs here, so no test can go red on a
  missing `end_for_host`; the unit test
  `submitted_command_buffers_end_with_the_host_read_dependency` holds the rule
  in the source instead (a raw `end_command_buffer` only in the functions it
  lists). Drivers that need it are untested; RADV, NVIDIA and Intel were not
  run.
- **The tensor-parallel peer copies (`tp_sem.rs`, `tp_record_copies`) end
  without it**, allow-listed because the host reads nothing they write. If a
  peer path ever lands in a host-read buffer, move it to `end_for_host`.
- **The non-coherent paths never ran on hardware.** Every host-visible type on
  the RX 7900 XTX and the Raphael iGPU is coherent, so the refusal
  (`check_host_mappable`) and the staging fallback for a mapped device-local
  buffer (`VkBuffer::mapped_ptr`) are covered by unit tests on the flag rule
  only. Flush and invalidate were not built: refusing is the rule until a device
  that needs them is reported.
- **The CPU/Metal denoise `logits_buf` move to `Readback` (`runner/denoise.rs`,
  `DenoiseCache`) has no test.** `buffers_only_the_host_reads_are_readback`
  covers the verify, decode-tap and prefill moves, not the diffusion denoise
  path.
- **Kept `Staging` on purpose:** recorded in `docs/perf/vulkan-uma-memory.md`,
  "Paging and budgets, per arm". Moving the router ids would put GPU reads on
  the pager's hot path into host memory; that needs a measurement first.
- **Every recorder opened while ring copies are in flight waits for them.** A
  load that records compute between staged uploads pays a fence wait at each
  such recorder, not once per load. How often that happens, and what it costs
  the load, was not measured.
- **Unmeasured:** RADV on either card, NVIDIA and Intel; decode on the
  host-tier, KV-overflow and dense-streaming paths was covered by the paging
  gate's tests, not by a timed run.

### B-ERNIE-MOE-FLOAT-BITS — ERNIE-21B's shipped decode differs from its forced-float run on the XTX (2026-12-02)

**Kind:** failing GPU test, pre-existing, not investigated.
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the RX
7900 XTX (AMD Windows driver, `INFR_TOL_REFCACHE=on`) with "ernie-21b-moe:
mmv_mw.moe_float (shipped on) changed the logits bits": the two runs build the
same kernels, and their logits differ. On `main` at `93f4ce23` it failed 6 of 6
runs; with plan 25 S1 applied it failed 2 of 3 and passed 1. Qwen3-0.6B passes
its half of the test.

- **Hypothesis, not shown:** run-to-run nondeterminism in that model's MoE
  decode (the one S1 pass says the two runs can match).
- **Alternatives:** a deterministic difference between the shipped and forced
  configurations that the kernel-name comparison cannot see (a tuning parameter
  or dispatch shape that changes no kernel name), which 6 of 6 failures on
  `main` fit better; or state one run leaves for the next in the same process (a
  cache, a pooled buffer's contents).
- **Next step:** run the ERNIE decode twice with the same configuration and diff
  the logits. Identical runs point at the configuration; differing ones at the
  op that is not deterministic.

### B-DECODE-GQA-LEFT — what the grouped decode attention leaves (2026-12-01)

**Kind:** follow-ups and coverage gaps of `attn_split.decode_gqa_heads` (the
`-DGQA_G` builds of `attn_decode.comp`; `docs/perf/vulkan-decode.md`, "Decode
attention with GQA groups").

- **Unmeasured devices:** the RX 9060 XT under the AMD Windows driver, RADV on
  the Raphael (`attn_split.decode_gqa_heads` is not timed in
  `docs/perf/devices/raphael-radv-ddr5-5600-32gb.md`, which times
  `attn_nc_fa.gqa_heads` only), other NVIDIA and Intel parts, and Apple. The
  measured devices' figures are in `docs/perf/vulkan-decode.md`, "Decode
  attention with GQA groups"; the `auto` ladder's cells are
  `B-LLC-DECODE-GQA-CELLS`.
- **G=4 against G=2 on more hardware.** G=4 is behind G=2 on the RX 7900 XTX,
  the Raphael iGPU under the AMD Windows driver, Intel Xe1 under ANV and the
  NVIDIA MX550 (Bonsai-4B, the only 4:1 model run there;
  `docs/perf/vulkan-decode.md`, "Decode attention with GQA groups";
  `docs/perf/devices/xe1-anv.md` and `docs/perf/devices/mx550.md`,
  "`attn_split.decode_gqa_heads` A/B"), but ahead on the RX 9060 XT under RADV
  at d32768 (+28.8% against +25.5% over G=1, Qwen3-8B). Kept under keep-kernels:
  a device with more registers per lane or a larger group ratio may differ.
- **Not covered by the grouped builds:** head dims 256 and 512 and
  sliding-window layers (gemma's global layers are hd 256 with GQA), the planar
  Q8 and mainline-quant KV caches, and the bound-SSBO dispatch. Each takes 1.
- **Bit identity on Raphael holds only run serially under the AMD Windows
  driver.** In parallel there the parity tests fail on random shapes, one-head
  legs included, because the parity binary now holds two GPU tests: see
  B-IGPU-STAGED-UPLOAD-CORRUPT, which is not a decode-attention defect. The
  passing runs are in `docs/perf/vulkan-decode.md`, "RX 9060 XT under RADV".
- **No hd-128 model without GQA is cached here**, so "a model without GQA is not
  slower" rests on the narrowing (such a layer takes the unchanged one-head
  build) and on G=1 matching the base build within the spread on the XTX.

### B-GPU-MATH-LEFT — what the native-math decision leaves open (2026-12-08)

**Kind:** open questions after the custom GPU math library was removed for the
hardware built-ins (owner, 2026-12-08; the tolerance gate and the quantizer and
RoPE bit-exact tests passed on the native version, and so did NVFP4's `ldexp`
decode parity tests on every device and driver we have; see
`docs/internals/math.md`, "On the GPU").

- **Loose operations never covered:** `dot` and `mix` (a driver may order and
  contract their multiplies and adds), and the f16 conversions (`packHalf2x16`,
  `unpackHalf2x16`, `float16_t` casts: the rounding direction is the driver's
  unless the module declares it; `spirv::with_rte_f16` declares round to nearest
  even only on devices seen to truncate). No shader declares float controls
  (`DenormPreserve`, `SignedZeroInfNanPreserve`, `RoundingModeRTE` for f32), and
  arithmetic outside `precise` may be contracted into an fma.
- **Metal is separate.** Its shaders keep built-ins (B-METAL-ROPE-BUILTINS).

### B-METAL-PRECISION — Metal records no precision (2026-12-06)

**Kind:** deferred work (plan 23 S2; the owner deferred it on 2026-12-06).
**Blocked on:** a Mac to run it on.

The Vulkan backend files every dispatch's precision in the precision report
(`docs/testing/gpu-tolerance.md`, "The precision report"); `infr-metal` records
nothing, and a Metal run's `ForcedLogits::precision` is `None`. Plan 23's S3
(the emulated reference) and S7 (the shadow gate) treat a run with no report as
one with no emulation and keep today's `TABLE` / `DEEP_TABLE` rows for it.

Porting it takes `Backend::op_phase` on the Metal backend, an op opened per
graph op with its index where `infr-metal/src/exec.rs` walks the graph, and a
`Precision` or `Rounds` mark where `exec.rs` and `exec/` pick each kernel, with
the same buffer check. What the Metal kernels compute in, read from the shaders
on 2026-12-06 and not run: the quantized `linear_*` GEMVs in f32 over exactly
decoded weights; the half-fragment GEMM (`HGEMM_KERNEL` in `linear.metal`, fed
by `cast_f32_f16`) with f16 activations, f16-staged weights and f32
accumulation; `attnflash_f16kv` over an f16 Q, K and V with f32 accumulation. No
int8-activation kernel was found.

### B-PRECISION-S2-GAPS — what plan 23 S2's checks leave unchecked (2026-12-06)

**Kind:** coverage gaps, recorded so plan 23 S5 picks them up.

- **The buffer check sees only the roundings a reader must name**
  (`Precision::accepts`, `Precision::needs`): int8 codes and their quantizer,
  FP8 activations and weights, f16-cast activations, f16 probabilities, a
  dequantized KV scratch. Nothing checks a kernel's declared Q rounding (an
  attention dispatch binds Q, K and V, and the log cannot tell which binding is
  Q), its `Weight` staging, its accumulator, or what it rounds inside itself (S
  and P in a flash kernel). S5's kernel → descriptor table and per-kernel
  near-ulp tests are what can.
- **Buffers match by handle and bound offset.** A reader that binds a writer's
  buffer at another offset would read as having no producer; none did on the
  runs below. An entry is dropped when its buffer is freed, the host uploads or
  fills it, or a buffer copy (`copy_buffer`, `copy_kv_prefix`) writes it; a copy
  drops the entry rather than carrying the source's rounding over, so a reader
  of a copied buffer reads as having no producer. `upload_staged_ring` forgets
  nothing itself: `upload` forgets before calling it, and its only other caller
  is the `uma_probe` test.
- **An f16 rounding inside an attention kernel is checked from source, not at
  run time.** `every_f16_rounding_kv_read_is_declared` (`infr-vulkan`
  `precision` tests) finds the shaders that round a decoded KV cache to f16
  (`mlround(`, or `-DDEQUANT` with an f16 store) and requires every
  `self.math(..)` mark in the recorder methods building them to take K and V
  from `kv_inline` (a call, or a name whose only appearance besides the marks is
  one line binding it to a `kv_inline` call outright,
  `let <name> = om::kv_inline(..`: any other line naming it, a read included,
  refuses it) or `KvRead::F16Inline`; a mark rustfmt splits over lines is
  refused. It is a text scan: it catches an honest mistake in idiomatic code (a
  wrong constant, a wrong `KvRead`, a rebinding), not code written to get past
  it; a method that calls `kv_inline` with `None` for a dequant build, for one,
  passes it. Cross-checking each dispatch's declared KV read against the kernel
  actually bound, at run time, is plan 23 S5's job.
- **The per-forward emulation has run on the RX 7900 XTX, the Raphael iGPU and,
  for Qwen3-0.6B, the RX 9060 XT (all Mesa RADV) only.** How it works:
  `docs/testing/gpu-tolerance.md`, "The precision report". Owed on RDNA4 RADV
  (RX 9060 XT): `qwen3-1.7b`, `ernie`, `lfm3-q4`, `qwen35-0.8b` and `bonsai2`
  (`Q2_0`, `PQ2_0` and `PTQ1_0`), and an `exl3` run as a check of the emulation,
  with no RDNA4 RADV tail-conflict entry to prune. Owed on every other device
  class's machine: a gate run that scores the cells its
  `*-gpu-ub32-tail-conflict*` and `*-gpu-float-ub32-tail-conflict*` entries
  excuse (all `NotEmulated` "conflicted op") and prunes the entries it reports
  stale, unless a count mismatch or a conflict within one forward shows up
  instead. `gpu_emulated_reference` (Qwen3-0.6B) checks that the ub32 report has
  no conflict and keeps prefill ops by forward, that its emulated run completes,
  and that flipping a Linear's activations in the last chunk's entry alone moves
  the emulated output. A decode op whose recordings differ (a replay re-recorded
  at another ladder band) is emulated in each replayed forward from the last
  recorded forward before it; no GPU run has exercised that.
  - **Coverage gap:** the Qwen3 tail-conflict entries are kept per device class,
    so these coopmat runs get none: a run with no driver id, a driver other than
    RADV, AMD Windows, AMDVLK, NVIDIA, NVK, ANV and Intel Windows (MoltenVK,
    Turnip, Qualcomm, ARM, Samsung, Venus, Dozen), and RADV on any arch but
    RDNA4, which includes an RDNA4 card on a Mesa without `VK_EXT_shader_float8`
    (bucketed `AmdRdna3`). Where those cells still conflict, the default
    `GateMode::TableWithShadow` logs an advisory `UNEXPECTED` line;
    `GateMode::Emulated` (taken under opt-in YaRN) fails the verdict.
    `the_qwen3_tail_conflict_entries_cover_their_classes` pins the gap.
- **What ran with the checks**, all on the RX 7900 XTX (AMD Windows driver): the
  three precision gate tests (Qwen3-0.6B shipped and Float, gemma-3-1b Float,
  FloatNoCoopmat and `gemv.kq_fma`), `measure_precision` over every
  configuration the gate runs on Qwen3-0.6B and gemma-3-1b (KvQ8 included), and
  the synthetic routed-expert FFN on the batched int8 path (outlier quantizer on
  and off) and the small-m path; no dispatch was inconsistent. After the review
  fixes: the dequant-in-flash prefill with a Q4_0 K and V (`attn_flash.dequant`
  on, a probe over the precision runs on Qwen3-0.6B) built
  `attn_flash_warp_deq_q4_0_bm32` and declared it `F16Inline`, with no dispatch
  inconsistent; `infr tune check --json` with that KV and tuning showed no
  inconsistent dispatch in any configuration. **Not run:** the Raphael iGPU, the
  paged expert path (`execute_paged_moe`, whose parts are set but never
  exercised with the log on), the FP8 and bf16 cooperative-matrix GEMMs, the
  attention paths over the mainline and turbo KV formats, MLA, and a real
  routed-expert model (none is in the gate's model list).

### B-COOPMAT-NEG-ZERO-PRODUCT — a negative activation times a zero weight lands one f32 step toward −∞ on the XTX (2026-12-13)

**Tag:** accuracy · vulkan

The next steps `9ca40627`'s `probe_wmma` left (weights of −0, emulating it in
the CPU reference, the Bonsai first-row gap) were not done. The probe's findings
are in `docs/testing/gpu-tolerance.md`, "The RX 7900 XTX's negative-times-zero
product on the AMD Windows driver".

Plan 23 S5d2 later fitted the same unit's accumulate bit for bit on RADV (Mesa
26.3.1) (`coopmat_rdna3_step` in
`crates/infr-core/src/emulate/order/coopmat.rs`): a negative addend enters one
quantum toward −∞ of the pair's alignment exponent, so the zero-weight case is
one instance of it, emulated per kernel (`Order::CoopmatRdna3`). See
`docs/testing/gpu-tolerance.md`, "The RDNA3 cooperative-matrix accumulate".
Whether the two drivers share the rule is untested. Open: the whole-model
emulation (`CpuBackend::reference_emulating`) does not model it, and plan 38 S2
decides with plan 23 whether it should.

### B-EMULATION-S3B-GAPS — what plan 23 S3b's emulated reference leaves (2026-12-06)

**Kind:** deferred work and coverage gaps of plan 23 S3b (`infr_cpu::emulation`,
`CpuBackend::reference_emulating`, `SeamModel::forced_logits_emulated`).

- **Refused, not emulated.** `Emulation::from_report` refuses FP8 activations
  and weights (`Act::Fp8`, `Weight::Fp8`: no host E4M3 rounding yet), and a
  weight rounding declared on a routed-expert FFN's parts or a lone router
  (`MoeFfn`, `MoeRoute` with `Weight::F16` / `Bf16` not exact): the expert and
  router decode (`moe::expert_gemm_range`, `moe::router_logits`) has no hook for
  it. Each is refused loudly if one occurs.
- **The `ub32` tail-chunk entries.** The `*-tail-conflict-*` entries in
  `crates/infr-llama/src/tolerance/known_defects/defects.rs` cite this id for
  the device classes and models whose gate has not re-run since the per-forward
  emulation (`1f858fd2`, 2026-12-20). Each such run scores those cells and
  prunes the entries it reports stale. The owed runs are in
  `B-PRECISION-S2-GAPS` (its per-forward emulation bullet), and the exl3 prune
  steps are in `B-HANDOFF` and the others' in the doc comment of
  `the_qwen3_tail_conflict_entries_cover_their_classes`.
- **Attention gaps (S3c2).** `infr_cpu::attn_emu` emulates attention;
  `docs/testing/gpu-tolerance.md`, "The emulated reference", its "**Attention**
  (plan 23 S3c2, `infr_cpu::attn_emu`)" paragraph and "Attention over a whole
  model", say how and what the whole-model runs show. Left open:
  - **Refused at run time, not emulated, and not in that doc:** one cache
    serving as K and V that the table rounds two ways
    (`infr-cpu/src/exec/attention.rs`, "one cache serves as K and V"). No kernel
    declares it today; it refuses loudly if one does.
  - **The scratch is read from `Rounds::F16` under the attention op.** The
    emulation treats any `Rounds::F16` or `Rounds::KvDequantF16` filed under an
    attention op as the K/V scratch, so a future cast of Q inside an attention
    op would be misread as a K/V rounding; nothing does it today (by reading the
    adapter's `store_f16` callers, not by a test).
  - **Per op, on a real run's inputs, not measured.** S5f holds the kernels it
    covers (`B-S5F-LEFT` lists the rest) to an f64 reference of the same
    descriptor on synthetic inputs
    (`crates/infr-vulkan/src/kernel_precision/attention/reference.rs`); the
    emulation itself is held to no GPU op's output.
  - **Not run:** the Raphael iGPU (`Vulkan1`) and any other device for the
    whole-model attention figures, the `attn_nc_fa` path (declared f32, no block
    width: its tiles are not emulated), split-K decode attention, a quantized KV
    cache, and a model with sliding-window layers under flash (gemma-3 ran the
    three-pass path; windowed layers took its window arm). The CPU model-level
    tests use the synthetic llama, whose head size of 64 makes the score scale a
    power of two, so `q_scaled` is flipped only by `infr_cpu::attn_emu`'s unit
    tests.
- **Stored-sum min term (S3c1): what is not run.** Held to the GPU with the
  plain quantizer by `int8_min_sum_parity` for Q4_K, Q5_K, Q4_1, Q5_1 and Q2_K:
  on the RX 7900 XTX under the AMD Windows driver (2026-12-07) for
  `native_mmv_mrow_*` and `native_gemm_i8cm_*` (not Q5_1 on the GEMM: its 64-row
  prefill took an f16 one), and at `45e1b02c` (2026-12-23, RADV) on the RX 9060
  XT (Mesa 26.3.1) for `native_mmv_mrow_*_m4` at m=1, no int8 GEMM there, and on
  a Raphael iGPU (Mesa 26.3.1) for `native_mmv_mrow_*_o4_m4*` at m=1 and
  `native_gemm_mmq_*` at m=64. Under Mesa 26.3.2 it compared the same kernels on
  another Raphael iGPU, and on an RX 7900 XTX `native_mmv_mrow_*_m4` at m=1, no
  int8 GEMM there. Plan 23 S5e's Q4_K cases also hold `native_mmv_mrow_*`,
  `native_gemm_i8cm_*`, `native_gemm_mmq_q4k_streamed` and
  `native_gemm_dp4a_q4k` (XTX and Raphael iGPU). Not run: the outlier and
  two-code quantizers' `hres` / `slo` terms in `Quantized::min_sum` (CPU known
  answers only), the fused-quant GEMV, `native_mmv`, `native_mmv_mw`,
  `native_gemm_mmq_wide`, the expert MMQ and id GEMVs, and a real routed-expert
  model (the MoE arm's correction is covered by the CPU unit test on a Q4_1
  synthetic FFN, paged expert banks not at all). Nothing catches a wrong
  `MinSum` declaration on the kernels that are not held per kernel.
- **What dominates the whole-model distance is not established.** The min term
  does not show over a whole model (`docs/testing/gpu-tolerance.md`, "The
  emulated reference", has the figures), although per op it cuts the distance
  eightfold. Measuring it per op along a real run (each op's GPU output against
  the emulation on the GPU's own inputs) would say.
- **What plan 23 S4 leaves (2026-12-08).** The CPU proving ground
  (`cpu_emulation.rs`, `docs/internals/cpu-activations.md`) asserts the
  whole-model distance on Q4_K and Q6_K only; the other formats flip a quantizer
  code that the synthetic model amplifies (same doc). Open: a tamer synthetic
  model (smaller logits) so every format can be asserted. The planted bugs are
  quantizers the reference mode ran, proxies, not edits to production: no fault
  hook in `infr-cpu` reaches an integration test, so a rounding-mode or
  f16-scale bug (which `ActSim` cannot express) and the outlier split are not
  planted; the synthetic model has no row the split fires on (a split-off
  quantizer is bit-identical to production's there), so the split is held by
  `infr_cpu::linear_tap`'s unit test alone. The stand-in for the table's bound
  uses four prompts of this one model, not a row built from device measurements.
  Everything else is the CPU's reference path, so attention, KV and MoE are held
  to the f32 reference in this test, not to an emulation of production (the MoE
  banks take the quantizer through the same table; no MoE case runs).
- **Forced routing: if a backend ever skips the router.** The refusal stands
  (`docs/testing/gpu-tolerance.md`, "The precision report", "Forced routing:
  refused"); if a backend ever skips the router on a forced selection, decide
  then whether that router is f32 or the op has no router part. No real
  routed-expert model has been emulated on a GPU run that the doc records (the
  shadow sweeps ran `synthetic-moe`; the CI tests use the synthetic MoE through
  uniform tables and a one-op graph).
- **A candidate quantizer now reaches the experts.** `cpu_act_quant`'s simulated
  schemes (`ActEmu::Candidate`) round a routed-expert FFN's router and expert
  inputs too, which `linear_tap::simulate` never did, so its Qwen3-30B-A3B
  figures will move. Not rerun.
- **Coverage.** CI (`tests/cpu_emulation.rs`) covers dense Linears on a Q8_0
  synthetic llama, the three `MoeFfn` parts on the f32 synthetic MoE, and a Q4_0
  KV store's source, all through uniform tables (`Emulation::uniform`,
  `uniform_by_part`), which answer every op and so bypass `check_graph` and the
  per-op keys. A table from a report is exercised in CI only by `infr-cpu`'s
  `emulation` unit tests, on a one-op `MoeFfn` graph (a missing part, a skipped
  weight rounding), and on a real model only by the ignored
  `gpu_emulated_reference`, which looks up every op of both phases but shows
  only a decode op's flip moving the output. A lone `MoeRoute` (`Part::Whole`)
  and bf16 activations were not exercised. The precision log's refiling of an
  absorbed `WriteKv` was run on a GPU only for `QkNormRope` (Qwen3); the
  `Op::Rope` path llama-style models take was not. The GPU checks
  (`gpu_emulated_reference`, `quant_kv_parity`) ran on the RX 7900 XTX (AMD
  Windows driver) only: Qwen3-0.6B Q4_K_M on the shipped configuration (int8
  Linears, fused gate/up and QKV) and `gpu-ub32`'s refusal; turbo KV stores were
  not held to their host quantizer.

### B-ACCURACY-HACKS-AFTER-PLAN-23 — remove the old accuracy workarounds once each kernel has its own bound (2026-12-09)

Before plan 23, kernels were judged against a pure f32 reference, and several
picked up workarounds to pull their output toward it: work computed twice or in
higher precision, compensated (Kahan) sums, forced f32 or f64 accumulators,
duplicated reductions, pre-scaling, and routing that sends a shape, format or
device to a slower kernel because the fast one failed a tolerance row (for
example `exl3.prefill_coopmat`, off by default since `18d0cdb9`). The owner
expects they cost performance, and plan 23's per-kernel bounds (each kernel held
to a CPU emulation of its own declared precision) are the better judge of
whether any is needed.

**Owner's direction (2026-12-09): removal is the default.** For each workaround:
remove it when its kernel passes its own plan 23 bound without it (the
per-kernel case in `kernel_precision`, or the S7 whole-model shadow gate for
what no case reaches), and show the speed with an A/B under `gatr perf` at
shallow and deep cells. Keep one only where the kernel fails its own bound
without it, and record why there. A kernel whose output really is narrower than
its row declares is reclassified in `precision_table/table.rs`, not given a
wider bound.

The "own bound" rule judges arithmetic workarounds (a compensated sum, a forced
accumulator, a duplicated reduction), not ones that change a declared data type
(an outlier quantizer for the plain one, f32 activations for int8 or f16). A
kernel's own bound is taken over the operands as its descriptor rounds them, so
it excludes exactly the error such a workaround removes, and S7 cannot judge it
either: plan 23's design item 4 has a downgrade arrive with its own emulation.
Those need the f32-anchored offset within a data-type budget (S6), or today's
tolerance row on the model that motivated them, and an A/B.

Plan 23 S10 carries this work. Each workaround is judged as soon as the
sub-slice covering its kernel lands, rather than all after S9. The inventory (a
read-only sweep of the shaders, `families.rs`, `table.toml` and the history,
2026-12-09; the tolerance TABLE was not read row by row):

| Workaround                                                                                                                 | What it does                                                                                                        | Added for                                                                              | Speed cost known                                                                                                                         | Judged by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exl3.prefill_coopmat` off                                                                                                 | EXL3 prefill avoids the f16-operand coopmat GEMM                                                                    | `18d0cdb9`: XTX first-token outlier past Qwen3's row                                   | `docs/kernel-tuning.md`, the `exl3.prefill_coopmat` paragraph: the fma route costs 0.72x of coopmat at pp512, 0.88x at d16384 on the XTX | S5h: **not decidable by S5** (a data-type change: f16 activations for f32). Both legs pass their own bounds (coopmat at most 0.0196 of it on the XTX), but that bound cannot see the activations' f16 rounding. The measured offsets are in `docs/testing/gpu-tolerance.md`, "MoE, EXL3 and recurrent per-kernel cases (plan 23 S5h)", `exl3.prefill_coopmat`. Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3 EXL3 at position 0 on the XTX, and an A/B |
| `quant_q8.experts_hi` on everywhere (`quant_q8.comp -DHI`)                                                                 | Routed experts carry each block's largest activation exactly, a second remainder term (double computing)            | `a3e93df4`: Qwen3-30B-A3B first-row KL                                                 | prefill cost owed a re-measure; made ERNIE-21B's iGPU rows worse                                                                         | S5h: **not decidable by S5** (a data-type change: the outlier quantizer for the plain one). Both builds pass their own bounds. The measured offsets are in `docs/testing/gpu-tolerance.md`, "MoE, EXL3 and recurrent per-kernel cases (plan 23 S5h)", `quant_q8.experts_hi`. The measured offsets argue for keeping it. Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3-30B-A3B's first rows, and an A/B                                                 |
| `mmv_mw.moe_float` on everywhere                                                                                           | On MoE graphs, one-row Linears use f32 GEMVs, not int8                                                              | `a3e93df4`, router accuracy                                                            | ERNIE-21B decode, most on iGPUs; no figure                                                                                               | S5h: **not decidable by S5** (a data-type change: int8 activations for f32). The measured offsets are in `docs/testing/gpu-tolerance.md`, "MoE, EXL3 and recurrent per-kernel cases (plan 23 S5h)", `mmv_mw.moe_float`. The f32 GEMV has no case (`B-S5D-LEFT`). Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's rows on the models `a3e93df4` made it for (router accuracy), and an A/B; the router itself was decided in S5i (exempt by declaration when f32/f32)   |
| `gemm.mmq_lo` (Xe1 row), `quant_lo.glsl`, `-DACT_LO`                                                                       | Two int8 codes per activation (residual code) plus an exact block-sum correction; reads each weight twice per token | `d0c9ab18` (after `fe3555b5`): gemma-3 int8 rows on Xe1                                | `slo` about 2.6% of iGPU pp512; 138.87 to 135.22 t/s on the 7600 iGPU                                                                    | S5e: likely a declared "two-code int8" class rather than removal                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `rope_angle.glsl` double-float angle (`rope_two_prod`, Dekker split, Cody-Waite sincos), `precise float ang` in `mla.comp` | GPU rope angle equals the CPU's bit for bit                                                                         | `8e0a650a` (ANV pow/sin/cos slack at position 131070), `f9e1a0d3`                      | about 2% Intel iGPU prefill                                                                                                              | S5g: **keep** `rope_sincos`; the rope's `exact_div` a candidate pending S7 and an A/B (below)                                                                                                                                                                                                                                                                                                                                                                                                           |
| `exact_div.glsl`, `f16_ceil`/`f16_read_ceil` in the quantizers                                                             | Correctly rounded scale and reciprocal so int8 and KV codes equal the host's                                        | `f9e1a0d3`: native `/` failed gemma-3 int8 decode on the 7600 iGPU (AMD Windows)       | small, not recorded                                                                                                                      | S5g: the rope's use a candidate pending S7 and an A/B (below); the quantizers' use needs S5e's non-fixed-point case                                                                                                                                                                                                                                                                                                                                                                                     |
| `precise` and explicit `fma()` in `native_gemv_kq_warp`, `native_gemv_kq_fma` and their mrow builds                        | Stop reassociation and contraction                                                                                  | reason not confirmed                                                                   | not recorded                                                                                                                             | S5d                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Xe1 `gemv.kq_fma` row; leftover int8-off and per-format `mmv_mw.decode_int8@<format>` rows                                 | Route decode off int8                                                                                               | Xe1 from `fe3555b5`'s int8 failure; others mostly speed (the MX550 row is a speed win) | per row                                                                                                                                  | S5e: audit each row's `evidence`                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

**The rope verdict (plan 23 S5g, 2026-12-09): keep `rope_sincos`; the rope's
`exact_div` is a candidate for removal, pending S7 and an A/B.**

The measurement and why `rope_sincos` stays: recorded in
`docs/internals/math.md`, "The rope on the built-ins, measured".

- **The rope's `exact_div` is kept today for bit-equality of the angle with the
  CPU's, not because a spec bound fails without it.** A native `/` lands within
  its spec bound in every range (0.333 of 3 ulp: one ulp off the CPU's angle,
  every time), so under S10's rule it is a candidate. What removing it would
  take: the rope family's reference would take the angle within 3 ulp rather
  than as the CPU's bits, an allowance that reaches 0.75 absolute on the sine
  and cosine at `2^24` (the measured 0.249 is inside it), so the per-kernel
  bound alone says little there; whether the models stay within the tolerance
  rows is S7's whole-model run, and whether it is worth anything is an A/B of
  its speed, which was never recorded. Both are owed before it goes.
- The same arithmetic in `mla.comp` was not run (`B-S5G-LEFT`).

Not accuracy workarounds, so nothing to judge: `safe_tanh.glsl` (a driver NaN
bug), the standard two-pass softmax, layernorm and quantizer reductions,
`mla.comp`'s scalar tier and Metal's fast-math off (S5g may still look at it).
No `double` appears in any Vulkan shader. Not yet swept: the tolerance TABLE row
by row, `attn_nc_fa`'s and the flash kernels' f32-versus-f16 choices, and why
the GEMVs' `precise` was added.

### B-XTX-COOPMAT-ACCUM-NOISE — the RX 7900 XTX's coopmat GEMMs accumulate 4 to 12 times noisier than f32 (2026-12-09)

The RMS table behind the heading's "4 to 12 times" and the fit are in
`docs/testing/gpu-tolerance.md`, "The RDNA3 cooperative-matrix accumulate".

**Still untested**, which is why the entry stays:

- Other devices. The model applies on every `AmdRdna3` device
  (`CoopmatUnit::of`), but has run only on the XTX under RADV: not on AMD's
  proprietary driver, not on an RDNA3 iGPU. The RX 9060 XT (RDNA4, `AmdRdna4`)
  is its own modelled unit now (`CoopmatUnit::Rdna4`, `B-RDNA4-COOPMAT-ACCUM`).
  The Raphael iGPU has no cooperative matrices, so it skips these cases. No
  non-AMD coopmat device has run them, so the "unmodelled" path has not printed
  on hardware.
- Other tiles: `native_gemm_warp_f16`, `native_gemm_ab_f16`,
  `native_gemm_warp_ab_f16`, the bf16-operand `native_gemm_warp_bf16cm` tiles
  and the staged K-quant `native_gemm_*` tiles have no case, and their
  accumulate is assumed to be the same unit's.
- Ranges: the fits used operands with exponents from −22 to 10 and the harness's
  `[1e-2, 1e2)` with 4096 and 2048 outliers; f16 overflow, an f32-subnormal
  accumulator and operands near f16's range ends were not probed
  (`coopmat_rdna3_dot` asserts its accumulator stays a normal f32 or zero).
- Whether the rule depends on the driver's lowering (RADV, Mesa 26.3.1) rather
  than the hardware alone.
- Zero products, in part. The fitted inputs held many (a `+0` operand times
  either sign, so negative-zero products too, and whole pairs of zeros), but no
  `−0` operand, so the sign rule for one is inferred. Whether a zero product's
  operand exponent (a zero read at −14) counts toward the alignment exponent is
  unknown: it would show only for a zero beside a large partner with a small
  accumulator, and no input measured so far is known to separate the two rules
  (in `exact_inputs` such a zero gives −14 + 12 + 2 = 0, under the 2 every
  nonzero product sets, and the harness's zero blocks come after the accumulator
  is already large). A pair of zero products that re-rounded the accumulator
  would land on the same value as leaving it alone, so the measurement cannot
  say which the unit does (`coopmat_rdna3_step`'s doc).

### B-S5D-LEFT — what plan 23 S5d leaves (2026-12-09)

- The dequantizing GEMVs have no per-kernel case yet (`kq_fma_gemv.rs` remains),
  and the GEMM's route tests in `adapter/adapter_tests/gemm_dispatch.rs`
  (`KQ_FMA_BOUND`) stay as they are. The fp32 K-quant prefill GEMM
  (`native_gemm_kq_`) and `splitk_reduce` are now covered by
  `kernel_precision::kq_fma_gemm_matches_its_emulation` (plan 23 S10,
  2026-12-11), retiring `nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
  `nc_kq_fma_splitk_is_as_accurate_as_the_gemv`.

  The retired `nc_kq_fma_*` tests were also the only comparison of the tile
  against the per-row GEMV; the S5d case holds the tile to its own emulation
  (`Order::SequentialFma`), so the accuracy evidence for the removal is the S7
  shadow runs, not this case.

- Float GEMV variants no case reaches: `native_gemv_f16_anyk_res`,
  `native_gemv_f16_anyk_noext`, `native_gemv_f32`, `native_gemv_f32_mrow8`; and
  `native_gemm_ab_f32`, `native_gemm_ab_f16` and `native_gemm_warp_ab_f16`,
  which no recorder dispatch declares (`B-PRECISION-UNDECLARED`).
- A case checks that exactly one dispatch carrying math has the expected stem,
  but not that the output buffer it reads came from that dispatch; a
  `prec: None` dispatch (a split-K reduce) is not tied to the output.
- The `Dot8` order model (`DOT8_CHUNK_ORDER`, `adjacent_tree`) is RADV Mesa
  26.3.1's measured order; `measure_reduction_orders` matches it bit for bit on
  the XTX, the Raphael iGPU and Intel Xe1 (`Vulkan0`, Mesa ANV), and differs on
  NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02: 50/128 outputs differ at
  k=512, 42/128 at k=4096; `float_gemv` passes there at worst 0.0029 of the
  bound, RMS 1.093x floor).
- The all-zero-block case (`Σ|t| = 0`) is never produced by the cases (the zero
  blocks are 32 wide), so that path is untested.
- The cases pin `gemv.kq_fma` and the opt-in GEMV variants (`bfab1ad7`), so a
  device's own route is judged only where a case pins that route:
  `native_gemv_f32_mo` and `native_gemv_bf16_anyk` at one shape each (512 wide),
  and the `gemv.bf16_dot`, `gemv.subgroup_rotate` and `gemv.coopvec` kernels not
  at all.

### B-S5E-LEFT — what plan 23 S5e leaves (2026-12-09)

S5e's int8 cases (`kernel_precision/int8/cases.rs`) cover Q4_0, Q8_0, Q4_K and
Q6_K through the plain quantizer. The rows in `precision_table/table.rs` that
still carry a `reason` name what has no case (the `native_mmv_mrow` builds among
them that state an order are held bit for bit by
`int8_mmv_reproduces_its_order_bit_for_bit`, but not by the tolerance harness):

- Formats: the GEMV's Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K and
  Q5_K arms; `mmq`'s other formats; the dp4a GEMM's Q5_K; the int8 coopmat
  GEMM's Q2_0, Q2_K, Q3_K, Q4_1, Q5_K and IQ4 builds. Their decomposition
  mirrors stay (`kq_gemm_tests.rs`, `mmv_mrow_legacy_formats.rs`,
  `mmv_mw_parity.rs`).
- Builds: the GEMV's 16-row (`_m16`), residual (`_res`), fused-quantizer
  (`_fuseq`) and non-packed Q4_K four-output builds, the expert GEMVs
  (`native_mmv_id_*`), `native_mmv_mw_*` and `native_mmv_q*`; the 1-warp K-quant
  GEMVs on int8 activations (`exp_native_gemv_kq_warp_i8_*` and
  `exp_native_gemv_kq_warp_mrow_i8_*`, held only by
  `kq_warp_i8_gemv_and_mrow_parity`, with no emulation of their lane order);
  `mmq`'s expert (`_xp`), two-code (`_lo`), wide and bound-weight
  (`native_gemm_mmq_q4k`, `native_gemm_mmq_q6k`) builds; the dp4a `_lo` builds;
  the RDNA4 (`_gfx12`) int8 coopmat builds (a device taking them prints the
  family as skipped, and `i8cm_kq_matches_its_decomposition` keeps their
  decomposition for every format), the Q8_0 int8 coopmat kernel
  (`native_gemm_i8cm_q8_0`, `_streamed`) and its row-scale build (`_rowscale`,
  which needs a case through the row-scale quantizer).
- The fp8 path: the E4M3 coopmat GEMM (`native_gemm_f8cm_*`), its row quantizer
  (`quant_f8_row`) and the Q8_0-to-E4M3 weight repack (`repack_q8_to_f8`).
  Covering them takes an E4M3 emulation of the activations and the repacked
  weights, and an RDNA4 device (the GEMM is opt-in there, `gemm_f8cm.enabled`).
- Quantizers: `quantize_rows` refuses every descriptor but the plain 32-block
  f16 one, so the two-code (`Q8_TWO_CODE`), outlier (`Q8_OUTLIER`), row-scale
  and fused (`mmv_mw.fuse_quant`) quantizers have no case; their parity tests
  (`two_code_gemms_match_the_exact_dot`,
  `expert_gemm_hi_matches_its_decomposition`, `quant_q8_*`) keep their own
  bounds. The `quant_q8` row's case is S5h's `moe_quant` (codes and scales bit
  for bit, `sact` to its bound), and
  `quant_q8_block_sums_are_the_subgroup_adds_tree` holds its `sact` bit for bit,
  both on inputs that are not its fixed points.
- The accuracy workarounds `B-ACCURACY-HACKS-AFTER-PLAN-23` lists for S5e were
  not judged. `quant_q8.experts_hi` and `gemm.mmq_lo` need cases for the outlier
  and two-code quantizers first. `exact_div.glsl` needs a case whose activations
  are not the quantizer's fixed points. The Xe1 `gemv.kq_fma` and int8-off rows
  need the Xe1 machine.
- Devices: verified on the RX 7900 XTX (`Vulkan0`) and the Raphael iGPU
  (`Vulkan1`, both RADV Mesa 26.3.1), Intel Xe1 (`Vulkan0`, Mesa ANV; 46 cases,
  int8 coopmat skipped), and NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02; 46
  cases, int8 coopmat skipped); the int8 coopmat family ran on the XTX only.
  Owed: RDNA4. The GEMV's lane model holds for 32- or 64-wide subgroups only:
  the four-output build's 8-wide path (`part4`, when `gl_SubgroupSize < 16`) and
  the two-output build's sum of per-subgroup partials on subgroups narrower than
  32 add in other orders, which no class models.
- The int8 GEMMs' forms are unmeasured on every device
  (`measure_reduction_orders`' inputs cannot show a contraction).
- Not enumerated in `int8::candidates`: the lanes' tree (each floor of the
  tolerance harness keeps RADV's `Lanes`; `int8_order.rs` varies the tree), a
  product reassociated inside an explicit `fma` (`fma(I·s, dA, ·)` for
  `fma(I·dA, s, ·)`), and product reassociation combined with a contraction. The
  forms that are enumerated, and what each device measured, are in
  `docs/testing/gpu-tolerance.md`, "The int8 minimum term's form on each
  driver".

- The two-pass arm of `gemm.mmq_lo` (`native_gemm_mmq_q4_0` and the other
  formats without a `_lo` build, declaring `Q8_TWO_CODE`) has a tag test
  (`the_two_pass_mmq_declares_the_two_code_quantizer`) but no numeric case: the
  two-code quantizer has none (above).
- **Finding, not verified on a GPU:** the stored activation block sum `sA`
  (`sact`) is an f16, and a block whose sum is past 65504 in magnitude stores
  infinity, as `quant_q8.comp`'s own comment says (its `-DLO` notes) and the
  host quantizer `emulate::quantize` does (S5e's first measurement inputs hit
  it: two codes of 127 at a scale of 8192). The shaders that bind it (a grep for
  `sact`), for the formats with a minimum term (Q4_K, Q5_K, Q4_1 and Q5_1):
  `native_mmv_mrow`, `native_mmv_mw`, `native_mmv`, `native_mmv_id_q4_k`, the
  `mmq` builds of those formats and `native_gemm_mmq_wide`,
  `native_gemm_dp4a_kq` and `native_gemm_i8cm_kq` (through `kq_stage.glsl`).
  Q2_K's minimums take exact integer sums instead. The term is `m·sA`, so the
  output is infinite, or NaN where two infinities meet, and a zero minimum does
  not protect it: `0 · inf` is NaN. The symmetric formats' kernels take no
  minimum term and never read it, and the fused-quantizer GEMV
  (`native_mmv_mrow`'s `fuse_quant`) keeps `sa` in f32. Real activations reach
  it only with a block sum past 65504, a mean magnitude near 2047 over the 32
  elements. To confirm: a GPU case with one such block through
  `native_gemm_mmq_q4k_streamed`, with a zero and a nonzero minimum.

### B-S5F-LEFT — what plan 23 S5f leaves (2026-12-09)

S5f's attention cases (`kernel_precision/attention/cases.rs`) cover `attn_kv`,
`attn_partial` and `attn_combine` (decode), `attn_partial_mrows_c256` and
`attn_partial_mrows_c256_sg16` with `attn_combine` (`attn_mrows`),
`attn_flash_own` and `attn_flash_warp` (their `_bm32` builds where shared memory
does not hold the 64-row tile) with `attn_flash_combine` (prefill on a coopmat
device), `attn_nc_fa_hd128_g2` and `attn_nc_fa_hd256_g2`, `mla_sg` and `mla`,
and `attention` (`attn.comp`, reached only through `Recorder::attention`), all
over f16 K and V caches with no sinks, bias, soft cap or compressed segment. The
rows in `precision_table/table.rs` that name `B-S5F-LEFT` have no case:

- The three-pass attention (`attn_qk*`, `attn_softmax`, `attn_pv*`,
  `attn_pv_reduce`), which the XTX takes for head dim 256 prefill: its scores
  are f32 and its probabilities f16, and its Q is scaled first
  (`ATTN_THREE_PASS`); `roundings` refuses the scaled Q, so the reference needs
  a pre-scaled Q first.
- Other builds: the decode replay (`attn_partial_dyn`, `_dynac`,
  `attn_combine_live`, `attn_live`), the BDA, Q8, the other rows-batched
  (`_bda`, `_g2`, `_g4`, un-chunked), head-dim-general, sinks, bias and
  compressed-segment builds, `attn_decode`, the dsplit and ktile probes, the
  other `attn_nc_fa` builds, and the other flash builds (bm16 tiles, the other
  bm32 tiles, GQA fold, fused, register-O, subgroup-row, cm2, staged and BDA).
  The replay path keeps its own host mirror, `tests/attn_split_host.rs` (with
  its `host_attention`), which also covers the combine's batch-of-8 edges no
  case reaches.
- The `_bm32` flash builds get an emulation case only where the 64-row tile does
  not fit. On 64 KiB devices they have none, although the row
  `radv-rdna4-flash-bm32` forces that tile on RDNA4 under RADV (where
  `radv-rdna4-flash-sg-rows` sends the hd-128 f16 prefill to `attn_flash_sg` by
  default). The RX 9060 XT under RADV can close it, with a case that pins
  `attn_flash.force_bm32=true`.
- Formats: dequant-in-flash and the inline-decode builds over Q4 and Q5 block
  caches, the KV dequantize prepasses, the KV quantizers (`quant_kv_*`,
  `quant_turbo_*`, `store_q8*`) and the f16, bf16 and f32 KV stores.
- MLA: the YaRN frequency-factor (`mla_ff*`) and key-bias (`mla_bias*`) builds.
  Every MLA case zeroes `q_pe`, so the rope half of the scores is not exercised;
  `mla.comp`'s `precise float ang` (`B-ACCURACY-HACKS-AFTER-PLAN-23`) is S5g's
  to judge, not this slice's. `mla_ref` in `infr-llama`'s
  `seam_op_parity/mla.rs` stays: it checks the CPU backend's mask and ring
  addressing, not GPU precision.
- `lightning_*` and `compress_*`: no case, and `lightning_indexer` is still
  declared neutral (`B-PRECISION-UNDECLARED`).
- The worst-case bound is blind to P faults. The worst-case score error is loose
  by about the square root of the dot length, and the perturbation it puts on a
  weight is about twice it, more than a whole f16 step on these inputs, so every
  key gets a step's flip allowance: a P fault up to about bf16 precision (a
  dropped rounding, P rounded against another block's max) fails only the RMS
  check (the planted dropped rounding at 7.46 times its floor, the wrong tile at
  7.00 times, on the XTX). A fault that moved only a few outputs this way would
  pass. A wrong tile moves fewer P where a row's running max settles: on the
  seeded inputs the planted wrong tile reads 3.82 times its floor, against 7.00
  times on `ramp_inputs` (64 rows over 512 keys, on the XTX), so the flash
  family runs each build on the ramp too.
- `measure_reduction_orders`' attention classes use Q zero, so every score is 0
  and every P exactly 1: they check the order of the adds, not the `exp`, the
  rescale or P's rounding. They compare only rows whose key count is a power of
  two, since only there is the normalisation exact; the rows between are not
  measured.
- The floor's `exp` is the host's, correctly rounded or nearly. The RX 7900 XTX
  and the Raphael iGPU land within 1.16 times their floors, but a driver whose
  `exp` sits near the Vulkan spec's `3 + 2·|x|` ulp (Intel's, NVIDIA's) could
  read over the 2 times `RMS_MULTIPLE` allows on the paths without a P rounding
  (decode, `attn_nc_fa`, `attn.comp`, MLA) while correct. Check that before
  reading a failure on Xe-LP or the MX550 as a kernel defect: measure the
  device's `exp` against the host's on the case's arguments.
- The reference does not call the CPU `AttnEmu` (crate-private to `infr-cpu`,
  f32, with no split boundaries; `infr-vulkan` does not depend on it): it
  follows the same descriptor. Both sides assert the same hand-worked two-block
  literal (`TWO_BLOCK_ROW` in
  `the_reference_rounds_p_against_each_blocks_running_max`, and
  `a_two_block_online_row_matches_the_hand_worked_answer` in `attn_emu.rs`), so
  the two drift apart only by going red. That pins the block-max rule, not every
  field of the descriptor.
- Accuracy workarounds: none in `B-ACCURACY-HACKS-AFTER-PLAN-23`'s table is an
  attention-path workaround these cases can judge. The inventory leaves "the
  flash kernels' and `attn_nc_fa`'s f32-versus-f16 choices" not swept; a sweep
  of those now has these cases to judge each against.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.1),
  Intel Xe1 (`Vulkan0`, Mesa ANV), and NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02); the flash family and the wrong-tile fault ran on the XTX (no
  cooperative matrices on Raphael, Xe1 or MX550, printed as skipped). Both Xe1
  and MX550 ran `mla_sg` (all 5 `attn_mla` cases, 0 skipped; worst RMS 1.119x
  floor on Xe1, 1.137x on MX550). Owed: RDNA4 under RADV. The RX 9060 XT under
  AMD Windows ran the flash family and the wrong-tile fault on the `_bm32`
  builds only: its `maxComputeSharedMemorySize` is 32768 B. A device whose
  subgroup range does not include the width `mla_sg` pins
  (`kernels::mla_sg_tier`) prints the `mla_sg` cases and measurement class as
  skipped and still runs the scalar `mla` cases. The backend does not refuse
  such a device: a wave64-only one (or `kernels.vulkan.force_wave64`) runs with
  a range of 64 alone.

### B-S5G-LEFT — what plan 23 S5g leaves (2026-12-09)

The rows in `precision_table/table.rs` that name `B-S5G-LEFT` have no case, and
the cases have these gaps:

- The fused per-head norm and rope (`qk_norm_rope*`,
  `qk_norm_rope_interleaved*`), the record-once and device-address f16 rope
  (`rope_f16_dyn*`, `rope_f16_bda`, `rope_f16_ff_bda`), the scaled adds
  (`add_scaled`, `add_scaled_id`), `head_gate`, `argmax_prob`, the samplers and
  `topk_mask`, `dg_eb_sample`, the quantized `embed_gather_*` builds,
  `gather_i32`, `gather_rows`, `id_log`, `params_advance` and the `hyper_*`
  mixes (still declared neutral, `B-PRECISION-UNDECLARED`).
- The MLA rope. `mla.comp` rotates `q_pe` with the same `rope_angle.glsl`
  arithmetic as `rope.comp` (`precise float ang`, `exact_div`, `rope_sincos`,
  then `a·c − b·s`), but every S5f MLA case zeroes `q_pe`. A case needs
  `mla_inputs` with a nonzero rope half, the rotated `q_pe` in `mla_reference`
  (its sine and cosine at `ROPE_SINCOS_ABS`) and `mla_floor`, and positions past
  131072, which a causal case can reach only with a cache that deep: the
  `Canvas` mask keeps the key range fixed while the rope reads `pos`, if the
  adapter accepts a canvas MLA op there (not checked). The rope verdict below
  (`B-ACCURACY-HACKS-AFTER-PLAN-23`) applies to `mla.comp`'s copy of the
  arithmetic by reading, not by a run.
- Pure elementwise ops are held by the worst-case bound alone, at the spec's
  allowance per step, so a fault inside it passes: `exp` is allowed `3 + 2·|x|`
  ulp, so a SiLU off by a few ulp at a large gate is not seen.
- Follow-up for S5f: the softmax's row-sum check (`row_sum_score`, in
  `docs/testing/gpu-tolerance.md`, "Elementwise per-kernel cases (plan 23 S5g)")
  cancels the `exp`; the attention kernels normalise the same way (the output is
  `Σ P'·V / l'` with `l'` the GPU's own sum of its `P'`), so with a V column of
  ones that column's outputs are `Σ P' / l'` and the `exp` cancels there too. It
  cancels only where the kernel sums `l` from the same `P` it multiplies V by:
  where P is rounded to f16 for the PV product and `l` is summed from the f32
  values (or the other way round), the rounding of P stays in the column, so the
  check would measure that rounding, not the reduction. Read each kernel's `l`
  before adding it.
- S5f's attention cases are exposed to the driver's `exp`: their floors are
  computed with the host's near-exact `exp`, and their outputs pass every score
  through the GPU's. Intel Xe1 (ANV) and NVIDIA MX550 have since passed all
  non-coopmat attention cases within 1.14x floor (`B-S5F-LEFT`), though drivers
  closer to the spec limit remain worth checking with the same measurement (the
  floor with a spec-biased `exp` against `RMS_MULTIPLE` times the floor), making
  a case bound-only where it moves past it (`B-S5F-LEFT` notes the floor's
  `exp`).
- The floors' reduction order: the `dot` chains started from `ss` are not
  exercised by the 4096-wide norm case, and a wider row would. The lane and
  subgroup order is not varied. The layernorm's two sums share `rmsnorm`'s shape
  and are not measured on their own.
- Inputs keep every result normal: a device that flushes subnormals (Vulkan
  allows it) is not exercised, and no ulp allowance covers a flush.
- `ops.rs`'s older host checks (`rmsnorm_matches_host`, `rope_matches_host`,
  `rope_wider_than_a_workgroup_matches_host`, `silu_mul_matches_host`,
  `add_matches_host`, each at a fixed `1e-4` or `1e-6`) and
  `adapter/adapter_tests/host_parity.rs`'s `softmax_graph_matches_host` and
  `softmax_dyn_graph_matches_host` were not replaced: the brief named
  `layernorm_ref`, `softmax_ref` and `logits_tail.rs` only, and some of them
  hold a ragged or wider-than-a-workgroup grid that the S5g cases do not.
  Replacing each means checking that a case covers its grid first.
- `exact_div.glsl` in the quantizers was not judged (S5e's cases feed the
  quantizer its own fixed points, `B-S5E-LEFT`); `mla.comp`'s scalar tier and
  Metal's fast-math off were not looked at.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.1),
  Intel Xe1 (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02). Owed: RDNA4.

### B-S5H-LEFT — what plan 23 S5h leaves (2026-12-09)

S5h's cases are in `kernel_precision/{moe,moe_mmq,exl3,recurrent}.rs`; the
kernels they cover are listed in plan 23's S5h row. Left:

- **Group-limited routing's near-ties are not exercised.** The router's inputs
  are redrawn until no kept group's top-two sum overlaps a dropped group's and
  no group's second and third scores overlap, because the group choice is
  discrete and the check only handles near-ties in the final top-k. Holding the
  group choice to the reference across a near-tie needs the same
  either-side-passes rule applied to the group ranking.
- **No case yet:** the paged expert GEMMs (`native_gemm_mmq_*_xpg*`), the float
  expert GEMVs (`native_id_*`, the small-m arm), `native_mmv_id_q4k`,
  `add_scaled_id` (a weighted MoE expert accumulate), the bucket sort
  (`moe_bucket_*`), `moe_ep_band_remap`, `moe_sample`, `moe_shared_expert_add`,
  the two-code and row-scale quantizers (`quant_q8_lo`, `quant_q8_row*`), and
  the chunked and sequence-split DeltaNet kernels (`deltanet_chunked`,
  `deltanet_prep`, `deltanet_gates*`, `deltanet_scan`, `deltanet_norm`,
  `deltanet_seq`, `deltanet_strided`). `deltanet_prep` also declares no
  precision (`B-PRECISION-UNDECLARED`).
- **The outlier inputs are invented.** The cases and the S10 measurements plant
  single activations of 100, 1500 and 10000 (`OUTLIER`, `OUTLIER_SWEEP` in
  `kernel_precision/moe/quantizers.rs`) at random lanes. Real massive
  activations sit in a few fixed channels of a model; a dump of one
  (Qwen3-30B-A3B's first rows, a Qwen3 EXL3 layer at position 0) is owed to the
  S10 evidence, so the offsets can be read on the activations that motivated
  each workaround.
- **DeltaNet's bound is loose at depth.** The per-step bound carries each state
  element's whole error into the next token's dot products, so it grows about
  twofold a token on these inputs where the real error does not; the cases stay
  at 1 to 4 tokens. A bound that tracks the recurrence's contraction (the decay
  and the `I − βkkᵀ` update are contractions) would let longer sequences be
  held. `conv1d_silu` and `deltanet` are not RMS-judged: a conforming `exp`
  moves their RMS past `RMS_MULTIPLE` times the floor
  (`the_recurrent_rms_is_judged_only_where_a_conforming_exp_stays_under_it`).
- **S10 owed:** `exact_div.glsl` in the quantizers now has a non-fixed-point
  case (`moe_quant`, codes and scales bit for bit) but was not judged: an edited
  copy with a native `/` would say whether the codes still match. The three MoE
  and EXL3 workarounds change a declared data type, so S5 cannot decide them
  (`B-ACCURACY-HACKS-AFTER-PLAN-23` says what evidence is owed).
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV), Intel Xe1
  (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02). The
  coopmat leg of `measure_exl3_prefill_coopmat` ran on the XTX only (no
  cooperative matrices on Raphael, Xe1 or MX550). Owed: RDNA4.

### B-PRECISION-UNDECLARED — dispatches whose precision tag does not say what they compute (2026-12-09)

Found building plan 23 S5a's kernel table (`precision_table/table.rs`) and
confirmed by its reviewer against the shaders and the recorder:

- `deltanet_prep` runs an f16 `coopMatMulAdd` (`knf`, `qnf` are `float16_t`
  shared-memory mirrors), but its dispatch declares it `neutral()`, so the
  precision report sees no f16 operand in a DeltaNet phase.
- `lightning_indexer` computes `Σ w·relu(q·k)` in f32, but its dispatch calls
  `neutral()`.
- `hyper_pre`, `hyper_post` and `hyper_mix` multiply (`Σ x[h]·w[h]`), but each
  dispatch calls `neutral()`.
- `native_gemm_ab_f16`, `native_gemm_warp_ab_f16` (f16 operands) and
  `native_gemm_ab_f32` are dispatched outside the recorder (`tuning/classes.rs`,
  `matmul.rs`), so no tag declares them at all.

Each is a report defect, not a wrong result: the precision report and the
emulated reference (`Emulation::from_report`) under-describe these phases.
`deltanet_prep` is the one that matters for the emulation, since it is an f16
operand the reference does not round. Fix: declare each at its dispatch with the
descriptor its row in `precision_table/table.rs` gives; S5b's tag-against-row
check will then hold them. DeltaNet is in the gate today: the Ternary-Bonsai-2
rows in `tolerance/table.rs` are `qwen35`-architecture models. Not checked:
whether the others run in any gate row.

### B-SCAN-FMA-SCALAR-BLIND — the shader scan cannot tell an f32 kernel from data movement (2026-12-09)

Plan 23 S5b's scan (`shader_scan.rs`) reads only the matrix units (coopmat,
cooperative vectors, the bf16 dot, dp4a) from each stem's `glslc -E` output. A
kernel whose `precision_table/table.rs` row says `Fma`, `Scalar` or no unit
scans the same, so a row that calls an f32 multiply-add kernel data movement (or
the reverse) passes S5b. That matters because `unit_admits` lets an `Fma` row
allow f32 descriptors while `Scalar` and none allow nothing, and `check_tag`
accepts a `None` descriptor on all three. S5d's per-kernel harness holds the f32
rows numerically, and S5c's stored tokens see a narrow type appear; neither
checks that a "no unit" kernel really does no arithmetic. Options: classify
multiply-accumulate in the scan (a heuristic over `fma(`, `*` and `+=` in loops,
noisy), or leave it to the harness and the reviewer. Not decided.

### B-QWEN35-KQ-WARP-DECODE-MIXED — Int8 phases mix F32 and Int8 where `gemv.kq_warp` is on (2026-12-20)

On Intel Xe1 (Mesa ANV) and the NVIDIA MX550 the `gemv.kq_warp` rows put the
one-row Q4_K and Q6_K Linears on the F32 `native_gemv_kq_warp_*`, so the gate
reports mixed phases: Qwen3.5-0.8B decode, gemma-3-1b decode, and the `gpu-ub32`
prompt 1 prefill tail of Qwen3-0.6B, Qwen3-1.7B and Qwen3.5-0.8B. The
`qwen35-0.8b-*-int8-decode-mixed-*` and the Qwen
`*-gpu-ub32-int8-prefill-mixed-*` entries in
`crates/infr-llama/src/tolerance/known_defects/defects.rs` hold the observed
sets as bookkeeping, not a fix; the `gemma3-1b-*int8-decode-mixed-*` entries are
filed under `B-PLAN23-S7-FINDINGS`. The qwen entries' scopes are wider than the
rows (`B-DEVICE-SCOPE-BY-DEVICE-ID`). The int8 build of the GEMV
(`gemv.kq_warp_act = exp_int8`) clears the mix but is experimental: it fails
gemma3's accuracy and buys no speed there (`docs/kernel-tuning.md`,
`B-EXP-KQ-WARP-INT8`).

**Open:** accept the mix as known, or find another route that keeps `kq_warp`'s
speed with int8 Linears.

### B-QWEN35-MX550-Q8_0-PREFILL-MIXED — Qwen3.5-0.8B prefill mixes F32 `native_q8_0` with int8 on the MX550 (2026-12-21)

On the MX550, Qwen3.5-0.8B prefill mixes F32 `native_q8_0` with Int8/b32
`gemm_mmq` on prompts 1 and 2, for `gpu` and `gpu-ub32`, with
`gemv.kq_warp_act = f32` (the default, so this is what ships). It is log-only
under `TableWithShadow`. Only the `ub32` prefill-mixed `-mx550` entry covers
part of it; `gpu` has no entry. Evidence: `gpu_seam_tolerance_qwen35` with
`INFR_TOL_REFCACHE=on` on the office-infr machine's MX550 (`Vulkan1`, NVIDIA
proprietary), 2026-12-21, passed its table and printed for `gpu` prompt 1
`FAIL: prefill [Int8]: mixed Linear data types (F32 Int8/b32; kernels: native_q8_0=F32, native_gemm_mmq_q4k_streamed=Int8/b32, native_gemm_mmq_q5k=Int8/b32, native_gemm_mmq_q6k_streamed=Int8/b32)`,
on a pre-rename build whose kernel sources equal those of the commit that added
the `exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
comment-only edits.

Open: diagnose why the `q8_0` tensors take the F32 `native_q8_0` GEMV in
prefill, then route them int8 or add the entry.

### B-FLOAT-TILE-32-PARKED — the float prefill tile's five new formats are written, not finished (2026-12-22)

Branch `rdna4-linux/float-tile-32` (`81f8dc06`), to be rebased onto `main`;
infr-linux-9060xt finishes it. It is plan 16's S3: `native_gemm_kq_fma` builds
for `Q5_0`, `Q8_0`, `Q4_1`, `Q5_1` and `IQ4_NL`, inner widths that are a
multiple of 32 for the 32-element formats, and one change of summation order for
every format: 32-element partials added in order instead of one running sum over
`k`. `gemm.kq_fma` stays off by default.

With the parameter on, gemma-3-1b on the Raphael iGPU (RADV),
`gpu-float-nocoopmat`:

- one running sum: prompt 1 prefill KL 3.0716e-3 and decode 2.2785e-3 over the
  row's 1.8e-3, and prompt 2's first token 1.3613e-5 mean over the emulated
  bound of 1.0e-5;
- 32-element partials: 6.8732e-4 and 3.8060e-4, and every emulated verdict
  reached passes. That run was stopped in its last configuration.

At `81f8dc06` the gates of gemma-3-1b and Qwen3-0.6B ran on Raphael and the RX
9060 XT (2026-12-22, RADV): every emulated verdict passes on Raphael, and on the
RX 9060 XT gemma-3 misses one, `gpu-float-nocoopmat-ub32` prompt 2 prefill,
kl_max 1.1535e-4 at position 115 over 1.0666e-4 (Raphael 6.56e-5 there). The
kernel tests pass on both. **Left:** diagnose that miss; the rebase and the full
gate; a timed A/B of the two orders. On RADV the `q4k_t128` build goes from 128
to 192 VGPRs and from 3002 to 3065 instructions, which matters most on GCN,
where fewer waves then fit.

### B-RDNA3-RADV-SWITCH-BLOCKERS — what the new gate still refuses on the RX 7900 XTX (2026-12-22)

The tolerance gate at `d74f845f` (plan 43 M4) on the RX 7900 XTX (RADV, Mesa
26.3.2, default tuning) logs these `UNEXPECTED` shadow verdicts. Only logged
today; each fails once the card is in `SWITCHED_DEVICES` (plan 23 S9).

- **"mixed Linear data types" in prefill**, F16-operand GEMMs beside F32 or
  Int8/b32 tails, or both: Qwen3-0.6B, ERNIE-0.3B Q4 and Ternary-Bonsai-2-2B
  `Q2_0` and `PQ2_0` (`gpu`, `gpu-ub32`, and all but ERNIE also
  `gpu-float-ub32`), Ternary-Bonsai-2-2B `PTQ1_0` (`gpu-ub32`), Qwen3-1.7B
  (`gpu-float-ub32`), and LFM3 and Qwen3.5-0.8B (every int8 and float
  configuration with coopmat on). `B-RDNA4-RADV-QWEN3-PREFILL-MIXED` is the same
  gap on RDNA4.
- **ERNIE-0.3B Q4 `gpu` and `gpu-ub32` decode:** `kl_max` 1.8416e-2 at position
  36 over 1.7472e-2, emulated offset 6.9887e-3. Not diagnosed. It is an Int8
  decode, so rerun it once plan 41's S1 emulates the lane order.

**Left:** Gemma-3 and the MoE models, which that run did not score; the mixed
phases, which both AMD generations need before they can switch: a mixed phase
passes when it is inside the strictest bound among its types, and the mix is
still printed (owner, 2026-12-22; replaces plan 23's rule that it always fails;
infr-linux-intel-xe1-mx550 builds it on its S9 stack). Then the ERNIE decode.
The float configurations of LFM3 and Qwen3.5 mix on every prompt, so it is not
only a short-last-chunk effect there.

### B-RDNA4-RADV-QWEN3-PREFILL-MIXED — Qwen3-0.6B prefill mixes data types on the RX 9060 XT, only logged today (2026-12-22)

`gpu_seam_tolerance_qwen3` on the RX 9060 XT (RADV, Mesa 26.3.1, default tuning)
logs four `UNEXPECTED` shadow verdicts, "mixed Linear data types", all in the
prefill of `Qwen3-0.6B-Q4_K_M.gguf`:

- `gpu` and `gpu-ub32`, prompt 0 (12 tokens): the F16-operand
  `native_gemm_warp_q6k_n128_ag_bm16_fa` beside the Int8/b32
  `native_mmv_mrow_q4k_m16` and `native_mmv_mrow_q6k_m16`. The XTX shows the
  same pattern (`B-INT8-FLOOR-GPU-SPREAD`, its last paragraph).
- `gpu-ub32`, prompt 1: F32 `native_q4k_rm2_reg` and `native_q4k_rm2_reg_res`,
  F16-operand `native_gemm_warp_q4k_sk_ag_fa`, `native_gemm_warp_q6k_n128_ag_fa`
  and `native_gemm_warp_q6k_sk_ag_fa`, and Int8/b32 `native_mmv_mrow_q6k_m4_res`
  and `native_mmv_mrow_q6k_o4_m4`.
- `gpu-float-ub32`, prompt 1: F32 `native_q4k_rm2_reg`,
  `native_q4k_rm2_reg_res`, `native_q6k`, `native_q6k_res` and `native_q6k_rm2`
  beside the same three F16-operand GEMMs.

The lines are identical at `72848e70` and `d74f845f`, before and after plan 43
M4. The test passes its bounds; under `GateMode::TableWithShadow` these lines do
not fail it. On prompt 1 the mix probably comes from the short last chunk, as in
`B-PRECISION-MIXED`; that was not traced here.

To do, before RDNA4 RADV is switched (`B-PLAN23-S9-SWITCH-OVER`), since an
unscored phase then fails: route each phase to one data type, or enter each cell
as a known defect. The card's other models have mixed phases too
(`docs/testing/gpu-tolerance.md`, "Mixed phases, by model").

### B-EXP-KQ-WARP-INT8 — make the experimental int8 `kq_warp` GEMV worth turning on (2026-12-22)

`gemv.kq_warp_act = exp_int8` (the `exp_native_gemv_kq_warp_i8_*` and
`exp_native_gemv_kq_warp_mrow_i8_*` builds) is off everywhere and selected by no
row: it fails its accuracy checks and buys no decode speed on the Xe1 and the
MX550, where `kq_warp` is memory-bound. What it fails, by how much and on which
devices is in `docs/kernel-tuning.md`, `gemv.kq_warp_act`. The work: a control
first, then two directions.

- **First, a control: device or kernel.** The GPU already sits further from its
  own emulated int8 maths than the emulation does from f32 (`gemv.kq_warp_act`
  in `docs/kernel-tuning.md`); this tells the two causes apart. Compare against
  the existing int8 `native_mmv_mrow_*` at rows=1 on the same Linears. On the
  Intel Xe1, run `gpu_seam_tolerance_gemma3` with
  `INFR_TUNE=gemv.kq_warp=false,gemv.kq_fma=false`: the Xe1 row sets both
  `gemv.kq_warp` (`intel-xe-lp-anv-integrated-gemv-kq-warp`) and `gemv.kq_fma`
  (`intel-xe-lp-anv-integrated-gemv-kq-fma`) true, and the dispatch tries
  `kq_fma_gemv` right after `kq_warp_gemv`, so `kq_warp` alone off lands on the
  fp32 `native_gemv_kq_fma_*`. With both off (and
  `mmv_mw.decode_int8@q4_k`/`@q6_k` at their default true) attn_output and
  ffn_down take the existing rows=1 int8 GEMV. Compare its decode KL worst and
  mean with the `exp_int8` and `f32` arms. If the control also fails the row, it
  is int8 activations on this device; if it passes, the loss is in the `exp_`
  kernel itself (lane layout or accumulation order, how `dact` is applied, or
  the Q4_K min term).
- **(a) Accurate enough.** Find what makes the int8 activations accurate enough
  here: a finer activation scale granularity than the 32-wide `quant_q8` block,
  or keeping specific Linears (the ones that move gemma3-1b most) on f32. The
  bar is gemma3-1b inside its Xe1 TABLE row and the MX550 entry, with no other
  model moving past its row.
- **(b) Somewhere it pays.** Find where `kq_warp` is compute-bound, so int8 buys
  speed: a faster-DRAM device, or the batched multi-row verify GEMV. Measure the
  per-call time against the DRAM plateau first, as `docs/perf/vulkan-decode.md`
  does for the Xe1 and the MX550.

### B-MROW-MAX-OUT-F-TAIL-MIXED — ERNIE-0.3B's 3-row tail takes an F32 LM head (2026-12-21)

ERNIE-4.5-0.3B's prompt 1 `gpu-ub32` prefill tail (3 rows after the 32-row
chunk) mixes data types on the Intel Xe1 and the NVIDIA MX550: one Q6_K Linear
runs F32 `native_mrow_q6k` beside the int8 kernels. The Linear is the tied Q6_K
LM head (`out_f` 103424). It fails `mmv_gate` on `mmv_mrow.max_out_f`
(default 65536) in `mrow_arm` and takes `MrowArm::F32`. Confirmed on the Xe1
(`Vulkan0`): a run with `INFR_TUNE=mmv_mrow.max_out_f=1000000` on main
`04ab732c`, `INFR_TOL_REFCACHE=on`, reported that cell's prefill as Int8 only
and passed with 0 UNEXPECTED. The ceiling is deliberate (it keeps vocab-sized
heads off the int8 multi-row GEMV), not a device row, so every device in the
bucket mixes. Not run on the MX550 with the ceiling lifted. The
`ernie-0.3b-q4-gpu-ub32-int8-prefill-mixed-xe1` and `-mx550` entries in
`crates/infr-llama/src/tolerance/known_defects/defects.rs` hold the cells until
this is decided.

**Decision it waits on:**

- (a) Keep the ceiling and hold ERNIE's tail as known. Costs nothing, keeps the
  mixed phase.
- (b) Lift the ceiling for `m >= 2` tails only. Removes the mix; needs a
  precision and a perf check on vocab-wide heads (the ceiling exists for a
  measured reason) and the MX550 run above.
- (c) Route a multi-row vocab-wide head to the int8 GEMM tier instead. Most
  work, keeps the GEMV off wide heads.

### B-PRECISION-MIXED — gate configurations whose phases mix data types (2026-12-01)

Plan 23 S1's precision report (`docs/testing/gpu-tolerance.md`, "The precision
report") over every configuration the gate runs (`gate::runs_for`), from
`measure_precision` on all three gate prompts with four decode steps, short
prompts only (no deep case was inventoried). Per plan 23 a phase whose Linears
mix data types is a known defect: S5 lists these, S6 fails them. Report only:
nothing here changed a bound or a verdict.

Measured on the Windows box, 2026-12-01: Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver. The per-configuration table is in
`docs/testing/gpu-tolerance.md`, "The precision report".

The mixed phases, with the Linear kernels of each data type the report named:

- **Shipped int8 decode, both models, both devices**: f32 dequant GEMVs
  (`native_q4k_rm2_reg`, `native_q6k`; on gemma-3 also `native_q5_0`,
  `native_q8_0`) beside the int8 GEMVs (`native_mmv_mrow_*`). On 2026-12-01 the
  f32 ones were, per `8bef1c62`'s result, the `mmv_mw.min_elems` floor, 2 Mi
  elements then (such as Qwen3-0.6B's 1024 by 1024 K and V projections), and for
  gemma-3's Q8_0 also `mmv_mw.decode_int8` off (on since `dcf4d07a`,
  2026-12-05). `8bef1c62` (2026-12-17) set the floor to 0 and records the mix
  cleared on RDNA2 and RDNA3 RADV, with seam tolerance verified on Vulkan0 and
  Vulkan1; its four RADV decode entries (`gemma3-1b-gpu-decode-mixed`,
  `gemma3-1b-gpu-ub32-decode-mixed`, `qwen3-0.6b-gpu-decode-mixed-radv`,
  `qwen3-0.6b-gpu-ub32-decode-mixed-radv`) now match only `AmdRdna4` with
  coopmat, where the mix is the deliberate `radv-rdna4-q4k-decode-float` row.
  Open: the AMD Windows `*-decode-mixed-*-win` entries were recorded on
  2026-12-13 (`066da464`), before `8bef1c62`, and are not re-run.
- **Qwen3-0.6B `gpu-ub32` prefill, both devices, and `gpu-float-ub32` prefill on
  the RX 7900 XTX**: the same f32 GEMVs (`native_q4k_rm2_reg`, `native_q6k`, and
  their `_res`/`_rm2` builds in the float run) beside the int8 or
  cooperative-matrix GEMMs, from the 1-row tail of a 32-row chunk. On RADV that
  tail is now the Int8 `mmv_mrow` in `gpu-ub32` (`8bef1c62`: `mmv_mrow.min_m` 2,
  `min_elems` 0) and an F32 GEMV in `gpu-float-ub32` (the note on the
  `*-gpu-float-ub32-tail-conflict*` entries), and `1f858fd2` (2026-12-20) re-ran
  both on the RX 7900 XTX and Raphael and retired their refusals there. The RX
  9060 XT rerun at `72848e70` retired Qwen3-0.6B's on RDNA4 RADV; Qwen3-1.7B's
  `-rdna4` entries stay until its rerun. Open: the AMD Windows driver was not
  re-run for either; the other driver classes are tracked under
  B-PRECISION-S2-GAPS (the per-forward emulation bullet).
- **gemma-3-1b `gpu` and `gpu-ub32` prefill on the RX 7900 XTX**: the
  cooperative-matrix GEMMs for the Q5_0 and Q8_0 Linears
  (`native_gemm_warp_q5_0*`, `native_gemm_warp_q8_0*`, F16 operands) beside the
  int8 cooperative-matrix GEMMs for Q4_K and Q6_K (`native_gemm_i8cm_q4k_m`,
  `native_gemm_i8cm_q6k_m`). The Int8 row is held to a prefill whose q/k/v,
  gate/up and head Linears do not run int8 there.
- **Forced `gemv.kq_fma` on gemma-3-1b** (the test
  `gpu_seam_tolerance_precision_reports_a_mixed_decode`): decode
  `native_gemv_kq_fma_q4k*`/`_q6k*` and `native_q5_0`/`native_q8_0` (F32) beside
  `native_mmv_mrow_q5_0_o4_m4` (Int8) on both devices; on the RX 7900 XTX its
  prefill is the mixed one above.

By code reading only, to confirm on that device (plan 23's expected list):
`gemv.kq_fma` decode on devices whose int8 dot is not accelerated (it is on by
default there: K-quant decode Linears on f32, the rest int8; the RX 580 class
and any device the tuning table marks so), and possibly the RDNA4 Windows int8
cooperative-matrix row. The RX 9060 XT RADV Q4_K float-decode row is measured:
`docs/testing/gpu-tolerance.md`, "linux-9060xt: RX 9060 XT RADV (2026-12-12)",
"Mixed phases, by model". Not inventoried: the deep (16K) cases, whose attention
may take other kernels; routed-expert models (whose f32 router was exempted by
declaration in plan 23 S5i on 2026-12-10; on RX 7900 XTX, Qwen3-30B-A3B Q4_K_M
shipped prefill still mixes `F16-operand` dense projections with
`Int8/b32-outlier` experts, while with `coopmat=false` prefill reports `Int8`
unmixed with `router F32`).

### B-TEST-SUITE-CPU-BOUND — the workspace suite's wall time is set by its CPU work, not its slowest test (2026-12-01)

**Kind:** test-suite speed, scoped out of the slice that split the slowest
tests; plus one pre-existing CI coverage gap.

- **What the split bought.** The slowest looping tests were split into one test
  per case (MoE bank formats, CPU KV formats, the Qwen3 quant goldens, the DSV4
  prefill layouts by prompt length, the grammar replies and checks, the top-p
  rows). Measured under `agent-lock perf` on the 32-thread Windows box (Ryzen 9
  9950X3D), nextest archives of both builds alternated, two runs each:
  `cargo nextest run --workspace` took 108.7 and 109.0 s before, 102.9 and 103.2
  s after. The summed per-test time went from about 2400 to 3000 test-seconds:
  the box is saturated, so wall time follows total CPU work and further
  splitting mostly adds duplicated setup.
- **Duplicated setup the split added.** Under nextest each test is its own
  process, so each of the `cpu_kv_<format>_coherent` tests in
  `crates/infr-llama/tests/cpu_backend/kv.rs` loads Qwen3-0.6B and recomputes
  `kv_reference` (the f32 and f16 caches' rows) that three tests used to share.
  Run one at a time (`-j 1`, not under the perf lock), `cpu_kv_f32_coherent` (no
  reference) took 4.1 s and `cpu_kv_bf16_coherent` 8.2 s. The grammar tests
  re-open the GGUF and rebuild the tokenizer per test, and every `build_tok_env`
  call re-serializes it; the DSV4 prefill tests re-open their synthetic models
  per prompt length.
- **The next gain is less work, not more tests.** Share the expensive references
  across tests: an on-disk cache of `kv_reference` like the GPU tolerance gate's
  reference cache (`INFR_TOL_REFCACHE`, `docs/testing/gpu-tolerance.md`), and
  one built `TokEnv` per tokenizer for the grammar tests. Not tried.
- **CI gap (pre-existing).** The `cpu-goldens` job in `.github/workflows/ci.yml`
  runs `cpu_backend` with `INFR_TEST_REQUIRE_MODELS` and greps the output for
  `cpu_golden_qwen3`, `cpu_golden_gemma3` and `cpu_golden_qwen35` only. The
  required Q4_K_M quant golden (now `cpu_golden_qwen3_quant_q4_k_m`) fails if
  its file is missing, but nothing checks by name that it ran.

### B-DEEP-IGPU-FLOAT — Gemma-3's iGPU `tanh` NaN is fixed; Qwen3's iGPU confirmation run remains (2026-12-01)

**Kind:** found by the deep-context tolerance check; gemma-3's cause fixed,
Qwen3's earlier failure not reproduced. On the Ryzen 9950X3D's RDNA2 iGPU under
the AMD Windows driver (`driver_version=0x800161`), the deep case's int8-free
runs returned NaN or garbage logits from the first scored row.

- **gemma-3-1b: found and fixed.** An op-level finiteness probe put the first
  NaN in layer 0's fused GeGLU (`gelu_mul_fused`) at position 74 of the first
  prefill chunk, from a finite gate value of 16.8: this driver's `tanh` returns
  NaN for a large argument (correct up to a gate of 12, NaN at 16.8, 30, 100 and
  −30; the RX 7900 XTX under the same driver family and RADV on the same chip
  return ±1). The NaN reached position 74's K/V, so every later row read it and
  the first scored row (16320) was already NaN; only the deep text produces such
  a gate value; Int8 runs passed because the down projection's quantizer turns
  NaN into 0; attention (`attn_nc_fa`) is not involved. Fixed by
  `safe_tanh.glsl` (every `tanh` call clamps its argument);
  `safe_tanh_saturates_like_tanh` fails on the iGPU without the clamp, and
  `gpu_deep_tolerance_gemma3` passes there with it (float runs at worst KL
  1.8e-5).
- **Qwen3-0.6B: not reproduced.** Its 16K `gpu-float` run on the iGPU fails
  under the development version of the deep harness at `f67c4ced` and is clean
  on `main` with and without the masked-V fix (KL 1.6e-4), at both submit
  budgets. Qwen3 uses SiLU, not GELU, so the `tanh` defect does not explain it;
  the old harness's whole-prompt logits read-back on the shared-memory iGPU is a
  guess. `gpu_deep_tolerance_qwen3` has not been run on the iGPU on the current
  tree.
- **Ruled out on the way:** a 12K–16K size or index limit (every index and
  buffer checked by arithmetic), `attn_nc_fa` itself (correct at every deep
  shape in isolation, gemma's sliding-window rings included), the submit work
  cut (Qwen3 is cut the same way and clean), and the masked-V defect.

### B-DEEP-TOLERANCE-GAPS — what the deep-context tolerance check leaves (2026-12-01)

**Kind:** accuracy gaps at depth, coverage gaps. The check is
`gpu_deep_tolerance_*` (`docs/testing/gpu-tolerance.md`, "At depth"); its rows
are `tolerance::DEEP_TABLE`.

- **Accuracy gaps at depth: every limit of a deep row looser than the same
  model's short row** (its steady bound), measured at `f67c4ced` plus the deep
  case (`83f34846`, 2026-12-01). "Measured past" means the worst value at 16K is
  itself outside the short bound; "margin only" means it is inside, and only the
  rule's margin puts the deep bound past the short one. Each that is measured
  past grows with the depth of the cache, where agents run, so it is a defect to
  investigate, not a cost to keep (B-LONG-CONTEXT-PRIORITY,
  B-LONG-CONTEXT-AUDIT, whose item 1 is the q8 cache's dequant prepass):
  - **Qwen3-0.6B KvQ8 (`gpu-kv-q8-float`)**, the largest: KL, cosine, logit
    deviation and mean (3.19e-3, short 2.5e-3) all measured past (the figures
    are in "At depth" and the `DEEP_TABLE` comment). On the RX 7900 XTX at its
    defaults, decode, the KL is 3.25e-2. The reference runs the same q8 cache,
    so this is the GPU's q8 path (the f16 dequant prepass and f16 attention)
    drifting from the CPU's with depth. The q8 cache is what a user sets
    (`INFR_KV_TYPE_K/V=q8_0`) to fit a long context; the engine no longer turns
    it on by itself.
  - **Qwen3-0.6B Float.** KL measured past (RX 7900 XTX at its defaults,
    `gpu-float-ub32`, decode; without its cooperative matrices at most 6.4e-5).
    Margin only: mean, cosine and logit deviation.
  - **Qwen3-0.6B Int8.** Margin only, the cosine.
  - **Qwen3.5-0.8B Float.** KL measured past (RX 7900 XTX at its defaults,
    `gpu-float`, prefill). Margin only: mean, logit deviation and the rank (1 at
    an exact tie). Without the cooperative matrices, and on the iGPU, the same
    runs measure below 1e-6, so the distance is the cooperative-matrix f16
    prefill path's at depth.
  - Every other limit of every deep row is at or inside the short row's.
- **Not measured for the deep rows**: forced wave64, the tuning rows off, and
  RDNA4 at the default chunk height (the RX 9060 XT's depth-16384 runs are
  Qwen3-0.6B at forced chunk heights: Int8, Float and KvQ8 at ub4 under the AMD
  Windows driver, and Float at ub3 to ub7 (plus Int8 at ub4) under RADV, both in
  "At depth"; no gemma-3 or Qwen3.5 run). The rows were set on the Windows box's
  two AMD GPUs; the later RADV, Intel Xe1 and MX550 runs are in "At depth".
- **The Raphael iGPU under RADV (2026-12-02): KvQ8 and gemma-3 owed.**
  Qwen3-0.6B on `Vulkan1` ran Float (recorded in "At depth", "Recorded
  2026-12-01 and 2026-12-02"). The run was stopped at 50 minutes during the KvQ8
  configuration (the second of three per model), so that leg and gemma-3 are
  still owed there; the CPU reference alone takes about 6 minutes per
  configuration on this box's 32 threads, and the iGPU's 2 CUs dominate the
  rest.
- **The Intel laptop's host RAM now blocks most of the deep case (2026-12-14).**
  The runs are in "At depth", "Recorded 2026-12-14". This laptop is the only box
  with these two GPUs, so nothing else can run those cells. **Two ways to close
  it:** more RAM in the laptop, or a lower host peak for the deep gate's CPU
  reference: an f16 or streamed reference KV (the reference's numerics would
  change, so it needs its own accuracy argument), or computing the reference
  first and freeing it before the device run on the integrated GPU, so the two
  are not counted together. Not measured: the real peak against the estimate
  (`docs/testing/gpu-tolerance.md`, "At depth").
- **Owed: the deep case at 16384 with `INFR_TOL_DEEP_EMULATE=1`.** The S9 floor,
  the Kahan removal (`6db877cb`), keeping the non-flash attention scores in f32
  (`bf49abc7`, 2026-12-17) and the chunked-prefill emulation (`1f858fd2`,
  2026-12-20) have landed since the distances above were measured. Run since:
  `gpu_deep_tolerance_qwen3` with it at `INFR_TOL_DEPTH=4096` on Intel Xe1
  (`docs/kernel-tuning.md`); and, without it, on the RX 7900 XTX
  (`docs/perf/devices/rx7900xtx-radv.md`) `gpu_deep_tolerance_qwen35` passing at
  `5.123e-4` against `1.3e-3`, down from `1.3912e-3` on `main`, in "2026-12-17:
  nonfa f32 scores A/B (Qwen3.5-0.8B)", and `gpu_deep_tolerance_*` passing in
  "2026-12-17: `attn_flash.gqa_fold` A/B" (tree `d05d32ad`).
- **Not covered by the deep case**: Qwen3-1.7B, Llama-3.2-1B, LFM3, ERNIE and
  every MoE model (no deep rows); the int8 kernels at `SMALL_UBATCH` and the
  static per-token decode (`deep_runs_for` leaves them out as running the same
  attention); the greedy check at depth (chained and replayed decode reading a
  deep cache), which the deep verdict reports as not exercised; 8K and 32K,
  which `INFR_TOL_DEPTH` measures and no row holds.

### B-MASKED-V-NAN — remaining masked-V NaN exposures (partial-tile diagonals, Metal vector/decode, Mac occupancy) (2026-11-30)

**Kind:** an accuracy gap found by reading code during the `attn_nc_fa` GQA tile
review, not observed in a model run. **Mostly fixed**
(`rdna4-linux/masked-v-nan`, then the Metal half on 2026-12-03); what is left is
a key masked for part of a tile, below. A key the causal, window or `kv_len`
mask removes gets probability exactly 0, but the kernels added `0 · V` for it,
so a non-finite V value at such a position (`0 · inf = NaN`, `0 · NaN = NaN`)
turned the whole output row into NaN, where the reference never reads that
value. B-DEEP-IGPU-FLOAT, the iGPU's deep-prompt NaN, turned out not to be this:
it is the AMD Windows driver's `tanh`.

- **Left open: the coopmat prefill, a key masked for part of a tile.** P is a
  coopmat operand, so a key masked for some rows of a flash subgroup's 16 rows
  and live for others (in the flash `-DSTAGE` builds, of the whole tile; in
  `attn_pv`, of its 64-row tile, which includes a window edge inside the tile)
  still multiplies its V by P = 0 in the rows it is masked for. A non-finite V
  there makes those rows NaN although the reference computes them finite; the
  rows it is live for are non-finite in the reference too. The split-K partials
  hit the same span another way: a row with no live key in a split (its position
  before the split's start) gets p = exp(0) = 1 for every key of the split, and
  the combine's weight of 0 does not cancel a NaN. Closing it needs a per-row
  select in the P·V step, which coopmat does not give: a scalar P·V for the
  diagonal tile (not bit-identical to the coopmat sum), or a recompute of such a
  tile on a non-finite result.
- **Left open: a key the Metal flash kernels mask for PART of a tile.** The
  causal diagonal (live for the later rows of the 8-row tile) still multiplies
  its V by P = 0, exactly the coopmat case above. It is smaller than it reads: a
  key inside `[lo_min, abs_max]` is always a WRITTEN cache row
  (`abs_max <= pos + rows - 1 <= kv_len - 1`), never an unwritten or padded one,
  so it cannot re-open the exposure this entry reports — only a non-finite value
  in a row the model wrote. Closing it needs a per-row mask in the V fragment.
- **Owed to a Mac measurement: the scratch costs 512 B of threadgroup memory.**
  The hd128/256 coop prefill kernel goes from 8 KB to 8.5 KB, which may drop it
  from four threadgroups per core to three — the kernel was chosen on occupancy
  (the file's own note). Measure `infr bench` on a Mac; a 128 B per-threadgroup
  scratch is the alternative if it costs.
- **Untested instantiations of the changed body:** the hd64 and hd256 builds and
  `attnflash2_q8kv_hd64` share it and no test runs those compile-time shapes.
- **Left open, not changed: the Metal vector/decode family** (`attnvec_body` in
  `attention.metal`, `attnvec_q_body` in `kv_cache.metal`). Its 32-key block
  clamps to the newest key and masks in the softmax, so it reads the V of keys a
  window edge masks inside the block, and (for rows > 1) of keys after a row's
  own causal end: the same `0 × non-finite` exposure, on the decode path. A
  `pw == 0` skip on the V term is the shape of the fix.
- **Not exposed:** the per-row split-K decode and small-batch kernels walk only
  each row's live keys: `attn_partial.comp` clamps the chunk to
  `[max(base, lo), qpos1)` and `attn_decode.comp` loops over `[j0, j1)` inside
  `[lo, kv_len)`. The CPU attention (`crates/infr-cpu/src/exec/attention.rs`,
  `attend`) scores and sums only `[lo, abs]` per query row.

### B-FLASH-STAGE-32K — the staged flash builds' 32-row tile does not fit 32 KB of shared memory (2026-11-30)

**Kind:** defect, found by review, predates `B-MASKED-V-NAN`'s fix, not seen on
hardware. The opt-in `-DSTAGE` flash builds (`attn_flash_partial_stage_bm32`,
`attn_flash_partial_deq_*_bm32`, `attn_flash_warp_deq_*_bm32`, taken with
`attn_flash.stage` or `attn_flash.dequant`) hold 908 B of tile scratch per row
plus a 4096 B slab: 33152 B at `BM=32`, past the 32 KB a MoltenVK device offers.
The tile pick (`attention_prefill_flash`) sizes the tile with
`FLASH_SHARED_PER_ROW` (972, the default builds' need) and falls back to the
32-row tile without checking that it fits; the `use_flash` gate the constant's
doc used to name, and the recorder comment's "the transformer skips flash
entirely when even bm=32 won't fit", are not in the tree. So on such a device
the staged build is chosen and its pipeline would fail to create. Gate the flash
path on the tile it will take fitting, the staged builds on their own need, or
shrink the slab for the 32-row tile.

### B-MX550-BENCH-FAULTS — two Vulkan bench tests fault the MX550 (2026-12-24)

**Tag:** vulkan · nvidia · tests

`kq_fma_mrow_bw` and `moe_expert_row_tile_bench_real_skew` (`infr-vulkan`,
ignored) lose the device on the MX550 under Linux, driver 620.85.02. They do it
on `f9f6138c` too, so the refactor did not cause it. Test runs on this card
leave out `test(_bw)` and `test(bench)`, so the other bench tests are not run
there either.

- **Evidence.** Each fails in a submit of one dispatch, with a memory fault in
  the kernel log and not a timeout: `native_mrow_q4k` with Xid 13 "Out Of Range
  Address", `native_gemm_mmq_q6k_xp32w` with Xid 13 "Misaligned Address".
- **Not known.** Whether the test hands the kernel a buffer that is too short or
  misaligned, or the kernel reads outside a correct one, which a model run could
  then do as well.
- **What it takes.** The shape at which each one faults, then the addresses it
  uses against the buffer sizes. The fix goes into the test or the kernel, and
  the two filters go away.

### B-MX550-SLOW-MODE — the MX550 drops into a slow mode under sustained prefill, default config included (2026-12-01)

**Kind:** device or driver behaviour on the NVIDIA MX550 (TU117, proprietary
driver with GSP firmware), cause outside infr not pinned down; the submit
splitter bounds it. The diagnosis, the rep counts and the 2026-12-12 and
2026-12-14 recurrences at the default chunk are in `docs/internals/dispatch.md`,
"The MX550's slow mode under sustained prefill". The deep fill
(`infr bench -p 0 -n 512 -d 4096 -r 3`) stalls within one process and is the
quickest repro.

- **Next:** each of these is a system change on the laptop, and the owner
  deferred all three (2026-12-01, no rush); the same alternation then shows
  which of them, if any, removes the stall:
  - **GSP off:** the laptop runs the `nvidia-open` kernel modules, which always
    use the GSP firmware, so `NVreg_EnableGpuFirmware=0` needs the closed
    modules instead.
  - **NVK (`B-MX550-NVK`):** `vulkan-nouveau` is installed, but it runs only
    with the GPU bound to the `nouveau` kernel driver.
  - **A lower power limit:** `nvidia-smi -pl`, root.
- **Risk elsewhere:** `gemm.kq_fma` was written for GCN (an RX 580 under RADV,
  PRs 105 to 107 and 112). Whether any other device shows a slow mode like this
  is not known; the RX 580 contributor's issue (#124) is the place to ask for an
  `infr bench -p 2048 -n 0 -r 6` with `gemm.kq_fma` on.

### B-MX550-NVK — run the MX550 under NVK, Mesa's NVIDIA driver (2026-11-30)

**Kind:** test run deferred by the owner ("We can visit nvk later", 2026-11-30;
deferred again on 2026-12-01, no rush, including as a test of
B-MX550-SLOW-MODE). It also needs the GPU unbound from `nvidia-open` and bound
to `nouveau`, a system change on the laptop. Worth it mainly for correctness:
NVK compiles shaders through Mesa's own compiler, not NVIDIA's, so the tolerance
harness on it is a third driver on the laptop beside ANV and the NVIDIA driver.
It also shows whether the NVIDIA driver's 21-instance limit (why `SharedVk`
exists) is NVIDIA's alone, and whether NVK lags this process's frees the way
RADV and ANV do (B-SHARED-VK-FOLLOWUPS, B-GUARD-POOLED, B-ANV-UMA-BUDGET-GUARD).
Speed figures from it say little: a 2 GB laptop card, and a gap would mostly
measure NVK. Not checked: whether NVK exposes `VK_EXT_memory_budget` and the
subgroup sizes infr's paths key on for TU117, and whether it reaches full
clocks; `infr devices` and `vulkaninfo` under it come first.

The laptop can switch without a reboot (checked 2026-11-30: `vulkan-nouveau`
26.3.1 and `linux-firmware-nvidia` installed, `nvidia_drm` with no users,
nouveau only blacklisted against autoload):
`sudo modprobe -r nvidia_drm nvidia_uvm nvidia_modeset nvidia && sudo modprobe nouveau`,
and back with
`sudo modprobe -r nouveau && sudo modprobe nvidia_drm && sudo modprobe nvidia_uvm`
(a reboot also restores the NVIDIA driver). Plan: with the MX550 idle, run
`gpu_tolerance`, `infr tune check` and a short bench beside the NVIDIA driver's
figures, then switch back.

### B-KV-PROBE-CHUNK — what the KV allocation-cost probe fix leaves open (2026-11-30)

**Kind:** follow-ups of the probe fix (`57665731`, `01061f9a`, `1483347a`,
merged on `main`); three follow-ups remain open. The probe's measurements are in
`docs/perf/vulkan-uma-memory.md`, "The KV allocation-cost probe".

- **The 305.94 GB refusal, confirmed:** at `323833ea` the refusal of
  `gpu_seam_lfm3_session_extends_past_the_window` on the XTX printed
  `overhead: 4133953536` (3.85 GiB per buffer) for that process's probe, against
  the steady 18.25 MiB the CLI measures there: something other than the probe's
  allocation in the process-wide usage during its rounds; another backend's
  allocations or a budget reading the driver refreshes lazily are equally
  likely. Rounds that all saw it would agree, so `dedicated_commit` now also
  refuses an attempt with a round past `KV_COST_PROBE_MAX_OVER` over the
  allocation's size (`probe_attempt_commit`, unit-tested). What landed, and why
  in every round, is not known.
- **A probe size that fails every attempt:** `kv_alloc_cost_from` drops just
  that probe, and a class with no measured probe takes its unmeasured guess. The
  overhead is the least over the probes that remain, so a missing probe can only
  raise it; a step from fewer probes can be finer than the device's, which
  under-prices sizes its class's lost probe would have caught. A lost
  `KV_PROBE_MID` keeps the split at 2 MiB. The retries and
  `KV_COST_PROBE_MAX_OVER` make a failed size likelier than the old median did,
  most of all on a server reload, where a dropped backend's frees can land in
  the rounds. Not measured how often.
- **The test's small-buffer slack is tight on a coarse driver:**
  `kv_buffers_commit_no_more_than_their_price` lets a small buffer be priced one
  `KV_PROBE_EXACT` past its commitment. On a driver whose small step is that
  size, a 16-byte buffer already uses nearly all of it, and the up to
  `KV_COST_PROBE_SPREAD` that taking the largest round adds to `overhead` could
  fail honest pricing. None of the Xe, the MX550 or the XTX has that step.

### B-NV-BACKEND-OPEN-COST — opening a backend takes a tenth of a 2 GB card (2026-11-30)

**Kind:** gap, measured, not attributed. Ranked above most small-card work, for
the standing goal of running any model on any hardware. On the NVIDIA MX550
(TU117, a 2 GiB card whose driver reports a 2.24 GiB device-local heap, driver
620.73.04, `INFR_DEV=Vulkan1`) opening one `VulkanBackend` raises the driver's
in-use figure from 352 MiB at idle (which matches `nvidia-smi`) to 557 MiB
before anything loads: about 205 MiB (the owner's scratch probe on 2026-11-30).
The GPU tests' settled readings with one reader backend open read 584712192
bytes (557.6 MiB) in every run of this slice. What the 205 MiB is has not been
looked at: the staging ring, scratch buffers, query pools and the pipeline cache
are the candidates. It matters twice on a small card: it comes out of every
run's room, and any test or tool that holds a second backend (a reader, a probe)
pays it again. The GPU tests now read a run's room on a backend opened for the
reading (`hostroom::opened_room`), so the cost is priced, not removed. What
would settle it: `vram()` before and after each allocation
`VulkanBackend::new_with` makes, on the MX550 and on a large card.

### B-FIRST-BLOCK-COST — the first weight opens a whole BDA block (2026-11-30)

**Kind:** gap, measured, not fixed; same ranking as B-NV-BACKEND-OPEN-COST. The
first weight opens a 64 MiB BDA block (`BDA_BLOCK_MIN`), taken before a small
model needs it. The first 16 KiB activation used to open a whole 256 MiB pool
block too; since gpu-allocator 0.28 it opens a 4 MiB one
(B-POOL-GROWING-BLOCKS). Measured on 2026-11-30 on the MX550 with a scratch
probe (`vram()` before and after each allocation), before that change: 557 MiB
in use after the backend opened, 621 MiB after 8 MiB of weights, 877 MiB after a
16 KiB activation. B-GUARD-POOLED declined pricing the activation reserve in
whole blocks on a 24 GB card; on a small card the question is the BDA block size
itself, for example sizing the first block to what the model's weights ask for.

What it cost a real model before the pool change (`infr bench --dev Vulkan1`,
2026-11-30, the same MX550): Qwen3-1.7B Q4_K_M, a 1.1 GB file, logs "post-load
vram in use: 1.59 GiB of 2.24 GiB" and leaves 0.16 GiB allocatable, so it is
refused at every context (the smallest, 528 tokens at a 1024-row chunk, asks
0.58 GiB). Llama-3.2-1B Q4_K_M, 0.77 GB, leaves 0.45 GiB free after its weights
and clamps to 2048 tokens. Qwen3-0.6B Q4_K_M, 0.38 GB, reaches a 5120-token
context. Not split into this entry's blocks, the backend's open cost and the
weights' own arena padding; the runs only read the totals.

### B-MOE-RESERVE-GAPS — what the MoE expert budget still does not charge (2026-12-01)

**Kind:** coverage gaps, left by the change that made `moe_expert_budget` hold
back the model's activation reserve (`dense_act_reserve_at` at the session's
context and chunk, walking the `ubatch_candidates` ladder, `moe_resident_rung`)
instead of a fixed 2 GiB.

- **The arenas' block tails are a proportion, not a measurement:** the paged fit
  and `moe_expert_budget` charge the post-KV reserve
  (`memory.post_kv_reserve_mib` on Vulkan, `POST_KV_DEVICE_RESERVE` where a
  backend reports none), the upload staging past the reserve and, since
  `14c49034`, the pre-load allowance for arena tails and driver overhead
  (`memory.weight_overhead_bp`, parts per `PRELOAD_WEIGHT_OVERHEAD_DENOM`,
  default `GENERIC_WEIGHT_OVERHEAD_BP` = 200 and 31 on the MX550 row, netted out
  by `net_of_preload_weight_overhead`). Tails first-fit strands beyond that
  allowance are still found only by the runner's post-load re-clamp, so a paged
  MoE session's context can still shrink a little after the load, and an
  explicit `--ctx` has only the alloc-time VRAM guard behind it.
- **The MoE term of `dense_act_reserve_at`** leaves out the int8 scale pools its
  own comment names, the bucket arrays (`bucket_rows`, `bucket_wts`, `inv_pos`,
  ids, weights) and the expert GEMM's row padding. A few percent of the term,
  inside `ACT_RESERVE_PAD`.
- **`moe_expert_budget`'s `None` arm** tests the resident weights, the upload
  staging past the reserve, the post-KV reserve and the cache without the
  activation reserve, so a session those fit and the reserve does not gets a
  budget of 0 and pages at the floor slot count instead of the clear error.
- **The binder's pin path has no unit test.** `moe_resident_rung` is tested on
  its own; the pin and the re-read through it live in the Vulkan MoE binder,
  which needs a device, and the MX550 runs fit at the first rung.
- **A paged session stays at the session's chunk.** When no rung keeps the
  experts resident, a shorter chunk would still leave the pager more room, the
  trade the dense streaming sweep's pick makes. Not tried.
- **The re-clamp of a streamed session does not charge its layer-major stream.**
  Unverified, read in code. The post-load re-clamp also runs for a session that
  streams its dense layers (`be.dense_paged()`), where layer-major prefill is
  the default and the streaming budget held room for its residual stream. The
  re-clamp's walk charges that stream only when it is forced
  (`forced_layer_major_bytes`), so the cache could take its room. That is rare,
  since the re-clamp only shrinks, but it could bite with an explicit `--ctx`.
  Older than this change.
- **Not re-run on hardware:** Llama 4 Scout's pager placement on a 24 GB card,
  and ERNIE-4.5-21B-A3B Q4_K_M at a 32K context on the RX 9060 XT (16 GB), which
  paged every expert layer before the change; the Linux session was asked to
  re-check it. The re-run also covers the later MoE placement and pager fixes
  `4533cc24`, `87b0ef0a`, `8bed3d6a`, `03a638c4` and `3054550f`.

### B-DECODE-ATTN-REPLAY-DEPTH — the one-head replay build of `attn_decode` is slow at depth on ANV (2026-12-02)

**Kind:** performance lead, located, not fixed. On the Intel Xe1 (Mesa 26.3.1
ANV) the replay's split-K pass 1, `attn_decode_dynac` (`attn_decode.comp` with
`-DUSE_PARAMS -DSELF_CHUNK`), is slower at depth than the static build of the
same source (`attn_decode`), at the same chunk plan and grid. The NVIDIA MX550's
two builds run level (the isolated probe below).

- **End to end.** Qwen3-0.6B Q4_K_M tg64, f16 KV, three alternated rounds under
  `agent-lock perf`: the static split at `c34d1e8c` (before the static path took
  the replay's lowering, `INFR_SEAM_NO_REPLAY=1`) against the replayed default
  at `440c828e`. The Xe1 figures are in `docs/perf/devices/xe1-anv.md` (the
  replay ahead at d4096) and the MX550's in `docs/perf/devices/mx550.md`; end to
  end the replay is ahead on that card.
- **Per op** (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, both binaries, one run):
  the Xe1 figures are in `docs/perf/devices/xe1-anv.md`. `attn_decode.comp` did
  not change between the two trees, and the chunk is 512 rows for both
  (`attn_chunk::static_chunk` and the shader's self-chunk agree there).
- **Isolated**, one backend and one input, 28 layers' caches at Qwen3-0.6B's
  shape (16 query heads, 8 KV heads, hd 128), the two call paths alternated: the
  Xe1 figures, including the `attn_split.decode_gqa_heads` 2 case where the gap
  is gone, are in `docs/perf/devices/xe1-anv.md`. MX550 d4096 and d8192 level.

The two builds differ only in the `USE_PARAMS` and `SELF_CHUNK` arms. Under
`USE_PARAMS` a params buffer takes binding 3 and the outputs move to 4 to 6.
Under `SELF_CHUNK` the shader reads `kv_len` from that buffer and derives the
chunk and the live chunk count from it, so the divisor of the workgroup's
`(head, chunk)` split comes from a memory read instead of a push constant. The
replay's grid also comes from the prologue's indirect dispatch. Which of these
ANV compiles worse is not known: compare the two builds' ISA (`INTEL_DEBUG=cs`)
at the same shape. It still matters after `attn_split.decode_gqa_heads = 2`
became the global default in `82100dd7` (replacing the former
`intel-xe-lp-anv-integrated-decode-gqa2` row): every layer the grouped builds do
not cover still decodes through a one-head `SELF_CHUNK` build at depth. Head
dims 256 and 512, sliding-window layers and a heads-per-KV ratio no grouped
build divides (1, or an odd ratio; `kernels::attn_gqa_heads`) take
`attn_decode`'s own `_dynac` builds. Other head dims, a quantized KV cache and
the bound-SSBO dispatch take `attn_partial`'s (`attn_partial_dynac_bda`,
`attn_partial_dynac_q8_bda` and the like), not measured for the same gap
(B-DECODE-GQA-LEFT).

### B-REPLAY-ONLY-STATIC — a paged MoE model could run its one replay plan statically (2026-12-01)

**Kind:** performance lead, not built. A `Graph::replay_only` plan is refused on
a backend that will not replay it (`refuse_replay_only`), so a paged MoE model
builds a fresh graph per token. `execute_static` now lowers a graph the replay
could serve (`graph_decode_refusal` is `None`) in the replay's mode, at the
position read that execute. Such a plan would decode correctly there, without a
rebuild per token. Before lifting the refusal for those graphs, check that
nothing else in the static walk reads a baked position.

### B-TEST-BINARIES — each integration test file links its own copy of the crate (2026-12-23)

Every file in `crates/infr-vulkan/tests/` is a test program of its own, with the
crate and all its shaders linked in, and `infr-llama` does the same. A change to
the crate writes all of them again, which kept the disk of a PC in use at 100%.
Owner's go on 2026-12-23, after the test round of the refactor, so that names do
not change while its results are compared. To do: gather the files into a few
programs by area (`tests/<area>/main.rs` with the files as modules), keep every
test function's name, and update what selects tests by program or path: `--test`
arguments in `AGENTS.md`, `ci.yml`, `metal.yml`, the docs and the scripts, and
the exact-name filters. nextest runs each test in its own process, so tests that
set process-wide state stay apart there; check them for `cargo test`. Measure
the bytes in `target/` and the time of a rebuild before and after.

### B-SMALL-CARD-COVERAGE — what the GPU tests skip on a 2 GB card (2026-11-30)

**Kind:** coverage gap. On the MX550 the tests that need Qwen3-1.7B or LFM3-1.7B
resident skip on `placement_room::resident_floor` (the weights, the upload
staging, `POST_KV_DEVICE_RESERVE` and `RESIDENT_LOAD_ALLOWANCE`, beside the
run's own backend; both models need 1.64 GB there, against an `alloc_room` of
1.36 GB read on a probe backend beside `cpu_backend`'s reader and 1.55 GB on one
opened alone; see the reconciliation below):
`gpu_seam_dense_stream_matches_resident_and_cpu`,
`gpu_seam_dense_stream_host_tier_matches_resident`,
`gpu_seam_dense_stream_prefill_matches_resident`,
`gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major`, the Qwen3-1.7B
half of `gpu_seam_dense_stream_holding_every_block_replays`,
`gpu_seam_lfm3_decode_replays_from_one_recording`, `gpu_seam_tolerance_lfm3` and
`gpu_seam_resident_upload_releases_mapped_pages`. Their streamed legs are the
case a small card exists for, and they skip with the resident leg they compare
with. A streamed leg is held to the CPU reference instead
(`gpu_seam_dense_stream_matches_resident_and_cpu` already compares with both),
priced by `paged_run_need`; **built 2026-12-12** for the four dense-stream tests
(`..._matches_resident_and_cpu`, `..._host_tier_matches_resident`,
`..._prefill_matches_resident`, `..._prefill_layer_major_matches_chunk_major`):
where the resident leg does not fit, the streamed leg runs and is held to the
CPU reference (`cpu_ids_of`), and the resident comparison is unchanged wherever
it runs. On `Vulkan1` all four pass that way (the fallback assert was shown red
by perturbing the oracle); on `Vulkan0` they run the resident comparison
unchanged. A 200 MiB cache leg of Qwen3-1.7B fits the MX550, measured 2026-12-12
with
`INFR_DEV=Vulkan1 infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -r 1 --set paging.cache=200m --json`:
168 weight blocks across 6 pools, 38 slots cached (0.20 GiB arena plus 0.27 GiB
host ring, budget 0.21 GiB), ctx 528, `pp512` at 906.06 t/s. Still open:
`gpu_seam_dense_stream_holding_every_block_replays`'s Qwen leg skips on the
MX550 because `paged_run_need` charges the upload ring as VRAM (1.91 GB priced)
while the dense stream places it in host memory there, so the run would place
about 1.27 GB against 1.36-1.55 GB free; pricing the ring through
`pager_ring_vram_bytes` would likely let the leg run, but that helper is shared
with five other tests, so measure first. ERNIE-4.5-0.3B F16 (not cached), the
LFM3 tests and `gpu_seam_resident_upload_releases_mapped_pages` are untouched.
Two test-side nits the review left for a follow-up: the four repeated
`STREAM_CACHE` 200 MiB declarations in `cpu_backend/dense_stream.rs` want one
module-level const, and each fallback test takes two `settled`-backed room
readings where one `VramRoom::now()` would price both. In `max_vram_tests` every
test at `B12_ROOM` skips there (the card has under 1880 MiB free with the reader
open), as do the spilled-logits test (Qwen3-0.6B's trained window does not fit
resident) and, where their room is past what is free, the two streamed-spill
tests. The clamped-context sweeps (`clamped_sweeps`) run rooms up to 2600 and
3200 MiB, past what the card has free, and are not held to `device_holds`: a
room past it runs at the card's own room. Not changed, since they pass there.

The allowance is stated, not derived. What it was held against, on the MX550 on
2026-11-30, from two runs (not one reading): a backend opened alone read an
`alloc_room` of 1.55 GB, and a resident Qwen3-1.7B Q4_K_M run (1.107 GB file,
0.134 GB staging) read 0.16 GiB (0.17 GB) allocatable after its weights, so
about 0.14 GB of the load is neither the file's bytes nor the staging: slightly
more than `RESIDENT_LOAD_ALLOWANCE`. A model whose floor fits by less than that
can still be refused after its weights, as a failure, not a skip.

How the room figures reconcile. The driver reports a device-local heap of 2.24
GiB on the MX550 (the guard's refusal: "1.99 GiB budget (2.24 GiB device-local
minus 256 MiB headroom)"), not 2 GiB. With idle use at 352 MiB, one backend open
puts use at about 557 MiB, and `available` read on the reader was 1736 MiB (the
`device_holds` skip lines). `alloc_room` is `available` less the guard's
`GUARD_HEADROOM` (256 MiB) on the backend it is read on: on a probe opened
alone, 2.24 GiB less 352 MiB idle, about 205 MiB for the probe itself and 256
MiB is about 1481 MiB (1.55 GB, as read); on a probe beside the reader, a
further 205 MiB less, about 1276 MiB (1.34 GB against the 1.36 GB read, so the
second backend cost a little under 205 MiB there).

### B-BENCH-FED-DECODE-CHAIN — the `llama-bench` workload decodes unchained on a GPU (2026-12-01)

**Kind:** measurement gap, not fixed. `infr bench`'s default workload feeds its
decode fixed random ids (`RequestCtx::with_decode_feed`), and the chained decode
(`spec.decode_chain`, `Backend::execute_chain`) feeds each step the id the
device sampled, so `generate_dense_backend_bound` turns the chain off for a fed
decode (`can_chain`). The default tg figure therefore times one submit per step,
which `infr run` does not. On Qwen3-30B-A3B Q4_K_M on the RX 7900 XTX the chain
is worth +1.0% at tg64 d0 (`docs/perf/benchmarking.md`, "The workloads on an
MoE"), +2.6% on dense Qwen3-1.7B and +1.6% on Qwen3-8B; other devices and depth
were not measured. Fix, if the gap matters: a 64-slot fed-id ring the chained
replay reads at its position (as `Op::Sample` reads its uniform ring), written
by the host before each chain, so the embed gather takes the fed id instead of
the sampled one; it touches the graph's decode inputs and the Vulkan and Metal
replays.

### B-BENCH-ROUTING-READINGS — two readings of the old bench prompt's routing disagree (2026-11-30)

**Kind:** unexplained measurement, not investigated.

Recorded in `docs/perf/cpu.md`, "The bench prompt's routing, before and after
(2026-11-30)".

Not measured: the routing of any other MoE model, of `llama-bench`'s own ids,
and on the GPU backends (the routing is the model's, so the same skew is
expected there but was not read).

### B-MX550-FLOAT-FORWARD — the non-coopmat tier has no tiled K-quant GEMM without int8 dot or `gemm.kq_fma` (2026-11-30)

**Kind:** performance defect, cause found, not fixed. On the NVIDIA MX550
(TU117, no tensor cores, driver 620.73.04), one Qwen3-0.6B Q4_K_M forward on the
gate's float path (`gpu-float`, `gpu-kv-q8-float`) took seconds of GPU time and
armed the submit splitter. An `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1` profile on
2026-11-30 (release build of `485f7bce`, the float config given as a config
file): the figures are in `perf/devices/mx550.md`. Every prefill matmul was
`native_q4k` / `native_q6k`, the one-row GEMV, where the default path's
`native_gemm_dp4a_q4k` ran the tiled GEMM. So the slow forwards are prefills.

The cause is `nc_gemm_choice` in `adapter/linear_route/nc_tier.rs`, the
non-coopmat tiled tier: with no f16 coopmat and `i8_dot` off, `Mmq` is out;
`gemm.kq_fma` is off by default there; `Fma` covers only float weights. So it
returns `None` for Q4_K and Q6_K and the Linear falls to the per-row GEMV.
Decode has the same shape: with `mrow` and the int8 kernels off there is no fast
float decode GEMV unless `gemv.kq_fma` is on.

**Not only the MX550's float config.** That combination (no coopmat, no int8
dot, `gemm.kq_fma` off) is plan 20's reference tier: `device.i8_dot` off, and
`device.coopmat` off once its S7 flips. On every untested GPU, K-quant prefill
would then fall to the one-row GEMV, about 30 times slower in the profile above.
Plan 20's S2/S8 must rank `gemm.kq_fma` and `gemv.kq_fma` for accuracy before
those flips, and no flip lands while K-quant prefill would fall to the GEMV.

**With both on**, on the default config, three rounds alternated under
`agent-lock perf`
(`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`
against no override): the figures are in `perf/devices/mx550.md`. In rounds 2
and 3 one pp2048 rep armed the submit splitter. **Accuracy with both on**,
`infr tune check --dev Vulkan1` on `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` (release
build of `909fa2f8`, 2026-11-30): both runs pass every row. On the `gpu`
configuration, the one users run, the fp32 tiles are far closer to the CPU
reference than the int8 path (prefill `kl_max` 0.0211 to 8.0e-06, `topk_cos_min`
0.99295 to 0.999995, decode `kl_max` 0.00359 to 8.3e-06). The float
configurations move by summation order only, both ways, at the 1e-7 level of
`kl`. `gpu-kv-q8-float` prefill moves away (`topk_cos_min` 0.989731 to 0.978804
against a 0.9479 bound, `logit_dev_max` 0.01677 to 0.02116) while its decode
moves closer (`kl_max` 0.00849 to 0.00532). With both on, the gate's float runs
chained their greedy decode (`not_exercised` empty), where the default build
named four float runs with a chain of 1. The tolerance-test suite itself was not
run with them.

**The splitter at pp2048:** the figures are in `perf/devices/mx550.md`; one of
the three pp2048 reps ran slow, past the splitter's danger threshold. That is
the device's slow mode (B-MX550-SLOW-MODE), which the default int8 path meets
too on a deep fill; the fp32 GEMM brings it on sooner, split or not.

**No row (2026-11-30).** With split-K off as well
(`gemm.kq_fma_split_k = false`, B-MX550-SLOW-MODE),
`infr tune check --dev Vulkan1` on six models, the default against both on:
Qwen3-0.6B, Llama-3.2-1B, Qwen3.5-0.8B and ERNIE-4.5-0.3B (Q4_K_M and F16) pass
every row, the `gpu` configuration closer on every changed check but Qwen3.5's
prefill `logit_dev_max` (0.01306 to 0.0139, bound 0.027); gemma-3-1b-it Q4_K_M
fails its `gpu` and `gpu-ub32` rows, "gpu prompt 1 prefill: KL 1.1933e0 at
position 13 over 5.2000e-1", mean KL 0.1081 over 0.027 and top-k cosine 0.604233
under 0.710600, against the default's 0.3724, 0.02006 and 0.8679, which pass.
Its float configurations pass with both on. That is the int8 mix of
B-KQ-FMA-GEMM-UNVERIFIED, now seen on the MX550 too, so no row takes
`gemm.kq_fma` there. `gemv.kq_fma` alone (decode only, prefill left on int8) is
on there since 2026-11-30 by the device row `nvidia-mx550-gemv-kq-fma`: the tg64
figures are in `perf/devices/mx550.md`, every row passing, the moved checks in
its evidence and the CHANGELOG. gemma-3's decode moves away with it whether or
not its other formats stay on int8: with every decode format off int8 its
`gpu-ub32` `topk_cos_min` read 0.953 against 0.946 with the row alone, and tg64
fell against the default in the same run, so that drift is the f32 GEMV's, not a
mix; the tuning table has no scope finer than a device, so the row cannot leave
gemma out.

- **The greedy check compares no chain on this device's float runs.** Where the
  splitter arms during a generation, `chain_verdict` names the run under
  not-exercised instead of comparing a chain, so the chained decode goes
  unchecked on the MX550's float configurations
  (`docs/testing/gpu-tolerance.md`, "The greedy check"). Two ways to close it: a
  forward fast enough not to arm the splitter (above), or a chain that splits
  across submits.

### B-P2P-CROSS-DRIVER — dma-buf sharing across Vulkan drivers is refused; evidence for an upstream report (2026-11-30)

**Kind:** driver interop defect, worked around; not reported upstream.
`p2p_import` (`crates/infr-vulkan/src/p2p.rs`, `import_same_driver`) refuses an
export from a device on another Vulkan driver, so every multi-GPU transport
stages through host RAM on a mixed pair. Seen on the Linux laptop (Intel(R)
Graphics (RPL-U), Xe-LP, on Mesa ANV 26.3.1-arch1.3; NVIDIA GeForce MX550 on the
proprietary driver 620.73.04; kernel 7.3.6-arch1-1), with a 1 MiB dma-buf
export, a `p2p_import` on the other device (which succeeds, as does
`vkGetMemoryFdPropertiesKHR`), then a `copy_buffer` from the import, each
direction in its own process:

- **NVIDIA VRAM exported, ANV imports:** the copy loses the Intel device. ANV
  prints "intel: the execbuf ioctl keeps returning ENOMEM" and dumps the batch's
  BO list, the imported BO among them; the kernel log shows nothing.
- **ANV memory exported, NVIDIA imports:** no error, but the bytes read back
  wrong: 498265 of 1048576 differ, and the wrong ones read as zero.

The repro is `p2p_external_memory_probe`
(`crates/infr-vulkan/tests/interconnect_probe.rs`) with the refusal disabled. It
runs both directions in one process, so the second reports the Intel device
already lost; the per-direction results above came from a throwaway test that
ran one direction per process. Before the refusal,
`ep_matches_single_device_synthetic` lost the device the same way; with it, the
test passes there on the host-bounce transport, and `p2p_external_memory_probe`
asserts that every run on a mixed pair ends in the refusal at import.

What would let us lift it for a pair: both directions moving verified bytes
across repeated copies, in separate processes, on a named driver pair and
version, through `p2p_external_memory_probe`. Then an allow-list keyed on the
two driver ids (and a minimum version, if a fix lands in one) in place of
same-driver only. Same-driver pairs are still allowed to share memory, and are
verified only where the multi-GPU tests have run on them.

### B-SHARED-VK-FOLLOWUPS — loose ends of the shared `VkInstance` (2026-11-30)

**Kind:** review findings outside the shared-instance change; not fixed.

- The comment on `unsafe impl Send/Sync for VulkanShared` says the handles are
  safe "when accessed through our Mutexes"; the instance (`SharedVk`) is now
  shared with no mutex, so the comment no longer says why the impls are sound.
- With one instance for the process, whether a GPU that appears after it was
  created gets listed depends on the loader re-enumerating physical devices on
  that instance. Not checked on any driver.
- `many_backends_keep_their_device`
  (`crates/infr-vulkan/tests/many_backends.rs`) matches the device by name, not
  UUID, so two identical GPUs would pass as one.
- On RADV (Raphael iGPU, Mesa 25.3.5) the shared instance makes a small usage
  lag after a backend is dropped show up more often. RADV lagging this process's
  frees predates it (B-GUARD-POOLED; B-ANV-UMA-BUDGET-GUARD, "Back-to-back
  opens"), but linux-9060xt-infr's probe (2026-11-30) saw the dropped backend's
  52 MiB still counted at the next backend's first reading in 4 of 5 runs with
  the shared instance, gone 100 ms later, against one 4 MiB blip in 5 runs on
  `main`. That broke
  `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`, whose `fill_to`
  now settles the room it sizes on (`infr_testkit::settle::settled`). With it,
  the test passed 11 of 11 isolated runs there, and the settle saw a first
  reading 64 to 70 MiB below the settled room in 9 of them (linux-9060xt-infr,
  2026-11-30). The library does not settle: settling the budget once in
  `VulkanBackend::new_with` after a backend of the same device was dropped would
  cover every caller, where B-TOL-DROP-LAG's options cover only
  `tolerance::gate`; or leave it, since it fails toward less room.

### B-PROF-METAL-TAPE — check Metal's replay-tape notice on a Mac (2026-11-29)

**Blocked on:** a Mac. `replay_tape` and `execute_graph_chain` in
`crates/infr-metal/src/exec/replay.rs` now call
`infr_core::prof::note_untimed_replay` under `prof.metal_device_time=flush`
(through `note_flush_replay`), written blind. Check on a Mac that a decode run
with `INFR_PROF_OPS=1` and `--set prof.metal_device_time=flush` logs the notice
once and counts the replayed forwards in the exit report. The notice's wording
is Vulkan's ("carries no timestamps ... not timed; set INFR_SEAM_REPLAY=0 to
time them"); on Metal the replayed tokens' ops are not timed either, but the
recorded token IS attributed, so "attributed to one token" would be more exact.
`note_untimed_replay` takes only a replay count, no reason, so a Metal wording
needs a variant in `infr-core`'s `prof` module and `infr-prof-rt`.

Not traced: the reused notice says `INFR_SEAM_REPLAY=0` times the dispatches. On
Metal that variable steers only the runner, and whether Metal's own tape is then
avoided depends on `replay_fp` changing per token.

### B-PROF-SWEEP-OUT — a mixed `compare --sweep` overwrites the last child's `prof.out` (2026-11-30)

**Kind:** defect, found by reading in review; not fixed, not reproduced (no
diffusion-gemma model was run). `infr compare` measures ordinary models through
`infr bench` children, which inherit `INFR_*` and the `--set` flags, so each
writes its own exit report to the same `prof.out`. `runs_a_model` in `infr-cli`
leaves `compare` unarmed for that reason, but `ModelBench::dg_infr` arms the
parent under `prof.ops` for its in-process diffusion-gemma run. In a `--sweep`
that mixes a diffusion-gemma model with ordinary ones, the parent is therefore
armed while children also write, and its `report()` at exit (`write_json` opens
the path with `File::create`) replaces the last child's profile with the
parent's. Mostly not new: before the exit-report arming, a parent with any timed
rows (the diffusion-gemma run's) already wrote the JSON over the children's.
Options: give each sweep child its own `prof.out` path (for example the
configured path with the model's short name added, passed through
`--set prof.out=…` in `bench_command`), or document that a mixed sweep's
`prof.out` holds the parent's report and profile the ordinary models in a
separate run.

### B-RDNA4-I8CM-LAYOUT — the int8 coopmat GEMMs on RDNA4: built, off by default, unverified on the AMD Windows driver (2026-11-30)

**Kind:** follow-up of a landed fix. "feat(vulkan): run the int8 coopmat GEMMs
on gfx12's layout" made the layout probe classify RDNA3's interleaved and
gfx12's blocked accumulator layouts and gave every int8 coopmat GEMM a `_gfx12`
build. Verified: op parity and the tolerance gate with the tier forced on, on
the RX 9060 XT under RADV 25.3.5; RDNA3's SPIR-V byte-identical; the RX 7900
XTX's probe still picking the RDNA3 layout under the AMD Windows driver.

Left open:

- **The AMD Windows driver on RDNA4** has not run the new probe or the `_gfx12`
  builds; no Windows RDNA4 box is running (windows-9060xt-infr stopped
  2026-11-29). The row `amd-proprietary-rdna4-i8cm-kq-off` keeps the K-quant
  tier off there until it has.

**Decided 2026-11-30: it stays off under RADV.** It is off by default on RDNA4
(the Q8_0 tier behind `INFR_I8_COOPMAT=1`, `gemm_i8cm_kq.enabled` off under
RADV), and the measurement gives no reason for a row turning it on. RX 9060 XT
(Vulkan0), Mesa RADV 25.3.5, `main` at `5ac0d13f`, Qwen3-1.7B Q4_K_M,
`INFR_DEV=Vulkan0 infr bench <model> -p 2048 -n 0 -r 10`; A the default, B
`INFR_I8_COOPMAT=1 INFR_TUNE=gemm_i8cm_kq.enabled=true` (B's log reads "int8
coopmat: accumulator fragment layout verified on this driver as gfx12 blocked");
order A B B A A B B A, each run started once the junction was below 50 °C (46–49
°C at each start), 1-min load 0.09–0.62, no other job (linux-9060xt-infr):

| Variant     | pp2048 t/s, the four runs      | Mean   |
| ----------- | ------------------------------ | ------ |
| A, i8cm off | 7896.1, 7885.1, 7880.3, 7881.4 | 7885.7 |
| B, i8cm on  | 7942.2, 7936.7, 7932.8, 7936.5 | 7937.1 |

B is +0.65% and higher in every pair. The junction read 64–68 °C after each run,
and sclk 2569–2583 MHz after the A runs against 2637–2642 MHz after the B runs,
about 2–3% higher. So the +0.65% cannot be told apart from a clock difference
between the arms, and at most about +0.7% does not earn a default-on row; it
stays off. The tolerance gate is not what holds it back: B-RDNA4-UNMEASURED's
`gpu_seam_tolerance` run with the tier forced on ("The int8 coopmat GEMMs' gfx12
builds") passed 13 of 14, the one failure a VRAM-budget refusal unrelated to the
tier. What would decide it: an A/B at pinned clocks, or many more pairs.

The earlier pp512 `-r 3` ABBA on the same build is superseded. It read sclk at
only 1302–1519 MHz after each run, at a 1-min load of 0.86–0.94, so it cannot
separate clock ramping from the tier (see `docs/perf/benchmarking.md`); in it B
was slower in all four pairs, by about 7% on average (A 6878.8, B 6380.2 t/s).

### B-AMDWIN-Q4K-GEMV — the float Q4_K decode GEMV runs far below bandwidth under the AMD Windows driver, on RDNA3 and RDNA4 alike (2026-11-29)

**Kind:** measured for one kernel; whether model decode pays it is not known,
and the fix is open.

Recorded in `docs/perf/vulkan-decode.md`, "The float Q4_K GEMV under the AMD
Windows driver".

To do, in order:

1. **Done 2026-11-30: the bench is honest.** Every `decode_gemv_bw` column pins
   its route and asserts the kernel it built, and the int8 decode path is its
   own column. On the RX 7900 XTX under the AMD Windows driver, `172803d2` plus
   that change, 3 runs under `agent-lock perf` (owner away, no other job), the
   Q4_K means in GB/s against a `bw_scan` of 874.5:

   | Shape   | tree | RM4 | `reg` (default) | `dbuf` | int8 |
   | ------- | ---- | --- | --------------- | ------ | ---- |
   | q       | 407  | 481 | 399             | 452    | 543  |
   | k/v     | 334  | 303 | 315             | 348    | 369  |
   | qkv-fus | 443  | 517 | 442             | 540    | 586  |
   | o       | 412  | 477 | 404             | 455    | 538  |
   | gate+up | 492  | 682 | 497             | 661    | 779  |
   | down-q4 | 198  | 601 | 292             | 539    | 703  |

   A decode profile of Qwen3-1.7B Q4_K_M on the same card
   (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 infr bench -p 0 -n 64 -r 3`, 464.8
   t/s) ran every GEMV on the int8 `native_mmv_mrow_*` kernels, so on a device
   with an int8 dot model decode does not pay the float gap. The float default
   (`reg`) is at or near the bottom of the float kernels at every shape, and RM4
   (bit identical to tree) or `dbuf` beat it by up to 2x: that matters wherever
   decode has no int8 path, which includes plan 20's reference tier
   (`device.i8_dot` off). Choosing the float default per device is plan 20 S2/S8
   work (rank by accuracy first, then speed), and needs the same columns under
   RADV on both AMD cards: the RX 9060 XT's are below; the RX 7900 XTX's are
   still owed.

   **The same columns under RADV, RX 9060 XT.**
   `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --locked --test decode_gemv_bw -- --ignored --nocapture --test-threads=1`
   at `main` `5ac0d13f` (the honest bench is `f895c2ed`), device "AMD Radeon RX
   9060 XT (RADV GFX1200)", Mesa 25.3.5, 3 runs back to back with no other job,
   1-min load 0.72–0.89 and junction 48–59 °C at the runs' starts
   (linux-9060xt-infr). Means of 3 in GB/s, with the range where the runs spread
   by more than 3 GB/s; `-` is a column with no build for that dtype. `bw_scan`
   (2048 MiB, the same card and driver, 3 runs on 2026-11-29 at a 1-min load of
   4.68) peaked at 308.2, 313.3 and 304.4 GB/s, 308.6 on average.

   | Shape   | tree          | RM2 | RM4 | SG2           | SG4 | SG8 | `reg` | `sg` | `dbuf`        | `wg128` | int8          |
   | ------- | ------------- | --- | --- | ------------- | --- | --- | ----- | ---- | ------------- | ------- | ------------- |
   | q       | 252           | 259 | 224 | -             | -   | -   | 249   | 250  | 233 (229–236) | 254     | 232           |
   | k/v     | 180           | 189 | 163 | -             | -   | -   | 188   | 189  | 170 (168–173) | 169     | 141 (138–147) |
   | qkv-fus | 268           | 271 | 254 | -             | -   | -   | 266   | 266  | 254           | 269     | 249 (246–253) |
   | o       | 253           | 259 | 223 | -             | -   | -   | 249   | 250  | 232 (229–236) | 255     | 233           |
   | gate+up | 300           | 302 | 295 | -             | -   | -   | 300   | 300  | 294           | 300     | 297           |
   | down-q4 | 251           | 281 | 250 | -             | -   | -   | 271   | 271  | 266           | 279     | 279           |
   | down-q6 | 189           | 186 | 181 | 177           | 169 | 157 | -     | 186  | -             | -       | 285           |
   | v-q6    | 154           | 151 | 139 | 141           | 124 | 98  | -     | 155  | -             | -       | 168 (163–170) |
   | v2k-q6  | 146           | 133 | 132 | 140 (138–143) | 133 | 117 | -     | 134  | -             | -       | 171 (168–173) |
   | o2k-q6  | 173           | 161 | 160 | 159           | 149 | 131 | -     | 162  | -             | -       | 195           |
   | o-q6    | 182           | 177 | 173 | 171           | 165 | 152 | -     | 177  | -             | -       | 245 (242–250) |
   | lm_head | 278           | 284 | 294 | 279           | 294 | 286 | -     | 283  | -             | -       | 303           |
   | q-iq4   | 205           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | k/v-iq4 | 163           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | qkv-iq4 | 213 (198–220) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | o-iq4   | 174 (144–192) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | g+u-iq4 | 147 (141–153) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
   | dn-iq4  | 137           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |

   Q4_K under RADV is near bandwidth, and its ranking is the reverse of the AMD
   Windows driver's:

   - The best float column is at 84–98% of the 308.6 GB/s peak on every Q4_K
     shape but k/v (2 MiB, 61%). RM2 (bit identical to tree) is the fastest
     float column on every Q4_K shape but k/v, where it ties `sg` (189.3 each):
     1–5% over tree, +12% on down-q4 (281 against 251), and 0.5–4% over the
     `reg` default.
   - The int8 column is slower than RM2 on every Q4_K shape, by 1% on down-q4 to
     25% on k/v (141 against 189); against tree it is slower on all but down-q4,
     by 22% on k/v. RM4 is the slowest float column on q, k/v, o and down-q4; on
     qkv-fus and gate+up `dbuf` is lower, by 0.3 and 1.7 GB/s. On the RX 7900
     XTX under the AMD Windows driver above, int8 was the fastest column on
     every shape and RM4 beat `reg` two-fold on down-q4 (601 against 292).
   - So the best decode kernel is per driver: plan 20 S2/S8's per-device
     ranking, not one default.

   A decode profile on the same card and build
   (`INFR_DEV=Vulkan0 INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 infr bench Qwen3-1.7B-Q4_K_M -p 0 -n 64 -r 1`,
   one profiled run, tg64 123.8 t/s with `INFR_PROF_OPS=1` on, load and
   temperature not recorded) runs every Q4_K and Q6_K decode GEMV on the int8
   mrow kernels. Its per-op report (400.3 ms device total) has
   `native_mmv_mrow_q4k_m4` at 32.80%, `native_mmv_mrow_q4k_m4_res` at 11.97%,
   `native_mmv_mrow_q6k_m4` at 14.47% and `native_mmv_mrow_q6k_m4_res` at 9.31%,
   and `quant_q8` at 6.48%. So on this card Q4_K decode takes the int8 path,
   which the bench puts below float RM2. The bench's int8 column accepts any
   `native_mmv_mrow_q4k*` build (the `mmv_*` knobs choose the suffix), so
   whether it ran the `_m4` build the model runs is not in its log.

   Open candidate: a device row choosing the float Q4_K decode path (RM2) for
   RDNA4 under RADV. It is not bit identical to the int8 path, so it needs the
   tolerance gate, and an end-to-end decode A/B, alternated, at a length that
   does not leave the clocks ramping (`docs/perf/benchmarking.md`; tg64 at 124
   t/s is about half a second).

   Q6_K under RADV: already the default. The int8 column wins every Q6_K shape,
   +9% (v-q6, lm_head) to +51% (down-q6) over tree, and Q6_K decode already
   takes `native_mmv_mrow_q6k_m4`. The subgroup builds (the SG2, SG4 and SG8
   columns) lose to tree on every Q6_K shape but lm_head, by up to 36% (SG8 on
   v-q6, 98 against 154); on lm_head all three beat tree (SG2 279, SG4 294, SG8
   286, against 278) but not int8 (303). The `sg` column is a different kernel,
   a `gemv.variant` build, and beats tree on v-q6 (155 against 154) and lm_head
   (283 against 278). That matters only where Q6_K decode takes the float path,
   as in plan 20's reference tier. IQ4_XS is B-IQ4XS-DECODE-GEMV.

2. **Pin the GEMV's subgroup width** (full wave64) on `AMD_PROPRIETARY`, as
   llama.cpp does everywhere; a width knob in `decode_gemv_bw` settles it.
3. **Fewer rows per workgroup on `AMD_PROPRIETARY`** (`gemv.variant` none, RM
   1), per #21043; a tuning row, measured with the honest bench.
4. **Kernel hygiene** in `dqblk`/`dqsub`: `[[unroll]]`, vec4 activation loads,
   both nibbles of a qs word in one lane. Compiler statistics (registers,
   scratch) through `VK_KHR_pipeline_executable_properties` if this driver
   exposes it, or Radeon GPU Analyzer, then the bench. Bit-identical only if the
   summation order stays.
5. **llama.cpp's lane mapping** (16 lanes a superblock, subgroup reduce):
   changes the summation order, so it goes through the tolerance harness.
6. **Tighten the bench's int8 assertion.** `decode_gemv_bw`'s int8 column
   accepts any `native_mmv_mrow_q4k*` build (`Col::runs` matches the stem), so
   it does not assert that it ran the `_m4` build model decode uses. Make it
   name the build the model's `mmv_*` choice would take.

### B-IQ4XS-DECODE-GEMV — IQ4_XS decode on RADV RDNA4 has no measurement since it joined the int8 decode set (2026-11-30)

**Kind:** measured gap, since partly addressed; the RADV re-measurement is owed.
The baselines (RADV on the RX 9060 XT, Mesa 25.3.5, and the AMD Windows driver
on the same card) are in `docs/perf/vulkan-decode.md`, "IQ4_XS decode GEMV
baselines". Since those runs IQ4_XS joined the int8 decode set: `ef20a542` added
the `native_mmv_mrow_iq4xs_{m4,o4_m4}_res` builds behind
`mmv_mw.decode_int8@iq4_xs` (on by default, `docs/kernel-tuning.md`), and
`8bf7adb8` staged its codebook in LDS and fused the header reads, on the RX 7900
XTX under the AMD Windows driver (`docs/perf/devices/rx7900xtx-amdwin.md`).
`decode_gemv_bw` carries IQ4_XS shapes (`q -iq4x`, `k/v-iq4`, `qkv-iq4`,
`o  -iq4`, `g+u-iq4`, `dn -iq4`). Still open:

- Re-run the IQ4_XS columns under RADV on the RX 9060 XT, and read a model's
  IQ4_XS decode profile there, to see whether the int8 path closed the RADV gap
  to Q4_K in the baseline (the earlier RADV Q4_K result was that int8 lost to
  float RM2 on most shapes, so it is not a given).
- If it did not, an RM2 build for IQ4_XS (bit identical to tree, as RM is for
  Q4_K and Q6_K) is the remaining candidate; the int8 path changes the result
  and was held to the tolerance gate when it landed. On the RX 9060 XT under the
  AMD Windows driver (the 2026-12-08 run) Q4_K's RM2 build is below its tree on
  every shape, so an RM2 build for IQ4_XS is unlikely to pay there.
- IQ4_XS's int8 decode builds in `decode_gemv_bw` (unmeasured), for the figure
  model decode gets under the AMD Windows driver on the RX 9060 XT.

### B-RADV-RDNA4-FLASH — RADV's flash prefill dispatch on the RX 9060 XT takes about 40% longer than the AMD Windows driver's on the same kernel source (2026-11-30)

**Kind:** measured gap, cause not investigated. With the row
`radv-rdna4-flash-bm32` RDNA4 under RADV runs `attn_flash_warp_bm32`, the kernel
the AMD Windows driver already ran there (it reports 32 KiB of shared memory),
and still takes about 40% longer per dispatch on the same source. The figures
are in `perf/vulkan-long-context.md` ("Flash prefill per-op profile, Mesa 25.3.5
(2026-11-30)" and "Qwen3-1.7B at depth, RX 9060 XT (2026-11-28/29 bring-up)")
and `perf/devices/rx9060xt-amdwin.md`. The prefill GEMM is within about 6%
across the two drivers. That is the reverse of the Q4_K decode GEMV result
(B-AMDWIN-Q4K-GEMV), where RADV is the faster driver.

First step: compare `attn_flash_warp_bm32`'s pipeline statistics (VGPRs,
scratch, occupancy) as each compiler builds it. Under RADV through
`VK_KHR_pipeline_executable_properties`, or `RADV_DEBUG=shaders` / `ACO_DEBUG`;
on the AMD side through Radeon GPU Analyzer. A register or occupancy difference
there would point at the change to try; equal statistics would send the search
to memory access and scheduling instead.

**RADV half done 2026-12-01** (`perf/vulkan-long-context.md`, "Flash prefill at
depth: what limits the kernel"; build `440c828e`, Qwen3-1.7B pp512):
`RADV_DEBUG=shaderstats` gives `attn_flash_warp_bm32` 256 VGPRs (69 before
scheduling), 128 SGPRs, no spills, 4 subgroups per SIMD and 1880 instructions
(816 VALU, 191 VMEM). Read as an inference: its 31 KiB of shared memory holds
the WGP to 4 subgroups per SIMD, and ACO then takes all 256 VGPRs. The knobs are
not the lever (the figures are in `perf/vulkan-long-context.md`, "The split
count and the tile"). Still to do: the same statistics from Radeon GPU Analyzer
for the AMD Windows driver. The first in-kernel change, skipping the O rescale
for blocks where no row's max moved (CHANGELOG), is measured in
`perf/vulkan-long-context.md` ("Skipping the rescale when no row's max moved");
the read of llama.cpp's `flash_attn_cm1_flip` in the same doc lists the larger
candidates (Q and O in registers, no workgroup barriers in the key loop).

**Rows re-measured on Mesa 26.3.1 (2026-12-07)**
(`perf/devices/rx9060xt-radv.md`, the three 2026-12-07 A/Bs of
`attn_flash.sg_rows`, `attn_flash.force_bm32` and `mmv_mw.decode_int8@q4_k`;
`main` at `7fca4085`, under `agent-lock perf`). All three RDNA4 RADV rows hold:
`radv-rdna4-flash-bm32` puts the 32-row tile ahead by 5.4% at d8192 (4373.74 →
4609.31 t/s) and 7.5% at d32768 (1730.69 → 1860.76), Qwen3-1.7B pp512 with
`attn_flash.sg_rows` off in both arms; `radv-rdna4-flash-sg-rows` is +41.6% and
+77.2% on Qwen3-1.7B at d8192 and d32768, +28.7% and +61.7% on Qwen3-8B; and
`radv-rdna4-q4k-decode-float` keeps float Q4_K decode 1.2% to 2.3% ahead of int8
(tg256, Qwen3-1.7B and Llama-3.2-1B at d0 and d4096). The 40% per-dispatch gap
above was measured on Mesa 25.3.5 and has not been compared again on 26.3.1.

### B-TOL-FLASH-SPLITK — no tolerance-gate run reaches the split-K flash prefill (2026-11-30)

**Kind:** coverage gap, found by reading; the one-split half is not confirmed by
a kernel list. The coopmat flash prefill splits the keys only from
`attn_flash.min_kv` (4096) keys: `AttnSplit::count`
(`crates/infr-vulkan/src/tuning/mod.rs`) returns one split when `kv < min_kv`,
or when the grid is already `full_wg` (1024) workgroups. The gate's prompts are
at most 185 tokens (`gate::PROMPTS`; 180 for the synthetic models), so every
gate run prefills at one split, and the split-K partials and their
`attn_flash_combine` merge over 2 to 8 splits, which Qwen3-1.7B takes at d8192
and beyond, are held only by op tests (the CPU check at a forced four splits,
and `attn_flash_warp_bm32_matches_bm64_bitwise` against the other tile).

Read from `adapter/lower/attention/route.rs` (`flash_geom`), a prefill chunk
takes the flash tier at 64 or more rows with hd 128, a causal mask, the standard
scale, f16 coopmat and a cache that covers the 64-key padded read.
ERNIE-4.5-0.3B and Qwen3-0.6B have hd 128 (their GGUF `attention.key_length`),
so their long prompt (182 to 185 tokens) on the `gpu` and `gpu-float*`
configurations (one default chunk) should take `attn_flash_warp`, or
`attn_flash_warp_bm32` where a row forces it, as `docs/testing/gpu-tolerance.md`
says. `gpu-ub32` (32-row chunks under 8192 keys) does not. The kernel lists
printed by the 2026-11-30 run on the RX 9060 XT under RADV
(`gpu_seam_tolerance_float_runs_build_no_int8_kernel`,
`..._moe_decode_float_reaches_moe_models_only`,
`..._nocoopmat_runs_build_no_coopmat_gemm`) show no `attn_flash*`, but each of
those tests runs prompt 1 (36 tokens) for 4 steps, below the 64-row floor, so
they neither show nor contradict the long prompt's path.

To do:

1. Confirm the one-split path on the card: a `gpu_seam_tolerance_qwen3` run with
   `INFR_TOL_ROWS=1 INFR_TOL_PROMPTS=2` (the long prompt only) prints each
   configuration's kernel list.
2. Give the gate a split-K flash case: a forced configuration that pins
   `attn_flash.splits` (2 and 8) on the long prompt, scored against the same
   rows, reaches the partial-and-combine path at the gate's lengths without a
   4096-token prompt. A prompt past 4096 tokens would test the policy itself, at
   the cost of a much longer CPU reference.

### B-LONG-CONTEXT-PRIORITY — long-context performance is a priority: infr should serve coding agents (owner, 2026-11-29)

**Kind:** priority, agreed with the owner; the work itself is spread over the
entries named below. Coding agents send the longest contexts (tens of thousands
of tokens of code, tool output and history, growing turn by turn), so the
numbers that matter are prefill at 32K to 128K tokens, decode at that depth, and
the time to the first token of each new turn. What is recorded so far is in
`docs/perf/vulkan-long-context.md`.

**What matters most, in the owner's words:** "low latency input processing (fast
prefill) and then good performing decode on output". So the first target is
prefill throughput at depth, the time an agent waits before any output, and the
second is decode throughput at that depth; both are measured and optimized
together, prefill first.

In order:

1. **Measure first (B63).** B63 owns the model matrix at the request's own shape
   (pp35000 plus tg512 at depth 35000, with an `INFR_PROF_OPS` profile). Also
   owed here: CPU prefill at depth and decode at d32768 (`docs/perf/cpu.md`,
   "Decode attention at depth (B108)"), the iGPU for models other than
   Qwen3-1.7B where they fit, and the RX 7900 XTX's per-op profile at depth
   beyond what `docs/perf/vulkan-long-context.md` records (not re-audited which
   models have one); the XTX's cells against llama.cpp are in
   `docs/perf/devices/rx7900xtx-radv.md`. The profile, not the throughput, says
   which ops degrade with depth.
2. **Attention at depth.** B7 (decode at depth: the design still open), the
   split-K and flash prefill policies at long `kv_len`, and B108 on the CPU
   (decode attention at depth). The kernel half of the prefill work is
   `docs/plan/27-attention-at-depth.md` (S3 and S7 not built); what is measured
   is in `docs/perf/vulkan-long-context.md`, "Flash prefill at depth: what
   limits the kernel".
3. **Turn-to-turn reuse.** An agent resends the same growing prefix, so KV
   prefix reuse across requests in `infr serve` decides the time to first token:
   check what is reused today, how far it reaches, and what breaks it.
   **Appending to a long KV cache must be fast** (owner, 2026-11-29): when a
   context is already long and more input arrives, the cost should be the new
   tokens' prefill only (their attention over the cached prefix), never a
   recompute, re-upload, re-quantization or copy of the cached prefix. Measure
   the append cost against the prefix length (e.g. 1K new tokens on 8K, 32K and
   longer prefixes) and find any step that scales with the whole cache.
4. **Memory.** The KV cache at long context (formats, the q8/q4 V variants'
   accuracy rows, plan 15's disk tier, plan 05's streaming) so the longest
   context fits the device.

Accuracy rules still apply: a long-context speedup is held to the tolerance gate
and to the deep-context tolerance tests (`-E 'test(gpu_deep_tolerance)'`).

### B-LONG-CONTEXT-AUDIT — what grows with depth on the Vulkan prefill-at-depth path (2026-11-30)

**Kind:** findings from a read-only audit of the path a prefill chunk takes onto
a long KV cache (prompt continuation and `infr bench -d`), for
B-LONG-CONTEXT-PRIORITY items 2 and 3. The audit ran nothing; items 1 and 3 were
measured afterwards, and each item says how sure it is. Ranked by likely effect
on long-context wall time. The deep-context tolerance check measures what this
costs in accuracy: B-DEEP-TOLERANCE-GAPS has the distances that grow with depth
(Qwen3 on the q8 cache above all), B-DEEP-IGPU-FLOAT the iGPU's deep-prompt NaN
(the AMD Windows driver's `tanh`, not attention).

1. **A quantized KV cache is dequantized in full on every chunk, in every layer
   (read, certain).** In `adapter/lower/attention/route.rs`, a Q8_0 side takes
   the f16 prepass whenever `rows > 1` (`deq_k`/`deq_v`), and the scratch
   (`kvdeq_k`/`kvdeq_v`, `deq_rows` in `adapter/lower/attention/record.rs`)
   covers the whole cached prefix up to `kv_len`. Other quant formats do the
   same unless the coopmat-only `flash_dequant` path takes them; the non-coopmat
   `nc_fa` kernel reads f16 only, so it always pays. Appending N rows to a cache
   of depth D therefore costs work in D every chunk, so a long prompt's total
   grows as D²/ubatch: exactly the re-quantization of the cached prefix the
   owner ruled out for appends. A q8_0 KV cache, which a user sets to fit a long
   context, pays it. Fix direction: attention kernels that read the quant cache
   directly (as `flash_dequant` does for coopmat), or a persistent f16 shadow of
   the prefix updated only for new rows where memory allows; either is held to
   the tolerance gate at depth. **Measured 2026-11-30, smaller than this item's
   rank implied** (`docs/perf/vulkan-long-context.md`, "The Q8_0 KV dequant
   prepass at depth"). It grows with depth and with the number of chunks, so it
   matters more for long prompts cut into small chunks (an iGPU's 128-row
   ubatch, serve's parallel cap) than here; attention (item 3) dominates first.
2. **`attn_nc_fa` has no split over the KV length:** recorded in
   `docs/perf/vulkan-long-context.md`, "The non-coopmat flash prefill has no KV
   split".
3. **The coopmat flash prefill on the RX 9060 XT under the AMD Windows driver is
   held to its 32-row tile (read, certain).** The audit and the RADV decline of
   a 64-row tile are in `docs/perf/vulkan-long-context.md`, "The 64-row coopmat
   flash tile under the AMD Windows driver". The RX 7900 XTX's fix
   (`attn_flash_own_bm32`, `attn_flash_sg`, `attn_flash.gqa_fold`, the
   `amd-proprietary-rdna3-flash-*` rows) is in the same doc, "The flash tier at
   depth (2026-12-03): what pp8/pp16 were missing", and in
   `docs/plan/27-attention-at-depth.md`. Open: RDNA4 under the AMD Windows
   driver is unmeasured for the accumulator-O build (`attn_flash.row_own`),
   `attn_flash.sg_rows` and `attn_flash.gqa_fold` (`table.toml` has no
   `amd-proprietary-rdna4-flash-*` row), and the test-only `attn_flash_reg` BR64
   build against bm32 is not measured.
4. **The coopmat `nonfa` tier materializes the whole score matrix per chunk
   (read, certain; cost likely).** For hd ≠ 128 (gemma, qwen35) and windowed
   layers, `attention_prefill_nonfa` computes `[mpad × kv_pad]` scores including
   keys outside the causal or window range (masked only in softmax), writes and
   rereads them in f32 (the softmax overwrites them with f16 P), and allocates a
   larger tile (`nonfa_s`) each chunk. A window layer on a full-context cache
   therefore pays for the whole depth. A flash kernel for hd 256, or limiting
   the QK pass to the window, is the candidate.
5. **The submit splitter caps a reset-prone device's learned rate (read, likely;
   modest).** In `work.rs`, `max_prior_gain` bounds a learned rate to a multiple
   of the prior, so Raphael's `nc_fa` estimate stays far above its measured cost
   and a d32K chunk is cut into more submits than its budget needs; the
   attention FLOP tag also ignores the sliding window, so window layers' piece
   counts grow with depth while their work does not. Inside the timed figures
   already, and not part of any extra depth-fill wall time.
6. **Fixed host work per chunk (read, certain; small).** The runner rebuilds and
   compiles the graph and re-records the forward per chunk, allocates its
   internal buffers fresh with a zero-fill submit and wait, and blocks at the
   end; milliseconds per chunk, visible on a discrete GPU at small ubatch
   (serve's parallel cap) more than on an iGPU. At `max_new == 0` the decode
   replay plan is still built after prefill.

No correctness defect was found on this path: chunk positions, RoPE offsets, the
causal end and window masks at chunk boundaries, and ring-cache clamping were
read and agree. Not read: the `attn_flash_warp*`, `attn_partial*` and combine
kernel internals, the KV store kernels, serve's prefix reuse, the pager paths,
and Metal and CPU.

### B-UNTESTED-HW-KERNELS — research kernels and math paths for hardware we do not have (asked by the owner, 2026-11-29)

**Kind:** research, then deferred work. Not started; to be picked up after plan
20's reference path is fully implemented (its S12), so every new fast path has a
reference to be ranked against.

Survey which kernels and math paths infr does not support yet for hardware no
maintainer has: what each vendor's Vulkan driver exposes and what llama.cpp
(`ref/llama.cpp`) and other engines use there. **First priority: NVIDIA and
Intel discrete GPUs** (the owner's example). Candidates to check, none read or
measured yet: NVIDIA (tensor-core coopmat shapes, `VK_NV_cooperative_matrix2`,
int8 dot on Turing and later; the `nvidia-rtx2080ti` fixture has no gate run),
Intel Arc / Xe-HPG and Xe2 (XMX through coopmat, the `intel-arc-a770-anv`
fixture), AMD RDNA4 WMMA and fp8, CDNA (MFMA, on CDNA/MI-series only per
llama.cpp's `ggml-cuda/common.cuh`; no maintainer has one), Apple through
MoltenVK, mobile GPUs (Adreno, Mali), and data types the backend lacks on any
device (fp8, bf16 coopmat, native int4). For each: the capability check, the
kernel or tile it would take, its accuracy class, and how a user with that
hardware would test it (`infr tune check`, a tolerance row, a contributor row in
`crates/infr-vulkan/src/tuning/table.toml`).

The aim is fast kernels ready for testing by users with that hardware, or for us
once we have it: each lands behind a tuning parameter that is off by default, so
the reference stays the default on that device until a row with gate evidence
turns it on.

### B-RDNA4-NEW-MATH — use RDNA4's new math on the RX 9060 XT (2026-12-01)

**Tag:** vulkan · amd · **Assigned:** the Linux RX 9060 XT session, after its
attention-at-depth measurement (B-LONG-CONTEXT-PRIORITY step 1). **Kind:**
queued work, owner decision 2026-12-01. The one-writer rule for opt-in kernels
(its FP8 kernels too) now lives in `B-NEXTGEN-VULKAN-CAPS`.

RDNA4 adds math RDNA3 lacks (the card reports `VK_EXT_shader_float8` with FP8
cooperative matrices, native bf16 cooperative matrices, and faster matrix units
per CU), and almost none of it is in use. In order:

1. **The int8 cooperative-matrix K-quant tier** (`gemm_i8cm_kq`, its gfx12
   build): measured on RADV at +0.65% and left off (B-RDNA4-I8CM-LAYOUT). Re-
   measure at depth (pp512 at d0, d8192 and d32768) and on the deep tolerance
   check, and decide by the depth rule. Also find why on RADV the `gpu` (Int8)
   prefill gives exactly the `gpu-float` figures in the deep check: whether any
   int8 prefill kernel runs on RDNA4 there. Under the AMD Windows driver the
   tier has never run (B-RDNA4-UNMEASURED below); that needs a Windows RDNA4
   box.
2. **The bf16 cooperative-matrix GEMM** (`INFR_BF16_COOPMAT`, the `-DBF16CM`
   build of `native_gemm_warp`): never validated on RDNA4 hardware. Correctness
   first (its parity tests), then speed against the f16-operand path on bf16
   models.
3. **FP8 kernels** (`VK_EXT_shader_float8`, FP8 cooperative matrices): build
   kernels that use them, so they can be tested on this hardware (owner,
   2026-12-01). Start with the most promising site (an FP8 cooperative-matrix
   prefill GEMM with FP8 activations, or an FP8 KV-cache format with its
   attention read), each behind its own tuning parameter and off by default,
   with correctness tests, speed at depth and shallow, and accuracy against the
   CPU reference on the short and deep checks. FP8 is a new data type: plan 23
   gives it its own class. **Scoped 2026-12-06:** the FP8-activation prefill
   GEMM already exists: `gemm_f8cm.enabled` (`native_gemm_f8cm_q8_0`, plus its
   `-DUSE_CM2` and `-DPREPACK` builds) quantizes the activations to E4M3 per row
   through `quant_f8_row` and multiplies on FP8 cooperative matrices; what it
   lacks is validation and measurement on the card. The FP8 KV cache does not
   exist, and it is a multi-slice plan, not a kernel: a new `DType` variant in
   `infr-core`, `parse_kv_dtype` (`INFR_KV_TYPE_K` / `INFR_KV_TYPE_V`) accepting
   it, the KV store path writing E4M3, the CPU reference attention over it so
   the seam and the tolerance harness have something to score against, and the
   Vulkan attention reads (dequant prepass or in-flash decode, decode and
   prefill). Write it as a plan under `docs/plan/` before any kernel.

Each lands under the keep-kernels rule: a correct kernel behind its tuning
parameter, on by default only where it wins.

### B-RDNA4-UNMEASURED — what is still unmeasured on an RDNA4 card now that it has its own bucket (2026-11-29)

**Tag:** vulkan · amd · **Blocked on:** gate runs on the RX 9060 XT

RDNA4 resolves as `DeviceArch::AmdRdna4` (`caps::device_architecture`, keyed on
`VK_EXT_shader_float8`). A driver too old to advertise that extension still
classifies an RDNA4 card as `AmdRdna3`, as upstream does. Rows in
`crates/infr-vulkan/src/tuning/table.toml` that name `AmdRdna4`:
`amd-proprietary-rdna4-i8cm-kq-off`, which keeps the int8 coopmat K-quant GEMM
off under the AMD proprietary driver; `amd-proprietary-rdna4-wddm-budget-90`,
which raises the WDDM budget cap there; `radv-rdna4-flash-bm32`, which holds the
coopmat flash prefill to its 32-row tile under RADV (B-RADV-RDNA4-FLASH);
`radv-rdna4-flash-sg-rows`; and `radv-rdna4-q4k-decode-float`, which takes Q4_K
decode off the int8 GEMV under RADV (measured on the RX 9060 XT,
`CHANGELOG.md`). Otherwise an RDNA4 card gets the generic defaults, except that
under the AMD proprietary driver (Windows and amdgpu-pro) the driver-wide row
`amd-proprietary-split-k` still applies: it matches on vendor and driver only,
was measured on an RX 7900 XTX, and stays as plan 20 decides until it is
measured on RDNA4.

The int8 coopmat accumulator layout probe found the gfx12 layout on the RX 9060
XT under Mesa RADV 25.3.5: component `i` of lane `l` holds row `8*(l>>4) + i`,
where RDNA3 holds row `2*i + (l>>4)`. The AMD Windows driver 2.0.416 refused the
old probe, which assumed RDNA3's layout, at the same element ((1,0) read back as
129, expected 17). The int8 coopmat GEMMs now have a `_gfx12` build per kernel
that the probe's result selects (`caps::I8cmLayout`), so the probe arms the tier
on RDNA4; it stays off by default there, under RADV because a measurement put it
at +0.65% (B-RDNA4-I8CM-LAYOUT), under the AMD Windows driver because it has not
run there. An RDNA4 card whose driver predates `VK_EXT_shader_float8` classifies
as `AmdRdna3`, so under the AMD proprietary driver `amd-proprietary-i8cm-kq`
would turn the K-quant GEMM on for it, in the gfx12 build.

What is confirmed: the RX 9060 XT advertises `VK_EXT_shader_float8` with
`shaderFloat8` true under Mesa RADV 25.3.5 and under the AMD Windows driver
2.0.416. Each item below is unmeasured on it except where the item says what was
run:

- **The probe on hardware.** The bucket rule is unit-tested over synthetic
  probes (`caps::tests::float8_separates_rdna4_from_rdna3`) and the
  `rx9060xt-radv` fixture states the arch rather than probing it. A run on the
  card should show `AmdRdna4` in the startup banner and in `infr tune show`,
  under RADV and under the AMD Windows driver.
- **Cooperative-matrix trust under AMD's drivers.** The proprietary and AMDVLK
  drivers' coopmat enumeration is believed on RDNA4 as on RDNA3 (llama.cpp does
  the same); the int8 layout probe above is the only coopmat dispatch recorded
  on an RDNA4 card under them.
- **The int8 coopmat GEMMs' gfx12 builds.** Run on an RX 9060 XT (Vulkan0), Mesa
  RADV 25.3.5, Linux, on this change's builds, with `INFR_I8_COOPMAT=1` and
  `INFR_TUNE=gemm_i8cm_kq.enabled=true`:
  - Op parity:
    `cargo nextest run -p infr-vulkan --release --features parity --run-ignored only`
    on `i8cm_kq_matches_its_decomposition`,
    `i8cm_q8_0_matches_its_decomposition`, `i8cm_matches_resident`,
    `streamed_narrow_q4k_takes_the_resident_gemm_on_coopmat` and
    `streamed_breaching_weight_keeps_the_gemv` gave "5 tests run: 5 passed". The
    Q8_0 test reported the `Gfx12Blocked` build, and the streamed test built
    `native_gemm_i8cm_q4k_m_gfx12`.
  - The init log reads "int8 coopmat: accumulator fragment layout verified on
    this driver as gfx12 blocked (row = 8\*(lane>>4) + i)".
  - `gpu_seam_tolerance` (reference cache on) gave "14 tests run: 13 passed, 1
    failed". The forced runs built `native_gemm_i8cm_q4k_m_gfx12`,
    `native_gemm_i8cm_q6k_l_gfx12` and `native_gemm_i8cm_q6k_m_gfx12`. The one
    failure, `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`, was
    refused with "VRAM budget exceeded … 15.67 GiB already in use": a 16 GB
    drop-lag VRAM refusal, where a forced run opens while the previous backend's
    freed memory is still counted. It also fails intermittently on main without
    i8cm: on main f8ab22a0 the same test failed 2 of 3 back-to-back runs on this
    card.
  - Timing: the alternated pp2048 measurement in B-RDNA4-I8CM-LAYOUT put the
    tier at +0.65% under RADV, too little for a default-on row, so it stays off
    there. It replaces one unalternated pp512 run under CPU load (5849.7 t/s on,
    6317.6 off), which was not a measurement.

  Still owed: the probe's raw readback under the AMD Windows driver, and timing
  under it.

- **The tolerance gate.** Two runs on an RDNA4 card, both with the reference
  cache mode `on` (the default), and `docs/testing/gpu-tolerance.md` records
  only the second (moved there on 2026-12-15):
  - RADV: the `gpu_seam_tolerance` run in the item above.
  - The AMD Windows driver: "windows-9060xt-infr: the 2026-11-28/29 bring-up
    gate runs" in that doc has the RX 9060 XT's `gpu_seam_tolerance` run under
    AMD proprietary 26.11.2 (driverVersion 2.0.416) at `d82a7611`:
    `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
    `gpu_seam_tolerance_moe` skipped the whole test without `ernie-21b-moe`.
    That build predates the RDNA4 bucket, so the card ran as `AmdRdna3`; no gate
    run under this driver has used the current classification.
- **The f8 and bf16 feature bits and tiers.** `crates/infr-vulkan/src/vkext.rs`
  supplies the `VK_KHR_shader_bfloat16` and `VK_EXT_shader_float8` feature
  structs ash 0.38 predates; `caps.bf16` / `caps.f8` mean extension and feature
  bit, the coopmat tiers also require `shaderBFloat16CooperativeMatrix` /
  `shaderFloat8CooperativeMatrix`, and both are enabled on the device when their
  tier is live. Only the raw `sType`/`pNext` chaining is tested
  (`vkext::tests::raw_chaining_matches_ash`, on RDNA3, which advertises neither
  extension). The first check on the card, that `create_device` succeeds with
  those features enabled (enabling a bit the device reports false fails device
  creation; the `enable` constructors ask only for bits the query returned), is
  not recorded. Until the tiers run, the `coopmat_bf16` and `coopmat_f8` tiers
  are correct by compile-time claim only.
- **llama.cpp's RDNA4-specific choices**, none ported: the `q_in_regs` occupancy
  pad for flash attention at `hsk > 256`, the formats it keeps off the int8
  coopmat matmul on RDNA4 (Q4_1, Q5_1, Q4_K, Q5_K), the default row count it
  keeps for Q3_K, Q5_K and IQ4_XS decode under the AMD proprietary driver, and
  the strided raw-KV flash path it turns off on RDNA4. Each would be a tuning
  row with gate evidence, measured on the card (B-UNTESTED-HW-KERNELS).

### B-CI-PR-SCOPE — scope pull request CI runs to the jobs a change needs (asked by the owner, 2026-11-28)

**Kind:** planned change, not started. A pull request runs every CI job,
whatever files it touches. Run only the jobs whose inputs changed, judged from
the pull request's changed files.

- **What exists:** two workflows. `.github/workflows/ci.yml` runs on pushes to
  `main`, `v*` tags, every `pull_request` and `workflow_dispatch`, with no path
  filter on any trigger or job. Its jobs: `fmt`, `clippy` (a matrix over
  operating systems), `docs`, `audit`, `test` (a matrix), `cpu-goldens`,
  `build`, `metal-check`, `linux-arm-check`, `macos`, `windows-smoke`, then
  `dist` (skipped on pull requests) and the publish jobs, whose
  `publish-github-release` `needs` the build and test jobs and runs only on a
  `v*` tag push. The only `if:` conditions are on tags and on the event type,
  never on paths. `.github/workflows/cron.yml` runs `deny` and `miri` weekly and
  on dispatch.
- **How, without a new dependency:** a first job lists the pull request's
  changed files against its base (`git diff --name-only`) and maps them to the
  jobs that need them, and the other jobs read its outputs in their `if:`.
  Changes to `.github/`, `Cargo.lock`, a `Cargo.toml` or the toolchain pin
  select everything. In this workspace a changed crate under `crates/` selects
  its reverse dependencies too (`cargo metadata` gives the graph). A docs-only
  change (`docs/`, `*.md`) needs only the markdown check, if one is added. A
  path-filter action such as `dorny/paths-filter` would be a new dependency,
  which is the owner's call.
- **Keep:** pushes to `main`, tags and scheduled runs still run everything. A
  skipped job says why in the run summary rather than passing silently. A job
  skipped by `if:` reports as skipped, so required checks and the publish jobs'
  `needs` must tolerate it; one summary job to require is the usual answer. The
  publish jobs only run on tag pushes, which still run every job, so they are
  not affected as long as the selection applies to `pull_request` events only.

### B-Q4K-PACKED-META — what the packed Q4_K header load left (2026-11-28)

**Kind:** coverage gaps and scoped-out work from plan 12's S6 (PR 121;
`kernel-tuning.md`, "The RX 580 fork's contributions").

`mmv_mrow.q4k_packed_meta` selects the packed-metadata twin of the Q4_K
four-output int8 decode GEMV (`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`).
It has been default `true` on every Vulkan device since 2026-12-05. The device
figures, the maintainer reproduction on the Raphael iGPU under RADV and the
discrete-GPU results are in `docs/perf/vulkan-q4k-packed-meta.md`.

- **Not yet measured.** AMD integrated architectures other than RDNA2 (e.g.
  Ryzen AI parts) inherit the packed default unmeasured; an opt-out row only
  needs an alternated A/B (`INFR_TUNE=mmv_mrow.q4k_packed_meta=true|false`) if a
  device regresses.
- **Builds without a twin.** The FUSE_QUANT builds (`mmv_mw.fuse_quant`, off by
  default), the two-output builds and the rows-past-8 `_m16` build read the
  header as before. Q5_K shares the six-bit scale layout (`wb_k4()` serves both)
  and has no twin either. Each would need its own bit-identity check and a
  measurement on a device it reaches.

### B-INTEL-IGPU-PERF — optimizing for Intel integrated GPUs (2026-11-27)

**Kind:** performance work, in progress. The Intel iGPU correctness slices and
tuning rows (the former plan 19, closed 2026-12-08) are done, so nothing blocks
it.

The tuning rows are existing parameters set to measured values; the chunk height
and split-K were swept on this class and have nothing to tune (split-K's
`split_k.*` steer only the cooperative-matrix GEMM, which this device lacks; the
integrated prefill chunk stays at 128 rows, every cell within 0.9% of it). The
core count of the iGPU stays unknown (the driver reports none, and one PCI id
ships in 80 and 96 EU parts); only the integrated prefill chunk
(`integrated_ubatch_rows`) and the submit prior (`submit.prior_gflops`) run on
the fallback there, and a Linux i915/xe topology query is the one way left to
read it. The NVIDIA MX550 in the same laptop gets its own run and its own rows.
This entry is the work beyond that, the kernels and paths themselves, each a
candidate until measured. The baseline bullet below records what has been
measured and landed; the other bullets are unmeasured. Each one is held to the
rule in AGENTS.md: output unchanged or no further from the CPU reference.

- **The baseline (2026-11-28).** llama.cpp 9fa7a33cb (`ref/llama.cpp`, Vulkan
  backend, `-ngl 99`) against infr 53d15f19, on the Raptor Lake-U iGPU (Vulkan0,
  Mesa ANV), all three models Q4_K_M. Both tools ran with `-r 3`, alternated
  over two rounds in a quiet window at load average 0.08 to 1.19;
  `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same flags to
  `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr with
  `INFR_TUNE=device.i8_dot=true` (load under 1), the setting the table row
  turned off at the time because gemma-3 fails its tolerance rows with it.

  The table is in `perf/devices/xe1-anv.md`.

  What it says: the int8 dot (plan 19 S2b) is the largest lever. With it, infr's
  decode is level with llama.cpp on Qwen3 and Llama and behind on gemma-3, and
  prefill is still 2.2x to 3.5x behind. Without it, prefill is 33x to 49x behind
  and decode 1.5x to 2.2x. So after S2b lands, the prefill GEMM tier on a device
  with dp4a and no cooperative matrix is the next target; llama.cpp's banner
  reads `int dot: 1 | matrix cores: none` on this device, the same tier. Since
  then the two-code row (`intel-xe-lp-anv-integrated-mmq-lo`) is in: across its
  two windows, pp512 79.21 to 81.38 t/s on Qwen3-1.7B, 114.61 to 116.27 on
  Llama-3.2-1B and 247.13 to 251.17 on gemma-3-1b, tg128 15.2 to 16.6, 20.1 to
  21.7 and 16.5 to 17.4 (the row's source and its CHANGELOG entry). Those were
  not taken in the same window as llama.cpp, so they place infr roughly, not
  exactly: prefill about 3x to 6.5x behind, decode about level on Qwen3 and
  Llama and about 1.2x behind on gemma-3. Not checked: how close llama.cpp's
  output is to the CPU reference here, so this compares speed only. Then the
  K-quant prefill GEMMs moved off the dp4a tile
  (`intel-xe-lp-anv-integrated-no-dp4a-kq`, 2026-11-29): the rows are in
  `perf/devices/xe1-anv.md`, still on two codes, tg128 unchanged (the row's
  source). Placed against the baseline's llama.cpp figures in the same rough
  way, prefill is now about 1.7x behind on Qwen3 and Llama and about 2.1x on
  gemma-3. Where prefill time goes now is not measured: the one profile was
  taken with the dp4a tile on. Profile again with the row on next
  (`--set prof.ops=true --set prof.op_shapes=true` on `infr bench`).

- **Subgroup widths.** Xe-LP's subgroup range is 8 to 32 and `device.sg_pref`
  resolves to 16 on it. Kernels that pin 32 run SIMD32 on Intel, which can cost
  occupancy and registers there. See which kernels pin which width on this
  device, and whether SIMD16 builds of the decode GEMVs and reductions are
  faster. The wave64 kernels never run here.
- **48 KiB of shared memory.** The tile and staging sizes were chosen against
  AMD's 64 KiB. A tile that only fits in 64 KiB falls back or runs with lower
  occupancy on Intel. List which builds the 48 KiB limit turns off on this
  device and what they fall back to.
- **The int8 dot path with no matrix units.** The device reports the packed
  4x8-bit dot as accelerated (DP4A) and has no cooperative matrix. So prefill
  takes the non-coopmat GEMM tier and decode the int8 GEMVs (`gemv.kq_fma`
  resolves to false). Whether the int8 or the fp32 K-quant GEMV is faster here
  is not measured.
- **Unified memory with host-pointer import.** The device exposes
  `VK_EXT_external_memory_host` with a 4 KiB `minImportedHostPointerAlignment`.
  On a unified-memory part, importing the GGUF mmap pages could replace the
  upload copy for page-aligned tensors: no second copy of the weights in system
  RAM, and a faster load. That needs a correctness story for the file changing
  under the mapping (B30) and measuring against the copy.
  `docs/backends/igpu.md` covers the AMD iGPU's unified-memory work; the Intel
  heap layout (one 11.48 GiB heap) differs and was not studied.
- **The watchdog rule's numbers.** The integrated-GPU default (128-row prefill
  chunks, a forward split every 128 dispatches) was set on the AMD iGPU's
  timeout. The i915/xe kernel driver has its own preemption and reset timeouts.
  Measure what the Intel part tolerates before raising the chunk height, which
  is where prefill speed on an iGPU comes from.
- **The core count.** `0xa721` reports `cores:?`, and no Vulkan property or
  llama.cpp table gives it (plan 19 S4). The fallback decides two rules here,
  the 128-row integrated prefill chunk and the 16 GFLOP/s `submit.prior_gflops`,
  which S5 tunes directly. The one source left is the kernel driver: the i915/xe
  topology query (a raw ioctl, Linux-only, outside `caps.rs`). That would be a
  new mechanism, the owner's call. The CPU model is not a source, because the
  i5-1335U and the i7-1355U share the id at 80 and 96 EU.

### B-WIN-IGPU-NAN-BUDGET — the budget probe's allocations gave NaN on an AMD iGPU (2026-11-28)

On the Windows box's AMD iGPU (Ryzen 9950X3D's RDNA2, AMD Windows driver
2.0.353, unified memory), every run gave NaN logits from 0467360f on, float
configs included. That commit added `probe_budget_ceiling` in `infr_vulkan`. The
session there bisected it with
`infr tune check unsloth/ERNIE-4.5-0.3B-PT-GGUF:Q4_K_M` on that device: 4d06dc6c
passes, 0467360f fails (`token_misses 82 <= 0 FAIL`). The RX 7900 XTX on the
same box passes, and the probe's debug line read `ceiling=None` at every backend
open on both devices. So no ceiling was held. The only runtime change on that
device was the probe itself: three 64 MiB allocations in the first device-local
memory type, never written, each freed straight away. A review compared every
path that reads the budget with 0467360f^ and found them identical when no
ceiling is set.

The probe now runs only on Mesa ANV with unified memory
(`budget_probe_applies`), the one driver it exists for. That removes the
trigger.

**Kind:** not reproduced on a second Raphael iGPU under the same driverVersion
number (2.0.353); trigger gated off.

On 2026-12-08 the windows-9060xt-infr box's Ryzen 5 7600 iGPU (Raphael RDNA2,
AMD Windows 26.11.2, driverVersion 2.0.353) passed
`infr tune check unsloth/ERNIE-4.5-0.3B-PT-GGUF:Q4_K_M --dev Vulkan1` on
f8e3fa2d (`token_misses 0`) in each of these runs:

- stock;
- with `INFR_POISON_UNINIT=1`, which fills every `alloc_uninit` buffer with 0xFF
  (NaN);
- with the probe forced on in a throwaway build, its `ceiling=None` debug line
  logged at every backend open;
- with the forced probe plus the poison.

A control run of the probe build with the switch off also passed.

So on that device, under the same driverVersion number as the 9950X3D, neither
the probe's allocation churn nor NaN-poisoned uninitialised buffers changes the
result. `Backend::alloc` zero-fills every allocation (`fill_buf(.., 0x00)`, the
calloc contract), so the "fresh allocations come back zeroed, reused ones not"
mechanism this entry guessed at cannot act through it. The poison run leaves no
log line, so that it filled anything is known from the code path, not observed.

**Open:**

- Re-run on the machine where the NaN was first seen: the Ryzen 9 9950X3D
  machine's iGPU. Its Vulkan driverVersion number (2.0.353) is the 7600's, but
  the package recorded for it (AMD Software 25.10.42, in
  `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`) differs from the 7600's
  (26.11.2), so compare both the chip and the package.
- The gate's call site in `VulkanBackend` construction still has no test;
  `the_budget_probe_runs_on_anv_with_unified_memory_only` covers the predicate
  only.

### B-ANV-UMA-BUDGET-GUARD — what the budget ceiling left on the Intel iGPU (2026-11-27)

**Kind:** findings left by the fix, not fixed.

Mesa ANV on the RPL-U iGPU reports `heapBudget` as `heapUsage` plus about 0.9 ×
`MemAvailable`, so an unwritten allocation did not lower the free figure. The
backend now probes this when it opens (`infr_vulkan`'s `probe_budget_ceiling`
and `budget_ceiling`: three unwritten 64 MiB allocations, `BUDGET_PROBE_BYTES`).
Only the heap the probe's memory type lives in is measured. A ceiling is set
only when every round ran and the median drop in that heap's free figure is
under `BUDGET_PROBE_THRESHOLD` (half the allocation); every reading is then held
at the per-heap budget read after the probes (`VulkanShared::budget_ceiling`,
applied in `heap_free` by `vram_info` and `device_local_room`). No ceiling is
set when the allocation is refused, when the probe heap's free figure before a
round is below `BUDGET_PROBE_MIN_FREE` (too little for the drop to show), or
without `VK_EXT_memory_budget`. With a ceiling, memory freed after the backend
opened is never seen by it. Measured with a probe on the device before the fix:
a 512 MiB allocation raised budget and usage by the same 536 870 912 bytes, the
free figure dropped only once the buffer was written, and the usage dropped on
the free at once while the free figure came back about 2 s later. Left:

- **ANV with little host memory at open is left unguarded (accepted).** On ANV
  the probe heap's free figure is about 0.9 × `MemAvailable`, so with under
  about 107 MiB available at open the probe is skipped and no ceiling is set.
  Harmless at first (the room is then below the guard's 256 MiB headroom, so the
  guard refuses anything it checks), but the backend keeps no ceiling for its
  life: if the host frees memory later, unwritten allocations are admitted again
  as before the fix. Accepted rather than probing differently, because a skip is
  what keeps an honest driver on a nearly full heap from a false ceiling.
- **Back-to-back opens.** A backend opened on ANV right after another closes
  reads its ceiling before the closed one's written pages come back (about 2 s),
  and keeps the lower room for its life. `infr bench`'s MTP arm opens a fresh
  backend per repetition (`mtp::generate_mtp_spec_vulkan_timed`), so later
  repetitions can size against less room than the first. Not measured. RADV
  shows the same lag on back-to-back opens (B-GUARD-POOLED, "The driver's
  reported usage lags this process's frees"): on the RX 9060 XT on 2026-11-29 a
  paged ERNIE-4.5-21B-A3B run opened right after the resident one dropped was
  refused with, by the refusal's figures, about 11 to 14 GiB of freed memory
  still counted. The engine opens backends back to back too, `infr bench`'s MTP
  arm and a server model swap among them, and there a run sized during the lag
  places less resident or is refused.
- **False ceilings on honest drivers.** Unchecked, and each fails toward less
  room: another process freeing 32 MiB or more inside the probe's measurement
  window; RADV releasing freed buffers late (about half a second, per
  B-GUARD-POOLED), which could hide a probe's drop; and drivers whose budget
  updates lazily (NVIDIA, Windows).
- **Two backends on one device in one process.** This entry said that on ANV
  they do not see each other's unwritten allocations, since each `VkInstance`
  counts only its own. Every backend now shares the process's one `VkInstance`
  (`SharedVk` in `crates/infr-vulkan/src/device_select.rs`), so that reason no
  longer applies; whether two backends on ANV now see each other's unwritten
  allocations is unverified since that change.
- **Verification gap.** No CPU test checks how `vram_info`'s `held` flag or
  `device_local_room` is wired to the ceiling; only the ignored pool GPU tests
  (`a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`,
  `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard`) cover it, and
  only on ANV.
- **The activations' first shared block is not priced after the load.** Under
  gpu-allocator 0.27, on the iGPU no 256 MiB device-local shared block of
  gpu-allocator's was open when `seam::reclamp_ctx_to_live_room` measured the
  room (only the 64 MiB host blocks), so the first pooled activation opened one
  and took nearly all of `POST_KV_DEVICE_RESERVE`, leaving the activation
  reserve's own bytes (about 39 MB for Qwen3-0.6B) for everything else. In
  `auto_ctx_before_the_load_is_the_ctx_after_it` the room after the KV cache was
  about 307 MB in every row, and a run whose host memory moved more than that
  slack in between was refused with "256.0 MiB requested (the new shared block a
  16.0 KiB buffer opens)" (seen at 1300, 1400, 1536 and 1600 MiB). Since 0.28
  the first device-local block is `MIN_DEVICE_BLOCK` (B-POOL-GROWING-BLOCKS), so
  the unpriced block is far smaller; whether the test still sees the refusal is
  not measured. If it does, either open the block before the re-clamp reads the
  room (gpu-allocator keeps a type's last block open when it empties) or price
  it there; both change the room on every device, so measure the RX 7900 XTX
  first.
- **On the iGPU the device room is host memory.** The live figure follows
  `MemAvailable`, so other processes, swap and this process's own host
  allocations move it by tens to hundreds of MB during a run (this box had 15.5
  GB of swap in use during the measurements). The `max_vram_tests` sweeps at
  their tightest rooms pass or fail on that; `retry_if_moved` runs a failed room
  once more and the second run can fail too.
- **`explicit_ctx_short_of_the_room_after_the_weights_is_refused` sits 16 MiB
  from its edge, and the iGPU moves more than that.** Its windows are measured
  on a probe backend at `SETTLE_SLACK` less room than the sessions get. With the
  test holding one model at a time (fixed with the ceiling), the remaining
  failures were runs where the memory in use rose 100 to 186 MB between the
  first reading and a session's (for example 5 383 145 472 to 5 568 743 424
  bytes, the second session's placement then seeing 1 340 080 128 bytes of room
  against the probe's 1 474 297 856; ceiling and driver figure within 7 MB of
  each other). Whether that is other processes or this process's freed host
  memory not going back to the system was not measured; the retry passed in that
  run, and failed in others.
- **The ceiling does not grow.** Memory the host frees after the backend opened
  (including pages a previous backend freed that the kernel had not handed back
  yet) is not room for that backend. Deliberate: the alternative follows the
  drifting host figure.
- **Not verified elsewhere.** RADV (RX 7900 XTX and the AMD iGPU), NVIDIA and
  Windows were not run, so whether their probe leaves the reading as it was is
  by construction, not by observation. A driver whose `heapUsage` does not move
  with allocations either would get a ceiling that does nothing; none is known.
- **The UMA spill is not counted against the guard's own tally.** Without
  `VK_EXT_memory_budget` on a unified-memory device the guard compares
  `device_used`, which leaves out spilled buffers (`Backing::Vram { spilled }`),
  against a total that counts every heap. Found while reading for this fix, not
  reproduced; no such device is known.

### B-GEMMA-DECODE-ROPE-GAIN — gemma-3 decode got 19% faster from the RoPE table, and why is unknown (2026-11-28)

Plan 19 S2c made the rotary shaders read the CPU's frequency table from a
buffer. On the Intel iGPU (Mesa ANV, with the int8 dot on, quiet machine, builds
alternated; the run set it with `--set kernels.vulkan.tune.device.i8_dot=true`,
a parameter since removed: the dot is now on wherever the device has the
hardware-accelerated 4x8 signed packed int8 dot, and `kernels.vulkan.i8_dot`
only masks it), the gemma-3-1b-it Q4_K_M tg128 gain is in
`perf/devices/xe1-anv.md` (`infr bench -p 0 -n 128 -r 3`, two rounds each). The
build before the RoPE work ran lower still, so this is more than RoPE ever cost.
Qwen3-1.7B decode barely moved, and prefill is unchanged on both. The output did
not change: the kernel dumps are bit-identical to the build before, the
tolerance rows are identical, and greedy `infr run` text is identical.

What is known:

- The decode dispatch structure is the same. `prof.stages` shows the same
  barrier counts per submit; the exec time per token is in
  `perf/devices/xe1-anv.md`.
- In prefill, the `qk_norm_rope` dispatch time is in `perf/devices/xe1-anv.md`,
  which is far too little to explain 11 ms a token.
- A review of the diff found no skipped or shortened work: the workgroup counts,
  fused KV writes and record-once path are unchanged.

It is Intel-only. The Windows session ran the same three builds alternated
(72e8d84f, 0642de45, 100302da; `infr bench -r 3`, six rounds, AMD Windows driver
2.0.353); its gemma-3-1b tg128 rows are in `perf/devices/rx7900xtx-amdwin.md`
and `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`. On neither GPU is the
result above the pre-RoPE build. It is not the GLSL built-ins being slow on Xe1
either: the pre-RoPE build used `pow`, `sin` and `cos` and decoded at the same
rate as 0642de45.

A guess, not shown: the decode path's record-once `qk_norm_rope` variants
(`USE_PARAMS`, BDA) were slow on ANV in a way the static ones are not. Examples
are register spills, or a heavy per-workgroup lane-0 prologue that serialised a
latency-bound dispatch. To find out, get per-op device times for the decode
submits on both builds (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`;
`INFR_SEAM_NO_REPLAY` is those builds' name).

### B-ROPE-REFUSAL-TIMING — the RoPE context refusal fires at the first generate (2026-11-27)

**Kind:** gap found in review, not fixed (low severity: it needs a context past
`infr_core::math::ROPE_ANGLE_MAX` tokens).

`refuse_rope_past_angle_limit` runs in `generate_dense_backend_bound`'s init,
which every path reaches before anything rotates. But a persistent session
(`vulkan_session*`, `metal_session`, `diffusion_gemma_cpu_session`) stores its
`max_ctx` at open, and the KV cache and the check come on its first generate. If
`serve`'s warmup does not generate on the real session's window, an
`infr serve --ctx` past the limit starts and then fails every request. Not
checked. The fix is to call the refusal from `SeamModel::session_ctx`, the one
point every session entry resolves its context through, which needs the rope
divisors there. Also: `MtpHeadSession::new_vulkan` / `new_cpu` allocate the
draft head's cache before the check (still refused before any rotation).

### B-METAL-ROPE-BUILTINS — Metal's RoPE still takes the built-in `pow`, `sin` and `cos` (2026-11-27)

**Kind:** accuracy defect, not fixed. **Blocked on:** a Mac to run it on.

The Vulkan RoPE shaders compute their angles and their sine and cosine from a
shared include (`crates/infr-vulkan/shaders/rope_angle.glsl`) instead of the
GLSL built-ins, because Mesa ANV's built-ins missed the CPU reference
(`docs/testing/gpu-tolerance.md`, "The Intel Xe1 bring-up gate runs and the RoPE
fix on the AMD GPUs"). Metal still calls the built-ins: `rope_ffn.metal` (its
three rope kernels, which compute the frequency in the shader with `pow`) and
`attention.metal` (the MLA rope). The library is not built with fast math
(`Pipelines::build` calls `set_fast_math_enabled(false)`), so the claim that the
built-ins take the fast path no longer holds; but the `pow` defect stands, since
Vulkan takes host `rope_freqs` and `rope_angle.glsl` and Metal does neither, and
the shader's `pow`, `sin` and `cos` have not been measured against the CPU
reference over the RoPE domain. Port the include to Metal (`metal::precise::`
alone does not make the frequency bit-identical to `rope_freqs`), with the same
kind of test the Vulkan side has (`ops::tests::rope_angle_matches_f64`), and run
it on macOS CI or a Mac.

### B-STREAMED-SPILL-GAPS — unverified paths of the streamed-spill, PR 113-116 and `mmv_mw.moe_float` slices (2026-11-26)

**Kind:** work raised and not finished (coverage gaps).

A spill decided after the load and the forks of `infr serve --parallel` are
checked beside a tier already sized without them:
`docs/plan/15-kv-disk-store.md`, "Where the order holds today (R0)", holds that
work (its R1, the ledger).

- **Seen and not investigated:** SmolLM3-3B Q4_K_M on the RX 7900 XTX with
  `INFR_VRAM_LIMIT=3g INFR_CACHE=1g INFR_KV_OVERFLOW=1 --ctx 32768` fails on the
  VRAM guard ("205.5 MiB requested + 2.79 GiB already in use > 2.75 GiB budget")
  instead of spilling the cache. Whether it failed the same before the R0 change
  was not run. Not re-checked after `2a9e1f2e` (overflow on by default) and
  `778ebeb1`.
- **The dense call site's wiring is covered only by the ignored test.**
  `seam::price_host_tier` is what both placement and the non-ignored order test
  call, so the order inside it fails a CI test when broken; the dense call site
  in `vulkan_moe_binder` (the one that builds `dense_host`) regressing to `None`
  for the spill, or to no host-memory reading, would pass CI and fail only
  `a_streamed_spill_is_priced_before_an_automatic_host_tier`.
- Not run: Metal and Windows. The R0 real-model test needs `systemd-run --user`
  to limit host memory and skips without it.

Not verified in the follow-ups to PRs 113-116 (one KV format resolver,
`seam::kv_ladder_fmts`; per-block `head_count_kv`; the eager rope grid): no
Qwen3.5 GGUF with a per-block `head_count_kv` array was available, so the array
path ran on synthetic fixtures only (both cached Qwen3.5 files write the
scalar); the NextN block's entry is held to the attention blocks' count, which
no real file has confirmed; Metal's coupled-f16 clamp moved into the resolver
unrun on Metal; the rope grid change was not measured for prefill.

Not verified for `mmv_mw.moe_float`, now on by default (slice `54448f08` and the
default flip after it): the pipeline and tensor-parallel paths refuse a MoE
model (`dense_multi_gpu_guard`), so the switch cannot reach them; the
expert-parallel path was exercised only (Qwen3-30B-A3B, two ranks on the RX 7900
XTX and the integrated GPU: the same 40 greedy tokens as a single-device run,
with the switch on and off), not checked for which kernels its segments build;
`expert_parallel_matches_single_device` skipped for host memory, and
ERNIE-4.5-21B-A3B is refused by expert parallelism (shared expert). The MTP
draft head keeps int8 GEMVs with the switch on (a choice, not checked for effect
on acceptance). Nothing ran on Windows or Metal.

### B-PLACEMENT-TOKEN-FLIP — a streamed, spilled session decodes other tokens than a resident one: the prefill chunk, not a defect (2026-11-26)

**Kind:** behaviour that surprised us and is not a bug.

Recorded in `docs/testing/gpu-tolerance.md`, "Placement and the prefill chunk".

**Not verified:** other models and devices; prompts longer than a few hundred
tokens (more chunks); the `INFR_VRAM_LIMIT=3g INFR_CACHE=1g` refusal from the
B-STREAMED-SPILL-GAPS entry, which is a separate question. Streamed weights with
a resident KV at chunk 128 was not run on its own: every `INFR_VRAM_LIMIT` small
enough to stream refused a resident cache on this desktop
(B-VRAM-LIMIT-REFUSES-STREAM), so it was forced with `INFR_CACHE=1g` at the
default chunk instead.

### B-DECISIONS-2026-11-26 — owner's decisions on the MoE switches and accuracy (2026-11-26)

**Kind:** decisions taken, with the work each one queues. The two default flips
are built (both parameters on by default, `docs/testing/gpu-tolerance.md`, "On
by default"); what is below is not.

- **Not run where the two defaults also switch on: Windows, NVIDIA, Intel.** Ask
  the Windows session for the parity tests (`moe_ffn_batched_experts_hi_switch`,
  `moe_decode_float_switch`,
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) and the MoE
  models' `measure_gpu_tolerance` on both its GPUs; NVIDIA and Intel have no box
  here. The decode and prefill cost was not re-timed with the flip: the figures
  are the earlier A/B's (`docs/testing/gpu-tolerance.md`, "Speed"), and the
  pp512 figures predate the PR #111 staging rewrite (item 9 of
  B-PR-AUDIT-2026-11-26); a quiet-window A/B of the shipped build against both
  parameters off is owed.
- **Win back the integrated GPU's decode speed with `mmv_mw.moe_float` on** (a
  faster float GEMV for its decode), without going back to int8.
- **MoE families that now get both defaults and were never measured with them:**
  DiffusionGemma (its denoise canvas runs the batched MoE arm on every step, and
  its denoise loop amplifies numeric noise into different tokens), gemma4moe
  (gemma-4-26B-A4B), Qwen3.6-MoE (`qwen35moe`) and llama4. None has a GGUF in
  the local HF cache. Needed: a Q4_K_M (Q4_K/Q6_K experts, so the outlier build
  is reached) of each, from a source `AGENTS.md` lists, then
  `measure_gpu_tolerance` with `INFR_TOL_ONLY=gpu,gpu-ub32,gpu-moe-switches-off`
  on both GPUs, forced and unforced; for DiffusionGemma also its own
  bit-identity and denoise checks with both parameters off against on.
- **MTP verify on a MoE model with `mmv_mw.moe_float` on (read from code, not
  run):** `quant_linear` (adapter) drops the int8 `mrow` tiers for a verify
  batch of a routed-expert graph
  (`!(graph.mtp_verify && moe_decode_float(..))`), and above 8 rows there is no
  dequantizing `mrow`, so a verify batch of 9 to 16 rows falls to the GEMM tier
  (the int8 `mmq` tile on a device without cooperative matrices) while one-row
  decode runs the float GEMVs: the decode/verify mismatch `mrow_int8_dtype_ok`'s
  doc warns flips greedy tokens. Dormant while MTP is parked; resolve before MTP
  is un-parked for MoE models (a float GEMM or float multi-row tier for verify
  on such graphs, or a cap on the verify height).
- **No gated tolerance row exercises either default.** The real MoE models have
  no table row, and the synthetic MoE (`synthetic_moe`) has f32 experts and
  takes no batched prefill, so neither the outlier quantizer (Q4_K/Q6_K resident
  experts, batched prefill above `moe.small_m`) nor the float decode switch
  (one-row quantized `Linear`s at int8-GEMV size) is reached by the gate. A row
  needs either a real MoE model in the gate (Int8 and Float rows for
  Qwen3-30B-A3B or ERNIE-4.5-21B-A3B, set from both GPUs' shipped figures in
  `docs/testing/gpu-tolerance.md`, "On by default", and the gate's time: about
  70 s forced per model on the RX 7900 XTX, 250 s on the integrated GPU), or a
  synthetic MoE with Q4_K experts, a batched prefill and quantized dense
  projections large enough for the int8 decode GEMVs, with a planted bug that
  shows each row can go red.
- **ERNIE-21B's first rows on the integrated GPU are worse with the outlier
  quantizer** (forced worst 1.7e-3 to 2.3e-3; its int8 dense prefill GEMM sets
  them). Not investigated.
- **The remaining routing gap is to be investigated and closed, on CPU and
  GPU.** After both switches roughly 260 expert selections on Qwen3-30B-A3B
  still differ from the reference where an all-float run differs at 13 to 20,
  from int8 rounding of activations; and the CPU production path differs from
  the reference in more selections than the GPU does (1003 to 1135), probably
  from its 256-element activation blocks. The owner wants both made accurate and
  fast, not accepted. Leads so far, none measured for speed: finer activation
  blocks (8 elements simulated at about 40% fewer differing selections on the
  GPU; 32-element blocks cut the CPU's dense-Linear part 3 to 7 times), and
  float activations with a faster kernel. `docs/testing/gpu-tolerance.md`, "MoE
  routing, int8 against float", holds the study's detail.
- **A scoring of unforced runs that is not hostage to one tie.** Several prompts
  and chunk heights, reported as a distribution, before the next default is
  judged on it; why a one-run unforced comparison is weak evidence is in
  `docs/testing/gpu-tolerance.md`, "On by default".

### B-PIPELINE-CACHE-PER-SHADER — plan a pipeline cache that survives a shader edit (2026-11-27)

**Kind:** a plan to write, raised by the owner; nothing designed in detail or
built. Decide whether to build from plan 18's T0 measurement.

The on-disk `vkPipelineCache` (`crates/infr-vulkan/src/pcache.rs`, one file per
device under the cache directory) is keyed on `SHADER_SET_FINGERPRINT`, a hash
over every compiled SPIR-V blob, so changing one shader discards the whole file
and every pipeline is compiled again. That is deliberate (entries of retired
variants would otherwise accumulate), but every kernel slice then starts cold.
What it costs is not measured for the tests: the module's doc records about 5 s
of pipeline creation for one cold DiffusionGemma forward, and Mesa's own shader
cache softens a cold start.

To write as `docs/plan/NN-…`, if T0 (plan 18: backend creation, weight upload,
pipeline creation warm and cold, and the run, per forced run) shows pipeline
creation is worth it:

- **One entry per pipeline** (or per shader family: to settle in the plan),
  keyed by that kernel's SPIR-V content and everything else that decides the
  binary (specialization constants, pipeline flags, driver version, the driver's
  cache UUID, the device), merged into the in-memory cache at start-up. A
  changed shader then misses alone.
- **Cleanup in place of wholesale discard:** last-used age and a size cap,
  deleting only files the cache can prove its own (the rules of the reference
  cache, `testing/gpu-tolerance.md`).
- **What it must hold to:** a stale binary is a hung GPU, not a wrong number
  (the project has had a poisoned pipeline cache), so the key is stored verbatim
  and compared on read, with a test that changes one byte of one shader and sees
  that entry miss while the others hit; the device-loss tripwire kept, per
  entry, naming the kernels in use; a verify mode showing results bit-identical
  with the cache off and warm; the tolerance gate on both GPUs in both states;
  tests that can fail for a tampered entry, each cleanup rule, two processes
  writing at once, and a planted device loss;
  `kernels.vulkan.pipeline_cache_disk` stays the off switch; the sealed-file
  envelope of `infr_core::kernel_cache` reused, no new dependency.
- **Not verifiable here:** NVIDIA, Intel and the Windows AMD driver (ask the
  Windows session before it is trusted there). Metal's binary archive is
  separate and out of scope.

**When:** after plan 18's T0 and T1. T1 keeps a backend alive across test runs,
which removes most repeated pipeline creation within a process and so changes
how much this is worth; and before the float lineup's kernel slices (plan 16, S3
on), which edit shaders in every slice.

### B-TOL-DROP-LAG — the tolerance gate's back-to-back runs on a 16 GB card (2026-11-29)

**Kind:** open question, not measured. The tolerance gate opens a fresh Vulkan
backend for every forced run (`tolerance::gate::forced_along` through
`SeamModel::forced_logits`, driven from
`crates/infr-llama/tests/support/forced.rs`), and the driver goes on counting a
dropped backend's memory for a while (B-GUARD-POOLED, "The driver's reported
usage lags this process's frees"). On `ernie-21b-moe` on a 16 GB card, a run
opened during that lag is placed against less room than the card has, and the
automatic MoE placement pages experts it would have held resident: the row then
scores paged kernels where it means resident ones, and still passes.
`qwen3-30b-moe` never fits resident on a 16 GB card, so every run of it pages
there anyway; the same risk applies to it only on larger cards, where it fits.
The paged-MoE tests in `tests/cpu_backend/` wait for the figure to settle
between runs (`settle_freed_vram`); the gate does not. What would settle it: on
the RX 9060 XT, run the gate on `ernie-21b-moe` with `paging.stats` and see
whether any forced run after the first reports a pager. The fix's shape is
library code in `tolerance::gate`: wait for the device's memory in use to settle
before each forced run, or hold one backend per configuration
(`docs/plan/18-serve-model-manager.md` T1), which removes the back-to-back
opens.

Re-checked 2026-11-30: still open, and not seen on the MX550, where the gate's
only failing case for want of memory (`lfm3-q4`) did not fit even one resident
run and now skips on a discrete device whose room, read on the backend
`forced::test_device` opens, is short of `placement_room::resident_floor`. That
probe backend was opened and dropped there before this change too; only the
reading is new. It is dropped just before the CPU reference runs, so with the
reference cache warm the first forced run may open within its lag. Not measured.

### B-REFERENCE-CACHE — what slice 1 of the reference cache left (2026-11-26)

**Kind:** remaining work and gaps; slice 1 shipped (phase 17 of the plans, last
present at `90540239`; `docs/testing/gpu-tolerance.md` "The reference cache").

- One backend per configuration (plan 17's slice 3, now
  `docs/plan/18-serve-model-manager.md` T1) is a larger saving than the cache\'s
  and is not built: every forced run and greedy generation opens a fresh Vulkan
  backend and uploads the weights again. The timings are in
  `docs/testing/gpu-tolerance.md`, "The reference cache".
- **Slice 2 is not done:** the remaining callers (`infr tune check` calls
  `gate::check`, which passes no cache, so its CPU reference is computed every
  time) and the quiet-window measurement, cache off against cold against warm,
  alternated, on both GPUs.
- **Not checked:** Windows (renaming over a file being read, symlinks, the
  lock); the memory and time of the second model load the separately loaded
  reference costs on large models; whether any code the CPU reference runs lives
  in a crate the fingerprint does not hash, beyond a spot check (a test now
  fails when a new workspace crate is reachable and unclassified). Two reads of
  `infr-vulkan`, which the fingerprint does not hash, remain:
  B-TOL-REFCACHE-VULKAN-RESIDUE.

### B-TOL-REFCACHE-VULKAN-RESIDUE — what the CPU reference still reads from infr-vulkan (2026-12-07)

**Kind:** gap in the reference cache's fingerprint, found by grepping
`infr_vulkan::` in `crates/infr-llama/src` after moving the dtype tables.

The reference cache's code fingerprint (`crates/infr-llama/build.rs`) does not
hash `infr-vulkan`. The 2026-12-07 review found the CPU reference deciding from
its dtype tables; those now live in `infr-core`, `embed_gather_host_parity` in
`infr-cpu` holds the two embed paths bit-identical, and the "not hashed" claims
are corrected. A grep of the non-test `infr_vulkan::` uses in
`crates/infr-llama/src` found two reads left, neither verified to matter; the
uses inside the Vulkan and Metal sessions, which the CPU reference does not run,
were not traced further:

- `infr_vulkan::Recorder::SAMPLE_KMAX` in the `gpu_sample` gate
  (`seam/runner.rs`): the CPU backend reports `gpu_sample`, so a sampled
  reference (temperature above 0, `top_k` in range) takes `Op::Sample` or the
  host sampler by that constant. The tolerance gate's references are greedy or
  forced, so it is not reached today (read from the code, not run). Fix: move
  the constant to `infr-core` and test that `Op::Sample` on the CPU backend
  matches the host sampler.
- `infr_vulkan::decode_logits_direct_for` and `mapped_device_local` in
  `seam/logits.rs` `write_direct`: chooses a copy path for the logits row, not a
  value. Not checked whether a CPU buffer reaches it.

The reads traced and found not reached are in `docs/testing/gpu-tolerance.md`,
"The reference cache".

### B-SERVE-COMPLETIONS-LOGPROBS — what the `/v1/completions` and logprobs follow-ups left (2026-11-26)

**Kind:** decisions for the owner and gaps, after the follow-ups to PRs #117 and
#118.

- **Decision, for the owner: what a reported logprob includes.** The values are
  the logits after `logit_bias` and the penalties, before temperature and the
  truncating samplers (`docs/server.md`, "Logprobs"); llama.cpp's server reports
  from the raw logits. Switching to raw is a small edit at the `token_logprob`
  callers in `crates/infr-llama/src/seam/runner/decode.rs`, plus the docs.
- **Decision, for the owner: the `/v1/completions` logprobs shape.** It returns
  the chat shape, not the legacy `tokens` / `token_logprobs` arrays, so an
  evaluation harness that sends the legacy integer cannot read the reply; with
  `top_logprobs` absent it defaults to twenty alternatives (llama.cpp's), where
  OpenAI's chat route defaults to none. Not changed.
- **Not measured:** how often a logprobs request changes a seeded sampled reply
  on a backend that samples on the GPU or runs MTP (`docs/server.md`,
  "Logprobs", "Cost and limits").
- **The normalizer's log is binary32** (`infr_core::math::ln`), because the
  platform `ln` is forbidden in production code (`no_platform_libm`); a binary64
  `ln` in `infr_core::math` would remove the last few 1e-7 of error.
- **Decision, for the owner: a stray `</think>` with thinking on** is content in
  `ChatStream` (`a_stray_closer_after_streamed_content_does_not_panic`) and
  reasoning in `split_think`. Accept the disagreement, or hold every reply's
  content back until it ends to match `split_think`, which costs streaming.
  Thinking off agrees.
- **Not re-timed:** the tool-call parsers after their tracing was made opt-in (a
  review measured the always-tracing version at about ten times HEAD on a 148 KB
  reply, once, not in a quiet window).
- **Test nits not fixed:**
  `completions_route_matches_the_engine_on_a_real_model` binds port 0, drops the
  listener and lets the server bind (a race), because `infr_server::serve` takes
  an address, not a listener; `cached_qwen3_0_6b` repeats `infr-llama`'s
  crate-private `test_hub_gguf`. Fixing either needs a new public function or a
  dependency edge.
- **Not checked:** GPU, Metal, the parallel generator and Windows for the
  logprobs paths (read only); the real-model tests run on the CPU backend.

### B-MODEL-FORMATS — formats beyond GGUF: safetensors, FP8, MLX, EXL3 and more (2026-11-26, widened 2026-12-06)

**The plan is `docs/plan/31-model-formats.md`** (owner, 2026-12-06: "we will
need to add support for other formats as well"). It covers containers (Hugging
Face and diffusers directories, MLX, EXL3) and encodings (FP8, NVFP4 / MXFP4,
affine int, the Bonsai ternary packs). The 2026-11-26 decisions below still bind
it.

**Kind:** owner's decision of 2026-11-26; plan 31 S1 done 2026-12-06
(unquantised `qwen3` safetensors directories, in `infr-gguf`'s `hf` module), S2a
done 2026-12-06 (`qwen2`, and `infr pull` for a repo with no GGUF, in
`infr-hub`'s `hf_dir` module), S2b done 2026-12-06 (shape-only transforms,
tensors built at load, `lfm3`).

**Left after S1, S2a and S2b** (each verified absent on the S2b tree, not
guessed):

- **A repo with both a GGUF and safetensors is always pulled as its GGUF**:
  `pick` takes a matching GGUF first, and there is no ref syntax that asks for
  the directory instead. A local path to the directory works.
- **`infr pull` does not fetch `tokenizer.model`**: no arch on the safetensors
  path reads it until S2f, which adds it to `infr_gguf::hf_layout::SIDE_FILES`.
- **Only two kinds of tensor transform exist**: a shape-only change
  (`Arch::gguf_shape`) and a tensor built at load (`Gguf::with_built`). Nothing
  rewrites a mapped tensor's bytes yet: no row permute (llama's q/k rope
  permute, S2c), no split or fuse (QKV, gate/up), no expert stacking (S2g, as
  per-expert segments the pager reads). A built tensor is held whole in memory
  and has no file range, so the disk tier never pages it; that suits the small
  ones (`rope_freqs`) and would not suit a permuted weight.
- **LFM3 VL / audio / omni checkpoints are refused**: their architectures have
  no row, and the converter's `lfm.` strip and media-prefix skip are not done.
- **For a directory, the engine widens `.bias`, the short-convolution weight and
  every norm weight**: of what a directory can load today (qwen2, qwen3, lfm3),
  `wload` widens a bf16/f16 bias, a bf16 `shortconv.conv.weight` and every norm
  weight (`NORM_WEIGHT_STEMS` in `seam/runner/weight_order/bytes.rs`) to f32, as
  the converter writes them. (`wload` widens more for other files: any non-F32
  `ssm_conv1d` or `shortconv.conv` weight, and deepseek2's `attn_k_b` /
  `attn_v_b`, which it dequantizes.) The widened biases are checked on CPU only:
  the qwen2, qwen3 and lfm3 pair tests are bit-identical, and
  `bf16_biases_in_a_directory_run_as_their_f32_values` (`hf_safetensors.rs`) and
  `f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values`
  (`seam/runner/runner_tests/weights.rs`) hold the widened biases to their f32
  values. `f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu` runs
  F16 and BF16 norms on Vulkan against the CPU. No GPU backend has run a
  directory otherwise: not a widened bias, LFM3's widened conv weight or bf16
  attention gate, nor the upload of a built `rope_freqs`.
- **A directory warns about less than its GGUF twin.** The CLI warns about
  `general.sampling.*` keys it does not apply (`unapplied_sampling_keys`); a
  directory carries none, and its `generation_config.json`'s
  `repetition_penalty` (the twin's `general.sampling.penalty_repeat`) is ignored
  without that warning. The applied sampler is the same
  (`a_model_directory_samples_as_its_converted_gguf_declares`).
- **Tokenizer gaps, refused today:** a post-processor other than `ByteLevel`
  (`TemplateProcessing`, `RobertaProcessing`, which the converter parses
  heuristically); an added token whose text is not printable ASCII without a
  space (the converter names it by `decode(encode(token))`, which needs the real
  tokenizer); a list of named chat templates, or `.jinja` files in
  `additional_chat_templates/`; SentencePiece vocabularies. Each arch row also
  pins one pre-tokenizer by its exact `tokenizer.json` shape, since the
  converter's hash detection needs transformers.
- **Rope scaling on `qwen3`:** a YaRN or linear `rope_scaling` is mapped onto
  the `rope.scaling.*` keys as the converter writes them. YaRN is applied, as
  for a GGUF declaring it; `linear` is refused, as it is for a GGUF
  (`B-ROPE-SCALING`;
  `a_directory_declaring_yarn_is_applied_and_one_declaring_linear_is_refused`
  holds the directory to that).
- **Not run:** GPU (Vulkan, Metal) loads of a directory; a model large enough
  for the streaming tiers to page from safetensors shards.

- **`infr compare <dir>` has no directory oracle path:** llama-bench cannot read
  a directory, so the CLI's oracle path is GGUF only (facts recorded in plan 31,
  "What a Hugging Face directory needs beyond tensors").
- **A dependency policy is owed** (plan 31, "Decisions owed", has the
  questions). The rules so far are case by case: a new dependency is the owner's
  call and lands as an optional feature; `gemm`/`image` were refused for PR #110
  in favour of the seam and our own `crcbl-image`; `redb`/`redis` were refused
  for the KV store.

### B-ACCURACY-AUDIT — default-on kernels that fail accuracy go default off (2026-11-26)

**Kind:** audit owed, started with two parameters; the owner's instruction of
2026-11-26: "If there are other kernels that are default on now, that fail due
to accuracy we should also switch them to default off."

The tolerance gate passes 14 of 14 on the two GPUs here at their defaults, so
nothing default-on fails on the tiers we can run natively. The tiers we cannot
run natively take other kernels by default, and those have only been measured
when a pull request forced them:

- **The emulated-dot tier** (drivers that do not report the packed int8 dot as
  accelerated: Polaris, Vega, older Intel): `gemm.kq_fma` (PR #112) failed
  gemma-3's row when forced and is now default off on every device (with no int8
  arm running, the compensated sum had fixed that float-row gap; S10 removed it,
  so the pre-plan-23 `FloatNoCoopmat` `TABLE` row reopens until S9 retires
  `TABLE`); `gemv.kq_fma` (PR #107, default on there) passes the whole gate
  forced but is further from the reference on gemma-3, inside its bound, so it
  stays on (the owner's rule: a kernel that passes its rows stays on). The
  figures are in B-KQ-FMA-GEMM-UNVERIFIED.
- **To do:** for every default that depends on a device fact (the tuning
  parameters in `tuning/families/` whose default is a rule, and every kernel
  tier chosen from capabilities: no f16 matrix units, no int8 dot at all,
  wave64-only, the integrated-GPU overrides), force that tier on the RX 7900 XTX
  and the integrated GPU where the hardware allows it and run the whole
  `gpu_seam_tolerance` gate. A parameter whose default-on value fails a row that
  its other value passes goes default off, with its figures in the changelog and
  here. One that stays inside its bound but sits further from the reference than
  its alternative is reported to the owner, not switched.
- **What forcing cannot show:** a driver's own code generation. A tier forced on
  RADV says what the kernels compute, not what a GCN card's driver does with
  them. Those rows need the hardware (the contributor has an RX 580).
- Which forcing knobs exist: `INFR_COOPMAT=0` (honoured by the test helpers
  since the PR #112 follow-up), `INFR_TUNE=<param>=<value>`, and the
  `kernels.vulkan.*` switches. A tier with no forcing knob is a gap to list.

### B-PR-AUDIT-2026-11-26 — findings the second pass over the 2026-11 pull requests left open

Findings of the second review pass over PRs #111 to #118 and our follow-up
commits from `1b292bb5` on, none fixed yet.

**Left from #113, #114, #116 and our follow-up (`f492c19a`, `fc8511e4`):**

- **LFM3's `head_count_kv` refuses a negative entry as `holds I64(-1)`**
  (`lfm3_layer_kinds`), where the other readers say "must be positive"; it is
  refused either way. Its zeros are layer markers, so "positive" would misstate
  that key.

To fix:

5. **Older, lower:** the Vulkan prefill's `kvdeq_k`/`kvdeq_v` scratch for a
   non-f16 KV side (two buffers of two bytes an element, up to the full context)
   is priced by nothing (about 128 MiB for Qwen3-14B at 32768 tokens; not
   checked whether `ACT_RESERVE_PAD` absorbs it); the multi-GPU backends' names
   fail `kv_ladder_fmts`'s backend check, so a named KV format silently
   allocates f16 there.

**Left from #111, #115, our rope follow-up and our MoE outlier-quantizer
commits:**

- **Plain `Recorder::dispatch` sites whose 1-D count can pass the guaranteed
  65,535 at a real shape, not changed** (each runs only where the tier is taken;
  RADV reports an x limit of 4,294,967,295, so nothing here can show a failure):
  the int8-coopmat prefill GEMMs (`matmul_i8cm_*`, `m/128 * n/16` workgroups:
  114,688 at an 8192-row chunk of a 28,672-wide FFN); the f16 coopmat GEMMs
  (`matmul_native_off`, `_f16a`, `_f32a`, `matmul_f8cm_*`, `matmul_bf16cm`, at
  most `m/64 * n/64`: 57,344 there, past the limit only above an 8192-row
  chunk); `matmul_native_cm8` (the Arc opt-in tier, on ANV, which enforces the
  minimum) at a multi-row lm_head; the flash-attention prefill's combine
  (`mpad * nh`, 524,288 at 8192 rows of 64 heads) and `tile_wg`; the split-KV
  combine in `attn_kv_split_impl` (`rows * nh * 4`, past the limit once
  `rows * nh` passes 16,383; whether that path takes so many rows was not
  checked). The fix is `dispatch_wide` plus the flat-index rebuild in each
  shader, which most of these do not have.
- **`moe_ep_band_remap` still records through plain `dispatch`:** its shader
  indexes by `gl_GlobalInvocationID.x`, so it cannot take `dispatch_wide`'s
  split without a shader change. Correctly sized it passes the limit only past
  4,194,240 assignments (a 524,288-row chunk at top-8).
- **Not reproduced:** the old remap's 65,536-workgroup grid at an 8192-row top-8
  chunk was shown by arithmetic, not on a device that enforces the minimum (no
  such device here). The resized remap was run on a real model only at world=1
  (Qwen3-30B-A3B Q4_K_M, `INFR_EXPERT_PARALLEL=Vulkan0`, greedy text the same
  with the old and new sizing); world=2 on a real model was not run, since the
  integrated GPU here lost the device holding the replicated 30B model before
  (`ep_matches_single_device_synthetic` covers world=2 on tiny experts).

- **A recorder dropped without `finish` leaks its segment timestamp pool:**
  under the validation layer,
  `embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route` each end in
  `VUID-vkDestroyDevice-device-05137`, "1 leaked objects … VkQueryPool", on both
  GPUs, on `5135b8b5` as well. Each test gets a refusal from a recorder op and
  drops the `Recorder` unfinished; `Recorder` has no `Drop`, and
  `seg_query_pool` is destroyed only on the finish and discard paths. Whether a
  production error path drops a recorder the same way was not checked.

To fix:

8. **Builds no op-level test dispatches:** `native_gemm_mmq_q4k_xpg` (the paged
   64-row tile); the dense resident and `_streamed` builds are held to the host
   only at a loose bound and to each other bit for bit, on shared staging code;
   `moe_ffn_batched_experts_hi_switch` reaches one `_hi` tile at one superblock;
   nothing tests the layer-span `part_of_routed` mark in the seam's graph
   builder.
9. **To re-measure:** the cost of `quant_q8.experts_hi` (changelog and
   `docs/testing/gpu-tolerance.md`, "Speed") was measured before PR #111, which
   adds prefetch registers to the `_hi` builds. The changelog entry for PR #111
   says "instead of byte by byte", which is true of the scales only; activations
   and nibbles were word loads already.

**Left from #112, #117, #118 and their follow-ups (read, nothing run on a
GPU):**

10. **The MTP gating for penalties and `logit_bias` is unobservable, and the
    released changelog describes it as live. Decision for the owner.**
    `mtp_enabled()` returns `false` (MTP is parked), yet the `0.4.0` section of
    `CHANGELOG.md` says an MTP-enabled model now applies a request's penalties
    ("An MTP-enabled model applies a request's penalties.") and that a request
    carrying a `logit_bias` skips the MTP draft-verify loop, and the logprobs
    entries describe skipping that loop too. The section is released, so the
    options are: (a) edit the `0.4.0` section to say MTP is parked, which makes
    the released text true but rewrites released history; or (b) leave it and
    state in the first release that un-parks MTP what the gating does, which
    keeps released history as it was and leaves the wrong claim in the file
    until then. If MTP is un-parked: no MTP entry point (`generate_mtp_spec_*`)
    takes a `RequestCtx`, so that path would also ignore the request's
    temperature, top-p, top-k, seed and min-p, miss the stop-sequence abort, and
    never see the server's deadline or a disconnect; a slot would be held until
    `max_new`.

Not looked at in the third part: the tolerance-doc and harness edits of
`022f34c9`; whether resident buffers and streamed arena slots leave the few
bytes of tail slack the Q4_0 decoder reads past a weight's last block (the same
pattern the existing word-load decoders use); `cancel_on_hangup`, `arm_deadline`
and `DoneGuard` beyond their call sites; the Metal backend; the CI workflow
edits.

### B-KQ-FMA-GEMM-UNVERIFIED — `gemm.kq_fma` stays off until it passes the float rows and the prefill is f32 throughout (2026-11-26)

**Kind:** open work; S4 of plan 12 (last present at `90540239`), the rest of
which is plan 16. PR 112's fp32 K-quant prefill GEMM (`native_gemm_kq_fma`,
chosen in `nc_gemm_choice` through `kq_fma_plan`) is on `main` as the tuning
parameter `gemm.kq_fma`, off by default on every device (the owner's accuracy
rule, B-DECISIONS-2026-11-26: a default-on kernel that fails a row its
alternative passes goes off).

Recorded in `docs/testing/gpu-tolerance.md`, "Mixing f32 and int8 prefill
Linears".

Open:

- **No device class has a measured row:** RX 580 (real GCN), Intel Arc without
  f16 cooperative matrices and the MX550 each need one, plus the speed A/B
  against the tier's other prefill kernels (the plain tile's A/B against the
  Kahan tile is in `docs/testing/gpu-tolerance.md`, "The fp32 K-quant prefill
  GEMM in the float runs"). The XTX under `INFR_COOPMAT=0` is a stand-in, not a
  class.
- **Plan 16 owns the default** (`docs/plan/16-float-lineup.md`, class (b), GCN).
  Also owed from plan 12's S4: a forced `pp512` against the int8 kernel on the
  RX 7900 XTX, and on the RX 580 (the reporter's card) a `pp512` against
  llama.cpp with a profile; the contributor's figures are in `CHANGELOG.md`.
- **To turn it on, the tier's prefill has to be f32 throughout:** an f32 tile
  for what `nc_gemm_choice` still sends to `mmq` there. On gemma-3 that is Q5_0
  (q/k/v, gate/up) and Q8_0 (v, the head), plus any Q4_0/Q4_K/Q6_K Linear whose
  `in_f` is not a multiple of 256 (all of gemma-3's, `in_f = 1152`); in general
  every format of `infr_core::tensor::MOE_MMQ_DTYPES` the tile does not cover.
  Then the run is in the Float class and the default can go on once the tile
  meets the float rows under the gate in force.
- **Not established why the mix is worse than all-int8.** The guess, untested:
  error cancellation between the int8 Linears that a partial switch to f32
  breaks. Ruled out by runs that did not move the figures: the activation memo,
  split-K, the kernel at gemma-3's shapes. All-int8 gemma-3 is itself at worst
  KL 0.31 at position 13 on this tier, an accuracy gap that belongs to
  B-DECISIONS-2026-11-26 ("the remaining routing gap").
- **The default is outside the Int8 row's mean and cosine bounds** on gemma-3's
  `gpu` configuration under `INFR_NO_COOPMAT=1` (RX 7900 XTX, RADV, prompt 1,
  2026-12-03): mean KL 6.3767e-2 against 2.7e-2, cosine 0.684093 against 0.7106,
  with `gemm.kq_fma` on or off. Not looked into; the measurement is in
  `docs/testing/gpu-tolerance.md`, "Mixing f32 and int8 prefill Linears",
  "Recorded 2026-12-03".
- **The plain tile's XTX figure is unreconciled** (`1.7e-3` on 2026-11-26
  against `2.56e-3` pre-plan-23 at prompt 1 prefill;
  `docs/testing/gpu-tolerance.md`, "The fp32 K-quant prefill GEMM in the float
  runs"). Under the AMD Windows driver the Kahan ("fixed") tile, which S10
  removed, was further from the reference than the GEMV on the XTX at gemma-3
  prompt 1 prefill (4.8e-4 against 3.0e-4, inside the row's 1.8e-3), although
  per op it was closer than the GEMV on every `nc_gemm_parity` case on that
  card. Not looked into; the open question, for S1 of plan 16 before the tile
  goes on under Float, is whether the plain tile shows the same.
- **`gemv.kq_fma` (decode, PR 107, on by default on that tier) has the same
  shape**: f32 decode GEMVs for Q4_K/Q6_K among int8 ones. The whole
  `gpu_seam_tolerance` gate on the RX 7900 XTX under `INFR_NO_COOPMAT=1`, with
  `gemm.kq_fma` off, passes 14 of 14 both with `INFR_TUNE=gemv.kq_fma=false` and
  `=true`, so the default was left on. Int8 `gpu` row, decode rows, worst KL off
  against on: gemma-3-1b is further out with it on at every prompt (prompt 0
  1.52e-2 to 1.61e-2, prompt 1 6.04e-2 to 9.06e-2, prompt 2 0.173 to 0.189; mean
  KL 3.80e-3 to 4.29e-3, 1.24e-2 to 1.30e-2, 6.77e-3 to 7.15e-3), all inside its
  bounds; Qwen3-0.6B (worst 0.20 to 0.61 times off's), Qwen3.5-0.8B (0.08 to
  0.31 times), ERNIE-0.3B Q4 (0.35 to 1.03 times) and LFM3 Q4 (0.55 to 1.08
  times) mostly come closer. Whether gemma-3's smaller margin is acceptable is
  the owner's call; S8's full float lineup would make the question moot.
- `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` skipped as a
  whole on the integrated GPU under `INFR_TUNE=gemv.kq_fma=true` ("ernie-21b-moe
  cannot run on this device") where the default run went through; not looked
  into.
- Not verified: the shared-memory check and the wide-grid fallback ran only on
  fixtures, `kq_fma_plan` tests and a synthetic `maxComputeWorkGroupCount[0]`
  (`TEST_KERNEL_LIMITS`).

### B-ANV-F16-ROUNDTRIP-FOLD — Mesa folds an f16 round trip back to f32 (2026-11-29)

**Kind:** findings left by the fix, not fixed.

Mesa's NIR treats `f2f32(f2f16(x))` as foldable to `x` unless the conversions
are marked exact, and on ANV it does fold it. GLSL has no way to mark a
conversion exact (`precise` decorates the arithmetic, not `OpFConvert`). That
broke the two-code quantizer's block-sum remainder (fixed in `edd85852`:
`quant_q8.comp`'s `-DLO` build now rounds with `f16_round`, on the bits). Seen
in an `INTEL_DEBUG=cs` NIR dump on the Raptor Lake-U iGPU; a variant with only
those two `OpFConvert`s decorated `NoContraction` kept them. Left:

- **`mlround` in `attn_partial.comp`.** It rounds the inline dequant through
  `f16vec4` so that it matches the f16 prepass bit for bit, and its comment says
  that round survives. In the NIR dump of the inline Q4_0 `attn_partial` build
  on ANV there is no `f2f16` after `d*(nib-8)`, so the round is folded there and
  the inline path can differ from the prepass (inferred, not observed). Not an
  accuracy defect: the folded value is closer to the exact dequant. No test
  shows it on that device: `attn_partial_mainline_matches_prepass` uses blocks
  with `d = 1.0`, where every value is exact in f16; `kv_addr_parity` is the
  byte-identity check that would. Fixing it means bit-op rounding in the decode
  attention loop, which needs a perf measurement and a test with non-trivial
  scales.
- **A driver that flushes f16 denormals.** `f16_round` keeps an f16 subnormal
  block sum (under 2^-14) that such a driver's `sact` store or read could flush
  to 0, so `sact + slo` would then miss it, by at most 6.1e-5 absolute.
  Theoretical: the devices that run `gemm.mmq_lo` keep f16 denormals, and a
  flushing device would flush a subnormal `dact` too.

### B-DP4A-GEMMA3-INT8 — gemma-3's int8 rows on the non-coopmat dp4a tier: what the two-code fix leaves (2026-11-28)

**Kind:** findings, unfinished checks, a tuning candidate.

Localized and fixed on the Windows machine (the Ryzen integrated GPU, and the RX
7900 XTX with `INFR_NO_COOPMAT=1`, AMD proprietary driver 2.0.353):
`docs/testing/gpu-tolerance.md`, "gemma-3 on the non-coopmat dp4a tier". The
prefill GEMM of that tier (`NcGemm::Mmq`) runs on two int8 codes per activation
when the Vulkan tuning parameter `gemm.mmq_lo` is on. It is off by default: both
AMD devices pass gemma-3's gate on one code at `infr tune check`'s prompts, so
they keep the speed. What is left:

- **The dp4a K-quant tile off on the RX 7900 XTX without coopmat** (the AMD
  session, 2026-11-29, `a314dafc`, AMD Windows driver 2.0.353, `infr bench -r 3`
  pp512, 4 rounds flipped, load 0.1 to 9.7%): the figures are in
  `perf/devices/rx7900xtx-amdwin.md` and
  `perf/devices/raphael-amdwin-ddr5-6000-64gb.md`. gemma-3 passes either way
  with two codes. No row: no shipped default runs that path there. The Ryzen
  iGPU wants the tile on.
- **Intel Xe1 under ANV: the class row is swapped; MoE is unchecked there.**
  `intel-xe-lp-anv-integrated-mmq-lo` sets `gemm.mmq_lo = true` in place of the
  former `device.i8_dot = false` row, gated on the Raptor Lake-U iGPU on
  2026-11-28 (the row's source holds the runs). The routed experts' `_xp` GEMMs,
  which `gemm.mmq_lo` does not reach, run on one int8 code again on that class,
  and no MoE model was checked there: the smallest MoE the engine supports,
  ERNIE-4.5-21B-A3B Q4_K_M (about 13 GB), does not fit the gate laptop's 15 GiB
  of host memory. The owner chose to land the row with that gap open. To close
  it:
  `infr tune check --dev <Intel iGPU> unsloth/ERNIE-4.5-21B-A3B-PT-GGUF:Q4_K_M`
  on an Intel Xe1 machine with enough memory, or on a smaller MoE once one is
  supported.
- **The one-code investigation on the Raptor Lake-U iGPU, and llama.cpp's KLD
  there:** recorded in `docs/testing/gpu-tolerance.md`, "gemma-3 on the
  non-coopmat dp4a tier".
- **The RX 7900 XTX without coopmat fails gemma-3's Int8 row on one code at
  `measure_gpu_tolerance`'s 33-token prompt** (prefill mean 5.97e-2 over
  2.7e-2), while `infr tune check` passed it in the localization runs (prefill
  mean 1.35e-2). The device runs coopmat at its defaults, so no row was added
  (the owner's call); a device class that runs this tier for real and sits that
  close to the bound would want the parameter.
- **The two-code tests skip where the int8 dot is off**:
  `two_code_gemms_match_the_exact_dot`,
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`,
  `int8_kernels_keep_f16_subnormal_scales` and `two_code_linear.rs`'s
  `mmq_lo_runs_two_codes_through_the_adapter` need `caps.i8_dot`. The streamed
  tests in `streamed_nc_gemm.rs` skip on a coopmat device unless
  `INFR_COOPMAT=0`.
- **f16 subnormal scales are not the Intel cause.**
  `int8_kernels_keep_f16_subnormal_scales` passes on Intel (RPL-U, Mesa 26.3.1
  ANV, the Intel session's run of an earlier build of the test, worst error
  9.6e-8 of the term sum) as on both AMD devices. A driver that flushed them
  would still lose decode accuracy; the fix for one is a `DenormPreserve`
  (16-bit) declaration armed by a probe, as `arm_f16_rounding` arms
  round-to-nearest. Not built. `store_q8.comp` (the q8 KV cache) stores its
  block scales the same way.
- **The int8 decode GEMVs keep one code** (`mmv`, `mmv_mw`, `mrow`): with two
  codes in the prefill, gemma-3's decode means stay at 9e-5 to 1.5e-2, all of it
  theirs. Two codes there would read each weight twice per token; the option, if
  a device needs it, is a fused kernel that reads the weight once for both.
- **The routed experts' batched GEMMs keep one code** (the `_xp` tiles), as do
  the int8 coopmat K-quant GEMM and the coopmat tier's own Q4_K `mmq` arm.
- **Tuning candidate: `TILE_BKS=1` in the dp4a K-quant GEMM's two-code build**
  (`native_gemm_dp4a_{q4k,q5k,q6k}_lo`, one k block staged per step): a scratch
  build of the first two-code build ran Qwen3-1.7B pp512 faster with it on the
  7900 XTX without coopmat and slower on the integrated GPU, in single runs
  whose output was not recorded, so no figure is quoted. It wants a per-device
  tuning parameter and a proper A/B on the fixed build. Two codes on the
  32-element formats only was measured and dropped (ten times the distance); no
  way of skipping the second code per block was found that keeps a guarantee.
- **Not understood:** a scratch build that raised f16-subnormal block scales to
  the least normal value moved prompt 1's prefill rows, where a NaN-scale build
  shows no block with a subnormal scale, while a synthetic comparison found its
  other blocks bitwise unchanged.
- **`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` fails on the
  RX 7900 XTX** ("ernie-21b-moe: mmv_mw.moe_float (shipped on) changed the
  logits bits", B-ERNIE-MOE-FLOAT-BITS's text), with `INFR_NO_COOPMAT=1` (on the
  first build, which ran two codes there by default) and at the defaults on
  `0642de45` plus the change. At the defaults the two-code path is not reached,
  so the change is not its cause there; without coopmat it was not run without
  the change.
- **`slo` in f32 costs the integrated GPU about 2.6% of Qwen3-1.7B pp512 with
  two codes on**: 138.87 to 135.22 t/s under `agent-lock perf` (six rounds,
  total CPU load 1.5 to 9.1%), the f16 build based on `main` at `3cadb520`
  against the branch tip based on `2ce44bc1`, so `main`'s changes between the
  bases are not separated out. gemma-3-1b measured −0.3% and the 7900 XTX
  without coopmat −0.6%/+0.4% in a busier window. Storing the integer part as
  int16 beside an f16 correction takes the same four bytes per block, so the
  lead is the read itself: the dp4a K-quant GEMM's staging of `slo`
  (`kq_stage.glsl`'s `pre_as2`), which Qwen3's Q4_K/Q6_K Linears go through. The
  parameter is off by default, so no shipped default pays it.
- **A single NaN among finite values is not covered at the quantizer:** both AMD
  devices' subgroup max drops it, so `quant_q8`'s plain and `-DLO` builds alike
  give the block a finite scale (the NaN element's code is whatever the device's
  float-to-int conversion makes of it). An all-NaN block is covered by
  `two_code_quantizer_matches_the_plain_one_at_f16_range_edges`.
- **Not run:** Intel ANV with the fix, RADV, GCN.

### B-GQA-DECODE-PARKED — a GQA-batched decode attention pass, parked (2026-11-28)

**Kind:** considered and declined for now. Recorded in
`docs/perf/vulkan-decode.md`, "A contributor's GQA-batched decode pass, parked".

`attn_nc_fa.pv_unroll8` (shipped in 30effffb, default on) has not been measured
on the iGPU or the XTX with `INFR_COOPMAT=0`; no table row sets it.

### B-DECISIONS-2026-11-25 — owner's decisions still open (2026-11-25)

**Kind:** decisions taken by the owner on 2026-11-25 whose work is open. Delete
a line when its work ships.

- **Item 5, the spilled session's chunk.** A spilled cache runs at the shortest
  prefill chunk unless `INFR_UBATCH` pins one (`docs/config.md`, `[kv]`).
  Measure decode and prefill for a short against a tall prefill chunk on a
  spilled session (RX 7900 XTX under `INFR_MAX_VRAM`, quiet window). Change the
  default where the result is clear; bring a real trade-off back to the owner.
  The decode side of spill-before-stream against stream-first is the first
  bullet of B62, "A decision the orchestrator made, open to the owner's veto,
  not measured"; its prefill side is not covered there and stays owed here.

- **Item 9, sampler order: match llama.cpp.** Top-p on the raw probabilities,
  temperature last, in `sampling.rs`, `infr-cpu`'s `sample_token`,
  `sample_topk.comp` and the Metal sampler together; a test at logits
  `[2, 0, 0]`, temperature 0.6, top_p 0.9; decode speed check. Not built:
  `truncated_softmax` (`sampling.rs`) still cuts the nucleus on tempered
  probabilities, and the other three copy that order, so below temperature 1
  infr's nucleus is systematically smaller. At the test's logits llama.cpp keeps
  all three tokens (raw 0.787 / 0.107 / 0.107) and draws token 0 at 0.933;
  infr's tempered 0.933 already passes the cut, so it always draws token 0.
  infr's order is HF transformers', whose `generation_config` the
  `arch_sampling` defaults come from. The switch re-pins the GPU parity and
  `reference_full_sort` tests.

### B3 — the VNNI kernels' bounds assertions run on the dev box, not in CI

**Tag:** CR-U3 coverage gap · **Blocked on:** CI hardware

Corrected 2026-11-12: the dev machine (Ryzen 9 9950X3D) has `avx512_vnni`, so
`cargo test -p infr-cpu` there does run the `*_vnni` kernels and their
`debug_assert!`s; the earlier form of this entry said no machine did. What is
unknown is whether the GitHub runners have it — the SIMD tier tests cover only
the tiers the runner's CPU reports, so in CI the VNNI tier may be compiled and
skipped. To close it: log the detected tier in the test output and read one CI
log, or add a job that runs `cargo test -p infr-cpu` under an emulator (Intel
SDE).

### B4 — tensor-parallel has no automated coverage

**Tag:** CR-C10 · **Blocked on:** CI hardware

`TensorParallelBackend` needs ≥2 physical GPUs, so nothing in CI exercises it.
The C10 byte-accounting bug (KV checkpoints allocated at `full/W²` while the
copy moved `full/W`) went unnoticed because of this, and was only caught when an
unrelated bounds guard turned it into an error.

The fix landed with unit tests on the pure parts — `TpBuffer::len_bytes()` per
kind, `shard_bytes`' divisibility guard, and the
`shard_bytes(len_bytes()) == per-rank` round trip — but the real path is still
unrun.

**To do:** a two-GPU smoke run with tensor parallelism on — there is no
`--tensor-parallel` flag; it is `multi.tensor_parallel` (`INFR_TENSOR_PARALLEL`,
or `--set multi.tensor_parallel=…`). The KV-checkpoint path was exercised by
MTP, which is parked (`mtp_enabled()` returns `false`), so while MTP stays
parked a smoke run proves the sharded forward pass but NOT the checkpoint bytes;
that half needs another caller of the checkpoint path, or MTP revived. Worth
doing once by hand even without CI.

### B7 — decode at depth: width by workgroup count is still open

**Tag:** measured 2026-08-02 · **Blocked on:** nothing

The largest remaining gap to llama.cpp is decode at depth, not prefill.
Qwen3-30B-A3B Q4_K_M on a 7900 XTX against `llama-bench c629da5` loses at depth
while `pp512` holds parity; the depth rows are in `perf/vulkan-long-context.md`,
"Decode at depth, pre-slice-3a (`backlog.md` B7)". (Those are the PRE-slice-3a
baselines; `INFR_TUNE=attn_decode.enabled=false` reproduces them.)
`attn_partial_bda` is **59% of decode GPU time** at d32768 and scales exactly
linearly with KV.

The two declined designs, and what the oracle does instead: recorded in
`docs/perf/playbook.md`, "Attention at decode depth (`backlog.md` B7)".

**Still open — (b) width by workgroup count.** Choose `w` from `nh * n_chunks`
against the device CU count rather than from depth. The sweep behind it is in
`docs/perf/playbook.md`, "Attention at decode depth (`backlog.md` B7)"; its
per-width table is in `9df7fbb3^:docs/backlog.md`. Needs shapes the probe never
covered — it only tested `nh=32 nkv=4 hd=128` — and its per-width numbers were
measured against the OLD reference, so the ratios overstate the remaining
headroom by the 4–8% slice 3a already took. Treat it as a mid-depth lever: it
does NOT close the headline gap, where the model is still ~0.64× at d32768.
Before leaning on that probe again, spend ten minutes on **the unexplained
9.6e-7 drift at w=32** — `attn_decode` itself is bit-identical, and neither
making every reduction `subgroupClusteredAdd(., 32u)` nor constant-folding
`sqrt(float(pc.hd))` reproduces it. Also note `dsplit_bench`'s "SHIPPED
reference" leg now measures `attn_decode`, so re-run it under
`INFR_TUNE=attn_decode.enabled=false` to compare against the old baseline.

**Still falling back to `attn_partial`** — each would need its own member of the
`attn_decode` family: planar-Q8 and mainline-inline quant KV (**this is what
gemma runs by DEFAULT at full context, so it is the biggest remaining coverage
hole**), the DiffusionGemma canvas mask, `rows > 1` (small-m spec-verify and
prefill), the bound-SSBO (non-BDA) dispatch, `chunk > 512` (only reachable above
~524k keys under `INFR_KV_OVERFLOW`), head dims other than 128/256/512, and a
RING cache on a `window == 0` layer (unreachable today — only SWA layers are
allocated as rings — and the static gate's row bound rejects it rather than
assuming).

Gemma above d16384 was the one place it lost (1.5% at d32768); a 2026-12-20
re-measure found the loss gone (`docs/perf/devices/rx7900xtx-radv.md`).

### B8 — what is still ESTIMATED after the measured-fit slice

**Tag:** re-measured 2026-08-04 · **Blocked on:** nothing; each item below is a
bounded piece of work, and none of them is currently causing a failure

The measured fit (`docs/internals/disk-streaming.md` §3.8, the 2026-08-04
record) stopped estimating the things the device can be ASKED about:
`reclamp_ctx_to_live_room` re-decides the window between the weight upload and
the KV allocation, against `DeviceMemory::alloc_room`. What is still predicted
at that point:

- **The activation reserve**, now re-fit to measured peaks with named MoE and
  DeltaNet terms and a 1.5x pad (`ACT_RESERVE_PAD`, sized by the worst arch
  measured — Qwen3.5-4B-MTP at 1.42x).
- **`memory.post_kv_reserve_mib`** (`docs/kernel-tuning.md`; the generic default
  is `POST_KV_DEVICE_RESERVE`) — the pipelines/descriptors the driver builds
  while recording the first forwards.

**What is left, in the order it matters.**

1. **The per-arch activation algebra is whack-a-mole, and the structural fix is
   known.** Every term in `dense_act_reserve_at` re-derives, in the seam, what
   `build_graph` (`runner/build.rs`, `runner/scratch.rs`) already declares
   exactly (`g.internal(...)`, each `batch * <width>`), plus what the Vulkan
   adapter's `pooled(...)` sites allocate. Fitting it per arch found three
   misses in one afternoon (MoE expert scratch, qwen35's DeltaNet mixer,
   qwen35's double-width `qg`) — each caught by the new warning, none by a test.
   The fix is to SUM the graph's `Internal` tensors instead of modelling them,
   which needs the graph buildable for a shape before the KV cache exists; today
   `BuildCx` is filled after the cold init, from the KV formats and window it
   settled. The pooled attention/MoE terms would still need the adapter's tier
   predicate (the old option 1).
   - **Another miss, 2026-12-08:** Qwen3.5-0.8B Q4_K_M on the RX 9060 XT (RADV,
     Mesa 26.3.1), main `40a9d669`, `infr bench -p 2048 -n 0` (ctx 2064,
     prefill_chunk 1024) warned `activation reserve too low`: `activation_peak`
     652871808 against `reserved` 551692288 (623 against 526 MiB, 18% short
     despite `ACT_RESERVE_PAD`). A gpu-allocator 0.28 branch with the activation
     recycler (`152d34ba`, on no branch now) showed the same peak and reserve,
     weak evidence that the allocator is not the cause. As with the earlier
     misses, the warning was the only thing that caught it. It holds under heapr
     (`heapr_vulkan`, the pool now): the same command on 2026-12-23 on the same
     card under Windows (driver 26.12.1), without the unread `gate_a` tensor,
     peaked at 647 MiB against 568 MiB reserved, 14% short. This pair of figures
     cannot be compared with the 2026-12-08 one: the score tile has been priced
     at 4 bytes a score since `bf49abc7` (2 before). Dropping `gate_a` took 8
     MiB off the peak and 12 off the reserve, because the pad applies to the
     term. The measured table on `ACT_RESERVE_PAD` predates the 4-byte scores,
     so re-measure it when the reserve is next fitted. The integrated Raphael,
     at prefill_chunk 128, stayed inside it (64 of 72 MiB).
2. **The chunk rung is still chosen pre-load, against the light weight
   estimate.** The re-clamp can LOWER it (`repin_ubatch_lower`) when that buys
   context, but placement's resident-vs-stream decision itself is unchanged and
   ~2% optimistic on weights. It self-corrects into a smaller window rather than
   a failure, so this is a context cost, not a correctness one. Whenever the
   reserve moves, re-check the rung a model settles on: gemma-3-12b went 256 →
   1024 rows at ctx 131072 in this slice (780 t/s, was 760), while gemma-4-31B's
   256 rows at d4096 and 1024 at `pp512` were re-measured in that slice and
   held.
3. **The context is ~1.5k tokens more conservative than the device strictly
   requires.** gemma-4-31B advertises 14 592 (the interim-margin build said 15
   872, and 19 021 was measured to miss by 2 MiB). The gap is
   `memory.post_kv_reserve_mib` + the allocator's own
   `memory.guard_headroom_mib` (both default 256 MiB, `docs/kernel-tuning.md`) +
   the reserve's pad. Reclaiming it means measuring the driver-side growth on
   more than one GPU first — 181 MiB is one sample, on one RADV version. The 14
   592 was measured while every estimate still added 64 rows per layer; those
   rows are gone (B13), so the figure is a little higher now and was not
   re-measured.
4. **Every measurement here is from one 7900 XTX on RADV.** The arena-tail
   percentage, the driver-side growth and the activation peaks are all
   Mesa/RADV/discrete numbers. An Intel or NVIDIA driver could report its budget
   with different granularity, and an iGPU shares the heap with the host.

### B12 — what the explicit `--ctx N` fit ladder still does not cover

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; the refusal shipped
(2026-10-28), these are its gaps

**Shipped:** `SeamModel::refuse_explicit_ctx` refuses, before any weight loads,
when `seam::kv_floor_alloc_bytes` (each side at the cheapest of the requested
format, f16 and q8_0, the ring wherever possible, the shortest prefill chunk)
exceeds `alloc_room()`. The runner repeats the check with the exact buffers
against the measured room between the weight upload and the KV allocation. Both
count only buffers of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`, and both
skip under `INFR_KV_OVERFLOW` and `INFR_VRAM_GUARD=0`. Observed on the iGPU:
Qwen3-0.6B at `INFR_CTX=1000000` is refused in under a second with the sizes.

**Gaps:**

- **The refusal ignores the weights**, so it covers only "the KV cache alone
  cannot fit". A window whose KV fits but KV + weights does not stops at dense
  placement's streaming-floor error, which now names the context and the KV size
  (observed on the iGPU: Qwen3-0.6B, f16 KV, `INFR_CTX=500000`). Folding the
  weights into the early refusal is provable only for a model that cannot stream
  them.
- **Observed now, on the integrated GPU only, under `INFR_MAX_VRAM`**
  (`seam::model::max_vram_tests`, Qwen3-0.6B with 1880 MiB of room above what is
  in use): `explicit_ctx_short_of_the_room_after_the_weights_is_refused`. Since
  the fit before the load prices the weights as the arena commits them, the
  upload staging and `POST_KV_DEVICE_RESERVE` (B-PRELOAD-CLAMP), the largest f16
  window it accepts (7 546) runs as asked. The post-load refusal is reached by a
  window the fit rejects and dense placement still takes resident, because
  `vulkan_moe_binder`'s residency prices the weights at their bare footprint and
  holds no reserve: asked 11 104 with `INFR_KV_TYPE_K/V=f16`, the largest window
  that footprint leaves, it is refused after the weights (1.19 GiB of KV against
  1.10 GiB left); a window whose f16 cache cannot sit beside the footprint stops
  at dense placement's streaming-floor error first (the gap above). Not run on
  the RX 7900 XTX.
- The DEFAULT-path refuse rung stays as narrow as it was: only "no usable
  context at all" may refuse, or every ordinary long-context model breaks on a
  24 GiB card.

### B13 — the KV estimate is the allocation: what plan 13 S2 left (2026-11-24)

**Tag:** vram fit · kv · qwen35

`seam::kv_bytes_estimate_fmt` sums `seam::kv_slot_allocs`, each buffer priced by
`Backend::kv_alloc_cost` (`infr_core::KvAllocCost`), and on Vulkan every
`BufferUsage::KvCache` buffer is its own `vkAllocateMemory` (`make_alloc`), so
the estimate is what the device commits for the buffers as far as the backend
measured it. Left:

- **The refuse rung leaves the snapshot out, against plan 13 S2's text.** The
  plan had `kv_floor_alloc_bytes` gain the snapshot term. It did not: the floor
  is documented and tested as never refusing a run that would have worked, and
  the snapshot is allocated on first use, the decode loop survives its refusal
  (B131), and a slot that never snapshots never allocates it. So an explicit
  `--ctx` that fills the device is not refused over it, and the MTP path can
  still fail a request on it.
- **Extra slots are divided, not priced.** `SeamModel::vulkan_slot_ctx` gives
  each of `n_slots` a context of one slot's fit divided by `n_slots`, so every
  term that does not scale with the context is counted once for all of them:
  - A recurrent layer's state and its snapshot. On Qwen3.5-0.8B, 2 x 20 201 472
    = 40 402 944 bytes (38.5 MiB) per extra slot. 20 201 472:
    `docs/models/qwen35.md`, after "State caches (decode)".
  - The sliding-window rings, the largest. With the ring on, each slot's window
    layers hold `kv_rows_at`'s `window + chunk` rows (rounded to 64) whatever
    its context. Arithmetic from gemma-3-1b-it's GGUF metadata, not a run: 26
    layers with a period of 6 leave 22 window layers, window 512 and the
    discrete 1024-row chunk give 1536 rows, and a row of K and V at f16 is 2 x 1
    KV head x 256 x 2 bytes = 1024, so 22 x 1536 x 1024 = 34 603 008 bytes (33.0
    MiB) per extra slot.
  - A V4 layer's compressor rings.
  - Since each KV buffer is now its own allocation, also its step's rounding and
    the per-allocation overhead per buffer per extra slot (up to a page per
    buffer on the integrated GPU).
- **What the device reports taken beyond the estimate, unexplained.** Measured
  2026-11-24 on the integrated GPU (RADV, RAPHAEL_MENDOCINO) through the
  runner's `kv_committed_bytes` (the live `alloc_room` before the KV allocation
  less after): Qwen3-0.6B Q4_K_M under `INFR_VRAM_LIMIT` 2640 to 2740 MiB, 335
  872 bytes past the estimate at every limit (56 buffers, about 6.0 KB each);
  `vram_limit_tests` rooms, Qwen3-0.6B 323 584 to 335 872 (56 buffers) and
  Qwen3.5-0.8B 163 840 to 188 416 (48 buffers). The allocations themselves
  commit exactly their price: infr-vulkan's
  `kv_buffers_commit_no_more_than_their_price` reads the process heap usage
  (`VK_EXT_memory_budget`'s `heapUsage`) and finds each dedicated KV buffer, 16
  bytes to 48 MiB + 8, at its size rounded up to 4096, nothing past. So the
  remainder is memory the device's budget loses outside this process's heap
  usage while the KV cache is allocated and zero-filled; kernel page tables for
  each new mapping are a guess, not verified. A one-off throwaway read of the
  room around plain allocations, without the runner, was not usable: on the iGPU
  it fell 12 464 128 bytes less than the heap usage rose for 56 buffers of 23
  MiB, and not at all for the same allocated again (`vram_info` clamps each
  heap's free figure to the heap's size, a likely cause, not checked). Not
  priced; the spill-reserve tests allow `RESIDUAL_SLACK` (16 KiB) a buffer for
  it, and `clamped_kv_commits_no_more_than_its_buffers_price` reads the process
  heap usage, which does not show it. At about 6 KB a buffer, a 15-slot V4 serve
  (15 x 272 buffers; 272: `docs/models/deepseek-v4.md`, "Buffers and rewind")
  would lose about 24 MB, under `POST_KV_DEVICE_RESERVE` (256 MiB), which covers
  it here. Pricing it would mean measuring it somewhere other than the UMA
  budget (the probe's per-allocation overhead reads the process heap usage,
  which does not show it); decide once it is measured on the RX 7900 XTX, where
  the budget is plain VRAM.
- **`kv_alloc_cost`'s probe: the blind spots that still hold.** A driver that
  rounds only allocations larger than 2 MiB + 4 further is not seen (a probe a
  word past `DEDICATED_MIN` would see more, but on the integrated GPU the pages
  a probe frees stayed counted as in use by the live budget, about 80 MiB of
  reported room for that one, so it was dropped); a class whose step changes
  between probes; and the host-visible memory type the UMA spill and
  `INFR_KV_OVERFLOW`'s host KV allocate in, which the probe does not measure
  (`dedicated_commit` allocates in a device-local type). The probe's
  measurements and the fix on the RX 7900 XTX are in
  `docs/perf/vulkan-uma-memory.md`, "The KV allocation-cost probe"; what that
  fix leaves open is `B-KV-PROBE-CHUNK`.
- **The allocation count.** Each KV buffer counts against
  `maxMemoryAllocationCount` (RADV reports 4 294 967 295 on both GPUs here;
  Vulkan guarantees only 4096, and a driver may report just that; none here
  does). 272: `docs/models/deepseek-v4.md`, "Buffers and rewind".
  `infr serve --parallel N` has no upper bound and allocates every slot at
  startup (`ParallelSeam::init_slots` forks them). 15 x 272 = 4 080, so against
  a limit of 4096 a V4 serve has room for 15 slots at most, fewer once the
  weights' own allocations are counted (one per arena block, a block being at
  most `maxMemoryAllocationSize`). Qwen3-0.6B's run holds 64 device memory
  allocations in all with its 56 KV buffers, and Qwen3.5-0.8B 57 with 48 (the
  `max_vram_tests` lines), so the rest of a run is a handful. `make_alloc`
  refuses a KV allocation that would pass the limit, naming the count and the
  limit (`admit_memory_allocation`, tested without a GPU). It reads the exact
  count of live blocks from the pool's heap (`Pool::blocks`, under the pool's
  lock), which holds the UMA spill and the host KV too, plus
  `raw_memory_allocations`, the ones the backend allocates outside the heap
  (every P2P export or import, `p2p.rs`, and the UMA probe's host-pointer
  import); there is no separate tally of pooled allocations. Best-effort near
  the limit: the check and the allocation are not atomic, and only KV
  allocations are admitted this way, so any other class past the limit fails
  inside the driver. Where it fires: at serve startup for `--parallel`; on a
  request for a session-pool fork (`SlotPool::pick`, which then recycles the LRU
  slot) and for a slot's first recurrent snapshot (the decode loop carries on,
  the MTP path fails the request, as for any refused snapshot). No up-front
  check that a configuration fits the count before the weights load; never
  exercised against a real 4096 limit.
- **To measure on Windows:** a session-pool fork during a request
  (`SlotPool::pick`) now makes one `vkAllocateMemory` per KV buffer of the new
  slot (bounded by `INFR_KV_SLOTS`; each already did a one-shot submit for its
  zero-fill). Not timed anywhere; the cost of an allocation on a WDDM driver is
  the question.
- **Wrappers that report no rounding make no budget decision with it.** The
  multi-device wrappers (`PipelineBackend`, `TensorParallelBackend`,
  `ExpertParallelBackend`) forward neither `kv_row_align` nor `kv_alloc_cost`.
  Their `Backend::memory` is `None` too: `reclamp_ctx_to_live_room` then returns
  the context at once, and the runner's post-load `refuse_unallocatable_kv`
  returns `Ok` without calling its fit closure (`kv_guarded_bytes` is `None`
  without a room). So through those wrappers only the `KV cache allocated` debug
  line uses the default cost; no budget decision does. Read in code. Metal keeps
  the default (`KvAllocCost::IDENTITY`); what a Metal shared buffer commits was
  not checked.
- **A split model and KV allocations past two per layer.**
  `PipelineBackend::next_kv_device` places `KvCache` allocations by pair index
  and, on more than one device, refuses any past `2 x n_layer`
  (`kv_past_the_last_layer_is_refused_across_devices`). Neither a recurrent
  snapshot nor a V4 compressed buffer reaches it today: `dense_multi_gpu_guard`
  refuses recurrent-state and MoE models (V4 is MoE) under `INFR_PIPELINE` and
  `INFR_TENSOR_PARALLEL` before anything is allocated. If those guards were
  lifted, V4's cold init would fail on its first compressed buffer
  (`alloc_dsv4_comp_bufs` runs after the pair loop), and a snapshot would be
  refused on first use: the decode loop carries on without it, MTP fails the
  request. Read in code, not run.
- **Coverage of the clamped runs.** `clamped_default_ctx_allocates_its_estimate`
  and `clamped_kv_commits_no_more_than_its_buffers_price` run Qwen3-0.6B and
  Qwen3.5-0.8B on the integrated GPU only. No qwen35moe file is cached, so its
  expert budget was not run. gemma-4-31B's documented context (B8) was measured
  with the 64 rows and not re-measured.
- The MTP head's own K and V cache stays outside the fit (B-MTP-UNPARK).

### B-GUARD-POOLED — what the pooled-block charge left (2026-11-24)

**Tag:** vram guard · vram fit · **Blocked on:** nothing

`VulkanBackend::check_vram_commit` charges a device-local allocation what it
commits (`pool::Commit`): an allocation of its own its size, a pooled buffer
nothing when it fits the free space of an open block, and the whole block when
it opens one (checked even below `VRAM_GUARD_MIN_ALLOC`). `pool::Pool` holds a
heapr heap over `heapr_vulkan`'s backend behind one lock and is the only way to
reach it; the guard's check runs under that lock, from the plan the heap is
about to commit, before the allocation it admits. Left:

- **The fit reserves activations in bytes; the estimate's margin is what covers
  the blocks.** The guard charges a new shared block whole, but the context fit,
  the post-load re-clamp and placement still hold back `dense_act_reserve_at` in
  bytes. Measured only on gemma-4-12b Q4_K_M (RX 7900 XTX, RADV) plus the small
  `max_vram_tests` models: activations peaked at 153 MB with a 128-row chunk and
  1.12 GB with a 1024-row chunk, against reserves of 0.38 to 2.77 GB.
  `auto_ctx_prefills_full_chunks_on_a_large_model` with the reserve scaled down
  (a throwaway edit): the 1024-row chunk ran at 30 % of the reserve and was
  first refused by the guard at 20 % (10 500 MiB of room); the default chunk ran
  at every factor down to 10 %. So the estimate carries at least about 3.3 times
  what the 1024-row prefill needed there. Not measured on any other model,
  driver or GPU.
- **Considered and declined: pricing the reserve in whole blocks.** Recorded in
  `docs/perf/vulkan-uma-memory.md`, "The budget guard's pooled-block charge".
- **No live budget, no change.** Without `VK_EXT_memory_budget` every request is
  still charged its size against `device_used`, which counts each
  sub-allocation's size and never a block's free tail, so there the guard
  under-counts blocks. Making it count blocks whole needs a decision on the
  unified-memory spill (`device_local_room` reads it too) and a device without
  the extension to test on; none here lacks it.
- **`Pool::allocate`'s `live` argument is always `has_mem_budget`.** `charged`
  returns the request's size when it is false (the guard's fallback tally), so
  the pool could hold the flag itself instead of every caller passing it; no
  caller passes anything else.
- **The unified-memory spill still diverts a buffer that fits an open block.**
  `make_buf_ex` spills any `GpuOnly` buffer to the overflow heap once
  `device_local_room` is short of its size plus a margin, block room or not; it
  is charged its size there (the spill is decided before the guard).
- **Cost:** recorded in `docs/perf/vulkan-uma-memory.md`, "The budget guard's
  pooled-block charge".
- **The large-model run is discrete only in the gate.**
  `auto_ctx_prefills_full_chunks_on_a_large_model` (gemma-4-12b, skipped when it
  is not cached) skips on an integrated GPU: the integrated GPU here took 430 s
  for it (passing). It runs four rooms at the default chunk and at a pinned
  1024-row chunk.
- **`a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` on a
  unified-memory device.** Where the device-local heap's room is under the
  request plus `UMA_SPILL_MARGIN`, `make_buf_ex` spills the probe buffer to the
  overflow heap, charged its own size, and the test's expected refusal would not
  come. Not observed on the integrated GPU here.
- **Not checked: that RADV's reported heap usage counts a shared block in full
  from the moment it is allocated,** which the whole-block charge relies on. The
  guard tests pass on RADV, which is indirect evidence only.
- **The driver's reported usage lags this process's frees.** Measured on the RX
  7900 XTX: the first reading after gemma-4-12b's session was dropped was 4 456
  771 584 bytes, and it settled at 1 832 218 624 half a second later. A
  `max_vram_tests` limit built on the first reading left the next test gigabytes
  of extra room (the 2026-11-24 flake in
  `clamped_default_ctx_allocates_its_estimate`, and, inferred from the same
  mechanism rather than observed, a streaming-floor error in
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused` after its probe
  backend was dropped); `settled_use` (now in
  `crates/infr-llama/tests/support/vram_settle.rs`) waits for the figure to
  settle, and every session's limit is built on a reading taken just before it,
  through one reader backend the test process never drops. Separately, other
  processes on the shared GPU moved the reading by 60 to 77 MB within one
  `auto_ctx_before_the_load_is_the_ctx_after_it` run (observed twice on the RX
  7900 XTX, 2026-11-24), past `AGREEMENT_SLACK`; that test now runs such a room
  once more and fails only if it fails again. Anything in the product that reads
  the room right after freeing a large session (a serve that swaps models) sees
  the same lag; not investigated.
- Not run on Windows, Metal (which has no gpu-allocator) or any driver other
  than RADV.

### B-PRELOAD-CLAMP — what the pre-load fit still cannot price (2026-11-24)

**Tag:** vram fit · **Blocked on:** nothing (staging term resolved 2026-12-09 in
S2a; remaining items are inherent or low-priority)

On Vulkan the fit before the load (`SeamModel::preload_held`) holds back what
the post-load re-clamp (`seam::reclamp_ctx_to_live_room`) will measure: the
weights as the resident arena commits them at the least
(`seam::weight_arena_floor` over `seam::weight_upload_units`, the arena's
geometry from `VulkanBackend::weight_load_cost`) plus the pre-load tail/driver
allowance (`seam::with_preload_weight_overhead`), the upload staging past the
reserve (`seam::staging_past_reserve`, `0` today since the ring is freed and
reclaimed before the re-clamp reads the room), and `POST_KV_DEVICE_RESERVE`. The
re-clamp never keeps less than `min(MIN_SESSION_CTX, window)`: below it, it
spills at it under `kv.overflow`, and otherwise refuses (`seam::post_load_ctx`).
Left:

- **The staging ring term and post-load release (resolved 2026-12-09 in S2a).**
  Before S2a, the staging ring stayed live until after KV allocation, so the
  pre-load fit held back the full 128 MiB ring beside `POST_KV_DEVICE_RESERVE`
  (costing 108–816 tokens on integrated GPUs where the driver charged ~12.4 MB
  less than the ring's size, and refusing models on the 2 GiB MX550). The
  2026-11-24 throwaway probe had read `alloc_room` straight after the drain
  (`+0 ms`) and seen `0` returned; live 2026-12-09 measurements explained why.
  On NVIDIA MX550 (driver 620.85.02), freeing the `4 × 32 MiB` ring updates
  `VK_EXT_memory_budget` synchronously at `+0 ms` (+384 MiB immediately). On
  Intel Xe1 (Mesa 26.3.1 ANV, `i915` UMA), ANV subtracts 128 MiB from
  `heapUsage` at `+0 ms`, while `i915`'s async BO-free workqueue takes ~2 ms to
  return the `shmem` pages to `MemAvailable`, so `heapBudget` drops -128 MiB at
  `+0 ms` (net `0` returned) and rebounds +114–128 MiB at `+2 ms`. The runner
  now closes the weight-load scope before `reclamp_ctx_to_live_room`,
  `VulkanShared::drain_staging_ring` polls raw driver availability
  (`max_vram = None`, `held = false`) every 2 ms (up to 100 ms; 0 sleeps on
  synchronous drivers) until at least 3/4 of the counted ring bytes reappear,
  and pre-load fits hold back only `staging_past_reserve`.
- **Not priced, and not knowable before the load:** tails first-fit strands past
  the floor (none on the two cached models; gemma-4-31B's 2.20% tails were
  measured before the floor existed, and how much of them it covers was not),
  the driver's own memory during the load (the 0.3 MB above on the RX 7900 XTX,
  none on the integrated GPU), and memory another process takes meanwhile. Each
  makes the pre-load window larger than the re-clamp's, which cuts it as before.
- **An explicit window can still load and be refused** (medium: the refusal is
  clean and names the sizes, after a full weight load). `refuse_explicit_ctx`
  checks the cache's floor against `alloc_room` alone, and `vulkan_moe_binder`'s
  dense residency and streaming budgets price the weights at `weight_footprint`
  and hold no reserve, so an explicit f16 window between the fit and what the
  footprint leaves is placed resident and refused after the weights by
  `refuse_unallocatable_kv` (B12's test). Options: the binder prices
  `preload_held`'s weights and staging, so such a window streams instead; or
  `refuse_explicit_ctx` folds the weights in for a model placement keeps
  resident. Not done: the same budgets size the streaming and MoE tiers.
- **MoE: the paged fit and placement now hold back the same bytes, and a
  boundary room was measured.** The re-clamp's minimum and refusal reach an MoE
  session (it never had a q8_0 retry for MoE, and none remains). Its pre-load
  fit goes through `paged_load_held` (the resident weights at their arena floor,
  the pager's arenas and upload ring, the staging, `POST_KV_DEVICE_RESERVE`),
  and placement's pager budget holds back the same bytes, so the arena cannot
  consume the staging and reserve the fit left for the cache. Measured on the RX
  7900 XTX: at a room whose paged fit was 2048 tokens the clamp opened 1280 (the
  model backend's own driver memory takes the difference from the room the test
  computed), the re-clamp kept 1280 and the generation ran; at 10 GiB the fit is
  73216 and the served window is the 40960 placement want. The arena floor is a
  conservative over-estimate for a model whose embedding table is not uploaded
  (Qwen3-30B-A3B: 390 MiB here), which masked the old budget's
  staging-and-reserve overstatement at these rooms; the arithmetic regression
  test (`the_pager_grant_leaves_the_fitted_context_its_room`) prices the exact
  allocations and is what fails on the old budget.
- **Not verified:** Windows drivers, Metal (no `Backend::memory`, unchanged),
  the multi-device wrappers (they never call the pre-load fit, read in code),
  and `infr serve --parallel N`, whose per-slot window is now divided from the
  priced fit (not run).

### B14 — verification gaps from the 2026-08-02 decode-attention and KV-fit slices

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; each is a measurement
someone has to run

Recorded as gaps rather than left implicit. Everything below shipped without the
check named, and in each case the check is cheap — the reason it is missing is
time or hardware, not difficulty.

- **Metal and CPU are unexercised for the KV-fit change.** Only the Vulkan path
  was measured. The Apple `#[cfg]`-gated code does not compile locally at all,
  so CI is the only thing that judges it — and CI does: the
  `cargo test (macOS / Metal)` and `cargo check (infr-metal, Apple target)` jobs
  are green. That settles compilation, not behaviour; nobody has run the fit
  math on an Apple device or on the CPU backend. The 2026-08-04 measured
  re-clamp does not change that either way: both backends return `None` from
  `Backend::memory`, so they keep the estimate-only path unchanged, by design.
  Metal has a working-set query (`recommended_max_working_set_size`) that could
  implement `DeviceMemory::alloc_room`.
- **`infr serve --parallel N` is exercised at N=2 only, and not at a size where
  the window moves.** Two 40960-token slots on Qwen3-1.7B served a request
  (2026-08-04), which covers the fork path but not `vulkan_slot_ctx`'s
  divide-by-N against a window the post-load re-clamp shrank — the engine now
  reads its advertised window back from slot 0 after the warmup, and no run has
  put those two together.
- **The refuse rung's `Err` has never been printed by a real run.** No model on
  this box drives `max(fit_f16, fit_q8)` under `MIN_SESSION_CTX`, so the message
  text — the thing a stuck user actually reads — is untested against a human.
- **The iGPU chunk-ladder filtering is reasoned, not measured.** Filtering
  `ubatch_candidates` to heights below the current one also stops a placement
  sweep raising an integrated GPU's chunk above its watchdog-safe default. That
  argument was never run on an iGPU, and the watchdog is exactly the thing that
  punishes being wrong (see `docs/backends/igpu.md`). `repin_ubatch_lower` (B8's
  measured re-clamp) refuses to RAISE a height for the same reason, and is
  equally unmeasured there.
- **The tightened placement budgets were only exercised on their RESIDENT
  branch** (the 2026-08-02 placement-budget slice). gemma-4-31B, gemma-3-12b and
  Qwen3-30B-A3B all stay resident on this box, so `dense_stream_budget_at` and
  `moe_expert_budget`'s `None` arm (dense weights + KV past the ceiling — the
  hard error) were verified only by unit test, never by a run that actually
  streams or pages. A model that does not fit this card would cover both;
  `INFR_CACHE=<size>` forces the streaming path but with the caller's budget,
  not the derived one.

### B17 — the submit splitter arms for real on Qwen3.6-27B at d4096

**Tag:** measured 2026-08-03 (the `results.md` re-sweep) · **Blocked on:** a
decision — soften the trigger, or accept that one table row is measured with a
different submit structure

`VulkanBackend::observe_forward`'s submit splitter was thought a latent hazard
that had never fired. It fires. Benching **Qwen3.6-27B Q4_K_M** at `-d 4096`,
the untimed depth prime is a single 1633-dispatch forward that takes **~1.01 s**
— just past the 1 s `SUBMIT_DANGER_NS` threshold — so the cap latches and every
later forward in the process, **including the timed ones**, splits every ~400
dispatches. Reproduced in **3 of 3** processes (caps 392 / 401 / 403, read from
the `submit_cap` field `infr bench --json` emits and the matching WARN line). It
also arms on **Qwen3-30B-A3B** on four of the nine deep-context legs: cap 269 on
`pp512`/`tg128` at `-d 32768`, and 342 / 222 on `pg8192,512` at d16384 / d32768.
It does not arm on the d16384 `pp512`/`tg128` legs or anywhere at d8192, so the
trigger tracks the single longest forward in the process, not the depth. Also
observed 2026-08-04 on **gemma-3-12b Q4_K_M at `-p 131056`** (cap 133) — a
whole-window prefill is long enough to latch it, so any deep-prefill measurement
on that model is split too.

**Why it matters.** The dispatched kernels stay byte-identical, so this is
invisible to `INFR_PROF_OPS` and to any golden; only the submit structure
changes. Two consequences:

- `results.md`'s Qwen3.6-27B `tg64@d4096` and `pp4@d4096` cells, and every
  deep-context row past d8192, are measured under a split submit while every
  other cell in the table is not. The doc flags this; the cells are not wrong,
  they are just not the same experiment.
- The trigger is a **wall-clock sample of one forward, at a threshold this model
  sits within 2% of**, so a slightly warmer or busier box would flip the row.
  Reproducing 3/3 here is the luck of that margin, not stability.

**What was NOT done:** no A/B of the split against `INFR_SUBMIT_DISPATCHES=0` on
this model, so the size of the effect on those two cells is **unknown** — it may
be nothing. That measurement is the obvious next step and is cheap.

**Options.** (a) Leave it. (b) Exclude the untimed depth-prime forward from
`observe_forward`'s sampling, which is arguably what the guard always meant —
the watchdog risk is about user-visible forwards, and the prime is one
deliberate bulk operation. (c) Raise the threshold. (b) looks right but changes
iGPU watchdog behaviour, so it is not a one-liner — see `docs/backends/igpu.md`.

### B21a — the DG abort poll is wired but has never fired in a real run

**Tag:** CR-2026-08-03 M3 residual · **Blocked on:** nothing; it is a test that
needs a live DG serve request

`DiffusionGemmaChat` now threads `RequestCtx` into `diffusion_generate`, which
polls the abort latch at each BLOCK boundary, and the per-request seed is
resolved by `resolve_seed` (unit-tested). What is not tested is the poll
actually stopping anything: `diffusion_generate`'s loop needs a loaded
DiffusionGemma model, so no unit test can drive it, and the wiring was verified
by reading rather than by cancelling a real request.

Two things to check by hand against `infr serve` hosting a DG model: a client
disconnect mid-generation stops at the next block instead of running every
remaining block, and `serve.request_timeout_secs` does the same. Both latch the
same flag, so one test covers the mechanism.

Also still true, and by construction: a block is the finest granularity
available. `denoise_block` runs a whole canvas to completion, so a cancelled DG
turn stops at a block boundary, not immediately.

### B30 — the GGUF weight mmap trusts the file, and cannot enforce it on Unix

**Tag:** PR#90 · **Open on Unix.** `Gguf::open` maps the model file and hands
out `&[u8]` slices into it for the mapping's whole life. On Unix nothing stops
another process writing or truncating that file: a write mutates memory Rust
believes is frozen, and a truncation turns a resident page into `SIGBUS` on next
touch. That invariant is stated on `open` and remains **UNENFORCED** there, as
`memmap2`'s contract has it — `infr_gguf::watch::WeightWatch` notices the
breach, it does not prevent it. Statting the HELD DESCRIPTOR rather than the
path is the load-bearing choice and `a_rename_into_place_is_not_a_change` pins
it: `infr pull` renames into place, which leaves a live mapping on the old inode
perfectly intact, so a path-stat would cry wolf on the one file-replacing
operation infr itself performs.

On Windows the handle behind each mapping leaves out write sharing, so no
program can open the file for writing while it lives, and a writable mapping
made before infr's open refuses that open, its handles closed or not. Checked on
a local NTFS volume 2026-12-24: two infr processes run one model side by side,
through a hard link and through a symbolic link (the two forms a file has in the
Hugging Face cache), and a writer is refused until the last of them ends. Open:

- Not checked: a model on a network share, and any filesystem but NTFS.
- Replacing a model in use takes the fallback of `commit_file`
  (`crates/infr-plat/src/persist.rs`): the plain move is refused, so it renames
  and then reopens the new file for writing to flush it. A process that maps the
  new file between the two, as a second infr loading it does, makes that reopen
  fail, and `infr pull` then reports a failure although the new file is in
  place. A load that meets the writing handle is refused.

**Known boundaries of the detection, none worth closing on current evidence:**

- A same-length in-place write whose mtime is then restored is invisible. The
  only alternative is hashing gigabytes per check.
- `serve` checks per REQUEST, so a change landing mid-request is caught by the
  next one, after that response has already streamed. Post-checking would not
  un-send it.
- **The CLI's watches are still a second open of the model.** Since 2026-11-25
  `WeightWatch::for_model(&Gguf)` watches a loaded model's own descriptors
  against the stamps `Gguf::open` took before mapping (`Gguf::shard_handles`),
  and the pager's reader is built from the same handles
  (`FileBlockIo::from_handles`). But every `infr-cli` caller (`run_chat`,
  `SeamGenerator`, `ParallelGenerator`, the bench arms) still calls
  `WeightWatch::open_model(path)`, which maps the model a second time, because
  the model's own `Gguf` lives inside `SeamModel` (and the DiffusionGemma, Metal
  and `ParallelSeam` paths) and none of them hands it out. So a rename landing
  between the CLI's watch and the model's load leaves the two on different
  inodes — a missed detection, never a false one. Closing it means exposing a
  `WeightWatch` built from the loaded model (e.g. a `SeamModel` method) and
  threading it through each of those paths in `infr-cli`.
- **mtime resolution is coarser than it looks.** In the 2026-11-25 red runs a
  file written, renamed over the original and stamped within a few milliseconds
  on this box's filesystem carried the SAME mtime as the file it replaced, so a
  same-length in-place rewrite landing in the load's own timer tick is invisible
  to every stamp check here, not only one whose mtime was restored on purpose.
  The tests move the mtime explicitly for that reason.

### B34 — no fuzz targets, and there is an obvious first one

**Tag:** cron slice 2026-08-04 · **Blocked on:** nothing; scoped out of the cron
slice that surfaced it

The sibling repos' `cron.yml` runs `cargo-fuzz`; this one does not, because the
tree has no fuzz targets. hjkl's job guards its absence with
`if [ -d .../fuzz ]`, which is a job that reports "skipping" forever — a check
that cannot fail — so it was left out rather than copied.

`infr_chat::tools::parse_tool_calls` is the target that has already earned it.
It parses model output, which on `infr serve` is steerable by whoever sent the
request, and it has produced one unbounded-allocation hang in that position
(`{a:[}]}`, fixed in `0aa0661`). `delimiter_soup_always_terminates` now covers
every 6-byte body of container punctuation exhaustively, which is a floor rather
than a ceiling — libFuzzer over the same entry point would reach the string,
escape and `\u` paths that the punctuation alphabet cannot.

Adding it means a `fuzz/` crate, a nightly job, and a decision about how long
per target per week.

### B35 — tiered weight paging: phase 4 unbuilt, three phase-5 levers in

**Tag:** design slice 2026-08-04 · **Blocked on:** phase 4 needs Apple hardware
this host does not have

`docs/internals/disk-streaming.md` carries the design, the per-phase
verification and what phases 0-3 delivered. What is left:

- **Phase 4, Metal / UMA collapse.** Unbuilt and **unverifiable here**: no Apple
  hardware, and `infr-metal` does not compile on this box. Writing it blind
  would produce code whose only evidence is that it type-checks in CI. Today the
  Metal backend has no pager and does not mmap: every weight is a
  `StorageModeShared` `MTLBuffer` (wired anonymous memory), so a model larger
  than RAM cannot load. Unified memory removes the VRAM/DRAM split but not the
  working-set limit. Its own precondition is the `qui_cache` gate below: the
  cache keys on `MTLBuffer::id()`, but the factored arm copies the transformed
  weight out and retains it unboundedly, while the arm for formats in
  `weight_qui`'s `native_kern` table reads the bound buffer directly
  (`docs/internals/disk-streaming.md` still says Q4_K/Q6_K for that arm; the
  table is wider now). Streaming is a standing project goal, and this is its
  Metal half; `B-MAC-PARITY` lists it. The options and their trade-off are
  written out in the plan's §7 as an open question for the user — do not
  re-derive them.
- **Prefetch is deprioritized.** It is still unbuilt on every backend
  (`HostPager::pin` reads synchronously, and on Vulkan under the dense/MoE
  session mutex). The tier is I/O-bound by orders of magnitude, so hiding a read
  behind compute has nearly nothing to hide it behind
  (`docs/perf/vulkan-uma-memory.md`, "What is left is reading fewer bytes, not
  overlapping the reads"). Prefetch only becomes interesting once the arena is
  big enough that the tier stops being I/O-bound. Do not build it before then.
- **The reader's concurrency, by platform.** `FileBlockIo` splits a block across
  `IO_FANOUT` concurrent positioned reads, measured 1.2-1.5 → 2.2 GB/s on Linux
  on the Samsung 980. Untested on macOS. A rotational disk is also untested and
  is the one case where the concurrency could plausibly HURT (seek
  interleaving); nothing in the code adapts to device type.
- **The rest of phase 5**, still gated on measurements not taken: io_uring only
  if the reader proves queue-depth bound beyond what `IO_FANOUT` concurrent
  `pread`s reach (on this drive they already hit the device ceiling, so there
  may be nothing left), frequency-warmed DRAM for MoE-on-GPU, exclusive
  VRAM/DRAM placement for MoE, and multi-GPU/MTP coverage (TP/EP/pipeline
  binders and MTP's second weight set bypass the tier entirely).

Constraints the remaining phases must handle, recorded so they are not
rediscovered:

- `infr-metal`'s `qui_cache` factored arm copies the transformed weight out and
  retains it unboundedly, keyed by `MTLBuffer::id()`. Correct, but it is a
  second full copy of every touched weight in host RAM, so a paged Metal model
  must gate or budget it (plan §3.4).
- **Host paging is single-process-shaped.** `HostPager`'s exhaustion error names
  `paging.dram`, but nothing sizes the arena against `infr serve --parallel N`:
  the floor is N concurrent working sets and only 1 is priced. A tight budget
  under `--parallel` will surface as that error rather than a deadlock, which is
  the safe failure, but the sizing is still not done. The Vulkan tier is less
  exposed than the CPU one — `DensePagerSession::stage` drops its pin before
  returning, so its floor is one slot per pool regardless of N — while the CPU
  interpreter holds a whole op's pins across the op.
- **The per-read file check (2026-11-25): what it leaves.**
  `FileBlockIo::read_block` re-stats every shard a block touched, after the
  read, and fails it by name on a changed length or mtime. Its measured cost is
  in `docs/perf/playbook.md`, "The per-read file check"; the blocks that matter
  are experts, a few hundred KiB each. A cheaper form (stat once per request or
  per forward pass) was not built; it would give up catching a change between
  two reads of the same request. Windows' `metadata()`
  (`GetFileInformationByHandle`) was not measured. What it leaves: a block
  already resident in the DRAM arena before the change keeps being served (it
  holds the bytes the model loaded, so it is consistent, not wrong); nothing
  reloads, so every later request fails until a restart; and the failure has
  only been driven by unit tests, never through `infr serve` or a paged run. A
  failing `fstat` after a read is reported with the path and the read's own
  error, but no test drives that path.

### B36 — paging optimizations found by review, measured but not built

**Tag:** paging review 2026-08-04 · **Blocked on:** nothing; each is scoped out
of the slice that found it

A read of the whole paging path (DISK `blockio`, DRAM `hostpager`, VRAM
`infr-vulkan::pager`, the CPU `paged` pools and the seam placement) against the
counters `INFR_PAGER_STATS` reports. What follows is what it left open.

- **Auto-sizing: macOS and Windows not benchmarked, Linux figure from the old
  rule.** The probe arms and the rule are in `docs/internals/disk-streaming.md`
  §4.1. The macOS and Windows arms are only checked for plausible figures (the
  `*_live_probe_is_plausible` tests, which pass on CI's macOS and Windows legs);
  neither has been benchmarked against a cap. The Linux 7.44 GB / 0.38 t/s
  figure (`docs/perf/vulkan-uma-memory.md`) was taken under the old rule and was
  not re-measured; under an 8 GB cap the new rule takes about half as much, for
  the Vulkan tiers too.
- **The unified-memory path's sizing is unverified.** An iGPU/APU streams
  `DISK → GPU-accessible RAM` with no host cache (`HostPager::stream_only`,
  selected by `DeviceCaps::unified_memory`). The mechanism, its coverage on a
  discrete GPU and the selection are recorded in
  `docs/internals/disk-streaming.md`, "4.0 Unified memory has TWO tiers, not
  three". What is NOT covered is the sizing: nothing sizes `paging.cache` (which
  on such parts comes out of shared RAM) against HOST memory the way
  `paging.dram` is. Left: the feature (a host-memory term in the arena sizing).
  Metal has no pager until phase 4, so it inherits none of this yet.
- **Layer-major prefill: where it does not reach.** Recorded in
  `docs/internals/disk-streaming.md`, "Prefill order decides what a sweep
  costs". The residue:
  - **The remaining gap to the single-chunk arm is HOST cost, not I/O.** Same
    6.31 GB read as the single-chunk arm, but 779.9 t/s against its 1049.6:
    layer-major builds and compiles a graph per (layer, chunk) — 40 x 4 here —
    where the one-chunk arm builds one. `build_graph` re-declares every weight
    handle for the whole model on each call and `alloc_scratch` re-allocates the
    whole Internal set per execute, so both scale with the dispatch count. A
    per-(layer, batch-shape) plan cache, or a span band wider than one layer, is
    the obvious next lever; neither was tried.
  - **The activation reserve is priced at the FULL context, not the prompt.**
    `layer_major_act_bytes` reserves `ctx * n_embd` f32 out of the streaming
    budget (`dense_stream_budget_at`) because those buffers are allocated
    mid-prefill and the arenas are sized before any prompt arrives. A session
    that never fills its window holds that back for nothing — at ctx 32k /
    n_embd 5120 it is 671 MB of arena. Sizing it against a per-request prompt
    length, or reserving in bands, needs the budget to be re-decidable after
    load, which it is not today.
  - **Only the dense Vulkan path, and DeepSeek V4 on the CPU's host arena**
    (since 2026-11-17, `Backend::host_streams`; § B-CPU-EXPERT-PAGING). Vulkan's
    MoE expert paging, MTP, Metal and every other family on the CPU keep
    chunk-major: the gate is `Backend::dense_paged` (or `host_streams` with
    `seam::host_layer_major`), and the E2B arch is refused by
    `layer_major_prefill`'s `spannable` arm (its `per_layer_inp` is
    prologue-built and a later span cannot see it). A paged MoE prefill has the
    same `ceil(P/ubatch)` structure and was never swept; whether the expert
    cache's locality makes it the same win is unknown.
  - **Not measured: more than one prompt length, and any model but this one.**
    The sweep is P=4096 on one dense model, one drive, one GPU. The claim that
    the ratio grows with prompt length is arithmetic (`ceil(P/ubatch)` sweeps
    become one), not an observation.
  - **`Capabilities::graph_input_inplace` is answered, not tested, for Metal.**
    It is set true there on the strength of `infr_core::exec::writes_back` being
    shared with the CPU interpreter — read, not run. Nothing on Metal takes the
    layer-major path today (its backend hosts no dense pager), so the flag is
    inert there until something forces it on.

- **The dense session mutex spans the disk read.** `stage_dense_linear`
  (`infr-vulkan/src/adapter/paged_stream.rs`) holds `be_.dense_pager().lock()`
  across `DensePagerSession::stage`, which reaches `HostPager::fill` and blocks
  on I/O. Irrelevant to `bench` (one sequence), but under
  `infr serve --parallel N` every sequence serializes on every other sequence's
  disk reads. Related to the `--parallel` sizing gap recorded in B35 but a
  distinct problem: that one is about arena capacity, this one is about lock
  hold time.

### B48 — the segment-abort error paths are wired but never fired (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** a way to make these calls fail

Every error of an op in `execute_static`'s walk (`StaticLowering::record_op`)
leaves through one `abort_segment` call: `lower_op` (since B45), the `resolve`s
of the paged-MoE gate and the streamed `Linear` weight, `execute_paged_moe` and
`stage_dense_linear` among them. `Recorder::finish_nowait` was checked and needs
nothing: it frees its own command buffer and pools on each of its error exits.

Only the `lower_op` route has been observed. The B45 guard test
(`mla_oversized_dims_are_refused`) is clean under
`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` (re-run on the iGPU
2026-10-27), and printed `VUID-vkDestroyDevice-device-05137 … 2 leaked objects`
before its fix. The other routes named above fail only on a broken binding or a
paging I/O error, and no test produces either, so their cleanup is unverified.

### B49 — the full-softmax MoE weight has no regression test, and cannot have one here (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** hardware — a Vulkan
implementation that preserves f32 subnormals

The defect this entry opened with is FIXED: `moe_topk.comp`'s
softmax-without-renormalization branch summed `exp(logit - mx)` over every
expert while `mx` was the max over the SELECTED ones, so a router bias or group
mask could leave the largest raw logit unselected, overflow the denominator to
`+inf` and zero every weight. It now computes its own max over all experts,
matching the CPU oracle's constant.

What stays open is that **nothing guards it**, and nothing can on this box. A
selected expert's weight is `1 / D` where `D` is the denominator the wrong shift
computes; the bug needs `D` past f32's max (3.4e38) to overflow, so the correct
answer the fixed kernel must produce is always below 2.9e-39 — inside the
subnormal range. Measured on an RX 7900 XTX (RADV, no denorm-preserve execution
mode): a weight of 1.8e-35 comes back exactly, a weight of 5.5e-42 comes back as
`0.0`. The fixed and the broken kernel return the same bytes there, so a test
would be a green light wired to nothing; one was written, measured, and deleted
rather than landed. lavapipe was tried as a denorm-preserving second
implementation and the backend refuses it (it needs a pinnable subgroup size of
32; lavapipe's range is [8, 8]).

To close this, either run it under an implementation that preserves subnormals,
or enable `VK_KHR_shader_float_controls`'s denorm-preserve on the pipeline and
re-run the deleted case. The finding and these numbers are also recorded in the
shader beside the fix.

Unrelated residual in the same branch: the extra serial `mx_all` scan runs on
thread 0 once per token per MoE layer, and V2-Lite does take this branch
(softmax gating, `norm_topk_prob = false`). The cost was not measured.

### B50 — Metal cannot run a DeepSeek or llama4 MoE layer (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing; it is a missing
kernel feature, not a bug, and no one has asked for DeepSeek on Metal

`infr-metal`'s `Op::MoeFfn` arm implements softmax gating + top-k renorm +
output-weighting and asserts on anything else. V2-Lite ships
`norm_topk_prob = false` and V3 is sigmoid-gated, so both already fail that
assert, and so does llama4 — these MoE layers are CPU + Vulkan only. MLA
attention itself IS implemented on Metal and is unaffected.

The arm applies `exp_probs_b` (the selection bias added to the softmax
probabilities) on both its device and its host path, held by
`moe_ffn_softmax_bias_device_parity` (device path) and
`moe_ffn_softmax_bias_host_parity` (host path). It still has no group-limited
routing: softmax + renorm + `expert_group_count > 1`, a legal `deepseek2`
config, asserts, so the gap is loud rather than silent, but the feature is
missing. Plan 39 turns these asserts into `Error::Unsupported` (S9) and lifts
them (S11).

Closing it means teaching the Metal router what `moe_topk.comp` grew beyond the
bias: mask all but the top `n_expert_groups_used` groups scored by their top-2
sum, sigmoid gating, and `norm_w = false` (V2-Lite's `norm_topk_prob = false`).
`moe_topk.comp` is the working reference. Note there is no Apple hardware on the
dev box, so this can only be verified on the macOS CI job.

### B-G4-SHARED-KV — what the optional shared-layer K/V slice did NOT verify (2026-11-25)

`session_stable` now loads a gemma4 KV-sharing layer's `attn_k` / `attn_k_norm`
only when the file ships them (`SessionStable::has_wk` / `has_k_norm`; `attn_v`
was already presence-gated by `has_wv`), and `AttnW::wk` is an `Option`.
Verified: `tests/synthetic_gemma4.rs` (CPU, plus Vulkan on both local devices),
and unsloth `gemma-4-E4B-it-qat-UD-Q2_K_XL.gguf` against `llama-debug` logits on
a 10-token prompt (CPU and Vulkan, 5/5 top-5, same argmax). Not verified:

- Metal: runs only in CI, and no CI test loads a file with stripped shared
  layers on Metal.
- Tensor parallelism and pipeline split on such a file (never run; both key
  weights by name, so a missing tensor should simply not appear).
  `dense_multi_gpu_guard` refuses every file with per-layer embeddings, so the
  real E2B and E4B files cannot reach either path; only a gemma4 file that
  shares KV without per-layer embeddings could.
- Depth: the real-file oracle prompt is shorter than the 512-token window, so
  the shared window layers reading past it was not exercised on the real file
  (the synthetic test does exercise it, with a 4-token window).
- Greedy text against `llama-cli`: the local `llama-cli` build ignored `-no-cnv`
  and ran a chat turn, so only the logits oracle was compared.
- `Config::kv_src_layer` is llama.cpp's reuse rule as written (the lambda next
  to `n_layer_kv_from_start` in `llama-model.cpp`), assumption included: the
  last own-KV layer is full attention and the one before it sliding-window. That
  holds for E2B and E4B. Neither implementation checks the source layer's window
  type or head width against the sharing layer; whether infr validates that
  anywhere else was not checked.
- Found by the review, older than this slice and not fixed: `has_wv` in
  `session_stable` is gated by the tensor's presence on every architecture, so a
  file of any family missing `attn_v` would run with V = K where only gemma4
  defines that. Read in code; whether another per-architecture tensor check
  refuses such a file first was not checked.

### B58 — what the concurrent-pull slice did NOT verify (2026-08-10)

**Tag:** concurrent-pull slice coverage · **Blocked on:** nothing; each line is
a gap, stated so the coverage claim stays honest

`hub.pull_jobs` and `fetch::fetch_all` are covered by six tests against a local
HTTP origin (`infr-hub/src/testhttp.rs`) — all files land, the bound is asserted
on the peak the SERVER observed, `jobs = 1` stays sequential, a planted partial
resumes under concurrency, a stale `If-Range` restarts rather than splices, a
sha256 mismatch is refused and unlinked, and a failure stops the fan-out — plus
one real 229 GB five-shard pull. Not covered:

- **A concurrency bound above 5 in anger.** SUPERSEDED in part by the ranged
  slice, which ran the default 8 against one object: aggregate 79.9 MB/s, 10.0
  MB/s per connection against 15.6 MB/s for a lone one. So the knee is somewhere
  between 5 and 8 and the AGGREGATE is flat across it (78.7 MB/s at five, 79.9
  at eight) — this host tops out near 80 MB/s whatever the count. What is still
  unmeasured is a bound above 8, and whether the ceiling is the link, the CDN or
  a per-client cap.
- **Two `infr` processes pulling the same model at once.** The per-blob `flock`
  that serialises them is unchanged and still unit-tested (`infr_plat::lock`'s
  `a_held_lock_excludes_a_second_holder`), but no test starts a second process,
  and the cross-process case is now N locks held at once instead of one. Ranged
  downloads (B59) take it from the same `.dl-…lock` name in both modes, so a
  mode difference cannot dodge it.
- **A repo with more files than the bound.** `DeepSeek-V3.2-REAP`'s 236 shards
  is the case the bound exists for, and it has only been exercised at 10 files /
  3 workers against a local origin with the progress group HIDDEN. What that
  leaves unknown is the shape of the bar block over a long queue: `indicatif`
  reaps a finished bar's line only once every bar ahead of it has also finished
  (`BarState::drop` marks a zombie; `MultiState::draw` reaps consecutive zombies
  from the head), so files completing out of order could leave the redrawn block
  growing past `pull_jobs` lines. Five shards did not show it. If it turns out
  to matter, the lever is `MultiProgress::remove` / `finish_and_clear` on each
  completed bar, at the cost of the per-shard `✓` line.
- **`HF_TOKEN` on a gated repo.** The token now reaches `download_to_blob` from
  inside rather than as a parameter; unchanged in effect, but no gated repo was
  pulled. Over ranges (B59) the bearer token goes on the probe and on every
  chunk request, and reqwest drops `Authorization` across the cross-origin
  redirect to the CDN (as it should: the CDN URL is pre-signed).
- **The progress rendering was read, not eyeballed live.** The five-bar block
  was captured from a `script`-allocated pty and inspected as escape sequences
  (one line per shard, `MultiProgress::suspend` clearing the block around each
  log line), not watched on a real terminal.

### B59 — what the ranged-download slice did NOT verify (2026-08-11)

**Tag:** ranged-pull slice coverage · **Blocked on:** nothing; each line is a
gap, stated so the coverage claim stays honest

Intra-file ranged parallelism (`infr_hub::ranged`, `infr_hub::parts`) is covered
by tests against the local origin (`infr-hub/src/testhttp.rs`) plus unit tests
for the sidecar, the grid, the identity check and the connection budget — each
one shown red before green by breaking what it guards — and by one real pull of
`unsloth/DeepSeek-V3.2-GGUF:UD-TQ1_0`: 161 280 830 528 bytes over 2 404 ranges
through two deliberate `SIGKILL`s, 33.6 minutes at 80.0 MB/s end to end, sha256
equal to HF's `lfs.oid`. Not covered:

- **A re-upload of a REAL object mid-download.** The splice guard is exercised
  only against the local origin. In production the guard that actually fires is
  the plan-time comparison of HF's LFS oid (`x-linked-etag`) with the one in the
  sidecar; the per-chunk `If-Range` has never been seen to reject anything,
  because the CDN answered all 2 404 chunk requests `206`.
- **A connection freed mid-chunk.** A range worker only tries to grow the
  fan-out between chunks (`ranged::grow`), so a download already inside its last
  chunk cannot pick up a permit another file just released. Bounded by one chunk
  time (64 MiB, seconds), and not worth a wake-up mechanism until something
  measures it.
- **An `ETag` that differs between CDN edges.** If one ever did, `If-Range`
  would make that chunk come back `200` and the file would restart as a single
  stream — correct, but slow, and nothing would say why beyond one `warn!`.
  Unobserved in a 2 404-chunk pull, so the risk is bounded but not zero.
- **Chunk retry, beyond the local origin.** A transient failure (send or read
  error, short body, `5xx`, `429`) is retried in place up to `CHUNK_ATTEMPTS`
  times, tested with one dropped body and one `503`. Not tested: the progress
  bar giving back a failed attempt's bytes (`ProgressBar::dec`, read only), and
  a retry against the real CDN, which never failed a chunk in the 2 404-range
  pull.
- **The 64 MiB chunk size was not swept.** It was picked from the two costs it
  trades (a request per chunk against work lost on interruption) and the real
  pull confirms the request overhead is not visible at 80 MB/s, but 32 or 128
  MiB were never run.
- **The progress block was read, not eyeballed.** One bar per file is what the
  code does (chunk workers all `inc` the same bar); the real pull ran with
  stderr redirected to a file, where bars are hidden.

### B-FANOUT — what the download fan-out slice left (2026-11-25)

**Tag:** the download fan-out slice (owner's decision, 2026-11-25) · **Blocked
on:** nothing; findings and gaps

**Stale single-connection figure.** `HubCfg::pull_jobs`'s doc
(`crates/infr-core/src/config/hub.rs`) and `docs/config.md`, `[hub]`, quote one
connection at 8.8 MB/s (measured 2026-08 on `unsloth/DeepSeek-V3.2-GGUF`
shards). In the 2026-11-25 pull whose A/B is in `docs/config.md`, `[hub]`, one
connection ran at 44 to 64 MB/s in the tails. The figure, and the claim built on
it that a single HTTPS connection rather than the link is the ceiling (in both
places), are owed a re-measure against today's CDN before they stay.

Left open:

- **Growth is greedy, not per-file fair.** When a file finishes, its permits go
  to whichever surviving worker reaches a chunk boundary first, one permit per
  worker per boundary, so two survivors can end up unequal. The fair split is
  only at the start. Not required by the decision; a lever if it is ever seen to
  matter.
- **A starting file holds off everyone's growth while it starts.** From its
  claim to its share it is the LFS `HEAD` (retried up to `HEAD_ATTEMPTS`), the
  blob lock and the probe `HEAD`. Bounded by the metadata timeouts; a contended
  lock stands the claim aside first, because another process can hold it for a
  whole download. A late claim can still lose a permit to a growth that checked
  just before it registered (documented on `try_grow`).
- **A file that will not split still counts as starting until it stands aside.**
  A one-chunk object, a range-refusing server or (only when it is found late) a
  stream partial shrinks the first share of every file starting alongside it,
  until growth at their chunk boundaries takes the difference back. A stream
  partial on disk is now seen before any network call (`fetch_and_link` stands
  its claim aside first), so in practice it no longer costs anything — but that
  is a race between one thread start and the other files' `HEAD`s, not a
  guarantee. The other two need a round trip to know (the LFS `HEAD` for the
  size, the probe for ranges) and are left.
- **What a file on one connection still pays over a stream:** one probe `HEAD`
  (the LFS `HEAD` plus the probe took about 0.75 s together in the logs of
  `42178c70`'s pull), and an `fdatasync` plus a sidecar rewrite per 64 MiB
  chunk. A 64 MiB `fdatasync`ed write took 35–40 ms here against about 35 ms
  unsynced. On one connection the 0.69 GB shard took 14.9 / 15.6 s as a stream
  and 16.1 / 26.1 / 16.0 s ranged, while sharing the link with the other shard,
  so the overhead is not isolated. The lever, if it shows: sync every few chunks
  on the span path, at the cost of re-fetching those chunks after a crash.
- **Abandoning a span costs a connection.** When a lone worker grows, it drops
  its request mid-body at the next boundary: one new TLS connection, and
  whatever was in flight for the cell another worker now owns. Once per growth
  from one worker, not per chunk. The same happens when a server answers a range
  short (`fetch_chunk_once` keeps the whole cells and drops the rest).
- **A dropped request's socket can outlive the next request's start.** After a
  span is abandoned, or a reply too short for one cell is dropped, the next
  request can start a moment before the old socket is gone. Permits are never
  exceeded — the permit is the worker's, not the socket's — but the test hub
  cannot show either way: it stops counting a body before writing it, so a
  socket dropped mid-body is invisible to `peak_concurrent_bodies`, while one
  dropped on its headers is still counted through `BODY_DELAY` and reads as an
  extra body (which is why
  `a_server_that_caps_range_length_still_assembles_the_file` asserts no peak for
  its below-one-chunk case).
- **`hub.pull_jobs` 0 or 1 with a ranged partial on disk** (left by a run at a
  higher setting) still finishes it as ranges, one request per run of missing
  cells, as before this slice. Streaming it instead would throw the partial
  away. The "one request per file" promise is for a fresh download.
- **A one-chunk LFS object no longer probes** (`obj.size` is the hub's LFS size,
  which the probe is checked against anyway). A non-LFS file of one chunk still
  pays the probe.
- **Not verified:** a real server that refuses ranges (local origin only); a
  repo with more shards than connections beyond two (the 236-shard case);
  Windows, including `cargo clippy` for `infr-hub`, which cannot build on this
  Linux host (a C dependency needs `lib.exe`).

### B60 — three CPU-vs-Vulkan tests still pass or fail on a whole-vocab logit cosine (2026-08-11)

**Tag:** CR-2026-08-11 · **Blocked on:** the models (none is ≤1B, so none runs
on this box under the iGPU rule)

`cpu_prefill_matches_llama_debug_dump` showed a whole-vocab logit cosine cannot
separate a match from a mismatch: a **correct** V2-Lite row (both engines pick "
Paris", probability cosine 0.9969) scored **0.774**, while two **unrelated**
Qwen3-0.6B rows scored **0.851** (probability cosine 0.0164). The bias every row
of a model shares dominates it.

Swept 2026-10-28: the docs no longer quote an infr-vs-llama.cpp logit cosine as
evidence (`docs/models/deepseek.md`'s YaRN entry carries the correction). The
CPU-vs-Vulkan figures in `docs/models/deepseek.md` and the synthetic tests in
`tests/synthetic_deepseek2/` also assert the two backends' argmax is equal, so
the cosine there is a report, not the gate. What still gates on it, all in
`crates/infr-llama/tests/cpu_backend/`:

- `gpu_seam_matches_cpu_qwen35moe`: top-5 overlap plus `cos > 0.5`.
- `gpu_seam_matches_cpu_diffusion_gemma`: `overlap || cos > 0.78`, then
  `cos > 0.7`. On the B60 numbers an unrelated row clears both.
- `gpu_seam_matches_cpu_diffusion_gemma_denoise`: per row
  `overlap || mask_tie || cos > 0.8`, and a min-row floor of `0.75`.

Their thresholds were calibrated against measured healthy runs (the comments
record 0.74–0.89), which is exactly the range an unrelated pair also reaches.
Replace each with a cosine over softmax probabilities, re-measured on the model
it guards, and show a broken backend fails it. Needs Qwen3.5-MoE and
DiffusionGemma-26B, plus a GPU the user allows them on.

### B65 — compute grids that can still exceed `maxComputeWorkGroupCount[0]` (2026-11-12)

The spec guarantees 65,535 workgroups per dimension. The elementwise kernels,
the KV store / quantise / dequantise family, rope, `qk_norm_rope`, `attn_kv`,
`attention` and `native_gemv_bf16_anyk` now go through `dispatch_wide`, and
their shaders rebuild the flat index from the 2-D grid; a grid at or below the
limit is dispatched exactly as before. A default prefill already takes the split
on every device (`quant_q8` at 512 rows and a 4096-wide layer is 65,536 groups).
`elementwise_ops_split_wide_grids` forces a split for each converted kernel and
compares every byte, with sentinel bytes past each buffer's end. Still on a flat
or tiled grid, each needing real shader rework:

| Sites                                                                                                                      | Grid                                                        | Overflows when                                                                 |
| -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `matmul_proj_at`, native off / cm8 / f16a / f32a, split-K's main GEMM                                                      | tiles: ⌈m/64⌉·(n/64), or n/128 for the warp tiles, × splits | m = 1,024 with n ≥ 262,144 (only if the vocab head ran over every prefill row) |
| i8cm (three variants)                                                                                                      | ⌈m/128⌉·(n/16)                                              | m = 1,024 with n > 131,070                                                     |
| f8cm (two variants), bf16cm                                                                                                | tiles                                                       | not computed                                                                   |
| `attn_kv_split_impl`                                                                                                       | rows·nh·4, shared memory                                    | rows·nh > 16,383 (small-m decode path)                                         |
| `attn_kv_split_dyn_inner`                                                                                                  | nh·n_chunks, shared memory                                  | nh·n_chunks > 65,535; the adapter's bound on n_chunks was not checked          |
| `attention_prefill_flash`, `flash_reg`, `nc_fa`                                                                            | ⌈mpad/bm⌉·nh, shared memory                                 | (mpad/64)·nh > 65,535                                                          |
| layernorm, softmax, the eager `ops.rs` rmsnorm, `embed_gather`, `dg_eb_sample`, `moe_topk`, `quant_f8_row`, `quant_q8_row` | one workgroup per row                                       | rows > 65,535                                                                  |
| DeltaNet norm and scan passes, `hyper_mix`, `conv1d_silu_at`, `moe_ep_band_remap`                                          | per the dispatcher                                          | not computed                                                                   |

Only the GEMM tiles are near today's shapes.

### B-DSV4-WIRING — what the V4 graph slice still owes (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing

Both layer tiers and the ratio-0 emit are done on the CPU
(`docs/models/deepseek-v4.md` § "The ratio-0 layer emit", "The compressed tiers
in the emit" and "Buffers and rewind"; `docs/models/deepseek-v4-prefill.md`;
`docs/models/deepseek-v4-oracle.md`). What is left:

- **The shipped V4-Flash file's numbers.** It runs on the CPU since 2026-11-16
  and generated coherent text for two prompts (§ B-DSV4-REAL), but no oracle has
  checked a number it computes: llama.cpp cannot load it on this machine. The
  comparison is plan 09 S8.
- **The LID cache's width under the KV formats.** The compressed caches take the
  raw cache's format (`check_attention` demands one dtype across segments). No
  quantized KV format has been run on a V4 file (§ the rotation bullet below).
- **GPU backends.** A compressed layer on Vulkan or Metal is refused by name
  (`gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan`). Nothing in
  the compressed tier has run on a GPU, and no GPU-vs-CPU test of the whole tier
  exists. Batched prefill is the CPU's only
  (`docs/models/deepseek-v4-prefill.md`), and a multi-row ratio-0 V4 graph (the
  hyper-connection ops, `Op::GatherI32`, the sinks attention at `rows > 1`) has
  never run on Vulkan, so lifting it there needs a GPU-vs-CPU test of the
  chunked graph too. The V4 gate never consults `moe_batched_ok`, and the other
  backends' batched expert path needs `MOE_MMQ_DTYPES` banks, which the
  synthetic file's f32 banks are not (`docs/models/deepseek-v4-prefill.md`, §
  "Batched prefill"), so a GPU chunked-graph test on that file needs banks of
  such a dtype. Plan 09 S9.
- **Chunked and one-position prefill on the real file, not checked.** The
  difference on int8-path expert banks is recorded, not a defect
  (`docs/models/deepseek-v4-prefill.md`, § "Batched prefill", "Quantized expert
  banks"). The shipped V4-Flash file's routed banks are all Q2_K, which stays on
  f32 activations at any row count, so it should not reach that file's experts.
  Not checked on the real file itself: a long prompt there at `INFR_UBATCH=1`
  against the default (§ B-DSV4-REAL: a 5-token prompt alone takes 16 s).
- **Quantized KV caches round differently from llama.cpp's.** At a quantized
  `type_k` with a head width divisible by 64 (q8_0, q4_0 on V4-Flash's 512),
  llama.cpp's `llama_kv_cache` rotates q, the raw row, the compressed row and
  the attention output by a Hadamard matrix (`attn_rot_k`); infr quantizes the
  unrotated rows. Exact at f16 (neither cache is rotated there), equal in exact
  arithmetic otherwise, but the quantization error differs. To measure: the
  `hca` oracle case at `INFR_KV_TYPE_K=q8_0` against llama.cpp at
  `--cache-type-k q8_0`, which needs a fixture head width divisible by 64 (the
  oracle fixture's is 48). Not attempted.
- **One sequence per session.** `build_dsv4_comp_plan` refuses a ubatch of
  several sequences (as the reference does for one stream) and ports none of the
  rollback (`n_rs_seq`) planes, so a V4 session cannot roll back a speculative
  draft; it re-prefills instead. Parallel serving forks one session per slot,
  which this covers. A multi-stream graph would need per-sequence ring and cache
  offsets and the per-sequence block padding.
- **The rings round-trip through the CPU interpreter's store every step.** A
  ring is an f32 Input mutated by `Op::Copy`, so the interpreter loads it whole
  and writes it back after each graph (`infr_core::exec::writes_back`): 512 KiB
  per HCA layer at V4-Flash's head width, both ways, per token. Not measured
  against the rest of a V4 decode step. A CSA layer has two rings (8 rows of
  1024 and of 256 f32 on V4-Flash, kv and score), a far smaller round trip.
- **Per-step inputs are allocated per step.** `upload_step_i32` allocates and
  uploads one small staging buffer per V4 compressor input per graph; a decode
  that kept them across steps would save the allocations. Not measured.

### B-DSV4 — what the V4 attention primitives do NOT cover yet (2026-08-10)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitives, emit nothing"

Each of the three new capabilities lives in exactly ONE kernel per backend
rather than across the whole attention/norm/rope tier ladder. That was
deliberate — a tier that quietly ignored a sink or a sign would produce
plausible wrong numbers, and there is no caller yet to justify the fan-out — but
the V4 wiring slice inherits the list. Every refusal below is a loud error, not
a silent fallback.

- **`Op::Attention { sinks }` on Vulkan** runs only `attn_kv.comp`'s `-DSINKS`
  build: f16 K/V, bound descriptors, static recording, causal/SWA. Refused: a
  Q8_0 or any other non-f16 cache (the dequant→f16 prepass sits below the early
  return that routes to the sinks kernel), and `AttnMask::Canvas`.
  `decode_eligible` also returns false for any graph containing a sinks op, so a
  V4 decode loses the record-once replay tape. Nothing routes to flash,
  non-FA-coopmat, split-K or the mrows tier, so a sinks layer runs the scalar
  one-workgroup-per-(row, head) kernel at every depth — the thing `attn_partial`
  exists to avoid. A perf pass means teaching at least `attn_partial` +
  `attn_combine` the sink (it folds cleanly into the combine's final `(m, l)`,
  which is where the split-K partials already merge).
- **`Op::Attention { comp }` on Vulkan** (2026-11-16) is `attn_kv.comp`'s four
  `-DCOMP` builds (with and without sinks and the segment bias): f16 raw and
  compressed caches, head dim up to `ATTN_KV_MAX_HD`, static recording only
  (`decode_eligible` refuses it). It is the scalar one-workgroup-per-(row, head)
  kernel and attends EVERY visible compressed key, masking the unselected ones
  with the bias, so a CSA layer's cost grows with `n_visible` (ctx/4) where the
  reference's flash path compacts to the top-k (`docs/models/deepseek-v4.md`,
  "Where upstream's fused DeepSeek kernels live"). The tensor-parallel lowering
  refuses it (the compressed cache has no per-rank split). **Metal refuses
  `comp`** outright: V4's head dim 512 is past its attention bound, so a kernel
  there would serve no model yet (plan 09 S10). Metal's indexer kernel takes
  `block_ratio` but has not run anywhere; the macOS CI job runs
  `crates/infr-metal/tests/parity/indexer.rs`, whose indexer case is ratio 1.
- **The CPU attention arm widens the compressed prefix to f32 on every call**
  (2026-11-16): `len` rows per op, the same pattern as its raw cache, so a CSA
  layer at long context converts `ctx/4` rows per decode step before attending
  any of them. Converting per key inside the dot (or an f32 shadow cache) would
  remove it; not measured yet (plan 09 § 2).
- **`Op::Attention { sinks }` on Metal** runs only `ATTN_SINKS_KERNEL`'s two
  instantiations (`attention_sinks_f32`, `attention_sinks_f16kv`). Refused: a
  decoupled or quantized K/V pair, `AttnMask::Canvas`, and the decode-replay
  tape. Same tier story as Vulkan.
- **`Op::QkNorm { weight: None }` on Vulkan** is `rmsnorm.comp`'s `-DNO_WEIGHT`
  f32 build only; an f16 `x` (llama4's post-rope L2-norm shape) errors. V4's Q
  norm reads the f32 `wq_b` output, so nothing needs the f16 twin yet, and a
  build nothing dispatches is a build nothing tests.
- **`Op::Rope { backward: true }` on Vulkan** is static f32 NORM only
  (`rope_back`, `rope_ff_back`). NEOX+backward, f16-out and the record-once
  `_dyn` path all error. V4's de-rope is NORM on an f32 scratch. Metal's rope is
  one runtime-parameterised kernel, so it carries `backward` on every path
  already.
- **A V4 graph cannot take the record-once decode replay tape at all** — four of
  its ops (`Attention{sinks}`, the three `HyperConnect*`, `Rope{backward}`,
  `QkNorm{weight:None}`) have no `_dyn` twin, so `decode_eligible` is false and
  the seam's mirror gate excludes `c.deepseek4` explicitly. Every V4 decode
  token therefore rebuilds + recompiles its graph. That is a real per-token host
  cost (the thing the tape exists to remove) and the first perf item for this
  arch.
- **`Op::Linear` with `w_off` on an F16 weight is still refused on Vulkan.** F32
  now rides a shifted `bufferDeviceAddress` base (the grouped output
  projection's caller); F16 would need the same at `matmul_proj` / `linear` /
  `native_gemv_f16_anyk_noext`, plus a `w_off % 2 == 0` obligation on the two
  that read the weight as packed u32 words. Nothing produces an f16 `w_off`
  today.
- **gemma4's V-norm and llama4's L2-norm still pass a ones-vector weight** to
  `Op::QkNorm`. They could pass `None` and drop a per-graph `head_dim`-float
  allocation each; the numbers are bit-identical (`x * s * 1.0` is `x * s` in
  IEEE, which `qknorm_weightless_matches_a_ones_weight` asserts at
  `max_err == 0`). A cleanup, not a defect. Blocked for llama4 by the missing
  f16-x weightless kernel above (its L2 norm reads f16); for gemma4, no gemma-4
  model is cached here to confirm its goldens after the change.

### B-DSV4-HC — what the Sinkhorn hyper-connection ops do NOT cover yet (2026-08-10)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the ops, emit nothing"

`Op::HyperConnectMix` / `HyperConnectPre` / `HyperConnectPost` are implemented
and parity-tested on CPU + Vulkan (and typechecked on Metal). What is left:

- **The weightless RMSNorm over the flattened `hc*n_embd` row went the
  ones-vector way**, not the `Op::RmsNorm { weight: Option<_> }` way: one
  `hc_mult*n_embd`-wide vector of 1.0 is uploaded per V4 session, matching the
  three ones-vectors gemma4 / dual-MoE / llama4 already upload. Extending
  `Op::RmsNorm` the way `Op::QkNorm` was extended would drop that allocation for
  all four callers and is the tidier end state; it was out of scope here because
  it is a change to every backend.
- **Performance was not considered at all.** Every kernel is the naive shape:
  `hyper_mix` runs ONE THREAD per token with the `hc × hc` matrix in a private
  array (dynamic indexing into a private array is the classic scratch-memory
  spill), and `hyper_pre` / `hyper_post` are one thread per output element with
  a serial `hc`-term loop and no vectorisation. At `hc = 4` the mix op is
  `rows × 24` floats of work, so it is unlikely to matter; `hyper_post` writes
  `rows × hc × n_embd` and is the one to measure first. Nothing here is
  measured.
- **`hc_mult` is capped at `HYPER_CONNECT_MAX_MULT`** by a host check in each
  backend, and the kernels size a private array by their own copy of it.
  `adapter::tests::shader_bounds::hyper_mix_bound_matches_host` fails if
  `hyper_mix.comp`'s `HC_MAX` drifts from the Rust constant; the MSL copy in
  `elementwise_norms.metal` has no such test (Metal is not built on the Linux
  box, so the test would have to live in `infr-metal` and run on the macOS CI
  job).
- **`n_iter` is not exercised above 40, and `eps` only at 1e-6 / 1e-2.** The
  real V4 values come from `{arch}.hyper_connection.sinkhorn_iterations` and
  `.epsilon`, neither of which has been recorded from a real GGUF (the op is
  described in `docs/models/deepseek-v4.md` § "Sinkhorn hyper-connections").
  Blocked on the real model (`ggml-org/DeepSeek-V4-Flash-0731-GGUF`), which is
  not cached here.
- **The four eps sites are not all pinned at production eps.** At `eps = 1e-6`
  the over-dst site moves the answer by ~3e-7, below the 1e-5 tolerance the
  backend comparisons run at; only the synthetic `eps = 1e-2` case pins it for
  an f32 kernel. Same for the asymmetric iteration COUNT (~1e-11 at 1e-6). Both
  are pinned in exact arithmetic by `hyper_connect_details_are_load_bearing`. If
  a real V4 GGUF turns out to use a small eps, a backend that dropped the
  over-dst eps would pass every test here. Same blocker: the real file's eps.
- **Not general yet: three later families need the same ops (2026-12-15).**
  `glm5-next`, `deepseek41` and `qwen4exp` read hyper-connections too (from
  their key and tensor names in llama.cpp `5676dfbe0`; none was read in full),
  and only `deepseek4` emits these ops. Before the first of the three is ported,
  check their hyper-connection math against `deepseek4`'s and generalise the ops
  (and the synthetic-model test in the style of
  `tests/synthetic_deepseek2/deepseek4.rs`) rather than adding a second set.
  Recorded when phase 04 of the plans (the MLA + indexer families, last present
  at `90540239`) was folded into `docs/plan/00-index.md`'s candidates list.

### B-DSV4-CPU-PERF — what the V4 compressed layers still cost on the CPU (2026-11-16)

**Tag:** deepseek · performance · **Blocked on:** nothing (plan 09 § 2)

The S7 review's two findings are fixed: `Op::Attention` attends only the
compressed keys whose top-k bias is finite and converts only the cache rows some
query keeps (`infr-cpu`'s `attn_kv::comp_rows`), and `Op::LightningIndexer`
scores one row's keys across the pool and keeps its top-k by a partial selection
(`infr-cpu`'s `indexer` module). Output is bit-identical
(`docs/models/deepseek-v4.md` § "Compressed layers on the CPU"). What remains,
measured with `crates/infr-llama/tests/dsv4_cpu_bench.rs` (one decode row at
V4-Flash's geometry over random f16 caches, 32 threads, a quiet Ryzen 9
9950X3D):

- **The attention re-reads the kept rows once per head.** The layer costs at 64k
  context, and the split between the indexer and the attention, are in
  `perf/cpu.md`. The attention is flat in the context (it reads at most `top_k`
  compressed rows); part of it is the raw window and the op's fixed costs. The
  rest is 64 heads each streaming the same 512 converted rows (1 MiB of f32)
  twice, for the dot and the weighted sum: one task is one head
  (`Op::Attention`'s dispatch), so V4's single KV head is read 64 times from
  L2/L3. Grouping the heads that share a KV head into one task, each kept row
  loaded once and dotted with every head's query, would cut that traffic by the
  group size. It changes the attention dispatch every model uses, so it needs
  its own measurement across models; the per-head arithmetic would not change,
  so `attention_blocks_match_one_pair_per_task_bitwise` and the two-segment
  concatenation test keep their bit-for-bit checks.
- **The bench pays a pool wake per op.** It executes each op as its own graph,
  so the pool's workers have parked between ops; in a decode they would still be
  spinning. The fixed 0.2 ms above is an upper bound for that reason.
- **A quantized compressed cache still converts a prefix.** At f16 (the default)
  and f32 the attention converts the kept rows only; at any other KV format it
  dequantizes the prefix up to the last kept row (`attn_kv::comp_rows`' fallback
  arm), which at 64k is most of `len`. Converting quantized rows one by one
  needs a per-row dequant for every KV format, including TurboQuant's rotated
  blocks.
- **Multi-row graphs: measured for the indexer alone, on DeepSeek V3.2's
  shape.** `Op::LightningIndexer` is also what V3.2 emits, with `rows: batch`
  and `block_ratio` 1, so its prefill and decode take the same new scoring and
  selection. A reviewer's scratch bench at 64 heads × 128, `top_k` 2048, f16
  keys, 32 threads, old against new with equal output digests: 512 rows × 4096
  keys 462-464 → 39.9 ms; 512 × 16384 2030-2037 → 149-151 ms; 32 × 16384 134-143
  → 9.5 ms; 1 × 16384 61 → 0.37 ms. Not in the tree's bench, and no V3.2 model
  was run. The score buffer is `rows × keys` f32 (32 MiB for 512 rows at 16k
  keys). This entry used to say "about 335 MiB at a 160k context": that is 512
  rows × 163 840 keys × 4 bytes, V3.2's block ratio 1 (one key per token), and
  is 335.5 MB, i.e. 320 MiB, not 335 MiB. On V4 the keys are blocks of 4, so 512
  rows at 160k take 80 MiB and a 1024-row chunk 160 MiB, plus a top-k bias of
  the same shape. V4's prefill now shrinks its chunk to keep each within 64 MiB
  (`dsv4_emit::prefill_chunk_rows`, `DSV4_PREFILL_SCORE_BYTES`: 1008 rows at
  64k, 408 at 160k, 63 at 1M) and the CPU executor recycles both buffers across
  CSA layers; V3.2's prefill has no such bound and is not run on this box. The
  attention converts the union of the rows' kept sets, at most
  `min(blocks, rows × top_k)` rows (on V4-Flash 32 MiB at 64k, 80 MiB at 160k),
  not bounded further. None of it was timed on a V4 chunk at V4-Flash's
  geometry; `dsv4_cpu_op_bench` times one decode row.
- **Batched prefill: measured on the synthetic file and on one expert layer, not
  on the real file.** The figures are in `perf/cpu.md`. The one-row baseline
  repeats one row, so its experts stay warm in L3: conservative. The real file
  streams its banks from disk, where a chunk reads each routed expert once for
  all its rows. On the real file (§ B-DSV4-REAL) the figures are in
  `perf/cpu.md` too; whether the default chunk height is right for a long prompt
  there was not measured.
- **The rings' round trip** (§ B-DSV4-WIRING) is per token but not O(context):
  it was not measured here.

- **The bench's absolute figures are best-case.** It repeats one op over one
  layer's caches (16 MiB compressed, 4 MiB indexer), which stay in the 9950X3D's
  L3 between runs; a real decode walks every compressed layer's caches. That
  flatters the old code more than the new, which reads only kept rows, so the
  ratio is not inflated. `dot_mn` keeps 16 eight-wide accumulators live, which
  likely spills on AVX2-only x86 and on NEON: speed only, not measured on
  either.

### B-DSV4-POOL — what `Op::CompressPool` does NOT cover yet (2026-08-13)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing; scoped out of the
op-level slice, which was explicitly "add the primitive, emit nothing"

`Op::CompressPool` is implemented and parity-tested on CPU + Vulkan (and
typechecked on Metal): the four ggml nodes both V4 compressor variants share,
fused, with the permutes folded into the indexing. What is left:

- **An all-`-inf` window returns `0.0`, deviating from ggml's `NaN`.** The
  reasoning is on `Op::CompressPool`'s doc and in `docs/models/deepseek-v4.md` §
  "The compressed-KV state machine", "`Op::CompressPool`"; the ggml behaviour
  was read off `ggml_vec_soft_max_f32` in `ggml-cpu/vec.cpp`, not assumed. What
  is NOT established is whether a real V4 forward pass ever PRODUCES such a
  window — `dsv4_build_comp_plan` should only ever pool blocks with at least one
  real row, so the case may be unreachable in practice. If it turns out to be
  reachable, the choice of `0.0` becomes a numerical difference from llama.cpp
  worth re-arguing rather than a defensive default.
- **Scores are assumed finite-or-`-inf`.** A `+inf` or `NaN` score is out of
  contract and unchecked on every backend; it would produce `NaN` silently. The
  gather that feeds it (`Dsv4CompPlan::gather_read_idxs` in `seam/dsv4_plan.rs`,
  called from `seam/dsv4_emit`) is what should make that impossible; whether it
  does was not checked.
- **Perf is unmeasured, and the kernel is the obvious shape, not a tuned one.**
  Vulkan and Metal run one thread per output element, each walking its own
  window with stride `n_embd`, and read `scores` twice (max pass, then exp
  pass). At HCA's `window = 128` that is 128 strided loads per lane; a
  workgroup-cooperative form (one group per block, lanes splitting the window, a
  subgroup max/sum reduction) is the natural next step; `seam/dsv4_emit` calls
  the op now, but no profile has sized it. The CPU arm keeps two `n_embd`-wide
  scratch vectors per block, allocated inside the chunk closure — fine for a
  test, worth hoisting if it ever runs hot.

### B-DSV4-HASH — what hash-routed MoE / the SwiGLU clamp do NOT cover yet (2026-08-13)

**Tag:** deepseek · vulkan · metal · **Blocked on:** nothing

Hash routing now EMITS and generates on CPU + Vulkan: `Op::GatherI32`
(`gather_i32.comp`, and the CPU interpreter arm) reads the token's row of
`blk.N.ffn_gate_tid2eid` into the `[batch, n_expert_used]` selection
`Op::MoeFfn::expert_ids` consumes, and `generate_dense_backend` no longer
refuses a hash-routed layer. See `docs/models/deepseek-v4.md` § "Hash routing
and the SwiGLU clamp". What is left:

- **`Op::GatherI32` is REFUSED on Metal**, by name, in `run_op`, and a V4 MoE
  layer cannot run there anyway: the Metal DEVICE `Op::MoeFfn` path asserts
  `MoeGating::Softmax` and V4's gating is mandatory `SqrtSoftplus` (recorded
  since 2026-08-10), so implementing the gather alone would only move the
  failure one op later. Hash routing and the clamp are implemented there
  (`moe_topk`'s `hash` flag, `gatedact_f32`'s `do_clamp`/`limit`) and
  `moe_ffn_hash_routing_parity` covers the softmax shape; the sqrt-softplus
  refusal is the real blocker and is untouched. Whoever lifts the assert owns
  the gather too: one small MSL kernel, or a host arm beside `Op::MoeFfn`'s
  existing host fallback, which already implements `expert_ids`.
- **The gather has NO `_dyn` twin and was not considered for the replay tape.**
  It falls through `decode_eligible`'s `_ => {}`, i.e. it is treated as
  replay-safe (it is: pos-independent, and its `ids` input is the same buffer
  `Op::EmbedGather` reads under the chained decode). Nothing exercises that,
  because V4 is excluded from the tape outright for four other reasons (§
  B-DSV4). Re-examine when V4 gets its tape.
- **The gather runs once per hash layer per step, un-fused and unmeasured.** All
  `hash_layer_count` layers gather the SAME token's ids at the same `n_used`
  width, so the whole selection could be one dispatch over a stacked table (or
  cached across layers) instead of one dispatch each. At `hash_layer_count = 3`
  on the shipped file that is 3 dispatches of 6 threads — expected to be noise
  next to the MoE itself, but nothing was profiled.
- **The table is read as ONE bound storage buffer** (size and rationale in
  `docs/models/deepseek-v4.md` § "Hash routing and the SwiGLU clamp"; 8 MB at a
  256k vocab and `n_used = 8`), and `Recorder::vkb` asserts the range against
  the device's real `maxStorageBufferRange`. A future table that tripped that
  assert would need a `-DSTREAMED` twin, which does not exist.
- **`batch > 1` runs on the CPU only** (the CPU side is in
  `docs/models/deepseek-v4-prefill.md` § "Batched prefill"). On Vulkan V4 still
  prefills one position per graph (§ B-DSV4-WIRING, the GPU backends bullet), so
  `gather_i32.comp` has run at `rows > 1` only in the op-level parity test.

- **The Vulkan PAGED MoE path refuses both features.** `execute_paged_moe`
  returns an error for `expert_ids` and for a clamp with
  Sigmoid/`weight_before`. The pager exists for an expert bank too large for
  VRAM (Llama-4-Scout); a V4 hash layer is not that model, and a second untested
  hash path there would have had no caller. If a V4 checkpoint ever needs the
  pager this is the gap.
- **Vulkan's strided/sigmoid gated forms refuse the clamp.** `gelu_mul_off`
  (gemma4's per-layer-embd gate) and `mul_sigmoid` push the clamp words as zero
  and the adapter returns an error if a clamp reaches them. V4 is SiLU, so
  nothing needs them; a future clamped GELU-with-strides would.
- **Performance was not considered.** The clamp adds a workgroup-uniform branch
  and one `min`/`clamp` per element to `silu_mul`/`silu_mul_fused` — expected to
  be free, not measured. `moe_topk`'s hash branch replaces the whole `n_used`
  reduction with an `n_used`-element copy, so it can only be faster; also not
  measured.

### B-DSV4-REAL — the shipped V4 file runs on CPU (2026-08-13, run 2026-11-16)

**Tag:** deepseek · streaming · **Blocked on:** nothing

The run, its speed and where a decode token's time went: recorded in
`docs/perf/cpu.md`, "DeepSeek-V4-Flash Q2_K_S".

**Not established: any NUMBER the graph computes on this file.** The synthetic
oracle (§ B-DSV4-ORACLE) says the emit computes what llama.cpp computes on small
files at this file's hyper-connection count and YaRN keys; it says nothing about
the quantized weights, the 64-head indexer at `top_k` 512 past 2051 tokens, or
long-context top-k selection, and llama.cpp cannot load this file on this
machine (plan 09 S8). Coherent English for two prompts is the only evidence. Its
tokenizer IS checked: `joyai-llm` now maps to the `deepseek-v3` regex list, and
`deepseek_v4_tokenizes_as_llama_cpp` holds twelve strings to `llama-tokenize`'s
ids (vocabulary only, first shard). The "Hi" prompt's ids
(`[0, 128803, 23166, 128804, 128822]`) did not change with the mapping. Vulkan
and Metal refuse the file's first compressed layer by name.

**What is left, ranked:**

- **Decode is disk-bound on expert misses at the 12g cache.** A bigger cache
  helps only as it warms. Levers not built: overlapping the next pin wave with
  compute (routing for layer l is only known after its attention, so this would
  be the down bank's reads behind the gate/up GEMMs, or a speculative prefetch
  from the previous token's routing); unbuffered reads
  (`FILE_FLAG_NO_BUFFERING`), which would also stop the double caching below.
- **Compute is about 0.31 s a token** and was not profiled per op on this file.
- **Prefill of a cold model reads every whole weight once** (7.6 GB of dense
  classes, 4.8 s of summed read time at 12g) before the experts; 16 s for five
  tokens. Not optimized.
- **A long prompt prefills layer-major since 2026-11-17** and reads each routed
  expert once (§ B-CPU-EXPERT-PAGING has what is left (`docs/perf/cpu.md`,
  "DeepSeek V4 prefill on the CPU", has the runs)); a 1443-token prompt in two
  default chunks prefilled in 195 to 207 s.
- **Buffered reads grow the system file cache's working set.** On the 48-token
  default run `\Memory\Cache Bytes` rose from 245 MiB to 3701 MiB, which counts
  as in use, not available; available memory bottomed at 19154 MiB against the
  21687 MiB (half of 43329 MiB) the budget rule leaves. The process itself
  stayed inside its budget (private bytes 20872 MiB for a 21.55 GB arena plus
  1.19 GB priced). The `RANDOM_ACCESS` and `SEQUENTIAL_SCAN` open flags did not
  prevent it in a standalone bench; unbuffered I/O would, and needs
  sector-aligned reads.

The file's layer kinds: recorded in `docs/models/deepseek-v4.md`, "The shipped
V4-Flash file's tensor shapes".

### B-CPU-EXPERT-PAGING — what per-expert CPU paging left (2026-11-16)

**Tag:** streaming · cpu · **Blocked on:** nothing

`infr_cpu::paged` pages a MoE bank one block per expert and `Op::MoeFfn` pins
only its routed experts (`CpuBackend::moe_banks`). Left:

- **The expert pool needs one op's worst case to exist at all:** `n_expert`
  slots for each bank of that pool's slice size one layer has (three on
  V4-Flash's split banks: 768 slots, 2.1 GB), because a prefill chunk can route
  to every expert and the op pins all of a layer's banks together. Below that
  the banks stay mapped, as any unseatable class does. Layer-major prefill reads
  each expert once only while a layer's union fits beside what is pinned, which
  the floor guarantees. Pinning per bank, or per group of buckets, would lower
  the floor; not built, and no budget that small was tried on a real MoE file.
- **`infr serve --parallel N` on the CPU** holds up to N ops' pins at once; the
  floor prices one (the gap B35 records for the whole tier, now larger for
  experts). And each CPU resident sizes its arena when it opens: a second
  generation that starts while the model's own resident is out opens another
  (`SeamModel::with_cpu`), which measures available memory at that moment —
  after the first arena was taken — and takes half of what is left. Two
  concurrent generations can so hold three quarters of what was available at the
  first one's start. Behaviour read from the code, not run on a large model.
- **The repack cache is priced at its whole budget** (`cpu_repack_reserve`, 4096
  MiB by default) whenever the fused Q4_K expert path can fill it, though the
  packs a run actually keeps may be fewer; not measured on a paged Q4_K MoE
  model (qwen35moe, gemma4's MoE).
- **`cpu_committed_bytes` prices the KV cache without the sliding-window ring**
  (`cpu_kv_bytes`): in the formats the runner resolves on the CPU
  (`kv_ladder_fmts`), through `kv_bytes_estimate_fmt`, the function the GPU fit
  uses, so V4's compressed caches are priced at what the session allocates for
  them (`dsv4_comp_allocs`, each buffer `Dsv4CompBuf::bytes`), but the raw cache
  is priced at the whole context without the ring the CPU uses, which
  over-prices it (conservative). The 1 GiB activation reserve is a reserve, not
  a measurement per model.
- **A V4 prompt of several chunks now prefills layer-major and reads each routed
  expert once (2026-11-17); what that left.**
  `docs/models/deepseek-v4-prefill.md` § "Layer-major prefill on the CPU" has
  the design and the tests, and `docs/perf/cpu.md` § "DeepSeek V4 prefill on the
  CPU" the runs and figures. Evidence: a 1443-token prompt in two default chunks
  read 23 292 expert blocks, each exactly once by the pager trace. Left:
  - **Small chunks stay chunk-major, by measurement only.** In 32-row chunks a
    69-token prompt was slower layer-major (`docs/perf/cpu.md`), so the default
    needs chunks of `seam::HOST_LAYER_MAJOR_MIN_ROWS` (256); nothing between 32
    and 1024 rows was run, so the threshold is a choice between two points. The
    likely cause is that a small chunk's sweep (about 20 GB) stays in the OS
    file cache, so chunk-major's re-reads are copies; that was inferred from
    timings, not measured per read (the re-read counters
    `HostPagerStats::rereads` now exist; no chunk-major run printed them).
    Unbuffered reads (B-DSV4-REAL) would remove the confound and the double
    caching both, and might let the order pay at any height.
  - **Non-wait time of the 32-row runs** (16.0 s layer-major against 8.8 s) is
    unexplained: the synthetic bench shows no per-span cost (229.3 against 230.8
    ms for 16 graphs against 80), so it was not the span graphs.
  - **The decode warm start keeps only the last row's experts and the most
    routed of the last chunk** (`PagedWeights::done_keep_share`; hit counts in
    `docs/perf/cpu.md`). Counting routed rows over all of a layer's chunks, not
    just its last, was not tried.
  - **Not measured, and so not on by default: chunks of 256 rows, and concurrent
    sessions.** `HOST_LAYER_MAJOR_MIN_ROWS` (256) admits first chunks no run had
    (only 32, slower, and 1024, faster, were measured); a request sharing the
    backend (`infr serve --parallel`, chunks of `device.ubatch_parallel`) keeps
    chunk-major whatever its height. To decide both: on V4-Flash at 12 GB, the
    same 1443-token prompt at `--ubatch 256` and `512`, layer-major against
    chunk-major (`INFR_LAYER_MAJOR`), with `INFR_PAGER_STATS` (prefill time,
    reads, re-reads and their time); then two concurrent
    `infr serve --parallel 2` requests, one decoding while the other prefills a
    long prompt, comparing the decoding one's ms a token and expert hits in both
    orders. On the CPU today two concurrent generations do not share an arena
    (each opens its own resident, `SeamModel::with_cpu`), so the question is
    their combined memory and disk bandwidth, not one evicting the other's
    experts; if they ever share one, the demotions must spare what the other
    session uses.
  - **The chunk-major run held about 8.5 GB more of the box's memory than the
    layer-major ones** (lowest free memory 11.5 GB against about 20 GB, run 6
    against 5 and 7), unexplained. The guess that a whole-model graph zero-fills
    every layer's intermediate buffers at once does not hold up in the code: the
    compressed tiers' scratch is declared once per tier and shared by every
    layer of it (`dsv4_emit::Dsv4Tiers`), and the other scratch once per graph,
    so a whole-model graph holds at most both tiers' scratch at the chunk height
    where a span graph holds one tier's — hundreds of MB at 1024 rows (the
    widened stream's two `[rows, hc_mult * n_embd]` f32 buffers are 128 MiB),
    not gigabytes. Chunk-major had read about 1.7 times the bytes by then (108
    GB predicted against 64), and buffered reads grow the system file cache's
    working set (§ B-DSV4-REAL), which is the more likely cause; not measured.
  - **Other families keep chunk-major on the CPU arena**
    (`seam::host_layer_major`): no other family was checked bit for bit
    layer-major on the CPU (gemma4's KV-sharing layers read another layer's
    cache, which needs its own argument). `paging.layer_major = true` forces it
    on any family.
- **The six-minute hang on a broken bank stride (2026-11-16), and locks above
  the CPU backend after a panicking forward:** recorded in
  `docs/internals/disk-streaming.md`, "3.9 Locks and panics in the CPU expert
  pager".
- **Not covered by a test on a real MoE file other than V4-Flash** (the
  synthetic V4 fixture and an op-level test cover the mechanism, the latter
  bitwise against whole banks while evicting for f32, Q8_0, Q4_K and Q2_K in
  both bank layouts; Qwen3-30B-A3B and ERNIE-4.5-21B-A3B on the CPU with
  `paging.dram` were not run).
- **`hunyuan-dense` and `hy_v4`** are mapped to the DeepSeek V3 split (as
  `joyai-llm` is) but not checked against a real file with either pre-type.

### B-DSV4-ORACLE — llama.cpp over the synthetic V4 file: what it covers and what it does not (2026-11-16)

**Tag:** deepseek · **Blocked on:** nothing (each gap names its own)

`crates/infr-llama/tests/synthetic_deepseek4_llama_cpp.rs` and
`docs/models/deepseek-v4-oracle.md` § "The synthetic llama.cpp oracle" have the
design and the numbers. Open items:

- **Two llama.cpp defects at `5676dfbe0`.** A V4 file with no ratio-4 layer dies
  with an integer division by zero in `llama_kv_cache`'s constructor: the
  DeepSeek branch sets `attn_rot_k` without the `n_embd_head_k_all > 0` check
  the general condition has, so with an indexer cache of no layers and a head
  width of 0 the `while (n_embd_head_k_all % (2*n_rot_k) == 0)` loop doubles
  `n_rot_k` until it wraps to 0, and the next test divides by zero. Filed as
  ggml-org/llama.cpp issue 32424 (2026-11-17). And `build_hc_mixes` asserts
  `hc_mult == 4`: not reported, which is the user's call. Neither affects the
  shipped file. The oracle works around the first with a null ratio-4 tail layer
  (`OracleCase::null_tail`), which is exact only while `attn_output_b`
  multiplies a finite attention output; the layer can go once a llama.cpp with
  the fix is the pinned reference.
- **Every case is scored in CI** since slice S7 (`ratio0`, `hca`, `mixed`,
  `csa`; max |logit diff| at most 1.6e-4 at any stored length). `csa`'s first
  data (4 indexer heads) missed by 3.4e-3 at 131 tokens; the bisect found exact
  zero-score ties at the top-k boundary, broken differently by llama.cpp's
  `std::partial_sort` and infr's lower-index rule, which no weight noise can
  expose. `csa` now has 16 indexer heads and another prompt (`prompt_salt` 6).
  The robustness check still cannot see an exact tie; the 16 heads make one
  improbable (all 16 dots negative), and for the checked-in data infr's own
  scores showed none, measured once by hand with a temporary dump.
- **Skipping the Hadamard rotation of the LID keys flips 2 of 432 selections**
  on the `csa` run (positions 111 and 122, last layer, margins 1.2e-4 and 1.8e-4
  in infr's scores; a temporary rotation in infr made every selection agree).
  Neither reaches a stored logit. On V4-Flash, f16-scale near-ties will choose
  differently from llama.cpp at a comparable rate. **Decision for the user:**
  port the rotation (a 128 × 128 orthonormal multiply on each LID row and each
  indexer query head, 64 heads × 128² multiply-adds per token per CSA layer on
  V4-Flash) for selection-level agreement, or keep the unrotated keys, which are
  equally correct in exact arithmetic. Not done: S7 kept the plan's choice.
- **Selection agreement is checked in CI only on the stored runs**
  (`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`: every row of the `csa`
  131-token and `mixed` 300-token one-token-per-step runs). The near-tie guard
  reads infr's scores, not llama.cpp's, because llama-debug prints only six
  values of a score row; where the engines keep the same blocks the two agree to
  f32 rounding, but a near-tie llama.cpp has and infr does not would pass it.
  `mixed`'s selection is `all` at every row by construction (its `top_k` is at
  least the padded width), so it checks only that infr keeps every block there.
- **Only the CPU backend is scored against llama.cpp.** Vulkan's ratio-0 emit is
  checked against infr's own CPU (`gpu_synthetic_deepseek4_ratio0_matches_cpu`,
  at `hc_mult = 2`), not against the oracle data; a `prefill_logits_vulkan` twin
  of `synthetic_dsv4_ratio0_cpu_matches_llama_cpp` behind the GPU `#[ignore]` is
  a few lines.
- **`hc_mult = 2` and `hc_mult = 1` cannot be oracle-checked**, because
  llama.cpp refuses them. The canonical fixture keeps `hc_mult = 2` for infr's
  own tests, so those paths stay checked only by infr's mechanism tests.
- **What the synthetic oracle cannot reach:** quantized weights (every tensor is
  f32 but the i32 routing table, so the BF16 routers and Q8_0/Q2_K paths of the
  real file are untouched), the `deepseek-v3` tokenizer, and decode past the
  prompt. infr's side of every comparison is now its batched CPU prefill; it
  gives the numbers the one-position runs gave, to the last digit printed, and
  is held bit-identical to them by `seam/dsv4_emit/tests/prefill.rs`.
- **The sums files are 52 to 66 KB each**, mostly the compressors' intermediate
  rows at 7 positions. Trimming to the final roped rows would halve them; kept
  whole because S6/S7 bisect on the intermediates.
- **The indexer's top-k is oracle-checked only up to 131 tokens, on one case
  (`csa`).** Longer prompts with a biting `top_k` always held a near-tie that
  ±1e-3 noise on the indexer weights flips (40 prompt sequences tried at 300
  tokens, 30 at 520; `docs/models/deepseek-v4-oracle.md`, "The synthetic
  llama.cpp oracle"; at 4 indexer heads). Covering long-context selection needs
  a fixture whose indexer scores are decisive by construction (for example keys
  with a few strongly separated levels) rather than random; not attempted. The
  robustness check is by perturbation, not by reading the score gaps, which
  `llama-debug` prints only as the first and last three values of each row.

### B-DSV4-HC1-FIXTURE — a one-layer `hc_mult = 1` V4 fixture for from-definition checks (2026-12-08)

**Tag:** deepseek · testing · **Blocked on:** nothing

llama.cpp asserts `hc_mult == 4` (`build_hc_mixes`), so no oracle can check a V4
file at `hc_mult = 1`, and the canonical fixture keeps `hc_mult = 2`. A
one-layer `hc_mult = 1` file would let a from-definition host computation check
a whole layer (not only the compressor's ops, which
`hca_compressor_rows_match_their_definition_in_any_graphs` and the CSA twins
already check) with the hyper-connection collapsed to its trivial case. Planned
under S5/S6 of the old plan 09 and not built; the compressor ops are checked
alone instead (`docs/models/deepseek-v4.md` § "Contracts the emit keeps").
Evidence: a ratio-0 `hc_mult = 1` file exists as the CPU control arm of
`synthetic_deepseek4_stream_mixing_is_load_bearing`
(`crates/infr-llama/tests/synthetic_deepseek2/deepseek4.rs`; read: it asserts
the `comb` perturbation is exactly inert there), but it checks no layer against
a definition, and no compressed-layer `hc_mult = 1` fixture exists. llama.cpp's
`hc_mult == 4` assert means no oracle can check such a file.

### B-DEEPSEEK-OPEN-QUESTIONS — does a DeepSeek chat template end a turn outside the stop set (2026-12-13)

**Tag:** deepseek · **Kind:** open question · **Evidence:** read, not run

Moved from `docs/models/deepseek.md`, "Questions that were open", item 7; every
other item there is settled and stays in that doc. Plan 09 holds the open V4
work and tracks no question of this kind, so this is not a duplicate of it.

- **Does a DeepSeek chat template end a turn on a token outside the stop set?**
  The doc's claim was that `add_chat_eos` appends a fixed list that does not
  include `<｜end▁of▁sentence｜>`, which is normally the GGUF's declared
  `tokenizer.ggml.eos_token_id` and so already in `eos_ids`. That description is
  reversed, not just stale: `EOG_TOKEN_TEXTS` itself contains
  `<｜end▁of▁sentence｜>` (`crates/infr-llama/src/eog.rs`), and `add_chat_eos`
  (`crates/infr-llama/src/eog.rs`) now appends the GGUF's `eot` / `eom` ids and
  the `EOG_TOKEN_TEXTS` entries the vocabulary types as control tokens
  (`eog_ids`). What is still unchecked is whether the chat template of a
  DeepSeek GGUF (V2-Lite, V3, V4) ends turns on a token that none of those
  sources names. Settled by: reading `tokenizer.chat_template` and the eos/eot
  keys of each DeepSeek GGUF in the HF cache against `eog_ids`' output. Not run.

### B-DEEPSEEK-TEST-FILES — the DeepSeek V1 and V2-Lite tests need files from a trusted source (2026-12-24)

**Tag:** deepseek · tests · **Waits for:** the refactor landing

The real-file tests of `deepseek` (DeepSeek MoE 16B) and `deepseek2` (V2-Lite),
and `weight_dequant_parity`, take a file only from a variable, and skip without
it: no allowed model source publishes a GGUF of either model.

- `INFR_TEST_DEEPSEEK`: `cpu_deepseek_config`, `cpu_deepseek_prefill_paris`.
- `INFR_TEST_DEEPSEEK2`: the `cpu_deepseek2_*` tests,
  `gpu_seam_matches_cpu_deepseek2` and `weight_dequant_parity`.

**To do (owner, 2026-12-24: convert an official copy):** convert DeepSeek's own
safetensors with llama.cpp's converter, quantize to Q4_K_M, and write the steps
and the source revision in `docs/models/deepseek.md`. The V2-Lite file needs the
absorbed layout (`attn_k_b` and `attn_v_b`, not `attn_kv_b`). Check the free
disk space first: the unquantized files are large. Then run the tests with both
variables set. Once they pass on the converted files, delete the downloaded
originals and any unquantized GGUF made on the way (owner, 2026-12-24).

The safetensors downloads are 32.8 GB (`deepseek-moe-16b-chat`) and 31.4 GB
(`DeepSeek-V2-Lite-Chat`).
`lmstudio-community/DeepSeek-Coder-V2-Lite-Instruct-GGUF` cannot stand in: it
has the older layout (`attn_kv_b`). Whether a converted file reproduces the
`cpu_deepseek2_golden` hash is not known.

### B-DEEPSEEK-SAFETENSORS — load DeepSeek's own safetensors directories (2026-12-24)

**Tag:** deepseek · formats · **Kind:** new model support, so last in the order

infr loads a Hugging Face safetensors directory for `qwen2`, `qwen3` and `lfm3`
only, and plan 31 has no slice for a DeepSeek family. It would take the config
keys, the tensor names, the tokenizer, and one tensor per expert joined into
stacks, which S2g builds for the other MoE families, so it comes after S2g.
Releases stored as FP8 also need that dtype. The proof is the one the other
families have: the directory against a GGUF converted from it.

### B-GGUF-META-IGNORED — GGUF keys infr still does not apply (2026-11-12)

**Tag:** gguf

- **`general.sampling.*` beyond temp / top_k / top_p.** Those three are now
  applied (`arch::declared_sampling`), ordered arch table → sidecar
  `generation_config.json` → GGUF keys → anything the user set; llama.cpp reads
  only the GGUF. llama.cpp's `common_init_sampler_from_model` also applies
  `min_p`, `penalty_repeat`, `penalty_last_n`, `xtc_*`, `mirostat*` and
  `sequence`, and infr has no engine-wide setting for any of them, so a file
  that pairs a hot temperature with `min_p` or a repeat penalty gets the
  temperature without its counterweight. `unapplied_sampling_keys` names those
  keys in one load-time warning. llama.cpp also keeps a built-in `min_p` under a
  GGUF temperature; infr has no equivalent. Of the files to hand, only the
  DeepSeek-V4 one declares these keys (temp 1.0, top_p 1.0).
- **`{arch}.embedding_length_out`** = 16384 on V4 (= `hc_mult · n_embd`, the
  un-collapsed hyper-connection residual). In llama.cpp this feeds
  `llama_hparams::n_embd_out()`, which sizes the EMBEDDINGS output buffer only —
  never the logits path — so ignoring it costs nothing while infr has no
  embeddings endpoint. It becomes wrong the moment one exists for an arch whose
  output width differs from `embedding_length`.

<!-- ── hardware-capability audit, 2026-08-11 ─────────────────────────────────
     Three follow-up slices came out of one read-only audit of what infr detects
     about a GPU versus what llama.cpp detects. The prefixes are the slices:
       B-HWDET-*   detection and gating          (task #16)
       B-NVSHAPE-* NVIDIA kernel shapes          (task #17)
       B-DSHW-*    DeepSeek-specific fast paths  (task #18)
     HARDWARE REALITY FOR EVERY ENTRY BELOW: this box has one RX 7900 XTX
     (RDNA3, RADV) and no NVIDIA, Intel or Apple part. Each entry states its own
     evidence; anything about NVIDIA or Intel BEHAVIOUR is read off llama.cpp's
     source, never observed here. -->

### B-HWDET-VENDOR-RULES — the coopmat driver rules and the arch bucket exist now, and NONE of their non-RADV arms can be run here (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** NVIDIA / Intel / AMD-proprietary
hardware; nothing else

**What is actually verified:** only the RADV/RDNA3 arm, on this box — the banner
now prints `AmdRdna3/MESA_RADV` and every coopmat tier stayed live
(`f16cm:y i8cm:y`), i.e. the filter (`caps::coopmat_trust`, recorded in
`docs/kernel-tuning.md` after `gemm.cm8`) is a no-op here. Everything else is
unit-tested over synthetic `DeviceProbe` values only (`caps::tests`), which
proves the RULE, not the PROBE that feeds it. Since then (re-checked 2026-12-07)
five devices off this rule's RADV arm have filled one, each a `measured = true`
fixture in `crates/infr-vulkan/src/tuning/fixtures.toml`: `intel-rplu-igpu-anv`
(arch `IntelXe1`), `mx550-nvidia` (`NvidiaPreTuring`, since it lacks
`VK_KHR_cooperative_matrix`), and the AMD Windows driver's `rx7900xtx-amdwin`,
`rx9060xt-amdwin` and `raphael-igpu-amdwin`. The file's other NVIDIA and Intel
fixtures (`nvidia-rtx2080ti`, `intel-arc-a770-anv`) are built, not measured.
Re-check the items below against the measured ones before acting on them.

**The specific things a machine with one of those parts should check first:**

- That `probe_device_facts` fills `wavefronts_per_simd` / `warps_per_sm` / the
  packed-dot bits on the parts the measured fixtures do not cover: a discrete
  Intel Arc, an NVIDIA Turing or newer (`warps_per_sm`), and an AMD proprietary
  RDNA4 (`rx9060xt-amdwin`'s `AmdRdna4` was recomputed from its dumped facts,
  not dumped). A silently-zero field misfiles the device as `DeviceArch::Other`,
  which on an AMD proprietary driver means coopmat REFUSED (fail-safe) but on
  Intel means the 16x16x16 tier refused too. The dumped `arch` values
  (`infr tune show --json` prints them from the live probe) already resolve for
  `rx7900xtx-amdwin` (`AmdRdna3`), `raphael-igpu-amdwin` (`AmdRdna2`) and
  `intel-rplu-igpu-anv` (`IntelXe1`); `mx550-nvidia`'s `NvidiaPreTuring` needs
  no `warps_per_sm`.
- Whether the Intel `Tile8Only` verdict is the right shape for `infr` at all. It
  was chosen so the `_cm8` `native_gemm_warp` builds stay reachable on Alchemist
  (they are the only kernels at that shape, and the only reason the opt-in
  exists); the alternative — refusing Intel pre-Xe2 coopmat outright, as
  upstream does — would make those builds dead code on every Intel part.
- That an `AMD_PROPRIETARY` refusal is survivable: it drops the device to the
  non-coopmat ladder, which is a large prefill regression, not a failure. There
  is no force-on knob to override the deny-list; adding one
  (`INFR_COOPMAT_FORCE` next to `INFR_COOPMAT=0`, in plan 13, not started) is
  the obvious escape hatch if a real device is misjudged.

### B-HWDET-LIMITS — compute limits: what the workgroup-size guard does not cover (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** a perf measurement, and hardware
with limits below desktop drivers'

Read from the device and enforced now: `maxPushConstantsSize` and the compute
workgroup limits (`caps::KernelLimits`, checked per kernel by
`caps::check_kernel_workgroup` in `ops::try_make_compute_kernel` and in
`matmul_f32`, against the workgroup size the module runs as specialized and, for
a pinned width, `maxComputeWorkgroupSubgroups`), and `maxStorageBufferRange`
(`Recorder::vkb`'s release assert). A kernel the device cannot hold is refused
by name, the forward that asked for it fails with that error, and the refusal is
not cached. `Recorder::rmsnorm` asks the same predicate (`KernelLimits::admits`)
before choosing the 1024-wide `rmsnorm_wide`, so a smaller device decodes on the
256-thread `rmsnorm`. All of this is tested through test-only overrides (see
B144), not on a device that actually has such limits. What is left:

- **A device under 256 invocations runs no rmsnorm at all.** The fallback is the
  256-thread build, so such a device is refused at the first norm. Vulkan only
  guarantees 128; desktop drivers report 1024 or more. A 128-thread twin would
  close it if such a device ever matters.
- **`maxComputeWorkGroupCount[0]`** is read (`KernelLimits::workgroup_count_x`)
  only by the batched-MoE expert GEMMs' refusal (B-EXPERT-GRID-Z):
  `Recorder::MAX_GROUP_COUNT_X` stays at the spec minimum for `dispatch_wide`,
  so every dispatch wider than that takes the 2-D split (`dispatch_wide`) even
  on RDNA3, whose limit is far higher. Correct everywhere; whether the split
  costs anything measurable has never been profiled, and that measurement is the
  blocker. The flat grids that do not go through `dispatch_wide` at all are B65.
- **`minStorageBufferOffsetAlignment`** is not queried: 256, the spec's maximum
  for it, is used everywhere (`BDA_WEIGHT_ALIGN`, `vkb`'s ranges). Correct on
  every device; the over-alignment's cost is unmeasured.

### B-WAVE64-GCN-UNVERIFIED — the wave64 path has never run on GCN hardware here (2026-11-16)

**Tag:** vulkan · amd · **Blocked on:** a GCN card (Polaris, Vega), issue #94

Wave64-only devices run the wave32 kernels through `shaders/wave64.glsl` (ported
from the KessokuNet fork, commit `b108ff42f` by korewaChino, then reworked
here): every pipeline pins subgroup 64 and sets the `W64` specialization
constant. A workgroup of at most 32 invocations runs as one subgroup (id 0, lane
= `gl_LocalInvocationIndex`, plain subgroup operations over exactly its own
lanes); every larger one is 64-aligned in x, asks for full subgroups, and runs
each 64-lane subgroup as two 32-lane halves with cluster-32 operations.
Cooperative matrix is off on that path (`caps::subgroup_mode`, the `!wave64`
filter on `coopmat_f16`).

- **Verified here (2026-11-16/17):** the same path on RDNA, forced with
  `kernels.vulkan.force_wave64` (`INFR_FORCE_WAVE64=1`), under AMD's Windows
  driver on the RX 7900 XTX and the RDNA2 iGPU: the GPU gate (op parity, the
  `infr-vulkan` lib, the whole-model GPU-vs-CPU and golden tests) and
  `mmv_mw_parity`; results are in the PR that landed it. Both drivers report a
  subgroup range of [32, 64].
  `subgroup::tests::subgroup_kernels_are_wave64_safe` checks every built module
  statically.
- **Not verified by us:** GCN itself. The fork author reports two GPU-vs-CPU
  model tests passing on an RX 580 (RADV, Mesa 26.2.5) with the fork's ORIGINAL
  commit, before our changes (include placement, the one-subgroup mode for small
  workgroups, the scan rewrite, full subgroups, coopmat off). GCN under AMD's
  Windows driver has not been run by anyone we know of.
- **Still assumed, and checked at startup:** a workgroup of at most 32
  invocations on a 64-pinned pipeline is ONE subgroup (wherever its lanes sit in
  the wave), and its inclusive scan runs in `gl_LocalInvocationIndex` order —
  the second only `deltanet_gates.comp` needs. `wave64_probe.comp` measures both
  on every device that takes the wave64 path (`caps::check_wave64_layout`), and
  a driver that breaks either is refused. The probe is one 32-wide workgroup; a
  driver that treated some other pipeline differently would not be caught.
- **No ordering assumption otherwise:** the 64-aligned workgroups use virtual
  subgroup ids and lanes only relative to each other, and full subgroups make
  the halves dense. The earlier note that the wave32 kernels all rely on
  in-order lane packing was wrong; only `deltanet_gates` mixes the subgroup lane
  with the invocation index.
- **Unreachable builds:** the `_sg16` decode builds include `wave64.glsl` but
  are never dispatched on the wave64 path: `sg_pref` stays 32 there, since 16 is
  outside the [64, 64] range the path reports.
- **The Qwen3-30B-A3B "KV capacity 0" failures were not this path (settled
  2026-11-17):** on a quiet box, `gpu_seam_paged_moe_matches_resident_and_cpu`
  passed 62 of 62 runs alternating `origin/main` and the branch (15+15 native,
  15+15 forced, 8+8 back to back after the test that precedes it in the gate),
  and the test's resident leg measured the same live room after its weights on
  `origin/main`, the branch and the branch forced, to the byte in the same round
  (3.19 GiB at its 1-row chunk). A capacity of 0 needs that room under the 0.30
  GiB a one-token context and the driver reserve take, so about 2.9 GiB more
  device memory held by another process between the expert-budget snapshot and
  the post-load measurement. The earlier failures all came within a few hours of
  each other, when other GPU work on the box is the likeliest cause; nothing
  recorded what held the memory then. Such a session now refuses at load with
  the measured numbers (`reclamp_ctx_to_live_room`), so the next one explains
  itself.
- **Integer inclusive scan:** `vw_half_inclusive_add` is float-only, so an
  integer `subgroupInclusiveAdd` under the header fails to compile (glslc: the
  macro's float arm cannot be assigned to a `uint`). No kernel has one; a kernel
  that needs one needs an integer twin added first.
- **Possible later optimization:** a 32-wide workgroup on this path leaves half
  of each wave idle. The dense subgroup GEMV (`native_gemv_sg`) runs 64 lanes
  natively there; the fork's other wave64-native kernels (`a1f58563b` and
  follow-ups) are plan 10's S6 onwards. Speed on GCN is not measured.

### B-SG-GEMV-WIDTHS — the specialized subgroup GEMV: GCN, and width 8 on the Xe1 (2026-12-22)

**Tag:** vulkan · perf · accuracy · **Blocked on:** a GCN owner, for the first
item

`native_gemv_sg` takes its width by specialization constant
(`docs/kernel-tuning.md`, "Subgroup width and rows of a `params.glsl` kernel",
which says how "no slower" is shown and what each driver gave). Open:

- **A wave64-only card (GCN).** Native 64 is its default for this kernel and is
  timed on none. Under AMD's Windows driver the RX 9060 XT lost 13 to 15% with
  it on the forced path; `gemv_sg.width=32` runs the emulation to compare with.
- **Width 8 on the Xe1.** `decode_gemv_bw` at the default 2 rows reads 13 to 22%
  more GB/s than width 16 on every shape the default route takes (12288x4096:
  13.23 against 11.56), 32 reads 34 to 58% less, and at 4 or 8 rows 8 wins on
  few shapes. Next: a model-level A/B of `gemv_sg.width=8`, then a row.
- **`decode_gemv_bw` on a small card:** it panics on the VRAM budget on the
  MX550 (each column holds its own 200 MB of weights), and prints whole GB/s,
  which hides several percent there.

By default the route reaches this kernel in routed-expert Q6_K models on the RX
7900 XTX, RX 9060 XT and Raphael (`mmv_mw.moe_float` is on).

A dense Q6_K model runs another decode GEMV, not this kernel. With one,
`infr bench -p 0` reaches it with `INFR_TUNE=mmv_mw.decode_int8@q6_k=false` on
the RX 7900 XTX, RX 9060 XT and Raphael; with
`mmv_mw.decode_int8@q6_k=false,gemv.kq_warp=false,gemv.kq_fma=false` on the
MX550 and Xe1; with `gemv.kq_fma=false` on the RX 580. The kernel-level A/B is
`decode_gemv_bw`'s SG columns (`crates/infr-vulkan/tests/decode_gemv_bw.rs`),
which dispatch the kernel by name whatever the routing.

For the machine-code comparison, the old builds are those of `4a7b1800`, `N` the
rows (2, 4, 8). The new stems are `native_q6k_sg` and `native_q6k_sg_res`; every
pipeline takes 3 buffers (4 with the residual) and a 24-byte push block.

| Device path                   | Old stem                   | Old shape                   | New `sg` |
| ----------------------------- | -------------------------- | --------------------------- | -------- |
| Width 32                      | `native_q6k_sgN[_res]`     | `Pinned(32)`                | 32       |
| Intel, whose default is 16    | the same with `_sg16` last | `Pinned(16)`                | 16       |
| Wave64 path (`wave64 = true`) | the width 32 stem          | `Pinned(32)`, `wave64=true` | 64       |

### B-HWDET-NO-ARCH-BUCKET — values can now be tuned per architecture; a per-kernel subgroup width only for converted kernels (2026-11-17)

**Tag:** vulkan · detection · tuning · **Blocked on:** plan 10's S6 onwards for
per-kernel pins; measurements for everything else

The architecture bucket (`caps::DeviceArch`, see B-HWDET-VENDOR-RULES) now has a
second consumer: the tuning table (`crates/infr-vulkan/src/tuning/`, plan 10
S1). A row can match `vendor`, `arch`, `driver`, `integrated`, the subgroup
range, a compute-unit range or PCI ids, and set any HOST or VARIANT parameter
for that class — split counts, size bands, rows per workgroup, which build runs.
`infr tune list` names every parameter; `infr tune show` prints which value a
device runs with and why. What a bucket was meant to buy is therefore
representable for those values. Still absent:

- **A per-kernel subgroup width.** Only the dense subgroup GEMV has a width of
  its own (`gemv_sg.width`, on the spec-constant mechanism); the curated decode
  family shares `device.sg_pref`, and every other subgroup kernel pins 32,
  `MLA_SG_WIDTH` (reported as `mla.sg_width`, fixed) or the driver's choice.
  Each conversion adds its width, which is the per-architecture table upstream
  has (`gpu_pipeline_configs`). Queued: plan 10, "Every subgroup width".
- **One threshold not yet migrated:** `MMV_MIN_ELEMS` in `adapter/choose.rs` (48
  Mi weight elements, the size gate of the m>=3 small-m prefill mrow path, below
  which the int8 GEMV's extra `quant_q8` dispatch costs more than the kernel
  saves), still a constant with no tuning parameter. It becomes one when a
  measurement on some device wants a different value. The other thresholds this
  entry listed are parameters now (`7e755dd1`): `mmv_mw.min_elems`,
  `gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m` / `bm16_max_m` (the dense
  small-tile bands), `gemm.dp4a_kq_min_rows` and `split_k.max_splits`.
- **Wave64-only hardware runs through an emulation, not a per-op table**: a
  device that cannot pin 32 but can pin 64 (AMD GCN) takes the wave64 path,
  which is decided from the subgroup range (`caps::subgroup_mode`), not from the
  bucket. See B-WAVE64-GCN-UNVERIFIED for what is and is not verified.

### B-NVSHAPE-COOPMAT2 — `VK_NV_cooperative_matrix2` is gated and has kernels; no device here reaches them (2026-08-11)

**Tag:** vulkan · nvidia · **Blocked on:** NVIDIA hardware; nothing else

Beside the capability gate described below and the kernels it gates
(`attn_flash_cm2` behind `attn_flash.coopmat2`, and the `_cm2` builds of the FP8
GEMM, `native_gemm_f8cm_cm2_q8_0`), there is `examples/coopmat2_test.rs`, a
standalone probe with its own instance and device. The probe is unusually well
prepared: its header records the `coopMatPerElementNV` signature (a `void` with
an `out` result, not a value-returning call), confirms via `spirv-dis` that it
lowers to `OpCooperativeMatrixPerElementOpNV` with no shared memory and no
`OpControlBarrier`, and it benches two epilogue strategies (single-tile and a
full 512×2048×2048 int8 GEMM) to answer whether per-element access removes the
int8 "rescale tax". **It has never been run** — RADV does not expose the
extension and there is no NVIDIA part here. So the question it was built to
answer is still open.

The direct motivation was the int8-coopmat fragment-layout question (formerly
B-HWDET-I8CM-FRAGLAYOUT, closed by `95fa3ce`, which verifies the empirically
derived mapping with an init-time probe rather than trusting it): coopmat2's
per-element callback addresses `(row, col)` **portably**, which would retire
that probe and the empirically derived fragment mapping entirely on hardware
that has it.

**The GATE now exists** (`caps::check_coopmat2_support` over `Coopmat2Probe`,
probed by `probe_coopmat2` in `probes.rs` and reported as `cm2:` in the device
banner). It is a transcription of llama.cpp's — all seven coopmat2 feature bits
plus `bufferDeviceAddress`, then fp16 A/B with fp16 AND fp32 accumulators at
BOTH 128- and 256-invocation workgroup sizes, then `maxDimension >= 512` — and
it fails closed on anything it cannot establish.

What has actually been exercised here: the refusal path on lavapipe, which
**does** advertise `VK_NV_cooperative_matrix2` on this box (device `Vulkan2`)
and is refused because `cooperativeMatrixWorkgroupScope` is clear — i.e. the
case that proves an extension-string check would have been wrong. No device here
has ever reached `Ok`, so the ACCEPT side of the gate rests on unit tests alone.
The optional bf16 half of upstream's gate was deliberately not copied: it only
feeds bf16 coopmat2 shaders, and there is no bf16 coopmat2 shader.

`examples/coopmat2_test.rs` deliberately does NOT go through this gate. It uses
only `coopMatPerElementNV`, not flexible dimensions / tensor addressing / block
loads, so the full gate would make it skip on hardware where its own experiment
would run.

### B-NVSHAPE-CORECOUNT — the shader-core count exists on every vendor; of the occupancy constants, only the prefill GEMM split-K uses it (2026-11-17)

**Tag:** vulkan · nvidia · intel · **Blocked on:** NVIDIA/Intel hardware to
validate; a RADV re-measure of the GEMM split-K window; per-site measurements
for the attention split-K constants

`caps::shader_core_count` sources the count the way llama.cpp does —
`VK_NV_shader_sm_builtins`' `shaderSMCount` on NVIDIA,
`VK_AMD_shader_core_properties2`' `activeComputeUnitCount` on AMD, and a PCI
device-id table on Intel transcribed verbatim from
`ggml_vk_intel_shader_core_count` — with the old `VK_AMD_shader_core_properties`
(v1) product kept as a fourth fallback so an AMD driver advertising only v1 does
not regress to 0. It lands in `Capabilities::compute_units` (0 = unknown) and in
the tuning table's device facts (`cu=` in `infr tune show`'s match key).

Verified on this box: both AMD devices report the same number through v2 as they
did through the v1 product (RX 7900 XTX 96, Raphael iGPU 2), so preferring v2 is
a no-op here. **The NVIDIA and Intel branches have never executed** — no such
part exists on this machine.

**Consequence nobody has watched run:** besides the split-K window (below), the
consumer is `infr_core::integrated_ubatch_rows` via
`infr_llama::seam::default_ubatch_rows`, which scales the integrated prefill
chunk from the count. An Intel iGPU in the table (0xB080, Panther Lake Xe3
LPG, 12) previously got 0 → the 128-row floor and would now get 768 rows. That
is what the scaling function means, but it is a 6x larger per-submit chunk on a
watchdog-sensitive part, unvalidated. If an Intel iGPU ever hangs in prefill,
this is the first thing to look at; `INFR_UBATCH` overrides it.

**The split-K window scales with the count on ONE driver.** The coopmat prefill
GEMM splits K when its plain tile grid is under
`max(split_k.fixed_grid, split_k.fill_per_cu · CUs)` (128, and 4 per CU) with
`split_k.scale_by_cu` on, else under the fixed 128 alone. The generic default is
off; the built-in table's `amd-proprietary-split-k` row (vendor `amd`, driver
`AMD_PROPRIETARY`) turns it on, because that is the one driver it was measured
on: an RX 7900 XTX (96 CUs) under the AMD Windows driver, where the 128-wg pp512
projections the fixed window left unsplit got faster (Qwen3-30B-A3B
`attn_output` 458 → 302 us, SmolLM3-3B `ffn_down` 1392 → 962 us). Below 32 CUs
the floor is the larger term, so the integrated GPU behaves as before.

**Unmeasured, so still on the fixed window:** RADV (the platform the README /
`docs/perf/results.md` benchmarks ran on, and where the fixed window was tuned),
AMDVLK, NVIDIA and Intel. To extend it to one of them: run
`infr bench -p 512 -n 0` on a dense model (SmolLM3-3B) and an MoE one
(Qwen3-30B-A3B) with `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`, once as is and
once with `INFR_TUNE=split_k.scale_by_cu=true`, interleaved, and compare the
`native_gemm_warp_*` rows at 128-384 workgroups; where they win, add a row for
that driver to `table.toml` with the numbers as its `source`.

The other occupancy constants are tuning parameters now but still constants, not
derived from the count:

- the flash and PV split-K policies (`attn_flash.*`, `attn_pv.*`: no split at
  1024+ workgroups, a target of 2048, at most 8). Their implied
  workgroups-per-core ratio (2048/96 ≈ 21 for attention) is a different
  per-kernel occupancy factor from the GEMM's, so each needs its own
  measurement, not the GEMM's constant; a row or `INFR_TUNE` can now try one
  without a rebuild.
- `gemm_i8cm_kq.l_fill_per_cu` (2) does scale with the count, on the one driver
  where that GEMM runs.
- the wide-tile grid floor `gemm_warp.wide_min_grid` (a fixed 128, not derived
  from the count).
- The decode attention chunk policy (`attn_split.*`, reported `fixed`) is
  **duplicated in GLSL** (`attn_live.comp` recomputes it on the GPU), so a
  device-derived target there needs a new push constant first (plan 10 S11).

### B-NVSHAPE-MMQ-PER-ARCH — upstream tunes quantized-GEMM tile shape per microarchitecture; infr has one shape (2026-08-11)

**Tag:** nvidia · perf-design · **Blocked on:** nothing to read; everything to
validate (no NVIDIA hardware)

**This is a CUDA finding, and `infr` has no CUDA backend** — it is recorded as a
design reference for how far per-shape tuning can go, not as a portable path.

llama.cpp's CUDA MMQ kernel selects its configuration from a
per-microarchitecture table:
`ggml/src/ggml-cuda/mmq-config-{pascal,ampere,blackwell,cdna,rdna2,rdna3,rdna3-5,rdna4}.cuh`.
Each entry is keyed on `(quant type, J, fallback)` and carries `nthreads`,
`occupancy`, `I`, `J`, an SRAM layout, `K_vram`, and a `stream_k` flag — the
`ggml_cuda_mmq_config` struct in `mmq.cuh`. Read directly. Two rows for the same
quant type show the spread: Ampere runs `nthreads=256, occupancy=1, I=128` with
**`stream_k = true`**, while RDNA3 runs
`nthreads=128/256, occupancy=2, I=64/128` with `stream_k = false`, and the two
enumerate different J granularities. `rows_per_warp()` also branches — 16 on AMD
MFMA/WMMA, 32 on NVIDIA when `J >= 48 && J % 16 == 0`.

Two things worth carrying over independent of CUDA:

- **Stream-K decomposition** is on for NVIDIA and off for RDNA in this table.
  `infr` does not have stream-K at all (it has split-K, which is a different
  decomposition). Whether it would win is unmeasured and unknown.
- The **tile shape is a function of the quant type and the N dimension**, not a
  constant. `infr`'s GEMM shape gates are coarse by comparison (`out_f % 256` /
  `in_f % 32` style divisibility tests choosing WIDE vs NARROW_N).

For the NVIDIA tensor-core shapes themselves: `mma.cuh` issues
`mma.sync.aligned.m16n8k16` and `m16n8k32` for `s8×s8→s32`, falling back to 2×
and 4× `m8n8k16` on Turing (`__CUDA_ARCH__ < GGML_CUDA_CC_AMPERE`); f16 uses
`m16n8k16` with a 2×/4× `m16n8k8` Turing fallback; there is a tf32 `m16n8k8` and
a Blackwell block-scaled `m16n8k64` mxf4/nvf4 path. Note `TURING_MMA_AVAILABLE`
is `!defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 750`, so **none** of this is
reachable on AMD-via-HIP; AMD goes through `AMD_MFMA_AVAILABLE` /
`AMD_WMMA_AVAILABLE` instead. All read directly.

### B-DSHW-MLA-SCALAR-TIER — DeepSeek attention has one subgroup tier now; the occupancy arm is still missing (2026-08-11, re-measured 2026-08-12)

**Tag:** deepseek · vulkan · perf · **Blocked on:** nothing

**Re-measured 2026-08-12** on the forward that adds attention to the residual
ONCE (7e778ee) — every number below is from this box today, RX 7900 XTX / RADV,
`JenniSD/DeepSeek-V2-Lite-Chat-Q4_K_M-GGUF`, oracle = `llama-bench` on
llama.cpp's **Vulkan** backend, same GGUF, `build: c629da5 (417)`. `infr` rows
are the means of three reps with the arms ALTERNATED (`INFR_NO_MLA_SG` toggled
between reps, not run in blocks):

The table is in `perf/vulkan-long-context.md`, "DeepSeek-V2-Lite MLA scalar
tier". The pre-7e778ee numbers this entry used to carry are within noise of the
"before" column, so the doubled-residual fix moved throughput by nothing — it
removed one `Op::Add` per layer against a kernel that was 90%+ of the frame.

**What shipped: `mla.comp`'s `-DMLA_SG` builds** (`mla_sg`, `mla_sg_ff`,
`mla_sg_bias`, `mla_sg_ff_bias`), selected by `kernels::mla_sg_tier` and
dispatched through `kernel_sg(.., MLA_SG_WIDTH)`. Two structural changes to the
key loop, nothing else — same dispatch shape, same bindings, same push
constants:

- **One pass, not two.** The scalar build walks the key range twice (once for
  the row max, once to exponentiate), computing every `sq · K[j]` dot twice. The
  tier carries a running max and running denominator and rescales `sv` by
  `exp(m_old − m_new)` on the keys that raise the max — the same online softmax
  `attn_flash_partial.comp` already uses.
- **`subgroupAdd` + a batch, not a 7-deep tree per key.** The scalar reduction
  is a 128-lane shared-memory tree costing 9 `barrier()`s per key per pass, 18
  per key in total. The tier scores `MLA_SG_KB` keys per barrier (a
  `subgroupAdd` each, then one ping-ponged cross-subgroup fixup), so it pays ONE
  barrier per 8 keys — and the batch's V contributions sum in a register,
  turning 8 read-modify-writes of `sv` into one.

`MLA_SG_KB` = 8 was picked by sweeping it, everything else held (3 reps each):

| `MLA_SG_KB` | 1     | 2     | 4     | 6     | 8      | 16     |
| ----------- | ----- | ----- | ----- | ----- | ------ | ------ |
| pp2048      | 839.8 | 904.9 | 936.1 | 947.8 | 852.7¹ | 834.9¹ |
| tg64 @ 2048 | 10.7  | 12.1  | 13.2  | —     | 11.8¹  | 11.6¹  |

¹ the 8/16 columns are the SHIPPED (re-reading) form; 1–6 were measured on the
held-K form below, so the two halves of that row are not directly comparable —
they are here for the shape, and the shipped column is the A/B table above.

**Still open, and now the whole remaining gap: occupancy at decode.**
`INFR_PROF_OPS` at `-d 2048` (8 tokens, `INFR_SEAM_NO_REPLAY=1`) puts
`mla_sg_ff` at **94.9%** of decode GPU time — 621.2 ms of 654.4 ms, 2.9 ms per
layer dispatch, down from 5.6 ms and 97.3% before. At prefill (`-p 2048`) it is
**86.8%**, 2.08 s of 2.40 s, 38.5 ms per dispatch, from 50.1 ms and 89.4%. So
the kernel is still the frame, and the shape that has NOT been touched is the
one the original entry named first: **one workgroup per (row, head)**, i.e.
`n_head` = 16 workgroups on a 96-CU part at decode, ~83% of the device idle.
`Op::Attention`'s split-K decomposition (`attn_partial` + `attn_combine`, chunk
policy in `infr_core::tier::adaptive_chunk`, partials pooled as
`split_pm`/`split_pl`/`split_pacc`) is the pattern to copy; `Op::Mla` has no arm
of it. Note prefill CANNOT be an occupancy story — 16384 workgroups there — so a
split-K arm buys the decode rows only.

**Measured and NOT shipped: holding the fetched K across the barrier.** V is the
leading `kv_lora_rank` columns of the same K row, so the V accumulation re-reads
columns the score loop already fetched. Holding them in registers
(`kk[MLA_SG_KB][MLA_SG_VSLOTS]`) was implemented and benched at `MLA_SG_KB` = 8;
the figures and the trade are in `perf/playbook.md`. It regressed against the
kernel it replaces on the short-prompt row, so the form that regresses nothing
shipped.

The mechanism is NOT understood, and the obvious hypothesis is RULED OUT:
`RADV_DEBUG=shaderstats` reports **96 VGPRs and 0 scratch for BOTH forms** (the
mla build is the largest compute shader in the dump — code size 18548 held vs
14692 re-reading), so occupancy per SIMD is identical and register pressure
cannot be the explanation. Trimming the provably-dead fifth held slot moved
pp512 by 3 t/s against the untrimmed held form, which also says registers are
not the lever. Whoever picks this up: the two forms differ only in the V loop,
so a selection on `rows`/`kv_len` (the way `flash_min_rows` and the `rows >= 64`
gates already work for `Op::Attention`) would take both wins — but find the
mechanism first.

**Not tried, and the next cheap idea:** `kread` issues one dword load per column
and throws half of it away — the f16 cache packs two adjacent columns per
`uint`. Giving each lane a PAIR of adjacent columns instead of a stride-128
single would halve the load instruction count outright. `key_len` is already
required to be even (`kread` addresses the row as u32 pairs), so the shape
allows it.

- **`Op::Mla` and `Op::LightningIndexer` each disqualify a graph from
  record-once decode replay — and that costs almost nothing.** The
  decode-eligibility loop in `adapter.rs` returns false on either, for stated
  reasons: MLA uses a non-standard kernel, and the indexer bakes its causal
  bound from the `pos` push constant at record time with no params-driven `_dyn`
  twin, so a replayed tape would select keys for the position it was recorded
  at. So every DeepSeek decode token does rebuild and re-record its graph — but
  `INFR_PROF_STAGES` prices that rebuild at **0.039 ms/tok of an 8.9 ms/tok**
  decode step, 0.44%, both from the same run. A separate `INFR_PROF_OPS` run
  puts GPU at 8.2 ms/tok, which INFERS (across runs, so the profiler's own
  overhead is in it) that record+submit is the only other ~0.7 ms and a replay
  tape's whole ceiling is under a tenth of the step. Do the kernel tiers first;
  this is not the DeepSeek decode problem.

### B-DSHW-PULL — the llama.cpp reference has moved past the pin the docs name (2026-08-11, updated 2026-11-12)

**Tag:** deepseek · reference · **Blocked on:** nothing

**The checkout is no longer at the pin `030ebb5`.** On 2026-11-12 the checkout
read was at `b10688-1-g57291f2` (`57291f2644af8c9df0dd8d44395881c5bdcf0ecd`),
331 commits past `030ebb5`. Those commits were NOT re-diffed against
`docs/models/deepseek.md`; re-read at `57291f2` (read, not diffed) were only
`deepseek4.cpp`'s `load_arch_tensors` shapes — which still size V4 tensors with
`n_embd_head_k()`, layer 0's and so the sliding-window head width (see
`wshape::expected_weight_shape`) — and the hyper-connection stream seed in its
graph prologue (`ggml_repeat_4d` of the token embedding across the `hc_mult`
streams, which is what infr does). The record of the earlier pull is in
`docs/models/deepseek.md`, "The 2026-08-11 reference pull, itemised".

### W2 — GGUF tensor lookup is O(n) per call (CR-N2, perf half)

Re-read 2026-11-12 and declined as it stands: each lookup scans the tensor
names, so a load costs about n² name comparisons — around 10⁶ at n ≈ 10³,
milliseconds against seconds of load. Four more `tensors().iter().find` scans in
infr-llama mean indexing `resolve` alone would not remove the cost. Worth doing
only after measuring total name-lookup time on a model with about 2000 tensors.

### B62 — what the overflow spill still leaves open (2026-11-25)

**Tag:** vram · kv · **Blocked on:** nothing

The spill itself ships (`docs/config.md`, `[kv]`;
`docs/internals/disk-streaming.md` §3.8 "Placement"; the departure from the
decided order and its reasoning are in
`docs/plan/13-caps-refusals-and-decisions.md`, "S3 — ladder order and the cache
percentage — done 2026-11-25"). Left:

- **A decision the orchestrator made, open to the owner's veto, not measured.**
  Under `kv.overflow`, when no cache format fits beside the weights but the
  weights fit without it, placement keeps the weights resident and spills the
  cache, where the decided order streams the weights first (plan 13 S3, which
  has the reasoning). No run compared the two. The measurement to take: decode
  speed of a resident-weights session with a spilled cache against the same
  model streaming its weights with the cache resident, at shallow and deep
  context (for example Qwen3-1.7B at 512 and 32768 tokens of depth), in a quiet
  window; if streaming wins at depth, the rung should choose by the window. The
  rooms to start from are the 1900 MiB (streams) and 1950 MiB (weights resident)
  rows of the window in `docs/internals/disk-streaming.md` §3.8 "Placement";
  whether one room can run both arms is unchecked.
- **The two sides read "explicit" from different places** (read in code, not
  run). Before the load it is which entry point was called:
  `SeamModel::vulkan_session_on` and the token-count arm of
  `SeamModel::vulkan_slot_ctx` go through `fit_explicit_ctx`. After it,
  `seam::reclamp_ctx_to_live_room` reads `ec.device.ctx.is_some()`. So
  `vulkan_session(N)` on a model whose config sets no `device.ctx` (tests can do
  this) is explicit before the load and auto-sized after it: the pre-load side
  keeps N (`Spill(N)` under `kv.overflow`, `Serve(N)` without it) and the
  re-clamp cuts it to the fit. That second case predates S3. A percentage
  context goes through `vulkan_session_frac` (or `vulkan_slot_ctx`'s percentage
  arm), which has no pre-load ladder, yet the re-clamp takes it as explicit
  because `device.ctx` is set. The product path (`chat::vulkan`'s
  `ensure_session`) sets `device.ctx` exactly when it calls the explicit entry
  point, so it is consistent there. The pure ladder tests pass the same flag to
  both sides, so they cannot see this.
- **The ladder covers single-slot, auto-sized sessions only** (read in code, not
  run). `vulkan_slot_ctx` with more than one slot, or with a percentage, divides
  the fit by the slot count and floors it at `MIN_SESSION_CTX` without
  `post_load_ctx`: no refusal, and `kv.overflow` is not read before the load, so
  a slot opens at the minimum whether or not it fits. An explicit token count
  with N slots does go through the ladder (`fit_explicit_ctx` with `n_slots`),
  and under `kv.overflow` the forks spill past the one reserve the backend holds
  (`overflow_spills_a_second_slot_past_the_reserve`, RX 7900 XTX).
- **Some refusals come at the first generation, not at session open.** The
  streaming-floor refusal is before any weight is uploaded (dense placement runs
  first; `overflow_refuses_what_cannot_stream_before_the_load` checks the room
  did not move), but the session object opened, so `infr serve` reports it at
  its warmup or first request. Moving it to the open needs the streaming floor
  priced before the load: the binder's pool grouping (`vulkan_moe_binder`'s
  `pools`, `stream_floor`) factored into a function the fit before the load can
  call. The re-clamp's two spill checks (the measured room under the spill
  reserve; the spilled part past what the host may give it beside the weights'
  host tier) come after the weight upload and before any KV buffer: they catch
  what the pricing before the load cannot see, first-fit tails past
  `weight_arena_floor` and the driver's own memory, so they cannot move earlier
  without pricing those.
- **The host check before the load counts no host tier.** Placement sizes one
  only for streamed weights, after the fit; it and the re-clamp check the spill
  again with the tier counted (`host_tier_bytes`). The tier is sized with half
  of what is free left alone and does not know about the spill, so a streamed
  spill can be refused where a smaller tier would have let it run; sizing the
  tier net of the spilled part would fix that.
- **The streamed spill's window is narrow.** Measured in
  `docs/internals/disk-streaming.md` §3.8 "Placement" (Qwen3-1.7B, RX 7900 XTX).
  The reserve's layer-major term is priced at the whole window, which a short
  prompt never uses (`layer_major_act_bytes` through `stream_layer_major_bytes`,
  read by `kv_spill_reserve_terms` and so by `spill_split_held`). That is
  deliberate in the code: the buffers are allocated mid-prefill, so an
  under-reserve is a VRAM-guard refusal on a long prompt. A smaller price would
  widen the window and expose that refusal; nobody has decided that trade.
- **Forks after startup are not host-checked.** `ParallelSeam::init_slots`
  checks the forks it makes at boot (`refuse_unhostable_forks`); a fork
  `SlotPool::pick` makes on demand is not, and a host allocation it cannot get
  fails the fork, which `pick` already degrades to recycling a slot. The check
  also counts the diagnostic cap (`kv.overflow_vram_mib`) from the first fork,
  where the allocation counts what the first slot placed too.
- **The fork check over-counts a touched host tier.** After the warmup
  generation part of the weights' host tier is touched and visible to the host
  probe, and `host_tier_bytes` still counts all of it (doc of
  `PlacementPins::host_tier_bytes`). Conservative; traced in code, not run.
- **The spill at the minimum keeps the session's own format.**
  `seam::post_load_ctx` never lowers the KV format (only a user-set
  `INFR_KV_TYPE_K/V` or `kv.type_k` / `kv.type_v` makes it q8_0), so an
  auto-sized window below the minimum spills f16, and more of it goes to system
  RAM than a q8_0 cache would send. Measured 2026-11-25, Qwen3-0.6B at 1188 MiB
  of room on the RX 7900 XTX: 31 MB of the f16 minimum in VRAM, 86 MB in system
  RAM. Worth deciding whether that minimum should be q8_0.
- **Multi-device sessions and MoE.** The multi-device wrappers (`tp`, `ep`,
  `pipeline`) return `None` from `Backend::memory` (no spill reserve, no room),
  so under `kv.overflow` their KV still fills each device to the guard. MoE
  placement prices the whole cache in VRAM (`moe_expert_budget`) and has no
  spill rung; the runner's reserve still applies to an MoE session's cache. Not
  run on either.
- **Not measured:** decode or prefill speed with a spilled cache (no hot path
  changed: the KV read seam was always by device address; a spilled run reads
  the spilled layers over PCIe), and the integrated GPU's behaviour under a real
  (not `INFR_MAX_VRAM`) memory shortage.

### B-HUB-FANOUT-TEST-DEADLINE — a download test fails on a machine under heavy load (2026-12-22)

**Tag:** hub · test

`pull::tests::the_last_file_of_a_set_takes_the_whole_budget` failed once on
mxaddict-pc after 20.2 s, at a 1-minute load above 30; its waits are bounded by
`testhttp::GATE_DEADLINE` (20 s of wall clock). The panic message was not kept,
so which wait ran out is not known. The next full run passed, and so did 30
repeats alone. Likely fix: bound its waits by the download standing still, as
`a_slow_first_file_still_hands_over_its_connections` does.

### B-GPU-TEST-LIMITED-STALE-READING — a GPU pool test can derive its VRAM limit from a lagging budget reading (2026-12-16)

`pool::gpu_tests`' `limited_with` can derive its `INFR_MAX_VRAM` from a budget
reading that still lags an earlier test's frees on RADV. It happened once, in a
full `infr-vulkan --lib` run on the RX 9060 XT (linux-9060xt, on the S4c branch,
landed as `fe3667cf`): the guard read 5703282688 B of room under a limit meant
for about 1 GiB, and `a_guard_refusal_drains_the_cache_and_then_succeeds` failed
at its first filler, on `maxStorageBufferRange`. That line predates S4c. It did
not reproduce in five later runs. Fix idea: settle the reading before deriving
the limit.

### B-NVIDIA-BAR-ROOM-OVERSTATED — on the MX550 a freed device-local block raises the guard's room about three times its size (2026-12-16)

**Tag:** vulkan · memory · nvidia

office-infr, diagnosing plan 36 S4b's MX550 spill regression: freeing one 4 MiB
empty device-local block moved heap 0's usage by -4 MiB and heap 2's (the 246
MiB `DEVICE_LOCAL | HOST_VISIBLE` BAR heap) usage by -4 MiB and budget by +4
MiB. The guard sums the device-local heaps, so its room rose by about 12 MiB.
The fix in `15b45dfe` makes the KV pricing and the placement read the same
figure after the release, so they agree, but both still read that sum, and
`DeviceMemory::alloc_room` overstates the room on this driver by the BAR heap's
movement. Not measured beyond that one case. To act on it: decide whether the
guard should count the BAR heap's budget at all on NVIDIA. The same small BAR
heap contention also caused the retired `pool::differential_tests` to fall back
on the second allocator, and linux-9060xt saw it end S4b's settle wait early on
the MX550 (harmless there).

### B-RDNA4-ROUTE-TESTS-IGNORE-DEVICE-ROWS — four infr-vulkan GPU tests fail on the RX 9060 XT under RADV because its rows turn their path off (2026-12-15, updated 2026-12-22)

Found by linux-9060xt while checking plan 36 S5 (`c269159f`); they fail the same
on the S2 build `97b4fcd5`, so they are not heapr's. Run with
`cargo nextest run -p infr-vulkan --release --locked --lib --run-ignored only --test-threads 1`
on `Vulkan0` (RADV GFX1200, Mesa 26.3.1):

- `adapter::tests::moe::moe_decode_float_switch`: "switch off took no int8 GEMV
  at one of the decode sites".
- `kernel_precision::exl3::measure_exl3_prefill_coopmat` and
  `kernel_precision::float_gemm_coopmat_matches_its_emulation`: "dispatched
  `native_gemm_fma_f16`, expected `native_gemm_f16`".
- `recorder::exl3_tests::tests::exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`:
  `["native_gemm_fma_f16"]`.

Each asserts a dispatched kernel that the RADV RDNA4 tuning rows route away from
(the float coopmat off, the float Q4_K decode). Not checked against the rows by
name. `moe_decode_float_switch` is not RDNA4's alone: office-infr saw it fail
the same way on the Xe1 (ANV) and the MX550 (NVIDIA 620.85.02), on `a7eba6d7`,
`97b4fcd5` and, on the MX550, `dfcfbf9d` before heapr ("switch off took no int8
GEMV at one of the decode sites: [moe_accumulate, moe_topk,
native_gemv_kq_warp_q4k, native_gemv_kq_warp_q4k_res, native_idm_q4k,
native_q8_0, silu_mul]"), so its premise may be wrong on more than one device
class.

**Fix landed (2026-12-17, awaiting RDNA3/RDNA4 confirmation to close):**

- `adapter::tests::moe::moe_decode_float_switch` pins `gemv.kq_warp=false`,
  `gemv.kq_fma=false`, and `mmv_mw.decode_int8` (`!off_everywhere`) via
  `moe_decode_float_switch_config` (unit-tested on `intel-rplu-igpu-anv`,
  `mx550-nvidia`, `rx9060xt-radv`, and `rx7900xtx-radv`). Passed on both Intel
  Xe1 ANV (`Vulkan0`) and NVIDIA MX550 (`Vulkan1`).
- `linear_run_config` (`kernel_precision/runner.rs`) pins
  `gemm.float_coopmat=true` (and `gemm.coopmat_fresh_acc=false` when not set in
  the environment, before `op.tune` so `FRESH_ACC` still overrides it) whenever
  `!op.no_coopmat`, covering `float_gemm_coopmat_matches_its_emulation`,
  `exl3::measure_exl3_prefill_coopmat`, `measure_reduction_orders`, and
  `a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit`
  (unit-tested on `rx7900xtx-radv`, `rx9060xt-radv`, and `rx9060xt-amdwin`).
- `recorder::exl3_tests::tests::exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`
  pins `gemm.float_coopmat=true` across all three arms (unit-tested on the
  RDNA3/RDNA4 fixtures) and accepts the `_fa` twins (`native_gemm_f16_fa`,
  `native_gemm_warp_f16_sk_fa`) enabled by `radv-rdna4-coopmat-fresh-acc`.
- **Left to close:** run all four tests on the RX 9060 XT under RADV and delete
  this entry once green there. All four pass on the RX 9060 XT under AMD Windows
  (`3bdc1019`) and on the RX 7900 XTX under RADV (`e154a719`).

### B-HEAPR-S5-UNRUN — the UMA spill branch is untested on AMD Windows Raphael, and one spill test flaked once (2026-12-15, updated 2026-12-22)

**Tag:** vulkan · memory · test · related: plan 36 S5

- No test exercises `make_buf_ex_once`'s UMA spill branch on the Raphael iGPU
  under the AMD Windows driver: it was taken 0 times across plan 36 S5's runs
  there (`docs/plan/36-heapr.md`, S5).
- `overflow_spills_the_minimum_when_nothing_fits` failed once on the XTX with S5
  ("1036 MiB of room: the backend placed 67108864 bytes in device memory, the
  split priced 33554432"), in the first of two full `max_vram_tests` runs; it
  passed in the second, in three runs alone and on Raphael. It passed on both
  builds of S2's acceptance runs. S5 changes no input of `kv_stays_in_vram` that
  was read (the host KV is in host memory, admitted unasked, as before), so this
  is taken as a flake of the live-budget placement, not checked further.

### B63 — deep-context performance: the model matrix is only partly measured (2026-08-12)

**Tag:** perf · coverage-gap · **Blocked on:** nothing

User, 2026-08-12: _"benchmark deep context for some models and optimize deep
context, i.e. 35k context prefill + tg512 at depth 35k, so we can see which
parts of infr are slow at those deeper context … I want to be able to run Qwen
3.6 27b locally with larger context for agentic workflow"_, then: _"We should
probably have the same perf sweep for all our supported models."_

**What exists now (this entry once said nothing had been measured at depth):**
`docs/perf/vulkan-long-context.md` is step 1 of B-LONG-CONTEXT-PRIORITY: pp512
and tg64 at depth up to d32768 against llama.cpp on the same GGUF, with a per-op
profile at depth, for Qwen3-1.7B, Qwen3-8B, gemma-3-4b-it and ERNIE-4.5-21B-A3B
on the RX 9060 XT (and Qwen3-1.7B on the Raphael iGPU). The per-device sweeps
under `docs/perf/devices/` carry the 16384 and 32768 columns
(`docs/perf/results.md`).

**What is left:** the request's own shape, `pp35000` plus `tg512 @ depth 35000`
with an `INFR_PROF_OPS` profile at that depth (the profile is the deliverable:
the question is WHICH parts degrade), for each family in README's
supported-model table (that table is the authority; one size per family that
fits 24 GiB, the quant named). Not re-audited when this entry was trimmed: which
of those families beyond the four above already have a depth profile in
`docs/perf/`. Two cells are worth more than the rest:

- **SWA models (`gemma3`, and anything with a sliding window) should be FLAT in
  depth by construction**; if not, that is a BUG, not a perf item. (The gemma
  decode attention's SWA layers were measured flat, 18.4 us from d4096 to
  d32768, in `perf/vulkan-long-context.md`, "Why the `attn_decode` gains are
  model-shaped (`backlog.md` B7)"; the whole-model curve was not.)
- **`qwen35` / `qwen35moe` are hybrid**: DeltaNet layers are linear in sequence
  length, the attention layers are not, so their depth curve should bend
  differently from every dense model, and this is the family the user's
  Qwen3.6-27B target rides.

Methodology: benches run ONE AT A TIME, arms alternate across reps, and the
spread is reported rather than just the mean.

### B75 — Windows-specific leftovers from the 2026-09-23 review (2026-09-23)

**Tag:** Windows review · **Blocked on:** nothing; each is small and none is on
a hot path

- **The iGPU's first submit cap costs ~5% decode on small models.** The Ryzen
  iGPU figures are in `perf/devices/raphael-amdwin-ddr5-6000-64gb.md` (the
  integrated default is `initial_submit_dispatch_cap`, 128 dispatches per
  submit); prefill is unchanged. Left alone: the cap guards a large model's
  first forward against TDR before the adaptive splitter has measured anything,
  and the splitter only ever ratchets down. A per-model starting cap would need
  the same watchdog evidence the current one was set from (see
  [backends/igpu.md](backends/igpu.md)).
- **Whether CI ever shows the `link_blob` hard-link arm.** `windows-smoke`
  restores `~/.cache/huggingface` from the Actions cache, so the arm runs there
  only on a cache miss; no CI log has been read for the `warn!` that `infr-hub`
  logs for it. Not checked.
- **No read-ahead hint at model load.** `infr-gguf`'s `WillNeed` advice is
  `cfg(unix)`; the Windows equivalent is `PrefetchVirtualMemory`. Not measured
  whether load time on Windows suffers for it.
- **Remaining iGPU benchmark exclusions.** `bandwidth_probe` needs a separate
  small-workload/upload-cache design; `interconnect_probe` remains blocked by
  B69. Do not run these unchanged on a small Windows iGPU. The selected bounded
  command is in [setup.md](setup.md#bounded-igpu-benchmarks-2026-10-09).
- **Benchmark hardware coverage remains limited.** The bounded Windows run did
  not exercise discrete profiles, direct cooperative-matrix kernels,
  shared-memory-ineligible K-tile/DeltaNet variants, Linux GPUs or other
  vendors. One cold expert-GEMM sample exceeded the completed-batch budget and
  stopped without measured throughput; full timing coverage is not claimed.
- **Default-parallel local nextest exceeds available Windows commit capacity.**
  Validation hit allocation failures and `os error 1455` (paging file too
  small). The whole workspace passed with `--test-threads=1`; no assertions or
  system memory settings were changed. Revisit parallel resource scheduling
  separately.

### B76 — the physical-core thread default is Windows-only until Linux is measured (2026-09-23)

**Tag:** Windows optimisation · **Blocked on:** a Linux measurement

With no `-t`, infr now publishes one thread per physical core on Windows
(`infr_plat::cpu::physical_cores`, used by `default_thread_count` in
`infr-cli`), because the CPU backend's spin pool with a worker on both
hyperthreads of every core decoded Qwen3-0.6B at ~65 tok/s against ~127 on the
same Ryzen 9 9950X3D with one per core; prefill improved too, and a GPU run's
end-to-end time did not change. Linux keeps rayon's logical-count default
because nobody has measured it there — the contention mechanism is not
Windows-specific, so it probably applies, but that is a guess.

To close: run `infr bench --dev cpu -p 0 -n 64 -r 5` with `-t` at the physical
and logical counts on Linux. If physical wins, give `physical_cores` a Linux arm
(count unique `core_id`s per `physical_package_id` under
`/sys/devices/system/cpu`, restricted to the process's affinity mask) rather
than widening the Windows one. macOS would need the same measurement and
`sysctl hw.physicalcpu`.

### B77 — what the 2026-09-23 Windows session did not verify (2026-09-23)

**Tag:** Windows session residual · **Blocked on:** hardware or a way to trigger
it; nothing here is known broken

Coverage gaps, stated plainly:

- **The console close / logoff / shutdown path of the Windows Ctrl-C handler.**
  Ctrl-C was verified end to end (a real `CTRL_C_EVENT` sent to an idle
  `infr run`, a generating `infr run` and an `infr serve`: each exited 130 after
  draining). `CTRL_CLOSE_EVENT` cannot be generated programmatically, so the
  branch that parks the handler thread until `main` drains is covered only by
  the unit test's event-to-signal mapping. Closing a console window during a
  long generation, and checking the process exits 143, is the missing check.
- **The f16 rounding probe off AMD's Windows driver.**
  `VulkanBackend::arm_f16_rounding` armed on the RDNA2 iGPU and stayed off on
  the RDNA3 7900 XTX under Windows. On Linux RADV it stays off on the RDNA2 iGPU
  (no arm line in an `infr run --dev vulkan1`, run 2026-11-12), matching the
  function's doc. NVIDIA and Intel were not run, so which of those default to
  truncation is unknown — hardware this project does not have. The probe decides
  for itself, so a wrong guess costs nothing, but no patched module has ever
  been compiled by a non-AMD driver.
- **Broader Q4_K performance and portability coverage.** The packed-word
  `native_gemm_mmq_q4_k.comp` optimization has only been measured on cached
  Qwen3-0.6B Q4_K_M with the Windows AMD RDNA2 iGPU. Other small models,
  drivers/vendors and Linux GPU execution remain unverified. The entire ignored
  GPU suite was deliberately not run because its dGPU-sized probes can exceed
  the iGPU watchdog; selected parity suites do not cover every tile variant.
  Decode results were mixed, so no decode improvement is established. See
  [the device page](perf/devices/raphael-amdwin-ddr5-6000-64gb.md#packed-q4_k-follow-up-2026-10-08)
  for measurements.
- **Windows memory-budget scope.** `mem::windows_job::probe` queries the
  immediate job; tighter ancestor jobs remain unaccounted for. Nested-job
  budgeting needs a separate design and regression test. Whether host budgeting
  should also clamp `ullAvailPhys` by `ullAvailPageFile` remains unverified.
  Application Verifier required elevation and did not run; native job tests
  passed under AddressSanitizer instead, which does not validate every Win32
  handle/API contract.
- **Emoji through console input.** Typed input round-tripped `café`; an emoji
  came back as `�` in the screen scrape, but conhost's screen buffer cannot draw
  astral characters either, so whether the bytes the model received were right
  was not established.

### B70 — no MoE model above 256 experts has ever been run (2026-09-03)

**Tag:** Vulkan MoE coverage · **Blocked on:** nothing; a gap, stated so the B67
fix is not mistaken for more than it is

B67's out-of-bounds `ssel_adj` write is fixed and the ceiling is now enforced
(`MOE_TOPK_MAX_EXPERTS` in `infr-vulkan/src/recorder.rs`, refused loudly; the
shader sizes the array from its own scan headroom, and
`moe_topk_shader_ceiling_matches_host` fails if the two ever drift). What that
does NOT establish is that a >256-expert model routes CORRECTLY: the OOB was
read off the code and never observed, and no such model has been run here or
anywhere in this tree. The two Qwen3.8 MoE models (512 experts — see
[plan/33-qwen38-support.md](plan/33-qwen38-support.md)) are the first that would
exercise it, and neither has been pulled.

So the guard is verified and the fix is not. The check to run when one of those
models is available is expert-routing parity against the CPU router, which is
`Vec`-based and was never affected.

### B68 — the Metal backend is gated on the host OS, not on itself (2026-09-02)

**Tag:** infr-plat residual · **Blocked on:** a decision between the two options
below

`docs/internals/infr-plat.md` called this Problem B and deliberately scoped it
out: it is a feature-gating question, not a platform-plumbing one, and moving
the gates into a crate would relocate them rather than remove them. The platform
seam has landed without touching it, so the analysis is recorded here.

The `#[cfg(target_os = "macos")]` sites — most of the remaining ones in the tree
— do not mean "spell this differently here". They mean "the Metal backend exists
here": conditional re-exports in `infr-llama/src/chat/mod.rs`, a
`metal_chat_model` constructor, and errors like `chat/cpu.rs`'s _"the Metal
backend is only available on macOS"_. The consequence is that on a Mac the
"Metal unavailable" path cannot be compiled at all, and everywhere else the
"available" path cannot — each arm is built by exactly one runner and neither by
both.

Two facts settle the design, both verified by experiment rather than recalled:

1. **A build script cannot set a Cargo feature.** Feature resolution finishes
   before any build script runs, so `cargo:rustc-cfg=metal` injects
   `--cfg metal` and never `--cfg feature="metal"`. The two predicates are
   disconnected.
2. **Cargo CAN enable a dependency's feature per target**, via
   `[target.'cfg(..)'.dependencies] dep = { features = [..] }`. What it cannot
   do is let a crate enable its OWN feature per target — which is what consumer
   code would need to keep today's "on by default on macOS" behaviour.

So:

- **Option A — one build-script `cfg(metal)`, used uniformly.** No Cargo
  feature. Every crate gating on Metal emits `cfg(metal)` from its `build.rs`
  when `CARGO_CFG_TARGET_OS == "macos"` unless an opt-out env var is set. This
  matches the precedent `infr-core`, `infr-cpu` and `infr-gguf` had, with
  byte-identical build scripts of that shape for the old `INFR_PROFILE` →
  `cfg(infr_profile)` input (replaced by the `profile` cargo feature). Cost is
  two new `build.rs` files.
- **Option B — a real Cargo feature end-to-end.** Discoverable via `--features`,
  no build script, but consumer code still cannot key on its own feature per
  target, so only `infr-metal` itself becomes feature-gated and about 55 gates
  stay exactly as they are. It does not solve the problem.

Either way, guard the confusing failure: today selecting Metal off macOS fails
cleanly at runtime with a sentence, and if a feature can be forced on for a
non-Apple target the build instead dies inside unresolved `metal`/`objc`
imports. What this buys is that both arms become compilable on macOS; what it
does not buy is cross-building Metal from Linux, since `metal`/`objc` link the
Objective-C runtime.

### B69 — cross-process Vulkan sharing is POSIX-fd-only, with a stub on Windows (2026-09-02)

**Tag:** infr-plat residual · **Blocked on:** nothing but the work itself

`infr-vulkan`'s `p2p.rs` and `tp_sem.rs` export device memory and semaphores
between processes by duplicating POSIX file descriptors — `vkGetMemoryFdKHR`,
`libc::dup`. It looks like it has a Windows arm and does not: `p2p.rs` declares
`#[cfg(target_os = "windows")] type RawFd = std::os::raw::c_int`, which exists
only to keep `P2pExport`'s field type-checking. There is no `HANDLE` and no
`VK_KHR_external_memory_win32` anywhere in the tree, so every call site is
POSIX-only and the multi-GPU sharing path does not work on Windows.

This is why `infr-vulkan` is the one crate allow-listed to depend on `libc` in
`infr-plat`'s `platform_seam` test. Hoisting the stub into the seam would
launder it into an abstraction; implementing `external_memory_win32` is feature
work, not a move. Either do that, or delete the Windows alias in favour of a
refusal that says so.

### B78 — release channels still open (2026-10-27)

**Tag:** delivery

`ci.yml` packages `infr` for x86_64/aarch64 Linux (zigbuild, glibc 2.28), x86_64
Windows and both macOS arches in the `dist` matrix on every `main` push. On a
`v*` tag, `publish-github-release` attaches the archives, `SHA256SUMS` and a
completions plus man page tarball, and then `publish-crates`, `aur-bin`,
`brew-tap` and `scoop-bucket` publish through `kryptic-sh/actions` (decided
2026-10-29: crates.io, AUR, Homebrew and Scoop). Their secrets are kryptic-sh
organisation secrets visible to every repo. The shipped binaries are built with
`CARGO_PROFILE_RELEASE_STRIP=debuginfo`, so profiling a release build with line
attribution means building it locally. What is NOT done:

- **Verified on `v0.2.0` (2026-10-29), the first tag to run the publish jobs:**
  all 14 crates are on crates.io at 0.2.0, `infr-bin` 0.2.0-1 is on the AUR, and
  the tap's `Formula/infr.rb` and the bucket's `bucket/infr.json` carry 0.2.0,
  each with the checksums in the release's `SHA256SUMS`. Not checked: an actual
  `brew install`, `yay -S infr-bin`, `scoop install infr` or
  `cargo install infr-cli` on a clean machine.
- **`cargo install infr-cli` needs `glslc`**, like any source build:
  `infr-vulkan`'s build script compiles the shaders and has no prebuilt SPIR-V
  fallback.
- **The tap and bucket READMEs** (`kryptic-sh/homebrew-tap`,
  `kryptic-sh/scoop-bucket`) don't list infr; they were already behind on hrdr
  and the others.
- **`.deb` / `.rpm` and Alpine.** hrdr builds them with `cargo-deb` /
  `cargo-generate-rpm` and an `APKBUILD`; infr has no `[package.metadata.deb]`
  or `generate-rpm` section in `crates/infr-cli/Cargo.toml`, and Alpine is musl
  (see the next point).
- **No musl targets, by design:** ash loads `libvulkan` with `dlopen`, which a
  static musl binary cannot do.
- **Not verified:** that the glibc-2.28 Linux binary actually starts on an old
  distro. The smoke step runs `--version` on ubuntu-26.04 only, and aarch64
  Linux is never executed at all (it is cross-built).

### B-MAN-COMPLETIONS-CHANNELS — the man page has no subcommand flags, and three package formats are missing (2026-12-22)

**Tag:** delivery

**Goal (owner, relayed by the dotfiles session, 2026-12-22):** every kryptic-sh
CLI generates a man page and shell completions, and every package format that
supports them installs them.

`infr` is the only binary. `infr --completions` covers bash, zsh, fish,
PowerShell, elvish and nushell; `infr --man` prints one page. As published for
v0.9.1, the AUR package installs the bash, zsh and fish completions and the
page, the Homebrew formula generates the same, and the release carries a
completions plus man page tarball. What is open:

- **The man page is incomplete.** `infr --man` renders `clap_mangen::Man` on the
  root command only, so v0.9.1's `infr.1` lists `infr-run(1)`, `infr-serve(1)`
  and the rest without their flags, and those pages do not exist. The comment
  above it in `crates/infr-cli/src/main.rs` ("The man page includes every
  subcommand and flag") is wrong. Decided (owner, relayed by the dotfiles
  session, 2026-12-22): one page per subcommand. Add `--man-dir <DIR>`, which
  writes `infr.1` and `infr-<sub>[-<sub>].1` for every visible subcommand
  through `clap_mangen::generate_to`; `--man` keeps printing the root page.
  Tests: a subcommand's flag (`--max-new`) is in `infr-run.1`, and every page
  `infr.1` refers to exists. windows-9060xt has this slice.
- **Install every page**, once `--man-dir` exists. `kryptic-sh/actions` v0.9.0
  (`501f4ba05ab261fc2d767cca3dc1a9d11c2c7a79`) does it: `man = "dir"` in
  `[package.metadata.kryptic]` runs `infr --man-dir <DIR>` and installs every
  page, and empty output fails the package build. v0.8.x refuses that value, so
  every `kryptic-sh/actions` pin (`ci.yml`, `cron.yml`, `metal.yml`) moves in
  the same commit as the metadata, or before. Then have `publish-github-release`
  put the whole directory in the completions plus man page tarball.
- **Watch for,** from the repos that did this first (`kryptic-sh/krypt`
  `d353f8d`, `kryptic-sh/gatr` `219db6b`): act on the flags before config, logs
  or the GPU; `clap_complete` lists hidden subcommands where `clap_mangen` does
  not, so filter them; an ASCII banner in `long_about` garbles the page; assert
  that no two subcommands share a page name.
- **`.deb` and `.rpm` do not exist** (B78). When they are added, their `assets`
  include the completions and the man pages.
- **Alpine does not exist,** and is blocked by B78's musl point.

### B80 — what `/status` and `/metrics` do not report yet (2026-10-29)

**Tag:** serve · **Blocked on:** nothing; scoped out of the first slice

The two routes (`crates/infr-server/src/status.rs`, `metrics.rs`) shipped with
these gaps:

- **Only `ParallelGenerator` reports a device.** `SeamGenerator` (CPU, Metal,
  diffusion-gemma, and anything else served through `build_chat_model`) reports
  its backend label and `null` device, context and memory, because that
  information sits behind the `ChatModel` mutex a generation holds and
  `ChatModel` has no accessor for it. Fixing it means capturing the figures at
  construction (context, device name) and adding a lock-free memory query: host
  RAM through `infr_plat::mem::available()` for CPU, the Metal working-set
  budget for Metal.
- **No latency histograms.** vLLM and TGI export time-to-first-token and
  end-to-end latency histograms; `/metrics` has only the prefill and decode
  second totals, which give mean rates but no tail. `ReqRecord` already carries
  `prefill` and `total`, so a fixed-bucket histogram is a matter of atomics per
  bucket.
- **Counters are server-wide, not per model.** `ServeStats` is shared by every
  hosted model, so under `infr multi` the token and request counters cannot be
  split by model; only the slot, context and memory gauges carry a `model`
  label.
- **Prompt tokens mean "prefilled".** `infr_prompt_tokens_total` sums
  `ChatOutcome::prompt_tokens.saturating_sub(cached_tokens)` on every backend,
  so a request that reuses a cached prefix adds only its newly prefilled suffix.
  There is no separate `/metrics` counter yet for total or cached prompt tokens
  (both are already present on `ChatOutcome`).
- **A failed request's partial tokens are not counted** in the lifetime counters
  (they have no authoritative `ChatOutcome`); the periodic log line does count
  them, live.
- **Not verified:** a real Prometheus scrape. The format was checked by the
  route tests and by reading a live `/metrics` body, not by a Prometheus or
  `promtool check metrics` run (neither is installed here).

### B-EMU-GPU-REDUCTION-ORDERS — reproduce the GPU's reduction orders in the emulated reference (2026-12-12)

**Tag:** tolerance · accuracy · plan 23 · **Blocked on:** nothing (a later
fidelity slice; the S9 per-row floor it follows has landed; owner, 2026-12-12)

Planned in `docs/plan/41-gpu-order-emulation.md`.

The emulated reference rounds what each kernel declares but sums in the CPU's
order (`attn_emu.rs`, "Not reproduced"), the int8 GEMVs' dense Linears on RADV
RDNA2, RDNA3 and RDNA4 excepted. Reproducing the GPU's orders would make the
emulation's f16 roundings land with the GPU's.

The evidence, the Xe1 float `ub32` prefill miss localised per op: recorded in
`docs/testing/gpu-tolerance.md`, "The Xe1 float `ub32` miss, localised per op".

Not checked: native `inversesqrt` in `qk_norm_rope` on its own; the split `ub32`
attention path (`attn_kv_bda`, `attn_partial_bda`, `attn_combine`) with the f64
recompute; and the XTX with coopmat off.

**Declined (owner, 2026-12-12):** pinning the GPU's order to the CPU's would
mean serializing its reductions, so the GPU's own order stays; and the bound is
not widened or refit from this row (the floor, not a wider bound, is the
answer).

Start with the f32 float GEMV family (`native_gemv`: `native_q4k`, `native_q6k`,
`native_q5_0`, `native_q8_0`, declared `F32_LINEAR`), which gemma3-1b's float
prefill runs. Nothing models it today: it has no precision case and no `Order`
class (`precision_table/table.rs`, `pending!("S5d", …)`), and the `Order` models
that exist are private, test-only floor models in `infr-vulkan`'s
`kernel_precision`, which the CPU emulation (`infr-cpu`) cannot call. The work
is: model its order (64 lanes, each taking the 32-element sub-blocks strided by
64 into one accumulator, each sub-block's 32 terms summed in order before it is
added, then a fixed 64-lane shared-memory halving tree), measure it bit for bit
on each driver the way `measure_reduction_orders` does, and move the model where
the emulation can use it. The tree is fixed by the source; only the inner loop's
association and fma contraction are the compiler's, so a per-driver variant is
needed only for those.

What would still flip after that, so it cannot reach bit parity: the GPU's `exp`
and reciprocal (the emulation's are correctly rounded), a multiply and add the
driver contracts into an fma, the attention kernels' own orders (subgroup
reductions, split-K boundaries and the combine), the decode K-quant GEMV
`native_gemv_kq_warp_*` (a `subgroupAdd` whose order follows the subgroup size),
the norms' own row sums (`rmsnorm`, the norm inside `qk_norm_rope`), RoPE's sin
and cos, and the activations' transcendental functions. The S9 per-row floor
stays the gate's answer to those.

### B-INT8-ORDER-FLOOR — the Int8 floor landed and every machine has re-judged its Int8 `kl_max` entries; Kv8 and FP8 still have none (2026-12-13)

**Tag:** tolerance · accuracy · plan 23 S9

The S9 per-row `kl_max` floor (`tolerance::order_floor`) now applies to `Int8`
as well as the float classes (`ShadowClass::takes_order_floor`), by owner
decision 2026-12-13 (reversing the 2026-12-12 "float classes only"), on the RX
7900 XTX's ERNIE-Q4 Int8 decode row (`docs/testing/gpu-tolerance.md`, "The
per-row `kl_max` floor"). The `Kv8` class (its KV codes flip on rounding
boundaries; no floor was measured on it), an `Int8` phase on a quantized KV
cache (same reason) and `FP8` (refused by the emulation today) still take none.

Recorded in `docs/testing/gpu-tolerance.md`, "The precision report" (the per-row
`kl_max` floor).

Not covered: on the RX 9060 XT (RDNA4 RADV, Linux) ERNIE-Q4's Int8 decode does
not overrun (kl_max `8.3e-4` to `1.5e-3`, floor `9e-4` to `1.1e-3`, bound
`1.0e-2` to `2.6e-2`, `lifted=0`), so the floor is exercised there only as a
no-op; the XTX (`Vulkan0`) is where it lifts a row
(`docs/testing/gpu-tolerance.md`, "The precision report", the masking case). The
Int8 phases of every Q4_K_M model measured here mix F32 and Int8 Linears on
RADV, so the planted test judges the metrics and sets the mixed failure aside.

**Kv8 and FP8:** what would settle Kv8 is a measurement of the spread on the
cells that fail today (the RDNA3 `qwen3-0.6b-kv-q8-float-decode-kl-rdna3` entry)
against what that entry needs, with a planted error still failing. If the spread
is as wide as the failure it excuses, the floor cannot separate a defect from
noise there and the answer is no floor.

### B-KNOWN-DEFECT-NUMERIC-ALL-PROMPTS — a `Numeric` known-defect entry excuses every prompt of its config (2026-12-13)

**Tag:** tolerance · accuracy · plan 23 S9

`DefectMatch::Numeric` (`tolerance::known_defects`) matches on phase, metric and
`max_measured` only; it has no prompt field. An entry written for one prompt's
failure therefore also excuses the same phase and metric on every other prompt
of that model and config, up to the same ceiling. For example, the former
`ernie-0.3b-q4-gpu-decode-kl-max-rdna3` entry (pruned by the Int8 floor) existed
for prompt 0 (`2.6301e-2`, row limit `1.6860e-2`), and its `2.80e-2` ceiling
also covered prompt 2, whose decode bound is `1.0213e-2` with `9.4324e-3`
measured. Prompt 2 could have got about 2.7 times worse than its bound without
the gate reporting it. Every `Numeric` entry has this gap, not only the ERNIE
ones.

What would close it: either a prompt list on `Numeric`, or a ceiling expressed
relative to each row's own limit instead of an absolute value. Either way, the
stale check must still fire per prompt. Found by the review of the ERNIE-Q4
RDNA3 entries; not changed there because it touches every entry.

### B-DEVICE-SCOPE-BY-DEVICE-ID — known-defect scopes are wider than the tuning rows they describe (2026-12-20)

**Tag:** tolerance · known defects · shared code

The gemma3 `-xe1` and `-mx550` known-defect entries, the qwen35 `kq_warp` decode
entries and the Qwen `gpu-ub32` prefill-tail entries
(`B-QWEN35-KQ-WARP-DECODE-MIXED`) describe tuning rows that match only the
MX550's device id and an integrated Xe1. Their `DeviceScope` can name only an
architecture bucket and a driver (`NvidiaPreTuring`, Xe1 under ANV), which is
wider. A device in the same bucket without the row (a GTX 1650, say) does not
mix, so those entries would report STALE there and fail `forced::settle`. No
machine we run is in that gap. The ERNIE prefill-tail entries
(`B-MROW-MAX-OUT-F-TAIL-MIXED`) are not in it: their cause is the shared
`mmv_mrow.max_out_f` ceiling, not a row, so the whole bucket mixes.

The work: give `DeviceScope::Targeted` a device-id and an integrated/discrete
field, matched from `RunEnv`, and narrow these entries with them. This is shared
code, so the orchestrator sequences it.

### B-INT8-ORDER-AMDWIN — no int8 order is declared under AMD's Windows driver (2026-12-23)

**Tag:** tolerance · plan 41 S6 (windows-9060xt-infr). S6 covers this driver;
what is open is extending it with the per-build and per-column work below.

The int8 GEMVs were measured under AMD Windows 26.11.2 on the RX 9060 XT (RDNA4)
and a Raphael iGPU (RDNA2); the figures are in `docs/testing/gpu-tolerance.md`,
"Measured, not declared: AMD's Windows driver on RDNA2 and RDNA4". Open:

- Declare Raphael's readings: every build matched one candidate.
  `measures_subgroup_tree` admits RADV alone and `int8_reading` picks a reading
  by architecture alone, so both need the driver beside the generation. The
  reading's `block_sum` is the adjacent tree.
- Declare RDNA4's. `Int8Reading` holds one symmetric, one with-minimum and one
  halves form per device, and here the form depends on the build: over Q2_0,
  PQ2_0, Q4_0, Q5_0 and Q8_0 the `_m16` and `_o4*` builds are fma-contracted
  while plain, `_m4` and `_m4_res` are split, and `q4k_m16` differs from the
  other Q4_K builds. So the reading has to be chosen per build, for the 29
  builds that match one candidate too, and per output column for the 15 split
  ones, which `ReduceOrder::Int8Lanes` and `Int8Arm` cannot express. Its
  `block_sum` is the adjacent tree too.
- Find the forms still unknown on RDNA4: the even outputs of `q4k_m16` and of
  the Q6_K two-output builds, and every output of the Q6_K four-output builds.
  Untried: Q6_K forms that distribute `dA` over the two halves.

Until then no order is declared under this driver, so the emulated reference
computes an Int8 Linear there as an f32 dot over the decoded activations, and
for Q4_K corrects the minimum term to the stored block sums, taken in element
order: the Int8 shadow verdicts on AMD Windows test neither the GPU's lane order
nor its block-sum order.

### B-INT8-FLOOR-GPU-SPREAD — the order floor cannot cover the int8 GEMV's own valid lane layouts (2026-12-19)

**Tag:** tolerance · gate · plan 23 S9 · **Blocked on:**
`B-EMU-GPU-REDUCTION-ORDERS`; blocks `B-PLAN23-S9-SWITCH-OVER` on RDNA2/RDNA3
RADV

Since `8bef1c62` (`mmv_mw.min_elems` 2M to 0, `mmv_mrow.min_elems` 8M to 0,
`mmv_mrow.min_m` 3 to 2), two shadow cells fail on the RX 7900 XTX and the
Raphael iGPU under RADV 26.3.1 (main `55106490`, `INFR_TOL_REFCACHE=on`):

- `ernie-0.3b-q4` `gpu` and `gpu-ub32` prompt 0 decode [Int8]: kl_max 1.8416e-2
  at pos 36 over its row limit 1.7472e-2 (XTX), 1.9320e-2 (Raphael). Gone with
  `INFR_TUNE=mmv_mw.min_elems=2097152` alone.
- `gemma3-1b` `gpu` and `gpu-ub32` prompt 0 first [Int8]: kl_max 1.3625e-2 at
  pos 1 over 1.1065e-2, kl_mean 7.0127e-3 over 6.3370e-3 (XTX; Raphael 1.4158e-2
  and 7.3347e-3). Still there with only `mmv_mw` restored, gone with all three
  restored.

A third cell, not diagnosed and not tried with the old tuning: `qwen3-0.6b`
`gpu-ub32` prompt 2 decode [Int8] on Raphael (Mesa 26.3.1, `d74f845f`,
2026-12-22) has kl_max 1.4136e-2 at pos 195 over its row limit 1.3984e-2. The
emulated offset there is 5.5935e-3. That it is the same noise is an assumption.

The binding `TABLE` rows pass all three, so the defaults stay on (a kernel that
passes its binding row stays on).

**Diagnosis (XTX, main `c6d83d49`): legitimate noise, not a kernel or emulation
defect.** On RDNA3 decode and the m <= 16 rows take `native_mmv_mrow` (rows=1
for decode, the `_m16` builds for 12-row prompts); `native_mmv_mw` is not
dispatched. GPU `quant_q8` is bit-equal to `emulate::quantize`;
`int8_mmv_matches_its_emulation` and `mmv_mrow_legacy_formats` pass, as did
temporary m=12 cases. At ERNIE pos 36 the floor (8.8077e-3) is under the bound,
so the bound alone decides. The GPU sits 7.8e-3 to 2.5e-2 from the six emulated
orders, whose own spread is 8.8e-3. Three lane layouts the per-kernel harness
proves equivalent move the row alone: default 1.8416e-2,
`mmv_mrow.o4_all_widths=true` 1.9320e-2 (the Raphael figure exactly),
`mmv_mrow.o4_max_in_f=0` 1.053e-2 at pos 36 (worst then 1.7921e-2 at pos 41).
Transcribing the GPU's Linear arithmetic into the emulation did not close the
gap (ERNIE decode worst 1.46e-2, gemma3 first 1.48e-2): it comes from the ops
outside the int8 Linears (attention, norms), whose last bits flip int8 codes
downstream. **That conclusion is owed a re-check** now that both forms of the
int8 block term are known: RADV contracts it on RDNA2, RDNA3 and RDNA4
(`docs/testing/gpu-tolerance.md`, "The precision report"), the form the
transcription used is not recorded, and an uncontracted one did not reproduce
such a GPU.

**With the int8 Linears computed in the GPU's order** (plan 41 S1; figures in
`docs/testing/gpu-tolerance.md`, "What computing the int8 Linears in the GPU's
order moved"; the figures above are from before it): the ERNIE cell passes on
the XTX, and on Raphael only because its offset grew; the gemma3 cell fails
farther out on all three cards, the RX 9060 XT included, unexplained (its int8
Linears are bit-equal along the run on the XTX, `docs/testing/gpu-tolerance.md`,
"The op tap"); and `gemma3-1b` prompt 1 decode [Int8] kl_mean on the XTX is now
over its bound (5.1350e-3 against 4.9787e-3).

**The fix (owner's call, 2026-12-20):** full GPU-order emulation, planned in
`docs/plan/41-gpu-order-emulation.md` (`B-EMU-GPU-REDUCTION-ORDERS`), so the
reference tracks each valid lane layout (mixed, all four-output and all
two-output, as `docs/plan/41-gpu-order-emulation.md` pins them) and the ops
outside the int8 Linears. Until it lands these cells stay advisory `UNEXPECTED`
lines.

**Also from `8bef1c62`, unconfirmed against the old tuning:** prefill on 12-row
prompts mixes the F16-operand LM-head GEMM with the int8 `_m16` builds
(`ernie-0.3b-q4`, `qwen3-0.6b`, `lfm3-q4`, `qwen35-0.8b` prompt 0 on the XTX).

### B-PLAN23-S9-SWITCH-OVER — make UNEXPECTED shadow verdicts binding in `forced::settle` (2026-12-13)

**Tag:** tolerance · gate · plan 23 S9 · **Assigned:** office-infr · **Blocked
on:** every machine's default-tuning sweep having its `UNEXPECTED` cells fixed
or entered as known defects (cells from forced overrides, such as
`gemm.float_coopmat=true` on RADV, do not count)

Under `GateMode::TableWithShadow` the shadow verdicts are advisory:
`forced::settle` (`crates/infr-llama/tests/support/forced.rs`) fails on harness,
bound and stale known-defect failures only, and an `UNEXPECTED` line is logged,
not failed. So a cell the `TABLE` row itself allows leaves the run green: the
office-infr S7 sweeps printed `UNEXPECTED:` cells while nextest reported the
test `ok`, and a known-defect entry with too low a ceiling or too narrow a scope
is invisible (a too-wide scope is caught only when that device runs the gate).
The replay and scope tests in `tolerance::known_defects::tests` cover the
office-infr entries; the gap remains for every other `(model, config)` an entry
does not cover. The switch-over makes the unexpected shadow failures fail the
test.

Work: fail `settle` on `gate::Verdict::unexpected_shadow_failures` (it exists
already and is not read by `settle`), and carry them into the run outcome so
`infr tune check` sees them too (`gate::evaluate_with` adds them to `failures`
only under `GateMode::Emulated`); add a test that an `UNEXPECTED` verdict fails
the test (and that a matched known defect does not); update plan 23 S9,
`docs/testing/gpu-tolerance.md` (the `TableWithShadow` paragraph and the
known-defects section) and the CHANGELOG. Do it once the blocker holds, or the
first run on a machine goes red on cells nobody entered.

Known limit to carry into it: the bound is `SHADOW_KL_MULTIPLE` x the emulated
offset, so a bias smaller than the emulation's own offset at a prompt passes
there (LFM3-F16 prompts 1 and 2 `first` on the RX 9060 XT: prompt 1's offset
`1.8629e-4` lifts the bound to `4.6573e-4`, while prompt 0 fails). The floor
does not change this, and it does not hide the bias where the offset is small
(`docs/plan/23-tolerance-by-data-type.md`, S9).

### B-MX550-VRAM-RESERVES — the 32 MiB reserve row was removed after a deep fill; the reserve is unsized (2026-12-11, updated 2026-12-16)

**Tag:** vulkan · memory · **Blocked on:** plan 36 (heapr), which replaces the
block growth the reserve pays for

`memory.guard_headroom_mib` and `memory.post_kv_reserve_mib` exist (default 256
MiB); the MX550 uses the generic 256. The runs, the sizing and its decision, the
removed 32 MiB row and its deep fill, the post-S4c bisection (smallest passing
reserve in (124, 128] MiB), the spill-rung refusal and the user-set q8_0 deep
fill are in `docs/kernel-tuning.md`, "The MX550's reserves, measured".

**Open: a post-KV reserve row.** One would need a margin above 128 MiB and a
deep fill, as the 32 MiB row did before it was removed.

**Open: the guard headroom (`memory.guard_headroom_mib`).** The 2026-12-13
reserve decision covers only the post-KV reserve. The guard headroom is still
the fixed generic 256 MiB default, owed either sizing from what it guards or an
explicit decision to keep it. The 2026-12-07 owner decision asked for both
reserves to be sized from what each guards; constraints that still apply:

- Never undercut today's margin on a large heap where it was measured necessary:
  no return of the gemma-4-31B mid-prefill failure the code's docs describe,
  re-checked with `INFR_MAX_VRAM`-tight runs.
- The budget guard and `kv_stays_in_vram` agree to the byte.

Starting point from the orchestrator's read, unconfirmed: the pool's plan
(`heapr`'s `plan`, read by `check_vram_commit`) may already charge the block
rounding exactly, which would leave the guard headroom covering only
driver-internal memory and alignment (the pool's first block is 4 MiB,
B-POOL-GROWING-BLOCKS).

One design to evaluate, possibly overtaken by plan 36 (heapr): where
`VK_EXT_memory_budget` is present, measure the driver's overhead live (its
reported use minus the backend's tally) after the weight load and after the
warmup, and reserve that plus a stated growth margin; keep a conservative
fallback without a live budget.

**Still owed (measurements):**

- A MoE measurement (Qwen3-30B-A3B, a paged load) before the
  `nvidia-mx550-weight-overhead` row is trusted for paged loads.
- The up-front refusals at 16k and 32k with the spill on (the `infr bench` cells
  at those depths were not run after the change).
- A check that `memory.staging_ring = auto` leaves the ring alone on a Windows
  discrete device (it keys on the raw `heapBudget` of a separate small BAR heap,
  measured on the MX550 only).

**KV fit slice, still open (2026-12-13):**

- **The retake order is tested as pure logic only.** `retake_needed` and
  `adopt_retake` (`a_resident_spill_that_passes_beats_a_streamed_serve`) are
  pinned; the retake itself (`paged_preload_fit`, `streamed_preload_fit`) is not
  exercised on a model that needs it: Qwen3-30B-A3B and gemma-4-12B are not
  cached here, and Qwen3-0.6B at the room where its f16 cache holds half the
  minimum spills at the minimum (the resident spill passes), so it never reaches
  the retake. The default context's adoption of a streamed spill is unexercised.
- **`type_k_specified` is set by the environment layer only.**
  `kv.overflow_specified` follows any layer (`PartialConfig::is_path_set`);
  `kv.type_k` / `kv.type_v` set in the TOML file or by `--set` leave their
  `*_specified` flags false, which the SWA ring gate and the no-format-set paths
  read. Whether a TOML-set format should count as specified needs checking
  against those readers.
- **`reclamp_ctx_to_live_room` returns the formats it was given.** With no q8
  rung it never changes them, so `LiveCtx::k_fmt` / `v_fmt` and the runner's
  handling of a re-pinned format are pass-through. Simplify them in a cleanup.
- **Not exercised:** the tests that skip without a model
  (`a_paged_default_context_just_above_the_minimum_generates`,
  `default_ctx_pages_a_model_past_the_limit_instead_of_refusing`,
  `default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing`,
  `auto_ctx_prefills_full_chunks_on_a_large_model`). The spill default on an MoE
  model's expert placement and on the Windows and RX 7900 XTX devices is
  unmeasured.

### B-UMA-BUDGET-DRIFT-TESTS — VRAM tests on the Xe1 still read a system-wide budget as the process's own (2026-12-13)

**Tag:** vulkan · tests · flaky · Intel Xe1

On a unified-memory device the live `VK_EXT_memory_budget` figure is
system-wide: on the Xe1 (`Vulkan0`, Mesa ANV 26.3.1) it moved 1 to 12 MiB in 2 s
with nothing allocating, and 13 to 28 MiB across a weight load, in both
directions. `clamped_kv_commits_no_more_than_its_buffers_price` stopped reading
it for the KV commitment (it reads the process's heap usage now), but other
max_vram tests still depend on a budget-derived figure and flake on the Xe1 for
that reason:

- **`auto_ctx_before_the_load_is_the_ctx_after_it`.** Failed in 2 of 5 runs of
  the max_vram and vram_fill suites on the Xe1 on 2026-12-13, both straight
  after other heavy jobs; it passed alone twice and in the next 3 suite runs.
  The failure text is still not captured.
- **The clamped tests (`clamped_default_ctx_allocates_its_estimate`,
  `clamped_kv_commits_no_more_than_its_buffers_price`) under churn larger than
  `ROOM_MARGIN`.** The probe no longer re-runs its own room, and the sweep's
  other rooms start `ROOM_MARGIN` above it, but a run is still refused when the
  system-wide reading rises within it.

The runs behind these cases (the quiet-machine and churn reps, the budget moves
and the retries) are recorded in `docs/kernel-tuning.md`, after the MX550's
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` record.

Needs: the failure text of the `auto_ctx` case (run the suite with
`--no-capture` right after a heavy job), then either a process-own measure (heap
usage, as the clamped test now uses) or a room that leaves the run margin
against drift. Not a defect in the fit or the allocator: no case showed the
process committing more than priced.

### B-PAGER-RING-HEAP-CHARGE — the paged and streamed ring prices are routed; the paged load is unmeasured (2026-12-12)

**Tag:** vulkan · memory · **Blocked on:** a paged MoE model that fits 15 GiB
host

The code part landed: `staging_ring_charge_from` is the one price rule for the
weight-load ring and the seam's pager and dense-streaming rings; the predicate
reads the budget the guard reads (`min(heapBudget, ceiling)`, via
`heap_budget`); and `pager_ring_vram_over` computes the priced fixed point
rather than doubling an unpriced one — the old BAR-crossing clamp was wrong once
the price doubled. The fit and every placement carve use the same charge, and a
test pins that relation at 1x and 2x.

`memory.staging_ring` (2026-12-13) moves only the weight-load ring: the pager's
and the dense stream's rings are their own `BufferUsage::Staging` allocations
(not `VulkanShared::staging_ring`), so they stay in the BAR and keep this price.

The measurement is still owed: no paged MoE model is cached here, so nothing ran
on `Vulkan1`. The MX550's default pager ring is
`(budget / 8).clamp(256 MiB, 2 GiB)`, above its 246 MiB staging heap, so the
charge is 0 there by default; the price moves for an explicit `paging.ring` at
or below the cap, and on a Windows ReBAR card whose staging heap holds the
default ring.

Not pinned by a test: the UMA mask that keeps the ring at 1x on unified memory
(`staging_ring_doubled`'s `!caps.unified_memory`) is an argument from two code
paths, not a property a test asserts; a pure
`doubled_from(unified, properties, reading, ceiling)` would pin it. The
`max_slot`-widened ring is also not exercised at 2x.

What would settle it: a paged-model load on `Vulkan1` with an explicit
`paging.ring` at or below 246 MiB, the `max_vram_tests` set on both GPUs, and
the pure UMA-mask test above, recording that the fit's held bytes and the
placement's carve agree at the doubled price.

### B-KV-GRANULARITY-COST — one KV buffer of placement granularity, unmeasured on large-buffer devices (2026-12-12)

**Tag:** vulkan · perf · **Blocked on:** an RX 7900 XTX machine (not measurable
on office-infr)

`kv_stays_in_vram` holds one buffer's commitment free past the spill reserve, so
a device that commits more than a buffer's price cannot eat it
(`B-MX550-VRAM-RESERVES`). On the MX550 a KV buffer is small; on the RX 7900 XTX
and the iGPUs it is tens of MiB, so the rule costs up to one whole KV buffer of
device placement per cache and moves that much attention traffic to PCIe per
token. Nothing was measured on those devices, and the MX550's measured overshoot
is ~426 KiB per buffer, so a whole buffer is a large margin.

Not measurable on office-infr: the Xe1 is unified memory, where `kv.overflow`
does nothing, and the MX550's buffers are small enough that the margin is
uninteresting there — the entry needs the XTX (or another discrete card with
large KV buffers).

What would settle it: the `kv.overflow` `tg` cells at depth on the XTX,
alternated against a build where the rule is a fixed small slack, with both
tools' raw t/s; if the buffer-sized rule loses, price the overshoot as a
constant instead.

### B-MX550-STREAMED-FP32-DEPTH — the fp32 decode of a streamed model is unmeasured past 4k (2026-12-23)

A streamed `Q4_K`/`Q6_K` model now decodes on `gemv.kq_warp`, not the int8 GEMV
("give streamed weights the fp32 GEMVs", 2026-12-23). On the MX550 Qwen3-1.7B
Q4_K_M with every block held (`INFR_CACHE=1g`) went from 66.2 to 64.7 t/s at
`tg128@d0`, accepted for the accuracy, and did not lose at `tg64@d4096`
(`docs/perf/devices/mx550.md`). Open, for the speed round: the same A/B at depth
16384 and 32768, where the card has room, and where the 2% comes from.

### B-MOE-BM32-CROSSOVER — `moe_mmq.bm32_max_avg_rows` needs its crossover measured again (2026-12-23)

The benches that placed the crossover between the 32- and 64-row expert tiles
(`moe_expert_grid_bound_bench`, `moe_expert_row_tile_bench_real_skew` in
`crates/infr-vulkan/tests/gemm_bench.rs`) passed the row width as the stride
between experts, so experts shared weights and a small, cached bank was read.
They pass the real stride now. Real model runs still support the small tile at
about 16 rows an expert (`docs/kernel-tuning.md`). Open: run both benches on the
RX 7900 XTX and an integrated GPU, compare the tiles between 16 and 32 rows, and
move the default of 24 if they say so.

### B-VULKAN-BLOCK-ALIGN-DEBUG-ONLY — some GEMV and GEMM entries check block alignment in debug only (2026-12-23)

`debug_assert`s on `in_f`, `w_base` and, for one, the weight address guard the
Q2_0 warp entries (`recorder/linear_mmv.rs`), the `kq_fma` and `kq_warp` entries
(`recorder/linear_kq.rs`), `linear_f32_mo_at` (`recorder/linear.rs`), and
`kq_fma_slices_at` (`recorder/matmul_fma.rs`). By reading, a violation in
release reads the wrong blocks or drops the end of a row, silently. The
adapter's predicates check the same conditions first, so no route is known to
break one. To do: make them release checks like `assert_native_k`, each with a
test that goes red.

## Whole-codebase correctness review 2026-08-30

### Decision — a deadline that fires during prefill returns HTTP 500

Since the prefill fix, a `serve.request_timeout_secs` deadline that fires before
the first token makes `run_chat` fail with
`aborted: request cancelled during prompt prefill`. The non-streaming handler
answers every generator error with `500 server_error`, and the streaming one
sends an error frame. A deadline hit AFTER output started is a `200` with
`finish_reason: "length"`, on a forced tool call too (a cut-off call is `length`
with no call). Verified on CPU with Qwen3-0.6B (2026-10-27).

Options: keep the 500 (honest: nothing was produced), or map
`deadline_hit && Err` to `504 Gateway Timeout` / a `timeout` error type so
clients can retry it differently from a crash. Needs the user's call on the
status code; the change itself is a few lines in `infr-server`'s two chat
handlers.

### Hardening

- `download_to_blob` trusts an existing expected-hash blob because its
  content-addressed filename exists; rehashing would detect external cache
  corruption, but no repository-controlled invariant break was found.
- DSV4 compressor-plan constructors should reject zero ratio/state dimensions if
  that bring-up path becomes reachable.
- Keep the non-empty distribution contract explicit in sampling internals rather
  than relying on current callers.

### Coverage

Reviewed the clean working tree across workspace entry points, public APIs,
unchecked arithmetic/indexing, panic and error paths, cancellation, HTTP range
handling, unsafe/FFI boundaries, and sampled CPU, Vulkan, Metal, GGUF, server,
CLI, hub, chat, profiling, and llama paths.

**Gaps:** most numerical kernels and shader math were not reviewed line by line;
platform-only Metal and Windows behavior was not executed. No formatter, linter,
build, or test command was run for this report.

## Whole-codebase review 2026-11-08

Three read-only review passes over `main` @ `f2f89cb` (correctness, performance,
docs/backlog drift). Nothing below was measured. Each entry says what was traced
in the code versus what is inferred. Baseline at the time:
`cargo clippy --workspace --all-targets -- -D warnings` and
`cargo test --workspace` both green on Linux.

### B82 — `infr serve`: what the 2026-11-12 fixes left open

Fixed that day: `finish_reason: "length"` on a context-cut reply, whole-prompt
`usage.prompt_tokens` with `prompt_tokens_details.cached_tokens`, the poisoned
model lock after a panic, cancel on client hang-up,
`400 context_length_exceeded` (and a typed SSE error frame on a stream), 413 /
415 for body rejections, `stream_options.include_usage`, the bearer check before
the body, `-1` for `seed` / `max_tokens`, and the 401 body. Left:

- **`ctx_full` and `natural_stop` are not set on the MTP or Metal speculative
  paths.** Those paths still report `false` for both, so a context-cut reply
  there still says `stop` and an end token on the last allowed position still
  says `length` (DiffusionGemma now sets both `ctx_full` and `natural_stop`,
  with unit tests). The dense runner setting `natural_stop` was read, not run:
  it needs a model. `ran_out_of_context` and the CLI's `finish_reason` have unit
  tests.
- **Panic recovery resets session state only.** `lock_recovered` clears the
  poison and calls `reset_kv`; state inside a backend that the panic broke (a
  poisoned lock, a half-recorded submit) is not repaired, and requests reaching
  it keep failing. `DiffusionGemmaChat::reset_kv` drops its whole session and
  has no test (it needs a real GGUF). A non-streaming 500 body still includes
  the panic message.
- `infr-cpu/src/pool.rs` still sets a process-wide panic hook in two tests.
- The hang-up tests use real sockets with 2 s bounds; a loaded Windows or macOS
  runner could fail them. A failure would be an assertion, not a hang.

### B92 — `top_k == 0` and penalised requests fall off GPU sampling and chaining (2026-11-08)

**Tag:** perf · decode · **Verified:** gate read; cost from the in-code
measurement, not re-measured

The `gpu_sample` gate in `generate_dense_backend` requires
`(2..=Recorder::SAMPLE_KMAX).contains(&top_k)` and `!penalize`; `can_chain`
needs `gpu_argmax || gpu_sample`. So Llama-3's shipped defaults (temp 0.6, top_p
0.9, `top_k = 0`) and any request with repeat/presence/frequency penalties take
the per-token host path: a submit + wait, a full-vocab logits download and
`truncated_softmax` on the host (~0.5 ms at n = 128256 per the doc comment in
`sampling.rs`), no chaining. Estimated 5–10 % of tg on 8B-class, more on small
models.

A request with a `logit_bias` takes the same host path, and so does one with
`min_p > 0` when `Op::Sample` would otherwise run (the kernel has no min-p cut;
greedy keeps `Op::Argmax`, which min-p cannot change).

Options: extend `Op::Sample` to full-vocab top-p (stage 1 emits per-workgroup
max / rescaled sum-exp partials so the denominator is full-vocab; fall back to
the host for the rare token whose top-`SAMPLE_KMAX` set does not reach `top_p`);
a device penalty kernel over a history buffer is a separate, larger slice.
Smaller host-side items in the same file: `Penalties::apply` rebuilds a
`HashSet` of the whole `recent` window per token (O(window) with SipHash); the
`top_k > SAMPLE_KMAX` arm of `truncated_softmax` allocates a vocab-sized
`Vec<usize>` per token for `select_nth_unstable_by`. Measure: `infr bench` with
`--temp 0.6 --top-p 0.9 --top-k 0` vs `--top-k 40`, 0.6B and 8B.

### B93 — serve callbacks run while holding the GPU baton (2026-11-08)

**Tag:** perf · serve `--parallel N` · **Verified:** scope read; cost NOT
measured

In `generate_dense_backend`'s chained-decode loop, `_gp = req.gate_pass()` lives
to the end of the iteration, and the `on_token` calls (detokenize,
`ChatStream::push`, `StopMatcher`, SSE JSON, channel send) run inside it after
`execute_chain` has already returned. Every other slot waits on that host work.
The per-token path has the same shape. Fix: drop the pass once the GPU calls
return, before the callbacks; teardown takes its own pass. Check first that no
callback touches the queue or a command pool (the pass's invariant). Measure:
serve load test with `--parallel 4`, aggregate t/s and inter-token latency.

### B94 — chain k+1 is not submitted until the host has processed chain k (2026-11-08)

**Tag:** perf · decode · **Verified:** PLAUSIBLE design lead

`RecordedCmd::replay_n` (`crates/infr-vulkan/src/recorder/recorded.rs`) does
`queue_submit` then `queue_wait_idle`; the runner then reads the id ring, runs
the callbacks and uploads before the next submit, so the GPU idles for that
window every chain (estimated 100–300 µs; 1–3 % of tg). The sampled id and
position already live on the device, so chain k+1 does not depend on the host
reading chain k. Lead: submit k+1 behind a fence before draining k, accept an
overshoot of at most `chain_n` tokens on EOS/stop (rows past `last_written` are
already ignored), and mind the iGPU submit splitter, abort polling and the
baton. Measure with `INFR_PROF_STAGES=1` on a 0.6B tg128.

### B95 — CPU spin-pool atomics share a cache line (2026-11-08)

**Tag:** perf · CPU backend · **Verified:** layout read; effect NOT measured

`Shared` in `crates/infr-cpu/src/pool.rs` packs `seq` (spun on by idle workers),
`cursor` and `done` (hit with `fetch_add` on every task claim / check-in),
`n_tasks`, `panicked` and `shutdown` next to each other with no alignment, so
every claim invalidates every spinner's copy of the line. Fix: put `seq` and the
write-hot counters on separate `#[repr(align(128))]` wrappers — scheduling is
unchanged, outputs stay bit-identical. Estimate 1–3 % of CPU decode on a
many-core box; measure with `samply` / `perf c2c` on `infr bench --ngl 0`.

Same backend, smaller: on the m = 1 path of CPU `Op::Linear`
(`crates/infr-cpu/src/exec/linear.rs`), `quantize_q8` of the activation row runs
serially per projection, so Q/K/V/gate/up re-quantize the same normed input.
Estimated well under 1 %.

### B98 — the codebase audit's deferred findings (2026-07-21, moved 2026-11-10)

**Tag:** audit · **Blocked on:** each is a deliberate deferral, not a blocker

The 2026-07-21 module-by-module audit (`docs/audit.md`, deleted 2026-11-10 —
`git log -- docs/audit.md` has it) closed 153 of 157 findings. These are what is
left of the deferred ones, each because the fix risks the byte-identity goldens
or is a mass migration out of proportion to the defect:

- **A failed `device.llc_bytes` sweep is kept for the process.** `llc.rs` stores
  "unmeasured" once. A retry belongs at the start of a reply, which needs a call
  from the session: the adapter cannot see that point. It only matters on a
  device with a ladder value and no figure yet (Intel Xe1, MX550), until one
  sweep succeeds and is on disk.
- **`attn_combine.comp` recomputes `mm` / `l` over all `nch` in every lane
  (perf).** Deferred because it is dispatched without a pinned subgroup size (a
  subgroup reduce would be wrong on a 16-lane device without
  `requiredSubgroupSize = 32`) and the `l` reduce is only within-tolerance
  rather than byte-identical.
- **`qk_norm_rope` vs `_interleaved`, `sample_topk` vs `moe_sample`** look
  duplicated but differ in push-constant and binding layouts (`kcap` + the SWA
  ring modulo; two-stage `PASS1` / `PASS2` / `CHAIN` with a buffer-sourced `u`
  vs single-stage with `u` in the push constant). Folding them means reconciling
  those structs and the `build/shaders/` compile list, for a DRY gain.

Re-read 2026-11-12: none is a clear pure win; each needs GPU byte-identity runs.
The audit's `partial_cmp(..).unwrap()` theme is closed — the last production
sites (CPU MoE routing, `truncated_softmax`, `infr-cpu` `sample_token`) use
`total_cmp`, so a NaN no longer panics the sort. It still ranks first and the
output is still NaN: nothing downstream handles a NaN logit or router score.

### B99 — iGPU perf: beat llama.cpp's Vulkan backend on the iGPU (moved 2026-11-10)

**Tag:** iGPU · **Blocked on:** nothing but priority

Correctness on the iGPU is complete (`docs/backends/igpu.md`); perf was never
started. In the order the iGPU campaign left them (not re-measured since):

1. **The no-coopmat prefill tier is the whole gap** (the figure is in
   `backends/igpu.md`, "Prefill without coopmat, measured"). RDNA2 has no
   cooperative matrix, so prefill falls to the scalar / f16-warp ladder. The
   dominant lever.
2. **Re-audit the UMA placement for headroom.** The UMA slice (`4771cda`) made
   `unified_memory` real in the Vulkan caps, skipped the pointless host →
   staging → device copy, and let the VRAM guard treat GTT as system RAM; the
   campaign asked for a re-audit of the headroom it leaves, which was not done.
3. **Revisit `INFR_UBATCH` on the iGPU.** Rows barely affect submit time now
   that submits are duration-bounded, so the 128-row prefill cap is likely
   costing throughput — do a FLOP-aware budget (llama.cpp's shape) before
   raising it.
4. **The default-ctx clamp collapsing to 1024** on many models — recorded as a
   wart during the survey; not re-checked against the current fit ladder (B12).

Operational rule from `docs/backends/igpu.md` applies to every item: never let a
timeout kill `infr` mid-submit on the iGPU, and run GPU work serially.

### B100 — DiffusionGemma on Metal: unvalidated on hardware, MoE on the host path (moved 2026-11-10)

**Tag:** metal · DiffusionGemma · **Blocked on:** Apple hardware with a DG model

Phase D (Metal denoise) is built and its kernel-level checks run in the macOS CI
job (`cargo test -p infr-metal -- --include-ignored`: MSL compile, the
`attention_canvas_split*` parity tests against the CPU reference,
`kernel_names`). What has never happened is a real DG model on an Apple GPU:

- `infr run --dev metal <dg-gguf>` producing coherent text, including across
  several self-conditioned steps — the first dispatch of `softmax_wide_f32` and
  `sc_embT`'s dequant-to-f32 `Linear` at the real `[canvas, vocab]` shape.
- `infr bench --dev metal <dg-gguf> -p 128 -n 256` giving a sane rate, ideally
  beside the Vulkan figure on the same machine.
- On a memory-constrained device, telling the `weight_buf` "would exceed the GPU
  working set" error (`sc_embT` cached as f32, ~2x its f16 size) apart from a
  correctness bug.

Separately, **DG's MoE runs on Metal's host path**: the device MoE path
(`moe_ffn_on_device` in `infr-metal/src/exec.rs`) requires separate gate / up
banks and no per-expert down scale, and DG has a fused `gate_up_exps` plus
`ffn_down_exps.scale`. A device path for that layout was judged too large to
write blind. Metal's canvas attention also always takes the split-KV canvas
kernel, never the flash / vec tiers, so its denoise rate is a conservative lower
bound until profiled.

### B101 — CPU backend perf: what the CPU worklist left open (moved 2026-11-10)

**Tag:** perf · CPU backend · **Blocked on:** nothing; each item is a slice of
its own

From `docs/perf/cpu.md`'s worklist, whose quant-coverage slices all landed:

1. **Native AVX-512-FP16 / BF16 dots** for f16 / bf16 weights. They already read
   native 2-byte (bandwidth minimal) but accumulate in f32 after widening; a
   native dot is a compute-only, prefill-leaning win. Changes accumulation
   precision → tolerance parity and a re-bless if the f16 / bf16 goldens move.
2. **Op fusion** beyond `GatedActFused` / `RmsNormAdd`: norm → linear and
   residual chains, so intermediate activations never round-trip to DRAM.
   Bit-identical if each fused op keeps the same values and order; verify per
   fusion.
3. **A VNNI tier for IQ4_XS.** `vec_dot_iq4xs` and `vec_dot_iq4xs_batch` in
   `crates/infr-cpu/src/kernels/iq4xs.rs` stop at AVX-512BW / AVX2; the other
   int8 formats have VNNI. (VNNI cannot be exercised on any dev or CI box — B3.)

## Plan and code review 2026-11-11

Every plan doc (the whole-system plan doc, `deepseek.md`, `qwen38.md`,
`synthetic-models.md`, `train.md`, `mtp.md`) was read against the tree and
corrected in place where it had drifted; the entries below are what that pass
and the accompanying code review left open. `disk-streaming-plan.md` was not
re-read in this pass (it was condensed on 2026-11-10).

### B102 — a real DeepSeek V3.2 file runs without the lightning indexer (2026-11-11)

**Tag:** deepseek · **Kind:** surprising, not a bug; plus the coverage it leaves
open

`deepseek.md` and the root `README.md` said no real V3.2 file could be obtained.
One can, and the tree already tests it: `cpu_deepseek_v32_config` and the
`#[ignore]`d `cpu_deepseek_v32_golden` in
`crates/infr-llama/tests/cpu_backend/deepseek.rs` run against
`unsloth/DeepSeek-V3.2-GGUF`. That file declares
`general.architecture = "deepseek2"` and carries no indexer tensors, so it runs
the stage-2 dense-MLA path.

Public files that DO declare `deepseek32` exist too, contrary to what the docs
and the V3.2 test module's comment in `cpu_backend.rs` said: the Hugging Face
API (`/api/models/sszymczyk/DeepSeek-V3.2-Exp-light-GGUF`, read 2026-11-16)
reports `architecture: deepseek32` for that repo's Q4_K_M split, about 404 GB in
all — V3.2-Exp weights, tensor list not read. It cannot run on this box, so the
`deepseek32` arch (MLA plus the indexer) is still exercised only by the
synthetic fixtures. All three now say so.

What that leaves unverified:

- **The original model attends sparsely; the GGUF attends densely.** V3.2's
  indexer keeps `attention.indexer.top_k` keys per query. While the context is
  no longer than that, dense and indexed attention are the same computation
  (`synthetic_deepseek32_full_top_k_matches_no_indexer_at_all` pins exactly
  this). Past it, a `deepseek2`-declared V3.2 file computes something the
  original model does not. infr is faithful to the file, and llama.cpp reading
  the same file does the same, so this is a converter property — but nobody has
  measured what it does to output quality at long context.
- **The golden is self-blessed.** `cpu_deepseek_v32_golden` cannot be compared
  against llama.cpp (the 671B model does not load there on this box), costs
  about 26 minutes per run, and is `#[ignore]`d. The correctness claim rests on
  the V2-Lite oracle over the same shared MLA graph.
- **Group-limited routing and the `exp_probs_b` bias have real-file coverage on
  CPU only.** Both tests that open the V3.2 file are CPU tests; on Vulkan those
  two mechanisms are covered by the synthetic fixture alone
  (`gpu_synthetic_deepseek2_routing_paths_execute`).
- **`deepseek-v3` pre-tokenizer ids are still unchecked** (`deepseek.md` open
  question 3). Not looked at in this pass: whether the cached V3.2 GGUF declares
  `tokenizer.ggml.pre = "deepseek-v3"`. If it does, the `llama-tokenize`
  comparison that was only possible for `deepseek-llm` can now be run for it.
- **Stage 1's `gpu_seam_matches_cpu_deepseek` is still not written** — recorded
  in `models/deepseek.md` § Stage 1, repeated here so it is not only in a plan.

### B103 — the released binaries' CPU baseline: checked in CI; floor decision open (2026-11-11)

**Tag:** release / CI · **Kind:** open decision

The released `x86_64-*` binaries are baseline builds, and every packaging step
(the `dist` legs and the `macos` job's x86_64 Apple one) checks it before
packaging (`.github/scripts/check-x86-baseline.sh`); the mechanism and the
disassembly evidence are in `docs/testing/ci-matrix.md`, "Things worth knowing
before editing it" and "The released binaries' CPU baseline".

**Decision, for the owner:** whether the baseline floor should be raised. The
options:

- Keep plain `x86-64`: runs on every x86-64 CPU. The f32 dots already recover
  their baseline cost through the runtime-dispatched FMA tier
  (`docs/internals/math.md`, "The f32 dots on baseline builds"); the other costs
  of a baseline build (no AVX2 autovectorisation of the scalar loops, `mul_add`
  outside `Dots`) are unmeasured, so no gain from v2 or v3 has been measured.
- `x86-64-v2` (SSE4.2, POPCNT): drops Intel before Nehalem and AMD before
  Bulldozer.
- `x86-64-v3` (AVX, AVX2, FMA, BMI1/2 and others): drops Intel before Haswell,
  AMD before Excavator, and AVX-less Pentium/Celeron/Atom parts, and would make
  the `Dots` FMA runtime dispatch unnecessary (a build with FMA compiles none).

### B104 — tokenizer: where infr still differs from llama.cpp (2026-11-12)

The 2026-11-12 slice aligned most of tokenization with `llama-vocab.cpp`. What
it did and decided is in `docs/server.md`, "Tokenization". What still differs:

- **SPM decode keeps a leading space llama.cpp's `detokenize` would drop.** The
  decoder never strips (`docs/server.md`, "Tokenization"), so decoding a whole
  BOS-less sequence from position 0 differs by one space; no path does that.
  Fixture round-trips are 46/46 only when that one space is allowed for. Under
  `tokenizer.ggml.metaspace.prepend_scheme = "first"` the prefix goes only on
  text at the very start (for `llama` only when `add_space_prefix` is on; for
  `gemma4` always); llama.cpp's detokenize then also drops the first piece's
  space after skipped control tokens, which does not apply to replies. `gemma4`
  with `always` keeps its word split unported and warns.
- **UNKNOWN-typed tokens:** Gemma 3's vocab was not checked for other type-2
  tokens; the golden did not move.
- The end-of-generation set (`docs/server.md`, "Tokenization") was not checked
  against vocabs outside the fixtures (gpt-oss, Kimi, MiniMax).
- **Pre-types with a regex infr does not have:** minicpm5, youtu, tekken-num3,
  falcon, starcoder, refact, command-r and any unknown name.
  `nemotron-3.5-embed` has Tekken's regex and `ignore_merges` upstream but also
  strips a ZWNJ after `[` and `<` before splitting
  (`llm_tokenizer_bpe_session::tokenize`), a normalisation infr lacks, so it
  stays unmapped until that is ported.
- gemma4's newline-run split and whole-token special case in llama.cpp are not
  replicated; the fixture matches without them.
- Local Qwen3.5 golden hashes may have moved, since `qwen35` changed regex; they
  need the model to re-bless and it is not on the dev machine. The two CI
  goldens (Qwen3-0.6B, gemma-3-1b) were run and did not move.

### B108 — CPU decode attention at depth (2026-11-11)

**Tag:** CPU perf · **Kind:** perf, open. Split out from `B-BONSAI-CPU-OPT` on
2026-12-07. It costs every model on the CPU at depth, not only Bonsai. The full
measurement (profile, A/B tables, method) is in `perf/cpu.md`, "Decode attention
at depth (B108)".

**The gap that is left.** On a Ryzen 5 7600 (6 threads, `Qwen3-0.6B` `Q4_K_M`)
`infr` decodes at 0.75x of llama.cpp at d4096 and 0.67x at d16384, and 0.94x at
d0 (`perf/cpu.md`, "Decode attention at depth (B108)").

**Tried and parked: one task per KV head (2026-12-09).** Branch
`rdna4-linux/b108-gqa-share` (`cd3575ea`, rebased onto `3bdc1019` on 2026-12-22
and not built since; measured as `cc35e2a4`, on `3972a660`): one attention task
serves every query head of a KV head so each K/V row is read once per group
(`Dots::dot_mn_f16`, `Dots::axpy_m_f16`, one attend path for every group size,
op_hashes group-1 cases blessed from the parent). Reviewed clean, full gate
green, bit-identical. **Measured slower; do not land as is.** The tg64 d4096
cell fell from 30.35 and 29.61 t/s to 25.47 and 23.81, about −18%
(`perf/cpu.md`, "Profile after the fix, and one task per KV head"). Why it loses
is not established: the obvious candidate is that decode then runs `n_kv` tasks
(8 here) over 6 threads, so two threads take two tasks each while four idle,
against 16 tasks before; the extra KV reads it removes were evidently not the
limit at d4096. What is owed: profile the branch to confirm the cause; a variant
that keeps at least as many tasks as threads (split each group's key range,
which changes the summation order and so goes through the tolerance gate, or
share only when `n_kv` is a multiple of the thread count); then the full A/B at
d0/4096/16384/32768 for tg64 and pp512.

**Coverage gaps.**

- Nothing in `op_hashes` covers `kv_prefix_f32`'s multi-chunk widen any more:
  its case, "Attention decode f16, deep prefix", now reads the cache in place.
  The function still serves the emulated paths, the quantized KV dtypes and the
  compressed segments (`comp_rows`), and the tests of those do not read a prefix
  as long as `KV_WIDEN_CHUNK`. A case that materializes an f16 prefix (an
  emulation-rounded K) past one chunk would close it.
- Not measured: decode at d32768, and prefill at d16384 / d32768 (pp512 at d4096
  is in `perf/cpu.md`, "Profile after the fix, and one task per KV head"). The
  Bonsai model of the 2026-12-06 measurement (`perf/cpu.md`,
  "Ternary-Bonsai-1.7B Q2_0 against llama.cpp") is not re-measured either.

## Remaining-area review 2026-11-11

The areas the earlier 2026-11-11 pass listed as unreviewed, taken one at a time.
Same method: one reviewer reading only (nothing built or run), each finding then
re-read at its site before being recorded. What was confirmed by that re-read
and what is still the reviewer's inference is stated per entry. Coverage is at
the end of the section.

### B116 — what the Vulkan lowering fixes left untested (2026-11-12)

The prefill over-read of the dequantised KV scratch, both MoE placeholder
buffers, the pager claiming blocks from a discarded segment, and the two
error-path leaks are fixed. What is left is all test coverage:

- **The over-read test only bites in a debug build.**
  `attention_q8_kv_prefill_off_tile_matches_host` fails before the fix because
  of the `debug_assert!`s in `Recorder::attention_prefill_flash` /
  `attention_prefill_nonfa`. In release the old read is out of bounds with
  undefined contents; on RADV it returned zeros and the test stayed green. It
  also needs the f16 cooperative-matrix tier, so it skips on the iGPU.
- **"Destroyed while bound" has no test.** The validation layer reported no
  error for the old `hash_buf` even before the fix, presumably because the
  binding goes through push descriptors. A test needs a recorder hook that
  checks every bound buffer outlives the recording. The arena-growth assertion
  in `moe_ffn_graph_matches_host` covers the leak half, and not the replay-tape
  path.
- **Failed submits and failed `end_command_buffer` are fixed by reading only.**
  `submit_nowait` / `submit_wait` undo a recording's staged placements when its
  submit fails, and `Recorder::end_segment` / `discard` free their command
  buffer and pools on an error. Nothing in the repo can make a submit, an
  `end_command_buffer` or a memory bind fail (same blocker as B48), so none of
  these, nor the `make_buf_ex` bind-failure cleanup, has a test. The
  `record_decode_replay` leak does: `tests/replay_error_teardown.rs` makes the
  recording fail and reads the validation layer's log, and skips visibly without
  the layer.
- **The pager's staged-placement journal assumes one recording at a time per
  backend.** Under `serve --parallel N` that holds: every GPU step in
  `generate_dense_backend`, each prefill chunk included, takes the `StepGate`
  (read, not run). The diffusion-gemma denoise, MTP verify and the `mtp/`
  forwards execute without it; the parallel server cannot reach them today, and
  wiring any of them in would break the assumption.
- The dense-streaming `forget_unsubmitted` and the host-read-failure ordering
  have no direct test.

### B120 — Vulkan findings confirmed by reading and not fixed (2026-11-12)

Confirmed by reading and left:

- **`sample_topk` tie-break: the decode A/B is still owed.** The tie-break
  shipped in `83e5dac3`, but the owner's condition (tg128 before and after on
  one device, a measurable slowdown goes back to the owner) has no recorded run.
- **UMA budget drift.** On a unified-memory device without
  `VK_EXT_memory_budget`, spilled bytes are never added to `device_used` while
  the total counts every heap (`budget_snapshot`). Both GPUs here expose the
  extension, so no test can fail here.
- **The replay guard is silent.** A replay whose bound buffers differ from the
  recording now drops the tape and records again (`execute`) or declines
  (`execute_chain`). No path in the tree rebinds a replay-eligible plan, but a
  caller that alternated a binding would re-record every token with no log line;
  a one-time debug message would make that visible. A non-`VkBuffer` wrapper
  (multi-GPU) is identified by object address, so a freed address being reused
  can hide a rebinding.
- **The Q3_K decoders read one word past an odd last block** in source, into the
  unused `.w` lane. Not observable: a 610304-row tensor exactly filling its
  arena block ran under GPU-assisted validation with no report, the dead load
  being removed by the compiler. Left as is.
- **`cmd_pool`'s Mutex serialises nothing**; only its comments were corrected.
  The pool's external synchronisation relies on one thread driving a backend at
  a time (`StepGate` under `serve --parallel`).

Not verified, because no device here can show it:

- `store_q8` / `store_q8_dyn` now pin a 32-wide subgroup. Both RADV devices
  already have a minimum of 32, so no test fails without the pin; it needs a
  device whose default subgroup is narrower (Intel ANV at SIMD16).
- A device missing `shaderInt8` or `computeFullSubgroups` is refused at backend
  creation with the feature named, after the subgroup check. The check itself
  has a unit test; the call site has never run against a device that lacks
  either.
- An `Activations` or `KvCache` buffer larger than `maxStorageBufferRange` is
  refused at creation, since both are bound whole. On RADV no buffer can be
  created that large. On a driver with a lower limit, an over-size KV cache
  fails model load with a clear error and an over-size activation scratch fails
  mid-generation, and nothing in the fit ladder reads the limit. Binding the
  inert KV descriptor with an explicit capped range would remove the KV half.
- The `mmv_mrow_tall_head` and `mmq_scratch_rows` tests can only fail through
  GPU-assisted validation: the over-read changes no output. Without the Khronos
  validation layer they check the numeric result only and print a warning saying
  so. They are `#[ignore]`, so CI never runs them.

Worth measuring in a quiet window: decode on a 262144-token head with a narrow
embedding (padding workgroups now exit at once, so it should be faster), and the
KV-store kernel on RADV after the subgroup pin.

### B125 — Metal: fixed by reading, verified only by CI (2026-11-12)

The Metal slice was written on Linux, cross-linted for `aarch64-apple-darwin`
and first compiled and run by the macOS CI jobs. Left:

- **No test samples a llama-family model on Metal**: now tracked by
  `B-METAL-WHOLE-MODEL-CI`. `a_step_uniform_reaches_both_sampler_slots` covers
  the runner side on any OS.
- **Scratch buffers never shrink** while the backend lives; each tag keeps a
  buffer under twice its largest request.
- **A chain that returns fewer ids than asked** (reachable only when two threads
  share one backend and the tape changes under it) leaves `written_end`
  overstated, costing a qwen35 re-prefill. Also, pre-existing:
  `execute_graph_chain` re-takes the tape lock and checks only that a tape
  exists, not that its fingerprint still matches.
- **`replay_fp` now hashes `MetalBuffer::uid`** instead of wrapper addresses; no
  test, because address reuse cannot be forced.
- **`x_stride`:** CPU and Metal `QkNorm` and `Rope` refuse a non-zero one.
  Vulkan ignores it on those ops and when `freq_factors` is set; `QkNormRope`
  uses a `2*hd` head offset on CPU and Vulkan and `x_stride/n_head` on Metal,
  which agree for the only emitter.
- B50 (a DeepSeek MoE layer on Metal) could be written blind, since a no-model
  CPU parity test would check it in the macOS job, but it is a router-shader
  feature and was not started.

### B129 — what the qwen35 state-reset and Q8 KV seed fixes left untested (2026-11-12)

Both bugs are fixed: `generate_dense_backend` zeroes the DeltaNet state whenever
`cached` is empty and keeps `cached` empty across a qwen35 prefill, and KV
prefix seeding goes through `Backend::copy_kv_prefix`, which Vulkan overrides
for its planar Q8_0 layout. What is left:

- The `cached.clear()` after `cached.truncate(start)` is now a backstop, not the
  guard: `written_end != cached.len()` already refuses the overrun state, so
  `qwen35_aborted_prefill_matches_a_fresh_slot` goes red only with both removed.
  The clear's one remaining effect is to skip the snapshot-resume arm after an
  aborted call, which costs a re-prefill from zero.
- The Vulkan Q8_0 seed is covered only by
  `seeded_kv_prefix_decodes_like_its_source_vulkan`, which is `#[ignore]` and
  returns early without a device, so CI never runs it (see B140). It was run red
  and green on the iGPU.
- The `copy_kv_prefix` overrides in `tp.rs`, `ep.rs` and `pipeline.rs` compile
  and were read, but were never run: they need a multi-GPU session.

### B131 — qwen35 resume and the ring guard: what is left (2026-11-12)

`SeamKv::written_end` records one past the highest position any execute may have
written, and replaces `cached.len()` as the high-water mark: qwen35 reuses its
recurrent state only when the two agree, and the sliding-window ring guard uses
it. When a qwen35 chain stops early, the next turn restores a snapshot of the
state taken at the previous turn's prefill boundary and prefills from there
instead of from zero. Left:

- **The MTP path's snapshot failure still fails the request** (`?`) where the
  decode loop degrades: one warning, no snapshot on that slot, and the next
  mid-chain turn re-prefills from zero. The fit counts the snapshot (B13), so an
  auto-sized context leaves room for it. The refuse rung does not, since the
  decode loop survives its refusal, so an explicit `--ctx` that fills the device
  can still have it refused.
- **Temperature-0 output can depend on where a chain stopped.** A resumed turn
  re-prefills the previous reply as a batch, where plain reuse had fed it token
  by token; the batched DeltaNet kernels chunk from the dispatch's first row, so
  logits differ at about 1e-5..1e-4 and a near-tie can sample differently.
  Bit-identity across turn splits did not hold before either.
- **Untested:** the `seed_from` high-water change, and the snapshot under a real
  VRAM refusal (the test injects one through a wrapping backend, because no knob
  makes the guard refuse a chosen allocation). The qwen35 chain and snapshot
  tests are `#[ignore]` and need a device whose `max_decode_chain` is at least
  2; the iGPU's watchdog caps it at 1, so there they print a skip naming the
  reason (`with_q35_vulkan`), and they run only on the RX 7900 XTX.
- B94 leans on rows past `last_written` being ignored. That is no longer true
  for ring and qwen35 sessions, which now track them; re-read B94 with that in
  mind before building it.
- The DiffusionGemma "Paris" coherence tests in
  `tests/cpu_backend/diffusion_gemma.rs` have not been re-run since the seeded
  RNG changed (every even seed, the default 42 included, now draws a different
  stream); the model is not on the dev machine.

### B136 — pipeline-cache tripwire: accepted limits (2026-11-12)

Liveness is now an advisory lock each instance holds on its marker, with the pid
check kept where no lock can be taken. Accepted and documented in
`kernel_cache.rs`: a still-running pre-lock `infr` loses the cache once across
an upgrade; and when the rename into place fails, a sweep landing between
opening and locking the fallback marker discards the cache once and leaves that
run unprotected against its own hang. Not run: real NFS (where `flock` is
emulated per process — the in-process registry is there for it). Windows was run
on 2026-11-13: renaming a marker while its lock is held and unlinking one under
a lock both work there (`arming_renames_the_locked_marker_into_place` observes
the rename, which the fallback would otherwise hide). The cgroup headroom fix
(`cgroup_level_headroom` subtracts inactive file cache) was likewise not run
inside a real container, and does not subtract `active_file`.

### B133 — what the loader, host-pager and LRU fixes left open (2026-11-12)

The malformed-GGUF panics, the host tier's insertion-order LRU and the block
stranded as `Loading` by a panicking read are fixed, each with a test run red
first. What is left:

- **I2S on ARM-quantised files, suspected.** `Gguf::open` now requires an i2_s
  element count to be a multiple of `I2S_GROUP_ELEMS`, which the decoder always
  assumed. The reviewer recalls bitnet.cpp using a group of 64 on ARM builds;
  there is no reference checkout here to check. Such a file would have decoded
  wrongly before and is refused now if its count is not also a multiple of the
  x86 group.
- **`Claim` in `hostpager.rs` cannot be tested for a panic in the slot
  arithmetic** without fault injection into `Arena`; it is built before that
  code, and only the panicking-read case has a test. A poisoned `HostPager`
  mutex after a successful read still panics the next caller, as before.
- **`bytes_to_f32`'s integer arms drop a trailing partial word** where the old
  cast panicked. The loader never produces a byte length that is not a multiple
  of 4.
- The KV-cache `cast_slice` calls in infr-cpu (`dequant_cache_prefix`, the
  attention `deq` closure) were left: they read buffers the backend allocates,
  not the GGUF mapping.

### B137 — `infr serve`: what JSON mode, the Host check and prepare-once left (2026-11-21)

`response_format`, the `Host` check, SSE keep-alive, `serve.max_body_bytes` and
preparing a request before it takes a slot have shipped. Left, all read in code
unless marked. The decisions and what JSON mode does are in `docs/server.md`,
"Tool calls and constrained replies" and "Request fields" (`max_tokens: -1`):

- **Numbers in intersected subschemas keep only the schema's own bounds**
  (`allOf`, applicators beside sibling keywords, a property matching a pattern
  property, definitions referenced from those places): adding bounds or the
  any-value definition there makes llguidance refuse valid schemas. A digit run
  there can still reach `max_tokens`.
- **The stack measurements behind `MAX_COMPILE_LEVELS` are debug-build ones**;
  intersection-heavy chains were not re-measured in release, where frames are
  smaller. `the_keyword_lists_match_the_installed_llguidance` notices an
  llguidance upgrade that refuses or implements a listed keyword, not one that
  starts implementing a keyword infr treats as an annotation. A grammar built
  through the public `Constraint::new` gets the compile stack but not the shape
  check.
- **A mask-time grammar error** is a 500, or a `server_error` frame after the
  200 on a stream; the session stays usable (read, not run).
- **The prompt is still tokenized twice** — once to count it, once inside the
  backend, which takes text. Removing that needs a token-input path on every
  backend. The render and the grammar compile happen once.
- **CPU and MTP sessions report no context limit before generation**, so an
  over-long prompt there is still refused by the runner, as a typed error frame
  on a stream.
- **A keyless server bound to `0.0.0.0` is not Host-checked** unless
  `serve.allowed_hosts` is set, though it is reachable through `127.0.0.1` and
  so open to the same rebinding. A resolver that forwards `*.localhost` names to
  DNS (plain glibc without nss-myhostname) weakens that allowance.
- **Not compiled or run here:** the macOS-only `supports_constraint` and
  `max_prompt_tokens` overrides in `chat/metal.rs`; JSON mode on Metal; the
  DiffusionGemma reply trim on a real model (its sizing is tested as a pure
  function); the arrival log line's `prompt_tokens`, checked by eye only.

### B232 — `strftime_local` reads `TZ` unsynchronised with `std::env::set_var` (2026-11-23)

**Tag:** plat · chat · soundness · **Kind:** open, needs a decision

`infr_plat::localtime::strftime_local` reads `TZ` through the C library,
unsynchronised with `std::env::set_var`; the race, what each C library does and
why it cannot happen today are in the function's doc comment, "Limitation: the
environment must not be written while the zone is read"
(`crates/infr-plat/src/localtime.rs`). Nothing in `infr-plat` calls `tzset` or
`localtime`; C libraries loaded into the process were not checked.

What would close it, cheapest first:

- Move the workspace to edition 2024, where `set_var` is `unsafe` and the
  obligation sits on the writer, which is where it can be discharged. The
  migration point is already marked at `publish_thread_count`.
- Deliver the thread count to rayon without the environment (build the global
  pool with `ThreadPoolBuilder::num_threads`), leaving no environment write in
  production code at all, and guard that with a test over the sources as
  `platform_seam.rs` guards manifests.
- Stop calling the C library: resolve the local offset once at startup while
  single-threaded and format from it, or read the zone data directly. This is a
  date library's job, so it means a new dependency or a sizeable module.

### B233 — `%Z` in `strftime_now` on Windows: failure modes read from source, never run (2026-11-23)

**Tag:** plat · chat · windows · **Kind:** coverage gap, unverified on Windows

`infr_plat::localtime::strftime_local` formats `%Z` through the UCRT's
`strftime`, which writes the system's localized zone name and converts it from
wide characters through the time locale's code page; the startup "C" locale sets
that to `CP_ACP` (`ucrt/locale/nlsdata.cpp`, `ucrt/time/strftime.cpp`). Read
from the SDK's source, not run on a Windows machine:

- A zone name with non-ASCII characters, on a machine whose ANSI code page is
  not UTF-8, comes back as bytes that are not UTF-8, which `strftime_local`
  refuses as `StrftimeError::NotUtf8` so that no replacement character reaches a
  prompt.
- If the conversion back from wide characters fails, `_Strftime_l` returns 0.
  `field_text` cannot tell that from a full buffer and reports
  `StrftimeError::FieldTooLong`. When that conversion fails was not traced.

Either way a chat template whose `strftime_now` format contains `%Z` fails to
render on such a machine; formats without `%Z` are unaffected, and no cached
template is known to use it (not surveyed). What is tested: `field_text` on
Windows-1252 bytes, on any platform; CI's Windows leg runs `%Z` only under
`TZ=XXX-5:30`, an ASCII name. To verify: run `strftime_now('%Z')` on a Windows
machine with a non-English display language. If it matters, the fix is to take
the name from the wide API (`wcsftime` or `GetTimeZoneInformation`) and convert
it to UTF-8 in Rust.

### B138 — smaller infr-core findings (2026-11-11)

- **`cpu_arena_plan` (`hostmem.rs`) has no headroom in its fit test.** It
  returns `Skip::Fits` when `pageable <= available`, a deliberate choice with a
  unit test pinning it, while the arena it would otherwise size keeps headroom
  free. A model that just fits stays on mmap and competes with KV, activations
  and the repack cache for the same RAM. Changing it needs a measurement (a
  model that just fits, mmap against arena).
- `fusion::dst_only_read_by_next` is still used by `plan_linear_add`, but its
  doc claims a backend post-filters with it and none does; making it private is
  a breaking change to the published crate.

### B139 — NaN-aware comparisons: what the sweep could have missed (2026-11-12)

`infr-testkit` exports `nan_max` / `nan_max64`, and the pass/fail maximums found
in the test suites propagate NaN (an `f32::max` fold scores an all-NaN output as
error 0). The sites were found by grepping for `f32::max` / `f64::max`,
`fold(0…max`, `x = x.max(` and `if e > m`; a gate written another way is not
covered. The Metal sites compile for the Apple target but were not run.

### B140 — tests that CI reports as passed without running them (2026-11-11)

- **Model-gated unit tests in infr-llama that still skip.** `cpu-goldens` now
  also runs the library tests, so the grammar tests and
  `library_literal_mode_does_not_match_special_token_text` execute. Still
  skipping there: `embedded_tokenizer_matches_sidecar` (needs a `tokenizer.json`
  beside the GGUF, which an HF cache snapshot does not have).
- **Metal model-level tests.** The `metal_*` tests in `cpu_backend/metal.rs` are
  macOS-only and model-gated, and the `macos` job's Metal steps run only
  `-p infr-metal` and download nothing (confirmed in `ci.yml`). Metal's runner,
  session, slot pool and sampling integration therefore never executes anywhere
  — no one on the project has a Metal device. `docs/testing/ci-matrix.md` was
  corrected on this point.
- **CPU goldens on Windows and macOS** now run in CI (two models, after the
  `test` matrix suite); each case has one hash for every platform, identical
  natively on Windows and under WSL (`internals/math.md`, "The bit-identity
  phase's record", S2).
- **Tests that skip on an integrated GPU, and pass.** The qwen35 snapshot tests
  in `seam/runner/runner_tests/snapshot.rs` (`with_q35_vulkan`) skip where
  `max_decode_chain` is 1, because no chain runs and no snapshot is taken. They
  print the reason on stderr even without `--nocapture`; a run on the iGPU alone
  therefore does not check them.

### B141 — assertions weaker than the tests' names (2026-11-11)

- **What the Vulkan KV-format check cannot see.** `gpu_seam_kv_q8_tracks_cpu`
  and `gpu_seam_kv_formats_track_cpu` score every format through
  `assert_vulkan_kv_formats_track_the_cpu`: the Vulkan seam's last-row logits on
  `KV_VULKAN_PREFIXES` prefixes of `kv_check_prompt` (each a batched prefill
  that writes the cache, then one decode step that reads it) must differ from
  the Vulkan f16 cache's, and must reach a per-bit-width cosine floor against
  the CPU reference backend running the same format. The f32 cache's exemption
  and the scale-error probe are recorded in `docs/testing/gpu-tolerance.md`,
  "The exact and cosine GPU tests: what G4 did with each". What it leaves
  uncovered:
  - **The coopmat prefill attention tiers are never reached.**
    `verify_dense_vulkan` sizes the KV cache at the prompt plus two rows, and
    the flash and nonfa tiers each need the KV length rounded up to their tile
    to fit the cache, so on the 7900 XTX the prefixes long enough for those
    tiers (64 prefill rows or more) fall back to the split-K or scalar
    attention, while the integrated GPU (no coopmat) runs `attn_nc_fa` for them.
    The two GPUs therefore run different prefill attention in this test, and the
    flash prefill with its padded dequant scratch is exercised by no KV-format
    test. Established by reading the gates; which of split-K or scalar runs was
    not instrumented.
  - **Multi-step decode is covered only by text.** With `logits_out` set, the
    chained decode is off and each forward runs exactly one decode step, so the
    replay tape advancing over many steps, and decode reading rows written by
    earlier decode steps, are reached only by the q8 test's
    `generate_vulkan_session` text check.
  - **Every quantised format sits on V except q8_0.** No low-bit, iq4_nl or
    turbo K is quantised and no coupled low-bit K==V pair runs, so the
    `flash_dequant` path and the opt-in inline decode (`kv.inline_decode`) are
    never reached.
  - **Only the last row of each prefix is scored**, so the batched prefill's
    attention is checked only through what it writes into later layers' cache,
    not row by row.
- **Reported, not re-read:** `metal_kv_scratch_paths_are_coherent` pins one hash
  for eight KV formats with no f16 control; `mtp_head_trunk_acceptance_rate`
  prints the rate and asserts nothing about it (its model is not cached); no
  Metal parity test names `Op::CopyStrided`, `MulVec`, `Softmax`, `TopkMask` or
  `RmsNormAdd`. Metal's own `mla_parity` was not checked for the
  identical-K-rows weakness the infr-llama one had.
- **Hygiene, reported:** `test_serial_lock` and `gpu_serial_lock` are in-process
  mutexes, which do nothing under nextest's process-per-test model if the
  ignored GPU tests are ever run that way; the SIMD tier tests cover only the
  tiers the runner's CPU has (see B3).
- The CPU KV check adds about a tenth to the `cpu_backend` golden run on the dev
  machine (60 s against 55 s, the later figure taken at load average 10–16, the
  earlier at 1.3 — not a clean comparison). Read the `cpu-goldens` job time
  after it lands.

### B143 — the macOS `glslc` install is retried but not cached (2026-11-12)

`.github/actions/install-glslc` now retries its install on every platform, and
on Linux and Windows it also keeps what it installed in the Actions cache (the
`.deb` files; `glslc.exe` copied out of the Vulkan SDK), keyed on the runner
image version, so a warm run needs no package feed. That followed the 2026-11-11
Ubuntu mirror outage, which failed every Linux job of three runs in a row.

macOS has the retry only. `brew install shaderc` still fetches Homebrew's
formula index even when the bottle is on disk, so caching the bottle does not
make the install offline, and caching the installed keg (`shaderc` plus the
`glslang` and `spirv-tools` it depends on) and relinking it was not tried. A
Homebrew or GitHub Packages outage longer than the retry window still fails the
macOS jobs, and through them a release.

Not verified: the two fallback paths (feed down with an older cache entry
present; exact hit whose cached copy fails to install). Nothing in CI can take a
feed down, so they have only been read, not run.

### B144 — device-limit refusals are tested through overrides, not on such a device (2026-11-12)

The Vulkan refusals for a device with smaller limits than this box's are tested
by playing that device on one test thread: `TEST_KERNEL_LIMITS`
(`VulkanBackend::kernel_limits`, read by the kernel build and by
`Recorder::rmsnorm`'s wide-vs-narrow choice) and `VKB_RANGE_MAX_BYTES` (the
`maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to). The tests —
`a_workgroup_past_the_device_limit_is_refused_by_name`,
`rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device`,
`a_refused_kernel_is_not_cached`,
`vkb_refuses_a_sub_tensor_past_the_storage_range` — run on both GPUs here. What
they cannot show:

- That a real driver reporting those limits fills them the way the overrides do.
  No device with limits below desktop drivers' is available.
- Anything the overrides do not reach: the process-global
  `max_storage_buffer_range` used by `check_bindable_size` has its own
  `TEST_BIND_MAX_BYTES`, and the subgroup-size rule in B-HWDET-LIMITS is not
  modelled at all.

### B-EXPERT-GRID-Z — the batched-MoE expert GEMM grid is refused past the x limit, not split (2026-11-25)

Plan 13 S9 split the dense tiled GEMMs without matrix units past the workgroup
limit (`dispatch_wide`). The batched-MoE expert GEMMs (`matmul_mmq_experts`,
`matmul_mmq_experts_paged`) put the expert id on `gl_WorkGroupID.y`, so that
split cannot apply; their x count is refused by name instead, against the limit
the device reports (`caps::KernelLimits::workgroup_count_x`, read by
`Recorder::expert_grid_x_or_refuse`; predicate `expert_grid_x`): the dispatch is
not recorded, the open command buffer is never submitted, and finishing the
recorder returns the error. Both RADV devices here report 4,294,967,295, so the
refusal can only fire on a device with a lower limit (Intel ANV reports the
spec's 65,535). The refusal has run on both GPUs here only against a limit
played smaller through `TEST_KERNEL_LIMITS`
(`expert_grid_refusal_follows_the_device_limit`, resident twin only); the paged
twin shares the check but no test drives it, and no real driver at the limit has
been seen to refuse.

Arithmetic, not measured: the x count is `ceil(rows/bm) * (n/bn)` with `rows`
the chunk's token count. At the default chunk (1024 rows) it needs `n` past
131,008 columns on 32-row tiles (262,080 on 64-row tiles), which no shipped
expert width approaches. A Llama 4 Scout-shaped expert up projection (`n` =
8192, `k` = 5120, 16 experts with one used: `bm` = 64 and `bn` = 64 by the tile
rules in `matmul_mmq_experts`) passes the spec's 65,535 above 32,704 rows, so
only a user-set `INFR_UBATCH` that large reaches it, and only on such a device.

To lift it: put the extra rows on `.z` (the expert stays on `.y`) in the
`EXPERT_GRID` arm of every `native_gemm_mmq_*` shader, rebuilding the x tile as
`gl_WorkGroupID.x + gl_WorkGroupID.z * gl_NumWorkGroups.x`, with a matching 3-D
split in both recorders; the work splitter's `Split::WideGrid` cuts only a grid
of under two dimensions, so it would need a rule for this one. Test it as S9's
`nc_gemm_split_grid_matches_unsplit` does, through `WIDE_SPLIT_AT`.

### B-PINS-CLASS — what moving the device class into the pins left (2026-11-25)

Plan 13 S4 made the default prefill chunk a field of `seam::PlacementPins`, set
by `PlacementPins::for_caps` from the backend's `Capabilities`, and deleted
`infr_vulkan::device_class()`. Each Vulkan entry point enters a scope made for
its backend (`seam::enter_backend_scope`, or a session's own pins). Left:

- **The guards are debug-only, and the runner's is a class match, not a scope
  check.** `seam::debug_assert_pins_for` (the runner, every one-shot) only
  compares the pins' default chunk with the backend's class, so a Vulkan
  one-shot that forgot its scope passes on a discrete GPU, whose chunk is the
  fallback's; it then writes its placement pins into the process-wide
  `FALLBACK_PINS`, where the next unscoped call inherits them.
  `seam::debug_assert_scope_for` (placement, `generate_dense_vulkan_session`,
  the `SeamModel` fit helpers) requires a scope, but only on Vulkan-only
  functions. A release build checks neither. Requiring a scope on the CPU and
  Metal paths too would let the fallback go, at the cost of a scope at every
  CPU/Metal entry point and test.
- **One-shots no longer share pins across calls.** An unscoped Vulkan one-shot
  (`SeamModel::generate_dense_vulkan`, `generate_vulkan_ids`, the verify and
  forced runs, `greedy_tail_vulkan`, `bench_vulkan`, the MTP driver) used to
  read and write the process fallback, so a chunk pinned by one call stuck for
  every later one in the process; each now gets fresh pins for its own backend.
  Traced in code, not measured on a model that pins.
- **Not run on the integrated GPU:** the MTP driver
  (`generate_mtp_spec_vulkan_timed_on`), `bench_vulkan`, the DiffusionGemma
  Vulkan session, `forced_run_vulkan` and `greedy_tail_vulkan` were changed but
  not exercised on Vulkan1 by the runs that verified the slice; the multi-device
  wrappers (`backend_chunk_scope`) were not changed beyond building their pins
  with `for_caps`.

### B146 — Vulkan lowering review, 2026-11-12: what was fixed, refused and left (2026-11-12)

A read of every `lower_op` arm outside attention and MoE, with the recorder
methods each calls and each shader's push block, bindings and indexing, found no
push-constant layout mismatch, no binding or write-tracking error and no
undersized scratch. Left:

- **Refusals for shapes nothing emits today:** `QkNormRope` with both `x_stride`
  and `freq_factors`; a record-once `Rope` or interleaved `QkNormRope` writing K
  into a cache a sliding-window attention reads (those two kernels have no ring
  wrap); `Op::Copy` between dtypes other than identity and F32→F16. A same-dtype
  `Op::Copy` of a block-quantised dtype still sizes its bytes from
  `dense_bytes(1).unwrap_or(4)`, which is wrong; nothing emits it.
- Two tests hold by construction and prove little:
  `mmv_choice_offers_only_built_variants`' "offered ⇒ built" half, and the new
  gate-vs-table asserts for `native_mrow` / `native_gemm_fma` in `linear.rs`.
- **Not read by that pass:** the bodies of the native GEMV / mmv / GEMM kernels
  (dequant and indexing), `streamed_prefill_gemm` (since removed),
  `native_sg_choice` / `native_rm_choice`, the DeltaNet recurrence maths, the
  `mla.comp` body, and the `argmax_prob`, `quant_kv`, `store_kv_dense`,
  `quant_turbo` and `embed_gather` shader bodies.
- To measure in a quiet window: per-op decode time for `rmsnorm` /
  `rmsnorm_wide` and `deltanet_norm` after the added uniform branch.

### B-ATTN-TEMP — what `Op::AttnTemp` and the MLA magnitude left (2026-11-25)

What shipped is in `docs/models/deepseek.md`: `yarn_mscale_ratio` under "What is
verified, and what cannot be" and `mla_rope_magnitude` under "Questions that
were open" (item 6).

- **The Metal kernel has only been compiled for `aarch64-apple-darwin`, never
  run.** `attn_temp_matches_the_reference_factor` in
  `infr-metal/tests/parity/attention.rs` runs `attn_temp_f32` in CI's macOS
  Metal job; the MSL source itself is compiled only at run time on a Mac.
  Nothing runs a Mistral-Large-3 graph on Metal anywhere.
- **A graph holding `Op::AttnTemp` loses the decode replay** on Vulkan
  (`decode_refusal`, `NoDynKernel`) and on Metal (`replay_shape`,
  `static_walk_live_positions`), because the op's position is baked in. Those
  refusals can never fire for a decode: the record-once plan is built at
  position 0 with one row, and the runner emits no `Op::AttnTemp` there. So the
  runner keeps any model with a temperature off the replay plan itself
  (`replay_plan_covers_every_step`, tested by
  `a_temperature_keeps_decode_off_the_replay_plan`); the test bypass of
  `mirror_admits` does not lift it. Mistral-Large-3 lost nothing by it: its
  decode was already the per-token rebuild (`mirror_admits` excludes every
  `deepseek2` model, and both backends refuse `Op::Mla`), which bakes each
  step's position into the op. llama4 is capped before its temperature would
  emit. A `_dyn` build reading the position from the replay params, as
  `rope_f16_dyn` does, plus a plan that holds the op from position 0, would be
  needed once MLA (or llama4's f16 K write) could otherwise replay.
- **Not done: fold the decode temperature into `Op::Mla`'s scale.** For a
  single-row decode the factor is one scalar, so past the length it could
  multiply the MLA score scale instead of running an `Op::AttnTemp` dispatch,
  saving one dispatch per layer per token. Not measured.
- **Tensor parallelism refuses `Op::AttnTemp`** through the catch-all arm of
  `TensorParallelBackend`'s lowering in `infr-vulkan/src/tp/lower.rs`. The op is
  a per-row scale, so a sharded input only needs its `n` divided by the world. A
  Mistral-Large-3 run under `INFR_TENSOR_PARALLEL` is refused before any
  lowering, as it was before this slice, by `dense_multi_gpu_guard` (it is MoE);
  a dense `deepseek2` file with a temperature (none is known) would now be
  refused at the `AttnTemp` op where it was refused at `Op::Mla`.
- **The expert-parallel and pipeline wrappers have not run `Op::AttnTemp`.**
  Both pass the op through unchanged (read); no test runs a Mistral-Large-3
  graph through `INFR_EXPERT_PARALLEL` or `INFR_PIPELINE`, though the expert-
  parallel path is the one a model of its size would take.
- **The llama.cpp oracle checks the temperature one row at a time only.** The
  oracle file's f32 expert banks have no batched MoE kernel, so every token
  there is a one-row graph. A chunk straddling the length is checked against
  that one-row path instead
  (`synthetic_mistral_large3_straddling_chunk_matches_one_row_at_a_time`, CPU
  bit-exact; Vulkan at the default chunk too). The Q8_0 oracle trial is in
  `docs/models/deepseek.md`, "The attention temperature and the MLA magnitude:
  oracle findings".
- **No real Mistral-Large-3 file has been run.** The temperature is checked
  against llama.cpp only on the synthetic file
  (`synthetic_mistral_large3_cpu_matches_llama_cpp`); the real one is about
  675B.
- **Why llama.cpp does not load the synthetic deepseek32 file is not known**
  (`030ebb5`; that it does not, and the f64 check that stands in, are in
  `docs/models/deepseek.md`, stage 3). With the MLA cache keys added
  (`attention.head_count_kv` 1, `key_length`, `value_length`) it fails
  `GGML_ASSERT(ggml_can_mul_mat(a, b))`; with the indexer widened to 64 it fails
  a view-size assert instead. Not investigated further.
- **The `deepseek2` rule without a multiplier rounds differently from the
  reference.** With YaRN and no `yarn_log_multiplier`, `llama-context.cpp` sets
  `yarn_attn_factor = get_mscale(f, 1) · (1 / (1 + 0.1·ln f))`, which infr's MLA
  score scale takes as exactly 1 (and the rope magnitude as `get_mscale(f, 1)`):
  equal for `f ≥ 1` up to the rounding of that product, but for a YaRN factor
  below 1 the reference's factor is `1 / (1 + 0.1·ln f)` and infr's is 1. Read,
  not run; no file declares YaRN without a multiplier or with a factor below 1.
- **The MLA magnitude gain rows are synthetic weights**
  (`mla_q_rope_gain_rows`), uploaded after the ones-vectors the same way. Not
  run with a magnitude other than 1: the pipeline and expert-parallel wrappers,
  and any real file (none has one).
- **Validation finding, pre-existing and not introduced here:** under
  `VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation`,
  `cargo test -p infr-vulkan --lib -- --include-ignored` reports
  `VUID-vkDestroyDevice-device-05137` (child objects alive at device destroy)
  once each in
  `recorder::tests::embed::embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route`, on both GPUs. Each test makes a
  dispatch refuse with an error and drops its recorder without `finish` (read,
  likely the cause, not confirmed); this slice's diff leaves those tests and the
  methods they call untouched. Confirmed pre-existing 2026-11-25: a detached
  worktree of `824c5989` (before the `quant_q8.experts_hi` slice) reported the
  same error once in each of those three tests on the integrated GPU. Not fixed.

### B-PP-SLOW-RUNS — a run started right after another paged its experts (2026-11-25)

**Kind:** shipped 2026-12-02, with the items below still open — the former plan
14 (closed 2026-12-08) shipped the bounded start-up re-read
(`settle_vram_reading`), the placement label, promotion at safe points, and the
pager drop that restores decode replay. The mechanism the code comments cite
(the stale `heapBudget - heapUsage` read, the cost of paging, the declined
options) is in `docs/internals/disk-streaming.md`, §3.8 "Placement".

Left, none measured or built:

- What "held by others" reads on an idle RX 7900 XTX and on the integrated GPU;
  a driver that holds back a constant share would arm the wait on every paged
  start there.
- Whether the context clamp before the load (`kv_fit_ctx`, `vulkan_slot_ctx`) is
  also hit by the stale read (`docs/internals/disk-streaming.md`, §3.8), and
  whether the dense-streaming automatic tier, which has the same single read,
  should reuse `settle_vram_reading`.
- Whether every static execute waits before returning, and how the MTP trunk's
  backend is scoped (matters only if promotion ever runs inside a long call).
- **Owner's call:** whether the host tier should be dropped with the pager under
  an explicit `INFR_DRAM_CACHE`. Releasing the tier's pages to the OS needs plan
  15 R3 (a shrinkable arena) first, or drop the tier with a log line until then.

### B-MOE-EXPERT-TILE — batched expert GEMMs take only whole 64-column tiles (2026-11-25)

**Kind:** what the fix for the synthetic deepseek2 Q8_0 NaN left, and what it
measured on the way. The fix is recorded in `docs/kernel-tuning.md`, after
`moe.int8_experts`.

Left:

- **Kernel tail support was not written.** The alternative to the width gate
  (`moe_expert_gemm_widths_ok`) is a column guard in every `native_gemm_mmq_*`
  shader: `tilesN` rounded up, the weight-column index clamped to `n - 1` in the
  staging loops (the last expert's overread would otherwise leave the bank), and
  the store skipped past `n`; the host grid would use `n.div_ceil(bn)`. Declined
  for now because it changes the SPIR-V of every shape that is already right (a
  `min` per staged column and a compare per store, unmeasured) to serve shapes
  no known shipped file has; the gate costs aligned shapes nothing (one
  host-side branch). With it, such a model would also get its full prefill chunk
  back.
- **The small-m recorders are not under the work-bounded submit splitter.**
  `linear_native_id_multi`, `linear_native_id_multi_at` and
  `linear_native_id_multi_paged` dispatch through `dispatch_wide` and never call
  `work_next`/`tag_gemm` (read in `recorder/work_cut.rs`, not run), so a small-m
  chunk's cost is bounded only by the chunk height, which is why a model held to
  the chunk cap (`MOE_SMALL_M_CHUNK_MAX_ROWS`) relies on the chunk cap rather
  than on the splitter.
- **The capped path was run at toy sizes only.** `moe_batched_ffn_widths.rs` and
  the synthetic deepseek2 tests (prompts to 198 tokens, three capped chunks and
  a partial one, and the paged arm) cover it; no real-sized model with such a
  width exists here to time or to check against the watchdog.
- **Vulkan's small-m arm is up to 9.5e-2 of the logit RMS from the CPU on the
  Q8_0-banked synthetic deepseek2 file** (`n_ff_exp` 32, prompts 1 to 66, both
  GPUs), against 7.2e-2 for the batched arm at `n_ff_exp` 64. The op-level test
  holds the small-m arm to `SMALL_M_MAX_REL` (1e-4 of the RMS) against an f64
  reference with f32 activations, and it measured about 1e-6 there, so the gap
  is presumably the CPU's int8 activation rounding compounding over two MoE
  layers; not checked against the CPU's `reference()` mode.
- **Validation layers do not see this class** (the pre-fix run is recorded in
  `docs/kernel-tuning.md`, after `moe.int8_experts`). GPU-assisted validation
  was not tried.
- **Routing near-ties look like kernel errors on unbiased synthetic files.** A
  sweep of the deepseek2 file with flat routing and no `exp_probs_b` showed
  isolated prompt lengths 1.1 to 2.4 RMS away from the CPU on Vulkan (both arms,
  Q8_0/Q5_0/Q4_K banks), with neighbours at 2e-2 to 7e-2; consistent with a
  routing flip, not verified. The tests use `FORCE_BIAS` or a routing margin.

### B147 — seam emitters against llama.cpp, 2026-11-12: fixed, capped, refused and left (2026-11-12)

Every graph emitter in `seam/runner/` was compared op by op with its llama.cpp
builder (checkout `57291f2`). DeltaNet, the DeepSeek MLA and V4 ratio-0 paths
and MoE routing for every MoE arch match. Capped or refused instead of
implemented:

- **Llama 4 is capped at `Config::faithful_ctx_limit()`** (one token short of
  its attention chunk). Past it the reference uses chunked attention
  (`LLAMA_SWA_TYPE_CHUNKED`) and a position-dependent temperature on the NoPE
  layers; the mask needs a new attention-mask kind in the CPU, Vulkan and Metal
  kernels. Implementing both lifts the cap (plan 13 S6).
- **A `.scale` tensor the reference applies and infr does not is refused at
  load** (`applied_weight_scales`, one row per llama.cpp builder; scales the
  builder ignores load as before). This is the NVFP4 / ModelOpt case. Applying
  the scales would lift the refusal. The diffusion-gemma row copies gemma4's:
  the checkout has no builder for it.
- A qwen35 file whose `attention.recurrent_layers` is not the periodic layout is
  refused; no converter writes one.

Left, confirmed by reading and not changed:

- The runner's prefill chunk height still reads the live `ubatch_rows(ec)` where
  the ring uses the slot's recorded value; they agree on every entry found, and
  `.min(recorded)` would make the bound hold regardless.
- Numerically negligible differences: the DeltaNet L2 norm's epsilon form, and
  the MoE renormalisation clamp.
- For a llama4 file with `sliding_window == 0` llama.cpp makes the last layer
  NoPE and then asserts; infr ropes every layer. No known file.
- Not read by that pass: the DiffusionGemma emitters against an actual reference
  (the fork checkout is absent).

### B148 — multi-GPU wrappers and shader bodies, 2026-11-12: fixed, refused and left (2026-11-12)

`tp.rs`, `tp_allreduce.rs`, `tp_sem.rs`, `p2p.rs`, `ep.rs`, `pipeline.rs`,
`linear.rs`, `vkext.rs` and the non-test part of `caps.rs` were read in full for
the first time, and every in-shader weight decoder was compared with
`ggml-quants.c` (all match; the i-quant grids and sign tables were compared by
script). Refused or left:

- **Expert-parallel refuses gemma4moe (the dual-FFN MoE).** Its dense-branch
  output is written before the MoE cut and read after it as scratch, which each
  segment zero-fills, so it read as zero (seen on one GPU: the result differed
  from single-device by more than 1); and its per-expert down-scale table is
  indexed by global expert id while the band remap makes ids rank-local, wrong
  on every rank but the first (read, not run: a one-rank world has only rank 0).
  To support it: carry `d_out` across the cut and split the scale table by band.
  `multi::refuse_scratch_across_cuts` now refuses any such crossing in EP, TP
  and pipeline by name; it treats a partial write (`dst_off`) as a full one, so
  it can miss a refusal, never invent one. Not run against a real qwen3moe EP
  graph (the model is not cached); read to pass.
- **Expert-parallel refuses a graph ending in `MoeFfn`.** With several MoE
  layers and a trailing one the last partial was never all-reduced.
- **Needs a decision — a lost GPU hangs the semaphore all-reduce.**
  `tp_queue_wait_idle` has no timeout. A timed wait is small, but on timeout the
  healthy ranks' gather command buffers stay pending on a semaphore that will
  never be signalled, and teardown hangs anyway. Options: host-signal the
  imported timeline semaphores to release the waiters, or give up the
  zero-host-stall property.
- Pipeline refuses a second KV set (a `fork`, the MTP checkpoint) when the world
  has more than one device: an allocation cannot say which layer it belongs to.
- `INFR_F8_COOPMAT`'s GEMM casts dequantised weights to E4M3 unscaled, so most
  weights land in the format's subnormal range. It is opt-in, never validated on
  hardware, and now says so in a warning; a per-column scale undone in the
  epilogue would fix it.
- Eleven shader variants are built and never selected (`attn_partial_mrows`
  base, several `native_mmv_mw_*_sg16`), so subgroup-16 devices fall back for
  those shapes. Performance only.
- Suspected, read only: `tp_record_copies` has no barrier between the previous
  submit's compute write and the copy that reads it (it relies on the host-side
  wait); TP's `Op::Add` marks its output replicated even when an input is split.
- **Kernel families with no host-parity test:** the int8-activation arms of
  `native_mmv.comp` / `native_mmv_mrow.comp` for Q4_K, Q6_K and IQ4_XS; the
  `f8cm` GEMM; turbo quant / dequant on the GPU against `turbo.rs`; `quant_kv`
  against a host quantiser; `lightning_indexer`; `moe_topk` grouping.
- To measure in a quiet window: the sampler's added single-lane sort per stage-1
  workgroup (estimated at microseconds per token, not measured).
- `build.rs`'s list was checked by script (no duplicate output, no missing
  source, every referenced variant built), not read entry by entry.
- **Multi-GPU tests, 2026-11-13.** The RX 7900 XTX run on the Windows box
  included `expert_parallel_*`, `tensor_parallel_*`,
  `pipeline_matches_single_device` and `two_models_two_devices_concurrent` and
  reported them ok; whether each executed or returned early (they return early
  without enough devices) was not checked.

### B149 — CLI, hub, chat templates and platform crate, 2026-11-12: fixed and left (2026-11-12)

`infr-cli`, `infr-hub`, `infr-chat` (outside `stream.rs` / `tools.rs`) and
`infr-plat` were read in full (production code; not their tests). Left:

- **A hostile chat template can still exhaust memory.** Widths passed to helpers
  are bounded (`TEMPLATE_WIDTH_MAX`; one `format` call's total padding by
  `FORMAT_NUMBER_MAX`), but string repetition (`"x" * n`), list repetition and
  repeated `~` / `+` doubling are evaluated by minijinja's own operators
  (`ops::mul`, `ops::string_concat`, `ops::add`), which have no size check, and
  minijinja 2.21 offers no hook: no operator override, no size or memory limit,
  and fuel charges one unit per instruction however much it allocates. A
  template is input from a downloaded file. Closing this needs an upstream
  feature or a different engine.
- **Client-minted tool-call ids are passed through unchanged.** infr now mints
  nine-character alphanumeric ids (the only shape Mistral's template accepts),
  but an id a client made itself (`call_…` from another provider) still fails
  that template; vLLM normalises those and infr does not.
- **A copy is recognised as a blob only by size.** On a filesystem with neither
  symlinks nor hard links the snapshot holds copies, which doubles disk use per
  model (logged once) and means an up-to-date pull whose HEAD cannot be answered
  fails rather than keeping the file.
- **Repo ids:** `a--b/c` and `a/b--c` map to the same cache directory, since the
  cache folds `/` to `--`. Whether Hugging Face forbids `--` in a name was not
  checked (`huggingface_hub` is not installed on the dev machine).
- Temp files left by OTHER processes that crashed between link and rename are
  not swept; with the copy fallback one is model-sized.
- A hostile hub that misreports a file's size can force a re-download on every
  pull (the replacement only lands after its sha256 checks out).
- **Run on Windows 11 on 2026-11-13** (and by CI's `windows-2025` test job): the
  `MoveFileExW` commit, the symlink → hard link → copy fallback (the refusals
  are injected, so the hard-link and copy arms run even where symlinks work) and
  file identity by volume serial and file index. The run found the commit
  refusing a memory-mapped destination (fixed; see B75). **Not run:** a real
  power loss, or a filesystem that refuses a directory sync.
- **Tests that did not test.** Two dozen model-gated tests in
  `tests/cpu_backend.rs` returned early and counted as passed in every CI job;
  they are `#[ignore = "needs …"]` now, so that job runs the tests whose model
  it has and reports the rest as ignored. The CPU `decode_parity` sweeps use the
  decoder the kernels share, so they prove the GEMV path and cannot see a decode
  bug: `infr-gguf` gained known-answer tests for Q8_0, Q3_K, Q4_K, Q5_K and Q6_K
  transcribed from `ggml-quants.c`. Of the `cpu_golden_qwen3_quant_*` tests, CI
  runs only the Q4_K_M one. Still open from the test read: several Metal
  attention parity tests use a tolerance about as wide as one key's
  contribution, so they cannot catch an off-by-one mask; `pcache.rs`'s
  round-trip test returns before any assertion on a device without binary
  archives; the Metal `*_probe` and `*_wall` tests assert nothing and run in CI
  under `--include-ignored`.

### B150 — Metal shaders and tests, 2026-11-12: fixed on Linux, first run in CI (2026-11-12)

The Metal `.metal` sources and tests were read against their Vulkan and CPU
counterparts, and the fixes were written on Linux: cross-linted for
`aarch64-apple-darwin`, with the decision logic in `src/policy.rs` unit-tested
on any OS, and first compiled and run by the macOS CI jobs. Left:

- **Vulkan's `quant_kv.comp` still breaks a ±max tie toward `vmax`** for Q4_0
  and Q5_0, where the CPU, Metal and ggml's `quantize_row_q4_0_ref` take the
  first element of largest magnitude. Exact ties are rare in real activations.
- **The MTP head's KV cache is not padded** (`mtp/session.rs` allocates it
  directly), so on Metal its multi-row attention near the cache end takes a
  slower exact kernel. MTP is parked.
- **Only the decode tape's test observes a kernel being taken.** Route
  observation exists (`MetalBackend::dispatched_kernel_names`, plan 39 S1) and
  the tape test uses it; the static attention kernel a real device takes is
  still asserted by no test. The decision function is tested on Linux; plan 39's
  later slices add route assertions for the device's choice.
- `device_token` is injective only up to ASCII case. Two device names differing
  by case share a cache file and rebuild it for each other; they never load each
  other's pipelines, because the stored key holds the name verbatim.
- The mask-sensitivity check `kvquant_newest_key_is_attended` relies on a margin
  that was estimated, not measured, for the lossiest format.
- **In the macOS test job the bandwidth benches are most of the test time**
  (`gemv_bw` about 48 s of about 81 s summed in run 43212953975). They assert
  nothing and run because the job passes `--include-ignored`. The fix is to stop
  running assert-nothing probes in the CI test job.
- Not read by any pass: `kv_cache.metal`'s first f16 / f32 writers, the
  `topk_mask` and lightning-indexer tail of `attention.metal`, the rest of
  `elementwise_norms.metal`, most of `tests/parity/`, and
  `tests/kernel_names.rs`.

### B-MTP-UNPARK — what it takes to turn MTP back on (2026-12-08)

`mtp_enabled()` in `crates/infr-llama/src/mtp/mod.rs` returns `false`, so
`INFR_MTP=1` is ignored and the `Qwen3.5-*-MTP` files run the ordinary decode
path. The cause and the design are in
[`models/mtp.md`](models/mtp.md#mtp-is-parked-2026-07-31); this entry is the way
back: the gate in front of it, and the first bugs a re-enable hits.

**Decide when un-parking:** whether the MTP driver and the Metal draft-model
`SpecMetalChat` should share one speculative-decode driver; today they share
only `spec_accept`.

- **Blocked on:** `mtp_spec_matches_target_only_greedy` in
  `crates/infr-llama/tests/cpu_backend/mtp.rs`, which is `#[ignore]`d and
  deliberately not weakened. The int8-activation decode kernels carry per-token
  rounding noise, and the verify batch and the decode chain it must match run at
  different positions and KV state, so a close-margin greedy argmax flips. It is
  not a bit-identity bug (`mmv_row1_bit_identical` passes) and not an accuracy
  cliff (all 13 `gpu_seam_matches_cpu_*` pass).
- **Option 1, an accuracy mitigation (the one named so far):** re-verify in f32
  when the top-2 logit margin is tight. mtp.md says this, not faster kernels, is
  what re-enabling needs.
- **Option 2, change the contract:** accept that MTP is no longer
  token-identical to plain greedy and drop the identity test. mtp.md's stance is
  against it: the assertion is correct and stays, and the guarantee is what made
  MTP a pure speedup rather than a quality trade.
- **No MTP run with the PR 105 to 107 parameters forced.** None was made with
  `attn_split.decode_min_chunk=16` or `gemv.kq_fma=true` forced, nor on Windows.
  The unforced result on RADV, where `mtp_spec_matches_target_only_greedy`
  passes on the RX 7900 XTX and fails on the Raphael iGPU, is in
  `docs/testing/gpu-tolerance.md`, "The GPU gate on RADV, 2026-11-23".
- **Also before unparking:** the MoE verify tier mismatch under
  `mmv_mw.moe_float` (the "MTP verify on a MoE model" bullet of
  B-DECISIONS-2026-11-26 says "resolve before MTP is un-parked for MoE models"),
  and the persistent-session conflict with `mtp_vk` (below).
- **Found by the 2026-12-09 read of `mtp/` against llama.cpp** (nothing run):
  - **The draft starts one position late** (confirmed by reading both sides).
    `generate_mtp_spec_core` sets `id_last = next_tok; n_past = committed.len()`
    after pushing the token, so each draft feeds `id_last` at a position past
    its own; `speculative-simple.cpp` keeps `n_past = inp.size() - 1` and drafts
    `id_last` at `pos0 = n_past`. In later cycles the head's KV holds the token
    twice and every draft step is shifted by one; in the first cycle the pair is
    `(t[p-1], h[p-1])` at `p` where the reference uses `(t[p-1], h[p-2])` at
    `p-1`, an input the head was not trained on. The reprime branch repeats it.
    It costs acceptance rate, not identity (the verify still decides every
    token), and no test compares the head's drafts with the reference's token by
    token: `mtp_head_trunk_acceptance_rate` prints its rate and gates nothing.
    Fix it before measuring MTP's speed.
  - **The head's own embedding is ignored on the host path.**
    `resolve_own_embed_table` is never called; `draft`, `draft_stochastic` and
    `catch_up` use the trunk's `token_embd` while `draft_chain` uses
    `nextn.embed_tokens`, and the reference prefers the head's table. Latent:
    the shipped 4B file has no such tensor.
  - **The sampling gaps are confirmed** (first found 2026-11-12): no penalty or
    logit bias reaches `run_verify`, `truncated_dist` or `draft_stochastic`, and
    one RNG feeds the drafts before the accept coins, so a seed gives different
    text than plain decode.
  - Read clean: the head graph op for op against `qwen35.cpp`'s MTP block, the
    loader's names, shapes and refusals, `catch_up`'s pairing, head-KV cleanup,
    the bonus token and the DeltaNet rollback bookkeeping.
- **Found by the 2026-11-12 read of `mtp/`** (`tests/cpu_backend/mtp.rs` still
  calls the public API):
  - **Per-request sampling does not reach the MTP branch.** Since `44aef85b` the
    speculative generators take `req` and poll its cancel latch; the request's
    sampling is still lost (above).
  - **It cannot give output identical to plain decode** beyond the documented
    int8 noise: candidates are computed at `m > 1` where decode uses `m = 1`; a
    qwen35 rollback re-prefills committed rows at another batch size; and at
    `temp > 0` `spec_accept_stochastic` preserves the distribution but consumes
    the RNG in another order, so a seed gives different text.
  - It reports `natural_stop: false` always; a snapshot failure aborts the whole
    generation where the decode loop degrades; its context is sized with no
    `reply_budget` or trained-context clamp; and `mtp_restore_delta`'s callers
    leave `cached` / `written_end` unchanged when a restore fails part-way
    (harmless today: the state is a local dropped on the error).
  - Not read then: `build_mtp_graph`, `build_mtp_draft_chain_graph`,
    `upload_mtp_head_bufs`, `load_mtp_head`.
- **MTP sessions are sized outside the context fit** (2026-11-15, read, not
  run). With MTP on, `generate_mtp_spec_*_timed` sizes the head's K and V cache
  (`MtpHeadSession::build`) and a fresh trunk session (`run_verify` into
  `generate_dense_backend`, which takes `max_ctx` as given) to
  `prompt tokens + max_new + DEFAULT_N_MAX + 8`, per call; `DenseSeamChat`'s MTP
  branch of `generate`, and its warmup, never open the fitted persistent
  session. When the head's allocation is refused, `build` returns the error and
  the request fails, with no fallback to plain decode. The conflict:
  `DenseSeamChat::generate_constrained` always opens the fitted persistent
  session, which the default context sizes to fill VRAM, and keeps it, so a
  later MTP `generate` allocates the trunk session and the head's cache on a
  second `VulkanBackend` (`mtp_vk`) beside it, and a server that answered one
  forced tool call first can have every MTP request refused. The fix belongs to
  the session lifetime (share the persistent session, or drop it before an MTP
  turn), not to the fit (`kv_bytes_estimate_fmt`). Nothing counts the head's own
  copy of the embedding table (`build_embed_chain_buf`) on GPU backends that run
  the fused draft chain either. The trunk estimate also counts one snapshot copy
  that a device with a one-step decode chain (CPU, Metal) never allocates, a
  small over-count on the safe side.
- **Not measured:** the speed MTP would give after either option. mtp.md's only
  figures are the llama.cpp oracle's and the parked rationale's.

### B-MTP-GATE-COPY — the MTP head copies the q+gate output apart (2026-12-24)

`emit_attention` (`crates/infr-llama/src/mtp/graph.rs`) splits `qg` into `q` and
`gate_a` with one `Op::CopyStrided` per head and half, and `QkNormRope` and
`GatedAct` read the copies. The trunk's `emit_attention`
(`seam/runner/attention.rs`) reads `qg` in place (`x_stride`, `gate_stride`,
`gate_block_width`). Doing the same in the head is a possible small speed gain
for drafting, unmeasured. Read in the code, not timed. It needs the head's
logits compared on each backend.

### B152 — smaller findings from the 2026-11-12 CPU and seam reads (2026-11-12)

- **Suspected:** in `vulkan_moe_binder` a paged MoE layer whose expert bank does
  not arrive as `WBytes::Mmap` falls through to a full resident upload after the
  pager already budgeted for it. Not established whether any architecture hands
  over a non-mmap bank.
- **Suspected, low:** `turbo.rs` `quantize_block` stores `grp_norm / recon_norm`
  as f16, which overflows to infinity for a group whose L2 norm exceeds the f16
  range; and `dequant_prefix_orig` zero-fills when the length is not a multiple
  of its group (only a `debug_assert` on the write side).
- `pool.rs`: a panic payload whose own `Drop` panics would kill a worker and
  leave `run` spinning; `seq`, `cursor`, `done` and `n_tasks` share a cache line
  (B95).
- CPU kernels not compared with a reference: `turbo.rs` (llama.cpp's checkout
  has no counterpart).

### B153 — cargo 1.100's unused-dependency warnings (2026-11-13)

Rust 1.100 (local on the Windows box on 2026-11-13; CI was still on 1.99.1 the
day before) turned on `cargo::unused_dependencies`, and its clippy found
`needless_range_loop` and `duplicate_attributes` sites, fixed the same day.
These manifest warnings are left, since they do not fail `-D warnings`:

- `infr-prof` in `infr-core` (an optional dependency, used only behind the
  `profile` feature) was reported only by `cargo clippy -p infr-core`, not by a
  `--workspace` run, so its use presumably hangs on a feature another crate
  turns on (not rechecked; `bytemuck` is no longer a dependency of `infr-core`).

### B155 — Vulkan streamed prefill and the default decode GEMV, 2026-11-13 read (2026-11-13)

A read-only pass over the Vulkan code the coverage list had as unread
(`streamed_prefill_gemm`, since folded into `quant_linear`
(`adapter/linear_route/quantized.rs`), `native_sg_choice`, `native_rm_choice`,
the `native_gemm_fma.comp` body, the mmq shader headers). Nothing was built or
run by it. The `native_gemv_rm_v2` finding was re-read at its site afterwards;
the rest is the reviewer's account.

- **Streamed quantised Linear routing: what is still unverified.** Since
  2026-11-15 resident and streamed quantised Linears share `quant_linear` (plan
  08 step 4), so the earlier divergences (`INFR_NO_GEMM_WARP`, the per-row GEMV
  at small m) are gone; the opt-in tiers a streamed slot skips are in B193.
  Verified on `Vulkan0` and `Vulkan1` by `tests/streamed_nc_gemm.rs`. Not
  verified: Intel Arc; a device without int8 dot (the fma arm only); a whole
  streamed model with bf16 weights. A non-coopmat grid past the x limit no
  longer leaves the tiled GEMM (plan 13 S9: it takes `dispatch_wide`'s split,
  covered by `nc_gemm_split_grid_matches_unsplit` at a lowered split point); no
  grid past the real limit has been dispatched on a GPU.
- **Correctness, conditional, confirmed by re-reading:
  `native_gemv_rm_v2.comp`'s `VARIANT_REG` sizes `reg_part` for subgroups of at
  least 16** (`THREADS / 16u` slots, written by `gl_SubgroupID`), and
  `Recorder::linear_native_rm_v2_at` builds it with `VulkanBackend::kernel`,
  which pins no subgroup size. `gemv.variant` defaults to `reg`, so this is the
  default single-row Q4_K decode GEMV. On a device whose default subgroup size
  is below 16 the write is out of bounds. No such device is known to pass
  backend init (which demands a pinnable 32), so this is a latent assumption,
  and the kernel also ignores `caps.sg_pref`. Building it with
  `kernel_sg(..., self.sgp())` changes the subgroup size the default decode
  kernel runs at on AMD, so it needs a decode measurement first.
- **Suspected, not established:** `native_rm_choice`'s doc says large GEMVs stay
  on RM=1, while `rm_maxout` defaults to `usize::MAX`; the RM kernel is
  described as bit-identical, so this is a performance question at most.
  `native_gemm_mmq_nvfp4.comp`'s `ue4m3` uses `exp2()`, which GLSL does not
  require to be exact.
- **Tests that cover no production code** (reviewer's account):
  `deltanet_shared_capacity_boundaries`, the `routing_rejects_*` tests and most
  of `integrated_routing_and_bank_layout` in `tests/gemm_bench.rs`;
  `selected_profile_invariants` and `required_timing_rejects_incomplete_samples`
  in `tests/moe_id_gemv_real_dims.rs`. Nothing unit-tests the decisions of
  `native_sg_choice` or `native_rm_choice`, and the recorder's ignored GPU tests
  that need f16 coopmat print `skip:` and pass on a device without it.
- Read with nothing found: `streamed_prefill_gemm` (since removed),
  `native_sg_choice`, `native_rm_choice`, the `native_gemm_fma.comp` body, and
  the header blocks of the mmq shaders (not diffed against a llama.cpp
  checkout). Not reached: `matmul_native_off`, `matmul_native_splitk`,
  `matmul_native_f16a`, `matmul_native_f32a`, `dispatch_gemv_chunked`, and the
  ignored GPU test bodies in `recorder/recorder_tests/`.

### B156 — pager survey leftovers: MoE touch costs, test-only GPU pager surface, MoE DRAM policy (2026-11-13)

Findings of the 2026-11-13 pager survey (`docs/plan/06-pager-eviction.md`, "What
the survey found") that are not fixed, each re-read at its site on 2026-11-13;
what is inference is said.

- **Split-path ids are not deduplicated.** On a small-m `MoeFfn` with an absent
  expert, `execute_paged_moe` (`adapter/paged_moe.rs`) downloads the router's
  ids buffer and passes all `rows × n_used` entries to `stage_and_window` as
  they are. A repeated expert is a same-batch VRAM hit (`moe_tier_parity`'s
  `a_repeated_expert_is_staged_once` pins that it reaches the host tier once),
  but each repeat is still a `Pager::touch` and counts as a hit in
  `paging.stats`, so the hit rate on that path is inflated by repeats. Only rows
  above one can repeat an expert (one row's top-k is distinct — inferred from
  top-k, not checked in the router shader). Listed with the plan's small items.
- **A wholly resident layer's experts all rank as used, routed or not.** The
  cost is gone (`all_resident` and `touch_all_hits` are one call per layer and
  role: a block group in `Pager`, `pager::groups`), but the policy was kept on
  purpose: a group touch is defined as an MRU touch of every member in id order,
  and the recorded Qwen3-30B-A3B runs (18 GB and 4 GB/12 GB budgets) make
  identical eviction decisions before and after. So after a fast-path token
  every expert of the layer ranks above anything used earlier, in id order, and
  a miss that reaches such a layer takes its lowest-numbered expert, not its
  least-routed one. Ranking by routed use needs the routed ids on the host — the
  readback the fast path exists to avoid — or a usage record the GPU writes and
  the host reads later, off the critical path. Needs a decision, after a `sim`
  comparison on an almost-resident trace whether any other ranking misses less
  there; none was run.
- **The fast path still copies a LUT window per layer and role per token.**
  `lut_window` writes `n_expert` words into the tape (512 B per layer and role
  on Qwen3-30B-A3B) even when nothing in the layer moved. Considered and
  declined for now: reusing an earlier window would need a per-group residency
  generation plus knowing that the tape region still holds it — the tape cursor
  starts at zero for every `execute_static` call and resets at every
  `sync_stream`, so a window outlives neither. Not measured on its own.
- **`GpuPager::ensure_resident` (test-only) does not roll back a failed
  upload.** `Pager::touch` admits the block before `vk.upload` and
  `copy_into_slot` run, and an error from either leaves it resident (and now
  counted in its group) with no bytes and no LUT entry. The production paths go
  through `fill_or_roll_back`; only the paged-kernel parity fixtures call this.
- **`HostPager::fill` clones the block descriptor on every call.** The first
  thing its loop does under the lock is `inner.descs.get(&id).cloned()`, a heap
  copy of the extent list, before the resident check — so hits pay it too.
  `fill` serves the dense host tier and the arena-less (unified-memory) MoE
  tier. Listed with the plan's small items.
- **Test-only GPU pager surface: `GpuPager::ensure_resident`, `flush_lut`,
  `lut_buffer` and the device LUT.** No production path calls them (the MoE
  execution path reads the LUT tape), but they are how the paged-kernel parity
  binaries fill an arena: `grid_mmq_parity`, `moe_id_gemv_new_formats_parity`,
  `moe_mmq_fp4_parity`, `moe_mmq_q2_0_parity`, `nc_gemm_parity`,
  `pager_gemv_multi_parity`, `pager_gemv_parity`, `pager_mmq_parity`. Deleting
  them means porting each fixture to `touch_staged` under a recorder plus a tape
  window. Meanwhile every `GpuPager` allocates and seeds a device LUT of
  `n_blocks` words that production never reads, and `MoePagerSession::lut` has
  no caller at all.
- **The MoE DRAM tier sees only VRAM misses, and what that costs is not
  measured.** Experts that keep hitting in VRAM age out of DRAM. That frees DRAM
  for experts VRAM does not hold, but an expert hot for a long stretch and then
  evicted from VRAM may have left DRAM too, so its next miss reads the disk
  (`docs/internals/disk-streaming.md` §3.6). Which misses less depends on the
  routing trace; the plan's two-tier simulator is the instrument. One data
  point, from `infr run` on Qwen3-30B-A3B-Q4_K_M (7900 XTX, `paging.cache=4g`,
  `paging.dram=1g`, greedy, 32 tokens): the host tier, smaller than VRAM there,
  had no hits at all. A DRAM tier smaller than the VRAM arena may buy nothing
  for MoE; whether auto-sizing should skip it in that case is open.
- **`docs/internals/disk-streaming.md` §3.5 describes a fault-injecting
  in-memory `BlockIo` in `infr-testkit`; none exists.** The tests that inject
  read failures define their own (`hostpager.rs`'s `FakeIo`, `moe_tier_parity`'s
  `BankIo`, `dense_tier_parity`'s `FaultIo`). A shared one is worth building
  when a fourth copy would be needed.

### Review coverage as of 2026-11-12

Eight further read-only passes on 2026-11-12 went through what the earlier
reviews had listed as unread. Each pass reported its own coverage; none built or
ran anything. Their findings are B146–B152, each saying what was confirmed at
its site and what is a reviewer's inference. What has now been read in full,
beyond the 2026-11-11 list:

- **infr-vulkan:** every `lower_op` arm with the recorder methods it calls;
  `tp.rs`, `tp_allreduce.rs`, `tp_sem.rs`, `p2p.rs`, `ep.rs`, `pipeline.rs`,
  `linear.rs`, `vkext.rs`, the non-test part of `caps.rs`; the logic of
  `build.rs` (its several-hundred-entry build list was checked by script).
- **Shaders:** every in-shader weight decoder against `ggml-quants.c`; the mmq,
  i8cm / f8cm, MLA, lightning-indexer, MoE, DeltaNet, turbo, KV store / quant /
  dequant, sampler, softmax and layernorm bodies; the flash, partial, decode,
  nc_fa, ktile and `attn_kv` attention kernels.
- **infr-llama:** every graph emitter in `seam/runner/` against its llama.cpp
  builder; `seam/mod.rs`, `seam/model.rs`, `seam/sc.rs`, `seam/dsv4_plan.rs`;
  most of `mtp/`.
- **infr-cpu:** every kernel family in `kernels/` across its SIMD tiers against
  `ggml-quants.c`; `turbo.rs`; `pool.rs`.
- **infr-core:** `iquant_grids.rs` (compared with `ggml-common.h` by script,
  element by element) and `config/manifest.rs`.
- **infr-cli, infr-hub, infr-chat, infr-plat:** production code in full.
- **infr-metal:** `pcache_blob.rs`, `profile.rs`, `common.metal`, the weight
  decoders, the GEMV / GEMM bodies, the KV writers and dequant kernels, the
  attention kernels, the sampler stages, `moe.metal`, `rope_ffn.metal`,
  `embed_gather.metal`.

Still not read by any pass, stated as a gap:

- **Tests, mostly.** The test code was swept for specific patterns and partly
  read. Not read end to end: most of `infr-metal/tests/parity/` and
  `kernel_names.rs`; the non-ignored host tests in
  `infr-vulkan/tests/ gemm_bench.rs` and `moe_id_gemv_real_dims.rs`; most of
  `tests/synthetic_deepseek2/`; the bodies of the non-ignored `seam_op_parity`
  tests; `seam/runner/runner_tests/`, the test modules of
  `seam/session_state.rs`, and `recorder/recorder_tests/`;
  `infr-hub/src/testhttp.rs`; `infr-plat`'s Windows-job native tests; the
  infr-server tests beyond a grep.
- **Vulkan:** `matmul_native_off`, `matmul_native_splitk`, `matmul_native_f16a`,
  `matmul_native_f32a` and `dispatch_gemv_chunked` (what this list named before
  was read on 2026-11-13; see B155).
- **Metal:** the first f16 / f32 writers in `kv_cache.metal`, the `topk_mask`
  and lightning-indexer tail of `attention.metal`, the rest of
  `elementwise_norms.metal`, the DeltaNet recurrence in `deltanet.metal`.
- **infr-llama:** the MTP graph builders and head loader; the DiffusionGemma
  emitters against an actual reference (the fork checkout is not on the dev
  machine).
- **References that could not be checked:** NVFP4, Q2_0 and the I2S layout in
  `infr-gguf` (no reference to hand); `turbo.rs` (llama.cpp has no counterpart);
  the 331 llama.cpp commits between the pin the docs name and the checkout
  (B-DSHW-PULL).
- **Nothing was run on:** an Intel or NVIDIA GPU, a multi-GPU world beyond
  opening one, or a Metal device outside CI. Windows was run on 2026-11-13 (the
  `infr-vulkan` and `infr-llama` selections with `--include-ignored`; the
  multi-GPU tests' gap is in B148).

### B157 — SmolLM3 decodes without the record-once replay (2026-11-13)

**Tag:** vulkan · metal · seam · performance

The replay gate in `generate_dense_backend`
(`crates/infr-llama/src/seam/runner/decode.rs`) no longer carries correctness:
after compiling the position-0 decode plan the runner asks
`Backend::decode_replay_ready` and takes the per-token path on a "no", and the
graph is marked `Graph::replay_only`, which Vulkan, Metal and CPU refuse to run
in a way that would read its baked positions. The gate's `mirror_admits` terms
are now only a way to skip building a plan that would be refused. What is left:

- **SmolLM3 still decodes per token on Vulkan**, recording each token's graph
  statically (`gpu_seam_smollm3_decode_records_no_replay` asserts it records no
  replay). Seen on 2026-11-13 on a busy machine, not a measurement: 217 tok/s
  decode on Vulkan0 and 11 tok/s on Vulkan1 (`infr bench -p 0 -n 64`), against
  780 and 55 for Qwen3-0.6B. Closing it needs either a `_dyn` twin for the
  standalone f16→f16 `WriteKv` (the K write a NoPE layer makes) or a fuse that
  writes the cast K straight into the cache the way `plan_kv_write` does for
  rope → `WriteKv`. llama4's rope layers have the same need, for their L2-normed
  K. Then drop the `c.no_rope_step == 0` / `!c.llama4` gate terms.
- **Metal's answer is not run on Metal.** `decode_replay_ready` there is true
  when the tape replays the plan (`replay_capable`) or the static walk takes
  every position from the bound positions buffer
  (`policy::static_walk_live_positions` in `crates/infr-metal/src/policy.rs`, an
  exhaustive `match` over `Op` that is unit-tested on every OS through
  `crates/infr-metal/tests/policy.rs`). The rest (`static_walk_live`,
  `refuse_replay_only`, the `execute_graph` / `execute_graph_chain` checks) was
  cross-linted for `aarch64-apple-darwin` only; no Metal device has executed it.
  The predicate's per-op decisions were read off the walk's arms in `exec.rs`
  (`dynpos` overriding single-row `WriteKv` / `Attention`, `Rope` loading its
  positions per execute, `QkNormRope` reading the bound buffer), not observed on
  a device.

### B158 — chat-template renders: what still differs from Python Jinja2 and llama.cpp (2026-11-13)

**Tag:** chat · correctness

Recorded in `docs/server.md`, "Chat templates".

What is left:

- **Known gaps against Python** (rows in `KNOWN_GAPS`):
  - `~` on a float: minijinja concatenates with its own `Display`
    (`ops::string_concat`), which has no hook, and a float cannot be wrapped the
    way the request's lists and dicts are, since it must stay a number. Outside
    `1e-4 <= |x| < 1e16` it comes out in fixed notation, `nan` as `NaN`, and a
    tie rounds up (Rust's `{}`). Reached by GigaChat3 / 3.1 and functionary v3.2
    (`docs/server.md`, "Chat templates"). A list or dict the template builds
    itself (`'x' ~ [1, 'a']`) is also written JSON-style; no checked template
    does that.
  - minijinja has no tuple and no range type: `(1, 2)`, `dictsort`, `items` and
    `range(3)` print as lists.
  - A float in a `str.format` field with a spec but no type (`{:>20}`) gets
    minijinja's six-digit `%g`; only an argument that meets nothing but
    spec-less fields is converted first (`crates/infr-chat/src/pyformat.rs`).
  - `'%r' | format`, `'{!r}'` and `'{!s}'` are refused by minijinja's formatter.
  - An unassigned code point (Unicode category Cn) inside a container is written
    raw; Python escapes it (`is_printable` in `crates/infr-chat/src/pystr.rs`
    covers every other non-printable category, checked against every such
    character in Python's Unicode 17.0 table).
  - A list or dict the template builds (`tools.l | list`, a slice, `+`,
    `dict(...)`) is minijinja's own value: `~` writes it JSON-style
    (`["string", "null"]`), while the request's lists and dicts print as
    Python's. No checked template concatenates one.
  - `capitalize` upper-cases the first character where Python title-cases it:
    `'ß'` gives `SS` (Python `Ss`), `'ǆ'` gives `Ǆ` (Python `ǅ`). The standard
    library has no titlecase mapping, and a hand-written table was declined.
  - `is sequence`: minijinja's `map` gives a list (Python an iterator: false)
    and its slice a lazy iterable (Python a list: true), so those two answer the
    other way round. `reverse` matches.
  - minijinja's formatter applies some specs its own way: `'{:,}'.format(false)`
    gives `False` (Python formats the integer, `0`) and `'{:.3}'.format(5)`
    gives `5` (Python refuses a precision on an integer).
- **Tools and messages are passed as the request wrote them.** llama-server
  rebuilds each tool as `{type, function: {name, description, parameters}}`
  (`common_chat_tools_parse_oaicompat` then
  `common_chat_tools_to_json_oaicompat` in `common/chat.cpp`): other keys
  dropped, `description` filled with `""`, keys in that order. infr hands the
  request's `tools` to the template as they came, so a request with other keys
  or another key order prints a different tool block. Messages are built as
  `role, content, reasoning_content, name, tool_call_id, tool_calls` there and
  `role, content, tool_calls, tool_call_id, name` in `message_to_json`, which
  shows only in a template that `tojson`s a whole message (none of the cached
  ones). Read in the code, not rendered. A tool-call `arguments` string that is
  not JSON stays a string in infr (`parse_oai_tool_calls` in `infr-server`);
  llama.cpp refuses it for templates that take object arguments.

### B159 — SmolLM3's tool definitions are dropped silently (2026-11-13)

**Tag:** chat · tools

`render_template` (`crates/infr-chat/src/template.rs`) passes tool definitions
as `tools`. SmolLM3's template reads `xml_tools` and `python_tools` and never
`tools`, so a request with tools renders exactly as one without them, and the
model is never told they exist. Nothing errors.

llama.cpp does the same: nothing in `common/` names `xml_tools` or
`python_tools`, and no specialized handler matches SmolLM3, so its own render of
a tools request (checked through `test-chat-template` with the common path) also
has no tool block. Mapping `tools` to `xml_tools` would therefore depart from
the reference, and is more than a variable:

- The template prints each tool with `tool | string`, Python's `str(dict)` in HF
  (single quotes). infr's `string` filter now writes that (B158), checked by
  rendering this template with `xml_tools` set to a tools list.
- The template has no `tool_calls` branch for assistant messages, so a replayed
  call is lost from history; tool results go through its `tool` role branch.
- Replies come as `<tool_call>{"name": …, "arguments": …}</tool_call>`, the
  Hermes shape `parse_hermes_tool_calls` reads; not run against SmolLM3 output.

Options: refuse tools for a template that names `xml_tools` but not `tools` (an
honest error), or build the mapping with those three pieces and a test against
an HF render.

### B160 — deepseek2 loader: what the reference-parity fixes did not reach (2026-11-13)

**Tag:** deepseek · config

`Config::from_gguf` now ignores `rope.scaling.yarn_beta_fast` / `_slow` for
`deepseek2` and `deepseek32`, picks sigmoid for an absent `expert_gating_func`
on GLM 4.7 Lite's shape, and refuses `deepseek32.expert_gating_func = 0`, as
llama.cpp's loaders do (for the last: llama.cpp keeps the 0 and `build_moe_ffn`
in `llama-graph.cpp` hits `GGML_ABORT` on it, so it cannot run such a file
either). Covered by config tests on synthetic fixtures only. No real `deepseek2`
GGUF is cached here, so none of it was run end to end. Left:

- **GLM 4.7 Lite files converted with MTP are refused at load.** llama.cpp's
  converter (`Glm4MoeLiteModel` in `conversion/glm.py`, arch `deepseek2`) writes
  `nextn_predict_layers` and counts those layers in `block_count` unless run
  with `--no-mtp` (or the HF config has no `num_nextn_predict_layers`). infr
  refuses `nextn_predict_layers` on `deepseek2` (only qwen35 and `deepseek32`
  handle the split), so only `--no-mtp` or older conversions reach the new
  gating rule. llama.cpp applies the rule to the trunk depth, loads the NextN
  layers with `TENSOR_SKIP` unless MTP is requested (`nextn_flags` in
  `llama-model.cpp`), and its text-generation graph runs only the trunk
  (`il < n_layer` in `deepseek2.cpp`). Supporting these files for plain
  generation therefore looks like what infr already does for `deepseek32`: split
  the trunk off and skip the NextN blocks. A small follow-up slice, not started;
  read in the code, not run.
- **YaRN betas in real files.** Converters do write them for `deepseek2` files:
  `set_mistral_config` (`conversion/mistral.py`, used by `MistralMoeModel` on
  arch `deepseek2`) writes the Mistral `yarn.beta` / `yarn.alpha`, and
  `TextModel.set_gguf_parameters` (`conversion/base.py`) writes HF
  `rope_scaling.beta_fast` / `beta_slow` when present. So files with non-default
  values plausibly exist, and infr now follows llama.cpp in ignoring them.
  Whether that matches the HF reference implementation of those models (which
  presumably uses the config's values) was not checked.

### B165 — the slot-indexed pager: what step 2 left (2026-11-13)

**Tag:** pager · **Needs:** nothing; records

`infr_core::pager::Pager` now keeps its state by slot with recency as a linked
list (`docs/plan/06-pager-eviction.md`, step 2). Checked against the old
implementation, kept as `pager::reference`, by a differential test; what that
does not cover, and what was decided:

- **What was decided, and behaviour that may surprise:** recorded in
  `docs/internals/disk-streaming.md`, "1.4 The slot-indexed `Pager`: decisions
  and surprises".
- **Not verified:** the Vulkan pager parity tests and the paged MoE seam tests
  ran on the RX 7900 XTX only, not on the integrated GPU;
  `gpu_seam_paged_moe_matches_scout_oracle` passed in 0.018 s by returning at
  its `need_model!` check: no Llama-4-Scout file is in the local cache. The 18
  GB end-to-end configuration was not rerun. B164's anomaly (`infr-core`'s build
  of the old pager ran ~1.5× slower than the same source built alone) no longer
  reproduces with the new code; its cause was never identified.

### B166 — the chat route never adds a BOS outside the chat template, whatever `add_bos_token` says (2026-11-13)

**Tag:** chat · tokenizer · **Needs:** a decision on honouring `add_bos_token`

**The rule, read in the code:** the chat route and `infr run` add a BOS only
where the template writes one. `SeamModel::encode` calls
`Tokenizer::encode(text, false)`, which adds no special token, and `render_core`
(`crates/infr-chat/src/template.rs`) hands the BOS to the chat template only as
the `bos_token` variable, so a chat prompt starts with a BOS exactly when the
template writes one, for every model. Raw `/v1/completions` follows
`tokenizer.ggml.add_bos_token` (`OaiRenderer::with_bos`,
`crates/infr-llama/src/chat/renderer.rs`). `infr bench --workload text`
tokenizes through `SeamModel::bench_text`, which calls `encode`, so it gets no
BOS whatever `add_bos_token` says. llama.cpp prepends the BOS whenever the file
sets `add_bos_token`. There is no ERNIE-specific rule in either engine; for
ERNIE 4.5, infr matching the reference on the chat route is a consequence of
that general policy, not of a check.

**The open question is the general policy on the chat route:** a model whose
template omits `{{ bos_token }}` and whose reference relies on the tokenizer
adding it would lose its BOS in infr. None of the cached families was checked
for that. The options are to honour `add_bos_token` (then
`unsloth/ERNIE-4.5-0.3B-PT-GGUF`, whose flag is `true`, regresses to llama.cpp's
behaviour unless its flag is overridden), or to keep the template-only rule and
record it as deliberate. The ERNIE 4.5 measurement is in `docs/server.md`,
"Tokenization".

**Related, not verified:** Baidu's `tokenizer_config.json` for ERNIE-4.5-0.3B-PT
has `add_prefix_space: false`. The converter writes `add_space_prefix` from that
key (`Ernie4_5Model.set_vocab` in `conversion/ernie.py`), but the unsloth 0.3B
GGUF carries no `tokenizer.ggml.add_space_prefix`, so both llama.cpp and infr
prefix a space (the tokenizer test pins llama.cpp's ids). Whether the Hugging
Face tokenizer agrees was not checked.

**Open on `/v1/completions`:** `with_bos` differs from llama.cpp's
`llama_vocab::load` defaults: without the key it adds a BOS only for `llama`
(SentencePiece), where llama.cpp also defaults it on for the `llama-bpe` group
(Llama 3, Falcon3, LFM2, ...), `tekken`, `chameleon` and `bert`; and llama.cpp
forces it on for the `gemma4` pre-tokenizer even when the key says `false`.
Verified by reading `with_bos` (2026-12-07, tokenization review).

### B167 — CPU goldens the CI job does not run (2026-11-13)

**Tag:** tests · ci

The `cpu-goldens` CI job downloads Gemma 3 1B, Qwen3 0.6B and Qwen3.5 0.8B
(Q4_K_M) only, so these goldens run only on a machine that has their files. To
run one in CI: add its file to that job's download list, bump the cache key and
drop the `#[ignore]`; one hash serves every platform (`internals/math.md`). The
cost is cache space (B204).

- `cpu_golden_smollm3` (`#[ignore]`d): `unsloth/SmolLM3-3B-GGUF`
  `SmolLM3-3B-Q4_K_M.gguf`, about 1.9 GB. Plain `Op::Rope` (SmolLM3's path) is
  reached by no CI golden.
- `cpu_golden_ernie4_5` and `ernie4_5_tokenizes_as_llama_cpp` (`#[ignore]`d):
  `unsloth/ERNIE-4.5-0.3B-PT-GGUF` `ERNIE-4.5-0.3B-PT-Q4_K_M.gguf`, 240645600
  bytes.
- `cpu_golden_lfm3` and every LFM3 GPU test (model-gated):
  `LiquidAI/LFM3-1.7B-GGUF` `LFM3-1.7B-Q4_K_M.gguf`, 1099627808 bytes. The
  synthetic LFM3 tests (`synthetic_lfm3.rs`, `seam::runner`'s
  `lfm3_divergent_turn_matches_a_fresh_slot` /
  `lfm3_extending_turn_matches_a_fresh_prefill`) do run in CI.
- The MoE goldens, `cpu_golden_qwen3moe` and `cpu_golden_ernie4_5_moe` (the
  21B-A3B): each gives the same hash on Windows and under WSL (ERNIE 2026-11-14,
  `qwen3moe` 2026-11-19), but ERNIE's file is 13331015456 bytes, not a download
  for the job. So `Op::MoeFfn`'s stages (the packed expert tiles, the down-stage
  scatter, the `dot_n` f32 router) are reached by no CI golden; closing that
  takes a small MoE GGUF in the job.
- **`QWEN3_QUANT_GOLDEN`** (`cpu_golden_qwen3_quant_*`, one test per row) skips
  a row whose file is not cached, and that is how three rows went stale unseen
  (all eight were re-checked on 2026-11-19, Windows and WSL agreeing). The job
  caches only Q4_K_M, so CI runs that one row; the other seven (3.8 GB in all)
  run only where their files are. A skipped row's test prints that it skipped.
  Closing it means caching the seven files in CI or accepting a local-only
  check.

### B169 — the llama.cpp logit oracle passes an ERNIE 4.5 with permuted Q/K (2026-11-13)

**Tag:** tests · oracle

`cpu_prefill_matches_llama_debug_dump` scores infr against a `llama-debug` dump
on mutual top-5 containment and a probability cosine above 0.7, floors set for
DeepSeek's quantized noise. With `ernie4_5` mutated to permute its Q/K rows, the
F16 story-prompt comparison still passed (probability cosine 0.9992, shared
top-5 4/5) while the max absolute logit difference it now prints went from
0.0057 to 4.27. So a green run of this test does not show an arch is right; the
printed max difference does, read against the F16 figures below (`llama-debug`
dumps, llama.cpp `5676dfbe0`, max |Δlogit| and shared top-5 with llama.cpp:
`The capital of France is` 0.0037351847, 5/5; `北京是中国的首都，它的历史`
0.004545212, 5/5; `Once upon a time, … there lived` 0.0057168007, 5/5; on Q4_K_M
the same two short prompts give 1.1721492, 3/5 and 0.9078784, 4/5, the size of
llama.cpp's own CPU against Vulkan spread on that file). Making it a check needs
per-file floors (an F16 dump can be held to about 0.01, a Q4_K_M one cannot:
llama.cpp's own CPU and Vulkan differ by 1.2 on ERNIE 4.5 0.3B Q4_K_M).

### B170 — Jinja behaviour that differs from Python and is not text conversion (2026-11-13)

**Tag:** chat · correctness

Found by the Python oracle table (B158, `crates/infr-chat/tests/jinja2_text.rs`,
the last group of `KNOWN_GAPS`) and the llama.cpp template corpus; each was
rendered through Python Jinja2 3.1.6 and infr. `{% break %}` / `{% continue %}`
(minijinja's `loop_controls` feature) and `is iterable` / `is sequence` were
fixed; these were not, and none is reached by a cached template:

- **Unary minus binds tighter than attribute access**: minijinja parses `-v.i`
  as `(-v).i` and refuses it; Python gives `-(v.i)`. `-(v.i)` works.
- **`2 ** -1` is refused** (Python `0.5`); **`1 / 0` prints `inf`** (Python
  raises); **`1 < nan` is true** (Python false; `nan < 1` and `nan == nan` are
  false in both).
- **`'abc' | float` and `'abc' | int` are refused** (Jinja2 returns the default,
  `0.0` / `0`).
- **`round` rounds half away from zero** (`2.5 | round` is `3.0`; Python's
  `round` gives `2.0`) and takes no `method` argument (`round(0, 'floor')` is
  refused). `replace` takes no `count` argument.
- **`center`, `wordcount` and `striptags` do not exist** (minijinja-contrib has
  `wordcount`, `striptags`, `truncate` and `wordwrap`, but `build_env` does not
  add them); `true | indent(2)` renders `True` where Python raises.
- **Iterating none is an empty loop** in minijinja; Python raises. Cohere
  command-r-plus and Hermes 2 Pro / 3 tool-use iterate `tools` and so render in
  infr for a conversation without tools, where Hugging Face refuses.

### B187 — `{% generation %}` as `{% with %}` is looser than Jinja2 in a macro-only corner (2026-11-14)

**Tag:** chat · compatibility · **Needs:** nothing now

`rewrite_generation_tags` (`crates/infr-chat/src/generation.rs`) compiles the
tag as `{% with %}`. transformers parses the body into a `CallBlock`, a macro
body, so three things differ, none of which a template that renders on Hugging
Face can show:

- `{% break %}` / `{% continue %}` directly inside the tag inside a loop: Jinja2
  raises a syntax error ("outside loop"); minijinja's `parse_with_block` keeps
  the loop state, so infr accepts it.
- `caller`, `varargs` and `kwargs` read inside the tag are the body macro's own
  in Jinja2 (`{}` / `()` at top level, "No caller defined"); under `with` they
  are the enclosing macro's or undefined.
- A tag written with non-ASCII whitespace before `%}` (a no-break space) is
  accepted by Jinja2 and refused by infr with "takes no arguments"; minijinja
  without its `unicode` feature refuses such whitespace in any block.

Evidence: the Jinja2 side was run (3.1.6, the oracle's environment); the
minijinja side was read in its parser, not run. The unit tests' expected strings
in `generation.rs` are hand-written constants checked once against Jinja2, not
rows the oracle regenerates; moving them into the `jinja2_text.json` fixture
would stop them drifting. The corpus counts under B158 come from a scratch
harness over llama.cpp's templates that is not checked in.

### B-DEPS-MAJORS-WAITING — new major versions held back at the 0.5.0 cut (2026-12-07)

**Tag:** deps

`cargo update --verbose --dry-run` at the 0.5.0 cut lists these as behind their
latest release by a major (or, below 1.0, a minor) step; each is its own change,
not part of a cut: `axum` 0.7.9 → 0.8.9, `dirs` 5.0.1 → 7.0.0, `indicatif`
0.17.11 → 0.18.6, `minijinja` and `minijinja-contrib` 2.24.0 → 3.1.0 (below),
`reqwest` 0.12.28 → 0.13.5, `sha2` 0.10.9 → 0.11.3, `syn` 2.0.119 → 3.0.10
(pulled by proc-macro crates, not ours to move), `tokenizers` 0.20.4 → 0.23.2,
`toml` 0.8.23 → 1.2.3 and `windows` 0.58.0 → 0.101.0. None was read for what it
breaks. The same update added a fifth `windows-sys` (0.101.0, through `clap`'s
`anstream` and `anstyle-*`); the older copies are pinned inside other crates, so
nothing in our manifests removes them. Re-checked at the `0.6.0` cut
(2026-12-11): the same ten major updates remain waiting (`syn` is also a direct
dependency of `crates/infr-prof/Cargo.toml`), and `cargo update` resolved
`gpu-allocator 0.28.0`'s Windows dependency to `windows 0.62.2` alongside
`infr-plat`'s `0.58.0`. Re-checked at the `0.8.0` cut (2026-12-14):
`cargo update` locked 0 packages, and the same major updates remain waiting.
`generic-array` 0.14.7 → 0.14.9 is also held back, a patch release pinned by a
transitive dependency (which one was not checked).

**minijinja 3.x, before porting.** `build_env`
(`crates/infr-chat/src/template.rs`) wraps several of minijinja's filters by
their signatures (`indent`, `format`, `batch`, `slice`, the string filters), and
the Python text rules lean on `Value::is_kwargs`, `Kwargs::args` / `peek`, the
formatter hook (`pystr.rs`, `pyformat.rs`) and on wrapping a `DynObject` to
replace only its `render` (`pyvalue.rs`). Check whether 3.x gives `~` a hook or
tuples a type: either would close a B158 gap. A way to register a statement
would also let the source rewrite that compiles `{% generation %}` as
`{% with %}` (`crates/infr-chat/src/generation.rs`) go. 3.x was not read.

### B173 — what the CPU backend still leaves on dense prefill and decode (2026-11-14, re-measured 2026-11-15)

**Tag:** perf · cpu

On 2026-11-15 (CHANGELOG: pool threads kept off each other's SMT siblings, the
decode Q4_K/Q6_K dot rewrite, blocked prefill attention) Windows CPU pp512 is
level with llama.cpp on Qwen3-1.7B and LFM3-1.7B Q4_K_M and decode is within
about 6%. What is left, from `INFR_PROF_OPS=1` on one warm pp512 forward of the
final build, 16 threads:

- **Attention.** A register-blocked q·k tile (several queries against several
  keys, each dot keeping `dot`'s eight-lane FMA order so the result stays
  bit-identical) is the untried next step; what did not help is in
  `perf/cpu.md`, "Considered and declined, prefill and thread placement".
- **Decode**: Qwen3-1.7B's tg128 against llama.cpp, and the single-threaded
  comparison, are in `perf/cpu.md`. The gap is in scaling past 8 threads; not
  profiled further. Candidates: the per-op handoff (about 480 ops per token),
  the serial ops between the GEMVs, and the activation quantization the q/k/v
  and gate/up Linears each redo on the same input (`quantize_q8` measured 1.27
  us per 2048-element row, so at most a fraction of a millisecond per token).
- **A fresh process's first forward pays the mmap page-in**: Windows gets no
  `WillNeed` hint (the `madvise` in `map_file` is `cfg(unix)`); whether
  `PrefetchVirtualMemory` maps pages in or only reads them into the standby list
  (the file is already cached on a re-run, so the second would not help) was not
  tested.
- **Thread placement is Windows only.** The spin pool's threads select CPU sets
  naming one logical processor per allowed core
  (`infr_plat::cpu::spread_placement`) when they fit one per core. Linux and
  macOS have no placement in `infr_plat::cpu`, so the OS places the pool there;
  whether Linux has the same SMT placement problem was not measured (B76). Not
  measured or not verified:
  - A hybrid part. The fastest-class preference is unit-tested only, and whether
    the default thread count should be the P-cores alone there (it counts every
    allowed core, so an 8P+16E part gets 24 threads, of which the E-cores may
    slow a spin-waiting pool) is unmeasured.
  - More than 64 logical processors. On Windows 11 a process's threads span
    every group, yet `process_mask` (in `infr_plat::cpu`) reads
    `GetProcessAffinityMask` and `GetProcessGroupAffinity`; if the latter
    reports a single group (the primary one) and the former a non-zero mask for
    it, as the documentation suggests for a process not yet spread over groups,
    `physical_cores` and every placement would be confined to that one group. A
    suspicion from the documentation, untested.
  - Job objects with CPU-set limits, and CPU sets the OS flags Allocated or
    Parked (the flags byte of each record is not read). Untested; a placement
    the OS refuses fails safe (one warning, the OS's placement).
  - Work outside the spin pool: `SpinPool::run`'s rayon fallback (another job
    holds the pool, or `kernels.cpu.spinpool = false`) runs on rayon threads,
    which get no placement. The MoE expert fan-out runs on the spin pool
    (checked: that fallback is the only rayon use left in `infr-cpu` outside
    tests).
  - A process started with default CPU sets (left alone by design).
- **Ideas not tried**: quantizing a shared input once for the Q, K and V Linears
  (and gate/up); building MoE stage C's activations from tiles of the o-major
  gate/up block, which it now reads with stride `count`; a vectorized Q6_K pack
  expansion (`q6k_pack_group_into` is scalar bit-fiddling, paid per call per
  group); a 16-row by 4-token GEMM tile (one activation broadcast feeding two
  weight vectors) for the packed K-quant GEMM.

### B174 — the loose MoE prefill comparison passes a Vulkan router that ignores the bias (2026-11-14)

**Tag:** tests · moe

`gpu_seam_matches_cpu_ernie4_5_moe` scores the Vulkan prefill against the CPU in
the recipe's loose MoE form (mutual top-5, a cosine floor). Run against the
`moe_topk.comp` from before the softmax-plus-bias fix — which, on this model,
routes as if the bias were absent — it still passed: cosine 0.9976271849367727
and max |Δlogit| 0.813328 against 0.9986429426009094 and 0.5761112 with the fix.
The token test on a margin-checked prompt
(`gpu_seam_matches_cpu_ernie4_5_moe_tokens`) is what failed ("one, two, three,
…" against "1. One\n2. Two\n…"). So for a MoE port the loose form shows the
graph is wired, and only a token comparison on a prompt with measured leads
shows the router picks the reference's experts.
`docs/models/adding-an-architecture.md`'s step 3 says only the loose form for
MoE; adding the token test to it is the change. Not done here because the recipe
is shared text the next port should decide on.

### B175 — llama.cpp's ERNIE 4.5 MoE loader and graph disagree on layer kinds for an interleave step above 1 (2026-11-14)

**Tag:** moe · reference

`llama_model_ernie4_5::load_arch_tensors` (`src/models/ernie4-5.cpp`) creates
MoE tensors on every layer from `leading_dense_block_count` on, whatever
`interleave_moe_layer_step` says, while the graph (`ernie4-5-moe.cpp`) runs a
layer as MoE only when it is past the lead AND `(il + 1) % step == 0`. With a
step above 1 a file cannot satisfy both: the loader wants expert tensors on the
off-step layers, the graph then runs them dense with tensors it never created.
infr follows the graph (`Config::is_moe_layer`, and `ernie4_5_moe_tensors`
expects dense FFN tensors off the step and refuses MoE tensors there). Every
ERNIE 4.5 MoE file seen has step 1 (the 21B-A3B Q4_K_M), where the two agree.
Not checked: which layout Baidu's checkpoints or the converter would produce for
a step above 1, or what the Hugging Face modelling code does. Revisit if such a
file appears.

### B177 — the CPU f32 expert dot keeps hand-written Q4_K/Q5_K/Q6_K/Q8_0 decoders beside `factor_block` (2026-11-14)

**Tag:** perf · cpu · duplication

`dequant_row::decode_span` decodes Q4_K, Q5_K, Q6_K and Q8_0 through its own
`q4k_block`/`q5k_block`/`q6k_block`/`q8_0_block`, which repeat the bit layouts
`infr_gguf::dequant::factor_block` owns; the other six affine formats go through
`factor_block` + `expand_factored` (the decode `bytes_to_f32` uses). Routing the
four through the shared pair was tried and measured slower; the figures are in
`perf/cpu.md`, and the microbenchmark did not account for the whole production
gap. The cause was not found. The duplication is held by
`decode_span_matches_bytes_to_f32_bitwise` and the two dot tests, which compare
every format bit for bit against `bytes_to_f32`. Closing it means finding what
the shared form costs in the multi-threaded expert GEMM (a profile of
`expert_gemm_range` on both builds) and making `factor_q4_k`, `factor_q5_k`,
`factor_q6_k` and `factor_q8_0` as cheap as the hand-written ones, then deleting
the four copies.

### B178 — codebook and fp4 expert banks still dequantize per row through `bytes_to_f32` on CPU decode (2026-11-14)

**Tag:** perf · cpu · moe

`dequant_row::dequant_dot_rows` decodes only the formats with a factored form.
Every other dtype — the IQ and TQ quants, MXFP4 (gpt-oss's expert banks), NVFP4,
Q2_0 — still takes `dot(&bytes_to_f32(row, dt), x)` per weight row per routed
expert on a single-token MoE step, the allocation-heavy path behind the decode
slowdown before the affine formats moved off it (the figure is in
`perf/cpu.md`). Not measured on a model in those formats (none is cached on the
Windows box). The fix is the same shape: a per-block f32 decode into a stack
span from the codebook decoders `dequant_codebook` already has, held bit for bit
against `bytes_to_f32`.

### B179 — what keeping one CPU backend per model left (2026-11-15)

**Tag:** perf · cpu · design

Since 2026-11-15 a `SeamModel` keeps a `seam::CpuResident` (backend, paged
store, bound weights) between CPU generations (`generate_cpu`,
`generate_cpu_constrained`, `generate_cpu_ids`, `bench`). Left as it was, or not
verified:

- **The spin pool is still built per generation.** A pool kept across requests
  prefilled ERNIE-4.5-21B-A3B Q4_K_M about 10% slower (three interleaved rounds,
  six warm requests each, prompt ms: kept 208.9-222.8, 197.4-212.7, 205.0-219.0;
  pool rebuilt per request 178.0-207.3, 183.5-200.9, 184.1-207.5; whole backend
  rebuilt 184.4-199.7, 182.7-200.1, 185.2-201.9), spread over every op in the
  per-op profile rather than one kernel. So each generation ends with
  `CpuBackend::release_pool`. Why a long-lived pool is slower was not found;
  Windows thread scheduling of long-parked workers is a guess. Fixing it would
  save the pool spawn per request, which was not separately measured.
- **The repack cache's gain is unmeasured.** It only serves models with a fused
  `ffn_gate_up_exps` (gemma4 26B-A4B, Diffusion-Gemma), none of which is on the
  Windows box. It now lives as long as the model, bounded by
  `kernels.cpu.repack_mib` (default 4096 MiB) and never evicted, so an idle
  model holds up to that much; before, it was freed at the end of each request.
- **Memory held while idle.** Everything the resident holds now stays allocated
  between requests: the paged store's arena (`paging.dram`), which is what makes
  it a cache; every weight the loader rewrote into owned memory instead of
  mapping it (BitNet i2_s dequantized to f16, qwen2's NEOX-permuted q/k,
  deepseek2's `attn_k_b`/`attn_v_b` expanded to f32, f16 or bf16 conv weights
  widened to f32); and the backend's `weight_cache` (the dequantized norm
  weights). Under automatic paging (`paging.dram` unset), both whether to page
  at all and the arena's size are decided once, from the host memory available
  at the model's first CPU generation.
- **No way to drop a model's resident short of dropping the model.** It matters
  in a mixed process: a model loaded with `paging.dram` that runs a CPU oracle
  through `generate_cpu_ids` beside its GPU sessions keeps that CPU arena for
  the model's life. Nothing in the tree does this outside tests, so no API was
  added; a `SeamModel` method that empties the slot (when no generation has the
  resident out) would be the fix, and is small.
- **A second generation while another holds the resident** opens its own and
  drops it at the end, never putting it back, since it was sized while the
  model's own was still allocated (its arena may be smaller, or absent).
- **`paging.stats` counts are cumulative** since the model's first CPU
  generation, not per request.
- **Still per call**: `generate_cpu_reference` (a reference-mode backend, the
  oracle path), the CPU MTP path (`mtp::backends`), the `verify_dense_cpu`
  family, and the overflow generation above (with its own paged arena if
  `paging.dram` asks for one, as every generation did before). `infr serve`
  serialises CPU requests behind one lock, so that last case does not arise
  there.
- **Pool placement** is computed on the thread that builds the pool, now the
  thread of each generation as before, so nothing changed there.

### B181 — the Diffusion-Gemma Q6_K lm_head now packs per call instead of from a session cache (2026-11-14)

**Tag:** perf · cpu · unverified

The dense Q6_K prefill path packs each 8-row group into a per-thread scratch
group per call (`repack::q6k_pack_and_gemm_group`); the session-long Q6_K pack
cache it replaced (`q6k_pack_for`, ~740 MB for gemma's tied 262k-row lm_head)
was removed, because at the time every other CPU path built its backend per
request and the cache cost a full rebuild per call. Since 2026-11-15 the plain
CPU generations keep one backend per model (`seam::CpuResident`, B179), so a
pack cache would now survive between requests there too, at its full size held
for the model's life. For the Diffusion-Gemma session, which keeps its backend,
the cache had been built once; now each denoise step pays one pack pass over the
lm_head (a pass the step's GEMM over all canvas rows shares). Not measured: no
Diffusion-Gemma model is on the Windows box. If a measurement shows a loss, a
per-backend pack keyed as before is the fix, bounded like `repack_cache`.

### B183 — what CI exercises of the CPU prefill paths depends on the runner's CPU (2026-11-14)

**Tag:** tests · ci · cpu

The packed K-quant GEMM (`repack::q4k_pack_and_gemm_group` /
`q6k_pack_and_gemm_group`, behind `linear_packed_ok` and `expert_gemm_range`'s
VNNI arm) only runs on a CPU with AVX-512BW and AVX-512 VNNI; elsewhere the same
ops take the per-row batch kernels (`vec_dot_q*k_batch`, and
`vec_dot_q4k_batch8` for Q4_K 8-row tiles). The workflow does not pin a CPU, so
whether a run of `.github/workflows/ci.yml` exercises the packed path depends on
the hardware GitHub assigns, and nothing in the logs says which. What each job
covers:

- the `linux`, `windows` and `macos` jobs (`cargo nextest run --workspace`):
  `linear_prefill_matches_the_single_token_kernels_bitwise`
  (exec/linear_tests.rs) and
  `expert_gemm_range_matches_the_single_token_kernels_bitwise`
  (moe/gemm_tests.rs) run on every host and compare whatever route it takes
  against the single-token kernels, on both sides of
  `repack::packed_min_tokens`. The packed-only tests
  (`linear_packed_matches_the_single_token_kernels_bitwise`,
  `q4k_pack_gemm_bit_identical_to_scalar`,
  `q6k_pack_gemm_bit_identical_to_batch`) print a `SKIP` line and pass without
  VNNI. macOS (aarch64) compiles none of the packed code. Since 2026-11-17
  `tests/linear_batch_identity.rs` holds every weight dtype's prefill
  `Op::Linear` to its one-row bits on the host's own route, and
  `kernels::batch_tier_tests` calls the tier kernels directly for each
  one-row/batch pairing an x86_64 host can dispatch (scalar, AVX2, AVX-512BW
  without VNNI, VNNI), skipping the tiers the runner lacks: a runner with
  AVX-512 VNNI covers every pairing an AVX2-only or AVX-512-without-VNNI host
  would run, and any x86_64 runner covers the scalar and (with AVX2) AVX2 ones.
  The packed GEMM still needs a VNNI runner.
- `cargo test (CPU goldens, real models)` (ubuntu, release,
  `--test cpu_backend`): its multi-token prompts run prefill `Op::Linear` on
  Q4_K/Q6_K weights (packed with VNNI, per-row without), `QkNormRope`,
  `Attention` (the `dot_n` scoring) and the buffer recycler. Which models it
  downloads, and what no CI golden reaches (`Op::MoeFfn`, plain `Op::Rope`), is
  in B167.

Closing the gap would mean a way to force the per-row route on a VNNI host (or
the packed route's absence) so both are tested on one machine.

### B184 — what still separates Vulkan MoE prefill and decode from llama.cpp on the RX 7900 XTX (2026-11-14)

**Tag:** vulkan · perf · **Blocked on:** nothing; each item is its own slice

The RADV column of this gap is the 2026-12-12 sweep in
`docs/perf/devices/rx7900xtx-radv.md` (run 1): the Qwen3-30B-A3B MoE row is
behind llama.cpp at pp512 (0.94), tg128 (0.88) and tg64@d4k (0.91). The
paragraphs below are the AMD Windows driver's, and the experts' int8 prefill
tier the Windows driver runs is off under RADV (the dense GEMM lost there:
`docs/kernel-tuning.md`, the `gemm_i8cm_kq` RADV paragraph), which is the first
difference to explain in the prefill row.

Measured on the RX 7900 XTX with the AMD Windows driver (not RADV), pp512 / tg,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1` against llama.cpp `5676dfbe0`'s
`GGML_VK_PERF_LOGGER=1`, after the Q6_K expert GEMM, split-K window, router
top-k and router GEMV fixes. ERNIE-4.5-21B-A3B Q4_K_M pp512 device time is 157.5
ms against llama.cpp's 129.4 ms; what is left, largest first:

- **Dense K-quant prefill now runs on int8 coopmat (2026-11-15, CHANGELOG); what
  that slice left:**
  - The GEMM is gated on the AMD proprietary driver (`i8cm_kq_ready`). RADV
    RDNA4 was not measured; the old Q8_0 int8 kernel lost to f16 there
    (`docs/perf/playbook.md`), but that kernel staged a 16-column tile per
    workgroup and is not evidence about this one. Measure there before widening.
    RDNA3 RADV was measured and declined (`docs/kernel-tuning.md`, the
    `gemm_i8cm_kq` RADV paragraph).
  - Q5_0, Q5_1 and MXFP4 have no int8 coopmat build. Q5_0 and Q5_1 prefill
    dequantize into `native_gemm_warp_*`; MXFP4 has no warp build
    (`native_gemm_warp_kernel_name` returns `None` for it). llama.cpp runs all
    of them on the same int8 coopmat MMQ on RDNA3. Each is a weight decode in
    `prefetch` / `store_to_shared` of `native_gemm_i8cm_kq.comp` plus a build.
  - Q8_0 runs on the kq GEMM wherever `gemm_i8cm_kq.enabled` is on (the
    `amd-proprietary-i8cm-kq` row). `native_gemm_i8cm_q8_0.comp` is reached only
    through the `gemm.i8_coopmat_q8` opt-in (off by default, set by no row),
    which wins over the kq tier for Q8_0 in `quant_linear`
    (`adapter/linear_route/coopmat_gemm.rs`). It also carries the
    `INFR_I8_ROW_SCALE` experiment and a `-DSTREAMED` twin, so retiring it means
    moving that experiment first.
  - The MoE expert GEMMs (`native_gemm_mmq_q4k_xp` and siblings, dp4a) do not
    use it; the streamed dense path does since 2026-11-15
    (`internals/disk-streaming.md` §9, step 4). llama.cpp's
    `matmul_id_subgroup_q4_k_q8_1` is the expert analogue.
  - No split-K variant; no tile between the two was tried (the tile figures are
    in `docs/kernel-tuning.md`, the `gemm_i8cm_kq` tile paragraph).
  - Precision: B192 has the measured cost on real text.
  - Q6_K reads `d` and its scale pair as the whole 32-bit word holding them, as
    `native_decode.glsl`'s `ru16` does: for a word-aligned superblock the `d`
    word runs 2 bytes past the superblock's end. That stays in bounds because
    every weight upload is padded to a 4-byte multiple
    (`linear::pad_to_u32_align`): only an odd superblock count ends a buffer on
    a word-aligned last superblock, and its 210-byte tail is then 2 bytes short
    of a word, which the pad fills. The `ql`/`qh` reads end inside the
    superblock.
- **Expert gate/up dp4a GEMM (`native_gemm_mmq_q4k_xp`):** 946.3 us vs 903.8 us
  per call (54 calls), ~2.3 ms per pp512. Small; the Q6_K down that was 3x
  behind is now at parity (1087.5 vs 1071.3 us).
- **Activation quant passes:** `quant_q8_gather` 97.9 us + `quant_q8` 73.2 us
  per MoE layer; llama.cpp's `MUL_MAT_ID` quantizes inside its own pipeline.
- **Decode:** the figures are in `perf/devices/rx7900xtx-amdwin.md`. Per-op the
  id-indexed expert GEMVs are close; per-token device time (no replay) is below
  the wall time, so part of the rest is host/submit side and was not profiled.
  Qwen3-30B-A3B decode per-op is at or below llama.cpp's.
- **Decode, like for like (2026-12-01).** The Qwen3-30B-A3B tg64 d0 gap on the
  XTX stands (`docs/perf/benchmarking.md`), and ERNIE on the RX 9060 XT under
  RADV is in `perf/vulkan-long-context.md`, "ERNIE re-measured". The per-op
  parity above says the remainder is outside the expert GEMVs: profile a whole
  decode token against llama.cpp's, host and submit side included, before
  choosing a kernel.

**Paged decode throughput** is no longer here: the early-submit cadence
(`paging.early_submit_dispatches`) replaced the overlap the accidental watchdog
split used to give, and the measured breakdown of a paged decode step and the
larger options it points to are in `docs/plan/06-pager-eviction.md` ("A paged
decode step, host and GPU" and step 5). What that slice found and left is B185.

**Not re-measured:** the README / `docs/perf/results.md` table, which is a RADV
snapshot.

### B185 — what the paged early-submit slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding `paging.early_submit_dispatches` (`EarlySubmit` in
`adapter/exec.rs`); the measurements are in `docs/plan/06-pager-eviction.md`, "A
paged decode step, host and GPU".

- **The splitter undercounts a paged forward's dispatches.** `execute_static`
  adds to `submitted_dispatches` only the segments its own cut submits and the
  last one; segments submitted by the paged MoE path (`rotate_stream`,
  `sync_stream`) and by dense staging rotations are not counted, while their GPU
  time is in `ForwardClock`'s sum. `submit_cap_from_measurement` therefore sees
  more GPU time per dispatch than there was and, once armed, picks a smaller cap
  than it should: the safe direction, but the cap on a paged iGPU forward is
  tighter than measured. Read in code, not measured. Fix: carry a dispatch count
  on `PagedStream` and add it.
- **The early cadence costs ERNIE-4.5-21B-A3B about 1.5% on the router-readback
  path with nothing evicting** (`paging.cache=20g`, `-p 0 -d 0`: 141.6, 141.5 →
  139.8, 139.1 t/s, interleaved). Qwen3-30B-A3B gains on the same path (116.1,
  117.5 → 120.5, 120.3). That configuration needs a decode with no prefill (a
  prefill of 48 or more tokens makes every layer resident at that budget and
  takes the inline path), so it was left; a cadence that does not restart after
  a drain is the obvious variant to measure.
- **`seed_barrier` at an early cut could not be shown to matter here.**
  Commenting it out left `paged_early_submit` and its bit-identity checks green
  on the RX 7900 XTX (three runs): the AMD Windows driver evidently serializes
  submits on the queue. The barrier stays (it is what the Vulkan spec requires),
  but the tests do not prove it on this hardware; RADV or another vendor might.
- **Paged decode with no prefill at `paging.cache=4g` is far below the same
  budget after a prefill** (Qwen3-30B-A3B 50-52 t/s at `-d 0` against 82 at
  `-d 365`). Not investigated. A guess, unchecked: the host tier starts empty,
  so the decode reads its misses from disk until it fills.

### B186 — what the MoE fill slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding fills (`MoePagerSession::request_fills`, `stage_ready_fills`,
the drain arm of `execute_paged_moe` in `adapter/paged_moe.rs`); the
measurements are in `docs/plan/06-pager-eviction.md`, "Filling a cache that
holds the model".

- **A short decode from no prefill still pays for the fill reads.** At
  `paging.cache=20g`, tg128 with no prefill is about 3% below the build without
  fills on Qwen3-30B-A3B and 2% on ERNIE, and the first fill build was 6% and 5%
  below. Plan 06 pins it on the reader's file reads themselves (the sleep A/B
  and the interleaved figures), and the decode made no demand miss in either
  timed rep, so the reads are not delaying routed misses on the shared handle
  either. What in the reads slows the forward was not found: CPU or cache
  interference of the kernel's buffered-read copy, interrupts, or the file cache
  are all unchecked guesses. Two things to try, both outside the fill code: a
  file handle of the reader's own opened for overlapped or unbuffered I/O (on
  Windows `FileBlockIo` opens `IO_FANOUT` synchronous handles per shard,
  `docs/internals/disk-streaming.md` §3.5), and reading a run of a bank's
  adjacent experts in one call (`HostPager::read` reads one block).
- **Fill throughput is the reader's, and it is slow.** One background thread
  reads one expert at a time; an expert no token routed to was never read, so it
  comes off the drive cold. More reads in flight would shorten that (timings in
  plan 06, "Filling a cache that holds the model"), under the same handle caveat
  as above.
- **Only a cache that holds every expert fills.** Filling a budget that holds
  only the routed set (plan 06, "Filling a cache that holds the model") would
  need a policy for which free slots a fill may take without starving a later
  routed miss; not designed. The GPU-side LUT with a miss flag and redo (plan
  06, step 5) is the general answer for those budgets.
- **The demand gate is per layer and per forward.** A layer requests fills only
  when no expert was missed since its previous call; one miss anywhere cancels
  the queued reads. A decode that keeps missing now and then (a long, varied
  generation from a cold cache) therefore fills slowly. A stricter gate (eight
  whole forwards without a miss before any read) was measured and was not faster
  at tg128 (plan 06), so the softer direction (a miss rate) is the one left
  untried. Because any demand miss cancels every queued fill, a varied
  generation may not start filling until its routed set is nearly warm; the
  end-to-end test (`gpu_seam_paged_moe_fills_until_wholly_resident`) repeats one
  prompt, so it does not show this, and it is unmeasured.
- **`infr run` at `paging.cache=20g` prefills a 9-token prompt in about 6.7 s**
  (Qwen3-30B-A3B, before and after this change alike). Not investigated; likely
  the same cold reads as B185's last item.
- **Not verified:** a model whose expert pools mix slot sizes (UD quants), where
  one role's pool can hold every expert and another's cannot — such layers never
  fill, by `MoePagerSession::fills_layer`, but no test runs one. Throughput was
  measured on the RX 7900 XTX only; the integrated GPU ran the fill tests for
  correctness, not for speed.
- **Test gaps:** no test kills the reader inside a session or a forward (the
  dead-reader path is tested on `FillReader` alone, in `pager/pager_tests.rs`),
  and concurrent forwards on one backend were not reviewed against
  `MoePagerSession::fills_copied`, which frees every staging slot whose
  recording's serial is at most the one just waited. The case to check: a second
  forward on another thread holding a recording with a lower serial that is not
  yet submitted, whose slots that call would free while its copies have still to
  run. Not reviewed.
- **The reader is still joined under the `moe_pager` lock on the rare paths:**
  `end_forward` hands it back to be dropped outside the lock, but turning fills
  off (`MoePagerSession::fills_off`, on a failed fill or a dead reader) and the
  last staged slot of an off session (`release_staged_fills`) drop it in place,
  waiting for a read in progress. Once per session at most; left as is.

### B188 — LFM3 against llama.cpp: CPU closed, Vulkan items left (2026-11-14, profiled 2026-11-15)

**Tag:** perf · lfm3 · **Blocked on:** nothing; what is left is the owed
device-page figures, the Vulkan0 attention and head gate, and the Vulkan1 items
below, each its own slice (the CPU remainder is in B173)

- **Owed to the Windows install's device pages** (`rx7900xtx-amdwin.md`,
  `raphael-amdwin-ddr5-6000-64gb.md`, edited only by that machine); no newer
  LFM3 figure is on either page. Vulkan0, the int8 coopmat K-quant GEMM
  (CHANGELOG): LFM3 pp512 7165.3 / 7045.8 to 12098.1 / 12075.9 t/s against
  llama.cpp's 10172.32. Vulkan1, the register-blocked `native_gemm_dp4a_kq`
  GEMM, `attn_nc_fa` and a four-output int8 decode GEMV at every width
  (2026-11-15, CHANGELOG; three reps interleaved with the previous build against
  `llama-bench`): LFM3-1.7B pp512 236.7-236.8 against 195.95, tg128 26.7 against
  25.27.
- **Vulkan0 pp512 profile** (`INFR_PROF_OPS`, 2 reps): the head-gate GEMV at
  80.8 us per attention layer (after the int8 coopmat GEMM; the 75.3 us per
  layer below is from the profile before it), attention (`attn_flash_warp_bm32`
  275.5 us, `attn_pv_warp` 215.9 us) and the quant passes at 14.7 us each. The
  head-gate projection (2048x16) at m=512 runs as the per-row GEMV
  (`gemv_streamed`, one workgroup per output): 75.3 us per layer on Vulkan0
  against llama.cpp's 3.956 us, 1.25% of device time; 162.6 us per chunk on the
  integrated GPU. No prefill GEMM tiles n below 64, so a fix is a small-n
  kernel, or a padded weight plus a gate stride on `Op::HeadGate` on all three
  backends.
- **Vulkan1 (integrated), open.** The pp512 profile (one rep): LFM3 2.16 s of
  device time, of it the fused gate/up 971.0 ms (10.1 ms per call), `ffn_down`
  250.0 / 243.1 ms (Q6_K / Q4_K), attention 94.2 ms.
  - `native_gemm_dp4a_kq` reaches about 805 GFLOPS on the Qwen3-1.7B gate/up
    shape (2·128·2048·12288 in 8.0 ms); the device's dp4a peak was not measured.
    Untried: nibble-packed Q4_K in shared memory (half the weight reads,
    llama.cpp's layout) and a wider k step with fewer staging registers; the
    larger per-thread tiles lost to register spills (`perf/playbook.md`).
  - Chunks of 64 rows or fewer keep the `native_gemm_mmq_*` tile
    (`gemm.dp4a_kq_min_rows`, `kernel-tuning.md`). The shipped dp4a tile is 128
    tokens by 64 rows; the sweep's 64-token tile was never timed at pp64 or
    below.
  - Saturating against non-saturating dp4a on the RDNA2 iGPU: the one AMD figure
    for the plain form went the other way (gate/up 13.6 to 14.5 ms, Windows
    driver; `perf/playbook.md`), yet `07732677` (2026-12-05) made it the default
    everywhere, measured on the MX550 only. The Raphael amdwin sweep at
    `9c47268e`, which contains it, has Qwen3-1.7B pp512 at 211 t/s against
    231.9-232.0 on 2026-11-15; other commits (`2abeb482`) may explain the drop.
    Under RADV it costs nothing at pp512 or tg128 and 1.8% at pp64
    (`perf/playbook.md`, 2026-12-20). Owed: the same A/B on the Windows install.
    `no_shader_calls_dot_packed_4x8_acc_sat` (`shader_builtin_lint.rs`) now
    rejects the saturating call and no tuning switch picks between the forms, so
    the A/B needs a temporary local build of the saturating form, which cannot
    land as is.
  - The Q6_K lm_head decode is behind: 7.6 ms (LFM3) and 9.0 ms (Qwen3) against
    llama.cpp's 7319.04 and 8460.76 us. llama.cpp runs Q6_K on its dequant GEMV
    on AMD; infr's scalar Q6_K GEMV is far slower there (19.5 ms for the LFM3
    lm_head with `kernels.vulkan.mmv_mw=false`, now `mmv_mw.decode_int8=false`).
  - Not measured: any other non-coopmat GPU. Intel Arc, a discrete RDNA1/RDNA2
    card or anything else without an f16 cooperative matrix takes the dp4a GEMM
    and the new attention unmeasured. The four-output GEMV, gated on
    `Capabilities::integrated`, reaches no discrete GPU but every other
    integrated one (Intel iGPUs, Apple GPUs under MoltenVK), measured on
    neither; small-m prefill (rows 2-8) at `in_f` of 2048 or more takes it too,
    unmeasured.
  - Verify batches past 8 rows take the two-output m16 GEMV build, so on an
    integrated GPU decode and such a verify no longer share a reduction when
    `in_f` is 2048 or more (they already did not below 2048 on any device).
  - `kquant_linear_*_within_int8_bound` (`seam_op_parity`) runs through the
    adapter and so through the dp4a GEMM on this device, but asserts which GEMM
    ran only for the int8 coopmat one; a dp4a counter like `i8cm_kq_counts`
    would make it say so.

### B189 — what the LFM3 phase did not verify (2026-11-14)

**Tag:** tests · lfm3 · metal

- **Only the CPU is scored against llama.cpp in CI.**
  `synthetic_lfm3_cpu_matches_llama_cpp` holds the CPU to a committed llama.cpp
  fixture (`crates/infr-llama/tests/fixtures/synthetic_lfm3_llama_cpp.txt`,
  regenerated by the ignored `synthetic_lfm3_regenerate_llama_cpp_fixture`).
  Vulkan and Metal are compared with the CPU only, and those tests need a GPU.
  The generic oracle (`cpu_prefill_matches_llama_debug_dump`) keeps its
  model-agnostic floors, which pass with the head gate dropped (5.780733) or the
  window pattern ignored (5.19669); its LFM3 sibling
  (`cpu_prefill_matches_llama_debug_dump_lfm3`, bound 0.02) is the check on the
  real file, and runs only where a dump and the F16 file are given.
- **Session tests are text-level on the real model.** An 8-token answer does not
  move when the convolution history is stale or one token off (it reaches six
  tokens back): a no-rewind test like qwen35's passed with the zeroing removed,
  and was not added; `gpu_seam_lfm3_session_extends_past_the_window` (F16)
  catches a wrong history kernel but not a one-token re-feed. The exact-logit
  synthetic tests in `seam::runner` are the guard for the reuse rule.
- **Snapshot resume with a window ring is covered on a chaining GPU only.**
  `lfm3_chain_stopped_early_resumes_past_the_window_vulkan` and
  `lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan` (`seam::runner`,
  synthetic LFM3) skip on a device whose decode chain is one step, which
  includes the integrated GPU here, and on CI, which has no GPU. The ring
  fallback after the recurrent-state arm (a `debug_assert` with a
  zero-and-refill path in release) is unreachable by construction and has no
  test. Multi-GPU (pipeline, tensor-, expert-parallel) refuses LFM3 by its
  recurrent state, as it refuses qwen35.
- **GPU parity tests pass silently without a device, unless one is named.**
  `seam_op_parity/main.rs`'s `gpu()` goes through `infr_testkit::gpu_or_skip`,
  which panics when `INFR_DEV` names a Vulkan device or `INFR_FORCE_WAVE64` is
  set; otherwise it returns `None` when no Vulkan device opens and every case
  returns early as a pass, with nothing on stderr;
  `synthetic_lfm3_vulkan_matches_cpu` and the other `prefill_logits_vulkan`
  tests fail instead. A run on a GPU-less box therefore reports the parity cases
  green. Printing the skip on the harness's stderr (as `with_chain_vulkan` does)
  would at least show it; making an explicit `--run-ignored` run fail without a
  device is the stronger option.
- **Not supported:** the non-causal "d1" variant (`attention.causal = false`) is
  refused at load; `lfm2` / `lfm2moe` are separate archs and were not looked at
  beyond `lfm-base.cpp`, whose short convolution and dense FFN they share.
- **Near tie on the integrated GPU:** at Q4_K_M, the marble-boxes prompt of the
  window-extension test splits at its third token between the integrated GPU's
  fresh 1999-token prefill (" does") and every other path (" marbles": that
  device's own session, the 7900 XTX, CPU production and reference). The same
  device's F16 prefill is within 0.0053259134 of llama.cpp on the 1092-token
  prompt, so the test runs on F16.

### B192 — what int8 prefill activations cost in accuracy (2026-11-15)

**Tag:** vulkan · precision · **Needs:** a decision on the default (the numbers
for it are in `docs/testing/gpu-tolerance.md`, "What int8 prefill activations
cost")

Open: the decision on the default above, whether the int8 cooperative-matrix
K-quant prefill (`gemm_i8cm_kq.enabled`, off in the built-in defaults) stays on
where the `amd-proprietary-i8cm-kq` row turns it on (AMD Windows, outside
RDNA4), given its accuracy cost. The f16 KV cache and flash attention share of
llama.cpp's row was not measured. infr trails llama.cpp on Qwen3-1.7B top-1
(0.9765 against 0.9824; ties on SmolLM3-3B), not looked into.

### B191 — LFM3 shapes infr refuses, and qwen35's f32 conv widening untested (2026-11-15)

**Tag:** lfm3 · qwen35

From the review that found the MTP sizing gap (now in `B-MTP-UNPARK`); not
fixed:

- infr refuses LFM3 files llama.cpp accepts, none of which exists yet: attention
  layers with different nonzero `attention.head_count_kv`, a scalar
  `head_count_kv` (llama.cpp reads it with `get_key_or_arr`), layers that
  disagree on carrying sandwich norms, and an `attention.sliding_window_pattern`
  shorter than the layer count. Each is a refusal at load, not a wrong result.
- The widening of qwen35's `ssm_conv1d` kernel to f32 at load has no qwen35
  test; the LFM3 one (`synthetic_lfm3_vulkan_reads_an_f16_conv_kernel`) covers
  the shared code.

### B193 — what float dense streaming left (2026-11-15)

**Tag:** streaming · plan 05 · **Blocked on:** nothing; each is its own slice

What dense streaming still lacks after phase 08's steps 0 to 4 and 6; the record
is `docs/internals/disk-streaming.md` §9.

- **Step 5, Linear+Add fused for streamed weights**, f16 pairs included:
  `unfuse_streamed_adds` (adapter) drops the fusion in the static path and the
  replay though `Recorder::linear_add_at` and its native and mmv variants take
  an address. Bar: token-identical to resident on a holds-all budget and on an
  evicting one, no regression on the Qwen3-14B evicting shape
  (`docs/internals/disk-streaming.md`, "Prefill order decides what a sweep
  costs").
- **Step 7, only if a gap remains after step 5:** early submit off for the
  static forwards of a session that holds every block, decided by measurement;
  same bar.
- **Not known:** what a barrier that names the transfer stage costs on the AMD
  driver, apart from the per-forward totals; whether address-taking variants
  exist for the multi-weight GEMV route of other vendors' drivers; the Qwen3-14B
  evicting shape (`docs/internals/disk-streaming.md`, "Prefill order decides
  what a sweep costs"), not re-measured (the session was held to models under 4
  GB; a multi-chunk prompt on an evicting cache still runs layer-major, so step
  1 does not touch it, and step 2 removes barriers only on hits).
- **The resident footprint misprices some load-time widenings.**
  `weights::tensor_resident_bytes` counts most dtypes at file bytes (`I2S` and
  `Exl3` aside), but `wload` widens f16/bf16 depthwise conv kernels, deepseek2's
  quantised `attn_k_b`/`attn_v_b` and bf16/f16 `.bias` or norm weights from a
  safetensors directory to f32. Small tensors; the estimate is low by the
  difference.
- **The MTP head's norm widening is unverified at run time.**
  `upload_mtp_head_bufs` (`mtp/weights.rs`) widens a non-F32 norm; only the name
  matcher (`the_norm_matcher_takes_exactly_the_listed_norm_tensors`) is tested.
  Needs a qwen35 MTP GGUF with F16 norms on a GPU backend.
- **The norm guard cannot name the file tensor.**
  `infr_core::graph::check_norm_weights_f32` reports "tensor 17" because `wpush`
  (`seam/runner/weight_order.rs`) declares weights with no label; label them
  there or carry the name in `wspecs`, whose hand-pushed entries for the globals
  would need names too. The loader widens every norm, so the guard is a
  backstop.
- **Replayed streamed decode steps count no pager hits.** No `stage` call, so
  `paging.stats` omits a session's decode; crediting hits needs a counter-only
  entry point on `infr_core::pager::Pager`.
- **Streamed quantised Linears skip four opt-in tiers** (`gemm.cm8`,
  `gemm_f8cm.enabled`, `gemm.i8_coopmat_q8`, `gemm_bf16cm.enabled`) because
  their dispatches bind the resident buffer, so with one on the output is not
  bit-identical to resident (on the default configuration no route differs).
  `_cm8` and BF16CM already compile under `-DSTREAMED` (`native_gemm_warp`'s
  arena reads); `dead_streamed_twin` in `build/main.rs` drops their twins only
  because nothing calls them, so emit them and add `_at` recorder methods. Int8
  Q8_0 has `Recorder::matmul_i8cm_q8_0_at`, compiled for its parity test only;
  its row-scale variant's `_streamed` SPV is built with no `_at` method. fp8
  needs a shader change: `native_gemm_f8cm_q8_0.comp` reads a bound weight. None
  is measured or tested on a streamed weight.
- **Early submit for resident static forwards** (a non-replaying model such as
  SmolLM3) could be worth about 10% decode there (RX 7900 XTX, tg128: 251.3
  streamed against 228.3 resident). Not tried. Evidence:
  `docs/internals/disk-streaming.md` §9, "Checks and measurements not in the
  step results".
- **The paged MoE path still records arena barriers on a hit**
  (`execute_paged_moe` in `adapter/paged_moe.rs`); applying the copies-only rule
  there is a possible later step, not measured.
- **The arena-barrier and replay ordering are checked by output only.** A
  working syncval recipe, checked against `INFR_BARRIER=0`, is still to find.
  Evidence: `docs/internals/disk-streaming.md` §9.
- **Streamed replay under `serve --parallel` rests on the step baton.** A new
  execute site added without the baton would break it silently; nothing checks
  it mechanically. Evidence: `docs/internals/disk-streaming.md` §9.
- **The placement epoch is global to the session.** A placement of a block no
  recording reads still forces a re-record per sequence; a per-block check would
  remove it. Only matters while blocks are first placed.
- **A session whose cache holds every block still reserves the layer-major
  activation** (`stream_layer_major_bytes` / `layer_major_act_bytes` in
  `seam/stream_fit.rs`, `seam/placement.rs`, `ctx * n_embd * 4` bytes), which
  can keep a borderline budget from holding every block. Not measured.
- **Not verified:** a slot placed past 4 GiB of an arena (no test allocates
  one); an f16 or f32 model larger than VRAM under AUTO placement (the f32
  pricing fix is unit-tested only); an f16 `w_off` (refused, as resident); the
  Metal backend (no pager).

### B194 — releasing mapped weights on the discrete GPU: commit charge and what is not released (2026-11-15)

**Tag:** vulkan · memory · **Blocked on:** nothing

- **Commit charge is still about the model's size.** `Private Bytes` of the
  serve processes in `docs/setup.md`, "Windows memory accounting", was 1.9 GB
  (Qwen3-1.7B), 2.7 GB (SmolLM3) and 4.1 GB (LFM3 F16) with a private working
  set of about 0.24 GB in each, with or without the release (same section), so
  it is committed but not resident: most likely the driver's commit for the
  device-local weight allocations. It does not lower available memory, but it
  counts against the commit limit, which is what B75's `os error 1455` (paging
  file too small) runs out of. Not investigated further.
- **Not released:** weights the loader rewrites (`WBytes::Owned`: the qwen2 q/k
  permute, the conv and MLA dequants, BitNet) leave their source pages resident;
  the multi-GPU binders (pipeline, tensor and expert parallel) and MTP's weight
  set do not release; a unified-memory device does not either, where the mapped
  pages are part of `UNIFIED_RESIDENT_FACTOR` and releasing them was not
  measured. macOS and the BSDs answer `Unsupported` (macOS's `MADV_DONTNEED` is
  a priority hint whose effect nothing here can observe).
- **Linux is only CI-verified** (`infr-plat`'s and `infr-gguf`'s unit tests:
  `madvise(MADV_DONTNEED)` and `/proc/self/pagemap`); no model has been run
  there with the release. Linux's `MemAvailable` already counts part of the page
  cache, mapped pages included, so the gain there may be smaller than on
  Windows; not measured.

- **Left from the review of the release (2026-11-16), none a wrong result:**
  `vulkan_moe_binder` builds a `PageReleaser`, and so spawns and joins a thread,
  on every call, including every Diffusion-Gemma denoise step and prefill, where
  it releases nothing (start the thread on the first release instead);
  `release_mapped_pages` warns once per weight on an error, which can be
  hundreds of identical lines per load (warn once per binder); every fresh
  binder releases again, so a CPU resident on the same model re-faults the file
  after each one-shot GPU call, and a re-upload after a state reset reads from
  standby or disk; a tied `token_embd.weight` read by the host gather is
  released and then faulted back whole once.

### B195 — sampling and constrained decoding: what a first full read found (2026-11-15)

**Tag:** sampling · serve · parity · perf · **Evidence:** read from the code and
compared with llama.cpp `5676dfbe0` (`common/common.h`, `src/llama-sampler.cpp`,
`tools/server/server-context.cpp`); nothing was built or run. Earlier passes had
cleared only seed handling, penalty indexing, `StopMatcher` and the GPU sampler
shader bodies.

- **`SpecMetalChat` ignores a request's `temperature` and `seed` without a
  word.** `SeamModel::generate_metal_spec` decodes on the process sampler; since
  `44aef85b` it takes `req`, but reads only its cancel latch and tail flush.
  Fix: reject or log a request with `temperature > 0`. Needs macOS to run. The
  parked MTP paths share the gap (`B-MTP-UNPARK`).
- **What is left of `logit_bias`, `min_p`, `logprobs` and `n`.** `infr serve`
  now applies `logit_bias` (in `Penalties::apply`, ahead of the penalties) and
  `min_p` (in `truncated_softmax`) on the dense seam decode loop, answers
  `n > 1` with a 400, and returns `logprobs` (B-SERVE-COMPLETIONS-LOGPROBS).
  Still open: DiffusionGemma's denoise sampler and `SpecMetalChat` apply
  neither, and now refuse a request carrying either, or a penalty
  (`refuse_seam_only_fields`, a 400) — applying them there is separate work; the
  parked MTP paths read only the process sampler; `infr run` has no `--min-p`,
  which needs a `sampling.min_p` config key, its env and manifest entries and
  the flag, and the GGUF's `general.sampling.min_p` is still ignored (see
  `unapplied_sampling_keys`). Returning several choices is feature work nobody
  has asked for. `sample_from_dist` (MTP's draw over `truncated_dist`, id order
  when `top_p` is 1) keeps the zero-draw shape `sample_logits` was fixed for: a
  uniform of exactly 0 takes the lowest id with any mass. `top_k` is still typed
  `Option<i64>`, so `"top_k": 40.0` or a string is a body-parse 400 that names
  no parameter, where `n` and `top_logprobs` now name theirs. The
  `SpecMetalChat` refusal compiles only on macOS and has not been built or run.
  B137 records what JSON mode (`response_format`) left.
- **MTP's `residual_dist` is quadratic in the support.** `dist_prob` is a linear
  search and `residual_dist` (`seam/model/spec.rs`) calls it per entry, so two
  distributions spanning the vocabulary cost about the square of its size per
  call. A `top_p` of 1 with no top-k always returns the whole support (the old
  sorted path usually did too). Only matters once MTP is un-parked with sampling
  on; index one side by token id.
- **Question, needs a run:** `constrained_step` (`grammar.rs`) resamples the
  whole row, with a new vocabulary-sized vector, each time `try_accept` rejects
  a candidate. The module doc implies the mask and `consume` agree, so
  rejections may never happen; count them on a forced tool call before changing
  anything.

Checked and found right: empty and all-`-inf` rows, a `-inf` token is never
drawn while a finite one exists, the top-p `>=` comparison, request parameter
ranges, and no sampler plan is cached across requests. Not read: MTP and
Diffusion-Gemma sampling, `moe_sample.comp` and the argmax shaders, the
recorder's sampling dispatch, CLI flag validation, and the tokenizer beyond the
streaming detokenizer.

### B196 — `linux-arm-check` runs `check`, not `clippy` (2026-11-16)

**Tag:** ci coverage · **Blocked on:** the first `cfg` that combines aarch64
with Linux, or with not-macOS

Nothing is lost by that today: no `cfg` in `crates/` combines aarch64 with Linux
or with not-macOS, so aarch64 Linux compiles the same code paths that `clippy`
lints on x86_64 Linux and aarch64 macOS. The first aarch64-only arm would be
linted nowhere; switching the job to `cargo-zigbuild clippy` would then cover it
at about the same cost.

### B198 — tests creating a temp file on Windows now and then get "Access is denied" (2026-11-17)

**Tag:** tests · **Kind:** fix landed, not yet seen to hold

Recorded in `docs/testing/ci-matrix.md`, "Temp files on Windows".

**Not covered:** code that builds a path under `std::env::temp_dir()` by hand,
among them `infr-cli`'s sampling and bench scratch files (`main_tests.rs`,
`cmd/bench_tests.rs`, `sampling_defaults_tests.rs`), `infr-core`'s
`kernel_cache` tests, `infr-llama`'s `hf_safetensors` `synthetic_dir`,
`infr-testkit`'s `TempGguf`, the tolerance oracle's refcache support,
`infr-metal`'s `tests/pcache.rs` and `infr-cpu`'s op-hash files
(`grep -rn 'env::temp_dir()' crates` lists every one). None has been seen to
flake; wrap one in `retry_denied` only if it does. Never reproduced, so a green
run says little: if the failure comes back, it now comes after the last attempt,
which says the denial outlasts the backoff, and the next step is a test-owned
directory per test binary.

### B200 — what the CPU `Op::Linear` row-count identity slice left (2026-11-17)

**Tag:** tests · cpu · **Kind:** coverage gaps

What the row-count identity slice left (the slice itself is in
`docs/models/deepseek-v4-prefill.md`, "`Op::Linear` at several rows equals it at
one, on every dtype (2026-11-17)", and Q5_0's one row in
`docs/internals/cpu-activations.md`, "Q5_0 at one row: int8 activations over
f32"):

- **Paths no switch reaches.** The kernel tier is chosen by runtime feature
  detection; `Op::Linear` has no config knob for it, so the op-level test runs
  only the host's own tiers (the kernel test covers the other x86_64 pairings).
  There are no NEON kernels: aarch64 runs the scalar ones, which macOS CI runs
  through both tests. `kernels.cpu.repack_mib` does not reach `Op::Linear` (its
  packed GEMM packs each call into scratch; the repack cache serves `Op::MoeFfn`
  only), so it is not a route to force here. `Op::Linear` has no bias; a bias is
  a separate op and was not part of this check.
- **Not reviewed:** `Op::MoeFfn`'s row-count behaviour beyond what the V4
  fixtures pin (its int8 switch is documented in
  `docs/models/deepseek-v4-prefill.md`), and the paged-weights route into
  `Op::Linear`, which reads the same bytes through another path.

### B202 — what the `infr_core::math` migration (`internals/math.md`, S2) left (2026-11-17)

**Tag:** cpu · determinism · math

- **Decision for the owner: `silu(-inf)` and `gelu_tanh(-inf)` are NaN.** Why
  they are NaN, and the limits, are in `docs/internals/math.md`, "Special values
  and NaN". Returning the limits would touch every SiLU/GELU activation
  (`act_slice`, the gated norms, the short convolution, Metal's `act_fn`, the
  Diffusion-Gemma self-conditioning GELU) and needs the special-value tables in
  `docs/internals/math.md` and `helper_special_values` changed; an `-inf`
  activation input is already a broken forward, so the gain is only that it
  would not turn into NaN there. The GPU shaders compute their own and were not
  checked.
- **`powf` is not proven correctly rounded** (`docs/internals/math.md`, "What it
  guarantees"). Its production uses are RoPE's frequencies (`rope_freqs`, once
  per op) and the pager's Zipf shape; a proof needs a worst-case search over the
  pairs RoPE uses at least.
- **aarch64 is compiled, never run or measured.** CI's macOS job runs the grid
  hashes; the speed of the two-lane NEON path (the baseline tier there) against
  Apple's libm is unknown: run `measure_math_against_std` on a Mac
  (`docs/internals/math.md`).
- **Not migrated to slices (scalar `math` calls, not hot):** the MoE router's
  sqrt-softplus, the hyper-connection sigmoids, DeltaNet's per-head gates,
  `Op::HeadGate` and `MoeSharedExpertAdd` (one sigmoid per head or row), the MLA
  rope's sines and cosines (per query, head and pair) and the Metal backend's
  host fallbacks. (Sinkhorn's softmax does use `exp_sub_slice`.)
- **`docs/testing/synthetic-models.md` still argues that exact-token goldens are
  not portable** (its "Failure mode 2"). The bit-identity phase
  (`internals/math.md`) found the cause of the case it cites (the AVX-512 Q8_0
  kernels, fixed in S4) and the CPU output is now the same on every OS, tier,
  thread count and chunk height tested; the section's advice (logits with
  tolerance, wide-margin weights) still holds for synthetic models, but its
  premise should be rewritten once CI's three systems have run the goldens.
- **What the S2 review checked only by reading.** (What it did run is in
  `docs/internals/math.md`, "What the migration changed in the CPU goldens".)
  These paths were read but no run exercised them: `Op::Softcap`, the
  `Op::Softmax` op, `ArgmaxProb` and MTP, `MoeSharedExpertAdd`, diffusion and
  self-conditioning. The Metal backend's host math was compiled for aarch64,
  never run.
- **A decode `Linear` kernel's per-call time moves between builds that do not
  touch it.** gemma-3-1b's `Linear m=1 1152x6912 Q5_0` took 249-259 µs per call
  in two builds and 280-282 µs in a third (`INFR_PROF_OPS=1`, tg64, two
  interleaved rounds each, 2026-11-17), whose source differed from the second in
  the RoPE frequency cache (the one change on gemma's decode path), the math
  tier switch and its config type, `deltanet_scan` and the pager's Zipf shape:
  enough to move gemma's whole decode about 5%. A review found nothing in those
  changes on the one-row Linear path itself. Two guesses, neither confirmed:
  code placement (alignment of the hot loop), or the cache removing one
  allocation and free per RoPE op, which changes the allocator state and with it
  the address and alignment of the recycled activation buffer the Q5_0 Linear
  reads. Comparing that input's address mod 64 and mod 4096 in the two builds
  would settle the second. It means a decode A/B on this machine can show a few
  percent that belongs to neither side; a per-op profile shows where it lands.
- **`deltanet_scan` gaps a review found, neither reachable today.** Every shape
  in `deltanet_scan_bit_identical_to_serial` has `kd == vd`, so a transposed
  key/value dimension in the indexing would pass (real Qwen3.5 is square too).
  And `rows == 0` or a zero head dimension now panics in `chunks_mut` where the
  old form returned an empty result; the only producer
  (`seam/runner/deltanet.rs`) passes the batch size, and no zero-batch path was
  found.
- **Worth understanding: the int8 path amplifies last-bit differences.** Old
  against new decode logits on Qwen3-0.6B differ by up to about 1.2 absolute (KL
  up to 6e-2), from RoPE values that changed only in the last bit. The presumed
  mechanism is the int8 re-quantization of activations before each `Op::Linear`
  (a last-bit change moves a value across a rounding boundary of the int8 grid,
  a jump of one int8 step), but that is not confirmed. If it is the mechanism,
  it says how numerically sensitive the production int8 path is compared with
  `CpuBackend::reference()`, and a test that measures the amplification (one
  last-bit perturbation, logits distance on both paths) would put a number on
  it. The bit-identity phase's Q8_0 fix (a last-bit change in one kernel's
  summation order) gave the same picture on Qwen3.5-0.8B (measured by the S3/S4
  review, 2026-11-17): before either golden forks, the top logit already differs
  by 0.07 to 0.79 between `origin/main` and the branch; France forks at step 13
  with top-two margins 0.62 and 0.22 on the two sides, the knight story at step
  31 with 0.034 and 0.099. This bears directly on the GPU tolerance gate
  (`testing/gpu-tolerance.md`): a GPU scored against the CPU reference must be
  teacher-forced and judged by distribution-level metrics, not by logit
  differences, which move this much from a last-bit change on the CPU alone.

### B206 — CPU speed from narrower datatypes: what is not int8 yet (2026-11-18)

**Tag:** cpu · perf · **Kind:** queued work, in this order

Quantized weights already run through int8 kernels on x86 (AVX2, AVX-512, VNNI)
with 8-bit activations. Where that is not yet the case, as reported by the S3/S4
work (`internals/math.md`) and not re-read for this entry:

1. **aarch64: most families have no NEON kernel yet.** The `dotprod` tier
   (`kernels/neon.rs`) covers Q4_K, Q6_K and Q8_0, one-row and batch; CI's macOS
   leg holds them to the scalar bits (`tier_tests`, `op_hashes`) and prints
   their speed against scalar (`kbench:` lines); the `macos` job's bench step
   prints the whole model's (`mbench:`). Measured on shared runners on
   2026-11-19 (`docs/internals/math.md`, aarch64, has the tables; the figures
   are in `perf/cpu.md`). **Next for prefill: an aarch64 packed or tiled GEMM**
   for the batch path; that this is where prefill time still is, is an inference
   from the low prefill gain and speed, not a measured profile. Still scalar on
   aarch64, in rough order of use: Q5_K (`Q5_K_M`), the native-32-block batch
   family (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 below 256 wide, IQ4_NL, MXFP4, NVFP4),
   Q3_K, Q2_K, IQ4_XS, the grid and ternary formats, and the f32/f16/bf16 dots.
   Also left: a NEON form of the Q4_K 2- and 8-row tiles (they run the batch
   kernel row by row, so each activation load serves one weight row where the
   AVX-512 tile's serves eight) and of the packed GEMM; an `i8mm` tier (`smmla`
   multiplies 2x8 by 8x2 bytes, a natural fit for the batch tiles, but its
   intrinsics are not stable Rust as of 1.100). **Unresolved: what the batch
   tiles' scale hoist (`b0dbceea`) did to speed.** Across two CI runs on
   different runner sessions, whose scalar baselines differ by 20 to 70%, the
   Q4_K and Q6_K batch ratios rose (2.57 to 3.04, 4.61 to 5.08) and Q8_0's fell
   (1.68 to 1.27); two runs cannot attribute that to the hoist. If the Q8_0
   batch kernel matters, the owed check is a controlled before/after in one
   process: both variants timed side by side, rounds interleaved. Issue 100's
   Mac owner can give quiet-machine figures: the commands in
   `docs/internals/math.md`, aarch64.

### B204 — what S3/S4 (`internals/math.md`: tier, thread and row identity) left (2026-11-17)

**Tag:** cpu · tests · ci · **Kind:** coverage gaps and open items

- **The CI cache is over its limit, so entries evict each other.** The
  repository's Actions cache was at 10.43 GB in 35 entries, all on `main`
  (2026-11-16), and 10.52 GB (`gh api`, 2026-11-17, with the old `-v2` Linux
  models entry still live), against GitHub's default 10 GB; the golden steps add
  about 2.3 GB once `-v2` is evicted. Eviction is least-recently-used, so
  rust-cache entries churn. Each lever needs a decision; nothing is failing:
  - The Windows models entry stores Qwen3-0.6B a second time, beside the smoke
    job's `hf-windows-smoke-qwen3-06b-q4km-v1`; sharing one entry would save
    about 370 MB.
  - The `Swatinem/rust-cache` steps save on pull requests too, except
    `linux-arm-check` and `macos` (`save-if` on `main`). A pull request's entry
    is readable only by that pull request, so each can evict a `main` entry
    every later run would have used;
    `save-if: ${{ github.ref == 'refs/heads/main' }}` would stop that, at the
    cost of a cold second run within a long-lived pull request.
  - `dist`'s setup-zig saves a new Zig cache entry on every run, about 21 MB
    each: the pinned action (v2.2.2) keys it on the run id and attempt.
    `use-cache: false` is safe for what a release contains, since the cache only
    speeds up zig's own builds, but would cost link time on both Linux legs,
    unmeasured. Left alone because it touches the release job.
- **No test stops `CpuBackend::execute` from always taking the uncapped copy.**
  Every tier gives the same bits, so `op_hashes` and the capped goldens would
  still pass. A review confirmed the routing by planting a bit flip in an
  AVX-512 kernel (seen at `avx512` and uncapped, not at `avx2` or `scalar`). The
  missing test: run `execute` under a per-thread tier on a one-thread pool and
  assert the recorded tier. Likewise the uncapped half of `tier_tests` records
  no tier, so an uncapped copy that fell to scalar would be a slowdown no test
  sees.
- **The two interpreter copies decide "AVX-512 is present" differently.** The
  uncapped dispatch checks only `avx512bw`, as before; `SimdTier::Avx512` and
  `capped()` require F, DQ, VL and BW. On a machine that hides DQ or VL (some
  VMs) a ceiling of `avx2` would leave `capped()` false and the uncapped copy
  would still run AVX-512 kernels. Bits are unaffected; using one feature set in
  both costs nothing on a native build.
- **Thread counts: one threshold case does not vary its split.** `op_hashes.rs`
  now has a case past each pool threshold, but the lightning-indexer case splits
  into the same tasks at every thread count (its comment says otherwise). By
  reading, every parallel op partitions outputs and never splits one reduction
  across tasks (`Argmax`, `ArgmaxProb` and the samplers run serially).
- **`mul_add_exact` tests double rounding only in its constructed cases.** A
  random input lands on a halfway trap with probability around 2^-28, so the
  random cases do not test it; infinity and NaN inputs are not tested.
- **The goldens are weak detectors on their own.** A one-bit error planted in a
  Q8_0 batch kernel left the Qwen3 and Qwen3.5 golden tokens unchanged; the
  op-hash suite and the row-identity test caught it.
- **`docs/internals/math.md` groups the synthetic LFM3 row test with heights
  512/7/3/1;** that test uses 64/5/3/1.
- **Not traced: gemma-3-1b decodes faster on native builds** (tg64 about 41 on
  `main` against 45-46 on this work), level on baseline builds. See
  `docs/internals/math.md`.
- **The interpreter is compiled twice.** infr-cpu's release `.text` grew from
  952 KB to 1160 KB with the two copies (833 KB on `main` before the ceiling).
- **The ±0/NaN audit's harmless sites** (`docs/internals/math.md`, "Identity
  across tiers, threads, row counts and architectures"): softmax and attention
  row maxima, the lightning indexer's `d.max(0.0)` ReLU, the SwiGLU clamp's
  `gate.min(limit)`, the int8 quantizers' `|x|` maxima. If one of them is ever
  used for more than an `exp(x - max)` offset or a sum term, revisit it.

### B207 — what the GPU tolerance gate (`testing/gpu-tolerance.md`) cannot see, and left (2026-11-18)

**Tag:** gpu · tests · tolerance · **Kind:** coverage gaps, findings, decisions

`docs/testing/gpu-tolerance.md` describes the gate; `tolerance::table::TABLE`
holds its values. What it leaves:

- **The int8 class only catches gross bugs, and a single mis-scaled block is
  invisible.** An op-level check of each int8 kernel against its own
  decomposition, for every family the tuning table can switch, would close the
  first; only the dequant parity tests cover the second.

Routed-expert (MoE) models:

- **A real MoE row is the owner's decision.** ERNIE-4.5-21B-A3B and
  Qwen3-30B-A3B have no row or gate test. Recommended: keep the default; give a
  real MoE row's Int8 class no routing check and let its Float rows carry the
  routing (4.0e-5 ERNIE, 5.1e-4 Qwen3-30B-A3B, by the 1.5x rule). That needs
  `route_near_tie` settable per class to "not checked", which `Entry` cannot say
  (`None` means "no router"). Alternatives: move MoE models to float kernels
  (cost unmeasured), or take the `experts_hi` leftovers first. Whether the gate
  carries a 13 to 19 GB model (about 39 GB and 50 GB of free host memory on the
  integrated GPU) is the owner's call.
- **`quant_q8.experts_hi` leftovers:** the prefill and decode A/B (commands in
  the doc); the paged expert path (`_xpg`) and other expert formats keep the
  shipped quantizer; the integrated GPU's int8 dense prefill GEMM
  (`nc_gemm_choice`'s `mmq` tile) and the dense decode GEMVs have no outlier
  handling; Windows has run none of it.
- **The float alternatives' decode and prefill cost** was timed once, not in a
  quiet window (`docs/testing/gpu-tolerance.md`, "Cost." in "MoE routing, int8
  against float", with the A/B commands).
- **The CPU production path is far from the reference on both MoE models**
  (forced: 1003 and 1135 selections differ). Next: rerun `cpu_act_quant`'s
  `per_position_against_the_reference` with the router and expert banks
  simulated (`ActEmu::Candidate` reaches them since plan 23 S3b), then decide
  the CPU block size with its speed measured.
- **The routing near tie has no rule for a model that never selects
  differently:** 1.5 times zero is 0, and the first device that differs at a
  real near tie fails. The top-1 near tie has a floor (0.25 nats, 1 nat); a
  selection-score floor would have to be argued per model. Not decided.
- **A paged MoE model cannot be forced:** `execute_paged_moe` refuses
  `expert_ids`.
- **`Op::MoeRoute` repeats the router dispatch choice** at four sites under
  `crates/infr-vulkan/src/adapter/`: `moe_route` (`lower/moe.rs`),
  `route_into_buckets` (`lower/moe/batched.rs`), `small_m_ffn`
  (`lower/moe/small_m.rs`) and `execute_paged_moe` (`paged_moe.rs`); one helper
  would end the drift risk. The one guard,
  `gpu_seam_tolerance_own_routing_is_the_selection_it_runs`, covers the small-m
  f32 branch only.
- **Vulkan reads back the selection, not the scores**
  (`Op::MoeRoute::dst_scores` is refused), so only a CPU run can be a routing
  reference; Metal refuses `Op::MoeRoute`, so a `ForcedOn::Metal` arm needs it
  first.
- **The dual dense-and-MoE layers** (gemma-4 MoE, DiffusionGemma) take a
  supplied selection through `emit_route`: not run, no such model cached.
- **A forced run does not run the path from a router's own pick into its
  experts;** that the two compute the same bits is shown on the synthetic model
  only, not on a batched prefill or quantized expert banks.
- **A 1% scale of one layer's routed down bank is missed** by the synthetic row
  (0.35 of the KL bound, 0.77 of the mean bound on the CPU reference; 1.36 times
  the mean bound on both GPUs). The shared expert is not scaled.
- **Gate and up swapped (e) gives NaN logits on the RX 7900 XTX and finite ones
  on the integrated GPU** (RADV, Qwen3-0.6B): why is not looked into.

gemma-3-1b (rows re-set on RADV 2026-11-23):

- **Windows has not run the new rows.** Owed there: `gpu_seam_tolerance_gemma3`
  on both GPUs, and `measure_gpu_tolerance` for gemma with the three
  `gpu-float-nocoopmat*` configurations, natively and wave64 forced. The one
  older Windows figure that may be of that path, the integrated GPU's Float
  worst of 1.6e-3 (no printed run, the code of 2026-11-18), sets nothing. A run
  outside the row is a finding, not a reason to widen it.
- **The fine row's gap to (d) is thin:** a 1% scale of one layer's FFN output is
  1.26 times the KL bound and 2.5 times the first rows' mean bound; (c) is 14
  times over.
- **The Int8 smoke row does not hold at moved prompt ends** (`INFR_TOL_SPLIT`):
  the RX 7900 XTX measures a decode worst KL of 0.618 and 0.70 and a top-1 miss
  at a 1.349-nat margin; the integrated GPU's prefill mean goes over (3.2e-2 to
  4.0e-2). No gate configuration ends a prompt there. Needs a decision:
  re-derive the row with the moved ends in, or first find why those rows are
  that far (is it all activation quantization?).
- **The Int8 row's margins at the gated ends are thin on the integrated GPU:**
  worst KL 1.7, mean KL 1.63 and logit deviation 1.30 times under their bounds
  (the rule asks 2, 2 and 1.5).
- **The coopmat-free runs repeat the Float runs on a device without the tier**
  (the integrated GPU; wave64 forced): gemma's test went from 116 s to 202 s.
  Skip them when the two kernel lists are equal, which
  `gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm` already computes,
  and hold the Float runs to the fine row there.
- **The f16 cooperative-matrix prefill path's accuracy cost is unfixed:**
  gemma's Float runs on the RX 7900 XTX (RADV) measure 1.02e-2 worst KL where
  the f32-operand path measures 7.14e-4. Option: run a prefill's first positions
  through f32-operand kernels; a handful of rows is not reliably enough, it
  costs short-prompt prefill speed, and its size needs the first-rows curve on a
  GPU and more than one prompt. Also not done: the split-K builds against a host
  model, and a planted bug that lives only in a cooperative-matrix GEMM.
- **Why positions 0 to 2 keep every digit with `gemm.dp4a_kq` off is not
  explained** (RADV, `Vulkan1`, Linux; gemma-3's Int8 smoke row, prompt 2: 0.68,
  0.81 and 0.18 unchanged while the decode worst KL goes from 0.180 to 2.17e-2
  and the prefill mean from 1.53e-2 to 5.9e-3).
- **Should every model have a FloatNoCoopmat row?** Only gemma-3 has one. Every
  other model's Float row carries the same f16-operand cost inside its bounds
  (Qwen3-0.6B at 0.31 of its KL bound on the RX 7900 XTX); not measured, and
  three more runs per model in the gate.

What the greedy check leaves (`docs/testing/gpu-tolerance.md`, "The greedy
check"):

- **Lost with the retired tests:** `docs/testing/gpu-tolerance.md`, "What was
  lost with them".
- **The integrated GPU chains nothing** (`Backend::max_decode_chain` is 1
  there), so the chained decode is compared on the RX 7900 XTX alone.
- **A chained step's logits are never read:** an error in the head or argmax of
  a chained step that flips no token is not seen; a forced chain would need to
  read back every step's logits.
- **Not exercised:** the chained sampler (`Op::Sample`, temperature above 0), a
  chain length other than `spec.decode_chain`, KV formats other than f16 and
  coupled q8_0, a session continued from an earlier turn, and every model
  without a gate case.
- **The token rule sees gross bugs only** (`gpu_planted_greedy_tokens`); the
  logit rows of the forced runs catch the rest.
- **The stop rule and the chained count were shown red by throwaway edits,** not
  a committed test; a planted bug for each would make that permanent.
- **A routed-expert model's greedy tokens are not held to the reference** (a run
  on its own routers parts from it at a near tie, which the token rule cannot
  tell from a wrong token); a rule reading the routing along the GPU's own
  tokens is needed. The synthetic MoE is the only gate case, and it does not
  chain; the synthetic models never chain (the embedding is gathered on the
  host).

Other:

- **The `Vulkan1` table rows were set from the pre-2026-11-22 workaround runs**
  (last row of each chunk, submit cap 4); `measure_gpu_tolerance` has not been
  rerun there with the full head to see how much room is left under them.
- **The int8-free check's marker list is typed by hand** (`INT8_KERNEL_MARKERS`
  in `tests/gpu_tolerance.rs`): an int8 kernel named outside it passes unseen. A
  per-kernel "reads int8 activations" fact beside `tuning/classes.rs` would
  close it.
- **The q8_0 KV class sits two orders above the float class** (Qwen3-0.6B worst
  KL about 2e-2 against 4e-5). K=f16 V=turbo3 measured KL 0.34 to 0.37 against
  the CPU running turbo3 (V=q4_0: 0.12 to 0.17), with top-1 flips at 1.3 to 1.6
  nats: check that the GPU and CPU turbo3 codecs agree. No low-bit KV row.
- **Qwen2.5-0.5B's float prefill is twenty times further than the other Qwens'**
  (worst KL 8.1e-4, one top-1 flip; q/k/v biases). Not looked into; no gate row.
- **On the integrated GPU the gate filter leaves out every test named `moe` or
  `ernie`** (`& not (test(moe) | test(ernie))`, doc "Running it"), which drops
  the 240 MB ERNIE-4.5-0.3B and the synthetic MoE cases with the real MoE
  models. `test(moe)` alone would keep the real ones out and let the small ERNIE
  cases back in. Not changed: the filter is the record of what was run.
- **Tests still to convert** (plan 23 S9's registry takes the rest):
  `gpu_seam_matches_cpu_gemma3` goes once `gpu_seam_tolerance_gemma3` has passed
  on the Windows box against the rows re-set under RADV; the models not cached
  on the Linux machine. The doc's retired-tests tables ("The exact and cosine
  GPU tests: what G4 did with each") list the rest.
- **Owed on the Windows box:** the `gpu_seam_tolerance_*` tests on both GPUs
  with the greedy check in them (RADV only so far), and the MoE gate: its row,
  the gate test, the own-routing check and the planted bugs are RADV only.
- **Not covered by the gate:** every real MoE model, KV formats other than f16
  and q8_0, models not cached here (B60's Qwen3.5-MoE and DiffusionGemma), Metal
  (no Apple hardware), and every device but these two.
- **`infr tune check` sees what the gate sees and no more:** a parameter acting
  only in an int8 kernel is judged by the Int8 smoke row; one acting past the
  prompts' depth, in another batch shape, in the chained sampler or at another
  chain length is not exercised. A PASS is not "safe at every shape". B234 has
  what the command itself left out.

### B234 — tolerance rows are keyed by file name: key them by content, and name a hub file without fetching it (2026-11-23)

**Tag:** gpu · tolerance · cli · hub · **Kind:** design gap, needs a decision

`tolerance::table::TABLE` finds a model's rows by its GGUF file name
(`Entry::model`), which is all `infr tune check` and the `gpu_seam_tolerance_*`
tests have to go by. **[read]**

- **A renamed file, or another repository's or quantizer's file under the same
  name, is scored against rows measured on a different file.** What stands in
  the way today: the command prints the row it matched and what the file says of
  itself (`general.architecture`, `general.name`, quantized or float weights,
  tensor count and bytes), and `gate::check_file` refuses a file whose weights
  are float where the model has an Int8 row, or quantized where it has none.
  That is the one fact the rows carry about their file. Two Q4_K_M files of one
  model from two quantizers (different imatrix, different per-tensor formats)
  pass it, and their distances to the CPU reference are not the same.
- **What keying by content would take.** A column per model in the table (not
  per row: a model's rows share a file): the file's identity as measured, for
  example the hub's LFS sha256 of the blob (the cache already names blobs by it,
  so a cached model costs a `readlink`, and a plain path costs a hash of the
  whole file), or a cheaper digest of the tensor directory (names, formats,
  shapes, sizes), which tells quantizers and re-quantizations apart without
  reading the weights and misses a file with the same layout and other values.
  Options: refuse a mismatch; or score it and mark the verdict as "of another
  file". The table's existing rows would need their files' identities read on
  the machines that have them (both GPUs' rows were measured on files from the
  `unsloth`, `LiquidAI` and `Qwen` repositories of `MODELS` in
  `tests/support/forced.rs`; the hashes were not recorded with the
  measurements). Not decided: which identity, and refuse or mark.
- **`infr tune check org/repo:QUANT` downloads the model before it can say there
  is no row**, when the repository is not in the cache. The file name such a
  reference resolves to comes from the hub's file listing (`repo_info` and
  `pick_gguf` in `infr-hub`), which only `infr_hub::pull` reaches, and it
  downloads what it picked. A path, a cached model and an explicit `.gguf`
  selector are refused before any fetch (`name_without_fetching` in
  `crates/infr-cli/src/tune_check.rs`, tested without network). Closing the rest
  takes a public `infr-hub` call that returns the picked file name from the
  listing alone; `infr-hub` was outside the slice that built the command.
- **What `infr tune check` itself left** (2026-11-23;
  `docs/testing/gpu-tolerance.md`, "The command", has the interface and the
  recorded runs):
  - **No measuring mode.** A model with no row is an error. Printing distances
    with no verdict (`--measure`) was left out: without a row there is no class
    to pick the runs by and no near-tie margin to score top-1 at, so it would be
    `measure_gpu_tolerance` rebuilt in the command (every configuration, margins
    at 0, the three-way comparison) rather than a flag. Worth doing when someone
    without a checkout has to set a row.
  - **No op-level families**, which plan 11's first wording gave it (last
    present at `90540239`): they are test binaries of `infr-vulkan`. Plan 10
    (section 3.5) still lists `check [family]` as each family's known-answer
    check at the resolved parameters, a different command under the same name;
    the two need reconciling when plan 10's S5 is taken up (a subcommand
    argument, or another name). Not decided.
  - **No watchdog and no host-memory check**, which the tests have. On an
    integrated GPU a model that does not fit beside the reference in host memory
    is not refused.
  - **Run by hand only on RADV** (both GPUs, Qwen3-0.6B Q4_K_M). No automated
    test runs the command against a GPU: the tests cover its arguments, its
    refusal of a model with no row and its report, and the evaluation under it
    is the gate's. Windows has not run it.
  - **The reference is loaded under the shipped defaults**, apart from the
    configuration under test, so a setting that changes the CPU reference's
    arithmetic (a KV format, or a run-time YaRN under `rope.*`) shows as a
    distance. The `gpu_seam_tolerance_*` tests differ in the rope alone: their
    reference loads under the environment's `INFR_ROPE_*` settings
    (`forced::reference_case`, `docs/testing/gpu-tolerance.md`, "The reference
    cache"), the command's does not. Each run reports the settings its own edit
    wrote over (`gate::overridden`), but a setting given at its default value is
    not listed (the resolved configuration does not say which layer set a
    value), and nothing lists the settings that differ from the defaults and
    were left alone; `tune_hash` and `infr tune show` are how to see the tuning.

### B231 — RADV on RDNA3 runs mostly on the generic Vulkan tuning (2026-11-23)

**Tag:** vulkan · tuning · linux · perf · tests · **Kind:** coverage gap,
measurement to run

`crates/infr-vulkan/src/tuning/table.toml` has MESA_RADV rows for the RDNA4 card
(`attn_flash.force_bm32`, `attn_flash.sg_rows`, `mmv_mw.decode_int8@q4_k`,
`gemm.float_coopmat`, `gemm.coopmat_fresh_acc`, `attn_split.decode_gqa_heads`)
and for the RDNA2 iGPU (`attn_split.rows_x`), and a `device.llc_bytes` row for
each discrete card; on RDNA3 under RADV only `attn_flash.row_own`
(`radv-rdna3-flash-row-own`), `attn_flash.sg_rows` (`radv-rdna3-flash-sg-rows`),
`attn_flash.gqa_fold` (`radv-rdna3-flash-gqa-fold`), `exl3_mmv.fuse_had`
(`radv-rdna3-exl3-fuse-had`), `gemm.float_coopmat`
(`radv-rdna3-float-coopmat-off`) and `logits.decode_row`
(`radv-rx7900xtx-logits-direct`) have rows, so the RX 7900 XTX runs the generic
defaults for the rest (`split_k.scale_by_cu` off, `gemm_i8cm_kq.enabled` off,
the latter measured and declined: `docs/kernel-tuning.md`, the `gemm_i8cm_kq`
RADV paragraph) and the integrated GPU the generic `queue.family`. **[read]**
the table; **[ran]** the kernels a shipped run builds on the RX 7900 XTX under
RADV 26.3.1 hold `native_gemm_warp_*` and no `native_gemm_i8cm_*` (Qwen3-0.6B
and gemma-3-1b, 2026-11-23).

- **Coverage.** The Linux GPU gate never runs `native_gemm_i8cm_kq` through a
  model: on the RX 7900 XTX under RADV the Int8 tolerance configurations prefill
  on the f16 cooperative-matrix GEMMs, as the Float ones do (gemma-3's prefill
  rows are identical in both: `docs/testing/gpu-tolerance.md`, "Running it"), so
  the table's Int8 rows are scored there on int8 decode only. The kernel's own
  tests in `infr-vulkan` still run.
- **Performance.** The rows were measured on the Windows driver; their evidence
  fields give `attn_output` 458 to 302 us for the split-K row and pp512 of
  Qwen3-1.7B from 7580.6 to 11901.5 t/s for the int8 K-quant row. Still
  unmeasured under RADV on RDNA3: `split_k.scale_by_cu` and the decode GQA
  ladder.
- **What a tuning pass on RADV needs:** a quiet window; `infr bench` pp512 and
  tg128 on the models the rows cite, `split_k.scale_by_cu` and the decode GQA
  ladder (on RDNA3) each forced both ways with `INFR_TUNE`, interleaved; the GPU
  gate with the candidate values forced; then rows keyed on the RADV driver name
  with those figures as their source.

### B208 — what the FMA tier (`internals/math.md`, S6) left (2026-11-18)

**Tag:** cpu · perf · tests · **Kind:** coverage gaps and open items

- **A baseline build still trails a native one, outside the f32 dots.** On a
  quiet machine (2026-11-19, twelve paired rounds, `docs/internals/math.md`, the
  FMA tier section) a baseline build of the tier ran Qwen3-1.7B Q4_K_M pp512 at
  90% of the native build (1021.7-1044.8 against 1114.2-1158.2 tok/s),
  gemma-3-1b pp512 at 99%, and decode at 92% (Qwen3-1.7B) and 90% (gemma-3-1b).
  An earlier per-op profile, taken with another agent's test spinning one core,
  put the prefill gap mostly in the int8 `Linear` kernels (2048x6144 Q4_K
  2.63-2.65 ms per call against 2.47-2.53 natively), whose surrounding code the
  compiler autovectorizes with the build's own features. Not investigated
  further.
- **Native reference mode is slower than baseline in the weight decode.**
  Confirmed on the quiet machine: Qwen3-0.6B tg64 in reference mode ran 8.1%
  faster on the baseline build (median paired, 12 of 12 rounds), and the native
  build was as slow before the FMA tier. With reference-mode `Linear` timed in
  two halves (a scratch build), the f32 dot takes the same time on both builds
  and `bytes_to_f32` (the Q4_K / Q6_K row dequantization to f32 it runs per
  weight row, allocating each row) takes 8 to 17% longer natively: the 1024x3072
  Q4_K rows 2.0-2.1 ms against 1.8 ms per call summed over threads, the Q6_K
  output head 115-117 against 106-107 ms. Why the native code generation of
  those decoders is slower is not traced (`dequant_dot_rows`' decoders, below,
  go the other way). Reference mode is the test oracle, so this costs test time,
  not users.
- **The per-op profile does not time reference-mode `Linear`.** Its branch in
  `CpuBackend::execute_with` ends in `continue`, which skips the per-op timer
  (`__t0`) at the end of the loop body, so `INFR_PROF_OPS=1` on a reference run
  shows a device total of a few percent of the wall time and no `Linear` row.
  Recording the time before the `continue` fixes it; not done here.
- **f32 multiply-adds not on the tier.** `seam/sc.rs` (Diffusion-Gemma's host
  self-conditioning: the soft embedding's f16 `mul_add` and the down phase's) is
  in `infr-llama`, which has no SIMD dispatch; putting it on the tier means
  making `kernels::Dots` public from `infr-cpu`. Not measured.
- **`dequant_dot_rows`' FMA copy decodes at baseline.** Its span decoders are
  separate functions, compiled for the build's own target: the Q4_K row took
  0.179 ns per element on the baseline build's FMA tier against 0.115 natively
  (`bench_float_dots`). It serves expert banks without an int8 kernel (Q2_K,
  Q3_K, the codebook formats: the shipped V4-Flash file's banks) and reference
  mode.
- **Short calls still pay a call.** The FMA copies cannot inline into the
  baseline-compiled interpreter: a lone 128-element `dot` took 0.252 ns per
  element against 0.243 natively, `axpy` 0.127 against 0.036. Moving a whole
  op's loop into the FMA compilation would remove it; nothing measured it at the
  op level.
- **Verified only on this AVX-512 Ryzen.** The "AVX2 without FMA or F16C" branch
  (the dots then run the C runtime's `fmaf`) is checked by reading only. The f32
  dots' NaN payloads are not compared (`tier_tests` folds NaN; no input makes
  one); the f16 KV write's NaNs are, exhaustively, and match.
- **Not run: a whole f16-weight model.** No F16 GGUF is cached here; the f16
  dot's gain (native 0.321 to 0.084 ns per element) is from the microbench.

### B229 — review findings on the PR 105 to 107 follow-ups, not yet fixed (2026-11-22)

**Tag:** vulkan · review · **Kind:** findings, not fixed (the session ended)

A reviewer read the follow-up commits on PRs 105 to 107 (B227) and found nothing
that blocked landing them. These were left; each was read in the code by the
reviewer, none was run.

- **Verify batches on the slow class cut at floor 16, unmeasured.** PR 105
  applied 16 to one-row decode only; `uses_decode_floor` extends it to every MTP
  verify batch that reaches split-K, so an RX 580 verify batch under 2048 keys
  runs up to four times the workgroups it did as merged.
- **`attn_combine.comp` changed on every device with no timing.** PR 105's
  rewrite (shared arrays, an extra barrier, batched loads) is ungated. The sum
  order reads unchanged and the goldens pass; no old-against-new timing exists.
- **GPU skips: what the helper does not cover.** Every test that opened a Vulkan
  backend or listed the devices and returned on an error now goes through
  `infr_testkit::gpu_or_skip_noted` or `gpu_devices_or_skip_noted`
  (`gpu_env.rs`), which fail when `INFR_FORCE_WAVE64` is set or `INFR_DEV` names
  a Vulkan device, as `infr_core::config::vulkan_dev_spec` reads it (the
  predicate `resolve_infr_dev_index` is built on, so a bare index or a padded
  value counts). What is left:
  - **Three skip policies, not one.** `tests/bench_support/mod.rs`
    (`unavailable`) skips only on a no-driver or no-device message and fails on
    any other init error, but only when no device is named;
    `tests/work_split_parity.rs` fails when a device is present or named and the
    backend did not open; the testkit helpers skip on any error unless a device
    is named. Unifying them, and classifying "no driver, no device" against a
    real init failure on a present GPU so that the latter fails with no device
    named, is not done. There is no switch that makes a GPU test fail when none
    opens and none is named (`INFR_TEST_REQUIRE_MODELS` is about models only).
  - **A listing does not fail for a missing named device.**
    `VulkanBackend::enumerate_devices` drops the pick error (`.ok()`) and
    returns the list with no device marked `is_default_pick`. The tests that
    list devices are refused in `gpu_devices_or_skip_noted` instead, which
    panics when a Vulkan device is named and none of the listed ones is the
    pick. The production listing is unchanged.
  - **Left as they are, by design.** `resident_room`
    (`infr-llama/tests/cpu_backend/main.rs`) treats a failed listing as "no
    verdict": the load that follows reports the failure itself. `integrated()`
    (`infr-vulkan/tests/work_split_parity.rs`) reads a failed listing as "not
    integrated": the test has already opened its backend through that file's own
    policy.
  - **Not uniform under capture.** The integration tests under `crates/*/tests`
    that already called `gpu_or_skip` still print their own skip line with
    `eprintln!`, which libtest captures on a pass; only the unit tests and
    `interconnect_probe.rs` use the noted helpers. nextest hides a passing
    test's output either way.
  - **Metal:** its tests open the backend with `expect` or `unwrap`; no test
    there returns on a failed open, and no Metal skip helper exists.
- **No host-referenced cover for windowed or canvas split-K spans.**
  `tests/attn_split_host.rs` holds exactly-once scanning against a host
  attention for full-causal spans only, and is ignored;
  `tests/attn_decode_parity.rs` has windowed and ring cases but compares two
  kernel builds. `the_chunks_cover_each_key_once`, which only checked a helper
  of its own, is deleted.
- **The AMD integrated `queue.family` row cannot be limited to Windows.** The
  tuning table's `Match` has no OS field, so an AMD integrated GPU on a Linux
  driver reporting the same driver id would get the compute-only family,
  unmeasured. The row also rests on one integrated GPU.
- **`precise` does not cover every add in the kq_fma kernels.** `hsum`, the
  accumulator adds, the cross-subgroup sum and `subgroupAdd` are undecorated. No
  multiply is uncovered. The per-device parity tests are the guard.
- **Smaller:** the two Q4_K kernels do not spell identical float operations (one
  multiplies by a power of two where the other shifts; equal except at subnormal
  products); the `rule` strings of the tuning parameters in `tuning/families/`
  still spell their defaults' digits beside the constants (the convention of
  every parameter there, left alone), and comments in
  `adapter/lower/attention/route.rs` and `recorder.rs` that spell the split
  policy's numbers were not touched.

### B209 — gemma-3-1b's mid-sequence CPU distance is int8 noise, not outliers (2026-11-18)

**Tag:** cpu · accuracy · **Kind:** finding, needs a decision

Found while fixing the first-token defect (`docs/internals/cpu-activations.md`).
Against the CPU reference, teacher-forced, gemma-3-1b Q4_K_M's production CPU
has single positions at KL 0.40 to 0.67 well past position 0 (its prompts' last
positions; the GPU-tolerance review saw 1.35 at position 13 and 0.97 on another
prompt), while its position 0 is ordinary. Those rows are not outlier rows: they
split the fewest activation blocks of any (`cpu_act_quant`'s
`localise_the_position_0_error` with `INFR_AQ_ROWS`), every op's own error on
them is ordinary, and the distance builds up through the layers (final hidden
state 0.09 to 0.17 relative distance against 0.04 at a quieter row). Simulated
in the reference (`linear_tap::simulate`): int16 activations on the 256-block
weights alone take the worst row from 0.52 to 0.09, on the 32-block weights
alone (gemma's Q5_0 and Q8_0 projections at width 1152) to 0.32, on both to
1e-5. So it is the int8 activations' ordinary rounding on a model that amplifies
it, on both activation paths. Options: 16-element activation scales (simulated
0.14 worst on that prompt, a rewrite of every kernel's epilogue), int16 for the
32-block path only, or accept it as gemma's sensitivity and score gemma's CPU
with a looser tolerance. Not measured: what llama.cpp's CPU gives on the same
rows.

### B210 — the activation split's ratio: speed against margin (2026-11-18)

**Tag:** cpu · accuracy · perf · **Kind:** open, measurement then the owner's
call

`quant::HI_RATIO` is 16. Whether 8 is affordable now that the exact sparse dot
exists is open: it needs a measurement, then the owner's call, since it changes
output bits. At 8 the split is better (ERNIE-4.5-0.3B's position 1 reaches 0.029
against 0.13 at 16) but measured 14 to 17% slower Qwen3-1.7B pp512 in three
disturbed pairs with the one-block kernel calls; it fires on several times as
many blocks, and what that costs with the exact sparse dot is not measured. The
figures and the other ratios are in `docs/internals/cpu-activations.md`,
"Options measured"; the grid formats' sparse dot is B223.

### B211 — the 32-element activation path is not split (2026-11-18)

**Tag:** cpu · accuracy · **Kind:** open

`quantize_q8_32` (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_0, and Q8_0
at a width that is not a multiple of 256) has one scale per 32 elements and no
split. Its blocks are small enough that the first token's outliers cost less
(gemma-3-1b's position 0 is at KL 2e-4 to 7e-4), but its row-0 local error is
still about twice the other rows' (gemma's Q5_0 projections: 1.6e-2 against
8e-3). The same split would apply (a one-block `Q8x32` part per split block).
Not measured on a model whose 32-block weights meet a large first-token outlier.

### B223 — the activation split's sparse dot on the grid formats (2026-11-19)

**Tag:** cpu · perf · **Kind:** open, small

The sparse part's dot (`kernels/hi.rs`, `docs/internals/cpu-activations.md`,
"How a part is dotted") reads only the weight elements at a part's codes for the
K-quants, IQ4_XS, the TQ formats and Q8_0, about 6 ns per part and weight row
against 115 ns for the old one-block kernel call
(`kernels::hi::tests::microbench`, single-threaded). The grid formats (IQ2_S,
IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ1_S, IQ1_M) still expand the part's whole
256-element block (`*_expand_row(blk, 256)`, two allocations and 32 grid
lookups) for each part and weight row, then sum only the codes' groups: 97 to
181 ns against 252 to 292 ns for the old call, so 1.6 to 2.7 times faster,
not 20. A per-group decoder for each grid format (the grid index, signs and
scale of the one 8-element group a code sits in) would bring them in line; it
duplicates each `*_expand_row`'s per-group logic unless those are refactored to
call it, which touches the IQ batch kernels' hot path. Not measured on a model:
no grid-format model is in the bench set.

Also left as it was: a split block still costs `quant::split_off`'s sort of 256
indices in the quantizer (a first-token row with two split blocks, 2048 wide,
6.9 µs against 1.3 for an ordinary row), and the first-token row's parts in the
attention and FFN-in projections each read their weight elements in a pass of
their own on the o-major routes (the packed VNNI GEMM adds them in its group
tasks).

### B224 — measurements that drift with the date or the binary's file (2026-11-19)

**Tag:** cpu · tests · perf · **Kind:** open, protocol

- **Date-stamped chat templates.** `infr-chat`'s `strftime_now` (`template.rs`)
  formats `std::time::SystemTime::now()` through
  `infr_plat::localtime::strftime_local` with no way to fix the clock: no
  parameter, environment variable or test hook, so SmolLM3's dated system block
  makes `cpu_act_quant`'s chat prompts tokenize differently every day (the facts
  are in `docs/internals/cpu-activations.md`, "Speed with the exact sparse
  dot"). Fix: a way to pin the date for tests and measurements (a render option
  or a test-only clock in `infr-chat`), then use it in `cpu_act_quant`; not done
  here, to add no production surface in a CPU slice. gemma-4-E2B's template was
  not checked (not cached here; its golden skips).
- **The binary's file.** Next time, rotate the physical copies between rounds
  (each build as several copies, a different one each round) or take an
  A-against-A pair per build; until then a paired difference under about 1.2% is
  unresolved however many rounds agree. The measurement is in
  `docs/internals/cpu-activations.md`, "Speed with the exact sparse dot".

### B214 — the MoE models' chunk-height identity was not run under WSL (2026-11-18)

**Tag:** cpu · tests · goldens · **Kind:** verification gaps

- Not run under WSL: the MoE models' chunk-height identity
  (`cpu_rows_give_the_same_bits_in_any_chunks`, which loads ERNIE-4.5-21B-A3B
  and Qwen3-30B-A3B one after the other; Windows passed). WSL here has a 30 GB
  limit, and the one 18.6 GB `qwen3moe` run took Windows free memory from 31 GB
  to 14 GB through the VM's file reads; the two in one process were not
  attempted.

### B226 — the work bound (`internals/dispatch.md`): what it leaves out, and what was not verified (2026-11-22)

**Tag:** vulkan · submit · watchdog · **Kind:** coverage gaps, decisions

`crate::work` estimates the GPU time of the heavy prefill dispatches and cuts by
it (`submit.budget_ms`). `internals/dispatch.md`, "S1 and S2, as built and
measured", has the measurements. What it does not do:

- **Kernels that carry no estimate count as free.** Only the kernels the
  recorder passes to `tag_gemm`/`tag_gemm_wide`, and the GEMVs and attention
  that call `work_next` directly (`linear_native_at`, `linear_kq_fma_mrow_nr`,
  `linear_kq_warp_mrow_nr`, `linear_mmv_q2_warp_mrow_mode_at`,
  `attention_prefill_nc_fa`), say what they cost, and only over more than one
  row (`internals/dispatch.md`, "The work model"). The GEMMs with no estimate
  are `matmul_proj_at`, `matmul_bf16cm`, the opt-in `matmul_i8cm_q8_0*` and
  `matmul_f8cm_q8_0*` tiers, and the batched MoE expert GEMM
  (`matmul_mmq_experts`, `matmul_mmq_experts_paged`). So are the multi-row GEMVs
  of the 2-to-16 row band (`native_mmv_mrow*`), every other attention kernel,
  convolutions, the DeltaNet and hyper kernels, MoE routing and scatter,
  gathers, norms and activations. None of the second group was heavy in the
  profiles of `internals/dispatch.md` section 0d; the untagged GEMMs were not
  profiled on a slow device. To add one: tag it where it is recorded, with its
  FLOPs and `work::Split` (`Flat` only if the shader does not read
  `gl_NumWorkGroups`, which `record_dispatch` checks against the SPIR-V), and
  add its kernel to `tests/work_split_parity.rs`.
- **A batched MoE layer is one op with most of its work untagged.** One
  `Op::MoeFfn` records one tagged dispatch (the router GEMV) and expert GEMMs
  with no estimate. The RX 7900 XTX figures (151 ms estimated against 270 to 288
  ms of GPU time, Qwen3-30B-A3B at `-u 1024`) are in `internals/dispatch.md`,
  "S1 and S2, as built and measured"; no work was cut and nothing learned. Not
  run on a slow device.
- **Nothing refuses a kernel that cannot be cut.** If one is ever tagged and
  heavy, a refusal needs a GPU test that produces it.
- **A recording that cannot open submits keeps heavy dispatches whole.** A
  persistent recording (the decode replay tape) and every recording under
  `device.submit_dispatches = 0` record a tagged dispatch as one. No decode
  recording measured here is heavy enough to matter; a batched decode over many
  sequences on a slow device is the case to look at.
- **The estimate follows timestamps around one dispatch, which other dispatches
  can overlap.** A dispatch that started while earlier work was still running
  can read short; the slowest of the last `work::TIMED_WINDOW` samples and the
  gain bound (`work::max_prior_gain`) limit the damage. Not shown: a kernel
  whose every dispatch overlaps a heavier one of another kernel (the probe and
  the barrier left out are in `internals/dispatch.md`, "S1 and S2, as built and
  measured").
- **The dispatch-cap loop still judges a forward the work bound already cut.**
  `observe_forward` divides a forward's whole GPU time by its dispatch count
  (`submit_cap_from_measurement`), heavy dispatches included. On the integrated
  GPU SmolLM3-3B `-u 2048` (802 dispatches, 27.4 to 27.6 s) and `-u 512` with
  `INFR_NO_I8DOT=1` (874 dispatches, 100.4 s) both put the cap on its floor of
  16, so the light dispatches are cut every 16 for the rest of the process: more
  submits than needed, no failure. Feeding the loop the forward's time less its
  estimated work, over its untagged dispatches only, would fix it; not done,
  because the estimate reads about twice the real time on this GPU, so the
  remainder would be negative. A paged forward's dispatch count is also short
  (B185).
- **SmolLM3-3B `-u 2048 -p 2048` on the integrated GPU reads in two states,
  about 76 and about 89 t/s, and which one a run gets is not explained.** To
  separate the binaries on this workload the state has to be found first: memory
  bandwidth taken by another process is the first thing to rule out, since this
  GPU reads its weights from DRAM [I]. The readings are in
  `internals/dispatch.md`, "S1 and S2, as built and measured".
- **`device.submit_dispatches = N` moves where the cap starts, not where it
  ends** (`docs/kernel-tuning.md`, `device.submit_dispatches`). A DECISION for
  the owner: whether an explicit N should instead pin the cap, which would let a
  user raise it past what the measured loop allows, at their own risk now that
  the work bound holds the heavy dispatches. Not changed.
- **The RX 580's limit on the compute ring is not known.** The reasoning (PR
  106's compute-only queue family, amdgpu's `lockup_timeout`) is in
  `internals/dispatch.md`, "0e. The RX 580 on `main`, reported (2026-11-19)";
  the measurement is in B227. The budget still assumes 2 s. Asked on issue 94.
- **A 2 s submit on a fast discrete card was not run.** The 500 ms default
  assumes the RX 7900 XTX is reset at 2 s; the measured resets are the
  integrated GPU's and the reporter's RX 580.
- **Not covered by a test:**
  - `Recorder::rollover`'s `seed_barrier` on a cut dispatch's later submits:
    removing it left every parity test green on the RX 7900 XTX, whose queue
    runs submits in order (the same non-proof as in B185). Kept because Vulkan
    requires it.
  - The dispatch count of the pipelined path, which was read off the debug line
    only (the blocking path is asserted in `tests/work_split_parity.rs`).
  - `Recorder::free_transient`'s wait for a cut dispatch's submitted buffers
    before it destroys the profiling query pool (a shutdown during a cut forward
    under `INFR_PROF_OPS`).
  - `INFR_PROF_OPS` across a cut dispatch, checked once by a run.
  - `work::ticks_between` across a wrapping timestamp counter has a unit test
    only; the per-op profile's own differences (`Recorder::report_timestamps`)
    still subtract over 64 bits.
- **The timed window's first-sample rule was not run on a GPU.** Host tests
  cover it; the cut counts and throughputs recorded in `internals/dispatch.md`
  are from the binary before it.
- **Not run:** GCN itself (the reporter's card); `INFR_FORCE_WAVE64` on the
  integrated GPU beyond the work-split parity tests; a model with a
  cooperative-matrix prefill on a device slow enough to cut it (the RX 7900 XTX
  cuts those kernels only under the tests' forced budget of 1 ms).
- **On a cap-0 (discrete) device the work bound is the only guard.** From the
  production dispatch review (2026-12-08, `main` at `cbc06bf3`; read, not run;
  the bench runner does not change it):
  - **An untagged dispatch is unbounded there.** Beyond the kernels above with
    no work estimate, `attention_prefill_nonfa` is untagged, and a whole
    `MoeFfn` or deltanet op is one indivisible unit for `segment_cut`. Proposed
    test (not written, expected to fail today): a forced-slow-prior prefill of
    an `Op::MoeFfn` graph, asserting a cut inside the op or work cuts greater
    than 0.
  - **A too-optimistic prior is never raised: a decision, not a defect.**
    `WorkModel::calibrate` (`work.rs`) lowers rates only, by design, and the
    ratchet arms only after the first forward past 1 s, so a kernel estimated
    under the timing threshold (budget/32) whose true time is far above its
    estimate is never timed and its rate never rises. Inferred, not measured;
    the `calibrate` early return was spot-checked. If the design changes, its
    test is a pure `WorkModel` unit test: a kernel estimated under the threshold
    whose true time is 10x the estimate, asserting after `calibrate` that the
    rate rises or the kernel gets timed (it fails against today's design).

### B227 — PRs 105 to 107 as tuning parameters: what is still open (2026-11-22)

**Tag:** vulkan · tuning · attention · gemv · submit · **Kind:** decision,
coverage gaps

The three PRs are the tuning parameters `gemv.kq_fma`,
`attn_split.decode_min_chunk` and `queue.family` (`docs/kernel-tuning.md`, "The
RX 580 fork's contributions"). The compute-only queue as the default is the
owner's decision; its cost on the RX 7900 XTX and what to measure are B228.

**Not measured:** how long a submit may run on the compute-only family before
Windows resets the device (the `Vulkan1` figures of `internals/dispatch.md`
section 0d are from the universal family). The dispatch-budget probe
(`tests/dispatch_budget_probe.rs`) with `INFR_TUNE=queue.family=compute` would
measure the compute ring; on Linux it needs the RX 580.

**Decision that needs a call: the decode floor on the RX 7900 XTX.** 16 measured
faster there at depths 16, 64 and 256 and the same at 1024 and 4096 (table in
`perf/devices/rx7900xtx-amdwin.md`), so by speed alone it should be 16. It stays
64 because 16 changes decode's attention sums for every context under 2048 keys.
The RADV `infr tune check` with the floor at 16 passed (`docs/kernel-tuning.md`,
"`attn_split.decode_min_chunk` and `gemv.kq_fma`, forced"). Still to do before
the default changes: the whole GPU gate with the floor at 16 alone, on the
Windows driver the speed was measured on; it was not run. To try it:
`INFR_TUNE=attn_split.decode_min_chunk=16`, which reaches the tests too, and
`infr tune check <model>` under it for one model at a time. If it is taken, a
class row in `table.toml` for
`vendor = "amd", driver = "AMD_PROPRIETARY", integrated = false` is the place,
with the table in `perf/devices/rx7900xtx-amdwin.md` as its source.

**Open on the code:** `Recorder::linear_native_routed_at`'s bf16 arm still
requires `out_f <= MAX_GROUP_COUNT_X`, which `linear_bf16_at` no longer needs
(it splits its grid); a wider one-row bf16 weight takes the generic GEMV.

**Changed on top of the PRs without the RX 580 to check them:**

- **`precise` in `native_gemv_kq_fma.comp` and its `_mrow` twin.** It was needed
  for the verify twin to be bit-identical to the decode kernel on the RX 7900
  XTX. It can only cost speed where the compiler was contracting multiply-adds.
  `kq_fma_gemv_bw` on the RX 7900 XTX: one run before and three after, single
  shapes between 15% lower and 36% higher, which is that bench's own spread from
  run to run, so no cost was established and none excluded. Not measured on GCN,
  the class the kernels are on for.
- **Decode takes the fp32 K-quant kernel ahead of the int8 GEMV at the plain
  (non-fused) `Linear` site.** As merged, `mmv_mw_choice` ran first there, so on
  a device with an int8 dot a plain decode `Linear` of 2M elements or more kept
  the int8 kernel (the fused-residual site already had the fp32 one first). PR
  107's commit message describes the order now in the tree, and its figures were
  taken in the fork; whether the merged order was ever what ran on the RX 580 is
  not known here.
- **A device that reports no facts** (the `unknown` fixture: no matrix units, no
  accelerated dot, not integrated) gets all three contributed defaults:
  `gemv.kq_fma` on, floor 16, compute-only queue. That follows the class rule;
  nothing was run on such a device.

**Not verified:**

- **The compute-only family on other drivers.** NVIDIA, Intel, and RDNA under
  RADV were not run. `VulkanBackend::pick_queue_family` refuses a family with no
  valid timestamp bits; `Vulkan0` (RX 7900 XTX) and `Vulkan1` (Raphael iGPU)
  under the AMD Windows driver report 64 for theirs, so the refusal is covered
  by its unit test only.
- **A verify batch and decode agree bit for bit only where the chunk is the
  floor.** Past 32 times the floor the chunk is `span / 32`, and a batch's rows
  share the batch's span while each decode step has its own, so the two cut
  differently. That was so before the PRs (from 2048 keys); at floor 16 it
  starts at 512 keys.
- **Static and replay decode cut differently past `floor * 1024` rows of cache
  capacity.** The replay path bakes a floor that rises with the capacity
  (`attn_chunk::baked_min_chunk`), the static path (`INFR_SEAM_REPLAY=0`, and
  every verify batch) does not. Before the PRs that began at 65537 rows; at
  floor 16 it begins at 16385, so a slow-class device with a context past 16384
  is in it. `replay_cuts_a_span_like_the_static_path` pins where the two agree.
- **`linear_f32_mo_covers_a_vocabulary_wide_output` does not fail without the
  grid split on the RX 7900 XTX**: with the kernel put back on a one-dimensional
  dispatch the driver ran 65536 workgroups anyway. The split is held by
  `elementwise_ops_split_wide_grids`, which lowers the split point; the
  vocabulary test fails when the kernel's flat-index recovery is removed.

### B228 — the compute-only queue on Linux: what to measure; display detection declined (2026-11-22)

**Tag:** vulkan · submit · tuning · linux · **Kind:** measurement to run,
decision

infr submits on a COMPUTE-only queue family by default where a device has one
(tuning parameter `queue.family`, default `auto`;
`VulkanBackend::pick_queue_family`). The reason is a responsive desktop: the
compositor renders on the universal family's ring, and a long forward on that
ring stalls its frames. The measurements, the recipe for repeating them and the
owner's decision against display detection are recorded in
`docs/kernel-tuning.md`, "Which queue inference runs on".

**Still not measured:** desktop responsiveness under either family, on Linux and
on Windows (no frame-time statistic was taken while a forward ran; the 4.2%
decode cost on Windows was never shown to buy a more responsive desktop), and on
Linux any GPU but the RX 7900 XTX and the Raphael iGPU. The transfer-queue
candidate is B230.

**A confound in the Windows table, not controlled.** Which GPU drove the desktop
during those runs was not recorded. The owner's reading is that the integrated
GPU showed no cost because it was not driving any display, while the RX 7900
XTX, which was, showed 4.2%. If that is right, the tuning row that sets
`queue.family = auto` for AMD integrated GPUs on the proprietary driver rests on
a measurement of an integrated GPU with no display attached. To settle it on
Windows: repeat the A/B with the monitor on the integrated GPU's output, and
again with the RX 7900 XTX driving nothing.

**`lockup_timeout` per ring on other drivers and kernels:** read only on the
amdgpu of the Linux box with the RX 7900 XTX and the Raphael iGPU (kernels
7.3.5, 7.3.6; one 2000 ms default covers every ring). Record the compute ring's
value elsewhere (`docs/kernel-tuning.md`, the watchdog bullet). Two passages
still say amdgpu gives compute rings a longer timeout, against that reading:
`docs/internals/dispatch.md` (the work bound's 2 s assumption) and
`docs/kernel-tuning.md` ("A queue infr cannot use"). Reconcile them with the
module's documentation and the measured 2000 ms default.

**Left to do, code, not started:** the integrated-GPU rule. By rule an
integrated GPU still defaults to `graphics` (the contributor's reason: under
RADV the compute ring's hang budget measured tighter on one), with a table row
setting `auto` for the AMD proprietary driver. The owner's decision
(`docs/kernel-tuning.md`) reads as `auto` everywhere a usable compute-only
family exists. Before changing the rule (`queue.family`'s default in
`tuning/families/queue.rs`, the snapshots and
`queue_family_follows_the_device_facts`), check the contributor's hang-budget
finding on an integrated GPU under RADV, since the work bound assumes 2 s.

### B230 — a second queue for transfers, as llama.cpp has: a candidate for the streaming work (2026-11-23)

**Tag:** vulkan · streaming · pager · submit · **Kind:** candidate, not
researched past the reference

infr submits everything on one queue. llama.cpp's Vulkan backend (checkout at
`57291f2`) also creates a transfer queue: `ggml_vk_find_queue_family_index`
looks for a family with the transfer bit that has neither the compute nor the
graphics bit, falls back to any other family than the compute one, and its
copies can then go out on that queue (`async_use_transfer_queue`, on by default
only for AMD discrete, non-GCN devices when the graphics queue is avoided, else
by `GGML_VK_ASYNC_USE_TRANSFER_QUEUE`).

**Where it could matter here.** Not decode: infr's pipeline is GPU-resident and
a decode step moves almost nothing between host and device, so a transfer queue
would not touch the compute-only queue's decode cost (B228). The candidate is
streaming (plans 05, 06 and 08): the pager's weight uploads on a queue of their
own while a forward runs on the compute queue, where today they share one submit
stream.

**What is known.** Read with `vulkaninfo` on the Linux machine under RADV (Mesa
26.3.1): neither the RX 7900 XTX nor the Ryzen integrated GPU has a
transfer-only family. Each has a universal family (1 queue), a compute and
transfer family (4 queues), video decode, video encode, and a sparse-binding
family with no timestamp bits. So on RADV the choices are a second queue of the
compute-only family, or the universal family, which is where llama.cpp's
fallback lands there.

**Not known, needed before building anything:** whether the AMD Windows driver,
NVIDIA or Intel expose a transfer-only family (not read); whether uploads on a
second queue overlap a running forward at all on one device, or the hardware
serialises them; what the cross-queue synchronisation costs (a buffer written on
one queue and read on another needs a semaphore or a fence between the two); and
how it sits with the work bound, which times and cuts one queue's submits. The
measurement that decides it: a streamed model that does not fit, uploads on one
queue against two, tokens per second and the pager's upload time.

### B-DECODE-REPLAY-FROZEN-CAP — a recorded decode replay keeps its segmentation after the dispatch cap ratchets (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** defect · **Severity:** medium

A decode replay (`record_decode_replay`) fixes its segmentation at record time,
and replay never calls `observe_forward`. When the cap later ratchets down
(`next_submit_cap`), the already recorded replay keeps the old cut points, so a
single recorded step keeps whatever time bound it was cut to at record time,
also once `B-CHAINED-DECODE-UNBOUNDED`'s chain collapses to that one step.

- **Evidence:** verified by reading; not run.
- **Proposed test (not written):** record a replay, feed `observe_forward` a
  slow sample, assert the next replay is re-segmented or the recording is
  dropped. Expected to fail today.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B-CHAINED-DECODE-UNBOUNDED — chained decode has no time bound before the splitter arms (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** medium

On a device with dispatch cap 0 (discrete), `max_decode_chain` returns
`usize::MAX`, and the default chain of 8 steps goes into one `replay_n` submit.
A step of about 150 ms (slow discrete card, big model, host-spilled KV) makes
that 1.2 s or more. Once the cap arms (non-zero), `RecordedCmd::max_chain` in
`recorder/recorded.rs` reads the live `submit_dispatch_cap` and gives
`(cap / dispatches).max(1)`, and `execute_chain` re-checks it, so the chain
collapses to one step. What stays unbounded is the chain while the cap is still
0, before any forward has armed it.

- **Evidence:** inferred. The main session spot-checked `max_decode_chain`
  returning `usize::MAX` at cap 0, and confirmed on the tree that `max_chain`
  reads the live cap; the 150 ms step is a hypothetical, not a measurement.
- **Proposed test (not written):** a mock cap-0 backend with a measured step
  time; `execute_chain` declines when n times the step exceeds the danger
  threshold (`SUBMIT_DANGER_NS`). Expected to fail today.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B-DISPATCH-BASE-TWIN-WIRING-UNTESTED — the twin-build error path is only tested in part (2026-12-15)

**Tag:** vulkan · dispatch · **Kind:** coverage gap · **Severity:** low

`dispatch_base_pipeline` returns `Err` now instead of panicking, but the test
covers only `twin_pipeline`, the pure mapping of the build result. Neither the
`?` in `dispatch_base_pipeline` nor `work_cut.rs`'s `self.fail(e); return;` is
exercised: reverting either to a panic leaves every test green.

- **Proposed test (not written):** force the twin build to fail and assert the
  forward returns an `Err`. It needs a fault-injection seam or a GPU; no
  production hook was added for it.
- **Not traced:** the serve-loop consequence of the error.
- **Known behaviour:** after `fail`, `record_dispatch` keeps going to the end of
  the op. Nothing more is submitted (`rollover` checks `self.failed`) and the
  walks give the forward up at the next op, but the twin build is retried per
  cut until then, because failures are not cached.

### B-WATCHDOG-CEILING-NO-MARGIN — `floor_submit_ceiling_ns(false)` is `WATCHDOG_NS` with no margin (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** low to medium

On devices not flagged reset-prone the submit ceiling equals the 2 s
`WATCHDOG_NS`. The doc of `floor_submit_ceiling_ns` makes the zero margin
deliberate, and the ceiling only feeds `max_prior_gain`. Only the 2.06 s
integrated-GPU figure is backed in `infr-core/src/backend/submit.rs`; the AMD
Windows TDR value is unverified here.

- **Evidence:** documented; the severity is a judgement.
- **Proposed test (not written):** a unit test that the ceiling for a
  non-reset-prone device is below `WATCHDOG_NS`; expected to fail today, and
  whether that margin is wanted is the owner's call.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B-SUBMIT-CAP-RATCHET-ONE-WAY — the dispatch-cap ratchet is one-way and arms on one sample (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** decision (performance trade-off) ·
**Severity:** low

`observe_forward`'s in-code rationale is that the cap ratchets down by design
and arms on a single sample, with a warning. The trade-off: a fast integrated
GPU stays at cap 128 for good, and one noisy forward permanently arms a discrete
card, which also collapses `max_decode_chain` to 1 and loses chained decode, a
performance cliff. Whether to add recovery is the owner's call.

- **Evidence:** inferred from reading `observe_forward` and `next_submit_cap`;
  not measured.
- **Proposed test (not written):** only for a changed design: drive
  `observe_forward` with one slow sample followed by many fast ones and assert
  the cap recovers. It contradicts today's design.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B-INDIRECT-STALE-WORK-TAG — an indirect dispatch discards a stale work tag with only a `debug_assert` (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** defect · **Severity:** low

In a release build a stale tag on an indirect dispatch is dropped by `.take()`
with only a `debug_assert` to flag it. That the dispatch is then uncounted by
the work model is inferred from the `.take()`.

- **Evidence:** the `debug_assert` and `.take()` verified by reading; the effect
  inferred.
- **Proposed test (not written):** a release-profile test that records a tagged
  indirect dispatch and asserts the tag is cleared or an error returned.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B-METAL-CMDBUF-ERROR-UNCHECKED — Metal's command-buffer waits are unreviewed for timeouts and the error path has no test (2026-12-08)

**Tag:** metal · dispatch · **Kind:** risk · **Severity:** unknown

`exec/submit.rs`'s `wait_checked` now turns a command buffer that finishes in
the Error state into an `Err` at every wait. Still open:

- `integrated: false` for Metal rests on an unverified claim that macOS has no
  compute timeout.
- Metal's waits were not reviewed for the unbounded-wait pattern B222 records on
  Vulkan.
- **Proposed test (not written):** a Metal test with a command buffer forced to
  error, asserting the error is surfaced; needs a Mac. `wait_checked` itself was
  written blind: its `error` / `localizedDescription` / `UTF8String` messages
  were not run.
- In `execute_graph_chain`, a `wait_checked` failure after the recording step
  drops that step's id. Accepted: a GPU fault makes the run garbage anyway.
- **Origin:** found by the production dispatch review (2026-12-08, `main` at
  `cbc06bf3`); the bench runner (`docs/internals/dispatch.md`) does not change
  it.

### B222 — what the bounded GPU waits did not verify (2026-11-18)

**Tag:** vulkan · tests · **Kind:** coverage gaps

- **Dropped work is detected on one kind of submit only.** After a watchdog
  reset AMD's Windows driver signals the fence of work it threw away
  (`internals/dispatch.md` section 0c). The backend catches that by the
  segment's closing timestamp (`recorder::pending::account_segment`), which
  exists only on a forward segment from a non-persistent recorder
  (`Recorder::finish`, `PendingSegment::wait`) on a queue that writes timestamps
  (`segment_ts_period`). NOT checked: `RecordedCmd::replay` and `replay_n`
  (every replayed decode token and the chained decode: persistent recorders
  carry no timestamps), `one_shot` (uploads, downloads through staging, fills,
  probes), the weight staging ring, the tensor-parallel copies, and every submit
  on a queue without timestamps. After such a wait returns, the decode reads its
  logits from mapped memory, so a reset during a replay can hand back wrong
  logits; the lost device is reported only by the next submit (in every harness
  run of section 0c the next submit did report it). That error now also lists
  the last forward segments submitted, with their GPU times
  (`gpu_wait::RecentSegment`), so the forward that was cut can be told from it;
  it still cannot say that a decode replay was the one. A general detector was
  considered and not built: a completion marker the last command of every submit
  writes (the host clears a mapped word before the submit and checks it after
  the fence) would cover every path, at a transfer write and a barrier per
  submit, and on the persistent replays the value must change per replay, which
  the recorded command buffer cannot do without re-recording or a host-side
  reset per token. Worth doing with a decode A/B to show its cost; until then
  this is the gap.
- **The bounded fence wait costs decode about 7.5 µs per token on the XTX and
  about 80 to 150 µs on the integrated GPU (two A/Bs).** Why the integrated GPU
  pays ten to twenty times more per token is not known. The measurement and the
  variants tried are in `docs/internals/dispatch.md`, "What the bounded waits
  cost decode". Alternatives for later:
  - `vkQueueWaitIdle` for the decode replay only, bounded from outside: a
    watchdog thread that, past the bound, reports the stuck submit and ends the
    process (the waiting thread cannot be released).
  - One watchdog for every wait: each wait stores a deadline in an atomic before
    it blocks in `vkQueueWaitIdle` and clears it after, and one monitor thread
    wakes about once a second and ends the process with the report when a
    deadline has passed. The same failure mode as the first, cheaper and simpler
    than two wait styles.
  - Not an option: bounding only every Nth token, because the others stay
    unbounded.

- **The missing-closing-timestamp check has no automated test.** It fired on
  real hardware in the three production runs of `internals/dispatch.md` section
  0c (`infr bench` on `Vulkan1`), never in the harness runs, where the next
  submit reported the lost device first; nothing forces a fence to signal
  without its work. The queries are reset from the host at creation
  (`hostQueryReset`, enabled where offered: both GPUs here), so a dropped
  command buffer leaves them reliably unavailable; without that feature they are
  reset inside the command buffer, and a dropped buffer leaves them undefined.
  The timeout path has a forced test
  (`gpu_wait::tests::gpu_wait_timeout_poisons_the_backend_and_drops_cleanly`; on
  2026-11-18 it failed with the bound replaced by `u64::MAX`, "a 1 ms bound must
  time out", and passed with it restored); the lost-device path only the real
  reproduction.
- **`infr serve` with a poisoned backend was read, not run.** A request fails
  with the error (500, or the stream's error frame) and so does every later one
  on that model, as a lost device already did; the server keeps running, so
  other models it hosts stay usable and an operator restarts it. `/health` now
  answers 503 once a backend is poisoned (tested with a stub generator; the real
  poisoning needs a GPU, so no test poisons a device and asserts `/health` —
  `gpu_wait_timeout_poisons_the_backend_and_drops_cleanly` could be extended to
  read `infr_vulkan::any_backend_poisoned()`). That flag is never reset, so a
  GPU test that asserts it must run in its own process, or gain a `#[cfg(test)]`
  reset first. Verified by reading; not run.
- **Teardown after a timeout leaks the device** (`VulkanShared::drop` skips
  every destroy once poisoned). Process exit was checked on Windows (the
  reproduction exits and `infr devices` lists both GPUs afterwards); a
  long-lived embedder that recreates backends after a failure would keep the
  leaked one.

### B-TOL-ROWS-LLAMA-QWEN3-1.7B — what the new Llama-3.2-1B and Qwen3-1.7B rows leave (2026-11-29)

**Kind:** coverage gap, being closed.

Llama-3.2-1B-Instruct Q4_K_M and Qwen3-1.7B Q4_K_M have Float, Int8 and KvQ8
rows in `TABLE` (`crates/infr-llama/src/tolerance/table.rs`), set 2026-11-29
from the AMD session's three devices and the Intel iGPU
(docs/testing/gpu-tolerance.md, "The table"), so `infr tune check` scores them.
Left:

- **No `gpu_seam_tolerance_*` test runs the two models**; only `infr tune check`
  scores them. A test calling `forced::gate("llama32-1b")` and
  `forced::gate("qwen3-1.7b")`, beside `gpu_seam_tolerance_qwen3`, would put
  them under the gate filter.
- **Qwen3-1.7B's Int8 steady KL bound is set by one run** (RX 7900 XTX with
  `INFR_NO_COOPMAT=1`, one int8 code on the non-coopmat tier), so it is loose
  for the other devices. Needs a call: keep it, or turn on two int8 codes
  (`gemm.mmq_lo`) for that tier and re-set the row without the one-code run.

### B-CPU-TUNING-TABLE — tuning per CPU and per data type on the CPU backend (2026-12-01)

**Tag:** perf · CPU backend · **Kind:** design needed, owner direction
2026-12-01 ("we might have to support both per CPU and per data type tuning on
CPU").

The CPU backend's kernel settings are single global values
(`kernels.cpu.packed_tile`, `kernels.cpu.moe_blocking`,
`kernels.cpu.moe_largest_first`, the decode-once route choices in
`crates/infr-cpu/src/exec/linear.rs`), so a setting that wins on one CPU and
loses on another, or wins for one weight format and not another, has no home.
Two measured cases need one (`perf/cpu.md`, "Packed GEMM token tiles, measured"
and "MoE expert GEMMs: blocking and task order, measured"): the packed GEMM's
token tile, where six beats eight for Q6_K on the Ryzen 5 7600 (Zen 4) and loses
to it on the Ryzen 9 9950X3D (Zen 5) (whether Q4_K follows on Zen 4 is open);
and the MoE expert blocking, which may pay at the AVX2 tier only. The Vulkan
backend already has the shape: a table of rows keyed by device facts, with
per-format parameters (`mmv_mw.decode_int8@q4_k`) and recorded evidence
(`crates/infr-vulkan/src/tuning/table.toml`). The CPU equivalent is
two-dimensional (owner, 2026-12-01): **per CPU and per data type**. A CPU has no
driver layer, and the CPU model already determines its architecture and ISA, so
rows key on the CPU model alone (an AVX2-only part is simply a CPU whose row
says so), and a row's parameters can differ per data type (e.g. the tile for
Q6_K alone). Each row is backed by a recorded measurement, with
`INFR_TUNE`-style overrides; a tier forced by `INFR_CPU_MAX_TIER` is a test
knob, not a tuning axis. Not designed: how to identify the CPU model portably
(CPUID vendor, family and model on x86-64; the equivalent on Apple silicon and
other ARM), how to match a model the table has no row for, and whether to share
the Vulkan table's machinery.

### B235 — CPU prefill cache blocking: what it does not cover, and what was not run (2026-11-29)

**Tag:** perf · CPU backend · **Blocked on:** other hardware for the
measurements

Plan 21 (CPU prefill cache blocking) shipped and was closed on 2026-12-01; what
it left open is below, with its results in `docs/perf/cpu.md`.

The prefill `Op::Linear` blocking (`crates/infr-cpu/src/prefill.rs`, sized from
`infr_plat::cache`) left these open:

- **The decode-once route covers four formats on x86-64 only.** Q8_0
  (256-element activation), Q4_K, Q6_K and Q5_0 at AVX2 and up are split into a
  decode and a per-token dot (`kernels/rows.rs`); the route
  (`prefill::for_decoded_rows_mut`) takes Q6_K and Q5_0 at every tier from AVX2,
  and Q4_K and Q8_0 below AVX-512. Above it Q4_K's tiles take it, and Q8_0 keeps
  the batch kernel's fixed schedule (`q8_0_decodes_once` in
  `crates/infr-cpu/src/exec/linear.rs`), since its route lost on Llama-3.2-1B on
  the Ryzen 5 7600 at both sizes; see B236. Below AVX-512 Q8_0 trades −0.65% at
  pp512 for +4.9% at pp2048 (the i7-1355U), which the owner accepted. Q5_0, Q4_K
  and Q6_K gained 2–14% on the 9950X3D, the 7600 and the i7-1355U
  (`perf/cpu.md`, "Decode-once per-row kernels, blocked"). Still on the fixed
  schedule, since their kernels decode per call: Q5_K, Q2_K, Q3_K, the IQ and TQ
  formats, the other 32-element formats (Q8_0 at a sub-256 `in_f`, Q4_0, Q4_1,
  Q5_1, IQ4_NL, MXFP4, Q2_0, NVFP4), the float dots, the AVX-512 Q4_K 8- and
  2-row tiles, the scalar tier and every NEON kernel (aarch64: B206). Each is
  the same split, one format at a time, measured before its default turns on.
- **On the 9950X3D the AVX2 Q8_0 prefill beats the AVX-512 one.** Llama-3.2-1B
  Q8_0 with `INFR_CPU_MAX_TIER=avx2` ran pp512 at 395.6 t/s against 361.8 at the
  default tier on `main` (same six rounds, `perf/cpu.md`), and 334.6 against
  307.5 at pp2048. Both are bit-identical, so this is a free speed-up if it
  holds; not investigated (the AVX-512 kernel's 256-to-512 lane inserts and its
  two dependent adds a pair are the first suspects).
- **The dense prefill does not use the 8-row interleaved Q8_0/Q5_0 VNNI tile**
  (`vec_dot_q32_batch8`), which the MoE expert GEMMs do: gemma-3-1b's Q5_0
  projections run one row at a time. Whether the tile beats the decode-once
  per-row kernel there is not measured.
- **The span level shows no gain yet.** Forced spans at pp2048 cost nothing
  measurable on the 9950X3D, and on a Ryzen 5 7600 (plan 21 S5) automatic,
  unsplit and 4096-token spans ran within 1% at pp8192 and equal at pp16384 with
  the ubatch raised to the prompt (`perf/cpu.md`). Attention is most of those
  runs, so a few-percent effect inside the Linears is not resolved; a per-op
  profile of the Linears at depth would settle it.
- **The MoE expert GEMMs' blocking and largest-first order are off by default**
  (`kernels.cpu.moe_blocking`, `kernels.cpu.moe_largest_first`; plan 21 S3).
  Both are bit-identical. On the 9950X3D the blocking gained on `infr bench`'s
  prompt (up to +3.5% with AVX2 forced) but stayed within ±1% on real text, and
  largest-first lost about 3% on real text (gaining at most +1.2% on the bench
  prompt) (`perf/cpu.md`, "MoE expert GEMMs"). On the Ryzen 5 7600 (32 MiB L3,
  three rounds per tier), the blocking loses at the default tier on ERNIE (−3.2%
  at pp2048) and is level on Qwen3. With AVX2 forced it gained in 22 of 24
  rounds, real text +0.9% and +2.4%. A per-tier default (on at AVX2) wants a
  six-round repeat on real text and the new bench prompt first. Not measured:
  the i7-1355U and chunks larger than the 1024-row default. Why largest-first
  loses was not investigated; a guess is that it puts the small, weight-bound
  buckets' tasks together at the end, where they contend for memory bandwidth.
- **Two cache-detection arms are not covered** (the rest is in
  `docs/internals/infr-plat.md`, "What it owns"): the Intel-Mac `hw.cacheconfig`
  arm has no runner here and stays fixture-only, and the CPUID fallback was
  cross-checked against Windows' report on the 9950X3D only.

### B236 — Q8_0 prefill on the decode-once route at AVX-512: declined for now (2026-11-30)

**Tag:** perf · CPU backend · **Needs:** its own A/B

Q8_0 takes the decode-once route (`kernels/rows.rs`, `Q8_0Rows`) below AVX-512
only (`q8_0_decodes_once` in `crates/infr-cpu/src/exec/linear.rs`). Below it the
owner accepted the trade, a small loss on short prompts for a larger gain on
long ones. At AVX-512 the route keeps the batch kernel's fixed schedule, because
it lost at both prompt sizes on one CPU. Six alternated rounds each,
Llama-3.2-1B-Instruct Q8_0, `main` against the route (`perf/cpu.md`,
"Decode-once per-row kernels, blocked"):

- Ryzen 5 7600, AVX-512 (Zen 4): −2.8% pp512, −1.9% pp2048, every round.
- Ryzen 9 9950X3D, AVX-512 (Zen 5): +0.9% pp512, +3.5% pp2048.
- For comparison, below AVX-512: the i7-1355U −0.65% / +4.9% (means over its
  five clean rounds), and the 9950X3D held to AVX2 +3.9% / +6.5%.

**The open questions:** why the AVX-512 Q8_0 dot loses in token blocks on Zen 4
while the AVX2 one gains (on the 9950X3D the AVX2 Q8_0 prefill also beats the
AVX-512 one outright, B235), and whether the AVX-512 route pays past some prompt
size there. Either needs its own A/B on the 7600; prefill runs in ubatch-sized
chunks, so a token-count threshold would see the chunk's `m`, not the prompt's.
Not attempted.

## Driver-gate and uncovered-area review 2026-12-07

Two read-only passes on the laptop with the Intel Xe1 and the NVIDIA MX550, when
that machine's actionable items had run out: first the code that behaves
differently on Intel or NVIDIA Vulkan drivers, then the first area the earlier
reviews did not cover. Nothing was built or run. Each finding was re-read at its
site before being recorded; what was confirmed by that re-read and what is still
inference is stated per entry. Coverage is at the end of the section.

### B-WDDM-CAP-NVIDIA-INTEL — the Windows VRAM budget is unmeasured on NVIDIA and Intel (2026-12-08)

`memory.wddm_budget_pct` (`crates/infr-vulkan/src/tuning/families/memory.rs`)
holds a Windows discrete device's memory budget at 85% of each device-local heap
by default, for every driver. Only AMD has rows: the RX 7900 XTX contracted from
about 97% to about 85% (commit `14c49034`), and the RX 9060 XT kept about 92.5%
(`amd-proprietary-rdna4-wddm-budget-90`). Nobody has measured whether the NVIDIA
or Intel Windows driver's `heapBudget` contracts, so an MX550 (2 GiB) may lose
about 300 MiB it could use. To finish: run `INFR_PROF_VRAM=1` with
`INFR_TUNE=memory.wddm_budget_pct=100` on office-infr's MX550 and Xe1 under
Windows, read how `heapBudget` moves from idle to a loaded long run, and add a
row per driver only where it holds above 85%. Rows cannot key on the OS
(B-MX550-ROWS-ON-WINDOWS), which is harmless here since the parameter is read
only on Windows. Needs hardware we do not have on Windows.

### B-XE1-ROWS-MATCH-ALL-XE1 — the Intel ANV rows match every integrated Xe1 GPU (2026-12-07)

Every `intel-xe-lp-anv-integrated-*` row in
`crates/infr-vulkan/src/tuning/table.toml` matches
`{ vendor = "intel", arch = "IntelXe1", driver = "INTEL_OPEN_SOURCE_MESA", integrated = true }`,
while each cites evidence from one device, the RPL-U iGPU at PCI `0xa721` (this
laptop's i7-1355U; its EU count is not recorded in the repo). `caps/arch.rs`
`device_architecture` returns `IntelXe1` for any Intel device with
`subgroup_min == 8` and an accelerated packed dot, so by that rule (inferred,
not checked against real probes) Tiger Lake, Alder Lake (including Alder Lake-N)
and Raptor Lake iGPUs with fewer EUs, and Meteor Lake and Arrow Lake Xe-LPG
iGPUs, take the same rows. The MX550 rows, by contrast, are pinned by
`device_id`.

- **`intel-xe-lp-anv-integrated-submit-ubatch-rows`** sets
  `submit.ubatch_rows = 256`, over the integrated default of 128
  (`integrated_ubatch_rows(0)`, since `intel_shader_core_count` has no iGPU
  ids). On a smaller part each prefill dispatch does twice the rows on fewer
  EUs. Weighed against its calibration, the risk is small: the 128-row figure
  (`BASE_ROWS` in `infr-core`'s `backend/submit.rs`) was set on a 2-CU RDNA2
  iGPU at about 15 ms per dispatch, "two orders of magnitude inside the
  watchdog", and a small Xe-LP part is not obviously slower than that, so 256
  rows likely keeps a wide margin. Not measured on any part but `0xa721`.
- **Every other row** can only misfire on speed: their accuracy is held by
  bit-identity and tolerance checks.
- **Verified by reading:** the row matches, the `IntelXe1` rule and the ubatch
  default path.
- **What it would take:** pin the rows by `device_id` until other parts are
  measured, or give `intel_shader_core_count` iGPU ids and scale by EU count.
  The latter moves that function away from llama.cpp, which it copies word for
  word today. The first Intel Xe1 gate runs (`docs/testing/gpu-tolerance.md`)
  record the same Xe-LP-only evidence for one row, not for the others.

### B-MX550-ROWS-ON-WINDOWS — the MX550 rows also apply under the Windows NVIDIA driver (2026-12-07)

All `nvidia-mx550-*` rows match `driver = "NVIDIA_PROPRIETARY"` with
`device_id = "0x1f9f"`. The driver id is the same on Windows and Linux and the
tuning `Match` has no OS field, so an MX550 on Windows takes rows measured only
on Linux drivers 620.x. Speed risk only: accuracy does not depend on these rows.
The same structural gap is recorded for the AMD `queue.family` row. `Match`
already has `driver_version_min` / `driver_version_max` (raw `driverVersion`,
`tuning/table.rs`); whether those ranges can tell Windows from Linux NVIDIA
builds is not verified, since the version numbers may overlap, and that decides
whether an OS field is needed. Verified by reading the rows and `Match`.

### B-DOT-ACCELERATED-WITHOUT-FEATURE — `dot_accelerated` ignores the feature bit (2026-12-07)

On a pre-1.3 driver that lists `VK_KHR_shader_integer_dot_product` and reports
`integerDotProduct4x8BitPackedSignedAccelerated` but leaves
`shaderIntegerDotProduct` false, `DeviceFacts.dot_accelerated` stays true while
`caps.i8_dot` is false. That turns `gemv.kq_fma` (default `!dot_accelerated`)
off and affects `slow_class`, so decode would take the slow float GEMV with
neither path. Low priority: no device here reaches it, and
`shaderIntegerDotProduct` should be required from 1.3 (recalled, not verified
against the spec). `listing_facts` queries no features, so a fix means either a
features query there or deriving `dot_accelerated` from the probed feature bit;
the owner's call.

### Coverage of this review

- **Driver gates** (`crates/infr-vulkan`): vendor, driver and device-id gates,
  `Capabilities`, UMA and BAR-heap handling, and how the Intel and NVIDIA tuning
  rows match. Not covered: kernel and shader subgroup-width assumptions (only
  numeric comparisons were grepped), submit timeouts against the i915/xe and
  NVIDIA watchdogs, the Windows Intel heap layout, the NVIDIA PCI-id
  architecture ranges beyond reading them, `VK_NV_cooperative_vector` on parts
  without tensor cores, and Metal.
- **`crates/infr-hub`**, chosen as the first area changed heavily since its last
  review (B149; then `42178c70`'s ranged fan-out and `5bdc70b4`'s safetensors
  directory pulls). Read in full: `lib.rs`, `model_ref.rs`, `hf_dir.rs`,
  `download.rs`, `http.rs`, `parts.rs`, `ranged.rs`, and the production code of
  `store.rs` and `pull.rs`. Skimmed: their tests, `testhttp.rs`, and the
  `infr-gguf`, `infr-core`, `infr-plat` and CLI functions the hub calls. Not
  read: the rest of `testhttp.rs`, `infr-plat`'s `persist`, `lock` and `fileio`,
  and the hub test bodies. Found sound: `check_repo_id`, `is_safe_relative` on
  file names, the shard-name checks, the shard-total bound, the LFS size check,
  the 206/416 resume checks, atomic snapshot links, and reqwest 0.12.28 dropping
  `Authorization` on a cross-host redirect. Still present from earlier entries:
  B149's items.
- **Not started here:** the server's request handling (reviewed in the next
  section) and the tolerance reference cache.

## Server request-handling review 2026-12-07

A read-only pass over `infr serve`'s request handling (`crates/infr-server`, and
the CLI's `serve` wiring), which changed heavily after the 2026-11-11 reviews.
Same method as the section above: nothing built or run, each finding re-read at
its site, verified and inferred parts stated per entry. Priorities were
request-size and token limits, cancellation and client disconnects, streaming
error paths, slot reuse, and tool-call and grammar failures.

Recorded in `docs/server.md`, "Cancellation, errors and slot reuse".

### B-SERVE-HANGUP-ACCOUNTING — client hang-ups have no distinct outcome in logs or metrics (2026-12-09)

A client disconnect is not recorded as its own outcome in `infr-server`:

- A hung-up non-streaming request drops the `run_unary` handler future, so no
  `request done` / `request failed` line is logged and neither `fold_completion`
  nor `fold_failure` runs.
- A hung-up stream is folded as `ok` with `finish=stop` after prefill, as a
  failure (`result="error"`) during prefill, or as `ok` with `finish=length`
  during a forced tool call after prefill.

Needs an owner decision on whether client hang-ups should fold into a distinct
`/metrics` label (e.g., `infr_requests_total{result="cancelled"}`) and how
non-streaming drop paths should log and account for them.

### B-SERVE-PREFIX-CACHE-PARTITION-GAPS — what the per-key prefix cache leaves open (2026-12-07)

`serve.prefix_cache_per_key` landed (`ParallelSeam::checkout`, the session
`SlotPool::pick`, `RequestCtx::with_tenant`). Not done, or not verified:

- **The Metal session pick is unbuilt here.** `SlotPool::pick` is shared and was
  exercised on Vulkan only
  (`synthetic_session_prefix_cache_is_partitioned_by_tenant`); the macOS-only
  call site in `generate_metal_session_constrained` and the refusal in
  `SpecMetalChat::generate` were edited but not compiled on this Linux machine.
  CI's macOS job is the first check.
- **Metal speculative decoding refuses** a tenanted request (its slots are
  picked with no request in hand), so `INFR_SPEC_DRAFT` on Metal cannot be
  served with the partition on. Passing the tenant through
  `SeamModel::generate_metal_spec` would lift it.
- **Slots are still shared between tenants.** The partition closes the
  `cached_tokens` and time-to-first-token probe of another tenant's prompt. It
  does not stop one tenant's traffic from evicting another's cached prefix (the
  LRU slot is recycled whoever filled it), nor from queueing for a slot behind
  another's request; a per-tenant slot quota would, at the cost of idle slots.
- **Decision for the owner: a dedicated CLI flag?** The decision asked for one,
  but no `serve.*` knob has a flag (`api_key` had none, nor do `allowed_hosts`
  or `request_timeout_secs`), so adding one makes this setting the odd one out.
  The alternatives already work: `--set serve.prefix_cache_per_key=true` and
  `INFR_SERVE_PREFIX_CACHE_PER_KEY=1`. Options: keep `--set` and the variable
  (nothing to do), or add a `serve` flag for this one knob.
- **A key containing a comma, or equal to `none`,** cannot be given through
  `INFR_API_KEYS` or `--set` (the shared list grammar); the config file takes
  it.

### Coverage of the server review

- **Read in full:** the production code of `crates/infr-server` (`lib.rs`,
  `completions.rs`, `host.rs`, `logprobs.rs`, `metrics.rs`, `status.rs`); in
  `crates/infr-cli`'s `main.rs` the generator types, `request_sampling`,
  `run_completion`, `prepare`, `prepare_for_server`, `run_chat`, `run_prepared`,
  `ConstrainedReply`, `finish_reason`, `chat_outcome`, the error mappers,
  `cmd_serve` and `cmd_multi`; and `infr-llama`'s `parallel.rs`.
- **Skimmed:** `generate_dense_vulkan_session`, the prefix-reuse block of
  `generate_dense_backend_bound`, the `SeamKv` record methods, `ChatStream`, the
  grammar `Constraint`, the template's `raise_exception`, the `ServeCfg` docs,
  the README's server section (now `docs/server.md`) and `docs/config.md`'s
  `[serve]` block.
- **Not read:** infr-server's tests, except the `flatten_content` tests; the
  runner's decode loop and cancel poll (taken on trust from their docs and B82's
  hang-up tests); hyper's disconnect detection; `ChatStream`'s emit internals;
  `OaiRenderer`; the grammar shape and size checks; the Metal, diffusion and
  speculative-Metal sessions; `infr.example.toml`'s `[serve]` block.
- **Gap:** that no device memory is allocated per request is inferred (the
  logits row is per slot, activation pools are dropped per execute); whether the
  logprobs path or a constrained decode allocates device buffers per request was
  not traced.
- **Not started here:** the tolerance harness's reference cache (reviewed in the
  next section).

## Reference-cache review 2026-12-07

A read-only pass over the GPU tolerance harness's CPU-reference cache
(`INFR_TOL_REFCACHE`): its key, what `verify` recomputes, and whether a stale
entry can pass a gate. Same method as the sections above. The reads of
`infr-vulkan`, which the fingerprint does not hash, that remain are in
B-TOL-REFCACHE-VULKAN-RESIDUE.

### Coverage of the reference-cache review

- **Not read:** `gpu_tolerance.rs` beyond its test names, the rest of
  `oracle/tests.rs`, `infr-plat`'s lock, `forced_run`, the rest of the CPU
  backend, `Emulation::from_report`, and `infr-cpu`'s thread pool (so results
  being identical across thread counts is taken on trust).

## Chat parsing review 2026-12-07

A read-only pass over `crates/infr-chat` outside the template engine (tool-call
extraction, the reasoning split and `ChatStream`) and over the grammar path that
serves forced tools and JSON mode (`crates/infr-llama/src/grammar.rs` and its
callers). `stream.rs` and `tools.rs` had not been read in full by any earlier
pass (B149 left them out), and `ff3568e9` and `de2f94de` changed both since; the
2026-12-07 server review only skimmed `ChatStream` and the grammar `Constraint`,
and B195 read `constrained_step` for sampling; the rest of `grammar.rs` (the
constrainers, the forced-tool grammar, the module doc) was not covered by name.
Every finding below was confirmed by reading the code around it, and the two
`<think>` scenarios were traced through `emit_with`, `settle_held` and
`reasoning_spans`; llama.cpp comparisons are from `ref/llama.cpp`. Nothing was
built or run.

**Checked and sound (by reading):** `StopMatcher` across chunk boundaries, its
held-back prefix and UTF-8 boundary; `Cursor::find_from` re-scanning when its
start moves; UTF-8 cuts in `emit_region`; no duplicate calls between the lead-in
and content regions; no quadratic scans in `ChatStream`; streamed and
non-streamed replies share one splitter, so they cannot disagree.

**Not read:** the `grammar.rs` tests, `grammar/shape.rs` and `grammar/caps.rs`
(B137 read them), the template engine files, `LogprobStops`, and the
detokenizer's `token_is_hidden` (whether Gemma and Qwen marker tokens reach
`ChatStream` as text is unverified).

### B-CHAT-SECOND-THINK-IN-HELD-STRETCH — a second `<think>` is content in plain text and reasoning in a held stretch (2026-12-07)

`ChatStream` reads only the first `<think>` of a reply as a reasoning opener, so
a later one in plain content is content: `<think>a</think>x<think>b</think>`
gives reasoning `a`. Inside a held stretch (from a tool opener on) `settle_held`
runs `reasoning_spans`, which splits every `<think>` there: the same later tag
after a `<tool_call>…</tool_call>` block is reasoning. Found by the generated
reply test `chat_stream_agrees_with_reasoning_spans_on_generated_replies`, which
leaves replies with several `<think>` out. `docs/server.md`, "Streamed tool
calls" records the held-stretch rule; the plain-content rule is the
single-opener design. With thinking off (only a leading `<think>` opens) a
second is content in both paths, so they agree; with thinking on they differ.
Decision needed: one rule for both, which is either "later tags in a held
stretch stay text" (a `reasoning_spans` change, which flips the
reasoning-between-calls tests of the rule in `docs/server.md`, "Streamed tool
calls") or "later blocks in plain content are reasoning too" (`emit_with` would
need a reasoning region per block). Not tried.

### B-CHAT-XML-PARAM-LITERAL-CLOSE — what the XML tool-call parse still gets wrong or leaves loose (2026-12-15)

`parse_xml_function_body` ends a newline-framed value (one that starts with
`\n`) at the first `\n</parameter>` followed, after any whitespace, by the next
`<parameter=`, `</function>` or the end of the text. That is close to llama.cpp,
which requires `\n</parameter>\n`
(`ref/llama.cpp/common/parsers/qwen3-coder.cpp`, the `until` on lines 89-91).
Still open:

- **A framed value whose text holds a `\n</parameter>` line followed (after
  whitespace) by `<parameter=` or `</function>`** is cut at that close, and the
  rest parses, so the call fires with wrong arguments: for
  `<parameter=content>\nx\n</parameter>\n<parameter=y>\nz\n</parameter>\n</function>`
  the result is `{"content":"x","y":"z"}`
  (`a_framed_value_close_before_another_parameter_ends_the_value` pins it).
  Parsing alone cannot fix it: the text is ambiguous there. A possible
  mitigation: llama.cpp accepts only declared parameter names
  (`p.literal(param.name)`, `qwen3-coder.cpp` line 110), so when the tool
  declares its parameters, an undeclared key after a framed close could be taken
  as part of the value. The improvement already made: a `\n</parameter>` line
  followed by other text no longer cuts the value, which stays whole.
- **A compact value** (no leading newline, as in
  `a_compact_xml_call_with_no_newlines_or_closing_function_tag_parses`) ends at
  the bare `</parameter>`, so a literal `</parameter>` in it cuts it, and a
  `<parameter=` in it makes the whole block shown as content instead of called.
  llama.cpp has no compact form. Kept because real models may emit it;
  unverified.
- **`</function>` stays optional**, while llama.cpp requires `</function>\n`
  (line 154). Whether real models always emit it is unverified, so requiring it
  is a risk to check against real output first.

Verified by reading.

### B-GRAMMAR-STUCK-LEFTOVERS — what the stuck-grammar outcome left open (2026-12-07)

A stuck constrained decode now ends with `GenStats::grammar_stuck` and a `500`,
never a `stop` (`StepEnd` in `grammar.rs`). The status codes are provisional
until the owner confirms them (put to the owner through the orchestrator). Left:

- **No end-to-end test reaches the runner's stuck path**: it needs a row with no
  finite grammar-legal logit or a mask candidate `try_accept` keeps rejecting,
  which neither a real model nor a schema produces (llguidance refuses an
  unsatisfiable schema at compile time). `empty_step_outcome` and the CLI plans
  (`ScriptBackend`) are tested; the one-line call between them is checked by
  review only.
- **`compute_mask` errors** (`NoExtensionBias…`, seen with a grammar needing a
  token the vocabulary lacks) reach the client as a generic `500` through
  `generate`'s error, not as `Stuck`; mapping them would mean matching
  llguidance's error text.
- **Whether a stuck state still happens under `NonCanonicalEnv`** was not run
  (as B195's open question about `try_accept` rejections).

## GGUF parser review 2026-12-07

A read-only pass over `crates/infr-gguf`, which reads untrusted files from the
Hub: header, metadata and tensor-info parsing, the layout and type checks, the
dequant indexing, the mmap, and (more lightly) `safetensors.rs` and the `hf/`
directory loader. Earlier passes sampled the offsets (2026-08-30), cleared the
header bounds (2026-11-08) and fixed the malformed-file panics (B133); since
then `check_tensor_layout`, the i2_s sizing, PQ2_0, PTQ1_0, Q1_0 and PQ1_0, and
the whole safetensors and `hf/` loader landed unreviewed. The findings below
were confirmed by reading the code around each site; llama.cpp comparisons are
from `ref/llama.cpp/ggml/src/gguf.cpp`. Nothing was built or run.

**Checked and sound (by reading):** every read goes through `Reader::ensure`
with `checked_add`; string lengths are bounded by the file and invalid UTF-8 is
an error; array nesting is capped; magic and version are checked; `n_dims` is
capped at 4; element counts use `checked_mul` and byte counts
`checked_tensor_nbytes`; a quantised tensor's rows must be whole blocks; an
alignment of 0, not a power of two, or over 16 MiB is refused and offsets must
be multiples of it; `check_tensor_layout` requires header order, contiguity,
padding and each tensor ending inside the file, so tensors cannot overlap each
other, the header or the metadata; duplicate tensor names are refused, across
shards too; shard numbering, totals and `split.tensors.count` are cross-checked;
the mapped ggml type ids up to 42 and their block sizes match `ggml.h` and
`type_traits` (36 is BitNet's I2_S, where upstream's removed IQ4_NL_4_4 sat;
several ids in the range are not mapped and are refused); IQ grid indexes are
masked to their table sizes; F32/F16/BF16 decodes go through `as_chunks`; no
mapped bytes are cast to typed slices unchecked; the safetensors header is
capped, its data region must be covered exactly, sizes are checked against shape
and dtype; the `hf/` loader refuses path traversal and pickle files; and the
per-layer table readers in `infr-llama` (including `clamp_arr` via
`meta_f32_per_layer`) refuse a short or wrong-typed array.

**Prism block sizes, checked 2026-12-07 by the orchestrator** against
`ref/llama.cpp-bonsai` at `ba8becb` (`ggml/include/ggml.h`,
`ggml/src/ggml-common.h`): Q1_0 (41) 128 elements in 18 B, PQ2_0 (142) 128 in 34
B, PTQ1_0 (143) 128 in 28 B and PQ1_0 (144) 64 in 10 B all match infr-gguf's
mapping. The fork also defines PQ2_0M (145), which infr does not map; the fork
marks it KV-only, so a weight file should not carry it, and an unknown type is
refused.

**Not checked:** `dequant/affine.rs`'s affine decoders (those `factor_block`
dispatches to) and its tests; `hf/config.rs`, `hf/hf_tests.rs`, most of
`hf/tokenizer.rs`, `hf/lfm3.rs` and `watch.rs`; `build.rs`, the example and the
fixtures.

### B-CHAT-TOKENIZER-REVIEW-2026-12-21 — what a read of the chat template and tokenizer paths left open (2026-12-21)

**Tag:** chat · tokenizer · hardening · **Blocked on:** nothing (item 3 waits on
a choice)

A review (2026-12-21, read only, nothing run) of `crates/infr-chat`'s template
rendering, `crates/infr-llama/src/tokenizer.rs` and `hf/tokenizer.rs`. The fuel
and recursion limits, the absence of file and env access, the bounded helper
widths and the template cache held up. Special tokens parsed in user text are
the documented policy (`docs/server.md`, "Control-token text in messages"), as
in llama.cpp's chat route. Not repeated: B149 (template memory; its string-`*`
part is now capped by minijinja's `MAX_REPEATED_STRING_LEN`), B158, B159, B166,
B170, B187, B104, B137, B140, `B-TOK-MMBERT-STRIP`, `B-STREAM-TAIL-LEFTOVERS`,
`B-GRAMMAR-STUCK-LEFTOVERS`.

1. **A template can likely abort the process with a deeply nested value**
   (inferred, not reproduced).
   `{% set ns = namespace(x=[]) %}{% for i in range(100000) %}{% for j in range(10) %}{% set ns.x = [ns.x] %}{% endfor %}{% endfor %}`
   nests about a million levels within `CHAT_TEMPLATE_FUEL`; `NESTING_MAX`
   guards only infr's own printers (`tojson::write_value`, `pystr::write_repr`),
   while minijinja's drop and `Display` recurse, so the stack overflows and
   `infr serve` dies for every client. Fuel cannot catch it. First a test that
   reproduces the abort; then an upstream depth limit, or a depth-counting
   wrapper if minijinja's list building can be hooked (unverified). Belongs with
   B149.
2. **A replayed assistant turn's `reasoning_content` is dropped.**
   `ChatMessageDto` has no such field (the response DTO does), and neither do
   `ChatMessage` nor `message_to_json`. llama.cpp passes it to the template;
   Qwen3's renders it in `<think>` for turns after the last user query, so in
   thinking-model tool loops infr's prompt differs. Fix: carry it through, with
   a render test that fails without it.
3. **Choice: text parts are joined with no separator** (`flatten_content`;
   `chat_request_array_content_deserializes_and_flattens` pins `"hello world"`).
   llama.cpp joins with `\n`; HF hands the parts array to the template. Join
   with `\n`, or record infr's rule in `docs/server.md`.
4. **A missing EOS id defaults to 2** (`chat/renderer.rs` `open_with_tokenizer`,
   `config/parse.rs`: `eos_token_id")?.unwrap_or(2)`). On a byte-level BPE
   vocabulary id 2 is an ordinary token (`#` in Qwen-style ones), which then
   joins the stop set. llama.cpp defaults by tokenizer model (2 for SPM, 11 for
   gpt2). Fix: the same per-model default, or no EOS.
5. **No in-tree test runs llama.cpp's vocab fixtures**
   (`models/ggml-vocab-*.gguf.inp/.out`); the matches `docs/server.md` cites
   were one-off. `deepseek_v4_tokenizes_as_llama_cpp` is ignored and skips
   without its model. Fix: an ignored test over the fixtures when
   `ref/llama.cpp` is present, or vendor them (MIT) for CI.
6. **Nits:** `render_core`'s comment promises a BOS fallback to the tokenizer's
   own token that the code does not have; `render_chat_jinja` drops the template
   error (`.ok()`), so the REPL reports "no usable chat template" even when the
   template refused the conversation on purpose.

Not read: `stream.rs`, `tools.rs`, `tool_schemas.rs`, `grammar.rs`, the
`jinja2_text` tests, the streaming-decode window, `hf/tokenizer.rs` past its
first 320 lines.

### B-SERVER-REVIEW-2026-12-21 — what a read of `infr-server` left open (2026-12-21)

**Tag:** serve · hardening · **Blocked on:** nothing (items 5 and 7 wait on the
owner)

A review of `crates/infr-server` (2026-12-21, read only, nothing run). Auth
(constant-time over every key, every route but `/health`), the per-key prefix
cache isolation, slot accounting and SSE framing held up. Not repeated here:
`B-PR-AUDIT-2026-11-26`, `B-SERVE-HANGUP-ACCOUNTING`,
`B-SERVE-PREFIX-CACHE-PARTITION-GAPS` and the rate-limiting decision in
`docs/server.md`.

1. **A `developer` message is dropped silently.** `dto_to_engine` passes the
   role through and nothing maps `"developer"`; Qwen3's template renders only
   user, system, assistant and tool, so the instruction vanishes and the request
   answers 200. llama.cpp maps it to `system`
   (`workaround::map_developer_role_to_system`), except for templates with
   `<|channel|>`. Fix: the same mapping, or refuse a role the template does not
   render. Other templates not checked.
2. **Stop strings have no length cap, and matching runs inside the shared GPU
   turn.** `StopMatcher::push` holds up to the longest stop, `find`s over all of
   it each token, and `longest_partial_suffix` can cost O(held²); `on_token`
   runs in the decode loop under the per-iteration GPU turn of
   `seam/runner/decode.rs`, so a ~2 MiB stop (within the body limit) slows every
   `--parallel` slot. Smaller instance: `repeat_last_n` up to `i32::MAX` builds
   `Penalties::apply`'s set over the whole prompt and reply each token. Fix: cap
   each stop's byte length (`400` naming `stop`); clamp `repeat_last_n` to the
   context.
3. **Whole-number floats refused for `max_tokens`, `max_completion_tokens`,
   `seed` and `top_k`** with a body-parse `400` naming no parameter; `n`,
   `top_logprobs` and `repeat_last_n` already accept them through
   `whole_number`.
4. **Fields ignored though `ChatRequest`'s doc says unsupported ones are
   refused:** `functions` / `function_call`, `parallel_tool_calls: false`,
   `stream_options` without `stream` (OpenAI answers 400), and `stop` under a
   forced `tool_choice` (`Plan::ForcedTool` in `run_prepared`, undocumented in
   `docs/server.md`).
5. **Decision: an unknown `model` falls back to the default entry**
   (`AppState::route`), whose doc says OpenAI servers "never 404 on the model
   name"; OpenAI answers 404 `model_not_found`. Under `infr multi` a misspelt id
   is answered by another model. Options: 404 with the error envelope, or keep
   the fallback and document it. `GET /v1/models/{id}` has no route either, so
   `models.retrieve` gets a bare axum 404.
6. **A forced tool named `auto`, `none` or `required` reads as the policy**
   (`tool_choice_str`, then `validate_tool_choice`). Fix: keep a named choice
   distinct from the policies.
7. **Decision: 500s echo internal error text** (`error_response`, `json_error`,
   `DoneGuard::fail` send `e.to_string()`, which can carry a model file's
   absolute path from `WeightWatch::check` or a `JoinError`'s panic text) to any
   client, keyless servers included. Option: log the detail, answer a generic
   message with the request id.
8. **A reply finished at the deadline can be labelled `length`:** `run_unary`'s
   `timeout_at` can fire after the job ends, and `StreamJob::finish` reads
   `deadline_hit` after `generate` returned.
9. **`host_gate` logs every refused request at warn**, at a rate an
   unauthenticated client controls.

Not read: the crate's tests past the auth, tenant, hang-up and body-limit ones,
`ChatStream` and `ConstrainedReply` internals, `ParallelSeam::checkout`, the
Metal and diffusion generators.

### B-GGUF-REVIEW-2026-12-21 — what a read of `infr-gguf` left open (2026-12-21)

**Tag:** loader · hardening · **Blocked on:** nothing

A review of `crates/infr-gguf` (2026-12-21, read only, nothing run) found no
real bug; the parser bounds counts, offsets, alignment, layout and block sizes,
and its block table matches ggml and the Prism fork. Left open:

- **Hardening: metadata expands in memory, and a split set keeps every shard's
  copy.** A `UINT8` metadata array of 16 Mi elements (`MAX_META_ARRAY_ELEMENTS`,
  a per-shard budget) decodes to 16 Mi `MetaValue`s, about 32 bytes each, and
  `Gguf::open_split` keeps every shard's `ShardParts.metadata` until `assemble`
  drops all but the first, so N crafted shards cost about N × 512 MiB before any
  error. Fix: cut each later shard's metadata to its `split.*` keys after
  `check_shard_position`, or charge one budget for the whole set by decoded
  size.
- **Hardening: the Hugging Face path does not cap tensor dimensions.**
  `safetensors::parse_entry` and `hf::open_dir` accept any rank; the GGUF path
  refuses more than `MAX_TENSOR_DIMS`. Nothing downstream was found to assume 4
  or fewer.
- **Diagnostics:** a big-endian GGUF fails the version check in `read_header` as
  "GGUF version 50331648"; gguf.cpp checks `(version & 0xFFFF) == 0` and names
  the endianness mismatch.
- **Decision: invalid UTF-8 in a metadata string refuses the file**
  (`Reader::read_gguf_str`), where gguf.cpp accepts it. Keep refusing, or decode
  lossily outside the architecture and tensor names; either way the doc comment
  should say which.
- **Nits:** `tensor_byte_count_overflow_errors` does not assert which check
  fired; `real_model_if_path_set` skips silently when `INFR_TEST_GGUF` is unset.
- **Not reviewed:** the middle of `dequant/affine.rs` (`factor_q2_k` to
  `factor_q6_k`), `hf/config.rs` beyond `gguf_shape`, `hf/tokenizer.rs` beyond
  `vocab`, and the `exl3/exl3_tests.rs`, `hf/hf_tests.rs` and `hf/exl3_tests.rs`
  modules.

### B-GGUF-STRICT-KEYS-OPEN — open owner questions on strict GGUF keys and nested arrays (2026-12-09)

Follow-up questions left open from the GGUF parser hardening slice:

- **Refusing arrays of arrays, empty keys, and keys containing a NUL byte**, as
  `gguf.cpp` does (`MAX_META_DEPTH`'s doc claims nested arrays exist in the
  wild, though llama.cpp cannot load them).
- **Wrong-typed `split.count`**: a non-integer `split.count` currently sends
  `Gguf::open` down the single-file path where llama.cpp throws; decide whether
  to enforce the expected integer type on `split.*` keys at parse or open time.

### B-DENOISE-SEED-STALE — denoise may self-condition on stale logits after a failed step (2026-12-24)

A library caller that passes `sc_logits` right after a FAILED denoise step on
Vulkan can read zeros (a new ping pair), an older step's logits (the step failed
before the flip) or the old seed: `prepare_sc_ping` seeds only a new pair. No
caller in the tree does this: a block returns on any error and starts without
self-conditioning.

**Fix:** a flag on the slot saying the read half holds the last step's output,
cleared when a pair is made or a step without self-conditioning starts, and set
at the flip. A self-conditioned step that finds it clear seeds from full-length
logits or returns an error.

### B-META-WRONG-TYPE-LEFTOVERS — diffusion-gemma `diffusion.eb_*` metadata types (2026-12-09)

- **Real `diffusion-gemma` `diffusion.eb_*` types:** verify on a real GGUF
  whether `diffusion.eb_*` keys are numeric or strings (if strings, parse them
  explicitly).

## Sampling review 2026-12-07

A read-only pass over sampling in `crates/infr-llama` (`sampling.rs`, the host
path and the GPU `Op::Sample` / `Op::Argmax` gate in the seam runner, the
penalties, `logit_bias`, seeding and the RNG, and how server fields map onto
them), compared with llama.cpp's `common/sampling.cpp` and
`src/llama-sampler.cpp`. B92 (the gate's cost), `83e5dac3` (top-k ties), B195
and `B-DECISIONS-2026-11-25` item 9 (temperature before top-p: decided, not
built) covered parts before; since then `logit_bias`, `min_p`, the index
tie-break, `math::exp_slice` and `token_logprob` landed, and the RNG, the
chain's draw accounting and the Metal sampler had not been read for these
properties. Findings were confirmed by reading the code around each site; the
seeding arithmetic was recomputed. Nothing was built or run.

**Checked and sound (by reading):** temp at or below 0 and top_k 1 take `argmax`
(strict `>`, lowest index wins, NaN skipped), as llama.cpp's greedy does, with
penalties and bias applied first, and `argmax.comp` breaks ties the same way;
top_k 0 or at least the vocabulary means all of it; top_p 0 keeps one token and
1 or more keeps all; min_p 0 changes nothing (a bit-identity test pins it), 1
keeps the tied maxima, and its cutoff matches llama.cpp's; repeat, frequency and
presence penalties match `llama_sampler_penalties_apply` and saturate;
`logit_bias` ids past the vocabulary are a 400, values are limited to ±100, and
bias is applied before penalties as llama.cpp's chain does; an absent seed uses
`sampling.seed` or the clock and each sequence gets its own RNG; the softmax
subtracts the max first and `math::exp_slice` gives the same bits on every SIMD
tier; `token_logprob` sums in f64 and clamps NaN or -inf; the GPU gate's
`min_p`, `logprobs`, grammar and penalty exclusions hold; `sample_topk.comp`'s
selection, tie overflow and CDF match the host's order; all -inf or NaN rows
neither panic nor return a NaN id.

**Not read:** MTP sampling (`seam/model/spec.rs`), `moe_sample.comp`,
`dg_eb_sample.comp`, `argmax_prob.comp`, `/v1/completions` beyond its field
list.

## Tokenization review 2026-12-07

A read-only pass over tokenization: `crates/infr-llama/src/tokenizer.rs`
(building the tokenizer from GGUF metadata, `register_token_types`,
`SpecialStrip`, `build_spm_tokenizer`, the pre-tokenizer per
`tokenizer.ggml.pre`), `crates/infr-gguf/src/hf/tokenizer.rs`, and how chat,
completions and the REPL encode and decode, compared with
`ref/llama.cpp/src/llama-vocab.cpp` and `unicode.cpp` at `d8c5a344f`
(2026-12-04) and the HF tokenizers source. B104 and B166 covered parts before.
`tokenizer.rs` changed with B104's own slice (`ef428f58`, `0173717d`) and again
on 2026-11-16 (`2c41814f`, `f2531c4a`); the logprob and `/v1/completions` code
in `chat/renderer.rs` (`token_bytes`, `byte_level_bytes`, `with_bos`) landed
after every earlier tokenizer entry and had not been reviewed, and
`hf/tokenizer.rs` gained the HF-directory path; upstream added the `glm5`,
`inkling2`, `domyn-edge` and `qwen4` pre-types and
`tokenizer.ggml.metaspace.prepend_scheme`. Findings were confirmed by reading
the code around each site; the logprob count was read twice, independently, from
the cached Gemma 3 1B GGUF's metadata with a stdlib script. Nothing was built or
run.

**Checked and sound (by reading):** every pre-type infr maps exists upstream,
and the QWEN2, LLAMA3, QWEN35 and DeepSeek regexes match llama.cpp's behaviour;
`ignore_merges` matches per name except as below; WPM, UGM, RWKV and plamo are
refused, not guessed; BPE's prefix space and NFC handling match llama.cpp (both
differ from HF on decomposed input); the SPM prefix after specials and
user-defined tokens, empty stretches, and Phi-3 / jina `lstrip`/`rstrip` match;
special-token parsing is on in chat, completions, the REPL and token counting
alike (`docs/server.md` records the policy); byte fallback and the streaming
window across split characters are right; UNKNOWN and CONTROL tokens are hidden
on decode as llama.cpp's `token_to_piece` does; NaN scores, merges naming an
unknown token and encode errors are handled without a panic; BPE merging is not
quadratic.

**Not read:** `infr-chat` template rendering, `hf/hf_tests.rs`, llama.cpp's SPM
session internals (score tie-breaks), and `tokenizer_st_partition`'s match order
against HF's leftmost-longest.

### B-STREAM-TAIL-LEFTOVERS — what the held-tail flush left open (2026-12-07)

A non-streamed reply now returns a held incomplete UTF-8 tail as U+FFFD
(`finish_stream`, `RequestCtx::with_tail_flush`). Left open:

- **SPM tails give one U+FFFD per held byte** (ByteFallback's rule), where
  llama.cpp's server gives one per incomplete sequence. Folding a trailing run
  cannot tell a genuine U+FFFD apart without the raw bytes. Needs a decision:
  accept the difference, or carry the raw bytes to the flush.
- **`infr run` does not flush** at the end of a turn (no `RequestCtx`), so its
  REPL and one-shot output still drop a cut character. Whether it should is
  open.
- **No test reaches the flush in two paths**: the Metal speculative path refuses
  `logit_bias` (`refuse_seam_only_fields`) and cannot run on Linux CI, and the
  parallel path is the Vulkan multi-slot server, which CI cannot run. Their
  wiring is checked by review only. (The MTP CPU path's flush is now covered by
  `mtp::tests::mtp_cpu_uncancelled_generates_and_flushes_tail_on_request`.)
- **The Metal changes were not compiled locally** (no Apple C toolchain on the
  Linux box that wrote them); macOS CI is their only check.

### B-TOK-MMBERT-STRIP — `SpecialStrip::of` lacks llama.cpp's `mmbert` rule (2026-12-07)

`SpecialStrip::of` (`crates/infr-llama/src/tokenizer.rs`) ports llama.cpp's
whitespace stripping around special tokens for Phi-3, jina and modern-bert, but
not its `mmbert` rule. Nothing maps `mmbert` yet, so it has no effect today;
port the rule in the slice that maps it. Verified by reading.

### B-VULKAN-REVIEW-OPEN — open Vulkan routing questions only other vendors' hardware can answer (2026-12-08)

**Tag:** vulkan · perf · **Blocked on:** an Intel Arc Alchemist card (the Arc
items) and an NVIDIA GPU with cooperative matrix (the NVIDIA item)

What is left of the 2026-07-31 multi-vendor review (`docs/perf/vulkan-review.md`
has the detail). Each was read off the tree on 2026-12-08 and none has been
measured.

- **`gemm.cm8` on Arc.** Default `false` (`gemm.cm8` in
  `crates/infr-vulkan/src/tuning/families/gemm.rs`), because llama.cpp documents
  a cooperative-matrix regression on Intel pre-Xe2. The `nc_mmq` vs `_cm8`
  `native_gemm_warp` prefill gap was never measured in infr, and the regression
  may be stale on current Mesa. Measure
  `INFR_TUNE=gemm.cm8=true infr bench <gguf> -p 512 -n 0 -r 3` alternated with
  the default, plus the GPU-gated parity tests; a win becomes a `table.toml`
  row. The Xe1 iGPU is not the right part.
- **A bm=64 `attn_nc_fa` build.** `attn_nc_fa_spv` (`kernels/attn.rs`) has bm=32
  and bm=16 builds only. Worth building only if `gemm.cm8` stays opt-in on Arc
  and attention is a measured share of its prefill.
- **`nc_mmq` and `nc_fma` on Arc.** Whether both non-coopmat GEMM arms are tuned
  for Alchemist was never measured (no Arc card here).
- **Note, not a question: decode int8 dtype set.** The review's question of
  unifying it across Intel and NVIDIA is moot: `mmv_mw.decode_int8@<dtype>` is a
  per-format tuning parameter now.
- **NVIDIA flash tile.** 48 KB of shared memory makes `flash_bm` and
  `flash_reg_br` pick the half-size tiles. Profile pp512 with `INFR_PROF_OPS=1`:
  under about 20% of prefill in attention the tile is not the lever; over about
  40% a register-heavy redesign is worth scoping.

### B-DECODE-QUANT-Q8-FUSION — fuse the int8 activation quantize into its producer (2026-12-21)

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX is bound by per-dispatch cost: 511 dispatches and 399 barriers per
Qwen3-0.6B token, `quant_q8` alone 112 of them at about 15% of device time
(`docs/perf/vulkan-decode.md`, "Where shallow decode time goes").

- **The work:** have the kernel that produces a GEMV's input (the RMSNorm, the
  residual add) also write its int8 blocks and scales, so the separate
  `quant_q8` dispatch and its barrier go; check whether any input is still
  quantized more than once. Then the same for `rmsnorm` into the GEMV prologue
  if the first lands.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; on Vulkan and Metal, with the
  tuning-table exposure AGENTS.md asks for if it is not a pure win.
- **Measure:** `tg128@d0` and `tg256@d16k/d32k` on Qwen3-0.6B and 8B, XTX and
  Raphael, ABBA under `gatr perf`, dispatch count before and after.

### B-F16-GEMV-STRUCTURE — F16 weights run fallback kernels at every m (2026-12-21)

ERNIE F16 on the XTX is 0.17-0.46x llama.cpp at `pp2` to `pp16`, 0.52x at
`tg128@d0` and 0.45x at `pp512@d0` (2026-12-21 standard sweep); the profile and
the routing are in `docs/perf/vulkan-decode.md`, "F16 weights on the RX 7900
XTX". Owner's order (2026-12-22): S1 before `B-DECODE-QUANT-Q8-FUSION`, S2 and
S3 after it.

- **S1, routing (decode and m=2..8):** the F16 builds of `native_gemv_bf16.comp`
  (`native_f16*`, `native_mrow_f16*`, widths from `gemv.f16_rows`) exist and
  nothing in a model run selects them. Route F16 from `float_linear` to
  `linear_native_at`, `linear_add_native_at` (m=1) and `linear_native_mrow_at`
  (m=2..8). The route must keep the old kernels where `in_f` is not a multiple
  of 32, which the recorder refuses. It must also pin these pipelines, BF16's
  included, to 8 lanes or more (32 always works on the native path), or take
  plan 10 S3's width mechanism: `native_gemv_bf16.comp` sizes `part` by `MAX_SG`
  for subgroups of 8 lanes or more, so a device that offers 4 to 32 and picks 4
  would overrun it. The BF16 cases then need a rerun. Math stays f32 but the sum
  order changes, so the F16 models' tolerance rows (ERNIE, LFM3) must hold. Then
  measure `gemv.f16_rows` 1, 2 and 4; no speed is claimed yet. Owed before that:
  the `f16_gemv_matches_its_emulation` and `chunked_f16_gemv_matches_unchunked`
  GPU tests on the XTX.
- **Order model, low priority, does not block the routing:** model RADV's order
  for the two-chunk multi-row step (k > 512), which `Order::Dot8Rows` does not
  match bit for bit (`docs/testing/gpu-tolerance.md`, "F16 GEMV per-kernel
  cases"). First guess to try, untested: one chain over both chunks in
  `DOT8_CHUNK_ORDER`'s element order.
- **S2, m=9..16:** an `MR=16` band, its crossover against the FMA tile measured
  on the XTX.
- **S3, large prefill:** win `pp512` back without the coopmat accuracy loss the
  RDNA3 row avoids: either a coopmat GEMM that keeps the activations' low bits
  (unproven guess at the cause, needs the tolerance harness first), or a better
  FMA tile (wide weight loads, larger BK).
- **Also:** `rope_f16_dyn_bda` at 13.6 us and `attn_kv_dyn_bda` at 9.2 us per
  decode call, against about 3.4 us for the quantized models' fused norm+RoPE;
  look once S1 lands.

### B-BENCH-DG-METAL-LATE-REFUSAL — `infr bench` refuses Metal off macOS only at run time (2026-12-21)

`infr bench`'s diffusion-gemma arm in `crates/infr-cli/src/cmd/bench.rs` still
compiles a Metal arm on every target and refuses it at run time, the shape plan
42 R2 removed from `build_chat_model` (which now refuses through `ChatBackend`
before any model file opens). The work: refuse Metal at backend selection there
too, with a test that a missing GGUF gets the Metal message, not a file-open
error. Found in the R2 review; not run.

### B-DELTANET-LAYER-MAJOR-UNTESTED — streamed qwen35 prefill runs layer-major with no test (2026-12-21)

A dense qwen35 (gated DeltaNet) model that overflows VRAM gets
`Backend::dense_paged()`, and with it layer-major prefill by default
(`paging.layer_major.unwrap_or(streaming)`): the only architecture gate at both
`layer_major_prefill` call sites in `seam/runner/prefill.rs` and
`seam/runner/decode.rs` is `!e2b`, and `dense_stream_groups` streams every
layer's FFN groups, DeltaNet layers included. Nothing tests it: the Vulkan
layer-major identity test,
`gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major`
(`tests/cpu_backend/dense_stream.rs`), runs Qwen3-1.7B only. A chunk-order
mistake in the conv/S state carried between chunks inside one layer would go
unseen.

- **The work:** the same identity test (layer-major against chunk-major, bit for
  bit, forced streaming) on a qwen35 model, run on the RX 9060 XT
  (linux-9060xt); or a gate refusing layer-major for recurrent layers if it
  fails.
- **Evidence:** read from the tree at `3bac5cd7` in the plan 42 R1 review; not
  run.

### B-SYNTHETIC-FIXTURES-LEFT — architectures without a synthetic fixture, and the harness work they wait on (2026-12-08)

**Tag:** testing · **Needs:** the decode-path decision (item 1) before any
fixture is built

The rules are in `docs/testing/synthetic-models.md`. Checked against
`crates/infr-llama/tests/` on 2026-12-08, an architecture in
`crates/infr-llama/src/arch.rs`'s `ALL` has a synthetic fixture when a
`synthetic_*.rs` test builds a GGUF declaring it: `deepseek2`, `deepseek32` and
`deepseek4` (`synthetic_deepseek2/`, `synthetic_deepseek4_llama_cpp.rs`),
`gemma3` (`synthetic_gemma3_linear_llama_cpp.rs`), `gemma4`
(`synthetic_gemma4.rs`), `qwen3` (`synthetic_qwen3_yarn_llama_cpp.rs`), `lfm3`
(`synthetic_lfm3.rs`), `llama` (`synthetic_float_stream.rs`, a float-weight
stream test, not a logit golden) and `ernie4_5-moe` (`synthetic_moe()` in
`tests/support/routed.rs`, used by `cpu_emulation.rs` and `gpu_tolerance.rs`).
Mistral Large 3 rides `deepseek2`'s harness.

**Still without one:** `qwen2` (only a safetensors directory,
`synthetic_qwen2_dir` in `hf_safetensors.rs`, not a GGUF), `qwen3moe`, `qwen35`,
`qwen35moe`, `llama4`, `diffusion-gemma`, `bitnet`, `bitnet-b1.58`, `deepseek`
(the original MoE, not `deepseek2`), `smollm3`, `ernie4_5`. Real-model coverage
when the checked-in table was written (not re-checked): the `qwen3moe`,
`qwen35moe`, `llama4` and `diffusion-gemma` tests all need a fixture file that
is absent on a bare runner, so they skip and report green; `bitnet-b1.58` had no
test at any tier; `qwen2` had one `#[ignore]`d GPU test. Model-level quant
coverage of the dtypes beyond the seven `Fill::Quant` originally mapped was not
re-counted; the old "13 of 24 never run through a model load" figure is dropped.

The order the plan set:

1. **Decide the decode path:** extend the harness to the decode loop, sampling,
   tokenizer and chat template, or state that synthetic fixtures cover load and
   prefill only. Decide before building fixtures.
2. **Fill the fully dark architectures first:** `bitnet-b1.58`, `llama4`,
   `qwen3moe`, `qwen35moe`, `diffusion-gemma`.
3. **Then those whose real fixtures are worth deleting:** `qwen35moe` and
   `qwen3moe`, then `deepseek2` (9.7 GB) and `deepseek-moe-16b` (11 GB).
4. **Adversarial variants last** (512 experts, a wrapping KV ring): a dims
   change once the shapes exist; B70 is the case that needs them.

### B-MACOS-DEFAULT-BACKEND — on macOS the default backend is Vulkan, not Metal (2026-12-08)

**Tag:** cli · **Needs:** a Mac to verify on (none here)

`resolve_backend` in `crates/infr-cli/src/backend.rs` ends in
`Backend::Vulkan(None)` on every OS when neither `--dev` nor `INFR_DEV` (or
`[device] dev`) is set. `parse_dev_spec` maps only the literal `metal` to
`Backend::Metal`. A Mac user therefore gets Vulkan by default and must pass
`--dev metal`; whether Vulkan runs there at all (MoltenVK) is unverified.
`docs/setup.md` and `docs/README.md` now say so.

**Fix to consider:** default to `Backend::Metal` under
`cfg(target_os = "macos")` when neither is set, with a test of
`resolve_backend`'s default. Unverified on Mac hardware: CI's `macos-15` job
runs the Metal tests but has no GPU path through the CLI default.

### B-METAL-BENCH-DRIVER — Metal's benches have no segmented runner (2026-12-09)

**Tag:** metal · bench · **Kind:** deferred work · **Blocked on:** a Mac to run
it on (none here)

The Vulkan benches go through `infr_vulkan::bench::run`, which cuts their ops
into segments by measured GPU time against the submit budget, and the
`bench_seam` guard fails a raw-recorder bench (`docs/perf/benchmarking.md`, "Why
the runner exists"). Metal has neither. Its benches (`crates/infr-metal/tests/`:
`gemv_bw`, `moe_bw`, `deltanet_bw`, `dispatch_overhead`) run one graph execute
per rep on the host clock, with no splitter; no hang has been observed there, so
this is a missing guarantee, not a known defect.

**What is left:** a Metal sibling of the runner over the shared policy
(`infr_testkit::bench`'s `reps_for`, `best_of`, `gbps`, and the budget and cut
decision the Vulkan runner takes from `segment_cut` and
`infr_core::SUBMIT_BUDGET_NS`), reporting per-segment GPU time. `segment_cut` is
`pub(crate)` in `infr-vulkan`, so reuse from `infr-metal` means lifting it into
`infr-core`. The GB/s arithmetic is also duplicated in `bandwidth_probe::gbs`,
`interconnect_probe::gbs`, `bw_scan` and the Metal benches;
`infr_testkit::bench` has `gbps`, which those could call.

**New requirement beyond the original plan:** a guard test that fails a raw
Metal bench outside an allow-list, shown to fail on a planted one (the original
plan had a guard for Vulkan only).

**Why it waits:** it needs a Metal device to time anything, and macOS compute
timeouts are unknown (`B-DISPATCH-SEAM-UNKNOWNS`), so the budget has nothing to
be checked against here. **What would settle it:** a Metal bench that reports
per-segment GPU time through the driver, run on a Mac.

### B-DISPATCH-SEAM-UNKNOWNS — dispatch-seam questions that were never measured (2026-12-08)

**Tag:** vulkan · metal · macos · dispatch · **Kind:** open questions ·
**Evidence:** none; each is unmeasured, listed so a later session need not
rediscover them

- Whether parallel forwards on one backend corrupt `ForwardClock` (it diffs
  backend-wide atomics; contamination is inferred, unconfirmed). Settled by:
  running two forwards on one backend and comparing the clock's diff against
  each forward's own timestamps.
- The real hang limits on ANV and on other discrete GPUs (`WATCHDOG_NS` is 2 s,
  measured only on RADV, 2.06 s, and AMD Windows TDR). Settled by: the existing
  `crates/infr-vulkan/tests/dispatch_budget_probe.rs` (`INFR_PROBE_ROWS`,
  `INFR_PROBE_PIECES`) run per driver; it deliberately resets the GPU.
- macOS compute timeouts. Settled by: a Metal equivalent of that probe, which
  does not exist yet.
- Decode replay with KV overflow to host on a discrete GPU. Settled by: a replay
  run on a discrete GPU with `INFR_KV_OVERFLOW=1`. Replay records no timestamps,
  so time it with `INFR_PROF_OPS=1` plus `INFR_SEAM_REPLAY=0` (that run takes
  the static walk with the live cap, so its per-op times are a stand-in, summed
  over the segments the replay would use, not replay's frozen-cap submits
  measured directly), or by host timing.
- Whether a 70B decode on an integrated GPU stays under 2 s. A Q4 70B is about
  40 GB and the Raphael boxes have 32 or 64 GB of DDR5. Settled by: timing one
  decode submit against `WATCHDOG_NS` on the 64 GB machine
  (`raphael-radv-ddr5-6000-64gb`, the Linux box), or on the 32 GB one with
  weight streaming.

### B-QUANT-Q8-POOLED-REUSE — hand-rolled pooled `quant_q8` blocks (2026-12-21)

`quant_q8_pooled` in `crates/infr-vulkan/src/adapter/linear_route/q8.rs`
allocates the pooled `qa`/`dact`/`sact` buffers and records `quant_q8`; only the
`exp_int8` `kq_warp` arms use it. The same hand-written block is in the q2_warp
decode arm and the `mmv_mrow` and plain `mmv` tiers of `fused_add_gemv`
(`adapter/lower/linear.rs`), and in `quant_linear`: the q2_warp decode and
verify arms, the `mmv_mrow` tier, the `untiled_int8_chunk` prepass, and the two
`mmv` tiers at its end. Moving them onto the helper removes the drift risk of
copies; it is a pure move, to land apart from any behaviour change.

### B-MMV-HOST-REF-GAPS — small errors the Q2_K/Q3_K host test misses (2026-12-23)

**Tag:** vulkan · tests · **Kind:** accepted for now (owner, 2026-12-23), to
close later

`mmv_mw_q2k_q3k_match_host_reference` scores an error against the sum of the
terms' sizes (bound `Q23_HOST_BOUND` = 1.5e-7). Dividing by the result, as it
used to, saw some errors this misses. From a CPU replay of the test's data:

- **One sub-block's scale off:** the old form saw a relative error between about
  5e-7 and 2e-5 earlier, on roughly two thirds of Q2_K's sub-blocks at width
  2048 and a third of Q3_K's at 6144; for most Q3_K sub-blocks the new one is
  the earlier. The new one sees every gain above 6e-5, and a scale rounded to
  f16 once too often costs up to 4.9e-4.
- **A one-unit integer slip in one single row:** missed at 28 to 29 of about
  1.57 million places on Q2_K 2048x6145, and 4 of about 786,000 on Q3_K
  6144x2048. A slip in every row, as a shader bug makes, is always caught (at
  least 3 times the bound).

**To do:** find a check that sees both without failing on a correct card;
dividing by the result fails Q2_K 2048x6145 with no mistake planted. Ideas, none
tried: compare the integer sums exactly, apart from the float scales; or choose
inputs whose outputs do not cancel. Plant both kinds and see them go red.

### B-MMV-FLOOR-METRICS — two `native_mmv_mw` tests still divide by the result (2026-12-23)

**Tag:** vulkan · tests · **Kind:** open, needs the owner's OK for a changed
metric

`mmv_mw_q5k_match_host_reference` and `mmv_mw_matches_native_mmv`
(`mmv_mw_parity.rs`) divide the error by the output, past an absolute floor: the
same weakness on cancelling outputs. **To do:** score them against the sum of
the terms' sizes, as the Q2_K/Q3_K test does (`mmv_mw_matches_native_mmv`'s
reference is another GPU kernel, so that one first needs a host replay of the
Q4_K and Q6_K terms, which the file does not have). Also, the Q5_K section's
header comment says Q2_K needs no min term, which is false (`unpack_q2k` and the
shader's Q2_K arm both subtract one); correct it with that work.

### B-VULKAN-DENSE-PAGER-LOCK — the static forward locks the dense pager once per op (2026-12-23)

**Tag:** perf · vulkan

`execute_static` (`infr-vulkan/src/adapter/exec.rs`) calls `dense_paged()` for
every op, and that takes the dense pager's mutex only to ask whether a pager
exists. The answer could be read once per forward, if no pager can appear or go
during one (not checked). The cost is unmeasured.

### B-DG-SAMPLER-CHUNK-ROUNDING — the entropy-bound sampler can fall through to the last token (2026-12-23)

**Tag:** accuracy · vulkan · DiffusionGemma

Pass 3 of `dg_eb_sample.comp` picks a chunk by `running + sum >= target`, then
rescans it for `cum >= target - running`. The two can round apart, and the scan
then ends at the vocabulary's last token instead of one in the chunk, which
`Op::EbSample`'s definition does not allow. Read, not observed; expected to be
rare. **Fix:** make the rescan end at the chunk's last token with a nonzero
probability, or test both with the same expression, and add a row to
`eb_sample_parity` that hits it (red before the fix).

### B-DG-TOLERANCE-CASE — DiffusionGemma has no tolerance case, and the emulated gate would refuse one (2026-12-23)

**Tag:** tests · vulkan · DiffusionGemma

`gpu_tolerance.rs` has no DiffusionGemma model. Adding one needs a decision in
the emulated gate first: the precision log counts the sampler's one-op graph as
a forward, and the CPU session never runs that graph, so `check_forwards_run`
would refuse the run ("GPU n, emulated 0"). **To do:** leave the sampler graph
out of the forward count, as the VRAM log does, then add the case.

### B-MRV-ROW0-XE1 — on the Xe1 the 8-row Q4_K verify kernel is compiled at another subgroup width than decode (2026-12-24)

**Tag:** vulkan · accuracy · intel · **Waits for:** the refactor on `main`, then
a check on the four AMD devices

`packed_metadata_matches_scalar_exact` (`tests/mmv_q4k_meta.rs`) fails on the
Xe1 (ANV): with `mmv_o4` off and `mmv_m4` on, row 0 of 5 or 8 rows
(`native_mmv_mrow_q4k`) differs in the last bit from the same row in a run of up
to 4 (`_m4`). The MX550 passes.

- **Cause:** `linear_mmv_mrow_rows_at` and `linear_mmv_mrow_fuseq_at` build
  their pipelines with `be.kernel`, so the driver picks the width. ANV fails to
  allocate registers for the 8-row build at SIMD16 and compiles it at SIMD8,
  while `_m4` stays at SIMD16; the partial sums are added in another order.
- **Shown by:** `INTEL_DEBUG=cs`, and the test passing with both call sites on
  `kernel_sg(.., self.sgp())`.
- **Fix to make:** that pin for the builds of up to 8 rows. The test exempts
  more rows, and on the Xe1 the pin makes `_m16` 20 to 29% slower.
- **Cost at up to 8 rows** (Q4_K, 1536 and 2048 wide, 1024 outputs, two runs
  under `gatr perf`): Xe1 8-row two-output build -3% to +18% time, all others
  level; MX550 level. An integrated GPU does not take that build by default.
- **Unchecked:** the 8-row builds of the other formats, the fused-quant call
  site, AMD (where the pin may change the width, and so the sums that
  `int8_mmv_reproduces_its_order_bit_for_bit` measures), and an Arc card, which
  takes the two-output builds by default from 2048 wide.

The exact bits are the test's claim, because verify must pick the token decode
would: don't loosen it.

### B-UNPINNED-SUBGROUP-WIDTH — kernels that add across lanes at a width the driver picks (2026-12-24)

**Tag:** vulkan · accuracy

A pipeline built with `be.kernel` names no subgroup width. A driver may then
compile two builds of one shader at different widths, as ANV does in
`B-MRV-ROW0-XE1`, and a floating-point `subgroupAdd` rounds differently. Read
from every `be.kernel` call in `recorder/` and the shaders' subgroup built-ins;
nothing was run.

- **Matters, two builds must agree bit for bit:** `native_mmv_mrow.comp`, called
  from `linear_mmv_mrow_rows_at` and `linear_mmv_mrow_fuseq_at`. Its header
  promises the "same subgroupAdd width", and `mmv_row1_bit_identical` and
  `mmv_q4k_meta` test the bits. The first compares 1 row with 3, so it never
  reaches the 8-row builds.
- **Last bits can move between drivers, no promise found between builds:**
  `native_gemv_mrow.comp` (`linear_native_mrow_at`; one build per format, and
  decode uses another kernel), `native_gemv_id.comp` and
  `native_gemv_id_multi.comp` (`linear_native_id_at`,
  `linear_native_id_multi_at` and their `_paged` twins, which are separate
  builds), `native_gemv_rm_v2.comp` (`linear_native_rm_v2_at` and
  `linear_add_native_at`, opt-in), `native_gemv_bf16.comp` and
  `native_gemv_bf16_anyk.comp` (`linear_native_at`, `linear_bf16_at`).
- **Cannot matter:** `moe_topk.comp` takes only a minimum and a maximum. The
  scalar `mla` builds and every other unpinned kernel use no subgroup
  arithmetic.

**To do:** pin the first group (above); compare all its row counts and formats
in `mmv_row1_bit_identical`; decide whether a paged expert build must match its
resident one bit for bit; and add a host test that fails when a shader with a
floating-point `subgroupAdd` is built without a width and is not on a list with
its reason.

### B-MLA-SG-BATCH-ORDER — a driver may fold `mla_sg`'s batch of keys into its running sum (2026-12-24)

**Tag:** vulkan · accuracy · amd · **Waits for:** the refactor landing

`mla_sg` keeps two running sums over the keys: the weighted V in `sv` and the
weights in `l`. It adds `MLA_SG_KB` keys up in `acc` and `psum` first, which
keeps the rounding error of a long sum small. Nothing in `mla.comp` makes a
driver keep that order.

**Seen on the RX 9060 XT under AMD's Windows driver 26.12.1** (`attn_mla`, 1 row
over 4096 keys): the RMS error is 2.0779 u·Σ|t| against a floor of 0.3887, so
`attn_mla_matches_its_emulation` fails there. That is what the scalar `mla`
reads (2.0635), which adds key by key. Six runs gave the same figure, half of
them without the pipeline cache.

| Device, driver                          | `mla_sg`, RMS over u·Σ\|t\| |
| --------------------------------------- | --------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | 0.3782                      |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | 2.0779                      |
| RX 9060 XT, RADV (Mesa 26.3.1)          | 0.3804                      |
| Raphael iGPU, Windows 26.12.1           | 0.3530                      |

The SPIR-V was byte-identical on both Windows drivers. The error is still under
a thousandth of the worst-case bound.

**Two experiments each fixed it**, with one of the two sums declared `precise`
and the other left as it is:

| `precise` on           | RX 9060 XT | Raphael |
| ---------------------- | ---------- | ------- |
| `acc` and the new `sv` | 0.3917     | 0.3898  |
| `psum` and the new `l` | 0.3917     | 0.3886  |

So the driver changes the additions of this loop, and on the RX 9060 XT pinning
either sum stops it for both. Which sum it changes is not shown. A guess: `l`,
because `measure_attention_orders` still reports `mla_sg batches` as matching
bit for bit there, which rules out a change to `sv` on its inputs, and it cannot
see the order of `l` (with Q zero every weight is 1 and their sum is exact). The
driver's machine code was not read.

**To do:**

- The fix, in every `mla_sg*` build: pin both sums, since a driver may change
  either. `precise` also forbids fusing the multiply and the add, so try an
  explicit `fma` under `precise` for `acc` first, and time both against today's
  kernel at depth, on this driver and under RADV.
- A test that sees the order of `l`: random scores over a V of ones, where
  `sv / l` is 1 to an ulp or two unless the two sums differ in order.
- **The same shape in other kernels**, read from the shaders, nothing run: an
  inner sum added to a running one with nothing that pins the order. The rest of
  the precision suite passes on 26.12.1, so only builds without a deep case are
  open: `attn_nc_fa`'s `_pvfull`, one-head, `_g4`, `_r64` and hd512 builds, and
  `attn_nc_fa_hd256_g2` past 512 keys (64 keys into `acc_o`, 8 partial sums into
  `lrow`); `attn_flash` and `attn_flash_partial` (64 weights into `lrow`,
  `FLASH_THREAD_ROW_SOFTMAX`); `attn_kv` past one `TILE`; `mla_sg_ff` and
  `mla_sg_bias`; the K-quant `_fa` GEMM twins. The dequantizing GEMVs have it
  over a few steps only. Add a 4096-key case for each attention build first.
  `native_gemm.comp`, `sample_topk.comp` and most `native_gemm_mmq_*` files were
  only searched, not read.
- **Comments that promise an order or bit identity nothing pins:**
  `native_gemm_mmq_iq2_s.comp`, `attn_decode.comp`, `attn_nc_fa.comp` (`GQA_G`,
  `ROWS64`), `attn_partial_mrows.comp` (`GQA_G`), `native_gemv_f32.comp`
  (`MROW`), `native_gemv_rm.comp` and `native_gemv_kq_fma_mrow.comp`. Pin the
  order or say it is measured, per driver.

### B-ATTN-DECODE-IDENTITY — AMD's 26.12.1 driver sums the one-head `attn_decode` differently (2026-12-24)

**Tag:** vulkan · accuracy · amd · **Waits for:** the refactor landing, then one
slice with B-MLA-SG-BATCH-ORDER

`attn_decode_is_bit_identical_to_attn_partial` and
`attn_decode_gqa_heads_are_bit_identical` fail on the RX 9060 XT under AMD's
Windows driver 26.12.1. The code from before the refactor (f9f6138c) fails them
too, so it is the driver.

| Device, driver                          | Both tests                       |
| --------------------------------------- | -------------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | pass                             |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | fail, 72 of 96 comparisons       |
| Raphael iGPU, Windows 26.12.1           | pass, 0 of 96 comparisons differ |
| RX 9060 XT and Raphael, RADV 26.3.1     | pass                             |

Each test stops at its first differing shape, hd128 gqa8 kv2048 c512, where
2,216 of 4,096 outputs differ. A run of every shape at a516e366, on both call
paths, shows which kernels differ:

- **The one-head hd128 build is the odd one.** All 12 shapes without a sliding
  window differ from `attn_partial`, from 40 keys to 32,768. The 11 of them with
  an even number of query heads per kv head differ from `attn_decode_g2` and
  `attn_decode_g4` in the same number of outputs, by the same largest distance.
- **`attn_decode_swa`** differs in 2 of 5 shapes, by at most 64 ulp in 41 of
  2,048 outputs.
- **The hd256 and hd512 builds** are identical in every shape.
- The distance grows with depth, from 79 ulp at 40 keys to 14,979 ulp at 32,768.
  It is the largest of any output, small ones included, so it says nothing about
  the error.
- **How accurate the differing kernels are on this driver is not known.** No
  test holds an `attn_decode*` kernel to a reference:
  `attn_decode_matches_its_emulation` runs `attn_kv` and `attn_partial`. They
  were covered only by being bit-identical to `attn_partial`, which the one-head
  hd128 build and `attn_decode_swa` no longer are. The one-head build runs
  models with a 128-wide head and as many kv heads as query heads.

**What a user sees: nothing within one run on this card.** Under this driver
`attn_split.decode_gqa_heads` is a fixed 2 on both devices, a layer's head
counts do not change, and decode's chunk never passes `ATTN_DECODE_MAX_CHUNK`.
So depth moves no layer from one of these kernels to another. The rows that set
a ladder, which does change with depth, are for the Xe1 (ANV), the MX550
(NVIDIA) and the RX 9060 XT under RADV.

**The cause is not shown.** A guess is the one behind `mla_sg`: nothing in
`attn_decode.comp` pins the order or the contraction of its sums.

**To do:**

- Compare the driver's machine code of `attn_decode`, `attn_partial` and
  `attn_decode_g2` at hd128 gqa8 kv2048 c512.
- Score `attn_partial`, `attn_decode`, `attn_decode_g2` and `attn_decode_swa`
  against an f64 host reference at every shape, and add a precision case that
  runs `attn_decode*` itself.
- Then pin the sum, and time today's kernel against it at 16k and 32k, on this
  driver and under RADV. The tests stay as strict as they are.
- Until then a run on 26.12.1 is expected to fail both tests at that shape with
  that count. Another shape or count is a new finding.

### B-XE1-MROW-TWO-OUTPUTS — on the Xe1 the four-output int8 GEMV is slower than the two-output one (2026-12-24)

**Tag:** vulkan · perf · intel · **Waits for:** the speed round

`mmv_mrow.o4_all_widths` is on by default on an integrated GPU, from
measurements on the Raphael iGPU. On the Xe1 (Mesa ANV 26.3.1) the four-output
layout is the slower one at every row count run. Q4_K, kernel level,
prequantized activations, 1024 outputs, median of 6 alternated samples under
`gatr perf`:

| Rows | 1536 wide, four / two outputs | 2048 wide, four / two outputs |
| ---- | ----------------------------- | ----------------------------- |
| 1    | 433 / 352 us                  | 498 / 378 us                  |
| 2    | 516 / 393 us                  | 601 / 471 us                  |
| 4    | 663 / 494 us                  | 785 / 521 us                  |
| 8    | 959 / 619 us                  | 999 / 669 us                  |

Single-row Q4_K decode takes `gemv.kq_warp` there, so a gain is expected only in
short turns of 2 to 8 rows. **To do:** the same for the other formats, a
model-level A/B (`o4_all_widths=false` with `o4_max_in_f=0`), then the tolerance
rows, since the layout changes the order of the sums
(`docs/plan/41-gpu-order-emulation.md`). Only then a device row.

### B-IQ1-GEMV-SLOW-MX550 — the expert kernels copy their grid table for every output row, which dominates Iq1S and Iq1M on the MX550 (2026-12-24)

**Tag:** vulkan · perf · nvidia · moe

`real_dims_all_grid_formats` fails its time limit (`DISPATCH_LIMIT_US`) on the
MX550 (driver 620.85.02) for the Iq1S and Iq1M gate dispatches, at 4.2 to 4.4
ms; all 112 banks match the host. Running out of memory hid this before.

**Cause:** `grid_init()` copies the whole table into shared memory in every
workgroup, and `native_gemv_id_multi.comp` runs one workgroup per output row.
The fastest of three alternated runs under `gatr perf`, 8 experts, against a
timing-only build that copies just the first 64 words:

| Format | Table  | gate, copy / none | down, copy / none |
| ------ | ------ | ----------------- | ----------------- |
| Iq1S   | 16 KB  | 2348 / 670 us     | 7421 / 929 us     |
| Iq1M   | 16 KB  | 2372 / 710 us     | 7514 / 997 us     |
| Iq2S   | 8 KB   | 1062 / 697 us     | 3069 / 741 us     |
| Iq2Xs  | 4.5 KB | 702 / 671 us      | 1576 / 744 us     |
| Iq2Xxs | 2.5 KB | 691 / 710 us      | 922 / 706 us      |

The driver's statistics give a stack of 0 for each kernel and a local memory of
0, but for one implausible 2^36 bytes on Iq1S, so nothing points to a spill. The
test times one dispatch after one warm-up and reads above the 2.4 ms here,
probably from lower clocks.

**To do:** keep the table in a buffer that is read directly, as the comment on
`native_id_sg_choice` proposes, or give a workgroup more output rows, which that
comment records as a loss for the gate shape on another card. Either is a kernel
change: bit identity against today's build, then timing on every device class.
The limit is not raised or skipped before that.

### B-CONFIG-KEY-NO-READER — no test fails when nothing reads a key's `Config` field (2026-12-24)

`env_layer_reads_every_key` shows that each `config::manifest::KEYS` variable
reaches the `PartialConfig`, and `manifest_paths_are_real_config_paths` that its
path is a field. Neither asks whether any code reads that field from the
resolved `Config`, so a setting whose last reader is removed still parses, loads
and does nothing, without a warning. `manifest_matches_the_tree` does not help:
the literal stays in the env layer.

**To do:** a check that each field behind a key is read outside `infr-core`'s
config layer, or a type that makes an unread field a compile error.
