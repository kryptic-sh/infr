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

### B-HANDOFF — where the work stands, for the next session or model (2026-12-16)

Read this first when picking up the project. Replace it, don't append to it,
whenever the state below changes.

**State (2026-12-16).** The orchestrating machine (mxaddict-pc: RX 7900 XTX
`Vulkan0`, Raphael iGPU `Vulkan1`, RADV) is back in normal mode and finishing
heapr. The owner's goal: heapr fully done, and every slice tested on every
machine with a session.

**Priority.** heapr (plan 36, `docs/plan/36-heapr.md`) first, on the owner's
direction of 2026-12-15; then back to the accuracy and perf queue (owner,
2026-12-12: accuracy and perf fixes only until infr beats llama.cpp on every
supported model, shallow and at 16k/32k). Planned features wait.

**Machines.** One orchestrating session decides what each does; device pages are
edited only by their own machine.

- mxaddict-pc (orchestrator): RX 7900 XTX + Raphael, Linux RADV.
- office-infr: Intel Xe1 (Mesa ANV) + NVIDIA MX550 (620.85.02).
- linux-9060xt-infr: RX 9060 XT + Ryzen 5 7600 iGPU, RADV.
- windows-9060xt-infr: RX 9060 XT + Raphael iGPU, AMD Windows 26.11.2.

**What each machine owns next (read your section).**

- **`office-infr` (Intel Xe1 ANV + NVIDIA MX550):**
  1. Heapr work done on `main` (`5800d299`, 2026-12-16):
     `B-S4D-RECYCLER-OTHER-MACHINES` (MX550 + Xe1 recycler on/off A/B), Plan 36
     S4c MX550 `memory.post_kv_reserve_mib` bisection (`(124, 128] MiB`, no
     row), `B-HEAPR-S5-UNRUN` ANV/NVIDIA legs (22/22 `infr-vulkan`, 28/28
     `infr-llama` on both GPUs), and `B-POOL-FIT-REQUEST-UNTRACKED` MX550
     opens/live-blocks check (ruled out; recorded in `docs/plan/36-heapr.md`).
  2. Next: its remaining parked branches (`office/s9-row-floor`,
     `office/xe1-localize`, `office/xe1-ub32-tap-probe`).
- **`linux-9060xt-infr` (RX 9060 XT + Ryzen 5 7600 iGPU, RADV):**
  1. `B-S4D-RECYCLER-OTHER-MACHINES` (the `linux-9060xt-infr` subsection).
  2. `B-FA-CAPTURE-GPU-REPLAY` (unblocks `fresh_acc` everywhere),
     `B-RADV-RDNA4-FLASH-FEW-ROWS` (finish 32k spread), and
     `B-RDNA4-ROUTE-TESTS-IGNORE-DEVICE-ROWS`.
- **`windows-9060xt-infr` (RX 9060 XT + Raphael iGPU, AMD Windows WDDM):**
  1. `B-S4D-RECYCLER-OTHER-MACHINES` (the `windows-9060xt-infr` subsection).
  2. `B-AMDWIN-UB-SPREAD-PARKED` (5 runs left), `B-GQA-FOLD-AMDWIN-AB-PARKED`,
     and the DXGI WDDM budget probe (`B-WDDM-CAP-NVIDIA-INTEL` / `B-HANDOFF`
     WDDM budget decision).
- **`mxaddict-pc` (orchestrator: RX 7900 XTX + Raphael, RADV):**
  - Heapr work on this machine is done; next is the post-heapr queue below
    (`B-RADV-RDNA4-FLASH-FEW-ROWS` on RDNA3, Windows-boot device pages, and
    v0.9.0 when the owner asks).

**heapr, plan 36.**

- On main: S1, S2, S3, S5, S4a, S4b (with office-infr's MX550 KV-pricing fix and
  linux-9060xt's unified-memory settle fix), S4c (with office-infr's drift-proof
  guard tests), and S4d Part 1 (`memory.act_pool_max_mib`, default 32). heapr
  0.2.1, 0.2.2 and heapr-vulkan 0.2.0 are on crates.io. The S4b-to-S4c stack was
  checked at `3caa274e` against `2f213db8` on all four machines: tokens
  identical everywhere, tolerance and parity unchanged, and only failures
  already in the backlog. One test S4c rewrote failed on the Xe1 from its own
  drifting precondition; office-infr's test fix closed that.
- **S4d** (the large-activation and recycler decision): Part 1
  (`memory.act_pool_max_mib`, default 32) is on `main`. On the RX 7900 XTX
  (Qwen3-30B-A3B streamed `Q4_K_M` under `INFR_VRAM_LIMIT=10g` and `Q8_0` 30.3
  GiB, `pp2048 -u 512` and `tg128` at `d0`/`16k`/`32k`, S4d part 1 build),
  `memory.act_pool_max_mib=512` cut prefill opens from 27 to 19 per 11 forwards
  (and to 5 with `memory.retain_mib=512` at ~320 MiB more peak) with every cell
  within ~1%, so default stays 32. Recycler on (64 MiB) vs off
  (`INFR_ACT_RECYCLE_MB=0`) was within ±1% on the XTX (up to +2% faster on
  `Q8_0` decode, peak −180–220 MiB), within 0.6% on the Raphael iGPU
  (`Qwen3-0.6B:Q4_K_M`, peak −63.8 MiB), and on `office-infr` (`5800d299`)
  0.980x–0.988x `pp2048` / 0.995x–0.998x `tg128` on MX550 (peak −160.0 MiB) and
  0.979x `d0 pp2048` / 0.995x–1.002x elsewhere on Xe1 (peak −120.0 MiB).
  Removing `kernels.vulkan.act_recycle_mb` is deferred pending the same recycler
  on/off check on the remaining offline machines (`linux-9060xt-infr`,
  `windows-9060xt-infr`; `B-S4D-RECYCLER-OTHER-MACHINES`).
- **`gpu-allocator` is completely removed** (no longer in workspace dependencies
  or dev-dependencies; `pool/differential_tests.rs` retired, with
  `pool/type_tests.rs` and `pool.rs` unit/GPU tests owning placement and policy
  coverage).
- **Acceptance per slice:**
  - linux-9060xt: RX 9060 XT and 7600 iGPU, RADV;
  - windows-9060xt: RX 9060 XT and Raphael, AMD Windows. Its Raphael 8B step is
    waived, since its memory guard kills it;
  - office-infr: Xe1 ANV and MX550 NVIDIA.

  Each gets NEW and OLD shas and runs the infr-vulkan ignored lib GPU tests,
  parity, `vram_limit_tests` + `vram_fill_tests`, `INFR_PROF_VRAM` on 0.6B and
  8B, and the token cmp. Each sends one report.

**Parked branches.** Each is named in its own entry; grep the backlog for the
branch name. linux-9060xt: `rdna4-linux/flash-few-rows`,
`rdna4-linux/fa-capture`, `rdna4-linux/mrows-min-rows-3-wip`,
`rdna4-linux/b108-gqa-share`. office-infr: `office/s9-row-floor`,
`office/xe1-localize`, `office/xe1-ub32-tap-probe`. windows-9060xt:
`windows-9060xt/ub-spread-parked`, `windows-9060xt/gqa-fold-parked`,
`windows-9060xt/refcache-floor-entries`; its `heapr-pool` and `heapr-guard` are
fully on main (patch-equivalent) and can be deleted. This machine:
`xtx-win/coopmat-neg-zero-parked`, `xtx-win/s6-pq2_0m-kv-parked`. Open outside
pull requests are under `pr/*`.

**After heapr, the orchestrating machine's queue.**

- The RDNA4 few-rows set on RDNA3 (`B-RADV-RDNA4-FLASH-FEW-ROWS`, plus the
  `fresh_acc` + fold + few-rows tolerance spread once `B-FA-CAPTURE-GPU-REPLAY`
  is answered; `radv-rdna3-flash-gqa-fold` itself has landed) and this machine's
  Windows-boot device pages (`rx7900xtx-amdwin`, `raphael-amdwin-6000`).
- **Release v0.9.0** (minor: `CHANGELOG.md` has Breaking entries) once heapr has
  landed; the orchestrator cuts it and the other sessions hold their pushes
  until it is published.

**Standing rules** (also in `AGENTS.md`): every change goes through a coder and
a separate reviewer; the full gate on the final tree before a push; watch the
pushed sha's CI and read the previous run's verdict before pushing (a push
cancels the run before it); heavy work under `gatr job`, measurements under
`gatr perf`; in low compute mode the full gate is CI's (push the reviewed slice
to a branch of our own, dispatch CI on it, fast-forward main when green).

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
  f32 router. The hack is `mmv_mw.moe_float` (see
  `B-ACCURACY-HACKS-AFTER-PLAN-23`).
- **Remove the old accuracy hacks after plan 23** (S10): double computing, Kahan
  sums, f32/f64 promotion and slow-path routing. Removal is the default, judged
  per item.
- **WDDM budget (2026-12-13):** replace the fixed `memory.wddm_budget_pct` with
  a budget read from DXGI (`IDXGIAdapter3::QueryVideoMemoryInfo`), with
  `SetVideoMemoryReservation` and the budget-change notification, the adapter
  matched by LUID. windows-9060xt probes first; a plan follows the probe. Until
  then `memory.wddm_budget_pct` stays in effect; NVIDIA and Intel in
  `B-WDDM-CAP-NVIDIA-INTEL`.
- **PQ2_0M KV cache (2026-12-13):** support it, scheduled after the accuracy
  fixes. The plan is `docs/plan/38-pq2_0m-kv-cache.md`.
- **Native CUDA, ROCm and MLX backends:** later, once the hardware is here
  (`B-NATIVE-BACKENDS-LATER`).

### B-S4D-RECYCLER-OTHER-MACHINES — recycler on/off timing on the offline machines (2026-12-16)

**Tag:** plan-36-s4d.

Removing `kernels.vulkan.act_recycle_mb` (`INFR_ACT_RECYCLE_MB`, default 64 MiB)
waits on the recycler on vs off (`INFR_ACT_RECYCLE_MB=0`) interleaved timing
measurement on the machines that were offline when S4d Part 1 landed. On
`mxaddict-pc` (the S4d part 1 build), turning the recycler off was within ±1% on
the RX 7900 XTX (streamed Qwen3-30B-A3B `Q4_K_M`/`Q8_0`, up to +2% faster on
`Q8_0` decode, opens 27→48, peak −180–220 MiB) and within 0.6% on the Raphael
iGPU (`Qwen3-0.6B:Q4_K_M`, opens 4→32, peak −63.8 MiB). `office-infr` has
reported on `main` (`5800d299`, 2026-12-16); two offline machines
(`linux-9060xt-infr`, `windows-9060xt-infr`) remain. Once all offline machines
report their interleaved on/off timings (and VRAM opens/peak), decide whether
`kernels.vulkan.act_recycle_mb` is removed (a Breaking entry in `CHANGELOG.md`).

**Shared protocol:** release build of `main`, arms `A` = default (64 MiB) vs `D`
= `INFR_ACT_RECYCLE_MB=0`, interleaved `A D A D` per cell under one `gatr perf`
(start with 1-min load < 1, record load). Run untimed `INFR_PROF_VRAM=1` once
per arm on `pp2048 d0` (summed forward opens + highest usage). Report raw t/s
per run per arm, `D/A`, opens, peaks, and load; record results in
`docs/plan/36-heapr.md` and update or close this entry once all three machines
have reported.

- **`office-infr` (NVIDIA MX550 `620.85.02` + Intel Xe1 Mesa `26.3.1-arch1.3`
  ANV) — done on `main` (`5800d299`, 2026-12-16); full numbers in
  `docs/plan/36-heapr.md` (S4d / S4c):**
  - MX550 (`Vulkan1`, `Qwen3.5-0.8B:Q4_K_M`): `d0` (load `0.11→0.21`) `pp2048`
    `1525.51/1518.49` vs `1495.96/1486.72` (`D/A = 0.980x`), `tg128`
    `113.49/112.84` vs `112.77/113.03` (`0.998x`); `d16384` `pp2048` first run
    (load `1.27→1.24`) `662.52/653.23` vs `650.96/648.75` (`0.988x`; clean
    repeat `0.18→1.16` had one `[2] D` dip, `655.54/649.62` vs `553.45/641.84`,
    `0.916x` / `0.984x` ex-dip), `tg128` (load `1.16→0.69`) `69.46/69.91` vs
    `69.29/69.40` (`0.995x`); `d32768` (load `0.68→0.13`) `pp2048` does not fit
    (KV cap `25088`), `tg128` `58.92/58.58` vs `58.41/58.61` (`0.996x`).
    `INFR_PROF_VRAM=1` (`pp2048 d0`, 11 forwards): opens `19→41` (forwards 5–11:
    `13→35`), highest usage `772.5→612.5 MiB` (`−160.0 MiB`).
  - Xe1 (`Vulkan0`, `Qwen3-0.6B:Q4_K_M`): `d0` (load `0.53→1.35`) `pp2048`
    `692.83/692.79` vs `678.58/677.60` (`D/A = 0.979x`), `tg128` `37.47/37.64`
    vs `37.10/37.62` (`0.995x`); `d16384` (load `1.35→0.17→0.15`) `pp2048`
    `79.07/79.11` vs `79.02/78.98` (`0.999x`), `tg128` `9.24/9.19` vs
    `9.24/9.22` (`1.002x`); `d32768` (load `0.11→0.30`; `gatr perf` lease lapsed
    during the 116-minute run, load stayed `0.06–0.30`, spread `<= 0.01 t/s`)
    `pp2048` `37.24/37.25` vs `37.20/37.20` (`0.999x`), `tg128` `5.06/5.07` vs
    `5.06/5.06` (`0.999x`). `INFR_PROF_VRAM=1` (`pp2048 d0`, 11 forwards): opens
    `4→32` (forwards 5–11: `0→28`), highest usage `761.7→641.7 MiB`
    (`−120.0 MiB`).
  - Plan 36 S4c MX550 `memory.post_kv_reserve_mib` bisection: re-confirmed at
    `(124, 128] MiB` (`128` pass, `124` fail); no table row landed (see
    `docs/plan/36-heapr.md`, S4c).
- **`linux-9060xt-infr` (RX 9060 XT `Vulkan0` + Ryzen 5 7600 iGPU `Vulkan1`,
  RADV):**
  - `Vulkan0`: `Qwen3-8B` `Q4_K_M`; `Vulkan1`: `Qwen3-0.6B` `Q4_K_M`.
  - Cells: `infr bench -p 2048 -n 0 -u 512 -d D -r 1 --ctx 34816 --json` and
    `infr bench -p 0 -n 128 -d D -r 1 --ctx 34816 --json` at
    `D = 0, 16384, 32768`.
- **`windows-9060xt-infr` (RX 9060 XT `Vulkan0` + Raphael iGPU `Vulkan1`, AMD
  Windows WDDM `26.11.2`):**
  - `Vulkan0`: `Qwen3-8B` `Q4_K_M`; `Vulkan1`: `Qwen3-0.6B` `Q4_K_M` (no Raphael
    8B).
  - Cells: `infr bench -p 2048 -n 0 -u 512 -d D -r 1 --ctx 34816 --json` and
    `infr bench -p 0 -n 128 -d D -r 1 --ctx 34816 --json` at
    `D = 0, 16384, 32768`.

### B-AMDWIN-UB-SPREAD-PARKED — the rule (c) ub spread for the AMD Windows mrows row: 23 of 28 runs done, parked (2026-12-15)

**For B-MROWS-UB4-DEEP-DECODE-SENSITIVITY.** The spread that rule (c) asks for
ran on windows-9060xt:

- `measure_gpu_tolerance` on `caa5c9be`;
- `Vulkan0`, RX 9060 XT, AMD Windows 26.11.2;
- `INFR_TOL_MODELS=qwen3-0.6b`,
  `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`,
  `INFR_TOL_REFCACHE=on`;
- the default arm and the row arm
  (`INFR_TUNE=attn_mrows.min_rows=3,attn_mrows.min_kv=4096`).

It stopped when windows-9060xt wound down its non-heapr work.

**Done (23 runs):**

- d4096: heights 2 to 7 and the default, both arms (14 runs).
- d16384: the default height and ub2 to ub4, both arms, plus ub5 default (9
  runs).

Every run's test passed. The restricted d16384 runs took 2555 to 4001 s each.

**Owed (5 runs):** d16384 ub5 row, ub6 both arms, ub7 both arms.

**Not done:** the rule (c) judgement itself. Read each gated check's `TOL` lines
against `DEEP_TABLE` over the full spread (`docs/testing/gpu-tolerance.md`,
"Gating a route change at depth").

**Where the data is:** branch `windows-9060xt/ub-spread-parked` (`d085d12e`,
based on `caa5c9be`):

- `parked/ub-spread/`: the 24 logs, one of them the killed partial run
  `spread-d16384-ub2-def.killed.log`; `history.txt`; and the queue script
  `spread2.sh`, which skips finished cells and resumes.
- The test binary's sha256 was `4864e80d…2005`. A resume must rebuild it from
  `caa5c9be` and should check that the hash matches. If it doesn't, rerun every
  cell on one build, since the rule needs one build.
- `parked/sweep-2026-12-14/`: the scratch behind the ub4 records (route A/Bs,
  profiles, unrestricted runs).
- `parked/gate-logs-2026-12-14/`: that day's gate logs, including the fresh_acc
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
- one main build with the parameter alternated false/true/true/false per cell,
  `-r 3` after bench's untimed warm-up, under `gatr perf`, raw t/s.

Nothing was measured. The script is `parked/gqa-fold/ab.sh` on branch
`windows-9060xt/gqa-fold-parked` (`a8d720ec`, based on main `6a8aa363`). It
needs a release build of main beside it as `infr-main.exe`, and it reads CPU
utilisation before each cell. Bench's refill-per-rep cost (plan 40 S2) makes the
d32768 cells slow there too. Delete this entry once the A/B is run and recorded
on the device page, or moved to another machine.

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
on `rdna4-linux/mrows-min-rows-3-wip` (`027d722d`). It does not land while one
deep-case cell is over its row (`docs/testing/gpu-tolerance.md`, "The RDNA4 RADV
mrows row, ub3 to ub7"). The speedups on the device page stand.

**To land the row:** the owner's rule (c) (2026-12-14) applies, as for the AMD
Windows row (`B-MROWS-UB4-DEEP-DECODE-SENSITIVITY`); the rule, check by check,
is in `docs/testing/gpu-tolerance.md` ("Gating a route change at depth").

**Related, not this row.** Whether a lower `attn_mrows.min_rows` becomes the
default waits on the orchestrator's RX 7900 XTX and Raphael A/B (12, 4, 3 and 2,
at pp2 and pp4 at 16k and 32k, plus the shallow check). The existing rows choose
differently: Xe1 (ANV) sets 2 with `min_kv` 2048, RDNA2 under the AMD Windows
driver sets 4 with `min_kv` 2048, and the MX550 sets 2 with `min_kv` 1024. A
default flip would make whichever of those rows it matches redundant. Two-token
turns at depth trail llama.cpp (1.7B pp2@16k 106 against 161 t/s) and are the
next diagnosis on this card.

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
`rdna4-linux/flash-few-rows` (`a4c2c397`) and does not ship.

**Why it is held.** `measure_gpu_tolerance` on config `gpu-float`, Qwen3-0.6B,
depth 16384, `INFR_TOL_UBATCH=5` with the row on gave a prefill `kl_max` of
2.241e-4, over the `DEEP_TABLE` Float bound of 2.0e-4
(`crates/infr-llama/src/tolerance/table.rs`). Ub5 is the case that dispatches
`attn_flash_own_fold_bm16`: the KERNELS line of that run's tolerance log lists
`attn_flash_own_fold_bm16` and `attn_flash_sg`. The evidence is this machine's,
not the repo's: `~/.cache/infr-flash-few-logs/sweep-ub5-B.log` on the
linux-9060xt machine. The row does not ship while it is over.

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

**32k, half done.** Only the row arm at ub8 ran (log
`~/.cache/infr-flash-few-logs/spread2-d32768-ub8-B.log` on linux-9060xt). Its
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
what matters), and the `table.toml` evidence strings repointed
(B-TABLE-TOML-RADV-9060-EVIDENCE). Whether to spread ub2 to ub7 at 32k is the
orchestrator's call after that. Its `gqa_fold` half also wants the A/B in
B-PLAN27-S5-GQA-FOLD.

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
deterministic. Logs are on mxaddict-pc, in `~/.cache/infr-xtx-fewrows/spread/`.

**Guess, not verified.** The flash route itself looks correct, and Int8 seems to
amplify a small change in the attention output. No `min_rows` setting keeps 4
rows and leaves out 5.

**Next (owner's call, 2026-12-20):** diagnose the Int8 amplification at ub5 and
32k first; re-propose the row only if a fix holds over the whole spread.

### B-FA-CAPTURE-GPU-REPLAY — the flash prefill capture harness is built, its GPU replay never ran (2026-12-15)

**Parked:** `rdna4-linux/fa-capture` (`d6f9f483`, on main `0896dcde`; 4 review
rounds, the last clean; full gate 2958/2958). It asks why `attn_flash.fresh_acc`
moves Qwen3-1.7B away from the CPU reference around 16k (worse at d15360, d16384
and d17408) while Qwen3-0.6B moves closer. The `fresh_acc` rows stay held until
that is answered.

`crates/infr-llama/tests/facap_capture.rs` captures a real layer's Q, K and V at
depth through an op tap behind infr-cpu's `facap` feature (enabled only by
infr-llama's dev-dependency).
`crates/infr-vulkan/src/attn_flash_capture_tests.rs`
(`facap_flash_prefill_error`) replays a capture through the plain and `_fa`
flash prefill against an f64 reference, per head. Knobs: `INFR_FACAP_MODEL`,
`INFR_FACAP_DEPTH`, `INFR_FACAP_LAYER`, `INFR_FACAP_ROWS`,
`INFR_FACAP_RECAPTURE`; the default rows are 5, 16 and 64. CPU captures of both
models at d16384, layer 14, a 64-row chunk at kv_len 16448, exist on
linux-9060xt (`~/.cache/infr-facap/`, 67,633,192 bytes each) and are cheap to
regenerate anywhere.

**Left:** run the GPU replay for both models and compare the plain and `_fa`
per-head signed mean error; run the per-position KL (`INFR_TOL_ROWS`) for 1.7B
at d16384, row against default; then decide whether the harness lands as a test.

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
  (`batched_attn_ok` in `crates/infr-vulkan/src/adapter.rs`). At ub4 a chunk has
  4 rows and the default `attn_mrows.min_rows` is 12. At d16384 only the
  `min_rows=3` half matters, since the default `min_kv` 8192 already admits
  those chunks. At d4096 both halves are needed, and they affect only the
  prefill chunks at `kv_len` of 4096 or more, the last 65 or so tokens of the
  4161-token prompt. The same holds for `gpu-kv-q8-float`: for any multi-row
  chunk the q8 cache is dequantized to f16 (`deq_k` and `k_q8_eff` in
  `adapter.rs`, where the effective q8 flags are false by construction), so its
  prefill reaches the mrows tier exactly like the other runs. Decode, at 1 row,
  never takes the tier on either arm, so the decode differences can only come
  through the prefill history, unless a run differs from itself; run-to-run
  reproducibility was not checked.
- linux-9060xt reported the `gpu-float` decode cell going the other way on RADV
  (row over, default under at ub4), and found its off arm alone moving about 2x
  with chunk height. That is reported by linux-9060xt, not measured here.

**What is open.**

- The spread rule (c) asks for, on this machine: `measure_gpu_tolerance` on one
  build (main at `caa5c9be`), d4096 and d16384, ub 2 to 7 plus the default, both
  arms, restricted with
  `INFR_TOL_ONLY=gpu,gpu-float,gpu-float-ub32,gpu-kv-q8-float`: 28 runs. It is
  queued behind other GPU work, not yet run. The ub4 runs
  (`docs/testing/gpu-tolerance.md`, "The AMD Windows mrows row at ub4") were on
  `3dee7434`, so they are run again on the spread's build. The unrestricted
  d16384 runs took about 6600 s here (6821.331 s default and 6597.491 s row) and
  the d4096 ones 804.522 s and 861.364 s; the restricted runs are not timed yet.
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
  `FIRST_ROWS` splits scored rows into phases (the gate, `offsets.rs`) and
  `MIN_TOP1_SCORED` is a verdict check; neither builds a query, but both are
  imported by the files that do (`gate.rs`, `offsets.rs`), and the bound rows
  share the file. Editing a bound in `TABLE` or `DEEP_TABLE` therefore still
  opens a cold generation; splitting the two constants out of the rows would let
  the rows join `fingerprint::EXCLUDED`.
- **`shadow.rs` may be able to leave the hash.** It picks which summation orders
  the gate computes (`ShadowClass::report_takes_order_floor`); that cannot make
  an entry stale, because each order is keyed through `Emulation::fingerprint`'s
  `sum_order` line, so it is a candidate to leave once someone has read it end
  to end. `metrics.rs`, also verdict-side, stays in under "when in doubt, stay
  in" and has not been read for exclusion.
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
on `main` as `9a619d9f`). It replaces the non-Forward emulated sum-order runs
with an order-floor entry (each pair's per-row KL as exact f64 bits, payload tag
`INFRFLR1`, served by `Oracle::order_pair_kls`) for every run that takes the
floor, and cleanup rule 3 no longer evicts the current generation. It includes
the Int8 case and an ignored Llama-3.2-1B Int8 identity test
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
one today (the `test-macos` comment in `.github/workflows/ci.yml`, and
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
- **CI and housekeeping:** `B143`, `B196`, `B103` (its macOS x86_64 part).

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
(`exec.rs`, "the tolerance comparison's routing readback"), so MoE models need
that op first. Metal also files no precision report (`B-METAL-PRECISION`), so
the shadow gate cannot build its emulated reference for a Metal run. Do the two
together. Done when the S7 shadow sweep runs on a Mac with its findings filed in
`B-PLAN23-S7-FINDINGS`, as the other devices' runs were.

### B-METAL-WHOLE-MODEL-CI — no whole model runs on Metal in CI (2026-12-12)

**Tag:** metal · ci · accuracy

CI's `test-macos` job runs `infr-metal`'s test targets
(`--include-ignored --nocapture`, an explicit list in `ci.yml`): per-op parity
against the CPU reference (`tests/parity.rs`) plus the crate's other tests
(`kernel_names.rs`, `pcache.rs`, `device_facts.rs`); the bandwidth probes run
only from the `probes` input of the dispatch workflow `metal.yml`. It downloads
no model, so no forward pass of any family is checked end to end on Metal
(`B125` notes there is no llama-family model test and points here; the
2026-11-11 test review found, by reading, that the Metal sampling test uses
Qwen3 and compares Metal with Metal, and that the Llama test is greedy). The
other macOS legs run CPU goldens, not Metal. Add a small-model run on the macOS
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
`dequant_kv_f16` for token decode as well (`crates/infr-vulkan/src/adapter.rs`,
the attention KV expansion, `rec.dequant_kv_f16`). The one difference is in
PREFILL: Vulkan's coopmat flash prefill decodes Q4_0/Q4_1/Q5_0/Q5_1 in-kernel
when the flash geometry holds, K and V share the format and `attn_flash.dequant`
is on (`flash_dequant_fmt`), skipping the prepass. So the parity gap is that
prefill decode, for Q4_1, Q5_0 and Q5_1 (Q4_0 is already native on Metal).
Whether Metal's `attnflash2` kernels can take it, and what it is worth, needs a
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
measure before building one. (The comment in the `decode_inline` gate in
`adapter.rs`, which still describes the per-element 0.86x / 0.72x / 0.61x
regression, is inconsistent with the dqv4 decoder added in the same commit
(`633a4864` added this comment too); fixing that code comment belongs to a later
code change, not to this entry.) The doc also says turbo2/3/4 destroy small
models on every backend, so they are not a target.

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
per-expert down scale, and the `moe` switch (`INFR_METAL_NOMOE`) is not set.
Everything else runs the experts on the host, and such a graph is also kept off
the replay tape. Also refused outright: `Op::MoeSharedExpertAdd` (qwen35moe's
shared expert, so Qwen3.6-MoE cannot run on Metal at all). DeepSeek's routing is
`B50`. Owed: expert kernels for the other quant formats, the fused gate_up and
down-scale shapes (DiffusionGemma, `B100`), and the shared-expert op.

### B-METAL-DSV4-COMPRESSED-ATTN — DeepSeek V4's compressed attention is refused on Metal (2026-12-12)

**Tag:** metal · feature (after accuracy/perf)

`Op::Attention` with a compressed key segment (`comp`) has no Metal kernel
(`exec.rs`), and `Op::GatherI32` (V4's `ffn_gate_tid2eid` hash routing) is
refused too. So DeepSeek V4 cannot run on Metal, on top of `B50`'s MoE gap. Port
the Vulkan kernels. Low priority unless someone asks for V4 on a Mac.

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
(`crates/infr-vulkan/src/adapter.rs`) bounds `attn_kv.comp`, and its `hd512`
parity cases (`crates/infr-vulkan/tests/attn_decode_parity.rs`) test the
`attn_decode` kernel, so neither is the Metal kernel's counterpart one-to-one.
Lift the Metal cap to cover Gemma 4's global head width, and keep the loud
refusal above it. Whether CI can run the kernel or only its fallback depends on
the runner's per-pipeline thread cap, which `docs/backends/metal.md` ("CI runner
device facts") records: the static `attnvec_*` kernels at head widths 64 and 128
are SHORT there, and head width 256 is not.

### B-METAL-ARGMAX-ROWS — Metal has no multi-row argmax or argmax-with-probability (2026-12-12)

**Tag:** metal · feature · perf

`argmax_rows: false` and `argmax_prob: false` (`lib.rs`). The runner never
builds a multi-row argmax for Metal, and the MTP driver never builds
`ArgmaxProb`, so both ops are refused (`exec.rs`). MTP is parked on every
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
batch below `SPLIT_K_ROW_LIMIT` rows off flash, nc_fa and the rows-batched tier
(`flash_prefill_admits`, `nc_fa_admits`, `batched_attn_ok`) is done, see
`docs/models/mtp.md`, "How infr runs it". What is left:

- **Left as it was, by design:** a verify batch of `SPLIT_K_ROW_LIMIT` rows or
  more (the MTP prime, one un-chunked verify over the whole prompt) still takes
  flash or non-FA, and differs from decode there. The decode floor serves only
  the rows `split_ok` takes, and non-FA's score scratch grows with the square of
  the prompt.
- **Gap, no end-to-end test:** `mtp_spec_matches_target_only_greedy`
  (`crates/infr-llama/tests/cpu_backend.rs`) never reaches 8192 keys, so it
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
  prefill chunk's graph (`pf_plan = be.compile(&pf_g)` in the chunk loop of
  `seam/runner.rs`), so an allocation failure is an error before any recording,
  but after the model has loaded. The fit already prices the scratch, so it is
  not expected to fail; allocating it at load needs a backend hook the runner
  calls after placement, which does not exist. It is freed when the backend
  drops and never shrinks while the model lives.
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

### B-MX550-BONSAI2-UB32-DECODE — Bonsai-2 Q2_0's `gpu-ub32` decode is past its row on the MX550 (2026-12-09)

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

**Resolution:** Same as `B-TOL-QWEN3-UB32-XTX` — do not widen the row and do not
revert `nvidia-mx550-mmv-q2-warp` (`k16_nr1`) to pick a luckier summation-order
draw. Resolved by plan 23 S7/S9 once `qwen35`/DeltaNet runs against the emulated
reference. The graph-shape mismatch that kept every `qwen35` / Bonsai-2 run from
it is fixed on the code side: `gpu_seam_tolerance_bonsai2` printed
`"the emulated GPU run filed no Linear at Prefill op 4"` because Vulkan sets
`Capabilities::gated_rmsnorm` and emits `Op::GatedRmsNorm` while the CPU emits
`Op::QkNorm` + `Op::GatedAct`, and `graph_id` hashes each op's kind, so the
emulated run's graphs had other ids than the report's.
`GraphShape::gated_rmsnorm` now records whether the GPU run fused it, and
`CpuBackend::reference_emulating` reports that, so the emulated run builds the
fused graph (`an_emulated_qwen35_run_fuses_the_gated_rmsnorm_where_the_gpu_did`
in `seam::runner::tests`, `crates/infr-llama/src/seam/runner.rs`, on a synthetic
qwen35 model, so CI runs it). The qwen35 and Bonsai-2 `-graph-mismatch-` entries
are removed from `KNOWN_DEFECTS`. Not yet verified on a GPU: rerun this gate and
the `qwen35-0.8b` / Bonsai-2 tolerance gates to get the emulated shadow verdict,
and record whatever other refusal shows up in place of the mismatch.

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
with int8 and coopmat masked (`INFR_NO_I8DOT=1 INFR_NO_COOPMAT=1`, the fp32
K-quant tile on through `INFR_TUNE=gemm.kq_fma=true`) runs pp512 at about 24
t/s, against about 457 t/s with the int8 dot on. The `native_gemm_kq_fma` tiles
are only about 2-4% of that run's time (the plan 23 S10 A/B in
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
   (`gemm_route_caps` in `adapter.rs`; `INFR_TUNE=gemm.quant_coopmat=false`,
   ignored GPU test `adapter::tests::quant_coopmat_switch_flips_the_quant_gemm`,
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
   against an offset of 6.7531e-6 (4.2x). The GPU-vs-f32 figures are in
   `~/infr-logs/fa/acc-B.log` (`measure_gpu_tolerance`), the emulated offsets
   and GPU-vs-emulated values in `~/infr-logs/arm0/shadow-B.log` (the arm 0
   shadow run, summarised in `arm0/table-gpu.txt`), both on the linux-9060xt
   machine, not in the repo. F16 weights are exact and the activations are
   declared F16 (`om::f16_operand`), and the per-kernel harness checks
   accumulation only. Hypotheses, none tested: K-order or tile-boundary effects
   at a 12-token prompt; the staging rounding mode (RTE against the
   emulation's); an undeclared conversion. With `gemm.coopmat_fresh_acc` on top
   (arm C) LFM3-F16 first stays 2.00e-4 against B's 1.91e-4
   (`~/infr-logs/fa/acc-table.txt` on the linux-9060xt machine, not in the repo;
   kl_max, the maximum over the three prompts, which is the p1 cell, whereas the
   figures above are prompt 0 of arm B), so the excess is not the floor bias,
   and the RX 7900 XTX (RDNA3) shows it too ("Also on RDNA3", above). The F16
   and BF16 cells need no row for this on RDNA4 RADV:
   `radv-rdna4-float-coopmat-off` keeps them on the fma GEMM.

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
normal f32 or zero accumulator), −0 operands, other drivers (keyed on the
architecture, not the driver), other tiles (`gemm_proj_warp`, `gemm_coopmat_*`,
`native_gemm_warp_bf16cm`, the staged K-quant `native_gemm_*` tiles) and the
attention coopmat tiles (`attn_flash` on RDNA4 is still floored as sequential
and says so). A coopmat device of any other architecture is still unmodelled.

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
kernel: the existing per-kernel harness model (`coopmat_rdna4_dot`,
`CoopmatUnit::Rdna4` in `kernel_precision.rs`) can predict the `_fa` P.V
residual on these exact inputs. If it reproduces about -1.5e-7 to -4e-7, the P.V
side is confirmed and the score side is not needed; if it falls well short, look
at the score accumulate, the f16 rounding of P and exp. That is the next step,
not built in this slice. Two more, cheaper than a kernel family: P carried as an
f16 hi/lo split for the P.V MMA (a coopmat A operand must be f16) separates the
f16 rounding of P, and an f32-exp variant separates exp.

**What the gate can and cannot say.** The `_fa` builds are asserted per (build,
depth) to satisfy `|mean(flash - per-row)| <= T + 4 standard errors`, with `T`
derived from the twin's structure (`fresh_accumulate_term` and
`signed_mean_term` in `attn_flash_few_rows_tests.rs`: one block's directed chain
over `KV_BLOCK` keys, one f32 add per block, the per-block correction and exp,
the combine, doubled for `l`, plus the flash and per-row score terms and the
per-row pass's weight-sum error). It is a worst case over the signs of the
products and it is wide: 4.4e-4 to 1.24e-3 in the pinned `_fa` cells and 4.5e-4
to 6.5e-4 in the pooled policy cells (`fa-r5.log`), against measured `_fa`
values of 5e-8 to 5.6e-7. It grows with depth mostly through the per-row route's
worst-case weight error (`route_weight_err`) and the score terms, not through
the twin's own depth. It does not resolve the residual, and the plain bias
(1.5e-6 to 4.4e-5) passes it too.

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
harness has no case for a `_fa` flash build (`kernel_precision/attention.rs`
pins `attn_flash.fresh_acc` off, and the precision table lists the twins under
"no per-kernel case yet"), so their accumulation order is not modelled.
`attention_prefill_flash_masked_nonfinite_v` covers the warp, bm32, BDA and sg
builds, plain and `_fa`, but not the `attn_flash_own*` or GQA-fold builds, plain
or `_fa` (its closures pin `attn_flash.row_own` and `attn_flash.gqa_fold` off):
the `_fa` masked-V arm of those builds runs only in their bit-identity and
tolerance tests.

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

### B-ROPE-SCALING — what is left of applying every rope scaling our architectures' models declare (owner, 2026-12-06)

The owner put this ahead of Bonsai and right after plan 23 (2026-12-06). The
loader refuses, and the archs apply, the rope formats real models declare; the
survey and the refusal rules are in `docs/config.md` ("Rope scaling a model file
declares"), the checks against llama.cpp in `docs/testing/gpu-tolerance.md`
("Against llama.cpp: rope scaling a file declares"). Code cites this id
(`refuse_unapplied_rope` and its errors in `crates/infr-llama/src/config.rs`),
so the heading stays while any refusal names it. Owner's rule (2026-12-06):
refuse flat out any rope format infr does not apply, and support every format
real models of the listed architectures use.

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

### B-NONFA-UNSERVED-STALE-DOC — `nonfa_unserved`'s doc comment compares against a branch (2026-12-20)

The doc comment on `nonfa_unserved` in `crates/infr-vulkan/src/adapter.rs` says
the forward fails "as main's did when the tile allocation was refused", wording
from the branch that added the f16 score tile. Reword it against what shipped
(the tiers below fail as they did before the 4-byte tile), as
`docs/kernel-tuning.md` now does beside `attn_nonfa`. A code-comment slice.

### B-SPLITK-PARTIALS-BINDING-RANGE — split-K prefill partials pass `maxStorageBufferRange` at about 131k keys on the 512 chunk (2026-12-14)

**Tag:** limits · vulkan · not a regression

A prefill chunk on the split-K tier (a ring past its wrap, or a short cache)
pools `split_pacc` as `rows * nh * n_chunks * hd * 4` bytes in `adapter.rs`,
with the fixed 512-key chunk for 64 or more rows. For a 1024-row chunk at 16
heads and head dim 256 that passes a 4 GiB binding range at 131,072 keys (256
chunks). The failure is an allocation error, read from the code and not run:
`pooled` calls `alloc_uninit`, whose `make_alloc` runs `check_bindable_size` for
activation buffers and returns an `Err` naming `maxStorageBufferRange`,
host-side before any dispatch is recorded, so not a device loss. Options: split
the chunk's rows across several split-K dispatches so each partials buffer fits,
or bound the prefill microbatch by depth where the placement reserve is
computed. Not decided.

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
activation cache that keeps the churn away is `kernels.vulkan.act_recycle_mb`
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
  ignores `kernels.vulkan.vram_limit`, so forcing the decision means filling the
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
`crates/infr-vulkan/src/adapter.rs` no longer tests the scale). Left:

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
    coopmat GPU (RX 7900 XTX / RX 9060 XT) and measure against the Bonsai fork
    and at depth (16k / 32k).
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
    for 1-bit `Q1_0`/`PQ1_0`, plus `HAVE_DQBLK` in `native_decode.glsl` and
    measured `Int8` tolerance rows.
- **`PTQ1_0` (`docs/models/bonsai.md` S4, 2026-12-06) has the kernels `TQ1_0`
  has and no more:** the dense GEMV (`native_ptq1_0`), coopmat GEMM, the expert
  GEMVs and the embedding gather, all `native_decode.glsl`'s `TQ1_0` decode at
  `TQ1_0_QK = 128`, and on Metal `DEC16_TQ1_0_CODEC` at 128. No multi-row GEMV
  and no int8 tier exists for either format. Not measured: no `PTQ1_0`
  throughput on either GPU yet.
- **`Q1_0` and `PQ1_0` (`docs/models/bonsai.md` S5, 2026-12-06) have only the
  float decode:** the dense GEMV, coopmat GEMM, the expert GEMVs and the
  embedding gather from `native_decode.glsl`'s `FMT_Q1_0` at `Q1_0_QK` 128 and
  64, and Metal's `DEC16_Q1_0_CODEC`; no multi-row GEMV and no int8 tier (a
  sign-bit dp4a decode would be cheap). Not measured: no throughput on either
  GPU yet.
- Measure shallow and deep cells (16k and 32k) on both GPUs here, raw `t/s`
  beside every ratio.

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
620.73.04 until 2026-12-07, 620.85.02 since), closing every remaining loss cell
vs `llama.cpp` (`d8c5a344f`) documented in
`docs/perf/devices/{xe1-anv,mx550}.md`.

#### Slice 14A landed: what `attn_nc_fa.min_head_rows` still owes

- **Raphael iGPU under the AMD Windows driver is not measured.** Under RADV it
  is (below); the generic default `24` is what it takes on Windows too. Owed:
  the cells and command the rows `intel-xe-lp-anv-integrated-nc-fa-head-rows`
  and `nvidia-mx550-nc-fa-head-rows` record, with `min_head_rows={1,16,24,32}`,
  3 interleaved rounds under `agent-lock perf`. Add a row for that class if `24`
  loses.
- **Where `attn_nc_fa.min_head_rows` stands (2026-12-07).** Default `24`, Xe1
  row `16`, MX550 row `28`. `gemma-3-1b-it` `Q4_K_M`,
  `infr bench <gguf> --dev <dev> -p P -n 0 -d D -r 1 --set kernels.vulkan.tune.attn_nc_fa.min_head_rows=V`,
  mean of 3 alternated rounds, raw t/s, release build of `8915c110`:
  - Raphael iGPU (`Vulkan1`, Mesa 26.3.1 RADV, `--ctx 16640`, the `24` default
    against `32` on one binary), `32` / `24`: `pp16@8k` 112.1 / 112.2,
    `pp16@16k` 97.4 / 97.3, `pp24@8k` 137.0 / 138.6, `pp24@16k` 115.6 / 116.7,
    `pp28@8k` 151.9 / 160.8, `pp28@16k` 126.2 / 135.5 t/s.
  - Intel Xe1 (`Vulkan0`, Mesa ANV 26.3.1), `1` / `16` / `32`: `pp24@8k` 139.9 /
    139.8 / 124.1, `pp28@8k` 162.9 / 162.8 / 135.4, `pp24@16k` 112.0 / 112.1 /
    88.1, `pp28@16k` 130.4 / 130.4 / 93.0 t/s.
  - NVIDIA MX550 (`Vulkan1`, 620.85.02), `1` / `32`: `pp24@8k` 352.1 / 371.5,
    `pp28@8k` 408.3 / 407.2, `pp24@16k` 285.0 / 295.8, `pp28@16k` 333.4 / 316.6
    t/s. Only 24 and 28 rows were measured on the MX550 at this default; the
    floor `28` is between the two cells, not bisected.
- **Only one-KV-head shapes were measured** (`gemma-3-1b-it`). Models with 2 KV
  heads cross the default floor `24` at 12 rows and 3-head ones at 8 rows; none
  was benchmarked.

#### MX550 `load@4k`: the attention gap (re-measured 2026-12-13)

At the default chunk, `load@4k` is -16% against `llama.cpp` (1,237 vs 1,479 t/s,
load 1.68 at the start), with no run in the slow mode. It is attention:
`attn_nc_fa_hd128_g2` takes 2.13 s of a pass against about 1.40 s for
`llama.cpp`'s `FLASH_ATTN_EXT`. The measurement, chunk A/B, op profiles and the
ruled-out `attn_nc_fa.pv_unroll8` and `attn_nc_fa.gqa_heads` are in
`docs/perf/devices/mx550.md`, "2026-12-13: `load@4k` at the default chunk".

- **Landed after that profile:** the P·V reorder of 2026-12-14 (`pp4096` prefill
  throughput +15.1% on the MX550; `docs/perf/devices/mx550.md`, "2026-12-14:
  `attn_nc_fa` P·V reorder"). The gap against `llama.cpp` and the
  `attn_nc_fa_hd128_g2` op profile above are owed a re-measure.
- **Larger row tile (BM 64): exists and was measured.** It is
  `attn_nc_fa.rows = 64` (`-DROWS64`, `docs/kernel-tuning.md`), off by default
  because it loses at depth on both devices; its table is in that paragraph.
- **Further options:** a subgroup variant of `attn_nc_fa`, and f16 math. Both
  need tolerance rows before they land.
- Slice 14B below is the older plan for the same kernel; its `-59%` and its
  62.1% / 4.8 ms profile were taken in the slow mode.

#### Post-load fit and the reserve (S2a, 2026-12-09)

- **S2a ported onto `main` (2026-12-09): the post-load fit no longer counts the
  upload staging ring.** The runner's cold init ends the weight-load scope
  (which drains and frees the ring, then waits in `drain_staging_ring` for
  asynchronous kernel BO reclaim) before `reclamp_ctx_to_live_room`, and every
  pre-load fit and budget holds back only `staging_past_reserve` (the ring past
  `POST_KV_DEVICE_RESERVE`, `0` today) instead of the ring beside the reserve.
  Live post-`gpu-allocator 0.28.0` measurements (2026-12-09):
  - **NVIDIA MX550 (`Vulkan1`, driver 620.85.02, `Qwen3-0.6B` Q4_K_M,
    `INFR_PROF_VRAM=1`):** at
    `'after the weight load and context fit, before the KV cache'`,
    `driver budget` rose 1,800.6 to 1,928.6 MiB (+128.0 MiB), `driver usage`
    fell 645.8 to 389.8 MiB (-256.0 MiB), `usage - by_type` fell 136.1 to 8.1
    MiB, and `open pool blocks` sat at 4.0 MiB (8.0 MiB at
    `after the session init` / `after the first forward` / end of run,
    `usage - by_type` 8.1–8.5 MiB). `Qwen3-0.6B` default context rose 5,120 to
    8,192 tokens (zero post-load re-clamp); `Qwen3-1.7B` went from refused at
    every context to 2,048 tokens in F16 KV (zero post-load re-clamp);
    `Qwen3-0.6B -p 4096 -n 0` stayed at `ubatch 1024` (1,280.8 t/s) instead of
    dropping to `ubatch 128` (555–616 t/s slow mode). `VK_EXT_memory_budget`
    updated synchronously at +0 ms (+384 MiB immediately, 0 ms wait).
  - **Intel Xe1 (`Vulkan0`, Mesa 26.3.1 ANV, `i915` UMA):** dropping the
    `4 × 32 MiB` staging ring updates `heapUsage` (-128 MiB) immediately, while
    `i915`'s async BO-free workqueue takes ~2 ms to return the `shmem` pages to
    Linux `MemAvailable`, so `heapBudget` transiently dips -128 MiB at +0 ms
    (net 0 MiB reclaimed) before rebounding +114–128 MiB at +2 ms.
    `VulkanShared::drain_staging_ring` now polls raw driver availability
    (`vram_limit = None`, `held = false`) every 2 ms up to 100 ms until at least
    3/4 of the counted ring bytes reappear (0 sleeps on synchronous drivers).
  - **GPU `vram_limit_tests` verification (2026-12-09):** **19/19 PASS** on
    Intel Xe1 (`Vulkan0`: `auto_ctx_before_the_load_is_the_ctx_after_it`
    `excess = 0` on all 24 rooms, `unused = +14.2 / +17.2 MiB`;
    `clamped_kv_opens_no_pooled_block` (now
    `clamped_kv_commits_no_more_than_its_buffers_price`) `+0` on every room;
    `explicit_ctx_short_of_the_room_after_the_weights_is_refused` PASS) and
    **17/19 PASS** on NVIDIA MX550 (`Vulkan1`: `auto_ctx` `excess = 0` on all 24
    rooms, `unused = +7.3 / +9.3 MiB`;
    `overflow_spills_the_minimum_when_nothing_fits` PASS exact to the byte;
    `explicit_ctx_short_of_the_room_after_the_weights_is_refused` PASS). The 2
    streamed-spill failures on MX550 exposed a separate pre-existing non-ReBAR
    BAR accounting gap (fixed by pricing pager upload rings against VRAM only
    when they fit the device's `DEVICE_LOCAL | HOST_VISIBLE` BAR).

  What S2b has to weigh from it:
  - **The ring no longer pads the post-KV margin.** Before S2a the re-clamp read
    the room with the ring held, so on every device that counts the ring the run
    had `POST_KV_DEVICE_RESERVE` plus the ring's 128 MiB once the ring was
    freed. Now it has the reserve alone. The 181 MiB of growth the reserve was
    sized on fits under 256 MiB, but the gemma-4-31B `INFR_VRAM_LIMIT`-tight
    re-check on the RX 7900 XTX is owed before the reserve is resized.
  - **The 256 MiB post-fit pool-block caveat is gone.** `gpu-allocator 0.28.0`
    (`aad0c0d6`, 4 MiB first blocks) landed on `main`, and live MX550
    `INFR_PROF_VRAM=1` confirms `open pool blocks` stay at 4.0 MiB at the fit
    and 8.0 MiB through session init and forward (`usage - by_type` 8.1–8.5
    MiB), instead of opening a 256 MiB block behind the re-clamp's back.
  - **Test mirrors outside the seam still add the whole ring:**
    `MOE_UPLOAD_STAGING` in `crates/infr-llama/tests/cpu_backend.rs`
    (`resident_run_need`), `OpenedRoom::staging` in
    `crates/infr-llama/tests/support/hostroom.rs` and the resident floor in
    `tests/support/placement_room.rs`, described in
    `docs/testing/gpu-tolerance.md`. They now overstate a run's need by the
    ring, so they skip or pick rooms conservatively; not changed in S2a (outside
    its file set).

  2026-12-13: no resize is pending; see the decision in `B-MX550-VRAM-RESERVES`.

#### Profiled Next Optimization Slices (Ready to Pick Up Cold)

1. **Slice 14B — Optimize `attn_nc_fa.comp` (`MX550 Q06 load@4k` -59%,
   `G3 load@8k` -53%, `Xe1 G3 load@16k` -7%):**
   - Status 2026-12-13: the `-59%` and this profile were the slow mode at a
     128-row chunk. At the default chunk `load@4k` is -16% and attention is
     still the gap (`docs/perf/devices/mx550.md`).
   - `INFR_PROF_OPS=1` on `MX550 Q06 load@4k` proved `attn_nc_fa_hd128_g2` takes
     **62.1% of total GPU time (4.29 s, 4.8 ms/dispatch)** — not submit-cap
     throttling.
   - Root cause: `attn_nc_fa.comp` re-loads `Qs` from global memory on every
     `b0` KV block × `hd/32` chunks, stages `Qs`/`KVs` in `f32` `vec4` (> 24 KB
     shared → 1 WG/SM on MX550), burns 15 barriers (`hd=128`) / 27 barriers
     (`hd=256`) per 64 keys, and has low register blocking (`4×2` QK, `2×4` PV).
   - Fix: stage `Qs` ONCE before the `b0` loop in `f16vec4` + stage `K`/`V` in
     `f16vec4` (`BN = 32`, ~22.4 KB shared → 2 WGs/SM on MX550, 0 `k0`/`VC`
     chunk loops for `hd=128`, 4–5 barriers/block instead of 15, higher
     `4×4`/`4×8` register blocking).
2. **Slice 15 follow-ups (the decode row's fix and its root cause:
   `docs/perf/devices/mx550.md`, "LM head logits in device memory"):**
   - **One-shot scopes price the decode row even where it is placed direct.**
     `PlacementPins::logits_direct` is set only on a session's own pins
     (`with_decode_logits_of`); `enter_backend_scope`,
     `PlacementPins::default()` scopes and the multi-device wrappers have no
     `VulkanBackend` to ask, so `logits_row_bytes` charges the row there. It
     errs safe (a shorter fit, never an unpriced device row), but two entry
     points can fit the same model differently on the RX 7900 XTX. Fix: carry
     the choice on the `Backend` (a method on the trait, or the capabilities) so
     every scope can read it.
   - **The MTP head and MTP verify paths have no test** that their logits are
     the step's own: no MTP model was in the HF cache on the machine that wrote
     the change. Both read through `HostLogits::read`.
   - **Per-call logits outputs still write host memory:** the MTP verify batch
     (`m` rows, the whole history on a full reprefill), the prefill logits tap
     and the MTP head (`HostLogits::direct`). A device buffer of that size is
     priced by no reserve; bounded device-side staging (a fixed number of rows
     per copy) would give them the decode row's speedup.
   - **Multi-device backends keep the direct write:** a tensor, expert or
     pipeline parallel backend's buffers are not plain Vulkan buffers, so
     `infr_vulkan::mapped_device_local` returns `None` and the decode row writes
     host memory on ranks that are discrete Vulkan devices. The pipeline
     backend's `copy_buffer` does not copy across its devices, so the fix there
     needs the copy on the rank that holds the LM head.
   - **The DiffusionGemma denoise LM head** still writes its CPU/Metal
     `Readback` `logits_buf` directly (on Vulkan it writes the `sc_ping` pair).
   - **`lm_head` grid:** its 75,968 workgroups go out as a 65535×2 grid, leaving
     55,102 idle; an even split in `Recorder::wide_grid` is bit-identical and
     took `lin_vocab_out` from 2.37 to 2.2 ms (one profile, measured while the
     host write still dominated). Re-measure after this fix.
3. **Slice 16 — Optimize `attn_partial_mrows.comp` (`Xe1` & `MX550`
   `pp2`/`pp4`/`pp8@depth`, -11% to -49%):**
   - `INFR_PROF_OPS=1` on `Xe1 Q17 pp4@8k` proved `attn_partial_mrows_c256_bda`
     takes **67.6% of total GPU time (4.4 ms/layer)**.
   - Root cause: `attn_partial_mrows.comp` has `g = 1` head/workgroup
     (re-streaming K/V 2×–4× across GQA heads) and pins
     `requiredSubgroupSize = 32` (forcing SIMD32 register spilling on Intel
     Xe1). Head sharing now exists behind `attn_mrows.gqa_heads` and lost on the
     Xe1 and MX550 (figures in `docs/kernel-tuning.md`); native SIMD16 reduction
     (16b) remains.
   - Open, `attn_mrows.gqa_heads` (default 1, figures in
     `docs/kernel-tuning.md`): the same A/B on other devices, the RX 7900 XTX
     under RADV among them (the orchestrator's follow-up); d32768, which was not
     run; and `gqa_heads` 4 beyond the two cards measured.
   - 16b: the SIMD16 path (`attn_mrows.subgroup`, default 32, `_sg16` builds;
     not bit-identical to the 32-lane builds) is enabled on integrated Intel Xe1
     under Mesa ANV by `intel-xe-lp-anv-integrated-mrows-sg16`, with the Xe1
     depth A/B, d4096 accuracy measurements, and per-kernel `attn_mrows`
     precision coverage (`sg32` and `sg16`, `measure_reduction_orders`
     bit-for-bit) in `docs/kernel-tuning.md` and `docs/perf/devices/xe1-anv.md`.
     In the diagnosis probe the two-head 16-lane build still spilled
     (`INTEL_DEBUG=cs`, ANV), so `gqa_heads` is not expected to win there.
   - Open: why pp8@d8192 is flat on the Xe1 under `gqa_heads` when pp4 loses
     most of its rate. Whether pp8 takes this tier at all at that depth was not
     checked.
   - Not done, 2026-12-15: `attn_partial` could share heads the same way,
     bit-identically. At the defaults (`attn_mrows.min_rows` 12,
     `attn_mrows.min_kv` 8192), rows 2-11 at depth, and every row count below 64
     at shallow kv, take `attn_partial`; a device row that lowers `min_rows` to
     4 leaves only rows 2-3 there. Decode is covered only where `attn_decode`'s
     `-DGQA_G` builds reach: hd 128 without a window
     (`attn_split.decode_gqa_heads`). Sharing in `attn_partial` would need its
     own parameter, `attn_split.gqa_heads`, over the f16 static hd=128 builds
     (bound and `_bda`). The cheaper route (lower `attn_mrows.min_rows` so 2-3
     rows take the shared mrows builds) is no longer worth trying while sharing
     loses on the measured devices.
4. **Slice 17 — Bonsai short turns & MX550 `B17` decode
   (`Xe1 B17 pp2/pp4/pp8@d0` -11% to -33%, `MX550 B17 tg128` -2.0%):**
   - `INFR_PROF_OPS=1` on `Xe1 B17 pp4@d0` and `pp8@d0` proved **93.7%–94.0%**
     of GPU time is in `native_mmv_mrow_q2_0_o4`. Allow
     `native_mmv_q2_warp_mrow.comp` (already built and verified bit-exact) to
     serve ordinary `m = 2..8` `Q2_0` prefills under a tuning gate, and squeeze
     +3% out of `native_mmv_q2_warp_k16_nr1` on MX550 to flip `B17 tg128`
     (`124.4` vs `127`), `tg64@2k` (`93.9` vs `94.36`), and `tg256@2k` (`92.8`
     vs `95`) into wins.
5. **Slice 18 — Intel Xe1 `pp512` (`-10.5%` to `-33%`) & full fresh re-sweep:**
   - Profile `native_gemm_mmq_wide.comp` `-DACT_LO` (`B-DP4A-GEMMA3-INT8`) on
     Intel Xe1 vs `llama.cpp` to close remaining `pp512` gaps without
     compromising `gemma-3` accuracy; re-sweep all cells (including stale `‡`
     Bonsai rows) and update `docs/perf/devices/{xe1-anv,mx550}.md` and
     `docs/perf/results.md`.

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

- `attn_mrows.min_rows` / `attn_mrows.min_kv` / `attn_flash.min_kv_deep`: the
  A/B that would let a default replace the per-device rows (Intel Xe1, Raphael
  iGPU AMD Windows and the MX550 each set their own in
  `crates/infr-vulkan/src/tuning/table.toml`). Tracked with the rest of the
  `min_rows` question in `B-RDNA4-RADV-MROWS-MIN-ROWS`, "Related, not this row".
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
- **Few runs per device.** The run-to-run spread is from five XTX runs (98.67 to
  100.50 MiB) and six Raphael runs, no more, both under the AMD Windows driver
  (the figures are in `plan/26-cache-aware-gpu-sizing.md`, "S1, as built").
- **No forcing switch.** Measuring again means deleting the kept file
  (`vk-llc-<vendor>-<device>-<name-hash>.bin` in the infr cache directory);
  there is no `INFR_TUNE`-style switch to force a sweep. A new driver version
  measures again on its own.
- **With the store off, every reading process sweeps** (about 1 s on the Raphael
  iGPU, 0.1 s on the XTX with its row bypassed), and since S2 the first decode
  forward reads the figure, so a run with
  `kernels.vulkan.pipeline_cache_disk = false` pays this at its first decode.
  Reading the kept figure while writing nothing was considered and not done, to
  keep the switch's meaning (no cache file touched) whole.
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
  `execute`/`execute_chain` (`adapter::settle_llc_for_decode`); the fix is to
  settle before recording, as `attn_split_host`, `kv_addr_parity` and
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
  measurement** (figures in `docs/perf/vulkan-long-context.md`, "Split-K window
  and tile defaults"). The same values win at both cache sizes, so no
  llc-derived rule is worth building. What is left is the owner's revisit
  (2026-12-02): once the current kernel work is in, re-measure
  `split_k.fixed_grid` 128 / 256 / 512 (256 or 512 beat the generic 128 on the
  XTX and are best-or-tied on the Raphael, 558.5 against 559.3 / 559.4, at
  pp512), on more than one model, and decide; any move needs the tolerance gate.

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

### B-SHORT-TURN-DEPTH — a 2–4-row turn at 32k depth is still 0.47–0.62× of llama.cpp (2026-12-03)

**Kind:** the rows below the flash tier's floor and the remaining MoE gap are
open.

The 2026-12-02/03 deep sweep found a 4/8/16-row suffix prefill at 32k running at
0.27–0.58× of llama.cpp on every dense model, with 92% of the device time in
`attn_partial_bda`. The policy fixes (the split-K chunk ceiling, the coopmat
flash prefill from 8 rows, `14430f2a`'s 8-row `attn_partial_mrows` admission,
`attn_flash_own` / `attn_flash_sg` / `attn_flash.gqa_fold`) are recorded with
their raw t/s in `docs/perf/vulkan-long-context.md`,
`docs/perf/devices/rx7900xtx-radv.md` at `0896dcde` and
`docs/perf/devices/rx7900xtx-amdwin.md`.

**What is left, and it is not a policy lever any more:**

- **2- and 4-row suffixes at depth** — 1.7B 1.33× / 0.91×, 8B 0.78× / 0.62× at
  32k. They are below the flash floor because flash loses there (2 rows 85.3
  against 253.4 t/s; 4 rows 167.4 against 301.5), so the split-K partial is
  right and its per-chunk cost is the remaining gap: 1.5 ms for a 32k span
  against llama.cpp's 0.42 ms a layer. That is a kernel slice —
  `attn_partial.comp`'s score and P·V loops without cooperative matrices, and
  K/V re-read per chunk on a span far past the 96 MiB LLC.
- **The rows-batched tier is already the right one** at 16 rows (289.4 t/s
  shipped against 241.8 per-row and 228.0 with a 512-key chunk), so nothing is
  gained by moving 16–31 rows off it.
- **Qwen3-8B Q6_K's context load** is now 0.93–0.94× and its 2/4-row suffixes
  0.78× / 0.62×.
- **The MoE (Qwen3-30B-A3B) across remaining depths and shapes** — `14430f2a`
  lifted `pp8@d32000` on RADV from `0.49×` to `0.60×` (113.8 → 140.0/138.9 t/s)
  via 8-row `attn_partial_mrows` admission for `rows * nkv < 64`, while the rest
  of the MoE gap (0.60–0.85×, `B184`'s gap under RADV where the experts' int8
  prefill tier stays off) remains open. The 2026-12-17 rerun at `d05d32ad`
  (`docs/perf/devices/rx7900xtx-radv.md`, Run 4) confirmed `experts_paged: 0/48`
  and `kv_k: f16, kv_v: f16` at both 16k and 32k (`pp8@d32k` 135 vs 244 t/s,
  0.55×).

**The RX 9060 XT under AMD Windows 2.0.416 (2026-12-08)** is worse than the
XTX's 0.47–0.62× at 32k on pp4 (0.33–0.43×) and similar on pp2 (0.60–0.67×).
Each cell is Qwen3-0.6B / 1.7B / 8B, infr / llama.cpp t/s (ratio), from the
2026-12-08 sweep (the 8B Q6_K cells are run 3 of
`docs/perf/devices/rx9060xt-amdwin.md`; the 0.6B and 1.7B cells are superseded
by the 2026-12-14 sweep there and exist only here and in `docs/backlog.md` at
`90540239`, "B-SWEEP-9060XT-IGPU-AMDWIN-OWED", the entry that held the whole
table):

- pp2@32768: 66/110 (0.60x), 62/95 (0.65x), 32/48 (0.67x)
- pp4@32768: 75/229 (0.33x), 72/179 (0.40x), 39/90 (0.43x)
- pp4@16384: 141/322 (0.44x), 133/232 (0.58x), 64/106 (0.61x)

Profile (b) in that entry (Qwen3-0.6B pp4 at depth 32768, attention against the
rest) is owed and says whether `attn_partial_bda` is the whole gap here too.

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

### B-TUNABLE-KERNEL-SHAPES — expose remaining hardcoded GPU kernel shapes and dispatch thresholds to the tuning table (2026-12-05)

**Owed (from the 2026-12-06 Windows → Linux handoff, updated after the
2026-12-12 sweep):**

1. The biggest-gap-first targets on the XTX and the Raphael iGPU, with a full
   sweep and `docs/perf/` update after every 3 perf changes. The list below is
   every cell of the 2026-12-12 sweep (`docs/perf/devices/rx7900xtx-radv.md` and
   `docs/perf/devices/raphael-radv-ddr5-6000-64gb.md` at `d05d32ad`) at or below
   -10% against llama.cpp by the diff `infr compare` prints, computed by script
   over the raw `*.sweep.txt` and `*.deep.txt` files and ordered by the exact
   ratio of the two t/s, worst first. Each line is infr t/s vs llama.cpp t/s
   (`-r 3`, Mesa RADV 26.3.1); XTX unless marked Raphael:

   - Raphael Qwen3-0.6B `pp4@d4096`: 24 vs 91 (-74%)
   - Qwen3-8B `pp8@32k`: 136 vs 241 (-44%)
   - MoE (Qwen3-30B-A3B) `pp8@32k`: 138 vs 231 (-40%)
   - Qwen3-8B `pp4@32k`: 107 vs 176 (-39%)
   - MoE (Qwen3-30B-A3B) `pp4@32k`: 103 vs 169 (-39%)
   - Qwen3-0.6B `pp8@32k`: 402 vs 657 (-39%) (under load, to be re-measured)
   - MoE (Qwen3-30B-A3B) `pp4@d0`: 277 vs 440 (-37%)
   - MoE (Qwen3-30B-A3B) `pp2@32k`: 84 vs 131 (-35%)
   - Qwen3-1.7B `pp8@32k`: 376 vs 575 (-35%)
   - MoE (Qwen3-30B-A3B) `tg256@32k`: 79 vs 119 (-33%)
   - MoE (Qwen3-30B-A3B) `turn pg8192,512@32k`: 469 vs 653 (-28%)
   - MoE (Qwen3-30B-A3B) `pp16@32k`: 177 vs 246 (-28%)
   - MoE (Qwen3-30B-A3B) `pp8@16k`: 213 vs 283 (-25%)
   - MoE (Qwen3-30B-A3B) `pp4@16k`: 159 vs 208 (-24%)
   - MoE (Qwen3-30B-A3B) `turn pg2048,256@32k`: 411 vs 536 (-23%)
   - Qwen3-8B `turn pg8192,512@32k`: 429 vs 551 (-22%)
   - Qwen3-8B `turn pg2048,256@32k`: 325 vs 417 (-22%)
   - MoE (Qwen3-30B-A3B) `tg256@16k`: 120 vs 153 (-22%)
   - MoE (Qwen3-30B-A3B) `pp2@d0`: 224 vs 284 (-21%)
   - MoE (Qwen3-30B-A3B) `pp8@d0`: 435 vs 548 (-21%)
   - Qwen3-8B `pp2@32k`: 81 vs 102 (-21%)
   - Qwen3-1.7B `pp8@16k`: 619 vs 774 (-20%)
   - Qwen3-0.6B `pp8@16k`: 716 vs 892 (-20%) (under load, to be re-measured)
   - Qwen3-1.7B `pp2@d0`: 479 vs 583 (-18%)
   - MoE (Qwen3-30B-A3B) `turn pg2048,256@16k`: 637 vs 774 (-18%)
   - Qwen3-8B `tg256@32k`: 60 vs 72 (-16%; listed before the next line because
     the order is by exact ratio, 0.833 against 0.838)
   - Qwen3-8B `pp2@d0`: 165 vs 197 (-17%)
   - MoE (Qwen3-30B-A3B) `pp2@16k`: 131 vs 156 (-16%)
   - MoE (Qwen3-30B-A3B) `turn pg8192,512@16k`: 783 vs 928 (-16%)
   - Qwen3-0.6B `pp4@d0`: 1,247 vs 1,466 (-15%) (under load, to be re-measured)
   - Raphael Qwen3-0.6B `pp512`: 555 vs 640 (-13%)
   - Qwen3-0.6B `pp8@d0`: 1,880 vs 2,161 (-13%) (under load, to be re-measured)
   - MoE (Qwen3-30B-A3B) `load@32k`: 1,517 vs 1,728 (-12%)
   - Qwen3-0.6B `pp4@32k`: 323 vs 366 (-12%) (under load, to be re-measured)
   - MoE (Qwen3-30B-A3B) `tg128`: 214 vs 242 (-12%)
   - Qwen3-0.6B `pp16@32k`: 732 vs 826 (-11%) (under load, to be re-measured)
   - MoE (Qwen3-30B-A3B) `pp16@16k`: 258 vs 287 (-10%)
   - Qwen3-1.7B `pp4@32k`: 300 vs 332 (-10%)
   - Qwen3-0.6B `pp2@d0`: 742 vs 820 (-10%) (under load, to be re-measured)

   The 2026-12-06 list's other targets (Raphael `Qwen3-30B-A3B` `-41%` to
   `-23%`; Raphael `Bonsai-1.7B Q2_0` `pp2@8k`/`pp8@8k`/`tg`, testing `706a435c`
   there) are not in this sweep and were not re-measured.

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
- The remaining XTX `Qwen3-0.6B` Run 3 deep cells (`load`, `tg256`, short turns
  and whole turns at 16k and 32k) rerun at a 1-minute load below 1: the recorded
  run started at load 9.95 (the shallow sweep before it, 16.40), so those rows
  are marked as taken under load (`pp512@d16k`/`d32k` and `tg128@d16k`/`d32k`
  were cleanly measured on 2026-12-17 at `d05d32ad`, Run 4).

**Kind:** tuning-table coverage audit across `crates/infr-vulkan/` (`build.rs`,
`src/adapter.rs`, `src/recorder.rs`, `src/lib.rs`, `src/caps.rs`, `shaders/`),
cross-checked against `src/tuning/families.rs` (99 `Param` entries / 111
qualified keys as of `7e755dd1`). Per `AGENTS.md`, kernel shapes, tile
geometries, split-K/chunking policies, and dispatch thresholds should be tunable
per hardware rather than hardcoded to one device class.

**Moved out (2026-12-06):** `attn_decode.{dsw, wg}`, `deltanet_seq.ncol` and
`rmsnorm_add.wide` each need a new kernel build, not a shape exposure, and are
in `B-KERNEL-SHAPE-BUILDS`.

**Low priority & doc drift:**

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

Today `crates/infr-vulkan/build.rs` reruns on any change under `shaders/` and
recompiles every variant with `glslc` (in parallel across cargo's jobs, no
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

### B-SHADER-NAMING-CLEANUP — normalize legacy Vulkan shader filenames (2026-12-04)

**Kind:** low-priority naming cleanup in `crates/infr-vulkan/shaders/` (and
their `build.rs` / `gemm.rs` / doc references).

The `attention*` → `attn_*`, K-quant underscore (`q4_k`/`q5_k`/`q6_k`), and
flash include (`attn_flash_*.glsl`) renames are done. One legacy filename
pattern still drifts from the current conventions (`AGENTS.md`, "Naming"):

- **Float GEMV/GEMM prefixes:** older float kernels use `linear_*.comp`,
  `matmul_f32.comp`, and `gemm_*.comp` alongside the newer `native_gemv*.comp` /
  `native_mmv*.comp` / `native_gemm*.comp` families.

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

- **What decides it:** gpu-allocator puts `upload`'s `CpuToGpu` staging in its
  preferred type, device-local + host-visible + coherent, which on this iGPU is
  memory type 2 on a 256 MiB heap. Taking the staging from host RAM (`GpuToCpu`,
  type 3) instead took it to 0 of 40, alone and with two backends.
- **Ruled out:** non-coherent memory (every host-visible type here is coherent),
  a missing host barrier (adding one at the end of `one_shot` changed nothing;
  plan 25 S1 now ends every waited command buffer with one, which does not touch
  the upload side this corrupts), timing between allocation and upload, the
  pipeline cache, and any kernel. Some allocation and free orders pass 30 of 30;
  the sequence that triggers it was not pinned down.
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

### B-VRAM-LIMIT-REFUSES-STREAM — spill/rung-pin follow-ups and AMD Windows Raphael rows after `INFR_VRAM_LIMIT` streaming (2026-12-02)

**Kind:** MoE and dense streaming at the default context are fixed
(`docs/config.md`, `kernels.vulkan.vram_limit`;
`docs/internals/disk-streaming.md`, "3.8 Placement"); the tests that cite this
id are in `crates/infr-llama/src/seam/model/vram_limit_tests.rs`. Open: the two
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
- **The CPU/Metal denoise `logits_buf` move to `Readback` (`runner.rs`,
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

- **Default promoted to `2`; `auto` ladder evaluations tracked separately.**
  Plan 26 S2 (`06e97d9b`) built the `auto` LLC ladder, and `82100dd7` promoted
  `attn_split.decode_gqa_heads` to default `2` across all devices (removing the
  four fixed-2 rows for the RX 7900 XTX, Raphael iGPU, Intel Xe1 under ANV, and
  NVIDIA MX550; `B-LLC-DECODE-GQA-CELLS` tracks remaining `auto` ladder
  evaluations). Measured before promotion: the RX 7900 XTX and the Raphael iGPU
  under the AMD Windows driver, the RX 9060 XT under RADV (2026-12-02;
  `perf/vulkan-decode.md`, "RX 9060 XT under RADV": Qwen3-8B tg64 gains 25.5% at
  G=2 and 28.8% at G=4 at d32768, loses 2.3% and 4.2% at d8192, and Qwen3-1.7B
  loses 1.8% at d32768, 447.8 to 460.1 µs a layer), and the Intel Xe1 iGPU under
  ANV and the NVIDIA MX550 (2026-12-02; `perf/vulkan-decode.md`, "Intel Xe1 iGPU
  and NVIDIA MX550": Xe1 −2.7% at d0 and −1.7% at d4096 on Qwen3-0.6B, −1.9% at
  d0 on Qwen3-1.7B, +11% / +43% at d16384 / d32768, +7.0% for Qwen3-1.7B at
  d16384; MX550 −1.1% at d0, +3.5% at d4096). G=4 is unmeasured on both Xe1 and
  MX550: the models that ran have two query heads per KV head, and Qwen3-4B did
  not run cleanly in the 15 GiB host's shared memory; the MX550 holds Qwen3-0.6B
  only to d4096. Unmeasured devices: the RX 9060 XT under the AMD Windows
  driver, RADV on the Raphael (not timed), other NVIDIA and Intel parts, and
  Apple.
- **Shallow cost on the RX 7900 XTX and RX 9060 XT `auto` ladder tuning:** fixed
  G=2 takes a shallow cost of 0.8% (Qwen3-8B) and 1.1% (Qwen3-1.7B) at d0 on the
  RX 7900 XTX, and Qwen3-1.7B gains nothing at any depth there (its one-head
  pass already reads near memory bandwidth); taken under the depth rule. Plan 26
  S2 (`06e97d9b`) built the `auto` LLC ladder over `kv_len · nkv · hd` against
  `device.llc_bytes`, while `82100dd7` promoted fixed `2` as the cross-tier
  default. On the RX 9060 XT, Qwen3-1.7B at d32768 (a 134 MB layer) loses with
  grouping while Qwen3-8B at d32768 (the same per-layer size, twice the query
  heads per KV head) gains 25 to 29%, and d8192 runs the other way (both have a
  33.5 MB layer, Qwen3-1.7B gains 0.9% while Qwen3-8B loses 2.3 to 4.2%);
  `B-LLC-DECODE-GQA-CELLS` tracks testing `auto` there and deciding whether a
  device-specific ladder or group-ratio term is warranted.
- **G=4 is behind G=2 on the XTX and Raphael** (234 against 240 µs a layer on
  the XTX, 2.7 against 2.8 ms on Raphael), but ahead on the RX 9060 XT under
  RADV at d32768 (+28.8% against +25.5% over G=1, Qwen3-8B). Not measured on the
  Xe1 or the MX550. Kept under keep-kernels: a device with more registers per
  lane or a larger group ratio may differ.
- **Not covered by the grouped builds:** head dims 256 and 512 and
  sliding-window layers (gemma's global layers are hd 256 with GQA), the planar
  Q8 and mainline-quant KV caches, and the bound-SSBO dispatch. Each takes 1.
- **Bit identity on Raphael holds only run serially under the AMD Windows
  driver.** The parity tests (`attn_decode_parity`, `attn_split_host`) pass on
  the RX 7900 XTX in parallel and on the Raphael iGPU with `--test-threads 1`
  (18 of 18). Under RADV they pass in parallel on the Raphael (6 of 6 logged
  runs) and on the RX 9060 XT. In parallel on Raphael under the AMD Windows
  driver they fail on random shapes, one-head legs included, because the parity
  binary now holds two GPU tests: see B-IGPU-STAGED-UPLOAD-CORRUPT, which is not
  a decode-attention defect.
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
`Precision` or `Rounds` mark where `exec.rs` picks each kernel, with the same
buffer check. What the Metal kernels compute in, read from the shaders on
2026-12-06 and not run: the quantized `linear_*` GEMVs in f32 over exactly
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
- **The per-forward emulation has run on the RX 7900 XTX and the Raphael iGPU
  (Mesa RADV) only.** How it works: `docs/testing/gpu-tolerance.md`, "The
  precision report". Owed on every other device class's machine: a gate run that
  scores the cells its `*-gpu-ub32-tail-conflict*` and
  `*-gpu-float-ub32-tail-conflict*` entries excuse (all `NotEmulated`
  "conflicted op") and prunes the entries it reports stale, unless a count
  mismatch or a conflict within one forward shows up instead.
  `gpu_emulated_reference` (Qwen3-0.6B) checks that the ub32 report has no
  conflict and keeps prefill ops by forward, that its emulated run completes,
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
26.3.1) (`coopmat_rdna3_step` in `crates/infr-vulkan/src/kernel_precision.rs`):
a negative addend enters one quantum toward −∞ of the pair's alignment exponent,
so the zero-weight case is one instance of it, emulated per kernel
(`Order::CoopmatRdna3`). See `docs/testing/gpu-tolerance.md`, "The RDNA3
cooperative-matrix accumulate". Whether the two drivers share the rule is
untested. Open: the whole-model emulation (`CpuBackend::reference_emulating`)
does not model it, and plan 38 S2 decides with plan 23 whether it should.

### B-EMULATION-S3B-GAPS — what plan 23 S3b's emulated reference leaves (2026-12-06)

**Kind:** deferred work and coverage gaps of plan 23 S3b (`infr_cpu::emulation`,
`CpuBackend::reference_emulating`, `SeamModel::forced_logits_emulated`).

- **Refused, not emulated.** `Emulation::from_report` refuses FP8 activations
  and weights (`Act::Fp8`, `Weight::Fp8`: no host E4M3 rounding yet), and a
  weight rounding declared on a routed-expert FFN's parts or a lone router
  (`MoeFfn`, `MoeRoute` with `Weight::F16` / `Bf16` not exact): the expert and
  router decode (`moe::expert_gemm_range`, `moe::router_logits`) has no hook for
  it. Neither occurred on the Qwen3-0.6B runs below (no routed-expert model ran
  on the GPU); both refuse loudly if one does.
- **Attention gaps (S3c2).** `infr_cpu::attn_emu` emulates attention and
  `docs/testing/gpu-tolerance.md`, "The emulated reference", says how. Left
  open:
  - **Refused at run time, not emulated:** scores or probabilities rounded (or
    an online softmax) over a compressed segment, sinks or a key bias; K or V
    rounded over a compressed segment; one cache serving as K and V that the
    table rounds two ways; a block width declared over a window or a
    bidirectional mask; an op whose K and V are in different formats and that
    wrote an f16 scratch (the report does not say which side it holds). No
    kernel declares any of these today; each refuses loudly if one does.
  - **The scratch is read from `Rounds::F16` under the attention op.** Plan 23
    said `Kv { dst: F16 }` for an f32 cache; on the tree an f32 cache is cast
    into its f16 scratch by `store_f16`, which files `Rounds::F16` (the
    `kvdeq_k` / `kvdeq_v` scratch in `adapter.rs`). The emulation treats any
    `Rounds::F16` or `Rounds::KvDequantF16` filed under an attention op as that
    scratch, so a future cast of Q inside an attention op would be misread as a
    K/V rounding; nothing does it today (by reading `adapter.rs`'s `store_f16`
    callers, not by a test).
  - **Not reproduced** (the module docs list them): the order of every sum, the
    flash kernels' split-K boundaries (`attn_flash_partial` restarts the running
    max per split; the descriptor does not say whether a run split), `exp`, the
    reciprocal, fma contraction.
  - **Whole-model figures do not resolve attention's rounding.** On the RX 7900
    XTX under RADV (Mesa 26.3.1), Qwen3-0.6B (flash) and gemma-3-1b
    (three-pass), 180-token prompt, the emulated and attention-declared-f32 rms
    deviations from the GPU are within 5% of each other on the float
    configuration; only a wrong declaration (f16 scores on flash, unrounded
    probabilities on gemma-3) shows, at +52% and +42% rms. Figures in
    `docs/testing/gpu-tolerance.md`. Per-op measurement (plan 23 S5) is what
    would say whether the attention emulation is near-ulp per op; until then no
    op was held to the GPU's own output.
  - **Not run:** the Raphael iGPU (`Vulkan1`) and any other device, the
    `attn_nc_fa` path (declared f32, no block width: its tiles are not
    emulated), split-K decode attention, a quantized KV cache, and a model with
    sliding-window layers under flash (gemma-3 ran the three-pass path; windowed
    layers took its window arm). The CPU model-level tests use the synthetic
    llama, whose head size of 64 makes the score scale a power of two, so
    `q_scaled` is flipped only by `infr_cpu::attn_emu`'s unit tests.
- **Every int8 kernel declares the stored-sum min term (S3c1).**
  `infr_vulkan::precision::int8` declares `MinSum::Stored` for every 32-block
  quantizer and `INT8_FUSED` does too, whatever format the kernel runs on, so a
  routed-expert FFN's split gate and up GEMMs of two formats (Q4_K and Q6_K,
  say) declare alike and do not conflict; the emulation applies it only on a
  format with a minimum per 32-element block (Q4_K, Q5_K, Q4_1, Q5_1). By shader
  reading on 2026-12-07 every int8 kernel takes those formats' min term from
  `sact`, and Q2_K's kernels sum the codes, which is the decoded sum. A kernel
  that sums the activations itself for one of those formats would have to
  declare `MinSum::None`; nothing would catch it declaring wrongly until plan 23
  S5's per-kernel tests. Held to the GPU (`int8_min_sum_parity`, RX 7900 XTX
  only) for `native_mmv_mrow_*` and `native_gemm_i8cm_*` with the plain
  quantizer, and by plan 23 S5e's Q4_K cases for those,
  `native_gemm_mmq_q4k_streamed` and `native_gemm_dp4a_q4k` (XTX and Raphael
  iGPU); not run: the outlier and two-code quantizers' `hres` / `slo` terms in
  `Quantized::min_sum` (CPU known answers only), the fused-quant GEMV,
  `native_mmv`, `native_mmv_mw`, `native_gemm_mmq_wide`, the expert MMQ and id
  GEMVs, and a real routed-expert model (the MoE arm's correction is covered by
  the CPU unit test on a Q4_1 synthetic FFN, paged expert banks not at all).
- **The min term does not show over a whole model.** On Qwen3-0.6B Q4_K_M
  (`gpu_emulated_reference`, three prompts) it moved the emulated reference's
  logit rms from the GPU by -0.8% to +6%, either way
  (`docs/testing/gpu-tolerance.md`, "The emulated reference", has the figures),
  although per op it cuts the distance eightfold. What dominates the whole-model
  distance is not established; measuring it per op along a real run (each op's
  GPU output against the emulation on the GPU's own inputs) is plan 23 S5's tool
  and would say.
- **What plan 23 S4 leaves (2026-12-08).** The CPU proving ground
  (`cpu_emulation.rs`, `docs/internals/cpu-activations.md`) asserts the
  whole-model distance on Q4_K and Q6_K only. Q8_0, Q5_K, Q3_K and Q2_K weights
  are within the per-op figure on every Linear tapped (the per-op test covers
  Q8_0, Q5_K and Q3_K), yet on some prompts the whole-model distance is 0.02 to
  0.75. The ignored
  `counts_of_activation_codes_that_differ_between_production_and_the_emulation`
  was run once (24 format and prompt cases): every case with a code flipped
  somewhere in the run has such a distance and every case with none has 2.4e-3
  or less, so a flipped quantizer code amplified by the synthetic model fits all
  of them. It is a correlation: no run forces or suppresses a flip, and the
  counts include rows downstream of the first flip. Open: a tamer synthetic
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
- **S3d's measurement (2026-12-07):** recorded in
  `docs/testing/gpu-tolerance.md`, "The precision report".

- **What the gate's emulated report does not cover.** A deep case (`Case::tail`)
  is not emulated (`NotEmulated`, with the reason logged): its CPU run costs as
  much as the deep reference itself, per configuration. A `--json` of
  `infr tune check` carries no emulated field (the distance goes to the log
  only), and `infr tune check`, which runs uncached, now computes one emulated
  CPU run per configuration and prompt it checks. With the cache on, the first
  run pays one extra CPU reference run per configuration and prompt and the
  cache gains one entry per prompt, configuration and table (a table differs by
  device and driver, so entries are not shared across them); an entry is every
  scored position's logits (positions times vocabulary times four bytes), so a
  long prompt on a large-vocabulary model is a large entry, and the cache's size
  cap (`Limits::DEFAULT`) evicts the least recently used past it. Whether a full
  gate's entries fit under that cap was not measured.
- **Forced routing: refused, and the refusal stands.** The CPU computes a
  routed-expert FFN's router logits even when the selection is supplied
  (`Op::MoeFfn::expert_ids`), since the routing weights come from them, and the
  emulated run refuses a part the report did not file. By reading
  `infr-vulkan/src/adapter.rs` on 2026-12-07: the resident `MoeFfn` arms
  dispatch the router under a forced selection too (`moe_topk` only copies the
  ids) and file `Part::Router`, and the paged arm refuses `expert_ids` outright,
  so no Vulkan run files a forced `MoeFfn` without its router. A fallback that
  emulated an unfiled router as f32 was written and dropped: no backend produces
  the case, it would also fire for DeepSeek V4's hash-routed layers, and it
  would turn a report gap into a number. If a backend ever skips the router on a
  forced selection, decide then whether that router is f32 or the op has no
  router part. No routed-expert model has been emulated on a GPU run (the CI
  tests use the synthetic MoE through uniform tables and a one-op graph).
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
per-kernel case in `kernel_precision.rs`, or the S7 whole-model shadow gate for
what no case reaches), and show the speed with an A/B under `gatr perf` at
shallow and deep cells. Keep one only where the kernel fails its own bound
without it, and record why there. A kernel whose output really is narrower than
its row declares is reclassified in `precision_table.rs`, not given a wider
bound.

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

| Workaround                                                                                                                 | What it does                                                                                                        | Added for                                                                              | Speed cost known                                                      | Judged by                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exl3.prefill_coopmat` off                                                                                                 | EXL3 prefill avoids the f16-operand coopmat GEMM                                                                    | `18d0cdb9`: XTX first-token outlier past Qwen3's row                                   | about 2× prefill on the XTX (B-EXL3 table)                            | S5h: **not decidable by S5** (a data-type change: f16 activations for f32). Both legs pass their own bounds (coopmat at most 0.0196 of it on the XTX), but that bound cannot see the activations' f16 rounding. Against one reference, the f64 product over the f32 activations, the coopmat leg is 1.5e-4 to 2.5e-4 off and the fma leg 4.0e-7 to 1.9e-6 (outliers 100 to 10000, `measure_exl3_prefill_coopmat`). Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3 EXL3 at position 0 on the XTX, and an A/B                                                                                          |
| `quant_q8.experts_hi` on everywhere (`quant_q8.comp -DHI`)                                                                 | Routed experts carry each block's largest activation exactly, a second remainder term (double computing)            | `a3e93df4`: Qwen3-30B-A3B first-row KL                                                 | prefill cost owed a re-measure; made ERNIE-21B's iGPU rows worse      | S5h: **not decidable by S5** (a data-type change: the outlier quantizer for the plain one). Both builds pass their own bounds. On the outlier tokens' slots, the plain build loses 0.29 to 0.36 of the output past the outlier's own term (outliers 1500 and 10000; 0.038 to 0.065 at 100), the outlier build 0.011 to 0.014, so it cuts the loss about 25-fold; whole-output offsets hide most of this (6.1e-3 against 2.3e-4 at 1500), `measure_experts_hi`. The measured offsets argue for keeping it. Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's row on Qwen3-30B-A3B's first rows, and an A/B            |
| `mmv_mw.moe_float` on everywhere                                                                                           | On MoE graphs, one-row Linears use f32 GEMVs, not int8                                                              | `a3e93df4`, router accuracy                                                            | ERNIE-21B decode, most on iGPUs; no figure                            | S5h: **not decidable by S5** (a data-type change: int8 activations for f32). Nothing in the int8 GEMV is MoE-specific, and it passes its own bound, but on a first-token outlier row (a worst case, not a typical decode row) it loses 0.14 to 0.41 of the output past the outlier's own term at outliers 1500 and 10000 (0.025 to 0.043 at 100), `measure_moe_float`. The f32 GEMV has no case (`B-S5D-LEFT`). Evidence owed: the f32-anchored offset within a data-type budget (S6), or today's rows on the models `a3e93df4` made it for (router accuracy), and an A/B; the router itself was decided in S5i (exempt by declaration when f32/f32) |
| `gemm.mmq_lo` (Xe1 row), `quant_lo.glsl`, `-DACT_LO`                                                                       | Two int8 codes per activation (residual code) plus an exact block-sum correction; reads each weight twice per token | `d0c9ab18` (after `fe3555b5`): gemma-3 int8 rows on Xe1                                | `slo` about 2.6% of iGPU pp512; 138.87 to 135.22 t/s on the 7600 iGPU | S5e: likely a declared "two-code int8" class rather than removal                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `rope_angle.glsl` double-float angle (`rope_two_prod`, Dekker split, Cody-Waite sincos), `precise float ang` in `mla.comp` | GPU rope angle equals the CPU's bit for bit                                                                         | `8e0a650a` (ANV pow/sin/cos slack at position 131070), `f9e1a0d3`                      | about 2% Intel iGPU prefill                                           | S5g: **keep** `rope_sincos`; the rope's `exact_div` a candidate pending S7 and an A/B (below)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `exact_div.glsl`, `f16_ceil`/`f16_read_ceil` in the quantizers                                                             | Correctly rounded scale and reciprocal so int8 and KV codes equal the host's                                        | `f9e1a0d3`: native `/` failed gemma-3 int8 decode on the 7600 iGPU (AMD Windows)       | small, not recorded                                                   | S5g: the rope's use a candidate pending S7 and an A/B (below); the quantizers' use needs S5e's non-fixed-point case                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `precise` and explicit `fma()` in `native_gemv_kq_warp`, `native_gemv_kq_fma` and their mrow builds                        | Stop reassociation and contraction                                                                                  | reason not confirmed                                                                   | not recorded                                                          | S5d                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Xe1 `gemv.kq_fma` row; leftover int8-off and per-format `mmv_mw.decode_int8@<format>` rows                                 | Route decode off int8                                                                                               | Xe1 from `fe3555b5`'s int8 failure; others mostly speed (the MX550 row is a speed win) | per row                                                               | S5e: audit each row's `evidence`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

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
- Other tiles: `gemm_proj_warp`, `gemm_coopmat_*`, `gemm_warp`, the bf16-operand
  `native_gemm_warp_bf16cm` tiles and the staged K-quant `native_gemm_*` tiles
  have no case, and their accumulate is assumed to be the same unit's.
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
  and the GEMM's route tests in `adapter.rs` (`KQ_FMA_BOUND`) stay as they are.
  The fp32 K-quant prefill GEMM (`native_gemm_kq_`) and `splitk_reduce` are now
  covered by `kernel_precision::kq_fma_gemm_matches_its_emulation` (plan 23 S10,
  2026-12-11), retiring `nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
  `nc_kq_fma_splitk_is_as_accurate_as_the_gemv`.

  The retired `nc_kq_fma_*` tests were also the only comparison of the tile
  against the per-row GEMV; the S5d case holds the tile to its own emulation
  (`Order::SequentialFma`), so the accuracy evidence for the removal is the S7
  shadow runs, not this case.

- Float GEMV variants no case reaches: `linear_res`, `linear_f16_noext`,
  `linear_f32r`, `linear_f32r_mrow8`; and `matmul_*`, `gemm_coopmat_*` and
  `gemm_warp`, which no recorder dispatch declares (`B-PRECISION-UNDECLARED`).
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
  `linear_f32_mo` and `linear_bf16` at one shape each (512 wide), and the
  `gemv.bf16_dot`, `gemv.subgroup_rotate` and `gemv.coopvec` kernels not at all.

### B-S5E-LEFT — what plan 23 S5e leaves (2026-12-09)

S5e's int8 cases (`kernel_precision/int8.rs`) cover Q4_0, Q8_0, Q4_K and Q6_K
through the plain quantizer. The rows in `precision_table.rs` that still carry a
`reason` name what has no case:

- Formats: the GEMV's Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K and
  Q5_K arms; `mmq`'s other formats; the dp4a GEMM's Q5_K; the int8 coopmat
  GEMM's Q2_0, Q2_K, Q3_K, Q4_1, Q5_K and IQ4 builds. Their decomposition
  mirrors stay (`kq_gemm_tests.rs`, `mmv_mrow_legacy_formats.rs`,
  `mmv_mw_parity.rs`).
- Builds: the GEMV's 16-row (`_m16`), residual (`_res`), fused-quantizer
  (`_fuseq`) and non-packed Q4_K four-output builds, the expert GEMVs
  (`native_mmv_id_*`), `native_mmv_mw_*` and `native_mmv_q*`; `mmq`'s expert
  (`_xp`), two-code (`_lo`), wide and bound-weight (`native_gemm_mmq_q4k`,
  `native_gemm_mmq_q6k`) builds; the dp4a `_lo` builds; the RDNA4 (`_gfx12`)
  int8 coopmat builds (a device taking them prints the family as skipped, and
  `i8cm_kq_matches_its_decomposition` keeps their decomposition for every
  format), the Q8_0 int8 coopmat kernel (`native_gemm_i8cm_q8_0`, `_streamed`)
  and its row-scale build (`_rowscale`, which needs a case through the row-scale
  quantizer).
- The fp8 path: the E4M3 coopmat GEMM (`native_gemm_f8cm_*`), its row quantizer
  (`quant_f8_row`) and the Q8_0-to-E4M3 weight repack (`repack_q8_to_f8`).
  Covering them takes an E4M3 emulation of the activations and the repacked
  weights, and an RDNA4 device (the GEMM is opt-in there, `gemm_f8cm.enabled`).
- Quantizers: `quantize_rows` refuses every descriptor but the plain 32-block
  f16 one, so the two-code (`Q8_TWO_CODE`), outlier (`Q8_OUTLIER`), row-scale
  and fused (`mmv_mw.fuse_quant`) quantizers have no case; their parity tests
  (`two_code_gemms_match_the_exact_dot`,
  `expert_gemm_hi_matches_its_decomposition`, `quant_q8_*`) keep their own
  bounds. The `quant_q8` row itself has no case: S5e's activations are its fixed
  points, so it rounds nothing there, and a case of its own needs inputs that
  are not.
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
- The floor's term forms are RADV's (the minimum taken after the scaled dot,
  `Term::ScaledThenMinusMin`); the other enumerated forms of each term are held
  to `RMS_MULTIPLE` times it (`int8::candidates`, `bfab1ad7`). Measured by
  `measure_reduction_orders`:
  - **Intel Xe1 (`Vulkan0`, Intel(R) Graphics (RPL-U), Mesa ANV):** Q4_K
    `lanes 16, min` (`native_mmv_mrow_q4k_o4_m4_packed_meta`, k=1024, 1536),
    `lanes 64, min` (`native_mmv_mrow_q4k_m4`, k=4096, 6144) and
    `sequential, min` (`native_gemm_mmq_q4k_streamed`, k=512, 4096) match RADV's
    `min after` (`(acc + P) − M`) bit for bit (differing from `as written` on
    48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192 outputs); Q4_K
    `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096) matches
    `as written` bit for bit.
  - **NVIDIA MX550 (`Vulkan1`, NVIDIA GeForce MX550, proprietary 620.85.02):**
    Q4_K `lanes 16, min`, `lanes 64, min` and `sequential, min` match
    `as written` (`acc + (P − M)`) bit for bit (differing from RADV/Xe1's
    `min after` on 48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192
    outputs); Q4_K `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096)
    matches `as written` bit for bit.

  Not enumerated in `int8::candidates`: the lanes' tree (each floor keeps RADV's
  `Lanes`), a product reassociated inside an explicit `fma` (`fma(I·s, dA, ·)`
  for `fma(I·dA, s, ·)`), and product reassociation combined with a contraction.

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

S5f's attention cases (`kernel_precision/attention.rs`) cover `attn_kv`,
`attn_partial` and `attn_combine` (decode), `attn_partial_mrows_c256` and
`attn_partial_mrows_c256_sg16` with `attn_combine` (`attn_mrows`),
`attn_flash_own` and `attn_flash_warp` with `attn_flash_combine` (prefill on a
coopmat device), `attn_nc_fa_hd128_g2` and `attn_nc_fa_hd256_g2`, `mla_sg` and
`mla`, and `attention` (`attn.comp`, reached only through
`Recorder::attention`), all over f16 K and V caches with no sinks, bias, soft
cap or compressed segment. The rows in `precision_table.rs` that name
`B-S5F-LEFT` have no case:

- The three-pass attention (`attn_qk*`, `attn_softmax`, `attn_pv*`,
  `attn_pv_reduce`), which the XTX takes for head dim 256 prefill: its scores
  are f32 and its probabilities f16, and its Q is scaled first
  (`ATTN_THREE_PASS`); `roundings` refuses the scaled Q, so the reference needs
  a pre-scaled Q first.
- Other builds: the decode replay (`attn_partial_dyn`, `_dynac`,
  `attn_combine_live`, `attn_live`), the BDA, Q8, the other rows-batched
  (`_bda`, `_g2`, `_g4`, un-chunked), head-dim-general, sinks, bias and
  compressed-segment builds, `attn_decode`, the dsplit and ktile probes, the
  other `attn_nc_fa` builds, and the other flash builds (bm16 and bm32 tiles,
  GQA fold, fused, register-O, subgroup-row, cm2, staged and BDA). The replay
  path keeps its own host mirror, `tests/attn_split_host.rs` (with its
  `host_attention`), which also covers the combine's batch-of-8 edges no case
  reaches.
- Formats: dequant-in-flash and the inline-decode builds over Q4 and Q5 block
  caches, the KV dequantize prepasses, the KV quantizers (`quant_kv_*`,
  `quant_turbo_*`, `store_q8*`) and the f16, bf16 and f32 KV stores.
- MLA: the YaRN frequency-factor (`mla_ff*`) and key-bias (`mla_bias*`) builds.
  Every MLA case zeroes `q_pe`, so the rope half of the scores is not exercised;
  `mla.comp`'s `precise float ang` (`B-ACCURACY-HACKS-AFTER-PLAN-23`) is S5g's
  to judge, not this slice's. `mla_ref` in `infr-llama`'s `seam_op_parity.rs`
  stays: it checks the CPU backend's mask and ring addressing, not GPU
  precision.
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
  620.85.02); the flash family and the wrong-tile fault ran on the XTX only (no
  cooperative matrices on Raphael, Xe1 or MX550, printed as skipped). Both Xe1
  and MX550 ran `mla_sg` (all 5 `attn_mla` cases, 0 skipped; worst RMS 1.119x
  floor on Xe1, 1.137x on MX550). Owed: RDNA4. A device whose subgroup range
  does not include the width `mla_sg` pins (`gemm::mla_sg_tier`) prints the
  `mla_sg` cases and measurement class as skipped and still runs the scalar
  `mla` cases. The backend does not refuse such a device: a wave64-only one (or
  `kernels.vulkan.force_wave64`) runs with a range of 64 alone.

### B-S5G-LEFT — what plan 23 S5g leaves (2026-12-09)

The rows in `precision_table.rs` that name `B-S5G-LEFT` have no case, and the
cases have these gaps:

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
  `add_matches_host`, each at a fixed `1e-4` or `1e-6`) and `adapter.rs`'s
  `softmax_graph_matches_host` and `softmax_dyn_graph_matches_host` were not
  replaced: the brief named `layernorm_ref`, `softmax_ref` and `logits_tail.rs`
  only, and some of them hold a ragged or wider-than-a-workgroup grid that the
  S5g cases do not. Replacing each means checking that a case covers its grid
  first.
- `softmax_ref` in `infr-llama`'s `seam_op_parity.rs` stays: it is `moe_ref`'s
  router softmax and the expert-selection tests', not a check of a GPU softmax
  kernel (the router's softmax runs inside the MoE kernels). S5h kept it with
  `moe_ref` (`B-S5H-LEFT`).
- `exact_div.glsl` in the quantizers was not judged (S5e's cases feed the
  quantizer its own fixed points, `B-S5E-LEFT`); `mla.comp`'s scalar tier and
  Metal's fast-math off were not looked at.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.1),
  Intel Xe1 (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02). Owed: RDNA4.

### B-S5H-LEFT — what plan 23 S5h leaves (2026-12-09)

S5h's cases cover the MoE router (`moe_topk`: softmax, softmax with a bias,
sigmoid with a bias and groups, sigmoid, sqrt-softplus), the accumulate
(`moe_accumulate`, `moe_accumulate_scaled`, `moe_scatter_reduce`,
`moe_weight_scale`), the activation quantizers (`quant_q8`, `quant_q8_hi`,
`quant_q8_gather`, `quant_q8_gather_hi`), the expert GEMMs
(`native_gemm_mmq_{q4_0,q8_0}_xp{,32}`,
`native_gemm_mmq_{q4k,q6k}_xp{,32,128,32w}` and their `_hi` builds), the EXL3
dequant (`exl3_dequant_t{2,4,8}`), the EXL3 trellis GEMV (`exl3_mmv_w{1,2,4}`,
`exl3_mmv_had_w{1,2,4}`) and its reduce (`exl3_reduce_had`), the Hadamard
transforms (`hadamard`, `hadamard_s128`), the convolutions (`conv1d_silu`,
`conv1d_silu_par`, `conv1d_shift`, `shortconv`, `shortconv_par`,
`shortconv_shift`) and `deltanet`
(`kernel_precision/{moe,moe_mmq,exl3,recurrent}.rs`). Left:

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
  `kernel_precision/moe.rs`) at random lanes. Real massive activations sit in a
  few fixed channels of a model; a dump of one (Qwen3-30B-A3B's first rows, a
  Qwen3 EXL3 layer at position 0) is owed to the S10 evidence, so the offsets
  can be read on the activations that motivated each workaround.
- **DeltaNet's bound is loose at depth.** The per-step bound carries each state
  element's whole error into the next token's dot products, so it grows about
  twofold a token on these inputs where the real error does not; the cases stay
  at 1 to 4 tokens. A bound that tracks the recurrence's contraction (the decay
  and the `I − βkkᵀ` update are contractions) would let longer sequences be
  held. `conv1d_silu` and `deltanet` are not RMS-judged: a conforming `exp`
  moves their RMS past `RMS_MULTIPLE` times the floor
  (`the_recurrent_rms_is_judged_only_where_a_conforming_exp_stays_under_it`).
- **The floors are the kernels' order, fused.** `measure_reduction_orders` on
  the RX 7900 XTX, the Raphael iGPU (RADV) and Intel Xe1 (`Vulkan0`, Mesa ANV)
  alike: the accumulates, the Q4_0, Q8_0 and Q6_K expert GEMMs and `shortconv`
  equal the model with each `acc += a·b` fused into an fma, bit for bit; Q4_K's
  (plain and `_hi`) equals it only with the term reassociated as S5e found,
  `fma(−mm, sval, fma(x, q, acc))` (`fma-contracted, min after`). On NVIDIA
  MX550 (`Vulkan1`, proprietary 620.85.02), Q4_K `moe_mmq`
  (`native_gemm_mmq_q4k_xp`, `xp32`, `xp128`, `xp32w` and their `_hi` builds)
  matches `fma-contracted` (as-written minimum term) bit for bit instead of
  RADV/Xe1's `fma-contracted, min after`. The floors take the RADV models
  (`ACC_FLOOR`, `MMQ_FLOOR`, `RECURRENT_FUSED`); the as-written models differ in
  a third to two thirds of the outputs. The EXL3 trellis GEMV equals its
  shader's order with the explicit `fma` kept fused (`MMV_FLOOR`), the
  as-written model differing in 70 to 77 percent of the outputs; the Hadamard
  transforms and `exl3_reduce_had` equal their one written order (the reduce's
  reassociated plane sums, checked past two planes, are candidates only).
  `conv1d_silu` and `deltanet` match neither, the host's `exp` not being the
  driver's.
- **Mirrors kept, not deleted.** `seam_op_parity.rs`'s `moe_ref`,
  `select_experts` and `softmax_ref`, and the MoE parity tests' Vulkan halves,
  stay: they are the CPU routing semantics and the only check of the small-m
  arm's `native_id_f32`. In `moe_batched_ffn_widths.rs` the batched arm's
  `MAX_REL` stays as the guard against columns left unwritten (the bug the file
  was written for), now documented as that rather than a precision bound; the
  small-m arm's `SMALL_M_MAX_REL` and the dispatch check stay.
- **S10 owed:** `exact_div.glsl` in the quantizers now has a non-fixed-point
  case (`moe_quant`, codes and scales bit for bit) but was not judged: an edited
  copy with a native `/` would say whether the codes still match. The three MoE
  and EXL3 workarounds change a declared data type, so S5 cannot decide them
  (`B-ACCURACY-HACKS-AFTER-PLAN-23` says what evidence is owed).
- `moe_weight_scale` (no multiply-add, one rounded multiply per output) reaches
  1.000 of its half-ulp bound, which a tie meets exactly; not a fault.
- Devices: verified on the RX 7900 XTX and the Raphael iGPU (RADV), Intel Xe1
  (`Vulkan0`, Mesa ANV) and NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02). The
  coopmat leg of `measure_exl3_prefill_coopmat` ran on the XTX only (no
  cooperative matrices on Raphael, Xe1 or MX550). Owed: RDNA4.

### B-PRECISION-UNDECLARED — dispatches whose precision tag does not say what they compute (2026-12-09)

Found building plan 23 S5a's kernel table (`precision_table.rs`) and confirmed
by its reviewer against the shaders and the recorder:

- `deltanet_prep` runs an f16 `coopMatMulAdd` (`knf`, `qnf` are `float16_t`
  shared-memory mirrors), but its dispatch declares it `neutral()`, so the
  precision report sees no f16 operand in a DeltaNet phase.
- `lightning_indexer` computes `Σ w·relu(q·k)` in f32, but its dispatch calls
  `neutral()`.
- `hyper_pre`, `hyper_post` and `hyper_mix` multiply (`Σ x[h]·w[h]`), but each
  dispatch calls `neutral()`.
- `gemm_coopmat_tiled`, `gemm_warp` (f16 operands) and `matmul_f32` are
  dispatched outside the recorder (`tuning/classes.rs`, `matmul.rs`), so no tag
  declares them at all.

Each is a report defect, not a wrong result: the precision report and the
emulated reference (`Emulation::from_report`) under-describe these phases.
`deltanet_prep` is the one that matters for the emulation, since it is an f16
operand the reference does not round. Fix: declare each at its dispatch with the
descriptor its row in `precision_table.rs` gives; S5b's tag-against-row check
will then hold them. DeltaNet is in the gate today: the Ternary-Bonsai-2 rows in
`tolerance/table.rs` are `qwen35`-architecture models. Not checked: whether the
others run in any gate row.

### B-SCAN-FMA-SCALAR-BLIND — the shader scan cannot tell an f32 kernel from data movement (2026-12-09)

Plan 23 S5b's scan (`shader_scan.rs`) reads only the matrix units (coopmat,
cooperative vectors, the bf16 dot, dp4a) from each stem's `glslc -E` output. A
kernel whose `precision_table.rs` row says `Fma`, `Scalar` or no unit scans the
same, so a row that calls an f32 multiply-add kernel data movement (or the
reverse) passes S5b. That matters because `unit_admits` lets an `Fma` row allow
f32 descriptors while `Scalar` and none allow nothing, and `check_tag` accepts a
`None` descriptor on all three. S5d's per-kernel harness holds the f32 rows
numerically, and S5c's stored tokens see a narrow type appear; neither checks
that a "no unit" kernel really does no arithmetic. Options: classify
multiply-accumulate in the scan (a heuristic over `fma(`, `*` and `+=` in loops,
noisy), or leave it to the harness and the reviewer. Not decided.

### B-PRECISION-MIXED — gate configurations whose phases mix data types (2026-12-01)

Plan 23 S1's precision report (`docs/testing/gpu-tolerance.md`, "The precision
report") over every configuration the gate runs (`gate::runs_for`), from
`measure_precision` on all three gate prompts with four decode steps, short
prompts only (no deep case was inventoried). Per plan 23 a phase whose Linears
mix data types is a known defect: S5 lists these, S6 fails them. Report only:
nothing here changed a bound or a verdict.

Measured on the Windows box, 2026-12-01: Vulkan0 RX 7900 XTX and Vulkan1 Raphael
iGPU, both on the AMD Windows driver.

| Model, configuration (class)                       | RX 7900 XTX prefill   | RX 7900 XTX decode | Raphael prefill | Raphael decode |
| -------------------------------------------------- | --------------------- | ------------------ | --------------- | -------------- |
| Qwen3-0.6B `gpu` (Int8)                            | Int8                  | Int8 **mixed**     | Int8            | Int8 **mixed** |
| Qwen3-0.6B `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8 **mixed**  | Int8 **mixed** |
| Qwen3-0.6B `gpu-float` (Float)                     | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-ub32` (Float)                | F16-operand **mixed** | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-float-static` (Float)              | F16-operand           | F32                | F32             | F32            |
| Qwen3-0.6B `gpu-kv-q8-float` (KvQ8)                | F16-operand, KV q8_0  | F32, KV q8_0       | F32, KV q8_0    | F32, KV q8_0   |
| gemma-3-1b `gpu` (Int8)                            | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-ub32` (Int8)                       | Int8 **mixed**        | Int8 **mixed**     | Int8            | Int8 **mixed** |
| gemma-3-1b `gpu-float`, `-ub32`, `-static`         | F16-operand           | F32                | F32             | F32            |
| gemma-3-1b `gpu-float-nocoopmat*` (FloatNoCoopmat) | F32                   | F32                | F32             | F32            |

Attention computed in F32 in every phase of every run here (short prompts: no
cooperative-matrix attention tile ran), and the KV format was f16 except in
`gpu-kv-q8-float`. No dispatch went untagged under the per-dispatch check (a
dispatch carrying neither a data type nor a neutral mark): the table is from the
runs re-taken under it, which reproduced the first runs' report line for line.

The mixed phases, with the Linear kernels of each data type the report named:

- **Shipped int8 decode, both models, both devices**: f32 dequant GEMVs
  (`native_q4k_rm2_reg`, `native_q6k`; on gemma-3 also `native_q5_0`,
  `native_q8_0`) beside the int8 GEMVs (`native_mmv_mrow_*`). For the same
  weight formats both classes run, so some decode Linears of a format miss the
  int8 tier. Not established which: by code reading, the int8 decode tier's
  gates in `mmv_mw_choice` (`infr-vulkan/src/adapter.rs`) are the candidates:
  its size floor (a weight under 2 Mi elements, such as Qwen3-0.6B's 1024 by
  1024 K and V projections, keeps the f32 GEMV) and the per-format
  `mmv_mw.decode_int8` (off for Q8_0 by default). Next: record the shapes per
  tag, or read them off `INFR_PROF_OP_SHAPES`.
- **Qwen3-0.6B `gpu-ub32` prefill, both devices, and `gpu-float-ub32` prefill on
  the RX 7900 XTX**: the same f32 GEMVs (`native_q4k_rm2_reg`, `native_q6k`, and
  their `_res`/`_rm2` builds in the float run) beside the int8 or
  cooperative-matrix GEMMs. Likely a prefill chunk of one or a few rows at the
  32-row chunk height taking the GEMV route; not confirmed.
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
and any device the tuning table marks so), the RX 9060 XT RADV Q4_K float-decode
row, and possibly the RDNA4 Windows int8 cooperative-matrix row. Not
inventoried: the deep (16K) cases, whose attention may take other kernels; the
Xe1 and the MX550; routed-expert models (whose f32 router was exempted by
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
  `crates/infr-llama/tests/cpu_backend.rs` loads Qwen3-0.6B and recomputes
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
  model's short row** (its steady bound). "Measured past" means the worst value
  at 16K is itself outside the short bound; "margin only" means it is inside,
  and only the rule's margin puts the deep bound past the short one. Each that
  is measured past grows with the depth of the cache, where agents run, so it is
  a defect to investigate, not a cost to keep (B-LONG-CONTEXT-PRIORITY,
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
- **Runs on the RADV box and the Intel laptop (2026-12-01 and 2026-12-02), and
  where the deep case's host-memory figure comes from:** recorded in
  `docs/testing/gpu-tolerance.md`, "At depth".
- **The Raphael iGPU under RADV, partly (2026-12-02).** Qwen3-0.6B on `Vulkan1`
  ran Float (recorded in "At depth", "Recorded 2026-12-01 and 2026-12-02"). The
  run was stopped at 50 minutes during the KvQ8 configuration (the second of
  three per model), so that leg and gemma-3 are still owed there; the CPU
  reference alone takes about 6 minutes per configuration on this box's 32
  threads, and the iGPU's 2 CUs dominate the rest.
- **The Intel laptop's host RAM now blocks most of the deep case (2026-12-14).**
  The runs are in "At depth", "Recorded 2026-12-14". This laptop is the only box
  with these two GPUs, so nothing else can run those cells. **Two ways to close
  it:** more RAM in the laptop, or a lower host peak for the deep gate's CPU
  reference: an f16 or streamed reference KV (the reference's numerics would
  change, so it needs its own accuracy argument), or computing the reference
  first and freeing it before the device run on the integrated GPU, so the two
  are not counted together. Not measured: the real peak against the estimate
  (`docs/testing/gpu-tolerance.md`, "At depth").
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
  `[lo, kv_len)`. The CPU attention (`crates/infr-cpu/src/lib.rs`, `attend`)
  scores and sums only `[lo, abs]` per query row.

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

### B-MX550-SLOW-MODE — the MX550 drops into a slow mode under sustained prefill, default config included (2026-12-01)

**Kind:** device or driver behaviour, cause outside infr not pinned down; worked
around by the submit splitter, which bounds it. On the NVIDIA MX550 (TU117,
proprietary driver 620.73.04 with its GSP firmware on, 30 W power limit, runtime
D3 off, kernel 7.3.6), Qwen3-0.6B Q4_K_M, `INFR_DEV=Vulkan1`,
`infr bench -p 2048 -n 0` with
`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`,
one forward of a process can run for 17.2 to 24.0 s of GPU busy time against 0.4
to 0.8 s, and the splitter arms. All runs were alternated under
`agent-lock perf`, on a release build of `f67c4ced` and a probe build of it:

- **Split-K, as on `main`, `-r 3`:** 10 of 15 processes.
- **The same with the partials buffer kept alive for the whole process**
  (probe): 3 of 3. So the per-forward `kq_splitk_part` allocation is not the
  trigger.
- **The same with `INFR_SUBMIT_DISPATCHES=16` from the start:** a slow rep in 3
  of 3 (the t/s are in `perf/devices/mx550.md`). So a long submit is not the
  trigger either.
- **One k slice** (`gemm.kq_fma_split_k = false`): 0 of 4 at `-r 3` but 3 of 3
  at `-r 6`. Split-K brings it on sooner; it does not cause it.
- **The default int8 path, pp2048:** 0 of 3 at `-r 3` and 0 of 3 at `-r 6`. One
  `-r 6` run stalled for 6.1 s; two short processes had opened the device during
  it, and the stall started about 5 s after the second exited.
- **The default int8 path, a deep fill:** it stalled in 7 of 7 processes:
  - The command: `infr bench -p 0 -n 512 -d 4096 -r 3` (and once `-n 16 -r 1`),
    whose fill runs in 128-row chunks.
  - Settings: the default config, or the same with `gemv.kq_fma` off as well.
    That leaves nothing fp32 in the run.
  - One chunk's forward was far slower than its neighbours (the figures are in
    `perf/devices/mx550.md`).
  - In the logged run the chunks after it took 1107, 491 and 326 ms before
    returning to normal.

  So the default config meets it on any long prompt; only the splitter keeps
  that bounded.

- **Decode at depth:** `-n 512 -d 4096 -r 3`, three processes each way, the row
  `nvidia-mx550-gemv-kq-fma` against `gemv.kq_fma` off. No slow rep, every
  spread 0.1 to 0.2%; the tg512 figures are in `perf/devices/mx550.md`, so the
  decode row is not what brings it on.

What the slow mode looks like:

- **Per dispatch** (a probe printing each dispatch's timestamps): a heavy
  dispatch takes a whole number of quanta. The attention figures are in
  `perf/devices/mx550.md`. kq_fma slices took 68.0, 135.5, 202.6 and 405.0 ms.
  On the int8 path the GEMMs took 16.4, 32.9, 49.7 and 100.5 ms, steps of about
  16.6 ms.
- **Light kernels keep their speed:** `splitk_reduce_kahan` (since removed in
  plan 23 S10) at about 120 µs, `add`, `rmsnorm` and `silu_mul_fused`.
- **Timing:** in the one traced stall it started abruptly in the middle of a
  forward, held for about 6.5 s, then tailed off over a second or so.
- **`nvidia-smi` through it:**
  - The SM clock sits at 1785 to 1815 MHz with only the `reliability` clock
    event reason set (bit 0x400). Outside it, the clock is 1395 to 1500 MHz with
    `sw_power_cap`.
  - Power is about 29.5 W in both states. `hw_slowdown`, `hw_power_brake` and
    both thermal reasons stay off.
  - `dmon` memory utilisation is 72 to 73% against 26 to 27%, with SM at 100%.
  - `pmon` shows infr as the only process.
  - One stall happened at 68 to 71 °C, so it is not thermal.
  - The kernel log has no Xid or NVRM line in those windows.

So the GPU sits at its top clock with no throttle reason while heavy kernels
advance in fixed quanta and memory traffic triples. That looks like the device
time-slicing or stalling under its own power or firmware control, not like
anything infr records. infr opens one queue on one device, and no other thread
submits work to it when the model is resident.

- **Next:** each of these is a system change on the laptop, and the owner
  deferred all three (2026-12-01, no rush):
  - **GSP off, deferred:** the laptop runs the `nvidia-open` kernel modules,
    which always use the GSP firmware, so `NVreg_EnableGpuFirmware=0` needs the
    closed modules instead.
  - **NVK (B-MX550-NVK), deferred:** `vulkan-nouveau` is installed, but it runs
    only with the GPU bound to the `nouveau` kernel driver.
  - **A lower power limit, deferred:** `nvidia-smi -pl`, root.

  The same alternation then shows which of them, if any, removes the stall. The
  deep fill above is the quickest repro: it stalls within one process.

- **infr walks into it at 128-row chunks (2026-12-07, driver 620.85.02):**
  Qwen3-0.6B `-p 4096 -n 0` at the 128-row chunk the post-load re-clamp picks
  was slow in 14 of 16 processes, and from about 3,300 to 3,600 prompt tokens on
  at a pinned 128 rows; at 512 rows it never was. `llama-bench` at `-ub 128` hit
  it in 1 of 3. So it is the card or driver, and the re-clamp lowering the chunk
  is what reaches it (`B-XE1-MX550-BEAT-LLAMA`).
- **Not a VRAM overcommit (2026-12-07):** peak `nvidia-smi` `memory.used` was
  1,298 MiB for infr and 1,142 MiB for `llama-bench`, of 2,048.
- **At the default chunk, one rep in three still meets it (2026-12-12, driver
  620.85.02, release `dc7c1144`):**
  `infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p 4096 -n 0 -r 3` at
  the `ubatch 1024` the default config now picks gave 1,263.36 / 1,259.63 /
  388.78 t/s; the third is the slow mode, and the submit splitter armed in that
  process (533 dispatches, 1186 ms). Not seen again in the 2026-12-13
  re-measure: 8 of 8 default-chunk runs stayed out of it (`load@4k` is 1,237 vs
  `llama.cpp`'s 1,479 t/s, -16%, `docs/perf/devices/mx550.md`).
- **The collapse again at the default chunk (2026-12-14, driver 620.85.02, run
  B):**
  `infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p 4096 -n 0 -r 3`
  (`ubatch 1024`) lost its third timed rep in 3 of 4 runs, on both builds of the
  f16 K/V staging A/B (base `17dd0ca0`, new `a2615032`, landed on `main` as
  `e3157fa9`). Reps in t/s:

  | Build | Round 1                  | Round 2                   |
  | ----- | ------------------------ | ------------------------- |
  | base  | 1269.43, 1260.20, 385.23 | 1225.98, 1223.52, 1221.56 |
  | new   | 1428.33, 1421.44, 391.33 | 1409.24, 1405.57, 362.82  |

  `pp512` and the `gemma-3-1b-it` deep cells in the same run had no slow rep.
  The JSON's `submit_cap` tracks it: 17 (base round 1), 16 (new round 1) and 16
  (new round 2) in the three collapsed runs, 108 in the clean base round 2. 108
  is the splitter's normal re-arm from the length of a 1024-row forward
  (2026-12-13: "split every 108 to 112 dispatches"), so 16 and 17 are consistent
  with the splitter having armed on a slow forward (the stderr that would show
  the splitter arming was not kept). One run on one machine, and a correlation,
  not a cause.

- **`gemm.kq_fma_split_k`** was first written to avoid this. One slice stalls
  too, so it does not fix the slow mode. It landed anyway, default on
  everywhere, as the one-slice variant behind its parameter for hardware where
  one slice wins (the owner's decision, 2026-12-01).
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
merged on `main`); all four follow-ups remain open. On the RX 7900 XTX (AMD
Windows driver) `probe_kv_alloc_cost` previously measured
`KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 19136512 }`,
the same in three runs, while `kv_buffers_commit_no_more_than_their_price`
showed eight live KV buffers committing 0 to 256 KiB each past their size (the
orchestrator's runs, 2026-11-30): the 18.25 MiB is, on that evidence, memory the
driver sets up for a heap's first allocation, which each probe round paid
because it freed its allocation before the next. `dedicated_commit` now holds a
warm-up allocation for the whole measurement, counts an attempt only when its
rounds agree within `KV_COST_PROBE_SPREAD`, and takes the largest; the test now
also fails a price more than a slack past the commitment (planted: an 18 MiB
overhead added to the probe failed it on the MX550). On the Intel Xe and the
MX550 the fixed probe prices every tested size exactly.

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
- **On the XTX at `23ede5f8`:** `gpu_seam_lfm3_session_extends_past_the_window`
  and every `vram_limit` test passed (17 of 17, against 7 failing before the
  probe fix landed), every backend priced by
  `KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 196608 }`;
  `kv_buffers_commit_no_more_than_their_price` failed its upper bound, eight
  16-byte buffers committing 32 KiB and priced 1572992 B. The 192 KiB was that
  driver rounding the 64 KiB probe up to a 256 KiB page, read as a cost per
  allocation; `kv_alloc_cost_from` now takes the overhead as the least any probe
  committed past its size, and can split the classes just past a new probe a
  word past 32 KiB (`KV_PROBE_MID`), where it was measured and committed less
  than 64 KiB and that split prices the probes lower than the one at 2 MiB. At
  `9f7e52c4` on the XTX (2026-11-30) all three checks passed, with
  `KvAllocCost { small_step: 4, large_step: 262144, large_from: 32773, overhead: 4092 }`.
  A known small over-price there: the 4092-byte overhead is the 4-byte probe's
  rounding, so a buffer that commits exactly its size is priced that much past
  it (eight 4096-byte buffers at 65504 B against 32768 committed); it errs high
  and stays inside the test's slack.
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
  and `moe_expert_budget` charge `POST_KV_DEVICE_RESERVE`, the upload staging
  past the reserve and, since `14c49034`, the pre-load allowance for arena tails
  and driver overhead (`PRELOAD_WEIGHT_OVERHEAD_DIV`, 2%, netted out by
  `net_of_preload_weight_overhead`). Tails first-fit strands beyond that
  allowance are still found only by the runner's post-load re-clamp, so a paged
  MoE session's context can still shrink a little after the load, and an
  explicit `--ctx` has only the alloc-time VRAM guard behind it.
- **The MoE term of `dense_act_reserve_at`** leaves out the int8 scale pools its
  own comment names, the bucket arrays (`bucket_rows`, `bucket_wts`, `inv_pos`,
  ids, weights) and the expert GEMM's row padding. A few percent of the term,
  inside `ACT_RESERVE_PAD`.
- **`moe_expert_budget`'s `None` arm** tests the resident weights, the upload
  staging past the reserve, `POST_KV_DEVICE_RESERVE` and the cache without the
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
  re-check it.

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
build divides (1, or an odd ratio; `gemm::attn_gqa_heads`) take `attn_decode`'s
own `_dynac` builds. Other head dims, a quantized KV cache and the bound-SSBO
dispatch take `attn_partial`'s (`attn_partial_dynac_bda`,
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
`STREAM_CACHE` 200 MiB declarations in `cpu_backend.rs` want one module-level
const, and each fallback test takes two `settled`-backed room readings where one
`VramRoom::now()` would price both. In `vram_limit_tests` every test at
`B12_ROOM` skips there (the card has under 1880 MiB free with the reader open),
as do the spilled-logits test (Qwen3-0.6B's trained window does not fit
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

### B-UNNAMED-FLAKE — an unidentified flaky test (2026-11-29)

**Kind:** flaky test, not identified and not investigated. On 2026-11-29, on the
Linux laptop (Intel RPL-U iGPU, NVIDIA MX550), one test failed once and passed
on every rerun in
`cargo nextest run -p infr-llama -E 'not test(cpu_kv_mainline_quants_coherent)'`
(that test is now split into one `cpu_kv_<format>_coherent` test per format),
under heavy concurrent CPU load from an `infr tune check` computing its CPU
reference. The test name was not captured. The likely class is a timing- or
watchdog-sensitive test that a loaded CPU pushes past a bound. Next time, write
the full output to a file and keep it, so the failing test's name and message
survive.

### B-MX550-FLOAT-FORWARD — the non-coopmat tier has no tiled K-quant GEMM without int8 dot or `gemm.kq_fma` (2026-11-30)

**Kind:** performance defect, cause found, not fixed. On the NVIDIA MX550
(TU117, no tensor cores, driver 620.73.04), one Qwen3-0.6B Q4_K_M forward on the
gate's float path (`gpu-float`, `gpu-kv-q8-float`) took seconds of GPU time and
armed the submit splitter. An `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1` profile on
2026-11-30 (release build of `485f7bce`, the float config given as a config
file): the figures are in `perf/devices/mx550.md`. Every prefill matmul was
`native_q4k` / `native_q6k`, the one-row GEMV, where the default path's
`native_gemm_dp4a_q4k` ran the tiled GEMM. So the slow forwards are prefills.

The cause is `adapter::nc_gemm_choice`, the non-coopmat tiled tier: with no f16
coopmat and `i8_dot` off, `Mmq` is out; `gemm.kq_fma` is off by default there;
`Fma` covers only float weights. So it returns `None` for Q4_K and Q6_K and the
Linear falls to the per-row GEMV. Decode has the same shape: with `mrow` and the
int8 kernels off there is no fast float decode GEMV unless `gemv.kq_fma` is on.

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
`crates/infr-metal/src/exec.rs` now call `infr_core::prof::note_untimed_replay`
under `prof.metal_device_time=flush` (through `note_flush_replay`), written
blind. Check on a Mac that a decode run with `INFR_PROF_OPS=1` and
`--set prof.metal_device_time=flush` logs the notice once and counts the
replayed forwards in the exit report. The notice's wording is Vulkan's ("carries
no timestamps ... not timed; set INFR_SEAM_NO_REPLAY=1 to time them"); on Metal
the replayed tokens' ops are not timed either, but the recorded token IS
attributed, so "attributed to one token" would be more exact.
`note_untimed_replay` takes only a replay count, no reason, so a Metal wording
needs a variant in `infr-core`'s `prof` module and `infr-prof-rt`.

Not traced: the reused notice says `INFR_SEAM_NO_REPLAY=1` times the dispatches.
On Metal that variable steers only the runner, and whether Metal's own tape is
then avoided depends on `replay_fp` changing per token.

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
°C at each start), 1-min load 0.09–0.62, no other job (linux-9060xt-infr,
`~/infr-logs/i8cm-abba2`):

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

The earlier pp512 `-r 3` ABBA on the same build (`~/infr-logs/i8cm-abba`) is
superseded. It read sclk at only 1302–1519 MHz after each run, at a 1-min load
of 0.86–0.94, so it cannot separate clock ramping from the tier (see
`docs/perf/benchmarking.md`); in it B was slower in all four pairs, by about 7%
on average (A 6878.8, B 6380.2 t/s).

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
   (linux-9060xt-infr, `~/infr-logs/gemv-honest`). Means of 3 in GB/s, with the
   range where the runs spread by more than 3 GB/s; `-` is a column with no
   build for that dtype. `bw_scan` (2048 MiB, the same card and driver, 3 runs
   on 2026-11-29 at a 1-min load of 4.68, `~/infr-logs/ubench/Vulkan0`) peaked
   at 308.2, 313.3 and 304.4 GB/s, 308.6 on average.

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

Read from `adapter.rs` (`flash_geom`), a prefill chunk takes the flash tier at
64 or more rows with hd 128, a causal mask, the standard scale, f16 coopmat and
a cache that covers the 64-key padded read. ERNIE-4.5-0.3B and Qwen3-0.6B have
hd 128 (their GGUF `attention.key_length`), so their long prompt (182 to 185
tokens) on the `gpu` and `gpu-float*` configurations (one default chunk) should
take `attn_flash_warp`, or `attn_flash_warp_bm32` where a row forces it, as
`docs/testing/gpu-tolerance.md` says. `gpu-ub32` (32-row chunks under 8192 keys)
does not. The kernel lists printed by the 2026-11-30 run on the RX 9060 XT under
RADV (`gpu_seam_tolerance_float_runs_build_no_int8_kernel`,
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
2. **Attention at depth.** B15 (`attn_decode` loses on gemma above d16384), B7
   (decode at depth: the design still open), the split-K and flash prefill
   policies at long `kv_len`, and B108 on the CPU (decode attention at depth).
   The kernel half of the prefill work is `docs/plan/27-attention-at-depth.md`
   (S3 and S7 not built); what is measured is in
   `docs/perf/vulkan-long-context.md`, "Flash prefill at depth: what limits the
   kernel".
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
   (read, certain).** In `adapter.rs` `lower_op`'s attention arm, a Q8_0 side
   takes the f16 prepass whenever `rows > 1` (`deq_k`/`deq_v`), and the scratch
   (`kvdeq_k`/`kvdeq_v`, `deq_rows`) covers the whole cached prefix up to
   `kv_len`. Other quant formats do the same unless the coopmat-only
   `flash_dequant` path takes them; the non-coopmat `nc_fa` kernel reads f16
   only, so it always pays. Appending N rows to a cache of depth D therefore
   costs work in D every chunk, so a long prompt's total grows as D²/ubatch:
   exactly the re-quantization of the cached prefix the owner ruled out for
   appends. A q8_0 KV cache, which a user sets to fit a long context, pays it.
   Fix direction: attention kernels that read the quant cache directly (as
   `flash_dequant` does for coopmat), or a persistent f16 shadow of the prefix
   updated only for new rows where memory allows; either is held to the
   tolerance gate at depth. **Measured 2026-11-30, smaller than this item's rank
   implied** (`docs/perf/vulkan-long-context.md`, "The Q8_0 KV dequant prepass
   at depth"). It grows with depth and with the number of chunks, so it matters
   more for long prompts cut into small chunks (an iGPU's 128-row ubatch,
   serve's parallel cap) than here; attention (item 3) dominates first.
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

### B-HUB-PULL-TESTS-FLAKE — four `infr-hub` `pull::tests` tests failed once under load (2026-11-28)

On the Windows box, four `infr-hub` `pull::tests` tests (one is "three bodies
never parked together") failed once with the Intel patch applied while the
machine was loaded, and passed on the branch tip without it. Not reproduced, and
unconfirmed as load flakes.

### B-CI-PR-SCOPE — scope pull request CI runs to the jobs a change needs (asked by the owner, 2026-11-28)

**Kind:** planned change, not started. A pull request runs every CI job,
whatever files it touches. Run only the jobs whose inputs changed, judged from
the pull request's changed files.

- **What exists:** two workflows. `.github/workflows/ci.yml` runs on pushes to
  `main`, `v*` tags, every `pull_request` and `workflow_dispatch`, with no path
  filter on any trigger or job. Its jobs: `fmt`, `clippy` (a matrix over
  operating systems), `docs`, `audit`, `test` (a matrix), `cpu-goldens`,
  `build`, `metal-check`, `linux-arm-check`, `test-macos`, `cpu-bench-macos`,
  `windows-smoke`, then `dist` (skipped on pull requests) and the publish jobs,
  whose `publish-github-release` `needs` the build and test jobs and runs only
  on a `v*` tag push. The only `if:` conditions are on tags and on the event
  type, never on paths. `.github/workflows/cron.yml` runs `deny` and `miri`
  weekly and on dispatch.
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
  header as before. Q5_K shares the six-bit scale layout (`k4()` serves both)
  and has no twin either. Each would need its own bit-identity check and a
  measurement on a device it reaches.

### B-INTEL-IGPU — the first run on an Intel iGPU: what failed and why (2026-11-27)

**Kind:** findings from a run, the fixes in progress and queued.

**The device.** A laptop's Intel Raptor Lake-P UHD Graphics (`RPL-U`, PCI id
`0xa721`, Xe-LP), Mesa 26.3.1 ANV, Linux 7.2.14. `infr devices` lists it as
`Vulkan0` (integrated, 11.5 GiB device-local), with llvmpipe as `Vulkan1`.
Properties that differ from the AMD parts everything was tuned on: subgroup
range 8 to 32 (no 64), `maxComputeSharedMemorySize` 48 KiB, no cooperative
matrix, 4x8-bit packed integer dot products accelerated, 15 GiB of host memory
in all. The laptop's NVIDIA MX550 (TU117) was not run: its module did not load
(driver/library mismatch after a kernel package update, pending a reboot). No
NVIDIA result exists yet.

**The model-free GPU gate on `INFR_DEV=Vulkan0`.** This was the gate filter in
`docs/testing/gpu-tolerance.md` "Running it", restricted to the kernel parity
binaries, `seam_op_parity` and `test(gpu_synthetic)`, release build at
`2813f6e4`, run serially: 484 run, 475 passed, 9 failed. The failures fall into
four groups.

1. **RoPE missed the reference on Intel:** fixed in `8e0a650a` (every rotary
   shader takes its angle from `rope_angle.glsl`; `rope_angle_matches_f64`,
   `rope_matches_host` and `rope_freq_factors_match_ggml_at_long_positions` hold
   it).
2. **Three multi-device tests failed on llvmpipe instead of skipping:** fixed,
   since CPU devices take no `VulkanN` index (`listed_devices`).
3. **Two slow-device tests forced wave64, which Intel cannot pin:** fixed
   (`gpu_seam_first_forward_split_on_a_slow_device` and
   `gpu_seam_work_split_slow_class_forward_under_the_default_budget` now use
   `slow_class_support::slow_by` instead of `INFR_FORCE_WAVE64=1`; verified
   passing on Xe1 `Vulkan0`, 2026-12-17).
4. **The two pool-guard tests see room the filler should have taken.**
   `pool::gpu_tests::a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`
   reports 1160773632 B of room after `fill_to` left half a request, and
   `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` reports
   989855744 B. `limited` sets the limit from the live `VK_EXT_memory_budget`
   reading, and after a large allocation `alloc_room` is still about a gigabyte
   above what the test expects. Suspected, not shown: ANV's budget on a
   unified-memory device follows host memory (which other processes and swap
   move) or does not count a buffer before its pages are touched. Not
   investigated further.

**The RoPE fix on the two AMD GPUs (2026-11-27).** `3def4aec` (all four rotary
shaders take their angle from `rope_angle.glsl`), on the Windows box: RX 7900
XTX (`Vulkan0`) and Ryzen integrated GPU (`Vulkan1`), AMD Windows driver
2.0.353, release, serially, reference cache `on`.

- `infr-vulkan` lib ignored tests matching `rope`, `qk_norm`, `mla_`: 12 of 12
  on each GPU. `rope_angle_matches_f64` printed
  `rope_sincos over 3668172 angles: worst 1.079e-7 absolute (|x| >= pi/4), 1.19 ulp (|x| < pi/4)`
  on both. `seam_op_parity` matching `rope`: 2 of 2 on each (the
  `Rope+ff vulkan pos 131070` err/tol line was not captured).
- `gpu_seam_tolerance` gate: 13 of 14 on each GPU. Each failure is one that
  fails identically on `main` before the change: `Vulkan0`
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`
  (B-ERNIE-MOE-FLOAT-BITS), `Vulkan1` gemma-3's float greedy check, 95 of 126
  tokens (since fixed).
- Speed, Qwen3-1.7B Q4_K_M, `3def4aec` against `72e8d84f`, 6 rounds alternating
  the two builds, two copies of each binary rotated, `infr bench -r 3`, total
  CPU load under 15%:

  | Device               | pp512, t/s           | tg128, t/s               |
  | -------------------- | -------------------- | ------------------------ |
  | RX 7900 XTX          | 11545.13 to 11334.35 | 453.43 to 440.48 (-2.9%) |
  | Ryzen integrated GPU | 230.51 to 225.49     | 27.15 to 27.11           |

  pp512 is 1.8% slower on the RX 7900 XTX (copies of one build 0.5% apart) and
  2.2% on the integrated GPU (copies 0.08% apart). tg128 on the integrated GPU
  moved less than its copies differ (0.6%). The RX 7900 XTX decode cost is owned
  by the Intel session's follow-up (the frequency table computed once on the
  host).

Everything else in that filter passed on the iGPU, including every float and
K-quant GEMV/GEMM parity binary, decode split-K attention, the logits tail,
`seam_op_parity` apart from the RoPE test, and the Intel `caps` unit tests.

**The model gate on the iGPU (2026-11-27).** This was the gate filter's model
half,
`test(gpu_seam) | test(gpu_prefill) | test(lfm3) | test(qwen35) | test(gemma) | test(paged) | test(deepseek) | test(dsv4) | test(mtp_head_cpu_vulkan_parity) | test(vram_limit_tests)`
without the `infr-vulkan` binaries and `seam_op_parity` already run above, on
`INFR_DEV=Vulkan0`, release, serially, reference cache `on`: 277 run, 273
passed, 4 failed. The tolerance cases for Qwen3, Qwen3.5, LFM3, ERNIE 0.3B and
the synthetic f16 model passed in every run.

- **The int8 runs miss on two models; the float runs pass.**
  `gpu_seam_tolerance_gemma3` fails `gpu` and `gpu-ub32` only: mean KL 0.062
  over 0.027 on the 33-token prompt; on the 180-token prompt, top-k cosine 0.60
  at position 114 under 0.71 and KL 0.65 at position 155 over 0.52. The greedy
  check passes. `gpu_seam_tolerance_synthetic_f32` fails the same two runs:
  prefill logit deviation 3.96e-3 at position 115 over 3.9e-3. Plan 19 S2b. The
  same symptom on the AMD iGPU is B-DP4A-GEMMA3-INT8.
- **Narrowed down (2026-11-27): the dp4a kernels behind `i8_dot`, not an
  Intel-only cause.** Each probe was `infr tune check --dev Vulkan0` on
  gemma3-1b with `kernels.vulkan.dp4a_kq=false` (now `gemm.dp4a_kq=false`)
  added. Turning off `tune.gemv.kq_fma`, `tune.device.sg_pref=32` (the subgroup
  width), `mmq`, or `mmv_mw` with `mrow` left the 33-token prompt's prefill mean
  KL at 6.1968e-2 each time; decode moved at most from 5.94e-2 to 5.59e-2. With
  `kernels.vulkan.i8_dot=false` every configuration passes (prefill mean KL
  3.27e-5, decode 2.31e-5). `dp4a_kq=false` alone clears most of the long
  prompt's prefill miss. In the non-coopmat tier `i8_dot` alone gates
  `NcGemm::Mmq`, the dense dp4a mmq GEMM fed by the `quant_q8` prepass, plus the
  dp4a decode GEMV (`kernels.vulkan.mmv`) and `mrow`. So the defect is the dp4a
  tier's, shared with the AMD iGPU (B-DP4A-GEMMA3-INT8), and the Windows session
  owns the fix (plan 19 S2b). Not yet split: the decode GEMV from the dense GEMM
  (`dp4a_kq=false` with `mmv=false`). On this class (integrated Xe1 under ANV:
  Xe-LP and Xe-LPG, measured on Xe-LP only) they defaulted off by the table row
  `intel-xe-lp-anv-integrated-i8-dot` (`device.i8_dot` false, by
  B-ACCURACY-AUDIT's rule). That row is now `intel-xe-lp-anv-integrated-mmq-lo`:
  the dot is back on and the prefill GEMMs run two int8 codes per activation
  (`gemm.mmq_lo`), gated here on 2026-11-28 (B-DP4A-GEMMA3-INT8). Not checked:
  whether the AMD iGPU (B-DP4A-GEMMA3-INT8, the same symptom) is owed a row of
  its own; that needs `infr tune check` on it.
- **`gemv.kq_fma` on this class: measured 2026-11-27, not taken.** With the
  `device.i8_dot` row on, the tg128 figures are in `perf/devices/xe1-anv.md`
  (`-r 3`, alternated, load under 1.6), and `infr tune check` passes with it on
  gemma-3-1b, Qwen3-0.6B and LFM3-1.7B. The distance does not move one way:
  gemma-3's decode KL improves in every run (`gpu` mean 1.975e-5 to 1.874e-5),
  Qwen3-0.6B's `gpu` run improves (mean 1.730e-6 to 1.061e-6) while its
  `gpu-ub32` decode gets further (mean 1.039e-6 to 1.517e-6, max 1.072e-5 to
  2.343e-5), and LFM3's `gpu` decode mean goes from 1.392e-7 to 1.409e-7.
  AGENTS.md takes a speed change only with no accuracy drawback. **The owner
  declined it on 2026-11-27**: the rule holds even where every run stays inside
  its bounds. Revisit now: the `device.i8_dot` row is gone (replaced by
  `intel-xe-lp-anv-integrated-mmq-lo`), which was this entry's condition; the
  figures above were taken with the dot off and are not the ones to decide on.
- **The VRAM-limit tests disagree with ANV's budget.**
  `vram_limit_tests::auto_ctx_before_the_load_is_the_ctx_after_it`: Qwen3-0.6B
  under a 1400 MiB limit opened with 1576 tokens and ran with 1125 ("27525120
  bytes promised and not held"), and under 1600 MiB opened with 3652 and ran
  with 2710. `explicit_ctx_short_of_the_room_after_the_weights_is_refused` was
  served in Q8_0/Q8_0, not f16. This is probably the same as group 4 above: what
  ANV's memory budget reports on this unified-memory device. Not investigated.

**The model tolerance gates skipped on this laptop until the margin scaled.** On
a unified-memory device the harness required free host memory of twice the model
plus a fixed `UNIFIED_HOST_MARGIN`, which a 15 GiB host never has. The margin is
now `unified_host_margin` (`tests/support/hostroom.rs`), the smaller of that cap
and a share of total host memory (`infr_plat::mem::total`), and the rule has one
copy. The small catalogue models (Qwen3 0.6B and 1.7B, Qwen2.5 0.5B, Gemma 3 1B,
Qwen3.5 0.8B, ERNIE 4.5 0.3B Q4 and F16, Llama 3.2 1B, LFM3 1.7B) are cached on
the laptop; their gate run on the iGPU is the next result to record here.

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
  (`SharedVk` in `crates/infr-vulkan/src/lib.rs`), so that reason no longer
  applies; whether two backends on ANV now see each other's unwritten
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
  GB of swap in use during the measurements). The `vram_limit_tests` sweeps at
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
buffer. On the Intel iGPU (Mesa ANV,
`--set kernels.vulkan.tune.device.i8_dot=true`, quiet machine, builds
alternated), the gemma-3-1b-it Q4_K_M tg128 gain is in `perf/devices/xe1-anv.md`
(`infr bench -p 0 -n 128 -r 3`, two rounds each). The build before the RoPE work
ran lower still, so this is more than RoPE ever cost. Qwen3-1.7B decode barely
moved, and prefill is unchanged on both. The output did not change: the kernel
dumps are bit-identical to the build before, the tolerance rows are identical,
and greedy `infr run` text is identical.

What is known:

- The decode dispatch structure is the same. `prof.stages` shows the same
  barrier counts per submit; the exec time per token is in
  `perf/devices/xe1-anv.md`.
- The decode submits are not in the `prof.ops` report, which covers only the
  prefill chunks. In prefill, the `qk_norm_rope` dispatch time is in
  `perf/devices/xe1-anv.md`, which is far too little to explain 11 ms a token.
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
submits on both builds.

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
(B-INTEL-IGPU). Metal still calls the built-ins: `rope_ffn.metal` (its three
rope kernels, which compute the frequency in the shader with `pow`) and
`attention.metal` (the MLA rope). The library is not built with fast math
(`Pipelines::build` calls `set_fast_math_enabled(false)`), so the claim that the
built-ins take the fast path no longer holds; but the `pow` defect stands, since
Vulkan takes host `rope_freqs` and `rope_angle.glsl` and Metal does neither, and
the shader's `pow`, `sin` and `cos` have not been measured against the CPU
reference over the RoPE domain. Port the include to Metal (`metal::precise::`
alone does not make the frequency bit-identical to `rope_freqs`), with the same
kind of test the Vulkan side has (`ops::tests::rope_angle_matches_f64`), and run
it on macOS CI or a Mac.

### B-HANDOFF-2026-11-26 — where the session of 2026-11-25/26 stopped

**Kind:** work raised and not finished, in the order it should be picked up.

1. B-DECISIONS-2026-11-25, from item 3 on.

Plan 15 R0 (the live KV spill priced before the weights' automatic host tier)
covers only the spill placement decides before the load, a streamed dense
session whose whole cache goes to system RAM. Left and not verified:

- **A spill decided after the load is still checked beside a tier sized without
  it.** The re-clamp's `CtxRung::Spill` (`seam::reclamp_ctx_with_host`) runs
  when the room measured after the load is short of what placement priced for a
  cache in device memory; by then `vulkan_host_tier` has built its arena (dense
  or MoE) from the whole spare, and `refuse_unhostable_kv` charges it
  (`host_tier_bytes`). Read from code, not reproduced. Plan 15 R1 (the ledger)
  is where it gets priced first.
- **`infr serve --parallel N` forks are not priced before the tier.** Placement
  prices one slot; `refuse_unhostable_forks` checks the other N-1 spilled caches
  after the arena was sized. Not run.
- **Seen and not investigated:** SmolLM3-3B Q4_K_M on the RX 7900 XTX with
  `INFR_VRAM_LIMIT=3g INFR_CACHE=1g INFR_KV_OVERFLOW=1 --ctx 32768` fails on the
  VRAM guard ("205.5 MiB requested + 2.79 GiB already in use > 2.75 GiB budget")
  instead of spilling the cache. The R0 change does not touch that path; whether
  it failed the same before was not run.
- **The dense call site's wiring is covered only by the ignored test.**
  `seam::price_host_tier` is what both placement and the non-ignored order test
  call, so the order inside it fails a CI test when broken; the call site in
  `vulkan_moe_binder` passing `None` for the spill (or no reading) would pass CI
  and fail only `a_streamed_spill_is_priced_before_an_automatic_host_tier`.
- Not run: Metal, Windows, a MoE model with a spill. The R0 real-model test
  (`a_streamed_spill_is_priced_before_an_automatic_host_tier`) needs
  `systemd-run --user` to limit host memory and skips without it.

PR #110 (Gemma 4 image input) had no answer to the rework request, so the work
is ours (owner, 2026-12-06): `docs/plan/29-image-input.md`.

Not verified in the follow-ups to PRs 113–116 (one KV format resolver,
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
ERNIE-4.5-21B-A3B is refused by expert parallelism (shared expert). The
layer-span mark in the seam's graph builder is read by code only: a layer span
is a prefill, which the switch does not touch unless it is an MTP verify batch.
The MTP draft head keeps int8 GEMVs with the switch on (a choice, not checked
for effect on acceptance). Nothing ran on Windows or Metal.

### B-PLACEMENT-TOKEN-FLIP — a streamed, spilled session decodes other tokens than a resident one: the prefill chunk, not a defect (2026-11-26)

**Kind:** behaviour that surprised us and is not a bug.

Recorded in `docs/testing/gpu-tolerance.md`, "Placement and the prefill chunk".

**Not verified:** other models and devices; prompts longer than a few hundred
tokens (more chunks); the `INFR_VRAM_LIMIT=3g INFR_CACHE=1g` refusal from the
handoff entry, which is a separate question. Streamed weights with a resident KV
at chunk 128 was not run on its own: every `INFR_VRAM_LIMIT` small enough to
stream refused a resident cache on this desktop (B-VRAM-LIMIT-REFUSES-STREAM),
so it was forced with `INFR_CACHE=1g` at the default chunk instead.

### B-DECISIONS-2026-11-26 — owner's decisions on the MoE switches and accuracy (2026-11-26)

**Kind:** decisions taken, with the work each one queues. The two default flips
are built (both parameters on by default, `docs/testing/gpu-tolerance.md`, "On
by default"); what is below is not.

- **Rule: accuracy first.** A performance change is accepted only with no
  accuracy drawback; fast and wrong is not an option (now in `AGENTS.md`, "What
  to work on"). The decisions below follow from it.
- **Not run where the two defaults also switch on: Windows, NVIDIA, Intel.** Ask
  the Windows session for the parity tests (`moe_ffn_batched_experts_hi_switch`,
  `moe_decode_float_switch`,
  `gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) and the MoE
  models' `measure_gpu_tolerance` on both its GPUs; NVIDIA and Intel have no box
  here. The decode and prefill cost was not re-timed with the flip: the figures
  are the earlier A/B's (ERNIE-21B tg128 -18.4% on the integrated GPU, -3.3% on
  the RX 7900 XTX; pp512 -1.1% and -1.4%, measured before the PR #111 staging
  rewrite, item 9 of B-PR-AUDIT-2026-11-26); a quiet-window A/B of the shipped
  build against both parameters off is owed.
- **Win back the integrated GPU's decode speed with `mmv_mw.moe_float` on** (a
  faster float GEMV for its decode), without going back to int8.
- **MoE families that now get both defaults and were never measured with them:**
  DiffusionGemma (its denoise canvas runs the batched MoE arm on every step, and
  its denoise loop amplifies numeric noise into different tokens), gemma4moe
  (gemma-4-26B-A4B), Qwen3.6-MoE (`qwen35moe`) and llama4. None has a GGUF in
  the local HF cache (checked 2026-11-26: the cached gemma-4 files are the dense
  12B and E2B, the Qwen3.5 files the dense 0.8B and 4B-MTP). Needed: a Q4_K_M
  (Q4_K/Q6_K experts, so the outlier build is reached) of each, then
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

- **How to read the unforced (own-routing) figures, measured 2026-11-26.** A run
  that picks its own experts is deterministic (two processes gave byte-identical
  scored lines), but its figures move between configurations of equal accuracy
  by where a router near a tie falls. Between the shipped prefill chunk height
  and 32-row chunks, under the same parameter settings, Qwen3-30B-A3B on the RX
  7900 XTX moved by up to 182 differing selections, 6 top-1 matches and half a
  decade of decode worst KL; the all-float runs, which differ at 49 to 377
  selections, still show a prefill worst KL of 5.0e-2 on the integrated GPU,
  above both int8 defaults. So a one-run unforced comparison of two settings is
  weak evidence. Old defaults against new, the unforced losses were inside that
  spread on Qwen3-30B-A3B (RX 7900 XTX) and ERNIE-21B (integrated), and reversed
  at the other chunk height. Outside it, all small: Qwen3-30B-A3B on the
  integrated GPU, prefill worst 2.25e-2 to 3.83e-2 and mean 2.38e-3 to 2.62e-3
  (`quant_q8.experts_hi`); ERNIE-21B on the RX 7900 XTX, prefill mean 9.69e-4 to
  1.04e-3 (`quant_q8.experts_hi`) and widest differing margin 6.5e-3 to 9.1e-3
  (`mmv_mw.moe_float`); some of those spreads are zero only because a prompt
  shorter than 32 tokens is one chunk at either height. First rows went from
  8.3e-2 to about 5e-3 on Qwen3-30B-A3B on both GPUs. To do: a scoring of
  unforced runs that is not hostage to one tie (several prompts and chunk
  heights, reported as a distribution) before the next default is judged on it.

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
The paged-MoE tests in `cpu_backend.rs` wait for the figure to settle between
runs (`settle_freed_vram`); the gate does not. What would settle it: on the RX
9060 XT, run the gate on `ernie-21b-moe` with `paging.stats` and see whether any
forced run after the first reports a pager. The fix's shape is library code in
`tolerance::gate`: wait for the device's memory in use to settle before each
forced run, or hold one backend per configuration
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

- **The cache saves less than hoped, because the reference is about a quarter of
  the gate.** `gpu_seam_tolerance`, 14 of 14 in every run, not in a quiet
  window: on the RX 7900 XTX 401 s with the cache off, 284 to 289 s warm; on the
  integrated GPU 989 s warm against 1087 to 1166 s in earlier uncached runs of
  other commits (not a same-commit comparison). The rest is the GPU side: every
  forced run and greedy generation opens a fresh Vulkan backend and uploads the
  weights again. One backend per configuration (plan 17's slice 3, now
  `docs/plan/18-serve-model-manager.md` T1) is the larger saving and is not
  built.
- **Slice 2 is not done:** the remaining callers (`infr tune check` calls
  `gate::check`, which passes no cache, so its CPU reference is computed every
  time) and the quiet-window measurement, cache off against cold against warm,
  alternated, on both GPUs.
- **Not checked:** Windows (renaming over a file being read, symlinks, the
  lock); the memory and time of the second model load the separately loaded
  reference costs on large models; whether any code the CPU reference runs lives
  in a crate the fingerprint does not hash, beyond a spot check (a test now
  fails when a new workspace crate is reachable and unclassified). The
  2026-12-07 review found that it does, fixed except for
  B-TOL-REFCACHE-VULKAN-RESIDUE.
- **Known limits:** the canary recomputes one run per case, so a key gap that
  only affects longer prompts or the KV-format and forced-along runs is caught
  by `INFR_TOL_REFCACHE=verify`, not by `on`. The fingerprint does not cover
  external crates' feature unification or a local `[patch]`. A generation was
  about 2.2 GB before the 16K deep cases, which add their 100 to 170 MB entries,
  and a new one starts with most commits that touch the hashed crates; old ones
  go after three days or past the 16 GB cap.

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

The other non-test `infr_vulkan::` reads in `seam/mod.rs` were traced by reading
their callers, and the CPU reference does not reach them:

- **`linear::dense_stream_supported`** (in `dense_stream_groups`): its two
  callers are `dense_stream_load_held`, which takes a `&VulkanBackend`, and
  `vulkan_moe_binder`; both read `vk.capabilities()`.
- **`kv_vram_bytes` and `kv_overflow_vram_cap`** (in `kv_spill_split` and
  `kv_spill_cap`): the callers are `spill_split_held` (its caller in
  `seam/model.rs` has a `VulkanBackend`), `refuse_unhostable_forks` (called on
  `self.vk`), `vulkan_moe_binder`, and `reclamp_ctx_with_host`, which returns
  before the split when `Backend::device_alloc_room` is `None`, as it is for
  `CpuBackend` (it has no override of the default).
- **`VRAM_GUARD_MIN_ALLOC`** (in `kv_guarded_bytes`): `refuse_unallocatable_kv`
  is called from the runner's cold init with the CPU backend too, but
  `kv_guarded_bytes` returns `None` before the constant is read when `room` is
  `None`, which it is for `CpuBackend`.

Read from the code, not run.

### B-SERVE-COMPLETIONS-LOGPROBS — what the `/v1/completions` and logprobs follow-ups left (2026-11-26)

**Kind:** decisions for the owner and gaps, after the follow-ups to PRs #117 and
#118.

- **Decision, for the owner: what a reported logprob includes.** The values are
  the logits after `logit_bias` and the penalties, before temperature and the
  truncating samplers (`docs/server.md`, "Logprobs"); llama.cpp's server reports
  from the raw logits. Switching to raw is a small edit at the `token_logprob`
  callers in `crates/infr-llama/src/seam/runner.rs`, plus the docs.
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
  weight (`NORM_WEIGHT_STEMS` in `seam/runner.rs`) to f32, as the converter
  writes them. (`wload` widens more for other files: any non-F32 `ssm_conv1d` or
  `shortconv.conv` weight, and deepseek2's `attn_k_b` / `attn_v_b`, which it
  dequantizes.) The widened biases are checked on CPU only: the qwen2, qwen3 and
  lfm3 pair tests are bit-identical, and
  `bf16_biases_in_a_directory_run_as_their_f32_values` (`hf_safetensors.rs`) and
  `f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values`
  (`seam/runner.rs`) hold the widened biases to their f32 values.
  `f16_and_bf16_norms_in_a_directory_run_on_vulkan_as_on_the_cpu` runs F16 and
  BF16 norms on Vulkan against the CPU. No GPU backend has run a directory
  otherwise: not a widened bias, LFM3's widened conv weight or bf16 attention
  gate, nor the upload of a built `rope_freqs`.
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
  parameters in `tuning/families.rs` whose default is a rule, and every kernel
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
- Which forcing knobs exist: `INFR_NO_COOPMAT=1` (honoured by the test helpers
  since the PR #112 follow-up), `INFR_TUNE=<param>=<value>`, and the
  `kernels.vulkan.*` switches. A tier with no forcing knob is a gap to list.

### B-PR-AUDIT-2026-11-26 — second pass over the pull requests merged this session (owner's request)

**Kind:** review owed, not started; the owner asked for it on 2026-11-26, to run
once the queued merges are in.

PRs #111, #112, #113, #114, #115, #116, and #117 and #118 once merged, each had
one fresh review plus a check of that review. Several findings since then came
from a second look, not the first: an explicit KV format priced without the
runner's alignment fallback, a rope dispatch site the fix missed, a test that
passed without the change it was added for, and a later pull request (#119) that
reverted a follow-up fix. So the merged changes get one more pass, by reviewers
that did not see the first reviews, looking for the same kinds of thing:

- a site with the same defect that the fix did not reach;
- a test that cannot fail, or does not exercise the line that changed;
- an estimate or gate that disagrees with what the code it guards really does;
- a claim in a comment, doc or changelog entry that the code does not bear out;
- an input the new code neither handles nor refuses;
- interactions between the merged changes themselves, and with our follow-ups.

Scope is the merge commits and our follow-up commits from `1b292bb5` on.
Findings go through the normal coder then reviewer flow.

**First part done 2026-11-26: #113, #114, #116 and our follow-up (`f492c19a`,
`fc8511e4`).** No case was found where an estimate prices a KV format pair other
than the one the runner allocates. Found while fixing that part's findings and
not fixed:

- **LFM3's `head_count_kv` refuses a negative entry as `holds I64(-1)`**
  (`lfm3_layer_kinds`), where the other readers say "must be positive"; it is
  refused either way. Its zeros are layer markers, so "positive" would misstate
  that key.
- **`qwen35::Cfg::from_gguf`** (the raw metadata parse only tests use) reads
  `head_count_kv` as a scalar with no check; it feeds no attention, so it was
  left.
- **Behaviour, not a bug:** llama.cpp does not refuse a KV head count that does
  not divide the head count at load either (`llama_hparams::n_gqa` truncates
  `n_head / n_head_kv`); its graph build aborts instead, on the
  `ggml_can_mul_mat` broadcast assert that both `ggml_mul_mat` and
  `ggml_flash_attn_ext` make (`ggml/src/ggml.c`).

To fix, none done yet:

5. **Older, lower:** the Vulkan prefill's `kvdeq_k`/`kvdeq_v` scratch for a
   non-f16 KV side (two buffers of two bytes an element, up to the full context)
   is priced by nothing (about 128 MiB for Qwen3-14B at 32768 tokens; not
   checked whether `ACT_RESERVE_PAD` absorbs it); the multi-GPU backends' names
   fail `kv_ladder_fmts`'s backend check, so a named KV format silently
   allocates f16 there.

**Second part done 2026-11-26: #111, #115, our rope follow-up and our MoE
outlier-quantizer commits.** No wrong-result defect found. The pair nobody had
reviewed together is clean: PR #111's prefetch writes only per-thread registers,
and the outlier term reads the current block's staged data and its own `hres`
entry.

Items 6 and 7 (the attention and expert-parallel remap grids, the recorder rope
oracle) are fixed. Left from them:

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

To fix, none done yet:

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

The standing fact behind several of these: CI runs no Vulkan GPU test (it passes
`--include-ignored` for the Metal crate only), so every claim about a kernel
rests on local runs.

**Third part done 2026-11-26: #112, #117, #118 and their follow-ups**, by
reading (nothing run on a GPU). The kernel findings (the split-K sum pass past
the workgroup limit, `gemm.kq_fma` turning a breaching weight into an error, no
test of the adapter's split-K route) were fixed the same day. The shader's index
arithmetic was worked by hand for several shapes and found consistent; the
shared-memory figure matches the shader's arrays. To fix, none done yet:

10. **The MTP gating for penalties and `logit_bias` is unobservable, and the
    changelog describes it as live.** `mtp_enabled()` returns `false` (MTP is
    parked), yet a `Fixed` entry says an MTP-enabled model now applies a
    request's penalties and `logit_bias`, and the logprobs entries describe
    skipping the MTP draft-verify loop. Correct the wording. If MTP is
    un-parked: no MTP entry point (`generate_mtp_spec_*`) takes a `RequestCtx`,
    so that path would also ignore the request's temperature, top-p, top-k, seed
    and min-p, miss the stop-sequence abort, and never see the server's deadline
    or a disconnect; a slot would be held until `max_new`.
11. **`SpecMetalChat::generate` drops the penalties silently** (macOS, read from
    code, not run): `refuse_seam_only_fields` refuses `logit_bias`, `min_p` and
    `logprobs` but not `presence_penalty`, `frequency_penalty` or
    `repeat_penalty`, and `generate_metal_spec` gets no request. Refuse them
    there or apply them.
12. **`/v1/completions` parsing:** `prompt: []` answers "batched prompts are not
    supported" (an empty array matches the batched arm) where "prompt is
    required" is meant; `n`, `best_of` and the legacy `logprobs` count are plain
    integers, so `"n": 1.0` is a generic body-parse 400 where the chat route
    accepts it.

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
  GEMM in the float runs"). The XTX under `INFR_NO_COOPMAT=1` is a stand-in, not
  a class.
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
  `INFR_NO_COOPMAT=1`.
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
on the iGPU or the XTX with `INFR_NO_COOPMAT=1`; no table row sets it.

### B-DECISIONS-2026-11-25 — owner's decisions, and the slices they queue (2026-11-25)

**Kind:** decisions taken by the owner on 2026-11-25, one question at a time.
Each is a slice to run through the usual coder, reviewer and gate flow; delete a
line when its slice ships.

Queue order (the owner's): MoE routing first, then the rest in the order below.
(Item 1, the download fan-out, shipped; see B-FANOUT for what it left.)

2. **MoE routing: keep int8, fix the GPU activation quantizer (B207).** The
   slice ran 2026-11-25 (`docs/testing/gpu-tolerance.md`, "The routed experts'
   outlier quantizer"): f32 block scales and sums change nothing; carrying each
   32-block's outlier exactly fixes the first rows, and is built as the Vulkan
   tuning parameter `quant_q8.experts_hi` (built off; on by default since
   2026-11-26). It takes Qwen3-30B-A3B's first rows from 3.8e-2 to 2.5e-4 (RX
   7900 XTX) and 1.3e-3 (integrated GPU) and lowers the forced KL on the RX 7900
   XTX, but leaves the routing gap: forced, the selections differing fall by 1%
   to 21% (Qwen3-30B-A3B on the RX 7900 XTX: 339 to 318), where the Float runs
   differ at only 13 to 20 selections. The dense decode GEMVs on float
   (`kernels.vulkan.mmv_mw = false`, now `mmv_mw.decode_int8 = false`; measured,
   not built as a MoE-only switch) take 7% to 19% off the selections differing
   and 5% to 44% off the mean KL. Timed on the RX 7900 XTX (the doc's Speed
   tables): the parameter costs 8.7% of pp512 on Qwen3-30B-A3B and 8.0% on
   ERNIE-21B-A3B; float dense decode GEMVs cost nothing on Qwen3-30B-A3B (+0.4%)
   and 3.4% of tg128 on ERNIE. **Decided 2026-11-25 (superseded 2026-11-26, both
   on):** (i) `quant_q8.experts_hi` stays off; make the remainder load cheaper
   and re-time; (ii) build a MoE-only float dense decode switch, default off.
   **Both built 2026-11-25** (the doc's Speed section and "(d)"): (i) a split
   block is now marked by the sign bit of its f16 scale, so the expert GEMMs
   read a remainder only for marked blocks; output is bit-identical to the first
   build's, and pp512 now costs 1.1% on Qwen3-30B-A3B and 1.4% on ERNIE (was
   8.7% and 8.0%; RX 7900 XTX; measured before the PR #111 staging rewrite,
   re-measurement owed), what is left mostly the quantizer's two extra
   reductions. (ii) is the tuning parameter `mmv_mw.moe_float` (harness
   configuration `gpu-moe-decode-float`): on a MoE model it runs exactly what
   `mmv_mw = false` runs, so its accuracy rows are `gpu-dense-decode-float`'s;
   tg128 +0.2% on Qwen3-30B-A3B and -3.3% on ERNIE on the RX 7900 XTX, -18.4% on
   ERNIE on the integrated GPU (Qwen3-30B-A3B not timed there). **The owner
   decided both defaults on (2026-11-26, built):** `quant_q8.experts_hi` (first
   rows 3.8e-2 to 2.5e-4 on Qwen3-30B-A3B for about 1% of prefill) and
   `mmv_mw.moe_float` (7% to 19% fewer forced selections differing, free on
   Qwen3-30B-A3B's decode, 3% of ERNIE's on the RX 7900 XTX and 18% on the
   integrated GPU; a device-specific default is possible, it is a tuning
   parameter). Still open: (iii) whether the routing gap is worth more (the
   simulation's only lever was finer blocks, 8 elements: about 40% fewer
   selections differing, a change to every int8 kernel family). The real MoE
   models still have no tolerance table row; with the defaults decided, rows can
   be set from the shipped configuration's figures
   (`docs/testing/gpu-tolerance.md`, "On by default"), not done.
3. (done)
4. (done: shipped in 0.5.0)
5. **Spill ordering and the spilled session's chunk.** Measure decode and
   prefill for spill-before-stream against stream-before-spill, and a short
   against a tall prefill chunk on a spilled session (RX 7900 XTX under
   `INFR_VRAM_LIMIT`, quiet window). Change the defaults where the result is
   clear; bring a real trade-off back to the owner.
6. **`sample_topk` exact ties.** Built in `83e5dac3` (test
   `sample_topk_breaks_exact_ties_by_lowest_index`); the decode A/B the owner
   asked for after it is not recorded, so it is still owed (`sample_topk`, tg128
   before and after on one device; a measurable slowdown goes back to the
   owner).
7. (done: shipped in `2fcb3d2b`; see `docs/internals/cpu-activations.md`, "Q5_0
   at one row: int8 activations over f32")
8. (done)
9. **Sampler order: match llama.cpp.** Top-p on the raw probabilities,
   temperature last, in `sampling.rs`, `infr-cpu`'s `sample_token`,
   `sample_topk.comp` and the Metal sampler together; a test at logits
   `[2, 0, 0]`, temperature 0.6, top_p 0.9; decode speed check. Not built:
   `truncated_softmax` (`sampling.rs`) still cuts the nucleus on tempered
   probabilities, and the other three copy that order, so below temperature 1
   infr's nucleus is systematically smaller. At the test's logits llama.cpp
   keeps all three tokens (raw 0.787 / 0.107 / 0.107) and draws token 0 at
   0.933; infr's tempered 0.933 already passes the cut, so it always draws
   token 0. infr's order is HF transformers', whose `generation_config` the
   `arch_sampling` defaults come from. The switch re-pins the GPU parity and
   `reference_full_sort` tests.
10. (done)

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
baselines; `INFR_NO_ATTN_DECODE=1` reproduces them.) `attn_partial_bda` is **59%
of decode GPU time** at d32768 and scales exactly linearly with KV.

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
`INFR_NO_ATTN_DECODE=1` to compare against the old baseline.

**Still falling back to `attn_partial`** — each would need its own member of the
`attn_decode` family: planar-Q8 and mainline-inline quant KV (**this is what
gemma runs by DEFAULT at full context, so it is the biggest remaining coverage
hole**), the DiffusionGemma canvas mask, `rows > 1` (small-m spec-verify and
prefill), the bound-SSBO (non-BDA) dispatch, `chunk > 512` (only reachable above
~524k keys under `INFR_KV_OVERFLOW`), head dims other than 128/256/512, and a
RING cache on a `window == 0` layer (unreachable today — only SWA layers are
allocated as rings — and the static gate's row bound rejects it rather than
assuming).

The one place the specialization LOSES is gemma above d16384 — see B15.

### B8 — what is still ESTIMATED after the measured-fit slice

**Tag:** re-measured 2026-08-04 · **Blocked on:** nothing; each item below is a
bounded piece of work, and none of them is currently causing a failure

The original entry claimed the reserve's runaway term was the non-flash score
tile, priced as "2 live pools at the final ctx" while the real pools "ACCUMULATE
across the ~150+ chunks of a deep prefill". **Both halves were wrong**, and the
measurement that settled it is now permanent machinery:
`Backend::activation_peak` (a high-water mark of live `Activations` bytes) and
the runner's `activation reserve too low` warning. Each chunk's `execute` drops
its pool before the next builds, and every layer of a chunk shares one `kv_len`,
so ONE tile is live — the model was over-reserving, by 3.5x at a 128-row chunk.

What actually broke the fit, on the reported gemma-4-31B UD-Q5_K_XL case
(reproduced at margin 1.0, `bench -p 0 -n 4 -d 19000`, which died on a 4 MiB
alloc **2 MiB** past the guard budget):

| term            | planner        | actual                         | delta   |
| --------------- | -------------- | ------------------------------ | ------- |
| weights         | 21 871 930 488 | 22 353 012 736 (217 arena blk) | +481 MB |
| KV              | 2 559 590 400  | ~2 504 MB                      | −56 MB  |
| activation peak | 911 343 616    | 262 MB                         | −649 MB |
| driver-side     | 0              | 187 MB after load → 368 at pk  | +368 MB |

So the fix was not a better activation model: it was to stop estimating the
things the device can be ASKED about. `reclamp_ctx_to_live_room` re-decides the
window between the weight upload and the KV allocation, against
`Backend::device_alloc_room`. What is still predicted at that point:

- **The activation reserve**, now re-fit to measured peaks with named MoE and
  DeltaNet terms and a 1.5x pad (`ACT_RESERVE_PAD`, sized by the worst arch
  measured — Qwen3.5-4B-MTP at 1.42x).
- **`POST_KV_DEVICE_RESERVE`** (256 MiB) — the pipelines/descriptors the driver
  builds while recording the first forwards, measured at 181 MiB on the largest
  model here.

**What is left, in the order it matters.**

1. **The per-arch activation algebra is whack-a-mole, and the structural fix is
   known.** Every term in `dense_act_reserve_at` re-derives, in the seam, what
   `runner.rs`'s `build` closure already declares exactly (`g.internal(...)`,
   each `batch * <width>`), plus what the Vulkan adapter's `pooled(...)` sites
   allocate. Fitting it per arch found three misses in one afternoon (MoE expert
   scratch, qwen35's DeltaNet mixer, qwen35's double-width `qg`/`gate_a` pair) —
   each caught by the new warning, none by a test. The fix is to SUM the graph's
   `Internal` tensors instead of modelling them, which needs the graph buildable
   for a shape before the KV cache exists; today `build` is defined after the
   cold-init block and closes over the KV handles. The pooled attention/MoE
   terms would still need the adapter's tier predicate (the old option 1).
   - **Another miss, 2026-12-08:** Qwen3.5-0.8B Q4_K_M on the RX 9060 XT (RADV,
     Mesa 26.3.1), main `40a9d669`, `infr bench -p 2048 -n 0` (ctx 2064,
     prefill_chunk 1024) warned `activation reserve too low`: `activation_peak`
     652871808 against `reserved` 551692288 (623 against 526 MiB, 18% short
     despite `ACT_RESERVE_PAD`). The gpu-allocator 0.28 branch with the
     activation recycler (`152d34ba`) shows the same peak and reserve, so the
     allocator is not the cause. As with the earlier misses, the warning was the
     only thing that caught it.
2. **The chunk rung is still chosen pre-load, against the light weight
   estimate.** The re-clamp can LOWER it (`repin_ubatch_lower`) when that buys
   context, but placement's resident-vs-stream decision itself is unchanged and
   ~2% optimistic on weights. It self-corrects into a smaller window rather than
   a failure, so this is a context cost, not a correctness one. Whenever the
   reserve moves, re-check `docs/perf/results.md`'s placement box, which names
   the rung a model settles on: gemma-3-12b went 256 → 1024 rows at ctx 131072
   in this slice (780 t/s, was 760), while gemma-4-31B's documented 256 rows at
   d4096 and 1024 rows at `pp512` were re-measured and still hold.
3. **The context is ~1.5k tokens more conservative than the device strictly
   requires.** gemma-4-31B advertises 14 592 (the interim-margin build said 15
   872, and 19 021 was measured to miss by 2 MiB). The gap is
   `POST_KV_DEVICE_RESERVE` + the allocator's own 256 MiB `GUARD_HEADROOM` + the
   reserve's pad. Reclaiming it means measuring the driver-side growth on more
   than one GPU first — 181 MiB is one sample, on one RADV version. The 14 592
   was measured while every estimate still added 64 rows per layer; those rows
   are gone (B13), so the figure is a little higher now and was not re-measured.
4. **Every measurement here is from one 7900 XTX on RADV.** The arena-tail
   percentage, the driver-side growth and the activation peaks are all
   Mesa/RADV/discrete numbers. An Intel or NVIDIA driver could report its budget
   with different granularity, and an iGPU shares the heap with the host.
5. **Metal and CPU are untouched by design**: `device_alloc_room` and
   `activation_peak` default to `None`, so both keep exactly their previous
   behaviour and neither gets the measured clamp. Metal has a working-set query
   that could implement the first.
6. **`infr serve --parallel N` was exercised at N=2** (two 40960-token slots on
   Qwen3-1.7B, a request served) but not at a size where the re-clamp fires, so
   the interaction between a shrunk window and `vulkan_slot_ctx`'s divide-by-N
   is reasoned, not measured.

### B12 — what the explicit `--ctx N` fit ladder still does not cover

**Tag:** raised 2026-08-02 · **Blocked on:** nothing; the refusal shipped
(2026-10-28), these are its gaps

**Shipped:** `SeamModel::refuse_explicit_ctx` refuses, before any weight loads,
when `seam::kv_floor_alloc_bytes` (each side at the cheapest of the requested
format, f16 and q8_0, the ring wherever possible, the shortest prefill chunk)
exceeds `alloc_room()`. The runner repeats the check with the exact buffers
against the measured room between the weight upload and the KV allocation. Both
count only buffers of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`, and both
skip under `INFR_KV_OVERFLOW` and `INFR_NO_VRAM_GUARD`. Observed on the iGPU:
Qwen3-0.6B at `INFR_CTX=1000000` is refused in under a second with the sizes.

**Gaps:**

- **The refusal ignores the weights**, so it covers only "the KV cache alone
  cannot fit". A window whose KV fits but KV + weights does not stops at dense
  placement's streaming-floor error, which now names the context and the KV size
  (observed on the iGPU: Qwen3-0.6B, f16 KV, `INFR_CTX=500000`). Folding the
  weights into the early refusal is provable only for a model that cannot stream
  them.
- **Observed now, on the integrated GPU only, under `INFR_VRAM_LIMIT`**
  (`seam::model::vram_limit_tests`, Qwen3-0.6B with 1880 MiB of room above what
  is in use): `explicit_ctx_short_of_the_room_after_the_weights_is_refused`.
  Since the fit before the load prices the weights as the arena commits them,
  the upload staging and `POST_KV_DEVICE_RESERVE` (B-PRELOAD-CLAMP), the largest
  f16 window it accepts (7 546) runs as asked. The post-load refusal is reached
  by a window the fit rejects and dense placement still takes resident, because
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
  still fail a request on it. The guard (and so the floor) counts only buffers
  of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`: on Qwen3.5-0.8B each DeltaNet
  layer's S state is exactly 1 MiB and counts, and only its 73 728-byte
  convolution state is skipped (18 layers x (73 728 + 1 048 576) = 20 201 472
  bytes, the snapshot the estimate adds).
- **Callers can still pass the estimate something the runner will not
  allocate.** The function is exact for the ring flag, chunk height and formats
  it is given; two callers derive those apart from the runner.
  `SeamModel::kv_fit_fmts` prices a requested format the runner may gate back to
  f16. `cpu_committed_bytes` prices f16 with no ring whatever the run picks.
  Each is an estimate of the inputs, not of the bytes; none was changed.
- **Extra slots are divided, not priced.** `SeamModel::vulkan_slot_ctx` gives
  each of `n_slots` a context of one slot's fit divided by `n_slots`, so every
  term that does not scale with the context is counted once for all of them:
  - A recurrent layer's state and its snapshot. On Qwen3.5-0.8B, 2 x 20 201 472
    = 40 402 944 bytes (38.5 MiB) per extra slot.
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
  runner's `kv_committed_bytes` (the live `device_alloc_room` before the KV
  allocation less after): Qwen3-0.6B Q4_K_M under `INFR_VRAM_LIMIT` 2640 to 2740
  MiB, 335 872 bytes past the estimate at every limit (56 buffers, about 6.0 KB
  each); `vram_limit_tests` rooms, Qwen3-0.6B 323 584 to 335 872 (56 buffers)
  and Qwen3.5-0.8B 163 840 to 188 416 (48 buffers). The allocations themselves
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
  (15 x 272 buffers) would lose about 24 MB, under `POST_KV_DEVICE_RESERVE` (256
  MiB), which covers it here. Pricing it would mean measuring it somewhere other
  than the UMA budget (the probe's per-allocation overhead reads the process
  heap usage, which does not show it); decide once it is measured on the RX 7900
  XTX, where the budget is plain VRAM.
- **`kv_alloc_cost`'s measurement, where it was not made.** The backend measures
  it once at construction (`probe_kv_alloc_cost`): the median of three dedicated
  allocations of each of `KV_COST_PROBES` (4 bytes, 64 KiB, 64 KiB + 4, 2 MiB +
  4), read off the process heap usage, giving a step for buffers below
  `KV_LARGE_FROM` (2 MiB), one for buffers from it up, and the overhead the
  exact 64 KiB probe commits past its size (`kv_alloc_cost_from`). Read on the
  integrated GPU only: 4096 in both classes, no overhead; every dedicated
  allocation from 4 bytes to 100 MiB + 4 committed its size rounded up to 4096
  (a throwaway measurement, four allocations per size, and the test above at
  eight per size). Probed since on the RX 7900 XTX under the AMD Windows driver,
  where it over-prices each buffer (a first-use chunk, and a transient in a
  process that just dropped a backend; the fix is branch `nvidia/kv-probe`, its
  backlog item B-KV-PROBE-CHUNK); not probed on other drivers. A device without
  `VK_EXT_memory_budget`, or whose heap usage does not move, gets a guess: a 64
  KiB small step and a 2 MiB large one, no overhead. Blind spots: a driver that
  rounds only allocations larger than 2 MiB + 4 further (a probe a word past
  `DEDICATED_MIN` would see more, but on the integrated GPU the pages a probe
  frees stayed counted as in use by the live budget, about 80 MiB of reported
  room for that one, so it was dropped); a class whose step changes between
  probes; and the host-visible memory type the UMA spill and
  `INFR_KV_OVERFLOW`'s host KV allocate in. Its cost: about 0.1 ms in-process on
  the integrated GPU (a throwaway timing of an earlier, larger probe set, ten
  runs, median 115 us), and backend open (`infr tune show`, ten runs alternated
  with HEAD's build) 24.7 ms median against 23.8, inside a 20 to 26 ms spread,
  load average 1.2. Run at construction rather than on first use: run lazily,
  between two budget reads of one sizing decision, its freed pages moved
  Qwen3-0.6B at `INFR_VRAM_LIMIT=2640m` from an f16 cache of 13 060 tokens to a
  q8_0 cache of 16 510.
- **The allocation count.** Each KV buffer counts against
  `maxMemoryAllocationCount` (RADV reports 4 294 967 295 on both GPUs here;
  Vulkan guarantees only 4096, and a driver may report just that; none here
  does). Per slot, read in code (`kv_slot_allocs`): two per layer, plus three
  per V4 HCA layer and six per CSA layer, plus two per recurrent layer's
  snapshot. DeepSeek V4-Flash (43 layers: 2 ratio-0, 21 CSA, 20 HCA) is the
  largest in the codebase: 2 x 43 + 20 x 3 + 21 x 6 = 272.
  `infr serve --parallel N` has no upper bound and allocates every slot at
  startup (`ParallelSeam::init_slots` forks them). 15 x 272 = 4 080, so against
  a limit of 4096 a V4 serve has room for 15 slots at most, fewer once the
  weights' own allocations are counted (one per arena block, a block being at
  most `maxMemoryAllocationSize`). Qwen3-0.6B's run holds 64 device memory
  allocations in all with its 56 KV buffers, and Qwen3.5-0.8B 57 with 48 (the
  `vram_limit_tests` lines), so the rest of a run is a handful. `make_alloc`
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
  None of them implements `Backend::device_alloc_room` either, whose default is
  `None`: `reclamp_ctx_to_live_room` then returns the context at once, and the
  runner's post-load `refuse_unallocatable_kv` returns `Ok` without calling its
  fit closure (`kv_guarded_bytes` is `None` without a room). So through those
  wrappers only the `KV cache allocated` debug line uses the default cost; no
  budget decision does. Read in code. Metal keeps the default
  (`KvAllocCost::IDENTITY`); what a Metal shared buffer commits was not checked.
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
  `vram_limit_tests` models: activations peaked at 153 MB with a 128-row chunk
  and 1.12 GB with a 1024-row chunk, against reserves of 0.38 to 2.77 GB.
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
  `vram_limit_tests` limit built on the first reading left the next test
  gigabytes of extra room (the 2026-11-24 flake in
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
  (`vram_limit = None`, `held = false`) every 2 ms (up to 100 ms; 0 sleeps on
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
- **Not verified:** Windows drivers, Metal (no `device_alloc_room`, unchanged),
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
  `Backend::device_alloc_room`, so they keep the estimate-only path unchanged
  (B8).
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

### B15 — `attn_decode` crosses over and LOSES on gemma above d16384

**Tag:** measured 2026-08-02 · **Blocked on:** a decision — gate the
specialization, or accept 1.5% at deep context on gemma

`attn_decode` (B7 slices 3a/3b) is bit-identical to `attn_partial` and leaner on
paper (96 VGPRs / 3072 B LDS against 120 / 5120), and it wins at every depth
measured before this one. On **gemma-3-12b at d32768 it loses 1.5%** (tg128 70.8
/ 70.8 / 70.6 / 70.6 ON against 71.9 / 71.9 / 71.7 / 71.7 OFF).

**Where the time goes.** At d32768 the specialized family costs 128 × 335.7 µs +
640 × 18.1 µs = **54.6 ms** across the same 768 pass-1 dispatches that
`attn_partial_bda` serves in **51.0 ms** — 7.1% slower on attention, which lands
as +1.4% on the device total (229.8 vs 226.6 ms) and shows up as the 1.5%
throughput loss. `attn_combine` is untouched (9.3 ms both legs), so the whole
difference is pass 1.

**The global (non-SWA) layers are the regressor, and the argument needs no
modelling.** Because the SWA kernel is flat in depth, the d8192 → d32768 DELTA
belongs entirely to the 128 global dispatches: ON `attn_decode_hd256` goes 79.2
→ 335.7 µs (**+256.5**), OFF `attn_partial_bda`'s total goes 22.3 → 51.0 ms
(**+224.4 µs** per global dispatch). The specialized kernel scales **14% worse
with depth**. Taking the SWA cost as equal in both legs (18.4 / 18.4 / 18.5 /
18.1 µs, measured on the ON leg) the implied per-dispatch global cost is:

| depth | `attn_decode_hd256` | implied `attn_partial_bda` global | ratio |
| ----- | ------------------- | --------------------------------- | ----- |
| 4096  | 40.1                | ~43                               | 1.08× |
| 8192  | 79.2                | ~82                               | 1.04× |
| 16384 | 153.4               | ~163                              | 1.06× |
| 32768 | 335.7               | ~308                              | 0.92× |

**Crossover is between d16384 and d32768**, and end-to-end tg128 agrees: 1.008×
at d16384, 0.985× at d32768.

**Why gemma and not qwen35, at the same head dim and the same depth.** Both are
`nh=16 hd=256`, so both grids move the same 537 MB per layer-token — but gemma
has `nkv=8` where qwen35 has `nkv=4`, so gemma's UNIQUE KV footprint is 268 MB
against 134 MB and it gets half the re-read reuse out of the 96 MB Infinity
Cache. Achieved rate at d32768: qwen35 537 MB / 152.9 µs = **3.5 TB/s**
(cache-served, and the specialization wins 1.09× there); gemma 537 MB / 335.7 µs
= **1.6 TB/s**, far closer to DRAM. HYPOTHESIS, consistent with all the data but
NOT directly instrumented (no counter was read): the leaner kernel's extra
occupancy — 16 waves/SIMD against 12 — helps while the kernel is
occupancy/latency-limited and hurts once it is streaming-bound, because more
concurrent streams cost locality. Reading RGP/`RADV` memory counters on the two
builds at d32768 would settle it.

**The options.** (a) Leave it: 1.5% on one model at one depth, against 4–7% on
Qwen3-30B-A3B and 1.09× on the qwen35 kernel. (b) Gate `attn_decode` on
something that predicts the regime — the crossover tracks `kv_len * nkv * hd`
against cache size, not depth alone, so a depth threshold would be wrong on
qwen35, which is still gaining at d32768. (c) Chase the occupancy hypothesis and
fix the kernel rather than gate it. Nothing here is urgent; it is recorded so
the next profile does not rediscover it as a mystery.

**Related, not the same thing:** `docs/perf/results.md` used to say "the
decode-at-depth cells are now stale by 4–8%". The 2026-08-03 re-sweep settled
that: the `tg64@d4096` column moved **+0.021× averaged over all 35 rows**, with
the gain concentrated on Qwen and MoE rows (Qwen3-30B-A3B 0.91× → 0.96×,
Qwen3-14B Q4_K_M 0.94× → 1.00×) and nothing measurable on gemma (Gemma-3-12B
1.13× → 1.14×). The doc now says that instead of extrapolating. The d32768
regression this entry is about is beyond the table's depth and unaffected.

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

### B30 — the GGUF weight mmap trusts the file, and cannot enforce it

**Tag:** PR#90 · **Blocked on:** nothing outstanding; detection SHIPPED, the
preventing half is deliberately not attempted

`Gguf::open` maps the model file and hands out `&[u8]` slices into it for the
mapping's whole life. Nothing stops another process writing or truncating that
file: a write mutates memory Rust believes is frozen, and a truncation turns a
resident page into `SIGBUS` on next touch. That invariant is stated on `open`
and remains **UNENFORCED** — `infr_gguf::watch::WeightWatch` notices the breach,
it does not prevent it. Statting the HELD DESCRIPTOR rather than the path is the
load-bearing choice and `a_rename_into_place_is_not_a_change` pins it:
`infr pull` renames into place, which leaves a live mapping on the old inode
perfectly intact, so a path-stat would cry wolf on the one file-replacing
operation infr itself performs.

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
- **The Windows side of the shared descriptors has only run in CI.** Every
  reader handle is `infr_plat::fileio::reopen_for_reads` of the mapped
  descriptor (`ReOpenFile` on Windows, a file object of its own per handle).
  Compiled here for `x86_64-pc-windows-msvc`; whether a rename over a mapped or
  open file is refused or allowed there, and whether NTFS shows another handle a
  writer's mtime change before that writer closes its handle, are both unknown
  until the CI Windows job runs the tests (which accept either rename outcome).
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

### B35 — tiered weight paging: phase 4 unbuilt, phase 5 one lever in

**Tag:** design slice 2026-08-04 · **Blocked on:** phase 4 needs Apple hardware
this host does not have

`docs/internals/disk-streaming.md` carries the design and the per-phase
verification. **Phases 0-3 have LANDED** (baseline measured, core
`blockio`/`hostpager`/pins, CPU backend on the DRAM tier, and the Vulkan third
tier under BOTH dense streaming and the paged MoE cache — numbers in
`docs/perf/results.md`), and the tier now **beats mmap on both backends**: CPU
2.06x at a 1.5 GB cap, Vulkan 2.17x on decode at an 8 GB cap with a 7 GB arena
(1.41x with a 3 GB one). What is left:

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
- **Prefetch is deprioritized, and that reversal is the useful part.** It is
  still unbuilt on every backend (`HostPager::pin` reads synchronously, and on
  Vulkan under the dense/MoE session mutex). It was recorded here as "the
  leading suspect" for the GPU tier being slow. It was not: the run is I/O-bound
  by orders of magnitude — roughly 12.5 GB read per token against tens of
  milliseconds of GPU compute — so hiding a read behind compute has nearly
  nothing to hide it behind. The read was too SLOW, not too LATE, and the
  concurrent reader is what fixed it. Prefetch only becomes interesting once the
  arena is big enough that the tier stops being I/O-bound. Do not build it
  before then.
- **The reader's concurrency, by platform.** `FileBlockIo` splits a block across
  `IO_FANOUT` concurrent positioned reads, measured 1.2-1.5 → 2.2 GB/s on Linux
  on the Samsung 980. On Windows a handle opened for synchronous I/O runs its
  requests one at a time, so since 2026-11-16 every shard is opened `IO_FANOUT`
  times and reads take the handles in turn: with random 2.75 MB reads of the 98
  GB V4 file, sixteen threads on one handle read 0.65 GB/s (one thread's speed)
  and four threads on a handle each 1.05 GB/s, eight or sixteen no more
  (standalone bench). Untested on macOS. A rotational disk is also untested and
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
- **The per-read file check (2026-11-25): what it costs and what it leaves.**
  `FileBlockIo::read_block` re-stats every shard a block touched, after the
  read, and fails it by name on a changed length or mtime. The small blocks that
  matter are experts: `Pageable::class` (`infr-cpu/src/paged.rs`) applies
  `MIN_PAGED_BYTES` to a whole expert bank and then cuts it per expert, so
  expert blocks of a few hundred KiB are normal. The measured costs are in
  `perf/playbook.md`. So at a realistic expert size the cost is about 1% of a
  page-cache hit and less against a read that goes to disk. A cheaper form (stat
  once per request or per forward pass) was not built; it would give up catching
  a change between two reads of the same request. Windows' `metadata()`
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
counters `INFR_PAGER_STATS` reports. Three items LANDED from it — the concurrent
reader, the admission doorkeeper, and auto-sizing — and only the last leaves a
residue worth tracking; what follows is that plus what was deliberately left.

- **Auto-sizing LANDED on every platform; only Linux has been measured.**
  `infr_core::hostmem::available_bytes` sizes the arena from
  `infr_plat::mem::available`, which now has a Linux arm (`MemAvailable` floored
  by the tightest cgroup limit), a macOS arm (`host_statistics64`) and a Windows
  arm (`GlobalMemoryStatusEx`, clamped by a Job Object limit). The tier turns
  itself on whenever a model does not fit. Measured on Linux only: it picks 7.44
  GB under an 8 GB cap and reaches 0.38 t/s against the swept best of 0.39. The
  macOS and Windows arms are only checked for plausible figures (the
  `*_live_probe_is_plausible` tests, which pass on CI's macOS and Windows legs);
  neither has been benchmarked against a cap. **The rule changed on 2026-11-16**
  from leaving an eighth of available memory to leaving half (and, on the CPU,
  pricing the run's KV cache, unpaged weights, a 1 GiB activation reserve and
  the repack cache first): an eighth sized a 38.47 GB arena on the Windows box
  and starved it (§ B-DSV4-REAL). The Linux 7.44 GB / 0.38 t/s figure above was
  taken under the old rule and was not re-measured; under an 8 GB cap the new
  rule takes about half as much, for the Vulkan tiers too. The GPU-side trade
  between the two rules: recorded in `docs/internals/disk-streaming.md`, "4.1
  How the automatic budget is decided".
- **The unified-memory path's sizing is unverified.** An iGPU/APU streams
  `DISK → GPU-accessible RAM` with no host cache (`HostPager::stream_only`,
  selected by `DeviceCaps::unified_memory`). The MECHANISM is covered on a
  discrete GPU by `INFR_DRAM_BYPASS` — the dense leg in `dense_tier_parity`
  content-checks it and the MoE leg in
  `gpu_seam_paged_moe_host_tier_matches_resident` is token-identical. The
  selection and a streamed run on an iGPU: recorded in
  `docs/internals/disk-streaming.md`, "4.0 Unified memory has TWO tiers, not
  three". What is NOT covered is the sizing: nothing sizes `paging.cache` (which
  on such parts comes out of shared RAM) against HOST memory the way
  `paging.dram` is. Left: the feature (a host-memory term in the arena sizing).
  Metal has no pager until phase 4, so it inherits none of this yet.
- **Layer-major prefill LANDED; what is left is where it does not reach.**
  Recorded in `docs/internals/disk-streaming.md`, "Prefill order decides what a
  sweep costs". The residue:
  - **The remaining gap to the single-chunk arm is HOST cost, not I/O.** Same
    6.31 GB read as the single-chunk arm, but 779.9 t/s against its 1049.6:
    layer-major builds and compiles a graph per (layer, chunk) — 40 x 4 here —
    where the one-chunk arm builds one. `build` re-declares every weight handle
    for the whole model on each call and `alloc_scratch` re-allocates the whole
    Internal set per execute, so both scale with the dispatch count. A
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
    MoE expert paging, MTP, the qwen35/DeltaNet bespoke path, Metal and every
    other family on the CPU keep chunk-major: the gate is `Backend::dense_paged`
    (or `host_streams` with `seam::host_layer_major`), and the E2B arch is
    refused by `layer_major_prefill`'s `spannable` arm (its `per_layer_inp` is
    prologue-built and a later span cannot see it). That gate is load-bearing,
    not belt-and-braces: E2B DOES take the batched-prefill path, so while the
    only refusal was the `assert!` in `build`, a streamed E2B panicked on an
    ordinary `infr bench <e2b> --set paging.cache=200m`. Covered by
    `gpu_seam_streamed_e2b_stays_chunk_major`. A paged MoE prefill has the same
    `ceil(P/ubatch)` structure and was never swept; whether the expert cache's
    locality makes it the same win is unknown.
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
  (`infr-vulkan/src/adapter.rs`) holds `be_.dense_pager().lock()` across
  `DensePagerSession::stage`, which reaches `HostPager::fill` and blocks on I/O.
  Irrelevant to `bench` (one sequence), but under `infr serve --parallel N`
  every sequence serializes on every other sequence's disk reads. Related to the
  `--parallel` sizing gap recorded in B35 but a distinct problem: that one is
  about arena capacity, this one is about lock hold time.

### B48 — the segment-abort error paths are wired but never fired (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** a way to make these calls fail

Every `?` exit inside `execute_static`'s op loop that can drop a live recorder
now routes through `abort_segment`: both `lower_op` sites (since B45), plus
2026-10-27's `resolve` for the paged-MoE gate and the streamed `Linear` weight,
`execute_paged_moe`, and `stage_dense_linear`. `Recorder::finish_nowait` was
checked and needs nothing: it frees its own command buffer and pools on each of
its error exits.

Only the `lower_op` route has been observed. The B45 guard test
(`mla_oversized_dims_are_refused`) is clean under
`VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation` (re-run on the iGPU
2026-10-27), and printed `VUID-vkDestroyDevice-device-05137 … 2 leaked objects`
before its fix. The four newer sites fail only on a broken binding or a paging
I/O error, and no test produces either, so their cleanup is unverified.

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

### B50 — Metal cannot run a DeepSeek MoE layer (2026-08-10)

**Tag:** CR-2026-08-09 deepseek · **Blocked on:** nothing; it is a missing
kernel feature, not a bug, and no one has asked for DeepSeek on Metal

`infr-metal`'s `Op::MoeFfn` arm implements softmax gating + top-k renorm +
output-weighting and asserts on anything else. V2-Lite ships
`norm_topk_prob = false` and V3 is sigmoid-gated, so both already fail that
assert — DeepSeek MoE layers are CPU + Vulkan only. MLA attention itself IS
implemented on Metal and is unaffected.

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

`hub.pull_jobs` and `pull::fetch_all` are covered by six tests against a local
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

**Tag:** B-DECISIONS-2026-11-25 item 1 · **Blocked on:** nothing; findings and
gaps

**Stale single-connection figure.** `HubCfg::pull_jobs`'s doc
(`crates/infr-core/src/config/mod.rs`) and `docs/config.md`, `[hub]`, quote one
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
`tests/synthetic_deepseek2.rs` also assert the two backends' argmax is equal, so
the cosine there is a report, not the gate. What still gates on it, all in
`crates/infr-llama/tests/cpu_backend.rs`:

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
`attention` and `linear_bf16` now go through `dispatch_wide`, and their shaders
rebuild the flat index from the 2-D grid; a grid at or below the limit is
dispatched exactly as before. A default prefill already takes the split on every
device (`quant_q8` at 512 rows and a 4096-wide layer is 65,536 groups).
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

**Slice A (ratio 0) is DONE and generates** — see `docs/models/deepseek-v4.md` §
"The ratio-0 layer emit". What is left:

**Slice B — ratios 4 and 128.** Both compressed tiers are DONE on the CPU (plan
09 S5 to S7, 2026-11-16): the compressor emit (`seam/dsv4_emit/`), the CSA
tier's lightning indexer, the persistent caches and rings
(`seam::dsv4_comp_bufs`, `SeamKv::cbufs`), the `wpush` handles and the no-rewind
predicate (`Config::has_unrewindable_state`), matched to llama.cpp's logits on
the synthetic all-HCA, all-CSA and every-tier files
(`docs/models/deepseek-v4.md` § "The compressed tiers in the emit" and its
"Buffers and rewind" section, and `docs/models/deepseek-v4-oracle.md` § "Slice
S7: what the oracle found, and what breaking it showed" for the numbers and the
breaks). What is left:

- **The shipped V4-Flash file's numbers.** It runs on the CPU since 2026-11-16
  and generated coherent text for two prompts (§ B-DSV4-REAL), but no oracle has
  checked a number it computes: llama.cpp cannot load it on this machine. Its
  geometry (43 layers: 2 ratio-0, 21 CSA, 20 HCA; head 512 with a 64-dim rope;
  indexer 64 heads × 128, `top_k` 512; window 128) is read off the first shard's
  metadata. The comparison is plan 09 S8.
- **The LID cache's width under the KV formats.** The compressed caches take the
  raw cache's format (`check_attention` demands one dtype across segments).
  `kv_row_align_ok` holds every compressed row to the 32-element blocks, and
  TurboQuant's 128-element groups are now held to every compressed row too
  (`kv_turbo_align_ok`). No quantized KV format has been run on a V4 file (§
  below on the rotation).
- **GPU backends.** A compressed layer on Vulkan or Metal is refused by name
  (`gpu_synthetic_deepseek4_refuses_a_compressed_layer_on_vulkan`). Nothing in
  the HCA graph has been run on a GPU: `Op::GatherRows`, `Op::CompressPool`,
  `Op::EmbedGather` over an f32 APE table, the ring persisted by `Op::Copy` into
  an f32 Input, and the two-segment attention all exist on Vulkan, but no
  GPU-vs-CPU test of the whole tier exists (plan 09 S9).
- **Batched prefill is the CPU's only.** Since 2026-11-16 the CPU prefills a V4
  prompt in chunks (`dsv4_emit::batched_prefill_ok`;
  `docs/models/deepseek-v4-prefill.md`, "Batched prefill"), bit-identical to one
  position per graph on every synthetic layout. A GPU backend still prefills one
  position per graph: the compressed tiers are refused there anyway, and a
  multi-row ratio-0 V4 graph (the hyper-connection ops, `Op::GatherI32`, the
  sinks attention at `rows > 1`) has never run on Vulkan. Lifting it there is
  part of plan 09 S9, with a GPU-vs-CPU test of the chunked graph.
- **Chunked and one-position prefill differ on int8-path expert banks.** The
  CPU's `Op::MoeFfn` sets `int8_ok = rows >= 2 && !reference`, so a chunk feeds
  Q4_K, Q5_K, Q6_K and Q8_0 expert banks int8-quantized activations
  (`expert_acts_kind`) where a one-row graph (one position per graph, and every
  decode step) feeds them f32; the difference reaches the routers, the indexer's
  selections at near-ties and the logits. Measured on the synthetic file with
  Q8_0 banks
  (`quantized_banks_chunked_prefill_is_close_and_reference_is_exact`): 1.71e-4
  at the prompt's end, 2.37e-4 at the first decoded position, 87 of 594
  selections flipped; bit-identical in reference mode. Every MoE model's CPU
  batched prefill makes this trade; it is recorded, not a defect. The shipped
  V4-Flash file's routed banks are all Q2_K (read from its tensor-info header),
  which stays on f32 activations at any row count, so it does not reach that
  file's experts; the synthetic file in the shipped dtypes is bit-identical
  chunked and one position per graph
  (`shipped_dtypes_chunked_prefill_equals_one_position_per_graph`). Not checked
  on the real file itself: a long prompt there at `INFR_UBATCH=1` against the
  default (§ B-DSV4-REAL: a 5-token prompt alone takes 16 s).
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
- **The reset does not zero the compressed caches**, where llama.cpp's
  `clear_compressed` does. Every row a graph reads was written since the last
  reset by the one contiguous sequence the session holds (an extending turn
  reads the rows earlier turns wrote; every other turn resets), a compressed row
  is read only once committed, and zeroing a CSA cache costs a context-sized
  upload per new prompt (`runner::zero_unrewindable_state` has the argument).
  Decided, not an oversight; revisit if a path ever reads a compressed row past
  a row's own `(pos+1)/ratio`, or resumes a session without that reset.

**What slice A left unverified, in its own right:**

- **`batch > 1` runs on the CPU only** (see "Batched prefill is the CPU's only"
  above). The fixture's f32 expert banks fail `moe_batched_ok`, which the V4
  gate does not consult on the CPU, whose `Op::MoeFfn` takes any dtype at any
  row count.
- **A partial layer span carries the widened stream since 2026-11-17**
  (`DecodeHandles::hc_resid`, `docs/models/deepseek-v4-prefill.md` §
  "Layer-major prefill on the CPU"), so layer-major prefill serves V4 on the
  CPU. Not run on any GPU backend: V4's batched prefill is the CPU's only.
- **Metal has never been executed** (no Apple hardware). The V4 emit is
  backend-generic, so Metal will take it as soon as its own gaps close — but its
  DEVICE MoE path asserts `MoeGating::Softmax` and V4's gating is mandatory
  `SqrtSoftplus` (§ B-DSV4-HASH), so a V4 MoE layer aborts there first.
- **A real V4 GGUF has been opened (2026-08-12):** recorded in
  `docs/models/deepseek-v4.md`, "The shipped V4-Flash file's tensor shapes".
  What is still NOT verified against a real file: any NUMBER the graph computes
  (see "The shipped V4-Flash file's numbers" above).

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
  `crates/infr-metal/tests/parity.rs`, whose indexer case is ratio 1.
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
  `linear_f16_noext`, plus a `w_off % 2 == 0` obligation on the two that read
  the weight as packed u32 words. Nothing produces an f16 `w_off` today.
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
  `adapter::tests::hyper_mix_bound_matches_host` fails if `hyper_mix.comp`'s
  `HC_MAX` drifts from the Rust constant; the MSL copy in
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
  (and the synthetic-model test in the style of `tests/synthetic_deepseek2.rs`)
  rather than adding a second set. Recorded when phase 04 of the plans (the
  MLA + indexer families, last present at `90540239`) was folded into
  `docs/plan/00-index.md`'s candidates list.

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

- **`Op::GatherI32` is REFUSED on Metal**, by name, in `run_op`. Implementing it
  alone would move the failure one op later without making anything work: the
  Metal DEVICE `Op::MoeFfn` path asserts `MoeGating::Softmax` and V4's gating is
  mandatory `SqrtSoftplus`, so a V4 MoE layer cannot run there either way (the
  same blocker this entry has recorded since 2026-08-10). Whoever lifts the
  sqrt-softplus assert owns the gather too — it is one small MSL kernel, or a
  host arm beside `Op::MoeFfn`'s existing host fallback, which already
  implements `expert_ids`.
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
- **The table is read as ONE bound storage buffer**, not through the
  resident-BDA arena. Fine at `n_expert_used * n_vocab` dwords (3.1 MB on the
  shipped file, 8 MB at a 256k vocab and `n_used = 8`), and `Recorder::vkb`
  asserts the range against the device's real `maxStorageBufferRange` — but a
  future table that tripped that assert would need a `-DSTREAMED` twin, which
  does not exist.
- **The host-gather alternative was reconsidered and declined again.** The token
  ids ARE host-known on every V4 path today (V4 takes neither the record-once
  tape nor the chained decode, so every step goes through the per-token loop
  where the host has just fed `cur[pos]`), so a host gather would have worked
  with no new kernel. Declined because it needs one extra graph Input and one
  extra per-step upload PER HASH LAYER, a host dequant of every table, and
  because it would have to be undone the moment V4 gets a GPU-resident decode —
  where the sampled id never reaches the host. The device gather costs one small
  shader and reuses the ids Input that already exists.
- **`batch > 1` runs on the CPU only.** The CPU's batched V4 prefill gathers
  each row's experts by its own token id, from the chunk's ids (`PfChunk::ids`
  when the embedding is gathered on the host, the chunk's input when it is
  gathered in the graph); `seam/dsv4_emit/tests/prefill.rs` holds both to one
  position per graph. On Vulkan V4 still prefills one position per graph (§
  B-DSV4-WIRING), so `gather_i32.comp` has run at `rows > 1` only in the
  op-level parity test.

- **The Vulkan PAGED MoE path refuses both features.** `execute_paged_moe`
  returns an error for `expert_ids` and for a clamp with
  Sigmoid/`weight_before`. The pager exists for an expert bank too large for
  VRAM (Llama-4-Scout); a V4 hash layer is not that model, and a second untested
  hash path there would have had no caller. If a V4 checkpoint ever needs the
  pager this is the gap.
- **Metal's DEVICE MoE path is only reachable for softmax gating.** Its arm
  asserts `MoeGating::Softmax`, and V4's gating is mandatory `SqrtSoftplus`, so
  a real V4 MoE layer on Metal would abort at that assert even with the gather
  in hand. Hash routing and the clamp are implemented there anyway (`moe_topk`'s
  `hash` flag, `gatedact_f32`'s `do_clamp`/`limit`) and
  `moe_ffn_hash_routing_parity` covers the softmax shape; the sqrt-softplus
  refusal is the real blocker for V4 on Metal and is untouched. Lifting it is
  what makes the refused `Op::GatherI32` above worth writing.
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
  expert once (§ B-CPU-EXPERT-PAGING has the runs and what is left); a
  1443-token prompt in two default chunks prefilled in 195 to 207 s.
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
  the banks stay mapped, as any unseatable class does. Pinning per bank, or per
  group of buckets, would lower the floor; not built, and no budget that small
  was tried on a real MoE file.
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
  CPU" the runs. On the real file a 1443-token prompt in two default chunks
  (1024 + 418) read 23 292 expert blocks (64.1 GB), each exactly once by the
  pager trace, and prefilled in 206.83 and 195.16 s; chunk-major had spent 209.5
  s on its first chunk alone when the run guard stopped it at 235 s. Left:
  - **Small chunks stay chunk-major, by measurement only.** In 32-row chunks a
    69-token prompt was slower layer-major (98.96 and 114.89 s against 91.59 s),
    so the default needs chunks of `seam::HOST_LAYER_MAJOR_MIN_ROWS` (256);
    nothing between 32 and 1024 rows was run, so the threshold is a choice
    between two points. The likely cause is that a small chunk's sweep (about 20
    GB) stays in the OS file cache, so chunk-major's re-reads are copies; that
    was inferred from timings, not measured per read (the re-read counters
    `HostPagerStats::rereads` now exist; no chunk-major run printed them).
    Unbuffered reads (B-DSV4-REAL) would remove the confound and the double
    caching both, and might let the order pay at any height.
  - **The chunk-major arm of the decisive comparison did not finish**: the run
    guard stopped it at 11.5 GB available (the box's buffered reads grow the
    system cache; another session held memory too). Its total is an estimate
    from the rate of its last 11 layers (about 310 s).
  - **Non-wait time of the 32-row runs** (16.0 s layer-major against 8.8 s) is
    unexplained: the synthetic bench shows no per-span cost (229.3 against 230.8
    ms for 16 graphs against 80), so it was not the span graphs.
  - **The decode warm start keeps only the last row's experts and the most
    routed of the last chunk** (`paged::done_keep`, 8 a bank): the first
    decode-loop pass hit 470 of 774 expert pins after a 1443-token prompt (729
    misses of 774 without it). The share now comes from the pool's room
    (`PagedWeights::done_keep_share`). Counting routed rows over all of a
    layer's chunks, not just its last, was not tried.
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
  - **An arena with no slots cannot stream** (`PagedWeights::streams` asks for
    slots): unreachable on the CPU, whose pools always have at least one
    (`HostPager::new` refuses none), kept as a guard.
  - **The pool still needs one layer's every expert** (768 slots, 2.1 GB on
    V4-Flash): layer-major reads each expert once only while a layer's union
    fits beside what is pinned, which the floor guarantees.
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
(`crates/infr-llama/tests/synthetic_deepseek2.rs`; read: it asserts the `comb`
perturbation is exactly inert there), but it checks no layer against a
definition, and no compressed-layer `hc_mult = 1` fixture exists. llama.cpp's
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
  `<｜end▁of▁sentence｜>` (`crates/infr-llama/src/util.rs`), and `add_chat_eos`
  (`crates/infr-llama/src/util.rs`) now appends the GGUF's `eot` / `eom` ids and
  the `EOG_TOKEN_TEXTS` entries the vocabulary types as control tokens
  (`eog_ids`). What is still unchecked is whether the chat template of a
  DeepSeek GGUF (V2-Lite, V3, V4) ends turns on a token that none of those
  sources names. Settled by: reading `tokenizer.chat_template` and the eos/eot
  keys of each DeepSeek GGUF in the HF cache against `eog_ids`' output. Not run.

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

The capability-first design now has exactly one vendor-keyed exception, landed
as `caps::coopmat_trust` + `caps::device_architecture`
(`crates/infr-vulkan/src/caps.rs`), applied in `VulkanBackend::new` as a FILTER
over the enumerated coopmat shape list. Both rules are transcriptions of
llama.cpp's `ggml_vk_khr_cooperative_matrix_support` / `get_device_architecture`
(read at pin 030ebb5): AMD proprietary + AMDVLK are believed only on RDNA3+, and
Intel pre-Xe2 loses the 16x16x16 tier while keeping the 8x8x16 tile that already
sits behind `gemm.cm8=true`.

**What is actually verified:** only the RADV/RDNA3 arm, on this box — the banner
now prints `AmdRdna3/MESA_RADV` and every coopmat tier stayed live
(`f16cm:y i8cm:y`), i.e. the filter is a no-op here. Everything else is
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

- That `probe_device_facts` actually fills `wavefronts_per_simd` /
  `warps_per_sm` / the packed-dot bits on that driver. A silently-zero field
  misfiles the device as `DeviceArch::Other`, which on an AMD proprietary driver
  means coopmat REFUSED (fail-safe) but on Intel means the 16x16x16 tier refused
  too.
- Whether the Intel `Tile8Only` verdict is the right shape for `infr` at all. It
  was chosen so the `_cm8` `native_gemm_warp` builds stay reachable on Alchemist
  (they are the only kernels at that shape, and the only reason the opt-in
  exists); the alternative — refusing Intel pre-Xe2 coopmat outright, as
  upstream does — would make those builds dead code on every Intel part.
- That an `AMD_PROPRIETARY` refusal is survivable: it drops the device to the
  non-coopmat ladder, which is a large prefill regression, not a failure. There
  is no force-on knob to override the deny-list; adding one is the obvious
  escape hatch if a real device is misjudged.

**Considered and declined:** generalizing the known-answer validation (option 3
of the retired B-HWDET-DRIVERID entry) to the f16/bf16/f8 coopmat tiers. The
int8 one was built because that kernel reads accumulator elements at an
implementation-defined mapping; every other coopmat kernel here moves data in
and out of fragments only through `coopMatLoad`/`coopMatStore` with an explicit
layout enum, so there is no per-element assumption to falsify — a known-answer
GEMM there would test the driver's arithmetic, not infr's assumption, and would
cost init latency on every run.

### B-HWDET-LIMITS — compute limits: what the workgroup-size guard does not cover (2026-08-11)

**Tag:** vulkan · detection · **Blocked on:** a perf measurement, and hardware
with limits below desktop drivers'

Read from the device and enforced now: `maxPushConstantsSize` and the compute
workgroup limits (`caps::KernelLimits`, checked per kernel by
`caps::check_kernel_workgroup` in `ops::try_make_compute_kernel` and in
`matmul_f32`, against the `LocalSize` `spirv::local_size` reads out of the
module), and `maxStorageBufferRange` (`Recorder::vkb`'s release assert). A
kernel the device cannot hold is refused by name, and the kernel cache releases
its lock before that panic, so later requests still build. `Recorder::rmsnorm`
asks the same predicate (`KernelLimits::admits`) before choosing the 1024-wide
`rmsnorm_wide`, so a smaller device decodes on the 256-thread `rmsnorm`. All of
this is tested through test-only overrides (see B144), not on a device that
actually has such limits. What is left:

- **The spec's subgroup-size rule (the VUID ending `-02756`): a pipeline built
  with a pinned `requiredSubgroupSize` may have at most
  `requiredSubgroupSize × maxComputeWorkgroupSubgroups` invocations.** Not
  checked; `maxComputeWorkgroupSubgroups`
  (`VkPhysicalDeviceSubgroupSizeControlProperties`) is not queried. Every kernel
  builds and the `infr-vulkan` suite passes on the RX 7900 XTX and the Raphael
  iGPU (run); whether either is near the limit was not checked, and a device
  with a smaller one would build an invalid pipeline. A `caps::KernelLimits`
  field plus a term in `check_workgroup_size`, testable through
  `TEST_KERNEL_LIMITS`.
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
  subgroup range of [32, 64]. `ops::tests::subgroup_kernels_are_wave64_safe`
  checks every built module statically.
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
- **Not checked:** `requiredSubgroupSizeStages` containing COMPUTE, for the 64
  pin and for the existing 32 pin alike. Both drivers here report it.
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
- **Possible later optimization:** the fork's wave64-native decode GEMV
  (`a1f58563b` and follow-ups) uses all 64 lanes instead of two halves. A
  32-wide workgroup on this path leaves half of each wave idle.

### B-HWDET-NO-ARCH-BUCKET — values can now be tuned per architecture; a per-kernel subgroup width still cannot (2026-11-17)

**Tag:** vulkan · detection · tuning · **Blocked on:** plan 10's S3/S6 for
per-kernel pins; measurements for everything else

The architecture bucket (`caps::DeviceArch`, see B-HWDET-VENDOR-RULES) now has a
second consumer: the tuning table (`crates/infr-vulkan/src/tuning/`, plan 10
S1). A row can match `vendor`, `arch`, `driver`, `integrated`, the subgroup
range, a compute-unit range or PCI ids, and set any HOST or VARIANT parameter
for that class — split counts, size bands, rows per workgroup, which build runs.
`infr tune list` names every parameter; `infr tune show` prints which value a
device runs with and why. What a bucket was meant to buy is therefore
representable for those values. Still absent:

- **A per-kernel subgroup width.** The only pin parameter is `device.sg_pref`
  (one width for the curated decode family); every other subgroup kernel pins
  32, `MLA_SG_WIDTH` (reported as `mla.sg_width`, fixed) or the driver's choice.
  A per-kernel pin needs the spec-constant mechanism (plan 10 S3) and is the
  per-architecture table upstream has (`gpu_pipeline_configs`). Still not
  justified by a measurement here.
- **One threshold not yet migrated:** `adapter::MMV_MIN_ELEMS` (48 Mi weight
  elements, the size gate of the m>=3 small-m prefill mrow path, below which the
  int8 GEMV's extra `quant_q8` dispatch costs more than the kernel saves), still
  a constant with no tuning parameter. It becomes one when a measurement on some
  device wants a different value. The other thresholds this entry listed are
  parameters now (`7e755dd1`): `mmv_mw.min_elems`, `gemm_warp.wide_min_grid`,
  `gemm_warp.bm32_max_m` / `bm16_max_m` (the dense small-tile bands),
  `gemm.dp4a_kq_min_rows` and `split_k.max_splits`.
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
probed by `probe_coopmat2` in `lib.rs` and reported as `cm2:` in the device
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
`mla_sg_bias`, `mla_sg_ff_bias`), selected by `gemm::mla_sg_tier` and dispatched
through `kernel_sg(.., MLA_SG_WIDTH)`. Two structural changes to the key loop,
nothing else — same dispatch shape, same bindings, same push constants:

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

**The checkout is no longer at the pin `030ebb5`.**
`~/Projects/mxaddict/llama.cpp` is now at `b10688-1-g57291f2`
(`57291f2644af8c9df0dd8d44395881c5bdcf0ecd`), 331 commits past `030ebb5`. Those
commits were NOT re-diffed against `docs/models/deepseek.md`; re-read at
`57291f2` (read, not diffed) were only `deepseek4.cpp`'s `load_arch_tensors`
shapes — which still size V4 tensors with `n_embd_head_k()`, layer 0's and so
the sliding-window head width (see `wshape::expected_weight_shape`) — and the
hyper-connection stream seed in its graph prologue (`ggml_repeat_4d` of the
token embedding across the `hc_mult` streams, which is what infr does). The
record of the earlier pull is in `docs/models/deepseek.md`, "The 2026-08-11
reference pull, itemised".

### W2 — GGUF tensor lookup is O(n) per call (CR-N2, perf half)

Re-read 2026-11-12 and declined as it stands: each lookup scans the tensor
names, so a load costs about n² name comparisons — around 10⁶ at n ≈ 10³,
milliseconds against seconds of load. Four more `tensors().iter().find` scans in
infr-llama mean indexing `resolve` alone would not remove the cost. Worth doing
only after measuring total name-lookup time on a model with about 2000 tensors.

### B62 — what the overflow spill still leaves open (2026-11-25)

**Tag:** vram · kv · **Blocked on:** nothing

The spill itself ships: under `kv.overflow` an explicit window no cache format
fits beside the weights, and the auto-sized minimum when nothing fits, open and
run with the part of the cache that does not fit in system RAM. One rule says
how much of a cache goes to device memory (`seam::kv_spill_split` over
`infr_vulkan::kv_vram_bytes`, the rule the allocation applies buffer by buffer,
`kv_stays_in_vram`), one figure says what it leaves free
(`seam::kv_spill_reserve`), and the fit before the load, dense placement's spill
rung, the re-clamp and the backend (`Backend::set_kv_spill_reserve`) all read
them. GPU tests in `vram_limit_tests` (`overflow_*`,
`spilled_kv_gives_the_logits_of_a_resident_one`). Left:

- **A decision the orchestrator made, open to the owner's veto, not measured.**
  Under `kv.overflow`, when no cache format fits beside the weights but the
  weights fit without it, placement keeps the weights resident and spills the
  cache, where the decided order streams the weights first. Spilled rows are
  read over PCIe in proportion to the depth a generation reaches, while streamed
  weights are read again every token whatever the depth, and the fit before the
  load already spills such a window on the assumption of resident weights. No
  run compared the two; the comparison is the measurement to take. Streaming
  still comes first when the weights do not fit resident at all.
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
  `post_load_ctx`: no q8_0 rung, no refusal, and `kv.overflow` is not read
  before the load, so a slot opens at the minimum whether or not it fits. An
  explicit token count with N slots does go through the ladder
  (`fit_explicit_ctx` with `n_slots`), and under `kv.overflow` the forks spill
  past the one reserve the backend holds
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
- **The streamed spill's window is narrow.** Qwen3-1.7B Q4_K_M, ctx 40960, RX
  7900 XTX, 2026-11-25: 1800 MiB of room left the arenas short of their floor,
  1850 and 1900 streamed with the whole cache in system RAM, 1950 kept the
  weights resident. The test derives its room from the spill rung's own pricing
  (`spill_resident_room`) and skips, saying so, where no window exists. The
  reserve's layer-major term is priced at the whole window, which a short prompt
  never uses.
- **Forks after startup are not host-checked.** `ParallelSeam::init_slots`
  checks the forks it makes at boot (`refuse_unhostable_forks`); a fork
  `SlotPool::pick` makes on demand is not, and a host allocation it cannot get
  fails the fork, which `pick` already degrades to recycling a slot. The check
  also counts the diagnostic cap (`kv.overflow_vram_mb`) from the first fork,
  where the allocation counts what the first slot placed too.
- **The fork check over-counts a touched host tier.** After the warmup
  generation part of the weights' host tier is touched and visible to the host
  probe, and `host_tier_bytes` still counts all of it (doc of
  `PlacementPins::host_tier_bytes`). Conservative; traced in code, not run.
- **Spill before stream is unmeasured** (plan 13 S3's departure). Measure decode
  speed of a resident-weights session with a spilled cache against the same
  model streaming its weights with the cache resident, at shallow and deep
  context (for example Qwen3-1.7B at 512 and 32768 tokens of depth, at a room
  where both are possible), in a quiet window; if streaming wins at depth, the
  rung should choose by the window.
- **The spill at the minimum keeps the session's own format.** An auto-sized
  window below the minimum in both formats spills f16 (`clamp_rung` tries q8_0
  only for a whole fit), so more of it goes to system RAM than a q8_0 cache
  would send. Measured 2026-11-25, Qwen3-0.6B at 1188 MiB of room on the RX 7900
  XTX: 31 MB of the f16 minimum in VRAM, 86 MB in system RAM. Worth deciding
  together with S3's "more memory can give fewer tokens" (B-PRELOAD-CLAMP).
- **Multi-device sessions and MoE.** The multi-device wrappers (`tp`, `ep`,
  `pipeline`) do not forward `set_kv_spill_reserve`, nor `device_alloc_room`, so
  under `kv.overflow` their KV still fills each device to the guard. MoE
  placement prices the whole cache in VRAM (`moe_expert_budget`) and has no
  spill rung; the runner's reserve still applies to an MoE session's cache. Not
  run on either.
- **The refusal messages still suggest `INFR_KV_OVERFLOW=1` on a unified-memory
  device**, where it changes no context decision.
- **Not measured:** decode or prefill speed with a spilled cache (no hot path
  changed: the KV read seam was always by device address; a spilled run reads
  the spilled layers over PCIe), and the integrated GPU's behaviour under a real
  (not `INFR_VRAM_LIMIT`) memory shortage.

### B-AMDWIN-9060-LIB-TEST-FAILS — nine infr-vulkan GPU lib tests fail on the RX 9060 XT under AMD Windows, before heapr too (2026-12-15)

Found by windows-9060xt while checking plan 36 S5: on `Vulkan0` (RX 9060 XT, AMD
Windows 26.11.2, driverVersion 2.0.416),
`cargo nextest run -p infr-vulkan --release --lib --run-ignored only` fails nine
tests, and the same nine fail identically on `86854ce2` (S3) and `6a8aa363`
(before heapr). The Raphael iGPU under the same driver passes all 290. Not
diagnosed:

- Routing the card's rows change (the same shape as
  B-RDNA4-ROUTE-TESTS-IGNORE-DEVICE-ROWS):
  `a_planted_wrong_kv_tile_exceeds_the_bound`,
  `attn_flash_matches_its_emulation` and `measure_reduction_orders`
  (`attn_flash_own` and `attn_flash_warp` dispatch their bm32 builds);
  `float_gemm_coopmat_matches_its_emulation`, `measure_exl3_prefill_coopmat` and
  `exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`
  (`native_gemm_fma_f16`, since the RDNA4 AMD Windows row turns the float
  coopmat off).
- `attn_mrows_gqa_heads_are_bit_identical`: "the shared build moved a bit" (pacc
  18).
- `mmq_wide_matches_mmq_and_decomposition_across_all_20_builds`: one ulp
  (1103297385 against 1103297386).
- `tests::config_vram_limit_caps_the_budget_and_the_guard`: "the fit's ceiling
  under the limit: 1587402343".

### B-GPU-TEST-LIMITED-STALE-READING — a GPU pool test can derive its VRAM limit from a lagging budget reading (2026-12-16)

`pool::gpu_tests`' `limited_with` can derive its `INFR_VRAM_LIMIT` from a budget
reading that still lags an earlier test's frees on RADV. It happened once, in a
full `infr-vulkan --lib` run on the RX 9060 XT (linux-9060xt, on
`rdna4-linux/heapr-s4c`): the guard read 5703282688 B of room under a limit
meant for about 1 GiB, and `a_guard_refusal_drains_the_cache_and_then_succeeds`
failed at its first filler, on `maxStorageBufferRange`. That line predates S4c.
It did not reproduce in five later runs. Fix idea: settle the reading before
deriving the limit.

### B-NVIDIA-BAR-ROOM-OVERSTATED — on the MX550 a freed device-local block raises the guard's room about three times its size (2026-12-16)

**Tag:** vulkan · memory · nvidia

office-infr, diagnosing plan 36 S4b's MX550 spill regression: freeing one 4 MiB
empty device-local block moved heap 0's usage by -4 MiB and heap 2's (the 246
MiB `DEVICE_LOCAL | HOST_VISIBLE` BAR heap) usage by -4 MiB and budget by +4
MiB. The guard sums the device-local heaps, so its room rose by about 12 MiB.
The fix in `15b45dfe` makes the KV pricing and the placement read the same
figure after the release, so they agree, but both still read that sum, and
`device_alloc_room` overstates the room on this driver by the BAR heap's
movement. Not measured beyond that one case. To act on it: decide whether the
guard should count the BAR heap's budget at all on NVIDIA. The same small BAR
heap contention also caused the retired `pool::differential_tests` to fall back
on the second allocator, and linux-9060xt saw it end S4b's settle wait early on
the MX550 (harmless there).

### B-RDNA4-ROUTE-TESTS-IGNORE-DEVICE-ROWS — four infr-vulkan GPU tests fail on the RX 9060 XT under RADV because its rows turn their path off (2026-12-15, updated 2026-12-17)

Found by linux-9060xt while checking plan 36 S5 (`c269159f`); they fail the same
on the S2 build `97b4fcd5`, so they are not heapr's. Run with
`cargo nextest run -p infr-vulkan --release --locked --lib --run-ignored only --test-threads 1`
on `Vulkan0` (RADV GFX1200, Mesa 26.3.1):

- `adapter::tests::moe_decode_float_switch`: "switch off took no int8 GEMV at
  one of the decode sites".
- `kernel_precision::exl3::measure_exl3_prefill_coopmat` and
  `kernel_precision::float_gemm_coopmat_matches_its_emulation`: "dispatched
  `native_gemm_fma_f16`, expected `gemm_proj`".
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

- `adapter::tests::moe_decode_float_switch` pins `gemv.kq_warp=false`,
  `gemv.kq_fma=false`, and `mmv_mw.decode_int8` (`!off_everywhere`) via
  `moe_decode_float_switch_config` (unit-tested on `intel-rplu-igpu-anv`,
  `mx550-nvidia`, `rx9060xt-radv`, and `rx7900xtx-radv`). Passed on both Intel
  Xe1 ANV (`Vulkan0`) and NVIDIA MX550 (`Vulkan1`).
- `kernel_precision::linear_run_config` pins `gemm.float_coopmat=true` (and
  `gemm.coopmat_fresh_acc=false` when not set in the environment, before
  `op.tune` so `FRESH_ACC` still overrides it) whenever `!op.no_coopmat`,
  covering `float_gemm_coopmat_matches_its_emulation`,
  `exl3::measure_exl3_prefill_coopmat`, `measure_reduction_orders`, and
  `a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit`
  (unit-tested on `rx7900xtx-radv`, `rx9060xt-radv`, and `rx9060xt-amdwin`).
- `recorder::exl3_tests::tests::exl3_prefill_takes_the_fma_gemm_unless_coopmat_is_asked_for`
  pins `gemm.float_coopmat=true` across all three arms (unit-tested on the
  RDNA3/RDNA4 fixtures) and accepts the `_fa` twins (`gemm_proj_fa`,
  `native_gemm_warp_f16_sk_fa`) enabled by `radv-rdna4-coopmat-fresh-acc`.
- **Left to close:** run all four tests on RDNA3/RDNA4 (RX 7900 XTX RADV and RX
  9060 XT RADV/AMDWin) and delete this entry once green there.

### B-HEAPR-S5-UNRUN — plan 36 S5's mapped placements are unrun on AMD Windows (2026-12-15, updated 2026-12-16)

**Tag:** vulkan · memory · test · related: plan 36 S5

S5 moved `alloc_vram_mapped` (the unified-memory spill, the `kv.overflow` host
KV buffers and the system-placed staging ring) onto dedicated blocks of the
pool's heap (`Pool::allocate_in_type`). Its GPU checks passed on `mxaddict-pc`
under RADV (RX 7900 XTX `Vulkan0` and Raphael iGPU `Vulkan1`) and on
`office-infr` on `main` (`5800d299`, 2026-12-16) under Mesa `26.3.1-arch1.3` ANV
(Intel Xe1 `Vulkan0`) and NVIDIA `620.85.02` (MX550 `Vulkan1`): 22/22
`infr-vulkan` lib GPU tests (`pool::gpu_tests`,
`vram_breakdown_tally_follows_each_kind_of_allocation`, `uma_probe::tests`) and
28/28 `infr-llama` GPU tests (`vram_limit_tests`, `vram_fill_tests`) passed on
both `office-infr` devices. Left:

- Run the same checks on the AMD Windows driver: the `infr-vulkan` lib tests
  `pool::gpu_tests`, `vram_breakdown_tally_follows_each_kind_of_allocation` and
  `uma_probe::tests`, and `vram_limit_tests` and `vram_fill_tests` in
  `infr-llama`. Whether a run on Raphael took `make_buf_ex_once`'s UMA spill
  branch was not checked.
- `overflow_spills_the_minimum_when_nothing_fits` failed once on the XTX with S5
  ("1036 MiB of room: the backend placed 67108864 bytes in device memory, the
  split priced 33554432"), in the first of two full `vram_limit_tests` runs; it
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
- **Declined: keeping an existing blob instead of renaming over it.** The review
  suspected that committing a download over an already-cached blob would fail on
  Windows while another infr has that blob memory-mapped. std's `fs::rename`
  succeeds there (POSIX semantics, and std opens files with
  `FILE_SHARE_DELETE`); `MoveFileExW`, which `persist::commit_file` adopted on
  2026-11-12, does not ("Access is denied", run 2026-11-13). `commit_file` now
  falls back to std's rename plus a flush of the renamed file when `MoveFileExW`
  refuses, and `a_commit_replaces_a_mapped_file` holds the case on every OS.
- **Which `link_blob` arm runs on Windows.** Observed on this dev box: the
  snapshot entry `infr pull` made on 2026-09-23 is a symlink, so the
  `symlink_file` arm ran (Developer Mode grants the privilege). The hard-link
  fallback is what a machine without that privilege takes; neither is logged.
  `windows-smoke` cannot answer it for CI: it restores `~/.cache/huggingface`
  from the Actions cache, so on a hit `link_blob` never runs there. Left
  unlogged on purpose — `infr-plat` has no logging dependency, and both arms
  yield a working entry that `link.rs`'s tests read through.
- **No read-ahead hint at model load.** `infr-gguf`'s `WillNeed` advice is
  `cfg(unix)`; the Windows equivalent is `PrefetchVirtualMemory`. Not measured
  whether load time on Windows suffers for it.
- **`K=turbo2` is far from the CPU on both GPUs.** A throwaway diagnostic
  (2026-11-13) compared `prefill_logits_vulkan` with `prefill_logits_cpu` on
  prefixes of `kv_check_prompt` (40, 70 and 80 tokens): `K=turbo2` with an f16 V
  scored a logit cosine of 0.5 to 0.74 on both GPUs, against 0.94 to 0.99 for
  `V=turbo2` with an f16 K. That is the "K needs more precision than V" rule,
  and `K=turbo2` is not a configuration any test runs; recorded so the number is
  not rediscovered as a GPU bug. (The 7900 XTX failure of the old text-asserting
  Vulkan KV test, which this bullet used to describe, went with B141's numeric
  check: `gpu_seam_kv_formats_track_cpu` passes on both GPUs.)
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

A structural problem noticed, not addressed (out of scope for the session):
`crates/infr-vulkan/build.rs` (3,708 lines, most of it one shader build list)
and `crates/infr-vulkan/src/lib.rs` are monoliths, and `lib.rs` is still
growing. The build list would split naturally by kernel family into data files
or per-family modules; `lib.rs` along its existing sections (device creation,
probes, allocation).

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

The emulated reference rounds what each kernel declares but sums in the CPU's
order (`attn_emu.rs`, "Not reproduced"). Reproducing the GPU's orders would make
the emulation's f16 roundings land with the GPU's.

The evidence, the Xe1 float `ub32` prefill miss localised per op: recorded in
`docs/testing/gpu-tolerance.md`, "The Xe1 float `ub32` miss, localised per op".

Not checked: native `inversesqrt` in `qk_norm_rope` on its own; the split `ub32`
attention path (`attn_kv_bda`, `attn_partial_bda`, `attn_combine`) with the f64
recompute; and the XTX with coopmat off.

**Declined (owner, 2026-12-12):** pinning the GPU's order to the CPU's would
mean serializing its reductions, so the GPU's own order stays; and the bound is
not widened or refit from this row (the floor, not a wider bound, is the
answer).

**Superseded diagnosis branches, a decision for the user: delete?**
`office/s9-row-floor` (the parked two-order attempt),
`office/xe1-ub32-tap-probe` (the first tap probe) and `office/xe1-localize` (the
localization probe). The numbers they produced are recorded in
`docs/testing/gpu-tolerance.md`, "The Xe1 float `ub32` miss, localised per op",
but deleting `office/xe1-localize` drops the probe code in `62183715` and
`efce0b74`, which that section cites.

Start with the f32 float GEMV family (`native_gemv`: `native_q4k`, `native_q6k`,
`native_q5_0`, `native_q8_0`, declared `F32_LINEAR`), which gemma3-1b's float
prefill runs. Nothing models it today: it has no precision case and no `Order`
class (`precision_table.rs`, `pending!("S5d", …)`), and the `Order` models that
exist are private, test-only floor models in `infr-vulkan`'s `kernel_precision`,
which the CPU emulation (`infr-cpu`) cannot call. The work is: model its order
(64 lanes, each taking the 32-element sub-blocks strided by 64 into one
accumulator, each sub-block's 32 terms summed in order before it is added, then
a fixed 64-lane shared-memory halving tree), measure it bit for bit on each
driver the way `measure_reduction_orders` does, and move the model where the
emulation can use it. The tree is fixed by the source; only the inner loop's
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

The gemma3 `-xe1` and `-mx550` known-defect entries (and the qwen35 `kq_warp`
decode entries on `intel/qwen35-kq-warp-entries`, not yet on `main`) describe
tuning rows that match only the MX550's device id and an integrated Xe1. Their
`DeviceScope` can name only an architecture bucket and a driver
(`NvidiaPreTuring`, Xe1 under ANV), which is wider. A device in the same bucket
without the row (a GTX 1650, say) does not mix, so those entries would report
STALE there and fail `forced::settle`. No machine we run is in that gap.

The work: give `DeviceScope::Targeted` a device-id and an integrated/discrete
field, matched from `RunEnv`, and narrow these entries with them. This is shared
code, so the orchestrator sequences it.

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

The binding `TABLE` rows pass both, so the defaults stay on (a kernel that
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
downstream.

**The fix (owner's call, 2026-12-20):** full GPU-order emulation
(`B-EMU-GPU-REDUCTION-ORDERS`), so the reference tracks each valid lane layout
(default, `mmv_mrow.o4_all_widths`, `mmv_mrow.o4_max_in_f=0`) and the ops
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
MiB) and the guard, the fit and the VRAM-first KV placement read one snapshot
value. A 32 MiB post-KV reserve on the MX550 was tried again on 2026-12-12 after
the two placement defects it exposed were fixed; the row shipped on 2026-12-13
and was removed the same day after a deep fill, so the MX550 uses the
generic 256.

Recorded in `docs/kernel-tuning.md`, "The MX550's reserves, measured": the
2026-12-12 runs and the two gaps they closed, the ring lever, the weight
overhead, the 32 MiB row and the deep fill that removed it, the up-front
refusals, the pre-load and load pricing, the reserve sizing and its decision,
the premise cases and the red test.

Still open from those: a MoE measurement (Qwen3-30B-A3B) is still owed before
the `nvidia-mx550-weight-overhead` row is trusted for paged loads. The up-front
refusals were not re-measured at 16k and 32k with the spill on (the `infr bench`
cells at those depths were not run after the change).

**Open: the guard headroom (`memory.guard_headroom_mib`, formerly the
`GUARD_HEADROOM` constant in `infr-vulkan`).** The 2026-12-13 reserve decision
(`docs/kernel-tuning.md`, "The MX550's reserves, measured") covers only the
post-KV reserve. No decision was made about the guard headroom: it is still the
fixed generic 256 MiB default, owed either sizing from what it guards or an
explicit decision to keep it. The 2026-12-07 owner decision asked for both
reserves to be sized from what each guards; constraints that still apply to this
one:

- Never undercut today's margin on a large heap where it was measured necessary:
  no return of the gemma-4-31B mid-prefill failure the code's docs describe,
  re-checked with `INFR_VRAM_LIMIT`-tight runs.
- The budget guard and `kv_stays_in_vram` agree to the byte.

**The post-KV reserve after plan 36's S4c (office-infr, 2026-12-16, on
`land/heapr-s4` at `3caa274e`).** S4c sizes a refused shared block to its
request. With it, the smallest `memory.post_kv_reserve_mib` with which
`a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` passes on the MX550
is in (124, 128] MiB; before S4c it was in (214, 228] MiB. The bisection went
256, 128 pass, then 64, 96, 112, 120, 124 fail, one run per step. The failing
steps were refused at a 32.0 MiB request (Qwen3-0.6B) or a 23.5 to 26.8 MiB new
shared block (Bonsai-1.7B). Plan 36 lands a row only in 140 to 170 MiB, so no
row landed and the default stays 256. At 128 Qwen3-0.6B served 17152 tokens
against 15360 at 256, and Bonsai-1.7B 18944 against 13312. Re-confirmed on
`main` (`5800d299`, 2026-12-16: `128` pass on `Qwen3-0.6B` `17152` and
`Ternary-Bonsai-1.7B` `18944`, `124` fail on `Ternary-Bonsai-1.7B` at a
`32.0 MiB` request), where `INFR_PROF_VRAM=1` `infr run`/`infr bench` at `128`
on `Ternary-Bonsai-1.7B` ctx `18944` hit a `12.8–13.8 MiB` right-sized refusal
on forward 54–56, confirming `128` sits right on the edge. A row is open: it
would need a margin above 128 and a deep fill, as the 32 MiB row did before it
was removed.

Starting point from the orchestrator's read, unconfirmed: the pool's plan
(`heapr`'s `plan`, read by `check_vram_commit`) may already charge the block
rounding exactly, which would leave the guard headroom covering only
driver-internal memory and alignment (the pool's first block is 4 MiB,
B-POOL-GROWING-BLOCKS).

One design to evaluate, open and possibly overtaken by plan 36 (heapr): where
`VK_EXT_memory_budget` is present, measure the driver's overhead live (its
reported use minus the backend's tally) after the weight load and after the
warmup, and reserve that plus a stated growth margin; keep a conservative
fallback without a live budget.

Still owed: the Qwen3-30B-A3B paged-model measurement above, and a check that
`auto` leaves the ring alone on a Windows discrete device (it keys on the raw
`heapBudget` of a separate small BAR heap, measured on the MX550 only).

**KV fit slice, findings 2026-12-13 (the automatic q8 removal and the spill
default).**

- **The default context's spill rung is now refused before the load when the
  weights leave it no room.** `auto_ctx_before_the_load_is_the_ctx_after_it`
  went red once the spill defaulted on (its Qwen3.5-0.8B case at 1100 MiB, run
  on the MX550, a discrete NVIDIA card: opened at the 1024-token minimum, then
  refused after the weights took 544,276,480 bytes, 0.01 GiB short of the spill
  reserve). `SeamModel::refuse_spill_short_of_room` prices the reserve against
  the room the resident footprint leaves, and the paged or streamed footprint's
  only when the resident spill fails, and refuses before the load, with the
  re-clamp's own message (`refuse_spill_short_of_reserve`). The explicit-context
  spill has no room check: placement may stream the weights where the check
  would price them resident
  (`a_streamed_spill_is_priced_before_an_automatic_host_tier` and two other
  tests failed when it was applied there), so an explicit window whose weights
  leave less than the reserve is still refused after the load. Its host check
  (`refuse_unhostable_ctx`) does try the paged and streamed footprints, but only
  when the resident one is refused.
- **The retake order is tested as pure logic only.** `retake_needed` and
  `adopt_retake` (`a_resident_spill_that_passes_beats_a_streamed_serve`) pin
  that a resident spill that passes its room and host checks is kept, and that a
  refusal or a failing resident spill retakes the fit with the weights paged or
  streamed. The retake itself (`paged_preload_fit`, `streamed_preload_fit`) is
  not exercised on a model that needs it: Qwen3-30B-A3B and gemma-4-12B are not
  cached here, and Qwen3-0.6B at the room where its f16 cache holds half the
  minimum spills at the minimum (the resident spill passes), so it never reaches
  the retake. `a_streamed_spill_is_priced_before_an_automatic_host_tier` is an
  explicit-context test; the default context's adoption of a streamed spill (a
  resident spill that fails its checks, retaken into one that passes) is
  unexercised. An earlier tree retook before the spill and served Qwen3-0.6B at
  2048 streamed there (MX550, Vulkan1); the decided order (clamp, then spill
  with the weights resident, streaming last) replaced it.
- **`type_k_specified` is set by the environment layer only.**
  `kv.overflow_specified` now follows any layer (`PartialConfig::is_path_set`);
  `kv.type_k` / `kv.type_v` set in the TOML file or by `--set` leave their
  `*_specified` flags false, which the SWA ring gate and the no-format-set paths
  read. Not changed in this slice; whether a TOML-set format should count as
  specified needs checking against those readers.
- **`reclamp_ctx_to_live_room` returns the formats it was given.** With no q8
  rung it never changes them, so `LiveCtx::k_fmt` / `v_fmt` and the runner's
  handling of a re-pinned format are now pass-through; left in place to keep the
  slice to the rung. Simplify them in a later cleanup.
- **The deep-fill test runs a user-set q8_0 cache.** It guards the post-KV
  reserve at the deepest fill the card serves; with no automatic q8 an f16 cache
  fits half that depth (Qwen3-0.6B 8192 and Bonsai-1.7B 7168 against 15360 and
  13312 at 256 MiB), so the test now sets `kv.type_k` / `kv.type_v` to q8_0
  itself and the plan 36 S2 acceptance depth is unchanged.
- **Not exercised here:** the tests that skip without a model
  (`a_paged_default_context_just_above_the_minimum_generates`,
  `default_ctx_pages_a_model_past_the_limit_instead_of_refusing`,
  `default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing`,
  `auto_ctx_prefills_full_chunks_on_a_large_model`) passed in about 5 ms: their
  models (Qwen3-30B-A3B, gemma-4-12B) are not cached here. The spill default on
  an MoE model's expert placement and on the Windows and RX 7900 XTX devices is
  unmeasured, and so are the 16k and 32k `infr bench` cells with the spill on.

### B-UMA-BUDGET-DRIFT-TESTS — VRAM tests on the Xe1 still read a system-wide budget as the process's own (2026-12-13)

**Tag:** vulkan · tests · flaky · Intel Xe1

On a unified-memory device the live `VK_EXT_memory_budget` figure is
system-wide: on the Xe1 (`Vulkan0`, Mesa ANV 26.3.1) it moved 1 to 12 MiB in 2 s
with nothing allocating, and 13 to 28 MiB across a weight load, in both
directions. `clamped_kv_commits_no_more_than_its_buffers_price` stopped reading
it for the KV commitment (it reads the process's heap usage now), but other
vram_limit tests still depend on a budget-derived figure and flake on the Xe1
for that reason:

- **`auto_ctx_before_the_load_is_the_ctx_after_it`.** Failed in 2 of 5 runs of
  the vram_limit and vram_fill suites on the Xe1 on 2026-12-13, both straight
  after other heavy jobs; it passed alone twice and in the next 3 suite runs.
  Six more back-to-back runs of the vram_limit suite on a quiet machine, with
  `--no-capture`, all passed (26/26 each), so the failure text is still not
  captured. A passing run shows the mechanism: at 1400 MiB Qwen3.5-0.8B the
  budget moved −14,680,064 bytes across the load (+13 to +28 MiB at every other
  room), the session opened 14848 and ran 14592, an excess of 3,932,160 bytes,
  within `AGREEMENT_SLACK` that time. On 2026-12-14, with a 96 MiB host-memory
  churn running beside it, it passed 6 of 6 reps, and `retry_if_moved` re-ran a
  room in 4 of them (Qwen3-0.6B at 1200 and 1300 MiB, at 1200 MiB, at 1300 MiB,
  and at 1800 MiB), after the reading moved 44 to 113 MiB (the "re-run:" lines).
  The retry is what absorbed the drift there. The failure text is still not
  captured.
- **The clamped tests (`clamped_default_ctx_allocates_its_estimate`,
  `clamped_kv_commits_no_more_than_its_buffers_price`) under churn larger than
  `ROOM_MARGIN`.** The probe no longer re-runs its own room, and the sweep's
  other rooms start `ROOM_MARGIN` above it, but a run is still refused when the
  system-wide reading rises within it. Under the same churn, 4 of the 6 clamped
  test runs (3 reps) retried the 1182 MiB run (moves of 28 to 49 MiB), and the
  probe retried at 1150 MiB in 2 reps (39 and 45 MiB). The retry saved the four
  1182 MiB runs; the two at 1150 MiB were refused again, and `usable_room` then
  stepped up to 1182 MiB, which ran. All 3 reps passed. Before the change, one
  clamped test failed in 3 of 3 reps under that churn. On a quiet Xe1 the
  reading moved up to 28 MiB across a weight load, which is what the margin is
  sized to; the margin is slack for that, not a bound on larger moves.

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
`paging.ring` at or below 246 MiB, the `vram_limit_tests` set on both GPUs, and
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

`RecordedCmd::replay_n` (`crates/infr-vulkan/src/recorder.rs`) does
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
(`crates/infr-cpu/src/lib.rs`), `quantize_q8` of the activation row runs
serially per projection, so Q/K/V/gate/up re-quantize the same normed input.
Estimated well under 1 %.

### B98 — the codebase audit's four deferred findings (2026-07-21, moved 2026-11-10)

**Tag:** audit · **Blocked on:** each is a deliberate deferral, not a blocker

The 2026-07-21 module-by-module audit (`docs/audit.md`, deleted 2026-11-10 —
`git log -- docs/audit.md` has it) closed 153 of 157 findings. These four were
deferred, each because the fix risks the byte-identity goldens or is a mass
migration out of proportion to the defect:

- **`make_compute_kernel` panics on recoverable driver / OOM errors**
  (`crates/infr-vulkan/src/ops.rs`). `kernel` / `kernel_sg` return a bare
  `ComputeKernel`, so a late `OUT_OF_DEVICE_MEMORY` during a kernel compile
  aborts the process. Threading `Result` reaches every recorder dispatch helper
  that returns `()` (ops / gemm / recorder); the panic message names the kernel
  and points here. A full `Result`-ification of the recorder dispatch surface is
  its own effort.
- **`attn_combine.comp` and the flash kernels (perf / DRY).** `attn_combine`
  recomputes `mm` / `l` over all `nch` in every lane; the causal-mask +
  online-softmax block is copy-pasted across the flash kernels (the
  shared-memory O rescale pass after it is one include,
  `attn_flash_rescale.glsl`); ring `RROW` / `rcap` and the Q8 / f16 vec4 readers
  are duplicated. Deferred because `attn_combine` is dispatched without a pinned
  subgroup size (a subgroup reduce would be wrong on a 16-lane device without
  `requiredSubgroupSize = 32`), the `l` reduce is only within-tolerance rather
  than byte-identical, and an include-refactor of the flash mask / rescale would
  perturb their numerics.
- **The int8 dp4a decode helpers** (`rb` / `ru16` / `f16tof32` / `k4` and the
  per-format `dpsub` / `wdec`) are copy-pasted across the `native_mmv*` and
  `native_gemm_mmq_*` shaders, and the `KV_IQ4NL_W` table is duplicated. A
  shared include has to reconcile per-file conditional helper sets and add
  `build.rs` include wiring; textual drift risks the compiled SPV on the
  byte-identity GEMM / MoE goldens.
- **`qk_norm_rope` vs `_interleaved`, `sample_topk` vs `moe_sample`** look
  duplicated but differ in push-constant and binding layouts (`kcap` + the SWA
  ring modulo; two-stage `PASS1` / `PASS2` / `CHAIN` with a buffer-sourced `u`
  vs single-stage with `u` in the push constant). Folding them means reconciling
  those structs and the `build.rs` compile list, for a DRY gain.

Re-read 2026-11-12: all four are still true and none is a clear pure win; each
needs GPU byte-identity runs. The audit's `partial_cmp(..).unwrap()` theme is
closed — the last production sites (CPU MoE routing, `truncated_softmax`,
`infr-cpu` `sample_token`) use `total_cmp`, so a NaN no longer panics the sort.
It still ranks first and the output is still NaN: nothing downstream handles a
NaN logit or router score.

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

Separately, **DG's MoE runs on Metal's host path**: the device MoE arm in
`exec.rs` (`device_ok`) requires separate gate / up banks and no per-expert down
scale, and DG has a fused `gate_up_exps` plus `ffn_down_exps.scale`. A device
path for that layout was judged too large to write blind. Metal's canvas
attention also always takes the split-KV canvas kernel, never the flash / vec
tiers, so its denoise rate is a conservative lower bound until profiled.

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
   `crates/infr-cpu/src/kernels.rs` stop at AVX-512BW / AVX2; the other int8
   formats have VNNI. (VNNI cannot be exercised on any dev or CI box — B3.)

Declined, kept so it is not re-proposed: **DeltaNet input-clone elimination**.
The DeltaNet arm clones `q/k/v` to split borrows; measured ~216 MB of memcpy per
512-token prefill on the 9B, about 0.1% of a ~4.7 s prefill, with no RSS cost
and nothing to clone at decode. Revisit only if a profile flags DeltaNet
allocation.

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
`crates/infr-llama/tests/cpu_backend.rs` run against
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

### B103 — the released binaries' CPU baseline: checked in CI; floor decision and macOS x86_64 FMA open (2026-11-11)

**Tag:** release / CI · **Kind:** open decision

`.cargo/config.toml` sets `-C target-cpu=native` for `x86_64-unknown-linux-gnu`
and `x86_64-pc-windows-msvc`, and until 2026-11-12 the `dist` job in
`.github/workflows/ci.yml` built those triples with no flags of its own. Read
alone, that said the release archives are compiled for whatever CPU the runner
had, and would `SIGILL` on an older one.

They are not. Disassembling the v0.2.0 release assets shows a baseline build:
legacy-SSE moves outnumber VEX ones 168838 to 4877 in the Linux binary and
193129 to 6653 in the Windows one, which a `native` build on an AVX2 runner
would invert. The AVX2/AVX-512 code present is the runtime-dispatched kernels.

The reason is in the job log, not the repo:
`actions-rust-lang/setup-rust-toolchain` exports `RUSTFLAGS=-D warnings` by
default, and an environment `RUSTFLAGS` replaces `[target.*] rustflags`
wholesale. So:

- **The baseline is stated and checked on every `x86_64-*` `dist` artifact**
  (stated 2026-11-12; check shipped 2026-12-10): the `dist` job passes
  `-D warnings` as `rustflags` to the toolchain action and as `RUSTFLAGS` on
  both build steps, and `Check x86_64 baseline CPU` runs
  `.github/scripts/check-x86-baseline.sh` (using `llvm-tools`'s `llvm-objdump`)
  on `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, and
  `x86_64-apple-darwin` before packaging, failing if legacy-SSE moves are zero
  or VEX/EVEX moves exceed 25% of legacy-SSE moves (proven locally to pass on a
  baseline `rustc -O` build and fail on `-C target-cpu=native`). Still open: a
  decision on whether the baseline floor should be raised (for example
  `x86-64-v2`).
- **Every CI job that uses that action tests the baseline build, not the
  `native` one developers run.** The comment in `.cargo/config.toml` says the
  CPU backend leans on host-CPU autovectorisation; that code path as compiled
  locally is therefore never what CI's `cargo test` or the CPU goldens execute.
  `docs/testing/ci-matrix.md` now says so.
- **Not measured (macOS x86_64 FMA):** the macOS x86_64 asset, which has no
  rustflags table at all and so compiles every `f32::mul_add` in the CPU backend
  without FMA; whether that is a libm call per element there was reported by the
  review and not measured.

### B104 — tokenizer: where infr still differs from llama.cpp (2026-11-12)

The 2026-11-12 slice made runs of spaces, the Llama-3 and Qwen3.5 pre-tokenizers
(and the aliases that share a regex infr has) and the end-of-generation set
follow `llama-vocab.cpp`, checked against the vocab fixtures in the llama.cpp
checkout (`models/ggml-vocab-*.gguf.inp/.out`): gemma-4 46/46 rows, llama-bpe
47/47, qwen35 51/51. What still differs:

- **SPM decode keeps a leading space llama.cpp's `detokenize` would drop.**
  `add_space_prefix` now defaults as the reference does, the prefix is added
  before every fragment that starts the text or follows a special token, and
  Phi-3 / jina / modern-bert whitespace stripping around special tokens is
  ported (`SpecialStrip`). The decoder never strips: every infr caller decodes
  generated ids, and llama.cpp's server keeps the space on a reply. Decoding a
  whole BOS-less sequence from position 0 therefore differs by one space; no
  path does that. Fixture round-trips are 46/46 only when that one space is
  allowed for. Under `tokenizer.ggml.metaspace.prepend_scheme = "first"` the
  prefix goes only on text at the very start (for `llama` only when
  `add_space_prefix` is on; for `gemma4` always); llama.cpp's detokenize then
  also drops the first piece's space after skipped control tokens, which does
  not apply to replies. `gemma4` with `always` keeps its word split unported and
  warns.
- **Phi-3's `</s>` is not stripped around**: llama.cpp forces that token to
  CONTROL and infr does not (next bullet).
- **UNKNOWN-typed tokens are now special**, as in `cache_special_tokens`, so a
  literal `<unk>` in text becomes that token, and a generated one is dropped by
  the reply paths that decode with `skip_special = true` (streaming and the
  `generate_*` helpers) — llama.cpp's server does the same unless run with
  `--special`. Gemma 3's vocab was not checked for other type-2 tokens; the
  golden did not move.
- **End of generation is narrower than llama.cpp's on purpose.** llama.cpp
  matches its list by text and then forces the token to CONTROL, so it stops on
  Qwen's `</s>` (a NORMAL token in the qwen2 / qwen35 vocabs). `eog_ids` counts
  a text match only when `tokenizer.ggml.token_type` says CONTROL or
  USER_DEFINED, so a literal `</s>` in a reply still prints; ids the GGUF
  declares as eos / eot / eom always count. With no token-type array the set is
  the old three names. llama.cpp's FIM pad / rep / sep ids are not in infr's
  set. Not checked against vocabs outside the fixtures (gpt-oss, Kimi, MiniMax).
- **The GPT-4o regex family keeps HF's exact case classes** (decided 2026-12-07:
  HF's tokenizer is what these models were trained with): llama.cpp's ASCII
  approximation does not split a lowercase letter followed by a non-ASCII
  uppercase one (`"getÄnderung"`), HF and infr do.
- **Pre-types with a regex infr does not have** (minicpm5, youtu, tekken-num3,
  falcon, starcoder, refact, command-r and any unknown name) still get the GPT-2
  regex, now with a warning; llama.cpp throws on an unknown one. Erroring was
  not chosen because it would refuse files that load today. `nemotron-3.5-embed`
  has Tekken's regex and `ignore_merges` upstream but also strips a ZWNJ after
  `[` and `<` before splitting (`llm_tokenizer_bpe_session::tokenize`), a
  normalisation infr lacks, so it stays unmapped until that is ported.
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

**The gap that is left.** On a Ryzen 5 7600 (6 threads, `Qwen3-0.6B` `Q4_K_M`,
`gatr perf`, 2026-12-08) `infr` decodes at 0.75x of llama.cpp at d4096 (30.34
and 30.14 t/s against 40.44 and 40.06) and 0.67x at d16384 (7.97 and 7.79
against 12.18 and 11.53). At d0 it is 0.94x (122.74 and 123.15 against 129.99
and 131.49). On the 2026-12-06 Ryzen 9 9950X3D, `Ternary-Bonsai-1.7B` `Q2_0_g64`
run at `b8b45814` (before the per-call KV widen was removed), `infr` was at
0.35x to 0.37x at d0 (45.5 / 45.3 t/s against llama.cpp 129.5 / 122.4), 0.22x to
0.23x at d4096 (13.1 / 13.0 against 56.4 / 59.1) and 0.15x to 0.16x at d16384
(3.72 / 3.65 against 23.8 / 23.7); not re-measured on that machine or model.

**Where the time is (profile of `807302e1`, 2026-12-09).** samply, decode window
self time over all threads (the last 4.0 s / 1.0 s of a tg32 run, against runs
of about 4.1 s / 1.08 s), Ryzen 5 7600, 6 threads, `Qwen3-0.6B` (16 heads, 8 KV
heads, head_dim 128, 28 layers): at d16384 `dot_n_f16_scalar` (QK) 42.4%,
`axpy_f16_scalar` (PV) 33.3%, the attend body 11.3%, the pool's `worker_loop`
3.1%, the weight GEMV 3.9%; at d4096 28.0%, 29.1%, 10.0%, 10.5% and 13.4%.
Profiles: `~/infr-logs/b108/samply-807-d{4096,16384}.json.gz`, local to the 9060
XT box.

**Tried and parked: one task per KV head (2026-12-09).** Branch
`rdna4-linux/b108-gqa-share` (`cc35e2a4`, on `3972a660`): one attention task
serves every query head of a KV head so each K/V row is read once per group
(`Dots::dot_mn_f16`, `Dots::axpy_m_f16`, one attend path for every group size,
op_hashes group-1 cases blessed from the parent). Reviewed clean, full gate
green, bit-identical. **Measured slower; do not land as is.** ABBA under
`gatr perf` (`~/.cache/infr-b108/abba2.sh`: A = `3972a660`, B = `cc35e2a4`,
llama-bench `db11654` between, `-r 3`), avg t/s per run:

| cell        | A 1    | A 2    | B 1    | B 2    | llama.cpp         |
| ----------- | ------ | ------ | ------ | ------ | ----------------- |
| tg64 d0     | 122.15 | 122.59 | 121.61 | 122.58 | 131.39 / 131.58   |
| pp512 d0    | 797.85 | 797.84 | 775.19 | 786.22 | 1041.48 / 1028.03 |
| tg64 d4096  | 30.35  | 29.61  | 25.47  | 23.81  | 40.26 / 40.14     |
| pp512 d4096 | 82.05  | 85.15  | 80.61  | 79.83  | 284.56 / 284.13   |

tg64 d0 overlaps; the other three cells have both B runs below both A runs (tg64
d4096 about −18%, pp512 d4096 about −4%, pp512 d0 about −2%). The run was
stopped at a wrap-up after A's first tg64 d16384 run (7.80 t/s, `-r 2`); no
d16384 or d32768 cell was completed. Why it loses is not established: the
obvious candidate is that decode then runs `n_kv` tasks (8 here) over 6 threads,
so two threads take two tasks each while four idle, against 16 tasks before; the
extra KV reads it removes were evidently not the limit at d4096. What is owed:
profile `cc35e2a4` to confirm the cause; a variant that keeps at least as many
tasks as threads (split each group's key range, which changes the summation
order and so goes through the tolerance gate, or share only when `n_kv` is a
multiple of the thread count); then the full A/B at d0/4096/16384/32768 for tg64
and pp512.

**Prefill at depth, first measured (2026-12-09, same table).** With the CPU
bench fixed (`3972a660`), `infr` pp512 at d4096 is 82.05 / 85.15 t/s against
llama.cpp 284.56 / 284.13: 0.29x, a larger gap than decode's. pp512 at d0 is
0.77x (797.85 / 797.84 against 1041.48 / 1028.03). Prefill at d16384 and d32768
is not measured.

**Coverage gaps.**

- Nothing in `op_hashes` covers `kv_prefix_f32`'s multi-chunk widen any more:
  its case, "Attention decode f16, deep prefix", now reads the cache in place.
  The function still serves the emulated paths, the quantized KV dtypes and the
  compressed segments (`comp_rows`), and the tests of those do not read a prefix
  as long as `KV_WIDEN_CHUNK`. A case that materializes an f16 prefix (an
  emulation-rounded K) past one chunk would close it.
- Not measured: decode at d32768, and prefill at d16384 / d32768 (pp512 at d4096
  is above). The Bonsai model of the 2026-12-06 measurement is not re-measured
  either.

**Unexplained.** The two llama.cpp runs at d16384 in the baseline before the
change disagreed by 23% (10.90 and 8.39 t/s, reps 10.90 / 10.91 / 10.90 against
8.39 / 8.38 / 8.39, loads 0.88 and 0.93;
`~/infr-logs/b108/baseline-results.txt`). The later A/B measured 12.18 and
11.53, which suggests 8.39 was the outlier; why it was low is not known.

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
- **CPU single-row Q5_0 still takes the generic arm**, so a decode row and its
  prefill row differ in the last bits. Routing it through
  `vec_dot_q5_0_32_batch` fixes that and was tried, but it moves the
  `cpu_golden_gemma3` hash; it needs the owner's go-ahead to re-bless.
- **CPU single-row MoE dequantises to f32**
  (`int8_ok = rows >= 2 && !reference`): deliberate, documented in `moe.rs`, and
  changing it also means re-blessed goldens.
- **`x_stride`:** CPU `QkNorm` and `Rope` now assert it is zero, like Metal.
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
- **The MTP rollback can leave a half-restored state behind.**
  `mtp_restore_delta` (in `seam/weights.rs`, called from the MTP loop in
  `mtp/mod.rs` after a partial accept) copies the snapshot layer by layer and
  only then truncates `cached` and sets `written_end`. If a copy fails partway,
  the error propagates with `cached`/`written_end` unchanged and the snapshot
  still valid, while the live state is part snapshot, part live; a later turn
  that extends `cached` would take plain reuse on it. The decode loop's resume
  arm had the same hazard and now clears `cached` and `written_end` before the
  copy and invalidates the snapshot on failure
  (`qwen35_failed_resume_is_not_reused_vulkan`). The MTP side was left because
  its fix is the same reordering plus an invalidate inside `SeamKv`, not a
  one-line change, and no test injects a failing copy into an MTP run (the
  resume test's `RefuseKv` wrapper is the pattern to copy).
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
- The DiffusionGemma "Paris" coherence tests in `tests/cpu_backend.rs` have not
  been re-run since the seeded RNG changed (every even seed, the default 42
  included, now draws a different stream); the model is not on the dev machine.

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
unless marked:

- **JSON mode narrows numbers.** A number the schema leaves unbounded is limited
  (`NUMBER_LIMIT`, `NUMBER_STEP` in `infr-llama/src/grammar/caps.rs`) and
  exponent form is never produced, so `6.02e23` cannot be written. The fraction
  limit is coarser than llama.cpp's because llguidance's `multipleOf` matcher
  does its arithmetic in 32 bits. Strings, array lengths and nesting are not
  bounded, as in llama.cpp, so a reply can still run to `max_tokens` inside a
  string.
- **Numbers in intersected subschemas keep only the schema's own bounds**
  (`allOf`, applicators beside sibling keywords, a property matching a pattern
  property, definitions referenced from those places): adding bounds or the
  any-value definition there makes llguidance refuse valid schemas. A digit run
  there can still reach `max_tokens`.
- **The schema guard over-refuses by design** (`grammar/shape.rs`,
  `grammar/caps.rs`). It exists because llguidance compiles recursively and a
  stack overflow aborts the process: a flat `$ref` chain killed the server
  before it. Refused although some could compile: any `$ref` that is not a plain
  local pointer; `$id`, `$anchor` and the dynamic/recursive keywords even where
  inert; a draft-04 `$schema`; a 2019-09+ keyword under a draft-06/07 `$schema`
  even as an annotation; two `multipleOf` steps that would combine badly but
  never meet; a `multipleOf` coefficient above `MAX_STEP_COEFFICIENT`, which
  llguidance compiles slowly or fails on at the first mask. Fractional steps
  that llguidance's own float conversion mangles (`0.0007`) are its 400, not
  infr's.
- **The stack measurements behind `MAX_COMPILE_LEVELS` are debug-build ones**;
  intersection-heavy chains were not re-measured in release, where frames are
  smaller. `the_keyword_lists_match_the_installed_llguidance` notices an
  llguidance upgrade that refuses or implements a listed keyword, not one that
  starts implementing a keyword infr treats as an annotation. A grammar built
  through the public `Constraint::new` gets the compile stack but not the shape
  check.
- **A mask-time grammar error** is a 500, or a `server_error` frame after the
  200 on a stream; the session stays usable (read, not run).
- **Thinking is off under `response_format`.** llama.cpp lets the model reason
  first and constrains only the content, through a per-template reasoning parser
  infr does not have.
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
- **`crates/infr-cli/src/main.rs` keeps growing**: the serve adapter and its
  tests belong in their own module.
- **`max_tokens: -1` means the server default (`sampling.max_new`)**, chosen on
  2026-11-12; llama.cpp reads `n_predict: -1` as "until the context is full".
  Recorded so the difference is a decision and not an accident.

### B232 — `strftime_local` reads `TZ` unsynchronised with `std::env::set_var` (2026-11-23)

**Tag:** plat · chat · soundness · **Kind:** open, needs a decision

`infr_plat::localtime::strftime_local` (the chat templates' `strftime_now`)
calls the C library's `localtime_r` on Unix. The C library takes the zone from
the `TZ` environment variable, reading the process environment directly and not
under `std`'s environment lock, so a `std::env::set_var` or `remove_var` on
another thread during that read is a data race. Edition 2021 lets safe code call
`set_var`, and `std`'s lock is private, so the function cannot enforce the
condition; its doc comment states it as a limitation. This is the class of
RUSTSEC-2020-0159, which `chrono` avoided by reading the zone files itself.

When the read happens differs by C library, which decides both the width of the
window and whether a later change to `TZ` is seen:

- **glibc 2.44, run here** (a C program and a Rust one: `setenv` one zone,
  `localtime_r` and `strftime`, `setenv` another, convert again): the second
  zone is not seen, by `localtime_r` or by `strftime`, however many times they
  are called. A `localtime` or `tzset` call takes the new value. So the zone is
  read at the process's first local-time conversion and then fixed, and the
  window is that first read, unless other code in the process calls `tzset` or
  `localtime`. Nothing in `infr-plat` does; C libraries loaded into the process
  were not checked.
- **musl, run here** (the same Rust program built for
  `x86_64-unknown-linux-musl`, statically linked): the second zone is seen by
  the next `localtime_r`. Every call reads `TZ`, so every call is a window. Not
  a target the project ships.
- **Apple's libc: not checked.** The doc comment says to assume the musl-like
  window.
- **UCRT, from its source only** (`ucrt/time/tzset.cpp` in the Windows SDK):
  `__tzset` initialises the zone once under the runtime's time lock and returns
  early afterwards, reading `TZ` through `_wgetenv_s`. Not run, and how that
  read interacts with a concurrent `std::env::set_var` was not checked.

It is safe today only because the one `set_var` outside tests,
`publish_thread_count` in `infr-cli`'s `main.rs`, runs in `main` before any
other thread exists (found by a grep of the workspace's `.rs` files for
`set_var` and `remove_var` on 2026-11-23; the others are in
`infr-vulkan/tests/gpuav_support` and `infr-metal/tests/pcache.rs`, test
binaries that do not render templates).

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
  beside the GGUF, which an HF cache snapshot does not have) and
  `loads_and_dims` in `qwen35.rs` (needs Qwen3.5-0.8B, which the job does not
  download).
- **Metal model-level tests.** The `metal_*` tests in `cpu_backend.rs` are
  macOS-only and model-gated, and `test-macos` runs only `-p infr-metal` and
  downloads nothing (confirmed in `ci.yml`). Metal's runner, session, slot pool
  and sampling integration therefore never executes anywhere — no one on the
  project has a Metal device. `docs/testing/ci-matrix.md` was corrected on this
  point.
- **CPU goldens on Windows and macOS** now run in CI (two models, after the
  `test` matrix suite); each case has one hash for every platform, identical
  natively on Windows and under WSL (`internals/math.md`, "The bit-identity
  phase's record", S2).
- **Tests that skip on an integrated GPU, and pass.** The qwen35 snapshot tests
  in `seam/runner.rs` (`with_q35_vulkan`) skip where `max_decode_chain` is 1,
  because no chain runs and no snapshot is taken. They print the reason on
  stderr even without `--nocapture`; a run on the iGPU alone therefore does not
  check them.

### B141 — assertions weaker than the tests' names (2026-11-11)

- **What the Vulkan KV-format check cannot see.** `gpu_seam_kv_q8_tracks_cpu`
  and `gpu_seam_kv_formats_track_cpu` score every format through
  `assert_vulkan_kv_formats_track_the_cpu`: the Vulkan seam's last-row logits on
  `KV_VULKAN_PREFIXES` prefixes of `kv_check_prompt` (each a batched prefill
  that writes the cache, then one decode step that reads it) must differ from
  the Vulkan f16 cache's, and must reach a per-bit-width cosine floor against
  the CPU reference backend running the same format. Measured 2026-11-13 on
  Qwen3-0.6B; each item names its device. What it leaves uncovered:
  - **An f32 cache is exempt from the "differs from f16" half, by design.**
    Vulkan's attention is f16. The f32 cache is written by
    `store_kv_f32_from_f16` for K (the f16 rope output) and `store_kv_f32` for V
    (`store_kv_dense_kernel`), and read back through the `store_f16` cast into
    the f16 scratch (bf16 goes through `dequant_kv_f16` instead). So the f32
    cache holds K at f16 precision and V's cast to f16 moves from the write to
    the read; its logits equal the f16 cache's bit for bit on every prefix,
    observed on both GPUs. `store_kv_dense.comp` calls this a storage choice
    bounded by the f16 query precision. An f32 KV cache on Vulkan therefore
    costs twice the f16 memory and changes no logit — not a bug, but worth
    knowing before recommending it.
  - **A uniform scale error of a few percent passes** (all on the integrated
    GPU). Inflating the GPU-stored block scale by 5% left the worst cosine at
    0.9690 for a q4_0 V cache (floor 0.95) and 0.9952 for coupled q8_0 (floor
    0.98). By 25% both fail: q4_0 at 0.9421 on the 31-token prefix, q8_0 at
    0.9656 on the 31-token prefix (the first prefix under each floor; the run
    stops there). The floors sit under what correct caches reach — turbo3 0.9722
    on the 7900 XTX, iq4_nl 0.9749 and turbo2 0.9581 on the integrated GPU — so
    a smaller error is inside one row's noise.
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
`Recorder::rmsnorm`'s wide-vs-narrow choice) and `VKB_RANGE_CAP` (the
`maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to). The tests —
`a_workgroup_past_the_device_limit_is_refused_by_name`,
`rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device`,
`a_refused_kernel_does_not_poison_the_kernel_cache`,
`vkb_refuses_a_sub_tensor_past_the_storage_range` — run on both GPUs here. What
they cannot show:

- That a real driver reporting those limits fills them the way the overrides do.
  No device with limits below desktop drivers' is available.
- Anything the overrides do not reach: the process-global
  `max_storage_buffer_range` used by `check_bindable_size` has its own
  `TEST_BIND_LIMIT`, and the subgroup-size rule in B-HWDET-LIMITS is not
  modelled at all.
- A kernel refused at build still panics (the kernel cache is infallible until
  B98 threads a `Result` through); only the lock is released first.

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

Plan 13 S5 added `Op::AttnTemp` (CPU, Vulkan `attn_temp.comp`, Metal
`attn_temp_f32`), emitted on the MLA query for Mistral-Large-3's attention
temperature (`Config::attn_temp_scale`) once a batch reaches its
`temperature_length`; applies a DeepSeek MLA model's YaRN magnitude
(`Config::mla_rope_magnitude`) as an `Op::MulVec` on the MLA query and, on
deepseek32, the indexer query; and gives deepseek32 the reference's own YaRN
attention-factor rule (`config::yarn_mscale_ratio`).

- **The Metal kernel has only been compiled for `aarch64-apple-darwin`, never
  run.** `attn_temp_matches_the_reference_factor` in
  `infr-metal/tests/parity.rs` runs it in CI's macOS Metal job; the MSL source
  itself is compiled only at run time on a Mac. Nothing runs a Mistral-Large-3
  graph on Metal anywhere.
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
  `TensorParallelBackend`'s lowering in `infr-vulkan/src/tp.rs`. The op is a
  per-row scale, so a sharded input only needs its `n` divided by the world. A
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
  bit-exact; Vulkan at the default chunk too). Quantizing the oracle file's
  experts to Q8_0 so llama.cpp sees the batched chunk was tried and left: infr's
  CPU then missed llama.cpp by 2.08e-2 / 1.31e-2 / 7.5e-4 at 16 / 17 / 40 tokens
  (f32 KV, flash attention off), with the temperature off as far apart at 16
  tokens, so the gap is the expert activations' int8 rounding (infr's float
  reference backend was 4.3e-2 to 5.2e-2 away), not the temperature, and too
  wide to judge a row mapping (the per-head red moved the f32 oracle by 5.9e-3).
  Measured 2026-11-25.
- **No real Mistral-Large-3 file has been run.** The temperature is checked
  against llama.cpp only on the synthetic file
  (`synthetic_mistral_large3_cpu_matches_llama_cpp`); the real one is about
  675B.
- **The synthetic deepseek32 file does not load in llama.cpp** (`030ebb5`), so
  the deepseek32 YaRN rule is checked against the reference's formula in f64
  (`synthetic_deepseek32_yarn_rule_matches_the_reference`), not against the
  engine. With the MLA cache keys added (`attention.head_count_kv` 1,
  `key_length`, `value_length`) it fails `GGML_ASSERT(ggml_can_mul_mat(a, b))`;
  with the indexer widened to 64 it fails a view-size assert instead. Not
  investigated further.
- **The `deepseek2` rule without a multiplier rounds differently from the
  reference.** With YaRN and no `yarn_log_multiplier`, `llama-context.cpp` sets
  `yarn_attn_factor = get_mscale(f, 1) · (1 / (1 + 0.1·ln f))`, which infr's MLA
  score scale takes as exactly 1 (and the rope magnitude as `get_mscale(f, 1)`):
  equal for `f ≥ 1` up to the rounding of that product, but for a YaRN factor
  below 1 the reference's factor is `1 / (1 + 0.1·ln f)` and infr's is 1. Read,
  not run; no file declares YaRN without a multiplier or with a factor below 1.
- **llama.cpp's CPU flash-attention path rounds the query to f16**, which put it
  4e-3 (max logit difference) from infr on the synthetic Mistral-Large-3 file at
  an f32 KV cache; with `--flash-attn off` the two are 4e-6 apart (measured
  2026-11-25, `030ebb5`). An oracle fixture that should judge differences below
  that needs the flag, as `synthetic_mistral_large3_*` does.
- **The MLA magnitude gain rows are synthetic weights**
  (`mla_q_rope_gain_rows`), uploaded after the ones-vectors the same way. Not
  run with a magnitude other than 1: the pipeline and expert-parallel wrappers,
  and any real file (none has one).
- **`synthetic_deepseek2_mla_magnitude_without_a_multiplier_matches_the_reference`
  holds to `NO_MULTIPLIER_TOL` (2e-4) of the logit rms**, because moving the
  twin's gain by one f32 ulp moved that file's logits by up to 1.12e-4 of their
  rms (measured). The power-of-two cases agree to the bit.
- **Validation finding, pre-existing and not introduced here:** under
  `VK_LOADER_LAYERS_ENABLE=VK_LAYER_KHRONOS_validation`,
  `cargo test -p infr-vulkan --lib -- --include-ignored` reports
  `VUID-vkDestroyDevice-device-05137` (child objects alive at device destroy)
  once each in
  `recorder::tests::embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route`, on both GPUs. Each test makes a
  dispatch refuse with an error and drops its recorder without `finish` (read,
  likely the cause, not confirmed); this slice's diff leaves those tests and the
  methods they call untouched. Confirmed pre-existing 2026-11-25: a detached
  worktree of `824c5989` (before the `quant_q8.experts_hi` slice) reported the
  same error once in each of those three tests on the integrated GPU. Not fixed.

### B-PP-SLOW-RUNS — a run started right after another paged its experts (2026-11-25)

**Kind:** fixed 2026-12-02 — the former plan 14 (closed 2026-12-08) shipped the
bounded start-up re-read (`settle_vram_reading`), the placement label, promotion
at safe points, and the pager drop that restores decode replay. Kept as the
record of the mechanism the code comments cite: `vram_info` reports
`heapBudget - heapUsage`, which keeps counting a process that has just exited
until the driver releases its buffers, so a first-load read within ~150 ms of
another infr exiting could page every expert layer for the run's whole life or
refuse it outright; on a 24 GiB card, paging every layer of Qwen3-30B-A3B costs
59% of decode (88.4 against 217.9 t/s), which is why the promotion path exists.
`amdgpu.lockup_timeout` is 2000 ms by default on the compute ring here, which is
what `submit.budget_ms`'s 500 ms assumes.

Left, none measured or built:

- What "held by others" reads on an idle RX 7900 XTX and on the integrated GPU;
  a driver that holds back a constant share would arm the wait on every paged
  start there.
- Whether the context clamp before the load (`kv_fit_ctx`, `vulkan_slot_ctx`) is
  also hit by the stale read, and whether the dense-streaming automatic tier,
  which has the same single read, should reuse `settle_vram_reading`.
- Whether every static execute waits before returning, and how the MTP trunk's
  backend is scoped (matters only if promotion ever runs inside a long call).
- **Owner's call:** whether the host tier should be dropped with the pager under
  an explicit `INFR_DRAM_CACHE`. Releasing the tier's pages to the OS needs plan
  15 R3 (a shrinkable arena) first, or drop the tier with a log line until then.
- Declined: whole re-placement (drop KV and weights, load again: seconds of
  upload, serve loses its KV and prefix cache, a failure midway leaves no
  model); only a bigger arena (a fully held paged model still runs the paged
  kernels without decode replay, 88.4 against 217.9 t/s above); budgeting
  against the heap size instead of the live `VK_EXT_memory_budget` figure.

### B-MOE-EXPERT-TILE — batched expert GEMMs take only whole 64-column tiles (2026-11-25)

**Kind:** what the fix for the synthetic deepseek2 Q8_0 NaN left, and what it
measured on the way.

The batched `MoeFfn` arms' expert GEMMs (`Recorder::matmul_mmq_experts` and
`matmul_mmq_experts_paged`, every `native_gemm_mmq_*` EXPERT_GRID build) cover
`n` in whole `MOE_EXPERT_GEMM_TILE_N` tiles (`tilesN = n / BN` in the shaders,
`expert_grid_x` on the host). An `n_ff_exp` of 32 got no workgroups and 96 lost
its last 32 columns, so the synthetic deepseek2 file with Q8_0 banks
(`n_ff_exp` 32) prefilled to NaN from the first chunk past `moe.small_m`. The
fix sends such a width to the small-m id-GEMV arm
(`infr_core::tensor::moe_expert_gemm_widths_ok`, read by both adapter arms),
makes `expert_grid_x_or_refuse` refuse it by name, and caps the model's Vulkan
prefill chunk at `MOE_SMALL_M_CHUNK_CAP` through the placement pins
(`moe_small_m_chunk_cap`, read by `ubatch_rows`). Left:

- **Kernel tail support was not written.** The other fix is a column guard in
  every `native_gemm_mmq_*` shader: `tilesN` rounded up, the weight-column index
  clamped to `n - 1` in the staging loops (the last expert's overread would
  otherwise leave the bank), and the store skipped past `n`; the host grid would
  use `n.div_ceil(bn)`. Declined for now because it changes the SPIR-V of every
  shape that is already right (a `min` per staged column and a compare per
  store, unmeasured) to serve shapes no known shipped file has; the gate costs
  aligned shapes nothing (one host-side branch). With it, such a model would
  also get its full prefill chunk back.
- **The small-m recorders are not under the work-bounded submit splitter.**
  `linear_native_id_multi`, `linear_native_id_multi_at` and
  `linear_native_id_multi_paged` dispatch through `dispatch_wide` and never call
  `work_next`/`tag_gemm` (read in `recorder.rs`, not run), so a small-m chunk's
  cost is bounded only by the chunk height, which is why the capped model above
  relies on the chunk cap rather than on the splitter.
- **A device without `caps.i8_dot` runs every MoE model's prefill on the small-m
  arm at full chunk height.** The resident and paged batched arms both require
  `i8_dot`, and nothing caps the chunk for that case, so the watchdog exposure
  `moe_small_m_threshold`'s doc records (a 1024-row chunk through that arm hung
  the GPU) applies there to every MoE model, not just narrow ones. Read from
  `adapter.rs` and the seam's chunk funnel; not run (no such device here).
  `moe_small_m_chunk_cap` could take the device's `i8_dot` as a second reason to
  cap.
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
- **Validation layers do not see this class.** The pre-fix repro ran clean under
  `VK_LAYER_KHRONOS_validation` on the discrete GPU: a zero-workgroup dispatch
  is legal and an uninitialised read is not flagged. GPU-assisted validation was
  not tried. The debug build's `alloc_uninit` poison (0xFF, NaN as f32) is what
  made the symptom a deterministic NaN.
- **Routing near-ties look like kernel errors on unbiased synthetic files.** A
  sweep of the deepseek2 file with flat routing and no `exp_probs_b` showed
  isolated prompt lengths 1.1 to 2.4 RMS away from the CPU on Vulkan (both arms,
  Q8_0/Q5_0/Q4_K banks), with neighbours at 2e-2 to 7e-2; consistent with a
  routing flip, not verified. The tests use `FORCE_BIAS` or a routing margin.

### B147 — seam emitters against llama.cpp, 2026-11-12: fixed, capped, refused and left (2026-11-12)

Every graph emitter in `seam/runner.rs` was compared op by op with its llama.cpp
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
- **The MTP head's KV cache is not padded** (`mtp/mod.rs` allocates it
  directly), so on Metal its multi-row attention near the cache end takes a
  slower exact kernel. MTP is parked.
- **Only the decode tape's test observes a kernel being taken.** Route
  observation exists (`MetalBackend::dispatched_kernel_names`, plan 39 S1) and
  the tape test uses it; the static attention kernel a real device takes is
  still asserted by no test. The decision function is tested on Linux; plan 39's
  later slices add route assertions for the device's choice.
- `linear_q4k_mr` / `linear_q6k_mr` in `linear.metal` are dispatched by nothing
  (multi-row K-quants use the `_mrv` kernels); delete them.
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
  `elementwise_norms.metal`, most of `tests/parity.rs`, and
  `tests/kernel_names.rs`.

### B-MTP-UNPARK — what it takes to turn MTP back on (2026-12-08)

`mtp_enabled()` in `crates/infr-llama/src/mtp/mod.rs` returns `false`, so
`INFR_MTP=1` is ignored and the `Qwen3.5-*-MTP` files run the ordinary decode
path. The cause and the design are in
[`models/mtp.md`](models/mtp.md#mtp-is-parked-2026-07-31); this entry is the way
back: the gate in front of it, and the first bugs a re-enable hits.

- **Blocked on:** `mtp_spec_matches_target_only_greedy` in
  `crates/infr-llama/tests/cpu_backend.rs`, which is `#[ignore]`d and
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
- **Found by the 2026-11-12 read of `mtp/`** (`tests/cpu_backend.rs` still calls
  the public API):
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
(`streamed_prefill_gemm`, since folded into `adapter::quant_linear`,
`native_sg_choice`, `native_rm_choice`, the `native_gemm_fma.comp` body, the mmq
shader headers). Nothing was built or run by it. The `native_gemv_rm_v2` finding
was re-read at its site afterwards; the rest is the reviewer's account.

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
  ignored GPU test bodies in `recorder.rs`.

### B156 — pager survey leftovers: MoE touch costs, test-only GPU pager surface, MoE DRAM policy (2026-11-13)

Findings of the 2026-11-13 pager survey (`docs/plan/06-pager-eviction.md`, "What
the survey found") that are not fixed, each re-read at its site on 2026-11-13;
what is inference is said.

- **Split-path ids are not deduplicated.** On a small-m `MoeFfn` with an absent
  expert, `execute_paged_moe` (`adapter.rs`) downloads the router's ids buffer
  and passes all `rows × n_used` entries to `stage_and_window` as they are. A
  repeated expert is a same-batch VRAM hit (`moe_tier_parity`'s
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
- **infr-llama:** every graph emitter in `seam/runner.rs` against its llama.cpp
  builder; `seam/mod.rs`, `seam/model.rs`, `seam/sc.rs`, `seam/dsv4_plan.rs`,
  `qwen35.rs`; most of `mtp/`.
- **infr-cpu:** every kernel family in `kernels.rs` across its SIMD tiers
  against `ggml-quants.c`; `turbo.rs`; `pool.rs`.
- **infr-core:** `iquant_grids.rs` (compared with `ggml-common.h` by script,
  element by element) and `config/manifest.rs`.
- **infr-cli, infr-hub, infr-chat, infr-plat:** production code in full.
- **infr-metal:** `pcache_blob.rs`, `profile.rs`, `common.metal`, the weight
  decoders, the GEMV / GEMM bodies, the KV writers and dequant kernels, the
  attention kernels, the sampler stages, `moe.metal`, `rope_ffn.metal`,
  `embed_gather.metal`.

Still not read by any pass, stated as a gap:

- **Tests, mostly.** The test code was swept for specific patterns and partly
  read. Not read end to end: most of `infr-metal/tests/parity.rs` and
  `kernel_names.rs`; the non-ignored host tests in
  `infr-vulkan/tests/ gemm_bench.rs` and `moe_id_gemv_real_dims.rs`; most of
  `tests/synthetic_deepseek2.rs`; the bodies of the non-ignored `seam_op_parity`
  tests; the `#[cfg(test)]` modules of `seam/runner.rs`, `seam/weights.rs` and
  `recorder.rs`; `infr-hub/src/testhttp.rs`; `infr-plat`'s Windows-job native
  tests; the infr-server tests beyond a grep.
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
(`crates/infr-llama/src/seam/runner.rs`) no longer carries correctness: after
compiling the position-0 decode plan the runner asks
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
  - Deliberate limits: a value nested deeper than `tojson::NESTING_MAX` is
    refused where Python prints it, and minijinja refuses a string repeated past
    100,000,000 bytes (`MAX_REPEATED_STRING_LEN`).
- **llama.cpp departs from Python here, and infr follows Python** (from the same
  table, llama.cpp at `5676dfbe0`): bare `{{ none }}` and a list or dict printed
  bare come out empty or as concatenated items; `join` refuses non-strings;
  printf-style `| format` substitutes nothing (`'%s %s' | format(true, none)`
  prints `%s %s`); `none | default('d')` gives `d`; a float literal in exponent
  form (`1e16`) is refused; a small float prints as `0.0` in bare `{{ }}`,
  `join` and `str.format`; `1e16` prints `10000000000000000.0` bare; a string
  holding both quote kinds is repr'd in double quotes (Python: single quotes and
  `\'`), which shows in SmolLM3's `tool | string` for such a description.
- **`tojson` divergences kept on purpose.** Integers outside the signed 64-bit
  range: llama.cpp wraps them (`[18446744073709551615, 9223372036854775808]`
  prints `[-1, -9223372036854775808]`), infr prints the true values. The indent
  bound: `tojson(indent=2000)` renders in llama.cpp and is refused by infr
  (`TEMPLATE_WIDTH_MAX`, the guard against a template-sized allocation).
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
- **Variables.** infr always passes `tools` (null without tools) and
  `add_generation_prompt`; llama.cpp leaves `tools` out when there are none and
  `add_generation_prompt` out when false. Only Llama 3.2's template asks
  `tools is defined`, and it then sets `tools = none`, so it renders the same;
  rechecked by rendering a tool-less conversation with `tools` left out on the
  reference side through every cached template: all match.
- **Lexer edge cases, none copied.** Each was read in both lexers
  (`common/jinja/lexer.cpp`; minijinja 2.21.0 `src/compiler/lexer.rs`) and
  rendered through both engines. None is expected in a real chat template; every
  cached template starts with a tag and has no `\r`. Copying the first two would
  mean copying llama.cpp bugs.
  - **First text before the first tag.** llama.cpp's `lstrip_blocks` walk drops
    the template's first text when it reaches offset 0 over spaces or tabs, or
    when that text is a single character: `A{% if true %}B{% endif %}` and
    `A  {% if true %}B{% endif %}` render `B` there, `AB` and `A  B` in
    minijinja; `\n{% if true %}A{% endif %}` renders `A` there, `\nA` in
    minijinja.
  - **Unicode whitespace before a line-start tag.** minijinja strips it
    (`char::is_whitespace`); llama.cpp does not (byte-wise `isspace`):
    `A\n　{% if true %}B{% endif %}` renders `A\nB` in minijinja and keeps the
    U+3000 in llama.cpp.
  - **A lone `\r` line break.** llama.cpp turns `\r\n` and `\r` in the source
    into `\n` before lexing; minijinja keeps them and does not treat a lone `\r`
    as a line start for `lstrip_blocks`: `A\r  {% if true %}B{% endif %}`
    renders `A\nB` in llama.cpp and `A\r  B` in minijinja.
  - **`{%+` / `+%}`.** minijinja reads them (keep the whitespace at that tag);
    llama.cpp's lexer has no such case, and `test-chat-template` exited with no
    output on `{% if true +%}\nA{% endif %}` (minijinja: `\nA`).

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

### B166 — infr never adds a BOS outside the chat template, whatever `add_bos_token` says (2026-11-13)

**Tag:** chat · tokenizer · **Needs:** a decision on honouring `add_bos_token`

**The rule, read in the code:** nothing in infr reads
`tokenizer.ggml.add_bos_token`. `SeamModel::encode` calls
`Tokenizer::encode(text, false)`, which adds no special token, and `render_core`
(`crates/infr-chat/src/template.rs`) hands the BOS to the chat template only as
the `bos_token` variable. So a prompt starts with a BOS exactly when the
template writes one, for every model, and a raw prompt (no template) never gets
one. llama.cpp prepends the BOS whenever the file sets `add_bos_token`. There is
no ERNIE-specific rule in either engine; for ERNIE 4.5, infr matching the
reference is a consequence of that general policy, not of a check.

**What the reference wants for ERNIE 4.5:** Baidu's `tokenizer_config.json` for
ERNIE-4.5-0.3B-PT has `add_bos_token: false`, and the model card tokenizes the
chat render with `add_special_tokens=False`, so the reference input starts with
the template's own `<|begin_of_sentence|>` and no `<s>`. The unsloth 0.3B GGUF
sets `add_bos_token = true` (the 21B-A3B GGUF sets it `false`), so llama.cpp
prepends `<s>` on the 0.3B file: `llama-completion -sp` prints
`<s><|begin_of_sentence|> User: …`.

**It changes the output.** Measured 2026-11-13 on the CPU unless noted,
`--temp 0`, on the chat-rendered "What is the capital of France? Answer in one
paragraph.":

- llama.cpp F16 with its `<s>`: "The capital of France is Paris."
- llama.cpp F16 with `add_bos_token` overridden to false: "The capital of France
  is Paris. It is located in the heart of the country and is known for its rich
  history, cultural attractions, and international influence." infr F16 on the
  CPU and on Vulkan0 prints exactly this.
- llama.cpp Q4_K_M with its `<s>`: "France is the capital of France."
- llama.cpp Q4_K_M without it: "France is known for its rich history, culture,
  and political power. The capital of France is Paris. …"; infr Q4_K_M on the
  CPU and Vulkan0 starts the same and continues "… is Paris, which is located
  …".

So on this file infr follows the reference and llama.cpp does not. **The open
question is the general policy:** a model whose template omits `{{ bos_token }}`
and whose reference relies on the tokenizer adding it would lose its BOS in
infr. None of the cached families was checked for that. The options are to
honour `add_bos_token` (then this ERNIE file regresses to llama.cpp's behaviour
unless its flag is overridden), or to keep the template-only rule and record it
as deliberate.

**Related, not verified:** the same `tokenizer_config.json` has
`add_prefix_space: false`. The converter writes `add_space_prefix` from that key
(`Ernie4_5Model.set_vocab` in `conversion/ernie.py`), but the unsloth 0.3B GGUF
carries no `tokenizer.ggml.add_space_prefix`, so both llama.cpp and infr prefix
a space (the tokenizer test pins llama.cpp's ids). Whether the Hugging Face
tokenizer agrees was not checked.

Also seen, not a bug: `<|end_of_sentence|>`, which the template writes after
each assistant turn, is in neither engine's end-of-generation list. The 0.3B
model ends its turns with `</s>`, the declared EOS.

**Since then, raw `/v1/completions` honours the key** (`OaiRenderer::with_bos`
in `crates/infr-llama/src/chat/mod.rs`), so "nothing reads `add_bos_token`"
above holds only for chat and `infr run`. `with_bos` still differs from
llama.cpp's `llama_vocab::load` defaults: without the key it adds a BOS only for
`llama` (SentencePiece), where llama.cpp also defaults it on for the `llama-bpe`
group (Llama 3, Falcon3, LFM2, ...), `tekken`, `chameleon` and `bert`; and
llama.cpp forces it on for the `gemma4` pre-tokenizer even when the key says
`false`. Verified by reading `with_bos` (2026-12-07, tokenization review).

### B167 — CPU goldens the CI job does not run, and two near ties: SmolLM3 and ERNIE 4.5 0.3B Q4_K_M (2026-11-13)

**Tag:** tests · ci

The `cpu-goldens` CI job downloads Gemma 3 1B, Qwen3 0.6B and Qwen3.5 0.8B
(Q4_K_M) only, so these goldens run only on a machine that has their files. To
run one in CI: add its file to that job's download list, bump the cache key and
drop the `#[ignore]`; one hash serves every platform (`internals/math.md`). The
cost is cache space (B204).

- `cpu_golden_smollm3` (`#[ignore]`d): `unsloth/SmolLM3-3B-GGUF`
  `SmolLM3-3B-Q4_K_M.gguf`, about 1.9 GB. Its two 32-token hashes were captured
  on Windows only; 32 is the length the other goldens keep OS-stable, but no
  Linux run has confirmed it for this model. Plain `Op::Rope` (SmolLM3's path)
  is reached by no CI golden.
- `cpu_golden_ernie4_5` and `ernie4_5_tokenizes_as_llama_cpp` (`#[ignore]`d):
  `unsloth/ERNIE-4.5-0.3B-PT-GGUF` `ERNIE-4.5-0.3B-PT-Q4_K_M.gguf`, 240645600
  bytes. Hashes captured on Windows only.
- `cpu_golden_lfm3` and every LFM3 GPU test (model-gated):
  `LiquidAI/LFM3-1.7B-GGUF` `LFM3-1.7B-Q4_K_M.gguf`, 1099627808 bytes. Hashes
  captured on Windows only. The synthetic LFM3 tests (`synthetic_lfm3.rs`,
  `seam::runner`'s `lfm3_divergent_turn_matches_a_fresh_slot` /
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

**SmolLM3's France case is a near tie.** Against llama.cpp, measured 2026-11-13
on this Windows box, CPU, on identical prompt ids (llama.cpp's own 39-token
render, which infr's now matches byte for byte): the ocean case matches for all
32 tokens. The France case matches for 7 tokens
(`The capital of France is Paris.`); infr then ends the turn, and
`llama-completion` continues `Paris is a city known for …`. The 8th token is a
near tie between end-of-turn (128012) and ` Paris` (12366), and llama.cpp itself
picks differently depending on how it gets there:

| engine and path, over the same 46 ids                    | 128012 |  12366 | margin               |
| -------------------------------------------------------- | -----: | -----: | -------------------- |
| infr CPU prefill (raw logits)                            | 29.185 | 29.139 | end-of-turn by 0.047 |
| llama.cpp `llama-server` prefill (logprobs)              | −0.847 | −0.911 | end-of-turn by 0.064 |
| llama.cpp `llama-server` token-by-token decode (logprob) | −0.970 | −0.818 | ` Paris` by 0.152    |

A logprob difference is a logit difference, so the margins compare directly.
Third place is ` It` (1102) in every row, about 1 logit further down. infr's
decode path, the one the golden runs, was not dumped; it ends the turn. The infr
row came from `cpu_prefill_matches_llama_debug_dump` fed a hand-made token file
(`llama-debug` does not parse special tokens in `-p`) and an unrelated logits
file, so only its printed infr top-5 means anything, and that run fails the
test's comparison by construction. The golden is kept: the flip sits inside
llama.cpp's own prefill-versus-decode spread.

**ERNIE's ocean prompt is a near tie at Q4_K_M.**
`gpu_seam_matches_cpu_ernie4_5` (retired 2026-11-23 to
`gpu_seam_tolerance_ernie`, which holds the GPU's greedy tokens to the reference
only outside near ties; `docs/testing/gpu-tolerance.md`) ran the ocean prompt on
the F16 file (723955168 bytes) because on Q4_K_M it failed on both GPUs: after
"The ocean is a vast," the f32-activation CPU oracle (`generate_cpu_reference`)
picks " vast", while the Vulkan decode, infr's production CPU path and
llama.cpp's CPU pick " dynamic". Prefill logits at that token, measured
2026-11-13 (they reproduce the review's figures):

| path                         | " dynamic" (11290) | " vast" (12791) | top-1 by |
| ---------------------------- | -----------------: | --------------: | -------- |
| infr production CPU (int8)   |          16.520996 |       16.190592 | 0.330    |
| Vulkan0 prefill (7900 XTX)   |           16.47949 |       16.536148 | 0.057    |
| Vulkan1 prefill (integrated) |          16.530031 |       16.559702 | 0.030    |

The reference backend's own value is not exposed (no reference-mode prefill).
The docs on `SeamModel::generate_cpu_reference`, `seam_vulkan_matches_cpu`,
`CpuBackend::reference` and `generate_dense_cpu_mode` said the int8 activation
error is invisible at Q4_K and above; they now say it can flip a near tie.
`gpu_seam_matches_cpu_ernie4_5_q4_k_m` (retired the same day to the same case)
covered the Q4_K_M kernels on a prompt chosen for its margins instead. Its
9-token answer was clear by at least 1.46 on every path, which also made it
blind to a Vulkan rope base off by 1000x (the 32-token F16 case caught that
one); it did catch a halved attention scale. Neither red path has been shown
again on `gpu_seam_tolerance_ernie`.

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

- **Qwen3-1.7B pp512**: the per-op breakdown, and LFM3-1.7B's window in the same
  profile, are in `perf/cpu.md`.
- **Attention.** Single-threaded on a Qwen3 pp512 layer (34.49 ms): taking the
  `exp` out left 32.62 ms, taking the PV accumulation out as well left 20.37 ms,
  so the q·k dots and their bookkeeping are about 60% and PV about a third
  (measured with the PV chunking in place, which changed nothing and was
  declined). A register-blocked q·k tile (several queries against several keys,
  each dot keeping `dot`'s eight-lane FMA order so the result stays
  bit-identical) is the untried next step; what did not help is in
  `perf/cpu.md`, "Considered and declined, prefill and thread placement".
- **Decode**: Qwen3-1.7B's tg128 against llama.cpp, and the single-threaded
  comparison, are in `perf/cpu.md`. The gap is in scaling past 8 threads; not
  profiled further. Candidates: the per-op handoff (about 480 ops per token),
  the serial ops between the GEMVs, and the activation quantization the q/k/v
  and gate/up Linears each redo on the same input (`quantize_q8` measured 1.27
  us per 2048-element row, so at most a fraction of a millisecond per token).
- **A fresh process's first forward pays the mmap page-in**: about 3 s on
  Qwen3-1.7B whatever the thread count (single-thread pp512's first rep is in
  `perf/cpu.md`; 16 threads, pp64 first rep 20.18 t/s against 1076.55-1096.52),
  so the soft faults serialize. `infr bench` pp runs no longer show it (the
  warmup is the timed prompt itself; Qwen3-30B-A3B's first pp512 rep 417.37
  against 415.36-418.04), but a real first request does. The CPU bench's warmup
  is now a whole timed rep, so a MoE model's first tg rep no longer pays for
  experts the one-token warmup never routed to (Qwen3-30B-A3B tg64 reps 3.68,
  26.24, 25.24 and 3.66, 27.58, 27.68 before; 26.53, 27.02, 27.20 and 27.32,
  27.43, 27.17 after). Windows gets no `WillNeed` hint (the `madvise` in
  `Gguf::map_and_parse` is `cfg(unix)`); whether `PrefetchVirtualMemory` maps
  pages in or only reads them into the standby list (the file is already cached
  on a re-run, so the second would not help) was not tested.
- **Thread placement is Windows only.** The spin pool's threads select CPU sets
  naming one logical processor per allowed core
  (`infr_plat::cpu::spread_placement`) when they fit one per core. Linux and
  macOS have no placement in `infr_plat::cpu`, so the OS places the pool there;
  whether Linux has the same SMT placement problem was not measured (B76). Under
  a restricted affinity the placement stays inside it: `start /affinity 5` ran
  Qwen3-1.7B on two threads, logical processors 0 and 2 at 98.46-100% and 1, 3
  and 30 at 0-5.97% (`typeperf`). Not measured or not verified:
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

**Considered and declined (2026-11-15):** recorded in `docs/perf/cpu.md`,
"Considered and declined, prefill and thread placement".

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
`expert_gemm_range` on both builds) and making `factor_block`'s hot arms as
cheap as the hand-written ones, then deleting the four copies.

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
  `kernels.cpu.repack_mb` (default 4096 MiB) and never evicted, so an idle model
  holds up to that much; before, it was freed at the end of each request.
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

- `cargo test (ubuntu/macos/windows)` (`cargo nextest run --workspace`):
  `linear_prefill_matches_the_single_token_kernels_bitwise` (lib.rs) and
  `expert_gemm_range_matches_the_single_token_kernels_bitwise` (moe.rs) run on
  every host and compare whatever route it takes against the single-token
  kernels, on both sides of `repack::packed_min_tokens`. The packed-only tests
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

**Swept 2026-12-02** (`infr compare --sweep`, RX 7900 XTX under Mesa RADV
26.3.1, llama.cpp `89a6a470` with `-DGGML_VULKAN=ON`, `build-vulkan` in
`ref/llama.cpp`, static, r=3): the dense models are ahead — pp512 1.28x on
Qwen3-1.7B Q4_K_M and 1.07x on Qwen3-8B Q6_K, tg128 1.02x and 1.04x, tg64@d4096
1.09x and 1.04x, pp4@d4096 1.42x and 1.39x; Qwen3-0.6B is 1.48x on pp512 but
**0.92x on tg128**. The MoE model is behind on every ar-shaped metric:
Qwen3-30B-A3B Q4_K_M pp512 3921 against 4192 (**0.94x**), tg128 217 against 243
(**0.90x**), tg64@d4096 184 against 200 (**0.92x**), pp4@d4096 1.02x. This is
the RADV column of the gap this entry describes; the paragraphs below are the
AMD Windows driver's, and the experts' int8 prefill tier the Windows driver runs
is off here (B231 measured it losing 7.5-11.5% under RADV), which is the first
difference to explain in the prefill row.

Measured on the RX 7900 XTX with the AMD Windows driver (not RADV), pp512 / tg,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1` against llama.cpp `5676dfbe0`'s
`GGML_VK_PERF_LOGGER=1`, after the Q6_K expert GEMM, split-K window, router
top-k and router GEMV fixes. ERNIE-4.5-21B-A3B Q4_K_M pp512 device time is 157.5
ms against llama.cpp's 129.4 ms; what is left, largest first:

- **Dense K-quant prefill now runs on int8 coopmat (2026-11-15, CHANGELOG); what
  that slice left:**
  - The GEMM is gated on the AMD proprietary driver (`i8cm_kq_ready`). RADV
    RDNA3/RDNA4 was not measured; the old Q8_0 int8 kernel lost to f16 there
    (`docs/perf/playbook.md`), but that kernel staged a 16-column tile per
    workgroup and is not evidence about this one. Measure there before widening.
    **Measured on RDNA3 RADV 2026-12-02 (B231): the tier arms and passes its
    parity there, and it loses prefill — 11.5% on Qwen3-1.7B Q4_K_M, 7.5% on
    Qwen3-8B Q6_K — so it is not widened to RADV.**
  - Q8_0, Q4_0/Q5_0/Q4_1/Q5_1, IQ4_NL/IQ4_XS, MXFP4 and Q3_K prefill still
    dequantize into `native_gemm_warp_*`; llama.cpp runs all of them on the same
    int8 coopmat MMQ on RDNA3. Each is a weight decode in `prefetch` /
    `store_to_shared` of `native_gemm_i8cm_kq.comp` plus a build; the existing
    `native_gemm_i8cm_q8_0.comp` measurement kernel would then be redundant.
  - The MoE expert GEMMs (`native_gemm_mmq_q4k_xp` and siblings, dp4a) do not
    use it; the streamed dense path does since 2026-11-15
    (`internals/disk-streaming.md` §9, step 4). llama.cpp's
    `matmul_id_subgroup_q4_k_q8_1` is the expert analogue.
  - Tiles: two (`I8cmTile::L` 128x128, `M` 64x64) chosen by grid fill
    (`i8cm_kq_choice`). Forcing one tile everywhere on Qwen3-1.7B pp512: the
    fused gate/up 417.1 us (L) against 491.6 us (M); the 2048-wide projections
    103.6 against 101.5 us; `ffn_down` 347.6 / 304.7 against 354.7 / 298.8 us
    (Q6_K / Q4_K); the 1024-wide K/V 101.4 against 64.2 us. No split-K variant;
    no tile between the two was tried.
  - Precision: B192 has the measured cost on real text.
  - The gate is `DriverId::AMD_PROPRIETARY`, which Linux AMDGPU-PRO reports too;
    only the Windows driver was measured. On those devices the int8
    accumulator-layout probe (`verify_i8_coopmat_layout`) now runs at init by
    default, where it used to run only under `INFR_I8_COOPMAT=1`; a failure logs
    an error and leaves the int8 GEMMs off.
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
- **Decode, like for like (2026-12-01).** Those decode figures came from infr
  decoding the model's own tokens. Since `infr bench` decodes llama-bench's
  random ids (`docs/perf/benchmarking.md`), the gap still stands: Qwen3-30B-A3B
  tg64 d0 on the XTX is 165.0 against 202.7 (−18.6%), and ERNIE on the RX 9060
  XT under RADV is in `perf/vulkan-long-context.md`, "ERNIE re-measured" (three
  alternated rounds, main `440c828e`). The per-op parity above says the
  remainder is outside the expert GEMVs: profile a whole decode token against
  llama.cpp's, host and submit side included, before choosing a kernel.

**Paged decode throughput** is no longer here: the early-submit cadence
(`paging.early_submit`) replaced the overlap the accidental watchdog split used
to give, and the measured breakdown of a paged decode step and the larger
options it points to are in `docs/plan/06-pager-eviction.md` ("A paged decode
step, host and GPU" and step 5). What that slice found and left is B185.

**Not re-measured:** the README / `docs/perf/results.md` table, which is a RADV
snapshot; nothing here was run on RADV.

### B185 — what the paged early-submit slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding `paging.early_submit` (`adapter::EarlySubmit`); the
measurements are in `docs/plan/06-pager-eviction.md`, "A paged decode step, host
and GPU".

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
  139.8, 139.1 t/s, interleaved). There every MoE layer drains the queue for its
  router ids, the segment between drains is about 28 dispatches, and a cut costs
  12-18 µs of host time (a submit, a fence, a timestamp query pool, a new
  command buffer) against little recording left to hide. Qwen3-30B-A3B gains on
  the same path (116.1, 117.5 → 120.5, 120.3). That configuration needs a decode
  with no prefill (a prefill of 48 or more tokens makes every layer resident at
  that budget and takes the inline path), so it was left; a cadence that does
  not restart after a drain is the obvious variant to measure.
- **`seed_barrier` at an early cut could not be shown to matter here.**
  Commenting it out left `paged_early_submit` and its bit-identity checks green
  on the RX 7900 XTX (three runs): the AMD Windows driver evidently serializes
  submits on the queue. The barrier stays (it is what the Vulkan spec requires),
  but the tests do not prove it on this hardware; RADV or another vendor might.
- **Considered and declined:** busy-polling the fence instead of
  `vkQueueWaitIdle` at the per-layer router drain (`sync_stream`) — 75.1-76.0
  against 80.9-81.7 t/s on Qwen3-30B-A3B at `paging.cache=4g paging.dram=12g`;
  and splitting an expert's staging memcpy across the rayon pool
  (`par_copy_to_mapped` at 256 KiB chunks instead of 4 MiB) — 62.2-62.5 against
  81.4-81.8 t/s. The single-thread copy into the ReBAR ring already runs near
  the PCIe link rate. Also declined: carrying the early cadence on across a
  staging-ring rotation (`rotate_stream` leaves the GPU busy, unlike a drain),
  which was 1-2% slower on the evicting Qwen3-30B-A3B decode and level on dense
  streaming; figures in plan 06 next to the fixed-count variant. Why starting
  over wins there was not measured.
- **ERNIE's paged decode after a prefill starts with a burst of misses.** At
  `paging.cache=4g paging.dram=12g -d 365`, a 64-forward window right after the
  prefill averaged 21.6 ms per forward (11.6 ms of it staging), later windows
  7.1-7.2 ms: the prefill sweep evicts the decode hot set and decode pays to
  refill it. `tg128` (88-90 t/s) averages over both. A policy question for step
  3 of the eviction plan.
- **Paged decode with no prefill at `paging.cache=4g` is far below the same
  budget after a prefill** (Qwen3-30B-A3B 50-52 t/s at `-d 0` against 82 at
  `-d 365`). Not investigated. A guess, unchecked: the host tier starts empty,
  so the decode reads its misses from disk until it fills.

### B186 — what the MoE fill slice found and left (2026-11-14)

**Tag:** vulkan · perf · paging · **Blocked on:** nothing

Found while adding fills (`MoePagerSession::request_fills`, `stage_ready_fills`,
the drain arm of `adapter::execute_paged_moe`); the measurements are in
`docs/plan/06-pager-eviction.md`, "Filling a cache that holds the model".

- **A short decode from no prefill still pays for the fill reads.** At
  `paging.cache=20g`, tg128 with no prefill is about 3% below the build without
  fills on Qwen3-30B-A3B and 2% on ERNIE (plan 06 has the interleaved figures;
  the first fill build was 6% and 5% below), and the A/B there pins it on the
  reader's file reads themselves: with the read replaced by a 2 ms sleep and
  everything else unchanged (staging, copies, partial residency) the forwards
  ran at the no-fill rate, and with `paging.stats` the decode made no demand
  miss in either timed rep, so the reads are not delaying routed misses on the
  shared handle either. (The sleep run filled garbage, so its tokens differed; a
  decode step's time depends on its tokens only through routing, and that run
  missed 25 experts in its second 128 forwards and none in its third, by a
  temporary print.) What in the reads slows the forward was not found: CPU or
  cache interference of the kernel's buffered-read copy, interrupts, or the file
  cache are all unchecked guesses. Two things to try, both outside the fill
  code: a file handle of the reader's own opened for overlapped or unbuffered
  I/O (`FileBlockIo` reads through one synchronous handle, B35), and reading a
  run of a bank's adjacent experts in one call (`HostPager::read` reads one
  block).
- **Fill throughput is the reader's, and it is slow.** One background thread
  reads one expert at a time; an expert no token routed to was never read, so it
  comes off the drive cold. Timed with a temporary print in the reader on
  Qwen3-30B-A3B (`paging.cache=20g`, default DRAM tier): 1.3-6.1 ms per 0.9 MB
  expert, with stalls of 48-200 ms. More reads in flight would shorten that,
  under the same handle caveat as above.
- **Only a cache that holds every expert fills.** A budget that holds most of
  the model (ERNIE at `paging.cache=10g` holds its routed set, not every expert)
  never fills and keeps the readbacks. Filling there would need a policy for
  which free slots a fill may take without starving a later routed miss; not
  designed. The GPU-side LUT with a miss flag and redo (plan 06, step 5) is the
  general answer for those budgets.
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
- **Tried and declined**, each against interleaved runs of the build without
  fills (figures in plan 06): the forward copying each read expert from a host
  buffer into the staging ring (the first version of this slice); the reader
  reading straight into a ReBAR staging buffer (the forward's copy is gone, but
  the reader's writes cross the bus; no faster than host memory, and it takes
  VRAM outside the cache budget); submitting the fill copies on their own right
  after the drain (about 50 us of host time per submission on the critical path,
  measured with a temporary timer); copies without the arena barriers around
  them; one fill per drain; throttling the reader's writes to 64 KiB per 20 us.
  None closed the gap the reads leave. From the first version: fills read
  synchronously in the forward (bounded at 128 MiB per forward, `infr run`
  decode fell from 5.6 to 2.5 tok/s; at 2 ms, bench tg128 85.3-85.9 t/s); a
  reader with no demand gate (`infr run` decode 6.8 to 4.7 tok/s); gating per
  call rather than per layer's forward (5.6 tok/s). Single runs, CPU load not
  recorded for those three.
- **`infr run` at `paging.cache=20g` prefills a 9-token prompt in about 6.7 s**
  (Qwen3-30B-A3B, before and after this change alike). Not investigated; likely
  the same cold reads as B185's last item.
- **`infr-vulkan/src/pager.rs` grew by the fill machinery** (`FillReader`,
  `FillQueue`, `FillMemory`, `Fills`, and `MoePagerSession`'s `request_fills`,
  `stage_ready_fills`, `fills_copied`, `end_forward`), which is a seam of its
  own: a `pager::fill` child module could hold all of it, the session methods as
  an `impl` block there. Not split in this slice, which was scoped to the
  existing files.
- **Not verified:** a model whose expert pools mix slot sizes (UD quants), where
  one role's pool can hold every expert and another's cannot — such layers never
  fill, by `MoePagerSession::fills_layer`, but no test runs one. Throughput was
  measured on the RX 7900 XTX only; the integrated GPU ran the fill tests for
  correctness, not for speed.
- **Test gaps:** no test kills the reader inside a session or a forward (the
  dead-reader path is tested on `FillReader` alone, in `pager.rs`), and
  concurrent forwards on one backend were not reviewed against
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
  `seam_op_parity.rs`'s `gpu()` goes through `infr_testkit::gpu_or_skip`, which
  panics when `INFR_DEV` names a Vulkan device or `INFR_FORCE_WAVE64` is set;
  otherwise it returns `None` when no Vulkan device opens and every case returns
  early as a pass, with nothing on stderr; `synthetic_lfm3_vulkan_matches_cpu`
  and the other `prefill_logits_vulkan` tests fail instead. A run on a GPU-less
  box therefore reports the parity cases green. Printing the skip on the
  harness's stderr (as `with_chain_vulkan` does) would at least show it; making
  an explicit `--run-ignored` run fail without a device is the stronger option.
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

### B190 — `seam/runner.rs` keeps growing with no seam (2026-11-14)

**Tag:** maintainability · seam

`crates/infr-llama/src/seam/runner.rs` is one file holding the whole
`generate_dense_backend` (one function spanning most of the file) and its test
module. Every new arch adds a mixer arm to the graph build and a rule to the
session start, so each port makes the function longer and every review of it
reads all of it. The seams it already has, each nameable and testable alone:

- **Session start** — the `start` computation: prefix reuse, the recurrent-state
  rules (extend, resume from the snapshot, zero), `ring_keeps` and the
  fallbacks. Pure over `cached`, `written_end`, the snapshot length and the ring
  geometry, so it could be a function with unit tests rather than a block
  reached only through whole generations.
- **Mixer emits** — the `MixerW::Attn` / `DeltaNet` / `ShortConv` / `Mla` /
  `Dsv4` arms of the per-layer build, one module each.
- **Weight loading** — the `wload` sequence and its `wpush` mirror, which must
  stay in the same order (one module would put the two side by side).
- **The decode loop** — chain, per-token and replay paths.
- **The tests** — `mod tests` as `seam/runner/tests.rs`.

Not started: a move-only split first, then behaviour changes in their own
commits.

### B193 — what float dense streaming left (2026-11-15)

**Tag:** streaming · plan 05 · **Blocked on:** nothing; each is its own slice

What dense streaming still lacks after phase 08's steps 0 to 4 and 6; the record
is `docs/internals/disk-streaming.md` §9.

- **Step 5, Linear+Add fused for streamed weights**, f16 pairs included:
  `unfuse_streamed_adds` (adapter) drops the fusion in the static path and the
  replay though `Recorder::linear_add_at` and its native and mmv variants take
  an address. Bar: token-identical to resident on a holds-all budget and on an
  evicting one, no regression on B36's Qwen3-14B evicting shape.
- **Step 7, only if a gap remains after step 5:** early submit off for the
  static forwards of a session that holds every block, decided by measurement;
  same bar.
- **Not known:** what a barrier that names the transfer stage costs on the AMD
  driver, apart from the per-forward totals; whether address-taking variants
  exist for the multi-weight GEMV route of other vendors' drivers; B36's
  Qwen3-14B evicting shape, not re-measured (the session was held to models
  under 4 GB; a multi-chunk prompt on an evicting cache still runs layer-major,
  so step 1 does not touch it, and step 2 removes barriers only on hits).
- **The resident footprint misprices some load-time widenings.**
  `weights::tensor_resident_bytes` counts most dtypes at file bytes (`I2S` and
  `Exl3` aside), but `wload` widens f16/bf16 depthwise conv kernels, deepseek2's
  quantised `attn_k_b`/`attn_v_b` and bf16/f16 `.bias` or norm weights from a
  safetensors directory to f32. Small tensors; the estimate is low by the
  difference.
- **The MTP head's norm widening is unverified at run time.**
  `upload_mtp_head_bufs` (`mtp/mod.rs`) widens a non-F32 norm; only the name
  matcher (`the_norm_matcher_takes_exactly_the_listed_norm_tensors`) is tested.
  Needs a qwen35 MTP GGUF with F16 norms on a GPU backend.
- **The norm guard cannot name the file tensor.**
  `infr_core::graph::check_norm_weights_f32` reports "tensor 17" because `wpush`
  (`seam/runner.rs`) declares weights with no label; label them there or carry
  the name in `wspecs`, whose hand-pushed entries for the globals would need
  names too. The loader widens every norm, so the guard is a backstop.
- **Replayed streamed decode steps count no pager hits.** No `stage` call, so
  `paging.stats` omits a session's decode; crediting hits needs a counter-only
  entry point on `infr_core::pager::Pager`.
- **Streamed quantised Linears skip four opt-in tiers** (`gemm.cm8`,
  `gemm_f8cm.enabled`, `gemm.i8_coopmat_q8`, `gemm_bf16cm.enabled`) because
  their dispatches bind the resident buffer, so with one on the output is not
  bit-identical to resident (on the default configuration no route differs).
  `_cm8` and BF16CM already compile under `-DSTREAMED` (`native_gemm_warp`'s
  arena reads); `dead_streamed_twin` in `build.rs` drops their twins only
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
  (`adapter::execute_paged_moe`); applying the copies-only rule there is a
  possible later step, not measured.
- **The arena-barrier and replay ordering are checked by output only.** A
  working syncval recipe, checked against `INFR_NOBARRIER`, is still to find.
  Evidence: `docs/internals/disk-streaming.md` §9.
- **Streamed replay under `serve --parallel` rests on the step baton.** A new
  execute site added without the baton would break it silently; nothing checks
  it mechanically. Evidence: `docs/internals/disk-streaming.md` §9.
- **The placement epoch is global to the session.** A placement of a block no
  recording reads still forces a re-record per sequence; a per-block check would
  remove it. Only matters while blocks are first placed.
- **A session whose cache holds every block still reserves the layer-major
  activation** (`stream_layer_major_bytes` / `layer_major_act_bytes` in
  `seam/mod.rs`, `ctx * n_embd * 4` bytes), which can keep a borderline budget
  from holding every block. Not measured.
- **Not verified:** a slot placed past 4 GiB of an arena (no test allocates
  one); an f16 or f32 model larger than VRAM under AUTO placement (the f32
  pricing fix is unit-tested only); an f16 `w_off` (refused, as resident); the
  Metal backend (no pager).

### B194 — the Qwen3-30B-A3B tests take host RAM low on the discrete GPU too (2026-11-15)

**Tag:** test suite · host memory · **Blocked on:** nothing

The integrated-GPU half is done: `cpu_backend`'s `resident_room` /
`need_resident_room!` skip a test that would hold a multi-GB model on a
unified-memory device unless `UNIFIED_RESIDENT_FACTOR` times the GGUF size plus
the margin `unified_host_margin` gives (`tests/support/hostroom.rs`) is
available (`docs/setup.md` has the rule).

**The discrete-GPU cause was measured and fixed (2026-11-16).** A resident load
on `Vulkan0` kept every mapped page the upload read in the process working set
for as long as the model was loaded; on Windows those count as in use, not as
standby. Measured with `typeperf` on an `infr serve` process (load, an 800-token
prompt with 600 generated tokens, 8 s idle): working set minus its private part
was 1.01 to 1.04 times the file (LFM3-1.7B F16 3.47 GB: 3351 MiB; SmolLM3-3B
Q4_K_M 1.92 GB: 1886 MiB; Qwen3-1.7B Q4_K_M 1.11 GB: 1100 MiB), the private
working set only 0.22 to 0.26 GB, and it held through prefill, decode and idle.
`paging.release_uploaded` (default on) now releases each resident weight's
mapped pages after its upload (`TensorBytes::release_resident`,
`infr_plat::mem::release_mapped`), and the same runs keep about 50 MiB mapped:
available memory falls 0.33 GB instead of 3.6 GB for the F16 file. Re-run on
`Vulkan0` at `9bc928cb` (2026-11-16): the filter
`(test(gpu_seam) | test(paged)) & (test(moe) | test(ernie))` with
`--run-ignored all --test-threads 1` passed 15 of 15, the Qwen3-30B-A3B and
ERNIE-4.5-21B-A3B tests among them, and available memory sampled every 2 s over
the whole run never fell below 24821 MiB. Only the minimum over the run was
recorded, not a figure per test.

What remains:

- **Commit charge is still about the model's size.** `Private Bytes` of the same
  serve processes was 1.9 GB (Qwen3-1.7B), 2.7 GB (SmolLM3) and 4.1 GB (LFM3
  F16) with a private working set of about 0.24 GB in each, with or without the
  release, so it is committed but not resident: most likely the driver's commit
  for the device-local weight allocations. It does not lower available memory,
  but it counts against the commit limit, which is what B75's `os error 1455`
  (paging file too small) runs out of. Not investigated further.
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

- **`SpecMetalChat` ignores a request's `temperature`, `seed` and penalties
  without a word.** `SeamModel::generate_metal_spec` decodes on the process
  sampler; since `44aef85b` it takes `req`, but reads only its cancel latch and
  tail flush. Fix: reject or log a request with `temperature > 0`. Needs macOS
  to run. The parked MTP paths share the gap (`B-MTP-UNPARK`).
- **What is left of `logit_bias`, `min_p`, `logprobs` and `n`.** `infr serve`
  now applies `logit_bias` (in `Penalties::apply`, ahead of the penalties) and
  `min_p` (in `truncated_softmax`) on the dense seam decode loop, answers
  `n > 1` with a 400, and returns `logprobs` (B-SERVE-COMPLETIONS-LOGPROBS).
  Still open: DiffusionGemma's denoise sampler and `SpecMetalChat` apply
  neither, and now refuse a request carrying either (`refuse_seam_only_fields`,
  a 400) — applying them there is separate work, and both still ignore the
  penalties without a word; the parked MTP paths read only the process sampler;
  `infr run` has no `--min-p`, which needs a `sampling.min_p` config key, its
  env and manifest entries and the flag, and the GGUF's `general.sampling.min_p`
  is still ignored (see `unapplied_sampling_keys`). Returning several choices is
  feature work nobody has asked for. `sample_from_dist` (MTP's draw over
  `truncated_dist`, id order when `top_p` is 1) keeps the zero-draw shape
  `sample_logits` was fixed for: a uniform of exactly 0 takes the lowest id with
  any mass. `top_k` is still typed `Option<i64>`, so `"top_k": 40.0` or a string
  is a body-parse 400 that names no parameter, where `n` and `top_logprobs` now
  name theirs. The `SpecMetalChat` refusal compiles only on macOS and has not
  been built or run. B137 records what JSON mode (`response_format`) left.
- **MTP's `residual_dist` is quadratic in the support.** `dist_prob` is a linear
  search and `residual_dist` (`seam/model.rs`) calls it per entry, so two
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

### B196 — pull requests compile nothing for x86_64 macOS (2026-11-16)

**Tag:** ci coverage · **Blocked on:** a decision on runner cost

`dist` packages five targets but skips pull requests, and the table in
`docs/testing/ci-matrix.md` (§ Release targets on pull requests) lists what
compiles each one there instead. `x86_64-apple-darwin` is the one with nothing:
the `macos-15` runners are Apple Silicon, so `clippy`, `test` and `test-macos`
all build `aarch64-apple-darwin`, and `metal-check` cross-lints that same triple
from Linux. A break confined to x86_64 macOS (an x86_64 SIMD arm gated on
`target_os = "macos"`, a `MACOSX_DEPLOYMENT_TARGET = 10.15` API floor) is found
by the packaging leg on `main` after merge, as issue #93 was on aarch64 Linux
before `linux-arm-check`.

Options, none tried:

- **`cargo check --target x86_64-apple-darwin` on a `macos-15` runner.** Xcode's
  clang builds both arches, so the C/C++ build scripts (`ring`, `onig_sys`)
  should work with no extra toolchain; this is a guess, not run. Costs a macOS
  runner, the highest billing multiplier, for one check step.
- **Add `x86_64-apple-darwin` to `metal-check`'s Linux cross-lint.** Cheap, and
  the nine crates it covers include `infr-cpu`, which holds most of the
  `target_arch` code, but it leaves out `infr-llama`, `infr-hub`, `infr-chat`,
  `infr-engine`, `infr-server` and `infr-cli`, whose C/C++ dependencies need an
  Apple SDK.
- **Leave it.** x86_64 macOS shares `c_char` signedness with x86_64 Linux, which
  `clippy` and `test` cover, and no `cfg` in `crates/` combines
  `target_os = "macos"` with `x86_64` today, so the class of break this misses
  is narrower than the aarch64 Linux one was.

Separately, `linux-arm-check` runs `check`, not `clippy`. Nothing is lost by
that today: `crates/` has no `target_arch = "aarch64"` cfg, so aarch64 Linux
compiles the same code paths that `clippy` lints on x86_64 Linux and aarch64
macOS. The first aarch64-only arm would be linted nowhere; switching the job to
`cargo-zigbuild clippy` would then cover it at about the same cost.

### B198 — tests creating a temp file on Windows now and then get "Access is denied" (2026-11-17)

**Tag:** tests · **Kind:** fix landed, not yet seen to hold

Recorded in `docs/testing/ci-matrix.md`, "Temp files on Windows".

**Not covered:** code that builds a path under `std::env::temp_dir()` by hand,
among them `infr-cli`'s `main.rs` sampling and bench scratch files,
`infr-core`'s `kernel_cache` tests, `infr-llama`'s `hf_safetensors`
`synthetic_dir`, `infr-testkit`'s `TempGguf`, the tolerance oracle's refcache
support, `infr-metal`'s `tests/pcache.rs` and `infr-cpu`'s op-hash files
(`grep -rn 'env::temp_dir()' crates` lists every one). None has been seen to
flake; wrap one in `retry_denied` only if it does. Never reproduced, so a green
run says little: if the failure comes back, it now comes after the last attempt,
which says the denial outlasts the backoff, and the next step is a test-owned
directory per test binary.

### B200 — what the CPU `Op::Linear` row-count identity slice left (2026-11-17)

**Tag:** tests · cpu · **Kind:** coverage gaps and recorded behaviour

`tests/linear_batch_identity.rs` holds every weight dtype's prefill `Op::Linear`
(F32, F16, BF16 and every `WEIGHT_QUANTS` format) to its one-row bits and to an
f64 reference under a bound derived from the int8 activation quantizer;
`kernels::batch_tier_tests` does the same for each x86_64 tier pairing. Q5_0 was
the one dtype that differed until its one row moved onto the int8 kernel
(`docs/internals/cpu-activations.md`, "Q5_0 at one row: int8 activations over
f32"). What it left:

- **Paths no switch reaches.** The kernel tier is chosen by runtime feature
  detection; `Op::Linear` has no config knob for it, so the op-level test runs
  only the host's own tiers (the kernel test covers the other x86_64 pairings).
  There are no NEON kernels: aarch64 runs the scalar ones, which macOS CI runs
  through both tests. `kernels.cpu.repack_mb` does not reach `Op::Linear` (its
  packed GEMM packs each call into scratch; the repack cache serves `Op::MoeFfn`
  only), so it is not a route to force here. `Op::Linear` has no bias; a bias is
  a separate op and was not part of this check.
- **What the int8 activation quantizer does at the edges** (`quantize_q8`,
  `quantize_q8_32`), the same on every route, so not a row-count difference: a
  block whose largest magnitude is so small that `127 / max` overflows (around
  3.7e-37 and below) gives every nonzero value the full code, an error of up to
  that maximum where the bound elsewhere is half a step; a NaN is dropped to
  code 0 (the f32 dtypes propagate it); an infinity sets the block scale to
  infinity and its codes to 0, so the block contributes NaN. Neither NaN nor
  infinity has a defined result there, so the identity tests do not feed them.
- **Not reviewed:** `Op::MoeFfn`'s row-count behaviour beyond what the V4
  fixtures pin (its int8 switch is documented in
  `docs/models/deepseek-v4-prefill.md`), and the paged-weights route into
  `Op::Linear`, which reads the same bytes through another path.

### B202 — what the `infr_core::math` migration (`internals/math.md`, S2) left (2026-11-17)

**Tag:** cpu · determinism · math

- **Decision for the owner: `silu(-inf)` and `gelu_tanh(-inf)` are NaN.** The
  helpers reproduce the expressions the call sites always wrote,
  `x / (1 + e^-x)` (`-inf/inf`) and `0.5 x (1 + tanh(...))` (`-inf * 0`), so the
  migration changed no special value. The mathematical limits are 0 and `-0`.
  Returning them would touch every SiLU/GELU activation (`act_slice`, the gated
  norms, the short convolution, Metal's `act_fn`, the Diffusion-Gemma
  self-conditioning GELU) and needs the special-value tables in
  `docs/internals/math.md` and `helper_special_values` changed; an `-inf`
  activation input is already a broken forward, so the gain is only that it
  would not turn into NaN there. The GPU shaders compute their own and were not
  checked.
- **`powf` is correctly rounded on every input tested, not proven** (see
  `docs/internals/math.md`). Its production uses are RoPE's frequencies
  (`rope_freqs`, once per op) and the pager's Zipf shape; a proof needs a
  worst-case search over the pairs RoPE uses at least.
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
- **What the S2 review checked only by reading.** The reviewer compared the
  branch op hash for op hash against a control (`origin/main` with every
  platform call rewritten one for one to scalar `infr_core::math`) across seven
  model families and the synthetic oracles. These paths were read but no run
  exercised them: `Op::Softcap`, the `Op::Softmax` op, `ArgmaxProb` and MTP,
  `MoeSharedExpertAdd`, diffusion and self-conditioning. The Metal backend's
  host math was compiled for aarch64, never run.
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
  old form returned an empty result; the only producer (`runner.rs`) passes the
  batch size, and no zero-batch path was found.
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
   their speed against scalar (`kbench:` lines); the `cpu-bench-macos` job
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
    `linux-arm-check` (`save-if` on `main`) and `cpu-bench-macos` (never). A
    pull request's entry is readable only by that pull request, so each can
    evict a `main` entry every later run would have used;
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
- **Windows has run none of the MoE gate:** the row, the gate test, the
  own-routing check and the planted bugs are RADV only.
- **A paged MoE model cannot be forced:** `execute_paged_moe` refuses
  `expert_ids`.
- **`Op::MoeRoute` repeats the router dispatch choice** at four sites in
  `crates/infr-vulkan/src/adapter.rs` (the `Op::MoeRoute` arm, the batched and
  small-m branches of `Op::MoeFfn`, `execute_paged_moe`); one helper would end
  the drift risk. The one guard,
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
  the f32-operand path measures 7.14e-4 (B231: no tuning row matches RADV).
  Option: run a prefill's first positions through f32-operand kernels; a handful
  of rows is not reliably enough, it costs short-prompt prefill speed, and its
  size needs the first-rows curve on a GPU and more than one prompt. Also not
  done: the split-K builds against a host model, and a planted bug that lives
  only in a cooperative-matrix GEMM.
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

- **Lost with the retired tests:** a 48-token generation (the longest is now
  33), the text hash through detokenization, and the red paths shown on the old
  tests (a rope base cut 1000x, a halved attention scale, LFM3's history
  rebuild).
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
  with the greedy check in them (RADV only so far).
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

`crates/infr-vulkan/src/tuning/table.toml` has MESA_RADV rows for both RDNA4
cards and each card's `device.llc_bytes` (the RDNA2 iGPU's rows are
AMD_PROPRIETARY); on RDNA3 under RADV only `attn_flash.row_own`
(`radv-rdna3-flash-row-own`), `attn_flash.sg_rows` (`radv-rdna3-flash-sg-rows`),
`exl3_mmv.fuse_had` (`radv-rdna3-exl3-fuse-had`), `gemm.float_coopmat`
(`radv-rdna3-float-coopmat-off`) and `logits.decode_row`
(`radv-rx7900xtx-logits-direct`) have rows, so the RX 7900 XTX runs the generic
defaults for the rest (`split_k.scale_by_cu` off, `gemm_i8cm_kq.enabled` off)
and the integrated GPU the generic `queue.family`. **[read]** the table;
**[ran]** the kernels a shipped run builds on the RX 7900 XTX under RADV 26.3.1
hold `native_gemm_warp_*` and no `native_gemm_i8cm_*` (Qwen3-0.6B and
gemma-3-1b, 2026-11-23).

- **Coverage.** The Linux GPU gate never runs `native_gemm_i8cm_kq` through a
  model: on the RX 7900 XTX under RADV the Int8 tolerance configurations prefill
  on the f16 cooperative-matrix GEMMs, as the Float ones do (gemma-3's prefill
  rows are identical in both: `docs/testing/gpu-tolerance.md`, "Running it"), so
  the table's Int8 rows are scored there on int8 decode only. The kernel's own
  tests in `infr-vulkan` still run.
- **Performance.** The rows were measured on the Windows driver; their evidence
  fields give `attn_output` 458 to 302 us for the split-K row and pp512 of
  Qwen3-1.7B from 7580.6 to 11901.5 t/s for the int8 K-quant row. **The int8
  K-quant row was measured under RADV on 2026-12-02** (RX 7900 XTX, Mesa RADV
  26.3.1): the tier arms there — the layout probe recognises this driver's
  fragment layout, and `i8cm_kq_matches_its_decomposition` passes for
  Q4K/Q5K/Q6K (worst error / term sum 3.79e-8 to 4.46e-8) when forced with
  `INFR_TUNE=gemm_i8cm_kq.enabled=true` — and it LOSES prefill: pp512 falls from
  14,721–14,829 to 13,012–13,141 t/s on Qwen3-1.7B Q4_K_M (−11.5%) and from
  3,258–3,279 to 3,007–3,017 on Qwen3-8B Q6_K (−7.5%), three interleaved runs
  each; tg128 is unchanged (120.2–121.0 against 120.4–121.4). So RADV gets no
  performance row for it and the gate stays as it is: the int8 tolerance
  configurations keep preflighting on the f16 cooperative-matrix GEMMs there.
  Still unmeasured under RADV: `split_k.scale_by_cu` and the decode GQA ladder.
- **What a tuning pass on RADV needs:** a quiet window; `infr bench` pp512 and
  tg128 on the models the rows cite, each parameter forced both ways with
  `INFR_TUNE`, interleaved; `i8cm_kq_matches_its_decomposition` and the int8
  cooperative-matrix layout check passing on Mesa 26.3.1 before anything is
  timed; the GPU gate with the candidate values forced; then rows keyed on the
  RADV driver name with those figures as their source.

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
- **Streamed weights never take the kq_fma kernels.** The dispatch in
  `quant_linear` needs `w.buffer`, and the streamed arm passes none, so on a
  `gemv.kq_fma` device a paged model decodes on the int8 or dequant route while
  its resident twin runs fp32. `quant_linear`'s doc lists its exceptions and
  omits this one. Inherited from PR 107.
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
    (`infr-llama/tests/cpu_backend.rs`) treats a failed listing as "no verdict":
    the load that follows reports the failure itself. `integrated()`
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
  products); the `rule` strings of the tuning parameters in `tuning/families.rs`
  still spell their defaults' digits beside the constants (the convention of
  every parameter there, left alone), and comments in `adapter.rs` and
  `recorder.rs` that spell the split policy's numbers were not touched.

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

**Tag:** cpu · accuracy · perf · **Kind:** decision taken, alternatives recorded

`quant::HI_RATIO` is 16 (`docs/internals/cpu-activations.md`). The figure that
costs is the per-row one on the FFN-down inputs, where the split fires all
through a sequence (measured by the review: 5.4% / 16.1% of rows on Qwen3-1.7B's
Q4_K / Q6_K down inputs on the bench prompt (ids 0 to 99 then), 32% / 38% on
gemma-3-1b; about 1,930 and 7,100 split blocks per forward), not the per-block
rate this entry first quoted (0 to 1.1% of all projection-input blocks past
position 0 on that bench prompt). As first landed, each split block cost a
one-block kernel call per weight row (about 70 to 90 ns, 15 to 20 times a block
of the packed GEMM): 3.5% of Qwen3-1.7B pp512 and 1.9% of gemma-3-1b's on a
native build, 1.65% and 1.5% on a baseline build, and 2.9% of
ERNIE-4.5-21B-A3B's MoE prefill (quiet machine, 2026-11-19). The exact sparse
dot (`kernels/hi.rs`, 2026-11-19) evaluates the same expression from the codes'
weight elements alone, with no output bit changed, and brought every prefill
back to within the noise of the build before the split, native and baseline
(`docs/internals/cpu-activations.md`, "Speed with the exact sparse dot"; the
medians and the A-against-A noise are in `perf/cpu.md`). What is left:
gemma-3-1b's FFN-down layers at about 5 ms of an 850 ms forward in the per-op
profile, and the grid formats (B223). At 8 the split is somewhat better
(ERNIE-4.5-0.3B's position 1, which attends to position 0's value row, reaches
0.029 against 0.13 at 16 and 0.19 before) but measured 14 to 17% slower
Qwen3-1.7B pp512 in three disturbed pairs with the one-block kernel calls; it
fires on several times as many blocks, and what that costs with the exact sparse
dot is not measured. At 32 Qwen3-1.7B pp512 was level in this branch's rounds,
but 32 is the last ratio that still fixes ERNIE's and SmolLM3's first tokens (64
leaves them at 0.61 and 0.30), so it has no margin. Do not raise the ratio;
whether 8 is now affordable is open (a measurement, then the owner's call: it
changes output bits).

Recorded in `docs/internals/cpu-activations.md`, "The position the split made
worse".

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

- **Date-stamped chat templates.** SmolLM3's template writes
  `Today Date: {{ strftime_now("%d %B %Y") }}` into its default system block,
  and `infr-chat`'s `strftime_now` (`template.rs`) formats
  `std::time::SystemTime::now()` through `infr_plat::localtime::strftime_local`
  with no way to fix the clock: no parameter, environment variable or test hook.
  So `cpu_act_quant`'s chat prompts on SmolLM3 tokenize differently every day,
  and its per-position KL after the date (positions 0 to 240 of those prompts
  are the shared system preamble that follows it) is comparable only within one
  day: on 2026-11-18 the worst chat position was 229 at 0.33 (240 at 0.22); on
  2026-11-19, on `origin/main` and the exact sparse dot alike, 240 at 0.691 (229
  at 0.027, the review's run). Nothing regressed. Fix: a way to pin the date for
  tests and measurements (a render option or a test-only clock in `infr-chat`),
  then use it in `cpu_act_quant`; not done here, to add no production surface in
  a CPU slice. Goldens checked (2026-11-19): `cpu_golden_smollm3` renders
  through `smollm3_render`, whose `/system_override` system message replaces the
  dated block, and asserts the render has no `Today Date`; of the cached GGUFs
  the CPU goldens use (Qwen3, Qwen3.5, gemma-3-1b, ERNIE, LFM3, Qwen3-30B-A3B,
  ERNIE-21B), only SmolLM3's template contains `strftime_now`. gemma-4-E2B's
  template was not checked (not cached here; its golden skips).
- **The binary's file.** In the 2026-11-19 rounds
  (`docs/internals/cpu-activations.md`, "Speed with the exact sparse dot") a
  copy of the native binary ran 1.22% ahead of the original in 12 of 12
  Qwen3-1.7B prefill rounds although the order was reversed every other round:
  an offset tied to the file, not its position. Next time, rotate the physical
  copies between rounds (each build as several copies, a different one each
  round) or take an A-against-A pair per build; until then a paired difference
  under about 1.2% is unresolved however many rounds agree.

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

- **Kernels that carry no estimate count as free.** Only the GEMMs recorded by
  `tag_gemm`'s call sites (`matmul_native_off`, `matmul_native_cm8`,
  `matmul_native_f16a`, `matmul_native_f32a`, `matmul_native_splitk`,
  `matmul_i8cm_kq`, `matmul_dp4a_kq`, `matmul_mmq_q4k`, `matmul_mmq_q6k`,
  `matmul_mmq_at`, `matmul_fma_at`), the per-row GEMV (`linear_native_at`'s
  multi-row dispatch), the fork's `native_gemv_kq_fma_mrow` and the non-coopmat
  flash prefill attention (`attention_prefill_nc_fa`) say what they cost, and
  only over more than one row. The GEMMs with no estimate are `matmul_proj_at`,
  `matmul_bf16cm`, the opt-in `matmul_i8cm_q8_0*` and `matmul_f8cm_q8_0*` tiers,
  and the batched MoE expert GEMM (`matmul_mmq_experts`,
  `matmul_mmq_experts_paged`). So are the multi-row GEMVs of the 2-to-16 row
  band (`native_mmv_mrow*`), every other attention kernel, convolutions, the
  DeltaNet and hyper kernels, MoE routing and scatter, gathers, norms and
  activations. None of the second group was heavy in the profiles of
  `internals/dispatch.md` section 0d; the untagged GEMMs were not profiled on a
  slow device. To add one: tag it where it is recorded, with its FLOPs and
  `work::Split` (`Flat` only if the shader does not read `gl_NumWorkGroups`,
  which `record_dispatch` checks against the SPIR-V), and add its kernel to
  `tests/work_split_parity.rs`.
- **A batched MoE layer is one op with most of its work untagged.** One
  `Op::MoeFfn` records one tagged dispatch (the router GEMV) and expert GEMMs
  with no estimate. On the RX 7900 XTX, Qwen3-30B-A3B Q4_K_M at
  `-u 1024 -p 1024` is estimated at 151 ms a forward against 270 to 288 ms of
  GPU time, with no work cut and nothing learned. Not run on a slow device.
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
  GPU reads its weights from DRAM [I].
- **`device.submit_dispatches = N` moves where the cap starts, not where it
  ends** (issue 94: 128 and 256 both ended on 62). The docs now say so. A
  DECISION for the owner: whether an explicit N should instead pin the cap,
  which would let a user raise it past what the measured loop allows, at their
  own risk now that the work bound holds the heavy dispatches. Not changed.
- **The RX 580's limit on the compute ring is not known.** PR 106 moved a
  discrete card's submits to a compute-only queue family, and amdgpu's
  `lockup_timeout` gives compute jobs a longer default than the 2 s the reporter
  measured on the graphics ring. The budget still assumes 2 s. Asked on
  issue 94.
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
  (`attn_chunk::baked_min_chunk`), the static path (`INFR_SEAM_NO_REPLAY`, and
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
`tuning/families.rs`, the snapshots and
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
`recorder.rs` reads the live `submit_dispatch_cap` and gives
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
- **Known behaviour:** after `fail`, `record_dispatch` keeps going, and a later
  cut can still call `rollover`, which submits the open buffer without checking
  `self.failed`. That runs GPU work whose input was never written. The forward
  still returns `Err`, so it wastes GPU time and is not a soundness problem. The
  twin build is also retried per cut, because failures are not cached.

### B-WATCHDOG-CEILING-NO-MARGIN — `floor_submit_ceiling_ns(false)` is `WATCHDOG_NS` with no margin (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** risk · **Severity:** low to medium

On devices not flagged reset-prone the submit ceiling equals the 2 s
`WATCHDOG_NS`. The doc of `floor_submit_ceiling_ns` makes the zero margin
deliberate, and the ceiling only feeds `max_prior_gain`. Only the 2.06 s
integrated-GPU figure is backed in `infr-core/src/backend.rs`; the AMD Windows
TDR value is unverified here.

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

`exec.rs`'s `wait_checked` now turns a command buffer that finishes in the Error
state into an `Err` at every wait. Still open:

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
  segment's closing timestamp (`recorder::account_segment`), which exists only
  on a forward segment from a non-persistent recorder (`Recorder::finish`,
  `PendingSegment::wait`) on a queue that writes timestamps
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
- **The bounded wait costs decode about 0.4%; accepted for now (2026-11-19).** A
  returned error is a better failure than a hang or a killed process.
  Interleaved A/B against `main` (`086ebff0`), Qwen3-1.7B Q4_K_M, six rounds
  each, no other session on the machine: tg128 476.87 against 478.59 t/s on the
  RX 7900 XTX (branch lower in all six rounds) and 27.20 against 27.31 on the
  integrated GPU (lower in five of six); pp512 11910 against 11970 and 231.38
  against 231.66 (lower in four and six of six). About 7.5 µs per decode token
  on the XTX and about 80 to 150 µs on the integrated GPU (two A/Bs). **The
  cause is the fence wait itself on AMD's Windows driver, on both GPUs:** with
  the fence still on the work's own submit but waited by `vkQueueWaitIdle`
  instead, decode matched `main` (XTX 478.52 against 478.28, five rounds;
  integrated GPU 27.31 against 27.30 with the branch at 27.24, six rounds). On
  the XTX, waiting on the fence with no timeout (475.64), spinning on
  `vkGetFenceStatus` for up to 5 ms first (476.45) and waiting on a timeline
  semaphore (`vkWaitSemaphores`, no fence reset; 475.90) all cost the same as
  the bounded wait, so it is how late the driver reports a fence or semaphore
  signalled, not the timeout, the reset or a wake-up; the device-fault extension
  made no difference (475.76 without it). Those four variants ran on the XTX
  only. Why the integrated GPU pays ten to twenty times more per token is not
  known. Alternatives for later:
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

  The experiment code is not in the tree.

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
`crates/infr-cpu/src/lib.rs`), so a setting that wins on one CPU and loses on
another, or wins for one weight format and not another, has no home. Two
measured cases need one (B235): the packed GEMM's token tile, where six beats
eight for Q6_K on the Ryzen 5 7600 (Zen 4) and loses to it on the Ryzen 9
9950X3D (Zen 5); and the MoE expert blocking, which may pay at the AVX2 tier
only. The Vulkan backend already has the shape: a table of rows keyed by device
facts, with per-format parameters (`mmv_mw.decode_int8@q4_k`) and recorded
evidence (`crates/infr-vulkan/src/tuning/table.toml`). The CPU equivalent is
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
  `crates/infr-cpu/src/lib.rs`), since its route lost on Llama-3.2-1B on the
  Ryzen 5 7600 at both sizes; see B236. Below AVX-512 Q8_0 trades −0.65% at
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
- **The innermost level is not sized to L1, and need not be.** A packed 8-row
  group is about 11 bytes per input element, so past roughly 4K inputs it no
  longer fits L1d; but the single-thread microbench
  (`repack::bench::packed_gemm_time_by_reduction_length`) shows no rise in time
  per super-block per token up to 303 KiB groups on the Ryzen 9 9950X3D or 145
  KiB on the Ryzen 5 7600 (solo and with the SMT sibling busy), so splitting the
  reduction has nothing to win (plan 21 S4, closed). The token tile it ran with
  is now `kernels.cpu.packed_tile`, default eight (S4b); the 7600 favours six on
  Q6_K in that microbench. End to end on the 7600, six is level with eight at
  pp512/pp2048 and ahead on real text, by 3.5% on Qwen3-1.7B Q6_K (every round)
  and 2.3% on Q4_K_M (`perf/cpu.md`). On the 9950X3D the same Q6_K comparison
  (Qwen3-1.7B and Qwen3-8B Q6_K, six rounds) has eight ahead of six in every
  cell by 0.5 to 2.7%, so a per-format default is ruled out. Open: a per-CPU
  default (six for Q6_K on Zen 4), which needs a CPU property to key it on that
  the two measured boxes actually differ by, and whether Q4_K follows on Zen 4.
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
- **OS arms run here: Windows, Linux and Apple silicon.** The Linux sysfs walk
  is tested against a fixture tree on every platform, and CI's Linux jobs run
  `this_host_reports_its_caches` against real sysfs. The macOS `sysctlbyname`
  reading (per performance level on Apple silicon, `hw.cacheconfig` on Intel
  Macs) is tested against recorded M1 and Intel Mac values on every platform
  (`macos_sysctl_values_read`), and `this_host_reports_its_caches` passed on
  CI's `macos-15` leg (a one-level Apple-silicon guest, its L2 shared by its 3
  processors; plan 21 S6). Intel Macs have no runner here, so that arm stays
  fixture-only. The CPUID fallback was cross-checked against Windows' report on
  the 9950X3D only.
- **Process affinity on Linux** comes from `std::thread::available_parallelism`,
  which also counts a cgroup CPU quota as a narrower affinity; that errs toward
  smaller blocks, never larger.
- **No cache counters.** `perf` is still not installed on the dev box, so the
  gain (about 2% on Qwen3-1.7B Q4_K_M) is a throughput figure, not a measured
  drop in L3 traffic.

### B236 — Q8_0 prefill on the decode-once route at AVX-512: declined for now (2026-11-30)

**Tag:** perf · CPU backend · **Needs:** its own A/B

Q8_0 takes the decode-once route (`kernels/rows.rs`, `Q8_0Rows`) below AVX-512
only (`q8_0_decodes_once` in `crates/infr-cpu/src/lib.rs`). Below it the owner
accepted the trade, a small loss on short prompts for a larger gain on long
ones. At AVX-512 the route keeps the batch kernel's fixed schedule, because it
lost at both prompt sizes on one CPU. Six alternated rounds each,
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

`memory.wddm_budget_pct` (`crates/infr-vulkan/src/tuning/families.rs`) holds a
Windows discrete device's memory budget at 85% of each device-local heap by
default, for every driver. Only AMD has rows: the RX 7900 XTX contracted from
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
laptop's i7-1355U; its EU count is not recorded in the repo). `caps.rs`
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
  (`BASE_ROWS` in `infr-core`'s `backend.rs`) was set on a 2-CU RDNA2 iGPU at
  about 15 ms per dispatch, "two orders of magnitude inside the watchdog", and a
  small Xe-LP part is not obviously slower than that, so 256 rows likely keeps a
  wide margin. Not measured on any part but `0xa721`.
- **Every other row** can only misfire on speed: their accuracy is held by
  bit-identity and tolerance checks.
- **Verified by reading:** the row matches, the `IntelXe1` rule and the ubatch
  default path.
- **What it would take:** pin the rows by `device_id` until other parts are
  measured, or give `intel_shader_core_count` iGPU ids and scale by EU count.
  The latter moves that function away from llama.cpp, which it copies word for
  word today. B-INTEL-IGPU records the same Xe-LP-only evidence for one row, not
  for the others.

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
entry can pass a gate. Same method as the sections above. No gap found lets a
stale reference pass the gate on today's models, with one dependency: the plain
reference read `infr-vulkan` code the fingerprint does not hash, which was safe
only if the two embedding paths it chose between were bit-identical, which a
code comment said and no test showed. Fixed: the tables moved to `infr-core` and
`embed_gather_host_parity` tests the paths; two smaller reads remain in
B-TOL-REFCACHE-VULKAN-RESIDUE. The directory-model gap is out of reach (every
gate model, synthetic ones included, is a GGUF file), and the emulated reference
is report-only. Already recorded and not repeated: B-REFERENCE-CACHE (the canary
recomputes one greedy run; external feature unification and a local `[patch]`
escape the fingerprint), and the always-dirty `infr-llama` build script (fixed).

**Checked and sound (by reading):** key lines compared verbatim on read, token
lists as length plus SHA-256, weights hashed as a chunked tree with the length;
every engine-config path plus the whole `EngineConfig`'s `Debug`; the emulation
fingerprint; the fingerprint's length-prefixed inputs, including
`target-cpu=native` through `CARGO_ENCODED_RUSTFLAGS`; the transitive crate
list; writes through a temp file, fsync and rename with length and checksum
checks; `verify` recomputing every lookup and comparing every stored field
without swallowing errors; and `CI` turning the cache off.

### Coverage of the reference-cache review

- **Read in full:** `crates/infr-llama/build.rs`,
  `crates/infr-llama/src/tolerance/oracle.rs`, the test support's `oracle.rs`,
  and `docs/testing/gpu-tolerance.md`'s "The reference cache".
- **Read in part:** the test support's `forced.rs` (the gate entry points and
  `reference_case`), `tolerance/gate.rs`, `tolerance/greedy.rs`,
  `oracle/tests.rs`, `infr-core`'s `kernel_cache.rs`, the seam's `model.rs`,
  `mod.rs` and `runner.rs` where they reach the key or the emulation,
  `infr-cpu`'s `simd.rs`, reference constructors, `CpuBackend::capabilities` and
  its `Op::EmbedGather` arm, `infr-vulkan`'s `gemm.rs`
  (`embed_gather_kernel_name` and `embed_gather_spv`), `infr-gguf`'s directory
  loader, the config layer's partial merge, `infr-vulkan`'s `linear.rs`, and the
  manifests and build scripts of the hashed crates.
- **Not read:** `docs/plan/17-reference-cache.md` (last present at `90540239`),
  `gpu_tolerance.rs` beyond its test names, the rest of `oracle/tests.rs`,
  `infr-plat`'s lock, `forced_run`, the rest of the CPU backend,
  `Emulation::from_report`, and `infr-cpu`'s thread pool (so results being
  identical across thread counts is taken on trust).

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

**Not checked:** `dequant.rs`'s affine `factor_block` arms and its tests;
`hf/config.rs`, `hf/tests.rs`, most of `hf/tokenizer.rs`, `hf/lfm3.rs` and
`watch.rs`; `build.rs`, the example and the fixtures.

### B-GGUF-STRICT-KEYS-OPEN — open owner questions on strict GGUF keys and nested arrays (2026-12-09)

Follow-up questions left open from the GGUF parser hardening slice:

- **Refusing arrays of arrays, empty keys, and keys containing a NUL byte**, as
  `gguf.cpp` does (`MAX_META_DEPTH`'s doc claims nested arrays exist in the
  wild, though llama.cpp cannot load them).
- **Wrong-typed `split.count`**: a non-integer `split.count` currently sends
  `Gguf::open` down the single-file path where llama.cpp throws; decide whether
  to enforce the expected integer type on `split.*` keys at parse or open time.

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

**Not read:** MTP sampling (`seam/model.rs`), `moe_sample.comp`,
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
in `chat/mod.rs` (`token_bytes`, `byte_level_bytes`, `with_bos`) landed after
every earlier tokenizer entry and had not been reviewed, and `hf/tokenizer.rs`
gained the HF-directory path; upstream added the `glm5`, `inkling2`,
`domyn-edge` and `qwen4` pre-types and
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
quadratic. B166's opening line, that nothing reads `add_bos_token`, is stale:
`OaiRenderer::with_bos` reads it for `/v1/completions`.

**Not read:** `infr-chat` template rendering, `hf/tests.rs`, llama.cpp's SPM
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
  `crates/infr-vulkan/src/tuning/families.rs`), because llama.cpp documents a
  cooperative-matrix regression on Intel pre-Xe2. The `nc_mmq` vs `_cm8`
  `native_gemm_warp` prefill gap was never measured in infr, and the regression
  may be stale on current Mesa. Measure
  `INFR_TUNE=gemm.cm8=true infr bench <gguf> -p 512 -n 0 -r 3` alternated with
  the default, plus the GPU-gated parity tests; a win becomes a `table.toml`
  row. The Xe1 iGPU is not the right part.
- **A bm=64 `attn_nc_fa` build.** `attn_nc_fa_spv` (`gemm.rs`) has bm=32 and
  bm=16 builds only. Worth building only if `gemm.cm8` stays opt-in on Arc and
  attention is a measured share of its prefill.
- **`nc_mmq` and `nc_fma` on Arc.** Whether both non-coopmat GEMM arms are tuned
  for Alchemist was never measured (no Arc card here).
- **Note, not a question: decode int8 dtype set.** The review's question of
  unifying it across Intel and NVIDIA is moot: `mmv_mw.decode_int8@<dtype>` is a
  per-format tuning parameter now.
- **NVIDIA flash tile.** 48 KB of shared memory makes `flash_bm` and
  `flash_reg_br` pick the half-size tiles. Profile pp512 with `INFR_PROF_OPS=1`:
  under about 20% of prefill in attention the tile is not the lever; over about
  40% a register-heavy redesign is worth scoping.

### B-SYNTHETIC-FIXTURES-LEFT — architectures without a synthetic fixture, and the harness work they wait on (2026-12-08)

**Tag:** testing · **Needs:** the decode-path decision (item 1) before any
fixture is built

The rules are in `docs/testing/synthetic-models.md`. Checked against
`crates/infr-llama/tests/` on 2026-12-08, an architecture in
`crates/infr-llama/src/arch.rs`'s `ALL` has a synthetic fixture when a
`synthetic_*.rs` test builds a GGUF declaring it: `deepseek2`, `deepseek32` and
`deepseek4` (`synthetic_deepseek2.rs`, `synthetic_deepseek4_llama_cpp.rs`),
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

`resolve_backend` in `crates/infr-cli/src/main.rs` ends in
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

### B-DISPATCH-SEGMENTER-EXTRACT — the shared `Segmenter` core was decided and not built (2026-12-08)

**Tag:** vulkan · dispatch · **Kind:** decided, not done

The dispatch-seam decision (owner, 2026-12-09, `docs/perf/benchmarking.md`, "The
runner's design choice") was one shared `Segmenter` core: the budget, the cut
decision (`segment_cut`, `submit_cap_from_measurement`, `SUBMIT_BUDGET_NS`, the
`WorkModel` math), per-segment GPU time, and a "close and continue" step in the
style of `Recorder::rollover`. No `Segmenter` type exists: the bench runner
shares `segment_cut`, `MAX_INFLIGHT` and the budget lookup only. Settle B226's
lower-only `calibrate` decision and `B-SUBMIT-CAP-RATCHET-ONE-WAY` first, since
a shared core carries their behaviour into benchmarks.

Notes for the extraction, from a static reading at `cbc06bf3` (not measured):

- `execute_static` is about 385 lines inside an `adapter.rs` of about 18k lines:
  one loop mixing the shutdown poll, the cut decision, submit-and-continue,
  `lower_e2b_gate`, paged streaming and abort.
- The cut logic exists in four places: `execute_static`, `Recorder::rollover`,
  `rotate_stream` and `record_decode_replay`. `segment_cut` is already a pure
  seam, and a `Segmenter` (budgets plus a "close and continue" helper) is
  cleanly extractable; the production review did not recommend making
  `execute_static` itself reusable.
- Hard parts: per-recorder hazard tracking (why `seed_barrier` is mandatory),
  pager state keyed by recorder serial, transient buffers outliving pending
  segments, `ForwardClock` diffing backend-wide atomics (contamination by
  parallel forwards is inferred, unconfirmed), and decode replay using a
  different mechanism.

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
  so time it with `INFR_PROF_OPS=1` plus `INFR_SEAM_NO_REPLAY=1` (that run takes
  the static walk with the live cap, so its per-op times are a stand-in, summed
  over the segments the replay would use, not replay's frozen-cap submits
  measured directly), or by host timing.
- Whether a 70B decode on an integrated GPU stays under 2 s. A Q4 70B is about
  40 GB and the Raphael boxes have 32 or 64 GB of DDR5. Settled by: timing one
  decode submit against `WATCHDOG_NS` on the 64 GB machine
  (`raphael-radv-ddr5-6000-64gb`, the Linux box), or on the 32 GB one with
  weight streaming.
