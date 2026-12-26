# Verdicts on the Vulkan, Xe1 and MX550 backlog items, for merging into the prune

Working file, not for `main`. Judged on 7d4ff41e (2026-12-24) by reading only,
each item's text matched to its new file by content, before the backlog was
split; old ids are replaced by the file each became. Line numbers are of that
tree. Batch 1 was read again on a1e74dc4d (last section). KEEP = as it is, TRIM
= cut to the lines under "stays" after "goes" has reached its doc, MERGE = into
the item named.

## Batch 1

### `gpu-cpu-formula-splits.md` — TRIM

- **reason:** all three formula splits still stand, and plan 41 still has no
  slice for Bonsai-2's other ops, DeltaNet, convolution, mul_sigmoid or
  F32-weight Linears.
- **stays:** add those to plan 41's inventory and slices (effect not measured
  apart).
- **goes:** the three formula descriptions ->
  docs/plan/41-gpu-order-emulation.md, "Goal and acceptance" (which cites this
  id; repoint).
- **checked:** mul_sigmoid.comp:38, math/mod.rs:121, kernels.rs:378-393,
  deltanet*.comp, recurrent.rs:237, plan 41 slice table and line 507.

### `mtp-verify-bit-identity.md` — TRIM

- **reason:** MTP is still parked and the guards are documented; the deep verify
  path, the missing depth test and the two unconfirmed Q8/chunk findings remain.
- **stays:** verify >= SPLIT_K_END_ROWS differs from decode; no MTP-vs-greedy
  test at depth; Q8-KV dequant and baked/static chunk mismatch (unconfirmed on a
  device).
- **goes:** the guard history and "left by design" note -> docs/models/mtp.md,
  "How infr runs it" (no record of who decided "by design").
- **checked:** mtp/mod.rs:69, choose.rs:41,184-199,
  tests/cpu_backend/mtp.rs:525-527 (ignored), mtp.md "Verify batches",
  `moe-switch-decisions-queued.md` bullet.
- **flags:** SECOND LOOK

### `exl3-vulkan-left.md` — TRIM

- **reason:** the gaps hold, but the fit/dispatch detail is already recorded in
  plan 31 S7d-3.
- **stays:** dense LM head; two-word window read; unchunked large trellis;
  unmeasured warps/split_k/tiles; W_hat allocated at compile; padded widths;
  other archs; multi-device; dense fallback ungated; 9060 XT fma cost and AMD
  Windows confirming run; MX550 -d 4096 refusal.
- **goes:** explanations -> docs/plan/31-model-formats.md, S7d-3 "Measurements
  and gaps" / S7d-4 (kernel-tuning exl3.prefill_coopmat cites this id; repoint).
- **checked:** exl3_linear.rs:14, alloc.rs:531, prefill.rs:403,
  multi.rs:131-166, seam/exl3.rs:98,252. AMD Windows run: not checked in the
  gate logs.
- **flags:** SECOND LOOK

### `exl3-native-speed.md` — TRIM

- **reason:** the one-row rotation fold shipped and is recorded; the prefill and
  fusion work is open.
- **stays:** (c) fold rotations/reuse W_hat in prefill; fused gate/up and q/k/v;
  fused trellis GEMM; split_k/warps tuning, EXL3_HAD_CHUNK untuned; MX550 tg128
  d2048 failure undiagnosed; fuse_had unmeasured on 9060 XT, Windows, Arc, newer
  NVIDIA.
- **goes:** fold description and results -> docs/kernel-tuning.md,
  `exl3_mmv.fuse_had` (mostly there). "Native stays default" is the
  orchestrator's (2026-12-08), already at `exl3.native`.
- **checked:** table.toml:141-149, exl3_mmv.comp:43, recorder/exl3_tests.rs:933,
  kernel-tuning 2825-2891; MX550 d2048 failure appears only here.
- **flags:** SECOND LOOK

### `mx550-bonsai2-decode-bound.md` — TRIM

- **reason:** the test stays red until plan 23 S9 switches both cards, which is
  not on main.
- **stays:** S9 switch for the MX550 and the RX 7900 XTX (row not widened, owner
  2026-12-22).
- **goes:** emulated-bound results (MX550 4.1856e-3 at 9471140f, XTX 3.5490e-3,
  bound 1.0000e-2; XTX RADV fail 8.3623e-3 at pos 183, d74f845f) ->
  docs/testing/gpu-tolerance.md, "The table". These are in no other doc, so move
  before cutting.
- **checked:** gpu-tolerance.md ~4616-4662 has the 2026-12-09 diagnosis; row
  nvidia-mx550-mmv-q2-warp at table.toml:607.

### `B-LFM3-F16-COOPMAT-PREFILL-FIRST` (closed since, was `lfm3-f16-coopmat-prefill.md`) — TRIM

- **reason:** decision and K-quant switch are built and documented; the
  unexplained excess and the speed win-back are open.
- **stays:** LFM3-F16 excess unexplained (RDNA3, RDNA4); flip the three
  float-coopmat-off rows only for a variant within fma accuracy; _cm8/_bf16cm
  and other formats have no fresh-acc twin; BF16 and multi-row decode speed
  unmeasured; scope known defects on quant_coopmat before any default flip.
- **goes:** emulated offsets 1.68e-5 / 1.92e-4 and arm C 2.00e-4 (not in docs)
  -> gpu-tolerance.md, "Shadow sweeps by device"; switch/test description ->
  kernel-tuning.md, `gemm.quant_coopmat`.
- **checked:** owner 2026-12-12/13 recorded; table.toml:68,152,491;
  known_defects/tests.rs:1532; gemm_dispatch.rs:265.
- **flags:** SECOND LOOK

### `mrows-test-seed-reuse.md` — KEEP

- **reason:** noisy_inputs still seeds from `seed` alone and case_seed exists
  only in the flash test.
- **checked:** attn_mrows_tests.rs:450-470,673-679;
  attn_flash_few_rows_tests.rs:173. The 2.80 figure: not checked.

### `rows-x-head-size-untested.md` — KEEP

- **reason:** every case of the bitwise test is hd <= 128 and no test turns
  attn_hd_spec off.
- **checked:** attention_split_kv.rs:331 and its case list;
  recorder/attention_split.rs:201-217. Gemma-3 gate reach: not checked.
- **flags:** SECOND LOOK

### `rope-scaling-left.md` — TRIM

- **reason:** the owed checks are all still missing; the survey and refusal
  rules are already in docs.
- **stays:** DeepSeek decision; opt-in YaRN vs llama.cpp (qwen3, smollm3); CLI
  flags; gemma-3 4B row; depth growth, another arch, Metal; Raphael fourfold
  rise. The id must stay: refusal messages and a test name it.
- **goes:** owner's rule and survey -> docs/config.md, "Rope scaling a model
  file declares".
- **checked:** refusals.rs:262-331, config.rs:430-437, session_init.rs:686,
  config_tests/deepseek.rs:247; no gemma-3-4b row under crates.
- **flags:** DECISION DeepSeek2/32 yarn keys: follow llama.cpp 89a6a470 (read
  them, change deepseek2_yarn_knobs_match_the_reference) or keep ignoring them.

### `split-k-partials-binding-range.md` — TRIM

- **reason:** only non-FA-refused chunks got a larger chunk; ring-past and
  short-cache chunks still take 512 keys.
- **stays:** the >= 4 GiB partials error (split rows across dispatches, or bound
  ubatch by depth; undecided); slower-split-K cell unmeasured; s16 fallback
  never run on a GPU at 130k/1M keys.
- **goes:** the route description is already at docs/kernel-tuning.md
  (nonfa_route, after `attn_nonfa.qk_warp`); delete it here.
- **checked:** choose.rs:145-180, route.rs:725-737, record.rs:744,
  alloc.rs:1030. Error not reproduced.
- **flags:** SECOND LOOK

### `resident-fit-clamps-context.md` — TRIM

- **reason:** partly overtaken: an explicit --ctx is now kept (served or
  KV-spilled, 2a9e1f2e, 2026-12-13), but a bench-shaped or auto context is still
  clamped.
- **stays:** bench `--pg` shape / auto context clamped under resident placement
  where streaming would hold it; whether an explicit window should stream
  instead of spilling KV; cost both ends on XTX and MX550. "After S3,
  office-infr" sequencing is stale.
- **goes:** 2026-12-07 evidence -> docs/internals/disk-streaming.md (clamp
  text).
- **checked:** kv_spill.rs:525-526,741-760; model/vulkan.rs:130-135 (bench's
  max_ctx does not set device.ctx). Read, not run.
- **flags:** DECISION requested/bench context: stream weights, or clamp/spill KV
  (entry proposes stream; no decision recorded).

### `pool-growing-blocks.md` — TRIM

- **reason:** S4 (a-d) landed and later measurements answer parts of the open
  list.
- **stays:** Windows block counts and many-allocation time cost; no test of
  uncached dedicated/non-activation buffers; no test of a UMA spill decision
  with HELD bytes in a retained block (empty blocks ARE tested).
- **goes:** schedule, 2026-12-07 figures, "own block" behaviour ->
  docs/plan/36-heapr.md, "Slices" (S4).
- **checked:** pool.rs:82-103; plan 36 S4b-S4d; pool/gpu_tests.rs:2255. wrong:
  "MX550 reserve run owed" (S4c ran it, no row; `mx550-vram-reserves.md` owns
  the reserve); "cache throughput measured on Xe1 and MX550 only" (S4d: XTX,
  9060 XT, Raphael too).

### `pool-fit-request-untracked.md` — KEEP

- **reason:** a commit below VRAM_GUARD_MIN_ALLOC is still admitted with no
  budget reading.
- **checked:** pool.rs:341-365 (cites this id), 243-249. Undecided: ask the
  guard whatever the size.

### `unified-spill-release-wait.md` — TRIM

- **reason:** the wait is still there and unmeasured on unified memory, but the
  entry is longer than the point.
- **stays:** measure a run pinned at the edge on Raphael; if it shows, release
  once per forward or decide without waiting; Windows 1 ms sleep granularity.
- **goes:** mechanism -> docs/plan/36-heapr.md, S4b/S4d.
- **checked:** recycle.rs:43-46,280-328; alloc.rs:816-820.
- **flags:** OTHER MACHINE Raphael iGPU

### `flash-score-scale-left.md` — TRIM

- **reason:** the gaps hold; the gemma4 and reg paragraphs are facts.
- **stays:** attn_flash_cm2 never run (no cm2 device) and no score-scale route
  test for it; attn_flash_reg fixed 1/sqrt(hd) if ever routed; YaRN prefill past
  d32768 and other GPUs unmeasured.
- **goes:** gemma4/hd 256-512 flash note -> docs/kernel-tuning.md (flash tier).
  cm2 hardware run overlaps `nextgen-vulkan-capabilities.md` P1.
- **checked:** attention_flash.rs:87,559; attn_flash_reg.comp:139; route.rs:443;
  no gemma4 in the HF cache.
- **flags:** SECOND LOOK

### `kv-hadamard-rotation.md` — TRIM

- **reason:** main still has no attention rotation; most of the entry is the
  fork's rule and one measurement table.
- **stays:** score rotation on/off over many rows and at depth, then decide on
  widening (with the Kv8 offsets and SHADOW_FLOORS re-measure).
- **goes:** fork's rule and 2026-12-06 table -> docs/plan/38-pq2_0m-kv-cache.md,
  "What the fork does" (plan 38 relies on this entry for them).
- **checked:** no attn_rot/AttnRot under crates;
  origin/xtx-win/s6-pq2_0m-kv-parked exists; plan 38:37,102. Fork source: not
  checked.

### `bonsai-fork-parity.md` — TRIM

- **reason:** S1-S5 are built; the refusals, PQ2_0M, the inventory and the q/k
  norm are open.
- **stays:** PQ2_0M (plan 38); Metal hadamard vs CPU (plan 39 S3 has it);
  refused archs/MoE/MTP; multi-value-head gdn_v_grouped untested on a real file;
  non-format inventory; q/k norm decision.
- **goes:** hadamard decode loss, shared-array and CopyStrided detail ->
  docs/models/bonsai.md, "As built"; keep that speed work only in
  `bonsai-gpu-speed.md` Slice D (now duplicated).
- **checked:** no PQ2_0M in gguf; misc.rs:43-44; elementwise_norms.metal:41-49;
  seam_op_parity/hadamard.rs has CPU and Vulkan only.
- **flags:** DECISION DeltaNet q/k norm: fork's x/max(|x|,eps) (gated flag on 3
  backends, no measured gain) or keep sqrt(|x|^2+eps).

### `bonsai-gpu-speed.md` — TRIM

- **reason:** Slice A shipped and its figures are on the Xe1/MX550 pages; the
  rest is open.
- **stays:** Raphael Q2_0 cells and 706a435c; 9060 XT and XTX gaps; compare
  Quant column; slices B-E; i8cm_pq2_0 on a coopmat GPU; new formats; Raphael
  deep cells.
- **goes:** Slice A -> delete; 9060 XT e154a719 gap figures (not on its device
  page, so move, do not cut) -> docs/perf/devices/rx9060xt-amdwin.md (that
  machine's edit); PTQ1_0/Q1_0 kernel inventory -> docs/models/bonsai.md "As
  built".
- **checked:** compare/cells.rs:242-255 ("p..." is not quantish: still "-");
  gemm.rs has q2k warp only; misc.rs HAD_S 128/4096; mmq_q2_0.comp:168 byte
  loads; xe1/mx550 pages hold Slice A. deltanet single-warp: not checked.
- **flags:** SECOND LOOK (build/shaders)

### `run-decode-other-drivers.md` — KEEP

- **reason:** bonsai.md records AMD Windows and RADV comparisons; nothing for
  ANV/NVIDIA or XTX/Raphael tolerance and t/s.
- **checked:** docs/models/bonsai.md:197-222; decode_output_dump.rs:115;
  run_decode_tests.rs:92; gpu_tolerance.rs:2227,2237. 9060 XT passes both gates
  (recorded).

### `nextgen-vulkan-capabilities.md` — TRIM

- **reason:** the capability audit and builds shipped; hardware validation is
  open.
- **stays:** cm2 (f8cm, attn_flash, routing test) on NVIDIA; coopvec gemv/moe on
  Ada/Blackwell; bf16_dot and subgroup_rotate on XTX; FP4 blocked on glslang;
  descaleElem naming nit.
- **goes:** coopvec caveats, cm2 coverage gaps, FP4 toolchain check and design
  notes -> docs/kernel-tuning.md (`gemv.coopvec`, `moe.coopvec`,
  `gemm_f8cm.coopmat2`).
- **checked:** attention_flash.rs:87; kernels_tests.rs:1121; kernel-tuning
  153-195; no bf16_dot figure under docs/perf; descaleElem at
  native_gemm_f8cm_q8_0.comp:159. glslang: not re-checked.
- **flags:** SECOND LOOK

### `cross-tier-attention-defaults.md` — KEEP

- **reason:** short and true: XTX min_kv/min_kv_deep A/B not on the page, and no
  row_own row for RDNA4, no sg_rows row for RDNA4 AMD Windows.
- **checked:** table.toml:96-190,267,410,463,550; rx7900xtx-radv.md:745-755
  (min_rows A/B holds min_kv at 8192).
- **flags:** OTHER MACHINE RX 7900 XTX (for the A/B only)

### `llc-sweep-left.md` — TRIM

- **reason:** all items still open; the run-spread note is history.
- **stays:** 9060 XT sweeps (RADV, AMD Windows); no force switch; no-knee sweeps
  repeat; doubled warning in tune check/multi; warning count untested.
- **goes:** few-runs note -> docs/plan/26-cache-aware-gpu-sizing.md, "S1, as
  built".
- **checked:** llc.rs:262,1041; resolve.rs:80-107; device_select.rs:571-577;
  tracing-subscriber only in infr-cli. Doubled warning: not checked further.
- **flags:** SECOND LOOK

### `llc-decode-ladder-cells.md` — TRIM

- **reason:** the owed cell and both code gaps stand.
- **stays:** Raphael d32768; settle llc() before recording in attn_ktile_probe
  and kv_q8_roundtrip (other two named tests pin values in places);
  execute_chain decline untested; ladder for attn_nc_fa.gqa_heads.
- **goes:** ladder definition and measured cards -> docs/plan/26, "S2, as built"
  (mostly there).
- **checked:** exec.rs:190-200,280-290; adapter_tests/replay.rs:209;
  gemm_bench.rs:837; table.toml:379,624. Per-line llc audit of parity/bench: not
  checked.
- **flags:** SECOND LOOK, OTHER MACHINE Raphael iGPU

### `short-turns-at-depth.md` — TRIM

- **reason:** the cells still match the device page.
- **stays:** pp4@d32k behind on every model, pp2@d32k on 8B/MoE and the 9060 XT;
  MoE gap (B184); attn_partial kernel slice; profile (b).
- **goes:** the min_rows A/B and dispatch-cost evidence ->
  docs/perf/vulkan-long-context.md, "The split-K partial's cost per dispatch at
  32k". Plan 27 cites this id.
- **checked:** rx7900xtx-radv.md:40-174,771-784; rx9060xt-amdwin.md:36-120.
  wrong: ERNIE is missing from the list: XTX pp2@d32k 0.309, pp4@d32k 0.346
  (rx7900xtx-radv.md:125-126).

### `tunable-shape-cells-behind.md` — TRIM

- **reason:** the owed cells remain; the "Moved out" and "Not exposed" notes are
  not work.
- **stays:** cells at or below -10% (XTX, Raphael); Q6_K pp16k/32k; Raphael
  1.7B/8B/30B and 0.6B deep cells; XTX 0.6B pg8192,512@d16k rerun at load < 1.
- **goes:** force_br64 non-exposure -> docs/kernel-tuning.md (attn_flash);
  delete the "Moved out" pointer.
- **checked:** raphael-radv-ddr5-6000-64gb.md Run 1 (names this id);
  attention_prefill.rs:678-701 (tests only callers).
- **flags:** OTHER MACHINE mxaddict-pc (XTX and Raphael); SECOND LOOK

### `shader-incremental-build.md` — KEEP

- **reason:** the build still reruns on the whole shaders directory with no
  per-shader cache.
- **checked:** build/main.rs:11, build/glslc.rs:76. Issue #101 text: not
  checked.
- **flags:** SECOND LOOK

### `kernel-shapes-needing-builds.md` — KEEP

- **reason:** all four parameters are still fixed or absent, and the text is
  only what each build would take.
- **checked:** families/attention.rs:588-608 (dsw 32, wg 64),
  families/deltanet.rs:27-33 (ncol 2), build/shaders/norm.rs:9-13,
  adapter/linear_route/recurrent.rs:32.
- **flags:** SECOND LOOK

### `deltanet-chunked-split-tolerance.md` — KEEP

- **reason:** the route is unchanged except refactors and a limit check, with no
  recorded fix.
- **checked:** recorder/recurrent.rs:197; families/deltanet.rs:16;
  kernel-tuning.md:1503 (does not mention the miss). Failure itself: not rerun.
- **note:** AGENTS.md wants an accuracy-failing experimental mode named `exp_`;
  `chunked_split` is not.
- **flags:** SECOND LOOK, OTHER MACHINE RX 7900 XTX (AMD Windows)

## Batch 2

### B-` heading there.

`emulation-attention-gaps.md` and `mixed-precision-phases.md` are both cited, so
one-file-per-item needs that test changed.

S9 (branch origin/intel/tolerance-stack, a3567af7) is not on main. Entries it
touches: `mixed-precision-phases.md` (the branch deletes it),
`deep-tolerance-gaps.md` (DEEP_TABLE stops binding on switched cards),
`accuracy-workarounds.md` (plan 23 S10 comes after S9), `precision-s2-gaps.md`
(its remark about the default `TableWithShadow` mode).

### `uma-probe-left.md` — KEEP

- **reason:** short, and both unexplained readings and the owed devices are
  still recorded as owed.
- **checked:** perf/vulkan-uma-memory.md:204-209 (XTX f32 GEMV), :434-436 (MX550
  68.3), "## Owed" :841-851; uma_probe.rs:807.
- **flags:** SECOND LOOK

### `vram-limit-stream-followups.md` — KEEP

- **reason:** short; both follow-ups and the AMD Windows Raphael rows have no
  later record.
- **checked:** PreloadRetake::StreamedLayers and CtxRung::Spill in
  seam/model/ctx_fit.rs:125-255; max_vram_tests/ exists; disk-streaming.md "3.8
  Placement" :609, RADV-only figures ~:662-670. The two follow-up mechanisms
  themselves: not checked.
- **flags:** OTHER MACHINE Raphael iGPU under the AMD Windows driver (for that
  part)

### `memory-path-s1-left.md` — TRIM

- **reason:** the gaps hold; the "kept Staging" bullet is already in a doc and
  the tp_sem condition is already in the allow-list.
- **stays:** host-read dependency and non-coherent paths untested on hardware
  that needs them (flush/invalidate unbuilt); no denoise `logits_buf` Readback
  test; ring-wait cost per recorder unmeasured; RADV/NVIDIA/Intel and
  host-tier/overflow/streaming decode untimed.
- **goes:** "Kept Staging" and tp_sem bullets -> delete
  (perf/vulkan-uma-memory.md "Paging and budgets, per arm"; lib_tests/staging.rs
  allow-list reason).
- **checked:** lib_tests/staging.rs:13; runner_tests/decode.rs:740-744;
  runner/denoise.rs:286; plan 25 "S1, as built" has a later decode A/B (XTX,
  Raphael), driver not stated in the part read.

### `decode-gqa-left.md` — TRIM

- **reason:** the shape gaps are real in code; the G=4 comparison is measured
  fact.
- **stays:** unmeasured devices (9060 XT AMD Windows, Raphael RADV, other
  NVIDIA/Intel, Apple); no grouped build for hd 256/512, windows, Q8/mainline
  KV, bound-SSBO; no hd-128 non-GQA model to show "not slower".
- **goes:** G=4 vs G=2 bullet -> docs/perf/vulkan-decode.md "Decode attention
  with GQA groups"; Raphael bit-identity bullet -> delete (it is
  `igpu-staged-upload-corrupt.md`, one line there if missing).
- **checked:** kernels/attn.rs:649-667 (hd != 128 or window != 0 takes 1);
  table.toml rows at :379, :624, :726. Q8/bound-SSBO exclusions: not checked.
- **flags:** SECOND LOOK

### `precision-s2-gaps.md` — TRIM

- **reason:** S5 and S5b have landed, so the "S5 can" sentences are settled; the
  RDNA4 RADV reruns are confirmed still owed.
- **stays:** buffer check blind to Q/staging/accumulator/internal roundings for
  kernels without a case; KV-read source scan is text only; per-forward replay
  path never run on GPU; RDNA4 RADV reruns (qwen3-1.7b, ernie, lfm3-q4, qwen35,
  bonsai2 x3, exl3) and other classes' prunes; tail-conflict class coverage gap;
  log never checked on paged expert, fp8/bf16 coopmat, mainline/turbo attention,
  real MoE.
- **goes:** how the checks work and "What ran with the checks" ->
  docs/testing/gpu-tolerance.md "The precision report".
- **checked:** defects.rs ids at :655-666, :1451-1754 (entries still present);
  precision_table.rs check_tag :2086 (called from tests only);
  lib_tests/staging.rs; precision_tests.rs:1302.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT (RADV reruns)

### `emulation-attention-gaps.md` — TRIM

- **reason:** refusals and coverage gaps still stand; most of the text is
  description and past runs.
- **stays:** FP8 and expert/router weight rounding refused; ub32 reruns/prunes;
  mixed K/V and f16-scratch misread risks; emulation not held per op on real
  inputs; min-term kernels not run (list); cause of whole-model distance
  unknown; S4 tamer model and unplanted bugs; candidate-quantizer Qwen3-30B
  figures not rerun; CI and real-GPU coverage gaps (llama `Op::Rope` path, turbo
  KV, only XTX AMD Windows).
- **goes:** run history (min-sum runs, what CI covers) -> gpu-tolerance.md "The
  precision report" ("The emulated reference"); Forced-routing bullet -> delete
  (already recorded there, :706).
- **checked:** emulation/linear.rs:58,69; exec/attention.rs:356;
  emulation.rs:103; 40-odd `backlog:` citations in defects.rs. Id must stay. The
  exl3 prune steps live in `B-HANDOFF` (split over several files): keep them if
  that entry is pruned.
- **flags:** SECOND LOOK

### `accuracy-workarounds.md` — TRIM

- **reason:** the workarounds are still in the tree; the inventory and rope
  verdict belong to the plan slice that carries them (owner's direction
  2026-12-09 is recorded).
- **stays:** judge and remove each (exl3.prefill_coopmat, quant_q8.experts_hi,
  mmv_mw.moe_float, gemm.mmq_lo, exact_div, GEMV precise/fma, Xe1 and int8-off
  rows), with A/B; sweep TABLE rows and nc_fa/flash f32-vs-f16.
- **goes:** rule, table, rope verdict -> docs/plan/23, "Slices, in order" S10
  (which names this id as the list; repoint).
- **checked:** defaults true for moe_float (families/gemv.rs:390) and experts_hi
  (families/norms.rs:56). Wrong: "why the GEMVs' precise was added" / "reason
  not confirmed" is answered for native_gemv_kq_warp.comp:51-52 (FFMA kept,
  bit-identical to the mrow twin); fma builds not checked.
- **flags:** SECOND LOOK

### `per-kernel-gemv-gemm-cases.md` — TRIM

- **reason:** the case gaps hold, but the f16 and subgroup GEMVs now have their
  own families.
- **stays:** no case for dequantizing GEMVs, native_gemv_f16_anyk_res/_noext,
  non-v4 native_gemv_f32/_mrow8, ab GEMMs, bf16_dot/sgrot/coopvec; case does not
  tie output to dispatch; all-zero block untested; device routes only where
  pinned.
- **goes:** retired-test history and Dot8 order measurements -> gpu-tolerance.md
  "The kernel inventory".
- **checked:** precision_table.rs:795-900 (case None rows);
  kernel_precision/{f16_gemv,sg_gemv}.rs. CORRECTED on check:
  crates/infr-vulkan/tests/kq_fma_gemv.rs exists, the entry is right.
  KQ_FMA_BOUND still at gemm_dispatch.rs:388.
- **flags:** SECOND LOOK

### `per-kernel-int8-cases.md` — TRIM

- **reason:** the int8 case gaps and the unverified f16 `sact` overflow finding
  are all open.
- **stays:** missing format/build/fp8/quantizer cases; workarounds unjudged;
  RDNA4 and narrow-subgroup models; GEMM forms unmeasured; unenumerated orders;
  two-pass mmq_lo has no numeric case; `sact` inf -> inf/NaN output, needs the
  one-block GPU case (keep this whole).
- **goes:** per-device verification list -> gpu-tolerance.md "The kernel
  inventory".
- **checked:** int8.rs:49,192,386,728; quant_q8.comp:44 (inf still stored);
  precision_table.rs reasons. Format list vs int8.rs: not checked item by item.
  Id cited by kernel-tuning.md:150, plan 41.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT (RDNA4 part)

### `per-kernel-attention-cases.md` — TRIM

- **reason:** the case gaps hold in precision_table.rs; much of the text
  explains how the floors work.
- **stays:** three-pass (needs pre-scaled Q) and the other builds, formats, KV
  stores/quantizers, MLA ff/bias and zero q_pe, lightning/compress without
  cases; bound blind to P faults; reorder classes use Q=0; driver `exp` not
  measured against host; bm32 on 64 KiB RDNA4 has no case; no CPU AttnEmu tie.
- **goes:** floor/bound explanation and devices -> gpu-tolerance.md "The kernel
  inventory".
- **checked:** attention.rs:298 (force_bm32 pinned false), :661-690 (q rope half
  left zero), :721,738; precision_table.rs:210-575 reasons.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT (RDNA4 part)

### `per-kernel-elementwise-cases.md` — TRIM

- **reason:** gaps still listed in the table and the old host checks still
  exist.
- **stays:** kernels without a case; MLA rope case; elementwise faults inside
  the exp allowance; row-sum check follow-up; Xe1/MX550 `exp` exposure;
  reduction/lane order and subnormals; replace ops.rs/host_parity host checks;
  exact_div and mla/Metal fast-math unjudged.
- **goes:** MLA-case recipe stays with the item; device list -> gpu-tolerance.md
  "Elementwise per-kernel cases (plan 23 S5g)".
- **checked:** ops.rs:1147-1439 and host_parity.rs:643,704 (tests present);
  elementwise/mod.rs:430; precision_table.rs:1519-1706. The "attention
  normalises the same way" claim: not checked.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT (RDNA4 part)

### `per-kernel-moe-recurrent-cases.md` — TRIM

- **reason:** every listed gap is still in the table or module docs.
- **stays:** group near-ties; listed MoE/DeltaNet kernels without cases; real
  outlier activations dump; loose DeltaNet bound and no RMS; exact_div in
  quantizers to judge; RDNA4.
- **goes:** device list and RMS rationale -> gpu-tolerance.md "MoE, EXL3 and
  recurrent per-kernel cases (plan 23 S5h)".
- **checked:** moe_mmq.rs:15, moe.rs:30,918, recurrent.rs:44;
  precision_table.rs:1519,1748,1784,1826. The S5d-S5h "Owed: RDNA4" is one RDNA4
  kernel_precision run; it could be a single item.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT (RDNA4 part)

### `precision-tags-undeclared.md` — KEEP

- **reason:** still true; DeltaNet prep, lightning_indexer and hyper_* still
  call neutral().
- **checked:** recorder/recurrent.rs ~:185, ~:240 (neutral() on prep),
  attention_mla.rs, hyper.rs:51,74,107; matmul.rs:23,172. Minor:
  tuning/classes.rs:110-138 only lists the ab GEMMs, it does not dispatch them.
- **flags:** SECOND LOOK

### `float-prefill-tile-formats.md` — KEEP

- **reason:** branch exists on origin at 81f8dc06 and is not on main; diagnosis,
  rebase and A/B are open.
- **checked:** git log origin/main..origin/rdna4-linux/float-tile-32 (81f8dc06
  on 99864cb4). Gate and VGPR figures: not checked (only source is this entry,
  so do not cut them).
- **flags:** OTHER MACHINE RX 9060 XT (the miss is on it)

### `mixed-precision-phases.md` — TRIM (waits for S9, then DELETE)

- **reason:** open on main, but 9f2b8446 on the S9 branch scores mixed phases
  (its message: owner, 2026-12-22), removes the mixed-phase known defects and
  this entry.
- **stays:** until S9 lands: AMD Windows `*-decode-mixed-*-win` and ub32 reruns;
  code-reading-only expectations; deep and routed-expert phases not inventoried.
  Plan 23 S6 text "a mixed phase is a defect" is what S9 changes.
- **goes:** the 8bef1c62 / 1f858fd2 history and mixed-kernel lists ->
  gpu-tolerance.md "The precision report" (:1487 points back here; repoint).
- **checked:** 066da464 (12-13) predates 8bef1c62 (12-17); defects.rs:1803-2314
  `-win` entries present. Id cited by defects.rs and known_defects tests.
- **flags:** SECOND LOOK

### `deep-igpu-float-rerun.md` — TRIM

- **reason:** only the Qwen3 confirmation run is left; the gemma-3 cause and fix
  are already in the doc.
- **stays:** run gpu_deep_tolerance_qwen3 on the 9950X3D iGPU under the AMD
  Windows driver on the current tree.
- **goes:** diagnosis and "ruled out" list -> gpu-tolerance.md "At depth" ("What
  the iGPU showed at depth", :5793-5803; add the ruled-out list).
- **checked:** safe_tanh.glsl; safe_tanh_saturates_like_tanh
  (recorder_tests/attention_nc_fa.rs:118); table.rs:586-640 cites the id.
- **flags:** OTHER MACHINE RDNA2 iGPU, AMD Windows

### `deep-tolerance-gaps.md` — TRIM

- **reason:** the gaps and owed runs have no later record; figures are mostly in
  "At depth".
- **stays:** KvQ8 / Float / Qwen3.5 drift at depth; unmeasured wave64, rows-off,
  RDNA4 default chunk; Raphael RADV KvQ8 and gemma-3; laptop host RAM (and real
  peak); 16384 run with INFR_TOL_DEEP_EMULATE=1; uncovered models, kernels,
  greedy, 8K/32K.
- **goes:** per-limit figures and run history -> gpu-tolerance.md "At depth".
- **checked:** DEEP_TABLE table.rs:592 (cites the id); deep_runs_for
  gate/runs.rs:157; gpu-tolerance.md:5785-5790, 6111-6126. S9 (dfa78972) unbinds
  DEEP_TABLE on switched cards.
- **flags:** DECISION laptop deep cells: add RAM, or lower the CPU reference's
  host peak (f16/streamed KV, or compute reference first)

### `masked-v-nan-left.md` — TRIM

- **reason:** the partial-tile exposures remain; the Metal guard work is also
  planned as plan 39 S6.
- **stays:** coopmat/split-K partial tile; Metal flash diagonal and
  attnvec/attnvec_q (plan 39 S6); Mac occupancy of the scratch;
  hd64/hd256/q8kv_hd64 untested.
- **goes:** the fixed history and "not exposed" list -> docs/plan/39 "S6 — the
  masked key's V" for Metal; docs/internals/math.md for the Vulkan side.
- **checked:** attention.metal attnvec_body :811; metal
  parity/attention.rs:408-420, cases :536-625 (no hd64/256);
  attention_flash.rs:1836, attention_nonfa.rs:48. Note: attention.metal:788 says
  hd256 uses 14.5 KB, so "8 to 8.5 KB" can only mean hd128.

### `B-FLASH-STAGE-32K` (closed since, was `flash-stage-tile-32k.md`) — KEEP

- **reason:** still true: `flash_bm` falls back to 32 rows with no fit check.
- **checked:** recorder/choose_prefill.rs:26-50; lib.rs:117-127;
  attention_prefill.rs:525-535; attention_flash.rs:2090-2095 (test skips
  unbuildable builds); no table.toml row enables stage/dequant. Path is now
  `flash_bm`, not only attention_prefill_flash; the sentence about removed
  comments can go.
- **flags:** SECOND LOOK

### `moe-reserve-gaps.md` — TRIM

- **reason:** all six gaps confirmed or unchanged; the charge description is
  reference text.
- **stays:** block tails unmeasured; MoE term omits scale pools/buckets/padding;
  `None` arm ignores the act reserve; pin path untested; no shorter chunk for a
  paged session; re-clamp ignores a default layer-major stream (unverified);
  Scout and ERNIE-21B re-run.
- **goes:** what the paged fit charges -> docs/internals/disk-streaming.md "3.8
  Placement".
- **checked:** moe_fit.rs:30-92 (None arm confirmed); placement.rs:47-105;
  kv_spill.rs:505-545 (only forced stream charged). Re-run: no record found in a
  search of perf/internals, not exhaustive.
- **flags:** OTHER MACHINE RX 9060 XT (ERNIE re-run)

### `shared-instance-loose-ends.md` — TRIM

- **reason:** all four still stand; the settle measurements are history.
- **stays:** stale Send/Sync comment; hot-plug listing unchecked; many_backends
  matches by name; settle the budget once in new_with, or leave it (fails toward
  less room).
- **goes:** RADV lag figures -> docs/perf/vulkan-uma-memory.md "The budget
  guard's pooled-block charge".
- **checked:** shared.rs:283-288; tests/many_backends.rs:21-55;
  pool/gpu_tests.rs:217, :1595 (settled).

### `B-PROF-SWEEP-OUT` (closed since, was `compare-sweep-prof-out.md`) — KEEP

- **reason:** the code comment still states the overwrite.
- **checked:** infr-cli/src/main.rs:446-462; compare.rs bench_command :356,
  dg_infr :511. Not reproduced. Option (per-child prof.out, or document) is
  undecided.

### `split-k-flash-tolerance.md` — TRIM

- **reason:** no gate configuration pins attn_flash.splits and prompts are far
  below min_kv, so the gap holds.
- **stays:** confirm the long prompt's kernels on a card; add a forced 2- and
  8-split gate case.
- **goes:** the path reasoning -> gpu-tolerance.md "Path classes".
- **checked:** tuning/mod.rs:239-262; no splits pin in tolerance/gate
  (gate_tests.rs:558 is a user override test). Outdated: on RDNA3/RDNA4
  table.toml rows (flash-sg-rows, flash-row-own; :96-190, :463) may send these
  prefills to attn_flash_sg/own, not attn_flash_warp; confirm per card.
- **flags:** SECOND LOOK

### `long-context-priority.md` — TRIM

- **reason:** items 1, 2 and 4 are pointers to other entries and plans; only
  item 3 and the priority itself (owner, 2026-11-29) are unique.
- **stays:** measure append cost against prefix length (1K on 8K/32K+) through
  `infr serve`, check what KV reuse reaches, remove any whole-cache step; hand
  item 1's "also owed" (CPU prefill at depth, iGPU other models, XTX per-op
  profile) to B63 if B63 lacks it (batch owner of B63 to check).
- **goes:** owner's priority words and order -> docs/perf/vulkan-long-context.md
  (top; its :3, :179, :554 cite this id, repoint).
- **checked:** prefix reuse exists (seam/runner/session_start.rs:90, server.md
  "Authentication, `/health` and the prefix cache"); no append-vs-prefix
  measurement found by a docs grep.

## Batch 3

### `long-context-prefill-audit.md` — TRIM

- **reason:** the measurements are already in perf/vulkan-long-context.md; the
  audit's defects stand in code.
- **stays:** quant KV dequantized over the whole prefix per chunk; `attn_nc_fa`
  has no KV split (item 2 must not vanish: the backlog item is only a pointer to
  a doc); RDNA4 AMD Windows row_own/sg_rows/gqa_fold and BR64 unmeasured; nonfa
  full score matrix, splitter cap, per-chunk host work; unread kernels list.
- **goes:** item 3's decline and the "no correctness defect" paragraph ->
  perf/vulkan-long-context.md (decline already there; decider of it not
  recorded).
- **checked:** adapter/lower/attention/route.rs:224-231,508-511; record.rs:611;
  work.rs:115; table.toml has no amd-proprietary-rdna4-flash row; perf doc :409,
  :889-922. Not checked: FLOP tag vs window, replay plan at max_new 0.
- **flags:** SECOND LOOK, OTHER MACHINE RX 9060 XT under AMD Windows (item 3)

### `q4k-packed-metadata-left.md` — KEEP

- **reason:** short and true: default is `true` (tuning/families/gemv.rs:608)
  and the two gaps have no later record.
- **checked:** gemv.rs:598-610; build/main.rs:37;
  perf/vulkan-q4k-packed-meta.md:25-28; wb_k4 in native_gemm_mmq_q5_k.comp. No
  "Ryzen AI" measurement in docs. wrong or gone: the entry is right, but
  kernel-tuning.md:540-549 still says "off by default, on through two table
  rows", against kernel-tuning.md:1628 and the code (doc defect, fix in the same
  pass).
- **flags:** SECOND LOOK

### `streamed-spill-gaps.md` — TRIM

- **reason:** coverage gaps still open; the R0 description is already in
  plan 15.
- **stays:** SmolLM3 VRAM-guard failure not rerun; dense `price_host_tier`
  wiring covered only by an ignored test; Metal/Windows unrun; per-block
  `head_count_kv` on synthetic files only; NextN count unconfirmed; rope grid
  prefill unmeasured; `moe_float` EP segments' kernels and MTP draft int8
  unchecked.
- **goes:** first paragraph -> delete (plan 15, "Where the order holds today
  (R0)", same wording).
- **checked:** seam/host_tier.rs:441, binders/moe/dense.rs:429;
  max_vram_tests/spill.rs:1209; plan 15 :109-119; `dense_multi_gpu_guard`
  binders/mod.rs:221.

### `moe-switch-decisions-queued.md` — TRIM

- **reason:** the two default flips are shipped and documented; every bullet
  under them is still open.
- **stays:** Windows parity + MoE measure and a quiet A/B (the A/B duplicates
  PR-AUDIT item 9); iGPU decode win-back; four MoE families unmeasured; no
  real-MoE TABLE row; ERNIE iGPU first rows; routing gap; multi-prompt unforced
  scoring; MTP verify bullet -> `mtp-verify-bit-identity.md`.
- **goes:** flips -> delete (testing/gpu-tolerance.md "On by default"). Recorded
  only here, so the owner's wish must stay in the item or "MoE routing, int8
  against float": "win the iGPU decode speed back without int8" and "routing gap
  on CPU and GPU made accurate and fast, not accepted".
- **checked:** adapter/linear_route/mrow.rs:48, choose.rs:897;
  tolerance/table.rs:547-578 (only synthetic-moe). Wrong: "NVIDIA and Intel have
  no box here" (office-infr runs both; only the 13 GB models do not fit); the
  decode_float_reaches test has since run on Windows
  (`ernie-moe-float-bits.md`).
- **flags:** SECOND LOOK, OTHER MACHINE mxaddict-pc AMD Windows (Windows
  bullet). Cited by backlog KQ-FMA and MTP entries.

### `pipeline-cache-per-shader.md` — KEEP

- **reason:** an unwritten plan's requirements, still gated on plan 18 T0, which
  has not run (plan 00-index: 18 "not started").
- **checked:** pcache.rs:22-32,63 (whole-file discard); plan 18 T0/T1 rows
  ~:665. Plan 18 does not link back to this item.

### `reference-cache-vulkan-residue.md` — TRIM

- **reason:** the `SAMPLE_KMAX` read is real; the second bullet's open question
  is answered by reading the code.
- **stays:** move `SAMPLE_KMAX` to infr-core and test `Op::Sample` on CPU
  against the host sampler.
- **goes:** `write_direct` bullet -> testing/gpu-tolerance.md "The reference
  cache": on a CPU buffer both calls return None, so it answers true (a copy
  path, not a value); history already there.
- **checked:** seam/logits.rs:139-146; buffer.rs:392-417;
  infr-cpu/src/lib.rs:573; build.rs:5-9; gpu-tolerance.md:81 and :5479 (says
  "left in the backlog": keep that true). wrong or gone: "`gpu_sample` gate
  (`seam/runner.rs`)" is now seam/runner/setup.rs:235.

### `model-formats-left.md` — TRIM

- **reason:** the gaps are slice work owned by plan 31; one "not run" claim is
  partly stale.
- **stays:** no ref syntax for the directory of a GGUF+safetensors repo;
  `infr compare <dir>` oracle; GPU loads of non-EXL3 directories and streaming
  from safetensors shards unrun; dependency policy.
- **goes:** transforms, LFM3 VL, tokenizer.model, tokenizer gaps, warnings,
  widening facts, rope scaling -> docs/plan/31-model-formats.md, "Slices";
  policy precedents -> "Decisions owed" (keep open items listed there).
- **checked:** infr-hub/src/pull.rs:861-885; hf.rs:62-69 (no tokenizer.model);
  weight_order/bytes.rs:249; tests hf_safetensors.rs:433,458,943. Wrong: "GPU
  ... loads of a directory" not run: EXL3 directories run on Vulkan (plan 31
  S7d-1..3).
- **flags:** DECISION dependency policy: what earns a new crate (optional-only,
  transitive/unsafe/licence limits). Cited by plan 31 :17,:151,:714.

### `default-kernel-accuracy-audit.md` — TRIM

- **reason:** the forced-tier sweep has no record anywhere, so it is open; the
  rest is history.
- **stays:** force every device-fact default and capability tier on XTX + iGPU
  through the gate; list tiers with no forcing knob; GCN needs hardware.
- **goes:** the rule (failing default goes off; inside bound but further goes to
  the owner; owner 2026-11-26) -> testing/gpu-tolerance.md "Path classes";
  kq_fma bullet -> delete (in KQ-FMA entry and gpu-tolerance "Mixing f32 and
  int8").
- **checked:** families/gemm.rs:150-166 (false), gemv kq_fma rows in table.toml;
  gpu-tolerance.md:2639 cites "`default-kernel-accuracy-audit.md`'s rule"
  (repoint on any rename).
- **flags:** OTHER MACHINE RX 580 (driver code generation)

### `pr-audit-findings.md` — TRIM

- **reason:** items checked in code still hold.
- **stays:** kvdeq scratch unpriced and multi-GPU silent f16; plain 1-D dispatch
  sites + band remap; recorder-drop query-pool leak; q4k_xpg has no host test
  (grid_mmq_parity does IQ2_S/IQ3_S only) and no test of build.rs:454
  `part_of_routed`; experts_hi re-measure; item 10; "not looked at" list.
- **goes:** LFM3 I64(-1) wording -> delete as declined (no decider recorded);
  changelog "byte by byte" nit -> delete or fix line; "not reproduced" prose ->
  testing doc.
- **checked:** recorder/matmul_cm.rs:155; attention_prefill.rs:503 (mpad*nh);
  attention_split.rs:516; pipeline.rs:517; kv_size.rs:624-628; no
  `Drop for Recorder`; mtp/mod.rs:69; CHANGELOG.md:7013 is inside 0.4.0. Leak
  not rerun.
- **flags:** SECOND LOOK, DECISION item 10: (a) edit released 0.4.0 text to say
  MTP is parked; (b) leave it and state the gating in the release that un-parks
  MTP.

### `kq-fma-gemm-default.md` — TRIM

- **reason:** still off by default; one "needs a row" claim is out of date and
  much of the text is already in gpu-tolerance.
- **stays:** Xe1-without-f16-coopmat and RX 580 rows; XTX/RX 580 pp512 owed; f32
  tiles for what still goes to mmq; why the mix is worse; default-config gemma-3
  outside Int8 mean/cosine under INFR_NO_COOPMAT=1; plain-tile XTX figure; moe
  test skip on iGPU; fixture-only paths; owner question.
- **goes:** gemv.kq_fma gate figures -> testing/gpu-tolerance.md "Mixing f32 and
  int8 prefill Linears"; plan 16 holds the default.
- **checked:** families/gemm.rs:150-166; plan 16 "Owner's decisions" 3-4. Wrong:
  "MX550 needs one": measured (gpu-tolerance.md:3193 the mix fails; speed A/B
  perf/devices/mx550.md:921).
- **flags:** SECOND LOOK, OTHER MACHINE RX 580, DECISION is gemma-3's smaller
  margin with gemv.kq_fma on acceptable (plan 16 decision 4): keep on until
  linear.lineup, or default off. Cited by plan 20:306, backlog :4644, :6103.

### `gemma3-dp4a-int8-left.md` — TRIM

- **reason:** the fix and its measurements are in the docs; a handful of checks
  and candidates remain.
- **stays:** MoE unchecked on Xe1 ANV (ERNIE-21B does not fit 15 GiB); TILE_BKS
  A/B; fused two-code decode GEMV (option); unexplained scratch-build result;
  single-NaN quantizer case; DenormPreserve not built; RADV/GCN runs of the fix
  (RADV not checked).
- **goes:** slo-f32 cost, XTX one-code fail, XTX no-coopmat tile figures, skip
  conditions -> delete (gpu-tolerance.md "Two int8 codes per activation", device
  pages); XTX-fail test bullet -> delete (`ernie-moe-float-bits.md`; add the
  no-coopmat sighting there).
- **checked:** table.toml:205-222 (says MoE not checked; the owner's choice to
  land it is recorded only here); tests/two_code_linear.rs, streamed_nc_gemm.rs;
  native_gemm_dp4a_kq.comp:32-39. Wrong: "Not run: Intel ANV with the fix" (the
  row was gated on it).
- **flags:** SECOND LOOK. Cited by table.toml:219 evidence,
  tuning/tests/match_keys/gemm.rs:184, xe1-anv.md:164, gpu-tolerance.md (:2622,
  :2634, :2641, :7425, :7559, :7652), backlog :2379.

### B7 — TRIM

- **reason:** option (b) and the fallbacks are open; history is in
  playbook/long-context docs.
- **stays:** width by workgroup count; w=32 9.6e-7 drift (dsplit probe); shapes
  still on attn_partial (quant KV, canvas, rows>1, bound SSBO, chunk>512, other
  hd, ring at window 0).
- **goes:** gemma re-measure and baseline prose -> delete
  (perf/vulkan-long-context.md, rx7900xtx-radv.md); dsplit_bench baseline note
  -> perf/playbook.md "Attention at decode depth".
- **checked:** recorder/attention_split.rs:445-468, kernels/attn.rs:611-667.
  Wrong: "gemma runs [quant KV] by DEFAULT at full context": no automatic q8_0
  since 2a9e1f2e, so the "biggest coverage hole" is user-set formats only.
- **flags:** SECOND LOOK. Cited by shader/build/test comments, playbook,
  vulkan-decode.md:22, plans 26 and 37 (keep the id or repoint).

### B8 — TRIM

- **reason:** the reserve is still modelled per arch and the last recorded miss
  (14% over) is open.
- **stays:** sum graph Internals instead (overlaps plan 46 S4); re-measure
  ACT_RESERVE_PAD table; chunk rung pre-load; context conservatism (XTX post-KV
  one sample).
- **goes:** the 2026-12-08/12-23 miss figures -> internals/disk-streaming.md
  §3.8; gemma-3-12b/4-31B rung figures there too.
- **checked:** seam/placement.rs:337-362; kv_spill.rs:452; plan 46 :1-70;
  kernel-tuning.md:287-300. Wrong: "every measurement is from one 7900 XTX"
  (B8's own 9060 XT/Raphael figures; MX550 post-KV sweep kernel-tuning.md
  ~:776).
- **flags:** SECOND LOOK. Cited by placement.rs:361, disk-streaming.md:641,
  backlog B13/B14 entries.

### B12 — TRIM (absorbs `preload-fit-unpriced.md`)

- **reason:** both gaps stand, but their scope shrank when spill became the
  default.
- **stays:** refusal ignores weights; explicit window refused after the load
  (options: binder prices `preload_held`, or `refuse_explicit_ctx` folds weights
  in); from PRELOAD: Windows, Metal, multi-device wrappers, serve --parallel
  unverified.
- **goes:** "Shipped" text -> delete (internals/disk-streaming.md §3.8).
- **checked:** seam/model/ctx_fit.rs:332-372; kv_size.rs:762-794,810;
  binders/moe/dense.rs:40; max_vram_tests/spill.rs:95-135. Wrong or stale: the
  gaps apply only with kv.overflow off or unable to spill (default on since
  2a9e1f2e, not said); the test now pins paging.cache=64 MiB, so the "asked 11
  104" account needs rechecking (not run).
- **flags:** none. Cited by harness.rs:23, spill.rs:95, plan 13:109, backlog
  :9878.

### B13 — TRIM

- **reason:** open points hold; much of it is explanation of how pricing works.
- **stays:** refuse rung omits snapshot; extra slots divided not priced;
  unexplained ~6 KB/buffer (measure on XTX); probe blind spots; no up-front
  allocation-count check; Windows fork timing; wrappers make no budget
  decision; >2 allocations per layer refused on split; clamp tests iGPU-only;
  MTP head outside fit.
- **goes:** allocation-count mechanics and residual measurements ->
  perf/vulkan-uma-memory.md "The KV allocation-cost probe".
- **checked:** pipeline.rs:538, tp.rs:785, ep.rs:455 (memory None); alloc.rs:34;
  shared.rs:300; lib_tests/kv.rs:335; pipeline.rs:768.
- **flags:** OTHER MACHINE RX 7900 XTX (residual). Cited by kv_size.rs:358,
  kv_spill.rs:99,171, max_vram_tests, plans 13, 18, 36.

### `pooled-block-charge-left.md` — TRIM

- **reason:** items stand; declined pricing and cost are already in the uma doc.
- **stays:** activation reserve in bytes measured on one model; no-live-budget
  under-count; `live` argument cleanup; UMA spill ignores open-block room; UMA
  test case; large-model test skips on iGPU; RADV block accounting unchecked;
  serve model-swap lag; other drivers unrun.
- **goes:** declined and cost bullets -> delete (perf/vulkan-uma-memory.md "The
  budget guard's pooled-block charge"); free-lag figures -> same section.
- **checked:** pool.rs:379-394,651; alloc.rs:812,886; pool/gpu_tests.rs:261;
  tests/support/vram_settle.rs:26. Wrong: "Metal (which has no gpu-allocator)":
  heapr replaced gpu-allocator (plan 36).
- **flags:** DECISION (entry says "needs a decision", no decider asked): without
  VK_EXT_memory_budget, count blocks whole (changes the UMA spill's reading) or
  leave the under-count. Cited by plans 13, 36 (:53, :90, :574),
  pool/gpu_tests.rs:1471, backlog :4293, :4368, :4712, :5573, :5894.

### `preload-fit-unpriced.md` — MERGE B12

- **reason:** its one actionable gap ("an explicit window can still load and be
  refused") is B12's second gap; the staging term is resolved. stays (in B12):
  the two options for that refusal; the "Not verified" list (Windows, Metal,
  wrappers, serve --parallel).
- **goes:** staging-ring release behaviour (MX550 synchronous, Xe1/i915 ~2 ms)
  -> perf/vulkan-uma-memory.md (recorded only here; `drain_staging_ring`,
  staging.rs:10); unpriceable tails and MoE boundary-room figures ->
  internals/disk-streaming.md §3.8.
- **checked:** preload_held ctx_fit.rs:463; staging_past_reserve
  placement.rs:979; paged_load_held moe_fit.rs:398; the_pager_grant_...
  seam_helper_tests/moe_fit.rs:230.
- **flags:** none. Cited by spill.rs:105, plan 13:110, backlog :6632, :8790
  (repoint to B12).

### B14 — TRIM

- **reason:** most gaps hold; the streaming-branch one is partly covered by
  later tests.
- **stays:** fit math unrun on Apple/CPU (both `memory()` None); serve
  --parallel with a re-clamped window; refusal text never seen in a real run;
  iGPU chunk-ladder filtering unmeasured; `moe_expert_budget` None arm (dense+KV
  past ceiling) unit-only.
- **goes:** resident-branch bullet's covered half -> delete
  (`default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing` and
  `..._pages_...`, a38dcb82).
- **checked:** infr-metal/src/lib.rs:425, infr-cpu/src/lib.rs:600;
  max_vram_tests/streamed_tiers.rs:334,394. Wrong: CI job names "cargo test
  (macOS / Metal)" / "cargo check (infr-metal, Apple target)" are now "macOS
  (clippy, tests, Metal, ...)" and "cargo clippy (Apple target)" in ci.yml.
- **flags:** none. Cited by plan 18:653.

### B35 — TRIM

- **reason:** design record and constraints are in disk-streaming.md and plans
  05/06; open work remains.
- **stays:** phase 4 Metal paging (with the qui_cache gate); prefetch
  (re-measure, plan 05 C1); macOS/rotational reader; other phase 5 levers; host
  arena sizing under --parallel; per-read check's stale-arena and fstat-error
  gaps.
- **goes:** concurrency figures, per-read check, qui_cache constraint ->
  internals/disk-streaming.md §3 (check cost already in perf/playbook.md "The
  per-read file check").
- **checked:** blockio.rs:159,399-416; resident.rs:360-399; disk-streaming.md
  §3.4, §7 item 4; plan 05 A4-A6, C1. Confirmed stale: disk-streaming.md:376
  still says only Q4_K/Q6_K take the native arm.
- **flags:** OTHER MACHINE Apple hardware, DECISION phase 4 (disk-streaming.md
  §7 item 4): skip; write unverified and marked; or defer until a Mac. Cited by
  blockio.rs:400,416, disk-streaming.md:13,927, plans 00, 05, 06, 13, 18, 39,
  backlog :844, :7246, :7987.

## Batch 4

### B36 — TRIM

- **reason:** history is in the owning docs; the gaps still match the code.
- **stays:** unified-memory `paging.cache` sizing against host memory;
  layer-major residue (per-dispatch graph build cost, activation reserve priced
  at full ctx, paged MoE and other chunk-major paths unswept, one prompt
  length/model, Metal `graph_input_inplace` untested); macOS/Windows/Linux
  auto-size not benchmarked under the new rule; dense pager mutex held across
  disk read.
- **goes:** the 779.9 vs 1049.6 t/s single-chunk figures (1049.6 is in no doc)
  -> internals/disk-streaming.md "Prefill order decides what a sweep costs"; the
  rest of the narrative is already there and in §4.0/§4.1.
- **checked:** paged_stream.rs:101-113 (lock over `sess.stage`);
  placement.rs:162,203,266; stream_fit.rs:125; infr-plat/src/mem.rs:485-584;
  vulkan-uma-memory.md:935-960. The reserve gap is the same one B62's "window is
  narrow" bullet holds. Cited: disk-streaming.md:13,927; deepseek.md:62;
  vulkan-uma-memory.md:1024; plan 05:11.
- **flags:** SECOND LOOK

### B49 — TRIM

- **reason:** the fix and its measurement are already written in the shader
  comment.
- **stays:** no GPU test guards `moe_topk.comp`'s full-softmax shift (needs f32
  subnormals kept: another driver, or DenormPreserve); cost of the serial
  `mx_all` scan unmeasured.
- **goes:** the history -> delete (moe_topk.comp:329-349 has it, figures
  included).
- **checked:** moe_topk.comp:349-352; no shader declares DenormPreserve
  (infr-core/src/emulate.rs:29); caps.rs:1157 `float_controls` exists. Not
  checked: whether the Xe1 or MX550 preserves denormals, which might unblock it.
  Cited: moe_topk.comp:94,316,349.

### `gemma4-shared-kv-unverified.md` — TRIM

- **reason:** every point is an unrun check or an unfixed older defect; only the
  intro is history.
- **stays:** Metal and tp/pipeline unrun on a stripped file; depth past 512 on
  the real file; no greedy-text compare; `kv_src_layer` never checks source
  window/head width; `has_wv` is presence-gated for every family, so a file
  missing `attn_v` runs V = K.
- **goes:** intro (what shipped, how verified) -> delete
  (tests/synthetic_gemma4.rs).
- **checked:** config.rs:519-525; session_init.rs:593-599 (`has_wv` has no arch
  gate); binders/mod.rs:236 (guard refuses per-layer embeddings). Not checked:
  whether another refusal catches a missing `attn_v`. No citers.

### B60 — TRIM

- **reason:** the three tests still gate on whole-vocabulary cosine.
- **stays:** replace the cosine in `gpu_seam_matches_cpu_qwen35moe`,
  `..._diffusion_gemma`, `..._diffusion_gemma_denoise` with a probability
  cosine, re-measured, and show a broken backend fails.
- **goes:** the 0.774/0.851 evidence -> testing/gpu-tolerance.md, at the "Kept,
  a whole-vocabulary logit cosine" table (:6470, cites B60); the 2026-10-28 docs
  sweep -> delete.
- **checked:** diffusion_gemma.rs:125,132,338,351; qwen35.rs:221. Wrong: "under
  the iGPU rule" is no longer a rule in AGENTS.md; the blocker is only that
  neither model is cached on this laptop (checked the HF cache). Cited:
  tolerance/metrics.rs:15, gpu-tolerance.md:6470, fixtures/deep_context.txt.

### B65 — TRIM

- **reason:** the grids named are still plain `dispatch`; the first paragraph is
  shipped work.
- **stays:** the overflow table. Absorb `pr-audit-findings.md`'s "Plain
  `Recorder::dispatch` sites" and `moe_ep_band_remap` bullets (old backlog),
  which are the same work with more sites (`matmul_native_cm8`, `tile_wg`, flash
  combine).
- **goes:** intro -> delete (`dispatch_wide` docs and
  `elementwise_ops_split_wide_grids`).
- **checked:** recorder/norm.rs:139,230,253; recorder/matmul_cm.rs:155-600;
  recorder/moe.rs:87,130; ops.rs:760. Recorder rmsnorm builds are already wide
  (norm.rs:26-208); only the eager ops.rs one is not. Cited only from
  `compute-limit-guards.md`.
- **flags:** SECOND LOOK

### `dsv4-graph-left.md` — TRIM

- **reason:** all bullets are open; done-work preamble and several explanations
  already live in docs/models.
- **stays:** real-file oracle (plan 09 S8); quantized KV on a V4 file unrun +
  unrotated-row error unmeasured; GPU compressed tier and chunked graph (S9,
  GPU-vs-CPU test); long prompt at `INFR_UBATCH=1` vs default on the real file;
  one sequence per session; ring round trip and per-step input allocation
  unmeasured.
- **goes:** the preamble -> delete (models/deepseek-v4.md "Status"); GPU-refusal
  detail is already in plan 09 S9.
- **checked:** deepseek4.rs:921,1494; dsv4_emit/mod.rs:44-46 (batched prefill
  CPU only). Overlaps `dsv4-real-file-on-cpu.md` (outside batch) on "no oracle
  on the real file". Cited: deepseek-v4.md:35,935; deepseek.md:140; plan
  09:20,65.

### `dsv4-attention-primitives.md` — TRIM (receives `dsv4-hyperconnect-ops.md`, -POOL, -HASH: one "V4 and its ops on GPU backends: gaps and perf" entry)

- **reason:** one feature split over four entries; keeping WIRING (correctness)
  and ORACLE (reference) apart.
- **stays:** Vulkan/Metal refusals (sinks and comp tiers, f16 `QkNorm{None}`,
  `Rope{backward}` dyn, `w_off` f16); CPU prefix widen unmeasured; Metal indexer
  never run at block ratio >1; V4 decode replay; ones-vector cleanup; plus what
  the three MERGE blocks list.
- **goes:** why-one-kernel prose -> delete (models/deepseek-v4.md "Attention
  primitives").
- **checked:** adapter.rs:418, lower/attention.rs:304, tp.rs:296-301,
  replay.rs:62, indexer.rs:131. Wrong: `decode_eligible` does not refuse
  HyperConnect* or weightless QkNorm (adapter.rs:465-482, `_ => {}`); only
  sinks/comp attention and f32 Rope refuse, and the seam excludes `deepseek4`
  whole (replay.rs comment repeats the claim). "gemma4 goldens" is obsolete
  (goldens are banned).
- **flags:** SECOND LOOK. Cited: deepseek-v4.md:142; plan 09:72,91,97.

### `dsv4-hyperconnect-ops.md` — MERGE `dsv4-attention-primitives.md`

- **reason:** op-level leftovers of the same V4 GPU/Metal work. must keep:
  ones-vector vs `Op::RmsNorm{weight: Option}`; `hyper_*` kernels unmeasured
  (`hyper_post` first); MSL `HC_MAX` has no drift test; real GGUF's
  `sinkhorn_iterations`/`epsilon` unread and the eps sites unpinned at 1e-6;
  generalise the ops before porting `glm5-next`, `deepseek41` or `qwen4exp`
  (plan 00-index:142 cites this).
- **checked:** adapter_tests/shader_bounds.rs:65; op.rs:72. Stale: "Blocked on
  the real model, not cached" - the V4-Flash file has run on CPU since
  2026-11-16 (`dsv4-real-file-on-cpu.md`, on another machine), so reading the
  two keys is possible there.
- **flags:** SECOND LOOK. Cited: deepseek4.rs:985; deepseek-v4.md:966; plan
  00-index:142; plan 09:96.

### `dsv4-compress-pool-op.md` — MERGE `dsv4-attention-primitives.md`

- **reason:** same GPU/perf list. must keep: whether a real forward can produce
  an all `-inf` window (0.0 vs ggml NaN); `+inf`/NaN scores unchecked and the
  gather's guarantee not verified; kernel untuned and unprofiled, CPU arm
  allocates scratch per block.
- **goes:** the deviation's reasoning is already in models/deepseek-v4.md
  "`Op::CompressPool`".
- **checked:** not checked beyond citers. Cited: plan 09:96.

### `dsv4-hash-moe-clamp.md` — MERGE `dsv4-attention-primitives.md`

- **reason:** same. must keep: Metal refuses `GatherI32` behind the softmax-only
  MoE assert; no `_dyn`/tape consideration; per-layer gather and clamp
  unmeasured; table bound as one buffer (no streamed twin); `batch > 1` unrun on
  Vulkan beyond the parity test; paged MoE refuses hash + clamp; strided/sigmoid
  forms refuse the clamp.
- **checked:** paged_moe.rs:151-153; lower/gated_act.rs:70;
  infr-metal/src/exec/misc.rs:398-405.
- **flags:** SECOND LOOK. Cited: exec/misc.rs:403 (repoint); deepseek-v4.md:228;
  plan 09:64,72,98.

### `dsv4-oracle-gaps.md` — TRIM

- **reason:** gaps and one decision are open; design and bisect are in the
  oracle doc.
- **stays:** two llama.cpp `5676dfbe0` defects (issue 32424 filed;
  `hc_mult == 4` assert unreported); rotation port; Vulkan not scored against
  llama.cpp; `hc_mult` 1/2 and quantized weights/tokenizer/decode unreachable;
  indexer selection oracle only to 131 tokens on one case.
- **goes:** scored-cases, csa tie bisect, 2-of-432 numbers, CI selection check,
  sums-file size -> models/deepseek-v4-oracle.md (mostly there, :40-100,
  :300-390).
- **checked:** synthetic_deepseek4_llama_cpp.rs:73,645,1445; no Vulkan twin
  there. Not checked: whether upstream fixed 32424. Cited: oracle.md:84;
  deepseek-v4.md:946.
- **flags:** DECISION port llama.cpp's Hadamard rotation (matches selections,
  costs 64 x 128^2 MADs per token per CSA layer) or keep unrotated keys;
  DECISION (small) report the `hc_mult` assert upstream or not.

### `coopmat-vendor-rules-unrun.md` — TRIM

- **reason:** the header "none of the non-RADV arms can be run" is no longer
  true; a few checks remain.
- **stays:** probe fields on discrete Arc and NVIDIA Turing+ (`warps_per_sm`);
  whether Intel `Tile8Only` is right (needs Alchemist); `INFR_COOPMAT_FORCE` not
  built (plan 13:249 owns it).
- **goes:** verification history -> delete (tuning/fixtures.toml records it);
  rule is in kernel-tuning.md after `gemm.cm8`.
- **checked:** caps.rs:513-551; fixtures.toml (measured: amdwin x3, radv x3,
  RPL-U, MX550). Stale: the AMD refusal hits only pre-RDNA3 (no matrix unit), so
  "large prefill regression" matters little. Cited: perf/vulkan-review.md:17;
  plan 13:249.

### `compute-limit-guards.md` — TRIM

- **reason:** the shipped guard is description; three gaps remain.
- **stays:** no 128-thread rmsnorm for sub-256 devices; cost of splitting at the
  spec minimum unmeasured (flat grids are B65);
  `minStorageBufferOffsetAlignment` fixed at 256, cost unmeasured.
- **goes:** enforced-limits paragraph -> delete (`caps::KernelLimits` docs).
- **checked:** recorder/dispatch.rs:57; recorder/binding.rs:7. Wrong:
  `workgroup_count_x` is read not "only" by the batched-MoE refusal - also
  adapter/linear_route/nc_tier.rs:47 and recorder/matmul_fma.rs:33. Cited from
  backlog only.
- **flags:** SECOND LOOK

### `wave64-gcn-unverified.md` — TRIM

- **reason:** GCN correctness on `main` is still unverified by anyone recorded;
  the rest is description and a settled failure.
- **stays:** run the GPU gate on a GCN card (issue 94); AMD Windows GCN unrun;
  speed unmeasured; probe covers one workgroup shape only.
- **goes:** mechanism/assumptions -> wave64.glsl header + kernel-tuning.md
  "Subgroup width and rows of a `params.glsl` kernel"; "KV capacity 0" bullet ->
  delete (not this path); integer-scan note -> wave64.glsl; `_sg16` and
  half-idle notes -> plan 10.
- **checked:** wave64.glsl; ops.rs:974; dispatch.md "0e" (:353-375). Stale: the
  reporter ran `main` 9151fbd2 on an RX 580 (pp512/tg128 completed), which the
  entry omits. Cited: tuning/fixtures.toml:146.
- **flags:** SECOND LOOK, OTHER MACHINE RX 580 (GCN)

### `subgroup-gemv-widths.md` — TRIM

- **reason:** both open items hold; the route/stem table is reference material.
- **stays:** time native 64 on a GCN card; model-level A/B of `gemv_sg.width=8`
  on the Xe1, then a row; `decode_gemv_bw` panics on the MX550 and prints whole
  GB/s.
- **goes:** how to reach the kernel per device and the old/new stem table ->
  kernel-tuning.md "Subgroup width and rows of a `params.glsl` kernel".
- **checked:** table.toml has no `gemv_sg` row; decode_gemv_bw.rs:174. Not
  checked: the panic. Cited: kernel-tuning.md:2399; plan 10:389.
- **flags:** OTHER MACHINE RX 580 (first item only; the Xe1 item is here)

### `per-architecture-tuning-left.md` — TRIM

- **reason:** most of it says what already works.
- **stays:** `MMV_MIN_ELEMS` still a constant with no tuning parameter (waits
  for a device that wants another value). Per-kernel subgroup widths are plan 10
  "Every subgroup width"; wave64 is the entry above.
- **goes:** table/row description -> delete (kernel-tuning.md).
- **checked:** adapter/choose.rs:491, used at linear_route/quantized.rs:656 and
  lower/linear.rs:347; `gemv_sg.width` (families/gemv.rs:275); `sg_width` for
  MLA (families/attention.rs:692). No citers.
- **flags:** SECOND LOOK

### `occupancy-constants-core-count.md` — TRIM

- **reason:** split-K measurements are still owed, but the "never executed"
  claims are now false.
- **stays:** A/B `split_k.scale_by_cu` on RADV, AMDVLK, NVIDIA, Intel (keep the
  command); integrated ubatch scaling unvalidated on a table-listed Intel iGPU
  (0xB080 -> 768 rows); attention split-K and `gemm_warp.wide_min_grid` not
  derived from CU count; `attn_split.*` duplicated in GLSL (plan 10 S11).
- **goes:** how the count is sourced and the XTX figures -> delete
  (`shader_core_count` docs, table.toml:20); A/B recipe may move to
  kernel-tuning.md at `split_k.scale_by_cu`.
- **checked:** caps.rs:403-475; infr-core/src/backend/submit.rs:24-36. Wrong:
  the NVIDIA branch runs on the MX550 (16 CUs, fixtures.toml); the Intel branch
  runs on RPL-U and returns 0. Cited: adapter/choose.rs:418; table.toml
  evidence.
- **flags:** SECOND LOOK

### `deepseek-mla-occupancy-arm.md` — TRIM

- **reason:** the tier shipped and its tables are already in the perf docs;
  decode occupancy is open.
- **stays:** split-K arm for `Op::Mla` (one workgroup per (row, head); 94.9% of
  decode GPU time at d2048); held-K form's mechanism unexplained; load column
  pairs in `kread`; Mla/indexer block replay (~0.44%, low).
- **goes:** `MLA_SG_KB` sweep table (only here) and what the tier changed ->
  perf/playbook.md "The held-K MLA variant"; the A/B table is already in
  perf/vulkan-long-context.md:950.
- **checked:** mla.comp:120-141; adapter.rs:374-381; no `mla_partial` shader.
  `INFR_NO_MLA_SG` is dead now (manifest.rs:665; use `mla.sg_enabled`). Cited:
  mla.comp:320; playbook.md:768; long-context.md:950; plan 09:101.
- **flags:** SECOND LOOK

### B62 — TRIM

- **reason:** most gaps stand, but the q8_0 rung it describes was removed by
  2a9e1f2e (2026-12-13, spill on by default, never auto-q8).
- **stays:** resident+spill vs stream-first unmeasured; two "explicit" sources;
  multi-slot/percentage skips the ladder; refusals at first generation; host
  tier not counted before load / over-counted; streamed window priced at full
  ctx; on-demand forks unchecked; multi-device and MoE have no spill rung;
  speeds unmeasured. Drop the "no q8_0 rung" wording and the whole "spill at the
  minimum keeps f16 / `clamp_rung`" bullet.
- **goes:** S3 reasoning is in plan 13; window figures in disk-streaming.md
  §3.8.
- **checked:** kv_spill.rs:525,741-757; ctx_fit.rs:715-760; tp.rs:785,
  ep.rs:455, pipeline.rs:538; `clamp_rung` is gone from code (plan 13:100 still
  names it: doc defect). Cited: moe/dense.rs:156, kv_spill.rs:726,
  ctx_fit.rs:76, spill.rs tests, plan 13; backlog ~6439.
- **flags:** OTHER MACHINE RX 7900 XTX (the ordering measurement as written);
  DECISION keep weights resident and spill (orchestrator's choice, owner may
  veto) or stream first; DECISION price the layer-major reserve below the full
  window (wider spill window, risks a guard refusal on long prompts) or not.

### `B-GPU-TEST-LIMITED-STALE-READING` (closed since, was `gpu-test-stale-budget-reading.md`) — KEEP

- **reason:** short, and `limited_with` still derives the limit from one
  unsettled reading.
- **checked:** pool/gpu_tests.rs:85-99 (`probe.vram()` once). 7b44deab (same
  day, later) reworked the filler with a settled `Room`, not this limit; not
  checked whether `fill_blocks` can still fail this way. The path is
  `pool/gpu_tests.rs`, worth adding. No citers.
- **flags:** OTHER MACHINE RX 9060 XT (only place seen)

### B63 — TRIM

- **reason:** the request is open; the "what exists" paragraph is pointers.
- **stays:** pp35000 + tg512 at depth 35000 with `INFR_PROF_OPS`, per README
  family; SWA flat-in-depth check on the whole model; qwen35/moe depth curve. It
  does NOT hold `long-context-priority.md`'s priorities: it must inherit prefill
  first then decode, 32K-128K and time to first token, CPU prefill/d32768, other
  iGPU models, XTX per-op profile, the accuracy rule, and (per batch 2) the
  append-cost item if that entry is dropped.
- **goes:** "what exists now" -> delete (perf/vulkan-long-context.md,
  perf/results.md).
- **checked:** no 35000 figure anywhere under docs/perf; README:48 "Supported
  models". Cited: vulkan-long-context.md:3; backlog `long-context-priority.md`.

### B70 — KEEP

- **reason:** short and true.
- **checked:** recorder.rs:164 (ceiling 1024); recorder_tests/moe.rs:549,631;
  largest routing test there is 160 experts. Worth one more clause:
  testing/synthetic-models.md:224 says a synthetic 512-expert model would cover
  it without the 72 GB pull. Cited: plan 33:166,301,314;
  synthetic-models.md:224.
- **flags:** SECOND LOOK

### `emulation-reduction-orders.md` — TRIM

- **reason:** plan 41 now owns the program (S0a-S0c done, S1 partly); this entry
  repeats it, but holds points the plan lacks.
- **stays:** pointer to plan 41 S2a-S6; the three unchecked items: native
  `inversesqrt` in `qk_norm_rope` alone (plan 41 S2a covers), split `ub32`
  attention path with f64 recompute, XTX with coopmat off.
- **goes:** GEMV order description -> delete (plan 41 S3, :405-415); "what would
  still flip" -> plan 41 "Risks and open questions"; the owner's 2026-12-12
  decline is at plan 41:510.
- **checked:** precision_table.rs:920-956 (`native_q4k` pending S5d,
  `orders: &[]`); emulate/order.rs; plan 41:1-8,405-447. Cited: plan
  41:6,413,437; plan 23:375,508; gpu-tolerance.md:837; backlog ~9389, ~9442.
- **flags:** SECOND LOOK

## Batch 5

### `int8-floor-lane-layouts.md` — TRIM

- **reason:** the cells still fail and plan 41 is the fix; most of the text is
  diagnosis.
- **stays:** under RADV gemma3-1b prompt 0 first fails on XTX/Raphael/9060 XT
  (unexplained); gemma3 prompt 1 decode kl_mean over on XTX; ERNIE passes on
  Raphael only by offset growth; Raphael qwen3 `gpu-ub32` prompt 2 decode
  undiagnosed; 12-row F16/int8 mixing unconfirmed against old tuning. Blocks
  `shadow-gate-switch-over.md`. Could instead be one entry with
  `emulation-reduction-orders.md`.
- **goes:** the XTX diagnosis (lane-layout figures 1.8416e-2 / 1.9320e-2 /
  1.053e-2, transcription 1.46e-2) -> testing/gpu-tolerance.md "Where the floor
  falls short" (1.053e-2 is not there now).
- **checked:** gpu-tolerance.md:830-891 (before/after table and Raphael
  baseline), plan 41 header and "What it unblocks". Cited:
  kernel-tuning.md:1709, gpu-tolerance.md:834, plan 41.
- **flags:** OTHER MACHINE RX 7900 XTX / Raphael (RADV)

### `paged-ring-heap-charge.md` — TRIM

- **reason:** the price code and its doubled-charge tests are in; the load
  measurement and two tests are not.
- **stays:** paged-MoE load with explicit `paging.ring` <= 246 MiB on the MX550
  plus `max_vram_tests` on both GPUs; pure UMA-mask test (`doubled_from`,
  actionable now, no hardware needed); `max_slot`-widened ring at 2x.
- **goes:** the landed code and `memory.staging_ring` scope -> delete (doc
  comments, staging.rs `staging_ring_doubled`).
- **checked:** moe_fit.rs:279-364, core pager.rs:722-730, staging.rs:464,521;
  seam_helper_tests/moe_fit.rs:847+ tests doubled=true with small slots only; no
  `doubled_from`; no MoE model in the HF cache. No citers.
- **flags:** OTHER MACHINE (orchestrator: the load waits for other hardware)

### `kv-granularity-cost.md` — KEEP

- **reason:** short, and the rule is still the buffer-sized one.
- **checked:** kv_spill.rs:96-116 (`committed * 2 + reserve`); docs/config.md
  "overflow does nothing" on UMA. The ~426 KiB figure is only in the backlog
  (`mx550-vram-reserves.md` is where kv_spill.rs:100 points).
- **flags:** OTHER MACHINE RX 7900 XTX (or another discrete card with large KV
  buffers)

### `B-VULKAN-BLOCK-ALIGN-DEBUG-ONLY` (closed since, was `block-alignment-debug-only.md`) — KEEP

- **reason:** every named entry still only `debug_assert!`s (with the
  orchestrator).
- **checked:** linear_mmv.rs:105,141,242,313; linear_kq.rs:95,191,394,549;
  linear.rs:272; matmul_fma.rs:31-32; `assert_native_k` checks.rs:88 is the
  release form. Not checked: that each adapter predicate covers the same
  condition.
- **flags:** SECOND LOOK

### B116 — TRIM

- **reason:** the last bullet is stale and the fixed-items intro is history.
- **stays:** (1) over-read test bites only in debug; (2) no
  destroyed-while-bound test; (3) submit / `end_command_buffer` / bind failure
  paths untested (same blocker as B48: could move there); (4) pager placement
  journal assumes one recording at a time (diffusion denoise, MTP bypass
  `StepGate`).
- **goes:** intro -> delete. Bullet "dense forget_unsubmitted and host-read
  ordering have no test" -> delete: pager/pager_tests.rs
  `every_placement_change_moves_the_dense_epoch` and
  tests/dense_tier_parity.rs:495 `a_failed_read_leaves_nothing_resident`.
- **checked:** host_parity.rs:1270, adapter_tests/moe.rs:97,225-239,
  adapter.rs:850-870, attention_prefill.rs:71; no submit-failure hook (only
  TEST_KERNEL_FAIL, TEST_DESC_SETS_LEFT, TEST_LIVE_PARAMS_FAILURE). No citers.
- **flags:** SECOND LOOK

### B120 — TRIM

- **reason:** the items still match the code; split by topic.
- **stays:** (a) `sample_topk` tg128 A/B owed to the owner (83e5dac3); (b) UMA
  without memory_budget never counts spill in `device_used`; (c) rebound-buffer
  replay drop is silent; (d) untested on narrower hardware: store_q8 subgroup
  pin, missing-feature call site, over-`maxStorageBufferRange`
  Activations/KvCache (-> `compute-limit-guards.md`); (e) head-padding and
  KV-store timings; two tests fail only under GPU-AV.
- **goes:** Q3_K one-word over-read and the `cmd_pool` Mutex note -> code
  comments (no record of who accepted leaving them).
- **checked:** alloc.rs:281-315,461; exec.rs:155-185 (no log); init.rs:23-29;
  `check_required_features` at init/capabilities.rs:248. Not checked: Q3_K
  decoders. No citers.
- **flags:** SECOND LOOK

### B131 — TRIM

- **reason:** the MTP half-restore bug is fixed; the rest belongs elsewhere or
  is a test gap.
- **stays:** (a) MTP snapshot failure still fails the request ->
  `mtp-unpark.md`, with "no test injects a failing copy into an MTP run"; (b)
  `seed_from` high-water and real-VRAM-refusal snapshot untested (turns.rs:330
  wraps a source `cached.len()` would refuse too); (c) DiffusionGemma "Paris"
  tests not re-run since the seeded RNG change.
- **goes:** half-restore bullet -> delete (ebda0c74, weights.rs:793-810); temp-0
  chunk dependence -> models/qwen35.md; B94 remark -> B94 entry.
- **checked:** mtp/spec.rs:414,557,959 (`?`),
  runner_tests/snapshot.rs:12,265,370. Cited: plan 13:5,25.

### B141 — TRIM

- **reason:** every listed weakness still holds by reading; explanation is long.
- **stays:** (a) Vulkan KV-format test: coopmat prefill tiers, multi-step decode
  (numeric), low-bit K and coupled low-bit, non-last rows; (b) Metal KV test
  pins a hash with no f16 control, `mtp_head_trunk_acceptance_rate` asserts
  nothing, no Metal parity for CopyStrided/Softmax/TopkMask/RmsNormAdd (MulVec
  only in an empty-tensor test), `mla_parity` identical-K; (c) in-process serial
  locks under nextest, SIMD tiers (B3).
- **goes:** exemption and probe text -> already testing/gpu-tolerance.md:6359;
  "read the cpu-goldens job time" -> delete (watch note; the job is ci.yml:240;
  job time not checked).
- **checked:** cpu_backend/kv.rs:144-300,466-515, metal.rs:200-215, mtp.rs:420.
  Not checked: the tier gates on the 7900 XTX. Cited:
  tests/fixtures/deep_context.txt (fixture text, leave it).

### B144 — MERGE `compute-limit-guards.md`

- **reason:** same open work: the limit refusals have only met played-down
  limits. must keep: no real driver below desktop limits has run them;
  `max_storage_buffer_range` has its own override (`TEST_BIND_MAX_BYTES`); the
  subgroup-size rule is not modelled.
- **checked:** lib.rs:263, buffer.rs:86, recorder_tests/grids.rs:11,35,148,
  gemm_dispatch.rs:67-104. Only citer: `compute-limit-guards.md` ("see B144",
  repoint).
- **flags:** SECOND LOOK

### `expert-gemm-grid-limit.md` — TRIM

- **reason:** still refused, not split; the fix recipe can shrink.
- **stays:** split the expert grid on `.z` (every `native_gemm_mmq_*`
  EXPERT_GRID arm, both recorders, a `Split` rule); paged-twin refusal has no
  test; no real driver at the limit seen refusing. The entry says Intel ANV
  reports 65,535, so the Xe1 may be able to show that (not checked).
- **goes:** the column arithmetic -> kernel-tuning.md, `moe_mmq` text, or the
  `expert_grid_x` doc comment.
- **checked:** recorder/checks.rs:113, moe.rs:331, matmul_experts.rs:148,238,
  recorder_tests/grids.rs:1050. Cited: plan 13:208, `compute-limit-guards.md`.
- **flags:** SECOND LOOK

### `device-class-pins-left.md` — TRIM

- **reason:** the guards are still debug-only class checks.
- **stays:** release builds check neither guard, and the runner's is a class
  match not a scope check (option: require a scope on CPU/Metal too and drop
  `FALLBACK_PINS`); MTP driver, `bench_vulkan`, DiffusionGemma,
  `forced_run_vulkan`, `greedy_tail_vulkan` not run on an integrated GPU (the
  Xe1 would do).
- **goes:** intro and the one-shot pins behaviour -> delete
  (placement.rs:680-710 documents it; its "not measured on a model that pins"
  stays as a clause).
- **checked:** placement.rs:728-767. Cited: plan 13:108.

### B146 — TRIM

- **reason:** all items open; review preamble is history.
- **stays:** (a) refusals/wrong sizing for unemitted shapes: `QkNormRope`
  x_stride+freq_factors, record-once Rope into a ring, `Op::Copy` of a block
  dtype sized by `unwrap_or(4)`; (b) two by-construction tests; (c) unread
  kernel bodies (coverage gap); (d) rmsnorm / deltanet_norm per-op timing.
- **goes:** "no push-constant mismatch found" -> delete.
- **checked:** lower/norm_rope.rs:181-183,295-303, lower/copy.rs:42,72,
  adapter_tests/gemv_choice.rs:703, linear.rs:503-510. Cited: plan 13:4.
- **flags:** SECOND LOOK

### `attention-temperature-mla-left.md` — TRIM

- **reason:** two claims are wrong and several paragraphs are already in
  models/deepseek.md.
- **stays:** (a) `_dyn` replay build if MLA/llama4 replays; fold temperature
  into Mla scale (unmeasured); (b) never run: Mistral-Large-3 graph on Metal,
  TP/EP/pipeline with AttnTemp, a real Mistral-Large-3 file, MLA magnitude != 1
  under wrappers; (c) deepseek32 synthetic load failure uninvestigated;
  deepseek2 YaRN rounding/factor<1 (read only); (d) three tests leave a recorder
  unfinished (VUID-05137).
- **goes:** oracle notes -> already models/deepseek.md:1066-1090.
- **checked:** ci.yml:475-482 runs infr-metal with --include-ignored, so "Metal
  kernel never run" is wrong (job result not checked); `tp/lower.rs` does not
  exist (`lower_tp_graph` in tp.rs, catch-all ~:399); moe.rs:590-665 and
  embed.rs:106-135 never `finish`. Cited: deepseek.md:1069, plan 13:121.
- **flags:** SECOND LOOK

### `paged-experts-slow-start.md` — TRIM

- **reason:** short already apart from the preamble; all four bullets hold.
- **stays:** the four bullets; dense-streaming still lacks `settle_vram_reading`
  (its only caller is binders/moe/expert.rs:80).
- **goes:** shipped preamble -> delete (disk-streaming.md §3.8 has it).
- **checked:** placement.rs:894-940, disk-streaming.md:709-727. Cited:
  disk-streaming.md:710, vulkan-long-context.md:136,142 (point at the old text
  at 62d39ce7, fine), plan 00-index:78.
- **flags:** OTHER MACHINE RX 7900 XTX and its iGPU (idle "held by others"
  reading); DECISION host tier with explicit INFR_DRAM_CACHE when the pager is
  dropped: release it (needs plan 15 R3) or drop with a log line until then

### `B-MOE-EXPERT-TILE` (closed since, was `moe-expert-gemm-tail-tiles.md`) — TRIM

- **reason:** the fix is in kernel-tuning.md; the leftovers are open.
- **stays:** tail-column support (declined for now, no record by whom); small-m
  id recorders outside the work splitter; capped path run at toy sizes only;
  small-m 9.5e-2 from CPU on the Q8_0 synthetic file, cause unchecked; GPU-AV
  not tried on the class.
- **goes:** routing near-ties note -> testing/synthetic-models.md;
  validation-layer note -> delete (kernel-tuning.md after `moe.int8_experts`).
- **checked:** linear_native.rs:613,697,832 (no `work_next`; the call at :171 is
  another path), tests/moe_batched_ffn_widths.rs:57, kernel-tuning.md:2900.
  Cited: kernel-tuning.md:2902.
- **flags:** SECOND LOOK

### B147 — TRIM

- **reason:** the capped items are planned slices; only a few leftovers are
  backlog work.
- **stays:** (a) llama4 chunked attention (plan 13 S6) and `.scale` tensors
  (S7), one line each pointing at the plan; (b) prefill chunk height reads live
  `ubatch_rows` where the ring uses the recorded one; (c) DiffusionGemma
  emitters never checked against a reference.
- **goes:** numeric differences and llama4 `sliding_window == 0` ->
  internals/math.md; the qwen35 layout refusal and review preamble -> delete.
- **checked:** config.rs:548, config/refusals.rs:30, runner/prefill.rs:137-139,
  decode.rs:595, plan 13:166-196; ref/ has no diffusion fork. Cited: plan
  13:4,29.

### B148 — TRIM

- **reason:** lost-GPU, the TP Add suspicion and part of the kernel-test list
  are stale.
- **stays:** (a) gemma4moe under EP (plan 13 S8); trailing `MoeFfn` refused;
  second KV refused under pipeline; (b) lost GPU: name the lost rank and test it
  (plan 13 S10); (c) f8cm unscaled weights; unused shader variants;
  `tp_record_copies` barrier (suspected); (d) no host parity: IQ4_XS int8 arm,
  f8cm, turbo quant/dequant, quant_kv, moe_topk grouping (only a routing-differs
  test); (e) sampler sort timing; whether the multi-GPU tests ran or skipped;
  build.rs list never read entry by entry.
- **goes:** decision is recorded (plan 13:32, delegated by owner 2026-11-13) ->
  delete the options. "No timeout, needs a decision" is wrong: bounded since
  1eff27ad / ca36ac41 (gpu_wait.rs).
- **checked:** tp.rs:330-337 requires both Add inputs replicated (d3520545),
  tp_sem.rs:417, kernel_precision/int8.rs:86,829 covers Q4_K/Q6_K int8,
  indexer.rs:187 has the CPU/Vulkan lightning_indexer check (delete from list).
  Not checked: the eleven variants. Cited: plan 13:4,32.
- **flags:** SECOND LOOK

### `mtp-unpark.md` — TRIM

- **reason:** still parked; one bullet is stale and the list splits.
- **stays:** (a) the gate and its options; (b) draft one position late; own
  embedding table never used; sampling/penalties lost; (c) sizing outside the
  context fit; `natural_stop` false, snapshot failure aborts, no `reply_budget`
  clamp; (d) MoE verify tier (`moe-switch-decisions-queued.md`); speed, forced
  PR 105-107 params and Windows unrun; graph builders/loader unread.
  `mtp-verify-bit-identity.md` is the same gate and could be folded in.
- **goes:** the cause narrative -> models/mtp.md; "read clean" list -> delete;
  `mtp_restore_delta` leaves state on failure -> delete (ebda0c74).
- **checked:** mtp/mod.rs:69, spec.rs:933-934,998, `resolve_own_embed_table` has
  no caller, cpu_backend/mtp.rs:525. Not rechecked: sizing bullet. Cited: plan
  33:122.
- **flags:** DECISION un-parking: f32 re-verify on tight margins, or give up
  token identity; and one shared speculative driver with Metal or not

### B155 — TRIM

- **reason:** two named details are wrong; the findings otherwise hold.
- **stays:** (a) `native_gemv_rm_v2` REG needs subgroup >= 16, unpinned (the
  default Q4_K decode GEMV); (b) streamed routing unverified on Arc,
  no-int8-dot, bf16 whole model; (c) tests that cover no production code; no
  unit test of `native_sg_choice`/`native_rm_choice`; unread `matmul_native_*`,
  `dispatch_gemv_chunked` and recorder GPU test bodies; mmq headers not diffed
  against llama.cpp; f16-coopmat tests pass by skipping; RM=1 doc vs `max_out`
  default (perf question).
- **goes:** history of the merge into `quant_linear` -> delete.
- **checked:** shader:73,129, linear_native.rs `linear_native_rm_v2_at` uses
  `be.kernel`; wrong or gone: `rm_maxout` is `gemv_rm.max_out`; nvfp4 mmq
  `ue4m3` uses `ldexp`, not `exp2` (delete that remark). Cited: plan 05:71.
- **flags:** SECOND LOOK

### B156 — TRIM

- **reason:** all items hold; long rationale belongs in disk-streaming.md.
- **stays:** split-path id dedup; group-touch ranking; `HostPager::fill` clone;
  test-only GpuPager surface and device LUT; DRAM tier sizing for MoE; §3.5
  claims a testkit fault `BlockIo` that does not exist (the "fourth copy"
  trigger has passed: at least five now).
- **goes:** group-touch rationale, LUT-window "declined" (no record by whom),
  DRAM-tier data point -> internals/disk-streaming.md §3.6.
- **checked:** paged_moe.rs:416-430, hostpager.rs:573, pager/mod.rs:248,610,638,
  disk-streaming.md:402. Cited: plan 06:55,88,121,315.
- **flags:** SECOND LOOK, DECISION rank resident experts by routed use (needs
  host or GPU usage record) or keep MRU group touch; skip the auto DRAM tier
  when smaller than VRAM

### B157 — TRIM

- **reason:** still open; gate description is history.
- **stays:** SmolLM3 (and llama4 rope layers) decode per token on Vulkan: `_dyn`
  f16 WriteKv or a cast fuse, then drop the gate terms; Metal's refusal paths
  have no Metal test.
- **goes:** replay-gate mechanism -> delete (code docs); busy-machine t/s ->
  delete (not a measurement).
- **checked:** cpu_backend/llama.rs:89 asserts no replay; metal exec.rs:353,
  exec/replay.rs:368-425; no refusal test under crates/infr-metal/tests. Cited:
  runner_tests/decode.rs:566, llama.rs:86, qwen3.rs:271,
  disk-streaming.md:1283,1389.
- **flags:** SECOND LOOK

### B184 — TRIM

- **reason:** the gap stands; per-op narrative is Windows XTX history.
- **stays:** RADV MoE row 0.88-0.94 (worse at short turns); int8 coopmat
  unmeasured on RADV RDNA4; no Q5_0/Q5_1/MXFP4 int8 build; no split-K; expert
  dp4a and quant passes; profile a whole decode token.
- **goes:** per-op figures, untried middle tile, `i8cm_q8_0`/`INFR_I8_ROW_SCALE`
  retirement note and the Q6_K word-overread proof -> perf/playbook.md,
  kernel-tuning.md and a shader comment; "README not re-measured" and
  paged-decode pointer -> delete.
- **checked:** perf/devices/rx7900xtx-radv.md:131-137, table.toml:23-33,
  kernels/gemm.rs:536-551, native_gemm_i8cm_kq.comp:52. Cited:
  CHANGELOG.md:7469, results.md:46, vulkan-long-context.md:1258,1291, plans
  09:86, 26:104, 27:332.
- **flags:** SECOND LOOK, OTHER MACHINE RX 7900 XTX

### B185 — TRIM

- **reason:** all four findings hold.
- **stays:** `PagedStream` carries no dispatch count; early cadence costs ERNIE
  ~1.5%; `seed_barrier` untested on this driver; no-prefill 4g decode 50 against
  82 t/s.
- **goes:** the figures -> plan 06, "A paged decode step, host and GPU". See the
  regroup note above.
- **checked:** paged_stream.rs:17-26, exec.rs:596-671. Cited:
  tests/paged_early_submit.rs:20, dense_stream.rs:97, plan 06:493.
- **flags:** SECOND LOOK, OTHER MACHINE RX 7900 XTX

### B186 — TRIM

- **reason:** all open; long explanations belong in plan 06.
- **stays:** reader reads slow the decode (cause unknown); one-expert-at-a-time
  throughput; partial-budget fill not designed; miss-rate gate untried; 6.7 s
  9-token prefill; mixed slot sizes, reader death mid-session and concurrent
  `fills_copied` untested; reader joined under the lock on two paths.
- **goes:** A/B narrative -> plan 06, "Filling a cache that holds the model".
- **checked:** pager/moe/fills.rs:280-375; moe_fill_parity.rs:321 covers a
  failed read, not a dead reader in a session. Cited: plan 06:640,837.
- **flags:** SECOND LOOK, OTHER MACHINE RX 7900 XTX

### B188 — TRIM

- **reason:** the figures owed and the Vulkan items are open; profiles are
  history.
- **stays:** (a) amdwin XTX/Raphael LFM3 device-page rows; (b) small-n head-gate
  kernel (machine-independent); (c) Raphael: nibble Q4_K, 64-token dp4a tile,
  saturating-dp4a A/B, Q6_K lm_head; unmeasured non-coopmat GPUs (the Xe1 can
  measure the dp4a and four-output paths); no dp4a counter for the int8-bound
  tests.
- **goes:** pp512 profiles, the unmeasured small-m / verify-batch notes of the
  four-output GEMV -> perf/playbook.md, "LFM3 on Vulkan: levers considered".
- **checked:** shader_builtin_lint.rs:111, 07732677, telemetry.rs (i8cm counter
  only), rx7900xtx-amdwin.md has no LFM3 row. Not rechecked: the head-gate GEMV
  route. Cited: cpu.md:1208, playbook.md:799,819, plan 37:316.
- **flags:** OTHER MACHINE RX 7900 XTX / Raphael (AMD Windows)

## Batch 6

### B189 — TRIM

- **reason:** the named tests all exist and the gaps are real, but most lines
  are facts.
- **stays:** Vulkan/Metal compared with the CPU only; no session test catches a
  one-token conv re-feed; ring snapshot resume covered on a chaining GPU only;
  seam_op_parity passes silently with no device (same work as B229's skip item,
  could move there).
- **goes:** d1 refusal, lfm2 not examined, the near tie (already on the test,
  cpu_backend/lfm3.rs:53) and the ring fallback note ->
  testing/synthetic-models.md (no lfm3 model doc exists); no record of who
  declined d1/lfm2.
- **checked:** synthetic_lfm3.rs:487, llama_dump.rs:76,101, snapshot.rs:468,510,
  seam_op_parity/main.rs:82, gpu_env.rs:141, config/lfm3.rs:89. Not cited
  elsewhere.

### B192 — KEEP

- **reason:** short, and the decision and two unmeasured items are still open.
- **checked:** gemm_i8cm_kq.enabled default false (tuning/families/gemm.rs:405),
  rows amd-proprietary-i8cm-kq and rdna4-off in table.toml, figures in
  gpu-tolerance.md "What int8 prefill activations cost" (:3637). Cited:
  deep_context.txt, cpu-activations.md:653, CHANGELOG.
- **flags:** OTHER MACHINE AMD Windows card outside RDNA4 (RX 7900 XTX),
  DECISION keep int8 coopmat prefill on by row on AMD Windows outside RDNA4; on
  (speed) or off (accuracy)

### B193 — TRIM

- **reason:** the items checked still hold; the prose repeats disk-streaming.md
  §9.
- **stays:** step 5 fusion (step 7 after it); unknowns (transfer-barrier cost,
  other vendors' address GEMVs, Qwen3-14B evicting shape, >4 GiB slot, f16/f32
  AUTO, Metal); misprices (resident footprint, layer-major reserve), MTP norm
  widening untested, unnamed norm guard, replayed hits uncounted, 4 skipped
  tiers, early submit for resident forwards, paged-MoE barriers, syncval recipe,
  baton unchecked, global epoch.
- **goes:** descriptions and figures -> internals/disk-streaming.md §9.
- **checked:** replay.rs:149 unfuse_streamed_adds, build/main.rs:243
  dead_streamed_twin, weights.rs:45, stream_fit.rs:161, mtp/weights.rs:188,
  graph/check.rs:10. Cited: weights.rs:43, stream_fit.rs:510,
  disk-streaming.md:995, plan 00-index:39, plan 18:675.
- **flags:** SECOND LOOK

### B194 — TRIM

- **reason:** nothing listed has changed in code.
- **stays:** commit charge uninvestigated (ties to B75);
  owned/multi-GPU/MTP/UMA/macOS weights not released (UMA unmeasured); Linux
  release never run on a model; a releaser thread per vulkan_moe_binder call;
  warn per weight; re-release per fresh binder; tied token_embd faulted back.
- **goes:** the figures and the MemAvailable remark -> setup.md "Windows memory
  accounting" (:279).
- **checked:** binders/moe.rs:111 (still PageReleaser::new per call),
  moe/bind.rs:344 (still warns per weight). Cited: setup.md:287.

### B195 — TRIM

- **reason:** the gaps checked are still in code; the rest is a review record.
- **stays:** SpecMetalChat ignores temperature/seed; DiffusionGemma and
  SpecMetalChat refuse logit_bias/min_p/penalties; no --min-p or
  general.sampling.min_p; top_k Option<i64> errors; MTP residual_dist quadratic
  and sample_from_dist zero draw; constrained_step rejection count; unread areas
  (MTP/DG sampling, shaders, recorder dispatch, CLI, tokenizer).
- **goes:** shipped serve behaviour and "Checked and found right" -> server.md
  (request fields).
- **checked:** seam/model/spec.rs:27-165 (req used for cancel only), :295,:308;
  sampling.rs:171,1083; server request.rs:42; no min_p in cli.rs. Not checked:
  GPU argmax/sample shaders. No outside citers; B137 is referenced by it.
- **flags:** OTHER MACHINE Apple (SpecMetalChat)

### B207 — TRIM

- **reason:** much is about TABLE rows that plan 23 S9 retires card by card, and
  two claims are stale. stays (independent of S9): int8 per-kernel op checks;
  dp4a_kq positions 0-2 unexplained; f16 coopmat accuracy; experts_hi leftovers;
  CPU production far on MoE; paged MoE not forceable; Op::MoeRoute at 4 sites,
  dst_scores/Metal refused, dual layers, router-to-expert path; (e) NaN;
  greedy-check gaps; marker list; turbo3 codecs; Qwen2.5 float; gate filter;
  tune check scope. stays (void only once EVERY card is switched;
  origin/intel/tolerance-stack switches Xe1 and MX550 only, AMD keeps TABLE):
  gemma Int8 smoke row (moved ends, thin margins), fine-row gap, FloatNoCoopmat
  repeats/other models, Vulkan1 rows, route_near_tie rule, real-MoE row, tests
  to convert, Windows row runs.
- **goes:** figures -> testing/gpu-tolerance.md. Stale: "Windows has not run the
  gemma rows" (gpu-tolerance.md:1080-1125 and the known-defect runs: RDNA4 and
  RDNA2 under AMD Windows passed gemma3; the measure_gpu_tolerance half was not
  checked); "every device but these two" (Xe1, MX550, RDNA4 have run). Not
  checked: whether the Windows MoE gate has run.
- **checked:** table.rs:181-250, gpu_tolerance.rs:1405,1583,1995,
  lower/moe.rs:65, paged_moe.rs:151, stack switch_over.rs:33 and plan 23 S9.
  Cited: table.rs, gpu_tolerance.rs, dispatch.md:176, math.md:1305,
  gpu-tolerance.md (many), plan 00-index.
- **flags:** SECOND LOOK, DECISION real-MoE row: keep default with no Int8
  routing check / move MoE to float kernels / experts_hi first, and may the gate
  carry a 13-19 GB model; gemma Int8 row: re-derive with moved ends or find the
  cause first

### B229 — TRIM

- **reason:** findings spot-checked are still so.
- **stays:** verify batches at floor 16 and attn_combine.comp unmeasured; three
  skip policies, no require-GPU switch, listing does not fail for a missing
  named device (absorbs B189's item); no host cover for windowed/canvas split-K;
  queue row cannot name an OS; kq_fma adds not precise; Q4_K spelling and digit
  strings.
- **goes:** how the noted helpers work and the "left by design" bullets ->
  gpu_env.rs docs (already there) / delete; no record of who accepted them.
- **checked:** attn_chunk.rs:54, bench_support/mod.rs:25,
  work_split_parity.rs:36-57, tuning/table.rs:34-47 (no OS field),
  native_gemv_kq_fma.comp:41. Not checked: route.rs/recorder.rs comments. No
  citers.
- **flags:** SECOND LOOK

### B226 — TRIM

- **reason:** the untagged kernels, lower-only calibration and untested paths
  checked are as described.
- **stays:** untagged kernels (proj, bf16cm, q8 cm tiers, MoE experts, nonfa
  attention, deltanet) and the whole-op MoeFfn; unbounded on cap-0; no refusal
  for uncuttable; observe_forward judges cut forwards; persistent recordings
  uncut; SmolLM3 two states; overlapping timestamps; the untested list; not-run
  list; RX 580 and 2 s fast-card limits.
- **goes:** prior-never-raised design and figures -> internals/dispatch.md "The
  work model" (no record of who decided "by design"; keep as open until the
  owner says).
- **checked:** work.rs:378-417, work_cut.rs:88,155, matmul_mmq.rs tag sites,
  submit.rs submit_cap floor 16. Cited: segmenter.rs:96, deep_context.txt,
  dispatch.md:74,89,426,538,688,759, kernel-tuning.md:2996, CHANGELOG.
- **flags:** SECOND LOOK, OTHER MACHINE RX 580 / RX 7900 XTX, DECISION should an
  explicit device.submit_dispatches=N pin the cap (user may exceed the measured
  bound) or only seed it (today)

### B227 — TRIM

- **reason:** the open items hold; the intro is history.
- **stays:** compute-ring reset time unmeasured; decode floor 16 (needs full
  gate); bf16 arm's MAX_GROUP_COUNT_X limit; precise/int8-vs-fp32 order
  unchecked on GCN; unreported-facts device; compute family on
  NVIDIA/Intel/RADV; batch-vs-decode and static-vs-replay cut differences;
  wide-output test cannot fail on XTX.
- **goes:** facts -> kernel-tuning.md "The RX 580 fork's contributions"; delete
  intro.
- **checked:** recorder/linear_native.rs:73, attn_chunk.rs:65,144,
  small_m_bench.rs:388, grids.rs:186, decode_min_chunk
  (families/attention.rs:502). Cited: deep_context.txt, dispatch.md:387,
  kernel-tuning.md:539, vulkan-decode-attn-chunk.md:13.
- **flags:** SECOND LOOK, OTHER MACHINE RX 580 / RX 7900 XTX on AMD Windows
  (check that card is still in the Windows box), DECISION decode_min_chunk on
  the XTX under AMD Windows: 16 (faster at depth <=256, changes sums under 2048
  keys) or 64

### B228 — TRIM

- **reason:** measurements and the declined idea already live in
  kernel-tuning.md.
- **stays:** desktop responsiveness unmeasured; Windows A/B confounded by the
  display; compute-ring lockup_timeout elsewhere; reconcile dispatch.md:382 and
  kernel-tuning.md:3142 with the 2000 ms reading; integrated-GPU default rule
  (check RADV hang budget first).
- **goes:** title's "display detection declined" and the rationale -> already at
  kernel-tuning.md:3325 (owner, 2026-11-22).
- **checked:** tuning/families/queue.rs (integrated -> graphics), table.toml row
  amd-proprietary-integrated-compute-queue. Cited: deep_context.txt.
- **flags:** DECISION queue.family on integrated GPUs: auto everywhere (the
  backlog's reading of the owner's decision, which as recorded is about display
  detection) or keep graphics

### B230 — TRIM

- **reason:** an open candidate; the reference reading is fact.
- **stays:** does a second queue help streamed uploads (driver family lists,
  overlap, sync cost, work bound), decided by one-queue vs two-queue t/s and
  upload time.
- **goes:** llama.cpp behaviour and the RADV queue families -> plan
  05-streaming-any-size.md.
- **checked:** no transfer queue in infr-vulkan init; not checked: llama.cpp at
  57291f2, vulkaninfo. No citers but B228.

### `decode-replay-frozen-cap.md` — KEEP

- **reason:** still so: replay keeps record-time segments and never feeds
  observe_forward; absorbs `chained-decode-unbounded.md`. stays (after merge):
  replay not re-cut on a cap change; chain unbounded while decode_submit_cap is
  0 (discrete before arming, and slow-discrete while split_prefill_only); both
  proposed tests.
- **checked:** adapter/replay.rs:230-330, recorder/recorded.rs:83, lib.rs:662,
  pacing.rs:145, dispatch.md:58-62. Cited: dispatch.md:74.
- **flags:** SECOND LOOK

### `chained-decode-unbounded.md` — MERGE `decode-replay-frozen-cap.md`

- **reason:** one open work: decode submits have no live time bound. keep in
  merged entry: the mock cap-0 execute_chain test against SUBMIT_DANGER_NS; the
  150 ms step is hypothetical.
- **checked:** recorded.rs:83 returns usize::MAX also when split_prefill_only,
  so "discrete, cap 0" understates it (slow discrete with a seeded cap of 64
  too; backend/submit.rs:74). Cited: dispatch.md:74.
- **flags:** SECOND LOOK

### `dispatch-base-twin-test.md` — KEEP

- **reason:** only twin_pipeline is tested.
- **checked:** ops.rs:319,646, ops.rs:868-876 (tests), recorder/work_cut.rs:200.
  Not traced: serve-loop consequence. Cited: dispatch.md:77.
- **flags:** SECOND LOOK

### `watchdog-ceiling-no-margin.md` — KEEP

- **reason:** short and true.
- **checked:** work.rs:84-99 (doc says "with no margin"; no record of who chose
  it), max_prior_gain work.rs:115; 2.06 s in infr-core/src/backend/submit.rs:40.
  Cited: dispatch.md:76.
- **flags:** DECISION margin on non-reset-prone devices: keep 0 or subtract one
  (the proposed test expects a margin)

### `submit-cap-ratchet.md` — KEEP

- **reason:** short and true.
- **checked:** pacing.rs:26-55 (arms on one sample, only tightens), :174-208.
  Cited: dispatch.md:76.
- **flags:** DECISION add cap recovery, or keep the one-way ratchet (safety over
  chained-decode speed)

### `B-INDIRECT-STALE-WORK-TAG` (closed since, was `indirect-stale-work-tag.md`) — KEEP

- **reason:** still a take() plus debug_assert.
- **checked:** recorder/dispatch.rs:140-144. Cited: dispatch.md:77.
- **flags:** SECOND LOOK

### B222 — TRIM

- **reason:** gaps still hold; mechanism and cost figures belong in dispatch.md.
- **stays:** dropped work undetected on replays, one_shot, staging ring, TP
  copies, no-timestamp queues (marker detector unbuilt, needs a decode A/B);
  integrated GPU's 10-20x wait cost unexplained, two alternatives;
  missing-timestamp check untested; serve with a poisoned backend not run;
  device leaked at teardown for long-lived embedders.
- **goes:** coverage description and alternatives' detail ->
  internals/dispatch.md "What the bounded waits cost decode" (:766) and section
  0c.
- **checked:** recorded.rs:135 (no timestamps), pending.rs:111,
  gpu_wait.rs:97,247,622; "not an option" has no recorded author. Cited:
  pending.rs:110, config.md:227, dispatch.md:77,400, deep_context.txt,
  CHANGELOG.
- **flags:** SECOND LOOK

### `dot-accelerated-without-feature.md` — KEEP

- **reason:** still the property bit alone.
- **checked:** probes.rs:590, init/capabilities.rs:323, families/gemv.rs:38,
  tuning/mod.rs:79; listing_facts probes.rs:559. "From 1.3 required" unverified.
  No citers.
- **flags:** DECISION fix by a features query in listing_facts, or by deriving
  dot_accelerated from the probed feature bit (or leave it)

### `vulkan-vendor-routing-questions.md` — TRIM

- **reason:** perf/vulkan-review.md already holds the detail, and the bm=64 item
  is partly stale.
- **stays:** gemm.cm8 and nc_mmq/nc_fma on Arc Alchemist; NVIDIA flash tile
  share of pp512; bm=64 only for G=1 and hd 512 (GQA 64-row builds exist since
  5d007ff9, off by default).
- **goes:** detail -> perf/vulkan-review.md, and fix its "no bm=64 variant"
  section (:37); delete the int8 dtype note (moot).
- **checked:** kernels/attn.rs attn_nc_fa_spv (rows=64 arms),
  attn_nc_fa.comp:63-70, families/gemm.rs cm8 default false. Cited:
  vulkan-review.md:9; plan 37:311 says to delete that doc and keep this entry,
  which conflicts with this sweep's goal.
- **flags:** OTHER MACHINE Arc Alchemist and a coopmat NVIDIA card (no machine
  of ours)

### `int8-quantize-fusion.md` — KEEP

- **reason:** short, not built.
- **checked:** quant_q8.comp is its own shader, no int8 output in rmsnorm.comp;
  dispatch counts at perf/vulkan-decode.md:427-467. Cited: vulkan-decode.md:467;
  backlog queue lines. Owner priority is recorded only here: keep it.
- **flags:** OTHER MACHINE RX 7900 XTX + Raphael

### `f16-gemv-structure.md` — TRIM

- **reason:** S1 is not routed; the measurements are already in
  vulkan-decode.md.
- **stays:** S1 (route native_f16*, pin >=8 lanes, hold ERNIE/LFM3 rows, measure
  f16_rows 1/2/4; the two GPU tests still owed on XTX), order model, S2, S3,
  rope/attn_kv per-call cost; owner order 2026-12-22.
- **goes:** profile and routing explanation -> perf/vulkan-decode.md "F16
  weights on the RX 7900 XTX" (:469).
- **checked:** float.rs:36 (no native_f16), linear_native.rs:200-204 builds,
  native_gemv_bf16.comp:138 MAX_SG=8, gpu-tolerance.md:7957 (Raphael only).
  Cited: backlog queue lines.
- **flags:** SECOND LOOK, OTHER MACHINE RX 7900 XTX

### `synthetic-fixtures-left.md` — TRIM

- **reason:** true by its synthetic_*.rs definition, but "fully dark"
  overstates.
- **stays:** logit fixtures for the listed archs; decode-path decision; order of
  work; 512-expert/KV-wrap variants; quant dtype coverage not recounted.
- **goes:** covered-arch inventory -> testing/synthetic-models.md.
- **checked:** arch.rs:242 ALL; stale: in-crate synthetic GGUFs exist for
  llama4, qwen3moe, ernie4_5-moe (runner_tests/weights.rs:956), qwen35, smollm3,
  qwen2, ernie4_5 (harness.rs, context.rs, decode.rs), not llama.cpp goldens.
  Cited: synthetic-models.md:7. also seen: tests/cpu_backend/bitnet.rs:15 names
  an individual's re-upload (gianni-cor), which AGENTS.md's model-source rule
  forbids.
- **flags:** DECISION extend the harness to decode/sampling/tokenizer/template,
  or declare fixtures load+prefill only

### `dispatch-seam-unknowns.md` — KEEP

- **reason:** all five are still unmeasured.
- **checked:** pacing.rs:87 ForwardClock, tests/dispatch_budget_probe.rs (knobs
  exist), INFR_KV_OVERFLOW (config/env.rs:214); no Metal probe found. Cited:
  backlog entry just above it (line 14464 of the copy).
- **flags:** SECOND LOOK, OTHER MACHINE Apple / 64 GB Raphael

### `mmv-host-reference-gaps.md` — KEEP

- **reason:** short; accepted for now by the owner (2026-12-23, recorded in the
  entry) with work to do.
- **checked:** tests/mmv_mw_parity.rs:161 Q23_HOST_BOUND=1.5e-7, :395 test.
  Replay figures not checked. No citers.

### `B-VULKAN-DENSE-PAGER-LOCK` (closed since, was `dense-pager-lock-per-op.md`) — KEEP

- **reason:** still locks per op.
- **checked:** adapter/exec.rs:767, lib.rs:715; pager installed by
  residency.rs:297 init_dense_pager and no removal found, so "read once per
  forward" looks safe (not proven). No citers.
- **flags:** SECOND LOOK

### `diffusion-sampler-rounding.md` — KEEP

- **reason:** the dim-1 fallback is still there.
- **checked:** shaders/dg_eb_sample.comp:123-160; test file
  seam_op_parity/eb_sample.rs. Metal samples on the host
  (metal/exec/sample.rs:137), so Vulkan only. No citers.

### `diffusion-tolerance-case.md` — KEEP

- **reason:** the precision log still counts the sampler graph.
- **checked:** adapter/exec.rs:128 begin_forward unconditional (is_forward,
  adapter.rs:137, is used by the splitter and VRAM log only),
  emulation/lookup.rs:75; no DG case in gpu_tolerance.rs; the stack does not
  touch infr-vulkan. No citers.
- **flags:** SECOND LOOK

## Items about the Xe1 and the MX550

- Rules: (1) the four S9 entries stay open until those commits are on main. (2)
  "answered by the mixed-phase rule": the topic doc names the rule and its date,
  2026-12-22. (3) history moves, but no open point/defect/unmade check goes with
  it (KV-PROBE-CHUNK, GEMMA-DECODE-ROPE-GAIN, merged entries). (4)
  NVSHAPE-COOPMAT2 keeps: accept side never reached, needs an RTX card. (5) I
  also WRITE the split-off entries that are not mine (LM-head follow-ups, KV
  fit); the orchestrator assigns them.
- DELETE after S9: `qwen35-mixed-decode.md`; `qwen35-mx550-mixed-prefill.md`
  (keep a line for the cause if open); `mrow-tail-mixed-phase.md` ((b),(c) as
  ideas to kernel-tuning.md at mmv_mrow.max_out_f);
  `known-defect-device-id-scope.md` (confirm at the rebase).
- MOVE: `gemma-decode-rope-gain.md` -> docs/perf/vulkan-decode.md;
  `kv-probe-chunk-followups.md` -> docs/perf/vulkan-uma-memory.md;
  `nvidia-coopmat2-unrun.md` history -> kernel-tuning.md at attn_flash.coopmat2,
  3 lines stay.
- TRIM ~10 lines: `mx550-untiled-int8-margin.md`; `nonfinite-bit-tests.md`;
  `xe1-mx550-beat-llama.md` (split: speed mine; LM-head follow-ups + test
  mirrors own entry); `experimental-int8-kq-warp.md`; `mx550-slow-mode.md` +
  `mx550-nvk.md` merge; `nvidia-backend-open-cost.md` +
  `first-weight-bda-block.md` merge (205 MiB, 64 MiB);
  `decode-attention-replay-anv.md`; `small-card-test-coverage.md` (room
  reconciliation -> docs/testing/; STREAM_CACHE five copies);
  `mx550-float-forward.md` (accuracy runs -> kernel-tuning gemm.kq_fma);
  `dmabuf-cross-driver.md`; `intel-igpu-performance.md` (keep 48 KiB builds,
  host-pointer import, EU count; wrong now: kq_fma false, 128 rows);
  `anv-uma-budget-guard.md` (mechanism -> vulkan-uma-memory.md; keep
  back-to-back opens, false ceilings, no CPU test); `anv-f16-round-trip-fold.md`
  (keep mlround); `nvidia-bar-room-overstated.md`; `mx550-vram-reserves.md`
  (KV-fit own entry; check plan 36); `unified-budget-drift-tests.md`;
  `xe1-rows-match-all-xe1.md` + `mx550-rows-on-windows.md` +
  `wddm-cap-nvidia-intel.md` merge.
- KEEP: `mx550-streamed-fp32-depth.md`, `xe1-verify-subgroup-width.md`.

## Merges, moves before cutting, questions and answers

- MERGES: `preload-fit-unpriced.md` -> B12; `dsv4-hyperconnect-ops.md`,
  `dsv4-compress-pool-op.md`, `dsv4-hash-moe-clamp.md` ->
  `dsv4-attention-primitives.md`; B144 -> `compute-limit-guards.md`;
  `chained-decode-unbounded.md` -> `decode-replay-frozen-cap.md`. Optional
  regrouping: paged MoE speed (B185, B186, sizing part of B156) and paged MoE
  correctness/tests; `long-context-priority.md` into B63 only after B63 takes
  over its list (batch 4).
- MOVE BEFORE CUTTING (only in the backlog): emulated-bound figures of
  `mx550-bonsai2-decode-bound.md`; offsets and arm C of
  `B-LFM3-F16-COOPMAT-PREFILL-FIRST` (closed since, was
  `lfm3-f16-coopmat-prefill.md`); RX 9060 XT gap figures of
  `bonsai-gpu-speed.md` (that machine's page); `float-prefill-tile-formats.md`
  gate/register figures; staging-ring release timing of
  `preload-fit-unpriced.md`; the owner's two wishes in
  `moe-switch-decisions-queued.md` (iGPU decode speed back without int8; MoE
  routing gap closed on CPU and GPU, not accepted).
- WAIT FOR S9: `mixed-precision-phases.md` (goes), `deep-tolerance-gaps.md`,
  `accuracy-workarounds.md`, one remark in `precision-s2-gaps.md`, parts of
  B207.
- WRONG TEXT ELSEWHERE: kernel-tuning.md "S6 done (PR 121" says q4k_packed_meta
  is off by default (it is on); plan 13 names clamp_rung (gone, 2a9e1f2e);
  perf/vulkan-review.md on bm=64 attn_nc_fa builds; plan 37 wants
  vulkan-review.md deleted and the entry kept.
- MODEL SOURCE: tests/cpu_backend/bitnet.rs looks for
  gianni-cor/bitnet_b1_58-large-TQ2_0, an individual's upload.
- CARD FACTS: maxComputeWorkGroupCount[0] is 2147483647 on the Xe1 and the MX550
  (so `expert-gemm-grid-limit.md`'s refusal can't be seen here);
  shaderDenormPreserveFloat32 is true on the Xe1, false on the MX550 (B49).
- QUESTIONS (R = my recommendation)
- Owner:
- 1 `mtp-unpark.md`: re-verify in f32 on tight margins, or give up token
  identity with plain greedy. R: re-verify.
- 2 `B-PR-AUDIT` (split over several files) item 10: edit the released 0.4.0
  changelog's MTP claims, or explain in the release that un-parks MTP. R:
  explain later.
- 3 `dsv4-oracle-gaps.md`: report the hc_mult assert to llama.cpp or not
  (posting on GitHub). R: yes, if still there upstream.
- 4 `deep-tolerance-gaps.md`: more RAM for the laptop, or a CPU reference with a
  lower host peak. R: the second.
- 5 B207: may the gate carry a 13 to 19 GB MoE model. R: only on machines with
  room, else the synthetic MoE.
- 6 `watchdog-ceiling-no-margin.md` (entry: owner's call): R: a small margin.
- 7 `submit-cap-ratchet.md` (entry: owner's call): R: keep one-way, but arm on
  two slow samples; measure first.
- 8 B228 queue.family on integrated GPUs: auto or graphics; the recorded
  decision covers display detection. R: keep today's setting until measured.
- Rules seem to answer (confirm only):
- 9 B192 int8 coopmat prefill on AMD Windows outside RDNA4: stays on while
  inside its rows. 10 `B-KQ-FMA` (split over several files) gemma-3 margin:
  stays on, inside its row. 11 `rope-scaling-left.md` DeepSeek keys: follow the
  reference. 12 `bonsai-fork-parity.md` q/k norm: follow the reference if the
  difference shows in the output. 13 `model-formats-left.md` dependency policy:
  AGENTS.md already asks per dependency. 14 B35 Metal paging: wait for a Mac.
- Measure first: 15 B62 + `resident-fit-clamps-context.md` spill or stream (one
  A/B, XTX and MX550). 16 B62 layer-major reserve. 17 B227 decode_min_chunk 16
  or 64. 18 B156 two paging policies. 19 B207 gemma-3 Int8 row.
- Orchestrator, technical: 20 `pooled-block-charge-left.md`. 21 B226 explicit
  submit_dispatches pins or seeds. 22 `dot-accelerated-without-feature.md` (R:
  derive from the probed bit). 23 `synthetic-fixtures-left.md`. 24
  `paged-experts-slow-start.md` host tier. 25 `dsv4-oracle-gaps.md` Hadamard
  rotation.
- ANSWERS (orchestrator, 2026-12-24; write "orchestrator", not "owner").
  Questions 1-8 are with the owner: stay open.
- 9-14 confirmed: name the rule in each entry's topic doc. MERGES agreed. I
  apply all when the sweep starts, same rules as the 26.
- `pooled-block-charge-left.md`: no change without a live budget until we have a
  device lacking VK_EXT_memory_budget; Pool holds the `live` flag itself: small
  to-do.
- B226: explicit submit_dispatches=N stays a starting point (pinning would
  switch off reset protection); open point to keep in front: untagged expert
  GEMMs on a slow device.
- `dot-accelerated-without-feature.md`: derive from the probed feature bit, so
  it can't disagree with caps.i8_dot.
- `synthetic-fixtures-left.md`: fixtures cover load + prefill logits only;
  decode loop, sampling, tokenizer, template stay with small real models; item 2
  is the work.
- `paged-experts-slow-start.md`: keep the host tier under explicit
  INFR_DRAM_CACHE, with a log line, until the arena can shrink.
- `dsv4-oracle-gaps.md` Hadamard: keep unrotated keys (equal in exact
  arithmetic; rotation costs work per token).
- `decode-replay-frozen-cap.md`: on the list right after the landing, with its
  proposed test.

## Batch 1, read again on a1e74dc4d

- `gpu-cpu-formula-splits`: one-row decode can take `deltanet_decode.comp`
  (aa9999735), which multiplies by a reciprocal, so "decode divides" holds on
  some routes only.
- `rope-scaling-left`: the DeepSeek keys are no longer a decision but work
  (follow the reference, orchestrator, 2026-12-24).
- `bonsai-fork-parity`: 6869bddd6 made part of it stale: Vulkan has block-sized
  builds, `gdn_v_grouped` is one `Op::HadamardPerm`, only Metal still has the 16
  KiB array. The 6-8% decode loss was measured before it.
- `bonsai-gpu-speed`: the "float decode only" bullets for `PTQ1_0` and `Q1_0`
  are stale, and the single-warp `deltanet_decode` kernel landed in aa9999735.
  Its `PQ2_0` int8 figures are no longer on the Xe1 and MX550 pages (8922bc0a9),
  so they must be moved before Slice A is cut. The RX 9060 XT gap figures belong
  to that machine's page.
- `llc-sweep-left`: plan 26 is gone, but the item says the run list is in it.
- `short-turns-at-depth`: the RX 7900 XTX page is newer: ERNIE is 0.670
  (pp2@d32k) and 0.665 (pp4@d32k), and Qwen3.6-35B (0.512, 0.496) is missing
  from the item.
- `lfm3-f16-coopmat-prefill`: closed by c06ae4437; its arm C figure (2.00e-4) is
  in the git history only.
- `docs/perf/vulkan-decode.md` still cites the old id `B-LLC-DECODE-GQA-CELLS`.
