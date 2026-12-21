# 37 — Docs reorganization

**Status:** in progress. S0 (the backlog prune) is running in batches, top to
bottom; batch 1 landed as `29789791`. S1 (plan-index status corrections), S2,
S3, S4, S10 and S11 are done. S14 is partly done: `docs/server.md`, the
`docs/README.md` organization section, `AGENTS.md`'s "How the docs are
organized", the declined model families move and the `perf/benchmarking.md`
headings landed; its backends hub (`backends/vulkan.md`, `backends/cpu.md`) is
still open. S5 to S9, S12, S13 and S15 are not started. S14 ran ahead of S12 and
S13 because its files carry little conflict risk while other machines edit the
gpu-tolerance and kernel-tuning docs. S15a and S15b go ahead unless the owner
vetoes them.

Source: a read-only audit of `docs/`, `README.md`, `AGENTS.md` and
`CHANGELOG.md` on 2026-12-13. About 45 findings; every actionable one is in the
slices below. Findings that need no fix: every `.md` file is indexed and every
indexed file exists, all 10 device pages follow the mandated section order, none
of the 320 relative links is broken (anchors included), `CHANGELOG.md` has no
structural defect (its long releases double as release bodies), and 19 of 33
factual claims checked are accurate. The audit made no edits.

## Goal

The owner's rules, stated once; every slice below serves one of them.

- **`docs/backlog.md` holds only open work.** A shipped or closed item is
  deleted, not annotated; `git log` is the history.
- **Facts, measurements, decisions and declined ideas live in the doc that owns
  the topic**, not in the backlog, a plan or a second reference doc. A topic has
  one owner; the other docs link to it.
- **A plan is deleted when it ships.** What it left undone goes to the backlog,
  what it established goes to the owning reference doc, and its index line is
  marked done without a link. A reference doc does not depend on a plan's slice
  ids.
- **Device pages are owned by the machine they describe.** Only that machine
  edits a page under `docs/perf/devices/`, and only a measurement from it goes
  there.
- **Moves are kept apart from content edits.** A move-only commit changes no
  wording, so a reviewer can see that a move was only a move; links and indexes
  are updated in the same commit.

The doc-set rules (backlog is open work only, plan lifecycle, device-page
ownership) are written down in `docs/README.md`'s "How these docs are organized"
and summarized in `AGENTS.md`.

## Slices

A slice that touches a device page names the machine that must make that edit,
using the owner table in `perf/README.md` ("Device pages"): `rx7900xtx-radv.md`
and `raphael-radv-ddr5-6000-64gb.md` belong to the 9950X3D PC, Linux;
`rx7900xtx-amdwin.md` and `raphael-amdwin-ddr5-6000-64gb.md` to the 9950X3D PC,
Windows install; `rx9060xt-radv.md` and `raphael-radv-ddr5-5600-32gb.md` to
`linux-9060xt-infr`; `rx9060xt-amdwin.md`, `raphael-amdwin-ddr5-5600-32gb.md`
and the tune-show JSON to `windows-9060xt-infr`; `mx550.md` and `xe1-anv.md` to
`office-infr`.

### S0: the backlog prune

**Content, run in batches, top to bottom.** `docs/backlog.md` is about 19k
lines: one "Open" section, then review sections named by date. The prune deletes
shipped and closed entries, moves facts, measurements and declined ideas to the
doc that owns the topic, and re-verifies what stays. Batch 1 landed as
`29789791`.

The prune trap: code cites backlog ids. Every `backlog: "B-..."` id cited in
`crates/infr-llama/src` (the known-defects list, among others) must stay an open
`### B-...` heading, or the staleness tests that read them fail. Before each
batch, grep `crates/` for `backlog:` and `B-` ids and keep or re-point every one
the batch touches. A cited entry that is truly done is deleted together with the
citation, in the same commit.

S15b waits for S0 to finish, because the prune owns the content and S15b only
regroups what is left.

### S1: plan-index status corrections

**Content. Done in the change that adds this plan.**

- Plan 10: the index said "S1 done; S13a and S13b done; S13c+ planned". The
  plan's header says S13h and S13k shipped too, and `device.i8_dot` is gone from
  `tuning/families.rs` (`dc7c1144`). The index now says so. The shipped S13k row
  (one table cell of several thousand characters) is deleted from the plan's "5.
  Slices" table; its steps (a) to (d) and the one open item (the paged
  `moe.int8_experts` arm has no behavioural test) are in the plan's header.
- Plan 23: "S5i next" was stale. The plan says S5 (a to i), S6 and S8 are done,
  S7 is partly done (other-device runs owed) and S9's per-row `kl_max` floor
  landed (`66199bc8`).
- Plan 31: "S7d (Vulkan) next" was stale. S7d-1, S7d-2 and S7d-3 are done
  (`17cf6224` records that Vulkan no longer refuses EXL3).
- Plan 26: the status cell carried open work (the RX 9060 XT sweep, the Raphael
  d32768 run). It is now status only; the work is `B-LLC-SWEEP-LEFT` and
  `B-LLC-DECODE-GQA-CELLS` in the backlog.
- Status cells of plans 12, 23, 26 and 27 ran past 300 characters; each is now a
  phrase, the detail being in the plan file's own header.

### S2: staleness fixes

**Content.** Machine: any, except the device-page items, which go to the owning
machines.

- README "Scope", and `architecture.md` ("What shipped" table, "Risks / open
  questions"): both say an EXL3 `qwen3` directory runs on the CPU backend only
  and Vulkan refuses it. Vulkan runs it since plan 31 S7d-1, natively since
  S7d-3 (`17cf6224`).
- `config.md`, "The `INFR_*` keys that are deliberately NOT config": says "Three
  keys"; `manifest::NOT_MIGRATED` lists about 20 (`INFR_LLAMA_FIXTURE_OUT`,
  `INFR_EXL3_DUMP*`, `INFR_UMA_PROBE_*`, `INFR_MATH_BENCH_CPU_*`, `INFR_ACC_*`,
  `INFR_AQ_*`), and the doc names `INFR_TEST_GGUF` and `INFR_TEST_MODEL`, which
  the code does not track there. Say what the list is, without a count.
- `perf/vulkan-decode.md`: says the rows `amd-proprietary-rdna3-decode-gqa2`,
  `amd-proprietary-rdna2-integrated-decode-gqa2` and the Xe1 and MX550
  equivalents "set 2"; they were deleted when the default became 2 (`82100dd7`).
- `backends/metal.md`, "Remaining levers": says the codebook formats are not
  native on Metal; `crates/infr-metal/shaders/linear.metal` implements them
  (IQ2_XXS at least). The header still reads "State as of 2026-07-05". Delete
  the stale lever; S12 owns the rest of the section's open work.
- `perf/cpu.md`, "Cross-backend fast-kernel coverage": says "24/24";
  `perf/kernels.md` lists 28. `perf/kernels.md` owns coverage; replace the
  `cpu.md` section with a link.
- `perf/playbook.md`, "Benchmarking & comparing": points at a README
  "Benchmarking & profiling" section that does not exist. Point it at
  `perf/benchmarking.md`.
- README "Performance": cites the "2026-12-02 sweep" for the RX 7900 XTX under
  RADV; the device page's last full sweep is 2026-12-12 (`c3367895`).
- `perf/vulkan-q4k-packed-meta.md`: a command line uses `INFR_KQ_FMA_TIER`,
  which no longer exists.
- `kernel-tuning.md`: "the attention split counts stop at 8" is true of
  `ATTN_PREFILL_MAX_SPLITS` but `attn_flash.fold_max_splits` takes 2 to 64.
- `gatr` wording: measurement records say `agent-lock perf` 60+ times;
  `AGENTS.md` and `perf/README.md` say `gatr perf` (renamed in `9e0ae9af`). The
  "How a measurement is recorded" instructions use `gatr`; dated records keep
  the old name.
- Personal paths in reference docs (`diffusion-gemma.md`,
  `testing/reference-implementations.md`, `perf/benchmarking.md`, and the
  `00-index.md` notes): `~/Projects/mxaddict/...` and `~/Projects/scratch/...`
  become `ref/` checkouts or "the author's fork at `<commit>`".
- Device pages still name rows that no longer exist, a few in present tense in
  dated entries. Each machine edits its own page:
  - `radv-igpu-flash-min-rows`: `raphael-radv-ddr5-6000-64gb.md` (the 9950X3D
    PC, Linux).
  - `intel-xe-lp-anv-integrated-mrow-wide-out-f`: `xe1-anv.md` (`office-infr`).
  - `amd-proprietary-rdna2-integrated-q4k-packed-meta`:
    `raphael-amdwin-ddr5-5600-32gb.md` (`windows-9060xt-infr`). Grep the pages
    again when the slice runs; the list is the audit's, not exhaustive.

### S3: close plan 24

**Content, then delete.** Plan 24 shipped (done 2026-12-08, "kept as the design
record"), which breaks the plan lifecycle. Its "What still binds" section
duplicates `internals/math.md`, "On the GPU", in more detail than that doc has.
Merge the details (Dekker product versus `fma`, the RADV contraction behaviour,
the `exact_div` evidence) into `internals/math.md`; move the "Not covered" items
(`B-GPU-MATH-LEFT`, `B-METAL-ROPE-BUILTINS`) to the backlog if they are not
there; delete the plan file; mark the index line done without a link.

### S4: close plan 35

**Content, then delete.** S1 to S6 and S8 landed; only S7 (the Metal driver,
"waits on a Mac") remains. Move S7 to the backlog. Plan 35's "What exists today"
and "The decision" describe how the bench runner works: move that to
`perf/benchmarking.md`. Delete the plan; mark the index line done.

### S5: the rdna4-amdwin JSON move

**A move, then a separate content step, both by `windows-9060xt-infr`**, which
owns both pages.

`docs/perf/rdna4-amdwin/` holds `tune-show-Vulkan0.json` (RX 9060 XT) and
`tune-show-Vulkan1.json` (the Raphael iGPU, which is RDNA2, not RDNA4). The
directory name is misleading and its uppercase `V` breaks lowercase-kebab;
`fa2bfeae` folded the directory's README into the device pages and left the
files. Move them to `docs/perf/devices/rx9060xt-amdwin-tune-show.json` and
`docs/perf/devices/raphael-amdwin-ddr5-5600-32gb-tune-show.json`; update the
links in both device pages and the owner table in `perf/README.md` ("Device
pages").

The files are recorded output containing the parameters `device.i8_dot` and
`mmv_mw.warps`, both deleted. The move does not touch bytes. As a follow-up
content step, also by `windows-9060xt-infr`, the files are labelled as dated
snapshots or regenerated.

### S6: split `testing/gpu-tolerance.md`

**Move only.** About 4,400 lines. Cut along the seams the file already has, with
no wording changes, update links and the `docs/README.md` index:

- `testing/gpu-tolerance.md` keeps the core: "The comparison", "The three-way
  comparison: which CPU mode is the reference", "Path classes", "The greedy
  check", "The table", "Running it", "The command: `infr tune check`".
- `testing/precision-report.md`: "The precision report" and "Data-type offset
  report".
- `testing/tolerance-mutations.md`: "Mutations".
- `testing/reference-cache.md`: "The reference cache".
- `testing/tolerance-yarn-and-depth.md`: "Under YaRN", "A model directory as a
  subject", "At depth".
- `internals/gpu-int8-activations.md`: "The routed experts' outlier quantizer",
  "Mixing f32 and int8 prefill Linears", and the "Two int8 codes per activation"
  subsection (how a shipped feature works, not a test).
- `testing/tolerance-findings.md`: "The fp32 K-quant prefill GEMM in the float
  runs", "MoE routing, int8 against float", "gemma-3 on the non-coopmat dp4a
  tier".

The G4 history section and "Not measured" are left in place for S7.

### S7: prune `testing/gpu-tolerance.md`

**Content.** After S6.

- Delete "The exact and cosine GPU tests: what G4 did with each", about 115
  lines of retired-test history that cites tests such as
  `gpu_seam_matches_cpu_lfm3`, which no longer exist.
- Move "Not measured" (for example "A Mac owner would add ...") to the backlog.
- The file mentions "plan NN" 41 times and reference docs hold 13 links into
  `plan/`, which break as plans are deleted. Describe the mechanism instead of
  naming the slice, in this file and in the other reference docs that link into
  `plan/`.
- The reference cache and the data-type offsets each have a second home in plan
  17 and plan 23 S6 / `internals/cpu-activations.md` ("The emulated reference of
  production (plan 23 S4)"). The testing docs own them; the plans keep only
  unbuilt slices.

### S8: split `kernel-tuning.md`

**Move only.** About 1,200 lines under one `##` heading, everything else bold
paragraphs. Keep `kernel-tuning.md` as the hub and add `kernel-tuning/`:

- The hub keeps the opening (naming, `tune show`, `tune check`, `tune audit`),
  "Ladder values", and the closing parts (how to set a value, levels,
  `rows = false`, tuning-file paths, device limits).
- `kernel-tuning/gemv.md`: `gemv.*`, `moe.coopvec`, `mmv_mw.*`, `mmv_decode`,
  `mmv_mrow.*`.
- `kernel-tuning/gemm.md`: `gemm_proj`, the coopmat switches, `cm8`, `mmq`,
  `mmq_lo`, `dp4a_kq`, `gemm_warp`, `split_k`.
- `kernel-tuning/moe.md`: the MoE parameters.
- `kernel-tuning/attention.md`: the DeltaNet parameters and the attention
  families.
- `kernel-tuning/exl3.md`: the EXL3 parameters.
- `kernel-tuning/device-submit-queue.md`: the int8 mask, `llc_bytes`,
  `submit.*`, `queue.family`.

The measurement blocks stay in place for S9, and no heading is added or
reworded: S8 changes no wording.

### S9: `kernel-tuning` content

**Content.** After S8. Its first step is the heading conversion: where the old
bold paragraphs were section starts they become real `##` headings, so each part
has a table of contents. The device-page moves below go to the machine that owns
each page.

- Document the 28 registry parameters the doc does not mention:
  `attn_flash.{splits, max_splits, kv_per_split, target_wg, full_wg, min_rows}`,
  all `attn_pv.*`, `attn_split.{min_chunk, max_chunk, target_chunks}`,
  `quant_q8.*`, `rmsnorm.*`, `gemv_rm.*`, `gemv_sg.{min_out, max_out}`,
  `mmv_mrow.o4_*`, `gemm_i8cm_kq.l_fill_per_cu`, `attn_canvas.chunks`. The
  README's own example uses `attn_flash.splits`. The list comes from the
  registry at the time of the slice, not from this plan.
- Move the `gemm.float_coopmat` "Row (2026-12-12)" block (setup, speed and
  accuracy tables) to `devices/rx9060xt-radv.md`, by `linux-9060xt-infr`.
- Move the queue speed figures in "Which queue inference runs on" to
  `devices/rx7900xtx-amdwin.md`, by the 9950X3D PC, Windows install, or leave
  them to the changelog.
- Remove the replacement history ("It replaces `kernels.vulkan.dn_chunk_scan` /
  `attn_decode` / `mrows_attn`").

### S10: `config.md` content

**Content.** `config.md`, "What is tunable", misses 37 real config keys, for
example `paging.layer_major`, `paging.layer_major_rows`, `paging.early_submit`,
`paging.release_uploaded`, `paging.dram_bypass`, `kv.inline_decode`,
`kernels.vulkan.{nc_fa, mmv_decode, mmv_o4, mmv_m4, mrow16, f8_prepack, i8_row_scale, fuse_add, gpu_pos, ...}`,
seven `kernels.metal.*` keys, `multi.*_p2p` and `spec.mtp_*`. `AGENTS.md`
requires every config key to be documented there. Regenerate the list from
`config::manifest` at the time of the slice. Also move the paging prose from
`perf/benchmarking.md` (MoE expert placement, dense layer streaming, the size
grammar, the resident-BDA arena) to `config.md`, "[paging]", and
`internals/disk-streaming.md`; drop the migration-history paragraph at the end
of its "Library callers" section.

### S11: DeepSeek

**Move only, then content.**

- Move: split `models/deepseek-v4.md` (about 1,950 lines, with a duplicated
  `## 1.` heading) into the reference (status, "What a compressed layer
  computes", "Contracts the emit keeps", "`compress_ratio` is the master
  per-layer switch", "Sinkhorn hyper-connections", "The compressed-KV state
  machine", "Open questions: V4 only", "What was not covered");
  `models/deepseek-v4-oracle.md` ("llama.cpp over the synthetic file", "The
  synthetic llama.cpp oracle", the S7 and batched-prefill oracle findings);
  `models/deepseek-v4-prefill.md` ("Batched prefill", "Layer-major prefill on
  the CPU").
- Content: remove the dated build log ("Slice A", "Slice A2", "The HCA tier",
  "The CSA tier", "Build record", "Buffers, rewind and breaks", "What the
  reference moved past earlier records", the "LANDED" headings, the "this
  document as it stood" preamble) after salvaging facts; move the prefill
  numbers and "The CSA tier's CPU cost" to `perf/cpu.md`.
- Retitle `models/deepseek.md` ("DeepSeek support plan") as the DeepSeek
  reference; move its "Open questions: check these before trusting the above" to
  the backlog (plan 09 holds the open V4 work).
- The "1.28 s/token with a 12 GB cache" fact is stated in five places (README,
  `architecture.md`, `models/deepseek-v4.md`, plan 09, `perf/cpu.md`). The
  numbers live in `perf/cpu.md`, the status in `deepseek-v4.md`; the others
  link.

### S12: perf consolidation

**Content, with deletes.**

- Fold `perf/vulkan-decode-attn-chunk.md` ("Since this was written" banner,
  inline corrections, same split-K topic) into `perf/vulkan-decode.md`; delete
  it.
- `perf/vulkan-review.md` is all open work and already tracked as
  `B-VULKAN-REVIEW-OPEN`: merge its remaining facts into that entry; delete the
  file.
- `perf/vulkan-uma-memory.md`, "Weights that do not fit memory: the
  mmap/page-cache baseline" is disk-streaming phase 0: move it to
  `internals/disk-streaming.md`.
- `perf/playbook.md`, "Measurements moved from the backlog" (B7, B188, MLA and
  others): each to its topic doc or to the device page of the machine it was
  measured on, edited by that page's owner (the table above); the slice lists
  each item's target when it runs.
- `setup.md`, "Bounded iGPU benchmarks (2026-10-09)": to
  `devices/raphael-amdwin-ddr5-6000-64gb.md`, by the 9950X3D PC, Windows
  install, or to `perf/benchmarking.md`.
- Bench commands and reproduction steps are in four places
  (`perf/benchmarking.md`, `perf/results.md` "How to reproduce",
  `perf/playbook.md`, the README's "Performance"). `perf/benchmarking.md` owns
  them; the others link.
- Duplicates elsewhere: the HF cache lookup (README "Scope" omits
  `$HUGGINGFACE_HUB_CACHE`, which `architecture.md`, "Product surface" and
  `infr-hub/src/store.rs` include; `architecture.md` owns it); the
  device-exclusive rule in `perf/playbook.md`, "Hardware contention" (link to
  `AGENTS.md` and name `gatr`); MTP "parked" (stated four times; `models/mtp.md`
  owns it).
- Open work sitting in non-backlog docs becomes a backlog item or a link to one:
  `backends/metal.md` "Remaining levers", `perf/vulkan-uma-memory.md` "Owed",
  `perf/playbook.md` "Where the time went (campaign log, 2026-07)",
  `testing/gpu-tolerance.md` "Not measured" (S7), `internals/disk-streaming.md`
  "7. Decisions", `perf/cpu.md` "Worklist" (an empty pointer),
  `models/deepseek-v4.md` "Contracts the emit keeps" ("Still owed ...").
- Split or trim `perf/cpu.md` (about 970 lines; dated "measured" sections apart
  from the reference), `perf/playbook.md` (about 750) and `perf/benchmarking.md`
  (about 310, one heading).
- History narration to git or the changelog: `backends/igpu.md` ("Campaign
  log"), `testing/ci-matrix.md` ("**Landed.**" opener; also add the missing
  `macos` bench step, `fmt`, `docs` and `cron.yml` jobs),
  `testing/synthetic-models.md` (written as a proposal).

### S13: plan "as built" extraction

**Content.** Shipped content sitting in live plans is lost when they are
deleted. Move it to the owning doc, then trim the done slices from the plan:

- Plan 25 "S1, as built" (memory paths) to `perf/vulkan-uma-memory.md`.
- Plan 26 "S1, as built" and "S2, as built" (`llc_bytes`, the ladder) to
  `kernel-tuning/` (S8).
- Plan 27's landed S4 and S5 to `perf/vulkan-long-context.md`.
- Done 2026-12-15 with the plan closures: plan 28's S1 to S5 (Bonsai formats) to
  `models/bonsai.md`, plan 08's results to `internals/disk-streaming.md` §9, and
  plans 11, 12 and 17 to `internals/math.md`, `internals/dispatch.md`,
  `kernel-tuning.md` and `testing/gpu-tolerance.md`.
- Plan 06 (about 500 lines of "Measurements (2026-11-13)") to
  `internals/disk-streaming.md`.
- Trim the fix-round narrative now in `internals/dispatch.md` (about 300 lines
  of plan 12's S2 rounds, "S1 and S2, as built and measured") to what the work
  bound still rests on: the measured limits, the final defaults and the A/B
  tables; the rest to git history.
- Overlap between plans 12 (closed 2026-12-15), 16, 20 and 22 (the right kernel
  or precision for devices without matrix or int8 units; plan 22 waits on 23,
  plan 20's S8 and S9 depend on plan 10 S13): add a "depends on / superseded by"
  note to each index line, and consider folding plan 16 into plan 20.

### S14: new docs and the organization rules

**Content, new files.**

- `docs/server.md` from the README's HTTP section (about 120 lines: logprobs,
  `/v1/completions`, status codes, the auth and `Host` check, `/metrics`,
  `/status`); the README keeps a short summary and a link; index the new file.
- `backends/vulkan.md`, a hub taking `backends/igpu.md`'s lasting facts, and
  `backends/cpu.md` (the CPU backend is split between `perf/cpu.md` and
  `internals/cpu-activations.md`). One page per backend; `perf/` keeps
  measurements and `internals/` the cross-backend machinery. `docs/README.md`
  "Backends" links Vulkan instead of describing it in a paragraph.
- `docs/README.md`: a short "How these docs are organized" section stating the
  Goal rules above, and the correction of "Plans and backlog", which says the
  backlog holds "ideas considered and declined" against the rule that they live
  in the owning doc.
- Move the "Considered and declined" model families from `plan/00-index.md` to
  `models/adding-an-architecture.md` or a models index.
- Headings: `perf/benchmarking.md` (one `##` in about 310 lines) gets real ones.

### S15a: B-HANDOFF to `docs/handoff.md`

**Move only. Goes ahead unless the owner vetoes it.** `B-HANDOFF` (session
hand-off state, including "Shipped. v0.7.0") sits at the top of
`docs/backlog.md`. It is state, not open work. Move it to its own
`docs/handoff.md`, indexed from `docs/README.md`, and update every reference to
it (plan 32's status cell cites `B-HANDOFF`; grep `crates/` and `docs/` for the
id first, per the prune trap in S0).

### S15b: group the backlog by area

**Move only. Goes ahead unless the owner vetoes it.** After S0 is finished. The
backlog is one "Open" section followed by review sections named by date
("Whole-codebase review 2026-11-08", "Tokenization review 2026-12-07", and so
on). Group entries by area (for example Vulkan kernels, tolerance, models,
serve, docs, build and CI) instead of by review date. Entry ids and headings are
unchanged, so every `backlog: "B-..."` citation in `crates/infr-llama/src` and
every link into the backlog keeps resolving.

## Order

S0 and S1 first. S2 to S4 are small content slices. S5 is a move, then a
separate content step, both by `windows-9060xt-infr`. S6 before S7, S8 before S9
and S13. S11 and S12 are independent. S14 after S12 and S13 so the index it
writes is final. S15a any time; S15b only after S0.

## Verification

Docs only: `prettier --write` on every markdown file touched, and a link check
over `docs/**`, `README.md`, `AGENTS.md` and `CHANGELOG.md` (the audit's
320-link script, including GitHub-style anchors) after every move slice. A
move-only slice is checked by comparing the moved text against the original with
soft wraps collapsed. S0 and S15 re-grep `crates/` for backlog ids.
