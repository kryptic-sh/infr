# 27 — Attention at depth: the coopmat prefill and the small-m suffix

**Status:** planned 2026-12-03. S1 is built (`attn_flash_own.comp`, the
`attn_flash.row_own` switch and the `radv-rdna3-flash-row-own` row;
bit-identical, +3.7% on the 8B context load and +5.7% on its 8-row suffix at
32k, recorded in
[`../perf/vulkan-long-context.md`](../perf/vulkan-long-context.md), "The flash
tier at depth"). S2 is built (`0bcbdb9d`, Q held in A fragments; bit-identical,
8B Q6_K pp32000 1543–1553 → 1577–1584 t/s and pp8@d32000 123.0 → 125.8–126.2 t/s
on the same card). S1+S2 are on for the XTX under the AMD Windows driver too
(the `amd-proprietary-rdna3-flash-row-own` row, 2026-12-04). S4 is built
(`attn_flash_sg.comp`, `attn_flash.sg_rows`, 2026-12-04): bit-identical to
`attn_flash_warp` and `attn_flash_own` via `attn_flash_softmax.glsl`
(`precise float fs_s`), enabled on RDNA4 RADV (`radv-rdna4-flash-sg-rows`),
discrete RDNA3 RADV (`radv-rdna3-flash-sg-rows`, +19.2% to +44.5% on pp512 at
depth and +12.9% to +33.1% on pp32000 over `row_own`) and discrete RDNA3 AMD
Windows (`amd-proprietary-rdna3-flash-sg-rows`, +18.1% on 1.7B pp512@d32768 and
+26.7% on 8B pp8@d32768 over `row_own`). S5 (`attn_flash.gqa_fold`) is built and
landed on `main` (`931c1bb6`, `317f208c`, enabled on discrete AMD RDNA3 Windows
via `amd-proprietary-rdna3-flash-gqa-fold` and discrete AMD RDNA3 RADV via
`radv-rdna3-flash-gqa-fold`, +20.5% to +139.2% on pp8/pp16 at d16384/d32768;
RDNA4 RADV A/B owed in `../backlog.md`, `B-PLAN27-S5-GQA-FOLD`). S6
(`attn_split.rows_x`, 2026-12-17) is built and landed (bit-identical `-DROWS_X`
grid on `attn_partial.comp`, enabled on integrated AMD RDNA2 RADV via
`radv-rdna2-integrated-attn-split-rows-x` and NVIDIA MX550 via
`nvidia-mx550-attn-split-rows-x`, kept `false` on RX 7900 XTX RADV and Intel Xe1
ANV); S3 and S7 are not built. It starts from the measurements on this box
(`INFR_DEV=Vulkan0`, RX 7900 XTX under Mesa RADV 26.3.1, release at `4ac8c684`,
recorded in [`../perf/vulkan-long-context.md`](../perf/vulkan-long-context.md),
"The flash tier at depth" and "The split-chunk fix") against llama.cpp
`89a6a470`. It closes the kernel half of `B-SHORT-TURN-DEPTH`.

## Why

Two losses are left in attention at depth, and neither is a tier choice any
more:

- **The context load.** Qwen3-8B Q6_K pp32000 is 1488 t/s against 1688 (the 1688
  is llama.cpp's Qwen3-8B Q6_K `load@32k` in `../perf/devices/rx7900xtx-radv.md`
  at `0896dcde`, "2026-12-02 / 2026-12-03 sweep (superseded by 2026-12-12)"; the
  1488 is not recorded in the perf docs and first appears in this plan). A
  profile of `-p 32000 -n 0 -d 0` puts 59.1% of the device time in
  `attn_flash_warp` (37.6 s of 63.5 s, 10.9 ms a dispatch, 3456 dispatches) and
  37% in the Q6_K prefill GEMMs. The QK+PV work is about 268 TFLOP, some 9 s at
  the card's achievable fp16 rate; the kernel spends 37.6 s, about a quarter of
  what the machine can do.
- **The small-m suffix.** Qwen3-8B pp2/pp4 at d=32000 are 82/112 t/s against
  105/180, Qwen3-1.7B 253/301 against 190/330 (all from the 2026-12-02/03 sweep
  in `../perf/devices/rx7900xtx-radv.md` at `0896dcde`, "2026-12-02 / 2026-12-03
  sweep (superseded by 2026-12-12)"), and Qwen3-30B-A3B pp8 is 114.1 against 232
  (the 114.1 is the pre-fix figure in `../perf/vulkan-long-context.md`; that
  sweep's own 30B pp8@32k row is 139 against 232). A profile of the MoE at
  `-p 8 -d 32000` is 74.1% `attn_partial_bda` (14.44 ms, 14 dispatches at 1.03
  ms); the 1.7B is 83–92%.

Knobs already A/B'd and **not** the answer, all within noise:
`attn_flash.splits` 0/1/2/4/8 at pp16000 on the 8B (2040.6 t/s baseline,
2002–2045); `attn_flash.full_wg` 512/1024/1536 (2008–2040); `force_bm32=true`
(+1.3%, 2066.6); `INFR_SUBMIT_DISPATCHES=0` at small m; raising or lowering the
split-K chunk.

## What the code does today

### The coopmat prefill (`attn_flash_warp`)

The tier is `adapter/choose.rs`'s `flash_prefill_covers` (rows ≥ 64, or rows ≥
the `attn_flash.min_rows` floor with a KV span ≥ 8192 and `rows × KV heads` at
least `FLASH_MIN_HEAD_ROWS`), plus `hd == 128`, a causal mask (any score scale:
it rides a push constant) and a padded KV read that fits the cache. The kernel
is the register-tiled warp partial (`attn_flash_warp.comp`), picked because
`attn_flash.warp` is on; `-DSTAGE` and `-DDEQUANT` are opt-in and off.

The KV span **is** split across workgroups (`attn_flash_warp.comp:123`,
`:143-145`; the count comes from `Tuning::flash.count`, in the recorder's
`attention_prefill_flash`), so splitting is not the missing piece. What the
inner loop does, per 64-key block:

- reloads the Q tile from global for **every 16-column step** — 8 `coopMatLoad`
  A-fragment loads per block, per warp (`:191-194`);
- loads K from global as the B operand inside each row-warp, though the load
  depends only on `warp_c`: the four row-warps issue the same strided load
  (`:203-204`);
- stores S to shared and barriers (`:209-214`), runs the online softmax, then
  runs `FLASH_RESCALE_O` (`:250`) — a whole-tile pass through shared whenever
  any row's correction moved;
- reloads O from shared into four accumulators (`:307-312`), accumulates P·V
  with V loaded from global per row-warp (`:321-322`, `:342-343`), stores O back
  and barriers (`:349-352`, `:354`).

Shared memory is `Ss[BM·BN]` f32 + `Ps[BM·BN]` f16 + `Os[BM·HD]` f32 + the
masked V tile per subgroup: 62,208 B at BM=64 (`:105-118`). That is two
workgroups a WGP and too few waves to hide the operand latency, which is why the
kernel is latency-bound rather than MMA-bound.

### The small-m suffix (`attn_partial_bda`)

Pass 1's grid puts the query row in `y` (`attn_partial.comp:270`, the recorder's
`attn_kv_split_impl`), so every row re-reads the whole K/V from DRAM and each KV
head's slice is re-read `rows · group` times. The rows-batched tier
(`attn_partial_mrows`) is gated to `rows >= 12 && kv_len >= 8192`
(`batched_attn_ok`) at a fixed 256-key chunk. Flash at 2 rows pads to a 64-row
tile (32× the MMA work), which is why it loses 3× there.

### The MoE's 8-row cell

Four KV heads against the dense models' eight, so `rows × KV heads` is 32 and
`FLASH_MIN_HEAD_ROWS` holds it on the split-K partial. But `rows × group` is 64,
which is a full BM=64 tile once the query heads are folded into the tile's rows.
The third option is a GQA-folded flash tile, not either tier as it stands.

## Slices

| #   | Slice                                                                                                                                                          | Accuracy                        |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- |
| S1  | `attn_flash_own.comp`: O in the loop-carried accumulators, the rescale through a per-subgroup scratch instead of the 32 KB `Os` slab, selected by a new switch | bit-identical                   |
| S2  | Q staged once and held in A fragments; the per-block Q reloads gone                                                                                            | bit-identical                   |
| S3  | Double-buffered 64-key K/V staging with coalesced `uvec4` loads, A/B behind `attn_flash.kv_stage`                                                              | bit-identical; keep the winner  |
| S4  | Flipped ownership: 16 rows and the whole head dim a subgroup, subgroup-scope barriers in the loop (`attn_flash_sg.comp`, `attn_flash.sg_rows`)                 | bit-identical (landed)          |
| S5  | GQA fold into the tile's rows, a tile-fill gate replacing `FLASH_MIN_HEAD_ROWS`, the split count raised as the grid shrinks, a 16-row build for small m        | output bits may move; tolerance |
| S6  | Row-major split-K pass-1 grid (`-DROWS_X` on `attn_partial`), static `rows > 1` only                                                                           | byte-identical                  |
| S7  | Only if a cell is left: `attn_partial_mrows` at `SC_MAX = 1024` for rows 4–8 at deep kv                                                                        | measured; decline if it loses   |

S1–S3 are the occupancy and load-latency fixes and need no accuracy work; S4 and
S5 are the restructure and do. S6 is independent. S7 is last because its own
earlier pp4 measurement says it probably does not pay.

### S1 — O in the accumulators

Declare the four 16×16 f32 PV accumulators outside the KV loop; after the
softmax, when any `corr` differs from 1.0 (the existing uniform test), store
each accumulator's tile to a 1 KB per-subgroup scratch, scale by `corr[row]`,
reload, accumulate into them, and store them to `po` at the end. Delete `Os`,
`FLASH_RESCALE_O` and the per-block O load/store; keep the score slab and the
softmax cluster order exactly as they are, so the output is bit-for-bit the old
kernel's on the same split boundaries.

Files: the new shader, `build.rs` (the BM 16/32/64 builds), `gemm.rs`, the
recorder (`attention_prefill_flash`'s build selection and `flash_bm`), `lib.rs`
(`FLASH_SHARED_PER_ROW`), `adapter.rs`, `tuning/families.rs`.

Done when the raw-bit harness between `attn_flash_warp` and `attn_flash_own`
passes on the same device and input, and `infr tune show`'s LDS figure falls
from 62 KB to about 36 KB at BM=64.

### S2 — Q in A fragments

Stage the Q tile through the subgroup's scratch once and index the eight A
fragments by `kf/16` instead of `coopMatLoad` from `q` each time. The scale
stays in the softmax, where it is today, to keep the bits.

### S3 — staged K/V

One 64-key K tile and one V tile in LDS, copied by the whole workgroup with
`uvec4` loads and double-buffered so V for block `b` is copied behind QK and K
for `b+1` behind softmax/PV; `coopMatLoad` reads LDS. Zero-fill past `kv_len`.
Behind a switch, and kept only where it wins.

### S4 — flipped ownership (landed 2026-12-04)

Per subgroup: 16 rows × the whole head dim, a private 4 KB S/P slab, O fragments
for all 128 dims, and only subgroup barriers in the key loop (workgroup = 4
subgroups = 64 rows, 16 KB shared).

Landed as `attn_flash_sg.comp` behind `attn_flash.sg_rows` (ported from branch
`rdna4-linux/flash-sg-rows`, keeping the warp kernel's 4-lane softmax clusters
and `attn_flash_softmax.glsl` with `precise float fs_s` so the output is
bit-identical to `attn_flash_warp`, `attn_flash_warp_bm32` and `attn_flash_own`,
verified by `attn_flash_sg_matches_warp_bitwise`). Enabled by default on RDNA4
RADV (`radv-rdna4-flash-sg-rows`: +44.5–46.0% `pp512` at d32768 on RX 9060 XT,
Mesa 25.3.5; re-measured 2026-12-07 on Mesa 26.3.1, release build of `7fca4085`,
`pp512` at d32768: 1860.8 to 3297.8 t/s (+77.2%) on Qwen3-1.7B and 616.7 to
997.1 t/s (+61.7%) on Qwen3-8B), discrete RDNA3 RADV
(`radv-rdna3-flash-sg-rows`, 2026-12-17 on RX 7900 XTX Mesa 26.3.1: +44.5% /
+33.9% on 0.6B pp512 at d16384/d32768, +33.1% on 0.6B pp32000, +21.6% / +19.2%
on 8B pp512 at d16384/d32768, +15.1% / +17.3% on 8B pp16 at d16384/d32768, and
+12.9% on 8B pp32000 over `row_own`; `../perf/devices/rx7900xtx-radv.md`), and
discrete RDNA3 AMD Windows (`amd-proprietary-rdna3-flash-sg-rows`: +16.5% /
+18.1% on 1.7B pp512 at d16384/d32768, +10.0% / +8.3% on 8B pp512, +26.7% /
+25.3% on 8B pp8/pp16@d32768 over `row_own`; `../perf/vulkan-long-context.md`).

### S5 — the GQA fold (landed 2026-12-04)

Fold the query-head group into the tile's M rows; keep the unfolded kernel's
split boundaries for this landing (bit-identical per `(token, head)`), then
raise the split count to refill the grid, which can move bits on its own. Size
the partials scratch by the recorded split count instead of
`ATTN_PREFILL_MAX_SPLITS`, so a 32-split small-m dispatch costs megabytes.

Landed as `attn_flash_own_fold` behind `attn_flash.gqa_fold` (`931c1bb6`,
followed by `317f208c` `Ps` reuse and CU-aligned `fold_count`), keeping
`rows * nkv < 64` on `attn_partial` and enabled by default on discrete AMD RDNA3
Windows (`amd-proprietary-rdna3-flash-gqa-fold`, +38% to +262% across all 10
flash-admitted short-turn cells at 16k/32k on RX 7900 XTX) and discrete AMD
RDNA3 RADV (`radv-rdna3-flash-gqa-fold`, 2026-12-17 on RX 7900 XTX Mesa 26.3.1:
+20.5% to +139.2% across all 12 pp8/pp16 cells at 16k/32k on Qwen3-0.6B/1.7B/8B
with pp512 flat; `../perf/devices/rx7900xtx-radv.md`). RDNA4 RADV A/B remains
owed (`../backlog.md`, `B-PLAN27-S5-GQA-FOLD`).

This is the slice that closes the flash-admitted short-turn suffix cells (and
was verified against the CPU reference and `infr tune check`); no tolerance row
scores an 8–23-row suffix at depth (`B-TOLERANCE-SHORT-SUFFIX-DEPTH`).

### S6 — the small-m grid order (landed 2026-12-17)

Grid `(rows · group, n_chunks, nkv)` with `(row, head)` from x, chunk from y and
KV head from z, so every reader of one `(kvh, chunk)` K/V slice runs together.
Byte-identical; static `rows > 1` builds only, so the decode kernels and their
GQA grouping are untouched.

Landed as `-DROWS_X` builds of `attn_partial.comp` (`attn_partial_rx`,
`attn_partial_bda_rx`, and `_nohd` twins) behind `attn_split.rows_x` (default
`false`), verified bit-identical by `attn_partial_rows_x_matches_bitwise` on RX
7900 XTX (`Vulkan0`), Raphael iGPU (`Vulkan1`), Intel Xe1 ANV (`Vulkan0`), and
NVIDIA MX550 (`Vulkan1`). On RX 7900 XTX RADV the A/B was mixed (`+1.8%` /
`+6.6%` on Qwen3-8B `pp2`/`pp4@d32768`, `-5.7%` on Qwen3-30B-A3B `pp4@d32768`,
flat on `pp8@d32768`, `-3.3%` on Qwen3-0.6B `pp4@d16384`;
`../perf/devices/rx7900xtx-radv.md`), so it stays `false` there. On Raphael iGPU
RADV it won all 4 measured cells by `+4.9%` to `+30.0%` (`Qwen3-0.6B`
`pp2`/`pp4`/`pp8@d4096` and `pp4@d16384`;
`../perf/devices/raphael-radv-ddr5-6000-64gb.md`), enabled via
`radv-rdna2-integrated-attn-split-rows-x`. On NVIDIA MX550 it won all 5 measured
cells by `+8.3%` to `+24.3%` (`gemma-3-1b-it` `pp4`/`pp8`/`pp16@d16384` and
`Qwen3.5-0.8B` `pp4`/`pp8@d8192`; `../perf/devices/mx550.md`), enabled via
`nvidia-mx550-attn-split-rows-x`. On Intel Xe1 ANV it lifted `hd = 128` `pp2`
(`+10.4%` to `+19.2%`) when `attn_mrows.min_rows = 4` but regressed `hd = 256`
`gemma-3-1b-it` `pp4`/`pp8@d16384` (`-2.4%` to `-2.7%`); because lowering
`attn_mrows.min_rows` to `2` with `subgroup = 16` beats `rows_x` on `hd <= 128`
`pp2` by `+27.7%` to `+37.0%`, Xe1 lowers `attn_mrows.min_rows` to `2` and keeps
`attn_split.rows_x = false` (`../perf/devices/xe1-anv.md`).

## What each slice must move

One run at a time, two builds alternated over three rounds, raw t/s beside every
ratio (the project's measurement rule).

| Slice | Shape (`Vulkan0`)                                                                              | Expected                                               |
| ----- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| S1    | 8B Q6_K `-p 32000 -n 0 -d 0`; 8B `-p 8 -d 32000`                                               | a third workgroup a WGP at BM=64; the attn share falls |
| S2    | the same cells                                                                                 | less VMEM in the loop, a few percent                   |
| S3    | the same cells, direct against staged                                                          | a measurement; keep the winner                         |
| S4    | the same cells plus 1.7B `-p 512 -d 32768`                                                     | barriers out of the loop; 10%+                         |
| S5    | 8B `-p 2`/`-p 4 -d 32000`; MoE `-p 8 -d 32000`; 1.7B `-p 8`/`-p 16 -d 32000`; the context load | the 0.49–0.62× cells; the context load toward 2000+    |
| S6    | 8B `-p 2`/`-p 4 -d 32000` if still on the scalar tier                                          | L2 hit rate, or proof the re-read is cheap             |

```sh
infr --config <empty file> bench --dev Vulkan0 unsloth/Qwen3-8B-GGUF:Q6_K -p 32000 -n 0 -r 3
infr --config <empty file> bench --dev Vulkan0 unsloth/Qwen3-8B-GGUF:Q6_K -p 4 -n 0 -d 32000 -r 3
infr --config <empty file> bench --dev Vulkan0 unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M -p 8 -n 0 -d 32000 -r 3
INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr --config <empty file> bench --dev Vulkan0 unsloth/Qwen3-8B-GGUF:Q6_K -p 32000 -n 0 -d 0 -r 1
```

## Accuracy

- S1–S3, S6: the old build's output bit-for-bit on the same device and input
  (the raw-bytes harness `attn_flash_warp_bm32_matches_bm64_bitwise` uses),
  shallow, deep and masked-V.
- S4: bit-identical to the warp builds, shown by
  `attn_flash_sg_matches_warp_bitwise`.
- S5: may move bits, only where the folded and unfolded builds take different
  split counts.
- S4, S5: `infr tune check` on Qwen3-0.6B and -1.7B at the DeepTable rows, plus
  the deep gate from `docs/testing/gpu-tolerance.md` (the earlier RADV deep
  decode divergence, `B-DEEP-DECODE-DIVERGES`, was resolved by `afafc120`, which
  capped the decode split-K chunk at `SC_MAX` (512). The cause was `5b2206d3`'s
  past-16k `sc[GQA_G * 512]` LDS overrun, the same one behind
  `B-MX550-GEMMA3-16K-LOST` on NVIDIA and silent LDS clobbering on RADV.
  Verified 2026-12-10 on `Vulkan0` (RX 7900 XTX, RADV Mesa 26.3.1-arch1.3), on
  both replay and `INFR_SEAM_NO_REPLAY=1`: `gpu_deep_tolerance_qwen3` worst
  decode KL `7.89e-5` Float / `2.53e-3` Int8 / `6.72e-2` KvQ8, and
  `gpu_deep_tolerance_gemma3` `9.74e-5` Float / `2.59e-5` FloatNoCoopmat /
  `6.06e-4` Int8, all passing).
- Qwen3-8B Q6_K has no `infr tune check` row; its depth cells rest on the deep
  gate, as they do today.

## Tests and docs

- `adapter/adapter_tests/attn_choice.rs`'s
  `the_flash_prefill_tier_turns_over_with_kv_head_parallelism` gains S5's folded
  cases; the `ATTN_SPLIT` literals there only if a slice touches the split
  policy (S5 does, S6 does not); `attn_chunk.rs`'s pinned-chunk tests likewise.
- Kernel tests: `attention_prefill_flash_matches_cpu`,
  `attention_prefill_flash_rescale_skip_matches_cpu`,
  `attention_prefill_flash_masked_nonfinite_v`,
  `attn_flash_warp_bm32_matches_bm64_bitwise`, `attn_flash_warp_dequant_parity`,
  `attn_flash_coopmat_bda_parity`, and
  `flash_tile_picks_follow_the_shared_limit` for the 16-row build.
- Every new switch (`attn_flash.row_own`, `.sg_rows`, `.kv_stage`, `.gqa_fold`)
  is a `Param` in `tuning/families.rs`, a `fixture_snapshots` regeneration, and
  a line in `docs/kernel-tuning.md` and `infr.example.toml`.
- `docs/perf/devices/rx7900xtx-radv.md` gets the slice's raw t/s and ratio, and
  `CHANGELOG.md` the behaviour change.
- Verify gate: fmt, clippy, release build, nextest, and
  `RUSTDOCFLAGS="-D warnings" cargo doc`.

## Which boxes

- **This box** validates S1–S3 (bit-identical, RADV/RDNA3), S6, the S1/S2
  occupancy change on the Raphael iGPU (`INFR_DEV=Vulkan1`), and every A/B. The
  MoE A/Bs need the 17.3 GiB model and host-RAM headroom; run them alone.
- **Windows / AMD proprietary and RDNA4:** S1+S2, S4 (`attn_flash_sg`) and S5
  (`attn_flash.gqa_fold`) are measured and on for the XTX under the proprietary
  driver (2026-12-04: `amd-proprietary-rdna3-flash-row-own`,
  `amd-proprietary-rdna3-flash-sg-rows` at +18.1% over `row_own` on Qwen3-1.7B
  pp512 at d32768 and +25.3–26.7% on 8B pp8/pp16 at d32768, and
  `amd-proprietary-rdna3-flash-gqa-fold` at +38% to +262% on flash-admitted
  short-turn cells at 16k/32k, in `../perf/vulkan-long-context.md`); S4 is on
  for RDNA4 and discrete RDNA3 under RADV (`radv-rdna4-flash-sg-rows`,
  `radv-rdna3-flash-sg-rows`), and S5 is on for discrete RDNA3 under RADV
  (`radv-rdna3-flash-gqa-fold`, +20.5% to +139.2% on pp8/pp16 at 16k/32k). Only
  S3 remains owed on the XTX under the proprietary driver; S5 is owed on RDNA4
  RADV, and S1–S5 on the 9060 XT under AMD Windows.
- **Intel Xe1 / Arc (ANV)** runs the same flash kernels where f16 coopmat is
  present; the office session owes the ignored flash tests and its pp cells.
- **NVIDIA MX550** has no f16 coopmat, takes `attn_nc_fa`, and is unaffected by
  S1 to S5. Below 64 rows `attn_nc_fa` has its own floor,
  `attn_nc_fa.min_head_rows` (default `24`, `28` on the MX550, `16` on Xe1).

## Not in this plan

- The split count, `full_wg`, `force_bm32`, the submit splitter and the split-K
  chunk: already A/B'd and not the lever.
- `attn_flash.kv_bda` (then `INFR_KV_COOPMAT_BDA`): measured to regress ~0.8× on
  RADV/RDNA3.
- BN=128: two 64-key blocks a softmax round need 32 KB of scores plus 16 KB of
  probabilities even after S1 frees `Os`, which does not fit the staging budget
  at BM=64.
- The decode LDS K-tile and decode GQA grouping: both already measured, one
  declined and one landed as a ladder.
- llama.cpp's lazy `FL_TAU` rescale: it changes the arithmetic; the exact skip
  is already in place.
- The Q6_K and MoE prefill GEMMs (37% and 19% of their loads): plan 26 S4/S5 and
  `B184`.
- The Metal flash path and multi-GPU.
