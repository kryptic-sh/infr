# The AMD Windows mrows row fails rule (c) at depth 4096: drop it or narrow it

2026-12-14.

The candidate for the RX 9060 XT under AMD Windows is `attn_mrows.min_rows = 3`
with `attn_mrows.min_kv = 4096`. The owner's rule (c) judges it on a spread of
chunk heights 2 to 7 and the default
(`docs/testing/gpu-tolerance/yarn-and-depth.md`, "Gating a route change at
depth").

**It fails already.** The d4096 half of the spread is complete, and the row adds
an exceedance the default does not have: Int8 (`gpu`) decode logit deviation is
over its 2.9e-2 bound at heights 4, 5 and 6 (worst 3.2461e-2), where the
default's worst over the spread is 2.5582e-2. The five d16384 runs still owed
(height 5 with the row; 6 and 7, both arms) cannot change that. Figures: same
doc, "The AMD Windows mrows row, the spread".

**To decide (orchestrator):**

- (a) drop the row;
- (b) propose `min_rows = 3` alone. With `min_kv` at its default of 8192 no
  chunk of the d4096 case takes the tier. It needs its own spread at d16384 and
  d32768 on one build: the runs on record had `min_kv = 4096`, which also
  changes the chunks between 4096 and 8192. In those runs the row was no worse
  than the default at d16384 at every height run (2, 3, 4 and the default).
- (c) send these turns to flash with the GQA fold instead, **not measured**:
  `attn_flash.gqa_fold=true`, `sg_rows=true`, `min_rows=2`, `min_head_rows=16`,
  `min_kv_deep=4096`. An A/B of the default, the row and this arm is owed (speed
  at pp2 to pp4, d4096 to d32768, with pp8 to pp32 as controls, since `gqa_fold`
  moves those too), then accuracy. Only a profile of the arm exists (2026-12-14,
  Qwen3-1.7B `Q4_K_M`, `633b548e`, 26.11.2, one `INFR_PROF_OPS=1` run a cell;
  kernel time a dispatch, without the combine pass of 5 to 20 us): at d4096 pp2
  122.3 and pp3 123.2 us (`attn_flash_warp_bm32`), pp4 68.0 us
  (`attn_flash_own_fold_bm16`); at d16384 470.1, 471.4 and 233.9 us on the same
  kernels.

Recommendation (not an answer): (b), since the d16384 runs so far show no
exceedance the default does not have.

**Speed:** `min_rows = 3` takes pp3 and pp4 at 16k and 32k up by 21 to 105%, and
`min_kv = 4096` adds more at d4096 (figures:
[`kernel-tuning.md`](../kernel-tuning.md), `attn_mrows.min_rows`).
