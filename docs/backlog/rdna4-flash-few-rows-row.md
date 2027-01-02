# An RDNA4 RADV row for flash prefill at 2 to 7 query rows, to judge by the gates

2026-12-14.

A row setting `attn_flash.min_rows = 2`, `attn_flash.min_head_rows = 16` and
`attn_flash.gqa_fold = true` sends 2 to 7 query rows over a deep cache to the
flash builds instead of the per-row split-K pass. Reported speed on the RX 9060
XT: pp2 to pp4 1.4 to 3.5x, pp8 1.05 to 1.37x, pp512 flat.

**Not landed:** the row (`radv-rdna4-flash-few-rows`, AMD RDNA4 under Mesa
RADV), to be written again with its tuning tests and snapshot. Its values were
provisional, pending an A/B against `attn_flash.min_rows = 4` and
`attn_flash.min_head_rows = 32`. The accuracy tests are on `main`
(`attn_flash_few_rows_tests.rs`); worth adding to their `case_pick` is an assert
that the fold build's plan follows the fold rule (`rows * g >= 8` folds, at the
16-row tile, `g` being the query heads per KV head), so that a change to it does
not pass as a skipped case.

**Judged anew.** It was held by the rule of 2026-12-14 (no worse than the
default's worst over a spread of chunk heights, against the fitted deep rows):
Qwen3-0.6B `gpu-float` at 16k, height 5, prefill KL 2.241e-4 against 1.19e-4.
The three accuracy gates have replaced that rule (owner, 2027-01-02;
[engineering rules](../contributing/engineering-rules.md#what-to-work-on)), so
that result no longer blocks it. Its figures stay in
`docs/testing/gpu-tolerance/yarn-and-depth.md`, "The RDNA4 RADV flash few-rows
row".

**What is left:**

- a chunk height for the deep gate, which takes no `INFR_TOL_UBATCH` yet; then
  gate 1 at 16k with `INFR_TOL_DEEP_EMULATE=1`, height 5 and the default, with
  the plain accumulate; gate 2; gate 3
  ([`real-text-accuracy-gate`](real-text-accuracy-gate.md));
- the speed A/B against `min_rows = 4`, and the `gqa_fold` half on its own
  ([`gqa-fold-rdna4`](gqa-fold-rdna4.md));
- then the row.
