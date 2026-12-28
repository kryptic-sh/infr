# An RDNA4 RADV row for flash prefill at 2 to 7 query rows is held on accuracy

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

**Why it is held:** it fails the owner's rule (c) at 16k with the plain
accumulate: Qwen3-0.6B `gpu-float`, height 5, prefill KL 2.241e-4 against the
bound 2.0e-4 and the default's worst of 1.19e-4. The figures, and the runs with
`attn_flash.fresh_acc` on, are in `docs/testing/gpu-tolerance/findings.md`, "The
RDNA4 RADV flash few-rows row".

**What is left:**

- At 16k with `attn_flash.fresh_acc` on in both arms: heights 2 to 7 (only 8, 16
  and the default were run). Height 5 is the one that failed.
- At 32k with it on: the default arm at height 8, both arms at 16 and at the
  default height, then judge by rule (c). Whether to run 2 to 7 there is the
  orchestrator's call after that. The default route may be over the bound
  itself; if so, that is an item of its own.
- Then the row: its evidence, its PROVISIONAL `command` text replaced, and
  `fresh_acc` with it if the result rests on it
  ([`flash-fresh-acc-speed`](flash-fresh-acc-speed.md) measures its speed).
- The `gqa_fold` half needs its own A/B on this card
  ([`gqa-fold-rdna4`](gqa-fold-rdna4.md)).
