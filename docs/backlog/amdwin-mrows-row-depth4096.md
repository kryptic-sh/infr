# The AMD Windows mrows row at depth: dropped, or judged by the gates

2026-12-14, updated 2027-01-02.

The candidate for the RX 9060 XT under AMD Windows is `attn_mrows.min_rows = 3`
with `attn_mrows.min_kv = 4096`. It failed the rule of 2026-12-14 at depth 4096
(Int8 decode logit deviation 3.2461e-2 against the default's worst of
2.5582e-2). The three accuracy gates have replaced that rule
([engineering rules](../contributing/engineering-rules.md#what-to-work-on)), so
the result no longer decides; its figures stay in
`docs/testing/gpu-tolerance/yarn-and-depth.md`, "The AMD Windows mrows row, the
spread".

**Likely not needed.** Sending these turns to flash with the GQA fold
(`attn_flash.min_rows = 4`, `min_head_rows = 16`, `gqa_fold = true`) is faster:
on the RX 9060 XT at `pp4@d16384` +178% on Qwen3-0.6B and +111% on 8B, against
+104% and +45% for this row (144.2 t/s to 400.6 and 293.6, and 68.1 to 143.8 and
98.8; Q4_K_M, `52f1da56e`, `attn_flash.sg_rows` on in every arm, 2027-01-02). If
that route passes the gates, this item closes. If it doesn't, take
`min_rows = 3` through the gates instead.

**Speed:** `min_rows = 3` takes pp3 and pp4 at 16k and 32k up by 21 to 105%, and
`min_kv = 4096` adds more at d4096 (figures:
[`kernel-tuning.md`](../kernel-tuning.md), `attn_mrows.min_rows`).
