# Qwen3-0.6B at `d32768` on RDNA3 is over the deep bounds in int8

2026-12-25, figures updated 2026-12-27.

On the RX 7900 XTX under RADV, `gpu` (Int8) prefill at `d32768` is over the
`2.4e-3` `kl_mean` bound at chunk heights 4 to 7 (2.47e-3 to 2.86e-3), with the
rank bound of 1 broken at several of them. The default chunk height is inside,
and so is ub 5 with `mmv_mrow.prefill_int8=false`. Figures:
[`yarn-and-depth.md`](../testing/gpu-tolerance/yarn-and-depth.md), "Qwen3-0.6B
at 32k on RDNA3 against the 16k rows".

**Open:**

- **The emulated score of these cells.** `measure_gpu_tolerance` does not
  emulate, and the deep gate has no chunk-height setting, so it takes a test
  change. It would say whether the int8 kernel computes what it should.
- **Decision, also for the float cells**
  ([`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md)): the
  `DEEP_TABLE` rows were measured at 16k and nothing holds 32k.
  - **Rows of 32k's own.** A missing row follows "How each value was set" (doc
    comment of `TABLE`, `tolerance/table.rs`), from the worst legitimate value
    over every device and configuration, so it needs 32k runs beyond this one
    card and model. The rows would be looser than the 16k ones, an accuracy gap
    at depth by `DEEP_TABLE`'s own rule, and the excess would still be listed in
    [`deep-tolerance-gaps`](deep-tolerance-gaps.md).
  - **A defect to fix.** 32k stays on the 16k rows. Int8 means finding what the
    multi-row int8 GEMV loses at depth, or running prefill activations in float,
    whose speed cost at depth is not measured here. Float means the
    `attn_partial_bda` route at ub 2 first.
