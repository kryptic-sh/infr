# RDNA3's float flash prefill is over the 16k bounds at `d32768`

2026-12-26, figures updated 2026-12-27.

**Tag:** vulkan · accuracy · tolerance

The `fresh_acc` and fold spread on the RX 7900 XTX under RADV passes at 16k and
not at 32k ([`yarn-and-depth.md`](../testing/gpu-tolerance/yarn-and-depth.md),
"Qwen3-0.6B at 32k on RDNA3 against the 16k rows").

**Open:**

- At 32k `fresh_acc` with the fold failed the spread rule in force until
  2027-01-02 against `fresh_acc` alone on one check, prefill mean KL: 1.68e-5
  against 1.61e-5, bound 1.4e-5. No row sets `attn_flash.fresh_acc`.
- The shipped default is over too: `kl_max` 2.10e-4 at ub 8 against 2.0e-4, and
  4.83e-4 on the `attn_partial_bda` route at ub 2.
- Whether these are defects: step 4 of
  [computed-limits](../plan/computed-limits.md) scores them against the emulated
  reference. 32k gets no rows of its own. What to look at first is in
  [`qwen3-deep-int8-kl-mean`](qwen3-deep-int8-kl-mean.md).
- Not run at 32k: the fold off with `fresh_acc` off, on the same tree. One
  model, one card.
