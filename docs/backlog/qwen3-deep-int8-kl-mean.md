# Qwen3-0.6B at `d32768` on RDNA3 is over the deep bounds in int8

2026-12-25, figures updated 2026-12-27.

On the RX 7900 XTX under RADV, `gpu` (Int8) prefill at `d32768` is over the
`2.4e-3` `kl_mean` bound at chunk heights 4 to 7 (2.47e-3 to 2.86e-3), with the
rank bound of 1 broken at several of them. The default chunk height is inside,
and so is ub 5 with `mmv_mrow.prefill_int8=false`. Figures:
[`yarn-and-depth.md`](../testing/gpu-tolerance/yarn-and-depth.md), "Qwen3-0.6B
at 32k on RDNA3 against the 16k rows".

The emulated score of these cells, and the question whether 32k gets rows of its
own, are step 4 of [computed-limits](../plan/computed-limits.md): there is one
limit for every depth, so what stays over it is a defect.

**Left, if a cell is over its computed limit:**

- **Int8:** find what the multi-row int8 GEMV loses at depth, or run prefill
  activations in float. What that costs in speed at depth is not measured here.
- **Float** ([`flash-fold-fresh-acc-spread`](flash-fold-fresh-acc-spread.md)):
  the `attn_partial_bda` route at ub 2 first.
