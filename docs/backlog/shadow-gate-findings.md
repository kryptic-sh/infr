# Shadow-gate findings: the entries and runs still owed

2026-12-11.

The findings are in `docs/testing/gpu-tolerance.md`, "Shadow sweeps by device".
The `KNOWN_DEFECTS` entries that cite this item excuse them until they are fixed
or go stale.

Owed:

- **Entries for the RX 7900 XTX and the Raphael iGPU under RADV.** The runs of
  2026-12-13 printed LFM3-Q4 and Qwen3.5 on both, and ERNIE-Q4 on the iGPU, as
  `UNEXPECTED` (mixes, which are no longer failures, and `NotEmulated`;
  subsection "linux-xtx"), and `defects.rs` has no entry for them. The emulation
  has since changed to work per forward, so rerun those cells before entering
  them. The XTX's ERNIE-Q4 needs none.
- **The RX 7900 XTX under AMD Windows** has had no shadow run.
- **Mixed phases under [the mixed-phase rule](../testing/gpu-tolerance.md)**
  need a rerun on the RX 7900 XTX and the RX 9060 XT (RADV): enter what still
  fails or fix it, and score Gemma-3 and the MoE models on the XTX, which the
  2026-12-22 run left out.
- **Mixes on the Xe1, the MX550 and under AMD Windows** are judged by the same
  rule and have not been scored by the harness since, among them the `kq_warp`
  F32 tails and ERNIE-0.3B's F32 LM head on its 3-row `gpu-ub32` tail.
- **What a gate log of 2026-12-26, scored by that rule, leaves on the RX 9060 XT
  (RADV)** once it is switched: gemma-3-1b's first tokens on the 12-token prompt
  ([`short-prompt-int8-accuracy`](short-prompt-int8-accuracy.md)), and
  Ternary-Bonsai-2-2B `Q2_0` and `PQ2_0` on theirs, whose KL mean is 1.1 times
  the limit in the first tokens (1.61e-4 against 1.47e-4) and in the prefill
  (7.46e-5 against 7.04e-5). ERNIE, Qwen3-1.7B, Qwen3.5-0.8B and the deep gates
  were not in that log.
- **What the RX 9060 XT (RADV) gate run of 2026-12-24 (`70cb7b8e`) left open.**
  Gemma-3 `gpu` and `gpu-ub32` prompt 0 first-position `kl_max` and `kl_mean`
  were over their bounds. Its mixed phases are judged since and need a rerun.
