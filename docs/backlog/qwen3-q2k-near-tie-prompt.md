# Qwen3-0.6B Q2_K's exact-match test sits on near ties

2026-12-26.

Decided (owner, 2026-12-26): `gpu_seam_matches_cpu_qwen3_q2k` and
`gpu_seam_matches_cpu_qwen3_iq4xs` move to the accuracy limits by the emulated
reference. No `TABLE` rows are added, and both exact tests stay until then.

Blocked on [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S9: a
switch per card or case that also gives a model without rows its runs, and the
rule that a mixed phase passes inside the strictest bound among its types
(approved; [`rdna-mixed-phase-switch`](rdna-mixed-phase-switch.md)). Then: a
`gpu_seam_tolerance_*` case per file, run on every card, seen to fail on a
planted mistake, and the two exact tests deleted in the same change.

The Q2_K test fails on the Xe1 (Mesa 26.3.1) and on the MX550 (620.85.02) at
`c04bf9276`, where the IQ4_XS twin passes on both. At `33035fedb` it also fails
on the RX 7900 XTX and the Raphael iGPU (RADV, Mesa 26.3.3), where the twin
passes. The twin passes with little room: its smallest lead is 0.184 nats, and
the largest shift of a top-2 score 0.255 on the Xe1 and 0.174 on the MX550. The
reference's lead over its second choice is as small as 0.079 nats along the 16
tokens. The Q2_K test's doc comment (a float GEMV matching token for token) does
not describe the int8 default.

Scored against the emulated reference by hand on the XTX (`33035fedb`, Mesa
26.3.3), all six runs of both formats were emulated:

- `gpu-float`, `gpu-float-static` and `gpu-kv-q8-float` passed;
- `gpu` and `gpu-ub32` mix F16-operand and int8 prefill Linears
  (`native_gemm_warp_q6k_*` beside `native_mmv_mrow_*`), and `gpu-float-ub32`
  mixes F32 and F16-operand: each waits for the mixed-phase rule;
- to look into as part of S9: Q2_K's int8 decode (`gpu` and `gpu-ub32`) is over
  its limit on prompt 0, `kl_max` 4.37e-2 at position 24 against 3.13e-2, cause
  unknown.
