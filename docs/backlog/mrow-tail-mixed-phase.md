# ERNIE-0.3B's 3-row tail takes an F32 LM head

2026-12-21.

ERNIE-4.5-0.3B's prompt 1 `gpu-ub32` prefill tail (3 rows after the 32-row
chunk) mixes data types on the Intel Xe1 and the NVIDIA MX550: one Q6_K Linear
runs F32 `native_mrow_q6k` beside the int8 kernels. The Linear is the tied Q6_K
LM head (`out_f` 103424). It fails `mmv_gate` on `mmv_mrow.max_out_f` (65536 by
default) in `mrow_arm` and takes `MrowArm::F32`. Confirmed on the Xe1
(`Vulkan0`): a run with `INFR_TUNE=mmv_mrow.max_out_f=1000000` on main
`04ab732c`, `INFR_TOL_REFCACHE=on`, reported that cell's prefill as Int8 only
and passed with 0 UNEXPECTED. The ceiling is deliberate (it keeps vocab-sized
heads off the int8 multi-row GEMV), not a device row, so every device in the
bucket mixes. The MX550 entry holds its whole bucket. The Xe1 entry holds
integrated parts only: its set also names two-code int8, which comes from
`gemm.mmq_lo`; rows turn that on for integrated Xe1
(`intel-xe-lp-anv-integrated-mmq-lo`) and for the 16 formats on discrete Xe1
(`intel-xe1-discrete-gemm-mmq-lo`). Not run on the MX550 with the ceiling lifted.
The `ernie-0.3b-q4-gpu-ub32-int8-prefill-mixed-xe1` and `-mx550` entries in
`crates/infr-llama/src/tolerance/known_defects/defects.rs` hold the cells until
this is decided.

**Also under AMD's Windows driver** (26.12.1, gate runs on `dbc3dd9a1`,
2026-12-27): the same cell's prefill runs F32 `native_mrow_q6k` beside int8 on
the Raphael iGPU, and beside int8 and f16 on the RX 9060 XT; neither has an
entry. LFM3 Q4's `gpu-ub32` prompt 1 runs it too, with F32 `native_q4k`, on both
cards, held by `lfm3-q4-gpu-ub32-prefill-mixed-f32-i8-rdna2-win` and
`lfm3-q4-gpu-ub32-prefill-mixed-f32-f16-i8-rdna4-win`. The logs name the kernel,
not the Linear or why it takes f32; neither card was run with the ceiling
lifted.

**Run on a discrete Arc:** the ceiling is the same there, and with
`intel-xe1-discrete-gemm-mmq-lo` active the ERNIE `gpu-ub32` prompt 1 prefill
reported mixed Linear data types on the A750 as an advisory UNEXPECTED shadow
verdict while its binding Int8 row passed (PASS, closest Int8 decode logit_dev_max 3.5154e-02 <= 5.7000e-02 = 61.7% of limit; the advisory line names ernie-0.3b-q4 gpu-ub32 prompt 1 prefill Int8 mixed Linear data types, F32 Int8/b32 Int8/b32-two-code); the known-defect entry covers
integrated parts only.

**Decision it waits on:**

- (a) Keep the ceiling and hold ERNIE's tail as known. Costs nothing, keeps the
  mixed phase.
- (b) Lift the ceiling for `m >= 2` tails only. Removes the mix; needs a
  precision and a perf check on vocab-wide heads (the ceiling exists for a
  measured reason) and the MX550 run above.
- (c) Route a multi-row vocab-wide head to the int8 GEMM tier instead. Most
  work, keeps the GEMV off wide heads.
