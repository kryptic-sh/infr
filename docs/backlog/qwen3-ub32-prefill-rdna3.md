# Qwen3-0.6B's `gpu-float-ub32` prefill is 3% over its bound on the RX 7900 XTX

2026-12-07.

`gpu_seam_tolerance_qwen3` fails one row under RADV: prompt 2, prefill KL
8.7249e-5 at position 155 over 8.5e-5. The same row passes on the RX 9060 XT
(RADV 4.118e-5; AMD Windows) and on the Ryzen 5 7600 iGPU.

**Diagnosed** (`docs/testing/gpu-tolerance.md`, "The table"): the f16-operand
tile's rounding at a noisy position. Every change of summation order draws
another value, and `8e0a650a`, which made the RoPE angles exact, moved this one
over. It is not a split-K defect.

**The bound stays as it is.** The resolution is
[tolerance-by-data-type](../plan/tolerance-by-data-type.md)'s: the shadow gate,
which judges the GPU against the emulated reference, passes this cell (3.545e-5
against 1.026e-4), and S9 makes it the binding gate. Until S9 is on for this
card the row stays failing. Close this item then.

Not explained: why `gemm.kq_fma` is never dispatched in that run on the XTX.
