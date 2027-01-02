# Discrete Xe1 prefill mixes int8 and f32 Linears, failing the emulated gate

2027-01-02.

On an Arc A750 `gpu_deep_tolerance_qwen35` at 8,192 tokens (Q4_K_M, commit
`3abe5c08a`, int8 run) stays inside every emulated bound with one code and with
two, yet the gate's verdict is FAIL: the prefill's Linears mix data types
(`PhaseMath::mixed`). The owner asked on #212 to carry the all-int8 / all-float
lineup rule across the Intel Xe1 kernels too, as
[the float lineup](../plan/float-lineup.md) did for the rest of the lineup:
`linear.ln` plus the single int8 gate, so a phase is one class and the emulated
gate can clear it.

**Cause:** `ssm_alpha` and `ssm_beta` (Q8_0, 16 outputs) fit no GEMM tile and
were the one f32 Linear in the int8 prefill. Since `6310131c3` (2027-01-02) the
row `intel-xe1-discrete-mrow-untiled-int8` runs them on int8; with it
`gpu_seam_tolerance_qwen35` on the A750 reports no mixed cell
([figures](../kernel-tuning/gemv.md#mmv_mrowuntiled_int8)).

**Open:** the verdict of the deep test's emulated gate with that row on (its KL
is recorded, whether it still fails is not), and whether the other discrete Xe1
rows need a lineup rule for other models.

**Evidence:** digitaloten's #212 comment of 2026-12-30 with the one-code and
two-code prefill and decode tables; the same comment shows deep `gemma-3`
clearing the emulated gate in both settings, so the mix is specific to the
qwen35 shapes.

**Related:**
[the same mix on the MX550, where the row is held](mx550-untiled-int8-margin.md),
[`gemm.float_cm8` prefill mixes f32- and f16-operand Linears](float-cm8-mixed-prefill.md),
[a bucket tail mixes data types on Xe1](mrow-tail-mixed-phase.md).
