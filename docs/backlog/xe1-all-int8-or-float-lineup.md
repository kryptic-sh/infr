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

**Open:** which Xe1 Linears in a qwen35 prefill take f32 kernels while the rest
take int8, and whether the fix is an int8 kernel for those or a lineup-class
rule on the rows that pick them (`intel-xe1-discrete-gemm-mmq-lo`,
`intel-xe1-discrete-mrow-untiled-int8`, `intel-xe1-discrete-gemm-mmq-wide`).

**Evidence:** digitaloten's #212 comment of 2026-12-30 with the one-code and
two-code prefill and decode tables; the same comment shows deep `gemma-3`
clearing the emulated gate in both settings, so the mix is specific to the
qwen35 shapes.

**Related:**
[Qwen3.5-0.8B prefill mixes F32 `native_q8_0` with int8 on the MX550](qwen35-mx550-mixed-prefill.md),
[`gemm.float_cm8` prefill mixes f32- and f16-operand Linears](float-cm8-mixed-prefill.md),
[a bucket tail mixes data types on Xe1](mrow-tail-mixed-phase.md).
