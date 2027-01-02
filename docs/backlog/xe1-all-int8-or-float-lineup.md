# Do discrete Xe1's tuning rows mix int8 and f32 Linears on other models?

2027-01-02.

On #212 the owner asked to carry the all-int8 / all-float lineup rule across the
Intel Xe1 kernels too, as [the float lineup](../plan/float-lineup.md) did for
the rest: `linear.lineup` plus the single int8 gate, so that a phase computes in
one class.

For Qwen3.5-0.8B, where the mix was found, the int8 run is settled. Its
`ssm_alpha` and `ssm_beta` fit no GEMM tile and ran in f32 until the row
`intel-xe1-discrete-mrow-untiled-int8`
([figures](../kernel-tuning/gemv.md#mmv_mrowuntiled_int8)); the int8 run of the
deep test at 8,192 tokens now passes the emulated gate on an Arc A750 with no
mixed types ([figures](../kernel-tuning/gemm.md#gemmmmq_loformat)). The test's
float runs were not scored.

**Open:** whether the other discrete Xe1 rows need a lineup rule for other
models. Plan S7 of the float lineup does not answer it: it compares float with
int8 on the two AMD cards. Deep gemma-3 ran unmixed on the A750 (@digitaloten on
#212, 2026-12-30). ERNIE-0.3B's 3-row tail still mixes there
([item](mrow-tail-mixed-phase.md)), and so does `gemm.float_cm8`, which is off
by default ([item](float-cm8-mixed-prefill.md)). The other models on the gate's
list have to be read for `mixed Linear data types` at default tuning.

**Related:**
[the same mix on the MX550, where the row is held](mx550-untiled-int8-margin.md).
