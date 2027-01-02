# The int8 coopmat GEMM has one switch for every format

2026-12-26.

**Tag:** vulkan · accuracy · amd · tuning

`gemm_i8cm_kq.enabled` turns `native_gemm_i8cm_kq` on for every format at once.
The row `amd-proprietary-i8cm-kq` sets it for the AMD proprietary driver, so on
RDNA3 under AMD Windows `Q2_0` takes it too, and so do `Q1_0`, `PQ1_0`, `TQ1_0`
and `PTQ1_0`, which gained int8 prefill builds later (`9c6337076`). The row's
evidence is Qwen3, LFM3 and SmolLM3, no Bonsai model. On RDNA4 under that driver
`Q2_0` on this GEMM was far from the CPU reference
([`kernel-tuning.md`](../kernel-tuning.md)). The cause is unknown: a kernel
defect or the rounding of its int8 activations. The test below separates the
two, since it holds the kernel to the int8 decomposition. **What it does to
`Q2_0` on RDNA3 Windows is unknown:** nobody has measured whether it stays in
its bound there.

The row is to be removed
([`int8-prefill-accuracy-default`](int8-prefill-accuracy-default.md), owner,
2027-01-02). After that this matters only to somebody who turns the parameter
on.

**First:** on an RDNA3 card under AMD Windows, score Ternary-Bonsai `Q2_0` with
the parameter on and off.

**If a format has to differ:** make the parameter per format
(`gemm_i8cm_kq.enabled@<format>`, the unqualified name setting all), so that the
row can leave `Q2_0` off. `windows-9060xt/i8cm-per-format` holds a parked start
from 2026-12-26 on an old tree; write it on the current one.

**A test to add with it:** `i8cm_kq_matches_its_decomposition` runs one small
shape. Run `Q2_0` and `PQ2_0` `Linear`s through the adapter at an 8B model's
shapes too (in x out: 4096x24576, 12288x4096, 4096x6144, 4096x4096; 512 and 530
rows), assert that the large tile was dispatched with its grid, and hold a
sample of outputs that reaches every workgroup tile, and the edge rows and
columns, to the int8 decomposition: error at most 1e-5 of the absolute term sum,
a NaN output counting as a failure. Read the activation codes and scales back by
running `quant_q8` again on the same input. Print the signed mean error. No
result of such a run is on record.
