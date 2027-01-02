# Bonsai-1.7B `Q1_0` is over its `Float` row on the RX 9060 XT under RADV

2026-12-27.

**Tag:** vulkan · accuracy · tolerance · **Blocked on:** the cause, under study

`gpu_seam_tolerance_bonsai_q1_0` is expected to stay red on the RX 9060 XT
(`1002:7590`, RADV, Mesa 26.3.1). Measured at `dbc3dd9a1`, configuration
`gpu-float`, prompt 2, prefill: worst KL 7.9793e-6 (mean 3.7763e-7) against the
7.1e-6 of the `Float` row of `Bonsai-1.7B-Q1_0.gguf`. The distance comes from
the F16 cooperative-matrix GEMM: with `gemm.quant_coopmat=false` the same cell
measures 1.2797e-6 (mean 1.0617e-7).

A lead, not proven: RDNA4's cooperative-matrix accumulate bias
([`rdna4-coopmat-accumulate`](rdna4-coopmat-accumulate.md)), with
`native_gemm.comp` having no fresh-accumulator build.

**Left:** find the cause and fix the kernel or route. The row is not widened
without the owner's yes. It stops binding when the card is switched; that the
emulated run and the `Q1_0` float rows disagree is a question of
[computed-limits](../plan/computed-limits.md).
