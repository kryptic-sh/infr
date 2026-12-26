# Ternary-Bonsai-2-2B's attention is a third of its deep prefill on the RX 9060 XT

2026-12-22.

On the RX 9060 XT (AMD Windows 26.11.2, `e154a719`, `INFR_PROF_OPS=1`), pp4k at
depth 16384 spends 31 to 32% of device time in `attn_qk_warp` / `attn_softmax` /
`attn_pv_warp` against 55% in `native_gemm_q2_0`, so GEMM work alone cannot
close the cell: 2664 t/s against 6057 t/s for the Prism ML fork (`ba8becb`). It
took those and not the flash tile because its head dim is 256
(`qwen35.attention.key_length` in the `Q2_0` GGUF) and flash then took 128 only.
An hd 256 flash build has landed since (`9bb80f5ae`) and the cell was not
re-measured. Open: whether it takes that build, and whether that, or a faster
non-FA tier, closes the attention part.
