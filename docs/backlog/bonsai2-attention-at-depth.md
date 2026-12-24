# Ternary-Bonsai-2-2B's attention is a third of its deep prefill on the RX 9060 XT

2026-12-22.

On the RX 9060 XT (AMD Windows 26.11.2, `e154a719`, `INFR_PROF_OPS=1`), pp4k at
depth 16384 spends 31 to 32% of device time in `attn_qk_warp` / `attn_softmax` /
`attn_pv_warp` against 55% in `native_gemm_q2_0`, so GEMM work alone cannot
close the cell: 2664 t/s against 6057 t/s for the Prism ML fork (`ba8becb`). It
takes those and not the flash tile because its head dim is 256: the GGUF's
`qwen35.attention.key_length` = 256 in Ternary-Bonsai-2-2B `Q2_0`. The adapter's
`flash_geom` requires 128; at 64 rows or more, `nonfa_shape_ok` takes any
multiple of 64 up to 512. Open: whether an hd 256 flash build, or a faster
non-FA tier, closes the attention part.
