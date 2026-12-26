# Some MoE expert GEMMs compute the dead rows of a partial tile

2026-12-26.

The `EXPERT_GRID` builds of `native_gemm_mmq_q4_k`, `q6_k`, `iq2_s`, `iq3_s`,
`iq4_nl` and `iq4_xs` mask rows past the expert's routed count (`live`). Those
of `q8_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q5_k`, `q2_0`, `q2_k`, `q3_k`,
`mxfp4` and `nvfp4` only skip the store (`rowEnd`) and run the dot products for
every row of the tile. Found by reading; every `EXPERT_GRID` build is one of
these. Metal's same fix cut 25% to 37% of a Q4_K MoE layer (pull request 51).

What it would take: the `live` mask as in `native_gemm_mmq_q4_k.comp`, with
bit-identity on the routed rows, then a timing with an MoE model in one of these
formats (RX 7900 XTX or RX 9060 XT).
