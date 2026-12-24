# Four expert decoders repeat `factor_block`'s bit layouts

2026-11-14.

`dequant_row.rs` decodes Q4_K, Q5_K, Q6_K and Q8_0 with its own block functions
beside `infr_gguf::dequant::factor_block`, which the other affine formats use.
Sharing them halved decode on two MoE models (`docs/perf/cpu.md`, "Expert dots
through the shared decoders") and the cause was not found.
`decode_span_matches_bytes_to_f32_bitwise` keeps the copies equal. To close:
profile `expert_gemm_range` on both builds, make the shared form as fast, delete
the copies.
