// ---- Embedding-table dequant + transpose (DiffusionGemma's `sc_embT` build):
//   dst[e, v] = half(dequant(table[v, e])),   dst row-major [ne, vocab].
//
// One thread per (token, 16-element chunk) of the resident token_embd table, decoding it with the
// DEC16_* macros of linear_decode.metal (which MUST precede this file in the MSL concatenation).
// The grid index runs over tokens first, so neighbouring threads store neighbouring halves.
//
// `half(float)` rounds to nearest even (MSL specification, "Conversion Rules for Floating-Point and
// Integer Types"), as the host's `half::f16::from_f32` does. Requires ne % 16 == 0 and
// vocab * ne / 16 threads in a u32 (`embed_transpose_supported`).
struct EmbedTransposeParams {
    uint vocab;
    uint ne;
};

#define EMBED_TRANSPOSE_KERNEL(NAME, DEC)                                                     \
kernel void NAME(device const uchar*  codes [[buffer(0)]],                                    \
                 device half*         dst   [[buffer(1)]],                                    \
                 constant EmbedTransposeParams& p [[buffer(2)]],                              \
                 uint gid [[thread_position_in_grid]]) {                                      \
    uint tok = gid % p.vocab;                                                                 \
    uint chunk = gid / p.vocab;                                                               \
    ulong bi = (ulong)tok * (p.ne >> 4u) + chunk;                                             \
    float wk[16];                                                                             \
    DEC(wk)                                                                                   \
    ulong o = ((ulong)chunk << 4u) * p.vocab + tok;                                           \
    for (uint k = 0; k < 16u; k++) dst[o + (ulong)k * p.vocab] = half(wk[k]);                 \
}

EMBED_TRANSPOSE_KERNEL(embed_transpose_q2k, DEC16_Q2K)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q3k, DEC16_Q3K)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q4k, DEC16_Q4K)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q5k, DEC16_Q5K)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q6k, DEC16_Q6K)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q8_0, DEC16_Q8_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q4_0, DEC16_Q4_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q5_0, DEC16_Q5_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q4_1, DEC16_Q4_1)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q5_1, DEC16_Q5_1)
EMBED_TRANSPOSE_KERNEL(embed_transpose_mxfp4, DEC16_MXFP4)
EMBED_TRANSPOSE_KERNEL(embed_transpose_nvfp4, DEC16_NVFP4)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q2_0, DEC16_Q2_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_pq2_0, DEC16_PQ2_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_tq2_0, DEC16_TQ2_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_tq1_0, DEC16_TQ1_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_ptq1_0, DEC16_PTQ1_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_q1_0, DEC16_Q1_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_pq1_0, DEC16_PQ1_0)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq4nl, DEC16_IQ4NL)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq4xs, DEC16_IQ4XS)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq1s, DEC16_IQ1S)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq1m, DEC16_IQ1M)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq2xxs, DEC16_IQ2XXS)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq2xs, DEC16_IQ2XS)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq2s, DEC16_IQ2S)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq3xxs, DEC16_IQ3XXS)
EMBED_TRANSPOSE_KERNEL(embed_transpose_iq3s, DEC16_IQ3S)
EMBED_TRANSPOSE_KERNEL(embed_transpose_bf16, DEC16_BF16)
EMBED_TRANSPOSE_KERNEL(embed_transpose_f32, DEC16_F32)

// f16 table: the stored halves are the result, so they are moved as bits.
kernel void embed_transpose_f16(device const ushort* table [[buffer(0)]],
                                device ushort*       dst   [[buffer(1)]],
                                constant EmbedTransposeParams& p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    uint tok = gid % p.vocab;
    uint chunk = gid / p.vocab;
    ulong src = (ulong)tok * p.ne + ((ulong)chunk << 4u);
    ulong o = ((ulong)chunk << 4u) * p.vocab + tok;
    for (uint k = 0; k < 16u; k++) dst[o + (ulong)k * p.vocab] = table[src + k];
}
