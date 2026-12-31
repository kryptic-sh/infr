// ---- The per-format DEC16_* weight decoders and their block constants, which the GEMV,
// row-tiled and GEMM kernels instantiate. Listed before linear.metal in MSL_PARTS.
// ---- Linear over a NATIVE quantized weight. Two on-device forms:
//
// * FACTORED (`dequant_factored`): bit-packed 4/6/8-bit codes + one (sc, m) i16 pair per
//   16-element block + one (d, dmin) f16 pair per 2^dshift elements — for the affine formats
//   without a fast native decoder (legacy quants, Q2_K/Q3_K/Q5_K).
// * NATIVE GGUF blocks for Q4_K (144 B / 256 elems, ~4.5 bpw) and Q6_K (210 B, ~6.6 bpw): the
//   kernel decodes the raw block bytes — the bound weight buffer is used as-is, no host repack,
//   no extra residency, and the weight stream shrinks to the format's true size (the factored
//   form paid ~6.1/8.1 bpw). Decode GEMV is bound on this stream, so bits are throughput.
//
// Every decode reproduces the host dequant reference bit-for-bit: the same f32 products
// (f32(d)·f32(int)) and the same `scale*code + min` operation order.
//
// One DEC16_* macro per format decodes the 16-element block with global index `bi` into wk[16]
// (ambient: `codes`, `scm`, `dd`, `p`, `bi`). Three kernel shapes instantiate each format:
// GEMV (one simdgroup per output, decode), RT (row-tiled, small m), MM (simdgroup_matrix GEMM,
// prefill).
struct QLinParams { uint m; uint in_f; uint out_f; uint dshift; };

// Native f16 weights for the cooperative multi-row tile. `codes` is the raw half buffer;
// scm/dd/dshift are unused so this decoder can share the quantized CMM template unchanged.
// Vectorized `half4` loads (4 x 64-bit = 32 B per 16-element block); every tiled shape aligns
// `in_f` (and any `w_off` row offset) to >= 16 elements (32 B).
#define DEC16_F16(wk)                                                                             \
    device const half4* hp = (device const half4*)codes + (ulong)bi * 4ul;                        \
    half4 hv0 = hp[0], hv1 = hp[1], hv2 = hp[2], hv3 = hp[3];                                     \
    wk[0]  = (float)hv0.x; wk[1]  = (float)hv0.y; wk[2]  = (float)hv0.z; wk[3]  = (float)hv0.w;   \
    wk[4]  = (float)hv1.x; wk[5]  = (float)hv1.y; wk[6]  = (float)hv1.z; wk[7]  = (float)hv1.w;   \
    wk[8]  = (float)hv2.x; wk[9]  = (float)hv2.y; wk[10] = (float)hv2.z; wk[11] = (float)hv2.w;   \
    wk[12] = (float)hv3.x; wk[13] = (float)hv3.y; wk[14] = (float)hv3.z; wk[15] = (float)hv3.w;

#define DEC16_BF16(wk)                                                                            \
    device const ushort* bp = (device const ushort*)codes + (ulong)bi * 16ul;                     \
    _Pragma("clang loop unroll(full)")                                                            \
    for (uint i = 0; i < 16u; i++) wk[i] = as_type<float>((uint)bp[i] << 16u);

#define DEC16_F32(wk)                                                                             \
    device const float* fp = (device const float*)codes + (ulong)bi * 16ul;                       \
    _Pragma("clang loop unroll(full)")                                                            \
    for (uint i = 0; i < 16u; i++) wk[i] = fp[i];

// factored, 4-bit codes: one uint2 = 8 bytes = one 16-element block, code k at bits 4k.
#define DEC16_K4(wk)                                                                              \
    short2 s = ((device const short2*)scm)[bi];                                                   \
    half2 dv = ((device const half2*)dd)[((ulong)bi << 4) >> p.dshift];                           \
    float scale = (float)dv.x * (float)s.x;                                                       \
    float mn = (float)dv.y * (float)s.y;                                                          \
    uint2 cw = ((device const uint2*)codes)[bi];                                                  \
    for (uint k = 0; k < 8u; k++) {                                                               \
        wk[k]      = scale * (float)((cw.x >> (4u * k)) & 15u) + mn;                              \
        wk[k + 8u] = scale * (float)((cw.y >> (4u * k)) & 15u) + mn;                              \
    }

// factored, 6-bit codes: three uints = 12 bytes = one 16-element block, code k at bits 6k.
#define DEC16_K6(wk)                                                                              \
    short2 s = ((device const short2*)scm)[bi];                                                   \
    half2 dv = ((device const half2*)dd)[((ulong)bi << 4) >> p.dshift];                           \
    float scale = (float)dv.x * (float)s.x;                                                       \
    float mn = (float)dv.y * (float)s.y;                                                         \
    device const uint* cp = (device const uint*)codes + bi * 3ul;                                 \
    uint u0 = cp[0], u1 = cp[1], u2 = cp[2];                                                      \
    wk[0]  = scale * (float)(u0 & 63u) + mn;                                                      \
    wk[1]  = scale * (float)((u0 >> 6) & 63u) + mn;                                               \
    wk[2]  = scale * (float)((u0 >> 12) & 63u) + mn;                                              \
    wk[3]  = scale * (float)((u0 >> 18) & 63u) + mn;                                              \
    wk[4]  = scale * (float)((u0 >> 24) & 63u) + mn;                                              \
    wk[5]  = scale * (float)(((u0 >> 30) | (u1 << 2)) & 63u) + mn;                                \
    wk[6]  = scale * (float)((u1 >> 4) & 63u) + mn;                                               \
    wk[7]  = scale * (float)((u1 >> 10) & 63u) + mn;                                              \
    wk[8]  = scale * (float)((u1 >> 16) & 63u) + mn;                                              \
    wk[9]  = scale * (float)((u1 >> 22) & 63u) + mn;                                              \
    wk[10] = scale * (float)(((u1 >> 28) | (u2 << 4)) & 63u) + mn;                                \
    wk[11] = scale * (float)((u2 >> 2) & 63u) + mn;                                               \
    wk[12] = scale * (float)((u2 >> 8) & 63u) + mn;                                               \
    wk[13] = scale * (float)((u2 >> 14) & 63u) + mn;                                              \
    wk[14] = scale * (float)((u2 >> 20) & 63u) + mn;                                              \
    wk[15] = scale * (float)((u2 >> 26) & 63u) + mn;

// factored, 8-bit codes: one uchar16 = one 16-element block.
#define DEC16_K8(wk)                                                                              \
    short2 s = ((device const short2*)scm)[bi];                                                   \
    half2 dv = ((device const half2*)dd)[((ulong)bi << 4) >> p.dshift];                           \
    float scale = (float)dv.x * (float)s.x;                                                       \
    float mn = (float)dv.y * (float)s.y;                                                         \
    device const uchar4* cp = (device const uchar4*)codes + bi * 4ul;                             \
    for (uint q = 0; q < 4u; q++) {                                                               \
        uchar4 cq = cp[q];                                                                        \
        wk[q * 4u]      = scale * (float)cq.x + mn;                                               \
        wk[q * 4u + 1u] = scale * (float)cq.y + mn;                                               \
        wk[q * 4u + 2u] = scale * (float)cq.z + mn;                                               \
        wk[q * 4u + 3u] = scale * (float)cq.w + mn;                                               \
    }

// Q4_K/Q5_K blocks and resident weight bases are 16-byte aligned. Cooperative prefill benefits
// from one header quad; scalar decode keeps the narrow loads to avoid the measured tg regression.
inline uint4 load_k4_header(device const uchar* blk) {
    return *(device const uint4*)blk;
}

inline uint k4_header_byte(uint word, uint byte_index) {
    return (word >> (byte_index * 8u)) & 0xFFu;
}

inline uint2 decode_k4_scale_min(uint i, uint4 hdr) {
    if (i < 4u) {
        return uint2(k4_header_byte(hdr.y, i) & 63u,
                     k4_header_byte(hdr.z, i) & 63u);
    }
    uint j = i - 4u;
    uint sc = (k4_header_byte(hdr.w, j) & 0x0Fu)
        | ((k4_header_byte(hdr.y, j) >> 6u) << 4u);
    uint mn = (k4_header_byte(hdr.w, j) >> 4u)
        | ((k4_header_byte(hdr.z, j) >> 6u) << 4u);
    return uint2(sc, mn);
}

// NATIVE Q4_K block (144 B / 256 elems): [f16 d][f16 dmin][12 B 6-bit scales][128 B nibbles].
// 16-block `sub` within the 256-block: quarter j = sub/4 (qs bytes j*32..), low/high nibble half
// `hi`, and which 16 of the 32 l-values `l0`. Scale/min pair via get_scale_min_k4(2j + hi).
// scm/dd are unused (dummy bindings). 144 % 4 == 0, so uint loads stay aligned.
template<bool WIDE>
inline void decode16_q4k(device const uchar* codes, uint bi, thread float* wk) {
    device const uchar* blk = codes + (ulong)(bi >> 4) * 144ul;
    uint sub = bi & 15u;
    uint j = sub >> 2;
    uint hi = (sub >> 1) & 1u;
    uint l0 = (sub & 1u) * 16u;
    uint jj = 2u * j + hi;
    uint dm;
    uint2 sm;
    if (WIDE) {
        uint4 hdr = load_k4_header(blk);
        dm = hdr.x;
        sm = decode_k4_scale_min(jj, hdr);
    } else {
        dm = *(device const uint*)blk;
        device const uchar* scb = blk + 4u;
        if (jj < 4u) {
            sm = uint2(scb[jj] & 63u, scb[jj + 4u] & 63u);
        } else {
            sm.x = (scb[jj + 4u] & 0x0Fu) | ((scb[jj - 4u] >> 6u) << 4u);
            sm.y = (scb[jj + 4u] >> 4u) | ((scb[jj] >> 6u) << 4u);
        }
    }
    float d = (float)as_type<half>((ushort)(dm & 0xFFFFu));
    float dmin = (float)as_type<half>((ushort)(dm >> 16));
    float scale = (hi != 0u ? d * (1.0f / 16.0f) : d) * (float)sm.x;
    float mn = -(dmin * (float)sm.y);
    uint nibmask = hi != 0u ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
    device const uint* qw4 = (device const uint*)(blk + 16u + j * 32u + l0);
    for (uint w = 0; w < 4u; w++) {
        uint u = qw4[w] & nibmask;
        for (uint k2 = 0; k2 < 4u; k2++) {
            wk[w * 4u + k2] = scale * (float)((u >> (8u * k2)) & 0xFFu) + mn;
        }
    }
}

#define DEC16_Q4K(wk) decode16_q4k<false>(codes, bi, wk);
#define DEC16_Q4K_WIDE(wk) decode16_q4k<true>(codes, bi, wk);

// NATIVE Q6_K block (210 B / 256 elems): [128 B ql][64 B qh][16 x i8 scales][f16 d].
// 16-block `sub`: half h6 = sub/8 (128 elems each), then group off = (sub%8 / 2)*32 with
// is = sub%2 selecting which 16 l-values; q built from ql/qh nibble+2-bit pieces, scale from the
// i8 scale at [h6*8 + off/16 + is], min = -32*scale (exact power-of-two scaling of the same f32
// product the reference computes). 210 % 4 != 0, so all loads are byte loads.
#define DEC16_Q6K(wk)                                                                             \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 210ul;                                   \
    uint sub = bi & 15u;                                                                          \
    uint h6 = sub >> 3;                                                                           \
    uint sub8 = sub & 7u;                                                                         \
    uint off = (sub8 >> 1) * 32u;                                                                 \
    uint is = sub8 & 1u;                                                                          \
    device const uchar* ql = blk + h6 * 64u;                                                      \
    device const uchar* qh = blk + 128u + h6 * 32u;                                               \
    device const uchar* scs = blk + 192u;                                                         \
    float d = (float)as_type<half>((ushort)(blk[208] | ((ushort)blk[209] << 8)));                 \
    float scale = d * (float)(char)scs[h6 * 8u + (off >> 4) + is];                                \
    float mn = -32.0f * scale;                                                                    \
    /* uint32-lane unpack (the reference dequantize_q6_K shape): four 32-bit combines cover the */ \
    /* 16 codes, nibble/crumb selection folded into masks and power-of-two scale variants — all */ \
    /* exact, so the value is bit-identical to the byte-at-a-time form this replaces            */ \
    uint qlo = (off & 32u);                                                                       \
    uint qhs = off >> 4;                                                                          \
    device const ushort* ql16 = (device const ushort*)ql + (qlo != 0u ? 16u : 0u) + 8u * is;      \
    device const ushort* qh16 = (device const ushort*)qh + 8u * is;                               \
    uint kmask1 = (off >= 64u) ? ((qhs > 4u) ? 0xC0C0C0C0u : 0x30303030u)                         \
                               : ((qhs > 0u) ? 0x0C0C0C0Cu : 0x03030303u);                        \
    uint kmask2 = (off >= 64u) ? 0xF0F0F0F0u : 0x0F0F0F0Fu;                                       \
    float dl0 = scale;                                                                            \
    float dl1 = dl0 * (1.0f / 256.0f);                                                            \
    float dl2 = dl1 * (1.0f / 256.0f);                                                            \
    float dl3 = dl2 * (1.0f / 256.0f);                                                            \
    uint shr_h = (qhs > 4u) ? 2u : 0u;                                                            \
    uint shl_h = (off >= 64u) ? 0u : ((qhs > 0u) ? 2u : 4u);                                      \
    uint shr_l = (off >= 64u) ? 4u : 0u;                                                          \
    for (uint i = 0; i < 4u; i++) {                                                               \
        uint low  = ((uint)ql16[2u * i] | ((uint)ql16[2u * i + 1u] << 16)) & kmask2;              \
        uint high = ((uint)qh16[2u * i] | ((uint)qh16[2u * i + 1u] << 16)) & kmask1;              \
        uint q = ((high << shl_h) >> shr_h) | (low >> shr_l);                                     \
        wk[4u * i]      = dl0 * (float)(q & 0xFFu)       + mn;                                    \
        wk[4u * i + 1u] = dl1 * (float)(q & 0xFF00u)     + mn;                                    \
        wk[4u * i + 2u] = dl2 * (float)(q & 0xFF0000u)   + mn;                                    \
        wk[4u * i + 3u] = dl3 * (float)(q & 0xFF000000u) + mn;                                    \
    }

// NATIVE Q5_K block (176 B / 256 elems): [f16 d][f16 dmin][12 B 6-bit scales/mins][32 B qh]
// [128 B qs]. 5.5 bpw streamed vs the factored form's ~8. Same two-level (d,dmin)+(sc,m) scale as
// Q4_K (get_scale_min_k4), plus a 5th bit per element from the qh plane: sub-block s uses qh bit
// (1 << s). code = nibble + 16*qh_bit; value = d*sc*code - dmin*m — bit-exact vs dequant_block.
template<bool WIDE>
inline void decode16_q5k(device const uchar* codes, uint bi, thread float* wk) {
    device const uchar* blk = codes + (ulong)(bi >> 4) * 176ul;
    uint sub = bi & 15u;
    uint s = sub >> 1u;
    uint j = s >> 1u;
    bool is_low = (s & 1u) == 0u;
    uint l0 = (sub & 1u) * 16u;
    uint dm;
    uint2 sm;
    if (WIDE) {
        uint4 hdr = load_k4_header(blk);
        dm = hdr.x;
        sm = decode_k4_scale_min(s, hdr);
    } else {
        dm = *(device const uint*)blk;
        device const uchar* scb = blk + 4u;
        if (s < 4u) {
            sm = uint2(scb[s] & 63u, scb[s + 4u] & 63u);
        } else {
            sm.x = (scb[s + 4u] & 0x0Fu) | ((scb[s - 4u] >> 6u) << 4u);
            sm.y = (scb[s + 4u] >> 4u) | ((scb[s] >> 6u) << 4u);
        }
    }
    float d = (float)as_type<half>((ushort)(dm & 0xFFFFu));
    float dmin = (float)as_type<half>((ushort)(dm >> 16));
    float scale = d * (float)sm.x;
    float mn = -(dmin * (float)sm.y);
    device const uchar* qh = blk + 16u + l0;
    device const uchar* qs = blk + 48u + j * 32u + l0;
    device const uint* qh4 = (device const uint*)qh;
    device const uint* qs4 = (device const uint*)qs;
    uint qshift = is_low ? 0u : 4u;
    for (uint k = 0u; k < 4u; k++) {
        uint q = qs4[k] >> qshift;
        uint h = qh4[k] >> s;
        uint packed = (q & 0x0F0F0F0Fu) | ((h & 0x01010101u) << 4u);
        wk[4u * k] = scale * (float)(packed & 0x1Fu) + mn;
        wk[4u * k + 1u] = scale * (float)((packed >> 8u) & 0x1Fu) + mn;
        wk[4u * k + 2u] = scale * (float)((packed >> 16u) & 0x1Fu) + mn;
        wk[4u * k + 3u] = scale * (float)(packed >> 24u) + mn;
    }
}

#define DEC16_Q5K(wk) decode16_q5k<false>(codes, bi, wk);
#define DEC16_Q5K_WIDE(wk) decode16_q5k<true>(codes, bi, wk);

// NATIVE Q2_K block (84 B / 256 elems): [u8 scales[16]][u8 qs[64]][f16 d][f16 dmin]. 2.5 bpw.
// AFFINE like Q4_K, but 16 sub-blocks of 16 with a 4-bit UNSIGNED scale AND 4-bit UNSIGNED min
// packed in one byte per sub-block: scale=(scales[is]&0xF), min=(scales[is]>>4). The 2-bit code
// q2 is read from qs in the dequant reference's `n x shift x half` traversal, so for the 16-block
// counter `sub` (== `is`): n=sub/8, j=(sub/2)%4 -> shift=2j, half=sub&1 selecting which 16 of the
// 32-byte qs quarter (qoff=n*32). value = d*scale*q2 - dmin*min — bit-exact vs dequant_block /
// vec_dot_q2k_scalar (crates/infr-cpu/src/kernels/q2k.rs).
inline void decode16_q2k(device const uchar* codes, uint bi, thread float* wk) {
    device const uchar* blk = codes + (ulong)(bi >> 4) * 84ul;
    uint sub = bi & 15u;
    float d    = (float)as_type<half>((ushort)(blk[80] | ((ushort)blk[81] << 8)));
    float dmin = (float)as_type<half>((ushort)(blk[82] | ((ushort)blk[83] << 8)));
    uint scb = blk[sub];
    float scale = d * (float)(scb & 0xFu);
    float mn = -(dmin * (float)(scb >> 4));
    uint n = sub >> 3;
    uint j = (sub >> 1) & 3u;
    uint hf = sub & 1u;
    uint shift = 2u * j;
    device const uchar* qb = blk + 16u + n * 32u + hf * 16u;
    for (uint l = 0; l < 16u; l++) wk[l] = scale * (float)((qb[l] >> shift) & 3u) + mn;
}

#define DEC16_Q2K(wk) decode16_q2k(codes, bi, wk);

// NATIVE Q3_K block (110 B / 256 elems): [u8 hmask[32]][u8 qs[64]][u8 scales[12]][f16 d]. 3.44 bpw.
// SIGNED like Q6_K: 16 sub-blocks of 16, each a signed 6-bit scale (sc6-32) times a signed offset
// code (q3-4). The 16 x 6-bit scales are packed in 12 bytes via llama.cpp's aux bit-shuffle
// (ported EXACTLY from q3k_scales / dequant_block, ggml dequantize_row_q3_K). The 3-bit code q3 is
// 2 low bits from qs (same `n x shift x half` traversal as Q2_K) plus 1 high bit from an hmask
// bit-plane: for the 16-block counter `sub` (== `is`) the plane bit is m = 1 << (n*4 + j) (8 planes
// per superblock, 4 per n). value = d*(sc6-32)*(q3-4) — bit-exact vs vec_dot_q3k_scalar.
inline void decode16_q3k(device const uchar* codes, uint bi, thread float* wk) {
    device const uchar* blk = codes + (ulong)(bi >> 4) * 110ul;
    uint sub = bi & 15u;
    device const uchar* sr = blk + 96u;
    uint a0 = (uint)sr[0] | ((uint)sr[1] << 8) | ((uint)sr[2] << 16) | ((uint)sr[3] << 24);
    uint a1 = (uint)sr[4] | ((uint)sr[5] << 8) | ((uint)sr[6] << 16) | ((uint)sr[7] << 24);
    uint a2 = (uint)sr[8] | ((uint)sr[9] << 8) | ((uint)sr[10] << 16) | ((uint)sr[11] << 24);
    const uint kmask1 = 0x03030303u;
    const uint kmask2 = 0x0f0f0f0fu;
    uint tmp = a2;
    uint aux[4];
    aux[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (a0 & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    int sc6 = (int)(char)((aux[sub >> 2] >> ((sub & 3u) * 8u)) & 0xFFu) - 32;
    float d = (float)as_type<half>((ushort)(blk[108] | ((ushort)blk[109] << 8)));
    float scale = d * (float)sc6;
    uint n = sub >> 3;
    uint j = (sub >> 1) & 3u;
    uint hf = sub & 1u;
    uint shift = 2u * j;
    uint m = 1u << (n * 4u + j);
    device const uchar* qb = blk + 32u + n * 32u + hf * 16u;
    device const uchar* hb = blk + hf * 16u;
    for (uint l = 0; l < 16u; l++) {
        uint low2 = (qb[l] >> shift) & 3u;
        uint high = (hb[l] & m) != 0u ? 4u : 0u;
        wk[l] = scale * ((float)(int)(low2 | high) - 4.0f);
    }
}

#define DEC16_Q3K(wk) decode16_q3k(codes, bi, wk);

// NATIVE Q4_0 block (18 B / 32 elems): [f16 d][16 B nibbles] — 4.5 bpw streamed vs the
// factored form's ~6.1. Element e < 16 is the low nibble of qs[e], e >= 16 the high nibble of
// qs[e-16]; value = d * (q - 8), exact per element.
#define DEC16_Q4_0(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 1) * 18ul;                                    \
    device const ushort* b16 = (device const ushort*)blk;                                         \
    float d = (float)as_type<half>(b16[0]);                                                      \
    device const ushort* q16 = (device const ushort*)(blk + 2u);                                  \
    uint hi4 = bi & 1u;                                                                           \
    for (uint k = 0; k < 8u; k++) {                                                               \
        ushort u = q16[k];                                                                        \
        uint b0 = hi4 ? ((u >> 4) & 0x0Fu) : (u & 0x0Fu);                                         \
        uint b1 = hi4 ? ((u >> 12) & 0x0Fu) : ((u >> 8) & 0x0Fu);                                 \
        wk[2u * k]      = d * ((float)b0 - 8.0f);                                                 \
        wk[2u * k + 1u] = d * ((float)b1 - 8.0f);                                                 \
    }

// NATIVE Q4_1 block (20 B / 32 elems): [f16 d][f16 m][16 B nibbles] — the AFFINE sibling of Q4_0.
// value = d * q + m (q in 0..15, NO -8 offset; a per-block f16 `m` min replaces it). Element e < 16
// is the low nibble of qs[e], e >= 16 the high nibble of qs[e-16]; block stride 20, qs at byte 4.
// Bit-for-bit dequantize_row_q4_1 / vec_dot_q4_1_32_batch_scalar
// (crates/infr-cpu/src/kernels/block32/q4_1.rs).
#define DEC16_Q4_1(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 1) * 20ul;                                    \
    device const ushort* b16 = (device const ushort*)blk;                                         \
    float d = (float)as_type<half>(b16[0]);                                                       \
    float mn = (float)as_type<half>(b16[1]);                                                      \
    device const ushort* q16 = (device const ushort*)(blk + 4u);                                  \
    uint hi4 = bi & 1u;                                                                           \
    for (uint k = 0; k < 8u; k++) {                                                               \
        ushort u = q16[k];                                                                        \
        uint b0 = hi4 ? ((u >> 4) & 0x0Fu) : (u & 0x0Fu);                                         \
        uint b1 = hi4 ? ((u >> 12) & 0x0Fu) : ((u >> 8) & 0x0Fu);                                 \
        wk[2u * k]      = d * (float)b0 + mn;                                                     \
        wk[2u * k + 1u] = d * (float)b1 + mn;                                                     \
    }

// IQ4_NL / IQ4_XS shared 16-entry signed codebook (llama.cpp kvalues_iq4nl).
constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
};

// NATIVE IQ4_XS block (136 B / 256 elems): [f16 d][u16 scales_h][4 B scales_l][128 B nibbles],
// 8 sub-blocks of 32; value = (d * (ls - 32)) * kvalues[q4] — every factor exact in f32, so it
// matches dequant_codebook bit-for-bit. The dominant mac format (bartowski IQ4_XS mixes);
// without a native kernel it dequanted to a cached f32 weight, which OOM-corrupted any >2B
// model on a 18 GB machine.
#define DEC16_IQ4XS(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 136ul;                                   \
    device const ushort* b16 = (device const ushort*)blk;                                         \
    float d = (float)as_type<half>(b16[0]);                                                      \
    uint sub = bi & 15u;                                                                          \
    uint ib4 = sub >> 1;                                                                          \
    uint lo = ((uint)blk[4u + (ib4 >> 1)] >> (4u * (ib4 & 1u))) & 0xFu;                           \
    uint hi2 = ((uint)b16[1] >> (2u * ib4)) & 3u;                                                 \
    float dl = d * ((float)(lo | (hi2 << 4)) - 32.0f);                                            \
    device const uchar* qs = blk + 8u + ib4 * 16u;                                                \
    uint h4 = (sub & 1u) * 4u;                                                                    \
    for (uint k = 0; k < 16u; k++) wk[k] = dl * kvalues_iq4nl_f[(qs[k] >> h4) & 0xFu];

// NATIVE IQ4_NL block (18 B / 32 elems): [f16 d][16 B nibbles]; value = d * kvalues[q4].
#define DEC16_IQ4NL(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 1) * 18ul;                                    \
    device const ushort* b16 = (device const ushort*)blk;                                         \
    float d = (float)as_type<half>(b16[0]);                                                      \
    device const uchar* qs = blk + 2u;                                                            \
    uint h4 = (bi & 1u) * 4u;                                                                     \
    for (uint k = 0; k < 16u; k++) wk[k] = d * kvalues_iq4nl_f[(qs[k] >> h4) & 0xFu];

// MXFP4 / NVFP4 shared 16-entry signed integer codebook (E2M1 values ×2). Bit-for-bit
// infr_gguf::dequant::KVALUES_MXFP4 = [0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12].
constant float kvalues_mxfp4_f[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

// E8M0 shared-exponent byte → f32, HALVED (2^(e-128)). Bit-for-bit
// infr_gguf::dequant::e8m0_to_fp32_half: e<2 → from_bits(0x00200000 << e); else from_bits((e-1)<<23).
inline float e8m0_to_fp32_half_msl(uint e) {
    return (e < 2u) ? as_type<float>(0x00200000u << e) : as_type<float>((e - 1u) << 23);
}

// UE4M3 byte (unsigned, 4 exp bits bias=7, 3 mantissa bits) → f32, HALVED. Bit-for-bit
// infr_gguf::dequant::ue4m3_to_fp32. Powers of two are built by bit construction (not exp2) so the
// scale is EXACT — every product below is a power-of-two exponent shift of an exact mantissa.
inline float ue4m3_to_fp32_msl(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    int e = (int)((x >> 3) & 0xFu);
    float man = (float)(x & 0x7u);
    float raw;
    if (e == 0) {
        raw = man * as_type<float>((uint)(127 - 9) << 23);                     // man * 2^-9
    } else {
        raw = (1.0f + man / 8.0f) * as_type<float>((uint)(e - 7 + 127) << 23); // (1+man/8)*2^(e-7)
    }
    return raw * 0.5f;
}

// NATIVE MXFP4 block (17 B / 32 elems): [u8 e][16 B nibbles]. E8M0 shared exponent + E2M1 codebook;
// value = e8m0_to_fp32_half(e) * kvalues_mxfp4[q4]. Low nibble of qs[k] → element k (0..15), high
// nibble → element k+16 — the SAME nibble layout as IQ4_NL, so the 32-elem block spans two DEC16
// chunks (bi & 1 picks the half). Bit-for-bit dequantize_row_mxfp4 / vec_dot_mxfp4_32_batch_scalar.
#define DEC16_MXFP4(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 1) * 17ul;                                    \
    float d = e8m0_to_fp32_half_msl((uint)blk[0]);                                                \
    device const uchar* qs = blk + 1u;                                                            \
    uint h4 = (bi & 1u) * 4u;                                                                      \
    for (uint k = 0; k < 16u; k++) wk[k] = d * kvalues_mxfp4_f[(qs[k] >> h4) & 0xFu];

// NATIVE NVFP4 block (36 B / 64 elems): [u8 scales[4]][32 B nibbles]. Four 16-element sub-blocks,
// each with its own UE4M3 scale; value = ue4m3_to_fp32(scales[s]) * kvalues_mxfp4[q4]. Within
// sub-block s the 8 code bytes are qs[s*8..s*8+8]: low nibble of qs[s*8+j] → element s*16+j (0..7),
// high nibble → element s*16+j+8 (8..15). Each DEC16 chunk of 16 IS exactly one sub-block, so
// bi & 3 selects the sub-block and bi >> 2 the 64-elem block. Bit-for-bit dequantize_row_nvfp4 /
// vec_dot_nvfp4_batch_scalar.
#define DEC16_NVFP4(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 2) * 36ul;                                    \
    uint s = (uint)(bi & 3u);                                                                      \
    float d = ue4m3_to_fp32_msl((uint)blk[s]);                                                    \
    device const uchar* qs = blk + 4u + s * 8u;                                                   \
    for (uint k = 0; k < 8u; k++) {                                                               \
        wk[k]      = d * kvalues_mxfp4_f[qs[k] & 0xFu];                                           \
        wk[k + 8u] = d * kvalues_mxfp4_f[(qs[k] >> 4) & 0xFu];                                    \
    }

// NATIVE Q2_0-codec block on QK elements ([f16 d][QK/4 B qs]): Q2_0 (Bonsai ternary) is
// QK = 64 (18 B), Prism ML's PQ2_0 is QK = 128 (34 B). 2 bits/elem packed sequentially, value =
// d * (q - 1), q in 0..3. Element j maps to byte qs[j/4], shift (j%4)*2 (fully sequential, NO
// nibble interleave). A block spans QK/16 DEC16 chunks, so bi / (QK/16) is the block and
// bi % (QK/16) picks the 16-element chunk covering global-in-block indices (bi % (QK/16))*16 ..
// +16. Bit-for-bit dequantize_row_q2_0 / dequantize_row_pq2_0 / vec_dot_q2_0_batch_scalar.
#define DEC16_Q2_0_CODEC(wk, QK)                                                                  \
    device const uchar* blk = codes + (ulong)(bi / ((QK) / 16u)) * (ulong)(2u + (QK) / 4u);       \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    device const uchar* qs = blk + 2u;                                                            \
    uint g0 = (bi % ((QK) / 16u)) * 16u;                                                           \
    for (uint e = 0; e < 16u; e++) {                                                              \
        uint g = g0 + e;                                                                          \
        uint q = (qs[g >> 2] >> ((g & 3u) * 2u)) & 3u;                                            \
        wk[e] = d * ((float)q - 1.0f);                                                            \
    }
#define DEC16_Q2_0(wk) DEC16_Q2_0_CODEC(wk, 64u)
#define DEC16_PQ2_0(wk) DEC16_Q2_0_CODEC(wk, 128u)

// The Q1_0 codec on QK-element blocks: Q1_0 (QK = 128, 18 B; upstream llama.cpp) and Prism ML's
// PQ1_0 (QK = 64, 10 B). Block: [f16 d][QK/8 B qs], one sign bit per element, LSB first: value =
// d when bit (qs[j / 8] >> (j % 8)) & 1 is set, else -d. A block spans QK/16 DEC16 chunks; a
// chunk's 16 elements are two whole qs bytes. Bit-for-bit dequantize_row_q1_0 / the fork's
// dequantize_row_pq1_0.
#define DEC16_Q1_0_CODEC(wk, QK)                                                                   \
    device const uchar* blk = codes + (ulong)(bi / ((QK) / 16u)) * (ulong)(2u + (QK) / 8u);        \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                      \
    uint g0 = (bi % ((QK) / 16u)) * 16u;                                                           \
    ushort bits = (ushort)(blk[2u + g0 / 8u] | ((ushort)blk[3u + g0 / 8u] << 8));                  \
    for (uint e = 0; e < 16u; e++) {                                                               \
        wk[e] = ((bits >> e) & 1u) ? d : -d;                                                       \
    }
#define DEC16_Q1_0(wk) DEC16_Q1_0_CODEC(wk, 128u)
#define DEC16_PQ1_0(wk) DEC16_Q1_0_CODEC(wk, 64u)

// NATIVE TQ2_0 block (66 B / 256 elems): [64 B qs][f16 d] — ternary, 2 bits/elem. value =
// d * (q - 1), q in 0..3. Two 32-byte chunks: for chunk in 0..2, l in 0..4, m in 0..32 → element
// chunk*128 + l*32 + m, sourced from qs[chunk*32 + m] >> (l*2). The 256-elem block spans SIXTEEN
// DEC16 chunks (bi & 15 selects the 16-element chunk, bi >> 4 the block); each element's
// (chunk,l,m) is recovered from its global-in-block index. Bit-for-bit dequantize_row_tq2_0 /
// vec_dot_tq2_0_scalar.
#define DEC16_TQ2_0(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 66ul;                                    \
    device const uchar* qs = blk;                                                                 \
    float d = (float)as_type<half>((ushort)(blk[64] | ((ushort)blk[65] << 8)));                   \
    uint g0 = (bi & 15u) * 16u;                                                                    \
    for (uint e = 0; e < 16u; e++) {                                                              \
        uint g = g0 + e;                                                                          \
        uint chunk = g >> 7;                                                                      \
        uint rem = g & 127u;                                                                      \
        uint l = rem >> 5;                                                                        \
        uint m = rem & 31u;                                                                       \
        uint q = (qs[chunk * 32u + m] >> (l * 2u)) & 3u;                                          \
        wk[e] = d * ((float)q - 1.0f);                                                            \
    }

// Base-3 place values for the TQ1_0 5-digits-per-byte packing (llama.cpp pow3).
constant uint kpow3_tq1[6] = {1u, 3u, 9u, 27u, 81u, 243u};

// The TQ1_0 codec on QK-element blocks: NATIVE TQ1_0 (QK = 256, 54 B) and Prism ML's PTQ1_0
// (QK = 128, 28 B). Block: [3·QK/16 B qs][QK/64 B qh][f16 d] — ternary base-3, 5 digits per qs
// byte and 4 per qh byte. digit = (((byte * pow3[n]) & 0xFF) * 3) >> 8, in {0,1,2}; value =
// d * (digit - 1). Three element segments (mirroring the CPU scalar exactly):
//   * elems 0..5·QK/8: the first QK/8 qs bytes, 5 passes → element n·(QK/8) + m
//   * the next 5·QK/16: the next QK/16 qs bytes, 5 passes → element 5·QK/8 + n·(QK/16) + m
//   * the last QK/16: the qh bytes, 4 passes → element 15·QK/16 + n·(QK/64) + j
// A block spans QK/16 DEC16 chunks (bi % (QK/16) picks the chunk, bi / (QK/16) the block); each
// element's (segment, pass, source-byte) is recovered from its global-in-block index. The u8
// wrapping-multiply (`& 0xFF`) mirrors the CPU `wrapping_mul`. Bit-for-bit the dequant
// (dequantize_row_tq1_0 / the fork's dequantize_row_ptq1_0).
#define TQ1_DOFF(QK) ((QK) / 8u + (QK) / 16u + (QK) / 64u)
#define DEC16_TQ1_0_CODEC(wk, QK)                                                                  \
    device const uchar* blk = codes + (ulong)(bi / ((QK) / 16u)) * (ulong)(TQ1_DOFF(QK) + 2u);     \
    device const uchar* qs = blk;                                                                  \
    device const uchar* qh = blk + (QK) / 8u + (QK) / 16u;                                         \
    device const uchar* dp = blk + TQ1_DOFF(QK);                                                   \
    float d = (float)as_type<half>((ushort)(dp[0] | ((ushort)dp[1] << 8)));                        \
    uint g0 = (bi % ((QK) / 16u)) * 16u;                                                           \
    for (uint e = 0; e < 16u; e++) {                                                               \
        uint g = g0 + e;                                                                           \
        uint n;                                                                                    \
        uint bt;                                                                                   \
        if (g < 5u * ((QK) / 8u)) {                                                                \
            n = g / ((QK) / 8u);                                                                   \
            bt = (uint)qs[g % ((QK) / 8u)];                                                        \
        } else if (g < 5u * ((QK) / 8u + (QK) / 16u)) {                                            \
            uint g2 = g - 5u * ((QK) / 8u);                                                        \
            n = g2 / ((QK) / 16u);                                                                 \
            bt = (uint)qs[(QK) / 8u + g2 % ((QK) / 16u)];                                          \
        } else {                                                                                   \
            uint g3 = g - 5u * ((QK) / 8u + (QK) / 16u);                                           \
            n = g3 / ((QK) / 64u);                                                                 \
            bt = (uint)qh[g3 % ((QK) / 64u)];                                                      \
        }                                                                                          \
        uint prod = (bt * kpow3_tq1[n]) & 0xFFu;                                                   \
        uint digit = (prod * 3u) >> 8u;                                                            \
        wk[e] = d * ((float)digit - 1.0f);                                                         \
    }
#define DEC16_TQ1_0(wk) DEC16_TQ1_0_CODEC(wk, 256u)
#define DEC16_PTQ1_0(wk) DEC16_TQ1_0_CODEC(wk, 128u)

// NATIVE IQ2_XXS block (66 B / 256 elems): [f16 d][64 B qs]. 2.06 bpw. 8 sub-blocks of 32 elems;
// each sub-block's 8 qs bytes are aux0 (four 8-bit grid indices into IQ2XXS_GRID[256]) + aux1
// (four 7-bit sign indices into KSIGNS_IQ2XS, and a 4-bit scale magnitude in the top nibble).
// Each grid entry expands to 8 signed values, so a 16-element group covers two grid entries.
// IQ2XXS_GRID/KSIGNS_IQ2XS are generated into the source ahead of this file from the same tables
// the CPU reads, so this matches dequant_codebook (ggml dequantize_row_iq2_xxs) bit-for-bit.
// Without it, IQ2_XXS dequanted to a cached f32 weight — OOM on any large model.
#define DEC16_IQ2XXS(wk)                                                                          \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 66ul;                                    \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    device const uchar* qs = blk + 2u + (g >> 1u) * 8u;                                           \
    uint aux0 = (uint)qs[0] | ((uint)qs[1] << 8) | ((uint)qs[2] << 16) | ((uint)qs[3] << 24);     \
    uint aux1 = (uint)qs[4] | ((uint)qs[5] << 8) | ((uint)qs[6] << 16) | ((uint)qs[7] << 24);     \
    float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;                                           \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                            \
        uint l = lbase + li;                                                                       \
        ulong grid = IQ2XXS_GRID[(aux0 >> (8u * l)) & 0xFFu];                                      \
        uint signs = (uint)KSIGNS_IQ2XS[(aux1 >> (7u * l)) & 127u];                                \
        for (uint j = 0u; j < 8u; j++) {                                                           \
            char gv = (char)((grid >> (8u * j)) & 0xFFu);                                          \
            wk[li * 8u + j] = db * (float)gv * ((signs & (1u << j)) ? -1.0f : 1.0f);               \
        }                                                                                          \
    }

// NATIVE IQ3_XXS block (98 B / 256 elems): [f16 d][64 B grid indices][32 B scales_and_signs].
// 3.06 bpw. 8 sub-blocks of 32; each sub-block's 4-byte sas word holds four 7-bit sign indices
// into KSIGNS_IQ2XS plus a 4-bit scale in the top nibble. Each of the sub-block's 8 grid-index
// bytes selects an IQ3XXS_GRID[256] entry (a u32 packing FOUR signed values), and the entries
// come in pairs (g1 uses signs bits 0..3, g2 uses bits 4..7) — a 16-element group spans two
// pairs. Generated grid ⇒ bit-exact vs dequant_block (ggml dequantize_row_iq3_xxs).
#define DEC16_IQ3XXS(wk)                                                                          \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 98ul;                                    \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint ib32 = g >> 1u;                                                                          \
    device const uchar* qs = blk + 2u + ib32 * 8u;                                                \
    device const uchar* sas = blk + 66u + ib32 * 4u;                                              \
    uint aux32 = (uint)sas[0] | ((uint)sas[1] << 8) | ((uint)sas[2] << 16) | ((uint)sas[3] << 24);\
    float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;                                           \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                            \
        uint l = lbase + li;                                                                       \
        uint signs = (uint)KSIGNS_IQ2XS[(aux32 >> (7u * l)) & 127u];                               \
        uint g1 = IQ3XXS_GRID[qs[2u * l]];                                                         \
        uint g2 = IQ3XXS_GRID[qs[2u * l + 1u]];                                                    \
        for (uint j = 0u; j < 4u; j++) {                                                           \
            char v1 = (char)((g1 >> (8u * j)) & 0xFFu);                                            \
            char v2 = (char)((g2 >> (8u * j)) & 0xFFu);                                            \
            wk[li * 8u + j] = db * (float)v1 * ((signs & (1u << j)) ? -1.0f : 1.0f);               \
            wk[li * 8u + j + 4u] = db * (float)v2 * ((signs & (1u << (j + 4u))) ? -1.0f : 1.0f);   \
        }                                                                                          \
    }

// NATIVE IQ2_XS block (74 B / 256 elems): [f16 d][64 B qs = 32 u16][8 B scales]. 2.31 bpw. Each
// u16 packs a 9-bit IQ2XS_GRID[512] index + a 7-bit KSIGNS_IQ2XS index; the sub-block's scale
// byte gives db for entries 0..1 (low nibble) and 2..3 (high nibble).
#define DEC16_IQ2XS(wk)                                                                           \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 74ul;                                    \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint ib32 = g >> 1u;                                                                          \
    device const uchar* qs = blk + 2u + ib32 * 8u;                                                \
    uint sc = blk[66u + ib32];                                                                    \
    float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;                                           \
    float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;                                             \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                           \
        uint l = lbase + li;                                                                       \
        uint qs16 = (uint)qs[2u * l] | ((uint)qs[2u * l + 1u] << 8);                               \
        ulong grid = IQ2XS_GRID[qs16 & 511u];                                                      \
        uint signs = (uint)KSIGNS_IQ2XS[qs16 >> 9];                                                \
        float dl = (l < 2u) ? db0 : db1;                                                           \
        for (uint j = 0u; j < 8u; j++) {                                                           \
            char gv = (char)((grid >> (8u * j)) & 0xFFu);                                          \
            wk[li * 8u + j] = dl * (float)gv * ((signs & (1u << j)) ? -1.0f : 1.0f);               \
        }                                                                                          \
    }

// NATIVE IQ2_S block (82 B / 256 elems): [f16 d][32 B grid-idx-low][32 B sign bytes][8 B qh]
// [8 B scales]. 2.5 bpw. The grid index is qs_low | (2 high bits from qh) → IQ2S_GRID[1024], and
// the sign is a PER-ENTRY byte (not the KSIGNS table).
#define DEC16_IQ2S(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 82ul;                                    \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint ib32 = g >> 1u;                                                                          \
    device const uchar* qsb = blk + 2u + ib32 * 4u;                                               \
    device const uchar* sgn = blk + 2u + 32u + ib32 * 4u;                                         \
    uint qh = blk[66u + ib32];                                                                    \
    uint sc = blk[74u + ib32];                                                                    \
    float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;                                           \
    float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;                                             \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                           \
        uint l = lbase + li;                                                                       \
        uint hi = (qh << (8u - 2u * l)) & 0x300u;                                                  \
        ulong grid = IQ2S_GRID[(uint)qsb[l] | hi];                                                 \
        uint sb = (uint)sgn[l];                                                                    \
        float dl = (l < 2u) ? db0 : db1;                                                           \
        for (uint j = 0u; j < 8u; j++) {                                                           \
            char gv = (char)((grid >> (8u * j)) & 0xFFu);                                          \
            wk[li * 8u + j] = dl * (float)gv * ((sb & (1u << j)) ? -1.0f : 1.0f);                  \
        }                                                                                          \
    }

// NATIVE IQ3_S block (110 B / 256 elems): [f16 d][64 B qs][8 B qh][32 B signs][4 B scales].
// 3.44 bpw. Grid entries pair up (g1 uses sign bits 0..3, g2 bits 4..7) into IQ3S_GRID[512]; the
// 9th index bit comes from qh, and the scale is d*(1 + 2*nibble) per 32-element group.
#define DEC16_IQ3S(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 110ul;                                   \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint gr = g >> 1u;                                                                            \
    uint pair = gr >> 1u;                                                                         \
    uint gsel = gr & 1u;                                                                          \
    device const uchar* qs = blk + 2u + gr * 8u;                                                  \
    uint qh = blk[66u + gr];                                                                      \
    device const uchar* sgn = blk + 74u + gr * 4u;                                                \
    uint sc = blk[106u + pair];                                                                   \
    float db = (gsel == 0u) ? d * (1.0f + 2.0f * (float)(sc & 0xFu))                               \
                            : d * (1.0f + 2.0f * (float)(sc >> 4));                                \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                           \
        uint l = lbase + li;                                                                       \
        uint g1 = IQ3S_GRID[(uint)qs[2u * l] | ((qh << (8u - 2u * l)) & 256u)];                    \
        uint g2 = IQ3S_GRID[(uint)qs[2u * l + 1u] | ((qh << (7u - 2u * l)) & 256u)];               \
        uint sb = (uint)sgn[l];                                                                    \
        for (uint j = 0u; j < 4u; j++) {                                                           \
            char v1 = (char)((g1 >> (8u * j)) & 0xFFu);                                            \
            char v2 = (char)((g2 >> (8u * j)) & 0xFFu);                                            \
            wk[li * 8u + j] = db * (float)v1 * ((sb & (1u << j)) ? -1.0f : 1.0f);                  \
            wk[li * 8u + j + 4u] = db * (float)v2 * ((sb & (1u << (j + 4u))) ? -1.0f : 1.0f);      \
        }                                                                                          \
    }

// NATIVE IQ1_S block (50 B / 256 elems): [f16 d][32 B qs][16 B qh = 8 u16]. 1.56 bpw. 8 sub-blocks
// of 32; each sub-block's u16 qh carries a 3-bit scale (bits 12..14 → dl = d*(2*sc+1)), a sign bit
// (0x8000 → delta = ±IQ1S_DELTA=0.125), and four 3-bit high parts that extend each of the 4 qs
// bytes into an 11-bit IQ1S_GRID[2048] index. UNLIKE the other grids the weight is dl*(grid+delta):
// delta is an ADDITIVE fractional term baked in here (there is no sign codebook). A 16-element group
// spans two 8-value grid entries. Generated IQ1S_GRID ⇒ bit-exact vs dequant_block (dequant_row_iq1_s).
#define DEC16_IQ1S(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 50ul;                                    \
    float d = (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));                     \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint sib = g >> 1u;                                                                           \
    device const uchar* qs = blk + 2u + sib * 4u;                                                 \
    uint qh = (uint)blk[34u + 2u * sib] | ((uint)blk[35u + 2u * sib] << 8);                       \
    float dl = d * (2.0f * (float)((qh >> 12) & 7u) + 1.0f);                                       \
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f;                                              \
    uint lbase = (g & 1u) * 2u;                                                                    \
    for (uint li = 0u; li < 2u; li++) {                                                           \
        uint l = lbase + li;                                                                      \
        ulong grid = IQ1S_GRID[(uint)qs[l] | (((qh >> (3u * l)) & 7u) << 8u)];                    \
        for (uint j = 0u; j < 8u; j++) {                                                          \
            char gv = (char)((grid >> (8u * j)) & 0xFFu);                                         \
            wk[li * 8u + j] = dl * ((float)gv + delta);                                           \
        }                                                                                         \
    }

// NATIVE IQ1_M block (56 B / 256 elems): [32 B qs][16 B qh][8 B scales]. 1.75 bpw. NO separate d —
// it is a f16 assembled from the top nibbles of the four u16 scales. 8 sub-blocks of 32; each
// sub-block's scale u16 sc[ib/2] holds two 3-bit scales (dl1 for l=0,1 at bit 6*(ib%2); dl2 for
// l=2,3 at +3). The 11-bit IQ1S_GRID index is qs[l] | 3 high bits from the qh byte (l>>1); the
// delta sign is that qh byte's 0x08 (l even) / 0x80 (l odd) bit → ±IQ1S_DELTA. Weight = dl*(grid+
// delta), delta ADDITIVE and baked here. Generated IQ1S_GRID ⇒ bit-exact vs dequantize_row_iq1_m.
#define DEC16_IQ1M(wk)                                                                            \
    device const uchar* blk = codes + (ulong)(bi >> 4) * 56ul;                                    \
    device const uchar* sc = blk + 48u;                                                           \
    uint sc0 = (uint)sc[0] | ((uint)sc[1] << 8);                                                  \
    uint sc1 = (uint)sc[2] | ((uint)sc[3] << 8);                                                  \
    uint sc2 = (uint)sc[4] | ((uint)sc[5] << 8);                                                  \
    uint sc3 = (uint)sc[6] | ((uint)sc[7] << 8);                                                  \
    ushort d_bits =                                                                               \
        (ushort)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));\
    float d = (float)as_type<half>(d_bits);                                                       \
    uint g = (uint)(bi & 15ul);                                                                   \
    uint sib = g >> 1u;                                                                           \
    device const uchar* qs = blk + sib * 4u;                                                      \
    device const uchar* qh = blk + 32u + sib * 2u;                                                \
    uint scw = (sib < 2u) ? sc0 : ((sib < 4u) ? sc1 : ((sib < 6u) ? sc2 : sc3));                  \
    uint shbase = 6u * (sib & 1u);                                                                \
    float dl1 = d * (2.0f * (float)((scw >> shbase) & 7u) + 1.0f);                                \
    float dl2 = d * (2.0f * (float)((scw >> (shbase + 3u)) & 7u) + 1.0f);                         \
    uint lbase = (g & 1u) * 2u;                                                                   \
    for (uint li = 0u; li < 2u; li++) {                                                           \
        uint l = lbase + li;                                                                      \
        uint qhb = (uint)qh[l >> 1u];                                                             \
        uint idx = (uint)qs[l] | ((qhb << (8u - 4u * (l & 1u))) & 0x700u);                        \
        float delta = (qhb & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;                      \
        float dl = (l < 2u) ? dl1 : dl2;                                                          \
        ulong grid = IQ1S_GRID[idx];                                                              \
        for (uint j = 0u; j < 8u; j++) {                                                          \
            char gv = (char)((grid >> (8u * j)) & 0xFFu);                                         \
            wk[li * 8u + j] = dl * ((float)gv + delta);                                           \
        }                                                                                         \
    }

// NATIVE Q8_0 block (34 B / 32 elems): [f16 d][32 x i8]. 8.5 bpw streamed vs the factored
// form's ~10.2 (codes + scm + dd) — the decode GEMV is bound on exactly this stream. 34 % 4 != 0
// but 34 % 2 == 0 (and buffer/row offsets are block-aligned), so d and the quants use 2-byte
// aligned ushort loads unpacked via char2.
// wk = d * q, the exact dequantize_q8_0 product.
#define DEC16_Q8_0(wk)                                                                            \
    device const ushort* b16 = (device const ushort*)(codes + (ulong)(bi >> 1) * 34ul);           \
    float d = (float)as_type<half>(b16[0]);                                                       \
    device const ushort* qs16 = b16 + 1u + (bi & 1u) * 8u;                                        \
    for (uint k = 0; k < 8u; k++) {                                                               \
        char2 q = as_type<char2>(qs16[k]);                                                        \
        wk[2u * k] = d * (float)q.x;                                                              \
        wk[2u * k + 1u] = d * (float)q.y;                                                         \
    }

// NATIVE Q5_0 block (22 B / 32 elems): [f16 d][4 B qh][16 B nibbles]. 5.5 bpw streamed vs the
// factored form's ~8.6 (5-bit codes land in the 6-bit packing + scm + dd) — gemma Q4_K_M ships
// its q/k/v/gate/up projections as Q5_0, so this is that model family's dominant weight stream.
// Element e < 16: low nibble of qs[e] plus bit e of qh as bit 4; element e >= 16: high nibble of
// qs[e-16] plus bit e of qh. Value = d * (q - 16) — every intermediate is exact in f32, so it
// matches the dequant reference bit-for-bit.
#define DEC16_Q5_0(wk)                                                                            \
    device const ushort* b16 = (device const ushort*)(codes + (ulong)(bi >> 1) * 22ul);           \
    float d = (float)as_type<half>(b16[0]);                                                       \
    uint qh = (uint)b16[1] | ((uint)b16[2] << 16);                                                \
    device const ushort* qs16 = b16 + 3u;                                                         \
    if ((bi & 1u) == 0u) {                                                                        \
        for (uint k = 0; k < 8u; k++) {                                                           \
            uchar2 qb = as_type<uchar2>(qs16[k]);                                                 \
            uint q0 = (uint)(qb.x & 0x0Fu) | (((qh >> (2u * k)) << 4) & 0x10u);                   \
            uint q1 = (uint)(qb.y & 0x0Fu) | (((qh >> (2u * k + 1u)) << 4) & 0x10u);              \
            wk[2u * k] = d * ((float)q0 - 16.0f);                                                 \
            wk[2u * k + 1u] = d * ((float)q1 - 16.0f);                                            \
        }                                                                                         \
    } else {                                                                                      \
        for (uint k = 0; k < 8u; k++) {                                                           \
            uchar2 qb = as_type<uchar2>(qs16[k]);                                                 \
            uint q0 = (uint)(qb.x >> 4) | ((qh >> (2u * k + 12u)) & 0x10u);                       \
            uint q1 = (uint)(qb.y >> 4) | ((qh >> (2u * k + 13u)) & 0x10u);                       \
            wk[2u * k] = d * ((float)q0 - 16.0f);                                                 \
            wk[2u * k + 1u] = d * ((float)q1 - 16.0f);                                            \
        }                                                                                         \
    }

// NATIVE Q5_1 block (24 B / 32 elems): [f16 d][f16 m][4 B qh][16 B nibbles] — the AFFINE sibling
// of Q5_0. value = d * q + m (q in 0..31, NO -16 offset; a per-block f16 `m` min replaces it). The
// 5th bit is assembled from qh EXACTLY as Q5_0 (block stride 24, qh at byte 4, qs at byte 8).
// Bit-for-bit dequantize_row_q5_1 / vec_dot_q5_1_32_batch_scalar
// (crates/infr-cpu/src/kernels/block32/q5_1.rs).
#define DEC16_Q5_1(wk)                                                                            \
    device const ushort* b16 = (device const ushort*)(codes + (ulong)(bi >> 1) * 24ul);           \
    float d = (float)as_type<half>(b16[0]);                                                       \
    float mn = (float)as_type<half>(b16[1]);                                                      \
    uint qh = (uint)b16[2] | ((uint)b16[3] << 16);                                                \
    device const ushort* qs16 = b16 + 4u;                                                         \
    if ((bi & 1u) == 0u) {                                                                        \
        for (uint k = 0; k < 8u; k++) {                                                           \
            uchar2 qb = as_type<uchar2>(qs16[k]);                                                 \
            uint q0 = (uint)(qb.x & 0x0Fu) | (((qh >> (2u * k)) << 4) & 0x10u);                   \
            uint q1 = (uint)(qb.y & 0x0Fu) | (((qh >> (2u * k + 1u)) << 4) & 0x10u);              \
            wk[2u * k] = d * (float)q0 + mn;                                                      \
            wk[2u * k + 1u] = d * (float)q1 + mn;                                                 \
        }                                                                                         \
    } else {                                                                                      \
        for (uint k = 0; k < 8u; k++) {                                                           \
            uchar2 qb = as_type<uchar2>(qs16[k]);                                                 \
            uint q0 = (uint)(qb.x >> 4) | ((qh >> (2u * k + 12u)) & 0x10u);                       \
            uint q1 = (uint)(qb.y >> 4) | ((qh >> (2u * k + 13u)) & 0x10u);                       \
            wk[2u * k] = d * (float)q0 + mn;                                                      \
            wk[2u * k + 1u] = d * (float)q1 + mn;                                                 \
        }                                                                                         \
    }
