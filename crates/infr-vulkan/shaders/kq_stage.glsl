// K-quant weight and int8 activation staging shared by the K-quant prefill GEMMs
// (`native_gemm_i8cm_kq.comp`, int8 cooperative matrix, and `native_gemm_dp4a_kq.comp`, packed
// int8 dot): each k step, `prefetch` reads BK_STEP 32-element blocks of BT activation rows and BW
// weight rows into registers, and `store_to_shared` decodes them into shared memory as packed int8
// words (`As`, `Bs`, row pitch `QP`) with per-block float scales (`Ad`/`Asum` per token, `Bd`/`Bmin`
// per weight row; symmetric formats Q1_0, TQ1_0, Q6_K, Q3_K, Q2_0, PQ2_0, Q8_0, Q4_0, Q5_0,
// IQ4_NL and IQ4_XS omit `Asum`/`Bmin`, with Q6_K and Q3_K keeping two `Bd` per block — one per
// 16-element half —
// and Q2_K keeping two `Bd`, two `Bmin` and two per-16-element int8 activation sums `Asum` per
// block; Q2_0 (QK=64, 18 B/blk) shares one `Bd` across two 32-blocks and PQ2_0 (-DQ2_0_QK=128u,
// 34 B/blk) across four 32-blocks; Q4_1 and Q5_1 carry an additive `+m` in `Bmin`).
//
// The includer defines, before including: FMT_Q4K, FMT_Q5K, FMT_Q6K, FMT_Q3K, FMT_Q2K, FMT_Q1_0,
// FMT_TQ1_0, FMT_Q2_0, FMT_Q8_0, FMT_Q4_0, FMT_Q4_1, FMT_Q5_0, FMT_Q5_1, FMT_IQ4_NL, FMT_IQ4_XS,
// FMT_MXFP4 or FMT_NVFP4; the constants BT, BW,
// BK_STEP and THREADS (with BT·BK_STEP·2 and BW·BK_STEP·4 multiples of THREADS); the push
// constants `pc` (m, n, k, w_base); the bindings `qa4`, `dact`, `sact`; and includes
// native_weight_addr.glsl with `w_addr` set before the first `prefetch`.
// Shared row pitch in words: BK_STEP blocks of 8 words, padded so neighbouring rows start in
// different banks.
const uint QP = BK_STEP * 8u + 4u;

#if defined(FMT_Q6K) || defined(FMT_Q3K) || defined(FMT_Q2K) || defined(FMT_NVFP4)
const uint KSCALES = 2u; // one weight scale per 16-element half block
#else
const uint KSCALES = 1u;
#endif

shared uint As[BT * QP];
shared uint Bs[BW * QP];
shared float Ad[BK_STEP * BT];
shared float Bd[BK_STEP * KSCALES * BW];
#if defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1) || defined(FMT_Q2K)
shared float Asum[BK_STEP * KSCALES * BT];
shared float Bmin[BK_STEP * KSCALES * BW];
#endif
#ifdef ACT_LO
// The second activation code, its scale and sum (the two-code activations, `-DACT_LO`).
shared uint As2[BT * QP];
#if defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1)
shared float Asum2[BK_STEP * BT];
#endif
#endif

// Register staging, one entry per item this thread moves per k step.
const uint A_PER = (BT * BK_STEP * 2u) / THREADS;               // uvec4 halves of a 32 block
const uint AS_PER = (BT * BK_STEP + THREADS - 1u) / THREADS;    // activation scales
const uint B_PER = (BW * BK_STEP * 4u) / THREADS;               // 8-value quarters of a block
const uint BS_PER = (BW * BK_STEP + THREADS - 1u) / THREADS;    // weight scales

uvec4 pre_a[A_PER];
float pre_as[AS_PER];
// `sact` as loaded: converting it in `prefetch` would wait there on every load still in flight.
int pre_sact[AS_PER];
#ifdef ACT_LO
uvec4 pre_a2[A_PER];
#if defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1)
float pre_as2[AS_PER];
#endif
#endif
#if defined(FMT_Q4K)
const uint SB_WORDS = 36u; // 144-byte superblock: d|dmin, scales[12], qs[128]
uvec2 pre_b[B_PER];
uvec4 pre_bs[BS_PER];
#elif defined(FMT_Q5K)
const uint SB_WORDS = 44u; // 176-byte superblock: d|dmin, scales[12], qh[32], qs[128]
uvec4 pre_b[B_PER];        // qs pair, qh pair
uvec4 pre_bs[BS_PER];
#elif defined(FMT_Q1_0) || defined(FMT_TQ1_0)
#ifndef Q1_0_QK
#define Q1_0_QK 128u
#endif
#ifndef TQ1_0_QK
#define TQ1_0_QK 256
#endif
#ifdef FMT_Q1_0
#include "mmv_unpack_q1.glsl"
#else
#include "mmv_unpack_tq1.glsl"
#endif
uvec2 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q2_0)
#ifndef Q2_0_QK
#define Q2_0_QK 64u
#endif
#define Q2_0_BYTES (2u + Q2_0_QK / 4u) // 18 B (64 elems, Q2_0) or 34 B (128 elems, PQ2_0)
#define Q2_0_SUB_SHIFT ((Q2_0_QK == 128u) ? 2u : 1u)
#define Q2_0_SUB_MASK ((Q2_0_QK / 32u) - 1u)
uint pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q8_0)
const uint Q8_0_BYTES = 34u; // [f16 d][i8 qs[32]], 32 elements — 2-byte aligned
uvec3 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q4_0)
const uint Q4_0_BYTES = 18u; // [f16 d][u8 qs[16]], 32 elements — 2-byte aligned
uvec3 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q4_1)
const uint Q4_1_WORDS = 5u; // [f16 d][f16 m][u8 qs[16]], 20 bytes, 32 elements — word-aligned
uvec2 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q5_0)
const uint Q5_0_BYTES = 22u; // [f16 d][u32 qh][u8 qs[16]], 32 elements — 2-byte aligned
uvec3 pre_b[B_PER];
uvec2 pre_bh[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q5_1)
const uint Q5_1_WORDS = 6u; // [f16 d][f16 m][u32 qh][u8 qs[16]], 24 bytes, 32 elements — word-aligned
uvec3 pre_b[B_PER];         // qs pair, qh
uint pre_bs[BS_PER];
#elif defined(FMT_IQ4_NL)
const uint IQ4_NL_BYTES = 18u; // [f16 d][u8 qs[16]], 32 elements — 2-byte aligned
uvec3 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_IQ4_XS)
const uint IQ4_XS_WORDS = 34u; // [f16 d][u16 scales_h][u8 scales_l[4]][u8 qs[128]], 136 B — word-aligned
uvec2 pre_b[B_PER];
uvec2 pre_bs[BS_PER];
#elif defined(FMT_MXFP4)
const uint MXFP4_BYTES = 17u; // [u8 e8m0][u8 qs[16]], 32 elements — 1-byte aligned
uvec3 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_NVFP4)
const uint NVFP4_WORDS = 9u; // [u8 scales[4]][u8 qs[32]], 36 bytes, 64 elements — word-aligned
uvec2 pre_b[B_PER];
uint pre_bs[BS_PER];
#elif defined(FMT_Q3K)
const uint Q3K_BYTES = 110u; // [u8 hmask[32]][u8 qs[64]][u8 scales[12]][f16 d] — 2-byte aligned
uvec3 pre_bl[B_PER];
uvec3 pre_bh[B_PER];
uvec4 pre_bs[BS_PER];
#elif defined(FMT_Q2K)
const uint Q2K_WORDS = 21u; // [u8 scales[16]][u8 qs[64]][f16 d][f16 dmin], 84 B — word-aligned
uvec2 pre_b[B_PER];
uvec2 pre_bs[BS_PER];
#else
const uint SB_BYTES = 210u; // ql[128], qh[64], scales[16] int8, d f16 — only 2-byte aligned
uvec3 pre_bl[B_PER];
uvec3 pre_bh[B_PER];
uvec2 pre_bs[BS_PER];
#endif

// The 32-element weight block a (row, step-local block) item reads.
uint wblock(uint o0, uint row, uint kb, uint ks) {
    return (pc.w_base + (o0 + row) * pc.k) / 32u + kb + ks;
}

#if defined(FMT_Q6K) || defined(FMT_Q2_0) || defined(FMT_Q8_0) || defined(FMT_Q4_0) || defined(FMT_Q5_0) || defined(FMT_IQ4_NL) || defined(FMT_Q1_0) || defined(FMT_TQ1_0)
uint half16(uint word, uint byte_off) {
    return (byte_off & 2u) == 0u ? (word & 0xFFFFu) : (word >> 16u);
}
#endif

#if defined(FMT_Q1_0) || defined(FMT_TQ1_0)
uint kq_read4(uint off) {
    uint w = arena_word(off >> 2u);
    if ((off & 3u) == 0u) { return w; }
    return (w >> 16u) | (arena_word((off >> 2u) + 1u) << 16u);
}
#endif
#if defined(FMT_Q6K) || defined(FMT_Q3K) || defined(FMT_Q8_0) || defined(FMT_Q4_0) || defined(FMT_Q5_0) || defined(FMT_IQ4_NL)
// Eight bytes at a 2-byte-aligned offset: up to three words read raw (skipping the third word when
// already 4-byte-aligned so the last 2-aligned block never reads past the buffer end); `join8`
// shifts them into place once the loads have landed.
uvec3 read8(uint byte_off) {
    uint wi = byte_off >> 2u;
    uint w0 = arena_word(wi);
    uint w1 = arena_word(wi + 1u);
    uint w2 = (byte_off & 2u) == 0u ? 0u : arena_word(wi + 2u);
    return uvec3(w0, w1, w2);
}
uvec2 join8(uvec3 w, uint byte_off) {
    if ((byte_off & 2u) == 0u) {
        return w.xy;
    }
    return uvec2((w.x >> 16u) | (w.y << 16u), (w.y >> 16u) | (w.z << 16u));
}
#endif

#ifdef FMT_Q6K
// Signed 6-bit value q − 32 in each byte of a packed word.
uint recenter32(uint v) {
    return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
#endif

#ifdef FMT_Q2_0
#include "wb_unpack_q2.glsl"
#endif

#ifdef FMT_Q5_0
#include "wb_pack_q5_4.glsl"
#endif

#ifdef FMT_Q5_1
uint q5_1_hi(uint h4) { return ((h4 & 0xFu) * 0x02040810u) & 0x10101010u; }
#endif

#if defined(FMT_IQ4_NL) || defined(FMT_IQ4_XS)
// Byte-packed signed int8 LUT for IQ4_NL / IQ4_XS:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
#include "kv_iq4nl.glsl"
uint kv_iq4nl_byte(uint idx) {
    return (KV_IQ4NL_W[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
}
uint unpack_iq4nl_word(uint q) {
    return kv_iq4nl_byte(q & 0xFu)
        | (kv_iq4nl_byte((q >> 8u) & 0xFu) << 8u)
        | (kv_iq4nl_byte((q >> 16u) & 0xFu) << 16u)
        | (kv_iq4nl_byte((q >> 24u) & 0xFu) << 24u);
}
#endif

#if defined(FMT_MXFP4) || defined(FMT_NVFP4)
#include "kv_mxfp4.glsl"
uint kv_mxfp4_byte(uint idx) {
    return (KV_MXFP4_W[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
}
uint unpack_mxfp4_word(uint q) {
    return kv_mxfp4_byte(q & 0xFu)
        | (kv_mxfp4_byte((q >> 8u) & 0xFu) << 8u)
        | (kv_mxfp4_byte((q >> 16u) & 0xFu) << 16u)
        | (kv_mxfp4_byte((q >> 24u) & 0xFu) << 24u);
}
#endif
#ifdef FMT_MXFP4
float e8m0_half(uint x) {
    if (x < 2u) { return uintBitsToFloat(0x00200000u << x); }
    return uintBitsToFloat((x - 1u) << 23u);
}
// Eight bytes at any 1-byte-aligned offset: up to three words read raw (skipping the third word
// when already 4-byte-aligned so the last block never reads past the buffer end).
uvec3 read8_u8(uint byte_off) {
    uint wi = byte_off >> 2u;
    uint w0 = arena_word(wi);
    uint w1 = arena_word(wi + 1u);
    uint w2 = (byte_off & 3u) == 0u ? 0u : arena_word(wi + 2u);
    return uvec3(w0, w1, w2);
}
uvec2 join8_u8(uvec3 w, uint byte_off) {
    uint sh = (byte_off & 3u) << 3u;
    if (sh == 0u) {
        return w.xy;
    }
    uint rsh = 32u - sh;
    return uvec2((w.x >> sh) | (w.y << rsh), (w.y >> sh) | (w.z << rsh));
}
#endif
#ifdef FMT_NVFP4
float ue4m3(uint x) {
    if (x == 0u || x == 0x7Fu) { return 0.0; }
    uint e = (x >> 3u) & 0xFu;
    float man = float(x & 7u);
    float raw = (e == 0u) ? ldexp(man, -9)
                          : ldexp(1.0 + man * 0.125, int(e) - 7);
    return raw * 0.5;
}
#endif

#ifdef FMT_Q2K
// Exact signed sum of 16 packed int8 activations in a uvec4 via carry-free SWAR:
// flip sign bits (b + 128 in 0..255), sum even/odd bytes into 16-bit lanes across all 4 words
// (max 4*510 = 2040 per lane, no overflow), fold the two halves and subtract 16*128 = 2048.
uint sum_u8_to_u16x2(uint w) {
    uint u = w ^ 0x80808080u;
    return (u & 0x00FF00FFu) + ((u >> 8u) & 0x00FF00FFu);
}
int sum_i8x16(uvec4 v) {
    uint t = sum_u8_to_u16x2(v.x) + sum_u8_to_u16x2(v.y)
        + sum_u8_to_u16x2(v.z) + sum_u8_to_u16x2(v.w);
    return int((t & 0xFFFFu) + (t >> 16u)) - 2048;
}
#endif

#ifndef KQ_ROW_END
#define KQ_ROW_END pc.m
#endif

void prefetch(uint t0, uint o0, uint kb, uint tid) {
    uint nblk = pc.k / 32u;
    [[unroll]] for (uint i = 0u; i < A_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / (BK_STEP * 2u);
        uint q = idx % (BK_STEP * 2u);
        uint row = t0 + r;
        pre_a[i] = row < KQ_ROW_END ? qa4[row * (pc.k / 16u) + kb * 2u + q] : uvec4(0u);
#ifdef ACT_LO
        pre_a2[i] = row < KQ_ROW_END ? qlo4[row * (pc.k / 16u) + kb * 2u + q] : uvec4(0u);
#endif
    }
    [[unroll]] for (uint i = 0u; i < AS_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / BK_STEP;
        uint ks = idx % BK_STEP;
        uint row = t0 + r;
        bool live = idx < BT * BK_STEP && row < KQ_ROW_END;
        uint at = row * nblk + kb + ks;
        pre_as[i] = live ? float(dact[at]) : 0.0;
        pre_sact[i] = live ? int(sact[at]) : 0;
#ifdef ACT_LO
#if defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1)
        pre_as2[i] = live ? slo[at] : 0.0;
#endif
#endif
    }
    [[unroll]] for (uint i = 0u; i < B_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / (BK_STEP * 4u);
        uint ks = (idx / 4u) % BK_STEP;
        uint lr = idx % 4u;
        uint gb = wblock(o0, r, kb, ks);
        uint sb = gb >> 3u;
        uint sub = gb & 7u;
#if defined(FMT_Q4K)
        pre_b[i] = arena_word2(sb * SB_WORDS + 4u + (sub >> 1u) * 8u + lr * 2u);
#elif defined(FMT_Q5K)
        uvec2 qs = arena_word2(sb * SB_WORDS + 12u + (sub >> 1u) * 8u + lr * 2u);
        uvec2 qh = arena_word2(sb * SB_WORDS + 4u + lr * 2u);
        pre_b[i] = uvec4(qs, qh);
#elif defined(FMT_Q1_0) || defined(FMT_TQ1_0)
        uint gelem = pc.w_base + (o0 + r) * pc.k + (kb + ks) * 32u;
#ifdef FMT_Q1_0
        uint bd = (gelem / Q1_0_QK) * Q1_0_BPB;
        uint byte_off = bd + 2u + (((gelem % Q1_0_QK) + lr * 8u) >> 3u);
        uint b = (arena_word(byte_off >> 2u) >> ((byte_off & 3u) * 8u)) & 0xFFu;
        pre_b[i] = uvec2(uint(mmv_unpack_q1(b)), uint(mmv_unpack_q1(b >> 4u)));
#else
        uint bd = (gelem / uint(TQ1_0_QK)) * TQ1_0_BPB;
        uint p0 = (gelem % uint(TQ1_0_QK)) + lr * 8u;
        uint qw0 = kq_read4(bd + mmv_tq1_src4(p0));
        uint qw1 = kq_read4(bd + mmv_tq1_src4(p0 + 4u));
        pre_b[i] = uvec2(uint(mmv_unpack_tq1_group4(p0, qw0)),
                         uint(mmv_unpack_tq1_group4(p0 + 4u, qw1)));
#endif
#elif defined(FMT_Q2_0)
        uint q_off = (gb >> Q2_0_SUB_SHIFT) * Q2_0_BYTES + 2u + (gb & Q2_0_SUB_MASK) * 8u + lr * 2u;
        pre_b[i] = arena_word(q_off >> 2u);
#elif defined(FMT_Q8_0)
        pre_b[i] = read8(gb * Q8_0_BYTES + 2u + lr * 8u);
#elif defined(FMT_Q4_0)
        pre_b[i] = read8(gb * Q4_0_BYTES + 2u + (lr & 1u) * 8u);
#elif defined(FMT_Q4_1)
        pre_b[i] = arena_word2(gb * Q4_1_WORDS + 1u + (lr & 1u) * 2u);
#elif defined(FMT_Q5_0)
        uint base = gb * Q5_0_BYTES;
        pre_b[i] = read8(base + 6u + (lr & 1u) * 8u);
        pre_bh[i] = arena_word2(base >> 2u);
#elif defined(FMT_Q5_1)
        uvec2 qs = arena_word2(gb * Q5_1_WORDS + 2u + (lr & 1u) * 2u);
        uint qh = arena_word(gb * Q5_1_WORDS + 1u);
        pre_b[i] = uvec3(qs, qh);
#elif defined(FMT_IQ4_NL)
        pre_b[i] = read8(gb * IQ4_NL_BYTES + 2u + (lr & 1u) * 8u);
#elif defined(FMT_IQ4_XS)
        pre_b[i] = arena_word2(sb * IQ4_XS_WORDS + 2u + sub * 4u + (lr & 1u) * 2u);
#elif defined(FMT_MXFP4)
        pre_b[i] = read8_u8(gb * MXFP4_BYTES + 1u + (lr & 1u) * 8u);
#elif defined(FMT_NVFP4)
        pre_b[i] = arena_word2((gb >> 1u) * NVFP4_WORDS + 1u + (gb & 1u) * 4u + (lr >> 1u) * 2u);
#elif defined(FMT_Q3K)
        uint base = sb * Q3K_BYTES;
        pre_bl[i] = read8(base + 32u + (sub >> 2u) * 32u + lr * 8u);
        pre_bh[i] = read8(base + lr * 8u);
#elif defined(FMT_Q2K)
        pre_b[i] = arena_word2(sb * Q2K_WORDS + 4u + (sub >> 2u) * 8u + lr * 2u);
#else
        uint g = sub >> 2u;
        uint j = sub & 3u;
        uint base = sb * SB_BYTES;
        pre_bl[i] = read8(base + g * 64u + (j & 1u) * 32u + lr * 8u);
        pre_bh[i] = read8(base + 128u + g * 32u + lr * 8u);
#endif
    }
    [[unroll]] for (uint i = 0u; i < BS_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / BK_STEP;
        uint ks = idx % BK_STEP;
        if (idx < BW * BK_STEP) {
            uint gb = wblock(o0, r, kb, ks);
            uint sb = gb >> 3u;
#if defined(FMT_Q6K)
            uint base = sb * SB_BYTES;
            uint sub = gb & 7u;
            pre_bs[i] = uvec2(arena_word((base + 192u + sub * 2u) >> 2u),
                              arena_word((base + 208u) >> 2u));
#elif defined(FMT_Q1_0) || defined(FMT_TQ1_0)
            uint gelem = pc.w_base + (o0 + r) * pc.k + (kb + ks) * 32u;
#ifdef FMT_Q1_0
            uint bd = (gelem / Q1_0_QK) * Q1_0_BPB;
#else
            uint bd = (gelem / uint(TQ1_0_QK)) * TQ1_0_BPB + TQ1_0_BPB - 2u;
#endif
            pre_bs[i] = arena_word(bd >> 2u);
#elif defined(FMT_Q2_0)
            uint base = (gb >> Q2_0_SUB_SHIFT) * Q2_0_BYTES;
            pre_bs[i] = arena_word(base >> 2u);
#elif defined(FMT_Q8_0)
            pre_bs[i] = arena_word((gb * Q8_0_BYTES) >> 2u);
#elif defined(FMT_Q4_0)
            pre_bs[i] = arena_word((gb * Q4_0_BYTES) >> 2u);
#elif defined(FMT_Q4_1)
            pre_bs[i] = arena_word(gb * Q4_1_WORDS);
#elif defined(FMT_Q5_0)
            pre_bs[i] = arena_word((gb * Q5_0_BYTES) >> 2u);
#elif defined(FMT_Q5_1)
            pre_bs[i] = arena_word(gb * Q5_1_WORDS);
#elif defined(FMT_IQ4_NL)
            pre_bs[i] = arena_word((gb * IQ4_NL_BYTES) >> 2u);
#elif defined(FMT_IQ4_XS)
            pre_bs[i] = arena_word2(sb * IQ4_XS_WORDS);
#elif defined(FMT_MXFP4)
            pre_bs[i] = arena_word((gb * MXFP4_BYTES) >> 2u);
#elif defined(FMT_NVFP4)
            pre_bs[i] = arena_word((gb >> 1u) * NVFP4_WORDS);
#elif defined(FMT_Q3K)
            uint base = sb * Q3K_BYTES;
            pre_bs[i] = arena_word4((base + 96u) >> 2u);
#elif defined(FMT_Q2K)
            uint sub = gb & 7u;
            pre_bs[i] = uvec2(arena_word(sb * Q2K_WORDS + (sub >> 1u)),
                              arena_word(sb * Q2K_WORDS + 20u));
#else
            pre_bs[i] = arena_word4(sb * SB_WORDS);
#endif
        }
    }
}

void store_to_shared(uint o0, uint kb, uint tid) {
    [[unroll]] for (uint i = 0u; i < A_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / (BK_STEP * 2u);
        uint q = idx % (BK_STEP * 2u);
        uint at = r * QP + q * 4u;
        As[at] = pre_a[i].x;
        As[at + 1u] = pre_a[i].y;
        As[at + 2u] = pre_a[i].z;
        As[at + 3u] = pre_a[i].w;
#ifdef FMT_Q2K
        Asum[q * BT + r] = float(sum_i8x16(pre_a[i]));
#endif
#ifdef ACT_LO
        As2[at] = pre_a2[i].x;
        As2[at + 1u] = pre_a2[i].y;
        As2[at + 2u] = pre_a2[i].z;
        As2[at + 3u] = pre_a2[i].w;
#endif
    }
    [[unroll]] for (uint i = 0u; i < AS_PER; i++) {
        uint idx = tid + i * THREADS;
        if (idx < BT * BK_STEP) {
            uint r = idx / BK_STEP;
            uint ks = idx % BK_STEP;
            Ad[ks * BT + r] = pre_as[i];
#if defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1)
            Asum[ks * BT + r] = pre_as[i] * float(pre_sact[i]);
#endif
#if defined(ACT_LO) && (defined(FMT_Q4K) || defined(FMT_Q5K) || defined(FMT_Q4_1) || defined(FMT_Q5_1))
            Asum2[ks * BT + r] = pre_as2[i];
#endif
        }
    }
    [[unroll]] for (uint i = 0u; i < B_PER; i++) {
        uint idx = tid + i * THREADS;
        uint r = idx / (BK_STEP * 4u);
        uint ks = (idx / 4u) % BK_STEP;
        uint lr = idx % 4u;
        uint sub = wblock(o0, r, kb, ks) & 7u;
        uvec2 v;
#if defined(FMT_Q4K)
        v = (pre_b[i] >> ((sub & 1u) * 4u)) & 0x0F0F0F0Fu;
#elif defined(FMT_Q5K)
        v = (pre_b[i].xy >> ((sub & 1u) * 4u)) & 0x0F0F0F0Fu;
        v |= ((pre_b[i].zw >> sub) & 0x01010101u) << 4u;
#elif defined(FMT_Q1_0) || defined(FMT_TQ1_0)
        v = pre_b[i];
#elif defined(FMT_Q2_0)
        uint gb = wblock(o0, r, kb, ks);
        uint q_off = (gb >> Q2_0_SUB_SHIFT) * Q2_0_BYTES + 2u + (gb & Q2_0_SUB_MASK) * 8u + lr * 2u;
        uint h = half16(pre_b[i], q_off);
        v = uvec2(wb_unpack_q2(h & 0xFFu), wb_unpack_q2(h >> 8u));
#elif defined(FMT_Q8_0)
        uint gb = wblock(o0, r, kb, ks);
        v = join8(pre_b[i], gb * Q8_0_BYTES + 2u + lr * 8u);
#elif defined(FMT_Q4_0)
        uint gb = wblock(o0, r, kb, ks);
        uvec2 q = join8(pre_b[i], gb * Q4_0_BYTES + 2u + (lr & 1u) * 8u);
        uint sh = (lr >> 1u) * 4u;
        q = (q >> sh) & 0x0F0F0F0Fu;
        v = (q + 0x78787878u) ^ 0x80808080u;
#elif defined(FMT_Q4_1)
        uint sh = (lr >> 1u) * 4u;
        v = (pre_b[i] >> sh) & 0x0F0F0F0Fu;
#elif defined(FMT_Q5_0)
        uint gb = wblock(o0, r, kb, ks);
        uint base = gb * Q5_0_BYTES;
        uvec2 q = join8(pre_b[i], base + 6u + (lr & 1u) * 8u);
        uint sh = (lr >> 1u) * 4u;
        q = (q >> sh) & 0x0F0F0F0Fu;
        uint qh = (base & 2u) == 0u ? ((pre_bh[i].x >> 16u) | (pre_bh[i].y << 16u)) : pre_bh[i].y;
        uint nqh = (~qh) >> (lr * 8u);
        v = uvec2(wb_pack_q5_4(q.x, nqh & 0xFu), wb_pack_q5_4(q.y, (nqh >> 4u) & 0xFu));
#elif defined(FMT_Q5_1)
        uint sh = (lr >> 1u) * 4u;
        uvec2 q = (pre_b[i].xy >> sh) & 0x0F0F0F0Fu;
        uint h8 = pre_b[i].z >> (lr * 8u);
        v = uvec2(q.x | q5_1_hi(h8), q.y | q5_1_hi(h8 >> 4u));
#elif defined(FMT_IQ4_NL)
        uint gb = wblock(o0, r, kb, ks);
        uvec2 q = join8(pre_b[i], gb * IQ4_NL_BYTES + 2u + (lr & 1u) * 8u);
        uint sh = (lr >> 1u) * 4u;
        q = (q >> sh) & 0x0F0F0F0Fu;
        v = uvec2(unpack_iq4nl_word(q.x), unpack_iq4nl_word(q.y));
#elif defined(FMT_IQ4_XS)
        uint sh = (lr >> 1u) * 4u;
        uvec2 q = (pre_b[i] >> sh) & 0x0F0F0F0Fu;
        v = uvec2(unpack_iq4nl_word(q.x), unpack_iq4nl_word(q.y));
#elif defined(FMT_MXFP4)
        uint gb = wblock(o0, r, kb, ks);
        uvec2 q = join8_u8(pre_b[i], gb * MXFP4_BYTES + 1u + (lr & 1u) * 8u);
        uint sh = (lr >> 1u) * 4u;
        q = (q >> sh) & 0x0F0F0F0Fu;
        v = uvec2(unpack_mxfp4_word(q.x), unpack_mxfp4_word(q.y));
#elif defined(FMT_NVFP4)
        uint sh = (lr & 1u) * 4u;
        uvec2 q = (pre_b[i] >> sh) & 0x0F0F0F0Fu;
        v = uvec2(unpack_mxfp4_word(q.x), unpack_mxfp4_word(q.y));
#elif defined(FMT_Q3K)
        uint gb = wblock(o0, r, kb, ks);
        uint base = (gb >> 3u) * Q3K_BYTES;
        uvec2 ql = join8(pre_bl[i], base + 32u + (sub >> 2u) * 32u + lr * 8u);
        uvec2 qh = join8(pre_bh[i], base + lr * 8u);
        uint sh = (sub & 3u) * 2u;
        uvec2 q = ((ql >> sh) & 0x03030303u) | (((qh >> sub) & 0x01010101u) << 2u);
        v = (q + 0x7C7C7C7Cu) ^ 0x80808080u;
#elif defined(FMT_Q2K)
        uint sh = (sub & 3u) * 2u;
        v = (pre_b[i] >> sh) & 0x03030303u;
#else
        uint gb = wblock(o0, r, kb, ks);
        uint base = (gb >> 3u) * SB_BYTES;
        uint g = sub >> 2u;
        uint j = sub & 3u;
        uvec2 ql = join8(pre_bl[i], base + g * 64u + (j & 1u) * 32u + lr * 8u);
        uvec2 qh = join8(pre_bh[i], base + 128u + g * 32u + lr * 8u);
        ql = (ql >> ((j >> 1u) * 4u)) & 0x0F0F0F0Fu;
        v = ql | (((qh >> (j * 2u)) & 0x03030303u) << 4u);
        v = uvec2(recenter32(v.x), recenter32(v.y));
#endif
        uint at = r * QP + ks * 8u + lr * 2u;
        Bs[at] = v.x;
        Bs[at + 1u] = v.y;
    }
    [[unroll]] for (uint i = 0u; i < BS_PER; i++) {
        uint idx = tid + i * THREADS;
        if (idx < BW * BK_STEP) {
            uint r = idx / BK_STEP;
            uint ks = idx % BK_STEP;
            uint gb = wblock(o0, r, kb, ks);
            uint sub = gb & 7u;
#if defined(FMT_Q6K)
            uint base = (gb >> 3u) * SB_BYTES;
            uint sc = half16(pre_bs[i].x, base + 192u + sub * 2u);
            float d = unpackHalf2x16(half16(pre_bs[i].y, base + 208u)).x;
            Bd[(ks * KSCALES) * BW + r] = d * float(int(sc << 24u) >> 24);
            Bd[(ks * KSCALES + 1u) * BW + r] = d * float(int(sc << 16u) >> 24);
#elif defined(FMT_Q1_0) || defined(FMT_TQ1_0)
            uint gelem = pc.w_base + (o0 + r) * pc.k + (kb + ks) * 32u;
#ifdef FMT_Q1_0
            uint sb = (gelem / Q1_0_QK) * Q1_0_BPB;
#else
            uint sb = (gelem / uint(TQ1_0_QK)) * TQ1_0_BPB + TQ1_0_BPB - 2u;
#endif
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], sb)).x;
#elif defined(FMT_Q2_0)
            uint base = (gb >> Q2_0_SUB_SHIFT) * Q2_0_BYTES;
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], base)).x;
#elif defined(FMT_Q8_0)
            uint base = gb * Q8_0_BYTES;
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], base)).x;
#elif defined(FMT_Q4_0)
            uint base = gb * Q4_0_BYTES;
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], base)).x;
#elif defined(FMT_Q4_1) || defined(FMT_Q5_1)
            vec2 dm = unpackHalf2x16(pre_bs[i]);
            Bd[ks * BW + r] = dm.x;
            Bmin[ks * BW + r] = dm.y;
#elif defined(FMT_Q5_0)
            uint base = gb * Q5_0_BYTES;
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], base)).x;
#elif defined(FMT_IQ4_NL)
            uint base = gb * IQ4_NL_BYTES;
            Bd[ks * BW + r] = unpackHalf2x16(half16(pre_bs[i], base)).x;
#elif defined(FMT_IQ4_XS)
            float d = unpackHalf2x16(pre_bs[i].x).x;
            uint scales_h = pre_bs[i].x >> 16u;
            uint lo = (pre_bs[i].y >> (sub * 4u)) & 0xFu;
            uint hi = (scales_h >> (sub * 2u)) & 3u;
            Bd[ks * BW + r] = d * float(int(lo | (hi << 4u)) - 32);
#elif defined(FMT_MXFP4)
            uint base = gb * MXFP4_BYTES;
            uint e8m0 = (pre_bs[i] >> ((base & 3u) * 8u)) & 0xFFu;
            Bd[ks * BW + r] = e8m0_half(e8m0);
#elif defined(FMT_NVFP4)
            uint sh = (gb & 1u) << 4u;
            Bd[(ks * KSCALES) * BW + r] = ue4m3((pre_bs[i] >> sh) & 0xFFu);
            Bd[(ks * KSCALES + 1u) * BW + r] = ue4m3((pre_bs[i] >> (sh + 8u)) & 0xFFu);
#elif defined(FMT_Q3K)
            uint base = (gb >> 3u) * Q3K_BYTES;
            uvec4 scw = pre_bs[i];
            uint a0, a1, a2, d_bits;
            if ((base & 2u) == 0u) {
                a0 = scw.x;
                a1 = scw.y;
                a2 = scw.z;
                d_bits = scw.w & 0xFFFFu;
            } else {
                a0 = (scw.x >> 16u) | (scw.y << 16u);
                a1 = (scw.y >> 16u) | (scw.z << 16u);
                a2 = (scw.z >> 16u) | (scw.w << 16u);
                d_bits = scw.w >> 16u;
            }
            uint a_sel = ((sub & 2u) == 0u) ? a0 : a1;
            uint lo = (sub < 4u) ? (a_sel & 0x0F0F0F0Fu) : ((a_sel >> 4u) & 0x0F0F0F0Fu);
            uint hi = ((a2 >> ((sub >> 1u) * 2u)) & 0x03030303u) << 4u;
            uint pair = ((lo | hi) >> ((sub & 1u) * 16u)) & 0xFFFFu;
            float d = unpackHalf2x16(d_bits).x;
            Bd[(ks * KSCALES) * BW + r] = d * float(int(pair & 0xFFu) - 32);
            Bd[(ks * KSCALES + 1u) * BW + r] = d * float(int(pair >> 8u) - 32);
#elif defined(FMT_Q2K)
            uint pair = (pre_bs[i].x >> ((sub & 1u) * 16u)) & 0xFFFFu;
            uint sb0 = pair & 0xFFu;
            uint sb1 = pair >> 8u;
            vec2 dm = unpackHalf2x16(pre_bs[i].y);
            Bd[(ks * KSCALES) * BW + r] = dm.x * float(sb0 & 0xFu);
            Bd[(ks * KSCALES + 1u) * BW + r] = dm.x * float(sb1 & 0xFu);
            Bmin[(ks * KSCALES) * BW + r] = -dm.y * float(sb0 >> 4u);
            Bmin[(ks * KSCALES + 1u) * BW + r] = -dm.y * float(sb1 >> 4u);
#else
            // get_scale_min_k4: for j < 4 the 6-bit scale/min sit in bytes j and j+4; above
            // that they are split across byte j+4 (low bits) and the top two bits of bytes
            // j-4 and j. Byte b of the scales lives in word 1 + b/4 at lane b%4.
            uint j = sub & 3u;
            uint s_j = (pre_bs[i].y >> (8u * j)) & 0xFFu;
            uint s_j4 = (pre_bs[i].z >> (8u * j)) & 0xFFu;
            uint s_j8 = (pre_bs[i].w >> (8u * j)) & 0xFFu;
            uint sc = sub < 4u ? (s_j & 0x3Fu) : ((s_j8 & 0x0Fu) | ((s_j >> 6u) << 4u));
            uint mn = sub < 4u ? (s_j4 & 0x3Fu) : ((s_j8 >> 4u) | ((s_j4 >> 6u) << 4u));
            vec2 dm = unpackHalf2x16(pre_bs[i].x);
            Bd[ks * BW + r] = dm.x * float(sc);
            Bmin[ks * BW + r] = -dm.y * float(mn);
#endif
        }
    }
}
