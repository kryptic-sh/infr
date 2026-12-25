// SWAR unpack of 4 base-3 trit bytes in `x` at digit multiplier `m` (3^n in {1, 3, 9, 27, 81})
// into 4 signed int8 lanes in {-1, 0, +1}: each byte's digit is ((b * m mod 256) * 3) >> 8 in
// {0, 1, 2}, computed two bytes at a time per 16-bit lane (b * m <= 255 * 81 = 20655 < 65536,
// zero cross-lane carry), then rebiased borrow-free via (q + 0x7F7F7F7F) ^ 0x80808080.
// Shared by native_mmv_mrow.comp and native_mmv_q2_warp{,_mrow}.comp and the
// native_gemm_{mmq_q2_0,mmq_wide,i8cm_kq} GEMMs for TQ1_0 (block 256) and PTQ1_0 (-DTQ1_0_QK=128).
#ifndef MMV_UNPACK_TQ1_GLSL
#define MMV_UNPACK_TQ1_GLSL
#ifndef TQ1_0_QK
#define TQ1_0_QK 256
#endif
#if TQ1_0_QK == 256
#define TQ1_0_C1 32u
#define TQ1_0_C2 16u
#define TQ1_0_QH 4u
#define TQ1_0_BPB 54u
#elif TQ1_0_QK == 128
#define TQ1_0_C1 16u
#define TQ1_0_C2 8u
#define TQ1_0_QH 2u
#define TQ1_0_BPB 28u
#else
#error "TQ1_0_QK is 256 or 128"
#endif
uint mmv_tq1_pow3(uint n) { return n < 4u ? (0x1B090301u >> (8u * n)) & 0xFFu : 81u; }
int mmv_unpack_tq1(uint x, uint m) {
    uint e = (((x & 0x00FF00FFu) * m) & 0x00FF00FFu) * 3u;
    uint o = ((((x >> 8u) & 0x00FF00FFu) * m) & 0x00FF00FFu) * 3u;
    uint q = ((e >> 8u) & 0x00030003u) | (o & 0x03000300u);
    return int((q + 0x7F7F7F7Fu) ^ 0x80808080u);
}
// Block-relative source byte of the 4-element group starting at block element offset `p`.
uint mmv_tq1_src4(uint p) {
    if (p < 5u * TQ1_0_C1) { return p % TQ1_0_C1; }
    if (p < 5u * (TQ1_0_C1 + TQ1_0_C2)) {
        return TQ1_0_C1 + (p - 5u * TQ1_0_C1) % TQ1_0_C2;
    }
    return TQ1_0_C1 + TQ1_0_C2;
}
// Decode one 4-element group at block element offset `p`; `qw` is the raw 4-byte little-endian read
// starting at `bd + mmv_tq1_src4(p)` (for PTQ1_0's 2-byte qh region that is `bd + 24`, spanning the
// two qh bytes plus the block's 2-byte scale). The `TQ1_0_QK == 128` qh branch unpacks from the low
// two bytes of each group, masked to `& 0xFFFFu`.
int mmv_unpack_tq1_group4(uint p, uint qw) {
#if TQ1_0_QK == 128
    uint qh = 5u * (TQ1_0_C1 + TQ1_0_C2);
    if (p >= qh) {
        uint d = (p - qh) / 2u;
        int a = mmv_unpack_tq1(qw, mmv_tq1_pow3(d));
        int b = mmv_unpack_tq1(qw, mmv_tq1_pow3(d + 1u));
        return int((uint(a) & 0xFFFFu) | ((uint(b) & 0xFFFFu) << 16u));
    }
#endif
    uint d = p < 5u * TQ1_0_C1 ? p / TQ1_0_C1
           : (p < 5u * (TQ1_0_C1 + TQ1_0_C2) ? (p - 5u * TQ1_0_C1) / TQ1_0_C2
                                             : (p - 5u * (TQ1_0_C1 + TQ1_0_C2)) / TQ1_0_QH);
    return mmv_unpack_tq1(qw, mmv_tq1_pow3(d));
}
#endif
