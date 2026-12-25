// SWAR unpack of the 4 sequential 1-bit Q1_0 / PQ1_0 sign bits in the low nibble of `n` into 4
// signed int8 lanes representing (b ? +1 : -1) in {-1, +1}: bit i (0..3) spreads into byte i's
// bit 0 with zero carry, then 0xFFFFFFFF ^ (s * 0xFE) maps 0 -> 0xFF (-1) and 1 -> 0x01 (+1)
// borrow-free. Shared by native_mmv_mrow.comp (FMT_Q1_0) and native_mmv_q2_warp{,_mrow}.comp
// (FMT_Q1_0).
#ifndef MMV_UNPACK_Q1_GLSL
#define MMV_UNPACK_Q1_GLSL
#ifndef Q1_0_QK
#define Q1_0_QK 128u
#endif
#define Q1_0_BPB (2u + Q1_0_QK / 8u)
int mmv_unpack_q1(uint n) {
    uint s = ((n & 0xFu) * 0x00204081u) & 0x01010101u;
    return int(0xFFFFFFFFu ^ (s * 0xFEu));
}
#endif
