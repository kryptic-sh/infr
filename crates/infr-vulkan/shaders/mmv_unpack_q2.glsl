// SWAR unpack of the 4 sequential 2-bit Q2_0 codes in the low byte of `b` into 4 signed int8 lanes
// representing (q - 1) in {-1, 0, +1, +2}: (q + 127) ^ 128 is borrow-free per byte lane. For the
// Q2_0 warp GEMVs (native_mmv_q2_warp, native_mmv_q2_warp_mrow).
// `mmv_unpack_q2_u` returns raw unsigned codes q in {0, 1, 2, 3} for callers that subtract the
// precomputed activation sub-block sum once per output row (dot(q - 1, a) == dot(q, a) - sum(a)).
#ifndef MMV_UNPACK_Q2_GLSL
#define MMV_UNPACK_Q2_GLSL
int mmv_unpack_q2_u(uint b) {
    uint x = b & 0xFFu;
    uint t = (x | (x << 12u)) & 0x000F000Fu;
    return int((t | (t << 6u)) & 0x03030303u);
}

int mmv_unpack_q2(uint b) {
    uint q = uint(mmv_unpack_q2_u(b));
    return int((q + 0x7F7F7F7Fu) ^ 0x80808080u);
}
#endif
