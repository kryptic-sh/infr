// SWAR unpack of the 4 sequential 2-bit Q2_0 codes in the low byte of `b` into 4 signed int8 lanes
// representing (q - 1) in {-1, 0, +1, +2}: (q + 127) ^ 128 is borrow-free per byte lane. For the
// Q2_0 warp GEMVs (native_mmv_q2_warp, native_mmv_q2_warp_mrow).
#ifndef MMV_UNPACK_Q2_GLSL
#define MMV_UNPACK_Q2_GLSL
int mmv_unpack_q2(uint b) {
    uint x = b & 0xFFu;
    uint t = (x | (x << 12u)) & 0x000F000Fu;
    uint q = (t | (t << 6u)) & 0x03030303u;
    return int((q + 0x7F7F7F7Fu) ^ 0x80808080u);
}
#endif
