// Unpack the 4 sequential 2-bit Q2_0 codes of byte `b` (0..255) to 4 signed int8 lanes, q - 1 in
// {-1, 0, +1, +2}, packed in one word. Borrow-free SWAR: q + 0x7F in 0x7F..0x82, XOR 0x80 ->
// {0xFF, 0x00, 0x01, 0x02}. (mmv_unpack_q2.glsl is the warp GEMVs' form: it masks `b` and returns
// int.)
#ifndef WB_UNPACK_Q2_GLSL
#define WB_UNPACK_Q2_GLSL
uint wb_unpack_q2(uint b) {
    uint t = (b | (b << 12u)) & 0x000F000Fu;
    uint q = (t | (t << 6u)) & 0x03030303u;
    return (q + 0x7F7F7F7Fu) ^ 0x80808080u;
}
#endif
