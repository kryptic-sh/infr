// SWAR unpack of 4 base-3 trit bytes in `x` at digit multiplier `m` (3^n in {1, 3, 9, 27, 81})
// into 4 signed int8 lanes in {-1, 0, +1}: each byte's digit is ((b * m mod 256) * 3) >> 8 in
// {0, 1, 2}, computed two bytes at a time per 16-bit lane (b * m <= 255 * 81 = 20655 < 65536,
// zero cross-lane carry), then rebiased borrow-free via (q + 0x7F7F7F7F) ^ 0x80808080.
// Shared by native_mmv_mrow.comp (FMT_TQ1_0) and native_mmv_q2_warp{,_mrow}.comp (FMT_TQ1_0).
#ifndef MMV_UNPACK_TQ1_GLSL
#define MMV_UNPACK_TQ1_GLSL
uint mmv_tq1_pow3(uint n) { return n < 4u ? (0x1B090301u >> (8u * n)) & 0xFFu : 81u; }
int mmv_unpack_tq1(uint x, uint m) {
    uint e = (((x & 0x00FF00FFu) * m) & 0x00FF00FFu) * 3u;
    uint o = ((((x >> 8u) & 0x00FF00FFu) * m) & 0x00FF00FFu) * 3u;
    uint q = ((e >> 8u) & 0x00030003u) | (o & 0x03000300u);
    return int((q + 0x7F7F7F7Fu) ^ 0x80808080u);
}
#endif
