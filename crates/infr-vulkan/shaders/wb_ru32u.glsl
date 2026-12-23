// The unaligned 32-bit read at byte `byte`, two word loads and a funnel shift, for the int8 decode
// kernels whose weight blocks are only 2-byte aligned (native_mmv_mrow, native_mmv_mw).
//
// The include site defines `NW(i)` first.
#ifndef WB_RU32U_GLSL
#define WB_RU32U_GLSL
uint wb_ru32u(uint byte) {
    uint w0 = NW(byte >> 2u);
    uint sh = (byte & 3u) << 3u;
    if (sh == 0u) { return w0; }
    return (w0 >> sh) | (NW((byte >> 2u) + 1u) << (32u - sh));
}
#endif
