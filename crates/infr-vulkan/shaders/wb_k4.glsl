// The Q4_K / Q5_K 6-bit scale and min of sub-block `i` (0..7) from the 12-byte scales field at
// byte `sb`, as uvec2(scale, min).
//
// The include site defines `NW(i)` first (wb_rb.glsl).
#ifndef WB_K4_GLSL
#define WB_K4_GLSL
#include "wb_rb.glsl"
uvec2 wb_k4(uint i, uint sb) {
    if (i < 4u) { return uvec2(wb_rb(sb + i) & 63u, wb_rb(sb + i + 4u) & 63u); }
    uint sc = (wb_rb(sb + i + 4u) & 0xFu) | ((wb_rb(sb + i - 4u) >> 6u) << 4u);
    uint mn = (wb_rb(sb + i + 4u) >> 4u) | ((wb_rb(sb + i) >> 6u) << 4u);
    return uvec2(sc, mn);
}
#endif
