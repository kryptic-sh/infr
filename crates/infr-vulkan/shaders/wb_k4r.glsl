// wb_k4.glsl's scale and min over the same 12 bytes already in registers (`sw`, header words
// 1..3 of a Q4_K block).
#ifndef WB_K4R_GLSL
#define WB_K4R_GLSL
uint wb_sbyte(uvec3 sw, uint i) { return (sw[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu; }
uvec2 wb_k4r(uint i, uvec3 sw) {
    if (i < 4u) { return uvec2(wb_sbyte(sw, i) & 63u, wb_sbyte(sw, i + 4u) & 63u); }
    uint sc = (wb_sbyte(sw, i + 4u) & 0xFu) | ((wb_sbyte(sw, i - 4u) >> 6u) << 4u);
    uint mn = (wb_sbyte(sw, i + 4u) >> 4u) | ((wb_sbyte(sw, i) >> 6u) << 4u);
    return uvec2(sc, mn);
}
#endif
