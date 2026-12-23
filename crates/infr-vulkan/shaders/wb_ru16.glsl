// The little-endian 16-bit read over wb_rb.glsl (the site defines its `NW(i)` first).
#ifndef WB_RU16_GLSL
#define WB_RU16_GLSL
#include "wb_rb.glsl"
uint wb_ru16(uint byte) { return wb_rb(byte) | (wb_rb(byte + 1u) << 8u); }
#endif
