// The little-endian 16-bit read over wb_rb.glsl, which the site includes first.
#ifndef WB_RU16_GLSL
#define WB_RU16_GLSL
uint wb_ru16(uint byte) { return wb_rb(byte) | (wb_rb(byte + 1u) << 8u); }
#endif
