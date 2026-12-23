// The byte read of a weight block, for the int8 decode kernels (native_mmv*, native_gemm_mmq_*):
// `byte` is a byte offset from the site's weight base.
//
// The include site defines `NW(i)`, its read of weight word `i`, first.
#ifndef WB_RB_GLSL
#define WB_RB_GLSL
uint wb_rb(uint byte) { return (NW(byte >> 2) >> ((byte & 3u) * 8u)) & 0xFFu; }
#endif
