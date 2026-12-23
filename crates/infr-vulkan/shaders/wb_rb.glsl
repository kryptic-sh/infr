// The byte read of a weight block, for the int8 decode kernels (native_mmv*, native_gemm_mmq_*):
// `byte` is a byte offset from the site's weight base. `wb_` is for "weight block", the prefix of
// these kernels' shared helpers.
//
// The include site defines `NW(i)`, its read of weight word `i`, first.
//
// wb_rb.glsl, wb_ru16.glsl and wb_f16.glsl are separate files on purpose: sites declare their own
// functions between them, and some take wb_f16.glsl alone. Merging them changes the SPIR-V of the
// Q6_K, Q5_1 and Q3_K builds.
#ifndef WB_RB_GLSL
#define WB_RB_GLSL
uint wb_rb(uint byte) { return (NW(byte >> 2) >> ((byte & 3u) * 8u)) & 0xFFu; }
#endif
