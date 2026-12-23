// The signed value of the low byte of `b`, by shifts: the spelling of the native_gemm_mmq_*
// kernels.
#ifndef WB_SGN8_SHIFT_GLSL
#define WB_SGN8_SHIFT_GLSL
int wb_sgn8_shift(uint b) { return int(b << 24u) >> 24; }
#endif
