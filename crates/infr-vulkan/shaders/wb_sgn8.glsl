// The signed value of an int8 byte, in the two spellings the int8 decode kernels use. There are two
// because they compile differently, so a kernel keeps the one it was built with.
//
// wb_sgn8(b): by compare and subtract, `b` in 0..255 (the native_mmv* kernels).
// wb_sgn8_shift(b): by shifts, of the low byte of `b` (the native_gemm_mmq_* kernels). It reads
// weight-block bytes there and, in native_gemm_mmq_q2_k, activation bytes too.
#ifndef WB_SGN8_GLSL
#define WB_SGN8_GLSL
int wb_sgn8(uint b) { return int(b) - ((b > 127u) ? 256 : 0); }
int wb_sgn8_shift(uint b) { return int(b << 24u) >> 24; }
#endif
