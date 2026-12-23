// The signed value of the byte in the low 8 bits of `b` (0..255), by compare and subtract: the
// spelling of the native_mmv* kernels.
#ifndef WB_SGN8_GLSL
#define WB_SGN8_GLSL
int wb_sgn8(uint b) { return int(b) - ((b > 127u) ? 256 : 0); }
#endif
