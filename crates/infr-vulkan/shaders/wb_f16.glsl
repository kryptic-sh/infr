// The f32 value of the IEEE binary16 in the low half of `bits`, for the int8 decode kernels.
#ifndef WB_F16_GLSL
#define WB_F16_GLSL
float wb_f16tof32(uint bits) { return unpackHalf2x16(bits & 0xffffu).x; }
#endif
