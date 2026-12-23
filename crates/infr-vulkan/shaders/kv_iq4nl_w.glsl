// ggml's `kvalues_iq4nl`, the IQ4_NL / IQ4_XS signed codebook
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, byte-packed four per
// u32.
#ifndef KV_IQ4NL_W_GLSL
#define KV_IQ4NL_W_GLSL
const uint KV_IQ4NL_W[4] = uint[](0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
#endif
