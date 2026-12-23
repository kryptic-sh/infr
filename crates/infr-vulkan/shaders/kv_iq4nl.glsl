// The signed codebook value of 4-bit code `idx` (kv_iq4nl_w.glsl's table): a 4-way dynamic index
// plus a bitfieldExtract.
#ifndef KV_IQ4NL_GLSL
#define KV_IQ4NL_GLSL
#include "kv_iq4nl_w.glsl"
int kv_iq4nl(uint idx) {
    return bitfieldExtract(int(KV_IQ4NL_W[idx >> 2u]), int((idx & 3u) << 3u), 8);
}
#endif
