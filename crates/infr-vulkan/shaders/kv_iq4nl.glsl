// ggml's `kvalues_iq4nl`, the IQ4_NL / IQ4_XS signed codebook
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, byte-packed four per
// u32 in `KV_IQ4NL_W`; `kv_iq4nl(idx)` is the value of 4-bit code `idx`, a 4-way dynamic index plus
// a bitfieldExtract.
#ifndef KV_IQ4NL_GLSL
#define KV_IQ4NL_GLSL
const uint KV_IQ4NL_W[4] = uint[](0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
int kv_iq4nl(uint idx) {
    return bitfieldExtract(int(KV_IQ4NL_W[idx >> 2u]), int((idx & 3u) << 3u), 8);
}
// One qs byte as the pair of packed signed values it encodes: the low nibble is element j's
// code, the high nibble element j+16's. Callers build a 256-entry shared LUT with this once per
// workgroup, then one LDS lookup yields both nibbles' int8 values (low byte, high byte).
#define KV_IQ4NL_PAIR(byte) \
    ((uint(kv_iq4nl((byte) & 0xFu)) & 0xFFu) | ((uint(kv_iq4nl(((byte) >> 4u) & 0xFu)) & 0xFFu) << 8u))
#endif
