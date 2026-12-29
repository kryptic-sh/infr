// The signed MXFP4 (E2M1) value of 4-bit code `idx`, from the codebook byte-packed four per u32:
// a 4-way dynamic index plus a bitfieldExtract.
#ifndef KV_MXFP4_GLSL
#define KV_MXFP4_GLSL
const uint KV_MXFP4_W[4] = uint[](0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
int kv_mxfp4(uint idx) {
    return bitfieldExtract(int(KV_MXFP4_W[idx >> 2u]), int((idx & 3u) << 3u), 8);
}
// One qs byte as the pair of packed signed values it encodes: the low nibble is element j's
// code, the high nibble element j+16's. Callers build a 256-entry shared LUT with this once per
// workgroup, then one LDS lookup yields both nibbles' int8 values (low byte, high byte).
#define KV_MXFP4_PAIR(byte) \
    ((uint(kv_mxfp4((byte) & 0xFu)) & 0xFFu) | ((uint(kv_mxfp4(((byte) >> 4u) & 0xFu)) & 0xFFu) << 8u))
#endif
