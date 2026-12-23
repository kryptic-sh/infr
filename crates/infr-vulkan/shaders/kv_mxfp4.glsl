// The signed MXFP4 (E2M1) value of 4-bit code `idx`, from the codebook byte-packed four per u32:
// a 4-way dynamic index plus a bitfieldExtract.
#ifndef KV_MXFP4_GLSL
#define KV_MXFP4_GLSL
const uint KV_MXFP4_W[4] = uint[](0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
int kv_mxfp4(uint idx) {
    return bitfieldExtract(int(KV_MXFP4_W[idx >> 2u]), int((idx & 3u) << 3u), 8);
}
#endif
