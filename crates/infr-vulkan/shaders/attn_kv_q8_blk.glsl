// Decode a 32-element contiguous planar Q8_0 KV block starting at element index `gstart`
// (32-aligned) into `v[32]` as f32 values matching `dequant_q8_f16.comp` bit-for-bit once
// rounded to f16. Planar layout: int8 codes[cap] (as u32 words 0..cap/4) followed by f16
// scales[cap/32] (packed 2 per u32 starting at word cap/4).
//
// The include site defines `NW(i)` (reads u32 word `i` of the active KV side) and `pc.cap`.
#ifndef ATTN_KV_Q8_BLK_GLSL
#define ATTN_KV_Q8_BLK_GLSL
void dqblk(uint gstart, out float v[32]) {
    uint bk = gstart >> 5u;
    uint w0 = gstart >> 2u;
    float d = unpackHalf2x16(NW((pc.cap >> 2u) + (bk >> 1u)))[bk & 1u];
    for (uint w = 0u; w < 8u; w++) {
        int cw = int(NW(w0 + w));
        v[w * 4u + 0u] = d * float(bitfieldExtract(cw, 0, 8));
        v[w * 4u + 1u] = d * float(bitfieldExtract(cw, 8, 8));
        v[w * 4u + 2u] = d * float(bitfieldExtract(cw, 16, 8));
        v[w * 4u + 3u] = d * float(bitfieldExtract(cw, 24, 8));
    }
}
#endif
