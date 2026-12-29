// Planar Q8_0 KV-cache block store for the fused norm/rope/write kernels: one 32-lane subgroup
// (pinned 32, or its virtual half on the wave64 path) hands this helper one 32-element block, the
// shader having computed `amax = subgroupMax(abs(v))`. The bytes and f16 scale are bit-identical
// to `store_q8.comp`'s planar layout (`code byte = element index`, scale at `cap + block*2`).
// Requires the includer to have enabled the f16/16-bit storage extensions (included via wave64
// and the helper's own int8/int16/8bit extensions) and `k_addr` set from the push constants.
#ifndef KV_Q8_STORE_GLSL
#define KV_Q8_STORE_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_8bit_storage : require
#include "wave64.glsl"
#include "exact_div.glsl"
#define KV_STORE_BYTE
#include "kv_addr.glsl"

// Write this lane's element `v` of the block holding element `elem` into `base`'s planar Q8_0
// cache. `cap` is the total cache element count (the scales region's byte base). Only lane 0 of
// the 32-lane subgroup writes the block's f16 scale.
void kv_q8_store_block(uint64_t base, uint elem, float v, float amax, uint cap) {
    float d = exact_div(amax, 127.0);
    float inv = (amax > 0.0) ? exact_div(1.0, d) : 0.0;
    int q = clamp(int(roundEven(v * inv)), -127, 127);
    kv_store_byte(base, elem, uint(q) & 0xFFu);
    if ((gl_SubgroupInvocationID & 31u) == 0u) {
        uint sb = cap + (elem >> 5u) * 2u;
        uint16_t s = float16BitsToUint16(float16_t(d));
        kv_store_byte(base, sb, uint(s & uint16_t(0xFFu)));
        kv_store_byte(base, sb + 1u, uint(s >> 8));
    }
}
#endif
