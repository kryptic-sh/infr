// The attention kernels' KV vec4 readers: `NAME(i4)` returns elements 4*i4 .. 4*i4+3 of one side
// of the cache. Each is a macro that defines the function where the site expands it, so a build
// takes only the readers of its K and V dtypes.
//
// ATTN_KV_F16_VEC4(NAME, ADDR): an f16 cache read by device address (kv_addr.glsl's ADDR, `k_addr`
// or `v_addr`). One vec4 is two adjacent u32 words, one KV2 read (a single global_load_b64 with a
// saddr scalar base), unpacked to the vec4 the bound `vec4(k4[i])` returns.
//
// ATTN_KV_Q8_VEC4(NAME, WORD): a planar Q8_0 cache (codes int8[cap] then scales f16[cap/32], see
// store_q8), where `WORD(w)` reads u32 word `w` of it. The vec4 is one word of four codes, scaled
// by the block's f16 scale at scale-word cap/4 + block/2 (block = i4/8), lane block&1. The site
// declares `pc.cap`.
#ifndef ATTN_KV_VEC4_GLSL
#define ATTN_KV_VEC4_GLSL
#define ATTN_KV_F16_VEC4(NAME, ADDR)                              \
    vec4 NAME(uint i4) {                                          \
        uvec2 w = KV2(ADDR, i4 << 1u);                            \
        return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));    \
    }
#define ATTN_KV_Q8_VEC4(NAME, WORD)                                          \
    vec4 NAME(uint i4) {                                                     \
        int cw = int(WORD(i4));                                              \
        uint bk = i4 >> 3u;                                                  \
        float d = unpackHalf2x16(WORD((pc.cap >> 2u) + (bk >> 1u)))[bk & 1u]; \
        return d * vec4(bitfieldExtract(cw, 0, 8), bitfieldExtract(cw, 8, 8), \
                        bitfieldExtract(cw, 16, 8), bitfieldExtract(cw, 24, 8)); \
    }
#endif
