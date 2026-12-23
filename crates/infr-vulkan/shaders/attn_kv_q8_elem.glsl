// attn_kv's planar Q8_0 element reader (the layout is attn_kv_vec4.glsl's): `NAME(idx)` is element
// `idx` of one side of the cache, its int8 code times the f16 scale of block idx/32, and `WORD(w)`
// reads u32 word `w` of that side. A macro that defines the function where the site expands it.
//
// The include site declares `pc.cap`.
#ifndef ATTN_KV_Q8_ELEM_GLSL
#define ATTN_KV_Q8_ELEM_GLSL
#define ATTN_KV_Q8_ELEM(NAME, WORD)                                                   \
    float NAME(uint idx) {                                                            \
        int c = bitfieldExtract(int(WORD(idx >> 2u)), int((idx & 3u) * 8u), 8);       \
        uint bk = idx >> 5u;                                                          \
        return unpackHalf2x16(WORD((pc.cap >> 2u) + (bk >> 1u)))[bk & 1u] * float(c); \
    }
#endif
