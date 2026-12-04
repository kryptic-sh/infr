// A 16-key V tile staged through shared memory with 0 in place of the keys a mask removes, for
// the direct-read (non-STAGE) P·V of the coopmat flash prefill kernels. Their P·V loads V tiles
// straight from the cache with coopMatLoad, which cannot leave a row out, and multiplies every
// key by its P: a masked key has P = 0, but 0·inf and 0·NaN are NaN, so a non-finite V there
// would poison rows that never attend it (the reference never reads it). Two kinds of key are
// read that way: keys at or past kv_len (the last block runs on to the next 64-key boundary
// and the tiles past kv_len read cache rows a rewind or an earlier, longer sequence left), and
// keys past the causal end of every row a subgroup's P tile holds.
//
// The include site declares `shared float16_t Vt[VT_SUBGROUPS * 256u]` (one 16x16 slot per
// subgroup), and calls VT_STAGE only under a condition uniform across the subgroup. A tile
// with no such key keeps the direct load, and a tile of nothing but such keys is skipped (no
// load, no multiply-add). The staged tile holds the same V for the keys it keeps, and 0 for the
// others, whose P is exactly 0 for every row of the subgroup, so their products are +0 where
// they were ±0, and a skipped tile adds nothing where it added ±0. Either changes only a sum
// that would be exactly -0; the accumulator starts at +0, comes to -0 only when a rescale
// underflows a negative value, and leaves it at the first nonzero term, which the keys a row
// attends come before. Wherever V is finite the output is unchanged, the sign of such a zero
// aside.
//
// Copies V rows k0 .. k0+15 into this subgroup's slot (row k, column c from
// SRC[k * STRIDE + BASE + c], c < 16), with 0 for rows at or past KLIM. Each of the 32 lanes
// moves 8 halves. The leading barrier keeps a previous tile's coopMatLoad ahead of the writes.
#ifndef FLASH_VTILE_GLSL
#define FLASH_VTILE_GLSL
#define VT_STAGE(SRC, K0, KLIM, BASE, STRIDE)                                                  \
    {                                                                                          \
        uint vt_k = gl_SubgroupInvocationID >> 1u;                                             \
        uint vt_c = (gl_SubgroupInvocationID & 1u) * 8u;                                       \
        uint vt_o = gl_SubgroupID * 256u + vt_k * 16u + vt_c;                                  \
        subgroupBarrier();                                                                     \
        if ((K0) + vt_k < (KLIM)) {                                                            \
            uint vt_g = ((K0) + vt_k) * (STRIDE) + (BASE) + vt_c;                              \
            for (uint vt_i = 0u; vt_i < 8u; vt_i++) {                                           \
                Vt[vt_o + vt_i] = SRC[vt_g + vt_i];                                            \
            }                                                                                  \
        } else {                                                                               \
            for (uint vt_i = 0u; vt_i < 8u; vt_i++) {                                           \
                Vt[vt_o + vt_i] = float16_t(0.0);                                              \
            }                                                                                  \
        }                                                                                      \
        subgroupMemoryBarrierShared();                                                         \
        subgroupBarrier();                                                                     \
    }
//
// VT_STAGE_PACKED is the same staging for a site whose tile lives in a float array DST, from
// float DOFF on, with f16 pairs packed into each float (row k at DOFF + k * 8): each lane moves
// 8 halves as 4 packed floats, and 0.0 is a pair of f16 zeros.
#define VT_STAGE_PACKED(SRC, K0, KLIM, BASE, STRIDE, DST, DOFF)                                \
    {                                                                                          \
        uint vt_k = gl_SubgroupInvocationID >> 1u;                                             \
        uint vt_o = (DOFF) + vt_k * 8u + (gl_SubgroupInvocationID & 1u) * 4u;                  \
        subgroupBarrier();                                                                     \
        if ((K0) + vt_k < (KLIM)) {                                                            \
            uint vt_g = ((K0) + vt_k) * (STRIDE) + (BASE) + (gl_SubgroupInvocationID & 1u) * 8u; \
            for (uint vt_i = 0u; vt_i < 4u; vt_i++) {                                           \
                DST[vt_o + vt_i] = uintBitsToFloat(packFloat2x16(                              \
                    f16vec2(SRC[vt_g + 2u * vt_i], SRC[vt_g + 2u * vt_i + 1u])));              \
            }                                                                                  \
        } else {                                                                               \
            for (uint vt_i = 0u; vt_i < 4u; vt_i++) {                                           \
                DST[vt_o + vt_i] = 0.0;                                                        \
            }                                                                                  \
        }                                                                                      \
        subgroupMemoryBarrierShared();                                                         \
        subgroupBarrier();                                                                     \
    }
#endif
