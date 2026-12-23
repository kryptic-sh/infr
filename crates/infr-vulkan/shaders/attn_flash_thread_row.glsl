// The online softmax of one key block for the flash prefill kernels that give each query row its
// own thread (attn_flash, attn_flash_partial): invocation `li < BM` masks and scales the row's
// BN raw scores in `Ss`, writes their probabilities to `Ps` and moves the row's state.
//
// The include site declares `li`, `BM`, `BN`, `qr0`, `kv0`, `scale`, `pc.pos_offset`,
// `pc.kv_len` and the shared `Ss`, `Ps`, `mrow`, `lrow` and `corr`, and includes
// attn_flash_softmax.glsl.
#ifndef FLASH_THREAD_ROW_GLSL
#define FLASH_THREAD_ROW_GLSL
#define FLASH_THREAD_ROW_SOFTMAX \
    if (li < BM) {                                                               \
        uint r = li;                                                             \
        uint qpos = pc.pos_offset + qr0 + r;                                     \
        float rmax = mrow[r];                                                    \
        for (uint j = 0u; j < BN; j++) {                                         \
            uint kpos = kv0 + j;                                                 \
            float s = FLASH_SCORE(Ss[r * BN + j], kpos, qpos, pc.kv_len, scale); \
            Ss[r * BN + j] = s;                                                  \
            rmax = max(rmax, s);                                                 \
        }                                                                        \
        float cf = FLASH_CORR(mrow[r], rmax);                                    \
        float rsum = 0.0;                                                        \
        for (uint j = 0u; j < BN; j++) {                                         \
            float p = FLASH_P(Ss[r * BN + j], rmax);                             \
            Ps[r * BN + j] = float16_t(p);                                       \
            rsum += p;                                                           \
        }                                                                        \
        lrow[r] = FLASH_SUM(lrow[r], cf, rsum);                                  \
        mrow[r] = rmax;                                                          \
        corr[r] = cf;                                                            \
    }
#endif
