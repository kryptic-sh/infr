// The online-softmax arithmetic of the coopmat flash prefill kernels (attn_flash,
// attn_flash_partial, attn_flash_warp, attn_flash_own, attn_flash_reg, attn_flash_sg, and the
// split weights of attn_flash_combine), in one place so that a change to it (the exp, the masking)
// reaches every kernel at once and they keep rounding alike.
// Each kernel keeps its own reduction shape (a thread per row, or a cluster of lanes per row);
// what they share is the arithmetic per element and per row:
//
//   FLASH_MASKED(KPOS, QPOS, KVLEN)  whether key KPOS is dropped for the query at QPOS: past the
//       query (causal) or past the KVLEN keys.
//   FLASH_SCORE(RAW, KPOS, QPOS, KVLEN, SCALE)  the score of key KPOS for the query at QPOS:
//       -1e30 where the key is past the query (causal) or past the KVLEN keys, else RAW * SCALE.
//       RAW is evaluated only for a key that is kept.
//   FLASH_P(S, M)             the unnormalised probability exp(S - M) of score S under max M.
//   FLASH_CORR(MOLD, MNEW)    the correction exp(MOLD - MNEW) the running sum and O take when a
//                             row's max moves from MOLD to MNEW.
//   FLASH_SUM(L, CF, RSUM)    the row's new running sum: L * CF + RSUM.
//
// FLASH_SOFTMAX_ROW runs a whole block for one row held by a cluster of LANES consecutive
// lanes, each owning NCOL consecutive columns: the per-lane max and sum over the lane's columns
// in order, then subgroupClustered{Max,Add} over the cluster, and P handed over one value at a
// time. The include site defines, before calling it:
//   FLASH_S_LOAD(j, jj)       the raw score of column j (jj = j - CG*NCOL)
//   FLASH_S_STORE(j, jj, s)   keep the masked, scaled score s of column j
//   FLASH_S_RELOAD(j, jj)     the score kept by FLASH_S_STORE
//   FLASH_P_STORE(j, jj, p)   take the probability p of column j (the site rounds it to f16)
//   FLASH_ROW_UPDATE(l, m, c) keep the row's new sum l and max m, and the correction c that
//                             O takes for this block
// and passes the lane's column group CG, the block's first key KV0, the row's query position
// QPOS, the key count KVLEN, the score scale SCALE, and the row's running max OLDM and sum OLDL.
#ifndef FLASH_SOFTMAX_GLSL
#define FLASH_SOFTMAX_GLSL
#define FLASH_MASKED(KPOS, QPOS, KVLEN) ((KPOS) > (QPOS) || (KPOS) >= (KVLEN))
#define FLASH_SCORE(RAW, KPOS, QPOS, KVLEN, SCALE)                                         \
    (FLASH_MASKED(KPOS, QPOS, KVLEN) ? -1e30 : (RAW) * (SCALE))
#define FLASH_P(S, M) exp((S) - (M))
#define FLASH_CORR(MOLD, MNEW) exp((MOLD) - (MNEW))
#define FLASH_SUM(L, CF, RSUM) ((L) * (CF) + (RSUM))
#define FLASH_SOFTMAX_ROW(LANES, NCOL, CG, KV0, QPOS, KVLEN, SCALE, OLDM, OLDL)                \
    {                                                                                          \
        float fs_lmax = -1e30;                                                                 \
        [[unroll]] for (uint fs_jj = 0u; fs_jj < (NCOL); fs_jj++) {                            \
            uint fs_j = (CG) * (NCOL) + fs_jj;                                                 \
            uint fs_kpos = (KV0) + fs_j;                                                       \
            /* `precise` (SPIR-V NoContraction) keeps `raw * scale` from being contracted with
               `- fs_rmax` inside `FLASH_P` differently between register-held scores (`attn_flash_sg`)
               and shared-memory scores (`attn_flash_warp`, `attn_flash_own`). */                  \
            precise float fs_s = FLASH_SCORE(FLASH_S_LOAD(fs_j, fs_jj), fs_kpos, QPOS, KVLEN, SCALE); \
            FLASH_S_STORE(fs_j, fs_jj, fs_s);                                                  \
            fs_lmax = max(fs_lmax, fs_s);                                                      \
        }                                                                                      \
        float fs_rmax = max((OLDM), subgroupClusteredMax(fs_lmax, (LANES)));                   \
        float fs_cf = FLASH_CORR(OLDM, fs_rmax);                                               \
        float fs_lsum = 0.0;                                                                   \
        [[unroll]] for (uint fs_jj = 0u; fs_jj < (NCOL); fs_jj++) {                            \
            uint fs_j = (CG) * (NCOL) + fs_jj;                                                 \
            float fs_p = FLASH_P(FLASH_S_RELOAD(fs_j, fs_jj), fs_rmax);                        \
            FLASH_P_STORE(fs_j, fs_jj, fs_p);                                                  \
            fs_lsum += fs_p;                                                                   \
        }                                                                                      \
        float fs_rsum = subgroupClusteredAdd(fs_lsum, (LANES));                                \
        FLASH_ROW_UPDATE(FLASH_SUM(OLDL, fs_cf, fs_rsum), fs_rmax, fs_cf)                      \
    }
#endif
