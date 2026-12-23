// The FLASH_SOFTMAX_ROW hooks (attn_flash_softmax.glsl) of the flash prefill kernels that hold a
// row in a cluster of lanes over the shared `Ss` / `Ps` tiles (attn_flash_warp, attn_flash_own).
//
// The include site declares `BN`, `Ss`, `Ps`, `mrow`, `lrow` and `corr`, and has the row `r` and
// the lane's column group `cg` in scope where it expands FLASH_SOFTMAX_ROW.
#ifndef FLASH_CLUSTER_ROW_GLSL
#define FLASH_CLUSTER_ROW_GLSL
#define FLASH_S_LOAD(j, jj) Ss[r * BN + (j)]
#define FLASH_S_STORE(j, jj, s) Ss[r * BN + (j)] = (s)
#define FLASH_S_RELOAD(j, jj) Ss[r * BN + (j)]
#define FLASH_P_STORE(j, jj, p) Ps[r * BN + (j)] = float16_t(p)
#define FLASH_ROW_UPDATE(l, m, c) \
    if (cg == 0u) {                \
        lrow[r] = (l);             \
        mrow[r] = (m);             \
        corr[r] = (c);             \
    }
#endif
