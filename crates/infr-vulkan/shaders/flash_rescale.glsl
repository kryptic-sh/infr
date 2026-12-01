// The online-softmax O rescale of the shared-memory coopmat flash prefill kernels, run after the
// barrier that follows a key block's softmax: O *= corr per row, then a barrier before P·V reads
// O. A row whose max held has a correction of exactly 1.0, and O * 1.0 is O bit for bit, so a
// block where no row's correction differs from 1.0 skips the pass and its barrier (a NaN
// correction compares unequal and rescales). Every subgroup reduces all BM corrections, so the
// branch is workgroup-uniform.
//
// The include site declares `shared float Os[BM * <head dim>]` and `shared float corr[BM]`, the
// constant BM and the invocation index `li`, and passes its head dim as HDIM.
#ifndef FLASH_RESCALE_GLSL
#define FLASH_RESCALE_GLSL
#define FLASH_RESCALE_O(HDIM)                                                                  \
    {                                                                                          \
        uint fr_rescale = 0u;                                                                  \
        for (uint fr_r = gl_SubgroupInvocationID; fr_r < BM; fr_r += gl_SubgroupSize) {        \
            fr_rescale |= uint(corr[fr_r] != 1.0);                                             \
        }                                                                                      \
        if (subgroupOr(fr_rescale) != 0u) {                                                    \
            for (uint i = li; i < BM * (HDIM); i += gl_WorkGroupSize.x) {                      \
                Os[i] *= corr[i / (HDIM)];                                                     \
            }                                                                                  \
            barrier();                                                                         \
        }                                                                                      \
    }
#endif
