// The Walsh-Hadamard butterfly's stages (`Op::Hadamard`), shared by `hadamard.comp` and the
// kernels that fold a rotation into their own work, so they all run the one order the op's doc
// fixes and agree bit for bit.
//
// `buf` is a shared float array holding whole blocks of `block` (a power of two) elements from its
// start, `pairs` the number of butterfly pairs it holds (half its elements in use), `tid` this
// invocation's index of `nthr` cooperating ones. The stages double the pair stride from 1; pair
// `t` of a stage is `(i, i + len)` with `i = (t / len) * 2 * len + t % len`, which never leaves
// its block, and each pair becomes `(a + b, a - b)`. A barrier closes every stage, so the caller
// reaches this in uniform control flow, and the result is in `buf` on return.
#define HAD_STAGES_FROM(buf, pairs, block, tid, nthr, start) \
    for (uint had_len = uint(start); had_len < uint(block); had_len *= 2u) { \
        for (uint had_t = uint(tid); had_t < uint(pairs); had_t += uint(nthr)) { \
            uint had_i = (had_t / had_len) * 2u * had_len + had_t % had_len; \
            float had_a = buf[had_i]; \
            float had_b = buf[had_i + had_len]; \
            buf[had_i] = had_a + had_b; \
            buf[had_i + had_len] = had_a - had_b; \
        } \
        barrier(); \
    }
#define HAD_STAGES(buf, pairs, block, tid, nthr) \
    HAD_STAGES_FROM(buf, pairs, block, tid, nthr, 1u)
// The outer stages after the in-register 32-lane shuffle stages. The final stage writes each
// thread's own final-read positions for the 512/1024 builds (`pairs >= nthr` and `block` a
// multiple of `2 * nthr`), so the last barrier is unnecessary; the earlier stages still close
// with one.
#define HAD_STAGES_NO_LAST_BARRIER(buf, pairs, block, tid, nthr, start) \
    for (uint had_len = uint(start); had_len < uint(block); had_len *= 2u) { \
        for (uint had_t = uint(tid); had_t < uint(pairs); had_t += uint(nthr)) { \
            uint had_i = (had_t / had_len) * 2u * had_len + had_t % had_len; \
            float had_a = buf[had_i]; \
            float had_b = buf[had_i + had_len]; \
            buf[had_i] = had_a + had_b; \
            buf[had_i + had_len] = had_a - had_b; \
        } \
        if (had_len < uint(block) / 2u) { barrier(); } \
    }
