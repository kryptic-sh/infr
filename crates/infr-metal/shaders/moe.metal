// ---- MoE expert GEMVs: the shared GEMV bodies, batched over the SELECTED experts — one
// dispatch covers all n_used experts (slot = high grid bits), each picking its weight slice
// from the device expert table (`moe_topk` below), so a whole MoE FFN is 7 dispatches with no
// host round-trip. Gate/up read the shared x and write per-slot rows of the [n_used, out_f]
// scratch; the down variant (EPI 2) reads its slot's activation row and writes w[slot]*y to its
// slot's output row — `moe_reduce` then folds the weighted expert sum (slot-ascending, the CPU
// reference's accumulation order).
struct MoeLinParams { uint m; uint in_f; uint out_f; uint dshift; uint n_used; uint row0; uint is_down; };
#define MOE_WRAP(NAME, BODY, EPI, ROWB)                                                           \
kernel void NAME(device const float*  x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 device const uint*   tbl   [[buffer(5)]],                                       \
                 constant MoeLinParams& p   [[buffer(6)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]]) {                                      \
    uint sg = gid / 32u;                                                                          \
    uint per_out = (p.out_f + 1u) >> 1;  /* simdgroups per expert (2 weight rows each, ceil) */  \
    if (sg >= p.m * p.n_used * per_out) return;                                                   \
    uint row = sg / (p.n_used * per_out);          /* token row within this chunk */             \
    uint rem = sg % (p.n_used * per_out);                                                         \
    uint slot = rem / per_out;                                                                    \
    uint tbase = (p.row0 + row) * (2u * p.n_used);                                                \
    uint e = tbl[tbase + slot];                                                                   \
    float w = as_type<float>(tbl[tbase + p.n_used + slot]);                                       \
    ulong row_b = (ulong)(p.in_f >> 8) * ROWB;                                                    \
    device const uchar* ec = codes + (ulong)e * p.out_f * row_b;                                  \
    /* gate/up read the token's row of x [rows, ne]; down reads its (row, slot) activation */     \
    device const float* xs = (EPI == 2 || p.is_down != 0u)                                        \
        ? x + (ulong)(row * p.n_used + slot) * p.in_f                                             \
        : x + (ulong)(p.row0 + row) * p.in_f;                                                     \
    device float* ds = dst + (ulong)(row * p.n_used + slot) * p.out_f;                            \
    uint g2 = (rem % per_out) * 32u + lane;  /* body sees a per-(row, expert) grid */             \
    threadgroup float red[2];                                                                     \
    BODY<EPI, 1>(xs, ec, ds, xs, p, w, true, g2, lane, 0, red);                                   \
}
MOE_WRAP(linear_q4k_moe,     linear_q4k_body, 0, 144ul)
MOE_WRAP(linear_q4k_moe_acc, linear_q4k_body, 2, 144ul)
MOE_WRAP(linear_q6k_moe,     linear_q6k_body, 0, 210ul)
MOE_WRAP(linear_q6k_moe_acc, linear_q6k_body, 2, 210ul)
#undef MOE_WRAP

// Generic expert-batched GEMV over any native DEC16_* format: one simdgroup (32 lanes) per
// (row, slot, output row). Each expert slice starts at `e * out_f * row_b` so `bi` stays local
// to one expert. Routing weights, down biases, and down_scale fold in `moe_reduce`.
#define MOE_DEC16_KERNEL(NAME, DEC, QK, BLKB)                                                     \
kernel void NAME(device const float*  x         [[buffer(0)]],                                   \
                 device const uchar*  codes_all [[buffer(1)]],                                   \
                 device const uchar*  scm       [[buffer(2)]],                                   \
                 device const uchar*  dd        [[buffer(3)]],                                   \
                 device float*        dst       [[buffer(4)]],                                   \
                 device const uint*   tbl       [[buffer(5)]],                                   \
                 constant MoeLinParams& p       [[buffer(6)]],                                   \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]]) {                                      \
    uint sg = gid / 32u;                                                                          \
    uint total_sg = p.m * p.n_used * p.out_f;                                                     \
    if (sg >= total_sg) return;                                                                   \
    uint pair = sg / p.out_f;                                                                     \
    uint o = sg % p.out_f;                                                                        \
    uint row = pair / p.n_used;                                                                   \
    uint slot = pair % p.n_used;                                                                  \
    uint e = tbl[(p.row0 + row) * (2u * p.n_used) + slot];                                        \
    ulong row_b = (ulong)(p.in_f / (QK)) * (BLKB);                                                \
    device const uchar* codes = codes_all + (ulong)e * p.out_f * row_b;                           \
    device const float* xr = (p.is_down != 0u)                                                    \
        ? x + (ulong)pair * p.in_f                                                                \
        : x + (ulong)(p.row0 + row) * p.in_f;                                                     \
    uint nb = p.in_f >> 4;                                                                        \
    ulong row16 = (ulong)o * nb;                                                                  \
    float acc = 0.0f;                                                                             \
    for (uint b = lane; b < nb; b += 32u) {                                                       \
        ulong bi = row16 + b;                                                                     \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        device const float* xb = xr + (b << 4);                                                   \
        for (uint k = 0; k < 16u; k++) acc += xb[k] * wk[k];                                      \
    }                                                                                             \
    acc = simd_sum(acc);                                                                          \
    if (lane == 0u) dst[(ulong)pair * p.out_f + o] = acc;                                         \
}
MOE_DEC16_KERNEL(linear_q8_0_moe,   DEC16_Q8_0,   32u,  34ul)
MOE_DEC16_KERNEL(linear_q4_0_moe,   DEC16_Q4_0,   32u,  18ul)
MOE_DEC16_KERNEL(linear_q4_1_moe,   DEC16_Q4_1,   32u,  20ul)
MOE_DEC16_KERNEL(linear_q5_0_moe,   DEC16_Q5_0,   32u,  22ul)
MOE_DEC16_KERNEL(linear_q5_1_moe,   DEC16_Q5_1,   32u,  24ul)
MOE_DEC16_KERNEL(linear_q2k_moe,    DEC16_Q2K,    256u, 84ul)
MOE_DEC16_KERNEL(linear_q3k_moe,    DEC16_Q3K,    256u, 110ul)
MOE_DEC16_KERNEL(linear_q5k_moe,    DEC16_Q5K,    256u, 176ul)
MOE_DEC16_KERNEL(linear_mxfp4_moe,  DEC16_MXFP4,  32u,  17ul)
MOE_DEC16_KERNEL(linear_nvfp4_moe,  DEC16_NVFP4,  64u,  36ul)
MOE_DEC16_KERNEL(linear_iq4nl_moe,  DEC16_IQ4NL,  32u,  18ul)
MOE_DEC16_KERNEL(linear_iq4xs_moe,  DEC16_IQ4XS,  256u, 136ul)
MOE_DEC16_KERNEL(linear_iq2s_moe,   DEC16_IQ2S,   256u, 82ul)
MOE_DEC16_KERNEL(linear_iq3s_moe,   DEC16_IQ3S,   256u, 110ul)
MOE_DEC16_KERNEL(linear_q2_0_moe,   DEC16_Q2_0,   64u,  18ul)
MOE_DEC16_KERNEL(linear_pq2_0_moe,  DEC16_PQ2_0,  128u, 34ul)
MOE_DEC16_KERNEL(linear_tq2_0_moe,  DEC16_TQ2_0,  256u, 66ul)
MOE_DEC16_KERNEL(linear_q1_0_moe,   DEC16_Q1_0,   128u, 18ul)
MOE_DEC16_KERNEL(linear_pq1_0_moe,  DEC16_PQ1_0,  64u,  10ul)
MOE_DEC16_KERNEL(linear_tq1_0_moe,  DEC16_TQ1_0,  256u, 54ul)
MOE_DEC16_KERNEL(linear_ptq1_0_moe, DEC16_PTQ1_0, 128u, 28ul)
#undef MOE_DEC16_KERNEL

// Native F16/BF16 expert-batched GEMVs supporting arbitrary in_f and out_f.
kernel void linear_f16_moe(device const float*  x         [[buffer(0)]],
                           device const uchar*  codes_all [[buffer(1)]],
                           device const uchar*  scm       [[buffer(2)]],
                           device const uchar*  dd        [[buffer(3)]],
                           device float*        dst       [[buffer(4)]],
                           device const uint*   tbl       [[buffer(5)]],
                           constant MoeLinParams& p       [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.m * p.n_used * p.out_f) return;
    uint pair = sg / p.out_f;
    uint o = sg % p.out_f;
    uint row = pair / p.n_used;
    uint slot = pair % p.n_used;
    uint e = tbl[(p.row0 + row) * (2u * p.n_used) + slot];
    device const half* wo = (device const half*)codes_all + ((ulong)e * p.out_f + o) * p.in_f;
    device const float* xr = (p.is_down != 0u)
        ? x + (ulong)pair * p.in_f
        : x + (ulong)(p.row0 + row) * p.in_f;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_f; i += 32u) acc += xr[i] * (float)wo[i];
    acc = simd_sum(acc);
    if (lane == 0u) dst[(ulong)pair * p.out_f + o] = acc;
}

kernel void linear_bf16_moe(device const float*  x         [[buffer(0)]],
                            device const uchar*  codes_all [[buffer(1)]],
                            device const uchar*  scm       [[buffer(2)]],
                            device const uchar*  dd        [[buffer(3)]],
                            device float*        dst       [[buffer(4)]],
                            device const uint*   tbl       [[buffer(5)]],
                            constant MoeLinParams& p       [[buffer(6)]],
                            uint gid  [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.m * p.n_used * p.out_f) return;
    uint pair = sg / p.out_f;
    uint o = sg % p.out_f;
    uint row = pair / p.n_used;
    uint slot = pair % p.n_used;
    uint e = tbl[(p.row0 + row) * (2u * p.n_used) + slot];
    device const ushort* wo = (device const ushort*)codes_all + ((ulong)e * p.out_f + o) * p.in_f;
    device const float* xr = (p.is_down != 0u)
        ? x + (ulong)pair * p.in_f
        : x + (ulong)(p.row0 + row) * p.in_f;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_f; i += 32u) {
        acc += xr[i] * as_type<float>((uint)wo[i] << 16u);
    }
    acc = simd_sum(acc);
    if (lane == 0u) dst[(ulong)pair * p.out_f + o] = acc;
}

// ---- Expert-grouped GEMM for batched MoE prefill (the llama.cpp mul_mm_id shape). Rather than
// one GEMV per (token, slot) — no MMA, compute-bound at prefill widths — `moe_map` groups the
// chunk's (token, slot) pairs by EXPERT (one thread per expert scans the routing table, so each
// expert's list is token-ascending and deterministic), and the `*_cmm_id` kernels run the shared
// cooperative-GEMM tile over each expert's token group: grid = expert x token-tile x out-tile,
// tiles past an expert's count return before any barrier, activations stage through the same
// pre-transposed 8x8 layout with the token row resolved through the id list, and the output
// SCATTERS through threadgroup staging to each token's (row, slot) scratch row. The down variant
// folds the routing weight during the scatter. Ids are chunk-relative (`row0` rebases).
struct MoeMapParams { uint n_expert; uint n_used; uint rows; uint row0; uint cap; };
kernel void moe_map(device const uint* tbl [[buffer(0)]],
                    device uint*       ids [[buffer(1)]],
                    device uint*       tpe [[buffer(2)]],
                    constant MoeMapParams& p [[buffer(3)]],
                    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n_expert) return;
    uint n = 0;
    for (uint r = 0; r < p.rows; r++) {
        device const uint* rt = tbl + (ulong)(p.row0 + r) * (2u * p.n_used);
        for (uint u = 0; u < p.n_used; u++) {
            if (rt[u] == tid) {
                ids[tid * p.cap + n] = r * p.n_used + u;
                n++;
            }
        }
    }
    tpe[tid] = n;
}

struct MoeCmmParams { uint in_f; uint out_f; uint n_used; uint cap; uint row0; uint ntt; uint has_down_scale; };
// DIVROW: gate/up read x[row0 + t/n_used]; down (DIVROW=0) reads its (row, slot) activation row.
// WSCALE: fold the routing weight tbl[(row0 + t/n_used)*(2*n_used) + n_used + t%n_used] (and
// optional per-expert down_scale[e]) during the scatter.
#define MOE_CMM_KERNEL(NAME, DEC, QK, BLKB, DIVROW, WSCALE)                                       \
kernel void NAME(device const float*  x          [[buffer(0)]],                                   \
                 device const uchar*  codes_all  [[buffer(1)]],                                   \
                 device const uchar*  scm        [[buffer(2)]],                                   \
                 device const uchar*  dd         [[buffer(3)]],                                   \
                 device float*        dst        [[buffer(4)]],                                   \
                 device const uint*   ids        [[buffer(5)]],                                   \
                 device const uint*   tpe        [[buffer(6)]],                                   \
                 device const uint*   tbl        [[buffer(7)]],                                   \
                 device const float*  srow       [[buffer(8)]],                                   \
                 device const float*  down_scale [[buffer(9)]],                                   \
                 constant MoeCmmParams& p        [[buffer(10)]],                                  \
                 uint gid  [[thread_position_in_grid]],                                           \
                 uint lane [[thread_index_in_simdgroup]],                                         \
                 uint sgid [[simdgroup_index_in_threadgroup]]) {                                  \
    uint tgix = gid / 128u;                                                                       \
    uint nto = p.out_f / 64u;                                                                     \
    uint e = tgix / (p.ntt * nto);                                                                \
    uint rem = tgix % (p.ntt * nto);                                                              \
    uint tt0 = (rem / nto) * 32u;                                                                 \
    uint ro = (rem % nto) * 64u;                                                                  \
    uint cnt = tpe[e];                                                                            \
    if (tt0 >= cnt) return;   /* uniform per threadgroup, before any barrier */                   \
    uint nr1 = min(32u, cnt - tt0);                                                               \
    uint tid = sgid * 32u + lane;                                                                 \
                                                                                                  \
    threadgroup float shraw[2048];                                                                \
    threadgroup half* sa = (threadgroup half*)shraw;                                              \
    threadgroup half* sb = ((threadgroup half*)shraw) + 2048u;                                    \
                                                                                                  \
    uint lr0 = tid >> 1;                                                                          \
    uint il0 = tid & 1u;                                                                          \
    uint lr1 = tid >> 2;                                                                          \
    uint iyk = (tid & 3u) * 8u;                                                                   \
    uint lr1c = min(lr1, nr1 - 1u);                                                               \
    uint tident = ids[e * p.cap + tt0 + lr1c];                                                    \
    uint xrow = DIVROW ? (p.row0 + tident / p.n_used) : tident;                                   \
    float my_inv_s = f16_inv_scale_from_scale(srow[xrow]);                                        \
    /* Preserve the full-band sequence; partial final tiles skip dead 8-row matrix fragments. */ \
    uint row_base = 16u * (sgid >> 1);                                                            \
                                                                                                  \
    simdgroup_half8x8 ma[4];                                                                      \
    simdgroup_half8x8 mb[2];                                                                      \
    simdgroup_float8x8 mc[8];                                                                     \
    for (uint i = 0; i < 8u; i++) mc[i] = simdgroup_float8x8(0.0f);                               \
                                                                                                  \
    uint nb = p.in_f >> 4;                                                                        \
    ulong row_b = (ulong)(p.in_f / (QK)) * (BLKB);                                                \
    device const uchar* codes = codes_all + (ulong)e * p.out_f * row_b;                           \
    for (uint k0 = 0; k0 < p.in_f; k0 += 32u) {                                                   \
        ulong bi = (ulong)(ro + lr0) * nb + (ulong)(k0 >> 4) + il0;                               \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        device const float4* yy =                                                                 \
            (device const float4*)(x + (ulong)xrow * p.in_f + k0 + iyk);                          \
        float4 yv0 = yy[0];                                                                       \
        float4 yv1 = yy[1];                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        {                                                                                         \
            uint sy = lr0 >> 3;                                                                   \
            uint lx = lr0 & 7u;                                                                   \
            for (uint i = 0; i < 16u; i++) {                                                      \
                uint sx = 2u * il0 + (i >> 3);                                                    \
                sa[64u * (8u * sx + sy) + 8u * (i & 7u) + lx] = (half)wk[i];                      \
            }                                                                                     \
        }                                                                                         \
        {                                                                                         \
            uint ib = 4u * (tid & 3u) + (lr1 >> 3);                                               \
            uint ly = lr1 & 7u;                                                                   \
            threadgroup half4* sb4 = (threadgroup half4*)(sb + 64u * ib + 8u * ly);               \
            sb4[0] = half4(yv0 * my_inv_s);                                                       \
            sb4[1] = half4(yv1 * my_inv_s);                                                       \
        }                                                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        threadgroup const half* lsma = sa + 4u * 64u * (sgid & 1u);                               \
        threadgroup const half* lsmb = sb + 2u * 64u * (sgid >> 1);                               \
        for (uint ik = 0; ik < 4u; ik++) {                                                        \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            if (row_base + 8u < nr1) {                                                            \
                for (uint i = 0; i < 4u; i++) simdgroup_load(ma[i], lsma + 64u * i, 8);           \
                simdgroup_barrier(mem_flags::mem_none);                                           \
                for (uint i = 0; i < 2u; i++) simdgroup_load(mb[i], lsmb + 64u * i, 8);           \
                simdgroup_barrier(mem_flags::mem_none);                                           \
                for (uint i = 0; i < 8u; i++)                                                     \
                    simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);           \
            } else if (row_base < nr1) {                                                          \
                for (uint i = 0; i < 4u; i++) simdgroup_load(ma[i], lsma + 64u * i, 8);           \
                simdgroup_barrier(mem_flags::mem_none);                                           \
                simdgroup_load(mb[0], lsmb, 8);                                                   \
                simdgroup_barrier(mem_flags::mem_none);                                           \
                for (uint i = 0; i < 4u; i++)                                                     \
                    simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);                    \
            }                                                                                     \
            lsma += 8u * 64u;                                                                     \
            lsmb += 4u * 64u;                                                                     \
        }                                                                                         \
    }                                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
                                                                                                  \
    /* scatter through threadgroup staging: token rows are non-contiguous scratch rows */         \
    threadgroup float* tc = shraw + 32u * (sgid & 1u) + (16u * (sgid >> 1)) * 64u;                \
    for (uint i = 0; i < 8u; i++)                                                                 \
        simdgroup_store(mc[i], tc + 8u * (i & 3u) + 8u * 64u * (i >> 2), 64u);                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
    if (sgid == 0u) {                                                                             \
        float ds = (WSCALE && p.has_down_scale != 0u) ? down_scale[e] : 1.0f;                     \
        for (uint j = lane; j < nr1; j += 32u) {                                                  \
            uint t = ids[e * p.cap + tt0 + j];                                                    \
            uint xrow_j = DIVROW ? (p.row0 + t / p.n_used) : t;                                   \
            float w = WSCALE                                                                      \
                ? as_type<float>(tbl[(ulong)(p.row0 + t / p.n_used) * (2u * p.n_used)             \
                                     + p.n_used + t % p.n_used]) * ds                             \
                : 1.0f;                                                                           \
            float sc = w * srow[xrow_j];                                                          \
            device float* d2 = dst + (ulong)t * p.out_f + ro;                                     \
            threadgroup const float* c2 = shraw + j * 64u;                                        \
            for (uint i = 0; i < 64u; i++) d2[i] = c2[i] * sc;                                    \
        }                                                                                         \
    }                                                                                             \
}
MOE_CMM_KERNEL(linear_q4k_cmm_id,    DEC16_Q4K,  256u, 144ul, 1, 0)
MOE_CMM_KERNEL(linear_q4k_cmm_id_w,  DEC16_Q4K,  256u, 144ul, 0, 1)
MOE_CMM_KERNEL(linear_q6k_cmm_id,    DEC16_Q6K,  256u, 210ul, 1, 0)
MOE_CMM_KERNEL(linear_q6k_cmm_id_w,  DEC16_Q6K,  256u, 210ul, 0, 1)
MOE_CMM_KERNEL(linear_q8_0_cmm_id,   DEC16_Q8_0,  32u,  34ul, 1, 0)
MOE_CMM_KERNEL(linear_q8_0_cmm_id_w, DEC16_Q8_0,  32u,  34ul, 0, 1)
MOE_CMM_KERNEL(linear_q5_0_cmm_id,   DEC16_Q5_0,  32u,  22ul, 1, 0)
MOE_CMM_KERNEL(linear_q5_0_cmm_id_w, DEC16_Q5_0,  32u,  22ul, 0, 1)
MOE_CMM_KERNEL(linear_q5k_cmm_id,    DEC16_Q5K,  256u, 176ul, 1, 0)
MOE_CMM_KERNEL(linear_q5k_cmm_id_w,  DEC16_Q5K,  256u, 176ul, 0, 1)
MOE_CMM_KERNEL(linear_q4_0_cmm_id,   DEC16_Q4_0,  32u,  18ul, 1, 0)
MOE_CMM_KERNEL(linear_q4_0_cmm_id_w, DEC16_Q4_0,  32u,  18ul, 0, 1)
#undef MOE_CMM_KERNEL

// Weighted expert sum: slot-ascending order matches the CPU reference.
// flags: bit 0 = weight_before, bit 1 = has_down_b, bit 2 = has_down_scale, bit 3 = pre_weighted.
struct MoeReduceParams { uint ne; uint n_used; uint rows; uint row0; uint flags; };
kernel void moe_reduce(device const float* y          [[buffer(0)]],
                       device float*       dst        [[buffer(1)]],
                       device const uint*  tbl        [[buffer(2)]],
                       device const float* down_b     [[buffer(3)]],
                       device const float* down_scale [[buffer(4)]],
                       constant MoeReduceParams& p    [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.ne) return;
    uint row = gid / p.ne;
    uint i = gid % p.ne;
    uint tbase = (p.row0 + row) * (2u * p.n_used);
    bool weight_before = (p.flags & 1u) != 0u;
    bool has_db = (p.flags & 2u) != 0u;
    bool has_ds = (p.flags & 4u) != 0u;
    bool pre_weighted = (p.flags & 8u) != 0u;
    float s = 0.0f;
    for (uint u = 0; u < p.n_used; u++) {
        float v = y[((ulong)row * p.n_used + u) * p.ne + i];
        if (!pre_weighted) {
            uint e = tbl[tbase + u];
            if (has_db) v += down_b[(ulong)e * p.ne + i];
            if (has_ds) v *= down_scale[e];
            if (!weight_before) v *= as_type<float>(tbl[tbase + p.n_used + u]);
        }
        s += v;
    }
    dst[(ulong)(p.row0 + row) * p.ne + i] = s;
}

// Shared-expert combine: dst[r, c] = moe[r, c] + (has_gate ? sigmoid(gate[r]) : 1) * shexp[r, c].
struct MoeSharedExpertAddParams { uint n; uint total; uint has_gate; };
kernel void moe_shared_expert_add_f32(device const float* moe   [[buffer(0)]],
                                      device const float* shexp [[buffer(1)]],
                                      device const float* gate  [[buffer(2)]],
                                      device float*       dst   [[buffer(3)]],
                                      constant MoeSharedExpertAddParams& p [[buffer(4)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    float s = shexp[gid];
    if (p.has_gate != 0u) {
        uint r = gid / p.n;
        float g = 1.0f / (1.0f + exp(-gate[r]));
        s *= g;
    }
    dst[gid] = moe[gid] + s;
}

// Router probability for one expert's unbiased logit:
//   0 = Softmax:       exp(logit - maxl) / psum
//   1 = Sigmoid:       1 / (1 + exp(-logit))
//   2 = SqrtSoftplus:  sqrt(max(logit > 20 ? logit : log(1 + exp(logit)), 0))
//   3 = SoftmaxWeight: raw logit (weights apply softmax over ONLY the k selected unbiased logits)
inline float moe_prob(uint gating, float logit, float maxl, float psum) {
    if (gating == 0u) return exp(logit - maxl) / psum;
    if (gating == 1u) return 1.0f / (1.0f + exp(-logit));
    if (gating == 2u) {
        float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
        return sqrt(max(sp, 0.0f));
    }
    return logit;
}

// `hash != 0` = DeepSeek V4 hash-routed layer: the selection arrives pre-gathered in `hash_ids`
// (`ffn_gate_tid2eid` indexed by token id, llama.cpp's `selected_experts_in`), so the whole top-k
// reduction is SKIPPED rather than run and overwritten — it exists only to rank experts.
//
// `has_bias != 0` = the router's `exp_probs_b`: selection ranks `moe_prob(...) + bias[e]` while
// the weights below still come from the unbiased probabilities/logits.
//
// `n_expert_groups > 1 && n_expert_groups_used > 0` = group-limited routing (up to 64 groups):
// each group's score is the sum of its top-2 selection scores; only the top `n_expert_groups_used`
// groups participate in the final top-k selection.
inline void moe_softmax_stats(device const float* logits,
                              uint n_expert,
                              uint lane,
                              thread float& maxl,
                              thread float& psum) {
    float lmax = -INFINITY;
    for (uint e = lane; e < n_expert; e += 32u) lmax = max(lmax, logits[e]);
    maxl = simd_max(lmax);
    // psum in the reference's ascending order (exact bit-match), broadcast from lane 0
    float sum0 = 0.0f;
    if (lane == 0u) {
        for (uint e = 0u; e < n_expert; e++) sum0 += exp(logits[e] - maxl);
    }
    psum = simd_broadcast_first(sum0);
}

inline void moe_group_mask(device const float* logits,
                           device const float* bias,
                           uint n_expert,
                           uint gating,
                           uint has_bias,
                           uint ng,
                           uint ng_used_raw,
                           float maxl,
                           float psum,
                           uint lane,
                           thread uint& gm_lo,
                           thread uint& gm_hi) {
    uint n_per = n_expert / ng;
    if (lane == 0u) {
        uint ng_used = min(ng_used_raw, ng);
        float gscore[64];
        for (uint g = 0u; g < ng; g++) {
            float b0 = -INFINITY;
            float b1 = -INFINITY;
            uint base = g * n_per;
            for (uint e = base; e < base + n_per; e++) {
                float s = moe_prob(gating, logits[e], maxl, psum);
                if (has_bias != 0u) s += bias[e];
                if (s > b0) { b1 = b0; b0 = s; }
                else if (s > b1) { b1 = s; }
            }
            gscore[g] = b0 + b1;
        }
        ulong chosen = 0ul;
        for (uint k = 0u; k < ng_used; k++) {
            float best = -INFINITY;
            uint bi = ng;
            for (uint g = 0u; g < ng; g++) {
                if (((chosen >> g) & 1ul) == 0ul && (bi == ng || gscore[g] > best)) {
                    best = gscore[g];
                    bi = g;
                }
            }
            if (bi < ng) chosen |= (1ul << bi);
        }
        gm_lo = (uint)(chosen & 0xFFFFFFFFul);
        gm_hi = (uint)(chosen >> 32u);
    }
    gm_lo = simd_broadcast_first(gm_lo);
    gm_hi = simd_broadcast_first(gm_hi);
}

inline void moe_select_topk(device const float* logits,
                            device const float* bias,
                            device uint* dst_ids,
                            uint n_expert,
                            uint n_used,
                            uint gating,
                            uint has_bias,
                            bool has_groups,
                            uint n_per,
                            uint gm_lo,
                            uint gm_hi,
                            float maxl,
                            float psum,
                            uint lane) {
    // top-k selection, lane-parallel: each round every lane offers its best untaken expert
    // (ascending scan + strict > == lowest index per lane), simd_max picks the winning score
    // and simd_min the lowest tied index — exactly the reference's stable-sort order.
    uint taken = 0u;   // bitmask over this lane's stride slots j
    bool raw_logit_rank = (gating == 0u) && (has_bias == 0u) && !has_groups;
    for (uint u = 0u; u < n_used; u++) {
        float bv = -INFINITY;
        uint be = 0xFFFFFFFFu;
        uint j = 0u;
        for (uint e = lane; e < n_expert; e += 32u, j++) {
            if ((taken & (1u << j)) != 0u) continue;
            if (has_groups) {
                uint grp = e / n_per;
                uint bit = (grp < 32u) ? ((gm_lo >> grp) & 1u) : ((gm_hi >> (grp - 32u)) & 1u);
                if (bit == 0u) continue;
            }
            float s = raw_logit_rank
                ? logits[e]
                : (moe_prob(gating, logits[e], maxl, psum)
                    + ((has_bias != 0u) ? bias[e] : 0.0f));
            if (s > bv) { bv = s; be = e; }
        }
        float m = simd_max(bv);
        // No lane offers an expert when every untaken logit is NaN or -inf: clamp the
        // sentinel so a broken router reads garbage in-bounds, not past the weight bank.
        uint pick = min(simd_min(bv == m ? be : 0xFFFFFFFFu), n_expert - 1u);
        if (lane == 0u) dst_ids[u] = pick;
        if ((pick & 31u) == lane) taken |= 1u << (pick >> 5);
    }
}

struct MoeTopkParams {
    uint n_expert;
    uint n_used;
    float scale;
    uint gating;
    uint norm_w;
    uint hash;
    uint has_bias;
    uint n_expert_groups;
    uint n_expert_groups_used;
};
kernel void moe_topk(device const float* logits_all [[buffer(0)]],
                     device const uint*  hash_ids   [[buffer(1)]],
                     device const float* bias       [[buffer(2)]],
                     device uint*        tbl_all    [[buffer(3)]],
                     constant MoeTopkParams& p  [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
    // one simdgroup (32 threads) per token row; each lane owns experts e = lane + 32j
    uint row = gid / 32u;
    uint lane = gid % 32u;
    device const float* logits = logits_all + (ulong)row * p.n_expert;
    device uint* tbl = tbl_all + (ulong)row * (2u * p.n_used);
    float maxl = 0.0f;
    float psum = 1.0f;
    if (p.gating == 0u) {
        moe_softmax_stats(logits, p.n_expert, lane, maxl, psum);
    }
    bool has_groups = (p.hash == 0u) && (p.n_expert_groups > 1u)
        && (p.n_expert_groups_used > 0u) && (p.n_expert % p.n_expert_groups == 0u);
    uint n_per = has_groups ? (p.n_expert / p.n_expert_groups) : p.n_expert;
    uint gm_lo = 0xFFFFFFFFu;
    uint gm_hi = 0xFFFFFFFFu;
    if (has_groups) {
        moe_group_mask(
            logits, bias, p.n_expert, p.gating, p.has_bias,
            p.n_expert_groups, p.n_expert_groups_used, maxl, psum, lane, gm_lo, gm_hi
        );
    }
    if (p.hash != 0u) {
        // Hash-routed: the table row IS the selection. Clamped for the same reason the top-k
        // winner is — an out-of-range id would send the expert GEMV past its weight bank.
        if (lane == 0u) {
            for (uint u = 0u; u < p.n_used; u++) {
                tbl[u] = min(hash_ids[(ulong)row * p.n_used + u], p.n_expert - 1u);
            }
        }
    } else {
        moe_select_topk(
            logits, bias, tbl, p.n_expert, p.n_used, p.gating, p.has_bias,
            has_groups, n_per, gm_lo, gm_hi, maxl, psum, lane
        );
    }
    if (lane == 0u) {
        if (p.gating == 3u) {
            float max_sel = -INFINITY;
            for (uint u = 0u; u < p.n_used; u++) {
                max_sel = max(max_sel, logits[tbl[u]]);
            }
            float wsum = 0.0f;
            for (uint u = 0u; u < p.n_used; u++) {
                float w = exp(logits[tbl[u]] - max_sel);
                tbl[p.n_used + u] = as_type<uint>(w);
                wsum += w;
            }
            wsum = max(wsum, 1e-20f);
            for (uint u = 0u; u < p.n_used; u++) {
                float w = as_type<float>(tbl[p.n_used + u]);
                tbl[p.n_used + u] = as_type<uint>(w / wsum * p.scale);
            }
        } else {
            float wsum = 0.0f;
            for (uint u = 0u; u < p.n_used; u++) {
                float w = moe_prob(p.gating, logits[tbl[u]], maxl, psum);
                tbl[p.n_used + u] = as_type<uint>(w);
                wsum += w;
            }
            if (p.norm_w != 0u) {
                wsum = max(wsum, 1e-20f);
                for (uint u = 0u; u < p.n_used; u++) {
                    float w = as_type<float>(tbl[p.n_used + u]);
                    tbl[p.n_used + u] = as_type<uint>(w / wsum * p.scale);
                }
            } else {
                for (uint u = 0u; u < p.n_used; u++) {
                    float w = as_type<float>(tbl[p.n_used + u]);
                    tbl[p.n_used + u] = as_type<uint>(w * p.scale);
                }
            }
        }
    }
}

// Standalone MoE router selection (`Op::MoeRoute`): shares `moe_softmax_stats`, `moe_group_mask`,
// and `moe_select_topk` with `moe_topk`, emitting `[rows, n_used]` selected expert ids and
// optional `[rows, n_expert]` selection scores (gated prob + bias, `-inf` for dropped groups).
struct MoeRouteParams {
    uint n_expert;
    uint n_used;
    uint gating;
    uint has_bias;
    uint n_expert_groups;
    uint n_expert_groups_used;
    uint write_scores;
};
kernel void moe_route(device const float* logits_all     [[buffer(0)]],
                      device const float* bias           [[buffer(1)]],
                      device uint*        dst_ids_all    [[buffer(2)]],
                      device float*       dst_scores_all [[buffer(3)]],
                      constant MoeRouteParams& p         [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    uint row = gid / 32u;
    uint lane = gid % 32u;
    device const float* logits = logits_all + (ulong)row * p.n_expert;
    device uint* dst_ids = dst_ids_all + (ulong)row * p.n_used;
    float maxl = 0.0f;
    float psum = 1.0f;
    if (p.gating == 0u) {
        moe_softmax_stats(logits, p.n_expert, lane, maxl, psum);
    }
    bool has_groups = (p.n_expert_groups > 1u)
        && (p.n_expert_groups_used > 0u)
        && (p.n_expert % p.n_expert_groups == 0u);
    uint n_per = has_groups ? (p.n_expert / p.n_expert_groups) : p.n_expert;
    uint gm_lo = 0xFFFFFFFFu;
    uint gm_hi = 0xFFFFFFFFu;
    if (has_groups) {
        moe_group_mask(
            logits, bias, p.n_expert, p.gating, p.has_bias,
            p.n_expert_groups, p.n_expert_groups_used, maxl, psum, lane, gm_lo, gm_hi
        );
    }
    if (p.write_scores != 0u) {
        device float* dst_scores = dst_scores_all + (ulong)row * p.n_expert;
        for (uint e = lane; e < p.n_expert; e += 32u) {
            bool dropped = false;
            if (has_groups) {
                uint grp = e / n_per;
                uint bit = (grp < 32u) ? ((gm_lo >> grp) & 1u) : ((gm_hi >> (grp - 32u)) & 1u);
                dropped = (bit == 0u);
            }
            dst_scores[e] = dropped
                ? -INFINITY
                : (moe_prob(p.gating, logits[e], maxl, psum)
                    + ((p.has_bias != 0u) ? bias[e] : 0.0f));
        }
    }
    moe_select_topk(
        logits, bias, dst_ids, p.n_expert, p.n_used, p.gating, p.has_bias,
        has_groups, n_per, gm_lo, gm_hi, maxl, psum, lane
    );
}

GEMV_KERNEL(linear_quik4, DEC16_K4)
GEMV_KERNEL(linear_quik6, DEC16_K6)
GEMV_KERNEL(linear_quik8, DEC16_K8)
GEMV_KERNEL(linear_mxfp4, DEC16_MXFP4)
GEMV_KERNEL(linear_nvfp4, DEC16_NVFP4)
GEMV_KERNEL(linear_q2_0, DEC16_Q2_0)
GEMV_KERNEL(linear_pq2_0, DEC16_PQ2_0)
GEMV_KERNEL(linear_tq2_0, DEC16_TQ2_0)
GEMV_KERNEL(linear_tq1_0, DEC16_TQ1_0)
GEMV_KERNEL(linear_ptq1_0, DEC16_PTQ1_0)
GEMV_KERNEL(linear_q1_0, DEC16_Q1_0)
GEMV_KERNEL(linear_pq1_0, DEC16_PQ1_0)
GEMV_KERNEL(linear_iq4xs, DEC16_IQ4XS)
GEMV_KERNEL(linear_iq2xxs, DEC16_IQ2XXS)
GEMV_KERNEL(linear_iq3xxs, DEC16_IQ3XXS)
GEMV_KERNEL(linear_iq3s, DEC16_IQ3S)
GEMV_KERNEL(linear_iq2s, DEC16_IQ2S)
GEMV_KERNEL(linear_iq2xs, DEC16_IQ2XS)
GEMV_KERNEL(linear_iq1s, DEC16_IQ1S)
GEMV_KERNEL(linear_iq1m, DEC16_IQ1M)
GEMV_KERNEL(linear_q5k, DEC16_Q5K)
GEMV_KERNEL(linear_q2k, DEC16_Q2K)
GEMV_KERNEL(linear_q3k, DEC16_Q3K)
RT_KERNEL(linear_quik4_rt, DEC16_K4)
RT_KERNEL(linear_quik6_rt, DEC16_K6)
RT_KERNEL(linear_quik8_rt, DEC16_K8)
RT_KERNEL(linear_q4k_rt, DEC16_Q4K)
RT_KERNEL(linear_q5k_rt, DEC16_Q5K)
RT_KERNEL(linear_q6k_rt, DEC16_Q6K)
RT_KERNEL(linear_q2k_rt, DEC16_Q2K)
RT_KERNEL(linear_q3k_rt, DEC16_Q3K)
RT_KERNEL(linear_q8_0_rt, DEC16_Q8_0)
RT_KERNEL(linear_q5_0_rt, DEC16_Q5_0)
RT_KERNEL(linear_q4_0_rt, DEC16_Q4_0)
RT_KERNEL(linear_q5_1_rt, DEC16_Q5_1)
RT_KERNEL(linear_q4_1_rt, DEC16_Q4_1)
RT_KERNEL(linear_mxfp4_rt, DEC16_MXFP4)
RT_KERNEL(linear_nvfp4_rt, DEC16_NVFP4)
RT_KERNEL(linear_q2_0_rt, DEC16_Q2_0)
RT_KERNEL(linear_pq2_0_rt, DEC16_PQ2_0)
RT_KERNEL(linear_tq2_0_rt, DEC16_TQ2_0)
RT_KERNEL(linear_tq1_0_rt, DEC16_TQ1_0)
RT_KERNEL(linear_ptq1_0_rt, DEC16_PTQ1_0)
RT_KERNEL(linear_q1_0_rt, DEC16_Q1_0)
RT_KERNEL(linear_pq1_0_rt, DEC16_PQ1_0)
RT_KERNEL(linear_iq4xs_rt, DEC16_IQ4XS)
RT_KERNEL(linear_iq4nl_rt, DEC16_IQ4NL)
RT_KERNEL(linear_iq2xxs_rt, DEC16_IQ2XXS)
RT_KERNEL(linear_iq3xxs_rt, DEC16_IQ3XXS)
RT_KERNEL(linear_iq3s_rt, DEC16_IQ3S)
RT_KERNEL(linear_iq2s_rt, DEC16_IQ2S)
RT_KERNEL(linear_iq2xs_rt, DEC16_IQ2XS)
RT_KERNEL(linear_iq1s_rt, DEC16_IQ1S)
RT_KERNEL(linear_iq1m_rt, DEC16_IQ1M)
RT_KERNEL(linear_f16_rt, DEC16_F16)
RT_KERNEL(linear_bf16_rt, DEC16_BF16)
RT_KERNEL(linear_f32_rt, DEC16_F32)
// Cooperative-tile half-fragment GEMM, mul_mm-shape: one 64-output x 32-token tile per 128-thread
// threadgroup, NK=32 K-steps. What the simpler cooperative tile above lacked (each of its shapes
// measured and replaced): weights AND activations are staged into threadgroup memory as
// CONTIGUOUS 8x8 half tiles (stride-8, conflict-free simdgroup_load; the weight tile is written
// pre-transposed so no transposed loads), each thread dequantizes exactly one 16-element block
// per K-step (128 threads = the whole 64x32 weight tile), and x is cast f32->f16 inline during
// staging (no separate cast pass). Each simdgroup owns a 32-output x 16-token quadrant as 8 f32
// accumulators; a partial token tile stages through threadgroup memory and row-guards the copy,
// so every tile takes the MMA path. Requires out_f % 64 == 0 and in_f % 32 == 0; other shapes
// fall back to the per-simdgroup HGEMM.
#define CMM_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#define CMM_KERNEL_TYPED(NAME, DEC, WTYPE, WMAT, XTYPE, XVEC, XMAT, SHWORDS, SBOFF)             \
kernel void NAME(device const float*  x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 device const float*  srow  [[buffer(5)]],                                       \
                 constant QLinParams& p     [[buffer(6)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sgid [[simdgroup_index_in_threadgroup]]) {                                 \
    uint tgix = gid / 128u;                                                                       \
    uint nto = p.out_f / 64u;                                                                     \
    uint ntm = (p.m + 31u) / 32u;                                                                 \
    if (tgix >= ntm * nto) return;                                                                \
    /* for m <= 512 (ntm <= 16) vary token tiles fastest (measured faster); above that, keep  */  \
    /* weight tiles fastest because token-first was slower at m = 1024 (pp2048)               */  \
    uint to = (ntm <= 16u) ? (tgix / ntm) : (tgix % nto);                                         \
    uint tm = (ntm <= 16u) ? (tgix % ntm) : (tgix / nto);                                         \
    uint ro = to * 64u;                                                                           \
    uint rt = tm * 32u;                                                                           \
    uint tid = sgid * 32u + lane;                                                                 \
    uint nr1 = min(32u, p.m - rt);                                                                \
                                                                                                  \
    threadgroup float shraw[SHWORDS];                                                             \
    threadgroup WTYPE* sa = (threadgroup WTYPE*)shraw;                                            \
    threadgroup XTYPE* sb = (threadgroup XTYPE*)(shraw + SBOFF);                                  \
                                                                                                  \
    uint lr0 = tid >> 1;                 /* weight (output) row 0..63 */                          \
    uint il0 = tid & 1u;                 /* which 16-element half of the 32-K step */             \
    uint lr1 = tid >> 2;                 /* token row 0..31 */                                    \
    uint iyk = (tid & 3u) * 8u;          /* k offset within the 32-K step */                      \
    uint lr1c = min(lr1, nr1 - 1u);      /* clamp token loads to the matrix edge */               \
    static_assert(sizeof(XTYPE) != 2u || (SHWORDS) >= (SBOFF) + 516u,                             \
                  "shraw tail must hold 4 sg_scaled flags");                                      \
    float my_s = (sizeof(XTYPE) == 2u) ? srow[rt + lr1c] : 1.0f;                                  \
    float my_inv_s = (sizeof(XTYPE) == 2u) ? f16_inv_scale_from_scale(my_s) : 1.0f;               \
    if (sizeof(XTYPE) == 2u) {                                                                    \
        uint sg_any = simd_any(my_s != 1.0f) ? 1u : 0u;                                           \
        threadgroup uint* sg_scaled = (threadgroup uint*)(shraw + (SBOFF) + 512u);                \
        if (lane == 0u) sg_scaled[sgid] = sg_any;                                                 \
    }                                                                                             \
                                                                                                  \
    WMAT ma[4];                                                                                   \
    XMAT mb[2];                                                                                   \
    simdgroup_float8x8 mc[8];                                                                     \
    CMM_UNROLL(uint i = 0; i < 8u; i++) mc[i] = simdgroup_float8x8(0.0f);                         \
                                                                                                  \
    uint nb = p.in_f >> 4;                                                                        \
    for (uint k0 = 0; k0 < p.in_f; k0 += 32u) {                                                   \
        /* device reads + dequant FIRST, into registers — issued while the previous       */     \
        /* iteration's MMA phase (other simdgroups) is still draining; the barrier below  */     \
        /* orders only the threadgroup-memory stores (mul_mm does exactly this)           */     \
        ulong bi = (ulong)(ro + lr0) * nb + (ulong)(k0 >> 4) + il0;                               \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        device const float4* yy =                                                                 \
            (device const float4*)(x + (ulong)(rt + lr1c) * p.in_f + k0 + iyk);                   \
        float4 yv0 = yy[0];                                                                       \
        float4 yv1 = yy[1];                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        {   /* stage A: one 16-block per thread, into pre-transposed 8x8 tiles */                 \
            uint sy = lr0 >> 3;                                                                   \
            uint lx = lr0 & 7u;                                                                   \
            CMM_UNROLL(uint i = 0; i < 16u; i++) {                                                \
                uint sx = 2u * il0 + (i >> 3);                                                    \
                sa[64u * (8u * sx + sy) + 8u * (i & 7u) + lx] = (WTYPE)wk[i];                     \
            }                                                                                     \
        }                                                                                         \
        {   /* stage B: 8 activations per thread, two vectorized stores */                       \
            uint ib = 4u * (tid & 3u) + (lr1 >> 3);                                               \
            uint ly = lr1 & 7u;                                                                   \
            threadgroup XVEC* sb4 = (threadgroup XVEC*)(sb + 64u * ib + 8u * ly);                 \
            sb4[0] = XVEC(yv0 * my_inv_s);                                                        \
            sb4[1] = XVEC(yv1 * my_inv_s);                                                        \
        }                                                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        threadgroup const WTYPE* lsma = sa + 4u * 64u * (sgid & 1u);                              \
        threadgroup const XTYPE* lsmb = sb + 2u * 64u * (sgid >> 1);                              \
        CMM_UNROLL(uint ik = 0; ik < 4u; ik++) {                                                  \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 4u; i++) simdgroup_load(ma[i], lsma + 64u * i, 8);         \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 2u; i++) simdgroup_load(mb[i], lsmb + 64u * i, 8);         \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 8u; i++)                                                   \
                simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);              \
            lsma += 8u * 64u;                                                                     \
            lsmb += 4u * 64u;                                                                     \
        }                                                                                         \
    }                                                                                             \
    bool any_scaled = false;                                                                      \
    if (sizeof(XTYPE) == 2u) {                                                                    \
        if (p.in_f == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);                        \
        threadgroup uint* sg_scaled = (threadgroup uint*)(shraw + (SBOFF) + 512u);                \
        any_scaled = (sg_scaled[0] | sg_scaled[1] | sg_scaled[2] | sg_scaled[3]) != 0u;           \
    }                                                                                             \
    if (rt + 32u <= p.m && !any_scaled) {                                                         \
        device float* C = dst + (ro + 32u * (sgid & 1u)) +                                        \
                          (ulong)(rt + 16u * (sgid >> 1)) * p.out_f;                              \
        CMM_UNROLL(uint i = 0; i < 8u; i++)                                                       \
            simdgroup_store(mc[i], C + 8u * (i & 3u) + 8u * p.out_f * (i >> 2), p.out_f);         \
    } else {                                                                                      \
        /* partial or row-scaled token tile: stage through threadgroup memory, row-guard copy */  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        threadgroup float* tc = shraw + 32u * (sgid & 1u) + (16u * (sgid >> 1)) * 64u;            \
        CMM_UNROLL(uint i = 0; i < 8u; i++)                                                       \
            simdgroup_store(mc[i], tc + 8u * (i & 3u) + 8u * 64u * (i >> 2), 64u);                \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        if (sgid == 0u) {                                                                         \
            for (uint j = lane; j < nr1; j += 32u) {                                              \
                float rs = (sizeof(XTYPE) == 2u) ? srow[rt + j] : 1.0f;                           \
                device float* d2 = dst + ro + (ulong)(rt + j) * p.out_f;                          \
                threadgroup const float* c2 = shraw + j * 64u;                                    \
                for (uint i = 0; i < 64u; i++) d2[i] = c2[i] * rs;                                \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
}

#define CMM_KERNEL(NAME, DEC)                                                                     \
    CMM_KERNEL_TYPED(NAME, DEC, half, simdgroup_half8x8, half, half4, simdgroup_half8x8, 2048, 1024)
#define CMM_F16_KERNEL(NAME, DEC)                                                                 \
    CMM_KERNEL_TYPED(NAME, DEC, half, simdgroup_half8x8, float, float4, simdgroup_float8x8, 2048, 1024)
#define CMM_BF16_KERNEL(NAME, DEC)                                                                \
    CMM_KERNEL_TYPED(NAME, DEC, bfloat, simdgroup_bfloat8x8, float, float4, simdgroup_float8x8, 2048, 1024)
#define CMM_F32_KERNEL(NAME, DEC)                                                                 \
    CMM_KERNEL_TYPED(NAME, DEC, float, simdgroup_float8x8, float, float4, simdgroup_float8x8, 3072, 2048)

// Split-K cooperative GEMM for SMALL-m deep-k shapes (a chat turn's short suffix prefill,
// speculative verify's k+1 rows): at m <= 64 the plain tile launches few
// threadgroups, each serializing the whole k loop — grid underfill on exactly the shapes
// where the weight stream dominates. ksplit threadgroups share each (token, output) tile,
// each covering a kchunk-slice of k and writing an f32 partial plane [ksplit, m, out_f];
// `cmm_ks_reduce` folds the planes in fixed (ascending) order — deterministic.
struct QLinKsParams { uint m; uint in_f; uint out_f; uint dshift; uint ksplit; uint kchunk; };
#define CMMKS_KERNEL_TYPED(NAME, DEC, WTYPE, WMAT, XTYPE, XVEC, XMAT, SHWORDS, SBOFF)            \
kernel void NAME(device const float*  x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 device const float*  srow  [[buffer(5)]],                                       \
                 constant QLinKsParams& p   [[buffer(6)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sgid [[simdgroup_index_in_threadgroup]]) {                                 \
    uint tgix = gid / 128u;                                                                       \
    uint nto = p.out_f / 64u;                                                                     \
    uint ntm = (p.m + 31u) / 32u;                                                                 \
    uint sidx = tgix / (ntm * nto);                                                               \
    if (sidx >= p.ksplit) return;                                                                 \
    tgix %= ntm * nto;                                                                            \
    device float* dstp = dst + (ulong)sidx * p.m * p.out_f;                                       \
    /* for m <= 512 (ntm <= 16) vary token tiles fastest (measured faster); above that, keep  */  \
    /* weight tiles fastest because token-first was slower at m = 1024 (pp2048)               */  \
    uint to = (ntm <= 16u) ? (tgix / ntm) : (tgix % nto);                                         \
    uint tm = (ntm <= 16u) ? (tgix % ntm) : (tgix / nto);                                         \
    uint ro = to * 64u;                                                                           \
    uint rt = tm * 32u;                                                                           \
    uint tid = sgid * 32u + lane;                                                                 \
    uint nr1 = min(32u, p.m - rt);                                                                \
                                                                                                  \
    threadgroup float shraw[SHWORDS];                                                             \
    threadgroup WTYPE* sa = (threadgroup WTYPE*)shraw;                                            \
    threadgroup XTYPE* sb = (threadgroup XTYPE*)(shraw + SBOFF);                                  \
                                                                                                  \
    uint lr0 = tid >> 1;                 /* weight (output) row 0..63 */                          \
    uint il0 = tid & 1u;                 /* which 16-element half of the 32-K step */             \
    uint lr1 = tid >> 2;                 /* token row 0..31 */                                    \
    uint iyk = (tid & 3u) * 8u;          /* k offset within the 32-K step */                      \
    uint lr1c = min(lr1, nr1 - 1u);      /* clamp token loads to the matrix edge */               \
    float my_inv_s = (sizeof(XTYPE) == 2u) ? f16_inv_scale_from_scale(srow[rt + lr1c]) : 1.0f;    \
                                                                                                  \
    WMAT ma[4];                                                                                   \
    XMAT mb[2];                                                                                   \
    simdgroup_float8x8 mc[8];                                                                     \
    CMM_UNROLL(uint i = 0; i < 8u; i++) mc[i] = simdgroup_float8x8(0.0f);                         \
                                                                                                  \
    uint nb = p.in_f >> 4;                                                                        \
    uint k_lo = sidx * p.kchunk;                                                                  \
    uint k_hi = min(k_lo + p.kchunk, p.in_f);                                                     \
    for (uint k0 = k_lo; k0 < k_hi; k0 += 32u) {                                                  \
        /* device reads + dequant FIRST, into registers — issued while the previous       */     \
        /* iteration's MMA phase (other simdgroups) is still draining; the barrier below  */     \
        /* orders only the threadgroup-memory stores (mul_mm does exactly this)           */     \
        ulong bi = (ulong)(ro + lr0) * nb + (ulong)(k0 >> 4) + il0;                               \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        device const float4* yy =                                                                 \
            (device const float4*)(x + (ulong)(rt + lr1c) * p.in_f + k0 + iyk);                   \
        float4 yv0 = yy[0];                                                                       \
        float4 yv1 = yy[1];                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        {   /* stage A: one 16-block per thread, into pre-transposed 8x8 tiles */                 \
            uint sy = lr0 >> 3;                                                                   \
            uint lx = lr0 & 7u;                                                                   \
            CMM_UNROLL(uint i = 0; i < 16u; i++) {                                                \
                uint sx = 2u * il0 + (i >> 3);                                                    \
                sa[64u * (8u * sx + sy) + 8u * (i & 7u) + lx] = (WTYPE)wk[i];                     \
            }                                                                                     \
        }                                                                                         \
        {   /* stage B: 8 activations per thread, two vectorized stores */                        \
            uint ib = 4u * (tid & 3u) + (lr1 >> 3);                                               \
            uint ly = lr1 & 7u;                                                                   \
            threadgroup XVEC* sb4 = (threadgroup XVEC*)(sb + 64u * ib + 8u * ly);                 \
            sb4[0] = XVEC(yv0 * my_inv_s);                                                        \
            sb4[1] = XVEC(yv1 * my_inv_s);                                                        \
        }                                                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        threadgroup const WTYPE* lsma = sa + 4u * 64u * (sgid & 1u);                              \
        threadgroup const XTYPE* lsmb = sb + 2u * 64u * (sgid >> 1);                              \
        CMM_UNROLL(uint ik = 0; ik < 4u; ik++) {                                                  \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 4u; i++) simdgroup_load(ma[i], lsma + 64u * i, 8);         \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 2u; i++) simdgroup_load(mb[i], lsmb + 64u * i, 8);         \
            simdgroup_barrier(mem_flags::mem_none);                                               \
            CMM_UNROLL(uint i = 0; i < 8u; i++)                                                   \
                simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);              \
            lsma += 8u * 64u;                                                                     \
            lsmb += 4u * 64u;                                                                     \
        }                                                                                         \
    }                                                                                             \
    if (rt + 32u <= p.m) {                                                                        \
        device float* C = dstp + (ro + 32u * (sgid & 1u)) +                                       \
                          (ulong)(rt + 16u * (sgid >> 1)) * p.out_f;                              \
        CMM_UNROLL(uint i = 0; i < 8u; i++)                                                       \
            simdgroup_store(mc[i], C + 8u * (i & 3u) + 8u * p.out_f * (i >> 2), p.out_f);         \
    } else {                                                                                      \
        /* partial token tile: stage through threadgroup memory, row-guard the copy-out */        \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        threadgroup float* tc = shraw + 32u * (sgid & 1u) + (16u * (sgid >> 1)) * 64u;            \
        CMM_UNROLL(uint i = 0; i < 8u; i++)                                                       \
            simdgroup_store(mc[i], tc + 8u * (i & 3u) + 8u * 64u * (i >> 2), 64u);                \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        if (sgid == 0u) {                                                                         \
            for (uint j = lane; j < nr1; j += 32u) {                                              \
                device float* d2 = dstp + ro + (ulong)(rt + j) * p.out_f;                         \
                threadgroup const float* c2 = shraw + j * 64u;                                    \
                for (uint i = 0; i < 64u; i++) d2[i] = c2[i];                                     \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
}

#define CMMKS_KERNEL(NAME, DEC)                                                                   \
    CMMKS_KERNEL_TYPED(NAME, DEC, half, simdgroup_half8x8, half, half4, simdgroup_half8x8, 2048, 1024)
#define CMMKS_F16_KERNEL(NAME, DEC)                                                               \
    CMMKS_KERNEL_TYPED(NAME, DEC, half, simdgroup_half8x8, float, float4, simdgroup_float8x8, 2048, 1024)


struct KsReduceParams { uint n; uint ksplit; uint out_f; };
kernel void cmm_ks_reduce(device const float* parts [[buffer(0)]],
                          device float*       dst   [[buffer(1)]],
                          device const float* srow  [[buffer(2)]],
                          constant KsReduceParams& p [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    float s = 0.0f;
    for (uint i = 0; i < p.ksplit; i++) s += parts[(ulong)i * p.n + gid];
    dst[gid] = s * srow[gid / p.out_f];
}

struct KsReduceUnscaledParams { uint n; uint ksplit; };
kernel void cmm_ks_reduce_unscaled(device const float* parts [[buffer(0)]],
                                   device float*       dst   [[buffer(1)]],
                                   constant KsReduceUnscaledParams& p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    float s = 0.0f;
    for (uint i = 0; i < p.ksplit; i++) s += parts[(ulong)i * p.n + gid];
    dst[gid] = s;
}

CMMKS_KERNEL(linear_quik4_cmm_ks, DEC16_K4)
CMMKS_KERNEL(linear_quik6_cmm_ks, DEC16_K6)
CMMKS_KERNEL(linear_quik8_cmm_ks, DEC16_K8)
CMMKS_KERNEL(linear_q4k_cmm_ks, DEC16_Q4K)
CMMKS_KERNEL(linear_q5k_cmm_ks, DEC16_Q5K)
CMMKS_KERNEL(linear_q6k_cmm_ks, DEC16_Q6K)
CMMKS_KERNEL(linear_q2k_cmm_ks, DEC16_Q2K)
CMMKS_KERNEL(linear_q3k_cmm_ks, DEC16_Q3K)
CMMKS_KERNEL(linear_q8_0_cmm_ks, DEC16_Q8_0)
CMMKS_KERNEL(linear_q5_0_cmm_ks, DEC16_Q5_0)
CMMKS_KERNEL(linear_q4_0_cmm_ks, DEC16_Q4_0)
CMMKS_KERNEL(linear_q5_1_cmm_ks, DEC16_Q5_1)
CMMKS_KERNEL(linear_q4_1_cmm_ks, DEC16_Q4_1)
CMMKS_KERNEL(linear_mxfp4_cmm_ks, DEC16_MXFP4)
CMMKS_KERNEL(linear_nvfp4_cmm_ks, DEC16_NVFP4)
CMMKS_KERNEL(linear_q2_0_cmm_ks, DEC16_Q2_0)
CMMKS_KERNEL(linear_pq2_0_cmm_ks, DEC16_PQ2_0)
CMMKS_KERNEL(linear_tq2_0_cmm_ks, DEC16_TQ2_0)
CMMKS_KERNEL(linear_tq1_0_cmm_ks, DEC16_TQ1_0)
CMMKS_KERNEL(linear_ptq1_0_cmm_ks, DEC16_PTQ1_0)
CMMKS_KERNEL(linear_q1_0_cmm_ks, DEC16_Q1_0)
CMMKS_KERNEL(linear_pq1_0_cmm_ks, DEC16_PQ1_0)
CMMKS_KERNEL(linear_iq4xs_cmm_ks, DEC16_IQ4XS)
CMMKS_KERNEL(linear_iq4nl_cmm_ks, DEC16_IQ4NL)
CMMKS_KERNEL(linear_iq2xxs_cmm_ks, DEC16_IQ2XXS)
CMMKS_KERNEL(linear_iq3xxs_cmm_ks, DEC16_IQ3XXS)
CMMKS_KERNEL(linear_iq3s_cmm_ks, DEC16_IQ3S)
CMMKS_KERNEL(linear_iq2s_cmm_ks, DEC16_IQ2S)
CMMKS_KERNEL(linear_iq2xs_cmm_ks, DEC16_IQ2XS)
CMMKS_KERNEL(linear_iq1s_cmm_ks, DEC16_IQ1S)
CMMKS_KERNEL(linear_iq1m_cmm_ks, DEC16_IQ1M)
CMMKS_F16_KERNEL(linear_f16_cmm_ks, DEC16_F16)

CMM_KERNEL(linear_quik4_cmm, DEC16_K4)
CMM_KERNEL(linear_quik6_cmm, DEC16_K6)
CMM_KERNEL(linear_quik8_cmm, DEC16_K8)
CMM_KERNEL(linear_q4k_cmm, DEC16_Q4K_WIDE)
CMM_KERNEL(linear_q5k_cmm, DEC16_Q5K_WIDE)
CMM_KERNEL(linear_q8_0_cmm, DEC16_Q8_0)
CMM_KERNEL(linear_q5_0_cmm, DEC16_Q5_0)
CMM_KERNEL(linear_q4_0_cmm, DEC16_Q4_0)
CMM_KERNEL(linear_q5_1_cmm, DEC16_Q5_1)
CMM_KERNEL(linear_q4_1_cmm, DEC16_Q4_1)
CMM_KERNEL(linear_mxfp4_cmm, DEC16_MXFP4)
CMM_KERNEL(linear_nvfp4_cmm, DEC16_NVFP4)
CMM_KERNEL(linear_q2_0_cmm, DEC16_Q2_0)
CMM_KERNEL(linear_pq2_0_cmm, DEC16_PQ2_0)
CMM_KERNEL(linear_tq2_0_cmm, DEC16_TQ2_0)
CMM_KERNEL(linear_tq1_0_cmm, DEC16_TQ1_0)
CMM_KERNEL(linear_ptq1_0_cmm, DEC16_PTQ1_0)
CMM_KERNEL(linear_q1_0_cmm, DEC16_Q1_0)
CMM_KERNEL(linear_pq1_0_cmm, DEC16_PQ1_0)
CMM_KERNEL(linear_iq4xs_cmm, DEC16_IQ4XS)
CMM_KERNEL(linear_iq4nl_cmm, DEC16_IQ4NL)
CMM_KERNEL(linear_iq2xxs_cmm, DEC16_IQ2XXS)
CMM_KERNEL(linear_iq3xxs_cmm, DEC16_IQ3XXS)
CMM_KERNEL(linear_iq3s_cmm, DEC16_IQ3S)
CMM_KERNEL(linear_iq2s_cmm, DEC16_IQ2S)
CMM_KERNEL(linear_iq2xs_cmm, DEC16_IQ2XS)
CMM_KERNEL(linear_iq1s_cmm, DEC16_IQ1S)
CMM_KERNEL(linear_iq1m_cmm, DEC16_IQ1M)
CMM_KERNEL(linear_q6k_cmm, DEC16_Q6K)
CMM_KERNEL(linear_q2k_cmm, DEC16_Q2K)
CMM_KERNEL(linear_q3k_cmm, DEC16_Q3K)
CMM_F16_KERNEL(linear_f16_cmm, DEC16_F16)
CMM_BF16_KERNEL(linear_bf16_cmm, DEC16_BF16)
CMM_F32_KERNEL(linear_f32_cmm, DEC16_F32)

HGEMM_KERNEL(linear_quik4_hmm, DEC16_K4)
HGEMM_KERNEL(linear_quik6_hmm, DEC16_K6)
HGEMM_KERNEL(linear_quik8_hmm, DEC16_K8)
HGEMM_KERNEL(linear_q4k_hmm, DEC16_Q4K)
HGEMM_KERNEL(linear_q5k_hmm, DEC16_Q5K)
HGEMM_KERNEL(linear_q6k_hmm, DEC16_Q6K)
HGEMM_KERNEL(linear_q2k_hmm, DEC16_Q2K)
HGEMM_KERNEL(linear_q3k_hmm, DEC16_Q3K)
HGEMM_KERNEL(linear_q8_0_hmm, DEC16_Q8_0)
HGEMM_KERNEL(linear_q5_0_hmm, DEC16_Q5_0)
HGEMM_KERNEL(linear_q4_0_hmm, DEC16_Q4_0)
HGEMM_KERNEL(linear_q5_1_hmm, DEC16_Q5_1)
HGEMM_KERNEL(linear_q4_1_hmm, DEC16_Q4_1)
HGEMM_KERNEL(linear_mxfp4_hmm, DEC16_MXFP4)
HGEMM_KERNEL(linear_nvfp4_hmm, DEC16_NVFP4)
HGEMM_KERNEL(linear_q2_0_hmm, DEC16_Q2_0)
HGEMM_KERNEL(linear_pq2_0_hmm, DEC16_PQ2_0)
HGEMM_KERNEL(linear_tq2_0_hmm, DEC16_TQ2_0)
HGEMM_KERNEL(linear_tq1_0_hmm, DEC16_TQ1_0)
HGEMM_KERNEL(linear_ptq1_0_hmm, DEC16_PTQ1_0)
HGEMM_KERNEL(linear_q1_0_hmm, DEC16_Q1_0)
HGEMM_KERNEL(linear_pq1_0_hmm, DEC16_PQ1_0)
HGEMM_KERNEL(linear_iq4xs_hmm, DEC16_IQ4XS)
HGEMM_KERNEL(linear_iq4nl_hmm, DEC16_IQ4NL)
HGEMM_KERNEL(linear_iq2xxs_hmm, DEC16_IQ2XXS)
HGEMM_KERNEL(linear_iq3xxs_hmm, DEC16_IQ3XXS)
HGEMM_KERNEL(linear_iq3s_hmm, DEC16_IQ3S)
HGEMM_KERNEL(linear_iq2s_hmm, DEC16_IQ2S)
HGEMM_KERNEL(linear_iq2xs_hmm, DEC16_IQ2XS)
HGEMM_KERNEL(linear_iq1s_hmm, DEC16_IQ1S)
HGEMM_KERNEL(linear_iq1m_hmm, DEC16_IQ1M)

// Register-tiled small-M matrix multiply (m = 4..16) on 8x8 f32 simdgroup matrices.
// Each threadgroup covers 16 output rows (NT=2) x (8*RT) token rows with NSG=4 simdgroups
// splitting K in 64-element chunks; weights are decoded once in registers and dotted
// across all 8*RT tokens with no threadgroup staging inside the K-loop and one reduction.
// First use of `simdgroup_float8x8::thread_elements()` in this repo: Apple's MSL spec does
// not formally document its lane-to-(row, col) layout, so another GPU family with a different
// layout would silently miscompute; guarded by `smm::linear_smm_matches_dequant_reference`.
#define SMM_KERNEL(NAME, DEC, RT)                                                                 \
kernel void NAME(device const float*  x     [[buffer(0)]],                                        \
                 device const uchar*  codes [[buffer(1)]],                                        \
                 device const uchar*  scm   [[buffer(2)]],                                        \
                 device const uchar*  dd    [[buffer(3)]],                                        \
                 device float*        dst   [[buffer(4)]],                                        \
                 constant QLinParams& p     [[buffer(5)]],                                        \
                 uint tgpig [[threadgroup_position_in_grid]],                                     \
                 uint lane  [[thread_index_in_simdgroup]],                                        \
                 uint sgid  [[simdgroup_index_in_threadgroup]]) {                                 \
    uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);                                            \
    uint fn = ((lane >> 2) & 2u) * 2u + (lane & 1u) * 2u;                                         \
    uint ro = tgpig * 16u;                                                                        \
    if (ro >= p.out_f) return;                                                                    \
    uint r0[2];                                                                                   \
    r0[0] = min(ro + fm, p.out_f - 1u);                                                           \
    r0[1] = min(ro + 8u + fm, p.out_f - 1u);                                                      \
    device const float4* y[RT][2];                                                                \
    uint xk_off = 4u * (fm >> 1) + 2u * (fm & 1u);                                                \
    CMM_UNROLL(uint rt = 0; rt < (RT); rt++) {                                                    \
        CMM_UNROLL(uint e = 0; e < 2u; e++) {                                                     \
            uint tok = min(8u * rt + fn + e, p.m - 1u);                                           \
            y[rt][e] = (device const float4*)(x + (ulong)tok * p.in_f) + xk_off;                  \
        }                                                                                         \
    }                                                                                             \
    simdgroup_float8x8 mc[RT][2];                                                                 \
    CMM_UNROLL(uint rt = 0; rt < (RT); rt++) {                                                    \
        mc[rt][0] = simdgroup_float8x8(0.0f);                                                     \
        mc[rt][1] = simdgroup_float8x8(0.0f);                                                     \
    }                                                                                             \
    uint nb16 = p.in_f >> 4;                                                                      \
    uint nch = p.in_f >> 6;                                                                       \
    uint blk_k = fn >> 1;                                                                         \
    for (uint g = sgid; g < nch; g += 4u) {                                                       \
        simdgroup_float8x8 mb[RT][8];                                                             \
        CMM_UNROLL(uint rt = 0; rt < (RT); rt++) {                                                \
            float4 a0 = y[rt][0][16u * g + 0u];                                                   \
            float4 a1 = y[rt][0][16u * g + 1u];                                                   \
            float4 b0 = y[rt][1][16u * g + 0u];                                                   \
            float4 b1 = y[rt][1][16u * g + 1u];                                                   \
            CMM_UNROLL(uint s = 0; s < 4u; s++) {                                                 \
                mb[rt][s     ].thread_elements()[0] = a0[s];                                      \
                mb[rt][s     ].thread_elements()[1] = b0[s];                                      \
                mb[rt][s + 4u].thread_elements()[0] = a1[s];                                      \
                mb[rt][s + 4u].thread_elements()[1] = b1[s];                                      \
            }                                                                                     \
        }                                                                                         \
        uint ci = 4u * g + blk_k;                                                                 \
        CMM_UNROLL(uint t = 0; t < 2u; t++) {                                                     \
            ulong bi = (ulong)r0[t] * nb16 + (ulong)ci;                                           \
            float wk[16];                                                                         \
            DEC(wk)                                                                               \
            CMM_UNROLL(uint s = 0; s < 8u; s++) {                                                 \
                simdgroup_float8x8 ma;                                                            \
                ma.thread_elements()[0] = wk[s];                                                  \
                ma.thread_elements()[1] = wk[8u + s];                                             \
                CMM_UNROLL(uint rt = 0; rt < (RT); rt++) {                                        \
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);           \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
    threadgroup float red[4u * (RT) * 2u * 64u];                                                  \
    CMM_UNROLL(uint rt = 0; rt < (RT); rt++) {                                                    \
        CMM_UNROLL(uint t = 0; t < 2u; t++) {                                                     \
            red[((sgid * (RT) + rt) * 2u + t) * 64u + 2u * lane + 0u] =                           \
                mc[rt][t].thread_elements()[0];                                                   \
            red[((sgid * (RT) + rt) * 2u + t) * 64u + 2u * lane + 1u] =                           \
                mc[rt][t].thread_elements()[1];                                                   \
        }                                                                                         \
    }                                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
    const uint total = (RT) * 2u * 64u;                                                           \
    for (uint idx = sgid * 32u + lane; idx < total; idx += 128u) {                                \
        float sum = red[idx] + red[total + idx] + red[2u * total + idx] + red[3u * total + idx];  \
        uint rt = idx / 128u;                                                                     \
        uint t  = (idx / 64u) & 1u;                                                               \
        uint l  = (idx & 63u) >> 1;                                                               \
        uint e  = idx & 1u;                                                                       \
        uint lfm = ((l >> 2) & 4u) + ((l >> 1) & 3u);                                             \
        uint lfn = ((l >> 2) & 2u) * 2u + (l & 1u) * 2u;                                          \
        uint row = ro + 8u * t + lfm;                                                             \
        uint tok = 8u * rt + lfn + e;                                                             \
        if (row < p.out_f && tok < p.m) {                                                         \
            dst[(ulong)tok * p.out_f + row] = sum;                                                \
        }                                                                                         \
    }                                                                                             \
}

SMM_KERNEL(linear_quik4_smm_rt1, DEC16_K4, 1)
SMM_KERNEL(linear_quik4_smm_rt2, DEC16_K4, 2)
SMM_KERNEL(linear_quik6_smm_rt1, DEC16_K6, 1)
SMM_KERNEL(linear_quik6_smm_rt2, DEC16_K6, 2)
SMM_KERNEL(linear_quik8_smm_rt1, DEC16_K8, 1)
SMM_KERNEL(linear_quik8_smm_rt2, DEC16_K8, 2)
SMM_KERNEL(linear_q4k_smm_rt1, DEC16_Q4K, 1)
SMM_KERNEL(linear_q4k_smm_rt2, DEC16_Q4K, 2)
SMM_KERNEL(linear_q5k_smm_rt1, DEC16_Q5K, 1)
SMM_KERNEL(linear_q5k_smm_rt2, DEC16_Q5K, 2)
SMM_KERNEL(linear_q6k_smm_rt1, DEC16_Q6K, 1)
SMM_KERNEL(linear_q6k_smm_rt2, DEC16_Q6K, 2)
SMM_KERNEL(linear_q2k_smm_rt1, DEC16_Q2K, 1)
SMM_KERNEL(linear_q2k_smm_rt2, DEC16_Q2K, 2)
SMM_KERNEL(linear_q3k_smm_rt1, DEC16_Q3K, 1)
SMM_KERNEL(linear_q3k_smm_rt2, DEC16_Q3K, 2)
SMM_KERNEL(linear_q8_0_smm_rt1, DEC16_Q8_0, 1)
SMM_KERNEL(linear_q8_0_smm_rt2, DEC16_Q8_0, 2)
SMM_KERNEL(linear_q5_0_smm_rt1, DEC16_Q5_0, 1)
SMM_KERNEL(linear_q5_0_smm_rt2, DEC16_Q5_0, 2)
SMM_KERNEL(linear_q4_0_smm_rt1, DEC16_Q4_0, 1)
SMM_KERNEL(linear_q4_0_smm_rt2, DEC16_Q4_0, 2)
SMM_KERNEL(linear_q5_1_smm_rt1, DEC16_Q5_1, 1)
SMM_KERNEL(linear_q5_1_smm_rt2, DEC16_Q5_1, 2)
SMM_KERNEL(linear_q4_1_smm_rt1, DEC16_Q4_1, 1)
SMM_KERNEL(linear_q4_1_smm_rt2, DEC16_Q4_1, 2)
SMM_KERNEL(linear_mxfp4_smm_rt1, DEC16_MXFP4, 1)
SMM_KERNEL(linear_mxfp4_smm_rt2, DEC16_MXFP4, 2)
SMM_KERNEL(linear_nvfp4_smm_rt1, DEC16_NVFP4, 1)
SMM_KERNEL(linear_nvfp4_smm_rt2, DEC16_NVFP4, 2)
SMM_KERNEL(linear_q2_0_smm_rt1, DEC16_Q2_0, 1)
SMM_KERNEL(linear_q2_0_smm_rt2, DEC16_Q2_0, 2)
SMM_KERNEL(linear_pq2_0_smm_rt1, DEC16_PQ2_0, 1)
SMM_KERNEL(linear_pq2_0_smm_rt2, DEC16_PQ2_0, 2)
SMM_KERNEL(linear_tq2_0_smm_rt1, DEC16_TQ2_0, 1)
SMM_KERNEL(linear_tq2_0_smm_rt2, DEC16_TQ2_0, 2)
SMM_KERNEL(linear_tq1_0_smm_rt1, DEC16_TQ1_0, 1)
SMM_KERNEL(linear_tq1_0_smm_rt2, DEC16_TQ1_0, 2)
SMM_KERNEL(linear_ptq1_0_smm_rt1, DEC16_PTQ1_0, 1)
SMM_KERNEL(linear_ptq1_0_smm_rt2, DEC16_PTQ1_0, 2)
SMM_KERNEL(linear_q1_0_smm_rt1, DEC16_Q1_0, 1)
SMM_KERNEL(linear_q1_0_smm_rt2, DEC16_Q1_0, 2)
SMM_KERNEL(linear_pq1_0_smm_rt1, DEC16_PQ1_0, 1)
SMM_KERNEL(linear_pq1_0_smm_rt2, DEC16_PQ1_0, 2)
SMM_KERNEL(linear_iq4xs_smm_rt1, DEC16_IQ4XS, 1)
SMM_KERNEL(linear_iq4xs_smm_rt2, DEC16_IQ4XS, 2)
SMM_KERNEL(linear_iq4nl_smm_rt1, DEC16_IQ4NL, 1)
SMM_KERNEL(linear_iq4nl_smm_rt2, DEC16_IQ4NL, 2)
SMM_KERNEL(linear_iq2xxs_smm_rt1, DEC16_IQ2XXS, 1)
SMM_KERNEL(linear_iq2xxs_smm_rt2, DEC16_IQ2XXS, 2)
SMM_KERNEL(linear_iq3xxs_smm_rt1, DEC16_IQ3XXS, 1)
SMM_KERNEL(linear_iq3xxs_smm_rt2, DEC16_IQ3XXS, 2)
SMM_KERNEL(linear_iq3s_smm_rt1, DEC16_IQ3S, 1)
SMM_KERNEL(linear_iq3s_smm_rt2, DEC16_IQ3S, 2)
SMM_KERNEL(linear_iq2s_smm_rt1, DEC16_IQ2S, 1)
SMM_KERNEL(linear_iq2s_smm_rt2, DEC16_IQ2S, 2)
SMM_KERNEL(linear_iq2xs_smm_rt1, DEC16_IQ2XS, 1)
SMM_KERNEL(linear_iq2xs_smm_rt2, DEC16_IQ2XS, 2)
SMM_KERNEL(linear_iq1s_smm_rt1, DEC16_IQ1S, 1)
SMM_KERNEL(linear_iq1s_smm_rt2, DEC16_IQ1S, 2)
SMM_KERNEL(linear_iq1m_smm_rt1, DEC16_IQ1M, 1)
SMM_KERNEL(linear_iq1m_smm_rt2, DEC16_IQ1M, 2)
#undef SMM_KERNEL
