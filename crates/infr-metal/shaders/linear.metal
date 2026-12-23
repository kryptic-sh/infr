
// ---- Linear: dst[m, out_f] = x[m, in_f] · Wᵀ, W row-major [out_f, in_f], pre-dequantized to f32.
// One SIMD group (32 lanes) per output element: lanes stride the weight row contiguously — so
// consecutive lanes read consecutive weights (coalesced, full memory bandwidth, vs the strided
// one-thread-per-output naive matvec) — then `simd_sum` reduces. The lane-interleaved partial sums
// change the f32 summation order (still within parity tolerance; Linear was never bit-identical).
struct LinearParams { uint m; uint in_f; uint out_f; };
kernel void linear_f32(device const float* x   [[buffer(0)]],
                       device const float* w   [[buffer(1)]],
                       device float*       dst [[buffer(2)]],
                       constant LinearParams& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;                       // one simdgroup per (row, output) pair
    if (sg >= p.m * p.out_f) return;
    uint r = sg / p.out_f;
    uint o = sg % p.out_f;
    device const float* xr = x + (ulong)r * p.in_f;
    device const float* wo = w + (ulong)o * p.in_f;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_f; i += 32u) acc += xr[i] * wo[i];
    acc = simd_sum(acc);
    if (lane == 0u) dst[sg] = acc;
}

// Native f16-weight twin of linear_f32. Activations and accumulation stay f32; only the bound
// weight stream is half-width, matching the GGUF value exactly without a host f16->f32 cache.
kernel void linear_f16(device const float* x   [[buffer(0)]],
                       device const half*  w   [[buffer(1)]],
                       device float*       dst [[buffer(2)]],
                       constant LinearParams& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.m * p.out_f) return;
    uint r = sg / p.out_f;
    uint o = sg % p.out_f;
    device const float* xr = x + (ulong)r * p.in_f;
    device const half* wo = w + (ulong)o * p.in_f;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_f; i += 32u) acc += xr[i] * (float)wo[i];
    acc = simd_sum(acc);
    if (lane == 0u) dst[sg] = acc;
}

// Native bf16-weight GEMV without requiring Metal bfloat support: GGUF BF16 stores the top 16
// bits of each f32, so widening is the exact integer shift used by the CPU and gather kernels.
kernel void linear_bf16(device const float*  x   [[buffer(0)]],
                        device const ushort* w   [[buffer(1)]],
                        device float*        dst [[buffer(2)]],
                        constant LinearParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.m * p.out_f) return;
    uint r = sg / p.out_f;
    uint o = sg % p.out_f;
    device const float* xr = x + (ulong)r * p.in_f;
    device const ushort* wo = w + (ulong)o * p.in_f;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_f; i += 32u) {
        acc += xr[i] * as_type<float>((uint)wo[i] << 16u);
    }
    acc = simd_sum(acc);
    if (lane == 0u) dst[sg] = acc;
}

// GEMV: one simdgroup (32 lanes) per output element; each lane decodes one 16-element block per
// step, coalesced across lanes, `simd_sum` reduction. m=1 decode is bound on the weight stream.
#define GEMV_KERNEL(NAME, DEC)                                                                    \
kernel void NAME(device const float*  x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 constant QLinParams& p     [[buffer(5)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]]) {                                      \
    uint sg = gid / 32u;                                                                          \
    if (sg >= p.m * p.out_f) return;                                                              \
    uint r = sg / p.out_f;                                                                        \
    uint o = sg % p.out_f;                                                                        \
    uint nb = p.in_f >> 4;                                                                        \
    ulong row16 = (ulong)o * nb;                                                                  \
    device const float* xr = x + (ulong)r * p.in_f;                                               \
    float acc = 0.0f;                                                                             \
    for (uint b = lane; b < nb; b += 32u) {                                                       \
        ulong bi = row16 + b;                                                                     \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        device const float* xb = xr + (b << 4);                                                   \
        for (uint k = 0; k < 16u; k++) acc += xb[k] * wk[k];                                      \
    }                                                                                             \
    acc = simd_sum(acc);                                                                          \
    if (lane == 0u) dst[sg] = acc;                                                                \
}

// Row-tiled (1 < m < 16, or shapes the GEMM kernel can't take): one simdgroup per (8-row tile,
// output); each lane decodes a block once and applies it to all rows.
#define RT_KERNEL(NAME, DEC)                                                                      \
kernel void NAME(device const float*  x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 constant QLinParams& p     [[buffer(5)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]]) {                                      \
    uint sg = gid / 32u;                                                                          \
    uint ntile = (p.m + 7u) / 8u;                                                                 \
    if (sg >= ntile * p.out_f) return;                                                            \
    uint t = sg / p.out_f;                                                                        \
    uint o = sg % p.out_f;                                                                        \
    uint r0 = t * 8u;                                                                             \
    uint rm = min(8u, p.m - r0);                                                                  \
    uint nb = p.in_f >> 4;                                                                        \
    ulong row16 = (ulong)o * nb;                                                                  \
    float acc[8];                                                                                 \
    for (uint rr = 0; rr < 8u; rr++) acc[rr] = 0.0f;                                              \
    for (uint b = lane; b < nb; b += 32u) {                                                       \
        ulong bi = row16 + b;                                                                     \
        float wk[16];                                                                             \
        DEC(wk)                                                                                   \
        for (uint rr = 0; rr < rm; rr++) {                                                        \
            device const float* xb = x + (ulong)(r0 + rr) * p.in_f + (b << 4);                    \
            for (uint k = 0; k < 16u; k++) acc[rr] += xb[k] * wk[k];                              \
        }                                                                                         \
    }                                                                                             \
    for (uint rr = 0; rr < rm; rr++) {                                                            \
        float v = simd_sum(acc[rr]);                                                              \
        if (lane == 0u) dst[(ulong)(r0 + rr) * p.out_f + o] = v;                                  \
    }                                                                                             \
}


// ---- Strided row copy (the fused-QKV prefill split: one wide GEMM output sliced into q/k/v).
// Pure data movement, but on-device — a host copy here would round-trip the [m, qkv] buffer and
// break the command buffer mid-forward.
struct CopyStridedParams {
    uint src_off;
    uint src_stride;
    uint dst_off;
    uint dst_stride;
    uint rows;
    uint n;
};
kernel void copy_strided_f32(device const float*         src [[buffer(0)]],
                             device float*               dst [[buffer(1)]],
                             constant CopyStridedParams& p   [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c = gid % p.n;
    dst[p.dst_off + r * p.dst_stride + c] = src[p.src_off + r * p.src_stride + c];
}

// ---- Cast f32 -> f16 (prefill GEMM feeds on half activations; round-to-nearest-even).
kernel void cast_f32_f16(device const float* src [[buffer(0)]],
                         device half*        dst [[buffer(1)]],
                         constant uint&      n   [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = (half)src[gid];
}

// Half-fragment GEMM: same 8x16-tile shape as GEMM_KERNEL, but x and the staged weight tile are
// f16 and the MMAs run half x half -> float (Apple's mixed-precision simdgroup_multiply_accumulate,
// double the f32 matrix rate and half the staging bytes). Accumulation stays f32. This is the one
// path that is NOT bit-exact against the dequant reference: weights and activations round to f16
// (~5e-4 relative) — the llama.cpp trade, well under quantization error. Decode (GEMV) stays f32.
#define HGEMM_KERNEL(NAME, DEC)                                                                   \
kernel void NAME(device const half*   x     [[buffer(0)]],                                       \
                 device const uchar*  codes [[buffer(1)]],                                       \
                 device const uchar*  scm   [[buffer(2)]],                                       \
                 device const uchar*  dd    [[buffer(3)]],                                       \
                 device float*        dst   [[buffer(4)]],                                       \
                 constant QLinParams& p     [[buffer(5)]],                                       \
                 uint gid  [[thread_position_in_grid]],                                          \
                 uint lane [[thread_index_in_simdgroup]],                                        \
                 uint sgid [[simdgroup_index_in_threadgroup]]) {                                 \
    uint sg = gid / 32u;                                                                          \
    uint ntm = (p.m + 31u) / 32u;                                                                 \
    uint nto = p.out_f / 16u;                                                                     \
    if (sg >= ntm * nto) return;                                                                  \
    uint tm = sg / nto;                                                                           \
    uint to = sg % nto;                                                                           \
    uint r0 = tm * 32u;                                                                           \
    uint o0 = to * 16u;                                                                           \
    uint nb = p.in_f >> 4;                                                                        \
    threadgroup half wt[4][16 * 16];                                                              \
    if (r0 + 32u <= p.m) {                                                                        \
        simdgroup_float8x8 acc[4][2];                                                             \
        for (uint i = 0; i < 4u; i++)                                                             \
            for (uint jx = 0; jx < 2u; jx++) acc[i][jx] = simdgroup_float8x8(0.0f);               \
        for (uint kb = 0; kb < nb; kb++) {                                                        \
            if (lane < 16u) {                                                                     \
                ulong bi = (ulong)(o0 + lane) * nb + kb;                                          \
                float wk[16];                                                                     \
                DEC(wk)                                                                           \
                for (uint k2 = 0; k2 < 16u; k2++) wt[sgid][lane * 16u + k2] = (half)wk[k2];       \
            }                                                                                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                        \
            for (uint kh = 0; kh < 2u; kh++) {                                                    \
                simdgroup_half8x8 wb0, wb1;                                                       \
                simdgroup_load(wb0, &wt[sgid][kh * 8u], 16, ulong2(0, 0), true);                  \
                simdgroup_load(wb1, &wt[sgid][128u + kh * 8u], 16, ulong2(0, 0), true);           \
                for (uint rh = 0; rh < 4u; rh++) {                                                \
                    simdgroup_half8x8 xa;                                                         \
                    device const half* xp =                                                       \
                        x + (ulong)(r0 + rh * 8u) * p.in_f + ((ulong)kb << 4) + kh * 8u;          \
                    simdgroup_load(xa, xp, p.in_f);                                               \
                    simdgroup_multiply_accumulate(acc[rh][0], xa, wb0, acc[rh][0]);               \
                    simdgroup_multiply_accumulate(acc[rh][1], xa, wb1, acc[rh][1]);               \
                }                                                                                 \
            }                                                                                     \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                        \
        }                                                                                         \
        for (uint rh = 0; rh < 4u; rh++)                                                          \
            for (uint oh = 0; oh < 2u; oh++)                                                      \
                simdgroup_store(acc[rh][oh],                                                      \
                                dst + (ulong)(r0 + rh * 8u) * p.out_f + o0 + oh * 8u, p.out_f);   \
    } else {                                                                                      \
        /* partial row tile: scalar dot per (row, output) element */                              \
        for (uint e = lane; e < 512u; e += 32u) {                                                 \
            uint rr = r0 + e / 16u;                                                               \
            uint o = o0 + (e % 16u);                                                              \
            if (rr >= p.m) continue;                                                              \
            float a2 = 0.0f;                                                                      \
            for (uint kb = 0; kb < nb; kb++) {                                                    \
                ulong bi = (ulong)o * nb + kb;                                                    \
                float wk[16];                                                                     \
                DEC(wk)                                                                           \
                device const half* xb = x + (ulong)rr * p.in_f + ((ulong)kb << 4);                \
                for (uint k2 = 0; k2 < 16u; k2++) a2 += (float)xb[k2] * (float)((half)wk[k2]);    \
            }                                                                                     \
            dst[(ulong)rr * p.out_f + o] = a2;                                                    \
        }                                                                                         \
    }                                                                                             \
}

// Shared GEMV epilogue: reduce each row's partial across the simdgroup, then — when the k-dim
// is SPLIT across NSG simdgroups (the ks variants; small/mid GEMVs underfill the GPU with one
// simdgroup per row group and serialize the whole k-loop) — across the threadgroup via `red`
// (NSG * R floats), simdgroup 0 folding and writing with the EPI contract. NSG == 1 keeps the
// original single-simdgroup store; the branch is compile-time.
// R = rows per group; LIM = live-row bound (R or a clamped nrows).
#define GEMV_EPILOGUE_N(R, LIM)                                                                   \
    for (uint row = 0; row < (LIM) && first_row + row < p.out_f; row++)                           \
        sumf[row] = simd_sum(sumf[row]);                                                          \
    if (NSG == 1u) {                                                                              \
        if (lane == 0u) {                                                                         \
            for (uint row = 0; row < (LIM) && first_row + row < p.out_f; row++) {                 \
                uint o = first_row + row;                                                         \
                float s = sumf[row];                                                              \
                if (EPI == 2)      dst[o] = (zeroacc ? 0.0f : dst[o]) + wgt * s;                  \
                else if (EPI == 1) dst[o] = s + res[o];                                           \
                else               dst[o] = s;                                                    \
            }                                                                                     \
        }                                                                                         \
    } else {                                                                                      \
        if (lane == 0u)                                                                           \
            for (uint row = 0; row < (R); row++) red[sgitg * (R) + row] = sumf[row];              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                          \
        if (sgitg == 0 && lane == 0u) {                                                           \
            for (uint row = 0; row < (LIM) && first_row + row < p.out_f; row++) {                 \
                float s = 0.0f;                                                                   \
                for (uint g = 0; g < NSG; g++) s += red[g * (R) + row];                           \
                uint o = first_row + row;                                                         \
                if (EPI == 2)      dst[o] = (zeroacc ? 0.0f : dst[o]) + wgt * s;                  \
                else if (EPI == 1) dst[o] = s + res[o];                                           \
                else               dst[o] = s;                                                    \
            }                                                                                     \
        }                                                                                         \
    }
#define GEMV_EPILOGUE(R) GEMV_EPILOGUE_N(R, R)

// MULTI-ROW mul_mv GEMV (m = 2..8: speculative verify's candidate rows, short suffix
// prefills): the single-row bodies below re-stream the whole weight once PER TOKEN if simply
// looped, and the cooperative GEMM tile is latency-bound on its serial k-loop at these sizes
// (measured ~44 GB/s effective vs the GEMV's ~136). This keeps the mul_mv access pattern,
// hoists each (block, out-row)'s weight bytes into registers, and loops up to 4 token rows
// inside — the weight streams from DRAM once per 4 tokens, the activations re-read from L1.
// Grid = out-row-pairs x token-blocks; exact f32 like the other GEMVs (reassociated dot only).
template<uint MR, typename PT>
inline void linear_q4k_mr_body(device const float*  x,
                               device const uchar*  codes,
                               device float*        dst,
                               constant PT& p,
                               uint gid, uint lane) {
    uint sg = gid / 32u;
    uint rowgroups = (p.out_f + 1u) / 2u;
    uint tb = sg / rowgroups;
    sg %= rowgroups;
    uint first_row = sg * 2u;
    uint t0 = tb * MR;
    if (first_row >= p.out_f || t0 >= p.m) return;
    uint mt = min(MR, p.m - t0);
    uint nb = p.in_f >> 8;
    ulong row_b = (ulong)nb * 144ul;
    device const uchar* xr = codes + first_row * row_b;
    // A tail group with one live row (odd out_f) re-reads that row instead of the one past the
    // bank end; its second sum is discarded at the write, as with the 4-row bodies' clamp.
    ulong rstep = (first_row + 1u < p.out_f) ? row_b : 0ul;

    const ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    uint ix = lane >> 3;
    uint it = lane & 7u;
    uint iq = it >> 2;
    uint ir = it & 3u;

    float sumf[2][MR];
    for (uint r = 0; r < 2u; r++)
        for (uint t = 0; t < MR; t++) sumf[r][t] = 0.0f;

    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const uchar* blk = xr + (ulong)ib * 144ul;
        device const ushort* sc = (device const ushort*)(blk + 4u) + iq;
        device const ushort* q1 = (device const ushort*)(blk + 16u) + 16u * iq + 4u * ir;
        device const half* dh = (device const half*)blk;
        for (uint row = 0; row < 2u; row++) {
            // weight bytes -> registers, reused across the token loop
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            ushort q1v[4], q2v[4];
            for (uint i = 0; i < 4u; i++) {
                q1v[i] = q1[i];
                q2v[i] = q1[i + 32u];
            }
            float d0 = (float)dh[0];
            float d1 = (float)dh[1];
            for (uint t = 0; t < mt; t++) {
                device const float* y4 = x + (t0 + t) * p.in_f + ib * 256u + 64u * iq + 8u * ir;
                float4 sumy = float4(0.0f);
                float yl[16], yh[16];
                for (uint i = 0; i < 8u; i++) {
                    yl[i]      = y4[i];        sumy[0] += yl[i];
                    yl[i + 8u] = y4[i + 32u];  sumy[1] += yl[i + 8u];
                    yh[i]      = y4[i + 128u]; sumy[2] += yh[i];
                    yh[i + 8u] = y4[i + 160u]; sumy[3] += yh[i + 8u];
                }
                float4 acc1 = float4(0.0f);
                float4 acc2 = float4(0.0f);
                for (uint i = 0; i < 4u; i++) {
                    acc1[0] += yl[2u * i]      * (float)(q1v[i] & 0x000F);
                    acc1[1] += yl[2u * i + 1u] * (float)(q1v[i] & 0x0F00);
                    acc1[2] += yl[2u * i + 8u] * (float)(q1v[i] & 0x00F0);
                    acc1[3] += yl[2u * i + 9u] * (float)(q1v[i] & 0xF000);
                    acc2[0] += yh[2u * i]      * (float)(q2v[i] & 0x000F);
                    acc2[1] += yh[2u * i + 1u] * (float)(q2v[i] & 0x0F00);
                    acc2[2] += yh[2u * i + 8u] * (float)(q2v[i] & 0x00F0);
                    acc2[3] += yh[2u * i + 9u] * (float)(q2v[i] & 0xF000);
                }
                sumf[row][t] += d0 * ((acc1[0] + 1.0f/256.0f * acc1[1]) * sc8[0] +
                                      (acc1[2] + 1.0f/256.0f * acc1[3]) * sc8[1] * 1.0f/16.0f +
                                      (acc2[0] + 1.0f/256.0f * acc2[1]) * sc8[4] +
                                      (acc2[2] + 1.0f/256.0f * acc2[3]) * sc8[5] * 1.0f/16.0f) -
                                d1 * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                      sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
            q1 += rstep / 2u;
            sc += rstep / 2u;
            dh += rstep / 2u;
        }
    }
    for (uint row = 0; row < 2u && first_row + row < p.out_f; row++) {
        for (uint t = 0; t < mt; t++) {
            float v = simd_sum(sumf[row][t]);
            if (lane == 0u) dst[(ulong)(t0 + t) * p.out_f + first_row + row] = v;
        }
    }
}

kernel void linear_q4k_mr(device const float*  x     [[buffer(0)]],
                          device const uchar*  codes [[buffer(1)]],
                          device const uchar*  scm   [[buffer(2)]],
                          device const uchar*  dd    [[buffer(3)]],
                          device float*        dst   [[buffer(4)]],
                          constant QLinParams& p     [[buffer(5)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    linear_q4k_mr_body<8>(x, codes, dst, p, gid, lane);
}

// Q6_K multi-row: same register-hoisting structure over `linear_q6k_body`'s access pattern.
template<uint MR, typename PT>
inline void linear_q6k_mr_body(device const float*  x,
                               device const uchar*  codes,
                               device float*        dst,
                               constant PT& p,
                               uint gid, uint lane) {
    uint sg = gid / 32u;
    uint rowgroups = (p.out_f + 1u) / 2u;
    uint tb = sg / rowgroups;
    sg %= rowgroups;
    uint first_row = sg * 2u;
    uint t0 = tb * MR;
    if (first_row >= p.out_f || t0 >= p.m) return;
    uint mt = min(MR, p.m - t0);
    uint nb = p.in_f >> 8;
    ulong row_b = (ulong)nb * 210ul;
    device const uchar* xr = codes + first_row * row_b;
    // A tail group with one live row (odd out_f) re-reads that row instead of the one past the
    // bank end; its second sum is discarded at the write, as with the 4-row bodies' clamp.
    ulong rstep = (first_row + 1u < p.out_f) ? row_b : 0ul;

    const uchar kmask1 = 0x03, kmask2 = 0x0C, kmask3 = 0x30, kmask4 = 0xC0;
    uint tid2 = lane >> 1;
    uint ix = lane & 1u;
    uint ip = tid2 >> 3;
    uint il = tid2 & 7u;
    uint l0 = 4u * il;
    uint is = 8u * ip + (l0 >> 4);
    uint y_off = 128u * ip + l0;
    uint ql_off = 64u * ip + l0;
    uint qh_off = 32u * ip + l0;

    float sumf[2][MR];
    for (uint r = 0; r < 2u; r++)
        for (uint t = 0; t < MR; t++) sumf[r][t] = 0.0f;

    for (uint i = ix; i < nb; i += 2u) {
        device const uchar* blk = xr + (ulong)i * 210ul;
        device const uchar* q1 = blk + ql_off;
        device const uchar* q2 = q1 + 32u;
        device const uchar* qh = blk + 128u + qh_off;
        device const char* sc = (device const char*)(blk + 192u) + is;
        device const half* dh = (device const half*)(blk + 208u);

        for (uint row = 0; row < 2u; row++) {
            uchar q1v[4], q2v[4], qhv[4];
            char scv[4];
            for (uint l = 0; l < 4u; l++) {
                q1v[l] = q1[l];
                q2v[l] = q2[l];
                qhv[l] = qh[l];
            }
            scv[0] = sc[0];
            scv[1] = sc[2];
            scv[2] = sc[4];
            scv[3] = sc[6];
            float d = (float)dh[0];
            for (uint t = 0; t < mt; t++) {
                device const float* y = x + (t0 + t) * p.in_f + i * 256u + y_off;
                float4 sums = float4(0.0f);
                for (uint l = 0; l < 4u; l++) {
                    sums[0] += y[l]       * (float)((char)((q1v[l] & 0xF) | ((qhv[l] & kmask1) << 4)) - 32);
                    sums[1] += y[l + 32u] * (float)((char)((q2v[l] & 0xF) | ((qhv[l] & kmask2) << 2)) - 32);
                    sums[2] += y[l + 64u] * (float)((char)((q1v[l] >> 4)  | ((qhv[l] & kmask3) << 0)) - 32);
                    sums[3] += y[l + 96u] * (float)((char)((q2v[l] >> 4)  | ((qhv[l] & kmask4) >> 2)) - 32);
                }
                sumf[row][t] += d * (sums[0] * scv[0] + sums[1] * scv[1] +
                                     sums[2] * scv[2] + sums[3] * scv[3]);
            }
            q1 += rstep;
            q2 += rstep;
            qh += rstep;
            sc += rstep;
            dh += rstep / 2u;
        }
    }
    for (uint row = 0; row < 2u && first_row + row < p.out_f; row++) {
        for (uint t = 0; t < mt; t++) {
            float v = simd_sum(sumf[row][t]);
            if (lane == 0u) dst[(ulong)(t0 + t) * p.out_f + first_row + row] = v;
        }
    }
}

kernel void linear_q6k_mr(device const float*  x     [[buffer(0)]],
                          device const uchar*  codes [[buffer(1)]],
                          device const uchar*  scm   [[buffer(2)]],
                          device const uchar*  dd    [[buffer(3)]],
                          device float*        dst   [[buffer(4)]],
                          constant QLinParams& p     [[buffer(5)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    linear_q6k_mr_body<8>(x, codes, dst, p, gid, lane);
}

// Decode GEMV for the native K-quant formats, mul_mv shape (ported from llama.cpp's
// kernel_mul_mv_q4_K_f32 / q6_K and adapted to our buffers): each simdgroup computes TWO output
// rows; activations load once into registers and are reused across both rows, and the inner loop
// is decode-free — masked integer nibble ops with the block scales applied once per group (Q4_K
// splits the affine min out via pre-summed activations; the 1/256 and 1/16 factors are exact
// power-of-two corrections for the high-nibble/high-byte lanes). Algebraically identical to the
// reference dequant dot, floating-point reassociated. This access pattern (4 blocks in flight per
// simdgroup for Q4_K, contiguous 8-element runs per lane) is what the sub-block-scatter DEC16
// GEMV left on the table.
// Body shared by the plain GEMV and the fused-residual variant (`FADD`: dst = W·x + res, the
// decode o_proj/down_proj + Add peephole — one dispatch and no sublayer-output round-trip).
// EPI epilogue modes: 0 = dst = s; 1 = dst = s + res (fused residual Add); 2 = MoE accumulate,
// dst = (zeroacc ? 0 : dst) + wgt*s (the weighted expert sum, first expert zeroes).
template<int EPI, uint NSG, typename PT>
inline void linear_q4k_body(device const float*  x,
                            device const uchar*  codes,
                            device float*        dst,
                            device const float*  res,
                            constant PT& p,
                            float wgt, bool zeroacc,
                            uint gid, uint lane,
                            ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 2u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 8;                 // 256-element blocks per row
    ulong row_b = (ulong)nb * 144ul;       // row stride in bytes
    device const uchar* xr = codes + first_row * row_b;
    // A tail group with one live row (odd out_f) re-reads that row instead of the one past the
    // bank end; its second sum is discarded at the write, as with the 4-row bodies' clamp.
    ulong rstep = (first_row + 1u < p.out_f) ? row_b : 0ul;

    const ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
    uint ix = lane >> 3;                   // 0..3: which of 4 blocks in flight
    uint it = lane & 7u;
    uint iq = it >> 2;                     // 0/1: which 128-half
    uint ir = it & 3u;                     // 0..3: which 8-element run

    float yl[16], yh[16];
    float sumf[2] = {0.0f, 0.0f};
    device const float* y4 = x + (sgitg * 4u + ix) * 256u + 64u * iq + 8u * ir;

    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;

    for (uint ib = sgitg * 4u + ix; ib < nb; ib += NSG * 4u) {
        float4 sumy = float4(0.0f);
        for (uint i = 0; i < 8u; i++) {
            yl[i]      = y4[i];        sumy[0] += yl[i];
            yl[i + 8u] = y4[i + 32u];  sumy[1] += yl[i + 8u];
            yh[i]      = y4[i + 128u]; sumy[2] += yh[i];
            yh[i + 8u] = y4[i + 160u]; sumy[3] += yh[i + 8u];
        }
        device const uchar* blk = xr + (ulong)ib * 144ul;
        device const ushort* sc = (device const ushort*)(blk + 4u) + iq;
        device const ushort* q1 = (device const ushort*)(blk + 16u) + 16u * iq + 4u * ir;
        device const half* dh = (device const half*)blk;

        for (uint row = 0; row < 2u; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const ushort* q2 = q1 + 32u;
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            for (uint i = 0; i < 4u; i++) {
                acc1[0] += yl[2u * i]      * (float)(q1[i] & 0x000F);
                acc1[1] += yl[2u * i + 1u] * (float)(q1[i] & 0x0F00);
                acc1[2] += yl[2u * i + 8u] * (float)(q1[i] & 0x00F0);
                acc1[3] += yl[2u * i + 9u] * (float)(q1[i] & 0xF000);
                acc2[0] += yh[2u * i]      * (float)(q2[i] & 0x000F);
                acc2[1] += yh[2u * i + 1u] * (float)(q2[i] & 0x0F00);
                acc2[2] += yh[2u * i + 8u] * (float)(q2[i] & 0x00F0);
                acc2[3] += yh[2u * i + 9u] * (float)(q2[i] & 0xF000);
            }
            sumf[row] += (float)dh[0] * ((acc1[0] + 1.0f/256.0f * acc1[1]) * sc8[0] +
                                         (acc1[2] + 1.0f/256.0f * acc1[3]) * sc8[1] * 1.0f/16.0f +
                                         (acc2[0] + 1.0f/256.0f * acc2[1]) * sc8[4] +
                                         (acc2[2] + 1.0f/256.0f * acc2[3]) * sc8[5] * 1.0f/16.0f) -
                         (float)dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                         sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            q1 += rstep / 2u;
            sc += rstep / 2u;
            dh += rstep / 2u;
        }
        y4 += NSG * 4u * 256u;
    }
    GEMV_EPILOGUE(2u)
}

kernel void linear_q4k(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    linear_q4k_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q4k_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    linear_q4k_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
// k-split variant: 4 simdgroups share the row group, each covering a strided quarter of the
// k-dim blocks — 4x the threadgroups on small/mid GEMVs and a quarter of the serial chain.
kernel void linear_q4k_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 2];
    linear_q4k_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q4k_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 2];
    linear_q4k_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

template<int EPI, uint NSG, typename PT>
inline void linear_q6k_body(device const float*  x,
                            device const uchar*  codes,
                            device float*        dst,
                            device const float*  res,
                            constant PT& p,
                            float wgt, bool zeroacc,
                            uint gid, uint lane,
                            ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 2u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 8;
    ulong row_b = (ulong)nb * 210ul;
    device const uchar* xr = codes + first_row * row_b;
    // A tail group with one live row (odd out_f) re-reads that row instead of the one past the
    // bank end; its second sum is discarded at the write, as with the 4-row bodies' clamp.
    ulong rstep = (first_row + 1u < p.out_f) ? row_b : 0ul;

    const uchar kmask1 = 0x03, kmask2 = 0x0C, kmask3 = 0x30, kmask4 = 0xC0;
    uint tid2 = lane >> 1;
    uint ix = lane & 1u;                   // 0/1: which of 2 blocks in flight
    uint ip = tid2 >> 3;                   // 0/1: which 128-half
    uint il = tid2 & 7u;
    uint l0 = 4u * il;
    uint is = 8u * ip + (l0 >> 4);
    uint y_off = 128u * ip + l0;
    uint ql_off = 64u * ip + l0;
    uint qh_off = 32u * ip + l0;

    float sumf[2] = {0.0f, 0.0f};
    float yl[16];

    for (uint i = sgitg * 2u + ix; i < nb; i += NSG * 2u) {
        device const uchar* blk = xr + (ulong)i * 210ul;
        device const uchar* q1 = blk + ql_off;
        device const uchar* q2 = q1 + 32u;
        device const uchar* qh = blk + 128u + qh_off;
        device const char* sc = (device const char*)(blk + 192u) + is;
        device const half* dh = (device const half*)(blk + 208u);
        device const float* y = x + i * 256u + y_off;

        for (uint l = 0; l < 4u; l++) {
            yl[4u * l]      = y[l];
            yl[4u * l + 1u] = y[l + 32u];
            yl[4u * l + 2u] = y[l + 64u];
            yl[4u * l + 3u] = y[l + 96u];
        }
        for (uint row = 0; row < 2u; row++) {
            float4 sums = float4(0.0f);
            for (uint l = 0; l < 4u; l++) {
                sums[0] += yl[4u * l]      * (float)((char)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4u * l + 1u] * (float)((char)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4u * l + 2u] * (float)((char)((q1[l] >> 4)  | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4u * l + 3u] * (float)((char)((q2[l] >> 4)  | ((qh[l] & kmask4) >> 2)) - 32);
            }
            sumf[row] += (float)dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                                         sums[2] * sc[4] + sums[3] * sc[6]);
            q1 += rstep;
            q2 += rstep;
            qh += rstep;
            sc += rstep;
            dh += rstep / 2u;
        }
    }
    GEMV_EPILOGUE(2u)
}

kernel void linear_q6k(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    linear_q6k_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q6k_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[2];
    linear_q6k_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
// k-split variant: 4 simdgroups share the row group, each covering a strided quarter of the
// k-dim blocks — 4x the threadgroups on small/mid GEMVs and a quarter of the serial chain.
kernel void linear_q6k_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 2];
    linear_q6k_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q6k_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 2];
    linear_q6k_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

// Token-parallel variant: one simdgroup per (row pair, token) running the SINGLE-row mul_mv
// body — token is the FASTEST-varying grid index, so the m simdgroups sharing a row pair are
// scheduled near-simultaneously and their weight-block reads coalesce in the cache hierarchy
// instead of multiplying DRAM traffic. (The register-reuse variant above serializes the token
// loop inside each simdgroup — ALU-bound, ~24 ms per extra row on an 8B verify.)
kernel void linear_q4k_mrv(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           constant QLinParams& p     [[buffer(5)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    uint t = sg % p.m;
    uint rp = sg / p.m;
    threadgroup float red[2];
    linear_q4k_body<0, 1>(
        x + (ulong)t * p.in_f, codes, dst + (ulong)t * p.out_f, dst, p, 0.0f, false,
        rp * 32u + lane, lane, 0, red);
}
kernel void linear_q6k_mrv(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           constant QLinParams& p     [[buffer(5)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    uint t = sg % p.m;
    uint rp = sg / p.m;
    threadgroup float red[2];
    linear_q6k_body<0, 1>(
        x + (ulong)t * p.in_f, codes, dst + (ulong)t * p.out_f, dst, p, 0.0f, false,
        rp * 32u + lane, lane, 0, red);
}

// Decode GEMV for NATIVE IQ4_NL (18 B / 32-element blocks). Each simdgroup computes four
// output rows and reuses its eight activation values across them. The lane's eight nibbles are
// loaded as four aligned ushorts and unpacked in registers; only the codebook lookups remain
// scalar because Metal has no integer packed-dot intrinsic for the non-linear values.
template<int EPI, uint NSG, typename PT>
inline void linear_iq4nl_body(device const float*  x,
                              device const uchar*  codes,
                              device float*        dst,
                              device const float*  res,
                              constant PT& p,
                              float wgt, bool zeroacc,
                              uint gid, uint lane,
                              ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;
    ulong row_b = (ulong)nb * 18ul;
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;
    uint il = (lane & 3u) * 8u;
    bool hi = il >= 16u;
    uint jq = hi ? il - 16u : il;

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        for (uint i = 0; i < 8u; i++) yl[i] = yb[i];
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 18ul;
            device const ushort* b16 = (device const ushort*)blk;
            device const ushort* qsp = (device const ushort*)(blk + 2u + jq);
            uint w0 = (uint)qsp[0] | ((uint)qsp[1] << 16);
            uint w1 = (uint)qsp[2] | ((uint)qsp[3] << 16);
            uint q40 = hi ? (w0 >> 4) & 0x0F0F0F0Fu : w0 & 0x0F0F0F0Fu;
            uint q41 = hi ? (w1 >> 4) & 0x0F0F0F0Fu : w1 & 0x0F0F0F0Fu;
            float sumq = kvalues_iq4nl_f[(q40 >> 0u) & 0xFu] * yl[0]
                + kvalues_iq4nl_f[(q40 >> 8u) & 0xFu] * yl[1]
                + kvalues_iq4nl_f[(q40 >> 16u) & 0xFu] * yl[2]
                + kvalues_iq4nl_f[(q40 >> 24u) & 0xFu] * yl[3]
                + kvalues_iq4nl_f[(q41 >> 0u) & 0xFu] * yl[4]
                + kvalues_iq4nl_f[(q41 >> 8u) & 0xFu] * yl[5]
                + kvalues_iq4nl_f[(q41 >> 16u) & 0xFu] * yl[6]
                + kvalues_iq4nl_f[(q41 >> 24u) & 0xFu] * yl[7];
            sumf[row] += (float)as_type<half>(b16[0]) * sumq;
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_iq4nl(device const float*  x     [[buffer(0)]],
                         device const uchar*  codes [[buffer(1)]],
                         device const uchar*  scm   [[buffer(2)]],
                         device const uchar*  dd    [[buffer(3)]],
                         device float*        dst   [[buffer(4)]],
                         constant QLinParams& p     [[buffer(5)]],
                         uint gid  [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_iq4nl_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}

kernel void linear_iq4nl_add(device const float*  x     [[buffer(0)]],
                             device const uchar*  codes [[buffer(1)]],
                             device const uchar*  scm   [[buffer(2)]],
                             device const uchar*  dd    [[buffer(3)]],
                             device float*        dst   [[buffer(4)]],
                             device const float*  res   [[buffer(5)]],
                             constant QLinParams& p     [[buffer(6)]],
                             uint gid  [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_iq4nl_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}

// Decode GEMV for NATIVE Q8_0 (34 B / 32-elem blocks), mul_mv shape (ported from llama.cpp's
// kernel_mul_mv_q8_0_f32): each simdgroup computes FOUR output rows (N_R0_Q8_0); lanes fold as
// 8 blocks in flight x 4 threads per block (8 quants each), activations load once into registers
// and are reused across all four rows, and the inner product is d * sum(q*y) — the exact
// dequantize_q8_0 product, reassociated. The stream is the raw 8.5 bpw weight — the factored
// quik8 form paid ~10.2 bpw for the same values, and decode GEMV is bound on exactly this stream.
// Same EPI epilogue contract as `linear_q4k_body`. Tail rows clamp their pointer into the weight
// (their sums are discarded at the write).
template<int EPI, uint NSG, typename PT>
inline void linear_q8_0_body(device const float*  x,
                             device const uchar*  codes,
                             device float*        dst,
                             device const float*  res,
                             constant PT& p,
                             float wgt, bool zeroacc,
                             uint gid, uint lane,
                             ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;                 // 32-element blocks per row
    ulong row_b = (ulong)nb * 34ul;        // row stride in bytes
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;                   // 0..7: which of 8 blocks in flight
    uint il = (lane & 3u) * 8u;            // this thread's 8 quants within the block

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        for (uint i = 0; i < 8u; i++) yl[i] = yb[i];
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 34ul;
            device const char* qs = (device const char*)(blk + 2u) + il;
            float sumq = 0.0f;
            for (uint i = 0; i < 8u; i++) sumq += (float)qs[i] * yl[i];
            sumf[row] += sumq * (float)as_type<half>((ushort)(blk[0] | ((ushort)blk[1] << 8)));
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_q8_0(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q8_0_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q8_0_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q8_0_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
// k-split variant: 4 simdgroups share the row group, each covering a strided quarter of the
// k-dim blocks — 4x the threadgroups on small/mid GEMVs and a quarter of the serial chain.
kernel void linear_q8_0_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q8_0_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q8_0_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q8_0_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

// Decode GEMV for NATIVE Q4_0 (18 B / 32-elem blocks) — `linear_q5_0_body` minus the high-bit
// stream: 4 rows per simdgroup, 8 blocks in flight, nibbles masked into byte lanes for the
// masked-FMA dot with exact 1/256-power folding, the -8 offset factored through sumy.
template<int EPI, uint NSG, typename PT>
inline void linear_q4_0_body(device const float*  x,
                             device const uchar*  codes,
                             device float*        dst,
                             device const float*  res,
                             constant PT& p,
                             float wgt, bool zeroacc,
                             uint gid, uint lane,
                             ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;
    ulong row_b = (ulong)nb * 18ul;
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;
    uint il = (lane & 3u) * 8u;
    bool hi = il >= 16u;
    uint jq = hi ? il - 16u : il;

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        float sumy = 0.0f;
        for (uint i = 0; i < 8u; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 18ul;
            device const ushort* b16 = (device const ushort*)blk;
            device const ushort* qsp = (device const ushort*)(blk + 2u + jq);
            uint w0 = (uint)qsp[0] | ((uint)qsp[1] << 16);
            uint w1 = (uint)qsp[2] | ((uint)qsp[3] << 16);
            uint q40 = hi ? (w0 >> 4) & 0x0F0F0F0Fu : w0 & 0x0F0F0F0Fu;
            uint q41 = hi ? (w1 >> 4) & 0x0F0F0F0Fu : w1 & 0x0F0F0F0Fu;
            float4 acc;
            acc.x = (float)(q40 & 0x000000FFu) * yl[0] + (float)(q41 & 0x000000FFu) * yl[4];
            acc.y = (float)(q40 & 0x0000FF00u) * yl[1] + (float)(q41 & 0x0000FF00u) * yl[5];
            acc.z = (float)(q40 & 0x00FF0000u) * yl[2] + (float)(q41 & 0x00FF0000u) * yl[6];
            acc.w = (float)(q40 & 0xFF000000u) * yl[3] + (float)(q41 & 0xFF000000u) * yl[7];
            float d = (float)as_type<half>(b16[0]);
            sumf[row] += d
                * (acc.x + acc.y * (1.0f / 256.0f) + acc.z * (1.0f / 65536.0f)
                    + acc.w * (1.0f / 16777216.0f) - 8.0f * sumy);
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_q4_0(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q4_0_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q4_0_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q4_0_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q4_0_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q4_0_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q4_0_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q4_0_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

// Decode GEMV for NATIVE Q4_1 (20 B / 32-elem blocks) — the AFFINE sibling of Q4_0: identical
// masked-FMA structure, block stride 20 (extra f16 `m`), qs at byte 4, and value d*q + m — so the
// -8*sumy offset term becomes +m*sumy (Σ(d*q_i + m)*x_i = d*Σq_i*x_i + m*Σx_i). Bit-for-bit
// dequantize_row_q4_1 / vec_dot_q4_1_32_batch_scalar.
template<int EPI, uint NSG, typename PT>
inline void linear_q4_1_body(device const float*  x,
                             device const uchar*  codes,
                             device float*        dst,
                             device const float*  res,
                             constant PT& p,
                             float wgt, bool zeroacc,
                             uint gid, uint lane,
                             ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;
    ulong row_b = (ulong)nb * 20ul;
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;
    uint il = (lane & 3u) * 8u;
    bool hi = il >= 16u;
    uint jq = hi ? il - 16u : il;

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        float sumy = 0.0f;
        for (uint i = 0; i < 8u; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 20ul;
            device const ushort* b16 = (device const ushort*)blk;
            device const ushort* qsp = (device const ushort*)(blk + 4u + jq);
            uint w0 = (uint)qsp[0] | ((uint)qsp[1] << 16);
            uint w1 = (uint)qsp[2] | ((uint)qsp[3] << 16);
            uint q40 = hi ? (w0 >> 4) & 0x0F0F0F0Fu : w0 & 0x0F0F0F0Fu;
            uint q41 = hi ? (w1 >> 4) & 0x0F0F0F0Fu : w1 & 0x0F0F0F0Fu;
            float4 acc;
            acc.x = (float)(q40 & 0x000000FFu) * yl[0] + (float)(q41 & 0x000000FFu) * yl[4];
            acc.y = (float)(q40 & 0x0000FF00u) * yl[1] + (float)(q41 & 0x0000FF00u) * yl[5];
            acc.z = (float)(q40 & 0x00FF0000u) * yl[2] + (float)(q41 & 0x00FF0000u) * yl[6];
            acc.w = (float)(q40 & 0xFF000000u) * yl[3] + (float)(q41 & 0xFF000000u) * yl[7];
            float d = (float)as_type<half>(b16[0]);
            float mn = (float)as_type<half>(b16[1]);
            sumf[row] += d
                * (acc.x + acc.y * (1.0f / 256.0f) + acc.z * (1.0f / 65536.0f)
                    + acc.w * (1.0f / 16777216.0f)) + mn * sumy;
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_q4_1(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q4_1_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q4_1_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q4_1_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q4_1_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q4_1_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q4_1_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q4_1_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

// Decode GEMV for NATIVE Q5_0 (22 B / 32-elem blocks), same mul_mv shape as `linear_q8_0_body`:
// four output rows per simdgroup, 8 blocks in flight x 4 threads per block (8 quants each),
// activations loaded once and reused across rows. Each thread's 8 elements sit in one nibble
// half (il in {0,8} low, {16,24} high), so the qh bit extraction is uniform per thread.
// wk = d * (q - 16), the exact dequantize_q5_0 value, reassociated over the dot only.
template<int EPI, uint NSG, typename PT>
inline void linear_q5_0_body(device const float*  x,
                             device const uchar*  codes,
                             device float*        dst,
                             device const float*  res,
                             constant PT& p,
                             float wgt, bool zeroacc,
                             uint gid, uint lane,
                             ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;                 // 32-element blocks per row
    ulong row_b = (ulong)nb * 22ul;        // row stride in bytes
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;                   // 0..7: which of 8 blocks in flight
    uint il = (lane & 3u) * 8u;            // this thread's 8 quants within the block
    bool hi = il >= 16u;
    uint jq = hi ? il - 16u : il;          // nibble byte offset within qs

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        float sumy = 0.0f;
        for (uint i = 0; i < 8u; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 22ul;
            // 22-byte blocks keep every field on an even address: d and qh load as ushorts,
            // the thread's 8 nibble-source bytes as two 4-byte words — 5 loads per (row, block)
            // instead of 14 byte loads. Extraction stays in registers, q4k-body style: 4
            // elements live as the bytes of one uint (nibbles OR'd with the spread qh bits),
            // the dot runs on byte-masked floats with exact 1/256-power scale folding, and the
            // -16 offset factors out through sumy — no per-element subtract or shift chain.
            // (The qh bit for element e is bit e for BOTH nibble halves — the reference's two
            // expressions land on the same bit.)
            device const ushort* b16 = (device const ushort*)blk;
            uint qh = (uint)b16[1] | ((uint)b16[2] << 16);
            device const ushort* qsp = (device const ushort*)(blk + 6u + jq);
            uint w0 = (uint)qsp[0] | ((uint)qsp[1] << 16);
            uint w1 = (uint)qsp[2] | ((uint)qsp[3] << 16);
            uint n0 = hi ? (w0 >> 4) & 0x0F0F0F0Fu : w0 & 0x0F0F0F0Fu;
            uint n1 = hi ? (w1 >> 4) & 0x0F0F0F0Fu : w1 & 0x0F0F0F0Fu;
            uint hb = (qh >> il) & 0xFFu;   // this thread's 8 high bits (element i at bit i)
            uint q40 = n0 | ((hb & 1u) << 4) | ((hb & 2u) << 11) | ((hb & 4u) << 18)
                | ((hb & 8u) << 25);
            uint hb1 = hb >> 4;
            uint q41 = n1 | ((hb1 & 1u) << 4) | ((hb1 & 2u) << 11) | ((hb1 & 4u) << 18)
                | ((hb1 & 8u) << 25);
            float4 acc;
            acc.x = (float)(q40 & 0x000000FFu) * yl[0] + (float)(q41 & 0x000000FFu) * yl[4];
            acc.y = (float)(q40 & 0x0000FF00u) * yl[1] + (float)(q41 & 0x0000FF00u) * yl[5];
            acc.z = (float)(q40 & 0x00FF0000u) * yl[2] + (float)(q41 & 0x00FF0000u) * yl[6];
            acc.w = (float)(q40 & 0xFF000000u) * yl[3] + (float)(q41 & 0xFF000000u) * yl[7];
            float d = (float)as_type<half>(b16[0]);
            sumf[row] += d
                * (acc.x + acc.y * (1.0f / 256.0f) + acc.z * (1.0f / 65536.0f)
                    + acc.w * (1.0f / 16777216.0f) - 16.0f * sumy);
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_q5_0(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q5_0_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q5_0_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q5_0_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
// k-split variant: 4 simdgroups share the row group, each covering a strided quarter of the
// k-dim blocks — 4x the threadgroups on small/mid GEMVs and a quarter of the serial chain.
kernel void linear_q5_0_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q5_0_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q5_0_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q5_0_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}

// Decode GEMV for NATIVE Q5_1 (24 B / 32-elem blocks) — the AFFINE sibling of Q5_0: identical
// mul_mv shape and qh 5th-bit assembly, block stride 24 (extra f16 `m`), qh at byte 4, qs at byte
// 8, and value d*q + m — so the -16*sumy offset term becomes +m*sumy. Bit-for-bit
// dequantize_row_q5_1 / vec_dot_q5_1_32_batch_scalar.
template<int EPI, uint NSG, typename PT>
inline void linear_q5_1_body(device const float*  x,
                             device const uchar*  codes,
                             device float*        dst,
                             device const float*  res,
                             constant PT& p,
                             float wgt, bool zeroacc,
                             uint gid, uint lane,
                             ushort sgitg, threadgroup float* red) {
    uint first_row = (gid / (32u * NSG)) * 4u;
    if (first_row >= p.out_f) return;
    uint nb = p.in_f >> 5;                 // 32-element blocks per row
    ulong row_b = (ulong)nb * 24ul;        // row stride in bytes
    uint nrows = min(4u, p.out_f - first_row);

    uint ix = lane >> 2;                   // 0..7: which of 8 blocks in flight
    uint il = (lane & 3u) * 8u;            // this thread's 8 quants within the block
    bool hi = il >= 16u;
    uint jq = hi ? il - 16u : il;          // nibble byte offset within qs

    float yl[8];
    float sumf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* yb = x + (sgitg * 8u + ix) * 32u + il;

    for (uint ib = sgitg * 8u + ix; ib < nb; ib += NSG * 8u) {
        float sumy = 0.0f;
        for (uint i = 0; i < 8u; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }
        for (uint row = 0; row < 4u; row++) {
            device const uchar* blk =
                codes + (ulong)(first_row + min(row, nrows - 1u)) * row_b + (ulong)ib * 24ul;
            // 24-byte blocks keep every field on an even address: d, m and qh load as ushorts, the
            // thread's nibble-source bytes as two 4-byte words. The qh 5th-bit spread and byte-
            // masked dot are IDENTICAL to Q5_0 (see there); only d/m, the byte offsets and the
            // affine `+ m*sumy` (in place of `- 16*sumy`) differ.
            device const ushort* b16 = (device const ushort*)blk;
            uint qh = (uint)b16[2] | ((uint)b16[3] << 16);
            device const ushort* qsp = (device const ushort*)(blk + 8u + jq);
            uint w0 = (uint)qsp[0] | ((uint)qsp[1] << 16);
            uint w1 = (uint)qsp[2] | ((uint)qsp[3] << 16);
            uint n0 = hi ? (w0 >> 4) & 0x0F0F0F0Fu : w0 & 0x0F0F0F0Fu;
            uint n1 = hi ? (w1 >> 4) & 0x0F0F0F0Fu : w1 & 0x0F0F0F0Fu;
            uint hb = (qh >> il) & 0xFFu;   // this thread's 8 high bits (element i at bit i)
            uint q40 = n0 | ((hb & 1u) << 4) | ((hb & 2u) << 11) | ((hb & 4u) << 18)
                | ((hb & 8u) << 25);
            uint hb1 = hb >> 4;
            uint q41 = n1 | ((hb1 & 1u) << 4) | ((hb1 & 2u) << 11) | ((hb1 & 4u) << 18)
                | ((hb1 & 8u) << 25);
            float4 acc;
            acc.x = (float)(q40 & 0x000000FFu) * yl[0] + (float)(q41 & 0x000000FFu) * yl[4];
            acc.y = (float)(q40 & 0x0000FF00u) * yl[1] + (float)(q41 & 0x0000FF00u) * yl[5];
            acc.z = (float)(q40 & 0x00FF0000u) * yl[2] + (float)(q41 & 0x00FF0000u) * yl[6];
            acc.w = (float)(q40 & 0xFF000000u) * yl[3] + (float)(q41 & 0xFF000000u) * yl[7];
            float d = (float)as_type<half>(b16[0]);
            float mn = (float)as_type<half>(b16[1]);
            sumf[row] += d
                * (acc.x + acc.y * (1.0f / 256.0f) + acc.z * (1.0f / 65536.0f)
                    + acc.w * (1.0f / 16777216.0f)) + mn * sumy;
        }
        yb += NSG * 8u * 32u;
    }
    GEMV_EPILOGUE_N(4u, nrows)
}

kernel void linear_q5_1(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q5_1_body<0, 1>(x, codes, dst, x, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q5_1_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4];
    linear_q5_1_body<1, 1>(x, codes, dst, res, p, 0.0f, false, gid, lane, 0, red);
}
kernel void linear_q5_1_ks(device const float*  x     [[buffer(0)]],
                       device const uchar*  codes [[buffer(1)]],
                       device const uchar*  scm   [[buffer(2)]],
                       device const uchar*  dd    [[buffer(3)]],
                       device float*        dst   [[buffer(4)]],
                       constant QLinParams& p     [[buffer(5)]],
                       uint gid  [[thread_position_in_grid]],
                       uint sgitg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q5_1_body<0, 4>(x, codes, dst, x, p, 0.0f, false, gid, lane, sgitg, red);
}
kernel void linear_q5_1_ks_add(device const float*  x     [[buffer(0)]],
                           device const uchar*  codes [[buffer(1)]],
                           device const uchar*  scm   [[buffer(2)]],
                           device const uchar*  dd    [[buffer(3)]],
                           device float*        dst   [[buffer(4)]],
                           device const float*  res   [[buffer(5)]],
                           constant QLinParams& p     [[buffer(6)]],
                           uint gid  [[thread_position_in_grid]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[4 * 4];
    linear_q5_1_body<1, 4>(x, codes, dst, res, p, 0.0f, false, gid, lane, sgitg, red);
}
