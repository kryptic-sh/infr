// ---- elementwise ----
kernel void advance_position_i32(device int* position [[buffer(0)]]) {
    position[0] += 1;
}

kernel void add_f32(device const float* a   [[buffer(0)]],
                    device const float* b   [[buffer(1)]],
                    device float*       dst [[buffer(2)]],
                    constant uint&      n   [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = a[gid] + b[gid];
}

// Broadcast bias add (Qwen2/2.5 q/k/v `Wx + b`): dst[i] = x[i] + bias[i % n] over `total = rows*n`
// elements. Params: n = bias length / row width, total = rows*n.
struct AddBiasParams { uint n; uint total; };
kernel void add_bias_f32(device const float* x    [[buffer(0)]],
                         device const float* bias [[buffer(1)]],
                         device float*       dst  [[buffer(2)]],
                         constant AddBiasParams& p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) dst[gid] = x[gid] + bias[gid % p.n];
}

// Broadcast multiply (diffusion-gemma router input scale): dst[i] = x[i] * vec[i % n] over
// `total = rows*n` elements. The multiplicative twin of `add_bias_f32`.
struct MulVecParams { uint n; uint total; };
kernel void mul_vec_f32(device const float* x    [[buffer(0)]],
                        device const float* vec_ [[buffer(1)]],
                        device float*       dst  [[buffer(2)]],
                        constant MulVecParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < p.total) dst[gid] = x[gid] * vec_[gid % p.n];
}

// Prism's block Walsh-Hadamard transform (Op::Hadamard): one 256-thread threadgroup per
// `block`-wide block, held whole in threadgroup memory. Forward: dst = H±·(signs ⊙ x); inverse:
// dst = signs ⊙ H±·x. The butterfly runs the stages and pairs in the order the op's doc fixes
// (the CPU backend's bits). The block is read before any of it is written, so dst may be x.
// HADAMARD_MAX_BLOCK is infr_core::graph::HADAMARD_MAX_BLOCK; the host refuses a wider block.
#define HADAMARD_MAX_BLOCK 4096
struct HadamardParams {
    uint n; uint block; uint inverse; uint blocks;
    uint perm_hd; uint perm_nk; uint perm_rep;
};
kernel void hadamard_f32(device const float* x     [[buffer(0)]],
                         device const float* signs [[buffer(1)]],
                         device float*       dst   [[buffer(2)]],
                         constant HadamardParams& p [[buffer(3)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint blk [[threadgroup_position_in_grid]]) {
    threadgroup float s[HADAMARD_MAX_BLOCK];
    if (blk >= p.blocks) return;
    uint base = blk * p.block;
    uint col = (blk % (p.n / p.block)) * p.block;
    for (uint i = tid; i < p.block; i += 256u) {
        uint c = col + i;
        float v;
        if (p.perm_hd == 0u) {
            v = x[base + i];
        } else {
            uint head = c / p.perm_hd;
            uint lane = c - head * p.perm_hd;
            uint k = head / p.perm_rep;
            uint r = head - k * p.perm_rep;
            v = x[base - col + (r * p.perm_nk + k) * p.perm_hd + lane];
        }
        s[i] = p.inverse != 0u ? v : v * signs[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_block = p.block / 2u;
    for (uint len = 1u; len < p.block; len *= 2u) {
        for (uint t = tid; t < half_block; t += 256u) {
            uint i = (t / len) * 2u * len + t % len;
            float a = s[i];
            float b = s[i + len];
            s[i] = a + b;
            s[i + len] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < p.block; i += 256u) {
        float v = s[i];
        dst[base + i] = p.inverse != 0u ? v * signs[col + i] : v;
    }
}

// Position-dependent attention temperature (Op::AttnTemp, llama.cpp's llm_graph_input_attn_temp):
// dst[r, c] = x[r, c] * (ln(floor((pos + r + offset) / floor_scale) + 1) * scale + 1) over
// `total = rows*n` elements. The quotient is an integer division (see the op's doc); a quotient
// of 0 is the factor 1 exactly, written out rather than left to `log(1.0f)` being exactly 0.
struct AttnTempParams { uint n; uint total; uint pos; uint floor_scale; float scale; uint offset; };
inline void attn_temp_f32_body(device const float* x,
                               device float* dst,
                               constant AttnTempParams& p,
                               uint pos_val,
                               uint gid) {
    if (gid >= p.total) return;
    uint k = (pos_val + gid / p.n + p.offset) / p.floor_scale;
    float t = k == 0u ? 1.0f : log(float(k) + 1.0f) * p.scale + 1.0f;
    dst[gid] = x[gid] * t;
}
kernel void attn_temp_f32(device const float* x   [[buffer(0)]],
                          device float*       dst [[buffer(1)]],
                          constant AttnTempParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    attn_temp_f32_body(x, dst, p, p.pos, gid);
}
kernel void attn_temp_f32_dyn(device const float* x    [[buffer(0)]],
                              device const int*   posb [[buffer(1)]],
                              device float*       dst  [[buffer(2)]],
                              constant AttnTempParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    attn_temp_f32_body(x, dst, p, (uint)posb[0], gid);
}

// LFM3 attention output gate (Op::HeadGate): one sigmoid per (row, head), `g` holding one logit
// per head, broadcast over the head's `head_dim` lanes.
struct HeadGateParams { uint n; uint head_dim; };
kernel void head_gate_f32(device const float* x   [[buffer(0)]],
                          device const float* g   [[buffer(1)]],
                          device float*       dst [[buffer(2)]],
                          constant HeadGateParams& p [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) dst[gid] = x[gid] / (1.0f + exp(-g[gid / p.head_dim]));
}

struct ScaleParams { float s; uint n; };
kernel void scale_f32(device const float* x   [[buffer(0)]],
                      device float*       dst [[buffer(1)]],
                      constant ScaleParams& p [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) dst[gid] = x[gid] * p.s;
}

struct SoftcapParams { float cap; uint n; };
kernel void softcap_f32(device const float* x   [[buffer(0)]],
                        device float*       dst [[buffer(1)]],
                        constant SoftcapParams& p [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) dst[gid] = p.cap * safe_tanh(x[gid] / p.cap);
}

// Unary elementwise activations (all in-place safe: each lane reads x[gid] before writing dst[gid]).
kernel void silu_f32(device const float* x   [[buffer(0)]],
                     device float*       dst [[buffer(1)]],
                     constant uint&      n   [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        float v = x[gid];
        dst[gid] = v / (1.0f + exp(-v));
    }
}

kernel void gelu_f32(device const float* x   [[buffer(0)]],
                     device float*       dst [[buffer(1)]],
                     constant uint&      n   [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        float v = x[gid];
        float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        dst[gid] = 0.5f * v * (1.0f + safe_tanh(inner));
    }
}

kernel void gelu_erf_f32(device const float* x   [[buffer(0)]],
                         device float*       dst [[buffer(1)]],
                         constant uint&      n   [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        dst[gid] = gelu_erf_eval(x[gid]);
    }
}

kernel void relu_squared_f32(device const float* x   [[buffer(0)]],
                             device float*       dst [[buffer(1)]],
                             constant uint&      n   [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        float r = max(x[gid], 0.0f);
        dst[gid] = r * r;
    }
}

// Accurate `expm1(z)` avoiding catastrophic cancellation near zero: degree-6 Horner Taylor
// polynomial for |z| <= 0.25 (< 5e-8 relative error) and `exp(z) - 1.0f` outside.
inline float xielu_expm1(float z) {
    if (abs(z) <= 0.25f) {
        return z * (1.0f + z * (0.5f + z * (0.16666667f + z * (0.041666668f
            + z * (0.008333334f + z * 0.0013888889f)))));
    }
    return exp(z) - 1.0f;
}

// Elementwise xIELU activation (Op::Xielu, apertus):
//   alpha_n = beta + softplus(alpha_n_raw), alpha_p = softplus(alpha_p_raw) precomputed on host.
struct XieluParams { uint n; float alpha_n; float alpha_p; float beta; float eps; };
kernel void xielu_f32(device const float*   x   [[buffer(0)]],
                      device float*         dst [[buffer(1)]],
                      constant XieluParams& p   [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) {
        float v = x[gid];
        if (v > 0.0f) {
            dst[gid] = p.alpha_p * v * v + p.beta * v;
        } else {
            float clamped = min(v, p.eps);
            dst[gid] = (xielu_expm1(clamped) - v) * p.alpha_n + p.beta * v;
        }
    }
}

// Per-token 8-bit absmax activation rounding (`Op::ActQuant`, BitNet b1.58):
//   amax  = max(max_i |x[r, i]|, 1e-5f)
//   scale = 127.0f / amax
//   dst[r, i] = clamp(rint(x[r, i] * scale), -128.0f, 127.0f) / scale
// Safe in-place (`dst == x`): `simd_max` / `threadgroup_barrier` completes all Pass 1 reads
// before Pass 2 writes, and each lane reads and writes its own strided indices.
struct ActQuantParams { uint rows; uint dim; };
kernel void act_quant_f32(device const float* x   [[buffer(0)]],
                          device float*       dst [[buffer(1)]],
                          constant ActQuantParams& p [[buffer(2)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float mx = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { mx = max(mx, abs(x[base + i])); }
    float amax = max(simd_max(mx), 1e-5f);
    float scale = 127.0f / amax;
    for (uint i = lane; i < p.dim; i += 32u) {
        float q = clamp(rint(x[base + i] * scale), -128.0f, 127.0f);
        dst[base + i] = q / scale;
    }
}

kernel void act_quant_wide_f32(device const float* x   [[buffer(0)]],
                               device float*       dst [[buffer(1)]],
                               constant ActQuantParams& p [[buffer(2)]],
                               uint tid  [[thread_position_in_threadgroup]],
                               uint row  [[threadgroup_position_in_grid]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float mx = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) { mx = max(mx, abs(x[base + i])); }
    mx = simd_max(mx);
    if (lane == 0u) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = max(
        max(max(red[0], red[1]), max(red[2], red[3])),
        max(max(red[4], red[5]), max(red[6], red[7]))
    );
    amax = max(amax, 1e-5f);
    float scale = 127.0f / amax;
    for (uint i = tid; i < p.dim; i += 256u) {
        float q = clamp(rint(x[base + i] * scale), -128.0f, 127.0f);
        dst[base + i] = q / scale;
    }
}

// ---- norms: one SIMD group (32 lanes) per normalized group. Lanes stride the group, `simd_sum`
// reduces the sum-of-squares, then all 32 write the scaled output in parallel. (Decode has rows=1,
// so the old one-thread-per-row kernel ran the whole reduction on a single thread — pathological.)
struct RmsParams { uint rows; uint dim; float eps; };
kernel void rmsnorm_f32(device const float* x   [[buffer(0)]],
                        device const float* w   [[buffer(1)]],
                        device float*       dst [[buffer(2)]],
                        constant RmsParams& p   [[buffer(3)]],
                        uint gid  [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { float v = x[base + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.dim;
    float s = 1.0f / sqrt(ss + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) dst[base + i] = x[base + i] * s * w[i];
}

// Fused residual add + RMSNorm (Op::RmsNormAdd): dst = (dst + rmsnorm(x, w)) * scale, dst
// in/out. Same 32-lane per-row shape and reduction as rmsnorm_f32; dst may alias x.
struct RmsAddParams { uint rows; uint dim; float eps; float scale; };
kernel void rmsnorm_add_f32(device const float* x   [[buffer(0)]],
                            device const float* w   [[buffer(1)]],
                            device float*       dst [[buffer(2)]],
                            constant RmsAddParams& p [[buffer(3)]],
                            uint gid  [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { float v = x[base + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.dim;
    float s = 1.0f / sqrt(ss + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
        float v = dst[base + i] + x[base + i] * s * w[i];
        dst[base + i] = (p.scale == 1.0f) ? v : v * p.scale;
    }
}

// Wide RMSNorm for decode and small batches (up to RMSNORM_WIDE_MAX_ROWS at wide dims):
// 8 simdgroups (256 threads) cooperate on each row.
// The 32-lane kernel is latency-bound on its dim/32 serial loads — ~20 us per launch at
// dim=1152 (the counter profiler's first catch: gemma decode fires 105 of these per token,
// 20% of its GPU time). Partials fold through threadgroup memory; every thread re-sums the 8
// partials to skip a second barrier.
kernel void rmsnorm_wide_f32(device const float* x   [[buffer(0)]],
                             device const float* w   [[buffer(1)]],
                             device float*       dst [[buffer(2)]],
                             constant RmsParams& p   [[buffer(3)]],
                             uint tid  [[thread_position_in_threadgroup]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = x[base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float s = 1.0f / sqrt(tot / (float)p.dim + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) dst[base + i] = x[base + i] * s * w[i];
}

// Wide RMSNorm with 16-byte loads/stores. Apple GPUs prefer the existing 256-thread
// launch width here: the float4 stream measured 23-43% faster at dim 2048..5376, while raising
// the threadgroup to Vulkan's 1024-thread form was slower. Host gating guarantees dim % 4 == 0,
// so every row base is naturally float4-aligned.
kernel void rmsnorm_vec4_f32(device const float4* x   [[buffer(0)]],
                             device const float4* w   [[buffer(1)]],
                             device float4*       dst [[buffer(2)]],
                             constant RmsParams& p    [[buffer(3)]],
                             uint tid  [[thread_position_in_threadgroup]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (row >= p.rows) return;
    uint n4 = p.dim / 4u;
    uint base = row * n4;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = x[base + i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float s = 1.0f / sqrt(tot / (float)p.dim + p.eps);
    for (uint i = tid; i < n4; i += 256u) dst[base + i] = x[base + i] * s * w[i];
}

// Mean-centred LayerNorm — llama.cpp's LLM_NORM (`ggml_norm`, then the weight multiply and bias
// add of `llm_graph_context::build_norm`):
//   mean = sum(x)/dim;  var = sum((x-mean)^2)/dim;  dst[i] = (x[i]-mean)*rsqrt(var+eps)*w[i]+b[i]
// `var` is the BIASED estimator (divided by dim, not dim-1) and `eps` sits INSIDE the sqrt, added
// to the variance — both read off `ggml_compute_forward_norm_f32`. One simdgroup per row like
// `rmsnorm_f32`, but TWO `simd_sum`s: the mean must land before any variance term can be formed.
// deepseek32's `indexer_k_norm` (`Op::LayerNorm`) is the only user — the family's one non-RMS norm.
kernel void layernorm_f32(device const float* x   [[buffer(0)]],
                          device const float* w   [[buffer(1)]],
                          device const float* b   [[buffer(2)]],
                          device float*       dst [[buffer(3)]],
                          constant RmsParams& p   [[buffer(4)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) sum += x[base + i];
    float mean = simd_sum(sum) / (float)p.dim;
    float vsum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { float d = x[base + i] - mean; vsum += d * d; }
    float s = 1.0f / sqrt(simd_sum(vsum) / (float)p.dim + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) dst[base + i] = (x[base + i] - mean) * s * w[i] + b[i];
}

// Row-wise softmax: dst[r,:] = softmax(x[r,:] * scale), one threadgroup (8 simdgroups) per row —
// diffusion-gemma's in-graph self-conditioning (see docs/models/diffusion-gemma.md and the
// reference's `dg_canvas_embed`). Same wide-launch shape as `rmsnorm_wide_f32` since the row width
// (vocab) is large. NOTE: unlike the rest of this backend, this kernel is UNVERIFIED on real
// Metal hardware (added blind, following the CPU/Vulkan implementations — see infr-vulkan's
// `softmax.comp` for the sibling shader this mirrors).
struct SoftmaxParams { uint rows; uint dim; float scale; uint has_scale_buf; };
kernel void softmax_wide_f32(device const float* x         [[buffer(0)]],
                             device const float* scale_buf [[buffer(1)]],
                             device float*       dst       [[buffer(2)]],
                             constant SoftmaxParams& p     [[buffer(3)]],
                             uint tid  [[thread_position_in_threadgroup]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float sc = (p.has_scale_buf != 0u) ? scale_buf[0] : p.scale;

    // row max (numerically stable exp)
    float m = -INFINITY;
    for (uint i = tid; i < p.dim; i += 256u) {
        m = max(m, x[base + i] * sc);
    }
    m = simd_max(m);
    if (lane == 0u) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m0 = max(max(max(red[0], red[1]), max(red[2], red[3])),
                   max(max(red[4], red[5]), max(red[6], red[7])));
    threadgroup_barrier(mem_flags::mem_threadgroup); // every thread read `red[]` before it's reused

    // row sum of exp(x*sc - m0)
    float s = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        s += exp(x[base + i] * sc - m0);
    }
    s = simd_sum(s);
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float inv = 1.0f / tot;

    for (uint i = tid; i < p.dim; i += 256u) {
        dst[base + i] = exp(x[base + i] * sc - m0) * inv;
    }
}

// per-head RMSNorm: one SIMD group (32 lanes) per (row, head), weight indexed within head_dim.
struct QkNormParams { uint rows; uint n_head; uint head_dim; float eps; uint x_stride; };
kernel void qknorm_f32(device const float* x   [[buffer(0)]],
                       device const float* w   [[buffer(1)]],
                       device float*       dst [[buffer(2)]],
                       constant QkNormParams& p [[buffer(3)]],
                       uint gid  [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint grp = gid / 32u;
    if (grp >= p.rows * p.n_head) return;
    uint r = grp / p.n_head;
    uint h = grp - r * p.n_head;
    uint dbase = grp * p.head_dim;
    ulong xbase = (p.x_stride > 0u)
        ? ((ulong)r * p.x_stride + (ulong)h * (p.x_stride / p.n_head))
        : (ulong)dbase;
    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) { float v = x[xbase + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.head_dim;
    float s = 1.0f / sqrt(ss + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) dst[dbase + i] = x[xbase + i] * s * w[i];
}

// WEIGHTLESS per-head RMSNorm (Op::QkNorm { weight: None }) — deepseek4's bare per-head
// `ggml_rms_norm` on Q, which has no `attn_q_norm` tensor to bind. Identical 32-lane reduction to
// qknorm_f32 above; a separate kernel rather than a `has_w` flag because Metal wants every declared
// buffer argument bound, and a dummy ones-vector is exactly the fake operand `weight: None` exists
// to avoid.
kernel void qknorm_nw_f32(device const float* x   [[buffer(0)]],
                          device float*       dst [[buffer(1)]],
                          constant QkNormParams& p [[buffer(2)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint grp = gid / 32u;
    if (grp >= p.rows * p.n_head) return;
    uint r = grp / p.n_head;
    uint h = grp - r * p.n_head;
    uint dbase = grp * p.head_dim;
    ulong xbase = (p.x_stride > 0u)
        ? ((ulong)r * p.x_stride + (ulong)h * (p.x_stride / p.n_head))
        : (ulong)dbase;
    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) { float v = x[xbase + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.head_dim;
    float s = 1.0f / sqrt(ss + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) dst[dbase + i] = x[xbase + i] * s;
}

// Qwen3.5 DeltaNet output normalization: per-head RMSNorm followed by an elementwise SiLU gate.
// This keeps qknorm_f32's exact 32-lane reduction and folds the dependent GatedAct dispatch into
// the store pass. x and dst may alias; simd_sum completes every lane's reads before stores begin.
kernel void gated_rmsnorm_f32(device const float* x    [[buffer(0)]],
                              device const float* w    [[buffer(1)]],
                              device const float* gate [[buffer(2)]],
                              device float*       dst  [[buffer(3)]],
                              constant QkNormParams& p [[buffer(4)]],
                              uint gid  [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint grp = gid / 32u;
    if (grp >= p.rows * p.n_head) return;
    uint base = grp * p.head_dim;
    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        float v = x[base + i];
        ss += v * v;
    }
    float s = 1.0f / sqrt(simd_sum(ss) / (float)p.head_dim + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) {
        uint at = base + i;
        float z = gate[at];
        float silu = z / (1.0f + exp(-z));
        dst[at] = x[at] * s * w[i] * silu;
    }
}

// Greedy argmax over `[rows, n]` logits → `rows` token ids (one 256-thread threadgroup per row,
// strided scan + threadgroup tree-reduce). Strict > keeps each lane's lowest index on ties and
// the reduce prefers the lower index on equal values, so the result is the lowest tied index,
// matching the host argmax, the split stages below and the Vulkan argmax.comp. Each id is written
// as a u32 bit-pattern into the f32 output slot — greedy decode reads back 4 bytes/row instead of
// the `[rows, vocab]` logits.
struct ArgmaxParams { uint n; uint rows; };
kernel void argmax_f32(device const float* logits [[buffer(0)]],
                       device uint*        out_id [[buffer(1)]],
                       constant ArgmaxParams& p   [[buffer(2)]],
                       uint t   [[thread_position_in_threadgroup]],
                       uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    device const float* row_logits = logits + (ulong)row * p.n;
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < p.n; i += 256u) {
        float v = row_logits[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    sval[t] = best;
    sidx[t] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float v = sval[t + s];
            uint i = sidx[t + s];
            if (v > sval[t] || (v == sval[t] && i < sidx[t])) {
                sval[t] = v;
                sidx[t] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) { out_id[row] = (sidx[0] == 0xFFFFFFFFu) ? 0u : sidx[0]; }
}

struct ArgmaxSplitParams { uint n; uint chunk; uint groups; uint rows; };
kernel void argmax_f32_stage1(device const float* logits [[buffer(0)]],
                              device float*       out_val [[buffer(1)]],
                              device uint*        out_idx [[buffer(2)]],
                              constant ArgmaxSplitParams& p [[buffer(3)]],
                              uint t  [[thread_position_in_threadgroup]],
                              uint tg [[threadgroup_position_in_grid]]) {
    uint row = tg / p.groups;
    uint group = tg % p.groups;
    if (row >= p.rows) return;
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    device const float* row_logits = logits + (ulong)row * p.n;
    uint base = group * p.chunk;
    uint end = min(base + p.chunk, p.n);
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = base + t; i < end; i += 256u) {
        float v = row_logits[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    sval[t] = best;
    sidx[t] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float v = sval[t + s];
            uint i = sidx[t + s];
            if (v > sval[t] || (v == sval[t] && i < sidx[t])) {
                sval[t] = v;
                sidx[t] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_val[tg] = sval[0];
        out_idx[tg] = (sidx[0] == 0xFFFFFFFFu) ? base : sidx[0];
    }
}

kernel void argmax_f32_stage2(device const float* values  [[buffer(0)]],
                              device const uint*  indices [[buffer(1)]],
                              device uint*        out_id  [[buffer(2)]],
                              constant ArgmaxParams& p    [[buffer(3)]],
                              uint t   [[thread_position_in_threadgroup]],
                              uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    ulong off = (ulong)row * p.n;
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < p.n; i += 256u) {
        float v = values[off + i];
        uint idx = indices[off + i];
        if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
    }
    sval[t] = best;
    sidx[t] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float v = sval[t + s];
            uint i = sidx[t + s];
            if (v > sval[t] || (v == sval[t] && i < sidx[t])) {
                sval[t] = v;
                sidx[t] = i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) { out_id[row] = (sidx[0] == 0xFFFFFFFFu) ? 0u : sidx[0]; }
}

// Online-softmax merge of two `(max, argmax, sum_exp)` triples into `(bv, bidx, bs)`.
// Handles empty lanes (`sum == 0.0f`) and `-INFINITY` values without `inf - inf` NaNs.
inline void argmax_prob_merge(thread float& bv,
                              thread uint& bidx,
                              thread float& bs,
                              float ov,
                              uint oidx,
                              float os) {
    if (os == 0.0f) return;
    if (bs == 0.0f) {
        bv = ov;
        bidx = oidx;
        bs = os;
        return;
    }
    if (ov > bv) {
        bs = bs * exp(bv - ov) + os;
        bv = ov;
        bidx = oidx;
    } else if (ov == bv) {
        if (oidx < bidx) bidx = oidx;
        bs += os;
    } else {
        bs += os * exp(ov - bv);
    }
}

// Fused single-row argmax + softmax top-1 probability (`Op::ArgmaxProb`):
// `out_id[0] = argmax(logits[0..n])` (lowest tied index), `out_prob[0] = 1 / sum_j exp(x[j]-max)`.
kernel void argmax_prob_f32(device const float* logits   [[buffer(0)]],
                            device uint*        out_id   [[buffer(1)]],
                            device float*       out_prob [[buffer(2)]],
                            constant ArgmaxParams& p     [[buffer(3)]],
                            uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float ssum[256];
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float sum = 0.0f;
    for (uint i = t; i < p.n; i += 256u) {
        argmax_prob_merge(best, bi, sum, logits[i], i, 1.0f);
    }
    sval[t] = best;
    sidx[t] = bi;
    ssum[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float bv = sval[t];
            uint bidx = sidx[t];
            float bs = ssum[t];
            argmax_prob_merge(bv, bidx, bs, sval[t + s], sidx[t + s], ssum[t + s]);
            sval[t] = bv;
            sidx[t] = bidx;
            ssum[t] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_id[0] = (sidx[0] == 0xFFFFFFFFu) ? 0u : sidx[0];
        out_prob[0] = (ssum[0] > 0.0f) ? (1.0f / ssum[0]) : 0.0f;
    }
}

kernel void argmax_prob_f32_stage1(device const float* logits  [[buffer(0)]],
                                   device float*       out_val [[buffer(1)]],
                                   device uint*        out_idx [[buffer(2)]],
                                   device float*       out_sum [[buffer(3)]],
                                   constant ArgmaxSplitParams& p [[buffer(4)]],
                                   uint t     [[thread_position_in_threadgroup]],
                                   uint group [[threadgroup_position_in_grid]]) {
    if (group >= p.groups) return;
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float ssum[256];
    uint base = group * p.chunk;
    uint end = min(base + p.chunk, p.n);
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float sum = 0.0f;
    for (uint i = base + t; i < end; i += 256u) {
        argmax_prob_merge(best, bi, sum, logits[i], i, 1.0f);
    }
    sval[t] = best;
    sidx[t] = bi;
    ssum[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float bv = sval[t];
            uint bidx = sidx[t];
            float bs = ssum[t];
            argmax_prob_merge(bv, bidx, bs, sval[t + s], sidx[t + s], ssum[t + s]);
            sval[t] = bv;
            sidx[t] = bidx;
            ssum[t] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_val[group] = sval[0];
        out_idx[group] = (sidx[0] == 0xFFFFFFFFu) ? base : sidx[0];
        out_sum[group] = ssum[0];
    }
}

kernel void argmax_prob_f32_stage2(device const float* values   [[buffer(0)]],
                                   device const uint*  indices  [[buffer(1)]],
                                   device const float* sums     [[buffer(2)]],
                                   device uint*        out_id   [[buffer(3)]],
                                   device float*       out_prob [[buffer(4)]],
                                   constant ArgmaxParams& p     [[buffer(5)]],
                                   uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float ssum[256];
    float best = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    float sum = 0.0f;
    for (uint i = t; i < p.n; i += 256u) {
        argmax_prob_merge(best, bi, sum, values[i], indices[i], sums[i]);
    }
    sval[t] = best;
    sidx[t] = bi;
    ssum[t] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s /= 2u) {
        if (t < s) {
            float bv = sval[t];
            uint bidx = sidx[t];
            float bs = ssum[t];
            argmax_prob_merge(bv, bidx, bs, sval[t + s], sidx[t + s], ssum[t + s]);
            sval[t] = bv;
            sidx[t] = bidx;
            ssum[t] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        out_id[0] = (sidx[0] == 0xFFFFFFFFu) ? 0u : sidx[0];
        out_prob[0] = (ssum[0] > 0.0f) ? (1.0f / ssum[0]) : 0.0f;
    }
}

// GPU stochastic sampling over VOCAB-scale logits (Op::Sample): temperature + top-k + top-p,
// the same order of operations as the host `sample_logits` (infr-cpu's Op::Sample arm), and the
// same ranking: descending by logit, exact ties to the lower token index. A sampled request
// draws from the same distribution as the host, but the shader's `exp` is not the host's
// `math::exp`, so a `u` near a CDF boundary can land on a neighbouring token: a seed need not
// reproduce the host's tokens.
//
// Correctness-first single-threadgroup version (this is the reference backend): `top_k` (bounded
// 2..=64 by the caller) selection is done via `top_k` sequential parallel-max reductions (each an
// argmax_f32-shaped strided-scan + threadgroup tree-reduce), skipping indices already selected in
// earlier rounds — descending order falls out for free since round `j` finds the (j+1)-th largest.
// This re-scans the `n` logits `top_k` times instead of Vulkan's one-pass radix select; fine for a
// per-token decode op where correctness, not throughput, is the bar. Phase 2 (single lane) mirrors
// the host: raw-prob nucleus (top-p) cutoff over the selected set, softmax(temp) over the kept
// prefix, inverse-CDF walk with `u`.
#define SAMPLE_KMAX 64u
struct SampleParams { uint n; uint top_k; float temp; float top_p; float min_p; };
inline void sample_f32_finish(float uniform,
                              device uint* out_id,
                              constant SampleParams& p,
                              uint k,
                              threadgroup float* gval,
                              threadgroup uint* gidx) {
    float maxl = gval[0];
    uint cutoff = k;
    if (p.top_p < 1.0f) {
        float sum_raw = 0.0f;
        for (uint j = 0u; j < k; j++) {
            sum_raw += exp(gval[j] - maxl);
        }
        float cum = 0.0f;
        for (uint j = 0u; j < k; j++) {
            cum += exp(gval[j] - maxl) / sum_raw;
            if (cum >= p.top_p) { cutoff = j + 1u; break; }
        }
    }
    if (p.min_p > 0.0f) {
        float min_logit = min(maxl + log(p.min_p), maxl);
        for (uint j = 1u; j < cutoff; j++) {
            if (gval[j] < min_logit) { cutoff = j; break; }
        }
    }
    float total = 0.0f;
    for (uint j = 0u; j < cutoff; j++) {
        float pr = exp((gval[j] - maxl) / p.temp);
        gval[j] = pr;
        total += pr;
    }
    float r = uniform * total;
    uint tok = gidx[cutoff - 1u];
    float acc = 0.0f;
    for (uint j = 0u; j < cutoff; j++) {
        acc += gval[j];
        if (r <= acc) { tok = gidx[j]; break; }
    }
    out_id[0] = tok;
}

inline void sample_f32_impl(device const float* logits,
                            float uniform,
                            device uint* out_id,
                            constant SampleParams& p,
                            uint t,
                            threadgroup float* sval,
                            threadgroup uint* sidx,
                            threadgroup float* gval,
                            threadgroup uint* gidx) {
    // Clamp like the host (`k = top_k.min(logits.len())`) — defensive against a vocab smaller
    // than top_k; never triggers in practice (vocab >> 64).
    uint k = min(p.top_k, p.n);
    k = min(k, SAMPLE_KMAX);
    for (uint iter = 0u; iter < k; iter++) {
        float best = -1e30f;
        uint bi = 0u;
        for (uint i = t; i < p.n; i += 256u) {
            bool used = false;
            for (uint j = 0u; j < iter; j++) {
                if (gidx[j] == i) { used = true; break; }
            }
            if (!used && logits[i] > best) { best = logits[i]; bi = i; }
        }
        sval[t] = best;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s /= 2u) {
            if (t < s) {
                float v = sval[t + s];
                uint i = sidx[t + s];
                if (v > sval[t] || (v == sval[t] && i < sidx[t])) {
                    sval[t] = v;
                    sidx[t] = i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            gval[iter] = sval[0];
            gidx[iter] = sidx[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Phase 2 (single lane): raw-prob nucleus cutoff, softmax(temp), inverse-CDF sample.
    if (t == 0u) {
        sample_f32_finish(uniform, out_id, p, k, gval, gidx);
    }
}

kernel void sample_f32(device const float* logits [[buffer(0)]],
                       device const float* u_buf  [[buffer(1)]],
                       device uint*        out_id [[buffer(2)]],
                       constant SampleParams& p    [[buffer(3)]],
                       uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float gval[SAMPLE_KMAX];
    threadgroup uint  gidx[SAMPLE_KMAX];
    sample_f32_impl(logits, u_buf[0], out_id, p, t, sval, sidx, gval, gidx);
}

// Record-once decode variant: params are fixed in the tape, while the bound position and the
// runner's 64-slot uniform ring change per token.
kernel void sample_f32_dyn(device const float* logits    [[buffer(0)]],
                           device const float* u_buf     [[buffer(1)]],
                           device const int*   positions [[buffer(2)]],
                           device uint*        out_id    [[buffer(3)]],
                           constant SampleParams& p       [[buffer(4)]],
                           uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float gval[SAMPLE_KMAX];
    threadgroup uint  gidx[SAMPLE_KMAX];
    sample_f32_impl(
        logits, u_buf[(uint)positions[0] & 63u], out_id, p, t, sval, sidx, gval, gidx
    );
}

struct SampleSplitParams { uint n; uint top_k; uint chunk; };
kernel void sample_f32_stage1(device const float* logits [[buffer(0)]],
                              device float*       out_val [[buffer(1)]],
                              device uint*        out_idx [[buffer(2)]],
                              constant SampleSplitParams& p [[buffer(3)]],
                              uint t [[thread_position_in_threadgroup]],
                              uint group [[threadgroup_position_in_grid]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    uint base = group * p.chunk;
    uint end = min(base + p.chunk, p.n);
    uint k = min(p.top_k, SAMPLE_KMAX);
    // A 4K chunk gives each lane at most 16 strided logits. Once a lane wins a reduction,
    // remember that local slot directly instead of comparing every logit with all prior winners.
    uint used_mask = 0u;
    for (uint iter = 0u; iter < k; iter++) {
        float best = -INFINITY;
        uint bi = base;
        uint slot = 0u;
        for (uint i = base + t; i < end; i += 256u, slot++) {
            float v = logits[i];
            if ((used_mask & (1u << slot)) == 0u &&
                (v > best || (v == best && i < bi))) {
                best = v;
                bi = i;
            }
        }
        sval[t] = best;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s /= 2u) {
            if (t < s) {
                float v = sval[t + s];
                uint i = sidx[t + s];
                if (v > sval[t] || (v == sval[t] && i < sidx[t])) {
                    sval[t] = v;
                    sidx[t] = i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint winner = sidx[0];
        uint lane_base = base + t;
        if (winner >= lane_base && winner < end) {
            uint delta = winner - lane_base;
            if (delta % 256u == 0u) {
                uint slot = delta / 256u;
                used_mask |= 1u << slot;
            }
        }
        if (t == 0u) {
            uint out = group * k + iter;
            out_val[out] = sval[0];
            out_idx[out] = sidx[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void sample_f32_stage2_impl(device const float* values,
                                   device const uint* indices,
                                   float uniform,
                                   device uint* out_id,
                                   constant SampleParams& p,
                                   uint t,
                                   threadgroup float* sval,
                                   threadgroup uint* sidx,
                                   threadgroup float* gval,
                                   threadgroup uint* gidx,
                                   threadgroup uint* gslot) {
    uint k = min(min(p.top_k, p.n), SAMPLE_KMAX);
    for (uint iter = 0u; iter < k; iter++) {
        float best = -INFINITY;
        uint bi = 0u;
        for (uint i = t; i < p.n; i += 256u) {
            bool used = false;
            for (uint j = 0u; j < iter; j++) {
                if (gslot[j] == i) { used = true; break; }
            }
            float v = values[i];
            uint idx = indices[i];
            if (!used && (v > best || (v == best && idx < indices[bi]))) {
                best = v;
                bi = i;
            }
        }
        sval[t] = best;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s /= 2u) {
            if (t < s) {
                float v = sval[t + s];
                uint slot = sidx[t + s];
                if (v > sval[t] || (v == sval[t] && indices[slot] < indices[sidx[t]])) {
                    sval[t] = v;
                    sidx[t] = slot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            uint slot = sidx[0];
            gval[iter] = sval[0];
            gidx[iter] = indices[slot];
            gslot[iter] = slot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) {
        sample_f32_finish(uniform, out_id, p, k, gval, gidx);
    }
}

kernel void sample_f32_stage2(device const float* values [[buffer(0)]],
                              device const uint*  indices [[buffer(1)]],
                              device const float* u_buf   [[buffer(2)]],
                              device uint*        out_id  [[buffer(3)]],
                              constant SampleParams& p    [[buffer(4)]],
                              uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float gval[SAMPLE_KMAX];
    threadgroup uint  gidx[SAMPLE_KMAX];
    threadgroup uint  gslot[SAMPLE_KMAX];
    sample_f32_stage2_impl(
        values, indices, u_buf[0], out_id, p, t, sval, sidx, gval, gidx, gslot
    );
}

kernel void sample_f32_stage2_dyn(device const float* values    [[buffer(0)]],
                                  device const uint*  indices   [[buffer(1)]],
                                  device const float* u_buf     [[buffer(2)]],
                                  device const int*   positions [[buffer(3)]],
                                  device uint*        out_id    [[buffer(4)]],
                                  constant SampleParams& p      [[buffer(5)]],
                                  uint t [[thread_position_in_threadgroup]]) {
    threadgroup float sval[256];
    threadgroup uint  sidx[256];
    threadgroup float gval[SAMPLE_KMAX];
    threadgroup uint  gidx[SAMPLE_KMAX];
    threadgroup uint  gslot[SAMPLE_KMAX];
    sample_f32_stage2_impl(
        values, indices, u_buf[(uint)positions[0] & 63u], out_id, p,
        t, sval, sidx, gval, gidx, gslot
    );
}

// DiffusionGemma entropy-bound sampler reduction (`Op::EbSample`), mirroring
// `infr-vulkan/shaders/dg_eb_sample.comp`: one 256-thread (8-simdgroup) threadgroup per canvas
// row makes ONE coalesced pass over the row's `dim` logits plus a short rescan of only the chunk
// the CDF draw lands on, so only `[rows]`-sized argmax, entropy, sampled-id and row `max`/`Z`
// outputs read back instead of `[rows, dim]` logits. `draws` holds `u[0..rows]` followed by
// `temp_inv` at `draws[rows]`.
//
// Mirrors `eb_sample_row`'s math:
//   1. chunk scan: each simdgroup owns `EB_SG` chunks; the 32 lanes stride a chunk by the
//      simdgroup width (coalesced) and keep a running `(max, sum_e, sum_ez)` online, rescaling
//      when a larger logit arrives, plus the chunk's lowest-index argmax; `simd_max`, `simd_min`
//      and `simd_sum` reduce the chunk to `(m_c, z_c, s_c, argmax_c)`.
//   2. combine: `m = max_c m_c`, lowest-index argmax across chunks, then
//      `Z = sum exp(m_c - m)*z_c` and `S = sum exp(m_c - m)*(s_c + (m_c - m)*z_c)`;
//      `entropy = ln(Z) - S/Z`, the host's `-sum p*ln p` rearranged (see
//      docs/models/diffusion-gemma.md). The row's `max` and `Z` are written out too (`max_z`,
//      `z_sum`) — the statistics `infr_core::sampling::eb_sample_row_stats` defines for
//      `Op::EbSample`'s optional outputs and the fused-softmax op reads.
//   3. CDF walk in fixed chunk order: `target = u[row]*Z`, thread 0 finds the first chunk whose
//      rescaled chunk sum reaches `target` (the cumsum order matches the host's serial walk over
//      the 256 chunks); the threadgroup then rescans that chunk in index order (contiguous
//      sub-blocks summed, thread 0 picks the crossing sub-block, its owner pins the exact
//      element).
//
// The rescale-by-`exp(m_c - m)` step changes the rounding of `Z` and of the per-chunk cumsums
// relative to the old three-pass scan (which summed each chunk's `exp(z - m)` directly at the
// global max), so a draw landing within a rounding error of a CDF boundary can move. `Z` agrees
// with the host's serial index-order f32 sum to a rounding error, not bit for bit; `m` is
// bit-identical to the host's only while every scaled logit is above the `-1e30` lane-max
// sentinel (the host seeds its max with `NEG_INFINITY`).
constant constexpr uint EB_WG_X = 256u;
// Apple's simdgroup width = the chunks each simdgroup owns, so EB_WARPS simdgroups cover the row;
// the executor's `eb_sample_tier` refuses this kernel on a pipeline whose `threadExecutionWidth`
// is not 32.
constant constexpr uint EB_SG = 32u;
constant constexpr uint EB_WARPS = EB_WG_X / EB_SG;

struct EbSampleParams { uint rows; uint dim; };
kernel void dg_eb_sample(device const float* logits     [[buffer(0)]],
                         device const float* draws      [[buffer(1)]],
                         device uint*        argmax_id  [[buffer(2)]],
                         device float*       entropy    [[buffer(3)]],
                         device uint*        sampled_id [[buffer(4)]],
                         device float*       max_z      [[buffer(5)]],
                         device float*       z_sum      [[buffer(6)]],
                         constant EbSampleParams& p     [[buffer(7)]],
                         uint t    [[thread_position_in_threadgroup]],
                         uint row  [[threadgroup_position_in_grid]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows || p.dim == 0u) return;
    uint dim = p.dim;
    device const float* row_logits = logits + (ulong)row * dim;
    float temp_inv = draws[p.rows];

    threadgroup float chunk_m[EB_WG_X];
    threadgroup float chunk_z[EB_WG_X];
    threadgroup float chunk_s[EB_WG_X];
    threadgroup uint  chunk_i[EB_WG_X];
    threadgroup float sh_m;
    threadgroup float sh_target;
    threadgroup uint  sh_sel;
    threadgroup float sh_running;

    uint csz = (dim + EB_WG_X - 1u) / EB_WG_X;

    // ── Pass 1: one coalesced scan over the EB_WG_X contiguous chunks ────────────────────────
    // Each simdgroup owns EB_SG chunks: lane `lane` strides a chunk by the simdgroup width, so the
    // loads are contiguous and coalesced, and the chunk's online (max, sum_e, sum_ez) and
    // lowest-index argmax are reduced across the simdgroup. Chunk index `c = iter*EB_WARPS + sg`
    // keeps the threadgroup arrays in vocab (chunk) order for the CDF walk below.
    for (uint iter = 0u; iter < EB_SG; iter++) {
        uint c = iter * EB_WARPS + sg;
        uint cc0 = min(c * csz, dim);
        uint cc1 = min(cc0 + csz, dim);
        uint start = cc0 + lane;
        float lmc = -1e30f; // sentinel below any real logit (matches the Vulkan kernel)
        float lzc = 0.0f;
        float lsz = 0.0f;
        uint lci = (start < cc1) ? start : dim;
        for (uint i = start; i < cc1; i += EB_SG) {
            float z = row_logits[i] * temp_inv;
            if (z > lmc) {
                float d = lmc - z; // shift from the old lane max to this one; <= 0
                float scale = exp(d); // 0 on the first logit; rescales the old sums
                float zold = lzc;
                lzc = zold * scale + 1.0f;
                lsz = scale * (lsz + d * zold);
                lmc = z;
                lci = i;
            } else {
                float e = exp(z - lmc);
                lzc += e;
                lsz += e * (z - lmc);
            }
        }
        float M = simd_max(lmc);
        uint cand = (lmc == M) ? lci : 0xFFFFFFFFu;
        uint best = simd_min(cand);
        float zs = 0.0f;
        float ss = 0.0f;
        if (lzc > 0.0f) {
            float d = lmc - M;
            float scale = exp(d);
            zs = scale * lzc;
            ss = scale * (lsz + d * lzc);
        }
        float cz = simd_sum(zs);
        float cs = simd_sum(ss);
        if (lane == 0u) {
            chunk_m[c] = M;
            chunk_i[c] = best;
            chunk_z[c] = cz;
            chunk_s[c] = cs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Combine: row max + lowest-index argmax over the chunks ───────────────────────────────
    if (t == 0u) {
        float m = -1e30f;
        uint ai = dim;
        for (uint c = 0u; c < EB_WG_X; c++) {
            float cm = chunk_m[c];
            uint ci = chunk_i[c];
            if (cm > m || (cm == m && ci < ai)) {
                m = cm;
                ai = ci;
            }
        }
        sh_m = m;
        argmax_id[row] = ai;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sh_m;

    // Rescale each chunk's sums to the row max; an empty chunk contributes nothing (zc == 0).
    float cz = 0.0f;
    float cs = 0.0f;
    {
        float zc = chunk_z[t];
        if (zc > 0.0f) {
            float d = chunk_m[t] - m;
            float scale = exp(d);
            cz = scale * zc;
            cs = scale * (chunk_s[t] + d * zc);
        }
    }
    chunk_z[t] = cz; // reused as the scaled chunk contribution to Z (the CDF walk's chunk sum)
    chunk_s[t] = cs; // scaled chunk contribution to S
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Row totals + CDF chunk choice (fixed chunk order) ───────────────────────────────────
    if (t == 0u) {
        float ztot = 0.0f;
        float stot = 0.0f;
        for (uint b = 0u; b < EB_WG_X; b++) {
            ztot += chunk_z[b];
            stot += chunk_s[b];
        }
        entropy[row] = log(ztot) - stot / ztot;
        max_z[row] = m;
        z_sum[row] = ztot;
        float target = draws[row] * ztot;
        sh_target = target;
        float running = 0.0f;
        uint sel = EB_WG_X; // sentinel: no chunk reached target -> fall back to dim - 1u
        float sel_running = 0.0f;
        for (uint b = 0u; b < EB_WG_X; b++) {
            float nxt = running + chunk_z[b];
            if (nxt >= target) {
                sel = b;
                sel_running = running;
                break;
            }
            running = nxt;
        }
        sh_sel = sel;
        sh_running = sel_running;
        if (sel == EB_WG_X) {
            sampled_id[row] = dim - 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sel = sh_sel;
    float base_cum = sh_running;
    if (sel == EB_WG_X) {
        return;
    }

    // ── Pass 2: rescan ONLY the selected chunk, in index order, across all threads ───────────
    // Thread t sums its contiguous sub-block of the chunk; thread 0 walks the sub-block sums to
    // find the crossing sub-block, then its owner thread pins the exact element.
    uint c0 = sel * csz;
    uint c1 = min(c0 + csz, dim);
    uint bs = (csz + EB_WG_X - 1u) / EB_WG_X;
    uint b0 = min(c0 + t * bs, c1);
    uint b1 = min(b0 + bs, c1);
    float local = 0.0f;
    for (uint i = b0; i < b1; i++) {
        float z = row_logits[i] * temp_inv;
        local += exp(z - m);
    }
    chunk_z[t] = local; // reuse the chunk array for the sub-block sums
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u) {
        float target = sh_target;
        float run = 0.0f;
        uint sub = EB_WG_X;
        float sub_base = base_cum;
        uint last = EB_WG_X;
        float last_base = base_cum;
        for (uint b = 0u; b < EB_WG_X; b++) {
            float nxt = run + chunk_z[b];
            if (chunk_z[b] > 0.0f) {
                last = b;
                last_base = base_cum + run;
            }
            if (base_cum + nxt >= target) {
                sub = b;
                sub_base = base_cum + run;
                break;
            }
            run = nxt;
        }
        if (sub == EB_WG_X && last != EB_WG_X) {
            // The sub-block sums are re-summed directly while the chunk total came from the
            // rescaled online reduction, so rounding can leave `target` just past the last
            // sub-block; fall back inside the selected chunk to its last nonzero sub-block so the
            // owner lands on the chunk's last nonzero-probability token.
            sub = last;
            sub_base = last_base;
        }
        sh_sel = sub;
        sh_running = sub_base;
        if (sub == EB_WG_X) {
            sampled_id[row] = dim - 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sub = sh_sel;
    if (sub == EB_WG_X) {
        return;
    }
    float sub_base = sh_running;
    if (t == sub) {
        uint sb0 = min(c0 + sub * bs, c1);
        uint sb1 = min(sb0 + bs, c1);
        float target = sh_target;
        float cum = 0.0f;
        // Fallback within the sub-block: if a driver ever reassociates `cum` below the
        // sub-block's sum, land on its last nonzero-probability token rather than `dim - 1u`.
        uint chosen = sb0;
        for (uint i = sb0; i < sb1; i++) {
            float z = row_logits[i] * temp_inv;
            float e = exp(z - m);
            cum += e;
            if (e > 0.0f) {
                chosen = i;
            }
            if (sub_base + cum >= target) {
                chosen = i;
                break;
            }
        }
        sampled_id[row] = chosen;
    }
}

// ---- DeepSeek V4 Sinkhorn hyper-connections (`Op::HyperConnectMix` / `Pre` / `Post`).
//
// Ports of the Vulkan `hyper_mix.comp`, `hyper_pre.comp` and `hyper_post.comp` — same arithmetic,
// same loop structure, same accumulation orders. See `Op::HyperConnectMix`'s doc for the contract;
// the details that still RUN when got wrong (comb's `dst + hc*src` index, the asymmetric iteration
// count, the four eps sites, pre's `+eps` vs post's `x2`) are pinned by `infr-llama`'s
// `hyper_connect_*` tests against a from-definition reference.
//
// Must equal `infr_core::graph::HYPER_CONNECT_MAX_MULT`; the host refuses a wider `hc` before
// encoding, which is the only thing keeping `m` in range.
constant constexpr uint HC_MAX = 8u;

struct HyperMixParams {
    uint  rows;
    uint  hc;
    uint  mix_dim;   // (2 + hc)*hc for the wrapping form, hc for the head form
    float eps;
    uint  n_iter;
};

// The gate + Sinkhorn body, shared by both entry points. `post`/`comb` are null in the head form
// (`build_hc_head`), whose `mixes` is the `pre` chunk alone read at the SAME indices.
static inline void hyper_mix_one(device const float* mixes,
                                 device const float* scl,
                                 device const float* bse,
                                 device float*       pre,
                                 device float*       post,
                                 device float*       comb,
                                 constant HyperMixParams& p,
                                 uint t) {
    if (t >= p.rows) return;
    uint hc = p.hc;
    uint mb = t * p.mix_dim;

    for (uint h = 0u; h < hc; ++h) {
        float z = mixes[mb + h] * scl[0] + bse[h];
        // sigmoid then + eps — the fourth eps site, distinct from Sinkhorn's three.
        pre[t*hc + h] = 1.0f / (1.0f + exp(-z)) + p.eps;
    }
    if (comb == nullptr) return;

    for (uint h = 0u; h < hc; ++h) {
        float z = mixes[mb + hc + h] * scl[1] + bse[hc + h];
        // sigmoid then x2 — NOT + eps. Adjacent chunk of the same tensor, different tail.
        post[t*hc + h] = 2.0f / (1.0f + exp(-z));
    }

    float m[HC_MAX*HC_MAX];
    uint n = hc*hc;
    for (uint i = 0u; i < n; ++i) {
        // comb's chunk starts at 2*hc and `dst` is its FAST axis (`dst + hc*src`).
        m[i] = mixes[mb + 2u*hc + i] * scl[2] + bse[2u*hc + i];
    }
    // Softmax over dst (a contiguous run of hc per src column), then the post-softmax + eps.
    for (uint src = 0u; src < hc; ++src) {
        uint o = src*hc;
        float mx = m[o];
        for (uint d = 1u; d < hc; ++d) { mx = max(mx, m[o + d]); }
        float s = 0.0f;
        for (uint d = 0u; d < hc; ++d) { m[o + d] = exp(m[o + d] - mx); s += m[o + d]; }
        for (uint d = 0u; d < hc; ++d) { m[o + d] = m[o + d] / s + p.eps; }
    }
    // The ASYMMETRIC loop: `n_iter` normalisations over src, `n_iter - 1` over dst, starting AND
    // ending with an over-src one (`it > 0` reproduces the reference's `for (i = 1; i < n_iter)`).
    for (uint it = 0u; it < p.n_iter; ++it) {
        if (it > 0u) {
            for (uint src = 0u; src < hc; ++src) {
                uint o = src*hc;
                float s = 0.0f;
                for (uint d = 0u; d < hc; ++d) { s += m[o + d]; }
                s += p.eps;
                for (uint d = 0u; d < hc; ++d) { m[o + d] /= s; }
            }
        }
        for (uint d = 0u; d < hc; ++d) {
            float s = 0.0f;
            for (uint src = 0u; src < hc; ++src) { s += m[d + hc*src]; }
            s += p.eps;
            for (uint src = 0u; src < hc; ++src) { m[d + hc*src] /= s; }
        }
    }
    for (uint i = 0u; i < n; ++i) { comb[t*n + i] = m[i]; }
}

// `build_hc_head`'s form: `pre` only.
kernel void hyper_mix_f32(device const float* mixes [[buffer(0)]],
                          device const float* scl   [[buffer(1)]],
                          device const float* bse   [[buffer(2)]],
                          device float*       pre   [[buffer(3)]],
                          constant HyperMixParams& p [[buffer(4)]],
                          uint t [[thread_position_in_grid]]) {
    hyper_mix_one(mixes, scl, bse, pre, nullptr, nullptr, p, t);
}

// The sublayer-wrapping form: `pre`, `post` and the Sinkhorn-normalised `comb`.
kernel void hyper_mix_gates_f32(device const float* mixes [[buffer(0)]],
                                device const float* scl   [[buffer(1)]],
                                device const float* bse   [[buffer(2)]],
                                device float*       pre   [[buffer(3)]],
                                device float*       post  [[buffer(4)]],
                                device float*       comb  [[buffer(5)]],
                                constant HyperMixParams& p [[buffer(6)]],
                                uint t [[thread_position_in_grid]]) {
    hyper_mix_one(mixes, scl, bse, pre, post, comb, p, t);
}

struct HyperConnParams { uint hc; uint n_embd; uint total; };

// `Op::HyperConnectPre`: dst[t, i] = sum_h x[t, h, i] * w[t, h], h ASCENDING. One thread per
// output element.
kernel void hyper_pre_f32(device const float* x   [[buffer(0)]],
                          device const float* w   [[buffer(1)]],
                          device float*       dst [[buffer(2)]],
                          constant HyperConnParams& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint t = i / p.n_embd;
    uint e = i - t*p.n_embd;
    float acc = 0.0f;
    for (uint h = 0u; h < p.hc; ++h) {
        acc = fma(x[(t*p.hc + h)*p.n_embd + e], w[t*p.hc + h], acc);
    }
    dst[i] = acc;
}

// `Op::HyperConnectPost`: dst[t, d, i] = x[t,i]*post[t,d] + sum_src res[t,src,i]*comb[t, d+hc*src].
// One thread per output element.
kernel void hyper_post_f32(device const float* x    [[buffer(0)]],
                           device const float* res  [[buffer(1)]],
                           device const float* post [[buffer(2)]],
                           device const float* comb [[buffer(3)]],
                           device float*       dst  [[buffer(4)]],
                           constant HyperConnParams& p [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint r = i / p.n_embd;          // t*hc + d
    uint e = i - r*p.n_embd;
    uint t = r / p.hc;
    uint d = r - t*p.hc;
    float acc = x[t*p.n_embd + e] * post[t*p.hc + d];
    for (uint src = 0u; src < p.hc; ++src) {
        acc = fma(res[(t*p.hc + src)*p.n_embd + e], comb[t*p.hc*p.hc + d + p.hc*src], acc);
    }
    dst[i] = acc;
}

// Comb-free independent hyper-connection mixing coefficients (`Op::HyperConnectMixIndep`,
// hy_v4 / hy_v4_flash): one thread per `(t, h)` pair.
struct HyperMixIndepParams { uint hc; uint total; float eps; float magnitude; };
kernel void hyper_mix_indep_f32(device const float* mixes [[buffer(0)]],
                                device const float* scl   [[buffer(1)]],
                                device const float* bse   [[buffer(2)]],
                                device float*       pre   [[buffer(3)]],
                                device float*       post  [[buffer(4)]],
                                constant HyperMixIndepParams& p [[buffer(5)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint t = i / p.hc;
    uint h = i - t * p.hc;
    uint mb = t * (2u * p.hc);
    float z_pre = mixes[mb + h] * scl[0] + bse[h];
    pre[i] = 1.0f / (1.0f + exp(-z_pre)) + p.eps;
    float z_post = mixes[mb + p.hc + h] * scl[1] + bse[p.hc + h];
    post[i] = (1.0f / (1.0f + exp(-z_post))) * p.magnitude + p.eps;
}

// Comb-free independent hyper-connection re-expansion (`Op::HyperConnectPostIndep`,
// hy_v4 / hy_v4_flash): dst[t, d, i] = residual[t, d, i] + x[t, i] * post[t, d].
// In-place safe when `dst == res`.
kernel void hyper_post_indep_f32(device const float* x    [[buffer(0)]],
                                 device const float* res  [[buffer(1)]],
                                 device const float* post [[buffer(2)]],
                                 device float*       dst  [[buffer(3)]],
                                 constant HyperConnParams& p [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint r = i / p.n_embd;
    uint e = i - r * p.n_embd;
    uint t = r / p.hc;
    dst[i] = res[i] + x[t * p.n_embd + e] * post[r];
}

// Elementwise gated hyper-connection stream collapse (`Op::HyperConnectPreGated`, qwen4exp):
// dst[t, i] = (1 / hc) * sum_{h=0..hc-1} x[t, h, i] * sigmoid(gate[t, h, i]).
struct HyperPreGatedParams { uint hc; uint n_embd; uint total; float inv_hc; };
kernel void hyper_pre_gated_f32(device const float* x    [[buffer(0)]],
                                device const float* gate [[buffer(1)]],
                                device float*       dst  [[buffer(2)]],
                                constant HyperPreGatedParams& p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint t = i / p.n_embd;
    uint e = i - t * p.n_embd;
    float acc = 0.0f;
    for (uint h = 0u; h < p.hc; ++h) {
        uint off = (t * p.hc + h) * p.n_embd + e;
        float sig = 1.0f / (1.0f + exp(-gate[off]));
        acc = fma(x[off], sig, acc);
    }
    dst[i] = acc * p.inv_hc;
}

// Elementwise gated hyper-connection stream re-expansion (`Op::HyperConnectPostGated`, qwen4exp):
// dst[t, d, i] = residual[t, d, i] + x[t, i] * (2 * sigmoid(inject[t, d])).
// In-place safe when `dst == res`.
kernel void hyper_post_gated_f32(device const float* x      [[buffer(0)]],
                                 device const float* res    [[buffer(1)]],
                                 device const float* inject [[buffer(2)]],
                                 device float*       dst    [[buffer(3)]],
                                 constant HyperConnParams& p [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint r = i / p.n_embd;
    uint e = i - r * p.n_embd;
    uint t = r / p.hc;
    float w = 2.0f / (1.0f + exp(-inject[r]));
    dst[i] = res[i] + x[t * p.n_embd + e] * w;
}

// Per-layer n-gram hash embedding gate (`Op::PleGate`, qwen4exp PLE / deepseek41 & hy_v4_flash
// Engram): one 32-lane simdgroup per `(row, hc)` pair.
//   s            = (1 / sqrt(n_embd)) * sum_i key[t, h, i] * query[t, h, i]
//   sgn          = +1 if s > 0, -1 if s < 0, (+1 if copysign else 0) if s == 0
//   gate         = sigmoid(sgn * sqrt(max(|s|, 1e-6)))
//   dst[t, h, i] = (value[t, i] * (gate + hc_scale[h, i])) * valid[t]
struct PleGateParams { uint rows; uint hc; uint n_embd; uint flags; float inv_sqrt; };
kernel void ple_gate_f32(device const float* key      [[buffer(0)]],
                         device const float* query    [[buffer(1)]],
                         device const float* value    [[buffer(2)]],
                         device const float* hc_scale [[buffer(3)]],
                         device const float* valid    [[buffer(4)]],
                         device float*       dst      [[buffer(5)]],
                         constant PleGateParams& p    [[buffer(6)]],
                         uint gid  [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint grp = gid / 32u;
    if (grp >= p.rows * p.hc || p.n_embd == 0u) return;
    uint t = grp / p.hc;
    uint h = grp - t * p.hc;
    uint kq_base = grp * p.n_embd;
    float acc = 0.0f;
    for (uint i = lane; i < p.n_embd; i += 32u) {
        acc = fma(key[kq_base + i], query[kq_base + i], acc);
    }
    float s = simd_sum(acc) * p.inv_sqrt;
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : (((p.flags & 1u) != 0u) ? 1.0f : 0.0f));
    float gate = 1.0f / (1.0f + exp(-(sgn * sqrt(max(abs(s), 1.0e-6f)))));
    bool has_hs = (p.flags & 2u) != 0u;
    bool has_valid = (p.flags & 4u) != 0u;
    float m = has_valid ? valid[t] : 1.0f;
    uint v_base = t * p.n_embd;
    uint hs_base = h * p.n_embd;
    for (uint i = lane; i < p.n_embd; i += 32u) {
        float g = has_hs ? (gate + hc_scale[hs_base + i]) : gate;
        float outv = value[v_base + i] * g;
        if (has_valid) outv *= m;
        dst[kq_base + i] = outv;
    }
}

// Activation sparsity (`Op::GaussianTopk`, gemma3n FFN gate on leading layers): one 32-lane
// simdgroup per row, sample variance (divided by `dim - 1`). In-place safe when `dst == x`.
struct GaussianTopkParams { uint rows; uint dim; float std_mul; };
kernel void gaussian_topk_f32(device const float* x   [[buffer(0)]],
                              device float*       dst [[buffer(1)]],
                              constant GaussianTopkParams& p [[buffer(2)]],
                              uint gid  [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows || p.dim < 2u) return;
    uint base = row * p.dim;
    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { sum += x[base + i]; }
    float mean = simd_sum(sum) / (float)p.dim;
    float vsum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float d = x[base + i] - mean;
        vsum += d * d;
    }
    float std_dev = sqrt(simd_sum(vsum) / (float)(p.dim - 1u));
    float cutoff = mean + std_dev * p.std_mul;
    for (uint i = lane; i < p.dim; i += 32u) {
        dst[base + i] = max(x[base + i] - cutoff, 0.0f);
    }
}

// Per-row L2 magnitude match (`Op::MatchMagnitude`, gemma3n AltUp widen and unembed):
//   dst[r, i] = (x[r, i] * sqrt(sum_j target[r, j]^2)) / sqrt(sum_j x[r, j]^2)
// One 32-lane simdgroup per row. In-place safe when `dst == x`.
struct MatchMagnitudeParams { uint rows; uint dim; };
kernel void match_magnitude_f32(device const float* x      [[buffer(0)]],
                                device const float* target [[buffer(1)]],
                                device float*       dst    [[buffer(2)]],
                                constant MatchMagnitudeParams& p [[buffer(3)]],
                                uint gid  [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows || p.dim == 0u) return;
    uint base = row * p.dim;
    float x_ss = 0.0f;
    float t_ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float xv = x[base + i];
        float tv = target[base + i];
        x_ss += xv * xv;
        t_ss += tv * tv;
    }
    float x_mag = sqrt(simd_sum(x_ss));
    float t_mag = sqrt(simd_sum(t_ss));
    for (uint i = lane; i < p.dim; i += 32u) {
        dst[base + i] = (x[base + i] * t_mag) / x_mag;
    }
}

// AltUp prediction step (`Op::AltupPredict`, gemma3n per-layer stream mix):
//   dst[t, dst_s, d] = sum_{src_s=0..n_altup-1} x[t, src_s, d] * coefs[t, dst_s * n_altup + src_s]
//                      + x[t, dst_s, d]
// One thread per `(t, d)` across all streams; caches input streams in registers when
// `n_altup <= HC_MAX` so `x` is read once and `dst == x` is in-place safe.
struct AltupPredictParams { uint rows; uint n_altup; uint n_embd; };
kernel void altup_predict_f32(device const float* x     [[buffer(0)]],
                              device const float* coefs [[buffer(1)]],
                              device float*       dst   [[buffer(2)]],
                              constant AltupPredictParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n_embd || p.n_altup == 0u || p.n_embd == 0u) return;
    uint t = gid / p.n_embd;
    uint d = gid - t * p.n_embd;
    uint x_base = t * p.n_altup * p.n_embd + d;
    uint c_base = t * p.n_altup * p.n_altup;
    if (p.n_altup <= HC_MAX) {
        float xv[HC_MAX];
        for (uint s = 0u; s < p.n_altup; ++s) {
            xv[s] = x[x_base + s * p.n_embd];
        }
        for (uint dst_s = 0u; dst_s < p.n_altup; ++dst_s) {
            float sum = 0.0f;
            uint coff = c_base + dst_s * p.n_altup;
            for (uint src_s = 0u; src_s < p.n_altup; ++src_s) {
                sum = fma(xv[src_s], coefs[coff + src_s], sum);
            }
            dst[x_base + dst_s * p.n_embd] = sum + xv[dst_s];
        }
    } else {
        for (uint dst_s = 0u; dst_s < p.n_altup; ++dst_s) {
            float sum = 0.0f;
            uint coff = c_base + dst_s * p.n_altup;
            for (uint src_s = 0u; src_s < p.n_altup; ++src_s) {
                sum = fma(x[x_base + src_s * p.n_embd], coefs[coff + src_s], sum);
            }
            uint doff = x_base + dst_s * p.n_embd;
            dst[doff] = sum + x[doff];
        }
    }
}

// `Op::GatherRows` (DeepSeek V4 compressor source assembly): f32 rows by i32 index, a column
// window of each, into the grouped destination `compress_pool_f32` reads. For entry r:
//
//   i = idx[idx_off + r]
//   d = (r / group) * dst_group_stride + dst_row_off + r % group
//   dst[d*n + c] = i < 0 ? fill : src[i*src_stride + src_col + c]
//
// An index at or past `n_src` writes `fill` as well, so no read leaves the source (the host
// checks the geometry, not the index values). One thread per output element (`rows * n`).
struct GatherRowsParams {
    uint rows; uint idx_off; uint src_stride; uint src_col; uint n;
    uint group; uint dst_group_stride; uint dst_row_off; uint n_src; float fill;
};

kernel void gather_rows_f32(device const float* src [[buffer(0)]],
                            device const int*   idx [[buffer(1)]],
                            device float*       dst [[buffer(2)]],
                            constant GatherRowsParams& p [[buffer(3)]],
                            uint t [[thread_position_in_grid]]) {
    if (t >= p.rows * p.n) return;
    uint r = t / p.n;
    uint c = t - r * p.n;
    uint d = (r / p.group) * p.dst_group_stride + p.dst_row_off + r % p.group;
    int i = idx[p.idx_off + r];
    dst[d * p.n + c] = (i < 0 || uint(i) >= p.n_src)
        ? p.fill
        : src[uint(i) * p.src_stride + p.src_col + c];
}

// I32 row gather (`Op::GatherI32`): `dst[r, j] = table[ids[r] * ne + j]`, copying raw 32-bit
// integers verbatim (DeepSeek V4 `ffn_gate_tid2eid` hash-routing lookup). Out-of-range ids
// (including negative ones, interpreted as uint) write 0 rather than reading past the table.
struct GatherI32Params { uint rows; uint ne; uint n_rows; };

kernel void gather_i32(device const int* table [[buffer(0)]],
                       device const int* ids   [[buffer(1)]],
                       device int*       dst   [[buffer(2)]],
                       constant GatherI32Params& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.ne;
    if (gid >= total) return;
    uint r = gid / p.ne;
    uint j = gid - r * p.ne;
    uint id = (uint)ids[r];
    dst[gid] = (id < p.n_rows) ? table[(ulong)id * (ulong)p.ne + j] : 0;
}

// `Op::CompressPool` (DeepSeek V4 compressor pooling): per channel, softmax `scores` over the
// WINDOW axis — not over n_embd — then average `values` under those weights.
//
//   m        = max_w scores[b, w, c]
//   dst[b,c] = (sum_w values[b, w, c]*exp(scores[b, w, c] - m)) / (sum_w exp(scores[b, w, c] - m))
//
// The max-subtract is what makes the `-inf` sentinel rows weigh exactly zero; a window that is
// ENTIRELY `-inf` writes 0.0 (a deliberate deviation from ggml's NaN — see `Op::CompressPool`).
// One thread per output element, each walking its own window.
struct CompressPoolParams { uint window; uint n_embd; uint total; };

kernel void compress_pool_f32(device const float* values [[buffer(0)]],
                              device const float* scores [[buffer(1)]],
                              device float*       dst    [[buffer(2)]],
                              constant CompressPoolParams& p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= p.total) return;
    uint b = i / p.n_embd;
    uint c = i - b*p.n_embd;
    uint base = b*p.window*p.n_embd + c;

    float m = -INFINITY;
    for (uint w = 0u; w < p.window; ++w) {
        m = max(m, scores[base + w*p.n_embd]);
    }
    if (isinf(m) && m < 0.0f) { dst[i] = 0.0f; return; }

    float acc = 0.0f;
    float den = 0.0f;
    for (uint w = 0u; w < p.window; ++w) {
        float e = exp(scores[base + w*p.n_embd] - m);
        den += e;
        acc = fma(values[base + w*p.n_embd], e, acc);
    }
    dst[i] = acc / den;
}

// Per-head position-dependent query scale (`Op::Ssmax`, mistral-large4):
//   dst[r, h, d] = x[r, h, d] * (s[h] * ln(pos + r + 1) + b[h])
// In-place safe (each thread reads `x[gid]` before writing `dst[gid]`).
struct SsmaxParams { uint n_head; uint head_dim; uint total; uint pos; };
inline void ssmax_f32_body(device const float* x,
                           device const float* s,
                           device const float* b,
                           device float* dst,
                           constant SsmaxParams& p,
                           uint pos_val,
                           uint gid) {
    if (gid >= p.total) return;
    uint rh = gid / p.head_dim;
    uint r = rh / p.n_head;
    uint h = rh - r * p.n_head;
    uint pos_r = pos_val + r;
    float log_p1 = (pos_r == 0u) ? 0.0f : log((float)(pos_r + 1u));
    float factor = s[h] * log_p1 + b[h];
    dst[gid] = x[gid] * factor;
}
kernel void ssmax_f32(device const float* x   [[buffer(0)]],
                      device const float* s   [[buffer(1)]],
                      device const float* b   [[buffer(2)]],
                      device float*       dst [[buffer(3)]],
                      constant SsmaxParams& p [[buffer(4)]],
                      uint gid [[thread_position_in_grid]]) {
    ssmax_f32_body(x, s, b, dst, p, p.pos, gid);
}
kernel void ssmax_f32_dyn(device const float* x    [[buffer(0)]],
                          device const float* s    [[buffer(1)]],
                          device const float* b    [[buffer(2)]],
                          device const int*   posb [[buffer(3)]],
                          device float*       dst  [[buffer(4)]],
                          constant SsmaxParams& p  [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
    ssmax_f32_body(x, s, b, dst, p, (uint)posb[0], gid);
}

// On-device repetition, presence, and frequency penalties (`Op::Penalties`): patches `logits` in
// place from `hist` using zero-initialized `[vocab]` scratch `state` (sparse-cleared back to 0).
struct PenaltiesParams {
    uint vocab;
    uint prompt_len;
    uint seed_len;
    uint last_n;
    float repeat;
    float presence;
    float frequency;
    uint pos;
};
inline float penalties_clamp_finite(float orig, float updated) {
    if (!isinf(orig) && !isnan(orig)) {
        float f32_max = as_type<float>(0x7F7FFFFFu);
        return clamp(updated, -f32_max, f32_max);
    }
    return updated;
}
inline void penalties_f32_body(device const uint*   hist,
                               device float*        logits,
                               device atomic_uint*  state,
                               constant PenaltiesParams& p,
                               uint pos_val,
                               uint tid,
                               uint ntgr) {
    uint ntg = min(ntgr, 256u);
    if (p.prompt_len == 0u || pos_val + 1u < p.prompt_len) {
        return;
    }
    uint cursor = p.seed_len + (pos_val - (p.prompt_len - 1u));
    bool do_repeat = (p.repeat != 1.0f) && (p.last_n > 0u);
    bool do_pf = (p.presence != 0.0f) || (p.frequency != 0.0f);
    if (!do_repeat && !do_pf) {
        return;
    }
    uint win_lo = (cursor > p.last_n) ? (cursor - p.last_n) : 0u;
    uint scan_lo = do_repeat
        ? (do_pf ? min(win_lo, p.seed_len) : win_lo)
        : p.seed_len;
    if (scan_lo >= cursor) {
        return;
    }

    for (uint i = scan_lo + tid; i < cursor; i += ntg) {
        uint t = hist[i];
        if (t >= p.vocab) {
            continue;
        }
        if (do_repeat && i >= win_lo) {
            atomic_fetch_or_explicit(&state[t], 0x80000000u, memory_order_relaxed);
        }
        if (do_pf && i >= p.seed_len) {
            atomic_fetch_add_explicit(&state[t], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint i = scan_lo + tid; i < cursor; i += ntg) {
        uint t = hist[i];
        if (t >= p.vocab) {
            continue;
        }
        uint s = atomic_exchange_explicit(&state[t], 0u, memory_order_relaxed);
        if (s == 0u) {
            continue;
        }
        float l = logits[t];
        if ((s & 0x80000000u) != 0u) {
            float scaled = (l > 0.0f) ? (l / p.repeat) : (l * p.repeat);
            l = penalties_clamp_finite(l, scaled);
        }
        uint g = s & 0x7FFFFFFFu;
        if (g > 0u) {
            float shifted = l - (p.presence + p.frequency * float(g));
            l = penalties_clamp_finite(l, shifted);
        }
        logits[t] = l;
    }
}
kernel void penalties_f32(device const uint*  hist   [[buffer(0)]],
                          device float*       logits [[buffer(1)]],
                          device atomic_uint* state  [[buffer(2)]],
                          constant PenaltiesParams& p [[buffer(3)]],
                          uint tid  [[thread_position_in_threadgroup]],
                          uint ntgr [[threads_per_threadgroup]]) {
    penalties_f32_body(hist, logits, state, p, p.pos, tid, ntgr);
}
kernel void penalties_f32_dyn(device const uint*  hist   [[buffer(0)]],
                              device const int*   posb   [[buffer(1)]],
                              device float*       logits [[buffer(2)]],
                              device atomic_uint* state  [[buffer(3)]],
                              constant PenaltiesParams& p [[buffer(4)]],
                              uint tid  [[thread_position_in_threadgroup]],
                              uint ntgr [[threads_per_threadgroup]]) {
    penalties_f32_body(hist, logits, state, p, (uint)posb[0], tid, ntgr);
}

// Chained-decode history log: writes the sampled token ID into `hist` at the live cursor so
// subsequent chained decode steps observe earlier tokens without a host round-trip.
struct HistLogParams { uint prompt_len; uint seed_len; uint hist_len; };
kernel void hist_log_f32(device const int*  posb [[buffer(0)]],
                         device const uint* id   [[buffer(1)]],
                         device uint*       hist [[buffer(2)]],
                         constant HistLogParams& p [[buffer(3)]]) {
    uint pos = (uint)posb[0];
    if (p.prompt_len > 0u && pos + 1u >= p.prompt_len) {
        uint idx = p.seed_len + (pos - (p.prompt_len - 1u));
        if (idx < p.hist_len) {
            hist[idx] = id[0];
        }
    }
}

// Cross-layer residual attention (`Op::AttnRes`, Kimi-K3 / Kimi-K3.1 / Zonos3): one threadgroup
// per row `t`. In-place safe when `dst` aliases `cur`: pass 1 finishes all reads before the
// device+threadgroup barrier ahead of pass 3, and pass 3 reads `cur[cur_base + i]` before writing
// `dst[cur_base + i]`.
constant constexpr uint ATTN_RES_MAX_SOURCES = 1024u;
struct AttnResParams { uint rows; uint n_ckpt; uint n_embd; float eps; };
kernel void attn_res_f32(device const float* bank    [[buffer(0)]],
                         device const float* cur     [[buffer(1)]],
                         device const float* score_w [[buffer(2)]],
                         device float*       dst     [[buffer(3)]],
                         constant AttnResParams& p   [[buffer(4)]],
                         uint t    [[threadgroup_position_in_grid]],
                         uint tid  [[thread_position_in_threadgroup]],
                         uint ntg  [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup float part_ss[32];
    threadgroup float part_dw[32];
    threadgroup float scores[ATTN_RES_MAX_SOURCES];
    if (t >= p.rows || p.n_ckpt == 0u || p.n_embd == 0u || p.n_ckpt >= ATTN_RES_MAX_SOURCES) {
        return;
    }
    uint n_src = p.n_ckpt + 1u;
    ulong cur_base = (ulong)t * p.n_embd;

    // Pass 1: single-pass RMS sum-of-squares and score_w dot product per source.
    for (uint s = 0u; s < n_src; ++s) {
        bool is_bank = s < p.n_ckpt;
        ulong v_base = is_bank ? (((ulong)s * p.rows + t) * p.n_embd) : cur_base;
        float ss = 0.0f;
        float dw = 0.0f;
        for (uint i = tid; i < p.n_embd; i += ntg) {
            float v = is_bank ? bank[v_base + i] : cur[v_base + i];
            ss = fma(v, v, ss);
            dw = fma(v, score_w[i], dw);
        }
        ss = simd_sum(ss);
        dw = simd_sum(dw);
        if (lane == 0u) {
            part_ss[sgid] = ss;
            part_dw[sgid] = dw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_ss = 0.0f;
            float tot_dw = 0.0f;
            for (uint g = 0u; g < nsg; ++g) {
                tot_ss += part_ss[g];
                tot_dw += part_dw[g];
            }
            float inv_rms = rsqrt(tot_ss / (float)p.n_embd + p.eps);
            scores[s] = tot_dw * inv_rms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: softmax over `scores[0..n_src]`.
    float local_mx = scores[0];
    for (uint s = tid; s < n_src; s += ntg) {
        local_mx = max(local_mx, scores[s]);
    }
    local_mx = simd_max(local_mx);
    if (lane == 0u) {
        part_ss[sgid] = local_mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = part_ss[0];
    for (uint g = 1u; g < nsg; ++g) {
        mx = max(mx, part_ss[g]);
    }

    float local_sum = 0.0f;
    for (uint s = tid; s < n_src; s += ntg) {
        float e = exp(scores[s] - mx);
        scores[s] = e;
        local_sum += e;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) {
        part_dw[sgid] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sum = 0.0f;
    for (uint g = 0u; g < nsg; ++g) {
        tot_sum += part_dw[g];
    }
    float inv_sum = 1.0f / tot_sum;
    for (uint s = tid; s < n_src; s += ntg) {
        scores[s] *= inv_sum;
    }
    // Order both shared-memory `scores` writes and pass-1 buffer reads ahead of pass-3 stores.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Pass 3: weighted residual mix into `dst[t, :]`.
    float p_cur = scores[p.n_ckpt];
    for (uint i = tid; i < p.n_embd; i += ntg) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_ckpt; ++s) {
            acc = fma(bank[((ulong)s * p.rows + t) * p.n_embd + i], scores[s], acc);
        }
        acc = fma(cur[cur_base + i], p_cur, acc);
        dst[cur_base + i] = acc;
    }
}
