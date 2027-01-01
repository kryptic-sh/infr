// ---- RoPE (Op::Rope). `neox` picks the rotation pair: 0 = INTERLEAVED (2p, 2p+1), llama.cpp's
// ROPE_TYPE_NORM (the llama family, DeepSeek's q_pe/k_pe); 1 = SPLIT-HALF (p, p + rope_dim/2),
// ROPE_TYPE_NEOX — the pairing QkNormRope below applies unconditionally (qwen/gemma) and the one
// deepseek32's lightning indexer hardcodes while the MLA rope beside it stays NORM. Angles and the
// pass-through tail are identical either way; the styles are NOT interchangeable. Rotates the
// first rope_dim of each head; dims beyond pass through. One thread per (row, head).
// `backward` negates `sin` and leaves `cos` — llama.cpp's `ggml_rope_ext_back` is the same kernel
// with `sin_sign = -1` (see `Op::Rope::backward`); deepseek4 de-ropes its attention OUTPUT.
struct RopeParams {
    uint rows;
    uint n_head;
    uint head_dim;
    uint rope_dim;
    uint has_ff;
    uint neox;
    uint backward;
    uint row_stride;
    uint write_cache;
    uint write_pos;
    uint dynamic_pos;
    uint x_stride;
    uint x_off;
    uint has_bias;
    uint cap_rows;
};
// One thread per (row, head, rotation pair) — the previous one-thread-per-head form rotated
// rope_dim/2 pairs SERIALLY (trig included) and copied the whole head, which left a decode row
// on a single simdgroup (the counter profiler measured it at 19% of TinyLlama decode). Threads
// past the pairs copy the pass-through dims. Per-element float expressions are unchanged.
// Reads the bound i32 `pos` buffer directly (exact widening to float) so decode-replay tapes
// observe live position updates without host round-trips.
// `write_cache` = 1 writes the f16 KV cache row `(pos % cap_rows)` at `row_stride` instead of `dst`
// (`plan_kv_write`'s fusion; `cache` stays bound for the unfused path).
static inline void rope_f32_body(device const float* x,
                                 device const int*   pos,
                                 device const float* ff,
                                 device float*       dst,
                                 device half*        cache,
                                 device const float* bias,
                                 device const float* rf,
                                 constant RopeParams& p,
                                 bool is_dyn,
                                 uint gid) {
    uint hf = p.rope_dim / 2;
    uint per = hf + (p.head_dim - p.rope_dim);
    uint rh = gid / per;
    if (rh >= p.rows * p.n_head) return;
    uint k = gid % per;
    uint r = rh / p.n_head;
    uint h = rh - r * p.n_head;
    uint src_stride = (p.x_stride > 0u) ? p.x_stride : (p.n_head * p.head_dim);
    ulong xbase = (ulong)r * src_stride + p.x_off + (ulong)h * p.head_dim;
    uint bbase = h * p.head_dim;
    uint dbase = rh * p.head_dim;
    float p0 = is_dyn ? (float)pos[0] : (float)pos[r];
    uint wr = (is_dyn || p.dynamic_pos != 0u) ? ((uint)pos[0] + r) : (p.write_pos + r);
    if (p.cap_rows > 0u) wr %= p.cap_rows;
    ulong out_base = p.write_cache != 0u
        ? (ulong)wr * p.row_stride + (ulong)h * p.head_dim
        : (ulong)dbase;
    if (k >= hf) {
        uint i = p.rope_dim + (k - hf);
        float v = x[xbase + i] + (p.has_bias != 0u ? bias[bbase + i] : 0.0f);
        if (p.write_cache != 0u) cache[out_base + i] = (half)v;
        else dst[out_base + i] = v;
        return;
    }
    uint i0 = p.neox != 0 ? k : 2 * k;
    uint i1 = p.neox != 0 ? k + hf : 2 * k + 1;
    float ang = p0 * rf[k];
    if (p.has_ff != 0) ang = exact_div(ang, ff[k]);
    float2 sc = rope_sincos(ang);
    float s = p.backward != 0 ? -sc.x : sc.x;
    float c = sc.y;
    float a = x[xbase + i0] + (p.has_bias != 0u ? bias[bbase + i0] : 0.0f);
    float b = x[xbase + i1] + (p.has_bias != 0u ? bias[bbase + i1] : 0.0f);
    float y0 = a * c - b * s;
    float y1 = a * s + b * c;
    if (p.write_cache != 0u) {
        cache[out_base + i0] = (half)y0;
        cache[out_base + i1] = (half)y1;
    } else {
        dst[out_base + i0] = y0;
        dst[out_base + i1] = y1;
    }
}

kernel void rope_f32(device const float* x     [[buffer(0)]],
                     device const int*   pos   [[buffer(1)]],
                     device const float* ff    [[buffer(2)]],
                     device float*       dst   [[buffer(3)]],
                     device half*        cache [[buffer(4)]],
                     device const float* bias  [[buffer(5)]],
                     device const float* rf    [[buffer(6)]],
                     constant RopeParams& p    [[buffer(7)]],
                     uint gid [[thread_position_in_grid]]) {
    rope_f32_body(x, pos, ff, dst, cache, bias, rf, p, false, gid);
}

// Single-row decode-replay variant of `rope_f32`: reads live `pos[0]` from the bound i32
// positions buffer and wraps fused KV cache writes modulo `p.cap_rows`.
kernel void rope_f32_dyn(device const float* x     [[buffer(0)]],
                         device const int*   pos   [[buffer(1)]],
                         device const float* ff    [[buffer(2)]],
                         device float*       dst   [[buffer(3)]],
                         device half*        cache [[buffer(4)]],
                         device const float* bias  [[buffer(5)]],
                         device const float* rf    [[buffer(6)]],
                         constant RopeParams& p    [[buffer(7)]],
                         uint gid [[thread_position_in_grid]]) {
    rope_f32_body(x, pos, ff, dst, cache, bias, rf, p, true, gid);
}

// ---- Fused per-head RMSNorm + RoPE (QkNormRope): rmsnorm (× weight) then rotate the normed head.
// One SIMD group per (row, head): `simd_sum` for the norm, then lanes split the rotation pairs. Each
// lane forms its normed values straight from `x` (× s × w), so no cross-lane read of `dst` — no
// barrier needed. Pass-through dims [rope_dim, head_dim) are written normed in the tail loop.
// `x_stride > 0` reads x from an INTERLEAVED q+g buffer (qwen35 attn): row stride is `x_stride`
// and each head occupies a `x_stride/n_head`-wide block (query first `head_dim` elements). `dst`
// is always packed `[rows*n_head*head_dim]`. `x_stride == 0` is the packed-in case (stride =
// n_head*head_dim). Mirrors the Vulkan `qk_norm_rope_interleaved` kernel and infr-cpu QkNormRope.
struct QkRopeParams {
    uint rows;
    uint n_head;
    uint head_dim;
    uint rope_dim;
    float eps;
    uint has_ff;
    uint x_stride;
    uint row_stride;
    uint write_cache;
    uint write_pos;
    uint dynamic_pos;
    uint x_off;
    uint x_head_stride;
    uint cap_rows;
};
kernel void qknormrope_f32(device const float* x   [[buffer(0)]],
                           device const float* w   [[buffer(1)]],
                           device const int*   pos [[buffer(2)]],
                           device const float* ff  [[buffer(3)]],
                           device float*       dst [[buffer(4)]],
                           device half*        cache [[buffer(5)]],
                           device const float* rf  [[buffer(6)]],
                           constant QkRopeParams& p [[buffer(7)]],
                           uint gid  [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint grp = gid / 32u;
    if (grp >= p.rows * p.n_head) return;
    uint r = grp / p.n_head;
    uint h = grp - r * p.n_head;
    uint dbase = grp * p.head_dim;
    uint src_stride = (p.x_stride > 0u) ? p.x_stride : (p.n_head * p.head_dim);
    uint head_stride = (p.x_head_stride > 0u)
        ? p.x_head_stride
        : ((p.x_stride > 0u) ? (p.x_stride / p.n_head) : p.head_dim);
    ulong xbase = (ulong)r * src_stride + p.x_off + (ulong)h * head_stride;
    uint wr = p.dynamic_pos != 0u ? (uint)pos[0] + r : p.write_pos + r;
    if (p.cap_rows > 0u) wr %= p.cap_rows;
    ulong out_base = p.write_cache != 0u
        ? (ulong)wr * p.row_stride + (ulong)h * p.head_dim
        : (ulong)dbase;
    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) { float v = x[xbase + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.head_dim;
    float s = 1.0f / sqrt(ss + p.eps);
    uint hf = p.rope_dim / 2;
    float p0 = (float)pos[r];  // bound i32 read directly; exact widening
    for (uint pp = lane; pp < hf; pp += 32u) {
        uint i0 = pp, i1 = pp + hf;
        float ang = p0 * rf[pp];
        if (p.has_ff != 0) ang = exact_div(ang, ff[pp]);
        float2 sc = rope_sincos(ang);
        float sn = sc.x;
        float c = sc.y;
        float a = x[xbase + i0] * s * w[i0];
        float b = x[xbase + i1] * s * w[i1];
        float y0 = a * c - b * sn;
        float y1 = a * sn + b * c;
        if (p.write_cache != 0u) {
            cache[out_base + i0] = (half)y0;
            cache[out_base + i1] = (half)y1;
        } else {
            dst[out_base + i0] = y0;
            dst[out_base + i1] = y1;
        }
    }
    for (uint i = p.rope_dim + lane; i < p.head_dim; i += 32u) {
        float y = x[xbase + i] * s * w[i];
        if (p.write_cache != 0u) cache[out_base + i] = (half)y;
        else dst[out_base + i] = y;
    }
}

// Wide fused QkNorm+RoPE for DECODE (rows == 1): 8 simdgroups (256 threads) per (row, head) —
// same latency story as `rmsnorm_wide_f32` (the 32-lane form serializes head_dim/32 loads and a
// decode row only launches n_head simdgroups; gemma has FOUR heads).
kernel void qknormrope_wide_f32(device const float* x   [[buffer(0)]],
                                device const float* w   [[buffer(1)]],
                                device const int*   pos [[buffer(2)]],
                                device const float* ff  [[buffer(3)]],
                                device float*       dst [[buffer(4)]],
                                device half*        cache [[buffer(5)]],
                                device const float* rf  [[buffer(6)]],
                                constant QkRopeParams& p [[buffer(7)]],
                                uint tid  [[thread_position_in_threadgroup]],
                                uint grp  [[threadgroup_position_in_grid]],
                                uint sg   [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    if (grp >= p.rows * p.n_head) return;
    uint r = grp / p.n_head;
    uint h = grp - r * p.n_head;
    uint dbase = grp * p.head_dim;
    uint src_stride = (p.x_stride > 0u) ? p.x_stride : (p.n_head * p.head_dim);
    uint head_stride = (p.x_head_stride > 0u)
        ? p.x_head_stride
        : ((p.x_stride > 0u) ? (p.x_stride / p.n_head) : p.head_dim);
    ulong xbase = (ulong)r * src_stride + p.x_off + (ulong)h * head_stride;
    uint wr = p.dynamic_pos != 0u ? (uint)pos[0] + r : p.write_pos + r;
    if (p.cap_rows > 0u) wr %= p.cap_rows;
    ulong out_base = p.write_cache != 0u
        ? (ulong)wr * p.row_stride + (ulong)h * p.head_dim
        : (ulong)dbase;
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 256u) {
        float v = x[xbase + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    float s = 1.0f / sqrt(tot / (float)p.head_dim + p.eps);
    uint hf = p.rope_dim / 2;
    float p0 = (float)pos[r];
    for (uint pp = tid; pp < hf; pp += 256u) {
        uint i0 = pp, i1 = pp + hf;
        float ang = p0 * rf[pp];
        if (p.has_ff != 0) ang = exact_div(ang, ff[pp]);
        float2 sc = rope_sincos(ang);
        float sn = sc.x;
        float c = sc.y;
        float a = x[xbase + i0] * s * w[i0];
        float b = x[xbase + i1] * s * w[i1];
        float y0 = a * c - b * sn;
        float y1 = a * sn + b * c;
        if (p.write_cache != 0u) {
            cache[out_base + i0] = (half)y0;
            cache[out_base + i1] = (half)y1;
        } else {
            dst[out_base + i0] = y0;
            dst[out_base + i1] = y1;
        }
    }
    for (uint i = p.rope_dim + tid; i < p.head_dim; i += 256u) {
        float y = x[xbase + i] * s * w[i];
        if (p.write_cache != 0u) cache[out_base + i] = (half)y;
        else dst[out_base + i] = y;
    }
}

// ---- Gated FFN activation: dst[r,i] = act(gate[r,i]) * up[r, i + up_off]. `act` is the code
// `policy::gated_act_code` gives.
inline float gated_act(uint act, float g) {
    if (act == 0u) return g / (1.0f + exp(-g));                       // SiLU
    if (act == 1u)                                                    // GELU (gelu_pytorch_tanh)
        return 0.5f * g * (1.0f + safe_tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
    if (act == 2u) return 1.0f / (1.0f + exp(-g));                    // Sigmoid
    if (act == 3u) {                                                  // squared ReLU
        float r = max(g, 0.0f);
        return r * r;
    }
    if (act == 4u) return gelu_erf_eval(g);                           // GELU (exact erf)
    // A code with no arm here cannot be refused from a kernel: NaN shows in the output, where
    // any activation's value would pass for an answer.
    return NAN;
}
// Per-layer SwiGLU clamp and full-pair activations (`SwigluOai`, `Situ`):
//   act == 5 (SwigluOai): x = min(g, p1), y = clamp(u, -p1, p1) + 1, out = x / (1 + exp(-p0 * x)) * y
//   act == 6 (Situ):      a = (p0 * tanh(g / p0)) / (1 + exp(-g)),
//                         y = (p1 > 0 ? p1 * tanh(u / p1) : u), out = a * y
//   clamp_mode == 1 (PreAct, DeepSeek V4): y = act(min(g, limit)) * clamp(u, -limit, limit)
//   clamp_mode == 2 (PostAct, Step3.5):    y = min(act(g), limit) * clamp(u, -limit, limit)
//   clamp_mode == 0:                       y = act(g) * u (unclamped)
inline float gated_act_clamped(
    uint act, uint clamp_mode, float limit, float p0, float p1, float g, float u
) {
    if (act == 5u) {
        float gx = min(g, p1);
        float a = gx / (1.0f + exp(-p0 * gx));
        float uy = clamp(u, -p1, p1) + 1.0f;
        return a * uy;
    }
    if (act == 6u) {
        float a = (safe_tanh(g / p0) * p0) / (1.0f + exp(-g));
        float uy = (p1 > 0.0f) ? (safe_tanh(u / p1) * p1) : u;
        return a * uy;
    }
    if (clamp_mode == 1u) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
        return gated_act(act, g) * u;
    }
    if (clamp_mode == 2u) {
        float a = min(gated_act(act, g), limit);
        u = clamp(u, -limit, limit);
        return a * u;
    }
    return gated_act(act, g) * u;
}
struct GatedParams { uint rows; uint nff; uint act; uint up_off; uint do_clamp; float limit; float p0; float p1; };
// Exact NaN/Inf -> +Inf abs helper matching `row_scale_f16` so producer-emitted `srow` agrees
// bit-for-bit with `row_scale_f16`.
inline float f16_abs_for_row_scale(float v) {
    uint bits = as_type<uint>(v);
    return ((bits & 0x7F800000u) == 0x7F800000u)
        ? as_type<float>(0x7F800000u)
        : as_type<float>(bits & 0x7FFFFFFFu);
}

// `rmsnorm_f32` plus per-row half-cast scale emission into `srow` (scratch tag 27).
kernel void rmsnorm_srow_f32(device const float* x    [[buffer(0)]],
                             device const float* w    [[buffer(1)]],
                             device float*       dst  [[buffer(2)]],
                             device float*       srow [[buffer(3)]],
                             constant RmsParams& p    [[buffer(4)]],
                             uint gid  [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32u;
    if (row >= p.rows) return;
    uint base = row * p.dim;
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) { float v = x[base + i]; ss += v * v; }
    ss = simd_sum(ss) / (float)p.dim;
    float s = 1.0f / sqrt(ss + p.eps);
    float lmax = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float y = x[base + i] * s * w[i];
        dst[base + i] = y;
        lmax = max(lmax, f16_abs_for_row_scale(y));
    }
    float rmax = simd_max(lmax);
    if (lane == 0u) srow[row] = f16_row_scale_from_max(rmax);
}

// Fused-projection form (`combined_gu`): gate|up live in ONE [rows, 2*nff] buffer (gate half
// first), produced by a single Linear over the concatenated weights.
kernel void gatedactfused_f32(device const float* gu  [[buffer(0)]],
                              device float*       dst [[buffer(1)]],
                              constant GatedParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.nff) return;
    uint r = gid / p.nff;
    uint i = gid % p.nff;
    ulong gb = (ulong)r * 2u * p.nff;
    dst[gid] = gated_act_clamped(
        p.act, p.do_clamp, p.limit, p.p0, p.p1, gu[gb + i], gu[gb + p.nff + i]
    );
}
// `gatedactfused_f32` (8 simdgroups per row, 256 threads) plus per-row half-cast scale emission
// into `srow`.
kernel void gatedactfused_srow_f32(device const float* gu   [[buffer(0)]],
                                   device float*       dst  [[buffer(1)]],
                                   device float*       srow [[buffer(2)]],
                                   constant GatedParams& p  [[buffer(3)]],
                                   uint gid  [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sgid [[simdgroup_index_in_threadgroup]]) {
    uint r = gid / 256u;
    if (r >= p.rows) return;
    uint tid = sgid * 32u + lane;
    ulong db = (ulong)r * p.nff;
    ulong gb = (ulong)r * 2u * p.nff;
    float lmax = 0.0f;
    for (uint i = tid; i < p.nff; i += 256u) {
        float y = gated_act_clamped(
            p.act, p.do_clamp, p.limit, p.p0, p.p1, gu[gb + i], gu[gb + p.nff + i]
        );
        dst[db + i] = y;
        lmax = max(lmax, f16_abs_for_row_scale(y));
    }
    threadgroup float red[8];
    float smax = simd_max(lmax);
    if (lane == 0u) red[sgid] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        float rmax = simd_max(lane < 8u ? red[lane] : 0.0f);
        if (lane == 0u) srow[r] = f16_row_scale_from_max(rmax);
    }
}
// `up_stride`/`gate_stride`/`gate_block_width` read gate/up from wider interleaved buffers (qwen35
// attn output gate reads the query+gate block layout; Gemma E2B reads a per-layer up slice) —
// mirrors infr-cpu GatedAct. All zero = tightly-packed rows (stride = nff). `dst` is packed.
struct GatedActParams { uint rows; uint nff; uint act; uint up_off; uint up_stride; uint gate_stride; uint gate_block_width; uint do_clamp; float limit; float p0; float p1; };
kernel void gatedact_f32(device const float* gate [[buffer(0)]],
                         device const float* up   [[buffer(1)]],
                         device float*       dst  [[buffer(2)]],
                         constant GatedActParams& p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.nff) return;
    uint r = gid / p.nff;
    uint i = gid % p.nff;
    uint grow = (p.gate_block_width > 0u || p.gate_stride > 0u) ? r * p.gate_stride : r * p.nff;
    uint gi;
    if (p.gate_block_width > 0u) {
        uint headw = p.gate_block_width / 2u;
        uint head = i / headw;
        uint off = i % headw;
        gi = grow + head * p.gate_block_width + headw + off;
    } else {
        gi = grow + i;
    }
    uint ub = (p.up_stride == 0u ? r * p.nff : r * p.up_stride) + p.up_off + i;
    dst[gid] = gated_act_clamped(p.act, p.do_clamp, p.limit, p.p0, p.p1, gate[gi], up[ub]);
}

// MoE activation over [cr, n_used, nff] expert slots, handling fused_gate_up, ungated,
// weight_before, and per-expert gate/up biases in one dispatch.
// flags: bit 0 = fused_gate_up, bit 1 = ungated, bit 2 = weight_before,
//        bit 3 = has_gate_b, bit 4 = has_up_b.
struct MoeActParams {
    uint cr;
    uint n_used;
    uint nff;
    uint row0;
    uint act;
    uint do_clamp;
    float limit;
    float p0;
    float p1;
    uint flags;
};
kernel void moe_act_f32(device const float* gate   [[buffer(0)]],
                        device const float* up     [[buffer(1)]],
                        device const float* gate_b [[buffer(2)]],
                        device const float* up_b   [[buffer(3)]],
                        device const uint*  tbl    [[buffer(4)]],
                        device float*       dst    [[buffer(5)]],
                        constant MoeActParams& p   [[buffer(6)]],
                        uint gid [[thread_position_in_grid]]) {
    uint total = p.cr * p.n_used * p.nff;
    if (gid >= total) return;
    uint pair = gid / p.nff;
    uint i = gid % p.nff;
    uint r = pair / p.n_used;
    uint slot = pair % p.n_used;
    uint tbase = (p.row0 + r) * (2u * p.n_used);
    uint e = tbl[tbase + slot];
    bool fused = (p.flags & 1u) != 0u;
    bool ungated = (p.flags & 2u) != 0u;
    bool weight_before = (p.flags & 4u) != 0u;
    bool has_gb = (p.flags & 8u) != 0u;
    bool has_ub = (p.flags & 16u) != 0u;
    float wp = weight_before ? as_type<float>(tbl[tbase + p.n_used + slot]) : 1.0f;
    if (ungated) {
        float u = up[gid];
        if (has_ub) u += up_b[(ulong)e * p.nff + i];
        u *= wp;
        if (p.act == 5u) {
            float gx = min(u, p.p1);
            dst[gid] = gx / (1.0f + exp(-p.p0 * gx));
        } else {
            dst[gid] = gated_act(p.act, u);
        }
        return;
    }
    float g = fused ? gate[(ulong)pair * 2u * p.nff + i] : gate[gid];
    float u = fused ? gate[(ulong)pair * 2u * p.nff + p.nff + i] : up[gid];
    if (has_gb) g += gate_b[(ulong)e * p.nff + i];
    if (has_ub) u += up_b[(ulong)e * p.nff + i];
    dst[gid] = gated_act_clamped(p.act, p.do_clamp, p.limit, p.p0, p.p1, wp * g, wp * u);
}
