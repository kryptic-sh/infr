// ---- Scaled-dot-product attention (GQA + causal/sliding-window). One SIMD group (32 lanes) per
// (query, head): lanes split head_dim — the q·k score is a lane-strided dot reduced by `simd_sum`,
// and each lane owns a head_dim/32 slice of the online-softmax `acc`. All lanes see the same score,
// so `m`/`l` stay in sync with no cross-lane state. Fixes the old one-thread-per-(query,head) kernel,
// where decode (1 query) ran each head's whole O(kv_len·head_dim) pass on a single thread.
constant constexpr uint MAX_HD = 512;
constant constexpr uint MAX_DPL = MAX_HD / 32u;   // head_dim slots per lane (head_dim ≤ MAX_HD)
struct AttnParams { uint rows; uint kv_len; uint n_head; uint n_kv; uint head_dim; float scale; uint window; uint pos; uint cap_rows; };
inline uint attn_kv_row(uint j, uint cap_rows) {
    return (cap_rows > 0u) ? (j % cap_rows) : j;
}
kernel void attention_f32(device const float* q   [[buffer(0)]],
                          device const float* k   [[buffer(1)]],
                          device const float* v   [[buffer(2)]],
                          device float*       dst [[buffer(3)]],
                          constant AttnParams& p  [[buffer(4)]],
                          uint gid  [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.rows * p.n_head) return;
    uint ti = sg / p.n_head;
    uint h = sg % p.n_head;
    uint group = p.n_head / p.n_kv;
    uint kvh = h / group;
    uint qb = sg * p.head_dim;                    // (ti*n_head + h) * head_dim
    uint abs = p.pos + ti;                         // absolute position of this query
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;

    float acc[MAX_DPL];
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint j = lo; j <= abs; j++) {
        uint jr = attn_kv_row(j, p.cap_rows);
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;
        float part = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * k[kb + d];
        float sc = simd_sum(part) * p.scale;
        float mnew = max(m, sc);
        float corr = exp(m - mnew);
        float pw = exp(sc - mnew);
        l = l * corr + pw;
        uint t = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] = acc[t] * corr + pw * v[kb + d]; t++; }
        m = mnew;
    }
    uint t = 0;
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }
}

// Same as attention_f32, but reads the KV cache in its native f16 straight from the bound buffer
// (no host materialize-to-f32 round-trip). Values match the CPU's f16→f32 read exactly.
kernel void attention_f16kv(device const float* q   [[buffer(0)]],
                            device const half*  k   [[buffer(1)]],
                            device const half*  v   [[buffer(2)]],
                            device float*       dst [[buffer(3)]],
                            constant AttnParams& p  [[buffer(4)]],
                            uint gid  [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    if (sg >= p.rows * p.n_head) return;
    uint ti = sg / p.n_head;
    uint h = sg % p.n_head;
    uint group = p.n_head / p.n_kv;
    uint kvh = h / group;
    uint qb = sg * p.head_dim;
    uint abs = p.pos + ti;
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;

    float acc[MAX_DPL];
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint j = lo; j <= abs; j++) {
        uint jr = attn_kv_row(j, p.cap_rows);
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;
        float part = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];
        float sc = simd_sum(part) * p.scale;
        float mnew = max(m, sc);
        float corr = exp(m - mnew);
        float pw = exp(sc - mnew);
        l = l * corr + pw;
        uint t = 0;
        for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] = acc[t] * corr + pw * (float)v[kb + d]; t++; }
        m = mnew;
    }
    uint t = 0;
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }
}

// ---- Attention with per-head SINKS (Op::Attention::sinks, deepseek4's attn_sinks). Identical to
// attention_f32/attention_f16kv above, plus one extra logit per head that joins the softmax MAX and
// DENOMINATOR and contributes NO value row — `ggml_compute_forward_soft_max_f32`'s src2 handling.
// Folded into the finished (m, l) the same way the loop folds each key: the sink joins the max, the
// running accumulator is rescaled by exp(m - mfin), and only the denominator gains exp(sink - mfin).
// One macro over the KV element type, following ATTNSPLIT_KERNEL's idiom — the sinks arithmetic is
// the same three lines on both, and two hand-copies of it are two places to fix a sign.
// The host routes EVERY sinks op here (no split/flash/vec sibling knows about sinks); see
// `Op::Attention::sinks` and the exec arm's sinks branch.
#define ATTN_SINKS_KERNEL(NAME, KVT)                                                               \
kernel void NAME(device const float* q     [[buffer(0)]],                                          \
                 device const KVT*   k     [[buffer(1)]],                                          \
                 device const KVT*   v     [[buffer(2)]],                                          \
                 device const float* sinks [[buffer(3)]],                                          \
                 device float*       dst   [[buffer(4)]],                                          \
                 constant AttnParams& p    [[buffer(5)]],                                          \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint sg = gid / 32u;                                                                           \
    if (sg >= p.rows * p.n_head) return;                                                           \
    uint ti = sg / p.n_head;                                                                       \
    uint h = sg % p.n_head;                                                                        \
    uint group = p.n_head / p.n_kv;                                                                \
    uint kvh = h / group;                                                                          \
    uint qb = sg * p.head_dim;                                                                     \
    uint abs = p.pos + ti;                                                                         \
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;                 \
    float acc[MAX_DPL];                                                                            \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;                                              \
    float m = -INFINITY, l = 0.0f;                                                                 \
    for (uint j = lo; j <= abs; j++) {                                                             \
        uint jr = attn_kv_row(j, p.cap_rows);                                                      \
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;                                        \
        float part = 0.0f;                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];        \
        float sc = simd_sum(part) * p.scale;                                                       \
        float mnew = max(m, sc);                                                                   \
        float corr = exp(m - mnew);                                                                \
        float pw = exp(sc - mnew);                                                                 \
        l = l * corr + pw;                                                                         \
        uint t = 0;                                                                                \
        for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] = acc[t] * corr + pw * (float)v[kb + d]; t++; } \
        m = mnew;                                                                                  \
    }                                                                                              \
    float sk = sinks[h];                                                                           \
    float mfin = max(m, sk);                                                                       \
    float scorr = exp(m - mfin);                                                                   \
    l = l * scorr + exp(sk - mfin);                                                                \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] *= scorr;                                            \
    uint t = 0;                                                                                    \
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }               \
}
ATTN_SINKS_KERNEL(attention_sinks_f32, float)
ATTN_SINKS_KERNEL(attention_sinks_f16kv, half)

// ---- Attention with an additive per-(row, key) score BIAS (Op::Attention::key_bias, deepseek4
// CSA's top-k mask — Op::TopkMask's output). Same shape as attention_f32/attention_f16kv above,
// plus `bias[q_len, kv_len]` added to each key's scaled score BEFORE the running max, indexed by
// KEY POSITION `j` (this kernel carries no ring cache, same as the sinks pair above). `p.kv_len`
// is the bias row stride.
// The host routes EVERY key_bias op here (no split/flash/vec sibling knows about it); see
// `Op::Attention::key_bias` and the exec arm's sinks/key_bias branch.
#define ATTN_BIAS_KERNEL(NAME, KVT)                                                               \
kernel void NAME(device const float* q    [[buffer(0)]],                                          \
                 device const KVT*   k    [[buffer(1)]],                                          \
                 device const KVT*   v    [[buffer(2)]],                                          \
                 device const float* bias [[buffer(3)]],                                          \
                 device float*       dst  [[buffer(4)]],                                          \
                 constant AttnParams& p   [[buffer(5)]],                                          \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint sg = gid / 32u;                                                                           \
    if (sg >= p.rows * p.n_head) return;                                                           \
    uint ti = sg / p.n_head;                                                                       \
    uint h = sg % p.n_head;                                                                        \
    uint group = p.n_head / p.n_kv;                                                                \
    uint kvh = h / group;                                                                          \
    uint qb = sg * p.head_dim;                                                                     \
    uint abs = p.pos + ti;                                                                         \
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;                 \
    float acc[MAX_DPL];                                                                            \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;                                              \
    float m = -INFINITY, l = 0.0f;                                                                 \
    for (uint j = lo; j <= abs; j++) {                                                             \
        uint jr = attn_kv_row(j, p.cap_rows);                                                      \
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;                                        \
        float part = 0.0f;                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];        \
        float sc = simd_sum(part) * p.scale + bias[ti * p.kv_len + j];                             \
        float mnew = max(m, sc);                                                                   \
        /* A masked-out key carries sc == -INFINITY; when it is the FIRST key of the row, m is */  \
        /* still the -INFINITY seed, so m - mnew is inf - inf == NaN and poisons l and acc for  */  \
        /* the rest of the row. Only this online form can reach it: the CPU arm takes the row   */  \
        /* max in a separate pass and Vulkan seeds its per-tile max at a finite -3.0e38. An     */  \
        /* all-masked prefix weighs nothing, so carry acc forward (corr 1) and add none (pw 0). */  \
        bool none_yet = (mnew == -INFINITY);                                                       \
        float corr = none_yet ? 1.0f : exp(m - mnew);                                              \
        float pw = none_yet ? 0.0f : exp(sc - mnew);                                               \
        l = l * corr + pw;                                                                         \
        uint t = 0;                                                                                \
        if (pw != 0.0f) {                                                                          \
            for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] = acc[t] * corr + pw * (float)v[kb + d]; t++; } \
        } else {                                                                                   \
            for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] *= corr; t++; }                 \
        }                                                                                          \
        m = mnew;                                                                                  \
    }                                                                                               \
    uint t = 0;                                                                                    \
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }               \
}
ATTN_BIAS_KERNEL(attention_bias_f32, float)
ATTN_BIAS_KERNEL(attention_bias_f16kv, half)

// ---- Attention with BOTH sinks and the score bias (Op::Attention::sinks + key_bias, DeepSeek V4
// CSA's exact shape: `attn_sinks` plus the lightning indexer's top-k mask on the same attention).
// `ATTN_SINKS_KERNEL` plus `ATTN_BIAS_KERNEL`'s bias term, combined rather than composed as two
// dispatches — the whole point of keeping both in one kernel family (see the field's doc).
#define ATTN_SINKS_BIAS_KERNEL(NAME, KVT)                                                          \
kernel void NAME(device const float* q     [[buffer(0)]],                                          \
                 device const KVT*   k     [[buffer(1)]],                                          \
                 device const KVT*   v     [[buffer(2)]],                                          \
                 device const float* sinks [[buffer(3)]],                                          \
                 device const float* bias  [[buffer(4)]],                                          \
                 device float*       dst   [[buffer(5)]],                                          \
                 constant AttnParams& p    [[buffer(6)]],                                          \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint sg = gid / 32u;                                                                           \
    if (sg >= p.rows * p.n_head) return;                                                           \
    uint ti = sg / p.n_head;                                                                       \
    uint h = sg % p.n_head;                                                                        \
    uint group = p.n_head / p.n_kv;                                                                \
    uint kvh = h / group;                                                                          \
    uint qb = sg * p.head_dim;                                                                     \
    uint abs = p.pos + ti;                                                                         \
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;                 \
    float acc[MAX_DPL];                                                                            \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;                                              \
    float m = -INFINITY, l = 0.0f;                                                                 \
    for (uint j = lo; j <= abs; j++) {                                                             \
        uint jr = attn_kv_row(j, p.cap_rows);                                                      \
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;                                        \
        float part = 0.0f;                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];        \
        float sc = simd_sum(part) * p.scale + bias[ti * p.kv_len + j];                             \
        float mnew = max(m, sc);                                                                   \
        /* A masked-out key carries sc == -INFINITY; when it is the FIRST key of the row, m is */  \
        /* still the -INFINITY seed, so m - mnew is inf - inf == NaN and poisons l and acc for  */  \
        /* the rest of the row. Only this online form can reach it: the CPU arm takes the row   */  \
        /* max in a separate pass and Vulkan seeds its per-tile max at a finite -3.0e38. An     */  \
        /* all-masked prefix weighs nothing, so carry acc forward (corr 1) and add none (pw 0). */  \
        bool none_yet = (mnew == -INFINITY);                                                       \
        float corr = none_yet ? 1.0f : exp(m - mnew);                                              \
        float pw = none_yet ? 0.0f : exp(sc - mnew);                                               \
        l = l * corr + pw;                                                                         \
        uint t = 0;                                                                                \
        if (pw != 0.0f) {                                                                          \
            for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] = acc[t] * corr + pw * (float)v[kb + d]; t++; } \
        } else {                                                                                   \
            for (uint d = lane; d < p.head_dim; d += 32u) { acc[t] *= corr; t++; }                 \
        }                                                                                          \
        m = mnew;                                                                                  \
    }                                                                                               \
    float sk = sinks[h];                                                                           \
    float mfin = max(m, sk);                                                                       \
    float scorr = exp(m - mfin);                                                                   \
    l = l * scorr + exp(sk - mfin);                                                                \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] *= scorr;                                            \
    uint t = 0;                                                                                    \
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }               \
}
ATTN_SINKS_BIAS_KERNEL(attention_sinks_bias_f32, float)
ATTN_SINKS_BIAS_KERNEL(attention_sinks_bias_f16kv, half)

// ---- Attention with a compressed KV segment (`Op::Attention::comp`, DeepSeek V4 / V4.1 CSA/HCA
// layers) plus optional per-head sinks and optional compressed-segment score bias (`comp.bias`,
// from `Op::TopkMask`). Attends to the causal/sliding-window raw segment first, then folds the
// causally visible compressed blocks `j < min((abs + 1) / comp_ratio, comp_len)` (where each
// compressed row serves as both key and value) into the same running `(m, l, acc)` online softmax,
// and finally folds optional per-head sinks. Supports `head_dim <= MAX_HD` (512).
struct AttnCompParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float scale;
    uint window;
    uint pos;
    uint comp_len;
    uint comp_ratio;
    uint has_sinks;
    uint has_comp_bias;
    uint cap_rows;
};

#define ATTN_COMP_KERNEL(NAME, KVT)                                                                \
kernel void NAME(device const float*   q         [[buffer(0)]],                                    \
                 device const KVT*     k         [[buffer(1)]],                                    \
                 device const KVT*     v         [[buffer(2)]],                                    \
                 device const KVT*     comp_k    [[buffer(3)]],                                    \
                 device const float*   sinks     [[buffer(4)]],                                    \
                 device const float*   comp_bias [[buffer(5)]],                                    \
                 device float*         dst       [[buffer(6)]],                                    \
                 constant AttnCompParams& p      [[buffer(7)]],                                    \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint sg = gid / 32u;                                                                           \
    if (sg >= p.rows * p.n_head) return;                                                           \
    uint ti = sg / p.n_head;                                                                       \
    uint h = sg % p.n_head;                                                                        \
    uint group = p.n_head / p.n_kv;                                                                \
    uint kvh = h / group;                                                                          \
    ulong qb = (ulong)sg * p.head_dim;                                                             \
    uint abs = p.pos + ti;                                                                         \
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;                 \
    float acc[MAX_DPL];                                                                            \
    for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;                                              \
    float m = -INFINITY, l = 0.0f;                                                                 \
    for (uint j = lo; j <= abs; j++) {                                                             \
        uint jr = attn_kv_row(j, p.cap_rows);                                                      \
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;                                        \
        float part = 0.0f;                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];        \
        float sc = simd_sum(part) * p.scale;                                                       \
        float mnew = max(m, sc);                                                                   \
        float corr = exp(m - mnew);                                                                \
        float pw = exp(sc - mnew);                                                                 \
        l = l * corr + pw;                                                                         \
        uint t = 0u;                                                                               \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            acc[t] = acc[t] * corr + pw * (float)v[kb + d];                                        \
            t++;                                                                                   \
        }                                                                                          \
        m = mnew;                                                                                  \
    }                                                                                              \
    uint nvis = min((abs + 1u) / p.comp_ratio, p.comp_len);                                        \
    for (uint j = 0u; j < nvis; j++) {                                                             \
        float b = (p.has_comp_bias != 0u) ? comp_bias[(ulong)ti * p.comp_len + j] : 0.0f;          \
        if (b == -INFINITY) continue;                                                              \
        ulong ckb = ((ulong)j * p.n_kv + kvh) * p.head_dim;                                        \
        float part = 0.0f;                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)comp_k[ckb + d];  \
        float sc = simd_sum(part) * p.scale + b;                                                   \
        float mnew = max(m, sc);                                                                   \
        bool none_yet = (mnew == -INFINITY);                                                       \
        float corr = none_yet ? 1.0f : exp(m - mnew);                                              \
        float pw = none_yet ? 0.0f : exp(sc - mnew);                                               \
        l = l * corr + pw;                                                                         \
        uint t = 0u;                                                                               \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            acc[t] = acc[t] * corr + pw * (float)comp_k[ckb + d];                                  \
            t++;                                                                                   \
        }                                                                                          \
        m = mnew;                                                                                  \
    }                                                                                              \
    if (p.has_sinks != 0u) {                                                                       \
        float sk = sinks[h];                                                                       \
        float mfin = max(m, sk);                                                                   \
        float scorr = exp(m - mfin);                                                               \
        l = l * scorr + exp(sk - mfin);                                                            \
        for (uint t = 0; t < MAX_DPL; t++) acc[t] *= scorr;                                        \
    }                                                                                              \
    uint t = 0u;                                                                                   \
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] / l; t++; }               \
}
ATTN_COMP_KERNEL(attention_comp_f32, float)
ATTN_COMP_KERNEL(attention_comp_f16kv, half)

// ---- Split-KV ("flash-decode") attention: same math as attention_*, but NSG simdgroups per
// (query, head) threadgroup, each running a private online softmax over a strided slice of the KV
// positions, merged at the end through threadgroup memory (rescale each partial to the global max,
// sum, divide). Exists because decode has rows=1: the one-simdgroup kernel then launches only
// `n_head` simdgroups — far too few to occupy the GPU — and its runtime grows O(kv_len) on that
// fixed tiny width. Split kernels multiply decode parallelism by NSG; the host routes here only
// when rows*n_head is small, so prefill keeps the leaner kernel (this one's static ~8 KB of
// threadgroup memory would cap prefill occupancy).
// One macro instantiates each (KV type, split width) variant. NSG=8 covers short contexts and any
// head_dim; NSG=32 quarters the serial online-softmax chain per simdgroup (the kernel is
// latency-bound on that chain, ~kv_len/NSG dependent steps), but its threadgroup accumulator only
// fits head_dim <= 128 in the 32 KB threadgroup-memory budget, so the host routes to it only for
// long-context decode at hd <= 128.
#define ATTNSPLIT_KERNEL(NAME, KVT, NSG, MAXHD)                                                    \
kernel void NAME(device const float* q   [[buffer(0)]],                                           \
                 device const KVT*   k   [[buffer(1)]],                                           \
                 device const KVT*   v   [[buffer(2)]],                                           \
                 device float*       dst [[buffer(3)]],                                           \
                 constant AttnParams& p  [[buffer(4)]],                                           \
                 uint3 tgpig [[threadgroup_position_in_grid]],                                    \
                 uint sgid [[simdgroup_index_in_threadgroup]],                                    \
                 uint lane [[thread_index_in_simdgroup]]) {                                       \
    uint tg = tgpig.x;                                                                            \
    if (tg >= p.rows * p.n_head) return;   /* uniform per threadgroup — safe with the barrier */  \
    uint ti = tg / p.n_head;                                                                      \
    uint h = tg % p.n_head;                                                                       \
    uint group = p.n_head / p.n_kv;                                                               \
    uint kvh = h / group;                                                                         \
    ulong qb = (ulong)tg * p.head_dim;                                                            \
    uint abs = p.pos + ti;                                                                        \
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;                \
                                                                                                  \
    float acc[MAXHD / 32u];                                                                       \
    for (uint t = 0; t < MAXHD / 32u; t++) acc[t] = 0.0f;                                         \
    float m = -INFINITY, l = 0.0f;                                                                \
    for (uint j = lo + sgid; j <= abs; j += NSG) {                                                \
        uint jr = attn_kv_row(j, p.cap_rows);                                                     \
        ulong kb = ((ulong)jr * p.n_kv + kvh) * p.head_dim;                                       \
        float part = 0.0f;                                                                        \
        for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];       \
        float sc = simd_sum(part) * p.scale;                                                      \
        float mnew = max(m, sc);                                                                  \
        float corr = exp(m - mnew);                                                               \
        float pw = exp(sc - mnew);                                                                \
        l = l * corr + pw;                                                                        \
        uint t = 0;                                                                               \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                           \
            acc[t] = acc[t] * corr + pw * (float)v[kb + d];                                       \
            t++;                                                                                  \
        }                                                                                         \
        m = mnew;                                                                                 \
    }                                                                                             \
    /* Merge the NSG partials. A simdgroup whose slice was empty has l==0 (skip; its m is -inf) */ \
    threadgroup float tg_m[NSG], tg_l[NSG], tg_acc[NSG * MAXHD];                                  \
    if (lane == 0u) { tg_m[sgid] = m; tg_l[sgid] = l; }                                           \
    uint t = 0;                                                                                   \
    for (uint d = lane; d < p.head_dim; d += 32u) {                                               \
        tg_acc[sgid * p.head_dim + d] = acc[t];                                                   \
        t++;                                                                                      \
    }                                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
    if (sgid == 0u) {                                                                             \
        float gm = -INFINITY;                                                                     \
        for (uint i = 0; i < NSG; i++) if (tg_l[i] > 0.0f) gm = max(gm, tg_m[i]);                 \
        float gl = 0.0f;                                                                          \
        float w[NSG];                                                                             \
        for (uint i = 0; i < NSG; i++) {                                                          \
            w[i] = (tg_l[i] > 0.0f) ? exp(tg_m[i] - gm) : 0.0f;                                   \
            gl += tg_l[i] * w[i];                                                                 \
        }                                                                                         \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                           \
            float s = 0.0f;                                                                       \
            for (uint i = 0; i < NSG; i++) s += tg_acc[i * p.head_dim + d] * w[i];                \
            dst[qb + d] = s / gl;                                                                 \
        }                                                                                         \
    }                                                                                             \
}

ATTNSPLIT_KERNEL(attnsplit_f32, float, 8u, 256u)
ATTNSPLIT_KERNEL(attnsplit_f16kv, half, 8u, 256u)
ATTNSPLIT_KERNEL(attnsplit_hd512_f32, float, 8u, 512u)
ATTNSPLIT_KERNEL(attnsplit_hd512_f16kv, half, 8u, 512u)
ATTNSPLIT_KERNEL(attnsplit32_f32, float, 32u, 128u)
ATTNSPLIT_KERNEL(attnsplit32_f16kv, half, 32u, 128u)

// Per-head ALiBi slope for `AttnMask::BidirectionalAlibi { max_bias_bits }`, matching
// `crates/infr-cpu/src/exec/attention.rs` and `crates/infr-vulkan/shaders/alibi.glsl`.
// Handles both power-of-2 and non-power-of-2 head counts (`n_head_log2 = 1 << floor(log2(nh))`).
static inline float alibi_slope_for_head(uint h, uint nh, uint max_bias_bits) {
    float max_bias = as_type<float>(max_bias_bits);
    if (max_bias <= 0.0f || nh == 0u) {
        return 0.0f;
    }
    uint n_head_log2 = 1u << (31u - clz(nh));
    if (h < n_head_log2) {
        return exp2((-max_bias / (float)n_head_log2) * (float)(h + 1u));
    }
    return exp2((-(max_bias * 0.5f) / (float)n_head_log2) * (float)(2u * (h - n_head_log2) + 1u));
}

// ---- Bidirectional split-KV attention (`AttnMask::Canvas`, `AttnMask::BidirectionalSwa`,
// `AttnMask::BidirectionalAlibi`, `AttnMask::BidirectionalLeftWindow`) with optional per-head
// sinks. Mirrors the 1:1 `#[repr(C)]` `AttnBidirParams` struct in `src/exec/attention.rs`.
//   mask_type == 0: Canvas { lo = window } — every row attends `[min(lo, kv_len), kv_len)`.
//   mask_type == 1: BidirectionalSwa(w = window) — symmetric window `[qpos - w/2, qpos + w/2]`.
//   mask_type == 2: BidirectionalAlibi { max_bias_bits = window } — all keys `[0, kv_len)` with
//                   additive `-slope[h] * |j - qpos|` score bias.
//   mask_type == 3: BidirectionalLeftWindow(w = window) — `[max(0, qpos + 1 - w), kv_len)`.
//   has_sinks != 0: fold `sinks[h]` into softmax max and denominator (no value row).
// Otherwise identical split-KV structure (NSG simdgroups per (query, head), merged through
// threadgroup memory) — see ATTNSPLIT_KERNEL's doc for the shape rationale.
struct AttnBidirParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float scale;
    uint window;
    uint pos;
    uint mask_type;
    uint has_sinks;
};
#define ATTNSPLIT_CANVAS_KERNEL(NAME, KVT, NSG, MAXHD)                                             \
kernel void NAME(device const float* q     [[buffer(0)]],                                          \
                 device const KVT*   k     [[buffer(1)]],                                          \
                 device const KVT*   v     [[buffer(2)]],                                          \
                 device const float* sinks [[buffer(3)]],                                          \
                 device float*       dst   [[buffer(4)]],                                          \
                 constant AttnBidirParams& p [[buffer(5)]],                                        \
                 uint3 tgpig [[threadgroup_position_in_grid]],                                     \
                 uint sgid [[simdgroup_index_in_threadgroup]],                                     \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint tg = tgpig.x;                                                                             \
    if (tg >= p.rows * p.n_head) return;   /* uniform per threadgroup — safe with the barrier */   \
    uint ti = tg / p.n_head;                                                                       \
    uint h = tg % p.n_head;                                                                        \
    uint group = p.n_head / p.n_kv;                                                                \
    uint kvh = h / group;                                                                          \
    ulong qb = (ulong)tg * p.head_dim;                                                             \
    uint qpos = p.pos + ti;                                                                        \
    uint lo = 0u;                                                                                  \
    uint hi = p.kv_len;                                                                            \
    float alibi_slope = (p.mask_type == 2u) ? alibi_slope_for_head(h, p.n_head, p.window) : 0.0f;  \
    if (p.mask_type == 0u) {                                                                       \
        lo = min(p.window, p.kv_len);                                                              \
        hi = p.kv_len;                                                                             \
    } else if (p.mask_type == 1u) {                                                                \
        uint half_w = p.window / 2u;                                                               \
        hi = (p.kv_len > qpos && p.kv_len - qpos > half_w + 1u) ? (qpos + half_w + 1u) : p.kv_len; \
        lo = min((qpos > half_w) ? (qpos - half_w) : 0u, hi);                                      \
    } else if (p.mask_type == 3u) {                                                                \
        uint raw_lo = (p.window > 0u && qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;       \
        lo = min(raw_lo, p.kv_len);                                                                \
        hi = p.kv_len;                                                                             \
    }                                                                                              \
                                                                                                   \
    float acc[MAXHD / 32u];                                                                        \
    for (uint t = 0; t < MAXHD / 32u; t++) acc[t] = 0.0f;                                          \
    /* this lane's q slice, read once instead of once per key */                                   \
    float q_reg[MAXHD / 32u];                                                                      \
    {                                                                                              \
        uint t = 0;                                                                                \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            q_reg[t] = q[qb + d];                                                                  \
            t++;                                                                                   \
        }                                                                                          \
    }                                                                                              \
    float m = -INFINITY, l = 0.0f;                                                                 \
    for (uint j = lo + sgid; j < hi; j += NSG) {                                                   \
        ulong kb = ((ulong)j * p.n_kv + kvh) * p.head_dim;                                         \
        float part = 0.0f;                                                                         \
        uint tq = 0;                                                                               \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            part += q_reg[tq] * (float)k[kb + d];                                                  \
            tq++;                                                                                  \
        }                                                                                          \
        float sc = simd_sum(part) * p.scale;                                                       \
        if (p.mask_type == 2u && alibi_slope != 0.0f) {                                            \
            uint dist = (j >= qpos) ? (j - qpos) : (qpos - j);                                     \
            sc += alibi_slope * (-(float)dist);                                                    \
        }                                                                                          \
        float mnew = max(m, sc);                                                                   \
        float corr = exp(m - mnew);                                                                \
        float pw = exp(sc - mnew);                                                                 \
        l = l * corr + pw;                                                                         \
        uint t = 0;                                                                                \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            acc[t] = acc[t] * corr + pw * (float)v[kb + d];                                        \
            t++;                                                                                   \
        }                                                                                          \
        m = mnew;                                                                                  \
    }                                                                                              \
    /* Merge the NSG partials. A simdgroup whose slice was empty has l==0 (skip; its m is -inf) */ \
    threadgroup float tg_m[NSG], tg_l[NSG], tg_acc[NSG * MAXHD];                                   \
    if (lane == 0u) { tg_m[sgid] = m; tg_l[sgid] = l; }                                            \
    uint t = 0;                                                                                    \
    for (uint d = lane; d < p.head_dim; d += 32u) {                                                \
        tg_acc[sgid * p.head_dim + d] = acc[t];                                                    \
        t++;                                                                                       \
    }                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    if (sgid == 0u) {                                                                              \
        float gm = -INFINITY;                                                                      \
        for (uint i = 0; i < NSG; i++) if (tg_l[i] > 0.0f) gm = max(gm, tg_m[i]);                  \
        if (p.has_sinks != 0u) {                                                                   \
            gm = max(gm, sinks[h]);                                                                \
        }                                                                                          \
        float gl = 0.0f;                                                                           \
        float w[NSG];                                                                              \
        for (uint i = 0; i < NSG; i++) {                                                           \
            w[i] = (tg_l[i] > 0.0f) ? exp(tg_m[i] - gm) : 0.0f;                                    \
            gl += tg_l[i] * w[i];                                                                  \
        }                                                                                          \
        if (p.has_sinks != 0u) {                                                                   \
            gl += exp(sinks[h] - gm);                                                              \
        }                                                                                          \
        float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;                                           \
        for (uint d = lane; d < p.head_dim; d += 32u) {                                            \
            float s = 0.0f;                                                                        \
            for (uint i = 0; i < NSG; i++) s += tg_acc[i * p.head_dim + d] * w[i];                 \
            dst[qb + d] = s * inv_gl;                                                              \
        }                                                                                          \
    }                                                                                              \
}

ATTNSPLIT_CANVAS_KERNEL(attention_canvas_f32, float, 8u, 256u)
ATTNSPLIT_CANVAS_KERNEL(attention_canvas_f16kv, half, 8u, 256u)
ATTNSPLIT_CANVAS_KERNEL(attention_canvas_hd512_f32, float, 8u, 512u)
ATTNSPLIT_CANVAS_KERNEL(attention_canvas_hd512_f16kv, half, 8u, 512u)
ATTNSPLIT_CANVAS_KERNEL(attention_canvas32_f32, float, 32u, 128u)
ATTNSPLIT_CANVAS_KERNEL(attention_canvas32_f16kv, half, 32u, 128u)

// Inclusive-start, exclusive-end KV range [lo, hi) for one bidirectional query at `qpos`, matching
// `ATTNSPLIT_CANVAS_KERNEL` for all four `AttnBidirParams::mask_type` values.
static inline uint2 bidir_kv_range(uint mask_type, uint window, uint kv_len, uint qpos) {
    if (mask_type == 0u) {
        return uint2(min(window, kv_len), kv_len);
    } else if (mask_type == 1u) {
        uint half_w = window / 2u;
        uint hi = (kv_len > qpos && kv_len - qpos > half_w + 1u) ? (qpos + half_w + 1u) : kv_len;
        uint lo = min((qpos > half_w) ? (qpos - half_w) : 0u, hi);
        return uint2(lo, hi);
    } else if (mask_type == 3u) {
        uint raw_lo = (window > 0u && qpos + 1u > window) ? (qpos + 1u - window) : 0u;
        return uint2(min(raw_lo, kv_len), kv_len);
    }
    return uint2(0u, kv_len);
}

// ---- Multi-query-row tiled bidirectional attention for head_dim in (256, 512] over f16 KV:
// 4 query rows per threadgroup, 8 simdgroups (256 threads), 2 KV-splits per query row.
// Every KV tile (4 positions) is loaded cooperatively once into threadgroup memory (simdgroups
// 0..3 load K, 4..7 load V -> 8 KiB) and reused across all 4 query rows, cutting K/V DRAM
// bandwidth 4x relative to `attention_canvas_hd512_f16kv` while keeping the same 16 KiB static
// threadgroup budget (4 KiB K + 4 KiB V + 8 KiB merge accumulator) and low register pressure
// (~32 floats/lane: one Q slice + one O accumulator). Supports all four bidirectional masks,
// optional per-head sinks, arbitrary head_dim <= 512, and non-multiple-of-4 row counts.
kernel void attention_canvas_hd512_q4_f16kv(device const float* q          [[buffer(0)]],
                                            device const half*  k          [[buffer(1)]],
                                            device const half*  v          [[buffer(2)]],
                                            device const float* sinks      [[buffer(3)]],
                                            device float*       dst        [[buffer(4)]],
                                            constant AttnBidirParams& p    [[buffer(5)]],
                                            uint3 tgpig [[threadgroup_position_in_grid]],
                                            uint sgid   [[simdgroup_index_in_threadgroup]],
                                            uint lane   [[thread_index_in_simdgroup]]) {
    uint tg = tgpig.x;
    uint row_tiles = (p.rows + 3u) / 4u;
    if (tg >= row_tiles * p.n_head) return; /* uniform per threadgroup — safe with barriers */
    uint tile = tg / p.n_head;
    uint h = tg % p.n_head;
    uint ti_base = tile * 4u;
    uint group = p.n_head / p.n_kv;
    uint kvh = h / group;

    uint q_local = sgid & 3u;
    uint kv_split = sgid >> 2u;
    uint ti = ti_base + q_local;
    bool row_active = (ti < p.rows);
    ulong qb = ((ulong)ti * p.n_head + h) * p.head_dim;
    uint qpos = p.pos + ti;
    float alibi_slope = (p.mask_type == 2u) ? alibi_slope_for_head(h, p.n_head, p.window) : 0.0f;

    uint ti_last = min(ti_base + 3u, p.rows - 1u);
    uint lo_tile = bidir_kv_range(p.mask_type, p.window, p.kv_len, p.pos + ti_base).x;
    uint hi_tile = bidir_kv_range(p.mask_type, p.window, p.kv_len, p.pos + ti_last).y;
    uint2 r_row = row_active ? bidir_kv_range(p.mask_type, p.window, p.kv_len, qpos) : uint2(0u, 0u);
    uint lo_r = r_row.x;
    uint hi_r = r_row.y;

    float q_reg[16];
    float acc[16];
    for (uint t = 0u; t < 16u; t++) {
        q_reg[t] = 0.0f;
        acc[t] = 0.0f;
    }
    if (row_active) {
        uint t = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            q_reg[t] = q[qb + d];
            t++;
        }
    }

    threadgroup half tg_k[4u * 512u];
    threadgroup half tg_v[4u * 512u];
    threadgroup float tg_m[4u];
    threadgroup float tg_l[4u];
    threadgroup float tg_acc[4u * 512u];

    float m = -INFINITY;
    float l = 0.0f;
    for (uint j0 = lo_tile; j0 < hi_tile; j0 += 4u) {
        uint tile_len = min(4u, hi_tile - j0);
        uint load_row = sgid & 3u;
        if (load_row < tile_len) {
            ulong kb = ((ulong)(j0 + load_row) * p.n_kv + kvh) * p.head_dim;
            if (sgid < 4u) {
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    tg_k[load_row * 512u + d] = k[kb + d];
                }
            } else {
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    tg_v[load_row * 512u + d] = v[kb + d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_active) {
            for (uint k_idx = kv_split; k_idx < tile_len; k_idx += 2u) {
                uint j = j0 + k_idx;
                if (j < lo_r || j >= hi_r) continue;
                float part = 0.0f;
                uint t = 0u;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    part += q_reg[t] * (float)tg_k[k_idx * 512u + d];
                    t++;
                }
                float sc = simd_sum(part) * p.scale;
                if (p.mask_type == 2u && alibi_slope != 0.0f) {
                    uint dist = (j >= qpos) ? (j - qpos) : (qpos - j);
                    sc += alibi_slope * (-(float)dist);
                }
                float mnew = max(m, sc);
                float corr = exp(m - mnew);
                float pw = exp(sc - mnew);
                l = l * corr + pw;
                t = 0u;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    acc[t] = acc[t] * corr + pw * (float)tg_v[k_idx * 512u + d];
                    t++;
                }
                m = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_active && kv_split == 1u) {
        if (lane == 0u) {
            tg_m[q_local] = m;
            tg_l[q_local] = l;
        }
        uint t = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            tg_acc[q_local * 512u + d] = acc[t];
            t++;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_active && kv_split == 0u) {
        float m1 = tg_m[q_local];
        float l1 = tg_l[q_local];
        float gm = -INFINITY;
        if (l > 0.0f) gm = max(gm, m);
        if (l1 > 0.0f) gm = max(gm, m1);
        if (p.has_sinks != 0u) {
            gm = max(gm, sinks[h]);
        }
        float w0 = (l > 0.0f) ? exp(m - gm) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp(m1 - gm) : 0.0f;
        float gl = l * w0 + l1 * w1;
        if (p.has_sinks != 0u) {
            gl += exp(sinks[h] - gm);
        }
        float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint t = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float s = acc[t] * w0 + tg_acc[q_local * 512u + d] * w1;
            dst[qb + d] = s * inv_gl;
            t++;
        }
    }
}

// ---- Half-fragment flash attention for prefill (f16 KV cache, hd <= 128, hd % 8 == 0): one
// simdgroup per (8-query tile, head). Unlike the earlier f32 simdgroup_matrix attempt (built,
// benched, lost to the scalar split-KV kernel, removed), there is NO staging: K^T and V 8x8
// fragments load DIRECTLY from the f16 cache (strided, transposed for K), and Q is pre-cast once
// per op to f16 — the f32 version spent its time converting K/V through threadgroup memory and
// choked occupancy on the 8 KB tiles. Scores and the output tile accumulate in f32; the online
// softmax runs scalar in f32 on an 8x8 score tile per 8-position KV block, with the row-rescale
// applied as a diagonal f32 MMA. P rounds to f16 (same trade as the half-fragment GEMM).
// KV loads come in 16-row blocks, so the last one reads up to 15 rows past the causal limit. Those
// columns are masked in the softmax (P = 0), and any KV block that touches an edge or diagonal
// (keys masked for the whole tile or for a subset of its 8 rows) runs a per-row scalar P*V pass
// skipping `pw == 0` so a non-finite V under a masked key never contaminates a live row. The host
// only selects this kernel when the bound K/V buffers hold every row it reads
// (`policy::flash_kv_reads_fit`).
// A partial final query tile falls back to the serial per-query path.

// The cooperative kernels' O += P*V over the `nblk` 8-key fragments of an interior KV block
// (every key live for every row of the 8-row tile): paired fragments keep 2 P and 2 * NO V loads
// in flight. Softmax probabilities enter as half fragments against half V fragments, with f32 O
// accumulation.
template<uint NO, uint NSG>
static inline void flash_pv(thread simdgroup_float8x8* o, threadgroup const half* ps, uint sh,
                            device const half* pv, ulong stride, uint nblk) {
    for (uint cc = 0; cc + 1u < nblk; cc += 2u) {
        simdgroup_half8x8 vs[2];
        simdgroup_load(vs[0], ps + 8u * cc, sh);
        simdgroup_load(vs[1], ps + 8u * cc + 8u, sh);
        for (uint ii = 0; ii < NO; ii++) {
            device const half* col = pv + 8u * NSG * ii;
            simdgroup_half8x8 mv[2];
            simdgroup_load(mv[0], col, stride);
            simdgroup_load(mv[1], col + 8u * stride, stride);
            simdgroup_multiply_accumulate(o[ii], vs[0], mv[0], o[ii]);
            simdgroup_multiply_accumulate(o[ii], vs[1], mv[1], o[ii]);
        }
        pv += 16u * stride;
    }
    if (nblk & 1u) {
        simdgroup_half8x8 vs;
        simdgroup_load(vs, ps + 8u * (nblk - 1u), sh);
        for (uint ii = 0; ii < NO; ii++) {
            simdgroup_half8x8 mv;
            simdgroup_load(mv, pv + 8u * NSG * ii, stride);
            simdgroup_multiply_accumulate(o[ii], vs, mv, o[ii]);
        }
    }
}

kernel void attnflash_f16kv(device const half*  q   [[buffer(0)]],
                            device const half*  k   [[buffer(1)]],
                            device const half*  v   [[buffer(2)]],
                            device float*       dst [[buffer(3)]],
                            constant AttnParams& p  [[buffer(4)]],
                            uint gid  [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint sg = gid / 32u;
    uint ntq = (p.rows + 7u) / 8u;
    if (sg >= ntq * p.n_head) return;
    /* same-head query tiles are ADJACENT simdgroups: concurrent tiles then stream the SAME
       head's KV region and hit the SLC, instead of 16 heads' regions at once (measured: the
       head-fastest order collapsed pp8k to ~1/3 of llama.cpp) */
    uint qt = sg % ntq;
    uint h = sg / ntq;
    uint group = p.n_head / p.n_kv;
    uint kvh = h / group;
    uint hd = p.head_dim;
    uint r0 = qt * 8u;

    if (r0 + 8u > p.rows) {
        // partial query tile: serial per-query fallback (lane-split dot, online softmax)
        for (uint ti = r0; ti < p.rows; ti++) {
            uint qb = (ti * p.n_head + h) * hd;
            uint abs = p.pos + ti;
            uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;
            float acc[MAX_DPL];
            for (uint t = 0; t < MAX_DPL; t++) acc[t] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (uint j = lo; j <= abs; j++) {
                ulong kb = ((ulong)j * p.n_kv + kvh) * hd;
                float part = 0.0f;
                for (uint d = lane; d < hd; d += 32u) part += (float)q[qb + d] * (float)k[kb + d];
                float sc = simd_sum(part) * p.scale;
                float mnew = max(m, sc);
                float corr = exp(m - mnew);
                float pw = exp(sc - mnew);
                l = l * corr + pw;
                uint t = 0;
                for (uint d = lane; d < hd; d += 32u) {
                    acc[t] = acc[t] * corr + pw * (float)v[kb + d];
                    t++;
                }
                m = mnew;
            }
            uint t = 0;
            for (uint d = lane; d < hd; d += 32u) { dst[qb + d] = acc[t] / l; t++; }
        }
        return;
    }

    threadgroup half tgP[128];
    threadgroup float tgS16[128];
    threadgroup float tgD[64];
    threadgroup float tgM[8], tgL[8];
    uint abs0 = p.pos + r0;                 // row i sees positions <= abs0 + i
    uint abs_max = abs0 + 7u;
    uint lo_min = (p.window > 0u && abs0 + 1u > p.window) ? (abs0 + 1u - p.window) : 0u;
    uint lo_max = (p.window > 0u && abs_max + 1u > p.window) ? (abs_max + 1u - p.window) : 0u;
    if (lane < 8u) { tgM[lane] = -INFINITY; tgL[lane] = 0.0f; }

    device const half* qbase = q + ((ulong)r0 * p.n_head + h) * hd;
    ulong qstride = (ulong)p.n_head * hd;
    ulong kvstride = (ulong)p.n_kv * hd;

    simdgroup_float8x8 oa[16];
    uint nfrag = hd / 8u;
    for (uint i = 0; i < nfrag; i++) oa[i] = simdgroup_float8x8(0.0f);

    for (uint j0 = lo_min & ~15u; j0 <= abs_max; j0 += 16u) {
        /* two 8-position score fragments per iteration: one scalar softmax phase and one
           rescale per 16 KV positions instead of per 8 — the scalar phase and its barriers,
           not KV bandwidth, are what this kernel waits on */
        device const half* kb = k + ((ulong)j0 * p.n_kv + kvh) * hd;
        simdgroup_float8x8 sf0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 sf1 = simdgroup_float8x8(0.0f);
        for (uint e0 = 0; e0 < hd; e0 += 8u) {
            simdgroup_half8x8 qa, kt;
            simdgroup_load(qa, qbase + e0, qstride);
            simdgroup_load(kt, kb + e0, kvstride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sf0, qa, kt, sf0);
            simdgroup_load(kt, kb + 8u * kvstride + e0, kvstride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sf1, qa, kt, sf1);
        }
        simdgroup_store(sf0, tgS16, 16);      // f32 score scratch, 8 rows x 16 cols
        simdgroup_store(sf1, tgS16 + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8u) {
            uint r = lane;
            uint absr = abs0 + r;
            uint lor = (p.window > 0u && absr + 1u > p.window) ? (absr + 1u - p.window) : 0u;
            float mr = tgM[r];
            float mnew = mr;
            float s[16];
            for (uint c = 0; c < 16u; c++) {
                uint j = j0 + c;
                bool valid = (j >= lor) && (j <= absr);
                s[c] = valid ? tgS16[r * 16u + c] * p.scale : -INFINITY;
                mnew = max(mnew, s[c]);
            }
            float corr = (mr == mnew) ? 1.0f : exp(mr - mnew);
            float lsum = 0.0f;
            for (uint c = 0; c < 16u; c++) {
                float pw = (s[c] == -INFINITY) ? 0.0f : exp(s[c] - mnew);
                tgP[r * 16u + c] = (half)pw;
                lsum += pw;
            }
            tgL[r] = tgL[r] * corr + lsum;
            tgM[r] = mnew;
            for (uint c = 0; c < 8u; c++) tgD[r * 8u + c] = (c == r) ? corr : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 df;
        simdgroup_half8x8 pf0, pf1;
        simdgroup_load(df, tgD, 8);
        simdgroup_load(pf0, tgP, 16);
        simdgroup_load(pf1, tgP + 8u, 16);
        device const half* vb = v + ((ulong)j0 * p.n_kv + kvh) * hd;
        bool interior = (j0 >= lo_max && j0 + 15u <= abs0);
        for (uint i = 0; i < nfrag; i++) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, df, oa[i]);
            if (interior) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, vb + i * 8u, kvstride);
                simdgroup_multiply_accumulate(tmp, pf0, vf, tmp);
                simdgroup_load(vf, vb + 8u * kvstride + i * 8u, kvstride);
                simdgroup_multiply_accumulate(oa[i], pf1, vf, tmp);
            } else {
                // Edge or 8-row diagonal block: accumulate per-row in tgS16, skipping pw == 0 so
                // a non-finite V under a masked key never contaminates a live row.
                simdgroup_store(tmp, tgS16, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint r = e >> 3;
                    uint d = e & 7u;
                    float acc = tgS16[e];
                    for (uint c = 0u; c < 16u; c++) {
                        float pw = (float)tgP[r * 16u + c];
                        if (pw != 0.0f) {
                            acc += pw * (float)vb[(ulong)c * kvstride + i * 8u + d];
                        }
                    }
                    tgS16[e] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(oa[i], tgS16, 8);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < 8u) {
        for (uint c = 0; c < 8u; c++) tgD[lane * 8u + c] = (c == lane) ? 1.0f / tgL[lane] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 d2;
    simdgroup_load(d2, tgD, 8);
    ulong obase = ((ulong)r0 * p.n_head + h) * hd;
    ulong ostride = (ulong)p.n_head * hd;
    for (uint i = 0; i < nfrag; i++) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, d2, oa[i]);
        simdgroup_store(tmp, dst + obase + i * 8u, ostride);
    }
}

// ---- Cooperative flash attention for prefill (f16 KV cache, hd 64 or 128 instantiations): the
// llama.cpp `kernel_flash_attn_ext` structure — NSG=4 simdgroups cooperate on ONE (8-query tile,
// head) threadgroup, processing C=64, 128, or 256 KV positions per iteration. The phases split the
// work along different axes so every lane stays busy (the single-simdgroup attnflash_f16kv above
// stalls in its scalar softmax, 8 of 32 lanes active, one phase per 16 KV):
//   QK^T    — the C/8 score fragments (C KV cols x 8 queries) split across simdgroups, C/32 each;
//             K^T fragments load DIRECTLY from the f16 cache (transposed, no staging).
//   softmax — split by query ROWS (2 rows per simdgroup); each row's C scores are C/32 floats
//             per lane (2, 4, or 8 for C=64/128/256), so all 32 lanes work; the online max/sum
//             (M/S) stats live in that simdgroup's registers for the whole KV loop — no
//             cross-simdgroup stat merges.
//   P*V     — split by output COLUMNS (hd/32 8x8 O fragments per simdgroup) held in registers
//             across the MMA; `hd=64` keeps them in registers across the whole KV loop
//             (`attnflash2_body_rego`), while wider shapes stage through threadgroup `so` for the
//             softmax rescale.
// Masking is analytic (causal + window per row) — no mask buffer, no -inf staging; masked lanes
// force pw=0, and M is floored at -MAXFLOAT/2 so an all-masked block leaves S/O untouched.
// A partial final query tile zero-pads Q rows in shared memory and skips their output store
// (the fallback serial path in attnflash_f16kv is not needed here). Score/O accumulation is f32;
// softmax runs in base-2 log space (`exp2`, with `scale`, ALiBi slope, and sinks multiplied by
// log2(e)), scales stored `half` probabilities in disjoint `sp` by `2^15` (`FLASH2_P_EXP_BIAS =
// 15.0f`: max `32768 < 65504`, full normal `half` precision down to `2^-29`, cutoff at `2^-40`),
// cancels that factor via `1 / S`, uses two barriers per KV step, and feeds P to the V MMA as
// half fragments against half V fragments. On edge/diagonal blocks, a live key whose scaled
// weight underflows to `0` in `half` also skips its V load (`pw != 0.0f`); interior blocks still
// carry `0 * V` through the MMA. In `attnflash2_body`, one barrier after the KV loop orders the
// final column-split `so` stores before the row-split epilogue reads. `attnflash2_body_rego`
// (`hd=64`) also keeps `q_reg[hd/8]` in registers across the KV loop.
// Tail KV blocks read up to 7 rows past the causal limit (same host-checked contract as above);
// 8-row blocks entirely past it are skipped, so reads never go further. Any KV block touching an
// edge or the 8-row diagonal runs a per-row scalar P*V pass skipping `pw == 0`, so a non-finite V
// under a masked key never contaminates a live row.
// The bidirectional instantiation (`attnflash2_canvas_f16kv_hd256`) runs the same body with the
// per-row range of `bidir_kv_range` (every `AttnBidirParams::mask_type`) in place of the causal
// one, the ALiBi score bias of `mask_type == 2`, and the optional per-head sink folded into the
// final softmax denominator — the semantics of `ATTNSPLIT_CANVAS_KERNEL`. Every mask's per-row
// `[lo, hi)` grows with the query position, so the first row of a tile bounds it below and its
// last live row above, exactly as in the causal case; reads end at the 8-row boundary past the
// last key, `kv_len - 1` (host-checked like the causal contract).
// On a wrapped causal sliding-window ring cache (`cap_rows > 0`, host-checked to satisfy
// `cap_rows % C == 0` and `cap_rows >= live_span`), each `C`-row KV block starts at
// `ic_row = ic % cap_rows` and stays contiguous within `[0, cap_rows)`, while bounds, masks, the
// interior check, and `nkeys` keep logical positions `ic`.

// Per-row KV range `[lo, hi)` of the cooperative flash kernels at query position `qpos`: causal
// with an optional sliding window, or any bidirectional `mask_type` through `bidir_kv_range`.
template<bool BIDIR>
static inline uint2 flash2_kv_range(uint mask_type, uint window, uint kv_len, uint qpos) {
    if (BIDIR) {
        return bidir_kv_range(mask_type, window, kv_len, qpos);
    }
    uint lo = (window > 0u && qpos + 1u > window) ? (qpos + 1u - window) : 0u;
    return uint2(lo, qpos + 1u);
}

// What one cooperative flash dispatch reads from `AttnParams` (causal) or `AttnBidirParams`
// (bidirectional). The causal kernels leave `kv_len`, `mask_type` and `has_sinks` unread; the
// bidirectional kernel leaves `cap_rows` unused (`0u`).
struct Flash2Args {
    uint rows;
    uint kv_len;
    uint n_head;
    uint n_kv;
    float scale;
    uint window;
    uint pos;
    uint mask_type;
    uint has_sinks;
    uint cap_rows;
};

// Shared Q-row staging (zeroing rows past `rows`, and optionally zeroing `so`) for both
// `attnflash2_body` and `attnflash2_body_rego`.
template<uint hd, uint NSG, bool ZERO_SO>
static inline void flash2_stage_q(device const half* q,
                                  uint rows, uint r0, uint h, ulong qstride,
                                  threadgroup half* sq,
                                  threadgroup float* so,
                                  ushort sgitg, ushort tiisg) {
    constexpr uint QT = 8, NQ = QT / NSG, hd4 = hd / 4u;
    for (uint jj = 0; jj < NQ; jj++) {
        uint j = jj * NSG + sgitg;
        bool live = r0 + j < rows;
        // clamp the dead-row pointer (a select may still speculate the load)
        device const half4* q4 =
            (device const half4*)(q + (ulong)min(r0 + j, rows - 1u) * qstride + (ulong)h * hd);
        threadgroup half4* sq4 = (threadgroup half4*)sq + j * hd4;
        if (ZERO_SO) {
            threadgroup float4* so4 = (threadgroup float4*)so + j * hd4;
            for (uint i = tiisg; i < hd4; i += 32u) {
                sq4[i] = live ? q4[i] : half4(0.0h);
                so4[i] = float4(0.0f);
            }
        } else {
            for (uint i = tiisg; i < hd4; i += 32u) {
                sq4[i] = live ? q4[i] : half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Shared online softmax — rows split across simdgroups, C / 32 scores (float2s) per lane.
// Works in base-2 log space (`exp2`) with `scale` (and ALiBi slope / sinks) scaled by log2(e),
// scales stored `half` weights by `2^15` (max `32768 < 65504`, normal down to `2^-29`, cutoff
// `2^-40`; cancelled by `1 / S`) into a disjoint `sp_out` buffer so each KV loop step needs only
// two threadgroup barriers.
constant constexpr float FLASH2_LOG2E = 1.4426950408889634f;
constant constexpr float FLASH2_P_EXP_BIAS = 15.0f;
template<uint hd, uint NSG, uint C, bool BIDIR, bool WRITE_SMS, bool RESCALE_SO>
static inline void flash2_softmax(Flash2Args p,
                                  uint r0, uint abs0, uint ic, float alibi_slope,
                                  threadgroup const float* ss_in,
                                  threadgroup half* sp_out,
                                  threadgroup float* so,
                                  threadgroup float* sms,
                                  thread float* S,
                                  thread float* M,
                                  ushort sgitg, ushort tiisg) {
    constexpr uint QT = 8, NQ = QT / NSG, SH = C, hd4 = hd / 4u;
    constexpr uint NP = C / 64u;
    float scale2 = p.scale * FLASH2_LOG2E;
    float alibi2 = alibi_slope * FLASH2_LOG2E;
    for (uint jj = 0; jj < NQ; jj++) {
        uint j = jj * NSG + sgitg;
        // Rows past p.rows compute junk, never stored; the bidirectional ones take the last
        // live row's range, so they stay inside the tile's reads too.
        uint absr = BIDIR ? p.pos + min(r0 + j, p.rows - 1u) : abs0 + j;
        uint2 range = flash2_kv_range<BIDIR>(p.mask_type, p.window, p.kv_len, absr);
        float m = M[jj];
        threadgroup const float2* ss2 = (threadgroup const float2*)(ss_in + j * SH);
        threadgroup half2* sp2 = (threadgroup half2*)(sp_out + j * SH);
        float2 scores[NP];
        bool2 valid[NP];
        float local_max = m;
        for (uint kk = 0; kk < NP; kk++) {
            scores[kk] = ss2[tiisg + 32u * kk] * scale2;
            uint c0 = ic + 64u * kk + 2u * tiisg;
            if (BIDIR && alibi_slope != 0.0f) {
                uint dist0 = (c0 >= absr) ? (c0 - absr) : (absr - c0);
                uint dist1 = (c0 + 1u >= absr) ? (c0 + 1u - absr) : (absr - c0 - 1u);
                scores[kk].x += alibi2 * (-(float)dist0);
                scores[kk].y += alibi2 * (-(float)dist1);
            }
            valid[kk] = bool2((c0 >= range.x) && (c0 < range.y),
                              (c0 + 1u >= range.x) && (c0 + 1u < range.y));
            local_max = max(local_max,
                            max(valid[kk].x ? scores[kk].x : -MAXFLOAT / 2,
                                valid[kk].y ? scores[kk].y : -MAXFLOAT / 2));
        }
        float mnew = simd_max(local_max);
        float ms = exp2(m - mnew);
        float local_sum = 0.0f;
        for (uint kk = 0; kk < NP; kk++) {
            float2 pw = float2(valid[kk].x ? exp2((scores[kk].x - mnew) + FLASH2_P_EXP_BIAS) : 0.0f,
                               valid[kk].y ? exp2((scores[kk].y - mnew) + FLASH2_P_EXP_BIAS) : 0.0f);
            half2 pwh = half2(pw);
            sp2[tiisg + 32u * kk] = pwh;
            local_sum += (float)pwh.x + (float)pwh.y;
        }
        S[jj] = S[jj] * ms + simd_sum(local_sum);
        M[jj] = mnew;
        if (WRITE_SMS && tiisg == 0u) sms[j] = ms;
        if (RESCALE_SO) {
            threadgroup float4* so4 = (threadgroup float4*)so + j * hd4;
            for (uint i = tiisg; i < hd4; i += 32u) so4[i] *= ms;
        }
    }
}

template<uint hd, uint NSG, uint C, bool BIDIR>
inline void attnflash2_body(device const half*  q,
                            device const half*  k,
                            device const half*  v,
                            device const float* sinks,
                            device float*       dst,
                            Flash2Args          p,
                            threadgroup half*   sq,    // Q tile (rows x hd, half)
                            threadgroup float*  so,    // O accumulator (rows x hd, f32)
                            threadgroup float*  ss,    // raw QK scores per KV block (rows x C)
                            threadgroup half*   sp,    // softmax weights P (rows x C, half)
                            uint3  tgpig,
                            ushort sgitg,
                            ushort tiisg) {
    constexpr uint QT = 8, NQ = QT / NSG, SH = C;

    uint ntq = (p.rows + QT - 1u) / QT;
    uint qt = tgpig.x % ntq;          // same-head tiles adjacent (SLC — see attnflash_f16kv)
    uint h  = tgpig.x / ntq;
    constexpr uint hd4 = hd / 4u;
    constexpr uint no = hd / (8u * NSG);   // O column fragments owned per simdgroup
    constexpr uint NC = (C / 8u) / NSG;    // score fragments owned per simdgroup
    uint kvh = h / (p.n_head / p.n_kv);
    uint r0 = qt * QT;
    uint abs0 = p.pos + r0;
    uint abs_max = p.pos + min(p.rows - 1u, r0 + QT - 1u);
    // First row's range bounds the tile below, the last live row's above (both grow with qpos).
    uint2 range_first = flash2_kv_range<BIDIR>(p.mask_type, p.window, p.kv_len, abs0);
    uint2 range_last = flash2_kv_range<BIDIR>(p.mask_type, p.window, p.kv_len, abs_max);
    uint lo_min = range_first.x;
    uint hi_min = range_first.y;
    uint lo_max = range_last.x;
    uint hi_max = range_last.y;
    float alibi_slope =
        (BIDIR && p.mask_type == 2u) ? alibi_slope_for_head(h, p.n_head, p.window) : 0.0f;
    ulong qstride = (ulong)p.n_head * hd;
    ulong kvstride = (ulong)p.n_kv * hd;

    flash2_stage_q<hd, NSG, true>(q, p.rows, r0, h, qstride, sq, so, sgitg, tiisg);

    float S[NQ];
    float M[NQ];
    for (uint jj = 0; jj < NQ; jj++) { S[jj] = 0.0f; M[jj] = -MAXFLOAT / 2; }

    uint ic_start = lo_min & ~(C - 1u);
    // On a wrapped ring (`cap_rows % C == 0`), map only the buffer base address modulo
    // `cap_rows` once before the loop and wrap by increment; every bound, mask, interior check,
    // and `nkeys` stays on logical `ic`.
    uint ic_row =
        (!BIDIR && p.cap_rows > 0u && ic_start >= p.cap_rows) ? (ic_start % p.cap_rows) : ic_start;
    for (uint ic = ic_start; ic < hi_max; ic += C) {
        // Phase 1: Q*K^T — pair (cc, cc+1) when both are live so `sq` loads once per pair.
        {
            device const half* pk = k + ((ulong)(ic_row + 8u * sgitg) * p.n_kv + kvh) * hd;
            threadgroup float* ps = ss + 8u * sgitg;
            for (uint cc = 0; cc < NC; cc += 2u) {
                bool live0 = ic + 8u * (sgitg + cc * NSG) < hi_max;
                bool live1 = (cc + 1u < NC) && (ic + 8u * (sgitg + (cc + 1u) * NSG) < hi_max);
                simdgroup_float8x8 mqk0 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 mqk1 = simdgroup_float8x8(0.0f);
                if (live0 && live1) {
                    device const half* pk1 = pk + (ulong)(8u * NSG) * kvstride;
                    for (uint i = 0; i < hd; i += 16u) {
                        simdgroup_half8x8 mq, mk0, mk1;
                        simdgroup_load(mq, sq + i, hd);
                        simdgroup_load(mk0, pk + i, kvstride, ulong2(0, 0), true);
                        simdgroup_load(mk1, pk1 + i, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, mq, mk0, mqk0);
                        simdgroup_multiply_accumulate(mqk1, mq, mk1, mqk1);
                        simdgroup_load(mq, sq + i + 8u, hd);
                        simdgroup_load(mk0, pk + i + 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_load(mk1, pk1 + i + 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, mq, mk0, mqk0);
                        simdgroup_multiply_accumulate(mqk1, mq, mk1, mqk1);
                    }
                } else if (live0) {
                    for (uint i = 0; i < hd; i += 16u) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, sq + i, hd);
                        simdgroup_load(mk, pk + i, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, mq, mk, mqk0);
                        simdgroup_load(mq, sq + i + 8u, hd);
                        simdgroup_load(mk, pk + i + 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, mq, mk, mqk0);
                    }
                }
                simdgroup_store(mqk0, ps, SH);
                if (cc + 1u < NC) {
                    simdgroup_store(mqk1, ps + 8u * NSG, SH);
                }
                pk += (ulong)(16u * NSG) * kvstride;
                ps += 16u * NSG;
            }
        }
        // Barrier A: orders `ss` writes from Phase 1 and finishes the prior step's `sp`/`so`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flash2_softmax<hd, NSG, C, BIDIR, false, true>(
            p, r0, abs0, ic, alibi_slope, ss, sp, so, nullptr, S, M, sgitg, tiisg);
        // Barrier B: orders `sp`/`so` writes from Phase 2 and finishes reads of `ss`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // O += P*V — interior blocks (every key live for all 8 rows) run the cooperative
        // simdgroup_matrix MMA; edge and 8-row diagonal blocks accumulate per-row directly into
        // `so`, skipping `pw == 0` so a non-finite V under a masked key never contaminates a
        // live row.
        if (ic >= lo_max && ic + C <= hi_min) {
            simdgroup_float8x8 lo[no];
            threadgroup float* sot = so + 8u * sgitg;
            for (uint ii = 0; ii < no; ii++) simdgroup_load(lo[ii], sot + 8u * NSG * ii, hd);
            device const half* pv = v + ((ulong)ic_row * p.n_kv + kvh) * hd + 8u * sgitg;
            flash_pv<no, NSG>(lo, sp, SH, pv, kvstride, C / 8u);
            for (uint ii = 0; ii < no; ii++) simdgroup_store(lo[ii], sot + 8u * NSG * ii, hd);
        } else {
            uint nkeys = min(C, hi_max - ic);
            for (uint jj = 0; jj < NQ; jj++) {
                uint j = jj * NSG + sgitg;
                if (r0 + j >= p.rows) continue;
                threadgroup float4* so4 = (threadgroup float4*)so + j * hd4;
                threadgroup const half* ps = sp + j * SH;
                for (uint kk = 0; kk < nkeys; kk++) {
                    float pw = (float)ps[kk];
                    if (pw != 0.0f) {
                        device const half4* pv4 =
                            (device const half4*)(v + ((ulong)(ic_row + kk) * p.n_kv + kvh) * hd);
                        for (uint i = tiisg; i < hd4; i += 32u) {
                            so4[i] += float4(pv4[i]) * pw;
                        }
                    }
                }
            }
        }
        ic_row += C;
        if (!BIDIR && p.cap_rows > 0u && ic_row == p.cap_rows) ic_row = 0u;
    }

    // Orders the last KV step's column-split `so` stores before the row-split O / S reads.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // O / S — same row split as the softmax (that simdgroup holds the row's S)
    for (uint jj = 0; jj < NQ; jj++) {
        uint j = jj * NSG + sgitg;
        if (r0 + j >= p.rows) continue;
        float sc = S[jj] == 0.0f ? 0.0f : 1.0f / S[jj];
        if (BIDIR && p.has_sinks != 0u && S[jj] != 0.0f) {
            // the sink joins the softmax max and denominator with no value row, as in
            // ATTNSPLIT_CANVAS_KERNEL's merge (M[jj] is in base-2 log space)
            float sink2 = sinks[h] * FLASH2_LOG2E;
            float gm = max(M[jj], sink2);
            float w = exp2(M[jj] - gm);
            sc = w / (S[jj] * w + exp2((sink2 - gm) + FLASH2_P_EXP_BIAS));
        }
        device float4* out = (device float4*)(dst + ((ulong)(r0 + j)) * qstride + (ulong)h * hd);
        threadgroup const float4* so4 = (threadgroup const float4*)so + j * hd4;
        for (uint i = tiisg; i < hd4; i += 32u) out[i] = so4[i] * sc;
    }
}

template<uint hd, uint NSG, uint C> // compile-time shape: fully unrolled, exact shared sizing
kernel void attnflash2_f16kv_t(device const half*  q   [[buffer(0)]],
                               device const half*  k   [[buffer(1)]],
                               device const half*  v   [[buffer(2)]],
                               device float*       dst [[buffer(3)]],
                               constant AttnParams& p  [[buffer(4)]],
                               uint3  tgpig [[threadgroup_position_in_grid]],
                               ushort sgitg [[simdgroup_index_in_threadgroup]],
                               ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup half  sq[8u * hd];
    threadgroup float so[8u * hd];
    threadgroup float ss[8u * C];
    threadgroup half  sp[8u * C];
    Flash2Args a = {p.rows, p.kv_len, p.n_head, p.n_kv, p.scale, p.window, p.pos, 0u, 0u, p.cap_rows};
    attnflash2_body<hd, NSG, C, false>(q, k, v, nullptr, dst, a, sq, so, ss, sp, tgpig, sgitg, tiisg);
}

template<uint hd, uint NSG, uint C>
kernel void attnflash2_canvas_f16kv_t(device const half*  q     [[buffer(0)]],
                                      device const half*  k     [[buffer(1)]],
                                      device const half*  v     [[buffer(2)]],
                                      device const float* sinks [[buffer(3)]],
                                      device float*       dst   [[buffer(4)]],
                                      constant AttnBidirParams& p [[buffer(5)]],
                                      uint3  tgpig [[threadgroup_position_in_grid]],
                                      ushort sgitg [[simdgroup_index_in_threadgroup]],
                                      ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup half  sq[8u * hd];
    threadgroup float so[8u * hd];
    threadgroup float ss[8u * C];
    threadgroup half  sp[8u * C];
    Flash2Args a = {p.rows, p.kv_len, p.n_head, p.n_kv, p.scale,
                    p.window, p.pos, p.mask_type, p.has_sinks, 0u};
    attnflash2_body<hd, NSG, C, true>(q, k, v, sinks, dst, a, sq, so, ss, sp, tgpig, sgitg, tiisg);
}

// Register-resident variant for hd=64 (`no = 2` O fragments per simdgroup, 4 floats/lane): keeps
// both `lo[no]` and `q_reg[hd/8]` in registers across the entire KV loop (eliminating threadgroup
// `so` rescale/load/store and repeated `sq` loads), pairs Q*K^T score fragments, and separates
// `ss` (scores) from `sp` (half softmax weights) so each KV step needs only two barriers.
// Wider head dims (`hd=128`, `hd=256`) stay on `attnflash2_body`'s threadgroup `so` path
// because keeping `lo[4..8]` live across Q*K^T and softmax triggers register-pressure and
// occupancy cliffs on Apple9.
template<uint hd, uint NSG, uint C>
inline void attnflash2_body_rego(device const half*  q,
                                 device const half*  k,
                                 device const half*  v,
                                 device float*       dst,
                                 Flash2Args          p,
                                 threadgroup half*   sq,      // Q tile (rows x hd, half)
                                 threadgroup float*  ss,      // raw QK scores per KV block (rows x C)
                                 threadgroup half*   sp,      // softmax weights P (rows x C, half)
                                 threadgroup float*  sms,     // per-row rescale factors (rows)
                                 threadgroup float*  sscale,  // per-row final norm factors (rows)
                                 uint3  tgpig,
                                 ushort sgitg,
                                 ushort tiisg) {
    constexpr uint QT = 8, NQ = QT / NSG, SH = C;
    constexpr uint no = hd / (8u * NSG);          // O column fragments owned per simdgroup
    constexpr uint NC = (C / 8u) / NSG;           // score fragments owned per simdgroup
    constexpr uint qk_tiles = hd / 8u;

    uint ntq = (p.rows + QT - 1u) / QT;
    uint qt = tgpig.x % ntq;                      // same-head tiles adjacent (SLC locality)
    uint h  = tgpig.x / ntq;
    uint kvh = h / (p.n_head / p.n_kv);
    uint r0 = qt * QT;
    uint abs0 = p.pos + r0;
    uint abs_max = p.pos + min(p.rows - 1u, r0 + QT - 1u);
    uint2 range_first = flash2_kv_range<false>(0u, p.window, 0u, abs0);
    uint2 range_last = flash2_kv_range<false>(0u, p.window, 0u, abs_max);
    uint lo_min = range_first.x;
    uint hi_min = range_first.y;
    uint lo_max = range_last.x;
    uint hi_max = range_last.y;
    ulong qstride = (ulong)p.n_head * hd;
    ulong kvstride = (ulong)p.n_kv * hd;
    // Apple Silicon simdgroup_float8x8 thread_elements() (row, col) layout matches SMM_KERNEL in
    // moe.metal. Apple does not document this mapping;
    // attention_flash2_partial_tile_register_acc_parity guards it here.
    uint r_lane = ((tiisg >> 2) & 4u) + ((tiisg >> 1) & 3u);
    uint c_lane = ((tiisg >> 2) & 2u) * 2u + (tiisg & 1u) * 2u;

    flash2_stage_q<hd, NSG, false>(q, p.rows, r0, h, qstride, sq, nullptr, sgitg, tiisg);

    simdgroup_half8x8 q_reg[qk_tiles];
    for (uint i = 0; i < qk_tiles; i++) {
        simdgroup_load(q_reg[i], sq + i * 8u, hd);
    }

    simdgroup_float8x8 lo[no];
    for (uint ii = 0; ii < no; ii++) lo[ii] = simdgroup_float8x8(0.0f);
    float S[NQ];
    float M[NQ];
    for (uint jj = 0; jj < NQ; jj++) { S[jj] = 0.0f; M[jj] = -MAXFLOAT / 2; }

    uint ic_start = lo_min & ~(C - 1u);
    // On a wrapped ring (`cap_rows % C == 0`), map only the buffer base address modulo
    // `cap_rows` once before the loop and wrap by increment; every bound, mask, interior check,
    // and `nkeys` stays on logical `ic`.
    uint ic_row =
        (p.cap_rows > 0u && ic_start >= p.cap_rows) ? (ic_start % p.cap_rows) : ic_start;
    for (uint ic = ic_start; ic < hi_max; ic += C) {
        // Phase 1: Q*K^T — pair (cc, cc+1) when both are live using register-resident `q_reg`.
        {
            device const half* pk = k + ((ulong)(ic_row + 8u * sgitg) * p.n_kv + kvh) * hd;
            threadgroup float* ps = ss + 8u * sgitg;
            for (uint cc = 0; cc < NC; cc += 2u) {
                bool live0 = ic + 8u * (sgitg + cc * NSG) < hi_max;
                bool live1 = (cc + 1u < NC) && (ic + 8u * (sgitg + (cc + 1u) * NSG) < hi_max);
                simdgroup_float8x8 mqk0 = simdgroup_float8x8(0.0f);
                simdgroup_float8x8 mqk1 = simdgroup_float8x8(0.0f);
                if (live0 && live1) {
                    device const half* pk1 = pk + (ulong)(8u * NSG) * kvstride;
                    for (uint i = 0; i < qk_tiles; i++) {
                        simdgroup_half8x8 mk0, mk1;
                        simdgroup_load(mk0, pk + i * 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_load(mk1, pk1 + i * 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, q_reg[i], mk0, mqk0);
                        simdgroup_multiply_accumulate(mqk1, q_reg[i], mk1, mqk1);
                    }
                } else if (live0) {
                    for (uint i = 0; i < qk_tiles; i++) {
                        simdgroup_half8x8 mk;
                        simdgroup_load(mk, pk + i * 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk0, q_reg[i], mk, mqk0);
                    }
                }
                simdgroup_store(mqk0, ps, SH);
                if (cc + 1u < NC) {
                    simdgroup_store(mqk1, ps + 8u * NSG, SH);
                }
                pk += (ulong)(16u * NSG) * kvstride;
                ps += 16u * NSG;
            }
        }
        // Barrier A: orders `ss` writes from Phase 1 and the prior step's `sp`/`sms` reads.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 2: exp2 online softmax — scores stay f32, P writes half to `sp`, `ms` to `sms`.
        flash2_softmax<hd, NSG, C, false, true, false>(
            p, r0, abs0, ic, 0.0f, ss, sp, nullptr, sms, S, M, sgitg, tiisg);
        // Barrier B: orders `sp`/`sms` writes from Phase 2 and finishes reads of `ss`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 3: rescale register-resident `lo` in place, then O += P*V.
        float ms_r = sms[r_lane];
        for (uint ii = 0; ii < no; ii++) {
            lo[ii].thread_elements()[0] *= ms_r;
            lo[ii].thread_elements()[1] *= ms_r;
        }
        if (ic >= lo_max && ic + C <= hi_min) {
            device const half* pv = v + ((ulong)ic_row * p.n_kv + kvh) * hd + 8u * sgitg;
            flash_pv<no, NSG>(lo, sp, SH, pv, kvstride, C / 8u);
        } else {
            uint nkeys = min(C, hi_max - ic);
            if (r0 + r_lane < p.rows) {
                threadgroup const half* ps_row = sp + r_lane * SH;
                for (uint kk = 0; kk < nkeys; kk++) {
                    float pw = (float)ps_row[kk];
                    if (pw != 0.0f) {
                        device const half* vr =
                            v + ((ulong)(ic_row + kk) * p.n_kv + kvh) * hd + 8u * sgitg + c_lane;
                        for (uint ii = 0; ii < no; ii++) {
                            lo[ii].thread_elements()[0] += (float)vr[8u * NSG * ii + 0u] * pw;
                            lo[ii].thread_elements()[1] += (float)vr[8u * NSG * ii + 1u] * pw;
                        }
                    }
                }
            }
        }
        ic_row += C;
        if (p.cap_rows > 0u && ic_row == p.cap_rows) ic_row = 0u;
    }

    // Publish per-row 1 / S into `sscale` (distinct from `sms`, so no pre-write barrier).
    for (uint jj = 0; jj < NQ; jj++) {
        uint j = jj * NSG + sgitg;
        if (r0 + j >= p.rows) continue;
        float sc = S[jj] == 0.0f ? 0.0f : 1.0f / S[jj];
        if (tiisg == 0u) sscale[j] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + r_lane < p.rows) {
        float sc_r = sscale[r_lane];
        device float* out =
            dst + ((ulong)(r0 + r_lane)) * qstride + (ulong)h * hd + 8u * sgitg + c_lane;
        for (uint ii = 0; ii < no; ii++) {
            out[8u * NSG * ii + 0u] = lo[ii].thread_elements()[0] * sc_r;
            out[8u * NSG * ii + 1u] = lo[ii].thread_elements()[1] * sc_r;
        }
    }
}

template<uint hd, uint NSG, uint C>
kernel void attnflash2_f16kv_rego_t(device const half*  q   [[buffer(0)]],
                                    device const half*  k   [[buffer(1)]],
                                    device const half*  v   [[buffer(2)]],
                                    device float*       dst [[buffer(3)]],
                                    constant AttnParams& p  [[buffer(4)]],
                                    uint3  tgpig [[threadgroup_position_in_grid]],
                                    ushort sgitg [[simdgroup_index_in_threadgroup]],
                                    ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup half  sq[8u * hd];
    threadgroup float ss[8u * C];
    threadgroup half  sp[8u * C];
    threadgroup float sms[8];
    threadgroup float sscale[8];
    Flash2Args a = {p.rows, p.kv_len, p.n_head, p.n_kv, p.scale, p.window, p.pos, 0u, 0u, p.cap_rows};
    attnflash2_body_rego<hd, NSG, C>(
        q, k, v, dst, a, sq, ss, sp, sms, sscale, tgpig, sgitg, tiisg);
}

// hd=64: sq 1KB + ss 2KB + sp 1KB + sms/sscale 64B = 4.1KB shared, 2 register-resident O frags + q_reg.
typedef decltype(attnflash2_f16kv_rego_t<64, 4, 64>) attnflash2_rego_t;
template [[host_name("attnflash2_f16kv_hd64")]]
kernel attnflash2_rego_t attnflash2_f16kv_rego_t<64, 4, 64>;
typedef decltype(attnflash2_f16kv_t<128, 4, 64>) attnflash2_t;
template [[host_name("attnflash2_f16kv_hd128")]] kernel attnflash2_t attnflash2_f16kv_t<128, 4, 64>;
// hd=256 (gemma): sq 4KB + so 8KB + ss 2KB + sp 1KB = 15KB shared, 8 O fragments per simdgroup.
template [[host_name("attnflash2_f16kv_hd256")]] kernel attnflash2_t attnflash2_f16kv_t<256, 4, 64>;
typedef decltype(attnflash2_f16kv_t<128, 4, 128>) attnflash2_c128_t;
template [[host_name("attnflash2_c128_f16kv_hd128")]]
kernel attnflash2_c128_t attnflash2_f16kv_t<128, 4, 128>;
// Deep wide-batch C=256 instantiations (cut barriers and rescale/so round-trips at deep KV):
// hd=64: sq 1KB + ss 8KB + sp 4KB + sms/sscale 64B = 13.1KB shared, register-resident O + q_reg.
typedef decltype(attnflash2_f16kv_rego_t<64, 4, 256>) attnflash2_c256_rego_t;
template [[host_name("attnflash2_c256_f16kv_hd64")]]
kernel attnflash2_c256_rego_t attnflash2_f16kv_rego_t<64, 4, 256>;
// hd=128: sq 2KB + so 4KB + ss 8KB + sp 4KB = 18KB shared.
typedef decltype(attnflash2_f16kv_t<128, 4, 256>) attnflash2_c256_t;
template [[host_name("attnflash2_c256_f16kv_hd128")]]
kernel attnflash2_c256_t attnflash2_f16kv_t<128, 4, 256>;
// DiffusionGemma's hd=256 sliding-window canvas layers: the same shared memory as hd=256 above.
typedef decltype(attnflash2_canvas_f16kv_t<256, 4, 64>) attnflash2_canvas_t;
template [[host_name("attnflash2_canvas_f16kv_hd256")]]
kernel attnflash2_canvas_t attnflash2_canvas_f16kv_t<256, 4, 64>;

// ---- GQA-packed, split-KV, register-resident-O cooperative flash attention for small-batch
// causal prefill (f16 KV cache, hd 64/128/256): packs all `gqa = n_head / n_kv` query heads
// sharing a KV head into the QT-row query tile so each KV row is read once per tile instead of
// `gqa` times, splits the active KV block range across `n_splits` threadgroups so few-tile
// launches occupy all GPU cores, and gives each simdgroup an independent KV slice with `O` held in
// registers (zero `threadgroup_barrier` inside the KV loop). Reads f32 `q` directly and converts
// to half during shared staging, eliminating the separate `cast_f32_f16` dispatch. Tail K
// fragment loads stop at `(abs_max + 1).next_multiple_of(8)` (exact `FlashKernel::Coop` read-fit
// contract). Diagonal blocks run a per-row scalar P*V pass skipping `pw == 0` so non-finite V
// under masked keys never enters a row that masks it; if any row in a simdgroup gets a non-finite
// score (e.g. a NaN query), subsequent rescales run per-row instead of via diagonal matrix multiply
// so one row's NaN never bleeds across the tile. A `static_assert` enforces `KV_SG >= 2` and
// `KV_SG * C > QT - 1` so no simdgroup can ever execute a partial-live V block followed by another
// block (keeping the fast diagonal `simdgroup_multiply` safe from live non-finite V leaks).
struct AttnGqaParams {
    uint rows;
    uint n_head;
    uint n_kv;
    float scale;
    uint pos;
    uint n_splits;
};

struct AttnReduceParams {
    uint rows;
    uint n_head;
    uint head_dim;
    uint n_splits;
};

template<uint hd, uint NSG, uint C, uint CSPLIT>
kernel void attnflash2_gqa_f16kv_t(device const float* q          [[buffer(0)]],
                                   device const half*  k          [[buffer(1)]],
                                   device const half*  v          [[buffer(2)]],
                                   device float*       dst        [[buffer(3)]],
                                   device float*       partial_o  [[buffer(4)]],
                                   device float*       partial_ml [[buffer(5)]],
                                   constant AttnGqaParams& p      [[buffer(6)]],
                                   uint3  tgpig [[threadgroup_position_in_grid]],
                                   ushort sgitg [[simdgroup_index_in_threadgroup]],
                                   ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr uint QT = 8u;
    constexpr uint NQ = QT / NSG;
    constexpr uint hd4 = hd / 4u;
    constexpr uint KV_SG = NSG / CSPLIT;
    static_assert(KV_SG >= 2u && C > QT - 1u,
                  "C > QT - 1 ensures at most two consecutive blocks are partial-live, and "
                  "KV_SG >= 2 ensures no simdgroup runs a partial-live block followed by another "
                  "block; relaxing this requires latching has_nonfinite_o from O");
    constexpr uint NO = (hd / 8u) / CSPLIT;
    constexpr uint NC = C / 8u;

    threadgroup half  sq[QT * hd];
    threadgroup float ss[NSG * QT * C];       // per-SG scores / float P; reused as merge_buf
    threadgroup float tgD[NSG * 64u];         // per-SG diagonal rescale / edge tmp_o
    threadgroup float tgM[NSG * QT];
    threadgroup float tgS[NSG * QT];

    uint kv_sg = sgitg / CSPLIT;
    uint col_sg = sgitg % CSPLIT;
    uint d_base = col_sg * (NO * 8u);

    uint gqa = p.n_head / p.n_kv;
    uint q_total = p.rows * gqa;
    uint ntq = (q_total + QT - 1u) / QT;
    uint split = tgpig.x % p.n_splits;
    uint tile = tgpig.x / p.n_splits;
    uint qt = tile % ntq;
    uint kvh = tile / ntq;
    uint q0 = qt * QT;

    // Stage f32 Q directly as f16 into shared, packing `gqa` query heads per row block.
    for (uint jj = 0u; jj < NQ; jj++) {
        uint j = jj * NSG + sgitg;
        uint q_idx = q0 + j;
        bool live = q_idx < q_total;
        uint q_clamped = live ? q_idx : (q_total - 1u);
        uint ti = q_clamped / gqa;
        uint h = kvh * gqa + (q_clamped % gqa);
        device const float4* q4 = (device const float4*)(q + ((ulong)ti * p.n_head + h) * hd);
        threadgroup half4* sq4 = (threadgroup half4*)sq + j * hd4;
        for (uint i = tiisg; i < hd4; i += 32u) {
            sq4[i] = live ? half4(q4[i]) : half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Active causal KV span over live rows in this tile, partitioned contiguously across `n_splits`.
    uint q_last = min(q0 + QT, q_total) - 1u;
    uint ti_min = q0 / gqa;
    uint ti_max = q_last / gqa;
    uint abs_min = p.pos + ti_min;
    uint abs_max = p.pos + ti_max;
    uint blk_end = (abs_max / C) + 1u;
    uint split_blk_lo = (uint)(((ulong)split * blk_end) / p.n_splits);
    uint split_blk_hi = (uint)(((ulong)(split + 1u) * blk_end) / p.n_splits);

    ulong kvstride = (ulong)p.n_kv * hd;
    uint row_j = tiisg >> 2;                  // 0..7 (4 lanes per query row)
    uint col_g = tiisg & 3u;                  // 0..3 (8 consecutive KV cols per lane)
    uint q_row_idx = q0 + row_j;
    bool row_live = q_row_idx < q_total;
    uint absr = p.pos + (q_row_idx / gqa);

    threadgroup float* ss_sg = ss + sgitg * (QT * C);
    threadgroup float* tgD_sg = tgD + sgitg * 64u;

    simdgroup_float8x8 oa[NO];
    for (uint ii = 0u; ii < NO; ii++) {
        oa[ii] = simdgroup_float8x8(0.0f);
    }
    float m_sg = -MAXFLOAT / 2;
    float s_sg = 0.0f;
    bool has_nonfinite_o = false;

    // Independent per-KV-simdgroup loop: zero threadgroup_barrier inside.
    for (uint blk = split_blk_lo + kv_sg; blk < split_blk_hi; blk += KV_SG) {
        uint ic = blk * C;
        // 1. Q * K^T (8 x C): guard every 8-row K fragment load at abs_max.
        {
            device const half* pk = k + ((ulong)ic * p.n_kv + kvh) * hd;
            threadgroup float* ps = ss_sg;
            for (uint cc = 0u; cc < NC; cc++) {
                simdgroup_float8x8 mqk = simdgroup_float8x8(0.0f);
                if (ic + 8u * cc <= abs_max) {
                    for (uint i = 0u; i < hd; i += 16u) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, sq + i, hd);
                        simdgroup_load(mk, pk + i, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                        simdgroup_load(mq, sq + i + 8u, hd);
                        simdgroup_load(mk, pk + i + 8u, kvstride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mqk, mq, mk, mqk);
                    }
                }
                simdgroup_store(mqk, ps, C);
                pk += 8ul * kvstride;
                ps += 8u;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax: 4 lanes per row, 8 cols (two float4) per lane.
        bool interior = (ic + C - 1u <= abs_min);
        threadgroup float4* ss4 = (threadgroup float4*)(ss_sg + row_j * C) + col_g * 2u;
        float4 r0 = ss4[0] * p.scale;
        float4 r1 = ss4[1] * p.scale;
        uint c_base = ic + col_g * 8u;
        bool v0 = row_live && (c_base + 0u <= absr);
        bool v1 = row_live && (c_base + 1u <= absr);
        bool v2 = row_live && (c_base + 2u <= absr);
        bool v3 = row_live && (c_base + 3u <= absr);
        bool v4 = row_live && (c_base + 4u <= absr);
        bool v5 = row_live && (c_base + 5u <= absr);
        bool v6 = row_live && (c_base + 6u <= absr);
        bool v7 = row_live && (c_base + 7u <= absr);

        bool score_nan = (v0 && isnan(r0.x)) || (v1 && isnan(r0.y))
                      || (v2 && isnan(r0.z)) || (v3 && isnan(r0.w))
                      || (v4 && isnan(r1.x)) || (v5 && isnan(r1.y))
                      || (v6 && isnan(r1.z)) || (v7 && isnan(r1.w));
        uint nf = score_nan ? 1u : 0u;
        nf |= simd_shuffle_xor(nf, 2u);
        nf |= simd_shuffle_xor(nf, 1u);
        score_nan = (nf != 0u);

        float lmax = m_sg;
        lmax = max(lmax, max(v0 ? r0.x : -MAXFLOAT / 2, v1 ? r0.y : -MAXFLOAT / 2));
        lmax = max(lmax, max(v2 ? r0.z : -MAXFLOAT / 2, v3 ? r0.w : -MAXFLOAT / 2));
        lmax = max(lmax, max(v4 ? r1.x : -MAXFLOAT / 2, v5 ? r1.y : -MAXFLOAT / 2));
        lmax = max(lmax, max(v6 ? r1.z : -MAXFLOAT / 2, v7 ? r1.w : -MAXFLOAT / 2));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2u));
        float mnew = score_nan ? NAN : max(lmax, simd_shuffle_xor(lmax, 1u));

        float4 p0 = float4(v0 ? exp(r0.x - mnew) : 0.0f,
                           v1 ? exp(r0.y - mnew) : 0.0f,
                           v2 ? exp(r0.z - mnew) : 0.0f,
                           v3 ? exp(r0.w - mnew) : 0.0f);
        float4 p1 = float4(v4 ? exp(r1.x - mnew) : 0.0f,
                           v5 ? exp(r1.y - mnew) : 0.0f,
                           v6 ? exp(r1.z - mnew) : 0.0f,
                           v7 ? exp(r1.w - mnew) : 0.0f);
        ss4[0] = p0;
        ss4[1] = p1;

        float lsum = (p0.x + p0.y) + (p0.z + p0.w) + (p1.x + p1.y) + (p1.z + p1.w);
        lsum += simd_shuffle_xor(lsum, 2u);
        lsum += simd_shuffle_xor(lsum, 1u);

        float corr = (s_sg == 0.0f || m_sg == mnew) ? 1.0f : exp(m_sg - mnew);
        bool any_rescale = simd_any(corr != 1.0f);
        bool any_nf = simd_any(!isfinite(mnew)) || has_nonfinite_o;
        if (any_rescale) {
            if (any_nf) {
                if (col_g == 0u) {
                    tgM[sgitg * QT + row_j] = corr;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ii = 0u; ii < NO; ii++) {
                    simdgroup_store(oa[ii], tgD_sg, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = tiisg; e < 64u; e += 32u) {
                        uint r = e >> 3;
                        tgD_sg[e] *= tgM[sgitg * QT + r];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(oa[ii], tgD_sg, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                if (col_g == 0u) {
                    threadgroup float* drow = tgD_sg + row_j * 8u;
                    for (uint cc = 0u; cc < 8u; cc++) {
                        drow[cc] = (cc == row_j) ? corr : 0.0f;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 df;
                simdgroup_load(df, tgD_sg, 8u);
                for (uint ii = 0u; ii < NO; ii++) {
                    simdgroup_float8x8 tmp;
                    simdgroup_multiply(tmp, df, oa[ii]);
                    oa[ii] = tmp;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        has_nonfinite_o = any_nf;
        s_sg = s_sg * corr + lsum;
        m_sg = mnew;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O += P * V.
        if (interior) {
            device const half* pv = v + ((ulong)ic * p.n_kv + kvh) * hd + d_base;
            for (uint cc = 0u; cc < NC; cc++) {
                simdgroup_float8x8 mp;
                simdgroup_load(mp, ss_sg + 8u * cc, C);
                for (uint ii = 0u; ii < NO; ii++) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, pv + 8u * ii, kvstride);
                    simdgroup_multiply_accumulate(oa[ii], mp, mv, oa[ii]);
                }
                pv += 8ul * kvstride;
            }
        } else {
            uint nkeys = min(C, abs_max - ic + 1u);
            for (uint ii = 0u; ii < NO; ii++) {
                simdgroup_store(oa[ii], tgD_sg, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tiisg; e < 64u; e += 32u) {
                    uint r = e >> 3;
                    uint d = e & 7u;
                    float acc = tgD_sg[e];
                    if (q0 + r < q_total) {
                        threadgroup const float* ps_r = ss_sg + r * C;
                        for (uint kk = 0u; kk < nkeys; kk++) {
                            float pw = ps_r[kk];
                            if (pw != 0.0f) {
                                acc += pw * (float)v[((ulong)(ic + kk) * p.n_kv + kvh) * hd + d_base + ii * 8u + d];
                            }
                        }
                    }
                    tgD_sg[e] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(oa[ii], tgD_sg, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final KV_SG merge per column slice (1 KB reused from `ss` for any head_dim).
    if (col_g == 0u) {
        tgM[sgitg * QT + row_j] = m_sg;
        tgS[sgitg * QT + row_j] = s_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -INFINITY;
    for (uint kv = 0u; kv < KV_SG; kv++) {
        uint sg = kv * CSPLIT + col_sg;
        float ls = tgS[sg * QT + row_j];
        float ms = tgM[sg * QT + row_j];
        if (ls != 0.0f) {
            gm = max(gm, ms);
        }
    }
    float gl = 0.0f;
    float w[KV_SG];
    for (uint kv = 0u; kv < KV_SG; kv++) {
        uint sg = kv * CSPLIT + col_sg;
        float ls = tgS[sg * QT + row_j];
        float ms = tgM[sg * QT + row_j];
        w[kv] = (ls != 0.0f) ? exp(ms - gm) : 0.0f;
        gl += ls * w[kv];
    }

    threadgroup float* merge_buf = ss;
    for (uint ii = 0u; ii < NO; ii++) {
        simdgroup_store(oa[ii], merge_buf + sgitg * 64u, 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kv_sg == 0u && row_live) {
            uint ti = q_row_idx / gqa;
            uint h = kvh * gqa + (q_row_idx % gqa);
            uint d0 = d_base + ii * 8u + col_g * 2u;
            float inv_gl = (p.n_splits == 1u) ? ((gl == 0.0f) ? 0.0f : (1.0f / gl)) : 1.0f;
            float v0 = 0.0f;
            float v1 = 0.0f;
            for (uint kv = 0u; kv < KV_SG; kv++) {
                uint sg = kv * CSPLIT + col_sg;
                float ws = w[kv];
                if (ws != 0.0f) {
                    v0 += merge_buf[sg * 64u + row_j * 8u + col_g * 2u + 0u] * ws;
                    v1 += merge_buf[sg * 64u + row_j * 8u + col_g * 2u + 1u] * ws;
                }
            }
            device float* out_ptr = (p.n_splits == 1u)
                ? (dst + ((ulong)ti * p.n_head + h) * hd + d0)
                : (partial_o + (((ulong)split * p.rows + ti) * p.n_head + h) * hd + d0);
            out_ptr[0] = v0 * inv_gl;
            out_ptr[1] = v1 * inv_gl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_splits > 1u && kv_sg == 0u && col_sg == 0u && col_g == 0u && row_live) {
        uint ti = q_row_idx / gqa;
        uint h = kvh * gqa + (q_row_idx % gqa);
        ulong ml_idx = (((ulong)split * p.rows + ti) * p.n_head + h) * 2u;
        partial_ml[ml_idx + 0u] = (gl == 0.0f) ? -INFINITY : gm;
        partial_ml[ml_idx + 1u] = gl;
    }
}

typedef decltype(attnflash2_gqa_f16kv_t<64, 4, 32, 1>) attnflash2_gqa_hd64_t;
template [[host_name("attnflash2_gqa_f16kv_hd64")]] kernel attnflash2_gqa_hd64_t attnflash2_gqa_f16kv_t<64, 4, 32, 1>;
typedef decltype(attnflash2_gqa_f16kv_t<128, 4, 32, 2>) attnflash2_gqa_hd128_t;
template [[host_name("attnflash2_gqa_f16kv_hd128")]] kernel attnflash2_gqa_hd128_t attnflash2_gqa_f16kv_t<128, 4, 32, 2>;
typedef decltype(attnflash2_gqa_f16kv_t<256, 4, 32, 2>) attnflash2_gqa_hd256_t;
template [[host_name("attnflash2_gqa_f16kv_hd256")]] kernel attnflash2_gqa_hd256_t attnflash2_gqa_f16kv_t<256, 4, 32, 2>;

// Reduction kernel for split-KV `attnflash2_gqa_f16kv_*`: one simdgroup (32 lanes) per (row, head).
// `tg_w` size matches `policy::ATTN_GQA_MAX_SPLITS` (32).
constant constexpr uint ATTN_GQA_MAX_SPLITS = 32u;
kernel void attnflash2_gqa_reduce_f32(device const float* partial_o  [[buffer(0)]],
                                      device const float* partial_ml [[buffer(1)]],
                                      device float*       dst        [[buffer(2)]],
                                      constant AttnReduceParams& p   [[buffer(3)]],
                                      uint3 tgpig [[threadgroup_position_in_grid]],
                                      uint  lane  [[thread_index_in_simdgroup]]) {
    uint pair = tgpig.x;
    uint total_pairs = p.rows * p.n_head;
    if (pair >= total_pairs) return;
    ulong pair_stride = (ulong)total_pairs;
    ulong out_base = (ulong)pair * p.head_dim;

    float lm = -INFINITY;
    if (lane < p.n_splits) {
        ulong ml_idx = ((ulong)lane * pair_stride + pair) * 2u;
        float ms = partial_ml[ml_idx + 0u];
        float ls = partial_ml[ml_idx + 1u];
        if (ls != 0.0f) {
            lm = ms;
        }
    }
    float gm = simd_max(lm);

    threadgroup float tg_w[ATTN_GQA_MAX_SPLITS];
    float ll = 0.0f;
    if (lane < p.n_splits) {
        ulong ml_idx = ((ulong)lane * pair_stride + pair) * 2u;
        float ms = partial_ml[ml_idx + 0u];
        float ls = partial_ml[ml_idx + 1u];
        float ws = (ls != 0.0f) ? exp(ms - gm) : 0.0f;
        tg_w[lane] = ws;
        ll = ls * ws;
    }
    float gl = simd_sum(ll);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (gl == 0.0f) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dst[out_base + d] = 0.0f;
        }
        return;
    }
    float inv_gl = 1.0f / gl;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; s++) {
            float ws = tg_w[s];
            if (ws != 0.0f) {
                acc += partial_o[((ulong)s * pair_stride + pair) * p.head_dim + d] * ws;
            }
        }
        dst[out_base + d] = acc * inv_gl;
    }
}

// Shared single 32-key block step for `attnvec_body` (`O_REG = false`, accumulating into
// threadgroup `so4`) and `attnvec_split_body` (`O_REG = true`, accumulating into register `o_reg`).
// Callers seed `M = -MAXFLOAT / 2`: MSL `max(x, y)` drops NaN with either floor and `exp(s - M)`
// stays NaN either way, while the finite floor keeps `M` finite on an all-masked block so `ms`
// never computes `exp(-INF - (-INF))`, and keeps each simdgroup's `M` finite in the merge.
// Published `partial_ml` values may still be `-INFINITY` on purpose (an empty split writes
// `(-INFINITY, 0)` and the merge writes `-INFINITY` when its sum is `0`; the reduce skips both).
template<uint hd, uint C, uint NE, uint NL, uint NI, bool O_REG>
inline void attnvec_block_step(device const half4* k4,
                               device const half4* v4,
                               threadgroup const float4* sq4,
                               threadgroup float* ss,
                               threadgroup float4* so4,
                               thread float4* o_reg,
                               thread float& S,
                               thread float& M,
                               uint ic, uint lo, uint abs, uint kvl,
                               uint kvh, uint n_kv, uint cap_rows, float scale,
                               uint tx, uint ty, ushort tiisg) {
    constexpr uint hd4 = hd / 4u;
    // Q*K^T — each (ty, tx) fold: row ic + NE*cc + ty, 8-lane split of the hd dot.
    {
        float mqk[C / NE];
        for (uint cc = 0u; cc < C / NE; cc++) {
            // clamp tail rows into the cache; their scores are masked below
            uint rc = min(ic + NE * cc + ty, kvl - 1u);
            uint rr = attn_kv_row(rc, cap_rows);
            device const half4* pk = k4 + ((ulong)rr * n_kv + kvh) * hd4;
            float acc = 0.0f;
            for (uint ii = 0u; ii < NI; ii++)
                acc += dot(float4(pk[ii * NL + tx]), sq4[ii * NL + tx]);
            // fold the 8 tx-lane partials of each row
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            mqk[cc] = simd_shuffle(acc, NL * ty);  // broadcast row sum within the ty group
        }
        ss[NE * tx + ty] = mqk[tx];  // lane (tx, ty) stores score of row ic + NE*tx + ty
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // online softmax — one pass over the whole 32-score block
    {
        float s = ss[tiisg] * scale;
        uint jkv = ic + tiisg;
        bool valid = (jkv >= lo) && (jkv <= abs);
        float m = M;
        M = simd_max(max(M, valid ? s : -MAXFLOAT / 2));
        float ms = exp(m - M);
        float vs = valid ? exp(s - M) : 0.0f;
        S = S * ms + simd_sum(vs);
        ss[tiisg] = vs;
        if (ty == 0u) {
            for (uint ii = 0u; ii < NI; ii++) {
                if (O_REG) {
                    o_reg[ii] *= ms;
                } else {
                    so4[ii * NL + tx] *= ms;
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // O += P*V — same (ty, tx) fold as Q*K^T, accumulated into the ty==0 lanes' columns.
    // Skip V loads when `pw == 0` so a non-finite V under a masked key (window edge or
    // past-causal row) never contaminates the sum via `0 * non-finite`.
    {
        float4 lov[NI];
        for (uint ii = 0u; ii < NI; ii++) lov[ii] = float4(0.0f);
        for (uint cc = 0u; cc < C / NE; cc++) {
            float pw = ss[NE * cc + ty];
            if (pw != 0.0f) {
                uint rc = min(ic + NE * cc + ty, kvl - 1u);
                uint rr = attn_kv_row(rc, cap_rows);
                device const half4* pv = v4 + ((ulong)rr * n_kv + kvh) * hd4;
                for (uint ii = 0u; ii < NI; ii++)
                    lov[ii] += float4(pv[ii * NL + tx]) * pw;
            }
        }
        for (uint ii = 0u; ii < NI; ii++) {
            lov[ii] += simd_shuffle_down(lov[ii], 16);
            lov[ii] += simd_shuffle_down(lov[ii], 8);
        }
        if (ty == 0u) {
            for (uint ii = 0u; ii < NI; ii++) {
                if (O_REG) {
                    o_reg[ii] += lov[ii];
                } else {
                    so4[ii * NL + tx] += lov[ii];
                }
            }
        }
    }
}

// ---- Vector flash attention for decode (f16 KV cache, hd 64 or 128, one query row per
// threadgroup): the llama.cpp `kernel_flash_attn_ext_vec` structure. NSG simdgroups each own
// interleaved C=32-position KV blocks with a PRIVATE online softmax, merged once at the end by a
// log2 tree — same split-KV idea as attnsplit32 above, but each simdgroup step handles 32
// positions instead of 1: lanes fold as (ty, tx) = 4 KV rows x 8-lane dots, a shuffle tree
// reduces the 8 partials per row, and ONE simd_max/simd_sum softmax pass covers the whole block.
// That cuts the serial chain per simdgroup from kv_len/NSG simd reductions to kv_len/(NSG*32)
// block passes — the attnsplit kernels are latency-bound on exactly that chain at long context.
// Q stays f32 in shared (no rounding: f32 dots over exactly-widened f16 K/V, same numeric class
// as attnsplit32, only reassociated). Tail positions clamp their row pointer to kv_len-1 and are
// masked in the softmax, so reads never leave the cache. O accumulates in shared per simdgroup
// (ty==0 lanes own hd/32 float4 columns each after the fold).
// The body is a plain inline function so the static kernel (baked pos/kv_len from AttnParams)
// and the DYNAMIC-POS kernel (pos read from the bound positions buffer — the decode-replay
// contract, where one recorded dispatch is replayed every token) share it exactly.

template<uint hd, uint NSG>
inline void attnvec_body(device const float* q,
                         device const half*  k,
                         device const half*  v,
                         device float*       dst,
                         constant AttnParams& p,
                         uint abs, uint kvl,
                         threadgroup float* sq,
                         threadgroup float* ssc,
                         threadgroup float* so,
                         uint3  tgpig,
                         ushort sgitg,
                         ushort tiisg) {
    constexpr uint C = 32, NE = 4, NL = 32u / NE;  // 4 KV rows x 8-lane dots per simdgroup pass
    constexpr uint hd4 = hd / 4u;
    constexpr uint NI = hd4 / NL;                  // float4s per lane per row (2 or 4)

    uint tg = tgpig.x;
    uint ti = tg / p.n_head;
    uint h  = tg % p.n_head;
    uint kvh = h / (p.n_head / p.n_kv);
    uint lo = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;
    uint tx = tiisg % NL, ty = tiisg / NL;

    {
        device const float4* q4 = (device const float4*)(q + ((ulong)ti * p.n_head + h) * hd);
        threadgroup float4* sq4 = (threadgroup float4*)sq;
        for (uint i = sgitg * 32u + tiisg; i < hd4; i += NSG * 32u) sq4[i] = q4[i];
    }
    threadgroup float* ss = ssc + sgitg * C;
    threadgroup float4* so4 = (threadgroup float4*)so + sgitg * hd4;
    if (ty == 0) {
        for (uint ii = 0; ii < NI; ii++) so4[ii * NL + tx] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S = 0.0f, M = -MAXFLOAT / 2;
    device const half4* k4 = (device const half4*)k;
    device const half4* v4 = (device const half4*)v;
    threadgroup const float4* sq4 = (threadgroup const float4*)sq;

    for (uint ic = sgitg * C; ic <= abs; ic += NSG * C) {
        if (ic + C <= lo) continue;   // whole block below the window (uniform per simdgroup)
        attnvec_block_step<hd, C, NE, NL, NI, false>(
            k4, v4, sq4, ss, so4, nullptr, S, M,
            ic, lo, abs, kvl, kvh, p.n_kv, p.cap_rows, p.scale, tx, ty, tiisg);
    }

    // publish (S, M) for the merge (scores are dead)
    if (tiisg == 0) { ss[0] = S; ss[1] = M; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // log2 merge of the per-simdgroup partials
    for (uint rr = NSG / 2u; rr > 0u; rr >>= 1u) {
        if (sgitg < rr) {
            float s0 = ss[0], s1 = ssc[(sgitg + rr) * C + 0];
            float m0 = ss[1], m1 = ssc[(sgitg + rr) * C + 1];
            float mm = max(m0, m1);
            float ms0 = exp(m0 - mm), ms1 = exp(m1 - mm);
            if (tiisg == 0) { ss[0] = s0 * ms0 + s1 * ms1; ss[1] = mm; }
            threadgroup float4* sob = (threadgroup float4*)so + (sgitg + rr) * hd4;
            for (uint i = tiisg; i < hd4; i += 32u) so4[i] = so4[i] * ms0 + sob[i] * ms1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgitg == 0) {
        float sinv = ssc[0] == 0.0f ? 0.0f : 1.0f / ssc[0];
        device float4* out = (device float4*)(dst + ((ulong)ti * p.n_head + h) * hd);
        for (uint i = tiisg; i < hd4; i += 32u) out[i] = so4[i] * sinv;
    }
}

template<uint hd, uint NSG>
kernel void attnvec_f16kv_t(device const float* q   [[buffer(0)]],
                            device const half*  k   [[buffer(1)]],
                            device const half*  v   [[buffer(2)]],
                            device float*       dst [[buffer(3)]],
                            constant AttnParams& p  [[buffer(4)]],
                            uint3  tgpig [[threadgroup_position_in_grid]],
                            ushort sgitg [[simdgroup_index_in_threadgroup]],
                            ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sq[hd];
    threadgroup float ssc[NSG * 32];               // per-simdgroup scores, then P; (S, M) at merge
    threadgroup float so[NSG * hd];                // per-simdgroup O partials
    uint abs = p.pos + tgpig.x / p.n_head;
    attnvec_body<hd, NSG>(q, k, v, dst, p, abs, p.kv_len, sq, ssc, so, tgpig, sgitg, tiisg);
}

// Dynamic-pos variant for decode replay: `pos` comes from the bound positions buffer (updated by
// the host every token) instead of the recorded AttnParams, whose baked pos/kv_len are stale by
// the second replay. rows is 1 on this path, so kv_len is exactly pos + 1.
template<uint hd, uint NSG>
kernel void attnvec_dyn_f16kv_t(device const float* q    [[buffer(0)]],
                                device const half*  k    [[buffer(1)]],
                                device const half*  v    [[buffer(2)]],
                                device float*       dst  [[buffer(3)]],
                                device const int*   posb [[buffer(4)]],
                                constant AttnParams& p   [[buffer(5)]],
                                uint3  tgpig [[threadgroup_position_in_grid]],
                                ushort sgitg [[simdgroup_index_in_threadgroup]],
                                ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sq[hd];
    threadgroup float ssc[NSG * 32];
    threadgroup float so[NSG * hd];
    uint abs = (uint)posb[0];
    attnvec_body<hd, NSG>(q, k, v, dst, p, abs, abs + 1u, sq, ssc, so, tgpig, sgitg, tiisg);
}

typedef decltype(attnvec_f16kv_t<64, 32>) attnvec_t;
template [[host_name("attnvec_f16kv_hd64")]]  kernel attnvec_t attnvec_f16kv_t<64, 32>;
template [[host_name("attnvec_f16kv_hd128")]] kernel attnvec_t attnvec_f16kv_t<128, 32>;
typedef decltype(attnvec_dyn_f16kv_t<64, 32>) attnvec_dyn_t;
template [[host_name("attnvec_dyn_f16kv_hd64")]]  kernel attnvec_dyn_t attnvec_dyn_f16kv_t<64, 32>;
template [[host_name("attnvec_dyn_f16kv_hd128")]] kernel attnvec_dyn_t attnvec_dyn_f16kv_t<128, 32>;
// hd=256 (gemma) drops to NSG=16: the per-simdgroup O partials are NSG*hd*4 bytes — 32 KB at
// NSG=32/hd=256, over the whole threadgroup budget before sq/ssc. 16 simdgroups still cut the
// serial chain 16x vs the plain split kernel; the merge tree just starts one level lower.
template [[host_name("attnvec_f16kv_hd256")]]     kernel attnvec_t     attnvec_f16kv_t<256, 16>;
template [[host_name("attnvec_dyn_f16kv_hd256")]] kernel attnvec_dyn_t attnvec_dyn_f16kv_t<256, 16>;

// ---- Multi-threadgroup split-KV decode attention for under-subscribed f16 hd=256 launches.
// Single-row models with few query heads (e.g. 4 or 8) launch too few threadgroups in
// `attnvec_f16kv_hd256` to fill Apple Silicon GPUs. Splitting the live 32-key KV blocks across
// `n_splits` threadgroups per head raises occupancy while keeping `o_reg` in registers inside the
// KV loop (writing `so_m` only once at the end for the NSG merge). Empty splits write `(-inf, 0)`
// to `partial_ml` and skip `partial_o`; `attnvec_split_reduce_f32` merges the non-empty splits.
struct AttnVecSplitParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float scale;
    uint window;
    uint pos;
    uint cap_rows;
    uint n_splits;
};

template<uint hd, uint NSG>
inline void attnvec_split_body(device const float* q,
                               device const half*  k,
                               device const half*  v,
                               device float*       partial_o,
                               device float*       partial_ml,
                               constant AttnVecSplitParams& p,
                               uint abs, uint kvl,
                               threadgroup float* sq,
                               threadgroup float* ssc,
                               threadgroup float* so_m,
                               uint3  tgpig,
                               ushort sgitg,
                               ushort tiisg) {
    constexpr uint C = 32u, NE = 4u, NL = 32u / NE;
    constexpr uint hd4 = hd / 4u;
    constexpr uint NI = hd4 / NL;

    uint split = tgpig.x % p.n_splits;
    uint h     = tgpig.x / p.n_splits;
    uint kvh   = h / (p.n_head / p.n_kv);
    uint lo    = (p.window > 0u && abs + 1u > p.window) ? (abs + 1u - p.window) : 0u;
    uint first_blk  = lo / C;
    uint last_blk   = abs / C;
    uint total_blks = last_blk - first_blk + 1u;
    uint b0 = first_blk + (uint)(((ulong)total_blks * split) / p.n_splits);
    uint b1 = first_blk + (uint)(((ulong)total_blks * (split + 1u)) / p.n_splits);
    if (b0 >= b1) {
        if (sgitg == 0u && tiisg == 0u) {
            ulong ml_idx = ((ulong)split * p.n_head + h) * 2u;
            partial_ml[ml_idx + 0u] = -INFINITY;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    uint tx = tiisg % NL, ty = tiisg / NL;
    {
        device const float4* q4 = (device const float4*)(q + (ulong)h * hd);
        threadgroup float4* sq4 = (threadgroup float4*)sq;
        for (uint i = sgitg * 32u + tiisg; i < hd4; i += NSG * 32u) sq4[i] = q4[i];
    }
    threadgroup float* ss = ssc + sgitg * C;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Seed M = -MAXFLOAT / 2 (see attnvec_block_step) so all-masked blocks and per-simdgroup merges keep M finite.
    float S = 0.0f, M = -MAXFLOAT / 2;
    float4 o_reg[NI];
    for (uint ii = 0u; ii < NI; ii++) o_reg[ii] = float4(0.0f);

    device const half4* k4 = (device const half4*)k;
    device const half4* v4 = (device const half4*)v;
    threadgroup const float4* sq4 = (threadgroup const float4*)sq;
    uint ic_end = b1 * C;

    for (uint ic = (b0 + sgitg) * C; ic < ic_end; ic += NSG * C) {
        attnvec_block_step<hd, C, NE, NL, NI, true>(
            k4, v4, sq4, ss, nullptr, o_reg, S, M,
            ic, lo, abs, kvl, kvh, p.n_kv, p.cap_rows, p.scale, tx, ty, tiisg);
    }

    if (tiisg == 0u) { ss[0] = S; ss[1] = M; }
    if (ty == 0u) {
        threadgroup float4* so4 = (threadgroup float4*)so_m + sgitg * hd4;
        for (uint ii = 0u; ii < NI; ii++) so4[ii * NL + tx] = o_reg[ii];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float gm = -INFINITY;
        for (uint sg = 0u; sg < NSG; sg++) {
            float ls = ssc[sg * C + 0u];
            float ms = ssc[sg * C + 1u];
            if (ls != 0.0f) gm = max(gm, ms);
        }
        float gl = 0.0f;
        float w[NSG];
        for (uint sg = 0u; sg < NSG; sg++) {
            float ls = ssc[sg * C + 0u];
            float ms = ssc[sg * C + 1u];
            w[sg] = (ls != 0.0f && gm > -INFINITY) ? exp(ms - gm) : 0.0f;
            gl += ls * w[sg];
        }
        device float4* out4 = (device float4*)(partial_o + ((ulong)split * p.n_head + h) * hd);
        for (uint i = tiisg; i < hd4; i += 32u) {
            float4 acc = float4(0.0f);
            for (uint sg = 0u; sg < NSG; sg++) {
                float ws = w[sg];
                if (ws != 0.0f) acc += ((threadgroup float4*)so_m)[sg * hd4 + i] * ws;
            }
            out4[i] = acc;
        }
        if (tiisg == 0u) {
            ulong ml_idx = ((ulong)split * p.n_head + h) * 2u;
            partial_ml[ml_idx + 0u] = (gl == 0.0f) ? -INFINITY : gm;
            partial_ml[ml_idx + 1u] = gl;
        }
    }
}

template<uint hd, uint NSG>
kernel void attnvec_split_f16kv_t(device const float* q          [[buffer(0)]],
                                  device const half*  k          [[buffer(1)]],
                                  device const half*  v          [[buffer(2)]],
                                  device float*       partial_o  [[buffer(3)]],
                                  device float*       partial_ml [[buffer(4)]],
                                  constant AttnVecSplitParams& p [[buffer(5)]],
                                  uint3  tgpig [[threadgroup_position_in_grid]],
                                  ushort sgitg [[simdgroup_index_in_threadgroup]],
                                  ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sq[hd];
    threadgroup float ssc[NSG * 32u];
    threadgroup float so_m[NSG * hd];
    uint abs = p.pos;
    attnvec_split_body<hd, NSG>(
        q, k, v, partial_o, partial_ml, p, abs, p.kv_len, sq, ssc, so_m, tgpig, sgitg, tiisg);
}

template<uint hd, uint NSG>
kernel void attnvec_dyn_split_f16kv_t(device const float* q          [[buffer(0)]],
                                      device const half*  k          [[buffer(1)]],
                                      device const half*  v          [[buffer(2)]],
                                      device float*       partial_o  [[buffer(3)]],
                                      device float*       partial_ml [[buffer(4)]],
                                      device const int*   posb       [[buffer(5)]],
                                      constant AttnVecSplitParams& p [[buffer(6)]],
                                      uint3  tgpig [[threadgroup_position_in_grid]],
                                      ushort sgitg [[simdgroup_index_in_threadgroup]],
                                      ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float sq[hd];
    threadgroup float ssc[NSG * 32u];
    threadgroup float so_m[NSG * hd];
    uint abs = (uint)posb[0];
    attnvec_split_body<hd, NSG>(
        q, k, v, partial_o, partial_ml, p, abs, abs + 1u, sq, ssc, so_m, tgpig, sgitg, tiisg);
}

typedef decltype(attnvec_split_f16kv_t<256, 8>) attnvec_split_t;
typedef decltype(attnvec_dyn_split_f16kv_t<256, 8>) attnvec_dyn_split_t;
template [[host_name("attnvec_split_f16kv_hd256")]]     kernel attnvec_split_t     attnvec_split_f16kv_t<256, 8>;
template [[host_name("attnvec_dyn_split_f16kv_hd256")]] kernel attnvec_dyn_split_t attnvec_dyn_split_f16kv_t<256, 8>;

// Reduction pass for `attnvec_split_*` (one simdgroup per head, `n_splits <= 32`).
kernel void attnvec_split_reduce_f32(device const float* partial_o  [[buffer(0)]],
                                     device const float* partial_ml [[buffer(1)]],
                                     device float*       dst        [[buffer(2)]],
                                     constant AttnVecSplitParams& p [[buffer(3)]],
                                     uint3 tgpig [[threadgroup_position_in_grid]],
                                     uint  lane  [[thread_index_in_simdgroup]]) {
    uint h = tgpig.x;
    if (h >= p.n_head) return;
    float lm = -INFINITY;
    if (lane < p.n_splits) {
        ulong ml_idx = ((ulong)lane * p.n_head + h) * 2u;
        if (partial_ml[ml_idx + 1u] != 0.0f) lm = partial_ml[ml_idx + 0u];
    }
    float gm = simd_max(lm);
    threadgroup float tg_w[32];
    float ll = 0.0f;
    if (lane < p.n_splits) {
        ulong ml_idx = ((ulong)lane * p.n_head + h) * 2u;
        float ms = partial_ml[ml_idx + 0u];
        float ls = partial_ml[ml_idx + 1u];
        float ws = (ls != 0.0f && gm > -INFINITY) ? exp(ms - gm) : 0.0f;
        tg_w[lane] = ws;
        ll = ls * ws;
    }
    float gl = simd_sum(ll);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float inv_gl = (gl == 0.0f) ? 0.0f : (1.0f / gl);
    uint hd4 = p.head_dim / 4u;
    device float4* out4 = (device float4*)(dst + (ulong)h * p.head_dim);
    for (uint i = lane; i < hd4; i += 32u) {
        float4 acc = float4(0.0f);
        for (uint sp = 0u; sp < p.n_splits; sp++) {
            float ws = tg_w[sp];
            if (ws != 0.0f) {
                acc += ((device const float4*)(partial_o + ((ulong)sp * p.n_head + h) * p.head_dim))[i] * ws;
            }
        }
        out4[i] = acc * inv_gl;
    }
}

// ---- MLA attention (DeepSeek V2/V3 absorbed form). One thread per (token, head): load the head's
// q, absorb q_nope via wk_b[h]^T, rope q_pe internally, two-pass SDPA over the f16 KV cache, then
// project the accumulated V through wv_b[h]. The KV cache holds ONE row per token (key_len =
// kv_lora_rank + qk_rope_dim wide, 576 for V3); V is the first kv_lora_rank columns — aliased from
// K, no separate v_cache. The q_pe half of each query head is APPLIED ROPE internally here
// (matching the CPU kernel); the graph passes raw q_pe. Faithful port of the Vulkan mla.comp — the
// Metal f16 cache is `device half*` (one half per element), so unlike mla.comp there is no
// u32-packed-pair bit unpacking: index it directly. The body lives in the shared inline
// `mla_f16kv_one`; `mla_f16kv_ff` is the YaRN freq_factors twin (see below).
//
// `mla_f16kv_one`'s two scratch arrays are FIXED-size private arrays sized for DeepSeek V2/V3
// (kv_lora_rank 512, qk_rope_dim 64), and they are the kernel's only hard dimension limits. A
// kernel cannot reject a dispatch, so the HOST enforces them: `MLA_MAX_KEY_LEN` /
// `MLA_MAX_KV_LORA_RANK` in `src/exec/attention_mla.rs` mirror these two numbers, are asserted
// equal to them by the `mla_shader_bounds_match_host` test (which parses THIS file), and the
// `Op::Mla` arm fails loudly with the offending dims before encoding.
constant constexpr uint MLA_MAX_KEY_LEN = 576;       // kv_lora_rank + qk_rope_dim
constant constexpr uint MLA_MAX_KV_LORA_RANK = 512;  // kv_lora_rank

struct MlaParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint q_head_dim;       // qk_nope_dim + qk_rope_dim
    uint kv_lora_rank;
    uint qk_nope_dim;
    uint qk_rope_dim;
    uint v_head_dim;
    float scale;
    uint pos;              // first token position
    uint mask_type;        // 0 = causal, 1 = sliding window, 2 = canvas
    uint window;
    float theta;
    uint cache_cap_rows;   // ring-buffer row capacity (0 or >= kv_len = full context)
    uint canvas_lo;        // `AttnMask::Canvas { lo }` lower bound; read on mask_type == 2 only
    uint has_sinks;        // != 0: `sinks[h]` joins softmax max and denominator
};

// `kbias` (when `has_bias`) is the additive per-(query row, key) score mask `Op::Mla::key_bias`,
// `[rows, kv_len]` f32 — deepseek32's lightning-indexer top-k, 0 on the selected keys and -inf
// elsewhere. Indexed by KEY POSITION, not by the ring cache row.
static inline void mla_f16kv_one(device const float* q,
                                 device const half*  k_cache,
                                 device const float* wk_b,
                                 device const float* wv_b,
                                 device float*       dst,
                                 constant MlaParams& p,
                                 uint pos_val,
                                 uint kv_len_val,
                                 uint gid,
                                 bool has_ff,
                                 device const float* ff,
                                 bool has_bias,
                                 device const float* kbias,
                                 device const float* sinks,
                                 device const float* rf) {
    if (gid >= p.rows * p.n_head) return;
    uint tok = gid / p.n_head;
    uint h = gid % p.n_head;
    uint abs_pos = pos_val + tok;
    uint key_len = p.kv_lora_rank + p.qk_rope_dim;

    // ── Load q for this head ──
    uint q_off = gid * p.q_head_dim;
    // Scratch: q_full after absorption + rope
    float q_full[MLA_MAX_KEY_LEN];
    // q_nope → absorb via wk_b[h]^T (wk_b[h] is the per-head [qk_nope_dim, kv_lora_rank] file
    // matrix; element [i][j] with i the FAST (row) dim: flat = i + j*qk_nope_dim)
    uint wk_off = h * p.kv_lora_rank * p.qk_nope_dim;
    for (uint j = 0u; j < p.kv_lora_rank; j++) {
        float s = 0.0f;
        uint wk_base = wk_off + j * p.qk_nope_dim;
        for (uint i = 0u; i < p.qk_nope_dim; i++) {
            s += wk_b[wk_base + i] * q[q_off + i];
        }
        q_full[j] = s;
    }
    // Rope q_pe into q_full[kv_lora_rank ..] (skip when theta == 0.0 for unroped MLA).
    uint q_pe_off = q_off + p.qk_nope_dim;
    if (p.theta == 0.0f) {
        for (uint d = 0u; d < p.qk_rope_dim; d++) {
            q_full[p.kv_lora_rank + d] = q[q_pe_off + d];
        }
    } else {
        uint hf = p.qk_rope_dim >> 1u;
        for (uint pp = 0u; pp < hf; pp++) {
            uint i0 = 2u * pp;
            uint i1 = i0 + 1u;
            float ang = float(abs_pos) * rf[pp];
            if (has_ff) ang = exact_div(ang, ff[pp]);
            float2 sc = rope_sincos(ang);
            float s = sc.x;
            float c = sc.y;
            float a = q[q_pe_off + i0];
            float b = q[q_pe_off + i1];
            q_full[p.kv_lora_rank + i0] = a * c - b * s;
            q_full[p.kv_lora_rank + i1] = a * s + b * c;
        }
    }

    // ── Mask range ──
    uint lo, hi;
    if (p.mask_type == 0u) {
        // Causal
        lo = 0u;
        hi = min(abs_pos + 1u, kv_len_val);
        if (p.window > 0u && abs_pos + 1u > p.window) {
            lo = abs_pos + 1u - p.window;
        }
    } else if (p.mask_type == 1u) {
        // Sliding window
        lo = (abs_pos + 1u > p.window) ? (abs_pos + 1u - p.window) : 0u;
        hi = abs_pos + 1u;
    } else {
        // Canvas: one fixed span [canvas_lo, kv_len) for EVERY row — `abs_pos` is not consulted.
        // The clamp is not cosmetic: `n_keys = hi - lo` is unsigned, so a `canvas_lo` past `kv_len`
        // would wrap to ~4e9 and the score loop would read gigabytes past the cache. Clamping to
        // `kv_len` makes that an empty span (the zero-output path below) instead.
        lo = min(p.canvas_lo, kv_len_val);
        hi = kv_len_val;
    }
    hi = min(hi, kv_len_val);
    uint n_keys = hi - lo;
    uint d_off = gid * p.v_head_dim;
    if (n_keys == 0u) {
        // No keys to attend to: zero output.
        for (uint d = 0u; d < p.v_head_dim; d++) {
            dst[d_off + d] = 0.0f;
        }
        return;
    }

    // ── Pass 1: compute scores, find max ──
    uint cap = (p.cache_cap_rows > 0u) ? p.cache_cap_rows : kv_len_val;
    float lmax = -INFINITY;
    for (uint jj = 0u; jj < n_keys; jj++) {
        uint jr = (lo + jj) % cap;
        // Dot product: q_full · K[jr] (unscaled — scale applied below, like mla.comp)
        float d = 0.0f;
        for (uint di = 0u; di < key_len; di++) {
            d += q_full[di] * (float)k_cache[jr * key_len + di];
        }
        d *= p.scale;
        if (has_bias) d += kbias[tok * kv_len_val + (lo + jj)];
        lmax = max(lmax, d);
    }
    if (p.has_sinks != 0u) {
        lmax = max(lmax, sinks[h]);
    }
    if (isinf(lmax) && lmax < 0.0f) {
        for (uint d = 0u; d < p.v_head_dim; d++) {
            dst[d_off + d] = 0.0f;
        }
        return;
    }

    // ── Pass 2: softmax + V accumulation ──
    float sumw = 0.0f;
    float vacc[MLA_MAX_KV_LORA_RANK];
    for (uint di = 0u; di < p.kv_lora_rank; di++) { vacc[di] = 0.0f; }
    for (uint jj = 0u; jj < n_keys; jj++) {
        uint jr = (lo + jj) % cap;
        float d = 0.0f;
        for (uint di = 0u; di < key_len; di++) {
            d += q_full[di] * (float)k_cache[jr * key_len + di];
        }
        d *= p.scale;
        if (has_bias) d += kbias[tok * kv_len_val + (lo + jj)];
        float pr = exp(d - lmax);
        sumw += pr;
        // V = first kv_lora_rank columns of K[jr]
        for (uint di = 0u; di < p.kv_lora_rank; di++) {
            vacc[di] += pr * (float)k_cache[jr * key_len + di];
        }
    }
    if (p.has_sinks != 0u) {
        sumw += exp(sinks[h] - lmax);
    }
    float inv_sum = 1.0f / max(sumw, 1e-20f);

    // ── wv_b[h] applied to V_accum → output ──
    uint wv_off = h * p.kv_lora_rank * p.v_head_dim;
    for (uint d = 0u; d < p.v_head_dim; d++) {
        float s = 0.0f;
        // wv_b[h][i][d]: element [i][d] with i the FAST (row) dim — flat = i + d*kv_lora_rank.
        uint wv_col = wv_off + d * p.kv_lora_rank;
        for (uint i = 0u; i < p.kv_lora_rank; i++) {
            s += vacc[i] * inv_sum * wv_b[wv_col + i];
        }
        dst[d_off + d] = s;
    }
}

// Four entry points for the two independent optional inputs (`ff`, `kbias`), plus `sinks` and the
// host `rope_freqs` table `rf` always bound right before `posb`/`p` (reusing `q` as an unread
// placeholder when unused). `exec/attention_mla.rs` pushes ff (if any), kbias (if any), sinks,
// rf, and posb (if dyn) after dst and binds the params bytes at `bufs.len()` (the LAST index).

// Plain entry point: no frequency divisors, no top-k mask (non-yarn MLA / no rope scaling).
kernel void mla_f16kv(device const float* q       [[buffer(0)]],
                      device const half*  k_cache [[buffer(1)]],
                      device const float* wk_b    [[buffer(2)]],
                      device const float* wv_b    [[buffer(3)]],
                      device float*       dst     [[buffer(4)]],
                      device const float* sinks   [[buffer(5)]],
                      device const float* rf      [[buffer(6)]],
                      constant MlaParams& p       [[buffer(7)]],
                      uint gid [[thread_position_in_grid]]) {
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, p.pos, p.kv_len, gid, false, nullptr, false, nullptr, sinks, rf);
}
kernel void mla_f16kv_dyn(device const float* q       [[buffer(0)]],
                          device const half*  k_cache [[buffer(1)]],
                          device const float* wk_b    [[buffer(2)]],
                          device const float* wv_b    [[buffer(3)]],
                          device float*       dst     [[buffer(4)]],
                          device const float* sinks   [[buffer(5)]],
                          device const float* rf      [[buffer(6)]],
                          device const int*   posb    [[buffer(7)]],
                          constant MlaParams& p       [[buffer(8)]],
                          uint gid [[thread_position_in_grid]]) {
    uint pv = (uint)posb[0];
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, pv, pv + 1u, gid, false, nullptr, false, nullptr, sinks, rf);
}

// YaRN freq_factors twin (DeepSeek V2+ `rope.scaling.type == "yarn"`): the internal q_pe rope
// angle is DIVIDED by the per-pair divisor `ff[pair]` (`qk_rope_dim/2` floats, buffer 5) — the
// Vulkan `mla_ff` build's analogue; `exec/attention_mla.rs` picks this kernel when
// `Op::Mla.freq_factors` is set.
kernel void mla_f16kv_ff(device const float* q       [[buffer(0)]],
                         device const half*  k_cache [[buffer(1)]],
                         device const float* wk_b    [[buffer(2)]],
                         device const float* wv_b    [[buffer(3)]],
                         device float*       dst     [[buffer(4)]],
                         device const float* ff      [[buffer(5)]],
                         device const float* sinks   [[buffer(6)]],
                         device const float* rf      [[buffer(7)]],
                         constant MlaParams& p       [[buffer(8)]],
                         uint gid [[thread_position_in_grid]]) {
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, p.pos, p.kv_len, gid, true, ff, false, nullptr, sinks, rf);
}
kernel void mla_f16kv_ff_dyn(device const float* q       [[buffer(0)]],
                             device const half*  k_cache [[buffer(1)]],
                             device const float* wk_b    [[buffer(2)]],
                             device const float* wv_b    [[buffer(3)]],
                             device float*       dst     [[buffer(4)]],
                             device const float* ff      [[buffer(5)]],
                             device const float* sinks   [[buffer(6)]],
                             device const float* rf      [[buffer(7)]],
                             device const int*   posb    [[buffer(8)]],
                             constant MlaParams& p       [[buffer(9)]],
                             uint gid [[thread_position_in_grid]]) {
    uint pv = (uint)posb[0];
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, pv, pv + 1u, gid, true, ff, false, nullptr, sinks, rf);
}

// deepseek32 without YaRN: the additive top-k score mask at buffer(5) (Vulkan's `mla_bias`).
kernel void mla_f16kv_bias(device const float* q       [[buffer(0)]],
                           device const half*  k_cache [[buffer(1)]],
                           device const float* wk_b    [[buffer(2)]],
                           device const float* wv_b    [[buffer(3)]],
                           device float*       dst     [[buffer(4)]],
                           device const float* kbias   [[buffer(5)]],
                           device const float* sinks   [[buffer(6)]],
                           device const float* rf      [[buffer(7)]],
                           constant MlaParams& p       [[buffer(8)]],
                           uint gid [[thread_position_in_grid]]) {
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, p.pos, p.kv_len, gid, false, nullptr, true, kbias, sinks, rf);
}
kernel void mla_f16kv_bias_dyn(device const float* q       [[buffer(0)]],
                               device const half*  k_cache [[buffer(1)]],
                               device const float* wk_b    [[buffer(2)]],
                               device const float* wv_b    [[buffer(3)]],
                               device float*       dst     [[buffer(4)]],
                               device const float* kbias   [[buffer(5)]],
                               device const float* sinks   [[buffer(6)]],
                               device const float* rf      [[buffer(7)]],
                               device const int*   posb    [[buffer(8)]],
                               constant MlaParams& p       [[buffer(9)]],
                               uint gid [[thread_position_in_grid]]) {
    uint pv = (uint)posb[0];
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, pv, pv + 1u, gid, false, nullptr, true, kbias, sinks, rf);
}

// deepseek32's production shape: YaRN divisors AND the top-k mask (Vulkan's `mla_ff_bias`).
kernel void mla_f16kv_ff_bias(device const float* q       [[buffer(0)]],
                              device const half*  k_cache [[buffer(1)]],
                              device const float* wk_b    [[buffer(2)]],
                              device const float* wv_b    [[buffer(3)]],
                              device float*       dst     [[buffer(4)]],
                              device const float* ff      [[buffer(5)]],
                              device const float* kbias   [[buffer(6)]],
                              device const float* sinks   [[buffer(7)]],
                              device const float* rf      [[buffer(8)]],
                              constant MlaParams& p       [[buffer(9)]],
                              uint gid [[thread_position_in_grid]]) {
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, p.pos, p.kv_len, gid, true, ff, true, kbias, sinks, rf);
}
kernel void mla_f16kv_ff_bias_dyn(device const float* q       [[buffer(0)]],
                                  device const half*  k_cache [[buffer(1)]],
                                  device const float* wk_b    [[buffer(2)]],
                                  device const float* wv_b    [[buffer(3)]],
                                  device float*       dst     [[buffer(4)]],
                                  device const float* ff      [[buffer(5)]],
                                  device const float* kbias   [[buffer(6)]],
                                  device const float* sinks   [[buffer(7)]],
                                  device const float* rf      [[buffer(8)]],
                                  device const int*   posb    [[buffer(9)]],
                                  constant MlaParams& p       [[buffer(10)]],
                                  uint gid [[thread_position_in_grid]]) {
    uint pv = (uint)posb[0];
    mla_f16kv_one(q, k_cache, wk_b, wv_b, dst, p, pv, pv + 1u, gid, true, ff, true, kbias, sinks, rf);
}

// ---- `Op::TopkMask`: expand `Op::LightningIndexer`'s `[rows, top_k]` key (or block) indices into
// the additive `[rows, kv_len]` f32 score mask `mla_f16kv_bias` / `attention_bias` adds — 0.0 at
// every selected key (and optional causal block tail), -inf elsewhere. Two dispatches, the fill
// over every slot and then the scatter over every selected index/block element, so neither walks
// the context length in one thread. The serial encoder orders them.
struct TopkMaskParams {
    uint rows;
    uint kv_len;
    uint top_k;
    uint block_ratio;
    uint pos;
    uint select_tail;
};
static inline void topk_mask_fill_f32_body(device float* dst,
                                           constant TopkMaskParams& p,
                                           uint pos_val,
                                           uint gid) {
    if (gid >= p.rows * p.kv_len) return;
    if (p.block_ratio > 1u && p.select_tail != 0u) {
        uint row = gid / p.kv_len;
        uint j = gid - row * p.kv_len;
        uint n_blocks = p.kv_len / p.block_ratio;
        uint end = min(pos_val + row + 1u, p.kv_len);
        uint n_vis = min((pos_val + row + 1u) / p.block_ratio, n_blocks);
        uint tail_start = n_vis * p.block_ratio;
        dst[gid] = (j >= tail_start && j < end) ? 0.0f : -INFINITY;
    } else {
        dst[gid] = -INFINITY; // exp(-inf - finite_max) == 0 exactly
    }
}
static inline void topk_mask_set_f32_body(device const uint* idx,
                                          device float* dst,
                                          constant TopkMaskParams& p,
                                          uint pos_val,
                                          uint kv_len_lim,
                                          uint gid) {
    if (p.block_ratio == 1u) {
        if (gid >= p.rows * p.top_k) return;
        uint row = gid / p.top_k;
        uint j = idx[gid];
        if (j < kv_len_lim) {
            dst[row * p.kv_len + j] = 0.0f;
        }
    } else {
        uint per_row = p.top_k * p.block_ratio;
        if (gid >= p.rows * per_row) return;
        uint row = gid / per_row;
        uint rem = gid - row * per_row;
        uint k = rem / p.block_ratio;
        uint off = rem - k * p.block_ratio;
        uint n_blocks = p.kv_len / p.block_ratio;
        uint n_vis = min((pos_val + row + 1u) / p.block_ratio, n_blocks);
        uint b = idx[row * p.top_k + k];
        if (b < n_vis) {
            dst[row * p.kv_len + b * p.block_ratio + off] = 0.0f;
        }
    }
}
kernel void topk_mask_fill_f32(device float*       dst [[buffer(0)]],
                               constant TopkMaskParams& p [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    topk_mask_fill_f32_body(dst, p, p.pos, gid);
}
kernel void topk_mask_fill_f32_dyn(device const int*   posb [[buffer(0)]],
                                   device float*       dst  [[buffer(1)]],
                                   constant TopkMaskParams& p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    topk_mask_fill_f32_body(dst, p, (uint)posb[0], gid);
}
kernel void topk_mask_set_f32(device const uint*  idx [[buffer(0)]],
                              device float*       dst [[buffer(1)]],
                              constant TopkMaskParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    topk_mask_set_f32_body(idx, dst, p, p.pos, p.kv_len, gid);
}
kernel void topk_mask_set_f32_dyn(device const uint*  idx  [[buffer(0)]],
                                  device const int*   posb [[buffer(1)]],
                                  device float*       dst  [[buffer(2)]],
                                  constant TopkMaskParams& p [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    uint pv = (uint)posb[0];
    topk_mask_set_f32_body(idx, dst, p, pv, min(pv + 1u, p.kv_len), gid);
}

// ---- DeepSeek V3.2 lightning indexer (`Op::LightningIndexer`) — the top-k KEY SELECTOR that
// decides which keys that layer's MLA attention may see. One THREADGROUP per query row; the 256
// threads split the KEY axis (not the head axis: a key's score needs every head summed, so heads
// stay serial inside a thread, which is also what keeps the sum in `ggml_sum_rows`' ascending-h
// order). Port of the Vulkan `lightning_indexer.comp`, with the same two phases and the same total
// order; the Metal f16 cache is `device half*` (one half per element), so there is no
// u32-packed-pair unpacking — index it directly.
//
//   score[t, j] = Sum_h (w[t, h] * scale) * relu( q[t, h] . k[j] )     for j < (pos + t + 1) / block_ratio
//   dst[t, :]   = the top_k key positions by (score DESC, index ASC)
//
// The ReLU is INSIDE the head-weighted sum and `scale` multiplies the WEIGHT, never the score —
// llama.cpp `deepseek32.cpp`'s non-fused branch. See `Op::LightningIndexer`'s doc for the rest of
// the contract (MQA: ONE key head shared by every query head; q arrives already assembled and
// roped; the Hadamard rotation is deliberately not ported).
//
// `scores` is host-provided scratch of `rows * kv_len` floats — the same `[n_kv, n_tokens]` score
// tensor llama.cpp materializes. Phase 2 never mutates it: the order is TOTAL (the index breaks
// every tie), so "already picked" is exactly "ranks at or above the previous winner".
struct LidxParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint head_dim;
    uint top_k;
    float scale;           // 1/sqrt(head_dim * n_head) — applied to the WEIGHT
    uint pos;              // absolute position of the first query row
    uint block_ratio;      // positions per key: 1 for V3.2's per-token keys, V4's LID block size
};

constant constexpr uint LIDX_NTHREAD = 256u;
constant constexpr uint LIDX_INVALID = 0xFFFFFFFFu;

// Does candidate `a` rank ABOVE candidate `b`? An eligible key (index below the causal bound `hi`)
// outranks every ineligible one; two eligible keys go by score descending; everything else — a
// score tie, and the whole ineligible tail — by ascending index. Strict and total, so no two
// distinct indices ever compare equal. An empty thread carries `LIDX_INVALID`, which is not below
// `hi` and is the largest index, so it loses to every real candidate with no special case.
static inline bool lidx_ranks_above(uint ai, float av, uint bi, float bv, uint hi) {
    bool ae = ai < hi;
    bool be = bi < hi;
    if (ae != be) return ae;
    if (ae && av != bv) return av > bv;
    return ai < bi;
}

static inline void lightning_indexer_f16kv_body(device const float* q,
                                                device const half*  k_cache,
                                                device const float* w,
                                                device float*       scores,
                                                device uint*        dst,
                                                constant LidxParams& p,
                                                uint pos_val,
                                                uint kv_len_val,
                                                threadgroup float* sval,
                                                threadgroup uint*  sidx,
                                                threadgroup uint&  prev_idx,
                                                threadgroup float& prev_val,
                                                uint t,
                                                uint row,
                                                uint ntgr) {
    if (row >= p.rows) return;
    uint ntg = min(ntgr, LIDX_NTHREAD);
    uint hi = min((pos_val + row + 1u) / p.block_ratio, kv_len_val);
    uint sbase = row * p.kv_len;

    for (uint j = t; j < kv_len_val; j += ntg) {
        if (j >= hi) {
            scores[sbase + j] = 0.0f;
            continue;
        }
        float acc = 0.0f;
        for (uint h = 0u; h < p.n_head; h++) {
            uint qo = (row * p.n_head + h) * p.head_dim;
            float d = 0.0f;
            for (uint i = 0u; i < p.head_dim; i++) {
                d += q[qo + i] * (float)k_cache[j * p.head_dim + i];
            }
            acc += (w[row * p.n_head + h] * p.scale) * max(d, 0.0f);
        }
        scores[sbase + j] = acc;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; k++) {
        uint bi = LIDX_INVALID;
        float bv = 0.0f;
        for (uint j = t; j < kv_len_val; j += ntg) {
            float s = scores[sbase + j];
            if (k > 0u && !lidx_ranks_above(prev_idx, prev_val, j, s, hi)) continue;
            if (bi == LIDX_INVALID || lidx_ranks_above(j, s, bi, bv, hi)) { bi = j; bv = s; }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && lidx_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t], hi)) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            dst[row * p.top_k + k] = sidx[0];
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void lightning_indexer_f16kv(device const float* q       [[buffer(0)]],
                                    device const half*  k_cache [[buffer(1)]],
                                    device const float* w       [[buffer(2)]],
                                    device float*       scores  [[buffer(3)]],
                                    device uint*        dst     [[buffer(4)]],
                                    constant LidxParams& p      [[buffer(5)]],
                                    uint t    [[thread_position_in_threadgroup]],
                                    uint row  [[threadgroup_position_in_grid]],
                                    uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    lightning_indexer_f16kv_body(q, k_cache, w, scores, dst, p, p.pos, p.kv_len, sval, sidx, prev_idx, prev_val, t, row, ntgr);
}

kernel void lightning_indexer_f16kv_dyn(device const float* q       [[buffer(0)]],
                                        device const half*  k_cache [[buffer(1)]],
                                        device const float* w       [[buffer(2)]],
                                        device float*       scores  [[buffer(3)]],
                                        device uint*        dst     [[buffer(4)]],
                                        device const int*   posb    [[buffer(5)]],
                                        constant LidxParams& p      [[buffer(6)]],
                                        uint t    [[thread_position_in_threadgroup]],
                                        uint row  [[threadgroup_position_in_grid]],
                                        uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    uint pv = (uint)posb[0];
    uint hi_cap = min((pv + 1u) / p.block_ratio, p.kv_len);
    uint kvl = max(hi_cap, min(p.top_k, p.kv_len));
    lightning_indexer_f16kv_body(q, k_cache, w, scores, dst, p, pv, kvl, sval, sidx, prev_idx, prev_val, t, row, ntgr);
}

// ---- Pooled sparse-indexer key builder (`Op::IndexPool`): gathers packed `[value | gate]` f16
// rows `[cap_rows, 2 * n_embd]` from the indexer cache via `pool_idxs` (`[n_pool, kpool]` i32),
// adds per-slot position bias `ape` (`[kpool, n_embd]` f32) to the gate half, takes a per-channel
// softmax across `kpool`, and writes the weighted sum of the value half to `dst`
// (`[n_pool, n_embd]` f32).
struct IndexPoolParams { uint n_pool; uint kpool; uint n_embd; uint cap_rows; };
kernel void index_pool_f16kv(device const half*  k_cache   [[buffer(0)]],
                             device const uint*  pool_idxs [[buffer(1)]],
                             device const float* ape       [[buffer(2)]],
                             device float*       dst       [[buffer(3)]],
                             constant IndexPoolParams& p   [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
    uint total = p.n_pool * p.n_embd;
    if (gid >= total) return;
    uint pool_i = gid / p.n_embd;
    uint c = gid - pool_i * p.n_embd;
    uint pidx_base = pool_i * p.kpool;
    uint row_w = 2u * p.n_embd;

    float m_max = -INFINITY;
    for (uint m = 0u; m < p.kpool; ++m) {
        uint row = pool_idxs[pidx_base + m];
        if (row >= p.cap_rows) continue;
        float gate = (float)k_cache[(ulong)row * row_w + p.n_embd + c];
        float score = gate + ape[m * p.n_embd + c];
        m_max = max(m_max, score);
    }
    if (isinf(m_max) && m_max < 0.0f) {
        dst[gid] = 0.0f;
        return;
    }

    float den = 0.0f;
    float acc = 0.0f;
    for (uint m = 0u; m < p.kpool; ++m) {
        uint row = pool_idxs[pidx_base + m];
        if (row >= p.cap_rows) continue;
        ulong row_base = (ulong)row * row_w + c;
        float val = (float)k_cache[row_base];
        float gate = (float)k_cache[row_base + p.n_embd];
        float score = gate + ape[m * p.n_embd + c];
        float e = exp(score - m_max);
        den += e;
        acc = fma(val, e, acc);
    }
    dst[gid] = (den > 0.0f) ? (acc / den) : 0.0f;
}

// ---- Pooled sparse-indexer scoring, top-`n_top_pool` pool selection, and mask expansion
// (`Op::IndexPoolSelect`). One threadgroup per query row; exact port of Vulkan
// `index_pool_select.comp`. When `has_tail == 0`, `tail_idxs` reuses `pool_idxs` as an unread
// placeholder binding.
struct IndexPoolSelectParams {
    uint rows;
    uint kv_len;
    uint n_pool;
    uint kpool;
    uint n_head;
    uint head_dim;
    uint n_top_pool;
    float scale;
    uint pos;
    uint has_tail;
};

static inline bool ips_ranks_above(uint ai, float av, uint bi, float bv) {
    if (ai == LIDX_INVALID) return false;
    if (bi == LIDX_INVALID) return true;
    if (av != bv) return av > bv;
    return ai < bi;
}

static inline void index_pool_select_f32_body(device const float* q,
                                              device const float* k_pooled,
                                              device const float* w,
                                              device const float* pool_mask,
                                              device const uint*  pool_idxs,
                                              device const uint*  tail_idxs,
                                              device float*       scores,
                                              device float*       dst,
                                              constant IndexPoolSelectParams& p,
                                              uint pos_val,
                                              threadgroup float* sval,
                                              threadgroup uint*  sidx,
                                              threadgroup uint&  prev_idx,
                                              threadgroup float& prev_val,
                                              uint t,
                                              uint row,
                                              uint ntgr) {
    if (row >= p.rows) return;
    uint ntg = min(ntgr, LIDX_NTHREAD);

    uint sbase = row * p.n_pool;
    uint dbase = row * p.kv_len;
    uint causal_end = min(pos_val + row + 1u, p.kv_len);

    for (uint pool_i = t; pool_i < p.n_pool; pool_i += ntg) {
        float pm = pool_mask[sbase + pool_i];
        if (isinf(pm) && pm < 0.0f) {
            scores[sbase + pool_i] = -INFINITY;
        } else {
            float acc = 0.0f;
            ulong kbase = (ulong)pool_i * p.head_dim;
            for (uint h = 0u; h < p.n_head; ++h) {
                ulong qo = ((ulong)row * p.n_head + h) * p.head_dim;
                float d = 0.0f;
                for (uint i = 0u; i < p.head_dim; ++i) {
                    d = fma(q[qo + i], k_pooled[kbase + i], d);
                }
                acc += (w[row * p.n_head + h] * p.scale) * max(d, 0.0f);
            }
            scores[sbase + pool_i] = acc + pm;
        }
    }
    for (uint j = t; j < p.kv_len; j += ntg) {
        dst[dbase + j] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.n_top_pool; ++k) {
        uint bi = LIDX_INVALID;
        float bv = -INFINITY;
        for (uint pool_i = t; pool_i < p.n_pool; pool_i += ntg) {
            float s = scores[sbase + pool_i];
            if (!(s > -INFINITY)) continue;
            if (k > 0u && !ips_ranks_above(prev_idx, prev_val, pool_i, s)) continue;
            if (bi == LIDX_INVALID || ips_ranks_above(pool_i, s, bi, bv)) {
                bi = pool_i;
                bv = s;
            }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && ips_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t])) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (prev_idx == LIDX_INVALID) break;
        uint wi = prev_idx;
        uint pbase = wi * p.kpool;
        for (uint m = t; m < p.kpool; m += ntg) {
            uint c = pool_idxs[pbase + m];
            if (c < causal_end) {
                dst[dbase + c] = 0.0f;
            }
        }
    }

    if (p.has_tail != 0u) {
        uint tbase = row * p.kpool;
        for (uint m = t; m < p.kpool; m += ntg) {
            uint c = tail_idxs[tbase + m];
            if (c < causal_end) {
                dst[dbase + c] = 0.0f;
            }
        }
    }
}

kernel void index_pool_select_f32(device const float* q         [[buffer(0)]],
                                  device const float* k_pooled  [[buffer(1)]],
                                  device const float* w         [[buffer(2)]],
                                  device const float* pool_mask [[buffer(3)]],
                                  device const uint*  pool_idxs [[buffer(4)]],
                                  device const uint*  tail_idxs [[buffer(5)]],
                                  device float*       scores    [[buffer(6)]],
                                  device float*       dst       [[buffer(7)]],
                                  constant IndexPoolSelectParams& p [[buffer(8)]],
                                  uint t    [[thread_position_in_threadgroup]],
                                  uint row  [[threadgroup_position_in_grid]],
                                  uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    index_pool_select_f32_body(
        q, k_pooled, w, pool_mask, pool_idxs, tail_idxs, scores, dst, p, p.pos,
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

kernel void index_pool_select_f32_dyn(device const float* q         [[buffer(0)]],
                                      device const float* k_pooled  [[buffer(1)]],
                                      device const float* w         [[buffer(2)]],
                                      device const float* pool_mask [[buffer(3)]],
                                      device const uint*  pool_idxs [[buffer(4)]],
                                      device const uint*  tail_idxs [[buffer(5)]],
                                      device float*       scores    [[buffer(6)]],
                                      device float*       dst       [[buffer(7)]],
                                      device const int*   posb      [[buffer(8)]],
                                      constant IndexPoolSelectParams& p [[buffer(9)]],
                                      uint t    [[thread_position_in_threadgroup]],
                                      uint row  [[threadgroup_position_in_grid]],
                                      uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    index_pool_select_f32_body(
        q, k_pooled, w, pool_mask, pool_idxs, tail_idxs, scores, dst, p, (uint)posb[0],
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

// ---- DeepSeek V4.1 two-stage candidate-block lightning indexer (`Op::LightningIndexerCand`).
// Source mode (`lightning_indexer_cand_dst_f16kv`) scores all eligible keys, selects top_k into
// `dst`, then block-max-pools into `bmax` (pinning the newest visible block with +1e30) and
// selects top `cand_top_k` blocks into `cand_dst`.
// Consumer mode (`lightning_indexer_cand_src_f16kv`) scores only keys inside the `cand_top_k`
// blocks from `cand_src` (disallowed eligible keys stay -INFINITY), then selects top_k into `dst`.
struct LidxCandParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint head_dim;
    uint top_k;
    float scale;
    uint pos;
    uint block_ratio;
    uint cand_block_size;
    uint cand_top_k;
};

static inline float lidx_score_key(device const float* q,
                                   device const half*  k_cache,
                                   device const float* w,
                                   uint row,
                                   uint j,
                                   uint n_head,
                                   uint head_dim,
                                   float scale) {
    float acc = 0.0f;
    ulong kbase = (ulong)j * head_dim;
    for (uint h = 0u; h < n_head; h++) {
        ulong qo = ((ulong)row * n_head + h) * head_dim;
        float d = 0.0f;
        for (uint i = 0u; i < head_dim; i++) {
            d += q[qo + i] * (float)k_cache[kbase + i];
        }
        acc += (w[(ulong)row * n_head + h] * scale) * max(d, 0.0f);
    }
    return acc;
}

static inline void lightning_indexer_cand_src_f16kv_body(device const float* q,
                                                         device const half*  k_cache,
                                                         device const float* w,
                                                         device const uint*  cand_src,
                                                         device float*       scores,
                                                         device uint*        dst,
                                                         constant LidxCandParams& p,
                                                         uint pos_val,
                                                         uint kv_len_val,
                                                         threadgroup float* sval,
                                                         threadgroup uint*  sidx,
                                                         threadgroup uint&  prev_idx,
                                                         threadgroup float& prev_val,
                                                         uint t,
                                                         uint row,
                                                         uint ntgr) {
    if (row >= p.rows) return;
    uint ntg = min(ntgr, LIDX_NTHREAD);
    uint hi = min((pos_val + row + 1u) / p.block_ratio, kv_len_val);
    ulong sbase = (ulong)row * p.kv_len;

    for (uint j = t; j < kv_len_val; j += ntg) {
        scores[sbase + j] = (j < hi) ? -INFINITY : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint n_blk = (kv_len_val + p.cand_block_size - 1u) / p.cand_block_size;
    uint total_cand = p.cand_top_k * p.cand_block_size;
    for (uint idx = t; idx < total_cand; idx += ntg) {
        uint ci = idx / p.cand_block_size;
        uint off = idx - ci * p.cand_block_size;
        uint b = cand_src[(ulong)row * p.cand_top_k + ci];
        if (b < n_blk) {
            uint j = b * p.cand_block_size + off;
            if (j < hi) {
                scores[sbase + j] = lidx_score_key(q, k_cache, w, row, j, p.n_head, p.head_dim, p.scale);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; k++) {
        uint bi = LIDX_INVALID;
        float bv = 0.0f;
        for (uint j = t; j < kv_len_val; j += ntg) {
            float s = scores[sbase + j];
            if (k > 0u && !lidx_ranks_above(prev_idx, prev_val, j, s, hi)) continue;
            if (bi == LIDX_INVALID || lidx_ranks_above(j, s, bi, bv, hi)) { bi = j; bv = s; }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && lidx_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t], hi)) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            dst[(ulong)row * p.top_k + k] = sidx[0];
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void lightning_indexer_cand_src_f16kv(device const float* q        [[buffer(0)]],
                                             device const half*  k_cache  [[buffer(1)]],
                                             device const float* w        [[buffer(2)]],
                                             device const uint*  cand_src [[buffer(3)]],
                                             device float*       scores   [[buffer(4)]],
                                             device uint*        dst      [[buffer(5)]],
                                             constant LidxCandParams& p   [[buffer(6)]],
                                             uint t    [[thread_position_in_threadgroup]],
                                             uint row  [[threadgroup_position_in_grid]],
                                             uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    lightning_indexer_cand_src_f16kv_body(
        q, k_cache, w, cand_src, scores, dst, p, p.pos, p.kv_len,
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

kernel void lightning_indexer_cand_src_f16kv_dyn(device const float* q        [[buffer(0)]],
                                                 device const half*  k_cache  [[buffer(1)]],
                                                 device const float* w        [[buffer(2)]],
                                                 device const uint*  cand_src [[buffer(3)]],
                                                 device float*       scores   [[buffer(4)]],
                                                 device uint*        dst      [[buffer(5)]],
                                                 device const int*   posb     [[buffer(6)]],
                                                 constant LidxCandParams& p   [[buffer(7)]],
                                                 uint t    [[thread_position_in_threadgroup]],
                                                 uint row  [[threadgroup_position_in_grid]],
                                                 uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    uint pv = (uint)posb[0];
    uint hi_cap = min((pv + 1u) / p.block_ratio, p.kv_len);
    uint kvl = max(hi_cap, min(p.top_k, p.kv_len));
    lightning_indexer_cand_src_f16kv_body(
        q, k_cache, w, cand_src, scores, dst, p, pv, kvl,
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

static inline void lightning_indexer_cand_dst_f16kv_body(device const float* q,
                                                         device const half*  k_cache,
                                                         device const float* w,
                                                         device float*       scores,
                                                         device float*       bmax,
                                                         device uint*        dst,
                                                         device uint*        cand_dst,
                                                         constant LidxCandParams& p,
                                                         uint pos_val,
                                                         uint kv_len_val,
                                                         threadgroup float* sval,
                                                         threadgroup uint*  sidx,
                                                         threadgroup uint&  prev_idx,
                                                         threadgroup float& prev_val,
                                                         uint t,
                                                         uint row,
                                                         uint ntgr) {
    if (row >= p.rows) return;
    uint ntg = min(ntgr, LIDX_NTHREAD);
    uint hi = min((pos_val + row + 1u) / p.block_ratio, kv_len_val);
    ulong sbase = (ulong)row * p.kv_len;

    for (uint j = t; j < kv_len_val; j += ntg) {
        if (j >= hi) {
            scores[sbase + j] = 0.0f;
            continue;
        }
        scores[sbase + j] = lidx_score_key(q, k_cache, w, row, j, p.n_head, p.head_dim, p.scale);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.top_k; k++) {
        uint bi = LIDX_INVALID;
        float bv = 0.0f;
        for (uint j = t; j < kv_len_val; j += ntg) {
            float s = scores[sbase + j];
            if (k > 0u && !lidx_ranks_above(prev_idx, prev_val, j, s, hi)) continue;
            if (bi == LIDX_INVALID || lidx_ranks_above(j, s, bi, bv, hi)) { bi = j; bv = s; }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && lidx_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t], hi)) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            dst[(ulong)row * p.top_k + k] = sidx[0];
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_blk = (kv_len_val + p.cand_block_size - 1u) / p.cand_block_size;
    uint max_n_blk = (p.kv_len + p.cand_block_size - 1u) / p.cand_block_size;
    uint newest_blk = (hi > 0u) ? ((hi - 1u) / p.cand_block_size) : LIDX_INVALID;
    ulong bbase = (ulong)row * max_n_blk;
    for (uint b = t; b < n_blk; b += ntg) {
        uint j0 = b * p.cand_block_size;
        uint j1 = (j0 < hi) ? min(j0 + p.cand_block_size, hi) : j0;
        float mx = -INFINITY;
        for (uint j = j0; j < j1; j++) {
            mx = max(mx, scores[sbase + j]);
        }
        if (b == newest_blk) {
            mx += 1e30f;
        }
        bmax[bbase + b] = mx;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.cand_top_k; k++) {
        uint bi = LIDX_INVALID;
        float bv = 0.0f;
        for (uint b = t; b < n_blk; b += ntg) {
            float s = bmax[bbase + b];
            if (k > 0u && !lidx_ranks_above(prev_idx, prev_val, b, s, n_blk)) continue;
            if (bi == LIDX_INVALID || lidx_ranks_above(b, s, bi, bv, n_blk)) { bi = b; bv = s; }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && lidx_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t], n_blk)) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            cand_dst[(ulong)row * p.cand_top_k + k] = sidx[0];
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void lightning_indexer_cand_dst_f16kv(device const float* q        [[buffer(0)]],
                                             device const half*  k_cache  [[buffer(1)]],
                                             device const float* w        [[buffer(2)]],
                                             device float*       scores   [[buffer(3)]],
                                             device float*       bmax     [[buffer(4)]],
                                             device uint*        dst      [[buffer(5)]],
                                             device uint*        cand_dst [[buffer(6)]],
                                             constant LidxCandParams& p   [[buffer(7)]],
                                             uint t    [[thread_position_in_threadgroup]],
                                             uint row  [[threadgroup_position_in_grid]],
                                             uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    lightning_indexer_cand_dst_f16kv_body(
        q, k_cache, w, scores, bmax, dst, cand_dst, p, p.pos, p.kv_len,
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

kernel void lightning_indexer_cand_dst_f16kv_dyn(device const float* q        [[buffer(0)]],
                                                 device const half*  k_cache  [[buffer(1)]],
                                                 device const float* w        [[buffer(2)]],
                                                 device float*       scores   [[buffer(3)]],
                                                 device float*       bmax     [[buffer(4)]],
                                                 device uint*        dst      [[buffer(5)]],
                                                 device uint*        cand_dst [[buffer(6)]],
                                                 device const int*   posb     [[buffer(7)]],
                                                 constant LidxCandParams& p   [[buffer(8)]],
                                                 uint t    [[thread_position_in_threadgroup]],
                                                 uint row  [[threadgroup_position_in_grid]],
                                                 uint ntgr [[threads_per_threadgroup]]) {
    threadgroup float sval[LIDX_NTHREAD];
    threadgroup uint  sidx[LIDX_NTHREAD];
    threadgroup uint  prev_idx;
    threadgroup float prev_val;
    uint pv = (uint)posb[0];
    uint hi_cap = min((pv + 1u) / p.block_ratio, p.kv_len);
    uint kvl = max(hi_cap, min(p.top_k, p.kv_len));
    kvl = max(kvl, min(p.cand_top_k * p.cand_block_size, p.kv_len));
    lightning_indexer_cand_dst_f16kv_body(
        q, k_cache, w, scores, bmax, dst, cand_dst, p, pv, kvl,
        sval, sidx, prev_idx, prev_val, t, row, ntgr
    );
}

// ---- MiniMax M3 sparse attention indexer (`Op::MsaIndexer`): per `(row, head)` pair, max-pool
// `dot(q[row, h], k_cache[j])` over blocks of `block_size` causally visible keys, add `+1e30` to
// the `local_blocks` blocks ending at `(pos + row) / block_size`, and select the top `top_k`
// block indices by `(score DESC, block_idx ASC)`.
struct MsaIdxParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint head_dim;
    uint block_size;
    uint top_k;
    uint local_blocks;
    uint pos;
    uint n_blk;
};

template<typename KVT>
static inline void msa_indexer_body(device const float* q,
                                    device const KVT*   k_cache,
                                    device float*       bmax,
                                    device uint*        dst,
                                    constant MsaIdxParams& p,
                                    uint pos_val,
                                    uint kv_len_val,
                                    uint n_blk_val,
                                    threadgroup float* q_sh,
                                    threadgroup float* sval,
                                    threadgroup uint*  sidx,
                                    threadgroup uint&  prev_idx,
                                    threadgroup float& prev_val,
                                    uint t,
                                    uint pair,
                                    uint ntgr) {
    if (pair >= p.rows * p.n_head) return;
    uint ntg = min(ntgr, LIDX_NTHREAD);
    uint row = pair / p.n_head;
    ulong qbase = (ulong)pair * p.head_dim;
    for (uint i = t; i < p.head_dim; i += ntg) {
        q_sh[i] = q[qbase + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint abs_pos = pos_val + row;
    uint hi = min(abs_pos + 1u, kv_len_val);
    uint cur_blk = abs_pos / p.block_size;
    ulong bbase = (ulong)pair * p.n_blk;
    for (uint b = t; b < n_blk_val; b += ntg) {
        uint j0 = b * p.block_size;
        uint j1 = (j0 < hi) ? min(j0 + p.block_size, hi) : j0;
        float mx = -INFINITY;
        for (uint j = j0; j < j1; j++) {
            ulong kbase = (ulong)j * p.head_dim;
            float d = 0.0f;
            for (uint i = 0u; i < p.head_dim; i++) {
                d += q_sh[i] * (float)k_cache[kbase + i];
            }
            mx = max(mx, d);
        }
        if (p.local_blocks > 0u && hi > 0u && b <= cur_blk && (cur_blk - b) < p.local_blocks) {
            mx += 1e30f;
        }
        bmax[bbase + b] = mx;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint k = 0u; k < p.top_k; k++) {
        uint bi = LIDX_INVALID;
        float bv = 0.0f;
        for (uint b = t; b < n_blk_val; b += ntg) {
            float s = bmax[bbase + b];
            if (k > 0u && !lidx_ranks_above(prev_idx, prev_val, b, s, n_blk_val)) continue;
            if (bi == LIDX_INVALID || lidx_ranks_above(b, s, bi, bv, n_blk_val)) { bi = b; bv = s; }
        }
        sval[t] = bv;
        sidx[t] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = LIDX_NTHREAD / 2u; stride > 0u; stride >>= 1u) {
            if (t < stride && t + stride < ntg
                && lidx_ranks_above(sidx[t + stride], sval[t + stride], sidx[t], sval[t], n_blk_val)) {
                sval[t] = sval[t + stride];
                sidx[t] = sidx[t + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0u) {
            dst[(ulong)pair * p.top_k + k] = sidx[0];
            prev_idx = sidx[0];
            prev_val = sval[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MSA_INDEXER_KERNEL(NAME, KVT)                                                              \
kernel void NAME(device const float* q       [[buffer(0)]],                                        \
                 device const KVT*   k_cache [[buffer(1)]],                                        \
                 device float*       bmax    [[buffer(2)]],                                        \
                 device uint*        dst     [[buffer(3)]],                                        \
                 constant MsaIdxParams& p    [[buffer(4)]],                                        \
                 uint t    [[thread_position_in_threadgroup]],                                     \
                 uint pair [[threadgroup_position_in_grid]],                                       \
                 uint ntgr [[threads_per_threadgroup]]) {                                          \
    threadgroup float q_sh[MAX_HD];                                                                \
    threadgroup float sval[LIDX_NTHREAD];                                                          \
    threadgroup uint  sidx[LIDX_NTHREAD];                                                          \
    threadgroup uint  prev_idx;                                                                    \
    threadgroup float prev_val;                                                                    \
    msa_indexer_body<KVT>(                                                                         \
        q, k_cache, bmax, dst, p, p.pos, p.kv_len, p.n_blk,                                        \
        q_sh, sval, sidx, prev_idx, prev_val, t, pair, ntgr                                        \
    );                                                                                             \
}
#define MSA_INDEXER_DYN_KERNEL(NAME, KVT)                                                          \
kernel void NAME(device const float* q       [[buffer(0)]],                                        \
                 device const KVT*   k_cache [[buffer(1)]],                                        \
                 device float*       bmax    [[buffer(2)]],                                        \
                 device uint*        dst     [[buffer(3)]],                                        \
                 device const int*   posb    [[buffer(4)]],                                        \
                 constant MsaIdxParams& p    [[buffer(5)]],                                        \
                 uint t    [[thread_position_in_threadgroup]],                                     \
                 uint pair [[threadgroup_position_in_grid]],                                       \
                 uint ntgr [[threads_per_threadgroup]]) {                                          \
    threadgroup float q_sh[MAX_HD];                                                                \
    threadgroup float sval[LIDX_NTHREAD];                                                          \
    threadgroup uint  sidx[LIDX_NTHREAD];                                                          \
    threadgroup uint  prev_idx;                                                                    \
    threadgroup float prev_val;                                                                    \
    uint pv = (uint)posb[0];                                                                       \
    uint kvl = min(pv + 1u, p.kv_len);                                                             \
    uint nb = max((kvl + p.block_size - 1u) / p.block_size, min(p.top_k, p.n_blk));                \
    msa_indexer_body<KVT>(                                                                         \
        q, k_cache, bmax, dst, p, pv, kvl, nb,                                                     \
        q_sh, sval, sidx, prev_idx, prev_val, t, pair, ntgr                                        \
    );                                                                                             \
}
MSA_INDEXER_KERNEL(msa_indexer_f32, float)
MSA_INDEXER_KERNEL(msa_indexer_f16kv, half)
MSA_INDEXER_DYN_KERNEL(msa_indexer_f32_dyn, float)
MSA_INDEXER_DYN_KERNEL(msa_indexer_f16kv_dyn, half)

// ---- MiniMax M3 sparse grouped-query attention (`Op::MsaAttention`): one simdgroup (32 lanes)
// per `(row, head)` attends to every causally visible key `j < min(pos + row + 1, kv_len)` whose
// block `j / block_size` appears in `block_idx[row, kvh, 0..top_k]` (deduplicated).
struct MsaAttnParams {
    uint rows;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float scale;
    uint block_size;
    uint top_k;
    uint pos;
    uint n_blk;
};

template<typename KVT>
static inline void msa_attention_body(device const float* q,
                                      device const KVT*   k,
                                      device const KVT*   v,
                                      device const uint*  block_idx,
                                      device float*       dst,
                                      constant MsaAttnParams& p,
                                      uint pos_val,
                                      uint kv_len_val,
                                      uint n_blk_val,
                                      uint gid,
                                      uint lane) {
    uint sg = gid / 32u;
    if (sg >= p.rows * p.n_head) return;
    uint ti = sg / p.n_head;
    uint h = sg % p.n_head;
    uint group = p.n_head / p.n_kv;
    uint kvh = h / group;
    ulong qb = (ulong)sg * p.head_dim;
    uint hi = min(pos_val + ti + 1u, kv_len_val);
    ulong slot_base = ((ulong)ti * p.n_kv + kvh) * p.top_k;
    float acc[MAX_DPL];
    for (uint t = 0u; t < MAX_DPL; t++) acc[t] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (uint s = 0u; s < p.top_k; s++) {
        uint b = block_idx[slot_base + s];
        if (b >= n_blk_val) continue;
        bool dup = false;
        for (uint prev = 0u; prev < s; prev++) {
            if (block_idx[slot_base + prev] == b) { dup = true; break; }
        }
        if (dup) continue;
        uint j0 = b * p.block_size;
        if (j0 >= hi) continue;
        uint j1 = min(j0 + p.block_size, hi);
        for (uint j = j0; j < j1; j++) {
            ulong kb = ((ulong)j * p.n_kv + kvh) * p.head_dim;
            float part = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) part += q[qb + d] * (float)k[kb + d];
            float sc = simd_sum(part) * p.scale;
            float mnew = max(m, sc);
            float corr = exp(m - mnew);
            float pw = exp(sc - mnew);
            l = l * corr + pw;
            uint t = 0u;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                acc[t] = acc[t] * corr + pw * (float)v[kb + d];
                t++;
            }
            m = mnew;
        }
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint t = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) { dst[qb + d] = acc[t] * inv_l; t++; }
}

#define MSA_ATTN_KERNEL(NAME, KVT)                                                                 \
kernel void NAME(device const float* q         [[buffer(0)]],                                      \
                 device const KVT*   k         [[buffer(1)]],                                      \
                 device const KVT*   v         [[buffer(2)]],                                      \
                 device const uint*  block_idx [[buffer(3)]],                                      \
                 device float*       dst       [[buffer(4)]],                                      \
                 constant MsaAttnParams& p     [[buffer(5)]],                                      \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    msa_attention_body<KVT>(q, k, v, block_idx, dst, p, p.pos, p.kv_len, p.n_blk, gid, lane);      \
}
#define MSA_ATTN_DYN_KERNEL(NAME, KVT)                                                             \
kernel void NAME(device const float* q         [[buffer(0)]],                                      \
                 device const KVT*   k         [[buffer(1)]],                                      \
                 device const KVT*   v         [[buffer(2)]],                                      \
                 device const uint*  block_idx [[buffer(3)]],                                      \
                 device float*       dst       [[buffer(4)]],                                      \
                 device const int*   posb      [[buffer(5)]],                                      \
                 constant MsaAttnParams& p     [[buffer(6)]],                                      \
                 uint gid  [[thread_position_in_grid]],                                            \
                 uint lane [[thread_index_in_simdgroup]]) {                                        \
    uint pv = (uint)posb[0];                                                                       \
    uint kvl = min(pv + 1u, p.kv_len);                                                             \
    uint nb = (kvl + p.block_size - 1u) / p.block_size;                                            \
    msa_attention_body<KVT>(q, k, v, block_idx, dst, p, pv, kvl, nb, gid, lane);                   \
}
MSA_ATTN_KERNEL(msa_attention_f32, float)
MSA_ATTN_KERNEL(msa_attention_f16kv, half)
MSA_ATTN_DYN_KERNEL(msa_attention_f32_dyn, float)
MSA_ATTN_DYN_KERNEL(msa_attention_f16kv_dyn, half)
