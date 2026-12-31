use crate::tensor::TensorId;

/// Attention masking mode. SWA layers (Gemma) mask beyond a sliding window; the rest are causal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnMask {
    /// Causal full attention (every position attends to all earlier positions).
    Causal,
    /// Causal sliding-window attention with the given window size (in tokens).
    SlidingWindow(usize),
    /// DiffusionGemma canvas denoise mask (bidirectional, NOT causal — see
    /// `docs/models/diffusion-gemma.md`'s "Seam extensions" and the reference
    /// `llm_graph_input_attn_diffusion_decode::set_input` in `diffusion-gemma.cpp`): EVERY query
    /// row attends the SAME fixed range `[lo, kv_len)` regardless of its own row index — `pos`/
    /// per-row causal bounds are ignored entirely. `lo = 0` on full-attention layers (every
    /// prompt + canvas key visible); `lo = max(0, P - (n_swa-1))` on SWA layers (only the last
    /// `n_swa-1` prompt positions, but EVERY canvas key: canvas keys live in `[P, kv_len)` ⊆
    /// `[lo, kv_len)` on both layer types, since `lo <= P`). The caller (graph builder) computes
    /// `lo` from the prompt length `P` and the layer's SWA window; this variant only carries the
    /// already-resolved value.
    Canvas { lo: usize },
    /// Bidirectional symmetric sliding-window attention (e.g. `gemma-embedding`,
    /// `gemma-embedding2`, and `modern-bert` SWA layers, matching llama.cpp's
    /// `LLAMA_SWA_TYPE_SYMMETRIC` with `causal_attn = false`): query row at absolute position
    /// `abs` attends keys in `[abs.saturating_sub(w / 2), (abs + w / 2 + 1).min(kv_len))`.
    BidirectionalSwa(usize),
    /// Bidirectional left-bounded sliding-window attention (`dflash` SWA layers, matching
    /// llama.cpp's `LLAMA_SWA_TYPE_STANDARD` with `causal_attn = false`): query row at absolute
    /// position `abs` attends keys in `[abs.saturating_sub(w.saturating_sub(1)), kv_len)`.
    BidirectionalLeftWindow(usize),
    /// Non-causal bidirectional attention with ALiBi head-slope bias (`jina-bert-v2`):
    /// query row at `p1 = pos + ti` attends to all keys `p0` in `[0, kv_len)` with additive
    /// score bias `-slope(h) * |p1 - p0|`, where `max_bias = f32::from_bits(max_bias_bits)`
    /// (`u32` preserves `Eq` on `AttnMask`).
    BidirectionalAlibi { max_bias_bits: u32 },
}

/// The slope of [`Activation::SwigluOai`]'s sigmoid.
pub const SWIGLU_OAI_ALPHA: f32 = 1.702;
/// Where [`Activation::SwigluOai`] clamps: the gate from above, the up value on both sides.
pub const SWIGLU_OAI_LIMIT: f32 = 7.0;

/// Activation used by the gated FFN (`act(gate) * up`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    /// SwiGLU: `silu(gate) * up` (Llama / Qwen).
    Silu,
    /// GeGLU: `gelu_tanh(gate) * up` (Gemma).
    Gelu,
    /// Exact-erf GeGLU (`modern-bert`): `gelu_erf(gate) * up`.
    GeluErf,
    /// `sigmoid(gate) * up` (qwen35 output gate / silu-gated-RMSNorm uses Silu instead).
    Sigmoid,
    /// Gated squared ReLU: `max(gate, 0)² * up` (Microsoft's BitNet, `bitnet-b1.58`).
    ReluSquared,
    /// OpenAI's SwiGLU (gpt-oss): `x / (1 + e^(-α·x)) * (y + 1)` with `x = min(gate, L)` and
    /// `y = clamp(up, -L, L)`, α and L being [`SWIGLU_OAI_ALPHA`] and [`SWIGLU_OAI_LIMIT`]. The
    /// clamps are part of the function, so it takes no `swiglu_clamp`. The CPU computes it for any
    /// gated op, Vulkan for resident routed experts.
    SwigluOai,
    /// Kimi-K3's gated activation (`situ`): `beta * tanh(gate / beta) * sigmoid(gate) * up_act`,
    /// where `up_act` is `linear_beta * tanh(up / linear_beta)` when `linear_beta > 0.0` and
    /// `up` otherwise.
    Situ { beta: f32, linear_beta: f32 },
}

/// Largest per-layer SwiGLU clamp limit that still means "this layer does NOT clamp". llama.cpp
/// gates both of its clamp sites on `limit > 1e-6` (`llm_graph_context::build_ffn` and
/// `build_moe_ffn`, `LLM_FFN_SILU` arms), so a per-layer entry at or below this is the DISABLED
/// state — not a request to squash the whole FFN into `[-limit, +limit]`, which is what a literal
/// `clamp(x, -0.0, 0.0)` on a layer whose configured limit is `0.0` would do.
pub const SWIGLU_CLAMP_MIN: f32 = 1e-6;

/// How a gated FFN op clamps its gate and up projections: `up` is always clamped symmetrically
/// to `[-limit, limit]`, and the gate is upper-bounded by `limit` either BEFORE or AFTER the
/// activation (`ggml_swiglu_clamp` vs `llama-graph.cpp`'s `LLM_FFN_SILU` clamp fallback).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SwigluClamp {
    /// Clamp `gate` to `<= limit` before the activation:
    /// `act(min(gate, limit)) * clamp(up, -limit, limit)` (DeepSeek V4's `ggml_swiglu_clamp`).
    PreAct(f32),
    /// Clamp `act(gate)` to `<= limit` after the activation:
    /// `min(act(gate), limit) * clamp(up, -limit, limit)` (`step35`'s `LLM_FFN_SILU` clamp).
    PostAct(f32),
}

impl SwigluClamp {
    /// The clamp bound `limit`.
    pub const fn limit(self) -> f32 {
        match self {
            Self::PreAct(l) | Self::PostAct(l) => l,
        }
    }

    /// The bound when clamping happens before the activation; `None` for [`Self::PostAct`].
    pub const fn pre_act(self) -> Option<f32> {
        match self {
            Self::PreAct(l) => Some(l),
            Self::PostAct(_) => None,
        }
    }
}

/// Resolve a per-layer pre-activation clamp limit (DeepSeek V4's `swiglu_clamp_exp[il]` /
/// `swiglu_clamp_shexp[il]`) into the `swiglu_clamp` field [`Op::GatedAct`],
/// [`Op::GatedActFused`] and [`Op::MoeFfn`] carry.
///
/// This is the ONE place llama.cpp's `limit > 1e-6` gate lives: a caller hands over the raw
/// per-layer array entry and gets `None` for the layers that do not clamp, so no backend has to
/// re-derive the threshold and no caller can pass `Some(PreAct(0.0))` by reading the array
/// directly.
pub fn swiglu_clamp(limit: f32) -> Option<SwigluClamp> {
    (limit > SWIGLU_CLAMP_MIN).then_some(SwigluClamp::PreAct(limit))
}

/// Resolve a per-layer post-activation clamp limit (`step35`'s `swiglu_clamp_exp[il]` /
/// `swiglu_clamp_shexp[il]`) into [`SwigluClamp::PostAct`], gated by `limit > 1e-6`.
pub fn swiglu_clamp_post(limit: f32) -> Option<SwigluClamp> {
    (limit > SWIGLU_CLAMP_MIN).then_some(SwigluClamp::PostAct(limit))
}

/// Router gating function for a routed-expert FFN ([`Op::MoeFfn`]) — how the per-expert logits
/// (`router · x`) become the selection scores + per-expert weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeGating {
    /// `probs = softmax(logits)` over all experts (qwen3moe / qwen35moe / diffusion-gemma).
    Softmax,
    /// `probs = sigmoid(logits)` per expert (llama4). Selection order is unchanged by the monotone
    /// sigmoid, so top-k picks the same experts as by raw logits.
    Sigmoid,
    /// `probs = sqrt(softplus(logits))` per expert (deepseek2/3/4 with `expert_gating_func=4`).
    /// Monotone in the logit like sigmoid; top-k picks the same experts as by raw logits.
    SqrtSoftplus,
    /// `probs = logits` for ranking (with optional `exp_probs_b`), then
    /// `weights = softmax(logits[selected])` over the picked top-k experts (`zonos3`).
    SoftmaxWeight,
}

/// Largest `hc_mult` (parallel residual-stream count) any backend accepts for DeepSeek V4's
/// hyper-connection ops. Every shipped V4 config uses 4 and llama.cpp `GGML_ASSERT`s exactly that;
/// this is the next power of two above it, chosen so a token's whole `hc × hc` mixing matrix
/// (`HYPER_CONNECT_MAX_MULT²` = 64 f32) fits in a fixed-size per-thread scratch array on every
/// backend — Sinkhorn iterates over the whole matrix, so it has to be materialised somewhere.
/// [`Op::HyperConnectMix`], [`Op::HyperConnectPre`] and [`Op::HyperConnectPost`] refuse anything
/// wider on the HOST, before a kernel that would read past that array is ever dispatched.
pub const HYPER_CONNECT_MAX_MULT: u32 = 8;

/// Largest `block` [`Op::Hadamard`] accepts: a block is transformed whole in one workgroup's
/// shared memory, and this many f32 fill the 16 KiB of it every Vulkan device must offer
/// (`maxComputeSharedMemorySize`). [`check_hadamard`](super::check_hadamard) refuses a wider block on the host.
pub const HADAMARD_MAX_BLOCK: u32 = 4096;

/// The two extra outputs [`Op::HyperConnectMix`] produces when it wraps a SUBLAYER, absent in the
/// model-head form. One struct rather than two `Option` fields because llama.cpp's `build_hc_pre`
/// writes both or neither: separate `Option`s would let a caller ask for a `comb` with no `post`,
/// a state no backend could act on and every one would have to reject at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperGates {
    /// Per-stream output gates `[rows, hc]` f32 — [`Op::HyperConnectPost`]'s `post`.
    pub post: TensorId,
    /// Sinkhorn-normalised mixing matrix `[rows, hc, hc]` f32, flat `dst + hc*src` within a token
    /// — [`Op::HyperConnectPost`]'s `comb`.
    pub comb: TensorId,
}

/// DeepSeek V4's COMPRESSED key segment on [`Op::Attention`] (`comp`): a CSA or HCA layer's
/// compressed cache, attended beside the raw sliding window in the same softmax.
///
/// The reference concatenates the two caches into one (`build_csa_lid_attention` /
/// `build_hca_attention`: `ggml_concat(raw_k, comp_k)` with the raw mask and the compressed mask
/// concatenated the same way) and runs one attention over the result with the per-head sink. This
/// carries the second half as its own operand instead, which is the same function without the
/// per-step copy of up to `ctx/ratio` rows.
///
/// Key `j` of the compressed cache is visible to query row `t` (absolute position `p = pos + t`)
/// iff `j < len` and `j < (p + 1) / ratio`, integer FLOOR: a block becomes visible at the token
/// that completes it, never before (`llama_kv_cache_dsv4`'s plan `n_visible`, written into the
/// compressed mask by `dsv4_set_kq_mask`). A visible key scores `q·cache[j] * scale + bias[t, j]`
/// and its value row is `cache[j]` itself: the compressed cache serves as both K and V (V4's
/// `build_attn_mha(q, k_all, k_all, …)`), `n_kv * head_dim` wide like the raw rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompSegment {
    /// Compressed rows `[cap_rows, n_kv * head_dim]`, row `j` holding block `j`. A persistent
    /// buffer like the raw cache, read in place and never written by this op; `cap_rows >= len`.
    pub cache: TensorId,
    /// Committed rows: no key at or past `len` is read. The caller passes the ubatch's widest
    /// visible count (`Dsv4CompPlan::n_visible_max`), so `len` never cuts a visible key.
    pub len: u32,
    /// Positions per compressed block, at least 1 (V4 uses `DSV4_CSA_RATIO` and
    /// `DSV4_HCA_RATIO`).
    pub ratio: u32,
    /// Optional additive score bias `[rows, len]` f32, row stride `len`, added before the softmax
    /// max — exactly [`Op::TopkMask`]'s `dst` laid out with its `kv_len` = `len`, so the CSA emit
    /// passes the indexer's expanded selection straight in. A key is attended only when it is
    /// causally visible (above) AND its bias is finite, which is the reference's
    /// `top-k mask + causal mask` sum: a selected-but-invisible index (the indexer fills its tail
    /// with those when fewer than `top_k` keys are visible) stays masked. `None` on HCA layers.
    pub bias: Option<TensorId>,
}

/// The input-permutation of [`Op::HadamardPerm`] (`prism.hadamard.gdn_v_grouped`): per row of
/// `hd * nk * rep` elements, destination head `k * rep + r` reads source head `r * nk + k`, each a
/// contiguous `hd`-element head. The signs and the butterfly run in destination order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HadamardPerm {
    /// Elements per value head (`head_v`).
    pub hd: u32,
    /// Key/query heads (`n_khead`).
    pub nk: u32,
    /// Value heads per key head (`n_vhead / n_khead`).
    pub rep: u32,
}

/// Semantic ops. Each names the handles it reads plus the `dst` it writes. Grow as models need.
///
/// Dimensions that aren't derivable from the operand descs are carried inline (e.g. `n_head`,
/// `head_dim`) so a backend can execute an op without re-deriving layout from shapes.
#[derive(Clone, Debug)]
pub enum Op {
    /// Per-token 8-bit absmax activation rounding (BitNet b1.58, matching Hugging Face
    /// `transformers`' `integrations/bitnet.py` `ActQuant`): for each of `rows` rows of length
    /// `dim`,
    ///
    /// ```text
    /// amax     = max(max_{i=0..dim-1} |x[r, i]|, 1e-5)
    /// scale    = 127.0 / amax
    /// dst[r,i] = clamp(round_ties_even(x[r, i] * scale), -128.0, 127.0) / scale
    /// ```
    ///
    /// Rounding is IEEE-754 round-half-to-even on every backend (`f32::round_ties_even` on CPU,
    /// `roundEven` + `exact_div` on Vulkan, `rint` on Metal). Safe in place (`dst == x`).
    ActQuant {
        x: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
    },
    /// `dst = rmsnorm(x) * weight`, normalizing over the last `dim` of each of `rows` rows.
    /// A weightless RMSNorm (Gemma V-norm) sets `weight` to a ones tensor.
    RmsNorm {
        x: TensorId,
        weight: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `dst = (dst + rmsnorm(x) * weight) * scale`: normalize `x` per row, add to `dst`
    /// in-place, then scale the sum. Eliminates the separate RmsNorm + Add dispatch pair
    /// (E2B per-layer projection tail) and lets a following end-of-layer `Op::Scale` fold into
    /// the same dispatch; `scale == 1.0` leaves the arithmetic unchanged.
    RmsNormAdd {
        x: TensorId,
        weight: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        eps: f32,
        scale: f32,
    },
    /// `dst = ((x - mean) / sqrt(var + eps)) * weight + bias`, normalizing over the last `dim` of
    /// each of `rows` rows — the MEAN-CENTRED LayerNorm, llama.cpp's `LLM_NORM` (`ggml_norm` then
    /// `ggml_mul(mw)` then `ggml_add(mb)`, see `llm_graph_context::build_norm`), as opposed to
    /// [`Op::RmsNorm`]'s `LLM_NORM_RMS`. Two details that are silent precision bugs if got wrong,
    /// both read off `ggml_compute_forward_norm_f32`: `var` is the BIASED estimator (`Σ(x-mean)²`
    /// divided by `dim`, not `dim-1`), and `eps` is added to the variance INSIDE the sqrt.
    ///
    /// deepseek32's `indexer_k_norm` is the only mean-centred norm anywhere in the DeepSeek family
    /// (every other one there is RMS); it always carries a bias, so `bias` is not optional.
    LayerNorm {
        x: TensorId,
        weight: TensorId,
        bias: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `dst[m, out_f] = x[m, in_f] · weightᵀ`. `weight` may be any (quantized) dtype; the backend
    /// dispatches the kernel (GEMV/GEMM/MMQ on GPU, dequant+matvec on CPU).
    Linear {
        x: TensorId,
        weight: TensorId,
        dst: TensorId,
        m: u32,
        in_f: u32,
        out_f: u32,
        /// ELEMENT offset into `weight` where this projection's rows start (0 = whole tensor).
        /// Lets several projections share one concatenated weight upload (fused QKV): prefill
        /// runs ONE wide GEMM over the whole tensor while decode keeps per-projection GEMVs into
        /// its slices. Must be row-aligned (`w_off % in_f == 0`) and block-aligned for quants.
        w_off: u32,
    },
    /// Row-wise softmax: `dst[r, :] = softmax(x[r, :] * scale)` over `dim` columns, `rows` rows.
    /// diffusion-gemma's in-graph self-conditioning (see `docs/models/diffusion-gemma.md`'s Phase-B and
    /// the reference's `dg_canvas_embed`): softmaxes the previous step's canvas logits over the
    /// FULL vocab before the soft-embedding matmul. `scale` is baked in so a temperature that
    /// changes per call doesn't need a separate `Scale` op ahead of this one — production code
    /// pre-multiplies on the host instead (keeps the compiled plan static across steps) and
    /// passes `scale: 1.0`, but the op itself is general.
    Softmax {
        x: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        scale: f32,
        /// Perf (DiffusionGemma denoise, Vulkan — see
        /// `crates/infr-llama/src/seam/runner/denoise.rs`'s denoise call site): when `Some`, the
        /// backend reads ONE f32 from this tensor's bound buffer at dispatch time and uses THAT as
        /// the scale instead of the compile-time `scale` field above (which is then ignored). Lets
        /// a cached/replayed plan vary the softmax temperature every call — a tiny per-step 4-byte
        /// upload — instead of re-baking `scale` into the plan (which would force a rebuild) or
        /// pre-multiplying the whole row host-side. `None` (every other call site) keeps the exact
        /// prior behavior: `scale` is a plain compile-time constant, unmodified.
        scale_buf: Option<TensorId>,
    },
    /// Row-softmax then projection, fused into one op: DiffusionGemma's in-graph
    /// self-conditioning softmax folded into its `sc_embT` GEMM. For each row `r` over
    /// `z[v] = x[r, v] * t`, where `t` is the temperature divisor (`scale`, or read from
    /// `scale_buf`'s bound buffer at dispatch time like [`Op::Softmax::scale_buf`]):
    ///
    /// ```text
    /// p[r, v] = exp(z[v] - max[r]) / z[r]
    /// dst[r, :] = Σ_v p[r, v] · weight[:, v]
    /// ```
    ///
    /// `max` and `z` are the row's `m = max_v z[v]` and `Z = Σ_v exp(z[v] - m)` — the previous
    /// denoise step's [`Op::EbSample`] `dst_max`/`dst_z` for the same logits at the same
    /// temperature (`denoise_block` runs the next step's self-conditioning softmax at this step's
    /// sampler temperature). Supplying them lets a backend apply the normalising transform to the
    /// matrix operand as its GEMM loads it, so neither the `[rows, vocab]` probability matrix nor
    /// an `Op::Softmax` pass over it exists. `weight` is the f16 `[ne, vocab]` soft-embedding
    /// weight (`Op::Linear`'s `weight: [out_f, in_f]` convention, transposed embeddings).
    /// [`check_softmax_linear`](super::check_softmax_linear) checks the geometry on the host.
    SoftmaxLinear {
        /// `[rows, vocab]` f32 raw logits.
        x: TensorId,
        /// f16 `[ne, vocab]` embedding weight (row `e` = embedding dim `e` across the vocab).
        weight: TensorId,
        /// `[rows]` f32 per-row `max_v (x[r, v] · t)`.
        max: TensorId,
        /// `[rows]` f32 per-row `Σ_v exp(x[r, v] · t − max[r])`.
        z: TensorId,
        /// `[rows, ne]` f32 output.
        dst: TensorId,
        /// Temperature divisor baked into the plan; ignored when `scale_buf` is `Some`.
        scale: f32,
        /// Per-dispatch temperature divisor read from a 1-element device buffer.
        scale_buf: Option<TensorId>,
        rows: u32,
        vocab: u32,
        ne: u32,
    },
    /// Per-head RMSNorm of `x` (`rows × n_head × head_dim`) with a per-`head_dim` `weight`
    /// (Qwen3 / Gemma Q-norm and K-norm). In place when `dst == x`.
    QkNorm {
        x: TensorId,
        /// Per-`head_dim` scale, or `None` for a genuinely WEIGHTLESS per-head RMSNorm —
        /// `dst = x / sqrt(mean_head(x²) + eps)` with no multiply at all.
        ///
        /// `None` is DeepSeek V4's Q norm: after `wq_b` it reshapes to `[head_dim, n_head,
        /// n_tokens]` and calls bare `ggml_rms_norm` (`deepseek4.cpp`'s `build_attention`, the
        /// `q_norm` callback) — there is no `attn_q_norm` tensor in the file to bind.
        ///
        /// A ones-vector weight would compute the same numbers ([`Op::RmsNorm`]'s doc records that
        /// convention, and gemma4's V-norm/llama4's L2-norm use it), but it is a fake operand: it
        /// costs a real `head_dim`-float allocation and upload per graph, and it makes a reader
        /// look for the weight in the GGUF. `Option` says what the reference says.
        weight: Option<TensorId>,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        eps: f32,
        /// Per-row stride in `x`. 0 = packed (stride = n_head * head_dim). Non-zero when
        /// reading from an interleaved buffer (e.g. qwen35's q+g layout) to skip a
        /// per-head CopyStrided dispatch.
        x_stride: u32,
    },
    /// Fused per-head RMSNorm + SiLU gate multiply: `QkNorm` immediately followed by an
    /// `Op::GatedAct` (`Activation::Silu`) consuming QkNorm's own output (qwen35's DeltaNet
    /// silu-gated RMSNorm — see docs/models/qwen35.md). One pass: for each of `rows * n_head` heads,
    /// `dst[i] = (x[i] * rms_scale * weight[i]) * silu(gate[i])` where `rms_scale =
    /// 1/sqrt(mean_head(x^2) + eps)` and `i` ranges over the head's `head_dim` elements. `gate` is
    /// a same-shape `[rows, n_head*head_dim]` buffer, indexed by the SAME flat element position as
    /// `x` (not a separate per-head layout). In place when `dst == x`.
    ///
    /// Exists because `GatedAct` reading `QkNorm`'s freshly-written output is a real
    /// read-after-write hazard (a pipeline barrier on GPU backends) — fusing the two into one
    /// dispatch removes it. The rmsnorm reduction is bit-identical to standalone `QkNorm`; the
    /// gate multiply is pure elementwise (no reassociation of the reduction). Backends without a
    /// fused kernel advertise `Capabilities::gated_rmsnorm == false`; the runner keeps emitting
    /// the split `QkNorm` → `GatedAct` pair for them.
    GatedRmsNorm {
        x: TensorId,
        weight: TensorId,
        gate: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        eps: f32,
    },
    /// RoPE over the first `rope_dim` of each head; dims past `rope_dim` pass through unrotated.
    /// `positions` is an i32 tensor of length `rows`. `freq_factors`, if present, divides per-pair
    /// angles (Gemma proportional RoPE, DeepSeek's YaRN ramp).
    Rope {
        x: TensorId,
        positions: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        rope_dim: u32,
        theta: f32,
        freq_factors: Option<TensorId>,
        /// Per-row stride in `x`. 0 = packed (stride = n_head * head_dim).
        x_stride: u32,
        /// Element offset within each source row (0 = source starts at row offset 0). Element
        /// `(row, head, d)` is read at `x + row * stride + x_off + head * head_dim + d`, where
        /// `stride` is `x_stride` (or `n_head * head_dim` when packed).
        x_off: u32,
        /// Optional projection bias added to the pre-rope row (Qwen2/2.5 q/k bias). Length
        /// `n_head * head_dim`; added before the rotation.
        bias: Option<TensorId>,
        /// Which two elements a rotation pair is made of — llama.cpp's rope TYPE, and the one thing
        /// about RoPE that produces fluent nonsense rather than an error when it is wrong (the
        /// angles, the widths and the pass-through tail are all identical either way).
        ///
        /// * `false` — **NORM** (`LLAMA_ROPE_TYPE_NORM`): interleaved consecutive pairs
        ///   `(2p, 2p+1)` share the angle for pair `p`. The llama family, and DeepSeek's main
        ///   q_pe/k_pe rope.
        /// * `true` — **NEOX** (`LLAMA_ROPE_TYPE_NEOX`): split-half pairs `(p, p + rope_dim/2)`.
        ///   The same pairing [`Op::QkNormRope`] applies unconditionally (qwen/gemma), and the
        ///   pairing deepseek32's lightning indexer hardcodes for `indexer_q`/`indexer_k` while the
        ///   MLA rope beside it stays NORM (see `docs/models/deepseek.md` § Stage 3).
        ///
        /// `Config::permute_qk_neox` is a DIFFERENT mechanism for a different problem: it rewrites
        /// a whole model's `attn_q`/`attn_k` ROWS at load so that a NORM rope reproduces NEOX for a
        /// GGUF that stayed in HF rotate-half order. It is model-wide and keyed on tensor names, so
        /// it cannot express "this one projection ropes NEOX while the model's main rope is NORM".
        neox: bool,
        /// Rotate BACKWARDS by the position — llama.cpp's `ggml_rope_ext_back`
        /// (`GGML_OP_ROPE_BACK`), which DeepSeek V4 applies to the rope slice of the ATTENTION
        /// OUTPUT before the grouped output projection (`deepseek4.cpp`'s `attn_derope`). Nothing
        /// else in the family de-ropes.
        ///
        /// It is the SAME kernel with one sign flipped. `ggml_compute_forward_rope_back` calls
        /// `ggml_compute_forward_rope_flt(..., forward = false)`, whose only use of that flag is
        /// `sin_sign = forward ? 1 : -1`, applied as `cache[i0 + 1] *= sin_sign` in
        /// `ggml_rope_cache_init` — `cos` untouched, `sin` negated, i.e. the TRANSPOSE of the 2×2
        /// rotation. Same angles, same `freq_factors` division, same pairing, same pass-through
        /// tail: `dst[i0] = a·cos + b·sin`, `dst[i1] = −a·sin + b·cos`.
        ///
        /// The transpose is the INVERSE only when the rotation is orthonormal, and ggml's is not in
        /// general: `rope_yarn` multiplies BOTH `cos` and `sin` by `mscale` (the `attn_factor`, with
        /// YaRN's `1 + 0.1·ln(1/freq_scale)` correction folded in when `ext_factor != 0`), and
        /// `sin_sign` does not invert that — so ggml's forward-then-back scales by `mscale²`, not 1.
        /// V4 cancels it exactly: `dsv4_rope_attn_factor` returns `1/(1 + 0.1·ln(1/freq_scale))`
        /// when `ext_factor != 0` and `1.0` otherwise, making the effective `mscale` 1 at every V4
        /// rope call site. [`Op::Rope`] carries no magnitude scale at all (YaRN reaches it only as
        /// `freq_factors`, a per-pair ANGLE divisor), so `backward` here is an exact inverse of the
        /// forward rope with the same fields — the property `rope_back_inverts_rope_forward`
        /// asserts.
        backward: bool,
    },
    /// Fused per-head RMSNorm + NEOX RoPE — `QkNorm` immediately followed by `Rope` on the same
    /// tensor (the common qwen3/gemma q/k case). One pass: each head is rmsnormed (`× weight`) then
    /// its first `rope_dim` rotated, dims beyond `rope_dim` passing through normed. Maps 1:1 to the
    /// GPU's fused `qk_norm_rope` kernel; the CPU runs it as a single loop. Use the standalone
    /// `QkNorm` (gemma4 weightless V-norm, no RoPE) or `Rope` (llama, no q/k-norm) when not both.
    QkNormRope {
        x: TensorId,
        weight: TensorId,
        positions: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        rope_dim: u32,
        theta: f32,
        eps: f32,
        freq_factors: Option<TensorId>,
        /// Per-row stride in `x`. 0 = packed (stride = n_head * head_dim).
        x_stride: u32,
        /// Element offset within each source row.
        x_off: u32,
        /// Per-head stride in `x`. 0 = legacy: `x_stride / n_head` when `x_stride > 0`, else
        /// `head_dim` (keeps the qwen35 interleaved q+g form working); an explicit value addresses
        /// a packed head slice inside a wider row (fused-QKV prefill).
        x_head_stride: u32,
    },
    /// Append `rows` rows (source row width `row_stride`, or `src_stride` apart when set, starting
    /// at `src_off`) into the persistent KV `cache` starting at row `pos`, casting to the cache
    /// dtype (typically f16). Optional `bias` is added before the cast. Stateful write — order
    /// matters.
    WriteKv {
        src: TensorId,
        cache: TensorId,
        rows: u32,
        /// Cache row width in elements (also the default source row width when `src_stride == 0`).
        row_stride: u32,
        pos: u32,
        /// First source element read in each source row.
        src_off: u32,
        /// Source row stride in elements; 0 = packed (`row_stride`). Distinct from the cache row
        /// width so a V/K row can be read directly out of a wide fused-QKV buffer.
        src_stride: u32,
        /// Optional per-row bias added before the cache store (Qwen2/2.5 V bias). Length
        /// `row_stride`.
        bias: Option<TensorId>,
    },
    /// Scaled-dot-product attention. `q` is `rows × n_head × head_dim`; `k_cache`/`v_cache` hold
    /// `kv_len` rows of `n_kv × head_dim`. GQA when `n_head > n_kv`. `dst` is `rows × n_head ×
    /// head_dim`. `pos` is the absolute position of the first query row (for masking).
    Attention {
        q: TensorId,
        k_cache: TensorId,
        v_cache: TensorId,
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        scale: f32,
        mask: AttnMask,
        pos: u32,
        /// Optional per-head ATTENTION SINK logits `[n_head]`, f32 — one extra logit per head that
        /// joins the softmax denominator and contributes NO value. DeepSeek V4's `attn_sinks`
        /// (`deepseek4.cpp` passes `layer.attn_sinks` into `build_attn` at all three of its
        /// attention call sites), and gpt-oss's (`openai-moe.cpp`), on every layer.
        ///
        /// The arithmetic is `ggml_compute_forward_soft_max_f32`'s `src2` handling, verbatim — it is
        /// two lines, and both matter:
        ///
        /// ```text
        /// m = max_j(score[j])                 // score = q·K[j]*scale (+ mask), masked keys only
        /// m = max(m, sink[h])                 // the sink JOINS THE MAX
        /// l = Σ_j exp(score[j] - m)
        /// l = l + exp(sink[h] - m)            // and the DENOMINATOR
        /// dst = Σ_j (exp(score[j] - m) / l) * V[j]
        /// ```
        ///
        /// Two ways to get it wrong that still produce plausible numbers. Leaving the sink out of the
        /// MAX is a pure precision bug — it is algebraically identical while `sink[h] <= max_j
        /// score[j]`, and only overflows `exp` once a sink dominates, which is exactly the regime a
        /// sink is FOR. Including the sink in the NUMERATOR (giving it a value row) still yields a
        /// row summing to 1 and reads like a softmax; it is a different function, and it is what
        /// `attention_sinks_are_denominator_only` is written to catch.
        ///
        /// `sink[h]` is the RAW weight value: not multiplied by `scale` (which has already been
        /// applied to the scores), not touched by the ALiBi slope, not masked. A head whose sink is
        /// far below its running max costs essentially nothing (`exp(sink - m) → 0`); a head whose
        /// sink dominates suppresses every real key's weight toward 0, which is the "attend to
        /// nothing" escape valve.
        ///
        /// `None` on every other arch: each backend then runs its plain code, which this field
        /// does not touch.
        sinks: Option<TensorId>,
        /// Optional additive per-(query row, key) score bias `[rows, kv_len]`, f32 — the same
        /// semantic as [`Op::Mla::key_bias`], carried onto ordinary attention: added to the scaled
        /// score `q·K[j] * scale` BEFORE the softmax max, indexed by KEY POSITION `j` (not the ring
        /// cache row `j % cap_rows`), `-inf` at unselected keys.
        ///
        /// DeepSeek V4's CSA (compressed/selective attention) layers are the only caller: the
        /// lightning indexer's top-k selection, expanded by [`Op::TopkMask`] into `0` on the
        /// selected keys and `-inf` everywhere else — see that op's doc for why `-inf` is safe.
        /// V4's CSA layers ALSO carry `sinks` (`deepseek4.cpp` passes `layer.attn_sinks` at every
        /// attention call site, CSA included), so the two combine — each present or absent
        /// independently — in the SAME kernel per backend, the way `sinks` already lives in exactly
        /// one kernel: `attn_kv.comp`'s `-DSINKS`/`-DBIAS` builds on Vulkan, the
        /// `ATTN_*_KERNEL` macro family on Metal, this one CPU arm.
        ///
        /// `None` on every other layer and arch: each backend then runs its plain code, which
        /// this field does not touch.
        key_bias: Option<TensorId>,
        /// Optional compressed key segment (DeepSeek V4's CSA/HCA tiers, see [`CompSegment`]),
        /// attended after the raw keys in ONE softmax: the score max, the denominator and the
        /// output each run over the visible raw keys, then the visible compressed keys, then the
        /// sink when `sinks` is set. The raw keys keep `mask` exactly as without it.
        ///
        /// Requires `key_bias: None` (the compressed segment carries its own bias, and V4 has no
        /// raw-side one) and a causal or sliding-window `mask`; [`check_attention`](super::check_attention) is the
        /// host check every backend runs. CPU and Vulkan serve it; Metal refuses it.
        ///
        /// `None` leaves every backend on its plain code.
        comp: Option<CompSegment>,
    },
    /// MiniMax-M3 MiniMax Sparse Attention (MSA) block-sparse indexer: for each query row `t`
    /// (`0..rows`, at position `pos + t`) and each indexer head `h` (`0..n_head`), dots `q[t, h]`
    /// against cached indexer keys `k_cache[j]` for every causally visible position `j <= pos + t`,
    /// max-pools over blocks of `block_size` positions (`-inf` for blocks with no visible
    /// positions), adds `+1e30` to the `local_blocks` blocks ending at `(pos + t) / block_size`
    /// (`L - l` for `0 <= l < local_blocks && L >= l`), and selects the top `top_k` block indices
    /// (`<= ceil(kv_len / block_size)`), breaking ties toward the lower block index.
    MsaIndexer {
        /// Indexer queries `[rows, n_head, head_dim]`, f32, RoPE already applied.
        q: TensorId,
        /// Indexer key cache `[cap_rows, head_dim]` — one row per position (`j`).
        k_cache: TensorId,
        /// Selected block indices `[rows, n_head, top_k]`, i32.
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        block_size: u32,
        top_k: u32,
        local_blocks: u32,
        pos: u32,
    },
    /// MiniMax-M3 MiniMax Sparse Attention (MSA): grouped-query attention over only the blocks
    /// selected by [`Op::MsaIndexer`]. For each query row `t` (`0..rows`, at position `pos + t`)
    /// and query head `h` (`0..n_head`, GQA group `kvh = h / (n_head / n_kv)`), attends to every
    /// causally visible key `j <= pos + t` whose block `j / block_size` appears in
    /// `block_idx[t, kvh, 0..top_k]`.
    MsaAttention {
        q: TensorId,
        k_cache: TensorId,
        v_cache: TensorId,
        /// Selected block indices `[rows, n_kv, top_k]`, i32 (from [`Op::MsaIndexer`]).
        block_idx: TensorId,
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        n_kv: u32,
        head_dim: u32,
        scale: f32,
        block_size: u32,
        top_k: u32,
        pos: u32,
    },
    /// Multi-head Latent Attention (DeepSeek V2/V3). Absorbed form: one compressed K row per token
    /// (V is an aliased prefix view), `wk_b` absorbs Q nope into the latent space before the dot
    /// product, and `wv_b` maps the attention output back to per-head space. See `docs/models/deepseek.md`.
    Mla {
        /// Query: `rows × n_head × q_head_dim` (`[nope|rope]` per head, q_pe already rope'd).
        q: TensorId,
        /// KV cache: `kv_len × key_length` (key_length = kv_lora_rank + qk_rope_dim, 576 for V3).
        /// One row per token. V is the first `kv_lora_rank` columns — aliased, no separate cache.
        k_cache: TensorId,
        /// Absorption weight: `[n_head, kv_lora_rank, qk_nope_dim]`. Per head `wk_b[h]ᵀ` maps
        /// each head's q_nope (128) into the latent space (512) before dotting with K.
        wk_b: TensorId,
        /// Output weight: `[n_head, kv_lora_rank, v_head_dim]`. Applied AFTER the KQV product per
        /// head to map the attention output (512-wide) back to per-head output dim (128).
        wv_b: TensorId,
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        q_head_dim: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        qk_rope_dim: u32,
        v_head_dim: u32,
        scale: f32,
        mask: AttnMask,
        pos: u32,
        /// RoPE base frequency for the internal q_pe rope (DeepSeek V2/V3 use 10000.0).
        /// `0.0` skips the internal `q_pe` rope and copies `q_pe` verbatim (`kimi-linear`).
        theta: f32,
        /// Optional per-pair frequency divisors for the internal q_pe rope (YaRN long-context
        /// ramp, `qk_rope_dim/2` floats) — same semantic as `Op::Rope`'s `freq_factors`: the
        /// rotation angle is DIVIDED by `ff[p]` for pair p. `None` = plain RoPE.
        freq_factors: Option<TensorId>,
        /// Optional additive per-(query row, key) score bias `[rows, kv_len]`, f32, added to the
        /// scaled score `q·K[j] * scale` BEFORE the softmax max — i.e. `Σ` in llama.cpp's
        /// `ggml_soft_max_ext(kq, kq_mask, ...)` terms, the mask summand.
        ///
        /// deepseek32's only caller: the lightning indexer's top-k selection, expanded by
        /// [`Op::TopkMask`] into `0` on the selected keys and `-inf` everywhere else. llama.cpp
        /// does exactly this — it adds the top-k mask to the ordinary causal mask and runs DENSE
        /// attention over the full `n_kv`, realising none of the FLOP saving (see `docs/models/deepseek.md`
        /// § "How top-k feeds attention"). Indexing is by KEY POSITION `j`, not by the cache row
        /// `j % cap_rows`, so a ring cache does not shift it.
        ///
        /// `None` for deepseek2 (V2/V2-Lite/V3/V3.1), which attends every causally-eligible key —
        /// and on that path every backend takes its plain code, so this field cannot move V2-Lite's
        /// numerics.
        key_bias: Option<TensorId>,
        /// Optional per-head attention sink logits `[n_head]` f32 (`hy_v4`'s `attn_sinks`): joins
        /// the softmax max and denominator before multiplying by `wv_b`, never the numerator.
        sinks: Option<TensorId>,
    },
    /// Expand `Op::LightningIndexer`'s `[rows, top_k]` i32 key (or block, when `block_ratio > 1`)
    /// indices into the additive `[rows, kv_len]` f32 score mask `Op::Mla::key_bias` (V3.2),
    /// [`CompSegment::bias`] (V4, with `kv_len` the segment's `len`), and `Op::Attention::key_bias`
    /// (`qwen4exp` QSA, with `block_ratio = kpool`) consume: `0.0` at every selected key (or
    /// selected block's tokens plus each row's incomplete tail when `block_ratio > 1`),
    /// `f32::NEG_INFINITY` everywhere else.
    ///
    /// A selected index is not by itself a visible key: when fewer than `top_k` keys are eligible
    /// the indexer fills the tail with ineligible ones, and the consumer's own causal rule keeps
    /// them masked — the reference's `build_top_k_mask` likewise ADDS this mask to the causal
    /// one, so a key is attended only when it is both selected and causally visible.
    ///
    /// This is the whole of "how top-k feeds attention" (`docs/models/deepseek.md`): llama.cpp materialises
    /// the same `[n_kv, n_tokens]` mask and adds it to the causal one, so the numerics are faithful
    /// and the FLOP saving is not taken. Keeping the expansion in its own op (rather than having the
    /// indexer emit a mask directly) is what leaves a later gather open as a pure optimisation.
    ///
    /// Cost, stated because it is the reason a gather exists at all: `rows * kv_len` f32 of scratch
    /// and one extra f32 load per key in the MLA inner loop. The alternative — membership-testing
    /// the index list inside the MLA kernel — needs no scratch but scans `top_k` (≈2048 on V3.2)
    /// per (row, head, key), which is worse by three orders of magnitude on the inner loop.
    ///
    /// `-inf` (not a large finite negative) is safe because at least one key is always selected:
    /// `top_k >= 1` and the indexer's own order ranks every causally-eligible key above every
    /// ineligible one, so each row's softmax max is finite and `exp(-inf - max) == 0` exactly. On
    /// V4 a row may see no compressed key at all, and its max stays finite through the raw keys
    /// the same attention scores first (each row's own key among them).
    /// Indices are read as u32 bit patterns out of the i32 `idx` tensor — [`Op::Argmax`]'s carrier
    /// convention, which is what `Op::LightningIndexer` writes.
    TopkMask {
        /// Selected key (or block, when `block_ratio > 1`) indices `[rows, top_k]`, i32 —
        /// `Op::LightningIndexer`'s `dst`.
        idx: TensorId,
        /// Additive mask `[rows, kv_len]`, f32.
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        top_k: u32,
        /// Positions per block (`1` = one key per index; `> 1` = block-to-token expansion,
        /// masking only blocks `< (pos + t + 1) / block_ratio`, plus the incomplete tail when
        /// `select_tail` is true).
        block_ratio: u32,
        /// Absolute position of query row `0` (used when `block_ratio > 1`).
        pos: u32,
        /// When `block_ratio > 1`, unmask each row's incomplete tail
        /// `[((pos + t + 1) / block_ratio) * block_ratio .. pos + t + 1)` (`qwen4exp` and
        /// `glm5-next`). Must be `false` when `block_ratio == 1`.
        select_tail: bool,
    },
    /// DeepSeek V4's **hyper-connection mixing coefficients** — the whole of `deepseek4.cpp`'s
    /// `build_hc_pre` except its final collapse, i.e. llama.cpp's `ggml_dsv4_hc_comb` plus the
    /// `pre`/`post` gate arithmetic that reference leaves as elementwise views.
    ///
    /// V4 widens the residual stream to `hc` parallel copies and wraps every sublayer
    /// `pre → sublayer → post` (`docs/models/deepseek-v4.md` § "Sinkhorn hyper-connections"). ONE matmul over
    /// the RMS-normed flattened streams produces `mixes` `[rows, (2 + hc)*hc]`; this op turns that
    /// into the three coefficient sets the wrap needs. Per token `t`:
    ///
    /// ```text
    /// pre[t, h]           = sigmoid(mixes[t, h]                * scale[0] + base[h])              + eps
    /// post[t, h]          = sigmoid(mixes[t, hc + h]           * scale[1] + base[hc + h])         * 2
    /// logits[t, dst, src] =         mixes[t, 2hc + dst + hc*src]* scale[2] + base[2hc + dst + hc*src]
    /// comb[t]             = sinkhorn(logits[t])
    /// ```
    ///
    /// with `sinkhorn` making the `hc × hc` matrix approximately doubly stochastic, so no stream's
    /// mass blows up or vanishes with depth:
    ///
    /// ```text
    /// m = softmax over dst        (independently for each src column)
    /// m = m + eps
    /// norm_src(m)                                     // 1 column normalisation, THEN
    /// for _ in 1..n_iter { norm_dst(m); norm_src(m) } // n_iter-1 (row, column) rounds
    ///
    /// norm_src: for each dst, m[dst, :] /= (Σ_src m[dst, src] + eps)
    /// norm_dst: for each src, m[:, src] /= (Σ_dst m[dst, src] + eps)
    /// ```
    ///
    /// Five things that still RUN when got wrong, all read off `build_hc_sinkhorn` and
    /// `ggml_dsv4_hc_comb`'s header comment rather than off prose:
    ///
    /// * **The `comb` chunk starts at `2*hc` and its flat index is `dst + hc*src`.** `dst` is the
    ///   FAST axis. `src + hc*dst` transposes the mixing matrix, and since Sinkhorn's fixed point is
    ///   near-symmetric the output stays plausible — only a value check catches it.
    /// * **The iteration is ASYMMETRIC**: `n_iter` normalisations over `src`, `n_iter - 1` over
    ///   `dst`. The last one is over `src`, which is why `Σ_src` comes out closer to 1 than `Σ_dst`.
    /// * **`eps` is added in THREE places inside Sinkhorn** — once to every element after the
    ///   softmax, and once to each of the two sums before they divide — plus a FOURTH on `pre`.
    ///   None of them is a guard against a zero that cannot happen: the post-softmax `+eps` shifts
    ///   the fixed point the iteration converges to, so dropping it moves the answer.
    /// * **`pre` is `sigmoid` then `+ eps`; `post` is `sigmoid` then `× 2`.** Different tails on
    ///   adjacent, equal-width chunks of the same tensor.
    /// * **llama.cpp's lambda names are inverted relative to its own `dst`/`src` vocabulary.** Its
    ///   `norm_cols` sums over `src` (`ggml_sum_rows` of the PERMUTED matrix) and its `norm_rows`
    ///   sums over `dst` (`ggml_sum_rows` of the matrix as laid out, whose fast axis is `dst`).
    ///   `norm_src`/`norm_dst` above are named for the axis each one actually reduces.
    ///
    /// `gates` is `None` for the **model head** (`build_hc_head`), which collapses the streams one
    /// last time before `output_norm` and has no sublayer to wrap. That is not a separate op: the
    /// head's `output_hc_fn` is `{hc_dim, hc}` instead of `{hc_dim, (2+hc)*hc}`, so its `mixes` is
    /// exactly the `pre` chunk, and its `output_hc_scale` `{1}` / `output_hc_base` `{hc}` are read
    /// at the SAME indices (`scale[0]`, `base[0..hc]`) the wrapping form reads them at. Same
    /// arithmetic, narrower inputs — a second op would have been a copy of the `pre` line.
    ///
    /// `hc` is 4 in every shipped V4 config (llama.cpp `GGML_ASSERT`s it); every backend here
    /// accepts `1..=`[`HYPER_CONNECT_MAX_MULT`] and refuses anything wider rather than read past a
    /// fixed-size per-token scratch array. `n_iter >= 1` is required — `n_iter = 0` would still run
    /// one `norm_src` in the reference (its loop starts at 1), which is a shape no config asks for
    /// and not worth reproducing.
    HyperConnectMix {
        /// `[rows, (2 + hc)*hc]` f32 — the mixing matmul's output. `[rows, hc]` when `gates` is
        /// `None` (the head form).
        mixes: TensorId,
        /// `[3]` f32 — the per-chunk affine slopes. `[1]` when `gates` is `None`.
        scale: TensorId,
        /// `[(2 + hc)*hc]` f32 — the per-element affine offsets, sliced at `0`, `hc` and `2*hc`.
        /// `[hc]` when `gates` is `None`.
        base: TensorId,
        /// Stream-collapse weights `[rows, hc]` f32 — [`Op::HyperConnectPre`]'s `weights`.
        pre: TensorId,
        /// The wrapping form's two extra outputs; `None` for the model head (see above).
        gates: Option<HyperGates>,
        /// Token count.
        rows: u32,
        /// Number of parallel residual streams (`hc_mult`).
        hc: u32,
        eps: f32,
        /// Sinkhorn iteration count. Ignored when `gates` is `None` (nothing to normalise).
        n_iter: u32,
    },
    /// DeepSeek V4 hyper-connection **stream collapse** — llama.cpp's `ggml_dsv4_hc_pre`, the
    /// three-argument `build_hc_pre` overload. Weighted sum of the `hc` parallel residual streams
    /// down to the single vector a sublayer (or the model head) consumes:
    ///
    /// ```text
    /// dst[t, i] = Σ_h x[t, h, i] * weights[t, h]
    /// ```
    ///
    /// `weights` is [`Op::HyperConnectMix`]'s `pre` — strictly positive (a sigmoid plus `eps`), so
    /// this is a convex-ish blend rather than a signed combination, but nothing here depends on
    /// that.
    HyperConnectPre {
        /// The widened residual `[rows, hc, n_embd]` f32.
        x: TensorId,
        /// Per-stream collapse weights `[rows, hc]` f32.
        weights: TensorId,
        /// `[rows, n_embd]` f32.
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
    },
    /// DeepSeek V4 hyper-connection **stream re-expansion** — llama.cpp's `ggml_dsv4_hc_post`, the
    /// non-fused `build_hc_post`. Writes the sublayer's single output back across all `hc` streams
    /// while mixing the streams among themselves, replacing `x = x + f(x)`:
    ///
    /// ```text
    /// dst[t, dst_h, i] = x[t, i] * post[t, dst_h] + Σ_src residual[t, src, i] * comb[t, dst_h, src]
    /// ```
    ///
    /// `residual` is the widened stream as it entered the wrap (NOT the collapsed vector), and
    /// `comb`'s per-token flat index is `dst_h + hc*src` — see [`Op::HyperConnectMix`] on why that
    /// transpose is invisible to anything but a value check.
    HyperConnectPost {
        /// The sublayer's output `[rows, n_embd]` f32.
        x: TensorId,
        /// The widened residual as it entered the wrap `[rows, hc, n_embd]` f32.
        residual: TensorId,
        /// Per-stream output gates `[rows, hc]` f32.
        post: TensorId,
        /// Sinkhorn-normalised mixing matrix `[rows, hc, hc]` f32, `dst_h + hc*src` per token.
        comb: TensorId,
        /// The new widened residual `[rows, hc, n_embd]` f32.
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
    },
    /// Elementwise gated hyper-connection stream collapse (`qwen4exp`'s `build_hc_mix`):
    ///
    /// ```text
    /// dst[t, i] = (1 / hc) * Σ_{h=0..hc-1} x[t, h, i] * sigmoid(gate[t, h, i])
    /// ```
    ///
    /// `x` and `gate` are `[rows, hc, n_embd]` f32 (the per-stream RMS-normed residual and the
    /// upsampled low-rank gate logits), and `dst` is `[rows, n_embd]` f32.
    HyperConnectPreGated {
        x: TensorId,
        gate: TensorId,
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
    },
    /// Elementwise gated hyper-connection stream re-expansion (`qwen4exp`'s `build_hc_combine`):
    ///
    /// ```text
    /// w[t, d]      = 2 * sigmoid(inject[t, d])
    /// dst[t, d, i] = residual[t, d, i] + x[t, i] * w[t, d]
    /// ```
    ///
    /// `x` is `[rows, n_embd]` f32, `residual` and `dst` are `[rows, hc, n_embd]` f32, and
    /// `inject` is `[rows, hc]` f32 (already scaled by `1 / hc`).
    HyperConnectPostGated {
        x: TensorId,
        residual: TensorId,
        inject: TensorId,
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
    },
    /// Independent hyper-connection (iHC) mixing coefficients (`hy_v4`'s comb-free `build_hc_pre`):
    ///
    /// `mixes` is `[rows, 2*hc]` f32, `scale` is `[2]` f32, `base` is `[2*hc]` f32, and `pre` /
    /// `post` are `[rows, hc]` f32:
    /// - `pre[t, h]  = sigmoid(mixes[t, h] * scale[0] + base[h]) + eps`
    /// - `post[t, h] = sigmoid(mixes[t, hc + h] * scale[1] + base[hc + h]) * magnitude + eps`
    HyperConnectMixIndep {
        mixes: TensorId,
        scale: TensorId,
        base: TensorId,
        pre: TensorId,
        post: TensorId,
        rows: u32,
        hc: u32,
        eps: f32,
        magnitude: f32,
    },
    /// Independent hyper-connection (iHC) stream re-expansion (`hy_v4`'s comb-free
    /// `build_hc_post`):
    ///
    /// ```text
    /// dst[t, d, i] = residual[t, d, i] + x[t, i] * post[t, d]
    /// ```
    ///
    /// `x` is `[rows, n_embd]` f32, `residual` and `dst` are `[rows, hc, n_embd]` f32, and
    /// `post` is `[rows, hc]` f32.
    HyperConnectPostIndep {
        x: TensorId,
        residual: TensorId,
        post: TensorId,
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
    },
    /// Elementwise SiLU activation: `dst[i] = x[i] / (1 + exp(-x[i]))` over `n` f32 elements.
    /// In place when `dst == x`.
    Silu { x: TensorId, dst: TensorId, n: u32 },
    /// Elementwise tanh-approximated GELU activation (`ggml_gelu`, matching
    /// [`crate::math::gelu_tanh_slice`]): `dst[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
    /// over `n` f32 elements. In place when `dst == x`.
    Gelu { x: TensorId, dst: TensorId, n: u32 },
    /// Elementwise exact-erf GELU activation (`ggml_gelu_erf`, matching
    /// [`crate::math::gelu_erf_slice`]): `dst[i] = 0.5 * x * (1 + erf(x / sqrt(2)))` over `n`
    /// f32 elements. In place when `dst == x`.
    GeluErf { x: TensorId, dst: TensorId, n: u32 },
    /// Elementwise squared ReLU: `dst[i] = max(x[i], 0)²`, length `n` (Nemotron-H dense FFN and
    /// ungated shared expert).
    ReluSquared { x: TensorId, dst: TensorId, n: u32 },
    /// Elementwise xIELU (`apertus`, matching `ggml_xielu`):
    ///
    /// ```text
    /// alpha_n_eff = beta + softplus(alpha_n)
    /// alpha_p_eff = softplus(alpha_p)
    /// y = alpha_p_eff * x * x + beta * x                       if x > 0
    ///   = (expm1(min(x, eps)) - x) * alpha_n_eff + beta * x    if x <= 0
    /// ```
    ///
    /// Takes raw per-layer `(alpha_n, alpha_p, beta, eps)` over `n` f32 elements. In place when
    /// `dst == x`.
    Xielu {
        x: TensorId,
        dst: TensorId,
        n: u32,
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    },
    /// Activation sparsity (`gemma3n` FFN gate on the first `n_layer_sparsity` layers): for each
    /// row `r` of `dim >= 2` elements, compute `mean = (sum_i x[r, i]) / dim` and sample standard
    /// deviation `std = sqrt(sum_i (x[r, i] - mean)^2 / (dim - 1))`, then clamp
    /// `dst[r, i] = max(x[r, i] - (mean + std * std_mul), 0)`. In place when `dst == x`.
    GaussianTopk {
        x: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        std_mul: f32,
    },
    /// Per-row L2 magnitude match (`gemma3n` AltUp widen and unembed): for each row `r` of `dim`
    /// elements, scale `x[r, :]` to have the same Euclidean norm as `target[r, :]`:
    /// `dst[r, i] = (x[r, i] * sqrt(sum_j target[r, j]^2)) / sqrt(sum_j x[r, j]^2)`.
    /// In place when `dst == x`.
    MatchMagnitude {
        x: TensorId,
        target: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
    },
    /// AltUp prediction step (`gemma3n` per-layer stream mix): given widened streams
    /// `x: [rows, n_altup, n_embd]` and per-token mixing matrices `coefs: [rows, n_altup * n_altup]`,
    /// computes `dst[t, dst_s, d] = sum_{src_s} x[t, src_s, d] * coefs[t, dst_s * n_altup + src_s] + x[t, dst_s, d]`.
    AltupPredict {
        x: TensorId,
        coefs: TensorId,
        dst: TensorId,
        rows: u32,
        n_altup: u32,
        n_embd: u32,
    },
    /// Per-layer n-gram hash embedding gate (`qwen4exp` PLE and `deepseek41` Engram):
    ///
    /// ```text
    /// s            = (1 / sqrt(n_embd)) * Σ_{i=0..n_embd-1} key[t, h, i] * query[t, h, i]
    /// sign         = copysign(+1, s) if copysign else sgn(s)
    /// gate         = sigmoid(sign * sqrt(max(|s|, 1e-6)))
    /// dst[t, h, i] = value[t, i] * gate
    /// ```
    ///
    /// where `sgn(0) = 0`, `sgn(x > 0) = 1`, `sgn(x < 0) = -1` (matching `ggml_sgn`), while
    /// `copysign` maps `s >= 0` to `+1` (`deepseek41.cpp`'s `build_engram`). `key` and `query` are
    /// `[rows, hc, n_embd]` f32, `value` is `[rows, n_embd]` f32, and `dst` is
    /// `[rows, hc, n_embd]` f32.
    PleGate {
        key: TensorId,
        query: TensorId,
        value: TensorId,
        /// Optional additive per-stream, per-channel gate offset `[hc, n_embd]` (`hy_v4_flash`
        /// `engram_hc_scale`), added to `gate` before multiplying `value`.
        hc_scale: Option<TensorId>,
        /// Optional per-token F32 validity multiplier `[rows]` (`hy_v4_flash` `engram_valid`),
        /// masking out tokens outside the Engram token map (including any bias-only signal).
        valid: Option<TensorId>,
        dst: TensorId,
        rows: u32,
        hc: u32,
        n_embd: u32,
        copysign: bool,
    },
    /// Pooled sparse-indexer key builder (`hy-v4-flash.cpp`'s `build_pool_select`): gathers packed
    /// `[value | gate]` rows `[cap_rows, 2 * n_embd]` from the indexer cache via `pool_idxs`
    /// (`[n_pool, kpool]` I32), adds per-slot position bias `ape` (`[kpool, n_embd]`) to the
    /// gate half, takes a per-channel softmax across `kpool`, and writes the weighted sum of the
    /// value half to `dst` (`[n_pool, n_embd]` F32).
    IndexPool {
        k_cache: TensorId,
        pool_idxs: TensorId,
        ape: TensorId,
        dst: TensorId,
        n_pool: u32,
        kpool: u32,
        n_embd: u32,
    },
    /// Pooled sparse-indexer scoring, top-`n_top_pool` pool selection, and mask expansion
    /// (`hy-v4-flash.cpp`'s `build_pool_select`): scores `q` (`[rows, n_head, head_dim]`) against
    /// pooled & roped keys `k_pooled` (`[n_pool, head_dim]`) with `max(dot, 0) * (weights[t, h] *
    /// scale) + pool_mask[t, p]`, picks the top `n_top_pool` finite pools (by score DESC, pool
    /// index ASC), expands them through `pool_idxs` (`[n_pool, kpool]`) plus optional own-pool
    /// `tail_idxs` (`[rows, kpool]`), and applies the causal bound `c <= pos + t` into `dst`
    /// (`[rows, kv_len]`, `0.0` kept / `-inf` masked).
    IndexPoolSelect {
        q: TensorId,
        k_pooled: TensorId,
        weights: TensorId,
        pool_mask: TensorId,
        pool_idxs: TensorId,
        tail_idxs: Option<TensorId>,
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_pool: u32,
        kpool: u32,
        n_head: u32,
        head_dim: u32,
        n_top_pool: u32,
        scale: f32,
        pos: u32,
    },
    /// DeepSeek V4 compressor **pooling** — the shared core of both compressor variants
    /// (`deepseek4.cpp`'s `build_hca_compressed_kv_from_state` and
    /// `build_overlap_compressed_kv_from_state`). Each block collapses a `window` of cached KV rows
    /// into ONE row by a softmax-weighted average, the weights coming from a parallel `window` of
    /// per-element scores:
    ///
    /// ```text
    /// m        = max_w scores[b, w, c]
    /// dst[b,c] = (Σ_w values[b, w, c] * exp(scores[b, w, c] − m)) / (Σ_w exp(scores[b, w, c] − m))
    /// ```
    ///
    /// **The softmax runs over the WINDOW axis, per channel** — NOT over `n_embd`. That is what the
    /// pair of `ggml_permute`s around the `ggml_soft_max` in the reference buys: they make the
    /// window the fast axis so ggml's row-softmax reduces over it. Reducing over the feature axis
    /// instead runs, produces finite, plausibly-scaled output, and is wrong; it is the single thing
    /// this op exists to pin down. Both `values` and `scores` are laid out `[blocks, window,
    /// n_embd]` here (`n_embd` fastest, as [`Op::HyperConnectPost`]'s `residual` is), so the
    /// permutes are folded into this op's indexing — nothing is materialised, and the two full
    /// `ggml_cont`s of the permuted `[n_embd, window, blocks]` tensors the reference pays are
    /// simply absent.
    ///
    /// **`-inf` scores are a normal input, not an edge case.** The overlapping compressor appends a
    /// sentinel row of `-INFINITY` scores over zero values (`dsv4_append_zero_row(…, true)`) and
    /// the state gather points every out-of-range window slot at it, so early blocks routinely read
    /// a window with some `-inf` lanes; those must weigh exactly zero, which the max-subtract above
    /// gives and a bare `exp(x)/Σexp(x)` does not.
    ///
    /// A window that is entirely `-inf` has no defined softmax (`0/0`). **Every backend here writes
    /// `0.0` for that channel.** This DEVIATES from ggml, which computes `exp(-inf − -inf)` = `NaN`
    /// and propagates NaN across the row (`ggml_vec_soft_max_f32` in `ggml-cpu/vec.cpp`, called
    /// from `ggml_compute_forward_soft_max_f32`, which only catches it behind an `assert(sum > 0.0)`
    /// compiled out of release builds). Zero is chosen because it is the value the sentinel's own
    /// zero `values` make meaningful, because a NaN cannot be told from a real defect once it has
    /// poisoned the rest of the graph, and because three backends can be *tested* to agree on `0.0`
    /// where `NaN != NaN` makes a parity assertion vacuous. Scores are otherwise assumed finite:
    /// a `+inf` or `NaN` score is out of contract and unchecked.
    CompressPool {
        /// The gathered KV window `[blocks, window, n_embd]` f32.
        values: TensorId,
        /// The gathered score window `[blocks, window, n_embd]` f32, `-inf` where a slot is a
        /// sentinel.
        scores: TensorId,
        /// The pooled block rows `[blocks, n_embd]` f32.
        dst: TensorId,
        /// Compressed block count.
        blocks: u32,
        /// Cached rows pooled per block — `DSV4_HCA_RATIO` for the HCA compressor, `2*ratio` for
        /// the overlapping CSA/LID one (it concatenates a previous and a current half).
        window: u32,
        /// Channels per row; the compressor's `n_embd_head`, doubled where the tier doubles it.
        n_embd: u32,
    },
    /// DeepSeek's **lightning indexer** (V3.2: `deepseek32.cpp`'s `// lightning indexer` block, the
    /// non-fused branch; V4: `deepseek4.cpp`'s `build_lid_top_k`, whose fused form is ggml's
    /// `GGML_OP_LIGHTNING_INDEXER` with the same arithmetic): a cheap per-(query row, key)
    /// relevance score whose top-`top_k` keys are the only ones that layer's real attention may
    /// then see. Per query row `t` at absolute position `abs = pos + t`:
    ///
    /// ```text
    /// score[t, j] = Σ_h  (w[t, h] * scale) * ReLU( q[t, h] · k[j] )     for j < (abs + 1) / block_ratio
    /// dst[t, :]   = the top_k key positions j by (score DESC, j ASC)
    /// ```
    ///
    /// With `block_ratio` 1 (V3.2) the bound is `j <= abs`, one key per token. V4's keys are the
    /// LID compressor's blocks (`kv_lid`, one row per `block_ratio` positions), and a block is
    /// eligible from the token that completes it on: the integer floor is the compressed mask's
    /// `n_visible` (`dsv4_set_kq_mask`), so the indexer and [`CompSegment`] agree on every key.
    ///
    /// Four things the reference pins down that a plausible-looking variant gets silently wrong:
    ///
    /// * **One key head shared by every indexer query head** (MQA): `k_cache` holds ONE
    ///   `head_dim`-wide row per token, dotted against all `n_head` query heads. (llama.cpp's
    ///   `indexer_k` is `{head_size, 1, n_tokens}` against `indexer_q`'s `{head_size,
    ///   n_indexer_head, n_tokens}`.)
    /// * **The ReLU is INSIDE the head-weighted sum**, applied to each head's raw dot before the
    ///   `w` multiply — `ggml_relu` then `ggml_mul` then `ggml_sum_rows`. A ReLU on the summed
    ///   score instead would only clamp negatives and would leave the ordering of the positive
    ///   scores untouched, so it passes any test whose winners all score positive.
    /// * **`scale` multiplies the per-head WEIGHT, never the score.** It is the `1/sqrt(head_dim *
    ///   n_head)` normaliser, which llama.cpp folds into `indexer_weights` with a `ggml_scale`
    ///   ("pre-scale weights to avoid scaling operations on huge indexer_score tensor") rather than
    ///   scaling the `[n_kv, rows]` score tensor. Same value, different rounding, so it is carried
    ///   here as an op field applied to `w[t, h]` instead of being left to the caller. Note this is
    ///   the one part of the arithmetic **no test can guard through this op's output**: a positive
    ///   uniform factor is order-preserving, so dropping it or moving it onto the score selects the
    ///   same keys (`lightning_indexer_scale_cannot_change_the_selection` asserts exactly that
    ///   invariance). It is kept faithful so the intermediate SCORES stay comparable with the
    ///   reference during bring-up.
    /// * **The head sum runs `h` ASCENDING** (`ggml_sum_rows` over the contiguous head axis), which
    ///   is the accumulation order every backend here reproduces.
    ///
    /// What the CALLER owes (deepseek32's traps, see `docs/models/deepseek.md` § "The lightning indexer"):
    /// `q` arrives ALREADY ASSEMBLED and ALREADY ROPE'D — this op does no rope of its own (unlike
    /// [`Op::Mla`], which ropes its q_pe internally). V3.2's indexer head is laid out
    /// `[rope | nope]`, the OPPOSITE of the MLA head, and its rope is NEOX where the main rope is
    /// NORM; V4 ropes the head's tail with the compressed-layer rope instead (`build_lid_top_k`'s
    /// `ggml_rope_set_offset`). Both are the graph builder's problem, and by the time the head
    /// reaches here it is just `head_dim` floats.
    /// The **Hadamard rotation** llama.cpp applies to `q` and `k` is deliberately NOT ported: it is
    /// one orthogonal transform applied identically to both sides, so it preserves every dot
    /// product and exists only for quantisation friendliness — nothing to reproduce in an
    /// unquantised port, and the caller must not apply it to one side alone.
    ///
    /// `dst` holds `rows * top_k` **i32 key indices** (the shape `ggml_top_k` produces), written as
    /// raw i32 words on a device and as u32 bit patterns in the host interpreter's f32 slots —
    /// the same carrier convention as [`Op::Argmax`]'s token id. Each index is a key position in
    /// `[0, kv_len)`, which is also its cache ROW: unlike [`Op::Mla`], this op does NOT fold `j %
    /// cap_rows`, and every backend refuses a cache with fewer than `kv_len` rows. A wrapped ring
    /// cannot arise here and could not be served if it did — masking is causal only, so position 0
    /// is eligible for every query row, and a ring that had wrapped would have overwritten row 0
    /// with a later position before this op ever ran. (V3.2's indexer has no sliding window, nor
    /// does V4's block cache, which holds every block of the context; the caches that wrap in this
    /// codebase are the SWA ones.) Emitting indices rather than a `-inf`
    /// mask keeps both the mask expansion and a later gather open to the consumer (see
    /// `docs/models/deepseek.md` § "How top-k feeds attention"): llama.cpp itself expands them back into a
    /// mask and runs dense attention, realising none of the FLOP saving.
    ///
    /// **Ordering is total and identical on every backend**: by score descending, ties broken
    /// toward the LOWER key index. Keys past the causal bound rank below every eligible
    /// key and among themselves by ascending index, so when fewer than `top_k` keys are eligible
    /// the tail fills with the lowest ineligible positions. That short case is llama.cpp's too —
    /// it clamps only against `n_kv` (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`) and
    /// never against the causal count, so `ggml_top_k`'s `std::partial_sort` returns masked
    /// `-INFINITY` entries in the tail; their order there is genuinely unspecified (it is not a
    /// stable sort, and the kernel then swaps `dst[0]`/`dst[1]` "to emphasize that the order is not
    /// important"), which is harmless only because the consumer re-applies the causal mask. This op
    /// picks the deterministic member of that family rather than inheriting the ambiguity.
    ///
    /// `top_k <= kv_len` is a precondition (the caller clamps, as llama.cpp's `min` does); each
    /// backend refuses a larger `top_k` rather than naming keys that do not exist. Masking is
    /// causal only — neither indexer has a sliding window, so there is no [`AttnMask`] here.
    LightningIndexer {
        /// Indexer queries `[rows, n_head, head_dim]`, f32, rope already applied.
        q: TensorId,
        /// Indexer key cache `[cap_rows, head_dim]` — ONE row per key (MQA): per token on V3.2, per
        /// compressed block on V4. `cap_rows = numel / head_dim` must be at least `kv_len`; key `j`
        /// is row `j` (see above on why there is no ring fold here).
        k_cache: TensorId,
        /// Per-head indexer weights `w` `[rows, n_head]`, f32 — `indexer_proj · x`, UNSCALED (this
        /// op applies `scale`).
        weights: TensorId,
        /// Selected key indices `[rows, top_k]`, i32.
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        /// `1/sqrt(head_dim * n_head)` — multiplies `w[t, h]`, NOT the score (see above).
        scale: f32,
        /// Absolute position of the first query row (the causal bound is `pos + t`).
        pos: u32,
        /// Positions per key, at least 1: key `j` is eligible for the row at `abs` iff
        /// `j < (abs + 1) / block_ratio`. 1 is V3.2's per-token cache; V4's LID cache uses
        /// `DSV4_CSA_RATIO`.
        block_ratio: u32,
    },
    /// Two-level candidate-block lightning indexer (`deepseek41.cpp`'s `build_attention41`):
    /// identical to [`Op::LightningIndexer`]'s scoring and top-`top_k` selection, paired with one
    /// of two candidate-block roles:
    ///
    /// - **Source (`cand_dst: Some(dst_blocks)`, `cand_src: None`)**: pools `score[t, j]` by max
    ///   over `cand_block_size`-key blocks (`-inf` for blocks with no eligible keys), adds `+1e30`
    ///   to the block containing each row's newest eligible key `(n_vis - 1) / cand_block_size`
    ///   when `n_vis > 0`, and writes the top `cand_top_k` block indices into `dst_blocks`
    ///   (`[rows, cand_top_k]`, i32).
    /// - **Consumer (`cand_src: Some(src_blocks)`, `cand_dst: None`)**: masks `score[t, j]` to
    ///   `-inf` for every key whose block `j / cand_block_size` is not in `src_blocks[t, :]`
    ///   before selecting the top `top_k` keys into `dst`.
    LightningIndexerCand {
        q: TensorId,
        k_cache: TensorId,
        weights: TensorId,
        dst: TensorId,
        cand_src: Option<TensorId>,
        cand_dst: Option<TensorId>,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        cand_block_size: u32,
        cand_top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
    },
    /// Gated FFN activation: `dst[r,i] = act(gate[r,i]) * up[r, i + up_off]` (`rows × nff`). `gate`
    /// and `up` are separate handles (a backend may fuse them into one buffer internally). `up_off`
    /// shifts the `up` read by a whole-element offset so a layer-major slice of a bigger buffer can
    /// be consumed in place (Gemma E2B per-layer embedding); 0 for the normal case. `up_stride`
    /// is the per-row stride of the `up` buffer when it's embedded in a wider row-major tensor;
    /// 0 means the rows are tightly packed (stride = nff).
    /// `gate_stride` is the same for the `gate` buffer — used when gate data is strided in a wider
    /// interleaved buffer (e.g. qwen35's q+g layout where query and gate share rows).
    /// `gate_block_width` (>0) means the gate is interleaved in blocks of this width, with each
    /// block containing query+gate pairs (qwen35: block_width = 2*hd, gate at offset hd within block).
    GatedAct {
        gate: TensorId,
        up: TensorId,
        dst: TensorId,
        rows: u32,
        nff: u32,
        act: Activation,
        up_off: u32,
        up_stride: u32,
        gate_stride: u32,
        gate_block_width: u32,
        /// Per-layer SwiGLU clamp — `swiglu_clamp_shexp[il]` on this (dense / shared-expert) path,
        /// resolved through [`swiglu_clamp`] or [`swiglu_clamp_post`] so `None` is the disabled
        /// state.
        ///
        /// [`SwigluClamp::PreAct`] replaces `act(gate) * up` with
        /// **`act(min(gate, limit)) * clamp(up, -limit, limit)`** (DeepSeek V4's
        /// `ggml_swiglu_clamp`). [`SwigluClamp::PostAct`] replaces it with
        /// **`min(act(gate), limit) * clamp(up, -limit, limit)`** (`step35` / `llama-graph.cpp`'s
        /// `LLM_FFN_SILU` fallback).
        ///
        /// Only [`Activation::Silu`] and [`Activation::Gelu`] carry it (the two the reference's
        /// gated arms use); a clamped [`Activation::Sigmoid`] or [`Activation::ReluSquared`] has no
        /// caller, and every backend refuses both. `None` for every non-clamping arch, so no
        /// current model's numerics move.
        swiglu_clamp: Option<SwigluClamp>,
    },
    /// Gated FFN activation over a COMBINED `gu` buffer `[rows, 2*nff]` (gate half first, up half
    /// second per row): `dst[r,i] = act(gu[r,i]) * gu[r, nff+i]`. Produced when the runner
    /// concatenates the gate+up weights into one `[2*nff, ne]` tensor so the FFN input projection
    /// is a single GEMV/GEMM instead of two (see `Capabilities::combined_gu`).
    GatedActFused {
        gu: TensorId,
        dst: TensorId,
        rows: u32,
        nff: u32,
        act: Activation,
        /// Per-layer SwiGLU clamp, same arithmetic and same constraints as
        /// [`Op::GatedAct::swiglu_clamp`] — see there.
        swiglu_clamp: Option<SwigluClamp>,
    },
    /// `dst[i] = a[i] + b[i]` (residual add). In place when `dst == a`.
    Add {
        a: TensorId,
        b: TensorId,
        dst: TensorId,
        n: u32,
    },
    /// Broadcast bias add: `dst[r*n + c] = x[r*n + c] + bias[c]` for `r` in `0..rows`, `c` in
    /// `0..n`. `bias` is a length-`n` vector added to every one of the `rows` rows (a projection's
    /// `Wx + b`). Qwen2/2.5 bias their q/k/v projections; the seam has no bias otherwise. In place
    /// when `dst == x`.
    AddBias {
        x: TensorId,
        bias: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
    },
    /// `dst[i] = x[i] * s` (Gemma per-layer output scale, embedding scale).
    Scale {
        x: TensorId,
        dst: TensorId,
        s: f32,
        n: u32,
    },
    /// Broadcast elementwise multiply: `dst[r*n+c] = x[r*n+c] * vec[c]` for `r` in `0..rows`, `c`
    /// in `0..n` — the multiplicative twin of [`Op::AddBias`]. `vec` is a length-`n` weight
    /// (diffusion-gemma's router input scale `ffn_gate_inp.scale`, applied to the router's
    /// rmsnorm-noscale'd input before the router `Linear`; see `docs/models/diffusion-gemma.md`).
    MulVec {
        x: TensorId,
        vec: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
    },
    /// Prism's `prism.hadamard` input transform (Bonsai 2): over `rows` rows of `n`, each row cut
    /// into blocks of `block`, the unnormalized Sylvester-Walsh-Hadamard transform `H±` of every
    /// block (entry `(i, j)` is `-1` where `i & j` has an odd number of bits set, else `1`), with
    /// the length-`n` weight `signs` applied before it, `dst = H±·(signs ⊙ x)`, or when
    /// `inverse` after it, `dst = signs ⊙ H±·x`. The normalizing `1/√block` is the caller's to
    /// fold into `signs`. Computed as the butterfly: `log2(block)` stages, the pair stride
    /// doubling from 1, each pair `(a, b)` becoming `(a + b, a - b)`, in that order on every
    /// backend. `dst` may be `x`. Geometry is checked on the host by [`check_hadamard`](super::check_hadamard).
    Hadamard {
        x: TensorId,
        signs: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
        block: u32,
        inverse: bool,
    },
    /// [`Op::Hadamard`] with the `prism.hadamard.gdn_v_grouped` value-head permutation folded into
    /// its input read (see [`HadamardPerm`]). One dispatch where the graph previously permuted the
    /// input through `nk * rep` strided copies and then transformed it. Geometry is checked by
    /// [`check_hadamard`](super::check_hadamard); the permutation is applied before the signs and
    /// butterfly, and `dst` may not be `x`.
    HadamardPerm {
        x: TensorId,
        signs: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
        block: u32,
        inverse: bool,
        hd: u32,
        nk: u32,
        rep: u32,
    },
    /// Position-dependent attention temperature, llama.cpp's `llm_graph_input_attn_temp`: row `r`
    /// of `x` sits at absolute position `p = pos + r` and is multiplied by
    ///
    /// ```text
    /// ln(floor((p + offset) / floor_scale) + 1) * scale + 1
    /// ```
    ///
    /// so `dst[r*n + c] = x[r*n + c] * factor(pos + r)` over `rows` rows of `n` columns. The
    /// factor is exactly 1 until `p + offset` reaches `floor_scale`. The reference applies it to
    /// a layer's whole Q (llama4's NoPE layers, `deepseek2`'s `attention.temperature_scale`).
    ///
    /// The reference forms `(p + offset) / floor_scale` in `f32` and takes the logarithm in
    /// `f64`. Here `offset` is a whole number (every builder that sets it passes 0 or 1), so the
    /// quotient is an exact integer division; below 2^24 the reference's `f32` quotient floors to
    /// the same integer. `floor_scale` must be nonzero, which the reference asserts too. In place
    /// when `dst == x`. The position is baked in, like [`Op::Attention::pos`], so a replayed
    /// decode tape cannot carry it.
    AttnTemp {
        x: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
        pos: u32,
        floor_scale: u32,
        scale: f32,
        offset: u32,
    },
    /// Per-head position-dependent query scale (`mistral-large4`): for row `r` at absolute
    /// position `p = pos + r`, head `h`, and lane `d`,
    /// `dst[r, h, d] = x[r, h, d] * (s[h] * ln(p + 1) + b[h])`.
    ///
    /// `s` and `b` are `[n_head]` weights (`attn_ssmax.weight`/`.bias` on the attention query and
    /// `indexer.ssmax.weight`/`.bias` on the lightning-indexer query before ReLU). In place when
    /// `dst == x`. The starting position `pos` is baked in, like [`Op::AttnTemp::pos`].
    Ssmax {
        x: TensorId,
        s: TensorId,
        b: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        pos: u32,
    },
    /// `dst[i] = cap * tanh(x[i] / cap)` (Gemma final-logit softcap).
    Softcap {
        x: TensorId,
        dst: TensorId,
        cap: f32,
        n: u32,
    },
    /// `dst[r] = argmax(x[r*n..(r+1)*n])` for `rows` rows, each id a u32 bit-pattern in an f32
    /// tensor slot. Greedy sampling on the device: the generated token id(s) are the ONLY thing
    /// that crosses back to the host (4 bytes/row), not the `[rows, vocab]` logits. Strict `>`
    /// keeps the lowest index on ties (per row), matching the host-side sampler. `rows == 1` is
    /// the decode-loop shape; `rows > 1` is the MTP speculative-verify accept (issue #31) —
    /// small m, so backends may run m sequential single-row reductions (a whole-vocab
    /// single-workgroup scan measured SLOWER than downloading the logits). Backends without
    /// multi-row support advertise `Capabilities::argmax_rows == false`; the runner gates.
    Argmax {
        x: TensorId,
        dst: TensorId,
        n: u32,
        rows: u32,
    },
    /// Fused single-row argmax + softmax top-1 probability (MTP draft-loop accept, issue #33
    /// follow-up to `Op::Argmax`'s VERIFY-side fusion, de35727): `dst_id[0] = argmax(x[0..n])`
    /// (u32 bit-pattern, strict `>` lowest-index tie-break — identical rule to [`Op::Argmax`]) and
    /// `dst_prob[0] = softmax(x[0..n])[dst_id[0]] = 1 / sum_j exp(x[j] - x[dst_id[0]])`. It gives
    /// the MTP self-chaining draft loop an 8-byte readback in place of a full `[vocab]` logits
    /// download and a host `argmax`/`exp`-sum scan each step, where the host scan (not the
    /// download bytes) is the measured dominant cost (~650-700us/step on a 151936-vocab head, vs
    /// ~25-50us for the download itself). Single row only (the draft loop self-chains one token at
    /// a time; unlike
    /// `Op::Argmax` there's no multi-row MTP-verify use case here — verify's accept is `Op::Argmax`
    /// with `rows = m`, a DIFFERENT accept rule that doesn't need a probability at all). Backends
    /// implement this as a two-stage reduction (256-way slice-parallel partials -> one-workgroup
    /// merge), the SAME shape `Op::Argmax` uses and for the SAME reason (a single-workgroup
    /// whole-vocab scan measured slower than the download it replaces — see that op's doc); the
    /// merge combines each stage's `(max, argmax, sum_exp)` triple via the standard online-softmax
    /// rule (`new_sum = a.sum*exp(a.max-new_max) + b.sum*exp(b.max-new_max)`), which is NOT
    /// guaranteed bit-identical to the host's strictly-sequential `sum_j exp(x[j]-max)` (parallel
    /// reduction reorders the float additions) — harmless in practice because
    /// `mtp::DEFAULT_P_MIN == 0.0` and a softmax top-1 probability is always `> 0.0`, so the
    /// `prob < p_min` accept/reject decision the caller makes from `dst_prob` can never flip on
    /// the default path regardless of reduction order; a future non-zero `p_min` near a genuine
    /// `prob` value would need the caller to tolerate the same ULP-level slack the two-stage
    /// `Op::Argmax` already accepts for ties. Backends without a device kernel advertise
    /// `Capabilities::argmax_prob == false`; the caller keeps the host logits-download path.
    ArgmaxProb {
        x: TensorId,
        dst_id: TensorId,
        dst_prob: TensorId,
        n: u32,
    },
    /// Device-side repetition, presence, and frequency penalties applied in place to `x[0..n]`
    /// from the device token history buffer `hist` (`[seed_len + max_new]` u32: `seed_len`
    /// trailing prompt tokens followed by generated tokens). `state` is a zero-initialized
    /// `[n]` u32 scratch buffer that the op sparse-clears back to zero before returning.
    /// No-op when `pos + 1 < prompt_len` (per-token prompt-feed steps before the frontier).
    /// Matches host `Penalties::apply`: distinct-once `repeat` over the trailing `last_n`
    /// entries of `hist[0..cursor]`, then additive `presence + frequency * count` over generated
    /// entries `hist[seed_len..cursor]`, saturating finite logits to `[-f32::MAX, f32::MAX]`
    /// while preserving `-inf` and skipping out-of-range ids (`t >= n`, including `u32::MAX`).
    Penalties {
        x: TensorId,
        hist: TensorId,
        state: TensorId,
        n: u32,
        prompt_len: u32,
        seed_len: u32,
        last_n: u32,
        repeat: f32,
        presence: f32,
        frequency: f32,
        pos: u32,
    },
    /// Device-side stochastic sampling: `dst[0] = sample(x[0..n])` (u32 id bit-pattern in the f32
    /// slot) via temperature + top-k + top-p, inverse-CDF'd with the uniform draw read from the
    /// 1-float `u` Input — the host draws u (4 bytes/token) and reads back only the id, the
    /// `[vocab]` logits never leave the device. Same order of operations as the host sampler
    /// (top-k select desc, ties to the lower index → raw-prob nucleus cutoff → softmax(temp) →
    /// CDF walk), so a sampled request draws from the same distribution; a backend's `exp` is not
    /// the host's `math::exp`, so a `u` near a CDF boundary may pick a neighbouring token and a
    /// seed need not reproduce the host's tokens. `top_k` is either `2..=64` (bounded top-k) or
    /// `0` (full-vocabulary mode when [`crate::backend::Capabilities::gpu_sample_full_vocab`] is
    /// set: the backend computes the full-vocabulary raw softmax denominator and writes the
    /// `u32::MAX` overflow sentinel to `dst[0]` if the nucleus/min-p support does not fit within
    /// its candidate capacity, signaling the runner to fall back to host sampling). `min_p > 0`
    /// drops tokens with raw logit below `min(maxl + ln(min_p), maxl)` (always keeping the top
    /// token), intersecting with `top_p` on raw logits before temperature.
    Sample {
        x: TensorId,
        u: TensorId,
        dst: TensorId,
        n: u32,
        top_k: u32,
        temp: f32,
        top_p: f32,
        min_p: f32,
    },
    /// DiffusionGemma's entropy-bound sample: each of `rows` rows of `x` (`[rows, n]` f32 logits)
    /// is reduced to three scalars, so the logits need not leave the device. `draws` is `rows + 1`
    /// f32: one uniform `u[r]` in `[0, 1)` per row, drawn by the host, then the temperature
    /// divisor `temp_inv` shared by all rows. It must be a graph `Input`: it changes every denoise
    /// step while the graph does not, and a backend may read `temp_inv` from it on the host when
    /// it records. For row `r`, over `z[v] = x[r, v] * temp_inv`:
    ///
    /// - `m = max_v z[v]`, and `dst_argmax[r]` is the lowest `v` that attains it;
    /// - `e[v] = exp(z[v] - m)` and `Z = sum_v e[v]`;
    /// - `dst_entropy[r] = -sum_v p[v] * ln p[v]` over `p[v] = e[v] / Z > 0`;
    /// - `dst_sampled[r]` is the first `v`, in index order, whose running sum of `e` reaches
    ///   `u[r] * Z`, or `n - 1` if rounding leaves none.
    ///
    /// `dst_argmax` and `dst_sampled` are `[rows]` u32 ids as bit patterns in f32 slots
    /// ([`Op::Argmax`]'s carrier); `dst_entropy` is `[rows]` f32. `dst_max` and `dst_z`, when
    /// `Some`, also receive `[rows]` f32: the row's `m` and `Z` (kept for a later op that reuses
    /// the sampler's own max and normaliser). The CPU backend computes this in
    /// f32 in index order ([`crate::sampling::eb_sample_row`]) and is the reference. A GPU sums in
    /// another order, and may compute the entropy as `ln Z - sum(e * (z - m)) / Z`, so its bits
    /// differ. [`check_eb_sample`](super::check_eb_sample) checks the geometry on the host.
    EbSample {
        x: TensorId,
        draws: TensorId,
        dst_argmax: TensorId,
        dst_entropy: TensorId,
        dst_sampled: TensorId,
        dst_max: Option<TensorId>,
        dst_z: Option<TensorId>,
        rows: u32,
        n: u32,
    },
    /// EXPERIMENTAL sparse self-conditioning soft-embedding (`kernels.exp_sparse_sc`, off by
    /// default; DiffusionGemma): a fused per-row pass over `x` (`[rows, vocab]` f32 canvas logits)
    /// that keeps the row's `k` largest probabilities under `softmax(x * temp_inv)` and gathers
    /// those `k` embedding rows. For each row `r`, over `z[v] = x[r, v] * temp_inv`:
    ///
    /// - `m = max_v z[v]`, `Z = Σ_v exp(z[v] - m)`, `p[v] = exp(z[v] - m) / Z`;
    /// - the kept set is the `k` largest `z` (ties may resolve in any order; equal `z` give equal
    ///   `p`, so the kept probability multiset is the same);
    /// - `dst[r, :] = Σ_k p[idx_k] · table[idx_k, :]` (`table` is the row-major f16 `[vocab, ne]`
    ///   embedding Weight, row `v` = token `v`'s embedding);
    /// - `dst_dropped[r] = max(0, 1 - Σ_k p[idx_k])`, the kept-out mass.
    ///
    /// Replaces the dense `[rows, vocab]` softmax + `[ne, vocab]` GEMM of the in-graph
    /// self-conditioning. Not what the reference computes: `||dst - dense_dst|| ≤ dst_dropped ·
    /// max_v ||table[v]||` for any norm, which the caller reports per step. The CPU backend is
    /// the reference (f32 index order, ties to the lower index,
    /// [`crate::sparse_sc::exp_sparse_sc_row`] then the rank-ordered weighted sum). `scale_buf`,
    /// when `Some`, is the temperature divisor read from that tensor's bound buffer at dispatch
    /// time instead of the baked `scale`, exactly like [`Op::Softmax::scale_buf`]. `k` must be
    /// in `1..=min(vocab, EXP_SPARSE_SC_K)`; [`check_exp_sparse_soft`](super::check_exp_sparse_soft)
    /// checks the geometry on the host.
    ExpSparseSoft {
        x: TensorId,
        /// Row-major f16 `[vocab, ne]` embedding Weight.
        table: TensorId,
        dst: TensorId,
        dst_dropped: Option<TensorId>,
        scale: f32,
        scale_buf: Option<TensorId>,
        rows: u32,
        vocab: u32,
        ne: u32,
        k: u32,
    },
    /// Gather + dequantize embedding rows: `dst[r, :] = table[ids[r], :] * scale` for `rows`
    /// rows of `ne` elements. `ids` is an I32 input holding token ids; `table` is the (quantized)
    /// `token_embd` Weight; `scale` bakes Gemma's sqrt(n_embd) embed scaling. Lets the host feed
    /// TOKEN IDS instead of dequantized f32 embedding rows — the model's input stream stays
    /// 4 bytes/token end to end.
    EmbedGather {
        ids: TensorId,
        table: TensorId,
        dst: TensorId,
        rows: u32,
        ne: u32,
        scale: f32,
    },
    /// Gather rows of an **I32 lookup table**: `dst[r, :] = table[ids[r], :]` for `rows` rows of
    /// `ne` integers, values copied verbatim. `ids` and `dst` are [`crate::DType::I32`] handles
    /// holding plain integers (the convention [`Op::EmbedGather`]'s `ids` uses); `table` is an I32
    /// Weight.
    ///
    /// This is `ggml_get_rows` on an integer tensor — llama.cpp preserves I32 there rather than
    /// dequantizing. Its one caller is DeepSeek V4's hash-routed MoE:
    /// `selected_experts = ggml_get_rows(layer.ffn_gate_tid2eid, inp_tokens)` produces the
    /// `[rows, n_expert_used]` selection [`Op::MoeFfn::expert_ids`] consumes, so `ids` is the
    /// graph's token-id Input and `ne` is `n_expert_used`.
    ///
    /// Deliberately NOT a mode of [`Op::EmbedGather`], which dequantizes a quantized row through the
    /// per-format block decoders into f32 and scales it: this op has no dtype ladder, no scale, and
    /// an integer destination. It also has no 32-element block structure to walk, which is what
    /// makes `EmbedGather` unusable here — an `n_expert_used`-wide row (6 or 8) is narrower than one
    /// sub-block.
    GatherI32 {
        ids: TensorId,
        table: TensorId,
        dst: TensorId,
        rows: u32,
        ne: u32,
    },
    /// Gather f32 rows by **i32 index**, a column window of each, into a grouped destination — the
    /// DeepSeek V4 compressor's source assembly (`ggml_get_rows` on the compressor state, then the
    /// views, `ggml_concat`s and `ggml_cont`s of `deepseek4.cpp`'s
    /// `build_hca_compressed_kv_from_state` and `build_overlap_compressed_kv_from_state`), laid out
    /// for [`Op::CompressPool`]. For `r` in `0..rows`:
    ///
    /// ```text
    /// i      = idx[idx_off + r]
    /// d      = (r / group) * dst_group_stride + dst_row_off + r % group
    /// dst[d*n .. d*n + n] = i < 0 ? fill : src[i*src_stride + src_col .. + n]
    /// ```
    ///
    /// Destination rows no `r` maps to are left as they are, so two gathers can fill one
    /// destination: `dst` is read as well as written.
    ///
    /// **How the compressors express it.** `D` is the compressor's head width (`n_embd_head`), `B`
    /// the committed block count, and `idx` the per-step i32 input holding the plan's
    /// `state_read_idxs` (`seam::dsv4_plan`). `src` is the `[persistent state | this step's rows]`
    /// source the reference concatenates, assembled by the emit, once for values and once for
    /// scores; each gather below runs once per pair with `fill` 0 for values and `-inf` for scores.
    ///
    /// * **HCA** (window `DSV4_HCA_RATIO`, `W` here): state rows are `D` wide and every block reads
    ///   its own `W` rows, so the destination is the index order itself:
    ///   `{ rows: W*B, idx_off: 0, src_stride: D, src_col: 0, n: D, group: 1,
    ///   dst_group_stride: 1, dst_row_off: 0 }`. No index is negative.
    /// * **CSA / LID overlap** (ratio `R`): state rows are `2*D` wide and `idx` holds every block's
    ///   `R` previous-window reads, then every block's `R` current-window reads. Two gathers into
    ///   one destination, each block's window holding its previous rows then its current ones:
    ///   - previous half `{ rows: R*B, idx_off: 0, src_stride: 2*D, src_col: 0, n: D, group: R,
    ///     dst_group_stride: 2*R, dst_row_off: 0 }`;
    ///   - current half `{ rows: R*B, idx_off: R*B, src_stride: 2*D, src_col: D, n: D, group: R,
    ///     dst_group_stride: 2*R, dst_row_off: R }`.
    ///
    ///   A read before the sequence start is the sentinel row (`dsv4_append_zero_row`: zero
    ///   values, `-inf` scores), which this op produces from `fill` for a NEGATIVE index. The
    ///   reference names that row by its position past the source (`state rows + tokens`), which
    ///   is out of range here; the plan's `gather_read_idxs` (`seam::dsv4_plan`) hands the emit
    ///   the reads with it already `-1`.
    ///
    /// Either way `dst` is `[B, window, D]` with `D` fastest, which is [`Op::CompressPool`]'s
    /// `values`/`scores` layout with `blocks: B` and `n_embd: D`.
    ///
    /// **The index contract.** A negative index is the fill. An index at or past the source's row
    /// count (`src` numel / `src_stride`) is an ERROR, never a second spelling of the sentinel:
    /// the CPU backend refuses it, and the GPU backends, which cannot see index values when
    /// recording, write `fill` for it instead of reading past the buffer (the `Op::GatherI32`
    /// rule). Geometry is checked on the host by [`check_gather_rows`](super::check_gather_rows).
    ///
    /// **`src` must be an op-produced or bound f32 tensor the executors load, not a KV cache
    /// operand**: the CPU executor reads a KV cache straight from its bound buffer and never
    /// mirrors it into its working store (`Graph::in_place_inputs`), so a gather reading one
    /// would find nothing there.
    GatherRows {
        /// Source rows `[n_src, src_stride]` f32.
        src: TensorId,
        /// Row indices, [`crate::DType::I32`]; at least `idx_off + rows` of them.
        idx: TensorId,
        /// Destination rows `n` wide, f32; read and written.
        dst: TensorId,
        /// Index entries gathered.
        rows: u32,
        /// First index entry read.
        idx_off: u32,
        /// Elements per source row.
        src_stride: u32,
        /// First source column copied.
        src_col: u32,
        /// Columns copied per row, and the destination's row width.
        n: u32,
        /// Consecutive index entries that land in one destination group.
        group: u32,
        /// Destination rows from one group's start to the next.
        dst_group_stride: u32,
        /// Destination row, within its group, of the group's first entry.
        dst_row_off: u32,
        /// Written for a negative index.
        fill: f32,
    },
    /// Copy `n` elements `src[src_off..] -> dst[dst_off..]` (extract last row, gather a slice).
    Copy {
        src: TensorId,
        src_off: u32,
        dst: TensorId,
        dst_off: u32,
        n: u32,
    },
    /// Batched strided copy: for `rows` rows, copy `n` elements
    /// `src[src_off + r*src_stride ..] -> dst[dst_off + r*dst_stride ..]`. Used to split a batched
    /// `[rows, cc]` interleaved buffer (e.g. conv output q|k|v) into packed `[rows, n]` slices in one
    /// op. `Copy` is the rows=1 special case.
    CopyStrided {
        src: TensorId,
        src_off: u32,
        src_stride: u32,
        dst: TensorId,
        dst_off: u32,
        dst_stride: u32,
        rows: u32,
        n: u32,
    },
    /// Mixture-of-experts FFN for a single token row (qwen3moe; diffusion-gemma's MoE branch — see
    /// `docs/models/diffusion-gemma.md`). The router (`Linear` of `router_x[ne] → n_expert`) is softmaxed,
    /// the top-`n_used` experts selected, their softmax weights renormalized, and each runs a gated
    /// FFN on `x` (`act(gate·x) * (up·x)`, then `down·`); the outputs are summed weighted by the
    /// renormalized weights × `scale` into `dst[ne]` (the residual contribution).
    /// `gate_exps`/`up_exps`/`down_exps` are the stacked per-expert weights — expert `e` is the `e`-th
    /// equal byte slice (gate/up are `[n_ff_exp, ne]`, down is `[ne, n_ff_exp]` row-major).
    MoeFfn {
        x: TensorId,
        /// The router's own input row — usually the SAME tensor as `x` (qwen3moe: the router reads
        /// whatever normed input feeds the experts). diffusion-gemma's router reads a DIFFERENTLY
        /// normalized/scaled row of the same residual (`rmsnorm_noscale(attn_out)/√ne ·
        /// ffn_gate_inp.scale`, pre-scaled by `1/sqrt(ne)` at load and passed as the `Op::RmsNorm` weight), so
        /// it's a separate handle rather than reusing `x`.
        router_x: TensorId,
        router: TensorId,
        gate_exps: TensorId,
        /// Ignored when `fused_gate_up` is set (the call site passes the same handle as
        /// `gate_exps` — never read).
        up_exps: TensorId,
        down_exps: TensorId,
        /// Router bias `[n_expert]`, added to the router's logits BEFORE `gating`, so it moves
        /// both the selection and the routing weights (llama.cpp's `ffn_gate_inp_b`). Unlike
        /// `exp_probs_b`, which biases the selection only. `None` = no bias. The CPU computes it
        /// and the other three biases below, Vulkan for resident experts (the gate and up
        /// biases with [`Activation::SwigluOai`]).
        router_b: Option<TensorId>,
        /// Per-expert bias `[n_expert, n_ff_exp]` added to each selected expert's gate
        /// projection, before the activation. `None` = no bias.
        gate_exps_b: Option<TensorId>,
        /// Per-expert bias `[n_expert, n_ff_exp]` added to each selected expert's up projection,
        /// before the activation. `None` = no bias.
        up_exps_b: Option<TensorId>,
        /// Per-expert bias `[n_expert, ne]` added to each selected expert's down projection,
        /// before the routing weight. `None` = no bias. Not combined with `down_scale`, whose
        /// order against it nothing defines.
        down_exps_b: Option<TensorId>,
        /// Per-expert scale on the selected expert's gate/up inputs (applied to the gate and up
        /// projection outputs before activation/clamping; `[n_expert]`, one f32 per expert).
        /// `None` = no input-side scale.
        in_scale: Option<TensorId>,
        /// Per-expert scale on the selected expert's DOWN-projection output BEFORE the weighted
        /// sum (diffusion-gemma `ffn_down_exps.scale[n_expert]`, one f32 per expert). `None` = no
        /// scale (qwen3moe).
        down_scale: Option<TensorId>,
        /// `gate_exps` holds gate AND up FUSED into one `[ne, 2*n_ff_exp, n_expert]` tensor (gate
        /// rows first, up rows second — the same "gate half, up half" per-expert-slice convention
        /// as `Op::GatedActFused`'s combined `gu` buffer). `up_exps` is unused when `true`
        /// (diffusion-gemma's `ffn_gate_up_exps`); `false` = separate `gate_exps`/`up_exps` tensors
        /// (qwen3moe).
        fused_gate_up: bool,
        dst: TensorId,
        ne: u32,
        n_expert: u32,
        n_used: u32,
        n_ff_exp: u32,
        scale: f32,
        act: Activation,
        /// Per-layer SwiGLU clamp for the ROUTED experts — `swiglu_clamp_exp[il]`, resolved
        /// through [`swiglu_clamp`] or [`swiglu_clamp_post`]. Identical arithmetic to
        /// [`Op::GatedAct::swiglu_clamp`], applied per selected expert between the gate/up GEMMs
        /// and the down GEMM.
        swiglu_clamp: Option<SwigluClamp>,
        /// Router gating (softmax over experts vs per-expert sigmoid). `Softmax` for
        /// qwen3moe/qwen35moe/diffusion-gemma; `Sigmoid` for llama4.
        gating: MoeGating,
        /// Renormalize the selected top-k expert weights to sum to 1 before scaling
        /// (`w[e] = probs[e] / Σprobs · scale`). `true` for softmax MoE (the reference
        /// `norm_w`); `false` for llama4 (top-1, weight = `sigmoid(logit) · scale`, no renorm).
        norm_w: bool,
        /// Apply the per-expert routing weight to the expert INPUT (before the gate/up projections
        /// and activation) rather than to the expert OUTPUT. `true` only for llama4 (its
        /// `weight_before_ffn`); the two differ through the SiLU nonlinearity. Folded into the
        /// gate/up activations on CPU (`silu(w·gate)·(w·up)`), exact since gate/up are linear.
        /// Vulkan likewise folds it into the Silu activation dispatch (`silu_mul*_weight_before`);
        /// a non-Silu `weight_before` falls back to the separate `moe_weight_scale` pre-pass.
        weight_before: bool,
        /// Expert-parallel (multi-GPU EP) band: `Some((base, n_local))` means the bound expert banks
        /// (`gate_exps`/`up_exps`/`down_exps`) hold ONLY this rank's contiguous expert shard
        /// `[base, base+n_local)` (of the global `n_expert`), so the op routes GLOBALLY (full
        /// `router`/`n_expert` top-k, replicated across ranks) but computes only its owned experts —
        /// the assignments to other ranks' experts are dropped (weight 0). The producing MoE output
        /// (`dst`) is then a PARTIAL that the EP backend all-reduces (sums) across ranks to the full
        /// weighted top-k output. `None` (the DEFAULT) = ordinary single-device MoE over all
        /// `n_expert` experts. Set only by
        /// `infr_vulkan::ExpertParallelBackend`'s per-rank graph lowering; every model builder and
        /// the CPU/Metal reference interpreters leave it `None` (EP is a Vulkan-only path).
        ep_band: Option<(u32, u32)>,
        /// DeepSeek V3+ / ERNIE 4.5 MoE: per-layer router bias `[n_expert]` added to the GATED
        /// probabilities (after `gating`: the full-row softmax, the sigmoid, …) for SELECTION only,
        /// as llama.cpp's `selection_probs = ggml_add(probs, exp_probs_b)`; the unbiased probs are
        /// still used for the per-expert routing weights. `None` = no bias. Must be `None` when
        /// [`Op::MoeFfn::expert_ids`] is set — there is no selection to bias.
        exp_probs_b: Option<TensorId>,
        /// DeepSeek V3+: group-limited routing — number of expert groups (0 = no grouping). Must be
        /// `0`/`1` when [`Op::MoeFfn::expert_ids`] is set (same reason as `exp_probs_b`).
        n_expert_groups: u32,
        /// DeepSeek V3+: number of groups selected per routing decision.
        n_expert_groups_used: u32,
        /// DeepSeek V4 **hash-routed MoE** (its first `hash_layer_count` layers): the selected
        /// expert ids `[rows, n_used]`, i32, ALREADY gathered by the caller — llama.cpp's
        /// `selected_experts = ggml_get_rows(layer.ffn_gate_tid2eid, inp_tokens)`, a
        /// `{n_expert_used, n_vocab}` lookup table indexed by TOKEN ID (`deepseek4.cpp`'s MoE
        /// block), handed to `build_moe_ffn` as its `selected_experts_in`. The tensor is an
        /// [`crate::DType::I32`] handle whose values are read as PLAIN INTEGERS — the convention
        /// [`Op::EmbedGather`]'s `ids` uses, not [`Op::Argmax`]'s bit-pattern-in-an-f32-slot
        /// carrier (that one exists for handles a backend declares f32).
        ///
        /// What supplying them changes, read off `build_moe_ffn` (`src/llama-graph.cpp`): **only
        /// the selection**. The router matmul still runs, the [`MoeGating`] function still turns
        /// its logits into `probs`, and the routing WEIGHTS are still
        /// `ggml_get_rows(probs, selected_experts)` — i.e. the router's own probability at each
        /// hash-chosen expert, then `norm_w` and `scale` exactly as on a top-k layer. They are NOT
        /// uniform. What is bypassed is `ggml_argsort_top_k` and everything feeding only it:
        /// `exp_probs_b` and the group masking build `selection_probs`, which nothing reads once
        /// `selected_experts_in` is non-null (llama.cpp passes `exp_probs_b = nullptr` on a hash
        /// layer for the same reason). Backends must SKIP that work rather than compute and
        /// overwrite it, and refuse `exp_probs_b`/`n_expert_groups > 1` alongside these ids.
        ///
        /// `None` = ordinary top-k routing, the path every other arch and every non-hash V4 layer
        /// takes.
        /// `false` = normal gated MoE (`gate_exps` + `up_exps` or fused `gate_exps`);
        /// `true` = ungated MoE (Nemotron-H MoE: `gate_exps` is ignored, only `up_exps` is
        /// projected and `act(up)` is fed directly to `down_exps` with no gate multiply).
        ungated: bool,
        /// Router input width when it differs from the expert width `ne` (Nemotron-H latent MoE,
        /// where `router_x` is `[rows, n_embd]` while `x`, `up_exps`, `down_exps`, and `dst` have
        /// width `moe_latent_size`). `0` means the router reads `ne`.
        router_ne: u32,
        expert_ids: Option<TensorId>,
    },
    /// The selection half of [`Op::MoeFfn`] on its own: the router's top-`n_used` experts for each
    /// row of `router_x`, written out and nothing run on them. `router_x`, `router`, `ne`,
    /// `n_expert`, `n_used`, `gating`, `exp_probs_b`, `n_expert_groups` and `n_expert_groups_used`
    /// mean what they mean there, and a backend must select exactly what its `Op::MoeFfn` would
    /// with the same operands and no [`Op::MoeFfn::expert_ids`]: the same router kernel, the same
    /// ranking, the same tie-break.
    ///
    /// Its one caller is the teacher-forced tolerance comparison
    /// (`infr_llama::SeamModel::forced_logits`), which runs each `Op::MoeFfn` on the reference's
    /// selection (through `expert_ids`) and needs the selection the backend under test would have
    /// made itself, to compare the two. No generation path emits it.
    MoeRoute {
        router_x: TensorId,
        router: TensorId,
        /// The selection bias, as [`Op::MoeFfn`]'s `exp_probs_b`.
        exp_probs_b: Option<TensorId>,
        /// The router logit bias, as [`Op::MoeFfn`]'s `router_b`.
        router_b: Option<TensorId>,
        /// `[rows, n_used]` selected expert ids, best first, each a u32 bit pattern in an f32
        /// slot ([`Op::Argmax`]'s carrier, so an `Output` handle reads back as the ids' bytes).
        dst_ids: TensorId,
        /// `[rows, n_expert]` f32: the score each expert was ranked by (the gated probability,
        /// plus the bias, with an expert group that lost set to negative infinity), which gives a
        /// selection its margin. A backend whose router kernel does not produce the scores
        /// refuses the op when this is set.
        dst_scores: Option<TensorId>,
        ne: u32,
        n_expert: u32,
        n_used: u32,
        gating: MoeGating,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
    },
    /// Depthwise causal 1-D conv over `channels` followed by optional per-channel `bias` and SiLU
    /// (qwen35 gated DeltaNet and Nemotron-H Mamba-2).
    /// Processes `rows` tokens sequentially, carrying the rolling history in `state` across rows and
    /// leaving it updated after the last row. `x`/`dst` are `[rows, channels]`; `weight` is the
    /// per-channel kernel `[channels, kernel]`; optional `bias` is `[channels]`; `state` is the
    /// rolling `[(kernel-1), channels]` history (oldest row first). Per token: `dst[ch] =
    /// silu(Σ_{j<kernel-1} state[j,ch]·w[ch,j] + x[ch]·w[ch,K-1] + bias[ch])`, then history shifts
    /// (drop oldest, append raw `x`). `rows=1` = one token.
    Conv1dSilu {
        x: TensorId,
        weight: TensorId,
        bias: Option<TensorId>,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        channels: u32,
        kernel: u32,
    },
    /// LFM's gated short convolution (`build_lfm_shortconv` in llama.cpp's `lfm-base.cpp`), over
    /// `rows` tokens in order. `bcx` is the `[rows, 3*channels]` in-projection output, each row read
    /// as three `channels`-wide blocks `B | C | X`. Per token: `bx = B ⊙ X`, then the depthwise
    /// causal conv `conv[ch] = Σ_{j<kernel-1} state[j,ch]·w[ch,j] + bx[ch]·w[ch,kernel-1]` with NO
    /// activation, then `dst = C ⊙ conv`; the history then shifts (drop oldest, append `bx`).
    /// `weight` is `[channels, kernel]` and `state` the rolling `[(kernel-1), channels]` history,
    /// oldest row first — the layouts [`Op::Conv1dSilu`] uses. `dst` is `[rows, channels]`.
    ShortConv {
        bcx: TensorId,
        weight: TensorId,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        channels: u32,
        kernel: u32,
    },
    /// Per-head sigmoid output gate (LFM3 attention): `dst[r, h*head_dim + i] =
    /// x[r, h*head_dim + i] * sigmoid(gate[r, h])`. `x`/`dst` are `[rows, n_head*head_dim]`, `gate`
    /// is `[rows, n_head]` — one raw logit per head per token. In place when `dst == x`.
    HeadGate {
        x: TensorId,
        gate: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
    },
    /// Gated-DeltaNet linear-attention recurrence step, one token. Per VALUE head:
    /// L2-normalize `q`,`k`; scale `q` by `1/√head_k`; `beta = sigmoid(b)`, `decay =
    /// exp(a_coef·softplus(a + dt_bias))`; update the persistent state `S[head_k, head_v]`: `S *=
    /// decay`, `delta = (v − Sᵀk)·beta`, `S += k⊗delta`; `dst = Sᵀq`. GQA head broadcast over
    /// `n_khead` query/key heads: when `grouped_heads` is `false` (qwen35/qwen4exp), value head
    /// `h` uses q/k head `h % n_khead` (tiled); when `grouped_heads` is `true` (qwen3next), value
    /// head `h` uses q/k head `h / (n_vhead / n_khead)` (contiguous groups). `q`/`k` are
    /// `[n_khead·head_k]`, `v`/`dst` are `[n_vhead·head_v]`, `b`/`a` are `[n_vhead]`,
    /// `a_coef`/`dt_bias` are weights `[n_vhead]`, `state` is `[n_vhead·head_k·head_v]` (mutated in
    /// place). Processes `rows` tokens sequentially, carrying `state` across rows (and leaving it
    /// updated after the last). `q`/`k` are `[rows, n_khead·head_k]`, `v`/`dst` are `[rows,
    /// n_vhead·head_v]`, `b`/`a` are `[rows, n_vhead]`. `rows=1` = one token.
    DeltaNet {
        q: TensorId,
        k: TensorId,
        v: TensorId,
        b: TensorId,
        a: TensorId,
        a_coef: TensorId,
        dt_bias: TensorId,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        n_vhead: u32,
        n_khead: u32,
        head_k: u32,
        head_v: u32,
        eps: f32,
        /// `false` = tiled (`h % n_khead`, qwen35/qwen4exp); `true` = grouped
        /// (`h / (n_vhead / n_khead)`, qwen3next).
        grouped_heads: bool,
        /// When >0, q/k/v are slices of a single source buffer with per-row stride.
        /// q at offset 0, k at n_khead*head_k, v at 2*n_khead*head_k within each row.
        /// Eliminates 3 CopyStrided dispatches per DeltaNet layer (qwen35).
        src_stride: u32,
    },
    /// Mamba-2 scalar-decay selective state-space scan (`build_mamba2_layer` /
    /// `ggml_compute_forward_ssm_scan_f32` with scalar per-head `A`), over `rows` tokens in
    /// order. Per token `t` and head `h` in `0..n_head` (group `g = h / (n_head / n_group)`):
    /// `dt_sp = softplus(dt[t, h] + dt_bias[h])`, `dA = exp(dt_sp * a[h])`, then for each lane
    /// `i1` in `0..head_dim` and state slot `i0` in `0..d_state`:
    /// `s = s * dA + b[t, g, i0] * (x[t, h, i1] * dt_sp)`, `sum += s * c[t, g, i0]`, and
    /// `dst[t, h, i1] = sum + x[t, h, i1] * d[h]`. `x` and `dst` are `[rows, n_head * head_dim]`,
    /// `b` and `c` are `[rows, n_group * d_state]`, `dt` is `[rows, n_head]`, `a`/`d`/`dt_bias`
    /// are `[n_head]` weights, and `state` is `[n_head * head_dim * d_state]` (mutated in
    /// place).
    Mamba2 {
        x: TensorId,
        b: TensorId,
        c: TensorId,
        dt: TensorId,
        a: TensorId,
        d: TensorId,
        dt_bias: TensorId,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        n_head: u32,
        head_dim: u32,
        d_state: u32,
        n_group: u32,
    },
    /// Kimi Delta Attention (KDA) linear-attention recurrence (`kimi-linear`, `kimi-k3`, `kimi-k31`,
    /// `glm5-next`). Per VALUE head: L2-normalize `q`, `k` with `eps`; `beta = sigmoid(b)`;
    /// per-key-dim log-decay `g[i] = a_coef * softplus(a[i] + dt_bias[i])` when
    /// `gate_lower_bound` is `None` (`kimi-linear`) or
    /// `lb * sigmoid((-a_coef) * (a[i] + dt_bias[i]))` when `Some(lb)` (`kimi-k3` / `glm5-next`);
    /// `decay[i] = exp(g[i])`; update the persistent state `S[head_k, head_v]` in place:
    /// `S[i, :] *= decay[i]`, `delta = (v - Sᵀk) * beta`, `S += k ⊗ delta`; `dst = (Sᵀq) / √head_k`.
    /// Processes `rows` tokens sequentially, carrying `state` across rows. `q`/`k` are `[rows,
    /// n_khead * head_k]`, `v`/`dst` are `[rows, n_vhead * head_v]`, `a` is `[rows, n_vhead *
    /// head_k]`, `b` is `[rows, n_vhead]`, `a_coef` is `[n_vhead]`, `dt_bias` is `[n_vhead *
    /// head_k]`, and `state` is `[n_vhead * head_k * head_v]`.
    Kda {
        q: TensorId,
        k: TensorId,
        v: TensorId,
        b: TensorId,
        a: TensorId,
        a_coef: TensorId,
        dt_bias: TensorId,
        state: TensorId,
        dst: TensorId,
        rows: u32,
        n_vhead: u32,
        n_khead: u32,
        head_k: u32,
        head_v: u32,
        eps: f32,
        /// `None` (`kimi-linear`): `a_coef * softplus(a + dt_bias)`;
        /// `Some(lb)` (`kimi-k3`/`kimi-k31`/`glm5-next`): `lb * sigmoid((-a_coef) * (a + dt_bias))`.
        gate_lower_bound: Option<f32>,
        /// When > 0, `q`/`k`/`v` are slices of one row-strided source buffer (`q` at 0, `k` at
        /// `n_khead * head_k`, `v` at `2 * n_khead * head_k`).
        src_stride: u32,
    },
    /// Shared-expert combine: `rows` rows of `n` elements. `moe` is the routed-MoE branch's
    /// output (`Op::MoeFfn`'s `dst`), `shexp` the shared expert's own dense SwiGLU FFN output (a
    /// plain `Linear`→`GatedAct`→`Linear` on the SAME input, run alongside the routed branch).
    /// With `gate = Some(g)`, `dst[r,c] = moe[r,c] + sigmoid(g[r]) * shexp[r,c]` (qwen35moe;
    /// `g` holds ONE raw pre-sigmoid logit per row, the output of a `Linear` with `out_f=1`
    /// against `ffn_gate_inp_shexp`, fusing the per-token sigmoid gate + broadcast multiply +
    /// residual add — the shared-expert twin of `GatedActFused`). With `gate = None`,
    /// `dst[r,c] = moe[r,c] + shexp[r,c]` (llama4's plain shared-expert sum).
    MoeSharedExpertAdd {
        moe: TensorId,
        shexp: TensorId,
        gate: Option<TensorId>,
        dst: TensorId,
        rows: u32,
        n: u32,
    },
    /// Cross-layer block-wise residual attention (`kimi-k3` / `kimi-k31`).
    ///
    /// For each token `t` in `0..rows`, attends over the `n_ckpt` cached block checkpoints in
    /// `bank` (`[n_ckpt, rows, n_embd]`) plus the current residual `cur` (`[rows, n_embd]`):
    ///
    /// ```text
    /// for s in 0..=n_ckpt:
    ///     v        = bank[s, t] if s < n_ckpt else cur[t]
    ///     inv_rms  = 1 / sqrt(mean_i(v[i]^2) + eps)
    ///     score[s] = sum_i((v[i] * inv_rms) * score_w[i])
    /// probs        = softmax(score)
    /// dst[t]       = sum_{s < n_ckpt} bank[s, t] * probs[s] + cur[t] * probs[n_ckpt]
    /// ```
    ///
    /// `dst` may alias `cur`. `score_w` is `[n_embd]`.
    AttnRes {
        bank: TensorId,
        cur: TensorId,
        score_w: TensorId,
        dst: TensorId,
        rows: u32,
        n_ckpt: u32,
        n_embd: u32,
        eps: f32,
    },
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Op {
    /// The op's variant name — used by backends for per-op profiling / error messages so the
    /// mapping lives in ONE place (was duplicated as `op_kind`/`op_name` in each backend).
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ActQuant { .. } => "ActQuant",
            Self::RmsNorm { .. } => "RmsNorm",
            Self::RmsNormAdd { .. } => "RmsNormAdd",
            Self::LayerNorm { .. } => "LayerNorm",
            Self::Softmax { .. } => "Softmax",
            Self::SoftmaxLinear { .. } => "SoftmaxLinear",
            Self::Linear { .. } => "Linear",
            Self::QkNorm { .. } => "QkNorm",
            Self::GatedRmsNorm { .. } => "GatedRmsNorm",
            Self::Rope { .. } => "Rope",
            Self::QkNormRope { .. } => "QkNormRope",
            Self::WriteKv { .. } => "WriteKv",
            Self::Attention { .. } => "Attention",
            Self::MsaIndexer { .. } => "MsaIndexer",
            Self::MsaAttention { .. } => "MsaAttention",
            Self::Mla { .. } => "Mla",
            Self::LightningIndexer { .. } => "LightningIndexer",
            Self::LightningIndexerCand { .. } => "LightningIndexerCand",
            Self::TopkMask { .. } => "TopkMask",
            Self::HyperConnectMix { .. } => "HyperConnectMix",
            Self::HyperConnectPre { .. } => "HyperConnectPre",
            Self::HyperConnectPost { .. } => "HyperConnectPost",
            Self::HyperConnectPreGated { .. } => "HyperConnectPreGated",
            Self::HyperConnectPostGated { .. } => "HyperConnectPostGated",
            Self::HyperConnectMixIndep { .. } => "HyperConnectMixIndep",
            Self::HyperConnectPostIndep { .. } => "HyperConnectPostIndep",
            Self::Silu { .. } => "Silu",
            Self::Gelu { .. } => "Gelu",
            Self::GeluErf { .. } => "GeluErf",
            Self::ReluSquared { .. } => "ReluSquared",
            Self::Xielu { .. } => "Xielu",
            Self::GaussianTopk { .. } => "GaussianTopk",
            Self::MatchMagnitude { .. } => "MatchMagnitude",
            Self::AltupPredict { .. } => "AltupPredict",
            Self::PleGate { .. } => "PleGate",
            Self::IndexPool { .. } => "IndexPool",
            Self::IndexPoolSelect { .. } => "IndexPoolSelect",
            Self::CompressPool { .. } => "CompressPool",
            Self::GatedAct { .. } => "GatedAct",
            Self::GatedActFused { .. } => "GatedActFused",
            Self::Add { .. } => "Add",
            Self::AddBias { .. } => "AddBias",
            Self::Scale { .. } => "Scale",
            Self::MulVec { .. } => "MulVec",
            Self::Hadamard { .. } => "Hadamard",
            Self::HadamardPerm { .. } => "HadamardPerm",
            Self::AttnTemp { .. } => "AttnTemp",
            Self::Ssmax { .. } => "Ssmax",
            Self::Softcap { .. } => "Softcap",
            Self::Argmax { .. } => "Argmax",
            Self::ArgmaxProb { .. } => "ArgmaxProb",
            Self::Penalties { .. } => "Penalties",
            Self::Sample { .. } => "Sample",
            Self::EbSample { .. } => "EbSample",
            Self::ExpSparseSoft { .. } => "ExpSparseSoft",
            Self::EmbedGather { .. } => "EmbedGather",
            Self::GatherI32 { .. } => "GatherI32",
            Self::GatherRows { .. } => "GatherRows",
            Self::Copy { .. } => "Copy",
            Self::CopyStrided { .. } => "CopyStrided",
            Self::MoeFfn { .. } => "MoeFfn",
            Self::MoeRoute { .. } => "MoeRoute",
            Self::Conv1dSilu { .. } => "Conv1dSilu",
            Self::ShortConv { .. } => "ShortConv",
            Self::HeadGate { .. } => "HeadGate",
            Self::DeltaNet { .. } => "DeltaNet",
            Self::Kda { .. } => "Kda",
            Self::Mamba2 { .. } => "Mamba2",
            Self::MoeSharedExpertAdd { .. } => "MoeSharedExpertAdd",
            Self::AttnRes { .. } => "AttnRes",
        }
    }

    /// Visit every tensor handle this op READS and every one it WRITES, in the same order as
    /// [`Self::io`], without allocating. Kept exhaustive (no `_` arm) so a new [`Op`] variant
    /// forces a decision here.
    pub fn visit_io(&self, mut on_read: impl FnMut(TensorId), mut on_write: impl FnMut(TensorId)) {
        match *self {
            Self::ActQuant { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::RmsNorm { x, weight, dst, .. } => {
                on_read(x);
                on_read(weight);
                on_write(dst);
            }
            Self::RmsNormAdd { x, weight, dst, .. } => {
                on_read(x);
                on_read(weight);
                on_read(dst);
                on_write(dst);
            }
            Self::LayerNorm {
                x,
                weight,
                bias,
                dst,
                ..
            } => {
                on_read(x);
                on_read(weight);
                on_read(bias);
                on_write(dst);
            }
            Self::Softmax {
                x, dst, scale_buf, ..
            } => {
                on_read(x);
                if let Some(t) = scale_buf {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::SoftmaxLinear {
                x,
                weight,
                max,
                z,
                dst,
                scale_buf,
                ..
            } => {
                on_read(x);
                on_read(weight);
                on_read(max);
                on_read(z);
                if let Some(t) = scale_buf {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::Linear { x, weight, dst, .. } => {
                on_read(x);
                on_read(weight);
                on_write(dst);
            }
            Self::QkNorm { x, weight, dst, .. } => {
                on_read(x);
                if let Some(t) = weight {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::GatedRmsNorm {
                x,
                weight,
                gate,
                dst,
                ..
            } => {
                on_read(x);
                on_read(weight);
                on_read(gate);
                on_write(dst);
            }
            Self::Rope {
                x,
                positions,
                dst,
                freq_factors,
                bias,
                ..
            } => {
                on_read(x);
                on_read(positions);
                if let Some(t) = freq_factors {
                    on_read(t);
                }
                if let Some(t) = bias {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::QkNormRope {
                x,
                weight,
                positions,
                dst,
                freq_factors,
                ..
            } => {
                on_read(x);
                on_read(weight);
                on_read(positions);
                if let Some(t) = freq_factors {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::WriteKv {
                src, cache, bias, ..
            } => {
                on_read(src);
                on_read(cache);
                if let Some(t) = bias {
                    on_read(t);
                }
                on_write(cache);
            }
            Self::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                sinks,
                key_bias,
                comp,
                ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_read(v_cache);
                if let Some(t) = sinks {
                    on_read(t);
                }
                if let Some(t) = key_bias {
                    on_read(t);
                }
                if let Some(c) = comp {
                    on_read(c.cache);
                    if let Some(t) = c.bias {
                        on_read(t);
                    }
                }
                on_write(dst);
            }
            Self::MsaIndexer {
                q, k_cache, dst, ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_write(dst);
            }
            Self::MsaAttention {
                q,
                k_cache,
                v_cache,
                block_idx,
                dst,
                ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_read(v_cache);
                on_read(block_idx);
                on_write(dst);
            }
            Self::Mla {
                q,
                k_cache,
                wk_b,
                wv_b,
                dst,
                freq_factors,
                key_bias,
                sinks,
                ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_read(wk_b);
                on_read(wv_b);
                if let Some(t) = freq_factors {
                    on_read(t);
                }
                if let Some(t) = key_bias {
                    on_read(t);
                }
                if let Some(t) = sinks {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::LightningIndexer {
                q,
                k_cache,
                weights,
                dst,
                ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_read(weights);
                on_write(dst);
            }
            Self::LightningIndexerCand {
                q,
                k_cache,
                weights,
                dst,
                cand_src,
                cand_dst,
                ..
            } => {
                on_read(q);
                on_read(k_cache);
                on_read(weights);
                if let Some(src) = cand_src {
                    on_read(src);
                }
                on_write(dst);
                if let Some(cdst) = cand_dst {
                    on_write(cdst);
                }
            }
            Self::TopkMask { idx, dst, .. } => {
                on_read(idx);
                on_write(dst);
            }
            Self::HyperConnectMix {
                mixes,
                scale,
                base,
                pre,
                gates,
                ..
            } => {
                on_read(mixes);
                on_read(scale);
                on_read(base);
                on_write(pre);
                if let Some(HyperGates { post, comb }) = gates {
                    on_write(post);
                    on_write(comb);
                }
            }
            Self::HyperConnectPre {
                x, weights, dst, ..
            } => {
                on_read(x);
                on_read(weights);
                on_write(dst);
            }
            Self::HyperConnectPost {
                x,
                residual,
                post,
                comb,
                dst,
                ..
            } => {
                on_read(x);
                on_read(residual);
                on_read(post);
                on_read(comb);
                on_write(dst);
            }
            Self::HyperConnectPreGated { x, gate, dst, .. } => {
                on_read(x);
                on_read(gate);
                on_write(dst);
            }
            Self::HyperConnectPostGated {
                x,
                residual,
                inject,
                dst,
                ..
            } => {
                on_read(x);
                on_read(residual);
                on_read(inject);
                on_write(dst);
            }
            Self::HyperConnectMixIndep {
                mixes,
                scale,
                base,
                pre,
                post,
                ..
            } => {
                on_read(mixes);
                on_read(scale);
                on_read(base);
                on_write(pre);
                on_write(post);
            }
            Self::HyperConnectPostIndep {
                x,
                residual,
                post,
                dst,
                ..
            } => {
                on_read(x);
                on_read(residual);
                on_read(post);
                on_write(dst);
            }
            Self::Silu { x, dst, .. }
            | Self::Gelu { x, dst, .. }
            | Self::GeluErf { x, dst, .. }
            | Self::ReluSquared { x, dst, .. }
            | Self::Xielu { x, dst, .. }
            | Self::GaussianTopk { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::MatchMagnitude { x, target, dst, .. } => {
                on_read(x);
                on_read(target);
                on_write(dst);
            }
            Self::AltupPredict { x, coefs, dst, .. } => {
                on_read(x);
                on_read(coefs);
                on_write(dst);
            }
            Self::PleGate {
                key,
                query,
                value,
                hc_scale,
                valid,
                dst,
                ..
            } => {
                on_read(key);
                on_read(query);
                on_read(value);
                if let Some(s) = hc_scale {
                    on_read(s);
                }
                if let Some(v) = valid {
                    on_read(v);
                }
                on_write(dst);
            }
            Self::IndexPool {
                k_cache,
                pool_idxs,
                ape,
                dst,
                ..
            } => {
                on_read(k_cache);
                on_read(pool_idxs);
                on_read(ape);
                on_write(dst);
            }
            Self::IndexPoolSelect {
                q,
                k_pooled,
                weights,
                pool_mask,
                pool_idxs,
                tail_idxs,
                dst,
                ..
            } => {
                on_read(q);
                on_read(k_pooled);
                on_read(weights);
                on_read(pool_mask);
                on_read(pool_idxs);
                if let Some(tail) = tail_idxs {
                    on_read(tail);
                }
                on_write(dst);
            }
            Self::CompressPool {
                values,
                scores,
                dst,
                ..
            } => {
                on_read(values);
                on_read(scores);
                on_write(dst);
            }
            Self::GatedAct { gate, up, dst, .. } => {
                on_read(gate);
                on_read(up);
                on_write(dst);
            }
            Self::GatedActFused { gu, dst, .. } => {
                on_read(gu);
                on_write(dst);
            }
            Self::Add { a, b, dst, .. } => {
                on_read(a);
                on_read(b);
                on_write(dst);
            }
            Self::AddBias { x, bias, dst, .. } => {
                on_read(x);
                on_read(bias);
                on_write(dst);
            }
            Self::Scale { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::MulVec { x, vec: v, dst, .. } => {
                on_read(x);
                on_read(v);
                on_write(dst);
            }
            Self::Hadamard { x, signs, dst, .. } | Self::HadamardPerm { x, signs, dst, .. } => {
                on_read(x);
                on_read(signs);
                on_write(dst);
            }
            Self::AttnTemp { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::Ssmax { x, s, b, dst, .. } => {
                on_read(x);
                on_read(s);
                on_read(b);
                on_write(dst);
            }
            Self::Softcap { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::Argmax { x, dst, .. } => {
                on_read(x);
                on_write(dst);
            }
            Self::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                ..
            } => {
                on_read(x);
                on_write(dst_id);
                on_write(dst_prob);
            }
            Self::Penalties { x, hist, state, .. } => {
                on_read(x);
                on_read(hist);
                on_read(state);
                on_write(x);
                on_write(state);
            }
            Self::Sample { x, u, dst, .. } => {
                on_read(x);
                on_read(u);
                on_write(dst);
            }
            Self::EbSample {
                x,
                draws,
                dst_argmax,
                dst_entropy,
                dst_sampled,
                dst_max,
                dst_z,
                ..
            } => {
                on_read(x);
                on_read(draws);
                on_write(dst_argmax);
                on_write(dst_entropy);
                on_write(dst_sampled);
                if let Some(t) = dst_max {
                    on_write(t);
                }
                if let Some(t) = dst_z {
                    on_write(t);
                }
            }
            Self::EmbedGather {
                ids, table, dst, ..
            } => {
                on_read(ids);
                on_read(table);
                on_write(dst);
            }
            Self::ExpSparseSoft {
                x,
                table,
                dst,
                dst_dropped,
                scale_buf,
                ..
            } => {
                on_read(x);
                on_read(table);
                if let Some(t) = scale_buf {
                    on_read(t);
                }
                on_write(dst);
                if let Some(t) = dst_dropped {
                    on_write(t);
                }
            }
            Self::GatherI32 {
                ids, table, dst, ..
            } => {
                on_read(ids);
                on_read(table);
                on_write(dst);
            }
            // `dst` is read too: rows no index maps to keep their value (two gathers share one).
            Self::GatherRows { src, idx, dst, .. } => {
                on_read(src);
                on_read(idx);
                on_read(dst);
                on_write(dst);
            }
            Self::Copy { src, dst, .. } => {
                on_read(src);
                on_write(dst);
            }
            Self::CopyStrided { src, dst, .. } => {
                on_read(src);
                on_write(dst);
            }
            Self::MoeFfn {
                x,
                router_x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                in_scale,
                down_scale,
                ungated,
                exp_probs_b,
                expert_ids,
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                dst,
                ..
            } => {
                on_read(x);
                on_read(router_x);
                on_read(router);
                if !ungated {
                    on_read(gate_exps);
                }
                on_read(up_exps);
                on_read(down_exps);
                if let Some(t) = in_scale {
                    on_read(t);
                }
                if let Some(t) = down_scale {
                    on_read(t);
                }
                if let Some(t) = exp_probs_b {
                    on_read(t);
                }
                if let Some(t) = expert_ids {
                    on_read(t);
                }
                for t in [router_b, gate_exps_b, up_exps_b, down_exps_b]
                    .into_iter()
                    .flatten()
                {
                    on_read(t);
                }
                on_write(dst);
            }
            Self::MoeRoute {
                router_x,
                router,
                exp_probs_b,
                router_b,
                dst_ids,
                dst_scores,
                ..
            } => {
                on_read(router_x);
                on_read(router);
                if let Some(t) = exp_probs_b {
                    on_read(t);
                }
                if let Some(t) = router_b {
                    on_read(t);
                }
                on_write(dst_ids);
                if let Some(t) = dst_scores {
                    on_write(t);
                }
            }
            Self::Conv1dSilu {
                x,
                weight,
                bias,
                state,
                dst,
                ..
            } => {
                on_read(x);
                on_read(weight);
                if let Some(t) = bias {
                    on_read(t);
                }
                on_read(state);
                on_write(state);
                on_write(dst);
            }
            Self::ShortConv {
                bcx,
                weight,
                state,
                dst,
                ..
            } => {
                on_read(bcx);
                on_read(weight);
                on_read(state);
                on_write(state);
                on_write(dst);
            }
            Self::HeadGate { x, gate, dst, .. } => {
                on_read(x);
                on_read(gate);
                on_write(dst);
            }
            Self::DeltaNet {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                ..
            } => {
                on_read(q);
                on_read(k);
                on_read(v);
                on_read(b);
                on_read(a);
                on_read(a_coef);
                on_read(dt_bias);
                on_read(state);
                on_write(state);
                on_write(dst);
            }
            Self::Mamba2 {
                x,
                b,
                c,
                dt,
                a,
                d,
                dt_bias,
                state,
                dst,
                ..
            } => {
                on_read(x);
                on_read(b);
                on_read(c);
                on_read(dt);
                on_read(a);
                on_read(d);
                on_read(dt_bias);
                on_read(state);
                on_write(state);
                on_write(dst);
            }
            Self::Kda {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                ..
            } => {
                on_read(q);
                on_read(k);
                on_read(v);
                on_read(b);
                on_read(a);
                on_read(a_coef);
                on_read(dt_bias);
                on_read(state);
                on_write(state);
                on_write(dst);
            }
            Self::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                ..
            } => {
                on_read(moe);
                on_read(shexp);
                if let Some(gate) = gate.as_ref() {
                    on_read(*gate);
                }
                on_write(dst);
            }
            Self::AttnRes {
                bank,
                cur,
                score_w,
                dst,
                ..
            } => {
                on_read(bank);
                on_read(cur);
                on_read(score_w);
                on_write(dst);
            }
        }
    }

    /// The tensor handles this op READS and the ones it WRITES, as `(reads, writes)`.
    ///
    /// Used by the multi-device pipeline executor (`infr-vulkan`'s `PipelineBackend`) to infer,
    /// from the DEVICE each bound operand lives on, which physical device an op runs on — and to
    /// detect the cross-device "cut" tensors (a handle written by an op on device A and read by
    /// an op on device B) that must be handed off at the layer-split boundary. An IN-PLACE update
    /// (`dst == x`, a `+=`, or a stateful `state`/`cache` write) appears in BOTH lists: it is read
    /// and written. Delegates to [`Self::visit_io`], the single source of truth.
    pub fn io(&self) -> (Vec<TensorId>, Vec<TensorId>) {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        self.visit_io(|t| reads.push(t), |t| writes.push(t));
        (reads, writes)
    }

    /// Rewrite every [`TensorId`] operand of this op in place, applying `remap_read` to pure-read
    /// fields first and `remap_write` to written fields (including read-modify-write fields such
    /// as `RmsNormAdd::dst`, `WriteKv::cache`, `GatherRows::dst`, `Penalties::{x,state}`, and
    /// recurrent `state` tensors). Kept exhaustive alongside [`Self::io`] so any new [`Op`]
    /// variant forces a decision here.
    pub fn remap_io(
        &mut self,
        remap_read: impl Fn(TensorId) -> TensorId,
        remap_write: impl Fn(TensorId) -> TensorId,
    ) {
        let r = |id: &mut TensorId| *id = remap_read(*id);
        let r_opt = |opt: &mut Option<TensorId>| {
            if let Some(id) = opt {
                *id = remap_read(*id);
            }
        };
        let w = |id: &mut TensorId| *id = remap_write(*id);
        let w_opt = |opt: &mut Option<TensorId>| {
            if let Some(id) = opt {
                *id = remap_write(*id);
            }
        };
        match self {
            Self::ActQuant { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::RmsNorm { x, weight, dst, .. } => {
                r(x);
                r(weight);
                w(dst);
            }
            Self::RmsNormAdd { x, weight, dst, .. } => {
                r(x);
                r(weight);
                w(dst);
            }
            Self::LayerNorm {
                x,
                weight,
                bias,
                dst,
                ..
            } => {
                r(x);
                r(weight);
                r(bias);
                w(dst);
            }
            Self::Softmax {
                x, dst, scale_buf, ..
            } => {
                r(x);
                r_opt(scale_buf);
                w(dst);
            }
            Self::SoftmaxLinear {
                x,
                weight,
                max,
                z,
                dst,
                scale_buf,
                ..
            } => {
                r(x);
                r(weight);
                r(max);
                r(z);
                r_opt(scale_buf);
                w(dst);
            }
            Self::Linear { x, weight, dst, .. } => {
                r(x);
                r(weight);
                w(dst);
            }
            Self::QkNorm { x, weight, dst, .. } => {
                r(x);
                r_opt(weight);
                w(dst);
            }
            Self::GatedRmsNorm {
                x,
                weight,
                gate,
                dst,
                ..
            } => {
                r(x);
                r(weight);
                r(gate);
                w(dst);
            }
            Self::Rope {
                x,
                positions,
                dst,
                freq_factors,
                bias,
                ..
            } => {
                r(x);
                r(positions);
                r_opt(freq_factors);
                r_opt(bias);
                w(dst);
            }
            Self::QkNormRope {
                x,
                weight,
                positions,
                dst,
                freq_factors,
                ..
            } => {
                r(x);
                r(weight);
                r(positions);
                r_opt(freq_factors);
                w(dst);
            }
            Self::WriteKv {
                src, cache, bias, ..
            } => {
                r(src);
                r_opt(bias);
                w(cache);
            }
            Self::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                sinks,
                key_bias,
                comp,
                ..
            } => {
                r(q);
                r(k_cache);
                r(v_cache);
                r_opt(sinks);
                r_opt(key_bias);
                if let Some(c) = comp {
                    r(&mut c.cache);
                    r_opt(&mut c.bias);
                }
                w(dst);
            }
            Self::MsaIndexer {
                q, k_cache, dst, ..
            } => {
                r(q);
                r(k_cache);
                w(dst);
            }
            Self::MsaAttention {
                q,
                k_cache,
                v_cache,
                block_idx,
                dst,
                ..
            } => {
                r(q);
                r(k_cache);
                r(v_cache);
                r(block_idx);
                w(dst);
            }
            Self::Mla {
                q,
                k_cache,
                wk_b,
                wv_b,
                dst,
                freq_factors,
                key_bias,
                sinks,
                ..
            } => {
                r(q);
                r(k_cache);
                r(wk_b);
                r(wv_b);
                r_opt(freq_factors);
                r_opt(key_bias);
                r_opt(sinks);
                w(dst);
            }
            Self::LightningIndexer {
                q,
                k_cache,
                weights,
                dst,
                ..
            } => {
                r(q);
                r(k_cache);
                r(weights);
                w(dst);
            }
            Self::LightningIndexerCand {
                q,
                k_cache,
                weights,
                dst,
                cand_src,
                cand_dst,
                ..
            } => {
                r(q);
                r(k_cache);
                r(weights);
                if let Some(src) = cand_src {
                    r(src);
                }
                w(dst);
                if let Some(cdst) = cand_dst {
                    w(cdst);
                }
            }
            Self::TopkMask { idx, dst, .. } => {
                r(idx);
                w(dst);
            }
            Self::HyperConnectMix {
                mixes,
                scale,
                base,
                pre,
                gates,
                ..
            } => {
                r(mixes);
                r(scale);
                r(base);
                w(pre);
                if let Some(HyperGates { post, comb }) = gates {
                    w(post);
                    w(comb);
                }
            }
            Self::HyperConnectPre {
                x, weights, dst, ..
            } => {
                r(x);
                r(weights);
                w(dst);
            }
            Self::HyperConnectPost {
                x,
                residual,
                post,
                comb,
                dst,
                ..
            } => {
                r(x);
                r(residual);
                r(post);
                r(comb);
                w(dst);
            }
            Self::HyperConnectPreGated { x, gate, dst, .. } => {
                r(x);
                r(gate);
                w(dst);
            }
            Self::HyperConnectPostGated {
                x,
                residual,
                inject,
                dst,
                ..
            } => {
                r(x);
                r(residual);
                r(inject);
                w(dst);
            }
            Self::HyperConnectMixIndep {
                mixes,
                scale,
                base,
                pre,
                post,
                ..
            } => {
                r(mixes);
                r(scale);
                r(base);
                w(pre);
                w(post);
            }
            Self::HyperConnectPostIndep {
                x,
                residual,
                post,
                dst,
                ..
            } => {
                r(x);
                r(residual);
                r(post);
                w(dst);
            }
            Self::Silu { x, dst, .. }
            | Self::Gelu { x, dst, .. }
            | Self::GeluErf { x, dst, .. }
            | Self::ReluSquared { x, dst, .. }
            | Self::Xielu { x, dst, .. }
            | Self::GaussianTopk { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::MatchMagnitude { x, target, dst, .. } => {
                r(x);
                r(target);
                w(dst);
            }
            Self::AltupPredict { x, coefs, dst, .. } => {
                r(x);
                r(coefs);
                w(dst);
            }
            Self::PleGate {
                key,
                query,
                value,
                hc_scale,
                valid,
                dst,
                ..
            } => {
                r(key);
                r(query);
                r(value);
                r_opt(hc_scale);
                r_opt(valid);
                w(dst);
            }
            Self::IndexPool {
                k_cache,
                pool_idxs,
                ape,
                dst,
                ..
            } => {
                r(k_cache);
                r(pool_idxs);
                r(ape);
                w(dst);
            }
            Self::IndexPoolSelect {
                q,
                k_pooled,
                weights,
                pool_mask,
                pool_idxs,
                tail_idxs,
                dst,
                ..
            } => {
                r(q);
                r(k_pooled);
                r(weights);
                r(pool_mask);
                r(pool_idxs);
                r_opt(tail_idxs);
                w(dst);
            }
            Self::CompressPool {
                values,
                scores,
                dst,
                ..
            } => {
                r(values);
                r(scores);
                w(dst);
            }
            Self::GatedAct { gate, up, dst, .. } => {
                r(gate);
                r(up);
                w(dst);
            }
            Self::GatedActFused { gu, dst, .. } => {
                r(gu);
                w(dst);
            }
            Self::Add { a, b, dst, .. } => {
                r(a);
                r(b);
                w(dst);
            }
            Self::AddBias { x, bias, dst, .. } => {
                r(x);
                r(bias);
                w(dst);
            }
            Self::Scale { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::MulVec { x, vec: v, dst, .. } => {
                r(x);
                r(v);
                w(dst);
            }
            Self::Hadamard { x, signs, dst, .. } | Self::HadamardPerm { x, signs, dst, .. } => {
                r(x);
                r(signs);
                w(dst);
            }
            Self::AttnTemp { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::Ssmax { x, s, b, dst, .. } => {
                r(x);
                r(s);
                r(b);
                w(dst);
            }
            Self::Softcap { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::Argmax { x, dst, .. } => {
                r(x);
                w(dst);
            }
            Self::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                ..
            } => {
                r(x);
                w(dst_id);
                w(dst_prob);
            }
            Self::Penalties { x, hist, state, .. } => {
                r(hist);
                w(x);
                w(state);
            }
            Self::Sample { x, u, dst, .. } => {
                r(x);
                r(u);
                w(dst);
            }
            Self::EbSample {
                x,
                draws,
                dst_argmax,
                dst_entropy,
                dst_sampled,
                dst_max,
                dst_z,
                ..
            } => {
                r(x);
                r(draws);
                w(dst_argmax);
                w(dst_entropy);
                w(dst_sampled);
                w_opt(dst_max);
                w_opt(dst_z);
            }
            Self::EmbedGather {
                ids, table, dst, ..
            } => {
                r(ids);
                r(table);
                w(dst);
            }
            Self::ExpSparseSoft {
                x,
                table,
                dst,
                dst_dropped,
                scale_buf,
                ..
            } => {
                r(x);
                r(table);
                r_opt(scale_buf);
                w(dst);
                w_opt(dst_dropped);
            }
            Self::GatherI32 {
                ids, table, dst, ..
            } => {
                r(ids);
                r(table);
                w(dst);
            }
            Self::GatherRows { src, idx, dst, .. } => {
                r(src);
                r(idx);
                w(dst);
            }
            Self::Copy { src, dst, .. } => {
                r(src);
                w(dst);
            }
            Self::CopyStrided { src, dst, .. } => {
                r(src);
                w(dst);
            }
            Self::MoeFfn {
                x,
                router_x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                in_scale,
                down_scale,
                exp_probs_b,
                expert_ids,
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                dst,
                ..
            } => {
                r(x);
                r(router_x);
                r(router);
                r(gate_exps);
                r(up_exps);
                r(down_exps);
                r_opt(in_scale);
                r_opt(down_scale);
                r_opt(exp_probs_b);
                r_opt(expert_ids);
                r_opt(router_b);
                r_opt(gate_exps_b);
                r_opt(up_exps_b);
                r_opt(down_exps_b);
                w(dst);
            }
            Self::MoeRoute {
                router_x,
                router,
                exp_probs_b,
                router_b,
                dst_ids,
                dst_scores,
                ..
            } => {
                r(router_x);
                r(router);
                r_opt(exp_probs_b);
                r_opt(router_b);
                w(dst_ids);
                w_opt(dst_scores);
            }
            Self::Conv1dSilu {
                x,
                weight,
                bias,
                state,
                dst,
                ..
            } => {
                r(x);
                r(weight);
                r_opt(bias);
                w(state);
                w(dst);
            }
            Self::ShortConv {
                bcx,
                weight,
                state,
                dst,
                ..
            } => {
                r(bcx);
                r(weight);
                w(state);
                w(dst);
            }
            Self::HeadGate { x, gate, dst, .. } => {
                r(x);
                r(gate);
                w(dst);
            }
            Self::DeltaNet {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                ..
            } => {
                r(q);
                r(k);
                r(v);
                r(b);
                r(a);
                r(a_coef);
                r(dt_bias);
                w(state);
                w(dst);
            }
            Self::Mamba2 {
                x,
                b,
                c,
                dt,
                a,
                d,
                dt_bias,
                state,
                dst,
                ..
            } => {
                r(x);
                r(b);
                r(c);
                r(dt);
                r(a);
                r(d);
                r(dt_bias);
                w(state);
                w(dst);
            }
            Self::Kda {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                ..
            } => {
                r(q);
                r(k);
                r(v);
                r(b);
                r(a);
                r(a_coef);
                r(dt_bias);
                w(state);
                w(dst);
            }
            Self::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                ..
            } => {
                r(moe);
                r(shexp);
                r_opt(gate);
                w(dst);
            }
            Self::AttnRes {
                bank,
                cur,
                score_w,
                dst,
                ..
            } => {
                r(bank);
                r(cur);
                r(score_w);
                w(dst);
            }
        }
    }
}

/// The unnormalized Walsh-Hadamard butterfly of one power-of-two block, in place, in the stage
/// and pair order [`Op::Hadamard`] fixes for every backend: the host form of `H±`, shared by the
/// CPU backend and the host EXL3 dequant.
///
/// # Panics
///
/// If the length of `b` is not a power of two: the butterfly would skip a ragged tail and return
/// a wrong transform rather than an error.
pub fn hadamard_block(b: &mut [f32]) {
    assert!(
        b.len().is_power_of_two(),
        "hadamard_block: length {} is not a power of two",
        b.len()
    );
    let mut len = 1;
    while len < b.len() {
        for pair in b.chunks_exact_mut(2 * len) {
            let (lo, hi) = pair.split_at_mut(len);
            for (a, c) in lo.iter_mut().zip(hi) {
                (*a, *c) = (*a + *c, *a - *c);
            }
        }
        len *= 2;
    }
}

/// How many keys of a compressed segment the query at absolute position `abs` sees: blocks
/// `j < (abs + 1) / ratio` (integer floor, see [`CompSegment`]), never more than the `len`
/// committed. `ratio` must be non-zero, which [`check_attention`](super::check_attention) enforces.
pub fn comp_visible(abs: u32, ratio: u32, len: u32) -> u32 {
    ((abs + 1) / ratio).min(len)
}
