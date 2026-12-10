//! Backend-agnostic compute IR.
//!
//! The model layer builds a [`Graph`] — an explicit, ordered list of semantic [`Op`]s over
//! typed [`TensorId`] handles — and a [`crate::backend::Backend`] compiles + executes it
//! however it likes (Vulkan SPIR-V, CPU loops, Metal MSL). See docs/architecture.md
//! "The backend seam".
//!
//! ## Why an op-list, not a pure DAG
//!
//! The real transformer forward is imperative: it reuses scratch buffers, RoPEs in place, and
//! writes K/V into a persistent cache at a running offset. A pure SSA DAG can't express those
//! aliasing/stateful writes cleanly, so [`Graph`] is an **ordered list** of ops, each naming the
//! tensor handles it reads and the handle it writes (`dst`). Two ops may legally write the same
//! handle (in-place / scratch reuse) — order is significant, exactly like a command buffer.
//!
//! ## Composite ops
//!
//! Ops are *composite/semantic* (e.g. [`Op::Attention`], [`Op::QkNorm`]) rather than scalar
//! primitives, so a GPU backend can map each one straight to a hand-fused kernel (no perf loss)
//! while a CPU backend runs a plain loop. A future backend may either implement the composites
//! directly or add a lowering pass that decomposes them into primitives.

use crate::tensor::{DType, TensorDesc, TensorId};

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
}

/// Activation used by the gated FFN (`act(gate) * up`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// SwiGLU: `silu(gate) * up` (Llama / Qwen).
    Silu,
    /// GeGLU: `gelu_tanh(gate) * up` (Gemma).
    Gelu,
    /// `sigmoid(gate) * up` (qwen35 output gate / silu-gated-RMSNorm uses Silu instead).
    Sigmoid,
}

/// Largest per-layer SwiGLU clamp limit that still means "this layer does NOT clamp". llama.cpp
/// gates both of its clamp sites on `limit > 1e-6` (`llm_graph_context::build_ffn` and
/// `build_moe_ffn`, `LLM_FFN_SILU` arms), so a per-layer entry at or below this is the DISABLED
/// state — not a request to squash the whole FFN into `[-limit, +limit]`, which is what a literal
/// `clamp(x, -0.0, 0.0)` on a layer whose configured limit is `0.0` would do.
pub const SWIGLU_CLAMP_MIN: f32 = 1e-6;

/// Resolve a per-layer clamp limit (DeepSeek V4's `swiglu_clamp_exp[il]` / `swiglu_clamp_shexp[il]`)
/// into the `swiglu_clamp` field [`Op::GatedAct`], [`Op::GatedActFused`] and [`Op::MoeFfn`] carry.
///
/// This is the ONE place llama.cpp's `limit > 1e-6` gate lives: a caller hands over the raw
/// per-layer array entry and gets `None` for the layers that do not clamp, so no backend has to
/// re-derive the threshold and no caller can pass `Some(0.0)` by reading the array directly.
pub fn swiglu_clamp(limit: f32) -> Option<f32> {
    (limit > SWIGLU_CLAMP_MIN).then_some(limit)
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
/// (`maxComputeSharedMemorySize`). [`check_hadamard`] refuses a wider block on the host.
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

/// How a tensor handle is provisioned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorKind {
    /// Per-step input bound at execute time via [`crate::backend::Bindings`] (e.g. the embedded hidden state,
    /// position ids, the KV cache). The backend does NOT allocate these.
    Input,
    /// Model weight bound from the loader via [`crate::backend::Bindings`]. Read-only.
    Weight,
    /// Backend-allocated scratch / activation, lives for the duration of one execute.
    Internal,
    /// An [`Internal`](TensorKind::Internal) tensor whose final value is read back by the caller
    /// (collected into `Bindings::outputs` after execute).
    Output,
}

/// Declaration of a tensor handle: its shape/dtype and how it's provisioned.
#[derive(Clone, Debug)]
pub struct TensorDecl {
    pub desc: TensorDesc,
    pub kind: TensorKind,
    /// Optional debug label (op/tensor name) for profiling + error messages.
    pub label: Option<String>,
}

/// Semantic ops. Each names the handles it reads plus the `dst` it writes. Grow as models need.
///
/// Dimensions that aren't derivable from the operand descs are carried inline (e.g. `n_head`,
/// `head_dim`) so a backend can execute an op without re-deriving layout from shapes.
#[derive(Clone, Debug)]
pub enum Op {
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
    /// `dst += rmsnorm(x) * weight`: normalize `x` per row, then add to `dst` in-place.
    /// Eliminates the separate RmsNorm + Add dispatch pair (E2B per-layer projection tail).
    RmsNormAdd {
        x: TensorId,
        weight: TensorId,
        dst: TensorId,
        rows: u32,
        dim: u32,
        eps: f32,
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
        /// Perf (DiffusionGemma denoise, Vulkan — see `crates/infr-llama/src/seam/runner.rs`'s
        /// denoise call site): when `Some`, the backend reads ONE f32 from this tensor's bound
        /// buffer at dispatch time and uses THAT as the scale instead of the compile-time `scale`
        /// field above (which is then ignored). Lets a cached/replayed plan vary the softmax
        /// temperature every call — a tiny per-step 4-byte upload — instead of re-baking `scale`
        /// into the plan (which would force a rebuild) or pre-multiplying the whole row host-side.
        /// `None` (every other call site) keeps the exact prior behavior: `scale` is a plain
        /// compile-time constant, unmodified.
        scale_buf: Option<TensorId>,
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
    },
    /// Append `src` (`rows × row_stride`) into the persistent KV `cache` starting at row `pos`,
    /// casting to the cache dtype (typically f16). Stateful write — order matters.
    WriteKv {
        src: TensorId,
        cache: TensorId,
        rows: u32,
        row_stride: u32,
        pos: u32,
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
        /// attention call sites); nothing else in this codebase has sinks.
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
        /// `None` for every arch in this codebase today, and on that path each backend runs the code
        /// it ran before this field existed — no current model's numerics can move.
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
        /// `None` for every arch in this codebase today, and on that path each backend runs the code
        /// it ran before this field existed — no current model's numerics can move.
        key_bias: Option<TensorId>,
        /// Optional compressed key segment (DeepSeek V4's CSA/HCA tiers, see [`CompSegment`]),
        /// attended after the raw keys in ONE softmax: the score max, the denominator and the
        /// output each run over the visible raw keys, then the visible compressed keys, then the
        /// sink when `sinks` is set. The raw keys keep `mask` exactly as without it.
        ///
        /// Requires `key_bias: None` (the compressed segment carries its own bias, and V4 has no
        /// raw-side one) and a causal or sliding-window `mask`; [`check_attention`] is the
        /// host check every backend runs. CPU and Vulkan serve it; Metal refuses it.
        ///
        /// `None` leaves every backend on the code it ran before this field existed.
        comp: Option<CompSegment>,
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
        /// and on that path every backend takes the same code it did before this field existed, so
        /// V2-Lite's numerics cannot move.
        key_bias: Option<TensorId>,
    },
    /// Expand `Op::LightningIndexer`'s `[rows, top_k]` i32 key indices into the additive
    /// `[rows, kv_len]` f32 score mask `Op::Mla::key_bias` (V3.2) and [`CompSegment::bias`] (V4,
    /// with `kv_len` the segment's `len`) consume: `0.0` at every selected key,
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
        /// Selected key indices `[rows, top_k]`, i32 — `Op::LightningIndexer`'s `dst`.
        idx: TensorId,
        /// Additive mask `[rows, kv_len]`, f32.
        dst: TensorId,
        rows: u32,
        kv_len: u32,
        top_k: u32,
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
        /// DeepSeek V4's per-layer SwiGLU clamp — `swiglu_clamp_shexp[il]` on this (dense /
        /// shared-expert) path, resolved through [`swiglu_clamp`] so `None` is the disabled state.
        ///
        /// `Some(limit)` replaces `act(gate) * up` with
        /// **`act(min(gate, limit)) * clamp(up, -limit, limit)`**: `up` is clamped SYMMETRICALLY,
        /// the gate ONE-SIDED (upper bound only, `ggml_clamp(gate, -INFINITY, limit)`), and the
        /// gate clamp happens **BEFORE** the activation. Every other arch llama.cpp clamps
        /// (gpt-oss) clamps the gate AFTER its SiLU; V4 is the exception, and `deepseek4.cpp` is
        /// the only reason this field exists, so the post-activation order is not representable
        /// here — the moment an arch needing it lands, that is when the mode flag earns its place.
        /// Read off `llm_graph_context::build_ffn`'s `LLM_FFN_SILU` arm
        /// (`arch == LLM_ARCH_DEEPSEEK4` branch) in llama.cpp's `src/llama-graph.cpp`.
        ///
        /// The orders are NOT interchangeable: SiLU is non-monotone below zero and is not the
        /// identity, so a gate above the limit and a gate below zero both move. Only
        /// [`Activation::Silu`] and [`Activation::Gelu`] carry it (the two the reference's gated
        /// arms use); a clamped [`Activation::Sigmoid`] has no caller and every backend refuses it.
        /// `None` for every existing arch, so no current model's numerics move.
        swiglu_clamp: Option<f32>,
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
        swiglu_clamp: Option<f32>,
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
    /// backend. `dst` may be `x`. Geometry is checked on the host by [`check_hadamard`].
    Hadamard {
        x: TensorId,
        signs: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
        block: u32,
        inverse: bool,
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
    /// single-workgroup scan measured SLOWER than the download it replaced). Backends without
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
    /// `dst_prob[0] = softmax(x[0..n])[dst_id[0]] = 1 / sum_j exp(x[j] - x[dst_id[0]])`. Replaces
    /// the MTP self-chaining draft loop's per-step full `[vocab]` logits download + host
    /// `argmax`/`exp`-sum scan with an 8-byte readback — the host scan (not the download bytes)
    /// was the measured dominant cost (~650-700us/step on a 151936-vocab head, vs ~25-50us for the
    /// download itself). Single row only (the draft loop self-chains one token at a time; unlike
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
    /// Device-side stochastic sampling: `dst[0] = sample(x[0..n])` (u32 id bit-pattern in the f32
    /// slot) via temperature + top-k + top-p, inverse-CDF'd with the uniform draw read from the
    /// 1-float `u` Input — the host draws u (4 bytes/token) and reads back only the id, the
    /// `[vocab]` logits never leave the device. Same order of operations as the host sampler
    /// (top-k select desc, ties to the lower index → softmax(temp) → nucleus cutoff → CDF walk), so
    /// a sampled request draws from the same distribution; a backend's `exp` is not the host's
    /// `math::exp`, so a `u` near a CDF boundary may pick a neighbouring token and a seed need not
    /// reproduce the host's tokens. `top_k` must be `2..=64` (backend kernel bound); the runner
    /// gates.
    Sample {
        x: TensorId,
        u: TensorId,
        dst: TensorId,
        n: u32,
        top_k: u32,
        temp: f32,
        top_p: f32,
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
    /// rule). Geometry is checked on the host by [`check_gather_rows`].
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
        /// ffn_gate_inp.scale`, built with `Op::RmsNorm` + `Op::Scale` + `Op::MulVec` upstream), so
        /// it's a separate handle rather than reusing `x`.
        router_x: TensorId,
        router: TensorId,
        gate_exps: TensorId,
        /// Ignored when `fused_gate_up` is set (the call site passes the same handle as
        /// `gate_exps` — never read).
        up_exps: TensorId,
        down_exps: TensorId,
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
        /// DeepSeek V4's per-layer SwiGLU clamp for the ROUTED experts — `swiglu_clamp_exp[il]`,
        /// resolved through [`swiglu_clamp`]. Identical arithmetic to
        /// [`Op::GatedAct::swiglu_clamp`] (see there for the pre-activation / one-sided-gate
        /// details), applied per selected expert to that expert's own gate/up projections, i.e.
        /// between the gate/up GEMMs and the down GEMM. llama.cpp reads it from a different
        /// hparam array than the shared expert's, so the two clamps can differ within a layer.
        swiglu_clamp: Option<f32>,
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
        weight_before: bool,
        /// Expert-parallel (multi-GPU EP) band: `Some((base, n_local))` means the bound expert banks
        /// (`gate_exps`/`up_exps`/`down_exps`) hold ONLY this rank's contiguous expert shard
        /// `[base, base+n_local)` (of the global `n_expert`), so the op routes GLOBALLY (full
        /// `router`/`n_expert` top-k, replicated across ranks) but computes only its owned experts —
        /// the assignments to other ranks' experts are dropped (weight 0). The producing MoE output
        /// (`dst`) is then a PARTIAL that the EP backend all-reduces (sums) across ranks to the full
        /// weighted top-k output. `None` (the DEFAULT) = ordinary single-device MoE over all
        /// `n_expert` experts, byte-identical to before this field existed. Set only by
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
        /// takes, byte-identical to before this field existed.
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
    /// Depthwise causal 1-D conv over `channels` followed by SiLU (qwen35 gated DeltaNet).
    /// Processes `rows` tokens sequentially, carrying the rolling history in `state` across rows and
    /// leaving it updated after the last row. `x`/`dst` are `[rows, channels]`; `weight` is the
    /// per-channel kernel `[channels, kernel]`; `state` is the rolling `[(kernel-1), channels]`
    /// history (oldest row first). Per token: `dst[ch] = silu(Σ_{j<kernel-1} state[j,ch]·w[ch,j] +
    /// x[ch]·w[ch,K-1])`, then history shifts (drop oldest, append raw `x`). `rows=1` = one token.
    Conv1dSilu {
        x: TensorId,
        weight: TensorId,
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
    /// Gated-DeltaNet linear-attention recurrence step (qwen35), one token. Per VALUE head:
    /// L2-normalize `q`,`k`; scale `q` by `1/√head_k`; `beta = sigmoid(b)`, `decay =
    /// exp(a_coef·softplus(a + dt_bias))`; update the persistent state `S[head_k, head_v]`: `S *=
    /// decay`, `delta = (v − Sᵀk)·beta`, `S += k⊗delta`; `dst = Sᵀq`. GQA linear attention: `n_vhead`
    /// value heads share `n_khead` query/key heads in contiguous groups of `n_vhead/n_khead` — value
    /// head `h` uses q/k head `h/(n_vhead/n_khead)`. `q`/`k` are `[n_khead·head_k]`, `v`/`dst` are
    /// `[n_vhead·head_v]`, `b`/`a` are `[n_vhead]`, `a_coef`/`dt_bias` are weights `[n_vhead]`,
    /// `state` is `[n_vhead·head_k·head_v]` (mutated in place). Processes `rows` tokens sequentially,
    /// carrying `state` across rows (and leaving it updated after the last). `q`/`k` are
    /// `[rows, n_khead·head_k]`, `v`/`dst` are `[rows, n_vhead·head_v]`, `b`/`a` are `[rows, n_vhead]`.
    /// `rows=1` = one token.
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
        /// When >0, q/k/v are slices of a single source buffer with per-row stride.
        /// q at offset 0, k at n_khead*head_k, v at 2*n_khead*head_k within each row.
        /// Eliminates 3 CopyStrided dispatches per DeltaNet layer (qwen35).
        src_stride: u32,
    },
    /// qwen35moe Qwen2-MoE-style shared-expert combine: `dst[r,c] = moe[r,c] + sigmoid(gate[r]) *
    /// shexp[r,c]` for `rows` rows of `n` elements. `moe` is the routed-MoE branch's output
    /// (`Op::MoeFfn`'s `dst`); `shexp` is the shared expert's own dense SwiGLU FFN output (a
    /// plain `Linear`→`GatedAct`→`Linear` on the SAME input, run alongside the routed branch);
    /// `gate` holds ONE raw (pre-sigmoid) logit per row — the output of a `Linear` with
    /// `out_f=1` against `ffn_gate_inp_shexp`. Fuses the per-token sigmoid gate + broadcast
    /// multiply + residual add into one op (the shared-expert twin of `GatedActFused`).
    MoeSharedExpertAdd {
        moe: TensorId,
        shexp: TensorId,
        gate: TensorId,
        dst: TensorId,
        rows: u32,
        n: u32,
    },
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Op {
    /// The op's variant name — used by backends for per-op profiling / error messages so the
    /// mapping lives in ONE place (was duplicated as `op_kind`/`op_name` in each backend).
    pub fn kind(&self) -> &'static str {
        match self {
            Op::RmsNorm { .. } => "RmsNorm",
            Op::RmsNormAdd { .. } => "RmsNormAdd",
            Op::LayerNorm { .. } => "LayerNorm",
            Op::Softmax { .. } => "Softmax",
            Op::Linear { .. } => "Linear",
            Op::QkNorm { .. } => "QkNorm",
            Op::GatedRmsNorm { .. } => "GatedRmsNorm",
            Op::Rope { .. } => "Rope",
            Op::QkNormRope { .. } => "QkNormRope",
            Op::WriteKv { .. } => "WriteKv",
            Op::Attention { .. } => "Attention",
            Op::Mla { .. } => "Mla",
            Op::LightningIndexer { .. } => "LightningIndexer",
            Op::TopkMask { .. } => "TopkMask",
            Op::HyperConnectMix { .. } => "HyperConnectMix",
            Op::HyperConnectPre { .. } => "HyperConnectPre",
            Op::HyperConnectPost { .. } => "HyperConnectPost",
            Op::CompressPool { .. } => "CompressPool",
            Op::GatedAct { .. } => "GatedAct",
            Op::GatedActFused { .. } => "GatedActFused",
            Op::Add { .. } => "Add",
            Op::AddBias { .. } => "AddBias",
            Op::Scale { .. } => "Scale",
            Op::MulVec { .. } => "MulVec",
            Op::Hadamard { .. } => "Hadamard",
            Op::AttnTemp { .. } => "AttnTemp",
            Op::Softcap { .. } => "Softcap",
            Op::Argmax { .. } => "Argmax",
            Op::ArgmaxProb { .. } => "ArgmaxProb",
            Op::Sample { .. } => "Sample",
            Op::EmbedGather { .. } => "EmbedGather",
            Op::GatherI32 { .. } => "GatherI32",
            Op::GatherRows { .. } => "GatherRows",
            Op::Copy { .. } => "Copy",
            Op::CopyStrided { .. } => "CopyStrided",
            Op::MoeFfn { .. } => "MoeFfn",
            Op::MoeRoute { .. } => "MoeRoute",
            Op::Conv1dSilu { .. } => "Conv1dSilu",
            Op::ShortConv { .. } => "ShortConv",
            Op::HeadGate { .. } => "HeadGate",
            Op::DeltaNet { .. } => "DeltaNet",
            Op::MoeSharedExpertAdd { .. } => "MoeSharedExpertAdd",
        }
    }

    /// The tensor handles this op READS and the ones it WRITES, as `(reads, writes)`.
    ///
    /// Used by the multi-device pipeline executor (`infr-vulkan`'s `PipelineBackend`) to infer,
    /// from the DEVICE each bound operand lives on, which physical device an op runs on — and to
    /// detect the cross-device "cut" tensors (a handle written by an op on device A and read by an
    /// op on device B) that must be handed off at the layer-split boundary. An IN-PLACE update
    /// (`dst == x`, a `+=`, or a stateful `state`/`cache` write) appears in BOTH lists: it is read
    /// and written. Kept exhaustive (no `_` arm) so a new [`Op`] variant forces a decision here.
    pub fn io(&self) -> (Vec<TensorId>, Vec<TensorId>) {
        match *self {
            Op::RmsNorm { x, weight, dst, .. } => (vec![x, weight], vec![dst]),
            Op::RmsNormAdd { x, weight, dst, .. } => (vec![x, weight, dst], vec![dst]),
            Op::LayerNorm {
                x,
                weight,
                bias,
                dst,
                ..
            } => (vec![x, weight, bias], vec![dst]),
            Op::Softmax {
                x, dst, scale_buf, ..
            } => {
                let mut r = vec![x];
                r.extend(scale_buf);
                (r, vec![dst])
            }
            Op::Linear { x, weight, dst, .. } => (vec![x, weight], vec![dst]),
            Op::QkNorm { x, weight, dst, .. } => {
                let mut r = vec![x];
                r.extend(weight);
                (r, vec![dst])
            }
            Op::GatedRmsNorm {
                x,
                weight,
                gate,
                dst,
                ..
            } => (vec![x, weight, gate], vec![dst]),
            Op::Rope {
                x,
                positions,
                dst,
                freq_factors,
                ..
            } => {
                let mut r = vec![x, positions];
                r.extend(freq_factors);
                (r, vec![dst])
            }
            Op::QkNormRope {
                x,
                weight,
                positions,
                dst,
                freq_factors,
                ..
            } => {
                let mut r = vec![x, weight, positions];
                r.extend(freq_factors);
                (r, vec![dst])
            }
            Op::WriteKv { src, cache, .. } => (vec![src, cache], vec![cache]),
            Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                sinks,
                key_bias,
                comp,
                ..
            } => {
                let mut r = vec![q, k_cache, v_cache];
                r.extend(sinks);
                r.extend(key_bias);
                if let Some(c) = comp {
                    r.push(c.cache);
                    r.extend(c.bias);
                }
                (r, vec![dst])
            }
            Op::Mla {
                q,
                k_cache,
                wk_b,
                wv_b,
                dst,
                freq_factors,
                key_bias,
                ..
            } => {
                let mut r = vec![q, k_cache, wk_b, wv_b];
                r.extend(freq_factors);
                r.extend(key_bias);
                (r, vec![dst])
            }
            Op::LightningIndexer {
                q,
                k_cache,
                weights,
                dst,
                ..
            } => (vec![q, k_cache, weights], vec![dst]),
            Op::TopkMask { idx, dst, .. } => (vec![idx], vec![dst]),
            Op::HyperConnectMix {
                mixes,
                scale,
                base,
                pre,
                gates,
                ..
            } => {
                let mut w = vec![pre];
                if let Some(HyperGates { post, comb }) = gates {
                    w.push(post);
                    w.push(comb);
                }
                (vec![mixes, scale, base], w)
            }
            Op::HyperConnectPre {
                x, weights, dst, ..
            } => (vec![x, weights], vec![dst]),
            Op::HyperConnectPost {
                x,
                residual,
                post,
                comb,
                dst,
                ..
            } => (vec![x, residual, post, comb], vec![dst]),
            Op::CompressPool {
                values,
                scores,
                dst,
                ..
            } => (vec![values, scores], vec![dst]),
            Op::GatedAct { gate, up, dst, .. } => (vec![gate, up], vec![dst]),
            Op::GatedActFused { gu, dst, .. } => (vec![gu], vec![dst]),
            Op::Add { a, b, dst, .. } => (vec![a, b], vec![dst]),
            Op::AddBias { x, bias, dst, .. } => (vec![x, bias], vec![dst]),
            Op::Scale { x, dst, .. } => (vec![x], vec![dst]),
            Op::MulVec { x, vec: v, dst, .. } => (vec![x, v], vec![dst]),
            Op::Hadamard { x, signs, dst, .. } => (vec![x, signs], vec![dst]),
            Op::AttnTemp { x, dst, .. } => (vec![x], vec![dst]),
            Op::Softcap { x, dst, .. } => (vec![x], vec![dst]),
            Op::Argmax { x, dst, .. } => (vec![x], vec![dst]),
            Op::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                ..
            } => (vec![x], vec![dst_id, dst_prob]),
            Op::Sample { x, u, dst, .. } => (vec![x, u], vec![dst]),
            Op::EmbedGather {
                ids, table, dst, ..
            } => (vec![ids, table], vec![dst]),
            Op::GatherI32 {
                ids, table, dst, ..
            } => (vec![ids, table], vec![dst]),
            // `dst` is read too: rows no index maps to keep their value (two gathers share one).
            Op::GatherRows { src, idx, dst, .. } => (vec![src, idx, dst], vec![dst]),
            Op::Copy { src, dst, .. } => (vec![src], vec![dst]),
            Op::CopyStrided { src, dst, .. } => (vec![src], vec![dst]),
            Op::MoeFfn {
                x,
                router_x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                down_scale,
                exp_probs_b,
                expert_ids,
                dst,
                ..
            } => {
                let mut r = vec![x, router_x, router, gate_exps, up_exps, down_exps];
                r.extend(down_scale);
                r.extend(exp_probs_b);
                r.extend(expert_ids);
                (r, vec![dst])
            }
            Op::MoeRoute {
                router_x,
                router,
                exp_probs_b,
                dst_ids,
                dst_scores,
                ..
            } => {
                let mut r = vec![router_x, router];
                r.extend(exp_probs_b);
                let mut w = vec![dst_ids];
                w.extend(dst_scores);
                (r, w)
            }
            Op::Conv1dSilu {
                x,
                weight,
                state,
                dst,
                ..
            } => (vec![x, weight, state], vec![state, dst]),
            Op::ShortConv {
                bcx,
                weight,
                state,
                dst,
                ..
            } => (vec![bcx, weight, state], vec![state, dst]),
            Op::HeadGate { x, gate, dst, .. } => (vec![x, gate], vec![dst]),
            Op::DeltaNet {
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
            } => (
                vec![q, k, v, b, a, a_coef, dt_bias, state],
                vec![state, dst],
            ),
            Op::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                ..
            } => (vec![moe, shexp, gate], vec![dst]),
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

/// Refuse a graph whose norm op reads a weight that is not f32, naming the op, the tensor and its
/// dtype. The GPU norm kernels (Vulkan's `rmsnorm*`/`layernorm`, Metal's `rmsnorm_*`) bind the
/// weight as plain floats, so an f16 or bf16 weight is read as twice as many floats: wrong values,
/// and reads past the end of the buffer. The loader widens every norm weight to f32, so this is
/// the backstop for a graph builder that does not; a GPU backend runs it when it compiles a graph.
/// The CPU backend reads a weight in any dtype and does not.
pub fn check_norm_weights_f32(g: &Graph) -> Result<(), String> {
    for (index, op) in g.ops.iter().enumerate() {
        let weights: [Option<TensorId>; 2] = match *op {
            Op::RmsNorm { weight, .. }
            | Op::RmsNormAdd { weight, .. }
            | Op::GatedRmsNorm { weight, .. }
            | Op::QkNormRope { weight, .. } => [Some(weight), None],
            Op::LayerNorm { weight, bias, .. } => [Some(weight), Some(bias)],
            Op::QkNorm { weight, .. } => [weight, None],
            _ => continue,
        };
        for w in weights.into_iter().flatten() {
            let dtype = g.desc(w).dtype;
            if dtype != DType::F32 {
                let name = g.tensors[w.0 as usize]
                    .label
                    .as_deref()
                    .map_or_else(|| format!("tensor {}", w.0), |l| format!("{l:?}"));
                return Err(format!(
                    "Op::{} (op {index}) reads the weight {name} as {dtype:?}; the norm kernels \
                     read f32, so the loader must widen it",
                    op.kind()
                ));
            }
        }
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::Hadamard`]: f32 operands, a
/// power-of-two `block` of at most [`HADAMARD_MAX_BLOCK`] that divides `n`, `signs` holding `n`
/// values, and `x` and `dst` holding `rows × n`.
pub fn check_hadamard(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::Hadamard {
        x,
        signs,
        dst,
        rows,
        n,
        block,
        ..
    } = *op
    else {
        return Err(format!("check_hadamard: got {}", op.kind()));
    };
    if !block.is_power_of_two() || block > HADAMARD_MAX_BLOCK {
        return Err(format!(
            "Op::Hadamard: block {block} is not a power of two of at most {HADAMARD_MAX_BLOCK}"
        ));
    }
    if n == 0 || !n.is_multiple_of(block) {
        return Err(format!(
            "Op::Hadamard: block {block} does not divide the row width {n}"
        ));
    }
    let total = u64::from(rows) * u64::from(n);
    for (what, t, want) in [
        ("x", x, total),
        ("signs", signs, u64::from(n)),
        ("dst", dst, total),
    ] {
        let d = g.desc(t);
        if d.dtype != crate::DType::F32 {
            return Err(format!(
                "Op::Hadamard: {what} must be F32, got {:?}",
                d.dtype
            ));
        }
        if (d.numel() as u64) < want {
            return Err(format!(
                "Op::Hadamard: {what} holds {} values, short of {want}",
                d.numel()
            ));
        }
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::GatherRows`]: dtypes, the
/// column window inside a source row, groups that cannot overlap, and an `idx` and `dst` large
/// enough for every entry the op touches. Returns the source's row count, the bound past which an
/// index is out of range. Index VALUES are not checked here; see the op's doc.
pub fn check_gather_rows(g: &Graph, op: &Op) -> Result<usize, String> {
    let Op::GatherRows {
        src,
        idx,
        dst,
        rows,
        idx_off,
        src_stride,
        src_col,
        n,
        group,
        dst_group_stride,
        dst_row_off,
        ..
    } = *op
    else {
        return Err(format!("check_gather_rows: got {}", op.kind()));
    };
    for (what, t, want) in [
        ("src", src, crate::DType::F32),
        ("idx", idx, crate::DType::I32),
        ("dst", dst, crate::DType::F32),
    ] {
        let got = g.desc(t).dtype;
        if got != want {
            return Err(format!(
                "Op::GatherRows: {what} must be {want:?}, got {got:?}"
            ));
        }
    }
    if src == dst {
        return Err("Op::GatherRows: src and dst are the same tensor".into());
    }
    if n == 0 || group == 0 {
        return Err(format!(
            "Op::GatherRows: n {n} / group {group} — a gather copies at least one column of at \
             least one row per group"
        ));
    }
    if u64::from(src_col) + u64::from(n) > u64::from(src_stride) {
        return Err(format!(
            "Op::GatherRows: columns [{src_col}, {src_col} + {n}) leave a {src_stride}-wide \
             source row"
        ));
    }
    if u64::from(dst_row_off) + u64::from(group) > u64::from(dst_group_stride) {
        return Err(format!(
            "Op::GatherRows: a group of {group} rows at offset {dst_row_off} overruns its \
             {dst_group_stride}-row stride into the next group"
        ));
    }
    let idx_len = g.desc(idx).numel() as u64;
    if u64::from(idx_off) + u64::from(rows) > idx_len {
        return Err(format!(
            "Op::GatherRows: entries [{idx_off}, {idx_off} + {rows}) leave the {idx_len}-entry \
             index"
        ));
    }
    if rows > 0 {
        let last = u64::from(rows - 1);
        let (grp, g64) = (last / u64::from(group), u64::from(group));
        let dst_rows = grp
            .checked_mul(u64::from(dst_group_stride))
            .and_then(|v| v.checked_add(u64::from(dst_row_off)))
            .and_then(|v| v.checked_add(last % g64))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                format!(
                    "Op::GatherRows: destination row count overflows u64 (rows={rows}, \
                     group={group}, dst_group_stride={dst_group_stride}, \
                     dst_row_off={dst_row_off})"
                )
            })?;
        let dst_len = g.desc(dst).numel() as u64;
        let need = dst_rows.checked_mul(u64::from(n)).ok_or_else(|| {
            format!(
                "Op::GatherRows: writes {dst_rows} rows of {n} (overflows u64) into a \
                 {dst_len}-element dst"
            )
        })?;
        if need > dst_len {
            return Err(format!(
                "Op::GatherRows: writes {dst_rows} rows of {n} into a {dst_len}-element dst"
            ));
        }
    }
    Ok(g.desc(src).numel() / src_stride as usize)
}

/// The host-side check of an additive score bias read at row stride `cols`: [`Op::Attention`]'s
/// `key_bias` and its segment's [`CompSegment::bias`], and [`Op::Mla`]'s `key_bias`. The kernels
/// index it as `bias[row * cols + col]`, so the shape must be EXACTLY `rows * cols` f32: a shorter
/// one is read past its end, and a longer one (an [`Op::TopkMask`] run at a wider `kv_len`) puts
/// every row after the first at the wrong offset, which no kernel can notice.
pub fn check_score_bias(
    g: &Graph,
    bias: TensorId,
    rows: u32,
    cols: u32,
    what: &str,
) -> Result<(), String> {
    let d = g.desc(bias);
    if d.dtype != crate::DType::F32 {
        return Err(format!("{what}: the bias must be F32, got {:?}", d.dtype));
    }
    let (have, want) = (d.numel() as u64, u64::from(rows) * u64::from(cols));
    if have != want {
        return Err(format!(
            "{what}: the bias holds {have} elements, not rows {rows} x {cols} — it is read at row \
             stride {cols}"
        ));
    }
    Ok(())
}

/// The host-side check every backend runs before an [`Op::Attention`]: the `key_bias` shape
/// ([`check_score_bias`]) and, when `comp` is set, the segment's contract on [`CompSegment`] and
/// the field's doc, which a kernel cannot enforce. A zero ratio would divide by zero; a cache whose
/// rows are not whole, or fewer than `len`, would be read past its end or at the wrong offset; a
/// cache in another dtype than the raw one is not the reference's layout (`llama_kv_cache_dsv4`
/// allocates every tier with the same `type_k`). Which dtypes a kernel reads is each backend's
/// business.
pub fn check_attention(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::Attention {
        k_cache,
        rows,
        kv_len,
        n_kv,
        head_dim,
        mask,
        key_bias,
        comp,
        ..
    } = *op
    else {
        return Err(format!("check_attention: got {}", op.kind()));
    };
    if let Some(b) = key_bias {
        check_score_bias(g, b, rows, kv_len, "Op::Attention key_bias")?;
    }
    let Some(c) = comp else {
        return Ok(());
    };
    if c.ratio == 0 {
        return Err("Op::Attention comp: ratio 0 — a block holds at least one position".into());
    }
    if key_bias.is_some() {
        return Err(
            "Op::Attention comp: key_bias is set too — the compressed segment carries its own \
             bias and no backend combines a raw-side one with it"
                .into(),
        );
    }
    if matches!(mask, AttnMask::Canvas { .. }) {
        return Err(
            "Op::Attention comp: AttnMask::Canvas — compressed visibility is causal by definition"
                .into(),
        );
    }
    let (cd, kd) = (g.desc(c.cache).dtype, g.desc(k_cache).dtype);
    if cd != kd {
        return Err(format!(
            "Op::Attention comp: the compressed cache is {cd:?} but the raw cache is {kd:?} — \
             every tier shares one cache dtype"
        ));
    }
    let row = u64::from(n_kv) * u64::from(head_dim);
    let numel = g.desc(c.cache).numel() as u64;
    if row == 0 || !numel.is_multiple_of(row) {
        return Err(format!(
            "Op::Attention comp: the compressed cache holds {numel} elements, not whole rows of \
             n_kv x head_dim = {row}"
        ));
    }
    if numel / row < u64::from(c.len) {
        return Err(format!(
            "Op::Attention comp: the compressed cache holds {} rows but len is {}",
            numel / row,
            c.len
        ));
    }
    if let Some(b) = c.bias {
        check_score_bias(g, b, rows, c.len, "Op::Attention comp")?;
    }
    Ok(())
}

/// How many keys of a compressed segment the query at absolute position `abs` sees: blocks
/// `j < (abs + 1) / ratio` (integer floor, see [`CompSegment`]), never more than the `len`
/// committed. `ratio` must be non-zero, which [`check_attention`] enforces.
pub fn comp_visible(abs: u32, ratio: u32, len: u32) -> u32 {
    ((abs + 1) / ratio).min(len)
}

/// A fact (a set of handles, a flag) memoized from a [`Graph`]'s `ops`, filled on its first query.
///
/// It must never answer for other ops than it was computed from. [`Graph::push`] resets it; a
/// clone starts empty (a clone's `ops` is commonly replaced by a slice of them, as the Vulkan
/// multi-device executors' segments are); and a query after `ops` changed length behind the
/// memo's back (it is a public field) panics instead of answering stale. An in-place edit of an op
/// that keeps the count is not caught: a graph's ops are not to be edited once it has been
/// queried; the in-tree edits (the executors' sub-graphs, the Metal policy tests) edit a fresh
/// clone or a graph not yet queried.
struct OpsMemo<T>(std::sync::OnceLock<(usize, T)>);

impl<T> Default for OpsMemo<T> {
    fn default() -> Self {
        Self(std::sync::OnceLock::new())
    }
}

impl<T> Clone for OpsMemo<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> OpsMemo<T> {
    fn get(&self, ops: &[Op], compute: impl FnOnce() -> T) -> &T {
        let (n, set) = self.0.get_or_init(|| (ops.len(), compute()));
        assert_eq!(
            *n,
            ops.len(),
            "graph: its ops changed after a memoized query over them (edit a clone instead)"
        );
        set
    }
}

/// An ordered op-list over declared tensor handles. Node index in `tensors` == [`TensorId`].
#[derive(Clone, Default)]
pub struct Graph {
    pub tensors: Vec<TensorDecl>,
    pub ops: Vec<Op>,
    pub inputs: Vec<TensorId>,
    pub weights: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    /// Producer-set opt-out of the Vulkan record-once decode replay: `true` forces the
    /// per-execute STATIC path even for an otherwise replay-eligible single-token decode.
    ///
    /// The replay tape lowers the pos-dependent ops through a DIFFERENT kernel family (the
    /// params-driven `_dyn` kernels, with worst-case-capacity split-K chunking) than the static
    /// recording — same math, different float-accumulation order, so the two paths agree only to
    /// reassociation-level noise (~1 f16 ULP on the KV row a decode writes). Autoregressive
    /// decode tolerates that (greedy/top-k sampling is robust to sub-ULP logit noise), but
    /// DiffusionGemma's entropy-bound denoise loop is chaotic in it: the committed-prefix KV row
    /// the seam's decode loop writes (the prefill frontier token) seeds EVERY canvas row's
    /// attention, and a 128-expert top-8 MoE amplifies a ~1e-3 f16 KV delta into flipped
    /// argmax/acceptance decisions — replay-mode text visibly diverges from the static path the
    /// CPU reference/goldens validate. The seam sets this on diffusion-gemma graphs so both
    /// execution modes run the SAME (static) kernels bit-identically; everything else keeps the
    /// replay fast path. See `infr-vulkan`'s `decode_eligible`.
    pub no_decode_replay: bool,
    /// The producer built this graph for record-once decode replay, and it is correct ONLY when
    /// replayed: its positions and KV lengths are baked for the first decoded token, and the
    /// caller executes the one compiled plan for every later token, advancing only the bound
    /// positions. Run statically by a walk that reads the baked positions, each of those tokens
    /// would write its KV row at the baked position and attend the baked length, which is wrong
    /// output with no error.
    ///
    /// A backend asked to execute such a plan in a way that would not decode each position
    /// correctly (it will not replay the plan, and its static walk would read the baked
    /// positions) returns an error instead. Callers ask [`crate::backend::Backend::decode_replay_ready`] after compiling
    /// and build per-token graphs when it says no, so the error is a backstop, not a path.
    pub replay_only: bool,
    /// Set `true` ONLY for an MTP-verify batched forward — the trunk's speculative VERIFY pass
    /// (`crates/infr-llama/src/mtp/mod.rs`'s `run_verify`/`run_verify_full`, driven through
    /// `generate_dense_backend`'s `verify` branch). `false` (the `Graph::default()`/`Graph::new()`
    /// value) for every other graph this seam builds: the per-token decode loop, the chunked
    /// ordinary batched-prefill path, and the DiffusionGemma canvas denoise.
    ///
    /// Why this exists: MTP verify's greedy output must bit-match plain (non-speculative) decode
    /// at the same position — that's `mtp_spec_matches_target_only_greedy`'s whole contract, and
    /// the historical Q5_K bug (README footnote 2) was exactly this bit-identity breaking. Ordinary
    /// prefill has no such partner dispatch to agree with: it's one path through the model, free to
    /// take whichever kernel measures fastest. Before this flag, both were just "m>=3 batched
    /// forward" to the kernel-selection code, so a dtype's int8 `mrow` tier could only be unlocked
    /// for prefill by ALSO unlocking it for MTP verify — which is what broke token-identity. See
    /// `infr_vulkan::adapter`'s `mrow_int8_dtype_ok` for the consumer.
    pub mtp_verify: bool,
    /// Memoized [`Self::in_place_inputs`] — a graph invariant (which KV-cache `Input`s the ops
    /// mutate in place), computed lazily on first query and reused. `execute` calls it PER TOKEN;
    /// without this it re-scanned every op and re-allocated a `HashSet` each call. Interior-mutable
    /// (`OnceLock`) so it fills through a shared `&Graph` (the plan holds the graph immutably).
    /// Not part of the graph's identity: see [`OpsMemo`] for when it is refilled.
    in_place_cache: OpsMemo<std::collections::HashSet<TensorId>>,
    /// Memoized [`Self::touched`], on the same terms as `in_place_cache`.
    touched_cache: OpsMemo<std::collections::HashSet<TensorId>>,
    /// Memoized [`Self::has_routed_experts`], on the same terms as `in_place_cache`.
    routed_cache: OpsMemo<bool>,
    /// How the weights this graph reads will be read next: a residency hint for a backend that
    /// keeps weights in a cache smaller than the model (the CPU's host arena). A backend without
    /// such a cache ignores it, and so may one that has its own schedule; it never changes what a
    /// graph computes. [`WeightReuse::Sweep`] (the default) is every graph but a layer-major
    /// prefill's.
    pub weight_reuse: WeightReuse,
    /// This graph is a part of a larger forward that runs routed experts in some other part: a
    /// multi-GPU stage cut from the model's graph, or a layer span. Whoever cuts or builds the
    /// part sets it, so [`Self::has_routed_experts`] answers for the forward and a backend's
    /// per-model choices (the Vulkan tuning parameter `mmv_mw.moe_float`) do not differ between
    /// the parts of one model. A whole graph leaves it `false`: its own ops answer.
    pub part_of_routed: bool,
}

/// [`Graph::weight_reuse`]: what the producer knows about the next reads of a graph's weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightReuse {
    /// No promise: a forward pass, which reads every weight once and comes back to each only
    /// after reading all the others. The cache keeps its own policies.
    #[default]
    Sweep,
    /// The graphs right after this one read the same weights again (a layer-major prefill runs
    /// one layer for every chunk of the prompt in turn), so whatever this graph brings in should
    /// stay: place it at the hot end of the recency order.
    Again,
    /// As [`Self::Again`] while it runs, and this is the LAST graph to read these weights for a
    /// long while (the last chunk of a layer in a layer-major prefill): once it has run, move
    /// them to the cold end, so that the next reads evict them before anything still live.
    Done,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// The `Input` tensors written IN PLACE by the graph's ops (the KV cache: `WriteKv`'s `cache` and
    /// `Attention`'s `k_cache`/`v_cache`). This is pure graph semantics, so it lives here rather than
    /// being rediscovered per backend: an eager-load backend (like the CPU interpreter) skips loading
    /// these into its working store + skips writing them back (they're mutated directly), avoiding
    /// O(max_ctx) copies per step.
    ///
    /// The set is a graph INVARIANT (the ops never change after compile), so it is computed once and
    /// MEMOIZED — `execute` queries it per token and must not re-scan every op / re-alloc a
    /// `HashSet` each call. Returns a borrow of the cached set.
    pub fn in_place_inputs(&self) -> &std::collections::HashSet<TensorId> {
        self.in_place_cache.get(&self.ops, || {
            let mut set = std::collections::HashSet::new();
            for op in &self.ops {
                match op {
                    Op::WriteKv { cache, .. } => {
                        set.insert(*cache);
                    }
                    Op::Attention {
                        k_cache,
                        v_cache,
                        comp,
                        ..
                    } => {
                        set.insert(*k_cache);
                        set.insert(*v_cache);
                        // The compressed cache is a persistent buffer read the same way.
                        if let Some(c) = comp {
                            set.insert(c.cache);
                        }
                    }
                    // Both DeepSeek ops read a one-row-per-token cache the same way: straight out
                    // of its BOUND buffer at the op's own dtype, never through the interpreter's
                    // f32 working store. `Skip` is what keeps the store from mirroring (and, for
                    // an f32-declared cache, writing back) a buffer no op here ever wrote.
                    Op::Mla { k_cache, .. } | Op::LightningIndexer { k_cache, .. } => {
                        set.insert(*k_cache);
                    }
                    _ => {}
                }
            }
            set
        })
    }

    /// Every handle some op of this graph reads or writes ([`Op::io`]). A declared handle outside
    /// it is dead in this graph: a layer-span graph declares every layer's caches but runs the
    /// ops of its own layers only. Memoized like [`Self::in_place_inputs`].
    pub fn touched(&self) -> &std::collections::HashSet<TensorId> {
        self.touched_cache.get(&self.ops, || {
            let mut set = std::collections::HashSet::new();
            for op in &self.ops {
                let (reads, writes) = op.io();
                set.extend(reads);
                set.extend(writes);
            }
            set
        })
    }

    /// Whether the forward this graph belongs to runs routed experts: some op of it is an
    /// [`Op::MoeFfn`], or it is a part of a forward that has one ([`Self::part_of_routed`]). The
    /// scan is memoized like [`Self::in_place_inputs`]: a backend asks it while lowering each op,
    /// per token on a path that records every step.
    pub fn has_routed_experts(&self) -> bool {
        self.part_of_routed
            || *self.routed_cache.get(&self.ops, || {
                self.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. }))
            })
    }

    fn decl(&mut self, desc: TensorDesc, kind: TensorKind) -> TensorId {
        let id = TensorId(self.tensors.len() as u32);
        self.tensors.push(TensorDecl {
            desc,
            kind,
            label: None,
        });
        id
    }

    /// Declare a per-step input (bound at execute time).
    pub fn input(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Input);
        self.inputs.push(id);
        id
    }

    /// Declare a model weight (bound from the loader).
    pub fn weight(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Weight);
        self.weights.push(id);
        id
    }

    /// Declare backend-allocated scratch.
    pub fn internal(&mut self, desc: TensorDesc) -> TensorId {
        self.decl(desc, TensorKind::Internal)
    }

    /// Declare a read-back output.
    pub fn output(&mut self, desc: TensorDesc) -> TensorId {
        let id = self.decl(desc, TensorKind::Output);
        self.outputs.push(id);
        id
    }

    /// Attach a debug label to a tensor handle.
    pub fn label(&mut self, id: TensorId, label: impl Into<String>) -> TensorId {
        self.tensors[id.0 as usize].label = Some(label.into());
        id
    }

    /// Append an op to the list.
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
        self.in_place_cache = OpsMemo::default();
        self.touched_cache = OpsMemo::default();
        self.routed_cache = OpsMemo::default();
    }

    pub fn desc(&self, id: TensorId) -> &TensorDesc {
        &self.tensors[id.0 as usize].desc
    }

    pub fn kind(&self, id: TensorId) -> TensorKind {
        self.tensors[id.0 as usize].kind
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GPU norm kernel reads its weight as f32, so `check_norm_weights_f32` refuses a norm op
    /// over an f16 or bf16 weight, naming the op, the tensor and the dtype, in every op that has
    /// a weight, and accepts the same graph once the weight is f32.
    #[test]
    fn a_norm_over_a_non_f32_weight_is_refused_by_name_and_dtype() {
        let graph = |dt: DType| {
            let mut g = Graph::default();
            let x = g.input(TensorDesc::new(vec![8], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![8], DType::F32));
            let w = g.weight(TensorDesc::new(vec![8], dt));
            g.label(w, "blk.0.attn_norm.weight");
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows: 1,
                dim: 8,
                eps: 1e-6,
            });
            g
        };
        assert_eq!(check_norm_weights_f32(&graph(DType::F32)), Ok(()));
        for dt in [DType::F16, DType::Bf16] {
            let err = check_norm_weights_f32(&graph(dt)).expect_err("a non-f32 norm weight");
            assert!(err.contains("RmsNorm"), "{err}");
            assert!(err.contains("blk.0.attn_norm.weight"), "{err}");
            assert!(err.contains(&format!("{dt:?}")), "{err}");
        }
        let mut g = graph(DType::F32);
        let x = g.input(TensorDesc::new(vec![8], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![8], DType::F32));
        let w = g.weight(TensorDesc::new(vec![8], DType::F32));
        let bias = g.weight(TensorDesc::new(vec![8], DType::F16));
        g.push(Op::LayerNorm {
            x,
            weight: w,
            bias,
            dst,
            rows: 1,
            dim: 8,
            eps: 1e-6,
        });
        let err = check_norm_weights_f32(&g).expect_err("an f16 LayerNorm bias");
        assert!(err.contains("LayerNorm") && err.contains("F16"), "{err}");
        // A weight with no label is named by its tensor id.
        assert!(err.contains(&format!("tensor {}", bias.0)), "{err}");
    }

    /// Every tensor handle `op` holds: each `TensorId` and `Option<TensorId>` field, and the
    /// handles inside its `CompSegment` and `HyperGates`. An exhaustive match that names every field
    /// of every variant (no `..` and no wildcard arm), so a new variant, or a new field of any type,
    /// fails to compile here until it is listed — which is what keeps
    /// [`io_names_every_tensor_an_op_holds`] complete.
    fn tensor_fields(op: &Op) -> Vec<TensorId> {
        match *op {
            Op::RmsNorm {
                x,
                weight,
                dst,
                rows: _,
                dim: _,
                eps: _,
            } => vec![x, weight, dst],
            Op::RmsNormAdd {
                x,
                weight,
                dst,
                rows: _,
                dim: _,
                eps: _,
            } => vec![x, weight, dst],
            Op::LayerNorm {
                x,
                weight,
                bias,
                dst,
                rows: _,
                dim: _,
                eps: _,
            } => vec![x, weight, bias, dst],
            Op::Linear {
                x,
                weight,
                dst,
                m: _,
                in_f: _,
                out_f: _,
                w_off: _,
            } => vec![x, weight, dst],
            Op::Softmax {
                x,
                dst,
                rows: _,
                dim: _,
                scale: _,
                scale_buf,
            } => {
                let mut v = vec![x, dst];
                v.extend(scale_buf);
                v
            }
            Op::QkNorm {
                x,
                weight,
                dst,
                rows: _,
                n_head: _,
                head_dim: _,
                eps: _,
                x_stride: _,
            } => {
                let mut v = vec![x, dst];
                v.extend(weight);
                v
            }
            Op::GatedRmsNorm {
                x,
                weight,
                gate,
                dst,
                rows: _,
                n_head: _,
                head_dim: _,
                eps: _,
            } => vec![x, weight, gate, dst],
            Op::Rope {
                x,
                positions,
                dst,
                rows: _,
                n_head: _,
                head_dim: _,
                rope_dim: _,
                theta: _,
                freq_factors,
                x_stride: _,
                neox: _,
                backward: _,
            } => {
                let mut v = vec![x, positions, dst];
                v.extend(freq_factors);
                v
            }
            Op::QkNormRope {
                x,
                weight,
                positions,
                dst,
                rows: _,
                n_head: _,
                head_dim: _,
                rope_dim: _,
                theta: _,
                eps: _,
                freq_factors,
                x_stride: _,
            } => {
                let mut v = vec![x, weight, positions, dst];
                v.extend(freq_factors);
                v
            }
            Op::WriteKv {
                src,
                cache,
                rows: _,
                row_stride: _,
                pos: _,
            } => vec![src, cache],
            Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                rows: _,
                kv_len: _,
                n_head: _,
                n_kv: _,
                head_dim: _,
                scale: _,
                mask: _,
                pos: _,
                sinks,
                key_bias,
                comp,
            } => {
                let mut v = vec![q, k_cache, v_cache, dst];
                v.extend(sinks);
                v.extend(key_bias);
                if let Some(CompSegment {
                    cache,
                    len: _,
                    ratio: _,
                    bias,
                }) = comp
                {
                    v.push(cache);
                    v.extend(bias);
                }
                v
            }
            Op::Mla {
                q,
                k_cache,
                wk_b,
                wv_b,
                dst,
                rows: _,
                kv_len: _,
                n_head: _,
                q_head_dim: _,
                kv_lora_rank: _,
                qk_nope_dim: _,
                qk_rope_dim: _,
                v_head_dim: _,
                scale: _,
                mask: _,
                pos: _,
                theta: _,
                freq_factors,
                key_bias,
            } => {
                let mut v = vec![q, k_cache, wk_b, wv_b, dst];
                v.extend(freq_factors);
                v.extend(key_bias);
                v
            }
            Op::TopkMask {
                idx,
                dst,
                rows: _,
                kv_len: _,
                top_k: _,
            } => vec![idx, dst],
            Op::HyperConnectMix {
                mixes,
                scale,
                base,
                pre,
                gates,
                rows: _,
                hc: _,
                eps: _,
                n_iter: _,
            } => {
                let mut v = vec![mixes, scale, base, pre];
                if let Some(HyperGates { post, comb }) = gates {
                    v.push(post);
                    v.push(comb);
                }
                v
            }
            Op::HyperConnectPre {
                x,
                weights,
                dst,
                rows: _,
                hc: _,
                n_embd: _,
            } => vec![x, weights, dst],
            Op::HyperConnectPost {
                x,
                residual,
                post,
                comb,
                dst,
                rows: _,
                hc: _,
                n_embd: _,
            } => vec![x, residual, post, comb, dst],
            Op::CompressPool {
                values,
                scores,
                dst,
                blocks: _,
                window: _,
                n_embd: _,
            } => vec![values, scores, dst],
            Op::LightningIndexer {
                q,
                k_cache,
                weights,
                dst,
                rows: _,
                kv_len: _,
                n_head: _,
                head_dim: _,
                top_k: _,
                scale: _,
                pos: _,
                block_ratio: _,
            } => vec![q, k_cache, weights, dst],
            Op::GatedAct {
                gate,
                up,
                dst,
                rows: _,
                nff: _,
                act: _,
                up_off: _,
                up_stride: _,
                gate_stride: _,
                gate_block_width: _,
                swiglu_clamp: _,
            } => vec![gate, up, dst],
            Op::GatedActFused {
                gu,
                dst,
                rows: _,
                nff: _,
                act: _,
                swiglu_clamp: _,
            } => vec![gu, dst],
            Op::Add { a, b, dst, n: _ } => vec![a, b, dst],
            Op::AddBias {
                x,
                bias,
                dst,
                rows: _,
                n: _,
            } => vec![x, bias, dst],
            Op::Scale { x, dst, s: _, n: _ } => vec![x, dst],
            Op::MulVec {
                x,
                vec,
                dst,
                rows: _,
                n: _,
            } => vec![x, vec, dst],
            Op::Hadamard {
                x,
                signs,
                dst,
                rows: _,
                n: _,
                block: _,
                inverse: _,
            } => vec![x, signs, dst],
            Op::AttnTemp {
                x,
                dst,
                rows: _,
                n: _,
                pos: _,
                floor_scale: _,
                scale: _,
                offset: _,
            } => vec![x, dst],
            Op::Softcap {
                x,
                dst,
                cap: _,
                n: _,
            } => vec![x, dst],
            Op::Argmax {
                x,
                dst,
                n: _,
                rows: _,
            } => vec![x, dst],
            Op::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                n: _,
            } => vec![x, dst_id, dst_prob],
            Op::Sample {
                x,
                u,
                dst,
                n: _,
                top_k: _,
                temp: _,
                top_p: _,
            } => vec![x, u, dst],
            Op::EmbedGather {
                ids,
                table,
                dst,
                rows: _,
                ne: _,
                scale: _,
            } => vec![ids, table, dst],
            Op::GatherI32 {
                ids,
                table,
                dst,
                rows: _,
                ne: _,
            } => vec![ids, table, dst],
            Op::GatherRows {
                src,
                idx,
                dst,
                rows: _,
                idx_off: _,
                src_stride: _,
                src_col: _,
                n: _,
                group: _,
                dst_group_stride: _,
                dst_row_off: _,
                fill: _,
            } => vec![src, idx, dst],
            Op::Copy {
                src,
                src_off: _,
                dst,
                dst_off: _,
                n: _,
            } => vec![src, dst],
            Op::CopyStrided {
                src,
                src_off: _,
                src_stride: _,
                dst,
                dst_off: _,
                dst_stride: _,
                rows: _,
                n: _,
            } => vec![src, dst],
            Op::MoeFfn {
                x,
                router_x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                down_scale,
                fused_gate_up: _,
                dst,
                ne: _,
                n_expert: _,
                n_used: _,
                n_ff_exp: _,
                scale: _,
                act: _,
                swiglu_clamp: _,
                gating: _,
                norm_w: _,
                weight_before: _,
                ep_band: _,
                exp_probs_b,
                n_expert_groups: _,
                n_expert_groups_used: _,
                expert_ids,
            } => {
                let mut v = vec![x, router_x, router, gate_exps, up_exps, down_exps, dst];
                v.extend(down_scale);
                v.extend(exp_probs_b);
                v.extend(expert_ids);
                v
            }
            Op::MoeRoute {
                router_x,
                router,
                exp_probs_b,
                dst_ids,
                dst_scores,
                ne: _,
                n_expert: _,
                n_used: _,
                gating: _,
                n_expert_groups: _,
                n_expert_groups_used: _,
            } => {
                let mut v = vec![router_x, router, dst_ids];
                v.extend(exp_probs_b);
                v.extend(dst_scores);
                v
            }
            Op::Conv1dSilu {
                x,
                weight,
                state,
                dst,
                rows: _,
                channels: _,
                kernel: _,
            } => vec![x, weight, state, dst],
            Op::ShortConv {
                bcx,
                weight,
                state,
                dst,
                rows: _,
                channels: _,
                kernel: _,
            } => vec![bcx, weight, state, dst],
            Op::HeadGate {
                x,
                gate,
                dst,
                rows: _,
                n_head: _,
                head_dim: _,
            } => vec![x, gate, dst],
            Op::DeltaNet {
                q,
                k,
                v,
                b,
                a,
                a_coef,
                dt_bias,
                state,
                dst,
                rows: _,
                n_vhead: _,
                n_khead: _,
                head_k: _,
                head_v: _,
                eps: _,
                src_stride: _,
            } => vec![q, k, v, b, a, a_coef, dt_bias, state, dst],
            Op::MoeSharedExpertAdd {
                moe,
                shexp,
                gate,
                dst,
                rows: _,
                n: _,
            } => vec![moe, shexp, gate, dst],
        }
    }

    /// One instance of every [`Op`] variant, each tensor field a distinct handle and every optional
    /// handle present. A struct literal must name every field, so a new field fails to compile here.
    fn every_op() -> Vec<Op> {
        let next = std::cell::Cell::new(0u32);
        let t = || {
            next.set(next.get() + 1);
            TensorId(next.get())
        };
        vec![
            Op::RmsNorm {
                x: t(),
                weight: t(),
                dst: t(),
                rows: 0,
                dim: 0,
                eps: 0.0,
            },
            Op::RmsNormAdd {
                x: t(),
                weight: t(),
                dst: t(),
                rows: 0,
                dim: 0,
                eps: 0.0,
            },
            Op::LayerNorm {
                x: t(),
                weight: t(),
                bias: t(),
                dst: t(),
                rows: 0,
                dim: 0,
                eps: 0.0,
            },
            Op::Linear {
                x: t(),
                weight: t(),
                dst: t(),
                m: 0,
                in_f: 0,
                out_f: 0,
                w_off: 0,
            },
            Op::Softmax {
                x: t(),
                dst: t(),
                rows: 0,
                dim: 0,
                scale: 0.0,
                scale_buf: Some(t()),
            },
            Op::QkNorm {
                x: t(),
                weight: Some(t()),
                dst: t(),
                rows: 0,
                n_head: 0,
                head_dim: 0,
                eps: 0.0,
                x_stride: 0,
            },
            Op::GatedRmsNorm {
                x: t(),
                weight: t(),
                gate: t(),
                dst: t(),
                rows: 0,
                n_head: 0,
                head_dim: 0,
                eps: 0.0,
            },
            Op::Rope {
                x: t(),
                positions: t(),
                dst: t(),
                rows: 0,
                n_head: 0,
                head_dim: 0,
                rope_dim: 0,
                theta: 0.0,
                freq_factors: Some(t()),
                x_stride: 0,
                neox: false,
                backward: false,
            },
            Op::QkNormRope {
                x: t(),
                weight: t(),
                positions: t(),
                dst: t(),
                rows: 0,
                n_head: 0,
                head_dim: 0,
                rope_dim: 0,
                theta: 0.0,
                eps: 0.0,
                freq_factors: Some(t()),
                x_stride: 0,
            },
            Op::WriteKv {
                src: t(),
                cache: t(),
                rows: 0,
                row_stride: 0,
                pos: 0,
            },
            Op::Attention {
                q: t(),
                k_cache: t(),
                v_cache: t(),
                dst: t(),
                rows: 0,
                kv_len: 0,
                n_head: 0,
                n_kv: 0,
                head_dim: 0,
                scale: 0.0,
                mask: AttnMask::Causal,
                pos: 0,
                sinks: Some(t()),
                key_bias: Some(t()),
                comp: Some(CompSegment {
                    cache: t(),
                    len: 0,
                    ratio: 1,
                    bias: Some(t()),
                }),
            },
            Op::Mla {
                q: t(),
                k_cache: t(),
                wk_b: t(),
                wv_b: t(),
                dst: t(),
                rows: 0,
                kv_len: 0,
                n_head: 0,
                q_head_dim: 0,
                kv_lora_rank: 0,
                qk_nope_dim: 0,
                qk_rope_dim: 0,
                v_head_dim: 0,
                scale: 0.0,
                mask: AttnMask::Causal,
                pos: 0,
                theta: 0.0,
                freq_factors: Some(t()),
                key_bias: Some(t()),
            },
            Op::TopkMask {
                idx: t(),
                dst: t(),
                rows: 0,
                kv_len: 0,
                top_k: 0,
            },
            Op::HyperConnectMix {
                mixes: t(),
                scale: t(),
                base: t(),
                pre: t(),
                gates: Some(HyperGates {
                    post: t(),
                    comb: t(),
                }),
                rows: 0,
                hc: 0,
                eps: 0.0,
                n_iter: 0,
            },
            Op::HyperConnectPre {
                x: t(),
                weights: t(),
                dst: t(),
                rows: 0,
                hc: 0,
                n_embd: 0,
            },
            Op::HyperConnectPost {
                x: t(),
                residual: t(),
                post: t(),
                comb: t(),
                dst: t(),
                rows: 0,
                hc: 0,
                n_embd: 0,
            },
            Op::CompressPool {
                values: t(),
                scores: t(),
                dst: t(),
                blocks: 0,
                window: 0,
                n_embd: 0,
            },
            Op::LightningIndexer {
                q: t(),
                k_cache: t(),
                weights: t(),
                dst: t(),
                rows: 0,
                kv_len: 0,
                n_head: 0,
                head_dim: 0,
                top_k: 0,
                scale: 0.0,
                pos: 0,
                block_ratio: 0,
            },
            Op::GatedAct {
                gate: t(),
                up: t(),
                dst: t(),
                rows: 0,
                nff: 0,
                act: Activation::Silu,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: None,
            },
            Op::GatedActFused {
                gu: t(),
                dst: t(),
                rows: 0,
                nff: 0,
                act: Activation::Silu,
                swiglu_clamp: None,
            },
            Op::Add {
                a: t(),
                b: t(),
                dst: t(),
                n: 0,
            },
            Op::AddBias {
                x: t(),
                bias: t(),
                dst: t(),
                rows: 0,
                n: 0,
            },
            Op::Scale {
                x: t(),
                dst: t(),
                s: 0.0,
                n: 0,
            },
            Op::MulVec {
                x: t(),
                vec: t(),
                dst: t(),
                rows: 0,
                n: 0,
            },
            Op::Hadamard {
                x: t(),
                signs: t(),
                dst: t(),
                rows: 0,
                n: 0,
                block: 0,
                inverse: false,
            },
            Op::AttnTemp {
                x: t(),
                dst: t(),
                rows: 0,
                n: 0,
                pos: 0,
                floor_scale: 0,
                scale: 0.0,
                offset: 0,
            },
            Op::Softcap {
                x: t(),
                dst: t(),
                cap: 0.0,
                n: 0,
            },
            Op::Argmax {
                x: t(),
                dst: t(),
                n: 0,
                rows: 0,
            },
            Op::ArgmaxProb {
                x: t(),
                dst_id: t(),
                dst_prob: t(),
                n: 0,
            },
            Op::Sample {
                x: t(),
                u: t(),
                dst: t(),
                n: 0,
                top_k: 0,
                temp: 0.0,
                top_p: 0.0,
            },
            Op::EmbedGather {
                ids: t(),
                table: t(),
                dst: t(),
                rows: 0,
                ne: 0,
                scale: 0.0,
            },
            Op::GatherI32 {
                ids: t(),
                table: t(),
                dst: t(),
                rows: 0,
                ne: 0,
            },
            Op::GatherRows {
                src: t(),
                idx: t(),
                dst: t(),
                rows: 0,
                idx_off: 0,
                src_stride: 0,
                src_col: 0,
                n: 0,
                group: 0,
                dst_group_stride: 0,
                dst_row_off: 0,
                fill: 0.0,
            },
            Op::Copy {
                src: t(),
                src_off: 0,
                dst: t(),
                dst_off: 0,
                n: 0,
            },
            Op::CopyStrided {
                src: t(),
                src_off: 0,
                src_stride: 0,
                dst: t(),
                dst_off: 0,
                dst_stride: 0,
                rows: 0,
                n: 0,
            },
            Op::MoeFfn {
                x: t(),
                router_x: t(),
                router: t(),
                gate_exps: t(),
                up_exps: t(),
                down_exps: t(),
                down_scale: Some(t()),
                fused_gate_up: false,
                dst: t(),
                ne: 0,
                n_expert: 0,
                n_used: 0,
                n_ff_exp: 0,
                scale: 0.0,
                act: Activation::Silu,
                swiglu_clamp: None,
                gating: MoeGating::Softmax,
                norm_w: false,
                weight_before: false,
                ep_band: None,
                exp_probs_b: Some(t()),
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                expert_ids: Some(t()),
            },
            Op::MoeRoute {
                router_x: t(),
                router: t(),
                exp_probs_b: Some(t()),
                dst_ids: t(),
                dst_scores: Some(t()),
                ne: 0,
                n_expert: 0,
                n_used: 0,
                gating: MoeGating::Softmax,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            },
            Op::Conv1dSilu {
                x: t(),
                weight: t(),
                state: t(),
                dst: t(),
                rows: 0,
                channels: 0,
                kernel: 0,
            },
            Op::ShortConv {
                bcx: t(),
                weight: t(),
                state: t(),
                dst: t(),
                rows: 0,
                channels: 0,
                kernel: 0,
            },
            Op::HeadGate {
                x: t(),
                gate: t(),
                dst: t(),
                rows: 0,
                n_head: 0,
                head_dim: 0,
            },
            Op::DeltaNet {
                q: t(),
                k: t(),
                v: t(),
                b: t(),
                a: t(),
                a_coef: t(),
                dt_bias: t(),
                state: t(),
                dst: t(),
                rows: 0,
                n_vhead: 0,
                n_khead: 0,
                head_k: 0,
                head_v: 0,
                eps: 0.0,
                src_stride: 0,
            },
            Op::MoeSharedExpertAdd {
                moe: t(),
                shexp: t(),
                gate: t(),
                dst: t(),
                rows: 0,
                n: 0,
            },
        ]
    }

    /// **The memoized handle sets follow the ops.** A push after a query answers for the new op; a
    /// clone whose ops are replaced (the executors' sub-graphs) answers for its own ops, not the
    /// original's; a query after the public `ops` changed length behind the memo panics.
    #[test]
    fn memoized_sets_never_answer_for_other_ops() {
        let mut g = Graph::new();
        let x = g.input(crate::tensor::TensorDesc::new(
            vec![4],
            crate::tensor::DType::F32,
        ));
        let c = g.input(crate::tensor::TensorDesc::new(
            vec![8],
            crate::tensor::DType::F16,
        ));
        let y = g.internal(crate::tensor::TensorDesc::new(
            vec![4],
            crate::tensor::DType::F32,
        ));
        g.push(Op::Scale {
            x,
            dst: y,
            s: 1.0,
            n: 4,
        });
        assert!(!g.touched().contains(&c) && g.in_place_inputs().is_empty());
        g.push(Op::WriteKv {
            src: x,
            cache: c,
            rows: 1,
            row_stride: 4,
            pos: 0,
        });
        assert!(g.touched().contains(&c) && g.in_place_inputs().contains(&c));
        let mut sub = g.clone();
        sub.ops.truncate(1);
        assert!(!sub.touched().contains(&c) && sub.in_place_inputs().is_empty());
        let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            g.ops.pop();
            g.touched().len()
        }));
        assert!(stale.is_err(), "a query after the ops shrank answered");
    }

    /// **`has_routed_experts` follows the ops** as the memoized sets do: false before an
    /// `Op::MoeFfn` is pushed, true after, false again on a clone cut back before it, and true
    /// once that cut says it is a part of a routed forward (`part_of_routed`).
    #[test]
    fn has_routed_experts_follows_the_ops() {
        let ops = every_op();
        let moe = ops
            .iter()
            .find(|op| matches!(op, Op::MoeFfn { .. }))
            .expect("every_op lists MoeFfn")
            .clone();
        let other = ops
            .iter()
            .find(|op| !matches!(op, Op::MoeFfn { .. }))
            .expect("every_op lists another op")
            .clone();
        let mut g = Graph::new();
        g.push(other);
        assert!(!g.has_routed_experts());
        g.push(moe);
        assert!(g.has_routed_experts());
        let mut sub = g.clone();
        sub.ops.truncate(1);
        assert!(!sub.has_routed_experts());
        sub.part_of_routed = true;
        assert!(
            sub.has_routed_experts(),
            "a part of a routed forward answers for the forward"
        );
    }

    /// **`Op::io` names every tensor an op holds.** The interpreters (the CPU's and Metal's) load
    /// and write back only the handles some op's `io()` lists (`crate::exec::provisions`), so a
    /// tensor an op reads but `io()` omits would reach that op as an empty vector. Checked for every
    /// variant against [`tensor_fields`]; `Op::Mla`'s `freq_factors` was the one gap found.
    #[test]
    fn io_names_every_tensor_an_op_holds() {
        let ops = every_op();
        let mut seen = std::collections::HashSet::new();
        for op in &ops {
            assert!(seen.insert(op.kind()), "{} listed twice", op.kind());
            let (r, w) = op.io();
            let named: std::collections::HashSet<TensorId> = r.into_iter().chain(w).collect();
            let missing: Vec<TensorId> = tensor_fields(op)
                .into_iter()
                .filter(|id| !named.contains(id))
                .collect();
            assert!(
                missing.is_empty(),
                "Op::{}'s io() omits handles {missing:?}",
                op.kind()
            );
        }
    }

    use crate::tensor::{DType, TensorDesc};

    /// `Op::io` reports the exact read/write handles — the contract the multi-device pipeline
    /// executor infers each op's device and cut tensors from.
    #[test]
    fn op_io_reads_and_writes() {
        let t = |n: u32| TensorId(n);
        // Linear reads x + weight, writes dst.
        let lin = Op::Linear {
            x: t(0),
            weight: t(1),
            dst: t(2),
            m: 1,
            in_f: 4,
            out_f: 4,
            w_off: 0,
        };
        assert_eq!(lin.io(), (vec![t(0), t(1)], vec![t(2)]));

        // In-place residual Add: reads a + b, writes dst (== a here).
        let add = Op::Add {
            a: t(2),
            b: t(3),
            dst: t(2),
            n: 4,
        };
        assert_eq!(add.io(), (vec![t(2), t(3)], vec![t(2)]));

        // WriteKv: the KV cache is BOTH read and written (stateful append pins the op's device).
        let wk = Op::WriteKv {
            src: t(5),
            cache: t(6),
            rows: 1,
            row_stride: 8,
            pos: 0,
        };
        assert_eq!(wk.io(), (vec![t(5), t(6)], vec![t(6)]));

        // Attention reads q + both caches, writes dst (caches are read-only here — WriteKv wrote them).
        let attn = Op::Attention {
            q: t(7),
            k_cache: t(6),
            v_cache: t(8),
            dst: t(9),
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 8,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        };
        assert_eq!(attn.io(), (vec![t(7), t(6), t(8)], vec![t(9)]));
    }

    /// Every optional `Op::MoeFfn` operand is a read when present — `exp_probs_b` included. The CPU
    /// interpreter pins paged weights from this list, and the multi-device executors use it to
    /// decide which device runs an op and which tensors each segment binds, so a router bias
    /// missing here is a weight none of them knows the op reads.
    #[test]
    fn op_io_moe_ffn_optional_reads() {
        let t = |n: u32| TensorId(n);
        let moe = |down_scale, exp_probs_b, expert_ids| Op::MoeFfn {
            x: t(0),
            router_x: t(1),
            router: t(2),
            gate_exps: t(3),
            up_exps: t(4),
            down_exps: t(5),
            down_scale,
            fused_gate_up: false,
            dst: t(6),
            ne: 8,
            n_expert: 4,
            n_used: 2,
            n_ff_exp: 8,
            scale: 1.0,
            act: Activation::Silu,
            swiglu_clamp: None,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            expert_ids,
        };
        let base = vec![t(0), t(1), t(2), t(3), t(4), t(5)];
        assert_eq!(moe(None, None, None).io(), (base.clone(), vec![t(6)]));
        for (op, extra) in [
            (moe(Some(t(7)), None, None), t(7)),
            (moe(None, Some(t(8)), None), t(8)),
            (moe(None, None, Some(t(9))), t(9)),
        ] {
            let (reads, writes) = op.io();
            assert_eq!(writes, vec![t(6)]);
            assert!(reads.contains(&extra), "{extra:?} missing from {reads:?}");
            assert_eq!(reads.len(), base.len() + 1);
        }
    }

    /// Optional read operands (rope `freq_factors`) appear only when present.
    #[test]
    fn op_io_optional_operands() {
        let t = |n: u32| TensorId(n);
        let rope = |ff: Option<TensorId>| Op::Rope {
            x: t(0),
            positions: t(1),
            dst: t(0),
            rows: 1,
            n_head: 1,
            head_dim: 8,
            rope_dim: 8,
            theta: 1e4,
            freq_factors: ff,
            x_stride: 0,
            neox: false,
            backward: false,
        };
        assert_eq!(rope(None).io(), (vec![t(0), t(1)], vec![t(0)]));
        assert_eq!(rope(Some(t(2))).io(), (vec![t(0), t(1), t(2)], vec![t(0)]));
        // `Op::QkNorm`'s weight and `Op::Attention`'s sinks are the same shape of optional read.
        let qkn = |w: Option<TensorId>| Op::QkNorm {
            x: t(0),
            weight: w,
            dst: t(0),
            rows: 1,
            n_head: 2,
            head_dim: 4,
            eps: 1e-6,
            x_stride: 0,
        };
        assert_eq!(
            qkn(None).io(),
            (vec![t(0)], vec![t(0)]),
            "V4's weightless Q norm reads no weight at all"
        );
        assert_eq!(qkn(Some(t(1))).io(), (vec![t(0), t(1)], vec![t(0)]));
        // `Op::Attention`'s key_bias is the same shape of optional read as `Op::Mla`'s, and combines
        // independently with sinks (DeepSeek V4's CSA layers carry both at once).
        let attn = |sk: Option<TensorId>, kb: Option<TensorId>| Op::Attention {
            q: t(0),
            k_cache: t(1),
            v_cache: t(2),
            dst: t(3),
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 8,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: sk,
            key_bias: kb,
            comp: None,
        };
        assert_eq!(
            attn(None, None).io(),
            (vec![t(0), t(1), t(2)], vec![t(3)]),
            "every existing arch (sinks and key_bias both None) reads exactly what it always did"
        );
        assert_eq!(
            attn(Some(t(4)), None).io(),
            (vec![t(0), t(1), t(2), t(4)], vec![t(3)])
        );
        assert_eq!(
            attn(None, Some(t(5))).io(),
            (vec![t(0), t(1), t(2), t(5)], vec![t(3)])
        );
        assert_eq!(
            attn(Some(t(4)), Some(t(5))).io(),
            (vec![t(0), t(1), t(2), t(4), t(5)], vec![t(3)]),
            "sinks and key_bias combine — CSA's shape"
        );
        // `Op::Mla`'s optional top-k score mask is the same shape of optional read operand.
        let mla = |kb: Option<TensorId>| Op::Mla {
            q: t(0),
            k_cache: t(1),
            wk_b: t(2),
            wv_b: t(3),
            dst: t(4),
            rows: 1,
            kv_len: 1,
            n_head: 1,
            q_head_dim: 8,
            kv_lora_rank: 4,
            qk_nope_dim: 4,
            qk_rope_dim: 4,
            v_head_dim: 4,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 1e4,
            freq_factors: None,
            key_bias: kb,
        };
        assert_eq!(
            mla(None).io(),
            (vec![t(0), t(1), t(2), t(3)], vec![t(4)]),
            "deepseek2 (key_bias None) reads exactly what it always did"
        );
        assert_eq!(
            mla(Some(t(5))).io(),
            (vec![t(0), t(1), t(2), t(3), t(5)], vec![t(4)])
        );
        // A minimal graph round-trips a declared handle's kind (keeps the tensor imports live).
        let mut g = Graph::new();
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        assert_eq!(g.kind(w), TensorKind::Weight);
    }

    /// `in_place_inputs` must report exactly the KV-cache handles the ops mutate in place
    /// (`WriteKv`'s `cache`, `Attention`'s `k_cache`/`v_cache`) — the set the CPU/Metal `execute`
    /// use to skip the O(max_ctx) working-store round-trip — and must be MEMOIZED (computed once,
    /// the same set handed back per token) rather than rescanned/re-allocated per call.
    #[test]
    fn in_place_inputs_is_the_kv_set_and_memoized() {
        let t = |n: u32| TensorId(n);
        let mut g = Graph::new();
        g.push(Op::WriteKv {
            src: t(5),
            cache: t(6),
            rows: 1,
            row_stride: 8,
            pos: 0,
        });
        g.push(Op::Attention {
            q: t(7),
            k_cache: t(6),
            v_cache: t(8),
            dst: t(9),
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: 8,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        // A non-KV op must NOT contribute any in-place input.
        g.push(Op::Add {
            a: t(9),
            b: t(9),
            dst: t(9),
            n: 8,
        });

        let want: std::collections::HashSet<TensorId> = [t(6), t(8)].into_iter().collect();
        let first = g.in_place_inputs();
        assert_eq!(first, &want);

        // Memoized: a second query returns the SAME cached set (same address), never recomputed.
        let first_ptr = first as *const _;
        let second = g.in_place_inputs();
        assert_eq!(second, &want);
        assert_eq!(
            second as *const _, first_ptr,
            "set was recomputed, not cached"
        );

        // A clone with an already-filled cache carries the same set (byte-identical semantics).
        assert_eq!(g.clone().in_place_inputs(), &want);
    }

    /// The host butterfly panics on a length it cannot transform whole.
    #[test]
    #[should_panic(expected = "is not a power of two")]
    fn the_hadamard_butterfly_refuses_a_ragged_length() {
        hadamard_block(&mut [1.0; 6]);
    }

    /// `check_hadamard` takes a good geometry, in place too, and refuses each bad one by name.
    #[test]
    fn a_bad_hadamard_geometry_is_refused() {
        let mut g = Graph::new();
        let f32d = |n| crate::tensor::TensorDesc::new(vec![n], crate::DType::F32);
        let x = g.input(f32d(3 * 64));
        let signs = g.weight(f32d(64));
        let short = g.weight(f32d(32));
        let dst = g.internal(f32d(3 * 64));
        let op = |x, signs, dst, n, block| Op::Hadamard {
            x,
            signs,
            dst,
            rows: 3,
            n,
            block,
            inverse: false,
        };
        assert_eq!(check_hadamard(&g, &op(x, signs, dst, 64, 16)), Ok(()));
        assert_eq!(check_hadamard(&g, &op(x, signs, x, 64, 64)), Ok(()));
        for (bad, want) in [
            (op(x, signs, dst, 64, 12), "not a power of two"),
            (op(x, signs, dst, 64, 0), "not a power of two"),
            (
                op(
                    x,
                    signs,
                    dst,
                    2 * HADAMARD_MAX_BLOCK,
                    2 * HADAMARD_MAX_BLOCK,
                ),
                "not a power of two",
            ),
            (op(x, signs, dst, 48, 32), "does not divide"),
            (op(x, short, dst, 64, 16), "signs holds 32"),
            (op(x, signs, short, 64, 16), "dst holds 32"),
        ] {
            let err = check_hadamard(&g, &bad).expect_err(want);
            assert!(err.contains(want), "{err:?} does not say {want:?}");
        }
    }

    /// `check_gather_rows` rejects geometries whose `dst_rows * n` overflows `u64` with a clean
    /// error instead of panicking in debug or wrapping past the `dst_len` guard in release.
    #[test]
    fn check_gather_rows_rejects_destination_size_overflow() {
        let mut g = Graph::new();
        let rows = 1u32 << 20;
        let n = 1u32 << 24;
        let dst_group_stride = 1u32 << 24;
        let src = g.input(TensorDesc::new(vec![1, n as usize], DType::F32));
        let idx = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let dst = g.internal(TensorDesc::new(vec![16], DType::F32));
        let op = Op::GatherRows {
            src,
            idx,
            dst,
            rows,
            idx_off: 0,
            n,
            src_col: 0,
            src_stride: n,
            group: 1,
            dst_row_off: 0,
            dst_group_stride,
            fill: 0.0,
        };
        let err = check_gather_rows(&g, &op).expect_err("must reject u64 overflow");
        assert!(
            err.contains("overflows u64"),
            "expected overflow error, got: {err}"
        );
    }
}
