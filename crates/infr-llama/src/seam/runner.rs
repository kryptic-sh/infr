//! Backend-generic dense decode runner: builds the agnostic decode [`infr_core::graph::Graph`]
//! per token/batch and drives it through a [`Backend`]. This is the giant `generate_dense_backend`
//! — the single forward every entry point in `super` (CPU/Vulkan/Metal,
//! one-shot/session/verify/denoise) funnels through. Pure-move split of `seam.rs` — see `super` for
//! the module overview.
//!
//! This file settles what one call runs with and sets up the session. Its modules: `build` (the
//! graph builder), `scratch` (its scratch tensors), `layer` (one layer of the stack),
//! `session_init` (the cold init), `session_start` (where a turn starts in its slot), `weight_order` (the weight upload and the
//! handles declared over it), `attention`, `deltanet`, `shortconv`, `mla` and `dsv4` (each
//! mixer's ops), `prologue` and `tail` (before and after the layer stack), `ffn` (a layer's FFN),
//! `verify` and `denoise` (the two one-forward calls),
//! `prefill` (the batched prefill) and `decode` (the decode loop around it).
use super::routing::{RouteAsk, RouteHandles};
use super::weights::{SeamKv, SeamWeights, SessionStable};
use super::BindWeight;
use super::ForwardJob;
use crate::hadamard::Site;
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use build::BuildCx;
use decode::{drive, Drive};
use denoise::{denoise_forward, DenoiseCtx};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Activation, AttnMask};
use infr_core::tensor::{DType, TensorId};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use session_init::{init_session, session_stable, InitCtx};
use session_start::{session_start, Start, SwaRing, Turn};
use verify::{verify_forward, VerifyCtx};

mod attention;
mod build;
mod decode;
mod deltanet;
mod denoise;
mod dsv4;
mod ffn;
mod layer;
mod mla;
mod prefill;
mod prologue;
mod scratch;
mod session_init;
mod session_start;
mod shortconv;
mod tail;
mod verify;
mod weight_order;

/// Combined gate+up FFN upload decision (one GEMV/GEMM + GatedActFused instead of two Linears +
/// GatedAct). Requires the backend to opt in (`Capabilities::combined_gu` — Vulkan; the CPU keeps
/// zero-copy separate tensors) AND every dense layer's gate/up to share a dtype (the concat is
/// one [2*nff, ne] tensor). Extracted from the runner's inline form so the seam's dense
/// layer-streaming plan enumerates blocks EXACTLY as `wload` uploads them (a drift between the
/// two would register a block whose bytes don't match the graph's handle — caught loudly at pool
/// registration, but the shared decision removes the drift class entirely). NOT gated on
/// `c.moe.is_none()`: a pure MoE arch has no `ffn_gate.weight` at all, so the `.all()` is false
/// for it regardless; see the original comment block at the call site for the DiffusionGemma
/// rationale.
pub(crate) fn fuse_gu_decision(combined_gu: bool, g: &Gguf, c: &Config) -> bool {
    combined_gu
        && (0..c.n_layer).all(|l| {
            let dt = |s: &str| {
                let name = format!("blk.{l}.{s}");
                g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            dt("ffn_gate.weight").is_some() && dt("ffn_gate.weight") == dt("ffn_up.weight")
        })
}

/// Combined QKV upload decision (one wide prefill GEMM; decode keeps three offset GEMVs via
/// `Op::Linear.w_off`). Needs every layer to own all three projections in ONE native-supported
/// dtype, uniform dims, and a backend that opted into combined weights — mixed-precision GGUFs
/// (llama.cpp's Q4_K_M bumps attn_v to Q6_K on alternating layers) fail the uniform-dtype gate
/// and keep the split form. `kernels.qkv_fuse` (`INFR_NO_QKV_FUSE`, inverted) forces the split form
/// for A/B. Shared with the seam's dense-streaming plan — see [`fuse_gu_decision`].
pub(crate) fn fuse_qkv_decision(
    combined_gu: bool,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> bool {
    combined_gu
        && ec.kernels.qkv_fuse
        && (0..c.n_layer).all(|l| {
            let dt = |s: &str| {
                let name = format!("blk.{l}.{s}");
                g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            let q = dt("attn_q.weight");
            q.is_some()
                && q == dt("attn_k.weight")
                && q == dt("attn_v.weight")
                && q.is_some_and(|d| {
                    infr_core::tensor::native_dense_supported(d) && d != DType::F16
                })
                && c.layer_head_dim(l) == c.head_dim
                && c.layer_n_kv(l) == c.n_kv
                && c.has_own_kv(l)
        })
}

/// Range-check externally-supplied token ids against the vocabulary BEFORE they index the
/// embedding table (`tok as usize * n_embd`). An out-of-vocab id would otherwise slice the table
/// out of bounds and panic; surface a clean error instead. Only caller-supplied ids (prompt,
/// denoise canvas) can be arbitrary — generated ids are always sampling/grammar-bounded to
/// `< vocab`, so the decode loop never needs this.
fn validate_token_ids(ids: &[u32], vocab: usize) -> AResult<()> {
    if let Some(&bad) = ids.iter().find(|&&t| t as usize >= vocab) {
        return Err(anyhow!(
            "token id {bad} out of range for vocab size {vocab}"
        ));
    }
    Ok(())
}

/// The tensor name stems (after any `blk.N.` prefix, before `.weight`) of every norm weight the
/// seam loads and hands to a norm op. An exact list, not a suffix match: a loose
/// `ends_with("norm.weight")` would also catch tensors that merely contain the word.
const NORM_WEIGHT_STEMS: &[&str] = &[
    "attn_norm",
    "attn_q_norm",
    "attn_k_norm",
    "attn_q_a_norm",
    "attn_kv_a_norm",
    "attn_sub_norm",
    "attn_compressor_norm",
    "indexer_compressor_norm",
    "indexer.k_norm",
    "ssm_norm",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.shared_head_norm",
    "post_attention_norm",
    "ffn_norm",
    "ffn_sub_norm",
    "post_ffw_norm",
    "post_ffw_norm_1",
    "post_ffw_norm_2",
    "pre_ffw_norm_2",
    "post_norm",
    "output_norm",
    "self_cond_pre_norm",
    "per_layer_proj_norm",
];

/// `bytes` of a `dtype` tensor as little-endian f32 bytes. Exact for f16 and bf16, which is what
/// a norm weight from a safetensors directory is.
pub(crate) fn widen_to_f32_bytes(dtype: DType, bytes: &[u8]) -> AResult<Vec<u8>> {
    let f32v = crate::dequant_block(dtype, bytes).map_err(|e| anyhow!("{e}"))?;
    Ok(f32v.iter().flat_map(|&x| x.to_le_bytes()).collect())
}

/// Whether `name` is a norm weight in [`NORM_WEIGHT_STEMS`], per-layer (`blk.N.…`) or global.
pub(crate) fn is_norm_weight(name: &str) -> bool {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, rest)| rest);
    stem.strip_suffix(".weight")
        .is_some_and(|s| NORM_WEIGHT_STEMS.contains(&s))
}

/// Refuse a decode feed (`RequestCtx::with_decode_feed`) the decode loop could not honour, before
/// any prefill is paid: one under a grammar constraint (which forces the tokens it emits), one
/// shorter than the `max_new - 1` ids a `max_new`-token decode feeds (its last sampled token is
/// never fed), or one holding an id outside the vocabulary.
fn check_decode_feed(feed: &[u32], constrained: bool, max_new: usize, vocab: usize) -> AResult<()> {
    if constrained {
        return Err(anyhow!(
            "a decode feed cannot run under a grammar constraint"
        ));
    }
    let need = max_new.saturating_sub(1);
    if feed.len() < need {
        return Err(anyhow!(
            "the decode feed holds {} ids, fewer than the {need} a {max_new}-token decode feeds",
            feed.len()
        ));
    }
    validate_token_ids(feed, vocab)
}

/// Which prompt/generated tokens' KV rows are materialized (resident) after a generation turn —
/// the token list recorded in `SeamKv::cached` for the next turn's prefix diff.
///
/// `cur` is the fed-token stream (`prompt` followed by the generated tokens; `cur[pos]` is the
/// token fed at absolute sequence position `pos`). `last_written` is the highest position whose
/// KV row was actually WRITTEN by a kept token this turn — `None` when nothing was fed (an empty
/// prompt, or a `max_new == 0` single-token prompt whose only token is the un-fed frontier).
///
/// Excluded by construction: the final sampled token (pushed to `out` but never fed back, so its
/// KV row does not exist), the `max_new == 0` frontier token (the decode loop breaks before
/// feeding it), and any grammar-forced tokens queued past the frontier that a break left un-fed.
/// Recording any of those would make the next turn's prefix reuse (`common_prefix_len == plen`,
/// `start = plen`) attend a stale/zero KV row and corrupt the output. Kept identical to the old
/// `prompt ++ out[..out.len()-1]` teardown on every run where that was already correct.
fn resident_after_gen(cur: &[u32], last_written: Option<usize>) -> Vec<u32> {
    match last_written {
        Some(p) => cur[..(p + 1).min(cur.len())].to_vec(),
        None => Vec::new(),
    }
}

/// The slot's buffers an execution binds: the KV caches, the weights and rope divisors, and the
/// per-step IO. Every field is a shared borrow of the slot (`SeamKv`), taken once per call.
#[derive(Clone, Copy)]
pub(super) struct SessionBufs<'a> {
    pub(super) kbufs: &'a [Box<dyn Buffer>],
    pub(super) vbufs: &'a [Box<dyn Buffer>],
    pub(super) cbufs: &'a [Vec<Box<dyn Buffer>>],
    pub(super) wbufs: &'a [Box<dyn Buffer>],
    pub(super) rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) hidden_buf: &'a dyn Buffer,
    pub(super) pos_buf: &'a dyn Buffer,
    pub(super) ipl_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) host_logits: &'a super::logits::HostLogits,
}

/// Bind the per-layer IO + weights shared by EVERY decode/prefill/verify/denoise execution: the
/// `rope_freqs` Input (when present), each layer's K/V cache pair and V4 compressed-tier buffers,
/// the graph's per-step i32 inputs (`step_bufs`, from [`upload_step_i32`]), and the flat weight
/// list (declaration == upload order). Extracted so the bind sites (denoise, verify, record-once,
/// per-token, prefill chunks) can never drift — a forgotten bind here (e.g. `rope_freqs`) is a live
/// unbound-Input panic at execute. The caller still binds the per-site pieces (hidden/tok_ids,
/// positions, logits, sampling/h-tap/ipl/SC handles).
fn bind_layer_io<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    n_layer: usize,
    bufs: &SessionBufs<'a>,
    step_bufs: &'a [Box<dyn Buffer>],
) {
    let SessionBufs {
        kbufs,
        vbufs,
        cbufs,
        wbufs,
        rf_buf,
        yff_buf,
        ..
    } = *bufs;
    if let (Some(rid), Some((rb, _))) = (h.rope_freqs, rf_buf) {
        b.bind(rid, rb.as_ref());
    }
    if let (Some(yid), Some((yb, _))) = (h.yarn_ff, yff_buf) {
        b.bind(yid, yb.as_ref());
    }
    for l in 0..n_layer {
        b.bind(h.k_cache[l], kbufs[l].as_ref());
        // A layer whose V handle IS its K cache (deepseek4) has no V tensor to bind; binding the
        // placeholder there would rebind the K cache to it.
        if h.v_cache[l] != h.k_cache[l] {
            b.bind(h.v_cache[l], vbufs[l].as_ref());
        }
        for (id, buf) in h.comp[l].iter().zip(&cbufs[l]) {
            b.bind(*id, buf.as_ref());
        }
    }
    for ((id, _), buf) in h.step_i32.iter().zip(step_bufs) {
        b.bind(*id, buf.as_ref());
    }
    for (i, wid) in h.weights.iter().enumerate() {
        b.bind(*wid, wbufs[i].as_ref());
    }
}

/// Handles into one freshly-built decode graph that the driver re-binds each step.
pub(super) struct DecodeHandles {
    hidden: TensorId,
    positions: TensorId,
    // rope frequency divisors: `rope_freqs.weight` (`Config::rope_freq_factors`) or the generic
    // YaRN ramp (`Config::yarn_rope_divisors`)
    rope_freqs: Option<TensorId>,
    // DeepSeek V2+ YaRN per-pair frequency divisors (qk_rope_dim/2 floats): the graph Input the
    // driver binds `yff_buf` to (a per-step f32 Input like `rope_freqs`). `None` for non-yarn.
    yarn_ff: Option<TensorId>,
    // gemma4 E2B host-gathered per-layer TOKEN embedding rows `[n_layer*npl]` — the graph Input
    // the driver binds `ipl_buf` to; the GPU prologue turns this into the layer loop's actual
    // per-layer input vector (see `per_layer_inp` inside `build_graph`).
    pl_tok_in: Option<TensorId>,
    // Phase-B perf: DiffusionGemma in-graph self-conditioning inputs/weight — `Some` only when
    // `build_graph` was called with `gpu_sc: Some(true)` (see `build_graph`'s doc). `sc_logits` is
    // the per-step Input (host-premultiplied previous canvas logits); `sc_embt` is the one-time
    // device weight bound from `SeamKv::sc_embt`, NOT from the ordinary `weights` upload loop.
    sc_logits: Option<TensorId>,
    sc_embt: Option<TensorId>,
    // Vulkan-only perf (`dyn_sc_scale`'s doc on `build_graph`): the 1-element Input the SC
    // subgraph's `Op::Softmax` reads its scale from instead of a baked constant. `Some` only when
    // `build_graph` was called with `gpu_sc: Some(true)` AND `dyn_sc_scale: true`; `None` otherwise
    // (Metal's SC subgraph, and every non-SC build) — mirrors `sc_logits`/`sc_embt`'s gating.
    temp_inv: Option<TensorId>,
    // `None` for headless builds (`logits_rows == 0` — the batched-prefill chunks, whose logits
    // nothing consumes); `Some` everywhere else.
    logits: Option<TensorId>,
    // Host-visible copy target for a staged decode logits row (`copy_logits_to_host` on
    // `build_graph`): `Some` when the graph appends an in-graph `Op::Copy` from `logits`
    // (post-softcap) into this Output so the transfer runs inside the forward command buffer
    // instead of a separate `be.copy_buffer` (`one_shot` submit + fence wait). `None` when the LM
    // head writes directly or the host does not read the logits on this graph.
    logits_host: Option<TensorId>,
    // MTP h-tap (issue #33, docs/models/mtp.md): the LM-head INPUT — the same rows `logits` was
    // computed from, one op earlier (post-`output_norm`, pre-`w_lm`). `Some` only when
    // `build_graph` was called with `h_tap: true`; `None` for every ordinary caller (no extra op,
    // no extra download). This is the primitive the MTP head needs (`h_p` in `docs/models/mtp.md`'s
    // forward pseudocode).
    h_out: Option<TensorId>,
    // GPU embed gather (`use_ids` on `build_graph`): the I32 token-id Input the driver binds
    // instead of uploading embedded f32 rows into `hidden` (which is then an Internal fed by the
    // in-graph `Op::EmbedGather`). `None` on host-embed builds.
    tok_ids: Option<TensorId>,
    // GPU stochastic sampling (`gpu_sample` on `build_graph`): the 1-float Input holding this
    // step's host-drawn uniform (see `Op::Sample`). `None` on greedy/host-sampled builds.
    u_in: Option<TensorId>,
    // GPU-resident greedy sampling (`gpu_argmax` on `build_graph`): the `Op::Argmax` output — one
    // u32 token id (as an f32-slot bit-pattern). The decode loop reads THIS back (4 bytes) instead
    // of the `[vocab]` logits. `None` when the build didn't append the op (sampling temp > 0, a
    // grammar constraint, or a multi-row logits build).
    tok_id: Option<TensorId>,
    k_cache: Vec<TensorId>,
    v_cache: Vec<TensorId>,
    // DeepSeek V4: each layer's compressed-tier buffer Inputs, bound to `SeamKv::cbufs[l]` in
    // `crate::seam::dsv4_comp_bufs` order; empty for every other layer.
    comp: Vec<Vec<TensorId>>,
    // DeepSeek V4 built as a PARTIAL layer span (a layer-major prefill): the `[batch, hc_mult *
    // n_embd]` widened residual stream, carried between spans in a caller-owned buffer the ops
    // advance in place. `None` for every whole-model build, where it is graph scratch.
    hc_resid: Option<TensorId>,
    // Per-step i32 Inputs whose values the build computed from this graph's positions (V4's
    // compressor plan: APE row ids, gather indices, block rope positions), with those values. The
    // driver uploads each into a buffer of its own and binds it (`upload_step_i32`).
    step_i32: Vec<(TensorId, Vec<i32>)>,
    // The teacher-forced harness's routing handles (`RouteTap`), one per router-selected layer
    // the graph holds, in layer order. Empty on every other build.
    route: Vec<RouteHandles>,
    weights: Vec<TensorId>, // flat, in declaration == upload order
}

/// The longest context whose every RoPE angle stays within [`infr_core::math::ROPE_ANGLE_MAX`].
/// The largest angle is the last position, `ctx - 1`, times pair 0's frequency (`theta^0`,
/// exactly 1), over the smallest frequency divisor, or over 1 on a layer that divides by none,
/// hence `min(1, d)`. A divisor that is not a positive number leaves no context at all.
fn rope_ctx_limit(divisors: impl IntoIterator<Item = f32>) -> usize {
    let mut d = 1.0f32;
    for v in divisors {
        if v.is_nan() || v <= 0.0 {
            return 0;
        }
        d = d.min(v);
    }
    // Exact: `d` is a binary32 and the limit a power of two.
    (infr_core::math::ROPE_ANGLE_MAX as f64 * d as f64).floor() as usize + 1
}

/// Refuse a `ctx`-token window whose RoPE angles would pass
/// [`infr_core::math::ROPE_ANGLE_MAX`] (see [`rope_ctx_limit`]), given every divisor the session
/// binds: `rope_freqs.weight` and the YaRN ramp alike. Past it a binary32 position is no longer
/// an exact integer, so the CPU reference's angle stops naming the position, and the Vulkan
/// rotary shaders' `rope_sincos` (rope_angle.glsl) is outside its domain.
fn refuse_rope_past_angle_limit(
    ctx: usize,
    divisors: impl IntoIterator<Item = f32>,
) -> AResult<()> {
    let limit = rope_ctx_limit(divisors);
    if ctx > limit {
        return Err(anyhow!(
            "context of {ctx} tokens refused: this model's RoPE addresses at most {limit}. \
             Past that its largest rotation angle (the last position over the smallest rope \
             divisor) passes {}, where a binary32 position is no longer exact and the rotation \
             is not computed faithfully on any backend. Set a smaller context (--ctx or \
             INFR_CTX) of at most {limit} tokens.",
            infr_core::math::ROPE_ANGLE_MAX
        ));
    }
    Ok(())
}

/// Upload each of `h.step_i32`'s values into a buffer of its own, in the same order, for
/// [`bind_layer_io`] to bind. Empty, and free, for every graph without such inputs.
fn upload_step_i32(be: &dyn Backend, h: &DecodeHandles) -> AResult<Vec<Box<dyn Buffer>>> {
    h.step_i32
        .iter()
        .map(|(_, v)| {
            let b = be
                .alloc(v.len() * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(v))
                .map_err(|e| anyhow!("{e}"))?;
            Ok(b)
        })
        .collect()
}

/// Zero every recurrent layer's state (`Config::recurrent_state_elems`) in `kbufs`/`vbufs` and
/// every V4 compressor state ring in `cbufs`, the start a turn that cannot reuse the state
/// prefills from (`Config::has_unrewindable_state`).
///
/// A V4 compressed cache is left as it is, because of the invariant the no-rewind rule keeps:
/// every ring row and compressed row a graph reads was written since the last reset, by the one
/// contiguous sequence `cached` describes (an extending turn reads the rows earlier turns of that
/// sequence wrote; every other turn resets first). Within that sequence a compressed row is read
/// only once its block is committed — the segment's `len` is the graph's widest visible count and
/// the attention masks each query row to its own `(pos+1)/ratio` — and a block pools only the
/// positions from its first to the one that completes it, every one written earlier in the
/// sequence (through the ring) or by this graph (its own rows). A position below 0 is not read
/// from any buffer: HCA reads none, and the overlapping CSA and LID compressors read block 0's
/// previous window as the sentinel, which `Op::GatherRows` writes from its fill (value 0, score
/// `-inf`) for a negative index, so no ring row stands in for it. Zeroing a cache would cost a
/// context-sized upload for nothing; zeroing the rings is cheap and makes a reset session's state
/// equal a fresh one's.
fn zero_unrewindable_state(
    be: &dyn Backend,
    c: &Config,
    max_ctx: usize,
    k_fmt: DType,
    kbufs: &[Box<dyn Buffer>],
    vbufs: &[Box<dyn Buffer>],
    cbufs: &[Vec<Box<dyn Buffer>>],
) -> AResult<()> {
    for l in 0..c.n_layer {
        let geometry = crate::seam::dsv4_comp_bufs(c, l, max_ctx, k_fmt);
        for (b, buf) in geometry.iter().zip(&cbufs[l]).filter(|(b, _)| b.ring) {
            be.upload(buf.as_ref(), bytemuck::cast_slice(&vec![0f32; b.elems]))
                .map_err(|e| anyhow!("{e}"))?;
        }
        if let Some((k_elems, v_elems)) = c.recurrent_state_elems(l) {
            be.upload(
                kbufs[l].as_ref(),
                bytemuck::cast_slice(&vec![0f32; k_elems]),
            )
            .map_err(|e| anyhow!("{e}"))?;
            be.upload(
                vbufs[l].as_ref(),
                bytemuck::cast_slice(&vec![0f32; v_elems]),
            )
            .map_err(|e| anyhow!("{e}"))?;
        }
    }
    Ok(())
}

/// [`generate_dense_backend_bound`], with the same arguments: a pass-through for callers that name
/// the function without the `_bound` suffix.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_backend(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    job: ForwardJob<'_, '_>,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend_bound(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        state,
        want_ctx,
        job,
    )
}

/// What the teacher-forced harness asks the batched prefill for (see
/// [`ForwardJob::prefill_logits`]), and what it got back.
#[derive(Default)]
pub(crate) struct PrefillTap {
    /// Which of each chunk's rows the head runs over.
    pub(crate) rows: TapRows,
    /// `[positions.len() * vocab]` logits.
    pub(crate) logits: Vec<f32>,
    /// The position each row of `logits` is the next-token distribution after.
    pub(crate) positions: Vec<usize>,
    /// The first position of each batched-prefill chunk, in order, whether or not the head ran
    /// over any of its rows.
    pub(crate) chunk_starts: Vec<usize>,
}

/// Which rows of a batched-prefill chunk [`PrefillTap`]'s head runs over: always a run of the
/// chunk's trailing rows, which is what the graph's head takes (`logits_rows`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TapRows {
    /// Every row.
    #[default]
    All,
    /// The last row.
    LastOfChunk,
    /// The rows at this prompt position and after; none in a chunk that ends before it.
    From(usize),
}

impl TapRows {
    /// How many trailing rows of the `m`-row chunk starting at position `start` the head runs
    /// over.
    pub(crate) fn head_rows(self, start: usize, m: usize) -> usize {
        match self {
            TapRows::All => m,
            TapRows::LastOfChunk => 1,
            TapRows::From(p) => (start + m).saturating_sub(p).min(m),
        }
    }
}

/// RAII drop guard that acquires the `StepGate` baton before dropping a record-once backend plan.
///
/// Dropping a compiled replay plan submits/frees on the GPU command pool (`RecordedCmd::drop` ->
/// `vkQueueWaitIdle` + `vkFreeCommandBuffers`), which is externally synchronised under `StepGate`.
/// Keeping the plan in `GatedPlan` guarantees teardown runs under the baton on normal exit, on
/// early `?`, and on panic unwind. Declare `GatedPlan` OUTSIDE any active `GatePass` scope so that
/// inner per-step guards drop first and this destructor never re-enters the non-reentrant ticket
/// lock.
struct GatedPlan<'a, T> {
    req: Option<&'a crate::sampling::RequestCtx>,
    inner: Option<T>,
}

impl<'a, T> GatedPlan<'a, T> {
    fn new(req: Option<&'a crate::sampling::RequestCtx>, inner: Option<T>) -> Self {
        Self { req, inner }
    }

    fn is_some(&self) -> bool {
        self.inner.is_some()
    }

    fn as_ref(&self) -> Option<&T> {
        self.inner.as_ref()
    }
}

impl<T> Drop for GatedPlan<'_, T> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            let _gp = self.req.and_then(|r| r.gate_pass());
            drop(inner);
        }
    }
}

/// The dense forward. [`ForwardJob`] names what it is asked for beyond the prompt, `prebound` among
/// it: what an earlier call on this same `be` bound (see [`super::weights::BoundWeights`]).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_backend_bound(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    // The ENGINE configuration this whole forward reads its knobs from — `kv.*`, `spec.*`,
    // `sampling.*`, `device.ubatch*`, `kernels.{qkv_fuse,gated_rmsnorm}` and the `prof.*`
    // diagnostics. BORROWED for the call (R6): every value it feeds is hoisted into a local
    // ABOVE the decode loop, so a token costs no field walk and certainly no clone.
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    ForwardJob {
        prebound,
        constraint,
        verify,
        verify_ids,
        logits_out,
        h_out,
        denoise_req,
        req,
        prefill_logits,
        route,
    }: ForwardJob<'_, '_>,
) -> AResult<(Vec<u32>, GenStats)> {
    let c = cfg;
    let route_ask = route.as_deref().map(|t| RouteAsk {
        forced: t.forced.is_some(),
        scores: t.scores,
    });
    if route_ask.is_some() && (verify.is_some() || denoise_req.is_some()) {
        return Err(anyhow!(
            "the routing tap covers the ordinary prefill and the per-token decode only"
        ));
    }
    // Backend capabilities are a per-backend invariant; query ONCE (each call clones an owned
    // struct with a heap `String name`) and read fields off the cached copy below.
    let caps = be.capabilities();
    // Every prefill chunk height this call reads (`crate::seam::ubatch_rows`) comes from the
    // current placement pins, which must have been made for this backend's class.
    crate::seam::debug_assert_pins_for(be);
    // A Vulkan run of a model whose expert widths need it takes the capped prefill chunk
    // (`crate::seam::moe_small_m_chunk_cap`), whichever entry point made the scope: before
    // anything below sizes a cache or a chunk. The multi-device wrappers, named otherwise, get it
    // from their chunk scope (`run_dense_oneshot`).
    if be.name() == "vulkan" {
        crate::seam::pin_model_chunk_cap(c, be);
    }
    let (ne, nh) = (c.n_embd, c.n_head);
    // gemma4: per-layer SWA/full dims differ; size shared scratch + KV by the max over layers.
    let max_hd = c.max_head_dim();
    let max_kvrow = c.max_n_kv() * max_hd;
    let max_qrow = nh * max_hd;
    // DeepSeek2 MLA: per-layer dims are uniform (no SWA/full variation), but the max calc is for
    // uniform models anyway.
    let mla_key_len = if c.deepseek2 {
        c.kv_lora_rank + c.qk_rope_dim
    } else {
        0
    };
    let mla_qhead = if c.deepseek2 {
        c.head_k_mla + c.qk_rope_dim
    } else {
        0
    };
    let mla_qrow = nh * mla_qhead;
    let nff = c.n_ff; // max FFN width
    let gemma = c.gemma;
    let gemma4 = c.gemma4;
    let act = if gemma {
        Activation::Gelu
    } else {
        Activation::Silu
    };
    // gemma4 E2B (gemma3n): per-layer input embeddings + KV-layer sharing.
    let e2b = c.n_embd_per_layer > 0;
    let npl = c.n_embd_per_layer;

    // Session-stable derivations (per-layer tensor scans + real dequants, all pure in
    // `(caps, g, c, env)`): computed ONCE at cold init, stashed in `SeamKv`, and reused via `Arc`
    // on every warm call / fork instead of re-running the O(n_layer × n_tensors) scans + the
    // gemma4/diffusion `load_tensor_dequant`s per request. `has_wv`/`out_scale`/`dec_out_scale`/
    // `rope_freqs`/`fuse_gu`/`fuse_qkv`/`moe_batched_ok` all live here — see `SessionStable`.
    let stable: std::sync::Arc<SessionStable> = match (state.as_ref(), prebound) {
        (Some(kv), _) => std::sync::Arc::clone(&kv.stable),
        (None, Some(b)) => std::sync::Arc::clone(&b.stable),
        (None, None) => std::sync::Arc::new(session_stable(be, g, c, ec)?),
    };
    // Local views into the session-stable derivations (the code below reads these under their
    // original names; `rope_freqs` is read directly as `stable.rope_freqs`, in `session_init`).
    let has_wv = &stable.has_wv;
    let has_wk = &stable.has_wk;
    let has_k_norm = &stable.has_k_norm;
    let out_scale = &stable.out_scale;
    let dec_out_scale = &stable.dec_out_scale;
    let fuse_gu = stable.fuse_gu;
    let fuse_qkv = stable.fuse_qkv;
    let moe_batched_ok = stable.moe_batched_ok;

    // qwen35 DeltaNet silu-gated RMSNorm fusion (decode op-fusion campaign): QkNorm's per-head
    // rmsnorm write is immediately read-after-write by the z-gate GatedAct — a real barrier on
    // backends that track hazards (Vulkan). `Op::GatedRmsNorm` collapses the pair into one
    // dispatch with bit-identical math (same reduction, elementwise gate multiply added on
    // store). `kernels.gated_rmsnorm` (`INFR_NO_GATED_RMSNORM`, inverted) forces the split form
    // for A/B (default = fuse).
    let fuse_gated_rmsnorm = caps.gated_rmsnorm && ec.kernels.gated_rmsnorm;
    // `INFR_DELTA_STRIDED` (an experimental Vulkan decode knob) only where the backend reads the
    // strided q/k/v it asks for.
    let delta_strided_ok = ec.kernels.vulkan.delta_strided && be.deltanet_strided();

    // GPU embed gather (Op::EmbedGather, task #28): the host feeds token IDS (4 bytes each) and
    // the device gathers+dequantizes the embedding rows from the resident quantized table —
    // decode and prefill stop uploading f32 embedding rows entirely (a 512-token prefill chunk
    // was 4*n_embd*512 = ~8 MB of host-embedded f32; now it's 2 KB of ids). Tied-lm_head models
    // reuse the already-uploaded lm_head buffer (same tensor); untied models upload token_embd
    // once more (extra VRAM = its on-disk size). INFR_NO_GPU_EMBED forces the host path (A/B).
    let untied_lm = g.tensors().iter().any(|t| t.name == "output.weight");
    let gpu_embed = caps.embed_gather
        && c.n_embd.is_multiple_of(32)
        && g.tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .is_some_and(|t| infr_core::tensor::embed_gather_supported(t.dtype))
        && ec.spec.gpu_embed;
    // DeepSeek V4 hash-routed MoE: `build_graph` declares the token-id Input for its
    // `Op::GatherI32` selection gathers even when `gpu_embed` is false, so the decode loop uploads
    // the id and the binder binds it under this flag too. Mirrors `build_graph`'s own `hash_gather`
    // (which is per-SPAN; V4 is only ever built as the whole model, see the assert there).
    let hash_ids = c.deepseek4 && (0..c.n_layer).any(|l| c.is_hash_moe_layer(l));
    // gemma4-E2B: gather the per-layer TOKEN embedding rows on-device too (the same
    // Op::EmbedGather, table = per_layer_token_embd, scale = sqrt(npl)) — the last host-side
    // per-token gather. Costs the quantized table's on-disk size in VRAM (uploaded once);
    // unlocks the chained decode for E2B (its host ipl gather was the stale-rows blocker).
    let gpu_ple = gpu_embed
        && e2b
        && (c.n_layer * npl).is_multiple_of(32)
        && g.tensors()
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .is_some_and(|t| infr_core::tensor::embed_gather_supported(t.dtype));

    // KV cache dtype, chosen PER-SIDE (K and V independent, like llama's --cache-type-k /
    // --cache-type-v). The graph decl carries the dtype and the config is stable for the process,
    // so a warm session and its rebuilt graphs always agree. `crate::seam::kv_session_fmts` owns
    // every gate (backend support, row alignment, Metal's coupled clamp, the MLA rule), and the
    // placement estimates price through the same ladder, so the cache they reserve is this one.
    let (mut k_fmt, mut v_fmt) = crate::seam::kv_session_fmts(c, ec, be.name())?;

    // SWA ring KV: window layers allocate `min(want_ctx, window + ubatch)` rows and the backend
    // writes/reads position p at row `p % rows` (see `crate::seam::kv_rows_at` for the sizing and
    // the correctness argument, and `kv_ring_wanted` for the model/env gates). Requires the
    // backend's ring semantics (Vulkan + CPU; Metal indexes rows by position) and f16/q8 caches
    // on BOTH sides (the prepass formats keep full-context caches — documented scope gate).
    // Everything downstream (alloc, graph decl, rewind guard, fork/seed) derives from this ONE
    // flag; the env set is stable for the process, so warm sessions always recompute the same
    // value their buffers were sized with.
    let kv_ring = caps.kv_swa_ring
        && crate::seam::kv_ring_wanted(c, ec)
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(v_fmt, DType::F16 | DType::Q8_0);

    // DeepSeek V4's compressed tiers on a GPU backend. Their graph (`Op::GatherRows`,
    // `Op::CompressPool`, the compressor ring persisted through `Op::Copy` into an f32 Input, the
    // two-segment `Op::Attention`) is checked against llama.cpp on the CPU interpreter only; no GPU
    // backend has run it (plan 09 slice S9). Refused before the weight upload and the cache
    // allocation, unlike the tier refusals below, which sit after the upload on purpose so that
    // every tensor of a V4 file is validated first; this one does not depend on the tensors.
    if c.deepseek4 && be.name() != "cpu" {
        if let Some(l) = (0..c.n_layer).find(|&l| c.layer_compress_ratio(l) != 0) {
            return Err(anyhow!(
                "arch=deepseek4 (DeepSeek V4) layer {l} has compress_ratio {}: the compressed \
                 tiers run on the CPU backend only so far, and this is the {} backend. Select the \
                 CPU backend with `--dev cpu`, `INFR_DEV=cpu`, or `dev = \"cpu\"` under \
                 `[device]` in the config file. See docs/models/deepseek-v4.md § \"Status\".",
                c.layer_compress_ratio(l),
                be.name()
            ));
        }
    }

    // ── one-time session init: weights, KV cache, per-step IO (skipped when `state` is warm) ──
    let mut cold_reclamped = false;
    if state.is_none() {
        let init = InitCtx {
            be,
            bind_weight,
            g,
            c,
            ec,
            req,
            prebound,
            stable: &stable,
            want_ctx,
            k_fmt,
            v_fmt,
            kv_ring,
            ne,
            npl,
            e2b,
            gpu_embed,
            untied_lm,
            gpu_ple,
        };
        (cold_reclamped, k_fmt, v_fmt) = init_session(&init, state)?;
    }
    let SeamKv {
        weights,
        // The session-stable derivations are already read via the `stable` local above (cloned
        // from this same Arc, or freshly computed on the cold path).
        stable: _,
        kbufs,
        vbufs,
        cbufs,
        k_fmt: _,
        v_fmt: _,
        hidden_buf,
        pos_buf,
        ipl_buf,
        logits: host_logits,
        max_ctx,
        #[cfg(test)]
            kv_committed: _,
        #[cfg(test)]
            room_after_weights: _,
        #[cfg(test)]
            reclaimable_after_weights: _,
        #[cfg(test)]
            staging_ring: _,
        #[cfg(test)]
            room_after_load: _,
        #[cfg(test)]
            reclaimable_after_load: _,
        #[cfg(test)]
            heaps_after_load: _,
        #[cfg(test)]
            heaps_before_kv: _,
        #[cfg(test)]
            heaps_after_kv: _,
        cached,
        written_end,
        denoise_cache,
        self_cond_w,
        sc_embt,
        sc_ping,
        sc_ping_write,
        sc_temp_inv_buf,
        eb_plan,
        mtp_delta_ckpt,
        delta_snapshot_refused,
        // The env-derived local `kv_ring` above is this same value on every call (stable env),
        // so the struct field is only read by fork/seed (which have no backend caps at hand).
        kv_ring: _,
        // The chunk height this slot's rings were sized with — the one source the cache
        // declarations, the rewind guard and fork/seed all read.
        ubatch: ring_ubatch,
        // Plan 14 Q's safe-point promotion state: read at the end of the call, beside the
        // activation-reserve check below.
        moe_promotion,
    } = state.as_mut().expect("seam state just initialized");
    let ring_ubatch = *ring_ubatch;
    let SeamWeights {
        wbufs,
        wspecs,
        rf_buf,
        yff_buf,
        layer_has_epb,
    } = weights.as_ref();
    let max_ctx = *max_ctx;
    let bufs = SessionBufs {
        kbufs: &kbufs[..],
        vbufs: &vbufs[..],
        cbufs: &cbufs[..],
        wbufs: &wbufs[..],
        rf_buf,
        yff_buf,
        hidden_buf: hidden_buf.as_ref(),
        pos_buf: pos_buf.as_ref(),
        ipl_buf,
        host_logits,
    };
    // When cold init shrank the window below what the caller asked for — either against the live
    // free memory reported once the weights were resident (`reclamp_ctx_to_live_room`) or to the
    // model's faithful-context cap — trim the reply budget to the room actually allocated, just as
    // a session's `reply_budget` trims it on warm turns. A prompt that does not fit even with
    // `max_new == 0` still overflows below.
    let max_new = if cold_reclamped || c.faithful_ctx_limit() == Some(max_ctx) {
        crate::seam::model::reply_budget(max_new, max_ctx, prompt.len())
    } else {
        max_new
    };
    if prompt.len() + max_new + 1 > max_ctx {
        return Err(crate::ContextOverflow {
            prompt: prompt.len(),
            gen: max_new,
            max_ctx,
        }
        .into());
    }
    // Ordinary (non-denoise) generation needs a non-empty prompt (the `.min(prompt.len()-1)`
    // prefix-diff below would underflow on empty, and there'd be nothing to sample the first
    // token from), and every prompt id indexes the embedding table directly — range-check both
    // once here so an out-of-vocab id is a clean error, not an OOB slice panic. Denoise carries
    // no prompt (it validates its canvas separately below).
    if denoise_req.is_none() {
        if prompt.is_empty() {
            return Err(anyhow!("empty prompt: nothing to generate from"));
        }
        validate_token_ids(prompt, c.vocab)?;
    }
    // Phase-2 DiffusionGemma denoise: capture the prompt length BEFORE the ordinary prefix-diff
    // logic below runs (a denoise call's `prompt`/`max_new` are empty/0 — see `DenoiseReq`'s
    // caller — so `start`/`cached` are left untouched: the `if denoise_req.is_some()` guard just
    // below makes both a no-op). `P` for the denoise graph is this, NOT `start`.
    let denoise_p = cached.len();
    // The rings' geometry, for the rewind guard (`SwaRing::keeps`).
    let ring = SwaRing {
        max_ctx,
        window: c.swa_window,
        rows: (0..c.n_layer)
            .filter(|&l| kv_ring && c.is_swa_layer(l))
            .map(|l| crate::seam::kv_rows_at(c, l, max_ctx, true, ring_ubatch, be.kv_row_align()))
            .collect(),
    };
    let turn = Turn {
        cached,
        prompt,
        denoise: denoise_req.is_some(),
        unrewindable: c.has_unrewindable_state(),
        written_end: *written_end,
        snapshot: super::weights::delta_snapshot_len(mtp_delta_ckpt),
        ring: &ring,
    };
    let start = match session_start(turn) {
        Start::Reuse(start) => start,
        Start::Resume(p) => {
            let _gp = req.and_then(|r| r.gate_pass());
            // The slot describes nothing while the copy runs: a copy that fails after some layers
            // were restored leaves the state half snapshot, half live. With `cached` empty the next
            // turn zeroes instead of reusing it, and the snapshot — which a failed copy may also
            // have been read from mid-write — is dropped.
            cached.truncate(p);
            let kept = std::mem::take(cached);
            *written_end = 0;
            if let Err(e) =
                super::weights::restore_delta(be, &kbufs[..], &vbufs[..], mtp_delta_ckpt)
            {
                super::weights::invalidate_delta(mtp_delta_ckpt);
                return Err(e);
            }
            *cached = kept;
            *written_end = p;
            p
        }
        Start::Reset => {
            // Non-extending prompt (divergent / identical resend / first-ever call / empty
            // `cached`): the append-only recurrent state can't rewind to an arbitrary prefix, so
            // zero every recurrent layer's state and re-prefill from scratch. ALWAYS zero — a
            // stateful backend's warmup generation (CPU is a no-op, but Vulkan/Metal run a
            // throwaway "Hi") and `SeamKv::reset` both leave `cached` empty over dirty buffers.
            // `cached` is cleared first so a failed upload below cannot leave it claiming a
            // half-zeroed state.
            cached.clear();
            *written_end = 0;
            super::weights::invalidate_delta(mtp_delta_ckpt);
            zero_unrewindable_state(be, c, max_ctx, k_fmt, &kbufs[..], &vbufs[..], &cbufs[..])?;
            0
        }
    };
    // A rewind the SWA ring cannot serve (see `SwaRing::keeps`) falls back to a full re-prefill
    // (start = 0 — correctness over reuse; the full cache never hits this). Even a turn that
    // extends `cached` is checked. The recurrent-state arm above should never get here: it only
    // reuses a state whose `written_end` equals `cached.len()`, and then `SwaRing::keeps` holds
    // whenever `start` came from a ring that `cached` itself wrote. Should it ever, the state it
    // kept has consumed `start` tokens, so it is zeroed with the rest rather than read from 0.
    let start = if ring.keeps(start, *written_end) {
        start
    } else {
        debug_assert!(
            !c.has_unrewindable_state(),
            "the SWA ring refused a reuse the recurrent-state arm allowed"
        );
        if c.has_unrewindable_state() {
            cached.clear();
            *written_end = 0;
            super::weights::invalidate_delta(mtp_delta_ckpt);
            zero_unrewindable_state(be, c, max_ctx, k_fmt, &kbufs[..], &vbufs[..], &cbufs[..])?;
        }
        0
    };
    cached.truncate(start);
    // From position 0 every row is rewritten in order before anything reads it.
    if start == 0 {
        *written_end = 0;
    }
    // qwen35: every prefill step advances the DeltaNet state past `start`, and that cannot be
    // undone. What keeps an error return in between (a cancelled prefill, a failed submit) from
    // reusing that state is `written_end`: it is raised before each execute, so it ends up past
    // `cached.len()` and the reuse arm above refuses. Emptying `cached` until this call records
    // what it fed (the verify return and the teardown below) is a deliberate backstop to that.
    // The one effect of its own: with `cached` empty, the next call cannot take the
    // snapshot-resume arm either, so it re-prefills from zero rather than from the snapshot.
    if c.has_unrewindable_state() && denoise_req.is_none() {
        cached.clear();
    }

    // Sampling: greedy unless INFR_TEMP is set (the CLI sets chat defaults for run/serve; the
    // golden/parity tests pin INFR_TEMP=0 or leave it unset). Defined BEFORE `build_graph` — the
    // GPU-sampling ops bake the sampler config into the graph.
    let sampler = crate::sampling::Sampler::resolve(req, &ec.sampling);
    let rng = crate::sampling::resolve_seed(req, &ec.sampling);
    // OpenAI `logprobs`: the row must stay on the host after sampling, so both GPU sampling
    // shortcuts below are off for this request.
    let logprobs = req.and_then(|r| r.sampling().logprobs);
    // Repetition penalties and `logit_bias` (`infr serve`'s presence/frequency/repeat and
    // logit_bias request fields). `None` for every non-serve caller AND for any request that leaves
    // them at their neutral defaults — see `Penalties::resolve`. When active they must MUTATE the
    // logits row, so they force the host sampling path below (exactly like a grammar constraint
    // does).
    let mut penalties = crate::sampling::Penalties::resolve(req);
    if let Some(p) = penalties.as_mut() {
        // Seed `repeat_penalty` from the FULL prompt slice (including any cached prefix `start`
        // skipped), matching llama.cpp; OpenAI presence/frequency counts stay empty until decode.
        p.seed_prompt(prompt);
    }
    let penalize = penalties.is_some();
    // `infr bench`'s llama-bench workload: the ids each decode step feeds, in place of the
    // sampled ones (`RequestCtx::with_decode_feed`). A grammar forces the tokens it emits, which a
    // feed would override, so the two are never combined.
    let decode_feed = req.and_then(crate::sampling::RequestCtx::decode_feed);
    if let Some(feed) = decode_feed {
        check_decode_feed(feed, constraint.is_some(), max_new, c.vocab)?;
    }
    // GPU-resident greedy sampling (`Op::Argmax` appended to the decode graph): only the 4-byte
    // token id is read back per step — the [vocab] logits stay in VRAM (downloaded only for the
    // one-time `logits_out` hook). Grammar-constrained decodes need host logits every step
    // (llguidance masking). INFR_NO_GPU_ARGMAX forces the host path (A/B).
    let gpu_argmax = (sampler.temp <= 0.0 || sampler.top_k == 1)
        && constraint.is_none()
        && !penalize
        && logprobs.is_none()
        && ec.spec.gpu_argmax;
    // GPU-resident stochastic sampling (`Op::Sample`): temperature + top-k + top-p ON the device,
    // inverse-CDF'd with a host-drawn uniform uploaded as 4 bytes/token — the host consumes the
    // SAME xorshift stream as the host sampler (`next_uniform`), so the two paths are
    // distribution-identical. Gate mirrors the kernel bound (2..=SAMPLE_KMAX); top_k == 0
    // (full-vocab), a `min_p` cut (the kernel has none) and grammar-constrained decodes keep the
    // host path. `gpu_argmax` needs no such guard: min-p always keeps the top token.
    // INFR_NO_GPU_SAMPLE = A/B.
    let gpu_sample = !gpu_argmax
        && sampler.temp > 0.0
        && (2..=infr_vulkan::Recorder::SAMPLE_KMAX).contains(&sampler.top_k)
        && sampler.min_p <= 0.0
        && constraint.is_none()
        && !penalize
        && logprobs.is_none()
        && caps.gpu_sample
        && ec.spec.gpu_sample;

    // DeepSeek V4: every tier emits (hyper-connections, MQA attention with sinks and the grouped
    // output projection, the HCA and CSA compressors with the CSA tier's lightning indexer and the
    // two-segment attention, MoE with the per-layer SwiGLU clamp under EITHER routing — the router
    // bias, or the `ffn_gate_tid2eid` hash table); a compressed layer on a GPU is refused above.
    // What is left below is the shape facts the emit assumes, refused by name rather than run into
    // plausible wrong numbers. Placed after the weight upload on purpose, exactly as the deepseek32
    // slice was: a `deepseek4` GGUF still gets every tensor it declares validated end to end. See
    // docs/models/deepseek-v4.md § "The compressed tiers in the emit".
    if c.deepseek4 {
        // The lightning indexer of a ratio-4 layer ropes the same `rope_dim` tail of its heads as
        // every other head of the layer (`build_lid_top_k`'s `n_rot()`), so its key must be at
        // least that wide. (`Config::from_gguf` refuses a zero head count, key width or top_k.)
        if let Some(l) = (0..c.n_layer).find(|&l| c.layer_compress_ratio(l) == 4) {
            if c.indexer_head_size < c.rope_dim {
                return Err(anyhow!(
                    "arch=deepseek4 (DeepSeek V4) layer {l} has compress_ratio 4, but the \
                     lightning indexer's attention.indexer.key_length {} is narrower than \
                     rope.dimension_count {}, the tail every head of a compressed layer ropes.",
                    c.indexer_head_size,
                    c.rope_dim,
                ));
            }
        }
        // Hash-routed layers: `Op::GatherI32` reads the token's row of `ffn_gate_tid2eid` and
        // `Op::MoeFfn::expert_ids` runs those experts. Its `[n_used, vocab]` shape is pinned in
        // `wshape.rs` during `wload`; a hash-routed dense layer never enters the MoE `wload` arm,
        // so refuse it here.
        for l in (0..c.n_layer).filter(|&l| c.is_hash_moe_layer(l)) {
            if !c.is_moe_layer(l) {
                return Err(anyhow!(
                    "arch=deepseek4 (DeepSeek V4) layer {l} is hash-routed but is not a MoE layer, \
                     so its `blk.{l}.ffn_gate_tid2eid` selection has no expert bank to select from"
                ));
            }
        }
        // The hyper-connection shape every backend's fixed-size per-token scratch is built for.
        // `Op::HyperConnectMix` asserts both on the host; catching them here names the GGUF key.
        if c.hc_mult == 0 || c.hc_mult > infr_core::graph::HYPER_CONNECT_MAX_MULT as usize {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.count = {} is outside 1..={} — every \
                 backend holds a token's whole hc x hc Sinkhorn matrix in a fixed-size array.",
                c.hc_mult,
                infr_core::graph::HYPER_CONNECT_MAX_MULT,
            ));
        }
        if c.hc_sinkhorn_iters == 0 {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.sinkhorn_iterations = 0 — the \
                 reference's loop still runs one normalisation over `src` at 0, a shape no config \
                 asks for and one no backend here reproduces."
            ));
        }
        // The `[nope | rope]` head split the three rope sites slice out.
        if c.rope_dim > c.head_dim {
            return Err(anyhow!(
                "arch=deepseek4: rope.dimension_count {} exceeds attention.key_length {} — V4's \
                 head is [nope | rope] with the rotated dims LAST, so the rope width cannot exceed \
                 the head.",
                c.rope_dim,
                c.head_dim,
            ));
        }
        // The grouped output projection's two divisibility facts, both of which would otherwise
        // surface as a wrong `w_off` rather than an error.
        if c.o_group_count == 0 || !(nh * c.head_dim).is_multiple_of(c.o_group_count) {
            return Err(anyhow!(
                "arch=deepseek4: attention.output_group_count {} must divide n_head*key_length {}",
                c.o_group_count,
                nh * c.head_dim,
            ));
        }
    }
    let build = BuildCx {
        c,
        e2b,
        ne,
        nh,
        npl,
        nff,
        max_qrow,
        max_kvrow,
        mla_qrow,
        mla_key_len,
        gemma,
        gemma4,
        act,
        max_ctx,
        kv_ring,
        ring_ubatch,
        be,
        k_fmt,
        v_fmt,
        rf_buf,
        yff_buf,
        gpu_ple,
        wspecs,
        layer_has_epb,
        has_wv,
        has_wk,
        has_k_norm,
        fuse_qkv,
        fuse_gu,
        gpu_embed,
        untied_lm,
        delta_strided_ok,
        fuse_gated_rmsnorm,
        out_scale,
        dec_out_scale,
        route_ask,
        sampler,
    };

    // ── Phase-2 DiffusionGemma canvas denoise (see `DenoiseReq`'s doc) ───────────────────────
    // ONE forward over the C canvas rows, reusing the session's already-prefilled prompt KV
    // (rows 0..P, P = `denoise_p`). Mirrors the VERIFY early-return below (batched multi-row
    // forward, LM head on every row) but with the canvas embedding/mask/decoder-scalar wiring.
    if let Some(req) = denoise_req {
        return denoise_forward(DenoiseCtx {
            be,
            c,
            ec,
            g,
            token_embd,
            req,
            denoise_p,
            max_ctx,
            gemma,
            ne,
            bufs,
            written_end,
            denoise_cache,
            self_cond_w,
            sc_embt,
            sc_ping,
            sc_ping_write,
            sc_temp_inv_buf,
            eb_plan,
            build: &build,
        });
    }

    // ── speculative VERIFY ──────────────────────────────────────────────────────────
    // One batched forward over the un-cached suffix with the LM head on EVERY row: returns
    // [m, vocab] logits (the distribution after each suffix token) and generates nothing.
    // The suffix-prefill contract doubles as the accept/rollback mechanism: the caller
    // truncates its committed token list and the next call's prefix diff overwrites the
    // stale KV rows. Dense non-E2B models only (mirrors the batched-prefill guard).
    if let Some(out_logits) = verify {
        return verify_forward(VerifyCtx {
            be,
            c,
            ec,
            caps: &caps,
            token_embd,
            ple,
            prompt,
            start,
            gemma,
            ne,
            constraint,
            out_logits,
            verify_ids,
            h_out,
            bufs,
            cached,
            written_end,
            build: &build,
        });
    }

    drive(Drive {
        be,
        c,
        ec,
        caps,
        g,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        start,
        req,
        constraint,
        logits_out,
        h_out,
        prefill_logits,
        route,
        route_ask,
        moe_batched_ok,
        gpu_embed,
        gpu_ple,
        hash_ids,
        gemma,
        e2b,
        ne,
        max_ctx,
        kv_ring,
        ring_ubatch,
        k_fmt,
        v_fmt,
        bufs,
        cached,
        written_end,
        delta_snapshot_refused,
        mtp_delta_ckpt,
        moe_promotion,
        sampler,
        rng,
        penalties,
        decode_feed,
        logprobs,
        gpu_argmax,
        gpu_sample,
        build: &build,
    })
}

/// What every mixer's emit reads of the graph being built: the model, the batch, the tensors the
/// mixers share, and the layer being emitted.
#[derive(Clone, Copy)]
struct MixerCtx<'a> {
    c: &'a Config,
    batch: usize,
    start_pos: usize,
    ne: usize,
    nh: usize,
    eps: f32,
    hn: TensorId,
    sub: TensorId,
    q: TensorId,
    q16: TensorId,
    attn: TensorId,
    positions: TensorId,
    yarn_ff: Option<TensorId>,
    k_cache: &'a [TensorId],
    v_cache: &'a [TensorId],
    l: usize,
    mix_x: TensorId,
    theta: f32,
    mask: AttnMask,
    hadamard: &'a Option<crate::hadamard::HadamardOps>,
    hfold: &'a dyn Fn(Site) -> bool,
    lfm_scratch: Option<(TensorId, TensorId, TensorId)>,
}

/// How a generation that ended on an EMPTY constrained step ended, as `(natural_stop,
/// grammar_stuck)` for [`GenStats`]: a legal end is a stop, a dead-end grammar is its own outcome,
/// and a spent budget is neither, so the caller reads it as a cut (`length`) rather than a stop.
fn empty_step_outcome(end: crate::grammar::StepEnd) -> (bool, bool) {
    use crate::grammar::StepEnd;
    match end {
        StepEnd::Complete => (true, false),
        StepEnd::Stuck => (false, true),
        StepEnd::NoBudget | StepEnd::Open => (false, false),
    }
}

/// Whether `c`'s record-once decode plan, built at position 0 with one row, holds every op its
/// later steps run, so that a backend asked to replay it can judge them all. A model with an
/// attention temperature (`Config::attn_temp_scale`) fails this: the runner emits `Op::AttnTemp`
/// only once a position reaches `Config::attn_temp_floor_scale`, so the position-0 plan never holds
/// it, and the replay refusals Vulkan and Metal have for that op (its position is baked in) would
/// never see it. Such a model decodes on the per-token rebuild, which bakes each step's position.
fn replay_plan_covers_every_step(c: &Config) -> bool {
    c.attn_temp_scale == 0.0
}

/// Test hook: lets `generate_dense_backend` build a replay plan its mirror gate would skip
/// (`mirror_admits`), so a test can show the backend's own `decode_replay_ready` is what keeps a
/// plan the backend will not replay off the decode loop. Always `false` outside this crate's
/// unit tests.
#[cfg(test)]
fn replay_mirror_bypassed() -> bool {
    tests::REPLAY_MIRROR_BYPASS.with(std::cell::Cell::get)
}

/// See the `cfg(test)` twin: no build outside the unit tests can bypass the gate.
#[cfg(not(test))]
fn replay_mirror_bypassed() -> bool {
    false
}

/// Seed one per-token decode step's sampling uniform `u` into the host mirror of the `Op::Sample`
/// uniform ring, for the step at `pos`. It goes to both slots a sampler may read: `pos & 63`, which
/// a recorded replay indexes by the live position, and slot 0, which a static walk reads. Which of
/// the two runs is the backend's own decision, not this loop's `dyn_replay`: on Metal the plan built
/// for replay is either replayed from its tape or walked statically with live positions
/// (`Backend::decode_replay_ready` accepts both), and a plan built per token is recorded on its own
/// execute when its shape allows, a run that samples through the dynamic-position kernel.
fn seed_step_uniform(ring: &mut [f32; 64], pos: usize, u: f32) {
    ring[pos & 63] = u;
    ring[0] = u;
}

/// Reorder each head's first `rd` rows from NEOX (rotate-half) order into NORM (interleaved)
/// order: `new[2p] = old[p]`, `new[2p + 1] = old[p + rd/2]`, with dims `rd..hd` unchanged.
fn permute_neox_rows(
    src: &[u8],
    heads: usize,
    hd: usize,
    rd: usize,
    row_b: usize,
) -> AResult<Vec<u8>> {
    if rd > hd {
        return Err(anyhow!(
            "NEOX row permute: rope_dim ({rd}) exceeds head_dim ({hd})"
        ));
    }
    if !rd.is_multiple_of(2) {
        return Err(anyhow!("NEOX row permute: rope_dim ({rd}) must be even"));
    }
    let expected = heads
        .checked_mul(hd)
        .and_then(|rows| rows.checked_mul(row_b))
        .ok_or_else(|| anyhow!("NEOX row permute: byte size overflow"))?;
    if src.len() != expected {
        return Err(anyhow!(
            "NEOX row permute: source buffer is {} bytes, expected {expected} \
             (heads={heads} * head_dim={hd} * row_bytes={row_b})",
            src.len()
        ));
    }
    let mut out = vec![0u8; src.len()];
    for h in 0..heads {
        for j in 0..hd {
            let sj = if j < rd {
                if j % 2 == 0 {
                    j / 2
                } else {
                    j / 2 + rd / 2
                }
            } else {
                j
            };
            let (d, s) = ((h * hd + j) * row_b, (h * hd + sj) * row_b);
            out[d..d + row_b].copy_from_slice(&src[s..s + row_b]);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "runner/runner_tests/mod.rs"]
mod tests;
