//! Backend-generic dense decode runner: builds the agnostic decode [`infr_core::graph::Graph`]
//! per token/batch and drives it through a [`Backend`]. `generate_dense_backend` is the single
//! forward every entry point in `super` (CPU/Vulkan/Metal, one-shot/session/verify/denoise)
//! funnels through.
//!
//! This file settles what one call runs with and hands it on. Its modules: `session_init` (the
//! cold init), `setup` (what the call runs with: dimensions, decode inputs, reply budget,
//! sampling), `session_start` and `slot_start` (where a turn starts in its slot, and bringing the
//! slot there), `refusals` (DeepSeek V4 shapes refused by name), `weight_order` (the weight
//! upload and the handles declared over it), `build` (the graph builder), `scratch` (its scratch
//! tensors), `layer` (one layer of the stack), `attention`, `deltanet`, `shortconv`, `mla` and
//! `dsv4` (each mixer's ops), `prologue` and `tail` (before and after the layer stack), `ffn` (a
//! layer's FFN), `handles` (what a driver binds to a built graph), `verify` and `denoise` (the two
//! one-forward calls), `prefill` (the batched prefill) and `decode` (the decode loop around it).
use super::BindWeight;
use super::ForwardJob;
use super::routing::RouteAsk;
use super::weights::{SeamKv, SeamWeights, SessionStable};
use crate::hadamard::Site;
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{Result as AResult, anyhow};
use build::BuildCx;
use decode::{Drive, drive};
pub(super) use denoise::canvas_in_graph;
pub(super) use denoise::device_step_loop;
pub(super) use denoise::prepare_denoise;
use denoise::{DenoiseCtx, denoise_forward};
pub(super) use drafter::scatter_d2t_logits;

/// Expand truncated `[rows * out_vocab]` logits (`moshi` with `n_vocab_out < vocab`) into
/// `[rows * vocab]` rows padded with `-inf` for trailing input-only tokens.
pub(super) fn pad_neg_inf_logits(
    raw: &[f32],
    dst: &mut [f32],
    out_vocab: usize,
    vocab: usize,
    rows: usize,
) {
    debug_assert_eq!(raw.len(), rows * out_vocab);
    debug_assert_eq!(dst.len(), rows * vocab);
    for r in 0..rows {
        let src = &raw[r * out_vocab..(r + 1) * out_vocab];
        let row = &mut dst[r * vocab..(r + 1) * vocab];
        row[..out_vocab].copy_from_slice(src);
        row[out_vocab..].fill(f32::NEG_INFINITY);
    }
}
pub use build::apply_weight_scales;
pub use drafter::{
    DflashCpuSession, DflashDraftOutput, DflashSession, Eagle3CpuSession, Eagle3Session,
    Eagle3StepOutput, Gemma4AssistantCpuSession, Gemma4AssistantSession, Gemma4AssistantStepOutput,
};
use embed_non_causal::{EmbedNonCausalCtx, embed_non_causal};
pub(super) use handles::DecodeHandles;
pub(in crate::seam) use handles::LayerSlice;
use handles::{SessionBufs, bind_layer_io, upload_step_inputs};
use infr_core::WeightSource;
use infr_core::backend::Backend;
use infr_core::graph::AttnMask;
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_gguf::Gguf;
#[cfg(test)]
use prefill::effective_prefill_ubatch;
use refusals::{refuse_dsv4_compressed_on_gpu, refuse_dsv4_shapes};
pub use refusals::{refuse_unimplemented_arch, refuse_unimplemented_arch_on};
use session_init::{InitCtx, init_session, session_stable};
use setup::{HostFeed, ModelDims, Sampling, host_feed, model_dims, reply_room, settle_sampling};
#[cfg(vulkan_backend)]
pub(super) use setup::{
    gpu_embed_active, gpu_embed_active_tensors, gpu_ple_active, gpu_ple_active_tensors,
};
use slot_start::{SlotStartCtx, settle_start};
use text_diffusion::{TextDiffusionCtx, text_diffusion_forward};
use verify::{VerifyCtx, verify_forward};
#[cfg(test)]
use weight_order::permute_neox_rows;
pub use weight_order::read_scalar_weight_scale;
pub use weight_order::{is_norm_weight, widen_to_f32_bytes};

mod attention;
mod build;
mod decode;
mod deltanet;
mod denoise;
mod denoise_sc;
mod drafter;
mod dsv4;
mod embed;
mod embed_non_causal;
mod ffn;
mod gemma3n;
mod handles;
mod kpool;
mod layer;
mod mamba2;
mod mla;
mod msa;
mod prefill;
mod prologue;
mod qsa;
mod refusals;
mod scratch;
mod session_init;
mod session_start;
mod setup;
mod shortconv;
pub(super) mod slot_start;
mod tail;
mod text_diffusion;
mod verify;
mod weight_order;

/// A flat f32 tensor of `n` elements.
fn f32d(n: usize) -> TensorDesc {
    TensorDesc::new(vec![n], DType::F32)
}

/// An activation tensor of `rows` rows of `cols` elements: 2-D `[rows, cols]` for prefill
/// (`rows > 1`) so row-major padding applies to `rows` rather than `rows * cols`, and 1-D
/// `[cols]` for single-row decode (`rows <= 1`) so decode does not pad to 64 rows.
fn row_2d(rows: usize, cols: usize, dt: DType) -> TensorDesc {
    let shape = if rows > 1 {
        vec![rows, cols]
    } else {
        vec![cols]
    };
    TensorDesc::new(shape, dt)
}

/// [`row_2d`] in `F32`.
fn f32_2d(rows: usize, cols: usize) -> TensorDesc {
    row_2d(rows, cols, DType::F32)
}

/// [`row_2d`] in `F16`.
fn f16_2d(rows: usize, cols: usize) -> TensorDesc {
    row_2d(rows, cols, DType::F16)
}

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
pub(super) fn fuse_gu_decision_of(
    combined_gu: bool,
    tensors: &[infr_core::TensorInfo],
    c: &Config,
) -> bool {
    combined_gu
        && !c.gemma3n
        && !tensors.iter().any(|t| {
            t.name.ends_with(".ffn_gate.bias")
                || t.name.ends_with(".ffn_up.bias")
                || t.name.ends_with(".ffn_gate.scale")
                || t.name.ends_with(".ffn_up.scale")
        })
        && (0..c.n_layer).all(|l| {
            let probe = if c.kokoro { 0 } else { l };
            let dt = |s: &str| {
                let name = format!("blk.{probe}.{s}");
                tensors.iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            dt("ffn_gate.weight").is_some() && dt("ffn_gate.weight") == dt("ffn_up.weight")
        })
}

pub fn fuse_gu_decision(combined_gu: bool, g: &Gguf, c: &Config) -> bool {
    fuse_gu_decision_of(combined_gu, g.tensors(), c)
}

/// Combined shared-expert gate+up upload decision (one `[2*sff, ne]` weight read by one
/// `Op::Linear` + `Op::GatedActFused`, instead of two Linears + `Op::GatedAct`). Mirrors
/// [`fuse_gu_decision`] for the MoE shared expert's `ffn_{gate,up}_shexp.weight`, which
/// pure-MoE archs (qwen35moe, llama4) carry instead of a dense `ffn_gate.weight`. Requires the
/// backend's `combined_gu`, `Config::shexp_ff > 0`, and every MoE layer's shared-expert gate and
/// up to exist in one dtype (each layer's concat is one tensor). Requires at least one MoE layer
/// so an empty scan cannot pass vacuously.
pub(super) fn shexp_wgu_decision_of(
    combined_gu: bool,
    tensors: &[infr_core::TensorInfo],
    c: &Config,
) -> bool {
    let moe_layers = || (0..c.n_layer).filter(|&l| c.is_moe_layer(l));
    combined_gu
        && c.shexp_ff > 0
        && !tensors.iter().any(|t| {
            t.name.ends_with(".ffn_gate_shexp.scale") || t.name.ends_with(".ffn_up_shexp.scale")
        })
        && moe_layers().next().is_some()
        && moe_layers().all(|l| {
            let dt = |s: &str| {
                let name = format!("blk.{l}.{s}");
                tensors.iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            let gate = dt("ffn_gate_shexp.weight");
            gate.is_some() && gate == dt("ffn_up_shexp.weight")
        })
}

pub fn shexp_wgu_decision(combined_gu: bool, g: &Gguf, c: &Config) -> bool {
    shexp_wgu_decision_of(combined_gu, g.tensors(), c)
}

/// Combined QKV upload decision (one wide prefill GEMM; decode keeps three offset GEMVs via
/// `Op::Linear.w_off`). Needs every layer to own all three projections in ONE native-supported
/// dtype, uniform dims, and a backend that opted into combined weights — mixed-precision GGUFs
/// (llama.cpp's Q4_K_M bumps attn_v to Q6_K on alternating layers) fail the uniform-dtype gate
/// and keep the split form. `kernels.qkv_fuse` off (`INFR_QKV_FUSE=0`) forces the split form
/// for A/B. Shared with the seam's dense-streaming plan — see [`fuse_gu_decision`].
pub(super) fn fuse_qkv_decision_of(
    combined_gu: bool,
    tensors: &[infr_core::TensorInfo],
    c: &Config,
    ec: &EngineConfig,
) -> bool {
    combined_gu
        && !c.nemotron_h
        && !c.eagle3
        && !c.gemma4_assistant
        && ec.kernels.qkv_fuse
        && !tensors.iter().any(|t| {
            t.name.ends_with(".attn_q.scale")
                || t.name.ends_with(".attn_k.scale")
                || t.name.ends_with(".attn_v.scale")
        })
        && (0..c.n_layer).all(|l| {
            let probe = if c.kokoro { 0 } else { l };
            let dt = |s: &str| {
                let name = format!("blk.{probe}.{s}");
                tensors.iter().find(|t| t.name == name).map(|t| t.dtype)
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
                && c.layer_n_head(l) == c.n_head
                && c.has_own_kv(l)
        })
}

pub fn fuse_qkv_decision(combined_gu: bool, g: &Gguf, c: &Config, ec: &EngineConfig) -> bool {
    fuse_qkv_decision_of(combined_gu, g.tensors(), c, ec)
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
pub(super) fn refuse_rope_past_angle_limit(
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

/// [`generate_dense_backend_bound`], with the same arguments: a pass-through for callers that name
/// the function without the `_bound` suffix.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_dense_backend(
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
pub struct PrefillTap {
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
pub enum TapRows {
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
            Self::All => m,
            Self::LastOfChunk => 1,
            Self::From(p) => (start + m).saturating_sub(p).min(m),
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
///
/// Left whole: it is the list of the call's steps, each settling values the later ones read, and
/// the slot it borrows apart is held until the last of them, so a part taken out would need most
/// of those values as arguments.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the run, handed on to the runner"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_dense_backend_bound(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    // The ENGINE configuration this whole forward reads its knobs from — `kv.*`, `spec.*`,
    // `sampling.*`, `device.ubatch*`, `kernels.{qkv_fuse,gated_rmsnorm}` and the `prof.*`
    // diagnostics. BORROWED for the call: every value it feeds is hoisted into a local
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
        h_fed,
        decoded_rows,
        denoise_req,
        req,
        prefill_logits,
        route,
        embed,
        layer_taps,
        shared_kv_tap,
    }: ForwardJob<'_, '_>,
) -> AResult<(Vec<u32>, GenStats)> {
    let c = cfg;
    refuse_unimplemented_arch_on(c, be.name())?;
    if c.eagle3 {
        return Err(anyhow!(
            "arch=eagle3 requires target hidden states (`ctx_other`); use `SeamModel::eagle3_cpu_session`"
        ));
    }
    if c.gemma4_assistant {
        return Err(anyhow!(
            "arch=gemma4-assistant requires target embeddings and shared target KV caches (`ctx_other`); use `SeamModel::gemma4_assistant_cpu_session`"
        ));
    }
    if c.is_embedding_only() && embed.is_none() {
        let arch = if c.modern_bert {
            crate::arch::MODERN_BERT
        } else if c.kokoro {
            crate::arch::KOKORO
        } else if c.jina_bert_v2 {
            crate::arch::JINA_BERT_V2
        } else if c.jina_bert_v3 {
            crate::arch::JINA_BERT_V3
        } else if c.nomic_bert_moe {
            crate::arch::NOMIC_BERT_MOE
        } else if c.nomic_bert {
            crate::arch::NOMIC_BERT
        } else if c.gemma_embedding2 {
            crate::arch::GEMMA_EMBEDDING2
        } else if c.gemma_embedding {
            crate::arch::GEMMA_EMBEDDING
        } else {
            crate::arch::LLAMA_EMBED
        };
        return Err(anyhow!(
            "arch={arch} is an embedding-only encoder without an LM head"
        ));
    }
    if let Some(tap) = embed.as_ref() {
        if c.diffusion_gemma || c.is_text_diffusion() {
            return Err(crate::EmbeddingsUnsupported(
                "embeddings are not supported on diffusion models".into(),
            )
            .into());
        }
        if matches!(
            tap.pooling,
            crate::PoolingType::None | crate::PoolingType::Rank
        ) {
            return Err(crate::EmbeddingsUnsupported(format!(
                "embedding pooling_type {:?} is not supported",
                tap.pooling
            ))
            .into());
        }
        if verify.is_some()
            || denoise_req.is_some()
            || constraint.is_some()
            || logits_out.is_some()
            || h_out.is_some()
            || h_fed.is_some()
            || prefill_logits.is_some()
            || route.is_some()
            || layer_taps.is_some()
            || shared_kv_tap.is_some()
        {
            return Err(anyhow!(
                "embedding extraction cannot be combined with generation hooks"
            ));
        }
    }
    if h_fed.is_some() && (verify.is_some() || denoise_req.is_some()) {
        return Err(anyhow!(
            "h_fed reads the prompt's prefill, which a verify or denoise forward does not run"
        ));
    }
    let route_ask = route.as_deref().map(|t| RouteAsk {
        forced: t.forced.is_some(),
        scores: t.scores,
    });
    if route_ask.is_some() && verify.is_some() {
        return Err(anyhow!(
            "the routing tap does not cover an MTP verify forward"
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
        crate::seam::pin_model_chunk_cap(c, g, be);
    }
    let ModelDims {
        ne,
        nh,
        max_kvrow,
        max_qrow,
        mla_key_len,
        mla_qrow,
        nff,
        gemma4,
        act,
        e2b,
        npl,
    } = model_dims(c);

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
    let has_q_norm = &stable.has_q_norm;
    let has_k_norm = &stable.has_k_norm;
    let has_q_norm_b = &stable.has_q_norm_b;
    let has_k_norm_b = &stable.has_k_norm_b;
    let has_layer0_attn_norm = stable.has_layer0_attn_norm;
    let has_attn_norm_2 = &stable.has_attn_norm_2;
    let has_attn_post_norm = &stable.has_attn_post_norm;
    let has_ffn_post_norm = &stable.has_ffn_post_norm;
    let has_tok_embd = stable.has_tok_embd;
    let has_lm_head = stable.has_lm_head;
    let has_tok_norm = stable.has_tok_norm;
    let d2t = stable.d2t.as_deref();
    let has_ffn_gate = &stable.has_ffn_gate;
    let has_fused_ffn_up = &stable.has_fused_ffn_up;
    let has_sinks = &stable.has_sinks;
    let has_disk_wqkv = &stable.has_disk_wqkv;
    let has_attn_gate = &stable.has_attn_gate;
    let has_ssm_conv_bias = &stable.has_ssm_conv_bias;
    let has_ssm_norm = &stable.has_ssm_norm;
    let has_attn_out_bias = &stable.has_attn_out_bias;
    let has_ffn_gate_bias = &stable.has_ffn_gate_bias;
    let has_ffn_up_bias = &stable.has_ffn_up_bias;
    let has_ffn_down_bias = &stable.has_ffn_down_bias;
    let has_latent_moe = &stable.has_latent_moe;
    let has_routed_norm = &stable.has_routed_norm;
    let has_ungated_exps = &stable.has_ungated_exps;
    let has_type_embd = stable.has_type_embd;
    let out_scale = &stable.out_scale;
    let dec_out_scale = &stable.dec_out_scale;
    let fuse_gu = stable.fuse_gu;
    let fuse_qkv = stable.fuse_qkv;
    let moe_batched_ok = stable.moe_batched_ok;
    let shexp_wgu = stable.shexp_wgu;

    // qwen35 DeltaNet silu-gated RMSNorm fusion (decode op fusion): QkNorm's per-head
    // rmsnorm write is immediately read-after-write by the z-gate GatedAct — a real barrier on
    // backends that track hazards (Vulkan). `Op::GatedRmsNorm` collapses the pair into one
    // dispatch with bit-identical math (same reduction, elementwise gate multiply added on
    // store). `kernels.gated_rmsnorm` off (`INFR_GATED_RMSNORM=0`) forces the split form
    // for A/B (default = fuse).
    let fuse_gated_rmsnorm = caps.gated_rmsnorm && ec.kernels.gated_rmsnorm;
    // `INFR_DELTA_STRIDED` (an experimental knob) only where the backend reads the strided
    // q/k/v it asks for.
    let delta_strided_ok = ec.kernels.vulkan.delta_strided && be.deltanet_strided();

    let HostFeed {
        untied_lm,
        gpu_embed,
        hash_ids,
        gpu_ple,
    } = host_feed(c, ec, g, &caps, e2b, npl);

    // KV cache dtype, chosen PER-SIDE (K and V independent, like llama's --cache-type-k /
    // --cache-type-v). The graph decl carries the dtype and the config is stable for the process,
    // so a warm session and its rebuilt graphs always agree. `crate::seam::kv_session_fmts` owns
    // every gate (backend support, row alignment, Metal's coupled clamp, the MLA rule), and the
    // placement estimates price through the same ladder, so the cache they reserve is this one.
    let (mut k_fmt, mut v_fmt) = crate::seam::kv_session_fmts(c, ec, be.name())?;
    let kv_fused_attn_ok =
        matches!(k_fmt, DType::F16 | DType::Q8_0) && matches!(v_fmt, DType::F16 | DType::Q8_0);
    let attn_strided_ok = be.attn_strided() && kv_fused_attn_ok;
    let attn_bias_ok = be.rope_kv_bias() && kv_fused_attn_ok;

    // SWA ring KV: window layers allocate `min(want_ctx, window + ubatch)` rows and the backend
    // writes/reads position p at row `p % rows` (see `crate::seam::kv_rows_at` for the sizing and
    // the correctness argument, and `kv_ring_wanted` for the model/env gates). Requires the
    // backend's ring semantics (Vulkan + CPU; Metal indexes rows by position) and f16/q8 caches
    // on BOTH sides (the prepass formats keep full-context caches — documented scope gate).
    // Everything downstream (alloc, graph decl, rewind guard, fork/seed) derives from this ONE
    // flag; the env set is stable for the process, so warm sessions always recompute the same
    // value their buffers were sized with.
    let kv_ring = caps.kv_swa_ring && crate::seam::kv_ring_for(c, ec, k_fmt, v_fmt);

    refuse_dsv4_compressed_on_gpu(be, c)?;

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
        q4_ple_buf,
        q4_ple_state,
        dsv41_engram_buf,
        engram_valid_buf,
        logits: host_logits,
        max_ctx,
        #[cfg(all(test, vulkan_backend))]
            kv_committed: _,
        #[cfg(all(test, vulkan_backend))]
            room_after_weights: _,
        #[cfg(all(test, vulkan_backend))]
            reclaimable_after_weights: _,
        #[cfg(all(test, vulkan_backend))]
            staging_ring: _,
        #[cfg(all(test, vulkan_backend))]
            room_after_load: _,
        #[cfg(all(test, vulkan_backend))]
            reclaimable_after_load: _,
        #[cfg(all(test, vulkan_backend))]
            heaps_after_load: _,
        #[cfg(all(test, vulkan_backend))]
            heaps_before_kv: _,
        #[cfg(all(test, vulkan_backend))]
            heaps_after_kv: _,
        cached,
        written_end,
        denoise_cache,
        #[cfg(test)]
        denoise_plan_builds,
        self_cond_w,
        sc_embt,
        sc_sparse_emb,
        sc_ping,
        sc_ping_write,
        sc_ping_valid,
        sc_temp_inv_buf,
        eb_bufs,
        mtp_delta_ckpt,
        delta_snapshot_refused,
        // The env-derived local `kv_ring` above is this same value on every call (stable env),
        // so the struct field is only read by fork/seed (which have no backend caps at hand).
        kv_ring: _,
        // The chunk height this slot's rings were sized with — the one source the cache
        // declarations, the rewind guard and fork/seed all read.
        ubatch: ring_ubatch,
        // The safe-point MoE promotion state: read at the end of the call, in `drive`
        // (`decode.rs`), beside the activation-reserve check.
        moe_promotion,
    } = state.as_mut().expect("seam state just initialized");
    let ring_ubatch = *ring_ubatch;
    let SeamWeights {
        wbufs,
        wspecs,
        rf_buf,
        yff_buf,
        layer_has_epb,
        layout,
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
        q4_ple_buf,
        q4_ple_state,
        dsv41_engram_buf,
        engram_valid_buf,
        host_logits,
    };
    let max_new = reply_room(
        c,
        prompt,
        max_new,
        max_ctx,
        cold_reclamped,
        denoise_req.is_some(),
    )?;
    // DiffusionGemma denoise: capture the prompt length BEFORE the ordinary prefix-diff
    // logic below runs (a denoise call's `prompt`/`max_new` are empty/0 — see `DenoiseReq`'s
    // caller — so `start`/`cached` are left untouched: the denoise guards in `session_start` and
    // `settle_start` make both a no-op). `P` for the denoise graph is this, NOT `start`.
    let denoise_p = cached.len();
    // Mean, Cls, and non-causal encoders need hidden states over the whole prompt starting at
    // position 0, so do not skip a cached prefix on those modes.
    if embed
        .as_ref()
        .is_some_and(|e| e.pooling != crate::PoolingType::Last || c.non_causal)
        || c.is_text_diffusion()
    {
        cached.clear();
        *written_end = 0;
        *sc_ping_valid = false;
        crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
    }
    let start = settle_start(SlotStartCtx {
        be,
        c,
        req,
        prompt,
        denoise_req: &denoise_req,
        max_ctx,
        kv_ring,
        ring_ubatch,
        k_fmt,
        kbufs: bufs.kbufs,
        vbufs: bufs.vbufs,
        cbufs: bufs.cbufs,
        q4_ple_state: bufs.q4_ple_state,
        cached: &mut *cached,
        written_end: &mut *written_end,
        mtp_delta_ckpt: &mut *mtp_delta_ckpt,
    })?;
    if denoise_req.is_none() && start < denoise_p {
        *sc_ping_valid = false;
    }

    let Sampling {
        sampler,
        rng,
        logprobs,
        penalties,
        gpu_penalties,
        decode_feed,
        gpu_argmax,
        gpu_sample,
    } = settle_sampling(c, ec, &caps, req, prompt, max_new, constraint.is_some())?;

    refuse_dsv4_shapes(c, nh)?;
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
        layout,
        layer_has_epb,
        has_wv,
        has_wk,
        has_q_norm,
        has_k_norm,
        has_q_norm_b,
        has_k_norm_b,
        has_layer0_attn_norm,
        has_attn_norm_2,
        has_attn_post_norm,
        has_ffn_post_norm,
        has_tok_embd,
        has_lm_head,
        has_tok_norm,
        has_ffn_gate,
        has_fused_ffn_up,
        has_sinks,
        has_disk_wqkv,
        has_attn_gate,
        has_ssm_conv_bias,
        has_ssm_norm,
        has_attn_out_bias,
        has_ffn_gate_bias,
        has_ffn_up_bias,
        has_ffn_down_bias,
        has_latent_moe,
        has_routed_norm,
        has_ungated_exps,
        has_type_embd,
        fuse_qkv,
        fuse_gu,
        shexp_wgu,
        gpu_embed,
        untied_lm,
        delta_strided_ok,
        attn_strided_ok,
        attn_bias_ok,
        fuse_gated_rmsnorm,
        out_scale,
        dec_out_scale,
        route_ask,
        sampler,
        gpu_penalties,
        q4_ple: stable.q4_ple,
        dsv41_engram: stable.dsv41_engram,
    };

    // ── DiffusionGemma canvas denoise (see `DenoiseReq`'s doc) ───────────────────────────────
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
            token_table: crate::seam::sc::resident_token_table(weights),
            req,
            route,
            denoise_p,
            max_ctx,
            ne,
            bufs,
            written_end,
            denoise_cache,
            #[cfg(test)]
            denoise_plan_builds,
            self_cond_w,
            sc_embt,
            sc_sparse_emb,
            sc_ping,
            sc_ping_write,
            sc_ping_valid,
            sc_temp_inv_buf,
            eb_bufs,
            build: &build,
        });
    }

    // ── non-causal text diffusion (`dream`, `llada`, `llada-moe`) ────────────────────────────
    if c.is_text_diffusion() || (c.dflash && c.non_causal) {
        if c.dflash && (!has_tok_embd || !has_lm_head) {
            return Err(anyhow!(
                "arch=dflash without token_embd.weight / output.weight requires target model inheritance (`ctx_other`); use `SeamModel::dflash_cpu_session`"
            ));
        }
        let all_rows = verify.is_some();
        let out_logits = verify.or(logits_out).ok_or_else(|| {
            anyhow!(if c.dflash {
                "arch=dflash does not use autoregressive decode; use `SeamModel::dflash_cpu_session` or `SeamModel::text_diffusion_logits_cpu`"
            } else {
                "text diffusion models do not use autoregressive decode; run diffusion generation"
            })
        })?;
        return text_diffusion_forward(TextDiffusionCtx {
            be,
            c,
            token_embd,
            d2t,
            prompt,
            ne,
            out_logits,
            all_rows,
            h_out,
            bufs,
            cached,
            written_end,
            build: &build,
        });
    }
    if c.dflash {
        if !has_tok_embd || !has_lm_head {
            return Err(anyhow!(
                "arch=dflash without token_embd.weight / output.weight requires target model inheritance (`ctx_other`); use `SeamModel::dflash_cpu_session`"
            ));
        }
        if verify.is_none() {
            return Err(anyhow!(
                "arch=dflash does not use autoregressive decode; use `SeamModel::dflash_cpu_session`"
            ));
        }
    }

    // ── speculative VERIFY ──────────────────────────────────────────────────────────
    // One batched forward over the un-cached suffix with the LM head on EVERY row: returns
    // [m, vocab] logits (the distribution after each suffix token) and generates nothing.
    // The suffix-prefill contract doubles as the accept/rollback mechanism: the caller
    // truncates its committed token list and the next call's prefix diff overwrites the
    // stale KV rows. Non-E2B models only (mirrors the batched-prefill guard), and MoE only for a
    // `qwen35moe` trunk: those layers verify through the same `Op::MoeFfn` prefill dispatches, up
    // to the placement scope's small-m expert row cap (`seam::moe_chunk_cap` — a taller batch is
    // refused, not chunked).
    if let Some(out_logits) = verify {
        return verify_forward(VerifyCtx {
            be,
            c,
            ec,
            caps: &caps,
            token_embd,
            d2t,
            ple,
            prompt,
            start,
            ne,
            constraint,
            out_logits,
            verify_ids,
            h_out,
            layer_taps,
            shared_kv_tap,
            bufs,
            cached,
            written_end,
            build: &build,
        });
    }

    if layer_taps.is_some() || shared_kv_tap.is_some() {
        return Err(anyhow!(
            "layer_taps and shared_kv_tap require a speculative verify forward"
        ));
    }

    if c.non_causal {
        let tap = embed
            .ok_or_else(|| anyhow!("non-causal encoder forward requires an embedding request"))?;
        // One turn on the GPU for the whole pass: it records, submits and frees on the shared
        // command pool, which the other slots' requests use too.
        let _gp = req.and_then(|r| r.gate_pass());
        return embed_non_causal(EmbedNonCausalCtx {
            be,
            c,
            token_embd,
            prompt,
            ne,
            tap,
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
        h_fed,
        decoded_rows,
        prefill_logits,
        route,
        embed,
        route_ask,
        moe_batched_ok,
        gpu_embed,
        gpu_ple,
        hash_ids,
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
        gpu_penalties,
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
    k_cache: &'a LayerSlice<TensorId>,
    v_cache: &'a LayerSlice<TensorId>,
    comp: &'a LayerSlice<Vec<TensorId>>,
    l: usize,
    mix_x: TensorId,
    theta: f32,
    mask: AttnMask,
    hadamard: &'a Option<crate::hadamard::HadamardOps>,
    hfold: &'a dyn Fn(Site) -> bool,
    lfm_scratch: Option<(TensorId, TensorId, TensorId)>,
    qsa_tier: Option<&'a qsa::QsaTier>,
    msa_tier: Option<&'a msa::MsaTier>,
    hy_v4_flash_kpool: Option<mla::HyV4FlashKpool>,
    kpool_tier: Option<&'a kpool::KpoolTier>,
    head_gate: Option<TensorId>,
    ln_zero: Option<TensorId>,
    pub(super) attn_strided_ok: bool,
    pub(super) attn_bias_ok: bool,
    pub(super) weight_scales: &'a std::collections::HashMap<TensorId, f32>,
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

/// The attention temperature (`Config::attn_temp_scale`) of a batch of `batch` rows from position
/// `start_pos`, applied in place to the `n`-wide rows of `q`; `None` for a model without one and,
/// outside a record-once replay plan, for a batch wholly before the floor scale, whose factors are
/// all exactly 1. A record-once replay plan (`replay_only == true`) always includes the op from
/// position 0 so dynamic-position backends (`attn_temp_dyn`) scale later steps past the floor and
/// backends without a dynamic kernel refuse the plan at compile time.
fn attn_temp_op(
    c: &Config,
    q: TensorId,
    n: u32,
    start_pos: usize,
    batch: usize,
    replay_only: bool,
) -> Option<infr_core::graph::Op> {
    (c.attn_temp_scale != 0.0
        && (replay_only || start_pos + batch > c.attn_temp_floor_scale as usize))
        .then_some(infr_core::graph::Op::AttnTemp {
            x: q,
            dst: q,
            rows: batch as u32,
            n,
            pos: start_pos as u32,
            floor_scale: c.attn_temp_floor_scale,
            scale: c.attn_temp_scale,
            // `deepseek2.cpp`'s and `mistral3.cpp`'s `f_attn_temp_offset`.
            offset: 0,
        })
}

/// The scalar attention-temperature factor for a single-row (`batch == 1`) non-replay MLA step
/// at or past `attn_temp_floor_scale`: every element of the single query row sees the same
/// position `start_pos`, so multiplying `Op::Mla`'s score `scale` by this factor matches running
/// `Op::AttnTemp` on the query without an extra dispatch. Returns `None` for multi-row batches,
/// replay plans, models without a temperature, or positions before `attn_temp_floor_scale` (whose
/// factor is `1.0`).
fn attn_temp_scalar(c: &Config, start_pos: usize, batch: usize, replay_only: bool) -> Option<f32> {
    if replay_only
        || batch != 1
        || c.attn_temp_scale == 0.0
        || c.attn_temp_floor_scale == 0
        || start_pos < c.attn_temp_floor_scale as usize
    {
        return None;
    }
    let k = (start_pos as u64 / u64::from(c.attn_temp_floor_scale)) as f32;
    Some((f64::from(infr_core::math::ln(k + 1.0)) * f64::from(c.attn_temp_scale) + 1.0) as f32)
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
/// the two runs is the backend's own decision, not this loop's `dyn_replay`: on Metal the plan
/// built for replay is either replayed from its tape or walked statically with live positions
/// (`Backend::decode_replay_ready` accepts both), and a plan built per token is recorded on its own
/// execute when its shape allows, a run that samples through the dynamic-position kernel.
fn seed_step_uniform(ring: &mut [f32; 64], pos: usize, u: f32) {
    ring[pos & 63] = u;
    ring[0] = u;
}

#[cfg(test)]
#[path = "runner/runner_tests.rs"]
mod tests;
