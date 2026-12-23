//! Backend-generic dense decode runner: builds the agnostic decode [`Graph`] per token/batch and
//! drives it through a [`Backend`]. This is the giant `generate_dense_backend` — the single
//! forward every entry point in `super` (CPU/Vulkan/Metal, one-shot/session/verify/denoise) funnels
//! through. Pure-move split of `seam.rs` — see `super` for the module overview.
//!
//! This file settles what one call runs with, sets up the session and holds the graph builder. Its
//! modules: `session_start` (where a turn starts in its slot), `weight_order` (the weight upload
//! and the handles declared over it), `attention`, `deltanet`, `shortconv`, `mla` and `dsv4` (each
//! mixer's ops), `prefill` (the batched prefill) and `decode` (the decode loop around it).
use super::routing::{emit_route, RouteAsk, RouteHandles};
use super::sc::{build_sc_embt, diffusion_self_cond, DenoiseCache, EbReduced, SelfCondWeights};
use super::weights::{FfnW, HcTriple, MixerW, MoeSharedW, SeamKv, SeamWeights, SessionStable};
use super::BindWeight;
use super::ForwardJob;
use crate::hadamard::Site;
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use attention::{emit_attention, AttnLayer, AttnScratch};
use decode::{drive, Drive};
use deltanet::{emit_deltanet, DeltaScratch};
use dsv4::{emit_dsv4, Dsv4Scratch};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, DeviceMemory};
use infr_core::graph::{Activation, AttnMask, Graph, HyperGates, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use mla::{emit_mla, MlaScratch};
use session_start::{session_start, Start, SwaRing, Turn};
use shortconv::emit_shortconv;
use weight_order::{declare_weights, load_weights, DeclareCtx, Declared, LoadCtx, Loaded};

mod attention;
mod decode;
mod deltanet;
mod dsv4;
mod mla;
mod prefill;
mod session_start;
mod shortconv;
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

/// Bind the per-layer IO + weights shared by EVERY decode/prefill/verify/denoise execution: the
/// `rope_freqs` Input (when present), each layer's K/V cache pair and V4 compressed-tier buffers,
/// the graph's per-step i32 inputs (`step_bufs`, from [`upload_step_i32`]), and the flat weight
/// list (declaration == upload order). Extracted so the bind sites (denoise, verify, record-once,
/// per-token, prefill chunks) can never drift — a forgotten bind here (e.g. `rope_freqs`) is a live
/// unbound-Input panic at execute. The caller still binds the per-site pieces (hidden/tok_ids,
/// positions, logits, sampling/h-tap/ipl/SC handles).
#[allow(clippy::type_complexity)]
fn bind_layer_io<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    n_layer: usize,
    rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    kbufs: &'a [Box<dyn Buffer>],
    vbufs: &'a [Box<dyn Buffer>],
    cbufs: &'a [Vec<Box<dyn Buffer>>],
    step_bufs: &'a [Box<dyn Buffer>],
    wbufs: &'a [Box<dyn Buffer>],
) {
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

/// Compute the [`SessionStable`] derivations — the per-layer tensor scans + real `load_tensor_dequant`s
/// that are pure in `(backend caps, gguf, config, env)`. Run ONCE at cold session init (the result
/// is stashed in `SeamKv` and reused via `Arc` on warm calls / forks) instead of every request.
fn session_stable(
    be: &dyn Backend,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> AResult<SessionStable> {
    // Capabilities are a per-backend invariant; query ONCE (each call clones an owned struct with a
    // heap `String name`) and read fields off the cached copy — this function otherwise queried the
    // backend 8× per build.
    let caps = be.capabilities();
    // Per-layer presence of an explicit V projection. gemma4 full-attention layers omit it (V = the
    // raw K projection); every layer of every other model has one.
    let has_wv: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            g.tensors()
                .iter()
                .any(|t| t.name == format!("blk.{l}.attn_v.weight"))
        })
        .collect();
    // gemma4 KV sharing: a layer past `n_layer_kv_from_start` reads an earlier layer's cache, and
    // llama.cpp's `gemma4.cpp` loads its `attn_k`/`attn_k_norm` with `TENSOR_NOT_REQUIRED`
    // (`attn_v` is optional on every layer, covered by `has_wv`). A layer that owns its KV always
    // loads them, so a file missing one is still refused by name in `wload`.
    let loads_kv_tensor = |l: usize, role: &str| {
        c.has_own_kv(l)
            || g.tensors()
                .iter()
                .any(|t| t.name == format!("blk.{l}.{role}"))
    };
    let has_wk: Vec<bool> = (0..c.n_layer)
        .map(|l| loads_kv_tensor(l, "attn_k.weight"))
        .collect();
    let has_k_norm: Vec<bool> = (0..c.n_layer)
        .map(|l| loads_kv_tensor(l, "attn_k_norm.weight"))
        .collect();
    // gemma4 per-layer output scale (`layer_output_scale.weight`, a single scalar multiplying the
    // layer output before the next layer). Read host-side; applied as an `Op::Scale`. diffusion-
    // gemma ships TWO per-layer scalars (encoder for the prompt, decoder for the canvas); Phase 1
    // is the encoder-only causal prefill, so it reads `enc_layer_output_scale` — the decoder
    // scalar is unused until the canvas denoise graph (Phase 2+).
    let out_scale_name = if c.diffusion_gemma {
        "enc_layer_output_scale"
    } else {
        "layer_output_scale"
    };
    let load_layer_scale = |role: &str| -> AResult<Vec<Option<f32>>> {
        (0..c.n_layer)
            .map(|l| {
                let name = format!("blk.{l}.{role}.weight");
                let Some(t) = g.tensors().iter().find(|t| t.name == name) else {
                    return Ok(None);
                };
                super::wshape::check_weight_shape(c, &name, &t.shape)?;
                let (v, _) = crate::load_tensor_dequant(g, &name)?;
                Ok(v.first().copied())
            })
            .collect()
    };
    let out_scale = load_layer_scale(out_scale_name)?;
    // diffusion-gemma's DECODER per-layer scalar (`layer_output_scale`, the canvas-denoise twin
    // of `out_scale`'s encoder-named array above) — read unconditionally alongside it (both are
    // tiny [1]-tensors, negligible host cost) so the denoise graph (`build`'s `denoise` flag) can
    // select it without re-deriving the name. `None`/empty for every non-diffusion-gemma model
    // (never read there).
    let dec_out_scale = load_layer_scale("layer_output_scale")?;
    // Per-pair rope frequency divisors (`rope_freqs.weight`, `[rope_dim/2]`) on the archs whose
    // reference applies them (`Config::rope_freq_factors`): gemma4's proportional RoPE on its
    // full-attention layers, and llama/llama4's llama3 long-context factors on every rope layer;
    // or the YaRN ramp of a qwen2 / qwen3 / qwen3moe file declaring it, or of any model taking
    // run-time YaRN, smollm3 included (`Config::yarn_rope_divisors`), or gemma3's
    // `linear` factor (`Config::linear_rope_divisors`).
    // Bound as a per-step f32 Input.
    let rope_freqs: Option<Vec<f32>> =
        if c.rope_freq_factors && g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
            let (v, _) = crate::load_tensor_dequant(g, "rope_freqs.weight")?;
            // Every rope kernel reads `ff[p]` for each of the `rope_dim/2` pairs, so a shorter
            // tensor would be read past its end; llama.cpp's loader pins the same `{n_rot/2}`
            // shape. gemma4 sizes its tensor by the full-attention head instead, which the
            // QkNormRope path indexes on its own terms.
            if !c.gemma4 && v.len() != c.rope_dim / 2 {
                return Err(anyhow!(
                    "rope_freqs.weight has {} elements; rope.dimension_count {} needs {}",
                    v.len(),
                    c.rope_dim,
                    c.rope_dim / 2
                ));
            }
            Some(v)
        } else {
            // The generic archs' YaRN ramp rides the same Input: those files carry no
            // `rope_freqs.weight`, and llama.cpp's rope divides by the ramp the same way.
            // gemma3's `linear` scaling rides it too: one uniform divisor, bound on its global
            // layers only (`Config::layer_linear_rope`).
            c.yarn_rope_divisors().or_else(|| c.linear_rope_divisors())
        };
    // DeepSeek V2+ YaRN per-pair frequency divisors (`qk_rope_dim/2` floats): the full
    // long-context ramp of `freq_scale = 1/factor` toward 1.0 below `corr_dim`, activated by
    // `rope.scaling.type == "yarn"` in the GGUF. Ported from llama.cpp's `ggml_rope_yarn`
    // (ggml/src/ggml-cpu/ops.cpp) with `yarn_ext_factor = 1.0` (llama-context.cpp) — the FULL
    // ramp applies at EVERY context length, not just past `n_ctx_train`. The ramp's `n_ctx_orig`
    // is `rope.scaling.original_context_length` (4096 for V2-Lite) — NOT `n_ctx_train`, which
    // this GGUF inflates to 163840. Bound as a per-step f32 Input exactly like `rope_freqs`.
    // `None` = plain rope (non-yarn models).
    let yarn_ff: Option<Vec<f32>> = if c.rope_scaling_yarn && c.qk_rope_dim > 0 {
        // The two ramp corners are `beta_fast`/`beta_slow` (`ggml_rope_yarn_corr_dims`), at
        // llama.cpp's defaults whatever the GGUF declares (see `Config::rope_yarn_beta_fast`).
        Some(crate::yarn::yarn_freq_divisors(
            c.qk_rope_dim,
            c.rope_theta,
            c.rope_scaling_orig_ctx,
            c.rope_scaling_factor,
            crate::yarn::YARN_EXT_FACTOR,
            c.rope_yarn_beta_fast,
            c.rope_yarn_beta_slow,
        ))
    } else if c.deepseek4 && (0..c.n_layer).any(|l| c.layer_compress_ratio(l) != 0) {
        // DeepSeek V4 has no `qk_rope_dim`; the same Input carries the divisors of every rope on
        // its COMPRESSED layers (`Config::dsv4_compressed_rope_divisors`). Ratio-0 layers rope
        // plain and never read it.
        c.dsv4_compressed_rope_divisors()
    } else {
        None
    };
    // Combined gate+up FFN weights (one GEMV/GEMM + GatedActFused instead of two Linears +
    // GatedAct: one dispatch per layer fewer on the decode hot loop).
    // Requires the backend to opt in (Vulkan; the CPU keeps zero-copy separate tensors) AND every
    // dense layer's gate/up to share a dtype (the concat is one [2*nff, ne] tensor). The decision
    // is global so the upload order and `build`'s handle declarations always agree. NOT gated on
    // `c.moe.is_none()`: a pure MoE arch (qwen3moe) has no `ffn_gate.weight`/`ffn_up.weight` tensors
    // at all, so the `.all()` below is false for it regardless; diffusion-gemma DOES carry both (its
    // dense "shared expert" branch, separate from the MoE bank) and its dense n_ff=2112 out_f clears
    // neither warp-tile gate on its own (%256 nor %128) so it fell to the slower mmq path — fused
    // out_f=2*2112=4224 clears %128. See `FfnW::DiffusionMoe::fused_gu`.
    // Each native EXL3 linear has its own `suh` and `svh`, so gate and up (and q, k and v) cannot
    // share one weight upload.
    let native_exl3 = caps.exl3 == infr_core::Exl3Weights::Native && !g.exl3_weights().is_empty();
    let fuse_gu = fuse_gu_decision(caps.combined_gu, g, c) && !native_exl3;
    // Combined QKV: one [qrow+2·kvrow, ne] weight → prefill runs ONE wide GEMM (the separate
    // q/k/v GEMMs are narrow-n and underfill a big GPU — the pp512 sweep's dominant cost), and
    // decode keeps three offset GEMVs into the same buffer (`Op::Linear.w_off`), so its dispatch
    // count is unchanged. Needs every layer to own all three projections in ONE native-supported
    // dtype (gemma4's V-less full layers keep the split form), uniform dims (the offsets are
    // baked once), and a backend that opted into combined weights.
    // NOTE: llama.cpp's Q4_K_M etc. bump attn_v to Q6_K on alternating layers, so mixed-precision
    // GGUFs (e.g. Qwen3-8B Q4_K_M: v = 18×Q4K + 18×Q6K) fail the uniform-dtype gate and keep the
    // split form. INFR_NO_QKV_FUSE forces the split form for A/B (default unset = fuse; the split
    // form is bit-identical — same dots, same fixed-order sums).
    let fuse_qkv = fuse_qkv_decision(caps.combined_gu, g, c, ec);
    // Batched-prefill eligibility for MoE: every layer's expert banks must have a dp4a-mmq kernel
    // (`MOE_MMQ_DTYPES`) — see the decode_start call site's comment for the full rationale.
    // Scanned over the layers that actually HOLD expert banks (`Config::is_moe_layer`), not every
    // layer: DeepSeek's leading `n_layer_dense_lead` blocks (and llama4's non-interleaved ones)
    // ship a plain `ffn_gate/up/down` and no `_exps` tensor at all, so an unfiltered scan looked
    // up a name that does not exist, read `None`, and disqualified the whole model — which is what
    // made every DeepSeek prefill run one token per submit (see the CHANGELOG entry for the
    // before/after prefill throughput that fixing it bought).
    let moe_mmq_ok = |d: Option<DType>| d.is_some_and(infr_core::tensor::moe_mmq_ok);
    let moe_batched_ok = c.moe.is_some() && {
        let dt = |n: String| g.tensors().iter().find(|t| t.name == n).map(|t| t.dtype);
        let moe_layers = || (0..c.n_layer).filter(|&l| c.is_moe_layer(l));
        // `all` over an EMPTY iterator is `true`, and this filter can be empty on a file whose
        // metadata disagrees with itself — `leading_dense_block_count >= block_count`, or an
        // interleave step past the last layer. That would enable batched expert prefill for a model
        // carrying no expert banks, so require at least one MoE layer to have been scanned. The
        // pre-filter `(0..n_layer)` scan could not be vacuous; this one can.
        moe_layers().next().is_some()
            && if c.dual_moe() {
                moe_layers().all(|l| {
                    moe_mmq_ok(dt(format!("blk.{l}.ffn_gate_up_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_down_exps.weight")))
                })
            } else {
                moe_layers().all(|l| {
                    moe_mmq_ok(dt(format!("blk.{l}.ffn_gate_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_up_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_down_exps.weight")))
                })
            }
    };
    Ok(SessionStable {
        has_wv,
        has_wk,
        has_k_norm,
        out_scale,
        dec_out_scale,
        rope_freqs,
        yarn_ff,
        fuse_gu,
        fuse_qkv,
        moe_batched_ok,
    })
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
    // per-layer input vector (see `per_layer_inp` inside `build`).
    pl_tok_in: Option<TensorId>,
    // Phase-B perf: DiffusionGemma in-graph self-conditioning inputs/weight — `Some` only when
    // `build` was called with `gpu_sc: Some(true)` (see `build`'s doc). `sc_logits` is the
    // per-step Input (host-premultiplied previous canvas logits); `sc_embt` is the one-time
    // device weight bound from `SeamKv::sc_embt`, NOT from the ordinary `weights` upload loop.
    sc_logits: Option<TensorId>,
    sc_embt: Option<TensorId>,
    // Vulkan-only perf (`dyn_sc_scale`'s doc on `build`): the 1-element Input the SC subgraph's
    // `Op::Softmax` reads its scale from instead of a baked constant. `Some` only when `build` was
    // called with `gpu_sc: Some(true)` AND `dyn_sc_scale: true`; `None` otherwise (Metal's SC
    // subgraph, and every non-SC build) — mirrors `sc_logits`/`sc_embt`'s gating.
    temp_inv: Option<TensorId>,
    // `None` for headless builds (`logits_rows == 0` — the batched-prefill chunks, whose logits
    // nothing consumes); `Some` everywhere else.
    logits: Option<TensorId>,
    // Host-visible copy target for a staged decode logits row (`copy_logits_to_host` on `build`):
    // `Some` when the graph appends an in-graph `Op::Copy` from `logits` (post-softcap) into this
    // Output so the transfer runs inside the forward command buffer instead of a separate
    // `be.copy_buffer` (`one_shot` submit + fence wait). `None` when the LM head writes directly
    // or the host does not read the logits on this graph.
    logits_host: Option<TensorId>,
    // MTP h-tap (issue #33, docs/models/mtp.md): the LM-head INPUT — the same rows `logits` was
    // computed from, one op earlier (post-`output_norm`, pre-`w_lm`). `Some` only when `build`
    // was called with `h_tap: true`; `None` for every ordinary caller (no extra op, no extra
    // download). This is the primitive the MTP head needs (`h_p` in `docs/models/mtp.md`'s forward
    // pseudocode).
    h_out: Option<TensorId>,
    // GPU embed gather (`use_ids` on `build`): the I32 token-id Input the driver binds instead
    // of uploading embedded f32 rows into `hidden` (which is then an Internal fed by the
    // in-graph `Op::EmbedGather`). `None` on host-embed builds.
    tok_ids: Option<TensorId>,
    // GPU stochastic sampling (`gpu_sample` on `build`): the 1-float Input holding this step's
    // host-drawn uniform (see `Op::Sample`). `None` on greedy/host-sampled builds.
    u_in: Option<TensorId>,
    // GPU-resident greedy sampling (`gpu_argmax` on `build`): the `Op::Argmax` output — one u32
    // token id (as an f32-slot bit-pattern). The decode loop reads THIS back (4 bytes) instead of
    // the `[vocab]` logits. `None` when the build didn't append the op (sampling temp > 0, a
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
        mut h_out,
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
    // original names; `rope_freqs` is read directly as `stable.rope_freqs` at its two sites).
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
    // DeepSeek V4 hash-routed MoE: `build` declares the token-id Input for its `Op::GatherI32`
    // selection gathers even when `gpu_embed` is false, so the decode loop uploads the id and the
    // binder binds it under this flag too. Mirrors `build`'s own `hash_gather` (which is per-SPAN;
    // V4 is only ever built as the whole model, see the assert there).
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
        // Every backend call below (alloc, upload) records into the shared Vulkan command pool, so
        // it must hold the GPU baton like any other step — see `StepGate`'s "correctness" note.
        // `infr serve` pre-forks its slots at startup, so a REQUEST never lands here; this is the
        // lazy `infr run` / CPU / Metal path, plus that startup fork itself.
        let _gp = req.and_then(|r| r.gate_pass());
        // Weight-load progress: opened HERE — the single weight-upload funnel every runner path
        // (CPU/Vulkan/Metal × one-shot/session/bench/serve) goes through — so no entry point can
        // load without it. The ticking lives in each backend's `alloc` (Weights/HostWeights);
        // backends without a display return a no-op scope. Closed right after the last weight
        // upload, before the context fit: on Vulkan closing it drains and frees the upload
        // staging ring, which the fit must not count as held.
        let weight_pb = prebound.is_none().then(|| {
            let fp = crate::weights::weight_footprint_for(g, be.capabilities().exl3);
            let extra = crate::weights::exl3_extra_bytes(g, be.capabilities().exl3);
            be.weight_progress(Some(fp.dense + fp.expert + extra))
        });
        // `None` when `prebound` carries this backend's weights from an earlier call: nothing is
        // loaded or bound, and the `SeamWeights` below is that call's.
        let fresh = if prebound.is_some() {
            None
        } else {
            let cx = LoadCtx {
                be,
                bind_weight,
                g,
                c,
                has_wv,
                has_wk,
                has_k_norm,
                fuse_qkv,
                fuse_gu,
                gpu_embed,
                untied_lm,
                gpu_ple,
            };
            Some(load_weights(&cx)?)
        };
        // The weight-upload staging ring's bytes on this session's device, for the test that
        // the fit reads the room with the ring freed.
        #[cfg(test)]
        let ring_bytes = || {
            fresh
                .as_ref()
                .map(|f| &f.wbufs)
                .or(prebound.map(|p| &p.weights.wbufs))
                .and_then(|w| w.first())
                .and_then(|b| infr_vulkan::staging_ring_bytes(b.as_ref()))
        };
        #[cfg(test)]
        let ring_at_load_end = ring_bytes();
        // Every weight is uploaded: end the load scope, which on Vulkan waits for the staging
        // ring's last copies and frees the ring. Nothing below uploads through it (the KV cache
        // is filled on the device, and the step buffers are host-mapped), and a paged or streamed
        // model's pager has its own upload ring, which the weights already hold.
        drop(weight_pb);
        #[cfg(test)]
        let staging_ring = ring_at_load_end.zip(ring_bytes());

        // What the load left, read before anything gives memory back (the re-clamp's spill rung
        // and the KV placement both can), so the load's span, from the open to here, has no
        // release in it: the heap readings and the room beside the reclaimable estimate, for the
        // tests that compare the fit with what the load took.
        #[cfg(test)]
        let heaps_after_load = fresh
            .as_ref()
            .map(|f| &f.wbufs)
            .or(prebound.map(|p| &p.weights.wbufs))
            .and_then(|w| w.first())
            .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
        #[cfg(test)]
        let (room_after_load, reclaimable_after_load) = (
            be.memory().map(|memory| memory.alloc_room()),
            be.memory().map(|memory| memory.reclaimable()),
        );
        // ── re-decide the context against what the device says is LEFT ───────────────────────
        // Every weight this session will hold is resident by now — including the arena block tails
        // past the floor the pre-load fit priced, and the driver's own memory — and the upload
        // staging is freed, so the budget query here is a MEASUREMENT of the room the session's
        // own buffers get, where the clamp that sized `want_ctx` could only estimate.
        // Shrinks only, and never a context the user pinned. See `reclamp_ctx_to_live_room`. It
        // may also switch an f16 cache that would leave less than a usable window to q8_0, which
        // nothing has been sized in yet: both formats ring alike, so `kv_ring` above still holds.
        let live = crate::seam::reclamp_ctx_to_live_room(be, c, ec, want_ctx, k_fmt, v_fmt)?;
        (k_fmt, v_fmt) = (live.k_fmt, live.v_fmt);
        cold_reclamped = live.ctx < want_ctx;
        let want_ctx = live.ctx;
        // A model infr only matches the reference over a bounded context gets no larger cache.
        // Sessions arrive already capped (`SeamModel::session_ctx`); this is the one-shot paths'
        // cap (they size `prompt + max_new + 1`). The load already warned.
        let want_ctx = c
            .faithful_ctx_limit()
            .map_or(want_ctx, |limit| want_ctx.min(limit));
        // Every backend's session sizing passes here, before this session's KV cache exists and
        // before anything rotates (an MTP draft head allocates its own cache earlier): refuse a
        // window whose RoPE angles would leave the range every backend computes them in.
        refuse_rope_past_angle_limit(
            want_ctx,
            stable
                .rope_freqs
                .iter()
                .chain(&stable.yarn_ff)
                .flatten()
                .copied(),
        )?;

        // ── persistent KV cache buffers, sized per-layer (gemma4 SWA layers are narrower) and
        //    per-side (K and V pick their dtype independently) ────────────────────────────────
        // qwen35 DeltaNet layers have NO KV cache: `kbufs[l]`/`vbufs[l]` instead hold that layer's
        // conv-history state (`[(d_conv-1), conv_channels]` f32) and DeltaNet recurrent state
        // (`[n_vhead, head_k, head_v]` f32) — fixed-size (NOT `want_ctx`-scaled) and always f32
        // regardless of the session's chosen KV dtype (see `MixerW::DeltaNet` / the `build` closure).
        // DeepSeek2 MLA layers have ONE k_cache (key_length = kv_lora_rank + qk_rope_dim wide) per
        // token; V is an aliased prefix view — no separate v_cache.
        let ubatch = crate::seam::ubatch_rows(ec);
        // Every KV-class allocation this init makes, which the guard sees whole: the K/V pairs,
        // which lead the list and are what the loop below allocates, then a V4 compressed layer's
        // block caches and rings, one entry each.
        let guarded: Vec<(usize, usize)> = crate::seam::kv_init_allocs(
            c,
            want_ctx,
            kv_ring,
            ubatch,
            be.kv_row_align(),
            k_fmt,
            v_fmt,
        )
        .collect();
        let kv_sizes = &guarded[..c.n_layer];
        let memory = be.memory();
        let spill = memory.is_some_and(|memory| memory.kv_spill_armed());
        // Where the cache may spill, the placement gives back what the backend holds that nothing
        // uses before it sends a buffer to system RAM, and the room it then sees is not the
        // estimate (`DeviceMemory::release_reclaimable`). `placement_room` gives it back first, so
        // the room read is the one the split is priced from and the placement decides on, and no
        // release falls between the two readings `kv_committed` is taken over.
        let readings = memory.map(|memory| crate::seam::placement_room(memory, spill));
        let (room, reclaimable) = (readings.map(|r| r.0), readings.map(|r| r.1));
        // The guard's room plus what the backend gives back before it refuses a KV buffer
        // (`DeviceMemory::reclaimable`): what `refuse_unallocatable_kv` may refuse against
        // without refusing a run the guard's release-and-retry admits, and the first of the two
        // readings `kv_committed` is taken over.
        let placement_room = room.map(|r| r.saturating_add(reclaimable.unwrap_or(0)));
        // The heap readings behind `room`, taken beside it after the release, where the KV span
        // starts.
        #[cfg(test)]
        let heaps_before_kv = fresh
            .as_ref()
            .map(|f| &f.wbufs)
            .or(prebound.map(|p| &p.weights.wbufs))
            .and_then(|w| w.first())
            .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
        crate::seam::refuse_unallocatable_kv(
            ec,
            spill,
            &guarded,
            placement_room,
            want_ctx,
            k_fmt,
            v_fmt,
            "after the weights",
            || {
                let budget = placement_room?.saturating_sub(memory?.post_kv_reserve());
                crate::seam::kv_fit_ctx_in_budget(
                    c,
                    ec,
                    budget,
                    &[ubatch],
                    crate::seam::KvAlign::of(be),
                    k_fmt,
                    v_fmt,
                )
            },
        )?;
        // `prof.vram`: the device as the context fit left it, before this session's KV cache. On a
        // fresh load the fit follows the last weight upload and the freeing of its staging ring,
        // and allocates nothing, so this is also the device right after the weight load. Reached
        // through a weight buffer, as the seam holds the backend only as `&dyn Backend`; a backend
        // other than single-device Vulkan logs nothing.
        if ec.prof.vram {
            let weights = fresh.as_ref().map(|f| &f.wbufs);
            let any = weights
                .or(prebound.map(|p| &p.weights.wbufs))
                .and_then(|w| w.first());
            if let Some(buf) = any {
                infr_vulkan::prof_vram_checkpoint(
                    buf.as_ref(),
                    "after the weight load and context fit, before the KV cache",
                );
            }
        }
        // `kv.overflow` (where it can spill): a KV buffer that would take the memory the rest of
        // the run is priced to need after the cache goes to system RAM instead, so no later
        // allocation is refused for want of it — the one figure the spill was priced with
        // (`kv_spill_split`). A cache the ladder spilled is allocated under it. One it served
        // whole was fitted as without the flag, so its own buffers are allocated with no reserve,
        // as without the flag. Everything allocated after it (a fork, a recurrent-state snapshot,
        // the next slot's cold init) is held to the reserve, which `restore` puts back however
        // this allocation exits.
        struct RestoreReserve<'a>(&'a dyn DeviceMemory, u64);
        impl Drop for RestoreReserve<'_> {
            fn drop(&mut self) {
                self.0.set_kv_spill_reserve(self.1);
            }
        }
        let restore = memory.filter(|_| spill).map(|memory| {
            let reserve = crate::seam::kv_spill_reserve(
                c,
                ec,
                want_ctx,
                ubatch,
                be.dense_paged(),
                memory.post_kv_reserve(),
            );
            memory.set_kv_spill_reserve(if live.spilled { reserve } else { 0 });
            RestoreReserve(memory, reserve)
        });
        let mut kbufs: Vec<Box<dyn Buffer>> = Vec::new();
        let mut vbufs: Vec<Box<dyn Buffer>> = Vec::new();
        for &(k_bytes, v_bytes) in kv_sizes {
            kbufs.push(
                be.alloc(k_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
            vbufs.push(
                be.alloc(v_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            );
        }
        let cbufs = super::weights::alloc_dsv4_comp_bufs(be, c, want_ctx, k_fmt)?;
        drop(restore);
        // The heap readings behind the KV allocation, beside `heaps_before_kv`: the process's
        // own usage, which another process on the device cannot move.
        #[cfg(test)]
        let heaps_after_kv = kbufs
            .first()
            .and_then(|b| infr_vulkan::heap_readings_of(b.as_ref()));
        // What the allocations above took from the device's budget, as the device reports it: the
        // buffers themselves plus whatever the driver committed around them (on Vulkan each
        // buffer's own allocation, rounded up by the driver). A budget figure, so on a
        // unified-memory device it also moves with other processes' allocations: not this
        // process's own commitment, which `heaps_after_kv` (usage) is. One driver query, made
        // only when the debug line below is on or a test reads the figure.
        let kv_committed = (cfg!(test) || tracing::enabled!(tracing::Level::DEBUG))
            .then(|| placement_room.zip(memory.map(crate::seam::room_with_reclaimable)))
            .flatten()
            .map(|(before, after)| before.saturating_sub(after));
        // What the buffers just allocated hold, beside the estimate the context was fitted with.
        // The two differ by the recurrent-state snapshot, which a slot allocates on first use, and
        // by what the device commits for each buffer past its size (`KvAlign::commit`).
        tracing::debug!(
            want_ctx,
            kv_committed_bytes = kv_committed,
            kv_alloc_cost = ?be.kv_alloc_cost(),
            kv_alloc_bytes = kbufs
                .iter()
                .chain(&vbufs)
                .chain(cbufs.iter().flatten())
                .map(|b| b.len_bytes())
                .sum::<usize>(),
            kv_snapshot_bytes = (0..c.n_layer)
                .filter_map(|l| crate::seam::kv_recurrent_alloc_bytes(c, l))
                .map(|(k, v)| k + v)
                .sum::<usize>(),
            kv_estimate_bytes = crate::seam::kv_bytes_estimate_fmt(
                c,
                want_ctx,
                kv_ring,
                ubatch,
                crate::seam::KvAlign::of(be),
                k_fmt,
                v_fmt
            ),
            "KV cache allocated"
        );
        // VRAM-first KV overflow (`INFR_KV_OVERFLOW`): now that every per-layer/per-side KV buffer
        // is placed, let the backend log the resident-vs-spilled split once. No-op with the flag off.
        be.kv_overflow_report();

        // ── per-step IO buffers ────────────────────────────────────────────────────────
        let hidden_buf = be
            .alloc(ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let pos_buf = be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let weights = match fresh {
            Some(Loaded {
                wbufs,
                wspecs,
                layer_has_epb,
            }) => {
                let rf_buf = match &stable.rope_freqs {
                    Some(rf) => {
                        let b = be
                            .alloc(rf.len() * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?;
                        be.upload(b.as_ref(), bytemuck::cast_slice(rf))
                            .map_err(|e| anyhow!("{e}"))?;
                        Some((b, rf.len()))
                    }
                    None => None,
                };
                let yff_buf = match &stable.yarn_ff {
                    Some(yff) => {
                        let b = be
                            .alloc(yff.len() * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?;
                        be.upload(b.as_ref(), bytemuck::cast_slice(yff))
                            .map_err(|e| anyhow!("{e}"))?;
                        Some((b, yff.len()))
                    }
                    None => None,
                };
                std::sync::Arc::new(SeamWeights {
                    wbufs,
                    wspecs,
                    rf_buf,
                    yff_buf,
                    layer_has_epb,
                })
            }
            None => std::sync::Arc::clone(
                &prebound
                    .expect("no fresh weights without prebound ones")
                    .weights,
            ),
        };
        // gemma4 E2B per-(token,layer) input vector `[n_layer*npl]`, recomputed + re-uploaded each step.
        // (Host path only — `gpu_ple` gathers it on-device from the resident table.)
        let ipl_buf = if e2b && !gpu_ple {
            Some(
                be.alloc(c.n_layer * npl * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        // Its device buffer, where it has one, is priced in the activation reserve
        // (`dense_act_reserve_at`'s `logits_row_bytes` term).
        let logits = super::logits::HostLogits::session_row(be, c.vocab * 4)?;
        // `prof.vram`: the device once a fresh load's session init is done — its weights, KV
        // cache and step buffers allocated. Through a weight buffer, as the checkpoint above.
        if ec.prof.vram && prebound.is_none() {
            if let Some(buf) = weights.wbufs.first() {
                infr_vulkan::prof_vram_session_init(buf.as_ref());
            }
        }
        *state = Some(SeamKv {
            weights,
            stable: std::sync::Arc::clone(&stable),
            kbufs,
            vbufs,
            cbufs,
            k_fmt,
            v_fmt,
            hidden_buf,
            pos_buf,
            ipl_buf,
            logits,
            max_ctx: want_ctx,
            #[cfg(test)]
            kv_committed,
            #[cfg(test)]
            room_after_weights: room,
            #[cfg(test)]
            reclaimable_after_weights: room.and(reclaimable),
            #[cfg(test)]
            staging_ring,
            #[cfg(test)]
            room_after_load,
            #[cfg(test)]
            reclaimable_after_load,
            #[cfg(test)]
            heaps_after_load,
            #[cfg(test)]
            heaps_before_kv,
            #[cfg(test)]
            heaps_after_kv,
            kv_ring,
            ubatch,
            cached: Vec::new(),
            written_end: 0,
            delta_snapshot_refused: false,
            denoise_cache: None,
            self_cond_w: None,
            sc_embt: None,
            sc_ping: None,
            sc_ping_write: 0,
            sc_temp_inv_buf: None,
            mtp_delta_ckpt: None,
            moe_promotion: crate::seam::MoePromotion::load(be, ec),
        });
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

    // Build a forward graph for `batch` tokens starting at absolute position `start_pos`.
    // `batch = 1` is the normal decode path; `batch > 1` is the batched-prefill path.
    // Scratch tensors scale by `batch`; the LM head runs on the last `logits_rows` tokens —
    // 1 everywhere except speculative VERIFY, which needs the distribution after every
    // candidate, and the teacher-forced harness's prefill head, which may ask for any trailing
    // run of a chunk's rows (logits output = [logits_rows, vocab], 0 <= logits_rows <= batch).
    // `logits_rows == 0` builds a HEADLESS graph (no logits Output, no LM-head tail at all) —
    // the batched-prefill chunks, whose logits nothing consumes (task #27).
    // `denoise`: build the DiffusionGemma canvas-denoise variant of this layer stack instead of
    // the ordinary causal forward — see docs/models/diffusion-gemma.md's "Seam extensions". `batch` is the
    // canvas length C, `start_pos` the prompt length P (unchanged meaning: WriteKv still lands at
    // row P, Attention's kv_len is still `start_pos+batch` = P+C, positions are still bound
    // per-row P..P+C-1 by the caller) — ONLY the attention mask and the per-layer output scalar
    // change. Never true for any existing caller (all pass `false`).
    // `gpu_sc`: Phase-B/D perf, DiffusionGemma in-graph self-conditioning (see
    // docs/models/diffusion-gemma.md's Phase-B and the reference's `dg_canvas_embed`) — `None` for every
    // ordinary caller (CPU denoise included: it keeps the Phase-A host `diffusion_self_cond`
    // path, so `hidden` is already the fully-baked residual). `Some(sc_on)` from the Vulkan AND
    // Metal denoise call sites: `hidden` there holds the RAW scaled canvas embedding (no SC add, no
    // norm) and this flag additionally emits the SC subgraph (`sc_on == true`) and/or the
    // weightless canvas-embed post-norm (always, when `Some`) INSIDE the graph. Baked into the
    // cached plan (the `(cc,p,sc_on)` key — see `DenoiseCache`) rather than a runtime gate, so the
    // compiled graph never branches at execute time.
    // `h_tap` (MTP, issue #33): also expose the LM-head input as a second graph Output
    // (`DecodeHandles::h_out`) — see that field's doc. `false` for every existing call site;
    // `true` only from the decode loop / speculative-VERIFY call sites below when the caller
    // passed `h_out: Some(_)` to `generate_dense_backend`.
    // `dyn_sc_scale` (Vulkan-only perf, docs/models/diffusion-gemma.md's Phase-B "sc round-trip"
    // elimination): only meaningful when `gpu_sc == Some(true)`. `true` declares an EXTRA 1-element
    // Input (`DecodeHandles::temp_inv`) and wires it as the SC subgraph's `Op::Softmax::scale_buf`
    // instead of baking `scale: 1.0` — the denoise call site uploads a 4-byte scalar there each
    // step instead of premultiplying + reuploading the whole `[batch, vocab]` `sc_logits_in`.
    // `false` for every other call site (Metal keeps the original host-premultiply path).
    // Sampling: greedy unless INFR_TEMP is set (the CLI sets chat defaults for run/serve; the
    // golden/parity tests pin INFR_TEMP=0 or leave it unset). Defined BEFORE `build` — the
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
    let build = |batch: usize,
                 start_pos: usize,
                 logits_rows: usize,
                 denoise: bool,
                 gpu_sc: Option<bool>,
                 dyn_sc_scale: bool,
                 h_tap: bool,
                 gpu_argmax: bool,
                 gpu_sample: bool,
                 // Append an in-graph `Op::Copy` from `logits` (post-softcap) into a host-visible
                 // Output (`DecodeHandles::logits_host`) when the LM head writes a device-local
                 // buffer and the host will read this step's logits.
                 copy_logits_to_host: bool,
                 // build the graph input as TOKEN IDS + an in-graph EmbedGather (gpu_embed
                 // callers) instead of the host-embedded f32 `hidden` rows.
                 use_ids: bool,
                 // Sets `Graph::mtp_verify` — see that field's doc. `true` from ONLY the
                 // speculative-VERIFY call site below (`ForwardJob::verify` is `Some`);
                 // `false` from every other caller (decode loop, batched prefill, DG denoise).
                 mtp_verify: bool,
                 // LAYER SPAN: emit the ops for `span` only, and carry the residual stream in a
                 // caller-owned buffer instead of graph scratch — `hidden` becomes an `Input` the
                 // caller binds and the ops mutate in place, so a span that is not the whole model
                 // can be chained with the spans around it (`Capabilities::graph_input_inplace` is
                 // what makes that chaining real; the seam's layer-major prefill is the caller).
                 // `None` = the whole model with `hidden` as scratch — every other call site, and
                 // byte-identical to what they built before the parameter existed.
                 span: Option<std::ops::Range<usize>>|
     -> (Graph, DecodeHandles) {
        let (l_first, l_end) = match &span {
            Some(r) => (r.start, r.end),
            None => (0, c.n_layer),
        };
        // A partial span's last layer is not `output_norm`'s input, so an LM head over it would be
        // reading a half-computed residual stream. Every span caller is headless by construction
        // (batched prefill); this is the guard that keeps it that way.
        assert!(
            l_end == c.n_layer || logits_rows == 0,
            "a partial layer span cannot carry the LM head (logits_rows={logits_rows})"
        );
        assert!(
            !copy_logits_to_host || logits_rows > 0,
            "cannot copy logits to host on a headless build (logits_rows={logits_rows})"
        );
        // gemma4-E2B's layer loop reads `per_layer_inp`, which the PROLOGUE computes — a span that
        // skips the prologue has no way to hand it over (it is a whole `[batch, n_layer*npl]`
        // tensor, not part of the residual stream). E2B prefills token-by-token today and never
        // asks for a span; reject it here rather than emit a graph with an unbound read.
        assert!(
            l_first == 0 || !e2b,
            "gemma4-E2B cannot start a layer span past layer 0 (per_layer_inp is prologue-built)"
        );
        // DeepSeek V4's residual is the widened `[batch, hc_mult, n_embd]` stream, which only the
        // model head collapses back to `[batch, n_embd]`; `hidden` is just the embedding it is
        // widened from. A PARTIAL layer span therefore carries the wide stream itself, in a
        // caller-owned Input (`DecodeHandles::hc_resid`): the span that starts the stack widens
        // `hidden` into it, every span advances it in place, and no partial span runs the head.
        let hc_carry = c.deepseek4 && (l_first, l_end) != (0, c.n_layer);
        let mut g = Graph::new();
        g.mtp_verify = mtp_verify;
        // A layer span is a part of the model's forward: it answers `has_routed_experts` for the
        // model, so a span without an expert layer lowers its Linears as the others do.
        g.part_of_routed = span.is_some() && (0..c.n_layer).any(|l| c.is_moe_layer(l));
        // DiffusionGemma: force the per-execute STATIC path for every graph of this model (see
        // `Graph::no_decode_replay`). The record-once replay's `_dyn` kernels agree with the
        // static recording only to float-reassociation noise; the entropy-bound denoise loop
        // chaotically amplifies that noise on the ONE committed-prefix KV row the decode loop
        // writes per prefill call (the frontier token) into different accepted tokens — default
        // and `INFR_SEAM_NO_REPLAY=1` runs produced different text. Only the rows==1 decode
        // graph is ever replay-eligible anyway (batched prefill/denoise are rows>1), and DG has
        // no autoregressive decode loop — its per-prefill decode is exactly one token — so this
        // costs nothing while making both modes bit-identical.
        g.no_decode_replay = c.diffusion_gemma;
        #[cfg(feature = "mutations")]
        crate::mutation::opt_out_of_replay(c, &mut g);
        let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
        // KV cache dtype: f16 by default (halves memory vs f32, tightens CPU↔GPU parity); Q8_0
        // per-side when the runner enabled it (see `k_fmt`/`v_fmt` at the cache alloc). ONLY the
        // persistent caches take this dtype — the roped q16/k16 staging stays f16
        // (`qk_norm_rope`/`rope_f16` write f16; a Q8_0 decl there would lie to any backend that
        // trusts it, and the Vulkan kv-write peephole fuses on the f16 decl).
        let kd = |n: usize| TensorDesc::new(vec![n], k_fmt);
        let vd = |n: usize| TensorDesc::new(vec![n], v_fmt);
        let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
        // DeepSeek V4 hash-routed MoE: every such layer gathers its expert selection from its own
        // `ffn_gate_tid2eid` table BY TOKEN ID, so the graph needs the ids whether or not the
        // EMBEDDING is gathered on-device — `gpu_embed` gates on a `token_embd` dtype the gather
        // kernels cover, which a model can fail while still being hash-routed. The ids Input is
        // therefore declared for either reason; only `use_ids` also makes `hidden` an Internal.
        // On a host-embedded span (`use_ids == false`) the chunked prefill binds these ids from a
        // buffer of their own (`PfChunk::ids`), since its `input` then holds the f32 rows.
        let hash_gather = c.deepseek4 && (l_first..l_end).any(|l| c.is_hash_moe_layer(l));
        // GPU embed gather: `hidden` becomes an Internal computed by the Op::EmbedGather pushed
        // just before the first layer op (after the table weight handle is declared) — unless a
        // layer span asked for it in a caller-owned buffer, where the gather writes the Input.
        let tok_ids =
            (use_ids || hash_gather).then(|| g.input(TensorDesc::new(vec![batch], DType::I32)));
        let hidden = if use_ids && span.is_none() {
            g.internal(f32d(batch * ne))
        } else {
            g.input(f32d(batch * ne))
        };
        let positions = g.input(TensorDesc::new(vec![batch], DType::I32));
        let rope_freqs = rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        // DeepSeek V2+ YaRN per-pair frequency divisors (qk_rope_dim/2 floats) — a per-step f32
        // Input like `rope_freqs` (uploaded once into `yff_buf`, rebound every execute).
        let yarn_ff = yff_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        // gemma4 E2B per-(token,layer) TOKEN embedding rows `[batch, n_layer*npl]` — host-gathered
        // + dequanted (the big `per_layer_token_embd` table stays off-VRAM, gathered per token).
        // The full `per_layer_inp` consumed by the layer loop is computed from this on the GPU
        // (model_proj GEMV + RMSNorm), further down, once its weights are declared.
        // On-device per-layer gather (`gpu_ple` + a token-ids build): the rows become an
        // Internal filled by an Op::EmbedGather from the resident table — `pl_gathered` marks
        // that the driver must NOT bind it (DecodeHandles.pl_tok_in goes out as None).
        let pl_gathered = use_ids && gpu_ple;
        let pl_tok_in = if e2b {
            Some(if pl_gathered {
                g.internal(f32d(batch * c.n_layer * npl))
            } else {
                g.input(f32d(batch * c.n_layer * npl))
            })
        } else {
            None
        };
        // Phase-B perf: previous-step canvas logits `[batch, vocab]`, premultiplied by temp_inv on
        // the HOST before upload (keeps `Op::Softmax`'s `scale` a constant 1.0 across steps whose
        // temp_inv legitimately changes, so this same plan replays — see the denoise call site).
        let sc_logits_in = if gpu_sc == Some(true) {
            Some(g.input(f32d(batch * c.vocab)))
        } else {
            None
        };
        // Vulkan-only perf: the SC softmax's per-step temperature divisor, read from a 4-byte
        // device buffer instead of baked into the plan (see `dyn_sc_scale`'s doc above and
        // `Op::Softmax::scale_buf`). `None` keeps the SC subgraph's Softmax at the original
        // `scale: 1.0` (host-premultiplied `sc_logits_in` — Metal's path).
        let temp_inv_id = if gpu_sc == Some(true) && dyn_sc_scale {
            Some(g.input(f32d(1)))
        } else {
            None
        };
        // Recurrent layers (qwen35 DeltaNet, LFM short convolution) have no KV cache —
        // `k_cache[l]`/`v_cache[l]` instead declare that layer's state Inputs (see the matching
        // alloc in `generate_dense_backend`, `Config::recurrent_state_elems`, and the
        // `MixerW::DeltaNet` / `MixerW::ShortConv` emits below).
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        for l in 0..c.n_layer {
            if let Some((k_elems, v_elems)) = c.recurrent_state_elems(l) {
                k_cache.push(g.input(f32d(k_elems)));
                v_cache.push(g.input(f32d(v_elems)));
                continue;
            }
            // Declared rows MUST equal the allocation above — same widths from the same helper
            // (`crate::seam::kv_row_elems`, MLA's compressed K row and placeholder V included):
            // every backend derives the ring's row capacity from this declared element count
            // (row = pos % (numel / row_width)).
            let (k_row, v_row) = crate::seam::kv_row_elems(c, l);
            let rows_l =
                crate::seam::kv_rows_at(c, l, max_ctx, kv_ring, ring_ubatch, be.kv_row_align());
            let k = g.input(kd(crate::seam::kv_side_elems(rows_l * k_row)));
            k_cache.push(k);
            // deepseek4 has no V cache: its V handle is the K cache, so no dead placeholder Input
            // exists for an executor to load each step (`crate::seam::kv_row_elems`).
            v_cache.push(if c.deepseek4 {
                k
            } else {
                g.input(vd(crate::seam::kv_side_elems(rows_l * v_row)))
            });
        }
        // DeepSeek V4 compressed layers' block caches and state rings, declared at the geometry
        // the session allocated them with (`crate::seam::dsv4_comp_bufs`).
        let comp: Vec<Vec<TensorId>> = (0..c.n_layer)
            .map(|l| {
                crate::seam::dsv4_comp_bufs(c, l, max_ctx, k_fmt)
                    .iter()
                    .map(|b| g.input(TensorDesc::new(vec![b.elems], b.dtype)))
                    .collect()
            })
            .collect();
        // The compressor plan of this graph's positions, per tier, with the per-step inputs it
        // declares (`super::dsv4_emit::Dsv4Tiers`).
        let mut step_i32: Vec<(TensorId, Vec<i32>)> = Vec::new();
        let mut route_h: Vec<RouteHandles> = Vec::new();
        // The positions the query rope reads: `positions`, unless a test planted a bug there.
        #[cfg(feature = "mutations")]
        let q_positions =
            crate::mutation::query_positions(c, &mut g, positions, start_pos, batch, &mut step_i32);
        #[cfg(not(feature = "mutations"))]
        let q_positions = positions;
        let dsv4_tiers = c.deepseek4.then(|| {
            super::dsv4_emit::Dsv4Tiers::new(
                &mut g,
                c,
                l_first..l_end,
                start_pos,
                batch,
                max_ctx,
                k_fmt,
                &mut step_i32,
            )
        });

        let cx = DeclareCtx {
            c,
            wspecs,
            layer_has_epb,
            has_wv,
            has_wk,
            has_k_norm,
            fuse_qkv,
            fuse_gu,
            gpu_embed,
            untied_lm,
            gpu_ple,
            gpu_sc,
            batch,
        };
        let Declared {
            weights,
            lw,
            w_out_norm,
            w_lm,
            hc_head,
            w_embd,
            w_ple,
            sc_pre_norm_id,
            sc_gate_id,
            sc_up_id,
            sc_down_id,
            sc_embt_id,
            mp_w,
            pn_w,
            v_ones,
            router_ones,
            qk_ones,
            hc_ones,
            mla_q_gain,
            ix_q_gain,
            hadamard,
            exl3_signs,
        } = declare_weights(&mut g, &cx);
        // `logits_rows == 0` (task #27): a HEADLESS graph — the chunked batched-prefill path,
        // whose per-chunk logits nothing ever consumes (the sampler reads the decode loop's own
        // fresh logits for the LAST prompt token; earlier rows' logits were always discarded).
        // No logits Output is declared and the whole LM-head tail (output_norm RmsNorm over the
        // chunk, last-row Copy, vocab-wide Linear, Softcap, sampling ops) is skipped — the
        // graph's effect is purely its KV writes.
        let logits = (logits_rows > 0).then(|| g.output(f32d(c.vocab * logits_rows)));

        // scratch (sized to the per-layer max × batch; ops reallocate dst, so these are upper bounds)
        let hn = g.internal(f32d(batch * ne));
        // Native EXL3: the activation before and after each trellis `Linear`, in the rotated
        // basis, as wide as the widest input and output of the projections that use them.
        let exl3_rot = (!exl3_signs.is_empty()).then(|| super::exl3::Rotations {
            signs: exl3_signs,
            x_rot: g.internal(f32d(batch * ne.max(nff).max(max_qrow))),
            y_rot: g.internal(f32d(batch * ne.max(nff).max(max_qrow).max(max_kvrow))),
        });
        // One dense transformer projection: `dst = x · Wᵀ`, between its rotations when native.
        let lin = |g: &mut Graph,
                   x: TensorId,
                   weight: TensorId,
                   dst: TensorId,
                   m: usize,
                   in_f: usize,
                   out_f: usize| match &exl3_rot {
            Some(rot) => rot.linear(g, x, weight, dst, m, in_f, out_f),
            None => g.push(Op::Linear {
                x,
                weight,
                dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            }),
        };
        let q = g.internal(f32d(batch * max_qrow));
        let k = g.internal(f32d(batch * max_kvrow));
        let v = g.internal(f32d(batch * max_kvrow));
        // QkNorm+RoPE writes f16 (the GPU `qk_norm_rope` is f32-in→f16-out, can't be in place; the GPU
        // attention reads f16 q). q16/k16 hold the f16 normed+roped q/k for the q/k-norm (qwen3/gemma)
        // path; the llama RoPE-only path stays in f32 q/k. Free on the CPU (its store is f32 regardless).
        let q16 = g.internal(f16d(batch * max_qrow));
        let k16 = g.internal(f16d(batch * max_kvrow));
        let attn = g.internal(f32d(batch * max_qrow));
        // DeepSeek2 MLA scratch: mla_q (f32 query with [nope|rope] per head, roped by the kernel),
        // mla_k16 (f32 K row staging; cast to f16 only at WriteKv — raw wkv_a_mqa outputs exceed f16 max before RMSNorm), mla_kv_cmpr (f32 latent for norm), mla_rope (f32 k_pe).
        let mla_q = if mla_qrow > 0 {
            Some(g.internal(f32d(batch * mla_qrow)))
        } else {
            None
        };
        let mla_k16 = if mla_key_len > 0 {
            Some(g.internal(f32d(batch * mla_key_len)))
        } else {
            None
        };
        let mla_kv_cmpr = if c.deepseek2 {
            Some(g.internal(f32d(batch * c.kv_lora_rank)))
        } else {
            None
        };
        let mla_rope = if c.deepseek2 {
            Some(g.internal(f32d(batch * c.qk_rope_dim)))
        } else {
            None
        };
        // DeepSeek V4 scratch (docs/models/deepseek-v4.md § "The ratio-0 layer emit"), all f32 and
        // all `.max(1)`-guarded so a non-V4 model (`hc_mult`/`o_lora_rank`/… all 0) still gets
        // valid, harmlessly-tiny allocations — the same convention as the E2B/qwen35 scratch
        // above.
        //
        //   hcr[0..2]  [batch, hc_mult*n_embd]  the widened residual stream, PING-PONGED: every
        //              output element of `Op::HyperConnectPost` reads every `src` stream of its
        //              `residual`, so it cannot run in place. Each layer wraps exactly TWO
        //              sublayers, so the parity returns to `hcr[0]` at every layer boundary and
        //              the pair is a fixed a→b→a per layer rather than a running index.
        //   hc_normed  [batch, hc_mult*n_embd]  weightless RMSNorm of the stream, the mix input
        //   hc_mixes   [batch, (2+hc)*hc]       the mixing matmul's output (wrapping form)
        //   hc_hmixes  [batch, hc]              ditto for the model head (`gates: None`)
        //   hc_pre / hc_post   [batch, hc]      collapse weights / per-stream output gates
        //   hc_comb    [batch, hc, hc]          Sinkhorn-normalised mixing matrix
        let hcw = c.hc_mult * ne;
        // `hcr[0]` is where the stream stands at every layer boundary, so it is the one a partial
        // span carries (`hc_carry`).
        let hcr = [
            if hc_carry {
                g.input(f32d(batch * hcw))
            } else {
                g.internal(f32d(batch * hcw.max(1)))
            },
            g.internal(f32d(batch * hcw.max(1))),
        ];
        let hc_normed = g.internal(f32d(batch * hcw.max(1)));
        let hc_mixes = g.internal(f32d(batch * ((2 + c.hc_mult) * c.hc_mult).max(1)));
        let hc_hmixes = g.internal(f32d(batch * c.hc_mult.max(1)));
        let hc_pre = g.internal(f32d(batch * c.hc_mult.max(1)));
        let hc_post = g.internal(f32d(batch * c.hc_mult.max(1)));
        let hc_comb = g.internal(f32d(batch * (c.hc_mult * c.hc_mult).max(1)));
        //   d4_qa      [batch, q_lora_rank]     the normed low-rank query intermediate
        //   d4_kv      [batch, head_dim]        the single MQA key/value row
        //   d4_rq      [batch, n_head*rope_dim] the rope TAIL of every q head, packed
        //   d4_rkv     [batch, rope_dim]        the rope tail of the kv row
        //   d4_xg      [batch, hd_g]            one output-projection group's slice of `attn`
        //   d4_og      [batch, o_lora_rank]     that group's low-rank output
        //   d4_oa      [batch, o_group_count*o_lora_rank]  all groups' outputs, concatenated
        let d4_qa = g.internal(f32d(batch * c.q_lora_rank.max(1)));
        let d4_kv = g.internal(f32d(batch * c.head_dim.max(1)));
        let d4_rq = g.internal(f32d(batch * (nh * c.rope_dim).max(1)));
        let d4_rkv = g.internal(f32d(batch * c.rope_dim.max(1)));
        // `o_group_count` is 0 on every non-V4 model (and refused as 0 on a V4 one), so this is
        // the harmless-allocation guard the rest of this block uses, not a real division.
        let d4_hdg = (nh * c.head_dim).checked_div(c.o_group_count).unwrap_or(0);
        let d4_xg = g.internal(f32d(batch * d4_hdg.max(1)));
        let d4_og = g.internal(f32d(batch * c.o_lora_rank.max(1)));
        let d4_oa = g.internal(f32d(batch * (c.o_group_count * c.o_lora_rank).max(1)));
        // deepseek32 lightning-indexer scratch. All f32: the k row is LayerNormed (so it never
        // leaves f16 range) but staying f32 also keeps the `Rope → WriteKv` peephole off it —
        // that fusion only fires on an f16 rope dst, and its fused kernels have no NEOX build.
        //   ix_q    [batch, indexer_n_head * indexer_head_size]  queries, roped in place
        //   ix_k    [batch, indexer_head_size]                   the ONE shared key row (MQA)
        //   ix_w    [batch, indexer_n_head]                      per-head weights (indexer_proj·x)
        //   ix_topk [batch, top_k]                               i32 selected key indices
        //   ix_mask [batch, kv_len]                              additive score mask for Op::Mla
        // `ix_topk`/`ix_mask` are sized by the SELECTION, so they scale with the context, not with
        // the model: `batch * kv_len` f32 is the mask's whole cost (see `Op::TopkMask`).
        let ix_top_k = c.indexer_top_k.min(start_pos + batch);
        let (ix_q, ix_k, ix_w, ix_topk, ix_mask) = if c.deepseek32 {
            (
                Some(g.internal(f32d(batch * c.indexer_n_head * c.indexer_head_size))),
                Some(g.internal(f32d(batch * c.indexer_head_size))),
                Some(g.internal(f32d(batch * c.indexer_n_head))),
                Some(g.internal(TensorDesc::new(vec![batch * ix_top_k], DType::I32))),
                Some(g.internal(f32d(batch * (start_pos + batch)))),
            )
        } else {
            (None, None, None, None, None)
        };
        // Fused-QKV prefill staging: the wide GEMM writes [batch, qrow+2·kvrow] here, then three
        // CopyStrided ops split it into q/k/v. Decode (batch==1) skips it (offset GEMVs).
        let qkvbuf = if fuse_qkv && batch > 1 {
            Some(g.internal(f32d(batch * (max_qrow + 2 * max_kvrow))))
        } else {
            None
        };
        // Separate gate/up scratch, or one combined [batch, 2*nff] gu buffer when fused — declare
        // only the shape in use (Internal buffers are allocated by the backend even if never read).
        let (gbuf, ubuf, gubuf) = if fuse_gu {
            let gu = g.internal(f32d(batch * 2 * nff));
            (gu, gu, gu)
        } else {
            let gb = g.internal(f32d(batch * nff));
            let ub = g.internal(f32d(batch * nff));
            (gb, ub, gb)
        };
        let actbuf = g.internal(f32d(batch * nff));
        let sub = g.internal(f32d(batch * ne));
        // E2B per-layer embed scratch: gate `[npl]` and projected `[ne]`.
        let plg = g.internal(f32d(batch * npl.max(1)));
        let plp = g.internal(f32d(batch * ne));

        // diffusion-gemma dual-FFN scratch (see docs/models/diffusion-gemma.md's FFN wiring): the dense
        // branch's own output (`d_out`, before summing with the MoE branch), the router's own
        // input row (`router_tmp` — a DIFFERENT normalization of `attn_out` than either FFN
        // branch reads), the MoE branch's input (`moe_in`) and raw output (`moe_out`). Harmlessly
        // allocated (but unused) on every other arch, like the E2B/qwen35 scratch above.
        let d_out = g.internal(f32d(batch * ne));
        let router_tmp = g.internal(f32d(batch * ne));
        let moe_in = g.internal(f32d(batch * ne));
        let moe_out = g.internal(f32d(batch * ne));
        // qwen35moe shared-expert gate scratch: one raw (pre-sigmoid) logit per token, the
        // `Op::Linear(out_f=1)` output that `Op::MoeSharedExpertAdd` sigmoids — see its doc.
        // Harmlessly allocated (but unused) on every other arch, like the scratch above.
        let shexp_gate = g.internal(f32d(batch));

        // qwen35 attention out-gate scratch (the interleaved q+gate trap — see docs/models/qwen35.md):
        // `qg` holds the RAW `attn_q` projection (`[batch, nh*2*hd]`, q and gate interleaved per
        // head); `gate_a` holds the split-out gate, packed like `q` (`[batch, nh*hd]`), consumed by
        // the post-attention `GatedAct(Sigmoid)`. Unused (but harmlessly allocated) on every other
        // arch, exactly like the E2B scratch above.
        let qg = g.internal(f32d(batch * max_qrow * 2));
        let _gate_a = g.internal(f32d(batch * max_qrow));

        // qwen35 gated-DeltaNet mixer scratch (see docs/models/qwen35.md), reused across every DeltaNet
        // layer exactly like `hn`/`sub` above (qwen35's SSM dims are uniform across layers, unlike
        // gemma4's per-layer varying attention dims). `.max(1)`-guarded so a non-qwen35 model (every
        // q35_* dim is 0) still gets a valid, harmlessly-tiny allocation.
        let q35_cc = c.q35_conv_channels();
        let q35_di = c.ssm_d_inner;
        let q35_nk = c.q35_num_k_heads();
        let q35_kd = c.q35_head_k_dim();
        let q35_nv = c.q35_num_v_heads();
        let q35_vd = c.q35_head_v_dim();
        let q35_keydim = q35_nk * q35_kd;
        let dn_qkvbuf = g.internal(f32d(batch * q35_cc.max(1)));
        let dn_zbuf = g.internal(f32d(batch * q35_di.max(1)));
        let dn_convout = g.internal(f32d(batch * q35_cc.max(1)));
        let dn_qbuf = g.internal(f32d(batch * q35_keydim.max(1)));
        let dn_kbuf = g.internal(f32d(batch * q35_keydim.max(1)));
        let dn_vbuf = g.internal(f32d(batch * (q35_nv * q35_vd).max(1)));
        let dn_bbuf = g.internal(f32d(batch * q35_nv.max(1)));
        let dn_abuf = g.internal(f32d(batch * q35_nv.max(1)));
        let dn_out = g.internal(f32d(batch * (q35_nv * q35_vd).max(1)));
        // LFM3 scratch, declared only for LFM3: the short convolution's B | C | X in-projection and
        // its output, and the attention layers' per-head gate logits.
        let lfm_scratch = c.lfm3.then(|| {
            (
                g.internal(f32d(batch * 3 * ne)),
                g.internal(f32d(batch * ne)),
                g.internal(f32d(batch * nh)),
            )
        });

        let eps = c.rms_eps;

        // DeepSeek V4 hyper-connection WRAP-PRE: everything between the widened residual `res` and
        // the single `[batch, n_embd]` vector `dst` a sublayer consumes.
        //
        //   normed = rmsnorm(res flattened to hc_mult*n_embd)     (weightless — `hc_ones`)
        //   mixes  = normed · triple.fn                            [(2+hc)*hc]
        //   (pre, post, comb) = HyperConnectMix(mixes, scale, base)
        //   dst    = Σ_h res[·, h, ·] * pre[·, h]
        //
        // `post`/`comb` stay in `hc_post`/`hc_comb` for the matching `Op::HyperConnectPost` that
        // closes this wrap. The two wraps of a layer are strictly sequential (attention's Post runs
        // before the FFN's Mix overwrites them), which is what lets one pair of buffers serve both.
        let hc_wrap_pre = |g: &mut Graph, t: &HcTriple, res: TensorId, dst: TensorId| {
            let ones = hc_ones.expect("deepseek4 build always declares hc_ones");
            g.push(Op::RmsNorm {
                x: res,
                weight: ones,
                dst: hc_normed,
                rows: batch as u32,
                dim: hcw as u32,
                eps,
            });
            g.push(Op::Linear {
                x: hc_normed,
                weight: t.w_fn,
                dst: hc_mixes,
                m: batch as u32,
                in_f: hcw as u32,
                out_f: ((2 + c.hc_mult) * c.hc_mult) as u32,
                w_off: 0,
            });
            g.push(Op::HyperConnectMix {
                mixes: hc_mixes,
                scale: t.scale,
                base: t.base,
                pre: hc_pre,
                gates: Some(HyperGates {
                    post: hc_post,
                    comb: hc_comb,
                }),
                rows: batch as u32,
                hc: c.hc_mult as u32,
                eps: c.hc_eps,
                n_iter: c.hc_sinkhorn_iters as u32,
            });
            g.push(Op::HyperConnectPre {
                x: res,
                weights: hc_pre,
                dst,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        };

        // Everything from here to the layer loop is the PROLOGUE: it produces the layer stack's
        // input from the token ids, so it belongs to the span that starts at layer 0. A later span
        // reads the residual stream the earlier one left in the bound `hidden` buffer instead.
        let prologue = l_first == 0;
        // GPU embed gather: materialize `hidden` from the token ids ON the device — the first op
        // of the graph, so every consumer below is unchanged. Bakes Gemma's sqrt(n_embd) scale.
        if let (Some(ids), Some(tbl), true) = (tok_ids, w_embd, prologue) {
            g.push(Op::EmbedGather {
                ids,
                table: tbl,
                dst: hidden,
                rows: batch as u32,
                ne: ne as u32,
                scale: if gemma { (ne as f32).sqrt() } else { 1.0 },
            });
        }
        // gemma4-E2B: the per-layer token rows from the resident table — same gather, same ids,
        // scale = sqrt(npl) (mirrors the host `e2b_ipl_rows`).
        if pl_gathered && prologue {
            if let (Some(ids), Some(tbl), Some(dst)) = (tok_ids, w_ple, pl_tok_in) {
                g.push(Op::EmbedGather {
                    ids,
                    table: tbl,
                    dst,
                    rows: batch as u32,
                    ne: (c.n_layer * npl) as u32,
                    scale: (npl as f32).sqrt(),
                });
            }
        }
        // Prism `prism.hadamard` version 2: `token_embd` holds latent rows, so the looked-up rows
        // (gathered here or on the host) take the inverse transform before the first layer.
        if let Some(h) = hadamard.as_ref().filter(|h| prologue && h.latent_embd) {
            h.inverse(&mut g, hidden, hidden, batch, ne);
        }

        // gemma4 E2B prologue: compute the full per-(token,layer) input vector `per_layer_inp`
        // ([batch, n_layer*npl]) that the layer loop below consumes, on the GPU — matches
        // llama.cpp's split (host: gather+dequant the per-layer token embedding row; GPU: the
        // model_proj GEMV + RMSNorm + combine). `hidden` here is already the scaled token
        // embedding (`emb = token_embd[tok] * embed_scale`), so it IS the `emb` the host version
        // used to dot against `model_proj`.
        let per_layer_inp =
            if let (Some(mp_w), Some(pn_w), Some(pl_tok_in)) = (mp_w, pn_w, pl_tok_in) {
                let nlnpl = c.n_layer * npl;
                let acc = g.internal(f32d(batch * nlnpl));
                g.push(Op::Linear {
                    x: hidden,
                    weight: mp_w,
                    dst: acc,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nlnpl as u32,
                    w_off: 0,
                });
                g.push(Op::Scale {
                    x: acc,
                    dst: acc,
                    s: 1.0 / (ne as f32).sqrt(),
                    n: (batch * nlnpl) as u32,
                });
                let normed = g.internal(f32d(batch * nlnpl));
                g.push(Op::RmsNorm {
                    x: acc,
                    weight: pn_w,
                    dst: normed,
                    rows: (batch * c.n_layer) as u32,
                    dim: npl as u32,
                    eps,
                });
                let ipl = g.internal(f32d(batch * nlnpl));
                g.push(Op::Add {
                    a: normed,
                    b: pl_tok_in,
                    dst: ipl,
                    n: (batch * nlnpl) as u32,
                });
                g.push(Op::Scale {
                    x: ipl,
                    dst: ipl,
                    s: 1.0 / 2f32.sqrt(),
                    n: (batch * nlnpl) as u32,
                });
                Some(ipl)
            } else {
                None
            };

        // Phase-B perf: DiffusionGemma in-graph canvas embedding (ported from the reference's
        // `dg_canvas_embed` in diffusion-gemma.cpp — see docs/models/diffusion-gemma.md's Phase-B).
        // `hidden` at this point holds ONLY the raw scaled canvas embedding
        // (`embed(tok)·√n_embd`, no SC add, no norm — the host caller uploads exactly that
        // instead of the Phase-A fully-baked residual). Runs BEFORE the layer loop below, which
        // reads/mutates `hidden` in place exactly as every other caller's — no change needed
        // there.
        if let (Some(sc_on), true) = (gpu_sc, prologue) {
            if sc_on {
                let sc_logits_in =
                    sc_logits_in.expect("gpu_sc(true) plan always declares sc_logits_in");
                let sc_embt = sc_embt_id.expect("gpu_sc(true) plan always declares sc_embt_id");
                let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = (
                    sc_pre_norm_id.expect("diffusion-gemma always declares sc_pre_norm_id"),
                    sc_gate_id.expect("diffusion-gemma always declares sc_gate_id"),
                    sc_up_id.expect("diffusion-gemma always declares sc_up_id"),
                    sc_down_id.expect("diffusion-gemma always declares sc_down_id"),
                );
                let vocab = c.vocab;
                // probs = softmax(sc_logits * scale). `dyn_sc_scale`: `scale_buf` reads temp_inv
                // from a device buffer per step (Vulkan) — `scale: 1.0` below is then ignored.
                // Otherwise temp_inv was already applied on the host, so `scale: 1.0` is the real
                // value (see `sc_logits_in`'s doc / Metal's path).
                let probs = g.internal(f32d(batch * vocab));
                g.push(Op::Softmax {
                    x: sc_logits_in,
                    dst: probs,
                    rows: batch as u32,
                    dim: vocab as u32,
                    scale: 1.0,
                    scale_buf: temp_inv_id,
                });
                // soft = (probs @ sc_embT) * sqrt(n_embd) — sc_embT is [n_embd, n_vocab]
                // (Op::Linear's `weight: [out_f, in_f]` convention), so this is exactly the
                // reference's `ggml_mul_mat(sc_embT, probs)`.
                let soft = g.internal(f32d(batch * ne));
                g.push(Op::Linear {
                    x: probs,
                    weight: sc_embt,
                    dst: soft,
                    m: batch as u32,
                    in_f: vocab as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                g.push(Op::Scale {
                    x: soft,
                    dst: soft,
                    s: (ne as f32).sqrt(),
                    n: (batch * ne) as u32,
                });
                // sc_pre_norm: a NORMAL (weighted) rmsnorm — unlike the canvas embedding's
                // weightless one below.
                let sc_normed = g.internal(f32d(batch * ne));
                g.push(Op::RmsNorm {
                    x: soft,
                    weight: sc_pre_norm_id,
                    dst: sc_normed,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
                // Gated-GELU MLP: down(gelu_tanh(gate·normed) * (up·normed)).
                let sc_g = g.internal(f32d(batch * nff));
                let sc_u = g.internal(f32d(batch * nff));
                g.push(Op::Linear {
                    x: sc_normed,
                    weight: sc_gate_id,
                    dst: sc_g,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nff as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: sc_normed,
                    weight: sc_up_id,
                    dst: sc_u,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nff as u32,
                    w_off: 0,
                });
                let sc_act = g.internal(f32d(batch * nff));
                g.push(Op::GatedAct {
                    gate: sc_g,
                    up: sc_u,
                    dst: sc_act,
                    rows: batch as u32,
                    nff: nff as u32,
                    act: Activation::Gelu,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                let sc_sig = g.internal(f32d(batch * ne));
                g.push(Op::Linear {
                    x: sc_act,
                    weight: sc_down_id,
                    dst: sc_sig,
                    m: batch as u32,
                    in_f: nff as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                g.push(Op::Add {
                    a: hidden,
                    b: sc_sig,
                    dst: hidden,
                    n: (batch * ne) as u32,
                });
            }
            // weightless canvas-embed post-norm (no scale weight — matches `dg_canvas_embed`
            // exactly). Reuses `router_ones` (the same ne-wide ones vector diffusion-gemma
            // already declares for the MoE router's weightless norm) instead of a new weight.
            let ones =
                router_ones.expect("diffusion-gemma gpu_sc build always declares router_ones");
            g.push(Op::RmsNorm {
                x: hidden,
                weight: ones,
                dst: hidden,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
        }

        // DeepSeek V4: WIDEN the embedding into the `hc_mult` parallel residual streams the layer
        // stack carries. Every stream starts as a copy of `hidden`; the model head collapses them
        // back into `hidden` after the last layer.
        //
        // Replicating the input across streams matches the reference: llama.cpp's graph prologue
        // `ggml_repeat_4d`s the token embedding to `[n_embd, hc, n_tokens]` (`hc_init`;
        // `docs/models/deepseek-v4.md` § "The ratio-0 layer emit"). It is also what the
        // hyper-connections formulation calls for and what makes the head's collapse a partition of
        // unity at depth 0. Part of the prologue: a span past layer 0 reads the stream an earlier
        // span left in `hcr[0]`.
        if c.deepseek4 && prologue {
            for h in 0..c.hc_mult {
                g.push(Op::CopyStrided {
                    src: hidden,
                    src_off: 0,
                    src_stride: ne as u32,
                    dst: hcr[0],
                    dst_off: (h * ne) as u32,
                    dst_stride: hcw as u32,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }

        for (l, lw) in lw.iter().enumerate().take(l_end).skip(l_first) {
            // Per-layer dims (gemma4 SWA vs full; uniform for every other model).
            let hd = c.layer_head_dim(l);
            let nkv = c.layer_n_kv(l);
            let kvrow = nkv * hd;
            let qrow = nh * hd;
            let nff_l = c.layer_n_ff(l);
            let theta = c.layer_rope_theta(l); // gemma dual-rope (SWA 1e4 / full 1e6); uniform else
            let rope_dim = c.layer_rope_dim(l);
            // EVERY deepseek4 layer is sliding-window (`set_swa_pattern(0)`) — never `Causal`.
            let swa = (gemma || c.deepseek4 || c.lfm3) && c.is_swa_layer(l);
            // NoPE layers (llama4 iRoPE's global layers, smollm3's) skip rope entirely; llama4's
            // rope (local) layers apply a weightless per-head L2-norm to Q/K AFTER rope
            // (`Llama4TextL2Norm`). `l2norm` is the ones-vector handle on llama4 rope layers,
            // `None` on NoPE layers and every other model.
            let nope = c.is_nope_layer(l);
            let l2norm = if nope { None } else { qk_ones };
            // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md): every canvas query attends
            // the SAME fixed bidirectional range `[lo, kv_len)` — `lo = 0` on full-attention
            // layers (every prompt + canvas key visible), `lo = max(0, P-(n_swa-1))` on SWA
            // layers (only the last `n_swa-1` prompt positions, but every canvas key — canvas
            // keys live in `[P, kv_len)` ⊆ `[lo, kv_len)` on both layer types since `lo <= P`).
            // `start_pos` IS `P` here (the denoise batch starts right after the cached prompt).
            let mask = if denoise {
                let lo = if swa {
                    start_pos.saturating_sub(c.swa_window.saturating_sub(1))
                } else {
                    0
                };
                AttnMask::Canvas { lo }
            } else if swa {
                AttnMask::SlidingWindow(c.swa_window)
            } else {
                AttnMask::Causal
            };
            #[cfg(feature = "mutations")]
            let mask = crate::mutation::attention_mask(c, mask);
            // gemma4: attn scale 1.0 (QK-norm controls magnitude); everyone else 1/√hd. A YaRN
            // file's rope magnitude reaches the score as `yarn_score_gain_for` (1 without YaRN,
            // and on a NoPE layer, which ropes nothing).
            let scale = if gemma4 {
                1.0
            } else {
                1.0 / (hd as f32).sqrt() * c.yarn_score_gain_for(l)
            };
            // gemma4 proportional-RoPE and LFM3's `rope_freqs` apply only on full-attention layers
            // (both loaders create the tensor for the non-window layers alone); llama/llama4's
            // factors on every layer that ropes (a NoPE layer emits no rope at all).
            // `rope_freqs` is `None` for every other arch (see `session_stable`).
            // gemma3's `linear` divisor is the same kind of per-layer input: global layers only.
            let layer_ff = if ((gemma4 || c.lfm3) && swa)
                || (c.linear_rope_divisors().is_some() && !c.layer_linear_rope(l))
            {
                None
            } else {
                rope_freqs
            };
            // DeepSeek V4's per-layer SwiGLU clamps: `swiglu_clamp_exp[il]` on the ROUTED experts
            // and `swiglu_clamp_shexp[il]` on the shared one — two different hparam arrays, so the
            // two can differ within a layer. `infr_core::graph::swiglu_clamp` owns the
            // `limit > 1e-6` disabled gate; passing a non-clamping layer's raw 0.0 through as
            // `Some(0.0)` would clamp that whole FFN to zero. `None` for every other arch.
            let (clamp_exp, clamp_shexp) = if c.deepseek4 {
                (
                    infr_core::graph::swiglu_clamp(c.swiglu_clamp_exp[l]),
                    infr_core::graph::swiglu_clamp(c.swiglu_clamp_shexp[l]),
                )
            } else {
                (None, None)
            };
            // attn input norm. DeepSeek V4 reads the widened residual through its attention
            // hyper-connection wrap instead of reading `hidden` directly: the wrap collapses the
            // `hc_mult` streams into `hn`, and `attn_norm` then normalises that.
            let attn_in = if let Some(hcl) = &lw.hc {
                hc_wrap_pre(&mut g, &hcl.attn, hcr[0], hn);
                hn
            } else {
                hidden
            };
            g.push(Op::RmsNorm {
                x: attn_in,
                weight: lw.attn_norm,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
            // gemma4 E2B KV-layer sharing: shared layers compute Q only and attend to an earlier
            // layer's cache. `own_kv`/`kv_src` are `true`/`l` for every layer of a non-sharing model.
            let own_kv = c.has_own_kv(l);
            let kv_src = c.kv_src_layer(l);
            // Prism `prism.hadamard`: a folded weight reads its input transformed. The mixer's
            // input projections share one transformed copy of `hn`; DeltaNet's alpha/beta, never
            // folded, read `hn` itself.
            let hfold = |site| c.hadamard.as_ref().is_some_and(|h| h.folded(l, site));
            let mix_x = match &hadamard {
                Some(h) if hfold(Site::MixerIn) => h.forward(&mut g, hn, batch, ne),
                _ => hn,
            };
            let cx = MixerCtx {
                c,
                batch,
                start_pos,
                ne,
                nh,
                eps,
                hn,
                sub,
                q,
                q16,
                attn,
                positions,
                yarn_ff,
                k_cache: &k_cache,
                v_cache: &v_cache,
                l,
                mix_x,
                theta,
                mask,
                hadamard: &hadamard,
                hfold: &hfold,
                lfm_scratch,
            };
            if let MixerW::DeltaNet(dw) = &lw.mixer {
                let scratch = DeltaScratch {
                    dn_qkvbuf,
                    dn_zbuf,
                    dn_convout,
                    dn_qbuf,
                    dn_kbuf,
                    dn_vbuf,
                    dn_bbuf,
                    dn_abuf,
                    dn_out,
                    q35_cc,
                    q35_di,
                    q35_nk,
                    q35_kd,
                    q35_nv,
                    q35_vd,
                    q35_keydim,
                };
                emit_deltanet(
                    &mut g,
                    &cx,
                    &scratch,
                    dw,
                    delta_strided_ok,
                    fuse_gated_rmsnorm,
                );
            } else if let MixerW::ShortConv(sw) = &lw.mixer {
                emit_shortconv(&mut g, &cx, sw);
            } else if let MixerW::Dsv4(mw) = &lw.mixer {
                let scratch = Dsv4Scratch {
                    d4_qa,
                    d4_kv,
                    d4_rq,
                    d4_rkv,
                    d4_xg,
                    d4_og,
                    d4_oa,
                };
                emit_dsv4(&mut g, &cx, &scratch, mw, &dsv4_tiers, &comp);
            } else if let MixerW::Mla(mw) = &lw.mixer {
                let scratch = MlaScratch {
                    mla_q,
                    mla_k16,
                    mla_kv_cmpr,
                    mla_rope,
                    ix_q,
                    ix_k,
                    ix_w,
                    ix_topk,
                    ix_mask,
                    ix_top_k,
                    mla_q_gain,
                    ix_q_gain,
                };
                emit_mla(&mut g, &cx, &scratch, mw);
            } else {
                let MixerW::Attn(aw) = &lw.mixer else {
                    unreachable!("every other mixer is handled above")
                };
                let scratch = AttnScratch {
                    qkvbuf,
                    k,
                    v,
                    qg,
                    k16,
                    v_ones,
                    q_positions,
                    fuse_qkv,
                };
                let layer = AttnLayer {
                    qrow,
                    kvrow,
                    hd,
                    nkv,
                    own_kv,
                    kv_src,
                    nope,
                    rope_dim,
                    layer_ff,
                    l2norm,
                    scale,
                };
                emit_attention(&mut g, &cx, &scratch, &layer, lw, aw, &lin);
            } // else (MixerW::Attn) — matches the `if let MixerW::DeltaNet` above
              // gemma sandwich: post-attention norm on the sublayer output BEFORE the residual add.
            if let Some(pa) = lw.post_attn {
                g.push(Op::RmsNorm {
                    x: sub,
                    weight: pa,
                    dst: sub,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // DeepSeek V4: `x = x + f(x)` is replaced by the hyper-connection POST, which writes
            // the sublayer output back across ALL `hc_mult` streams while mixing them among
            // themselves. It cannot run in place — every output element reads every `src` stream of
            // `residual` — so the widened stream ping-pongs `hcr[0] -> hcr[1]` here and
            // `hcr[1] -> hcr[0]` at the FFN tail below, returning to `hcr[0]` at each layer
            // boundary. The FFN's own wrap then collapses the NEW stream into `hn`.
            if let Some(hcl) = &lw.hc {
                g.push(Op::HyperConnectPost {
                    x: sub,
                    residual: hcr[0],
                    post: hc_post,
                    comb: hc_comb,
                    dst: hcr[1],
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
                hc_wrap_pre(&mut g, &hcl.ffn, hcr[1], hn);
                g.push(Op::RmsNorm {
                    x: hn,
                    weight: lw.ffn_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            } else {
                #[cfg(feature = "mutations")]
                let keep_residual = crate::mutation::keeps_attn_residual(c, l);
                #[cfg(not(feature = "mutations"))]
                let keep_residual = true;
                if keep_residual {
                    g.push(Op::Add {
                        a: hidden,
                        b: sub,
                        dst: hidden,
                        n: (batch * ne) as u32,
                    });
                }
                // ffn
                g.push(Op::RmsNorm {
                    x: hidden,
                    weight: lw.ffn_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // Prism `prism.hadamard`: the FFN's folded projections read their inputs transformed.
            let ffn_x = match &hadamard {
                Some(h) if hfold(Site::FfnIn) => h.forward(&mut g, hn, batch, ne),
                _ => hn,
            };
            let down_x = |g: &mut Graph| match &hadamard {
                Some(h) if hfold(Site::FfnDown) => h.forward(g, actbuf, batch, nff_l),
                _ => actbuf,
            };
            match lw.ffn {
                FfnW::DenseFused { wgu, wdown } => {
                    g.push(Op::Linear {
                        x: ffn_x,
                        weight: wgu,
                        dst: gubuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: (2 * nff_l) as u32,
                        w_off: 0,
                    });
                    g.push(Op::GatedActFused {
                        gu: gubuf,
                        dst: actbuf,
                        rows: batch as u32,
                        nff: nff_l as u32,
                        act,
                        swiglu_clamp: None,
                    });
                    // bitnet SubLN: RMSNorm the FFN intermediate (`actbuf`, width `nff_l`) BEFORE
                    // the down projection — matches llama.cpp `build_bitnet`'s `ffn_sub_norm`.
                    if let Some(fsn) = lw.ffn_sub_norm {
                        g.push(Op::RmsNorm {
                            x: actbuf,
                            weight: fsn,
                            dst: actbuf,
                            rows: batch as u32,
                            dim: nff_l as u32,
                            eps,
                        });
                    }
                    let down_in = down_x(&mut g);
                    g.push(Op::Linear {
                        x: down_in,
                        weight: wdown,
                        dst: sub,
                        m: batch as u32,
                        in_f: nff_l as u32,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                }
                FfnW::Dense { wgate, wup, wdown } => {
                    lin(&mut g, ffn_x, wgate, gbuf, batch, ne, nff_l);
                    lin(&mut g, ffn_x, wup, ubuf, batch, ne, nff_l);
                    g.push(Op::GatedAct {
                        gate: gbuf,
                        up: ubuf,
                        dst: actbuf,
                        rows: batch as u32,
                        nff: nff_l as u32,
                        act,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: None,
                    });
                    // bitnet SubLN: RMSNorm the FFN intermediate BEFORE the down projection (see the
                    // `FfnW::DenseFused` arm above; same `ffn_sub_norm` from llama.cpp `build_bitnet`).
                    if let Some(fsn) = lw.ffn_sub_norm {
                        g.push(Op::RmsNorm {
                            x: actbuf,
                            weight: fsn,
                            dst: actbuf,
                            rows: batch as u32,
                            dim: nff_l as u32,
                            eps,
                        });
                    }
                    let down_in = down_x(&mut g);
                    lin(&mut g, down_in, wdown, sub, batch, nff_l, ne);
                }
                FfnW::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    exp_probs_b,
                    tid2eid,
                    shexp,
                } => {
                    let mc = c.moe.expect("moe layer without MoeConfig");
                    // With a shared expert, the routed branch lands in `moe_out` and
                    // `Op::MoeSharedExpertAdd` combines it into `sub` below; with none (qwen3moe)
                    // it writes `sub` directly, unchanged from before this arm grew a `shexp` field.
                    let moe_dst = if shexp.is_some() { moe_out } else { sub };
                    // DeepSeek V4 hash routing: this layer's experts are the token's row of
                    // `ffn_gate_tid2eid`, not the router's top-k. `Op::GatherI32` reads that row
                    // out of the I32 table by TOKEN ID — llama.cpp's
                    // `ggml_get_rows(layer.ffn_gate_tid2eid, inp_tokens)` — into the
                    // `[batch, n_used]` selection `Op::MoeFfn::expert_ids` consumes. `exp_probs_b`
                    // is `None` on such a layer by construction (the file carries one tensor or the
                    // other), which is also what the op requires: a bias only ranks a selection
                    // nothing is ranking here.
                    let expert_ids = tid2eid.map(|table| {
                        let ids = tok_ids.expect(
                            "a hash-routed layer declares the token-id input (hash_gather)",
                        );
                        let sel = g.internal(TensorDesc::new(vec![batch, mc.n_used], DType::I32));
                        g.push(Op::GatherI32 {
                            ids,
                            table,
                            dst: sel,
                            rows: batch as u32,
                            ne: mc.n_used as u32,
                        });
                        sel
                    });
                    // The teacher-forced harness (`RouteTap`): read the router's own selection
                    // back and, on a forced run, take the reference's in its place. A selection
                    // that is supplied leaves the bias and the groups nothing to rank, which is
                    // also what the op requires then.
                    let forced = match (route_ask, expert_ids) {
                        (Some(ask), None) => emit_route(
                            &mut g,
                            ask,
                            &mut route_h,
                            l,
                            batch,
                            ne,
                            &mc,
                            hn,
                            router,
                            exp_probs_b,
                        ),
                        _ => None,
                    };
                    let (expert_ids, exp_probs_b, groups) = match forced {
                        Some(ids) => (Some(ids), None, (0, 0)),
                        None => (
                            expert_ids,
                            exp_probs_b,
                            (mc.n_expert_groups, mc.n_expert_groups_used),
                        ),
                    };
                    g.push(Op::MoeFfn {
                        x: hn,
                        router_x: hn, // qwen3moe/qwen35moe: router reads the SAME normed input as the experts
                        router,
                        gate_exps,
                        up_exps,
                        down_exps,
                        down_scale: None,
                        fused_gate_up: false,
                        dst: moe_dst,
                        ne: ne as u32,
                        n_expert: mc.n_expert as u32,
                        n_used: mc.n_used as u32,
                        n_ff_exp: mc.n_ff_exp as u32,
                        scale: mc.scale,
                        act, // qwen3moe/qwen35moe/llama4: SwiGLU (act == Silu)
                        gating: mc.gating,
                        norm_w: mc.norm_w,
                        weight_before: mc.weight_before,
                        ep_band: None, // set per-rank by ExpertParallelBackend's lowering
                        exp_probs_b,
                        n_expert_groups: groups.0,
                        n_expert_groups_used: groups.1,
                        swiglu_clamp: clamp_exp,
                        // `Some` on a DeepSeek V4 hash-routed layer (see the gather above) and on
                        // a teacher-forced run's supplied selection; `None` everywhere else, which
                        // is the router's own top-k.
                        expert_ids,
                    });
                    if let Some(MoeSharedW {
                        gate_inp,
                        wgate,
                        wup,
                        wdown,
                    }) = shexp
                    {
                        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN on the SAME input
                        // (`hn`) as the routed bank, summed with the routed output. Width is
                        // `shexp_ff` — NOT `nff_l` (llama4's dense `feed_forward_length` is WIDER
                        // than a shared expert; qwen35moe's `nff_l` happens to equal `shexp_ff`).
                        // `fuse_gu` is always false here (no dense `ffn_gate.weight` to fuse), so
                        // `gbuf`/`ubuf`/`actbuf` are the plain scratch (sized to `n_ff >= shexp_ff`),
                        // exactly like `FfnW::Dense` above.
                        let sff = c.shexp_ff as u32;
                        // qwen35moe only: per-token sigmoid gate logit (`Op::Linear` out_f=1).
                        // llama4's shared expert has no gate — it's summed in plain (`Op::Add`).
                        if let Some(gi) = gate_inp {
                            g.push(Op::Linear {
                                x: hn,
                                weight: gi,
                                dst: shexp_gate,
                                m: batch as u32,
                                in_f: ne as u32,
                                out_f: 1,
                                w_off: 0,
                            });
                        }
                        g.push(Op::Linear {
                            x: hn,
                            weight: wgate,
                            dst: gbuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: sff,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: wup,
                            dst: ubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: sff,
                            w_off: 0,
                        });
                        g.push(Op::GatedAct {
                            gate: gbuf,
                            up: ubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: sff,
                            act,
                            up_off: 0,
                            up_stride: 0,
                            gate_stride: 0,
                            gate_block_width: 0,
                            swiglu_clamp: clamp_shexp,
                        });
                        g.push(Op::Linear {
                            x: actbuf,
                            weight: wdown,
                            dst: d_out,
                            m: batch as u32,
                            in_f: sff,
                            out_f: ne as u32,
                            w_off: 0,
                        });
                        if gate_inp.is_some() {
                            // qwen35moe: `moe_out + sigmoid(gate) · shexp`.
                            g.push(Op::MoeSharedExpertAdd {
                                moe: moe_out,
                                shexp: d_out,
                                gate: shexp_gate,
                                dst: sub,
                                rows: batch as u32,
                                n: ne as u32,
                            });
                        } else {
                            // llama4: `moe_out + shexp` (plain sum, no gate).
                            g.push(Op::Add {
                                a: moe_out,
                                b: d_out,
                                dst: sub,
                                n: (batch * ne) as u32,
                            });
                        }
                    }
                }
                FfnW::DiffusionMoe {
                    d_gate,
                    d_up,
                    fused_gu,
                    d_down,
                    d_post_norm,
                    m_pre_norm,
                    router,
                    router_scale,
                    gate_up_exps,
                    down_exps,
                    down_scale,
                    m_post_norm,
                } => {
                    let mc = c.moe.expect("diffusion-gemma layer without MoeConfig");
                    // Dense branch (the "shared expert"): GELU-par gate/up/down on `hn` (already
                    // ffn_norm(attn_out) from above), then its own post-norm. `act` is Gelu here —
                    // gemma implies it (see the `act` computation above). `fused_gu`: one wide
                    // [ne -> 2*nff] GEMM + `GatedActFused` instead of two n_ff=2112 GEMMs that
                    // clear no warp-tile gate on their own (see `fuse_gu`'s definition comment).
                    if fused_gu {
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_gate,
                            dst: gubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: (2 * nff_l) as u32,
                            w_off: 0,
                        });
                        g.push(Op::GatedActFused {
                            gu: gubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: nff_l as u32,
                            act,
                            swiglu_clamp: None,
                        });
                    } else {
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_gate,
                            dst: gbuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: nff_l as u32,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_up,
                            dst: ubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: nff_l as u32,
                            w_off: 0,
                        });
                        g.push(Op::GatedAct {
                            gate: gbuf,
                            up: ubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: nff_l as u32,
                            act,
                            up_off: 0,
                            up_stride: 0,
                            gate_stride: 0,
                            gate_block_width: 0,
                            swiglu_clamp: None,
                        });
                    }
                    g.push(Op::Linear {
                        x: actbuf,
                        weight: d_down,
                        dst: d_out,
                        m: batch as u32,
                        in_f: nff_l as u32,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: d_out,
                        weight: d_post_norm,
                        dst: d_out,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    // Router's OWN input: rmsnorm_noscale(attn_out) · 1/√ne · ffn_gate_inp.scale —
                    // reads the UNNORMED post-attention residual `hidden`, NOT `hn` (neither FFN
                    // branch's normed input). `router_ones` is the weightless full-width RMSNorm
                    // (see its upload next to `v_ones`).
                    let ones = router_ones.expect("diffusion-gemma layer without router_ones");
                    g.push(Op::RmsNorm {
                        x: hidden,
                        weight: ones,
                        dst: router_tmp,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    g.push(Op::Scale {
                        x: router_tmp,
                        dst: router_tmp,
                        s: 1.0 / (ne as f32).sqrt(),
                        n: (batch * ne) as u32,
                    });
                    g.push(Op::MulVec {
                        x: router_tmp,
                        vec: router_scale,
                        dst: router_tmp,
                        rows: batch as u32,
                        n: ne as u32,
                    });
                    // MoE branch input: pre_ffw_norm_2(attn_out) — also reads `hidden`, a THIRD
                    // independent normalization of the same residual.
                    g.push(Op::RmsNorm {
                        x: hidden,
                        weight: m_pre_norm,
                        dst: moe_in,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    // The router's own top-k, unless a teacher-forced run supplies the selection
                    // (`RouteTap`).
                    let forced = route_ask.and_then(|ask| {
                        emit_route(
                            &mut g,
                            ask,
                            &mut route_h,
                            l,
                            batch,
                            ne,
                            &mc,
                            router_tmp,
                            router,
                            None,
                        )
                    });
                    g.push(Op::MoeFfn {
                        x: moe_in,
                        router_x: router_tmp,
                        router,
                        gate_exps: gate_up_exps,
                        up_exps: gate_up_exps, // fused: same handle as gate_exps, never read
                        down_exps,
                        down_scale: Some(down_scale),
                        fused_gate_up: true,
                        dst: moe_out,
                        ne: ne as u32,
                        n_expert: mc.n_expert as u32,
                        n_used: mc.n_used as u32,
                        n_ff_exp: mc.n_ff_exp as u32,
                        scale: mc.scale,
                        act,
                        gating: mc.gating,
                        norm_w: mc.norm_w,
                        weight_before: mc.weight_before,
                        ep_band: None, // diffusion-gemma is not an EP arch (Vulkan single-device)
                        exp_probs_b: None,
                        n_expert_groups: 0,
                        n_expert_groups_used: 0,
                        swiglu_clamp: None,
                        expert_ids: forced,
                    });
                    g.push(Op::RmsNorm {
                        x: moe_out,
                        weight: m_post_norm,
                        dst: moe_out,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    // out = post_ffw_norm(dense + moe) + attn_out — the sum lands in `sub`; the
                    // shared `post_ffw_norm` (`lw.post_ffw`, generic below) and residual add are
                    // the SAME code every gemma layer already runs.
                    g.push(Op::Add {
                        a: d_out,
                        b: moe_out,
                        dst: sub,
                        n: (batch * ne) as u32,
                    });
                }
            }
            if let Some(pf) = lw.post_ffw {
                g.push(Op::RmsNorm {
                    x: sub,
                    weight: pf,
                    dst: sub,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            if lw.hc.is_some() {
                // Close the FFN wrap, ping-ponging back to `hcr[0]` — the stream the NEXT layer's
                // attention wrap (and, after the last layer, the model head) reads.
                g.push(Op::HyperConnectPost {
                    x: sub,
                    residual: hcr[1],
                    post: hc_post,
                    comb: hc_comb,
                    dst: hcr[0],
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
            } else {
                g.push(Op::Add {
                    a: hidden,
                    b: sub,
                    dst: hidden,
                    n: (batch * ne) as u32,
                });
            }
            // gemma4 E2B per-layer input embedding (gemma3n): mix this layer's input vector into
            // `hidden` after the FFN residual. `g = gelu(inp_gate·hidden) * inp_per_layer[l]`,
            // `p = post_norm(proj·g)`, `hidden += p`.
            if let (Some(gate_w), Some(proj_w), Some(post_norm), Some(ipl)) =
                (lw.pl_inp_gate, lw.pl_proj, lw.pl_post_norm, per_layer_inp)
            {
                g.push(Op::Linear {
                    x: hidden,
                    weight: gate_w,
                    dst: plg,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: npl as u32,
                    w_off: 0,
                });
                // gelu(plg) * ipl[r, l*npl .. l*npl+npl] — read the layer-l slice directly from
                // the [batch, n_layer*npl] buffer via per-row stride, without a CopyStrided dispatch.
                g.push(Op::GatedAct {
                    gate: plg,
                    up: ipl,
                    dst: plg,
                    rows: batch as u32,
                    nff: npl as u32,
                    act: Activation::Gelu,
                    up_off: (l * npl) as u32,
                    up_stride: (c.n_layer * npl) as u32,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                g.push(Op::Linear {
                    x: plg,
                    weight: proj_w,
                    dst: plp,
                    m: batch as u32,
                    in_f: npl as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // fused RMSNorm + Add: hidden += rmsnorm(plp, post_norm)
                g.push(Op::RmsNormAdd {
                    x: plp,
                    weight: post_norm,
                    dst: hidden,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // gemma4: scale the whole layer output by the per-layer scalar before the next layer.
            // DiffusionGemma denoise reads the DECODER scalar (`layer_output_scale`) instead of
            // the encoder one baked into `out_scale` for every other diffusion-gemma phase (the
            // causal prompt prefill) — see docs/models/diffusion-gemma.md.
            let layer_scale = if denoise {
                dec_out_scale[l]
            } else {
                out_scale[l]
            };
            if let Some(s) = layer_scale {
                g.push(Op::Scale {
                    x: hidden,
                    dst: hidden,
                    s,
                    n: (batch * ne) as u32,
                });
            }
        }
        // DeepSeek V4's hyper-connection HEAD: collapse the `hc_mult` streams back into `hidden`,
        // which the LM-head tail below then reads exactly as every other arch does. `build_hc_head`
        // is `Op::HyperConnectMix { gates: None }` + `Op::HyperConnectPre` — its `output_hc_fn` is
        // `{hc_dim, hc}`, so its `mixes` IS the `pre` chunk, read at the same `scale[0]` /
        // `base[0..hc]` indices the wrapping form uses. A partial span stops at a layer boundary
        // with the stream left in `hcr[0]` for the next.
        if let (Some(t), false) = (&hc_head, hc_carry) {
            let ones = hc_ones.expect("deepseek4 build always declares hc_ones");
            g.push(Op::RmsNorm {
                x: hcr[0],
                weight: ones,
                dst: hc_normed,
                rows: batch as u32,
                dim: hcw as u32,
                eps,
            });
            g.push(Op::Linear {
                x: hc_normed,
                weight: t.w_fn,
                dst: hc_hmixes,
                m: batch as u32,
                in_f: hcw as u32,
                out_f: c.hc_mult as u32,
                w_off: 0,
            });
            g.push(Op::HyperConnectMix {
                mixes: hc_hmixes,
                scale: t.scale,
                base: t.base,
                pre: hc_pre,
                gates: None,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                eps: c.hc_eps,
                n_iter: c.hc_sinkhorn_iters as u32,
            });
            g.push(Op::HyperConnectPre {
                x: hcr[0],
                weights: hc_pre,
                dst: hidden,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        }
        // LM-head tail — skipped entirely for headless builds (`logits_rows == 0`, the batched
        // prefill chunks: see `logits`' declaration above).
        let (h_out, logits_host, tok_id, u_in) = if let Some(logits) = logits {
            g.push(Op::RmsNorm {
                x: hidden,
                weight: w_out_norm,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
            // For logits_rows < batch: the LM head runs only on the LAST `logits_rows` tokens'
            // hidden states — extract them via Op::Copy before the projection so the logits output
            // is [logits_rows, vocab] (production decode asks for one row). Speculative verify
            // passes logits_rows == batch and runs the head over every row instead (no Copy).
            let lm_in = if logits_rows < batch {
                let hn_last = g.internal(f32d(ne * logits_rows));
                g.push(Op::Copy {
                    src: hn,
                    src_off: ((batch - logits_rows) * ne) as u32,
                    dst: hn_last,
                    dst_off: 0,
                    n: (ne * logits_rows) as u32,
                });
                hn_last
            } else {
                hn
            };
            // MTP h-tap (issue #33): `lm_in` IS the tap target — exactly the rows `logits` is about
            // to be computed from, one op earlier (the reference's `res->t_h_nextn`, captured right
            // after `output_norm` in `qwen35.cpp`). A plain Copy into a fresh Output, so this never
            // disturbs `lm_in`'s existing consumer (the `Op::Linear` below).
            let h_out = if h_tap {
                let ho = g.output(f32d(ne * logits_rows));
                g.push(Op::Copy {
                    src: lm_in,
                    src_off: 0,
                    dst: ho,
                    dst_off: 0,
                    n: (ne * logits_rows) as u32,
                });
                Some(ho)
            } else {
                None
            };
            let head_x = match &hadamard {
                Some(h) if h.head => h.forward(&mut g, lm_in, logits_rows, ne),
                _ => lm_in,
            };
            g.push(Op::Linear {
                x: head_x,
                weight: w_lm,
                dst: logits,
                m: logits_rows as u32,
                in_f: ne as u32,
                out_f: c.vocab as u32,
                w_off: 0,
            });
            if c.final_softcap > 0.0 {
                g.push(Op::Softcap {
                    x: logits,
                    dst: logits,
                    cap: c.final_softcap,
                    n: (c.vocab * logits_rows) as u32,
                });
            }
            // Staged host-read logits copy: when the LM head wrote a device-local buffer and the
            // host will read this step's logits, copy `logits` into the host-visible Output inside
            // the same command buffer instead of issuing a second `be.copy_buffer` (`one_shot`
            // submit + fence wait) after `execute`. Emitted after `Softcap` so the copied row is
            // final, and before any `Argmax`/`Sample` so the single COMPUTE -> COMPUTE|TRANSFER
            // barrier covers both consumers.
            let logits_host = if copy_logits_to_host {
                let lh = g.output(f32d(c.vocab * logits_rows));
                g.push(Op::Copy {
                    src: logits,
                    src_off: 0,
                    dst: lh,
                    dst_off: 0,
                    n: (c.vocab * logits_rows) as u32,
                });
                Some(lh)
            } else {
                None
            };
            // GPU-resident sampling: pick the token ON the device so only the 4-byte id crosses
            // back to the host (the [vocab] logits stay in VRAM). Appended last so it reads the
            // final (softcapped) logits. Greedy = Op::Argmax; stochastic = Op::Sample with the
            // host-drawn uniform read from the 1-float `u_in` Input. `logits_rows > 1` with
            // `gpu_argmax` is the MTP speculative-verify accept (issue #31): one per-row argmax,
            // m ids read back instead of m×vocab logits.
            let (tok_id, u_in) = if gpu_argmax {
                let tid = g.output(f32d(logits_rows));
                g.push(Op::Argmax {
                    x: logits,
                    dst: tid,
                    n: c.vocab as u32,
                    rows: logits_rows as u32,
                });
                (Some(tid), None)
            } else if gpu_sample && logits_rows == 1 {
                let uin = g.input(f32d(1));
                let tid = g.output(f32d(1));
                g.push(Op::Sample {
                    x: logits,
                    u: uin,
                    dst: tid,
                    n: c.vocab as u32,
                    top_k: sampler.top_k as u32,
                    temp: sampler.temp,
                    top_p: sampler.top_p,
                });
                (Some(tid), Some(uin))
            } else {
                (None, None)
            };
            (h_out, logits_host, tok_id, u_in)
        } else {
            (None, None, None, None)
        };
        (
            g,
            DecodeHandles {
                hidden,
                positions,
                rope_freqs,
                yarn_ff,
                pl_tok_in: if pl_gathered { None } else { pl_tok_in },
                sc_logits: sc_logits_in,
                sc_embt: sc_embt_id,
                temp_inv: temp_inv_id,
                logits,
                logits_host,
                h_out,
                tok_ids,
                u_in,
                tok_id,
                k_cache,
                v_cache,
                comp,
                hc_resid: hc_carry.then_some(hcr[0]),
                step_i32,
                route: route_h,
                weights,
            },
        )
    };

    // ── Phase-2 DiffusionGemma canvas denoise (see `DenoiseReq`'s doc) ───────────────────────
    // ONE forward over the C canvas rows, reusing the session's already-prefilled prompt KV
    // (rows 0..P, P = `denoise_p`). Mirrors the VERIFY early-return below (batched multi-row
    // forward, LM head on every row) but with the canvas embedding/mask/decoder-scalar wiring.
    if let Some(req) = denoise_req {
        if !c.diffusion_gemma {
            return Err(anyhow!(
                "canvas denoise forward: diffusion-gemma models only"
            ));
        }
        // Phase-A/B perf: per-step timing, gated on INFR_PROF_STAGES=1 (stderr, one line/step).
        // Phase A found `sc` was ~85% of every step (the host SC matvec); Phase B moved that
        // in-graph on Vulkan, so `sc` now reports only the (cheap) host prep — embed gather, and
        // the temp_inv premultiply on the gpu_sc path — while `exec` absorbs the SC math itself.
        let time_diffusion = ec.prof.stages;
        let canvas = req.canvas_tokens;
        // Canvas ids index the embedding table (`tok * n_embd`) below — range-check once so an
        // out-of-vocab id is a clean error, not an OOB slice panic.
        validate_token_ids(canvas, c.vocab)?;
        let cc = canvas.len();
        let p = denoise_p;
        if p + cc > max_ctx {
            return Err(anyhow!(
                "denoise: prompt {p} + canvas {cc} exceeds the session KV capacity {max_ctx}"
            ));
        }
        // Phase-B perf: in-graph self-conditioning on Vulkan (see docs/models/diffusion-gemma.md's
        // Phase-B and the reference's `dg_canvas_embed`) — Phase D widened this to Metal too:
        // `Op::Softmax`'s wide kernel handles the [C, vocab] shape unmodified (a plain grid-stride
        // loop, no row/dim limit) and `sc_embT`'s `DType::F16` weight already flows through
        // Metal's ordinary non-quant `Op::Linear` path (`weight_buf` dequant-caches it to f32 —
        // functionally correct, just not the dedicated native-f16 GEMV a quant weight would get;
        // see `weight_buf`'s VRAM-budget guard for the failure mode if it doesn't fit). CPU alone
        // keeps the Phase-A host path (`diffusion_self_cond` + host weightless norm) below.
        let gpu_sc = matches!(be.name(), "vulkan" | "metal");
        let sc_on = req.sc_logits.is_some();
        // The plan shape only varies with SC on the gpu_sc path (CPU's graph never changes;
        // `sc_on` there is purely a host-side input difference) — see `DenoiseCache::sc`'s doc.
        let plan_sc = gpu_sc && sc_on;
        // Perf (Vulkan only — docs/models/diffusion-gemma.md's Phase-B "sc round-trip" elimination): a
        // session-persistent ping-pong pair of GPU buffers (`SeamKv::sc_ping`) stands in for
        // `DenoiseCache`'s per-plan `logits_buf`/`sc_logits_buf`. The previous call's LM-head
        // output is ALREADY resident in one of the pair (it's the very buffer that call
        // downloaded from), so this call's self-conditioning softmax reads it directly instead of
        // the host premultiplying and reuploading the whole `[cc, vocab]` array — see `sc_ping`'s
        // doc and `dyn_sc_scale`'s doc on `build`. Metal keeps the original host-premultiply path
        // (unverified hardware, out of scope here); CPU never reaches `plan_sc` at all.
        let use_ping = be.name() == "vulkan";
        let dyn_sc = plan_sc && use_ping;
        let ping_bytes = cc * c.vocab * 4;
        // A canvas whose length changed has no previous step to self-condition on: the pair
        // holds the old canvas's logits, in the old canvas's layout.
        if use_ping
            && plan_sc
            && sc_ping
                .as_ref()
                .is_some_and(|p| p[0].len_bytes() != ping_bytes)
        {
            return Err(anyhow!(
                "denoise: the canvas length changed to {cc} while self-conditioning reads the \
                 previous step's logits"
            ));
        }
        if use_ping && super::sc::ensure_sc_ping(be, sc_ping, ping_bytes)? {
            if sc_temp_inv_buf.is_none() {
                *sc_temp_inv_buf = Some(
                    be.alloc(4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?,
                );
            }
            if plan_sc {
                // Defensive seed: this is the FIRST denoise call ever on this slot and it ALREADY
                // wants self-conditioning, so the ping slot we're about to read from is freshly
                // zero-initialized, not real data. Every actual caller (`diffusion_generate`'s
                // `denoise_block`) resets `sc_logits` to `None` at the start of every block, so
                // production traffic never takes this branch past the very first call ever — seed
                // it once from the host slice the caller gave us so a hypothetical caller that
                // DOESN'T reset stays correct too.
                let read_idx = 1 - *sc_ping_write;
                be.upload(
                    sc_ping.as_ref().expect("just allocated")[read_idx].as_ref(),
                    bytemuck::cast_slice(req.sc_logits.expect("plan_sc implies sc_on")),
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
        }

        let t_sc0 = std::time::Instant::now();
        // 1. Canvas embedding: e = embed(tok)·√n_embd. diffusion-gemma is always gemma-family, so
        // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section of
        // `decode.rs` defines its own copy for the ordinary decode loop, unreached by this early
        // return). On the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm
        // run IN-GRAPH instead (see `build`'s SC subgraph); on CPU
        // it's completed below exactly as Phase A.
        let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
        let mut hidden_host: Vec<f32> = Vec::with_capacity(cc * ne);
        let token_embd = token_embd.get()?; // host embed gather → materialize the table
        for &tok in canvas {
            let base = tok as usize * ne;
            hidden_host.extend(token_embd[base..base + ne].iter().map(|&x| x * embed_scale));
        }
        // Per-step host-premultiplied previous canvas logits for the Metal `gpu_sc` path — `Some`
        // only when `plan_sc && !dyn_sc` (populated below); declared here so it outlives the
        // upload further down. Vulkan's `dyn_sc` path never populates this — see `use_ping`'s doc.
        let mut sc_logits_host: Option<Vec<f32>> = None;
        if let Some(sc_logits) = req.sc_logits {
            // Perf slice 3: on the Vulkan `dyn_sc` ping path the VALUES here are never read (the
            // previous step's raw logits are already GPU-resident in `sc_ping` — see `use_ping`'s
            // doc), so `sc_logits` may be a placeholder slice when the GPU reducer produced the
            // previous step's outcome (no full `[C,vocab]` host buffer to hand back). Only
            // enforce the real shape where the values actually get read below.
            if !dyn_sc && sc_logits.len() != cc * c.vocab {
                return Err(anyhow!(
                    "denoise: sc_logits length {} != {cc}*{} (canvas rows * vocab)",
                    sc_logits.len(),
                    c.vocab
                ));
            }
            if gpu_sc {
                if !dyn_sc {
                    // Premultiply by temp_inv on the HOST (one pass over cc*vocab floats,
                    // threaded) so the in-graph `Op::Softmax`'s `scale` stays a CONSTANT 1.0
                    // across steps whose temp_inv legitimately changes — see `sc_logits_in`'s doc
                    // in `build`. Metal only now: Vulkan's `dyn_sc` path skips this entirely (the
                    // previous step's RAW logits are already GPU-resident in `sc_ping` and the
                    // scale rides `sc_temp_inv_buf` instead — see the bind section below).
                    use rayon::prelude::*;
                    let mut scaled = vec![0f32; sc_logits.len()];
                    scaled
                        .par_iter_mut()
                        .zip(sc_logits.par_iter())
                        .for_each(|(d, &s)| *d = s * req.temp_inv);
                    sc_logits_host = Some(scaled);
                }
            } else {
                // Phase-A host path (CPU only now), unchanged.
                // Phase-A perf: dequantize the self-cond MLP weights ONCE per session, not once
                // per call — `diffusion_self_cond` used to re-run four `load_tensor_dequant`s
                // every step.
                if self_cond_w.is_none() {
                    let (pre_norm, _) = crate::load_tensor_dequant(g, "self_cond_pre_norm.weight")?;
                    let (gate_w, _) = crate::load_tensor_dequant(g, "self_cond_gate.weight")?; // [nff, ne]
                    let (up_w, _) = crate::load_tensor_dequant(g, "self_cond_up.weight")?; // [nff, ne]
                    let (down_w, _) = crate::load_tensor_dequant(g, "self_cond_down.weight")?; // [ne, nff]
                                                                                               // One-time f16 conversion of the embedding table (see `SelfCondWeights::emb16`).
                    let mut emb16 = vec![0u16; token_embd.len()];
                    {
                        use rayon::prelude::*;
                        emb16
                            .par_chunks_mut(1 << 16)
                            .zip(token_embd.par_chunks(1 << 16))
                            .for_each(|(dst, src)| {
                                for (d, &v) in dst.iter_mut().zip(src) {
                                    *d = half::f16::from_f32(v).to_bits();
                                }
                            });
                    }
                    *self_cond_w = Some(std::sync::Arc::new(SelfCondWeights {
                        pre_norm,
                        gate_w,
                        up_w,
                        down_w,
                        emb16,
                    }));
                }
                let scw = self_cond_w.as_ref().expect("just populated above");
                let sc_sig = diffusion_self_cond(scw, c, sc_logits, req.temp_inv, cc)?;
                for (h, s) in hidden_host.iter_mut().zip(sc_sig.iter()) {
                    *h += s;
                }
            }
        }
        if !gpu_sc {
            // Phase-A host weightless canvas-embed norm (CPU only now — the gpu_sc path applies
            // this IN-GRAPH for both the sc-on and no-sc plans, see `build`).
            for row in hidden_host.chunks_mut(ne) {
                let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
                let inv = 1.0 / (ms + c.rms_eps).sqrt();
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }
        let sc_secs = t_sc0.elapsed().as_secs_f64();
        let dn_positions: Vec<i32> = (p as i32..(p + cc) as i32).collect();

        // Phase-A/B perf: cache the compiled plan + its staging buffers across denoise() calls,
        // keyed by (cc, p, sc) — see `DenoiseCache`'s doc. A hit skips `build`+`compile`+N `alloc`s
        // entirely; a miss (first call, a block boundary, a resized canvas, or an SC on/off
        // transition on the gpu_sc path) rebuilds once and the NEXT call on this key hits.
        let t_build0 = std::time::Instant::now();
        let stale = match denoise_cache {
            Some(dcache) => dcache.cc != cc || dcache.p != p || dcache.sc != plan_sc,
            None => true,
        };
        if stale {
            // 2/3/4. Per-layer forward: the decoder-scalar / Canvas-mask denoise variant of
            // `build`; 5. logits over ALL C rows (logits_rows = cc).
            let (dg, dh) = build(
                cc,
                p,
                cc,
                true,
                if gpu_sc { Some(plan_sc) } else { None },
                dyn_sc,
                false, // MTP h-tap: diffusion-gemma denoise never taps
                false, // gpu_argmax: denoise samples via the EB reducer, not Op::Argmax
                false, // gpu_sample: same
                false, // copy_logits_to_host: denoise binds sc_ping or direct Readback directly
                false, // use_ids: the canvas rows are soft-embeds, not token ids
                false, // mtp_verify: DG denoise is never an MTP-verify batch
                None,  // span: the whole model in one graph
            );
            let plan = be.compile(&dg).map_err(|e| anyhow!("{e}"))?;
            let hidden_buf = be
                .alloc(cc * ne * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            let pos_buf = be
                .alloc(cc * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            // Vulkan: the output lives in the session-level `sc_ping` pair instead (see its doc)
            // — no per-plan logits_buf to allocate. Metal/CPU keep the original per-plan buffer.
            let logits_buf = if use_ping {
                None
            } else {
                Some(
                    be.alloc(cc * c.vocab * 4, BufferUsage::Readback)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            };
            let sc_logits_buf = if plan_sc && !dyn_sc {
                Some(
                    be.alloc(cc * c.vocab * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            } else {
                None
            };
            *denoise_cache = Some(DenoiseCache {
                cc,
                p,
                sc: plan_sc,
                plan,
                dh,
                hidden_buf,
                pos_buf,
                logits_buf,
                sc_logits_buf,
            });
        }
        let build_secs = t_build0.elapsed().as_secs_f64();

        // Phase-B perf: ensure the one-time SC soft-embedding weight (Vulkan + SC only) — lazy,
        // built ONCE per session (shared across forked slots — see `SeamKv::sc_embt`) from the
        // already-dequantized `token_embd`.
        if plan_sc && sc_embt.is_none() {
            let t_embt0 = std::time::Instant::now();
            *sc_embt = Some(build_sc_embt(be, token_embd, ne, c.vocab)?);
            tracing::info!(
                "[diffusion denoise] built the SC soft-embedding weight ({:.0} MB) in {:.2}s",
                (ne * c.vocab * 2) as f64 / 1e6,
                t_embt0.elapsed().as_secs_f64()
            );
        }

        let dcache = denoise_cache.as_ref().expect("just ensured present above");

        be.upload(
            dcache.hidden_buf.as_ref(),
            bytemuck::cast_slice(&hidden_host),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.upload(dcache.pos_buf.as_ref(), bytemuck::cast_slice(&dn_positions))
            .map_err(|e| anyhow!("{e}"))?;
        let step_bufs = upload_step_i32(be, &dcache.dh)?;
        let mut db = Bindings::new();
        db.bind(dcache.dh.hidden, dcache.hidden_buf.as_ref());
        db.bind(dcache.dh.positions, dcache.pos_buf.as_ref());
        bind_layer_io(
            &mut db,
            &dcache.dh,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &cbufs[..],
            &step_bufs[..],
            &wbufs[..],
        );
        if plan_sc {
            if dyn_sc {
                // Vulkan perf: the SC input is the OTHER ping slot (this call's write target is
                // the opposite one — see `sc_ping`'s doc) — already GPU-resident, no upload. Only
                // the 4-byte temp_inv scalar moves host->device this step.
                let ping = sc_ping.as_ref().expect("allocated above");
                let read_idx = 1 - *sc_ping_write;
                let temp_inv_buf = sc_temp_inv_buf.as_ref().expect("allocated above");
                be.upload(temp_inv_buf.as_ref(), &req.temp_inv.to_le_bytes())
                    .map_err(|e| anyhow!("{e}"))?;
                db.bind(
                    dcache
                        .dh
                        .sc_logits
                        .expect("plan_sc plan declares sc_logits"),
                    ping[read_idx].as_ref(),
                );
                db.bind(
                    dcache.dh.temp_inv.expect("dyn_sc plan declares temp_inv"),
                    temp_inv_buf.as_ref(),
                );
            } else {
                // Metal: original host-premultiply-and-upload path, unchanged.
                let sc_logits_host = sc_logits_host
                    .as_ref()
                    .expect("plan_sc && !dyn_sc implies sc_logits_host is Some");
                let sc_logits_buf = dcache
                    .sc_logits_buf
                    .as_ref()
                    .expect("plan_sc && !dyn_sc plan always allocates sc_logits_buf");
                be.upload(sc_logits_buf.as_ref(), bytemuck::cast_slice(sc_logits_host))
                    .map_err(|e| anyhow!("{e}"))?;
                db.bind(
                    dcache
                        .dh
                        .sc_logits
                        .expect("plan_sc plan declares sc_logits"),
                    sc_logits_buf.as_ref(),
                );
            }
            db.bind(
                dcache.dh.sc_embt.expect("plan_sc plan declares sc_embt"),
                sc_embt.as_ref().expect("ensured present above").as_ref(),
            );
        }
        // Vulkan: the ping slot THIS call writes into — the opposite of the one just bound above
        // as SC input (when `plan_sc`), or simply the current write slot on a non-SC step. Metal/
        // CPU keep the per-plan `logits_buf`.
        let logits_out_buf: &dyn Buffer = if use_ping {
            sc_ping.as_ref().expect("allocated above")[*sc_ping_write].as_ref()
        } else {
            dcache
                .logits_buf
                .as_ref()
                .expect("non-ping path always allocates logits_buf")
                .as_ref()
        };
        db.bind(
            dcache.dh.logits.expect("denoise build has logits"),
            logits_out_buf,
        );
        let t_exec0 = std::time::Instant::now();
        *written_end = (*written_end).max(p + cc);
        be.execute(dcache.plan.as_ref(), &db)
            .map_err(|e| anyhow!("{e}"))?;
        let exec_secs = t_exec0.elapsed().as_secs_f64();

        let t_dl0 = std::time::Instant::now();
        // Perf slice 3 (docs/models/diffusion-gemma.md): try the GPU entropy-bound sampler reducer on
        // THIS step's freshly-written logits before falling back to the full `[cc, vocab]`
        // download — see `EbReduced`'s doc. `req.u` is `None` for CPU/Metal (they never reach
        // this branch's Vulkan-only `use_ping` path anyway) and for Vulkan callers that opt out.
        let mut reduced_now: Option<EbReduced> = None;
        if let Some(u_host) = req.u {
            if u_host.len() != cc {
                return Err(anyhow!(
                    "denoise: u length {} != {cc} (canvas rows)",
                    u_host.len()
                ));
            }
            let u_buf = be
                .alloc(cc * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(u_buf.as_ref(), bytemuck::cast_slice(u_host))
                .map_err(|e| anyhow!("{e}"))?;
            let argmax_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let entropy_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let sampled_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let ok = be
                .eb_sample_reduce(
                    logits_out_buf,
                    u_buf.as_ref(),
                    cc,
                    c.vocab,
                    req.sample_temp_inv,
                    argmax_buf.as_ref(),
                    entropy_buf.as_ref(),
                    sampled_buf.as_ref(),
                )
                .map_err(|e| anyhow!("{e}"))?;
            if ok {
                let mut argmax = vec![0u32; cc];
                be.download(argmax_buf.as_ref(), bytemuck::cast_slice_mut(&mut argmax))
                    .map_err(|e| anyhow!("{e}"))?;
                let mut entropy = vec![0f32; cc];
                be.download(entropy_buf.as_ref(), bytemuck::cast_slice_mut(&mut entropy))
                    .map_err(|e| anyhow!("{e}"))?;
                let mut sampled = vec![0u32; cc];
                be.download(sampled_buf.as_ref(), bytemuck::cast_slice_mut(&mut sampled))
                    .map_err(|e| anyhow!("{e}"))?;
                reduced_now = Some(EbReduced {
                    argmax,
                    entropy,
                    sampled,
                });
            }
        }
        if reduced_now.is_none() {
            req.out_logits.resize(cc * c.vocab, 0.0);
            be.download(logits_out_buf, bytemuck::cast_slice_mut(req.out_logits))
                .map_err(|e| anyhow!("{e}"))?;
        }
        *req.reduced = reduced_now;
        let dl_secs = t_dl0.elapsed().as_secs_f64();
        // Vulkan: flip which ping slot is "write" vs "read" for the NEXT call — this call's output
        // (just downloaded above) becomes the next call's self-conditioning input, already
        // GPU-resident (see `sc_ping`'s doc).
        if use_ping {
            *sc_ping_write = 1 - *sc_ping_write;
        }
        if time_diffusion {
            tracing::info!(
                "[diffusion denoise] sc={sc_secs:.3}s build={build_secs:.3}s exec={exec_secs:.3}s dl={dl_secs:.3}s total={:.3}s",
                sc_secs + build_secs + exec_secs + dl_secs,
            );
        }
        // `cached`/`start` were left untouched above (the canvas isn't part of the prompt/gen
        // token stream) — the prompt-KV rows 0..P stay exactly as the prior prefill call left
        // them, so the NEXT denoise call (same or different canvas) re-overwrites rows P..P+C
        // again, and a later real prefill still resumes from P.
        return Ok((
            Vec::new(),
            GenStats {
                n_prompt: 0,
                prompt_secs: sc_secs + build_secs + exec_secs + dl_secs,
                n_gen: 0,
                decode_secs: 0.0,
                n_cached: 0,
                ctx_full: false,
                natural_stop: false,
                grammar_stuck: false,
                n_chained: 0,
                decode_chain_allowed: None,
            },
        ));
    }

    // ── speculative VERIFY ──────────────────────────────────────────────────────────
    // One batched forward over the un-cached suffix with the LM head on EVERY row: returns
    // [m, vocab] logits (the distribution after each suffix token) and generates nothing.
    // The suffix-prefill contract doubles as the accept/rollback mechanism: the caller
    // truncates its committed token list and the next call's prefix diff overwrites the
    // stale KV rows. Dense non-E2B models only (mirrors the batched-prefill guard).
    if let Some(out_logits) = verify {
        if c.moe.is_some() || ple.is_some() {
            return Err(anyhow!("speculative verify: dense non-E2B models only"));
        }
        let vf_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
        let m = prompt.len() - start;
        let mut vf_hidden: Vec<f32> = Vec::with_capacity(m * ne);
        let token_embd = token_embd.get()?; // host embed gather → materialize the table
        for &tok in &prompt[start..] {
            let base = tok as usize * ne;
            vf_hidden.extend(token_embd[base..base + ne].iter().map(|&x| x * vf_scale));
        }
        let vf_positions: Vec<i32> = (start as i32..(start + m) as i32).collect();
        let vf_hidden_buf = be
            .alloc(m * ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let vf_pos_buf = be
            .alloc(m * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        // Written directly: `m` is the whole history on a full reprefill, and no reserve prices a
        // device buffer that size. Bounded device-side staging is in the backlog.
        let vf_logits = super::logits::HostLogits::direct(be, m * c.vocab * 4)?;
        be.upload(vf_hidden_buf.as_ref(), bytemuck::cast_slice(&vf_hidden))
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(vf_pos_buf.as_ref(), bytemuck::cast_slice(&vf_positions))
            .map_err(|e| anyhow!("{e}"))?;
        // MTP h-tap (issue #33): VERIFY already runs the LM head on every one of the `m` rows —
        // exactly the rows the MTP catch-up driver needs `h` for (docs/models/mtp.md's `process()`).
        // `h_tap` piggybacks on the SAME graph/execute, just an extra Output + download.
        let want_h = h_out.is_some();
        // Phase-4 MTP profiling (issue #33, INFR_PROF_STAGES=1): split VERIFY's own wall time into
        // graph-build / plan-compile / execute / download, and report `m` (the rows actually
        // reprocessed) + whether this call is a FULL reprefill (`start == 0` with a nonempty
        // history behind it, i.e. the qwen35 no-rewind fallback fired) vs the cheap incremental
        // suffix-only path. This is the number the MTP perf pass profiles before touching any
        // code — see mtp.rs's `generate_mtp_spec_vulkan_timed` doc on the no-rewind cost.
        let time_verify = ec.prof.stages;
        let full_reprefill = start == 0 && m > 1;
        // GPU-resident verify accept (issue #31, task #31): per-row Op::Argmax appended to the
        // batched forward — m u32 ids read back instead of the m×vocab f32 logits. Host-logits
        // fallback: grammar constraints (llguidance needs full logits), backends without the
        // multi-row kernel (Metal), and the A/B escapes (INFR_NO_GPU_ARGMAX covers all device
        // argmax; INFR_NO_GPU_MTP_ACCEPT narrows to just this path).
        let gpu_verify_ids = verify_ids.is_some()
            && constraint.is_none()
            && caps.argmax_rows
            && ec.spec.gpu_argmax
            && ec.spec.gpu_mtp_accept;
        let t_vbuild0 = std::time::Instant::now();
        let (vg, vh) = build(
            m,
            start,
            m,
            false,
            None,
            false,
            want_h,
            gpu_verify_ids,
            false,
            false, // copy_logits_to_host: verify uses HostLogits::direct
            false,
            true, // mtp_verify: this IS the speculative-VERIFY batched forward
            None, // span: the whole model in one graph
        );
        let vbuild_secs = t_vbuild0.elapsed().as_secs_f64();
        let t_vcompile0 = std::time::Instant::now();
        let vplan = be.compile(&vg).map_err(|e| anyhow!("{e}"))?;
        let vcompile_secs = t_vcompile0.elapsed().as_secs_f64();
        let vf_h_buf = if want_h {
            Some(
                be.alloc(m * ne * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let step_bufs = upload_step_i32(be, &vh)?;
        let mut vb = Bindings::new();
        vb.bind(vh.hidden, vf_hidden_buf.as_ref());
        vb.bind(vh.positions, vf_pos_buf.as_ref());
        bind_layer_io(
            &mut vb,
            &vh,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &cbufs[..],
            &step_bufs[..],
            &wbufs[..],
        );
        vb.bind(
            vh.logits.expect("verify build has logits"),
            vf_logits.target(),
        );
        // The m-slot id output (gpu_verify_ids builds only) — 4 bytes/row readback.
        let vf_ids_buf = if gpu_verify_ids {
            Some(
                be.alloc(m * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        if let (Some(tid), Some(ib)) = (vh.tok_id, &vf_ids_buf) {
            vb.bind(tid, ib.as_ref());
        }
        if let (Some(ho), Some(hb)) = (vh.h_out, &vf_h_buf) {
            vb.bind(ho, hb.as_ref());
        }
        let t0 = std::time::Instant::now();
        *written_end = (*written_end).max(start + m);
        be.execute(vplan.as_ref(), &vb)
            .map_err(|e| anyhow!("{e}"))?;
        let vexec_secs = t0.elapsed().as_secs_f64();
        let t_vdl0 = std::time::Instant::now();
        if let (Some(out_ids), Some(ib)) = (verify_ids, &vf_ids_buf) {
            // GPU accept path: m u32 ids down, the m×vocab logits stay in VRAM (`out_logits`
            // deliberately left EMPTY — the caller keys the fallback off that).
            out_ids.resize(m, 0);
            be.download(ib.as_ref(), bytemuck::cast_slice_mut(out_ids))
                .map_err(|e| anyhow!("{e}"))?;
        } else {
            out_logits.resize(m * c.vocab, 0.0);
            vf_logits.read(be, out_logits)?;
        }
        if let (Some(out), Some(hb)) = (h_out.take(), &vf_h_buf) {
            out.resize(m * ne, 0.0);
            be.download(hb.as_ref(), bytemuck::cast_slice_mut(out))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let vdl_secs = t_vdl0.elapsed().as_secs_f64();
        if time_verify {
            tracing::info!(
                "[mtp verify] m={m} start={start} full_reprefill={full_reprefill} \
                 build={:.1}ms compile={:.1}ms exec={:.1}ms dl={:.1}ms total={:.1}ms",
                vbuild_secs * 1e3,
                vcompile_secs * 1e3,
                vexec_secs * 1e3,
                vdl_secs * 1e3,
                (vbuild_secs + vcompile_secs + vexec_secs + vdl_secs) * 1e3,
            );
        }
        // `cached` held `prompt[..start]` (or nothing, for qwen35 — see the clear after the
        // truncate above); either way it now holds the whole prompt.
        cached.clear();
        cached.extend_from_slice(prompt);
        return Ok((
            Vec::new(),
            GenStats {
                n_prompt: m,
                prompt_secs: t0.elapsed().as_secs_f64(),
                n_gen: 0,
                decode_secs: 0.0,
                n_cached: 0,
                ctx_full: false,
                natural_stop: false,
                grammar_stuck: false,
                n_chained: 0,
                decode_chain_allowed: None,
            },
        ));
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
