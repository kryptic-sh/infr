//! Backend-generic dense decode runner: builds the agnostic decode [`Graph`] per token/batch and
//! drives it through a [`Backend`]. This is the giant `generate_dense_backend` — the single
//! forward every entry point in `super` (CPU/Vulkan/Metal, one-shot/session/verify/denoise) funnels
//! through. Pure-move split of `seam.rs` — see `super` for the module overview.
use super::routing::{emit_route, RouteAsk, RouteBufs, RouteHandles, RouteTap};
use super::sc::{
    build_sc_embt, diffusion_self_cond, DenoiseCache, DenoiseReq, EbReduced, SelfCondWeights,
};
use super::weights::{
    AttnW, BoundWeights, DeltaW, Dsv4CompW, Dsv4CompressorW, Dsv4IndexerW, Dsv4W, FfnW, HcTriple,
    IndexerW, LayerHcW, LayerW, MixerW, MlaW, MoeSharedW, SeamKv, SeamWeights, SessionStable,
    ShortConvW,
};
use super::{common_prefix_len, e2b_ipl_rows, kv_forces_static, BindWeight, WBytes};
use crate::hadamard::Site;
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Result as AResult};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Activation, AttnMask, Graph, HyperGates, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::WeightSource;
use infr_gguf::Gguf;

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
    // GatedAct — the bespoke path's fused-gu shape, ~1 dispatch/layer off the decode hot loop).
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

/// The gain a DeepSeek MLA model's query rotary columns take for its YaRN magnitude `m`
/// ([`Config::mla_rope_magnitude`]): `m²`, which stands for the `m` ggml's rope puts on the query's
/// and the key's rotary halves both. `None` when `m` is 1, where nothing is emitted and the graph is
/// the one it always was.
fn mla_q_rope_gain(c: &Config) -> Option<f32> {
    let m = c.mla_rope_magnitude();
    (m != 1.0).then_some(m * m)
}

/// The `Op::MulVec` rows that apply [`mla_q_rope_gain`]: 1 on a head's NOPE columns and `gain` on
/// its rotary ones. First the MLA query head (`[nope | rope]`), then, on deepseek32, the lightning
/// indexer's (`[rope | nope]`), whose query and key the reference ropes with the same magnitude.
/// Uploaded in this order after the other synthetic weights, and declared in it by `build`.
fn mla_q_rope_gain_rows(c: &Config, gain: f32) -> Vec<Vec<f32>> {
    let row = |lead: usize, lead_gain: f32, tail: usize, tail_gain: f32| {
        let mut v = vec![lead_gain; lead];
        v.resize(lead + tail, tail_gain);
        v
    };
    let mut rows = vec![row(c.head_k_mla, 1.0, c.qk_rope_dim, gain)];
    if c.deepseek32 {
        // A head no wider than the rope is refused by the indexer emit, by name.
        rows.push(row(
            c.qk_rope_dim,
            gain,
            c.indexer_head_size.saturating_sub(c.qk_rope_dim),
            1.0,
        ));
    }
    rows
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
    // Diagnostic per-layer taps (`diag_taps`): empty on every build the diagnostic did not ask for.
    taps: Vec<DiagTapOut>,
    weights: Vec<TensorId>, // flat, in declaration == upload order
}

/// Which intermediate tensor of a layer a diagnostic tap copies out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiagTapKind {
    /// The residual stream after the attention block's residual add (`[rows, n_embd]`).
    AttnResid,
    /// The residual stream after the FFN block's residual add (`[rows, n_embd]`).
    FfnResid,
    /// The attention op's output before the output projection (`[rows, n_head * head_dim]`).
    AttnOut,
    /// Q after its norm and RoPE, the tensor the attention op reads (`[rows, n_head * head_dim]`).
    QPost,
    /// K after its norm and RoPE, as the KV store reads it (`[rows, n_kv_head * head_dim]`).
    KPost,
    /// V after its projection, bias and norm, as the KV store reads it (`[rows, n_kv_head *
    /// head_dim]`).
    VPost,
    /// The embedding output (scaled by sqrt(n_embd) on gemma), the residual stream entering layer 0
    /// (`[rows, n_embd]`). Tapped on layer 0 only.
    Embed,
    /// The pre-attention RMSNorm's output, the q/k/v projections' input (`[rows, n_embd]`).
    AttnNormOut,
    /// Q right after its projection, before its norm and RoPE (`[rows, n_head * head_dim]`, f32).
    QLin,
    /// K right after its projection, before its norm and RoPE (`[rows, n_kv_head * head_dim]`,
    /// f32).
    KLin,
    /// The post-attention RMSNorm's output, before the residual add (`[rows, n_embd]`).
    PostAttnNorm,
    /// The pre-FFN RMSNorm's output (`[rows, n_embd]`).
    FfnNormOut,
    /// The activation the down projection reads, `act(gate) * up` (`[rows, n_ff]`).
    GeluMul,
    /// The down projection's output, before the post-FFN norm (`[rows, n_embd]`).
    DownOut,
    /// The post-FFN RMSNorm's output, before the residual add (`[rows, n_embd]`).
    PostFfnNorm,
}

/// The layers `0..DIAG_NEW_TAP_LAYERS` carry the op-isolation taps ([`DiagTapKind::Embed`] to
/// [`DiagTapKind::PostFfnNorm`]); the first six kinds are tapped on every layer. The wide ones
/// (`GeluMul` is `n_ff` wide) on every layer would hold gigabytes across the diagnostic's runs.
pub const DIAG_NEW_TAP_LAYERS: usize = 2;

/// One tap Output of a built graph.
struct DiagTapOut {
    layer: usize,
    kind: DiagTapKind,
    id: TensorId,
    width: usize,
    /// The Output's declared dtype: `F16` for Q and K, which the attention path keeps in f16.
    dtype: DType,
}

/// One diagnostic tap downloaded over a whole prefill: `rows` is `[positions, width]`, the chunks'
/// rows concatenated in position order.
#[derive(Clone, Debug)]
pub struct DiagTap {
    pub layer: usize,
    pub kind: DiagTapKind,
    pub width: usize,
    pub rows: Vec<f32>,
}

thread_local! {
    /// Set by a diagnostic driver: the chunked prefill graphs built on this thread also copy each
    /// layer's tap tensors into Outputs, which the prefill downloads into [`DIAG_TAP_RESULT`].
    /// Local diagnostic only; every ordinary run leaves it `false`.
    static DIAG_TAPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `DIAG_TAPS` as seen by ONE `build` call: raised around the batched-prefill build alone, so
    /// the decode and verify builds never declare unbound tap Outputs.
    static DIAG_TAPS_NOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static DIAG_TAP_RESULT: std::cell::RefCell<Vec<DiagTap>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Turn the diagnostic taps on (or off) for the runs this thread makes next, clearing any taps
/// left from before.
pub fn set_diag_taps(on: bool) {
    DIAG_TAPS.with(|t| t.set(on));
    DIAG_TAP_RESULT.with(|r| r.borrow_mut().clear());
}

/// The taps the runs since [`set_diag_taps`] downloaded, one per (layer, kind), ordered by layer
/// then kind; empty when none ran (the caller must treat that as a failure).
pub fn take_diag_taps() -> Vec<DiagTap> {
    let mut v = DIAG_TAP_RESULT.with(|r| std::mem::take(&mut *r.borrow_mut()));
    v.sort_by_key(|t| (t.layer, t.kind));
    v
}

/// Copy `src` (`rows * width` floats) into a fresh Output recorded as a diagnostic tap.
fn push_diag_tap(
    g: &mut Graph,
    taps: &mut Vec<DiagTapOut>,
    layer: usize,
    kind: DiagTapKind,
    src: TensorId,
    rows: usize,
    width: usize,
) {
    let dtype = g.desc(src).dtype;
    let id = g.output(TensorDesc::new(vec![rows * width], dtype));
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: id,
        dst_off: 0,
        n: (rows * width) as u32,
    });
    taps.push(DiagTapOut {
        layer,
        kind,
        id,
        width,
        dtype,
    });
}

/// Bytes per element of a tap Output of `dtype` in `be`'s buffer: the CPU backend holds every
/// Output as f32, any other keeps the declared width.
fn tap_elem_bytes(be: &dyn Backend, dtype: DType) -> usize {
    if be.name() == "cpu" {
        4
    } else {
        dtype.dense_bytes(1).unwrap_or(4)
    }
}

/// An Output of `dtype` for a tap whose producing op the caller pushes itself.
fn declare_diag_tap(
    g: &mut Graph,
    taps: &mut Vec<DiagTapOut>,
    layer: usize,
    kind: DiagTapKind,
    dtype: DType,
    rows: usize,
    width: usize,
) -> TensorId {
    let id = g.output(TensorDesc::new(vec![rows * width], dtype));
    taps.push(DiagTapOut {
        layer,
        kind,
        id,
        width,
        dtype,
    });
    id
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

/// [`generate_dense_backend_bound`] with nothing bound yet: a cold `state` binds every weight
/// through `bind_weight`.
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
    constraint: Option<&mut crate::grammar::Constraint>,
    verify: Option<&mut Vec<f32>>,
    verify_ids: Option<&mut Vec<u32>>,
    logits_out: Option<&mut Vec<f32>>,
    h_out: Option<&mut Vec<f32>>,
    denoise_req: Option<DenoiseReq>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend_bound(
        None,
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
        constraint,
        verify,
        verify_ids,
        logits_out,
        h_out,
        denoise_req,
        req,
        None, // prefill_logits
        None, // route
    )
}

/// What the teacher-forced harness asks the batched prefill for (see
/// `generate_dense_backend_bound`'s `prefill_logits`), and what it got back.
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

/// The dense forward. `prebound`, when given, is what an earlier call on this same `be` bound (see
/// [`BoundWeights`]): a cold `state` then takes those weights and session-stable derivations
/// instead of binding and deriving its own, and allocates only its KV and IO buffers.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn generate_dense_backend_bound(
    prebound: Option<&BoundWeights>,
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
    mut on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    mut constraint: Option<&mut crate::grammar::Constraint>,
    verify: Option<&mut Vec<f32>>,
    // GPU-resident MTP verify accept (issue #31): when `Some` alongside `verify`, the VERIFY
    // branch appends a per-row `Op::Argmax` to the batched forward and downloads the m u32
    // greedy ids into this (leaving `verify`'s logits vec EMPTY — only m×4 bytes cross the bus,
    // not m×vocab×4). Falls back to the full-logits download (this vec left empty, `verify`
    // filled as before) when the backend lacks `Capabilities::argmax_rows`, when a grammar
    // constraint needs host logits, or under INFR_NO_GPU_ARGMAX / INFR_NO_GPU_MTP_ACCEPT (A/B).
    // The caller must handle both shapes (`ids.is_empty()` = host path). `None` everywhere but
    // the MTP driver's `run_verify`.
    verify_ids: Option<&mut Vec<u32>>,
    // Phase-1 DiffusionGemma validation hook: captures the LAST prompt token's raw logits (the
    // per-token loop's first `is_decode` row, i.e. the causal-prefill result) without disturbing
    // the sampled continuation. `None` everywhere else. Unlike `verify` (a batched m-row forward,
    // MoE-incompatible — see its guard below) this rides the existing rows==1 per-token loop, so
    // it works for MoE/diffusion-gemma models too.
    mut logits_out: Option<&mut Vec<f32>>,
    // MTP h-tap (issue #33, docs/models/mtp.md): captures the LM-head INPUT rows (post-`output_norm`,
    // pre-`w_lm` — `DecodeHandles::h_out`'s doc) for the SAME row(s) `logits_out`/`verify` came
    // from: `[ne]` for the per-token decode loop's frontier row, `[m * ne]` for speculative
    // VERIFY's `m` rows. `None` everywhere else (no extra op, no extra download — see `h_tap`'s
    // doc on `build`). This is the MTP driver's primitive (`h_p` in `docs/models/mtp.md`); it is also
    // checked against the logits (`lm_head(h_row) == logits_row`).
    mut h_out: Option<&mut Vec<f32>>,
    // Phase-2 DiffusionGemma canvas denoise (see `DenoiseReq`'s doc). `None` everywhere else.
    denoise_req: Option<DenoiseReq>,
    // The in-flight SEQUENCE's own state (`infr serve`): its sampling overrides, its stop-sequence
    // abort latch, and its turn on the GPU baton.
    //
    // Explicitly per-SEQUENCE, and deliberately LAST so that adding it could not silently reshuffle
    // the `Option`-heavy tail above (a misplaced bare `None` would still typecheck). This used to be
    // a `thread_local!`, which was only sound while one generation owned one thread; N concurrent
    // sequences make that wrong by construction — see `crate::sampling::RequestCtx`.
    //
    // `None` on every non-serve path (run / both goldens / MTP / most tests): sampling then
    // resolves purely from the env, no abort latch is polled, and no gate is taken — byte-for-byte
    // the pre-existing behavior. `infr bench`'s llama-bench workload passes one for its decode
    // feed alone: neutral sampling and no gate, its abort latch polled but never set.
    req: Option<&crate::sampling::RequestCtx>,
    // Teacher-forced scoring (`crate::tolerance`): when `Some`, every ORDINARY batched-prefill
    // chunk also runs the LM head over the trailing rows `PrefillTap::rows` names (all of them,
    // the last, or those from a position on), and appends their logits and positions to the
    // tap, in position order. The layer ops are the production prefill's unchanged; only the
    // head is added. Left empty when the prompt takes no batched prefill (a suffix of two tokens
    // or fewer, or a model without one). `None` everywhere but that harness: no head, no
    // buffer, no download.
    mut prefill_logits: Option<&mut PrefillTap>,
    // Teacher-forced scoring of a routed-expert model: when `Some`, every graph the ordinary
    // prefill and the per-token decode build also reads back each router-selected layer's own
    // selection (`Op::MoeRoute`), and with `RouteTap::forced` runs those layers on the supplied
    // selection instead of their own. `None` everywhere but that harness: no op, no input, no
    // buffer, no download.
    mut route: Option<&mut RouteTap>,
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
    let qk_norm = c.qk_norm;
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
    let (mut k_fmt, mut v_fmt) =
        crate::seam::kv_session_fmts(c, ec, be.name(), crate::seam::kv_auto_q8())?;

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
                 `[device]` in the config file. See docs/models/deepseek-v4.md § Stage 4.",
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
            let exl3_mode = super::exl3::weight_mode(be.name(), be.capabilities().exl3, c, g)?;
            // ── upload weights in their NATIVE GGUF dtype (no host pre-dequant — the backend dequants
            //    lazily in `bytes_to_f32`, so a quant weight occupies ~quant size, not 8× f32). `wspecs`
            //    records each (dtype, numel) so `build` can declare the handle with the matching dtype; its
            //    order MUST equal the `g.weight()` order in `build` below. ──────────────────────────────────
            let mut wbufs: Vec<Box<dyn Buffer>> = Vec::new();
            let mut wspecs: Vec<(DType, usize)> = Vec::new();
            let mut layer_has_epb = vec![false; c.n_layer];
            // Load one weight (zero-copy mmap slice — no alloc, no memcpy) or CONCATENATE several into
            // one owned buffer (the combined gate+up upload; same dtype, row-major concat of [nff, ne]
            // tensors = a valid [k*nff, ne] tensor). Records the native dtype + element count so
            // `build` declares the handle to match.
            // NEOX→NORM row permute (qwen2, `Config::permute_qk_neox`): qwen2's GGUF keeps attn_q/attn_k
            // in the HF rotate-half order (the converter only permutes llama-arch), but the no-qknorm
            // path's `Op::Rope` is the INTERLEAVED rotation. Reordering each head's rows at load —
            // new[2p] = old[p], new[2p+1] = old[p + rd/2], dims past rope_dim pass through — makes NORM
            // rope over the permuted projections equal NEOX over the originals (llama.cpp's convert-time
            // permute), with no kernel variant on any backend. Row reorder is quant-block-safe (blocks
            // run along the input dim, whole rows move). Returns the head count for a q/k tensor, or
            // None (no permute).
            let qk_perm_heads = |name: &str| -> Option<usize> {
                if !c.permute_qk_neox {
                    return None;
                }
                if name.ends_with("attn_q.weight") || name.ends_with("attn_q.bias") {
                    Some(c.n_head)
                } else if name.ends_with("attn_k.weight") || name.ends_with("attn_k.bias") {
                    Some(c.n_kv)
                } else {
                    None
                }
            };
            let permute_rows = |src: &[u8], heads: usize, row_b: usize| -> AResult<Vec<u8>> {
                permute_neox_rows(src, heads, c.head_dim, c.rope_dim, row_b)
            };
            // The EXL3 linears kept as packed trellis, in upload order: each gets its two rotation
            // sign vectors after every other weight (`build` declares them in the same order).
            let mut native_names: Vec<String> = Vec::new();
            let mut wload = |names: &[&str]| -> AResult<()> {
                // Found AND the shape the graph will index it as: a mismatch is refused here, naming
                // both shapes, rather than read out of bounds by the first forward pass.
                let info = |name: &str| {
                    let mut t = g
                        .tensors()
                        .iter()
                        .find(|t| t.name == name)
                        .cloned()
                        .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
                    // An EXL3 weight is stored padded; it is loaded at its real shape.
                    if t.dtype == DType::Exl3 {
                        t.shape = super::exl3::real_shape(c, name, g)?.to_vec();
                    }
                    super::wshape::check_weight_shape(c, name, &t.shape)?;
                    Ok::<_, anyhow::Error>(t)
                };
                // Bytes-per-row for the permute: a weight row is `n_embd` elements of the tensor's
                // dtype (block-aligned); a bias "row" is one f32.
                let row_bytes = |name: &str, dt: DType| -> usize {
                    if name.ends_with(".bias") {
                        4
                    } else {
                        infr_gguf::nbytes(dt, c.n_embd)
                    }
                };
                let first_dtype = info(names[0])?.dtype;
                let (bytes, dt, numel) = if first_dtype == DType::Exl3
                    && super::exl3::takes_trellis(exl3_mode, names[0])
                {
                    // A native EXL3 linear keeps its packed trellis: the graph rotates around it
                    // (`exl3::Rotations`) and each linear has its own `suh` and `svh`, so there
                    // is no fused group, and a q/k row permute cannot be applied to packed tiles.
                    let [name] = names else {
                        return Err(anyhow!("native EXL3 weights are not fused: {names:?}"));
                    };
                    if qk_perm_heads(name).is_some() {
                        return Err(anyhow!(
                            "{name}: this model permutes q and k rows at load, which a packed EXL3 \
                             trellis cannot take; set `exl3.native` to false to run its dense F16 \
                             weights"
                        ));
                    }
                    let numel = info(name)?.shape.iter().product();
                    let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                    native_names.push((*name).to_string());
                    (WBytes::Mmap(tb), DType::Exl3, numel)
                } else if matches!(first_dtype, DType::I2S | DType::Exl3) {
                    // BitNet i2_s carries a per-TENSOR trailing f32 scale and an interleaved 128-group
                    // packing (see `DType::I2S`) — neither composes with the per-row weight streaming
                    // the seam does (permute_rows / row_bytes / the CPU Op::Linear all assume one quant
                    // block per weight row, and the GPU has no i2_s kernel). Host-dequant to f16 ONCE
                    // here; every downstream stage then treats it as a plain f16 weight. The f16
                    // footprint (numel*2) is exactly what `weights::tensor_resident_bytes` prices
                    // for `I2S`, so the VRAM budget stays honest. An EXL3 trellis (`DType::Exl3`) is
                    // not a row format either, and is dequantized the same way, in the dtype the
                    // backend's EXL3 mode names (`exl3::weight_mode`, which has refused a backend
                    // with none before the first upload).
                    let mut cat: Vec<u8> = Vec::new();
                    let mut numel = 0usize;
                    let mut dense_dt = DType::F16;
                    for name in names {
                        let i = info(name)?;
                        if i.dtype != first_dtype {
                            return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                        }
                        numel += i.shape.iter().product::<usize>();
                        let f16: Vec<u8> = if first_dtype == DType::Exl3 {
                            let (bytes, dt) = super::exl3::dense(c, name, g, exl3_mode)?;
                            dense_dt = dt;
                            bytes
                        } else {
                            let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                            let f32v = crate::dequant_block(DType::I2S, &tb)
                                .map_err(|e| anyhow!("{e}"))?;
                            f32v.iter()
                                .flat_map(|&x| infr_gguf::dequant::f32_to_f16_sat(x).to_le_bytes())
                                .collect()
                        };
                        match qk_perm_heads(name) {
                            Some(heads) => cat.extend_from_slice(&permute_rows(
                                &f16,
                                heads,
                                row_bytes(name, dense_dt),
                            )?),
                            None => cat.extend_from_slice(&f16),
                        }
                    }
                    (WBytes::Owned(cat), dense_dt, numel)
                } else if let [name] = names {
                    let i = info(name)?;
                    // MLA absorbed-form weights: the `mla` kernels (Vulkan/Metal) read wk_b/wv_b as
                    // PLAIN f32, but GGUFs carry them quantized (Q5_0/Q4K on V2-Lite). Host-dequant to
                    // f32 ONCE here — the same reason the I2S branch above dequants to f16 (no native
                    // dequant kernel). Without this the kernel indexes ~1M floats into a ~1/5-size
                    // quantized buffer → OOB GPU fault → device lost.
                    // The depthwise conv kernels (qwen35's `ssm_conv1d`, LFM's `shortconv.conv`) are
                    // read as plain f32 by every GPU conv shader too, so a file that stores one in
                    // f16 or bf16 is widened here the same way. So are biases, which Vulkan's
                    // `add_bias.comp` and the q/k row permute below read as f32: llama.cpp's
                    // converter writes every 1-D tensor as F32, but a safetensors directory keeps
                    // the checkpoint's bf16. The norm weights are the same case: the GPU norm
                    // kernels read them as plain f32 (`check_norm_weights_f32` refuses anything
                    // else), and a directory keeps them f16 or bf16.
                    let f32_wide = i.dtype != DType::F32
                        && (name.ends_with("ssm_conv1d.weight")
                            || name.ends_with("shortconv.conv.weight")
                            || name.ends_with(".bias")
                            || is_norm_weight(name));
                    if f32_wide
                        || c.deepseek2
                            && (name.ends_with("attn_k_b.weight")
                                || name.ends_with("attn_v_b.weight"))
                    {
                        let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                        let numel = i.shape.iter().product();
                        let bytes = widen_to_f32_bytes(i.dtype, &tb)?;
                        let bytes = match qk_perm_heads(name) {
                            Some(heads) => {
                                permute_rows(&bytes, heads, row_bytes(name, DType::F32))?
                            }
                            None => bytes,
                        };
                        (WBytes::Owned(bytes), DType::F32, numel)
                    } else {
                        let tb = g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?;
                        let numel = i.shape.iter().product();
                        match qk_perm_heads(name) {
                            Some(heads) => {
                                let rb = row_bytes(name, i.dtype);
                                (WBytes::Owned(permute_rows(&tb, heads, rb)?), i.dtype, numel)
                            }
                            None => (WBytes::Mmap(tb), i.dtype, numel),
                        }
                    }
                } else {
                    // A fused group (qkv, gate+up). Its components are handed over as VIEWS, not as a
                    // concatenated buffer: a binder that pages or streams the group registers their
                    // file ranges and never wants the bytes, and materializing here would build — and
                    // fault in — a multi-MB copy per group only to drop it. `WBytes::materialize` joins
                    // them for the binders that do read bytes.
                    //
                    // A permuted component (qwen2 q/k) is a load-time REWRITE with no on-disk form, so
                    // any group containing one falls back to the owned concat.
                    let mut parts = Vec::with_capacity(names.len());
                    let mut numel = 0usize;
                    let mut permuted = false;
                    let dt = info(names[0])?.dtype;
                    for name in names {
                        let i = info(name)?;
                        if i.dtype != dt {
                            return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                        }
                        numel += i.shape.iter().product::<usize>();
                        parts.push(g.tensor_bytes_arc(name).map_err(|e| anyhow!("{e}"))?);
                        permuted |= qk_perm_heads(name).is_some();
                    }
                    if !permuted {
                        (WBytes::Concat(parts), dt, numel)
                    } else {
                        let mut cat = Vec::new();
                        for (name, tb) in names.iter().zip(&parts) {
                            match qk_perm_heads(name) {
                                Some(heads) => cat.extend_from_slice(&permute_rows(
                                    tb,
                                    heads,
                                    row_bytes(name, dt),
                                )?),
                                None => cat.extend_from_slice(tb),
                            }
                        }
                        (WBytes::Owned(cat), dt, numel)
                    }
                };
                // bind_weight returns the EFFECTIVE dtype the buffer holds (the GPU binder may convert float
                // weights to f16), so the graph declares the handle to match what the backend will read.
                let (buf, eff_dt) = bind_weight(names[0], bytes, dt, numel)?;
                wbufs.push(buf);
                wspecs.push((eff_dt, numel));
                Ok(())
            };
            for l in 0..c.n_layer {
                let p = |s: &str| format!("blk.{l}.{s}");
                // qwen35 gated-DeltaNet linear-attention layer (see docs/models/qwen35.md): a wholly different
                // mixer, no q/k/v/qk_norm/attn_output/bias at all. `false` for every non-qwen35 model.
                let is_delta = c.qwen35 && !c.is_qwen35_attn_layer(l);
                // LFM short-convolution layer: in_proj, conv, out_proj and no attention tensor at all.
                let is_sc = c.is_shortconv_layer(l);
                let is_mla = c.deepseek2;
                // DeepSeek V4: neither MLA nor plain attention — single-head MQA KV, a low-rank grouped
                // output projection, attention sinks, hyper-connections and up to two compressor blocks
                // per layer. `false` for every other arch. See docs/models/deepseek-v4.md § Stage 4.
                let is_dsv4 = c.deepseek4;
                wload(&[&p("attn_norm.weight")])?;
                if is_mla {
                    // MLA: wq_a → q_a_norm → wq_b (or wq for lite), wkv_a_mqa, kv_a_norm, wk_b, wv_b, wo.
                    if !c.is_lite {
                        wload(&[&p("attn_q_a.weight")])?;
                        wload(&[&p("attn_q_a_norm.weight")])?;
                    }
                    wload(&[&p(if c.is_lite {
                        "attn_q.weight"
                    } else {
                        "attn_q_b.weight"
                    })])?;
                    wload(&[&p("attn_kv_a_mqa.weight")])?;
                    wload(&[&p("attn_kv_a_norm.weight")])?;
                    wload(&[&p("attn_k_b.weight")])?;
                    wload(&[&p("attn_v_b.weight")])?;
                    wload(&[&p("attn_output.weight")])?;
                    if c.deepseek32 {
                        // DeepSeek V3.2 lightning indexer (docs/models/deepseek.md § Stage 3), on EVERY
                        // layer — `deepseek32.cpp::load_arch_tensors` creates these five outside the
                        // dense-lead/MoE branch, so a dense-lead layer carries them too. `k_norm` is a
                        // mean-centred LayerNorm, hence a bias tensor alongside the weight under the
                        // one GGUF name (open question 8's shape, and the reason both are listed).
                        wload(&[&p("indexer.k_norm.weight")])?;
                        wload(&[&p("indexer.k_norm.bias")])?;
                        wload(&[&p("indexer.proj.weight")])?;
                        wload(&[&p("indexer.attn_k.weight")])?;
                        wload(&[&p("indexer.attn_q_b.weight")])?;
                    }
                } else if is_dsv4 {
                    // `deepseek4.cpp::load_arch_tensors`, in its order. The Q path is deepseek2's LoRA
                    // triple verbatim; everything after it is V4's own.
                    wload(&[&p("attn_sinks.weight")])?;
                    wload(&[&p("attn_q_a.weight")])?;
                    wload(&[&p("attn_q_a_norm.weight")])?;
                    wload(&[&p("attn_q_b.weight")])?;
                    // ONE KV head for every query head (MQA): `attn_kv` is `[n_embd, head_dim]`, not a
                    // per-head bank. `attn_kv_a_norm` is `LLM_TENSOR_ATTN_KV_NORM`, which shares its
                    // on-disk name with deepseek2's `LLM_TENSOR_ATTN_KV_A_NORM` (docs/models/deepseek.md open
                    // question 8) — two enum values, one string, and no way to tell them apart on disk.
                    wload(&[&p("attn_kv.weight")])?;
                    wload(&[&p("attn_kv_a_norm.weight")])?;
                    // Low-rank GROUPED output projection: `wo_a` over `o_group_count` groups, then
                    // `wo_b` back to n_embd. There is no single `attn_output` here.
                    wload(&[&p("attn_output_a.weight")])?;
                    wload(&[&p("attn_output_b.weight")])?;
                    // Hyper-connections: one (fn, base, scale) triple wrapping the attention sublayer
                    // and another wrapping the FFN. Both are per-layer and unconditional.
                    for name in [
                        "hc_attn_fn.weight",
                        "hc_attn_base.weight",
                        "hc_attn_scale.weight",
                        "hc_ffn_fn.weight",
                        "hc_ffn_base.weight",
                        "hc_ffn_scale.weight",
                    ] {
                        wload(&[&p(name)])?;
                    }
                    // The per-layer compression ratio decides which tensors this layer HAS: 0 carries
                    // no compressor at all, 4 and 128 carry the attention compressor, and 4 alone adds
                    // the lightning indexer with its own compressor. `Config::from_gguf` has already
                    // refused any other value, so these two comparisons cover every layer.
                    let ratio = c.layer_compress_ratio(l);
                    if ratio != 0 {
                        for name in [
                            "attn_compressor_kv.weight",
                            "attn_compressor_gate.weight",
                            "attn_compressor_ape.weight",
                            "attn_compressor_norm.weight",
                        ] {
                            wload(&[&p(name)])?;
                        }
                    }
                    if ratio == 4 {
                        // V4's indexer has no `attn_k` and no `k_norm`, unlike V3.2's: its keys come out
                        // of the compressor below, so `indexer_top_k` counts compressed BLOCKS.
                        for name in [
                            "indexer.proj.weight",
                            "indexer.attn_q_b.weight",
                            "indexer_compressor_kv.weight",
                            "indexer_compressor_gate.weight",
                            "indexer_compressor_ape.weight",
                            "indexer_compressor_norm.weight",
                        ] {
                            wload(&[&p(name)])?;
                        }
                    }
                } else if is_delta {
                    wload(&[&p("attn_qkv.weight")])?;
                    wload(&[&p("attn_gate.weight")])?;
                    wload(&[&p("ssm_conv1d.weight")])?;
                    wload(&[&p("ssm_alpha.weight")])?;
                    wload(&[&p("ssm_beta.weight")])?;
                    wload(&[&p("ssm_a")])?;
                    wload(&[&p("ssm_dt.bias")])?;
                    wload(&[&p("ssm_norm.weight")])?;
                    wload(&[&p("ssm_out.weight")])?;
                } else if is_sc {
                    wload(&[&p("shortconv.in_proj.weight")])?;
                    wload(&[&p("shortconv.conv.weight")])?;
                    wload(&[&p("shortconv.out_proj.weight")])?;
                } else if fuse_qkv {
                    wload(&[
                        &p("attn_q.weight"),
                        &p("attn_k.weight"),
                        &p("attn_v.weight"),
                    ])?;
                } else {
                    wload(&[&p("attn_q.weight")])?;
                    if has_wk[l] {
                        wload(&[&p("attn_k.weight")])?;
                    }
                    if has_wv[l] {
                        wload(&[&p("attn_v.weight")])?;
                    }
                }
                // Qwen2/2.5 q/k/v projection biases (small f32 [out_f] vectors). Loaded AFTER the q/k/v
                // weights so the upload order matches the `wpush` order below.
                if c.qkv_bias {
                    wload(&[&p("attn_q.bias")])?;
                    wload(&[&p("attn_k.bias")])?;
                    wload(&[&p("attn_v.bias")])?;
                }
                if qk_norm && !is_delta && !is_sc && !is_mla {
                    wload(&[&p("attn_q_norm.weight")])?;
                    if has_k_norm[l] {
                        wload(&[&p("attn_k_norm.weight")])?;
                    }
                }
                // V4's output projection is the low-rank `attn_output_a`/`_b` pair loaded above; it has
                // no single `attn_output` tensor, so it is excluded here alongside MLA and DeltaNet.
                if !is_delta && !is_sc && !is_mla && !is_dsv4 {
                    wload(&[&p("attn_output.weight")])?;
                }
                // LFM3's per-head output gate on every attention layer.
                if c.lfm3 && !is_sc {
                    wload(&[&p("attn_gate.weight")])?;
                }
                // bitnet SubLN: the attention-output RMSNorm sits BETWEEN the attention op and `wo` in
                // the graph, but load order is arbitrary as long as `wpush` mirrors it — kept right
                // after `attn_output` (its logical neighbor). `[n_embd]`, resident (small f32 norm).
                if c.sub_norm && !is_delta {
                    wload(&[&p("attn_sub_norm.weight")])?;
                }
                if c.sandwich_norm {
                    wload(&[&p("post_attention_norm.weight")])?;
                }
                // qwen35 names its post-mixer/pre-FFN norm `post_attention_norm.weight` on BOTH layer
                // kinds (not `ffn_norm.weight`) — same role (`lw.ffn_norm`), different tensor name.
                let ffn_norm_name = if c.qwen35 {
                    "post_attention_norm.weight"
                } else {
                    "ffn_norm.weight"
                };
                wload(&[&p(ffn_norm_name)])?;
                if c.dual_moe() {
                    // Dual FFN: dense GeGLU (n_ff=2112) ∥ 128-expert MoE (fused gate_up_exps + a
                    // per-expert down scale), summed — see docs/models/diffusion-gemma.md's FFN wiring. Shared
                    // by diffusion-gemma and the autoregressive gemma4 MoE (26B-A4B); identical tensors.
                    // `fuse_gu`: one concatenated [2*nff,ne] gate+up tensor (see the comment at its
                    // definition) instead of two separate n_ff=2112 tensors.
                    if fuse_gu {
                        wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
                    } else {
                        wload(&[&p("ffn_gate.weight")])?;
                        wload(&[&p("ffn_up.weight")])?;
                    }
                    wload(&[&p("ffn_down.weight")])?;
                    wload(&[&p("post_ffw_norm_1.weight")])?;
                    wload(&[&p("pre_ffw_norm_2.weight")])?;
                    wload(&[&p("ffn_gate_inp.weight")])?;
                    wload(&[&p("ffn_gate_inp.scale")])?;
                    wload(&[&p("ffn_gate_up_exps.weight")])?;
                    wload(&[&p("ffn_down_exps.weight")])?;
                    wload(&[&p("ffn_down_exps.scale")])?;
                    wload(&[&p("post_ffw_norm_2.weight")])?;
                } else if c.moe.is_some() && c.is_moe_layer(l) {
                    // qwen3moe / qwen35moe / llama4 / deepseek / ernie4_5-moe (MoE layer): router +
                    // stacked per-expert gate/up/down banks. The dense layers `Config::is_moe_layer`
                    // leaves out (a leading dense block, or off the interleave step) fall through to
                    // the dense branches below.
                    wload(&[&p("ffn_gate_inp.weight")])?;
                    wload(&[&p("ffn_gate_exps.weight")])?;
                    wload(&[&p("ffn_up_exps.weight")])?;
                    wload(&[&p("ffn_down_exps.weight")])?;
                    // Optional per layer where the reference loads it so (`Config::optional_router_bias`:
                    // deepseek2, ernie4_5-moe).
                    if c.optional_router_bias {
                        let ep_name = p("exp_probs_b.bias");
                        if g.tensors().iter().any(|t| t.name == ep_name) {
                            wload(&[&ep_name])?;
                            layer_has_epb[l] = true;
                        }
                    }
                    if c.deepseek4 {
                        // Hash-routed MoE: the first `hash_layer_count` layers pick their experts from
                        // a token-id → expert-id table INSTEAD of scoring the router bias, so the two
                        // tensors are mutually exclusive per layer — `deepseek4.cpp` creates exactly
                        // one of them. A V4 file is not optional about either (unlike deepseek2's
                        // `exp_probs_b`, which the pre-V3 GGUFs simply do not have).
                        if c.is_hash_moe_layer(l) {
                            wload(&[&p("ffn_gate_tid2eid.weight")])?;
                        } else {
                            wload(&[&p("exp_probs_b.bias")])?;
                            layer_has_epb[l] = true;
                        }
                    }
                    if c.shexp_ff > 0 {
                        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN alongside the routed
                        // bank. qwen35moe gates it by a per-token sigmoid (`ffn_gate_inp_shexp`); llama4
                        // has no gate tensor and sums it in plain — see `FfnW::Moe`'s `shexp` field.
                        if c.shexp_gated {
                            wload(&[&p("ffn_gate_inp_shexp.weight")])?;
                        }
                        wload(&[&p("ffn_gate_shexp.weight")])?;
                        wload(&[&p("ffn_up_shexp.weight")])?;
                        wload(&[&p("ffn_down_shexp.weight")])?;
                    }
                } else if fuse_gu {
                    wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
                    wload(&[&p("ffn_down.weight")])?;
                } else {
                    wload(&[&p("ffn_gate.weight")])?;
                    wload(&[&p("ffn_up.weight")])?;
                    wload(&[&p("ffn_down.weight")])?;
                }
                // bitnet SubLN: the FFN-intermediate RMSNorm (`[n_ff]`) applied BEFORE `ffn_down` in the
                // graph; loaded here to mirror the `wpush` order below. Only bitnet is dense-gated AND
                // `sub_norm`, so this never fires on a MoE/dual-FFN layer.
                if c.sub_norm {
                    wload(&[&p("ffn_sub_norm.weight")])?;
                }
                if c.sandwich_norm {
                    wload(&[&p("post_ffw_norm.weight")])?;
                }
                if e2b {
                    // gemma4 E2B per-layer input-embedding application weights.
                    wload(&[&p("inp_gate.weight")])?;
                    wload(&[&p("proj.weight")])?;
                    wload(&[&p("post_norm.weight")])?;
                }
            }
            // Globals: output_norm, lm_head. lm_head = `output.weight`, or (tied) the quantized
            // `token_embd.weight` mapped from the mmap and dequantized per-row by `Op::Linear` — same f32
            // values as the host `token_embd`, but zero-copy.
            wload(&["output_norm.weight"])?;
            if g.tensors().iter().any(|t| t.name == "output.weight") {
                wload(&["output.weight"])?;
            } else {
                wload(&["token_embd.weight"])?;
            }
            // DeepSeek V4's hyper-connection HEAD: the model-level triple that collapses the `hc_mult`
            // parallel residual streams back to one vector before `output_norm`. Model-level, not
            // per-layer (`output_hc_*`, no `blk.` prefix) — same standing as `output_norm`/`output`
            // above, which is why they load here rather than in the layer loop.
            if c.deepseek4 {
                wload(&["output_hc_fn.weight"])?;
                wload(&["output_hc_base.weight"])?;
                wload(&["output_hc_scale.weight"])?;
            }
            // GPU embed gather: untied models upload the quantized token_embd as one extra weight
            // slot (tied models reuse the lm_head slot above — same tensor). Order-sensitive:
            // mirrors `build`'s `w_embd` wpush, right after `w_lm`.
            if gpu_embed && untied_lm {
                wload(&["token_embd.weight"])?;
            } else if untied_lm {
                // Host-only embedding path (e.g. CPU backend with an untied `output.weight`):
                // `wload` never uploads `token_embd.weight`, so validate its shape here rather
                // than waiting for the first host gather.
                let t = g
                    .tensors()
                    .iter()
                    .find(|t| t.name == "token_embd.weight")
                    .ok_or_else(|| anyhow!("tensor not found: token_embd.weight"))?;
                super::wshape::check_weight_shape(c, "token_embd.weight", &t.shape)?;
            }
            // gemma4-E2B on-device per-layer gather: the (large, quantized) per-layer token
            // embedding table. Mirrors `build`'s `w_ple` wpush.
            if gpu_ple {
                wload(&["per_layer_token_embd.weight"])?;
            }
            // diffusion-gemma: top-level self-conditioning gated MLP. LOADED (occupies a weight-buffer
            // slot like any other tensor) but NOT READ by any Op this phase — Phase 1 is the
            // encoder-only causal prefill, which runs with self-conditioning permanently off (see
            // docs/models/diffusion-gemma.md); the canvas denoise graph (Phase 2+) is the first reader.
            // Loaded BEFORE the e2b block (mutually exclusive with it — no model is both) so the
            // `debug_assert_eq!` below, which indexes `wspecs` directly, isn't straddled by a later
            // `wload` call (the closure's mutable borrow of `wspecs` would conflict with that read).
            if c.diffusion_gemma {
                wload(&["self_cond_pre_norm.weight"])?;
                wload(&["self_cond_gate.weight"])?;
                wload(&["self_cond_up.weight"])?;
                wload(&["self_cond_down.weight"])?;
            }
            // gemma4 E2B: the per-layer input-embedding projection weights, native-uploaded like any
            // other weight (model_proj stays bf16 — the seam's native bf16 GEMV/GEMM reads it directly;
            // proj_norm is f32). The GPU graph prologue (in `build`, below) runs the GEMV + RMSNorm that
            // used to be a host loop. Declared here (in upload order) — `build` pushes the matching
            // handles right after `w_lm`/before `v_ones`.
            if e2b {
                wload(&["per_layer_model_proj.weight"])?;
                wload(&["per_layer_proj_norm.weight"])?;
                // Sanity-check the two uploads landed with the shapes the GPU prologue assumes
                // (model_proj is `[n_layer*npl, n_embd]`, proj_norm is `[npl]`).
                debug_assert_eq!(wspecs[wspecs.len() - 2].1, c.n_layer * npl * ne);
                debug_assert_eq!(wspecs[wspecs.len() - 1].1, npl);
            }
            // gemma4 weightless per-head V-norm = `QkNorm` with a unit weight (out = x/rms). One ones-vector
            // of the max head dim serves every layer (a narrower layer reads its leading prefix).
            if gemma4 {
                let ones = vec![1.0f32; max_hd];
                let b = be
                    .alloc(ones.len() * 4, BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                    .map_err(|e| anyhow!("{e}"))?;
                wbufs.push(b);
                wspecs.push((DType::F32, max_hd));
            }
            // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless FULL-WIDTH (ne-wide) RMSNorm
            // for the MoE router's own input (`rmsnorm_noscale(attn_out)`, see the graph-build wiring) —
            // a SEPARATE ones-vector from `v_ones` above (that one's per-HEAD width `max_hd`; this is
            // the whole residual width).
            if c.dual_moe() {
                let ones = vec![1.0f32; ne];
                let b = be
                    .alloc(ones.len() * 4, BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                    .map_err(|e| anyhow!("{e}"))?;
                wbufs.push(b);
                wspecs.push((DType::F32, ne));
            }
            // llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm on Q and K after rope (rope
            // layers only) = `QkNorm` with a unit weight. One `head_dim`-wide ones-vector serves every
            // rope layer (see the matching `qk_ones` handle in `build`).
            if c.kq_l2norm {
                let ones = vec![1.0f32; c.head_dim];
                let b = be
                    .alloc(ones.len() * 4, BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                    .map_err(|e| anyhow!("{e}"))?;
                wbufs.push(b);
                wspecs.push((DType::F32, c.head_dim));
            }
            // DeepSeek V4: a weightless RMSNorm over the FLATTENED `hc_mult * n_embd` widened residual
            // row is what feeds every hyper-connection mixing matmul (llama.cpp calls bare
            // `ggml_rms_norm` there). `Op::RmsNorm` requires a weight, so — exactly like the three
            // ones-vectors above — one `hc_mult*n_embd`-wide vector of 1.0 serves all of them
            // (`x * s * 1.0 == x * s` in IEEE). See the matching `hc_ones` handle in `build`.
            if c.deepseek4 {
                let ones = vec![1.0f32; c.hc_mult * ne];
                let b = be
                    .alloc(ones.len() * 4, BufferUsage::Weights)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                    .map_err(|e| anyhow!("{e}"))?;
                wbufs.push(b);
                wspecs.push((DType::F32, c.hc_mult * ne));
            }
            // DeepSeek MLA whose YaRN magnitude is not 1: the query rotary gain rows (see
            // `mla_q_rope_gain_rows`, and the matching `mla_q_gain` / `ix_q_gain` handles in
            // `build`).
            if let Some(gain) = mla_q_rope_gain(c) {
                for row in mla_q_rope_gain_rows(c, gain) {
                    let b = be
                        .alloc(row.len() * 4, BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(b.as_ref(), bytemuck::cast_slice(&row))
                        .map_err(|e| anyhow!("{e}"))?;
                    wbufs.push(b);
                    wspecs.push((DType::F32, row.len()));
                }
            }
            // Prism `prism.hadamard`: one scaled sign vector per transformed input width
            // (`crate::hadamard`, and the matching `hadamard` handles in `build`).
            if let Some(h) = &c.hadamard {
                for v in h.widths().iter().map(|&w| h.scaled_signs(w)) {
                    let b = be
                        .alloc(v.len() * 4, BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(b.as_ref(), bytemuck::cast_slice(&v))
                        .map_err(|e| anyhow!("{e}"))?;
                    wbufs.push(b);
                    wspecs.push((DType::F32, v.len()));
                }
            }
            // The native EXL3 linears' rotation signs: `suh`, then `svh / 128`, per linear in upload
            // order (`super::exl3::rotation_signs`; the matching handles are in `build`).
            for name in &native_names {
                let (suh, svh) = super::exl3::rotation_signs(name, g)?;
                for v in [suh, svh] {
                    let b = be
                        .alloc(v.len() * 4, BufferUsage::Weights)
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(b.as_ref(), bytemuck::cast_slice(&v))
                        .map_err(|e| anyhow!("{e}"))?;
                    wbufs.push(b);
                    wspecs.push((DType::F32, v.len()));
                }
            }
            Some((wbufs, wspecs, layer_has_epb))
        };
        // The weight-upload staging ring's bytes on this session's device, for the test that
        // the fit reads the room with the ring freed.
        #[cfg(test)]
        let ring_bytes = || {
            fresh
                .as_ref()
                .map(|f| &f.0)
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
        let room = be.device_alloc_room();
        let spill = be.kv_spill_armed();
        crate::seam::refuse_unallocatable_kv(
            ec,
            spill,
            &guarded,
            room,
            want_ctx,
            k_fmt,
            v_fmt,
            "after the weights",
            || {
                let budget = room?.saturating_sub(crate::seam::backend_post_kv_reserve(be));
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
            let weights = fresh.as_ref().map(|f| &f.0);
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
        struct RestoreReserve<'a>(&'a dyn Backend, u64);
        impl Drop for RestoreReserve<'_> {
            fn drop(&mut self) {
                self.0.set_kv_spill_reserve(self.1);
            }
        }
        let restore = spill
            .then(|| {
                crate::seam::kv_spill_reserve(
                    c,
                    ec,
                    want_ctx,
                    ubatch,
                    be.dense_paged(),
                    crate::seam::backend_post_kv_reserve(be),
                )
            })
            .map(|reserve| {
                be.set_kv_spill_reserve(if live.spilled { reserve } else { 0 });
                RestoreReserve(be, reserve)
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
        // What the allocations above took from the device's budget, as the device reports it: the
        // buffers themselves plus whatever the driver committed around them (on Vulkan each
        // buffer's own allocation, rounded up by the driver). One driver query, made only when
        // the debug line below is on or a test reads the figure.
        let kv_committed = (cfg!(test) || tracing::enabled!(tracing::Level::DEBUG))
            .then(|| room.zip(be.device_alloc_room()))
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
            Some((wbufs, wspecs, layer_has_epb)) => {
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
            staging_ring,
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
            staging_ring: _,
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
    // ChatSession-style prefix reuse: KV rows 0..start are already materialized for `cached`'s
    // shared prefix — prefill only the suffix. Always leave ≥1 prompt token to process so the
    // first generated token samples from fresh logits.
    //
    // A recurrent layer's state (qwen35's gated DeltaNet, LFM's short convolution) is an
    // APPEND-ONLY summary, not a per-position cache — it can't rewind to an arbitrary shared prefix
    // the way a real KV cache can, and neither can a DeepSeek V4 compressor's ring and block cache
    // (`Config::has_unrewindable_state` has why). So a turn reuses it ONLY when `prompt` exactly
    // EXTENDS `cached` (mirrors the old seam's `SeamState` rule); anything else (divergent prompt,
    // identical resend, first-ever call) zero-resets that state and re-prefills from scratch.
    // Dense/attention models keep the generic longest-common-prefix diff.
    //
    // SWA ring rewind guard: a ring layer RETAINS only its last `rows_l` positions — rows for
    // positions older than `high_water - rows_l` were recycled by newer writes. Re-prefilling from
    // `start` attends positions `[start - window, start)` on window layers, so a rewind deeper than
    // the ring's retained tail would read recycled rows. The high-water mark is `written_end`, not
    // `cached.len()`: an aborted prefill, a chained decode that stopped early, or an earlier longer
    // turn wrote positions `cached` no longer records.
    let ring_keeps = |start: usize, high_water: usize| -> bool {
        !kv_ring
            || start == 0
            || (0..c.n_layer)
                .filter(|&l| c.is_swa_layer(l))
                .map(|l| {
                    crate::seam::kv_rows_at(c, l, max_ctx, true, ring_ubatch, be.kv_row_align())
                })
                .filter(|&rows_l| rows_l < max_ctx) // a never-wrapping layer can't lose positions
                .all(|rows_l| {
                    start.saturating_sub(c.swa_window) >= high_water.saturating_sub(rows_l)
                })
    };
    let start = if denoise_req.is_some() {
        // No-op: a denoise call never touches `cached` (it isn't part of the prompt/generation
        // token stream) — `cached.truncate(start)` below is then a truncate-to-current-length.
        cached.len()
    } else if c.has_unrewindable_state() {
        let pfx = common_prefix_len(cached, prompt);
        // An EMPTY `cached` never reuses: the buffers can still hold a warmup generation's or a
        // pre-`SeamKv::reset` conversation's state, which `cached` no longer describes. Nor does
        // a state that has consumed more tokens than `cached` records (`written_end`): a chained
        // decode that stopped early ran its remaining steps on the device anyway.
        // Whenever plain reuse is out — a state that ran past `cached`, an identical resend, or a
        // prompt that diverges after the snapshot point — the snapshot the decode loop took at a
        // prefill boundary, `resume` tokens in, still applies if the new prompt starts with those
        // tokens: restore it and prefill from there. It describes `cached[..resume]` for as long
        // as it stays valid, since every turn that keeps it either extends `cached` or resumes
        // from it, and a zeroed state invalidates it.
        // The ring check runs here, against the high-water mark the restore below resets: once
        // restored, `written_end` no longer says how far past the snapshot the ring was written.
        let resume = super::weights::delta_snapshot_len(mtp_delta_ckpt)
            .filter(|&p| p > 0 && p <= pfx && p < prompt.len())
            .filter(|&p| ring_keeps(p, *written_end));
        if !cached.is_empty()
            && pfx == cached.len()
            && pfx < prompt.len()
            && *written_end == cached.len()
        {
            pfx
        } else if let Some(p) = resume {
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
        } else {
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
    } else {
        // `saturating_sub(1)` guards the empty-prompt underflow defensively; the early guard
        // above already rejects an empty non-denoise prompt, so for any real call this is the
        // plain `prompt.len() - 1` (leave ≥1 prompt token to sample the first logits from).
        common_prefix_len(cached, prompt).min(prompt.len().saturating_sub(1))
    };
    // A rewind the SWA ring cannot serve (see `ring_keeps`) falls back to a full re-prefill
    // (start = 0 — correctness over reuse; the full cache never hits this). Even a turn that
    // extends `cached` is checked. The recurrent-state arm above should never get here: it only
    // reuses a state whose `written_end` equals `cached.len()`, and then `ring_keeps` holds
    // whenever `start` came from a ring that `cached` itself wrote. Should it ever, the state it
    // kept has consumed `start` tokens, so it is zeroed with the rest rather than read from 0.
    let start = if ring_keeps(start, *written_end) {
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
    let mut rng = crate::sampling::resolve_seed(req, &ec.sampling);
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
    // docs/models/deepseek-v4.md § Stage 4.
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
                 // build the graph input as TOKEN IDS + an in-graph EmbedGather (gpu_embed
                 // callers) instead of the host-embedded f32 `hidden` rows.
                 use_ids: bool,
                 // Sets `Graph::mtp_verify` — see that field's doc. `true` from ONLY the
                 // speculative-VERIFY call site below (this fn's `verify` param is `Some`);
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
        let tap_now = DIAG_TAPS_NOW.with(|t| t.get());
        let mut diag_taps: Vec<DiagTapOut> = Vec::new();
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

        // Weights — declared in the SAME order as the upload loop, pulling (dtype, numel) from
        // `wspecs` so each handle carries its native GGUF dtype (the backend dequants on read).
        // `wpush` records the handle in the flat `weights` list (for binding) and returns it.
        let mut weights: Vec<TensorId> = Vec::new();
        let mut wi = 0usize;
        let mut wpush = |g: &mut Graph, weights: &mut Vec<TensorId>| -> TensorId {
            let (dt, n) = wspecs[wi];
            wi += 1;
            let id = g.weight(TensorDesc::new(vec![n], dt));
            weights.push(id);
            id
        };
        let mut lw: Vec<LayerW> = Vec::new();
        for l in 0..c.n_layer {
            let attn_norm = wpush(&mut g, &mut weights);
            // qwen35 gated-DeltaNet layer: 9 mixer weights, no q/k/v/qk_norm/bias/wo at all (mirrors
            // the `wload` skip above). `is_delta` is `false` for every non-qwen35 model.
            let is_delta = c.qwen35 && !c.is_qwen35_attn_layer(l);
            let is_sc = c.is_shortconv_layer(l);
            let is_mla = c.deepseek2;
            let mut mixer = if c.deepseek4 {
                // EXACT order of `wload`'s `is_dsv4` arm — `wpush` consumes `wspecs` sequentially,
                // so one handle out of place binds every later weight in the model one buffer off,
                // silently. The two hyper-connection triples are pushed right after `wo_b` for the
                // same reason (they upload there), even though they are not mixer weights.
                MixerW::Dsv4(Dsv4W {
                    sinks: wpush(&mut g, &mut weights),
                    wq_a: wpush(&mut g, &mut weights),
                    q_a_norm: wpush(&mut g, &mut weights),
                    wq_b: wpush(&mut g, &mut weights),
                    wkv: wpush(&mut g, &mut weights),
                    wkv_norm: wpush(&mut g, &mut weights),
                    wo_a: wpush(&mut g, &mut weights),
                    wo_b: wpush(&mut g, &mut weights),
                    // Declared after the hyper-connection triples below, in upload order.
                    comp: None,
                })
            } else if is_mla {
                let (wq_a, q_a_norm) = if c.is_lite {
                    (None, None)
                } else {
                    (
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                    )
                };
                let wq_b = wpush(&mut g, &mut weights);
                let wkv_a_mqa = wpush(&mut g, &mut weights);
                let kv_a_norm = wpush(&mut g, &mut weights);
                let wk_b = wpush(&mut g, &mut weights);
                let wv_b = wpush(&mut g, &mut weights);
                let wo = wpush(&mut g, &mut weights);
                // DeepSeek V3.2's five lightning-indexer slots, in the SAME order as the `wload`
                // arm above — `wpush` consumes `wspecs` SEQUENTIALLY, so a missing or reordered
                // declaration here would bind every later weight in the layer one buffer off,
                // silently.
                let indexer = c.deepseek32.then(|| IndexerW {
                    k_norm: wpush(&mut g, &mut weights),
                    k_norm_b: wpush(&mut g, &mut weights),
                    proj: wpush(&mut g, &mut weights),
                    attn_k: wpush(&mut g, &mut weights),
                    attn_q_b: wpush(&mut g, &mut weights),
                });
                MixerW::Mla(MlaW {
                    wq_a,
                    q_a_norm,
                    wq_b,
                    wkv_a_mqa,
                    kv_a_norm,
                    wk_b,
                    wv_b,
                    wo,
                    indexer,
                })
            } else if is_delta {
                let qkv = wpush(&mut g, &mut weights);
                let gate = wpush(&mut g, &mut weights);
                let conv1d = wpush(&mut g, &mut weights);
                let alpha = wpush(&mut g, &mut weights);
                let beta = wpush(&mut g, &mut weights);
                let ssm_a = wpush(&mut g, &mut weights);
                let dt_bias = wpush(&mut g, &mut weights);
                let ssm_norm = wpush(&mut g, &mut weights);
                let out = wpush(&mut g, &mut weights);
                MixerW::DeltaNet(DeltaW {
                    qkv,
                    gate,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    out,
                })
            } else if is_sc {
                // `wload`'s `is_sc` arm: in_proj, conv, out_proj.
                MixerW::ShortConv(ShortConvW {
                    in_proj: wpush(&mut g, &mut weights),
                    conv: wpush(&mut g, &mut weights),
                    out_proj: wpush(&mut g, &mut weights),
                })
            } else {
                // Fused QKV: ONE concatenated weight handle serves q/k/v (the builder bakes each
                // projection's `w_off` slice); split form declares three.
                let (wq, wk, wv) = if fuse_qkv {
                    let wqkv = wpush(&mut g, &mut weights);
                    (wqkv, Some(wqkv), Some(wqkv))
                } else {
                    let wq = wpush(&mut g, &mut weights);
                    let wk = if has_wk[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    };
                    let wv = if has_wv[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    };
                    (wq, wk, wv)
                };
                // Qwen2 q/k/v biases — pushed here to match the `wload` order (after the q/k/v
                // weights, before qk_norm). Always three separate handles (they add to the SPLIT
                // q/k/v buffers, independent of whether the weights were fused).
                let (qb, kb, vb) = if c.qkv_bias {
                    (
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                    )
                } else {
                    (None, None, None)
                };
                let (q_norm, k_norm) = if qk_norm {
                    let q_norm = wpush(&mut g, &mut weights);
                    let k_norm = if has_k_norm[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    };
                    (Some(q_norm), k_norm)
                } else {
                    (None, None)
                };
                let wo = wpush(&mut g, &mut weights);
                // LFM3's `attn_gate`, loaded right after `attn_output`.
                let head_gate = c.lfm3.then(|| wpush(&mut g, &mut weights));
                MixerW::Attn(AttnW {
                    wq,
                    wk,
                    wv,
                    qb,
                    kb,
                    vb,
                    q_norm,
                    k_norm,
                    wo,
                    head_gate,
                })
            };
            // DeepSeek V4's two hyper-connection triples, in `wload`'s order: attn `(fn, base,
            // scale)` then ffn `(fn, base, scale)`.
            let hc = c.deepseek4.then(|| LayerHcW {
                attn: HcTriple {
                    w_fn: wpush(&mut g, &mut weights),
                    base: wpush(&mut g, &mut weights),
                    scale: wpush(&mut g, &mut weights),
                },
                ffn: HcTriple {
                    w_fn: wpush(&mut g, &mut weights),
                    base: wpush(&mut g, &mut weights),
                    scale: wpush(&mut g, &mut weights),
                },
            });
            // A compressed V4 layer's compressor, then a ratio-4 layer's indexer: `wload`'s
            // `ratio != 0` and `ratio == 4` blocks, which upload right after the two triples.
            if let MixerW::Dsv4(d) = &mut mixer {
                let ratio = c.layer_compress_ratio(l);
                // One compressor's four handles, in `wload`'s `kv, gate, ape, norm` order (a
                // struct expression evaluates its fields in the order written).
                fn compressor(mut next: impl FnMut() -> TensorId) -> Dsv4CompressorW {
                    Dsv4CompressorW {
                        kv: next(),
                        gate: next(),
                        ape: next(),
                        norm: next(),
                    }
                }
                if ratio != 0 {
                    let attn = compressor(|| wpush(&mut g, &mut weights));
                    let indexer = (ratio == 4).then(|| Dsv4IndexerW {
                        proj: wpush(&mut g, &mut weights),
                        attn_q_b: wpush(&mut g, &mut weights),
                        comp: compressor(|| wpush(&mut g, &mut weights)),
                    });
                    d.comp = Some(Dsv4CompW { attn, indexer });
                }
            }
            // bitnet SubLN attention-output norm — mirrors the `wload` push right after
            // `attn_output.weight` (loaded under the same `c.sub_norm && !is_delta` gate; bitnet
            // has no DeltaNet layers, so `is_delta` is always false there).
            let attn_sub_norm = if c.sub_norm && !is_delta {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let post_attn = if c.sandwich_norm {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let ffn_norm = wpush(&mut g, &mut weights);
            let ffn = if c.dual_moe() {
                let d_gate = wpush(&mut g, &mut weights);
                // fused: `d_up` is the SAME handle as `d_gate` (one concatenated upload, see the
                // matching `wload` above) — never separately read; mirrors `FfnW::Moe`'s
                // `up_exps: gate_up_exps` pattern for the same reason.
                let d_up = if fuse_gu {
                    d_gate
                } else {
                    wpush(&mut g, &mut weights)
                };
                FfnW::DiffusionMoe {
                    d_gate,
                    d_up,
                    fused_gu: fuse_gu,
                    d_down: wpush(&mut g, &mut weights),
                    d_post_norm: wpush(&mut g, &mut weights),
                    m_pre_norm: wpush(&mut g, &mut weights),
                    router: wpush(&mut g, &mut weights),
                    router_scale: wpush(&mut g, &mut weights),
                    gate_up_exps: wpush(&mut g, &mut weights),
                    down_exps: wpush(&mut g, &mut weights),
                    down_scale: wpush(&mut g, &mut weights),
                    m_post_norm: wpush(&mut g, &mut weights),
                }
            } else if c.moe.is_some() && c.is_moe_layer(l) {
                FfnW::Moe {
                    router: wpush(&mut g, &mut weights),
                    gate_exps: wpush(&mut g, &mut weights),
                    up_exps: wpush(&mut g, &mut weights),
                    down_exps: wpush(&mut g, &mut weights),
                    // ONE slot, two possible tensors: `wload`'s deepseek4 arm uploads
                    // `ffn_gate_tid2eid.weight` on a hash-routed layer and `exp_probs_b.bias` on
                    // every other, exclusively — so exactly one handle is pushed here, in that
                    // slot, or every later weight in the model binds one buffer off.
                    exp_probs_b: if layer_has_epb[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    },
                    tid2eid: if c.is_hash_moe_layer(l) {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    },
                    shexp: if c.shexp_ff > 0 {
                        // Order MUST mirror the `wload` above: `gate_inp` (qwen35moe only) precedes
                        // the gate/up/down. llama4 has no gate tensor (`gate_inp = None`).
                        let gate_inp = if c.shexp_gated {
                            Some(wpush(&mut g, &mut weights))
                        } else {
                            None
                        };
                        Some(MoeSharedW {
                            gate_inp,
                            wgate: wpush(&mut g, &mut weights),
                            wup: wpush(&mut g, &mut weights),
                            wdown: wpush(&mut g, &mut weights),
                        })
                    } else {
                        None
                    },
                }
            } else if fuse_gu {
                FfnW::DenseFused {
                    wgu: wpush(&mut g, &mut weights),
                    wdown: wpush(&mut g, &mut weights),
                }
            } else {
                FfnW::Dense {
                    wgate: wpush(&mut g, &mut weights),
                    wup: wpush(&mut g, &mut weights),
                    wdown: wpush(&mut g, &mut weights),
                }
            };
            // bitnet SubLN FFN-intermediate norm — mirrors the `wload` push right after `ffn_down`.
            let ffn_sub_norm = if c.sub_norm {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let post_ffw = if c.sandwich_norm {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let (pl_inp_gate, pl_proj, pl_post_norm) = if e2b {
                (
                    Some(wpush(&mut g, &mut weights)),
                    Some(wpush(&mut g, &mut weights)),
                    Some(wpush(&mut g, &mut weights)),
                )
            } else {
                (None, None, None)
            };
            lw.push(LayerW {
                attn_norm,
                mixer,
                hc,
                attn_sub_norm,
                post_attn,
                ffn_norm,
                ffn,
                ffn_sub_norm,
                post_ffw,
                pl_inp_gate,
                pl_proj,
                pl_post_norm,
            });
        }
        let w_out_norm = wpush(&mut g, &mut weights);
        let w_lm = wpush(&mut g, &mut weights);
        // DeepSeek V4's hyper-connection HEAD triple (`output_hc_fn/base/scale`) — model-level, and
        // uploaded right after the lm_head, so declared right after it too. `output_hc_fn` is
        // `{hc_dim, hc}` rather than `{hc_dim, (2+hc)*hc}`: the head has no sublayer to wrap, so
        // its `mixes` IS the `pre` chunk and `Op::HyperConnectMix { gates: None }` reads it at the
        // same `scale[0]`/`base[0..hc]` indices.
        let hc_head = c.deepseek4.then(|| HcTriple {
            w_fn: wpush(&mut g, &mut weights),
            base: wpush(&mut g, &mut weights),
            scale: wpush(&mut g, &mut weights),
        });
        // GPU embed gather table: tied-lm_head models read the w_lm slot (same tensor); untied
        // models declare the extra upload here (mirrors the wload order).
        // Declarations MIRROR THE UPLOADS (generation-gated `gpu_embed`/`gpu_ple`, NOT the
        // per-build `use_ids`): wpush consumes wspecs sequentially, so a use_ids=false build
        // (MTP verify, DG denoise) must still declare every uploaded slot or every later
        // weight handle binds one buffer off.
        let w_embd = if gpu_embed && untied_lm {
            Some(wpush(&mut g, &mut weights))
        } else if gpu_embed {
            Some(w_lm) // tied: the lm_head slot IS the token_embd table
        } else {
            None
        };
        let w_ple = if gpu_ple {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // diffusion-gemma: self-conditioning gated-MLP handles — declared to match `wload`'s
        // upload order (right after lm_head, before the e2b projection weights). Read by the
        // in-graph SC subgraph below when `gpu_sc == Some(true)`; harmlessly unread otherwise
        // (every other build, including the CPU denoise path, which computes SC on the
        // host — see `diffusion_self_cond`).
        let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = if c.diffusion_gemma {
            (
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
            )
        } else {
            (None, None, None, None)
        };
        // Phase-B perf: the SC soft-embedding weight — `token_embd` dequantized + TRANSPOSED to
        // f16 `[n_embd, n_vocab]` (row e holds embedding dim e across every vocab token; the
        // reference's `sc_embT` / `dg_ensure_sc_embT`). NOT a GGUF tensor (`wpush` doesn't cover
        // it) — built once on the host from the already-dequantized `token_embd` and bound
        // separately by the denoise call site (see `SeamKv::sc_embt`).
        let sc_embt_id = if gpu_sc == Some(true) {
            Some(g.weight(TensorDesc::new(vec![c.vocab * ne], DType::F16)))
        } else {
            None
        };
        // gemma4 E2B per-layer input-embedding projection weights — declared here to match the
        // `wload` upload order (right after lm_head/self_cond, before the gemma4 V-norm ones-vector).
        let (mp_w, pn_w) = if e2b {
            (
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
            )
        } else {
            (None, None)
        };
        let v_ones = if gemma4 {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless full-width (ne) RMSNorm
        // ones-vector for the MoE router's own input — see the matching upload in
        // `generate_dense_backend`'s init block.
        let router_ones = if c.dual_moe() {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // llama4 weightless per-head Q/K L2-norm ones-vector (`head_dim`-wide) — upload order
        // matches the `if c.kq_l2norm` block above.
        let qk_ones = if c.kq_l2norm {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // DeepSeek V4's `hc_mult*n_embd`-wide ones-vector for the weightless RMSNorm that feeds
        // every hyper-connection mixing matmul — upload order matches the `if c.deepseek4` block
        // at the end of the weight loop above.
        let hc_ones = if c.deepseek4 {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // The MLA query rotary gain rows, when the YaRN magnitude is not 1 — upload order matches
        // `mla_q_rope_gain_rows`: the MLA head's, then deepseek32's indexer head's.
        let (mla_q_gain, ix_q_gain) = if mla_q_rope_gain(c).is_some() {
            let mla = wpush(&mut g, &mut weights);
            (Some(mla), c.deepseek32.then(|| wpush(&mut g, &mut weights)))
        } else {
            (None, None)
        };
        // Prism `prism.hadamard`: the sign vectors, in upload order, and the scratch activation
        // a forward transform writes (as wide as its widest input).
        let hadamard = c.hadamard.as_ref().map(|h| {
            let signs = h
                .widths()
                .iter()
                .map(|&w| (w, wpush(&mut g, &mut weights)))
                .collect();
            let widest = h.widths().last().copied().unwrap_or(0);
            crate::hadamard::HadamardOps {
                block: h.block,
                signs,
                latent_embd: h.latent_embd,
                head: h.head,
                out: g.internal(f32d(batch * widest)),
            }
        });
        // Native EXL3 (`exl3::Rotations`): the two sign vectors of every trellis weight, declared
        // after all else in the order the upload loop pushed them.
        let declared = weights.clone();
        let exl3_signs = super::exl3::pair_signs(&declared, wspecs, || wpush(&mut g, &mut weights));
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
        // DeepSeek V4 scratch (docs/models/deepseek-v4.md § Stage 4), all f32 and all `.max(1)`-guarded so a
        // non-V4 model (`hc_mult`/`o_lora_rank`/… all 0) still gets valid, harmlessly-tiny
        // allocations — the same convention as the E2B/qwen35 scratch above.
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
        // **This replication is an ASSUMPTION, not a transcription** — `docs/models/deepseek-v4.md` § Stage 4
        // was written from `llama-kv-cache-dsv4.cpp` and `deepseek4.cpp`'s attention/HC/MoE blocks,
        // and neither it nor `docs/backlog.md` § B-DSV4-WIRING records how the reference seeds the
        // widened stream. Replicating the input across streams is what the hyper-connections
        // formulation calls for and what makes the head's collapse a partition of unity at depth 0;
        // it is recorded as unverified in `docs/backlog.md` § B-DSV4-HC. Part of the prologue: a
        // span past layer 0 reads the stream an earlier span left in `hcr[0]`.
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
            let tap_new = tap_now && l < DIAG_NEW_TAP_LAYERS;
            if tap_new && l == 0 && l_first == 0 {
                push_diag_tap(
                    &mut g,
                    &mut diag_taps,
                    l,
                    DiagTapKind::Embed,
                    hidden,
                    batch,
                    ne,
                );
            }
            g.push(Op::RmsNorm {
                x: attn_in,
                weight: lw.attn_norm,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
            if tap_new {
                push_diag_tap(
                    &mut g,
                    &mut diag_taps,
                    l,
                    DiagTapKind::AttnNormOut,
                    hn,
                    batch,
                    ne,
                );
            }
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
            if let MixerW::DeltaNet(dw) = &lw.mixer {
                // gated-DeltaNet linear attention (see docs/models/qwen35.md) — no KV cache; the
                // recurrent state lives in `k_cache[l]`/`v_cache[l]` (repurposed as
                // conv_state/s_state, see the matching alloc in `generate_dense_backend`).
                g.push(Op::Linear {
                    x: mix_x,
                    weight: dw.qkv,
                    dst: dn_qkvbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_cc as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: mix_x,
                    weight: dw.gate,
                    dst: dn_zbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_di as u32,
                    w_off: 0,
                });
                g.push(Op::Conv1dSilu {
                    x: dn_qkvbuf,
                    weight: dw.conv1d,
                    state: k_cache[l],
                    dst: dn_convout,
                    rows: batch as u32,
                    channels: q35_cc as u32,
                    kernel: c.ssm_d_conv as u32,
                });
                // Strided DeltaNet: when INFR_DELTA_STRIDED=1 and batch==1 (decode only —
                // the chunked prefill path doesn't support stride), q/k/v read from conv_out,
                // skipping 3 CopyStrided dispatches per layer. Only on a backend that honours
                // the stride (`Backend::deltanet_strided`).
                let delta_strided = batch == 1 && delta_strided_ok;
                if !delta_strided {
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: 0,
                        src_stride: q35_cc as u32,
                        dst: dn_qbuf,
                        dst_off: 0,
                        dst_stride: q35_keydim as u32,
                        rows: batch as u32,
                        n: q35_keydim as u32,
                    });
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: q35_keydim as u32,
                        src_stride: q35_cc as u32,
                        dst: dn_kbuf,
                        dst_off: 0,
                        dst_stride: q35_keydim as u32,
                        rows: batch as u32,
                        n: q35_keydim as u32,
                    });
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: (2 * q35_keydim) as u32,
                        src_stride: q35_cc as u32,
                        dst: dn_vbuf,
                        dst_off: 0,
                        dst_stride: (q35_nv * q35_vd) as u32,
                        rows: batch as u32,
                        n: (q35_nv * q35_vd) as u32,
                    });
                }
                g.push(Op::Linear {
                    x: hn,
                    weight: dw.beta,
                    dst: dn_bbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_nv as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: dw.alpha,
                    dst: dn_abuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_nv as u32,
                    w_off: 0,
                });
                let (q_src, k_src, v_src) = if delta_strided {
                    (dn_convout, dn_convout, dn_convout)
                } else {
                    (dn_qbuf, dn_kbuf, dn_vbuf)
                };
                g.push(Op::DeltaNet {
                    q: q_src,
                    k: k_src,
                    v: v_src,
                    b: dn_bbuf,
                    a: dn_abuf,
                    a_coef: dw.ssm_a,
                    dt_bias: dw.dt_bias,
                    state: v_cache[l],
                    dst: dn_out,
                    rows: batch as u32,
                    n_vhead: q35_nv as u32,
                    n_khead: q35_nk as u32,
                    head_k: q35_kd as u32,
                    head_v: q35_vd as u32,
                    eps: 1e-6,
                    src_stride: if delta_strided { q35_cc as u32 } else { 0 },
                });
                // silu-gated RMSNorm per v-head: rmsnorm(out, ssm_norm) then * silu(z). Fused into
                // ONE dispatch when the backend supports it (see `fuse_gated_rmsnorm`'s doc) — the
                // split form's GatedAct reads QkNorm's freshly-written `dn_out`, a real
                // read-after-write hazard the fusion removes.
                if fuse_gated_rmsnorm {
                    g.push(Op::GatedRmsNorm {
                        x: dn_out,
                        weight: dw.ssm_norm,
                        gate: dn_zbuf,
                        dst: dn_out,
                        rows: batch as u32,
                        n_head: q35_nv as u32,
                        head_dim: q35_vd as u32,
                        eps,
                    });
                } else {
                    g.push(Op::QkNorm {
                        x: dn_out,
                        weight: Some(dw.ssm_norm),
                        dst: dn_out,
                        rows: batch as u32,
                        n_head: q35_nv as u32,
                        head_dim: q35_vd as u32,
                        eps,
                        x_stride: 0,
                    });
                    g.push(Op::GatedAct {
                        gate: dn_zbuf,
                        up: dn_out,
                        dst: dn_out,
                        rows: batch as u32,
                        nff: (q35_nv * q35_vd) as u32,
                        act: Activation::Silu,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: None,
                    });
                }
                let out_x = match (&hadamard, c.hadamard.as_ref().and_then(|h| h.gdn_perm)) {
                    (Some(h), Some(perm)) if hfold(Site::MixerOut) => {
                        h.forward_grouped(&mut g, dn_out, batch, q35_di, perm)
                    }
                    (Some(h), None) if hfold(Site::MixerOut) => {
                        h.forward(&mut g, dn_out, batch, q35_di)
                    }
                    _ => dn_out,
                };
                g.push(Op::Linear {
                    x: out_x,
                    weight: dw.out,
                    dst: sub,
                    m: batch as u32,
                    in_f: q35_di as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // DeltaNet's residual contribution is already in `sub` — skip the attention-only
                // code below (query/key/value projections, RoPE, Attention, o-proj) entirely.
            } else if let MixerW::ShortConv(sw) = &lw.mixer {
                // LFM gated short convolution (`build_lfm_shortconv`): in_proj to B | C | X, then
                // C ⊙ conv(B ⊙ X) with the history in `k_cache[l]`, then out_proj.
                let (bcx, conv, _) =
                    lfm_scratch.expect("an LFM short-convolution layer declares its scratch");
                g.push(Op::Linear {
                    x: hn,
                    weight: sw.in_proj,
                    dst: bcx,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: (3 * ne) as u32,
                    w_off: 0,
                });
                g.push(Op::ShortConv {
                    bcx,
                    weight: sw.conv,
                    state: k_cache[l],
                    dst: conv,
                    rows: batch as u32,
                    channels: ne as u32,
                    kernel: c.shortconv_l_cache as u32,
                });
                g.push(Op::Linear {
                    x: conv,
                    weight: sw.out_proj,
                    dst: sub,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
            } else if let MixerW::Dsv4(mw) = &lw.mixer {
                // ── DeepSeek V4 attention ─────────────────────────────────────────────────────
                // `docs/models/deepseek-v4.md` § Stage 4. A ratio-0 layer is pure sliding window; a ratio-128
                // (HCA) layer adds its compressor between the raw cache write and the attention,
                // and attends its compressed cache beside the raw window; a ratio-4 (CSA) layer
                // adds two compressors and the lightning indexer, and attends the CSA rows the
                // indexer keeps.
                let hd4 = c.head_dim as u32; // MQA: one KV head of this width serves every q head
                let rd = c.rope_dim as u32;
                let qrow4 = (nh as u32) * hd4;
                let qlr = c.q_lora_rank as u32;
                let ogc = c.o_group_count as u32;
                let olr = c.o_lora_rank as u32;
                let hdg = qrow4 / ogc;
                // Ratio-0 layers rope PLAIN: `deepseek4.cpp` passes `freq_scale = 1`,
                // `ext_factor = 0` and both betas 0 there, so there is no YaRN ramp and no mscale
                // — only the compressed tiers use `compress_rope_theta` with YaRN, on every rope
                // of the layer (`Dsv4Rope::for_layer`). Either way the `backward` de-rope below is
                // an exact inverse of the forward rope (`Op::Rope::backward`'s doc: ggml's
                // forward-then-back scales by mscale², and V4 cancels mscale to 1 at every one of
                // its rope call sites).
                let rope4 = super::dsv4_emit::Dsv4Rope::for_layer(c, l, yarn_ff);

                // Q: wq_a → q_a_norm → wq_b, then a WEIGHTLESS per-head RMS norm (bare
                // `ggml_rms_norm` after the reshape to [head_dim, n_head, n_tokens] — there is no
                // `attn_q_norm` tensor in a V4 file, which is why `Op::QkNorm` takes `None`).
                g.push(Op::Linear {
                    x: hn,
                    weight: mw.wq_a,
                    dst: d4_qa,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: qlr,
                    w_off: 0,
                });
                g.push(Op::RmsNorm {
                    x: d4_qa,
                    weight: mw.q_a_norm,
                    dst: d4_qa,
                    rows: batch as u32,
                    dim: qlr,
                    eps,
                });
                g.push(Op::Linear {
                    x: d4_qa,
                    weight: mw.wq_b,
                    dst: q,
                    m: batch as u32,
                    in_f: qlr,
                    out_f: qrow4,
                    w_off: 0,
                });
                g.push(Op::QkNorm {
                    x: q,
                    weight: None,
                    dst: q,
                    rows: batch as u32,
                    n_head: nh as u32,
                    head_dim: hd4,
                    eps,
                    x_stride: 0,
                });
                // Rope the head's TAIL: `Dsv4Rope::tail` extracts each head's rope slice, rotates
                // it and writes it back, the same dance the MLA arm does for `k_pe`.
                let rope_tail = |g: &mut Graph, x: TensorId, pack: TensorId, heads: u32, back| {
                    rope4.tail(g, x, pack, batch as u32, heads, positions, back);
                };
                if rd > 0 {
                    rope_tail(&mut g, q, d4_rq, nh as u32, false);
                }

                // KV: ONE head for the whole layer (`attn_kv` is `[n_embd, head_dim]`), RMS-normed
                // over the full row, then roped on the same tail. Written ONCE, to the K cache:
                // V4's attention is `build_attn_mha(q, k_all, k_all, …)`, so V IS K and the
                // attention below reads that one cache as both sides (`crate::seam::kv_row_elems`
                // gives the V side no rows).
                g.push(Op::Linear {
                    x: hn,
                    weight: mw.wkv,
                    dst: d4_kv,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: hd4,
                    w_off: 0,
                });
                g.push(Op::RmsNorm {
                    x: d4_kv,
                    weight: mw.wkv_norm,
                    dst: d4_kv,
                    rows: batch as u32,
                    dim: hd4,
                    eps,
                });
                if rd > 0 {
                    rope_tail(&mut g, d4_kv, d4_rkv, 1, false);
                }
                g.push(Op::WriteKv {
                    src: d4_kv,
                    cache: k_cache[l],
                    rows: batch as u32,
                    row_stride: hd4,
                    pos: start_pos as u32,
                });
                // A compressed layer's compressors commit every block this graph completes BEFORE
                // the attention below, so the token that completes a block attends it.
                let comp_seg = mw.comp.as_ref().and_then(|cw| {
                    dsv4_tiers
                        .as_ref()
                        .expect("a V4 graph declares its compressed tiers")
                        .emit(
                            &mut g,
                            c,
                            cw,
                            super::dsv4_emit::Dsv4LayerIn {
                                x: hn,
                                qr: d4_qa,
                                positions,
                            },
                            &comp[l],
                            rope4,
                            eps,
                        )
                });
                // The attention kernels read an **f16** q (`q16`), so the normed+roped f32 query is
                // cast into it exactly as a NoPE layer casts its unroped one — `Op::Copy`,
                // whose lowering does the f32→f16 conversion. The rope itself has to stay on the
                // f32 buffer: Vulkan's `backward` rope build is f32-out only, and the de-rope reads
                // the ATTENTION OUTPUT, not this.
                g.push(Op::Copy {
                    src: q,
                    src_off: 0,
                    dst: q16,
                    dst_off: 0,
                    n: (batch as u32) * qrow4,
                });
                g.push(Op::Attention {
                    q: q16,
                    k_cache: k_cache[l],
                    v_cache: k_cache[l],
                    dst: attn,
                    rows: batch as u32,
                    kv_len: (start_pos + batch) as u32,
                    n_head: nh as u32,
                    n_kv: 1,
                    head_dim: hd4,
                    // Plain 1/√head_dim at all three of V4's attention call sites — none of
                    // stage 2's mscale² games.
                    scale: 1.0 / (c.head_dim as f32).sqrt(),
                    mask,
                    pos: start_pos as u32,
                    sinks: Some(mw.sinks),
                    // V4 has no raw-side score bias; CSA's top-k selection rides the compressed
                    // segment's own `bias`.
                    key_bias: None,
                    comp: comp_seg,
                });
                // DE-ROPE the attention output's rope slice, per head, by the QUERY position —
                // `ggml_rope_ext_back` at the same theta and layout as the forward q rope. Nothing
                // else in the DeepSeek family rotates backwards.
                if rd > 0 {
                    rope_tail(&mut g, attn, d4_rq, nh as u32, true);
                }
                // Grouped low-rank output projection. `wo_a` read as `{hd_g, o_lora_rank,
                // o_group_count}`: group `g` takes input columns `[g*hd_g, (g+1)*hd_g)` of the
                // concatenated heads against weight rows `[g*o_lora_rank, (g+1)*o_lora_rank)`
                // (`w_off`, which is row-aligned because it is a whole multiple of `hd_g == in_f`)
                // and lands in output columns `[g*o_lora_rank, …)`. Then one `wo_b` back to n_embd.
                for grp in 0..ogc {
                    g.push(Op::CopyStrided {
                        src: attn,
                        src_off: grp * hdg,
                        src_stride: qrow4,
                        dst: d4_xg,
                        dst_off: 0,
                        dst_stride: hdg,
                        rows: batch as u32,
                        n: hdg,
                    });
                    g.push(Op::Linear {
                        x: d4_xg,
                        weight: mw.wo_a,
                        dst: d4_og,
                        m: batch as u32,
                        in_f: hdg,
                        out_f: olr,
                        w_off: grp * olr * hdg,
                    });
                    g.push(Op::CopyStrided {
                        src: d4_og,
                        src_off: 0,
                        src_stride: olr,
                        dst: d4_oa,
                        dst_off: grp * olr,
                        dst_stride: ogc * olr,
                        rows: batch as u32,
                        n: olr,
                    });
                }
                g.push(Op::Linear {
                    x: d4_oa,
                    weight: mw.wo_b,
                    dst: sub,
                    m: batch as u32,
                    in_f: ogc * olr,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // `sub` is the attention sublayer's output; the hyper-connection POST below closes
                // the wrap in place of the usual residual add.
            } else if let MixerW::Mla(mw) = &lw.mixer {
                // DeepSeek V2+ MLA — absorbed form. Scratch tensors declared above.
                let mla_q = mla_q.expect("deepseek2 model without mla_q scratch");
                let mla_k16 = mla_k16.expect("deepseek2 model without mla_k16 scratch");
                let kv_cmpr = mla_kv_cmpr.expect("deepseek2 model without mla_kv_cmpr scratch");
                let kv_rope = mla_rope.expect("deepseek2 model without mla_rope scratch");
                let key_len = (c.kv_lora_rank + c.qk_rope_dim) as u32;
                let qk_nope = c.head_k_mla as u32;
                let qk_rope = c.qk_rope_dim as u32;
                let q_head_dim = qk_nope + qk_rope;
                let qrow = (c.n_head as u32) * q_head_dim;
                let kv_lora = c.kv_lora_rank as u32;
                let v_hd = c.v_head_dim as u32;

                // Q: wq_a (opt) → RMSNorm → wq_b (or wq for lite).
                if let (Some(wq_a), Some(qan)) = (mw.wq_a, mw.q_a_norm) {
                    g.push(Op::Linear {
                        x: hn,
                        weight: wq_a,
                        dst: attn,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: c.q_lora_rank as u32,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: attn,
                        weight: qan,
                        dst: attn,
                        rows: batch as u32,
                        dim: c.q_lora_rank as u32,
                        eps,
                    });
                    g.push(Op::Linear {
                        x: attn,
                        weight: mw.wq_b,
                        dst: mla_q,
                        m: batch as u32,
                        in_f: c.q_lora_rank as u32,
                        out_f: qrow,
                        w_off: 0,
                    });
                } else {
                    g.push(Op::Linear {
                        x: hn,
                        weight: mw.wq_b,
                        dst: mla_q,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: qrow,
                        w_off: 0,
                    });
                }

                // ── deepseek32's lightning indexer ────────────────────────────────────────
                // Runs on EVERY layer, between q_a_norm and the MLA attention, and decides which
                // keys that layer's attention may see. `deepseek32.cpp`'s `// lightning indexer`
                // block, in its order: queries off the same normed low-rank `qr` that `wq_b`
                // consumes (`attn`, which `Op::Mla` only overwrites later), keys and per-head
                // weights off the attn-normed input (`hn` — llama.cpp's `cur`).
                //
                // `key_mask` is `None` for deepseek2, which attends every causally-eligible key.
                // The emit reads `mw.indexer`, NOT `c.deepseek32`: a V3.2 model whose indexer
                // weights were not captured therefore takes the `else` below and FAILS loudly,
                // instead of quietly running the deepseek2 graph over every key.
                let key_mask = match &mw.indexer {
                    None => {
                        assert!(
                            !c.deepseek32,
                            "deepseek32 model reached the MLA emit with no lightning-indexer \
                             weights captured — running the deepseek2 graph here would attend \
                             every key instead of the indexer's top-k. See docs/models/deepseek.md § \
                             Stage 3."
                        );
                        None
                    }
                    Some(ix) => {
                        let ix_q = ix_q.expect("deepseek32 model without ix_q scratch");
                        let ix_k = ix_k.expect("deepseek32 model without ix_k scratch");
                        let ix_w = ix_w.expect("deepseek32 model without ix_w scratch");
                        let ix_topk = ix_topk.expect("deepseek32 model without ix_topk scratch");
                        let ix_mask = ix_mask.expect("deepseek32 model without ix_mask scratch");
                        let ix_nh = c.indexer_n_head as u32;
                        let ix_hd = c.indexer_head_size as u32;
                        let kv_len = (start_pos + batch) as u32;
                        // The indexer head is `[rope | nope]` — rope FIRST, the OPPOSITE of the
                        // MLA head's `[nope | rope]`. That is why both ropes below are a plain
                        // `Op::Rope` over the head's leading `qk_rope` dims with no offset and no
                        // split: the op rotates `[0, rope_dim)` of each `head_dim`-wide head and
                        // passes the tail through. llama.cpp writes the nope view's offset as
                        // `row_size(nope)` where the layout means `row_size(rope)`; the two
                        // coincide only because V3.2 has nope == rope == 64. This port takes the
                        // layout ("rope occupies the head's first `n_rot` dims") and so does not
                        // depend on that coincidence — `synthetic_deepseek32_indexer_head_is_rope_
                        // then_nope` runs it at nope != rope, where the two readings differ.
                        assert!(
                            c.indexer_head_size > c.qk_rope_dim,
                            "deepseek32 indexer head_size {} must exceed the rope width {} — the \
                             head is [rope | nope] and there has to be a nope part",
                            c.indexer_head_size,
                            c.qk_rope_dim
                        );
                        // indexer_k = LayerNorm(indexer_attn_k · x), rope'd, then cached. ONE key
                        // row per token, shared by every indexer query head (MQA).
                        g.push(Op::Linear {
                            x: hn,
                            weight: ix.attn_k,
                            dst: ix_k,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: ix_hd,
                            w_off: 0,
                        });
                        // A real mean-centred LayerNorm WITH bias (`Op::LayerNorm`), on its own
                        // hardcoded 1e-6 epsilon — not the GGUF's RMS epsilon. The only non-RMS
                        // norm in the DeepSeek family.
                        g.push(Op::LayerNorm {
                            x: ix_k,
                            weight: ix.k_norm,
                            bias: ix.k_norm_b,
                            dst: ix_k,
                            rows: batch as u32,
                            dim: ix_hd,
                            eps: c.norm_eps,
                        });
                        // NEOX, hardcoded in `deepseek32.cpp` (`LLAMA_ROPE_TYPE_NEOX`), while the
                        // MLA q_pe/k_pe rope a few lines below stays NORM. Same width, same
                        // frequencies, same YaRN divisors — different element pairing.
                        g.push(Op::Rope {
                            x: ix_k,
                            positions,
                            dst: ix_k,
                            rows: batch as u32,
                            n_head: 1,
                            head_dim: ix_hd,
                            rope_dim: qk_rope,
                            theta,
                            freq_factors: yarn_ff,
                            x_stride: 0,
                            neox: true,
                            backward: false,
                        });
                        // The indexer's own KV cache — a SECOND per-token cache alongside the
                        // 576-wide MLA one, carried on the V side this arch leaves unused (see
                        // `crate::seam::kv_row_elems`). Written before the scoring reads it.
                        g.push(Op::WriteKv {
                            src: ix_k,
                            cache: v_cache[l],
                            rows: batch as u32,
                            row_stride: ix_hd,
                            pos: start_pos as u32,
                        });
                        // indexer_q = indexer_attn_q_b · qr, same `[rope | nope]` head, same NEOX
                        // rope. Not cached — queries never are.
                        g.push(Op::Linear {
                            x: attn,
                            weight: ix.attn_q_b,
                            dst: ix_q,
                            m: batch as u32,
                            in_f: c.q_lora_rank as u32,
                            out_f: ix_nh * ix_hd,
                            w_off: 0,
                        });
                        g.push(Op::Rope {
                            x: ix_q,
                            positions,
                            dst: ix_q,
                            rows: batch as u32,
                            n_head: ix_nh,
                            head_dim: ix_hd,
                            rope_dim: qk_rope,
                            theta,
                            freq_factors: yarn_ff,
                            x_stride: 0,
                            neox: true,
                            backward: false,
                        });
                        // The YaRN magnitude the reference's rope puts on this query and on the
                        // cached key, applied to the query alone (`mla_q_rope_gain`).
                        if let Some(gain) = ix_q_gain {
                            g.push(Op::MulVec {
                                x: ix_q,
                                vec: gain,
                                dst: ix_q,
                                rows: batch as u32 * ix_nh,
                                n: ix_hd,
                            });
                        }
                        // Per-head weights `w[t, h]`, UNSCALED — `Op::LightningIndexer` applies
                        // the `1/sqrt(head_dim * n_head)` normaliser to the WEIGHT, which is where
                        // llama.cpp folds it too ("pre-scale weights to avoid scaling operations
                        // on huge indexer_score tensor").
                        g.push(Op::Linear {
                            x: hn,
                            weight: ix.proj,
                            dst: ix_w,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: ix_nh,
                            w_off: 0,
                        });
                        g.push(Op::LightningIndexer {
                            q: ix_q,
                            k_cache: v_cache[l],
                            weights: ix_w,
                            dst: ix_topk,
                            rows: batch as u32,
                            kv_len,
                            n_head: ix_nh,
                            head_dim: ix_hd,
                            top_k: ix_top_k as u32,
                            scale: 1.0 / ((ix_hd * ix_nh) as f32).sqrt(),
                            pos: start_pos as u32,
                            block_ratio: 1,
                        });
                        // Expand the indices into the additive `-inf`-outside-top-k score mask the
                        // MLA kernels add. llama.cpp materialises the same mask and runs DENSE
                        // attention over the full n_kv — the FLOP saving is not taken, only the
                        // numerics are faithful (docs/models/deepseek.md § "How top-k feeds attention").
                        g.push(Op::TopkMask {
                            idx: ix_topk,
                            dst: ix_mask,
                            rows: batch as u32,
                            kv_len,
                            top_k: ix_top_k as u32,
                        });
                        Some(ix_mask)
                    }
                };

                // KV: wkv_a_mqa → mla_k16 (f32). Split into kv_cmpr and k_pe, norm+rope, reassemble.
                g.push(Op::Linear {
                    x: hn,
                    weight: mw.wkv_a_mqa,
                    dst: mla_k16,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: key_len,
                    w_off: 0,
                });
                // Extract kv_cmpr (first kv_lora columns), norm it.
                g.push(Op::CopyStrided {
                    src: mla_k16,
                    src_off: 0,
                    src_stride: key_len,
                    dst: kv_cmpr,
                    dst_off: 0,
                    dst_stride: kv_lora,
                    rows: batch as u32,
                    n: kv_lora,
                });
                g.push(Op::RmsNorm {
                    x: kv_cmpr,
                    weight: mw.kv_a_norm,
                    dst: kv_cmpr,
                    rows: batch as u32,
                    dim: kv_lora,
                    eps,
                });
                // Copy normed kv_cmpr back.
                g.push(Op::CopyStrided {
                    src: kv_cmpr,
                    src_off: 0,
                    src_stride: kv_lora,
                    dst: mla_k16,
                    dst_off: 0,
                    dst_stride: key_len,
                    rows: batch as u32,
                    n: kv_lora,
                });
                // Extract k_pe (last qk_rope columns), rope it.
                g.push(Op::CopyStrided {
                    src: mla_k16,
                    src_off: kv_lora,
                    src_stride: key_len,
                    dst: kv_rope,
                    dst_off: 0,
                    dst_stride: qk_rope,
                    rows: batch as u32,
                    n: qk_rope,
                });
                g.push(Op::Rope {
                    x: kv_rope,
                    positions,
                    dst: kv_rope,
                    rows: batch as u32,
                    n_head: 1,
                    head_dim: qk_rope,
                    rope_dim: qk_rope,
                    theta,
                    freq_factors: yarn_ff,
                    x_stride: 0,
                    // NORM (interleaved pairs) — DeepSeek's main rope, and NOT the NEOX one the
                    // indexer above hardcodes. All five DeepSeek arches report
                    // `LLAMA_ROPE_TYPE_NORM` from `llama_model_rope_type`.
                    neox: false,
                    backward: false,
                });
                // Copy roped k_pe back.
                g.push(Op::CopyStrided {
                    src: kv_rope,
                    src_off: 0,
                    src_stride: qk_rope,
                    dst: mla_k16,
                    dst_off: kv_lora,
                    dst_stride: key_len,
                    rows: batch as u32,
                    n: qk_rope,
                });
                // WriteKv.
                g.push(Op::WriteKv {
                    src: mla_k16,
                    cache: k_cache[l],
                    rows: batch as u32,
                    row_stride: key_len,
                    pos: start_pos as u32,
                });

                // MLA attention (the kernel handles q_pe rope internally).
                // YaRN mscale² adjustment (llama.cpp `src/models/deepseek2.cpp`, applied as a
                // CONSTANT whenever yarn scaling is on — not gated on context length): the
                // interpolated frequencies soften the attention, so the score is boosted by
                // `mscale²` where `mscale = attn_factor_org * (1 + 0.1*log_mul*ln(1/freq_scale))`
                // and `attn_factor_org = yarn_attn_factor * (1 + 0.1*ln(1/freq_scale))` with
                // `yarn_attn_factor = ratio/(1 + 0.1*ln(1/freq_scale))` when log_mul != 0
                // (`config::yarn_mscale_ratio`; on deepseek2 the ratio is 1, so attn_factor_org =
                // 1.0 for V2-Lite's log_mul = 0.707). ggml's rope ALSO scales
                // the q_pe/k_pe vectors themselves by `attn_factor_org` (`rope_yarn`'s `mscale`);
                // that reaches only the rotary half of the score, so it cannot be folded into this
                // whole-score scale — the `mla_q_gain` multiply below applies it, and the kernels
                // need only the frequency divisors.
                // The GGUF's `rope.scaling.attn_factor` multiplies `attn_factor` BEFORE
                // `attn_factor_org` is recovered from it, matching llama-context.cpp's
                // `cparams.yarn_attn_factor *= hparams.rope_attn_factor`. Plain (non-yarn) MLA has
                // `freq_scale = 1`, so the same expression collapses to `attn_factor²/sqrt(...)`.
                let mla_scale = if c.rope_scaling_yarn {
                    // fs_inv = ln(1/freq_scale) = ln(factor) — NOT ln(1/factor) (that is the
                    // negative; the GGUF's factor=40 gives +ln 40 = +3.6889).
                    let fs_inv = infr_core::math::ln(c.rope_scaling_factor);
                    // `yarn_mscale_ratio` is exactly 1 on deepseek2, and differs from it on
                    // deepseek32 with a multiplier other than 1 (the reference keys that rule on
                    // the arch string).
                    let yarn_attn_factor = if c.rope_yarn_log_mul != 0.0 {
                        crate::config::yarn_mscale_ratio(
                            c.deepseek32,
                            c.rope_scaling_factor,
                            c.rope_yarn_log_mul,
                        ) * (1.0 / (1.0 + 0.1 * fs_inv))
                    } else {
                        1.0
                    };
                    let attn_factor = yarn_attn_factor * c.rope_attn_factor;
                    let attn_factor_org = attn_factor * (1.0 + 0.1 * fs_inv);
                    let mscale = attn_factor_org * (1.0 + 0.1 * c.rope_yarn_log_mul * fs_inv);
                    mscale * mscale / ((qk_nope + qk_rope) as f32).sqrt()
                } else {
                    let mscale = c.rope_attn_factor;
                    mscale * mscale / ((qk_nope + qk_rope) as f32).sqrt()
                };
                // ggml's rope also scales q_pe and k_pe by the YaRN magnitude; that is the query
                // rotary gain here (`mla_q_rope_gain`). Rope is linear, so scaling before the
                // kernel ropes q_pe is exact.
                if let Some(gain) = mla_q_gain {
                    g.push(Op::MulVec {
                        x: mla_q,
                        vec: gain,
                        dst: mla_q,
                        rows: (batch * c.n_head) as u32,
                        n: q_head_dim,
                    });
                }
                // Mistral-Large-3's attention temperature (`Config::attn_temp_scale`). The
                // reference multiplies each row of the absorbed query `[q_nope·wk_b | rope(q_pe)]`
                // by its position's factor; absorption and rope are linear in the query, so
                // scaling the query before the kernel does both gives the same scores. Every
                // factor is exactly 1 until a row's position reaches the floor scale, so a batch
                // wholly before it emits nothing and builds the graph it always did.
                if c.attn_temp_scale != 0.0 && start_pos + batch > c.attn_temp_floor_scale as usize
                {
                    g.push(Op::AttnTemp {
                        x: mla_q,
                        dst: mla_q,
                        rows: batch as u32,
                        n: qrow,
                        pos: start_pos as u32,
                        floor_scale: c.attn_temp_floor_scale,
                        scale: c.attn_temp_scale,
                        // `deepseek2.cpp`'s `f_attn_temp_offset`.
                        offset: 0,
                    });
                }
                g.push(Op::Mla {
                    q: mla_q,
                    k_cache: k_cache[l],
                    wk_b: mw.wk_b,
                    wv_b: mw.wv_b,
                    dst: attn,
                    rows: batch as u32,
                    kv_len: (start_pos + batch) as u32,
                    n_head: c.n_head as u32,
                    q_head_dim,
                    kv_lora_rank: kv_lora,
                    qk_nope_dim: qk_nope,
                    qk_rope_dim: qk_rope,
                    v_head_dim: v_hd,
                    scale: mla_scale,
                    mask,
                    pos: start_pos as u32,
                    theta,
                    freq_factors: yarn_ff,
                    key_bias: key_mask,
                });
                // wo projection into `sub`. The residual add is NOT emitted here: every mixer arm
                // leaves its sublayer output in `sub` and the shared tail below closes the wrap
                // (`hidden += sub`, or the hyper-connection POST for V4). Pushing one here too
                // added the attention output to the residual stream TWICE on every DeepSeek2
                // layer, which cost V2-Lite's next-token distribution 0.33 probability cosine
                // against llama.cpp at a ten-token prompt. Guarded by
                // `synthetic_deepseek2_attention_enters_the_residual_once`.
                g.push(Op::Linear {
                    x: attn,
                    weight: mw.wo,
                    dst: sub,
                    m: batch as u32,
                    in_f: (c.n_head as u32) * v_hd,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // Skip the standard attention code below (q/k/v, RoPE, Attn, o-proj).
                // Continue to FFN.
            } else {
                let MixerW::Attn(aw) = &lw.mixer else {
                    unreachable!("every other mixer is handled above")
                };
                if let Some(qkv) = qkvbuf {
                    // Fused QKV (prefill): ONE wide GEMM over the concatenated weight — the separate
                    // q/k/v GEMMs are narrow-n and underfill the GPU — then split rows into q/k/v.
                    let stride = (qrow + 2 * kvrow) as u32;
                    g.push(Op::Linear {
                        x: mix_x,
                        weight: aw.wq,
                        dst: qkv,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: stride,
                        w_off: 0,
                    });
                    for (dst, off, n) in [
                        (q, 0u32, qrow as u32),
                        (k, qrow as u32, kvrow as u32),
                        (v, (qrow + kvrow) as u32, kvrow as u32),
                    ] {
                        g.push(Op::CopyStrided {
                            src: qkv,
                            src_off: off,
                            src_stride: stride,
                            dst,
                            dst_off: 0,
                            dst_stride: n,
                            rows: batch as u32,
                            n,
                        });
                    }
                } else if fuse_qkv {
                    // Fused QKV (decode): three offset GEMVs into the concatenated weight — the same
                    // dispatch count as the split form, no staging copies.
                    for (dst, off, n) in [
                        (q, 0usize, qrow),
                        (k, qrow * ne, kvrow),
                        (v, (qrow + kvrow) * ne, kvrow),
                    ] {
                        g.push(Op::Linear {
                            x: mix_x,
                            weight: aw.wq,
                            dst,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: n as u32,
                            w_off: off as u32,
                        });
                    }
                } else if c.attn_out_gate {
                    // qwen35 attention layers pack q + a SIGMOID output gate INTERLEAVED per head in
                    // `attn_q` (`[h0 q(hd) | h0 gate(hd) | h1 q | h1 gate | …]`, NOT two contiguous
                    // blocks — see docs/models/qwen35.md). Project into `qg` (width 2*qrow) then split each
                    // head's two halves into the packed `q` / `gate_a` scratch.
                    g.push(Op::Linear {
                        x: mix_x,
                        weight: aw.wq,
                        dst: qg,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: (qrow * 2) as u32,
                        w_off: 0,
                    });
                    // qwen35 attn_out_gate: QkNormRope reads q from qg with stride,
                    // GatedAct(sigmoid) reads gate from qg with stride.
                    // No CopyStrided needed — both ops consume qg directly.
                } else {
                    lin(&mut g, mix_x, aw.wq, q, batch, ne, qrow);
                }
                // Qwen2 q-bias: `q += qb` after the projection (all three projection paths converge on
                // `q` here), before RoPE. `Wx + b`.
                if let Some(qb) = aw.qb {
                    g.push(Op::AddBias {
                        x: q,
                        bias: qb,
                        dst: q,
                        rows: batch as u32,
                        n: qrow as u32,
                    });
                }
                if own_kv {
                    if !fuse_qkv {
                        lin(
                            &mut g,
                            mix_x,
                            aw.wk
                                .expect("a layer that owns its KV always loads attn_k (has_wk)"),
                            k,
                            batch,
                            ne,
                            kvrow,
                        );
                        // V projection, or (gemma4 full layers) V = the raw K projection, copied BEFORE
                        // K is QK-normed + RoPE'd.
                        match aw.wv {
                            Some(wv) => lin(&mut g, mix_x, wv, v, batch, ne, kvrow),
                            None => g.push(Op::Copy {
                                src: k,
                                src_off: 0,
                                dst: v,
                                dst_off: 0,
                                n: (batch * kvrow) as u32,
                            }),
                        }
                    }
                    // Qwen2 k/v-bias: `k += kb`, `v += vb` after the projections (here q/k/v are all
                    // materialized in every path — fused prefill/decode projected k/v above, the split
                    // form just did), BEFORE the K RoPE and the V-norm/WriteKv. Emitted before the K
                    // QkNormRope so that op stays adjacent to its WriteKv (see below).
                    if let Some(kb) = aw.kb {
                        g.push(Op::AddBias {
                            x: k,
                            bias: kb,
                            dst: k,
                            rows: batch as u32,
                            n: kvrow as u32,
                        });
                    }
                    if let Some(vb) = aw.vb {
                        g.push(Op::AddBias {
                            x: v,
                            bias: vb,
                            dst: v,
                            rows: batch as u32,
                            n: kvrow as u32,
                        });
                    }
                    // gemma4 weightless per-head RMSNorm on V (= x/rms) before caching. Emitted BEFORE
                    // the K QkNormRope so that op stays ADJACENT to its WriteKv — the Vulkan adapter's
                    // kv_write_peephole only fuses an immediately-following pair, and the record-once
                    // decode path REQUIRES the K write fused (a standalone f16 WriteKv has no dyn
                    // kernel). V only depends on the raw K projection, so the order is free.
                    if let Some(ones) = v_ones {
                        g.push(Op::QkNorm {
                            x: v,
                            weight: Some(ones),
                            dst: v,
                            rows: batch as u32,
                            n_head: nkv as u32,
                            head_dim: hd as u32,
                            eps,
                            x_stride: 0,
                        });
                    }
                    if tap_new {
                        // `k` is still the raw projection here (the K norm+RoPE writes `k16`).
                        push_diag_tap(
                            &mut g,
                            &mut diag_taps,
                            l,
                            DiagTapKind::KLin,
                            k,
                            batch,
                            kvrow,
                        );
                    }
                    if tap_now {
                        push_diag_tap(
                            &mut g,
                            &mut diag_taps,
                            l,
                            DiagTapKind::VPost,
                            v,
                            batch,
                            kvrow,
                        );
                    }
                    // K tap: a second, identical K norm+RoPE into its own f16 Output, BEFORE the real
                    // op, so the real one stays adjacent to its `WriteKv` (the `Rope→WriteKv` fusion
                    // only fuses an adjacent pair, and fusing redirects the output into the cache,
                    // leaving no tensor to copy).
                    if tap_now {
                        let kt = declare_diag_tap(
                            &mut g,
                            &mut diag_taps,
                            l,
                            DiagTapKind::KPost,
                            DType::F16,
                            batch,
                            kvrow,
                        );
                        match (aw.k_norm, nope, l2norm) {
                            (Some(kn), _, _) => g.push(Op::QkNormRope {
                                x: k,
                                weight: kn,
                                positions,
                                dst: kt,
                                rows: batch as u32,
                                n_head: nkv as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                eps,
                                freq_factors: layer_ff,
                                x_stride: 0,
                            }),
                            (None, false, None) => g.push(Op::Rope {
                                x: k,
                                positions,
                                dst: kt,
                                rows: batch as u32,
                                n_head: nkv as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                freq_factors: layer_ff,
                                x_stride: 0,
                                neox: false,
                                backward: false,
                            }),
                            _ => panic!("INFR_TOL_TAPS: no KPost tap for this layer's K path"),
                        }
                    }
                    // K: fused QkNorm+RoPE (qwen3/gemma) → f16 `k16`, else RoPE alone (llama) in-place f32.
                    let k_write = match aw.k_norm {
                        Some(kn) => {
                            g.push(Op::QkNormRope {
                                x: k,
                                weight: kn,
                                positions,
                                dst: k16,
                                rows: batch as u32,
                                n_head: nkv as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                eps,
                                freq_factors: layer_ff,
                                x_stride: 0,
                            });
                            k16
                        }
                        None if nope => {
                            // NoPE layer (llama4 global, smollm3): NO rope, NO L2-norm — the
                            // reference caches the RAW K projection. `Op::Copy` is a
                            // value-preserving cast here (CPU stores every buffer as f32
                            // regardless of declared dtype, so this is a no-op there; Vulkan's
                            // WriteKv/attention kernels require the f16 scratch, and the adapter's
                            // `Op::Copy` lowering casts f32→f16 instead of a raw byte copy when
                            // src/dst dtypes differ).
                            g.push(Op::Copy {
                                src: k,
                                src_off: 0,
                                dst: k16,
                                dst_off: 0,
                                n: (batch * nkv * hd) as u32,
                            });
                            k16
                        }
                        None => {
                            // llama (no k-norm): interleaved RoPE straight to the f16 scratch — the
                            // same fused shape as the qk-norm path, so the Vulkan peephole redirects
                            // the write into the KV cache and the decode replays via rope_f16_dyn.
                            g.push(Op::Rope {
                                x: k,
                                positions,
                                dst: k16,
                                rows: batch as u32,
                                n_head: nkv as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                freq_factors: layer_ff,
                                x_stride: 0,
                                // llama-family NORM (interleaved) rope. `Config::permute_qk_neox`
                                // is what makes this reproduce NEOX for a rotate-half GGUF.
                                neox: false,
                                backward: false,
                            });
                            // llama4 rope layer: weightless per-head L2-norm on the roped K.
                            if let Some(ones) = l2norm {
                                g.push(Op::QkNorm {
                                    x: k16,
                                    weight: Some(ones),
                                    dst: k16,
                                    rows: batch as u32,
                                    n_head: nkv as u32,
                                    head_dim: hd as u32,
                                    eps,
                                    x_stride: 0,
                                });
                            }
                            k16
                        }
                    };
                    g.push(Op::WriteKv {
                        src: k_write,
                        cache: k_cache[l],
                        rows: batch as u32,
                        row_stride: kvrow as u32,
                        pos: start_pos as u32,
                    });
                    g.push(Op::WriteKv {
                        src: v,
                        cache: v_cache[l],
                        rows: batch as u32,
                        row_stride: kvrow as u32,
                        pos: start_pos as u32,
                    });
                }
                if tap_new && !c.attn_out_gate {
                    // `q` is still the raw projection here (the Q norm+RoPE writes `q16`).
                    push_diag_tap(&mut g, &mut diag_taps, l, DiagTapKind::QLin, q, batch, qrow);
                }
                // Q: fused QkNorm+RoPE (qwen3/gemma) → f16 `q16`, else RoPE alone (llama) in-place f32.
                let q_attn = match aw.q_norm {
                    Some(qn) => {
                        // Interleaved q+g buffer: skip CopyStrided, QkNormRope reads from qg with stride.
                        let (q_src, q_stride) = if c.attn_out_gate {
                            (qg, (nh * 2 * hd) as u32)
                        } else {
                            (q, 0)
                        };
                        g.push(Op::QkNormRope {
                            x: q_src,
                            weight: qn,
                            positions: q_positions,
                            dst: q16,
                            rows: batch as u32,
                            n_head: nh as u32,
                            head_dim: hd as u32,
                            rope_dim: rope_dim as u32,
                            theta,
                            eps,
                            freq_factors: layer_ff,
                            x_stride: q_stride,
                        });
                        q16
                    }
                    None if nope => {
                        // NoPE layer (llama4 global, smollm3): Q is UNROPED — cast the raw f32
                        // projection into q16 the same way K does above (`Op::Copy`,
                        // value-preserving; see its doc there). llama4's reference multiplies Q by
                        // an attention-temperature scale here; it is exactly 1.0 only below
                        // `Config::faithful_ctx_limit`, which is why the context is capped there.
                        // smollm3's applies none.
                        g.push(Op::Copy {
                            src: q,
                            src_off: 0,
                            dst: q16,
                            dst_off: 0,
                            n: (batch * nh * hd) as u32,
                        });
                        q16
                    }
                    None => {
                        // llama: Q roped to the f16 scratch (the attention kernels read f16 q).
                        g.push(Op::Rope {
                            x: q,
                            positions: q_positions,
                            dst: q16,
                            rows: batch as u32,
                            n_head: nh as u32,
                            head_dim: hd as u32,
                            rope_dim: rope_dim as u32,
                            theta,
                            freq_factors: layer_ff,
                            x_stride: 0,
                            neox: false,
                            backward: false,
                        });
                        // llama4 rope layer: weightless per-head L2-norm on the roped Q.
                        if let Some(ones) = l2norm {
                            g.push(Op::QkNorm {
                                x: q16,
                                weight: Some(ones),
                                dst: q16,
                                rows: batch as u32,
                                n_head: nh as u32,
                                head_dim: hd as u32,
                                eps,
                                x_stride: 0,
                            });
                        }
                        q16
                    }
                };
                if tap_now {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::QPost,
                        q_attn,
                        batch,
                        nh * hd,
                    );
                }
                #[cfg(feature = "mutations")]
                let (attn_pos, kv_len) = crate::mutation::attention_span(c, start_pos, batch);
                #[cfg(not(feature = "mutations"))]
                let (attn_pos, kv_len) = (start_pos as u32, (start_pos + batch) as u32);
                g.push(Op::Attention {
                    q: q_attn,
                    k_cache: k_cache[kv_src],
                    v_cache: v_cache[kv_src],
                    dst: attn,
                    rows: batch as u32,
                    kv_len,
                    n_head: nh as u32,
                    n_kv: nkv as u32,
                    head_dim: hd as u32,
                    scale,
                    mask,
                    pos: attn_pos,
                    sinks: None,
                    key_bias: None,
                    comp: None,
                });
                // LFM3: one sigmoid gate per head, projected from the attention input and applied
                // to that head's output before the o-projection.
                if let Some(hg) = aw.head_gate {
                    let (_, _, gate) =
                        lfm_scratch.expect("an LFM3 attention layer declares its scratch");
                    g.push(Op::Linear {
                        x: hn,
                        weight: hg,
                        dst: gate,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: nh as u32,
                        w_off: 0,
                    });
                    g.push(Op::HeadGate {
                        x: attn,
                        gate,
                        dst: attn,
                        rows: batch as u32,
                        n_head: nh as u32,
                        head_dim: hd as u32,
                    });
                }
                // qwen35: per-head SIGMOID output gate applied to the attention output BEFORE the
                // o-projection (`gate_a` was split out of the interleaved `attn_q` projection above).
                if c.attn_out_gate {
                    g.push(Op::GatedAct {
                        gate: qg, // read gate directly from interleaved q+g buffer
                        up: attn,
                        dst: attn,
                        rows: batch as u32,
                        nff: qrow as u32,
                        act: Activation::Sigmoid,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: (nh * 2 * hd) as u32, // per-row stride in qg
                        gate_block_width: (2 * hd) as u32, // query+gate block per head
                        swiglu_clamp: None,
                    });
                }
                // bitnet SubLN: RMSNorm the concatenated-heads attention output (`attn`, width
                // `qrow` = n_head*head_dim = n_embd) BEFORE the o-projection — matches llama.cpp's
                // `build_bitnet` (`attn_sub_norm` applied to `cur` right before `build_lora_mm(wo)`).
                if let Some(asn) = lw.attn_sub_norm {
                    g.push(Op::RmsNorm {
                        x: attn,
                        weight: asn,
                        dst: attn,
                        rows: batch as u32,
                        dim: qrow as u32,
                        eps,
                    });
                }
                if tap_now {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::AttnOut,
                        attn,
                        batch,
                        qrow,
                    );
                }
                let out_x = match &hadamard {
                    Some(h) if hfold(Site::MixerOut) => h.forward(&mut g, attn, batch, qrow),
                    _ => attn,
                };
                lin(&mut g, out_x, aw.wo, sub, batch, qrow, ne);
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
                if tap_new {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::PostAttnNorm,
                        sub,
                        batch,
                        ne,
                    );
                }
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
                if tap_now {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::AttnResid,
                        hidden,
                        batch,
                        ne,
                    );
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
                if tap_new {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::FfnNormOut,
                        hn,
                        batch,
                        ne,
                    );
                }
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
                    if tap_new {
                        push_diag_tap(
                            &mut g,
                            &mut diag_taps,
                            l,
                            DiagTapKind::GeluMul,
                            actbuf,
                            batch,
                            nff_l,
                        );
                    }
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
                    if tap_new {
                        push_diag_tap(
                            &mut g,
                            &mut diag_taps,
                            l,
                            DiagTapKind::GeluMul,
                            actbuf,
                            batch,
                            nff_l,
                        );
                    }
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
            if tap_new {
                push_diag_tap(
                    &mut g,
                    &mut diag_taps,
                    l,
                    DiagTapKind::DownOut,
                    sub,
                    batch,
                    ne,
                );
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
                if tap_new {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::PostFfnNorm,
                        sub,
                        batch,
                        ne,
                    );
                }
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
                if tap_now {
                    push_diag_tap(
                        &mut g,
                        &mut diag_taps,
                        l,
                        DiagTapKind::FfnResid,
                        hidden,
                        batch,
                        ne,
                    );
                }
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
        let (h_out, tok_id, u_in) = if let Some(logits) = logits {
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
            (h_out, tok_id, u_in)
        } else {
            (None, None, None)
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
                taps: diag_taps,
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
        // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section below
        // defines its own copy for the ordinary decode loop, unreached by this early return). On
        // the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm run IN-GRAPH
        // instead (see `build`'s SC subgraph); on CPU it's completed below exactly as Phase A.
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

    // ── drive ───────────────────────────────────────────────────────────────────────
    // The per-call decode IO buffers. These are `be.alloc`s, and on Vulkan an `alloc` zero-fills
    // through a one-shot command buffer — i.e. it RECORDS, so it needs the baton exactly like a
    // step does (see `StepGate`: the command pool is externally synchronised, and the backend hands
    // its handle out from under the mutex). Scoped so the baton is released before the prefill loop
    // below, which takes its own per-chunk turn.
    let (tok_id_buf, dec_ids_buf, u_buf) = {
        let _gp = req.and_then(|r| r.gate_pass());
        let tok_id_buf = be
            .alloc(4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU embed gather: the decode loop's 4-byte token-id input (replaces the n_embd*4 host
        // embed + hidden upload when `gpu_embed`).
        let dec_ids_buf = be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU stochastic sampling: the host-drawn uniform(s) for `Op::Sample`'s `u` Input — a 64-slot
        // ring (mirrors the chained id-log ring), indexed by `pos & 63` in BOTH the per-token and
        // chained paths so a record-once recording can be replayed either way (see adapter.rs
        // `Recorder::sample_topk_chain`). Sized 64*4 unconditionally: the same buffer is bound whether
        // or not this decode ever actually chains.
        let u_buf = be
            .alloc(64 * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        (tok_id_buf, dec_ids_buf, u_buf)
    };
    // Host-side mirror of `u_buf`'s 64 slots. `Backend::upload` has no partial-buffer/offset
    // form, so setting one slot re-uploads the whole 256 bytes from this mirror — negligible cost.
    // Positions monotonically increase and are consumed before their slot wraps (mod 64), so no
    // read ever observes a stale draw from 64 tokens ago within the active window.
    let mut u_ring_host = [0f32; 64];
    // Chained decode: when the graph both GATHERS from an id input and SAMPLES an id output,
    // bind them to the SAME buffer — within one iteration the gather reads before the sampler
    // writes, and across chained iterations the sampler's id feeds the next gather directly
    // on-device. Per-token mode is unaffected (the host re-uploads the fed id every step and
    // reads the sampled one back from the same slot).
    let id_out: &dyn Buffer = if gpu_embed {
        dec_ids_buf.as_ref()
    } else {
        tok_id_buf.as_ref()
    };
    // A decode step's two possible per-step inputs, which are INDEPENDENT rather than either/or.
    // The token-id Input exists whenever `build` declared it — for the on-device embed gather, and
    // (deepseek4) for a hash-routed layer's `ffn_gate_tid2eid` selection gather, which needs the
    // ids even when the embedding stayed on the host because `token_embd`'s dtype has no gather
    // kernel. `hidden` is an Input exactly when the embedding did NOT come from the device gather.
    // Both binds live here so the record-once and per-token paths cannot drift apart.
    fn bind_step_input<'b>(
        b: &mut Bindings<'b>,
        h: &DecodeHandles,
        gpu_embed: bool,
        ids_buf: &'b dyn Buffer,
        hidden_buf: &'b dyn Buffer,
    ) {
        if let Some(ids) = h.tok_ids {
            b.bind(ids, ids_buf);
        }
        if !gpu_embed {
            b.bind(h.hidden, hidden_buf);
        }
    }
    let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
    let mut out = Vec::new();
    let mut cur = prompt.to_vec();
    let mut logits = vec![0f32; c.vocab];
    // INFR_PROF_STAGES=1: report prompt-ingest + decode tok/s to stderr (CPU perf iteration).
    let prof = ec.prof.stages;
    let mut prompt_t = std::time::Duration::ZERO;
    let mut decode_t = std::time::Duration::ZERO;
    let mut decode_n = 0usize;
    // Of `decode_n`, the tokens that came back from chained submits (`GenStats::n_chained`).
    let mut chained_n = 0usize;
    // The smallest chain the backend allowed at the clamp (`GenStats::decode_chain_allowed`).
    let mut chain_allowed: Option<usize> = None;
    // Set where the decode loop ends because the model finished (EOS, or a constrained span
    // completing) rather than on the budget or an abort — see `GenStats::natural_stop`.
    let mut natural_stop = false;
    // Set by a constrained step that found the grammar stuck — see `GenStats::grammar_stuck`.
    let mut grammar_stuck = false;
    // `prof.stages` (INFR_PROF_STAGES): split decode per-token wall time into host setup (build
    // graph + compile + bind) vs execute (record + submit + GPU + wait) to guide the
    // record-once-replay decision. Hoisted here, ABOVE the loop — the old read was a `getenv` on
    // EVERY decode step (R6).
    let prof_dec = ec.prof.stages;
    let mut dec_setup = std::time::Duration::ZERO;
    let mut dec_exec = std::time::Duration::ZERO;

    // ── batched prefill (dense + adapter-covered MoE; non-E2B models only) ────────────────────
    // Process all-but-the-last prompt tokens in a single graph execution: each Op::Linear runs
    // m=(N-1) activations against every weight row in parallel (O(out_f) rayon tasks, N-1 dots
    // each), reading each weight row ONCE and reusing it across all tokens. This fills the KV
    // cache for positions 0..N-2. The last prompt token is left for the normal decode loop so
    // that the "decode" stats (tok/s) remain meaningful and the first generated token is sampled
    // in the canonical way.
    //
    // Guard: E2B/gemma4 requires a per-(token,layer) host-side input vector that is computed in
    // the per-step loop, so it falls through to the original token-by-token loop below unchanged.
    // Batched MoE prefill needs the adapter's GPU-routed expert path: gate/up AND down each
    // independently in `infr_core::tensor::MOE_MMQ_DTYPES` (split gate/up, what
    // qwen3moe/qwen35moe/llama4 ship, or fused gate_up, diffusion-gemma's/gemma-4-MoE's
    // `ffn_gate_up_exps`) — Q5_0 is what the shipped diffusiongemma-26B-A4B-it-GGUF's down banks
    // use; Q5_1 is what the shipped gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers);
    // unsloth-dynamic Qwen3.6-MoE (UD) quants mix Q5_K/Q6_K/IQ4_XS into gate/up/down banks across
    // layers; Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K); IQ2_S/IQ3_S is
    // the UD-IQ3_S file's expert pair (grid-codebook mmq via shared-LUT staging). The remaining
    // codebook quants (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS/TQ*) have no dp4a-mmq kernel (no shipped MoE
    // GGUF uses them for expert banks — see MOE_MMQ_DTYPES's EXCLUSIONS) and keep the per-token
    // loop.
    // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this closure and the Vulkan adapter's batched
    // `Op::MoeFfn` gate (its `mmq_ok`) both derive from — a mismatch either silently falls back to
    // per-token prefill or compiles a graph the adapter rejects; `moe_mmq_drift_test` (in
    // infr-vulkan, since only that crate links both dtype sets at test time) guards it. NOTE:
    // accepting Q2_K/Q3_K here also flips paged models (Scout: 37GB Q2_K/Q3_K experts on a 24GB
    // card) onto the batched-chunk `Op::MoeFfn` construction — the Vulkan adapter's paged-buffer
    // interception (`execute_static`, ahead of `lower_op`'s batched/small-m split) routes every
    // paged MoeFfn through `execute_paged_moe`, whose own batched arm runs the same
    // bucket-scatter → dp4a mmq expert-GEMM pipeline against the pager arena
    // (`matmul_mmq_experts_paged`): one residency readback per layer per ubatch chunk instead of
    // one per token, with the mmq GEMM's cross-token expert-bank reuse. (Routing the batched
    // chunk through the paged id-GEMV instead was measured SLOWER than per-token — 14.7 vs
    // 27.6 t/s pp512 — the giant uncoalesced multi-row GEMV loses more to cache-hostile weight
    // re-reads than it saves in readbacks.)
    // `moe_batched_ok` (this `MOE_MMQ_DTYPES` eligibility scan) is a session-stable derivation —
    // computed once in `session_stable` and read here off `stable`.
    // DeepSeek V4 takes its own gate (`dsv4_emit::batched_prefill_ok`).
    let batched_prefill_ok = if c.deepseek4 {
        super::dsv4_emit::batched_prefill_ok(be.name())
    } else {
        c.moe.is_none() || moe_batched_ok
    };
    let decode_start = if prompt.len() - start > 2 && batched_prefill_ok {
        be.op_phase(infr_core::precision::Phase::Prefill);
        // Batch-prefill the un-cached suffix, all but the last prompt token (positions
        // start..plen-1; rows 0..start are reused from the session cache) — in UBATCH CHUNKS.
        // One giant graph would scale the internal activation/attention scratch with the whole
        // prompt (an 8B p8000 prefill built a multi-second single submission whose tail work
        // tripped the amdgpu ring watchdog → device lost) and bakes a multi-second unpreemptible
        // submit; fixed-size chunks bound both, exactly like the bespoke path's ubatches.
        // Shared reader (`crate::seam::ubatch_rows`): the SWA ring sizing must cover exactly
        // this chunk height — see `kv_rows_at`' correctness bound.
        // Prefill vs in-flight decodes (`infr serve --parallel N`): the chunk is the unit of GPU
        // ownership, so a chunk is exactly how long a newly-admitted request's prefill can stall
        // everyone else's decode. The default ubatch (INFR_UBATCH, 1024 rows) is ~100ms+ of
        // unpreemptible GPU on a 14B — enough to visibly hitch 3 other streams. Under a gate we
        // therefore cap the chunk (INFR_UBATCH_PARALLEL, default 256 rows), yield the baton between
        // chunks, and let the round-robin interleave prefill chunks with the other sequences' decode
        // steps. This is llama.cpp's "chunked prefill interleaved with decode" without the shared
        // batch: same starvation bound, no batching win. A sole request (`req` None, or `-np 1`)
        // keeps the full 1024-row chunk — prefill throughput is UNCHANGED there.
        let ubatch: usize = if req.is_some_and(crate::sampling::RequestCtx::shares_gpu) {
            crate::seam::ubatch_rows(ec).min(crate::seam::ubatch_rows_parallel(ec))
        } else {
            crate::seam::ubatch_rows(ec)
        };
        // A sliding-window layer's ring holds `window + ring_ubatch` rows (`kv_rows_at`), so a
        // chunk taller than the height the session was sized with would overwrite rows its own
        // earlier rows still attend. `ubatch_rows` answers for the placement scope current NOW,
        // which need not be the one the slot was made in.
        let ubatch = if kv_ring && (0..c.n_layer).any(|l| c.is_swa_layer(l)) {
            ubatch.min(ring_ubatch)
        } else {
            ubatch
        };
        let pf_end = prompt.len() - 1;
        // ── prefill work list: (layer span, chunk), in EXECUTION order ───────────────────────
        // Chunk-major is one whole-model span per chunk, so every chunk drags the entire weight
        // set past the pager again — free when the weights are resident, and the whole prefill
        // bill when they stream. Layer-major inverts the nesting: every chunk passes through
        // layer L before any chunk reaches L+1, so the model is swept ONCE per prompt at the same
        // chunk-sized dispatches (a taller chunk reaches the same I/O and bakes a submit long
        // enough to trip the GPU watchdog — see the chunk comment above). See
        // `crate::seam::layer_major_prefill` for the gate and the measurement behind it, and
        // `crate::seam::layer_major_this_prompt` for why one chunk, or a cache that holds every
        // block, keeps chunk-major.
        //
        // Correctness is the same causal argument either way: a chunk's attention reads its own
        // layer's KV rows for positions below its own, and chunks run in ASCENDING order inside
        // each layer, so every earlier position is already written when a chunk reaches it. The
        // SWA ring is untouched by the reorder — its bound is per layer and per dispatch
        // ("window + one chunk", see `kv_rows_at`), and each layer's ring still sees exactly the same
        // ascending sequence of writes it saw chunk-major.
        let chunks: Vec<(usize, usize)> = {
            let mut v = Vec::new();
            let mut cs = start;
            while cs < pf_end {
                // DeepSeek V4 shortens its chunks as the context grows, to bound the CSA layers'
                // `rows × blocks` buffers (`dsv4_emit::prefill_chunk_rows`).
                let rows = if c.deepseek4 {
                    super::dsv4_emit::prefill_chunk_rows(c, cs, ubatch)
                } else {
                    ubatch
                };
                let ce = (cs + rows).min(pf_end);
                v.push((cs, ce));
                cs = ce;
            }
            v
        };
        // The weights stream either through a device pager (`dense_paged`) or, on the CPU, through
        // a host arena that cannot hold them (`host_streams`, asked about this model's own
        // weights). Layer-major over the host arena is DeepSeek V4's alone, for a sole request,
        // at the chunk heights where it was measured to pay (`crate::seam::host_layer_major`).
        let first_rows = chunks.first().map_or(0, |&(s, e)| e - s);
        let shared = req.is_some_and(crate::sampling::RequestCtx::shares_gpu);
        let host_stream = crate::seam::host_layer_major(c, first_rows, shared)
            && be.host_streams(&mut wbufs.iter().map(|b| b.as_ref()));
        let layer_major = crate::seam::layer_major_this_prompt(
            ec,
            crate::seam::layer_major_prefill(ec, &caps, be.dense_paged() || host_stream, !e2b),
            chunks.len(),
            // A streaming host arena cannot hold every block by `host_streams`' own definition.
            !host_stream && be.dense_holds_every_block(),
        );
        let spans: Vec<std::ops::Range<usize>> = if layer_major {
            (0..c.n_layer).map(|l| l..l + 1).collect()
        } else {
            std::iter::once(0..c.n_layer).collect()
        };
        // Layer-major holds every chunk's residual stream between layers, so a prompt longer than
        // the rows `crate::seam::layer_major_segment_rows` allows runs as consecutive SEGMENTS of
        // whole chunks, each layer-major in itself: each segment sweeps the weights once.
        // Chunk-major is one segment, whose order is the plain chunk order.
        let segments: Vec<std::ops::Range<usize>> = if layer_major {
            crate::seam::layer_major_segments(&chunks, crate::seam::layer_major_segment_rows(ec, c))
        } else {
            std::iter::once(0..chunks.len()).collect()
        };
        // A chunk's uploaded inputs and its residual stream, materialized on first use and
        // dropped after the chunk's LAST span. Chunk-major (one span) therefore holds exactly one
        // chunk's buffers at a time, as it always did; layer-major holds every chunk's of the
        // segment, which is the activation cost `crate::seam::layer_major_act_bytes` prices.
        struct PfChunk {
            m: usize,
            /// Token ids (gpu_embed) or the host-embedded f32 rows.
            input: Box<dyn Buffer>,
            /// The token ids when `input` holds the f32 rows and the graph still reads ids: a
            /// DeepSeek V4 hash-routed layer selects its experts by token id (`hash_ids`).
            ids: Option<Box<dyn Buffer>>,
            /// The residual stream, when `input` holds ids and cannot serve as one.
            resid: Option<Box<dyn Buffer>>,
            pos: Box<dyn Buffer>,
            /// gemma4-E2B per-layer token rows.
            ipl: Option<Box<dyn Buffer>>,
            /// DeepSeek V4 split into layer spans: the `[m, hc_mult * n_embd]` widened residual
            /// stream the spans hand each other (`DecodeHandles::hc_resid`).
            wide: Option<Box<dyn Buffer>>,
        }
        let mut live: Vec<Option<PfChunk>> = (0..chunks.len()).map(|_| None).collect();
        for seg in &segments {
            for (si, span) in spans.iter().enumerate() {
                for ci in seg.clone() {
                    let (cstart, cend) = chunks[ci];
                    // Shutdown (SIGINT/SIGTERM) or a per-request abort: do not START another chunk.
                    // The chunk that was already in flight is not cut off — the backend drains it and
                    // returns `Error::Aborted` from `be.execute` below, which lands here as the same
                    // bail. Nothing useful was produced (a half-filled KV cache is not a generation),
                    // so this is an error and not a partial success; the CLI turns the latched signal
                    // into the conventional 130/143 exit status regardless of what this call returns.
                    if crate::sampling::abort_requested(req) {
                        if infr_core::shutdown::shutdown_requested() {
                            anyhow::bail!("aborted: shutdown requested");
                        }
                        anyhow::bail!("aborted: request cancelled during prompt prefill");
                    }
                    // One dispatch = one turn on the GPU. Dropped at the end of the iteration, handing
                    // the baton to whichever sequence has been waiting longest.
                    let _gp = req.and_then(|r| r.gate_pass());
                    let pf_m = cend - cstart;
                    if live[ci].is_none() {
                        // GPU embed gather: upload the chunk's token IDS (4*pf_m bytes) — the graph's
                        // Op::EmbedGather dequantizes the rows on-device. Host-embed fallback keeps
                        // the old f32 rows upload (4*n_embd*pf_m bytes).
                        let upload_ids = || -> AResult<Box<dyn Buffer>> {
                            let ids: Vec<i32> =
                                prompt[cstart..cend].iter().map(|&t| t as i32).collect();
                            let b = be
                                .alloc(pf_m * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&ids))
                                .map_err(|e| anyhow!("{e}"))?;
                            Ok(b)
                        };
                        let ids = if hash_ids && !gpu_embed {
                            Some(upload_ids()?)
                        } else {
                            None
                        };
                        let input = if gpu_embed {
                            upload_ids()?
                        } else {
                            let mut pf_hidden: Vec<f32> = Vec::with_capacity(pf_m * ne);
                            let token_embd = token_embd.get()?; // host embed gather → materialize
                            for &tok in &prompt[cstart..cend] {
                                let base = tok as usize * ne;
                                pf_hidden.extend(
                                    token_embd[base..base + ne].iter().map(|&x| x * embed_scale),
                                );
                            }
                            let b = be
                                .alloc(pf_m * ne * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&pf_hidden))
                                .map_err(|e| anyhow!("{e}"))?;
                            b
                        };
                        // The residual stream. A layer-span build carries `hidden` in a CALLER-owned
                        // buffer rather than graph scratch, so the chunk owns one: on the host-embed
                        // path the uploaded rows already ARE the layer stack's input and `input`
                        // serves, while the gpu_embed path uploads ids there and the in-graph gather
                        // needs somewhere to write. Sized EXACTLY like the `[batch, n_embd]` handle it
                        // binds — the interpreters' write-back is a length-checked `copy_from_slice`
                        // against the declared numel, and the host-embed path has always bound this
                        // shape, so nothing writes past it.
                        let resid = if gpu_embed {
                            Some(
                                be.alloc(pf_m * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        // Absolute positions [cstart, ..., cend-1].
                        let pf_positions: Vec<i32> = (cstart as i32..cend as i32).collect();
                        let pos = be
                            .alloc(pf_m * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?;
                        be.upload(pos.as_ref(), bytemuck::cast_slice(&pf_positions))
                            .map_err(|e| anyhow!("{e}"))?;
                        // gemma4 E2B: the chunk's per-layer TOKEN embedding rows (gather+dequant only
                        // — the model_proj GEMV/RMSNorm/combine run as GPU graph ops in the `build`
                        // prologue).
                        let ipl = if let (Some(ple), false) = (ple, gpu_ple) {
                            let rows = e2b_ipl_rows(g, ple, &prompt[cstart..cend])?;
                            let b = be
                                .alloc(rows.len() * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(b.as_ref(), bytemuck::cast_slice(&rows))
                                .map_err(|e| anyhow!("{e}"))?;
                            Some(b)
                        } else {
                            None
                        };
                        // Every span of a split V4 stack reads and advances it; the first fills it.
                        let wide = if c.deepseek4 && layer_major {
                            Some(
                                be.alloc(pf_m * c.hc_mult * ne * 4, BufferUsage::Activations)
                                    .map_err(|e| anyhow!("{e}"))?,
                            )
                        } else {
                            None
                        };
                        live[ci] = Some(PfChunk {
                            m: pf_m,
                            input,
                            ids,
                            resid,
                            pos,
                            ipl,
                            wide,
                        });
                    }
                    let ch = live[ci]
                        .as_ref()
                        .expect("the chunk's buffers were just materialized");
                    let pf_t0 = std::time::Instant::now();
                    // HEADLESS build (`logits_rows == 0`, task #27): nothing ever consumes a prefill
                    // chunk's logits — the decode loop below feeds the LAST prompt token itself and
                    // samples from its own fresh logits — so the LM-head tail (whole-chunk
                    // output_norm, last-row Copy, vocab-wide Linear, Softcap) is skipped per chunk. On
                    // a 262k-vocab model that drops a vocab×n_embd GEMV + a [chunk, n_embd] RmsNorm
                    // per chunk.
                    // MTP h-tap gap (docs/models/mtp.md, "Not built"): the chunked BATCHED-PREFILL path
                    // never taps `h`. The MTP catch-up driver needs `h` for EVERY prefill row; wiring
                    // that requires this path to carry `logits_rows == pf_m` on demand. The MTP
                    // loop primes through one batched VERIFY instead, which does tap `h`.
                    // The teacher-forced harness's head (see `prefill_logits`), on the span that
                    // ends the stack: a partial span has no finished residual to run it on.
                    let head_rows = match &prefill_logits {
                        Some(tap) if span.end == c.n_layer => tap.rows.head_rows(cstart, ch.m),
                        _ => 0,
                    };
                    if let Some(tap) = prefill_logits
                        .as_deref_mut()
                        .filter(|_| span.end == c.n_layer)
                    {
                        tap.chunk_starts.push(cstart);
                    }
                    DIAG_TAPS_NOW.with(|t| t.set(DIAG_TAPS.with(|d| d.get())));
                    let (mut pf_g, pf_h) = build(
                        ch.m,
                        cstart,
                        head_rows,
                        false,
                        None,
                        false,
                        false,
                        false,
                        false,
                        // The token-id input + in-graph gather belong to the span that STARTS the
                        // stack; a later span reads the residual stream that one left behind.
                        gpu_embed && span.start == 0,
                        false, // mtp_verify: ordinary chunked prefill, not MTP verify
                        Some(span.clone()),
                    );
                    DIAG_TAPS_NOW.with(|t| t.set(false));
                    // Layer-major: the next chunk of this segment reads this span's weights again, and
                    // after the segment's last chunk nothing in this prefill does. A weight cache keeps
                    // them for the one and lets them go first after the other (`WeightReuse`).
                    pf_g.weight_reuse = match (layer_major, ci + 1 == seg.end) {
                        (false, _) => infr_core::graph::WeightReuse::Sweep,
                        (true, false) => infr_core::graph::WeightReuse::Again,
                        (true, true) => infr_core::graph::WeightReuse::Done,
                    };
                    let t_build = pf_t0.elapsed();
                    let pf_plan = be.compile(&pf_g).map_err(|e| anyhow!("{e}"))?;
                    let t_compile = pf_t0.elapsed();
                    let step_bufs = upload_step_i32(be, &pf_h)?;
                    let pf_route = match (route.as_deref(), &c.moe) {
                        (Some(tap), Some(mc)) if !pf_h.route.is_empty() => {
                            let layers = pf_h.route.iter().map(|r| r.layer).collect();
                            let bufs = RouteBufs::alloc(be, layers, ch.m, mc, tap)?;
                            bufs.upload(be, tap, cstart)?;
                            Some(bufs)
                        }
                        _ => None,
                    };
                    let mut pf_b = Bindings::new();
                    if let Some(bufs) = &pf_route {
                        bufs.bind(&mut pf_b, &pf_h.route);
                    }
                    if let Some(ids) = pf_h.tok_ids {
                        pf_b.bind(ids, ch.ids.as_deref().unwrap_or(ch.input.as_ref()));
                    }
                    pf_b.bind(
                        pf_h.hidden,
                        ch.resid.as_deref().unwrap_or(ch.input.as_ref()),
                    );
                    pf_b.bind(pf_h.positions, ch.pos.as_ref());
                    if let (Some(pid), Some(ib)) = (pf_h.pl_tok_in, &ch.ipl) {
                        pf_b.bind(pid, ib.as_ref());
                    }
                    if let Some(hr) = pf_h.hc_resid {
                        let wide = ch
                            .wide
                            .as_deref()
                            .expect("a split V4 stack's chunk owns its wide residual");
                        pf_b.bind(hr, wide);
                    }
                    // gemma4's proportional-RoPE divisors + the K/V caches + the weights
                    // (`bind_layer_io`): without the `rope_freqs` bind the batched graph has a live
                    // unbound Input and panics.
                    bind_layer_io(
                        &mut pf_b,
                        &pf_h,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        &kbufs[..],
                        &vbufs[..],
                        &cbufs[..],
                        &step_bufs[..],
                        &wbufs[..],
                    );
                    debug_assert_eq!(
                        pf_h.logits.is_some(),
                        head_rows > 0,
                        "a prefill build has logits exactly when the harness asked for them"
                    );
                    // Written directly: a chunk's head rows times the vocabulary is unpriced and can
                    // be large. Bounded device-side staging is in the backlog.
                    let pf_logits = match pf_h.logits {
                        Some(lg) => Some((
                            lg,
                            super::logits::HostLogits::direct(be, head_rows * c.vocab * 4)?,
                        )),
                        None => None,
                    };
                    if let Some((lg, out)) = &pf_logits {
                        pf_b.bind(*lg, out.target());
                    }
                    let tap_bufs = pf_h
                        .taps
                        .iter()
                        .map(|t| {
                            // Vulkan keeps an f16 Output at half width; the CPU holds every Output
                            // as f32.
                            be.alloc(
                                ch.m * t.width * tap_elem_bytes(be, t.dtype),
                                BufferUsage::Readback,
                            )
                            .map_err(|e| anyhow!("{e}"))
                        })
                        .collect::<AResult<Vec<_>>>()?;
                    for (t, buf) in pf_h.taps.iter().zip(&tap_bufs) {
                        pf_b.bind(t.id, buf.as_ref());
                    }
                    *written_end = (*written_end).max(cstart + ch.m);
                    be.execute(pf_plan.as_ref(), &pf_b)
                        .map_err(|e| anyhow!("{e}"))?;
                    for (t, buf) in pf_h.taps.iter().zip(&tap_bufs) {
                        let mut rows = vec![0f32; ch.m * t.width];
                        if tap_elem_bytes(be, t.dtype) == 2 {
                            let mut half_rows = vec![0u16; rows.len()];
                            be.download(buf.as_ref(), bytemuck::cast_slice_mut(&mut half_rows))
                                .map_err(|e| anyhow!("{e}"))?;
                            for (r, h) in rows.iter_mut().zip(&half_rows) {
                                *r = half::f16::from_bits(*h).to_f32();
                            }
                        } else {
                            be.download(buf.as_ref(), bytemuck::cast_slice_mut(&mut rows))
                                .map_err(|e| anyhow!("{e}"))?;
                        }
                        DIAG_TAP_RESULT.with(|r| {
                            let mut r = r.borrow_mut();
                            match r
                                .iter_mut()
                                .find(|d| (d.layer, d.kind) == (t.layer, t.kind))
                            {
                                Some(d) => d.rows.extend_from_slice(&rows),
                                None => r.push(DiagTap {
                                    layer: t.layer,
                                    kind: t.kind,
                                    width: t.width,
                                    rows,
                                }),
                            }
                        });
                    }
                    if let (Some(bufs), Some(tap)) = (&pf_route, route.as_deref_mut()) {
                        bufs.download(be, tap, cstart)?;
                    }
                    if let (Some(tap), Some((_, out))) = (prefill_logits.as_deref_mut(), &pf_logits)
                    {
                        let at = tap.logits.len();
                        tap.logits.resize(at + head_rows * c.vocab, 0.0);
                        out.read(be, &mut tap.logits[at..])?;
                        tap.positions
                            .extend(cstart + ch.m - head_rows..cstart + ch.m);
                    }
                    // INFR_PROF_STAGES: split the per-dispatch prefill wall time into host graph
                    // build, plan compile, and execute (record + submit + GPU) — where a small-batch
                    // chunk's fixed cost lives decides whether to attack recording or kernels. `l` is
                    // the layer span, the whole model unless this is a layer-major prefill.
                    if ec.prof.stages {
                        tracing::info!(
                            "[pf prof] m={} l={}..{} build={:.1}ms compile={:.1}ms execute={:.1}ms",
                            ch.m,
                            span.start,
                            span.end,
                            t_build.as_secs_f64() * 1e3,
                            (t_compile - t_build).as_secs_f64() * 1e3,
                            (pf_t0.elapsed() - t_compile).as_secs_f64() * 1e3,
                        );
                    }
                    prompt_t += pf_t0.elapsed();
                    // Last span for this chunk: its uploads and its residual stream are dead.
                    if si + 1 == spans.len() {
                        live[ci] = None;
                    }
                }
            }
        }

        // KV rows are now filled through position plen-2; the last prompt token is handled by
        // the decode loop below (writes its KV, produces the logits the first sample uses).
        pf_end
    } else {
        start // fall through to per-token loop for MoE / E2B / short suffixes
    };

    // Record-once decode: on a backend that replays (the Vulkan and Metal seams), build, compile
    // and bind ONE decode plan here and reuse it across the whole decode loop. The backend records
    // the graph once and replays it per token, reading `pos` from the bound positions buffer (and,
    // on Vulkan, a params SSBO), so the baked pos=0 is irrelevant and the per-token host cost
    // drops to the emb/pos (+ E2B ipl) uploads. Backends without `decode_replay` (the CPU
    // interpreter, which reads the baked `pos`) and every model whose plan will not replay keep
    // rebuilding and recompiling per token below.
    //
    // Correctness does NOT rest on the gate below. The plan bakes pos=0/kv_len=1, which is right
    // only when the backend replays it, so after compiling it the runner asks the backend
    // (`Backend::decode_replay_ready`) and drops it for the per-token path on a "no"; the graph
    // also carries `Graph::replay_only`, so a backend that is asked to run it without replaying
    // returns an error instead of decoding every token at row 0. The gate's terms below copy
    // Vulkan's refusals (`decode_eligible` and its pagers) only to skip building a replay plan
    // that would be refused, and its scratch with it: a missing term costs that build, nothing
    // more. They are not Metal's rules (Metal answers for itself, and also accepts plans its
    // static walk decodes with live positions). INFR_SEAM_NO_REPLAY=1 forces the per-token path (INFR_PROF_OPS
    // per-op GPU timestamps work there; the replay path can't report them).
    let mirror_admits = !be.moe_paged()
        // A dense streaming cache replays only while it holds every block: one that evicts
        // re-stages blocks into recycled slots every token, which a recording cannot follow.
        && (!be.dense_paged() || be.dense_holds_every_block())
        && !ec.kernels.vulkan.no_replay
        // DiffusionGemma graphs opt out of the replay tape entirely (`Graph::no_decode_replay`,
        // set in `build` above).
        && !c.diffusion_gemma
        // DeepSeek2 MLA: `Op::Mla` has no record-once dyn twin. Before the backend was asked,
        // missing this term ran the pos-0 tape statically: every token wrote its K to row 0 and
        // attention saw a one-row cache.
        && !c.deepseek2
        // DeepSeek V4: `Op::Attention { sinks }`, `Op::HyperConnectMix`/`Pre`/`Post`,
        // `Op::Rope { backward }` and `Op::QkNorm { weight: None }` have no dyn twin. The same
        // trap as deepseek2 once hid behind a `sliding_window = 1` test model, where attending
        // only your own row IS the right answer.
        && !c.deepseek4
        // A standalone f16 `WriteKv` has no dyn kernel: Vulkan replays an f16 K write only as
        // the rope→WriteKv pair its peephole fuses into the cache. Two K writes here are not that
        // pair: llama4's rope layers L2-norm the roped K before it is written —
        && !c.llama4
        // — and a NoPE layer (llama4's or smollm3's, `Config::is_nope_layer`) writes the raw K
        // through an `Op::Copy` cast with no rope at all.
        && c.no_rope_step == 0
        // Quantized/dense-alt KV caches ride a dequant→f16 prepass with a standalone WriteKv that
        // has no dyn kernel — EXCEPT coupled Q8_0 (K==V==Q8), which replays natively
        // (store_q8_dyn write + the planar-Q8 dyn attention read). A DECOUPLED Q8 side does not
        // (the dyn q8 kernels dequant both sides).
        && ((k_fmt == DType::Q8_0 && v_fmt == DType::Q8_0)
            || (!kv_forces_static(k_fmt) && !kv_forces_static(v_fmt)))
        // Vulkan's replayable attention head widths.
        && (0..c.n_layer)
            .all(|l| c.layer_head_dim(l).is_multiple_of(4) && c.layer_head_dim(l) <= 512);
    let dyn_replay = caps.decode_replay
        && (mirror_admits || replay_mirror_bypassed())
        // Not a mirror of a backend refusal, so the test bypass above does not lift it.
        && replay_plan_covers_every_step(c)
        // MTP h-tap (issue #33): the replay tape binds a FIXED set of tensors once: an
        // h-tap request changes the graph shape (an extra Output + Copy) per-call based on
        // whether THIS position is the one being sampled, which the static replay tape can't
        // express. Force the ordinary per-token rebuild path below when a caller wants the tap —
        // slower, but this is a validation-only hook (see `h_out`'s doc), never a hot path.
        && h_out.is_none();
    // The routing tap's buffers for the per-token graphs (`RouteTap`), one row each: the
    // record-once plan and every per-token rebuild bind these, and each step uploads the
    // reference's selection into them and reads the router's own back.
    let dec_route = match (route.as_deref(), &c.moe) {
        (Some(tap), Some(mc)) => {
            let _gp = req.and_then(|r| r.gate_pass());
            Some(RouteBufs::alloc(
                be,
                super::routing::router_selected_layers(c),
                1,
                mc,
                tap,
            )?)
        }
        _ => None,
    };
    // Wrap the record-once plan in an RAII drop guard declared OUTSIDE every per-step `GatePass`
    // scope so teardown (`RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`) ALWAYS
    // acquires the `StepGate` baton — on normal exit, on `?`, and on panic unwind — without ever
    // re-entering the non-reentrant ticket lock (any inner `_gp` in the decode loop or mutations
    // block drops before `ro` does).
    let ro = GatedPlan::new(
        req,
        if dyn_replay {
            // Held across the build and compile like any step's turn. No tape is recorded here:
            // Vulkan records on the plan's first execute, and Metal's `compile` drops any tape it
            // holds and records on execute too.
            let _gp = req.and_then(|r| r.gate_pass());
            let (mut g, h) = build(
                1, 0, 1, false, None, false, false, gpu_argmax, gpu_sample, gpu_embed,
                false, // mtp_verify: ordinary per-token decode, not MTP verify
                None,  // span: the whole model in one graph
            );
            // Baked at position 0 and valid for no other unless replayed: the backend refuses to run
            // it any other way (see `Graph::replay_only`).
            g.replay_only = true;
            let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
            let mut b = Bindings::new();
            bind_step_input(
                &mut b,
                &h,
                gpu_embed,
                dec_ids_buf.as_ref(),
                hidden_buf.as_ref(),
            );
            b.bind(h.positions, pos_buf.as_ref());
            if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
                b.bind(pid, ib.as_ref());
            }
            if let Some(bufs) = &dec_route {
                bufs.bind(&mut b, &h.route);
            }
            bind_layer_io(
                &mut b,
                &h,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &cbufs[..],
                &[],
                &wbufs[..],
            );
            b.bind(
                h.logits.expect("decode build has logits"),
                host_logits.target(),
            );
            if let Some(tid) = h.tok_id {
                b.bind(tid, id_out);
            }
            if let Some(uin) = h.u_in {
                b.bind(uin, u_buf.as_ref());
            }
            // The backend's own answer, not the gate's guess: a plan it will not replay is dropped
            // here and every token takes the per-token path below, built at its true position. So is
            // a graph with per-step inputs (V4's compressor plan, which the mirror above already
            // excludes): a replay keeps one position's values for every step, and they are not bound
            // here at all.
            (h.step_i32.is_empty() && be.decode_replay_ready(plan.as_ref(), &b))
                .then_some((plan, b))
        } else {
            None
        },
    );

    // INFR_IGNORE_EOS=1 (benchmarks): decode the full requested count — a model that emits EOS
    // instantly on a dummy context (gemma at depth) otherwise "finishes" 64 tokens in one step
    // and the reported tok/s is fiction. llama-bench ignores EOS the same way.
    let ignore_eos = ec.sampling.ignore_eos;
    // Chained decode (Vulkan): run N decode iterations in ONE submission — the sampled id feeds
    // the next iteration's embed gather on-device (shared `id_out` slot), params self-advance,
    // and the N ids come back from the replay's id ring in one readback. Falls back to the
    // per-token path whenever any step needs host work (grammar, logits_out, temp sampling's
    // per-step uniform) or the backend declines. INFR_DECODE_CHAIN sets N (default 8, 0/1 off).
    let chain_n: usize = ec.spec.decode_chain;
    // gemma4-E2B can't chain: its per-layer token-embedding rows (`ipl_buf`) are host-gathered
    // per FED token — chained iterations 2..n would read the first token's stale rows. Lifting
    // this needs the per-layer table resident + gathered on-device (task #28 follow-up).
    // Temperature sampling chains too (`gpu_sample`): `Op::Sample`'s `u` ring lets the SAME
    // recording replay chained — see adapter.rs `Recorder::sample_topk_chain`. The gate reads
    // `kernels.vulkan.gpu_pos` (`INFR_NO_GPU_POS`) on every backend: without it a Vulkan recording
    // cannot advance its own positions and declines every chunk (`Backend::execute_chain`), so
    // not attempting one saves its uploads. Metal never reads the key, so turning it off there
    // gives up chains Metal could have run.
    let can_chain = gpu_embed
        && (gpu_argmax || gpu_sample)
        // A chain feeds each step's sampled id on the device, with no host step between them to
        // upload a selection or read one back.
        && route_ask.is_none()
        && ro.is_some()
        && chain_n >= 2
        && ipl_buf.is_none()
        // A chain feeds each step the id the device sampled; a decode feed replaces that id.
        && decode_feed.is_none()
        && ec.kernels.vulkan.gpu_pos;
    // A recurrent model (qwen35, LFM3): a chain runs every one of its steps on the device, so a turn
    // that stops partway leaves the recurrent state past what `cached` will record. Snapshot it
    // here, at the prefill boundary, where it has consumed exactly `decode_start` tokens, so the
    // next turn can resume from this point instead of re-prefilling from zero (the `resume` arm of
    // the `start` computation). One copy per generation, and only when a chain can run: the per-token path
    // never runs past its stop. Best effort: the context fit prices this second copy of the state
    // (`kv_bytes_estimate_fmt`), but the device can still refuse it (another process, a context
    // the caller pinned). That must not fail a request whose prefill is already paid for; without
    // the snapshot a turn after a mid-chain stop just re-prefills from zero. A refusal is
    // remembered so it is neither retried nor logged per turn.
    if c.has_recurrent_state()
        && !*delta_snapshot_refused
        && can_chain
        && decode_start > 0
        && max_new >= 2
        && be.max_decode_chain() >= 2
    {
        let _gp = req.and_then(|r| r.gate_pass());
        if let Err(e) = super::weights::snapshot_delta(
            be,
            c,
            &kbufs[..],
            &vbufs[..],
            mtp_delta_ckpt,
            decode_start,
        ) {
            super::weights::invalidate_delta(mtp_delta_ckpt);
            *delta_snapshot_refused = true;
            tracing::warn!(
                "[infr] no snapshot of the recurrent state at the prefill boundary ({e}); \
                 on this slot, a turn after a stop mid-chain re-prefills from zero"
            );
        }
    }
    // Every forward from here on feeds one position: the decode phase of the precision report, a
    // prompt this call did not batch-prefill included.
    be.op_phase(infr_core::precision::Phase::Decode);
    let end = prompt.len() + max_new;
    let mut pos = decode_start;
    // Highest absolute position whose KV row was actually WRITTEN by a kept token this call — the
    // single source of truth for the teardown's `cached` (see `resident_after_gen`). Seeded to the
    // last already-resident position: rows `0..decode_start` are live from the session-cache reuse
    // (`start`) plus the batched prefill (which fills through `plen-2`), so the highest is
    // `decode_start - 1` (`None` when nothing is resident yet). Bumped after every executed step.
    let mut last_written: Option<usize> = decode_start.checked_sub(1);
    while pos < end {
        // `max_new == 0` (prefill-only: bench pp, session cache warming) must still FEED the
        // prompt: models without a batched-prefill path (MoE with non-Q4_K expert banks, E2B
        // short suffixes) do their entire prefill in this loop — breaking before the prompt is
        // consumed skips their KV fill and reports a zero prompt time (bench pp printed 512e9
        // t/s for qwen35moe UD quants). Only break once every prompt position but the frontier
        // has been processed (the frontier token stays un-fed at max_new == 0, matching the
        // batched-prefill path's plen-1 contract).
        if out.len() >= max_new && pos + 1 >= prompt.len() {
            break;
        }
        // Shutdown (SIGINT/SIGTERM), polled at the TOP of the loop as well as at the existing
        // bottom-of-loop stop checks. The bottom checks only run on a step that SAMPLED, so the
        // per-token PROMPT-feed steps this loop also does (MoE / gemma-E2B / short suffixes, which
        // have no batched-prefill path) had no stop check at all — a Ctrl-C during one of those
        // prefills would have fed the whole prompt, one submit at a time, before anything noticed.
        // Whatever partial output was already streamed stands; the caller reports it.
        if crate::sampling::abort_requested(req) {
            break;
        }
        // ONE turn on the GPU per loop iteration — a single decode step, or one chained chunk of
        // `chain_n` steps (the `can_chain` branch below submits them as one recording). Dropped at
        // the end of the iteration (including on `continue`, `break`, and `?`), handing the baton
        // to the longest-waiting sequence. THIS is the token-granularity round-robin: no request
        // can be head-of-line blocked behind another's whole generation, only behind one step of it.
        // `req` None (run/bench/tests) constructs nothing.
        let _gp = req.and_then(|r| r.gate_pass());
        if can_chain && pos + 1 >= prompt.len() && pos + 1 == cur.len() && logits_out.is_none() {
            // Clamped by the backend's watchdog budget too: a chain is one submit of `n` decode
            // steps, and on a slow device that submit has to stay short (see
            // `Backend::max_decode_chain`). A backend may still decline the chain or return fewer
            // ids than asked (see `Backend::execute_chain`); the sampling stream advances only by
            // the steps that ran, so either leaves it where a per-token run would be.
            let allowed = be.max_decode_chain();
            chain_allowed = Some(chain_allowed.map_or(allowed, |a| a.min(allowed)));
            let n = chain_n.min(max_new - out.len()).min(64).min(allowed);
            if n >= 2 {
                let step_t0 = std::time::Instant::now();
                // Seed the shared id slot with the token to feed (the previous chunk's last
                // sampled id is already there device-side, but forced/first tokens aren't) and
                // the position (read ONCE, at replay-record time — the chain may be the very
                // first decode step, before the per-token path ever wrote pos_buf).
                #[cfg(feature = "mutations")]
                let seed = crate::mutation::fed_token(c, &cur, pos, pos > decode_start);
                #[cfg(not(feature = "mutations"))]
                let seed = cur[pos];
                be.upload(dec_ids_buf.as_ref(), bytemuck::cast_slice(&[seed as i32]))
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&[pos as i32]))
                    .map_err(|e| anyhow!("{e}"))?;
                // GPU stochastic sampling: draw this chunk's `n` uniforms from a copy of the SAME
                // xorshift stream the per-token path consumes (one per frontier token, in order;
                // `rng` itself advances below, by the steps that ran) and seed the ring slots the
                // chained replay will read. Replay `j` (1-indexed within this
                // chunk) feeds the token at sequence position `pos+j-1` (replay 1 feeds THIS
                // iteration's frontier token, `cur[pos]`, just uploaded above) and its
                // `params_advance` lands on the adapter's `p0+j` where `p0 = pos-1` (the runner's
                // `pos` tracks one AHEAD of the device's pre-call `params[0]`, matching
                // `execute_chain`'s own `p0+1..=p0+n` accounting) — so replay `j`'s ring slot is
                // `(p0+j)&63 = (pos+j-1)&63`, i.e. slots `pos .. pos+n-1` for `i in 0..n`.
                if gpu_sample {
                    let mut ahead = rng;
                    for i in 0..n {
                        u_ring_host[(pos + i) & 63] = crate::sampling::next_uniform(&mut ahead);
                    }
                    be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                        .map_err(|e| anyhow!("{e}"))?;
                }
                let (plan, b) = ro.as_ref().expect("can_chain implies record-once");
                // Every one of the `n` steps runs on the device, whatever the host keeps.
                let written_before = *written_end;
                *written_end = (*written_end).max(pos + n);
                if let Some(ids) = be
                    .execute_chain(plan.as_ref(), b, n)
                    .map_err(|e| anyhow!("{e}"))?
                {
                    // Each step that ran used one draw, in order, so the stream moves past those
                    // alone: a chain cut short leaves it where a per-token run would be.
                    if gpu_sample {
                        for _ in &ids {
                            crate::sampling::next_uniform(&mut rng);
                        }
                    }
                    let mut stop = false;
                    let mut fed = 0usize;
                    for &id in &ids {
                        out.push(id);
                        decode_n += 1;
                        chained_n += 1;
                        fed += 1;
                        let is_eos = !ignore_eos && (c.eos_ids.contains(&id) || id == c.eos);
                        if is_eos {
                            stop = true;
                            natural_stop = true;
                            break;
                        }
                        on_token(id);
                        cur.push(id);
                        // `abort_requested` was NOT polled here before (pre-existing bug, reported):
                        // the chained path is the DEFAULT decode fast path (greedy + gpu_embed), so
                        // an `infr serve` request with a `stop` sequence kept generating all the way
                        // to `max_tokens` after its stop had already fired. The client's TEXT was
                        // right (StopMatcher suppresses emission after a hit) but the server burned
                        // the whole budget on tokens nobody would ever see — and, now, held a slot
                        // other requests were queued behind. Same shape as the EOS/max_new checks.
                        if out.len() >= max_new || crate::sampling::abort_requested(req) {
                            stop = true;
                            break;
                        }
                    }
                    decode_t += step_t0.elapsed();
                    // The chain fed positions `pos..pos+fed-1` with kept tokens (`cur[pos]` then
                    // each accepted sampled id); the final sampled id was pushed but never fed, so
                    // its row isn't written — `pos + fed - 1` is the last materialized position.
                    // Matches the old `prompt ++ out[..out.len()-1]` teardown on every chain case.
                    if fed > 0 {
                        last_written = Some(pos + fed - 1);
                    }
                    if stop {
                        break;
                    }
                    pos += fed;
                    continue;
                }
                // Backend declined (e.g. adapter fell back to static) — per-token path below.
                // A decline means no step ran (`Backend::execute_chain`), so the mark goes back
                // to where it was; the per-token path raises it for `pos` itself. `rng` has not
                // moved, and that path writes its own draw into every ring slot it reads.
                *written_end = written_before;
            }
        }
        let step_t0 = std::time::Instant::now();
        // The loop's first step is the first execution of the record-once plan in this call.
        #[cfg(feature = "mutations")]
        let tok =
            crate::mutation::fed_token(c, &cur, pos, ro.is_some() && pos > decode_start) as usize;
        #[cfg(not(feature = "mutations"))]
        let tok = cur[pos] as usize;
        // The 4-byte token id, uploaded whenever the graph declared the ids Input: for the embed
        // gather (`gpu_embed`), and for a deepseek4 hash-routed layer's `ffn_gate_tid2eid`
        // selection gather (`hash_ids`), which needs it independently of how the embedding was
        // produced. Not a round trip — this is the id the host already fed this step.
        if gpu_embed || hash_ids {
            be.upload(dec_ids_buf.as_ref(), bytemuck::cast_slice(&[tok as i32]))
                .map_err(|e| anyhow!("{e}"))?;
        }
        if !gpu_embed {
            // Host embed (gemma scales by √n_embd; qwen3/llama identity). At the identity scale the
            // table slice is already the row to upload — hand it straight to the backend rather
            // than allocating a throwaway `Vec<f32>` per token to copy it.
            let row = &token_embd.get()?[tok * ne..tok * ne + ne];
            if embed_scale == 1.0 {
                be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(row))
                    .map_err(|e| anyhow!("{e}"))?;
            } else {
                let emb: Vec<f32> = row.iter().map(|&x| x * embed_scale).collect();
                be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(&emb))
                    .map_err(|e| anyhow!("{e}"))?;
            }
        }
        be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&[pos as i32]))
            .map_err(|e| anyhow!("{e}"))?;

        // gemma4 E2B host ipl path: this token's per-layer TOKEN embedding row (gather+dequant
        // only). `ipl_buf` is None under `gpu_ple` — the graph gathers on-device.
        if let (Some(ple), Some(ipl_buf)) = (ple, &ipl_buf) {
            let ipl = e2b_ipl_rows(g, ple, &[tok as u32])?;
            be.upload(ipl_buf.as_ref(), bytemuck::cast_slice(&ipl))
                .map_err(|e| anyhow!("{e}"))?;
        }

        // Only sample once we're past the prompt (decode position = last prompt token onward).
        let is_decode = pos + 1 >= prompt.len();
        // GPU stochastic sampling: draw this step's uniform from the SAME xorshift stream the
        // host sampler would consume, into both slots a sampler may read (`seed_step_uniform`).
        // Only frontier rows sample, matching the host path's rng consumption exactly.
        if gpu_sample && is_decode && pos + 1 == cur.len() {
            seed_step_uniform(
                &mut u_ring_host,
                pos,
                crate::sampling::next_uniform(&mut rng),
            );
            be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                .map_err(|e| anyhow!("{e}"))?;
        }
        // Sample only at the FRONTIER (this position's token is the newest one fed). A constrained
        // step can emit several deterministically-forced tokens at once — they're queued onto
        // `cur` and the following iterations just feed them (no sampling) until the frontier.
        let at_frontier = pos + 1 == cur.len();
        // MTP h-tap (issue #33): only the frontier row is ever sampled/downloaded as
        // logits — same row `h_out` (when requested) captures. `dyn_replay` already excludes
        // `h_out.is_some()` (see its doc), so this is always the rebuild (`else`) branch below.
        let want_h = h_out.is_some() && is_decode && at_frontier;
        let h_tap_buf = if want_h {
            Some(
                be.alloc(ne * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        if let (Some(bufs), Some(tap)) = (&dec_route, route.as_deref()) {
            bufs.upload(be, tap, pos)?;
        }
        let t_setup = std::time::Instant::now();
        let (setup_el, exec_el);
        *written_end = (*written_end).max(pos + 1);
        if let Some((plan, b)) = ro.as_ref() {
            // Record-once path: reuse the single compiled plan + bindings (no per-token rebuild).
            setup_el = t_setup.elapsed();
            let t_exec = std::time::Instant::now();
            be.execute(plan.as_ref(), b).map_err(|e| anyhow!("{e}"))?;
            exec_el = t_exec.elapsed();
        } else {
            let (g, h) = build(
                1, pos, 1, false, None, false, want_h, gpu_argmax, gpu_sample, gpu_embed,
                false, // mtp_verify: ordinary per-token decode, not MTP verify
                None,  // span: the whole model in one graph
            );
            let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
            let step_bufs = upload_step_i32(be, &h)?;
            let mut b = Bindings::new();
            bind_step_input(
                &mut b,
                &h,
                gpu_embed,
                dec_ids_buf.as_ref(),
                hidden_buf.as_ref(),
            );
            b.bind(h.positions, pos_buf.as_ref());
            if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
                b.bind(pid, ib.as_ref());
            }
            if let Some(bufs) = &dec_route {
                bufs.bind(&mut b, &h.route);
            }
            bind_layer_io(
                &mut b,
                &h,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &cbufs[..],
                &step_bufs[..],
                &wbufs[..],
            );
            b.bind(
                h.logits.expect("decode build has logits"),
                host_logits.target(),
            );
            if let Some(tid) = h.tok_id {
                b.bind(tid, id_out);
            }
            if let Some(uin) = h.u_in {
                b.bind(uin, u_buf.as_ref());
            }
            if let (Some(ho), Some(hb)) = (h.h_out, &h_tap_buf) {
                b.bind(ho, hb.as_ref());
            }
            setup_el = t_setup.elapsed();
            let t_exec = std::time::Instant::now();
            be.execute(plan.as_ref(), &b).map_err(|e| anyhow!("{e}"))?;
            exec_el = t_exec.elapsed();
        }
        // This step wrote `cur[pos]`'s KV row (a prompt token, a fed generated token, or a fed
        // grammar-forced token — all kept). The final sampled token and any forced tokens queued
        // past the frontier are pushed AFTER this and never re-enter the loop, so they stay
        // excluded from `last_written` — the fix for the `max_new==0` frontier and the
        // constrained-break unfed-forced-token cache-corruption cases.
        last_written = Some(pos);
        if let (Some(bufs), Some(tap)) = (&dec_route, route.as_deref_mut()) {
            bufs.download(be, tap, pos)?;
        }
        if prof_dec && pos + 1 >= prompt.len() {
            dec_setup += setup_el;
            dec_exec += exec_el;
        }

        if is_decode && at_frontier {
            // GPU-sampled paths (argmax or stochastic): skip the [vocab] logits download
            // entirely — the sampled id is read below (4 bytes). The one-time `logits_out` hook
            // still wants the full row.
            if !(gpu_argmax || gpu_sample) || logits_out.is_some() {
                host_logits.read(be, &mut logits)?;
            }
            // Phase-1 DiffusionGemma validation hook (see the param doc): this is the FIRST
            // is_decode row — the causal prefill's last-token logits — captured before sampling
            // touches `logits` (grammar-constrained steps overwrite it in place below).
            if let Some(out) = logits_out.take() {
                *out = logits.clone();
            }
            // MTP h-tap (see `want_h` above): same row, one op earlier than `logits`.
            if let (Some(out), Some(hb)) = (h_out.take(), &h_tap_buf) {
                let mut hrow = vec![0f32; ne];
                be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut hrow))
                    .map_err(|e| anyhow!("{e}"))?;
                *out = hrow;
            }
            if let Some(cst) = constraint.as_deref_mut() {
                // Grammar-forced span (serve's tool_choice "required"/named): the shared
                // llguidance step, which also applies and records the request's penalties.
                // Empty step ⇒ the constrained span ended.
                let crate::grammar::ConstrainedStep {
                    tokens: step,
                    forced,
                    end: done,
                } = crate::grammar::constrained_step(
                    cst,
                    &mut logits,
                    &c.eos_ids,
                    sampler,
                    &mut rng,
                    max_new.saturating_sub(out.len()),
                    penalties.as_mut(),
                )
                .map_err(|e| anyhow!("{e}"))?;
                decode_t += step_t0.elapsed();
                if step.is_empty() {
                    (natural_stop, grammar_stuck) = empty_step_outcome(done);
                    break;
                }
                for &t in &step {
                    out.push(t);
                    if let (Some(top_n), Some(req)) = (logprobs, req) {
                        let lp = if forced {
                            crate::sampling::forced_token_logprob(t, top_n)
                        } else {
                            crate::sampling::token_logprob(&logits, t, top_n)
                        };
                        req.push_logprob(lp);
                    }
                    on_token(t);
                    cur.push(t);
                    decode_n += 1;
                }
                if done == crate::grammar::StepEnd::Complete {
                    natural_stop = true;
                    break;
                }
                if out.len() >= max_new || crate::sampling::abort_requested(req) {
                    break;
                }
            } else {
                let next = if gpu_argmax || gpu_sample {
                    // Device-side sampling (Op::Argmax / Op::Sample): read back the 4-byte id.
                    let mut idb = [0u8; 4];
                    be.download(id_out, &mut idb).map_err(|e| anyhow!("{e}"))?;
                    u32::from_le_bytes(idb)
                } else {
                    // Serve-only: logit_bias and repetition penalties patch the row in place (no-op
                    // allocation-wise — `penalties` is `None` on every other path, so this is one
                    // branch per token).
                    if let Some(p) = penalties.as_ref() {
                        p.apply(&mut logits);
                    }
                    crate::sampling::sample_logits(&logits, sampler, &mut rng)
                };
                if let Some(p) = penalties.as_mut() {
                    p.observe(next);
                }
                // A fed decode's length is the feed's, not the model's: its sampled ids are only
                // read, never fed, so an EOS among them ends nothing.
                let is_eos = !ignore_eos
                    && decode_feed.is_none()
                    && (c.eos_ids.contains(&next) || next == c.eos);
                out.push(next);
                decode_t += step_t0.elapsed();
                decode_n += 1;
                if !is_eos {
                    if let (Some(top_n), Some(req)) = (logprobs, req) {
                        req.push_logprob(crate::sampling::token_logprob(&logits, next, top_n));
                    }
                    on_token(next); // stream the token (EOS is not emitted)
                }
                // `on_token` -> the server's stop-sequence matcher may have latched an abort (a stop
                // string completed inside this token's text). One relaxed atomic load per token,
                // and not even that when `req` is None.
                if is_eos {
                    natural_stop = true;
                    break;
                }
                if out.len() >= max_new || crate::sampling::abort_requested(req) {
                    break;
                }
                cur.push(match decode_feed {
                    // In range: `check_decode_feed` refused a feed shorter than `max_new - 1`,
                    // and this step is not the decode's last.
                    Some(feed) => feed[out.len() - 1],
                    None => next,
                });
            }
        } else if is_decode {
            // feeding a queued forced token — its KV write is the whole point of this step
            decode_t += step_t0.elapsed();
        } else {
            prompt_t += step_t0.elapsed();
        }
        pos += 1;
    }
    // TEARDOWN IS GPU WORK TOO. The record-once replay plan owns a Vulkan command buffer, and
    // dropping it runs `RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`. Left to
    // fall out of scope at the end of this function it would do that OUTSIDE the baton — and N
    // sequences finishing at once would then hit the queue and the command pool concurrently, which
    // is exactly the "externally synchronised" rule Vulkan states for both. The validation layer
    // caught this (UNASSIGNED-Threading-MultipleThreads-Write on VkQueue) even though every
    // *stepping* call site was already gated: the leak was in the destructor, not the hot loop.
    //
    // So take one last turn and drop it deliberately. (The prefill chunk plans are declared INSIDE
    // their gated scope, so they already drop before that scope's baton is released — drop order is
    // reverse-declaration and `_gp` is declared first.)
    #[cfg(feature = "mutations")]
    if let (Some(_), Some(last)) = (ro.as_ref(), last_written) {
        if crate::mutation::negates_last_row(c, last > decode_start) {
            if v_fmt != DType::F16 {
                return Err(anyhow!(
                    "the planted row negation is written for an f16 V cache, not {v_fmt:?}"
                ));
            }
            let _gp = req.and_then(|r| r.gate_pass());
            let row = infr_core::budget::kv_fmt_bytes(v_fmt, super::kv_row_elems(c, 0).1);
            let mut rows = vec![0u8; (last + 1) * row];
            be.download(vbufs[0].as_ref(), &mut rows)
                .map_err(|e| anyhow!("{e}"))?;
            crate::mutation::negate_f16(&mut rows[last * row..]);
            be.upload(vbufs[0].as_ref(), &rows)
                .map_err(|e| anyhow!("{e}"))?;
        }
    }
    // `GatedPlan::drop` acquires the `StepGate` baton before releasing the inner plan, so this
    // explicit drop (as well as any `?` or unwind above) tears down the command buffer under the
    // baton without double-acquiring it.
    drop(ro);
    if prof {
        let ts = |d: std::time::Duration, n: usize| {
            if d.as_secs_f64() > 0.0 {
                n as f64 / d.as_secs_f64()
            } else {
                0.0
            }
        };
        tracing::info!(
            "[cpu prof] prompt {} tok in {:.2}s ({:.1} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
            prompt.len(),
            prompt_t.as_secs_f64(),
            ts(prompt_t, prompt.len()),
            decode_n,
            decode_t.as_secs_f64(),
            ts(decode_t, decode_n),
        );
    }
    if prof_dec && decode_n > 0 {
        tracing::info!(
            "[dec prof] {} decode tok | setup(build+compile+bind) {:.3}ms/tok | exec(record+submit+gpu) {:.3}ms/tok",
            decode_n,
            dec_setup.as_secs_f64() * 1e3 / decode_n as f64,
            dec_exec.as_secs_f64() * 1e3 / decode_n as f64,
        );
    }
    // Record what the KV cache now holds for the next turn's prefix diff, straight from the
    // per-step `last_written` bookkeeping (`resident_after_gen`): exactly the tokens whose KV rows
    // were actually written by a kept token. This excludes the final sampled token (pushed to
    // `out` but never fed back), the `max_new == 0` un-fed frontier (the loop breaks before
    // feeding it — recording it corrupted the next "session cache warming" turn), and any
    // grammar-forced tokens queued past the frontier that a break left un-fed. On every run where
    // the old `prompt ++ out[..out.len()-1]` was already correct this is byte-identical to it.
    *cached = resident_after_gen(&cur, last_written);
    // The activation reserve is a PREDICTION, and this is the one place the predicted quantity can
    // be compared with what happened: the backend's high-water mark of concurrently-live
    // activation bytes. Nothing else in the tree observes it, so without this a reserve wrong by a
    // factor stays invisible until it fails an allocation on some other model. Reported at WARN
    // because an over-run means every context this model advertises was sized against a number
    // that does not hold.
    if let Some(peak) = be.activation_peak() {
        let rows = crate::seam::ubatch_rows(ec);
        // Both halves of what a prefill holds live, so the comparison stays honest in either
        // order: the per-chunk scratch, plus — for a session that may prefill layer-major — the
        // whole prompt's residual stream, which is exactly what the placement budgets were told
        // to leave room for. A prompt that ran chunk-major anyway (one chunk, or a cache holding
        // every block: `layer_major_this_prompt`) peaks below that, which is not an over-run.
        // The backend's live activations also hold every forked slot's decode logits row, and the
        // reserve prices one.
        let reserved = crate::seam::dense_act_reserve_at(c, max_ctx, rows)
            .saturating_add(
                if crate::seam::layer_major_prefill(ec, &caps, be.dense_paged(), !e2b) {
                    crate::seam::layer_major_act_bytes(c, max_ctx, rows)
                } else {
                    0
                },
            )
            .saturating_add(crate::seam::extra_slot_logits_rows(
                c,
                host_logits.live_rows(),
            ));
        // RUST_LOG=debug turns this into the measurement the reserve is re-fit against; the WARN
        // below is what a user sees when the prediction was wrong in the direction that hurts.
        tracing::debug!(
            activation_peak = peak,
            reserved,
            prefill_chunk = rows,
            ctx = max_ctx,
            "activations peaked at {:.0} MiB against a {:.0} MiB reserve",
            peak as f64 / (1u64 << 20) as f64,
            reserved as f64 / (1u64 << 20) as f64,
        );
        if peak > reserved && crate::seam::claim_act_over_reserve_report() {
            tracing::warn!(
                activation_peak = peak,
                reserved,
                prefill_chunk = rows,
                ctx = max_ctx,
                "activation reserve too low: {:.0} MiB of activations were live at once against a \
                 {:.0} MiB reserve — every context sized with this reserve is optimistic by the \
                 difference (see `dense_act_reserve_at`)",
                peak as f64 / (1u64 << 20) as f64,
                reserved as f64 / (1u64 << 20) as f64,
            );
        }
    }
    // Plan 14 Q's safe point: every forward of this call has drained (the replay tape was dropped
    // under a gate above), so a paged MoE expert layer may be promoted into VRAM before the next
    // call. The policy itself decides — room freed since load, confirmed by a second reading,
    // never during a forward — and takes the request's step gate around the promotion.
    crate::seam::promote_moe_expert_layer(be, moe_promotion, req);
    let stats = GenStats {
        // The tokens actually PREFILLED this call (the un-cached suffix) — the TTFT-honest count.
        n_prompt: prompt.len() - start,
        prompt_secs: prompt_t.as_secs_f64(),
        n_gen: decode_n,
        decode_secs: decode_t.as_secs_f64(),
        n_cached: start,
        // Only the callers that lower `max_new` to the context left know it was lowered.
        ctx_full: false,
        natural_stop,
        grammar_stuck,
        n_chained: chained_n,
        decode_chain_allowed: chain_allowed,
    };
    Ok((out, stats))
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
mod tests {
    use super::{
        resident_after_gen, seed_step_uniform, validate_token_ids, Config, EngineConfig, Gguf,
        SeamKv,
    };
    use crate::seam::TokenEmbd;
    use infr_core::backend::Backend as _;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    /// **An empty constrained step ends the generation as what it was.** A legal end is a stop;
    /// a grammar with nowhere to go is `grammar_stuck` and not a stop; a spent budget is
    /// neither, so the server reads it as `length`.
    #[test]
    fn an_empty_constrained_step_reports_its_own_outcome() {
        use crate::grammar::StepEnd;
        assert_eq!(super::empty_step_outcome(StepEnd::Complete), (true, false));
        assert_eq!(super::empty_step_outcome(StepEnd::Stuck), (false, true));
        assert_eq!(super::empty_step_outcome(StepEnd::NoBudget), (false, false));
    }

    thread_local! {
        /// Read by `super::replay_mirror_bypassed`. Per thread, so a test that sets it cannot
        /// reach a generation another test runs at the same time.
        pub(super) static REPLAY_MIRROR_BYPASS: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    /// A model with an attention temperature never takes the record-once decode: its position-0
    /// plan holds no `Op::AttnTemp` for the backends' replay refusals to see.
    #[test]
    fn a_temperature_keeps_decode_off_the_replay_plan() {
        let plain = Config::default();
        assert!(super::replay_plan_covers_every_step(&plain));
        let temp = Config {
            attn_temp_scale: 0.1,
            attn_temp_floor_scale: 8192,
            ..Config::default()
        };
        assert!(!super::replay_plan_covers_every_step(&temp));
    }

    /// B125: the runner cannot tell whether the backend replays its plan (sampler reads slot
    /// `pos & 63`) or walks it statically (slot 0) — Metal decides that per graph, and may walk
    /// a plan built for replay statically. Each step's draw must reach both, or a
    /// temperature > 0 decode samples with a stale or zero uniform.
    #[test]
    fn a_step_uniform_reaches_both_sampler_slots() {
        let mut ring = [0f32; 64];
        for pos in [1usize, 5, 63, 64, 70, 130] {
            let u = 0.25 + pos as f32 / 1000.0;
            seed_step_uniform(&mut ring, pos, u);
            assert_eq!(ring[pos & 63], u, "replayed sampler's slot at pos {pos}");
            assert_eq!(ring[0], u, "static sampler's slot at pos {pos}");
        }
    }

    // ── resident_after_gen: which tokens' KV rows are recorded as materialized ────────────────
    //
    // The runner tracks `last_written` = the highest position whose KV row was actually written
    // by a kept token. These tests pin the slicing decision for the scenarios the audit flagged.

    #[test]
    fn resident_max_new_zero_excludes_unfed_frontier() {
        // max_new == 0: every prompt token is fed EXCEPT the frontier (pos = plen-1), whose KV
        // row is never written (the loop breaks before feeding it). cur == prompt; the last
        // written position is plen-2. Must record prompt[..plen-1], NOT the full prompt (the old
        // `*cached = prompt.to_vec()` bug that corrupted the next session-cache-warming turn).
        let prompt = [10u32, 11, 12, 13];
        let plen = prompt.len();
        let cached = resident_after_gen(&prompt, Some(plen - 2));
        assert_eq!(cached, &prompt[..plen - 1]);
    }

    #[test]
    fn resident_single_token_prompt_max_new_zero_is_empty() {
        // A 1-token prompt with max_new == 0: the sole token is the un-fed frontier, nothing is
        // written this call. `last_written` is None → empty (prompt[..0]).
        let prompt = [42u32];
        assert!(resident_after_gen(&prompt, None).is_empty());
    }

    #[test]
    fn resident_normal_gen_excludes_last_sampled() {
        // A normal decode: the last sampled token is pushed to `out` but never fed, so
        // cur == prompt ++ out[..out.len()-1] and last_written == cur.len()-1. Result must equal
        // the old `prompt ++ out[..out.len()-1]` exactly (no behavior change on correct runs).
        let prompt = [1u32, 2, 3];
        let out = [4u32, 5, 6]; // 6 is the final sampled token, never fed back
        let mut cur = prompt.to_vec();
        cur.extend_from_slice(&out[..out.len() - 1]);
        let last = cur.len() - 1;
        let cached = resident_after_gen(&cur, Some(last));
        let mut expect = prompt.to_vec();
        expect.extend_from_slice(&out[..out.len() - 1]);
        assert_eq!(cached, expect);
    }

    #[test]
    fn resident_constrained_break_excludes_unfed_forced() {
        // A grammar-forced span emitted several tokens at the frontier then broke; none were fed
        // (their KV rows don't exist). cur == prompt ++ prev_fed ++ forced, but last_written
        // points at the frontier (the last fed token), so the forced tokens are excluded.
        let prompt = [1u32, 2];
        let prev_fed = [7u32]; // an earlier accepted+fed generated token
        let forced = [20u32, 21, 22]; // pushed to cur+out at the frontier, then break — never fed
        let mut cur = prompt.to_vec();
        cur.extend_from_slice(&prev_fed);
        let last = cur.len() - 1; // frontier = last fed token's position
        cur.extend_from_slice(&forced);
        let cached = resident_after_gen(&cur, Some(last));
        let mut expect = prompt.to_vec();
        expect.extend_from_slice(&prev_fed);
        assert_eq!(cached, expect);
    }

    #[test]
    fn resident_clamps_to_cur_len() {
        // Defensive: an over-large `last_written` never slices past `cur`.
        assert_eq!(resident_after_gen(&[1, 2, 3], Some(99)), vec![1, 2, 3]);
    }

    // ── validate_token_ids: OOB embedding-table slicing → clean error, not a panic ────────────

    #[test]
    fn validate_token_ids_accepts_in_range() {
        assert!(validate_token_ids(&[0, 1, 2, 99], 100).is_ok());
        assert!(validate_token_ids(&[], 100).is_ok());
    }

    #[test]
    fn validate_token_ids_rejects_out_of_vocab() {
        let err = validate_token_ids(&[0, 1, 100], 100).unwrap_err();
        assert!(err.to_string().contains("out of range"));
    }

    #[test]
    fn validate_token_ids_rejects_far_out_of_vocab() {
        assert!(validate_token_ids(&[u32::MAX], 100).is_err());
    }

    // ── what a slot reuses across turns ───────────────────────────────────────────────────────
    //
    // Tiny synthetic GGUFs with deterministic values, written to a temp file and run through the
    // real loader and runner: a qwen35 whose layer 0 is DeltaNet (plus, for the Vulkan chain test,
    // a full-attention layer 1), and a one-layer sliding-window gemma3 for the SWA ring.

    const Q35_NE: usize = 32;
    const Q35_VOCAB: usize = 16;
    const Q35_NFF: usize = 32;
    const Q35_D_CONV: usize = 4;
    const Q35_D_STATE: usize = 16;
    const Q35_N_GROUP: usize = 2;
    const Q35_DT_RANK: usize = 2;
    const Q35_D_INNER: usize = 16;

    /// `n` values in `[base - 0.5, base + 0.5)` from a 64-bit LCG seeded by `seed`.
    fn q35_values(n: usize, seed: u64, base: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                base + ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// A synthetic model: `u32_keys` under `general.architecture = arch`, and every tensor f32
    /// (f16 when named in `f16`) with deterministic values around its centre. Shapes are ggml
    /// order (innermost first).
    fn synthetic_gguf(
        arch: &str,
        u32_keys: &[(String, usize)],
        tensors: &[(String, Vec<usize>, f32)],
        f16: &[&str],
    ) -> SyntheticModel {
        let mut meta = vec![("general.architecture".to_string(), Meta::Str(arch.into()))];
        meta.extend(
            u32_keys
                .iter()
                .map(|(k, v)| (k.clone(), Meta::U32(*v as u32))),
        );
        let tensors = tensors
            .iter()
            .enumerate()
            .map(|(i, (name, shape, base))| {
                let v = q35_values(shape.iter().product(), i as u64 + 1, *base);
                let fill = if f16.contains(&name.as_str()) {
                    Fill::ExactF16(v)
                } else {
                    Fill::Exact(v)
                };
                TensorSpec::new(name.clone(), shape.clone(), fill)
            })
            .collect();
        SyntheticModel { meta, tensors }
    }

    /// Write `model` to a temp GGUF, open it and parse its config.
    fn open_synthetic(tag: &str, model: &SyntheticModel) -> (Gguf, Config) {
        let tmp = TempGguf::write(tag, model);
        let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let cfg = Config::from_gguf(&g).expect("synthetic config");
        (g, cfg)
    }

    /// The synthetic qwen35 model: DeltaNet layers only, or with `attn` a second, full-attention
    /// layer and an f16 embedding — what Vulkan's record-once (chained) decode needs: an attention
    /// op, and an embedding its on-device gather reads.
    fn qwen35_gguf(attn: bool) -> SyntheticModel {
        qwen35_gguf_heads(attn, Q35_DT_RANK)
    }

    /// [`qwen35_gguf`] with `dt_rank` DeltaNet value heads (over [`Q35_N_GROUP`] key heads).
    fn qwen35_gguf_heads(attn: bool, dt_rank: usize) -> SyntheticModel {
        let cc = Q35_D_INNER + 2 * Q35_N_GROUP * Q35_D_STATE;
        let head_v = Q35_D_INNER / dt_rank;
        // `attn` adds layer 1 at `full_attention_interval = 2`: two heads of NE / 2, the query
        // projection carrying the output gate beside the query.
        let hd = Q35_NE / 2;
        let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
        // (name, shape, centre value): norms sit near 1, `ssm_a` is negative (a decay).
        let mut tensors = vec![
            t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
            t("output_norm.weight", vec![Q35_NE], 1.0),
            t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
            t("blk.0.attn_norm.weight", vec![Q35_NE], 1.0),
            t("blk.0.attn_qkv.weight", vec![Q35_NE, cc], 0.0),
            t("blk.0.attn_gate.weight", vec![Q35_NE, Q35_D_INNER], 0.0),
            t("blk.0.ssm_conv1d.weight", vec![Q35_D_CONV, cc], 0.0),
            t("blk.0.ssm_alpha.weight", vec![Q35_NE, dt_rank], 0.0),
            t("blk.0.ssm_beta.weight", vec![Q35_NE, dt_rank], 0.0),
            t("blk.0.ssm_a", vec![dt_rank], -1.0),
            t("blk.0.ssm_dt.bias", vec![dt_rank], 0.0),
            t("blk.0.ssm_norm.weight", vec![head_v], 1.0),
            t("blk.0.ssm_out.weight", vec![Q35_D_INNER, Q35_NE], 0.0),
        ];
        let ffn = |tensors: &mut Vec<(String, Vec<usize>, f32)>, l: usize| {
            for (name, shape, base) in [
                ("post_attention_norm", vec![Q35_NE], 1.0),
                ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
                ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
                ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
            ] {
                tensors.push((format!("blk.{l}.{name}.weight"), shape, base));
            }
        };
        ffn(&mut tensors, 0);
        if attn {
            for (name, shape, base) in [
                ("attn_norm", vec![Q35_NE], 1.0),
                ("attn_q", vec![Q35_NE, 2 * 2 * hd], 0.0),
                ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
                ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
                ("attn_q_norm", vec![hd], 1.0),
                ("attn_k_norm", vec![hd], 1.0),
                ("attn_output", vec![2 * hd, Q35_NE], 0.0),
            ] {
                tensors.push((format!("blk.1.{name}.weight"), shape, base));
            }
            ffn(&mut tensors, 1);
        }
        let k = |key: &str, v: usize| (format!("qwen35.{key}"), v);
        let mut u32_keys = vec![
            k("block_count", if attn { 2 } else { 1 }),
            k("context_length", 64),
            k("embedding_length", Q35_NE),
            k("feed_forward_length", Q35_NFF),
            k("attention.head_count", 2),
            k("attention.head_count_kv", 2),
            k("ssm.conv_kernel", Q35_D_CONV),
            k("ssm.state_size", Q35_D_STATE),
            k("ssm.inner_size", Q35_D_INNER),
            k("ssm.group_count", Q35_N_GROUP),
            k("ssm.time_step_rank", dt_rank),
            ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
        ];
        if attn {
            u32_keys.push(k("full_attention_interval", 2));
        }
        let f16: &[&str] = if attn { &["token_embd.weight"] } else { &[] };
        let mut model = synthetic_gguf("qwen35", &u32_keys, &tensors, f16);
        model.meta.push((
            "qwen35.rope.dimension_sections".to_string(),
            Meta::U32Arr(crate::config::qwen35_text_sections(hd / 2).to_vec()),
        ));
        model
    }

    // ── prism.hadamard (Bonsai 2) ─────────────────────────────────────────────────────────────

    /// The weight kinds `hadamard_fold` folds: every one infr's qwen35 graph transforms the input
    /// of.
    const Q35_FOLDABLE: [&str; 10] = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_qkv",
        "attn_gate",
        "attn_output",
        "ssm_out",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];

    /// `qwen35_gguf_heads(true, dt_rank)` with an f32 embedding, and with a tied head (no
    /// `output.weight`) when `tied`: the unfolded model a folded one must reproduce.
    fn q35_unfolded(dt_rank: usize, tied: bool) -> SyntheticModel {
        let mut m = qwen35_gguf_heads(true, dt_rank);
        if tied {
            m.tensors.retain(|t| t.name != "output.weight");
        }
        for t in &mut m.tensors {
            if let Fill::ExactF16(v) = &t.fill {
                t.fill = Fill::Exact(v.clone());
            }
        }
        m
    }

    /// How [`hadamard_fold`] folds a model.
    #[derive(Clone, Copy, Debug)]
    struct Fold {
        /// Explicit signs (`false`: `sign_mode = identity`).
        explicit: bool,
        /// `gdn_v_grouped`: `ssm_out`'s rows regrouped before the fold.
        grouped: bool,
        /// The base model's DeltaNet value heads (over [`Q35_N_GROUP`] key heads).
        dt_rank: usize,
        /// Version 2, the head tied to the latent embedding; else version 1 with `output.weight`
        /// folded like any other weight.
        tied: bool,
        /// The embedding stored latent (`inverse_weight_names`); a version-2 fold always is.
        latent: bool,
    }

    /// The fold every case starts from: version 2, explicit signs, no regrouping.
    const V2: Fold = Fold {
        explicit: true,
        grouped: false,
        dt_rank: Q35_DT_RANK,
        tied: true,
        latent: true,
    };

    /// `base` folded as Prism's converter folds it: every foldable weight row (and the latent
    /// embedding's rows) `w` becomes `H·D·w` (`H` the normalized `block` transform, `D` the sign
    /// vector of the row's width, all `+1` in identity mode), `ssm_out`'s rows first moved from
    /// tiled to grouped value-head order when grouped, with the metadata that says so.
    fn hadamard_fold(base: &SyntheticModel, block: usize, f: Fold) -> SyntheticModel {
        let sign = |width: usize, i: usize| {
            if f.explicit && (i * 5 + width).is_multiple_of(3) {
                -1.0
            } else {
                1.0
            }
        };
        let (hd, nk, rep) = (
            Q35_D_INNER / f.dt_rank,
            Q35_N_GROUP,
            f.dt_rank / Q35_N_GROUP,
        );
        let fold_row = |row: &[f32], perm: bool| {
            let mut r = row.to_vec();
            if perm {
                for k in 0..nk {
                    for g in 0..rep {
                        let (to, from) = ((k * rep + g) * hd, (g * nk + k) * hd);
                        r[to..to + hd].copy_from_slice(&row[from..from + hd]);
                    }
                }
            }
            for (i, v) in r.iter_mut().enumerate() {
                *v *= sign(row.len(), i);
            }
            crate::hadamard::fwht_blocks(&mut r, block);
            r
        };
        let mut names = Vec::new();
        let mut widths = std::collections::BTreeSet::new();
        let tensors = base
            .tensors
            .iter()
            .map(|t| {
                let kind = t
                    .name
                    .strip_prefix("blk.")
                    .and_then(|r| r.split_once('.'))
                    .and_then(|(_, r)| r.strip_suffix(".weight"));
                let embd = t.name == "token_embd.weight";
                let head = t.name == "output.weight";
                if !(embd && f.latent || head || kind.is_some_and(|k| Q35_FOLDABLE.contains(&k))) {
                    return t.clone();
                }
                if !embd {
                    names.push(t.name.clone());
                }
                widths.insert(t.shape[0]);
                let perm = f.grouped && kind == Some("ssm_out");
                let v: Vec<f32> = t
                    .values()
                    .chunks(t.shape[0])
                    .flat_map(|row| fold_row(row, perm))
                    .collect();
                TensorSpec::new(t.name.clone(), t.shape.clone(), Fill::Exact(v))
            })
            .collect();
        let key = |k: &str| format!("prism.hadamard.{k}");
        let mut meta = base.meta.clone();
        meta.extend([
            (key("version"), Meta::U32(if f.tied { 2 } else { 1 })),
            (key("tied_output"), Meta::Bool(f.tied)),
            (key("block_size"), Meta::U32(block as u32)),
            (
                key("transform"),
                Meta::Str("normalized-sylvester-walsh-hadamard".into()),
            ),
            (key("axis"), Meta::Str("input-last-dimension".into())),
            (
                key("sign_mode"),
                Meta::Str(if f.explicit { "explicit" } else { "identity" }.into()),
            ),
            (key("weight_names"), Meta::StrArr(names)),
        ]);
        if f.latent {
            meta.push((
                key("inverse_weight_names"),
                Meta::StrArr(vec!["token_embd.weight".into()]),
            ));
        }
        if f.explicit {
            meta.push((
                key("sign_widths"),
                Meta::I32Arr(widths.iter().map(|&w| w as i32).collect()),
            ));
            meta.push((
                key("sign_values"),
                Meta::I32Arr(
                    widths
                        .iter()
                        .flat_map(|&w| (0..w).map(move |i| sign(w, i) as i32))
                        .collect(),
                ),
            ));
        }
        if f.grouped {
            meta.push((key("gdn_v_grouped"), Meta::Bool(true)));
        }
        SyntheticModel { meta, tensors }
    }

    /// The largest absolute difference between two logit vectors (NaN if either has one).
    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, |m, d| {
                if m.is_nan() || d.is_nan() {
                    f32::NAN
                } else {
                    m.max(d)
                }
            })
    }

    /// The bound a folded model's CPU logits stay within of the unfolded model's: the fold is
    /// exact in real arithmetic, so what is left is f32 rounding of the transform and of the
    /// reassociated matmuls.
    const HADAMARD_FOLD_TOL: f32 = 1e-4;

    /// The block the synthetic folds use: it divides every input width of [`qwen35_gguf_heads`]
    /// and leaves more than one block per row.
    const HADAMARD_TEST_BLOCK: usize = 8;

    /// A grouped fold's value heads over [`Q35_N_GROUP`] key heads, chosen so the tiled order
    /// `[hd, nk, rep]` has `rep ≠ nk`. With `rep == nk` the regrouping is a square transpose, its
    /// own inverse, and a reversed one would pass.
    const HADAMARD_GROUPED_DT_RANK: usize = 8;

    /// CPU logits of `model` for a one-token prompt (the decode graph) and an eight-token one (the
    /// batched prefill), concatenated.
    fn q35_cpu_logits(tag: &str, model: &SyntheticModel) -> (Config, Vec<f32>) {
        let (g, cfg) = open_synthetic(tag, model);
        let be = infr_cpu::CpuBackend::new();
        let bind = crate::seam::cpu_upload_bind(&be);
        let ec = EngineConfig::default();
        let mut logits = fresh_logits(&be, &bind, &g, &cfg, &ec, &[3]);
        logits.extend(fresh_logits(
            &be,
            &bind,
            &g,
            &cfg,
            &ec,
            &[3, 1, 4, 1, 5, 9, 2, 6],
        ));
        (cfg, logits)
    }

    /// A `prism.hadamard` file gives the logits of the model it was folded from, on both the
    /// decode and the prefill graph: version 2 (latent embedding tied to the head) in each sign
    /// mode and with the grouped `ssm_out` regrouping, and version 1 (a folded `output.weight`)
    /// with the embedding latent and not. The folded weights read without any transform give
    /// logits far from them, so the fold is not a no-op. Missing a single site is caught only by
    /// the bound; the single-site checks that were run by hand are listed in plan 28 S2a.
    #[test]
    fn qwen35_hadamard_folded_matches_unfolded_on_cpu() {
        let g = HADAMARD_GROUPED_DT_RANK;
        for f in [
            V2,
            Fold {
                explicit: false,
                ..V2
            },
            Fold {
                grouped: true,
                dt_rank: g,
                ..V2
            },
            Fold { tied: false, ..V2 },
            Fold {
                tied: false,
                latent: false,
                ..V2
            },
        ] {
            let base = q35_unfolded(f.dt_rank, f.tied);
            let (_, want) = q35_cpu_logits("q35-hd-base", &base);
            let folded = hadamard_fold(&base, HADAMARD_TEST_BLOCK, f);
            let (cfg, got) = q35_cpu_logits("q35-hd-folded", &folded);
            let h = cfg
                .hadamard
                .as_ref()
                .expect("the folded file parses as prism.hadamard");
            assert_eq!(h.gdn_perm.is_some(), f.grouped);
            assert!(h.head && h.latent_embd == f.latent);
            let err = max_abs_diff(&got, &want);
            println!("{f:?}: folded vs unfolded max err {err:e}");
            assert!(
                err < HADAMARD_FOLD_TOL,
                "{f:?}: the folded model misses the unfolded one by {err}"
            );
            let mut raw = folded;
            raw.meta.retain(|(k, _)| !k.starts_with("prism.hadamard."));
            let (_, untransformed) = q35_cpu_logits("q35-hd-raw", &raw);
            let gap = max_abs_diff(&untransformed, &want);
            assert!(
                gap > 1e3 * HADAMARD_FOLD_TOL,
                "{f:?}: the folded weights read untransformed are within {gap} of the unfolded \
                 model: the fold did not change them"
            );
        }
    }

    /// The Vulkan half of `qwen35_hadamard_folded_matches_unfolded_on_cpu`: the folded model on the
    /// device scores like the CPU reference of the same file.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn qwen35_hadamard_folded_vulkan_matches_cpu() {
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let f = Fold {
            grouped: true,
            dt_rank: HADAMARD_GROUPED_DT_RANK,
            ..V2
        };
        let folded = hadamard_fold(&q35_unfolded(f.dt_rank, true), HADAMARD_TEST_BLOCK, f);
        let (g, cfg) = open_synthetic("q35-hd-vk", &folded);
        let ec = EngineConfig::default();
        let cpu = infr_cpu::CpuBackend::new();
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64)
            .expect("vulkan weight binder");
        for prompt in [&[3u32][..], &[3, 1, 4, 1, 5, 9, 2, 6]] {
            let want = fresh_logits(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                prompt,
            );
            let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, prompt);
            let err = max_abs_diff(&got, &want);
            println!(
                "prism.hadamard vulkan-vs-cpu ({} tokens) max err {err:e}",
                prompt.len()
            );
            assert!(
                err < 2e-2,
                "the folded model on Vulkan misses the CPU by {err}"
            );
        }
    }

    /// A metadata array of `m`, by its `prism.hadamard.` key.
    fn hd_meta<'a>(m: &'a mut SyntheticModel, k: &str) -> &'a mut Meta {
        let key = format!("prism.hadamard.{k}");
        &mut m
            .meta
            .iter_mut()
            .find(|(n, _)| *n == key)
            .unwrap_or_else(|| panic!("the fold has no {key}"))
            .1
    }

    /// The fold's `prism.hadamard.weight_names`.
    fn hd_names(m: &mut SyntheticModel) -> &mut Vec<String> {
        let Meta::StrArr(v) = hd_meta(m, "weight_names") else {
            panic!("weight_names is a string array");
        };
        v
    }

    /// Each refusal the reference makes of a malformed or unsupported contract is a refusal here,
    /// named, rather than a model run with weights it does not unfold; and so is each one infr
    /// adds for what its graph does not wire.
    #[test]
    fn malformed_prism_hadamard_contracts_are_refused() {
        let good = || hadamard_fold(&q35_unfolded(2, true), HADAMARD_TEST_BLOCK, V2);
        let set = |m: &mut SyntheticModel, k: &str, v: Meta| {
            let key = format!("prism.hadamard.{k}");
            m.meta.retain(|(n, _)| *n != key);
            m.meta.push((key, v));
        };
        type Edit = Box<dyn Fn(&mut SyntheticModel)>;
        let cases: Vec<(&str, Edit)> = vec![
            (
                "unsupported prism.hadamard.version",
                Box::new(move |m| set(m, "version", Meta::U32(3))),
            ),
            (
                "version 2 requires tied_output",
                Box::new(move |m| set(m, "tied_output", Meta::Bool(false))),
            ),
            (
                "tied_output requires version 2",
                Box::new(move |m| m.meta.retain(|(k, _)| k != "prism.hadamard.version")),
            ),
            (
                "invalid prism.hadamard.block_size",
                Box::new(move |m| set(m, "block_size", Meta::U32(12))),
            ),
            (
                "unsupported prism.hadamard.block_size",
                Box::new(move |m| {
                    let wide = 2 * infr_core::graph::HADAMARD_MAX_BLOCK;
                    set(m, "block_size", Meta::U32(wide));
                }),
            ),
            (
                // Identity signs, so the sign table's own width check does not answer first.
                "does not divide input dimension",
                Box::new(move |m| {
                    set(m, "sign_mode", Meta::Str("identity".into()));
                    set(m, "block_size", Meta::U32(64));
                }),
            ),
            (
                "unsupported prism.hadamard.transform",
                Box::new(move |m| set(m, "transform", Meta::Str("dct".into()))),
            ),
            (
                "unsupported prism.hadamard.axis",
                Box::new(move |m| set(m, "axis", Meta::Str("output".into()))),
            ),
            (
                "unsupported prism.hadamard.sign_mode",
                Box::new(move |m| set(m, "sign_mode", Meta::Str("random".into()))),
            ),
            (
                "sign values must be +/-1",
                Box::new(move |m| {
                    let Meta::I32Arr(v) = hd_meta(m, "sign_values") else {
                        panic!("sign_values is an i32 array");
                    };
                    v[0] = 0;
                }),
            ),
            (
                // The narrowest width (`ssm_out`'s input, `Q35_D_INNER`) and its signs dropped.
                "no sign vector for width 16",
                Box::new(move |m| {
                    let Meta::I32Arr(w) = hd_meta(m, "sign_widths") else {
                        panic!("sign_widths is an i32 array");
                    };
                    assert_eq!(w.remove(0), Q35_D_INNER as i32);
                    let Meta::I32Arr(v) = hd_meta(m, "sign_values") else {
                        panic!("sign_values is an i32 array");
                    };
                    v.drain(..Q35_D_INNER);
                }),
            ),
            (
                "not on a matmul path",
                Box::new(move |m| hd_names(m).push("blk.0.ssm_alpha.weight".into())),
            ),
            (
                // A layer past the trunk: an MTP block's weight.
                "not on a matmul path",
                Box::new(move |m| hd_names(m).push("blk.2.ffn_up.weight".into())),
            ),
            (
                "duplicate prism.hadamard weight",
                Box::new(move |m| hd_names(m).push("blk.0.ffn_up.weight".into())),
            ),
            (
                "some but not all",
                Box::new(move |m| hd_names(m).retain(|n| n != "blk.0.ffn_up.weight")),
            ),
            (
                "not a verified inverse-after-lookup table",
                Box::new(move |m| {
                    set(
                        m,
                        "inverse_weight_names",
                        Meta::StrArr(vec!["output_norm.weight".into()]),
                    )
                }),
            ),
            (
                "duplicate prism.hadamard inverse weight",
                Box::new(move |m| {
                    set(
                        m,
                        "inverse_weight_names",
                        Meta::StrArr(vec!["token_embd.weight".into(); 2]),
                    )
                }),
            ),
            (
                "output.weight to be absent",
                Box::new(move |m| {
                    m.tensors.push(TensorSpec::new(
                        "output.weight",
                        vec![Q35_NE, Q35_VOCAB],
                        Fill::Rand(0.1),
                    ));
                }),
            ),
            (
                // Version 1, a latent embedding and no `output.weight` to read it untied.
                "a tied Hadamard output requires version 2",
                Box::new(move |m| {
                    set(m, "version", Meta::U32(1));
                    set(m, "tied_output", Meta::Bool(false));
                }),
            ),
        ];
        open_synthetic("q35-hd-good", &good());
        for (want, edit) in cases {
            let mut m = good();
            edit(&mut m);
            let tmp = TempGguf::write("q35-hd-bad", &m);
            let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
            let err = match Config::from_gguf(&g) {
                Ok(_) => panic!("a contract with '{want}' was accepted"),
                Err(e) => format!("{e:#}"),
            };
            assert!(err.contains(want), "expected '{want}', got: {err}");
        }
        // Every other arch is refused. A synthetic file of another arch would fail its own config
        // first, so the arch is handed to the parser directly.
        let tmp = TempGguf::write("q35-hd-arch", &good());
        let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let err = crate::hadamard::PrismHadamard::from_gguf(
            &g,
            crate::arch::QWEN3,
            2,
            Q35_NE,
            (Q35_D_INNER, Q35_DT_RANK, Q35_N_GROUP),
        )
        .expect_err("prism.hadamard on qwen3 was accepted");
        assert!(format!("{err:#}").contains("not wired"), "{err:#}");
    }

    /// The weight-shape table covers EVERY tensor of a well-formed qwen35 model — both the
    /// DeltaNet linear-attention layer and the full-attention layer (projections, gated query,
    /// head norms, FFN, embeddings) — and refuses each widened by one along its contiguous axis.
    #[test]
    fn qwen35_weight_shapes_are_checked() {
        use crate::seam::wshape::{check_weight_shape, expected_weight_shape};
        use infr_core::WeightSource;
        let (g, cfg) = open_synthetic("q35-shapes", &qwen35_gguf(true));
        for t in g.tensors() {
            assert!(
                expected_weight_shape(&cfg, &t.name).is_some(),
                "{} has no wshape rule",
                t.name
            );
            check_weight_shape(&cfg, &t.name, &t.shape).expect("a well-formed tensor");
            let mut wide = t.shape.clone();
            wide[0] += 1;
            assert!(
                check_weight_shape(&cfg, &t.name, &wide).is_err(),
                "{} widened to {wide:?} was accepted",
                t.name
            );
        }
    }

    /// On the host-only embedding path (CPU backend with an untied `output.weight`), a mis-shaped
    /// `token_embd.weight` must be refused both at `generate_dense_backend` load and on direct
    /// `TokenEmbd::get`, naming the tensor and both shapes.
    #[test]
    fn host_only_token_embd_shape_is_refused() {
        let mut m = qwen35_gguf(false);
        let t = m
            .tensors
            .iter_mut()
            .find(|t| t.name == "token_embd.weight")
            .expect("token_embd");
        t.shape[0] += 1;
        t.fill = Fill::Exact(vec![0.0; t.shape.iter().product()]);
        let (g, cfg) = open_synthetic("q35-bad-host-embd", &m);

        // Direct host gather through `TokenEmbd::get` refuses before dequantizing.
        let embd = std::sync::OnceLock::new();
        let err = TokenEmbd::new(&embd, &g, &cfg)
            .get()
            .expect_err("mis-shaped token_embd must be refused by TokenEmbd::get")
            .to_string();
        assert!(
            err.contains("weight token_embd.weight has shape") && err.contains("metadata implies"),
            "{err}"
        );

        // Full CPU runner load refuses during cold init even though `output.weight` is untied.
        let be = infr_cpu::CpuBackend::new();
        let mut state = None;
        let err = super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2],
            1,
            |_| {},
            &mut state,
            32,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("mis-shaped token_embd must be refused on CPU untied load")
        .to_string();
        assert!(
            err.contains("weight token_embd.weight has shape") && err.contains("metadata implies"),
            "{err}"
        );
    }

    /// The last prompt token's logits for `prompt`, run on `state` (`None` = a fresh slot).
    fn q35_logits(
        g: &Gguf,
        cfg: &Config,
        embd: &std::sync::OnceLock<Vec<f32>>,
        prompt: &[u32],
        state: &mut Option<SeamKv>,
    ) -> Vec<f32> {
        let ec = EngineConfig::default();
        let be = infr_cpu::CpuBackend::new();
        let mut logits = Vec::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            g,
            cfg,
            &ec,
            TokenEmbd::new(embd, g, cfg),
            None,
            prompt,
            1,
            |_| {},
            state,
            32,
            None,
            None,
            None,
            Some(&mut logits),
            None,
            None,
            None,
        )
        .expect("qwen35 synthetic generation");
        logits
    }

    /// `INFR_DELTA_STRIDED` makes the decode read DeltaNet's q/k/v as slices of the conv output.
    /// On a backend that honours `Op::DeltaNet::src_stride` (the CPU reference does) the logits
    /// must not move; the emitter used to leave the stride at 0, so a non-Vulkan backend read k
    /// and v from q's prefix.
    #[test]
    fn qwen35_strided_deltanet_matches_packed_on_cpu() {
        let (g, cfg) = open_synthetic("qwen35-strided", &qwen35_gguf(false));
        let be = infr_cpu::CpuBackend::new();
        assert!(infr_core::backend::Backend::deltanet_strided(&be));
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let packed = fresh_logits(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        let mut ec = EngineConfig::default();
        ec.kernels.vulkan.delta_strided = true;
        let strided = fresh_logits(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &ec,
            &prompt,
        );
        assert_eq!(packed.len(), Q35_VOCAB);
        assert_eq!(strided, packed);
    }

    /// The Vulkan half of `qwen35_strided_deltanet_matches_packed_on_cpu`: the strided decode
    /// kernel, now keyed on the op's own `src_stride`, scores like the CPU reference.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn qwen35_strided_deltanet_vulkan_matches_cpu() {
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let (g, cfg) = open_synthetic("qwen35-strided-vk", &qwen35_gguf(true));
        let cpu = infr_cpu::CpuBackend::new();
        let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let want = fresh_logits(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        let mut ec = EngineConfig::default();
        ec.kernels.vulkan.delta_strided = true;
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64)
            .expect("vulkan weight binder");
        let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, |m, d| {
                if m.is_nan() || d.is_nan() {
                    f32::NAN
                } else {
                    m.max(d)
                }
            });
        println!("strided DeltaNet vulkan-vs-cpu max err {err:e}");
        assert!(
            err < 2e-2,
            "strided DeltaNet on Vulkan misses the CPU by {err}"
        );
    }

    /// After `SeamKv::reset`, the next prompt must run from a zeroed DeltaNet state: its logits
    /// equal a fresh slot's, not those of a state still carrying the first prompt.
    #[test]
    fn qwen35_reset_slot_matches_a_fresh_slot() {
        let (g, cfg) = open_synthetic("qwen35-reset", &qwen35_gguf(false));
        assert!(cfg.qwen35 && !cfg.is_qwen35_attn_layer(0));
        let embd = std::sync::OnceLock::new();

        let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
        let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);

        let mut slot = None;
        q35_logits(&g, &cfg, &embd, &first, &mut slot);
        slot.as_mut().expect("slot initialized").reset();
        let after_reset = q35_logits(&g, &cfg, &embd, &second, &mut slot);

        // NaN-propagating: `f32::max` drops a NaN operand, and the reset check below is `== 0.0`.
        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, |m, d| {
                    if m.is_nan() || d.is_nan() {
                        f32::NAN
                    } else {
                        m.max(d)
                    }
                })
        };
        assert_eq!(fresh.len(), Q35_VOCAB);
        // What `second` reads off a state that skipped the zeroing: the first call fed all of
        // `first` (its one sampled token is never fed), and this model has no positions, so that
        // is the recurrence of `first ++ second` from zero. It must differ from `fresh`, or the
        // equality below could not catch a reused state.
        let dirty = q35_logits(
            &g,
            &cfg,
            &embd,
            &[&first[..], &second[..]].concat(),
            &mut None,
        );
        assert!(
            diff(&dirty, &fresh) > 1e-2,
            "a carried-over state moves the logits by only {}: the fixture cannot tell states apart",
            diff(&dirty, &fresh)
        );
        assert!(
            diff(&fresh, &after_reset) == 0.0,
            "logits after reset differ from a fresh slot by {}: the DeltaNet state was reused",
            diff(&fresh, &after_reset)
        );
    }

    /// The synthetic LFM3 model: a short-convolution layer, then a sliding-window attention layer
    /// (LFM3 refuses a file without one), with a four-token window and a four-tap kernel.
    fn lfm3_gguf() -> SyntheticModel {
        const NE: usize = 32;
        const HD: usize = 8;
        let k = |key: &str| format!("lfm3.{key}");
        let u = |key: &str, v: u32| (k(key), Meta::U32(v));
        let meta = vec![
            (
                "general.architecture".to_string(),
                Meta::Str("lfm3".to_string()),
            ),
            u("block_count", 2),
            u("context_length", LFM3_RING_CTX as u32),
            u("embedding_length", NE as u32),
            u("feed_forward_length", 48),
            u("attention.head_count", 4),
            (k("attention.head_count_kv"), Meta::U32Arr(vec![0, 2])),
            u("attention.key_length", HD as u32),
            u("attention.value_length", HD as u32),
            (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
            (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            u("attention.sliding_window", 4),
            (
                k("attention.sliding_window_pattern"),
                Meta::BoolArr(vec![false, true]),
            ),
            u("shortconv.l_cache", 4),
            (
                "tokenizer.ggml.eos_token_id".to_string(),
                Meta::U32(Q35_VOCAB as u32 - 1),
            ),
        ];
        let t = |name: &str, shape: Vec<usize>, fill: Fill| TensorSpec::new(name, shape, fill);
        let mut tensors = vec![
            t("token_embd.weight", vec![NE, Q35_VOCAB], Fill::Rand(0.5)),
            t("output_norm.weight", vec![NE], Fill::Gain),
            t("blk.0.shortconv.conv.weight", vec![4, NE], Fill::Rand(0.5)),
            t(
                "blk.0.shortconv.in_proj.weight",
                vec![NE, 3 * NE],
                Fill::Rand(0.4),
            ),
            t(
                "blk.0.shortconv.out_proj.weight",
                vec![NE, NE],
                Fill::Rand(0.3),
            ),
            t("blk.1.attn_q.weight", vec![NE, 4 * HD], Fill::Rand(0.3)),
            t("blk.1.attn_k.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
            t("blk.1.attn_v.weight", vec![NE, 2 * HD], Fill::Rand(0.3)),
            t("blk.1.attn_q_norm.weight", vec![HD], Fill::Gain),
            t("blk.1.attn_k_norm.weight", vec![HD], Fill::Gain),
            t(
                "blk.1.attn_output.weight",
                vec![4 * HD, NE],
                Fill::Rand(0.3),
            ),
            t("blk.1.attn_gate.weight", vec![NE, 4], Fill::Rand(1.0)),
        ];
        for l in 0..2 {
            let w = |name: &str| format!("blk.{l}.{name}.weight");
            tensors.push(t(&w("attn_norm"), vec![NE], Fill::Gain));
            tensors.push(t(&w("ffn_norm"), vec![NE], Fill::Gain));
            tensors.push(t(&w("ffn_gate"), vec![NE, 48], Fill::Rand(0.3)));
            tensors.push(t(&w("ffn_up"), vec![NE, 48], Fill::Rand(0.3)));
            tensors.push(t(&w("ffn_down"), vec![48, NE], Fill::Rand(0.3)));
        }
        SyntheticModel { meta, tensors }
    }

    /// A turn that does not extend the slot's tokens must start the short convolution from a
    /// zeroed history: its logits equal a fresh slot's exactly. Its first token differs from the
    /// previous turn's, so no prefix is reused and both runs prefill the same chunk from position 0.
    #[test]
    fn lfm3_divergent_turn_matches_a_fresh_slot() {
        let (g, cfg) = open_synthetic("lfm3-diverge", &lfm3_gguf());
        assert!(cfg.lfm3 && cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
        let embd = std::sync::OnceLock::new();
        let (first, second) = ([3u32, 1, 4, 1, 5, 9, 2, 6], [7u32, 2, 8, 1, 8, 2]);
        let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
        let mut slot = None;
        q35_logits(&g, &cfg, &embd, &first, &mut slot);
        let after = q35_logits(&g, &cfg, &embd, &second, &mut slot);
        assert_eq!(fresh.len(), Q35_VOCAB);
        assert_eq!(
            after, fresh,
            "a divergent turn reused the short convolution's history"
        );
    }

    /// A turn that extends the slot's tokens continues from its history and KV rows, prefilling
    /// only the new tokens, and lands on a fresh full prefill's logits. Past the four-token window,
    /// so the window layer reads reused rows. Not bit-exact: the two runs batch the rows
    /// differently.
    #[test]
    fn lfm3_extending_turn_matches_a_fresh_prefill() {
        let (g, cfg) = open_synthetic("lfm3-extend", &lfm3_gguf());
        let embd = std::sync::OnceLock::new();
        let first = [3u32, 1, 4, 1, 5, 9, 2, 6];
        let second = [&first[..], &[5, 3, 5, 8]].concat();
        let fresh = q35_logits(&g, &cfg, &embd, &second, &mut None);
        let mut slot = None;
        q35_logits(&g, &cfg, &embd, &first, &mut slot);
        let extended = q35_logits(&g, &cfg, &embd, &second, &mut slot);
        let err = fresh
            .iter()
            .zip(&extended)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, |m, d| {
                if m.is_nan() || d.is_nan() {
                    f32::NAN
                } else {
                    m.max(d)
                }
            });
        assert!(
            err < 1e-4,
            "an extending turn misses a fresh prefill by {err}"
        );
    }

    /// The norm-weight matcher takes the MTP head's norms and every per-layer and global norm, and
    /// refuses tensors that only resemble one.
    #[test]
    fn the_norm_matcher_takes_exactly_the_listed_norm_tensors() {
        for yes in [
            "blk.3.nextn.enorm.weight",
            "blk.3.nextn.hnorm.weight",
            "blk.3.nextn.shared_head_norm.weight",
            "blk.12.attn_q_norm.weight",
            "blk.0.indexer.k_norm.weight",
            "output_norm.weight",
        ] {
            assert!(super::is_norm_weight(yes), "{yes}");
        }
        for no in [
            "blk.0.nextn.eh_proj.weight",
            "blk.0.ffn_norm.bias",
            "blk.0.attn_norm_x.weight",
            "blk.0.ffn_gate_inp.scale",
            "token_embd.weight",
        ] {
            assert!(!super::is_norm_weight(no), "{no}");
        }
    }

    /// Every norm weight reaches the backend as f32 whatever the file stores, for f16 and for bf16
    /// sources alike: the GPU norm kernels read plain floats. Checked on the dtype each weight is
    /// handed to the binder with, and on the logits against the same model with f32 norms (the
    /// values are exact in f16 and bf16, so they must not move).
    #[test]
    fn norm_weights_reach_the_backend_as_f32_from_f16_and_bf16_files() {
        let is_norm = |name: &str| name.ends_with("_norm.weight");
        let with_norms = |bf16: Option<bool>| {
            let mut m = lfm3_gguf();
            for t in &mut m.tensors {
                if let (true, Some(bf16)) = (is_norm(&t.name), bf16) {
                    // Multiples of 1/8 near 1 are exact in both half formats.
                    let v: Vec<f32> = (0..t.numel()).map(|i| 1.0 + (i % 5) as f32 / 8.0).collect();
                    t.fill = if bf16 {
                        Fill::ExactBf16(v)
                    } else {
                        Fill::ExactF16(v)
                    };
                } else if is_norm(&t.name) {
                    let v: Vec<f32> = (0..t.numel()).map(|i| 1.0 + (i % 5) as f32 / 8.0).collect();
                    t.fill = Fill::Exact(v);
                }
            }
            m
        };
        let prompt = [3u32, 1, 4, 1, 5, 9];
        let run = |tag: &str, bf16: Option<bool>| {
            let (g, cfg) = open_synthetic(tag, &with_norms(bf16));
            let be = infr_cpu::CpuBackend::new();
            let inner = crate::seam::cpu_upload_bind(&be);
            let seen = std::sync::Mutex::new(Vec::new());
            let bind = |name: &str, tb, dt, n| {
                seen.lock().unwrap().push((name.to_string(), dt));
                inner(name, tb, dt, n)
            };
            let logits = fresh_logits(&be, &bind, &g, &cfg, &EngineConfig::default(), &prompt);
            (logits, seen.into_inner().unwrap())
        };
        let (want, _) = run("norm-f32", None);
        for (tag, bf16) in [("norm-f16", false), ("norm-bf16", true)] {
            let (got, seen) = run(tag, Some(bf16));
            let norms: Vec<_> = seen.iter().filter(|(n, _)| is_norm(n)).collect();
            assert!(!norms.is_empty(), "{tag}: no norm weight was bound");
            for (name, dt) in &norms {
                assert_eq!(
                    *dt,
                    infr_core::DType::F32,
                    "{tag}: {name} was bound as {dt:?}"
                );
            }
            assert_eq!(got, want, "{tag}: widened norms moved the logits");
        }
    }

    /// A prefill cancelled between two chunks has advanced qwen35's recurrent state past the
    /// prefix `cached` keeps, so the next call must not reuse that state: its logits equal a
    /// fresh slot's.
    #[test]
    fn qwen35_aborted_prefill_matches_a_fresh_slot() {
        let (g, cfg) = open_synthetic("qwen35-abort", &qwen35_gguf(false));
        let embd = std::sync::OnceLock::new();
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(2);
        let be = infr_cpu::CpuBackend::new();
        let run = |prompt: &[u32],
                   state: &mut Option<SeamKv>,
                   req: Option<&crate::sampling::RequestCtx>| {
            let mut logits = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                32,
                None,
                None,
                None,
                Some(&mut logits),
                None,
                None,
                req,
            )
            .map(|_| logits)
        };
        let first = Q35_FIRST;
        // Extends `first`, so its prefill starts at `first.len()`; cancelled after one chunk.
        let cut = [&first[..], &[7, 2, 8, 1, 8, 2]].concat();
        let then = [&first[..], &[5, 5, 3]].concat();

        let fresh = run(&then, &mut None, None).expect("fresh slot");
        let mut slot = None;
        run(&first, &mut slot, None).expect("first turn");
        let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(1);
        let err = run(&cut, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
        assert!(
            err.to_string().contains("cancelled during prompt prefill"),
            "{err}"
        );
        let after = run(&then, &mut slot, None).expect("turn after the cancel");
        assert_eq!(fresh.len(), Q35_VOCAB);
        assert_eq!(
            after, fresh,
            "the next call reused a recurrent state the cancelled prefill had advanced"
        );
    }

    /// One Vulkan generation on the synthetic qwen35 (with its attention layer) through `be`,
    /// returning the generated ids and the stats: `req`, when given without a decode feed, is
    /// aborted on the first kept token, so a chained decode stops there; one with a feed runs its
    /// whole decode.
    type Q35Run<'a> = dyn Fn(
            &dyn infr_core::backend::Backend,
            &[u32],
            usize,
            &mut Option<SeamKv>,
            Option<&crate::sampling::RequestCtx>,
            Option<&mut Vec<f32>>,
        ) -> (Vec<u32>, crate::GenStats)
        + 'a;

    /// Build the Vulkan fixture for the qwen35 chain tests and hand `body` the device and a runner
    /// ([`with_chain_vulkan`] on the synthetic qwen35 with its attention layer).
    fn with_q35_vulkan(body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>)) {
        with_chain_vulkan(
            "qwen35-chain",
            &qwen35_gguf(true),
            EngineConfig::default(),
            32,
            |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
            body,
        );
    }

    /// Open `model` on Vulkan with `ec` and a `ctx`-token slot, check its config with `check`, and
    /// hand `body` the device and a runner — or skip without a device, or on one whose decode
    /// chain is a single step (an integrated GPU caps it so), where no chain runs and the decode
    /// loop takes no prefill-boundary snapshot, so the snapshot tests' mechanism cannot be
    /// reached. The skip names the reason on the harness's own stderr, so it shows without
    /// `--nocapture`.
    fn with_chain_vulkan(
        tag: &str,
        model: &SyntheticModel,
        ec: EngineConfig,
        ctx: usize,
        check: impl FnOnce(&Config),
        body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
    ) {
        use std::io::Write;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let name = infr_core::backend::Backend::capabilities(&vk).name;
        let chain = infr_core::backend::Backend::max_decode_chain(&vk);
        if chain < 2 {
            let _ = writeln!(
                std::io::stderr().lock(),
                "skip: {name} runs a decode chain of {chain}, so no chain or prefill-boundary \
                 snapshot happens and the snapshot tests cannot exercise it"
            );
            return;
        }
        with_vulkan_run(&vk, tag, model, ec, ctx, check, body);
    }

    /// [`with_chain_vulkan`] on a device the caller opened, whatever its decode chain.
    fn with_vulkan_run(
        vk: &infr_vulkan::VulkanBackend,
        tag: &str,
        model: &SyntheticModel,
        ec: EngineConfig,
        ctx: usize,
        check: impl FnOnce(&Config),
        body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>),
    ) {
        let name = infr_core::backend::Backend::capabilities(vk).name;
        eprintln!("vulkan device: {name}");
        let (g, cfg) = open_synthetic(tag, model);
        check(&cfg);
        let embd = std::sync::OnceLock::new();
        let _scope = crate::seam::enter_backend_scope(vk);
        let bind = crate::seam::vulkan_moe_binder(vk, &g, &cfg, &ec, true, ctx)
            .expect("vulkan weight binder");
        let run = |be: &dyn infr_core::backend::Backend,
                   prompt: &[u32],
                   max_new: usize,
                   state: &mut Option<SeamKv>,
                   req: Option<&crate::sampling::RequestCtx>,
                   logits: Option<&mut Vec<f32>>| {
            super::generate_dense_backend(
                be,
                &*bind,
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                max_new,
                |_| {
                    if let Some(r) = req.filter(|r| r.decode_feed().is_none()) {
                        r.abort();
                    }
                },
                state,
                ctx,
                None,
                None,
                None,
                logits,
                None,
                None,
                req,
            )
            .expect("synthetic generation on Vulkan")
        };
        body(vk, &run);
    }

    /// The logits for `then` on a fresh slot that first prefilled `first` minus its last token
    /// (`max_new = 0`): the same split a turn resuming from `first`'s prefill boundary takes —
    /// those rows, then the rest of `then` — so the two agree bit for bit.
    fn q35_boundary_reference(
        vk: &infr_vulkan::VulkanBackend,
        run: &Q35Run<'_>,
        first: &[u32],
        then: &[u32],
    ) -> Vec<f32> {
        let mut slot = None;
        run(vk, first, 0, &mut slot, None, None);
        let mut logits = Vec::new();
        run(vk, then, 1, &mut slot, None, Some(&mut logits));
        logits
    }

    const Q35_FIRST: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

    /// The least gap between a reference's top two logits at which
    /// `a_decode_feed_reaches_the_device_vulkan` compares a step's token: a batched prefill and
    /// a decode step round differently, and on this model's logits that difference stays far
    /// below this.
    const FEED_ARGMAX_MARGIN: f32 = 0.05;

    /// How many of that test's steps must be clear of a near tie, so it cannot pass by
    /// comparing none.
    const FEED_MIN_COMPARED: usize = 4;

    /// The gap between the largest and the second largest of `logits`.
    fn top_two_gap(logits: &[f32]) -> f32 {
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &x in logits {
            if x > a {
                (a, b) = (x, a);
            } else if x > b {
                b = x;
            }
        }
        a - b
    }

    /// The Vulkan half of `a_decode_feed_replaces_the_sampled_tokens`: each fed step's sampled
    /// token is the device's greedy answer to the prompt and the feed before it, so the device
    /// consumed the fed ids (the slot's record alone is the host's). A chain feeds each step the
    /// id the device sampled, so a fed decode must not chain. Run on the replayed decode and on the
    /// static one (`kernels.vulkan.no_replay`), which uploads its own fed id each step.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_decode_feed_reaches_the_device_vulkan() {
        for no_replay in [false, true] {
            let mut ec = infr_core::config::Config::load_from_layers(&[
                infr_core::config::ConfigLayer::env().expect("env layer"),
            ]);
            ec.kernels.vulkan.no_replay = no_replay;
            ec.sampling.ignore_eos = true;
            let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
                std::sync::Arc::new(ec.clone()),
            )) else {
                return;
            };
            eprintln!("no_replay = {no_replay}");
            with_vulkan_run(
                &vk,
                "qwen35-feed",
                &qwen35_gguf(true),
                ec,
                32,
                |cfg| assert!(cfg.is_qwen35_attn_layer(1)),
                |vk, run| {
                    let first = Q35_FIRST;
                    let n = 6;
                    let (plain, stats) = run(vk, &first, n, &mut None, None, None);
                    assert_eq!(plain.len(), n);
                    let chains = infr_core::backend::Backend::max_decode_chain(vk) >= 2;
                    if chains && !no_replay {
                        assert!(stats.n_chained > 0, "the plain decode did not chain");
                    }
                    // Differs from what the model samples at every step.
                    let feed: Vec<u32> =
                        plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
                    let req = crate::sampling::RequestCtx::new(Default::default())
                        .with_decode_feed(feed.clone());
                    let mut slot = None;
                    let (out, stats) = run(vk, &first, n, &mut slot, Some(&req), None);
                    assert_eq!(out.len(), n);
                    assert_eq!(stats.n_chained, 0, "a fed decode chained");
                    let kv = slot.as_ref().expect("slot initialized");
                    assert_eq!(kv.cached, [&first[..], &feed[..n - 1]].concat());
                    // The reference prefills where the fed decode stepped, so the two may round
                    // differently: a step is compared only where the reference's top two logits
                    // are further apart than that rounding could close.
                    let mut compared = 0;
                    for i in 0..n {
                        let seen = [&first[..], &feed[..i]].concat();
                        let mut logits = Vec::new();
                        let (fresh, _) = run(vk, &seen, 1, &mut None, None, Some(&mut logits));
                        let gap = top_two_gap(&logits);
                        eprintln!("step {i}: reference top-1/top-2 gap {gap}");
                        if gap <= FEED_ARGMAX_MARGIN {
                            continue;
                        }
                        compared += 1;
                        assert_eq!(
                            out[i], fresh[0],
                            "step {i} did not answer the fed sequence on the device"
                        );
                    }
                    assert!(
                        compared >= FEED_MIN_COMPARED,
                        "only {compared} of {n} steps were clear of a near tie"
                    );
                },
            );
        }
    }

    /// A chained decode runs every step of its chain on the device, so a stop partway through
    /// leaves qwen35's recurrent state past the tokens `cached` records. A next prompt that
    /// extends `cached` must not reuse that state, and must not pay for it with a prefill from
    /// zero either: it resumes from the snapshot the decode loop took at the first turn's prefill
    /// boundary, and its logits equal a slot that ran the same rows without the overrun.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn qwen35_chain_stopped_early_is_not_reused_vulkan() {
        with_q35_vulkan(|vk, run| {
            let first = Q35_FIRST;
            let second = [&first[..], &[7, 2]].concat();
            let reference = q35_boundary_reference(vk, run, &first, &second);

            // Stop after the first kept token of a chain several steps long.
            let mut slot = None;
            let req = crate::sampling::RequestCtx::new(Default::default());
            run(vk, &first, 6, &mut slot, Some(&req), None);
            let kv = slot.as_ref().expect("slot initialized");
            assert_eq!(kv.cached, first, "only the prompt was fed");
            assert!(
                kv.written_end > kv.cached.len(),
                "the chain did not run past the stop (written to {}), so this test checks nothing",
                kv.written_end
            );

            let mut after = Vec::new();
            let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
            // The first turn's prefill boundary: every prompt token but the last, which the
            // decode loop feeds.
            assert_eq!(
                stats.n_cached,
                first.len() - 1,
                "the next turn did not resume from the prefill-boundary snapshot"
            );
            assert_eq!(reference.len(), Q35_VOCAB);
            assert_eq!(
                after, reference,
                "the next turn reused a recurrent state the chain had advanced past the stop"
            );
        });
    }

    /// The synthetic qwen35 (with its attention layer, so it chains) loaded as a `SeamModel`, with
    /// `eos` as its end token and a vocabulary its tokenizer can be built from.
    fn q35_seam_model(eos: u32) -> (TempGguf, crate::SeamModel) {
        let mut m = qwen35_gguf(true);
        const EOS: &str = "tokenizer.ggml.eos_token_id";
        assert!(
            m.meta.iter().any(|(k, _)| k == EOS),
            "the synthetic qwen35 names no end token to replace"
        );
        m.meta.retain(|(k, _)| k != EOS);
        m.meta.extend([
            ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
            (
                "tokenizer.ggml.tokens".to_string(),
                Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                Meta::StrArr(Vec::new()),
            ),
            (EOS.to_string(), Meta::U32(eos)),
        ]);
        let tmp = TempGguf::write(&format!("q35-seam-eos{eos}"), &m);
        let model = crate::SeamModel::load_with(
            tmp.path(),
            None,
            std::sync::Arc::new(EngineConfig::default()),
        )
        .expect("synthetic qwen35 load");
        (tmp, model)
    }

    /// The resume `greedy_tail_vulkan` takes is exactly the chained one: a recurrent model, a
    /// generation that chained and ended on an end token, and a step that reused every prompt
    /// token but the last. Without a chain the decode never runs past its stop, so the same
    /// resume after a per-token generation stays an error, and so does any other reuse.
    #[test]
    fn only_a_chained_recurrent_stop_resumes_at_the_boundary() {
        use crate::GenStats;
        let (plen, seq) = (8, 12);
        let gen = |n_chained, natural_stop| GenStats {
            n_chained,
            natural_stop,
            ..Default::default()
        };
        let step = |n_cached, n_prompt| GenStats {
            n_cached,
            n_prompt,
            ..Default::default()
        };
        let resume = step(plen - 1, seq - (plen - 1));
        let ok = |recurrent, g: &GenStats, s: &GenStats| {
            crate::seam::resumed_at_boundary(recurrent, g, s, plen, seq)
        };
        assert!(ok(true, &gen(3, true), &resume));
        assert!(!ok(true, &gen(0, true), &resume), "no chain ran");
        assert!(!ok(false, &gen(3, true), &resume), "no recurrent state");
        assert!(!ok(true, &gen(3, false), &resume), "no end token");
        assert!(
            !ok(true, &gen(3, true), &step(seq - 1, 1)),
            "the plain reuse"
        );
        assert!(
            !ok(true, &gen(3, true), &step(plen - 2, seq - (plen - 2))),
            "another reuse"
        );
    }

    /// A chained greedy generation of a recurrent model that ends on an end token ran its chain
    /// past it on the device, so the step after it resumes from the prefill-boundary snapshot.
    /// `greedy_tail_vulkan` takes exactly that resume and says so, rather than refuse it as a
    /// re-prefill, which failed the tolerance gate's greedy check on every device that chains.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_chained_generation_ended_by_an_end_token_resumes_at_the_boundary_vulkan() {
        use std::io::Write;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let chain = infr_core::backend::Backend::max_decode_chain(&vk);
        drop(vk);
        if chain < 2 {
            let _ = writeln!(
                std::io::stderr().lock(),
                "skip: a decode chain of {chain} runs no chain past an end token"
            );
            return;
        }
        const N: usize = 12;
        // An end token outside the vocabulary: the generation runs its whole length.
        let (_free_file, free) = q35_seam_model(Q35_VOCAB as u32);
        let full = free
            .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
            .expect("the generation without an end token");
        assert!(
            !full.natural_stop && full.chained > 0 && !full.resumed_at_boundary,
            "the run without an end token chained {} tokens and stopped itself: {}",
            full.chained,
            full.natural_stop
        );
        // Make the first token sampled after the first step, and not before it, the end token.
        let k = (1..full.ids.len())
            .find(|&k| !full.ids[..k].contains(&full.ids[k]))
            .expect("a token first sampled after the first step");
        let (_stop_file, stopping) = q35_seam_model(full.ids[k]);
        let t = stopping
            .greedy_tail_vulkan(|_| {}, &Q35_FIRST, N)
            .expect("the step after a generation that ended on an end token");
        assert!(
            t.natural_stop,
            "the generation did not stop on its end token"
        );
        assert_eq!(t.ids, full.ids[..=k], "the generation stopped elsewhere");
        assert!(
            t.resumed_at_boundary,
            "the step after the stop did not resume from the prefill boundary, so this test \
             checks nothing"
        );
    }

    /// A turn that ended cleanly and is then sent again unchanged cannot reuse its state (that
    /// would sample from the state after the whole prompt and the reply), but it can resume from
    /// the snapshot at the prefill boundary instead of re-prefilling from zero.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn qwen35_identical_resend_resumes_from_the_boundary_vulkan() {
        with_q35_vulkan(|vk, run| {
            let first = Q35_FIRST;
            let reference = q35_boundary_reference(vk, run, &first, &first);

            let mut slot = None;
            run(vk, &first, 2, &mut slot, None, None);
            let kv = slot.as_ref().expect("slot initialized");
            assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");

            let mut again = Vec::new();
            let (_, stats) = run(vk, &first, 1, &mut slot, None, Some(&mut again));
            assert_eq!(
                stats.n_cached,
                first.len() - 1,
                "the resend did not resume from the prefill-boundary snapshot"
            );
            assert_eq!(again, reference);
        });
    }

    /// What a test wrapper around the Vulkan backend changes. Each hook defaults to the device's
    /// own answer, so a wrapper overrides only what it tests; [`Hooked`] makes it a backend.
    trait VkHooks: Send + Sync {
        fn vk(&self) -> &infr_vulkan::VulkanBackend;
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.vk().alloc(bytes, usage)
        }
        fn copy_buffer(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &dyn infr_core::backend::Buffer,
            bytes: usize,
        ) -> infr_core::error::Result<()> {
            self.vk().copy_buffer(src, dst, bytes)
        }
        fn execute_chain(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
            n: usize,
        ) -> infr_core::error::Result<Option<Vec<u32>>> {
            self.vk().execute_chain(plan, bindings, n)
        }
        fn max_decode_chain(&self) -> usize {
            self.vk().max_decode_chain()
        }
    }

    /// A [`VkHooks`] wrapper as a backend, reached through `Deref` for its own fields. It forwards
    /// to the Vulkan backend what the decode loop and its slot ask: allocation, transfers,
    /// compile and execute, the replay and chain answers, the paging answers and the KV layout,
    /// going through a hook where there is one. Every other method keeps the trait's default, not
    /// the device's: the KV spill and overflow hooks, the live budget, the weight-progress scope,
    /// `copy_kv_prefix`, `op_phase`, the paged-MoE layer list and promotion, `host_streams`,
    /// `deltanet_strided` and `eb_sample_reduce`.
    struct Hooked<H>(H);

    impl<H> std::ops::Deref for Hooked<H> {
        type Target = H;
        fn deref(&self) -> &H {
            &self.0
        }
    }

    impl<H: VkHooks> infr_core::backend::Backend for Hooked<H> {
        fn name(&self) -> &str {
            self.0.vk().name()
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            self.0.vk().capabilities()
        }
        fn kv_row_align(&self) -> infr_core::KvRowAlign {
            self.0.vk().kv_row_align()
        }
        fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
            self.0.vk().kv_alloc_cost()
        }
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.0.alloc(bytes, usage)
        }
        fn alloc_uninit(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.0.vk().alloc_uninit(bytes, usage)
        }
        fn upload(
            &self,
            dst: &dyn infr_core::backend::Buffer,
            src: &[u8],
        ) -> infr_core::error::Result<()> {
            self.0.vk().upload(dst, src)
        }
        fn download(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &mut [u8],
        ) -> infr_core::error::Result<()> {
            self.0.vk().download(src, dst)
        }
        fn device_alloc_room(&self) -> Option<u64> {
            self.0.vk().device_alloc_room()
        }
        fn activation_peak(&self) -> Option<u64> {
            self.0.vk().activation_peak()
        }
        fn copy_buffer(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &dyn infr_core::backend::Buffer,
            bytes: usize,
        ) -> infr_core::error::Result<()> {
            self.0.copy_buffer(src, dst, bytes)
        }
        fn compile(
            &self,
            graph: &infr_core::graph::Graph,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
            self.0.vk().compile(graph)
        }
        fn execute(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
        ) -> infr_core::error::Result<()> {
            self.0.vk().execute(plan, bindings)
        }
        fn execute_chain(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
            n: usize,
        ) -> infr_core::error::Result<Option<Vec<u32>>> {
            self.0.execute_chain(plan, bindings, n)
        }
        fn max_decode_chain(&self) -> usize {
            self.0.max_decode_chain()
        }
        fn decode_replay_ready(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
        ) -> bool {
            self.0.vk().decode_replay_ready(plan, bindings)
        }
        fn sync(&self) -> infr_core::error::Result<()> {
            self.0.vk().sync()
        }
        fn moe_paged(&self) -> bool {
            self.0.vk().moe_paged()
        }
        fn dense_paged(&self) -> bool {
            self.0.vk().dense_paged()
        }
        fn dense_holds_every_block(&self) -> bool {
            self.0.vk().dense_holds_every_block()
        }
    }

    /// Vulkan hooks (run as [`Hooked`], which says what reaches the device) refusing every
    /// `KvCache` allocation once `refuse` is set — the VRAM guard turning down the snapshot's
    /// second copy of the recurrent state. There is no knob that makes the real guard refuse a
    /// chosen allocation.
    ///
    /// It also fails the `fail_copy_at`-th `copy_buffer` (counted in `copies`, 0 = never), for a
    /// device copy that dies partway through restoring a snapshot.
    struct RefuseKv<'a> {
        vk: &'a infr_vulkan::VulkanBackend,
        refuse: std::sync::atomic::AtomicBool,
        refused: std::sync::atomic::AtomicUsize,
        fail_copy_at: std::sync::atomic::AtomicUsize,
        copies: std::sync::atomic::AtomicUsize,
    }

    impl VkHooks for RefuseKv<'_> {
        fn vk(&self) -> &infr_vulkan::VulkanBackend {
            self.vk
        }
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            use std::sync::atomic::Ordering::Relaxed;
            if self.refuse.load(Relaxed) && usage == infr_core::backend::BufferUsage::KvCache {
                self.refused.fetch_add(1, Relaxed);
                return Err(infr_core::error::Error::Backend(
                    "test: VRAM budget exceeded".into(),
                ));
            }
            self.vk.alloc(bytes, usage)
        }
        fn copy_buffer(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &dyn infr_core::backend::Buffer,
            bytes: usize,
        ) -> infr_core::error::Result<()> {
            use std::sync::atomic::Ordering::Relaxed;
            let n = self.copies.fetch_add(1, Relaxed) + 1;
            if n == self.fail_copy_at.load(Relaxed) {
                return Err(infr_core::error::Error::Backend(
                    "test: device copy failed".into(),
                ));
            }
            self.vk.copy_buffer(src, dst, bytes)
        }
    }

    /// The prefill-boundary snapshot is best effort: when its allocation is refused the turn
    /// still succeeds, the refusal is remembered rather than retried every turn, and a turn after
    /// a stop mid-chain re-prefills from zero and is still correct.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn qwen35_refused_snapshot_is_best_effort_vulkan() {
        use std::sync::atomic::Ordering::Relaxed;
        with_q35_vulkan(|vk, run| {
            let first = Q35_FIRST;
            let second = [&first[..], &[7, 2]].concat();
            let mut fresh = Vec::new();
            run(vk, &second, 1, &mut None, None, Some(&mut fresh));

            let be = Hooked(RefuseKv {
                vk,
                refuse: false.into(),
                refused: 0.into(),
                fail_copy_at: 0.into(),
                copies: 0.into(),
            });
            // Allocate the slot's own state and cache first; refuse only what comes after.
            let mut slot = None;
            run(&be, &first, 1, &mut slot, None, None);
            be.refuse.store(true, Relaxed);
            let req = crate::sampling::RequestCtx::new(Default::default());
            run(
                &be,
                &[&first[..], &[5]].concat(),
                6,
                &mut slot,
                Some(&req),
                None,
            );
            assert_eq!(
                be.refused.load(Relaxed),
                1,
                "the snapshot was attempted once"
            );
            assert!(slot.as_ref().expect("slot").delta_snapshot_refused);

            let mut after = Vec::new();
            let (_, stats) = run(&be, &second, 1, &mut slot, None, Some(&mut after));
            assert_eq!(
                stats.n_cached, 0,
                "no snapshot, so the state restarts from zero"
            );
            assert_eq!(after, fresh);

            run(&be, &first, 6, &mut slot, None, None);
            assert_eq!(
                be.refused.load(Relaxed),
                1,
                "a refused snapshot is not retried"
            );
        });
    }

    /// A resume whose snapshot copy fails partway leaves the live state half restored. The slot
    /// must not go on claiming the old `cached`: a next prompt that extends it would take plain
    /// reuse and decode on that state. Instead the next turn zeroes, and matches a fresh slot.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn qwen35_failed_resume_is_not_reused_vulkan() {
        use std::sync::atomic::Ordering::Relaxed;
        with_q35_vulkan(|vk, run| {
            let first = Q35_FIRST;
            let be = Hooked(RefuseKv {
                vk,
                refuse: false.into(),
                refused: 0.into(),
                fail_copy_at: 0.into(),
                copies: 0.into(),
            });
            let mut slot = None;
            run(&be, &first, 2, &mut slot, None, None);
            let kv = slot.as_ref().expect("slot initialized");
            assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
            let then = [&kv.cached[..], &[5]].concat();
            let mut fresh = Vec::new();
            run(vk, &then, 1, &mut None, None, Some(&mut fresh));

            // An identical resend resumes from the boundary snapshot; fail its SECOND copy, so
            // the first layer buffer is already restored when the error comes back.
            be.copies.store(0, Relaxed);
            be.fail_copy_at.store(2, Relaxed);
            let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(&be, &first, 1, &mut slot, None, None)
            }));
            be.fail_copy_at.store(0, Relaxed);
            let msg = failed
                .expect_err("the resume did not fail")
                .downcast::<String>()
                .map(|m| *m)
                .unwrap_or_default();
            assert!(msg.contains("test: device copy failed"), "{msg}");

            let mut after = Vec::new();
            let (_, stats) = run(&be, &then, 1, &mut slot, None, Some(&mut after));
            assert_eq!(
                stats.n_cached, 0,
                "the state after a failed resume was reused"
            );
            assert_eq!(after, fresh);
        });
    }

    /// Vulkan hooks (run as [`Hooked`], which says what reaches the device) reporting `max_chain`
    /// as the decode chain whatever the device's own, and counting each `execute_chain` call in
    /// `chains`. `run_steps` decides what a chain does: 0 declines it (no step runs), and `k` runs
    /// the first `k` of the `n` steps asked for on the device and returns their ids, counting in
    /// `cut` each call that returned fewer than `n`.
    struct ChainProbe<'a> {
        vk: &'a infr_vulkan::VulkanBackend,
        max_chain: usize,
        run_steps: usize,
        chains: std::sync::atomic::AtomicUsize,
        cut: std::sync::atomic::AtomicUsize,
    }

    impl<'a> ChainProbe<'a> {
        fn new(
            vk: &'a infr_vulkan::VulkanBackend,
            max_chain: usize,
            run_steps: usize,
        ) -> Hooked<Self> {
            Hooked(Self {
                vk,
                max_chain,
                run_steps,
                chains: 0.into(),
                cut: 0.into(),
            })
        }
    }

    impl VkHooks for ChainProbe<'_> {
        fn vk(&self) -> &infr_vulkan::VulkanBackend {
            self.vk
        }
        fn execute_chain(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
            n: usize,
        ) -> infr_core::error::Result<Option<Vec<u32>>> {
            use std::sync::atomic::Ordering::Relaxed;
            self.chains.fetch_add(1, Relaxed);
            if self.run_steps == 0 {
                return Ok(None);
            }
            let ids = self
                .vk
                .execute_chain(plan, bindings, n.min(self.run_steps))?;
            if ids.as_ref().is_some_and(|ids| ids.len() < n) {
                self.cut.fetch_add(1, Relaxed);
            }
            Ok(ids)
        }
        fn max_decode_chain(&self) -> usize {
            self.max_chain
        }
    }

    /// How many tokens each run of the chain-draw tests decodes.
    const CHAIN_DRAW_TOKENS: usize = 32;
    /// The seed those runs sample with.
    const CHAIN_DRAW_SEED: u64 = 123_456_789;
    /// The slot those runs open, with room for [`Q35_FIRST`] and every decoded token.
    const CHAIN_DRAW_CTX: usize = 64;

    /// [`with_vulkan_run`] on the synthetic llama, sampled on the device: temperature with a
    /// `top_k` inside the vocabulary (`gpu_sample`), seeded with `seed`, EOS ignored so each run
    /// decodes [`CHAIN_DRAW_TOKENS`]. The embedding table is f16, a dtype the device-side gather
    /// reads, which a decode chain needs. A dense model takes no prefill-boundary snapshot, so a
    /// run that chains and one that does not do the same work outside the chain. `body` gets the
    /// device and a decode of [`Q35_FIRST`] on a fresh slot through the backend it is handed.
    fn with_sampled_llama_vulkan(
        vk: &infr_vulkan::VulkanBackend,
        seed: u64,
        body: impl FnOnce(
            &infr_vulkan::VulkanBackend,
            &dyn Fn(&dyn infr_core::backend::Backend) -> (Vec<u32>, crate::GenStats),
        ),
    ) {
        let mut ec = EngineConfig::default();
        ec.sampling.temp = 0.8;
        ec.sampling.top_k = 8;
        ec.sampling.seed = Some(seed);
        ec.sampling.ignore_eos = true;
        let mut model = llama_gguf("llama", None);
        let embd = model
            .tensors
            .iter_mut()
            .find(|t| t.name == "token_embd.weight")
            .expect("the embedding table");
        embd.fill = Fill::ExactF16(embd.values());
        with_vulkan_run(
            vk,
            "llama-chain-draws",
            &model,
            ec,
            CHAIN_DRAW_CTX,
            |_| {},
            |vk, run| {
                body(vk, &|be| {
                    run(be, &Q35_FIRST, CHAIN_DRAW_TOKENS, &mut None, None, None)
                })
            },
        );
    }

    /// A decode chain the backend declines runs no step, so it spends no sampling draw: with a
    /// fixed seed, a run whose every chain is declined samples the same tokens as one that never
    /// chains. The wrapper declines without touching the device, so any Vulkan device runs it.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_declined_chain_spends_no_draws() {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let mut reference = Vec::new();
        with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
            let per_token = ChainProbe::new(vk, 1, 0);
            let (want, _) = decode(&per_token);
            assert_eq!(per_token.chains.load(Relaxed), 0, "the reference chained");
            assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

            let declining = ChainProbe::new(vk, 8, 0);
            let (got, stats) = decode(&declining);
            assert!(declining.chains.load(Relaxed) > 0, "no chain was attempted");
            assert_eq!(stats.n_chained, 0);
            assert_eq!(got, want, "a declined chain moved the sampling stream");
            reference = want;
        });
        // The tokens depend on the draws at all, so the comparison above can fail.
        with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED + 1, |vk, decode| {
            let per_token = ChainProbe::new(vk, 1, 0);
            let (other, _) = decode(&per_token);
            assert_ne!(other, reference, "another seed sampled the same tokens");
        });
    }

    /// A decode chain that returns fewer ids than asked spends the draws of the steps it ran and
    /// no more: with a fixed seed, a run whose chains each stop after a few steps samples the same
    /// tokens as one that never chains. The chain runs on the device, so this needs one whose own
    /// decode chain is at least 2 (a discrete GPU); it skips elsewhere.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_chain_cut_short_spends_only_the_draws_it_ran() {
        use std::io::Write;
        use std::sync::atomic::Ordering::Relaxed;
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        let chain = infr_core::backend::Backend::max_decode_chain(&vk);
        if chain < 2 {
            let name = infr_core::backend::Backend::capabilities(&vk).name;
            let _ = writeln!(
                std::io::stderr().lock(),
                "skip: {name} runs a decode chain of {chain}, so no chain runs on the device"
            );
            return;
        }
        with_sampled_llama_vulkan(&vk, CHAIN_DRAW_SEED, |vk, decode| {
            let per_token = ChainProbe::new(vk, 1, 0);
            let (want, _) = decode(&per_token);
            assert_eq!(want.len(), CHAIN_DRAW_TOKENS);

            let short = ChainProbe::new(vk, 8, 3);
            let (got, stats) = decode(&short);
            assert!(stats.n_chained > 0, "no chain ran on the device");
            assert!(short.cut.load(Relaxed) > 0, "no chain returned early");
            assert_eq!(got, want, "a chain cut short moved the sampling stream");
        });
    }

    /// The slot the LFM3 ring tests open: a prefill chunk short enough that the window layer's
    /// ring holds fewer rows than the slot, so a long turn wraps it.
    const LFM3_RING_CTX: usize = 256;
    const LFM3_RING_UBATCH: usize = 16;

    /// [`with_chain_vulkan`] on the synthetic LFM3 with [`LFM3_RING_UBATCH`]-row chunks, EOS
    /// ignored so a turn decodes all it is asked to; `body` also gets the config and the window
    /// layer's ring rows. The embedding table is f16, a dtype the device-side gather reads: a
    /// decode chain needs that gather, and the f32 table would leave the decode per token.
    fn with_lfm3_ring_vulkan(
        body: impl FnOnce(&infr_vulkan::VulkanBackend, &Q35Run<'_>, &Config, usize),
    ) {
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(LFM3_RING_UBATCH);
        ec.sampling.ignore_eos = true;
        let checked = std::cell::Cell::new(None);
        let mut model = lfm3_gguf();
        let embd = model
            .tensors
            .iter_mut()
            .find(|t| t.name == "token_embd.weight")
            .expect("the embedding table");
        embd.fill = Fill::ExactF16(embd.values());
        with_chain_vulkan(
            "lfm3-ring-chain",
            &model,
            ec,
            LFM3_RING_CTX,
            |cfg| {
                assert!(cfg.is_shortconv_layer(0) && cfg.is_swa_layer(1));
                checked.set(Some(cfg.clone()));
            },
            |vk, run| {
                let cfg = checked.take().expect("the config was checked");
                let rows = crate::seam::kv_rows_at(
                    &cfg,
                    1,
                    LFM3_RING_CTX,
                    true,
                    LFM3_RING_UBATCH,
                    infr_core::backend::Backend::kv_row_align(vk),
                );
                assert!(
                    rows < LFM3_RING_CTX,
                    "the window ring must be shorter than the slot"
                );
                body(vk, run, &cfg, rows)
            },
        );
    }

    /// LFM3 resumes from the prefill-boundary snapshot with a window ring that has wrapped: the
    /// short convolution's history comes back from the snapshot, the window layer reads ring rows
    /// the stopped chain left intact, and the turn lands on a slot that ran the same rows without
    /// the overrun.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn lfm3_chain_stopped_early_resumes_past_the_window_vulkan() {
        with_lfm3_ring_vulkan(|vk, run, _, ring_rows| {
            let first: Vec<u32> = (0..100u32)
                .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
                .collect();
            let second = [&first[..], &[7, 2]].concat();
            let reference = q35_boundary_reference(vk, run, &first, &second);

            let mut slot = None;
            let req = crate::sampling::RequestCtx::new(Default::default());
            run(vk, &first, 6, &mut slot, Some(&req), None);
            let kv = slot.as_ref().expect("slot initialized");
            assert!(
                kv.kv_ring && kv.written_end > ring_rows,
                "the first turn must wrap the window ring (written to {}, {ring_rows} rows)",
                kv.written_end
            );
            assert!(
                kv.written_end > kv.cached.len(),
                "the chain did not run past the stop, so this test checks nothing"
            );

            let mut after = Vec::new();
            let (_, stats) = run(vk, &second, 1, &mut slot, None, Some(&mut after));
            assert_eq!(
                stats.n_cached,
                first.len() - 1,
                "the next turn did not resume from the prefill-boundary snapshot"
            );
            assert_eq!(reference.len(), Q35_VOCAB);
            assert_eq!(
                after, reference,
                "resuming past the window diverged from a slot without the overrun"
            );
        });
    }

    /// A snapshot is not resumed from once a later turn has recycled the ring rows its next
    /// token's window reads: a long reply wraps the ring past the snapshot point, and a prompt
    /// that diverges inside that reply must prefill from zero, matching a fresh slot.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn lfm3_snapshot_behind_a_recycled_ring_is_not_resumed_vulkan() {
        with_lfm3_ring_vulkan(|vk, run, cfg, ring_rows| {
            let first: Vec<u32> = (0..100u32)
                .map(|i| (i * 7 + 3) % Q35_VOCAB as u32)
                .collect();
            let mut slot = None;
            run(vk, &first, 70, &mut slot, None, None);
            let kv = slot.as_ref().expect("slot initialized");
            assert_eq!(kv.written_end, kv.cached.len(), "the turn ended cleanly");
            assert_eq!(
                crate::seam::weights::delta_snapshot_len(&kv.mtp_delta_ckpt),
                Some(first.len() - 1),
                "no prefill-boundary snapshot was taken, so this test checks nothing"
            );
            // The snapshot sits at `first.len() - 1`; its next token's window reaches back
            // `swa_window` positions, which the reply has overwritten once it ran a ring past them.
            let resume = first.len() - 1;
            assert!(
                kv.written_end - ring_rows > resume - cfg.swa_window,
                "the reply (to {}) did not recycle the snapshot's window rows ({ring_rows} rows)",
                kv.written_end
            );
            let then = [&first[..], &[5]].concat();
            assert_ne!(
                kv.cached.get(first.len()),
                Some(&5),
                "`then` must diverge from the reply"
            );
            let mut fresh = Vec::new();
            run(vk, &then, 1, &mut None, None, Some(&mut fresh));

            let mut after = Vec::new();
            let (_, stats) = run(vk, &then, 1, &mut slot, None, Some(&mut after));
            assert_eq!(
                stats.n_cached, 0,
                "resumed from a snapshot whose window rows the ring had recycled"
            );
            assert_eq!(after, fresh);
        });
    }

    /// A one-layer `llama` (or `llama4`) model, every tensor f32, with `rope_freqs.weight` set to
    /// `rope_freqs` when given. The llama4 variant routes four experts but interleaves them every
    /// second layer, so its only layer is a dense ROPE layer (`no_rope_layer_step` 4 makes layer 3
    /// the first NoPE one) and needs no expert banks.
    /// `crate::seam::weight_upload_units` groups a layer's q/k/v projections, and its gate/up
    /// projections, into one unit each exactly where the runner uploads them concatenated, and
    /// leaves every tensor its own unit where it does not. The synthetic llama's q/k/v are made
    /// q8_0 so the q/k/v concatenation applies at all (it needs a native quantized dtype); neither
    /// cached GPU model takes either concatenation.
    #[test]
    fn weight_upload_units_follow_the_runner_concatenations() {
        use infr_core::WeightSource;
        let mut model = llama_gguf("llama", None);
        for t in &mut model.tensors {
            if ["attn_q", "attn_k", "attn_v"]
                .iter()
                .any(|p| t.name == format!("blk.0.{p}.weight"))
            {
                t.fill = Fill::Quant(infr_core::DType::Q8_0);
            }
        }
        let (g, cfg) = open_synthetic("weight-upload-units", &model);
        let ec = EngineConfig::default();
        let bytes = |name: &str| {
            let t = g
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{name} is in the model"));
            crate::weights::tensor_resident_bytes(t.dtype, t.shape.iter().product(), t.nbytes)
        };
        let mut every: Vec<u64> = g.tensors().iter().map(|t| bytes(&t.name)).collect();
        every.sort_unstable();
        let sorted = |mut v: Vec<u64>| {
            v.sort_unstable();
            v
        };

        // A backend without combined weights: no concatenation, one unit per tensor.
        assert!(!super::fuse_qkv_decision(false, &g, &cfg, &ec));
        assert_eq!(
            sorted(crate::seam::weight_upload_units(
                &g,
                &cfg,
                &ec,
                false,
                infr_core::Exl3Weights::Refused
            )),
            every
        );

        // With them, both concatenations apply to this model.
        assert!(super::fuse_qkv_decision(true, &g, &cfg, &ec));
        assert!(super::fuse_gu_decision(true, &g, &cfg));
        let qkv: u64 = ["attn_q", "attn_k", "attn_v"]
            .iter()
            .map(|p| bytes(&format!("blk.0.{p}.weight")))
            .sum();
        let gu = bytes("blk.0.ffn_gate.weight") + bytes("blk.0.ffn_up.weight");
        let mut expect: Vec<u64> = g
            .tensors()
            .iter()
            .filter(|t| {
                !["attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"]
                    .iter()
                    .any(|p| t.name == format!("blk.0.{p}.weight"))
            })
            .map(|t| bytes(&t.name))
            .chain([qkv, gu])
            .collect();
        expect.sort_unstable();
        assert_eq!(
            sorted(crate::seam::weight_upload_units(
                &g,
                &cfg,
                &ec,
                true,
                infr_core::Exl3Weights::Refused
            )),
            expect
        );

        // `kernels.qkv_fuse` off keeps q/k/v apart and still joins gate/up.
        let mut no_qkv = EngineConfig::default();
        no_qkv.kernels.qkv_fuse = false;
        let mut expect: Vec<u64> = g
            .tensors()
            .iter()
            .filter(|t| {
                !["ffn_gate", "ffn_up"]
                    .iter()
                    .any(|p| t.name == format!("blk.0.{p}.weight"))
            })
            .map(|t| bytes(&t.name))
            .chain([gu])
            .collect();
        expect.sort_unstable();
        assert_eq!(
            sorted(crate::seam::weight_upload_units(
                &g,
                &cfg,
                &no_qkv,
                true,
                infr_core::Exl3Weights::Refused
            )),
            expect
        );
    }

    fn llama_gguf(arch: &str, rope_freqs: Option<Vec<f32>>) -> SyntheticModel {
        let hd = Q35_NE / 2;
        let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
        let mut tensors = vec![
            t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
            t("output_norm.weight", vec![Q35_NE], 1.0),
            t("output.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
        ];
        for (name, shape, base) in [
            ("attn_norm", vec![Q35_NE], 1.0),
            ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_output", vec![2 * hd, Q35_NE], 0.0),
            ("ffn_norm", vec![Q35_NE], 1.0),
            ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.0.{name}.weight"), shape, base));
        }
        let k = |key: &str, v: usize| (format!("{arch}.{key}"), v);
        let mut u32_keys = vec![
            k("block_count", 1),
            k("context_length", 256),
            k("embedding_length", Q35_NE),
            k("feed_forward_length", Q35_NFF),
            k("attention.head_count", 2),
            k("attention.head_count_kv", 2),
            k("rope.dimension_count", hd),
            ("tokenizer.ggml.eos_token_id".to_string(), Q35_VOCAB - 1),
        ];
        if arch == "llama4" {
            u32_keys.extend([
                k("expert_count", 4),
                k("expert_used_count", 1),
                k("expert_feed_forward_length", Q35_NFF),
                k("interleave_moe_layer_step", 2),
            ]);
        }
        let mut model = synthetic_gguf(arch, &u32_keys, &tensors, &[]);
        if let Some(ff) = rope_freqs {
            model.tensors.push(TensorSpec::new(
                "rope_freqs.weight".to_string(),
                vec![ff.len()],
                Fill::Exact(ff),
            ));
        }
        model
    }

    /// qwen2's f16 q/k/v biases run as their f32 values: `wload` widens them before the q/k row
    /// permute `permute_qk_neox` applies, which moves f32 rows (an f16 bias once made it index past
    /// the buffer). Both the decode and the prefill graph's logits are bit-identical to the same
    /// file holding the biases in f32, and differ from the file with zero biases, so the biases
    /// reach the logits at all.
    #[test]
    fn f16_qkv_biases_under_the_qwen2_permute_run_as_their_f32_values() {
        let with_biases = |f16: bool, scale: f32| {
            let mut m = llama_gguf("qwen2", None);
            for (i, name) in ["attn_q", "attn_k", "attn_v"].into_iter().enumerate() {
                let v: Vec<f32> = (0..Q35_NE)
                    .map(|j| scale * (((j * 5 + i) % 9) as f32 / 8.0 - 0.5))
                    .collect();
                let fill = if f16 {
                    Fill::ExactF16(v)
                } else {
                    Fill::Exact(v)
                };
                m.tensors.push(TensorSpec::new(
                    format!("blk.0.{name}.bias"),
                    vec![Q35_NE],
                    fill,
                ));
            }
            m
        };
        let (cfg, a) = q35_cpu_logits("qwen2-bias-f16", &with_biases(true, 1.0));
        assert!(
            cfg.permute_qk_neox && cfg.qkv_bias,
            "the qwen2 bias path ran"
        );
        let (_, b) = q35_cpu_logits("qwen2-bias-f32", &with_biases(false, 1.0));
        let (_, zero) = q35_cpu_logits("qwen2-bias-zero", &with_biases(true, 0.0));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "f16 biases run as their f32 values");
        assert_ne!(bits(&a), bits(&zero), "the biases reach the logits");
    }

    /// The tokens a CPU generation of the one-layer synthetic llama emits for `prompt` under
    /// `sampling` — the serve path's request scope, through the real decode loop and its
    /// device-sampling gates (the CPU backend runs `Op::Argmax` and `Op::Sample` as a GPU does).
    fn llama_tokens(
        g: &Gguf,
        cfg: &Config,
        prompt: &[u32],
        sampling: crate::sampling::RequestSampling,
    ) -> Vec<u32> {
        let req = crate::sampling::RequestCtx::new(sampling);
        llama_run(g, cfg, prompt, &req, &mut None, true).expect("synthetic generation")
    }

    /// [`llama_tokens`] under a whole request, on a caller-held slot, stopping at EOS unless
    /// `ignore_eos`.
    fn llama_run(
        g: &Gguf,
        cfg: &Config,
        prompt: &[u32],
        req: &crate::sampling::RequestCtx,
        state: &mut Option<SeamKv>,
        ignore_eos: bool,
    ) -> anyhow::Result<Vec<u32>> {
        let cpu = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();
        let mut ec = EngineConfig::default();
        ec.sampling.ignore_eos = ignore_eos;
        let (out, _) = super::generate_dense_backend(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            g,
            cfg,
            &ec,
            TokenEmbd::new(&embd, g, cfg),
            None,
            prompt,
            LLAMA_GEN,
            |_| {},
            state,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(req),
        )?;
        Ok(out)
    }

    /// Tokens [`llama_tokens`] generates.
    const LLAMA_GEN: usize = 8;

    /// **A decode feed is what the decode feeds, whatever the model samples** (`infr bench`'s
    /// llama-bench workload). The slot records what was fed: the prompt, then the feed, and not
    /// one sampled token. Each sampled token is the model's greedy answer to the fed sequence
    /// before it, so the feed reached the forward and did not only overwrite a record. A feed
    /// shorter than the decode is refused.
    #[test]
    fn a_decode_feed_replaces_the_sampled_tokens() {
        let (g, cfg) = open_synthetic("decode-feed", &llama_gguf("llama", None));
        let prompt = [3u32, 1, 4, 1, 5];
        let greedy = || crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        };
        let plain = llama_tokens(&g, &cfg, &prompt, greedy());
        // Differs from what the model samples at every step.
        let feed: Vec<u32> = plain.iter().map(|&t| (t + 7) % Q35_VOCAB as u32).collect();
        let req = crate::sampling::RequestCtx::new(greedy()).with_decode_feed(feed.clone());
        let mut slot = None;
        let out = llama_run(&g, &cfg, &prompt, &req, &mut slot, true).expect("fed generation");
        assert_eq!(out.len(), LLAMA_GEN);
        let kv = slot.as_ref().expect("slot initialized");
        assert_eq!(
            kv.cached,
            [&prompt[..], &feed[..LLAMA_GEN - 1]].concat(),
            "the decode fed something other than its feed"
        );
        for i in 0..LLAMA_GEN {
            let seen = [&prompt[..], &feed[..i]].concat();
            assert_eq!(
                out[i],
                llama_tokens(&g, &cfg, &seen, greedy())[0],
                "step {i} did not answer the fed sequence"
            );
        }
        // A decode of LLAMA_GEN tokens feeds LLAMA_GEN - 1 ids: that many run, one fewer is
        // refused.
        let exact = crate::sampling::RequestCtx::new(greedy())
            .with_decode_feed(feed[..LLAMA_GEN - 1].to_vec());
        let again = llama_run(&g, &cfg, &prompt, &exact, &mut None, true).expect("exact feed");
        assert_eq!(again, out);
        let short = crate::sampling::RequestCtx::new(greedy())
            .with_decode_feed(feed[..LLAMA_GEN - 2].to_vec());
        let err = llama_run(&g, &cfg, &prompt, &short, &mut None, true).unwrap_err();
        assert!(err.to_string().contains("decode feed holds 6 ids"), "{err}");
    }

    /// **A fed decode runs its whole length when the model samples EOS**: its sampled tokens are
    /// never fed, so an EOS among them ends nothing, even with `ignore_eos` off. `logit_bias`
    /// makes EOS the greedy token at every step; the same request without a feed stops at once.
    #[test]
    fn a_fed_decode_does_not_stop_at_eos() {
        let (g, cfg) = open_synthetic("decode-feed-eos", &llama_gguf("llama", None));
        let prompt = [3u32, 1, 4, 1, 5];
        let eos = cfg.eos;
        let eos_always = || crate::sampling::RequestSampling {
            temp: Some(0.0),
            logit_bias: vec![(eos, 100.0)],
            ..Default::default()
        };
        let plain = crate::sampling::RequestCtx::new(eos_always());
        let stopped = llama_run(&g, &cfg, &prompt, &plain, &mut None, false).expect("plain");
        assert_eq!(stopped, [eos], "the unfed decode did not stop at EOS");
        let feed: Vec<u32> = (0..LLAMA_GEN as u32).collect();
        let fed = crate::sampling::RequestCtx::new(eos_always()).with_decode_feed(feed);
        let out = llama_run(&g, &cfg, &prompt, &fed, &mut None, false).expect("fed");
        assert_eq!(
            out, [eos; LLAMA_GEN],
            "the fed decode stopped at a sampled EOS"
        );
    }

    /// A feed the decode loop cannot honour is refused up front: under a grammar, short of the
    /// `max_new - 1` ids it feeds, or out of the vocabulary.
    #[test]
    fn a_decode_feed_it_cannot_honour_is_refused() {
        let feed = [1u32, 2, 3];
        assert!(super::check_decode_feed(&feed, false, 4, 16).is_ok());
        assert!(super::check_decode_feed(&feed, false, 0, 16).is_ok());
        let err = super::check_decode_feed(&feed, true, 4, 16).unwrap_err();
        assert!(err.to_string().contains("grammar"), "{err}");
        let err = super::check_decode_feed(&feed, false, 5, 16).unwrap_err();
        assert!(err.to_string().contains("fewer than the 4"), "{err}");
        assert!(super::check_decode_feed(&feed, false, 4, 3).is_err());
    }

    /// **`logit_bias` takes the sequence off device sampling.** Greedy decode would otherwise run
    /// `Op::Argmax` and never download the row the bias patches, so the bias would be silently
    /// ignored: the banned greedy token would still come out, and a forced token would not. The
    /// observable is the token stream itself.
    #[test]
    fn logit_bias_reaches_a_device_sampled_decode() {
        let (g, cfg) = open_synthetic("logit-bias", &llama_gguf("llama", None));
        let prompt = [3u32, 1, 4, 1, 5];
        let greedy = || crate::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        };
        let plain = llama_tokens(&g, &cfg, &prompt, greedy());
        assert_eq!(plain.len(), LLAMA_GEN);
        let first = plain[0];
        let banned = llama_tokens(
            &g,
            &cfg,
            &prompt,
            crate::sampling::RequestSampling {
                logit_bias: vec![(first, -100.0)],
                ..greedy()
            },
        );
        assert!(
            !banned.contains(&first),
            "token {first} was banned and still generated: {banned:?}"
        );
        let target = (first + 1) % Q35_VOCAB as u32;
        let forced = llama_tokens(
            &g,
            &cfg,
            &prompt,
            crate::sampling::RequestSampling {
                logit_bias: vec![(target, 100.0)],
                ..greedy()
            },
        );
        assert_eq!(
            forced, [target; LLAMA_GEN],
            "+100 did not force token {target}"
        );
    }

    /// **`min_p` takes the sequence off device sampling**, which has no min-p cut. At temperature
    /// 1.5 with top-k 8 (inside `Op::Sample`'s bound) the seeded run draws something other than
    /// greedy; `min_p` 1 leaves only the top token, so the same request with it must reproduce
    /// greedy exactly — it cannot if the device sampler drew the tokens.
    #[test]
    fn min_p_reaches_a_device_sampled_decode() {
        let (g, cfg) = open_synthetic("min-p", &llama_gguf("llama", None));
        let prompt = [3u32, 1, 4, 1, 5];
        let greedy = llama_tokens(
            &g,
            &cfg,
            &prompt,
            crate::sampling::RequestSampling {
                temp: Some(0.0),
                ..Default::default()
            },
        );
        let sampled = |min_p| {
            llama_tokens(
                &g,
                &cfg,
                &prompt,
                crate::sampling::RequestSampling {
                    temp: Some(1.5),
                    top_k: Some(8),
                    top_p: Some(1.0),
                    seed: Some(11),
                    min_p,
                    ..Default::default()
                },
            )
        };
        assert_ne!(
            sampled(None),
            greedy,
            "this seed samples greedy anyway, so the test checks nothing"
        );
        assert_eq!(
            sampled(Some(1.0)),
            greedy,
            "min_p 1 did not reach the sampler"
        );
    }

    /// q/k/v projection biases are added on any arch whose reference builds through `build_qkv`,
    /// not only on qwen2 (`config::qkv_projection_biases`). On the llama-shaped `ernie4_5` fixture:
    /// zero biases must leave the logits exactly where the bias-free file puts them (the path is
    /// on and adds nothing), and nonzero ones must move them (the path is on and adds them).
    #[test]
    fn qkv_biases_are_added_on_a_non_qwen2_arch() {
        let prompt: Vec<u32> = (0..6u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let cpu = infr_cpu::CpuBackend::new();
        let width = Q35_NE; // two heads of `Q35_NE / 2`, as `llama_gguf` builds q, k and v
        let with_biases = |value: &dyn Fn(usize) -> f32| {
            let mut m = llama_gguf("ernie4_5", None);
            for proj in ["attn_q", "attn_k", "attn_v"] {
                m.tensors.push(TensorSpec::new(
                    format!("blk.0.{proj}.bias"),
                    vec![width],
                    Fill::Exact((0..width).map(value).collect()),
                ));
            }
            m
        };
        let logits = |tag: &str, m: &SyntheticModel| {
            let (g, cfg) = open_synthetic(tag, m);
            let l = fresh_logits(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &EngineConfig::default(),
                &prompt,
            );
            (cfg.qkv_bias, l)
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        let (on, plain) = logits("qkvb-none", &llama_gguf("ernie4_5", None));
        assert!(!on, "a file without biases must not turn the bias path on");
        let (on, zero) = logits("qkvb-zero", &with_biases(&|_| 0.0));
        assert!(
            on,
            "a file carrying all three biases must turn the bias path on"
        );
        assert_eq!(max_diff(&zero, &plain), 0.0, "zero biases moved the logits");
        let (_, biased) = logits("qkvb-set", &with_biases(&|i| ((i % 7) as f32 - 3.0) * 0.25));
        let moved = max_diff(&biased, &plain);
        assert!(
            moved > 1e-3,
            "nonzero biases left the logits in place ({moved})"
        );
    }

    /// The last prompt token's logits for `prompt` on `be`, from a fresh slot.
    fn fresh_logits(
        be: &dyn infr_core::backend::Backend,
        bind: &super::BindWeight<'_>,
        g: &Gguf,
        cfg: &Config,
        ec: &EngineConfig,
        prompt: &[u32],
    ) -> Vec<f32> {
        let embd = std::sync::OnceLock::new();
        let mut logits = Vec::new();
        super::generate_dense_backend(
            be,
            bind,
            g,
            cfg,
            ec,
            TokenEmbd::new(&embd, g, cfg),
            None,
            prompt,
            1,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            Some(&mut logits),
            None,
            None,
            None,
        )
        .expect("synthetic generation");
        logits
    }

    /// Llama 3.1's `rope_scaling.factor` — the divisor its converter gives the low-frequency pairs.
    const LLAMA31_ROPE_FACTOR: f32 = 8.0;

    /// One factor per rope pair of `llama_gguf`'s head: the high-frequency half unscaled, the
    /// low-frequency half at [`LLAMA31_ROPE_FACTOR`] — llama3's profile in miniature.
    fn llama3_style_rope_freqs() -> Vec<f32> {
        let pairs = Q35_NE / 4;
        (0..pairs)
            .map(|p| {
                if p < pairs / 2 {
                    1.0
                } else {
                    LLAMA31_ROPE_FACTOR
                }
            })
            .collect()
    }

    /// llama and llama4 divide their rope angles by `rope_freqs.weight` (llama.cpp's
    /// `get_rope_factors` → `ggml_rope_ext`): a file carrying non-trivial factors must not score
    /// like one without them, and all-ones factors must be the identity, bit for bit.
    #[test]
    fn llama_family_applies_rope_freqs() {
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let be = infr_cpu::CpuBackend::new();
        let ec = EngineConfig::default();
        for arch in ["llama", "llama4"] {
            let run = |tag: &str, ff: Option<Vec<f32>>| {
                let (g, cfg) = open_synthetic(&format!("{arch}-{tag}"), &llama_gguf(arch, ff));
                assert!(cfg.rope_freq_factors, "{arch} must apply rope_freqs");
                assert!(!cfg.is_nope_layer(0), "{arch}'s only layer must rope");
                fresh_logits(
                    &be,
                    &crate::seam::cpu_upload_bind(&be),
                    &g,
                    &cfg,
                    &ec,
                    &prompt,
                )
            };
            let none = run("none", None);
            let ones = run("ones", Some(vec![1.0; Q35_NE / 4]));
            let scaled = run("scaled", Some(llama3_style_rope_freqs()));
            assert_eq!(none.len(), Q35_VOCAB);
            assert_eq!(ones, none, "{arch}: all-ones rope_freqs moved the logits");
            let moved = scaled
                .iter()
                .zip(&none)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                moved > 1e-3,
                "{arch}: rope_freqs.weight was ignored (logits moved by {moved})"
            );
        }
    }

    /// The one-layer synthetic qwen3 (`llama_gguf`'s shapes plus the per-head q/k norms), with
    /// its q-norm weights multiplied by `q_norm_gain` and, when `yarn` is `Some((orig_ctx,
    /// attn_factor))`, declaring YaRN: factor 4 over `orig_ctx`.
    fn qwen3_gguf(yarn: Option<(u32, f32)>, q_norm_gain: f32) -> SyntheticModel {
        let mut model = llama_gguf("qwen3", None);
        for (name, gain) in [("attn_q_norm", q_norm_gain), ("attn_k_norm", 1.0)] {
            let v = q35_values(Q35_NE / 2, name.len() as u64, 1.0);
            model.tensors.push(TensorSpec::new(
                format!("blk.0.{name}.weight"),
                vec![Q35_NE / 2],
                Fill::Exact(v.into_iter().map(|x| x * gain).collect()),
            ));
        }
        if let Some((orig_ctx, attn_factor)) = yarn {
            model.meta.extend([
                (
                    "qwen3.rope.scaling.type".to_string(),
                    Meta::Str("yarn".into()),
                ),
                ("qwen3.rope.scaling.factor".to_string(), Meta::F32(4.0)),
                (
                    "qwen3.rope.scaling.original_context_length".to_string(),
                    Meta::U32(orig_ctx),
                ),
                (
                    "qwen3.rope.scaling.attn_factor".to_string(),
                    Meta::F32(attn_factor),
                ),
            ]);
        }
        model
    }

    /// A qwen3 file declaring YaRN runs both halves of llama.cpp's `rope_yarn`:
    ///
    /// - **The ramp**: with an original context short enough that most pairs sit past it, the
    ///   logits move from those of the same file whose ramp is inactive (below).
    /// - **The magnitude**: with an original context so long that every pair sits below the ramp
    ///   (every divisor exactly 1), only `mscale = 1 + 0.1·ln 4` is left, on both q and k; rope
    ///   being linear that is `mscale²` on the score, which scaling the q-norm weights by
    ///   `mscale²` on the unscaled model reproduces, so the two agree to f32 rounding, and
    ///   neither agrees with the unscaled model.
    #[test]
    fn qwen3_yarn_applies_the_ramp_and_the_magnitude() {
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let be = infr_cpu::CpuBackend::new();
        let ec = EngineConfig::default();
        let run = |tag: &str, model: &SyntheticModel| {
            let (g, cfg) = open_synthetic(&format!("qwen3-yarn-{tag}"), model);
            let logits = fresh_logits(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                &prompt,
            );
            (cfg, logits)
        };
        let moved = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        let (plain_cfg, plain) = run("plain", &qwen3_gguf(None, 1.0));
        assert!(plain_cfg.yarn_rope_divisors().is_none() && plain_cfg.yarn_score_gain() == 1.0);

        let (ramp_cfg, ramp) = run("ramp", &qwen3_gguf(Some((32, 1.0)), 1.0));
        let divisors = ramp_cfg
            .yarn_rope_divisors()
            .expect("a YaRN file has divisors");
        assert_eq!(divisors.len(), Q35_NE / 4);
        assert!(divisors.contains(&4.0), "{divisors:?}");

        let mscale_sq = (1.0 + 0.1 * 4f64.ln()).powi(2);
        let (mag_cfg, mag) = run("mscale", &qwen3_gguf(Some((1_000_000_000, 1.0)), 1.0));
        assert!(
            mag_cfg
                .yarn_rope_divisors()
                .expect("divisors")
                .iter()
                .all(|&d| d == 1.0),
            "the ramp should be inactive on every pair"
        );
        assert!((mag_cfg.yarn_score_gain() as f64 - mscale_sq).abs() <= 1e-6);
        let (_, folded) = run("folded", &qwen3_gguf(None, mscale_sq as f32));
        let span = plain.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(
            moved(&mag, &folded) <= 1e-4 * span,
            "the magnitude is not mscale² on the score: {} apart over logits up to {span}",
            moved(&mag, &folded)
        );
        assert!(
            moved(&mag, &plain) > 1e-3,
            "the YaRN magnitude left the logits where they were"
        );
        // Both runs carry the same magnitude, so what separates them is the ramp alone.
        assert!(
            moved(&ramp, &mag) > 1e-3,
            "the YaRN ramp left the logits where they were"
        );
    }

    /// [`open_synthetic`] with the run-time rope scaling `rope` asks for.
    fn open_synthetic_rope(
        tag: &str,
        model: &SyntheticModel,
        rope: &infr_core::config::RopeCfg,
    ) -> (Gguf, Config) {
        let tmp = TempGguf::write(tag, model);
        let g = Gguf::open(tmp.path()).expect("open synthetic GGUF");
        let cfg = Config::from_gguf_with_rope(&g, rope).expect("synthetic config");
        (g, cfg)
    }

    /// The last prompt token's logits on the CPU for a synthetic file under `rope`.
    fn cpu_logits_under(
        tag: &str,
        model: &SyntheticModel,
        rope: &infr_core::config::RopeCfg,
        edit: impl FnOnce(&mut Config),
    ) -> Vec<f32> {
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let be = infr_cpu::CpuBackend::new();
        let (g, mut cfg) = open_synthetic_rope(tag, model, rope);
        edit(&mut cfg);
        let logits = fresh_logits(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            &prompt,
        );
        logits
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn run_time_yarn(factor: f32, orig_ctx: Option<usize>) -> infr_core::config::RopeCfg {
        infr_core::config::RopeCfg {
            scaling: infr_core::config::RopeScaling::Yarn,
            scale: Some(factor),
            yarn_orig_ctx: orig_ctx,
        }
    }

    /// Run-time YaRN over a qwen3 file with no scaling runs exactly what the same file declaring
    /// that YaRN runs: the same divisors and score gain through the one shared path, so the
    /// logits agree bit for bit on the CPU, for an explicit original context and for the default
    /// (the trained one). Both differ from the file's own rope.
    #[test]
    fn run_time_yarn_is_bit_identical_to_the_file_declaring_it() {
        let none = infr_core::config::RopeCfg::default();
        let plain = cpu_logits_under("rt-yarn-plain", &qwen3_gguf(None, 1.0), &none, |_| {});
        // The default case needs the fixture's trained context to be the original context the
        // declaring file names below (`llama_gguf`'s `context_length`).
        let (_, trained) = open_synthetic("rt-yarn-ctx", &qwen3_gguf(None, 1.0));
        assert_eq!(trained.n_ctx_train, 256);
        for (orig_ctx, requested) in [(32u32, Some(32usize)), (256, None)] {
            let declared = cpu_logits_under(
                &format!("rt-yarn-declared-{orig_ctx}"),
                &qwen3_gguf(Some((orig_ctx, 1.0)), 1.0),
                &none,
                |_| {},
            );
            let opted_in = cpu_logits_under(
                &format!("rt-yarn-opt-in-{orig_ctx}"),
                &qwen3_gguf(None, 1.0),
                &run_time_yarn(4.0, requested),
                |_| {},
            );
            assert_eq!(
                bits(&opted_in),
                bits(&declared),
                "original context {orig_ctx}"
            );
            let moved = opted_in
                .iter()
                .zip(&plain)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                moved > 1e-3,
                "YaRN left the logits where they were ({moved})"
            );
        }
    }

    /// smollm3's NoPE layers rope nothing, so run-time YaRN reaches only its rope layers: on a
    /// model whose only layer ropes the logits move, and on one whose only layer is NoPE they
    /// stay exactly where they were (the divisors are never bound and the score gain is 1 there).
    #[test]
    fn run_time_yarn_on_smollm3_moves_rope_layers_and_leaves_nope_layers_alone() {
        let none = infr_core::config::RopeCfg::default();
        let yarn = run_time_yarn(4.0, Some(32));
        let model = llama_gguf("smollm3", None);
        let nope = |c: &mut Config| c.no_rope_step = 1;

        let plain = cpu_logits_under("rt-smollm3-rope-plain", &model, &none, |_| {});
        let scaled = cpu_logits_under("rt-smollm3-rope-yarn", &model, &yarn, |_| {});
        let moved = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        assert!(moved(&scaled, &plain) > 1e-3, "a rope layer ignored YaRN");

        let plain = cpu_logits_under("rt-smollm3-nope-plain", &model, &none, nope);
        let scaled = cpu_logits_under("rt-smollm3-nope-yarn", &model, &yarn, nope);
        assert_eq!(
            bits(&scaled),
            bits(&plain),
            "YaRN reached a layer that does not rope"
        );
    }

    /// How far the Vulkan logits may sit from the CPU's, as a fraction of the CPU logits' largest
    /// magnitude, for the synthetic llama below.
    const REPLAY_PARITY_TOL: f32 = 1e-2;

    /// Tokens the synthetic Vulkan run decodes: several, so one recording for the whole decode
    /// (replay) and one per decoded token (a plan compiled per token) cannot coincide.
    const MIRROR_TEST_DECODE: usize = 6;

    /// A Vulkan generation of [`MIRROR_TEST_DECODE`] tokens for `prompt` (EOS ignored), through a
    /// fresh backend opened on the environment's device with record-once replay allowed and the
    /// runner's replay mirror bypassed (`REPLAY_MIRROR_BYPASS`). Returns the last prompt token's
    /// logits, how many record-once recordings the backend made, and how many tokens it decoded.
    fn vulkan_logits_past_the_mirror(
        g: &Gguf,
        cfg: &Config,
        prompt: &[u32],
    ) -> Option<(Vec<f32>, u64, usize)> {
        let mut ec = infr_testkit::env_config();
        ec.kernels.vulkan.no_replay = false;
        ec.sampling.ignore_eos = true;
        let vk = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(
            std::sync::Arc::new(ec.clone()),
        ))?;
        eprintln!(
            "vulkan device: {}",
            infr_core::backend::Backend::capabilities(&vk).name
        );
        let _scope = crate::seam::enter_backend_scope(&vk);
        let bind = crate::seam::vulkan_moe_binder(&vk, g, cfg, &ec, true, 64)
            .expect("vulkan weight binder");
        // Cleared on the way out, panic included, so no later test on this thread inherits it.
        struct Bypass;
        impl Drop for Bypass {
            fn drop(&mut self) {
                REPLAY_MIRROR_BYPASS.with(|b| b.set(false));
            }
        }
        REPLAY_MIRROR_BYPASS.with(|b| b.set(true));
        let bypass = Bypass;
        let embd = std::sync::OnceLock::new();
        let mut logits = Vec::new();
        let (_, stats) = super::generate_dense_backend(
            &vk,
            &*bind,
            g,
            cfg,
            &ec,
            TokenEmbd::new(&embd, g, cfg),
            None,
            prompt,
            MIRROR_TEST_DECODE,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            Some(&mut logits),
            None,
            None,
            None,
        )
        .expect("synthetic generation on Vulkan");
        drop(bypass);
        Some((logits, vk.decode_recordings(), stats.n_gen))
    }

    /// B157: the runner builds its decode plan once, at position 0, only for a backend that will
    /// replay it — and it is the BACKEND that says so, after compiling the plan, not the runner's
    /// mirror of the backend's rules. A NoPE layer writes its K through a cast the Vulkan replay
    /// has no kernel for; SmolLM3 shipped with a mirror that did not know that, and its decode ran
    /// the position-0 plan statically: each token wrote its KV to row 0 and attended one row. Here
    /// the mirror is bypassed outright, so only the backend's answer stands between the decode
    /// loop and that plan: the NoPE model must record no replay and still match the CPU. The same
    /// fixture with rope on its layer is the control: its whole decode must run from ONE
    /// recording (a per-token plan would record once per token), and match the CPU too.
    #[test]
    #[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
    fn a_plan_the_backend_will_not_replay_takes_the_per_token_path_vulkan() {
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let cpu = infr_cpu::CpuBackend::new();
        for nope in [false, true] {
            let (g, mut cfg) = open_synthetic(
                &format!("smollm3-nope-{nope}"),
                &llama_gguf("smollm3", None),
            );
            if nope {
                // Every layer NoPE, so the one-layer fixture makes the K write SmolLM3's every
                // fourth layer makes.
                cfg.no_rope_step = 1;
            }
            assert_eq!(cfg.is_nope_layer(0), nope);
            let want = fresh_logits(
                &cpu,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &EngineConfig::default(),
                &prompt,
            );
            let Some((got, recordings, n_gen)) = vulkan_logits_past_the_mirror(&g, &cfg, &prompt)
            else {
                return;
            };
            assert_eq!(
                n_gen, MIRROR_TEST_DECODE,
                "nope={nope}: decoded {n_gen} tokens"
            );
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("nope={nope}: recordings={recordings} max|vk-cpu|={diff} scale={scale}");
            // One recording serves the whole decode when it is replayed; a plan compiled per
            // token would record once per token, and the NoPE graph cannot be recorded at all.
            assert_eq!(
                recordings,
                u64::from(!nope),
                "nope={nope}: {recordings} record-once recording(s) for {n_gen} decoded tokens"
            );
            assert_eq!(got.len(), want.len());
            assert!(
                diff <= REPLAY_PARITY_TOL * scale,
                "nope={nope}: Vulkan logits differ from the CPU's by {diff} (scale {scale})"
            );
        }
    }

    /// The CPU backend, noting the usage each buffer it hands out was allocated with and whether
    /// the host has written it, and every download.
    struct HostReadAudit {
        cpu: infr_cpu::CpuBackend,
        /// By buffer address: (usage, written by the host).
        bufs: std::sync::Mutex<
            std::collections::HashMap<usize, (infr_core::backend::BufferUsage, bool)>,
        >,
        /// The usage of every downloaded buffer, and whether the host had written it.
        reads: std::sync::Mutex<Vec<(infr_core::backend::BufferUsage, bool)>>,
    }

    fn buf_key(b: &dyn infr_core::backend::Buffer) -> usize {
        b as *const dyn infr_core::backend::Buffer as *const () as usize
    }

    impl HostReadAudit {
        fn new() -> Self {
            Self {
                cpu: infr_cpu::CpuBackend::new(),
                bufs: Default::default(),
                reads: Default::default(),
            }
        }

        fn note(
            &self,
            usage: infr_core::backend::BufferUsage,
            b: infr_core::error::Result<Box<dyn infr_core::backend::Buffer>>,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            let b = b?;
            self.bufs
                .lock()
                .unwrap()
                .insert(buf_key(b.as_ref()), (usage, false));
            Ok(b)
        }
    }

    impl infr_core::backend::Backend for HostReadAudit {
        fn name(&self) -> &str {
            self.cpu.name()
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            self.cpu.capabilities()
        }
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.note(usage, self.cpu.alloc(bytes, usage))
        }
        fn alloc_uninit(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.note(usage, self.cpu.alloc_uninit(bytes, usage))
        }
        fn upload(
            &self,
            dst: &dyn infr_core::backend::Buffer,
            src: &[u8],
        ) -> infr_core::error::Result<()> {
            if let Some(e) = self.bufs.lock().unwrap().get_mut(&buf_key(dst)) {
                e.1 = true;
            }
            self.cpu.upload(dst, src)
        }
        fn download(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &mut [u8],
        ) -> infr_core::error::Result<()> {
            if let Some(&e) = self.bufs.lock().unwrap().get(&buf_key(src)) {
                self.reads.lock().unwrap().push(e);
            }
            self.cpu.download(src, dst)
        }
        fn copy_buffer(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &dyn infr_core::backend::Buffer,
            bytes: usize,
        ) -> infr_core::error::Result<()> {
            self.cpu.copy_buffer(src, dst, bytes)
        }
        fn compile(
            &self,
            graph: &infr_core::graph::Graph,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
            self.cpu.compile(graph)
        }
        fn execute(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
        ) -> infr_core::error::Result<()> {
            self.cpu.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::error::Result<()> {
            self.cpu.sync()
        }
    }

    /// A buffer the GPU writes and only the host reads is allocated `Readback`, not `Staging`:
    /// on a discrete card `Staging` is device-local host-visible memory the host reads uncached
    /// across PCIe, and on an integrated GPU it takes the small device-local host-visible heap.
    /// A `Staging` buffer the host reads is one it also writes (a decode feed). Covers the
    /// verify forward's logits and hidden state, the decode's hidden-state tap and the batched
    /// prefill's logits.
    #[test]
    fn buffers_only_the_host_reads_are_readback() {
        use infr_core::backend::BufferUsage;
        let (g, cfg) = open_synthetic("llama-host-read", &llama_gguf("llama", None));
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        let ec = EngineConfig::default();
        let check = |what: &str, be: HostReadAudit| {
            let reads = be.reads.into_inner().unwrap();
            assert!(
                reads.iter().any(|&(u, _)| u == BufferUsage::Readback),
                "{what}: read nothing back"
            );
            let staged: Vec<_> = reads
                .iter()
                .filter(|&&(u, written)| u == BufferUsage::Staging && !written)
                .collect();
            assert!(
                staged.is_empty(),
                "{what}: {} host read(s) of a Staging buffer the host never wrote",
                staged.len()
            );
        };

        // The verify forward, with its hidden-state output.
        let be = HostReadAudit::new();
        let embd = std::sync::OnceLock::new();
        let (mut logits, mut h) = (Vec::new(), Vec::new());
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            0,
            |_| {},
            &mut None,
            prompt.len() + 2,
            None,
            Some(&mut logits),
            None,
            None,
            Some(&mut h),
            None,
            None,
        )
        .expect("verify forward");
        assert!(!logits.is_empty() && !h.is_empty());
        check("verify", be);

        // A decode step with the hidden-state tap.
        let be = HostReadAudit::new();
        let embd = std::sync::OnceLock::new();
        let (mut logits, mut h) = (Vec::new(), Vec::new());
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            1,
            |_| {},
            &mut None,
            prompt.len() + 2,
            None,
            None,
            None,
            Some(&mut logits),
            Some(&mut h),
            None,
            None,
        )
        .expect("decode with the h tap");
        assert!(!h.is_empty());
        check("decode h tap", be);

        // The batched prefill's logits.
        let be = HostReadAudit::new();
        let embd = std::sync::OnceLock::new();
        let mut tap = super::PrefillTap::default();
        super::generate_dense_backend_bound(
            None,
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            0,
            |_| {},
            &mut None,
            prompt.len() + 2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&mut tap),
            None,
        )
        .expect("prefill with logits");
        assert!(!tap.positions.is_empty());
        assert_eq!(tap.logits.len(), tap.positions.len() * cfg.vocab);
        check("prefill logits", be);
    }

    /// The CPU backend reporting another device class, counting its executes.
    struct ClassedCpu {
        cpu: infr_cpu::CpuBackend,
        integrated: bool,
        executes: std::sync::atomic::AtomicUsize,
    }

    impl infr_core::backend::Backend for ClassedCpu {
        fn name(&self) -> &str {
            self.cpu.name()
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            infr_core::backend::Capabilities {
                integrated: self.integrated,
                compute_units: 2,
                ..self.cpu.capabilities()
            }
        }
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.cpu.alloc(bytes, usage)
        }
        fn alloc_uninit(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.cpu.alloc_uninit(bytes, usage)
        }
        fn upload(
            &self,
            dst: &dyn infr_core::backend::Buffer,
            src: &[u8],
        ) -> infr_core::error::Result<()> {
            self.cpu.upload(dst, src)
        }
        fn download(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &mut [u8],
        ) -> infr_core::error::Result<()> {
            self.cpu.download(src, dst)
        }
        fn copy_buffer(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &dyn infr_core::backend::Buffer,
            bytes: usize,
        ) -> infr_core::error::Result<()> {
            self.cpu.copy_buffer(src, dst, bytes)
        }
        fn compile(
            &self,
            graph: &infr_core::graph::Graph,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
            self.cpu.compile(graph)
        }
        fn execute(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
        ) -> infr_core::error::Result<()> {
            self.executes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.cpu.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::error::Result<()> {
            self.cpu.sync()
        }
    }

    /// The multi-device one-shot sizes its prefill chunk from the backend it runs on, not from the
    /// class of whichever device the process opened first: a backend reporting an integrated
    /// device prefills a prompt longer than the integrated chunk in more steps than one reporting
    /// a discrete device, on the same model and prompt.
    #[test]
    fn multi_device_oneshot_chunks_by_the_backends_class() {
        let (g, cfg) = open_synthetic("llama-chunk-class", &llama_gguf("llama", None));
        let rows = infr_core::integrated_ubatch_rows(2);
        let prompt: Vec<u32> = (0..rows as u32 + 8)
            .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
            .collect();
        let executes = |integrated: bool| {
            let be = ClassedCpu {
                cpu: infr_cpu::CpuBackend::new(),
                integrated,
                executes: 0.into(),
            };
            let embd = std::sync::OnceLock::new();
            crate::seam::run_dense_oneshot(
                &be,
                &crate::seam::cpu_upload_bind(&be.cpu),
                &g,
                &cfg,
                &EngineConfig::default(),
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &prompt,
                1,
                |_| {},
            )
            .expect("synthetic one-shot");
            be.executes.into_inner()
        };
        let (discrete, igpu) = (executes(false), executes(true));
        assert_eq!(
            igpu,
            discrete + 1,
            "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows)",
            prompt.len()
        );
    }

    /// A one-shot of `prompt` on a [`ClassedCpu`] of the given class through the single-device
    /// runner, in the scope `enter_backend_scope` gives it when `scoped`; returns how many
    /// executes it took.
    fn classed_oneshot_executes(
        g: &Gguf,
        cfg: &Config,
        prompt: &[u32],
        integrated: bool,
        scoped: bool,
    ) -> usize {
        let be = ClassedCpu {
            cpu: infr_cpu::CpuBackend::new(),
            integrated,
            executes: 0.into(),
        };
        let _scope = scoped.then(|| crate::seam::enter_backend_scope(&be));
        let embd = std::sync::OnceLock::new();
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.cpu),
            g,
            cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, g, cfg),
            None,
            prompt,
            1,
            |_| {},
            &mut None,
            prompt.len() + 2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("synthetic one-shot");
        be.executes.into_inner()
    }

    /// Two backends of different classes in one process each prefill at their own default chunk,
    /// in either order: each one-shot runs in a scope made for its own backend
    /// (`enter_backend_scope`), where the chunk used to come from whichever Vulkan device the
    /// process opened first.
    #[test]
    fn single_device_oneshot_chunks_by_the_backends_class() {
        let (g, cfg) = open_synthetic("llama-chunk-class-1dev", &llama_gguf("llama", None));
        let rows = infr_core::integrated_ubatch_rows(2);
        let prompt: Vec<u32> = (0..rows as u32 + 8)
            .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
            .collect();
        let run = |integrated| classed_oneshot_executes(&g, &cfg, &prompt, integrated, true);
        let igpu_first = run(true);
        let discrete = run(false);
        let igpu_again = run(true);
        assert_eq!(
            (igpu_first, igpu_again),
            (discrete + 1, discrete + 1),
            "a {}-token prompt takes one more prefill step at the integrated chunk ({rows} rows), \
             whichever class ran first",
            prompt.len()
        );
    }

    /// The runner's check holds an integrated backend to pins made for its class: run on the
    /// process fallback (no scope, the CPU's class) it fails in a debug build instead of
    /// prefilling at the discrete chunk, which on a real integrated GPU can trip the watchdog.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "made for another backend class")]
    fn an_integrated_backend_outside_its_scope_is_caught() {
        let (g, cfg) = open_synthetic("llama-chunk-unscoped", &llama_gguf("llama", None));
        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 5 + 3) % Q35_VOCAB as u32).collect();
        classed_oneshot_executes(&g, &cfg, &prompt, true, false);
    }

    /// A context larger than `Config::faithful_ctx_limit` — even one the caller pinned — gets a KV
    /// cache of only the faithful length, so no position past it can be computed.
    #[test]
    fn llama4_context_is_capped_at_the_faithful_limit() {
        let (g, cfg) = open_synthetic("llama4-ctx-cap", &llama_gguf("llama4", None));
        let limit = cfg.faithful_ctx_limit().expect("chunked llama4 is capped");
        let be = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();
        let mut slot = None;
        super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3],
            1,
            |_| {},
            &mut slot,
            limit + 1000,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("llama4 synthetic generation");
        assert_eq!(slot.expect("slot initialized").max_ctx, limit);
    }

    /// A synthetic llama4 whose file claims a context far past the faithful cap, with a byte-level
    /// vocabulary so `SeamModel::load_with` can build its tokenizer.
    fn llama4_session_model() -> (TempGguf, crate::SeamModel) {
        let mut m = llama_gguf("llama4", None);
        for (k, v) in &mut m.meta {
            if k == "llama4.context_length" {
                *v = Meta::U32(1 << 20);
            }
        }
        m.meta.extend([
            ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
            (
                "tokenizer.ggml.tokens".to_string(),
                Meta::StrArr((0..Q35_VOCAB).map(|i| format!("t{i}")).collect()),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                Meta::StrArr(Vec::new()),
            ),
        ]);
        let tmp = TempGguf::write("llama4-session-ctx", &m);
        let model = crate::SeamModel::load_with(
            tmp.path(),
            None,
            std::sync::Arc::new(EngineConfig::default()),
        )
        .expect("synthetic llama4 load");
        (tmp, model)
    }

    /// Every way a session's context is asked for resolves through `SeamModel::session_ctx`, so
    /// an explicit, a default (the file's trained context) and a huge fraction-of-VRAM request all
    /// land on the cap; `n_ctx_train` itself stays the file's value.
    #[test]
    fn llama4_session_ctx_resolves_to_the_cap() {
        let (_tmp, model) = llama4_session_model();
        let limit = model
            .config()
            .faithful_ctx_limit()
            .expect("chunked llama4 is capped");
        assert_eq!(model.config().n_ctx_train, 1 << 20);
        assert_eq!(model.session_ctx(1_000_000), limit, "explicit");
        assert_eq!(
            model.session_ctx(model.config().n_ctx_train),
            limit,
            "default"
        );
        assert_eq!(
            model.session_ctx(limit - 1),
            limit - 1,
            "below the cap: untouched"
        );
    }

    /// The vocabulary that makes [`llama_cpu_gguf`]'s `output.weight` exactly
    /// `infr_cpu::paged::MIN_PAGED_BYTES` of f32, so a `paging.dram` budget pages it.
    const PAGED_VOCAB: usize = infr_cpu::paged::MIN_PAGED_BYTES / 4 / Q35_NE;

    /// [`llama_gguf`]'s `llama` with a `vocab`-token vocabulary (embedding, output and a byte-level
    /// tokenizer, so `SeamModel::load_with` takes it), written to a temp file.
    fn llama_cpu_gguf(tag: &str, vocab: usize) -> TempGguf {
        let mut m = llama_gguf("llama", None);
        for (i, t) in m.tensors.iter_mut().enumerate() {
            if t.name == "token_embd.weight" || t.name == "output.weight" {
                *t = TensorSpec::new(
                    t.name.clone(),
                    vec![Q35_NE, vocab],
                    Fill::Exact(q35_values(Q35_NE * vocab, i as u64 + 1, 0.0)),
                );
            }
        }
        for (k, v) in &mut m.meta {
            if k == "tokenizer.ggml.eos_token_id" {
                *v = Meta::U32(vocab as u32 - 1);
            }
        }
        m.meta.extend([
            ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
            (
                "tokenizer.ggml.tokens".to_string(),
                Meta::StrArr((0..vocab).map(|i| format!("t{i}")).collect()),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                Meta::StrArr(Vec::new()),
            ),
        ]);
        TempGguf::write(tag, &m)
    }

    fn load_cpu(tmp: &TempGguf, edit: impl FnOnce(&mut EngineConfig)) -> crate::SeamModel {
        let mut cfg = EngineConfig::default();
        edit(&mut cfg);
        crate::SeamModel::load_with(tmp.path(), None, std::sync::Arc::new(cfg))
            .expect("synthetic llama load")
    }

    /// The prompts the CPU-resident tests generate from: distinct, so a generation that answered
    /// from another's state would show.
    fn resident_prompts(vocab: usize) -> Vec<Vec<u32>> {
        (0..4)
            .map(|i| {
                (0..6)
                    .map(|j| ((i * 7 + j * 3 + 1) % vocab) as u32)
                    .collect()
            })
            .collect()
    }

    /// What a generation sees of its model's CPU slot at its first token: whether the slot was
    /// empty (the resident is out) and how many residents the model had opened.
    fn slot_at_first_token(model: &crate::SeamModel, seen: &mut Option<(bool, usize)>) {
        if seen.is_none() {
            *seen = Some(model.with_cpu_resident(|r, n| (r.is_none(), n)));
        }
    }

    /// Run `a` and `b` on `model` with `b` wholly inside `a`: `a` stops at its first token until
    /// `b` has finished. Returns both generations' tokens and what `b` saw of the slot at its
    /// first token (see [`slot_at_first_token`]).
    fn overlapped(
        model: &crate::SeamModel,
        a: &[u32],
        b: &[u32],
    ) -> (Vec<u32>, Vec<u32>, (bool, usize)) {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let (a_in, a_in_rx) = channel();
        let (b_done, b_done_rx) = channel();
        std::thread::scope(|s| {
            let ta = s.spawn(move || {
                let mut first = true;
                model
                    .generate_cpu_ids(a, 8, |_| {
                        if std::mem::take(&mut first) {
                            a_in.send(()).unwrap();
                            b_done_rx
                                .recv_timeout(Duration::from_secs(60))
                                .expect("the inner generation never finished");
                        }
                    })
                    .expect("outer generation")
            });
            let tb = s.spawn(move || {
                a_in_rx
                    .recv_timeout(Duration::from_secs(60))
                    .expect("the outer generation never reached its first token");
                let mut seen = None;
                let got = model
                    .generate_cpu_ids(b, 8, |_| slot_at_first_token(model, &mut seen))
                    .expect("inner generation");
                b_done.send(()).unwrap();
                (got, seen.expect("the inner generation produced no token"))
            });
            let (b_got, seen) = tb.join().unwrap();
            (ta.join().unwrap(), b_got, seen)
        })
    }

    /// `infr bench --ngl 0` times its metric ON TOP of the requested depth: the timed call reuses
    /// the `depth` rows the untimed warm left in the KV and prefills only what it measures, for a
    /// prefill and for a `--pg` turn alike. Read from the call's own stats, not from the label:
    /// before, the depth was never filled, so the timed call reused nothing and prefilled
    /// from position 0.
    #[test]
    fn cpu_bench_times_prefill_and_pg_on_top_of_the_depth() {
        use crate::BenchWorkload;
        let tmp = llama_cpu_gguf("cpu-bench-depth", Q35_VOCAB);
        let model = load_cpu(&tmp, |_| {});
        let w = BenchWorkload::LlamaBench;
        let (depth, n_prompt) = (5, 4);

        let pp = model
            .bench_cpu_reps(&w, n_prompt, 0, depth, None, 2)
            .unwrap();
        assert_eq!(pp.len(), 2);
        for (_, s) in &pp {
            assert_eq!(
                s.n_cached, depth,
                "the timed prefill did not reuse the depth warm"
            );
            // `n_prompt` rows are timed; the extra one is the frontier token the prompt ends on,
            // which a prefill-only call never feeds.
            assert_eq!(
                s.n_prompt,
                n_prompt + 1,
                "the timed prefill held other rows"
            );
            assert_eq!(s.n_gen, 0);
        }

        let (p, g) = (3, 2);
        let pg = model
            .bench_cpu_reps(&w, 0, 0, depth, Some((p, g)), 2)
            .unwrap();
        for (_, s) in &pg {
            assert_eq!(
                s.n_cached, depth,
                "the timed turn did not reuse the depth warm"
            );
            assert_eq!(
                s.n_prompt, p,
                "the timed turn prefilled other rows than its p"
            );
            assert_eq!(s.n_gen, g);
        }

        let tg = model.bench_cpu_reps(&w, 0, 3, depth, None, 1).unwrap();
        assert_eq!(tg[0].1.n_cached, depth);
        assert_eq!(tg[0].1.n_gen, 3);
        // The 1-token suffix is the frontier the decode starts from.
        assert_eq!(tg[0].1.n_prompt, 1);

        // A text workload fills the depth from its own ids the same way.
        let text = BenchWorkload::Text {
            label: "text".into(),
            ids: (0..16).map(|i| (i * 5 % Q35_VOCAB) as u32).collect(),
        };
        let tp = model
            .bench_cpu_reps(&text, n_prompt, 0, depth, None, 1)
            .unwrap();
        assert_eq!(tp[0].1.n_cached, depth);
        assert_eq!(tp[0].1.n_prompt, n_prompt + 1);

        // No depth: nothing to reuse, and the prefill is the whole prompt.
        let flat = model.bench_cpu_reps(&w, n_prompt, 0, 0, None, 1).unwrap();
        assert_eq!(flat[0].1.n_cached, 0);
    }

    /// A model's CPU generations share one backend and one set of bound weights: the second
    /// generation runs on the resident the first left (the slot is empty while it runs, and no
    /// new resident was opened), binds nothing, and produces exactly the first one's tokens (which
    /// came off a fresh resident, as every generation did before).
    #[test]
    fn cpu_generations_reuse_the_models_bound_weights() {
        let tmp = llama_cpu_gguf("cpu-resident-reuse", Q35_VOCAB);
        let model = load_cpu(&tmp, |_| {});
        let prompt = &resident_prompts(Q35_VOCAB)[0];
        assert!(model.with_cpu_resident(|r, _| r.is_none()));
        let first = model.generate_cpu_ids(prompt, 8, |_| {}).expect("first");
        let (w1, opened) = model.with_cpu_resident(|r, n| {
            (
                r.and_then(|r| r.weights_ptr()).expect("a bound resident"),
                n,
            )
        });
        let mut seen = None;
        let second = model
            .generate_cpu_ids(prompt, 8, |_| slot_at_first_token(&model, &mut seen))
            .expect("second");
        assert_eq!(
            seen,
            Some((true, opened)),
            "the second generation did not run on the model's resident"
        );
        let w2 = model.with_cpu_resident(|r, _| r.and_then(|r| r.weights_ptr()));
        assert_eq!(w2, Some(w1), "the second generation bound its own weights");
        assert_eq!(second, first);
        assert_eq!(first.len(), 8, "a stop this early leaves little to compare");
    }

    /// The paged store (`paging.dram`) outlives a generation with the weights: the second
    /// generation is served by the store the first filled (its hits rise while the bytes read
    /// from the file stay where the first left them), and both match the mapped path token for
    /// token.
    #[test]
    fn cpu_paged_store_outlives_a_generation() {
        let tmp = llama_cpu_gguf("cpu-resident-paged", PAGED_VOCAB);
        let mapped = load_cpu(&tmp, |_| {});
        let paged = load_cpu(&tmp, |c| {
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(8 << 20));
        });
        let prompt = &resident_prompts(PAGED_VOCAB)[0];
        let want = mapped.generate_cpu_ids(prompt, 8, |_| {}).expect("mapped");
        let counts = || {
            paged
                .with_cpu_resident(|r, _| r.and_then(|r| r.paged_counts()))
                .expect("a paged store on the resident")
        };
        let first = paged.generate_cpu_ids(prompt, 8, |_| {}).expect("first");
        let (hits1, read1) = counts();
        assert!(read1 > 0, "nothing was paged in, so nothing here is tested");
        let second = paged.generate_cpu_ids(prompt, 8, |_| {}).expect("second");
        let (hits2, read2) = counts();
        assert!(
            hits2 > hits1,
            "the second generation was not served by the first one's store ({hits1} -> {hits2})"
        );
        assert_eq!(
            read2, read1,
            "the second generation re-read weights the store held"
        );
        assert_eq!(first, want);
        assert_eq!(second, want);
    }

    /// A generation that starts while another has the model's resident out opens its own and
    /// never puts it back, even when it finishes first: the model keeps its own resident (and its
    /// paged store), not one sized while that resident was still allocated.
    #[test]
    fn an_overflow_cpu_resident_never_replaces_the_models_own() {
        let tmp = llama_cpu_gguf("cpu-resident-overflow", PAGED_VOCAB);
        let model = load_cpu(&tmp, |c| {
            c.paging.dram = Some(infr_core::SizeSpec::Bytes(8 << 20));
        });
        let prompts = resident_prompts(PAGED_VOCAB);
        let serial: Vec<Vec<u32>> = prompts[..2]
            .iter()
            .map(|p| model.generate_cpu_ids(p, 8, |_| {}).expect("serial"))
            .collect();
        let (own, opened) = model
            .with_cpu_resident(|r, n| (r.and_then(|r| r.store_ptr()).expect("a paged store"), n));
        let (a, b, seen) = overlapped(&model, &prompts[0], &prompts[1]);
        assert_eq!(
            seen,
            (true, opened + 1),
            "the inner generation did not run beside the outer one on a resident of its own"
        );
        assert_eq!(
            model.with_cpu_resident(|r, _| r.and_then(|r| r.store_ptr())),
            Some(own),
            "the overflow generation's resident replaced the model's own"
        );
        assert_eq!([a, b], [serial[0].clone(), serial[1].clone()]);
    }

    /// Generations running at the same time on one model each get a resident to themselves (the
    /// one the model keeps, or one opened for the call), so their tokens are the serial ones. The
    /// overlap is forced: the inner generation runs wholly inside the outer one's first token,
    /// and sees the model's resident out and one more resident opened.
    #[test]
    fn concurrent_cpu_generations_match_serial_ones() {
        let tmp = llama_cpu_gguf("cpu-resident-concurrent", Q35_VOCAB);
        let model = load_cpu(&tmp, |_| {});
        let prompts = resident_prompts(Q35_VOCAB);
        let serial: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| model.generate_cpu_ids(p, 8, |_| {}).expect("serial"))
            .collect();
        for (i, pair) in prompts.chunks(2).enumerate() {
            let opened = model.with_cpu_resident(|_, n| n);
            let (a, b, seen) = overlapped(&model, &pair[0], &pair[1]);
            assert_eq!(
                seen,
                (true, opened + 1),
                "the inner generation did not open a resident of its own"
            );
            assert_eq!([a, b], [serial[2 * i].clone(), serial[2 * i + 1].clone()]);
        }
        assert!(model.with_cpu_resident(|r, _| r.is_some_and(|r| r.is_bound())));
    }

    /// The Vulkan session constructors themselves — explicit (`--ctx`), default and fraction
    /// (`INFR_CTX=N%`) — hand back the capped window, and `--ctx 1000000` on this tiny model is
    /// neither refused nor pushed to a q8 cache (it is judged at the cap).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn llama4_vulkan_sessions_open_at_the_cap() {
        if infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()).is_none() {
            return;
        }
        let (_tmp, model) = llama4_session_model();
        let limit = model.config().faithful_ctx_limit().expect("capped");
        let explicit = model
            .vulkan_session(1_000_000)
            .expect("explicit ctx session");
        assert_eq!(explicit.max_ctx, limit, "explicit");
        drop(explicit);
        let default = model.vulkan_session_default().expect("default ctx session");
        assert_eq!(default.max_ctx, limit, "default");
        drop(default);
        let frac = model
            .vulkan_session_frac(0.5)
            .expect("fraction ctx session");
        assert_eq!(frac.max_ctx, limit, "fraction");
    }

    /// At the cap, a reply that would cross it is trimmed to the room left — the same budget a
    /// session's `reply_budget` applies — instead of failing as a context overflow, while a
    /// prompt that by itself fills the window still overflows.
    #[test]
    fn a_reply_at_the_context_cap_is_trimmed() {
        let (g, mut cfg) = open_synthetic("llama-cap-trim", &llama_gguf("llama", None));
        // A small cap stands in for llama4's, so the trim is reachable on a short prompt.
        let cap = 24;
        cfg.ctx_limit = Some(cap);
        let be = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();
        let run = |prompt: &[u32], max_new: usize| {
            let mut n = 0usize;
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &EngineConfig::default(),
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                max_new,
                |_| n += 1,
                &mut None,
                prompt.len() + max_new + 1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .map(|_| n)
        };
        let prompt: Vec<u32> = (0..10u32).map(|i| i % 4).collect();
        let max_new = 3 * cap;
        let n = run(&prompt, max_new).expect("a reply past the cap is trimmed, not refused");
        assert!(n > 0, "the trimmed reply still generates");
        assert!(
            prompt.len() + n < cap,
            "{n} tokens after a {}-token prompt overran the {cap}-token window",
            prompt.len()
        );
        let long: Vec<u32> = (0..cap as u32).map(|i| i % 4).collect();
        let err = run(&long, 1).expect_err("a prompt that fills the window must overflow");
        assert!(
            err.downcast_ref::<crate::ContextOverflow>().is_some(),
            "{err}"
        );
    }

    /// A `rope_freqs.weight` shorter than `rope.dimension_count / 2` would be read past its end
    /// by every rope kernel; refuse it, as llama.cpp's loader does.
    #[test]
    fn llama_rope_freqs_of_the_wrong_length_are_refused() {
        let (g, cfg) = open_synthetic("llama-short-ff", &llama_gguf("llama", Some(vec![1.0; 3])));
        let be = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();
        let err = super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3],
            1,
            |_| {},
            &mut None,
            64,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("a 3-element rope_freqs on a 16-wide rope must be refused");
        assert_eq!(
            err.to_string(),
            "rope_freqs.weight has 3 elements; rope.dimension_count 16 needs 8"
        );
    }

    /// The context refusal's edges: a window whose last position's angle reaches
    /// `ROPE_ANGLE_MAX` exactly is accepted, one token more is not, with no divisor, with the
    /// llama3 kind (all at least 1, so the limit is set by the undivided pair), with one below 1
    /// (which lowers it), and with gemma4's never-rotate 1e30. A divisor that is not positive
    /// leaves nothing.
    #[test]
    fn rope_contexts_past_the_angle_limit_are_refused() {
        let max = infr_core::math::ROPE_ANGLE_MAX as usize;
        for (divisors, limit) in [
            (vec![], max + 1),
            (llama3_style_rope_freqs(), max + 1),
            (vec![1.0, 0.5, 4.0], max / 2 + 1),
            (vec![1.0, 1e30], max + 1),
        ] {
            let at = super::refuse_rope_past_angle_limit(limit, divisors.iter().copied());
            assert!(at.is_ok(), "{divisors:?}: {limit} tokens refused: {at:?}");
            let err = super::refuse_rope_past_angle_limit(limit + 1, divisors.iter().copied())
                .expect_err("one token past the limit must be refused");
            assert_eq!(
                err.to_string(),
                format!(
                    "context of {} tokens refused: this model's RoPE addresses at most {limit}. \
                     Past that its largest rotation angle (the last position over the smallest \
                     rope divisor) passes {max}, where a binary32 position is no longer exact \
                     and the rotation is not computed faithfully on any backend. Set a smaller \
                     context (--ctx or INFR_CTX) of at most {limit} tokens.",
                    limit + 1
                )
            );
        }
        for bad in [0.0f32, -1.0, f32::NAN] {
            assert!(super::refuse_rope_past_angle_limit(1, [1.0, bad]).is_err());
        }
    }

    /// The refusal sits on the session sizing path every backend takes: a synthetic llama whose
    /// `rope_freqs.weight` holds a divisor of 1/2, asked for one token past its halved limit, is
    /// refused before its KV cache is allocated.
    #[test]
    fn a_context_past_the_rope_angle_limit_is_refused_at_session_sizing() {
        let mut ff = vec![1.0f32; Q35_NE / 4];
        ff[1] = 0.5;
        let (g, cfg) = open_synthetic("llama-rope-limit", &llama_gguf("llama", Some(ff)));
        let limit = infr_core::math::ROPE_ANGLE_MAX as usize / 2 + 1;
        let be = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();
        let err = super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be),
            &g,
            &cfg,
            &EngineConfig::default(),
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[1, 2, 3],
            1,
            |_| {},
            &mut None,
            limit + 1,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("a context past the rope angle limit must be refused");
        assert!(
            err.to_string()
                .starts_with(&format!("context of {} tokens refused", limit + 1)),
            "{err}"
        );
    }

    /// The Vulkan forms of the llama rope with `rope_freqs.weight` — the f16 q/k write, the fused
    /// K-cache write, and the record-once decode's `rope_f16_dyn_ff` — must score like the CPU
    /// reference, at prompt lengths that put the last token through prefill and decode alike.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn llama_rope_freqs_vulkan_matches_cpu() {
        let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
            return;
        };
        println!(
            "vulkan device: {}",
            infr_core::backend::Backend::capabilities(&vk).name
        );
        let cpu = infr_cpu::CpuBackend::new();
        let ec = EngineConfig::default();
        for arch in ["llama", "llama4"] {
            let (g, cfg) = open_synthetic(
                &format!("{arch}-vk-ff"),
                &llama_gguf(arch, Some(llama3_style_rope_freqs())),
            );
            for n in [1usize, 2, 9, 30] {
                let prompt: Vec<u32> = (0..n as u32)
                    .map(|i| (i * 5 + 3) % Q35_VOCAB as u32)
                    .collect();
                let want = fresh_logits(
                    &cpu,
                    &crate::seam::cpu_upload_bind(&cpu),
                    &g,
                    &cfg,
                    &ec,
                    &prompt,
                );
                let _scope = crate::seam::enter_backend_scope(&vk);
                let bind = crate::seam::vulkan_moe_binder(&vk, &g, &cfg, &ec, true, 64)
                    .expect("vulkan weight binder");
                let got = fresh_logits(&vk, &*bind, &g, &cfg, &ec, &prompt);
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, |m, d| {
                        if m.is_nan() || d.is_nan() {
                            f32::NAN
                        } else {
                            m.max(d)
                        }
                    });
                println!("{arch} n={n}: vulkan-vs-cpu max err {err:e}");
                assert!(err < 2e-2, "{arch} n={n}: Vulkan misses the CPU by {err}");
            }
        }
    }

    /// A one-layer gemma3 whose only layer is sliding-window (`window` 8), every tensor f32.
    fn gemma3_gguf() -> SyntheticModel {
        let hd = Q35_NE / 2;
        let t = |name: &str, shape: Vec<usize>, base: f32| (name.to_string(), shape, base);
        let mut tensors = vec![
            t("token_embd.weight", vec![Q35_NE, Q35_VOCAB], 0.0),
            t("output_norm.weight", vec![Q35_NE], 0.0),
        ];
        for (name, shape, base) in [
            ("attn_norm", vec![Q35_NE], 0.0),
            ("attn_q", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_k", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_v", vec![Q35_NE, 2 * hd], 0.0),
            ("attn_q_norm", vec![hd], 0.0),
            ("attn_k_norm", vec![hd], 0.0),
            ("attn_output", vec![2 * hd, Q35_NE], 0.0),
            ("post_attention_norm", vec![Q35_NE], 0.0),
            ("ffn_norm", vec![Q35_NE], 0.0),
            ("ffn_gate", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_up", vec![Q35_NE, Q35_NFF], 0.0),
            ("ffn_down", vec![Q35_NFF, Q35_NE], 0.0),
            ("post_ffw_norm", vec![Q35_NE], 0.0),
        ] {
            tensors.push((format!("blk.0.{name}.weight"), shape, base));
        }
        let k = |key: &str, v: usize| (format!("gemma3.{key}"), v);
        let u32_keys = [
            k("block_count", 1),
            k("context_length", 256),
            k("embedding_length", Q35_NE),
            k("feed_forward_length", Q35_NFF),
            k("attention.head_count", 2),
            k("attention.head_count_kv", 2),
            k("attention.sliding_window", 8),
        ];
        synthetic_gguf("gemma3", &u32_keys, &tensors, &[])
    }

    /// The SWA ring keeps a position's row only until a position one ring length later is
    /// written. A turn that rewinds and ends shorter than an earlier one leaves that earlier
    /// turn's rows in the ring, so a later rewind judged against `cached.len()` would attend
    /// rows that now hold other positions: its logits must still equal a fresh slot's.
    #[test]
    fn ring_rewind_after_a_shorter_turn_matches_a_fresh_slot() {
        let (g, cfg) = open_synthetic("gemma3-ring", &gemma3_gguf());
        assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
        let embd = std::sync::OnceLock::new();
        let mut ec = EngineConfig::default();
        // A ring of round64(window + ubatch) = 64 rows on the window layer.
        ec.device.ubatch = Some(8);
        const CTX: usize = 256;
        let be = infr_cpu::CpuBackend::new();
        let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
            let mut out = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                CTX,
                None,
                None,
                None,
                Some(&mut out),
                None,
                None,
                None,
            )
            .expect("gemma3 synthetic generation");
            out
        };
        let ids = |n: usize, salt: u32| -> Vec<u32> {
            (0..n as u32)
                .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
                .collect()
        };

        // A writes positions 0..100, so rows 0..36 of the ring now hold positions 64..100.
        let a = ids(100, 3);
        // B rewinds to 50 (whose window rows A left intact) and ends at 60, shorter than A.
        let b = [&a[..50], &ids(10, 5)[..]].concat();
        // C is 42 tokens that all match B, so it rewinds to 41 (the last prompt token is always
        // re-fed), and that token's window reaches back to positions 34..36, whose rows A
        // recycled. (One layer, so only that token's own window matters.)
        let c = [&a[..40], &ids(2, 11)[..]].concat();

        let fresh = logits(&c, &mut None);
        let mut slot = None;
        logits(&a, &mut slot);
        assert!(slot.as_ref().expect("slot initialized").kv_ring);
        logits(&b, &mut slot);
        let after = logits(&c, &mut slot);
        assert_eq!(fresh.len(), Q35_VOCAB);
        assert_eq!(
            after, fresh,
            "the rewind read ring rows an earlier, longer turn had recycled"
        );
    }

    /// A session's placement may pin a shorter prefill chunk, and its SWA rings are sized with
    /// that height. The conversation-slot pickers fork and seed BEFORE entering the session's
    /// placement scope, so both must take the height from the slot rather than from
    /// `ubatch_rows`, which answers with the process fallback out there: the fork must have the
    /// source's geometry, a wrapped source must not seed, and the fork must then score like a
    /// fresh slot.
    #[test]
    fn fork_and_seed_outside_the_placement_scope_keep_the_ring_height() {
        let (g, cfg) = open_synthetic("gemma3-ring-pinned", &gemma3_gguf());
        assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
        let embd = std::sync::OnceLock::new();
        // No user-pinned chunk: the height comes from the placement pins.
        let ec = EngineConfig::default();
        const PINNED: usize = 16;
        // Long enough that the fallback height's ring is a different size from the pinned one's.
        const CTX: usize = 4096;
        assert_ne!(
            crate::seam::ubatch_rows(&ec),
            PINNED,
            "the fallback height must differ from the pinned one, or this test checks nothing"
        );
        let pins = std::sync::Arc::new(crate::seam::PlacementPins::default());
        {
            let _scope = crate::seam::PlacementScope::enter(pins.clone());
            crate::seam::pin_ubatch(PINNED);
        }
        let be = infr_cpu::CpuBackend::new();
        let logits = |prompt: &[u32], state: &mut Option<SeamKv>| {
            let _scope = crate::seam::PlacementScope::enter(pins.clone());
            let mut out = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                CTX,
                None,
                None,
                None,
                Some(&mut out),
                None,
                None,
                None,
            )
            .expect("gemma3 synthetic generation");
            out
        };
        let ids = |n: usize, salt: u32| -> Vec<u32> {
            (0..n as u32)
                .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
                .collect()
        };

        // More positions than the pinned height's ring holds, so the source wraps.
        let a = ids(100, 3);
        let mut src = None;
        logits(&a, &mut src);
        let src = src.expect("slot initialized");
        let ring_rows = crate::seam::kv_rows_at(
            &cfg,
            0,
            CTX,
            true,
            PINNED,
            infr_core::backend::Backend::kv_row_align(&be),
        );
        assert!(
            src.kv_ring && src.written_end > ring_rows,
            "the source must wrap its ring"
        );

        let mut fork = src
            .fork(&be, &cfg)
            .expect("a fork must match its source's geometry");
        fork.seed_from(&be, &cfg, &src, a.len() - 1)
            .expect("seeding from a wrapped ring is skipped, not an error");
        assert!(
            fork.cached.is_empty(),
            "a ring that wrapped seeded {} positions",
            fork.cached.len()
        );

        let c = [&a[..40], &ids(2, 11)[..]].concat();
        let fresh = logits(&c, &mut None);
        let mut fork = Some(fork);
        assert_eq!(logits(&c, &mut fork), fresh);
    }

    /// A prefill cancelled between two chunks has written ring rows for positions `cached` never
    /// records. A later turn that rewinds into the recycled part of the ring must re-prefill: its
    /// logits equal a fresh slot's.
    #[test]
    fn ring_after_an_aborted_prefill_matches_a_fresh_slot() {
        let (g, cfg) = open_synthetic("gemma3-ring-abort", &gemma3_gguf());
        assert!(cfg.is_swa_layer(0) && cfg.swa_window == 8);
        let embd = std::sync::OnceLock::new();
        let mut ec = EngineConfig::default();
        // A ring of round64(window + ubatch) = 64 rows on the window layer.
        ec.device.ubatch = Some(8);
        const CTX: usize = 256;
        let be = infr_cpu::CpuBackend::new();
        let run = |prompt: &[u32],
                   state: &mut Option<SeamKv>,
                   req: Option<&crate::sampling::RequestCtx>| {
            let mut out = Vec::new();
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&be),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                prompt,
                1,
                |_| {},
                state,
                CTX,
                None,
                None,
                None,
                Some(&mut out),
                None,
                None,
                req,
            )
            .map(|_| out)
        };
        let ids = |n: usize, salt: u32| -> Vec<u32> {
            (0..n as u32)
                .map(|i| (i * 7 + salt) % Q35_VOCAB as u32)
                .collect()
        };

        let a = ids(20, 3);
        // Extends A: its prefill runs from 20 in chunks of 8. Cancelled after nine of them, it
        // has written positions up to 92, so rows 0..28 of the ring hold positions 64..92 while
        // `cached` still ends at 20.
        let b = [&a[..], &ids(80, 5)[..]].concat();
        // Also extends A, so it would reuse `cached` from 20 on, attending positions 12..20 —
        // rows the cancelled prefill recycled.
        let c = [&a[..], &ids(5, 11)[..]].concat();

        let fresh = run(&c, &mut None, None).expect("fresh slot");
        let mut slot = None;
        run(&a, &mut slot, None).expect("first turn");
        let req = crate::sampling::RequestCtx::new(Default::default()).abort_at_poll(9);
        let err = run(&b, &mut slot, Some(&req)).expect_err("the prefill was not cancelled");
        assert!(
            err.to_string().contains("cancelled during prompt prefill"),
            "{err}"
        );
        assert_eq!(slot.as_ref().expect("slot").written_end, 92);
        let after = run(&c, &mut slot, None).expect("turn after the cancel");
        assert_eq!(fresh.len(), Q35_VOCAB);
        assert_eq!(
            after, fresh,
            "the turn after a cancelled prefill read ring rows that prefill had recycled"
        );
    }

    /// Delegates to the CPU backend under the backend name `name`, summing the bytes of every
    /// `KvCache` allocation it is asked for.
    struct CountKv<'a> {
        cpu: &'a infr_cpu::CpuBackend,
        name: &'a str,
        kv_bytes: std::sync::atomic::AtomicUsize,
    }

    impl CountKv<'_> {
        fn count(&self, bytes: usize, usage: infr_core::backend::BufferUsage) {
            if usage == infr_core::backend::BufferUsage::KvCache {
                self.kv_bytes
                    .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    impl infr_core::backend::Backend for CountKv<'_> {
        fn name(&self) -> &str {
            self.name
        }
        fn deltanet_strided(&self) -> bool {
            self.cpu.deltanet_strided()
        }
        fn capabilities(&self) -> infr_core::backend::Capabilities {
            self.cpu.capabilities()
        }
        fn kv_row_align(&self) -> infr_core::KvRowAlign {
            self.cpu.kv_row_align()
        }
        fn kv_alloc_cost(&self) -> infr_core::backend::KvAllocCost {
            self.cpu.kv_alloc_cost()
        }
        fn alloc(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.count(bytes, usage);
            self.cpu.alloc(bytes, usage)
        }
        fn alloc_uninit(
            &self,
            bytes: usize,
            usage: infr_core::backend::BufferUsage,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Buffer>> {
            self.count(bytes, usage);
            self.cpu.alloc_uninit(bytes, usage)
        }
        fn upload(
            &self,
            dst: &dyn infr_core::backend::Buffer,
            src: &[u8],
        ) -> infr_core::error::Result<()> {
            self.cpu.upload(dst, src)
        }
        fn download(
            &self,
            src: &dyn infr_core::backend::Buffer,
            dst: &mut [u8],
        ) -> infr_core::error::Result<()> {
            self.cpu.download(src, dst)
        }
        fn compile(
            &self,
            graph: &infr_core::graph::Graph,
        ) -> infr_core::error::Result<Box<dyn infr_core::backend::Plan>> {
            self.cpu.compile(graph)
        }
        fn execute(
            &self,
            plan: &dyn infr_core::backend::Plan,
            bindings: &infr_core::backend::Bindings,
        ) -> infr_core::error::Result<()> {
            self.cpu.execute(plan, bindings)
        }
        fn sync(&self) -> infr_core::error::Result<()> {
            self.cpu.sync()
        }
        fn host_streams(
            &self,
            weights: &mut dyn Iterator<Item = &dyn infr_core::backend::Buffer>,
        ) -> bool {
            self.cpu.host_streams(weights)
        }
    }

    /// Runs each synthetic model once on the CPU behind a [`CountKv`] and hands `check` the
    /// counting backend, the real CPU backend, the slot the run left and the model's config. Covers
    /// a model with recurrent and attention layers (qwen35), a short convolution beside a window
    /// layer (LFM3), a plain attention model and a sliding-window cache ringed below its context
    /// (gemma3).
    fn for_each_counted_cpu_run(
        mut check: impl FnMut(&str, &CountKv<'_>, &infr_cpu::CpuBackend, &mut SeamKv, &Config),
    ) {
        let ringed = {
            let mut ec = EngineConfig::default();
            ec.device.ubatch = Some(8);
            ec
        };
        let cases: [(&str, SyntheticModel, EngineConfig, usize); 4] = [
            ("qwen35", qwen35_gguf(true), EngineConfig::default(), 32),
            ("lfm3", lfm3_gguf(), EngineConfig::default(), 32),
            (
                "llama",
                llama_gguf("llama", None),
                EngineConfig::default(),
                64,
            ),
            ("gemma3", gemma3_gguf(), ringed, 256),
        ];
        for (name, model, ec, ctx) in cases {
            let (g, cfg) = open_synthetic(&format!("kv-count-{name}"), &model);
            let cpu = infr_cpu::CpuBackend::new();
            let be = CountKv {
                cpu: &cpu,
                name: infr_core::backend::Backend::name(&cpu),
                kv_bytes: 0.into(),
            };
            let embd = std::sync::OnceLock::new();
            let mut slot = None;
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &Q35_FIRST,
                1,
                |_| {},
                &mut slot,
                ctx,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("synthetic generation");
            let kv = slot.as_mut().expect("slot initialized");
            assert_eq!(kv.max_ctx, ctx, "{name}: the slot holds the asked context");
            // Only gemma3's chunk is short enough for its ring to hold fewer rows than the context.
            assert_eq!(
                kv.window_ring_rows(&be, &cfg)
                    .is_some_and(|rows| rows < ctx),
                name == "gemma3",
                "{name}: a ring shorter than the context"
            );
            assert_eq!(
                cfg.has_recurrent_state(),
                matches!(name, "qwen35" | "lfm3"),
                "{name}: recurrent layers"
            );
            check(name, &be, &cpu, kv, &cfg);
        }
    }

    /// The bytes a slot's KV estimate prices, at the slot's own context, ring, chunk and formats,
    /// rounded as `cpu` (the real CPU backend, not the wrapper) rounds.
    fn slot_estimate(kv: &SeamKv, cfg: &Config, cpu: &infr_cpu::CpuBackend) -> usize {
        crate::seam::kv_bytes_estimate_fmt(
            cfg,
            kv.max_ctx,
            kv.kv_ring,
            kv.ubatch,
            crate::seam::KvAlign::of(cpu),
            kv.k_fmt,
            kv.v_fmt,
        ) as usize
    }

    /// A CPU run's cold init asks its backend for exactly the KV estimate less the recurrent-state
    /// snapshot, which a CPU decode never takes. The CPU backend rounds its cache neither way,
    /// which is what lets `cpu_committed_bytes` price it with no backend at hand.
    #[test]
    fn cpu_kv_alloc_is_the_estimate_without_the_snapshot() {
        assert_eq!(
            crate::seam::KvAlign::of(&infr_cpu::CpuBackend::new()),
            crate::seam::KvAlign::NONE,
            "the CPU backend pads no row and rounds no buffer"
        );
        for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
            let snapshot: usize = (0..cfg.n_layer)
                .filter_map(|l| cfg.recurrent_state_elems(l))
                .map(|(k, v)| (k + v) * 4)
                .sum();
            assert_eq!(
                be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) + snapshot,
                slot_estimate(kv, cfg, cpu),
                "{name}: the cold init's KV bytes and the snapshot against the estimate"
            );
        });
    }

    /// A run allocates the KV pair the placement estimates price for its backend: the runner
    /// resolves the pair for its own backend's name and for the auto-q8 pin of the placement
    /// scope it runs in, as `kv_fit_fmts` (Vulkan) and the CPU arena's `kv_ladder_fmts` on `cpu`
    /// do. A CPU run under the name `vulkan` stands in for a Vulkan session (the CPU executes the
    /// q8_0 cache that name's pin selects), so under the pin it must take q8_0 where the CPU's own
    /// name keeps f16. Checked on the formats the slot holds and on the bytes the run asked for.
    #[test]
    fn runner_allocates_the_kv_pair_the_fit_prices() {
        use infr_core::backend::Backend as _;
        use infr_core::tensor::DType;
        let (g, cfg) = open_synthetic("kv-fmt-runner", &llama_gguf("llama", None));
        let ec = EngineConfig::default();
        let ctx = 64;
        let cpu = infr_cpu::CpuBackend::new();
        for (name, pin, want) in [
            ("vulkan", false, DType::F16),
            ("vulkan", true, DType::Q8_0),
            ("cpu", true, DType::F16),
        ] {
            let _scope = crate::seam::PlacementScope::enter(std::sync::Arc::new(
                crate::seam::PlacementPins::for_caps(&cpu.capabilities()),
            ));
            if pin {
                crate::seam::pin_kv_auto_q8();
            }
            let priced = if name == "vulkan" {
                crate::seam::kv_fit_fmts(&cfg, &ec, crate::seam::kv_auto_q8())
            } else {
                crate::seam::kv_ladder_fmts(&cfg, &ec, "cpu", false)
            };
            assert_eq!(priced, (want, want), "{name} pin={pin}: the priced pair");
            let be = CountKv {
                cpu: &cpu,
                name,
                kv_bytes: 0.into(),
            };
            let embd = std::sync::OnceLock::new();
            let mut slot = None;
            super::generate_dense_backend(
                &be,
                &crate::seam::cpu_upload_bind(&cpu),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &Q35_FIRST,
                1,
                |_| {},
                &mut slot,
                ctx,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .expect("synthetic generation");
            let kv = slot.as_ref().expect("slot initialized");
            assert_eq!(
                (kv.k_fmt, kv.v_fmt),
                priced,
                "{name} pin={pin}: the pair the runner allocated"
            );
            assert_eq!(
                be.kv_bytes.load(std::sync::atomic::Ordering::Relaxed) as u64,
                crate::seam::kv_bytes_estimate_fmt(
                    &cfg,
                    kv.max_ctx,
                    kv.kv_ring,
                    kv.ubatch,
                    crate::seam::KvAlign::NONE,
                    priced.0,
                    priced.1,
                ),
                "{name} pin={pin}: the bytes the runner allocated against the priced pair"
            );
        }
    }

    /// The buffers a slot adds later are the ones the estimate already counts: its recurrent-state
    /// snapshot (taken here by hand, as MTP rollback and the decode loop's prefill boundary do)
    /// brings the slot's KV bytes to the estimate, and a fork of the slot, snapshot included,
    /// allocates the estimate again.
    #[test]
    fn kv_snapshot_and_fork_allocate_what_the_estimate_counts() {
        use std::sync::atomic::Ordering::Relaxed;
        for_each_counted_cpu_run(|name, be, cpu, kv, cfg| {
            let estimate = slot_estimate(kv, cfg, cpu);
            let live = be.kv_bytes.load(Relaxed);
            assert!(live > 0, "{name}: the run allocated no KV cache");
            kv.mtp_snapshot_delta(be, cfg).expect("snapshot");
            assert_eq!(
                be.kv_bytes.load(Relaxed) > live,
                cfg.has_recurrent_state(),
                "{name}: the snapshot's own allocation"
            );
            assert_eq!(
                be.kv_bytes.load(Relaxed),
                estimate,
                "{name}: the slot's KV bytes, snapshot included, against the estimate"
            );
            let mut fork = kv.fork(be, cfg).expect("fork");
            fork.mtp_snapshot_delta(be, cfg).expect("fork snapshot");
            assert_eq!(
                be.kv_bytes.load(Relaxed),
                2 * estimate,
                "{name}: a forked slot allocates the estimate again"
            );
        });
    }

    /// End-to-end CPU seam test for prompt-seeded `repeat_penalty` vs generated-only OpenAI
    /// `presence_penalty` / `frequency_penalty`, including when prefix cache hits reuse the
    /// earlier part of the prompt.
    #[test]
    fn runner_seeds_repeat_penalty_from_full_prompt_including_cached_prefix() {
        let (g, cfg) = open_synthetic("repeat-penalty-prompt", &llama_gguf("llama", None));
        let ec = EngineConfig::default();
        let cpu = infr_cpu::CpuBackend::new();
        let bind = crate::seam::cpu_upload_bind(&cpu);
        let embd = std::sync::OnceLock::new();
        let prompt = [1u32, 3, 3, 3];
        // Biases place token 1 (~50) clearly above token 2 (~35) and every other token (~0).
        // With `repeat_penalty = 2.0`: token 1 drops to ~25 < ~35, so greedy flips from 1 to 2.
        let bias = vec![(1, 50.0), (2, 35.0)];
        let run = |slot: &mut Option<SeamKv>,
                   sampling: crate::sampling::RequestSampling,
                   max_new: usize| {
            let ctx = crate::sampling::RequestCtx::new(sampling);
            let mut out = Vec::new();
            super::generate_dense_backend(
                &cpu,
                &bind,
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &prompt,
                max_new,
                |t| out.push(t),
                slot,
                64,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&ctx),
            )
            .expect("synthetic generation");
            out
        };

        // 1. Cold prefill with `repeat_penalty = 2.0, repeat_last_n = 4`: token 1 is in the
        //    prompt window, so step 0 penalizes it (~25 < ~35) and emits token 2.
        let mut slot = None;
        let repeat_4 = crate::sampling::RequestSampling {
            repeat_penalty: 2.0,
            repeat_last_n: 4,
            logit_bias: bias.clone(),
            ..Default::default()
        };
        assert_eq!(
            run(&mut slot, repeat_4.clone(), 1),
            vec![2],
            "cold prefill must seed repeat_penalty from the prompt"
        );
        // Confirm the slot now holds the prompt in its prefix cache (so the next run reuses
        // `prompt[..3]` and only prefills the trailing token `3`, NOT token `1`).
        assert!(
            slot.as_ref()
                .is_some_and(|kv| kv.cached.starts_with(&prompt)),
            "slot should cache the prompt for the prefix-reuse check"
        );

        // 2. Prefix-cache hit on the same slot: token 1 sits strictly inside the cached prefix
        //    (`0 < start = 3`), yet `repeat_penalty` must still see the full prompt and emit 2.
        assert_eq!(
            run(&mut slot, repeat_4, 1),
            vec![2],
            "prefix-cache hit must still seed repeat_penalty from the full prompt"
        );

        // 3. Window shorter than the distance back to token 1 (`repeat_last_n = 2` covers only
        //    trailing `[3, 3]`): token 1 is outside the window -> emits 1.
        assert_eq!(
            run(
                &mut slot,
                crate::sampling::RequestSampling {
                    repeat_penalty: 2.0,
                    repeat_last_n: 2,
                    logit_bias: bias.clone(),
                    ..Default::default()
                },
                1,
            ),
            vec![1],
            "prompt token outside repeat_last_n must not be penalized"
        );

        // 4. `repeat_last_n = 0` disables `repeat_penalty` -> emits 1.
        assert_eq!(
            run(
                &mut slot,
                crate::sampling::RequestSampling {
                    repeat_penalty: 2.0,
                    repeat_last_n: 0,
                    logit_bias: bias.clone(),
                    ..Default::default()
                },
                1,
            ),
            vec![1],
            "repeat_last_n = 0 must disable repeat_penalty"
        );

        // 5. OpenAI `presence_penalty` + `frequency_penalty` (with `repeat_penalty = 1.0`):
        //    token 1 in the prompt is NOT penalized on step 0 (~50 > ~35 -> emits 1), then IS
        //    penalized on step 1 (~50 - (12 + 12) = ~26 < ~35 -> emits 2).
        assert_eq!(
            run(
                &mut slot,
                crate::sampling::RequestSampling {
                    presence_penalty: 12.0,
                    frequency_penalty: 12.0,
                    logit_bias: bias,
                    ..Default::default()
                },
                2,
            ),
            vec![1, 2],
            "presence/frequency penalties must ignore prompt tokens and penalize generated ones"
        );
    }

    /// `GatedPlan` must acquire `StepGate` before dropping its inner plan on normal drop, on
    /// early `?` inside a per-step `GatePass` scope, and on panic unwind — without ever
    /// double-acquiring the non-reentrant ticket lock.
    #[test]
    fn gated_plan_drops_under_step_gate_on_normal_error_and_unwind() {
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct CheckGateOnDrop {
            gate: Arc<crate::sampling::StepGate>,
            saw_held: Arc<AtomicBool>,
        }
        impl Drop for CheckGateOnDrop {
            fn drop(&mut self) {
                self.saw_held.store(self.gate.is_held(), Ordering::SeqCst);
            }
        }

        let gate = Arc::new(crate::sampling::StepGate::new());
        let req = crate::sampling::RequestCtx::with_gate(
            crate::sampling::RequestSampling::default(),
            Arc::clone(&gate),
        );

        // 1. None inner: dropping does not touch the gate at all.
        let tickets_before = gate.tickets_issued();
        {
            let _empty: super::GatedPlan<'_, CheckGateOnDrop> =
                super::GatedPlan::new(Some(&req), None);
        }
        assert_eq!(gate.tickets_issued(), tickets_before);
        assert!(!gate.is_held());

        // 2. Normal drop acquires gate, drops inner while held, then releases gate.
        let saw_held = Arc::new(AtomicBool::new(false));
        {
            let _plan = super::GatedPlan::new(
                Some(&req),
                Some(CheckGateOnDrop {
                    gate: Arc::clone(&gate),
                    saw_held: Arc::clone(&saw_held),
                }),
            );
            assert!(
                !gate.is_held(),
                "gate must not be held merely by holding GatedPlan"
            );
        }
        assert!(
            saw_held.load(Ordering::SeqCst),
            "normal drop must hold StepGate"
        );
        assert!(!gate.is_held(), "StepGate must be released after drop");

        // 3. Early `?` inside a decode-step scope holding `_gp`: `_gp` drops first, then
        //    `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner under it.
        let saw_held = Arc::new(AtomicBool::new(false));
        let early_err = || -> anyhow::Result<()> {
            let _plan = super::GatedPlan::new(
                Some(&req),
                Some(CheckGateOnDrop {
                    gate: Arc::clone(&gate),
                    saw_held: Arc::clone(&saw_held),
                }),
            );
            {
                let _gp = req.gate_pass();
                assert!(gate.is_held());
                Err::<(), _>(anyhow::anyhow!("injected mid-step error"))?;
            }
            Ok(())
        };
        assert!(early_err().is_err());
        assert!(
            saw_held.load(Ordering::SeqCst),
            "early-? teardown must hold StepGate"
        );
        assert!(!gate.is_held());

        // 4. Panic unwind inside a decode-step scope holding `_gp`: `_gp` drops first during
        //    unwind, then `GatedPlan` acquires the gate cleanly (no deadlock!) and drops inner.
        let saw_held = Arc::new(AtomicBool::new(false));
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _plan = super::GatedPlan::new(
                Some(&req),
                Some(CheckGateOnDrop {
                    gate: Arc::clone(&gate),
                    saw_held: Arc::clone(&saw_held),
                }),
            );
            {
                let _gp = req.gate_pass();
                assert!(gate.is_held());
                panic!("injected mid-step panic");
            }
        }));
        assert!(unwound.is_err());
        assert!(
            saw_held.load(Ordering::SeqCst),
            "panic-unwind teardown must hold StepGate"
        );
        assert!(!gate.is_held());
    }

    /// Cold-init `reclamp_ctx_to_live_room` shrinking `want_ctx` must trim `max_new` to the
    /// reclamped window instead of raising a spurious `ContextOverflow` when the prompt fits, while
    /// still returning `ContextOverflow` when the prompt itself exceeds the reclamped window.
    #[test]
    fn cold_init_reclamp_trims_reply_instead_of_spurious_context_overflow() {
        use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
        use infr_core::graph::Graph;
        use infr_core::tensor::DType;
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

        struct RoomCpuBackend {
            inner: infr_cpu::CpuBackend,
            room: u64,
        }
        impl Backend for RoomCpuBackend {
            fn name(&self) -> &str {
                self.inner.name()
            }
            fn capabilities(&self) -> Capabilities {
                self.inner.capabilities()
            }
            fn alloc(
                &self,
                bytes: usize,
                usage: BufferUsage,
            ) -> infr_core::Result<Box<dyn Buffer>> {
                self.inner.alloc(bytes, usage)
            }
            fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
                self.inner.upload(dst, src)
            }
            fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
                self.inner.download(src, dst)
            }
            fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
                self.inner.compile(graph)
            }
            fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
                self.inner.execute(plan, bindings)
            }
            fn sync(&self) -> infr_core::Result<()> {
                self.inner.sync()
            }
            fn device_alloc_room(&self) -> Option<u64> {
                Some(self.room)
            }
        }

        // Build a synthetic llama model with `context_length = 4096`.
        const NE: usize = 64;
        const NFF: usize = 128;
        const N_HEAD: usize = 2;
        const N_KV: usize = 2;
        const HD: usize = NE / N_HEAD;
        const VOCAB: usize = 32;
        let k = |key: &str| format!("llama.{key}");
        let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
        let model = SyntheticModel {
            meta: vec![
                (
                    "general.architecture".to_string(),
                    Meta::Str("llama".to_string()),
                ),
                u("block_count", 1),
                u("context_length", 4096),
                u("embedding_length", NE),
                u("feed_forward_length", NFF),
                u("attention.head_count", N_HEAD),
                u("attention.head_count_kv", N_KV),
                u("rope.dimension_count", HD),
                (k("rope.freq_base"), Meta::F32(1.0e4)),
                (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
            ],
            tensors: vec![
                TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(1.0)),
                TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
                TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new(
                    "blk.0.attn_q.weight",
                    vec![NE, N_HEAD * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new(
                    "blk.0.attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
            ],
        };
        let (g, cfg) = open_synthetic("cold-init-reclamp-trim", &model);
        let mut ec = EngineConfig::default();
        ec.device.ubatch = Some(64);
        let cpu = infr_cpu::CpuBackend::new();
        let align = crate::seam::KvAlign::of(&cpu);

        // Binary-search a live `room` that makes `kv_fit_ctx_in_budget` land between
        // `MIN_SESSION_CTX` (1024) and `want_ctx` (4096).
        let want_ctx = 4096usize;
        let target_ctx = 1536usize;
        let mut lo = 0u64;
        let mut hi = 512 * 1024 * 1024u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let fit = crate::seam::kv_fit_ctx_in_budget(
                &cfg,
                &ec,
                mid,
                &[64],
                align,
                DType::F16,
                DType::F16,
            )
            .unwrap_or(0);
            if fit < target_ctx {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let room = crate::seam::POST_KV_DEVICE_RESERVE + lo;
        let be = RoomCpuBackend { inner: cpu, room };
        let live =
            crate::seam::reclamp_ctx_to_live_room(&be, &cfg, &ec, want_ctx, DType::F16, DType::F16)
                .expect("reclamp succeeds");
        assert!(
            live.ctx >= crate::seam::MIN_SESSION_CTX && live.ctx < want_ctx,
            "expected reclamped ctx in [MIN_SESSION_CTX, want_ctx), got {}",
            live.ctx
        );

        // 1. Prompt fits inside `live.ctx`, while `max_new` exceeds `live.ctx` (the pre-clamp
        //    caller computed `budget` against `want_ctx = 4096`). Cold init must trim `max_new`
        //    to `live.ctx` instead of throwing a spurious `ContextOverflow`.
        let embd = std::sync::OnceLock::new();
        let mut state = None;
        // Use a prompt of length `live.ctx - 3` so the trimmed reply is at most 2 tokens (fast on CPU!).
        let prompt: Vec<u32> = (0..(live.ctx - 3)).map(|i| (i % 16) as u32).collect();
        let pre_clamp_budget = crate::seam::model::reply_budget(500, want_ctx, prompt.len());
        assert!(
            prompt.len() + pre_clamp_budget + 1 > live.ctx,
            "pre-clamp budget must exceed live.ctx to exercise the bug"
        );
        let (ids, _stats) = super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.inner),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &prompt,
            pre_clamp_budget,
            |_| {},
            &mut state,
            want_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("cold-init reclamp must trim max_new, not raise spurious ContextOverflow");
        let kv = state.as_ref().expect("slot initialized");
        assert_eq!(kv.max_ctx(), live.ctx);
        assert!(
            ids.len() <= crate::seam::model::reply_budget(pre_clamp_budget, live.ctx, prompt.len()),
            "generated {} tokens past trimmed budget",
            ids.len()
        );

        // 2. Prompt that itself exceeds `live.ctx` still returns `ContextOverflow` AND leaves
        //    `state` initialized at `live.ctx` so callers can refresh `session.max_ctx`.
        let mut state2 = None;
        let too_long: Vec<u32> = (0..live.ctx).map(|i| (i % 16) as u32).collect();
        let err = super::generate_dense_backend(
            &be,
            &crate::seam::cpu_upload_bind(&be.inner),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &too_long,
            10,
            |_| {},
            &mut state2,
            want_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("prompt filling live.ctx must still overflow");
        assert!(
            err.downcast_ref::<crate::ContextOverflow>().is_some(),
            "{err:#}"
        );
        assert_eq!(
            state2.as_ref().expect("cold init stored SeamKv").max_ctx(),
            live.ctx
        );
    }

    /// Grammar-constrained decode must push logprobs for every emitted token when the request asks
    /// for them — both freely sampled constrained tokens (matching log-softmax over the masked
    /// distribution) and deterministically forced fast-forward tokens (logprob 0.0).
    #[test]
    fn grammar_constrained_decode_emits_logprobs() {
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};
        use llguidance::api::TopLevelGrammar;

        let tok = crate::grammar::tests_support::byte_tokenizer();
        let vocab = tok.get_vocab_size(true);
        let id = |s: &str| tok.token_to_id(s).expect("single-byte token");
        let (a, b, eos) = (id("a"), id("b"), id("z"));

        const NE: usize = 32;
        const NFF: usize = 64;
        const N_HEAD: usize = 2;
        const N_KV: usize = 2;
        const HD: usize = NE / N_HEAD;
        let k = |key: &str| format!("llama.{key}");
        let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
        let model = SyntheticModel {
            meta: vec![
                ("general.architecture".into(), Meta::Str("llama".into())),
                u("block_count", 1),
                u("context_length", 64),
                u("embedding_length", NE),
                u("feed_forward_length", NFF),
                u("attention.head_count", N_HEAD),
                u("attention.head_count_kv", N_KV),
                u("rope.dimension_count", HD),
                (k("rope.freq_base"), Meta::F32(1.0e4)),
                (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
            ],
            tensors: vec![
                TensorSpec::new("token_embd.weight", vec![NE, vocab], Fill::Rand(1.0)),
                TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("output.weight", vec![NE, vocab], Fill::Rand(0.5)),
                TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new(
                    "blk.0.attn_q.weight",
                    vec![NE, N_HEAD * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new(
                    "blk.0.attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.ffn_gate.weight", vec![NE, NFF], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.ffn_up.weight", vec![NE, NFF], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.ffn_down.weight", vec![NFF, NE], Fill::Rand(0.3)),
            ],
        };
        let (g, cfg) = open_synthetic("grammar-logprobs", &model);
        let ec = EngineConfig::default();
        let cpu = infr_cpu::CpuBackend::new();
        let embd = std::sync::OnceLock::new();

        // 1. Sampled constrained decode (non-canonical env, choice between "a" and "b").
        let env = crate::grammar::build_tok_env(&tok, vocab, &[eos]).expect("tok env");
        let grammar = TopLevelGrammar::from_lark(
            "start: (\"a\" | \"b\") (\"a\" | \"b\") (\"a\" | \"b\")".to_string(),
        );
        let mut constraint = crate::grammar::Constraint::new(env, grammar).expect("constraint");
        let req = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
            temp: Some(0.0),
            logprobs: Some(2),
            ..Default::default()
        });
        let mut state = None;
        let mut streamed_lps = Vec::new();
        let (ids, _stats) = super::generate_dense_backend(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[a],
            8,
            |_| {
                streamed_lps.extend(req.take_logprobs());
            },
            &mut state,
            64,
            Some(&mut constraint),
            None,
            None,
            None,
            None,
            None,
            Some(&req),
        )
        .expect("constrained decode with logprobs");
        assert_eq!(ids.len(), 3, "grammar emits exactly 3 tokens: {ids:?}");
        assert_eq!(
            streamed_lps.len(),
            ids.len(),
            "every emitted constrained token must queue a logprob before on_token"
        );
        for (&tok_id, lp) in ids.iter().zip(&streamed_lps) {
            assert!(tok_id == a || tok_id == b, "unexpected token {tok_id}");
            assert_eq!(lp.token, tok_id);
            assert!(
                lp.logprob.is_finite() && lp.logprob <= 0.0,
                "invalid logprob {} for token {tok_id}",
                lp.logprob
            );
            assert_eq!(lp.top.len(), 2);
            assert_eq!(
                lp.top[0].token, tok_id,
                "greedy choice must be top-1 in constrained logprobs"
            );
            assert!(
                (lp.top[0].logprob - lp.logprob).abs() < 1e-6,
                "top-1 logprob {} != chosen {}",
                lp.top[0].logprob,
                lp.logprob
            );
            // Only `a` and `b` are allowed, so the two top probabilities must sum to ~1.
            let prob_sum = lp.top[0].logprob.exp() + lp.top[1].logprob.exp();
            assert!(
                (prob_sum - 1.0).abs() < 1e-4,
                "constrained probabilities should normalize over {{a, b}}, got sum {prob_sum}"
            );
        }

        // 2. Forced fast-forward constrained decode (canonical env + fixed literal): each forced
        //    token receives certainty (logprob 0.0) before on_token runs.
        let json = tok.to_string(false).expect("serialize tokenizer");
        let mut bt = toktrie_hf_tokenizers::ByteTokenizer::from_json_bytes(json.as_bytes())
            .expect("byte tokenizer");
        bt.set_eos_tokens(&[eos]);
        let canon_env: llguidance::toktrie::TokEnv = std::sync::Arc::new(
            toktrie_hf_tokenizers::ByteTokenizerEnv::new(bt, Some(vocab)).expect("canonical env"),
        );
        let mut forced_cst = crate::grammar::Constraint::new(
            canon_env,
            TopLevelGrammar::from_lark("start: \"ab\"".to_string()),
        )
        .expect("forced constraint");
        let req2 = crate::sampling::RequestCtx::new(crate::sampling::RequestSampling {
            temp: Some(0.0),
            logprobs: Some(2),
            ..Default::default()
        });
        let mut state2 = None;
        let mut forced_lps = Vec::new();
        let (forced_ids, _stats) = super::generate_dense_backend(
            &cpu,
            &crate::seam::cpu_upload_bind(&cpu),
            &g,
            &cfg,
            &ec,
            TokenEmbd::new(&embd, &g, &cfg),
            None,
            &[a],
            8,
            |_| {
                forced_lps.extend(req2.take_logprobs());
            },
            &mut state2,
            64,
            Some(&mut forced_cst),
            None,
            None,
            None,
            None,
            None,
            Some(&req2),
        )
        .expect("forced constrained decode with logprobs");
        assert_eq!(forced_ids, [a, b]);
        assert_eq!(forced_lps.len(), 2);
        for (&tok_id, lp) in forced_ids.iter().zip(&forced_lps) {
            assert_eq!(lp.token, tok_id);
            assert_eq!(lp.logprob, 0.0);
            assert_eq!(lp.top.len(), 1);
            assert_eq!(lp.top[0].token, tok_id);
            assert_eq!(lp.top[0].logprob, 0.0);
        }
    }

    #[test]
    fn permute_neox_rows_rejects_invalid_rope_dim_and_size() {
        let src = vec![0u8; 2 * 4 * 4]; // 2 heads, hd = 4, row_b = 4
        assert!(super::permute_neox_rows(&src, 2, 4, 4, 4).is_ok());
        let err = super::permute_neox_rows(&src, 2, 4, 6, 4)
            .expect_err("rd > hd must fail")
            .to_string();
        assert!(err.contains("exceeds head_dim"), "{err}");
        let err = super::permute_neox_rows(&src, 2, 4, 3, 4)
            .expect_err("odd rd must fail")
            .to_string();
        assert!(err.contains("must be even"), "{err}");
        let err = super::permute_neox_rows(&src[..12], 2, 4, 4, 4)
            .expect_err("short buffer must fail")
            .to_string();
        assert!(err.contains("source buffer"), "{err}");
    }

    /// Plan 23 S5i: real MoE graph emission across architectures (`qwen3moe`, `ernie4_5-moe`,
    /// `llama4`) emits `Op::MoeFfn` and (under a `RouteTap`) `Op::MoeRoute` for every routed
    /// layer's `ffn_gate_inp.weight`, classifies `Op::MoeRoute` as `OpRole::Router` and
    /// `Op::MoeFfn` as `OpRole::Linear`, and never emits a bare `Op::Linear` over any router
    /// weight tensor.
    #[test]
    fn moe_graph_emission_classifies_router_ops_across_architectures() {
        use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
        use infr_core::graph::{Graph, Op};
        use infr_core::precision::{classify, OpRole};
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TensorSpec};

        struct SpyCpu {
            inner: infr_cpu::CpuBackend,
            graphs: std::sync::Mutex<Vec<Graph>>,
        }
        impl Backend for SpyCpu {
            fn name(&self) -> &str {
                self.inner.name()
            }
            fn capabilities(&self) -> Capabilities {
                self.inner.capabilities()
            }
            fn alloc(
                &self,
                bytes: usize,
                usage: BufferUsage,
            ) -> infr_core::Result<Box<dyn Buffer>> {
                self.inner.alloc(bytes, usage)
            }
            fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> infr_core::Result<()> {
                self.inner.upload(dst, src)
            }
            fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> infr_core::Result<()> {
                self.inner.download(src, dst)
            }
            fn compile(&self, graph: &Graph) -> infr_core::Result<Box<dyn Plan>> {
                self.graphs.lock().unwrap().push(graph.clone());
                self.inner.compile(graph)
            }
            fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> infr_core::Result<()> {
                self.inner.execute(plan, bindings)
            }
            fn sync(&self) -> infr_core::Result<()> {
                self.inner.sync()
            }
        }

        const NE: usize = 64;
        const NFF: usize = 64;
        const N_HEAD: usize = 2;
        const N_KV: usize = 2;
        const HD: usize = NE / N_HEAD;
        const VOCAB: usize = 32;
        const N_EXP: usize = 4;
        const N_USED: usize = 2;

        for (arch, has_qknorm, has_bias, has_shexp) in [
            ("qwen3moe", true, false, false),
            ("ernie4_5-moe", false, true, true),
            ("llama4", false, false, true),
        ] {
            let k = |key: &str| format!("{arch}.{key}");
            let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
            let mut meta = vec![
                (
                    "general.architecture".to_string(),
                    Meta::Str(arch.to_string()),
                ),
                u("block_count", 1),
                u("context_length", 128),
                u("embedding_length", NE),
                u("feed_forward_length", NFF),
                u("attention.head_count", N_HEAD),
                u("attention.head_count_kv", N_KV),
                u("rope.dimension_count", HD),
                (k("rope.freq_base"), Meta::F32(1.0e4)),
                (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
                u("expert_count", N_EXP),
                u("expert_used_count", N_USED),
                u("expert_feed_forward_length", NFF),
            ];
            if has_shexp {
                meta.push(u("expert_shared_feed_forward_length", NFF));
            }
            if arch == "ernie4_5-moe" {
                meta.push(u("leading_dense_block_count", 0));
                meta.push(u("interleave_moe_layer_step", 1));
            } else if arch == "llama4" {
                meta.push(u("interleave_moe_layer_step", 1));
            }
            let mut tensors = vec![
                TensorSpec::new("token_embd.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
                TensorSpec::new("output_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("output.weight", vec![NE, VOCAB], Fill::Rand(0.5)),
                TensorSpec::new("blk.0.attn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new("blk.0.ffn_norm.weight", vec![NE], Fill::Gain),
                TensorSpec::new(
                    "blk.0.attn_q.weight",
                    vec![NE, N_HEAD * HD],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new("blk.0.attn_k.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new("blk.0.attn_v.weight", vec![NE, N_KV * HD], Fill::Rand(0.3)),
                TensorSpec::new(
                    "blk.0.attn_output.weight",
                    vec![N_HEAD * HD, NE],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    "blk.0.ffn_gate_inp.weight",
                    vec![NE, N_EXP],
                    Fill::Rand(0.3),
                ),
                TensorSpec::new(
                    "blk.0.ffn_gate_exps.weight",
                    vec![NE, NFF, N_EXP],
                    Fill::Rand(0.2),
                ),
                TensorSpec::new(
                    "blk.0.ffn_up_exps.weight",
                    vec![NE, NFF, N_EXP],
                    Fill::Rand(0.2),
                ),
                TensorSpec::new(
                    "blk.0.ffn_down_exps.weight",
                    vec![NFF, NE, N_EXP],
                    Fill::Rand(0.2),
                ),
            ];
            if has_qknorm {
                tensors.push(TensorSpec::new(
                    "blk.0.attn_q_norm.weight",
                    vec![HD],
                    Fill::Gain,
                ));
                tensors.push(TensorSpec::new(
                    "blk.0.attn_k_norm.weight",
                    vec![HD],
                    Fill::Gain,
                ));
            }
            if has_bias {
                tensors.push(TensorSpec::new(
                    "blk.0.exp_probs_b.bias",
                    vec![N_EXP],
                    Fill::Rand(0.1),
                ));
            }
            if has_shexp {
                tensors.push(TensorSpec::new(
                    "blk.0.ffn_gate_shexp.weight",
                    vec![NE, NFF],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    "blk.0.ffn_up_shexp.weight",
                    vec![NE, NFF],
                    Fill::Rand(0.2),
                ));
                tensors.push(TensorSpec::new(
                    "blk.0.ffn_down_shexp.weight",
                    vec![NFF, NE],
                    Fill::Rand(0.2),
                ));
            }

            let model = SyntheticModel { meta, tensors };
            let (g, cfg) = open_synthetic(&format!("moe-router-role-{arch}"), &model);
            let spy = SpyCpu {
                inner: infr_cpu::CpuBackend::new(),
                graphs: std::sync::Mutex::new(Vec::new()),
            };
            let ec = EngineConfig::default();
            let embd = std::sync::OnceLock::new();
            let mut state = None;
            let mut tap = crate::seam::routing::RouteTap {
                forced: None,
                scores: false,
                taken: Vec::new(),
            };
            super::generate_dense_backend_bound(
                None,
                &spy,
                &crate::seam::cpu_upload_bind(&spy.inner),
                &g,
                &cfg,
                &ec,
                TokenEmbd::new(&embd, &g, &cfg),
                None,
                &[1, 2],
                1,
                |_| {},
                &mut state,
                64,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(&mut tap),
            )
            .unwrap_or_else(|e| panic!("{arch}: {e:#}"));

            let graphs = spy.graphs.lock().unwrap();
            assert!(!graphs.is_empty(), "{arch}: no graph compiled");
            let mut saw_route = false;
            let mut saw_ffn = false;
            for graph in graphs.iter() {
                let mut router_weights = Vec::new();
                for op in &graph.ops {
                    match op {
                        Op::MoeRoute { router, .. } => {
                            saw_route = true;
                            router_weights.push(*router);
                            assert_eq!(
                                classify(graph, op),
                                Some((OpRole::Router, "MoeRoute", [None, None])),
                                "{arch}: MoeRoute must classify as OpRole::Router"
                            );
                        }
                        Op::MoeFfn { router, .. } => {
                            saw_ffn = true;
                            router_weights.push(*router);
                            assert_eq!(
                                classify(graph, op),
                                Some((OpRole::Linear, "MoeFfn", [None, None])),
                                "{arch}: MoeFfn must classify as OpRole::Linear"
                            );
                        }
                        _ => {}
                    }
                }
                for op in &graph.ops {
                    if let Op::Linear { weight, .. } = op {
                        assert!(
                            !router_weights.contains(weight),
                            "{arch}: bare Op::Linear must never reference router weight {weight:?}"
                        );
                    }
                }
            }
            assert!(saw_route && saw_ffn, "{arch}: expected MoeRoute and MoeFfn");
        }
    }
}
