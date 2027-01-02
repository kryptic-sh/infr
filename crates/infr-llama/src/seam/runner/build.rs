//! One call's graph builder: what each build is asked for.
use super::handles::EbSampleHandles;
use super::layer::{LayerCtx, emit_layer};
use super::prologue::{PrologueCtx, emit_prologue};
use super::scratch::declare_scratch;
use super::setup::DevicePenalties;
use super::tail::{TailCtx, emit_hc_head, emit_lm_head};
use super::weight_order::{DeclareCtx, Declared, Ones, declare_weights};
use super::{DecodeHandles, LayerSlice, f32_2d, f32d};
use crate::Config;
use crate::seam::routing::{RouteAsk, RouteHandles};
use infr_core::backend::{Backend, Buffer};
use infr_core::graph::{Activation, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::collections::HashMap;

/// What one graph is built for.
pub(super) struct BuildArgs {
    pub(super) batch: usize,
    pub(super) start_pos: usize,
    pub(super) logits_rows: usize,
    pub(super) denoise: bool,
    pub(super) gpu_sc: Option<bool>,
    pub(super) dyn_sc_scale: bool,
    pub(super) h_rows: usize,
    /// True when `h_out` is used for sequence embedding extraction (sized by
    /// `Config::embed_out_dim()`); false when used for MTP `h_tap` (sized by `n_embd`).
    pub(super) h_embed: bool,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
    pub(super) gpu_penalties: bool,
    // Append an in-graph `Op::Copy` from `logits` (post-softcap) into a host-visible
    // Output (`DecodeHandles::logits_host`) when the LM head writes a device-local
    // buffer and the host will read this step's logits.
    pub(super) copy_logits_to_host: bool,
    // build the graph input as TOKEN IDS + an in-graph EmbedGather (gpu_embed
    // callers) instead of the host-embedded f32 `hidden` rows.
    pub(super) use_ids: bool,
    // Sets `Graph::replay_only` — `true` only for the position-0 record-once decode plan built by
    // `decode::replay::record_plan`, so position-gated ops like `Op::AttnTemp` are emitted from
    // position 0 for dynamic replay (and for backends without a dynamic kernel to refuse).
    pub(super) replay_only: bool,
    // Sets `Graph::mtp_verify` — see that field's doc. `true` from the speculative-VERIFY
    // call site in `verify` (`ForwardJob::verify` is `Some`) and from a batched prefill of rows
    // plain generation decoded (`ForwardJob::decoded_rows`); `false` from every other caller
    // (decode loop, ordinary batched prefill, DG denoise).
    pub(super) mtp_verify: bool,
    // LAYER SPAN: emit the ops for `span` only, and carry the residual stream in a caller-owned
    // buffer instead of graph scratch — `hidden` becomes an `Input` the caller binds and the ops
    // mutate in place, so a span that is not the whole model can be chained with the spans around
    // it (`Capabilities::graph_input_inplace` is what makes that chaining real; the seam's
    // layer-major prefill is the caller). `None` = the whole model with `hidden` as scratch — every
    // other call site.
    pub(super) span: Option<std::ops::Range<usize>>,
    // Multi-layer post-layer residual taps (`[batch, layer_taps.len() * n_embd]`): empty for all
    // ordinary callers (zero overhead).
    pub(super) layer_taps: Vec<usize>,
    // Target attention layers whose post-RoPE/post-norm K and V rows are exported for
    // `gemma4-assistant` shared KV: empty for all ordinary callers (zero overhead).
    pub(super) shared_kv_tap: Vec<usize>,
    // Append a folded `Op::EbSample` over the graph's `logits` (DiffusionGemma denoise): reads a
    // new `draws` Input and writes the argmax/entropy/sampled outputs (`DecodeHandles::eb`), so
    // the sampler reduction runs in the step's own submit.
    pub(super) eb_sample: bool,
    // Also write the sampler's per-row `max z` and `Z` (`DecodeHandles::eb.max/z`).
    pub(super) eb_stats: bool,
    // EXPERIMENTAL (`kernels.exp_sparse_sc`, off by default): build the in-graph
    // self-conditioning with `Op::ExpSparseSoft` (row top-K probabilities + weighted embedding
    // gather, writing the row dropped mass to `DecodeHandles::sc_dropped`) instead of the dense
    // `Op::Softmax` + `sc_embT` GEMM. Only meaningful with `gpu_sc == Some(true)`.
    pub(super) sparse_sc: bool,
    // Build the dense in-graph self-conditioning as one `Op::SoftmaxLinear` — the softmax applied
    // to the `sc_embT` GEMM's operand as it loads it, normalised by the previous step's sampler
    // statistics (`DecodeHandles::sc_max`/`sc_z`, inputs the caller binds to the previous step's
    // `Op::EbSample` outputs) — instead of `Op::Softmax` then `Op::Linear`. Set only where the
    // backend answers `Backend::sc_softmax_linear` for this shape, with `eb_stats` on and
    // `sparse_sc` off: the plan then declares the two extra inputs and reads the statistics.
    pub(super) sc_fused: bool,
}

/// What every build of one call reads: the model, the session's formats and sizes, and the
/// switches the call settled.
pub(super) struct BuildCx<'a> {
    pub(super) c: &'a Config,
    pub(super) e2b: bool,
    pub(super) ne: usize,
    pub(super) nh: usize,
    pub(super) npl: usize,
    pub(super) nff: usize,
    pub(super) max_qrow: usize,
    pub(super) max_kvrow: usize,
    pub(super) mla_qrow: usize,
    pub(super) mla_key_len: usize,
    pub(super) gemma4: bool,
    pub(super) act: Activation,
    pub(super) max_ctx: usize,
    pub(super) kv_ring: bool,
    pub(super) ring_ubatch: usize,
    pub(super) be: &'a dyn Backend,
    pub(super) k_fmt: DType,
    pub(super) v_fmt: DType,
    pub(super) rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) gpu_ple: bool,
    pub(super) wspecs: &'a [(DType, usize)],
    pub(super) layout: &'a crate::seam::weights::WeightLayout,
    pub(super) layer_has_epb: &'a [bool],
    pub(super) has_wv: &'a [bool],
    pub(super) has_wk: &'a [bool],
    pub(super) has_q_norm: &'a [bool],
    pub(super) has_k_norm: &'a [bool],
    pub(super) has_q_norm_b: &'a [bool],
    pub(super) has_k_norm_b: &'a [bool],
    pub(super) has_layer0_attn_norm: bool,
    pub(super) has_attn_norm_2: &'a [bool],
    pub(super) has_attn_post_norm: &'a [bool],
    pub(super) has_ffn_post_norm: &'a [bool],
    pub(super) has_tok_embd: bool,
    pub(super) has_lm_head: bool,
    pub(super) has_tok_norm: bool,
    pub(super) has_ffn_gate: &'a [bool],
    pub(super) has_fused_ffn_up: &'a [bool],
    pub(super) has_sinks: &'a [bool],
    pub(super) has_disk_wqkv: &'a [bool],
    pub(super) has_attn_gate: &'a [bool],
    pub(super) has_ssm_conv_bias: &'a [bool],
    pub(super) has_ssm_norm: &'a [bool],
    pub(super) has_attn_out_bias: &'a [bool],
    pub(super) has_ffn_gate_bias: &'a [bool],
    pub(super) has_ffn_up_bias: &'a [bool],
    pub(super) has_ffn_down_bias: &'a [bool],
    pub(super) has_latent_moe: &'a [bool],
    pub(super) has_routed_norm: &'a [bool],
    pub(super) has_ungated_exps: &'a [bool],
    pub(super) has_type_embd: bool,
    pub(super) fuse_qkv: bool,
    pub(super) fuse_gu: bool,
    pub(super) shexp_wgu: bool,
    pub(super) gpu_embed: bool,
    pub(super) untied_lm: bool,
    pub(super) delta_strided_ok: bool,
    pub(super) attn_strided_ok: bool,
    pub(super) attn_bias_ok: bool,
    pub(super) fuse_gated_rmsnorm: bool,
    pub(super) out_scale: &'a [Option<f32>],
    pub(super) dec_out_scale: &'a [Option<f32>],
    pub(super) route_ask: Option<RouteAsk>,
    pub(super) sampler: crate::sampling::Sampler,
    pub(super) gpu_penalties: Option<DevicePenalties>,
    pub(super) q4_ple: Option<crate::Qwen4PleMeta>,
    pub(super) dsv41_engram: Option<crate::Dsv41EngramMeta>,
}

/// Build a forward graph for `batch` tokens starting at absolute position `start_pos`.
/// `batch = 1` is the normal decode path; `batch > 1` is the batched-prefill path.
/// Scratch tensors scale by `batch`; the LM head runs on the last `logits_rows` tokens —
/// 1 everywhere except speculative VERIFY, which needs the distribution after every
/// candidate, and the teacher-forced harness's prefill head, which may ask for any trailing
/// run of a chunk's rows (logits output = [logits_rows, vocab], 0 <= logits_rows <= batch).
/// `logits_rows == 0` builds a HEADLESS graph (no logits Output, no LM-head tail at all) —
/// the batched-prefill chunks, whose logits nothing consumes.
/// `denoise`: build the DiffusionGemma canvas-denoise variant of this layer stack instead of
/// the ordinary causal forward — see docs/models/diffusion-gemma.md's "Seam extensions". `batch` is
/// the canvas length C, `start_pos` the prompt length P (unchanged meaning: WriteKv still lands at
/// row P, Attention's kv_len is still `start_pos+batch` = P+C, positions are still bound per-row
/// P..P+C-1 by the caller) — ONLY the attention mask and the per-layer output scalar change. Only
/// the denoise call (`denoise.rs`) passes `true`. `gpu_sc`: DiffusionGemma in-graph
/// self-conditioning, for speed (see the reference's `dg_canvas_embed`) — `None` for every ordinary
/// caller (CPU denoise included: it keeps the host `diffusion_self_cond` path, so `hidden` is
/// already the fully-baked residual). `Some(sc_on)` from the Vulkan AND Metal denoise call sites:
/// `hidden` there holds the RAW scaled canvas embedding (no SC add, no norm) and this flag
/// additionally emits the SC subgraph (`sc_on == true`) and/or the weightless canvas-embed
/// post-norm (always, when `Some`) INSIDE the graph. Baked into the cached plan (the `(cc,p,sc_on)`
/// key — see `DenoiseCache`) rather than a runtime gate, so the compiled graph never branches at
/// execute time. `h_tap` (MTP, issue #33): also expose the LM-head input as a second graph Output
/// (`DecodeHandles::h_out`) — see that field's doc. `true` from the decode loop and the
/// speculative-VERIFY call, when their caller passed `h_out: Some(_)` to `generate_dense_backend`,
/// and from either prefill path for `h_fed`.
/// `dyn_sc_scale` (Vulkan & Metal perf, which keeps the self-conditioning logits on the device
/// between steps via `ScMode::Ping`): only meaningful when `gpu_sc == Some(true)`. `true` declares
/// an EXTRA 1-element Input (`DecodeHandles::temp_inv`) and wires it as the SC subgraph's
/// `Op::Softmax::scale_buf` instead of baking `scale: 1.0` — the denoise call site uploads a
/// 4-byte scalar there each step instead of premultiplying + reuploading the whole
/// `[batch, vocab]` `sc_logits_in`. `false` for every other call site. What remains here is
/// one-time wiring of handles into the prologue's, the layers' and the head's contexts, so it is
/// not cut further.
pub(super) fn build_graph(bx: &BuildCx<'_>, args: BuildArgs) -> (Graph, DecodeHandles) {
    let BuildCx {
        c,
        ne,
        nh: _,
        npl,
        nff,
        gemma4,
        act,
        max_ctx,
        k_fmt,
        gpu_ple,
        wspecs,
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
        gpu_penalties: bx_gpu_penalties,
        ..
    } = *bx;
    let BuildArgs {
        batch,
        start_pos,
        logits_rows,
        denoise,
        gpu_sc,
        h_rows,
        h_embed,
        gpu_argmax,
        gpu_sample,
        gpu_penalties,
        copy_logits_to_host,
        eb_sample,
        eb_stats,
        sparse_sc,
        sc_fused,
        ref layer_taps,
        ref shared_kv_tap,
        ..
    } = args;
    let LayerSpan {
        l_first,
        l_end,
        hc_carry,
    } = layer_span(bx, &args);
    let mut g = new_graph(c, &args);
    let GraphInputs {
        tok_ids,
        kokoro_tok_in,
        hidden,
        positions,
        rope_freqs,
        yarn_ff,
        pl_gathered,
        pl_tok_in,
        q4_ple_in,
        q4_ple_state,
        dsv41_engram_in,
        hy_v4_flash_engram_valid_in,
        sc_logits_in,
        sc_max_in,
        sc_z_in,
        temp_inv_id,
    } = declare_inputs(&mut g, bx, &args, l_first..l_end);
    let (k_cache, v_cache, comp) = declare_kv(&mut g, bx, l_first..l_end);
    // The compressor plan of this graph's positions, per tier, with the per-step inputs it
    // declares (`crate::seam::dsv4_emit::Dsv4Tiers`).
    let mut step_i32: Vec<(TensorId, Vec<i32>)> = Vec::new();
    let mut step_f32: Vec<(TensorId, Vec<f32>)> = Vec::new();
    let mut route_h: Vec<RouteHandles> = Vec::new();
    // The positions the query rope reads: `positions`, unless a test planted a bug there.
    #[cfg(feature = "mutations")]
    let q_positions =
        crate::mutation::query_positions(c, &mut g, positions, start_pos, batch, &mut step_i32);
    #[cfg(not(feature = "mutations"))]
    let q_positions = positions;
    let dsv4_tiers = (c.deepseek4 && !c.deepseek41).then(|| {
        crate::seam::dsv4_emit::Dsv4Tiers::new(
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
    let dsv41_tiers = c.deepseek41.then(|| {
        crate::seam::dsv41_emit::Dsv41Tiers::new(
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
    let qsa_tier = (c.qwen4exp
        && c.indexer_kpool > 0
        && (l_first..l_end).any(|l| c.is_qwen4exp_attn_layer(l) && c.layer_compress_ratio(l) > 0))
    .then(|| super::qsa::QsaTier::new(&mut g, c, start_pos, batch, &mut step_i32, &mut step_f32));
    let msa_tier = (c.minimax_m3 && (l_first..l_end).any(|l| c.is_msa_layer(l)))
        .then(|| super::msa::MsaTier::new(&mut g, c, start_pos, batch));
    let hy_v4_flash_kpool = (c.hy_v4_flash
        && c.has_indexer()
        && (l_first..l_end).any(|l| c.is_indexer_full(l)))
    .then(|| {
        super::mla::HyV4FlashKpool::new(&mut g, c, start_pos, batch, &mut step_i32, &mut step_f32)
    });
    let kpool_tier =
        (c.glm5_next && c.indexer_kpool > 0 && (l_first..l_end).any(|l| c.has_full_indexer(l)))
            .then(|| super::kpool::KpoolTier::new(&mut g, c, start_pos, batch, &mut step_i32));

    let cx = DeclareCtx {
        c,
        wspecs,
        layout: bx.layout,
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
        gpu_ple,
        gpu_sc,
        batch,
    };
    let Declared {
        weights,
        weight_bufs,
        lw,
        w_out_norm,
        w_out_norm_b,
        output_res_score,
        w_lm,
        pos_embd,
        tok_norm,
        tok_norm_b,
        tok_embd_proj,
        tok_embd_proj_b,
        tok_type_b,
        fc: _,
        enc_output_norm: _,
        nextn_proj_pre: _,
        nextn_proj_post: _,
        hc_head,
        q4_hc_head,
        w_embd,
        w_ple,
        self_cond,
        mp_w,
        pn_w,
        altup_proj,
        altup_unembd_proj,
        ones:
            Ones {
                v: v_ones,
                altup: altup_ones,
                router: router_ones,
                qk: qk_ones,
                hc: hc_ones,
                engram_lookup: engram_lookup_ones,
                ln_zero,
            },
        mla_q_gain,
        ix_q_gain,
        hadamard,
        exl3_signs,
        weight_scales,
    } = declare_weights(&mut g, &cx, l_first..l_end);
    // `logits_rows == 0`: a HEADLESS graph — the chunked batched-prefill path,
    // whose per-chunk logits nothing ever consumes (the sampler reads the decode loop's own
    // fresh logits for the LAST prompt token; earlier rows' logits were always discarded).
    // No logits Output is declared and the whole LM-head tail (output_norm RmsNorm over the
    // chunk, last-row Copy, vocab-wide Linear, Softcap, sampling ops) is skipped — the
    // graph's effect is purely its KV writes.
    let out_vocab = c.effective_output_vocab();
    let logits = (logits_rows > 0).then(|| g.output(f32d(out_vocab * logits_rows)));

    let s = declare_scratch(&mut g, bx, batch, start_pos, hc_carry, exl3_signs);
    let hn = s.hn;
    let exl3_rot = &s.exl3_rot;
    // One dense transformer projection: `dst = x · Wᵀ`, between its rotations when native.
    let lin = |g: &mut Graph,
               x: TensorId,
               weight: TensorId,
               dst: TensorId,
               m: usize,
               in_f: usize,
               out_f: usize| match exl3_rot {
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
    let eps = c.rms_eps;
    // The sparse SC plan's per-row dropped probability mass: an `Op::ExpSparseSoft` output the
    // denoise call site reads back to report the error bound.
    let sc_dropped = (gpu_sc == Some(true) && sparse_sc).then(|| g.output(f32d(batch)));
    let pro = PrologueCtx {
        c,
        batch,
        l_first,
        ne,
        nff,
        npl,
        eps,
        hidden,
        hn,
        positions,
        kokoro_tok_in,
        tok_ids,
        w_embd,
        pos_embd,
        tok_norm,
        tok_norm_b,
        tok_embd_proj,
        tok_embd_proj_b,
        tok_type_b,
        ln_zero,
        pl_gathered,
        w_ple,
        pl_tok_in,
        hadamard: &hadamard,
        mp_w,
        pn_w,
        gpu_sc,
        sparse_sc,
        sc_fused,
        sc_logits_in,
        sc_max: sc_max_in,
        sc_z: sc_z_in,
        sc_dropped,
        self_cond: &self_cond,
        temp_inv_id,
        router_ones,
        altup_proj,
        hc: s.hc,
    };
    let per_layer_inp = emit_prologue(&mut g, &pro);

    let lc = LayerCtx {
        c,
        ne,
        npl,
        gemma4,
        act,
        fuse_qkv,
        has_disk_wqkv,
        delta_strided_ok,
        attn_strided_ok,
        attn_bias_ok,
        fuse_gated_rmsnorm,
        out_scale,
        dec_out_scale,
        route_ask,
        batch,
        start_pos,
        denoise,
        eps,
        s: &s,
        hidden,
        positions,
        rope_freqs,
        yarn_ff,
        tok_ids,
        k_cache: &k_cache,
        v_cache: &v_cache,
        comp: &comp,
        dsv4_tiers: &dsv4_tiers,
        dsv41_tiers: &dsv41_tiers,
        qsa_tier: qsa_tier.as_ref(),
        msa_tier: msa_tier.as_ref(),
        hy_v4_flash_kpool,
        kpool_tier: kpool_tier.as_ref(),
        q_positions,
        per_layer_inp,
        q4_ple_in,
        q4_ple_state,
        dsv41_engram_in,
        hy_v4_flash_engram_valid_in,
        v_ones,
        qk_ones,
        hc_ones,
        router_ones,
        altup_ones,
        engram_lookup_ones,
        ln_zero,
        mla_q_gain,
        ix_q_gain,
        hadamard: &hadamard,
        shared_kv_tap,
        weight_scales: &weight_scales,
    };
    let layer_taps_out =
        (!layer_taps.is_empty()).then(|| g.output(f32d(batch * layer_taps.len() * ne)));
    let mut shared_kv_out = Vec::new();
    let mut last_mla_key_mask = None;
    for l in l_first..l_end {
        let layer_w = if c.kokoro { &lw[0] } else { &lw[l - l_first] };
        emit_layer(
            &mut g,
            &lc,
            l,
            layer_w,
            &lin,
            &mut route_h,
            &mut shared_kv_out,
            &mut last_mla_key_mask,
        );
        if let Some(taps_out) = layer_taps_out {
            let total_w = (layer_taps.len() * ne) as u32;
            for (tap_idx, &tap_l) in layer_taps.iter().enumerate() {
                if tap_l == l {
                    g.push(Op::CopyStrided {
                        src: hidden,
                        src_off: 0,
                        src_stride: ne as u32,
                        dst: taps_out,
                        dst_off: (tap_idx * ne) as u32,
                        dst_stride: total_w,
                        rows: batch as u32,
                        n: ne as u32,
                    });
                }
            }
        }
    }
    let tail = TailCtx {
        c,
        batch,
        start_pos,
        ne,
        eps,
        logits_rows,
        h_rows,
        h_embed,
        copy_logits_to_host,
        gpu_argmax,
        gpu_sample,
        gpu_penalties: gpu_penalties.then_some(bx_gpu_penalties).flatten(),
        sampler,
        hidden,
        hn,
        res_bank: s.res_bank,
        res_cur: s.res_cur,
        output_res_score,
        logits,
        w_out_norm,
        w_out_norm_b,
        w_lm,
        hadamard: &hadamard,
        hc_head,
        q4_hc_head,
        altup_unembd_proj,
        hc_carry,
        hc_ones,
        ln_zero,
        hc: s.hc,
    };
    emit_hc_head(&mut g, &tail);
    let (h_out, logits_host, tok_id, u_in, pen_hist, pen_state) =
        emit_lm_head(&mut g, &tail, &mut step_f32);
    // DiffusionGemma: fold the entropy-bound sampler reduction into the denoise graph so it runs
    // in the same submit as the forward. Reads the final logits the LM head just wrote.
    let eb = if eb_sample {
        assert!(
            logits_rows > 0,
            "eb_sample requires a logits build (logits_rows > 0)"
        );
        let rows = logits_rows;
        let draws = g.input(f32d(rows + 1));
        let argmax = g.output(f32d(rows));
        let entropy = g.output(f32d(rows));
        let sampled = g.output(f32d(rows));
        let (max, z) = if eb_stats {
            (Some(g.output(f32d(rows))), Some(g.output(f32d(rows))))
        } else {
            (None, None)
        };
        g.push(Op::EbSample {
            x: logits.expect("eb_sample requires a logits build"),
            draws,
            dst_argmax: argmax,
            dst_entropy: entropy,
            dst_sampled: sampled,
            dst_max: max,
            dst_z: z,
            rows: rows as u32,
            n: out_vocab as u32,
        });
        Some(EbSampleHandles {
            draws,
            argmax,
            entropy,
            sampled,
            max,
            z,
        })
    } else {
        None
    };
    #[cfg(feature = "mutations")]
    crate::mutation::drop_last_mla_key(c, &mut g, start_pos, &mut step_i32);
    apply_weight_scales(&mut g, &weight_scales);
    (
        g,
        DecodeHandles {
            hidden,
            kokoro_tok_in,
            positions,
            rope_freqs,
            yarn_ff,
            pl_tok_in: if pl_gathered { None } else { pl_tok_in },
            q4_ple_in,
            q4_ple_state,
            dsv41_engram_in,
            hy_v4_flash_engram_valid_in,
            sc_logits: sc_logits_in,
            sc_embt: self_cond.embt,
            sc_dropped,
            sc_max: sc_max_in,
            sc_z: sc_z_in,
            temp_inv: temp_inv_id,
            logits,
            logits_host,
            h_out,
            layer_taps_out,
            shared_kv_out,
            tok_ids,
            u_in,
            pen_hist,
            pen_state,
            tok_id,
            k_cache,
            v_cache,
            comp,
            hc_resid: hc_carry.then_some(s.hc.hcr[0]),
            step_i32,
            step_f32,
            route: route_h,
            eb,
            weights,
            weight_bufs,
        },
    )
}

/// Insert an in-place `Op::Scale` immediately after every `Op::Linear` whose weight carries a
/// non-1.0 `.scale` tensor. Applied as a post-pass so every dense projection shares one rule.
pub fn apply_weight_scales(g: &mut Graph, weight_scales: &HashMap<TensorId, f32>) {
    if weight_scales.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(g.ops.len());
    for op in std::mem::take(&mut g.ops) {
        let scale_after = match op {
            Op::Linear {
                weight,
                dst,
                m,
                out_f,
                ..
            } => weight_scales
                .get(&weight)
                .copied()
                .map(|s| (dst, s, m * out_f)),
            _ => None,
        };
        out.push(op);
        if let Some((dst, s, n)) = scale_after {
            out.push(Op::Scale { x: dst, dst, s, n });
        }
    }
    g.ops = out;
}

/// The layers one graph holds, `l_first..l_end`, and whether it carries DeepSeek V4's widened
/// stream.
struct LayerSpan {
    l_first: usize,
    l_end: usize,
    hc_carry: bool,
}

/// The span `args` asks for, after refusing the builds it cannot carry.
fn layer_span(bx: &BuildCx<'_>, args: &BuildArgs) -> LayerSpan {
    let BuildCx { c, e2b, .. } = *bx;
    let BuildArgs {
        logits_rows,
        h_rows,
        h_embed: _,
        copy_logits_to_host,
        ref span,
        ..
    } = *args;
    let (l_first, l_end) = match span {
        Some(r) => (r.start, r.end),
        None => (0, c.n_layer),
    };
    // A partial span's last layer is not `output_norm`'s input, so a tail head over it would be
    // reading a half-computed residual stream. Every span caller is headless by construction
    // (batched prefill); this is the guard that keeps it that way.
    assert!(
        l_end == c.n_layer || (logits_rows == 0 && h_rows == 0),
        "a partial layer span cannot carry the tail head (logits_rows={logits_rows}, h_rows={h_rows})"
    );
    assert!(
        !copy_logits_to_host || logits_rows > 0,
        "cannot copy logits to host on a headless build (logits_rows={logits_rows})"
    );
    // A span past layer 0 needs a stack that can be entered at any layer
    // (`prefill::layer_stack_spannable`): gemma4-E2B's layer loop reads `per_layer_inp`, which
    // the PROLOGUE computes as a whole `[batch, n_layer*npl]` tensor, a gemma4 shared-KV layer
    // past `n_layer_kv_from_start` reads an earlier layer's cache, and a shared-indexer layer
    // (`hy_v4`) reuses an earlier full indexer layer's top-k mask, none of which a span
    // starting past layer 0 builds or binds. Layer-major prefill never asks for any of those;
    // reject them here rather than emit a graph with an unbound handle or missing key mask.
    assert!(
        l_first == 0 || super::prefill::layer_stack_spannable(c, e2b),
        "cannot start a layer span past layer 0: this layer stack is not spannable \
         (gemma4-E2B per-layer inputs are prologue-built; shared-KV and shared-indexer layers \
         read an earlier layer's state)"
    );
    assert!(
        !c.is_indexer_shared(l_first),
        "cannot start a layer span at layer {l_first}: it is a shared indexer layer without a \
         preceding full indexer layer in the span"
    );
    // DeepSeek V4's residual is the widened `[batch, hc_mult, n_embd]` stream, which only the
    // model head collapses back to `[batch, n_embd]`; `hidden` is just the embedding it is
    // widened from. A PARTIAL layer span therefore carries the wide stream itself, in a
    // caller-owned Input (`DecodeHandles::hc_resid`): the span that starts the stack widens
    // `hidden` into it, every span advances it in place, and no partial span runs the head.
    let hc_carry = (c.deepseek4 || c.qwen4exp || c.is_hy_v4_core() || c.glm5_next)
        && (l_first, l_end) != (0, c.n_layer);
    LayerSpan {
        l_first,
        l_end,
        hc_carry,
    }
}

/// An empty graph with the flags the backends read off it.
fn new_graph(c: &Config, args: &BuildArgs) -> Graph {
    let mut g = Graph::new();
    g.replay_only = args.replay_only;
    g.mtp_verify = args.mtp_verify;
    // A layer span is a part of the model's forward: it answers `has_routed_experts` for the
    // model, so a span without an expert layer lowers its Linears as the others do.
    g.part_of_routed = args.span.is_some() && (0..c.n_layer).any(|l| c.is_moe_layer(l));
    // DiffusionGemma: force the per-execute STATIC path for every graph of this model (see
    // `Graph::no_decode_replay`). The record-once replay's `_dyn` kernels agree with the
    // static recording only to float-reassociation noise; the entropy-bound denoise loop
    // chaotically amplifies that noise on the ONE committed-prefix KV row the decode loop
    // writes per prefill call (the frontier token) into different accepted tokens — default
    // and `INFR_SEAM_REPLAY=0` runs produced different text. Only the rows==1 decode
    // graph is ever replay-eligible anyway (batched prefill/denoise are rows>1), and DG has
    // no autoregressive decode loop — its per-prefill decode is exactly one token — so this
    // costs nothing while making both modes bit-identical.
    g.no_decode_replay = c.diffusion_gemma;
    #[cfg(feature = "mutations")]
    crate::mutation::opt_out_of_replay(c, &mut g);
    g
}

/// The graph's per-step Inputs ahead of the KV caches. `hidden` is an Internal instead where
/// the graph gathers the embedding itself, and so is `pl_tok_in` with `pl_gathered`.
struct GraphInputs {
    tok_ids: Option<TensorId>,
    kokoro_tok_in: Option<TensorId>,
    hidden: TensorId,
    positions: TensorId,
    rope_freqs: Option<TensorId>,
    yarn_ff: Option<TensorId>,
    pl_gathered: bool,
    pl_tok_in: Option<TensorId>,
    q4_ple_in: Option<TensorId>,
    q4_ple_state: Option<TensorId>,
    dsv41_engram_in: Option<TensorId>,
    hy_v4_flash_engram_valid_in: Option<TensorId>,
    sc_logits_in: Option<TensorId>,
    sc_max_in: Option<TensorId>,
    sc_z_in: Option<TensorId>,
    temp_inv_id: Option<TensorId>,
}

/// Declare them; the order fixes their tensor ids. `layers` is the span the graph holds.
fn declare_inputs(
    g: &mut Graph,
    bx: &BuildCx<'_>,
    args: &BuildArgs,
    layers: std::ops::Range<usize>,
) -> GraphInputs {
    let BuildCx {
        c,
        e2b,
        ne,
        npl,
        rf_buf,
        yff_buf,
        gpu_ple,
        ..
    } = *bx;
    let BuildArgs {
        batch,
        gpu_sc,
        dyn_sc_scale,
        use_ids,
        ref span,
        ..
    } = *args;
    // DeepSeek V4 hash-routed MoE: every such layer gathers its expert selection from its own
    // `ffn_gate_tid2eid` table BY TOKEN ID, so the graph needs the ids whether or not the
    // EMBEDDING is gathered on-device — `gpu_embed` gates on a `token_embd` dtype the gather
    // kernels cover, which a model can fail while still being hash-routed. The ids Input is
    // therefore declared for either reason; only `use_ids` also makes `hidden` an Internal.
    // On a host-embedded span (`use_ids == false`) the chunked prefill binds these ids from a
    // buffer of their own (`PfChunk::ids`), since its `input` then holds the f32 rows.
    let hash_gather = c.deepseek4 && layers.clone().into_iter().any(|l| c.is_hash_moe_layer(l));
    // GPU embed gather: `hidden` becomes an Internal computed by the Op::EmbedGather pushed
    // just before the first layer op (after the table weight handle is declared) — unless a
    // layer span asked for it in a caller-owned buffer, where the gather writes the Input.
    let tok_ids =
        (use_ids || hash_gather).then(|| g.input(TensorDesc::new(vec![batch], DType::I32)));
    let kokoro_tok_in = c.kokoro.then(|| g.input(f32d(batch * c.n_embd_tok)));
    let hidden = if (use_ids && span.is_none()) || c.kokoro {
        g.internal(f32_2d(batch, ne))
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
    // (model_proj GEMV + RMSNorm), in `emit_prologue`, once its weights are declared.
    // On-device per-layer gather (`gpu_ple` + a token-ids build): the rows become an
    // Internal filled by an Op::EmbedGather from the resident table — `pl_gathered` marks
    // that the driver must NOT bind it (DecodeHandles.pl_tok_in goes out as None).
    let pl_gathered = use_ids && gpu_ple;
    let pl_tok_in = if e2b {
        Some(if pl_gathered {
            g.internal(f32_2d(batch, c.n_layer * npl))
        } else {
            g.input(f32d(batch * c.n_layer * npl))
        })
    } else {
        None
    };
    let has_q4_ple = c
        .qwen4_ple
        .as_ref()
        .is_some_and(|p| (layers.start..layers.end).contains(&p.layer));
    let q4_ple_in = has_q4_ple.then(|| g.input(f32d(batch * ne)));
    let q4_ple_state = has_q4_ple
        .then(|| crate::seam::q4_ple_state_elems(c))
        .flatten()
        .map(|elems| g.input(f32d(elems)));
    let dsv41_engram_in = c.dsv41_engram.as_ref().and_then(|engram| {
        engram
            .layers
            .iter()
            .any(|l| (layers.start..layers.end).contains(l))
            .then(|| g.input(f32d(engram.layers.len() * batch * engram.row_width())))
    });
    let hy_v4_flash_engram_valid_in =
        (c.hy_v4_flash && dsv41_engram_in.is_some()).then(|| g.input(f32d(batch)));
    // The previous step's canvas logits `[batch, vocab]`. Without `dyn_sc_scale` the HOST
    // premultiplies them by temp_inv before upload (keeps `Op::Softmax`'s `scale` a constant 1.0
    // across steps whose temp_inv legitimately changes, so this same plan replays — see the
    // denoise call site).
    let sc_logits_in = if gpu_sc == Some(true) {
        Some(g.input(f32d(batch * c.vocab)))
    } else {
        None
    };
    // The fused SC plan's per-row sampler statistics: the previous step's `Op::EbSample` row `max`
    // and `Z` (`BuildArgs::sc_fused`), `[batch]` f32 Inputs the denoise call site binds to that
    // step's `EbBufs::max`/`z`. `None` on every plan that keeps `Op::Softmax` + `Op::Linear`.
    let sc_fused = gpu_sc == Some(true) && args.sc_fused;
    let sc_max_in = sc_fused.then(|| g.input(f32d(batch)));
    let sc_z_in = sc_fused.then(|| g.input(f32d(batch)));
    // Vulkan-only perf: the SC softmax's per-step temperature divisor, read from a 4-byte
    // device buffer instead of baked into the plan (see `dyn_sc_scale`'s doc on `build_graph`
    // and `Op::Softmax::scale_buf`). `None` keeps the SC subgraph's Softmax at the original
    // `scale: 1.0` (host-premultiplied `sc_logits_in` — Metal's path).
    let temp_inv_id = if gpu_sc == Some(true) && dyn_sc_scale {
        Some(g.input(f32d(1)))
    } else {
        None
    };
    GraphInputs {
        tok_ids,
        kokoro_tok_in,
        hidden,
        positions,
        rope_freqs,
        yarn_ff,
        pl_gathered,
        pl_tok_in,
        q4_ple_in,
        q4_ple_state,
        dsv41_engram_in,
        hy_v4_flash_engram_valid_in,
        sc_logits_in,
        sc_max_in,
        sc_z_in,
        temp_inv_id,
    }
}

/// The K/V cache Inputs (or recurrent state) and V4's compressed-tier Inputs for `layers`.
fn declare_kv(
    g: &mut Graph,
    cx: &BuildCx<'_>,
    layers: std::ops::Range<usize>,
) -> (
    LayerSlice<TensorId>,
    LayerSlice<TensorId>,
    LayerSlice<Vec<TensorId>>,
) {
    let BuildCx {
        c,
        max_ctx,
        kv_ring,
        ring_ubatch,
        be,
        k_fmt,
        v_fmt,
        ..
    } = *cx;
    // KV cache dtype: f16 by default (halves memory vs f32, tightens CPU↔GPU parity); Q8_0
    // per-side when the runner enabled it (see `k_fmt`/`v_fmt` at the cache alloc). ONLY the
    // persistent caches take this dtype — the roped q16/k16 staging stays f16
    // (`qk_norm_rope`/`rope_f16` write f16; a Q8_0 decl there would lie to any backend that
    // trusts it, and the Vulkan kv-write peephole fuses on the f16 decl).
    let kd = |n: usize| TensorDesc::new(vec![n], k_fmt);
    let vd = |n: usize| TensorDesc::new(vec![n], v_fmt);
    // Recurrent layers (qwen35 DeltaNet, LFM short convolution) have no KV cache —
    // `k_cache[l]`/`v_cache[l]` instead declare that layer's state Inputs (see the matching
    // alloc in `session_init::alloc_kv`, `Config::recurrent_state_elems`, and the
    // `MixerW::DeltaNet` / `MixerW::ShortConv` emits in `layer`).
    let mut k_cache = Vec::new();
    let mut v_cache = Vec::new();
    for l in layers.clone() {
        if let Some((k_elems, v_elems)) = c.recurrent_state_elems(l) {
            k_cache.push(g.input(f32d(k_elems)));
            v_cache.push(g.input(f32d(v_elems)));
            continue;
        }
        // Declared rows MUST equal the session's allocation — same widths from the same helper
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
    let comp: Vec<Vec<TensorId>> = layers
        .clone()
        .map(|l| {
            crate::seam::dsv4_comp_bufs(c, l, max_ctx, k_fmt)
                .iter()
                .map(|b| g.input(TensorDesc::new(vec![b.elems], b.dtype)))
                .collect()
        })
        .collect();

    (
        LayerSlice::new(layers.start, k_cache),
        LayerSlice::new(layers.start, v_cache),
        LayerSlice::new(layers.start, comp),
    )
}
