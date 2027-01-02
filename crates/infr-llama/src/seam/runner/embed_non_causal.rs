//! Full-sequence single-pass non-causal forward for bidirectional embedding encoders
//! (`nomic-bert`, `nomic-bert-moe`, `gemma-embedding`, `gemma-embedding2`, and non-causal
//! `llama-embed`): embeds all `prompt.len()` tokens together under bidirectional masks, reads
//! post-layer-stack hidden states via `h_out`, pools, optionally projects through `dense_2` /
//! `dense_3` (`gemma-embedding`), and L2-normalizes.

use super::build::{BuildArgs, BuildCx, build_graph};
use super::embed::EmbedAccum;
use super::{SessionBufs, bind_layer_io, f32d, upload_step_inputs};
use crate::seam::TokenEmbd;
use crate::seam::job::EmbedTap;
use crate::{Config, GenStats, l2_normalize};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorDesc;

pub(super) struct EmbedNonCausalCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) prompt: &'a [u32],
    pub(super) ne: usize,
    pub(super) tap: EmbedTap<'a>,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) cached: &'a mut Vec<u32>,
    pub(super) written_end: &'a mut usize,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run the whole sequence in one bidirectional graph pass, pool, and L2-normalize.
pub(super) fn embed_non_causal(cx: EmbedNonCausalCtx<'_>) -> AResult<(Vec<u32>, GenStats)> {
    let EmbedNonCausalCtx {
        be,
        c,
        token_embd,
        prompt,
        ne,
        tap,
        bufs,
        cached,
        written_end,
        build,
    } = cx;
    let m = prompt.len();
    if c.kokoro && m > c.n_ctx_train {
        return Err(crate::ContextOverflow {
            prompt: m,
            r#gen: 0,
            max_ctx: c.n_ctx_train,
        }
        .into());
    }
    let in_dim = if c.kokoro { c.n_embd_tok } else { ne };
    let scale = c.embed_scale();
    let mut hidden_vals = Vec::with_capacity(m * in_dim);
    let token_embd = token_embd.get()?;
    for &tok in prompt {
        let base = tok as usize * ne;
        hidden_vals.extend(token_embd[base..base + in_dim].iter().map(|&x| x * scale));
    }
    let positions: Vec<i32> = (0..m as i32).collect();
    let out_dim = c.embed_out_dim();
    let hidden_buf = be
        .alloc(m * in_dim * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(m * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let h_buf = be
        .alloc(m * out_dim * 4, BufferUsage::Readback)
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(&hidden_vals))
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&positions))
        .map_err(|e| anyhow!("{e}"))?;

    let (eg, eh) = build_graph(
        build,
        BuildArgs {
            batch: m,
            start_pos: 0,
            logits_rows: 0,
            denoise: false,
            gpu_sc: None,
            dyn_sc_scale: false,
            h_rows: m,
            h_embed: true,
            gpu_argmax: false,
            gpu_sample: false,
            gpu_penalties: false,
            copy_logits_to_host: false,
            use_ids: false,
            replay_only: false,
            mtp_verify: false,
            span: None,
            layer_taps: Vec::new(),
            shared_kv_tap: Vec::new(),
            eb_sample: false,
            eb_stats: false,
            sparse_sc: false,
            sc_fused: false,
        },
    );
    let plan = be.compile(&eg).map_err(|e| anyhow!("{e}"))?;
    let step_bufs = upload_step_inputs(be, &eh)?;
    let mut eb = Bindings::new();
    if c.kokoro {
        eb.bind(
            eh.kokoro_tok_in
                .expect("kokoro non-causal build has kokoro_tok_in"),
            hidden_buf.as_ref(),
        );
    } else {
        eb.bind(eh.hidden, hidden_buf.as_ref());
    }
    eb.bind(eh.positions, pos_buf.as_ref());
    bind_layer_io(&mut eb, &eh, 0..c.n_layer, &bufs, &step_bufs[..]);
    eb.bind(
        eh.h_out.expect("non-causal embed build has h_out"),
        h_buf.as_ref(),
    );

    let t0 = std::time::Instant::now();
    be.execute(plan.as_ref(), &eb)?;
    let mut h_rows = vec![0.0f32; m * out_dim];
    be.download(h_buf.as_ref(), bytemuck::cast_slice_mut(&mut h_rows))
        .map_err(|e| anyhow!("{e}"))?;
    let prompt_secs = t0.elapsed().as_secs_f64();

    let mut accum = EmbedAccum::new(tap.pooling, out_dim, m)?;
    accum.push_rows(&h_rows, 0);
    let mut pooled = if c.gemma_embedding
        && (build.layout.dense_2.is_some() || build.layout.dense_3.is_some())
    {
        apply_dense_out(be, c, &bufs, build, accum.finish_unnormalized())?
    } else {
        accum.finish_unnormalized()
    };
    l2_normalize(&mut pooled);
    *tap.out = pooled;

    cached.clear();
    *written_end = 0;

    Ok((
        Vec::new(),
        GenStats {
            n_prompt: m,
            prompt_secs,
            n_gen: 0,
            decode_secs: 0.0,
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
    ))
}

/// Apply `gemma-embedding`'s post-pooling `dense_2` / `dense_3` linear projection layers before L2
/// normalization, matching `llama_graph_context::build_dense_out`.
fn apply_dense_out(
    be: &dyn Backend,
    c: &Config,
    bufs: &SessionBufs<'_>,
    build: &BuildCx<'_>,
    pooled: Vec<f32>,
) -> AResult<Vec<f32>> {
    let mut g = Graph::new();
    let x_in = g.input(f32d(pooled.len()));
    let mut cur = x_in;
    let mut cur_dim = pooled.len();
    let mut weight_binds = Vec::new();
    let mut weight_scales = std::collections::HashMap::new();

    let stages = [
        (build.layout.dense_2, c.dense_2_feat_out),
        (build.layout.dense_3, c.n_embd),
    ];
    let last_stage = if build.layout.dense_3.is_some() { 1 } else { 0 };
    for (idx, (slot_opt, out_dim)) in stages.into_iter().enumerate() {
        let Some(slot) = slot_opt else {
            continue;
        };
        let (dt, numel) = build.wspecs[slot];
        let w = g.weight(TensorDesc::new(vec![numel], dt));
        if let Some(&s) = build.layout.weight_scales.get(&slot) {
            weight_scales.insert(w, s);
        }
        let dst = if idx == last_stage {
            g.output(f32d(out_dim))
        } else {
            g.internal(f32d(out_dim))
        };
        g.push(Op::Linear {
            x: cur,
            weight: w,
            dst,
            m: 1,
            in_f: cur_dim as u32,
            out_f: out_dim as u32,
            w_off: 0,
        });
        weight_binds.push((w, slot));
        cur = dst;
        cur_dim = out_dim;
    }
    super::build::apply_weight_scales(&mut g, &weight_scales);

    let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
    let in_buf = be
        .alloc(pooled.len() * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let out_buf = be
        .alloc(cur_dim * 4, BufferUsage::Readback)
        .map_err(|e| anyhow!("{e}"))?;
    be.upload(in_buf.as_ref(), bytemuck::cast_slice(&pooled))
        .map_err(|e| anyhow!("{e}"))?;

    let mut b = Bindings::new();
    b.bind(x_in, in_buf.as_ref());
    for (w_id, slot) in weight_binds {
        b.bind(w_id, bufs.wbufs[slot].as_ref());
    }
    b.bind(cur, out_buf.as_ref());
    be.execute(plan.as_ref(), &b)?;

    let mut out = vec![0.0f32; cur_dim];
    be.download(out_buf.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(out)
}
