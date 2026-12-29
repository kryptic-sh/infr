//! Full-sequence single-pass non-causal forward for bidirectional embedding encoders
//! (`nomic-bert`, `nomic-bert-moe`): embeds all `prompt.len()` tokens together under
//! `AttnMask::Canvas { lo: 0 }`, reads post-layer-stack hidden states via `h_out`, pools, and
//! L2-normalizes.

use super::build::{BuildArgs, BuildCx, build_graph};
use super::embed::EmbedAccum;
use super::{SessionBufs, bind_layer_io, upload_step_inputs};
use crate::seam::TokenEmbd;
use crate::seam::job::EmbedTap;
use crate::{Config, GenStats};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, BufferUsage};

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
    let scale = c.embed_scale();
    let mut hidden_vals = Vec::with_capacity(m * ne);
    let token_embd = token_embd.get()?;
    for &tok in prompt {
        let base = tok as usize * ne;
        hidden_vals.extend(token_embd[base..base + ne].iter().map(|&x| x * scale));
    }
    let positions: Vec<i32> = (0..m as i32).collect();
    let hidden_buf = be
        .alloc(m * ne * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(m * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let h_buf = be
        .alloc(m * ne * 4, BufferUsage::Readback)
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
            gpu_argmax: false,
            gpu_sample: false,
            gpu_penalties: false,
            copy_logits_to_host: false,
            use_ids: false,
            replay_only: false,
            mtp_verify: false,
            span: None,
        },
    );
    let plan = be.compile(&eg).map_err(|e| anyhow!("{e}"))?;
    let step_bufs = upload_step_inputs(be, &eh)?;
    let mut eb = Bindings::new();
    eb.bind(eh.hidden, hidden_buf.as_ref());
    eb.bind(eh.positions, pos_buf.as_ref());
    bind_layer_io(&mut eb, &eh, 0..c.n_layer, &bufs, &step_bufs[..]);
    eb.bind(
        eh.h_out.expect("non-causal embed build has h_out"),
        h_buf.as_ref(),
    );

    let t0 = std::time::Instant::now();
    be.execute(plan.as_ref(), &eb)?;
    let mut h_rows = vec![0.0f32; m * ne];
    be.download(h_buf.as_ref(), bytemuck::cast_slice_mut(&mut h_rows))
        .map_err(|e| anyhow!("{e}"))?;
    let prompt_secs = t0.elapsed().as_secs_f64();

    let mut accum = EmbedAccum::new(tap.pooling, ne, m)?;
    accum.push_rows(&h_rows, 0);
    *tap.out = accum.finish();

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
