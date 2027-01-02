//! Full-sequence single-pass bidirectional forward for text diffusion models (`dream`, `llada`,
//! `llada-moe`): embeds all `prompt.len()` tokens together under `AttnMask::Canvas { lo: 0 }`,
//! runs the layer stack and LM head over all `m` rows (or extracts the last row when called
//! through `logits_out`), and leaves no cached KV prefix between steps.

use super::build::{BuildArgs, BuildCx, build_graph};
use super::{SessionBufs, bind_layer_io, upload_step_inputs};
use crate::seam::TokenEmbd;
use crate::{Config, GenStats};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, BufferUsage};

pub(super) struct TextDiffusionCtx<'a> {
    pub(super) be: &'a dyn Backend,
    pub(super) c: &'a Config,
    pub(super) token_embd: TokenEmbd<'a>,
    pub(super) d2t: Option<&'a [i64]>,
    pub(super) prompt: &'a [u32],
    pub(super) ne: usize,
    pub(super) out_logits: &'a mut Vec<f32>,
    pub(super) all_rows: bool,
    pub(super) h_out: Option<&'a mut Vec<f32>>,
    pub(super) bufs: SessionBufs<'a>,
    pub(super) cached: &'a mut Vec<u32>,
    pub(super) written_end: &'a mut usize,
    pub(super) build: &'a BuildCx<'a>,
}

/// Run the full sequence in one bidirectional graph pass with the LM head over all `m` rows.
pub(super) fn text_diffusion_forward(cx: TextDiffusionCtx<'_>) -> AResult<(Vec<u32>, GenStats)> {
    let TextDiffusionCtx {
        be,
        c,
        token_embd,
        d2t,
        prompt,
        ne,
        out_logits,
        all_rows,
        mut h_out,
        bufs,
        cached,
        written_end,
        build,
    } = cx;
    let m = prompt.len();
    let use_ids = build.gpu_embed;
    let ids_buf = if use_ids {
        let tok_ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let buf = be
            .alloc(m * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(buf.as_ref(), bytemuck::cast_slice(&tok_ids))
            .map_err(|e| anyhow!("{e}"))?;
        Some(buf)
    } else {
        None
    };
    let hidden_buf = if !use_ids {
        let scale = if c.dflash && build.has_tok_norm {
            1.0
        } else {
            c.embed_scale()
        };
        let mut hidden_vals = Vec::with_capacity(m * ne);
        let token_embd = token_embd.get()?;
        for &tok in prompt {
            let base = tok as usize * ne;
            hidden_vals.extend(token_embd[base..base + ne].iter().map(|&x| x * scale));
        }
        let buf = be
            .alloc(m * ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(buf.as_ref(), bytemuck::cast_slice(&hidden_vals))
            .map_err(|e| anyhow!("{e}"))?;
        Some(buf)
    } else {
        None
    };
    let out_vocab = c.effective_output_vocab();
    let positions: Vec<i32> = (0..m as i32).collect();
    let pos_buf = be
        .alloc(m * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let logits_buf = be
        .alloc(m * out_vocab * 4, BufferUsage::Readback)
        .map_err(|e| anyhow!("{e}"))?;
    let h_rows = if h_out.is_some() {
        if all_rows { m } else { 1 }
    } else {
        0
    };
    let h_buf = (h_rows > 0)
        .then(|| be.alloc(h_rows * ne * 4, BufferUsage::Readback))
        .transpose()
        .map_err(|e| anyhow!("{e}"))?;

    be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&positions))
        .map_err(|e| anyhow!("{e}"))?;

    let (tg, th) = build_graph(
        build,
        BuildArgs {
            batch: m,
            start_pos: 0,
            logits_rows: m,
            denoise: false,
            gpu_sc: None,
            dyn_sc_scale: false,
            h_rows,
            h_embed: false,
            gpu_argmax: false,
            gpu_sample: false,
            gpu_penalties: false,
            copy_logits_to_host: false,
            use_ids,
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
    let plan = be.compile(&tg).map_err(|e| anyhow!("{e}"))?;
    let step_bufs = upload_step_inputs(be, &th)?;
    let mut tb = Bindings::new();
    if let Some(buf) = &ids_buf {
        tb.bind(th.tok_ids.expect("use_ids declares tok_ids"), buf.as_ref());
    } else if let Some(buf) = &hidden_buf {
        tb.bind(th.hidden, buf.as_ref());
    }
    tb.bind(th.positions, pos_buf.as_ref());
    bind_layer_io(&mut tb, &th, 0..c.n_layer, &bufs, &step_bufs[..]);
    tb.bind(
        th.logits.expect("text diffusion build has logits"),
        logits_buf.as_ref(),
    );
    if let (Some(ho), Some(hb)) = (th.h_out, &h_buf) {
        tb.bind(ho, hb.as_ref());
    }

    let t0 = std::time::Instant::now();
    be.execute(plan.as_ref(), &tb)?;
    let mut raw_logits = vec![0.0f32; m * out_vocab];
    be.download(
        logits_buf.as_ref(),
        bytemuck::cast_slice_mut(&mut raw_logits),
    )
    .map_err(|e| anyhow!("{e}"))?;
    let full_logits = if let Some(d2t) = d2t {
        super::scatter_d2t_logits(&raw_logits, d2t, c.vocab, m)
    } else {
        raw_logits
    };
    if all_rows {
        *out_logits = full_logits;
    } else {
        let last_off = (m - 1) * c.vocab;
        out_logits.clear();
        out_logits.extend_from_slice(&full_logits[last_off..]);
    }
    if let (Some(out_h), Some(hb)) = (h_out.take(), &h_buf) {
        out_h.resize(h_rows * ne, 0.0);
        be.download(hb.as_ref(), bytemuck::cast_slice_mut(out_h))
            .map_err(|e| anyhow!("{e}"))?;
    }
    let prompt_secs = t0.elapsed().as_secs_f64();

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
