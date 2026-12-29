//! What follows the layer stack: DeepSeek V4's hyper-connection head and the LM head with its
//! taps and on-device sampling.
use super::scratch::HcScratch;
use super::setup::DevicePenalties;
use super::{f32_2d, f32d};
use crate::seam::weights::{HcTriple, Qwen4HcMixW};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};

/// What the head of one graph reads: the residual stream, the head weights and what this build
/// was asked to output.
#[derive(Clone, Copy)]
pub(super) struct TailCtx<'a> {
    pub(super) c: &'a crate::Config,
    pub(super) batch: usize,
    pub(super) start_pos: usize,
    pub(super) ne: usize,
    pub(super) eps: f32,
    pub(super) logits_rows: usize,
    pub(super) h_rows: usize,
    pub(super) h_embed: bool,
    pub(super) copy_logits_to_host: bool,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
    pub(super) gpu_penalties: Option<DevicePenalties>,
    pub(super) sampler: crate::sampling::Sampler,
    pub(super) hidden: TensorId,
    pub(super) hn: TensorId,
    pub(super) res_bank: Option<TensorId>,
    pub(super) res_cur: Option<TensorId>,
    pub(super) output_res_score: Option<TensorId>,
    pub(super) logits: Option<TensorId>,
    pub(super) w_out_norm: Option<TensorId>,
    pub(super) w_out_norm_b: Option<TensorId>,
    pub(super) w_lm: Option<TensorId>,
    pub(super) hadamard: &'a Option<crate::hadamard::HadamardOps>,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) q4_hc_head: Option<Qwen4HcMixW>,
    pub(super) altup_unembd_proj: Option<TensorId>,
    pub(super) hc_carry: bool,
    pub(super) hc_ones: Option<TensorId>,
    pub(super) ln_zero: Option<TensorId>,
    pub(super) hc: HcScratch,
}

/// DeepSeek V4's collapse of the widened residual stream into `hidden`; nothing otherwise.
pub(super) fn emit_hc_head(g: &mut Graph, cx: &TailCtx<'_>) {
    let TailCtx {
        c,
        batch,
        ne,
        eps,
        hidden,
        hn,
        hc_head,
        q4_hc_head,
        hc_carry,
        hc_ones,
        hc,
        ..
    } = *cx;
    let HcScratch {
        hcw,
        hcr,
        hc_normed,
        hc_hmixes,
        hc_pre,
        hc_pre_prev,
        ..
    } = hc;
    if c.deepseek41 && !hc_carry {
        g.push(Op::HyperConnectPre {
            x: hcr[0],
            weights: hc_pre_prev,
            dst: hidden,
            rows: batch as u32,
            hc: c.hc_mult as u32,
            n_embd: ne as u32,
        });
    } else if let (Some(t), false) = (hc_head, hc_carry) {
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
            n_iter: c.hc_sinkhorn_iters.max(1) as u32,
        });
        g.push(Op::HyperConnectPre {
            x: hcr[0],
            weights: hc_pre,
            dst: hidden,
            rows: batch as u32,
            hc: c.hc_mult as u32,
            n_embd: ne as u32,
        });
    } else if let (Some(w), false) = (q4_hc_head, hc_carry) {
        let ones = hc_ones.expect("qwen4exp build always declares hc_ones");
        super::layer::emit_q4_hc_mix(g, c, batch, ne, eps, ones, hc, w, hcr[0], hidden, false);
    } else if c.glm5_next && !hc_carry {
        let hc_mult = c.hc_mult;
        let hcw = hcw as u32;
        let ne_u32 = ne as u32;
        let batch_u32 = batch as u32;
        g.push(Op::CopyStrided {
            src: hcr[0],
            src_off: 0,
            src_stride: hcw,
            dst: hidden,
            dst_off: 0,
            dst_stride: ne_u32,
            rows: batch_u32,
            n: ne_u32,
        });
        for s in 1..hc_mult {
            g.push(Op::CopyStrided {
                src: hcr[0],
                src_off: (s * ne) as u32,
                src_stride: hcw,
                dst: hn,
                dst_off: 0,
                dst_stride: ne_u32,
                rows: batch_u32,
                n: ne_u32,
            });
            g.push(Op::Add {
                a: hidden,
                b: hn,
                dst: hidden,
                n: batch_u32 * ne_u32,
            });
        }
        g.push(Op::Scale {
            x: hidden,
            dst: hidden,
            s: 1.0 / hc_mult as f32,
            n: batch_u32 * ne_u32,
        });
    } else if c.gemma3n && !hc_carry {
        super::gemma3n::emit_gemma3n_head(g, cx);
    }
}

/// The LM head over the last `logits_rows` rows. Returns the h-tap, host-copy, sampled-id,
/// uniform, penalty-history, and penalty-state handles this build declared.
#[expect(
    clippy::type_complexity,
    reason = "internal tuple of optional tail tensor handles"
)]
pub(super) fn emit_lm_head(
    g: &mut Graph,
    cx: &TailCtx<'_>,
    step_f32: &mut Vec<(TensorId, Vec<f32>)>,
) -> (
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
    Option<TensorId>,
) {
    let TailCtx {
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
        gpu_penalties,
        sampler,
        hidden,
        hn,
        res_bank,
        res_cur,
        output_res_score,
        logits,
        w_out_norm,
        w_out_norm_b,
        w_lm,
        hadamard,
        hc_carry,
        hc,
        ln_zero,
        ..
    } = *cx;
    // Tail — skipped entirely for headless builds (`logits_rows == 0 && h_rows == 0`, the batched
    // prefill chunks: see `logits`' declaration in `build_graph`). When `logits` is `None` and
    // `h_rows > 0`, runs `output_norm` (when present) and copies `h_out` while skipping the
    // LM-head matmul.
    let tail_rows = logits_rows.max(h_rows);
    if tail_rows == 0 {
        return (None, None, None, None, None, None);
    }
    let tail_in =
        if let (Some(bank), Some(cur), Some(score_w)) = (res_bank, res_cur, output_res_score) {
            let n_ckpt = if c.zonos3 {
                2 * c.n_layer
            } else {
                c.n_layer.div_ceil(c.attn_res_block_size)
            };
            if n_ckpt > 0 {
                g.push(Op::AttnRes {
                    bank,
                    cur: hidden,
                    score_w,
                    dst: cur,
                    rows: batch as u32,
                    n_ckpt: n_ckpt as u32,
                    n_embd: ne as u32,
                    eps,
                });
                cur
            } else {
                hidden
            }
        } else {
            hidden
        };
    let normed = if let Some(w_out_norm) = w_out_norm {
        if c.layer_norm {
            let bias = w_out_norm_b
                .or(ln_zero)
                .expect("layer_norm build always declares output_norm.bias or ln_zero");
            g.push(Op::LayerNorm {
                x: tail_in,
                weight: w_out_norm,
                bias,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps: c.norm_eps,
            });
        } else {
            g.push(Op::RmsNorm {
                x: tail_in,
                weight: w_out_norm,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
        }
        hn
    } else {
        tail_in
    };
    // For tail_rows < batch: extract only the LAST `tail_rows` tokens' hidden states via Op::Copy
    // before the head/tap so outputs are sized to `tail_rows` rather than `batch`.
    let lm_in = if tail_rows < batch {
        let hn_last = g.internal(f32_2d(tail_rows, ne));
        g.push(Op::Copy {
            src: normed,
            src_off: ((batch - tail_rows) * ne) as u32,
            dst: hn_last,
            dst_off: 0,
            n: (ne * tail_rows) as u32,
        });
        hn_last
    } else {
        normed
    };
    // Post-`output_norm` hidden-state tap (used by MTP `h_tap` and sequence embeddings). For
    // `gemma-embedding2`, `output.weight` (`w_lm`) projects from `n_embd` to `embed_out_dim`
    // before pooling; for hyper-connection models whose `{arch}.embedding_length_out` matches
    // `hc_mult * n_embd`, sequence embeddings read the uncollapsed hyper-connection streams
    // (`hc.hcr[0]`) before `emit_hc_head`; otherwise `h_out` copies `lm_in` (truncating or
    // zero-padding rows when `{arch}.embedding_length_out` differs from `n_embd`).
    let h_out = if h_rows > 0 {
        let out_dim = if h_embed { c.embed_out_dim() } else { ne };
        let ho = g.output(f32d(out_dim * h_rows));
        if h_embed && c.gemma_embedding2 {
            let w_proj = w_lm.expect("gemma-embedding2 requires output.weight");
            let src = if h_rows < tail_rows {
                let sl = g.internal(f32_2d(h_rows, ne));
                g.push(Op::Copy {
                    src: lm_in,
                    src_off: ((tail_rows - h_rows) * ne) as u32,
                    dst: sl,
                    dst_off: 0,
                    n: (ne * h_rows) as u32,
                });
                sl
            } else {
                lm_in
            };
            g.push(Op::Linear {
                x: src,
                weight: w_proj,
                dst: ho,
                m: h_rows as u32,
                in_f: ne as u32,
                out_f: out_dim as u32,
                w_off: 0,
            });
        } else if h_embed
            && (c.deepseek4 || c.qwen4exp || c.glm5_next || c.is_hy_v4_core())
            && !hc_carry
            && c.hc_mult > 1
            && out_dim == hc.hcw
        {
            g.push(Op::Copy {
                src: hc.hcr[0],
                src_off: ((batch - h_rows) * out_dim) as u32,
                dst: ho,
                dst_off: 0,
                n: (out_dim * h_rows) as u32,
            });
        } else if out_dim == ne {
            g.push(Op::Copy {
                src: lm_in,
                src_off: ((tail_rows - h_rows) * ne) as u32,
                dst: ho,
                dst_off: 0,
                n: (ne * h_rows) as u32,
            });
        } else if out_dim < ne {
            g.push(Op::CopyStrided {
                src: lm_in,
                src_off: ((tail_rows - h_rows) * ne) as u32,
                src_stride: ne as u32,
                dst: ho,
                dst_off: 0,
                dst_stride: out_dim as u32,
                rows: h_rows as u32,
                n: out_dim as u32,
            });
        } else {
            g.push(Op::CopyStrided {
                src: lm_in,
                src_off: ((tail_rows - h_rows) * ne) as u32,
                src_stride: ne as u32,
                dst: ho,
                dst_off: 0,
                dst_stride: out_dim as u32,
                rows: h_rows as u32,
                n: ne as u32,
            });
            let pad = out_dim - ne;
            let zeros = g.input(f32d(pad));
            step_f32.push((zeros, vec![0.0f32; pad]));
            g.push(Op::CopyStrided {
                src: zeros,
                src_off: 0,
                src_stride: 0,
                dst: ho,
                dst_off: ne as u32,
                dst_stride: out_dim as u32,
                rows: h_rows as u32,
                n: pad as u32,
            });
        }
        Some(ho)
    } else {
        None
    };
    if let Some(logits) = logits {
        let out_vocab = c.effective_output_vocab();
        let w_lm = w_lm.expect("logits build requires w_lm");
        let head_x = match hadamard {
            Some(h) if h.head => h.forward(g, lm_in, logits_rows, ne),
            _ => lm_in,
        };
        let lm_out_vocab = c.lm_head_vocab();
        if lm_out_vocab < out_vocab {
            let pad = out_vocab - lm_out_vocab;
            let raw_logits = g.internal(f32_2d(logits_rows, lm_out_vocab));
            g.push(Op::Linear {
                x: head_x,
                weight: w_lm,
                dst: raw_logits,
                m: logits_rows as u32,
                in_f: ne as u32,
                out_f: lm_out_vocab as u32,
                w_off: 0,
            });
            let neg_inf = g.input(f32d(pad));
            step_f32.push((neg_inf, vec![f32::NEG_INFINITY; pad]));
            g.push(Op::CopyStrided {
                src: neg_inf,
                src_off: 0,
                src_stride: 0,
                dst: logits,
                dst_off: 0,
                dst_stride: out_vocab as u32,
                rows: logits_rows as u32,
                n: pad as u32,
            });
            g.push(Op::CopyStrided {
                src: raw_logits,
                src_off: 0,
                src_stride: lm_out_vocab as u32,
                dst: logits,
                dst_off: pad as u32,
                dst_stride: out_vocab as u32,
                rows: logits_rows as u32,
                n: lm_out_vocab as u32,
            });
        } else {
            g.push(Op::Linear {
                x: head_x,
                weight: w_lm,
                dst: logits,
                m: logits_rows as u32,
                in_f: ne as u32,
                out_f: out_vocab as u32,
                w_off: 0,
            });
        }
        if c.logit_scale != 0.0 {
            g.push(Op::Scale {
                x: logits,
                dst: logits,
                s: if c.cohere2 {
                    c.logit_scale
                } else {
                    1.0 / c.logit_scale
                },
                n: (out_vocab * logits_rows) as u32,
            });
        }
        if c.final_softcap > 0.0 {
            g.push(Op::Softcap {
                x: logits,
                dst: logits,
                cap: c.final_softcap,
                n: (out_vocab * logits_rows) as u32,
            });
        }
        // On-device repetition, presence, and frequency penalties (`Op::Penalties`): runs after
        // `Softcap` and before `copy_logits_to_host` / `Argmax` / `Sample` so both device sampling
        // and any overflow host fallback read the penalized logits.
        let (pen_hist, pen_state) = if let Some(dp) = gpu_penalties
            && logits_rows == 1
        {
            let hist = g.input(TensorDesc::new(vec![dp.hist_cap], DType::U32));
            let state = g.input(TensorDesc::new(vec![out_vocab], DType::U32));
            g.push(Op::Penalties {
                x: logits,
                hist,
                state,
                n: out_vocab as u32,
                prompt_len: dp.prompt_len,
                seed_len: dp.seed_len,
                last_n: dp.last_n,
                repeat: dp.repeat,
                presence: dp.presence,
                frequency: dp.frequency,
                pos: start_pos as u32,
            });
            (Some(hist), Some(state))
        } else {
            (None, None)
        };
        // Staged host-read logits copy: when the LM head wrote a device-local buffer and the
        // host will read this step's logits, copy `logits` into the host-visible Output inside
        // the same command buffer instead of issuing a second `be.copy_buffer` (`one_shot`
        // submit + fence wait) after `execute`. Emitted after `Softcap` so the copied row is
        // final, and before any `Argmax`/`Sample` so the single COMPUTE -> COMPUTE|TRANSFER
        // barrier covers both consumers.
        let logits_host = if copy_logits_to_host {
            let lh = g.output(f32d(out_vocab * logits_rows));
            g.push(Op::Copy {
                src: logits,
                src_off: 0,
                dst: lh,
                dst_off: 0,
                n: (out_vocab * logits_rows) as u32,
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
                n: out_vocab as u32,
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
                n: out_vocab as u32,
                top_k: sampler.top_k as u32,
                temp: sampler.temp,
                top_p: sampler.top_p,
                min_p: sampler.min_p,
            });
            (Some(tid), Some(uin))
        } else {
            (None, None)
        };
        (h_out, logits_host, tok_id, u_in, pen_hist, pen_state)
    } else {
        (h_out, None, None, None, None, None)
    }
}
