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
    pub(super) h_tap: bool,
    pub(super) copy_logits_to_host: bool,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
    pub(super) gpu_penalties: Option<DevicePenalties>,
    pub(super) sampler: crate::sampling::Sampler,
    pub(super) hidden: TensorId,
    pub(super) hn: TensorId,
    pub(super) logits: Option<TensorId>,
    pub(super) w_out_norm: Option<TensorId>,
    pub(super) w_lm: TensorId,
    pub(super) hadamard: &'a Option<crate::hadamard::HadamardOps>,
    pub(super) hc_head: Option<HcTriple>,
    pub(super) q4_hc_head: Option<Qwen4HcMixW>,
    pub(super) hc_carry: bool,
    pub(super) hc_ones: Option<TensorId>,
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
        ..
    } = hc;
    // DeepSeek V4's hyper-connection HEAD: collapse the `hc_mult` streams back into `hidden`,
    // which the LM-head tail below then reads exactly as every other arch does. `build_hc_head`
    // is `Op::HyperConnectMix { gates: None }` + `Op::HyperConnectPre` — its `output_hc_fn` is
    // `{hc_dim, hc}`, so its `mixes` IS the `pre` chunk, read at the same `scale[0]` /
    // `base[0..hc]` indices the wrapping form uses. A partial span stops at a layer boundary
    // with the stream left in `hcr[0]` for the next.
    if let (Some(t), false) = (hc_head, hc_carry) {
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
    } else if let (Some(w), false) = (q4_hc_head, hc_carry) {
        let ones = hc_ones.expect("qwen4exp build always declares hc_ones");
        super::layer::emit_q4_hc_mix(g, c, batch, ne, eps, ones, hc, w, hcr[0], hidden, false);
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
        h_tap,
        copy_logits_to_host,
        gpu_argmax,
        gpu_sample,
        gpu_penalties,
        sampler,
        hidden,
        hn,
        logits,
        w_out_norm,
        w_lm,
        hadamard,
        ..
    } = *cx;
    // LM-head tail — skipped entirely for headless builds (`logits_rows == 0`, the batched
    // prefill chunks: see `logits`' declaration in `build_graph`).
    if let Some(logits) = logits {
        let normed = if let Some(w_out_norm) = w_out_norm {
            g.push(Op::RmsNorm {
                x: hidden,
                weight: w_out_norm,
                dst: hn,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
            hn
        } else {
            hidden
        };
        // For logits_rows < batch: the LM head runs only on the LAST `logits_rows` tokens'
        // hidden states — extract them via Op::Copy before the projection so the logits output
        // is [logits_rows, vocab] (production decode asks for one row). Speculative verify
        // passes logits_rows == batch and runs the head over every row instead (no Copy).
        let lm_in = if logits_rows < batch {
            let hn_last = g.internal(f32_2d(logits_rows, ne));
            g.push(Op::Copy {
                src: normed,
                src_off: ((batch - logits_rows) * ne) as u32,
                dst: hn_last,
                dst_off: 0,
                n: (ne * logits_rows) as u32,
            });
            hn_last
        } else {
            normed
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
        let head_x = match hadamard {
            Some(h) if h.head => h.forward(g, lm_in, logits_rows, ne),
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
        // On-device repetition, presence, and frequency penalties (`Op::Penalties`): runs after
        // `Softcap` and before `copy_logits_to_host` / `Argmax` / `Sample` so both device sampling
        // and any overflow host fallback read the penalized logits.
        let (pen_hist, pen_state) = if let Some(dp) = gpu_penalties
            && logits_rows == 1
        {
            let hist = g.input(TensorDesc::new(vec![dp.hist_cap], DType::U32));
            let state = g.input(TensorDesc::new(vec![c.vocab], DType::U32));
            g.push(Op::Penalties {
                x: logits,
                hist,
                state,
                n: c.vocab as u32,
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
                min_p: sampler.min_p,
            });
            (Some(tid), Some(uin))
        } else {
            (None, None)
        };
        (h_out, logits_host, tok_id, u_in, pen_hist, pen_state)
    } else {
        (None, None, None, None, None, None)
    }
}
