//! One decode step: the token at `pos` is fed, and sampled from at the frontier.
use super::super::build::{BuildArgs, build_graph};
use super::super::{
    GatedPlan, SessionBufs, bind_layer_io, empty_step_outcome, seed_step_uniform,
    upload_step_inputs,
};
use super::replay::{Replay, bind_step_input};
use super::{DecodeCx, DecodeState};
use crate::sampling::GatePass;
use crate::seam::routing::RouteTap;
use crate::seam::{dsv41_engram_rows, e2b_ipl_rows, hy_v4_flash_engram_rows, qwen4_ple_rows};
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Bindings, Buffer, BufferUsage};

/// What an executed step leaves to be read.
pub(super) struct Ran {
    step_t0: std::time::Instant,
    is_decode: bool,
    at_frontier: bool,
    h_tap_buf: Option<Box<dyn Buffer>>,
    step_copied_logits: bool,
    force_host_sample: bool,
    used_replay: bool,
}

/// Upload the step's inputs and execute it, on the record-once plan or a graph built for `pos`.
pub(super) fn run_step(
    cx: &DecodeCx<'_, '_>,
    st: &mut DecodeState<'_>,
    ro: &GatedPlan<'_, Replay<'_>>,
    route: Option<&mut RouteTap<'_>>,
    pos: usize,
    force_host_sample: bool,
) -> AResult<Ran> {
    let DecodeCx {
        be,
        c,
        g,
        token_embd,
        ple,
        prompt,
        build,
        bufs,
        dec_ids_buf,
        u_buf,
        pen_hist_buf,
        pen_state_buf,
        id_out,
        dec_route,
        gpu_embed,
        gpu_argmax,
        gpu_sample,
        gpu_penalties,
        hash_ids,
        ne,
        embed_scale,
        #[cfg(feature = "mutations")]
        decode_start,
        ro_copy_logits_to_host,
        prof_dec,
        ..
    } = *cx;
    let SessionBufs {
        hidden_buf,
        pos_buf,
        ipl_buf,
        q4_ple_buf,
        dsv41_engram_buf,
        engram_valid_buf,
        host_logits,
        ..
    } = bufs;
    let step_t0 = std::time::Instant::now();
    // The loop's first step is the first execution of the record-once plan in this call.
    #[cfg(feature = "mutations")]
    let tok =
        crate::mutation::fed_token(c, &st.cur, pos, ro.is_some() && pos > decode_start) as usize;
    #[cfg(not(feature = "mutations"))]
    let tok = st.cur[pos] as usize;
    // The 4-byte token id, uploaded whenever the graph declared the ids Input: for the embed
    // gather (`gpu_embed`), and for a deepseek4 hash-routed layer's `ffn_gate_tid2eid`
    // selection gather (`hash_ids`), which needs it independently of how the embedding was
    // produced. Not a round trip — this is the id the host already fed this step.
    if gpu_embed || hash_ids {
        be.upload(dec_ids_buf, bytemuck::cast_slice(&[tok as i32]))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if !gpu_embed {
        // Host embed (gemma scales by √n_embd; qwen3/llama identity). At the identity scale the
        // table slice is already the row to upload — hand it straight to the backend rather
        // than allocating a throwaway `Vec<f32>` per token to copy it.
        let row = &token_embd.get()?[tok * ne..tok * ne + ne];
        if embed_scale == 1.0 {
            be.upload(hidden_buf, bytemuck::cast_slice(row))
                .map_err(|e| anyhow!("{e}"))?;
        } else {
            let emb: Vec<f32> = row.iter().map(|&x| x * embed_scale).collect();
            be.upload(hidden_buf, bytemuck::cast_slice(&emb))
                .map_err(|e| anyhow!("{e}"))?;
        }
    }
    be.upload(pos_buf, bytemuck::cast_slice(&[pos as i32]))
        .map_err(|e| anyhow!("{e}"))?;

    // gemma4 E2B host ipl path: this token's per-layer TOKEN embedding row (gather+dequant
    // only). `ipl_buf` is None under `gpu_ple` — the graph gathers on-device.
    if let (Some(ple), Some(ipl_buf)) = (ple, &ipl_buf) {
        let ipl = e2b_ipl_rows(g, ple, &[tok as u32])?;
        be.upload(ipl_buf.as_ref(), bytemuck::cast_slice(&ipl))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if let (Some(ple), Some(meta), Some(ple_buf)) = (&c.qwen4_ple, build.q4_ple, q4_ple_buf) {
        let row = qwen4_ple_rows(g, ple, meta, &st.cur, pos..pos + 1)?;
        be.upload(ple_buf.as_ref(), bytemuck::cast_slice(&row))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if let (Some(engram), Some(meta), Some(eng_buf)) =
        (&c.dsv41_engram, build.dsv41_engram, dsv41_engram_buf)
    {
        if c.hy_v4_flash {
            let (row, valid) = hy_v4_flash_engram_rows(g, engram, meta, &st.cur, pos..pos + 1)?;
            be.upload(eng_buf.as_ref(), bytemuck::cast_slice(&row))
                .map_err(|e| anyhow!("{e}"))?;
            if let Some(vb) = engram_valid_buf {
                be.upload(vb.as_ref(), bytemuck::cast_slice(&valid))
                    .map_err(|e| anyhow!("{e}"))?;
            }
        } else {
            let row = dsv41_engram_rows(g, engram, meta, &st.cur, pos..pos + 1)?;
            be.upload(eng_buf.as_ref(), bytemuck::cast_slice(&row))
                .map_err(|e| anyhow!("{e}"))?;
        }
    }

    let is_embed = st.embed.is_some();
    // Only sample once we're past the prompt (decode position = last prompt token onward).
    let is_decode = !is_embed && pos + 1 >= prompt.len();
    let use_gpu_sample = !is_embed && gpu_sample && !force_host_sample;
    // GPU stochastic sampling: draw this step's uniform from the SAME xorshift stream the
    // host sampler would consume, into both slots a sampler may read (`seed_step_uniform`).
    // Only frontier rows sample, matching the host path's rng consumption exactly. Save `rng`
    // beforehand so a full-vocab `Op::Sample` overflow (`u32::MAX`) can rewind it and re-sample
    // on the host with the same draw.
    if use_gpu_sample && is_decode && pos + 1 == st.cur.len() {
        st.step_rng_prev = st.rng;
        seed_step_uniform(
            &mut st.u_ring_host,
            pos,
            crate::sampling::next_uniform(&mut st.rng),
        );
        be.upload(u_buf, bytemuck::cast_slice(&st.u_ring_host))
            .map_err(|e| anyhow!("{e}"))?;
    }
    // Sample only at the FRONTIER (this position's token is the newest one fed). A constrained
    // step can emit several deterministically-forced tokens at once — they're queued onto
    // `cur` and the following iterations just feed them (no sampling) until the frontier.
    let at_frontier = pos + 1 == st.cur.len();
    // MTP h-tap (issue #33) or sequence embedding extraction: capture post-`output_norm` hidden
    // state on the requested step(s).
    let (want_h, h_dim) = match &st.embed {
        Some(acc) => (acc.wants_step(pos), c.embed_out_dim()),
        None => (
            st.h_fed.is_some() || (st.h_out.is_some() && is_decode && at_frontier),
            ne,
        ),
    };
    let h_tap_buf = if want_h {
        Some(
            be.alloc(h_dim * 4, BufferUsage::Readback)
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
    *st.written_end = (*st.written_end).max(pos + 1);
    let step_copied_logits = if let Some((plan, b)) = ro.as_ref() {
        // Record-once path: reuse the single compiled plan + bindings (no per-token rebuild).
        setup_el = t_setup.elapsed();
        let t_exec = std::time::Instant::now();
        be.execute(plan.as_ref(), b)?;
        exec_el = t_exec.elapsed();
        ro_copy_logits_to_host
    } else {
        let copy_logits_to_host = !is_embed
            && host_logits.host_copy_target().is_some()
            && is_decode
            && at_frontier
            && !(gpu_argmax || use_gpu_sample);
        let (g, h) = build_graph(
            build,
            BuildArgs {
                batch: 1,
                start_pos: pos,
                logits_rows: if is_embed { 0 } else { 1 },
                denoise: false,
                gpu_sc: None,
                dyn_sc_scale: false,
                h_rows: usize::from(want_h),
                h_embed: is_embed,
                gpu_argmax: !is_embed && gpu_argmax,
                gpu_sample: use_gpu_sample,
                gpu_penalties: !is_embed && gpu_penalties,
                copy_logits_to_host,
                use_ids: gpu_embed,
                replay_only: false,
                mtp_verify: false, // ordinary per-token decode, not MTP verify
                span: None,        // the whole model in one graph
                layer_taps: Vec::new(),
                shared_kv_tap: Vec::new(),
                eb_sample: false,
                eb_stats: false,
                sparse_sc: false,
                sc_fused: false,
            },
        );
        let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
        let step_bufs = upload_step_inputs(be, &h)?;
        let mut b = Bindings::new();
        bind_step_input(&mut b, &h, gpu_embed, dec_ids_buf, hidden_buf);
        b.bind(h.positions, pos_buf);
        if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
            b.bind(pid, ib.as_ref());
        }
        if let (Some(pid), Some(pb)) = (h.q4_ple_in, q4_ple_buf) {
            b.bind(pid, pb.as_ref());
        }
        if let (Some(eid), Some(eb)) = (h.dsv41_engram_in, dsv41_engram_buf) {
            b.bind(eid, eb.as_ref());
        }
        if let (Some(vid), Some(vb)) = (h.hy_v4_flash_engram_valid_in, engram_valid_buf) {
            b.bind(vid, vb.as_ref());
        }
        if let Some(bufs) = &dec_route {
            bufs.bind(&mut b, &h.route);
        }
        bind_layer_io(&mut b, &h, 0..c.n_layer, &bufs, &step_bufs[..]);
        if let Some(lg) = h.logits {
            b.bind(lg, host_logits.target());
        }
        if let Some(lh) = h.logits_host {
            b.bind(
                lh,
                host_logits
                    .host_copy_target()
                    .expect("logits_host implies staged HostLogits"),
            );
        }
        if let Some(tid) = h.tok_id {
            b.bind(tid, id_out);
        }
        if let Some(uin) = h.u_in {
            b.bind(uin, u_buf);
        }
        if let Some(ph) = h.pen_hist {
            b.bind(ph, pen_hist_buf.expect("pen_hist implies pen_hist_buf"));
        }
        if let Some(ps) = h.pen_state {
            b.bind(ps, pen_state_buf.expect("pen_state implies pen_state_buf"));
        }
        if let (Some(ho), Some(hb)) = (h.h_out, &h_tap_buf) {
            b.bind(ho, hb.as_ref());
        }
        setup_el = t_setup.elapsed();
        let t_exec = std::time::Instant::now();
        be.execute(plan.as_ref(), &b)?;
        exec_el = t_exec.elapsed();
        copy_logits_to_host
    };
    // This step wrote `cur[pos]`'s KV row (a prompt token, a fed generated token, or a fed
    // grammar-forced token — all kept). The final sampled token and any forced tokens queued
    // past the frontier are pushed AFTER this and never re-enter the loop, so they stay
    // excluded from `last_written` — the fix for the `max_new==0` frontier and the
    // constrained-break unfed-forced-token cache-corruption cases.
    st.last_written = Some(pos);
    if let (Some(bufs), Some(tap)) = (&dec_route, route) {
        bufs.download(be, tap, pos)?;
    }
    if prof_dec && pos + 1 >= prompt.len() {
        st.dec_setup += setup_el;
        st.dec_exec += exec_el;
    }

    Ok(Ran {
        step_t0,
        is_decode,
        at_frontier,
        h_tap_buf,
        step_copied_logits,
        force_host_sample,
        used_replay: ro.is_some(),
    })
}

/// Read what the step produced and take the next token from it. `true` ends the decode.
pub(super) fn take_token<F: FnMut(u32)>(
    cx: &DecodeCx<'_, '_>,
    st: &mut DecodeState<'_>,
    ran: &Ran,
    on_token: &mut F,
    gp: Option<GatePass<'_>>,
) -> AResult<bool> {
    let DecodeCx {
        be,
        c,
        ec,
        req,
        max_new,
        bufs,
        pen_hist_buf,
        id_out,
        gpu_argmax,
        gpu_sample,
        gpu_penalties,
        ne,
        ignore_eos,
        decode_feed,
        logprobs,
        sampler,
        ..
    } = *cx;
    let SessionBufs { host_logits, .. } = bufs;
    if let Some(acc) = st.embed.as_mut() {
        let pos = st.last_written.expect("run_step wrote last_written");
        if let Some(hb) = &ran.h_tap_buf {
            let mut hrow = vec![0f32; c.embed_out_dim()];
            be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut hrow))
                .map_err(|e| anyhow!("{e}"))?;
            acc.push_rows(&hrow, pos);
        }
        st.prompt_t += ran.step_t0.elapsed();
        return Ok(pos + 1 >= cx.prompt.len());
    }
    if let (Some(out), Some(hb)) = (st.h_fed.as_deref_mut(), &ran.h_tap_buf) {
        let at = out.len();
        out.resize(at + ne, 0.0);
        be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut out[at..]))
            .map_err(|e| anyhow!("{e}"))?;
    }
    if ran.is_decode && ran.at_frontier {
        let use_gpu_sample = gpu_sample && !ran.force_host_sample;
        // GPU-sampled paths (argmax or stochastic): skip the [vocab] logits download
        // entirely — the sampled id is read below (4 bytes). The one-time `logits_out` hook
        // still wants the full row.
        let out_vocab = c.effective_output_vocab();
        let logits_downloaded = !(gpu_argmax || use_gpu_sample) || st.logits_out.is_some();
        if logits_downloaded {
            if ran.step_copied_logits {
                host_logits.read_copied(be, &mut st.logits[..out_vocab])?;
            } else {
                host_logits.read(be, &mut st.logits[..out_vocab])?;
            }
            if out_vocab < c.vocab {
                st.logits[out_vocab..].fill(f32::NEG_INFINITY);
            }
        }
        // DiffusionGemma validation hook (see the param doc): this is the FIRST
        // is_decode row — the causal prefill's last-token logits — captured before sampling
        // touches `logits` (grammar-constrained steps overwrite it in place below).
        if let Some(out) = st.logits_out.take() {
            out.clone_from(&st.logits);
        }
        // MTP h-tap (see `run_step`'s `want_h`): same row, one op earlier than `logits`.
        if let (Some(out), Some(hb)) = (st.h_out.take(), &ran.h_tap_buf) {
            let mut hrow = vec![0f32; ne];
            be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut hrow))
                .map_err(|e| anyhow!("{e}"))?;
            *out = hrow;
        }
        if let Some(cst) = st.constraint.as_deref_mut() {
            // All GPU downloads for this step are done; release the GPU baton before grammar
            // stepping and host-side `on_token` callbacks.
            drop(gp);
            // Grammar-forced span (serve's tool_choice "required"/named): the shared
            // mskr grammar step, which also applies and records the request's penalties.
            // Empty step ⇒ the constrained span ended.
            let crate::grammar::ConstrainedStep {
                tokens: step,
                forced,
                end: done,
            } = crate::grammar::constrained_step(
                cst,
                &mut st.logits,
                &c.eos_ids,
                sampler,
                &mut st.rng,
                max_new.saturating_sub(st.out.len()),
                st.penalties.as_mut(),
            )
            .map_err(|e| anyhow!("{e}"))?;
            st.decode_t += ran.step_t0.elapsed();
            if step.is_empty() {
                (st.natural_stop, st.grammar_stuck) = empty_step_outcome(done);
                return Ok(true);
            }
            for &t in &step {
                st.out.push(t);
                if let (Some(top_n), Some(req)) = (logprobs, req) {
                    let lp = if forced {
                        crate::sampling::forced_token_logprob(t, top_n)
                    } else {
                        crate::sampling::token_logprob(&st.logits, t, top_n)
                    };
                    req.push_logprob(lp);
                }
                on_token(t);
                st.cur.push(t);
                st.decode_n += 1;
            }
            if done == crate::grammar::StepEnd::Complete {
                st.natural_stop = true;
                return Ok(true);
            }
            if st.out.len() >= max_new || crate::sampling::abort_requested(req) {
                return Ok(true);
            }
        } else {
            let mut sample_overflowed = false;
            let next = if gpu_argmax || use_gpu_sample {
                // Device-side sampling (Op::Argmax / Op::Sample): read back the 4-byte id.
                let mut idb = [0u8; 4];
                be.download(id_out, &mut idb).map_err(|e| anyhow!("{e}"))?;
                let id = u32::from_le_bytes(idb);
                if use_gpu_sample && id == u32::MAX {
                    // Full-vocabulary `Op::Sample` overflowed `SAMPLE_KMAX`: download the
                    // already-computed `[vocab]` logits, rewind `rng` to before this step's draw,
                    // and sample on the host.
                    sample_overflowed = true;
                    if !logits_downloaded {
                        host_logits.read(be, &mut st.logits[..out_vocab])?;
                        if out_vocab < c.vocab {
                            st.logits[out_vocab..].fill(f32::NEG_INFINITY);
                        }
                    }
                    st.rng = st.step_rng_prev;
                    crate::sampling::sample_logits(&st.logits, sampler, &mut st.rng)
                } else {
                    id
                }
            } else {
                // Serve-only: logit_bias and repetition penalties patch the row in place (no-op
                // allocation-wise — `penalties` is `None` on every other path, so this is one
                // branch per token).
                if let Some(p) = st.penalties.as_ref() {
                    p.apply(&mut st.logits);
                }
                crate::sampling::sample_logits(&st.logits, sampler, &mut st.rng)
            };
            if let Some(p) = st.penalties.as_mut() {
                p.observe(next);
            }
            if gpu_penalties {
                st.hist_host.push(next);
                // On the self-advancing replay path (`used_replay && gpu_pos`), `hist_log` already
                // appended `next` on the device unless this step sampled on the host (after a
                // chain overflow or single-step `u32::MAX` overflow). Re-upload `hist_host` in all
                // other cases so `hist_buf` stays exact and overwrites any `u32::MAX` / chain tail.
                if !ran.used_replay
                    || !ec.kernels.vulkan.gpu_pos
                    || ran.force_host_sample
                    || sample_overflowed
                {
                    be.upload(
                        pen_hist_buf.expect("gpu_penalties implies pen_hist_buf"),
                        bytemuck::cast_slice(&st.hist_host),
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                }
            }
            // All GPU downloads and uploads for this step are done; release the GPU baton before
            // host-side `on_token` callbacks so other `--parallel N` slots can advance.
            drop(gp);
            // A fed decode's length is the feed's, not the model's: its sampled ids are only
            // read, never fed, so an EOS among them ends nothing.
            let is_eos = !ignore_eos && decode_feed.is_none() && c.is_eos(next);
            st.out.push(next);
            st.decode_t += ran.step_t0.elapsed();
            st.decode_n += 1;
            if !is_eos {
                if let (Some(top_n), Some(req)) = (logprobs, req) {
                    req.push_logprob(crate::sampling::token_logprob(&st.logits, next, top_n));
                }
                on_token(next); // stream the token (EOS is not emitted)
            }
            // `on_token` -> the server's stop-sequence matcher may have latched an abort (a stop
            // string completed inside this token's text). One relaxed atomic load per token,
            // and not even that when `req` is None.
            if is_eos {
                st.natural_stop = true;
                return Ok(true);
            }
            if st.out.len() >= max_new || crate::sampling::abort_requested(req) {
                return Ok(true);
            }
            st.cur.push(match decode_feed {
                // In range: `check_decode_feed` refused a feed shorter than `max_new - 1`,
                // and this step is not the decode's last.
                Some(feed) => feed[st.out.len() - 1],
                None => next,
            });
        }
    } else if ran.is_decode {
        // feeding a queued forced token — its KV write is the whole point of this step
        st.decode_t += ran.step_t0.elapsed();
    } else {
        st.prompt_t += ran.step_t0.elapsed();
    }
    Ok(false)
}
