//! A chunk of decode steps run in one submission from the record-once plan: whether a call may
//! chain, the snapshot it takes first, and one chunk.
use super::super::{GatedPlan, SessionBufs};
use super::replay::Replay;
use super::{DecodeCx, DecodeState};
use crate::sampling::GatePass;
use crate::seam::routing::RouteAsk;
use crate::seam::weights::MtpDeltaCkpt;
use anyhow::{Result as AResult, anyhow};

/// Pure gate behind [`can_chain`], factored out so unit tests can exercise every guard directly.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one independent chaining precondition"
)]
pub(in super::super) fn can_chain_gate(
    has_recurrent_state: bool,
    gpu_embed: bool,
    gpu_argmax: bool,
    gpu_sample: bool,
    sampler_top_k: usize,
    route_ask_none: bool,
    planned: bool,
    chain_n: usize,
    ipl_none: bool,
    decode_feed_none: bool,
    gpu_pos: bool,
) -> bool {
    gpu_embed
        && (gpu_argmax || gpu_sample)
        // A chain feeds each step's sampled id on the device, with no host step between them to
        // upload a selection or read one back.
        && route_ask_none
        && planned
        && chain_n >= 2
        && ipl_none
        // A chain feeds each step the id the device sampled; a decode feed replaces that id.
        && decode_feed_none
        && gpu_pos
        // A full-vocab (`top_k == 0`) chain can overflow `SAMPLE_KMAX` mid-chunk, leaving later
        // steps in the same submission already executed on the device. Stateless KV caches
        // overwrite those rows on rewind, whereas recurrent state (DeltaNet / ShortConv) cannot
        // be rewound to a mid-chain step.
        && !(has_recurrent_state && gpu_sample && sampler_top_k == 0)
}

/// Whether this call's steps may run in chained chunks. `planned`: there is a record-once plan.
pub(super) fn can_chain(cx: &DecodeCx<'_, '_>, route_ask: Option<RouteAsk>, planned: bool) -> bool {
    let DecodeCx {
        c,
        ec,
        bufs,
        gpu_embed,
        gpu_argmax,
        gpu_sample,
        chain_n,
        decode_feed,
        sampler,
        ..
    } = *cx;
    // Chained decode (Vulkan): run N decode iterations in ONE submission — the sampled id feeds
    // the next iteration's embed gather on-device (shared `id_out` slot), params self-advance,
    // and the N ids come back from the replay's id ring in one readback. Falls back to the
    // per-token path whenever any step needs host work (grammar, logits_out, temp sampling's
    // per-step uniform) or the backend declines. INFR_DECODE_CHAIN sets N (default 8, 0/1 off).
    // gemma4-E2B can't chain: its per-layer token-embedding rows (`ipl_buf`) are host-gathered
    // per FED token — chained iterations 2..n would read the first token's stale rows. Lifting
    // this needs the per-layer table resident + gathered on-device.
    // Temperature sampling chains too (`gpu_sample`): `Op::Sample`'s `u` ring lets the SAME
    // recording replay chained — see `Recorder::sample_topk_chain` in
    // `infr-vulkan/src/recorder/sample.rs`. The gate reads `kernels.vulkan.gpu_pos`
    // (`INFR_GPU_POS`) on every backend: without it a Vulkan recording cannot advance its own
    // positions and declines every chunk (`Backend::execute_chain`), so not attempting one saves
    // its uploads. Metal never reads the key, so turning it off there gives up chains Metal could
    // have run.
    can_chain_gate(
        c.has_recurrent_state(),
        gpu_embed,
        gpu_argmax,
        gpu_sample,
        sampler.top_k,
        route_ask.is_none(),
        planned,
        chain_n,
        bufs.ipl_buf.is_none(),
        decode_feed.is_none(),
        ec.kernels.vulkan.gpu_pos,
    )
}

/// Snapshot the recurrent state before a chain can run past the turn's stop.
pub(super) fn snapshot_at_boundary(
    cx: &DecodeCx<'_, '_>,
    can_chain: bool,
    decode_start: usize,
    delta_snapshot_refused: &mut bool,
    mtp_delta_ckpt: &mut Option<MtpDeltaCkpt>,
) {
    let DecodeCx {
        be,
        c,
        req,
        max_new,
        bufs,
        ..
    } = *cx;
    let SessionBufs {
        kbufs,
        vbufs,
        q4_ple_state,
        ..
    } = bufs;
    // A recurrent model (qwen35, LFM3): a chain runs every one of its steps on the device, so a
    // turn that stops partway leaves the recurrent state past what `cached` will record. Snapshot
    // it here, at the prefill boundary, where it has consumed exactly `decode_start` tokens, so the
    // next turn can resume from this point instead of re-prefilling from zero (`Start::Resume`,
    // from `session_start`). One copy per generation, and only when a chain can run: the per-token
    // path never runs past its stop. Best effort: the context fit prices this second copy of the
    // state (`kv_bytes_estimate_fmt`), but the device can still refuse it (another process, a
    // context the caller pinned). That must not fail a request whose prefill is already paid for;
    // without the snapshot a turn after a mid-chain stop just re-prefills from zero. A refusal is
    // remembered so it is neither retried nor logged per turn.
    if c.has_recurrent_state()
        && !*delta_snapshot_refused
        && can_chain
        && decode_start > 0
        && max_new >= 2
        && be.max_decode_chain() >= 2
    {
        let _gp = req.and_then(|r| r.gate_pass());
        if let Err(e) = crate::seam::weights::snapshot_delta(
            be,
            c,
            kbufs,
            vbufs,
            q4_ple_state.as_deref(),
            mtp_delta_ckpt,
            decode_start,
        ) {
            crate::seam::weights::invalidate_delta(mtp_delta_ckpt);
            *delta_snapshot_refused = true;
            tracing::warn!(
                "[infr] no snapshot of the recurrent state at the prefill boundary ({e}); \
                 on this slot, a turn after a stop mid-chain re-prefills from zero"
            );
        }
    }
}

/// What became of one chunk.
pub(super) enum Chain {
    /// No step ran; the token is fed by the per-token path.
    Declined,
    /// The decode is over.
    Stopped,
    /// This many positions were fed.
    Advanced(usize),
    /// `fed` positions before the overflow succeeded; position `pos + fed` overflowed
    /// `Op::Sample`'s candidate capacity and must be re-run on the host.
    Overflow(usize),
}

/// Run one chunk of chained steps from `pos`, the frontier.
pub(super) fn chain_step<F: FnMut(u32)>(
    cx: &DecodeCx<'_, '_>,
    st: &mut DecodeState<'_>,
    ro: &GatedPlan<'_, Replay<'_>>,
    on_token: &mut F,
    pos: usize,
    gp: &mut Option<GatePass<'_>>,
) -> AResult<Chain> {
    let DecodeCx {
        be,
        c,
        req,
        max_new,
        bufs,
        dec_ids_buf,
        u_buf,
        gpu_sample,
        gpu_penalties,
        #[cfg(feature = "mutations")]
        decode_start,
        ignore_eos,
        chain_n,
        ..
    } = *cx;
    let SessionBufs { pos_buf, .. } = bufs;
    // Clamped by the backend's watchdog budget too: a chain is one submit of `n` decode
    // steps, and on a slow device that submit has to stay short (see
    // `Backend::max_decode_chain`). A backend may still decline the chain or return fewer
    // ids than asked (see `Backend::execute_chain`); the sampling stream advances only by
    // the steps that ran, so either leaves it where a per-token run would be.
    let allowed = be.max_decode_chain();
    st.chain_allowed = Some(st.chain_allowed.map_or(allowed, |a| a.min(allowed)));
    let n = chain_n.min(max_new - st.out.len()).min(64).min(allowed);
    if n >= 2 {
        let step_t0 = std::time::Instant::now();
        // Seed the shared id slot with the token to feed (the previous chunk's last
        // sampled id is already there device-side, but forced/first tokens aren't) and
        // the position (read ONCE, at replay-record time — the chain may be the very
        // first decode step, before the per-token path ever wrote pos_buf).
        #[cfg(feature = "mutations")]
        let seed = crate::mutation::fed_token(c, &st.cur, pos, pos > decode_start);
        #[cfg(not(feature = "mutations"))]
        let seed = st.cur[pos];
        be.upload(dec_ids_buf, bytemuck::cast_slice(&[seed as i32]))
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(pos_buf, bytemuck::cast_slice(&[pos as i32]))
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
            let mut ahead = st.rng;
            for i in 0..n {
                st.u_ring_host[(pos + i) & 63] = crate::sampling::next_uniform(&mut ahead);
            }
            be.upload(u_buf, bytemuck::cast_slice(&st.u_ring_host))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let (plan, b) = ro.as_ref().expect("can_chain implies record-once");
        // Every step of the chain runs on the device, whatever the host keeps.
        let written_before = *st.written_end;
        *st.written_end = (*st.written_end).max(pos + n);
        if let Some(ids) = be.execute_chain(plan.as_ref(), b, n)? {
            // The chained GPU submission has returned; release the GPU baton before running
            // host-side `on_token` callbacks so other `--parallel N` slots can advance.
            drop(gp.take());
            let mut stop = false;
            let mut overflowed = false;
            // An overflow truncates the ids after all the steps ran, so only without one do they
            // say how many did.
            if ids.len() < n && ids.last() != Some(&u32::MAX) {
                st.chain_allowed = st.chain_allowed.map(|a| a.min(ids.len()));
                *st.written_end = written_before.max(pos + ids.len());
            }
            let mut fed = 0usize;
            for &id in &ids {
                if gpu_sample && id == u32::MAX {
                    overflowed = true;
                    break;
                }
                st.out.push(id);
                if gpu_penalties {
                    st.hist_host.push(id);
                }
                st.decode_n += 1;
                st.chained_n += 1;
                fed += 1;
                let is_eos = !ignore_eos && c.is_eos(id);
                if is_eos {
                    stop = true;
                    st.natural_stop = true;
                    break;
                }
                on_token(id);
                st.cur.push(id);
                // `abort_requested` is polled here because the chained path is the DEFAULT decode
                // fast path (greedy + gpu_embed): without it an `infr serve` request with a `stop`
                // sequence generates all the way to `max_tokens` after its stop fired. The client's
                // TEXT stays right (StopMatcher suppresses emission after a hit) while the server
                // burns the budget on tokens nobody sees and holds a slot other requests are queued
                // behind. Same shape as the EOS/max_new checks.
                if st.out.len() >= max_new || crate::sampling::abort_requested(req) {
                    stop = true;
                    break;
                }
            }
            // Each step that completed (or ran without overflowing) used one draw, in order.
            // If step `fed` overflowed, advance `st.rng` by `fed` draws only so the host
            // fallback for `pos + fed` consumes the exact draw that step `fed` used on the GPU.
            if gpu_sample {
                let draws = if overflowed { fed } else { ids.len() };
                for _ in 0..draws {
                    crate::sampling::next_uniform(&mut st.rng);
                }
            }
            st.decode_t += step_t0.elapsed();
            // The chain fed positions `pos..pos+fed-1` with kept tokens (`cur[pos]` then each
            // accepted sampled id); the final sampled id was pushed but never fed, so its row isn't
            // written — `pos + fed - 1` is the last materialized position.
            if fed > 0 {
                st.last_written = Some(pos + fed - 1);
            }
            return Ok(if stop {
                Chain::Stopped
            } else if overflowed {
                Chain::Overflow(fed)
            } else {
                Chain::Advanced(fed)
            });
        }
        // Backend declined (e.g. adapter fell back to static) — the per-token path feeds it.
        // A decline means no step ran (`Backend::execute_chain`), so the mark goes back
        // to where it was; the per-token path raises it for `pos` itself. `rng` has not
        // moved, and that path writes its own draw into every ring slot it reads.
        *st.written_end = written_before;
    }

    Ok(Chain::Declined)
}
