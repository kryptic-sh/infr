//! A chunk of decode steps run in one submission from the record-once plan.
use super::super::{GatedPlan, SessionBufs};
use super::replay::Replay;
use super::{DecodeCx, DecodeState};
use anyhow::{anyhow, Result as AResult};

/// What became of one chunk.
pub(super) enum Chain {
    /// No step ran; the token is fed by the per-token path.
    Declined,
    /// The decode is over.
    Stopped,
    /// This many positions were fed.
    Advanced(usize),
}

/// Run one chunk of chained steps from `pos`, the frontier.
pub(super) fn chain_step<F: FnMut(u32)>(
    cx: &DecodeCx<'_, '_>,
    st: &mut DecodeState<'_>,
    ro: &GatedPlan<'_, Replay<'_>>,
    on_token: &mut F,
    pos: usize,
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
        // Every one of the `n` steps runs on the device, whatever the host keeps.
        let written_before = *st.written_end;
        *st.written_end = (*st.written_end).max(pos + n);
        if let Some(ids) = be
            .execute_chain(plan.as_ref(), b, n)
            .map_err(|e| anyhow!("{e}"))?
        {
            // Each step that ran used one draw, in order, so the stream moves past those
            // alone: a chain cut short leaves it where a per-token run would be.
            if gpu_sample {
                for _ in &ids {
                    crate::sampling::next_uniform(&mut st.rng);
                }
            }
            let mut stop = false;
            let mut fed = 0usize;
            for &id in &ids {
                st.out.push(id);
                st.decode_n += 1;
                st.chained_n += 1;
                fed += 1;
                let is_eos = !ignore_eos && (c.eos_ids.contains(&id) || id == c.eos);
                if is_eos {
                    stop = true;
                    st.natural_stop = true;
                    break;
                }
                on_token(id);
                st.cur.push(id);
                // `abort_requested` was NOT polled here before (pre-existing bug, reported):
                // the chained path is the DEFAULT decode fast path (greedy + gpu_embed), so
                // an `infr serve` request with a `stop` sequence kept generating all the way
                // to `max_tokens` after its stop had already fired. The client's TEXT was
                // right (StopMatcher suppresses emission after a hit) but the server burned
                // the whole budget on tokens nobody would ever see — and, now, held a slot
                // other requests were queued behind. Same shape as the EOS/max_new checks.
                if st.out.len() >= max_new || crate::sampling::abort_requested(req) {
                    stop = true;
                    break;
                }
            }
            st.decode_t += step_t0.elapsed();
            // The chain fed positions `pos..pos+fed-1` with kept tokens (`cur[pos]` then
            // each accepted sampled id); the final sampled id was pushed but never fed, so
            // its row isn't written — `pos + fed - 1` is the last materialized position.
            // Matches the old `prompt ++ out[..out.len()-1]` teardown on every chain case.
            if fed > 0 {
                st.last_written = Some(pos + fed - 1);
            }
            return Ok(if stop {
                Chain::Stopped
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
