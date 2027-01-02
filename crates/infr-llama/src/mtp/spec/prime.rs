//! The prime: the prompt through the trunk and the head, up to the first cycle.

use super::*;

/// What the prime leaves for the first cycle.
pub(super) struct Primed {
    /// The target hidden at position `p - 2` (or zeros when `p == 1`), pairing with
    /// `prompt_tokens[p - 1]` at `pos = p - 1` in cycle 1's draft step 0.
    pub(super) pending_h: Vec<f32>,
    /// Cycle 1's leading row (position `p - 1`).
    pub(super) leading: Leading,
}

/// Prefill the un-cached prompt suffix as plain generation does, catch the head up over any
/// un-cached prefix rows and snapshot the trunk. Returns `(prime_secs, n_cached, primed)`, with
/// `primed == None` if the request aborted on the way.
pub(super) fn prime(
    cx: &SpecCx<'_>,
    head_sess: &mut MtpHeadSession,
    head_state: &mut MtpDraftState,
    prompt_tokens: &[u32],
    penalties: Option<&crate::sampling::Penalties>,
    trunk_state: &mut Option<crate::seam::SeamKv>,
) -> Result<(f64, usize, Option<Primed>)> {
    let SpecCx {
        be,
        bind,
        prebound,
        model,
        cfg,
        ec,
        req,
        max_ctx,
        sampler,
        stochastic,
        need_host_logits,
        logprobs_top_n,
        ne,
        mtp_ckpt,
        ..
    } = *cx;
    let p = prompt_tokens.len();
    if p == 1 {
        if let Some(st) = trunk_state.as_mut() {
            st.reset();
        }
        head_state.clear();
        let t_prime = std::time::Instant::now();
        // The one prompt token is plain generation's first decode step. Without `req`: the
        // caller polls the request right after this one row.
        let (rid, mut last_logits, leading_h) = run_prime_last(
            be,
            bind,
            prebound,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            prompt_tokens,
            trunk_state,
            max_ctx,
            need_host_logits,
            None,
        )?;
        let prime_verify_secs = t_prime.elapsed().as_secs_f64();
        if crate::sampling::abort_requested(req) {
            return Ok((prime_verify_secs, 0, None));
        }
        if mtp_ckpt && let Some(st) = trunk_state.as_mut() {
            st.mtp_snapshot_delta(be, cfg)?;
        }
        let pending_h = vec![0f32; ne];
        let (pred, leading_logits) = if need_host_logits {
            if let Some(pen) = penalties {
                pen.apply(&mut last_logits);
            }
            if stochastic {
                let dist = crate::sampling::truncated_dist(&last_logits, sampler);
                let keep = logprobs_top_n.is_some().then_some(last_logits);
                (LeadingPred::Dist(dist), keep)
            } else {
                let id = crate::sampling::argmax(&last_logits) as u32;
                let keep = logprobs_top_n.is_some().then_some(last_logits);
                (LeadingPred::Id(id), keep)
            }
        } else {
            (LeadingPred::Id(rid), None)
        };
        return Ok((
            prime_verify_secs,
            0,
            Some(Primed {
                pending_h,
                leading: Leading {
                    h: leading_h,
                    pred,
                    logits: leading_logits,
                },
            }),
        ));
    }

    if !head_state.cached.is_empty() && head_state.pending_h.len() != ne {
        head_state.clear();
    }
    let mut start_trunk = trunk_state
        .as_ref()
        .map_or(0, |st| st.preview_start(be, cfg, prompt_tokens));
    let h_len = head_state.cached.len();
    let common_head = crate::seam::common_prefix_len(&head_state.cached, &prompt_tokens[..p - 1]);
    // Keep the trunk's cached prefix only when every un-cached head row `common_head..p - 1`
    // can still receive its exact preceding target hidden state `h_{pos - 1}` (from `h_pre`,
    // `head_state.pending_h` when `start_trunk == common_head == h_len`, or zeros at 0).
    let reuse_trunk = start_trunk > 0
        && ((start_trunk == p - 1 && common_head == p - 1 && h_len == p - 1)
            || (start_trunk < p - 1
                && common_head > 0
                && (start_trunk < common_head
                    || (start_trunk == common_head && common_head == h_len))));
    if !reuse_trunk {
        if let Some(st) = trunk_state.as_mut() {
            st.reset();
        }
        start_trunk = 0;
    }

    let t_prime = std::time::Instant::now();
    // Plain generation's two steps: its own prefill of every row before the last (which also
    // gives the `h` of each for `catch_up`), then the last token at `m = 1`. The trunk's KV and
    // recurrent state then hold what plain generation's kernels leave at position `p` (the limit:
    // `docs/models/mtp.md`, "The prime"); a verify of those rows would not, since
    // `Graph::mtp_verify` picks decode's kernels for them.
    let h_prefix = if start_trunk < p - 1 {
        let prefill = run_prefill(
            be,
            bind,
            prebound,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            prompt_tokens,
            trunk_state,
            max_ctx,
            req,
        );
        let h_pre = match prefill {
            Ok(h) => h,
            // The request was cancelled between two prefill chunks: an abort, not a failure.
            Err(e) if e.is::<infr_core::RequestCancelled>() => {
                return Ok((t_prime.elapsed().as_secs_f64(), start_trunk, None));
            }
            Err(e) => return Err(e),
        };
        if crate::sampling::abort_requested(req) {
            return Ok((t_prime.elapsed().as_secs_f64(), start_trunk, None));
        }
        let expected_rows = p - 1 - start_trunk;
        anyhow::ensure!(
            h_pre.len() == expected_rows * ne,
            "mtp prime: h_pre length {} != {}*{ne}",
            h_pre.len(),
            expected_rows
        );
        h_pre
    } else {
        Vec::new()
    };
    let frontier = run_prime_last(
        be,
        bind,
        prebound,
        model.gguf(),
        cfg,
        ec,
        model.embd(),
        prompt_tokens,
        trunk_state,
        max_ctx,
        need_host_logits,
        req,
    );
    let (rid, mut last_logits, leading_h) = match frontier {
        Ok(row) => row,
        Err(e) if e.is::<infr_core::RequestCancelled>() => {
            return Ok((t_prime.elapsed().as_secs_f64(), start_trunk, None));
        }
        Err(e) => return Err(e),
    };
    let prime_verify_secs = t_prime.elapsed().as_secs_f64();
    if crate::sampling::abort_requested(req) {
        return Ok((prime_verify_secs, start_trunk, None));
    }

    let pending_h = if start_trunk == p - 1 {
        head_state.pending_h.clone()
    } else {
        let expected_rows = p - 1 - start_trunk;
        let next_pending = h_prefix[(expected_rows - 1) * ne..expected_rows * ne].to_vec();
        // Catch the head up over any un-cached prefix rows `common_head..p - 1`, leaving the last
        // prompt token `prompt_tokens[p - 1]` for cycle 1's draft step 0 at `pos = p - 1` with
        // `pending_h = h_{p - 2}` (or zeros when `p == 1`), matching `speculative-simple.cpp`.
        if common_head < p - 1 {
            let need_rows = p - 1 - common_head;
            let mut shifted_h = Vec::with_capacity(need_rows * ne);
            if common_head == 0 {
                shifted_h.resize(ne, 0.0);
            } else if start_trunk < common_head {
                let idx = common_head - 1 - start_trunk;
                shifted_h.extend_from_slice(&h_prefix[idx * ne..(idx + 1) * ne]);
            } else {
                shifted_h.extend_from_slice(&head_state.pending_h);
            }
            if need_rows > 1 {
                let first_new = common_head - start_trunk;
                let count_rest = need_rows - 1;
                shifted_h
                    .extend_from_slice(&h_prefix[first_new * ne..(first_new + count_rest) * ne]);
            }
            if common_head == 0 {
                head_state.clear();
            } else {
                head_state.cached.truncate(common_head);
                head_state.pending_h = shifted_h[..ne].to_vec();
            }
            catch_up(
                head_sess,
                &prompt_tokens[common_head..p - 1],
                &shifted_h,
                common_head,
            )?;
            if crate::sampling::abort_requested(req) {
                return Ok((prime_verify_secs, start_trunk, None));
            }
        }
        head_state.cached.clear();
        head_state.cached.extend_from_slice(&prompt_tokens[..p - 1]);
        head_state.pending_h.clone_from(&next_pending);
        next_pending
    };

    // First clean committed boundary: the trunk's DeltaNet state now covers the whole prompt (the
    // prime left `cached == prompt_tokens`). Snapshot it so cycle 1's partial-accept case (if
    // any) can roll back here instead of re-prefilling from zero.
    if mtp_ckpt && let Some(st) = trunk_state.as_mut() {
        st.mtp_snapshot_delta(be, cfg)?;
    }

    let (pred, leading_logits) = if need_host_logits {
        if let Some(pen) = penalties {
            pen.apply(&mut last_logits);
        }
        if stochastic {
            let dist = crate::sampling::truncated_dist(&last_logits, sampler);
            let keep = logprobs_top_n.is_some().then_some(last_logits);
            (LeadingPred::Dist(dist), keep)
        } else {
            let id = crate::sampling::argmax(&last_logits) as u32;
            let keep = logprobs_top_n.is_some().then_some(last_logits);
            (LeadingPred::Id(id), keep)
        }
    } else {
        (LeadingPred::Id(rid), None)
    };
    let leading = Leading {
        h: leading_h,
        pred,
        logits: leading_logits,
    };
    Ok((
        prime_verify_secs,
        start_trunk,
        Some(Primed { pending_h, leading }),
    ))
}
