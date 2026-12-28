//! Speculative decoding: the accept rules every speculative driver shares, and the Metal
//! target + draft driver.

#[cfg(target_os = "macos")]
use super::reply::ReplyStream;
#[cfg(target_os = "macos")]
use super::*;

#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Speculative decoding on the Metal seam (`self` = TARGET, `draft` = the small
    /// same-tokenizer model): the draft session proposes `k` greedy tokens, ONE batched verify
    /// forward of the target checks all of them (LM head on every candidate row), the matching
    /// prefix commits plus the target's own next token as a bonus. Greedy-only (INFR_TEMP=0) —
    /// every committed token is checked against (or produced by) a verify-forward argmax, so
    /// the committed stream is the target's greedy stream over the VERIFY forward. That equals
    /// target-only greedy decode exactly unless a near-tie logit splits between the batched
    /// f16 verify kernels and decode's exact-f32 GEMV; end-to-end equality is pinned by
    /// `metal_spec_decode_matches_target_only_greedy`. Rollback is the session prefix-diff:
    /// rejected rows just get overwritten by the next round's suffix prefill.
    /// `req` carries the request's abort/cancel latch (polled before prefill, across initial
    /// chunked prefill, between draft/verify rounds, and after each emitted token) and its
    /// tail-flush preference
    /// ([`RequestCtx::with_tail_flush`](crate::sampling::RequestCtx::with_tail_flush)).
    #[cfg(target_os = "macos")]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn generate_metal_spec(
        &self,
        session: &mut DenseMetalSession,
        draft: &Self,
        draft_session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        k: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens = self.encode(prompt)?;
        self.generate_metal_spec_tokens(
            session,
            draft,
            draft_session,
            &prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Token-id twin of [`generate_metal_spec`](Self::generate_metal_spec): prefill
    /// `prompt_tokens` directly without re-tokenizing text.
    #[cfg(target_os = "macos")]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub fn generate_metal_spec_tokens(
        &self,
        session: &mut DenseMetalSession,
        draft: &Self,
        draft_session: &mut DenseMetalSession,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let sampler = crate::sampling::Sampler::from_cfg(&self.ecfg.sampling);
        if sampler.temp > 0.0 {
            return Err(anyhow!(
                "speculative decoding is greedy-only — set INFR_TEMP=0"
            ));
        }
        if crate::sampling::abort_requested(req) {
            return Ok(crate::GenStats::default());
        }
        let vocab = self.cfg.vocab;
        let argmax = |row: &[f32]| -> u32 {
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i;
                }
            }
            bi as u32
        };
        let mut committed: Vec<u32> = prompt_tokens.to_vec();
        let n_prompt = committed.len();

        // Conversation slots, like the plain session chat: pick the best-prefix slot in BOTH
        // sessions from the prompt, once per call (the indices stay stable — LRU recycling only
        // happens inside pick). A returning conversation suffix-prefills its own slots; a
        // different conversation forks/seeds instead of clobbering — multi-user spec serve
        // stops paying a full re-prefill of BOTH models on every conversation switch.
        let t_slot = session
            .pool
            .pick(&session.be, &self.cfg, &session.cfg, &committed, None)?;
        let d_slot = draft_session.pool.pick(
            &draft_session.be,
            &draft.cfg,
            &draft_session.cfg,
            &committed,
            None,
        )?;

        // Stripped copy of `req` carrying only the cancel latch, so the dense runner honors
        // client disconnects during prompt prefill and draft decode without leaking per-request
        // sampling overrides into this greedy-only speculative loop.
        let cancel_req = req.map(crate::sampling::RequestCtx::cancel_only);

        // Initial fill: the target's normal (chunked-prefill) path produces the first token —
        // verify forwards are only for the small k+1 suffixes.
        let t0 = std::time::Instant::now();
        let (first, _stats) = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &committed,
            1,
            |_| {},
            &mut session.pool.slots[t_slot],
            session.max_ctx,
            None,
            cancel_req.as_ref(),
        )?;
        let prompt_secs = t0.elapsed().as_secs_f64();
        if crate::sampling::abort_requested(req) {
            return Ok(crate::GenStats {
                n_prompt,
                prompt_secs,
                ..Default::default()
            });
        }
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let mut t_next = *first.first().ok_or_else(|| anyhow!("empty first token"))?;
        let mut out: Vec<u32> = Vec::new();
        let max_gen = reply_budget(max_new, session.max_ctx, n_prompt);
        let mut natural_stop = false;
        let mut ctx_full = false;
        // Persistent verify feed (= committed ++ this round's candidates). Reused across rounds:
        // each round syncs only the tokens committed SINCE the last round (`feed_committed_len`
        // tracks the committed prefix already in `feed`) then appends the fresh candidates, so the
        // total copy work is O(generation) rather than the O(n²) of cloning all of `committed`
        // every verify round.
        let mut feed: Vec<u32> = Vec::new();
        let mut feed_committed_len = 0usize;
        let ignore_eos = self.ecfg.sampling.ignore_eos;
        let t1 = std::time::Instant::now();
        // Adaptive draft length: k tracks recent acceptance (EMA) — code-shaped output
        // accepts ~3/round and deserves the full k; high-entropy text accepts ~1-2 and a
        // long draft just adds verify rows that get thrown away (measured net-NEGATIVE at
        // fixed k=4 on prose). Bounds [1, k].
        let mut ema = 2.0f64;
        'outer: while out.len() < max_gen {
            if crate::sampling::abort_requested(req) {
                break;
            }
            // Commit the token the target already chose (initial sample or verify bonus).
            let is_eos = !ignore_eos && self.cfg.is_eos(t_next);
            out.push(t_next);
            if is_eos {
                natural_stop = true;
            } else {
                reply.push(t_next);
            }
            committed.push(t_next);
            if is_eos || out.len() >= max_gen || crate::sampling::abort_requested(req) {
                break;
            }
            // Draft proposes up to k greedy continuations of the committed stream (its session
            // suffix-prefills the divergence from last round automatically).
            let k_now = (ema.round() as usize).clamp(1, k);
            let budget = k_now.min(max_gen - out.len());
            let td = std::time::Instant::now();
            let cand = match crate::seam::generate_dense_metal_session(
                &draft_session.be,
                &draft.gguf,
                &draft.cfg,
                &draft_session.cfg,
                draft.embd(),
                draft.per_layer_embd.as_ref(),
                &committed,
                budget,
                |_| {},
                &mut draft_session.pool.slots[d_slot],
                draft_session.max_ctx,
                None,
                cancel_req.as_ref(),
            ) {
                Ok((cand, _)) => cand,
                // The draft's prefill was stopped. A draft that failed for a reason of its own
                // stays a failure.
                Err(e)
                    if (e.is::<infr_core::RequestCancelled>()
                        || infr_core::shutdown::is_shutdown_abort(&*e))
                        && crate::sampling::abort_requested(req) =>
                {
                    break;
                }
                Err(e) => return Err(e),
            };
            if crate::sampling::abort_requested(req) {
                break;
            }
            // Verify: one batched target forward over [t_next, cand..]; row i's argmax is the
            // target's choice after consuming everything up to and including suffix row i. Rebuild
            // `feed` = committed ++ cand WITHOUT re-cloning committed: drop last round's candidate
            // tail, append only the newly-committed tokens, then this round's candidates.
            feed.truncate(feed_committed_len);
            feed.extend_from_slice(&committed[feed_committed_len..]);
            feed_committed_len = committed.len();
            feed.extend_from_slice(&cand);
            if feed.len() + 1 > session.max_ctx {
                ctx_full = true;
                break; // context full: the committed stream is still exact
            }
            let td = td.elapsed();
            let tv = std::time::Instant::now();
            let (logits, vstats) = crate::seam::verify_dense_metal2(
                &session.be,
                &self.gguf,
                &self.cfg,
                &session.cfg,
                self.embd(),
                self.per_layer_embd.as_ref(),
                &feed,
                &mut session.pool.slots[t_slot],
                session.max_ctx,
            )?;
            if crate::sampling::abort_requested(req) {
                break;
            }
            if self.ecfg.spec.debug {
                tracing::info!(
                    "[spec] draft {:.1}ms verify {:.1}ms (exec {:.1}ms) cand={}",
                    td.as_secs_f64() * 1e3,
                    tv.elapsed().as_secs_f64() * 1e3,
                    vstats * 1e3,
                    cand.len()
                );
            }
            let m = logits.len() / vocab;
            // Rows cover feed's un-cached suffix; the candidate checks use the LAST cand.len()+1
            // rows (the row before cand[0] is t_next's — its argmax checks cand[0]).
            let base = m - (cand.len() + 1);
            // Target's greedy choice at each candidate row plus the bonus row, then the pure
            // accept decision (unit-tested in `spec_accept_tests`, incl. the rejection branch the
            // self-spec e2e test can't reach): the longest prefix the target ratifies and the
            // next committed token — the target's correction at the first mismatch, or the bonus
            // token when all candidates accept.
            let varg: Vec<u32> = (0..=cand.len())
                .map(|j| argmax(&logits[(base + j) * vocab..(base + j + 1) * vocab]))
                .collect();
            let (accepted, next_tok) = spec_accept(&cand, &varg);
            for &c in &cand[..accepted] {
                let is_eos = !ignore_eos && self.cfg.is_eos(c);
                out.push(c);
                if is_eos {
                    natural_stop = true;
                } else {
                    reply.push(c);
                }
                committed.push(c);
                if is_eos || out.len() >= max_gen || crate::sampling::abort_requested(req) {
                    break 'outer;
                }
            }
            ema = 0.7 * ema + 0.3 * (accepted as f64 + 1.0);
            // Roll the committed view back past the rejected tail: the session's `cached` holds
            // all of `feed`, and the next prefix diff overwrites the stale rows.
            t_next = next_tok;
        }
        reply.finish();
        let mut stats = crate::GenStats {
            n_prompt,
            prompt_secs,
            n_gen: out.len(),
            decode_secs: t1.elapsed().as_secs_f64(),
            n_cached: 0,
            ctx_full,
            natural_stop,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        };
        stats.ctx_full |= crate::ran_out_of_context(max_new, max_gen, &stats);
        Ok(stats)
    }
}

/// The speculative-decoding accept decision for one verify round (pure — no backend). Given the
/// draft `cand` and `verify_argmax` — the target verify-forward's greedy choice at each candidate
/// row plus the bonus row (`cand.len() + 1` entries; index `j` is the target's token after
/// consuming `cand[..j]`) — return the number of leading candidates the target ratifies (the
/// longest prefix where its argmax equals the draft) and the next committed token: the target's
/// correction at the first mismatch, or the bonus token when every candidate is accepted.
///
/// Correctness property (see `spec_accept_tests`): the committed stream `cand[..accepted] ++
/// [next]` is always exactly `verify_argmax[..=accepted]` — the target's own greedy stream — no
/// matter what the draft proposed. That is what makes speculative decoding output-identical to
/// target-only greedy; a wrong draft only shortens the accepted prefix, never commits a wrong
/// token. Backend-agnostic (no `cfg` gate): the macOS spec driver above and `crate::mtp`'s Vulkan
/// MTP spec driver (issue #33) both call this — one pure acceptance rule for every spec flavor.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn spec_accept(cand: &[u32], verify_argmax: &[u32]) -> (usize, u32) {
    debug_assert_eq!(verify_argmax.len(), cand.len() + 1);
    let accepted = cand
        .iter()
        .zip(verify_argmax)
        .take_while(|(c, v)| c == v)
        .count();
    (accepted, verify_argmax[accepted])
}

/// Temperature-aware speculative accept rule — the stochastic sibling of [`spec_accept`], used
/// when `INFR_TEMP > 0` (the greedy rule above requires the trunk's argmax as its one-and-only
/// target, which is why pure greedy makes thinking models degenerate — see `crate::sampling`'s
/// `Sampler` doc — and why MTP needs this at all). Implements the standard speculative-sampling
/// acceptance rule (Leviathan & Kalman 2023 / Chen et al. 2023):
///
/// Draft head proposes `cand[i]` from its own truncated proposal distribution `q_dists[i]`
/// (top-k/top-p-truncated at the SAME `Sampler` config the target uses — `sampling::truncated_dist`
/// applied to the head's own logits). The target trunk's verify forward gives the truncated
/// distributions `p_dists[0..=cand.len()]` at those same positions (row `j` = the target's
/// distribution conditioned on `cand[..j]`; `p_dists[cand.len()]` is the bonus row, conditioned on
/// every candidate being accepted). For `i` in `0..cand.len()`: draw `u ~ Uniform(0,1)`; accept
/// `cand[i]` iff `u < min(1, p_i(cand[i]) / q_i(cand[i]))`. On the first rejection, sample the next
/// token from the normalized residual `max(p_i - q_i, 0)` and STOP this cycle (no bonus). If every
/// candidate is accepted, sample the bonus token from `p_dists[cand.len()]`.
///
/// This provably preserves the TARGET's sampling distribution — unlike `spec_accept`, the
/// committed stream is not required to equal any single model's argmax/sample stream token-for-
/// token across a re-run; it's a sample from the target's distribution either way (see
/// `spec_accept_stochastic_tests` for the acceptance-rule properties this is pinned to: identical
/// p/q always accepts, an off-support draft always rejects, the residual always renormalizes, and
/// a fixed seed is deterministic).
fn dist_prob(dist: &[(u32, f32)], x: u32) -> f32 {
    dist.iter()
        .find(|&&(id, _)| id == x)
        .map_or(0.0, |&(_, p)| p)
}

/// The rejection-sampling residual `max(p - q, 0)`, renormalized to sum to 1 — the distribution
/// [`spec_accept_stochastic`] resamples from on a coin-flip rejection. Only entries in `p`'s own
/// support can contribute a positive residual (an entry outside `p` has `p == 0`, which clamps to
/// 0 regardless of `q`), so the returned ids are always a subset of `p`'s ids. Empty when `p` and
/// `q` agree pointwise everywhere on `p`'s support — the degenerate case `spec_accept_stochastic`
/// falls back to `p`'s own top choice for (see `spec_accept_stochastic_tests` for both properties).
pub(super) fn residual_dist(p: &[(u32, f32)], q: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p.len());
    let mut sum = 0.0f32;
    for &(id, pv) in p {
        let r = (pv - dist_prob(q, id)).max(0.0);
        if r > 0.0 {
            residual.push((id, r));
            sum += r;
        }
    }
    if sum > 0.0 {
        for e in residual.iter_mut() {
            e.1 /= sum;
        }
    }
    residual
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn spec_accept_stochastic(
    cand: &[u32],
    q_dists: &[Vec<(u32, f32)>],
    p_dists: &[Vec<(u32, f32)>],
    rng: &mut u64,
) -> (usize, u32) {
    debug_assert_eq!(q_dists.len(), cand.len());
    debug_assert_eq!(p_dists.len(), cand.len() + 1);
    for i in 0..cand.len() {
        let x = cand[i];
        let q_x = dist_prob(&q_dists[i], x);
        let p_x = dist_prob(&p_dists[i], x);
        // q_x > 0 always holds in practice (x was drawn from q_dists[i]'s own support), but guard
        // the division for a caller that hands in an inconsistent (cand, q_dists) pair.
        let ratio = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
        let u = crate::sampling::next_uniform(rng);
        if u < ratio {
            continue; // accept — draw the next position's coin
        }
        // Reject: sample the next committed token from the normalized residual max(p_i - q_i, 0).
        let residual = residual_dist(&p_dists[i], &q_dists[i]);
        let next = if !residual.is_empty() {
            crate::sampling::sample_from_dist(&residual, rng)
        } else {
            // Degenerate: q_i == p_i pointwise on p_i's support, so the residual is empty, yet the
            // coin still rejected (only possible if x itself sat outside p_i's support, p_x == 0).
            // Fall back to p_i's own top choice so the cycle always makes forward progress. p_i
            // itself being EMPTY is a caller contract violation (a truncated target distribution
            // always has ≥1 entry) — panic with a clear message rather than silently emit token 0.
            p_dists[i]
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|&(id, _)| id)
                .expect(
                    "spec_accept_stochastic: p_dists[i] is empty — a truncated target \
                     distribution must carry at least one entry",
                )
        };
        return (i, next);
    }
    // Every candidate accepted: sample the bonus token from the target's own distribution.
    let bonus = crate::sampling::sample_from_dist(&p_dists[cand.len()], rng);
    (cand.len(), bonus)
}
