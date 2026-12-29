//! Backend-generic speculative decoding: the shared accept rules (`spec_accept`,
//! `spec_accept_stochastic`), [`SpecTarget`] / [`SpecDrafter`] / [`ModelDrafter`], and the unified
//! [`generate_spec_core`] driver across CPU, Vulkan, and Metal.

use super::reply::ReplyStream;
use super::*;
use crate::sampling::{RequestCtx, Sampler, abort_requested, resolve_seed, truncated_dist};

mod drafter;
mod ngram;
mod specialized;
mod target;

pub use drafter::{DraftProposal, ModelDrafter, SpecDrafter};
pub use ngram::PromptLookupDrafter;
pub use specialized::{
    DflashDrafter, Eagle3Drafter, Gemma4AssistantDrafter, SpecializedDrafter,
    validate_specialized_draft,
};
#[cfg(target_os = "macos")]
pub use target::MetalSpecTarget;
#[cfg(not(target_os = "macos"))]
pub use target::VulkanSpecTarget;
pub use target::{CpuSpecTarget, SpecTarget};

/// Acceptance statistics for one speculative decode generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecStats {
    /// Number of verify rounds executed.
    pub rounds: usize,
    /// Total candidate tokens proposed by the drafter across all rounds.
    pub proposed: usize,
    /// Total candidate tokens accepted by the target across all rounds.
    pub accepted: usize,
}

impl SpecStats {
    /// Mean acceptance rate (`accepted / proposed`), or `0.0` when nothing was proposed.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }
}

/// Backend-generic speculative decoding loop over any [`SpecTarget`] and [`SpecDrafter`].
///
/// Supports both greedy (`temp <= 0 || top_k == 1`, using [`spec_accept`]) and stochastic
/// (`temp > 0 && top_k != 1`, using [`spec_accept_stochastic`] with `truncated_dist`) decoding,
/// honours [`RequestCtx`] cancellation and sampling overrides, checks EOS / `max_new` / context
/// bounds, and reports both [`crate::GenStats`] and [`SpecStats`].
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the speculative run"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn generate_spec_core<T: SpecTarget, D: SpecDrafter>(
    target: &mut T,
    drafter: &mut D,
    cfg: &crate::Config,
    ecfg: &crate::EngineConfig,
    tokenizer: &Tokenizer,
    prompt_tokens: &[u32],
    max_new: usize,
    k: usize,
    req: Option<&RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, SpecStats)> {
    if abort_requested(req) {
        return Ok((crate::GenStats::default(), SpecStats::default()));
    }
    let sampler = Sampler::resolve(req, &ecfg.sampling);
    let mut rng = resolve_seed(req, &ecfg.sampling);
    let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
    let vocab = target.vocab();

    let mut committed: Vec<u32> = prompt_tokens.to_vec();
    let n_prompt = committed.len();
    let tap_spec = drafter.tap_spec();

    let (first_tok, prompt_secs, prefill_taps) = if tap_spec.is_empty() {
        let (tok, secs) = target.prefill_first_token(&committed, sampler, &mut rng, req)?;
        (tok, secs, crate::seam::TargetTaps::default())
    } else {
        target.prefill_first_token_with_taps(&committed, sampler, &mut rng, &tap_spec, req)?
    };
    let Some(mut t_next) = first_tok else {
        return Ok((
            crate::GenStats {
                n_prompt,
                prompt_secs,
                ..Default::default()
            },
            SpecStats::default(),
        ));
    };
    if !tap_spec.is_empty() {
        drafter.on_prefill(&committed, &prefill_taps)?;
    }
    if abort_requested(req) {
        return Ok((
            crate::GenStats {
                n_prompt,
                prompt_secs,
                ..Default::default()
            },
            SpecStats::default(),
        ));
    }

    let mut reply = ReplyStream::new(tokenizer, req, on_piece);
    let mut out: Vec<u32> = Vec::new();
    let max_gen = reply_budget(max_new, target.max_ctx(), n_prompt);
    let mut natural_stop = false;
    let mut ctx_full = false;
    // Persistent verify feed (= committed ++ this round's candidates), reused across rounds so
    // copying committed tokens is O(generation) rather than O(n^2).
    let mut feed: Vec<u32> = Vec::new();
    let mut feed_committed_len = 0usize;
    let ignore_eos = ecfg.sampling.ignore_eos;
    let mut spec_stats = SpecStats::default();
    let t1 = std::time::Instant::now();

    'outer: while out.len() < max_gen {
        if abort_requested(req) {
            break;
        }
        // Commit the token the target already chose (initial sample or previous verify bonus /
        // correction).
        let is_eos = !ignore_eos && cfg.is_eos(t_next);
        out.push(t_next);
        if is_eos {
            natural_stop = true;
        } else {
            reply.push(t_next);
        }
        committed.push(t_next);
        if is_eos || out.len() >= max_gen || abort_requested(req) {
            break;
        }

        let rem = max_gen - out.len();
        let ctx_rem = target.max_ctx().saturating_sub(committed.len() + 1);
        let draft_budget = k.min(rem).min(ctx_rem);
        let td = std::time::Instant::now();
        let proposal = drafter.propose(&committed, draft_budget, sampler, &mut rng, req)?;
        if abort_requested(req) {
            break;
        }
        let cand = &proposal.tokens;
        if !greedy && proposal.probs.len() != cand.len() {
            return Err(anyhow!(
                "speculative drafter returned {} proposal distributions for {} candidates",
                proposal.probs.len(),
                cand.len()
            ));
        }

        feed.truncate(feed_committed_len);
        feed.extend_from_slice(&committed[feed_committed_len..]);
        feed_committed_len = committed.len();
        feed.extend_from_slice(cand);
        if feed.len() + 1 > target.max_ctx() {
            ctx_full = true;
            break;
        }

        let td = td.elapsed();
        let tv = std::time::Instant::now();
        let vout = if tap_spec.is_empty() {
            target.verify_suffix(&feed, greedy, req)?
        } else {
            target.verify_suffix_with_taps(&feed, greedy, &tap_spec, req)?
        };
        if abort_requested(req) {
            break;
        }
        if ecfg.spec.debug {
            tracing::info!(
                "[spec] draft {:.1}ms verify {:.1}ms (exec {:.1}ms) cand={}",
                td.as_secs_f64() * 1e3,
                tv.elapsed().as_secs_f64() * 1e3,
                vout.exec_secs * 1e3,
                cand.len()
            );
        }

        let needed_rows = cand.len() + 1;
        let (accepted, next_tok) = if greedy {
            if !vout.ids.is_empty() {
                if vout.ids.len() < needed_rows {
                    return Err(anyhow!(
                        "speculative verify returned {} id rows, need at least {needed_rows}",
                        vout.ids.len()
                    ));
                }
                let base = vout.ids.len() - needed_rows;
                spec_accept(cand, &vout.ids[base..base + needed_rows])
            } else {
                let m = vout.logits.len() / vocab;
                if m < needed_rows {
                    return Err(anyhow!(
                        "speculative verify returned {m} logit rows, need at least {needed_rows}"
                    ));
                }
                let base = m - needed_rows;
                let varg: Vec<u32> = (0..needed_rows)
                    .map(|j| {
                        crate::sampling::argmax(
                            &vout.logits[(base + j) * vocab..(base + j + 1) * vocab],
                        ) as u32
                    })
                    .collect();
                spec_accept(cand, &varg)
            }
        } else {
            let m = vout.logits.len() / vocab;
            if m < needed_rows {
                return Err(anyhow!(
                    "speculative verify returned {m} logit rows, need at least {needed_rows}"
                ));
            }
            let base = m - needed_rows;
            let p_dists: Vec<Vec<(u32, f32)>> = (0..needed_rows)
                .map(|j| {
                    truncated_dist(
                        &vout.logits[(base + j) * vocab..(base + j + 1) * vocab],
                        sampler,
                    )
                })
                .collect();
            spec_accept_stochastic(cand, &proposal.probs, &p_dists, &mut rng)
        };

        spec_stats.rounds += 1;
        spec_stats.proposed += cand.len();
        spec_stats.accepted += accepted;

        if accepted < cand.len() {
            target.truncate_or_restore(committed.len() + accepted)?;
        }

        for &c in &cand[..accepted] {
            let is_eos = !ignore_eos && cfg.is_eos(c);
            out.push(c);
            if is_eos {
                natural_stop = true;
            } else {
                reply.push(c);
            }
            committed.push(c);
            if is_eos || out.len() >= max_gen || abort_requested(req) {
                drafter.on_accept(cand.len(), accepted, &committed);
                if !tap_spec.is_empty() {
                    drafter.on_verify_taps(cand.len(), accepted, &committed, &vout.taps)?;
                }
                break 'outer;
            }
        }
        drafter.on_accept(cand.len(), accepted, &committed);
        if !tap_spec.is_empty() {
            drafter.on_verify_taps(cand.len(), accepted, &committed, &vout.taps)?;
        }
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
    Ok((stats, spec_stats))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Speculative decoding on the CPU seam with any [`SpecDrafter`].
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_with_cpu_tokens<D: SpecDrafter>(
        &self,
        session: &mut CpuSession,
        drafter: &mut D,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut target = CpuSpecTarget::new(self, session, prompt_tokens, max_new, tenant)?;
        generate_spec_core(
            &mut target,
            drafter,
            &self.cfg,
            &self.ecfg,
            &self.tokenizer,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the CPU seam (`self` = target, `draft` = small same-vocab draft).
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_cpu_tokens(
        &self,
        session: &mut CpuSession,
        draft: &Self,
        draft_session: &mut CpuSession,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut drafter =
            ModelDrafter::new_cpu(draft, draft_session, prompt_tokens, max_new, tenant)?;
        self.generate_spec_with_cpu_tokens(
            session,
            &mut drafter,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the Vulkan seam with any [`SpecDrafter`].
    #[cfg(not(target_os = "macos"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_with_vulkan_tokens<D: SpecDrafter>(
        &self,
        session: &mut DenseVulkanSession,
        drafter: &mut D,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut target = VulkanSpecTarget::new(self, session, prompt_tokens, tenant)?;
        generate_spec_core(
            &mut target,
            drafter,
            &self.cfg,
            &self.ecfg,
            &self.tokenizer,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the Vulkan seam (`self` = target, `draft` = small same-vocab draft).
    #[cfg(not(target_os = "macos"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_vulkan_tokens(
        &self,
        session: &mut DenseVulkanSession,
        draft: &Self,
        draft_session: &mut DenseVulkanSession,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut drafter = ModelDrafter::new_vulkan(draft, draft_session, prompt_tokens, tenant)?;
        self.generate_spec_with_vulkan_tokens(
            session,
            &mut drafter,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the Metal seam with any [`SpecDrafter`].
    #[cfg(target_os = "macos")]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_with_metal_tokens<D: SpecDrafter>(
        &self,
        session: &mut DenseMetalSession,
        drafter: &mut D,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut target = MetalSpecTarget::new(self, session, prompt_tokens, tenant)?;
        generate_spec_core(
            &mut target,
            drafter,
            &self.cfg,
            &self.ecfg,
            &self.tokenizer,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the Metal seam (`self` = target, `draft` = small same-vocab draft).
    #[cfg(target_os = "macos")]
    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate input of the run"
    )]
    pub(crate) fn generate_spec_metal_tokens(
        &self,
        session: &mut DenseMetalSession,
        draft: &Self,
        draft_session: &mut DenseMetalSession,
        prompt_tokens: &[u32],
        max_new: usize,
        k: usize,
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<(crate::GenStats, SpecStats)> {
        let tenant = req.and_then(RequestCtx::tenant);
        let mut drafter = ModelDrafter::new_metal(draft, draft_session, prompt_tokens, tenant)?;
        self.generate_spec_with_metal_tokens(
            session,
            &mut drafter,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
    }

    /// Speculative decoding on the Metal seam (`self` = target, `draft` = small same-tokenizer
    /// model), delegating to the unified backend-generic driver.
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
        req: Option<&RequestCtx>,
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

    /// Token-id twin of [`generate_metal_spec`](Self::generate_metal_spec).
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
        req: Option<&RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_spec_metal_tokens(
            session,
            draft,
            draft_session,
            prompt_tokens,
            max_new,
            k,
            req,
            on_piece,
        )
        .map(|(stats, _)| stats)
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
/// matter what the draft proposed.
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

/// Probability assigned to token `x` in truncated distribution `dist`, or `0.0` if absent.
fn dist_prob(dist: &[(u32, f32)], x: u32) -> f32 {
    dist.iter()
        .find(|&&(id, _)| id == x)
        .map_or(0.0, |&(_, p)| p)
}

/// The rejection-sampling residual `max(p - q, 0)`, renormalized to sum to 1 — the distribution
/// [`spec_accept_stochastic`] resamples from on a coin-flip rejection.
///
/// Indexes `q` by token id when both supports are nontrivial so two full-vocabulary
/// distributions run in O(|p| + |q|) instead of O(|p| * |q|), while preserving `p`'s entry
/// order and first-occurrence `q` lookup semantics.
pub(super) fn residual_dist(p: &[(u32, f32)], q: &[(u32, f32)]) -> Vec<(u32, f32)> {
    let mut residual: Vec<(u32, f32)> = Vec::with_capacity(p.len());
    let mut sum = 0.0f32;
    // Tiny `p` or `q` (e.g. a 1-entry n-gram proposal) stays zero-allocation in O(|p| + |q|).
    let q_index = (p.len() > 8 && q.len() > 8).then(|| {
        let mut map = std::collections::HashMap::with_capacity(q.len());
        for &(id, qv) in q {
            // Keep the first occurrence per token id, matching `dist_prob`'s linear `.find()`.
            map.entry(id).or_insert(qv);
        }
        map
    });
    for &(id, pv) in p {
        let qv = match &q_index {
            Some(map) => map.get(&id).copied().unwrap_or(0.0),
            None => dist_prob(q, id),
        };
        let r = (pv - qv).max(0.0);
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

/// Temperature-aware speculative accept rule — the stochastic sibling of [`spec_accept`], used
/// when `temp > 0` (Leviathan & Kalman 2023 / Chen et al. 2023).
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
        let ratio = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
        let u = crate::sampling::next_uniform(rng);
        if u < ratio {
            continue;
        }
        let residual = residual_dist(&p_dists[i], &q_dists[i]);
        let next = if !residual.is_empty() {
            crate::sampling::sample_from_dist(&residual, rng)
        } else {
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
    let bonus = crate::sampling::sample_from_dist(&p_dists[cand.len()], rng);
    (cand.len(), bonus)
}
