//! The MTP self-speculative generation loop: verify, accept, commit.

use super::*;
use std::ops::ControlFlow;

pub(super) mod trunk;
use trunk::{
    restore_prompt, run_m1_reverify, run_prefill, run_prime_last, run_verify, run_verify_full,
};

#[cfg(test)]
mod prime_tests;

/// Top-2 logit margin below which a GPU greedy verify row is re-verified at `m = 1` on the
/// ordinary decode path so int8-activation / multi-row rounding noise cannot flip a close-margin
/// argmax relative to non-speculative greedy decode.
const TIGHT_MARGIN_THRESHOLD: f32 = 0.5;

/// Returns `(argmax_id, top1 - top2)` for a logits row (strict-`>` lowest-index tie-break,
/// matching `sampling::argmax` and GPU `Op::Argmax`).
fn top2_margin(row: &[f32]) -> (u32, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best_i = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let margin = if best_v.is_finite() && second_v.is_finite() {
        best_v - second_v
    } else {
        f32::INFINITY
    };
    (best_i as u32, margin)
}

// ─── The MTP self-speculative generation loop + run/serve wiring (issue #33) ───────────────────

/// llama.cpp's oracle run used `--spec-draft-n-max 6` (`docs/models/mtp.md`) — the max candidates drafted
/// per cycle before a batched verify.
pub const DEFAULT_N_MAX: usize = 6;

/// Cumulative per-phase wall time + accept-rate counters over one `generate_mtp_spec_vulkan_timed`
/// run (issue #33 — `infr bench`/`infr compare`'s perf-bottleneck visibility pass: the numbers of
/// the per-cycle `tracing` lines `INFR_PROF_STAGES` prints (`docs/models/mtp.md`), returned so a
/// caller need not scrape the log). `draft_secs`/`verify_secs`/`catchup_secs` sum every
/// cycle's three timed sections (the SAME three the `[mtp cycle N]` debug line prints); the one-time
/// prompt prime is deliberately excluded — it's already `GenStats::prompt_secs`, not
/// part of the steady-state decode this breakdown characterizes.
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpTiming {
    pub draft_secs: f64,
    pub verify_secs: f64,
    pub catchup_secs: f64,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl MtpTiming {
    /// Fold another run's counters in (bench averages several reps — see `infr-cli`'s
    /// `bench_mtp_tg`).
    pub fn add(&mut self, other: &Self) {
        self.draft_secs += other.draft_secs;
        self.verify_secs += other.verify_secs;
        self.catchup_secs += other.catchup_secs;
        self.total_drafted += other.total_drafted;
        self.total_accepted += other.total_accepted;
    }

    /// Draft acceptance rate (`accepted / drafted`) — llama.cpp's `alpha`.
    pub fn alpha(&self) -> f64 {
        self.total_accepted as f64 / self.total_drafted.max(1) as f64
    }

    /// `(draft%, verify%, catchup%)` of the three phases' summed wall time — the breakdown that
    /// tells the next perf pass where the net-negative time actually goes.
    pub fn phase_shares(&self) -> (f64, f64, f64) {
        let total = self.draft_secs + self.verify_secs + self.catchup_secs;
        if total <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        (
            100.0 * self.draft_secs / total,
            100.0 * self.verify_secs / total,
            100.0 * self.catchup_secs / total,
        )
    }
}

/// The base row of the NON-leading verify branch (`generate_mtp_spec_core`'s cycle-2+ path): the
/// verify feed is `committed ++ cand`, and after a re-prefill the trunk returns `m` rows whose LAST
/// `cand.len() + 1` are the real leading row (position `n_past`, re-confirming `cand[0]`) followed
/// by the `cand.len()` draft rows — so the leading row sits at `base = m - (cand.len() + 1)`.
///
/// Guards the `usize` subtraction. The `debug_assert_eq!(m, cand.len())` on the LEADING
/// branches never covers this one; a state edge with `m < cand.len() + 1` would wrap to a huge index
/// and panic on the subsequent slice. Return an `Err` instead of underflowing.
pub(super) fn nonleading_base(m: usize, cand_len: usize) -> Result<usize> {
    anyhow::ensure!(
        m > cand_len,
        "mtp verify: got {m} row(s) but the non-leading branch needs at least cand.len()+1 = {} \
         (leading row + {cand_len} draft rows)",
        cand_len + 1
    );
    Ok(m - (cand_len + 1))
}

/// The cycle-1 (and post-reprime) VIRTUAL leading row (`generate_mtp_spec_core`'s doc + `backends.rs`'s
/// "The `+1` leading row" section): the row that re-confirms/predicts a cycle's `cand[0]`, absent from
/// the verify feed because the prime/reprime already cached it, spliced in so the SAME accept/catch-up
/// code handles cycle 1 like every later cycle.
///
/// Bundling `h` with its prediction into one `Option<Leading>` enforces the present-or-absent
/// lock-step the three former `leading_{h,id,dist}` Options had to maintain by hand — `h` is ALWAYS
/// present when a leading row exists, and EXACTLY one of the greedy `Id` / stochastic `Dist`
/// predictions is (matching the `stochastic` flag), instead of two independently-`Option`al fields a
/// future edit could desync.
struct Leading {
    /// The leading row's target hidden (position `n_past`) — row 0 of `catchup_h_all`.
    pub(super) h: Vec<f32>,
    /// The leading row's prediction, in the flavor the accept rule for this run consumes.
    pred: LeadingPred,
    /// Penalized target logits row when `logprobs` is requested or tight-margin check applies.
    logits: Option<Vec<f32>>,
}

/// The leading row's prediction — greedy hands back just the argmax id (GPU-resident verify, issue
/// #31); the stochastic accept rule needs the full truncated proposal distribution instead.
enum LeadingPred {
    Id(u32),
    Dist(Vec<(u32, f32)>),
}

/// What the steps of one speculative run share and none of them changes.
#[derive(Clone, Copy)]
struct SpecCx<'a> {
    be: &'a dyn Backend,
    bind: &'a BindWeightFn<'a>,
    prebound: Option<&'a crate::seam::BoundWeights>,
    model: &'a crate::SeamModel,
    cfg: &'a crate::Config,
    ec: &'a crate::EngineConfig,
    req: Option<&'a crate::sampling::RequestCtx>,
    max_ctx: usize,
    max_new: usize,
    sampler: crate::sampling::Sampler,
    /// `temp > 0 && top_k != 1`: the accept rule reads distributions, not argmax ids.
    stochastic: bool,
    /// Download full `[m, vocab]` logits from `run_verify_full` instead of GPU argmax ids
    /// (needed for stochastic accept, host penalties/logit_bias, logprobs, or GPU tight-margin
    /// re-verification).
    need_host_logits: bool,
    /// Re-verify greedy rows with `top1 - top2 < TIGHT_MARGIN_THRESHOLD` at `m = 1` on GPU
    /// backends so close-margin argmax never diverges from non-speculative greedy decode.
    check_tight_margin: bool,
    /// Per-token top-N logprobs requested by `req` (`None` = disabled).
    logprobs_top_n: Option<usize>,
    ne: usize,
    ignore_eos: bool,
    /// Whether the trunk's recurrent state is snapshotted and rolled back (`spec.mtp_ckpt`).
    mtp_ckpt: bool,
    /// Whether a grown rollback window is re-prefilled on its own (`spec.mtp_reprime`).
    mtp_reprime: bool,
    /// Log each cycle's counts and times (`prof.stages`).
    time_mtp: bool,
}

/// The most rows the next verify may run (window plus drafts); capped at 8 so every verify batch
/// stays within the `MMV_MROW_ROWS` (<= 8) band whose reduction layout is bit-identical to `m = 1`
/// decode (`mmv_row1_bit_identical`).
const MTP_REPRIME_MAX_M: usize = 8;

/// Ids, logits and hidden rows of one verify; the flavor leaves ids or logits empty.
type Verified = (Vec<u32>, Vec<f32>, Vec<f32>);

/// One verify over `tokens`, in the flavor the run's accept rule reads.
fn verify_feed(
    cx: &SpecCx<'_>,
    tokens: &[u32],
    trunk_state: &mut Option<crate::seam::SeamKv>,
) -> Result<Verified> {
    let SpecCx {
        be,
        bind,
        prebound,
        model,
        cfg,
        ec,
        req,
        max_ctx,
        need_host_logits,
        ..
    } = *cx;
    if need_host_logits {
        let (vlogits, h_rows) = run_verify_full(
            be,
            bind,
            prebound,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            tokens,
            trunk_state,
            max_ctx,
            req,
        )?;
        Ok((Vec::new(), vlogits, h_rows))
    } else {
        let (vids, h_rows) = run_verify(
            be,
            bind,
            prebound,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            tokens,
            trunk_state,
            max_ctx,
            req,
        )?;
        Ok((vids, Vec::new(), h_rows))
    }
}

/// What the prime leaves for the first cycle.
struct Primed {
    /// The target hidden at position `p - 2` (or zeros when `p == 1`), pairing with
    /// `prompt_tokens[p - 1]` at `pos = p - 1` in cycle 1's draft step 0.
    pending_h: Vec<f32>,
    /// Cycle 1's leading row (position `p - 1`).
    leading: Leading,
}

/// Prefill the un-cached prompt suffix as plain generation does, catch the head up over any
/// un-cached prefix rows and snapshot the trunk. Returns `(prime_secs, n_cached, primed)`, with
/// `primed == None` if the request aborted on the way.
fn prime(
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

/// The drafted ids and, on the stochastic path, each step's proposal distribution.
type Drafted = (Vec<u32>, Vec<Vec<(u32, f32)>>);

/// Draft up to `n_max_round` candidates past `id_last`.
#[expect(
    clippy::too_many_arguments,
    reason = "spec context, head session, draft state, penalties, and RNG"
)]
fn draft_cycle(
    cx: &SpecCx<'_>,
    head_sess: &mut MtpHeadSession,
    id_last: u32,
    pending_h: &[f32],
    n_past: usize,
    n_max_round: usize,
    penalties: Option<&crate::sampling::Penalties>,
    draft_rng: &mut u64,
) -> Result<Drafted> {
    let SpecCx {
        ec,
        sampler,
        stochastic,
        ..
    } = *cx;
    // cand: the drafted token ids, either flavor. q_dists: the stochastic flavor's per-step
    // truncated proposal distributions (empty/unused on the greedy path).
    if stochastic {
        let drafted = draft_stochastic(
            head_sess,
            id_last,
            pending_h,
            n_past,
            n_max_round,
            sampler,
            penalties,
            draft_rng,
        )?;
        let cand = drafted.iter().map(|(id, _)| *id).collect();
        let q_dists = drafted.into_iter().map(|(_, q)| q).collect();
        Ok((cand, q_dists))
    } else if head_sess.can_draft_chain() && ec.spec.mtp_draft_chain {
        // Fused single-submission chain (issue #33 follow-up — see `draft_chain`'s doc for the
        // correctness argument): replaces `n_max_round` sequential submit→wait→readback
        // round-trips with ONE compile+execute+download. `INFR_MTP_DRAFT_CHAIN=0` A/B
        // escape keeps the old per-step `draft()` path for comparison.
        let cand = head_sess.draft_chain(id_last, pending_h, n_past, n_max_round)?;
        Ok((cand, Vec::new()))
    } else {
        let drafted = draft(
            head_sess,
            id_last,
            pending_h,
            n_past,
            DEFAULT_P_MIN,
            n_max_round,
        )?;
        Ok((drafted.iter().map(|&(id, _)| id).collect(), Vec::new()))
    }
}

/// Output of one cycle's acceptance decision.
struct AcceptedCycle {
    accepted: usize,
    next_tok: u32,
    /// Penalized logits rows for `0..=accepted` (populated only when `logprobs` is requested).
    commit_logits: Vec<Vec<f32>>,
    /// Whether `trunk_state` was already rolled back and updated to a clean snapshot by an `m = 1`
    /// tight-margin re-verification during this cycle.
    reverified_trunk: bool,
}

/// How many of `cand` the target accepts, and the token it adds after them.
#[expect(
    clippy::too_many_arguments,
    reason = "context, drafted candidates, verify outputs, and mutable run state for m=1 re-verify"
)]
fn accept_cycle(
    cx: &SpecCx<'_>,
    run: &mut SpecRun<'_>,
    drafted: &Drafted,
    leading: Option<Leading>,
    vids: &[u32],
    vlogits: &[f32],
    m: usize,
    catchup_h_all: &mut [f32],
) -> Result<AcceptedCycle> {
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
        check_tight_margin,
        logprobs_top_n,
        ne,
        mtp_ckpt,
        ..
    } = *cx;
    let (cand, q_dists) = drafted;
    let vocab = cfg.vocab;
    let want_lp = logprobs_top_n.is_some();

    if stochastic {
        let mut step_pen = run.penalties.clone();
        let mut p_rows: Vec<Vec<(u32, f32)>> = Vec::with_capacity(cand.len() + 1);
        let mut lp_rows: Vec<Vec<f32>> = if want_lp {
            Vec::with_capacity(cand.len() + 1)
        } else {
            Vec::new()
        };
        if let Some(Leading {
            pred: LeadingPred::Dist(ld),
            logits: llogits,
            ..
        }) = leading
        {
            debug_assert_eq!(m, cand.len(), "cycle 1 verify carries no leading row");
            p_rows.push(ld);
            if want_lp && let Some(row) = llogits {
                lp_rows.push(row);
            }
            if let Some(p) = step_pen.as_mut()
                && !cand.is_empty()
            {
                p.observe(cand[0]);
            }
            for j in 0..m {
                let mut row = vlogits[j * vocab..(j + 1) * vocab].to_vec();
                if let Some(p) = step_pen.as_ref() {
                    p.apply(&mut row);
                }
                p_rows.push(crate::sampling::truncated_dist(&row, sampler));
                if want_lp {
                    lp_rows.push(row);
                }
                if let Some(p) = step_pen.as_mut()
                    && j + 1 < cand.len()
                {
                    p.observe(cand[j + 1]);
                }
            }
        } else {
            let base = nonleading_base(m, cand.len())?;
            for (idx, j) in (base..m).enumerate() {
                let mut row = vlogits[j * vocab..(j + 1) * vocab].to_vec();
                if let Some(p) = step_pen.as_ref() {
                    p.apply(&mut row);
                }
                p_rows.push(crate::sampling::truncated_dist(&row, sampler));
                if want_lp {
                    lp_rows.push(row);
                }
                if let Some(p) = step_pen.as_mut()
                    && idx < cand.len()
                {
                    p.observe(cand[idx]);
                }
            }
        }
        let (accepted, next_tok) =
            crate::seam::model::spec_accept_stochastic(cand, q_dists, &p_rows, &mut run.rng);
        if want_lp {
            lp_rows.truncate(accepted + 1);
        }
        return Ok(AcceptedCycle {
            accepted,
            next_tok,
            commit_logits: lp_rows,
            reverified_trunk: false,
        });
    }

    if !need_host_logits {
        let varg: Vec<u32> = if let Some(Leading {
            pred: LeadingPred::Id(lid),
            ..
        }) = leading
        {
            debug_assert_eq!(m, cand.len(), "cycle 1 verify carries no leading row");
            std::iter::once(lid).chain(vids.iter().copied()).collect()
        } else {
            let base = nonleading_base(m, cand.len())?;
            vids[base..].to_vec()
        };
        let (accepted, next_tok) = crate::seam::model::spec_accept(cand, &varg);
        return Ok(AcceptedCycle {
            accepted,
            next_tok,
            commit_logits: Vec::new(),
            reverified_trunk: false,
        });
    }

    // Greedy with host logits (tight-margin m=1 re-verification, penalties/logit_bias, and/or
    // logprobs). Walk rows sequentially up to the first mismatch so penalties observe the exact
    // accepted prefix and tight-margin re-verification runs only on rows actually reached.
    let has_leading = leading.is_some();
    let base = if has_leading {
        debug_assert_eq!(m, cand.len(), "cycle 1 verify carries no leading row");
        0
    } else {
        nonleading_base(m, cand.len())?
    };
    let (leading_id, leading_logits) = match leading {
        Some(Leading {
            pred: LeadingPred::Id(lid),
            logits,
            ..
        }) => (Some(lid), logits),
        _ => (None, None),
    };

    let mut step_pen = run.penalties.clone();
    let mut commit_logits = Vec::new();
    let mut reverified_trunk = false;
    let mut accepted = cand.len();
    let mut next_tok = 0u32;

    for j in 0..=cand.len() {
        let (row_id, row_logits) = if j == 0
            && let Some(lid) = leading_id
        {
            // Leading row was already penalized and (if needed) re-verified during prime/reprime.
            (lid, leading_logits.clone())
        } else {
            let vrow_idx = if has_leading { j - 1 } else { base + j };
            let mut row = vlogits[vrow_idx * vocab..(vrow_idx + 1) * vocab].to_vec();
            if let Some(p) = step_pen.as_ref() {
                p.apply(&mut row);
            }
            let (mut id, margin) = top2_margin(&row);
            if check_tight_margin && m > 1 && margin < TIGHT_MARGIN_THRESHOLD {
                // Restore the trunk to the last clean snapshot before stepping at m = 1, once.
                if !reverified_trunk && mtp_ckpt {
                    if let Some(st) = run.trunk_state.as_mut() {
                        st.mtp_restore_delta(be)?;
                    }
                    reverified_trunk = true;
                } else if !reverified_trunk {
                    reverified_trunk = true;
                }
                let mut prefix = Vec::with_capacity(run.committed.len() + j);
                prefix.extend_from_slice(&run.committed);
                prefix.extend_from_slice(&cand[..j]);
                let (mut m1_logits, m1_h) = run_m1_reverify(
                    be,
                    bind,
                    prebound,
                    model.gguf(),
                    cfg,
                    ec,
                    model.embd(),
                    &prefix,
                    run.prompt_len,
                    run.boundary,
                    run.trunk_state,
                    max_ctx,
                    req,
                )?;
                if mtp_ckpt && let Some(st) = run.trunk_state.as_mut() {
                    st.mtp_snapshot_delta(be, cfg)?;
                }
                run.boundary = prefix.len();
                if let Some(p) = step_pen.as_ref() {
                    p.apply(&mut m1_logits);
                }
                id = crate::sampling::argmax(&m1_logits) as u32;
                row = m1_logits;
                // Keep the head's catch-up hidden state aligned with the re-verified row.
                catchup_h_all[j * ne..(j + 1) * ne].copy_from_slice(&m1_h);
            }
            (id, want_lp.then_some(row))
        };

        if want_lp && let Some(r) = row_logits {
            commit_logits.push(r);
        }

        if j < cand.len() && row_id == cand[j] {
            if let Some(p) = step_pen.as_mut() {
                p.observe(cand[j]);
            }
            continue;
        }
        accepted = j;
        next_tok = row_id;
        break;
    }

    Ok(AcceptedCycle {
        accepted,
        next_tok,
        commit_logits,
        reverified_trunk,
    })
}

/// Snapshot the trunk's state after a fully accepted cycle, or roll it back after a partial one.
/// `true`: it was rolled back.
fn settle_trunk(
    cx: &SpecCx<'_>,
    trunk_state: &mut Option<crate::seam::SeamKv>,
    all_accepted: bool,
    feed_len: usize,
    boundary: &mut usize,
) -> Result<bool> {
    let SpecCx { be, cfg, .. } = *cx;
    // DeltaNet rollback bookkeeping (see `mtp_ckpt`'s doc in [`generate_mtp_spec_core`]). A
    // fully-accepted cycle leaves the trunk's recurrent state on a clean committed prefix
    // (`cached == committed ++ cand`, every drafted row committed) — snapshot it as the new
    // rollback point. A partial/zero-accept cycle left the state polluted by the rejected
    // drafts — restore the last clean snapshot so the NEXT verify's prefix-diff re-prefills only
    // the short accepted suffix from there rather than triggering qwen35's full state reset.
    // `h_rows`/`varg` were already read by then, so the rollback only affects the trunk state the
    // next cycle consumes.
    if let Some(st) = trunk_state {
        if all_accepted {
            st.mtp_snapshot_delta(be, cfg)?;
            // The state covers `feed` = committed ++ cand (next_tok never went through
            // the trunk this cycle) — that's the snapshot's committed length.
            *boundary = feed_len;
        } else {
            st.mtp_restore_delta(be)?;
            // A clean boundary may need re-establishing at the END of this cycle (after
            // the accepted tokens + next_tok are committed) — see `mtp_reprime`'s doc in
            // [`generate_mtp_spec_core`].
            return Ok(true);
        }
    }
    Ok(false)
}

/// Commit and stream a cycle's accepted drafts, then the target's own token. `true`: the
/// generation is over.
fn commit_cycle(
    cx: &SpecCx<'_>,
    run: &mut SpecRun<'_>,
    accepted: &[u32],
    next_tok: u32,
    commit_logits: &[Vec<f32>],
    on_piece: &mut impl FnMut(&str),
) -> bool {
    let SpecCx {
        model,
        cfg,
        req,
        max_new,
        logprobs_top_n,
        ignore_eos,
        ..
    } = *cx;
    let hit_eos = |t: u32| !ignore_eos && cfg.is_eos(t);
    let mut stop = false;
    for (idx, &c) in accepted.iter().enumerate() {
        let eos_hit = hit_eos(c);
        if let Some(p) = run.penalties.as_mut() {
            p.observe(c);
        }
        if let (Some(r), Some(top_n), Some(row)) = (req, logprobs_top_n, commit_logits.get(idx)) {
            r.push_logprob(crate::sampling::token_logprob(row, c, top_n));
        }
        run.out.push(c);
        run.committed.push(c);
        if eos_hit {
            run.natural_stop = true;
        } else {
            crate::stream_reply(model.tokenizer(), &mut run.printed, &[c], req, on_piece);
        }
        if eos_hit || run.out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
            break;
        }
    }
    if !stop {
        let eos_hit = hit_eos(next_tok);
        if let Some(p) = run.penalties.as_mut() {
            p.observe(next_tok);
        }
        if let (Some(r), Some(top_n), Some(row)) =
            (req, logprobs_top_n, commit_logits.get(accepted.len()))
        {
            r.push_logprob(crate::sampling::token_logprob(row, next_tok, top_n));
        }
        run.out.push(next_tok);
        run.committed.push(next_tok);
        if eos_hit {
            run.natural_stop = true;
        } else {
            crate::stream_reply(
                model.tokenizer(),
                &mut run.printed,
                &[next_tok],
                req,
                on_piece,
            );
        }
        if eos_hit || run.out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
        }
    }
    stop
}

/// What one speculative run carries from a cycle to the next.
struct SpecRun<'t> {
    trunk_state: &'t mut Option<crate::seam::SeamKv>,
    /// The leading rows of `committed` that are the prompt.
    prompt_len: usize,
    /// Committed-token length of the last snapshot — the rollback window `committed.len() -
    /// boundary` is what the next verify re-prefills after a partial accept (`mtp_reprime`'s doc
    /// in [`generate_mtp_spec_core`]).
    boundary: usize,
    /// The next cycle's virtual leading row, from the prime or a reprime.
    leading: Option<Leading>,
    committed: Vec<u32>,
    id_last: u32,
    pending_h: Vec<f32>,
    n_past: usize,
    /// Target accept/resample RNG stream (never consumed by draft steps).
    rng: u64,
    /// Deterministic draft-only RNG stream derived from `rng` so draft draws never perturb
    /// target accept/resample draws.
    draft_rng: u64,
    /// Active repetition penalties / `logit_bias` from `RequestCtx` (`None` when neutral).
    penalties: Option<crate::sampling::Penalties>,
    printed: crate::StreamOffsets,
    out: Vec<u32>,
    natural_stop: bool,
    cycle: usize,
    /// The per-cycle sections `INFR_PROF_STAGES`'s log line times, summed across the whole run,
    /// and the accept counters.
    timing: MtpTiming,
}

/// Prefill the committed suffix on its own, snapshot the clean state and keep the last row as the
/// next cycle's leading row, as the prompt prime does for cycle 1.
fn reprime(cx: &SpecCx<'_>, run: &mut SpecRun<'_>) -> Result<()> {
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
        check_tight_margin,
        logprobs_top_n,
        mtp_ckpt,
        ..
    } = *cx;
    let t_reprime = std::time::Instant::now();
    let prev_boundary = run.boundary;
    let (rid, mut rlogits, mut rh) = run_prime_last(
        be,
        bind,
        prebound,
        model.gguf(),
        cfg,
        ec,
        model.embd(),
        &run.committed,
        run.trunk_state,
        max_ctx,
        need_host_logits,
        req,
    )?;
    let (pred, leading_logits) = if need_host_logits {
        anyhow::ensure!(
            rlogits.len() == cfg.vocab,
            "mtp reprime: expected {} logits, got {}",
            cfg.vocab,
            rlogits.len()
        );
        if let Some(p) = run.penalties.as_ref() {
            p.apply(&mut rlogits);
        }
        if stochastic {
            let dist = crate::sampling::truncated_dist(&rlogits, sampler);
            let keep = logprobs_top_n.is_some().then_some(rlogits);
            (LeadingPred::Dist(dist), keep)
        } else {
            let (mut id, margin) = top2_margin(&rlogits);
            if check_tight_margin
                && run.committed.len() > prev_boundary + 1
                && margin < TIGHT_MARGIN_THRESHOLD
            {
                if mtp_ckpt && let Some(st) = run.trunk_state.as_mut() {
                    st.mtp_restore_delta(be)?;
                }
                let (mut m1_logits, m1_h) = run_m1_reverify(
                    be,
                    bind,
                    prebound,
                    model.gguf(),
                    cfg,
                    ec,
                    model.embd(),
                    &run.committed,
                    run.prompt_len,
                    prev_boundary,
                    run.trunk_state,
                    max_ctx,
                    req,
                )?;
                if let Some(p) = run.penalties.as_ref() {
                    p.apply(&mut m1_logits);
                }
                id = crate::sampling::argmax(&m1_logits) as u32;
                rlogits = m1_logits;
                rh = m1_h;
            }
            let keep = logprobs_top_n.is_some().then_some(rlogits);
            (LeadingPred::Id(id), keep)
        }
    } else {
        (LeadingPred::Id(rid), None)
    };
    // `rh` is `next_tok`'s own hidden `h_{n_past}` (position `committed.len() - 1`), which
    // becomes the next cycle's virtual leading row (`catchup_h_all[0]`). Leave `run.pending_h`
    // untouched: it already holds `h_{n_past - 1}`, which pairs with `id_last = next_tok` at
    // `pos = n_past` in the next cycle's `draft_cycle` step 0.
    run.leading = Some(Leading {
        h: rh,
        pred,
        logits: leading_logits,
    });
    if let Some(st) = run.trunk_state.as_mut() {
        st.mtp_snapshot_delta(be, cfg)?;
    }
    run.boundary = run.committed.len();
    run.timing.catchup_secs += t_reprime.elapsed().as_secs_f64();
    Ok(())
}

/// The `h` rows to catch the head's KV up with: row 0 is the leading row's (the virtual one where
/// the verify carried none), the rest are this cycle's own verify output.
fn catchup_rows(
    leading_h: Option<Vec<f32>>,
    h_rows: &[f32],
    cand_len: usize,
    ne: usize,
) -> Result<Vec<f32>> {
    Ok(if let Some(lh) = leading_h {
        let mut v = lh;
        v.extend_from_slice(h_rows);
        v
    } else {
        let base = nonleading_base(h_rows.len() / ne, cand_len)?;
        h_rows[base * ne..].to_vec()
    })
}

/// One cycle: draft, verify, accept, catch the head up and commit, then re-prime the window where
/// it has grown too long. `Break`: the run is over.
fn run_cycle(
    cx: &SpecCx<'_>,
    head_sess: &mut MtpHeadSession,
    head_state: &mut MtpDraftState,
    run: &mut SpecRun<'_>,
    n_max_round: usize,
    on_piece: &mut impl FnMut(&str),
) -> Result<ControlFlow<()>> {
    let SpecCx {
        be,
        bind,
        prebound,
        model,
        cfg,
        ec,
        req,
        max_ctx,
        ne,
        mtp_ckpt,
        mtp_reprime,
        time_mtp,
        ..
    } = *cx;
    run.cycle += 1;

    let t_draft = std::time::Instant::now();
    let drafted = draft_cycle(
        cx,
        head_sess,
        run.id_last,
        &run.pending_h,
        run.n_past,
        n_max_round,
        run.penalties.as_ref(),
        &mut run.draft_rng,
    )?;
    let (cand, _) = &drafted;
    let draft_secs = t_draft.elapsed().as_secs_f64();
    run.timing.draft_secs += draft_secs;
    if crate::sampling::abort_requested(req) {
        return Ok(ControlFlow::Break(()));
    }

    let mut feed = run.committed.clone();
    feed.extend_from_slice(cand);
    let t_verify = std::time::Instant::now();
    // Without a checkpoint a recurrent state is rebuilt from position 0, and the prompt's rows of
    // it come from plain generation's prefill, not from the verify.
    restore_prompt(
        be,
        bind,
        prebound,
        model.gguf(),
        cfg,
        ec,
        model.embd(),
        &feed,
        run.prompt_len,
        run.trunk_state,
        max_ctx,
        req,
    )?;
    // vids: greedy flavor's per-row argmax ids. vlogits: full [m*vocab] logits when host
    // sampling, penalties, logprobs, or tight-margin re-verification is active.
    let (vids, vlogits, h_rows) = verify_feed(cx, &feed, run.trunk_state)?;
    let verify_secs = t_verify.elapsed().as_secs_f64();
    run.timing.verify_secs += verify_secs;
    if crate::sampling::abort_requested(req) {
        if mtp_ckpt && let Some(st) = run.trunk_state.as_mut() {
            st.mtp_restore_delta(be)?;
        }
        return Ok(ControlFlow::Break(()));
    }
    let m = h_rows.len() / ne;

    let leading = run.leading.take();
    let leading_h = leading.as_ref().map(|l| l.h.clone());
    let mut catchup_h_all = catchup_rows(leading_h, &h_rows, cand.len(), ne)?;

    let AcceptedCycle {
        accepted,
        next_tok,
        commit_logits,
        reverified_trunk,
    } = accept_cycle(
        cx,
        run,
        &drafted,
        leading,
        &vids,
        &vlogits,
        m,
        &mut catchup_h_all,
    )?;
    run.timing.total_drafted += cand.len();
    run.timing.total_accepted += accepted;

    let t_catchup = std::time::Instant::now();
    // `draft_cycle` step 0 already wrote `(id_last, pending_h)` = `(t_{n_past}, h_{n_past-1})`
    // at `n_past`. Accepted drafts `cand[..accepted]` occupy `n_past + 1 ..= n_past + accepted`
    // and were drafted with the head's own `h_mtp`, so overwrite only those rows with their true
    // target hidden states `catchup_h_all[..accepted]` (= `h_{n_past} .. h_{n_past+accepted-1}`).
    // `next_tok` (at `n_past + accepted + 1`) is deferred to the next cycle's `draft_cycle`
    // step 0 with `pending_h = catchup_h_all[accepted]` (= `h_{n_past + accepted}`), avoiding
    // duplicate KV writes and matching `speculative-simple.cpp`.
    if accepted > 0 {
        catch_up(
            head_sess,
            &cand[..accepted],
            &catchup_h_all[..accepted * ne],
            run.n_past + 1,
        )?;
    }
    let catchup_secs = t_catchup.elapsed().as_secs_f64();
    run.pending_h = catchup_h_all[accepted * ne..(accepted + 1) * ne].to_vec();
    run.timing.catchup_secs += catchup_secs;
    if crate::sampling::abort_requested(req) {
        if !reverified_trunk
            && mtp_ckpt
            && let Some(st) = run.trunk_state.as_mut()
        {
            st.mtp_restore_delta(be)?;
        }
        return Ok(ControlFlow::Break(()));
    }

    let (build_secs, exec_secs) = head_sess.take_timing();
    if time_mtp {
        tracing::info!(
            "[mtp cycle {}] drafted={} accepted={accepted} \
             draft={:.1}ms verify={:.1}ms catchup={:.1}ms build={:.1}ms exec={:.1}ms",
            run.cycle,
            cand.len(),
            draft_secs * 1e3,
            verify_secs * 1e3,
            catchup_secs * 1e3,
            build_secs * 1e3,
            exec_secs * 1e3,
        );
    }

    let before_len = run.committed.len();
    let stop = commit_cycle(
        cx,
        run,
        &cand[..accepted],
        next_tok,
        &commit_logits,
        on_piece,
    );
    let added = run.committed.len() - before_len;
    if added == accepted + 1 {
        head_state.cached.clear();
        head_state
            .cached
            .extend_from_slice(&run.committed[..run.committed.len() - 1]);
        head_state.pending_h.clone_from(&run.pending_h);
    } else if added > 0 {
        head_state.cached.clear();
        head_state.cached.extend_from_slice(&run.committed);
        head_state.pending_h = catchup_h_all[added * ne..(added + 1) * ne].to_vec();
    }

    let restored = if reverified_trunk {
        // Tight-margin m=1 re-verification already rolled back and snapshotted `run.trunk_state`
        // at a clean committed boundary (`run.boundary`).
        true
    } else {
        mtp_ckpt
            && settle_trunk(
                cx,
                run.trunk_state,
                accepted == cand.len() && run.committed.len() >= feed.len(),
                feed.len(),
                &mut run.boundary,
            )?
    };
    if stop {
        return Ok(ControlFlow::Break(()));
    }

    run.id_last = next_tok;
    run.n_past = run.committed.len() - 1;

    // Partial-accept boundary re-prime (`mtp_reprime`'s doc in [`generate_mtp_spec_core`]): when
    // the rollback window has grown enough that the NEXT verify would leave the small-m
    // fast-tile regime, prefill the committed suffix now (prefix-diff from the just-restored
    // snapshot — the SAME rows the next verify would otherwise re-run inside its own pass),
    // snapshot the clean state, and hand the last row to the next cycle as its leading row
    // exactly like the prompt prime does for cycle 1. Timed into the catchup bucket: it's
    // committed-boundary maintenance, not verify work. Uses [`run_prime_last`], NOT
    // [`run_verify`]/[`run_verify_full`]: only the LAST row's id/logits/h is ever read (it
    // becomes the next cycle's [`Leading`] + `run.pending_h`), so a full VERIFY's per-row
    // lm_head here would compute up to `MTP_REPRIME_MAX_M`-1 rows of vocab-wide GEMM that are
    // immediately thrown away — see `run_prime_last`'s doc.
    if restored
        && mtp_reprime
        && (run.committed.len() - run.boundary) + DEFAULT_N_MAX > MTP_REPRIME_MAX_M
    {
        reprime(cx, run)?;
    }
    Ok(ControlFlow::Continue(()))
}

/// What one MTP run may use: the reply it was asked for, the reply it gets and the KV capacity
/// of the trunk and the head.
#[derive(Debug, Clone, Copy)]
pub(super) struct MtpBudget {
    asked: usize,
    max_new: usize,
    pub(super) max_ctx: usize,
}

impl MtpBudget {
    /// The budget of a run over a `prompt_len`-token prompt. As a one-shot's, the reply is held
    /// to [`crate::seam::one_shot_ctx`] (`--ctx`, else the trained context), and the KV capacity
    /// never passes it, so the trunk refuses a longer prompt as [`crate::ContextOverflow`]. A
    /// percentage resolves against the trained context: a session fits its default, and a
    /// percentage of that fit, to VRAM, which MTP does not.
    pub(super) fn of(model: &crate::SeamModel, prompt_len: usize, max_new: usize) -> Self {
        let ctx = crate::seam::one_shot_ctx(model.config(), model.engine_cfg());
        let reply = crate::seam::model::reply_budget(max_new, ctx, prompt_len);
        // Room past the reply for the last cycle's drafts, never past the context.
        let max_ctx = prompt_len
            .saturating_add(reply)
            .saturating_add(DEFAULT_N_MAX + 8)
            .min(ctx);
        Self {
            asked: max_new,
            max_new: reply,
            max_ctx,
        }
    }

    pub(super) fn with_ctx(asked: usize, max_new: usize, max_ctx: usize) -> Self {
        Self {
            asked,
            max_new,
            max_ctx,
        }
    }
}

/// The backend-generic MTP draft-verify-catchup loop — the shared body of the `_vulkan`/`_metal`
/// drivers. The trunk verify runs through `run_verify(be, bind, …)`; the draft head is the
/// caller-built [`MtpHeadSession`] (bound to the same `be`). Everything between — draft, accept,
/// catch-up, streaming — is backend-agnostic.
///
/// Sampling: reads `Sampler::from_cfg(&ec.sampling)` (`sampling.temp`/`top_k`/`top_p`) like the
/// non-MTP seam decode loop. `temp <= 0` takes the ORIGINAL greedy fast path — `draft` +
/// `crate::seam::model::spec_accept` against the trunk's GPU-resident argmax, bit-identical to
/// before this doc comment was added (pinned by `mtp_spec_matches_target_only_greedy`). `temp > 0`
/// takes the stochastic path — `draft_stochastic` + `crate::seam::model::spec_accept_stochastic`,
/// the standard speculative-sampling acceptance rule (Leviathan & Kalman 2023 / Chen et al. 2023),
/// which provably preserves the TARGET's sampling distribution instead of forcing pure greedy.
/// This is the fix for Qwen3.5/3.6 (thinking models) degenerating under MTP's old greedy-only
/// accept rule — see `docs/models/mtp.md` / issue #33's follow-up. Perf tradeoff: `temp > 0` can't use
/// either GPU-resident id-only fast path (verify's `Op::Argmax` or draft's fused
/// `Op::ArgmaxProb`) — the ratio/residual test needs each row's FULL truncated distribution, not
/// just an argmax id — so it downloads the full `[vocab]` logits row on every draft step AND every
/// verify row instead of 4 bytes each. Correctness over speed: the greedy path stays the fast one.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder and the request's own inputs, one per caller argument"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn generate_mtp_spec_core(
    be: &dyn Backend,
    bind: &BindWeightFn,
    model: &crate::SeamModel,
    head_sess: &mut MtpHeadSession,
    trunk_state: &mut Option<crate::seam::SeamKv>,
    budget: MtpBudget,
    prompt_tokens: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let mut scratch_head = MtpDraftState::default();
    generate_mtp_spec_core_with(
        be,
        bind,
        None,
        model,
        head_sess,
        &mut scratch_head,
        trunk_state,
        budget,
        prompt_tokens,
        req,
        on_piece,
    )
}

/// [`generate_mtp_spec_core`] with caller-held `head_state` and `prebound` trunk weights for
/// cross-turn prefix reuse on persistent sessions.
#[expect(
    clippy::too_many_arguments,
    reason = "the backend, its binder, prebound weights, head state and the request's own inputs"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn generate_mtp_spec_core_with(
    be: &dyn Backend,
    bind: &BindWeightFn,
    prebound: Option<&crate::seam::BoundWeights>,
    model: &crate::SeamModel,
    head_sess: &mut MtpHeadSession,
    head_state: &mut MtpDraftState,
    trunk_state: &mut Option<crate::seam::SeamKv>,
    budget: MtpBudget,
    prompt_tokens: &[u32],
    req: Option<&crate::sampling::RequestCtx>,
    mut on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let MtpBudget {
        asked,
        max_new,
        max_ctx,
    } = budget;
    let cfg = model.config();
    let ec = model.engine_cfg();
    let ne = cfg.n_embd;
    let time_mtp = ec.prof.stages;
    // qwen35 DeltaNet spec-decode rollback (default ON; A/B escape via INFR_MTP_CKPT=0): snapshot
    // the trunk's DeltaNet recurrent state at each clean committed boundary so a partial-accept
    // cycle rolls back to it and re-prefills only the short accepted suffix, instead of qwen35's
    // default full re-prefill-from-zero on the divergent feed (its append-only recurrent state
    // can't rewind by cache truncation — see `SeamKv::mtp_snapshot_delta` and the
    // `c.has_unrewindable_state()` branch
    // in `generate_dense_backend`'s `start` computation). Token-identical either way (a pure decode
    // speedup): restoring an exact state snapshot + re-prefilling the same committed tokens yields
    // the same recurrence as prefilling them from zero.
    let mtp_ckpt = ec.spec.mtp_ckpt;
    // Bounded rollback window (INFR_MTP_REPRIME=0 A/B escape): the snapshot above only advances
    // on FULL-accept cycles, so at low accept rates (alpha≈0.5 on repetitive/dummy prompts —
    // full-accept probability ≈ alpha^DEFAULT_N_MAX ≈ 2%) the boundary stalls and each cycle's
    // verify re-prefills a suffix that GROWS by (accepted+1) per cycle: measured verify m
    // climbing 7→36 on the 9B at alpha=0.51, which pushes every projection GEMM off the small-m
    // fast kernels (mrow/BM16 gate at m<=8/m<=16) onto larger tiles at 2-4x the per-row cost. The
    // fix (`reprime`, from `run_cycle`): when the NEXT verify's row count would leave the fast-tile
    // regime, re-prefill the committed suffix as its own pass right after this cycle commits —
    // the identical rows the next verify would have re-run anyway — snapshot the now-clean
    // boundary, and carry the pass's last row as the next cycle's leading row (the existing
    // cycle-1 mechanism). THRESHOLDED, not every-cycle: small-m GEMMs are weight-bandwidth-bound,
    // so splitting one m=13 verify into a m=7 reprime + m=6 verify streams the whole trunk (and
    // the vocab head) TWICE — measured a 4.6% mtp128 LOSS on the 4B when reprimed on every
    // partial cycle vs +22% on the 9B whose window actually blew out. Repriming only when
    // window + DEFAULT_N_MAX > MTP_REPRIME_MAX_M keeps typical cycles single-stream and caps the
    // verify at the BM16 tile's m<=16 gate (`DENSE_SMALL_TILE_MAX_M16`).
    let mtp_reprime = mtp_ckpt && ec.spec.mtp_reprime;
    let ignore_eos = ec.sampling.ignore_eos;
    // Per-request overrides layer over `ec.sampling` (RequestCtx > Config).
    let sampler = crate::sampling::Sampler::resolve(req, &ec.sampling);
    let rng = crate::sampling::resolve_seed(req, &ec.sampling);
    let draft_rng = rngr::XorShift64::from_mixed(rng ^ 0x9E37_79B9_7F4A_7C15).state();
    let stochastic = sampler.temp > 0.0 && sampler.top_k != 1;
    let mut penalties = crate::sampling::Penalties::resolve(req, &ec.sampling);
    let logprobs_top_n = req.and_then(|r| r.sampling().logprobs);
    let check_tight_margin = !stochastic && be.capabilities().name != "cpu-reference";
    let need_host_logits =
        stochastic || penalties.is_some() || logprobs_top_n.is_some() || check_tight_margin;

    anyhow::ensure!(!prompt_tokens.is_empty(), "generate_mtp_spec: empty prompt");
    let p = prompt_tokens.len();

    if let Some(pen) = penalties.as_mut() {
        pen.seed_prompt(prompt_tokens);
    }

    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }

    let cx = SpecCx {
        be,
        bind,
        prebound,
        model,
        cfg,
        ec,
        req,
        max_ctx,
        max_new,
        sampler,
        stochastic,
        need_host_logits,
        check_tight_margin,
        logprobs_top_n,
        ne,
        ignore_eos,
        mtp_ckpt,
        mtp_reprime,
        time_mtp,
    };

    // ── prime: prefill the un-cached prompt suffix, then catch the head up over it ─────────
    let (prime_verify_secs, n_cached, primed) = prime(
        &cx,
        head_sess,
        head_state,
        prompt_tokens,
        penalties.as_ref(),
        trunk_state,
    )?;
    let Some(Primed { pending_h, leading }) = primed else {
        return Ok((
            crate::GenStats {
                n_prompt: p - n_cached,
                prompt_secs: prime_verify_secs,
                n_cached,
                ..Default::default()
            },
            MtpTiming::default(),
        ));
    };
    let mut run = SpecRun {
        trunk_state,
        prompt_len: p,
        boundary: p,
        leading: Some(leading),
        committed: prompt_tokens.to_vec(),
        id_last: prompt_tokens[p - 1],
        pending_h,
        n_past: p - 1,
        rng,
        draft_rng,
        penalties,
        printed: crate::StreamOffsets::default(),
        out: Vec::new(),
        natural_stop: false,
        cycle: 0,
        timing: MtpTiming::default(),
    };
    let t_decode = std::time::Instant::now();

    while run.out.len() < max_new {
        if crate::sampling::abort_requested(req) {
            break;
        }
        let n_max_round = DEFAULT_N_MAX.min(max_new - run.out.len());
        if n_max_round == 0 {
            break;
        }
        match run_cycle(
            &cx,
            head_sess,
            head_state,
            &mut run,
            n_max_round,
            &mut on_piece,
        ) {
            Ok(flow) if flow.is_break() => break,
            Ok(_) => {}
            // The abort reached a forward rather than a poll. As plain generation past its
            // prompt prefill: a cancel ends the reply cleanly, with no token too, and a server
            // stop does so where the reply has one.
            Err(e)
                if (e.is::<infr_core::RequestCancelled>()
                    || (!run.out.is_empty() && infr_core::shutdown::is_shutdown_abort(&*e)))
                    && crate::sampling::abort_requested(req) =>
            {
                break;
            }
            Err(e) => return Err(e),
        }
    }

    let SpecRun {
        mut printed,
        out,
        natural_stop,
        cycle,
        timing,
        ..
    } = run;
    crate::finish_stream(&mut printed, crate::tail_flush(req), &mut on_piece);

    if time_mtp {
        let (dp, vp, cp) = timing.phase_shares();
        tracing::info!(
            "[mtp summary] {cycle} cycles, {}/{} accepted (alpha={:.3}), {} tokens generated, phase share: draft {dp:.0}% verify {vp:.0}% catchup {cp:.0}%",
            timing.total_accepted,
            timing.total_drafted,
            timing.alpha(),
            out.len()
        );
    }

    let mut stats = crate::GenStats {
        n_prompt: p - n_cached,
        prompt_secs: prime_verify_secs,
        n_gen: out.len(),
        decode_secs: t_decode.elapsed().as_secs_f64(),
        n_cached,
        ctx_full: false,
        natural_stop,
        grammar_stuck: false,
        n_chained: 0,
        decode_chain_allowed: None,
    };
    stats.ctx_full = crate::ran_out_of_context(asked, max_new, &stats);
    Ok((stats, timing))
}
