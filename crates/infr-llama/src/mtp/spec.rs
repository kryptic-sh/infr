//! The MTP self-speculative generation loop: verify, accept, commit.

use super::*;
use std::ops::ControlFlow;

pub(super) mod trunk;
use trunk::{run_prime_last, run_verify, run_verify_full};

// ─── The MTP self-speculative generation loop + run/serve wiring (issue #33) ───────────────────

/// llama.cpp's oracle run used `--spec-draft-n-max 6` (`docs/models/mtp.md`) — the max candidates drafted
/// per cycle before a batched verify.
pub const DEFAULT_N_MAX: usize = 6;

/// Cumulative per-phase wall time + accept-rate counters over one [`generate_mtp_spec_vulkan_timed`]
/// run (issue #33 — `infr bench`/`infr compare`'s perf-bottleneck visibility pass: the numbers of
/// the per-cycle `tracing` lines `INFR_PROF_STAGES` prints (`docs/models/mtp.md`), returned so a
/// caller need not scrape the log). `draft_secs`/`verify_secs`/`catchup_secs` sum every
/// cycle's three timed sections (the SAME three the `[mtp cycle N]` debug line prints); the one-time
/// prompt-prime VERIFY forward is deliberately excluded — it's already `GenStats::prompt_secs`, not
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
/// `cand.len() + 1` are the real leading row (position `n_past-1`, re-confirming `cand[0]`) followed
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
    /// The leading row's target hidden (position `n_past-1`) — row 0 of `catchup_h_all`.
    pub(super) h: Vec<f32>,
    /// The leading row's prediction, in the flavor the accept rule for this run consumes.
    pred: LeadingPred,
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
    model: &'a crate::SeamModel,
    cfg: &'a crate::Config,
    ec: &'a crate::EngineConfig,
    req: Option<&'a crate::sampling::RequestCtx>,
    max_ctx: usize,
    max_new: usize,
    sampler: crate::sampling::Sampler,
    /// `temp > 0`: the accept rule reads distributions, not argmax ids.
    stochastic: bool,
    ne: usize,
    ignore_eos: bool,
    /// Whether the trunk's recurrent state is snapshotted and rolled back (`spec.mtp_ckpt`).
    mtp_ckpt: bool,
    /// Whether a grown rollback window is re-prefilled on its own (`spec.mtp_reprime`).
    mtp_reprime: bool,
    /// Log each cycle's counts and times (`prof.stages`).
    time_mtp: bool,
}

/// The most rows the next verify may run (window plus drafts); see `mtp_reprime`'s doc in
/// [`generate_mtp_spec_core`].
const MTP_REPRIME_MAX_M: usize = 16;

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
        model,
        cfg,
        ec,
        max_ctx,
        stochastic,
        ..
    } = *cx;
    if stochastic {
        let (vlogits, h_rows) = run_verify_full(
            be,
            bind,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            tokens,
            trunk_state,
            max_ctx,
        )?;
        Ok((Vec::new(), vlogits, h_rows))
    } else {
        let (vids, h_rows) = run_verify(
            be,
            bind,
            model.gguf(),
            cfg,
            ec,
            model.embd(),
            tokens,
            trunk_state,
            max_ctx,
        )?;
        Ok((vids, Vec::new(), h_rows))
    }
}

/// What the prime leaves for the first cycle.
struct Primed {
    /// The target hidden at the prompt's last position.
    pending_h: Vec<f32>,
    /// Cycle 1's leading row.
    leading: Leading,
}

/// Verify the whole prompt, catch the head up over it and snapshot the trunk. Returns the verify's
/// seconds, and `None` for the rest where the request was aborted on the way.
fn prime(
    cx: &SpecCx<'_>,
    head_sess: &mut MtpHeadSession,
    prompt_tokens: &[u32],
    trunk_state: &mut Option<crate::seam::SeamKv>,
) -> Result<(f64, Option<Primed>)> {
    let SpecCx {
        be,
        cfg,
        sampler,
        stochastic,
        ne,
        mtp_ckpt,
        ..
    } = *cx;
    let p = prompt_tokens.len();
    let t_prime = std::time::Instant::now();
    // Greedy needs only the prime verify's per-row argmax ids (GPU-resident, `run_verify`); the
    // stochastic path needs the FULL logits (to build cycle 1's leading truncated distribution
    // below) — `run_verify_full`'s doc.
    let (ids0, logits0, h_rows0) = verify_feed(cx, prompt_tokens, trunk_state)?;
    let prime_verify_secs = t_prime.elapsed().as_secs_f64();
    if crate::sampling::abort_requested(cx.req) {
        return Ok((prime_verify_secs, None));
    }
    anyhow::ensure!(
        h_rows0.len() == p * ne,
        "prime verify: h_rows0 length {} != {p}*{ne}",
        h_rows0.len()
    );

    let mut shifted_h = vec![0f32; p * ne];
    if p > 1 {
        shifted_h[ne..].copy_from_slice(&h_rows0[..(p - 1) * ne]);
    }
    catch_up(head_sess, prompt_tokens, &shifted_h, 0)?;
    if crate::sampling::abort_requested(cx.req) {
        return Ok((prime_verify_secs, None));
    }

    // First clean committed boundary: the trunk's DeltaNet state now covers the whole prompt (the
    // prime verify left `cached == prompt_tokens`). Snapshot it so cycle 1's partial-accept case
    // (if any) can roll back here instead of re-prefilling from zero.
    if mtp_ckpt && let Some(st) = trunk_state.as_mut() {
        st.mtp_snapshot_delta(be, cfg)?;
    }

    let pending_h = h_rows0[(p - 1) * ne..].to_vec();
    // Cycle 1's virtual leading row (see `generate_mtp_spec_core`'s doc + `Leading`'s doc) —
    // `None` from cycle 2 on, once consumed. Greedy carries the row's ARGMAX ID (the GPU-resident
    // verify accept, issue #31, hands back just the ids); the stochastic path carries the row's
    // full truncated distribution instead, built from the prime verify's full logits row.
    // One `Option<Leading>` keeps `h` and the prediction present-or-absent in lock-step.
    let leading = Leading {
        h: pending_h.clone(),
        pred: if stochastic {
            LeadingPred::Dist(crate::sampling::truncated_dist(
                &logits0[(p - 1) * cfg.vocab..p * cfg.vocab],
                sampler,
            ))
        } else {
            LeadingPred::Id(ids0[p - 1])
        },
    };
    Ok((prime_verify_secs, Some(Primed { pending_h, leading })))
}

/// The drafted ids and, on the stochastic path, each step's proposal distribution.
type Drafted = (Vec<u32>, Vec<Vec<(u32, f32)>>);

/// Draft up to `n_max_round` candidates past `id_last`.
fn draft_cycle(
    cx: &SpecCx<'_>,
    head_sess: &mut MtpHeadSession,
    id_last: u32,
    pending_h: &[f32],
    n_past: usize,
    n_max_round: usize,
    rng: &mut u64,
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
            rng,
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

/// How many of `cand` the target accepts, and the token it adds after them.
fn accept_cycle(
    cx: &SpecCx<'_>,
    drafted: &Drafted,
    leading_pred: Option<LeadingPred>,
    vids: &[u32],
    vlogits: &[f32],
    m: usize,
    rng: &mut u64,
) -> Result<(usize, u32)> {
    let SpecCx {
        cfg,
        sampler,
        stochastic,
        ..
    } = *cx;
    let (cand, q_dists) = drafted;
    Ok(if stochastic {
        let vocab = cfg.vocab;
        let p_rows: Vec<Vec<(u32, f32)>> = if let Some(LeadingPred::Dist(ld)) = leading_pred {
            debug_assert_eq!(m, cand.len(), "cycle 1 verify carries no leading row");
            let mut v = Vec::with_capacity(m + 1);
            v.push(ld);
            v.extend((0..m).map(|j| {
                crate::sampling::truncated_dist(&vlogits[j * vocab..(j + 1) * vocab], sampler)
            }));
            v
        } else {
            let base = nonleading_base(m, cand.len())?;
            (base..m)
                .map(|j| {
                    crate::sampling::truncated_dist(&vlogits[j * vocab..(j + 1) * vocab], sampler)
                })
                .collect()
        };
        crate::seam::model::spec_accept_stochastic(cand, q_dists, &p_rows, rng)
    } else {
        let varg: Vec<u32> = if let Some(LeadingPred::Id(lid)) = leading_pred {
            debug_assert_eq!(m, cand.len(), "cycle 1 verify carries no leading row");
            std::iter::once(lid).chain(vids.iter().copied()).collect()
        } else {
            let base = nonleading_base(m, cand.len())?;
            vids[base..].to_vec()
        };
        crate::seam::model::spec_accept(cand, &varg)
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
    run: &mut SpecRun,
    accepted: &[u32],
    next_tok: u32,
    on_piece: &mut impl FnMut(&str),
) -> bool {
    let SpecCx {
        model,
        cfg,
        req,
        max_new,
        ignore_eos,
        ..
    } = *cx;
    let printed = &mut run.printed;
    let hit_eos = |t: u32| !ignore_eos && cfg.is_eos(t);
    let mut stop = false;
    for &c in accepted {
        let eos_hit = hit_eos(c);
        run.out.push(c);
        run.committed.push(c);
        if eos_hit {
            run.natural_stop = true;
        } else {
            crate::stream_reply(model.tokenizer(), printed, &[c], req, on_piece);
        }
        if eos_hit || run.out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
            break;
        }
    }
    if !stop {
        let eos_hit = hit_eos(next_tok);
        run.out.push(next_tok);
        run.committed.push(next_tok);
        if eos_hit {
            run.natural_stop = true;
        } else {
            crate::stream_reply(model.tokenizer(), printed, &[next_tok], req, on_piece);
        }
        if eos_hit || run.out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
        }
    }
    stop
}

/// What one speculative run carries from a cycle to the next.
struct SpecRun {
    trunk_state: Option<crate::seam::SeamKv>,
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
    rng: u64,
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
fn reprime(cx: &SpecCx<'_>, run: &mut SpecRun) -> Result<()> {
    let SpecCx {
        be,
        bind,
        model,
        cfg,
        ec,
        max_ctx,
        sampler,
        stochastic,
        ..
    } = *cx;
    let t_reprime = std::time::Instant::now();
    let (rid, rlogits, rh) = run_prime_last(
        be,
        bind,
        model.gguf(),
        cfg,
        ec,
        model.embd(),
        &run.committed,
        &mut run.trunk_state,
        max_ctx,
        stochastic,
    )?;
    let pred = if stochastic {
        anyhow::ensure!(
            rlogits.len() == cfg.vocab,
            "mtp reprime: expected {} logits, got {}",
            cfg.vocab,
            rlogits.len()
        );
        LeadingPred::Dist(crate::sampling::truncated_dist(&rlogits, sampler))
    } else {
        LeadingPred::Id(rid)
    };
    // The reprime pass re-decoded `next_tok` (committed's last row), so `rh` is
    // `next_tok`'s OWN hidden `h_{n_past_new-1}` — exactly the row-0 `h` the next draft wants
    // (position `n_past_new`, convention `(t_pos, h_{pos-1})`). Refresh `pending_h` with it,
    // replacing the one-step-stale predicting-hidden the common-path handoff left. (On
    // the non-reprime path `next_tok`'s own hidden isn't computed until the next verify, so
    // the stale handoff stands there — see the `pending_h` comment in [`run_cycle`].)
    run.pending_h.clone_from(&rh);
    run.leading = Some(Leading { h: rh, pred });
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
    run: &mut SpecRun,
    n_max_round: usize,
    on_piece: &mut impl FnMut(&str),
) -> Result<ControlFlow<()>> {
    let SpecCx {
        req,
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
        &mut run.rng,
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
    // vids: greedy flavor's per-row argmax ids. vlogits: stochastic flavor's full [m*vocab]
    // logits (`accept_cycle` builds each row's truncated target distribution from them).
    let (vids, vlogits, h_rows) = verify_feed(cx, &feed, &mut run.trunk_state)?;
    let verify_secs = t_verify.elapsed().as_secs_f64();
    run.timing.verify_secs += verify_secs;
    if crate::sampling::abort_requested(req) {
        return Ok(ControlFlow::Break(()));
    }
    let m = h_rows.len() / ne;

    // Consume the leading row ONCE (`Leading` bundles `h` + prediction in lock-step).
    // The accept rule below reads the prediction; the catch-up reads `h` — split the taken
    // value so each gets its half and the state auto-clears for cycle 2+ (`None` until reprime).
    let (leading_h, leading_pred) = match run.leading.take() {
        Some(Leading { h, pred }) => (Some(h), Some(pred)),
        None => (None, None),
    };
    let (accepted, next_tok) =
        accept_cycle(cx, &drafted, leading_pred, &vids, &vlogits, m, &mut run.rng)?;
    run.timing.total_drafted += cand.len();
    run.timing.total_accepted += accepted;

    let restored = mtp_ckpt
        && settle_trunk(
            cx,
            &mut run.trunk_state,
            accepted == cand.len(),
            feed.len(),
            &mut run.boundary,
        )?;

    let catchup_h_all = catchup_rows(leading_h, &h_rows, cand.len(), ne)?;
    let mut catchup_tokens: Vec<u32> = cand[..accepted].to_vec();
    catchup_tokens.push(next_tok);
    let catchup_h = &catchup_h_all[..(accepted + 1) * ne];

    let t_catchup = std::time::Instant::now();
    // Catch up at `n_past`, NOT `n_past + 1`. The draft appended its rows at absolute
    // positions `n_past + s` (`draft`/`forward_draft`, matching `speculative.cpp`'s
    // `dp.n_past + i`), so the committed tokens `[cand[..accepted] | next_tok]` occupy positions
    // `n_past .. n_past + accepted` and MUST overwrite the head's KV at exactly those rows —
    // `start_pos = n_past`. `catchup_h[0]` (= the leading row's h, target hidden at position
    // `n_past-1`) pairs with token position `n_past` under the head's `(t_pos, h_{pos-1})`
    // convention (see prime's `catch_up(..., 0)` with `shifted_h[i] = h_{i-1}`). The old `+1`
    // stored every (token, h) pair one row too high (wrong RoPE position + a stale h) and left
    // the draft's own stale row at `n_past` un-rewritten, corrupting the KV the NEXT cycle's
    // attention reads (an acceptance-rate bug; token-identity is VERIFY-guarded either way).
    catch_up(head_sess, &catchup_tokens, catchup_h, run.n_past)?;
    let catchup_secs = t_catchup.elapsed().as_secs_f64();
    // `pending_h` here is `h_{n_past+accepted-1}` — the target hidden that PREDICTED
    // `next_tok`, i.e. one step behind `next_tok`'s OWN hidden `h_{n_past+accepted}` that the
    // convention wants for the next draft's row-0 (position `n_past_new-1`). `next_tok` is
    // deferred through the trunk (it "never went through the trunk this cycle"), so its own
    // hidden is NOT computed here — the row at position `n_past+accepted` was fed the REJECTED
    // draft token, not `next_tok`. This one-step-stale handoff is the best available on the
    // common path; `reprime`, which DOES re-decode `next_tok`, corrects it.
    run.pending_h = catchup_h[accepted * ne..].to_vec();
    run.timing.catchup_secs += catchup_secs;
    if crate::sampling::abort_requested(req) {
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

    let stop = commit_cycle(cx, run, &cand[..accepted], next_tok, on_piece);
    if stop {
        return Ok(ControlFlow::Break(()));
    }

    run.id_last = next_tok;
    run.n_past = run.committed.len();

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
    budget: MtpBudget,
    prompt: &str,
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
    // Sampling config (see this fn's doc): temp<=0 keeps the original bit-identical greedy path;
    // temp>0 (the CLI's chat default, INFR_TEMP=0.6) takes the stochastic accept rule.
    let sampler = crate::sampling::Sampler::from_cfg(&ec.sampling);
    let rng = crate::sampling::seed_rng(&ec.sampling);
    let stochastic = sampler.temp > 0.0;

    let prompt_tokens = model.encode(prompt)?;
    anyhow::ensure!(!prompt_tokens.is_empty(), "generate_mtp_spec: empty prompt");
    let p = prompt_tokens.len();

    if crate::sampling::abort_requested(req) {
        return Ok((crate::GenStats::default(), MtpTiming::default()));
    }

    let cx = SpecCx {
        be,
        bind,
        model,
        cfg,
        ec,
        req,
        max_ctx,
        max_new,
        sampler,
        stochastic,
        ne,
        ignore_eos,
        mtp_ckpt,
        mtp_reprime,
        time_mtp,
    };
    let mut trunk_state: Option<crate::seam::SeamKv> = None;

    // ── prime: one VERIFY over the whole prompt, then catch the head up over it ──────────────
    let (prime_verify_secs, primed) = prime(&cx, head_sess, &prompt_tokens, &mut trunk_state)?;
    let Some(Primed { pending_h, leading }) = primed else {
        return Ok((
            crate::GenStats {
                n_prompt: p,
                prompt_secs: prime_verify_secs,
                ..Default::default()
            },
            MtpTiming::default(),
        ));
    };
    let mut run = SpecRun {
        trunk_state,
        boundary: p,
        leading: Some(leading),
        committed: prompt_tokens.clone(),
        id_last: prompt_tokens[p - 1],
        pending_h,
        n_past: p,
        rng,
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
        match run_cycle(&cx, head_sess, &mut run, n_max_round, &mut on_piece) {
            Ok(flow) if flow.is_break() => break,
            Ok(_) => {}
            // The stop reached a forward rather than a poll: the reply ends with what it has.
            Err(e)
                if !run.out.is_empty()
                    && infr_core::shutdown::is_shutdown_abort(&*e)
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
        n_prompt: p,
        prompt_secs: prime_verify_secs,
        n_gen: out.len(),
        decode_secs: t_decode.elapsed().as_secs_f64(),
        n_cached: 0,
        ctx_full: false,
        natural_stop,
        grammar_stuck: false,
        n_chained: 0,
        decode_chain_allowed: None,
    };
    stats.ctx_full = crate::ran_out_of_context(asked, max_new, &stats);
    Ok((stats, timing))
}
