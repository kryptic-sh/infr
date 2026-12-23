//! The MTP self-speculative generation loop: verify, accept, commit.

use super::*;

// ─── The MTP self-speculative generation loop + run/serve wiring (issue #33) ───────────────────

/// llama.cpp's oracle run used `--spec-draft-n-max 6` (`docs/models/mtp.md`) — the max candidates drafted
/// per cycle before a batched verify.
pub const DEFAULT_N_MAX: usize = 6;

/// One TARGET-trunk verify forward over `tokens`, returning (per-row greedy argmax ids `[m]`,
/// all-row hidden states `[m*n_embd]`) — the hidden rows are the extra tap the MTP head
/// consumes. Backend-generic: the trunk graph is `generate_dense_backend` (which already takes
/// `be` + a bind closure), so this drives Vulkan, Metal, or CPU by the caller's binder.
///
/// GPU-resident accept (issue #31): the runner's VERIFY branch appends a per-row `Op::Argmax`
/// when the backend supports it (`Capabilities::argmax_rows`; A/B escape via INFR_NO_GPU_ARGMAX
/// or INFR_NO_GPU_MTP_ACCEPT) so only m×4 id bytes cross the bus, not the m×vocab f32 logits.
/// When the device path is off (Metal, env A/B), the runner fills `logits` instead (ids left
/// empty) and THIS function does the exact host argmax per row — either way the caller sees the
/// same `[m]` id vector, bit-identical (both paths argmax the same f32 logits with strict-`>`
/// lowest-index tie-break).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn run_verify(
    be: &dyn Backend,
    bind: &BindWeightFn,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut logits = Vec::new();
    let mut ids = Vec::new();
    let mut h = Vec::new();
    crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        0,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            verify: Some(&mut logits),
            verify_ids: Some(&mut ids),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    if ids.is_empty() {
        // Host fallback: the runner downloaded the m×vocab logits instead (see this fn's doc).
        let m = h.len() / cfg.n_embd;
        anyhow::ensure!(
            logits.len() == m * cfg.vocab,
            "run_verify: host-logits fallback expected {}*{} logits, got {}",
            m,
            cfg.vocab,
            logits.len()
        );
        ids = (0..m)
            .map(|j| argmax_row(&logits[j * cfg.vocab..(j + 1) * cfg.vocab]))
            .collect();
    }
    Ok((ids, h))
}

/// Full-distribution VERIFY forward — the temperature-aware MTP accept rule's twin of
/// [`run_verify`]. Identical batched trunk forward, except it passes `verify_ids: None` to
/// `generate_dense_backend`, which disables the GPU-resident argmax-only accept path (see that
/// param's doc) so the runner ALWAYS downloads the full `[m, vocab]` logits instead of `m` argmax
/// ids. `run_verify`'s fused id-only GPU accept can't support
/// `crate::seam::model::spec_accept_stochastic`'s importance-ratio test (it needs each row's full
/// truncated distribution, not just the argmax id), so temp>0 pays the full `m*vocab*4`-byte
/// download every verify cycle instead of `m*4` bytes — the perf tradeoff noted on
/// [`generate_mtp_spec_core`]'s doc. Returns `(logits [m*vocab], h [m*n_embd])`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn run_verify_full(
    be: &dyn Backend,
    bind: &BindWeightFn,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut logits = Vec::new();
    let mut h = Vec::new();
    crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        0,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            verify: Some(&mut logits),
            // `verify_ids: None` forces the full-logits download path (see this fn's doc)
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    Ok((logits, h))
}

/// Re-primes the trunk's KV/DeltaNet state over `tokens`' un-cached suffix WITHOUT paying
/// [`run_verify`]/[`run_verify_full`]'s full-batch lm_head cost — the reprime call site
/// (`mtp_reprime`'s doc on [`generate_mtp_spec_core`]) only ever consumes the LAST row's id (or
/// full distribution) and `h`, never the other `mr-1` rows [`run_verify`] computes the vocab-wide
/// `Op::Linear` over. This drives the ORDINARY (non-VERIFY) per-token decode path instead —
/// `generate_dense_backend`'s `logits_rows == 1` lm_head tail already extracts just the frontier
/// row via a `Copy` before the `Linear` (`seam/runner/tail.rs`'s `lm_in` selection), so the wasted
/// rows are simply never computed, not computed-then-discarded. `max_new = 1` runs the model's own
/// greedy/stochastic sampling for that one row: greedy reads back `ids[0]` (the same
/// `Op::Argmax`-with-strict-`>`-tie-break every ordinary decode step already uses — bit-identical
/// to [`run_verify`]'s per-row argmax by construction, since it is the SAME kernel path); passing
/// `logits_out` additionally captures the row's raw logits (needed for the stochastic accept
/// rule's truncated distribution) without disturbing the sample. Using the exact path plain
/// (non-MTP) decode already runs for this shape is deliberate: it cannot introduce a NEW
/// precision asymmetry between the spec and non-spec streams (unlike, say, routing this row
/// through a small-batch GEMV kernel plain decode never touches — an int8-quantized-activation
/// mrow tier for Q5_K was tried as a *different* MTP verify lever earlier in this same campaign
/// and rejected for exactly that reason: it made MTP's own verify batch numerically diverge from
/// this fn's single-row path, occasionally flipping a greedy token). Returns `(id, logits or
/// empty, h[ne])` — `logits` is only populated when `want_logits` (the stochastic flavor).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn run_prime_last(
    be: &dyn Backend,
    bind: &BindWeightFn,
    g: &Gguf,
    cfg: &crate::Config,
    ec: &crate::EngineConfig,
    token_embd: crate::seam::TokenEmbd<'_>,
    tokens: &[u32],
    state: &mut Option<crate::seam::SeamKv>,
    max_ctx: usize,
    want_logits: bool,
) -> Result<(u32, Vec<f32>, Vec<f32>)> {
    let mut logits = Vec::new();
    let mut h = Vec::new();
    let (ids, _) = crate::seam::generate_dense_backend(
        be,
        bind,
        g,
        cfg,
        ec,
        token_embd,
        None,
        tokens,
        1,
        |_| {},
        state,
        max_ctx,
        crate::seam::ForwardJob {
            logits_out: want_logits.then_some(&mut logits),
            h_out: Some(&mut h),
            ..Default::default()
        },
    )?;
    anyhow::ensure!(
        ids.len() == 1 && h.len() == cfg.n_embd,
        "run_prime_last: expected 1 id and {} h floats, got {} ids, {} h floats",
        cfg.n_embd,
        ids.len(),
        h.len()
    );
    Ok((ids[0], logits, h))
}

/// Cumulative per-phase wall time + accept-rate counters over one [`generate_mtp_spec_vulkan_timed`]
/// run (issue #33, phase 4 — `infr bench`/`infr compare`'s perf-bottleneck visibility pass: this is
/// the struct return `docs/models/mtp.md`'s `INFR_PROF_STAGES` per-cycle `eprintln!`s are refactored to feed,
/// instead of the caller scraping stderr). `draft_secs`/`verify_secs`/`catchup_secs` sum every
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
    pub fn add(&mut self, other: &MtpTiming) {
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
/// AUDIT #4: guards the `usize` subtraction. The `debug_assert_eq!(m, cand.len())` on the LEADING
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
/// AUDIT #5: bundling `h` with its prediction into one `Option<Leading>` enforces the present-or-absent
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

/// Greedy argmax over one `[vocab]` logits row (unlike [`top1_softmax`], no probability needed —
/// `spec_accept`/the verify-round check only reads the winning id).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn argmax_row(row: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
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
}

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
    mtp_ckpt: bool,
) -> Result<(f64, Option<Primed>)> {
    let SpecCx {
        be,
        cfg,
        sampler,
        stochastic,
        ne,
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
    if mtp_ckpt {
        if let Some(st) = trunk_state.as_mut() {
            st.mtp_snapshot_delta(be, cfg)?;
        }
    }

    let pending_h = h_rows0[(p - 1) * ne..].to_vec();
    // Cycle 1's virtual leading row (see `generate_mtp_spec_core`'s doc + `Leading`'s doc) —
    // `None` from cycle 2 on, once consumed. Greedy carries the row's ARGMAX ID (the GPU-resident
    // verify accept, issue #31, hands back just the ids); the stochastic path carries the row's
    // full truncated distribution instead, built from the prime verify's full logits row.
    // AUDIT #5: one `Option<Leading>` keeps `h` and the prediction present-or-absent in lock-step.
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
        // round-trips with ONE compile+execute+download. `INFR_NO_MTP_DRAFT_CHAIN=1` A/B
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
    // DeltaNet rollback bookkeeping (see `mtp_ckpt`'s doc). A fully-accepted cycle leaves the
    // trunk's recurrent state on a clean committed prefix (`cached == committed ++ cand`, every
    // drafted row committed) — snapshot it as the new rollback point. A partial/zero-accept
    // cycle left the state polluted by the rejected drafts — restore the last clean snapshot so
    // the NEXT verify's prefix-diff re-prefills only the short accepted suffix from there rather
    // than triggering qwen35's full state reset. `h_rows`/`varg` were already read by then, so the
    // rollback only affects the trunk state the next cycle consumes.
    if let Some(st) = trunk_state {
        if all_accepted {
            st.mtp_snapshot_delta(be, cfg)?;
            // The state covers `feed` = committed ++ cand (next_tok never went through
            // the trunk this cycle) — that's the snapshot's committed length.
            *boundary = feed_len;
        } else {
            st.mtp_restore_delta(be)?;
            // A clean boundary may need re-establishing at the END of this cycle (after
            // the accepted tokens + next_tok are committed) — see `mtp_reprime`'s doc.
            return Ok(true);
        }
    }
    Ok(false)
}

/// The ids streamed so far and how much of their text went out.
#[derive(Default)]
struct Streamed {
    acc: Vec<u32>,
    printed: crate::StreamOffsets,
}

/// Commit and stream a cycle's accepted drafts, then the target's own token. `true`: the
/// generation is over.
fn commit_cycle(
    cx: &SpecCx<'_>,
    streamed: &mut Streamed,
    out: &mut Vec<u32>,
    committed: &mut Vec<u32>,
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
    let Streamed { acc, printed } = streamed;
    let hit_eos = |t: u32| !ignore_eos && (cfg.eos_ids.contains(&t) || t == cfg.eos);
    let mut stop = false;
    for &c in accepted {
        let eos_hit = hit_eos(c);
        out.push(c);
        committed.push(c);
        if !eos_hit {
            crate::stream_token(model.tokenizer(), acc, printed, c, on_piece);
        }
        if eos_hit || out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
            break;
        }
    }
    if !stop {
        let eos_hit = hit_eos(next_tok);
        out.push(next_tok);
        committed.push(next_tok);
        if !eos_hit {
            crate::stream_token(model.tokenizer(), acc, printed, next_tok, on_piece);
        }
        if eos_hit || out.len() >= max_new || crate::sampling::abort_requested(req) {
            stop = true;
        }
    }
    stop
}

/// Prefill the committed suffix on its own and return the last row's hidden and prediction, the
/// next cycle's leading row.
fn reprime(
    cx: &SpecCx<'_>,
    committed: &[u32],
    trunk_state: &mut Option<crate::seam::SeamKv>,
) -> Result<(Vec<f32>, LeadingPred)> {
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
    let (rid, rlogits, rh) = run_prime_last(
        be,
        bind,
        model.gguf(),
        cfg,
        ec,
        model.embd(),
        committed,
        trunk_state,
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
    Ok((rh, pred))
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
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn generate_mtp_spec_core(
    be: &dyn Backend,
    bind: &BindWeightFn,
    model: &crate::SeamModel,
    head_sess: &mut MtpHeadSession,
    max_ctx: usize,
    prompt: &str,
    max_new: usize,
    req: Option<&crate::sampling::RequestCtx>,
    mut on_piece: impl FnMut(&str),
) -> Result<(crate::GenStats, MtpTiming)> {
    let cfg = model.config();
    let ec = model.engine_cfg();
    let ne = cfg.n_embd;
    let n_max = DEFAULT_N_MAX;
    let time_mtp = ec.prof.stages;
    // qwen35 DeltaNet spec-decode rollback (default ON; A/B escape via INFR_NO_MTP_CKPT): snapshot
    // the trunk's DeltaNet recurrent state at each clean committed boundary so a partial-accept
    // cycle rolls back to it and re-prefills only the short accepted suffix, instead of qwen35's
    // default full re-prefill-from-zero on the divergent feed (its append-only recurrent state
    // can't rewind by cache truncation — see `SeamKv::mtp_snapshot_delta` and the
    // `c.has_unrewindable_state()` branch
    // in `generate_dense_backend`'s `start` computation). Token-identical either way (a pure decode
    // speedup): restoring an exact state snapshot + re-prefilling the same committed tokens yields
    // the same recurrence as prefilling them from zero.
    let mtp_ckpt = ec.spec.mtp_ckpt;
    // Bounded rollback window (INFR_NO_MTP_REPRIME=1 A/B escape): the snapshot above only advances
    // on FULL-accept cycles, so at low accept rates (alpha≈0.5 on repetitive/dummy prompts —
    // full-accept probability ≈ alpha^n_max ≈ 2%) the boundary stalls and each cycle's verify
    // re-prefills a suffix that GROWS by (accepted+1) per cycle: measured verify m climbing 7→36
    // on the 9B at alpha=0.51, which pushes every projection GEMM off the small-m fast kernels
    // (mrow/BM16 gate at m<=8/m<=16) onto larger tiles at 2-4x the per-row cost. The fix
    // (`reprime_pending` below): when the NEXT verify's row count would leave the fast-tile
    // regime, re-prefill the committed suffix as its own pass right after this cycle commits —
    // the identical rows the next verify would have re-run anyway — snapshot the now-clean
    // boundary, and carry the pass's last row as the next cycle's leading row (the existing
    // cycle-1 mechanism). THRESHOLDED, not every-cycle: small-m GEMMs are weight-bandwidth-bound,
    // so splitting one m=13 verify into a m=7 reprime + m=6 verify streams the whole trunk (and
    // the vocab head) TWICE — measured a 4.6% mtp128 LOSS on the 4B when reprimed on every
    // partial cycle vs +22% on the 9B whose window actually blew out. Repriming only when
    // window + n_max + 1 > MTP_REPRIME_MAX_M keeps typical cycles single-stream and caps the
    // verify at the BM16 tile's m<=16 gate (`DENSE_SMALL_TILE_MAX_M16`).
    let mtp_reprime = mtp_ckpt && ec.spec.mtp_reprime;
    const MTP_REPRIME_MAX_M: usize = 16;
    let ignore_eos = ec.sampling.ignore_eos;
    // Sampling config (see this fn's doc): temp<=0 keeps the original bit-identical greedy path;
    // temp>0 (the CLI's chat default, INFR_TEMP=0.6) takes the stochastic accept rule.
    let sampler = crate::sampling::Sampler::from_cfg(&ec.sampling);
    let mut rng = crate::sampling::seed_rng(&ec.sampling);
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
    };
    let mut trunk_state: Option<crate::seam::SeamKv> = None;

    // ── prime: one VERIFY over the whole prompt, then catch the head up over it ──────────────
    let (prime_verify_secs, primed) =
        prime(&cx, head_sess, &prompt_tokens, &mut trunk_state, mtp_ckpt)?;
    let Some(Primed {
        mut pending_h,
        leading,
    }) = primed
    else {
        return Ok((
            crate::GenStats {
                n_prompt: p,
                prompt_secs: prime_verify_secs,
                ..Default::default()
            },
            MtpTiming::default(),
        ));
    };
    let mut leading: Option<Leading> = Some(leading);
    // Committed-token length of the last snapshot — the rollback window `committed.len() -
    // boundary` is what the next verify re-prefills after a partial accept (`mtp_reprime`'s doc).
    let mut boundary = p;

    let mut committed = prompt_tokens.clone();
    let mut id_last = prompt_tokens[p - 1];
    let mut n_past = p;

    let mut streamed = Streamed::default();
    let mut out: Vec<u32> = Vec::new();
    let mut cycle = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    // Phase 4 (issue #33): the SAME per-cycle sections `INFR_PROF_STAGES`'s `eprintln!` below already
    // times, summed across the whole run — this is what `MtpTiming`'s return threads out.
    let mut sum_draft_secs = 0.0f64;
    let mut sum_verify_secs = 0.0f64;
    let mut sum_catchup_secs = 0.0f64;
    let t_decode = std::time::Instant::now();

    'cycles: while out.len() < max_new {
        if crate::sampling::abort_requested(req) {
            break;
        }
        let n_max_round = n_max.min(max_new - out.len());
        if n_max_round == 0 {
            break;
        }
        cycle += 1;

        let t_draft = std::time::Instant::now();
        let drafted = draft_cycle(
            &cx,
            head_sess,
            id_last,
            &pending_h,
            n_past,
            n_max_round,
            &mut rng,
        )?;
        let (cand, _) = &drafted;
        let draft_secs = t_draft.elapsed().as_secs_f64();
        sum_draft_secs += draft_secs;
        if crate::sampling::abort_requested(req) {
            break;
        }

        let mut feed = committed.clone();
        feed.extend_from_slice(cand);
        let t_verify = std::time::Instant::now();
        // vids: greedy flavor's per-row argmax ids. vlogits: stochastic flavor's full [m*vocab]
        // logits (`accept_cycle` builds each row's truncated target distribution from them).
        let (vids, vlogits, h_rows) = verify_feed(&cx, &feed, &mut trunk_state)?;
        let verify_secs = t_verify.elapsed().as_secs_f64();
        sum_verify_secs += verify_secs;
        if crate::sampling::abort_requested(req) {
            break;
        }
        let m = h_rows.len() / ne;

        // Consume the leading row ONCE (AUDIT #5: `Leading` bundles `h` + prediction in lock-step).
        // The accept rule below reads the prediction; the catch-up block reads `h` — split the taken
        // value so each gets its half and the state auto-clears for cycle 2+ (`None` until reprime).
        let (leading_h, leading_pred) = match leading.take() {
            Some(Leading { h, pred }) => (Some(h), Some(pred)),
            None => (None, None),
        };
        let (accepted, next_tok) =
            accept_cycle(&cx, &drafted, leading_pred, &vids, &vlogits, m, &mut rng)?;
        total_drafted += cand.len();
        total_accepted += accepted;

        let restored = mtp_ckpt
            && settle_trunk(
                &cx,
                &mut trunk_state,
                accepted == cand.len(),
                feed.len(),
                &mut boundary,
            )?;

        // The (accepted+1) rows of `h` to catch the head's KV up to — row 0 is the virtual/real
        // leading row, rows 1.. are this cycle's own verify output (see this fn's doc).
        let catchup_h_all: Vec<f32> = if let Some(lh) = leading_h {
            let mut v = lh;
            v.extend_from_slice(&h_rows);
            v
        } else {
            let base = nonleading_base(m, cand.len())?;
            h_rows[base * ne..].to_vec()
        };
        let mut catchup_tokens: Vec<u32> = cand[..accepted].to_vec();
        catchup_tokens.push(next_tok);
        let catchup_h = &catchup_h_all[..(accepted + 1) * ne];

        let t_catchup = std::time::Instant::now();
        // AUDIT #1: catch up at `n_past`, NOT `n_past + 1`. The draft appended its rows at absolute
        // positions `n_past + s` (`draft`/`forward_draft`, matching `speculative.cpp`'s
        // `dp.n_past + i`), so the committed tokens `[cand[..accepted] | next_tok]` occupy positions
        // `n_past .. n_past + accepted` and MUST overwrite the head's KV at exactly those rows —
        // `start_pos = n_past`. `catchup_h[0]` (= the leading row's h, target hidden at position
        // `n_past-1`) pairs with token position `n_past` under the head's `(t_pos, h_{pos-1})`
        // convention (see prime's `catch_up(..., 0)` with `shifted_h[i] = h_{i-1}`). The old `+1`
        // stored every (token, h) pair one row too high (wrong RoPE position + a stale h) and left
        // the draft's own stale row at `n_past` un-rewritten, corrupting the KV the NEXT cycle's
        // attention reads (an acceptance-rate bug; token-identity is VERIFY-guarded either way).
        catch_up(head_sess, &catchup_tokens, catchup_h, n_past)?;
        let catchup_secs = t_catchup.elapsed().as_secs_f64();
        // AUDIT #3: `pending_h` here is `h_{n_past+accepted-1}` — the target hidden that PREDICTED
        // `next_tok`, i.e. one step behind `next_tok`'s OWN hidden `h_{n_past+accepted}` that the
        // convention wants for the next draft's row-0 (position `n_past_new-1`). `next_tok` is
        // deferred through the trunk (it "never went through the trunk this cycle"), so its own
        // hidden is NOT computed here — the row at position `n_past+accepted` was fed the REJECTED
        // draft token, not `next_tok`. This one-step-stale handoff is the best available on the
        // common path; the reprime branch below, which DOES re-decode `next_tok`, corrects it.
        pending_h = catchup_h[accepted * ne..].to_vec();
        sum_catchup_secs += catchup_secs;
        if crate::sampling::abort_requested(req) {
            break 'cycles;
        }

        let (build_secs, exec_secs) = head_sess.take_timing();
        if time_mtp {
            tracing::info!(
                "[mtp cycle {cycle}] drafted={} accepted={accepted} \
                 draft={:.1}ms verify={:.1}ms catchup={:.1}ms build={:.1}ms exec={:.1}ms",
                cand.len(),
                draft_secs * 1e3,
                verify_secs * 1e3,
                catchup_secs * 1e3,
                build_secs * 1e3,
                exec_secs * 1e3,
            );
        }

        let stop = commit_cycle(
            &cx,
            &mut streamed,
            &mut out,
            &mut committed,
            &cand[..accepted],
            next_tok,
            &mut on_piece,
        );
        if stop {
            break 'cycles;
        }

        id_last = next_tok;
        n_past = committed.len();

        // Partial-accept boundary re-prime (`mtp_reprime`'s doc): when the rollback window has
        // grown enough that the NEXT verify would leave the small-m fast-tile regime, prefill the
        // committed suffix now (prefix-diff from the just-restored snapshot — the SAME rows the
        // next verify would otherwise re-run inside its own pass), snapshot the clean state, and
        // hand the last row to the next cycle as its leading row exactly like the prompt prime
        // does for cycle 1. Timed into the catchup bucket: it's committed-boundary maintenance,
        // not verify work. Uses [`run_prime_last`], NOT [`run_verify`]/[`run_verify_full`]: only
        // the LAST row's id/logits/h is ever read below (it becomes the next cycle's [`Leading`] +
        // `pending_h` — AUDIT #3), so a full VERIFY's per-row lm_head here would compute up to
        // `MTP_REPRIME_MAX_M`-1 rows
        // of vocab-wide GEMM that are immediately thrown away — see `run_prime_last`'s doc.
        if restored && mtp_reprime && (committed.len() - boundary) + n_max > MTP_REPRIME_MAX_M {
            let t_reprime = std::time::Instant::now();
            let (rh, pred) = reprime(&cx, &committed, &mut trunk_state)?;
            // AUDIT #3: the reprime pass re-decoded `next_tok` (committed's last row), so `rh` is
            // `next_tok`'s OWN hidden `h_{n_past_new-1}` — exactly the row-0 `h` the next draft wants
            // (position `n_past_new`, convention `(t_pos, h_{pos-1})`). Refresh `pending_h` with it,
            // replacing the one-step-stale predicting-hidden the common-path handoff left above. (On
            // the non-reprime path `next_tok`'s own hidden isn't computed until the next verify, so
            // the stale handoff stands there — see the `pending_h` comment after `catch_up`.)
            pending_h = rh.clone();
            leading = Some(Leading { h: rh, pred });
            if let Some(st) = trunk_state.as_mut() {
                st.mtp_snapshot_delta(be, cfg)?;
            }
            boundary = committed.len();
            sum_catchup_secs += t_reprime.elapsed().as_secs_f64();
        }
    }

    crate::finish_stream(
        model.tokenizer(),
        &streamed.acc,
        &mut streamed.printed,
        crate::tail_flush(req),
        &mut on_piece,
    );

    let timing = MtpTiming {
        draft_secs: sum_draft_secs,
        verify_secs: sum_verify_secs,
        catchup_secs: sum_catchup_secs,
        total_drafted,
        total_accepted,
    };
    if time_mtp {
        let (dp, vp, cp) = timing.phase_shares();
        tracing::info!(
            "[mtp summary] {cycle} cycles, {total_accepted}/{total_drafted} accepted (alpha={:.3}), {} tokens generated, phase share: draft {dp:.0}% verify {vp:.0}% catchup {cp:.0}%",
            timing.alpha(),
            out.len()
        );
    }

    Ok((
        crate::GenStats {
            n_prompt: p,
            prompt_secs: prime_verify_secs,
            n_gen: out.len(),
            decode_secs: t_decode.elapsed().as_secs_f64(),
            n_cached: 0,
            ctx_full: false,
            natural_stop: false,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
        timing,
    ))
}
