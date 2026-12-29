//! The draft primitives: catch the head up, then draft greedily or stochastically.

use super::*;

/// llama.cpp's default `--spec-draft-p-min` (`common/common.h`'s
/// `common_params_speculative_draft::p_min = 0.0f`) — i.e. `n_max` alone bounds a draft run unless
/// the caller raises it. Matches `docs/models/mtp.md`'s captured oracle run (no `--spec-draft-p-min` flag
/// was passed for the 2.0x number).
pub const DEFAULT_P_MIN: f32 = 0.0;

/// The MTP catch-up hook (`docs/models/mtp.md`'s `process()`, `speculative.cpp`'s
/// `draft_mtp::process` single-head
/// branch): re-syncs the head's own KV to the target's committed rows after EVERY target
/// prefill/decode ubatch. `tokens[i]` pairs with `h_rows[i]` — the CALLER does the "shift `h` right
/// by one + splice in the previous call's `pending_h`" (`draft_mtp::process`'s `h_tgt`
/// memcpy + `set_h`), so this primitive stays a plain "forward these `R` `(token, h)` pairs at
/// `start_pos`, discard the logits" call with no special-casing of the first row. The head's own KV
/// rows `start_pos..start_pos+tokens.len()` are (over)written — see `forward`'s doc on the
/// overwrite semantics a re-draft relies on. Runs the KV-only forward (`want_logits == false`):
/// only the `WriteKv` ops matter here, so the lm_head `[rows*vocab]` GEMM + its readback
/// are omitted — catch_up discarded that logits row every call.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn catch_up(
    sess: &mut MtpHeadSession,
    tokens: &[u32],
    h_rows: &[f32],
    start_pos: usize,
) -> Result<()> {
    sess.forward(tokens, h_rows, start_pos, false)?;
    Ok(())
}

/// The MTP draft loop (`docs/models/mtp.md`'s `draft()`, `speculative.cpp`'s `draft_mtp::draft`
/// single-head, non-
/// chained, non-mem-shared branch): self-chaining greedy decode over the head's OWN KV, ONE row per
/// step. Starts at `(id_last, pending_h)` at absolute position `n_past` (the reference's
/// `dp.n_past`/`dp.id_last` — the first UNCOMMITTED position and the last committed token); each
/// accepted step re-feeds `(sampled_id, h_mtp)` — the head's OWN hidden output, NOT the target's —
/// at the next position (`draft_mtp::draft`'s `h_row = llama_get_embeddings_nextn_ith(ctx_dft,
/// ...)`), so the head's KV grows by exactly the rows drafted. Stops at the first row whose top-1
/// probability is `< p_min` (`draft_mtp::draft`'s `p_min` check) or once `n_max` tokens are drafted
/// (`draft_mtp::draft`'s `n_max` bound) — plain greedy argmax either way (temp=0 throughout
/// `docs/models/mtp.md`'s
/// validated oracle run; the reference's draft sampler is `top_k=10` but only ever reads
/// `data[0]`). Returns `(token, top1_prob)` pairs so a caller can inspect confidence without a
/// second pass; re-drafting from the same `n_past` OVERWRITES the head's KV at those positions
/// (`forward`'s doc) — the caller doesn't need to reset anything first.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn draft(
    sess: &mut MtpHeadSession,
    id_last: u32,
    pending_h: &[f32],
    n_past: usize,
    p_min: f32,
    n_max: usize,
) -> Result<Vec<(u32, f32)>> {
    let mut result = Vec::with_capacity(n_max);
    let mut tok = id_last;
    let mut h = pending_h.to_vec();
    for pos in n_past..n_past + n_max {
        // Issue #33 follow-up (de35727's deferred DRAFT-side twin): `forward_draft` builds the
        // fused `Op::ArgmaxProb` graph when the backend supports it (8-byte readback instead of
        // the whole `[vocab]` logits row + a host argmax/softmax scan), falling back to `forward`
        // + `top1_softmax` otherwise — same `(id, p)` either way, see that method's doc.
        let (id, p, h_mtp) = sess.forward_draft(tok, &h, pos)?;
        if p < p_min {
            break;
        }
        result.push((id, p));
        tok = id;
        h = h_mtp; // self-chain: the head's OWN h_mtp feeds the next draft step
    }
    Ok(result)
}

/// A truncated (top-k/top-p, temperature-scaled) distribution: `(vocab id, normalized prob)` pairs
/// summing to 1 — [`sampling::truncated_dist`](crate::sampling::truncated_dist)'s return shape,
/// named here purely to keep clippy's `type_complexity` lint quiet on [`draft_stochastic`]'s
/// signature.
type TruncDist = Vec<(u32, f32)>;

/// Temperature-aware draft loop — [`draft()`]'s stochastic sibling, used when `INFR_TEMP > 0` (see
/// `crate::seam::model::spec_accept_stochastic`'s doc for why greedy-only MTP degenerates on
/// thinking models). Self-chaining SAMPLE (not argmax) decode over the head's own KV, one row per
/// step: each step calls [`MtpHeadSession::forward`] (the full-logits path — NOT
/// [`MtpHeadSession::forward_draft`]'s fused GPU `Op::ArgmaxProb`, which only surfaces a top-1
/// id+prob and can't support the accept rule's full-distribution ratio/residual test), truncates
/// the head's logits with `sampling::truncated_dist` at the SAME `sampler` config the caller's
/// target verify uses, and draws the drafted id from that truncated distribution via the shared
/// `rng` stream. Returns `(id, q_i)` pairs — the drafted id AND its full truncated proposal
/// distribution `q_i`, since the caller's accept rule needs `q_i(x)` for arbitrary `x` (the
/// residual-resample case), not just the drafted token's own probability.
#[expect(
    clippy::too_many_arguments,
    reason = "head session, draft start state, sampler, penalties, and RNG stream"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn draft_stochastic(
    sess: &mut MtpHeadSession,
    id_last: u32,
    pending_h: &[f32],
    n_past: usize,
    n_max: usize,
    sampler: crate::sampling::Sampler,
    penalties: Option<&crate::sampling::Penalties>,
    rng: &mut u64,
) -> Result<Vec<(u32, TruncDist)>> {
    let mut result = Vec::with_capacity(n_max);
    let mut tok = id_last;
    let mut h = pending_h.to_vec();
    let mut draft_pen = penalties.cloned();
    for pos in n_past..n_past + n_max {
        let (mut logits, h_mtp) = sess.forward(&[tok], &h, pos, true)?;
        if let Some(p) = draft_pen.as_ref() {
            p.apply(&mut logits);
        }
        let dist = crate::sampling::truncated_dist(&logits, sampler);
        let id = crate::sampling::sample_from_dist(&dist, rng);
        if let Some(p) = draft_pen.as_mut() {
            p.observe(id);
        }
        result.push((id, dist));
        tok = id;
        h = h_mtp; // self-chain: the head's OWN h_mtp feeds the next draft step
    }
    Ok(result)
}

/// Greedy top-1 token id + its softmax probability over one `[vocab]` logits row
/// (`speculative.cpp`'s `common_sampler_sample`/`cur_p->data[0]`): since only the winning
/// candidate's OWN probability mass is needed (not the runner-up ids a real top-k sampler would
/// keep), argmax + `1/Σexp(logit - max)` is exactly `softmax(logits)[argmax]` without materializing
/// the full distribution.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn top1_softmax(logits: &[f32]) -> (u32, f32) {
    let (mut amax, mut m) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > m {
            m = v;
            amax = i;
        }
    }
    let mut e = logits.to_vec();
    infr_core::math::exp_sub_slice(&mut e, m);
    let z: f32 = e.iter().sum();
    (amax as u32, 1.0 / z)
}
