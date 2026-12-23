//! Where a turn starts in the slot it runs in: the prefix of `SeamKv::cached` it reuses, the
//! recurrent state's extend / resume / zero rules, and the SWA ring's rewind guard. Pure: the
//! caller does what the answer asks for.
use crate::seam::common_prefix_len;

/// The geometry of a slot's sliding-window KV rings, as far as a rewind is concerned.
pub(super) struct SwaRing {
    /// The slot's context.
    pub(super) max_ctx: usize,
    /// `Config::swa_window`.
    pub(super) window: usize,
    /// The row capacity of every window layer (`crate::seam::kv_rows_at`); empty for a slot
    /// whose caches are not rings.
    pub(super) rows: Vec<usize>,
}

impl SwaRing {
    // SWA ring rewind guard: a ring layer RETAINS only its last `rows_l` positions — rows for
    // positions older than `high_water - rows_l` were recycled by newer writes. Re-prefilling from
    // `start` attends positions `[start - window, start)` on window layers, so a rewind deeper than
    // the ring's retained tail would read recycled rows. The high-water mark is `written_end`, not
    // `cached.len()`: an aborted prefill, a chained decode that stopped early, or an earlier longer
    // turn wrote positions `cached` no longer records.
    pub(super) fn keeps(&self, start: usize, high_water: usize) -> bool {
        start == 0
            || self
                .rows
                .iter()
                .filter(|&&rows_l| rows_l < self.max_ctx) // a never-wrapping layer can't lose positions
                .all(|&rows_l| {
                    start.saturating_sub(self.window) >= high_water.saturating_sub(rows_l)
                })
    }
}

/// What a turn knows about its slot when it picks where to start.
pub(super) struct Turn<'a> {
    /// The tokens whose KV rows the slot records (`SeamKv::cached`).
    pub(super) cached: &'a [u32],
    pub(super) prompt: &'a [u32],
    /// A canvas-denoise call, which is not part of the token stream.
    pub(super) denoise: bool,
    /// `Config::has_unrewindable_state`.
    pub(super) unrewindable: bool,
    /// One past the highest position the slot ever wrote (`SeamKv::written_end`).
    pub(super) written_end: usize,
    /// The tokens the recurrent-state snapshot had consumed, where a valid one exists.
    pub(super) snapshot: Option<usize>,
    pub(super) ring: &'a SwaRing,
}

/// What [`session_start`] asks the caller to do, before the ring check of the position it gives.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Start {
    /// Keep the slot as it is and prefill from this position.
    Reuse(usize),
    /// Restore the recurrent-state snapshot, then prefill from the position it was taken at.
    Resume(usize),
    /// Zero the recurrent state and prefill from 0.
    Reset,
}

// Prefix reuse: KV rows 0..start are already materialized for `cached`'s shared prefix —
// prefill only the suffix. Always leave ≥1 prompt token to process so the first generated
// token samples from fresh logits.
//
// A recurrent layer's state (qwen35's gated DeltaNet, LFM's short convolution) is an
// APPEND-ONLY summary, not a per-position cache — it can't rewind to an arbitrary shared prefix
// the way a real KV cache can, and neither can a DeepSeek V4 compressor's ring and block cache
// (`Config::has_unrewindable_state` has why). So a turn reuses it ONLY when `prompt` exactly
// EXTENDS `cached` (mirrors the old seam's `SeamState` rule); anything else (divergent prompt,
// identical resend, first-ever call) zero-resets that state and re-prefills from scratch.
// Dense/attention models keep the generic longest-common-prefix diff.
pub(super) fn session_start(turn: Turn<'_>) -> Start {
    let Turn {
        cached,
        prompt,
        denoise,
        unrewindable,
        written_end,
        snapshot,
        ring,
    } = turn;
    if denoise {
        // No-op: a denoise call never touches `cached` (it isn't part of the prompt/generation
        // token stream) — the runner's `cached.truncate(start)` is then a
        // truncate-to-current-length.
        Start::Reuse(cached.len())
    } else if unrewindable {
        let pfx = common_prefix_len(cached, prompt);
        // An EMPTY `cached` never reuses: the buffers can still hold a warmup generation's or a
        // pre-`SeamKv::reset` conversation's state, which `cached` no longer describes. Nor does
        // a state that has consumed more tokens than `cached` records (`written_end`): a chained
        // decode that stopped early ran its remaining steps on the device anyway.
        // Whenever plain reuse is out — a state that ran past `cached`, an identical resend, or a
        // prompt that diverges after the snapshot point — the snapshot the decode loop took at a
        // prefill boundary, `resume` tokens in, still applies if the new prompt starts with those
        // tokens: restore it and prefill from there. It describes `cached[..resume]` for as long
        // as it stays valid, since every turn that keeps it either extends `cached` or resumes
        // from it, and a zeroed state invalidates it.
        // The ring check runs here, against the high-water mark the runner's restore resets: once
        // restored, `written_end` no longer says how far past the snapshot the ring was written.
        let resume = snapshot
            .filter(|&p| p > 0 && p <= pfx && p < prompt.len())
            .filter(|&p| ring.keeps(p, written_end));
        if !cached.is_empty()
            && pfx == cached.len()
            && pfx < prompt.len()
            && written_end == cached.len()
        {
            Start::Reuse(pfx)
        } else if let Some(p) = resume {
            Start::Resume(p)
        } else {
            Start::Reset
        }
    } else {
        // `saturating_sub(1)` guards the empty-prompt underflow defensively; the runner's early
        // guard already rejects an empty non-denoise prompt, so for any real call this is the
        // plain `prompt.len() - 1` (leave ≥1 prompt token to sample the first logits from).
        Start::Reuse(common_prefix_len(cached, prompt).min(prompt.len().saturating_sub(1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot whose caches are not rings.
    fn flat() -> SwaRing {
        SwaRing {
            max_ctx: 1000,
            window: 100,
            rows: Vec::new(),
        }
    }

    fn turn<'a>(cached: &'a [u32], prompt: &'a [u32], ring: &'a SwaRing) -> Turn<'a> {
        Turn {
            cached,
            prompt,
            denoise: false,
            unrewindable: false,
            written_end: cached.len(),
            snapshot: None,
            ring,
        }
    }

    fn recurrent<'a>(cached: &'a [u32], prompt: &'a [u32], ring: &'a SwaRing) -> Turn<'a> {
        Turn {
            unrewindable: true,
            ..turn(cached, prompt, ring)
        }
    }

    #[test]
    fn a_denoise_call_keeps_every_cached_row() {
        let ring = flat();
        let t = Turn {
            denoise: true,
            unrewindable: true,
            ..turn(&[1, 2, 3], &[], &ring)
        };
        assert_eq!(session_start(t), Start::Reuse(3));
    }

    #[test]
    fn a_kv_model_reuses_the_common_prefix_short_of_the_last_prompt_token() {
        let ring = flat();
        let start = |cached: &[u32], prompt: &[u32]| session_start(turn(cached, prompt, &ring));
        assert_eq!(start(&[1, 2, 3], &[1, 2, 9]), Start::Reuse(2));
        assert_eq!(start(&[1, 2, 3], &[1, 2, 3]), Start::Reuse(2));
        assert_eq!(start(&[1, 2], &[1, 2, 3, 4]), Start::Reuse(2));
        assert_eq!(start(&[], &[1, 2]), Start::Reuse(0));
    }

    #[test]
    fn a_recurrent_state_is_reused_only_by_a_prompt_that_extends_it() {
        let ring = flat();
        let start =
            |cached: &[u32], prompt: &[u32]| session_start(recurrent(cached, prompt, &ring));
        assert_eq!(start(&[1, 2], &[1, 2, 3]), Start::Reuse(2));
        assert_eq!(start(&[1, 2], &[1, 2]), Start::Reset);
        assert_eq!(start(&[1, 2], &[1, 9, 3]), Start::Reset);
        assert_eq!(start(&[], &[1, 2]), Start::Reset);
    }

    #[test]
    fn a_recurrent_state_that_ran_past_the_cached_tokens_is_not_reused() {
        let ring = flat();
        let t = Turn {
            written_end: 3,
            ..recurrent(&[1, 2], &[1, 2, 3], &ring)
        };
        assert_eq!(session_start(t), Start::Reset);
    }

    #[test]
    fn the_snapshot_serves_a_prompt_that_starts_with_the_tokens_it_consumed() {
        let ring = flat();
        let with = |snapshot: usize, cached: &[u32], prompt: &[u32]| {
            session_start(Turn {
                snapshot: Some(snapshot),
                ..recurrent(cached, prompt, &ring)
            })
        };
        // An identical resend, and a prompt that diverges after the snapshot.
        assert_eq!(with(2, &[1, 2, 3], &[1, 2, 3]), Start::Resume(2));
        assert_eq!(with(2, &[1, 2, 3], &[1, 2, 9]), Start::Resume(2));
        // Diverging before it, holding nothing, or covering the whole prompt, it does not.
        assert_eq!(with(2, &[1, 2, 3], &[1, 9, 3]), Start::Reset);
        assert_eq!(with(0, &[1, 2, 3], &[1, 2, 3]), Start::Reset);
        assert_eq!(with(3, &[1, 2, 3], &[1, 2, 3]), Start::Reset);
        // A plain extension wins over the snapshot.
        assert_eq!(with(1, &[1, 2], &[1, 2, 3]), Start::Reuse(2));
    }

    #[test]
    fn the_snapshot_is_refused_where_the_ring_has_recycled_its_window() {
        let ring = SwaRing {
            rows: vec![200],
            ..flat()
        };
        let tokens: Vec<u32> = (0..300).collect();
        let at = |written_end: usize| {
            session_start(Turn {
                snapshot: Some(150),
                written_end,
                ..recurrent(&tokens[..160], &tokens, &ring)
            })
        };
        // Position 150 attends from 50; a ring of 200 rows still holds it up to a high-water
        // mark of 250.
        assert_eq!(at(250), Start::Resume(150));
        assert_eq!(at(251), Start::Reset);
    }

    #[test]
    fn a_ring_keeps_a_rewind_only_while_its_shortest_ring_holds_the_window() {
        let ring = SwaRing {
            rows: vec![400, 200],
            ..flat()
        };
        assert!(ring.keeps(400, 500));
        assert!(!ring.keeps(399, 500));
        assert!(ring.keeps(0, 500));
        assert!(flat().keeps(1, 900));
        // A layer with a row for every position never wraps.
        let whole = SwaRing {
            rows: vec![1000],
            ..flat()
        };
        assert!(whole.keeps(1, 900));
    }
}
