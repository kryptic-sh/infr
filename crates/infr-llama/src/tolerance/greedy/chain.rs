//! Whether a production generation chained its decode steps as its length and backend imply.
use crate::seam::GreedyTail;

/// The most steps the runner puts in one chained submit, whatever `spec.decode_chain` asks.
const CHAIN_MAX_STEPS: usize = 64;

/// How many of a generation's first `kept` tokens come from chained submits when it is asked for
/// `asked` at a chain of `chain` steps: the runner chains every submit of two steps or more and
/// takes a lone last step on its own.
fn chained_of(asked: usize, chain: usize, kept: usize) -> usize {
    let mut left = asked;
    while left > 0 {
        let n = chain.min(CHAIN_MAX_STEPS).min(left);
        if n < 2 {
            break;
        }
        left -= n;
    }
    kept.min(asked - left)
}

/// A chain bound as a report shows it: `usize::MAX` is a backend that bounds nothing.
pub(super) fn chain_bound(n: usize) -> String {
    if n == usize::MAX {
        "an unbounded chain".to_string()
    } else {
        format!("a chain of {n}")
    }
}

/// What a production generation's chained count says of its path.
#[derive(Debug, PartialEq)]
pub(super) enum ChainVerdict {
    /// The generation chained exactly as its length, the chain and its backend's bound imply.
    Ok,
    /// The generation's backend allowed no chain, so none was compared; described.
    NotExercised(String),
    /// What does not hold, described.
    Fail(Vec<String>),
}

/// Judge `t`, a production generation asked for `asked` tokens at `spec.decode_chain = chain`
/// whose first `kept` the per-token path also generates, by how many it took from chained
/// submits, for a model that chains when `model_chains`
/// ([`Case::chains`](crate::tolerance::gate::Case::chains)). Whether the run could chain is
/// [`GreedyTail::chain_allowed`], the bound the run's own backend set, not a fresh backend's: a
/// backend tightens it as it measures its forwards.
pub(super) fn chain_verdict(
    t: &GreedyTail,
    model_chains: bool,
    asked: usize,
    chain: usize,
    kept: usize,
) -> ChainVerdict {
    let (chained, sampled) = (t.chained, t.ids.len());
    if !model_chains {
        return if chained == 0 {
            ChainVerdict::Ok
        } else {
            ChainVerdict::Fail(vec![format!(
                "the production generation took {chained} of its {sampled} tokens from \
                 chained submits, where the case's model is marked as one that does not chain"
            )])
        };
    }
    let Some(allowed) = t.chain_allowed else {
        return ChainVerdict::Fail(vec![format!(
            "the production generation never reached a chained submit at spec.decode_chain = \
             {chain}, though the case's model chains"
        )]);
    };
    if allowed < 2 {
        let before = if chained == 0 {
            String::new()
        } else {
            format!(
                "; {chained} of its {sampled} tokens came from chained submits before the bound \
                 tightened"
            )
        };
        return ChainVerdict::NotExercised(format!(
            "the run's backend allowed {} (the submit splitter's cap is {} after measuring), \
             so its production greedy decode is one replay per token and no chained run is \
             compared{before}",
            chain_bound(allowed),
            t.submit_cap
        ));
    }
    let mut failures = Vec::new();
    let step = chain.min(allowed);
    // A declined chain's step runs alone, which would pass for the single step after the last
    // chain in the count below. `greedy_tail_vulkan` returns a run on caches whose pace is known.
    if t.chain_declined > 0 {
        failures.push(format!(
            "the backend declined {} chains of the production generation: at the pace of its KV \
             cache no two steps fitted one submit (a step over 250 ms, one slowed by other work, or \
             a cache too deep for its last timed step to speak for: PACE_REACH and PACE_MIN_DEPTH in \
             infr-vulkan's pacing.rs)",
            t.chain_declined
        ));
    }
    let implied = chained_of(asked, step, kept);
    if chained != implied {
        failures.push(format!(
            "the production generation took {chained} of its {sampled} tokens from chained \
             submits, where a chain of {step} over {asked} steps implies {implied} of {kept} \
             (spec.decode_chain = {chain}; the run's backend allowed {}; chains of uneven length, \
             cut as the pace of the KV cache moved, miss this count too)",
            chain_bound(allowed)
        ));
    }
    if kept == asked && (implied == 0 || implied == kept) {
        failures.push(format!(
            "a chain of {step} over {asked} steps leaves {implied} chained and {} single steps, so \
             the hand-off from a chain to one replay is not exercised",
            kept - implied
        ));
    }
    if failures.is_empty() {
        ChainVerdict::Ok
    } else {
        ChainVerdict::Fail(failures)
    }
}

/// What does not hold of a generation run with the chain off, which took `chained` tokens from
/// chained submits and whose runner reported the bound `allowed` where it clamped a chain: it
/// must never have reached one.
pub(super) fn chain_off_failures(chained: usize, allowed: Option<usize>) -> Vec<String> {
    let mut failures = Vec::new();
    if chained != 0 {
        failures.push(format!(
            "with the chain off, {chained} tokens still came from chained submits"
        ));
    }
    if let Some(a) = allowed {
        failures.push(format!(
            "with the chain off, the runner still reached a chained submit (its backend allowed \
             {})",
            chain_bound(a)
        ));
    }
    failures
}

/// Judge the `ignore_eos` retry of a generation that resumed from the prefill boundary: the
/// chained arm (`run_chain.is_none()`) is held to [`chain_verdict`] (respecting `!model_chains`
/// and `chain_allowed < 2`), and the chain-off arm (`run_chain.is_some()`) must reach no chain.
pub(super) fn boundary_resume_chain_verdict(
    full: &GreedyTail,
    run_chain: Option<usize>,
    model_chains: bool,
    asked: usize,
    chain: usize,
) -> ChainVerdict {
    if run_chain.is_none() {
        chain_verdict(full, model_chains, asked, chain, asked)
    } else {
        let fs = chain_off_failures(full.chained, full.chain_allowed);
        if fs.is_empty() {
            ChainVerdict::Ok
        } else {
            ChainVerdict::Fail(fs)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ChainVerdict, GreedyTail, boundary_resume_chain_verdict, chain_off_failures, chain_verdict,
    };
    use crate::tolerance::greedy::GREEDY_STEPS;

    /// The shipped chain the verdicts below are judged at.
    const CHAIN: usize = 8;

    /// A generation of `n` tokens, `chained` of them from chained submits, whose backend reported
    /// the bound `allowed` at the clamp and the submit splitter cap `cap`.
    fn tail(n: usize, chained: usize, allowed: Option<usize>, cap: usize) -> GreedyTail {
        GreedyTail {
            ids: vec![0; n],
            chained,
            chain_declined: 0,
            chain_allowed: allowed,
            submit_cap: cap,
            recordings: 1,
            decode_refusal: None,
            paged_layers: 0,
            natural_stop: false,
            row: Vec::new(),
            resumed_at_boundary: false,
            precision: Default::default(),
        }
    }

    /// `chain_verdict` for a model that chains, over a full-length generation of
    /// [`GREEDY_STEPS`] tokens at [`CHAIN`].
    fn full(allowed: Option<usize>, cap: usize, chained: usize) -> ChainVerdict {
        let t = tail(GREEDY_STEPS, chained, allowed, cap);
        chain_verdict(&t, true, GREEDY_STEPS, CHAIN, GREEDY_STEPS)
    }

    fn failures(v: ChainVerdict) -> Vec<String> {
        match v {
            ChainVerdict::Fail(fs) => fs,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    fn not_exercised(v: ChainVerdict) -> String {
        match v {
            ChainVerdict::NotExercised(why) => why,
            other => panic!("expected not exercised, got {other:?}"),
        }
    }

    #[test]
    fn an_unbounded_backend_must_chain_what_the_length_implies() {
        assert_eq!(full(Some(usize::MAX), 0, 32), ChainVerdict::Ok);
        let fs = failures(full(Some(usize::MAX), 0, 0));
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert!(
            fs[0].contains("took 0 of its 33 tokens") && fs[0].contains("implies 32 of 33"),
            "{fs:?}"
        );
    }

    #[test]
    fn a_bounded_chain_of_two_or_more_is_still_held_to_its_count() {
        // A chain of 4 over 33 steps chains 32 and leaves the last step on its own.
        assert_eq!(full(Some(4), 0, 32), ChainVerdict::Ok);
        let fs = failures(full(Some(2), 0, 0));
        assert!(fs[0].contains("implies 32 of 33"), "{fs:?}");
    }

    #[test]
    fn a_backend_that_allows_no_chain_is_named_not_passed() {
        let why = not_exercised(full(Some(1), 20, 0));
        assert!(
            why.contains("allowed a chain of 1") && why.contains("cap is 20"),
            "{why}"
        );
        // Chained submits from before the bound tightened are reported, not judged.
        let why = not_exercised(full(Some(1), 20, 8));
        assert!(
            why.contains("8 of its 33 tokens came from chained"),
            "{why}"
        );
    }

    #[test]
    fn a_chaining_model_that_never_reached_the_chain_fails() {
        let fs = failures(full(None, 0, 0));
        assert!(fs[0].contains("never reached a chained submit"), "{fs:?}");
    }

    #[test]
    fn a_model_marked_as_not_chaining_must_chain_nothing() {
        let v = |chained| {
            let t = tail(GREEDY_STEPS, chained, None, 0);
            chain_verdict(&t, false, GREEDY_STEPS, CHAIN, GREEDY_STEPS)
        };
        assert_eq!(v(0), ChainVerdict::Ok);
        assert!(failures(v(3))[0].contains("does not chain"));
    }

    #[test]
    fn a_length_that_leaves_no_hand_off_fails() {
        let t = tail(32, 32, Some(usize::MAX), 0);
        let fs = failures(chain_verdict(&t, true, 32, CHAIN, 32));
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert!(fs[0].contains("hand-off"), "{fs:?}");
    }

    #[test]
    fn a_generation_that_stops_itself_is_held_to_the_tokens_it_kept() {
        let t = tail(9, 9, Some(usize::MAX), 0);
        assert_eq!(
            chain_verdict(&t, true, GREEDY_STEPS, CHAIN, 9),
            ChainVerdict::Ok
        );
    }

    #[test]
    fn a_single_step_before_the_chains_is_no_hand_off_to_one() {
        // One step alone, then four chains of 8: the count of 8, 8, 8, 8 and one alone.
        let mut t = tail(GREEDY_STEPS, 32, Some(usize::MAX), 0);
        t.chain_declined = 1;
        let fs = failures(chain_verdict(&t, true, GREEDY_STEPS, CHAIN, GREEDY_STEPS));
        assert_eq!(fs.len(), 1, "{fs:?}");
        assert!(fs[0].contains("declined 1 chains"), "{fs:?}");
        for cause in ["250 ms", "other work", "PACE_REACH"] {
            assert!(fs[0].contains(cause), "{cause}: {fs:?}");
        }
    }

    #[test]
    fn a_chain_cut_short_is_judged_at_the_length_it_ran() {
        // Eleven chains of 3 and one step alone; chains of 8 would leave two steps, a chain.
        const STEPS: usize = GREEDY_STEPS + 1;
        let judge = |allowed| {
            let t = tail(STEPS, 33, Some(allowed), 0);
            chain_verdict(&t, true, STEPS, CHAIN, STEPS)
        };
        assert_eq!(judge(3), ChainVerdict::Ok);
        assert!(failures(judge(CHAIN))[0].contains("implies 34 of 34"));
    }

    #[test]
    fn the_chain_off_must_reach_no_chain() {
        assert!(chain_off_failures(0, None).is_empty());
        assert!(chain_off_failures(2, None)[0].contains("2 tokens still came"));
        assert!(chain_off_failures(0, Some(1))[0].contains("still reached a chained submit"));
    }

    #[test]
    fn boundary_resume_verdict_respects_non_chaining_models_and_low_chain_bound() {
        // A model marked `!test.chains` produces 0 chained tokens on its ignore-EOS retry and must
        // pass rather than failing unconditionally on `full.chained == 0`.
        let non_chain = tail(GREEDY_STEPS, 0, None, 0);
        assert_eq!(
            boundary_resume_chain_verdict(&non_chain, None, false, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );
        // A non-chaining model that somehow chained still fails.
        let unexpected_chain = tail(GREEDY_STEPS, 4, None, 0);
        assert!(
            failures(boundary_resume_chain_verdict(
                &unexpected_chain,
                None,
                false,
                GREEDY_STEPS,
                CHAIN
            ))[0]
                .contains("does not chain")
        );

        // A chaining model on a backend with `chain_allowed < 2` is NotExercised, not a failure.
        let low_bound = tail(GREEDY_STEPS, 0, Some(1), 20);
        let why = not_exercised(boundary_resume_chain_verdict(
            &low_bound,
            None,
            true,
            GREEDY_STEPS,
            CHAIN,
        ));
        assert!(why.contains("allowed a chain of 1"), "{why}");

        // A chaining model with `chain_allowed >= 2` still fails at 0 chained and passes at 32.
        let zero_when_allowed = tail(GREEDY_STEPS, 0, Some(usize::MAX), 0);
        assert!(
            failures(boundary_resume_chain_verdict(
                &zero_when_allowed,
                None,
                true,
                GREEDY_STEPS,
                CHAIN
            ))[0]
                .contains("implies 32 of 33")
        );
        let full_chained = tail(GREEDY_STEPS, 32, Some(usize::MAX), 0);
        assert_eq!(
            boundary_resume_chain_verdict(&full_chained, None, true, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );

        // The chain-off retry (`run_chain = Some(1)`) passes with 0 chained and fails if chained.
        let replayed_ok = tail(GREEDY_STEPS, 0, None, 0);
        assert_eq!(
            boundary_resume_chain_verdict(&replayed_ok, Some(1), true, GREEDY_STEPS, CHAIN),
            ChainVerdict::Ok
        );
        let replayed_bad = tail(GREEDY_STEPS, 2, Some(2), 0);
        assert!(
            failures(boundary_resume_chain_verdict(
                &replayed_bad,
                Some(1),
                true,
                GREEDY_STEPS,
                CHAIN
            ))[0]
                .contains("2 tokens still came")
        );
    }
}
