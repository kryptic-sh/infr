use super::*;
use crate::sampling::{RequestCtx, RequestSampling};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn greedy_sampler() -> Sampler {
    Sampler::default()
}

fn stochastic_sampler() -> Sampler {
    Sampler {
        temp: 0.7,
        top_k: 16,
        top_p: 0.95,
        min_p: 0.0,
    }
}

#[test]
fn longest_matching_ngram_wins_over_shorter_recent_match() {
    let mut drafter = PromptLookupDrafter::new(2, 4);
    let mut rng = 1u64;
    // Prior 4-gram [1, 2, 3, 4] followed by [90, 91]; later 3-gram [2, 3, 4] followed by [80, 81];
    // current suffix ends with [1, 2, 3, 4]. Longest match (len 4) must win over more recent len 3.
    let committed = [1, 2, 3, 4, 90, 91, 2, 3, 4, 80, 81, 1, 2, 3, 4];
    let proposal = drafter
        .propose(&committed, 4, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(proposal.tokens, vec![90, 91, 2, 3]);
    assert!(proposal.probs.is_empty());
}

#[test]
fn most_recent_occurrence_breaks_equal_length_ties() {
    let mut drafter = PromptLookupDrafter::new(2, 4);
    let mut rng = 1u64;
    // Two occurrences of 2-gram [10, 20]: first followed by [100, 101], second by [200, 201].
    let committed = [10, 20, 100, 101, 5, 10, 20, 200, 201, 10, 20];
    let proposal = drafter
        .propose(&committed, 2, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(proposal.tokens, vec![200, 201]);
}

#[test]
fn rolling_index_updates_incrementally_on_extension_and_accept() {
    let mut drafter = PromptLookupDrafter::new(2, 4);
    let mut rng = 1u64;

    let mut committed = vec![1, 2, 3, 4, 50, 51, 52];
    let first = drafter
        .propose(&committed, 3, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert!(first.tokens.is_empty());
    assert_eq!(drafter.indexed_len(), committed.len() - 1);

    // Partial accept + target correction pushes committed forward.
    committed.extend_from_slice(&[1, 2]);
    drafter.on_accept(0, 0, &committed);
    assert_eq!(drafter.indexed_len(), committed.len() - 1);

    let second = drafter
        .propose(&committed, 4, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(second.tokens, vec![3, 4, 50, 51]);

    // Zero accept + new token appended: index advances cleanly without re-scanning old tokens.
    committed.push(99);
    drafter.on_accept(4, 0, &committed);
    assert_eq!(drafter.indexed_len(), committed.len() - 1);
    let third = drafter
        .propose(&committed, 4, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert!(third.tokens.is_empty());

    // Extending further matches newly indexed suffix [50, 51].
    committed.extend_from_slice(&[50, 51]);
    let fourth = drafter
        .propose(&committed, 3, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(fourth.tokens, vec![52, 1, 2]);
}

#[test]
fn no_match_and_short_inputs_return_empty_proposal() {
    let mut drafter = PromptLookupDrafter::default();
    let mut rng = 1u64;

    for short in [&[][..], &[7][..], &[7, 7][..]] {
        let p = drafter
            .propose(short, 4, greedy_sampler(), &mut rng, None)
            .unwrap();
        assert!(p.tokens.is_empty());
        assert!(p.probs.is_empty());
    }

    let no_match = [1, 2, 3, 4, 5, 6];
    let p = drafter
        .propose(&no_match, 4, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert!(p.tokens.is_empty());

    // Zero budget or cancelled request yields empty proposal.
    let repeat = [1, 2, 9, 1, 2];
    let p_zero = drafter
        .propose(&repeat, 0, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert!(p_zero.tokens.is_empty());

    let cancel = Arc::new(AtomicBool::new(true));
    let req = RequestCtx::new(RequestSampling::default()).with_cancel(cancel);
    let p_cancel = drafter
        .propose(&repeat, 4, greedy_sampler(), &mut rng, Some(&req))
        .unwrap();
    assert!(p_cancel.tokens.is_empty());
}

#[test]
fn proposal_stops_cleanly_at_committed_end() {
    let mut drafter = PromptLookupDrafter::new(2, 4);
    let mut rng = 1u64;
    // Match at end = 2 only has 1 token before `committed.len() == 3`.
    let committed = [10, 10, 10];
    let proposal = drafter
        .propose(&committed, 6, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(proposal.tokens, vec![10]);
}

#[test]
fn stochastic_mode_emits_exact_delta_distributions() {
    let mut drafter = PromptLookupDrafter::default();
    let mut rng = 42u64;
    let committed = [1, 2, 77, 88, 1, 2];
    let proposal = drafter
        .propose(&committed, 3, stochastic_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(proposal.tokens, vec![77, 88, 1]);
    assert_eq!(
        proposal.probs,
        vec![vec![(77, 1.0)], vec![(88, 1.0)], vec![(1, 1.0)]]
    );
    assert_eq!(rng, 42, "prompt lookup does not mutate caller RNG");
}

#[test]
fn reset_clears_index_and_sequence_divergence_resets_cleanly() {
    let mut drafter = PromptLookupDrafter::new(2, 4);
    let mut rng = 1u64;

    let first = [1, 2, 3, 4, 1, 2];
    let p = drafter
        .propose(&first, 2, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(p.tokens, vec![3, 4]);
    assert!(drafter.indexed_len() > 0);

    drafter.reset();
    assert_eq!(drafter.indexed_len(), 0);

    // Divergent sequence of equal or greater length without explicit reset() must not read stale
    // entries from the previous sequence.
    let _ = drafter
        .propose(&first, 2, greedy_sampler(), &mut rng, None)
        .unwrap();
    let unrelated = [9, 8, 7, 6, 1, 2];
    let p_unrelated = drafter
        .propose(&unrelated, 2, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert!(p_unrelated.tokens.is_empty());
}

#[test]
fn bounds_clamp_zero_min_and_inverted_max_safely() {
    let mut drafter = PromptLookupDrafter::new(0, 0);
    assert_eq!(drafter.ngram_min(), 1);
    assert_eq!(drafter.ngram_max(), 1);
    let mut rng = 1u64;
    let p = drafter
        .propose(&[5, 9, 5], 2, greedy_sampler(), &mut rng, None)
        .unwrap();
    assert_eq!(p.tokens, vec![9, 5]);

    let long = PromptLookupDrafter::new(10, 4);
    assert_eq!(long.ngram_min(), 10);
    assert_eq!(long.ngram_max(), 10);
}
