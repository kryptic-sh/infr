use super::spec_accept;

#[test]
fn all_accepted_returns_bonus() {
    // Draft fully matches the target → accept all three, next = the bonus-row token.
    assert_eq!(spec_accept(&[10, 11, 12], &[10, 11, 12, 99]), (3, 99));
}

#[test]
fn reject_at_zero_returns_correction() {
    // Draft wrong at position 0 → accept none, next = the target's correction.
    assert_eq!(spec_accept(&[10, 11, 12], &[7, 11, 12, 99]), (0, 7));
}

#[test]
fn reject_in_middle_commits_prefix() {
    // Accept [10], reject at 1 → next = the correction 8; the rest is discarded.
    assert_eq!(spec_accept(&[10, 11, 12], &[10, 8, 12, 99]), (1, 8));
}

#[test]
fn empty_draft_returns_sole_token() {
    // No candidates (adaptive k floored mid-round) → next = the sole bonus token.
    assert_eq!(spec_accept(&[], &[42]), (0, 42));
}

#[test]
fn committed_stream_is_target_greedy_for_any_draft() {
    // The rejection-sampling invariant the self-spec e2e test cannot reach (its draft always
    // agrees, so acceptance is always full): whatever the draft proposes, the committed
    // tokens equal a prefix of the target's own argmax stream — never a token the target
    // wouldn't have produced. This is the branch the original review flagged as untested.
    let varg = [5u32, 6, 7, 8]; // the target's greedy choice at each of the four rows
    for draft in [
        vec![5, 6, 7], // perfect draft → accept 3
        vec![9, 6, 7], // wrong at 0    → accept 0
        vec![5, 9, 7], // wrong at 1    → accept 1
        vec![5, 6, 9], // wrong at 2    → accept 2
        vec![0, 0, 0], // all wrong     → accept 0
    ] {
        let (accepted, next) = spec_accept(&draft, &varg);
        let mut committed: Vec<u32> = draft[..accepted].to_vec();
        committed.push(next);
        assert_eq!(
            committed,
            varg[..=accepted].to_vec(),
            "draft {draft:?} committed a non-greedy stream"
        );
    }
}
