use super::pick_continuation;

#[test]
fn picks_longest_prefix_not_first() {
    // Two slots both continue (prompt extends their cache: score == cached_len); slot 2 has the
    // LONGER reusable prefix, so it must win even though slot 0 appears first. Slot 1 is a
    // different conversation (score below both its cache and prompt_len).
    let candidates = [
        (0usize, 20usize, 20usize), // extends: score 20 == cached 20
        (1, 5, 40),                 // no: 5 != 40 and 5 != 100
        (2, 60, 60),                // extends: score 60 == cached 60 (longest)
    ];
    assert_eq!(pick_continuation(candidates, 100), Some(2));
}

#[test]
fn accepts_exact_equal_prompt() {
    // score == prompt_len (the prompt EQUALS the cache) qualifies even when cached_len differs.
    let candidates = [(7usize, 30usize, 50usize)];
    assert_eq!(pick_continuation(candidates, 30), Some(7));
}

#[test]
fn none_when_no_slot_qualifies() {
    // A partial-but-diverged prefix (score < cached_len and < prompt_len) does not continue.
    let candidates = [(0usize, 10usize, 40usize), (1, 0, 0)];
    assert_eq!(pick_continuation(candidates, 100), None);
    // Empty candidate set.
    assert_eq!(pick_continuation(std::iter::empty(), 100), None);
}
