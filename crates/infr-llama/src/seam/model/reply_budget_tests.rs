use super::reply_budget;

/// B87: the cap the session paths share — a reply that fits is untouched, one that does not
/// is cut to what the runner's `prompt + gen + 1 <= max_ctx` guard accepts, and a prompt that
/// fills the window leaves nothing (one past it is the runner's overflow error to report).
#[test]
fn a_reply_is_capped_to_the_context_left() {
    assert_eq!(reply_budget(16, 4096, 100), 16);
    let capped = reply_budget(2048, 512, 100);
    assert_eq!(capped, 411);
    assert!(100 + capped < 512);
    assert_eq!(reply_budget(2048, 512, 511), 0);
    assert_eq!(reply_budget(2048, 512, 600), 0);
}
