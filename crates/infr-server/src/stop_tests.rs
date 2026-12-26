use super::*;

// --- StopMatcher: the token-boundary case -------------------------------

/// Drive a matcher over a token sequence, returning (emitted text, hit).
fn run_stops(stops: &[&str], pieces: &[&str]) -> (String, bool) {
    let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
    let mut out = String::new();
    for p in pieces {
        out.push_str(&m.push(p));
        if m.hit() {
            break;
        }
    }
    if !m.hit() {
        out.push_str(&m.flush());
    }
    (out, m.hit())
}

#[test]
fn stop_within_one_token_fires_and_is_excluded() {
    let (out, hit) = run_stops(&["END"], &["hello ", "END", " more"]);
    assert!(hit);
    assert_eq!(out, "hello ");
}

#[test]
fn stop_split_across_two_tokens_still_fires() {
    // THE boundary case: "END" arrives as "E" + "ND". It must fire, and the partial "E" must
    // NEVER have been emitted.
    let (out, hit) = run_stops(&["END"], &["hello ", "E", "ND", " more"]);
    assert!(hit, "a stop split across tokens must fire");
    assert_eq!(out, "hello ", "no partial stop prefix may leak");
}

#[test]
fn stop_split_across_three_tokens_still_fires() {
    let (out, hit) = run_stops(&["<|done|>"], &["a", "<|", "do", "ne", "|>", "b"]);
    assert!(hit);
    assert_eq!(out, "a");
}

#[test]
fn double_newline_stop_split_across_tokens() {
    let (out, hit) = run_stops(&["\n\n"], &["line", "\n", "\n", "next"]);
    assert!(hit);
    assert_eq!(out, "line");
}

#[test]
fn stop_prefix_that_does_not_complete_is_eventually_emitted() {
    // "E" looked like the start of "END" but turned out to be "Every" — it must still be
    // delivered, exactly once, in order.
    let (out, hit) = run_stops(&["END"], &["E", "very", " day"]);
    assert!(!hit);
    assert_eq!(out, "Every day");
}

#[test]
fn held_prefix_is_flushed_at_end_of_generation() {
    // Generation ends while the matcher still holds a partial prefix -> flush must emit it.
    let (out, hit) = run_stops(&["END"], &["done E"]);
    assert!(!hit);
    assert_eq!(out, "done E");
}

#[test]
fn multiple_stops_take_the_earliest_match() {
    let (out, hit) = run_stops(&["World", "lo"], &["hel", "lo World"]);
    assert!(hit);
    assert_eq!(out, "hel");
}

#[test]
fn no_stops_is_a_passthrough() {
    let (out, hit) = run_stops(&[], &["a", "b", "c"]);
    assert!(!hit);
    assert_eq!(out, "abc");
    assert!(!StopMatcher::new(vec![]).is_active());
}

#[test]
fn multibyte_stop_split_mid_codepoint_is_safe() {
    // Pieces are always whole UTF-8, but a stop's own bytes may straddle them: "→END" arriving
    // as "→" + "END". Must fire without panicking on a char boundary.
    let (out, hit) = run_stops(&["→END"], &["x", "→", "END", "y"]);
    assert!(hit);
    assert_eq!(out, "x");
}

#[test]
fn nothing_is_emitted_after_a_hit() {
    let mut m = StopMatcher::new(vec!["END".into()]);
    assert_eq!(m.push("aEND"), "a");
    assert!(m.hit());
    assert_eq!(m.push("more"), "");
    assert_eq!(m.flush(), "");
}

/// The matcher says which sequence fired, across pieces; of several that start at the same
/// place it is the shortest, however the reply is cut into pieces.
#[test]
fn the_matched_sequence_is_named() {
    let stops = ["xx", "ENDING", "END"];
    for pieces in [&["a ENDING"][..], &["a E", "N", "DING"]] {
        let mut m = StopMatcher::new(stops.map(str::to_owned).to_vec());
        assert_eq!(m.matched(), None);
        let out: String = pieces.iter().map(|p| m.push(p)).collect();
        assert_eq!(
            (out.as_str(), m.matched()),
            ("a ", Some("END")),
            "{pieces:?}"
        );
    }
}
