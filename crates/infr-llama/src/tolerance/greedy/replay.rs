//! Whether a production generation replayed its decode as its case says the backend does.

use crate::seam::GreedyTail;

/// What a generation's recordings say of its path.
#[derive(Debug, PartialEq)]
pub(super) enum ReplayVerdict {
    /// One recording, replayed for every step.
    Ok,
    /// The backend refused to replay the decode for the reason the case expects; described.
    NotExercised(String),
    /// What does not hold, to follow the generation's name.
    Fail(String),
}

/// Judge `t` against `expected`, the reason the case says the backend refuses its model's decode
/// for ([`Case::decode_refusal`](crate::tolerance::gate::Case::decode_refusal)).
pub(super) fn replay_verdict(t: &GreedyTail, expected: Option<&str>) -> ReplayVerdict {
    let n = t.recordings;
    let Some(expected) = expected else {
        return if n == 1 {
            ReplayVerdict::Ok
        } else {
            ReplayVerdict::Fail(format!(
                "made {n} decode recordings, not one replayed for every step"
            ))
        };
    };
    if n != 0 {
        return ReplayVerdict::Fail(format!(
            "made {n} decode recordings, where the case expects the backend to refuse to replay \
             the decode ({expected}): the expectation is to be removed"
        ));
    }
    match t.decode_refusal {
        Some(reason) if reason == expected => ReplayVerdict::NotExercised(format!(
            "the backend refuses to replay this model's decode ({expected}), so no replayed or \
             chained decode is compared"
        )),
        reason => ReplayVerdict::Fail(format!(
            "made no decode recording, and the backend's reason is {}, not the {expected} the \
             case expects",
            reason.unwrap_or("none")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{ReplayVerdict, replay_verdict};
    use crate::seam::GreedyTail;

    fn tail(recordings: u64, decode_refusal: Option<&'static str>) -> GreedyTail {
        GreedyTail {
            ids: Vec::new(),
            chained: 0,
            chain_allowed: None,
            submit_cap: 0,
            chain_declined: 0,
            recordings,
            decode_refusal,
            paged_layers: 0,
            natural_stop: false,
            row: Vec::new(),
            resumed_at_boundary: false,
            precision: Default::default(),
        }
    }

    fn failed(recordings: u64, reason: Option<&'static str>, expected: Option<&str>) -> String {
        match replay_verdict(&tail(recordings, reason), expected) {
            ReplayVerdict::Fail(why) => why,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    #[test]
    fn a_decode_expected_to_replay_needs_exactly_one_recording() {
        assert_eq!(replay_verdict(&tail(1, None), None), ReplayVerdict::Ok);
        for n in [0, 2] {
            // Whatever the backend says: nothing was expected of it.
            for reason in [None, Some("Mla")] {
                assert!(failed(n, reason, None).contains("not one replayed"));
            }
        }
    }

    #[test]
    fn an_expected_refusal_given_by_the_backend_is_not_exercised() {
        let v = replay_verdict(&tail(0, Some("Mla")), Some("Mla"));
        let ReplayVerdict::NotExercised(why) = v else {
            panic!("{v:?}");
        };
        assert!(why.contains("(Mla)"), "{why}");
    }

    #[test]
    fn a_decode_that_replays_where_a_refusal_is_expected_fails() {
        for reason in [None, Some("Mla")] {
            for n in [1, 2] {
                assert!(failed(n, reason, Some("Mla")).contains("to be removed"));
            }
        }
    }

    #[test]
    fn another_reason_than_the_expected_one_fails() {
        for reason in [None, Some("NoReplayKnob")] {
            let why = failed(0, reason, Some("Mla"));
            let got = reason.unwrap_or("none");
            assert!(why.contains(&format!("is {got}, not the Mla")), "{why}");
        }
    }
}
