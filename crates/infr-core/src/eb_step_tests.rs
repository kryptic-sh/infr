use super::*;

/// `entropy_order` is ascending and NaN-safe: `total_cmp` gives a total order, so a NaN row sorts
/// to the end instead of panicking mid-generation.
#[test]
fn entropy_order_is_ascending_and_nan_safe() {
    let entropy = [0.5f32, f32::NAN, 0.1, 0.3];
    let order = entropy_order(&entropy);
    assert_eq!(order.len(), 4);
    assert_eq!(&order[..3], &[2usize, 3, 0]);
    assert!(entropy[order[3]].is_nan());
}

/// Equal entropies come out in position order (a stable sort), and `-0.0` sorts before `+0.0`.
#[test]
fn entropy_order_keeps_equal_values_in_position_order() {
    let entropy = [0.25f32, -0.0, 0.25, 0.0, 0.25];
    assert_eq!(entropy_order(&entropy), [1, 3, 0, 2, 4]);
}

/// The bound's early-out scan agrees with the un-broken one everywhere it is defined: the
/// exclusive prefix is monotonic for non-negative entropies, so stopping at the first rejection
/// drops nothing.
#[test]
fn accept_bound_break_matches_unbroken_loop() {
    fn reference(entropy: &[f32], order: &[usize], bound: f32) -> Vec<bool> {
        let mut accepted = vec![false; entropy.len()];
        let mut cum = 0f64;
        for &pos in order {
            cum += entropy[pos] as f64;
            if cum - entropy[pos] as f64 <= bound as f64 {
                accepted[pos] = true;
            }
        }
        accepted
    }
    let entropy = [0.4f32, 0.4, 0.4, 0.4, 0.4];
    let order = entropy_order(&entropy);
    for &bound in &[0.0f32, 0.3, 0.8, 1.0, 1.6, 5.0] {
        assert_eq!(
            accept_by_entropy_bound(&entropy, &order, bound),
            reference(&entropy, &order, bound),
            "bound {bound}"
        );
    }
    let entropy = [0.1f32, -1e-6, 0.9, 0.2, 0.05];
    let order = entropy_order(&entropy);
    for &bound in &[0.0f32, 0.1, 0.35, 1.0] {
        assert_eq!(
            accept_by_entropy_bound(&entropy, &order, bound),
            reference(&entropy, &order, bound),
            "bound {bound}"
        );
    }
}

/// A NaN position sorts last, its exclusive-prefix check is false, and the scan stops there
/// without panicking.
#[test]
fn accept_bound_with_nan_does_not_panic() {
    let entropy = [0.2f32, f32::NAN, 0.1];
    let order = entropy_order(&entropy);
    let accepted = accept_by_entropy_bound(&entropy, &order, 10.0);
    assert!(!accepted[1]);
}

/// One step accepts the low-entropy prefix, takes the drawn token there and the fresh random one
/// elsewhere, and reports the mean entropy, the held count and the stop.
#[test]
fn canvas_step_accepts_the_prefix_and_renoises_the_rest() {
    // Entropies ascending: pos 2 (0.1), pos 0 (0.2), pos 1 (0.9).
    let params = StepParams {
        rows: 3,
        bound: 0.35,
        confidence_threshold: 5.0,
        stability_threshold: 1,
    };
    let step = canvas_step(
        &StepInput {
            entropy: &[0.2, 0.9, 0.1],
            argmax: &[10, 11, 12],
            sampled: &[20, 21, 22],
            renoise: &[30, 31, 32],
            prev_argmax: None,
            params,
        },
        StepState::default(),
    );
    // The bound admits pos 2 (prefix 0.0) and pos 0 (prefix 0.1); pos 1's prefix 0.3 <= 0.35 also
    // fits, so every position is accepted.
    assert_eq!(step.accepted, [true, true, true]);
    assert_eq!(step.canvas, [20, 21, 22]);
    assert_eq!(step.n_accepted, 3);
    assert!(
        (step.mean_entropy - 0.4).abs() < 1e-6,
        "{}",
        step.mean_entropy
    );
    // Step 0 never counts as stable.
    assert!(!step.stable);
    assert_eq!(
        step.state,
        StepState {
            held: 0,
            have_prev: true
        }
    );
    assert!(step.confident);
    assert!(!step.stop, "held 0 is below a threshold of 1");

    // A tighter bound admits only pos 2 (pos 0's exclusive prefix is pos 2's entropy, 0.1): the
    // rest take their renoise tokens.
    let tight = StepParams {
        bound: 0.05,
        ..params
    };
    let step = canvas_step(
        &StepInput {
            entropy: &[0.2, 0.9, 0.1],
            argmax: &[10, 11, 12],
            sampled: &[20, 21, 22],
            renoise: &[30, 31, 32],
            prev_argmax: None,
            params: tight,
        },
        StepState::default(),
    );
    assert_eq!(step.accepted, [false, false, true]);
    assert_eq!(step.canvas, [30, 31, 22]);
    assert_eq!(step.n_accepted, 1);
}

/// The stop needs a stable argmax for `stability_threshold` consecutive steps and a mean entropy
/// below the confidence threshold; an unconfident step keeps going.
#[test]
fn canvas_step_stops_only_after_enough_stable_and_confident_steps() {
    let params = StepParams {
        rows: 2,
        bound: 100.0,
        confidence_threshold: 1.0,
        stability_threshold: 2,
    };
    let sampled = [7u32, 8];
    let renoise = [9u32, 10];
    fn input<'a>(
        entropy: &'a [f32],
        argmax: &'a [u32],
        sampled: &'a [u32],
        renoise: &'a [u32],
        prev: Option<&'a [u32]>,
        params: StepParams,
    ) -> StepInput<'a> {
        StepInput {
            entropy,
            argmax,
            sampled,
            renoise,
            prev_argmax: prev,
            params,
        }
    }

    // Step 0: no previous step, so never stable.
    let s0 = canvas_step(
        &input(&[0.2, 0.2], &[1, 2], &sampled, &renoise, None, params),
        StepState::default(),
    );
    assert!(!s0.stable && !s0.stop);
    assert_eq!(s0.state.held, 0);

    // Step 1 on the same argmax: stable, held 1 < 2.
    let p1 = [1u32, 2];
    let prev = Some(&p1[..]);
    let s1 = canvas_step(
        &input(&[0.2, 0.2], &[1, 2], &sampled, &renoise, prev, params),
        StepState {
            held: 0,
            have_prev: true,
        },
    );
    assert!(s1.stable && s1.confident && !s1.stop);
    assert_eq!(s1.state.held, 1);

    // Step 2: held 2 reaches the threshold, but an unconfident mean does not stop the block.
    let s2 = canvas_step(
        &input(&[1.5, 1.5], &[1, 2], &sampled, &renoise, prev, params),
        StepState {
            held: 1,
            have_prev: true,
        },
    );
    assert!(s2.stable && !s2.confident);
    assert_eq!(s2.state.held, 2);
    assert!(!s2.stop, "an unconfident step does not stop the block");

    // Step 3: still stable and now confident, held 3 >= 2: the block stops.
    let s3 = canvas_step(
        &input(&[0.1, 0.1], &[1, 2], &sampled, &renoise, prev, params),
        StepState {
            held: 2,
            have_prev: true,
        },
    );
    assert_eq!(s3.state.held, 3);
    assert!(s3.stop);

    // A different argmax resets the count.
    let moved = canvas_step(
        &input(&[0.1, 0.1], &[1, 3], &sampled, &renoise, prev, params),
        StepState {
            held: 3,
            have_prev: true,
        },
    );
    assert!(!moved.stable);
    assert_eq!(moved.state.held, 0);
    assert!(!moved.stop);
}

/// The state words a device step reads and writes carry the same answer: `words` and
/// `outcome_from` round-trip, and `outcome_from` is the device kernel's answer in
/// [`StepOutcome`]'s shape.
#[test]
fn the_state_words_round_trip_a_step() {
    let state = StepState {
        held: 3,
        have_prev: true,
    };
    assert_eq!(state.words()[STATE_HELD], 3.0);
    assert_eq!(state.words()[STATE_HAVE_PREV], 1.0);
    assert_eq!(StepState::default().words()[STATE_HAVE_PREV], 0.0);

    let mut words = [0f32; STATE_WORDS];
    words[STATE_HELD] = 2.0;
    words[STATE_HAVE_PREV] = 1.0;
    words[STATE_MEAN_ENTROPY] = 0.25;
    words[STATE_STOP] = 1.0;
    words[STATE_STABLE] = 1.0;
    words[STATE_CONFIDENT] = 1.0;
    words[STATE_ACCEPTED] = 3.0;
    let out = outcome_from(&[1.0, 0.0, 1.0, 1.0], &words);
    assert_eq!(out.accepted, [true, false, true, true]);
    assert_eq!(
        out.state,
        StepState {
            held: 2,
            have_prev: true
        }
    );
    assert_eq!(out.mean_entropy, 0.25);
    assert_eq!(out.n_accepted, 3);
    assert!(out.stop && out.stable && out.confident);

    // No accepted mask asked for: an empty one, and the rest still read.
    let bare = outcome_from(&[], &words);
    assert!(bare.accepted.is_empty());
    assert!(bare.stop);
}

/// A device step's stop flag is the host loop's: for a canvas the same inputs, the reference
/// [`canvas_step`] and the words a kernel writes agree.
#[test]
fn the_state_words_carry_the_reference_outcome() {
    // Bound 0.05 admits pos 0 (its exclusive prefix is 0) and refuses pos 1 (whose prefix is pos
    // 0's entropy, 0.1); the mean 1.05 is under the threshold, and the unchanged argmax canvas
    // raises `held` from 1 to the stability threshold: the step stops.
    let params = StepParams {
        rows: 2,
        bound: 0.05,
        confidence_threshold: 2.0,
        stability_threshold: 2,
    };
    let step = canvas_step(
        &StepInput {
            entropy: &[0.1, 2.0],
            argmax: &[4, 5],
            sampled: &[6, 7],
            renoise: &[8, 9],
            prev_argmax: Some(&[4, 5]),
            params,
        },
        StepState {
            held: 1,
            have_prev: true,
        },
    );
    assert!(step.stop);
    let mut words = [0f32; STATE_WORDS];
    words[STATE_HELD] = step.state.held as f32;
    words[STATE_HAVE_PREV] = 1.0;
    words[STATE_MEAN_ENTROPY] = step.mean_entropy;
    words[STATE_STOP] = 1.0;
    words[STATE_STABLE] = 1.0;
    words[STATE_CONFIDENT] = 1.0;
    words[STATE_ACCEPTED] = step.n_accepted as f32;
    let read = outcome_from(
        &step
            .accepted
            .iter()
            .map(|&a| f32::from(u8::from(a)))
            .collect::<Vec<_>>(),
        &words,
    );
    // Pos 1 (entropy 2.0) is refused: only pos 0 is accepted.
    assert_eq!(read.accepted, [true, false]);
    assert_eq!(read.n_accepted, 1);
    assert_eq!(read.state.held, step.state.held);
    assert_eq!(read.stop, step.stop);
    assert_eq!(read.mean_entropy, step.mean_entropy);
}
