// ---------------------------------------------------------------------------
// Tests — per-SEQUENCE isolation (the thread-local bug catcher)
// ---------------------------------------------------------------------------

thread_local! {
    /// Entries the `top_k == 0` arm of [`truncated_softmax`] has sorted on this thread, summed
    /// over every pass of its widening loop. Per thread, so tests running in parallel cannot
    /// add to each other's count.
    pub(super) static NUCLEUS_SORTED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// A NaN logit must not panic the bounded top-k arm: its comparator once called NaN "equal"
/// to everything, which is not a total order, and the selection then panicked.
#[test]
fn bounded_top_k_survives_nan_logits() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for n in [600usize, 1590, 3000] {
        for every in [2usize, 3, 5] {
            let logits: Vec<f32> = (0..n)
                .map(|i| {
                    if i % every == 0 {
                        f32::NAN
                    } else {
                        super::next_uniform(&mut state) * 10.0
                    }
                })
                .collect();
            for k in [1usize, 24, 40, 64] {
                let (idx, probs) = super::truncated_softmax(&logits, 0.8, k, 0.95, 0.0);
                assert!(!idx.is_empty() && idx.len() == probs.len() && idx.len() <= k);
            }
        }
    }
}

use super::*;

fn cfg(temp: f32, seed: u64) -> RequestSampling {
    RequestSampling {
        temp: Some(temp),
        seed: Some(seed),
        ..Default::default()
    }
}

#[test]
fn token_logprob_reports_the_sampled_support() {
    let logits = [0.0f32, 1.0, 2.0, 3.0];
    // An open support AT temperature 1: what the report is taken from.
    let open = Sampler {
        temp: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    let lp = token_logprob(&logits, 2, 2);
    let dist = truncated_dist(&logits, open);
    let expected = dist.iter().find(|(id, _)| *id == 2).unwrap().1.ln();
    assert!((lp.logprob - expected).abs() < 1e-6);
    assert_eq!(lp.top.len(), 2);
    assert_eq!(lp.top[0].token, 3);
    assert!(
        (lp.top[0].logprob - dist.iter().find(|(id, _)| *id == 3).unwrap().1.ln()).abs() < 1e-6
    );

    let only = token_logprob(&logits, 2, 0);
    assert!(only.top.is_empty());
    assert_eq!(only.logprob, lp.logprob);
}

/// The report is the model's distribution, not the sampler's: temperature scales the logits
/// before sampling, so a report taken from the scaled row would read near 0 for almost every
/// token at `temperature: 0.01` and then jump at `temperature: 0`.
#[test]
fn token_logprob_ignores_temperature() {
    let logits = [0.0f32, 1.0, 2.0, 3.0];
    let cold = Sampler {
        temp: 0.01,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    let scaled = truncated_dist(&logits, cold)
        .iter()
        .find(|(id, _)| *id == 2)
        .unwrap()
        .1
        .ln();
    assert!(
        scaled < -10.0,
        "a near-zero temperature would have reported {scaled}"
    );
    assert!(token_logprob(&logits, 2, 0).logprob > scaled);
}

/// Over a whole vocabulary the report stays within [`BOUND`] of an f64 log-softmax of the
/// row: a binary32 running normalizer accumulates a rounding error per term, which moves every
/// reported value by the same amount.
#[test]
fn token_logprob_is_the_log_softmax_of_a_vocabulary_sized_row() {
    /// The report's final binary32 rounding (half an ulp of a number below 32), with margin.
    const BOUND: f64 = 1e-5;
    let mut rng = rngr::Lcg64::new(0x9E37_79B9_7F4A_7C15);
    let logits: Vec<f32> = (0..151_936)
        .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 12.0 - 6.0)
        .collect();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(max)
        + logits
            .iter()
            .map(|&l| (f64::from(l) - f64::from(max)).exp())
            .sum::<f64>()
            .ln();
    let mut worst = 0f64;
    for id in [0u32, 1, 77_777, 151_935] {
        let lp = token_logprob(&logits, id, 3);
        let want = f64::from(logits[id as usize]) - lse;
        let err = (f64::from(lp.logprob) - want).abs();
        worst = worst.max(err);
        assert!(err < BOUND, "token {id}: {} against {want}", lp.logprob);
        for alt in &lp.top {
            let want = f64::from(logits[alt.token as usize]) - lse;
            let err = (f64::from(alt.logprob) - want).abs();
            worst = worst.max(err);
            assert!(
                err < BOUND,
                "token {}: {} against {want}",
                alt.token,
                alt.logprob
            );
        }
    }
    eprintln!("worst error {worst:e} against the bound {BOUND:e}");
}

/// With a binary64 logarithm on the normalizer (`math::ln_f64`), a large normalizer no longer
/// shifts the log-probability by a few `1e-7`: here the old binary32 `math::ln(sum as f32)`
/// gave an error of ~9.3e-7 against the `f64` reference, while binary64 stays well below `1e-7`.
#[test]
fn token_logprob_normalizer_avoids_binary32_logarithm_error() {
    let tail = f32::from_bits(0xbf1b_7a78); // -0.607337474822998
    let mut logits = vec![0.0f32; 12_000];
    logits.push(tail);
    let lse = (12_000.0f64 + f64::from(tail).exp()).ln();
    let want = f64::from(tail) - lse;
    let lp = token_logprob(&logits, 12_000, 1);
    let err = (f64::from(lp.logprob) - want).abs();
    assert!(err < 5e-8, "got {}, want {want}, err {err:e}", lp.logprob);
    assert_eq!(lp.logprob, want as f32);
    let top_want = -lse;
    assert_eq!(lp.top[0].logprob, top_want as f32);
}

#[test]
fn an_underflowing_probability_is_clamped_not_infinite() {
    // e^0 next to e^2000 is 0 in binary32, but its log probability is still -2000 exactly:
    // the report is the log-softmax, not the logarithm of an underflowed probability.
    let logits = [0.0f32, 2000.0];
    let lp = token_logprob(&logits, 0, 0);
    assert!(lp.logprob.is_finite(), "got {}", lp.logprob);
    assert_eq!(lp.logprob, -2000.0);
    // A token the row rules out has no finite log probability at all: clamped.
    let lp = token_logprob(&[f32::NEG_INFINITY, 0.0], 0, 2);
    assert_eq!(lp.logprob, LOGPROB_FLOOR);
    assert_eq!(lp.top[1].logprob, LOGPROB_FLOOR);
    // llama.cpp's value, `std::numeric_limits<float>::lowest()`.
    assert_eq!(lp.logprob, f32::MIN);
}

#[test]
fn forced_token_logprob_reports_certainty() {
    let lp = forced_token_logprob(7, 3);
    assert_eq!(lp.token, 7);
    assert_eq!(lp.logprob, 0.0);
    assert_eq!(lp.top.len(), 1);
    assert_eq!(lp.top[0].token, 7);
    assert_eq!(lp.top[0].logprob, 0.0);

    let no_top = forced_token_logprob(7, 0);
    assert_eq!(no_top.token, 7);
    assert_eq!(no_top.logprob, 0.0);
    assert!(no_top.top.is_empty());
}

/// The PROCESS-default sampling config these tests layer their per-request overrides over — the
/// shipped defaults, built as a value. This is what `Sampler::resolve` / `resolve_seed` take
/// instead of reading the environment, so these tests neither depend on nor perturb
/// `INFR_TEMP`/`INFR_SEED` and run in parallel with everything else.
fn scfg() -> infr_core::config::SamplingCfg {
    infr_core::config::SamplingCfg::default()
}

/// `Sampler::from_cfg`'s doc contract, pinned as a value: nothing set ⇒ GREEDY. This is what keeps
/// the goldens and every library caller deterministic.
#[test]
fn default_sampling_cfg_is_greedy() {
    let s = Sampler::from_cfg(&scfg());
    assert_eq!(s.temp, 0.0, "unset ⇒ greedy");
    assert_eq!(s.top_k, 20);
    assert_eq!(s.top_p, 0.95);
    // And with no per-request overrides `resolve` IS `from_cfg`.
    let r = Sampler::resolve(None, &scfg());
    assert_eq!((r.temp, r.top_k, r.top_p), (s.temp, s.top_k, s.top_p));
}

/// `sampling.seed` reaches the RNG, and an unset seed still yields a usable (nonzero) xorshift
/// state from the wall clock.
///
/// The configured seed is pinned to the state a request's `"seed": 47` gets, so the process
/// path and the request path share one mix. The `2` vs `3` and zero-state cases below hold the
/// PROCESS-config path to the rest of the seed policy.
#[test]
fn seed_comes_off_the_config() {
    let pinned = infr_core::config::SamplingCfg {
        seed: Some(47),
        ..Default::default()
    };
    assert_eq!(seed_rng(&pinned), resolve_seed_of(47));
    // With no request seed, a generation takes the configured one, not the clock.
    assert_eq!(resolve_seed(None, &pinned), resolve_seed_of(47));
    // A per-request seed still WINS over the process config (the unchanged precedence): it
    // resolves to its own state, not the config's.
    let ctx = RequestCtx::new(cfg(1.0, 7));
    assert_eq!(resolve_seed(Some(&ctx), &pinned), resolve_seed_of(7));
    assert_ne!(resolve_seed(Some(&ctx), &pinned), seed_rng(&pinned));
    // Adjacent PROCESS seeds must NOT collapse onto one state (the `| 1` bug: 2|1 == 3|1 == 3).
    let seeded = |s: u64| {
        seed_rng(&infr_core::config::SamplingCfg {
            seed: Some(s),
            ..Default::default()
        })
    };
    assert_ne!(
        seeded(2),
        seeded(3),
        "`--seed 2` and `--seed 3` must differ"
    );
    // No seed may land on xorshift's forbidden zero state, including 0 itself and the one
    // input SplitMix64 maps to 0.
    let to_zero = 0u64.wrapping_sub(rngr::GOLDEN_GAMMA);
    assert_eq!(
        rngr::splitmix64(to_zero),
        0,
        "the finaliser fixes 0, so this input mixes to 0"
    );
    for s in [0, 2, 3, 47, u64::MAX, to_zero] {
        assert_ne!(seeded(s), 0, "seed {s:#x} reached the zero state");
        assert_ne!(
            resolve_seed_of(s),
            0,
            "request seed {s:#x} reached the zero state"
        );
    }
    // Unset: the wall-clock fallback is remapped too, so it can never be the zero state. It is
    // NOT guaranteed odd any more — oddness was an artifact of the collapsing `| 1`.
    assert_ne!(seed_rng(&scfg()), 0);
}

/// **Sampling state is per sequence, not per thread.**
///
/// A thread-local config is per-THREAD, so the instant ONE thread steps several sequences (what a
/// batched/interleaved scheduler does) every sequence reads whichever config was installed last,
/// and request A's temperature silently applies to request B.
///
/// So: interleave two sequences' sampling reads ON ONE THREAD (the batched-step shape) and demand
/// each still sees its own config.
#[test]
fn one_thread_stepping_two_sequences_keeps_their_sampling_separate() {
    let a = RequestCtx::new(cfg(0.0, 42));
    let b = RequestCtx::new(cfg(1.5, 7));

    for _ in 0..8 {
        // A step of sequence A, then a step of sequence B, then A again — one thread, both live.
        assert_eq!(
            Sampler::resolve(Some(&a), &scfg()).temp,
            0.0,
            "A must keep temp 0"
        );
        assert_eq!(
            Sampler::resolve(Some(&b), &scfg()).temp,
            1.5,
            "B must keep temp 1.5"
        );
    }
    // Each sequence's seed resolves from its own request, whatever the other one carries.
    assert_eq!(resolve_seed(Some(&a), &scfg()), resolve_seed_of(42));
    assert_eq!(resolve_seed(Some(&b), &scfg()), resolve_seed_of(7));
    assert_ne!(
        resolve_seed(Some(&a), &scfg()),
        resolve_seed(Some(&b), &scfg())
    );

    // The abort latch (stop sequences) is per-sequence too: A hitting its stop string must not
    // halt B.
    a.abort();
    assert!(abort_requested(Some(&a)), "A latched its own abort");
    assert!(!abort_requested(Some(&b)), "B must NOT see A's abort");
    // And a non-serve caller (run/bench/tests/goldens) has no latch at all.
    assert!(!abort_requested(None));
}

/// The server's own cancel latch is seen at every poll, with nothing in between to copy it
/// across, and only by the sequence it was handed to.
#[test]
fn a_linked_cancel_aborts_its_own_sequence() {
    use std::sync::{Arc, atomic::AtomicBool, atomic::Ordering};
    let cancel = Arc::new(AtomicBool::new(false));
    let linked = RequestCtx::new(RequestSampling::default()).with_cancel(cancel.clone());
    let other = RequestCtx::new(RequestSampling::default());
    assert!(!abort_requested(Some(&linked)));
    cancel.store(true, Ordering::Relaxed);
    assert!(
        abort_requested(Some(&linked)),
        "the linked cancel was not seen"
    );
    assert!(
        !abort_requested(Some(&other)),
        "an unlinked sequence saw it"
    );
}

/// `cancel_only()` strips sampling overrides, penalties, logprobs, decode feed, tenant, gate,
/// and tail flush while preserving both pre-aborted state and live `cancel` latch flips.
#[test]
fn cancel_only_strips_request_overrides_and_keeps_cancel_state() {
    use std::sync::{Arc, atomic::AtomicBool, atomic::Ordering};
    let cancel = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(StepGate::new());
    let full = RequestCtx::with_gate(
        RequestSampling {
            temp: Some(0.8),
            top_k: Some(40),
            top_p: Some(0.9),
            seed: Some(123),
            presence_penalty: Some(0.5),
            frequency_penalty: Some(0.25),
            repeat_penalty: Some(1.2),
            repeat_last_n: Some(32),
            min_p: Some(0.05),
            logit_bias: vec![(1, 2.0)],
            logprobs: Some(5),
        },
        gate,
    )
    .with_cancel(cancel.clone())
    .with_decode_feed(vec![1, 2, 3])
    .with_tenant(Some(7))
    .with_tail_flush(true);

    let stripped = full.cancel_only();
    assert_eq!(stripped.sampling().temp, None);
    assert_eq!(stripped.sampling().top_k, None);
    assert_eq!(stripped.sampling().top_p, None);
    assert_eq!(stripped.sampling().seed, None);
    assert_eq!(stripped.sampling().min_p, None);
    assert!(!stripped.sampling().penalties_active());
    assert!(!stripped.sampling().patches_logits());
    assert!(!stripped.sampling().wants_logprobs());
    assert!(stripped.sampling().logit_bias.is_empty());
    assert!(stripped.decode_feed().is_none());
    assert_eq!(stripped.tenant(), None);
    assert!(!stripped.flushes_tail());
    assert!(!stripped.shares_gpu());
    assert!(stripped.take_logprobs().is_empty());
    assert!(!stripped.aborted());

    // Subsequent flip of the shared cancel latch is observed by `stripped`.
    cancel.store(true, Ordering::Relaxed);
    assert!(stripped.aborted());
    assert!(abort_requested(Some(&stripped)));

    // Pre-aborted state (without a shared cancel latch) is preserved too.
    let pre = RequestCtx::new(RequestSampling::default());
    pre.abort();
    let pre_stripped = pre.cancel_only();
    assert!(pre_stripped.aborted());
}

#[test]
fn cancel_argmax_pins_temperature_zero_and_turns_configured_penalties_off() {
    let mut configured = scfg();
    configured.temp = 1.0;
    configured.presence_penalty = 0.5;
    configured.frequency_penalty = 0.25;
    configured.repeat_penalty = 1.3;
    let argmax = RequestCtx::new(RequestSampling::default()).cancel_argmax();
    assert_eq!(Sampler::resolve(Some(&argmax), &configured).temp, 0.0);
    assert!(!argmax.sampling().resolve_penalties(&configured).is_active());
}

/// `seed: 42` must reproduce byte-identically no matter how many other sequences are in flight.
/// Each sequence carries its OWN xorshift state, so interleaving another sequence's draws
/// between two of ours cannot perturb our stream.
#[test]
fn per_sequence_rng_is_reproducible_under_interleaving() {
    let logits: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
    let s = Sampler {
        temp: 1.0,
        top_k: 8,
        top_p: 0.95,
        min_p: 0.0,
    };

    // Sequence A, alone.
    let a = RequestCtx::new(cfg(1.0, 42));
    let mut rng_a = resolve_seed(Some(&a), &scfg());
    let alone: Vec<u32> = (0..16)
        .map(|_| sample_logits(&logits, s, &mut rng_a))
        .collect();

    // Sequence A again — but now a second sequence B draws from the SAME thread between every
    // one of A's draws (the interleaved-scheduler shape).
    let a2 = RequestCtx::new(cfg(1.0, 42));
    let b = RequestCtx::new(cfg(1.5, 7));
    let mut rng_a2 = resolve_seed(Some(&a2), &scfg());
    let mut rng_b = resolve_seed(Some(&b), &scfg());
    let interleaved: Vec<u32> = (0..16)
        .map(|_| {
            let t = sample_logits(&logits, s, &mut rng_a2);
            let _ = sample_logits(&logits, s, &mut rng_b); // B steps in between
            t
        })
        .collect();

    assert_eq!(
        alone, interleaved,
        "a seeded sequence must draw the same tokens whether or not it shares the engine"
    );
}

/// Penalties are per-sequence state (their token history is), and a sequence that sets none must
/// stay on the untouched GPU-sampled hot path (`None`) even while another sequence has them on.
#[test]
fn penalties_are_per_sequence() {
    let def = infr_core::config::SamplingCfg::default();
    let plain = RequestCtx::new(RequestSampling::default());
    let penalized = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(1.5),
        ..Default::default()
    });
    assert!(Penalties::resolve(Some(&plain), &def).is_none());
    assert!(Penalties::resolve(Some(&penalized), &def).is_some());
    assert!(Penalties::resolve(None, &def).is_none());
}

/// Engine-wide `SamplingCfg` supplies `min_p` and penalties when no request overrides them, and
/// explicit request fields win over the engine defaults.
#[test]
fn sampling_cfg_supplies_min_p_and_penalties_under_request_overrides() {
    let cfg = infr_core::config::SamplingCfg {
        min_p: 0.08,
        repeat_penalty: 1.25,
        repeat_last_n: 16,
        frequency_penalty: 0.4,
        presence_penalty: 0.2,
        ..Default::default()
    };

    assert_eq!(Sampler::from_cfg(&cfg).min_p, 0.08);
    assert_eq!(Sampler::resolve(None, &cfg).min_p, 0.08);
    let override_min_p = RequestCtx::new(RequestSampling {
        min_p: Some(0.0),
        ..Default::default()
    });
    assert_eq!(Sampler::resolve(Some(&override_min_p), &cfg).min_p, 0.0);

    let mut from_cfg = Penalties::resolve(None, &cfg).expect("cfg penalties active");
    from_cfg.seed_prompt(&[1]);
    from_cfg.observe(1);
    let mut logits = vec![4.0, 4.0];
    from_cfg.apply(&mut logits);
    // Token 1: 4.0 / 1.25 - (0.2 + 0.4 * 1) = 3.2 - 0.6 = 2.6; token 0 untouched.
    assert!((logits[0] - 4.0).abs() < 1e-6);
    assert!((logits[1] - 2.6).abs() < 1e-5);

    let disable_penalties = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(1.0),
        frequency_penalty: Some(0.0),
        presence_penalty: Some(0.0),
        ..Default::default()
    });
    assert!(Penalties::resolve(Some(&disable_penalties), &cfg).is_none());
}

/// **Finding 1 — repeat penalty is per-DISTINCT-token, not per-occurrence.** llama.cpp's
/// `penalties` sampler divides a repeated token's positive logit by `repeat` exactly ONCE, no
/// matter how many times it appears in the window. Walking the raw `recent` deque (with duplicates)
/// would scale a token seen K times by `repeat^K`, and this fails under that bug.
#[test]
fn repeat_penalty_is_per_distinct_token_not_per_occurrence() {
    let ctx = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(64),
        ..Default::default()
    });
    let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("penalty active");
    for _ in 0..3 {
        p.observe(5); // id 5 appears THREE times in the window
    }
    p.observe(7); // id 7 once
    let mut logits = vec![0.0f32; 8];
    logits[5] = 8.0;
    logits[7] = 4.0;
    p.apply(&mut logits);
    // id 5 penalized ONCE: 8/2 = 4  (the per-occurrence bug would give 8 / 2^3 = 1).
    assert_eq!(logits[5], 4.0, "distinct id must be penalized exactly once");
    assert_eq!(logits[7], 2.0, "id seen once: 4/2 = 2");
}

/// `repeat_penalty` is seeded from the prompt, windowed to the trailing `repeat_last_n`
/// prompt tokens, and rolls out as generated tokens are observed.
#[test]
fn repeat_penalty_seeds_from_prompt_window_and_rolls_out() {
    let ctx = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(3),
        ..Default::default()
    });
    let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("penalty active");
    // Prompt has 5 tokens; window of 3 keeps only [2, 3, 4] (drops 0 and 1).
    p.seed_prompt(&[0, 1, 2, 3, 4]);

    // Step 0 (before any token is generated): 2, 3, 4 penalized; 0, 1, 5 untouched.
    let mut logits = vec![4.0, 4.0, 4.0, -4.0, 4.0, 4.0];
    p.apply(&mut logits);
    assert_eq!(logits, [4.0, 4.0, 2.0, -8.0, 2.0, 4.0]);

    // Generating token 5 rolls token 2 out of the 3-token window -> window is [3, 4, 5].
    p.observe(5);
    let mut logits = vec![4.0; 6];
    p.apply(&mut logits);
    assert_eq!(logits, [4.0, 4.0, 4.0, 2.0, 2.0, 2.0]);

    // Generating two more tokens rolls 3 and 4 out -> window is [5, 0, 1].
    p.observe(0);
    p.observe(1);
    let mut logits = vec![4.0; 6];
    p.apply(&mut logits);
    assert_eq!(logits, [2.0, 2.0, 4.0, 4.0, 4.0, 2.0]);
}

/// Prompt seeding affects only `repeat_penalty`; OpenAI `presence_penalty` and
/// `frequency_penalty` count generated tokens only, and stay unwindowed.
#[test]
fn presence_and_frequency_ignore_prompt_and_count_generated_tokens_only() {
    let ctx = RequestCtx::new(RequestSampling {
        presence_penalty: Some(1.0),
        frequency_penalty: Some(0.5),
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(2),
        ..Default::default()
    });
    let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("penalty active");
    // Prompt repeats token 1 and ends with token 2; window of 2 holds [1, 2].
    p.seed_prompt(&[0, 1, 1, 2]);

    // Step 0: only `repeat_penalty` fires on prompt window [1, 2]; presence/frequency do not.
    let mut logits = vec![8.0; 4];
    p.apply(&mut logits);
    assert_eq!(logits, [8.0, 4.0, 4.0, 8.0]);

    // Generate token 1, then two other tokens so token 1 rolls out of the 2-token repeat
    // window while staying in the unwindowed OpenAI presence/frequency counts.
    p.observe(1);
    let mut logits = vec![8.0; 4];
    p.apply(&mut logits);
    // Token 1: repeat (8/2 = 4) then presence+frequency (-(1.0 + 0.5*1) = -1.5) -> 2.5.
    // Token 2: still in prompt repeat window [2, 1], not generated -> 8/2 = 4.0.
    assert_eq!(logits, [8.0, 2.5, 4.0, 8.0]);

    p.observe(3);
    p.observe(3);
    // Repeat window is now [3, 3]; generated counts are {1: 1, 3: 2}.
    let mut logits = vec![8.0; 4];
    p.apply(&mut logits);
    // Token 1: out of repeat window, presence+frequency (1.0 + 0.5) -> 6.5.
    // Token 2: out of repeat window, never generated -> 8.0.
    // Token 3: repeat (8/2 = 4) then presence+frequency (-(1.0 + 0.5*2) = -2.0) -> 2.0.
    assert_eq!(logits, [8.0, 6.5, 8.0, 2.0]);
}

/// A generated id at or past the end of the logits row must be SKIPPED, not indexed. The trunk
/// row is full-vocab so this cannot fire there, but `apply` patches whatever slice it is given
/// (an lm-head slice, the MTP draft head's narrower vocab), and the raw `logits[t as usize]`
/// turned that into a panic in the middle of a live generation. Both penalty arms are checked:
/// the multiplicative repeat one and the additive presence/frequency one.
#[test]
fn penalties_skip_ids_past_the_end_of_the_logits_row() {
    let ctx = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(64),
        presence_penalty: Some(1.0),
        frequency_penalty: Some(0.5),
        ..Default::default()
    });
    let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("penalty active");
    p.observe(1); // in range
    p.observe(4); // exactly one past the end of a 4-wide row
    p.observe(9_999); // far past the end
    p.observe(u32::MAX); // and the id that would index past isize::MAX on a 32-bit host
    let mut logits = vec![0.0f32; 4];
    logits[1] = 8.0;
    p.apply(&mut logits); // must not panic
    // The in-range id still gets the full llama.cpp treatment: repeat (8/2 = 4) then
    // presence+frequency (-(1.0 + 0.5*1) = -1.5).
    assert_eq!(logits[1], 2.5, "in-range id must still be penalized");
    assert_eq!(logits[0], 0.0, "untouched ids stay untouched");
    assert_eq!(logits.len(), 4, "the row is not resized");
}

/// A request's `logit_bias` alone, as `infr serve` builds it.
fn biased(bias: Vec<(u32, f32)>) -> Penalties {
    let ctx = RequestCtx::new(RequestSampling {
        logit_bias: bias,
        ..Default::default()
    });
    Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("a logit_bias must take the host path")
}

/// The samplers the `logit_bias` tests draw with: greedy, the full-vocab paths (index order
/// at top_p 1, the sorted widening path below it) and the bounded top-k path, at temperatures
/// on both sides of 1.
fn bias_samplers() -> [Sampler; 5] {
    let s = |temp, top_k, top_p| Sampler {
        temp,
        top_k,
        top_p,
        min_p: 0.0,
    };
    [
        s(0.0, 0, 1.0),
        s(1.0, 0, 1.0),
        s(2.0, 0, 1.0),
        s(0.7, 0, 0.95),
        s(1.5, 4, 0.95),
    ]
}

/// A row whose raw argmax is token 3 and whose lowest logit is token 5.
const BIAS_ROW: [f32; 8] = [1.0, 2.0, 0.5, 6.0, 1.5, 0.0, 3.0, -1.0];

/// **`logit_bias` -100 bans and +100 forces, at every temperature.** Token 3 is the raw
/// argmax, so a bias that did not reach the row would draw it at once under greedy; banned, it
/// must never be drawn on any sampling path across many seeds. Token 5 is the least likely
/// token, and +100 must make it the only one ever drawn.
#[test]
fn logit_bias_bans_and_forces_on_every_sampling_path() {
    assert_eq!(
        argmax(&BIAS_ROW),
        3,
        "the banned token is not the raw argmax"
    );
    let mut banned = BIAS_ROW;
    biased(vec![(3, -100.0)]).apply(&mut banned);
    let mut forced = BIAS_ROW;
    biased(vec![(5, 100.0)]).apply(&mut forced);
    for s in bias_samplers() {
        for seed in 1..=2_000u64 {
            let mut rng = rngr::XorShift64::new(seed).state();
            let t = sample_logits(&banned, s, &mut rng);
            assert_ne!(t, 3, "{s:?} seed {seed}: drew the banned token");
            let t = sample_logits(&forced, s, &mut rng);
            assert_eq!(t, 5, "{s:?} seed {seed}: did not draw the forced token");
        }
    }
}

/// A uniform of exactly 0 on the index-order support (`top_k` 0, `top_p` 1) draws the most
/// likely token, not the lowest id with any mass. Token 0's mass here only fails to underflow
/// (it sits 100 below the top, a `logit_bias` ban); the first draw from state 1 is exactly 0.
#[test]
fn a_zero_draw_takes_the_most_likely_token_in_index_order() {
    assert_eq!(next_uniform(&mut 1), 0.0, "state 1 no longer draws 0");
    let row = [-95.0f32, 5.0, 4.0];
    let s = Sampler {
        temp: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    assert!(
        truncated_dist(&row, s)[0].1 > 0.0,
        "token 0's mass underflowed"
    );
    assert_eq!(sample_logits(&row, s, &mut 1), 1);
}

/// A uniform of exactly 0 on [`sample_from_dist`] matches [`sample_logits`]'s invariant: take
/// the most likely token rather than the lowest id with mass (e.g. a `logit_bias`-banned token on
/// `truncated_dist`'s index-order support) or a leading zero-mass entry, and never pick a
/// zero-mass token on any draw (including a float-rounding tail).
#[test]
fn sample_from_dist_zero_draw_takes_the_most_likely_nonzero_token() {
    assert_eq!(next_uniform(&mut 1), 0.0, "state 1 no longer draws 0");
    let row = [-95.0f32, 5.0, 4.0];
    let s = Sampler {
        temp: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    let dist = truncated_dist(&row, s);
    assert!(dist[0].1 > 0.0, "token 0's mass underflowed");
    assert_eq!(
        sample_from_dist(&dist, &mut 1),
        sample_logits(&row, s, &mut 1)
    );
    assert_eq!(sample_from_dist(&dist, &mut 1), 1);

    // Leading zero-probability tokens must never be selected when r == 0.0; pick the mode.
    let leading_zeros = [(0u32, 0.0f32), (1, 0.0), (2, 0.25), (3, 0.75)];
    assert_eq!(sample_from_dist(&leading_zeros, &mut 1), 3);

    let mode_middle = [(10u32, 0.0f32), (20, 0.8), (30, 0.2)];
    assert_eq!(sample_from_dist(&mode_middle, &mut 1), 20);

    // Trailing zero-probability token must never be selected when the CDF tail falls short of r.
    let trailing_zero = [(10u32, 0.0f32), (20, 0.5), (30, 0.49), (40, 0.0)];
    assert_eq!(sample_from_dist(&trailing_zero, &mut 1), 20);
    // Find a deterministic mixed state whose first draw exceeds 0.99 to exercise the tail fallback.
    let tail_state = (1u64..10_000)
        .map(|s| rngr::XorShift64::from_mixed(s).state())
        .find(|&st| {
            let mut rng = st;
            next_uniform(&mut rng) > 0.99
        })
        .expect("found a high-uniform state");
    assert_eq!(sample_from_dist(&trailing_zero, &mut { tail_state }), 30);
}

/// The backends that never read the request's sampler refuse the fields only the seam decode
/// applies, naming the field, and accept a request without them (`min_p: 0` included, and the
/// neutral penalties: zero presence and frequency, `repeat_penalty` of `1.0` or with a zero
/// `repeat_last_n` window).
#[test]
fn seam_only_fields_are_refused_by_name() {
    let r = |s: RequestSampling| s.refuse_seam_only_fields("test");
    assert_eq!(r(RequestSampling::default()), Ok(()));
    let zero = RequestSampling {
        min_p: Some(0.0),
        ..Default::default()
    };
    assert_eq!(r(zero), Ok(()));
    let min_p = RequestSampling {
        min_p: Some(0.1),
        ..Default::default()
    };
    assert_eq!(r(min_p).unwrap_err().param, "min_p");
    // Penalties the backend would drop silently. `repeat_penalty` with a zero window is
    // inactive (`penalties_active`), so it is accepted.
    for (s, param) in [
        (
            RequestSampling {
                presence_penalty: Some(0.5),
                ..Default::default()
            },
            "presence_penalty",
        ),
        (
            RequestSampling {
                frequency_penalty: Some(-0.5),
                ..Default::default()
            },
            "frequency_penalty",
        ),
        (
            RequestSampling {
                repeat_penalty: Some(1.1),
                ..Default::default()
            },
            "repeat_penalty",
        ),
    ] {
        assert_eq!(r(s).unwrap_err().param, param);
    }
    let inactive = RequestSampling {
        repeat_penalty: Some(1.1),
        repeat_last_n: Some(0),
        ..Default::default()
    };
    assert_eq!(r(inactive), Ok(()));
    let bias = RequestSampling {
        logit_bias: vec![(1, -100.0)],
        ..Default::default()
    };
    let e = r(bias).unwrap_err();
    assert_eq!(e.param, "logit_bias");
    assert_eq!(
        e.to_string(),
        "logit_bias is not supported by the test backend"
    );
}

/// A `logit_bias` alone sends the sequence to the host path (`resolve` is `Some`, which the
/// decode loop's GPU-sampling gates key on); an empty one does not.
#[test]
fn logit_bias_alone_patches_the_row_on_the_host() {
    let none = RequestCtx::new(RequestSampling {
        logit_bias: Vec::new(),
        ..Default::default()
    });
    assert!(Penalties::resolve(Some(&none), &infr_core::config::SamplingCfg::default()).is_none());
    let p = biased(vec![(1, 2.5)]);
    let mut row = vec![0.0f32; 4];
    p.apply(&mut row);
    assert_eq!(row, [0.0, 2.5, 0.0, 0.0]);
}

/// The bias goes on BEFORE the penalties, as llama.cpp's chain runs `logit_bias` ahead of
/// `penalties`; the order shows through the sign-aware repeat scale. Token 1 (logit 2, bias
/// +10, seen once, repeat 2, presence 0.5): (2 + 10) / 2 - 0.5 = 5.5, where penalties first
/// would give 2 / 2 - 0.5 + 10 = 10.5. A biased id past the end of the row is skipped, and a
/// masked token stays masked.
#[test]
fn logit_bias_applies_before_the_penalties() {
    let ctx = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(64),
        presence_penalty: Some(0.5),
        logit_bias: vec![(1, 10.0), (2, -100.0), (99, 5.0)],
        ..Default::default()
    });
    let mut p =
        Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default()).expect("active");
    p.observe(1);
    let mut row = vec![0.0f32, 2.0, f32::NEG_INFINITY, 4.0];
    p.apply(&mut row);
    assert_eq!(row, [0.0, 5.5, f32::NEG_INFINITY, 4.0]);
    // Saturated, not overflowed: a bias keeps a finite logit finite.
    let mut row = vec![f32::MAX];
    biased(vec![(0, 100.0)]).apply(&mut row);
    assert_eq!(row, [f32::MAX]);
}

/// The `min_p` row: max logit 3.0 (token 4). At `min_p` 0.3 llama.cpp keeps `l >= 3 + ln 0.3`
/// (= 1.796): tokens 4 (3.0), 5 (2.5) and 0 (2.0), whose probability ratios to the top are
/// e^0, e^-0.5 = 0.607 and e^-1 = 0.368; token 1 (2.0 below the top, ratio 0.135) and the rest
/// go.
const MIN_P_ROW: [f32; 6] = [2.0, 1.0, 0.0, -1.0, 3.0, 2.5];

/// The sorted support `truncated_dist` keeps for [`MIN_P_ROW`].
fn min_p_support(temp: f32, top_k: usize, top_p: f32, min_p: f32) -> Vec<(u32, f32)> {
    let mut d = truncated_dist(
        &MIN_P_ROW,
        Sampler {
            temp,
            top_k,
            top_p,
            min_p,
        },
    );
    d.sort_by_key(|&(i, _)| i);
    d
}

/// **`min_p` cuts what llama.cpp's rule cuts**, on every path `truncated_softmax` has (index
/// order at top_p 1, the sorted widening path, the bounded top-k path), and on the RAW logits:
/// at temperature 0.5 token 0's tempered ratio is e^-2 = 0.135, under 0.3, yet llama.cpp keeps
/// it because its temperature runs after min-p. At temperature 1 the kept three renormalize to
/// e^{-1, 0, -0.5} / (1 + e^-0.5 + e^-1) = 0.1863, 0.5065, 0.3072.
#[test]
fn min_p_cuts_what_llama_cpp_cuts() {
    for (temp, top_k, top_p) in [(1.0, 0, 1.0), (1.0, 0, 0.999), (1.0, 4, 1.0), (0.5, 0, 1.0)] {
        let ids: Vec<u32> = min_p_support(temp, top_k, top_p, 0.3)
            .iter()
            .map(|&(i, _)| i)
            .collect();
        assert_eq!(ids, [0, 4, 5], "temp {temp} top_k {top_k} top_p {top_p}");
    }
    let probs: Vec<f32> = min_p_support(1.0, 0, 1.0, 0.3)
        .iter()
        .map(|&(_, p)| p)
        .collect();
    for (got, want) in probs.iter().zip([0.186_323, 0.506_480, 0.307_196]) {
        assert!((got - want).abs() < 1e-5, "{probs:?}");
    }
    // min_p 1 keeps only the top token; the top token is kept at any min_p.
    let only: Vec<u32> = min_p_support(1.0, 0, 1.0, 1.0)
        .iter()
        .map(|&(i, _)| i)
        .collect();
    assert_eq!(only, [4]);
    for min_p in [1.5, 1e30, f32::INFINITY] {
        for (temp, top_k, top_p) in [(1.0, 0, 1.0), (1.0, 0, 0.999), (1.0, 4, 1.0)] {
            let ids: Vec<u32> = min_p_support(temp, top_k, top_p, min_p)
                .iter()
                .map(|&(i, _)| i)
                .collect();
            assert_eq!(ids, [4], "min_p {min_p} top_k {top_k} top_p {top_p}");
        }
    }
    // The shorter of the two prefixes wins: top_p 0.5 at temperature 1 is already {4, 5}.
    let both: Vec<u32> = min_p_support(1.0, 0, 0.5, 0.3)
        .iter()
        .map(|&(i, _)| i)
        .collect();
    assert_eq!(both, [4, 5]);
}

/// **A `min_p` above 1 still draws the top token**: `RequestSampling` is public, so the library
/// must not index an empty support (`top_k` 0 with `top_p` 1 takes the index-order path).
#[test]
fn a_min_p_above_one_samples_the_top_token() {
    for min_p in [1.5, f32::INFINITY] {
        let s = Sampler {
            temp: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p,
        };
        assert_eq!(sample_logits(&MIN_P_ROW, s, &mut 1), 4, "min_p {min_p}");
    }
}

/// A `min_p` that cuts no token leaves every path's support and probabilities bit-identical
/// to `min_p = 0`: the floor only truncates, it never touches a kept probability. (This does
/// not compare against the sampler before `min_p` existed; the `min_p = 0` path is pinned
/// against the full-sort reference by the tests above.)
#[test]
fn a_min_p_that_cuts_nothing_matches_min_p_zero_bit_for_bit() {
    for &n in &[7usize, 300, NUCLEUS_PROBE_K * 3] {
        let logits = seeded_logits(n, 77, 5.0, 0, false);
        for (temp, top_k, top_p) in [(0.8, 0, 1.0), (0.8, 0, 0.9), (1.2, 16, 0.95)] {
            let off = truncated_softmax(&logits, temp, top_k, top_p, 0.0);
            let tiny = truncated_softmax(&logits, temp, top_k, top_p, 1e-30);
            assert_eq!(
                off.0, tiny.0,
                "n {n} temp {temp} top_k {top_k} top_p {top_p}"
            );
            let bits = |v: &[f32]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&off.1), bits(&tiny.1));
        }
    }
}

/// A penalty only reorders tokens: an extreme (but accepted) `repeat_penalty` saturates a
/// finite logit instead of overflowing it to ±inf, and a masked `-inf` logit stays masked.
#[test]
fn penalties_keep_finite_logits_finite() {
    for repeat in [f32::MAX, f32::MIN_POSITIVE] {
        let ctx = RequestCtx::new(RequestSampling {
            repeat_penalty: Some(repeat),
            repeat_last_n: Some(64),
            frequency_penalty: Some(2.0),
            ..Default::default()
        });
        let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
            .expect("penalty active");
        for t in 0..3 {
            p.observe(t);
        }
        let mut logits = vec![-30.0f32, 30.0, f32::NEG_INFINITY, 1.0];
        p.apply(&mut logits);
        for (i, l) in logits[..2].iter().enumerate() {
            assert!(l.is_finite(), "repeat {repeat}: logit {i} became {l}");
        }
        assert_eq!(logits[2], f32::NEG_INFINITY, "repeat {repeat}: unmasked");
        assert_eq!(logits[3], 1.0, "repeat {repeat}: an unseen token moved");
    }
    // The additive penalties saturate as well: a frequency penalty no server request can
    // carry, in either direction, on a token seen twice.
    for frequency in [-1e38f32, 1e38] {
        let ctx = RequestCtx::new(RequestSampling {
            frequency_penalty: Some(frequency),
            ..Default::default()
        });
        let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
            .expect("penalty active");
        for t in [0, 0, 1, 1, 2] {
            p.observe(t);
        }
        let mut logits = vec![-3e38f32, 3e38, f32::NEG_INFINITY, 1.0];
        p.apply(&mut logits);
        for (i, l) in logits[..2].iter().enumerate() {
            assert!(l.is_finite(), "frequency {frequency}: logit {i} became {l}");
        }
        assert_eq!(
            logits[2],
            f32::NEG_INFINITY,
            "frequency {frequency}: unmasked"
        );
        assert_eq!(
            logits[3], 1.0,
            "frequency {frequency}: an unseen token moved"
        );
    }
}

/// An empty support is "can't happen" (a real vocab is never empty), so the two draw entry
/// points must at least AGREE about what "can't happen" does. They didn't: `sample_from_dist`
/// returned `0`, while `sample_logits` either panicked on `idx[idx.len() - 1]` (the sampled
/// path, whose heap came back empty) or silently returned `argmax`'s `0` (the greedy path) —
/// three behaviours across two functions and two arms. Now all three trip a `debug_assert!`
/// (loud here and in debug builds) and fall back to token `0` in release, so a caller that
/// mis-slices — the MTP speculative path builds its own per-position slices — gets a defined
/// answer instead of a killed request.
#[test]
fn empty_support_behaves_the_same_in_both_draw_paths() {
    // The three `catch_unwind`s below expect a panic in debug builds. No panic-hook fiddling to
    // hide their backtraces: `set_hook` is PROCESS-global and `cargo test` runs tests on
    // parallel threads, so silencing it here would also swallow the backtrace of any genuinely
    // failing test that happened to panic at the same moment. libtest already captures each
    // test's stderr and prints it only on failure, so the backtraces cost nothing anyway.
    let greedy = std::panic::catch_unwind(|| {
        let mut rng = 1u64;
        let s = Sampler {
            temp: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
        };
        sample_logits(&[], s, &mut rng)
    });
    let sampled = std::panic::catch_unwind(|| {
        let mut rng = 1u64;
        let s = Sampler {
            temp: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        sample_logits(&[], s, &mut rng)
    });
    let from_dist = std::panic::catch_unwind(|| {
        let mut rng = 1u64;
        sample_from_dist(&[], &mut rng)
    });

    if cfg!(debug_assertions) {
        // Debug: all three are loud. The greedy arm is the one that could pass silently.
        assert!(greedy.is_err(), "greedy arm must assert on an empty row");
        assert!(sampled.is_err(), "sampled arm must assert on an empty row");
        assert!(from_dist.is_err(), "empty distribution must assert");
    } else {
        // Release: all three take the sibling's total fallback, none of them panic.
        assert_eq!(greedy.ok(), Some(0));
        assert_eq!(sampled.ok(), Some(0));
        assert_eq!(from_dist.ok(), Some(0));
    }
}

/// **Finding 4 — adjacent seeds must produce distinct streams.** `seed | 1` would collapse `2k` and
/// `2k+1` onto the same odd xorshift state, so that seeds 2 and 3 draw identical tokens. Seeds go
/// through SplitMix64, a bijection, and only a mixed state of 0 is remapped, so adjacent seeds land
/// on different states.
#[test]
fn adjacent_seeds_produce_distinct_streams() {
    let logits: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
    let s = Sampler {
        temp: 1.0,
        top_k: 8,
        top_p: 0.95,
        min_p: 0.0,
    };
    let draw = |seed: u64| -> Vec<u32> {
        let ctx = RequestCtx::new(RequestSampling {
            temp: Some(1.0),
            seed: Some(seed),
            ..Default::default()
        });
        let mut rng = resolve_seed(Some(&ctx), &scfg());
        (0..16)
            .map(|_| sample_logits(&logits, s, &mut rng))
            .collect()
    };
    assert_ne!(
        draw(2),
        draw(3),
        "adjacent seeds must differ (`seed|1` would collapse 2 and 3 to one stream)"
    );
    // Seed 0 (xorshift's forbidden zero state) still works and stays deterministic.
    assert_eq!(draw(0), draw(0), "seed 0 must be usable and reproducible");
    assert_ne!(
        resolve_seed_of(0),
        0,
        "seed 0 must be remapped off the zero state"
    );

    // ── The PROCESS-config path (`INFR_SEED` / `--seed`), which the first fix MISSED ─────────
    // `resolve_seed` delegates its `None` (no per-request seed) arm to `seed_rng`, and `seed_rng`
    // kept its own `| 1` long after the per-request arm stopped collapsing. So a `run`/`bench`
    // invocation — which has no `RequestCtx` at all and rides exactly this arm — still drew the
    // same tokens for `--seed 2` and `--seed 3`. Drive the config path end to end, not just the
    // request path.
    let draw_cfg = |seed: u64| -> Vec<u32> {
        let cfg = infr_core::config::SamplingCfg {
            seed: Some(seed),
            ..Default::default()
        };
        let mut rng = resolve_seed(None, &cfg);
        (0..16)
            .map(|_| sample_logits(&logits, s, &mut rng))
            .collect()
    };
    assert_ne!(
        draw_cfg(2),
        draw_cfg(3),
        "adjacent PROCESS seeds must differ (`seed_rng`'s `| 1` collapsed 2 and 3)"
    );
    assert_eq!(draw_cfg(2), draw_cfg(2), "a pinned seed stays reproducible");
    // And the process path agrees with the request path for the same seed — one policy, one
    // helper, so `--seed 2` and a request's `"seed": 2` cannot diverge.
    assert_eq!(draw_cfg(2), draw(2), "both entry points share the remap");
}

fn resolve_seed_of(seed: u64) -> u64 {
    let ctx = RequestCtx::new(RequestSampling {
        seed: Some(seed),
        ..Default::default()
    });
    resolve_seed(Some(&ctx), &scfg())
}

/// The mix is SplitMix64 itself, not a near transcription: its output from state 0, and the
/// first five outputs Rosetta Code's "Pseudo-random numbers/Splitmix64" task publishes for
/// seed 1234567. Each output advances the state by the gamma, which `rngr::splitmix64` adds
/// itself.
#[test]
fn splitmix64_matches_its_published_outputs() {
    assert_eq!(rngr::splitmix64(0), 0xe220_a839_7b1d_cdaf);
    let published: [u64; 5] = [
        6457827717110365317,
        3203168211198807973,
        9817491932198370423,
        4593380528125082431,
        16408922859458223821,
    ];
    let mut state: u64 = 1234567;
    for (i, &want) in published.iter().enumerate() {
        assert_eq!(
            rngr::splitmix64(state),
            want,
            "output {i} from seed 1234567"
        );
        state = state.wrapping_add(rngr::GOLDEN_GAMMA);
    }
}

/// A small seed must not make the first draw 0, which picks the most likely token (both the
/// host sampler and the GPU `Op::Sample` read a `u` of 0 as the top of the CDF), and a sweep
/// over small seeds must not share its first draws. Checked through both seed entry points.
#[test]
fn a_small_seed_does_not_open_greedily() {
    const SMALL: u64 = 1023;
    const TENTHS: usize = 10;
    let paths = [
        ("resolve_seed", resolve_seed_of as fn(u64) -> u64),
        ("seed_rng", |s| {
            seed_rng(&infr_core::config::SamplingCfg {
                seed: Some(s),
                ..Default::default()
            })
        }),
    ];
    for (name, state_of) in paths {
        let first = |s: u64| next_uniform(&mut state_of(s));
        let mut per_tenth = [0usize; TENTHS];
        for s in 1..=SMALL {
            let u = first(s);
            assert_ne!(u, 0.0, "{name}: seed {s} opens greedily");
            per_tenth[(u * TENTHS as f32) as usize] += 1;
        }
        assert_ne!(first(u64::MAX), 0.0, "{name}: u64::MAX opens greedily");
        // A uniform spread puts a tenth of the seeds in each tenth of [0, 1); allow half that
        // either way.
        let (lo, hi) = (SMALL as usize / 20, SMALL as usize * 3 / 20);
        for (t, &n) in per_tenth.iter().enumerate() {
            assert!(
                (lo..=hi).contains(&n),
                "{name}: {n} of {SMALL} first draws in tenth {t}, want {lo}..={hi}: {per_tenth:?}"
            );
        }
    }
}

/// **Finding 5 (characterization) — the `top_k==0` heap/partial-select refactor must return the
/// SAME token as a full-vocab sort.** A pinned, distinct-logit vector across several seeds is
/// compared against that sort (`reference_full_sort` below). If the optimization ever changes the
/// sampled token this fails.
#[test]
fn top_k_zero_matches_reference_full_sort() {
    let logits: Vec<f32> = (0..300).map(|i| (i as f32) * 0.05).collect();
    let s = Sampler {
        temp: 0.8,
        top_k: 0,
        top_p: 0.9,
        min_p: 0.0,
    };
    for seed in [1u64, 2, 42, 12345, 99_999] {
        let mut rng = seed;
        let got = sample_logits(&logits, s, &mut rng);
        let mut rng_ref = seed;
        let want = reference_full_sort(&logits, s, &mut rng_ref);
        assert_eq!(
            got, want,
            "seed {seed}: top_k==0 refactor changed the sampled token"
        );
    }
}

/// **Finding 6 (characterization) — the `top_k>0` path (default sampling) must be byte-identical
/// after routing through the shared `truncated_softmax` helper.** Same oracle, with a real top-k.
#[test]
fn top_k_path_matches_reference_full_sort() {
    let logits: Vec<f32> = (0..300).map(|i| ((i as f32) * 0.031).sin() * 4.0).collect();
    let s = Sampler {
        temp: 0.7,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
    };
    for seed in [1u64, 2, 42, 12345, 99_999] {
        let mut rng = seed;
        let got = sample_logits(&logits, s, &mut rng);
        let mut rng_ref = seed;
        let want = reference_full_sort(&logits, s, &mut rng_ref);
        assert_eq!(
            got, want,
            "seed {seed}: top_k path drifted from the reference"
        );
    }
}

/// Full-sort oracle matching llama.cpp's order: top-k select, top-p cutoff on raw probabilities,
/// then temperature softmax and inverse-CDF draw over the kept prefix.
fn reference_full_sort(logits: &[f32], s: Sampler, rng: &mut u64) -> u32 {
    if s.temp <= 0.0 || s.top_k == 1 {
        return argmax(logits) as u32;
    }
    let n = logits.len();
    let k = if s.top_k == 0 { n } else { s.top_k.min(n) };
    let cmp = |a: &usize, b: &usize| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    let mut idx: Vec<usize> = (0..n).collect();
    if k < n {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    let maxl = logits[idx[0]];
    if s.top_p < 1.0 {
        let raw: Vec<f32> = idx.iter().map(|&i| math::exp(logits[i] - maxl)).collect();
        let sum_raw: f32 = raw.iter().sum();
        let mut cum = 0.0;
        let mut cutoff = idx.len();
        for (j, &r) in raw.iter().enumerate() {
            cum += r / sum_raw;
            if cum >= s.top_p {
                cutoff = j + 1;
                break;
            }
        }
        idx.truncate(cutoff);
    }
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| math::exp((logits[i] - maxl) / s.temp))
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let total: f32 = probs.iter().sum();
    let r = next_uniform(rng) * total;
    let mut acc = 0.0;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[j] as u32;
        }
    }
    idx[idx.len() - 1] as u32
}

/// Deterministic pseudo-random logits, generated from `seed` with the file's OWN xorshift step
/// ([`next_uniform`]) — no `rand` dependency, so every case below reproduces byte-for-byte on
/// every host and every rustc.
///
/// `grid` controls TIES: `0` leaves the raw draws (distinct with overwhelming probability),
/// anything else quantizes onto a coarse lattice so equal logits are common — see the tie
/// caveat on [`randomized_differential_against_reference_full_sort`]. `mask` sprinkles `-inf`
/// entries, the shape a grammar constraint or a logit bias produces (and a second, adversarial
/// source of ties, all of them at the very bottom of the order).
fn seeded_logits(n: usize, seed: u64, spread: f32, grid: u32, mask: bool) -> Vec<f32> {
    let mut rng = rngr::XorShift64::new(seed).state();
    (0..n)
        .map(|i| {
            let u = next_uniform(&mut rng); // drawn unconditionally: masking must not shift the stream
            if mask && n >= 8 && i % 3 == 1 {
                return f32::NEG_INFINITY;
            }
            let x = (u - 0.5) * 2.0 * spread;
            if grid == 0 {
                x
            } else {
                (x * grid as f32).round() / grid as f32
            }
        })
        .collect()
}

fn has_duplicate_logits(logits: &[f32]) -> bool {
    let mut v: Vec<f32> = logits.to_vec();
    v.sort_by(f32::total_cmp);
    v.windows(2).any(|w| w[0].total_cmp(&w[1]).is_eq())
}

/// **The randomized differential test for the bounded-nucleus rewrite.** Thousands of
/// (vocab size × temp × top_p × top_k × logit shape × seed) combinations, each asserted against
/// [`reference_full_sort`] — the byte-for-byte pre-refactor algorithm. The two pinned
/// characterization tests above cover two hand-picked rows; this covers the corners that
/// actually break a partial-selection rewrite: `n` below the probe size (1, 2, 7 — the clamp),
/// `n` far above it (4096), `top_p = 0.01` (a one-token nucleus), `-inf` masked rows, and heavy
/// ties.
///
/// `top_p = 1.0` with no top-k builds no order (see [`truncated_softmax`]), so the token a
/// uniform lands on legitimately differs from the reference's there. Those cases are checked
/// against [`assert_full_support`] instead: the same support and the same probability per
/// token, and the token drawn inside it. A `top_k` at or above `n` cuts nothing and takes the
/// same path; with a top-k that cuts, `top_p = 1.0` still gets the token check.
///
/// **Tie caveat — what is and is not asserted.** `reference_full_sort` sorts with
/// `sort_unstable_by`, whose order among EQUAL keys is unspecified. The sampler breaks ties by
/// ascending index, so on a row with duplicate logits the two implementations can legitimately
/// disagree about WHICH of two equal-logit tokens comes back. That disagreement is not a
/// defect and it is not papered over by dropping the tied cases (they are the ones most likely
/// to expose a real selection bug), so for rows that contain duplicates the assertion is
/// weakened to exactly what IS guaranteed: the returned token has the same LOGIT — hence the
/// same probability — as the reference's. That guarantee is tight, not hand-wavy: tied logits
/// produce bit-identical `probs`, so `cum`, the nucleus cutoff, `total`, and the index `j` the
/// draw lands on are all unchanged by tie order; only `idx[j]` can differ. Rows with distinct
/// logits (the common case, and every real logit row) get the full `assert_eq!` on the token id.
#[test]
fn randomized_differential_against_reference_full_sort() {
    let mut cases = 0usize;
    let mut tied_rows = 0usize;
    let mut tie_swaps = 0usize;
    let mut widened = 0usize;
    let mut full_rows = 0usize;
    for &n in &[1usize, 2, 7, 17, 64, 255, 1024, 4096] {
        for &seed in &[1u64, 7, 12_345] {
            for &temp in &[0.05f32, 0.6, 1.0, 2.5] {
                for &top_p in &[0.01f32, 0.3, 0.9, 1.0] {
                    for &(grid, mask, spread) in
                        &[(0u32, false, 6.0f32), (2, false, 6.0), (0, true, 3.0)]
                    {
                        // Cycle top_k so the untouched top-k arm rides along, but keep the
                        // rewritten `top_k == 0` arm the majority of the sweep.
                        let top_k = [0usize, 0, 0, 3, 20, 1][cases % 6];
                        let logits = seeded_logits(n, seed, spread, grid, mask);
                        let s = Sampler {
                            temp,
                            top_k,
                            top_p,
                            min_p: 0.0,
                        };
                        let mut rng = rngr::XorShift64::new(seed ^ 0xA5A5_5A5A).state();
                        let mut rng_ref = rng;
                        let got = sample_logits(&logits, s, &mut rng);
                        let want = reference_full_sort(&logits, s, &mut rng_ref);
                        let what = format!(
                            "n={n} seed={seed} temp={temp} top_p={top_p} top_k={top_k} grid={grid} mask={mask}"
                        );
                        assert_eq!(
                            rng, rng_ref,
                            "{what}: both paths must consume exactly one RNG draw"
                        );
                        if (top_k == 0 || top_k >= n) && top_p >= 1.0 {
                            // No order is built here, so the token a uniform lands on is not
                            // the reference's: compare the distribution instead, and check
                            // the draw came from it.
                            full_rows += 1;
                            let support = assert_full_support(&logits, temp, &what);
                            assert!(
                                support.contains(&(got as usize)),
                                "{what}: drew {got}, which has no probability"
                            );
                        } else if has_duplicate_logits(&logits) {
                            tied_rows += 1;
                            assert_eq!(
                                logits[got as usize].total_cmp(&logits[want as usize]),
                                std::cmp::Ordering::Equal,
                                "{what}: tied row, but the token drawn has a DIFFERENT logit"
                            );
                            if got != want {
                                tie_swaps += 1;
                            }
                        } else {
                            assert_eq!(got, want, "{what}: sampled token changed");
                        }
                        if top_k == 0
                            && top_p < 1.0
                            && truncated_softmax(&logits, temp, 0, top_p, 0.0).0.len()
                                > NUCLEUS_PROBE_K
                        {
                            widened += 1;
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases >= 200, "sweep must be broad: only {cases} cases");
    assert!(tied_rows > 0, "the tied-logit flavour never fired");
    assert!(
        widened > 0,
        "no case exceeded the {NUCLEUS_PROBE_K}-candidate probe — the widening path was never \
             exercised by this sweep"
    );
    assert!(full_rows > 0, "no case took the top_p >= 1 support");
    // Informational, not asserted either way: how often the index tiebreak picked a different
    // (equal-probability) token than the heap's arbitrary order would have.
    eprintln!(
        "{cases} cases, {tied_rows} tied rows, {tie_swaps} tie swaps, {widened} widened, \
             {full_rows} full support"
    );
}

/// The support oracle for the widening path: full sort, no bounded probe, no widening — but
/// otherwise arithmetically IDENTICAL to `truncated_softmax`'s `top_k == 0` arm (same
/// index-order raw sum for `top_p < 1`, same descending-with-index-tiebreak order, same tempered
/// normalization over the kept prefix), so the comparison below can be an exact `assert_eq!` on
/// both `idx` AND `probs`, not a tolerance.
fn reference_support(logits: &[f32], temp: f32, top_p: f32) -> (Vec<usize>, Vec<f32>) {
    let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b)));
    if top_p >= 1.0 {
        let sum: f32 = logits.iter().map(|&l| math::exp((l - maxl) / temp)).sum();
        let (mut idx, mut probs, mut cum) = (Vec::new(), Vec::new(), 0.0f32);
        for &i in &order {
            let p = math::exp((logits[i] - maxl) / temp) / sum;
            idx.push(i);
            probs.push(p);
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        return (idx, probs);
    }
    let sum_raw: f32 = logits.iter().map(|&l| math::exp(l - maxl)).sum();
    let (mut idx, mut cum) = (Vec::new(), 0.0f32);
    for &i in &order {
        idx.push(i);
        cum += math::exp(logits[i] - maxl) / sum_raw;
        if cum >= top_p {
            break;
        }
    }
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| math::exp((logits[i] - maxl) / temp))
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    (idx, probs)
}

/// What `truncated_softmax` must return for `top_k == 0` and `top_p >= 1`, checked without
/// assuming any order: every token with nonzero probability exactly once, each with exactly
/// the probability `reference_support` gives it (same `maxl`, same index-order `sum`, same
/// expression, so equality is exact), and no token without one. Returns the support.
///
/// Two independent views of "the same distribution": the definition (each token's own
/// probability, no order involved) and the sorted oracle. The oracle can stop a hair before
/// the end once its rounded cumulative sum reaches 1.0, so it is held to the tokens it keeps,
/// and the tokens it cut are held to carrying almost no mass.
fn assert_full_support(logits: &[f32], temp: f32, what: &str) -> std::collections::HashSet<usize> {
    let (idx, probs) = truncated_softmax(logits, temp, 0, 1.0, 0.0);
    assert_eq!(
        idx.len(),
        probs.len(),
        "{what}: idx and probs differ in length"
    );
    let got: std::collections::HashMap<usize, f32> =
        idx.iter().copied().zip(probs.iter().copied()).collect();
    assert_eq!(got.len(), idx.len(), "{what}: a token appears twice");

    let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&l| math::exp((l - maxl) / temp)).sum();
    for (i, &l) in logits.iter().enumerate() {
        let p = math::exp((l - maxl) / temp) / sum;
        if p > 0.0 {
            assert_eq!(
                got.get(&i),
                Some(&p),
                "{what}: token {i} has the wrong mass"
            );
        } else {
            assert!(!got.contains_key(&i), "{what}: token {i} has no mass");
        }
    }

    let (ridx, rprobs) = reference_support(logits, temp, 1.0);
    for (&i, &p) in ridx.iter().zip(&rprobs) {
        if p > 0.0 {
            assert_eq!(
                got.get(&i),
                Some(&p),
                "{what}: token {i} differs from the oracle"
            );
        }
    }
    // The rounding bound of an `n`-term sequential f32 sum: what the oracle's early stop and
    // the support's total can be off by without anything being wrong.
    let tol = (logits.len() as f32 * f32::EPSILON).max(1e-3);
    let kept: std::collections::HashSet<usize> = ridx.into_iter().collect();
    let cut: f32 = got
        .iter()
        .filter(|(i, _)| !kept.contains(i))
        .map(|(_, &p)| p)
        .sum();
    assert!(
        cut <= tol,
        "{what}: the oracle cut {cut} of mass, not rounding"
    );

    let mass: f32 = probs.iter().sum();
    assert!(
        (mass - 1.0).abs() <= tol,
        "{what}: support mass {mass} != 1"
    );
    got.into_keys().collect()
}

/// **The widening path, end to end.** A flat row at `top_p` near 1 needs nearly EVERY entry, so
/// the `NUCLEUS_PROBE_K` probe must widen (×`NUCLEUS_WIDEN`, then snap to `n`) rather than hand
/// back a truncated nucleus — silently truncating would drop mass the draw expects and, via
/// [`truncated_dist`], change MTP's speculative accept ratios. Rows are sized to land on both
/// sides of the probe and of one widening step, including exact-boundary sizes. `top_p = 1.0`
/// takes no order at all, so it is held to [`assert_full_support`] instead of the sorted oracle.
#[test]
fn nucleus_widening_reaches_the_full_vocab() {
    let mut saw_snap = false;
    let mut saw_widened = false;
    let mut saw_full_support = false;
    for &n in &[
        NUCLEUS_PROBE_K - 1,
        NUCLEUS_PROBE_K,
        NUCLEUS_PROBE_K + 1,
        NUCLEUS_PROBE_K * NUCLEUS_WIDEN + 1, // one widening step is not enough
        NUCLEUS_PROBE_K * 12 + 7,            // needs the snap-to-n step too
    ] {
        for &(temp, top_p) in &[(1.0f32, 1.0f32), (0.6, 0.999), (1.0, 0.9)] {
            // Perfectly flat: every token carries the same mass, so the nucleus is as deep as
            // `top_p` demands and nothing about the row lets the probe get lucky. And a random
            // row, where the widening lands mid-tail.
            let flat = vec![0.0f32; n];
            let rnd = seeded_logits(n, 99, 2.0, 0, false);
            for (shape, row) in [("flat", &flat), ("random", &rnd)] {
                let what = format!("{shape} n={n} temp={temp} top_p={top_p}");
                if top_p >= 1.0 {
                    let support = assert_full_support(row, temp, &what);
                    saw_full_support |= support.len() == n;
                    continue;
                }
                let got = truncated_softmax(row, temp, 0, top_p, 0.0);
                assert_eq!(
                    got,
                    reference_support(row, temp, top_p),
                    "{what}: bounded probe != full sort"
                );
                saw_widened |= got.0.len() > NUCLEUS_PROBE_K;
                // Past one widening step's worth, which at these sizes only `k = n` can hold.
                saw_snap |= got.0.len() > NUCLEUS_PROBE_K * NUCLEUS_WIDEN;
            }
        }
    }
    assert!(
        saw_widened,
        "no row exceeded the {NUCLEUS_PROBE_K}-candidate probe — widening untested"
    );
    assert!(
        saw_snap,
        "no row needed more than one widening step — the snap-to-n leg is untested"
    );
    assert!(
        saw_full_support,
        "no top_p = 1.0 row kept the WHOLE vocab — the full support is untested"
    );
}

/// The vocabulary size [`top_p_one_keeps_the_whole_distribution`]'s rows have: a real one.
const TOP_P_ONE_VOCAB: usize = 128_256;

/// **`top_p >= 1` with no top-k keeps the whole distribution, and gets it right**, on the row
/// `row` (named `shape`) at several temperatures. A support that dropped or duplicated a
/// token, kept a masked one, or normalized over anything but the full row fails
/// [`assert_full_support`]. Draws over many seeds must also land only on tokens with mass,
/// through both [`sample_logits`] and [`truncated_dist`]/[`sample_from_dist`].
///
/// That the fast path is FASTER is measured, not asserted (timing in a unit test is noise);
/// [`top_p_one_without_top_k_sorts_nothing`] asserts the mechanism that makes it so.
fn top_p_one_keeps_the_whole_distribution(shape: &str, row: &[f32]) {
    for &temp in &[0.05f32, 0.6, 1.0, 2.5] {
        let what = format!("{shape} temp={temp}");
        let support = assert_full_support(row, temp, &what);
        if shape == "masked" {
            assert!(
                support.iter().all(|&i| row[i].is_finite()),
                "{what}: a masked token is in the support"
            );
        }
        let s = Sampler {
            temp,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let dist = truncated_dist(row, s);
        assert_eq!(dist.len(), support.len(), "{what}: MTP support differs");
        let mut rng = rngr::XorShift64::new(0xC0FFEE).state();
        for _ in 0..64 {
            let t = sample_logits(row, s, &mut rng) as usize;
            assert!(support.contains(&t), "{what}: drew {t}, which has no mass");
            let t = sample_from_dist(&dist, &mut rng) as usize;
            assert!(
                support.contains(&t),
                "{what}: MTP drew {t}, which has no mass"
            );
        }
    }
}

/// [`top_p_one_keeps_the_whole_distribution`] on a large random row.
#[test]
fn top_p_one_without_top_k_keeps_a_random_distribution() {
    let row = seeded_logits(TOP_P_ONE_VOCAB, 5, 8.0, 0, false);
    top_p_one_keeps_the_whole_distribution("random", &row);
}

/// [`top_p_one_keeps_the_whole_distribution`] on a masked row, the shape a grammar leaves:
/// no masked token may be in the support.
#[test]
fn top_p_one_without_top_k_keeps_a_masked_distribution() {
    let row = seeded_logits(TOP_P_ONE_VOCAB, 6, 8.0, 0, true);
    top_p_one_keeps_the_whole_distribution("masked", &row);
}

/// [`top_p_one_keeps_the_whole_distribution`] on a heavily tied row.
#[test]
fn top_p_one_without_top_k_keeps_a_tied_distribution() {
    let row = seeded_logits(TOP_P_ONE_VOCAB, 7, 4.0, 2, false);
    top_p_one_keeps_the_whole_distribution("tied", &row);
}

/// [`top_p_one_keeps_the_whole_distribution`] on a flat row.
#[test]
fn top_p_one_without_top_k_keeps_a_flat_distribution() {
    top_p_one_keeps_the_whole_distribution("flat", &vec![0.0f32; TOP_P_ONE_VOCAB]);
}

/// **The mechanism: `top_p >= 1` with no top-k sorts nothing.** The widening loop would end in
/// a sort of all `n` entries; counted through `NUCLEUS_SORTED`. The `top_p < 1` row is the
/// control that shows the counter is live, and the non-finite rows show the degenerate cases
/// still take the sorted path they always did.
#[test]
fn top_p_one_without_top_k_sorts_nothing() {
    let sorted = |logits: &[f32], top_p: f32| {
        NUCLEUS_SORTED.with(|s| s.set(0));
        let _ = truncated_softmax(logits, 0.8, 0, top_p, 0.0);
        NUCLEUS_SORTED.with(std::cell::Cell::get)
    };
    let row = seeded_logits(NUCLEUS_PROBE_K * 16, 11, 2.0, 0, false);
    assert_eq!(sorted(&row, 1.0), 0, "top_p = 1.0 sorted the vocab");
    assert!(sorted(&row, 0.9) > 0, "the counter never moved");

    let mut nan = row.clone();
    nan[3] = f32::NAN;
    let all_masked = vec![f32::NEG_INFINITY; row.len()];
    for (what, r) in [("NaN", &nan), ("all -inf", &all_masked)] {
        assert!(sorted(r, 1.0) > 0, "{what} row left the sorted path");
        let (idx, probs) = truncated_softmax(r, 0.8, 0, 1.0, 0.0);
        assert_eq!(
            idx.len(),
            r.len(),
            "{what} row: the sorted path keeps every entry"
        );
        assert_eq!(idx.len(), probs.len());
    }
}

/// `truncated_dist` shares `truncated_softmax`, and it RENORMALIZES over the returned support —
/// so a support the rewrite got wrong would silently reweight MTP's speculative accept rule
/// (`spec_accept_stochastic`'s `p(x)/q(x)`) rather than fail loudly. Pin it directly: same
/// support as the oracle, and a proper distribution (sums to 1) over it.
#[test]
fn truncated_dist_support_matches_the_full_sort_oracle() {
    for &n in &[1usize, 7, 300, NUCLEUS_PROBE_K + 5, NUCLEUS_PROBE_K * 9] {
        for &(temp, top_p) in &[(0.6f32, 0.9f32), (0.8, 0.95), (1.0, 1.0), (0.6, 0.01)] {
            let logits = seeded_logits(n, 2_024, 5.0, 0, false);
            let s = Sampler {
                temp,
                top_k: 0,
                top_p,
                min_p: 0.0,
            };
            let got = truncated_dist(&logits, s);
            if top_p >= 1.0 {
                // No order here: the same tokens, each renormalized over the support's own
                // index-order total, which is what `truncated_dist` divides by.
                let what = format!("n={n} temp={temp} top_p={top_p}");
                let support = assert_full_support(&logits, temp, &what);
                let (idx, probs) = truncated_softmax(&logits, temp, 0, top_p, 0.0);
                let total: f32 = probs.iter().sum();
                let want: std::collections::HashMap<usize, f32> =
                    idx.into_iter().zip(probs).collect();
                assert_eq!(got.len(), support.len(), "{what}: MTP support drifted");
                for &(i, p) in &got {
                    assert_eq!(
                        Some(p),
                        want.get(&(i as usize)).map(|w| w / total),
                        "{what}: prob of {i} drifted"
                    );
                }
                continue;
            }
            let (want_idx, want_probs) = reference_support(&logits, temp, top_p);
            assert_eq!(
                got.iter().map(|&(i, _)| i as usize).collect::<Vec<_>>(),
                want_idx,
                "n={n} temp={temp} top_p={top_p}: MTP support drifted"
            );
            let total: f32 = want_probs.iter().sum();
            for (k, (&(_, p), &w)) in got.iter().zip(want_probs.iter()).enumerate() {
                assert_eq!(
                    p,
                    w / total,
                    "n={n} temp={temp} top_p={top_p}: prob {k} drifted"
                );
            }
            let mass: f32 = got.iter().map(|&(_, p)| p).sum();
            assert!(
                (mass - 1.0).abs() < 1e-3,
                "n={n} temp={temp} top_p={top_p}: renormalized mass {mass} != 1"
            );
        }
    }
}

/// The baton is mutually exclusive (only one sequence records on the GPU at a time) and FIFO
/// (a waiter cannot be starved). Mutual exclusion is the CORRECTNESS property — the Vulkan
/// command pool is externally synchronised.
#[test]
fn step_gate_is_mutually_exclusive_and_fifo() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let gate = std::sync::Arc::new(StepGate::new());
    let inside = std::sync::Arc::new(AtomicUsize::new(0));
    let max_seen = std::sync::Arc::new(AtomicUsize::new(0));
    let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));

    let mut hs = Vec::new();
    for id in 0..4 {
        let (gate, inside, max_seen, order) = (
            gate.clone(),
            inside.clone(),
            max_seen.clone(),
            order.clone(),
        );
        hs.push(std::thread::spawn(move || {
            for _ in 0..25 {
                let _pass = gate.enter();
                let n = inside.fetch_add(1, Ordering::SeqCst) + 1;
                max_seen.fetch_max(n, Ordering::SeqCst);
                order.lock().unwrap().push(id);
                std::thread::yield_now();
                inside.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(
        max_seen.load(Ordering::SeqCst),
        1,
        "two sequences were inside the gate at once — the GPU command pool would be racing"
    );
    assert_eq!(order.lock().unwrap().len(), 100);
}

/// The reference for a bounded `top_k`: the `k` highest logits, ties by ascending index, cut at
/// the `top_p` mass on raw probabilities, tempered softmax normalized over the kept prefix, and
/// then truncated at the `min_p` floor (which keeps at least one). Written apart from
/// `infr_core::sampling`, which the sampler calls.
fn reference_bounded_support(
    logits: &[f32],
    temp: f32,
    k: usize,
    top_p: f32,
    min_p: f32,
) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let min_logit = |maxl: f32| (min_p > 0.0).then(|| (maxl + math::ln(min_p)).min(maxl));
    let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
    let mut idx: Vec<usize> = (0..n).collect();
    idx.select_nth_unstable_by(k - 1, cmp);
    idx.truncate(k);
    idx.sort_unstable_by(cmp);
    let maxl = logits[idx[0]];
    if top_p < 1.0 {
        let mut raw: Vec<f32> = idx.iter().map(|&i| logits[i] - maxl).collect();
        math::exp_slice(&mut raw);
        let sum_raw: f32 = raw.iter().sum();
        let mut cum = 0.0;
        let mut cutoff = idx.len();
        for (j, &r) in raw.iter().enumerate() {
            cum += r / sum_raw;
            if cum >= top_p {
                cutoff = j + 1;
                break;
            }
        }
        idx.truncate(cutoff);
    }
    let mut probs: Vec<f32> = idx.iter().map(|&i| (logits[i] - maxl) / temp).collect();
    math::exp_slice(&mut probs);
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    if let Some(m) = min_logit(maxl) {
        let kept = idx.iter().take_while(|&&i| logits[i] >= m).count().max(1);
        idx.truncate(kept);
        probs.truncate(kept);
    }
    (idx, probs)
}

/// Owner spec test: on `[2.0, 0.0, 0.0]` with `temp = 0.6` and `top_p = 0.9`, raw probabilities
/// are ~0.787, 0.107, 0.107, so both the full-vocab arm (`top_k = 0`) and the bounded arm
/// (`top_k < n`) keep all three tokens in support and give token 0 probability ~0.933.
#[test]
fn top_p_cuts_raw_probabilities_before_temperature_in_both_arms() {
    let e0 = math::exp(2.0 / 0.6);
    let want0 = e0 / (e0 + 2.0);
    for (logits, top_k) in [
        (vec![2.0f32, 0.0, 0.0], 0usize),
        (vec![2.0f32, 0.0, 0.0, f32::NEG_INFINITY], 3usize),
    ] {
        let (idx, probs) = truncated_softmax(&logits, 0.6, top_k, 0.9, 0.0);
        assert_eq!(idx, [0, 1, 2], "top_k={top_k}");
        assert!(
            (probs[0] - want0).abs() < 1e-6,
            "top_k={top_k}: got {}, want {want0}",
            probs[0]
        );
        assert!(
            (probs[0] - 0.933_403_5).abs() < 1e-5,
            "top_k={top_k}: got {}",
            probs[0]
        );
        let dist = truncated_dist(
            &logits,
            Sampler {
                temp: 0.6,
                top_k,
                top_p: 0.9,
                min_p: 0.0,
            },
        );
        assert_eq!(dist.len(), 3, "top_k={top_k}");
        assert!(
            (dist[0].1 - want0).abs() < 1e-6,
            "top_k={top_k}: dist[0]={}, want {want0}",
            dist[0].1
        );
    }
}

/// The reference draw: the first token whose running mass reaches a uniform share of the total,
/// or the most probable one when the uniform is exactly 0.
fn reference_draw(idx: &[usize], probs: &[f32], rng: &mut u64) -> u32 {
    let total: f32 = probs.iter().sum();
    let r = next_uniform(rng) * total;
    if r == 0.0 {
        return idx[argmax(probs)] as u32;
    }
    let mut acc = 0.0;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return idx[j] as u32;
        }
    }
    idx[idx.len() - 1] as u32
}

/// Over a bounded and a full-vocabulary `top_k`, `sample_logits` returns the reference's token and
/// leaves the RNG where the reference leaves it. With the full vocabulary only the draw is compared:
/// the test takes its support there from [`truncated_softmax`], which the sampler itself uses, so
/// comparing the support would prove nothing.
#[test]
fn sample_logits_picks_and_draws_as_the_reference_does() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut compared = 0;
    for n in [2usize, 7, 64, 1000, 4096] {
        let distinct: Vec<f32> = (0..n)
            .map(|_| next_uniform(&mut seed) * 20.0 - 10.0)
            .collect();
        let tied: Vec<f32> = distinct.iter().map(|v| (v / 4.0).round()).collect();
        let mut masked = distinct.clone();
        masked
            .iter_mut()
            .step_by(3)
            .for_each(|v| *v = f32::NEG_INFINITY);
        let mut nan = distinct.clone();
        nan.iter_mut()
            .skip(1)
            .step_by(5)
            .for_each(|v| *v = f32::NAN);
        let mut inf = distinct.clone();
        inf[n / 2] = f32::INFINITY;
        for logits in [distinct, tied, masked, nan, inf] {
            for top_k in [0, 2, 20, 64, n - 1, n, n + 7] {
                if top_k == 1 {
                    continue; // greedy: draws nothing and never reaches the support
                }
                for temp in [0.05f32, 0.6, 5.0] {
                    for top_p in [0.0f32, 0.1, 0.95, 1.0, 1.5] {
                        for min_p in [0.0f32, 0.05, 0.9, 2.0] {
                            let s = Sampler {
                                temp,
                                top_k,
                                top_p,
                                min_p,
                            };
                            let (idx, probs) = if top_k != 0 && top_k < n {
                                reference_bounded_support(&logits, temp, top_k, top_p, min_p)
                            } else {
                                truncated_softmax(&logits, temp, top_k, top_p, min_p)
                            };
                            assert_eq!(
                                truncated_dist(&logits, s).len(),
                                idx.len(),
                                "n={n} k={top_k} t={temp} p={top_p} min_p={min_p}"
                            );
                            // State 1 draws exactly 0, the branch a chosen seed would miss.
                            for start in [1, seed] {
                                let mut rng = start;
                                let mut reference_rng = start;
                                for _ in 0..4 {
                                    assert_eq!(
                                        sample_logits(&logits, s, &mut rng),
                                        reference_draw(&idx, &probs, &mut reference_rng),
                                        "n={n} k={top_k} t={temp} p={top_p} min_p={min_p}"
                                    );
                                    assert_eq!(rng, reference_rng);
                                    compared += 1;
                                }
                            }
                            next_uniform(&mut seed);
                        }
                    }
                }
            }
        }
    }
    assert!(compared > 10_000, "only {compared} cases compared");
}

/// Duplicate tokens in the `repeat_penalty` window stay penalized (once) until their LAST copy
/// rolls out of `repeat_last_n`: popping an earlier copy while another remains in the window must
/// not drop the token from `repeat_counts`.
#[test]
fn repeat_penalty_duplicate_tokens_stay_penalized_until_last_copy_rolls_out() {
    let ctx = RequestCtx::new(RequestSampling {
        repeat_penalty: Some(2.0),
        repeat_last_n: Some(3),
        ..Default::default()
    });
    let mut p = Penalties::resolve(Some(&ctx), &infr_core::config::SamplingCfg::default())
        .expect("penalty active");
    // Prompt window of 3 holds [1, 2, 1]: token 1 has multiplicity 2, token 2 has multiplicity 1.
    p.seed_prompt(&[0, 1, 2, 1]);

    // Step 0: tokens 1 and 2 penalized once each; token 0 and 3 untouched.
    let mut logits = vec![4.0; 4];
    p.apply(&mut logits);
    assert_eq!(logits, [4.0, 2.0, 2.0, 4.0]);

    // Observing token 3 pops the FIRST copy of token 1 -> window is [2, 1, 3].
    // Token 1 still has a second copy in the window and must remain penalized once.
    p.observe(3);
    let mut logits = vec![4.0; 4];
    p.apply(&mut logits);
    assert_eq!(logits, [4.0, 2.0, 2.0, 2.0]);

    // Observing token 0 pops token 2 -> window is [1, 3, 0].
    // Token 2 is now out; token 1 is still in.
    p.observe(0);
    let mut logits = vec![4.0; 4];
    p.apply(&mut logits);
    assert_eq!(logits, [2.0, 2.0, 4.0, 2.0]);

    // Observing token 0 again pops the LAST copy of token 1 -> window is [3, 0, 0].
    // Token 1 is now out; token 0 has two copies and stays penalized once.
    p.observe(0);
    let mut logits = vec![4.0; 4];
    p.apply(&mut logits);
    assert_eq!(logits, [2.0, 4.0, 4.0, 2.0]);
}

/// Reusing thread-local scratch in `truncated_softmax`'s full-vocab (`k >= n`) arm across
/// shrinking and growing vocabulary lengths must never leak stale indices or values from an
/// earlier larger call.
#[test]
fn full_vocab_scratch_reuse_across_shrinking_and_growing_n() {
    let make_logits = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| {
                if i == n - 1 {
                    8.0
                } else if i == n / 2 {
                    7.5
                } else {
                    -2.0 + (i % 7) as f32 * 0.1
                }
            })
            .collect()
    };

    for top_p in [0.9f32, 1.0f32] {
        // Warm up with a large n (2048 > NUCLEUS_PROBE_K), shrink to 5, then grow to 4096.
        for n in [2048usize, 5, 4096, 3, 128] {
            let logits = make_logits(n);
            let (idx, probs) = truncated_softmax(&logits, 0.7, 0, top_p, 0.0);
            assert!(!idx.is_empty());
            assert_eq!(idx.len(), probs.len());
            for (&i, &p) in idx.iter().zip(&probs) {
                assert!(i < n, "stale index {i} >= {n} leaked from scratch");
                assert!(p.is_finite() && p >= 0.0);
            }
            if top_p < 1.0 {
                assert_eq!(idx[0], n - 1, "top token mismatch at n={n}");
                assert_eq!(idx[1], n / 2, "second token mismatch at n={n}");
            } else {
                assert!(idx.contains(&(n - 1)));
                assert!(idx.contains(&(n / 2)));
            }
        }
    }

    // Non-finite sum arm (`top_p >= 1.0`, all `-inf`) after a larger call must not leak indices.
    let big = make_logits(2048);
    let _ = truncated_softmax(&big, 1.0, 0, 1.0, 0.0);
    let all_neg_inf = vec![f32::NEG_INFINITY; 4];
    let (idx, probs) = truncated_softmax(&all_neg_inf, 1.0, 0, 1.0, 0.0);
    assert_eq!(idx, [0, 1, 2, 3]);
    assert_eq!(probs.len(), 4);
}
