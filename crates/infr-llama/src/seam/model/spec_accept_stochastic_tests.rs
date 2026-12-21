use super::{residual_dist, spec_accept_stochastic};

#[test]
#[should_panic(expected = "p_dists[i] is empty")]
fn empty_target_distribution_panics_not_token_zero() {
    // Degenerate caller contract violation: p_dists[0] is EMPTY. Then p_x == 0 ⇒ ratio 0 ⇒ the
    // coin always rejects; the residual is empty (no p mass); and p_dists[0] has no top choice.
    // The old fallback silently returned token id 0 — now it must panic with a clear message
    // instead of emitting a possibly-invalid token.
    let cand = [5u32];
    let q_dists = vec![vec![(5u32, 1.0f32)]];
    let p_dists = vec![vec![], vec![(10u32, 1.0f32)]]; // len == cand.len() + 1
    let mut rng = 1u64;
    let _ = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
}

#[test]
fn identical_p_q_always_accepts() {
    // q == p everywhere ⇒ the ratio is exactly 1 at every position, so `u < 1` always holds
    // (next_uniform draws are in [0,1)) ⇒ every candidate is accepted, every seed.
    let dist = vec![(10u32, 0.5f32), (11, 0.3), (12, 0.2)];
    let cand = [10u32, 11, 12];
    let q_dists = vec![dist.clone(), dist.clone(), dist.clone()];
    let p_dists = vec![dist.clone(), dist.clone(), dist.clone(), dist.clone()];
    for seed in 1..50u64 {
        let mut rng = seed | 1;
        let (accepted, next) = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
        assert_eq!(accepted, cand.len(), "seed {seed}: expected full accept");
        // The bonus token must come from the (only nonzero-mass) support of p_dists[3].
        assert!(dist.iter().any(|&(id, _)| id == next));
    }
}

#[test]
fn zero_target_prob_always_rejects() {
    // The drafted token (99) has zero probability under the target's truncated distribution
    // (it isn't in p_dist's support at all) ⇒ ratio == 0 ⇒ always rejected regardless of the
    // coin draw, and the residual must be resampled (never token 99 itself).
    let q_dist = vec![(99u32, 1.0f32)]; // draft head is CERTAIN of a token the target rejects
    let p_dist = vec![(10u32, 0.6f32), (11, 0.4)]; // target never puts mass on 99
    let cand = [99u32];
    let q_dists = vec![q_dist];
    let p_dists = vec![p_dist.clone(), p_dist.clone()];
    for seed in 1..50u64 {
        let mut rng = seed | 1;
        let (accepted, next) = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng);
        assert_eq!(accepted, 0, "seed {seed}: p(x)=0 must always reject");
        assert_ne!(
            next, 99,
            "seed {seed}: rejected token must not be re-emitted"
        );
        assert!(p_dist.iter().any(|&(id, _)| id == next));
    }
}

#[test]
fn residual_normalizes_and_is_nonnegative() {
    // p has mass q doesn't (10, 12); q has mass p doesn't (99, ignored); both have 11 with
    // q's share larger than p's (clamps to 0 there).
    let p = vec![(10u32, 0.5f32), (11, 0.2), (12, 0.3)];
    let q = vec![(11u32, 0.9f32), (99, 0.1)];
    let r = residual_dist(&p, &q);
    // Only p's support can appear; 11's residual (0.2 - 0.9 clamped to 0) must be dropped.
    assert!(r.iter().all(|&(id, _)| id == 10 || id == 12));
    assert!(!r.iter().any(|&(id, _)| id == 11));
    assert!(r.iter().all(|&(_, p)| p >= 0.0));
    let sum: f32 = r.iter().map(|&(_, p)| p).sum();
    assert!(
        (sum - 1.0).abs() < 1e-6,
        "residual must renormalize to 1, got {sum}"
    );
}

#[test]
fn residual_empty_when_q_dominates_p_everywhere() {
    // q >= p pointwise on p's whole support ⇒ every residual clamps to 0 ⇒ empty.
    let p = vec![(10u32, 0.3f32), (11, 0.3)];
    let q = vec![(10u32, 0.5f32), (11, 0.5)];
    assert!(residual_dist(&p, &q).is_empty());
}

#[test]
fn deterministic_given_fixed_seed() {
    let q_dist = vec![(5u32, 1.0f32)];
    let p_dist = vec![(5u32, 0.4f32), (6, 0.6)];
    let cand = [5u32];
    let q_dists = vec![q_dist];
    let p_dists = vec![p_dist.clone(), p_dist];
    // A fixed, non-env-dependent seed (not `sampling::seed_rng()`, which falls back to a
    // wall-clock seed and would make this test flaky under parallel `cargo test`). Any NONZERO
    // value will do — zero is xorshift64's forbidden fixed point (see `rngr::XorShift64::new`).
    let mut rng_a = 1u64;
    let mut rng_b = 1u64;
    let a = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng_a);
    let b = spec_accept_stochastic(&cand, &q_dists, &p_dists, &mut rng_b);
    assert_eq!(a, b, "same seed must reproduce the same accept decision");
    assert_eq!(rng_a, rng_b, "same seed must reproduce the same rng stream");
}
