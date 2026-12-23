use super::*;

// #1: `sample_token` must not panic when top_k == 0 (the "disable top-k" sentinel) and must
// return a valid in-range token. Regression for the `select_nth_unstable_by(k - 1)` underflow.
#[test]
fn sample_top_k_zero_no_panic() {
    let logits = [0.1f32, 3.0, 0.2, 2.0, 0.05];
    // top_k == 0 => no truncation. Greedy-ish draw (u≈0) should land on the argmax (index 1).
    let tok = sample_token(&logits, 0.0, 0, 1.0, 1.0);
    assert!((tok as usize) < logits.len(), "token {tok} out of range");
    assert_eq!(tok, 1, "u≈0 with full softmax picks the max-logit index");
    // u≈1 walks the CDF to the last (sorted) entry — still a valid index.
    let tok_hi = sample_token(&logits, 0.999_999, 0, 1.0, 1.0);
    assert!((tok_hi as usize) < logits.len());
}

/// Equal logits are taken in index order: a uniform draw walking the CDF of a flat row picks
/// the token whose index it lands on, with or without a top-k cut. Turns red if the order of
/// ties is left to the unstable sorts.
#[test]
fn sample_token_breaks_ties_by_index() {
    let logits = vec![0.5f32; 300];
    for (top_k, n) in [(0usize, 300usize), (40, 40)] {
        for j in 0..n {
            let u = (j as f32 + 0.5) / n as f32;
            assert_eq!(
                sample_token(&logits, u, top_k, 1.0, 1.0),
                j as u32,
                "top_k {top_k}"
            );
        }
    }
}

/// A NaN logit must not panic the sampler: its comparator once called NaN "equal" to
/// everything, which is not a total order, and the selection then panicked.
#[test]
fn sample_token_survives_nan_logits() {
    let mut rng = rngr::XorShift64::new(rngr::GOLDEN_GAMMA);
    for n in [600usize, 1590, 3000] {
        for every in [2usize, 3, 5] {
            let logits: Vec<f32> = (0..n)
                .map(|i| {
                    let x = rng.next_f32();
                    if i % every == 0 {
                        f32::NAN
                    } else {
                        x * 10.0
                    }
                })
                .collect();
            for k in [0usize, 1, 24, 40, 64] {
                assert!((sample_token(&logits, 0.5, k, 0.8, 0.95) as usize) < n);
            }
        }
    }
}

// #1: top_k == 0 (no truncation) and top_k == len must agree — both consider every logit.
#[test]
fn sample_top_k_zero_equals_full_k() {
    let logits = [1.0f32, 5.0, 2.0, 4.0, 3.0, 0.5];
    for &u in &[0.0f32, 0.25, 0.5, 0.75, 0.999] {
        let a = sample_token(&logits, u, 0, 0.8, 0.95);
        let b = sample_token(&logits, u, logits.len(), 0.8, 0.95);
        assert_eq!(a, b, "top_k==0 must match top_k==len at u={u}");
    }
}

// #1: a normal top_k >= 1 still truncates and returns a valid token (path unchanged).
#[test]
fn sample_top_k_truncates() {
    let logits = [0.0f32, 9.0, 1.0, 8.0, 2.0];
    let tok = sample_token(&logits, 0.0, 2, 1.0, 1.0);
    // Only indices {1,3} survive top_k=2; u≈0 picks the larger (index 1).
    assert_eq!(tok, 1);
}
