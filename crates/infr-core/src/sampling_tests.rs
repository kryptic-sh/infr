use super::*;

/// Reference bounded sampler: top-k select (ties by ascending index), top-p cutoff on raw
/// probabilities, then temperature softmax and inverse-CDF draw over the kept prefix.
fn reference_sample(logits: &[f32], uu: f32, top_k: usize, temp: f32, top_p: f32) -> u32 {
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    if k < logits.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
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
    let total: f32 = probs.iter().sum();
    let r = uu * total;
    let mut tok = idx[idx.len() - 1] as u32;
    let mut acc = 0.0;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            tok = idx[j] as u32;
            break;
        }
    }
    tok
}

/// Rows with distinct values, exact ties, both zeros, masked entries and NaNs.
fn rows(rng: &mut rngr::XorShift64) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for n in [1usize, 2, 7, 64, 1000, 4096] {
        let distinct: Vec<f32> = (0..n).map(|_| rng.next_f32() * 20.0 - 10.0).collect();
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
        rows.extend([
            distinct,
            tied,
            masked,
            nan,
            inf,
            vec![0.0; n],
            vec![-0.0; n],
        ]);
    }
    rows
}

#[test]
fn the_shared_core_matches_the_reference_sampler() {
    let mut rng = rngr::XorShift64::new(0x2545_F491_4F6C_DD1D);
    let mut compared = 0;
    for logits in rows(&mut rng) {
        let n = logits.len();
        for top_k in [0, 1, 2, 20, 64, n - 1, n, n + 7] {
            for temp in [0.05f32, 0.6, 1.0, 5.0] {
                for top_p in [0.0f32, 0.1, 0.95, 1.0, 1.5] {
                    let us = [0.0, 0.5, 1.0 - f32::EPSILON, rng.next_f32(), rng.next_f32()];
                    for u in us {
                        let k = if top_k == 0 { n } else { top_k.min(n) };
                        let (idx, probs) = top_k_support(&logits, k, temp, top_p);
                        assert_eq!(idx.len(), probs.len());
                        let got = idx[draw(&probs, u).0] as u32;
                        let want = reference_sample(&logits, u, top_k, temp, top_p);
                        assert_eq!(got, want, "n={n} k={top_k} t={temp} p={top_p} u={u}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 10_000, "only {compared} cases compared");
}

/// Owner spec test: `top_p` cuts on raw probabilities before `temperature` scales the logits.
/// On `[2.0, 0.0, 0.0]` with `temp = 0.6` and `top_p = 0.9`, raw probabilities are ~0.787,
/// 0.107, 0.107 so all three tokens stay in support, and token 0 has probability ~0.933.
#[test]
fn top_p_cuts_raw_probabilities_before_temperature() {
    let logits = [2.0f32, 0.0, 0.0];
    let (idx, probs) = top_k_support(&logits, logits.len(), 0.6, 0.9);
    assert_eq!(idx, [0, 1, 2]);
    let e0 = math::exp(2.0 / 0.6);
    let want0 = e0 / (e0 + 2.0);
    assert!(
        (probs[0] - want0).abs() < 1e-6,
        "got {}, want {want0}",
        probs[0]
    );
    assert!((probs[0] - 0.933_403_5).abs() < 1e-5, "got {}", probs[0]);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "probs sum {sum}");
}

/// One row of the entropy-bound sample, checked against hand-computed values: the lowest of two
/// equal maxima is the argmax, a flat row's entropy is `ln n` and its draw `u` lands on the index
/// `ceil(u * n) - 1`, and a row with one extreme logit has no entropy and draws it.
#[test]
fn eb_sample_row_reads_argmax_entropy_and_draw_off_the_row() {
    let mut scratch = vec![0f32; 8];
    let tied = [0.0, 5.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(eb_sample_row(&tied, 1.0, 0.0, &mut scratch).0, 1);

    let flat = [0.25f32; 8];
    for k in 1..=8u32 {
        let (amax, h, sampled) = eb_sample_row(&flat, 2.0, k as f32 / 8.0, &mut scratch);
        assert_eq!(amax, 0);
        assert!((h - 8f32.ln()).abs() < 1e-6, "entropy {h}");
        assert_eq!(sampled, k - 1, "u = {k}/8");
    }

    let mut spike = [0.0f32; 8];
    spike[5] = 1000.0;
    assert_eq!(eb_sample_row(&spike, 1.0, 0.5, &mut scratch), (5, 0.0, 5));
}
