use super::{EXP_SPARSE_SC_K, exp_sparse_sc_row};

/// A deterministic pseudo-random row of `n` values in `[-spread, spread]` (an LCG over integers,
/// the same bits on every machine).
fn lcg_row(n: usize, seed: u64, spread: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * spread
        })
        .collect()
}

/// A deterministic `[vocab, ne]` embedding table.
fn synthetic_table(vocab: usize, ne: usize, seed: u64) -> Vec<f32> {
    lcg_row(vocab * ne, seed, 0.5)
}

/// The dense soft-embed computed in f64 from the full-row softmax: the value the sparse sum
/// approximates.
fn dense_soft(row: &[f32], temp_inv: f32, table: &[f32], ne: usize) -> Vec<f64> {
    let vocab = row.len();
    let z: Vec<f64> = row
        .iter()
        .map(|&x| f64::from(x) * f64::from(temp_inv))
        .collect();
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|&v| (v - m).exp()).collect();
    let sum: f64 = e.iter().sum();
    let mut soft = vec![0f64; ne];
    for v in 0..vocab {
        let p = e[v] / sum;
        for (d, &t) in soft.iter_mut().zip(&table[v * ne..(v + 1) * ne]) {
            *d += p * f64::from(t);
        }
    }
    soft
}

fn sparse_soft(row: &[f32], temp_inv: f32, k: usize, table: &[f32], ne: usize) -> (Vec<f64>, f64) {
    let (idx, probs, dropped) = exp_sparse_sc_row(row, temp_inv, k);
    let mut soft = vec![0f64; ne];
    for (&i, &p) in idx.iter().zip(&probs) {
        for (d, &t) in soft.iter_mut().zip(&table[i * ne..(i + 1) * ne]) {
            *d += f64::from(p) * f64::from(t);
        }
    }
    (soft, f64::from(dropped))
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The sparse soft-embed stays within `dropped · max row norm` of the dense one for every `k`
/// and temperature tried, and the drop is real (so the bound is not carried by an exact
/// zero-error case): at a small `k` the error is positive and still inside the bound.
#[test]
fn the_sparse_soft_embed_stays_within_the_reported_bound() {
    let (vocab, ne) = (512usize, 16usize);
    let table = synthetic_table(vocab, ne, 0x5eed);
    let max_row_norm = (0..vocab)
        .map(|v| {
            let row: Vec<f64> = table[v * ne..(v + 1) * ne]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            l2_norm(&row)
        })
        .fold(0f64, f64::max);
    let mut saw_real_drop = false;
    for seed in 1..=6u64 {
        let row = lcg_row(vocab, seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 4.0);
        for temp_inv in [0.5f32, 1.0, 2.5] {
            let dense = dense_soft(&row, temp_inv, &table, ne);
            for k in [1usize, 4, 16, EXP_SPARSE_SC_K as usize] {
                let (sparse, dropped) = sparse_soft(&row, temp_inv, k, &table, ne);
                let err: Vec<f64> = sparse.iter().zip(&dense).map(|(a, b)| a - b).collect();
                let bound = dropped * max_row_norm;
                assert!(
                    l2_norm(&err) <= bound + 1e-5,
                    "seed {seed} temp_inv {temp_inv} k {k}: error {} exceeds dropped {dropped} × \
                     max row norm {max_row_norm} = {bound}",
                    l2_norm(&err)
                );
                if k == 1 && dropped > 0.05 && l2_norm(&err) > 1e-4 {
                    saw_real_drop = true;
                }
            }
        }
    }
    assert!(
        saw_real_drop,
        "the fixture never dropped enough mass to exercise the bound"
    );
}

/// Keeping the whole vocabulary reproduces the dense soft-embed and drops nothing.
#[test]
fn the_full_vocabulary_keep_is_the_dense_softmax() {
    let (vocab, ne) = (128usize, 8usize);
    let table = synthetic_table(vocab, ne, 0xabc);
    let row = lcg_row(vocab, 7, 3.0);
    let dense = dense_soft(&row, 0.8, &table, ne);
    let (sparse, dropped) = sparse_soft(&row, 0.8, vocab, &table, ne);
    assert!(
        dropped <= 1e-6,
        "all probabilities kept drops nothing (dropped {dropped})"
    );
    let err: Vec<f64> = sparse.iter().zip(&dense).map(|(a, b)| a - b).collect();
    assert!(l2_norm(&err) < 1e-4, "error {}", l2_norm(&err));
}

/// The kept probabilities are the `k` largest of the full-row softmax, descending, and sum to
/// `1 - dropped` (up to f32 rounding).
#[test]
fn the_kept_probabilities_are_the_k_largest_and_sum_to_the_kept_mass() {
    let row = lcg_row(300, 99, 5.0);
    let temp_inv = 1.7f32;
    let mut full: Vec<f32> = {
        let m = row
            .iter()
            .map(|&x| x * temp_inv)
            .fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|&x| (x * temp_inv - m).exp()).collect();
        let sum: f32 = e.iter().sum();
        e.iter().map(|&v| v / sum).collect()
    };
    full.sort_by(|a, b| b.total_cmp(a));
    let (idx, probs, dropped) = exp_sparse_sc_row(&row, temp_inv, 12);
    assert_eq!(idx.len(), 12);
    for j in 0..probs.len() {
        assert!(
            (probs[j] - full[j]).abs() <= 1e-6 * full[j].max(1e-12),
            "rank {j}: kept {} vs full {}",
            probs[j],
            full[j]
        );
        if j > 0 {
            assert!(probs[j - 1] >= probs[j], "probabilities are descending");
        }
    }
    let kept: f32 = probs.iter().sum();
    assert!(
        (dropped - (1.0 - kept)).abs() <= 1e-6,
        "dropped {dropped} is 1 - kept {kept}"
    );
    assert!(dropped > 0.0, "12 of 300 tokens must drop some mass");
}

/// A tie in the scaled logit goes to the lower index.
#[test]
fn ties_break_to_the_lower_index() {
    let row = [1.0f32, 3.0, 3.0, 2.0, 3.0];
    let (idx, _, _) = exp_sparse_sc_row(&row, 1.0, 2);
    assert_eq!(idx, vec![1, 2]);
    let (idx, _, _) = exp_sparse_sc_row(&row, 1.0, 5);
    assert_eq!(idx, vec![1, 2, 4, 3, 0]);
}
