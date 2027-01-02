//! The experimental sparse self-conditioning arithmetic (`Op::ExpSparseSoft`, the
//! `kernels.exp_sparse_sc` knob): one row of canvas logits reduced to its top-`K` probabilities
//! and the mass they leave out, so the soft-embedding is `soft = Σ_k p_k · E[idx_k]` over `K`
//! gathered embedding rows instead of the dense `[rows, vocab]` GEMM.

/// Top-`K` the sparse self-conditioning keeps, and the largest `k` an `Op::ExpSparseSoft` may
/// ask for (the Vulkan kernel's shared candidate arrays are sized for it).
pub const EXP_SPARSE_SC_K: u32 = 64;

/// The top-`K` kept for a model of `vocab` tokens: [`EXP_SPARSE_SC_K`], clamped to the
/// vocabulary (keeping every probability is the dense soft-embed, dropped mass zero).
pub fn sparse_sc_k(vocab: usize) -> usize {
    (EXP_SPARSE_SC_K as usize).min(vocab)
}

/// One row of [`Op::ExpSparseSoft`](crate::graph::Op::ExpSparseSoft): the `k` largest
/// `z = logits * temp_inv` (descending, ties to the lower index), their probabilities
/// `exp(z - m) / Z` under the FULL-row softmax, and the dropped mass
/// `dropped = max(0, 1 - Σ kept p)`.
///
/// The probabilities and the dropped mass are f32 in index order: `m = max_v z[v]`,
/// `e[v] = exp(z[v] - m)` (`crate::math::exp_slice`), `Z = Σ_v e[v]`, the same order
/// [`crate::sampling::eb_sample_row_stats`] uses. The dropped mass bounds the sparse soft-embed
/// error: `||sparse - dense|| ≤ dropped · max_v ||table[v]||` for any norm (triangle inequality,
/// `dropped` being the sum of the dropped probabilities).
///
/// # Panics
/// If `k` is not in `1..=row.len()`, so also if `row` is empty.
pub fn exp_sparse_sc_row(row: &[f32], temp_inv: f32, k: usize) -> (Vec<usize>, Vec<f32>, f32) {
    assert!(
        (1..=row.len()).contains(&k),
        "exp_sparse_sc_row: k {k} is not in 1..={}",
        row.len()
    );
    let mut z = vec![0f32; row.len()];
    let mut m = f32::NEG_INFINITY;
    for (zi, &raw) in z.iter_mut().zip(row) {
        let v = raw * temp_inv;
        *zi = v;
        if v > m {
            m = v;
        }
    }
    let mut e = z.clone();
    for ei in e.iter_mut() {
        *ei -= m;
    }
    crate::math::exp_slice(&mut e);
    let z_sum: f32 = e.iter().sum();
    let mut idx: Vec<usize> = (0..row.len()).collect();
    // Total order: descending by the scaled logit, ties to the lower index.
    let cmp = |a: &usize, b: &usize| z[*b].total_cmp(&z[*a]).then_with(|| a.cmp(b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    let probs: Vec<f32> = idx.iter().map(|&i| e[i] / z_sum).collect();
    let kept: f32 = probs.iter().sum();
    let dropped = (1.0 - kept).max(0.0);
    (idx, probs, dropped)
}

#[cfg(test)]
#[path = "sparse_sc_tests.rs"]
mod tests;
