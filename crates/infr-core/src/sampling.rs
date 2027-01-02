//! The sampling arithmetic the samplers share. The bounded top-k core: the host sampler and the
//! CPU backend's `Op::Sample` call it, and the Vulkan sampler's test uses it as its host reference.
//! Each keeps its own other paths (greedy, full-vocabulary, `min_p`) around it. And one row of the
//! entropy-bound sample ([`crate::sampling::eb_sample_row`]), which `Op::EbSample` and
//! DiffusionGemma's host reduction both run.

use crate::math;

/// The `k` largest of `logits`, cut to the `top_p` (nucleus) prefix on raw probabilities, then
/// normalized under a temperature softmax over the kept prefix. Returns `(idx, probs)`, parallel
/// and descending by logit, ties by ascending index, with `probs` summing to about 1.
///
/// `k` must be in `1..=logits.len()`; the whole vocabulary is sorted when it equals the length.
/// `temp` is used as given, so a caller that can receive a non-positive one clamps it first.
///
/// # Panics
/// If `k` is not in `1..=logits.len()`, so also if `logits` is empty.
pub fn top_k_support(logits: &[f32], k: usize, temp: f32, top_p: f32) -> (Vec<usize>, Vec<f32>) {
    assert!(
        (1..=logits.len()).contains(&k),
        "top_k_support: k {k} is not in 1..={}",
        logits.len()
    );
    // `total_cmp`, not `partial_cmp` with an `Equal` fallback: that is not a total order once a
    // NaN is present, and `select_nth_unstable_by` / `sort_unstable_by` panic on one. On NaN-free
    // logits the two agree on every pair but `-0.0` / `+0.0`, which `total_cmp` orders. A NaN
    // logit does not panic but ranks first, so the probabilities come out NaN. Ties go to the
    // lower index: both sorts are unstable, so without it two equal logits could come back in
    // either order, and which one a given `u` picks would depend on the standard library's sort
    // rather than on the input.
    let cmp = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    if k < logits.len() {
        idx.select_nth_unstable_by(k - 1, cmp); // top-k at the front (unordered)
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp); // descending by logit
    let maxl = logits[idx[0]];
    // Nucleus cutoff on raw probabilities before applying temperature (matching llama.cpp).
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
    (idx, probs)
}

/// The CDF walk over a support's `probs` with the uniform draw `u` in `[0, 1)`, scaled by their
/// total so they are never renormalized. Returns `(position, r)`: the first position whose
/// cumulative mass reaches `r = u * total` (the last one if rounding leaves none), and `r`
/// itself, for a caller whose support is not sorted and treats `r == 0` separately.
///
/// # Panics
/// If `probs` is empty.
pub fn draw(probs: &[f32], u: f32) -> (usize, f32) {
    let total: f32 = probs.iter().sum();
    let r = u * total;
    let mut acc = 0.0;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return (j, r);
        }
    }
    (probs.len() - 1, r)
}

/// The per-row reduction [`eb_sample_row`] and the CPU backend's `Op::EbSample` stats outputs
/// share: `(argmax, m, Z)` of `softmax(row * temp_inv)`, where `m = max_v row[v] * temp_inv`,
/// `argmax` is the first `v` attaining it and `Z = sum_v exp(row[v] * temp_inv - m)`. Every sum
/// runs in f32 in index order, and `scratch` is left holding the exponentials `exp(z - m)` for
/// the entropy/CDF walk.
///
/// # Panics
/// If `scratch` and `row` differ in length, or `row` is empty.
pub fn eb_sample_row_stats(row: &[f32], temp_inv: f32, scratch: &mut [f32]) -> (u32, f32, f32) {
    assert_eq!(
        row.len(),
        scratch.len(),
        "eb_sample_row_stats: scratch length"
    );
    assert!(!row.is_empty(), "eb_sample_row_stats: empty row");
    let mut m = f32::NEG_INFINITY;
    let mut amax = 0u32;
    for (v, &raw) in row.iter().enumerate() {
        let z = raw * temp_inv;
        if z > m {
            m = z;
            amax = v as u32;
        }
    }
    for (v, &raw) in row.iter().enumerate() {
        scratch[v] = raw * temp_inv - m;
    }
    math::exp_slice(scratch);
    let mut z_sum = 0f32;
    for &e in scratch.iter() {
        z_sum += e;
    }
    (amax, m, z_sum)
}

/// One row of [`Op::EbSample`](crate::graph::Op::EbSample), the reference arithmetic: returns
/// `(argmax, entropy, sampled)` of `softmax(row * temp_inv)` with the uniform draw `u`. `scratch`
/// is working space as long as the row.
///
/// The argmax is the first maximum. Every sum runs in f32 in index order. The exponentials are
/// computed once, into `scratch`, and read by both the entropy and the CDF walk.
///
/// # Panics
/// If `scratch` and `row` differ in length, or `row` is empty.
pub fn eb_sample_row(row: &[f32], temp_inv: f32, u: f32, scratch: &mut [f32]) -> (u32, f32, u32) {
    let vocab = row.len();
    let (amax, _m, z_sum) = eb_sample_row_stats(row, temp_inv, scratch);
    let target = u * z_sum;
    let mut cum = 0f32;
    let mut h = 0f32;
    let mut sampled = (vocab - 1) as u32;
    let mut picked = false;
    for (v, &e) in scratch.iter().enumerate() {
        let p = e / z_sum;
        if p > 0.0 {
            h -= p * math::ln(p);
        }
        cum += e;
        if !picked && cum >= target {
            sampled = v as u32;
            picked = true;
        }
    }
    (amax, h, sampled)
}

#[cfg(test)]
#[path = "sampling_tests.rs"]
mod tests;
