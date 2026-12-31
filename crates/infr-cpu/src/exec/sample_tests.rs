use super::*;
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorDesc};

// `sample_token` must not panic when top_k == 0 (the "disable top-k" sentinel) and must
// return a valid in-range token. Regression for the `select_nth_unstable_by(k - 1)` underflow.
#[test]
fn sample_top_k_zero_no_panic() {
    let logits = [0.1f32, 3.0, 0.2, 2.0, 0.05];
    // top_k == 0 => no truncation. Greedy-ish draw (u≈0) should land on the argmax (index 1).
    let tok = sample_token(&logits, 0.0, 0, 1.0, 1.0, 0.0);
    assert!((tok as usize) < logits.len(), "token {tok} out of range");
    assert_eq!(tok, 1, "u≈0 with full softmax picks the max-logit index");
    // u≈1 walks the CDF to the last (sorted) entry — still a valid index.
    let tok_hi = sample_token(&logits, 0.999_999, 0, 1.0, 1.0, 0.0);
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
                sample_token(&logits, u, top_k, 1.0, 1.0, 0.0),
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
                    if i % every == 0 { f32::NAN } else { x * 10.0 }
                })
                .collect();
            for k in [0usize, 1, 24, 40, 64] {
                assert!((sample_token(&logits, 0.5, k, 0.8, 0.95, 0.0) as usize) < n);
            }
        }
    }
}

// top_k == 0 (no truncation) and top_k == len must agree — both consider every logit.
#[test]
fn sample_top_k_zero_equals_full_k() {
    let logits = [1.0f32, 5.0, 2.0, 4.0, 3.0, 0.5];
    for &u in &[0.0f32, 0.25, 0.5, 0.75, 0.999] {
        let a = sample_token(&logits, u, 0, 0.8, 0.95, 0.0);
        let b = sample_token(&logits, u, logits.len(), 0.8, 0.95, 0.0);
        assert_eq!(a, b, "top_k==0 must match top_k==len at u={u}");
    }
}

// a normal top_k >= 1 still truncates and returns a valid token.
#[test]
fn sample_top_k_truncates() {
    let logits = [0.0f32, 9.0, 1.0, 8.0, 2.0];
    let tok = sample_token(&logits, 0.0, 2, 1.0, 1.0, 0.0);
    // Only indices {1,3} survive top_k=2; u≈0 picks the larger (index 1).
    assert_eq!(tok, 1);
}

// `top_p` cuts on raw probabilities before `temperature`: on `[2.0, 0.0, 0.0]` with `temp = 0.6`
// and `top_p = 0.9`, all three tokens survive the raw nucleus cut (token 0 is ~0.9334 after
// temperature), so `u = 0.95` picks token 1 rather than clamping to token 0.
#[test]
fn sample_token_cuts_top_p_before_temperature() {
    let logits = [2.0f32, 0.0, 0.0];
    assert_eq!(sample_token(&logits, 0.95, 0, 0.6, 0.9, 0.0), 1);
    assert_eq!(sample_token(&logits, 0.95, 3, 0.6, 0.9, 0.0), 1);
    assert_eq!(sample_token(&logits, 0.98, 3, 0.6, 0.9, 0.0), 2);
}

// `min_p` cuts on raw logits (`min(maxl + ln(min_p), maxl)`), always keeping the top token even
// when `min_p >= 1.0`.
#[test]
fn sample_token_applies_min_p() {
    let logits = [5.0f32, 4.0, 2.0, -1.0];
    // `min_p = 0.2`: `min_logit = 5.0 + ln(0.2) ≈ 3.39`, keeping only tokens 0 and 1.
    assert_eq!(sample_token(&logits, 0.99, 0, 1.0, 1.0, 0.2), 1);
    assert_eq!(sample_token(&logits, 0.99, 4, 1.0, 1.0, 0.2), 1);
    // `min_p >= 1.0`: only the top token survives.
    assert_eq!(sample_token(&logits, 0.99, 0, 1.0, 1.0, 1.0), 0);
    assert_eq!(sample_token(&logits, 0.99, 4, 1.0, 1.0, 2.0), 0);
}

/// The reference: DiffusionGemma's reduction of one canvas row written out on the host, giving
/// the row's argmax, its entropy and the token drawn at `u`.
fn host_eb_reduce(row: &[f32], temp_inv: f32, u: f32) -> (u32, f32, u32) {
    let vocab = row.len();
    let mut escratch = vec![0f32; vocab];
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
        escratch[v] = raw * temp_inv - m;
    }
    infr_core::math::exp_slice(&mut escratch);
    let mut z_sum = 0f32;
    for &e in escratch.iter() {
        z_sum += e;
    }
    let target = u * z_sum;
    let mut cum = 0f32;
    let mut h = 0f32;
    let mut sampled = (vocab - 1) as u32;
    let mut picked = false;
    for (v, &e) in escratch.iter().enumerate() {
        let p = e / z_sum;
        if p > 0.0 {
            h -= p * infr_core::math::ln(p);
        }
        cum += e;
        if !picked && cum >= target {
            sampled = v as u32;
            picked = true;
        }
    }
    (amax, h, sampled)
}

/// `Op::EbSample` gives, bit for bit, what [`host_eb_reduce`] gives each row:
/// random rows, a flat one, a tied one and one with an extreme value, over more rows than one.
#[test]
fn eb_sample_matches_a_host_reduction_bit_for_bit() {
    let (rows, n) = (7usize, 2049usize);
    let mut rng = rngr::XorShift64::new(rngr::GOLDEN_GAMMA);
    let mut logits: Vec<f32> = (0..rows * n).map(|_| rng.next_f32() * 16.0 - 8.0).collect();
    logits[n..2 * n].fill(0.25);
    logits[2 * n + 7] = 30.0;
    logits[2 * n + 1500] = 30.0;
    logits[3 * n + 2048] = 1000.0;
    let temp_inv = 1.7f32;
    let mut draws: Vec<f32> = (0..rows).map(|_| rng.next_f32()).collect();
    draws.push(temp_inv);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, n], DType::F32));
    let d = g.input(TensorDesc::new(vec![rows + 1], DType::F32));
    let [argmax, entropy, sampled] =
        [(); 3].map(|()| g.output(TensorDesc::new(vec![rows], DType::F32)));
    g.push(Op::EbSample {
        x,
        draws: d,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max: None,
        dst_z: None,
        rows: rows as u32,
        n: n as u32,
    });

    let be = CpuBackend::new();
    let buf = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = buf(bytemuck::cast_slice(&logits));
    let db = buf(bytemuck::cast_slice(&draws));
    let outs = [argmax, entropy, sampled].map(|id| (id, buf(&vec![0u8; rows * 4])));
    let mut binds = Bindings::new();
    binds.bind(x, xb.as_ref());
    binds.bind(d, db.as_ref());
    for (id, b) in &outs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    let [argmax, entropy, sampled] = outs.map(|(_, b)| {
        let mut bytes = vec![0u8; rows * 4];
        be.download(b.as_ref(), &mut bytes).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect::<Vec<_>>()
    });

    for r in 0..rows {
        let row = &logits[r * n..(r + 1) * n];
        let (amax, h, pick) = host_eb_reduce(row, temp_inv, draws[r]);
        assert_eq!(
            (argmax[r], entropy[r], sampled[r]),
            (amax, h.to_bits(), pick),
            "row {r}"
        );
    }
}
