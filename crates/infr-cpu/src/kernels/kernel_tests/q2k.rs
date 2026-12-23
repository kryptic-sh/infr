//! `kernels/q2k.rs`'s tests.

use super::*;

/// Build well-conditioned Q2_K blocks: ZERO-CENTERED weights, the same trick that makes the
/// Q4_0 sibling's `d·(q−8)` robust. With `dmin = d`, `scale ∈ {2,4}` and `min = 1.5·scale`,
/// the weight is `d·scale·q2 − d·min = d·scale·(q2 − 1.5)` — zero-mean over q2 ∈ {0,1,2,3}. That
/// gives the dot a robust magnitude (no pathological sign cancellation), so the int8-activation
/// result tracks the full-precision reference within the loose rel tolerance. Codes (`qs`) stay
/// random (0–3); fully-random scales/mins (mostly-positive weights) make the dot small and the
/// loose bound flaky, which is why the bit-identity test — not this one — owns the full range.
fn build_q2k_wc(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 84, seed ^ 0x9E37);
    let mut s = seed;
    for b in 0..nb {
        let blk = &mut w[b * 84..b * 84 + 84];
        for scale_min in &mut blk[..16] {
            let scale = 2 + 2 * ((lcg(&mut s) >> 40) % 2); // {2, 4}
            let minv = scale * 3 / 2; // {3, 6} = 1.5·scale → zero-mean weight
            *scale_min = (scale | (minv << 4)) as u8;
        }
        // qs[16..80] stays random → codes 0..3.
        put_f16(&mut blk[80..82], d); // d
        put_f16(&mut blk[82..84], d); // dmin = d (required for the zero-centering algebra)
    }
    w
}

/// The SIMD dispatch (whatever tier this CPU has) must be BIT-IDENTICAL to the scalar oracle for
/// both the single-token and batch Q2_K kernels: the per-sub-block dot is an integer sum (exact,
/// order-free) and the `q8.d·(d·sd − dmin·sm)` epilogue is shared, so every tier collapses to the
/// same bits. Full-random scale/min/code range. Trivial on non-x86 (dispatch == scalar).
#[test]
fn q2k_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_q2k_rand(nb, 0.05, 0.015, 60);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 61 + r as u64)))
            .collect();
        // Single-token: SIMD dispatch vs scalar oracle.
        for (r, q8) in q8s.iter().enumerate() {
            let simd = vec_dot_q2k::<false>(&w, q8, in_f);
            let scalar = vec_dot_q2k_scalar(&w, q8, in_f);
            assert_eq!(
                simd.to_bits(),
                scalar.to_bits(),
                "q2k single in_f={in_f} row={r}: simd {simd}, scalar {scalar}"
            );
        }
        // Batch: SIMD dispatch vs scalar oracle.
        let mut simd_out = vec![0f32; m];
        vec_dot_q2k_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q2k_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q2k batch in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation Q2_K kernel must track the full-precision
/// affine dequant (`d·scale·q2 − dmin·min`) · f32-activation reference. Q2_K weights are computed
/// exactly by the kernel (no weight-quant loss beyond what `dequant_block` also applies), so vs
/// the QUANTIZED activation the kernel sees the only slack is f32 accumulation order → tight 1e-3
/// (isolates integer-dot correctness, as the Q4_0/IQ4_XS siblings do). vs the full-precision
/// activation, the looser 2e-2 absorbs the lossy int8 activation quant. Covers m=1 and m>1.
#[test]
fn q2k_matches_dequant_reference() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_q2k_wc(nb, 0.05, 62);
        let wref = dequant_block(DType::Q2K, &w).unwrap();
        // Sanity: reference actually spans nonzero weights.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 63 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q2k_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "q2k batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "q2k batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_q2k::<false>(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "q2k single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 2e-2,
                "q2k single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}
