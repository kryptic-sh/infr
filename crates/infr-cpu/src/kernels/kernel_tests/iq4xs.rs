//! `kernels/iq4xs.rs`'s tests.

use super::*;

/// Build well-conditioned IQ4_XS blocks: a small mixed-sign `ls` band around 32 (uniform weight
/// magnitude, no pathological dynamic range → little catastrophic cancellation) plus random
/// codes. Weights land at Q4_0 scale, so the int8-activation dot tracks the full-precision
/// reference within a tight rel tolerance (the fully-random builder makes weights up to ±120
/// with heavy cancellation, where int8 activation-quant noise legitimately dominates).
fn build_iq4xs_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 136];
    for b in 0..nb {
        let blk = &mut w[b * 136..b * 136 + 136];
        put_f16(&mut blk[0..2], d);
        let mut scales_h = 0u16;
        for ib in 0..8usize {
            let ls = 28 + (lcg(&mut seed) >> 40) % 9; // ls ∈ 28..36 → ls−32 ∈ [−4,4]
            let lo = (ls & 0xF) as u8;
            let hi = ((ls >> 4) & 3) as u8;
            blk[4 + ib / 2] |= lo << (4 * (ib % 2));
            scales_h |= (hi as u16) << (2 * ib);
        }
        blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
        for j in 0..128usize {
            blk[8 + j] = (lcg(&mut seed) >> 33) as u8;
        }
    }
    w
}

/// The SIMD dispatch (whatever tier this CPU has) must be BIT-IDENTICAL to the scalar oracle for
/// both the single-token and batch IQ4_XS kernels: the per-sub-block dot is an integer sum (no
/// rounding, order-free) and the `d·d8·isum` epilogue is shared, so every tier collapses to the
/// same bits. Falls through to the same scalar fn on non-x86, where the assertion is trivial.
#[test]
fn iq4xs_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_iq4xs_rand(nb, 0.05, 40);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 41 + r as u64)))
            .collect();
        // Single-token: SIMD dispatch vs scalar oracle.
        for (r, q8) in q8s.iter().enumerate() {
            let simd = vec_dot_iq4xs::<false>(&w, q8, in_f);
            let scalar = vec_dot_iq4xs_scalar(&w, q8, in_f);
            assert_eq!(
                simd.to_bits(),
                scalar.to_bits(),
                "iq4xs single in_f={in_f} row={r}: simd {simd}, scalar {scalar}"
            );
        }
        // Batch: SIMD dispatch vs scalar oracle.
        let mut simd_out = vec![0f32; m];
        vec_dot_iq4xs_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_iq4xs_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "iq4xs batch in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ4_XS kernel must track the FULL-PRECISION
/// codebook dequant (`d·(ls−32)·kv[code]`) · f32-activation reference. IQ4_XS weights are stored
/// exactly (no weight-quant loss), so vs the QUANTIZED activation the kernel sees, the only slack
/// is f32 accumulation order → tight 1e-3 (isolates integer-dot correctness, as the Q4_0 sibling
/// does). vs the full-precision activation, the looser 2e-2 absorbs the lossy int8 activation
/// quant. Covers single-row (m=1) and batch (m>1).
#[test]
fn iq4xs_matches_dequant_reference() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_iq4xs_wc(nb, 0.0006, 50);
        let wref = dequant_block(DType::Iq4Xs, &w).unwrap();
        // Sanity: reference actually spans both nibble halves / nonzero scales.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 51 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq4xs_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq4xs batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "iq4xs batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq4xs::<false>(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq4xs single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 2e-2,
                "iq4xs single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}
