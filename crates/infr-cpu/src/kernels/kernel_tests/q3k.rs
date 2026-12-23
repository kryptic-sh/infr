//! `kernels/q3k.rs`'s tests.

use super::*;

/// Inverse of `q3k_scales`'s aux bit-shuffle: pack 16 chosen 6-bit scale values (`dvals`) into the
/// 12-byte field so the kernel/`dequant_block` decode them back. Used only to place the scales in
/// a well-conditioned band; both the kernel and the reference share the forward shuffle, so this
/// need not be exact for correctness — but it IS the true inverse (verified against `q3k_scales`).
fn pack_q3k_scales(dvals: &[u8; 16]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for j in 0..4usize {
        s[j] = (dvals[j] & 0xF) | ((dvals[8 + j] & 0xF) << 4);
        s[4 + j] = (dvals[4 + j] & 0xF) | ((dvals[12 + j] & 0xF) << 4);
        s[8 + j] = ((dvals[j] >> 4) & 3)
            | (((dvals[4 + j] >> 4) & 3) << 2)
            | (((dvals[8 + j] >> 4) & 3) << 4)
            | (((dvals[12 + j] >> 4) & 3) << 6);
    }
    s
}

/// Build well-conditioned Q3_K blocks: a small mixed-sign scale band (`sc6 ∈ 28..36` → `sc6−32 ∈
/// [−4,4]`) with random `hmask`/`qs` codes. Weight is `d·(sc6−32)·(q3−4)`; the mixed-sign scale ×
/// signed offset code (`q3−4 ∈ [−4,3]`) gives the dot a robust magnitude (no pathological sign
/// cancellation), so the int8-activation result tracks the full-precision reference within the
/// loose tolerance — the bit-identity test, not this one, owns the full random scale range.
fn build_q3k_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 110, seed ^ 0x51D3);
    for b in 0..nb {
        let blk = &mut w[b * 110..b * 110 + 110];
        // hmask[0..32] and qs[32..96] stay random → codes 0..7.
        let mut dvals = [0u8; 16];
        for d6 in dvals.iter_mut() {
            *d6 = (28 + (lcg(&mut seed) >> 40) % 9) as u8; // sc6 ∈ 28..36
        }
        blk[96..108].copy_from_slice(&pack_q3k_scales(&dvals));
        put_f16(&mut blk[108..110], d);
    }
    w
}

/// The SIMD dispatch (whatever tier this CPU has) must be BIT-IDENTICAL to the scalar oracle for
/// both the single-token and batch Q3_K kernels: the per-sub-block dot is an integer sum (exact,
/// order-free) and the `d·d8·isum` epilogue is shared, so every tier collapses to the same bits.
/// Full-random scale/code/hmask range. Trivial on non-x86 (dispatch == scalar).
#[test]
fn q3k_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_q3k_rand(nb, 0.05, 70);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 71 + r as u64)))
            .collect();
        // Single-token: SIMD dispatch vs scalar oracle.
        for (r, q8) in q8s.iter().enumerate() {
            let simd = vec_dot_q3k::<false>(&w, q8, in_f);
            let scalar = vec_dot_q3k_scalar(&w, q8, in_f);
            assert_eq!(
                simd.to_bits(),
                scalar.to_bits(),
                "q3k single in_f={in_f} row={r}: simd {simd}, scalar {scalar}"
            );
        }
        // Batch: SIMD dispatch vs scalar oracle.
        let mut simd_out = vec![0f32; m];
        vec_dot_q3k_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q3k_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q3k batch in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation Q3_K kernel must track the full-precision
/// dequant (`d·(sc6−32)·(q3−4)`) · f32-activation reference. Q3_K weights are computed exactly by
/// the kernel (no weight-quant loss beyond what `dequant_block` also applies), so vs the QUANTIZED
/// activation the kernel sees the only slack is f32 accumulation order → tight 1e-3 (isolates
/// integer-dot correctness, as the Q2_K/IQ4_XS siblings do). vs the full-precision activation, the
/// looser 2e-2 absorbs the lossy int8 activation quant. Covers m=1 and m>1.
#[test]
fn q3k_matches_dequant_reference() {
    for in_f in [256usize, 512, 768] {
        let nb = in_f / 256;
        let w = build_q3k_wc(nb, 0.0006, 72);
        let wref = dequant_block(DType::Q3K, &w).unwrap();
        // Sanity: reference actually spans nonzero weights.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 73 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q3k_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "q3k batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "q3k batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_q3k::<false>(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "q3k single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 2e-2,
                "q3k single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}
