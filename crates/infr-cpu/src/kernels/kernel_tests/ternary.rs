//! `kernels/ternary.rs`'s tests.

use super::*;

/// SIMD (VNNI/AVX2 on x86_64, NEON on aarch64) must match the Q2_0-codec scalar oracle within the
/// cross-block `f32` summation tolerance on x86_64 (and bit-for-bit on non-x86_64), at both block
/// sizes (`Q2_0`'s 64 and `PQ2_0`'s 128), while batch (`m>1`) and single-row (`m=1`) SIMD outputs
/// stay bit-identical. Covers a single block, 256-aligned rows, and rows that are not (704 =
/// 11×64, 640 = 5×128); full-random qs so all four 2-bit codes appear (asserted).
#[test]
fn q2_0_simd_matches_scalar_and_batch_matches_single() {
    q2_0_codec_simd_matches_scalar::<64>(&[64, 256, 704], 200);
    q2_0_codec_simd_matches_scalar::<128>(&[128, 256, 640], 220);
}

fn q2_0_codec_simd_matches_scalar<const QK: usize>(in_fs: &[usize], seed: u64) {
    let bpb = q2_0_block_bytes(QK);
    for &in_f in in_fs {
        let nb = in_f / QK;
        let m = 5usize;
        let mut w = det_bytes(nb * bpb, seed);
        for k in 0..nb {
            put_f16(&mut w[k * bpb..k * bpb + 2], 0.02);
        }
        // All four 2-bit code values must be present (exercises q ∈ {0,1,2,3} decode).
        let mut seen = [false; 4];
        for b in 0..nb {
            let qs = &w[b * bpb + 2..b * bpb + bpb];
            for j in 0..QK {
                seen[((qs[j / 4] >> ((j % 4) * 2)) & 3) as usize] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "QK={QK} in_f={in_f}: not all four codes present"
        );
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, seed + 1 + r as u64)))
            .collect();
        // Pre-fill outputs with NaN so the test proves the kernels overwrite rather than
        // accumulate onto caller garbage.
        let mut simd_out = vec![f32::NAN; m];
        vec_dot_q2_0_batch::<false, QK>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![f32::NAN; m];
        vec_dot_q2_0_batch_scalar::<QK>(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            if cfg!(target_arch = "x86_64") {
                let bound = (scalar_out[r].abs() * 1e-4).max(1e-4);
                assert!(
                    (simd_out[r] - scalar_out[r]).abs() <= bound,
                    "QK={QK} batch in_f={in_f} row={r}: simd {}, scalar {}",
                    simd_out[r],
                    scalar_out[r]
                );
            } else {
                assert_eq!(
                    simd_out[r].to_bits(),
                    scalar_out[r].to_bits(),
                    "QK={QK} batch in_f={in_f} row={r}: simd {}, scalar {}",
                    simd_out[r],
                    scalar_out[r]
                );
            }
        }
        // Single-row (m=1) dispatch must agree with batch bit-for-bit.
        for r in 0..m {
            let mut one = [f32::NAN; 1];
            vec_dot_q2_0_batch::<false, QK>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                simd_out[r].to_bits(),
                "QK={QK} single vs batch in_f={in_f} row={r}"
            );
        }
        // Empty batch (m=0) must be a clean no-op.
        vec_dot_q2_0_batch::<false, QK>(&w, &[], in_f, &mut []);
        vec_dot_q2_0_batch_scalar::<QK>(&w, &[], in_f, &mut []);
    }
    // Zero-width (in_f=0) edge cases: m=0, m=1, and m>1 must overwrite NaN with 0.0.
    vec_dot_q2_0_batch::<false, QK>(&[], &[], 0, &mut []);
    vec_dot_q2_0_batch_scalar::<QK>(&[], &[], 0, &mut []);
    let empty_q8s: Vec<Q8x32> = (0..3).map(|_| quantize_q8_32(&[])).collect();
    for m in [1usize, 3] {
        let mut simd_out = vec![f32::NAN; m];
        let mut scalar_out = vec![f32::NAN; m];
        vec_dot_q2_0_batch::<false, QK>(&[], &empty_q8s[..m], 0, &mut simd_out);
        vec_dot_q2_0_batch_scalar::<QK>(&[], &empty_q8s[..m], 0, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                0.0f32.to_bits(),
                "QK={QK} in_f=0 m={m} row={r}: simd {}",
                simd_out[r]
            );
            assert_eq!(
                scalar_out[r].to_bits(),
                0.0f32.to_bits(),
                "QK={QK} in_f=0 m={m} row={r}: scalar {}",
                scalar_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity for the Q2_0-codec native-block int8 kernel, at both block
/// sizes: the int8-quantized-activation dot must track the FULL-PRECISION `d·(q−1)`-dequant ·
/// f32-activation reference (`dequant_block` of `Q2_0` / `PQ2_0`). int8 activation quant is
/// lossy, so this is a tolerance (not bit-identity). Covers batch (m>1) and single-row (m=1),
/// several in_f; tight 1e-3 vs the quantized activation the kernel actually sees, loose 2e-2
/// vs the full-precision activation.
#[test]
fn q2_0_matches_dequant_reference() {
    q2_0_codec_matches_dequant_reference::<64>(DType::Q2_0, &[64, 256, 704], 210);
    q2_0_codec_matches_dequant_reference::<128>(DType::Pq2_0, &[128, 256, 640], 230);
}

fn q2_0_codec_matches_dequant_reference<const QK: usize>(dt: DType, in_fs: &[usize], seed: u64) {
    let bpb = q2_0_block_bytes(QK);
    assert_eq!(infr_gguf::block_layout(dt), (QK, bpb), "{dt:?}");
    for &in_f in in_fs {
        let nb = in_f / QK;
        let mut w = det_bytes(nb * bpb, seed);
        for k in 0..nb {
            put_f16(&mut w[k * bpb..k * bpb + 2], 0.03);
        }
        let wref = dequant_block(dt, &w).unwrap();
        // Full-random qs → decode exercises the whole {−d,0,d,2d} range.
        assert!(wref[..QK].iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, seed + 1 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q2_0_batch::<false, QK>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "{dt:?} batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "{dt:?} batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1).
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_q2_0_batch::<false, QK>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "{dt:?} single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// Batch and single-token TQ2_0 kernels share the SAME i8 expansion and f32 accumulation order,
/// so they must agree to the bit for every row. Fully-random blocks exercise all four 2-bit codes.
#[test]
fn tq2_0_batch_matches_single() {
    for in_f in [256usize, 512] {
        let w = build_tq2_0_rand(in_f / 256, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_tq2_0_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_tq2_0::<false>(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "tq2_0 batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation TQ2_0 kernel must track the full-precision
/// dequant (`(q − 1)·d`) · f32-activation reference. TQ2_0 weights are stored EXACTLY (the ternary
/// code IS the weight, no weight-quant loss beyond the shared f16 `d`), so vs the QUANTIZED
/// activation the kernel actually sees, the only slack is f32 accumulation order → tight 1e-3
/// (this is the primary correctness proof: it isolates the packing / chunk-l-m element order and
/// the integer dot, no model available). vs the full-precision activation the looser 2e-2 absorbs
/// the lossy int8 activation quant; ternary weights have far less sign cancellation than the grid
/// quants, so the bound holds comfortably (seed 70 keeps worst full-ref rel_err ~5e-3). Covers
/// single-row (m=1) and batch (m>1).
#[test]
fn tq2_0_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let w = build_tq2_0_rand(in_f / 256, 0.05, 70);
        let wref = dequant_block(DType::Tq2_0, &w).unwrap();
        // Sanity: reference spans all four dequant weight values → all 2-bit codes exercised.
        // Targets are multiples of the f16-rounded `d` the dequant actually applies.
        let dr = half::f16::from_f32(0.05).to_f32();
        for target in [-dr, 0.0, dr, 2.0 * dr] {
            assert!(
                wref.iter().any(|&v| (v - target).abs() < 1e-6),
                "tq2_0 ref missing weight {target} in_f={in_f}"
            );
        }
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_tq2_0_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "tq2_0 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "tq2_0 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_tq2_0::<false>(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "tq2_0 single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 2e-2,
                "tq2_0 single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// The Q1_0-codec batch kernel tracks the dequant (`±d`) dotted with the activation it
/// quantized (tightly) and with the f32 activation (loosely), at one row and at several, at
/// both block sizes.
#[test]
fn q1_0_matches_dequant_reference() {
    q1_0_codec_matches_dequant_reference::<128>(DType::Q1_0, &[128, 384, 640], 250);
    q1_0_codec_matches_dequant_reference::<64>(DType::Pq1_0, &[64, 192, 320], 260);
}

fn q1_0_codec_matches_dequant_reference<const QK: usize>(dt: DType, in_fs: &[usize], seed: u64) {
    let bpb = 2 + QK / 8;
    assert_eq!(infr_gguf::block_layout(dt), (QK, bpb), "{dt:?}");
    for &in_f in in_fs {
        let w = build_q1_0_rand::<QK>(in_f / QK, 0.05, seed);
        let wref = dequant_block(dt, &w).unwrap();
        let dr = half::f16::from_f32(0.05).to_f32();
        for target in [-dr, dr] {
            assert!(wref.contains(&target), "{dt:?} ref missing weight {target}");
        }
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, seed + 1 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();
        let mut got = vec![0f32; xs.len()];
        vec_dot_q1_0_batch::<false, QK>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(&q8s).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "{dt:?} batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "{dt:?} batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
            let mut one = [0f32; 1];
            vec_dot_q1_0_batch::<false, QK>(&w, std::slice::from_ref(q8), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                got[r].to_bits(),
                "{dt:?} one row in_f={in_f}"
            );
        }
    }
}

/// The PTQ1_0 batch kernel tracks the dequant (`(digit − 1)·d`) dotted with the activation it
/// quantized (tightly) and with the f32 activation (loosely), at one row and at several.
#[test]
fn ptq1_0_matches_dequant_reference() {
    for in_f in [128usize, 384, 640] {
        let w = build_tq1_0_rand::<128>(in_f / 128, 0.05, 240);
        let wref = dequant_block(DType::Ptq1_0, &w).unwrap();
        // Every digit shows: the weights are the f16-rounded `d` times −1, 0 and 1.
        let dr = half::f16::from_f32(0.05).to_f32();
        for target in [-dr, 0.0, dr] {
            assert!(
                wref.contains(&target),
                "ptq1_0 ref missing weight {target} in_f={in_f}"
            );
        }
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 241 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();
        let mut got = vec![0f32; xs.len()];
        vec_dot_ptq1_0_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(&q8s).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "ptq1_0 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "ptq1_0 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
            let mut one = [0f32; 1];
            vec_dot_ptq1_0_batch::<false>(&w, std::slice::from_ref(q8), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                got[r].to_bits(),
                "ptq1_0 one row in_f={in_f}"
            );
        }
    }
}

/// Batch and single-token TQ1_0 kernels share the SAME i8 expansion and f32 accumulation order,
/// so they must agree to the bit for every row. Fully-random blocks exercise all three ternary
/// digits across the base-3 packing and all three segments (qs[0..32], qs[32..48], qh[0..4]).
#[test]
fn tq1_0_batch_matches_single() {
    for in_f in [256usize, 512] {
        let w = build_tq1_0_rand::<256>(in_f / 256, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_tq1_0_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_tq1_0::<false>(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "tq1_0 batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation TQ1_0 kernel must track the full-precision
/// dequant (`(digit − 1)·d`) · f32-activation reference. TQ1_0 ternary weights are stored EXACTLY
/// (the ternary digit IS the weight, no weight-quant loss beyond the shared f16 `d`), so vs the
/// QUANTIZED activation the kernel actually sees, the only slack is f32 accumulation order → tight
/// 1e-3 (this is the primary correctness proof: it isolates the base-3 digit extraction, the
/// 3-segment 160+80+16 element order, and the integer dot, no model available). vs the
/// full-precision activation the looser 2e-2 absorbs the lossy int8 activation quant; ternary
/// weights have far less sign cancellation than the grid quants, so the bound holds comfortably.
/// Covers single-row (m=1) and batch (m>1).
#[test]
fn tq1_0_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let w = build_tq1_0_rand::<256>(in_f / 256, 0.05, 70);
        let wref = dequant_block(DType::Tq1_0, &w).unwrap();
        // Sanity: reference spans all three dequant weight values → all ternary digits exercised.
        // Targets are multiples of the f16-rounded `d` the dequant actually applies.
        let dr = half::f16::from_f32(0.05).to_f32();
        for target in [-dr, 0.0, dr] {
            assert!(
                wref.iter().any(|&v| (v - target).abs() < 1e-6),
                "tq1_0 ref missing weight {target} in_f={in_f}"
            );
        }
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_tq1_0_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "tq1_0 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "tq1_0 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_tq1_0::<false>(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "tq1_0 single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 2e-2,
                "tq1_0 single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn assert_q8_simd_matches_scalar(
    name: &str,
    w: &[u8],
    in_f: usize,
    q8s: &[Q8],
    scalar: fn(&[u8], &[Q8], usize, &mut [f32]),
    simd: unsafe fn(&[u8], &[Q8], usize, &mut [f32]),
) {
    let m = q8s.len();
    let mut want = vec![f32::NAN; m];
    scalar(w, q8s, in_f, &mut want);
    let mut got = vec![f32::NAN; m];
    // SAFETY: Caller verified the required CPU features for `simd`; slices are valid for `in_f`.
    unsafe { simd(w, q8s, in_f, &mut got) };
    for r in 0..m {
        assert_eq!(
            got[r].to_bits(),
            want[r].to_bits(),
            "{name} batch in_f={in_f} row={r}: simd {}, scalar {}",
            got[r],
            want[r]
        );
    }
    for r in 0..m {
        let mut one = [f32::NAN; 1];
        // SAFETY: as above.
        unsafe { simd(w, std::slice::from_ref(&q8s[r]), in_f, &mut one) };
        assert_eq!(
            one[0].to_bits(),
            want[r].to_bits(),
            "{name} single in_f={in_f} row={r}"
        );
    }
    // Empty batch (m=0) and zero-width (in_f=0) edge cases.
    // SAFETY: as above.
    unsafe {
        simd(w, &[], in_f, &mut []);
        simd(&[], &[], 0, &mut []);
    }
    let empty_q8s: Vec<Q8> = (0..3).map(|_| quantize_q8(&[])).collect();
    for k in [1usize, 3] {
        let mut out = vec![f32::NAN; k];
        // SAFETY: as above.
        unsafe { simd(&[], &empty_q8s[..k], 0, &mut out) };
        for v in out {
            assert_eq!(v.to_bits(), 0.0f32.to_bits(), "{name} in_f=0 m={k}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn assert_q8x32_simd_matches_scalar(
    name: &str,
    w: &[u8],
    in_f: usize,
    q8s: &[Q8x32],
    scalar: fn(&[u8], &[Q8x32], usize, &mut [f32]),
    simd: unsafe fn(&[u8], &[Q8x32], usize, &mut [f32]),
) {
    let m = q8s.len();
    let mut want = vec![f32::NAN; m];
    scalar(w, q8s, in_f, &mut want);
    let mut got = vec![f32::NAN; m];
    // SAFETY: Caller verified the required CPU features for `simd`; slices are valid for `in_f`.
    unsafe { simd(w, q8s, in_f, &mut got) };
    for r in 0..m {
        let bound = (want[r].abs() * 1e-4).max(1e-4);
        assert!(
            (got[r] - want[r]).abs() <= bound,
            "{name} batch in_f={in_f} row={r}: simd {}, scalar {}",
            got[r],
            want[r]
        );
    }
    for r in 0..m {
        let mut one = [f32::NAN; 1];
        // SAFETY: as above.
        unsafe { simd(w, std::slice::from_ref(&q8s[r]), in_f, &mut one) };
        assert_eq!(
            one[0].to_bits(),
            got[r].to_bits(),
            "{name} single vs batch in_f={in_f} row={r}"
        );
    }
    // Empty batch (m=0) and zero-width (in_f=0) edge cases.
    // SAFETY: as above.
    unsafe {
        simd(w, &[], in_f, &mut []);
        simd(&[], &[], 0, &mut []);
    }
    let empty_q8s: Vec<Q8x32> = (0..3).map(|_| quantize_q8_32(&[])).collect();
    for k in [1usize, 3] {
        let mut out = vec![f32::NAN; k];
        // SAFETY: as above.
        unsafe { simd(&[], &empty_q8s[..k], 0, &mut out) };
        for v in out {
            assert_eq!(v.to_bits(), 0.0f32.to_bits(), "{name} in_f=0 m={k}");
        }
    }
}

/// Every supported x86_64 SIMD tier (`avx2`, `avxvnni`, `avx512bw`, `vnni`) for `TQ2_0` must
/// match the scalar oracle bit-for-bit on batch (`m>1`), single-row (`m=1`), empty-batch (`m=0`),
/// and zero-width (`in_f=0`) inputs.
#[cfg(target_arch = "x86_64")]
#[test]
fn tq2_0_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 768] {
        let w = build_tq2_0_rand(in_f / 256, 0.05, 310 + in_f as u64);
        let q8s: Vec<Q8> = (0..5).map(|r| quantize_q8(&det_x(in_f, 311 + r))).collect();
        if crate::simd::avx2::<false>() {
            assert_q8_simd_matches_scalar(
                "tq2_0_avx2",
                &w,
                in_f,
                &q8s,
                vec_dot_tq2_0_batch_scalar,
                vec_dot_tq2_0_batch_avx2,
            );
        }
        if crate::simd::avxvnni::<false>() {
            assert_q8_simd_matches_scalar(
                "tq2_0_avxvnni",
                &w,
                in_f,
                &q8s,
                vec_dot_tq2_0_batch_scalar,
                vec_dot_tq2_0_batch_avxvnni,
            );
        }
        if crate::simd::avx512::<false>() {
            assert_q8_simd_matches_scalar(
                "tq2_0_avx512bw",
                &w,
                in_f,
                &q8s,
                vec_dot_tq2_0_batch_scalar,
                vec_dot_tq2_0_batch_avx512bw,
            );
        }
        if crate::simd::vnni::<false>() {
            assert_q8_simd_matches_scalar(
                "tq2_0_vnni",
                &w,
                in_f,
                &q8s,
                vec_dot_tq2_0_batch_scalar,
                vec_dot_tq2_0_batch_vnni,
            );
        }
    }
}

/// Every supported x86_64 SIMD tier (`avx2`, `avxvnni`, `avx512bw`, `vnni`) for `TQ1_0` must
/// match the scalar oracle bit-for-bit on batch (`m>1`), single-row (`m=1`), empty-batch (`m=0`),
/// zero-width (`in_f=0`), and raw-byte blocks spanning all `0x00..=0xFF` values (including the
/// base-3 digit thresholds `85/86`, `170/171`, `242`, `243..=255`).
#[cfg(target_arch = "x86_64")]
#[test]
fn tq1_0_simd_bit_identical_to_scalar() {
    let mut edge_w = vec![0u8; 8 * TQ1_0_BYTES];
    for b in 0..6usize {
        let blk = &mut edge_w[b * TQ1_0_BYTES..b * TQ1_0_BYTES + TQ1_0_BYTES];
        for (i, byte) in blk[..52].iter_mut().enumerate() {
            *byte = ((b * 52 + i) & 0xFF) as u8;
        }
        put_f16(&mut blk[52..54], 0.05);
    }
    let edges = [85u8, 86, 170, 171, 242, 243, 254, 255];
    for b in 6..8usize {
        let blk = &mut edge_w[b * TQ1_0_BYTES..b * TQ1_0_BYTES + TQ1_0_BYTES];
        for i in 0..52 {
            blk[i] = edges[(b * 7 + i) % edges.len()];
        }
        put_f16(&mut blk[52..54], 0.05);
    }
    let edge_in_f = 8 * TQ1_0_QK;
    let edge_q8s: Vec<Q8> = (0..5)
        .map(|r| quantize_q8(&det_x(edge_in_f, 325 + r)))
        .collect();

    for (in_f, w, q8s) in [
        (
            256usize,
            build_tq1_0_rand::<256>(1, 0.05, 320 + 256),
            (0..5)
                .map(|r| quantize_q8(&det_x(256, 321 + r)))
                .collect::<Vec<_>>(),
        ),
        (
            768usize,
            build_tq1_0_rand::<256>(3, 0.05, 320 + 768),
            (0..5)
                .map(|r| quantize_q8(&det_x(768, 321 + r)))
                .collect::<Vec<_>>(),
        ),
        (edge_in_f, edge_w, edge_q8s),
    ] {
        if crate::simd::avx2::<false>() {
            assert_q8_simd_matches_scalar(
                "tq1_0_avx2",
                &w,
                in_f,
                &q8s,
                vec_dot_tq1_0_batch_scalar,
                vec_dot_tq1_0_batch_avx2,
            );
        }
        if crate::simd::avxvnni::<false>() {
            assert_q8_simd_matches_scalar(
                "tq1_0_avxvnni",
                &w,
                in_f,
                &q8s,
                vec_dot_tq1_0_batch_scalar,
                vec_dot_tq1_0_batch_avxvnni,
            );
        }
        if crate::simd::avx512::<false>() {
            assert_q8_simd_matches_scalar(
                "tq1_0_avx512bw",
                &w,
                in_f,
                &q8s,
                vec_dot_tq1_0_batch_scalar,
                vec_dot_tq1_0_batch_avx512bw,
            );
        }
        if crate::simd::vnni::<false>() {
            assert_q8_simd_matches_scalar(
                "tq1_0_vnni",
                &w,
                in_f,
                &q8s,
                vec_dot_tq1_0_batch_scalar,
                vec_dot_tq1_0_batch_vnni,
            );
        }
    }
}

/// Every supported x86_64 SIMD tier (`avx2`, `avxvnni`, `avx512bw`, `vnni`) for `PTQ1_0` must
/// match the scalar oracle within cross-block `f32` summation tolerance (with batch vs. single-row
/// bit-identical) on batch (`m>1`), single-row (`m=1`), empty-batch (`m=0`), zero-width
/// (`in_f=0`), and raw-byte blocks spanning all `0x00..=0xFF` values (including the base-3 digit
/// thresholds `85/86`, `170/171`, `242`, `243..=255`).
#[cfg(target_arch = "x86_64")]
#[test]
fn ptq1_0_simd_matches_scalar_within_tolerance() {
    let mut edge_w = vec![0u8; 12 * PTQ1_0_BYTES];
    for b in 0..10usize {
        let blk = &mut edge_w[b * PTQ1_0_BYTES..b * PTQ1_0_BYTES + PTQ1_0_BYTES];
        for (i, byte) in blk[..26].iter_mut().enumerate() {
            *byte = ((b * 26 + i) & 0xFF) as u8;
        }
        put_f16(&mut blk[26..28], 0.05);
    }
    let edges = [85u8, 86, 170, 171, 242, 243, 254, 255];
    for b in 10..12usize {
        let blk = &mut edge_w[b * PTQ1_0_BYTES..b * PTQ1_0_BYTES + PTQ1_0_BYTES];
        for i in 0..26 {
            blk[i] = edges[(b * 5 + i) % edges.len()];
        }
        put_f16(&mut blk[26..28], 0.05);
    }
    let edge_in_f = 12 * PTQ1_0_QK;
    let edge_q8s: Vec<Q8x32> = (0..5)
        .map(|r| quantize_q8_32(&det_x(edge_in_f, 335 + r)))
        .collect();

    for (in_f, w, q8s) in [
        (
            128usize,
            build_tq1_0_rand::<128>(1, 0.05, 330 + 128),
            (0..5)
                .map(|r| quantize_q8_32(&det_x(128, 331 + r)))
                .collect::<Vec<_>>(),
        ),
        (
            384usize,
            build_tq1_0_rand::<128>(3, 0.05, 330 + 384),
            (0..5)
                .map(|r| quantize_q8_32(&det_x(384, 331 + r)))
                .collect::<Vec<_>>(),
        ),
        (
            640usize,
            build_tq1_0_rand::<128>(5, 0.05, 330 + 640),
            (0..5)
                .map(|r| quantize_q8_32(&det_x(640, 331 + r)))
                .collect::<Vec<_>>(),
        ),
        (edge_in_f, edge_w, edge_q8s),
    ] {
        if crate::simd::avx2::<false>() {
            assert_q8x32_simd_matches_scalar(
                "ptq1_0_avx2",
                &w,
                in_f,
                &q8s,
                vec_dot_ptq1_0_batch_scalar,
                vec_dot_ptq1_0_batch_avx2,
            );
        }
        if crate::simd::avxvnni::<false>() {
            assert_q8x32_simd_matches_scalar(
                "ptq1_0_avxvnni",
                &w,
                in_f,
                &q8s,
                vec_dot_ptq1_0_batch_scalar,
                vec_dot_ptq1_0_batch_avxvnni,
            );
        }
        if crate::simd::avx512::<false>() {
            assert_q8x32_simd_matches_scalar(
                "ptq1_0_avx512bw",
                &w,
                in_f,
                &q8s,
                vec_dot_ptq1_0_batch_scalar,
                vec_dot_ptq1_0_batch_avx512bw,
            );
        }
        if crate::simd::vnni::<false>() {
            assert_q8x32_simd_matches_scalar(
                "ptq1_0_vnni",
                &w,
                in_f,
                &q8s,
                vec_dot_ptq1_0_batch_scalar,
                vec_dot_ptq1_0_batch_vnni,
            );
        }
    }
}

/// Every supported x86_64 SIMD tier (`avx2`, `avxvnni`, `avx512bw`, `vnni`) for `Q1_0` (`QK=128`)
/// and `PQ1_0` (`QK=64`) must match the scalar oracle within cross-block `f32` summation tolerance
/// (with batch vs. single-row bit-identical) on batch (`m>1`), single-row (`m=1`), empty-batch
/// (`m=0`), and zero-width (`in_f=0`) inputs.
#[cfg(target_arch = "x86_64")]
#[test]
fn q1_0_simd_matches_scalar_within_tolerance() {
    q1_0_codec_simd_matches_scalar::<128>(&[128, 384, 640], 340);
    q1_0_codec_simd_matches_scalar::<64>(&[64, 192, 320], 350);
}

#[cfg(target_arch = "x86_64")]
fn q1_0_codec_simd_matches_scalar<const QK: usize>(in_fs: &[usize], seed: u64) {
    for &in_f in in_fs {
        let w = build_q1_0_rand::<QK>(in_f / QK, 0.05, seed + in_f as u64);
        let q8s: Vec<Q8x32> = (0..5)
            .map(|r| quantize_q8_32(&det_x(in_f, seed + 1 + r)))
            .collect();
        if crate::simd::avx2::<false>() {
            assert_q8x32_simd_matches_scalar(
                "q1_0_avx2",
                &w,
                in_f,
                &q8s,
                vec_dot_q1_0_batch_scalar::<QK>,
                vec_dot_q1_0_batch_avx2::<QK>,
            );
        }
        if crate::simd::avxvnni::<false>() {
            assert_q8x32_simd_matches_scalar(
                "q1_0_avxvnni",
                &w,
                in_f,
                &q8s,
                vec_dot_q1_0_batch_scalar::<QK>,
                vec_dot_q1_0_batch_avxvnni::<QK>,
            );
        }
        if crate::simd::avx512::<false>() {
            assert_q8x32_simd_matches_scalar(
                "q1_0_avx512bw",
                &w,
                in_f,
                &q8s,
                vec_dot_q1_0_batch_scalar::<QK>,
                vec_dot_q1_0_batch_avx512bw::<QK>,
            );
        }
        if crate::simd::vnni::<false>() {
            assert_q8x32_simd_matches_scalar(
                "q1_0_vnni",
                &w,
                in_f,
                &q8s,
                vec_dot_q1_0_batch_scalar::<QK>,
                vec_dot_q1_0_batch_vnni::<QK>,
            );
        }
    }
}
