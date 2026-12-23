//! The tests of the kernels in `kernels/block32/`.

use super::*;

/// MoE `down`'s native-32-block fast path (`in_f` not a multiple of 256, e.g. DiffusionGemma's
/// 704): the batched Q8_0 kernel must match the trusted `dequant_block` reference, for BOTH a
/// 256-aligned and a NON-256-aligned `in_f` (704 = 22×32, not a multiple of 256), and across a
/// multi-row batch (exercises the "decode weight row once, reuse across tokens" path itself).
#[test]
fn q8_0_32_batch_matches_dequant_reference() {
    for in_f in [256usize, 704] {
        let nb = in_f / 32;
        let mut w = det_bytes(nb * 34, 20);
        for k in 0..nb {
            put_f16(&mut w[k * 34..k * 34 + 2], 0.02);
        }
        let wref = dequant_block(DType::Q8_0, &w).unwrap();
        let xs: Vec<Vec<f32>> = (0..3).map(|i| det_x(in_f, 21 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();
        let mut got = vec![0f32; 3];
        vec_dot_q8_0_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, q8) in q8s.iter().enumerate() {
            let want = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want) < 1e-3,
                "q8_0_32 in_f={in_f} row={r}: got {got_r}, want {want}",
                got_r = got[r]
            );
        }
    }
}

#[test]
fn q32_batch8_bit_identical_to_scalar() {
    for q5 in [false, true] {
        let bpr = if q5 { 22usize } else { 34 };
        let in_f = 704usize;
        let nb = in_f / 32;
        let m = 5usize;
        let mut ws: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                let mut w = det_bytes(nb * bpr, 60 + i as u64);
                for k in 0..nb {
                    put_f16(&mut w[k * bpr..k * bpr + 2], 0.02);
                }
                w
            })
            .collect();
        let _ = &mut ws;
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 70 + r as u64)))
            .collect();
        let mut got: Vec<Vec<f32>> = vec![vec![0f32; m]; 8];
        {
            let rows: [&[u8]; 8] = std::array::from_fn(|i| ws[i].as_slice());
            let mut it = got.iter_mut();
            let outs: [&mut [f32]; 8] = std::array::from_fn(|_| it.next().unwrap().as_mut_slice());
            vec_dot_q32_batch8::<false>(rows, &q8s, in_f, outs, q5);
        }
        for i in 0..8 {
            let mut want = vec![0f32; m];
            if q5 {
                vec_dot_q5_0_32_batch_scalar(&ws[i], &q8s, in_f, &mut want);
            } else {
                vec_dot_q8_0_32_batch_scalar(&ws[i], &q8s, in_f, &mut want);
            }
            for r in 0..m {
                assert_eq!(
                    got[i][r].to_bits(),
                    want[r].to_bits(),
                    "q32 batch8 q5={q5} row={i} r={r}: got {}, want {}",
                    got[i][r],
                    want[r]
                );
            }
        }
    }
}

#[test]
fn q5_0_32_batch_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let mut w = det_bytes(nb * 22, 41);
        for k in 0..nb {
            put_f16(&mut w[k * 22..k * 22 + 2], 0.02);
        }
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 42 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_q5_0_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q5_0_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q5_0_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
    }
}

#[test]
fn q8_0_32_batch_simd_bit_identical_to_scalar() {
    for in_f in [256usize, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let mut w = det_bytes(nb * 34, 25);
        for k in 0..nb {
            put_f16(&mut w[k * 34..k * 34 + 2], 0.02);
        }
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 26 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_q8_0_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q8_0_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q8_0_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r],
            );
        }
    }
}

/// Same shape of check as `q8_0_32_batch_matches_dequant_reference`, for Q5_0's 5-bit (4 nibble
/// + 1 high) native block.
#[test]
fn q5_0_32_batch_matches_dequant_reference() {
    for in_f in [256usize, 704] {
        let nb = in_f / 32;
        let mut w = det_bytes(nb * 22, 30);
        for k in 0..nb {
            put_f16(&mut w[k * 22..k * 22 + 2], 0.03);
        }
        let wref = dequant_block(DType::Q5_0, &w).unwrap();
        let xs: Vec<Vec<f32>> = (0..3).map(|i| det_x(in_f, 31 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();
        let mut got = vec![0f32; 3];
        vec_dot_q5_0_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, q8) in q8s.iter().enumerate() {
            let want = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want) < 1e-3,
                "q5_0_32 in_f={in_f} row={r}: got {got_r}, want {want}",
                got_r = got[r]
            );
        }
    }
}

/// SIMD (VNNI/AVX2, whichever this host has) must match the Q4_0 scalar oracle bit-for-bit:
/// the integer dot is exact and the per-block f32 accumulation order is identical. 96 blocks-odd
/// exercises the VNNI pair-plus-tail path.
#[test]
fn q4_0_32_batch_simd_bit_identical_to_scalar() {
    for in_f in [96usize, 256, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let mut w = det_bytes(nb * 18, 72);
        for k in 0..nb {
            put_f16(&mut w[k * 18..k * 18 + 2], 0.02);
        }
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 73 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_q4_0_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q4_0_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q4_0_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity for the Q4_0 native-block int8 kernel: the int8-quantized-
/// activation dot must track the FULL-PRECISION `d*(q−8)`-dequant · f32-activation reference.
/// int8 activation quant is lossy, so this is a tolerance (not bit-identity). Covers the batch
/// (m>1) and single-row (m=1) entries, several in_f, both nibble halves nonzero.
#[test]
fn q4_0_32_batch_matches_dequant_reference() {
    for in_f in [32usize, 256, 512] {
        let nb = in_f / 32;
        let mut w = det_bytes(nb * 18, 70);
        for k in 0..nb {
            put_f16(&mut w[k * 18..k * 18 + 2], 0.03);
        }
        let wref = dequant_block(DType::Q4_0, &w).unwrap();
        // Assert both nibble halves are actually nonzero somewhere (decode exercises hi+lo).
        assert!(wref[..32].iter().any(|&v| v != 0.0));
        // Full-precision activations (NOT the quantized ones) → proves end-to-end accuracy.
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates integer-dot correctness, exactly as the Q5_0 sibling), plus a looser 2e-2
        // vs the full-precision activation (absorbs the lossy int8 activation quant; the small
        // in_f=32 single-block case has little sign cancellation, so 1e-2 would be marginal).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q4_0_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "q4_0_32 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "q4_0_32 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_q4_0_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "q4_0_32 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// SIMD (VNNI/AVX2, whichever this host has) must match the Q4_1 scalar oracle bit-for-bit: the
/// integer dot is exact and the affine per-block f32 accumulation order is identical. 96
/// blocks-odd exercises the VNNI pair-plus-tail path.
#[test]
fn q4_1_32_batch_simd_bit_identical_to_scalar() {
    for in_f in [96usize, 256, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let w = build_q4_1(nb, 0.02, -0.01, 82);
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 83 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_q4_1_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q4_1_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q4_1_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_q4_1_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "q4_1_32 single in_f={in_f} row={r}"
            );
        }
    }
}

/// End-to-end tolerance-parity for the Q4_1 native-block int8 kernel: the int8-quantized-
/// activation dot must track the FULL-PRECISION `d*q4 + m`-dequant · f32-activation reference.
/// int8 activation quant is lossy, so this is a tolerance (not bit-identity). Covers the batch
/// (m>1) and single-row (m=1) entries, several in_f, both nibble halves nonzero.
#[test]
fn q4_1_32_batch_matches_dequant_reference() {
    for in_f in [32usize, 256, 512] {
        let nb = in_f / 32;
        let w = build_q4_1(nb, 0.03, -0.02, 90);
        let wref = dequant_block(DType::Q4_1, &w).unwrap();
        // Assert both nibble halves decode to varying values (decode exercises lo AND hi).
        assert!(wref[..16].iter().any(|&v| v != wref[0]));
        assert!(wref[16..32].iter().any(|&v| v != wref[16]));
        // Full-precision activations (NOT the quantized ones) → proves end-to-end accuracy.
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 91 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates integer-dot correctness), plus a looser 2e-2 vs the full-precision
        // activation (absorbs the lossy int8 activation quant).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q4_1_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "q4_1_32 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "q4_1_32 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_q4_1_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "q4_1_32 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// Count Q5_1 codes that exceed 15 (i.e. the `qh` 5th bit is set) across a built row — used to
/// prove the tests actually exercise the high bit, not just the low nibble.
fn q5_1_codes_over_15(w: &[u8], nb: usize) -> usize {
    let mut n = 0usize;
    for k in 0..nb {
        let blk = &w[k * 24..k * 24 + 24];
        let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
        let qs = &blk[8..24];
        #[expect(
            clippy::needless_range_loop,
            reason = "`j` is also the element's bit position in `qh`"
        )]
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            let c0 = (qs[j] as u32 & 0x0F) | xh0;
            let c1 = (qs[j] as u32 >> 4) | xh1;
            n += (c0 > 15) as usize + (c1 > 15) as usize;
        }
    }
    n
}

/// SIMD (VNNI/AVX2, whichever this host has) must match the Q5_1 scalar oracle bit-for-bit: the
/// integer dot is exact and the affine per-block f32 accumulation order is identical. 96
/// blocks-odd exercises the VNNI pair-plus-tail path. `qh`+`qs` are fully random, so both nibble
/// halves and the 5th (`qh`) bit are exercised (asserted via `q5_1_codes_over_15`).
#[test]
fn q5_1_32_simd_bit_identical_to_scalar() {
    for in_f in [96usize, 256, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let w = build_q5_1(nb, 0.02, -0.01, 111);
        // The 5th bit must actually fire somewhere, else the qh-assembly path is untested.
        assert!(
            q5_1_codes_over_15(&w, nb) > 0,
            "q5_1_32 in_f={in_f}: no code exceeded 15 — qh 5th bit never exercised"
        );
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 112 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_q5_1_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q5_1_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "q5_1_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_q5_1_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "q5_1_32 single in_f={in_f} row={r}"
            );
        }
    }
}

/// End-to-end tolerance-parity for the Q5_1 native-block int8 kernel: the int8-quantized-
/// activation dot must track the FULL-PRECISION `d*q5 + m`-dequant · f32-activation reference.
/// int8 activation quant is lossy, so this is a tolerance (not bit-identity). Covers the batch
/// (m>1) and single-row (m=1) entries, several in_f, both nibble halves + the 5th `qh` bit.
#[test]
fn q5_1_32_matches_dequant_reference() {
    for in_f in [96usize, 256, 512] {
        let nb = in_f / 32;
        let w = build_q5_1(nb, 0.03, -0.02, 120);
        let wref = dequant_block(DType::Q5_1, &w).unwrap();
        // Both nibble halves decode to varying values (decode exercises lo AND hi).
        assert!(wref[..16].iter().any(|&v| v != wref[0]));
        assert!(wref[16..32].iter().any(|&v| v != wref[16]));
        // And the 5th bit must fire (codes > 15 → the qh-assembly path is verified vs dequant).
        assert!(
            q5_1_codes_over_15(&w, nb) > 0,
            "q5_1_32 ref in_f={in_f}: no code exceeded 15 — qh 5th bit never exercised"
        );
        // Full-precision activations (NOT the quantized ones) → proves end-to-end accuracy.
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 121 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates integer-dot correctness), plus a looser 2e-2 vs the full-precision
        // activation (absorbs the lossy int8 activation quant).
        let mut got = vec![0f32; xs.len()];
        vec_dot_q5_1_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "q5_1_32 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "q5_1_32 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_q5_1_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "q5_1_32 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// Regression: Q8_0 is a NATIVE 32-block weight, so a tensor's `in_f` can be a multiple of 32
/// but NOT 256 (gemma3-1b's attention projections are 1152 = 36×32 = 4.5×256). The `Op::Linear`
/// dispatch used to route Q8_0 through the 256-superblock `quantize_q8` path, whose
/// `nb = in_f/256` truncates to `floor(1152/256)*256 = 1024` elements — silently dropping the
/// last 128 (~11%) of every dot. The fix routes such tensors to the native 32-block
/// `vec_dot_q8_0_32_batch` (the kernel the dispatch now invokes for both the m==1 single-row
/// slice and the m>1 batch). The dispatch method lives on the graph executor and is awkward to
/// drive from a unit test, so this exercises the routed kernel directly at in_f=1152, plus a
/// 256-aligned case to confirm the fast path is unchanged, and asserts the sub-256 tail the old
/// path dropped is numerically significant (so the bug was real, not cosmetic).
#[test]
fn q8_0_dispatch_sub256_in_f_1152() {
    for &in_f in &[1152usize, 256usize] {
        let nb = in_f / 32;
        let mut w = det_bytes(nb * 34, 77);
        for k in 0..nb {
            put_f16(&mut w[k * 34..k * 34 + 2], 0.03);
        }
        let wref = dequant_block(DType::Q8_0, &w).unwrap();
        assert_eq!(wref.len(), in_f);

        let m = 4usize;
        let xs: Vec<Vec<f32>> = (0..m).map(|r| det_x(in_f, 300 + r as u64)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // m>1 batch entry: the kernel `blk32_batch` gives `Op::Linear` for such an `in_f`.
        let mut got_batch = vec![0f32; m];
        vec_dot_q8_0_32_batch::<false>(&w, &q8s, in_f, &mut got_batch);

        for (r, q8) in q8s.iter().enumerate() {
            // full-precision weight · the int8 activation the kernel actually sees.
            let want = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got_batch[r], want) < 1e-3,
                "q8_0 in_f={in_f} batch row {r}: got {}, want {want}",
                got_batch[r],
            );

            // m==1 entry: the dispatch quantizes a single row and passes a 1-element slice —
            // must equal the batch result for that row (same kernel, one token).
            let mut got1 = [0f32];
            vec_dot_q8_0_32_batch::<false>(&w, std::slice::from_ref(q8), in_f, &mut got1);
            assert_eq!(
                got1[0].to_bits(),
                got_batch[r].to_bits(),
                "q8_0 in_f={in_f} m==1 row {r} diverges from batch",
            );
        }

        // Prove the old truncation mattered: at in_f=1152 a dot over only the first 1024
        // elements (what the 256-block `nb = in_f/256` path summed) differs from the full dot
        // by far more than the 1e-3 tolerance above.
        if in_f == 1152 {
            let x = &xs[0];
            let full = dot_scalar(&wref, x);
            let trunc = dot_scalar(&wref[..1024], &x[..1024]);
            assert!(
                rel_err(trunc, full) > 1e-2,
                "expected sub-256 tail to be significant: full {full}, trunc {trunc}",
            );
        }
    }
}

#[test]
#[should_panic]
fn vec_dot_q8_0_32_batch_panics_on_short_weight_row_in_release() {
    let q32 = [quantize_q8_32(&det_x(64, 712))];
    let w = det_bytes(2 * 34 - 1, 713);
    let mut out = [0.0f32];
    vec_dot_q8_0_32_batch::<false>(&w, &q32, 64, &mut out);
}
