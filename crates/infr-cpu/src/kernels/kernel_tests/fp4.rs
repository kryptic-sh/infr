//! `kernels/fp4.rs`'s tests.

use super::*;

/// SIMD (VNNI/AVX2, whichever this host has) must match the IQ4_NL scalar oracle bit-for-bit: the
/// codebook signed-dot is an exact integer sum and the per-block f32 accumulation order is
/// identical. `in_f=96` (3 blocks) exercises the VNNI pair-plus-odd-tail path.
#[test]
fn iq4nl_32_simd_bit_identical_to_scalar() {
    for in_f in [96usize, 256, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let w = build_iq4nl(nb, 0.02, 112);
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 113 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_iq4nl_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_iq4nl_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "iq4nl_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_iq4nl_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "iq4nl_32 single in_f={in_f} row={r}"
            );
        }
    }
}

/// End-to-end tolerance-parity for the IQ4_NL native-block int8 kernel: the int8-quantized-
/// activation codebook dot must track the FULL-PRECISION `d·KV[code]`-dequant · f32-activation
/// reference. int8 activation quant is lossy, so this is a tolerance (not bit-identity). Covers
/// the batch (m>1) and single-row (m=1) entries, several in_f, both nibble halves nonzero.
#[test]
fn iq4nl_32_matches_dequant_reference() {
    for in_f in [32usize, 256, 512] {
        let nb = in_f / 32;
        let w = build_iq4nl(nb, 0.03, 120);
        let wref = dequant_block(DType::Iq4Nl, &w).unwrap();
        // Assert both nibble halves decode to varying values (decode exercises lo AND hi).
        assert!(wref[..16].iter().any(|&v| v != wref[0]));
        assert!(wref[16..32].iter().any(|&v| v != wref[16]));
        // Full-precision activations (NOT the quantized ones) → proves end-to-end accuracy.
        // Seed base 140: well-conditioned (worst full-precision rel-err ~1e-2 across these in_f;
        // IQ4_NL's wide asymmetric codebook makes int8-activation quant error data-dependent).
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 140 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates codebook-dot correctness), plus a looser 2e-2 vs the full-precision
        // activation (absorbs the lossy int8 activation quant).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq4nl_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq4nl_32 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "iq4nl_32 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_iq4nl_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "iq4nl_32 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// Build `nb` real 17-byte MXFP4 blocks: fully random bytes (E8M0 scale byte `e` at offset 0,
/// 16 packed-nibble `qs`). Any byte pattern is a legal MXFP4 block, so the full `e` range and
/// every code 0..15 (both nibble halves) are exercised — used by the bit-identity oracle test.
fn build_mxfp4(nb: usize, seed: u64) -> Vec<u8> {
    det_bytes(nb * 17, seed)
}

/// SIMD (VNNI/AVX2, whichever this host has) must match the MXFP4 scalar oracle bit-for-bit: the
/// codebook signed-dot is an exact integer sum and the per-block f32 accumulation order is
/// identical. Full random `e` + `qs`. `in_f=96` (3 blocks) exercises the VNNI pair-plus-tail.
#[test]
fn mxfp4_32_simd_bit_identical_to_scalar() {
    for in_f in [96usize, 256, 704] {
        let nb = in_f / 32;
        let m = 5usize;
        let w = build_mxfp4(nb, 212);
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 213 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_mxfp4_32_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_mxfp4_32_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "mxfp4_32 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_mxfp4_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "mxfp4_32 single in_f={in_f} row={r}"
            );
        }
    }
}

/// End-to-end tolerance-parity for the MXFP4 native-block int8 kernel: the int8-quantized-
/// activation codebook dot must track the FULL-PRECISION `d·KVALUES_MXFP4[code]`-dequant ·
/// f32-activation reference. int8 activation quant is lossy, so this is a tolerance (not
/// bit-identity). `e` is kept in a moderate band (see [`build_mxfp4_band`]) so the reference dot
/// stays in f32 range. Covers the batch (m>1) and single-row (m=1) entries, several in_f.
#[test]
fn mxfp4_32_matches_dequant_reference() {
    for in_f in [32usize, 256, 512] {
        let nb = in_f / 32;
        let w = build_mxfp4_band(nb, 282);
        let wref = dequant_block(DType::Mxfp4, &w).unwrap();
        // Assert both nibble halves decode to varying values (decode exercises lo AND hi).
        assert!(wref[..16].iter().any(|&v| v != wref[0]));
        assert!(wref[16..32].iter().any(|&v| v != wref[16]));
        // Full-precision activations (NOT the quantized ones) → proves end-to-end accuracy.
        // Seed bases (w=282, x=287) picked well-conditioned: the mean-zero signed dot with
        // narrow-band per-block `d` makes int8-activation rel-err data-dependent (worst ~2.4e-3
        // across these in_f), so a seed that avoids near-cancellation flakes keeps 2e-2 firm.
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 287 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates codebook-dot correctness), plus a looser 2e-2 vs the full-precision
        // activation (absorbs the lossy int8 activation quant).
        let mut got = vec![0f32; xs.len()];
        vec_dot_mxfp4_32_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "mxfp4_32 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "mxfp4_32 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_mxfp4_32_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "mxfp4_32 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

/// Build `nb` real 36-byte NVFP4 blocks: fully random bytes (4 UE4M3 sub-block scales + 32
/// packed-nibble `qs`). Any byte pattern is a legal NVFP4 block (UE4M3 decodes every byte, incl.
/// the 0/0x7F → 0 specials; codes are nibbles 0..15), so the full scale range and both nibble
/// halves are exercised — used by the bit-identity oracle test.
fn build_nvfp4(nb: usize, seed: u64) -> Vec<u8> {
    det_bytes(nb * 36, seed)
}

/// SIMD (VNNI/AVX2, whichever this host has) must match the NVFP4 scalar oracle bit-for-bit: the
/// codebook signed-dot is an exact integer sum and the per-sub-block f32 accumulation order is
/// identical across all three tiers. Full random scales + `qs`. `in_f ∈ {64,256,704}` (multiples
/// of 64) cover several block counts; single (m=1) and batch (m>1) both checked.
#[test]
fn nvfp4_simd_bit_identical_to_scalar() {
    for in_f in [64usize, 256, 704] {
        let nb = in_f / 64;
        let m = 5usize;
        let w = build_nvfp4(nb, 512);
        let q8s: Vec<Q8x32> = (0..m)
            .map(|r| quantize_q8_32(&det_x(in_f, 513 + r as u64)))
            .collect();
        let mut simd_out = vec![0f32; m];
        vec_dot_nvfp4_batch::<false>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_nvfp4_batch_scalar(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "nvfp4 in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_nvfp4_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "nvfp4 single in_f={in_f} row={r}"
            );
        }
    }
}

/// End-to-end tolerance-parity for the NVFP4 native-block int8 kernel: the int8-quantized-
/// activation codebook dot must track the FULL-PRECISION `dequant_block(Nvfp4)` · f32-activation
/// reference. int8 activation quant is lossy, so this is a tolerance (not bit-identity). Scales
/// are kept in a moderate band (see [`build_nvfp4_band`]) so the reference dot is well-
/// conditioned. Covers the batch (m>1) and single-row (m=1) entries, several in_f.
#[test]
fn nvfp4_matches_dequant_reference() {
    for in_f in [64usize, 256, 704] {
        let nb = in_f / 64;
        let w = build_nvfp4_band(nb, 582);
        let wref = dequant_block(DType::Nvfp4, &w).unwrap();
        // Assert the four sub-blocks and both nibble halves decode to varying values.
        assert!(wref[..8].iter().any(|&v| v != wref[0]));
        assert!(wref[8..16].iter().any(|&v| v != wref[8]));
        assert!(wref[16..32].iter().any(|&v| v != wref[16]));
        // Seed bases (w=582, x=111) picked well-conditioned: the mean-zero signed codebook dot
        // makes int8-activation rel-err data-dependent (worst ~8.4e-3 across these in_f), so a
        // seed that avoids near-cancellation flakes keeps the 2e-2 bound firm.
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 111 + i)).collect();
        let q8s: Vec<Q8x32> = xs.iter().map(|x| quantize_q8_32(x)).collect();

        // Batch entry (m>1). Tight 1e-3 vs the QUANTIZED activation the kernel actually sees
        // (isolates codebook-dot correctness), plus a looser 2e-2 vs the full-precision
        // activation (absorbs the lossy int8 activation quant).
        let mut got = vec![0f32; xs.len()];
        vec_dot_nvfp4_batch::<false>(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8_32(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "nvfp4 batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 2e-2,
                "nvfp4 batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row entry (m=1): one activation block-set, one-element out.
        for (r, x) in xs.iter().enumerate() {
            let mut one = [0f32; 1];
            vec_dot_nvfp4_batch::<false>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            let want = dot_scalar(&wref, x);
            assert!(
                rel_err(one[0], want) < 2e-2,
                "nvfp4 single in_f={in_f} row={r}: got {}, want {want}",
                one[0]
            );
        }
    }
}

#[test]
#[should_panic]
fn vec_dot_nvfp4_batch_panics_on_short_activation_in_release() {
    let mut q32 = quantize_q8_32(&det_x(64, 714));
    q32.qs.pop();
    let w = det_bytes(36, 715);
    let mut out = [0.0f32];
    vec_dot_nvfp4_batch::<false>(&w, &[q32], 64, &mut out);
}
