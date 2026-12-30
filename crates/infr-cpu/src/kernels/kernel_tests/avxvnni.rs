//! Direct 256-bit `avxvnni` (`_mm256_dpbusd_avx_epi32`) kernel parity tests against scalar
//! oracles across all K-quant, Q8_0, native-32-block, FP4, IQ4_XS, and Q2_0/PQ2_0 kernels.
//!
//! Invoking every `*_avxvnni` kernel directly ensures full coverage even on hosts that also have
//! AVX-512-VNNI (where uncapped dispatch selects the 512-bit tier). Adversarial activations include
//! `i8::MIN` (`-128`), `i8::MAX` (`+127`), alternating extremes, and zero rows.

use super::*;
use crate::synth::synth_weights;

/// Build `m` adversarial `Q8` activations of length `in_f` (multiple of 256) covering `i8::MIN`,
/// `i8::MAX`, alternating extremes, zeros, and pseudo-random codes, with exact `bsums` / `bsums16`.
fn adversarial_q8s(in_f: usize, m: usize) -> Vec<Q8> {
    let nb = in_f / 256;
    let mut seed = 0xA7E5_1001_u64 ^ (in_f as u64) ^ ((m as u64) << 16);
    (0..m)
        .map(|r| {
            let mut qs = vec![0i8; in_f];
            let mut d = vec![0f32; nb];
            let mut bsums = vec![0i32; nb * 8];
            let mut bsums16 = vec![0i32; nb * 16];
            for b in 0..nb {
                d[b] = match (r + b) % 5 {
                    0 => 0.125,
                    1 => -0.0625,
                    2 => 0.0,
                    3 => 1.5,
                    _ => -0.75,
                };
                for i in 0..256usize {
                    let v = match r % 5 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        2 => {
                            if (i + b) % 2 == 0 {
                                i8::MIN
                            } else {
                                i8::MAX
                            }
                        }
                        3 => 0,
                        _ => (lcg(&mut seed) >> 56) as i8,
                    };
                    qs[b * 256 + i] = v;
                    bsums[b * 8 + i / 32] += v as i32;
                    bsums16[b * 16 + i / 16] += v as i32;
                }
            }
            Q8 {
                qs,
                d,
                bsums,
                bsums16,
                hi: Vec::new(),
            }
        })
        .collect()
}

/// Build `m` adversarial `Q8x32` activations of length `in_f` (multiple of 32) covering `i8::MIN`,
/// `i8::MAX`, alternating extremes, zeros, and pseudo-random codes, with exact `bsum`.
fn adversarial_q8x32s(in_f: usize, m: usize) -> Vec<Q8x32> {
    let nb = in_f / 32;
    let mut seed = 0xA7E5_2002_u64 ^ (in_f as u64) ^ ((m as u64) << 16);
    (0..m)
        .map(|r| {
            let mut qs = vec![0i8; in_f];
            let mut d = vec![0f32; nb];
            let mut bsum = vec![0i32; nb];
            for b in 0..nb {
                d[b] = match (r + b) % 5 {
                    0 => 0.125,
                    1 => -0.0625,
                    2 => 0.0,
                    3 => 1.5,
                    _ => -0.75,
                };
                for i in 0..32usize {
                    let v = match r % 5 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        2 => {
                            if (i + b) % 2 == 0 {
                                i8::MIN
                            } else {
                                i8::MAX
                            }
                        }
                        3 => 0,
                        _ => (lcg(&mut seed) >> 56) as i8,
                    };
                    qs[b * 32 + i] = v;
                    bsum[b] += v as i32;
                }
            }
            Q8x32 {
                qs,
                d,
                bsum,
                hi: Vec::new(),
            }
        })
        .collect()
}

const TEST_SCALES: [(f32, f32); 5] = [
    (1.0, 1.0),
    (-0.75, 0.5),
    (0.0, -1.0),
    (1.0 / 256.0, 2.0),
    (8.0, -4.0),
];

/// Every 256-element super-block `avxvnni` kernel (`Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`,
/// `Q8_0`, `IQ4_XS`) matches its scalar oracle bit-for-bit across single-row, batched, and
/// decoded-row entry points, including adversarial `i8::MIN`/`i8::MAX` activations and `Q8_0`
/// weights filled with `i8::MIN` (`0x80`).
#[test]
fn avxvnni_superblock_kernels_match_scalar_bit_identically() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        return;
    }

    for &(in_f, m) in &[(256usize, 1usize), (512, 3), (768, 7)] {
        let nb = in_f / 256;
        let q8s = adversarial_q8s(in_f, m);

        // Q4_K (single + decoded batch)
        {
            let w = synth_weights(DType::Q4K, 1, in_f, 0x41, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_q4k_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_q4k_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "q4k single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_q4k_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut dec = rows::Q4kDec::default();
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe {
                q4k_decode_row(&w, nb, &mut dec);
                vec_dot_q4k_dec_avxvnni(&dec, &q8s, &mut got);
            }
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q4k dec in_f={in_f} r={r}"
                );
            }
        }

        // Q5_K (single + batch)
        {
            let w = synth_weights(DType::Q5K, 1, in_f, 0x51, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_q5k_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_q5k_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "q5k single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_q5k_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q5k_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q5k batch in_f={in_f} r={r}"
                );
            }
        }

        // Q6_K (single + decoded batch)
        {
            let w = synth_weights(DType::Q6K, 1, in_f, 0x61, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_q6k_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_q6k_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "q6k single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_q6k_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut dec = rows::Q6kDec::default();
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe {
                q6k_decode_avx2(&w, nb, &mut dec);
                vec_dot_q6k_dec_avxvnni(&dec, &q8s, &mut got);
            }
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q6k dec in_f={in_f} r={r}"
                );
            }
        }

        // Q3_K (single + batch)
        {
            let w = synth_weights(DType::Q3K, 1, in_f, 0x31, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_q3k_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_q3k_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "q3k single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_q3k_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q3k_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q3k batch in_f={in_f} r={r}"
                );
            }
        }

        // Q2_K (single + batch)
        {
            let w = synth_weights(DType::Q2K, 1, in_f, 0x21, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_q2k_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_q2k_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "q2k single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_q2k_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q2k_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q2k batch in_f={in_f} r={r}"
                );
            }
        }

        // Q8_0 (single + decoded batch), with both synthetic weights and all-`i8::MIN` weights
        // so `(-128) * (-128)` is explicitly exercised.
        {
            let mut w_min = synth_weights(DType::Q8_0, 1, in_f, 0x81, &TEST_SCALES);
            for blk in w_min.as_chunks_mut::<Q8_0_BYTES>().0 {
                blk[2..Q8_0_BYTES].fill(i8::MIN as u8);
            }
            for (label, w) in [
                (
                    "synth",
                    synth_weights(DType::Q8_0, 1, in_f, 0x82, &TEST_SCALES),
                ),
                ("i8min", w_min),
            ] {
                for (r, q8) in q8s.iter().enumerate() {
                    let want = vec_dot_q8_0_scalar(&w, q8, in_f);
                    // SAFETY: `avx2` and `avxvnni` detected above.
                    let got = unsafe { vec_dot_q8_0_avxvnni(&w, q8, in_f) };
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "q8_0 {label} single in_f={in_f} r={r}"
                    );
                }
                let mut want = vec![0f32; m];
                vec_dot_q8_0_batch_scalar(&w, &q8s, in_f, &mut want);
                let mut dec = rows::Q8_0Dec::default();
                q8_0_decode(&w, nb, &mut dec);
                let mut got = vec![0f32; m];
                // SAFETY: `avx2` and `avxvnni` detected above.
                unsafe { vec_dot_q8_0_dec_avxvnni(&dec, &q8s, &mut got) };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "q8_0 {label} dec in_f={in_f} r={r}"
                    );
                }
            }
        }

        // IQ4_XS (single + batch)
        {
            let w = synth_weights(DType::Iq4Xs, 1, in_f, 0x91, &TEST_SCALES);
            for (r, q8) in q8s.iter().enumerate() {
                let want = vec_dot_iq4xs_scalar(&w, q8, in_f);
                // SAFETY: `avx2` and `avxvnni` detected above.
                let got = unsafe { vec_dot_iq4xs_avxvnni(&w, q8, in_f) };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "iq4xs single in_f={in_f} r={r}"
                );
            }
            let mut want = vec![0f32; m];
            vec_dot_iq4xs_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut got = vec![0f32; m];
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_iq4xs_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "iq4xs batch in_f={in_f} r={r}"
                );
            }
        }
    }
}

/// Every bit-identical `Q8x32` `avxvnni` kernel (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `IQ4_NL`,
/// `MXFP4`, `NVFP4`) matches its scalar oracle bit-for-bit across odd/even block counts,
/// single-token and batched calls, and adversarial `i8::MIN`/`i8::MAX` activations.
#[test]
fn avxvnni_block32_and_fp4_kernels_match_scalar_bit_identically() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        return;
    }

    for &(in_f, m) in &[(32usize, 1usize), (96, 3), (128, 5), (288, 7), (384, 2)] {
        let q8s = adversarial_q8x32s(in_f, m);

        // Q4_0
        {
            let w = synth_weights(DType::Q4_0, 1, in_f, 0x140, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q4_0_32_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q4_0_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q4_0 in_f={in_f} r={r}"
                );
            }
        }

        // Q4_1
        {
            let w = synth_weights(DType::Q4_1, 1, in_f, 0x141, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q4_1_32_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q4_1_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q4_1 in_f={in_f} r={r}"
                );
            }
        }

        // Q5_0 (decoded)
        {
            let w = synth_weights(DType::Q5_0, 1, in_f, 0x150, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q5_0_32_batch_scalar(&w, &q8s, in_f, &mut want);
            let mut dec = rows::Q5_0Dec::default();
            q5_0_expand_codes(&w, in_f / Q5_0_QK, &mut dec);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q5_0_32_dec_avxvnni(&dec, &q8s, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q5_0 in_f={in_f} r={r}"
                );
            }
        }

        // Q5_1
        {
            let w = synth_weights(DType::Q5_1, 1, in_f, 0x151, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q5_1_32_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q5_1_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "q5_1 in_f={in_f} r={r}"
                );
            }
        }

        // Q8_0 (block32): both synthetic and all-`i8::MIN` weights
        {
            let mut w_min = synth_weights(DType::Q8_0, 1, in_f, 0x180, &TEST_SCALES);
            for blk in w_min.as_chunks_mut::<Q8_0_BYTES>().0 {
                blk[2..Q8_0_BYTES].fill(i8::MIN as u8);
            }
            for (label, w) in [
                (
                    "synth",
                    synth_weights(DType::Q8_0, 1, in_f, 0x181, &TEST_SCALES),
                ),
                ("i8min", w_min),
            ] {
                let mut want = vec![0f32; m];
                let mut got = vec![0f32; m];
                vec_dot_q8_0_32_batch_scalar(&w, &q8s, in_f, &mut want);
                // SAFETY: `avx2` and `avxvnni` detected above.
                unsafe { vec_dot_q8_0_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "q8_0_32 {label} in_f={in_f} r={r}"
                    );
                }
            }
        }

        // IQ4_NL
        {
            let w = synth_weights(DType::Iq4Nl, 1, in_f, 0x190, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_iq4nl_32_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_iq4nl_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "iq4nl in_f={in_f} r={r}"
                );
            }
        }

        // MXFP4
        {
            let w = synth_weights(DType::Mxfp4, 1, in_f, 0x191, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_mxfp4_32_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_mxfp4_32_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "mxfp4 in_f={in_f} r={r}"
                );
            }
        }

        // NVFP4 (64-element blocks)
        if in_f % NVFP4_QK == 0 {
            let w = synth_weights(DType::Nvfp4, 1, in_f, 0x192, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_nvfp4_batch_scalar(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_nvfp4_batch_avxvnni(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                assert_eq!(
                    got[r].to_bits(),
                    want[r].to_bits(),
                    "nvfp4 in_f={in_f} r={r}"
                );
            }
        }
    }
}

/// Cross-block vector-accumulated `Q2_0` and `PQ2_0` `avxvnni` kernels match their scalar oracles
/// within `f32` summation tolerance across odd/even block counts and adversarial activations.
#[test]
fn avxvnni_q2_0_kernels_match_scalar_within_tolerance() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni")) {
        return;
    }

    for &(in_f, m) in &[(64usize, 1usize), (128, 5), (256, 7), (384, 2)] {
        let q8s = adversarial_q8x32s(in_f, m);

        // Q2_0 (64-element blocks)
        if in_f % Q2_0_QK == 0 {
            let w = synth_weights(DType::Q2_0, 1, in_f, 0x193, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q2_0_batch_scalar::<Q2_0_QK>(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q2_0_batch_avxvnni::<Q2_0_QK>(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                let bound = (want[r].abs() * 1e-4).max(1e-4);
                assert!(
                    (got[r] - want[r]).abs() <= bound,
                    "q2_0 in_f={in_f} r={r}: got {} vs want {}",
                    got[r],
                    want[r]
                );
            }
        }

        // PQ2_0 (128-element blocks)
        if in_f % PQ2_0_QK == 0 {
            let w = synth_weights(DType::Pq2_0, 1, in_f, 0x194, &TEST_SCALES);
            let mut want = vec![0f32; m];
            let mut got = vec![0f32; m];
            vec_dot_q2_0_batch_scalar::<PQ2_0_QK>(&w, &q8s, in_f, &mut want);
            // SAFETY: `avx2` and `avxvnni` detected above.
            unsafe { vec_dot_q2_0_batch_avxvnni::<PQ2_0_QK>(&w, &q8s, in_f, &mut got) };
            for r in 0..m {
                let bound = (want[r].abs() * 1e-4).max(1e-4);
                assert!(
                    (got[r] - want[r]).abs() <= bound,
                    "pq2_0 in_f={in_f} r={r}: got {} vs want {}",
                    got[r],
                    want[r]
                );
            }
        }
    }
}
