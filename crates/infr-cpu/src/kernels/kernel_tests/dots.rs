//! `kernels/dots.rs`'s tests.

use super::*;

/// `dot_n` must give each `dot` bit for bit, including lengths with a sub-8 tail and the
/// empty vector.
#[test]
fn dot_n_matches_dot_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let a = det_x(n, 5 + n as u64);
        let bs: Vec<Vec<f32>> = (0..4).map(|k| det_x(n, 100 * k + n as u64)).collect();
        let got =
            Dots::resolve::<false>().dot_n(&a, [&bs[0][..], &bs[1][..], &bs[2][..], &bs[3][..]]);
        for (k, b) in bs.iter().enumerate() {
            let want = dot_scalar(&a, b);
            assert_eq!(
                got[k].to_bits(),
                want.to_bits(),
                "n={n} k={k}: {} vs {want}",
                got[k]
            );
        }
    }
}

/// `n` f16 values with their little-endian bytes and their widened f32s.
fn f16_row(n: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let wide: Vec<f32> = det_x(n, seed)
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect();
    let bytes = wide
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    (bytes, wide)
}

/// `dot_n_f16` (every tier this build has) gives `dot` on the widened rows bit for bit, for
/// lengths with a sub-8 tail and the empty vector.
#[test]
fn dot_n_f16_matches_dot_on_widened_rows_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let a = det_x(n, 5 + n as u64);
        let rows: Vec<(Vec<u8>, Vec<f32>)> =
            (0..4).map(|k| f16_row(n, 100 * k + n as u64)).collect();
        let bytes = [
            &rows[0].0[..],
            &rows[1].0[..],
            &rows[2].0[..],
            &rows[3].0[..],
        ];
        // The FMA compilation exists only on a build without FMA, on a CPU that has it.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        let fma = crate::simd::fma::<false>().then(|| {
            // SAFETY: the CPU has AVX2, FMA and F16C, as just checked.
            ("fma", unsafe { dot_n_f16_fma(&a, bytes) })
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let tiers = [
            ("dots", Dots::resolve::<false>().dot_n_f16(&a, bytes)),
            ("scalar", dot_n_f16_scalar(&a, bytes)),
        ]
        .into_iter()
        .chain(fma);
        for (tier, got) in tiers {
            for (k, (bs, wide)) in rows.iter().enumerate() {
                let want = dot_scalar(&a, wide);
                assert_eq!(got[k].to_bits(), want.to_bits(), "{tier} n={n} k={k}");
                let one = dot_f16_scalar(bs, &a);
                assert_eq!(one.to_bits(), want.to_bits(), "dot_f16 n={n} k={k}");
            }
        }
    }
}

/// `axpy_f16` (every tier this build has) gives `axpy` on the widened row bit for bit.
#[test]
fn axpy_f16_matches_axpy_on_widened_row_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let (bytes, wide) = f16_row(n, 3 + n as u64);
        let base = det_x(n, 9 + n as u64);
        let s = 0.37f32;
        let mut want = base.clone();
        axpy_scalar(&mut want, &wide, s);
        let run = |f: &dyn Fn(&mut [f32])| {
            let mut o = base.clone();
            f(&mut o);
            o
        };
        // The FMA compilation exists only on a build without FMA, on a CPU that has it.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        let fma = crate::simd::fma::<false>().then(|| {
            // SAFETY: the CPU has AVX2, FMA and F16C, as just checked.
            ("fma", run(&|o| unsafe { axpy_f16_fma(o, &bytes, s) }))
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let runs = [
            (
                "dots",
                run(&|o| Dots::resolve::<false>().axpy_f16(o, &bytes, s)),
            ),
            ("scalar", run(&|o| axpy_f16_scalar(o, &bytes, s))),
        ]
        .into_iter()
        .chain(fma);
        for (tier, got) in runs {
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{tier} n={n} element {i}");
            }
        }
    }
}

/// `dot_mn` must give each `dot` bit for bit, including lengths with a sub-8 tail and the
/// empty vector.
#[test]
fn dot_mn_matches_dot_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let a_s: Vec<Vec<f32>> = (0..3).map(|m| det_x(n, 7 * m + n as u64)).collect();
        let bs: Vec<Vec<f32>> = (0..4).map(|k| det_x(n, 100 * k + n as u64)).collect();
        let got = Dots::resolve::<false>().dot_mn(
            [&a_s[0][..], &a_s[1][..], &a_s[2][..]],
            [&bs[0][..], &bs[1][..], &bs[2][..], &bs[3][..]],
        );
        for (m, a) in a_s.iter().enumerate() {
            for (k, b) in bs.iter().enumerate() {
                let want = dot_scalar(a, b);
                assert_eq!(
                    got[m][k].to_bits(),
                    want.to_bits(),
                    "n={n} m={m} k={k}: {} vs {want}",
                    got[m][k]
                );
            }
        }
    }
}

/// `dot_mn_f16` (every tier this build has) gives `dot` on the widened rows bit for bit, for
/// lengths with a sub-8 tail and the empty vector.
#[test]
fn dot_mn_f16_matches_dot_on_widened_rows_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let a_s: Vec<Vec<f32>> = (0..4).map(|m| det_x(n, 13 * m + n as u64)).collect();
        let rows: Vec<(Vec<u8>, Vec<f32>)> =
            (0..2).map(|k| f16_row(n, 200 * k + n as u64)).collect();
        let q4 = [&a_s[0][..], &a_s[1][..], &a_s[2][..], &a_s[3][..]];
        let k2 = [&rows[0].0[..], &rows[1].0[..]];
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        let fma = crate::simd::fma::<false>().then(|| {
            // SAFETY: the CPU has AVX2, FMA and F16C, as just checked.
            ("fma", unsafe { dot_mn_f16_fma(q4, k2) })
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let tiers = [
            ("dots", Dots::resolve::<false>().dot_mn_f16(q4, k2)),
            ("scalar", dot_mn_f16_scalar(q4, k2)),
        ]
        .into_iter()
        .chain(fma);
        for (tier, got) in tiers {
            for (m, a) in a_s.iter().enumerate() {
                for (k, (_, wide)) in rows.iter().enumerate() {
                    let want = dot_scalar(a, wide);
                    assert_eq!(
                        got[m][k].to_bits(),
                        want.to_bits(),
                        "{tier} n={n} m={m} k={k}"
                    );
                }
            }
        }
    }
}

/// `axpy_m` gives each accumulator `axpy`'s exact bits across all tail lengths.
#[test]
fn axpy_m_matches_axpy_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let v = det_x(n, 19 + n as u64);
        let bases: Vec<Vec<f32>> = (0..4).map(|m| det_x(n, 31 * m + n as u64)).collect();
        let ss = [0.25f32, -0.37, 0.81, 0.13];
        let wants: Vec<Vec<f32>> = bases
            .iter()
            .zip(ss)
            .map(|(b, s)| {
                let mut o = b.clone();
                axpy_scalar(&mut o, &v, s);
                o
            })
            .collect();
        let mut got = bases.clone();
        let (r0, rest) = got.split_at_mut(1);
        let (r1, rest) = rest.split_at_mut(1);
        let (r2, r3) = rest.split_at_mut(1);
        Dots::resolve::<false>().axpy_m(
            [
                &mut r0[0][..],
                &mut r1[0][..],
                &mut r2[0][..],
                &mut r3[0][..],
            ],
            &v,
            ss,
        );
        for (m, (g, w)) in got.iter().zip(&wants).enumerate() {
            for (i, (gv, wv)) in g.iter().zip(w).enumerate() {
                assert_eq!(gv.to_bits(), wv.to_bits(), "n={n} m={m} element {i}");
            }
        }
    }
}

/// `axpy_m_f16` (every tier this build has) gives each accumulator `axpy` on the widened row bit
/// for bit across all tail lengths.
#[test]
fn axpy_m_f16_matches_axpy_on_widened_row_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let (bytes, wide) = f16_row(n, 23 + n as u64);
        let bases: Vec<Vec<f32>> = (0..4).map(|m| det_x(n, 41 * m + n as u64)).collect();
        let ss = [0.25f32, -0.37, 0.81, 0.13];
        let wants: Vec<Vec<f32>> = bases
            .iter()
            .zip(ss)
            .map(|(b, s)| {
                let mut o = b.clone();
                axpy_scalar(&mut o, &wide, s);
                o
            })
            .collect();
        let run = |f: &dyn Fn([&mut [f32]; 4])| {
            let mut g = bases.clone();
            let (r0, rest) = g.split_at_mut(1);
            let (r1, rest) = rest.split_at_mut(1);
            let (r2, r3) = rest.split_at_mut(1);
            f([
                &mut r0[0][..],
                &mut r1[0][..],
                &mut r2[0][..],
                &mut r3[0][..],
            ]);
            g
        };
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        let fma = crate::simd::fma::<false>().then(|| {
            // SAFETY: the CPU has AVX2, FMA and F16C, as just checked.
            ("fma", run(&|os| unsafe { axpy_m_f16_fma(os, &bytes, ss) }))
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let tiers = [
            (
                "dots",
                run(&|os| Dots::resolve::<false>().axpy_m_f16(os, &bytes, ss)),
            ),
            ("scalar", run(&|os| axpy_m_f16_scalar(os, &bytes, ss))),
        ]
        .into_iter()
        .chain(fma);
        for (tier, got) in tiers {
            for (m, (g, w)) in got.iter().zip(&wants).enumerate() {
                for (i, (gv, wv)) in g.iter().zip(w).enumerate() {
                    assert_eq!(gv.to_bits(), wv.to_bits(), "{tier} n={n} m={m} element {i}");
                }
            }
        }
    }
}

#[test]
fn f16_dot_matches_reference() {
    let n = 257; // odd, exercises the tail past the 8-wide chunks
    let x = det_x(n, 5);
    let wf = det_x(n, 6);
    let wbytes: Vec<u8> = wf
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let wref: Vec<f32> = wf
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32())
        .collect();
    assert!(
        rel_err(
            Dots::resolve::<false>().dot_f16(&wbytes, &x),
            dot_scalar(&wref, &x)
        ) < 1e-4
    );
}

#[test]
fn bf16_dot_matches_reference() {
    let n = 130;
    let x = det_x(n, 7);
    let wf = det_x(n, 8);
    let wbytes: Vec<u8> = wf
        .iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()) // bf16 = top 16 bits
        .collect();
    let wref: Vec<f32> = wf
        .iter()
        .map(|&v| f32::from_bits((v.to_bits() >> 16) << 16))
        .collect();
    // In reference mode, dot_bf16 has the same 8-accumulator chunked structure as `dot`, so on
    // the same bf16-rounded weights it is bit-identical to `dot` — not merely close.
    assert_eq!(
        Dots::resolve_with::<false>(true)
            .dot_bf16(&wbytes, &x)
            .to_bits(),
        dot_scalar(&wref, &x).to_bits(),
        "reference dot_bf16 must match dot's 8-accumulator reduction bit-for-bit",
    );
}

// Reference dot_bf16 must reproduce an explicit 8-accumulator reference, on a vector where that
// order and a single serial accumulator give different bits, so that the match says which order
// ran.
#[test]
fn bf16_dot_is_8_accumulator_reorder() {
    let n = 2050; // many chunks + a tail so lane grouping actually reorders the sum
    let x = det_x(n, 11);
    let wf = det_x(n, 12);
    let wbytes: Vec<u8> = wf
        .iter()
        .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let wref: Vec<f32> = wf
        .iter()
        .map(|&v| f32::from_bits((v.to_bits() >> 16) << 16))
        .collect();

    // Explicit 8-lane reference (mirrors dot/dot_f16).
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        for (j, ac) in acc.iter_mut().enumerate() {
            let i = c * 8 + j;
            *ac = wref[i].mul_add(x[i], *ac);
        }
    }
    let mut want = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        want = wref[i].mul_add(x[i], want);
    }

    // Serial single-accumulator sum of the same terms.
    let mut serial = 0f32;
    for i in 0..n {
        serial = wref[i].mul_add(x[i], serial);
    }

    assert_eq!(
        Dots::resolve_with::<false>(true)
            .dot_bf16(&wbytes, &x)
            .to_bits(),
        want.to_bits(),
        "reference dot_bf16 must equal the 8-accumulator reference bit-for-bit",
    );
    assert_ne!(
        want.to_bits(),
        serial.to_bits(),
        "the vector must tell the 8-accumulator order from a serial chain",
    );
}

/// All tail lengths exercised by the 16-wide AVX-512F dot kernels.
#[cfg(target_arch = "x86_64")]
const AVX512_TAIL_LENGTHS: [usize; 18] = [
    0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
];

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512f_f16_and_bf16_dots_cover_all_tail_lengths_and_edge_cases() {
    if !crate::simd::avx512::<false>() {
        return;
    }
    for n in AVX512_TAIL_LENGTHS {
        let x = det_x(n, 21 + n as u64);
        let wf = det_x(n, 31 + n as u64);
        let f16_bytes: Vec<u8> = wf
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let bf16_bytes: Vec<u8> = wf
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let f16_ref: f64 = wf
            .iter()
            .zip(&x)
            .map(|(&wv, &xv)| half::f16::from_f32(wv).to_f32() as f64 * xv as f64)
            .sum();
        let f16_mag: f64 = wf
            .iter()
            .zip(&x)
            .map(|(&wv, &xv)| (half::f16::from_f32(wv).to_f32() as f64 * xv as f64).abs())
            .sum();
        let bf16_ref: f64 = wf
            .iter()
            .zip(&x)
            .map(|(&wv, &xv)| half::bf16::from_f32(wv).to_f32() as f64 * xv as f64)
            .sum();
        let bf16_mag: f64 = wf
            .iter()
            .zip(&x)
            .map(|(&wv, &xv)| (half::bf16::from_f32(wv).to_f32() as f64 * xv as f64).abs())
            .sum();
        // SAFETY: guarded by `crate::simd::avx512::<false>()` above.
        let got_f16 = unsafe { dot_f16_avx512f(&f16_bytes, &x) };
        let got_bf16 = unsafe { dot_bf16_avx512f(&bf16_bytes, &x) };
        let f16_bound = (n as f64 * f32::EPSILON as f64 * 2.0) * f16_mag + 1e-6;
        let bf16_bound = (n as f64 * f32::EPSILON as f64 * 2.0) * bf16_mag + 1e-6;
        assert!(
            (got_f16 as f64 - f16_ref).abs() <= f16_bound,
            "dot_f16_avx512f n={n}: {got_f16} vs {f16_ref} (bound {f16_bound})"
        );
        assert!(
            (got_bf16 as f64 - bf16_ref).abs() <= bf16_bound,
            "dot_bf16_avx512f n={n}: {got_bf16} vs {bf16_ref} (bound {bf16_bound})"
        );
    }

    // Zeros and NaN propagation.
    let zeros_x = vec![0.0f32; 73];
    let zeros_w = vec![0u8; 73 * 2];
    // SAFETY: guarded above.
    unsafe {
        assert_eq!(dot_f16_avx512f(&zeros_w, &zeros_x), 0.0);
        assert_eq!(dot_bf16_avx512f(&zeros_w, &zeros_x), 0.0);
    }
    let mut nan_x = vec![1.0f32; 73];
    nan_x[41] = f32::NAN;
    let ones_f16: Vec<u8> = (0..73)
        .flat_map(|_| half::f16::from_f32(1.0).to_le_bytes())
        .collect();
    let ones_bf16: Vec<u8> = (0..73)
        .flat_map(|_| half::bf16::from_f32(1.0).to_le_bytes())
        .collect();
    // SAFETY: guarded above.
    unsafe {
        assert!(dot_f16_avx512f(&ones_f16, &nan_x).is_nan());
        assert!(dot_bf16_avx512f(&ones_bf16, &nan_x).is_nan());
    }
}
