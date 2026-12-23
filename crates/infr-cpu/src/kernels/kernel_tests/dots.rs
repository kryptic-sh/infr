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
    // dot_bf16 now uses the same 8-accumulator chunked structure as `dot`, so on the same
    // bf16-rounded weights it is bit-identical to `dot` — not merely close.
    assert_eq!(
        Dots::resolve::<false>().dot_bf16(&wbytes, &x).to_bits(),
        dot_scalar(&wref, &x).to_bits(),
        "dot_bf16 must match dot's 8-accumulator reduction bit-for-bit",
    );
}

// #1: dot_bf16 must reproduce an explicit 8-accumulator reference (the new structure) and
// that reduction order must differ from the old single serial accumulator on this vector —
// documenting that the bf16 result changed bit-for-bit (a legitimate float reorder).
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

    // Old serial single-accumulator reference (what dot_bf16 used to compute).
    let mut serial = 0f32;
    for i in 0..n {
        serial = wref[i].mul_add(x[i], serial);
    }

    assert_eq!(
        Dots::resolve::<false>().dot_bf16(&wbytes, &x).to_bits(),
        want.to_bits(),
        "dot_bf16 must equal the 8-accumulator reference bit-for-bit",
    );
    assert_ne!(
        want.to_bits(),
        serial.to_bits(),
        "8-accumulator reorder must differ from the old serial chain (bf16 golden shifts)",
    );
}
