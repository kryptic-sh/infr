use super::*;
use crate::quant::{quantize_q8, quantize_q8_32};
// These pack/gemm helpers exist only on x86_64 (AVX2/AVX512-VNNI); the tests that use them
// gate their bodies on the same arch, so the import must be gated too or it fails to resolve
// on aarch64.
#[cfg(target_arch = "x86_64")]
use crate::repack::{
    q4k_gemm_group_out, q4k_pack, q6k_pack_and_gemm_group, GemmOut, PackedTile, MAX_TILE_TOKENS,
};
use infr_core::tensor::DType;
use infr_gguf::dequant::{dequant_block, dequant_codebook};

/// Advances `seed` one step of `rngr::Lcg64` and returns the new state; the callers keep their
/// seeds as plain `u64`.
fn lcg(seed: &mut u64) -> u64 {
    *seed = rngr::Lcg64::new(*seed).next_u64();
    *seed
}
fn det_bytes(n: usize, mut seed: u64) -> Vec<u8> {
    (0..n).map(|_| (lcg(&mut seed) >> 33) as u8).collect()
}
fn det_x(n: usize, mut seed: u64) -> Vec<f32> {
    (0..n)
        .map(|_| ((lcg(&mut seed) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        .collect()
}
fn put_f16(b: &mut [u8], v: f32) {
    b.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
}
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

/// `dot_mn_f16` (every tier this build has) gives each query's `dot` on each widened row bit
/// for bit, for lengths with a sub-8 tail and the empty vector.
#[test]
fn dot_mn_f16_matches_dot_on_widened_rows_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let a_s: Vec<Vec<f32>> = (0..3).map(|m| det_x(n, 7 * m + n as u64)).collect();
        let rows: Vec<(Vec<u8>, Vec<f32>)> =
            (0..4).map(|k| f16_row(n, 100 * k + n as u64)).collect();
        let qs = [&a_s[0][..], &a_s[1][..], &a_s[2][..]];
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
            ("fma", unsafe { dot_mn_f16_fma(qs, bytes) })
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let tiers = [
            ("dots", Dots::resolve::<false>().dot_mn_f16(qs, bytes)),
            ("scalar", dot_mn_f16_scalar(qs, bytes)),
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

/// `axpy_m_f16` (every tier this build has) gives `axpy` of the widened row into each
/// accumulator, with that accumulator's weight, bit for bit.
#[test]
fn axpy_m_f16_matches_axpy_on_widened_row_bitwise() {
    for n in [0usize, 1, 7, 8, 9, 64, 128, 133] {
        let (bytes, wide) = f16_row(n, 3 + n as u64);
        let bases: Vec<Vec<f32>> = (0..3).map(|m| det_x(n, 9 + m + n as u64)).collect();
        let ss = [0.37f32, -1.25, 0.0009];
        let want: Vec<Vec<f32>> = bases
            .iter()
            .zip(ss)
            .map(|(b, s)| {
                let mut o = b.clone();
                axpy_scalar(&mut o, &wide, s);
                o
            })
            .collect();
        let run = |f: &dyn Fn([&mut [f32]; 3])| {
            let mut o = bases.clone();
            let [o0, o1, o2] = &mut o[..] else {
                unreachable!()
            };
            f([o0, o1, o2]);
            o
        };
        // The FMA compilation exists only on a build without FMA, on a CPU that has it.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
        let fma = crate::simd::fma::<false>().then(|| {
            // SAFETY: the CPU has AVX2, FMA and F16C, as just checked.
            ("fma", run(&|os| unsafe { axpy_m_f16_fma(os, &bytes, ss) }))
        });
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "fma"))))]
        let fma = None;
        let runs = [
            (
                "dots",
                run(&|os| Dots::resolve::<false>().axpy_m_f16(os, &bytes, ss)),
            ),
            ("scalar", run(&|os| axpy_m_f16_scalar(os, &bytes, ss))),
        ]
        .into_iter()
        .chain(fma);
        for (tier, got) in runs {
            for (m, (g, w)) in got.iter().zip(&want).enumerate() {
                for (i, (g, w)) in g.iter().zip(w).enumerate() {
                    assert_eq!(g.to_bits(), w.to_bits(), "{tier} n={n} m={m} element {i}");
                }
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

/// The reference activation the integer kernels actually see: `d8 * q8` per super-block.
fn dequant_q8(q8: &Q8) -> Vec<f32> {
    let mut x = vec![0f32; q8.qs.len()];
    for (b, &d) in q8.d.iter().enumerate() {
        for i in 0..256 {
            x[b * 256 + i] = d * q8.qs[b * 256 + i] as f32;
        }
    }
    x
}
/// The reference activation the `_32` native-block int8 kernels actually see: `d*q8` per 32-block.
fn dequant_q8_32(q8: &Q8x32) -> Vec<f32> {
    let mut x = vec![0f32; q8.qs.len()];
    for (b, &d) in q8.d.iter().enumerate() {
        for i in 0..32 {
            x[b * 32 + i] = d * q8.qs[b * 32 + i] as f32;
        }
    }
    x
}
fn rel_err(got: f32, want: f32) -> f32 {
    (got - want).abs() / want.abs().max(1.0)
}

#[test]
fn q4k_dot_matches_dequant_reference() {
    let in_f = 768; // 3 super-blocks
    let nb = in_f / 256;
    let mut w = det_bytes(nb * 144, 1);
    for k in 0..nb {
        put_f16(&mut w[k * 144..k * 144 + 2], 0.05); // d
        put_f16(&mut w[k * 144 + 2..k * 144 + 4], 0.015); // dmin
    }
    let wref = dequant_block(DType::Q4K, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 2));
    let got = vec_dot_q4k::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q4k: got {got}, want {want}");
}

#[test]
fn q6k_dot_matches_dequant_reference() {
    let in_f = 768;
    let nb = in_f / 256;
    let mut w = det_bytes(nb * 210, 3);
    for k in 0..nb {
        put_f16(&mut w[k * 210 + 208..k * 210 + 210], 0.04); // d
    }
    let wref = dequant_block(DType::Q6K, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 4));
    let got = vec_dot_q6k::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q6k: got {got}, want {want}");
}

#[test]
fn q8_0_dot_matches_dequant_reference() {
    // Q8_0: 34 bytes / 32 elems. in_f must be a multiple of 256 (activation super-block size).
    let in_f = 512; // 2 super-blocks = 16 Q8_0 weight blocks
    let nb_w = in_f / 32;
    let mut w = det_bytes(nb_w * 34, 9);
    for k in 0..nb_w {
        put_f16(&mut w[k * 34..k * 34 + 2], 0.03); // d
    }
    let wref = dequant_block(DType::Q8_0, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 10));
    let got = vec_dot_q8_0::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q8_0: got {got}, want {want}");
}

#[test]
fn q5k_dot_matches_dequant_reference() {
    // Q5_K: 176 bytes / 256 elems. in_f must be a multiple of 256.
    let in_f = 512; // 2 Q5K blocks = 2 super-blocks
    let nb = in_f / 256;
    let mut w = det_bytes(nb * 176, 11);
    for k in 0..nb {
        put_f16(&mut w[k * 176..k * 176 + 2], 0.05); // d
        put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01); // dmin
    }
    let wref = dequant_block(DType::Q5K, &w).unwrap();
    let q8 = quantize_q8(&det_x(in_f, 12));
    let got = vec_dot_q5k::<false>(&w, &q8, in_f);
    let want = dot_scalar(&wref, &dequant_q8(&q8));
    assert!(rel_err(got, want) < 1e-3, "q5k: got {got}, want {want}");
}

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

/// The AVX2/AVX-512BW kernels for `vec_dot_q8_0_32_batch` must be BIT-IDENTICAL to the scalar
/// oracle (`_scalar`) — integer dot products have no rounding, so summation order doesn't matter,
/// only the final `d_w * d8 * iprod` formula does, which is shared. Runs whichever SIMD tier this
/// CPU actually has (falls through to the same scalar fn on non-x86 or pre-AVX2 hardware, in which
/// case the assertion is trivially true).
#[test]
fn q6k_pack_gemm_bit_identical_to_batch() {
    #[cfg(target_arch = "x86_64")]
    {
        if !(is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")) {
            // The pack/GEMM pair runs only on the VNNI path; other CPUs take the per-row
            // kernels, which the route tests in lib.rs and moe.rs check on any host.
            eprintln!("SKIP: this CPU lacks AVX-512BW + AVX-512 VNNI");
            return;
        }
        let (in_f, out_f, m) = (512usize, 16usize, 2 * MAX_TILE_TOKENS + 1);
        // Several full token tiles of every width and a remainder, so both passes run.
        assert!(PackedTile::ALL
            .iter()
            .all(|t| m > 2 * t.tokens() && m % t.tokens() != 0));
        let nb256 = in_f / 256;
        let mut w = det_bytes(out_f * nb256 * 210, 90);
        for o in 0..out_f {
            for b in 0..nb256 {
                put_f16(
                    &mut w[(o * nb256 + b) * 210 + 208..(o * nb256 + b) * 210 + 210],
                    0.03,
                );
            }
        }
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let bpr = w.len() / out_f;
        for (g, tile) in (0..out_f / 8).flat_map(|g| PackedTile::ALL.map(|t| (g, t))) {
            let rows = std::array::from_fn(|i| &w[(8 * g + i) * bpr..(8 * g + i + 1) * bpr]);
            let mut cols = vec![0f32; 8 * m];
            let gout = GemmOut::o_major(&mut cols, m);
            unsafe { q6k_pack_and_gemm_group(rows, nb256, &q8s, gout, 0, tile) };
            for i in 0..8 {
                let o = g * 8 + i;
                let mut want = vec![0f32; m];
                vec_dot_q6k_batch::<false>(&w[o * bpr..o * bpr + bpr], &q8s, in_f, &mut want);
                for r in 0..m {
                    assert_eq!(
                        cols[i * m + r].to_bits(),
                        want[r].to_bits(),
                        "q6k pack/gemm g={g} tile={tile} i={i} r={r}: got {}, want {}",
                        cols[i * m + r],
                        want[r],
                    );
                }
            }
        }
    }
}

#[test]
fn q4k_pack_gemm_bit_identical_to_scalar() {
    #[cfg(target_arch = "x86_64")]
    {
        if !(is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")) {
            // The pack/GEMM pair runs only on the VNNI path; other CPUs take the per-row
            // kernels, which the route tests in lib.rs and moe.rs check on any host.
            eprintln!("SKIP: this CPU lacks AVX-512BW + AVX-512 VNNI");
            return;
        }
        let (in_f, out_f, m) = (512usize, 16usize, 2 * MAX_TILE_TOKENS + 1);
        // Several full token tiles of every width and a remainder, so both passes run.
        assert!(PackedTile::ALL
            .iter()
            .all(|t| m > 2 * t.tokens() && m % t.tokens() != 0));
        let nb256 = in_f / 256;
        let mut w = det_bytes(out_f * nb256 * 144, 80);
        for o in 0..out_f {
            for b in 0..nb256 {
                put_f16(
                    &mut w[(o * nb256 + b) * 144..(o * nb256 + b) * 144 + 2],
                    0.02,
                );
                put_f16(
                    &mut w[(o * nb256 + b) * 144 + 2..(o * nb256 + b) * 144 + 4],
                    0.01,
                );
            }
        }
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 81 + r as u64)))
            .collect();
        let pack = unsafe { q4k_pack(&w, in_f, out_f) };
        let bpr = w.len() / out_f;
        let groups = pack.groups.iter().enumerate();
        for ((g, pg), tile) in groups.flat_map(|gp| PackedTile::ALL.map(|t| (gp, t))) {
            let mut cols = vec![0f32; 8 * m];
            let gout = GemmOut::o_major(&mut cols, m);
            unsafe { q4k_gemm_group_out(pg, pack.nb, &q8s, gout, 0, tile) };
            for i in 0..8 {
                let o = g * 8 + i;
                let mut want = vec![0f32; m];
                vec_dot_q4k_batch_scalar(&w[o * bpr..o * bpr + bpr], &q8s, in_f, &mut want);
                for r in 0..m {
                    assert_eq!(
                        cols[i * m + r].to_bits(),
                        want[r].to_bits(),
                        "pack/gemm g={g} tile={tile} i={i} r={r}: got {}, want {}",
                        cols[i * m + r],
                        want[r]
                    );
                }
            }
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

/// SIMD (VNNI/AVX2, whichever this host has) must match the Q2_0-codec scalar oracle
/// bit-for-bit, at both block sizes (`Q2_0`'s 64 and `PQ2_0`'s 128): the integer dot is exact
/// and the per-sub-block f32 accumulation order is identical. Covers a single block,
/// 256-aligned rows, and rows that are not (704 = 11×64, 640 = 5×128); full-random qs so all
/// four 2-bit codes appear (asserted); batch (m>1) and single-row (m=1) dispatch entries.
#[test]
fn q2_0_simd_bit_identical_to_scalar() {
    q2_0_codec_simd_bit_identical_to_scalar::<64>(&[64, 256, 704], 200);
    q2_0_codec_simd_bit_identical_to_scalar::<128>(&[128, 256, 640], 220);
}

fn q2_0_codec_simd_bit_identical_to_scalar<const QK: usize>(in_fs: &[usize], seed: u64) {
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
        let mut simd_out = vec![0f32; m];
        vec_dot_q2_0_batch::<false, QK>(&w, &q8s, in_f, &mut simd_out);
        let mut scalar_out = vec![0f32; m];
        vec_dot_q2_0_batch_scalar::<QK>(&w, &q8s, in_f, &mut scalar_out);
        for r in 0..m {
            assert_eq!(
                simd_out[r].to_bits(),
                scalar_out[r].to_bits(),
                "QK={QK} batch in_f={in_f} row={r}: simd {}, scalar {}",
                simd_out[r],
                scalar_out[r]
            );
        }
        // Single-row (m=1) dispatch must agree too.
        for r in 0..m {
            let mut one = [0f32; 1];
            vec_dot_q2_0_batch::<false, QK>(&w, std::slice::from_ref(&q8s[r]), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                scalar_out[r].to_bits(),
                "QK={QK} single in_f={in_f} row={r}"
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

/// Build `nb` real 20-byte Q4_1 blocks: fixed per-block `d`/`m`, random nibbles (both halves
/// exercised). `d`/`m` land weights at Q4_0 scale so the int8-activation dot tracks the
/// full-precision reference within a tight tolerance.
fn build_q4_1(nb: usize, d: f32, m: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 20, seed);
    for k in 0..nb {
        put_f16(&mut w[k * 20..k * 20 + 2], d);
        put_f16(&mut w[k * 20 + 2..k * 20 + 4], m);
    }
    w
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

/// Build `nb` real 24-byte Q5_1 blocks: fixed per-block `d`/`m`, random `qh`+`qs` (both nibble
/// halves AND the 5th `qh` bit exercised). `d`/`m` land weights at Q4_0 scale so the
/// int8-activation dot tracks the full-precision reference within a tight tolerance.
fn build_q5_1(nb: usize, d: f32, m: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 24, seed);
    for k in 0..nb {
        put_f16(&mut w[k * 24..k * 24 + 2], d);
        put_f16(&mut w[k * 24 + 2..k * 24 + 4], m);
    }
    w
}

/// Count Q5_1 codes that exceed 15 (i.e. the `qh` 5th bit is set) across a built row — used to
/// prove the tests actually exercise the high bit, not just the low nibble.
fn q5_1_codes_over_15(w: &[u8], nb: usize) -> usize {
    let mut n = 0usize;
    for k in 0..nb {
        let blk = &w[k * 24..k * 24 + 24];
        let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
        let qs = &blk[8..24];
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

/// Build `nb` real 18-byte IQ4_NL blocks: fixed per-block `d`, random `qs` nibbles (both halves
/// exercised, every code 0..15 reachable). Any byte pattern is a legal IQ4_NL block.
fn build_iq4nl(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 18, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 18..b * 18 + 2], d);
    }
    w
}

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

/// Build `nb` real 17-byte MXFP4 blocks with the E8M0 scale byte clamped to a narrow band
/// (`127..130` → `d ∈ {0.5, 1, 2}`) so the codebook · f32-activation reference stays well inside
/// f32 range (the full E8M0 range spans 2^-127..2^127, which overflows/underflows the reference
/// dot) AND the per-block `d` dynamic range stays small (4×). A wide `d` spread lets one
/// high-scale block's absolute contribution dwarf the (mean-zero) total, amplifying that block's
/// lossy int8-activation-quant error past the tolerance; keeping the band narrow keeps the
/// end-to-end reference well-conditioned, exactly as IQ4_NL's fixed-`d` reference is. `qs` bytes
/// stay fully random (both nibble halves, every code reachable); the full `e` range is exercised
/// against the scalar oracle by the bit-identity test instead.
fn build_mxfp4_band(nb: usize, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 17, seed);
    for b in 0..nb {
        w[b * 17] = 127 + (w[b * 17] % 3); // e ∈ {127,128,129} → d ∈ {0.5,1,2}
    }
    w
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

/// Build `nb` real 36-byte NVFP4 blocks with the four UE4M3 scale bytes clamped to a moderate
/// band (`64..72` → exp 8, `d ∈ [1.0, 1.875]`) so the codebook · f32-activation reference
/// stays well inside f32 range and the per-sub-block `d` dynamic range stays small (like the
/// MXFP4 band builder). `qs` bytes stay fully random (both nibble halves, every code reachable);
/// the full UE4M3 scale range is exercised against the scalar oracle by the bit-identity test.
fn build_nvfp4_band(nb: usize, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 36, seed);
    for b in 0..nb {
        for s in 0..4usize {
            // exp 8 (bytes 64..71); mantissa spans the low 3 bits → d ∈ [1.0, 1.875]. Keeping the
            // per-sub-block scale spread tight (1.875×) bounds the int8-activation-quant error a
            // wide spread would amplify through the mean-zero (cancelling) codebook dot.
            w[b * 36 + s] = 64 + (w[b * 36 + s] % 8);
        }
    }
    w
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

/// Build `nb` real 136-byte IQ4_XS super-blocks with a fixed `d` and otherwise random (but
/// structurally valid) `scales_h`/`scales_l`/`qs` bytes — any byte pattern is a legal IQ4_XS
/// block (6-bit `ls` from arbitrary bits, 4-bit codes are nibbles 0–15). The full `ls` range
/// (0..63) and every code is exercised — used by the bit-identity oracle test.
fn build_iq4xs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 136, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 136..b * 136 + 2], d);
    }
    w
}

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
        let wref = dequant_codebook(DType::Iq4Xs, &w);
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

/// Build `nb` fully-random 82-byte IQ2_S super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_S block: the grid index is 10-bit into the 1024-entry `IQ2S_GRID`, and the sign /
/// scale bytes are arbitrary — so random bytes exercise the full grid, all `KMASK_IQ2XS` sign
/// combinations, both 4-bit scale nibbles, and every 2-bit `qh` high-bit pattern.
fn build_iq2s_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 82, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 82..b * 82 + 2], d);
    }
    w
}

/// Build well-conditioned IQ2_S blocks: scale nibbles pinned to a narrow band (uniform `dl` →
/// little f32 cancellation) with random grid indices / signs / high bits, so the int8-activation
/// dot tracks the full-precision grid dequant within a tight rel tolerance. (Fully-random blocks
/// can drive `dl` across an 8× range with heavy per-group cancellation, where the activation
/// int8-quant noise legitimately dominates — same reasoning as `build_iq4xs_wc`.)
fn build_iq2s_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 82];
    for b in 0..nb {
        let blk = &mut w[b * 82..b * 82 + 82];
        put_f16(&mut blk[0..2], d);
        // qs [2..66]: grid-idx low bytes [0..32] + sign bytes [32..64], fully random.
        // qh [66..74]: 2-bit high index bits, random for full 10-bit grid coverage.
        for j in 0..72usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // scales [74..82]: both nibbles in a narrow band {6..9} → dl within a ~1.46× spread.
        for j in 0..8usize {
            let lo = 6 + (lcg(&mut seed) >> 40) % 4;
            let hi = 6 + (lcg(&mut seed) >> 40) % 4;
            blk[74 + j] = (lo | (hi << 4)) as u8;
        }
    }
    w
}

/// Batch and single-token IQ2_S kernels share the SAME scalar grid expansion and f32
/// accumulation order, so they must agree to the bit for every row. Fully-random blocks exercise
/// the whole grid / all sign masks. (No SIMD variant exists — the grid gather is inherently
/// scalar — so this bit-identity check stands in for the SIMD-vs-scalar oracle IQ4_XS has.)
#[test]
fn iq2s_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq2s_rand(nb, 0.05, 80);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 81 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq2s_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2s(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq2s batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ2_S kernel must track the FULL-PRECISION
/// grid dequant (`dl·signed_grid`) · f32-activation reference. IQ2_S weights are stored exactly
/// (the grid value IS the weight, no weight-quant loss), so vs the QUANTIZED activation the
/// kernel actually sees, the only slack is f32 accumulation order → tight 1e-3 (isolates the
/// grid+sign+scale decode AND the integer dot — this is the primary correctness proof, no model
/// available). vs the full-precision activation, the looser 3e-2 absorbs the lossy int8
/// activation quant, whose relative error the signed-grid dot's sign cancellation amplifies
/// beyond IQ4_XS's 2e-2. Covers single-row (m=1) and batch (m>1).
#[test]
fn iq2s_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq2s_wc(nb, 0.03, 70);
        let wref = dequant_codebook(DType::Iq2S, &w);
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2s_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq2s batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq2s batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq2s(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq2s single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq2s single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` fully-random 66-byte IQ2_XXS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_XXS block: each 8-bit grid index selects into the 256-entry `IQ2XXS_GRID`, each 7-bit
/// sign index into the 128-entry `KSIGNS_IQ2XS`, and the 4-bit scale magnitude (`aux1>>28`) is
/// arbitrary — so random bytes exercise the full grid, all sign masks, and every scale nibble.
fn build_iq2xxs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 66, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 66..b * 66 + 2], d);
    }
    w
}

/// Build well-conditioned IQ2_XXS blocks: the per-32 scale magnitude (`aux1>>28`, the high nibble
/// of byte `qs[ib32*8+7]`) pinned to a narrow band {6..9} → `db = d*(0.5+mag)*0.25` within a
/// ~1.46× spread, with random grid indices / sign indices, so the int8-activation dot tracks the
/// full-precision grid dequant within a tight rel tolerance. (Fully-random blocks drive `db`
/// across an 8× range with heavy per-group cancellation, where the activation int8-quant noise
/// legitimately dominates — same reasoning as `build_iq2s_wc`.)
fn build_iq2xxs_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 66];
    for b in 0..nb {
        let blk = &mut w[b * 66..b * 66 + 66];
        put_f16(&mut blk[0..2], d);
        // qs[2..66]: 8 sub-blocks × 8 bytes (aux0[4] grid idx + aux1[4] sign+scale), random.
        for j in 0..64usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // Pin scale magnitude of each sub-block: aux1>>28 = high nibble of byte qs[ib32*8+7].
        for ib32 in 0..8usize {
            let mag = 6 + (lcg(&mut seed) >> 40) % 4; // {6..9}
            let byte = 2 + ib32 * 8 + 7;
            blk[byte] = (blk[byte] & 0x0f) | ((mag as u8) << 4);
        }
    }
    w
}

/// Batch and single-token IQ2_XXS kernels share the SAME scalar grid expansion and f32
/// accumulation order, so they must agree to the bit for every row. Fully-random blocks exercise
/// the whole grid / all sign masks. (No SIMD variant exists — the grid gather is inherently
/// scalar — so this bit-identity check stands in for the SIMD-vs-scalar oracle IQ4_XS has.)
#[test]
fn iq2xxs_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq2xxs_rand(nb, 0.05, 80);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 81 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq2xxs_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2xxs(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq2xxs batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ2_XXS kernel must track the FULL-PRECISION
/// grid dequant (`db·signed_grid`) · f32-activation reference. IQ2_XXS weights are stored exactly
/// (the grid value IS the weight, no weight-quant loss), so vs the QUANTIZED activation the kernel
/// actually sees, the only slack is f32 accumulation order → tight 1e-3 (isolates the grid+sign+
/// scale decode AND the integer dot — this is the primary correctness proof, no model available).
/// vs the full-precision activation, the looser 3e-2 absorbs the lossy int8 activation quant,
/// whose relative error the signed-grid dot's sign cancellation amplifies beyond IQ4_XS's 2e-2
/// (same bound IQ2_S uses). Covers single-row (m=1) and batch (m>1).
#[test]
fn iq2xxs_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        // wseed=60 is well-conditioned for the loose full-precision bound: IQ2_XXS packs all 8
        // group elements from ONE grid entry, so per-group sign cancellation is more correlated
        // than IQ2_S and a few weight seeds flake the 3e-2 vs-full-precision check even though the
        // tight quant-ref (the real proof) always holds. 60 keeps worst full-ref rel_err ~9e-3.
        let w = build_iq2xxs_wc(nb, 0.03, 60);
        let wref = dequant_codebook(DType::Iq2Xxs, &w);
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2xxs_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq2xxs batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq2xxs batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq2xxs(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq2xxs single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq2xxs single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` random 66-byte TQ2_0 super-blocks with a fixed `d`. TQ2_0 has NO structural
/// constraints on `qs`: every one of the 64 bytes packs four arbitrary 2-bit codes `q ∈ 0..3`,
/// so fully-random bytes exercise all four code values (→ all `(q − 1) ∈ {−1,0,1,2}` weights) in
/// every block. Only the trailing f16 `d` is pinned.
fn build_tq2_0_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 66, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 66 + 64..b * 66 + 66], d);
    }
    w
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
        vec_dot_tq2_0_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_tq2_0(&w, q8, in_f);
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
        vec_dot_tq2_0_batch(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_tq2_0(&w, q8, in_f);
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

/// Build `nb` random blocks of the TQ1_0 codec on `QK`-element blocks (54-byte TQ1_0 at 256,
/// 28-byte PTQ1_0 at 128) with a fixed `d`. The base-3 packing places NO constraint on
/// `qs`/`qh`: EVERY byte value 0..255 is a legal base-3 packing (the digit extraction
/// `((b·POW3[n])·3 >> 8)` maps any byte to five ternary digits ∈ 0..2), so fully-random bytes
/// exercise all three dequant weight values (`(digit − 1) ∈ {−1,0,1}`) across the block. Only
/// the trailing f16 `d` is pinned.
fn build_tq1_0_rand<const QK: usize>(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let bpb = infr_gguf::block_layout(if QK == 256 {
        DType::Tq1_0
    } else {
        DType::Ptq1_0
    })
    .1;
    assert_eq!(bpb, (QK - 4 * QK / 64) / 5 + QK / 64 + 2);
    let mut w = det_bytes(nb * bpb, seed);
    for b in 0..nb {
        put_f16(&mut w[b * bpb + bpb - 2..b * bpb + bpb], d);
    }
    w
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
        vec_dot_q1_0_batch::<QK>(&w, &q8s, in_f, &mut got);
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
            vec_dot_q1_0_batch::<QK>(&w, std::slice::from_ref(q8), in_f, &mut one);
            assert_eq!(
                one[0].to_bits(),
                got[r].to_bits(),
                "{dt:?} one row in_f={in_f}"
            );
        }
    }
}

/// Build `nb` random blocks of the Q1_0 codec on `QK`-element blocks with a fixed leading `d`:
/// every byte is a legal set of eight sign bits.
fn build_q1_0_rand<const QK: usize>(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let bpb = 2 + QK / 8;
    let mut w = det_bytes(nb * bpb, seed);
    for b in 0..nb {
        put_f16(&mut w[b * bpb..b * bpb + 2], d);
    }
    w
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
        vec_dot_ptq1_0_batch(&w, &q8s, in_f, &mut got);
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
            vec_dot_ptq1_0_batch(&w, std::slice::from_ref(q8), in_f, &mut one);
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
        vec_dot_tq1_0_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_tq1_0(&w, q8, in_f);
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
        vec_dot_tq1_0_batch(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_tq1_0(&w, q8, in_f);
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

/// Build `nb` random 50-byte IQ1_S super-blocks with a fixed `d`. Every generated block is a
/// legal IQ1_S block: `qs[32]` are the low 8 bits of each 11-bit grid index and the `qh[8]`
/// `u16`s supply the high 3 bits per group (`(qh>>3l)&7`) → any 11-bit index ∈ 0..2047 hits the
/// 2048-entry `IQ1S_GRID`. The per-sub-block scale bits `(qh>>12)&7` are drawn across their full
/// 0..7 range and the `0x8000` delta-sign bit across {0,1}, so both `dl` magnitudes and both
/// `delta` signs are exercised (per the TDD requirement).
fn build_iq1s_rand(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 50];
    for b in 0..nb {
        let blk = &mut w[b * 50..b * 50 + 50];
        put_f16(&mut blk[0..2], d);
        // qs[32]: random grid low bytes.
        for j in 0..32usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // qh[16] = 8 × u16 LE. Low 12 bits carry the per-group grid high bits (3 bits each for
        // l=0..3, i.e. bits 0..11); bits 12..14 are the scale, bit 15 the delta sign.
        for ib in 0..8usize {
            let low = (lcg(&mut seed) >> 20) as u16 & 0x0fff;
            let scale = (lcg(&mut seed) % 8) as u16; // (qh>>12)&7 across 0..7 → both dl mags
            let sign = ((lcg(&mut seed) >> 40) & 1) as u16; // 0x8000 across both delta signs
            let qh = low | (scale << 12) | (sign << 15);
            blk[34 + 2 * ib..34 + 2 * ib + 2].copy_from_slice(&qh.to_le_bytes());
        }
    }
    w
}

/// Batch and single-token IQ1_S kernels share the SAME scalar grid expansion and f32
/// accumulation order (incl. the `iprod`/`asum` delta split), so they must agree to the bit for
/// every row. Random valid blocks exercise the whole grid, all scale bits, and both delta signs.
#[test]
fn iq1s_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq1s_rand(nb, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq1s_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq1s(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq1s batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ1_S kernel must track the FULL-PRECISION
/// grid+delta dequant (`dl·(grid+delta)`) · f32-activation reference from `dequant_block`. IQ1_S
/// weights are stored exactly (grid value + fractional delta, no weight-quant loss), so vs the
/// QUANTIZED activation the kernel actually sees, the only slack is f32 accumulation order → tight
/// 1e-3. This isolates the grid+delta+scale decode, the integer `iprod` dot, AND the `delta·asum`
/// split (the wrinkle vs IQ2_XXS) as the primary correctness proof (no model available). vs the
/// full-precision activation, the looser 3e-2 absorbs the lossy int8 activation quant. Covers
/// single-row (m=1) and batch (m>1). Seed 267 is well-conditioned for the loose full-ref bound
/// (worst full-ref rel_err ~2.4e-3; fully-random weight seeds routinely drive it past 3e-2 as the
/// small {-1,0,1} grid values + ±0.125 delta make per-group sign cancellation dominate the int8
/// activation-quant noise — the tight quant-ref bound below is the real proof and holds for any).
#[test]
fn iq1s_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq1s_rand(nb, 0.05, 267);
        let wref = dequant_block(DType::Iq1S, &w).unwrap();
        // Sanity: reference spans nonzero grid values.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq1s_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq1s batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq1s batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq1s(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq1s single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq1s single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` random 56-byte IQ1_M super-blocks with a fixed `d`. Every generated block is a
/// legal IQ1_M block: `qs[32]` supply the low 8 bits of each grid index and each `qh` byte's low
/// bits supply the 3 high bits (`(qh<<8|<<4)&0x700`) per group → any 11-bit index ∈ 0..2047 hits
/// the 2048-entry `IQ1S_GRID`. The four `u16` scale words carry random 12-bit low halves (so the
/// per-16 `dl1`/`dl2` nibbles `(sc >> {0,3,6,9}) & 7` span 0..7) with `d`'s f16 bits packed into
/// their high nibbles (the `dequant` d-extraction round-trips). The `qh` `0x08`/`0x80` delta
/// bits are drawn fully random so both per-8 delta signs are exercised (per the TDD requirement).
fn build_iq1m_rand(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let d_bits = half::f16::from_f32(d).to_bits();
    let mut w = vec![0u8; nb * 56];
    for b in 0..nb {
        let blk = &mut w[b * 56..b * 56 + 56];
        // qs[32]: random grid low bytes.
        for j in 0..32usize {
            blk[j] = (lcg(&mut seed) >> 33) as u8;
        }
        // qh[16]: random — low 3 bits = grid high, bit3/bit7 = delta signs, bits4-6 = grid high.
        for j in 0..16usize {
            blk[32 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // scales[8] = 4 × u16 LE. Low 12 bits carry the per-16 scale nibbles; the high nibble of
        // word i carries nibble i of d_bits so `dequant`'s d-extraction reconstructs `d`.
        for i in 0..4usize {
            let low = (lcg(&mut seed) >> 20) as u16 & 0x0fff;
            let d_nib = (d_bits >> (4 * i)) & 0xf;
            let sc = low | (d_nib << 12);
            blk[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&sc.to_le_bytes());
        }
    }
    w
}

/// Batch and single-token IQ1_M kernels share the SAME scalar grid expansion and f32
/// accumulation order (incl. the per-16 `dl` and per-8 `delta·asum` split), so they must agree to
/// the bit for every row. Random valid blocks exercise the whole grid, all scale nibbles, and
/// both per-8 delta signs.
#[test]
fn iq1m_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq1m_rand(nb, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq1m_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq1m(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq1m batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ1_M kernel must track the FULL-PRECISION
/// grid+delta dequant (`dl·(grid+delta)`) · f32-activation reference from `dequant_block`. IQ1_M
/// weights are stored exactly (grid value + fractional delta, no weight-quant loss), so vs the
/// QUANTIZED activation the kernel actually sees, the only slack is f32 accumulation order → tight
/// 1e-3. This isolates the d-extraction (bit-packed f16), the per-16 `dl1`/`dl2` selection, the
/// per-8 delta decode, the grid decode, the integer `iprod` dot, AND the `delta·asum` split as the
/// primary correctness proof (no model available). vs the full-precision activation, the looser
/// 3e-2 absorbs the lossy int8 activation quant. Covers single-row (m=1) and batch (m>1). Seed 5
/// is well-conditioned for the loose full-ref bound (worst ~3.7e-3; the {-1,0,1} grid + ±0.125 make
/// per-group sign cancellation dominate int8 activation-quant noise, so fully-random seeds can
/// drive the full-ref rel_err past 3e-2 — the tight quant-ref bound is the real proof; holds any).
#[test]
fn iq1m_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq1m_rand(nb, 0.05, 5);
        let wref = dequant_block(DType::Iq1M, &w).unwrap();
        // Sanity: reference spans nonzero grid values.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq1m_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq1m batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq1m batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq1m(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq1m single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq1m single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` fully-random 74-byte IQ2_XS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ2_XS block: each `u16` in `qs` splits into a 9-bit grid index (`&511`) into the
/// 512-entry `IQ2XS_GRID` and a 7-bit sign index (`>>9`) into the 128-entry `KSIGNS_IQ2XS`, and
/// the scale bytes are arbitrary — so random bytes exercise the full grid, all sign masks, and
/// both 4-bit scale nibbles.
fn build_iq2xs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 74, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 74..b * 74 + 2], d);
    }
    w
}

/// Build well-conditioned IQ2_XS blocks: scale nibbles pinned to a narrow band (uniform `dl` →
/// little f32 cancellation) with random grid / sign indices, so the int8-activation dot tracks
/// the full-precision grid dequant within a tight rel tolerance. (Fully-random blocks can drive
/// `dl` across an 8× range with heavy per-group cancellation, where the activation int8-quant
/// noise legitimately dominates — same reasoning as `build_iq2s_wc`.)
fn build_iq2xs_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 74];
    for b in 0..nb {
        let blk = &mut w[b * 74..b * 74 + 74];
        put_f16(&mut blk[0..2], d);
        // qs [2..66]: 32 u16 = 9-bit grid idx + 7-bit sign idx, fully random.
        for j in 0..64usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // scales [66..74]: both nibbles in a narrow band {6..9} → dl within a ~1.46× spread.
        for j in 0..8usize {
            let lo = 6 + (lcg(&mut seed) >> 40) % 4;
            let hi = 6 + (lcg(&mut seed) >> 40) % 4;
            blk[66 + j] = (lo | (hi << 4)) as u8;
        }
    }
    w
}

/// Batch and single-token IQ2_XS kernels share the SAME scalar grid expansion and f32
/// accumulation order, so they must agree to the bit for every row. Fully-random blocks exercise
/// the whole grid / all sign masks. (No SIMD variant exists — the grid gather is inherently
/// scalar — so this bit-identity check stands in for the SIMD-vs-scalar oracle IQ4_XS has.)
#[test]
fn iq2xs_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq2xs_rand(nb, 0.05, 80);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 81 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq2xs_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2xs(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq2xs batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ2_XS kernel must track the FULL-PRECISION
/// grid dequant (`dl·signed_grid`) · f32-activation reference. IQ2_XS weights are stored exactly
/// (the grid value IS the weight, no weight-quant loss), so vs the QUANTIZED activation the kernel
/// actually sees, the only slack is f32 accumulation order → tight 1e-3 (isolates the grid+sign+
/// scale decode AND the integer dot — this is the primary correctness proof, no model available).
/// vs the full-precision activation, the looser 3e-2 absorbs the lossy int8 activation quant,
/// whose relative error the signed-grid dot's sign cancellation amplifies beyond IQ4_XS's 2e-2
/// (same bound IQ2_S/IQ2_XXS use). Covers single-row (m=1) and batch (m>1).
#[test]
fn iq2xs_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        // wseed=60 is well-conditioned for the loose full-precision bound (worst full-ref
        // rel_err ~4.4e-3): a few weight seeds drive heavier per-group sign cancellation and flake
        // the 3e-2 vs-full-precision check even though the tight quant-ref (the real proof) always
        // holds regardless of seed.
        let w = build_iq2xs_wc(nb, 0.03, 60);
        let wref = dequant_codebook(DType::Iq2Xs, &w);
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2xs_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq2xs batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq2xs batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq2xs(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq2xs single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq2xs single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` fully-random 110-byte IQ3_S super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ3_S block: each grid index is 9-bit (8 low bits from `qs`, 1 high bit from `qh`) into
/// the 512-entry `IQ3S_GRID`, and the sign / scale bytes are arbitrary — so random bytes exercise
/// the full grid, all `KMASK_IQ2XS` sign combinations, both 4-bit scale nibbles, and every `qh`
/// high-bit pattern.
fn build_iq3s_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 110, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 110..b * 110 + 2], d);
    }
    w
}

/// Build well-conditioned IQ3_S blocks: scale nibbles pinned to a narrow band {5..8} (`db =
/// d*(1+2*s)` → dl within a ~1.55× spread) with random grid indices / signs / high bits, so the
/// int8-activation dot tracks the full-precision grid dequant within a tight rel tolerance.
/// (Fully-random blocks drive `dl` across a wide range with heavy per-group cancellation, where
/// the activation int8-quant noise legitimately dominates — same reasoning as `build_iq2s_wc`.)
fn build_iq3s_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 110];
    for b in 0..nb {
        let blk = &mut w[b * 110..b * 110 + 110];
        put_f16(&mut blk[0..2], d);
        // qs[2..66] + qh[66..74] + signs[74..106] = 104 random bytes (full grid / all signs).
        for j in 0..104usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // scales[106..110]: both nibbles in {5..8} → db within a ~1.55× spread.
        for j in 0..4usize {
            let lo = 5 + (lcg(&mut seed) >> 40) % 4;
            let hi = 5 + (lcg(&mut seed) >> 40) % 4;
            blk[106 + j] = (lo | (hi << 4)) as u8;
        }
    }
    w
}

/// Batch and single-token IQ3_S kernels share the SAME scalar grid expansion and f32 accumulation
/// order, so they must agree to the bit for every row. Fully-random blocks exercise the whole
/// grid / all sign masks. (No SIMD variant exists — the grid gather is inherently scalar — so this
/// bit-identity check stands in for the SIMD-vs-scalar oracle.)
#[test]
fn iq3s_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq3s_rand(nb, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq3s_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq3s(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq3s batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ3_S kernel must track the FULL-PRECISION
/// grid dequant (`db·signed_grid`) · f32-activation reference. IQ3_S weights are stored exactly
/// (the grid value IS the weight, no weight-quant loss), so vs the QUANTIZED activation the kernel
/// actually sees, the only slack is f32 accumulation order → tight 1e-3 (isolates the
/// grid+sign+scale decode AND the integer dot — this is the primary correctness proof, no model
/// available). vs the full-precision activation, the looser 3e-2 absorbs the lossy int8 activation
/// quant, whose relative error the signed-grid dot's sign cancellation amplifies. Covers
/// single-row (m=1) and batch (m>1).
#[test]
fn iq3s_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        // Seed 70 is well-conditioned (max full-ref rel err ~0.005 across all rows / in_f) — a
        // handful of seeds drive `dl` cancellation that legitimately inflates the int8-activation
        // error past 3e-2, same as IQ2_S; the tight quant-ref bound below holds for ALL seeds.
        let w = build_iq3s_wc(nb, 0.02, 70);
        let wref = dequant_codebook(DType::Iq3S, &w);
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq3s_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq3s batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq3s batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq3s(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq3s single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq3s single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` fully-random 98-byte IQ3_XXS super-blocks with a fixed `d`. Every byte pattern is a
/// legal IQ3_XXS block: each grid index is an 8-bit index into the 256-entry `IQ3XXS_GRID`, and
/// the scales-and-signs `aux32` words are arbitrary — so random bytes exercise the full grid, all
/// `KMASK_IQ2XS` sign combinations (via every `KSIGNS_IQ2XS` entry) and every top-nibble scale.
fn build_iq3xxs_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 98, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 98..b * 98 + 2], d);
    }
    w
}

/// Build well-conditioned IQ3_XXS blocks: the per-32 scale nibble (`aux32 >> 28`) pinned to a
/// narrow band {6..9} (`db = d*(0.5+s)*0.5` → dl within a ~1.36× spread) with random grid indices
/// and random 7-bit sign fields, so the int8-activation dot tracks the full-precision grid dequant
/// within a tight rel tolerance. (Fully-random blocks drive `dl` across a wide range with heavy
/// per-group cancellation, where the activation int8-quant noise legitimately dominates — same
/// reasoning as `build_iq3s_wc`.)
fn build_iq3xxs_wc(nb: usize, d: f32, mut seed: u64) -> Vec<u8> {
    let mut w = vec![0u8; nb * 98];
    for b in 0..nb {
        let blk = &mut w[b * 98..b * 98 + 98];
        put_f16(&mut blk[0..2], d);
        // qs[2..66] = 64 random grid-index bytes (full grid coverage).
        for j in 0..64usize {
            blk[2 + j] = (lcg(&mut seed) >> 33) as u8;
        }
        // sas[66..98] = 8 × u32 (aux32). Randomize the 28-bit sign region (four 7-bit fields),
        // then pin the top nibble (scale) into {6..9} → db within a ~1.36× spread.
        for ib32 in 0..8usize {
            let signs = (lcg(&mut seed) as u32) & 0x0FFF_FFFF;
            let scale = 6 + ((lcg(&mut seed) >> 40) % 4) as u32;
            let aux32 = signs | (scale << 28);
            blk[66 + 4 * ib32..66 + 4 * ib32 + 4].copy_from_slice(&aux32.to_le_bytes());
        }
    }
    w
}

/// Batch and single-token IQ3_XXS kernels share the SAME scalar grid expansion and f32
/// accumulation order, so they must agree to the bit for every row. Fully-random blocks exercise
/// the whole grid / all sign masks. (No SIMD variant exists — the grid gather is inherently scalar
/// — so this bit-identity check stands in for the SIMD-vs-scalar oracle.)
#[test]
fn iq3xxs_batch_matches_single() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        let w = build_iq3xxs_rand(nb, 0.05, 90);
        let m = 5usize;
        let q8s: Vec<Q8> = (0..m)
            .map(|r| quantize_q8(&det_x(in_f, 91 + r as u64)))
            .collect();
        let mut batch_out = vec![0f32; m];
        vec_dot_iq3xxs_batch(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq3xxs(&w, q8, in_f);
            assert_eq!(
                batch_out[r].to_bits(),
                single.to_bits(),
                "iq3xxs batch vs single in_f={in_f} row={r}: batch {}, single {single}",
                batch_out[r]
            );
        }
    }
}

/// End-to-end tolerance-parity: the int8-activation IQ3_XXS kernel must track the FULL-PRECISION
/// grid dequant (`db·signed_grid`) · f32-activation reference. IQ3_XXS weights are stored exactly
/// (the grid value IS the weight, no weight-quant loss), so vs the QUANTIZED activation the kernel
/// actually sees, the only slack is f32 accumulation order → tight 1e-3 (isolates the
/// grid+sign+scale decode AND the integer dot — this is the primary correctness proof, no model
/// available). vs the full-precision activation, the looser 3e-2 absorbs the lossy int8 activation
/// quant, whose relative error the signed-grid dot's sign cancellation amplifies. Covers
/// single-row (m=1) and batch (m>1).
#[test]
fn iq3xxs_matches_dequant_reference() {
    for in_f in [256usize, 512] {
        let nb = in_f / 256;
        // Seed 70 is well-conditioned (max full-ref rel err well under 3e-2 across all rows /
        // in_f) — a handful of seeds drive `dl` cancellation that legitimately inflates the
        // int8-activation error past 3e-2, same as IQ3_S; the tight quant-ref bound holds for ALL
        // seeds.
        let w = build_iq3xxs_wc(nb, 0.02, 70);
        let wref = dequant_codebook(DType::Iq3Xxs, &w);
        // Sanity: reference spans nonzero grid values / scale range.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq3xxs_batch(&w, &q8s, in_f, &mut got);
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got[r], want_q) < 1e-3,
                "iq3xxs batch(quant-ref) in_f={in_f} row={r}: got {}, want {want_q}",
                got[r]
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got[r], want_f) < 3e-2,
                "iq3xxs batch(full-ref) in_f={in_f} row={r}: got {}, want {want_f}",
                got[r]
            );
        }
        // Single-row (m=1).
        for (r, (x, q8)) in xs.iter().zip(q8s.iter()).enumerate() {
            let got1 = vec_dot_iq3xxs(&w, q8, in_f);
            let want_q = dot_scalar(&wref, &dequant_q8(q8));
            assert!(
                rel_err(got1, want_q) < 1e-3,
                "iq3xxs single(quant-ref) in_f={in_f} row={r}: got {got1}, want {want_q}"
            );
            let want_f = dot_scalar(&wref, x);
            assert!(
                rel_err(got1, want_f) < 3e-2,
                "iq3xxs single(full-ref) in_f={in_f} row={r}: got {got1}, want {want_f}"
            );
        }
    }
}

/// Build `nb` fully-random 84-byte Q2_K super-blocks with fixed `d`/`dmin` — every scale nibble
/// (0–15), min nibble (0–15) and 2-bit code (0–3) is exercised. Any byte pattern is a legal
/// Q2_K block. Used by the bit-identity oracle test.
fn build_q2k_rand(nb: usize, d: f32, dmin: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 84, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 84 + 80..b * 84 + 82], d);
        put_f16(&mut w[b * 84 + 82..b * 84 + 84], dmin);
    }
    w
}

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
        for is in 0..16usize {
            let scale = 2 + 2 * ((lcg(&mut s) >> 40) % 2); // {2, 4}
            let minv = scale * 3 / 2; // {3, 6} = 1.5·scale → zero-mean weight
            blk[is] = (scale | (minv << 4)) as u8;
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

/// Build `nb` fully-random 110-byte Q3_K super-blocks with fixed `d` — every 2-bit `qs` field,
/// `hmask` bit-plane and 6-bit packed scale is exercised (any byte pattern is a legal Q3_K
/// block). Used by the bit-identity oracle test.
fn build_q3k_rand(nb: usize, d: f32, seed: u64) -> Vec<u8> {
    let mut w = det_bytes(nb * 110, seed);
    for b in 0..nb {
        put_f16(&mut w[b * 110 + 108..b * 110 + 110], d);
    }
    w
}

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

// #2: the 256-block debug_assert fires when in_f is not a multiple of 256 (debug builds).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must be a multiple of 256")]
fn q4k_non_multiple_of_256_debug_asserts() {
    let q8 = quantize_q8(&det_x(256, 1));
    let w = det_bytes(144, 2);
    let _ = vec_dot_q4k::<false>(&w, &q8, 200); // 200 % 256 != 0
}

// #4: q4k_decode_row reproduces the inline scalar decode bit-for-bit on a sample row.
#[cfg(target_arch = "x86_64")]
#[test]
fn q4k_decode_row_matches_scalar_decode() {
    if !is_x86_feature_detected!("avx2") {
        return; // helper is avx2-gated; nothing to check on this host
    }
    let nb = 3usize;
    let mut row = det_bytes(nb * 144, 99);
    for b in 0..nb {
        put_f16(&mut row[b * 144..b * 144 + 2], 0.05);
        put_f16(&mut row[b * 144 + 2..b * 144 + 4], 0.015);
    }
    let mut dec = rows::Q4kDec::default();
    // SAFETY: AVX2 was detected above.
    unsafe { q4k_decode_row(&row, nb, &mut dec) };
    let (d_arr, dmin_arr, sc_arr, m_arr, q4_flat) = (dec.d, dec.dmin, dec.sc, dec.m, dec.q4);
    for b in 0..nb {
        let blk = &row[b * 144..b * 144 + 144];
        assert_eq!(d_arr[b].to_bits(), rdf16(&blk[0..2]).to_bits());
        assert_eq!(dmin_arr[b].to_bits(), rdf16(&blk[2..4]).to_bits());
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for s in 0..8usize {
            let (sc, mv) = k4(s, scales);
            assert_eq!(sc_arr[b][s], sc, "sc mismatch b={b} s={s}");
            assert_eq!(m_arr[b][s], mv, "m mismatch b={b} s={s}");
            let hi = s % 2 == 1;
            let half = s / 2;
            let qbyte = &qs[half * 32..half * 32 + 32];
            for l in 0..32 {
                let want = if hi { qbyte[l] >> 4 } else { qbyte[l] & 0xF };
                assert_eq!(
                    q4_flat[b * 256 + s * 32 + l],
                    want,
                    "flat b={b} s={s} l={l}"
                );
            }
        }
    }
}

// ── Batch kernel bit-identity tests ──────────────────────────────────────
//
// For each quant type, assert that `vec_dot_qXk_batch` produces the same
// f32 bits as calling `vec_dot_qXk` per-activation on every token.

#[test]
fn q4k_batch_bit_identical_to_single() {
    let in_f = 512; // 2 super-blocks
    let nb = in_f / 256;
    let m = 7usize; // odd count to test non-power-of-2
    let mut w = det_bytes(nb * 144, 20);
    for k in 0..nb {
        put_f16(&mut w[k * 144..k * 144 + 2], 0.05);
        put_f16(&mut w[k * 144 + 2..k * 144 + 4], 0.015);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 30 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q4k_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q4k::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q4k batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}

#[test]
fn q6k_batch_bit_identical_to_single() {
    let in_f = 512;
    let nb = in_f / 256;
    let m = 5usize;
    let mut w = det_bytes(nb * 210, 21);
    for k in 0..nb {
        put_f16(&mut w[k * 210 + 208..k * 210 + 210], 0.04);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 40 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q6k_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q6k::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q6k batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}

#[test]
fn q8_0_batch_bit_identical_to_single() {
    let in_f = 512; // 2 super-blocks = 16 Q8_0 weight blocks
    let nb_w = in_f / 32;
    let m = 6usize;
    let mut w = det_bytes(nb_w * 34, 22);
    for k in 0..nb_w {
        put_f16(&mut w[k * 34..k * 34 + 2], 0.03);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 50 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q8_0_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q8_0::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q8_0 batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}

#[test]
fn q5k_batch_bit_identical_to_single() {
    let in_f = 512;
    let nb = in_f / 256;
    let m = 4usize;
    let mut w = det_bytes(nb * 176, 23);
    for k in 0..nb {
        put_f16(&mut w[k * 176..k * 176 + 2], 0.05);
        put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01);
    }
    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 60 + r as u64)))
        .collect();
    let mut batch_out = vec![0f32; m];
    vec_dot_q5k_batch::<false>(&w, &q8s, in_f, &mut batch_out);
    for r in 0..m {
        let want = vec_dot_q5k::<false>(&w, &q8s[r], in_f);
        assert_eq!(
            batch_out[r].to_bits(),
            want.to_bits(),
            "q5k batch[{r}]: got {}, want {}",
            batch_out[r],
            want,
        );
    }
}

/// Assert the 8-row tile produces bit-identical results to `vec_dot_q4k` per (row, token).
/// Uses 11 rows to exercise the full remainder path: 8-row tile + 2-row pair + 1-row tail.
#[test]
fn q4k_batch8_bit_identical_to_single() {
    let n_rows = 11usize; // 8 + 2-row-pair + 1-row-tail
    let in_f = 512; // 2 super-blocks
    let nb = in_f / 256;
    let m = 9usize; // non-power-of-2 token count

    // Build n_rows random weight rows with valid f16 d/dmin.
    let ws: Vec<Vec<u8>> = (0..n_rows)
        .map(|i| {
            let mut w = det_bytes(nb * 144, 100 + i as u64);
            for k in 0..nb {
                put_f16(&mut w[k * 144..k * 144 + 2], 0.05);
                put_f16(&mut w[k * 144 + 2..k * 144 + 4], 0.015);
            }
            w
        })
        .collect();

    let q8s: Vec<Q8> = (0..m)
        .map(|r| quantize_q8(&det_x(in_f, 200 + r as u64)))
        .collect();

    // Reference: vec_dot_q4k per (row, token) — the scalar single-token oracle.
    let want: Vec<Vec<f32>> = (0..n_rows)
        .map(|i| {
            (0..m)
                .map(|r| vec_dot_q4k::<false>(&ws[i], &q8s[r], in_f))
                .collect()
        })
        .collect();

    // Test the 8-row tile for rows 0..8.
    let mut got0 = vec![0f32; m];
    let mut got1 = vec![0f32; m];
    let mut got2 = vec![0f32; m];
    let mut got3 = vec![0f32; m];
    let mut got4 = vec![0f32; m];
    let mut got5 = vec![0f32; m];
    let mut got6 = vec![0f32; m];
    let mut got7 = vec![0f32; m];
    vec_dot_q4k_batch8::<false>(
        [
            &ws[0], &ws[1], &ws[2], &ws[3], &ws[4], &ws[5], &ws[6], &ws[7],
        ],
        &q8s,
        in_f,
        [
            &mut got0, &mut got1, &mut got2, &mut got3, &mut got4, &mut got5, &mut got6, &mut got7,
        ],
    );

    // Test 2-row remainder (rows 8..10) — same path as the dispatch remainder.
    let mut got8 = vec![0f32; m];
    let mut got9 = vec![0f32; m];
    vec_dot_q4k_batch2::<false>(&ws[8], &ws[9], &q8s, in_f, &mut got8, &mut got9);

    // Test 1-row tail (row 10).
    let mut got10 = vec![0f32; m];
    vec_dot_q4k_batch::<false>(&ws[10], &q8s, in_f, &mut got10);

    let got_all: [&Vec<f32>; 11] = [
        &got0, &got1, &got2, &got3, &got4, &got5, &got6, &got7, &got8, &got9, &got10,
    ];
    for i in 0..n_rows {
        for r in 0..m {
            assert_eq!(
                got_all[i][r].to_bits(),
                want[i][r].to_bits(),
                "q4k_batch8 row {i} token {r}: got {}, want {}",
                got_all[i][r],
                want[i][r],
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

        // m>1 batch entry: the arm the dispatch's `else if q8_0_blk32` branch calls.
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

// ── Op::Linear dispatch: awkward-in_f coverage for EVERY weight quant dtype ───────────────
//
// The Q8_0 bug lived in the `Op::Linear` DISPATCH (lib.rs), not in a kernel: the executor
// picked the 256-superblock `quantize_q8` activation for a NATIVE 32-block Q8_0 weight, and
// `quantize_q8`/`vec_dot_q8_0`'s `nb = in_f/256` then silently dropped the sub-256 tail
// (gemma3-1b's `in_f = 1152 = 4.5×256` → summed only 1024/1152 ≈ 89%). The kernel-direct
// tests above cannot see a *routing* mistake — only driving the real graph executor can. This
// test builds a small `Op::Linear` graph per dtype and runs it through the actual
// `CpuBackend::execute` path at a format-valid but non-256 (or non-super-block) `in_f`, for
// BOTH the m==1 (single-row) and m>1 (batch) dispatch arms, and checks the output against the
// full-precision `dequant_block`·f32-activation reference. The only error source is the lossy
// int8 activation quant, so the tolerance is 2e-2 of the output's dynamic range — a ~11%
// truncation shifts every output far past that.
//
// Confirmed to catch the class: on the pre-fix code, Q8_0 @ in_f=1152 routes to
// `quantize_q8` + `vec_dot_q8_0` (256-block), which sum `floor(1152/256)*256 = 1024` elements
// — every output deviates ~11% (≫ the 2e-2 bound) so the test fails. (In debug it also trips
// the `in_f % 256` assert now on `vec_dot_q8_0`.) Post-fix it routes to the 32-block
// `vec_dot_q8_0_32_batch` and passes.
#[test]
fn op_linear_dispatch_awkward_in_f_all_quants() {
    use crate::CpuBackend;
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::TensorDesc;

    // f32 reference: out[r*out_f + o] = Σ_k x[r*in_f+k] · w[o*in_f+k].
    fn ref_linear(x: &[f32], w: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * out_f];
        for r in 0..m {
            for o in 0..out_f {
                out[r * out_f + o] =
                    dot_scalar(&w[o * in_f..o * in_f + in_f], &x[r * in_f..r * in_f + in_f]);
            }
        }
        out
    }

    // Drive ONE Op::Linear through the real CPU graph executor and read the Output back.
    fn run_linear(
        dtype: DType,
        wbytes: &[u8],
        xs: &[f32],
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Vec<f32> {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
        let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let be = CpuBackend::new();
        let alloc_upload = |bytes: &[u8]| -> Box<dyn infr_core::backend::Buffer> {
            let b = be
                .alloc(bytes.len().max(4), BufferUsage::Activations)
                .unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = alloc_upload(bytemuck::cast_slice(xs));
        let wb = alloc_upload(wbytes);
        let ob = be
            .alloc((m * out_f * 4).max(4), BufferUsage::Activations)
            .unwrap();
        let mut binds = Bindings::new();
        binds.bind(x, xb.as_ref());
        binds.bind(w, wb.as_ref());
        binds.bind(dst, ob.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &binds).unwrap();
        let mut bytes = vec![0u8; m * out_f * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    }

    // Valid GGUF bytes for `tb` format-blocks (the whole [out_f, in_f] tensor is just a flat run
    // of blocks). Reuses the per-dtype block builders the kernel tests already validate; the
    // few "legacy" formats without a helper are trivial (fixed f16 scale + random codes).
    fn synth(dtype: DType, tb: usize) -> Vec<u8> {
        let put_scale = |bpb: usize, doff: usize, dval: f32, seed: u64| -> Vec<u8> {
            let mut w = det_bytes(tb * bpb, seed);
            for k in 0..tb {
                put_f16(&mut w[k * bpb + doff..k * bpb + doff + 2], dval);
            }
            w
        };
        match dtype {
            DType::Q4_0 => put_scale(18, 0, 0.03, 501),
            DType::Q5_0 => put_scale(22, 0, 0.03, 502),
            DType::Q8_0 => put_scale(34, 0, 0.03, 503),
            DType::Q2_0 => put_scale(18, 0, 0.03, 504),
            DType::Pq2_0 => put_scale(34, 0, 0.03, 525),
            DType::Q6K => put_scale(210, 208, 0.04, 505),
            DType::Q4K => {
                let mut w = det_bytes(tb * 144, 506);
                for k in 0..tb {
                    put_f16(&mut w[k * 144..k * 144 + 2], 0.05);
                    put_f16(&mut w[k * 144 + 2..k * 144 + 4], 0.015);
                }
                w
            }
            DType::Q5K => {
                let mut w = det_bytes(tb * 176, 507);
                for k in 0..tb {
                    put_f16(&mut w[k * 176..k * 176 + 2], 0.05);
                    put_f16(&mut w[k * 176 + 2..k * 176 + 4], 0.01);
                }
                w
            }
            DType::Q4_1 => build_q4_1(tb, 0.02, -0.01, 508),
            DType::Q5_1 => build_q5_1(tb, 0.02, -0.01, 509),
            DType::Q2K => build_q2k_rand(tb, 0.05, 0.015, 510),
            DType::Q3K => build_q3k_rand(tb, 0.05, 511),
            DType::Iq4Nl => build_iq4nl(tb, 0.02, 512),
            DType::Iq4Xs => build_iq4xs_rand(tb, 0.05, 513),
            DType::Iq2S => build_iq2s_rand(tb, 0.05, 514),
            DType::Iq2Xs => build_iq2xs_rand(tb, 0.05, 515),
            DType::Iq2Xxs => build_iq2xxs_rand(tb, 0.05, 516),
            DType::Iq3S => build_iq3s_rand(tb, 0.05, 517),
            DType::Iq3Xxs => build_iq3xxs_rand(tb, 0.05, 518),
            DType::Iq1S => build_iq1s_rand(tb, 0.05, 519),
            DType::Iq1M => build_iq1m_rand(tb, 0.05, 520),
            DType::Tq1_0 => build_tq1_0_rand::<256>(tb, 0.05, 521),
            DType::Ptq1_0 => build_tq1_0_rand::<128>(tb, 0.05, 526),
            DType::Q1_0 => build_q1_0_rand::<128>(tb, 0.05, 527),
            DType::Pq1_0 => build_q1_0_rand::<64>(tb, 0.05, 528),
            DType::Tq2_0 => build_tq2_0_rand(tb, 0.05, 522),
            // `_band` variants clamp the per-block exponent/scale to a narrow range: the
            // fully-random `e`/UE4M3 byte spans 2^±127, which overflows the f32 reference dot.
            DType::Mxfp4 => build_mxfp4_band(tb, 523),
            DType::Nvfp4 => build_nvfp4_band(tb, 524),
            other => panic!("synth: unhandled dtype {other:?}"),
        }
    }

    // (dtype, weight-block elems, awkward in_f set). Every in_f is a whole number of weight
    // blocks (format-valid) but deliberately NOT super-block-friendly — the exact shape that
    // exposed the Q8_0 mis-route: 1152/320 are ×32 not ×256; 128/320 are ×64 not ×256.
    let cases: &[(DType, usize, &[usize])] = &[
        // 32-block quants → Q8x32 activation; in_f ×32 but not ×256.
        (DType::Q4_0, 32, &[1152, 320]),
        (DType::Q4_1, 32, &[1152, 320]),
        (DType::Q5_0, 32, &[1152, 320]),
        (DType::Q5_1, 32, &[1152, 320]),
        (DType::Q8_0, 32, &[1152, 320]),
        (DType::Iq4Nl, 32, &[1152, 320]),
        (DType::Mxfp4, 32, &[1152, 320]),
        // 64-block quants → Q8x32 activation, 2 sub-blocks/block; in_f ×64 but not ×256.
        (DType::Q2_0, 64, &[128, 320]),
        (DType::Nvfp4, 64, &[128, 320]),
        // 128-block PQ2_0 and PTQ1_0 → Q8x32 activation, 4 sub-blocks/block; in_f ×128 but
        // not ×256.
        (DType::Pq2_0, 128, &[128, 384]),
        (DType::Ptq1_0, 128, &[128, 384]),
        (DType::Q1_0, 128, &[128, 384]),
        // 64-block PQ1_0 → Q8x32 activation, 2 sub-blocks/block; in_f ×64 but not ×128.
        (DType::Pq1_0, 64, &[64, 320]),
        // 256-block quants → Q8 super-block activation; both in_f are ×256 (all valid).
        (DType::Q4K, 256, &[256, 512]),
        (DType::Q5K, 256, &[256, 512]),
        (DType::Q6K, 256, &[256, 512]),
        (DType::Q2K, 256, &[256, 512]),
        (DType::Q3K, 256, &[256, 512]),
        (DType::Iq4Xs, 256, &[256, 512]),
        (DType::Iq2S, 256, &[256, 512]),
        (DType::Iq2Xs, 256, &[256, 512]),
        (DType::Iq2Xxs, 256, &[256, 512]),
        (DType::Iq3S, 256, &[256, 512]),
        (DType::Iq3Xxs, 256, &[256, 512]),
        (DType::Iq1S, 256, &[256, 512]),
        (DType::Iq1M, 256, &[256, 512]),
        (DType::Tq1_0, 256, &[256, 512]),
        (DType::Tq2_0, 256, &[256, 512]),
    ];

    // out_f = 13: odd and > 8, so the m>1 arm exercises Q4_K/Q6_K's 8-row batch group PLUS the
    // 2-row pair and the odd single-row remainder tails.
    let out_f = 13usize;
    for &(dtype, blk, in_fs) in cases {
        for &in_f in in_fs {
            let tb = out_f * (in_f / blk);
            let wbytes = synth(dtype, tb);
            let wref = dequant_block(dtype, &wbytes).unwrap();
            assert_eq!(wref.len(), out_f * in_f, "{dtype:?}: dequant length");
            for &m in &[1usize, 5] {
                let xs = det_x(m * in_f, 900 + in_f as u64 + m as u64);
                let got = run_linear(dtype, &wbytes, &xs, m, in_f, out_f);
                let reference = ref_linear(&xs, &wref, m, in_f, out_f);
                // Absolute tolerance = 2e-2 × the output's dynamic range: robust to isolated
                // near-zero (cancelled) outputs, yet a truncated/mis-routed dot moves the
                // large-magnitude outputs by a big fraction of that range and is caught.
                let scale = reference.iter().fold(1e-3f32, |a, &v| a.max(v.abs()));
                for (i, (&g_i, &r_i)) in got.iter().zip(reference.iter()).enumerate() {
                    let diff = (g_i - r_i).abs();
                    assert!(
                        diff <= 2e-2 * scale,
                        "{dtype:?} in_f={in_f} m={m} out[{i}]: got {g_i}, want {r_i} (|diff| {diff} > {})",
                        2e-2 * scale,
                    );
                }
            }
        }
    }
}

// ── SIMD tier agreement ────────────────────────────────────────────────────────────────────
//
// Every `vec_dot_*` is a runtime dispatch (avx512vnni → avx512bw → avx2 → scalar), so a plain
// test run would only exercise the top tier the test box has. `tier_tests` runs every family
// through its dispatcher at every tier the host has and holds it to the scalar tier's bits;
// the tests below pin particular kernels' edge cases.

/// The AVX-512BW single-row Q4_K and Q6_K kernels fold the scales into the widening
/// multiply but keep the integer sums exact, so they must give the scalar kernels' bits, not
/// just a close value: over several rows and widths of one to eight super-blocks, with an
/// activation whose first block is zero (`d = 0`) where there are several, and at the edges
/// of the scale, code and activation ranges, where an intermediate would saturate first.
#[cfg(target_arch = "x86_64")]
#[test]
fn q4k_q6k_avx512bw_match_the_scalar_kernels_bitwise() {
    if !is_x86_feature_detected!("avx512bw") {
        eprintln!("SKIP q4k_q6k_avx512bw_match_the_scalar_kernels_bitwise: no avx512bw");
        return;
    }
    let mut ran = 0;
    for nb in [1usize, 3, 8] {
        let in_f = nb * 256;
        // A zeroed first block (`d = 0` there) once the row has other blocks to carry it.
        let mut xs = vec![det_x(in_f, 0x5CA1E + nb as u64)];
        if nb > 1 {
            let mut x0 = det_x(in_f, 0xB17 + nb as u64);
            x0[..256].fill(0.0);
            xs.push(x0);
        }
        for x in xs {
            let q8 = quantize_q8(&x);
            for seed in 0..6u32 {
                let w4 = infr_testkit::synth_weight(DType::Q4K, in_f, 0x4B + seed);
                let w6 = infr_testkit::synth_weight(DType::Q6K, in_f, 0x6B + seed);
                let (s4, v4) = (vec_dot_q4k_scalar(&w4, &q8, in_f), unsafe {
                    vec_dot_q4k_avx512bw(&w4, &q8, in_f)
                });
                let (s6, v6) = (vec_dot_q6k_scalar(&w6, &q8, in_f), unsafe {
                    vec_dot_q6k_avx512bw(&w6, &q8, in_f)
                });
                assert_eq!(
                    v4.to_bits(),
                    s4.to_bits(),
                    "q4k nb={nb} seed={seed}: {v4} vs {s4}"
                );
                assert_eq!(
                    v6.to_bits(),
                    s6.to_bits(),
                    "q6k nb={nb} seed={seed}: {v6} vs {s6}"
                );
                assert!(s4 != 0.0 && s6 != 0.0, "vacuous case nb={nb} seed={seed}");
                ran += 1;
            }
        }
    }
    assert_eq!(ran, 30);

    // The ranges' edges: every 6-bit scale and min at 63 (Q4_K), every int8 scale at 127 and
    // at -128 (Q6_K), codes all at their top (15 / 63), all zero and mixed, against
    // activations that quantize to +127 everywhere, -127 everywhere and alternating.
    let nb = 2usize;
    let in_f = nb * 256;
    let acts: [Vec<f32>; 3] = [
        vec![1.0; in_f],
        vec![-1.0; in_f],
        (0..in_f)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect(),
    ];
    let mut edges = 0;
    for x in &acts {
        let q8 = quantize_q8(x);
        assert!(
            q8.qs.iter().all(|&q| q.abs() == 127),
            "activation is not at its edge"
        );
        for code in [0xFFu8, 0x00, 0xA5] {
            let mut w4 = vec![code; nb * 144];
            for b in 0..nb {
                put_f16(&mut w4[b * 144..b * 144 + 2], 0.75);
                put_f16(&mut w4[b * 144 + 2..b * 144 + 4], 0.5);
                w4[b * 144 + 4..b * 144 + 16].fill(0xFF);
            }
            let s4 = vec_dot_q4k_scalar(&w4, &q8, in_f);
            let v4 = unsafe { vec_dot_q4k_avx512bw(&w4, &q8, in_f) };
            assert_eq!(
                v4.to_bits(),
                s4.to_bits(),
                "q4k code {code:#x}: {v4} vs {s4}"
            );
            for scale in [127u8, 0x80] {
                let mut w6 = vec![code; nb * 210];
                for b in 0..nb {
                    w6[b * 210 + 192..b * 210 + 208].fill(scale);
                    put_f16(&mut w6[b * 210 + 208..b * 210 + 210], 0.25);
                }
                let s6 = vec_dot_q6k_scalar(&w6, &q8, in_f);
                let v6 = unsafe { vec_dot_q6k_avx512bw(&w6, &q8, in_f) };
                assert_eq!(
                    v6.to_bits(),
                    s6.to_bits(),
                    "q6k code {code:#x} scale {scale:#x}: {v6} vs {s6}"
                );
                edges += 1;
            }
        }
    }
    assert_eq!(edges, 18);
}

/// `k4_all` unpacks every scale/min pair `k4` does, for arbitrary scale bytes.
#[cfg(target_arch = "x86_64")]
#[test]
fn k4_all_matches_k4() {
    for seed in 0..64u64 {
        let scales = det_bytes(12, 0xC0FFEE + seed);
        let (sc, m) = k4_all(&scales);
        for s in 0..8 {
            let want = k4(s, &scales);
            let got = ((sc >> (8 * s)) as u8 as u32, (m >> (8 * s)) as u8 as u32);
            assert_eq!(got, want, "seed {seed} sub-block {s}");
        }
    }
}

/// Short slices must panic in BOTH debug and `--release` builds across all 19 x86 SIMD
/// `vec_dot` kernels supported on this host instead of executing out-of-bounds wide loads.
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_simd_vec_dot_kernels_reject_short_slices_in_release() {
    let assert_panics = |label: &str, f: Box<dyn FnOnce() + std::panic::UnwindSafe>| {
        let res = std::panic::catch_unwind(f);
        assert!(res.is_err(), "{label}: short slice did not panic");
    };

    let has_avx2 = crate::simd::avx2::<false>();
    let has_avx512 = crate::simd::avx512::<false>();
    let has_vnni = crate::simd::vnni::<false>();

    // 256-super-block Q8_0 (2 kernels: avx2, avx512bw) — test both short q8.qs and short row.
    let in_f_256 = 256usize;
    let q8_full = quantize_q8(&det_x(in_f_256, 701));
    let mut q8_short = q8_full.clone();
    q8_short.qs.pop();
    let w_q8_full = det_bytes(8 * 34, 702);
    let w_q8_short = &w_q8_full[..w_q8_full.len() - 1];

    if has_avx2 {
        assert_panics(
            "vec_dot_q8_0_avx2 short qs",
            Box::new({
                let w = w_q8_full.clone();
                let q = q8_short.clone();
                move || unsafe {
                    let _ = vec_dot_q8_0_avx2(&w, &q, in_f_256);
                }
            }),
        );
        assert_panics(
            "vec_dot_q8_0_avx2 short row",
            Box::new({
                let w = w_q8_short.to_vec();
                let q = q8_full.clone();
                move || unsafe {
                    let _ = vec_dot_q8_0_avx2(&w, &q, in_f_256);
                }
            }),
        );
    }
    if has_avx512 {
        assert_panics(
            "vec_dot_q8_0_avx512bw short qs",
            Box::new({
                let w = w_q8_full.clone();
                let q = q8_short.clone();
                move || unsafe {
                    let _ = vec_dot_q8_0_avx512bw(&w, &q, in_f_256);
                }
            }),
        );
        assert_panics(
            "vec_dot_q8_0_avx512bw short row",
            Box::new({
                let w = w_q8_short.to_vec();
                let q = q8_full.clone();
                move || unsafe {
                    let _ = vec_dot_q8_0_avx512bw(&w, &q, in_f_256);
                }
            }),
        );
    }

    // Native 32/64-block batch kernels (17 kernels across 8 families).
    let in_f_128 = 128usize; // multiple of 32, 64, and 128
    let q32_full = quantize_q8_32(&det_x(in_f_128, 703));
    let mut q32_short = q32_full.clone();
    q32_short.qs.pop();

    macro_rules! check_batch32 {
        ($cond:expr, $name:literal, $fn:expr, $row_bytes:expr) => {
            if $cond {
                let w_full = det_bytes($row_bytes, 704);
                let w_short = w_full[..w_full.len() - 1].to_vec();
                let q_short = vec![q32_short.clone()];
                let q_full = vec![q32_full.clone()];
                assert_panics(
                    concat!($name, " short qs"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        unsafe { $fn(&w_full, &q_short, in_f_128, &mut out) };
                    }),
                );
                assert_panics(
                    concat!($name, " short row"),
                    Box::new(move || {
                        let mut out = [0.0f32];
                        unsafe { $fn(&w_short, &q_full, in_f_128, &mut out) };
                    }),
                );
            }
        };
    }

    check_batch32!(
        has_avx2,
        "vec_dot_q8_0_32_batch_avx2",
        vec_dot_q8_0_32_batch_avx2,
        4 * 34
    );
    check_batch32!(
        has_avx512,
        "vec_dot_q8_0_32_batch_avx512bw",
        vec_dot_q8_0_32_batch_avx512bw,
        4 * 34
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q8_0_32_batch_vnni",
        vec_dot_q8_0_32_batch_vnni,
        4 * 34
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q4_0_32_batch_avx2",
        vec_dot_q4_0_32_batch_avx2,
        4 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q4_0_32_batch_vnni",
        vec_dot_q4_0_32_batch_vnni,
        4 * 18
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q2_0_batch_avx2<64>",
        vec_dot_q2_0_batch_avx2::<64>,
        2 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q2_0_batch_vnni<64>",
        vec_dot_q2_0_batch_vnni::<64>,
        2 * 18
    );
    check_batch32!(
        has_avx2,
        "vec_dot_q2_0_batch_avx2<128>",
        vec_dot_q2_0_batch_avx2::<128>,
        34
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q2_0_batch_vnni<128>",
        vec_dot_q2_0_batch_vnni::<128>,
        34
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q4_1_32_batch_avx2",
        vec_dot_q4_1_32_batch_avx2,
        4 * 20
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q4_1_32_batch_vnni",
        vec_dot_q4_1_32_batch_vnni,
        4 * 20
    );

    check_batch32!(
        has_avx2,
        "vec_dot_q5_1_32_batch_avx2",
        vec_dot_q5_1_32_batch_avx2,
        4 * 24
    );
    check_batch32!(
        has_vnni,
        "vec_dot_q5_1_32_batch_vnni",
        vec_dot_q5_1_32_batch_vnni,
        4 * 24
    );

    check_batch32!(
        has_avx2,
        "vec_dot_iq4nl_32_batch_avx2",
        vec_dot_iq4nl_32_batch_avx2,
        4 * 18
    );
    check_batch32!(
        has_vnni,
        "vec_dot_iq4nl_32_batch_vnni",
        vec_dot_iq4nl_32_batch_vnni,
        4 * 18
    );

    check_batch32!(
        has_avx2,
        "vec_dot_mxfp4_32_batch_avx2",
        vec_dot_mxfp4_32_batch_avx2,
        4 * 17
    );
    check_batch32!(
        has_vnni,
        "vec_dot_mxfp4_32_batch_vnni",
        vec_dot_mxfp4_32_batch_vnni,
        4 * 17
    );

    check_batch32!(
        has_avx2,
        "vec_dot_nvfp4_batch_avx2",
        vec_dot_nvfp4_batch_avx2,
        2 * 36
    );
    check_batch32!(
        has_vnni,
        "vec_dot_nvfp4_batch_vnni",
        vec_dot_nvfp4_batch_vnni,
        2 * 36
    );
}

/// Dispatcher-level `#[should_panic]` tests proving short slices panic in release builds on
/// every architecture (SIMD guard on x86_64, slice bounds on NEON/scalar).
#[test]
#[should_panic]
fn vec_dot_q8_0_panics_on_short_activation_in_release() {
    let mut q8 = quantize_q8(&det_x(256, 710));
    q8.qs.pop();
    let w = det_bytes(8 * 34, 711);
    let _ = vec_dot_q8_0::<false>(&w, &q8, 256);
}

#[test]
#[should_panic]
fn vec_dot_q8_0_32_batch_panics_on_short_weight_row_in_release() {
    let q32 = [quantize_q8_32(&det_x(64, 712))];
    let w = det_bytes(2 * 34 - 1, 713);
    let mut out = [0.0f32];
    vec_dot_q8_0_32_batch::<false>(&w, &q32, 64, &mut out);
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
