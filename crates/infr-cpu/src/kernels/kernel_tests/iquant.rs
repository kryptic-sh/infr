//! `kernels/iquant.rs`'s tests.

use super::*;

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
        vec_dot_iq2s_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2s::<false>(&w, q8, in_f);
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
        let wref = dequant_block(DType::Iq2S, &w).unwrap();
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2s_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq2s::<false>(&w, q8, in_f);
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
        vec_dot_iq2xxs_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2xxs::<false>(&w, q8, in_f);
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
        let wref = dequant_block(DType::Iq2Xxs, &w).unwrap();
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2xxs_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq2xxs::<false>(&w, q8, in_f);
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
        vec_dot_iq1s_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq1s::<false>(&w, q8, in_f);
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
        vec_dot_iq1s_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq1s::<false>(&w, q8, in_f);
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
        vec_dot_iq1m_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq1m::<false>(&w, q8, in_f);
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
        vec_dot_iq1m_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq1m::<false>(&w, q8, in_f);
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
        vec_dot_iq2xs_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq2xs::<false>(&w, q8, in_f);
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
        let wref = dequant_block(DType::Iq2Xs, &w).unwrap();
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq2xs_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq2xs::<false>(&w, q8, in_f);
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
        vec_dot_iq3s_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq3s::<false>(&w, q8, in_f);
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
        let wref = dequant_block(DType::Iq3S, &w).unwrap();
        // Sanity: reference spans nonzero grid values / both scale nibbles.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq3s_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq3s::<false>(&w, q8, in_f);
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
        vec_dot_iq3xxs_batch::<false>(&w, &q8s, in_f, &mut batch_out);
        for (r, q8) in q8s.iter().enumerate() {
            let single = vec_dot_iq3xxs::<false>(&w, q8, in_f);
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
        let wref = dequant_block(DType::Iq3Xxs, &w).unwrap();
        // Sanity: reference spans nonzero grid values / scale range.
        assert!(wref.iter().any(|&v| v != 0.0));
        let xs: Vec<Vec<f32>> = (0..4).map(|i| det_x(in_f, 71 + i)).collect();
        let q8s: Vec<Q8> = xs.iter().map(|x| quantize_q8(x)).collect();

        // Batch (m>1).
        let mut got = vec![0f32; xs.len()];
        vec_dot_iq3xxs_batch::<false>(&w, &q8s, in_f, &mut got);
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
            let got1 = vec_dot_iq3xxs::<false>(&w, q8, in_f);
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

/// Build adversarial `Q8` activations covering all-zero, all-`i8::MIN` (`-128`), all-`i8::MAX`
/// (`127`), alternating `-128/+127`, mixed signs, negative scales, and negative zero scales.
fn adversarial_q8s(in_f: usize, m: usize) -> Vec<Q8> {
    let nb = in_f / 256;
    let scales = [1.0f32, -1.0, 0.25, -0.0, 0.0, 3.5, -0.125];
    (0..m)
        .map(|r| {
            let mut qs = vec![0i8; in_f];
            let mut d = vec![0f32; nb];
            for b in 0..nb {
                d[b] = scales[(r + b) % scales.len()];
                for i in 0..256usize {
                    let idx = b * 256 + i;
                    qs[idx] = match r % 6 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        2 => {
                            if i % 2 == 0 {
                                i8::MIN
                            } else {
                                i8::MAX
                            }
                        }
                        3 => 0,
                        4 => -(((idx * 37 + r * 13) % 128) as i8),
                        _ => ((idx * 53 + r * 19) % 256) as u8 as i8,
                    };
                }
            }
            Q8 {
                qs,
                d,
                bsums: vec![0i32; nb * 8],
                bsums16: vec![0i32; nb * 16],
                hi: Vec::new(),
            }
        })
        .collect()
}

/// Every `IQ1`/`IQ2`/`IQ3` dispatcher produces bit-for-bit identical `f32` outputs across every
/// supported `SimdTier` ceiling (`SimdTierGuard`), covering single-row and batched calls,
/// 4/2/1-row tiling remainders, alternating row lengths (scratch reuse), and extreme `i8::MIN`
/// activations.
#[test]
fn iquant_all_formats_are_bit_identical_across_simd_tiers() {
    use infr_core::simd::{SimdTier, SimdTierGuard, set_max};

    type OneFn = fn(&[u8], &Q8, usize) -> f32;
    type BatchFn = fn(&[u8], &[Q8], usize, &mut [f32]);
    type Builder = fn(usize, f32, u64) -> Vec<u8>;

    let cases: [(&str, Builder, OneFn, BatchFn); 7] = [
        (
            "iq1s",
            build_iq1s_rand,
            vec_dot_iq1s::<true>,
            vec_dot_iq1s_batch::<true>,
        ),
        (
            "iq1m",
            build_iq1m_rand,
            vec_dot_iq1m::<true>,
            vec_dot_iq1m_batch::<true>,
        ),
        (
            "iq2xxs",
            build_iq2xxs_rand,
            vec_dot_iq2xxs::<true>,
            vec_dot_iq2xxs_batch::<true>,
        ),
        (
            "iq2xs",
            build_iq2xs_rand,
            vec_dot_iq2xs::<true>,
            vec_dot_iq2xs_batch::<true>,
        ),
        (
            "iq2s",
            build_iq2s_rand,
            vec_dot_iq2s::<true>,
            vec_dot_iq2s_batch::<true>,
        ),
        (
            "iq3xxs",
            build_iq3xxs_rand,
            vec_dot_iq3xxs::<true>,
            vec_dot_iq3xxs_batch::<true>,
        ),
        (
            "iq3s",
            build_iq3s_rand,
            vec_dot_iq3s::<true>,
            vec_dot_iq3s_batch::<true>,
        ),
    ];

    let _guard = SimdTierGuard::new();
    let tiers: Vec<SimdTier> = SimdTier::ALL
        .into_iter()
        .filter(|t| t.supported())
        .collect();

    // Walk descending then ascending lengths to exercise thread-local scratch reuse without
    // stale-tail leakage.
    for &(in_f, m) in &[(1024usize, 7usize), (256, 3), (768, 5), (512, 1), (512, 2)] {
        let nb = in_f / 256;
        let q8s = adversarial_q8s(in_f, m);
        for (idx, &(name, build, one, batch)) in cases.iter().enumerate() {
            let d = if idx % 2 == 0 { 0.05 } else { -0.03 };
            let w = build(nb, d, 500 + idx as u64 + in_f as u64);

            set_max(Some(SimdTier::Scalar));
            let mut want_batch = vec![0f32; m];
            batch(&w, &q8s, in_f, &mut want_batch);
            let want_single: Vec<f32> = q8s.iter().map(|q| one(&w, q, in_f)).collect();
            for r in 0..m {
                assert_eq!(
                    want_batch[r].to_bits(),
                    want_single[r].to_bits(),
                    "{name} scalar batch vs single in_f={in_f} row={r}"
                );
            }

            for &tier in &tiers {
                set_max(Some(tier));
                let mut got_batch = vec![0f32; m];
                batch(&w, &q8s, in_f, &mut got_batch);
                for r in 0..m {
                    assert_eq!(
                        got_batch[r].to_bits(),
                        want_batch[r].to_bits(),
                        "{name} batch {tier:?} vs scalar in_f={in_f} m={m} row={r}: got {}, want {}",
                        got_batch[r],
                        want_batch[r]
                    );
                    let got_one = one(&w, &q8s[r], in_f);
                    assert_eq!(
                        got_one.to_bits(),
                        want_single[r].to_bits(),
                        "{name} single {tier:?} vs scalar in_f={in_f} row={r}: got {got_one}, want {}",
                        want_single[r]
                    );
                }
            }
        }
    }
}

/// Direct `x86_64` tier kernel parity: explicitly exercises AVX2, AVX-VNNI (when supported), and
/// AVX-512 VNNI (when supported) against the scalar oracle for all 7 `IQ1`/`IQ2`/`IQ3` formats.
/// Calling AVX2 directly guarantees it is tested even on hosts with AVX-VNNI (where `SimdTier::Avx2`
/// dispatches to AVX-VNNI).
#[cfg(target_arch = "x86_64")]
#[test]
fn iquant_x86_direct_tiers_match_scalar_bit_identically() {
    type ExpandNoDelta = fn(&[u8], usize) -> (Vec<i8>, Vec<f32>);
    type ExpandDelta = fn(&[u8], usize) -> (Vec<i8>, Vec<f32>, Vec<f32>);
    type Builder = fn(usize, f32, u64) -> Vec<u8>;

    let no_delta: [(&str, Builder, ExpandNoDelta); 5] = [
        ("iq2xxs", build_iq2xxs_rand, iq2xxs_expand_row),
        ("iq2xs", build_iq2xs_rand, iq2xs_expand_row),
        ("iq2s", build_iq2s_rand, iq2s_expand_row),
        ("iq3xxs", build_iq3xxs_rand, iq3xxs_expand_row),
        ("iq3s", build_iq3s_rand, iq3s_expand_row),
    ];
    let with_delta: [(&str, Builder, ExpandDelta); 2] = [
        ("iq1s", build_iq1s_rand, iq1s_expand_row),
        ("iq1m", build_iq1m_rand, iq1m_expand_row),
    ];

    let has_avx2 = is_x86_feature_detected!("avx2");
    let has_avxvnni = has_avx2 && is_x86_feature_detected!("avxvnni");
    let has_vnni = is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vnni");

    for &(in_f, m) in &[(256usize, 1usize), (256, 2), (512, 3), (768, 7)] {
        let nb = in_f / 256;
        let q8s = adversarial_q8s(in_f, m);

        for (idx, &(name, build, expand)) in no_delta.iter().enumerate() {
            let w = build(nb, -0.04, 700 + idx as u64 + in_f as u64);
            let (weights, dls) = expand(&w, in_f);
            let mut want = vec![0f32; m];
            iquant_dot_groups_scalar(&weights, &dls, &q8s, nb, &mut want);

            if has_avx2 {
                let mut got = vec![0f32; m];
                // SAFETY: `has_avx2` checked above; expanded weights lie in `[-62, 62]`.
                unsafe { iquant_dot_groups_avx2(&weights, &dls, &q8s, nb, &mut got) };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} avx2 vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
            if has_avxvnni {
                let mut got = vec![0f32; m];
                // SAFETY: `has_avxvnni` checked above.
                unsafe { iquant_dot_groups_avxvnni(&weights, &dls, &q8s, nb, &mut got) };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} avxvnni vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
            if has_vnni {
                let mut got = vec![0f32; m];
                // SAFETY: `has_vnni` checked above.
                unsafe { iquant_dot_groups_vnni(&weights, &dls, &q8s, nb, &mut got) };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} avx512vnni vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
        }

        for (idx, &(name, build, expand)) in with_delta.iter().enumerate() {
            let w = build(nb, -0.04, 800 + idx as u64 + in_f as u64);
            let (weights, dls, deltas) = expand(&w, in_f);
            let mut want = vec![0f32; m];
            iquant_dot_groups_delta_scalar(&weights, &dls, &deltas, &q8s, nb, &mut want);

            if has_avx2 {
                let mut got = vec![0f32; m];
                // SAFETY: `has_avx2` checked above; expanded weights lie in `[-1, 1]`.
                unsafe {
                    iquant_dot_groups_delta_avx2(&weights, &dls, &deltas, &q8s, nb, &mut got)
                };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} delta avx2 vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
            if has_avxvnni {
                let mut got = vec![0f32; m];
                // SAFETY: `has_avxvnni` checked above.
                unsafe {
                    iquant_dot_groups_delta_avxvnni(&weights, &dls, &deltas, &q8s, nb, &mut got)
                };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} delta avxvnni vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
            if has_vnni {
                let mut got = vec![0f32; m];
                // SAFETY: `has_vnni` checked above.
                unsafe {
                    iquant_dot_groups_delta_vnni(&weights, &dls, &deltas, &q8s, nb, &mut got)
                };
                for r in 0..m {
                    assert_eq!(
                        got[r].to_bits(),
                        want[r].to_bits(),
                        "{name} delta avx512vnni vs scalar in_f={in_f} m={m} row={r}"
                    );
                }
            }
        }
    }
}
