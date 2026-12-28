//! `kernels/q6k.rs`'s tests.

use super::*;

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
            // kernels, which the route tests in exec/linear_tests.rs and moe/gemm_tests.rs check
            // on any host.
            infr_testkit::note_skip(&"this CPU lacks AVX-512BW + AVX-512 VNNI");
            return;
        }
        let (in_f, out_f, m) = (512usize, 16usize, 2 * MAX_TILE_TOKENS + 1);
        // Several full token tiles of every width and a remainder, so both passes run.
        assert!(
            PackedTile::ALL
                .iter()
                .all(|t| m > 2 * t.tokens() && m % t.tokens() != 0)
        );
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
            // SAFETY: AVX-512BW and VNNI were detected above; `cols` is this call's own `[8, m]`
            // block.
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
