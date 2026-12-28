//! `kernels/q4k.rs`'s tests.

use super::*;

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
fn q4k_pack_gemm_bit_identical_to_scalar() {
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
        // SAFETY: AVX-512BW was detected above, so AVX2.
        let pack = unsafe { q4k_pack(&w, in_f, out_f) };
        let bpr = w.len() / out_f;
        let groups = pack.groups.iter().enumerate();
        for ((g, pg), tile) in groups.flat_map(|gp| PackedTile::ALL.map(|t| (gp, t))) {
            let mut cols = vec![0f32; 8 * m];
            let gout = GemmOut::o_major(&mut cols, m);
            // SAFETY: AVX-512BW and VNNI were detected above; `cols` is this call's own `[8, m]`
            // block.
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

// The 256-block debug_assert fires when in_f is not a multiple of 256 (debug builds).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must be a multiple of 256")]
fn q4k_non_multiple_of_256_debug_asserts() {
    let q8 = quantize_q8(&det_x(256, 1));
    let w = det_bytes(144, 2);
    let _ = vec_dot_q4k::<false>(&w, &q8, 200); // 200 % 256 != 0
}

// q4k_decode_row reproduces the inline scalar decode bit-for-bit on a sample row.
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
