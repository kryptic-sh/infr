//! Parity and dispatch tests for the deep wide-batch `C=256` cooperative flash kernels
//! (`attnflash2_c256_f16kv_hd64` and `attnflash2_c256_f16kv_hd128`).

use super::*;

fn ensure_pipes(be: &MetalBackend, test: &str, pipes: &[(&'static str, usize)]) -> bool {
    for &(kern, need) in pipes {
        if let Err(why) = be.kernel_fits(kern, need) {
            infr_testkit::not_exercised(test, &why);
            return false;
        }
    }
    true
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deep_wide_c256_causal_and_masked_nonfinite_v_match_cpu() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    if !ensure_pipes(
        &be,
        "deep_wide_c256_causal_and_masked_nonfinite_v_match_cpu",
        &[
            ("attnflash2_c256_f16kv_hd64", 128),
            ("attnflash2_c256_f16kv_hd128", 128),
        ],
    ) {
        return;
    }

    for (hd, pos, must_run, must_not_run, seed) in [
        (
            64usize,
            4103usize,
            "attnflash2_c256_f16kv_hd64",
            "attnflash2_f16kv_hd64",
            710u64,
        ),
        (
            128usize,
            8199usize,
            "attnflash2_c256_f16kv_hd128",
            "attnflash2_f16kv_hd128",
            720u64,
        ),
    ] {
        let (rows, nh, nkv) = (259usize, 2usize, 1usize);
        let kv_len = pos + rows;
        let cache_rows = kv_len.next_multiple_of(16);
        let q_data = rand_f32(rows * nh * hd, seed);
        let k_data = rand_f32(cache_rows * nkv * hd, seed + 1);
        let mut v_ref = rand_f32(cache_rows * nkv * hd, seed + 2);
        let mut v_data = v_ref.clone();
        // Poison tail keys past `kv_len` (masked for every row) with non-finite values.
        for (i, &bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .iter()
            .enumerate()
        {
            let r_tail = kv_len + (i % (cache_rows - kv_len));
            v_data[r_tail * nkv * hd..(r_tail + 1) * nkv * hd].fill(bad);
            v_ref[r_tail * nkv * hd..(r_tail + 1) * nkv * hd].fill(0.0);
        }

        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let q_bytes = f32_bytes(&q_data);
        let k_bytes = f16_bytes(&k_data);
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_bytes.clone()),
                (kc, k_bytes.clone()),
                (vc, f16_bytes(&v_ref)),
            ],
            dst,
            rows * nh * hd,
        );
        be.observe_dispatches(true);
        let got = run(
            &be,
            &g,
            &[(q, q_bytes), (kc, k_bytes), (vc, f16_bytes(&v_data))],
            dst,
            rows * nh * hd,
        );
        be.assert_kernel_dispatched(must_run);
        assert!(
            !be.dispatched_kernel_names().contains(&must_not_run),
            "unexpectedly dispatched {must_not_run}"
        );
        be.observe_dispatches(false);

        let max_err = want
            .iter()
            .zip(&got)
            .map(|(&w, &m)| {
                assert!(
                    m.is_finite(),
                    "c256 hd={hd}: non-finite metal output {m} (want {w})"
                );
                (w - m).abs() / w.abs().max(1.0)
            })
            .fold(0.0f32, f32::max);
        eprintln!("deep_wide_c256 hd={hd} max_err={max_err:.6e}");
        assert!(max_err <= 1.5e-4, "c256 hd={hd}: {max_err:.6e} > 1.5e-4");
    }

    // Diagonal-mask check: pick `pos` so tile 0 straddles a 256-key boundary (4352 = 17*256,
    // 8448 = 33*256), ensuring an `ic + C <= hi_max` bug takes the fast MMA path and fails.
    // Poison keys `pos + 1..kv_len` and verify row 0 (causal limit `pos`) stays finite and matches.
    for (hd, pos, must_run, seed) in [
        (64usize, 4350usize, "attnflash2_c256_f16kv_hd64", 730u64),
        (128usize, 8446usize, "attnflash2_c256_f16kv_hd128", 735u64),
    ] {
        let (rows, nh, nkv) = (257usize, 2usize, 1usize);
        let kv_len = pos + rows;
        let cache_rows = kv_len.next_multiple_of(16);
        let q_data = rand_f32(rows * nh * hd, seed);
        let k_data = rand_f32(cache_rows * nkv * hd, seed + 1);
        let mut v_data = rand_f32(cache_rows * nkv * hd, seed + 2);
        let mut v_ref = v_data.clone();
        for r_diag in (pos + 1)..kv_len {
            let bad = match r_diag % 3 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                _ => f32::NEG_INFINITY,
            };
            v_data[r_diag * nkv * hd..(r_diag + 1) * nkv * hd].fill(bad);
            v_ref[r_diag * nkv * hd..(r_diag + 1) * nkv * hd].fill(0.0);
        }
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let q_bytes = f32_bytes(&q_data);
        let k_bytes = f16_bytes(&k_data);
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_bytes.clone()),
                (kc, k_bytes.clone()),
                (vc, f16_bytes(&v_ref)),
            ],
            dst,
            rows * nh * hd,
        );
        be.observe_dispatches(true);
        let got = run(
            &be,
            &g,
            &[(q, q_bytes), (kc, k_bytes), (vc, f16_bytes(&v_data))],
            dst,
            rows * nh * hd,
        );
        be.assert_kernel_dispatched(must_run);
        be.observe_dispatches(false);
        // Row 0 (causal limit pos) must stay finite and match v_ref.
        for row in 0..1 {
            let base = row * nh * hd;
            for c in 0..nh * hd {
                let w = want[base + c];
                let m = got[base + c];
                assert!(
                    m.is_finite(),
                    "diag hd={hd} row={row} c={c}: non-finite {m}"
                );
                let err = (w - m).abs() / w.abs().max(1.0);
                assert!(
                    err <= 1.5e-4,
                    "diag hd={hd} row={row} c={c}: {err:.6e} > 1.5e-4"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deep_windowed_swa_stays_on_c64() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    if !ensure_pipes(
        &be,
        "deep_windowed_swa_stays_on_c64",
        &[("attnflash2_f16kv_hd64", 128)],
    ) {
        return;
    }

    let (rows, nh, nkv, hd, pos, window, cap_rows) = (
        257usize, 2usize, 1usize, 64usize, 5000usize, 4096usize, 4608usize,
    );
    let kv_len = pos + rows;
    let q_bytes = f32_bytes(&rand_f32(rows * nh * hd, 740));
    let k_bytes = f16_bytes(&rand_f32(cap_rows * nkv * hd, 741));
    let v_bytes = f16_bytes(&rand_f32(cap_rows * nkv * hd, 742));
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::SlidingWindow(window),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![(q, q_bytes), (kc, k_bytes), (vc, v_bytes)];
    let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
    be.observe_dispatches(true);
    let got = run(&be, &g, &bound, dst, rows * nh * hd);
    be.assert_kernel_dispatched("attnflash2_f16kv_hd64");
    assert!(
        !be.dispatched_kernel_names()
            .contains(&"attnflash2_c256_f16kv_hd64"),
        "unexpectedly dispatched attnflash2_c256_f16kv_hd64 for windowed SWA"
    );
    be.observe_dispatches(false);

    let max_err = want
        .iter()
        .zip(&got)
        .map(|(&w, &m)| {
            assert!(m.is_finite(), "swa: non-finite metal output {m}");
            (w - m).abs() / w.abs().max(1.0)
        })
        .fold(0.0f32, f32::max);
    eprintln!("deep_windowed_swa max_err={max_err:.6e}");
    assert!(max_err <= 1.5e-4, "swa: {max_err:.6e} > 1.5e-4");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deep_c256_tail_at_32k_keys_matches_cpu() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    if !ensure_pipes(
        &be,
        "deep_c256_tail_at_32k_keys_matches_cpu",
        &[
            ("attnflash2_c256_f16kv_hd64", 128),
            ("attnflash2_c256_f16kv_hd128", 128),
        ],
    ) {
        return;
    }
    for (hd, dom_k, kernel) in [
        (64usize, 140.0f32, "attnflash2_c256_f16kv_hd64"),
        (128usize, 198.0f32, "attnflash2_c256_f16kv_hd128"),
    ] {
        let (rows, nh, nkv, kv_len) = (257usize, 1usize, 1usize, 32768usize);
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: (kv_len - rows) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let mut q_data = vec![0.0f32; rows * nh * hd];
        for r in 0..rows * nh {
            q_data[r * hd] = 1.0;
        }
        let mut k_data = vec![0.0f32; kv_len * nkv * hd];
        k_data[0] = dom_k;
        let mut v_data = vec![1.0f32; kv_len * nkv * hd];
        v_data[..hd].fill(0.0);
        let bound = vec![
            (q, f32_bytes(&q_data)),
            (kc, f16_bytes(&k_data)),
            (vc, f16_bytes(&v_data)),
        ];
        let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, rows * nh * hd);
        be.assert_kernel_dispatched(kernel);
        be.observe_dispatches(false);
        let max_err = want
            .iter()
            .zip(&got)
            .map(|(&w, &m)| {
                assert!(m.is_finite(), "c256 tail hd={hd}: non-finite {m}");
                (w - m).abs()
            })
            .fold(0.0f32, f32::max);
        eprintln!("deep_c256_tail hd={hd} kv_len={kv_len} max_err={max_err:.6e}");
        assert!(max_err <= 5e-5, "c256 tail hd={hd}: {max_err:.6e} > 5e-5");
    }
}
