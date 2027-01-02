//! DeltaNet and the short convolutions.

use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn conv1d_silu_parity() {
    let (cc, kk) = (256usize, 4usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![cc], DType::F32));
    let w = g.weight(TensorDesc::new(vec![cc, kk], DType::F32));
    let state = g.input(TensorDesc::new(vec![kk - 1, cc], DType::F32));
    let dst = g.output(TensorDesc::new(vec![cc], DType::F32));
    g.push(Op::Conv1dSilu {
        x,
        weight: w,
        bias: None,
        state,
        dst,
        rows: 1,
        channels: cc as u32,
        kernel: kk as u32,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(cc, 70))),
        (w, f32_bytes(&rand_f32(cc * kk, 71))),
        (state, f32_bytes(&rand_f32((kk - 1) * cc, 72))),
    ];
    let reads = [(dst, cc), (state, (kk - 1) * cc)];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let mtl = run_multi(&MetalBackend::new().expect("metal"), &g, &bound, &reads);
    assert_close(&cpu[0], &mtl[0], 1e-5, "conv1d dst");
    assert_close(&cpu[1], &mtl[1], 0.0, "conv1d state"); // shift is exact
}

/// LFM's gated short convolution at its kernel width (7): one token and three (the token-serial
/// kernel) and a prefill-sized batch (the two-pass kernel), from a nonzero history, scored on the
/// output and on the history left behind.
#[test]
#[ignore = "requires a Metal GPU"]
fn shortconv_parity() {
    let (cc, kk) = (96usize, 7usize);
    for rows in [1usize, 3, 37] {
        let mut g = Graph::new();
        let bcx = g.input(TensorDesc::new(vec![rows, 3 * cc], DType::F32));
        let w = g.weight(TensorDesc::new(vec![cc, kk], DType::F32));
        let state = g.input(TensorDesc::new(vec![kk - 1, cc], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, cc], DType::F32));
        g.push(Op::ShortConv {
            bcx,
            weight: w,
            state,
            dst,
            rows: rows as u32,
            channels: cc as u32,
            kernel: kk as u32,
        });
        let bound = vec![
            (bcx, f32_bytes(&rand_f32(rows * 3 * cc, 90))),
            (w, f32_bytes(&rand_f32(cc * kk, 91))),
            (state, f32_bytes(&rand_f32((kk - 1) * cc, 92))),
        ];
        let reads = [(dst, rows * cc), (state, (kk - 1) * cc)];
        let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
        let mtl = run_multi(&MetalBackend::new().expect("metal"), &g, &bound, &reads);
        assert_close(
            &cpu[0],
            &mtl[0],
            1e-5,
            &format!("shortconv rows={rows} dst"),
        );
        assert_close(
            &cpu[1],
            &mtl[1],
            1e-6,
            &format!("shortconv rows={rows} state"),
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_parity() {
    let (nv, nk, kd, vd) = (4usize, 2usize, 64usize, 64usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![nk * kd], DType::F32));
    let k = g.input(TensorDesc::new(vec![nk * kd], DType::F32));
    let v = g.input(TensorDesc::new(vec![nv * vd], DType::F32));
    let b = g.input(TensorDesc::new(vec![nv], DType::F32));
    let a = g.input(TensorDesc::new(vec![nv], DType::F32));
    let a_coef = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let dt_bias = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let state = g.input(TensorDesc::new(vec![nv * kd * vd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![nv * vd], DType::F32));
    g.push(Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: 1,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(nk * kd, 80))),
        (k, f32_bytes(&rand_f32(nk * kd, 81))),
        (v, f32_bytes(&rand_f32(nv * vd, 82))),
        (b, f32_bytes(&rand_f32(nv, 83))),
        (a, f32_bytes(&rand_f32(nv, 84))),
        (a_coef, f32_bytes(&rand_f32(nv, 85))),
        (dt_bias, f32_bytes(&rand_f32(nv, 86))),
        (state, f32_bytes(&rand_f32(nv * kd * vd, 87))),
    ];
    let reads = [(dst, nv * vd), (state, nv * kd * vd)];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let mtl = run_multi(&MetalBackend::new().expect("metal"), &g, &bound, &reads);
    assert_close(&cpu[0], &mtl[0], 1e-4, "deltanet dst");
    assert_close(&cpu[1], &mtl[1], 1e-4, "deltanet state");
}

// Multi-row scan at the qwen3-next head shape: the state must carry across rows exactly (the
// device kernel loops rows with each lane owning its state column).
//
// Run at rows on BOTH sides of the gate-prep and norm-prep gates (`prefer_deltanet_gate_prep` and
// `prefer_deltanet_norm_prep`, both rows >= 8), because those gates pick DIFFERENT KERNELS: at 8
// rows separate passes prepare gates and normalize q/k into scratch and `deltanet_prepared_*`
// consumes them, while below 8 the scan computes gates and normalizes inline (`deltanet_f32_*`).
// `deltanet_gates_*` runs at rows >= 8 with `dn_norm_prep = false` (tested below).
#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_multirow_parity_inline_norm() {
    deltanet_multirow_case(5, 128); // below both gates: inline gates and normalization
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_multirow_parity_prepared_norm() {
    deltanet_multirow_case(8, 128); // at the gate: the hoisted q/k norm pass feeds the scan
}

// A key head 96 wide is a multiple of 32 with no kernel instantiation of its own. The
// device kernels used to run it on the 8-per-lane instantiation, whose lanes index 256 keys and so
// read and write the next head's state (and past the last head's); it must take the host path and
// match the reference. Both sides of the norm-prep gate, since each picks its kernel separately.
#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_unfitted_head_k_matches_reference() {
    deltanet_multirow_case(1, 96);
    deltanet_multirow_case(8, 96);
}

fn deltanet_multirow_case(rows: usize, kd: usize) {
    let (nv, nk, vd) = (4usize, 2usize, 128usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
    let k = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
    let v = g.input(TensorDesc::new(vec![rows, nv * vd], DType::F32));
    let b = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
    let a = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
    let a_coef = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let dt_bias = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let state = g.input(TensorDesc::new(vec![nv * kd * vd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nv * vd], DType::F32));
    g.push(Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads: false,
        src_stride: 0,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nk * kd, 300))),
        (k, f32_bytes(&rand_f32(rows * nk * kd, 301))),
        (v, f32_bytes(&rand_f32(rows * nv * vd, 302))),
        (b, f32_bytes(&rand_f32(rows * nv, 303))),
        (a, f32_bytes(&rand_f32(rows * nv, 304))),
        (a_coef, f32_bytes(&rand_f32(nv, 305))),
        (dt_bias, f32_bytes(&rand_f32(nv, 306))),
        (state, f32_bytes(&rand_f32(nv * kd * vd, 307))),
    ];
    let reads = [(dst, rows * nv * vd), (state, nv * kd * vd)];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let mtl = run_multi(&MetalBackend::new().expect("metal"), &g, &bound, &reads);
    assert_close(
        &cpu[0],
        &mtl[0],
        1e-4,
        &format!("deltanet multirow dst (rows={rows}, head_k={kd})"),
    );
    assert_close(
        &cpu[1],
        &mtl[1],
        1e-4,
        &format!("deltanet multirow state (rows={rows}, head_k={kd})"),
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_partial_threadgroup_vd_matches_reference() {
    let be = MetalBackend::new().expect("metal");
    for vd in [12usize, 20] {
        for (rows, expected) in [
            (1usize, &["deltanet_f32_k2"][..]),
            (12usize, &["deltanet_norm_k2", "deltanet_prepared_k2"][..]),
        ] {
            deltanet_shaped_case(
                "deltanet_partial_threadgroup_vd_matches_reference",
                &be,
                rows,
                4,
                2,
                64,
                vd,
                false,
                false,
                expected,
            );
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_all_kpl_strided_and_grouped_match_reference() {
    let be = MetalBackend::new().expect("metal");
    for (kd, f32_k, norm_k, prep_k) in [
        (
            32usize,
            "deltanet_f32_k1",
            "deltanet_norm_k1",
            "deltanet_prepared_k1",
        ),
        (
            64usize,
            "deltanet_f32_k2",
            "deltanet_norm_k2",
            "deltanet_prepared_k2",
        ),
        (
            128usize,
            "deltanet_f32_k4",
            "deltanet_norm_k4",
            "deltanet_prepared_k4",
        ),
        (
            256usize,
            "deltanet_f32_k8",
            "deltanet_norm_k8",
            "deltanet_prepared_k8",
        ),
    ] {
        for (rows, expected) in [
            (1usize, vec![f32_k]),
            (5usize, vec![f32_k]),
            (9usize, vec![norm_k, prep_k]),
        ] {
            deltanet_shaped_case(
                "deltanet_all_kpl_strided_and_grouped_match_reference",
                &be,
                rows,
                4,
                2,
                kd,
                20,
                true,
                true,
                &expected,
            );
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_gates_all_kpl_match_reference() {
    let mut cfg = Config::default();
    cfg.kernels.metal.dn_norm_prep = false;
    let be = MetalBackend::new_with(Arc::new(cfg)).expect("metal");
    for (kd, gates_k) in [
        (32usize, "deltanet_gates_k1"),
        (64usize, "deltanet_gates_k2"),
        (128usize, "deltanet_gates_k4"),
        (256usize, "deltanet_gates_k8"),
    ] {
        deltanet_shaped_case(
            "deltanet_gates_all_kpl_match_reference",
            &be,
            9,
            4,
            2,
            kd,
            20,
            true,
            true,
            &[gates_k],
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper mirrors Op::DeltaNet shape"
)]
fn deltanet_shaped_case(
    test: &str,
    be: &MetalBackend,
    rows: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    grouped_heads: bool,
    strided: bool,
    expected_kernels: &[&'static str],
) {
    let mut g = Graph::new();
    let base_row = 2 * nk * kd + nv * vd;
    let src_stride = if strided { base_row + 3 } else { 0 };
    let (q, k, v, bound_qkv) = if strided {
        let mut packed = vec![0.0f32; rows * src_stride];
        let q_raw = rand_f32(rows * nk * kd, 400 + kd as u64);
        let k_raw = rand_f32(rows * nk * kd, 410 + kd as u64);
        let v_raw = rand_f32(rows * nv * vd, 420 + kd as u64);
        for t in 0..rows {
            let r = t * src_stride;
            packed[r..r + nk * kd].copy_from_slice(&q_raw[t * nk * kd..(t + 1) * nk * kd]);
            packed[r + nk * kd..r + 2 * nk * kd]
                .copy_from_slice(&k_raw[t * nk * kd..(t + 1) * nk * kd]);
            packed[r + 2 * nk * kd..r + base_row]
                .copy_from_slice(&v_raw[t * nv * vd..(t + 1) * nv * vd]);
        }
        let qkv = g.input(TensorDesc::new(vec![rows, src_stride], DType::F32));
        (qkv, qkv, qkv, vec![(qkv, f32_bytes(&packed))])
    } else {
        let q = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
        let k = g.input(TensorDesc::new(vec![rows, nk * kd], DType::F32));
        let v = g.input(TensorDesc::new(vec![rows, nv * vd], DType::F32));
        (
            q,
            k,
            v,
            vec![
                (q, f32_bytes(&rand_f32(rows * nk * kd, 400 + kd as u64))),
                (k, f32_bytes(&rand_f32(rows * nk * kd, 410 + kd as u64))),
                (v, f32_bytes(&rand_f32(rows * nv * vd, 420 + kd as u64))),
            ],
        )
    };
    let b = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
    let a = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
    let a_coef = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let dt_bias = g.weight(TensorDesc::new(vec![nv], DType::F32));
    let state = g.input(TensorDesc::new(vec![nv * kd * vd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nv * vd], DType::F32));
    g.push(Op::DeltaNet {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: rows as u32,
        n_vhead: nv as u32,
        n_khead: nk as u32,
        head_k: kd as u32,
        head_v: vd as u32,
        eps: 1e-6,
        grouped_heads,
        src_stride: src_stride as u32,
    });
    let mut bound = bound_qkv;
    bound.extend([
        (b, f32_bytes(&rand_f32(rows * nv, 430 + rows as u64))),
        (a, f32_bytes(&rand_f32(rows * nv, 440 + rows as u64))),
        (a_coef, f32_bytes(&rand_f32(nv, 450))),
        (dt_bias, f32_bytes(&rand_f32(nv, 460))),
        (state, f32_bytes(&rand_f32(nv * kd * vd, 470 + vd as u64))),
    ]);
    let reads = [(dst, rows * nv * vd), (state, nv * kd * vd)];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let missing: Vec<String> = expected_kernels
        .iter()
        .filter_map(|&k| be.kernel_fits(k, 128).err())
        .collect();
    be.observe_dispatches(true);
    let mtl = run_multi(be, &g, &bound, &reads);
    if missing.is_empty() {
        for &k in expected_kernels {
            be.assert_kernel_dispatched(k);
        }
        if expected_kernels
            .iter()
            .any(|&k| k.starts_with("deltanet_gates_"))
        {
            be.assert_kernel_dispatched("deltanet_gates_f32");
        }
    } else {
        infr_testkit::not_exercised(test, &missing.join("; "));
    }
    be.observe_dispatches(false);
    let label = format!("r={rows} kd={kd} vd={vd} grp={grouped_heads} str={src_stride}");
    assert_close(&cpu[0], &mtl[0], 1e-4, &format!("deltanet dst ({label})"));
    assert_close(&cpu[1], &mtl[1], 1e-4, &format!("deltanet state ({label})"));
}

// Multi-row conv: the rolling state shifts once per row and survives to the next.
#[test]
#[ignore = "requires a Metal GPU"]
fn conv1d_silu_multirow_parity() {
    let (rows, cc, kk) = (5usize, 256usize, 4usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, cc], DType::F32));
    let w = g.weight(TensorDesc::new(vec![cc, kk], DType::F32));
    let state = g.input(TensorDesc::new(vec![kk - 1, cc], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, cc], DType::F32));
    g.push(Op::Conv1dSilu {
        x,
        weight: w,
        bias: None,
        state,
        dst,
        rows: rows as u32,
        channels: cc as u32,
        kernel: kk as u32,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * cc, 310))),
        (w, f32_bytes(&rand_f32(cc * kk, 311))),
        (state, f32_bytes(&rand_f32((kk - 1) * cc, 312))),
    ];
    let reads = [(dst, rows * cc), (state, (kk - 1) * cc)];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
    let mtl = run_multi(&MetalBackend::new().expect("metal"), &g, &bound, &reads);
    assert_close(&cpu[0], &mtl[0], 1e-4, "conv multirow dst");
    assert_close(&cpu[1], &mtl[1], 0.0, "conv multirow state");
}
