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
// Run at rows on BOTH sides of the q/k-norm-prep gate (`prefer_deltanet_norm_prep`, rows >= 8),
// because that gate picks a DIFFERENT KERNEL: at 8 rows a separate pass normalizes q/k into
// scratch and `deltanet_prepared_*` consumes it, while below 8 the scan normalizes inline
// (`deltanet_gates_*`). One row count exercises one of those and says nothing about the other.
#[test]
#[ignore = "requires a Metal GPU"]
fn deltanet_multirow_parity_inline_norm() {
    deltanet_multirow_case(5, 128); // below the gate: inline normalization, no scratch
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
