//! `Linear` over float, block-quant and K-quant weights.

use super::quant_synth::{
    quantize_q4_0, quantize_q8_0, synth_mxfp4, synth_nvfp4, synth_q1_0_codec, synth_q2_0_codec,
    synth_q4_1, synth_q4k, synth_q5_0, synth_q5_1, synth_q5k, synth_q6k, synth_tq1_0_codec,
    synth_tq2_0,
};
use super::*;
use infr_core::config::Config;
use std::sync::Arc;

// naive reference matmul: dst[r,o] = sum_i x[r,i] * w[o,i]   (w row-major [out_f, in_f])
pub fn ref_linear(x: &[f32], w: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * out_f];
    for r in 0..m {
        for o in 0..out_f {
            let mut acc = 0f32;
            for i in 0..in_f {
                acc += x[r * in_f + i] * w[o * in_f + i];
            }
            out[r * out_f + o] = acc;
        }
    }
    out
}

// Linear (m=1, K-quant) immediately followed by a residual Add: the backend's peephole fuses the
// pair into `linear_*_add` (one dispatch, Add's dst written directly). Compare against the CPU
// reference running the UNFUSED pair — the fusion must be invisible.
pub fn check_linear_add_fusion(dtype: DType, wbytes: Vec<u8>, in_f: usize, out_f: usize) {
    let xs = rand_f32(in_f, 91);
    let res = rand_f32(out_f, 92);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let rt = g.input(TensorDesc::new(vec![out_f], DType::F32));
    let mid = g.internal(TensorDesc::new(vec![1, out_f], DType::F32));
    let dst = g.output(TensorDesc::new(vec![out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: mid,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: mid,
        b: rt,
        dst,
        n: out_f as u32,
    });
    let bound = vec![
        (x, f32_bytes(&xs)),
        (w, wbytes.clone()),
        (rt, f32_bytes(&res)),
    ];
    // Reference: dequant the SAME bytes + f32 matmul + add (the CPU backend Q8-quantizes the
    // activation for quant Linear, so it is not the oracle here — same as the other quant tests).
    let wref = infr_gguf::dequant::dequant_block(dtype, &wbytes).unwrap();
    let mut reference = ref_linear(&xs, &wref, 1, in_f, out_f);
    for (o, r) in reference.iter_mut().zip(res.iter()) {
        *o += r;
    }
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &bound,
        dst,
        out_f,
    );
    assert_close(&reference, &mtl, 1e-3, "linear+add fusion");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q4k_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Q4K, synth_q4k(out_f * in_f, 93), in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q8_0_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    let wf = rand_f32(out_f * in_f, 95);
    check_linear_add_fusion(DType::Q8_0, quantize_q8_0(&wf), in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q6k_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Q6K, synth_q6k(out_f * in_f, 94), in_f, out_f);
}

// Shared quant-Linear parity check: Metal dequants `wbytes` (via infr_gguf) and matmuls; compare to
// a reference that dequants the SAME bytes and matmuls — isolates Metal's quant-weight path.
pub fn check_quant_linear_parity(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
) {
    check_quant_linear_parity_tol(dtype, wbytes, m, in_f, out_f, 1e-3);
}

pub fn check_quant_linear_parity_tol(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    tol: f32,
) {
    check_quant_linear_parity_impl(dtype, wbytes, m, in_f, out_f, tol, false);
}

pub fn check_quant_linear_parity_impl(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    tol: f32,
    half_ops: bool,
) {
    check_quant_linear_parity_cfg(
        dtype,
        wbytes,
        (m, in_f, out_f),
        tol,
        half_ops,
        Config::default(),
        None,
        None,
    );
}

/// As [`check_quant_linear_parity_impl`], asserting `expect_kern` was dispatched and
/// `forbid_kern` was not.
pub fn check_quant_linear_parity_kernel(
    dtype: DType,
    wbytes: Vec<u8>,
    shape: (usize, usize, usize),
    tol: f32,
    half_ops: bool,
    expect_kern: &'static str,
    forbid_kern: &'static str,
) {
    check_quant_linear_parity_cfg(
        dtype,
        wbytes,
        shape,
        tol,
        half_ops,
        Config::default(),
        Some(expect_kern),
        Some(forbid_kern),
    );
}

pub fn check_quant_linear_parity_no_smm(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    tol: f32,
    half_ops: bool,
) {
    let mut cfg = Config::default();
    cfg.kernels.metal.smm = false;
    check_quant_linear_parity_cfg(
        dtype,
        wbytes,
        (m, in_f, out_f),
        tol,
        half_ops,
        cfg,
        None,
        None,
    );
}

/// As [`check_quant_linear_parity_no_smm`], and assert `expect_kern` was the kernel dispatched:
/// the route this shape is meant to take, so a later policy change cannot move it silently.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per part of the parity case"
)]
pub fn check_quant_linear_parity_no_smm_kernel(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    tol: f32,
    half_ops: bool,
    expect_kern: &'static str,
) {
    let mut cfg = Config::default();
    cfg.kernels.metal.smm = false;
    check_quant_linear_parity_cfg(
        dtype,
        wbytes,
        (m, in_f, out_f),
        tol,
        half_ops,
        cfg,
        Some(expect_kern),
        None,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per part of the parity case"
)]
fn check_quant_linear_parity_cfg(
    dtype: DType,
    wbytes: Vec<u8>,
    (m, in_f, out_f): (usize, usize, usize),
    tol: f32,
    half_ops: bool,
    cfg: Config,
    expect_kern: Option<&'static str>,
    forbid_kern: Option<&'static str>,
) {
    use infr_gguf::dequant::dequant_block;
    let mut xs = rand_f32(m * in_f, 24);
    let mut wref = dequant_block(dtype, &wbytes).unwrap();
    // Half-fragment GEMM path (`cmm`/`hmm`): the kernel rounds weights and activations to f16, so
    // the reference mirrors that rounding — the comparison then checks the kernel, not f16.
    if half_ops {
        for v in xs.iter_mut().chain(wref.iter_mut()) {
            *v = half::f16::from_f32(*v).to_f32();
        }
    }
    let reference = ref_linear(&xs, &wref, m, in_f, out_f);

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
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    let be = MetalBackend::new_with(Arc::new(cfg)).expect("metal backend");
    if expect_kern.is_some() || forbid_kern.is_some() {
        be.observe_dispatches(true);
    }
    let mtl = run(&be, &g, &bound, dst, m * out_f);
    if let Some(kern) = expect_kern {
        be.assert_kernel_dispatched(kern);
    }
    if let Some(kern) = forbid_kern {
        let names = be.dispatched_kernel_names();
        assert!(
            !names.contains(&kern),
            "{kern} was unexpectedly dispatched; dispatched: {names:?}"
        );
    }
    for (i, (r, mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            err <= tol,
            "{dtype:?} elem {i}: ref={r} metal={mm} err={err} > {tol}"
        );
    }
}

// Fused-QKV slices: several Linear ops share ONE concatenated [Σslices, in_f] weight, each
// reading its rows at `w_off` (the runner's combined-QKV shape — `Op::Linear.w_off`). Every
// slice must match a reference matmul over the dequant of just that slice's rows; the
// non-zero offsets exercise the byte-offset binds into the codes/scm/dd streams.
pub fn check_linear_woff(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    slices: &[usize],
    half_ops: bool,
    tol: f32,
) {
    check_linear_woff_impl(dtype, wbytes, m, in_f, slices, half_ops, tol, None, None);
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per part of the w_off parity case"
)]
fn check_linear_woff_kernel(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    slices: &[usize],
    half_ops: bool,
    tol: f32,
    expect_kern: &'static str,
    forbid_kern: &'static str,
) {
    check_linear_woff_impl(
        dtype,
        wbytes,
        m,
        in_f,
        slices,
        half_ops,
        tol,
        Some(expect_kern),
        Some(forbid_kern),
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per part of the w_off parity case"
)]
fn check_linear_woff_impl(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    slices: &[usize],
    half_ops: bool,
    tol: f32,
    expect_kern: Option<&'static str>,
    forbid_kern: Option<&'static str>,
) {
    use infr_gguf::dequant::dequant_block;
    let rows_total: usize = slices.iter().sum();
    let mut xs = rand_f32(m * in_f, 34);
    let mut wref = dequant_block(dtype, &wbytes).unwrap();
    if half_ops {
        for v in xs.iter_mut().chain(wref.iter_mut()) {
            *v = half::f16::from_f32(*v).to_f32();
        }
    }
    let be = MetalBackend::new().expect("metal backend");
    let mut row0 = 0usize;
    for &out_f in slices {
        let wslice = &wref[row0 * in_f..(row0 + out_f) * in_f];
        let reference = ref_linear(&xs, wslice, m, in_f, out_f);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![rows_total, in_f], dtype));
        let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: (row0 * in_f) as u32,
        });
        let bound = vec![(x, f32_bytes(&xs)), (w, wbytes.clone())];
        if expect_kern.is_some() || forbid_kern.is_some() {
            be.observe_dispatches(true);
        }
        let mtl = run(&be, &g, &bound, dst, m * out_f);
        if let Some(kern) = expect_kern {
            be.assert_kernel_dispatched(kern);
        }
        if let Some(kern) = forbid_kern {
            let names = be.dispatched_kernel_names();
            assert!(
                !names.contains(&kern),
                "{kern} was unexpectedly dispatched for slice@{row0}; dispatched: {names:?}"
            );
        }
        for (i, (r, mm)) in reference.iter().zip(mtl.iter()).enumerate() {
            let err = (r - mm).abs() / r.abs().max(1.0);
            assert!(
                err <= tol,
                "{dtype:?} slice@{row0} elem {i}: ref={r} metal={mm} err={err} > {tol}"
            );
        }
        row0 += out_f;
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q8_0_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 35);
    check_linear_woff(
        DType::Q8_0,
        quantize_q8_0(&wf),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f16_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 350);
    check_linear_woff(DType::F16, f16_bytes(&wf), 1, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f32_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 353);
    check_linear_woff(DType::F32, f32_bytes(&wf), 1, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f32_cmm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 358);
    check_linear_woff(DType::F32, f32_bytes(&wf), 40, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f32_rt() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 359);
    check_linear_woff(DType::F32, f32_bytes(&wf), 4, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f32_cmm_small() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 360);
    check_linear_woff(DType::F32, f32_bytes(&wf), 8, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_bf16_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 354);
    check_linear_woff(DType::Bf16, bf16_bytes(&wf), 1, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_bf16_rt() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 355);
    check_linear_woff(DType::Bf16, bf16_bytes(&wf), 4, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_bf16_cmm_small() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 361);
    check_linear_woff(DType::Bf16, bf16_bytes(&wf), 6, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_bf16_rt_multirow() {
    let (in_f, slices) = (256usize, [96usize, 80, 80]);
    let wf = rand_f32(256 * in_f, 356);
    check_linear_woff(DType::Bf16, bf16_bytes(&wf), 32, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_bf16_cmm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 357);
    check_linear_woff(DType::Bf16, bf16_bytes(&wf), 40, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_bf16_cmm_preserves_wide_finite_weights() {
    let (m, in_f, out_f) = (16usize, 32usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Bf16));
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
    let bound = vec![
        (x, f32_bytes(&vec![2.0f32.powi(-14); m * in_f])),
        (w, bf16_bytes(&vec![65536.0; out_f * in_f])),
    ];
    assert_parity(&g, &bound, dst, m * out_f, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f16_rt() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 352);
    check_linear_woff(DType::F16, f16_bytes(&wf), 4, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f16_cmm_small() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 362);
    check_linear_woff(DType::F16, f16_bytes(&wf), 8, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_f16_cmm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 351);
    check_linear_woff(DType::F16, f16_bytes(&wf), 40, in_f, &slices, false, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q8_0_coop_gemm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wf = rand_f32(256 * in_f, 36);
    let wb = quantize_q8_0(&wf);
    for (m, expect, forbid) in [
        (72usize, "linear_q8_0_cmm", "linear_q8_0_cmm_ks"),
        (40usize, "linear_q8_0_cmm_ks", "linear_q8_0_cmm"),
    ] {
        check_linear_woff_kernel(
            DType::Q8_0,
            wb.clone(),
            m,
            in_f,
            &slices,
            true,
            1e-3,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q4k_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Q4K,
        synth_q4k(256 * in_f, 37),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q4k_coop_gemm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wb = synth_q4k(256 * in_f, 38);
    for (m, expect, forbid) in [
        (72usize, "linear_q4k_cmm", "linear_q4k_cmm_ks"),
        (40usize, "linear_q4k_cmm_ks", "linear_q4k_cmm"),
    ] {
        check_linear_woff_kernel(
            DType::Q4K,
            wb.clone(),
            m,
            in_f,
            &slices,
            true,
            1e-3,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q5k_coop_gemm() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    let wb = synth_q5k(256 * in_f, 124);
    for (m, expect, forbid) in [
        (72usize, "linear_q5k_cmm", "linear_q5k_cmm_ks"),
        (40usize, "linear_q5k_cmm_ks", "linear_q5k_cmm"),
    ] {
        check_linear_woff_kernel(
            DType::Q5K,
            wb.clone(),
            m,
            in_f,
            &slices,
            true,
            1e-3,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q6k_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Q6K,
        synth_q6k(256 * in_f, 39),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_f32_parity() {
    let (m, in_f, out_f) = (3usize, 512usize, 200usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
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
    let bound = vec![
        (x, f32_bytes(&rand_f32(m * in_f, 20))),
        (w, f32_bytes(&rand_f32(out_f * in_f, 21))),
    ];
    assert_parity(&g, &bound, dst, m * out_f, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_f16_parity() {
    let (m, in_f, out_f) = (2usize, 256usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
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
    let bound = vec![
        (x, f32_bytes(&rand_f32(m * in_f, 22))),
        (w, f16_bytes(&rand_f32(out_f * in_f, 23))),
    ];
    assert_parity(&g, &bound, dst, m * out_f, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_bf16_parity() {
    let (m, in_f, out_f) = (2usize, 256usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Bf16));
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
    let bound = vec![
        (x, f32_bytes(&rand_f32(m * in_f, 231))),
        (w, bf16_bytes(&rand_f32(out_f * in_f, 232))),
    ];
    assert_parity(&g, &bound, dst, m * out_f, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_f16_cmm_parity() {
    let (m, in_f, out_f) = (40usize, 256usize, 128usize);
    let wf = rand_f32(out_f * in_f, 230);
    check_quant_linear_parity_impl(DType::F16, f16_bytes(&wf), m, in_f, out_f, 1e-3, false);
}

/// `n` values of magnitude 1/2 to 15/16 with scattered signs, each exact in F16 and BF16: no
/// element of a row is small enough for a kernel to drop it unnoticed.
fn weighty_values(n: usize, seed: u32) -> Vec<f32> {
    (0..n as u32)
        .map(|i| {
            let h = (i ^ seed).wrapping_mul(0x9E37_79B1) >> 24;
            let magnitude = (8 + (h & 7)) as f32 / 16.0;
            if h & 8 == 0 { magnitude } else { -magnitude }
        })
        .collect()
}

// The float `_cmm` kernels need a row width that is a multiple of 32 and the `_rt` ones of 16; at
// another width they read the wrong weights, while `_mrv` and the plain GEMV take any width.
// `out_f` suits the cooperative tile throughout, so the width and the row count alone decide:
// m = 1 is plain, m = 4 and 8 are `_mrv` unless the cooperative tile's width and row count hold,
// and m = 10 is `_rt` only at width 80 — 64 takes the cooperative tile, 100 neither tiled kernel.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_float_row_widths_match_the_cpu_on_the_kernels_that_take_them() {
    const TEST: &str = "linear_float_row_widths_match_the_cpu_on_the_kernels_that_take_them";
    let out_f = 64usize;
    // Default switches, whatever the environment says: the kernels asserted below are theirs.
    let be = MetalBackend::new_with(Arc::new(Config::default())).expect("metal backend");
    for (dtype, plain, rt, mrv, cmm) in [
        (
            DType::F16,
            "linear_f16",
            "linear_f16_rt",
            "linear_f16_mrv",
            "linear_f16_cmm",
        ),
        (
            DType::Bf16,
            "linear_bf16",
            "linear_bf16_rt",
            "linear_bf16_mrv",
            "linear_bf16_cmm",
        ),
        (
            DType::F32,
            "linear_f32",
            "linear_f32_rt",
            "linear_f32_mrv",
            "linear_f32_cmm",
        ),
    ] {
        for in_f in [64usize, 80, 100] {
            for m in [1usize, 4, 8, 10] {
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
                let wf = weighty_values(out_f * in_f, 0x5EED);
                let wbytes = match dtype {
                    DType::F16 => f16_bytes(&wf),
                    DType::Bf16 => bf16_bytes(&wf),
                    _ => f32_bytes(&wf),
                };
                let bound = vec![
                    (x, f32_bytes(&weighty_values(m * in_f, 0xF00D))),
                    (w, wbytes),
                ];
                let cpu = run(&CpuBackend::new(), &g, &bound, dst, m * out_f);
                be.observe_dispatches(true);
                let mtl = run(&be, &g, &bound, dst, m * out_f);
                let what = format!("{dtype:?} m={m} in_f={in_f}");
                assert_close(&cpu, &mtl, 1e-3, &what);
                let expected = match (m, in_f) {
                    (1, _) | (10, 100) => plain,
                    (8, 64) | (10, 64) => cmm,
                    (10, 80) => rt,
                    _ => mrv,
                };
                match (expected == cmm).then(|| be.kernel_fits(cmm, 128)) {
                    Some(Err(why)) => infr_testkit::not_exercised(TEST, &why),
                    _ => be.assert_kernel_dispatched(expected),
                }
            }
        }
    }
}

// Quantized Linear: Metal dequants the weight to f32 (via infr_gguf) and matmuls. Compare to a
// reference that dequants the SAME bytes and matmuls — isolates Metal's quant-weight path.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q8_0_matches_dequant_reference() {
    use infr_gguf::dequant::dequant_block;
    let (m, in_f, out_f) = (2usize, 256usize, 96usize);
    let xs = rand_f32(m * in_f, 24);
    let wf = rand_f32(out_f * in_f, 25);
    let wbytes = quantize_q8_0(&wf);
    let wref = dequant_block(DType::Q8_0, &wbytes).unwrap();
    let reference = ref_linear(&xs, &wref, m, in_f, out_f);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q8_0));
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
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &bound,
        dst,
        m * out_f,
    );
    for (i, (r, mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(err <= 1e-3, "elem {i}: ref={r} metal={mm} err={err}");
    }
}

// Native Q5_0: GEMV (four rows per simdgroup, out_f=94 exercises clamped tail rows), HGEMM,
// coop-GEMM, and the Linear+Add fusion — the gemma-family dominant weight format.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Q5_0, synth_q5_0(out_f * in_f, 98), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Q5_0,
        synth_q5_0(out_f * in_f, 99),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_q5_0(out_f * in_f, 100);
    for (m, expect, forbid) in [
        (72usize, "linear_q5_0_cmm", "linear_q5_0_cmm_ks"),
        (40usize, "linear_q5_0_cmm_ks", "linear_q5_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q5_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q5_0_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Q5_0, synth_q5_0(out_f * in_f, 101), in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    let wf = rand_f32(out_f * in_f, 102);
    check_quant_linear_parity(DType::Q4_0, quantize_q4_0(&wf), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    let wf = rand_f32(out_f * in_f, 103);
    check_quant_linear_parity_impl(DType::Q4_0, quantize_q4_0(&wf), m, in_f, out_f, 1e-3, true);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wf = rand_f32(out_f * in_f, 104);
    let wb = quantize_q4_0(&wf);
    for (m, expect, forbid) in [
        (72usize, "linear_q4_0_cmm", "linear_q4_0_cmm_ks"),
        (40usize, "linear_q4_0_cmm_ks", "linear_q4_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q4_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q4_0_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    let wf = rand_f32(out_f * in_f, 105);
    check_linear_add_fusion(DType::Q4_0, quantize_q4_0(&wf), in_f, out_f);
}

// Native Q4_1: AFFINE sibling of Q4_0 (value = d*q + m). GEMV (four rows per simdgroup, out_f=94
// exercises clamped tail rows), HGEMM, coop-GEMM, and the Linear+Add fusion. Reference is the CPU
// dequant of the SAME 20-byte blocks, so real Metal CI validates the DEC16_Q4_1 / linear_q4_1_body
// decode against dequantize_row_q4_1 numerically.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_1_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Q4_1, synth_q4_1(out_f * in_f, 110), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_1_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Q4_1,
        synth_q4_1(out_f * in_f, 111),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4_1_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_q4_1(out_f * in_f, 112);
    for (m, expect, forbid) in [
        (72usize, "linear_q4_1_cmm", "linear_q4_1_cmm_ks"),
        (40usize, "linear_q4_1_cmm_ks", "linear_q4_1_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q4_1,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q4_1_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Q4_1, synth_q4_1(out_f * in_f, 113), in_f, out_f);
}

// Native Q5_1: AFFINE sibling of Q5_0 (value = d*q + m, 5-bit code). Same coverage set — GEMV,
// HGEMM, coop-GEMM, Linear+Add fusion — validating DEC16_Q5_1 / linear_q5_1_body against
// dequantize_row_q5_1 on real Metal CI.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_1_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Q5_1, synth_q5_1(out_f * in_f, 114), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_1_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Q5_1,
        synth_q5_1(out_f * in_f, 115),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5_1_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_q5_1(out_f * in_f, 116);
    for (m, expect, forbid) in [
        (72usize, "linear_q5_1_cmm", "linear_q5_1_cmm_ks"),
        (40usize, "linear_q5_1_cmm_ks", "linear_q5_1_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q5_1,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q5_1_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Q5_1, synth_q5_1(out_f * in_f, 117), in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn dec16_q4_q5_branchless_decode_matches_cpu_bit_for_bit() {
    let (m, in_f, out_f) = (32usize, 32usize, 2usize);
    let mut eye = vec![0f32; m * in_f];
    for i in 0..32 {
        eye[i * in_f + i] = 1.0;
    }

    let make_nibbles = |row: usize| -> [u8; 16] {
        let mut qs = [0u8; 16];
        for (k, slot) in qs.iter_mut().enumerate() {
            let (lo, hi) = if row == 0 {
                (k as u8, ((k * 5 + 3) & 0xF) as u8)
            } else {
                (((k * 7 + 1) & 0xF) as u8, ((k * 11 + 9) & 0xF) as u8)
            };
            *slot = lo | (hi << 4);
        }
        qs
    };
    let d_rows = [
        half::f16::from_f32(0.375).to_le_bytes(),
        half::f16::from_f32(-0.25).to_le_bytes(),
    ];
    let m_rows = [
        half::f16::from_f32(-0.625).to_le_bytes(),
        half::f16::from_f32(0.1875).to_le_bytes(),
    ];
    let qh_rows = [0x5CA3_A53Cu32.to_le_bytes(), 0x39E1_C61Eu32.to_le_bytes()];

    let mut q4_0 = Vec::with_capacity(2 * 18);
    let mut q4_1 = Vec::with_capacity(2 * 20);
    let mut q5_0 = Vec::with_capacity(2 * 22);
    let mut q5_1 = Vec::with_capacity(2 * 24);
    for row in 0..2 {
        let qs = make_nibbles(row);
        q4_0.extend_from_slice(&d_rows[row]);
        q4_0.extend_from_slice(&qs);

        q4_1.extend_from_slice(&d_rows[row]);
        q4_1.extend_from_slice(&m_rows[row]);
        q4_1.extend_from_slice(&qs);

        q5_0.extend_from_slice(&d_rows[row]);
        q5_0.extend_from_slice(&qh_rows[row]);
        q5_0.extend_from_slice(&qs);

        q5_1.extend_from_slice(&d_rows[row]);
        q5_1.extend_from_slice(&m_rows[row]);
        q5_1.extend_from_slice(&qh_rows[row]);
        q5_1.extend_from_slice(&qs);
    }

    let be = MetalBackend::new().expect("metal backend");
    for (dtype, rt_kern, wbytes) in [
        (DType::Q4_0, "linear_q4_0_rt", q4_0),
        (DType::Q4_1, "linear_q4_1_rt", q4_1),
        (DType::Q5_0, "linear_q5_0_rt", q5_0),
        (DType::Q5_1, "linear_q5_1_rt", q5_1),
    ] {
        let wref = infr_gguf::dequant::dequant_block(dtype, &wbytes).unwrap();
        assert_eq!(wref.len(), out_f * in_f);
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
        let bound = vec![(x, f32_bytes(&eye)), (w, wbytes)];
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, m * out_f);
        be.assert_kernel_dispatched(rt_kern);
        be.observe_dispatches(false);
        for r in 0..m {
            for o in 0..out_f {
                let g_val = got[r * out_f + o];
                let w_val = wref[o * in_f + r];
                assert!(
                    // Allow -0.0 vs +0.0: for negative scales at q == offset, d * q + dm yields +0.0.
                    g_val.to_bits() == w_val.to_bits() || (g_val == 0.0 && w_val == 0.0),
                    "{dtype:?} row={o} elem={r}: got={g_val:?} ({:#010x}) want={w_val:?} ({:#010x})",
                    g_val.to_bits(),
                    w_val.to_bits()
                );
            }
        }
    }
}

// Native MXFP4: E8M0 shared-exponent 4-bit codebook (17 B / 32-elem blocks), the codebook sibling
// of NVFP4. Same coverage set as the other native codebook quants — GEMV (out_f=94 clamps tail
// rows), half-fragment GEMM, coop-GEMM, Linear+Add fusion — validating DEC16_MXFP4 against
// dequantize_row_mxfp4 on real Metal CI (reference dequants the SAME bytes).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_mxfp4_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Mxfp4, synth_mxfp4(out_f * in_f, 130), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_mxfp4_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Mxfp4,
        synth_mxfp4(out_f * in_f, 131),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_mxfp4_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_mxfp4(out_f * in_f, 132);
    for (m, expect, forbid) in [
        (72usize, "linear_mxfp4_cmm", "linear_mxfp4_cmm_ks"),
        (40usize, "linear_mxfp4_cmm_ks", "linear_mxfp4_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Mxfp4,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_mxfp4_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Mxfp4, synth_mxfp4(out_f * in_f, 133), in_f, out_f);
}

// Native NVFP4: four UE4M3 per-16-element sub-block scales sharing MXFP4's codebook (36 B / 64-elem
// blocks). in_f must be a multiple of 64 (one 64-elem block). Same coverage set — GEMV, GEMM,
// coop-GEMM, Linear+Add fusion — validating DEC16_NVFP4 against dequantize_row_nvfp4 on real Metal.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_nvfp4_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Nvfp4, synth_nvfp4(out_f * in_f, 134), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_nvfp4_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Nvfp4,
        synth_nvfp4(out_f * in_f, 135),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_nvfp4_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_nvfp4(out_f * in_f, 136);
    for (m, expect, forbid) in [
        (72usize, "linear_nvfp4_cmm", "linear_nvfp4_cmm_ks"),
        (40usize, "linear_nvfp4_cmm_ks", "linear_nvfp4_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Nvfp4,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_nvfp4_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Nvfp4, synth_nvfp4(out_f * in_f, 137), in_f, out_f);
}

// Native Q2_0: Bonsai ternary (18 B / 64-elem blocks), value = d*(q - 1). 64-elem block so in_f is
// a multiple of 64. Same coverage set — GEMV (out_f=94 clamps tail rows), half-fragment GEMM,
// coop-GEMM, Linear+Add fusion — validating DEC16_Q2_0 against dequantize_row_q2_0 on real Metal CI
// (reference dequants the SAME 18-byte blocks).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q2_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 128usize, 94usize);
    check_quant_linear_parity(
        DType::Q2_0,
        synth_q2_0_codec(64, out_f * in_f, 140),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q2_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 128usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Q2_0,
        synth_q2_0_codec(64, out_f * in_f, 141),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q2_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (320usize, 128usize);
    let wb = synth_q2_0_codec(64, out_f * in_f, 142);
    for (m, expect, forbid) in [
        (72usize, "linear_q2_0_cmm", "linear_q2_0_cmm_ks"),
        (40usize, "linear_q2_0_cmm_ks", "linear_q2_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q2_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q2_0_parity() {
    let (in_f, out_f) = (320usize, 384usize);
    check_linear_add_fusion(
        DType::Q2_0,
        synth_q2_0_codec(64, out_f * in_f, 143),
        in_f,
        out_f,
    );
}

// Native PQ2_0: Q2_0's codec on 128-element blocks (34 B), value = d*(q - 1). 128-elem block so
// in_f is a multiple of 128. The same coverage set as Q2_0, validating DEC16_PQ2_0 against
// dequantize_row_pq2_0 (the reference dequants the SAME 34-byte blocks).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq2_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(
        DType::Pq2_0,
        synth_q2_0_codec(128, out_f * in_f, 150),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq2_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Pq2_0,
        synth_q2_0_codec(128, out_f * in_f, 151),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq2_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (384usize, 128usize);
    let wb = synth_q2_0_codec(128, out_f * in_f, 152);
    for (m, expect, forbid) in [
        (72usize, "linear_pq2_0_cmm", "linear_pq2_0_cmm_ks"),
        (40usize, "linear_pq2_0_cmm_ks", "linear_pq2_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Pq2_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_pq2_0_parity() {
    let (in_f, out_f) = (384usize, 384usize);
    check_linear_add_fusion(
        DType::Pq2_0,
        synth_q2_0_codec(128, out_f * in_f, 153),
        in_f,
        out_f,
    );
}

// Native TQ2_0: ternary 2-bit (66 B / 256-elem blocks), value = d*(q - 1). 256-elem block so in_f
// is a multiple of 256. Same coverage set validating DEC16_TQ2_0 against dequantize_row_tq2_0.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq2_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(DType::Tq2_0, synth_tq2_0(out_f * in_f, 144), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq2_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Tq2_0,
        synth_tq2_0(out_f * in_f, 145),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq2_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (512usize, 128usize);
    let wb = synth_tq2_0(out_f * in_f, 146);
    for (m, expect, forbid) in [
        (72usize, "linear_tq2_0_cmm", "linear_tq2_0_cmm_ks"),
        (40usize, "linear_tq2_0_cmm_ks", "linear_tq2_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Tq2_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_tq2_0_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(DType::Tq2_0, synth_tq2_0(out_f * in_f, 147), in_f, out_f);
}

// Native TQ1_0: ternary base-3, 5 digits per byte (54 B / 256-elem blocks), value = d*(digit - 1).
// 256-elem block so in_f is a multiple of 256. The fiddliest decode — the base-3 element→byte
// mapping (three segments qs[0..32]/qs[32..48]/qh[0..4]) is validated against dequantize_row_tq1_0
// bit-for-bit on real Metal CI. Same coverage set: GEMV, GEMM, coop-GEMM, Linear+Add fusion.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq1_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    check_quant_linear_parity(
        DType::Tq1_0,
        synth_tq1_0_codec(256, out_f * in_f, 148),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq1_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Tq1_0,
        synth_tq1_0_codec(256, out_f * in_f, 149),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_tq1_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (512usize, 128usize);
    let wb = synth_tq1_0_codec(256, out_f * in_f, 150);
    for (m, expect, forbid) in [
        (72usize, "linear_tq1_0_cmm", "linear_tq1_0_cmm_ks"),
        (40usize, "linear_tq1_0_cmm_ks", "linear_tq1_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Tq1_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_tq1_0_parity() {
    let (in_f, out_f) = (512usize, 384usize);
    check_linear_add_fusion(
        DType::Tq1_0,
        synth_tq1_0_codec(256, out_f * in_f, 151),
        in_f,
        out_f,
    );
}

// PTQ1_0 (Prism ML): TQ1_0's codec on 128-element blocks (28 B), through the same DEC16 decode
// with the block size as its parameter. in_f is whole 128-element blocks and, past the first test,
// not a multiple of 256, so a decode keyed to TQ1_0's 256 shows. Same coverage set as TQ1_0.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_ptq1_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 384usize, 94usize);
    check_quant_linear_parity(
        DType::Ptq1_0,
        synth_tq1_0_codec(128, out_f * in_f, 160),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_ptq1_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 384usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Ptq1_0,
        synth_tq1_0_codec(128, out_f * in_f, 161),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_ptq1_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (640usize, 128usize);
    let wb = synth_tq1_0_codec(128, out_f * in_f, 162);
    for (m, expect, forbid) in [
        (72usize, "linear_ptq1_0_cmm", "linear_ptq1_0_cmm_ks"),
        (40usize, "linear_ptq1_0_cmm_ks", "linear_ptq1_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Ptq1_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_ptq1_0_parity() {
    let (in_f, out_f) = (640usize, 384usize);
    check_linear_add_fusion(
        DType::Ptq1_0,
        synth_tq1_0_codec(128, out_f * in_f, 163),
        in_f,
        out_f,
    );
}

// Q1_0 (1-bit signs, 128-element blocks) and Prism ML's PQ1_0 (its codec on 64-element blocks),
// through one DEC16 decode with the block size as its parameter. in_f is whole blocks and, for
// PQ1_0, not a multiple of 128, so a decode keyed to Q1_0's 128 shows.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q1_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 384usize, 94usize);
    check_quant_linear_parity(
        DType::Q1_0,
        synth_q1_0_codec(128, out_f * in_f, 170),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q1_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 384usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Q1_0,
        synth_q1_0_codec(128, out_f * in_f, 171),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q1_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (640usize, 128usize);
    let wb = synth_q1_0_codec(128, out_f * in_f, 172);
    for (m, expect, forbid) in [
        (72usize, "linear_q1_0_cmm", "linear_q1_0_cmm_ks"),
        (40usize, "linear_q1_0_cmm_ks", "linear_q1_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q1_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_q1_0_parity() {
    let (in_f, out_f) = (640usize, 384usize);
    check_linear_add_fusion(
        DType::Q1_0,
        synth_q1_0_codec(128, out_f * in_f, 173),
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq1_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 320usize, 94usize);
    check_quant_linear_parity(
        DType::Pq1_0,
        synth_q1_0_codec(64, out_f * in_f, 180),
        m,
        in_f,
        out_f,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq1_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 320usize, 96usize);
    check_quant_linear_parity_impl(
        DType::Pq1_0,
        synth_q1_0_codec(64, out_f * in_f, 181),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_pq1_0_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (576usize, 128usize);
    let wb = synth_q1_0_codec(64, out_f * in_f, 182);
    for (m, expect, forbid) in [
        (72usize, "linear_pq1_0_cmm", "linear_pq1_0_cmm_ks"),
        (40usize, "linear_pq1_0_cmm_ks", "linear_pq1_0_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Pq1_0,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_add_fusion_pq1_0_parity() {
    let (in_f, out_f) = (576usize, 384usize);
    check_linear_add_fusion(
        DType::Pq1_0,
        synth_q1_0_codec(64, out_f * in_f, 183),
        in_f,
        out_f,
    );
}

// Native Q8_0 half-fragment GEMM (m=18 → the hmm route; out_f % 64 != 0 keeps cmm out).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q8_0_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    let wf = rand_f32(out_f * in_f, 96);
    check_quant_linear_parity_impl(DType::Q8_0, quantize_q8_0(&wf), m, in_f, out_f, 1e-3, true);
}

// Native Q8_0 GEMV (m=1, the mul_mv_q8_0 shape: FOUR rows per simdgroup; out_f=94 exercises the
// clamped tail rows of a partial 4-row group).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q8_0_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 94usize);
    let wf = rand_f32(out_f * in_f, 97);
    check_quant_linear_parity(DType::Q8_0, quantize_q8_0(&wf), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5k_matches_dequant_reference() {
    let (m, in_f, out_f) = (2usize, 256usize, 96usize);
    check_quant_linear_parity(DType::Q5K, synth_q5k(out_f * in_f, 120), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5k_gemv_matches_dequant_reference() {
    let (m, in_f, out_f) = (1usize, 256usize, 96usize);
    check_quant_linear_parity(DType::Q5K, synth_q5k(out_f * in_f, 121), m, in_f, out_f);
}

// Native Q5_K: m=4 uses the exact-f32 row tile; m=18 uses the f16 cooperative GEMM route. The
// fused-QKV test below covers sliced weight offsets separately.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q5k_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (512usize, 128usize);
    check_quant_linear_parity_impl(
        DType::Q5K,
        synth_q5k(out_f * in_f, 122),
        4,
        in_f,
        out_f,
        1e-3,
        false,
    );
    check_quant_linear_parity_impl(
        DType::Q5K,
        synth_q5k(out_f * in_f, 122),
        18,
        in_f,
        out_f,
        2.5e-3,
        true,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_woff_q5k_gemv() {
    let (in_f, slices) = (256usize, [128usize, 64, 64]);
    check_linear_woff(
        DType::Q5K,
        synth_q5k(256 * in_f, 123),
        1,
        in_f,
        &slices,
        false,
        1e-3,
    );
}

// K-quants are the formats real checkpoints actually ship. Exercise the Metal dequant path
// (`weight_buf` → `dequant_block`) for Q4_K and Q6_K, same dequant-reference comparison as Q8_0.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4k_matches_dequant_reference() {
    let (m, in_f, out_f) = (2usize, 256usize, 96usize);
    check_quant_linear_parity(DType::Q4K, synth_q4k(out_f * in_f, 26), m, in_f, out_f);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q6k_matches_dequant_reference() {
    let (m, in_f, out_f) = (2usize, 256usize, 96usize);
    check_quant_linear_parity(DType::Q6K, synth_q6k(out_f * in_f, 27), m, in_f, out_f);
}

// m = 2..8 K-quants route to the token-parallel multi-row GEMV (`linear_q4k_mrv` /
// `linear_q6k_mrv`: one simdgroup per (row pair, token) running the single-row mul_mv body, so
// the m tokens sharing a row pair read its weight blocks together). An odd out_f leaves the last
// row pair with one live row, whose body re-reads that row rather than the one past the bank end.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4k_multirow_matches_dequant_reference() {
    for (m, in_f, out_f) in [(5usize, 512usize, 94usize), (5, 512, 95)] {
        check_quant_linear_parity(DType::Q4K, synth_q4k(out_f * in_f, 110), m, in_f, out_f);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q6k_multirow_matches_dequant_reference() {
    for (m, in_f, out_f) in [(3usize, 512usize, 96usize), (3, 512, 95)] {
        check_quant_linear_parity(DType::Q6K, synth_q6k(out_f * in_f, 111), m, in_f, out_f);
    }
}

// m=1 routes to the GEMV kernels — decode's path, distinct from the m=2 row-tiled and m>=16 GEMM
// routes the tests above/below take. The odd out_f covers the one-live-row tail pair.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4k_gemv_matches_dequant_reference() {
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (1, 256, 95)] {
        check_quant_linear_parity(DType::Q4K, synth_q4k(out_f * in_f, 30), m, in_f, out_f);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q6k_gemv_matches_dequant_reference() {
    for (m, in_f, out_f) in [(1usize, 256usize, 96usize), (1, 256, 95)] {
        check_quant_linear_parity(DType::Q6K, synth_q6k(out_f * in_f, 31), m, in_f, out_f);
    }
}

// m >= 16 routes to the simdgroup_matrix GEMM kernels (`linear_quik*_mm`); m=18 also covers the
// partial row tile's scalar fallback (18 = 2 full 8-row tiles + 2 remainder rows).
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4k_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    // m >= 16 runs the half-fragment GEMM (f16 operands, f32 accumulate — the llama.cpp trade,
    // well under quantization error); the reference below rounds its operands the same way.
    check_quant_linear_parity_impl(
        DType::Q4K,
        synth_q4k(out_f * in_f, 28),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

// out_f % 64 == 0 routes m=72 to single-pass `linear_*_cmm` (two full 32-row tiles + 8-row
// partial) and m=40 to split-K `linear_*_cmm_ks` (one full 32-row tile + 8-row partial).
// Same f16-operand reference as the other GEMM tests.
#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q4k_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_q4k(out_f * in_f, 32);
    for (m, expect, forbid) in [
        (72usize, "linear_q4k_cmm", "linear_q4k_cmm_ks"),
        (40usize, "linear_q4k_cmm_ks", "linear_q4k_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q4K,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q6k_coop_gemm_matches_dequant_reference() {
    let (in_f, out_f) = (256usize, 128usize);
    let wb = synth_q6k(out_f * in_f, 33);
    for (m, expect, forbid) in [
        (72usize, "linear_q6k_cmm", "linear_q6k_cmm_ks"),
        (40usize, "linear_q6k_cmm_ks", "linear_q6k_cmm"),
    ] {
        check_quant_linear_parity_kernel(
            DType::Q6K,
            wb.clone(),
            (m, in_f, out_f),
            1e-3,
            true,
            expect,
            forbid,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_q6k_gemm_matches_dequant_reference() {
    let (m, in_f, out_f) = (18usize, 256usize, 96usize);
    // Half-fragment GEMM path — see the Q4K GEMM test for the f16-operand rationale.
    check_quant_linear_parity_impl(
        DType::Q6K,
        synth_q6k(out_f * in_f, 29),
        m,
        in_f,
        out_f,
        1e-3,
        true,
    );
}

/// `xs` as the half-cast GEMMs see it: each row scaled by the power of two `row_scale_f16`
/// picks, rounded to f16, and scaled back. Scaling by a power of two is exact, so this is f16's
/// rounding at the row's own exponent — including rows whose magnitudes are past f16 max, which
/// a bare f16 cast would round to infinity.
pub fn f16_row_rounded(xs: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(m * k);
    for r in 0..m {
        let row = &xs[r * k..(r + 1) * k];
        let rmax = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let scale = if rmax <= 65504.0 {
            1.0
        } else {
            let biased = (rmax.to_bits() >> 23) & 0xFF;
            f32::from_bits((biased - 14) << 23)
        };
        out.extend(
            row.iter()
                .map(|&v| half::f16::from_f32(v / scale).to_f32() * scale),
        );
    }
    out
}

/// Helper for large-activation (`> 65504.0`) half-cast prefill GEMM parity tests.
/// Mixes normal-range rows with loud rows (`~1e5`, past f16 max `65504.0`) so both scaled and
/// unscaled rows are exercised in the same dispatch, and verifies every output is finite and
/// matches the reference within `tol` relative error. The reference mirrors the kernel's f16
/// operand rounding — each activation row after its power-of-two scale, and the dequantized
/// weights — as the other half-fragment GEMM tests do, so a cancelling dot product is not
/// charged for f16's rounding that the kernel and the reference would otherwise disagree on.
/// The bound activation stays the raw loud values: the kernel's own scaling and cast are what
/// the test exercises.
fn check_large_activation_gemm_parity(
    dtype: DType,
    wbytes: Vec<u8>,
    m: usize,
    in_f: usize,
    out_f: usize,
    tol: f32,
    expect_kerns: &[&str],
) {
    check_large_activation_gemm_parity_cfg(
        dtype,
        wbytes,
        (m, in_f, out_f),
        tol,
        expect_kerns,
        Config::default(),
    );
}

fn check_large_activation_gemm_parity_cfg(
    dtype: DType,
    wbytes: Vec<u8>,
    (m, in_f, out_f): (usize, usize, usize),
    tol: f32,
    expect_kerns: &[&str],
    cfg: Config,
) {
    use infr_gguf::dequant::dequant_block;
    let mut xs = rand_f32(m * in_f, 240);
    // Scale odd rows (and row 0) past half::f16::MAX (65504.0) while leaving other rows normal.
    for r in 0..m {
        if r == 0 || r % 2 == 1 {
            for c in 0..in_f {
                xs[r * in_f + c] *= 1.0e5;
            }
        }
    }
    let wref = dequant_block(dtype, &wbytes).unwrap();
    let xs_ref = f16_row_rounded(&xs, m, in_f);
    let wref: Vec<f32> = wref
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect();
    let reference = ref_linear(&xs_ref, &wref, m, in_f, out_f);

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
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    let be = MetalBackend::new_with(Arc::new(cfg)).expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, m * out_f);
    let names = be.dispatched_kernel_names();
    for &k in expect_kerns {
        assert!(
            names.contains(&k),
            "expected Metal kernel `{k}` to dispatch; saw {names:?}"
        );
    }
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        assert!(
            mm.is_finite(),
            "{dtype:?} elem {i}: non-finite metal={mm} (ref={r})"
        );
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            err <= tol,
            "{dtype:?} elem {i}: ref={r} metal={mm} err={err} > {tol}"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_large_activations_cmm_parity() {
    // m=72 stays above the m <= 64 split-K band and covers two full 32-row tiles plus an 8-row
    // partial tile on `linear_q4k_cmm`.
    let (m, in_f, out_f) = (72usize, 256usize, 128usize);
    check_large_activation_gemm_parity(
        DType::Q4K,
        synth_q4k(out_f * in_f, 241),
        m,
        in_f,
        out_f,
        2.5e-3,
        &["row_scale_f16", "linear_q4k_cmm"],
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn cmm_scaled_row_flag_detects_each_simdgroup_and_clean_tile() {
    use infr_gguf::dequant::dequant_block;
    // Five full 32-row tiles (m=160 stays above the m <= 64 split-K band): tiles 0..=3 each have
    // a single loud row (> f16::MAX) in one distinct simdgroup (0..=3), so dropping any term from
    // `sg_scaled[0] | sg_scaled[1] | sg_scaled[2] | sg_scaled[3]` fails; tile 4 has no loud rows
    // and takes the direct full-tile `simdgroup_store` path.
    let (m, in_f, out_f) = (160usize, 256usize, 128usize);
    let dtype = DType::Q4K;
    let wbytes = synth_q4k(out_f * in_f, 244);
    let mut xs = rand_f32(m * in_f, 245);
    for r in [3usize, 43, 83, 123] {
        for c in 0..in_f {
            xs[r * in_f + c] *= 1.0e5;
        }
    }
    let wref: Vec<f32> = dequant_block(dtype, &wbytes)
        .unwrap()
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect();
    let xs_ref = f16_row_rounded(&xs, m, in_f);
    let reference = ref_linear(&xs_ref, &wref, m, in_f, out_f);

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
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    let be = MetalBackend::new_with(Arc::new(Config::default())).expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, m * out_f);
    let names = be.dispatched_kernel_names();
    for k in ["row_scale_f16", "linear_q4k_cmm"] {
        assert!(
            names.contains(&k),
            "expected Metal kernel `{k}` to dispatch; saw {names:?}"
        );
    }
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        assert!(
            mm.is_finite(),
            "{dtype:?} elem {i}: non-finite metal={mm} (ref={r})"
        );
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            err <= 2.5e-3,
            "{dtype:?} elem {i}: ref={r} metal={mm} err={err} > 2.5e-3"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_large_activations_cmm_ks_parity() {
    // m=12 with deep k=2048 and out_f=256 engages split-K `linear_q4k_cmm_ks` + `cmm_ks_reduce`
    // when SMM is switched off.
    let (m, in_f, out_f) = (12usize, 2048usize, 256usize);
    let mut cfg = Config::default();
    cfg.kernels.metal.smm = false;
    check_large_activation_gemm_parity_cfg(
        DType::Q4K,
        synth_q4k(out_f * in_f, 242),
        (m, in_f, out_f),
        5e-3,
        &["row_scale_f16", "linear_q4k_cmm_ks", "cmm_ks_reduce"],
        cfg,
    );
    // m=40 with default config exercises both a full 32-row tile (`rt + 32 <= p.m`) and an 8-row
    // partial tile on `linear_q4k_cmm_ks` + `cmm_ks_reduce`.
    let (m, in_f, out_f) = (40usize, 512usize, 128usize);
    check_large_activation_gemm_parity(
        DType::Q4K,
        synth_q4k(out_f * in_f, 243),
        m,
        in_f,
        out_f,
        5e-3,
        &["row_scale_f16", "linear_q4k_cmm_ks", "cmm_ks_reduce"],
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_large_activations_smm_parity() {
    // Same loud rows (~1e5, past f16 max) through pure-f32 `linear_q4k_smm_rt2` — verifies SMM
    // skips `row_scale_f16` and stays finite and accurate against the f32 reference.
    let (m, in_f, out_f) = (12usize, 2048usize, 256usize);
    let mut xs = rand_f32(m * in_f, 240);
    for r in 0..m {
        if r == 0 || r % 2 == 1 {
            for c in 0..in_f {
                xs[r * in_f + c] *= 1.0e5;
            }
        }
    }
    let wbytes = synth_q4k(out_f * in_f, 242);
    let wref = infr_gguf::dequant::dequant_block(DType::Q4K, &wbytes).unwrap();
    let reference = ref_linear(&xs, &wref, m, in_f, out_f);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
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
    let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, m * out_f);
    let names = be.dispatched_kernel_names();
    assert!(
        names.contains(&"linear_q4k_smm_rt2"),
        "expected linear_q4k_smm_rt2; saw {names:?}"
    );
    assert!(
        !names.contains(&"row_scale_f16"),
        "SMM should not dispatch row_scale_f16; saw {names:?}"
    );
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        assert!(
            mm.is_finite(),
            "Q4K elem {i}: non-finite metal={mm} (ref={r})"
        );
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            err <= 1e-3,
            "Q4K elem {i}: ref={r} metal={mm} err={err} > 1e-3"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_large_activations_hmm_parity() {
    // out_f=96 (not a multiple of 64, multiple of 16) with m=36 hits `linear_q4k_hmm` on both
    // the full 32-row MMA tile and the 4-row partial scalar tail.
    let (m, in_f, out_f) = (36usize, 256usize, 96usize);
    check_large_activation_gemm_parity(
        DType::Q4K,
        synth_q4k(out_f * in_f, 243),
        m,
        in_f,
        out_f,
        2.5e-3,
        &["cast_f32_f16_srow", "linear_q4k_hmm"],
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_expanded_quant_mrv_matches_dequant_reference() {
    use infr_gguf::dequant::dequant_block;
    use infr_testkit::synth_weight;
    // m=5 is inside the 2..=8 `_mrv` band and above both measured RT exceptions (IQ4_NL m=2..=4,
    // Q5_K m=4). out_f=95 (odd, non-multiple of 4) exercises tail-row clamping across rpg=1/2/4.
    let (m, in_f, out_f) = (5usize, 256usize, 95usize);
    let xs = rand_f32(m * in_f, 250);
    let cases: &[(DType, &str, Vec<u8>)] = &[
        (
            DType::Q4_0,
            "linear_q4_0_mrv",
            quantize_q4_0(&rand_f32(out_f * in_f, 251)),
        ),
        (
            DType::Q4_1,
            "linear_q4_1_mrv",
            synth_q4_1(out_f * in_f, 252),
        ),
        (
            DType::Q5_0,
            "linear_q5_0_mrv",
            synth_q5_0(out_f * in_f, 253),
        ),
        (
            DType::Q5_1,
            "linear_q5_1_mrv",
            synth_q5_1(out_f * in_f, 254),
        ),
        (
            DType::Q8_0,
            "linear_q8_0_mrv",
            quantize_q8_0(&rand_f32(out_f * in_f, 255)),
        ),
        (DType::Q5K, "linear_q5k_mrv", synth_q5k(out_f * in_f, 256)),
        (
            DType::Q3K,
            "linear_q3k_mrv",
            synth_weight(DType::Q3K, out_f * in_f, 257),
        ),
        (
            DType::Q2K,
            "linear_q2k_mrv",
            synth_weight(DType::Q2K, out_f * in_f, 258),
        ),
        (
            DType::Iq4Nl,
            "linear_iq4nl_mrv",
            synth_weight(DType::Iq4Nl, out_f * in_f, 259),
        ),
        (
            DType::Iq4Xs,
            "linear_iq4xs_mrv",
            synth_weight(DType::Iq4Xs, out_f * in_f, 260),
        ),
        (
            DType::Mxfp4,
            "linear_mxfp4_mrv",
            synth_mxfp4(out_f * in_f, 261),
        ),
        (
            DType::Nvfp4,
            "linear_nvfp4_mrv",
            synth_nvfp4(out_f * in_f, 262),
        ),
    ];
    for (dtype, expect_kern, wbytes) in cases {
        let wref = dequant_block(*dtype, wbytes).unwrap();
        let reference = ref_linear(&xs, &wref, m, in_f, out_f);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], *dtype));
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
        let bound = vec![(x, f32_bytes(&xs)), (w, wbytes.clone())];
        // Disable SMM so m=5 still exercises the `_mrv` route for all 12 formats (including IQ4_NL,
        // whose RT exception covers m=2..=4).
        let mut cfg = Config::default();
        cfg.kernels.metal.smm = false;
        let be = MetalBackend::new_with(Arc::new(cfg)).expect("metal backend");
        be.observe_dispatches(true);
        let mtl = run(&be, &g, &bound, dst, m * out_f);
        let names = be.dispatched_kernel_names();
        assert!(
            names.contains(expect_kern),
            "{dtype:?}: expected `{expect_kern}` to dispatch; saw {names:?}"
        );
        assert_close(&reference, &mtl, 1e-3, &format!("mrv {dtype:?}"));
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_float_mrv_matches_reference() {
    let (m, in_f, out_f) = (4usize, 256usize, 95usize);
    let xs = rand_f32(m * in_f, 270);
    let wf = rand_f32(out_f * in_f, 271);
    // The reference decodes the SAME weight bytes the kernel reads: `bf16_bytes` truncates to the
    // top 16 bits, where `half::bf16::from_f32` rounds to nearest.
    let f16_ref = infr_gguf::dequant::dequant_block(DType::F16, &f16_bytes(&wf)).unwrap();
    let bf16_ref = infr_gguf::dequant::dequant_block(DType::Bf16, &bf16_bytes(&wf)).unwrap();
    let cases: &[(DType, &str, Vec<u8>, &[f32])] = &[
        (DType::F16, "linear_f16_mrv", f16_bytes(&wf), &f16_ref),
        (DType::Bf16, "linear_bf16_mrv", bf16_bytes(&wf), &bf16_ref),
        (DType::F32, "linear_f32_mrv", f32_bytes(&wf), &wf),
    ];
    for &(dtype, expect_kern, ref wbytes, wref) in cases {
        let reference = ref_linear(&xs, wref, m, in_f, out_f);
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
        let bound = vec![(x, f32_bytes(&xs)), (w, wbytes.clone())];
        let be = MetalBackend::new().expect("metal backend");
        be.observe_dispatches(true);
        let mtl = run(&be, &g, &bound, dst, m * out_f);
        let names = be.dispatched_kernel_names();
        assert!(
            names.contains(&expect_kern),
            "{dtype:?}: expected `{expect_kern}` to dispatch; saw {names:?}"
        );
        assert_close(&reference, &mtl, 1e-3, &format!("float mrv {dtype:?}"));
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn linear_f16_cmm_ks_deep_k_matches_reference() {
    const TEST: &str = "linear_f16_cmm_ks_deep_k_matches_reference";
    let out_f = 128usize;
    let be = MetalBackend::new_with(Arc::new(Config::default())).expect("metal backend");
    // Cover even split-K (`32_768 = 8 * 4096`) at both partial (`m = 16`) and full+partial
    // (`m = 37`) token tiles, plus `32_800` (`ksplit = 8, kchunk = 4128`) whose last split is
    // shorter (`3904` elements). Activations mimic `sc_embT` softmax probabilities: each row has a
    // non-half-exact ~0.5 peak (which catches `half` staging against the `1e-4` tolerance, since
    // half's step on `[0.5, 1)` is `~4.9e-4`) plus a small `~1.5e-5` tail mimicking softmax shape.
    for (m, in_f, seed) in [
        (16usize, 32_768usize, 0xA11Cu64),
        (37, 32_768, 0xA11D),
        (16, 32_800, 0xA11E),
    ] {
        let wf_raw = rand_f32(out_f * in_f, seed);
        let wbytes = f16_bytes(&wf_raw);
        let wref: Vec<f32> = wf_raw
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let mut xs: Vec<f32> = rand_f32(m * in_f, seed ^ 0x5555)
            .into_iter()
            .map(|v| (v.abs() + 0.5) * 1.5e-5)
            .collect();
        for r in 0..m {
            xs[r * in_f + (r * 997) % in_f] = 0.5 + 1.0e-4 * (r as f32);
        }
        let reference = ref_linear(&xs, &wref, m, in_f, out_f);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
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
        let bound = vec![(x, f32_bytes(&xs)), (w, wbytes)];
        be.observe_dispatches(true);
        let mtl = run(&be, &g, &bound, dst, m * out_f);
        assert_close(
            &reference,
            &mtl,
            1e-4,
            &format!("f16 cmm_ks m={m} in_f={in_f}"),
        );
        match be.kernel_fits("linear_f16_cmm_ks", 128) {
            Err(why) => infr_testkit::not_exercised(TEST, &why),
            Ok(()) => {
                be.assert_kernel_dispatched("linear_f16_cmm_ks");
                be.assert_kernel_dispatched("cmm_ks_reduce_unscaled");
                assert!(
                    !be.dispatched_kernel_names().contains(&"row_scale_f16"),
                    "float-staged linear_f16_cmm_ks should not run row_scale_f16"
                );
            }
        }
    }
}
