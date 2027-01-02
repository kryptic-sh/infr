#![cfg(not(target_os = "macos"))]
//! The tuning parameter `gemm.mmq_lo` through the adapter: a prefill `Op::Linear` on the
//! non-coopmat tier (`kernels.vulkan.coopmat` off, so it runs on any device with a packed int8
//! dot) runs on two int8 codes per activation when the parameter is on, both where a `-DACT_LO`
//! GEMM reads both codes in one dispatch (Q8_0, Q5_K, Q4_0, IQ4_XS) and where the format's plain
//! GEMM runs once per code and the second output is added scaled (`nc_prefill_gemm`'s two-pass arm:
//! Q3_K, IQ4_NL). Each is held to the exact f64 dot of the f32 activations against the host
//! dequant of the same weight bytes, at least `GAIN` times closer than the same Linear with the
//! parameter off, so a route that ignores the parameter fails. The kernels each run built tell
//! the two routes apart. A Q8_0 `Linear` too narrow for any tile runs the int8 multi-row GEMV
//! instead (`mmv_mrow.untiled_int8`), and is held to the same gain.
//!
//! Run: `cargo test -p infr-vulkan --release --test two_code_linear -- --ignored --nocapture`
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

/// A whole 64-row tile of prefill rows.
const M: usize = 64;
const IN_F: usize = 512;
const OUT_F: usize = 128;
/// How much closer to the exact dot two codes must come than one.
const GAIN: f64 = 30.0;

/// A backend on the non-coopmat tier with `gemm.mmq_lo` set to `lo`, on the device `INFR_DEV`
/// names. The rest of the environment's tuning (`INFR_TUNE`) still applies; this test's setting is
/// added above it.
fn backend(lo: bool) -> Option<VulkanBackend> {
    let lo = lo.to_string();
    backend_with(&[("gemm.mmq_lo", lo.as_str())])
}

/// [`backend`] with `tune` as this test's settings.
fn backend_with(tune: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::gpu_env::env_config_with_tune(tune);
    cfg.kernels.vulkan.coopmat = false;
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
}

/// `y[M, out_f] = x · Wᵀ` through the graph, and the kernels the run built.
fn linear(
    be: &VulkanBackend,
    dt: DType,
    out_f: usize,
    wb: &[u8],
    x: &[f32],
) -> (Vec<f32>, Vec<&'static str>) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![M, IN_F], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, IN_F], dt));
    let yi = g.output(TensorDesc::new(vec![M, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: M as u32,
        in_f: IN_F as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile");
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(x)).unwrap();
    let w = be.alloc(wb.len(), BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), wb).unwrap();
    let yb = be.alloc(M * out_f * 4, BufferUsage::Readback).unwrap();
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, w.as_ref());
    binds.bind(yi, yb.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut y = vec![0f32; M * out_f];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut y))
        .unwrap();
    (y, be.built_kernel_names())
}

/// Activations with gemma-3's spread: five decades of row magnitude, and one element in 160
/// standing 40 times above the rest of its block.
fn activations() -> Vec<f32> {
    (0..M * IN_F)
        .map(|i| {
            let (r, k) = (i / IN_F, i % IN_F);
            let spike = if k % 160 == 7 { 40.0 } else { 1.0 };
            let ramp = 1.0 + (i % 97) as f32 * 0.05;
            (i as f32 * 0.37).sin() * ramp * spike * 10f32.powi((r % 5) as i32 - 2)
        })
        .collect()
}

/// The worst error of `got` against the exact dot, over each output's absolute term sum.
fn worst_error(got: &[f32], x: &[f32], w: &[f32], out_f: usize) -> f64 {
    let mut worst = 0f64;
    for r in 0..M {
        for o in 0..out_f {
            let (mut exact, mut mag) = (0f64, 0f64);
            for k in 0..IN_F {
                let t = x[r * IN_F + k] as f64 * w[o * IN_F + k] as f64;
                exact += t;
                mag += t.abs();
            }
            worst = infr_testkit::nan_max64(worst, (got[r * out_f + o] as f64 - exact).abs() / mag);
        }
    }
    worst
}

#[test]
#[ignore = "requires a Vulkan GPU with int8 dot"]
fn mmq_lo_runs_two_codes_through_the_adapter() {
    let Some(probe) = backend(true) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !probe.capabilities().i8_dot {
        infr_testkit::note_skip(
            &"no int8 dot here (or `kernels.vulkan.i8_dot` off), so no int8 GEMM runs",
        );
        return;
    }
    drop(probe);
    let x = activations();
    // Q8_0, Q5_K, Q4_0 and IQ4_XS read both codes in one dispatch (`-DACT_LO`); Q3_K and IQ4_NL
    // have no such build and take the two-pass arm. Q4_0's and IQ4_XS's fused kernels are
    // exact-named because neither has a wide tile to intercept it; Q8_0 may take the wide two-code
    // tile.
    for (dt, fused, want) in [
        (DType::Q8_0, true, None),
        (DType::Q5K, true, None),
        (DType::Q4_0, true, Some("native_gemm_mmq_q4_0_lo")),
        (DType::Iq4Xs, true, Some("native_gemm_mmq_iq4_xs_lo")),
        (DType::Q3K, false, None),
        (DType::Iq4Nl, false, None),
    ] {
        let wb = infr_testkit::synth_weight(dt, OUT_F * IN_F, 7);
        let w = infr_testkit::dequant_oracle(dt, &wb);
        // A backend per format and setting, so the kernels built are this run's alone.
        let (y1, _) = linear(&backend(false).expect("Vulkan device"), dt, OUT_F, &wb, &x);
        let (y2, built) = linear(&backend(true).expect("Vulkan device"), dt, OUT_F, &wb, &x);
        let (e1, e2) = (
            worst_error(&y1, &x, &w, OUT_F),
            worst_error(&y2, &x, &w, OUT_F),
        );
        println!(
            "{dt:?}: worst error / term sum, one code {e1:e}, two codes {e2:e}, gain {:.0}",
            e1 / e2
        );
        assert!(
            built.contains(&"quant_q8_lo"),
            "{dt:?}: the two-code quantizer did not run ({built:?})"
        );
        let lo_gemm = built
            .iter()
            .any(|k| k.ends_with("_lo") && k.contains("gemm"));
        if fused {
            assert!(lo_gemm, "{dt:?}: no two-code GEMM ran ({built:?})");
        } else {
            // `add_scaled` adds the second code's output to the first's.
            assert!(
                built.contains(&"add_scaled") && !lo_gemm,
                "{dt:?}: the two-pass arm did not run ({built:?})"
            );
        }
        if let Some(want) = want {
            assert!(
                built.contains(&want),
                "{dt:?}: `{want}` did not run ({built:?})"
            );
        }
        assert!(
            e2 * GAIN <= e1,
            "{dt:?}: two codes {e2:e} not {GAIN}x closer to the exact dot than one ({e1:e})"
        );
    }
}

/// `gemm.mmq_lo_joint` picks the joint two-code build of the tile the format runs on, the wide
/// tile and the 64x64 one alike, and leaves a format without a joint build (Q4_0, IQ4_XS) on its
/// split one. Each output is held to the exact dot as in
/// `mmq_lo_runs_two_codes_through_the_adapter`.
#[test]
#[ignore = "requires a Vulkan GPU with int8 dot"]
fn mmq_lo_joint_picks_the_joint_builds_through_the_adapter() {
    let Some(probe) = backend(true) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !probe.capabilities().i8_dot {
        infr_testkit::note_skip(
            &"no int8 dot here (or `kernels.vulkan.i8_dot` off), so no int8 GEMM runs",
        );
        return;
    }
    drop(probe);
    let x = activations();
    for (dt, wide, joint, kernel) in [
        (
            DType::Q4K,
            "128x64",
            "true",
            "native_gemm_mmq_wide_q4k_128x64_lo_joint",
        ),
        (
            DType::Q4K,
            "128x64",
            "false",
            "native_gemm_mmq_wide_q4k_128x64_lo",
        ),
        (DType::Q4K, "off", "true", "native_gemm_mmq_q4k_lo_joint"),
        (DType::Q4_0, "off", "true", "native_gemm_mmq_q4_0_lo"),
        (DType::Iq4Xs, "off", "true", "native_gemm_mmq_iq4_xs_lo"),
        (
            DType::Q8_0,
            "128x64",
            "true",
            "native_gemm_mmq_wide_q8_0_128x64_lo_joint",
        ),
        (DType::Q5K, "off", "true", "native_gemm_mmq_q5k_lo_joint"),
        (
            DType::Q5K,
            "128x64",
            "true",
            "native_gemm_mmq_wide_q5k_128x64_lo_joint",
        ),
        (
            DType::Q2_0,
            "128x64",
            "true",
            "native_gemm_mmq_wide_q2_0_128x64_lo",
        ),
    ] {
        let wb = infr_testkit::synth_weight(dt, OUT_F * IN_F, 7);
        let w = infr_testkit::dequant_oracle(dt, &wb);
        let be = backend_with(&[
            ("gemm.dp4a_kq", "false"),
            ("gemm.mmq_lo", "true"),
            ("gemm.mmq_wide", wide),
            ("gemm.mmq_wide_min_m", "1"),
            ("gemm.mmq_lo_joint", joint),
        ])
        .expect("Vulkan device");
        let (y1, _) = linear(&backend(false).expect("Vulkan device"), dt, OUT_F, &wb, &x);
        let (y2, built) = linear(&be, dt, OUT_F, &wb, &x);
        assert!(
            built.contains(&kernel),
            "{dt:?}: {kernel} did not run ({built:?})"
        );
        let (e1, e2) = (
            worst_error(&y1, &x, &w, OUT_F),
            worst_error(&y2, &x, &w, OUT_F),
        );
        println!("{dt:?} {kernel}: one code {e1:e}, two codes {e2:e}");
        assert!(
            e2 * GAIN <= e1,
            "{dt:?} {kernel}: two codes {e2:e} not {GAIN}x closer to the exact dot than one ({e1:e})"
        );
    }
}

/// A Q8_0 `Linear` of 16 outputs (Qwen3.5's `ssm_alpha`), which no GEMM tile fits, takes both codes
/// on the int8 multi-row GEMV where `gemm.mmq_lo` is on for the format: with one, it would be the
/// coarsest `Linear` of a two-code prefill.
#[test]
#[ignore = "requires a Vulkan GPU with int8 dot"]
fn an_untiled_linear_runs_two_codes_where_its_format_does() {
    const NARROW: usize = 16;
    let be = |lo: &str| {
        backend_with(&[
            ("gemm.mmq_lo", lo),
            ("gemm.kq_fma", "false"),
            ("mmv_mrow.untiled_int8", "true"),
            ("mmv_mrow.min_elems", "0"),
            ("mmv_mrow.min_m", "2"),
            ("mmv_mrow.max_m", "16"),
        ])
    };
    let Some(two) = be("true") else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !two.capabilities().i8_dot {
        infr_testkit::note_skip(
            &"no int8 dot here (or `kernels.vulkan.i8_dot` off), so no int8 GEMV runs",
        );
        return;
    }
    let dt = DType::Q8_0;
    let x = activations();
    let wb = infr_testkit::synth_weight(dt, NARROW * IN_F, 7);
    let w = infr_testkit::dequant_oracle(dt, &wb);
    let one = be("false").expect("Vulkan device");
    let (y1, built1) = linear(&one, dt, NARROW, &wb, &x);
    let (y2, built2) = linear(&two, dt, NARROW, &wb, &x);
    for (built, kernels) in [
        (&built1, ["quant_q8", "native_mmv_mrow_q8_0_m16_rt"]),
        (&built2, ["quant_q8_lo", "native_mmv_mrow_q8_0_m16_rt_lo"]),
    ] {
        for k in kernels {
            assert!(built.contains(&k), "`{k}` did not run ({built:?})");
        }
    }
    let (e1, e2) = (
        worst_error(&y1, &x, &w, NARROW),
        worst_error(&y2, &x, &w, NARROW),
    );
    println!("untiled {dt:?}: worst error / term sum, one code {e1:e}, two codes {e2:e}");
    assert!(
        e2 * GAIN <= e1,
        "two codes {e2:e} not {GAIN}x closer to the exact dot than one ({e1:e})"
    );
}
