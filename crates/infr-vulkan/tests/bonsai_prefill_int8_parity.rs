#![cfg(not(target_os = "macos"))]
//! GPU↔host parity for the Bonsai 1-bit and ternary prefill GEMMs — `Q1_0`, `PQ1_0`, `TQ1_0`,
//! and `PTQ1_0` across the int8 MMQ dense tile, the wide MMQ tile, and the int8
//! cooperative-matrix K-quant prefill GEMM at `m = 64` (medium tile) and `m = 128` (large tile).
//!
//! Each case drives `Op::Linear` on a backend pinned to the route under test, requires the
//! expected kernel in `built_kernel_names()`, checks bitwise determinism across two executions,
//! and scores the output against the host-dequantized weight reference within the int8-activation
//! tolerance.
//!
//! Run:
//! `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --test bonsai_prefill_int8_parity -- --ignored --nocapture`

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

const DTYPES: [(DType, &str); 4] = [
    (DType::Q1_0, "q1_0"),
    (DType::Pq1_0, "pq1_0"),
    (DType::Tq1_0, "tq1_0"),
    (DType::Ptq1_0, "ptq1_0"),
];

/// Run one `Op::Linear` on `be`, require `expected_kernel` to have been built, check determinism
/// across two executions, and compare against the f32 CPU reference over the dequantized weights.
fn check_linear_case(
    be: &VulkanBackend,
    dt: DType,
    label: &str,
    m: usize,
    k: usize,
    n: usize,
    expected_kernel: &str,
) {
    let rows = infr_testkit::synth_weight(dt, n * k, 0x5eedu32 ^ dt as u32);
    let padded = pad_to_u32_align(&rows);
    let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();

    let x: Vec<f32> = (0..m * k)
        .map(|i| {
            ((i as f32 * 0.37 + dt as u64 as f32 * 0.13).sin()) * (1.0 + (i % 97) as f32 * 0.04)
        })
        .collect();

    let wb = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &padded).unwrap();
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let yb = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![n * k], dt));
    let yi = g.output(TensorDesc::new(vec![m, n], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: k as u32,
        out_f: n as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, wb.as_ref());
    binds.bind(yi, yb.as_ref());

    be.execute(plan.as_ref(), &binds).expect("execute 1");
    let mut got1 = vec![0f32; m * n];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got1))
        .unwrap();

    be.execute(plan.as_ref(), &binds).expect("execute 2");
    let mut got2 = vec![0f32; m * n];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got2))
        .unwrap();
    let ndiff = got1
        .iter()
        .zip(&got2)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(ndiff, 0, "{label}: non-deterministic in {ndiff} elements");

    let names = be.built_kernel_names();
    assert!(
        names.iter().any(|s| s.starts_with(expected_kernel)),
        "{label}: expected `{expected_kernel}` in built kernels: {names:?}"
    );

    let mut sum_sq_err = 0f64;
    let mut sum_sq_ref = 0f64;
    let mut worst_rel_mag = 0f64;
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for o in 0..n {
            let wr = &w_host[o * k..(o + 1) * k];
            let mut want = 0f64;
            let mut mag = 0f64;
            for j in 0..k {
                let p = xr[j] as f64 * wr[j] as f64;
                want += p;
                mag += p.abs();
            }
            let g = got1[r * n + o] as f64;
            assert!(g.is_finite(), "{label}: non-finite output at ({r}, {o})");
            let err = (g - want).abs();
            sum_sq_err += err * err;
            sum_sq_ref += want * want;
            if mag > 0.0 {
                worst_rel_mag = worst_rel_mag.max(err / mag);
            }
        }
    }
    let rel_rms = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
    eprintln!(
        "{label} (m={m} k={k} n={n}): rel_rms={rel_rms:.4e} worst_err/mag={worst_rel_mag:.4e}"
    );
    assert!(
        rel_rms < 1.5e-2,
        "{label}: rel_rms {rel_rms:e} exceeds int8 bound"
    );
    assert!(
        worst_rel_mag < 2.0e-2,
        "{label}: worst_err/mag {worst_rel_mag:e} exceeds int8 bound"
    );
}

/// Probe whether `gemm_i8cm_kq` is armed on `be` by running a small `Q4K` `Op::Linear` and
/// observing `be.i8cm_kq_counts()`.
fn i8cm_kq_armed(be: &VulkanBackend) -> bool {
    let (m, k, n) = (64usize, 256usize, 64usize);
    let w = infr_testkit::synth_weight(DType::Q4K, n * k, 1);
    let wb = be.alloc(w.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &w).unwrap();
    let xb = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
    let yb = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![n, k], DType::Q4K));
    let yi = g.output(TensorDesc::new(vec![m, n], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: k as u32,
        out_f: n as u32,
        w_off: 0,
    });
    let plan = be.compile(&g).expect("compile probe");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, wb.as_ref());
    binds.bind(yi, yb.as_ref());
    let before = be.i8cm_kq_counts();
    be.execute(plan.as_ref(), &binds).expect("execute probe");
    let after = be.i8cm_kq_counts();
    after.large_tile > before.large_tile || after.medium_tile > before.medium_tile
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmq_dense_and_wide_bonsai_prefill_match_cpu() {
    let Some(probe) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let i8_dot = probe.capabilities().i8_dot;
    drop(probe);
    if !i8_dot {
        infr_testkit::note_skip(
            &"NOT RUN mmq_dense_and_wide_bonsai_prefill_match_cpu: the device lacks int8 dot",
        );
        return;
    }

    let dense_cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm.quant_coopmat", "false"),
        ("gemm.mmq", "true"),
        ("gemm.mmq_wide", "off"),
        ("gemm.dp4a_kq", "false"),
        ("gemm_i8cm_kq.enabled", "false"),
        ("gemm.i8_coopmat_q8", "false"),
        ("gemm_f8cm.enabled", "false"),
    ]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(dense_cfg)).expect("Vulkan device");
    for (dt, format) in DTYPES {
        let expected = format!("native_gemm_mmq_{format}");
        check_linear_case(
            &be,
            dt,
            &format!("dense {format}"),
            128,
            512,
            128,
            &expected,
        );
    }

    let wide_cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm.quant_coopmat", "false"),
        ("gemm.mmq", "true"),
        ("gemm.mmq_wide", "128x64"),
        ("gemm.mmq_wide_min_m", "1"),
        ("gemm.dp4a_kq", "false"),
        ("gemm_i8cm_kq.enabled", "false"),
        ("gemm.i8_coopmat_q8", "false"),
        ("gemm_f8cm.enabled", "false"),
    ]);
    let be = VulkanBackend::new_with(std::sync::Arc::new(wide_cfg)).expect("Vulkan device");
    for (dt, format) in DTYPES {
        let expected = format!("native_gemm_mmq_wide_{format}_128x64");
        check_linear_case(&be, dt, &format!("wide {format}"), 128, 512, 128, &expected);
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn i8cm_kq_bonsai_prefill_matches_cpu() {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm_i8cm_kq.enabled", "true"),
        ("gemm_i8cm_kq.l_fill_per_cu", "0"),
        ("gemm.i8_coopmat_q8", "false"),
        ("gemm_f8cm.enabled", "false"),
    ]);
    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !i8cm_kq_armed(&be) {
        infr_testkit::note_skip(
            &"NOT RUN i8cm_kq_bonsai_prefill_matches_cpu: the int8 coopmat GEMM is not armed; run \
              it on a device with int8 cooperative matrix",
        );
        return;
    }

    for (dt, format) in DTYPES {
        // m = 64 selects the medium tile (64 tokens x 64 rows).
        let before = be.i8cm_kq_counts();
        let medium = format!("native_gemm_i8cm_{format}_m");
        check_linear_case(
            &be,
            dt,
            &format!("i8cm m=64 {format}"),
            64,
            512,
            64,
            &medium,
        );
        let after = be.i8cm_kq_counts();
        assert!(
            after.medium_tile > before.medium_tile,
            "{format} m=64: expected a medium-tile dispatch: before={before:?} after={after:?}"
        );

        // m = 128 with n = 128 selects the large tile (128 tokens x 128 rows).
        let before = be.i8cm_kq_counts();
        let large = format!("native_gemm_i8cm_{format}_l");
        check_linear_case(
            &be,
            dt,
            &format!("i8cm m=128 {format}"),
            128,
            512,
            128,
            &large,
        );
        let after = be.i8cm_kq_counts();
        assert!(
            after.large_tile > before.large_tile,
            "{format} m=128: expected a large-tile dispatch: before={before:?} after={after:?}"
        );
    }
}

/// GPU-vs-CPU parity for the Bonsai `native_gemm_warp` coopmat prefill tiles (`Q1_0`, `PQ1_0`,
/// `TQ1_0`, `PTQ1_0`, and `Q2_0`/`PQ2_0` under `gemm.q2_warp=true`), covering both plain
/// `Op::Linear` and fused `Op::Linear + Op::Add` (`_res` residual epilogue).
#[test]
#[ignore = "requires a Vulkan GPU with f16 cooperative matrix"]
fn bonsai_warp_prefill_plain_and_fused_res_match_cpu() {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemm.quant_coopmat", "true"),
        ("gemm.q2_warp", "true"),
        ("gemm_i8cm_kq.enabled", "false"),
        ("gemm.i8_coopmat_q8", "false"),
        ("gemm_f8cm.enabled", "false"),
    ]);
    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !be.capabilities().f16_coopmat() {
        infr_testkit::note_skip(
            &"NOT RUN bonsai_warp_prefill_plain_and_fused_res_match_cpu: no 16x16x16 f16 coopmat",
        );
        return;
    }

    let formats = [
        (DType::Q2_0, "q2_0"),
        (DType::Pq2_0, "pq2_0"),
        (DType::Q1_0, "q1_0"),
        (DType::Pq1_0, "pq1_0"),
        (DType::Tq1_0, "tq1_0"),
        (DType::Ptq1_0, "ptq1_0"),
    ];
    for (dt, format) in formats {
        // Plain Op::Linear -> native_gemm_warp_<format>_n128_ag (or _sk_ag)
        let expected = format!("native_gemm_warp_{format}_");
        check_linear_case(&be, dt, &format!("warp {format}"), 128, 512, 256, &expected);

        // Fused Op::Linear + Op::Add -> native_gemm_warp_<format>_n128_ag_res
        let (m, k, n) = (128usize, 512usize, 256usize);
        let rows = infr_testkit::synth_weight(dt, n * k, 0x7a1cu32 ^ dt as u32);
        let padded = pad_to_u32_align(&rows);
        let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.23 + dt as u64 as f32 * 0.11).sin()) * 0.5)
            .collect();
        let res: Vec<f32> = (0..m * n)
            .map(|i| ((i as f32 * 0.17).cos()) * 0.25)
            .collect();

        let wb = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), &padded).unwrap();
        let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let rb = be.alloc(res.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(rb.as_ref(), bytemuck::cast_slice(&res)).unwrap();
        let yb = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();

        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, k], DType::F32));
        let ri = g.input(TensorDesc::new(vec![m, n], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![n * k], dt));
        let li = g.internal(TensorDesc::new(vec![m, n], DType::F32));
        let yi = g.output(TensorDesc::new(vec![m, n], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: li,
            m: m as u32,
            in_f: k as u32,
            out_f: n as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: ri,
            b: li,
            dst: yi,
            n: (m * n) as u32,
        });
        let plan = be.compile(&g).expect("compile fused");
        let mut binds = Bindings::new();
        binds.bind(xi, xb.as_ref());
        binds.bind(ri, rb.as_ref());
        binds.bind(wi, wb.as_ref());
        binds.bind(yi, yb.as_ref());
        be.execute(plan.as_ref(), &binds).expect("execute fused");
        let mut got = vec![0f32; m * n];
        be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();

        let expected_res = format!("native_gemm_warp_{format}_n128_ag_res");
        let names = be.built_kernel_names();
        assert!(
            names.iter().any(|s| s == &expected_res),
            "warp_res {format}: expected `{expected_res}` in built kernels: {names:?}"
        );

        let mut sum_sq_err = 0f64;
        let mut sum_sq_ref = 0f64;
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            for o in 0..n {
                let wr = &w_host[o * k..(o + 1) * k];
                let mut want = res[r * n + o] as f64;
                for j in 0..k {
                    want += xr[j] as f64 * wr[j] as f64;
                }
                let err = got[r * n + o] as f64 - want;
                sum_sq_err += err * err;
                sum_sq_ref += want * want;
            }
        }
        let rel_rms = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
        eprintln!("warp_res {format} (m={m} k={k} n={n}): rel_rms={rel_rms:.4e}");
        assert!(
            rel_rms < 2.0e-3,
            "warp_res {format}: rel_rms {rel_rms:e} exceeds f16-coopmat bound"
        );
    }
}
