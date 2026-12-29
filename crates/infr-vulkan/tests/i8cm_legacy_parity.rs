#![cfg(not(target_os = "macos"))]
//! GPU↔host parity for the legacy 32-element (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`), IQ4
//! (`IQ4_NL`, `IQ4_XS`), and low-bit K-quant (`Q3_K`, `Q2_K`) int8 cooperative-matrix prefill
//! GEMMs (`native_gemm_i8cm_kq.comp`, both `_l` and `_m` tile geometries).
//!
//! Drives `Op::Linear` through `Backend::compile` + `Backend::execute` on a `VulkanBackend`
//! whose int8 cooperative-matrix tier is armed (`VulkanBackend::i8cm_kq_ready`), verifying:
//! - Both `_m` (64×64, `BK_STEP=4`) and `_l` (128×128, `BK_STEP=2`) tiles are dispatched
//!   (checked via `VulkanBackend::i8cm_kq_counts()` and `built_kernel_names()`).
//! - Odd 64-multiples of `K` (192 = 3×64, 320 = 5×64) and odd 32-multiples of `w_off` (32, 96 —
//!   placing 34-byte `Q8_0` and 18-byte `Q4_0` blocks on 2-mod-4 byte boundaries) route to `_l`
//!   and match the CPU reference.
//! - Partial `M` tiles (not multiples of 64 or 128) match the CPU reference and are
//!   bitwise-deterministic across repeated executions.
//!
//! Run:
//! `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --test i8cm_legacy_parity -- --ignored --nocapture`

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::{DType, Graph, Op, TensorDesc};
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

struct Rng(rngr::Lcg64);
impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }
}

/// Synthetic valid `Q8_0` / `Q4_0` / `Q4_1` / `Q5_0` / `Q5_1` / `IQ4_NL` / `IQ4_XS` / `Q3_K` /
/// `Q2_K` bank with small f16 scales (and realistic negative additive `m` for `Q4_1` / `Q5_1` /
/// `dmin` for `Q2_K`).
fn synth_legacy(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    assert_eq!(n_elems % epb, 0);
    let mut rng = Rng(rngr::Lcg64::new(seed));
    let mut out = Vec::with_capacity(n_elems / epb * bpb);
    for _ in 0..n_elems / epb {
        let df = 0.004 + (rng.byte() as f32) * 1e-5;
        let d = half::f16::from_f32(df).to_le_bytes();
        match dt {
            DType::Q8_0 => {
                out.extend_from_slice(&d);
                out.extend((0..32).map(|_| rng.byte()));
            }
            DType::Q4_0 | DType::Iq4Nl => {
                out.extend_from_slice(&d);
                out.extend((0..16).map(|_| rng.byte()));
            }
            DType::Q4_1 => {
                let m = half::f16::from_f32(-7.5 * df).to_le_bytes();
                out.extend_from_slice(&d);
                out.extend_from_slice(&m);
                out.extend((0..16).map(|_| rng.byte()));
            }
            DType::Q5_0 => {
                out.extend_from_slice(&d);
                out.extend((0..20).map(|_| rng.byte()));
            }
            DType::Q5_1 => {
                let m = half::f16::from_f32(-15.5 * df).to_le_bytes();
                out.extend_from_slice(&d);
                out.extend_from_slice(&m);
                out.extend((0..20).map(|_| rng.byte()));
            }
            DType::Iq4Xs => {
                out.extend_from_slice(&d);
                out.extend((0..134).map(|_| rng.byte()));
            }
            DType::Q3K => {
                out.extend((0..108).map(|_| rng.byte()));
                out.extend_from_slice(&d);
            }
            DType::Q2K => {
                let dmin = half::f16::from_f32(0.002 + (rng.byte() as f32) * 1e-5).to_le_bytes();
                out.extend((0..80).map(|_| rng.byte()));
                out.extend_from_slice(&d);
                out.extend_from_slice(&dmin);
            }
            other => panic!("unexpected dtype {other:?}"),
        }
    }
    out
}

#[derive(Clone, Copy)]
enum ExpectTile {
    L,
    M,
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per input the case varies"
)]
fn run_case(
    be: &VulkanBackend,
    dt: DType,
    label: &str,
    m: usize,
    k: usize,
    n: usize,
    w_off: usize,
    expect: ExpectTile,
    seed: u64,
) {
    assert_eq!(k % 32, 0);
    assert_eq!(w_off % 32, 0);

    let prefix = synth_legacy(dt, w_off, seed ^ 0xbad0 ^ dt as u64);
    let rows = synth_legacy(dt, n * k, seed ^ 0x5eed ^ dt as u64);
    let mut bank = Vec::with_capacity(prefix.len() + rows.len());
    bank.extend_from_slice(&prefix);
    bank.extend_from_slice(&rows);
    let padded = pad_to_u32_align(&bank);

    let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
    let x: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32 * 0.37 + seed as f32 * 0.13).sin()) * (1.0 + (i % 97) as f32 * 0.04))
        .collect();

    let wb = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &padded).unwrap();
    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let yb = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();

    let total_elems = w_off + n * k;
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, k], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![total_elems], dt));
    let yi = g.output(TensorDesc::new(vec![m, n], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: k as u32,
        out_f: n as u32,
        w_off: w_off as u32,
    });
    let plan = be.compile(&g).expect("compile");
    let mut binds = Bindings::new();
    binds.bind(xi, xb.as_ref());
    binds.bind(wi, wb.as_ref());
    binds.bind(yi, yb.as_ref());

    let before = be.i8cm_kq_counts();
    be.execute(plan.as_ref(), &binds).expect("execute 1");
    let after = be.i8cm_kq_counts();

    let mut got1 = vec![0f32; m * n];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got1))
        .unwrap();

    // Second execution must be bitwise-identical.
    be.execute(plan.as_ref(), &binds).expect("execute 2");
    let mut got2 = vec![0f32; m * n];
    be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got2))
        .unwrap();
    let ndiff = got1
        .iter()
        .zip(&got2)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        ndiff, 0,
        "{dt:?} {label}: non-deterministic in {ndiff} elements"
    );

    match expect {
        ExpectTile::L => {
            assert!(
                after.large_tile > before.large_tile,
                "{dt:?} {label}: expected large tile dispatch, counts before={before:?} after={after:?}"
            );
        }
        ExpectTile::M => {
            assert!(
                after.medium_tile > before.medium_tile,
                "{dt:?} {label}: expected medium tile dispatch, counts before={before:?} after={after:?}"
            );
        }
    }

    // CPU reference: f64 dot of f32 activations and host-dequantized weights.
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
            assert!(
                g.is_finite(),
                "{dt:?} {label}: non-finite output at ({r}, {o})"
            );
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
        "i8cm_legacy {dt:?} {label} (m={m} k={k} n={n} w_off={w_off}): rel_rms={rel_rms:.4e} worst_err/mag={worst_rel_mag:.4e}"
    );
    assert!(
        rel_rms < 1.5e-2,
        "{dt:?} {label}: rel_rms {rel_rms:e} exceeds int8 bound"
    );
    assert!(
        worst_rel_mag < 2.0e-2,
        "{dt:?} {label}: worst_err/mag {worst_rel_mag:e} exceeds int8 bound"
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
#[ignore = "requires a Vulkan GPU with int8 cooperative matrix"]
fn i8cm_legacy_tiles_and_odd_k_match_cpu() {
    // The Q8_0 int8 coopmat GEMM and the fp8 one sit earlier in the dispatch chain and take the
    // Q8_0 shapes when on, so both are pinned off.
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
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
            &"NOT RUN i8cm_legacy_tiles_and_odd_k_match_cpu: the int8 coopmat GEMM is not armed; \
              run it with INFR_TUNE=gemm_i8cm_kq.enabled=true on a device with int8 cooperative \
              matrix",
        );
        return;
    }

    let report = be.tuning_report();
    let cu = report.device.compute_units as usize;
    let l_fill: usize = report
        .params
        .iter()
        .find(|p| p.key == "gemm_i8cm_kq.l_fill_per_cu")
        .and_then(|p| p.value.parse().ok())
        .unwrap_or(2);
    let m_large = 512usize;
    let tiles_t = m_large.div_ceil(128);
    let n_large = (l_fill.saturating_mul(cu).div_ceil(tiles_t).max(2)) * 128;

    for (dt, stem) in [
        (DType::Q8_0, "native_gemm_i8cm_q8_0"),
        (DType::Q4_0, "native_gemm_i8cm_q4_0"),
        (DType::Q4_1, "native_gemm_i8cm_q4_1"),
        (DType::Q5_0, "native_gemm_i8cm_q5_0"),
        (DType::Q5_1, "native_gemm_i8cm_q5_1"),
        (DType::Iq4Nl, "native_gemm_i8cm_iq4_nl"),
    ] {
        // 1. Medium tile (`_m`, 64×64, BK_STEP=4): partial M (97), K=256, N=128.
        run_case(&be, dt, "m_partial", 97, 256, 128, 0, ExpectTile::M, 1);

        // 2. Medium tile (`_m`): exact M=64, K=384, N=64, odd 32-multiple w_off=32
        //    (puts 34-byte Q8_0 and 18-byte Q4_0 on 2-mod-4 byte boundaries).
        run_case(&be, dt, "m_w_off32", 64, 384, 64, 32, ExpectTile::M, 2);

        // 3. Large tile (`_l`, 128×128, BK_STEP=2): CU-scaled N.
        run_case(
            &be,
            dt,
            "l_filled",
            m_large,
            256,
            n_large,
            0,
            ExpectTile::L,
            3,
        );

        // 4. Odd 64-multiple K (192 = 3×64) + odd 32-multiple w_off (32), partial M (135):
        //    off M's BK_STEP=4 so adapter falls back to `_l`.
        run_case(&be, dt, "l_odd_k192", 135, 192, 128, 32, ExpectTile::L, 4);

        // 5. Odd 64-multiple K (320 = 5×64) + odd 32-multiple w_off (96).
        run_case(&be, dt, "l_odd_k320", 200, 320, 256, 96, ExpectTile::L, 5);

        let names = be.built_kernel_names();
        let l_prefix = format!("{stem}_l");
        let m_prefix = format!("{stem}_m");
        assert!(
            names.iter().any(|s| s.starts_with(&l_prefix)),
            "expected {l_prefix} in built kernels: {names:?}"
        );
        assert!(
            names.iter().any(|s| s.starts_with(&m_prefix)),
            "expected {m_prefix} in built kernels: {names:?}"
        );
    }

    // 256-element superblock formats (`IQ4_XS`, `Q3_K`, `Q2_K`): `_m` with partial M + non-zero
    // w_off=256 (putting 110-byte Q3_K superblocks on 2-mod-4 byte boundaries), and `_l` with
    // CU-scaled N.
    for (dt, stem) in [
        (DType::Iq4Xs, "native_gemm_i8cm_iq4_xs"),
        (DType::Q3K, "native_gemm_i8cm_q3k"),
        (DType::Q2K, "native_gemm_i8cm_q2k"),
    ] {
        run_case(&be, dt, "m_partial", 97, 256, 128, 0, ExpectTile::M, 1);
        run_case(&be, dt, "m_w_off256", 64, 512, 64, 256, ExpectTile::M, 2);
        run_case(
            &be,
            dt,
            "l_filled",
            m_large,
            256,
            n_large,
            256,
            ExpectTile::L,
            3,
        );
        let names = be.built_kernel_names();
        let l_prefix = format!("{stem}_l");
        let m_prefix = format!("{stem}_m");
        assert!(
            names.iter().any(|s| s.starts_with(&l_prefix)),
            "expected {l_prefix} in built kernels: {names:?}"
        );
        assert!(
            names.iter().any(|s| s.starts_with(&m_prefix)),
            "expected {m_prefix} in built kernels: {names:?}"
        );
    }
}
