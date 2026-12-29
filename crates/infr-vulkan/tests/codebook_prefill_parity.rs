//! Live Vulkan GPU parity tests for codebook (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
//! `IQ3_XXS`, `IQ3_S`) and `TQ2_0` prefill and int8 multi-row GEMV kernels:
//! - `IQ2_S` & `IQ3_S`: `native_gemm_warp` (wide `BN=256`, narrow `BN=128`, `A_GLOBAL`, `SPLIT_K`,
//!   and fused `_res`) and `native_gemm_mmq_wide` (`128x64` & `128x128`, single-code & two-code
//!   `_lo`).
//! - `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, and `TQ2_0`: dense `native_gemm_mmq`
//!   (plain & fused `_res`) through the non-coopmat prefill route.
//! - All 8 formats (`TQ2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`):
//!   `native_mmv_mrow` (`m = 1, 3, 6, 12`, narrow `_o4` and 2-output layouts, plain & `_res`).
//!
//! Run on a Vulkan GPU:
//! `cargo test -p infr-vulkan --test codebook_prefill_parity --locked -- --ignored --nocapture`

#![cfg(not(target_os = "macos"))]

use std::sync::Arc;

use infr_core::DType;
use infr_core::Graph;
use infr_core::Op;
use infr_core::TensorDesc;
use infr_core::backend::Backend;
use infr_core::backend::Bindings;
use infr_core::backend::BufferUsage;
use infr_core::config::Config;
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite GPU output: {g}");
        let d = f64::from(g) - w;
        num += d * d;
        den += w * w;
    }
    assert!(den > 0.0, "reference norm is zero");
    (num / den).sqrt()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn host_gemm(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            (0..k)
                .map(|j| f64::from(a[r * k + j]) * f64::from(w[c * k + j]))
                .sum()
        })
        .collect()
}

fn synth_acts(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.37 + seed as f32 * 0.13).sin()) * (0.75 + (i % 53) as f32 * 0.025))
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn iq2_s_and_iq3_s_warp_gemm_matches_host() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().f16_coopmat() {
        infr_testkit::note_skip(&"no 16x16x16 f16 coopmat on this device");
        return;
    }

    for (dt, tag) in [(DType::Iq2S, "iq2s"), (DType::Iq3S, "iq3s")] {
        for &(m, k, n) in &[(48usize, 256usize, 128usize), (64, 256, 256)] {
            let w_raw = infr_testkit::synth_weight(dt, n * k, 0x100 + dt as u32 + n as u32);
            let w_pad = pad_to_u32_align(&w_raw);
            let w_host = infr_gguf::dequant::dequant_block(dt, &w_raw).unwrap();
            let a_f32 = synth_acts(m * k, 0x200 + dt as u64);
            let a_f16: Vec<f32> = a_f32
                .iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect();
            let a_f16_bytes = infr_testkit::f16_bytes(&a_f32);
            let res = synth_acts(m * n, 0x250 + dt as u64);
            let want_f32 = host_gemm(&a_f32, &w_host, m, k, n);
            let want_f16 = host_gemm(&a_f16, &w_host, m, k, n);
            let want_f32_res: Vec<f64> = want_f32
                .iter()
                .zip(res.iter())
                .map(|(&w, &r)| w + f64::from(r))
                .collect();

            let (arena, addr) = be.alloc_arena_bda(w_pad.len()).unwrap();
            be.upload(arena.as_ref(), &w_pad).unwrap();
            let a_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(a_buf.as_ref(), &bytes_from_f32(&a_f32)).unwrap();
            let a16_buf = be
                .alloc(a_f16_bytes.len(), BufferUsage::Activations)
                .unwrap();
            be.upload(a16_buf.as_ref(), &a_f16_bytes).unwrap();
            let r_buf = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
            be.upload(r_buf.as_ref(), &bytes_from_f32(&res)).unwrap();
            let mpad = m.div_ceil(64) * 64;
            let c_buf = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();

            // 1. Staged f32-A warp GEMM (plain and fused residual).
            let rec = be.recorder().unwrap();
            rec.matmul_native_off(dt, a_buf.as_ref(), addr, 0, c_buf.as_ref(), m, k, n);
            rec.finish().unwrap();
            let mut out = vec![0u8; m * n * 4];
            be.download(c_buf.as_ref(), &mut out).unwrap();
            let err = rel_l2(&f32_from_bytes(&out), &want_f32);
            assert!(
                err < 2e-3,
                "warp {tag} ({m}x{k}x{n}): rel_l2={err:.3e} >= 2e-3"
            );

            let rec = be.recorder().unwrap();
            rec.matmul_native_off_res(
                dt,
                a_buf.as_ref(),
                addr,
                0,
                c_buf.as_ref(),
                r_buf.as_ref(),
                m,
                k,
                n,
            );
            rec.finish().unwrap();
            be.download(c_buf.as_ref(), &mut out).unwrap();
            let err_res = rel_l2(&f32_from_bytes(&out), &want_f32_res);
            assert!(
                err_res < 2e-3,
                "warp_res {tag} ({m}x{k}x{n}): rel_l2={err_res:.3e} >= 2e-3"
            );

            // 2. Pre-cast f16 A_GLOBAL warp GEMM (`_ag` / `_n128_ag`).
            let rec = be.recorder().unwrap();
            rec.matmul_native_f16a(dt, a16_buf.as_ref(), addr, 0, c_buf.as_ref(), m, k, n);
            rec.finish().unwrap();
            be.download(c_buf.as_ref(), &mut out).unwrap();
            let err_ag = rel_l2(&f32_from_bytes(&out), &want_f16);
            assert!(
                err_ag < 2e-3,
                "warp_ag {tag} ({m}x{k}x{n}): rel_l2={err_ag:.3e} >= 2e-3"
            );

            // 3. Split-K (`_sk` and `_sk_ag`).
            let splits = 2usize;
            let part_buf = be
                .alloc(splits * mpad * n * 4, BufferUsage::Activations)
                .unwrap();
            for (use_f16, abuf, want) in [
                (false, a_buf.as_ref(), &want_f32),
                (true, a16_buf.as_ref(), &want_f16),
            ] {
                let rec = be.recorder().unwrap();
                rec.matmul_native_splitk(
                    dt,
                    abuf,
                    addr,
                    0,
                    part_buf.as_ref(),
                    c_buf.as_ref(),
                    m,
                    k,
                    n,
                    splits,
                    use_f16,
                );
                rec.finish().unwrap();
                be.download(c_buf.as_ref(), &mut out).unwrap();
                let err_sk = rel_l2(&f32_from_bytes(&out), want);
                assert!(
                    err_sk < 2e-3,
                    "warp_sk {tag} f16a={use_f16} ({m}x{k}x{n}): rel_l2={err_sk:.3e} >= 2e-3"
                );
            }
        }

        let built = be.built_kernel_names();
        for stem in [
            format!("native_gemm_warp_{tag}_n128"),
            format!("native_gemm_warp_{tag}_n128_res"),
            format!("native_gemm_warp_{tag}_n128_ag"),
            format!("native_gemm_warp_{tag}_sk"),
            format!("native_gemm_warp_{tag}_sk_ag"),
        ] {
            assert!(
                built.iter().any(|k| k == &stem),
                "expected {stem} in built kernels: {built:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn iq2_s_and_iq3_s_mmq_wide_matches_host() {
    let (m, k, n, w_base) = (96usize, 256usize, 128usize, 256usize);
    for (dt, tag) in [(DType::Iq2S, "iq2_s"), (DType::Iq3S, "iq3_s")] {
        let prefix = infr_testkit::synth_weight(dt, w_base, 0x300 + dt as u32);
        let rows = infr_testkit::synth_weight(dt, n * k, 0x301 + dt as u32);
        let mut bank = Vec::with_capacity(prefix.len() + rows.len());
        bank.extend_from_slice(&prefix);
        bank.extend_from_slice(&rows);
        let padded = pad_to_u32_align(&bank);
        let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
        let a = synth_acts(m * k, 0x302 + dt as u64);
        let want = host_gemm(&a, &w_host, m, k, n);

        for (tile_str, tile_stem) in [("128x64", "128x64"), ("128x128", "128x128")] {
            for lo in [false, true] {
                let mut cfg = Config::default();
                cfg.kernels.vulkan.coopmat = false;
                cfg.kernels.vulkan.tune.pin("gemm.mmq_wide", tile_str);
                cfg.kernels.vulkan.tune.pin("gemm.mmq_wide_min_m", "1");
                cfg.kernels.vulkan.tune.pin(
                    &format!("gemm.mmq_lo@{tag}"),
                    if lo { "true" } else { "false" },
                );
                let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))
                else {
                    infr_testkit::note_skip(&"no Vulkan device");
                    return;
                };
                if !be.capabilities().i8_dot {
                    infr_testkit::note_skip(&"no int8 dp4a on this device");
                    return;
                }

                let mut g = Graph::new();
                let x_id = g.input(TensorDesc::new(vec![m, k], DType::F32));
                let w_id = g.weight(TensorDesc::new(vec![w_base + n * k], dt));
                let y_id = g.output(TensorDesc::new(vec![m, n], DType::F32));
                g.push(Op::Linear {
                    x: x_id,
                    weight: w_id,
                    dst: y_id,
                    m: m as u32,
                    in_f: k as u32,
                    out_f: n as u32,
                    w_off: w_base as u32,
                });
                let plan = be.compile(&g).unwrap();
                let x_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
                be.upload(x_buf.as_ref(), &bytes_from_f32(&a)).unwrap();
                let w_buf = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
                be.upload(w_buf.as_ref(), &padded).unwrap();
                let c_buf = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();
                let mut binds = Bindings::new();
                binds.bind(x_id, x_buf.as_ref());
                binds.bind(w_id, w_buf.as_ref());
                binds.bind(y_id, c_buf.as_ref());
                be.execute(plan.as_ref(), &binds).unwrap();

                let mut out = vec![0u8; m * n * 4];
                be.download(c_buf.as_ref(), &mut out).unwrap();
                let err = rel_l2(&f32_from_bytes(&out), &want);
                let limit = if lo { 1e-3 } else { 2e-2 };
                assert!(
                    err < limit,
                    "mmq_wide {tag} ({tile_str}, lo={lo}): rel_l2={err:.3e} >= {limit:.1e}"
                );

                let stem = if lo {
                    format!("native_gemm_mmq_wide_{tag}_{tile_stem}_lo")
                } else {
                    format!("native_gemm_mmq_wide_{tag}_{tile_stem}")
                };
                let built = be.built_kernel_names();
                assert!(
                    built.iter().any(|k| k == &stem),
                    "expected {stem} in built kernels: {built:?}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn codebook_and_tq2_0_dense_mmq_matches_host() {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels.vulkan.tune.pin("gemm.mmq_wide", "off");
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"no int8 dp4a on this device");
        return;
    }

    let (m, k, n) = (48usize, 256usize, 128usize);
    for (dt, stem) in [
        (DType::Iq1S, "native_gemm_mmq_iq1_s"),
        (DType::Iq1M, "native_gemm_mmq_iq1_m"),
        (DType::Iq2Xxs, "native_gemm_mmq_iq2_xxs"),
        (DType::Iq2Xs, "native_gemm_mmq_iq2_xs"),
        (DType::Iq3Xxs, "native_gemm_mmq_iq3_xxs"),
        (DType::Tq2_0, "native_gemm_mmq_tq2_0"),
    ] {
        let w_raw = infr_testkit::synth_weight(dt, n * k, 0x400 + dt as u32);
        let w_pad = pad_to_u32_align(&w_raw);
        let w_host = infr_gguf::dequant::dequant_block(dt, &w_raw).unwrap();
        let x = synth_acts(m * k, 0x450 + dt as u64);
        let res = synth_acts(m * n, 0x480 + dt as u64);
        let want_plain = host_gemm(&x, &w_host, m, k, n);
        let want_res: Vec<f64> = want_plain
            .iter()
            .zip(res.iter())
            .map(|(&w, &r)| w + f64::from(r))
            .collect();

        for (use_res, want) in [(false, &want_plain), (true, &want_res)] {
            let mut g = Graph::new();
            let x_id = g.input(TensorDesc::new(vec![m, k], DType::F32));
            let w_id = g.weight(TensorDesc::new(vec![n, k], dt));
            let (r_id, out_id) = if use_res {
                let r_id = g.input(TensorDesc::new(vec![m, n], DType::F32));
                let y_id = g.internal(TensorDesc::new(vec![m, n], DType::F32));
                let out_id = g.output(TensorDesc::new(vec![m, n], DType::F32));
                g.push(Op::Linear {
                    x: x_id,
                    weight: w_id,
                    dst: y_id,
                    m: m as u32,
                    in_f: k as u32,
                    out_f: n as u32,
                    w_off: 0,
                });
                g.push(Op::Add {
                    a: y_id,
                    b: r_id,
                    dst: out_id,
                    n: (m * n) as u32,
                });
                (Some(r_id), out_id)
            } else {
                let y_id = g.output(TensorDesc::new(vec![m, n], DType::F32));
                g.push(Op::Linear {
                    x: x_id,
                    weight: w_id,
                    dst: y_id,
                    m: m as u32,
                    in_f: k as u32,
                    out_f: n as u32,
                    w_off: 0,
                });
                (None, y_id)
            };

            let plan = be.compile(&g).unwrap();
            let x_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
            let w_buf = be.alloc(w_pad.len(), BufferUsage::Weights).unwrap();
            be.upload(w_buf.as_ref(), &w_pad).unwrap();
            let r_buf = be.alloc(m * n * 4, BufferUsage::Activations).unwrap();
            be.upload(r_buf.as_ref(), &bytes_from_f32(&res)).unwrap();
            let c_buf = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();
            let mut binds = Bindings::new();
            binds.bind(x_id, x_buf.as_ref());
            binds.bind(w_id, w_buf.as_ref());
            if let Some(r_id) = r_id {
                binds.bind(r_id, r_buf.as_ref());
            }
            binds.bind(out_id, c_buf.as_ref());
            be.execute(plan.as_ref(), &binds).unwrap();

            let mut out = vec![0u8; m * n * 4];
            be.download(c_buf.as_ref(), &mut out).unwrap();
            let err = rel_l2(&f32_from_bytes(&out), want);
            assert!(
                err < 2e-2,
                "mmq_dense {dt:?} res={use_res}: rel_l2={err:.3e} >= 2e-2"
            );
        }

        let built = be.built_kernel_names();
        for expected in [stem.to_string(), format!("{stem}_res")] {
            assert!(
                built.iter().any(|k| k == &expected),
                "expected {expected} in built kernels: {built:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn codebook_and_tq2_0_mmv_mrow_matches_host() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"no int8 dp4a on this device");
        return;
    }

    for (dt, tag) in [
        (DType::Tq2_0, "tq2_0"),
        (DType::Iq1S, "iq1s"),
        (DType::Iq1M, "iq1m"),
        (DType::Iq2Xxs, "iq2xxs"),
        (DType::Iq2Xs, "iq2xs"),
        (DType::Iq2S, "iq2s"),
        (DType::Iq3Xxs, "iq3xxs"),
        (DType::Iq3S, "iq3s"),
    ] {
        for &(in_f, out_f) in &[(256usize, 130usize), (2048usize, 66usize)] {
            let w_raw =
                infr_testkit::synth_weight(dt, out_f * in_f, 0x600 + dt as u32 + in_f as u32);
            let w_pad = pad_to_u32_align(&w_raw);
            let w_host = infr_gguf::dequant::dequant_block(dt, &w_raw).unwrap();
            let (arena, addr) = be.alloc_arena_bda(w_pad.len()).unwrap();
            be.upload(arena.as_ref(), &w_pad).unwrap();

            for &rows in &[1usize, 3, 6, 12] {
                let x = synth_acts(rows * in_f, 0x700 + rows as u64);
                let res = synth_acts(rows * out_f, 0x750 + rows as u64);
                let want_plain = host_gemm(&x, &w_host, rows, in_f, out_f);
                let want_res: Vec<f64> = want_plain
                    .iter()
                    .zip(res.iter())
                    .map(|(&w, &r)| w + f64::from(r))
                    .collect();

                let x_buf = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
                be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
                let r_buf = be.alloc(res.len() * 4, BufferUsage::Activations).unwrap();
                be.upload(r_buf.as_ref(), &bytes_from_f32(&res)).unwrap();
                let y_buf = be.alloc(rows * out_f * 4, BufferUsage::Readback).unwrap();
                let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
                let dact = be
                    .alloc(rows * (in_f / 32) * 2, BufferUsage::Activations)
                    .unwrap();
                let sact = be
                    .alloc(rows * (in_f / 32) * 2, BufferUsage::Activations)
                    .unwrap();

                for (use_res, want) in [(false, &want_plain), (true, &want_res)] {
                    let rec = be.recorder().unwrap();
                    rec.quant_q8(
                        x_buf.as_ref(),
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        rows,
                        in_f,
                    );
                    rec.linear_mmv_mrow_at(
                        dt,
                        addr,
                        0,
                        qa.as_ref(),
                        dact.as_ref(),
                        sact.as_ref(),
                        use_res.then_some(r_buf.as_ref()),
                        y_buf.as_ref(),
                        rows,
                        in_f,
                        out_f,
                    );
                    rec.finish().unwrap();
                    let mut out = vec![0u8; rows * out_f * 4];
                    be.download(y_buf.as_ref(), &mut out).unwrap();
                    let err = rel_l2(&f32_from_bytes(&out), want);
                    assert!(
                        err < 2e-2,
                        "native_mmv_mrow {tag} ({rows}x{in_f}x{out_f}, res={use_res}): rel_l2={err:.3e}"
                    );
                }
            }
        }

        let built = be.built_kernel_names();
        for stem in [
            format!("native_mmv_mrow_{tag}_o4_m4"),
            format!("native_mmv_mrow_{tag}_o4_m4_res"),
            format!("native_mmv_mrow_{tag}_o4"),
            format!("native_mmv_mrow_{tag}_o4_res"),
            format!("native_mmv_mrow_{tag}_m4"),
            format!("native_mmv_mrow_{tag}_m4_res"),
            format!("native_mmv_mrow_{tag}"),
            format!("native_mmv_mrow_{tag}_res"),
            format!("native_mmv_mrow_{tag}_m16"),
            format!("native_mmv_mrow_{tag}_m16_res"),
        ] {
            assert!(
                built.iter().any(|k| k == &stem),
                "expected {stem} in built kernels: {built:?}"
            );
        }
    }
}
