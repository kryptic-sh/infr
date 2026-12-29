//! Live Vulkan GPU parity tests for FP4 (`MXFP4`, `NVFP4`) dense/MoE kernels, `Q4_1` prefill
//! kernels (`native_gemm_warp`, `native_gemm_mmq_wide`), and `Op::EmbedGather` across all 11
//! newly covered formats (`Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`, `Iq1S`, `Iq1M`, `Iq2Xxs`, `Iq2Xs`,
//! `Iq2S`, `Iq3Xxs`, `Iq3S`).
//!
//! Run on a Vulkan GPU:
//! `cargo test -p infr-vulkan --test fp4_q41_embed_parity --locked -- --ignored --nocapture`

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

/// Synthetic weights with well-behaved finite scales for `Q4_1`, `MXFP4`, and `NVFP4`.
fn synth_quant(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    if matches!(dt, DType::Q4_1) {
        assert_eq!(n_elems % 32, 0);
        let mut rng = rngr::Lcg64::new(seed);
        let mut out = Vec::with_capacity(n_elems / 32 * 20);
        for _ in 0..n_elems / 32 {
            let b = (rng.next_u64() >> 33) as u8;
            let df = 0.004 + (b as f32) * 1e-5;
            out.extend_from_slice(&half::f16::from_f32(df).to_le_bytes());
            out.extend_from_slice(&half::f16::from_f32(-7.5 * df).to_le_bytes());
            for _ in 0..16 {
                out.push((rng.next_u64() >> 33) as u8);
            }
        }
        return out;
    }
    infr_testkit::synth_weight(dt, n_elems, seed as u32)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn fp4_and_q4_1_warp_gemm_matches_host() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().f16_coopmat() {
        infr_testkit::note_skip(&"no 16x16x16 f16 coopmat on this device");
        return;
    }

    for (dt, tag) in [
        (DType::Mxfp4, "mxfp4"),
        (DType::Nvfp4, "nvfp4"),
        (DType::Q4_1, "q4_1"),
    ] {
        // Test both BN=128 (narrow) and BN=256 (wide) plus A_GLOBAL and SPLIT_K.
        for &(m, k, n) in &[(48usize, 256usize, 128usize), (64, 256, 256)] {
            let w_raw = synth_quant(dt, n * k, 0x100 + dt as u64 + n as u64);
            let w_pad = pad_to_u32_align(&w_raw);
            let w_host = infr_gguf::dequant::dequant_block(dt, &w_raw).unwrap();
            let a_f32 = synth_acts(m * k, 0x200 + dt as u64);
            let a_f16: Vec<f32> = a_f32
                .iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect();
            let a_f16_bytes = infr_testkit::f16_bytes(&a_f32);
            let want_f32 = host_gemm(&a_f32, &w_host, m, k, n);
            let want_f16 = host_gemm(&a_f16, &w_host, m, k, n);

            let (arena, addr) = be.alloc_arena_bda(w_pad.len()).unwrap();
            be.upload(arena.as_ref(), &w_pad).unwrap();
            let a_buf = be.alloc(m * k * 4, BufferUsage::Activations).unwrap();
            be.upload(a_buf.as_ref(), &bytes_from_f32(&a_f32)).unwrap();
            let a16_buf = be
                .alloc(a_f16_bytes.len(), BufferUsage::Activations)
                .unwrap();
            be.upload(a16_buf.as_ref(), &a_f16_bytes).unwrap();
            let c_buf = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();

            // 1. Staged f32-A warp GEMM (n=128 -> _n128, n=256 -> wide or _n128).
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
            let mpad = m.div_ceil(64) * 64;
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
fn fp4_i8cm_kq_gemm_matches_host() {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "true");
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_coopmat() {
        infr_testkit::note_skip(&"int8 cooperative-matrix unavailable");
        return;
    }

    // Cover both _l (BK_STEP=2, odd 64-mult K=192) and _m (BK_STEP=4, K=256), plus odd 32-elem
    // w_off for MXFP4 (exercising 1-byte-aligned 17-byte block reads) and 64-elem w_off for NVFP4.
    let cases = [
        (
            DType::Mxfp4,
            "mxfp4_l_odd_off",
            100usize,
            192usize,
            128usize,
            32usize,
        ),
        (DType::Mxfp4, "mxfp4_m", 96, 256, 64, 96),
        (DType::Nvfp4, "nvfp4_l_off64", 100, 192, 128, 64),
        (DType::Nvfp4, "nvfp4_m", 96, 256, 64, 128),
    ];

    for (dt, label, m, k, n, w_off) in cases {
        let prefix = synth_quant(dt, w_off, 0x300 + dt as u64);
        let rows = synth_quant(dt, n * k, 0x400 + dt as u64);
        let mut bank = Vec::with_capacity(prefix.len() + rows.len());
        bank.extend_from_slice(&prefix);
        bank.extend_from_slice(&rows);
        let padded = pad_to_u32_align(&bank);
        let w_host = infr_gguf::dequant::dequant_block(dt, &rows).unwrap();
        let x = synth_acts(m * k, 0x500 + dt as u64);
        let res = synth_acts(m * n, 0x600 + dt as u64);
        let mut want = host_gemm(&x, &w_host, m, k, n);
        for (w, &r) in want.iter_mut().zip(res.iter()) {
            *w += f64::from(r);
        }

        let mut g = Graph::new();
        let x_id = g.input(TensorDesc::new(vec![m, k], DType::F32));
        let r_id = g.input(TensorDesc::new(vec![m, n], DType::F32));
        let w_id = g.weight(TensorDesc::new(vec![w_off + n * k], dt));
        let y_id = g.internal(TensorDesc::new(vec![m, n], DType::F32));
        let out_id = g.output(TensorDesc::new(vec![m, n], DType::F32));
        g.push(Op::Linear {
            x: x_id,
            weight: w_id,
            dst: y_id,
            m: m as u32,
            in_f: k as u32,
            out_f: n as u32,
            w_off: w_off as u32,
        });
        g.push(Op::Add {
            a: y_id,
            b: r_id,
            dst: out_id,
            n: (m * n) as u32,
        });

        let before = be.i8cm_kq_counts();
        let plan = be.compile(&g).unwrap();
        let x_buf = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
        let r_buf = be.alloc(res.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(r_buf.as_ref(), &bytes_from_f32(&res)).unwrap();
        let w_buf = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
        be.upload(w_buf.as_ref(), &padded).unwrap();
        let out_buf = be.alloc(m * n * 4, BufferUsage::Readback).unwrap();
        let mut binds = Bindings::new();
        binds.bind(x_id, x_buf.as_ref());
        binds.bind(r_id, r_buf.as_ref());
        binds.bind(w_id, w_buf.as_ref());
        binds.bind(out_id, out_buf.as_ref());
        be.execute(plan.as_ref(), &binds).unwrap();
        let after = be.i8cm_kq_counts();
        assert!(
            after.large_tile + after.medium_tile > before.large_tile + before.medium_tile,
            "{label}: expected i8cm_kq dispatch, counts before={before:?} after={after:?}"
        );

        let mut out = vec![0u8; m * n * 4];
        be.download(out_buf.as_ref(), &mut out).unwrap();
        let err = rel_l2(&f32_from_bytes(&out), &want);
        assert!(err < 2e-2, "i8cm_kq {label}: rel_l2={err:.3e} >= 2e-2");
    }

    let built = be.built_kernel_names();
    for prefix in [
        "native_gemm_i8cm_mxfp4_l",
        "native_gemm_i8cm_mxfp4_m",
        "native_gemm_i8cm_nvfp4_l",
        "native_gemm_i8cm_nvfp4_m",
    ] {
        assert!(
            built.iter().any(|k| k.starts_with(prefix)),
            "expected {prefix}* in built kernels: {built:?}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn q4_1_mmq_wide_matches_host() {
    let (m, k, n, w_base) = (96usize, 256usize, 128usize, 32usize);
    let prefix = synth_quant(DType::Q4_1, w_base, 0x700);
    let rows = synth_quant(DType::Q4_1, n * k, 0x701);
    let mut bank = Vec::with_capacity(prefix.len() + rows.len());
    bank.extend_from_slice(&prefix);
    bank.extend_from_slice(&rows);
    let padded = pad_to_u32_align(&bank);
    let w_host = infr_gguf::dequant::dequant_block(DType::Q4_1, &rows).unwrap();
    let a = synth_acts(m * k, 0x702);
    let want = host_gemm(&a, &w_host, m, k, n);

    for (tile_str, tile_stem) in [("128x64", "128x64"), ("128x128", "128x128")] {
        for lo in [false, true] {
            let mut cfg = Config::default();
            cfg.kernels.vulkan.coopmat = false;
            cfg.kernels.vulkan.tune.pin("gemm.mmq_wide", tile_str);
            cfg.kernels.vulkan.tune.pin("gemm.mmq_wide_min_m", "1");
            cfg.kernels
                .vulkan
                .tune
                .pin("gemm.mmq_lo@q4_1", if lo { "true" } else { "false" });
            let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
                infr_testkit::note_skip(&"no Vulkan device");
                return;
            };
            if !be.capabilities().i8_dot {
                infr_testkit::note_skip(&"no int8 dp4a on this device");
                return;
            }

            let mut g = Graph::new();
            let x_id = g.input(TensorDesc::new(vec![m, k], DType::F32));
            let w_id = g.weight(TensorDesc::new(vec![w_base + n * k], DType::Q4_1));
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
                "mmq_wide Q4_1 ({tile_str}, lo={lo}): rel_l2={err:.3e} >= {limit:.1e}"
            );

            let stem = if lo {
                format!("native_gemm_mmq_wide_q4_1_{tile_stem}_lo")
            } else {
                format!("native_gemm_mmq_wide_q4_1_{tile_stem}")
            };
            let built = be.built_kernel_names();
            assert!(
                built.iter().any(|k| k == &stem),
                "expected {stem} in built kernels: {built:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn fp4_mrow_and_mmv_mrow_match_host() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"no int8 dp4a on this device");
        return;
    }

    for (dt, tag) in [(DType::Mxfp4, "mxfp4"), (DType::Nvfp4, "nvfp4")] {
        // Test both narrow in_f (<2048 -> _o4) and wide in_f (>=2048 -> 2-output) across rows
        // 1..=12 (covering _m4, plain 8-row, _o4, _o4_m4, _m16, and _res).
        for &(in_f, out_f) in &[(256usize, 130usize), (2048usize, 66usize)] {
            let w_raw = synth_quant(dt, out_f * in_f, 0x800 + dt as u64 + in_f as u64);
            let w_pad = pad_to_u32_align(&w_raw);
            let w_host = infr_gguf::dequant::dequant_block(dt, &w_raw).unwrap();
            let (arena, addr) = be.alloc_arena_bda(w_pad.len()).unwrap();
            be.upload(arena.as_ref(), &w_pad).unwrap();

            for &rows in &[1usize, 3, 6, 12] {
                let x = synth_acts(rows * in_f, 0x900 + rows as u64);
                let res = synth_acts(rows * out_f, 0x950 + rows as u64);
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

                // f32 native_mrow (rows 2..=8)
                if (2..=8).contains(&rows) {
                    for (use_res, want) in [(false, &want_plain), (true, &want_res)] {
                        let rec = be.recorder().unwrap();
                        rec.linear_native_mrow_at(
                            dt,
                            addr,
                            0,
                            x_buf.as_ref(),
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
                            err < 1e-5,
                            "native_mrow {tag} ({rows}x{in_f}x{out_f}, res={use_res}): rel_l2={err:.3e}"
                        );
                    }
                }

                // int8 native_mmv_mrow (rows 1..=16)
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
            format!("native_mrow_{tag}"),
            format!("native_mrow_{tag}_res"),
            format!("native_mmv_mrow_{tag}_o4_m4"),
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

#[test]
#[ignore = "requires a Vulkan GPU"]
fn nvfp4_moe_idm_sg_and_mmv_idm_match_host() {
    let (n_experts, n_used, rows, in_f, out_f) = (6usize, 2usize, 3usize, 256usize, 1024usize);
    let stride = out_f * in_f;
    let expert_bytes = stride / 64 * 36;
    let w_raw = synth_quant(DType::Nvfp4, n_experts * stride, 0xA00);
    let w_pad = pad_to_u32_align(&w_raw);
    let w_host = infr_gguf::dequant::dequant_block(DType::Nvfp4, &w_raw).unwrap();
    let ids: [u32; 6] = [4, 1, 0, 5, 2, 3];
    let x = synth_acts(rows * in_f, 0xA01);

    let mut want = vec![0.0f64; rows * n_used * out_f];
    for r in 0..rows {
        for s in 0..n_used {
            let slot = r * n_used + s;
            let eid = ids[slot] as usize;
            let w_off = eid * stride;
            for o in 0..out_f {
                let mut acc = 0.0f64;
                for k in 0..in_f {
                    acc += f64::from(x[r * in_f + k]) * f64::from(w_host[w_off + o * in_f + k]);
                }
                want[slot * out_f + o] = acc;
            }
        }
    }

    // 1. Subgroup id-GEMV (`native_idm_nvfp4_sg{2,4,8}`).
    for nr in [2usize, 4, 8] {
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tune.pin("gemv_id_sg.min_out", "512");
        cfg.kernels.vulkan.tune.pin("gemv_id_sg.max_out", "4096");
        cfg.kernels
            .vulkan
            .tune
            .pin("gemv_id_sg.rows", &nr.to_string());
        let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg))) else {
            infr_testkit::note_skip(&"no Vulkan device");
            return;
        };
        let w_buf = be.alloc(w_pad.len(), BufferUsage::Weights).unwrap();
        be.upload(w_buf.as_ref(), &w_pad).unwrap();
        let x_buf = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let id_buf = be.alloc(id_bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(id_buf.as_ref(), &id_bytes).unwrap();
        let y_buf = be
            .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
            .unwrap();

        let rec = be.recorder().unwrap();
        rec.linear_native_id_multi(
            DType::Nvfp4,
            w_buf.as_ref(),
            id_buf.as_ref(),
            n_used,
            stride,
            x_buf.as_ref(),
            false,
            y_buf.as_ref(),
            in_f,
            out_f,
            rows,
        );
        rec.finish().unwrap();

        let mut out = vec![0u8; rows * n_used * out_f * 4];
        be.download(y_buf.as_ref(), &mut out).unwrap();
        let err = rel_l2(&f32_from_bytes(&out), &want);
        assert!(
            err < 1e-5,
            "native_idm_nvfp4_sg{nr}: rel_l2={err:.3e} >= 1e-5"
        );
        let built = be.built_kernel_names();
        let expected = format!("native_idm_nvfp4_sg{nr}");
        assert!(
            built.iter().any(|k| k.starts_with(&expected)),
            "expected {expected}* in built kernels: {built:?}"
        );
    }

    // 2. Int8 dp4a multi-row id-GEMV (`native_mmv_idm_nvfp4` resident and `_paged`).
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"no int8 dp4a on this device");
        return;
    }
    let w_buf = be.alloc(w_pad.len(), BufferUsage::Weights).unwrap();
    be.upload(w_buf.as_ref(), &w_pad).unwrap();
    let x_buf = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
    let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
    let dact = be
        .alloc(rows * (in_f / 32) * 2, BufferUsage::Activations)
        .unwrap();
    let sact = be
        .alloc(rows * (in_f / 32) * 2, BufferUsage::Activations)
        .unwrap();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let id_buf = be.alloc(id_bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(id_buf.as_ref(), &id_bytes).unwrap();
    let y_buf = be
        .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
        .unwrap();

    // Resident `native_mmv_idm_nvfp4`.
    let rec = be.recorder().unwrap();
    rec.quant_q8(
        x_buf.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        rows,
        in_f,
    );
    rec.linear_mmv_id_multi(
        DType::Nvfp4,
        w_buf.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        id_buf.as_ref(),
        n_used,
        stride,
        false,
        y_buf.as_ref(),
        in_f,
        out_f,
        rows,
    );
    rec.finish().unwrap();
    let mut out = vec![0u8; rows * n_used * out_f * 4];
    be.download(y_buf.as_ref(), &mut out).unwrap();
    let err_res = rel_l2(&f32_from_bytes(&out), &want);
    assert!(
        err_res < 2e-2,
        "native_mmv_idm_nvfp4: rel_l2={err_res:.3e} >= 2e-2"
    );

    // Paged `native_mmv_idm_nvfp4_paged` (permuted LUT mapping expert i -> slot (i+2)%n_experts).
    let slot_bytes = expert_bytes.next_multiple_of(256);
    let mut paged_arena = vec![0u8; n_experts * slot_bytes];
    let mut lut = vec![0u32; n_experts];
    for e in 0..n_experts {
        let slot = (e + 2) % n_experts;
        lut[e] = slot as u32;
        paged_arena[slot * slot_bytes..slot * slot_bytes + expert_bytes]
            .copy_from_slice(&w_raw[e * expert_bytes..(e + 1) * expert_bytes]);
    }
    let (p_arena, p_addr) = be.alloc_arena_bda(paged_arena.len()).unwrap();
    be.upload(p_arena.as_ref(), &paged_arena).unwrap();
    let lut_bytes: Vec<u8> = lut.iter().flat_map(|v| v.to_le_bytes()).collect();
    let lut_buf = be.alloc(lut_bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(lut_buf.as_ref(), &lut_bytes).unwrap();

    let rec = be.recorder().unwrap();
    rec.linear_mmv_id_multi_paged(
        DType::Nvfp4,
        p_addr,
        slot_bytes as u32,
        lut_buf.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        id_buf.as_ref(),
        n_used,
        0,
        false,
        y_buf.as_ref(),
        in_f,
        out_f,
        rows,
    );
    rec.finish().unwrap();
    let mut out_paged = vec![0u8; rows * n_used * out_f * 4];
    be.download(y_buf.as_ref(), &mut out_paged).unwrap();
    assert_eq!(
        out, out_paged,
        "native_mmv_idm_nvfp4_paged must be bitwise identical to resident"
    );

    let built = be.built_kernel_names();
    for stem in ["native_mmv_idm_nvfp4", "native_mmv_idm_nvfp4_paged"] {
        assert!(
            built.iter().any(|k| k.starts_with(stem)),
            "expected {stem}* in built kernels: {built:?}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_all_eleven_new_formats_match_host() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };

    const VOCAB: usize = 12;
    const NE: usize = 256;
    // Include repeated, first, last, and out-of-range (negative and >= VOCAB) IDs.
    const IDS: [i32; 7] = [5, 0, 11, 5, 3, -1, 12];

    let formats = [
        (DType::Mxfp4, "embed_gather_mxfp4"),
        (DType::Nvfp4, "embed_gather_nvfp4"),
        (DType::Tq1_0, "embed_gather_tq1_0"),
        (DType::Tq2_0, "embed_gather_tq2_0"),
        (DType::Iq1S, "embed_gather_iq1s"),
        (DType::Iq1M, "embed_gather_iq1m"),
        (DType::Iq2Xxs, "embed_gather_iq2xxs"),
        (DType::Iq2Xs, "embed_gather_iq2xs"),
        (DType::Iq2S, "embed_gather_iq2s"),
        (DType::Iq3Xxs, "embed_gather_iq3xxs"),
        (DType::Iq3S, "embed_gather_iq3s"),
    ];

    for (dt, stem) in formats {
        let table = infr_testkit::synth_weight(dt, VOCAB * NE, 0xB00 + dt as u32);
        let padded = pad_to_u32_align(&table);
        let host_all = infr_gguf::dequant::dequant_block(dt, &table).unwrap();

        for scale in [1.0f32, 255.0f32.sqrt()] {
            let mut g = Graph::new();
            let ids_id = g.input(TensorDesc::new(vec![IDS.len()], DType::I32));
            let w_id = g.weight(TensorDesc::new(vec![VOCAB, NE], dt));
            let dst_id = g.output(TensorDesc::new(vec![IDS.len(), NE], DType::F32));
            g.push(Op::EmbedGather {
                ids: ids_id,
                table: w_id,
                dst: dst_id,
                rows: IDS.len() as u32,
                ne: NE as u32,
                scale,
            });

            let plan = be.compile(&g).unwrap();
            let id_bytes: Vec<u8> = IDS.iter().flat_map(|i| i.to_le_bytes()).collect();
            let id_buf = be.alloc(id_bytes.len(), BufferUsage::Activations).unwrap();
            be.upload(id_buf.as_ref(), &id_bytes).unwrap();
            let w_buf = be.alloc(padded.len(), BufferUsage::Weights).unwrap();
            be.upload(w_buf.as_ref(), &padded).unwrap();
            let out_buf = be.alloc(IDS.len() * NE * 4, BufferUsage::Readback).unwrap();
            let mut binds = Bindings::new();
            binds.bind(ids_id, id_buf.as_ref());
            binds.bind(w_id, w_buf.as_ref());
            binds.bind(dst_id, out_buf.as_ref());
            be.execute(plan.as_ref(), &binds).unwrap();

            let mut out = vec![0u8; IDS.len() * NE * 4];
            be.download(out_buf.as_ref(), &mut out).unwrap();
            let got = f32_from_bytes(&out);
            let mut max_abs = 0.0f32;
            for (r, &tok) in IDS.iter().enumerate() {
                for j in 0..NE {
                    let gval = got[r * NE + j];
                    let wval = if tok >= 0 && (tok as usize) < VOCAB {
                        host_all[tok as usize * NE + j] * scale
                    } else {
                        0.0
                    };
                    let diff = (gval - wval).abs();
                    if diff > max_abs {
                        max_abs = diff;
                    }
                    assert!(
                        diff <= 1e-5 * wval.abs().max(1.0),
                        "embed_gather {dt:?} scale={scale} row={r} tok={tok} j={j}: got={gval} want={wval}"
                    );
                }
            }
            assert!(
                got[..5 * NE].iter().any(|&v| v != 0.0),
                "embed_gather {dt:?}: all gathered rows are zero"
            );
            assert!(
                got[5 * NE..].iter().all(|&v| v == 0.0),
                "embed_gather {dt:?}: out-of-range ids must gather zeros"
            );
            eprintln!("embed_gather {dt:?} (scale={scale:.3}): max_abs={max_abs:.2e}");
        }

        let built = be.built_kernel_names();
        assert!(
            built.contains(&stem),
            "expected {stem} in built kernels: {built:?}"
        );
    }
}
