//! Live Vulkan GPU parity tests for:
//! - Cooperative-matrix (`int8` WMMA) `EXPERT_GRID` batched MoE GEMMs (`Q4_K`, `Q6_K` gated
//!   behind `moe.coopmat_experts`, `MXFP4` gated behind `moe.coopmat_mxfp4`, `Q5_0`/`Q8_0` gated
//!   behind `moe.coopmat_q5_0_q8_0`), covering the
//!   `BM=64` (`_xp`), `BM=32` (`_xp32`) and 16-token (`_xp16`, `moe_mmq.bm16_max_avg_rows`) row
//!   tiles and `k % 128 == 64` shapes.
//! - `BN=64` (`-DNARROW_N64`) warp GEMM for `out_f % 128 != 0 && out_f % 64 == 0` dense `Q8_0`
//!   projections (`native_gemm_warp_q8_0_n64_ag*`, fused `_res`, and `gemm.act_scale=row`
//!   `_srow`), including the `2880`-wide `gpt-oss-20b` `o_proj` width.
//! - Bonsai (`Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`) + `TQ2_0` batched `moe_mmq`
//!   (`_xp` / `_xp32`), small-m `native_mmv_idm`, and dense `native_gemm_mmq_tq2_0`.
//!
//! Run on a Vulkan GPU:
//! `cargo test -p infr-vulkan --test moe_coopmat_bonsai_parity --locked -- --ignored --nocapture`

#![cfg(not(target_os = "macos"))]

use std::sync::Arc;

use infr_core::DType;
use infr_core::Graph;
use infr_core::Op;
use infr_core::TensorDesc;
use infr_core::backend::Backend;
use infr_core::backend::Bindings;
use infr_core::backend::BufferUsage;
use infr_core::graph::Activation;
use infr_core::graph::MoeGating;
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

const N_EXPERT: usize = 4;
const N_USED: usize = 2;
const SMALL_M: usize = 8;
const ROUTING_MARGIN: f64 = 1e-2;

fn hashed(i: usize, salt: u64) -> f32 {
    let h = infr_testkit::gguf::splitmix64((i as u64) ^ (salt << 40));
    (h >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

fn dot(w: &[f32], x: &[f32]) -> f64 {
    w.iter()
        .zip(x)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

fn silu(z: f64) -> f64 {
    z / (1.0 + (-z).exp())
}

fn bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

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

fn run_moe_graph(
    be: &VulkanBackend,
    dt: DType,
    ne: usize,
    nff: usize,
    rows: usize,
) -> (Vec<f32>, Vec<f64>) {
    let router: Vec<f32> = (0..N_EXPERT * ne).map(|i| hashed(i, 1)).collect();
    let gq = infr_testkit::synth_weight(dt, N_EXPERT * nff * ne, 200 + dt as u32);
    let uq = infr_testkit::synth_weight(dt, N_EXPERT * nff * ne, 300 + dt as u32);
    let dq = infr_testkit::synth_weight(dt, N_EXPERT * ne * nff, 400 + dt as u32);
    let gd = infr_gguf::dequant::dequant_block(dt, &gq).unwrap();
    let ud = infr_gguf::dequant::dequant_block(dt, &uq).unwrap();
    let dd = infr_gguf::dequant::dequant_block(dt, &dq).unwrap();

    let logits_of = |xr: &[f32]| -> Vec<f64> {
        (0..N_EXPERT)
            .map(|e| dot(&router[e * ne..][..ne], xr))
            .collect()
    };
    let ranked = |logits: &[f64]| -> Vec<usize> {
        let mut order: Vec<usize> = (0..N_EXPERT).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        order
    };

    let mut x = Vec::with_capacity(rows * ne);
    for t in 0..rows {
        let row = (0u64..)
            .map(|draw| -> Vec<f32> {
                (0..ne)
                    .map(|i| hashed(t * ne + i, 5 + (draw << 8)))
                    .collect()
            })
            .find(|row| {
                let logits = logits_of(row);
                let order = ranked(&logits);
                logits[order[N_USED - 1]] - logits[order[N_USED]] > ROUTING_MARGIN
            })
            .expect("a row without a near-tie");
        x.extend(row);
    }

    let mut want = vec![0f64; rows * ne];
    for t in 0..rows {
        let xr = &x[t * ne..][..ne];
        let logits = logits_of(xr);
        let order = ranked(&logits);
        let max = logits[order[0]];
        let probs: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
        let chosen = &order[..N_USED];
        let wsum: f64 = chosen.iter().map(|&e| probs[e]).sum();
        for &e in chosen {
            let act: Vec<f32> = (0..nff)
                .map(|j| {
                    let gv = dot(&gd[(e * nff + j) * ne..][..ne], xr);
                    let uv = dot(&ud[(e * nff + j) * ne..][..ne], xr);
                    (silu(gv) * uv) as f32
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] += probs[e] / wsum * dot(&dd[(e * ne + i) * nff..][..nff], &act);
            }
        }
    }

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![N_EXPERT, ne], DType::F32));
    let gi = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], dt));
    let ui = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], dt));
    let di = g.weight(TensorDesc::new(vec![N_EXPERT, ne, nff], dt));
    let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gi,
        up_exps: ui,
        down_exps: di,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: yi,
        ne: ne as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });

    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), &bytes_from_f32(&x)).unwrap();
    let rb = be.alloc(router.len() * 4, BufferUsage::Weights).unwrap();
    be.upload(rb.as_ref(), &bytes_from_f32(&router)).unwrap();
    let gpad = pad_to_u32_align(&gq);
    let upad = pad_to_u32_align(&uq);
    let dpad = pad_to_u32_align(&dq);
    let gb = be.alloc(gpad.len(), BufferUsage::Weights).unwrap();
    let ub = be.alloc(upad.len(), BufferUsage::Weights).unwrap();
    let db = be.alloc(dpad.len(), BufferUsage::Weights).unwrap();
    be.upload(gb.as_ref(), &gpad).unwrap();
    be.upload(ub.as_ref(), &upad).unwrap();
    be.upload(db.as_ref(), &dpad).unwrap();
    let yb = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();

    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gi, gb.as_ref());
    bind.bind(ui, ub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(yi, yb.as_ref());

    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();
    let mut raw = vec![0u8; rows * ne * 4];
    be.download(yb.as_ref(), &mut raw).unwrap();
    (f32_from_bytes(&raw), want)
}

/// One cooperative-matrix `EXPERT_GRID` case: builds a backend with the device's coopmat gates
/// pinned for `dt`, `moe.small_m` at `SMALL_M`, `moe_mmq.bm16_max_avg_rows` from the expected build,
/// then `pins` (a later pin wins), runs the graph, and checks that `expected_prefix` dispatched —
/// with no `_xp32` build when `pins` disables the BM=32 tile — against the CPU reference.
fn run_coopmat_expert_case(
    dt: DType,
    tag: &str,
    ne: usize,
    nff: usize,
    rows: usize,
    expected_prefix: &str,
    pins: &[(&str, &str)],
) {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("moe.small_m", &SMALL_M.to_string());
    for (key, on) in [
        ("moe.coopmat_experts", matches!(dt, DType::Q4K | DType::Q6K)),
        ("moe.coopmat_mxfp4", dt == DType::Mxfp4),
        (
            "moe.coopmat_q5_0_q8_0",
            matches!(dt, DType::Q5_0 | DType::Q8_0),
        ),
    ] {
        cfg.kernels
            .vulkan
            .tune
            .pin(key, if on { "true" } else { "false" });
    }
    cfg.kernels.vulkan.tune.pin(
        "moe_mmq.bm16_max_avg_rows",
        if expected_prefix.ends_with("_xp16") {
            "16"
        } else {
            "0"
        },
    );
    for &(key, value) in pins {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return;
    };
    if !be.capabilities().i8_coopmat() {
        infr_testkit::note_skip(&"no int8 coopmat on this device");
        return;
    }
    // The kernel cache key names the build for the device's accumulator layout: RDNA4 takes
    // the `-DI8CM_GFX12` twin (`kernels/gemm.rs`'s `i8cm_spv!`), whose name carries `_gfx12`.
    let expected = if be.int8_coopmat_gfx12() {
        format!("{expected_prefix}_gfx12")
    } else {
        expected_prefix.to_string()
    };
    let (got, want) = run_moe_graph(&be, dt, ne, nff, rows);
    let built = be.built_kernel_names();
    assert!(
        built.contains(&expected.as_str()),
        "{tag} rows={rows}: expected {expected} to dispatch, built={built:?}"
    );
    // A case that disables the BM=32 tile must land on the BM=64 build at any shape, including a
    // mean rows per active expert that floors to 0.
    if pins.contains(&("moe_mmq.bm32_max_avg_rows", "0")) {
        assert!(
            !built.iter().any(|n| n.contains("_xp32")),
            "{tag} rows={rows}: `moe_mmq.bm32_max_avg_rows=0` disables BM=32, built={built:?}"
        );
    }
    let err = rel_l2(&got, &want);
    eprintln!("coopmat EXPERT_GRID {tag} {ne}x{nff} rows={rows}: rel_l2={err:.6e}");
    assert!(
        err < 2.5e-2,
        "{tag} rows={rows}: rel_l2={err:.6e} exceeded 2.5e-2"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn coopmat_expert_grid_matches_cpu_for_the_supported_formats() {
    let cases: &[(DType, &str, usize, usize, usize, &str)] = &[
        // avg_rows = 64*2/4 = 32 > 24 -> BM=64 (_xp)
        (DType::Q4K, "q4k", 256, 256, 64, "native_gemm_i8cm_q4k_xp"),
        // avg_rows = 16*2/4 = 8 <= 24 -> BM=32 (_xp32), with the 16-row tile pinned off
        (DType::Q4K, "q4k", 256, 256, 16, "native_gemm_i8cm_q4k_xp32"),
        // avg_rows = 32*2/4 = 16 -> the 16-token tile (_xp16) when `moe_mmq.bm16_max_avg_rows`
        // admits it (pinned 16 below)
        (DType::Q4K, "q4k", 256, 256, 32, "native_gemm_i8cm_q4k_xp16"),
        (DType::Q6K, "q6k", 256, 256, 64, "native_gemm_i8cm_q6k_xp"),
        (DType::Q6K, "q6k", 256, 256, 16, "native_gemm_i8cm_q6k_xp32"),
        (DType::Q6K, "q6k", 256, 256, 32, "native_gemm_i8cm_q6k_xp16"),
        // MXFP4 with k % 128 == 64 (matching gpt-oss-20b 2880 alignment)
        (
            DType::Mxfp4,
            "mxfp4",
            192,
            192,
            64,
            "native_gemm_i8cm_mxfp4_xp",
        ),
        (
            DType::Mxfp4,
            "mxfp4",
            192,
            192,
            16,
            "native_gemm_i8cm_mxfp4_xp32",
        ),
        // Q5_0 / Q8_0 at a square shape, then at DiffusionGemma's down geometry
        // (`ne = 2816`, `nff = 704`: down reads k = 704 and writes n = 2816).
        (
            DType::Q5_0,
            "q5_0",
            256,
            256,
            64,
            "native_gemm_i8cm_q5_0_xp",
        ),
        (
            DType::Q5_0,
            "q5_0",
            256,
            256,
            16,
            "native_gemm_i8cm_q5_0_xp32",
        ),
        (
            DType::Q8_0,
            "q8_0",
            256,
            256,
            64,
            "native_gemm_i8cm_q8_0_xp",
        ),
        (
            DType::Q8_0,
            "q8_0",
            256,
            256,
            16,
            "native_gemm_i8cm_q8_0_xp32",
        ),
        (
            DType::Q5_0,
            "q5_0",
            2816,
            704,
            64,
            "native_gemm_i8cm_q5_0_xp",
        ),
        (
            DType::Q5_0,
            "q5_0",
            2816,
            704,
            16,
            "native_gemm_i8cm_q5_0_xp32",
        ),
        (
            DType::Q8_0,
            "q8_0",
            2816,
            704,
            64,
            "native_gemm_i8cm_q8_0_xp",
        ),
        (
            DType::Q8_0,
            "q8_0",
            2816,
            704,
            16,
            "native_gemm_i8cm_q8_0_xp32",
        ),
    ];

    for &(dt, tag, ne, nff, rows, expected_prefix) in cases {
        run_coopmat_expert_case(dt, tag, ne, nff, rows, expected_prefix, &[]);
    }

    // `moe_mmq.bm32_max_avg_rows = 0` disables the BM=32 tile at every mean rows per active
    // expert, including one decode row over the four experts with top-2 routing
    // (`1 * N_USED / N_EXPERT == 0`), so the call site (`matmul_i8cm_kq_experts`) must stay on the
    // BM=64 (`_xp`) build. `rows = 1` is under the small-m fast path's threshold
    // (`moe.small_m`), so that threshold is pinned off to reach the batched expert GEMM at all.
    run_coopmat_expert_case(
        DType::Q4K,
        "q4k",
        256,
        256,
        1,
        "native_gemm_i8cm_q4k_xp",
        &[("moe.small_m", "0"), ("moe_mmq.bm32_max_avg_rows", "0")],
    );

    // Verify the split directly: each format's gate alone keeps every other format on its
    // `native_gemm_mmq_*_xp*` build.
    for &(dt, tag, ne, nff, kq_on, mxfp4_on, q58_on, want_mmq, forbid_i8cm) in &[
        (
            DType::Mxfp4,
            "mxfp4",
            192usize,
            192usize,
            true,
            false,
            false,
            "native_gemm_mmq_mxfp4_xp",
            "native_gemm_i8cm_mxfp4_xp",
        ),
        (
            DType::Q4K,
            "q4k",
            256usize,
            256usize,
            false,
            true,
            false,
            "native_gemm_mmq_q4k_xp",
            "native_gemm_i8cm_q4k_xp",
        ),
        (
            DType::Q4K,
            "q4k",
            256usize,
            256usize,
            false,
            false,
            true,
            "native_gemm_mmq_q4k_xp",
            "native_gemm_i8cm_q4k_xp",
        ),
        (
            DType::Q5_0,
            "q5_0",
            256usize,
            256usize,
            true,
            false,
            false,
            "native_gemm_mmq_q5_0_xp",
            "native_gemm_i8cm_q5_0_xp",
        ),
        (
            DType::Q8_0,
            "q8_0",
            256usize,
            256usize,
            true,
            false,
            false,
            "native_gemm_mmq_q8_0_xp",
            "native_gemm_i8cm_q8_0_xp",
        ),
    ] {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels
            .vulkan
            .tune
            .pin("moe.small_m", &SMALL_M.to_string());
        for (key, on) in [
            ("moe.coopmat_experts", kq_on),
            ("moe.coopmat_mxfp4", mxfp4_on),
            ("moe.coopmat_q5_0_q8_0", q58_on),
        ] {
            cfg.kernels
                .vulkan
                .tune
                .pin(key, if on { "true" } else { "false" });
        }
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        if !be.capabilities().i8_dot || !be.capabilities().i8_coopmat() {
            infr_testkit::note_skip(&"requires i8_dot and i8_coopmat on this device");
            return;
        }
        let (got, want) = run_moe_graph(&be, dt, ne, nff, 64);
        let built = be.built_kernel_names();
        assert!(
            built.iter().any(|k| k.starts_with(want_mmq)),
            "{tag} split check: expected {want_mmq}*, built={built:?}"
        );
        assert!(
            !built.iter().any(|k| k.starts_with(forbid_i8cm)),
            "{tag} split check: {forbid_i8cm}* must not dispatch when gated off, built={built:?}"
        );
        let err = rel_l2(&got, &want);
        assert!(
            err < 2.5e-2,
            "{tag} split check: rel_l2={err:.6e} exceeded 2.5e-2"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn q8_0_n64_warp_gemm_matches_cpu_for_non_128_multiple_out_f() {
    for &(m, in_f, out_f, fuse_res, row_scale, expected_sub) in &[
        (
            64usize,
            256usize,
            192usize,
            false,
            false,
            "native_gemm_warp_q8_0_n64_ag",
        ),
        (
            20,
            256,
            192,
            false,
            false,
            "native_gemm_warp_q8_0_n64_ag_bm32",
        ),
        (
            64,
            256,
            192,
            true,
            false,
            "native_gemm_warp_q8_0_n64_ag_res",
        ),
        (
            64,
            256,
            192,
            false,
            true,
            "native_gemm_warp_q8_0_n64_ag_srow",
        ),
        // gpt-oss-20b o_proj output width (2880 = 45 * 64, not a multiple of 128)
        (64, 256, 2880, false, false, "native_gemm_warp_q8_0_n64_ag"),
    ] {
        let mut cfg = infr_testkit::env_config();
        // Force f16 warp path even on AMD proprietary where gemm_i8cm_kq is default-on.
        cfg.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "false");
        if row_scale {
            cfg.kernels.vulkan.tune.pin("gemm.act_scale", "row");
        }
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        if !be.capabilities().f16_coopmat() {
            infr_testkit::note_skip(&"no f16 coopmat on this device");
            return;
        }

        let wq = infr_testkit::synth_weight(DType::Q8_0, out_f * in_f, 700 + out_f as u32);
        let wd = infr_gguf::dequant::dequant_block(DType::Q8_0, &wq).unwrap();
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| {
                let v = hashed(i, 11);
                if row_scale && i / in_f == 0 {
                    v * 100_000.0
                } else {
                    v
                }
            })
            .collect();
        let res_data: Vec<f32> = (0..m * out_f).map(|i| hashed(i, 13)).collect();

        let mut want = vec![0f64; m * out_f];
        for r in 0..m {
            for c in 0..out_f {
                let mut v = dot(&wd[c * in_f..][..in_f], &x[r * in_f..][..in_f]);
                if fuse_res {
                    v += f64::from(res_data[r * out_f + c]);
                }
                want[r * out_f + c] = v;
            }
        }

        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        let ri = if fuse_res {
            let tmp = g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
            let r_in = g.input(TensorDesc::new(vec![m, out_f], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: tmp,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            g.push(Op::Add {
                a: tmp,
                b: r_in,
                dst: yi,
                n: (m * out_f) as u32,
            });
            Some(r_in)
        } else {
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: yi,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            None
        };

        let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), &bytes_from_f32(&x)).unwrap();
        let wpad = pad_to_u32_align(&wq);
        let wb = be.alloc(wpad.len(), BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), &wpad).unwrap();
        let rb = ri.map(|_| {
            let b = be
                .alloc(res_data.len() * 4, BufferUsage::Activations)
                .unwrap();
            be.upload(b.as_ref(), &bytes_from_f32(&res_data)).unwrap();
            b
        });
        let yb = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(wi, wb.as_ref());
        if let (Some(r_id), Some(r_buf)) = (ri, rb.as_ref()) {
            bind.bind(r_id, r_buf.as_ref());
        }
        bind.bind(yi, yb.as_ref());

        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut raw = vec![0u8; m * out_f * 4];
        be.download(yb.as_ref(), &mut raw).unwrap();
        let got = f32_from_bytes(&raw);

        let built = be.built_kernel_names();
        assert!(
            built.iter().any(|k| k.contains(expected_sub)),
            "m={m} out_f={out_f} res={fuse_res} srow={row_scale}: expected {expected_sub}, built={built:?}"
        );
        assert!(
            !built
                .iter()
                .any(|k| *k == "native_gemm_q8_0" || *k == "native_gemm_q8_0_streamed"),
            "m={m} out_f={out_f}: fell back to 64x64 native_gemm_q8_0: built={built:?}"
        );
        let err = rel_l2(&got, &want);
        eprintln!(
            "Q8_0 BN=64 warp m={m} {in_f}x{out_f} res={fuse_res} srow={row_scale}: rel_l2={err:.6e}"
        );
        assert!(err < 5e-3, "rel_l2={err:.6e} exceeded 5e-3");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn bonsai_and_tq2_0_batched_moe_mmq_matches_cpu() {
    let cases: &[(DType, &str)] = &[
        (DType::Q2_0, "q2_0"),
        (DType::Pq2_0, "pq2_0"),
        (DType::Q1_0, "q1_0"),
        (DType::Pq1_0, "pq1_0"),
        (DType::Tq1_0, "tq1_0"),
        (DType::Ptq1_0, "ptq1_0"),
        (DType::Tq2_0, "tq2_0"),
    ];
    for &(dt, tag) in cases {
        for &(rows, tile_suffix) in &[(64usize, "_xp"), (16usize, "_xp32")] {
            let mut cfg = infr_testkit::env_config();
            cfg.kernels
                .vulkan
                .tune
                .pin("moe.small_m", &SMALL_M.to_string());
            let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
            else {
                return;
            };
            if !be.capabilities().i8_dot {
                infr_testkit::note_skip(&"no hardware i8_dot on this device");
                return;
            }
            let (got, want) = run_moe_graph(&be, dt, 256, 256, rows);
            let built = be.built_kernel_names();
            let expected = format!("native_gemm_mmq_{tag}{tile_suffix}");
            assert!(
                built.iter().any(|k| k == &expected),
                "{tag} rows={rows}: expected {expected} to dispatch, built={built:?}"
            );
            let err = rel_l2(&got, &want);
            eprintln!("batched moe_mmq {expected}: rel_l2={err:.6e}");
            assert!(err < 3.0e-2, "{expected}: rel_l2={err:.6e} exceeded 3.0e-2");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn bonsai_and_tq2_0_small_m_mmv_idm_matches_cpu() {
    let cases: &[(DType, &str)] = &[
        (DType::Q2_0, "q2_0"),
        (DType::Pq2_0, "pq2_0"),
        (DType::Q1_0, "q1_0"),
        (DType::Pq1_0, "pq1_0"),
        (DType::Tq1_0, "tq1_0"),
        (DType::Ptq1_0, "ptq1_0"),
        (DType::Tq2_0, "tq2_0"),
    ];
    for &(dt, tag) in cases {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels
            .vulkan
            .tune
            .pin("moe.small_m", &SMALL_M.to_string());
        cfg.kernels.vulkan.tune.pin("moe.int8_experts", "true");
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        if !be.capabilities().i8_dot {
            infr_testkit::note_skip(&"no hardware i8_dot on this device");
            return;
        }
        let (got, want) = run_moe_graph(&be, dt, 256, 256, 4);
        let built = be.built_kernel_names();
        let expected_prefix = format!("native_mmv_idm_{tag}");
        assert!(
            built.iter().any(|k| k.starts_with(&expected_prefix)),
            "{tag}: expected {expected_prefix}* to dispatch, built={built:?}"
        );
        let err = rel_l2(&got, &want);
        eprintln!("small-m {expected_prefix}: rel_l2={err:.6e}");
        assert!(
            err < 3.0e-2,
            "{expected_prefix}: rel_l2={err:.6e} exceeded 3.0e-2"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn tq2_0_dense_mmq_matches_cpu() {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.coopmat = false;
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg))) else {
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"no hardware i8_dot on this device");
        return;
    }

    let (m, in_f, out_f) = (32usize, 256usize, 128usize);
    let wq = infr_testkit::synth_weight(DType::Tq2_0, out_f * in_f, 901);
    let wd = infr_gguf::dequant::dequant_block(DType::Tq2_0, &wq).unwrap();
    let x: Vec<f32> = (0..m * in_f).map(|i| hashed(i, 19)).collect();
    let mut want = vec![0f64; m * out_f];
    for r in 0..m {
        for c in 0..out_f {
            want[r * out_f + c] = dot(&wd[c * in_f..][..in_f], &x[r * in_f..][..in_f]);
        }
    }

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Tq2_0));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });

    let xb = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(xb.as_ref(), &bytes_from_f32(&x)).unwrap();
    let wpad = pad_to_u32_align(&wq);
    let wb = be.alloc(wpad.len(), BufferUsage::Weights).unwrap();
    be.upload(wb.as_ref(), &wpad).unwrap();
    let yb = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();

    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(yi, yb.as_ref());

    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();
    let mut raw = vec![0u8; m * out_f * 4];
    be.download(yb.as_ref(), &mut raw).unwrap();
    let got = f32_from_bytes(&raw);

    let built = be.built_kernel_names();
    assert!(
        built.contains(&"native_gemm_mmq_tq2_0"),
        "expected native_gemm_mmq_tq2_0 to dispatch, built={built:?}"
    );
    let err = rel_l2(&got, &want);
    eprintln!("dense native_gemm_mmq_tq2_0: rel_l2={err:.6e}");
    assert!(err < 2.5e-2, "rel_l2={err:.6e} exceeded 2.5e-2");
}
