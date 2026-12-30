#![cfg(not(target_os = "macos"))]
//! The four per-route int8 switches — `gemm.mmq`, `mmv_mrow.enabled`,
//! `moe.int8_experts` and `mmv_decode.enabled` — on a real device: a route's default pipeline is
//! exactly the one it builds with the parameter spelled out as `true`, and each switch off takes
//! that route's kernels away (the fallback the parameter's doc names).
//!
//! The comparison is over [`VulkanBackend::built_kernel_names`], the kernel-cache names the
//! recorder chose, on a fresh backend per arm: two arms that build the same list dispatched the
//! same pipelines. Every route needs the device's packed int8 dot; a device without it self-skips
//! with a printed reason.
//!
//! Run: `cargo test -p infr-vulkan --test int8_route_switches -- --ignored --nocapture`

use infr_core::DType;
use infr_core::backend::Backend;
use infr_core::graph::{Activation, Graph, MoeGating, Op};
use infr_core::tensor::TensorDesc;
use infr_vulkan::VulkanBackend;

/// A fresh backend on the environment's device, with the non-coopmat prefill tier forced (so the
/// dense `gemm.mmq` route exists on every device), and `settings` pinned above the table.
fn backend(settings: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    // `NcGemm::Mmq` is the non-coopmat tier's arm; a coopmat device would take its own tier.
    cfg.kernels.vulkan.coopmat = false;
    // The fp32 K-quant decode GEMVs (`gemv.kq_warp` / `gemv.kq_fma`) are dispatched ahead of every
    // int8 decode route and some rows turn them on; off, the one-row Q4_K Linear reaches the legacy
    // route this test's `mmv_decode` arm is about.
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    // `mmv_mw.decode_int8@q4_k=false` makes `mmv_mw` decline the same one-row Q4_K Linear, which
    // is the only way that legacy arm is reached.
    cfg.kernels
        .vulkan
        .tune
        .pin("mmv_mw.decode_int8@q4_k", "false");
    for (key, value) in settings {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

/// One `[rows, in_f] x [out_f, in_f]ᵀ` Q4_K `Op::Linear`, run once; the built kernels are what the
/// test reads.
fn run_linear(be: &VulkanBackend, rows: usize, in_f: usize, out_f: usize) {
    let x: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w = infr_testkit::synth_weight(DType::Q4K, out_f * in_f, 7);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
    let yi = g.output(TensorDesc::new(vec![rows, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: rows as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    infr_testkit::run_graph(
        be,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, w.clone())],
        yi,
        rows * out_f,
    );
}

/// One resident `Op::MoeFfn` of `rows` tokens, Q8_0 expert banks the batched expert GEMMs cover
/// (a whole column tile), run once.
fn run_moe(be: &VulkanBackend, rows: usize, ne: usize, nff: usize) {
    const N_EXPERT: usize = 8;
    const N_USED: usize = 2;
    let router: Vec<f32> = (0..N_EXPERT * ne)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let x: Vec<f32> = (0..rows * ne)
        .map(|i| ((i % 37) as f32 - 18.0) * 0.01)
        .collect();
    let gate = infr_testkit::synth_weight(DType::Q8_0, N_EXPERT * nff * ne, 11);
    let up = infr_testkit::synth_weight(DType::Q8_0, N_EXPERT * nff * ne, 12);
    let down = infr_testkit::synth_weight(DType::Q8_0, N_EXPERT * ne * nff, 13);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![N_EXPERT, ne], DType::F32));
    let gi = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], DType::Q8_0));
    let ui = g.weight(TensorDesc::new(vec![N_EXPERT, nff, ne], DType::Q8_0));
    let di = g.weight(TensorDesc::new(vec![N_EXPERT, ne, nff], DType::Q8_0));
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
    infr_testkit::run_graph(
        be,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (ri, infr_testkit::f32_bytes(&router)),
            (gi, gate),
            (ui, up),
            (di, down),
        ],
        yi,
        rows * ne,
    );
}

/// Run every route's graph on one backend (`settings` pinned) and return its built kernel names.
fn run_all_with(settings: &[(&str, &str)]) -> Vec<&'static str> {
    let Some(be) = backend(settings) else {
        return Vec::new();
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&format_args!(
            "{} reports no hardware-accelerated packed int8 dot",
            be.capabilities().name
        ));
        return Vec::new();
    }
    // The dense mmq tile (an m the non-coopmat tier covers, past the multi-row bands).
    run_linear(&be, 32, 1024, 1024);
    // The int8 multi-row GEMV (m in the 2..=8 band, past the 8M-element floor).
    run_linear(&be, 4, 4096, 4096);
    // The routed experts' batched int8 GEMMs (past `moe.small_m`, whole column tiles).
    run_moe(&be, 32, 64, 64);
    // The legacy m=1 decode GEMV (`mmv_mw` declined above, so its own gate is the only one left).
    run_linear(&be, 1, 16384, 4096);
    be.built_kernel_names()
}

fn is_expert_gemm(kernel: &str) -> bool {
    kernel.starts_with("native_gemm_mmq_") && kernel.contains("_xp")
}

/// The legacy `m=1` int8 decode GEMV's builds (`native_mmv_*.comp`), not the multi-row GEMV or the
/// Q2_0 1-warp twins, which other switches own.
fn is_legacy_mmv(kernel: &str) -> bool {
    kernel.starts_with("native_mmv_")
        && !kernel.starts_with("native_mmv_mrow")
        && !kernel.starts_with("native_mmv_q2_warp")
}

/// Every route's default pipeline is the one it builds with its switch spelled out (`true` for the
/// three default-on routes, `false` for `mmv_decode.enabled`), and toggling each switch turns its
/// route on/off leaving the documented fallback.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_route_switches_keep_their_default_pipeline_and_turn_their_route_off() {
    let default = run_all_with(&[]);
    if default.is_empty() {
        return; // no device, or no accelerated int8 dot (the reason is printed)
    }
    for (route, any) in [
        (
            "gemm.mmq",
            default
                .iter()
                .any(|n| n.starts_with("native_gemm_mmq") && !n.contains("_xp")),
        ),
        (
            "mmv_mrow.enabled",
            default.iter().any(|n| n.starts_with("native_mmv_mrow")),
        ),
        (
            "moe.int8_experts",
            default.iter().any(|n| is_expert_gemm(n)),
        ),
    ] {
        assert!(
            any,
            "{route}: its kernel did not run at the default (built: {default:?})"
        );
    }
    assert!(
        !default.iter().any(|n| is_legacy_mmv(n)),
        "mmv_decode.enabled defaults to false and must not build legacy mmv at default: {default:?}"
    );
    println!("default route kernels: {default:?}");

    let explicit = run_all_with(&[
        ("gemm.mmq", "true"),
        ("mmv_mrow.enabled", "true"),
        ("moe.int8_experts", "true"),
        ("mmv_decode.enabled", "false"),
    ]);
    assert_eq!(
        explicit, default,
        "switches at their defaults must not change the dispatched pipeline"
    );

    // `gemm.mmq` off: no dense dp4a tile, the scalar dequant GEMV instead.
    let Some(be) = backend(&[("gemm.mmq", "false")]) else {
        return;
    };
    run_linear(&be, 32, 1024, 1024);
    let off = be.built_kernel_names();
    assert!(
        !off.iter()
            .any(|n| n.starts_with("native_gemm_mmq") && !n.contains("_xp")),
        "gemm.mmq = false still built the dense mmq tile: {off:?}"
    );
    assert!(
        off.iter().any(|n| n.starts_with("native_q4k")),
        "gemm.mmq = false left no scalar dequant GEMV: {off:?}"
    );

    // `mmv_mrow.enabled` off: the f32 dequantising multi-row GEMV takes the band.
    let Some(be) = backend(&[("mmv_mrow.enabled", "false")]) else {
        return;
    };
    run_linear(&be, 4, 4096, 4096);
    let off = be.built_kernel_names();
    assert!(
        !off.iter().any(|n| n.starts_with("native_mmv_mrow")),
        "mmv_mrow.enabled = false still built the int8 multi-row GEMV: {off:?}"
    );
    assert!(
        off.iter().any(|n| n.starts_with("native_mrow")),
        "mmv_mrow.enabled = false left no f32 multi-row GEMV: {off:?}"
    );

    // `moe.int8_experts` off: the small-batch expert GEMVs take every row count.
    let Some(be) = backend(&[("moe.int8_experts", "false")]) else {
        return;
    };
    run_moe(&be, 32, 64, 64);
    let off = be.built_kernel_names();
    assert!(
        !off.iter().any(|n| is_expert_gemm(n)),
        "moe.int8_experts = false still built the batched expert GEMMs: {off:?}"
    );
    assert!(
        off.iter().any(|n| n.starts_with("native_idm")),
        "moe.int8_experts = false left no small-batch expert GEMV: {off:?}"
    );

    // `mmv_decode.enabled` on: the legacy int8 decode GEMV is built; off, the documented fallback
    // (the int8 multi-row GEMV's rows=1 dispatch or the scalar dequant GEMV) runs.
    let Some(be_on) = backend(&[("mmv_decode.enabled", "true")]) else {
        return;
    };
    run_linear(&be_on, 1, 16384, 4096);
    let on = be_on.built_kernel_names();
    assert!(
        on.iter().any(|n| is_legacy_mmv(n)),
        "mmv_decode.enabled = true did not build the legacy int8 decode GEMV: {on:?}"
    );
    let Some(be) = backend(&[("mmv_decode.enabled", "false")]) else {
        return;
    };
    run_linear(&be, 1, 16384, 4096);
    let off = be.built_kernel_names();
    assert!(
        !off.iter().any(|n| is_legacy_mmv(n)),
        "mmv_decode.enabled = false still built the legacy int8 decode GEMV: {off:?}"
    );
    assert!(
        off.iter()
            .any(|n| n.starts_with("native_mmv_mrow") || n.starts_with("native_q4k")),
        "mmv_decode.enabled = false did not keep the documented fallback \
         (the int8 multi-row GEMV's rows=1 dispatch or the scalar dequant GEMV): {off:?}"
    );
}
