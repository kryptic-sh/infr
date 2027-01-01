//! The fp32 K-quant tile and the cooperative-matrix switches, run through the adapter.

use super::act_arena::cpu_q8_env;
use super::quant_blocks::{deq_q4k, q4k};
use super::*;

/// A backend on the `INFR_DEV` device without its coopmat tier and with the tuning parameter
/// `gemm.kq_fma` on, after `f` edits the rest of its Vulkan config; `None` without a GPU.
fn kq_fma_backend(f: impl FnOnce(&mut infr_core::config::VulkanCfg)) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels
        .vulkan
        .tune
        .entries
        .push(infr_core::config::TuneEntry {
            key: "gemm.kq_fma".into(),
            value: "true".into(),
            level: infr_core::config::TuneLevel::Cli,
        });
    f(&mut cfg.kernels.vulkan);
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

/// One `[m, in_f] x [out_f, in_f]ᵀ` Q4_K `Op::Linear` graph: its input, weight and output ids.
fn q4k_linear_graph(m: usize, in_f: usize, out_f: usize) -> (Graph, TensorId, TensorId, TensorId) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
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
    (g, xi, wi, yi)
}

/// The input, the Q4_K weight bytes and the host reference of a `q4k_linear_graph` shape.
pub(super) fn q4k_linear_case(
    m: usize,
    in_f: usize,
    out_f: usize,
) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let wq = q4k(&w);
    let want = infr_testkit::ref_linear(&x, &deq_q4k(&wq), m, in_f, out_f);
    (x, wq, want)
}

/// The largest absolute difference of `got` from `want`, as a fraction of `want`'s RMS.
pub(super) fn worst_of_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    let worst = got.iter().zip(want).fold(0f64, |a, (g, w)| {
        infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
    });
    worst / rms
}

/// End to end on a device without coopmat, with `gemm.kq_fma` on: a prefill `Linear` whose
/// fp32 K-quant grid is wider than the group count the route plans against (played smaller
/// through `TEST_PLAN_MAX_X`) still runs and matches the host, on the kernels the tier chose
/// before that GEMM existed; at the grid's own width it takes the fp32 K-quant GEMM.
///
/// Only the plan sees the played count. The int8 arm quantizes its activations first, on a grid
/// far wider than the fp32 one here, and a dispatch is held to the device's limit, so no played
/// device limit could turn the fp32 GEMM away and still run what replaces it. That the plan's
/// count is otherwise the device's limit is checked without a dispatch.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_grid_past_the_limit_takes_the_other_arms() {
    let (m, in_f, out_f) = (130usize, 256usize, 512usize);
    let backend = || kq_fma_backend(|_| {});
    let Some(probe) = backend() else {
        return; // no GPU — self-skip
    };
    let cu = probe.caps().compute_units.max(1) as usize;
    let shared = probe.caps().max_shared_memory_bytes;
    let real_x = probe.kernel_limits().workgroup_count[0];
    let fill = KqFmaFill::of(probe.tuning(), infr_core::DType::Q4K);
    let narrow = crate::caps::KernelLimits {
        workgroup_count: [7, u32::MAX, u32::MAX],
        ..probe.shared.kernel_limits
    };
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(narrow)));
    let planned = crate::adapter::linear_route::NcTier::of(&probe).max_x;
    crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
    assert_eq!(planned, 7, "the plan reads the device's limit");
    drop(probe);
    let Some((bn, splits)) = kq_fma_plan(m, in_f, out_f, cu, shared, real_x, fill) else {
        infr_testkit::note_skip(&"this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    let gx = crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, u32::MAX).unwrap();
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    for (limit, kq) in [(gx, true), (gx - 1, false)] {
        let Some(be_) = backend() else { return };
        crate::TEST_PLAN_MAX_X.with(|l| l.set(Some(limit)));
        let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
        let got = infr_testkit::run_graph(
            &be_,
            &g,
            &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq.clone())],
            yi,
            m * out_f,
        );
        crate::TEST_PLAN_MAX_X.with(|l| l.set(None));
        let built = be_.built_kernel_names();
        assert_eq!(
            built.iter().any(|k| k.starts_with("native_gemm_kq_fma")),
            kq,
            "limit {limit} against a grid of {gx}: built {built:?}"
        );
        // The f32 tile is held tighter than the int8 arm it replaces.
        let bound = if kq { KQ_FMA_BOUND } else { 2e-2 };
        let off = worst_of_rms(&got, &want);
        assert!(
            off < bound,
            "limit {limit}: {off:.2e} of the output RMS off the host"
        );
    }
}

/// A backend on the `INFR_DEV` device with `gemm.float_coopmat`, `gemm.quant_coopmat` and
/// `gemm.coopmat_fresh_acc` set as given; `None` without a GPU, or on a device without f16
/// coopmat (where the switches have nothing to turn off).
fn coopmat_switch_backend(
    float_on: bool,
    quant_on: bool,
    fresh_acc: bool,
) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin(
        "gemm.float_coopmat",
        if float_on { "true" } else { "false" },
    );
    tune.pin(
        "gemm.quant_coopmat",
        if quant_on { "true" } else { "false" },
    );
    tune.pin(
        "gemm.coopmat_fresh_acc",
        if fresh_acc { "true" } else { "false" },
    );
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().f16_coopmat() {
        infr_testkit::note_skip(&"this device has no f16 cooperative matrix");
        return None;
    }
    Some(be_)
}

/// `n` elements of Q6_K blocks with arbitrary but finite contents (small scales, a small
/// `d`): enough for a test that reads which kernels a Linear builds, not what it computes.
fn synthetic_q6k(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n / 256 * 210);
    for blk in 0..n / 256 {
        out.extend((0..192).map(|i| ((i * 37 + blk * 11) % 256) as u8));
        out.extend((0..16).map(|i| (i % 5) as u8 + 1));
        out.extend_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
    }
    out
}

/// The kernels a fresh backend with the switches set as given builds for one prefill
/// `Op::Linear` of `dt` weights; `None` where no coopmat device is available.
fn coopmat_switch_kernels(
    float_on: bool,
    quant_on: bool,
    fresh_acc: bool,
    dt: DType,
) -> Option<Vec<&'static str>> {
    let (m, in_f, out_f) = (64usize, 256usize, 256usize);
    let be_ = coopmat_switch_backend(float_on, quant_on, fresh_acc)?;
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let wb: Vec<u8> = match dt {
        DType::F16 => w
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Bf16 => w
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Q6K => synthetic_q6k(out_f * in_f),
        _ => q4k(&w),
    };
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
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
    infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
        yi,
        m * out_f,
    );
    Some(be_.built_kernel_names())
}

/// The coopmat prefill GEMM kernels a dense Linear can build.
fn is_coopmat_gemm(k: &&str) -> bool {
    k.starts_with("native_gemm_f16") || k.starts_with("native_gemm_warp")
}

/// The dp4a int8 prefill GEMM kernels of the non-coopmat tier (the mmq family and the
/// `gemm.dp4a_kq` tile).
fn is_dp4a_gemm(k: &&str) -> bool {
    k.starts_with("native_gemm_mmq") || k.starts_with("native_gemm_dp4a_kq")
}

/// `gemm.float_coopmat` reaches the dispatch: by default an F16 and a BF16 prefill Linear
/// build a cooperative-matrix GEMM (`native_gemm_f16*`, `native_gemm_warp_*`); with it off they
/// build the non-coopmat fma GEMM (`native_gemm_fma_f16` / `native_gemm_fma_bf16`) and no coopmat
/// one; a Q4_K Linear builds the same kernels either way. Reads which kernels were built,
/// not the output values.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn float_coopmat_switch_flips_the_float_gemm() {
    for (dt, fma) in [
        (DType::F16, "native_gemm_fma_f16"),
        (DType::Bf16, "native_gemm_fma_bf16"),
    ] {
        let Some(on) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let off = coopmat_switch_kernels(false, true, false, dt).expect("same device");
        assert!(
            on.iter().any(is_coopmat_gemm),
            "{dt:?} default built {on:?}"
        );
        assert!(!on.contains(&fma), "{dt:?} default built {on:?}");
        assert!(off.contains(&fma), "{dt:?} switch off built {off:?}");
        assert!(
            !off.iter().any(is_coopmat_gemm),
            "{dt:?} switch off built {off:?}"
        );
    }
    // Which Q4_K kernel this shape takes depends on the device, so only that the switch moves
    // none of them is asserted.
    let q_on = coopmat_switch_kernels(true, true, false, DType::Q4K).expect("same device");
    let q_off = coopmat_switch_kernels(false, true, false, DType::Q4K).expect("same device");
    assert_eq!(q_on, q_off, "a K-quant Linear must not follow the switch");
}

/// `gemm.quant_coopmat` reaches the dispatch: by default a Q4_K and a Q6_K prefill Linear build
/// a cooperative-matrix GEMM (`native_gemm_warp_*`); with it off they build a dp4a int8 GEMM
/// (`native_gemm_mmq*` / `native_gemm_dp4a_kq*`) and no coopmat one, and an F16 Linear builds
/// the same kernels either way. Reads which kernels were built, not the output values.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn quant_coopmat_switch_flips_the_quant_gemm() {
    for dt in [DType::Q4K, DType::Q6K] {
        let Some(on) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let off = coopmat_switch_kernels(true, false, false, dt).expect("same device");
        assert!(
            on.iter().any(is_coopmat_gemm),
            "{dt:?} default built {on:?}"
        );
        assert!(!on.iter().any(is_dp4a_gemm), "{dt:?} default built {on:?}");
        assert!(
            off.iter().any(is_dp4a_gemm),
            "{dt:?} switch off built {off:?}"
        );
        assert!(
            !off.iter().any(is_coopmat_gemm),
            "{dt:?} switch off built {off:?}"
        );
    }
    let f_on = coopmat_switch_kernels(true, true, false, DType::F16).expect("same device");
    let f_off = coopmat_switch_kernels(true, false, false, DType::F16).expect("same device");
    assert_eq!(f_on, f_off, "a float Linear must not follow the switch");
}

/// A backend with f16 coopmat, `gemm_warp.q5_0_ag` pinned to `on`, the int8 coopmat K-quant
/// route pinned off (it would otherwise take the shape first on a device whose row enables it),
/// the split-K window pinned (both `split_k.fixed_grid` 128 and `split_k.scale_by_cu` off, so
/// the 88-workgroup shape splits whatever the device's rows say) and
/// `split_k.min_k_per_split` pinned to `min_k_per_split`; `None` without such a GPU.
fn q5_0_ag_backend(on: bool, min_k_per_split: &str) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("gemm_warp.q5_0_ag", if on { "true" } else { "false" });
    tune.pin("gemm_i8cm_kq.enabled", "false");
    tune.pin("split_k.fixed_grid", "128");
    tune.pin("split_k.scale_by_cu", "false");
    tune.pin("split_k.min_k", "1024");
    tune.pin("split_k.max_splits", "8");
    tune.pin("split_k.min_k_per_split", min_k_per_split);
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().f16_coopmat() {
        infr_testkit::note_skip(&"this device has no f16 cooperative matrix");
        return None;
    }
    Some(be_)
}

/// Pseudo-random Q5_0 weight bytes for an `[out_f, in_f]` weight (5-bit values in `0..0x40`, so
/// the block scales stay finite): enough for a test that reads which kernels a Linear builds.
fn q5_0_weight_bytes(in_f: usize, out_f: usize) -> Vec<u8> {
    let (elems, bytes) = infr_gguf::block_layout(DType::Q5_0);
    (0..out_f * in_f / elems * bytes)
        .map(|i| ((i.wrapping_mul(2654435761) >> 7) % 0x40) as u8)
        .collect()
}

/// Deterministic `[m, in_f]` f32 activations for the Q5_0 route graphs.
fn q5_0_activations(m: usize, in_f: usize) -> Vec<f32> {
    (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect()
}

/// The kernels a `[m, in_f] -> [m, out_f]` Q5_0 `Op::Linear` with no fused epilogue builds on
/// `be_`.
fn q5_0_linear_kernels(
    be_: &VulkanBackend,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Vec<&'static str> {
    let wb = q5_0_weight_bytes(in_f, out_f);
    let x = q5_0_activations(m, in_f);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q5_0));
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
    infr_testkit::run_graph(
        be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
        yi,
        m * out_f,
    );
    be_.built_kernel_names()
}

/// The kernels a `[256, 2112] -> [256, 2816]` Q5_0 `Linear` followed by its `Add` builds (the
/// DiffusionGemma dense FFN-down shape: its narrow grid 88 < 128).
fn q5_0_fused_add_kernels(be_: &VulkanBackend) -> Vec<&'static str> {
    let (m, in_f, out_f) = (256usize, 2112usize, 2816usize);
    let wb = q5_0_weight_bytes(in_f, out_f);
    let x = q5_0_activations(m, in_f);
    let b: Vec<f32> = vec![0.0; m * out_f];
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let bi = g.input(TensorDesc::new(vec![m, out_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q5_0));
    let hi = g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let ri = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: hi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: hi,
        b: bi,
        dst: ri,
        n: (m * out_f) as u32,
    });
    infr_testkit::run_graph(
        be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (bi, infr_testkit::f32_bytes(&b)),
            (wi, wb),
        ],
        ri,
        m * out_f,
    );
    be_.built_kernel_names()
}

/// `gemm_warp.q5_0_ag` gates the fused Q5_0 `Linear+Add`'s split-K fallback: with it off the
/// fused path keeps the staged residual warp tile (`native_gemm_warp_q5_0_n128_res`) and runs no
/// split-K; with it on the fused path declines (the residual epilogue has no split-K arm), so the
/// GEMM runs the split-K A_GLOBAL tile (`native_gemm_warp_q5_0_sk_ag`) plus a separate add.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn q5_0_ag_switch_gates_the_fused_split_k_fallback() {
    let Some(off) = q5_0_ag_backend(false, "0") else {
        return;
    };
    let on = q5_0_ag_backend(true, "0").expect("same device");
    let off_kernels = q5_0_fused_add_kernels(&off);
    let on_kernels = q5_0_fused_add_kernels(&on);
    assert!(
        off_kernels.contains(&"native_gemm_warp_q5_0_n128_res"),
        "{off_kernels:?}"
    );
    assert!(
        !off_kernels.contains(&"native_gemm_warp_q5_0_sk_ag"),
        "{off_kernels:?}"
    );
    assert!(
        !off_kernels.iter().any(|k| k.starts_with("splitk_reduce")),
        "{off_kernels:?}"
    );
    assert!(
        on_kernels.contains(&"native_gemm_warp_q5_0_sk_ag"),
        "{on_kernels:?}"
    );
    assert!(
        on_kernels.iter().any(|k| k.starts_with("splitk_reduce")),
        "{on_kernels:?}"
    );
    assert!(
        !on_kernels.contains(&"native_gemm_warp_q5_0_n128_res"),
        "{on_kernels:?}"
    );
}

/// `split_k.min_k_per_split` reaches the dispatch: at the row value (`1152`, the
/// `radv-rdna3-split-k-depth` row) the shallow 88-workgroup Q5_0 dense FFN-down shape
/// (`m = 256`, `in_f = 2112`, `out_f = 2816`, where 2 splits would leave 1056 of k each) takes
/// the direct A_GLOBAL tile with no split-K reduce, while the deep-k 88-workgroup shape
/// (`in_f = 4096`, 2048 a split) keeps its 2-way split (`_sk_ag` plus `splitk_reduce`).
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn split_k_depth_gate_routes_the_shallow_88_workgroup_q5_0_direct() {
    let Some(shallow_be) = q5_0_ag_backend(true, "1152") else {
        return;
    };
    let shallow = q5_0_linear_kernels(&shallow_be, 256, 2112, 2816);
    assert!(
        shallow.contains(&"native_gemm_warp_q5_0_n128_ag"),
        "{shallow:?}"
    );
    assert!(
        !shallow.contains(&"native_gemm_warp_q5_0_sk_ag"),
        "{shallow:?}"
    );
    assert!(
        !shallow.iter().any(|k| k.starts_with("splitk_reduce")),
        "{shallow:?}"
    );
    let deep_be = q5_0_ag_backend(true, "1152").expect("same device");
    let deep = q5_0_linear_kernels(&deep_be, 256, 4096, 2816);
    assert!(deep.contains(&"native_gemm_warp_q5_0_sk_ag"), "{deep:?}");
    assert!(
        deep.iter().any(|k| k.starts_with("splitk_reduce")),
        "{deep:?}"
    );
    assert!(!deep.contains(&"native_gemm_warp_q5_0_n128_ag"), "{deep:?}");
}

/// `gemm.coopmat_fresh_acc` reaches the dispatch: by default F16, BF16, Q4_K and Q6_K prefill
/// Linears build a cooperative-matrix GEMM with no `_fa` twin among them; with it on they build
/// coopmat GEMMs that are all `_fa` twins of those, and every other kernel they build is the
/// same. Reads which kernels were built, not the output values
/// (`float_gemm_coopmat_matches_its_emulation` reads those, with the parameter pinned, and
/// `measure_reduction_orders` reports them under `INFR_MEASURE=1`).
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn coopmat_fresh_acc_switch_flips_the_coopmat_gemm_to_its_twin() {
    for dt in [DType::F16, DType::Bf16, DType::Q4K, DType::Q6K] {
        let Some(plain) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let fresh = coopmat_switch_kernels(true, true, true, dt).expect("same device");
        let split = |built: &[&'static str]| -> (Vec<&'static str>, Vec<&'static str>) {
            let (mut gemms, mut rest): (Vec<_>, Vec<_>) =
                built.iter().copied().partition(is_coopmat_gemm);
            gemms.sort_unstable();
            rest.sort_unstable();
            (gemms, rest)
        };
        let ((plain_gemms, plain_rest), (fresh_gemms, fresh_rest)) = (split(&plain), split(&fresh));
        assert!(!plain_gemms.is_empty(), "{dt:?} default built {plain:?}");
        assert!(
            plain_gemms.iter().all(|k| !k.ends_with("_fa")),
            "{dt:?} default built {plain:?}"
        );
        let mut twins: Vec<String> = plain_gemms.iter().map(|k| format!("{k}_fa")).collect();
        twins.sort_unstable();
        assert_eq!(fresh_gemms, twins, "{dt:?} switch on built {fresh:?}");
        assert_eq!(
            fresh_rest, plain_rest,
            "{dt:?}: the switch moved a kernel that is not a coopmat GEMM"
        );
    }
}

/// Every fresh-accumulator build the crate emits creates its compute pipeline, through the
/// path the recorder dispatches by (`VulkanBackend::kernel_sg`, three buffers for a GEMM and
/// six for a flash partial, the push block of its family, subgroup size 32): a driver that
/// refuses a twin, or runs out of registers building it, fails here (`kernel_sg` panics on a
/// failed build, and each name must then be in the backend's built set). The names come from
/// the generated `FRESH_ACC_STEMS`, held equal to the `_fa` stems of `BUILT_STEMS` and
/// non-empty, so a skipped or missing twin cannot pass. Run it under `RADV_DEBUG=shaderstats`
/// with `INFR_PIPELINE_CACHE=0 MESA_SHADER_CACHE_DISABLE=true` to read each shader's
/// VGPRs, spills and scratch.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn every_fresh_acc_twin_builds() {
    let Some(be_) = coopmat_switch_backend(true, true, true) else {
        return;
    };
    let built: Vec<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.ends_with("_fa"))
        .collect();
    assert!(!built.is_empty(), "no `_fa` stem is built");
    assert_eq!(crate::kernels::FRESH_ACC_STEMS, built.as_slice());
    for &stem in crate::kernels::FRESH_ACC_STEMS {
        // The flash twins (`attn_flash.fresh_acc`) are split-K partials: six buffers, and the
        // push block of the bound build, or of the BDA one with the cache addresses.
        if let Some(plain) = stem
            .strip_suffix("_fa")
            .filter(|p| p.starts_with("attn_flash"))
        {
            let (name, spv) = crate::kernels::attn_flash_fresh_acc_spv(plain)
                .unwrap_or_else(|| panic!("`{stem}` has no flash getter"));
            assert_eq!(name, stem);
            be_.kernel_sg(
                stem,
                spv,
                6,
                if plain.contains("_bda") { 52 } else { 36 },
                32,
            );
            continue;
        }
        let (spv, push): (&[u32], u32) = match stem {
            "native_gemm_f16_fa" => (crate::kernels::native_gemm_f16_fa_spv(), 20),
            "native_gemm_warp_f16_fa" => (crate::kernels::native_gemm_warp_f16_fa_spv(), 20),
            // The split-K tiles carry the splits and mpad fields in their push block.
            _ if stem.contains("_sk") => (crate::kernels::native_gemm_spv(stem).1, 32),
            _ => (crate::kernels::native_gemm_spv(stem).1, 24),
        };
        be_.kernel_sg(stem, spv, 3, push, 32);
    }
    let names = be_.built_kernel_names();
    for stem in crate::kernels::FRESH_ACC_STEMS {
        assert!(names.contains(stem), "`{stem}` has no built pipeline");
    }
    eprintln!(
        "every_fresh_acc_twin_builds: {} pipelines created",
        crate::kernels::FRESH_ACC_STEMS.len()
    );
}

/// The prefill GEMM kernels one `[64, in_f]` by `[256, in_f]` Linear of `dt` (`Q2_0` or `PQ2_0`)
/// weights dispatches with `gemm.q2_warp` and `gemm.coopmat_fresh_acc` pinned as given; `None`
/// where no coopmat device is available.
fn q2_gemm_dispatches(
    dt: DType,
    in_f: usize,
    q2_warp: bool,
    fresh_acc: bool,
) -> Option<Vec<&'static str>> {
    let (m, out_f) = (64usize, 256usize);
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("gemm.q2_warp", if q2_warp { "true" } else { "false" });
    tune.pin(
        "gemm.coopmat_fresh_acc",
        if fresh_acc { "true" } else { "false" },
    );
    tune.pin("gemm.quant_coopmat", "true");
    tune.pin("gemm_warp.wide_tile", "false");
    tune.pin("split_k.max_splits", "8");
    // Where a table row turns the int8 coopmat tier on, it takes this shape first.
    tune.pin("gemm_i8cm_kq.enabled", "false");
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().f16_coopmat() {
        infr_testkit::note_skip(&"this device has no f16 cooperative matrix");
        return None;
    }
    let qk = if dt == DType::Pq2_0 { 128 } else { 64 };
    // One f16 scale, then 2-bit codes: which kernel runs is read, not what it computes.
    let mut wb = Vec::new();
    for block in 0..out_f * in_f / qk {
        wb.extend_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        wb.extend((0..qk / 4).map(|i| ((i * 37 + block * 11) % 256) as u8));
    }
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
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
    let (_, grids) = crate::recorder::capture_test_grids(|| {
        infr_testkit::run_graph(
            &be_,
            &g,
            &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
            yi,
            m * out_f,
        )
    });
    Some(
        grids
            .iter()
            .map(|&(k, _)| k)
            .filter(|k| k.starts_with("native_gemm"))
            .collect(),
    )
}

/// `gemm.q2_warp` reaches the dispatch: with it off a `Q2_0` and a `PQ2_0` prefill Linear
/// dispatch their 64x64 `native_gemm_*` tile, with or without the fresh accumulators, which that
/// tile has no twin for; with it on they dispatch the warp tile, the split-K one where `in_f` is
/// deep enough, in its `_fa` twin under `gemm.coopmat_fresh_acc`.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn q2_warp_switch_flips_the_dispatched_q2_gemm() {
    for (dt, fmt) in [(DType::Q2_0, "q2_0"), (DType::Pq2_0, "pq2_0")] {
        for (in_f, tile) in [(256, "n128_ag"), (4096, "sk_ag")] {
            for fresh_acc in [false, true] {
                let Some(off) = q2_gemm_dispatches(dt, in_f, false, fresh_acc) else {
                    return;
                };
                assert_eq!(
                    off,
                    [format!("native_gemm_{fmt}")],
                    "{dt:?} {in_f} {fresh_acc}"
                );
                let on = q2_gemm_dispatches(dt, in_f, true, fresh_acc).expect("same device");
                let twin = if fresh_acc { "_fa" } else { "" };
                assert_eq!(
                    on,
                    [format!("native_gemm_warp_{fmt}_{tile}{twin}")],
                    "{dt:?} {in_f} {fresh_acc}"
                );
            }
        }
    }
}

/// The planner mirrors the `Q2_0` / `PQ2_0` warp route: with `gemm.q2_warp` off a prefill
/// `Linear` of those weights books neither the f16 copy of A nor split-K partials; with it on it
/// books `lin_a16`, and `splitk_part` where K is deep enough to split.
#[test]
fn the_q2_warp_scratch_is_planned_only_where_the_warp_tiles_run() {
    const M: usize = 64;
    const OUT_F: usize = 256;
    let mut caps = nc_caps(true);
    caps.coopmat_f16 = Some((16, 16, 16));
    let cfg = crate::test_config();

    for dt in [DType::Q2_0, DType::Pq2_0] {
        for (in_f, splits) in [(256, false), (4096, true)] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![M, in_f], DType::F32));
            let weight = g.weight(TensorDesc::new(vec![OUT_F, in_f], dt));
            let dst = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
            g.push(Op::Linear {
                x,
                weight,
                dst,
                m: M as u32,
                in_f: in_f as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            for on in [false, true] {
                let tuning = crate::tuning::Tuning {
                    gemm_quant_coopmat: true,
                    gemm_warp_enabled: true,
                    gemm_q2_warp: [on; crate::tuning::Q2_DTYPES.len()],
                    split_k_fixed_grid: 128,
                    split_k_min_k: 1024,
                    split_k_max_splits: 8,
                    ..Default::default()
                };
                let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
                let plan = arena_scratch::collect_extra_scratch_with(
                    env,
                    &g,
                    &exl3_linear::Exl3Folds::plan(
                        &g,
                        env.tuning.exl3_mmv_fuse_had,
                        env.vk.fuse_add,
                        &HashMap::new(),
                    ),
                    &HashMap::new(),
                    &HashMap::new(),
                    &HashMap::new(),
                    &std::collections::HashSet::new(),
                    false,
                    |_| false,
                    |_| false,
                );
                let planned = |tag| plan.planned.keys().any(|k| k.0 == 0 && k.1 == tag);
                assert_eq!(planned("lin_a16"), on, "{dt:?} in_f {in_f} on {on}");
                assert_eq!(
                    planned("splitk_part"),
                    on && splits,
                    "{dt:?} in_f {in_f} on {on}"
                );
            }
        }
    }
}

/// The fp32 K-quant tile's bound against the host, as a fraction of the output RMS.
const KQ_FMA_BOUND: f64 = 1e-4;

/// The adapter's split-K route for the fp32 K-quant GEMM: `in_f` deep enough and the grid small
/// enough that `kq_fma_plan` takes k slices, so the Linear builds the GEMM and its
/// `splitk_reduce` pass, sums through the pooled partials buffer, and writes its `m` rows
/// (not a multiple of 64) through the padded destination. It must match the host at the f32
/// tile's bound.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_linear_matches_host() {
    let (m, in_f, out_f) = (130usize, 1024usize, 256usize);
    let Some(be_) = kq_fma_backend(|_| {}) else {
        return; // no GPU — self-skip
    };
    let plan = kq_fma_plan(
        m,
        in_f,
        out_f,
        be_.caps().compute_units.max(1) as usize,
        be_.caps().max_shared_memory_bytes,
        be_.kernel_limits().workgroup_count[0],
        KqFmaFill::of(be_.tuning(), infr_core::DType::Q4K),
    );
    let Some((_, splits)) = plan else {
        infr_testkit::note_skip(&"this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    if splits == 1 {
        infr_testkit::note_skip(
            &"this device fills at one k slice, so the split-K route is not taken",
        );
        return;
    }
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm_kq_fma"))
            && built.contains(&"splitk_reduce"),
        "{splits} k slices planned, built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// `gemm.kq_fma_split_k = false` reaches the Linear's kernel choice: on the shape of
/// [`kq_fma_split_k_linear_matches_host`], which this device splits, the Linear builds the
/// fp32 K-quant GEMM and no `splitk_reduce` pass, and still matches the host at the
/// tile's bound.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_off_runs_one_slice() {
    let (m, in_f, out_f) = (130usize, 1024usize, 256usize);
    let Some(be_) = kq_fma_backend(|v| {
        v.tune.entries.push(infr_core::config::TuneEntry {
            key: "gemm.kq_fma_split_k".into(),
            value: "false".into(),
            level: infr_core::config::TuneLevel::Cli,
        });
    }) else {
        return; // no GPU — self-skip
    };
    let plan = kq_fma_plan(
        m,
        in_f,
        out_f,
        be_.caps().compute_units.max(1) as usize,
        be_.caps().max_shared_memory_bytes,
        be_.kernel_limits().workgroup_count[0],
        KqFmaFill::of(be_.tuning(), infr_core::DType::Q4K),
    );
    let Some((_, splits)) = plan else {
        infr_testkit::note_skip(&"this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    if splits == 1 {
        infr_testkit::note_skip(
            &"this device fills at one k slice, so there is no split to turn off",
        );
        return;
    }
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm_kq_fma"))
            && !built.contains(&"splitk_reduce"),
        "split-K off, yet {splits} k slices were planned and built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// `matmul_kq_fma_splitk_at`'s sum pass is one thread per output element, so a short chunk of
/// a wide output passes the guaranteed `maxComputeWorkGroupCount[0]` where the GEMM's own tile
/// grid stays far inside it (here 2050 tiles against a 65,600-workgroup sum). It must record
/// through `dispatch_wide`'s 2-D split, which this checks by the grid it recorded, and still
/// match the host. The recording devices here report a far larger x limit, so the unsplit grid
/// would run here too; the grid is what shows the split.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_sum_past_the_limit_splits() {
    let (m, k, n, bn, splits) = (2usize, 512usize, 65_600usize, 64usize, 2usize);
    let max_x = Recorder::MAX_GROUP_COUNT_X;
    let Some(be_) = kq_fma_backend(|_| {}) else {
        return; // no GPU — self-skip
    };
    if crate::kernels::native_gemm_kq_fma_shared_bytes(bn) > be_.caps().max_shared_memory_bytes {
        infr_testkit::note_skip(&format_args!(
            "this device's shared memory cannot hold the t{bn} fp32 K-quant tile"
        ));
        return;
    }
    let mpad = m.div_ceil(64) * 64;
    let groups = (mpad * n).div_ceil(crate::recorder::SPLITK_REDUCE_WG) as u32;
    assert!(groups > max_x);
    let (x, wq, want) = q4k_linear_case(m, k, n);
    let w = be_.alloc(wq.len(), BufferUsage::Weights).unwrap();
    be_.upload(w.as_ref(), &wq).unwrap();
    let xb = be_.alloc(m * k * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let parts = be_
        .alloc(splits * mpad * n * 4, BufferUsage::Activations)
        .unwrap();
    let c = be_.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        let rec = be_.recorder().unwrap();
        rec.matmul_kq_fma_splitk(
            DType::Q4K,
            bn,
            xb.as_ref(),
            w.as_ref(),
            0,
            parts.as_ref(),
            c.as_ref(),
            m,
            k,
            n,
            splits,
        );
        rec.finish().unwrap();
    });
    let mut got = vec![0u8; m * n * 4];
    be_.download(c.as_ref(), &mut got).unwrap();
    let got: Vec<f32> = got
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
    let reduce: Vec<_> = grids
        .iter()
        .filter(|(k, _)| *k == "splitk_reduce")
        .collect();
    assert_eq!(
        reduce,
        [&("splitk_reduce", [max_x, groups.div_ceil(max_x), 1])]
    );
}

/// With `gemm.kq_fma` on, a weight past the BDA addressing cap (lowered here to this weight's
/// size) keeps the kernels it gets with the parameter off: on a device with neither coopmat
/// nor int8 dot that is the GEMV, which chunks the weight. A row count past the multi-row
/// band keeps the Linear off the band's own fallback, so a tiled-GEMM choice is refused.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_declines_a_breaching_weight() {
    let (m, in_f, out_f) = (130usize, 512usize, 256usize);
    let Some(be_) = kq_fma_backend(|vk| {
        vk.i8_dot = false;
        vk.bda_chunk_elems = Some((in_f * out_f) as u64);
    }) else {
        return; // no GPU — self-skip
    };
    assert!(crate::recorder::bda_weight_breaches(
        DType::Q4K,
        in_f,
        out_f,
        &be_.cfg().kernels.vulkan
    ));
    assert!(!be_.caps().i8_dot && !be_.caps().f16_coopmat());
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        !built.iter().any(|k| k.starts_with("native_gemm_kq_fma")),
        "built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// Three coopmat-warp `Op::Linear` ops reading the same input (Q/K/V, with `AddBias` on Q in
/// between) record ONE `store_f16` dispatch instead of three, produce bit-identical outputs to
/// running each Linear independently, and re-record `store_f16` when an intervening op writes the
/// input tensor.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn coopmat_warp_store_f16_memo_dedups_dispatches_and_matches_bits() {
    let (m, in_f, q_out, kv_out) = (64usize, 256usize, 256usize, 128usize);
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("gemm.quant_coopmat", "true");
    tune.pin("gemm_warp.direct_a", "false");
    tune.pin("gemm_i8cm_kq.enabled", "false");
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    if !be_.caps().f16_coopmat() || be_.caps().f16_coopmat_8x8() {
        infr_testkit::note_skip(&"this device does not take the 16x16x16 coopmat warp GEMM");
        return;
    }

    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let mk_w = |out_f: usize, phase: f32| -> Vec<u8> {
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (i as f32 * 0.031 + phase).sin() * 0.4)
            .collect();
        q4k(&w)
    };
    let wq_bytes = mk_w(q_out, 0.0);
    let wk_bytes = mk_w(kv_out, 1.3);
    let wv_bytes = mk_w(kv_out, 2.7);
    let bq: Vec<f32> = (0..q_out).map(|i| (i as f32 * 0.07).cos() * 0.05).collect();

    // Independent single-Linear reference runs (each records its own `store_f16`).
    let run_single = |w_bytes: &[u8], out_f: usize, bias: Option<&[f32]>| -> (Vec<f32>, usize) {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
        let bi = bias.map(|_| g.weight(TensorDesc::new(vec![out_f], DType::F32)));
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
        if let Some(bi) = bi {
            g.push(Op::AddBias {
                x: yi,
                bias: bi,
                dst: yi,
                rows: m as u32,
                n: out_f as u32,
            });
        }
        let mut inputs = vec![(xi, infr_testkit::f32_bytes(&x)), (wi, w_bytes.to_vec())];
        if let (Some(bi), Some(b)) = (bi, bias) {
            inputs.push((bi, infr_testkit::f32_bytes(b)));
        }
        let (out, grids) = crate::recorder::capture_test_grids(|| {
            infr_testkit::run_graph(&be_, &g, &inputs, yi, m * out_f)
        });
        let n_store_f16 = grids.iter().filter(|(k, _)| *k == "store_f16").count();
        (out, n_store_f16)
    };
    let (ref_q, q_sf16) = run_single(&wq_bytes, q_out, Some(&bq));
    let (ref_k, k_sf16) = run_single(&wk_bytes, kv_out, None);
    let (ref_v, v_sf16) = run_single(&wv_bytes, kv_out, None);
    assert_eq!((q_sf16, k_sf16, v_sf16), (1, 1, 1));

    // Shared-input 3-Linear graph: Q (+ AddBias), K, V -> 1 `store_f16` total.
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wqi = g.weight(TensorDesc::new(vec![q_out, in_f], DType::Q4K));
    let bqi = g.weight(TensorDesc::new(vec![q_out], DType::F32));
    let wki = g.weight(TensorDesc::new(vec![kv_out, in_f], DType::Q4K));
    let wvi = g.weight(TensorDesc::new(vec![kv_out, in_f], DType::Q4K));
    let qi = g.output(TensorDesc::new(vec![m, q_out], DType::F32));
    let ki = g.output(TensorDesc::new(vec![m, kv_out], DType::F32));
    let vi = g.output(TensorDesc::new(vec![m, kv_out], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wqi,
        dst: qi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: q_out as u32,
        w_off: 0,
    });
    g.push(Op::AddBias {
        x: qi,
        bias: bqi,
        dst: qi,
        rows: m as u32,
        n: q_out as u32,
    });
    g.push(Op::Linear {
        x: xi,
        weight: wki,
        dst: ki,
        m: m as u32,
        in_f: in_f as u32,
        out_f: kv_out as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: xi,
        weight: wvi,
        dst: vi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: kv_out as u32,
        w_off: 0,
    });

    let plan = be_.compile(&g).unwrap();
    let xb = be_.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
    let wqb = be_.alloc(wq_bytes.len(), BufferUsage::Weights).unwrap();
    let bqb = be_.alloc(q_out * 4, BufferUsage::Weights).unwrap();
    let wkb = be_.alloc(wk_bytes.len(), BufferUsage::Weights).unwrap();
    let wvb = be_.alloc(wv_bytes.len(), BufferUsage::Weights).unwrap();
    let qb = be_.alloc(m * q_out * 4, BufferUsage::Activations).unwrap();
    let kb = be_.alloc(m * kv_out * 4, BufferUsage::Activations).unwrap();
    let vb = be_.alloc(m * kv_out * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be_.upload(wqb.as_ref(), &wq_bytes).unwrap();
    be_.upload(bqb.as_ref(), bytemuck::cast_slice(&bq)).unwrap();
    be_.upload(wkb.as_ref(), &wk_bytes).unwrap();
    be_.upload(wvb.as_ref(), &wv_bytes).unwrap();
    let mut bind = Bindings::new();
    for (t, b) in [
        (xi, &xb),
        (wqi, &wqb),
        (bqi, &bqb),
        (wki, &wkb),
        (wvi, &wvb),
        (qi, &qb),
        (ki, &kb),
        (vi, &vb),
    ] {
        bind.bind(t, b.as_ref());
    }
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        be_.execute(plan.as_ref(), &bind).unwrap();
    });
    let qkv_sf16 = grids.iter().filter(|(k, _)| *k == "store_f16").count();
    assert_eq!(
        qkv_sf16, 1,
        "three shared-input Linears must record 1 store_f16, got {qkv_sf16} ({grids:?})"
    );

    let download_f32 = |buf: &dyn Buffer, len: usize| -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        be_.download(buf, &mut raw).unwrap();
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect()
    };
    let got_q = download_f32(qb.as_ref(), m * q_out);
    let got_k = download_f32(kb.as_ref(), m * kv_out);
    let got_v = download_f32(vb.as_ref(), m * kv_out);
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() };
    assert_eq!(bits(&got_q), bits(&ref_q), "Q output bits drifted");
    assert_eq!(bits(&got_k), bits(&ref_k), "K output bits drifted");
    assert_eq!(bits(&got_v), bits(&ref_v), "V output bits drifted");

    // Invalidation: writing `x` between two Linears must re-record `store_f16` (2 dispatches)
    // and reflect the scaled input in the second Linear's output.
    let mut g2 = Graph::new();
    let xi2 = g2.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wki2 = g2.weight(TensorDesc::new(vec![kv_out, in_f], DType::Q4K));
    let wvi2 = g2.weight(TensorDesc::new(vec![kv_out, in_f], DType::Q4K));
    let x_work = g2.internal(TensorDesc::new(vec![m, in_f], DType::F32));
    let k1i = g2.output(TensorDesc::new(vec![m, kv_out], DType::F32));
    let v2i = g2.output(TensorDesc::new(vec![m, kv_out], DType::F32));
    g2.push(Op::Scale {
        x: xi2,
        dst: x_work,
        n: (m * in_f) as u32,
        s: 1.0,
    });
    g2.push(Op::Linear {
        x: x_work,
        weight: wki2,
        dst: k1i,
        m: m as u32,
        in_f: in_f as u32,
        out_f: kv_out as u32,
        w_off: 0,
    });
    g2.push(Op::Scale {
        x: x_work,
        dst: x_work,
        n: (m * in_f) as u32,
        s: 2.0,
    });
    g2.push(Op::Linear {
        x: x_work,
        weight: wvi2,
        dst: v2i,
        m: m as u32,
        in_f: in_f as u32,
        out_f: kv_out as u32,
        w_off: 0,
    });
    let plan2 = be_.compile(&g2).unwrap();
    let mut bind2 = Bindings::new();
    for (t, b) in [
        (xi2, &xb),
        (wki2, &wkb),
        (wvi2, &wvb),
        (k1i, &kb),
        (v2i, &vb),
    ] {
        bind2.bind(t, b.as_ref());
    }
    let ((), grids2) = crate::recorder::capture_test_grids(|| {
        be_.execute(plan2.as_ref(), &bind2).unwrap();
    });
    let inv_sf16 = grids2.iter().filter(|(k, _)| *k == "store_f16").count();
    assert_eq!(
        inv_sf16, 2,
        "writing x between two Linears must re-record store_f16, got {inv_sf16} ({grids2:?})"
    );
    let got_v_scaled = download_f32(vb.as_ref(), m * kv_out);
    let want_v_scaled: Vec<f32> = ref_v.iter().map(|v| v * 2.0).collect();
    assert_eq!(
        bits(&got_v_scaled),
        bits(&want_v_scaled),
        "post-write Linear must read the updated x (2x) bit-identically"
    );
}

/// The fused self-conditioning softmax GEMM (`Op::SoftmaxLinear`) lowered through the adapter:
/// the graph the runner builds runs the `-DSC_SOFT` wide float FMA tile the shape's plan names,
/// with the `splitk_reduce` its k-slice plan asks for, writes the rows its descriptor declares
/// through `with_padded_dst` (the `rows = 70` destination is not a whole 64-row pad), and matches
/// an f64 reference of `exp(x·t − max) / z` projected onto the f16 weight — pinning the
/// lowering's argument order, statistics and temperature bindings, padded-dst copy and split-K
/// scratch sizing. Skipped on a device or shape whose plan is not the wide float FMA tile.
#[test]
#[ignore = "requires a Vulkan GPU whose float tile route is the wide FMA tile"]
fn the_fused_softmax_gemm_lowers_and_matches_cpu() {
    use half::f16;
    // `rows = 70`: one 64-row tile plus 6 rows (`mpad = 128`), so `with_padded_dst` copies out of
    // the padded scratch; `ne = 128` divides BN=64 and 128; `vocab = 64` is two BK=32 tiles.
    let (rows, vocab, ne) = (70usize, 64usize, 128usize);
    let Some(be_) = infr_testkit::gpu_or_skip_noted(crate::VulkanBackend::new()) else {
        return;
    };
    let Some((bn, splits)) = crate::adapter::sc_softmax_linear_plan(&be_, rows, vocab, ne) else {
        infr_testkit::note_skip(&"no fused softmax build for this device or shape");
        return;
    };
    println!("fused softmax GEMM plan: bn={bn} splits={splits}");
    let temp_inv = 1.25f32;
    let w_f16: Vec<u16> = (0..ne * vocab)
        .map(|i| {
            let raw = ((i as u32).wrapping_mul(2654435761) >> 16) as i16 as f32 / 65536.0;
            f16::from_f32(raw).to_bits()
        })
        .collect();
    let w_f32: Vec<f32> = w_f16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let w_bytes: Vec<u8> = w_f16.iter().flat_map(|b| b.to_le_bytes()).collect();
    let x: Vec<f32> = (0..rows * vocab)
        .map(|i| ((i as f32) * 0.17).sin() * 3.0 - 0.03)
        .collect();
    let mut max = vec![0f32; rows];
    let mut z = vec![0f32; rows];
    for r in 0..rows {
        let row = &x[r * vocab..(r + 1) * vocab];
        let mx = row
            .iter()
            .fold(f32::NEG_INFINITY, |a, &v| a.max(v * temp_inv));
        let sum: f32 = row
            .iter()
            .map(|&v| infr_core::math::exp(v * temp_inv - mx))
            .sum();
        max[r] = mx;
        z[r] = sum;
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![ne, vocab], DType::F16));
    let mi = g.input(TensorDesc::new(vec![rows], DType::F32));
    let zi = g.input(TensorDesc::new(vec![rows], DType::F32));
    let si = g.input(TensorDesc::new(vec![1], DType::F32));
    let di = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::SoftmaxLinear {
        x: xi,
        weight: wi,
        max: mi,
        z: zi,
        dst: di,
        scale: 1.0,
        scale_buf: Some(si),
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, w_bytes),
            (mi, infr_testkit::f32_bytes(&max)),
            (zi, infr_testkit::f32_bytes(&z)),
            (si, infr_testkit::f32_bytes(&[temp_inv])),
        ],
        di,
        rows * ne,
    );
    let names = be_.built_kernel_names();
    let want = if bn == 64 {
        "native_gemm_fma_wide_f16_t64_sc"
    } else {
        "native_gemm_fma_wide_f16_t128_sc"
    };
    assert!(names.contains(&want), "bn={bn} splits={splits}: {names:?}");
    assert_eq!(
        names.iter().any(|k| k.starts_with("splitk_reduce")),
        splits > 1,
        "bn={bn} splits={splits}: {names:?}"
    );
    for r in 0..rows {
        let p: Vec<f64> = (0..vocab)
            .map(|v| {
                (f64::from(x[r * vocab + v]) * f64::from(temp_inv) - f64::from(max[r])).exp()
                    / f64::from(z[r])
            })
            .collect();
        for o in 0..ne {
            let cpu: f64 = w_f32[o * vocab..(o + 1) * vocab]
                .iter()
                .zip(&p)
                .map(|(&w, &q)| f64::from(w) * q)
                .sum();
            let g = got[r * ne + o];
            assert!(
                g.is_finite() && (f64::from(g) - cpu).abs() < 1e-4 + 1e-4 * cpu.abs(),
                "row {r} out {o}: gpu {g} cpu {cpu}"
            );
        }
    }
}
