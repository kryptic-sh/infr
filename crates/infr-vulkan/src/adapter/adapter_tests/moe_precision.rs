//! Precision reports of MoE ops and their routers.

use super::quant_blocks::q4k;
use super::*;

/// The precision report of a backend that ran one `MoeFfn` (op 0) in `phase`: nothing untagged,
/// inconsistent or conflicting, and each of the op's parts (the router, the experts' gate and
/// up, their down) declared a precision. Returns the op's `(part, precision, kernel)` list.
pub(super) fn moe_precision(
    be_: &VulkanBackend,
    phase: infr_core::precision::Phase,
) -> Vec<(Part, infr_core::precision::Precision, &'static str)> {
    let r = be_.precision();
    let p = r.phase(phase);
    assert!(p.untagged.is_empty(), "untagged: {p}");
    assert!(p.inconsistent.is_empty(), "inconsistent: {p}");
    assert!(p.conflicts.is_empty(), "conflicting: {p}");
    let op = p
        .ops
        .iter()
        .find_map(|(&(_, index), op)| (index == 0).then_some(op))
        .unwrap_or_else(|| panic!("no op 0: {p}"));
    for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
        assert!(
            op.math.iter().any(|&(q, ..)| q == part),
            "{part:?} declared no precision: {:?}",
            op.math
        );
    }
    op.math.clone()
}

/// GPU verification on a real int8 MoE prefill:
/// 1. `Op::MoeRoute` + `Op::MoeFfn` with an F32 router (`native_gemv_f32*`) and Q4_K int8 experts
///    reports `mixed == false`, `router == [Math::F32]`, `linear` strictly Int8, zero
///    conflicts, and every dispatch tag passes `precision_table::check_tag`.
/// 2. Adding a dense F32 `Op::Linear` (running the exact same `native_gemv_f32*` kernel!) to the
///    same int8 phase files it as an F32-stored Linear (`f32_weight`), not as the router, and
///    reports `mixed == false` while still passing `check_tag`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn router_exemption_in_int8_moe_phase() {
    use infr_core::precision::{Math, MathClass, Phase};
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
    let Some(be_) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(&"device lacks accelerated int8 dot (experts would not run int8)");
        return;
    }
    let (rows, ne, nff, n_expert, n_used) = (32usize, 256usize, 256usize, 4usize, 2usize);
    let fill = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * seed + 0.13).sin()) * 0.25)
            .collect()
    };
    let x = fill(rows * ne, 0.07);
    let r_f32 = fill(n_expert * ne, 0.11);
    let (gq, uq, dq) = (
        q4k(&fill(n_expert * nff * ne, 0.17)),
        q4k(&fill(n_expert * nff * ne, 0.23)),
        q4k(&fill(n_expert * ne * nff, 0.29)),
    );
    let dense_w_f32 = fill(n_expert * ne, 0.31);

    let run_case = |with_dense_f32: bool| -> (
        infr_core::precision::PrecisionReport,
        Vec<infr_core::precision::DispatchTag>,
    ) {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
        let be_ = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("GPU checked above");
        be_.record_precision();
        be_.op_phase(Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let route_ids = g.output(TensorDesc::new(vec![rows, n_used], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeRoute {
            router_x: xi,
            router: ri,
            exp_probs_b: None,
            router_b: None,
            dst_ids: route_ids,
            dst_scores: None,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            gating: infr_core::graph::MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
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
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let dense_pair = with_dense_f32.then(|| {
            let dwi = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
            let dyi = g.output(TensorDesc::new(vec![rows, n_expert], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: dwi,
                dst: dyi,
                m: rows as u32,
                in_f: ne as u32,
                out_f: n_expert as u32,
                w_off: 0,
            });
            (dwi, dyi)
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(bytemuck::cast_slice(&r_f32), BufferUsage::Weights);
        let (gb, ub, db) = (
            mk(&gq, BufferUsage::Weights),
            mk(&uq, BufferUsage::Weights),
            mk(&dq, BufferUsage::Weights),
        );
        let route_ids_b = be_
            .alloc(rows * n_used * 4, BufferUsage::Activations)
            .unwrap();
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let dense_bufs = dense_pair.map(|(dwi, dyi)| {
            let dwb = mk(bytemuck::cast_slice(&dense_w_f32), BufferUsage::Weights);
            let dyb = be_
                .alloc(rows * n_expert * 4, BufferUsage::Activations)
                .unwrap();
            (dwi, dwb, dyi, dyb)
        });
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (route_ids, &route_ids_b),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        if let Some((dwi, ref dwb, dyi, ref dyb)) = dense_bufs {
            bind.bind(dwi, dwb.as_ref());
            bind.bind(dyi, dyb.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        (be_.precision(), be_.precision_log().tags())
    };

    // 1. Int8 experts + F32 router -> NOT mixed.
    let (clean, clean_tags) = run_case(false);
    eprintln!("clean int8 MoE + f32 router:\n{clean}");
    assert!(clean.prefill.untagged.is_empty(), "{clean}");
    assert!(clean.prefill.inconsistent.is_empty(), "{clean}");
    assert!(clean.prefill.conflicts.is_empty(), "{clean}");
    assert_eq!(clean.prefill.router, vec![Math::F32], "{clean}");
    assert!(
        !clean.prefill.linear.is_empty()
            && clean
                .prefill
                .linear
                .iter()
                .all(|m| m.class() == MathClass::Int8),
        "expected strictly Int8 experts: {clean}"
    );
    assert!(
        !clean.prefill.mixed(),
        "int8 experts + f32 router must not be mixed: {clean}"
    );
    for t in clean_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }

    // 2. Adding a dense F32 Linear on the same kernel -> exempt as F32-stored, not mixed.
    let (with_dense, dense_tags) = run_case(true);
    eprintln!("int8 MoE + f32 router + f32 dense Linear:\n{with_dense}");
    assert!(with_dense.prefill.untagged.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.inconsistent.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.conflicts.is_empty(), "{with_dense}");
    assert!(
        !with_dense.prefill.mixed(),
        "a dense Linear over an F32-stored weight must not mix the int8 phase: {with_dense}"
    );
    let router_tag = dense_tags
        .iter()
        .find(|t| t.role == infr_core::precision::OpRole::Router && t.prec.is_some())
        .expect("router dispatch tag");
    let dense_f32_tag = dense_tags
        .iter()
        .find(|t| t.op == "Linear" && t.prec.is_some())
        .expect("dense f32 Linear dispatch tag");
    assert!(router_tag.router_row && router_tag.is_router_exempt());
    assert_eq!(dense_f32_tag.role, infr_core::precision::OpRole::Linear);
    assert!(dense_f32_tag.router_row && !dense_f32_tag.is_router_exempt());
    assert!(dense_f32_tag.is_f32_weight_exempt());
    assert_eq!(
        with_dense.prefill.f32_weight,
        vec![dense_f32_tag.kernel],
        "{with_dense}"
    );
    assert_eq!(
        dense_f32_tag.kernel, router_tag.kernel,
        "dense f32 Linear must dispatch the exact same router-marked kernel"
    );
    for t in dense_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
}
