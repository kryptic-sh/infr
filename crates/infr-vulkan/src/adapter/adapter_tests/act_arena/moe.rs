//! Small-m Q4_K MoE scratch coverage and Q8 memo publish and reuse.

use super::*;

/// A small-m Q4_K `Op::MoeFfn` (`rows = 4`, split and fused gate/up, Q4_K down) has every
/// `moe_sm_*` scratch buffer planned into the activation arena — the six base buffers plus the
/// six int8 Q8 scratch buffers gate/up and down take — so `ScratchPool` serves every request from
/// the arena with `fallback_len() == 0`.
#[test]
fn small_m_q4k_moe_scratch_serves_every_moe_sm_tag_from_the_planned_arena() {
    const ROWS: usize = 4;
    const NE: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const NFF: usize = 256;
    let n_slots = ROWS * N_USED;
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        moe_small_m: 8,
        moe_int8_experts: true,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    fn fallback_alloc(n: usize) -> Result<Box<dyn Buffer>> {
        panic!("planned arena must serve every moe_sm_* tag (asked for {n} bytes)")
    }

    for fused in [false, true] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![ROWS * NE], DType::F32));
        let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
        let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
        let (gate, up) = if fused {
            let gu = g.weight(TensorDesc::new(vec![N_EXPERT, 2 * NFF, NE], DType::Q4K));
            (gu, gu)
        } else {
            (
                g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K)),
                g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K)),
            )
        };
        let dst = g.output(TensorDesc::new(vec![ROWS * NE], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: fused,
            dst,
            ne: NE as u32,
            n_expert: N_EXPERT as u32,
            n_used: N_USED as u32,
            n_ff_exp: NFF as u32,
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

        let mut expected = vec![
            ("moe_sm_logits", ROWS * N_EXPERT * 4),
            ("moe_sm_ids", n_slots * 4),
            ("moe_sm_wts", n_slots * 4),
        ];
        if fused {
            expected.push(("moe_sm_gu", n_slots * 2 * NFF * 4));
        } else {
            expected.push(("moe_sm_g", n_slots * NFF * 4));
            expected.push(("moe_sm_u", n_slots * NFF * 4));
        }
        expected.extend([
            ("moe_sm_a", n_slots * NFF * 4),
            ("moe_sm_y", n_slots * NE * 4),
            ("moe_sm_qa", ROWS * NE),
            ("moe_sm_qda", ROWS * (NE / 32) * 2),
            ("moe_sm_qsa", ROWS * (NE / 32) * 2),
            ("moe_sm_dqa", n_slots * NFF),
            ("moe_sm_dda", n_slots * (NFF / 32) * 2),
            ("moe_sm_dsa", n_slots * (NFF / 32) * 2),
        ]);

        let extra_plan = arena_scratch::collect_extra_scratch_with(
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
        assert_eq!(
            extra_plan.extra.len(),
            expected.len(),
            "fused={fused}: unexpected planned scratch set"
        );
        for &(tag, bytes) in &expected {
            let aligned = bytes.max(4).next_multiple_of(4);
            assert!(
                extra_plan.planned.contains_key(&(0, tag, aligned)),
                "fused={fused}: {tag} ({aligned} bytes) was not planned"
            );
        }

        let plan = infr_core::graph::plan_arena_with_scratch(
            &g,
            STORAGE_OFFSET_ALIGN,
            |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
            &extra_plan.extra,
        );
        assert_eq!(plan.verify_no_overlaps(), Ok(()));
        assert_eq!(plan.scratch_slots.len(), expected.len());
        let arena_bufs: Vec<Box<dyn Buffer>> = plan
            .scratch_slots
            .iter()
            .map(|s| Box::new(DummyBuf(s.size)) as Box<dyn Buffer>)
            .collect();
        let mut pool = ScratchPool::with_arena(arena_bufs, extra_plan.planned.clone());
        pool.set_op(0);
        for &(tag, bytes) in &expected {
            let key = pool
                .get_or_alloc_with(tag, bytes, fallback_alloc)
                .expect("scratch lookup");
            assert!(
                matches!(key, ScratchKey::Arena(_)),
                "fused={fused}: {tag} ({bytes} bytes) fell back to {key:?}"
            );
        }
        assert_eq!(pool.fallback_len(), 0, "fused={fused}: fallback entries");
        assert_eq!(
            pool.arena_hits(),
            expected.len(),
            "fused={fused}: arena hits must cover every moe_sm_* tag"
        );
    }
}

/// A small-m Q4_K `Op::MoeFfn` whose `x` is next read by a `Linear` publishes the quantized
/// `x` through `mmv_memo` into that Linear's `Q8Consumer` scratch: both ops map to one
/// `mmvr_*` triplet spanning op 0 to op 1.
#[test]
fn small_m_q4k_moe_publishes_xb_q8_for_a_following_linear() {
    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const ROWS: usize = 4;

    let tuning = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "linear.lineup=auto,moe.small_m=8")],
    );
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
    let moe_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let lin_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let out = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: moe_dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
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
    g.push(Op::Linear {
        x,
        weight: w,
        dst: lin_dst,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: moe_dst,
        b: lin_dst,
        dst: out,
        n: (ROWS * NE) as u32,
    });

    let extra_plan = arena_scratch::collect_extra_scratch_with(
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
    let key = |tag, bytes: usize| {
        let aligned = bytes.max(4).next_multiple_of(4);
        extra_plan.planned[&(0, tag, aligned)]
    };
    let slot_qa = key("mmvr_qa", ROWS * NE);
    let slot_dact = key("mmvr_dact", ROWS * (NE / 32) * 2);
    let slot_sact = key("mmvr_sact", ROWS * (NE / 32) * 2);
    let consumer_key = |tag, bytes: usize| {
        let aligned = bytes.max(4).next_multiple_of(4);
        extra_plan.planned[&(1, tag, aligned)]
    };
    assert_eq!(consumer_key("mmvr_qa", ROWS * NE), slot_qa);
    assert_eq!(consumer_key("mmvr_dact", ROWS * (NE / 32) * 2), slot_dact);
    assert_eq!(consumer_key("mmvr_sact", ROWS * (NE / 32) * 2), slot_sact);
    for slot in [slot_qa, slot_dact, slot_sact] {
        let e = &extra_plan.extra[slot];
        assert_eq!(e.first_op, 0);
        assert_eq!(e.last_op, 1, "the memo must span into the following Linear");
    }
}

/// A `Linear(x)` before a small-m Q4_K `MoeFfn(x)` has already quantized `x` into the `mmvr_*`
/// consumer scratch: the planner extends that same triplet through the MoeFfn (which reuses it
/// instead of re-quantizing `xb`) and into a following `Linear(x)`.
#[test]
fn small_m_q4k_moe_reuses_a_preceding_linears_xb_q8_memo() {
    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const ROWS: usize = 4;

    let tuning = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "linear.lineup=auto,moe.small_m=8")],
    );
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w0 = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let q = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
    let moe_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let w1 = g.weight(TensorDesc::new(vec![NE, NE], DType::Q4K));
    let lin_dst = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let comb = g.internal(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let out = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w0,
        dst: q,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: moe_dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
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
    g.push(Op::Linear {
        x,
        weight: w1,
        dst: lin_dst,
        m: ROWS as u32,
        in_f: NE as u32,
        out_f: NE as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: moe_dst,
        b: lin_dst,
        dst: comb,
        n: (ROWS * NE) as u32,
    });
    g.push(Op::Add {
        a: comb,
        b: q,
        dst: out,
        n: (ROWS * NE) as u32,
    });

    let extra_plan = arena_scratch::collect_extra_scratch_with(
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
    let size = |tag: &str| match tag {
        "mmvr_qa" => ROWS * NE,
        _ => ROWS * (NE / 32) * 2,
    };
    for tag in ["mmvr_qa", "mmvr_dact", "mmvr_sact"] {
        let aligned = size(tag).max(4).next_multiple_of(4);
        let slot = extra_plan.planned[&(0, tag, aligned)];
        for op in [1usize, 2] {
            assert_eq!(
                extra_plan.planned[&(op, tag, aligned)],
                slot,
                "{tag} at op {op} must reuse the op 0 slot"
            );
        }
        let e = &extra_plan.extra[slot];
        assert_eq!(e.first_op, 0);
        assert_eq!(e.last_op, 2, "{tag} must span op 0 through op 2");
    }
}

/// With `gemm.kq_fma = true`, both resident and paged batched `Op::MoeFfn` book the fp32 gather
/// scratch (`moe_xa` / `moe_pgb_xa`) and omit the int8 activation buffers (`moe_qa`/`moe_dqa` /
/// `moe_pgb_qa`/`moe_pgb_dqa`), regardless of whether `caps.i8_dot` is present.
#[test]
fn kq_fma_batched_moe_books_float_scratch_with_and_without_i8_dot() {
    const ROWS: usize = 16;
    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const N_PAIRS: usize = ROWS * N_USED;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::Q8_0));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q6K));
    let dst = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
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
    });

    let vk = infr_core::config::VulkanCfg::default();
    let tuning = crate::tuning::Tuning {
        gemm_kq_fma: true,
        ..Default::default()
    };
    let empty_folds = exl3_linear::Exl3Folds::plan(&g, false, false, &HashMap::new());
    let empty_add = HashMap::new();
    let empty_idx = HashMap::new();
    let empty_s = std::collections::HashSet::new();

    for i8_dot in [false, true] {
        let caps = infr_core::backend::Capabilities {
            i8_dot,
            ..Default::default()
        };
        let env = cpu_q8_env(&caps, &vk, &tuning);

        for paged in [false, true] {
            let plan = arena_scratch::collect_extra_scratch_with(
                env,
                &g,
                &empty_folds,
                &empty_add,
                &empty_idx,
                &empty_idx,
                &empty_s,
                false,
                |_| false,
                |id| paged && id == gate,
            );
            let tags: Vec<&str> = plan.planned.keys().map(|&(_, t, _)| t).collect();
            let xa_tag = if paged { "moe_pgb_xa" } else { "moe_xa" };
            let ge_tag = if paged { "moe_pgb_ge" } else { "moe_ge" };
            let ye_tag = if paged { "moe_pgb_ye" } else { "moe_ye" };
            let xa_size = (N_PAIRS * NE * 4).max(4).next_multiple_of(4);
            assert!(
                plan.planned.contains_key(&(0, xa_tag, xa_size)),
                "i8_dot={i8_dot} paged={paged}: missing {xa_tag} ({xa_size}B) in {tags:?}"
            );
            assert!(
                tags.contains(&ge_tag) && tags.contains(&ye_tag),
                "i8_dot={i8_dot} paged={paged}: missing batched ge/ye in {tags:?}"
            );
            for forbidden in [
                "moe_qa",
                "moe_qda",
                "moe_qsa",
                "moe_dqa",
                "moe_dda",
                "moe_dsa",
                "moe_pgb_qa",
                "moe_pgb_qda",
                "moe_pgb_qsa",
                "moe_pgb_dqa",
                "moe_pgb_dda",
                "moe_pgb_dsa",
                "moe_sm_g",
                "moe_paged_g",
            ] {
                assert!(
                    !tags.contains(&forbidden),
                    "i8_dot={i8_dot} paged={paged}: unexpected tag {forbidden} in {tags:?}"
                );
            }
        }
    }
}
