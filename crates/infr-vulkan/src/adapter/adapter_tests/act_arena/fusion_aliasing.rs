//! Fused Linear+Add and Add+RmsNorm planning, indexer-mask folds, zero-fill due ordering, and scratch/lifetime overlap checks.

use super::*;

/// A prefill `Linear(m > 1) + Add` fusion must plan its `ExtraScratch` (here the `mmvr` Q8
/// triple for the multi-row int8 GEMV) into the activation arena even though the Add is fused:
/// only the decode-only (`m == 1`) fused-add route skips arena scratch planning.
#[test]
fn prefill_fused_add_linear_plans_arena_scratch() {
    const M: usize = 4;
    const DIM: usize = 256;
    const OUT_F: usize = 256;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![M, DIM], DType::F32));
    let w = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let dst = g.internal(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let res = g.input(TensorDesc::new(vec![M, OUT_F], DType::F32));
    let out = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: M as u32,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: res,
        b: dst,
        dst: out,
        n: (M * OUT_F) as u32,
    });
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mrow_enabled: true,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mrow_min_m: 2,
        mmv_mrow_max_m: 16,
        mmv_mrow_narrow_max_m: 4,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        ..Default::default()
    };
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
    let fused_add = HashMap::from([(0usize, (res, out))]);
    let skip_op = std::collections::HashSet::from([1usize]);
    let extra_plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(
            &g,
            env.tuning.exl3_mmv_fuse_had,
            env.vk.fuse_add,
            &HashMap::new(),
        ),
        &fused_add,
        &HashMap::new(),
        &HashMap::new(),
        &skip_op,
        false,
        |_| false,
        |_| false,
    );
    let nblk = DIM / 32;
    let expected = [
        ("mmvr_qa", M * DIM),
        ("mmvr_dact", M * nblk * 2),
        ("mmvr_sact", M * nblk * 2),
    ];
    assert_eq!(
        extra_plan.extra.len(),
        expected.len(),
        "prefill fused Linear+Add must plan its Q8 scratch into the arena"
    );
    for &(tag, bytes) in &expected {
        let aligned = bytes.max(4).next_multiple_of(4);
        assert!(
            extra_plan.planned.contains_key(&(0, tag, aligned)),
            "missing planned prefill scratch {tag}"
        );
    }
    assert!(
        !extra_plan
            .planned
            .keys()
            .any(|&(_, tag, _)| matches!(tag, "mmv_qa" | "mmv_dact" | "mmv_sact")),
        "m > 1 fused Linear+Add must not plan decode-only mmv scratch"
    );
    let arena = infr_core::graph::plan_arena_with_scratch(
        &g,
        STORAGE_OFFSET_ALIGN,
        |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
        &extra_plan.extra,
    );
    assert_eq!(arena.verify_no_overlaps(), Ok(()));
    assert_eq!(arena.scratch_slots.len(), expected.len());
}

/// A prefill `Linear → Add` fusion is dropped when its fused dispatch would read `x` and write
/// the Add dst into overlapping arena bytes, or when the residual needs zero-fill at the Add;
/// otherwise it stays. The unfused pair writes the same bytes in the same order.
#[test]
fn unfuse_arena_aliasing_adds_drops_overlapping_and_zero_fill_folds() {
    use infr_core::fusion::{FusionCfg, LinearAddCfg, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let mut g = Graph::new();
    let x = g.internal(TensorDesc::new(vec![4, 8], DType::F32));
    let w = g.weight(TensorDesc::new(vec![6, 8], DType::Q4K));
    let dst = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
    let res = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
    let out = g.output(TensorDesc::new(vec![4, 6], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: 4,
        in_f: 8,
        out_f: 6,
        w_off: 0,
    });
    g.push(Op::Add {
        a: res,
        b: dst,
        dst: out,
        n: 24,
    });
    let cfg = FusionCfg {
        linear_add: Some(LinearAddCfg {
            weight_ok: &|_| true,
            enabled: true,
            allow_prefill: true,
        }),
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
        softcap: None,
    };
    let slot = |tid, offset, first_op, needs_zero_fill| ArenaSlot {
        tid,
        offset,
        size: 192,
        first_op,
        last_op: 1,
        needs_zero_fill,
    };
    let plan_with = |slots: [ArenaSlot; 3]| {
        let mut arena = ArenaPlan {
            total_bytes: 512,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: slots.to_vec(),
            scratch_slots: Vec::new(),
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(plan.linear_add.contains_key(&0), "prefill pair not planned");
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    // x and dst share arena bytes: the fused Linear would write dst before reading x.
    let overlap = plan_with([
        slot(x, 0, 0, false),
        slot(out, 0, 0, false),
        slot(res, 256, 0, false),
    ]);
    assert!(overlap.linear_add.is_empty());
    assert!(!overlap.skip.contains(&1));
    // dst and residual do not overlap, but the residual needs zero-fill at op 1 (the Add).
    let zf = plan_with([
        slot(x, 0, 0, false),
        slot(out, 256, 0, false),
        slot(res, 448, 1, true),
    ]);
    assert!(zf.linear_add.is_empty());
    assert!(!zf.skip.contains(&1));
    // Disjoint slots with no zero-fill keep the fused pair.
    let kept = plan_with([
        slot(x, 0, 0, false),
        slot(out, 256, 0, false),
        slot(res, 448, 1, false),
    ]);
    assert!(kept.linear_add.contains_key(&0));
    assert!(kept.skip.contains(&1));
}

/// `unfuse_arena_aliasing_adds` drops a fused `LightningIndexer → TopkMask` when the mask slot
/// overlaps an indexer input or needs zero-fill at the absorbed `TopkMask` op, and keeps a
/// disjoint, no-zero-fill ones.
#[test]
fn unfuse_arena_aliasing_drops_indexer_mask_folds() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![2 * 2 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![2 * 2], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![2 * 3], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![2 * 6], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
        block_ratio: 1,
        pos: 4,
        select_tail: false,
    });
    let cfg = FusionCfg {
        linear_add: None,
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: MlaIndexerFolds {
            indexer_mask: true,
            ..Default::default()
        },
        softcap: None,
    };
    let slot = |tid, offset, first_op, needs_zero_fill| ArenaSlot {
        tid,
        offset,
        size: 64,
        first_op,
        last_op: 1,
        needs_zero_fill,
    };
    let plan_with = |slots: [ArenaSlot; 4]| {
        let mut arena = ArenaPlan {
            total_bytes: 1024,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: slots.to_vec(),
            scratch_slots: Vec::new(),
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(
            plan.indexer_mask.contains_key(&0),
            "indexer mask pair not planned"
        );
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    // The mask slot shares bytes with `q`, which the LightningIndexer reads.
    let overlap = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 0, 1, false),
    ]);
    assert!(overlap.indexer_mask.is_empty());
    assert!(!overlap.skip.contains(&1));
    // The mask slot needs zero-fill at op 1, the absorbed TopkMask.
    let zf = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 768, 1, true),
    ]);
    assert!(zf.indexer_mask.is_empty());
    assert!(!zf.skip.contains(&1));
    // Disjoint slots and no zero-fill keep the fused pair.
    let kept = plan_with([
        slot(q, 0, 0, false),
        slot(weights, 256, 0, false),
        slot(topk, 512, 0, false),
        slot(mask, 768, 1, false),
    ]);
    assert!(kept.indexer_mask.contains_key(&0));
    assert!(kept.skip.contains(&1));
}

/// The arena runtime's zero-fill cursor reports each `needs_zero_fill` slot once in `first_op`
/// order, and reports nothing when no slot needs zero fill.
#[test]
fn zero_fill_due_handles_empty_pending_and_multi_slot_first_op_order() {
    use infr_core::graph::{ArenaPlan, ArenaSlot};
    let plan = |slots: Vec<ArenaSlot>| ArenaPlan {
        total_bytes: 64,
        alignment: STORAGE_OFFSET_ALIGN,
        slots,
        scratch_slots: Vec::new(),
    };
    let slot = |tid: u32, first_op: usize, needs_zero_fill: bool| ArenaSlot {
        tid: TensorId(tid),
        offset: tid as usize * 16,
        size: 16,
        first_op,
        last_op: first_op + 1,
        needs_zero_fill,
    };

    // Empty pending set: no query reports a slot, whatever the op index.
    let mut rt = ArenaRuntime::new(plan(vec![slot(0, 3, false)]));
    let mut due = Vec::new();
    for op_idx in 0..=4 {
        rt.drain_zero_fill_due(op_idx, |s| due.push((op_idx, s.tid)));
    }
    assert!(
        due.is_empty(),
        "a slot without needs_zero_fill was reported"
    );

    // Multiple zero-fill slots, out of slot order: each drains once at the first op index reaching
    // its `first_op`, in `first_op` order.
    let mut rt = ArenaRuntime::new(plan(vec![
        slot(0, 5, true),
        slot(1, 1, false),
        slot(2, 2, true),
        slot(3, 0, true),
    ]));
    let mut due = Vec::new();
    for op_idx in 0..=5 {
        rt.drain_zero_fill_due(op_idx, |s| due.push((op_idx, s.tid)));
    }
    assert_eq!(
        due,
        vec![(0, TensorId(3)), (2, TensorId(2)), (5, TensorId(0))],
        "zero-fill slots must drain by first_op, once each"
    );
    // The cursor has advanced past every slot: another query reports nothing.
    rt.drain_zero_fill_due(5, |s| due.push((5, s.tid)));
    assert_eq!(due.len(), 3);
}

/// `unfuse_arena_aliasing_adds` drops a fused `LightningIndexer → TopkMask` when the mask bytes
/// overlap an arena scratch slot live at the indexer's op, and keeps it when the slot is dead or
/// disjoint.
#[test]
fn unfuse_arena_aliasing_drops_indexer_mask_over_live_scratch() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    use infr_core::graph::{ArenaPlan, ArenaSlot, ExtraScratchSlot};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![4 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![4], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![6], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![12], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
        block_ratio: 1,
        pos: 4,
        select_tail: false,
    });
    let cfg = FusionCfg {
        linear_add: None,
        kv_write: None,
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: MlaIndexerFolds {
            indexer_mask: true,
            ..Default::default()
        },
        softcap: None,
    };
    let slot = |tid, offset, first_op| ArenaSlot {
        tid,
        offset,
        size: 64,
        first_op,
        last_op: 1,
        needs_zero_fill: false,
    };
    let plan_with = |scratch: Vec<ExtraScratchSlot>| {
        let mut arena = ArenaPlan {
            total_bytes: 1024,
            alignment: STORAGE_OFFSET_ALIGN,
            slots: vec![
                slot(q, 0, 0),
                slot(weights, 256, 0),
                slot(topk, 512, 0),
                slot(mask, 768, 1),
            ],
            scratch_slots: scratch,
        };
        arena.slots.sort_by_key(|s| s.tid.0);
        let mut plan = plan_fusions(&g, &cfg);
        assert!(
            plan.indexer_mask.contains_key(&0),
            "indexer mask pair not planned"
        );
        unfuse_arena_aliasing_adds(&mut plan, &g, &arena);
        plan
    };
    let scratch = |offset, first_op, last_op| ExtraScratchSlot {
        id: 0,
        offset,
        size: 64,
        first_op,
        last_op,
    };
    let live_overlap = plan_with(vec![scratch(768, 0, 1)]);
    assert!(live_overlap.indexer_mask.is_empty());
    assert!(!live_overlap.skip.contains(&1));
    let dead_overlap = plan_with(vec![scratch(768, 2, 2)]);
    assert!(dead_overlap.indexer_mask.contains_key(&0));
    let disjoint = plan_with(vec![scratch(896, 0, 1)]);
    assert!(disjoint.indexer_mask.contains_key(&0));
}

/// A fused indexer mask stretches the `lidx_scores` arena scratch through the absorbed `TopkMask`
/// op so the arena keeps the mask slot disjoint from it.
#[test]
fn fused_indexer_mask_stretches_lidx_scratch_through_the_absorbed_topk_mask() {
    use infr_core::fusion::{FusionCfg, MlaIndexerFolds, plan_fusions};
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![2 * 2 * 8], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![8 * 8], DType::F16));
    let weights = g.input(TensorDesc::new(vec![2 * 2], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![2 * 3], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![2 * 6], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: 2,
        kv_len: 6,
        n_head: 2,
        head_dim: 8,
        top_k: 3,
        scale: 0.5,
        pos: 4,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: 2,
        kv_len: 6,
        top_k: 3,
        block_ratio: 1,
        pos: 4,
        select_tail: false,
    });
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning::default();
    let caps = nc_caps(true);
    let env = arena_scratch::ArenaScratchEnv {
        caps: &caps,
        vk: &cfg.kernels.vulkan,
        tuning: &tuning,
        max_shared: 65536,
        max_x: 65535,
        i8_coopmat_ready: false,
        i8cm_kq_ready: false,
        rmsnorm_q8_ok: true,
        rmsnorm_wide_q8_ok: true,
        rmsnorm_gate_q8_ok: true,
        add_rmsnorm_q8_ok: true,
        add_rmsnorm_wide_q8_ok: true,
        hadamard_q8_ok: true,
        hadamard_narrow_q8_ok: true,
        hadamard_s512_q8_ok: true,
        hadamard_s1024_q8_ok: true,
        deltanet_q8_ok: true,
        deltanet_q8_512_ok: true,
    };
    let fusion = plan_fusions(
        &g,
        &FusionCfg {
            linear_add: None,
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds {
                indexer_mask: true,
                ..Default::default()
            },
            softcap: None,
        },
    );
    assert!(fusion.indexer_mask.contains_key(&0));
    let exl3 = exl3_linear::Exl3Folds::plan(
        &g,
        env.tuning.exl3_mmv_fuse_had,
        env.vk.fuse_add,
        &HashMap::new(),
    );
    let fused = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3,
        &HashMap::new(),
        &HashMap::new(),
        &fusion.indexer_mask,
        &fusion.skip,
        false,
        |_| false,
        |_| false,
    );
    assert_eq!(fused.extra.len(), 1);
    assert_eq!((fused.extra[0].first_op, fused.extra[0].last_op), (0, 1));
    let unfused = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3,
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &std::collections::HashSet::new(),
        false,
        |_| false,
        |_| false,
    );
    assert_eq!(unfused.extra.len(), 1);
    assert_eq!(
        (unfused.extra[0].first_op, unfused.extra[0].last_op),
        (0, 0)
    );
}

/// The MTP head's FFN block (`resid + sub -> layer_out`): its down `Linear` absorbs the residual
/// `Add`, so it writes `layer_out` one op before the arena books it from, while its own scratch
/// ends with it. The two must not share bytes.
#[test]
fn a_fused_linear_add_keeps_its_scratch_off_the_adds_output() {
    use infr_core::fusion::{FusionCfg, LinearAddCfg, MlaIndexerFolds, plan_fusions};
    const NE: usize = 256;
    const NFF: usize = 1024;

    // `ReluSquared` never quantizes for its consumer, so the down `Linear` books its own scratch
    // at the fused dispatch. After a `Silu` the `GatedAct` books that scratch over its own op and
    // the `Linear`, which stops short of the `Add` too, but first fit happens to place it off the
    // `Add`'s output, so such an arm cannot show the overlap.
    for (rows, coopmat) in [(1, false), (512, false), (512, true)] {
        let activation = Activation::ReluSquared;
        let mut g = Graph::new();
        let act = |g: &mut Graph, n| g.internal(TensorDesc::new(vec![rows, n], DType::F32));
        let resid = act(&mut g, NE);
        let hn = act(&mut g, NE);
        let gate = act(&mut g, NFF);
        let up = act(&mut g, NFF);
        let actbuf = act(&mut g, NFF);
        let sub = act(&mut g, NE);
        let layer_out = act(&mut g, NE);
        let input = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
        let out = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
        let w_norm = g.weight(TensorDesc::new(vec![NE], DType::F32));
        let w_gate = g.weight(TensorDesc::new(vec![NFF, NE], DType::Q4K));
        let w_up = g.weight(TensorDesc::new(vec![NFF, NE], DType::Q4K));
        let w_down = g.weight(TensorDesc::new(vec![NE, NFF], DType::Q4K));
        let (rows_u, ne, nff) = (rows as u32, NE as u32, NFF as u32);
        let norm = |x, dst| Op::RmsNorm {
            x,
            weight: w_norm,
            dst,
            rows: rows_u,
            dim: ne,
            eps: 1e-5,
        };
        let linear = |x, weight, dst, in_f, out_f| Op::Linear {
            x,
            weight,
            dst,
            m: rows_u,
            in_f,
            out_f,
            w_off: 0,
        };
        g.push(Op::Add {
            a: input,
            b: input,
            dst: resid,
            n: rows_u * ne,
        });
        g.push(norm(resid, hn));
        g.push(linear(hn, w_gate, gate, ne, nff));
        g.push(linear(hn, w_up, up, ne, nff));
        g.push(Op::GatedAct {
            gate,
            up,
            dst: actbuf,
            rows: rows_u,
            nff,
            act: activation,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        g.push(linear(actbuf, w_down, sub, nff, ne));
        g.push(Op::Add {
            a: resid,
            b: sub,
            dst: layer_out,
            n: rows_u * ne,
        });
        g.push(norm(layer_out, out));

        let fusion = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: Some(LinearAddCfg {
                    weight_ok: &|_| true,
                    enabled: true,
                    allow_prefill: true,
                }),
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        );
        assert_eq!(fusion.linear_add.get(&5), Some(&(resid, layer_out)));

        let mut caps = nc_caps(true);
        caps.coopmat_f16 = coopmat.then_some((16, 16, 16));
        let cfg = crate::test_config();
        let tuning = crate::tuning::Tuning {
            mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
            mmv_mw_min_elems: 0,
            mmv_mrow_enabled: false,
            gemm_mmq: true,
            gemm_mmq_fallback: true,
            // Quantized weights reach the warp GEMM, and its `lin_a16`, only with this on.
            gemm_quant_coopmat: coopmat,
            gemm_warp_enabled: true,
            rmsnorm_fuse_q8: true,
            rmsnorm_fuse_q8_max_dim: 4096,
            rmsnorm_fuse_q8_max_rows: usize::MAX,
            rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
            ..Default::default()
        };
        let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
        let extra = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &HashMap::new(),
            ),
            &fusion.linear_add,
            &HashMap::new(),
            &HashMap::new(),
            &fusion.skip,
            false,
            |_| false,
            |_| false,
        );
        assert_eq!(
            coopmat,
            extra.planned.keys().any(|k| k.0 == 5 && k.1 == "lin_a16"),
        );
        let extra = extra.extra;
        let arena = infr_core::graph::plan_arena_with_scratch(
            &g,
            STORAGE_OFFSET_ALIGN,
            |desc| alloc_scratch_bytes(desc).unwrap().next_multiple_of(4),
            &extra,
        );
        assert!(
            arena
                .scratch_slots
                .iter()
                .any(|s| s.first_op <= 5 && s.last_op >= 5),
            "rows {rows} coopmat {coopmat}: no scratch is live at the fused dispatch, so nothing is checked"
        );
        assert_eq!(arena.verify_no_overlaps(), Ok(()));
        assert_eq!(
            arena.verify_absorbed_writes(&g, &fusion.skip),
            Ok(()),
            "rows {rows} coopmat {coopmat}"
        );
    }
}

/// The planner holds a fused `Add` + `RmsNorm` to the same width limit as a lone norm: a row past
/// `rmsnorm.fuse_q8_max_dim` is quantized from `rmsnorm.fuse_q8_wide_min_rows` rows on.
#[test]
fn a_wide_add_rms_norm_plans_q8_from_the_row_limit() {
    const DIM: usize = 2048;
    const OUT_F: usize = 256;

    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        mmv_mrow_enabled: true,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mrow_min_m: 2,
        mmv_mrow_narrow_max_m: 8,
        mmv_mrow_max_m: 16,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        rmsnorm_wide: true,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 1024,
        rmsnorm_fuse_q8_max_rows: usize::MAX,
        rmsnorm_fuse_q8_wide_min_rows: 4,
        ..Default::default()
    };
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = cpu_q8_env(&caps, &cfg.kernels.vulkan, &tuning);
    for (rows, planned) in [(2usize, false), (4, true)] {
        let mut g = Graph::new();
        let a = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let b = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let residual = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
        let w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
        let wq = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![rows, OUT_F], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: residual,
            n: (rows * DIM) as u32,
        });
        g.push(Op::RmsNorm {
            x: residual,
            weight: w,
            dst,
            rows: rows as u32,
            dim: DIM as u32,
            eps: 1e-6,
        });
        g.push(Op::Linear {
            x: dst,
            weight: wq,
            dst: out,
            m: rows as u32,
            in_f: DIM as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        let fused = HashMap::from([(0usize, 1usize)]);
        let skip = std::collections::HashSet::from([1usize]);
        let plan = arena_scratch::collect_extra_scratch_with(
            env,
            &g,
            &exl3_linear::Exl3Folds::plan(
                &g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                &fused,
            ),
            &HashMap::new(),
            &fused,
            &HashMap::new(),
            &skip,
            false,
            |_| false,
            |_| false,
        );
        let at_add = plan
            .planned
            .keys()
            .any(|&(op, tag, _)| op == 0 && tag.starts_with("mmv"));
        assert_eq!(at_add, planned, "rows {rows}");
    }
}
