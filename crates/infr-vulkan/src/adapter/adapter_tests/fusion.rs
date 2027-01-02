//! Fusion-plan preconditions, arena-aliasing unfusing and GPU parity for the fused `Add + RmsNorm`
//! and `MoeFfn + Add` paths.

use super::quant_blocks::{deq_q8, q4k, q8_0};
use super::*;
use infr_core::graph::{ArenaPlan, ArenaSlot, TensorKind};
use std::sync::Arc;

fn slot(tid: TensorId, offset: usize, size: usize, first_op: usize, last_op: usize) -> ArenaSlot {
    ArenaSlot {
        tid,
        offset,
        size,
        first_op,
        last_op,
        needs_zero_fill: false,
    }
}

fn arena_with(slots: Vec<ArenaSlot>) -> ArenaPlan {
    ArenaPlan {
        total_bytes: 32,
        alignment: 16,
        slots,
        scratch_slots: Vec::new(),
    }
}

#[test]
fn arena_overlap_unfuses_add_rms_norm() {
    let mut g = Graph::new();
    let a = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
    let b = g.input(TensorDesc::new(vec![1, 4], DType::F32));
    let w = g.weight(TensorDesc::new(vec![4], DType::F32));
    let add_dst = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
    let norm_dst = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
    g.push(Op::Add {
        a,
        b,
        dst: add_dst,
        n: 4,
    });
    g.push(Op::RmsNorm {
        x: add_dst,
        weight: w,
        dst: norm_dst,
        rows: 1,
        dim: 4,
        eps: 1e-6,
    });
    let base = || {
        infr_core::fusion::plan_fusions(
            &g,
            &infr_core::fusion::FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: true,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    };
    // Aligned to `a`'s slot: the fused kernel would write `norm_dst` while reading `a`.
    let overlapping = arena_with(vec![
        slot(a, 0, 16, 0, 0),
        slot(add_dst, 16, 16, 0, 1),
        slot(norm_dst, 0, 16, 1, 1),
    ]);
    let mut plan = base();
    assert_eq!(plan.add_rms_norm.get(&0), Some(&1));
    unfuse_arena_aliasing_adds(&mut plan, &g, &overlapping);
    assert!(plan.add_rms_norm.is_empty());
    assert!(!plan.skip.contains(&1));

    // Disjoint slots keep the fusion.
    let disjoint = arena_with(vec![
        slot(a, 0, 16, 0, 0),
        slot(add_dst, 16, 16, 0, 1),
        slot(norm_dst, 32, 16, 1, 1),
    ]);
    let mut plan = base();
    unfuse_arena_aliasing_adds(&mut plan, &g, &disjoint);
    assert_eq!(plan.add_rms_norm.get(&0), Some(&1));
    assert!(plan.skip.contains(&1));

    // A `norm_dst` whose zero-fill lands at the absorbed RmsNorm (`op_idx + 1`) is written one op
    // earlier by the fused kernel, before the scheduled zero-fill.
    let mut zf_slots = vec![
        slot(a, 0, 16, 0, 0),
        slot(add_dst, 16, 16, 0, 1),
        slot(norm_dst, 32, 16, 1, 1),
    ];
    zf_slots[2].needs_zero_fill = true;
    let mut plan = base();
    unfuse_arena_aliasing_adds(&mut plan, &g, &arena_with(zf_slots));
    assert!(plan.add_rms_norm.is_empty());
    assert!(!plan.skip.contains(&1));
}

fn moe_graph_for_arena() -> (Graph, TensorId, TensorId, TensorId) {
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let x = g.internal(TensorDesc::new(vec![1, 8], DType::F32));
    let router = g.weight(TensorDesc::new(vec![2, 8], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
    let moe_dst = g.internal(TensorDesc::new(vec![1, 8], DType::F32));
    let residual = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let add_dst = g.internal(TensorDesc::new(vec![1, 8], DType::F32));
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: x,
        dst_off: 0,
        n: 8,
    });
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: gate,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: moe_dst,
        ne: 8,
        n_expert: 2,
        n_used: 1,
        n_ff_exp: 8,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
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
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    g.push(Op::Add {
        a: moe_dst,
        b: residual,
        dst: add_dst,
        n: 8,
    });
    (g, x, moe_dst, add_dst)
}

#[test]
fn arena_overlap_unfuses_moe_add_and_zero_fill_blocks() {
    let (g, x, moe_dst, add_dst) = moe_graph_for_arena();
    let plan_cfg = || {
        infr_core::fusion::plan_fusions(
            &g,
            &infr_core::fusion::FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: true,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    };
    assert_eq!(plan_cfg().moe_add.get(&1), Some(&(TensorId(6), add_dst)));

    // `add_dst` reuses `x`'s slot (x's last use is the MoE op): the fused epilogue would overwrite
    // the MoE input while reading it.
    let overlap = arena_with(vec![
        slot(x, 0, 32, 0, 1),
        slot(moe_dst, 32, 32, 1, 2),
        slot(add_dst, 0, 32, 2, 2),
    ]);
    let mut plan = plan_cfg();
    unfuse_arena_aliasing_adds(&mut plan, &g, &overlap);
    assert!(plan.moe_add.is_empty());
    assert!(!plan.skip.contains(&2));

    // A residual whose zero-fill lands at the absorbed Add's op is read too early fused.
    let mut g2 = g.clone();
    let residual = g2.op_add_residual();
    let mut slots = vec![
        slot(x, 0, 32, 0, 1),
        slot(moe_dst, 32, 32, 1, 2),
        slot(add_dst, 64, 32, 2, 2),
        ArenaSlot {
            tid: residual,
            offset: 96,
            size: 32,
            first_op: 2,
            last_op: 2,
            needs_zero_fill: true,
        },
    ];
    slots.sort_by_key(|s| s.tid.0);
    let plan_cfg2 = || {
        infr_core::fusion::plan_fusions(
            &g2,
            &infr_core::fusion::FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: true,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    };
    assert!(plan_cfg2().moe_add.contains_key(&1));
    let mut plan = plan_cfg2();
    unfuse_arena_aliasing_adds(&mut plan, &g2, &arena_with(slots));
    assert!(plan.moe_add.is_empty());
    assert!(!plan.skip.contains(&2));
}

trait GraphTestExt {
    fn op_add_residual(&mut self) -> TensorId;
}

impl GraphTestExt for Graph {
    fn op_add_residual(&mut self) -> TensorId {
        // The residual operand the `Op::Add` in `moe_graph_for_arena` names.
        self.ops
            .iter()
            .find_map(|op| match op {
                Op::Add { b, .. } => Some(*b),
                _ => None,
            })
            .expect("an Add op")
    }
}

pub(super) fn scratch_env<'a>(
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
) -> arena_scratch::ArenaScratchEnv<'a> {
    arena_scratch::ArenaScratchEnv {
        caps,
        vk,
        tuning,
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
    }
}

#[test]
fn add_rms_norm_q8_scratch_spans_the_fused_pair_and_its_linear_consumer() {
    const DIM: usize = 256;
    const OUT_F: usize = 256;
    let mut g = Graph::new();
    let a = g.input(TensorDesc::new(vec![1, DIM], DType::F32));
    let b = g.input(TensorDesc::new(vec![1, DIM], DType::F32));
    let w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
    let res = g.internal(TensorDesc::new(vec![1, DIM], DType::F32));
    let norm = g.internal(TensorDesc::new(vec![1, DIM], DType::F32));
    let wq = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
    let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));
    g.push(Op::Add {
        a,
        b,
        dst: res,
        n: DIM as u32,
    });
    g.push(Op::RmsNorm {
        x: res,
        weight: w,
        dst: norm,
        rows: 1,
        dim: DIM as u32,
        eps: 1e-6,
    });
    g.push(Op::Linear {
        x: norm,
        weight: wq,
        dst: out,
        m: 1,
        in_f: DIM as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });

    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 4096,
        rmsnorm_fuse_q8_max_rows: usize::MAX,
        rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
        ..Default::default()
    };
    let env = scratch_env(&caps, &cfg.kernels.vulkan, &tuning);
    let fused = HashMap::from([(0usize, 1usize)]);
    let skip = std::collections::HashSet::from([1usize]);
    let plan = arena_scratch::collect_extra_scratch_with(
        env,
        &g,
        &exl3_linear::Exl3Folds::plan(&g, env.tuning.exl3_mmv_fuse_had, env.vk.fuse_add, &fused),
        &HashMap::new(),
        &fused,
        &HashMap::new(),
        &skip,
        false,
        |_| false,
        |_| false,
    );
    assert_eq!(
        plan.extra.len(),
        3,
        "expected one Q8 triplet for the fused add_rmsnorm producer"
    );
    for e in &plan.extra {
        assert_eq!(
            (e.first_op, e.last_op),
            (0, 2),
            "Q8 scratch {:?} must span the fused Add (0) through the Linear consumer (2)",
            e
        );
    }
    // The unfused graph plans the same triplet at the RmsNorm (op 1) instead of the Add (op 0).
    let plan_unfused = arena_scratch::collect_extra_scratch_with(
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
    assert_eq!(plan_unfused.extra.len(), 3);
    for e in &plan_unfused.extra {
        assert_eq!((e.first_op, e.last_op), (1, 2));
    }
}

/// `shard_ok` in the Q8-producer planner gates aliasing only at `rows == 1`: the sharded wide
/// decode build is unsafe when an output aliases an input past `dim = 1024`, while `rows > 1`
/// always runs the unsharded single-workgroup 256-thread kernel, which is race-free in place.
#[test]
fn q8_producer_aliasing_gate_applies_only_at_rows_one() {
    const DIM: usize = 4096;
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
        rmsnorm_fuse_q8_max_dim: 4096,
        rmsnorm_fuse_q8_max_rows: usize::MAX,
        rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
        ..Default::default()
    };
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let env = scratch_env(&caps, &cfg.kernels.vulkan, &tuning);
    let collect = |g: &Graph,
                   fused_add_rms_norm: &HashMap<usize, usize>,
                   skip: &std::collections::HashSet<usize>| {
        arena_scratch::collect_extra_scratch_with(
            env,
            g,
            &exl3_linear::Exl3Folds::plan(
                g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                fused_add_rms_norm,
            ),
            &HashMap::new(),
            fused_add_rms_norm,
            &HashMap::new(),
            skip,
            false,
            |_| false,
            |_| false,
        )
    };
    let producer_planned = |plan: &arena_scratch::ExtraScratchPlan, op: usize| {
        plan.planned
            .keys()
            .any(|&(op_idx, tag, _)| op_idx == op && tag.starts_with("mmv"))
    };

    for rows in [1usize, 2] {
        for in_place in [true, false] {
            let mut g = Graph::new();
            let x = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
            let dst = if in_place {
                x
            } else {
                g.internal(TensorDesc::new(vec![rows, DIM], DType::F32))
            };
            let w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
            let wq = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
            let out = g.output(TensorDesc::new(vec![rows, OUT_F], DType::F32));
            g.push(Op::RmsNorm {
                x,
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
            let plan = collect(&g, &HashMap::new(), &std::collections::HashSet::new());
            let fused = producer_planned(&plan, 0);
            let tag = format!("RmsNorm rows={rows} in_place={in_place}");
            assert_eq!(
                fused,
                rows > 1 || !in_place,
                "{tag}: Q8 producer fused {fused}"
            );
        }
    }

    for rows in [1usize, 2] {
        for in_place in [true, false] {
            let mut g = Graph::new();
            let a = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
            let b = g.input(TensorDesc::new(vec![rows, DIM], DType::F32));
            let res = if in_place {
                a
            } else {
                g.internal(TensorDesc::new(vec![rows, DIM], DType::F32))
            };
            let w = g.weight(TensorDesc::new(vec![DIM], DType::F32));
            let norm = g.internal(TensorDesc::new(vec![rows, DIM], DType::F32));
            let wq = g.weight(TensorDesc::new(vec![OUT_F, DIM], DType::Q4K));
            let out = g.output(TensorDesc::new(vec![rows, OUT_F], DType::F32));
            g.push(Op::Add {
                a,
                b,
                dst: res,
                n: (rows * DIM) as u32,
            });
            g.push(Op::RmsNorm {
                x: res,
                weight: w,
                dst: norm,
                rows: rows as u32,
                dim: DIM as u32,
                eps: 1e-6,
            });
            g.push(Op::Linear {
                x: norm,
                weight: wq,
                dst: out,
                m: rows as u32,
                in_f: DIM as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            let fused_map = HashMap::from([(0usize, 1usize)]);
            let skip = std::collections::HashSet::from([1usize]);
            let plan = collect(&g, &fused_map, &skip);
            let fused = producer_planned(&plan, 0);
            let tag = format!("Add+RmsNorm rows={rows} in_place={in_place}");
            assert_eq!(
                fused,
                rows > 1 || !in_place,
                "{tag}: Q8 producer fused {fused}"
            );
        }
    }
}

/// At `rows == 1`, `rmsnorm_q8` and `add_rmsnorm_q8` skip Q8 fusion between `256` and
/// `rmsnorm.wide_min_dim` (where the recorder dispatches the looping 256-thread build) and fuse
/// from `rmsnorm.wide_min_dim` on when the wide Q8 kernel is admitted.
#[test]
fn q8_producer_single_row_gates_wide_build_on_wide_min_dim() {
    const OUT_F: usize = 256;

    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        mmv_mw_min_elems: 0,
        rmsnorm_wide: true,
        rmsnorm_wide_min_dim: 2048,
        rmsnorm_fuse_q8: true,
        rmsnorm_fuse_q8_max_dim: 4096,
        rmsnorm_fuse_q8_max_rows: usize::MAX,
        rmsnorm_fuse_q8_wide_min_rows: crate::tuning::DEFAULT_RMSNORM_FUSE_Q8_WIDE_MIN_ROWS,
        ..Default::default()
    };
    let caps = nc_caps(true);
    let cfg = crate::test_config();
    let collect = |env: arena_scratch::ArenaScratchEnv<'_>,
                   g: &Graph,
                   fused_add_rms_norm: &HashMap<usize, usize>,
                   skip: &std::collections::HashSet<usize>| {
        arena_scratch::collect_extra_scratch_with(
            env,
            g,
            &exl3_linear::Exl3Folds::plan(
                g,
                env.tuning.exl3_mmv_fuse_had,
                env.vk.fuse_add,
                fused_add_rms_norm,
            ),
            &HashMap::new(),
            fused_add_rms_norm,
            &HashMap::new(),
            skip,
            false,
            |_| false,
            |_| false,
        )
    };
    let producer_planned = |plan: &arena_scratch::ExtraScratchPlan, op: usize| {
        plan.planned
            .keys()
            .any(|&(op_idx, tag, _)| op_idx == op && tag.starts_with("mmv"))
    };

    for (dim, wide_ok, want_fused) in [
        (256usize, true, true),
        (512, true, false),
        (1024, true, false),
        (2048, true, true),
        (2048, false, false),
    ] {
        let mut env = scratch_env(&caps, &cfg.kernels.vulkan, &tuning);
        env.rmsnorm_wide_q8_ok = wide_ok;
        env.add_rmsnorm_wide_q8_ok = wide_ok;

        // 1. Standalone Op::RmsNorm -> Op::Linear
        {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![1, dim], DType::F32));
            let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![1, dim], DType::F32));
            let wq = g.weight(TensorDesc::new(vec![OUT_F, dim], DType::Q4K));
            let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows: 1,
                dim: dim as u32,
                eps: 1e-6,
            });
            g.push(Op::Linear {
                x: dst,
                weight: wq,
                dst: out,
                m: 1,
                in_f: dim as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            let plan = collect(env, &g, &HashMap::new(), &std::collections::HashSet::new());
            assert_eq!(
                producer_planned(&plan, 0),
                want_fused,
                "RmsNorm rows=1 dim={dim} wide_ok={wide_ok}"
            );
            assert_eq!(
                arena_scratch::rmsnorm_q8_kernel_ok(
                    &tuning,
                    1,
                    dim,
                    env.rmsnorm_q8_ok,
                    env.rmsnorm_wide_q8_ok
                ),
                want_fused,
                "rmsnorm_q8_kernel_ok mismatch at dim={dim} wide_ok={wide_ok}"
            );
        }

        // 2. Fused Op::Add + Op::RmsNorm -> Op::Linear
        {
            let mut g = Graph::new();
            let a = g.input(TensorDesc::new(vec![1, dim], DType::F32));
            let b = g.input(TensorDesc::new(vec![1, dim], DType::F32));
            let res = g.internal(TensorDesc::new(vec![1, dim], DType::F32));
            let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
            let norm = g.internal(TensorDesc::new(vec![1, dim], DType::F32));
            let wq = g.weight(TensorDesc::new(vec![OUT_F, dim], DType::Q4K));
            let out = g.output(TensorDesc::new(vec![1, OUT_F], DType::F32));
            g.push(Op::Add {
                a,
                b,
                dst: res,
                n: dim as u32,
            });
            g.push(Op::RmsNorm {
                x: res,
                weight: w,
                dst: norm,
                rows: 1,
                dim: dim as u32,
                eps: 1e-6,
            });
            g.push(Op::Linear {
                x: norm,
                weight: wq,
                dst: out,
                m: 1,
                in_f: dim as u32,
                out_f: OUT_F as u32,
                w_off: 0,
            });
            let fused_map = HashMap::from([(0usize, 1usize)]);
            let skip = std::collections::HashSet::from([1usize]);
            let plan = collect(env, &g, &fused_map, &skip);
            assert_eq!(
                producer_planned(&plan, 0),
                want_fused,
                "Add+RmsNorm rows=1 dim={dim} wide_ok={wide_ok}"
            );
            assert_eq!(
                arena_scratch::rmsnorm_q8_kernel_ok(
                    &tuning,
                    1,
                    dim,
                    env.add_rmsnorm_q8_ok,
                    env.add_rmsnorm_wide_q8_ok
                ),
                want_fused,
                "add_rmsnorm_q8_kernel_ok mismatch at dim={dim} wide_ok={wide_ok}"
            );
        }
    }
}

// ─── GPU parity ────────────────────────────────────────────────────────────────────────────────

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn seeded(n: usize, salt: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.017 + salt).sin() * 0.7 + 0.05)
        .collect()
}

fn download_bits(be: &VulkanBackend, buf: &dyn Buffer) -> Vec<u32> {
    let mut bytes = vec![0u8; buf.len_bytes()];
    be.download(buf, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn run_outputs(
    be: &VulkanBackend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    outputs: &[(TensorId, usize)],
) -> Vec<Vec<u32>> {
    let plan = be.compile(g).unwrap();
    let mut bind = Bindings::new();
    let mut inputs: Vec<Box<dyn Buffer>> = Vec::new();
    for (id, bytes) in bound {
        let usage = match g.tensors[id.0 as usize].kind {
            TensorKind::Weight => BufferUsage::Weights,
            _ => BufferUsage::Activations,
        };
        let b = be.alloc(bytes.len().max(4), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        inputs.push(b);
    }
    for (i, &(id, _)) in bound.iter().enumerate() {
        bind.bind(id, inputs[i].as_ref());
    }
    let mut outs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for &(id, _) in outputs {
        let n = g.desc(id).numel();
        let b = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        outs.push((id, b));
    }
    for (id, b) in &outs {
        bind.bind(*id, b.as_ref());
    }
    be.execute(plan.as_ref(), &bind).unwrap();
    outs.iter()
        .map(|(_, b)| download_bits(be, b.as_ref()))
        .collect()
}

fn add_rmsnorm_graph(rows: usize, dim: usize, q8: bool, unfused: bool) -> (Graph, Vec<TensorId>) {
    const OUT_F: usize = 256;
    let mut g = Graph::new();
    let a = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let b = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let res = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    let norm = if q8 {
        g.internal(TensorDesc::new(vec![rows, dim], DType::F32))
    } else {
        g.output(TensorDesc::new(vec![rows, dim], DType::F32))
    };
    g.push(Op::Add {
        a,
        b,
        dst: res,
        n: (rows * dim) as u32,
    });
    let norm_x = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![rows, dim], DType::F32));
        g.push(Op::Copy {
            src: res,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: (rows * dim) as u32,
        });
        tmp
    } else {
        res
    };
    g.push(Op::RmsNorm {
        x: norm_x,
        weight: w,
        dst: norm,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    let mut outputs = vec![res];
    if q8 {
        let wq = g.weight(TensorDesc::new(vec![OUT_F, dim], DType::Q4K));
        let out = g.output(TensorDesc::new(vec![rows, OUT_F], DType::F32));
        g.push(Op::Linear {
            x: norm,
            weight: wq,
            dst: out,
            m: rows as u32,
            in_f: dim as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        outputs.push(out);
    } else {
        outputs.push(norm);
    }
    (g, outputs)
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn add_rms_norm_graph_matches_unfused_path() {
    let Some(be_fused) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(crate::test_config())))
    else {
        return;
    };
    let be_ref =
        VulkanBackend::new_with(Arc::new(crate::test_config())).expect("the GPU opened above");
    let (dim, out_f) = (256usize, 256usize);
    let w = seeded(dim, 0.3);
    let wq = q4k(&seeded(out_f * dim, 0.7));
    for (rows, q8) in [(1usize, false), (4, false), (1, true), (4, true)] {
        let a = seeded(rows * dim, 0.11);
        let b = seeded(rows * dim, 0.23);
        let (g_fused, outs_fused) = add_rmsnorm_graph(rows, dim, q8, false);
        let (g_ref, outs_ref) = add_rmsnorm_graph(rows, dim, q8, true);
        let mut bound_f = vec![
            (TensorId(0), f32_bytes(&a)),
            (TensorId(1), f32_bytes(&b)),
            (TensorId(2), f32_bytes(&w)),
        ];
        let mut bound_r = bound_f.clone();
        if q8 {
            // Weight tensor ids follow `a`, `b`, `w`, `res` (+`tmp`/`norm`); find by kind/dtype.
            let wq_f = g_fused
                .tensors
                .iter()
                .position(|t| t.desc.dtype == DType::Q4K)
                .unwrap();
            let wq_r = g_ref
                .tensors
                .iter()
                .position(|t| t.desc.dtype == DType::Q4K)
                .unwrap();
            bound_f.push((TensorId(wq_f as u32), wq.clone()));
            bound_r.push((TensorId(wq_r as u32), wq.clone()));
        }
        let ref_names = outs_ref
            .iter()
            .map(|id| (*id, g_ref.desc(*id).numel()))
            .collect::<Vec<_>>();
        let fused_outputs = outs_fused
            .iter()
            .map(|&id| (id, g_fused.desc(id).numel()))
            .collect::<Vec<_>>();
        let got_f = run_outputs(&be_fused, &g_fused, &bound_f, &fused_outputs);
        let got_r = run_outputs(&be_ref, &g_ref, &bound_r, &ref_names);
        assert_eq!(
            got_f, got_r,
            "fused add_rmsnorm (rows={rows}, q8={q8}) differs from add (+ copy) + rmsnorm"
        );
    }
    let fused_names = be_fused.built_kernel_names();
    assert!(
        fused_names
            .iter()
            .any(|k| *k == "add_rmsnorm" || *k == "add_rmsnorm_q8"),
        "the fused graph did not dispatch add_rmsnorm: {fused_names:?}"
    );
    let ref_names = be_ref.built_kernel_names();
    assert!(
        !ref_names.iter().any(|k| k.starts_with("add_rmsnorm")),
        "the unfused graph run built add_rmsnorm: {ref_names:?}"
    );
}

fn moe_add_graph(rows: usize, unfused: bool, dst_is_a: bool) -> (Graph, Vec<TensorId>) {
    const NE: usize = 256;
    const N_EXPERT: usize = 4;
    const N_USED: usize = 2;
    const NFF: usize = 256;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
    let router = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q4K));
    let moe_dst = g.internal(TensorDesc::new(vec![rows, NE], DType::F32));
    let residual = g.input(TensorDesc::new(vec![rows, NE], DType::F32));
    let out = g.output(TensorDesc::new(vec![rows, NE], DType::F32));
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
        swiglu_clamp: None,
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
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    let add_a = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![rows, NE], DType::F32));
        g.push(Op::Copy {
            src: moe_dst,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: (rows * NE) as u32,
        });
        tmp
    } else {
        moe_dst
    };
    let (a, b) = if dst_is_a {
        (add_a, residual)
    } else {
        (residual, add_a)
    };
    g.push(Op::Add {
        a,
        b,
        dst: out,
        n: (rows * NE) as u32,
    });
    (g, vec![out])
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_add_fusion_matches_unfused_path_small_m_and_batched() {
    let Some(be_fused) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(crate::test_config())))
    else {
        return;
    };
    let be_ref =
        VulkanBackend::new_with(Arc::new(crate::test_config())).expect("the GPU opened above");
    let (ne, n_expert, nff) = (256usize, 4usize, 256usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32| {
        q4k(&(0..n_expert * nff * ne)
            .map(|i| f(i, s) * 0.3)
            .collect::<Vec<_>>())
    };
    let (gq, uq, dq) = (bank(0.017), bank(0.023), bank(0.029));
    let has_dot = be_fused.caps().i8_dot;
    let shapes: Vec<(usize, bool)> = std::iter::once((1usize, true))
        .chain(has_dot.then_some((16usize, false)))
        .collect();
    for (rows, is_small_m) in shapes {
        for dst_is_a in [true, false] {
            let x = (0..rows * ne)
                .map(|i| f(i, 0.11) * 0.1 + 0.05)
                .collect::<Vec<_>>();
            let residual = (0..rows * ne)
                .map(|i| f(i, 0.31) * 0.2 - 0.03)
                .collect::<Vec<_>>();
            let (g_fused, outs_fused) = moe_add_graph(rows, false, dst_is_a);
            let (g_ref, outs_ref) = moe_add_graph(rows, true, dst_is_a);
            let bound = vec![
                (TensorId(0), f32_bytes(&x)),
                (TensorId(1), f32_bytes(&router)),
                (TensorId(2), gq.clone()),
                (TensorId(3), uq.clone()),
                (TensorId(4), dq.clone()),
                (TensorId(6), f32_bytes(&residual)),
            ];
            let out_f = outs_fused[0];
            let out_r = outs_ref[0];
            let got_f = run_outputs(
                &be_fused,
                &g_fused,
                &bound,
                &[(out_f, g_fused.desc(out_f).numel())],
            );
            let got_r = run_outputs(
                &be_ref,
                &g_ref,
                &bound,
                &[(out_r, g_ref.desc(out_r).numel())],
            );
            assert_eq!(
                got_f, got_r,
                "MoeFfn + Add fused (rows={rows}, small_m={is_small_m}, dst_is_a={dst_is_a}) differs from the unfused path"
            );
        }
    }
    let fused_names = be_fused.built_kernel_names();
    assert!(
        fused_names.contains(&"moe_accumulate_res"),
        "small-m fused MoE did not build moe_accumulate_res: {fused_names:?}"
    );
    if has_dot {
        assert!(
            fused_names.contains(&"moe_scatter_reduce_res"),
            "batched fused MoE did not build moe_scatter_reduce_res: {fused_names:?}"
        );
    }
    let ref_names = be_ref.built_kernel_names();
    assert!(
        !ref_names.iter().any(|k| k.ends_with("_res")),
        "unfused MoE + Add built a residual epilogue kernel: {ref_names:?}"
    );
}

/// A `Linear(dst = logits)` followed by `Softcap(x = logits, dst = logits)` folds into the n128
/// A_GLOBAL warp tile's `-DSOFTCAP` epilogue: one `native_gemm_warp_q8_0_n128_ag_softcap`
/// dispatch and no standalone `softcap`, its output softcapped in place
/// (`cap · tanh(y / cap)`) and matching the split pair and an f64 reference; with
/// `INFR_FUSE_SOFTCAP=0` the pair runs as two dispatches and writes the same values.
#[test]
#[ignore = "requires a Vulkan GPU with f16 cooperative matrix"]
fn a_softcapped_linear_folds_its_softcap_into_the_warp_epilogue() {
    use infr_core::graph::Op;
    const M: usize = 64;
    const IN_F: usize = 128;
    const OUT_F: usize = 128;
    const CAP: f32 = 30.0;
    let open = |fuse: bool| {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.fuse_softcap = fuse;
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
    };
    let Some(be) = open(true) else {
        return;
    };
    if !be.caps().f16_coopmat() {
        infr_testkit::note_skip(&"this device has no f16 cooperative matrix");
        return;
    }
    let Some(be_split) = open(false) else {
        return;
    };
    let x: Vec<f32> = (0..M * IN_F)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w: Vec<f32> = (0..OUT_F * IN_F)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let wq = q8_0(&w);
    let deq = deq_q8(&wq);
    let gemm = infr_testkit::ref_linear(&x, &deq, M, IN_F, OUT_F);
    let want: Vec<f64> = gemm
        .iter()
        .map(|&v| f64::from(CAP) * (f64::from(v) / f64::from(CAP)).tanh())
        .collect();
    let run = |be: &VulkanBackend| -> (Vec<f32>, Vec<&'static str>) {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![M, IN_F], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![OUT_F, IN_F], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: yi,
            m: M as u32,
            in_f: IN_F as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        g.push(Op::Softcap {
            x: yi,
            dst: yi,
            cap: CAP,
            n: (M * OUT_F) as u32,
        });
        let (got, grids) = crate::recorder::capture_test_grids(|| {
            infr_testkit::run_graph(
                be,
                &g,
                &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq.clone())],
                yi,
                M * OUT_F,
            )
        });
        (got, grids.iter().map(|&(k, _)| k).collect())
    };
    let (fused, fused_names) = run(&be);
    let (split, split_names) = run(&be_split);
    assert_eq!(
        fused_names,
        ["store_f16", "native_gemm_warp_q8_0_n128_ag_softcap"],
        "the folded pair must be one softcap-epilogue dispatch"
    );
    assert_eq!(
        split_names,
        ["store_f16", "native_gemm_warp_q8_0_n128_ag", "softcap"],
        "with the fusion off the pair runs split"
    );
    for (r, o) in (0..M).flat_map(|r| (0..OUT_F).map(move |o| (r, o))) {
        let (i, w64) = (r * OUT_F + o, want[r * OUT_F + o]);
        let f = f64::from(fused[i]);
        // The GEMM rounds its f16 A operand (A_GLOBAL's `store_f16`), so the reference bound
        // allows half an f16 step of the scale.
        assert!(
            fused[i].is_finite() && (f - w64).abs() < 1e-3 + 2e-3 * w64.abs(),
            "row {r} col {o}: fused {} against reference {w64}",
            fused[i]
        );
        assert!(
            (fused[i] - split[i]).abs() <= 1e-5 * fused[i].abs().max(1.0),
            "row {r} col {o}: folded epilogue {} against split pair {}",
            fused[i],
            split[i]
        );
    }
}
