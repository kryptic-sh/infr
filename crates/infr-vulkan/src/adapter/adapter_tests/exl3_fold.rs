//! The fused EXL3 decode projection (`exl3_linear::Exl3Folds`) reads and writes tensors at other ops
//! than the graph says, so the planner may have given their bytes away. No device is needed.

use super::fusion::scratch_env;
use super::*;
use crate::adapter::exec::{ArenaPlanOutcome, plan_arena_with_fallback};
use infr_core::fusion::{
    FusionCfg, FusionPlan, KvWriteMode, LinearAddCfg, MlaIndexerFolds, plan_fusions,
};
use infr_core::graph::{Activation, ArenaPlan, AttnMask, ExtraScratch};

/// Layers of a dense EXL3 decoder at one row, op for op as `infr-llama`'s runner emits them for
/// Qwen3 with split projections: every projection between its two rotations, through one pair of
/// scratch tensors (`Rotations::linear`).
fn exl3_decoder(n_layer: usize, ne: usize, n_head: usize, n_kv: usize, n_ff: usize) -> Graph {
    let hd = 128usize;
    let (qrow, kvrow) = (n_head * hd, n_kv * hd);
    let mut g = Graph::new();
    let row = |n: usize| TensorDesc::new(vec![1, n], DType::F32);
    let half = |n: usize| TensorDesc::new(vec![1, n], DType::F16);
    let embedded = g.input(row(ne));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let (hidden, hn) = (g.internal(row(ne)), g.internal(row(ne)));
    let widest = ne.max(n_ff).max(qrow);
    let (x_rot, y_rot) = (g.internal(row(widest)), g.internal(row(widest)));
    let (q, k, v) = (
        g.internal(row(qrow)),
        g.internal(row(kvrow)),
        g.internal(row(kvrow)),
    );
    let (q16, k16) = (g.internal(half(qrow)), g.internal(half(kvrow)));
    let attn = g.internal(row(qrow));
    let (gate, up, act) = (
        g.internal(row(n_ff)),
        g.internal(row(n_ff)),
        g.internal(row(n_ff)),
    );
    let sub = g.internal(row(ne));
    let out = g.output(row(ne));
    let copy = |g: &mut Graph, src, dst| {
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst,
            dst_off: 0,
            n: ne as u32,
        });
    };
    let linear = |g: &mut Graph, x, dst, in_f: usize, out_f: usize| {
        let weight = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Exl3));
        let suh = g.weight(TensorDesc::new(vec![in_f], DType::F32));
        let svh = g.weight(TensorDesc::new(vec![out_f], DType::F32));
        let turn = |g: &mut Graph, x, signs, dst, n: usize, inverse| {
            g.push(Op::Hadamard {
                x,
                signs,
                dst,
                rows: 1,
                n: n as u32,
                block: 128,
                inverse,
            });
        };
        turn(g, x, suh, x_rot, in_f, false);
        g.push(Op::Linear {
            x: x_rot,
            weight,
            dst: y_rot,
            m: 1,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        turn(g, y_rot, svh, dst, out_f, true);
    };
    let norm = |g: &mut Graph| {
        let weight = g.weight(TensorDesc::new(vec![ne], DType::F32));
        g.push(Op::RmsNorm {
            x: hidden,
            weight,
            dst: hn,
            rows: 1,
            dim: ne as u32,
            eps: 1e-6,
        });
    };
    let rope = |g: &mut Graph, x, dst, heads: usize| {
        let weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
        g.push(Op::QkNormRope {
            x,
            weight,
            positions,
            dst,
            rows: 1,
            n_head: heads as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_head_stride: 0,
            x_off: 0,
        });
    };
    let add = |g: &mut Graph| {
        g.push(Op::Add {
            a: hidden,
            b: sub,
            dst: hidden,
            n: ne as u32,
        });
    };
    copy(&mut g, embedded, hidden);
    for _ in 0..n_layer {
        norm(&mut g);
        linear(&mut g, hn, q, ne, qrow);
        linear(&mut g, hn, k, ne, kvrow);
        linear(&mut g, hn, v, ne, kvrow);
        let mut cache = || g.input(TensorDesc::new(vec![4096, kvrow], DType::F16));
        let (k_cache, v_cache) = (cache(), cache());
        rope(&mut g, k, k16, n_kv);
        for (src, cache) in [(k16, k_cache), (v, v_cache)] {
            g.push(Op::WriteKv {
                src,
                cache,
                rows: 1,
                row_stride: kvrow as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
        }
        rope(&mut g, q, q16, n_head);
        g.push(Op::Attention {
            q: q16,
            k_cache,
            v_cache,
            dst: attn,
            rows: 1,
            kv_len: 1,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        linear(&mut g, attn, sub, qrow, ne);
        add(&mut g);
        norm(&mut g);
        linear(&mut g, hn, gate, ne, n_ff);
        linear(&mut g, hn, up, ne, n_ff);
        g.push(Op::GatedAct {
            gate,
            up,
            dst: act,
            rows: 1,
            nff: n_ff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        linear(&mut g, act, sub, n_ff, ne);
        add(&mut g);
    }
    copy(&mut g, hidden, out);
    g
}

/// The graph of one of the four Qwen3 sizes, two layers of it.
const SIZES: [(&str, [usize; 4]); 4] = [
    ("Qwen3-0.6B", [1024, 16, 8, 3072]),
    ("Qwen3-1.7B", [2048, 16, 8, 6144]),
    ("Qwen3-4B", [2560, 20, 8, 9728]),
    ("Qwen3-8B", [4096, 32, 8, 12288]),
];
const N_LAYER: usize = 2;
/// The projections of a layer.
const PROJECTIONS: usize = 7;

fn sized([ne, n_head, n_kv, n_ff]: [usize; 4]) -> Graph {
    exl3_decoder(N_LAYER, ne, n_head, n_kv, n_ff)
}

/// The shared fusions of `graph`, as this adapter plans them.
fn fusions(graph: &Graph) -> FusionPlan {
    plan_fusions(
        graph,
        &FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: &LINEAR_ADD_WEIGHT_OK,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: Some(KvWriteMode::Full),
            add_rms_norm: true,
            moe_add: true,
            shared_expert_add: true,
            rmsnorm_act_quant: true,
            mla_indexer: MlaIndexerFolds::default(),
            softcap: None,
        },
    )
}

/// The projection folds of `graph` with `exl3_mmv.fuse_had` on, told of those fusions.
fn folds_of(graph: &Graph) -> exl3_linear::Exl3Folds {
    exl3_linear::Exl3Folds::plan(graph, true, true, &fusions(graph).add_rms_norm)
}

/// The op-internal scratch `execute_static` books for `graph`, already split into its single
/// definitions, on a device with the RX 7900 XTX's rows.
fn scratch_of(graph: &Graph, fuse_had: bool, splits: usize) -> arena_scratch::ExtraScratchPlan {
    let (caps, cfg) = (nc_caps(true), crate::test_config());
    let tune = format!("exl3_mmv.fuse_had={fuse_had},exl3_mmv.split_k={splits}");
    let tuning =
        crate::tuning::tests::fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", &tune)]);
    let plan = fusions(graph);
    arena_scratch::collect_extra_scratch_with(
        scratch_env(&caps, &cfg.kernels.vulkan, &tuning),
        graph,
        &exl3_linear::Exl3Folds::plan(graph, fuse_had, true, &plan.add_rms_norm),
        &plan.linear_add,
        &plan.add_rms_norm,
        &plan.indexer_mask,
        &plan.skip,
        false,
        |_| false,
        |_| false,
    )
}

fn arena_of(graph: &Graph, extra: &[ExtraScratch]) -> ArenaPlan {
    let ArenaPlanOutcome::Combined(arena) = plan_arena_with_fallback(graph, extra).unwrap() else {
        panic!("tensors and scratch must share one arena");
    };
    assert_eq!(arena.verify_no_overlaps(), Ok(()));
    arena
}

/// The planes booked for the projection at `op`, as an index into the scratch.
fn planes_at(scratch: &arena_scratch::ExtraScratchPlan, op: usize) -> Option<usize> {
    let mut at = scratch
        .planned
        .iter()
        .filter(|((o, tag, _), _)| *o == op && *tag == "exl3_part");
    let id = at.next().map(|(_, &id)| id);
    assert!(at.next().is_none(), "op {op} books its planes twice");
    id
}

fn linears(graph: &Graph) -> impl Iterator<Item = (usize, usize)> + '_ {
    graph.ops.iter().enumerate().filter_map(|(op, o)| match o {
        Op::Linear { out_f, .. } => Some((op, *out_f as usize)),
        _ => None,
    })
}

/// Every op belongs to one fold at most. The residual add between a projection and a norm is wanted
/// by both `Exl3Folds` and `Add + RmsNorm`; run by both, the norm reads a sum of the residual and a
/// tensor nobody wrote. It goes to the norm, and only the last add, which no norm follows, folds
/// into its projection. On the graph as built (the replay) and on its single definitions (the arena).
#[test]
fn no_op_is_claimed_by_two_folds() {
    for (name, dims) in SIZES {
        let built = sized(dims);
        let split = built.ssa_split_internals().into_owned();
        for (form, graph) in [("as built", &built), ("single definitions", &split)] {
            let (plan, folds) = (fusions(graph), folds_of(graph));
            let mut owners: Vec<Vec<&str>> = vec![Vec::new(); graph.ops.len()];
            for (op, owners) in owners.iter_mut().enumerate() {
                if folds.fold(op).is_some() {
                    owners.push("projection");
                }
            }
            for (&op, kv) in &plan.kv_write {
                owners[op].push("KV write");
                owners[kv.write_op(op)].push("KV write");
            }
            let pairs = plan.add_rms_norm.keys().map(|&op| (op, "Add + RmsNorm"));
            let pairs = pairs.chain(plan.linear_add.keys().map(|&op| (op, "Linear + Add")));
            for (op, fold) in pairs {
                owners[op].push(fold);
                owners[op + 1].push(fold);
            }
            for (op, owners) in owners.iter().enumerate() {
                assert!(owners.len() < 2, "{name}, {form}: op {op} is in {owners:?}");
            }
            let absorbed = linears(graph).filter(|&(op, _)| {
                matches!(folds.fold(op), Some(exl3_linear::Fold::Linear(f)) if f.res.is_some())
            });
            assert_eq!(absorbed.count(), 1, "{name}, {form}");
            assert_eq!(plan.add_rms_norm.len(), 2 * N_LAYER - 1, "{name}, {form}");
        }
    }
}

/// The fused projection writes its planes while it reads the first rotation's `x`, an op after the
/// graph's last read of it, and writes the last absorbed op's `dst`. The planes share bytes with
/// neither, nor with any tensor or scratch live from the first absorbed op to the last, at every
/// size and split count. What the longer booking costs the arena is held under 3%.
#[test]
fn a_fused_projections_planes_overlap_nothing_live_across_the_fold() {
    let mut worst = 0f64;
    let mut narrowly_shared = false;
    for (name, dims) in SIZES {
        let graph = sized(dims).ssa_split_internals().into_owned();
        let folds = folds_of(&graph);
        for splits in [8usize, 4, 2, 1] {
            let scratch = scratch_of(&graph, true, splits);
            let arena = arena_of(&graph, &scratch.extra);
            let absorbed = folds.with_absorbed_writes(&fusions(&graph).skip);
            assert_eq!(arena.verify_absorbed_writes(&graph, &absorbed), Ok(()));
            let mut folded = 0;
            let mut overlaps = Vec::new();
            for (op, out_f) in linears(&graph) {
                let what = format!("{name} split_k={splits} op {op}");
                let Some(exl3_linear::Fold::Linear(f)) = folds.fold(op) else {
                    panic!("{what}: not folded");
                };
                folded += 1;
                let id = planes_at(&scratch, op).unwrap_or_else(|| panic!("{what}: no planes"));
                let planes = arena.scratch_slot_of(id as u32).unwrap();
                assert_eq!(planes.size, splits * out_f * 4, "{what}");
                let (from, to) = (planes.offset, planes.offset + planes.size);
                let last = op + 1 + usize::from(f.res.is_some());
                let live = |first_op, last_op| first_op <= last && op - 1 <= last_op;
                let apart = |offset, size| offset + size <= from || to <= offset;
                for t in &arena.slots {
                    let role = match t.tid {
                        tid if tid == f.x => "the x it reads",
                        tid if tid == f.dst => "the dst it writes",
                        _ => "another tensor",
                    };
                    let live = live(t.first_op, t.last_op);
                    assert!(live || role == "another tensor", "{what}: {role} is dead");
                    if live && !apart(t.offset, t.size) {
                        overlaps.push(format!("{what}: {role}"));
                    }
                }
                for s in arena.scratch_slots.iter().filter(|s| s.id != id as u32) {
                    if live(s.first_op, s.last_op) && !apart(s.offset, s.size) {
                        overlaps.push(format!("{what}: other scratch"));
                    }
                }
            }
            assert!(overlaps.is_empty(), "the planes overlap {overlaps:#?}");
            assert_eq!(folded, PROJECTIONS * N_LAYER, "{name}");

            // The same scratch booked for the projection's own op alone, and one plane in `y_hat`.
            let mut narrow = scratch.extra.clone();
            for (op, _) in linears(&graph) {
                let id = planes_at(&scratch, op).unwrap();
                (narrow[id].first_op, narrow[id].last_op) = (op, op);
                if splits == 1 {
                    narrow[id].size = 0;
                }
            }
            let narrow = arena_of(&graph, &narrow);
            // Planes booked so narrowly share bytes with a `dst`, and the check says so.
            if splits > 1 {
                narrowly_shared |= narrow.verify_absorbed_writes(&graph, &absorbed).is_err();
            }
            let before = narrow.total_bytes;
            let growth = arena.total_bytes as f64 / before as f64 - 1.0;
            eprintln!(
                "{name} split_k={splits}: arena {before} -> {} bytes ({:+.2}%)",
                arena.total_bytes,
                growth * 100.0
            );
            worst = worst.max(growth);
        }
    }
    assert!(worst < 0.03, "the arena grew by {:.2}%", worst * 100.0);
    assert!(narrowly_shared, "the absorbed-write check saw no fold");
}

/// Unfolded, a projection books its planes for its own op alone, and none for a single plane.
#[test]
fn an_unfolded_projection_books_its_planes_for_its_own_op() {
    for (name, dims) in SIZES {
        let graph = sized(dims).ssa_split_internals().into_owned();
        for splits in [1usize, 2, 4, 8] {
            let scratch = scratch_of(&graph, false, splits);
            for (op, out_f) in linears(&graph) {
                let what = format!("{name} split_k={splits} op {op}");
                let booked = planes_at(&scratch, op).map(|id| scratch.extra[id]);
                let booked = booked.map(|e| (e.size, e.first_op, e.last_op));
                let want = (splits > 1).then_some((splits * out_f * 4, op, op));
                assert_eq!(booked, want, "{what}");
            }
        }
    }
}

/// The replayed decode lowers the graph as it was built, with no arena: the fold is decided from
/// the graph alone, so every projection keeps it, and with it both rotations are skipped.
#[test]
fn the_replayed_decode_folds_every_projection() {
    for (name, dims) in SIZES {
        let graph = sized(dims);
        let folds = folds_of(&graph);
        let mut folded = 0;
        for (op, _) in linears(&graph) {
            assert!(
                matches!(folds.fold(op), Some(exl3_linear::Fold::Linear(_))),
                "{name}: op {op}"
            );
            for turn in [op - 1, op + 1] {
                assert!(
                    matches!(folds.fold(turn), Some(exl3_linear::Fold::Skip)),
                    "{name}: op {turn}"
                );
            }
            folded += 1;
        }
        assert_eq!(folded, PROJECTIONS * N_LAYER, "{name}");
    }
}
