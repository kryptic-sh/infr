//! Which ops the fused EXL3 decode projection (`exl3_linear::Exl3Folds`) claims. No device is needed.

use super::*;
use infr_core::fusion::{
    FusionCfg, FusionPlan, KvWriteMode, LinearAddCfg, MlaIndexerFolds, plan_fusions,
};
use infr_core::graph::{Activation, AttnMask};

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
        },
    )
}

/// The projection folds of `graph` with `exl3_mmv.fuse_had` on, told of those fusions.
fn folds_of(graph: &Graph) -> exl3_linear::Exl3Folds {
    exl3_linear::Exl3Folds::plan(graph, true, true, &fusions(graph).add_rms_norm)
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
