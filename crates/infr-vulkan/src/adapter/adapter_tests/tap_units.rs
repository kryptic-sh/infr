//! The units the op tap reports for fused dispatches ([`TapFusions`]): which ops each stands for
//! and which tensors it writes.

use super::*;
use crate::op_tap::unit_io;
use infr_core::fusion::{FusionCfg, KvWriteMode, LinearAddCfg, MlaIndexerFolds, plan_fusions};

/// Plan `g` with every fold on and hand `body` the tap's view of it and the absorbed ops.
fn with_fusions<R>(
    g: &Graph,
    fuse_had: bool,
    body: impl FnOnce(&TapFusions<'_>, &std::collections::HashSet<usize>) -> R,
) -> R {
    let plan = plan_fusions(
        g,
        &FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: &|dt| dt != DType::Exl3,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: Some(KvWriteMode::Full),
            add_rms_norm: true,
            moe_add: true,
            shared_expert_add: true,
            rmsnorm_act_quant: true,
            mla_indexer: MlaIndexerFolds {
                mla_kv: true,
                indexer_kv: true,
                rope_gain: true,
                indexer_mask: true,
            },
            softcap: Some(infr_core::fusion::SoftcapCfg {
                weight_ok: &|_| true,
                enabled: true,
            }),
        },
    );
    let folds = exl3_linear::Exl3Folds::plan(g, fuse_had, true, &plan.add_rms_norm);
    let fusions = TapFusions {
        kv_write: &plan.kv_write,
        add: &plan.linear_add,
        add_rms_norm: &plan.add_rms_norm,
        rmsnorm_act_quant: &plan.rmsnorm_act_quant,
        softcap: &plan.softcap,
        moe_add: &fused_moe_add_map(&plan),
        shared_expert_add: &fused_shared_expert_add_map(&plan),
        mla_kv: &plan.mla_kv,
        indexer_kv: &plan.indexer_kv,
        rope_gain: &plan.rope_gain,
        indexer_mask: &plan.indexer_mask,
        folds: &folds,
    };
    body(&fusions, &plan.skip)
}

/// Every unit's ops and written tensors, over the ops a forward lowers.
fn units(g: &Graph, fuse_had: bool) -> Vec<(Vec<usize>, Vec<TensorId>)> {
    with_fusions(g, fuse_had, |fusions, skip| {
        (0..g.ops.len())
            .filter(|i| !skip.contains(i))
            .filter_map(|i| fusions.unit(i))
            .map(|(ops, keep_first_out)| {
                let writes = unit_io(g, &ops, keep_first_out).1;
                (ops, writes)
            })
            .collect()
    })
}

#[test]
fn skipping_a_fused_linear_add_reports_both_of_its_ops() {
    let mut g = Graph::new();
    let x = input(&mut g, 64, DType::F32);
    let residual = input(&mut g, 64, DType::F32);
    let w = weight(&mut g, 64 * 64, DType::Q4K);
    let y = internal(&mut g, 64, DType::F32);
    let sum = internal(&mut g, 64, DType::F32);
    g.push(Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 1,
        in_f: 64,
        out_f: 64,
        w_off: 0,
    });
    g.push(Op::Add {
        a: residual,
        b: y,
        dst: sum,
        n: 64,
    });

    crate::op_tap::start(|_, _| true);
    let tap = ForwardTap::open(&g).expect("this thread is tapped");
    with_fusions(&g, false, |fusions, _| {
        fusions.skip_unit(&tap, 0, "left out");
    });
    let untapped: Vec<usize> = crate::op_tap::take()
        .untapped
        .iter()
        .map(|u| u.op)
        .collect();
    assert_eq!(untapped, [0, 1]);
}

fn internal(g: &mut Graph, n: usize, dt: DType) -> TensorId {
    g.internal(TensorDesc::new(vec![n], dt))
}

fn input(g: &mut Graph, n: usize, dt: DType) -> TensorId {
    g.input(TensorDesc::new(vec![n], dt))
}

fn weight(g: &mut Graph, n: usize, dt: DType) -> TensorId {
    g.weight(TensorDesc::new(vec![n], dt))
}

fn rope(x: TensorId, dst: TensorId, positions: TensorId, head_dim: u32, neox: bool) -> Op {
    Op::Rope {
        x,
        positions,
        dst,
        rows: 1,
        n_head: 1,
        head_dim,
        rope_dim: head_dim,
        theta: 1e4,
        freq_factors: None,
        neox,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    }
}

fn write_kv(src: TensorId, cache: TensorId, row_stride: u32) -> Op {
    Op::WriteKv {
        src,
        cache,
        rows: 1,
        row_stride,
        pos: 1,
        src_off: 0,
        src_stride: 0,
        bias: None,
    }
}

fn copy_strided(
    (src, src_off, src_stride): (TensorId, u32, u32),
    (dst, dst_off, dst_stride): (TensorId, u32, u32),
    n: u32,
) -> Op {
    Op::CopyStrided {
        src,
        src_off,
        src_stride,
        dst,
        dst_off,
        dst_stride,
        rows: 1,
        n,
    }
}

#[test]
fn every_fused_dispatch_is_tapped_as_its_ops_and_what_it_writes() {
    const N: u32 = 8;
    let n = N as usize;
    let mut g = Graph::new();
    let mut want: Vec<(Vec<usize>, Vec<TensorId>)> = Vec::new();
    // Push `ops` as one unit that writes `writes`.
    let mut unit = |g: &mut Graph, ops: Vec<Op>, writes: Vec<TensorId>| {
        let first = g.ops.len();
        for op in ops {
            g.push(op);
        }
        want.push(((first..g.ops.len()).collect(), writes));
    };
    let f32s = |g: &mut Graph| input(g, n, DType::F32);

    // Linear + Add.
    let (x, r) = (f32s(&mut g), f32s(&mut g));
    let w = weight(&mut g, n * n, DType::F16);
    let w = {
        g.tensors[w.0 as usize].desc = TensorDesc::new(vec![n, n], DType::F16);
        w
    };
    let (d, o) = (
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
    );
    unit(
        &mut g,
        vec![
            Op::Linear {
                x,
                weight: w,
                dst: d,
                m: 1,
                in_f: N,
                out_f: N,
                w_off: 0,
            },
            Op::Add {
                a: r,
                b: d,
                dst: o,
                n: N,
            },
        ],
        vec![o],
    );

    // Linear + in-place Softcap: one dispatch standing for both, writing the softcapped tensor.
    let (x, w) = (f32s(&mut g), weight(&mut g, n * n, DType::F16));
    let d = internal(&mut g, n, DType::F32);
    unit(
        &mut g,
        vec![
            Op::Linear {
                x,
                weight: w,
                dst: d,
                m: 1,
                in_f: N,
                out_f: N,
                w_off: 0,
            },
            Op::Softcap {
                x: d,
                dst: d,
                cap: 30.0,
                n: N,
            },
        ],
        vec![d],
    );

    // Add + RmsNorm keeps the residual.
    let (a, b, wn) = (f32s(&mut g), f32s(&mut g), weight(&mut g, n, DType::F32));
    let (s, h) = (
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
    );
    let norm = |x, dst| Op::RmsNorm {
        x,
        weight: wn,
        dst,
        rows: 1,
        dim: N,
        eps: 1e-6,
    };
    unit(
        &mut g,
        vec![Op::Add { a, b, dst: s, n: N }, norm(s, h)],
        vec![s, h],
    );

    // RmsNorm + ActQuant.
    let q = internal(&mut g, n, DType::F32);
    let x = f32s(&mut g);
    unit(
        &mut g,
        vec![
            norm(x, q),
            Op::ActQuant {
                x: q,
                dst: q,
                rows: 1,
                dim: N,
            },
        ],
        vec![q],
    );

    // MoeSharedExpertAdd + Add, mapped as MoeFfn + Add is.
    let (moe, shexp, res) = (f32s(&mut g), f32s(&mut g), f32s(&mut g));
    let (c, o) = (
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
    );
    unit(
        &mut g,
        vec![
            Op::MoeSharedExpertAdd {
                moe,
                shexp,
                gate: None,
                dst: c,
                rows: 1,
                n: N,
            },
            Op::Add {
                a: res,
                b: c,
                dst: o,
                n: N,
            },
        ],
        vec![o],
    );

    // Rope -> WriteKv.
    let pos = input(&mut g, 1, DType::I32);
    let x = f32s(&mut g);
    let k16 = internal(&mut g, n, DType::F16);
    let cache = input(&mut g, 4 * n, DType::F16);
    unit(
        &mut g,
        vec![rope(x, k16, pos, N, false), write_kv(k16, cache, N)],
        vec![cache],
    );

    // Rope -> QkNorm -> WriteKv.
    let x = f32s(&mut g);
    let k16 = internal(&mut g, n, DType::F16);
    let cache = input(&mut g, 4 * n, DType::F16);
    let qk_norm = |x, dst| Op::QkNorm {
        x,
        weight: Some(wn),
        dst,
        rows: 1,
        n_head: 1,
        head_dim: N,
        eps: 1e-6,
        x_stride: 0,
    };
    unit(
        &mut g,
        vec![
            rope(x, k16, pos, N, false),
            qk_norm(k16, k16),
            write_kv(k16, cache, N),
        ],
        vec![cache],
    );

    // Copy -> QkNorm -> WriteKv: the unit starts at the absorbed Copy.
    let x = f32s(&mut g);
    let (cx, v) = (
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
    );
    let cache = input(&mut g, 4 * n, DType::F16);
    unit(
        &mut g,
        vec![
            Op::Copy {
                src: x,
                src_off: 0,
                dst: cx,
                dst_off: 0,
                n: N,
            },
            qk_norm(cx, v),
            write_kv(v, cache, N),
        ],
        vec![cache],
    );

    // The MLA key chain: the Linear is its own unit, the fused write starts one op before its
    // RmsNorm anchor.
    let (lora, roped) = (4u32, 4u32);
    let key = lora + roped;
    let hn = f32s(&mut g);
    let wlin = g.weight(TensorDesc::new(vec![n, n], DType::F32));
    let k = internal(&mut g, n, DType::F32);
    let cmpr = internal(&mut g, lora as usize, DType::F32);
    let kv_rope = internal(&mut g, roped as usize, DType::F32);
    let wk = weight(&mut g, lora as usize, DType::F32);
    let cache = input(&mut g, 4 * n, DType::F16);
    unit(
        &mut g,
        vec![Op::Linear {
            x: hn,
            weight: wlin,
            dst: k,
            m: 1,
            in_f: N,
            out_f: key,
            w_off: 0,
        }],
        vec![k],
    );
    unit(
        &mut g,
        vec![
            copy_strided((k, 0, key), (cmpr, 0, lora), lora),
            Op::RmsNorm {
                x: cmpr,
                weight: wk,
                dst: cmpr,
                rows: 1,
                dim: lora,
                eps: 1e-6,
            },
            copy_strided((cmpr, 0, lora), (k, 0, key), lora),
            copy_strided((k, lora, key), (kv_rope, 0, roped), roped),
            rope(kv_rope, kv_rope, pos, roped, false),
            copy_strided((kv_rope, 0, roped), (k, lora, key), roped),
            write_kv(k, cache, key),
        ],
        vec![cache],
    );

    // LayerNorm -> Rope -> WriteKv.
    let ix = internal(&mut g, n, DType::F32);
    let (lw, lb) = (weight(&mut g, n, DType::F32), weight(&mut g, n, DType::F32));
    let cache = input(&mut g, 4 * n, DType::F16);
    unit(
        &mut g,
        vec![
            Op::LayerNorm {
                x: ix,
                weight: lw,
                bias: lb,
                dst: ix,
                rows: 1,
                dim: N,
                eps: 1e-5,
            },
            rope(ix, ix, pos, N, true),
            write_kv(ix, cache, N),
        ],
        vec![cache],
    );

    // Rope -> MulVec, in place.
    let gx = internal(&mut g, n, DType::F32);
    let gain = weight(&mut g, n, DType::F32);
    unit(
        &mut g,
        vec![
            rope(gx, gx, pos, N, true),
            Op::MulVec {
                x: gx,
                vec: gain,
                dst: gx,
                rows: 1,
                n: N,
            },
        ],
        vec![gx],
    );

    // LightningIndexer -> TopkMask writes both.
    let (iq, ik, iw) = (f32s(&mut g), f32s(&mut g), weight(&mut g, n, DType::F32));
    let idx = internal(&mut g, 2, DType::I32);
    let mask = internal(&mut g, 4, DType::F32);
    unit(
        &mut g,
        vec![
            Op::LightningIndexer {
                q: iq,
                k_cache: ik,
                weights: iw,
                dst: idx,
                rows: 1,
                kv_len: 4,
                n_head: 1,
                head_dim: N,
                top_k: 2,
                scale: 1.0,
                pos: 0,
                block_ratio: 1,
            },
            Op::TopkMask {
                idx,
                dst: mask,
                rows: 1,
                kv_len: 4,
                top_k: 2,
                block_ratio: 1,
                pos: 0,
                select_tail: false,
            },
        ],
        vec![idx, mask],
    );

    assert_eq!(units(&g, true), want);
}

/// The fused EXL3 decode projection is one unit at its `Linear`; the rotations and the residual
/// `Add` around it dispatch nothing and are no units of their own.
#[test]
fn a_folded_exl3_projection_is_one_unit_writing_the_folds_output() {
    const N: u32 = 128;
    let n = N as usize;
    let mut g = Graph::new();
    let (x, res) = (input(&mut g, n, DType::F32), input(&mut g, n, DType::F32));
    let (xr, yr, y) = (
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
        internal(&mut g, n, DType::F32),
    );
    let out = g.output(TensorDesc::new(vec![n], DType::F32));
    let signs = weight(&mut g, n, DType::F32);
    let w = weight(&mut g, n * n, DType::Exl3);
    let hadamard = |x, dst, inverse| Op::Hadamard {
        x,
        signs,
        dst,
        rows: 1,
        n: N,
        block: N,
        inverse,
    };
    g.push(hadamard(x, xr, false));
    g.push(Op::Linear {
        x: xr,
        weight: w,
        dst: yr,
        m: 1,
        in_f: N,
        out_f: N,
        w_off: 0,
    });
    g.push(hadamard(yr, y, true));
    g.push(Op::Add {
        a: res,
        b: y,
        dst: out,
        n: N,
    });

    assert_eq!(units(&g, true), [(vec![0, 1, 2, 3], vec![out])]);
    assert_eq!(
        units(&g, false),
        [
            (vec![0], vec![xr]),
            (vec![1], vec![yr]),
            (vec![2], vec![y]),
            (vec![3], vec![out])
        ]
    );
}
