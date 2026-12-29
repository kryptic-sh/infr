//! Bit-exact parity between fused and unfused CPU execution for the DeepSeek MLA/indexer chains:
//! MLA `mla_kv_norm_rope_write`, indexer `indexer_kv_write`, `rope_gain`, and fused
//! `LightningIndexer → TopkMask`.

use std::sync::Arc;

use half::f16;
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;

fn vals(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37 + seed).sin() * 0.6 + 0.1)
        .collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| f16::from_f32(*x).to_le_bytes())
        .collect()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Case {
    name: &'static str,
    g: Graph,
    inputs: Vec<(TensorId, Vec<u8>)>,
    outputs: Vec<TensorId>,
}

fn run_case(
    g: &Graph,
    inputs: &[(TensorId, Vec<u8>)],
    outputs: &[TensorId],
    fuse: bool,
) -> Vec<Vec<u8>> {
    let mut cfg = Config::default();
    cfg.kernels.cpu.fuse = fuse;
    let be = CpuBackend::new_with(Arc::new(cfg));
    let mut bufs: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>, usize)> = Vec::new();
    for (id, bytes) in inputs {
        let b = be.alloc(bytes.len().max(4), BufferUsage::Weights).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b, bytes.len()));
    }
    for &id in outputs {
        let n = g.desc(id).numel() * 4;
        let b = be.alloc(n, BufferUsage::Readback).unwrap();
        bufs.push((id, b, n));
    }
    let mut bindings = Bindings::new();
    for (id, b, _) in &bufs {
        bindings.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &bindings).unwrap();
    bufs.iter()
        .map(|(_, b, n)| {
            let mut out = vec![0u8; *n];
            be.download(b.as_ref(), &mut out).unwrap();
            out
        })
        .collect()
}

fn mla_case() -> Case {
    let (rows, kv_lora, qk_rope, key_len, cap) = (2usize, 8usize, 4usize, 12usize, 8usize);
    let mut g = Graph::new();
    let hn = g.input(TensorDesc::new(vec![rows * 8], DType::F32));
    let wlin = g.weight(TensorDesc::new(vec![key_len, 8], DType::F16));
    let mla_k16 = g.internal(TensorDesc::new(vec![rows * key_len], DType::F32));
    let kv_cmpr = g.internal(TensorDesc::new(vec![rows * kv_lora], DType::F32));
    let kv_rope = g.internal(TensorDesc::new(vec![rows * qk_rope], DType::F32));
    let w = g.weight(TensorDesc::new(vec![kv_lora], DType::F32));
    let ff = g.input(TensorDesc::new(vec![qk_rope / 2], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let cache = g.input(TensorDesc::new(vec![cap * key_len], DType::F16));
    let (kl, lo, ro, r) = (key_len as u32, kv_lora as u32, qk_rope as u32, rows as u32);
    g.push(Op::Linear {
        x: hn,
        weight: wlin,
        dst: mla_k16,
        m: r,
        in_f: 8,
        out_f: kl,
        w_off: 0,
    });
    g.push(Op::CopyStrided {
        src: mla_k16,
        src_off: 0,
        src_stride: kl,
        dst: kv_cmpr,
        dst_off: 0,
        dst_stride: lo,
        rows: r,
        n: lo,
    });
    g.push(Op::RmsNorm {
        x: kv_cmpr,
        weight: w,
        dst: kv_cmpr,
        rows: r,
        dim: lo,
        eps: 1e-6,
    });
    g.push(Op::CopyStrided {
        src: kv_cmpr,
        src_off: 0,
        src_stride: lo,
        dst: mla_k16,
        dst_off: 0,
        dst_stride: kl,
        rows: r,
        n: lo,
    });
    g.push(Op::CopyStrided {
        src: mla_k16,
        src_off: lo,
        src_stride: kl,
        dst: kv_rope,
        dst_off: 0,
        dst_stride: ro,
        rows: r,
        n: ro,
    });
    g.push(Op::Rope {
        x: kv_rope,
        positions: pos,
        dst: kv_rope,
        rows: r,
        n_head: 1,
        head_dim: ro,
        rope_dim: ro,
        theta: 1e4,
        freq_factors: Some(ff),
        neox: false,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    g.push(Op::CopyStrided {
        src: kv_rope,
        src_off: 0,
        src_stride: ro,
        dst: mla_k16,
        dst_off: lo,
        dst_stride: kl,
        rows: r,
        n: ro,
    });
    g.push(Op::WriteKv {
        src: mla_k16,
        cache,
        rows: r,
        row_stride: kl,
        pos: 2,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let inputs = vec![
        (hn, f32_bytes(&vals(rows * 8, 0.3))),
        (wlin, f16_bytes(&vals(key_len * 8, 0.7))),
        (
            ff,
            f32_bytes(
                &(0..qk_rope / 2)
                    .map(|i| 1.0 + i as f32 * 0.25)
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            w,
            f32_bytes(
                &vals(kv_lora, 1.1)
                    .iter()
                    .map(|v| v + 1.0)
                    .collect::<Vec<_>>(),
            ),
        ),
        (pos, i32_bytes(&[2, 3])),
        (cache, vec![0u8; cap * key_len * 2]),
    ];
    Case {
        name: "mla_kv_norm_rope",
        g,
        inputs,
        outputs: vec![],
    }
}

fn indexer_kv_case() -> Case {
    let (rows, hd, rd, cap) = (2usize, 8usize, 4usize, 8usize);
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![rows * hd], DType::F32));
    let ix_k = g.internal(TensorDesc::new(vec![rows * hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let b = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let cache = g.input(TensorDesc::new(vec![cap * hd], DType::F16));
    let (r, h, d) = (rows as u32, hd as u32, rd as u32);
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: ix_k,
        dst_off: 0,
        n: r * h,
    });
    g.push(Op::LayerNorm {
        x: ix_k,
        weight: w,
        bias: b,
        dst: ix_k,
        rows: r,
        dim: h,
        eps: 1e-6,
    });
    g.push(Op::Rope {
        x: ix_k,
        positions: pos,
        dst: ix_k,
        rows: r,
        n_head: 1,
        head_dim: h,
        rope_dim: d,
        theta: 1e4,
        freq_factors: None,
        neox: true,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: ix_k,
        cache,
        rows: r,
        row_stride: h,
        pos: 2,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let inputs = vec![
        (src, f32_bytes(&vals(rows * hd, 0.5))),
        (
            w,
            f32_bytes(&vals(hd, 0.9).iter().map(|v| v + 1.0).collect::<Vec<_>>()),
        ),
        (
            b,
            f32_bytes(&vals(hd, 1.3).iter().map(|v| v * 0.1).collect::<Vec<_>>()),
        ),
        (pos, i32_bytes(&[2, 3])),
        (cache, vec![0u8; cap * hd * 2]),
    ];
    Case {
        name: "indexer_kv_write",
        g,
        inputs,
        outputs: vec![],
    }
}

fn rope_gain_case() -> Case {
    let (rows, nh, hd, rd) = (2usize, 3usize, 8usize, 4usize);
    let n = rows * nh * hd;
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![n], DType::F32));
    let ix_q = g.internal(TensorDesc::new(vec![n], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let gain = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let out = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Copy {
        src,
        src_off: 0,
        dst: ix_q,
        dst_off: 0,
        n: n as u32,
    });
    g.push(Op::Rope {
        x: ix_q,
        positions: pos,
        dst: ix_q,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 1e4,
        freq_factors: None,
        neox: true,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    g.push(Op::MulVec {
        x: ix_q,
        vec: gain,
        dst: ix_q,
        rows: (rows * nh) as u32,
        n: hd as u32,
    });
    g.push(Op::Copy {
        src: ix_q,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: n as u32,
    });
    let inputs = vec![
        (src, f32_bytes(&vals(n, 0.2))),
        (pos, i32_bytes(&[2, 3])),
        (
            gain,
            f32_bytes(&vals(hd, 0.8).iter().map(|v| v + 1.2).collect::<Vec<_>>()),
        ),
    ];
    Case {
        name: "rope_gain",
        g,
        inputs,
        outputs: vec![out],
    }
}

fn indexer_mask_case() -> Case {
    let (rows, kv_len, nh, hd, top_k, cap) = (2usize, 6usize, 2usize, 8usize, 3usize, 8usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![cap * hd], DType::F16));
    let weights = g.input(TensorDesc::new(vec![rows * nh], DType::F32));
    let topk = g.internal(TensorDesc::new(vec![rows * top_k], DType::I32));
    let mask = g.internal(TensorDesc::new(vec![rows * kv_len], DType::F32));
    let out = g.output(TensorDesc::new(vec![rows * kv_len], DType::F32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst: topk,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        top_k: top_k as u32,
        scale: 0.5,
        pos: 3,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: topk,
        dst: mask,
        rows: rows as u32,
        kv_len: kv_len as u32,
        top_k: top_k as u32,
        block_ratio: 1,
        pos: 3,
        select_tail: false,
    });
    g.push(Op::Copy {
        src: mask,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: (rows * kv_len) as u32,
    });
    let inputs = vec![
        (q, f32_bytes(&vals(rows * nh * hd, 0.4))),
        (k_cache, f16_bytes(&vals(cap * hd, 0.6))),
        (weights, f32_bytes(&vals(rows * nh, 0.9))),
    ];
    Case {
        name: "indexer_topk_mask",
        g,
        inputs,
        outputs: vec![out],
    }
}

#[test]
fn fused_mla_indexer_chains_match_unfused_bit_identically() {
    for case in [
        mla_case(),
        indexer_kv_case(),
        rope_gain_case(),
        indexer_mask_case(),
    ] {
        let unfused = run_case(&case.g, &case.inputs, &case.outputs, false);
        let fused = run_case(&case.g, &case.inputs, &case.outputs, true);
        assert_eq!(
            fused, unfused,
            "fused chain {} differs from unfused",
            case.name
        );
    }
}
