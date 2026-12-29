use super::*;
use crate::tests::f32_bytes;
use infr_core::tensor::TensorDesc;

/// Bind `bound` (raw bytes per tensor) and a buffer for `out`, and run `g`, which must be
/// refused: the error's text.
fn refusal_of(g: &Graph, bound: &[(TensorId, Vec<u8>)], out: TensorId) -> String {
    let be = CpuBackend::new();
    let mut bufs = Vec::new();
    for (id, bytes) in bound {
        let buf = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(buf.as_ref(), bytes).unwrap();
        bufs.push((*id, buf));
    }
    let ob = be
        .alloc(g.desc(out).numel() * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    for (id, buf) in &bufs {
        b.bind(*id, buf.as_ref());
    }
    b.bind(out, ob.as_ref());
    be.execute(be.compile(g).unwrap().as_ref(), &b)
        .expect_err("the walk accepted it")
        .to_string()
}

/// A graph with one strided `QkNorm` or `Rope`; `rope` picks which.
fn strided_head_op(rope: bool) -> (Graph, Vec<(TensorId, Vec<u8>)>, TensorId) {
    let (nh, hd) = (2usize, 4usize);
    let stride = nh * 2 * hd;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![stride], DType::F32));
    let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F32));
    let mut bound = vec![(x, f32_bytes(&vec![1.0; stride]))];
    if rope {
        let positions = g.input(TensorDesc::new(vec![1], DType::F32));
        bound.push((positions, f32_bytes(&[3.0])));
        g.push(Op::Rope {
            x,
            positions,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: stride as u32,
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        });
    } else {
        g.push(Op::QkNorm {
            x,
            weight: None,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            eps: 1e-6,
            x_stride: stride as u32,
        });
    }
    (g, bound, dst)
}

/// `QkNorm` and `Rope` read packed rows only, so a strided `x` is refused rather than read as
/// packed. Metal refuses it too.
#[test]
fn strided_qk_norm_is_refused() {
    let (g, bound, dst) = strided_head_op(false);
    let got = refusal_of(&g, &bound, dst);
    assert!(got.contains("strided x is not supported"), "{got}");
}

fn run_cpu_graph(
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    outs: &[(TensorId, usize)],
) -> Vec<Vec<u8>> {
    let be = CpuBackend::new();
    let mut bufs: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>)> = Vec::new();
    for (id, bytes) in bound {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    for &(id, nbytes) in outs {
        if bufs.iter().any(|(tid, _)| *tid == id) {
            continue;
        }
        let b = be.alloc(nbytes, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), &vec![0u8; nbytes]).unwrap();
        bufs.push((id, b));
    }
    let mut binding = Bindings::new();
    for (id, b) in &bufs {
        binding.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &binding).unwrap();
    outs.iter()
        .map(|&(id, nbytes)| {
            let b = bufs.iter().find(|(tid, _)| *tid == id).unwrap().1.as_ref();
            let mut raw = vec![0u8; nbytes];
            be.download(b, &mut raw).unwrap();
            raw
        })
        .collect()
}

fn pattern(seed: usize, i: usize) -> f32 {
    ((seed * 37 + i * 13 + i * i * 7) % 97) as f32 / 16.0 - 3.0
}

#[test]
fn strided_rope_matches_packed_rows() {
    let (nh, hd, rows) = (2usize, 8usize, 2usize);
    let stride = 3 * nh * hd;
    let x_off = nh * hd;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(1, i)).collect();
    let pos = vec![3.0f32, 7.0];
    let mut packed = vec![0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            for i in 0..hd {
                packed[(r * nh + h) * hd + i] = src[r * stride + x_off + h * hd + i];
            }
        }
    }
    let run = |strided: bool, data: &[f32]| -> Vec<u8> {
        let mut g = Graph::new();
        let n = if strided {
            rows * stride
        } else {
            rows * nh * hd
        };
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let p = g.input(TensorDesc::new(vec![rows], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F32));
        g.push(Op::Rope {
            x,
            positions: p,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: if strided { stride as u32 } else { 0 },
            x_off: if strided { x_off as u32 } else { 0 },
            bias: None,
            neox: false,
            backward: false,
        });
        run_cpu_graph(
            &g,
            &[(x, f32_bytes(data)), (p, f32_bytes(&pos))],
            &[(dst, rows * nh * hd * 4)],
        )[0]
        .clone()
    };
    assert_eq!(
        run(true, &src),
        run(false, &packed),
        "strided Rope must equal packed rows bit-for-bit"
    );
}

#[test]
fn strided_qk_norm_rope_matches_packed_rows() {
    let (nh, hd, rd, rows) = (2usize, 8usize, 8usize, 2usize);
    let stride = 3 * nh * hd;
    let x_off = nh * hd;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(2, i)).collect();
    let weight: Vec<f32> = (0..hd).map(|i| 0.5 + pattern(3, i).abs() * 0.25).collect();
    let pos = vec![3.0f32, 7.0];
    let mut packed = vec![0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            for i in 0..hd {
                packed[(r * nh + h) * hd + i] = src[r * stride + x_off + h * hd + i];
            }
        }
    }
    let run = |strided: bool, data: &[f32]| -> Vec<u8> {
        let mut g = Graph::new();
        let n = if strided {
            rows * stride
        } else {
            rows * nh * hd
        };
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let p = g.input(TensorDesc::new(vec![rows], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F32));
        g.push(Op::QkNormRope {
            x,
            weight: w,
            positions: p,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: rd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: None,
            x_stride: if strided { stride as u32 } else { 0 },
            x_off: if strided { x_off as u32 } else { 0 },
            x_head_stride: if strided { hd as u32 } else { 0 },
        });
        run_cpu_graph(
            &g,
            &[
                (x, f32_bytes(data)),
                (w, f32_bytes(&weight)),
                (p, f32_bytes(&pos)),
            ],
            &[(dst, rows * nh * hd * 4)],
        )[0]
        .clone()
    };
    assert_eq!(
        run(true, &src),
        run(false, &packed),
        "strided QkNormRope must equal packed rows bit-for-bit"
    );
}

#[test]
fn bias_prologue_rope_matches_unfused_add_then_rope() {
    let (nh, hd, rows) = (2usize, 8usize, 2usize);
    let stride = 3 * nh * hd;
    let x_off = nh * hd;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(4, i)).collect();
    let bias: Vec<f32> = (0..nh * hd).map(|i| pattern(5, i)).collect();
    let pos = vec![3.0f32, 7.0];
    let mut packed = vec![0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            for i in 0..hd {
                let v = src[r * stride + x_off + h * hd + i];
                packed[(r * nh + h) * hd + i] = v + bias[h * hd + i];
            }
        }
    }
    let run = |with_bias: bool, data: &[f32]| -> Vec<u8> {
        let mut g = Graph::new();
        let n = if with_bias {
            rows * stride
        } else {
            rows * nh * hd
        };
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let p = g.input(TensorDesc::new(vec![rows], DType::F32));
        let b = with_bias.then(|| g.weight(TensorDesc::new(vec![nh * hd], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F32));
        g.push(Op::Rope {
            x,
            positions: p,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: if with_bias { stride as u32 } else { 0 },
            x_off: if with_bias { x_off as u32 } else { 0 },
            bias: b,
            neox: false,
            backward: false,
        });
        let mut bound = vec![(x, f32_bytes(data)), (p, f32_bytes(&pos))];
        if let Some(b) = b {
            bound.push((b, f32_bytes(&bias)));
        }
        run_cpu_graph(&g, &bound, &[(dst, rows * nh * hd * 4)])[0].clone()
    };
    assert_eq!(
        run(true, &src),
        run(false, &packed),
        "bias Rope must equal AddBias then Rope bit-for-bit"
    );
}

#[test]
fn strided_and_bias_write_kv_match_packed_cache_f16_and_q8() {
    let (rows, rs, stride, src_off) = (2usize, 64usize, 128usize, 32usize);
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(6, i)).collect();
    let bias: Vec<f32> = (0..rs).map(|i| pattern(7, i)).collect();
    let mut packed = vec![0f32; rows * rs];
    let mut packed_b = vec![0f32; rows * rs];
    for r in 0..rows {
        for c in 0..rs {
            let v = src[r * stride + src_off + c];
            packed[r * rs + c] = v;
            packed_b[r * rs + c] = v + bias[c];
        }
    }
    for dt in [DType::F16, DType::Q8_0] {
        let cache_bytes = match dt {
            DType::F16 => rows * rs * 2,
            _ => rows * rs + rows * rs / 32 * 2,
        };
        let run = |strided: bool, with_bias: bool, data: &[f32]| -> Vec<u8> {
            let mut g = Graph::new();
            let n = if strided { rows * stride } else { rows * rs };
            let s = g.input(TensorDesc::new(vec![n], DType::F32));
            let b = with_bias.then(|| g.weight(TensorDesc::new(vec![rs], DType::F32)));
            let cache = g.input(TensorDesc::new(vec![rows * rs], dt));
            g.push(Op::WriteKv {
                src: s,
                cache,
                rows: rows as u32,
                row_stride: rs as u32,
                pos: 0,
                src_off: if strided { src_off as u32 } else { 0 },
                src_stride: if strided { stride as u32 } else { 0 },
                bias: b,
            });
            let mut bound = vec![(s, f32_bytes(data)), (cache, vec![0u8; cache_bytes])];
            if let Some(b) = b {
                bound.push((b, f32_bytes(&bias)));
            }
            run_cpu_graph(&g, &bound, &[(cache, cache_bytes)])[0].clone()
        };
        assert_eq!(
            run(true, false, &src),
            run(false, false, &packed),
            "strided WriteKv {dt:?} must match packed cache bytes"
        );
        assert_eq!(
            run(true, true, &src),
            run(false, false, &packed_b),
            "bias WriteKv {dt:?} must match AddBias then store cache bytes"
        );
    }
}

/// `Op::RmsNormAdd` updates only rows `0..rows`, leaving trailing rows in `dst` untouched, and
/// refuses a `dst` or `x` buffer shorter than `rows * dim`.
#[test]
fn rmsnorm_add_updates_only_requested_rows_and_preserves_trailing_rows() {
    let be = CpuBackend::new();
    let (total_rows, active_rows, dim) = (4usize, 2usize, 4usize);
    let x_data: Vec<f32> = (0..total_rows * dim)
        .map(|i| (i as f32 + 1.0) * 0.5)
        .collect();
    let w_data: Vec<f32> = vec![1.0, 2.0, 0.5, -1.0];
    let dst_init: Vec<f32> = (0..total_rows * dim).map(|i| 100.0 + i as f32).collect();
    let eps = 1e-6f32;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let out = g.output(TensorDesc::new(vec![total_rows, dim], DType::F32));
    g.push(Op::RmsNormAdd {
        x,
        weight: w,
        dst,
        rows: active_rows as u32,
        dim: dim as u32,
        eps,
        scale: 1.0,
    });
    g.push(Op::Copy {
        src: dst,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: (total_rows * dim) as u32,
    });
    let upload = |v: &[f32]| {
        let b = be
            .alloc(std::mem::size_of_val(v), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let (xb, wb, db, ob) = (
        upload(&x_data),
        upload(&w_data),
        upload(&dst_init),
        be.alloc(total_rows * dim * 4, BufferUsage::Activations)
            .unwrap(),
    );
    let mut bind = Bindings::new();
    bind.bind(x, xb.as_ref());
    bind.bind(w, wb.as_ref());
    bind.bind(dst, db.as_ref());
    bind.bind(out, ob.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();

    let mut raw = vec![0u8; total_rows * dim * 4];
    be.download(ob.as_ref(), &mut raw).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

    for r in 0..active_rows {
        let xrow = &x_data[r * dim..(r + 1) * dim];
        let ss: f32 = xrow.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            let want = dst_init[r * dim + i] + xrow[i] * s * w_data[i];
            assert_eq!(
                got[r * dim + i].to_bits(),
                want.to_bits(),
                "row {r} col {i}"
            );
        }
    }
    // Trailing rows >= active_rows must remain completely untouched.
    assert_eq!(
        &got[active_rows * dim..],
        &dst_init[active_rows * dim..],
        "rows past `rows` were modified"
    );

    // Asking for more rows than `dst` holds returns an Err cleanly.
    let mut g_short = Graph::new();
    let xs = g_short.input(TensorDesc::new(vec![total_rows, dim], DType::F32));
    let ws = g_short.weight(TensorDesc::new(vec![dim], DType::F32));
    let ds = g_short.input(TensorDesc::new(vec![1, dim], DType::F32));
    g_short.push(Op::RmsNormAdd {
        x: xs,
        weight: ws,
        dst: ds,
        rows: 2,
        dim: dim as u32,
        eps,
        scale: 1.0,
    });
    let ds_buf = upload(&dst_init[..dim]);
    let mut bind_s = Bindings::new();
    bind_s.bind(xs, xb.as_ref());
    bind_s.bind(ws, wb.as_ref());
    bind_s.bind(ds, ds_buf.as_ref());
    let plan_s = be.compile(&g_short).unwrap();
    assert!(be.execute(plan_s.as_ref(), &bind_s).is_err());
}

/// `Op::RmsNormAdd::scale` applies `(dst + rmsnorm(x)*w) * scale`, matching a following `Op::Scale`.
#[test]
fn rmsnorm_add_scale_matches_norm_add_then_scale() {
    let be = CpuBackend::new();
    let (rows, dim) = (2usize, 8usize);
    let x_data: Vec<f32> = (0..rows * dim).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let w_data: Vec<f32> = (0..dim).map(|i| 0.5 + i as f32 * 0.1).collect();
    let dst_init: Vec<f32> = (0..rows * dim).map(|i| 1.0 - i as f32 * 0.125).collect();
    let eps = 1e-6f32;
    let scale = 0.5f32;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let out = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::RmsNormAdd {
        x,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps,
        scale,
    });
    g.push(Op::Copy {
        src: dst,
        src_off: 0,
        dst: out,
        dst_off: 0,
        n: (rows * dim) as u32,
    });
    let upload = |v: &[f32]| {
        let b = be
            .alloc(std::mem::size_of_val(v), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let (xb, wb, db, ob) = (
        upload(&x_data),
        upload(&w_data),
        upload(&dst_init),
        be.alloc(rows * dim * 4, BufferUsage::Activations).unwrap(),
    );
    let mut bind = Bindings::new();
    bind.bind(x, xb.as_ref());
    bind.bind(w, wb.as_ref());
    bind.bind(dst, db.as_ref());
    bind.bind(out, ob.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind).unwrap();
    let mut raw = vec![0u8; rows * dim * 4];
    be.download(ob.as_ref(), &mut raw).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();
    for r in 0..rows {
        let xrow = &x_data[r * dim..(r + 1) * dim];
        let ss: f32 = xrow.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            let v = dst_init[r * dim + i] + xrow[i] * s * w_data[i];
            let want = v * scale;
            assert_eq!(
                got[r * dim + i].to_bits(),
                want.to_bits(),
                "row {r} col {i}"
            );
        }
    }
}

/// Fused `RmsNorm` + in-place `ActQuant` is bit-identical to the unfused pair, for decode and
/// prefill and for in-place (`x == dst`) and out-of-place norms.
#[test]
fn fused_rmsnorm_act_quant_matches_unfused_bit_for_bit() {
    use std::sync::Arc;
    let fused_be = CpuBackend::new_with(Arc::new(infr_core::config::Config::default()));
    let mut cfg_unfused = infr_core::config::Config::default();
    cfg_unfused.kernels.cpu.fuse = false;
    let unfused_be = CpuBackend::new_with(Arc::new(cfg_unfused));
    let eps = 1e-6f32;
    let w_all: Vec<f32> = (0..256)
        .map(|i| ((i as f32) * 0.013).sin() * 1.3 + 0.2)
        .collect();
    for (rows, dim) in [(1usize, 64usize), (1, 256), (4, 128), (8, 256)] {
        for in_place in [false, true] {
            let x_data: Vec<f32> = (0..rows * dim)
                .map(|i| ((i as f32) * 0.017 + 0.05).sin() * 3.0)
                .collect();
            let w_data = &w_all[..dim];
            let build = || {
                let mut g = Graph::new();
                let src = g.input(TensorDesc::new(vec![rows * dim], DType::F32));
                let dst = g.internal(TensorDesc::new(vec![rows * dim], DType::F32));
                let x = if in_place {
                    g.push(Op::Copy {
                        src,
                        src_off: 0,
                        dst,
                        dst_off: 0,
                        n: (rows * dim) as u32,
                    });
                    dst
                } else {
                    src
                };
                let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
                let out = g.output(TensorDesc::new(vec![rows * dim], DType::F32));
                g.push(Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows: rows as u32,
                    dim: dim as u32,
                    eps,
                });
                g.push(Op::ActQuant {
                    x: dst,
                    dst,
                    rows: rows as u32,
                    dim: dim as u32,
                });
                g.push(Op::Copy {
                    src: dst,
                    src_off: 0,
                    dst: out,
                    dst_off: 0,
                    n: (rows * dim) as u32,
                });
                (g, src, w, out)
            };
            let run = |be: &CpuBackend,
                       g: Graph,
                       src: TensorId,
                       w: TensorId,
                       out: TensorId|
             -> Vec<f32> {
                let xb = be
                    .alloc(x_data.len() * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(xb.as_ref(), bytemuck::cast_slice(&x_data))
                    .unwrap();
                let wb = be
                    .alloc(w_data.len() * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(wb.as_ref(), bytemuck::cast_slice(w_data))
                    .unwrap();
                let ob = be.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
                let mut b = Bindings::new();
                b.bind(src, xb.as_ref());
                b.bind(w, wb.as_ref());
                b.bind(out, ob.as_ref());
                let plan = be.compile(&g).unwrap();
                be.execute(plan.as_ref(), &b).unwrap();
                let mut raw = vec![0u8; rows * dim * 4];
                be.download(ob.as_ref(), &mut raw).unwrap();
                bytemuck::cast_slice::<u8, f32>(&raw).to_vec()
            };
            let (gf, sf, wf, of) = build();
            let norm_idx = usize::from(in_place);
            let fp = plan_cpu_fusions(&gf);
            assert_eq!(
                fp.rmsnorm_act_quant.get(&norm_idx),
                Some(&(norm_idx + 1)),
                "pair not planned for rows={rows} dim={dim} in_place={in_place}"
            );
            assert!(fp.skip.contains(&(norm_idx + 1)));
            let got = run(&fused_be, gf, sf, wf, of);
            let (gu, su, wu, ou) = build();
            let want = run(&unfused_be, gu, su, wu, ou);
            assert_eq!(
                got, want,
                "fused rmsnorm+act_quant differs from unfused rows={rows} dim={dim} in_place={in_place}"
            );
        }
    }
}

#[test]
fn ple_gate_copysign_and_sgn_differ_only_at_zero_dot_product() {
    let run = |copysign: bool| -> Vec<f32> {
        let (rows, hc, ne) = (1usize, 3usize, 2usize);
        let mut g = Graph::new();
        let key = g.input(TensorDesc::new(vec![rows, hc, ne], DType::F32));
        let query = g.input(TensorDesc::new(vec![rows, hc, ne], DType::F32));
        let value = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, hc, ne], DType::F32));
        g.push(Op::PleGate {
            key,
            query,
            value,
            hc_scale: None,
            valid: None,
            dst,
            rows: rows as u32,
            hc: hc as u32,
            n_embd: ne as u32,
            copysign,
        });
        let k = [2.0f32, 0.0, 0.0, 0.0, -2.0, 0.0];
        let q = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let v = [1.0f32, 2.0];
        let raw = run_cpu_graph(
            &g,
            &[
                (key, f32_bytes(&k)),
                (query, f32_bytes(&q)),
                (value, f32_bytes(&v)),
            ],
            &[(dst, rows * hc * ne * 4)],
        );
        bytemuck::cast_slice::<u8, f32>(&raw[0]).to_vec()
    };
    let sgn_out = run(false);
    let copy_out = run(true);
    // Stream 0 (+dot) and stream 2 (-dot) agree bit-for-bit.
    assert_eq!(sgn_out[0..2], copy_out[0..2]);
    assert_eq!(sgn_out[4..6], copy_out[4..6]);
    // Stream 1 (zero dot): sgn(0) = 0 -> sigmoid(0) = 0.5, copysign(+1, 0) -> sigmoid(1e-3).
    assert!((sgn_out[2] - 0.5).abs() < 1e-7);
    let want_zero_copy = 1.0 / (1.0 + (-1.0e-3f32).exp());
    assert!((copy_out[2] - want_zero_copy).abs() < 1e-7);
    assert!((copy_out[3] - 2.0 * want_zero_copy).abs() < 1e-7);
}

#[test]
fn ple_gate_applies_hc_scale_offset_and_zeroes_invalid_tokens() {
    let (rows, hc, ne) = (2usize, 2usize, 2usize);
    let mut g = Graph::new();
    let key = g.input(TensorDesc::new(vec![rows, hc, ne], DType::F32));
    let query = g.input(TensorDesc::new(vec![rows, hc, ne], DType::F32));
    let value = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let hc_scale = g.weight(TensorDesc::new(vec![hc, ne], DType::F32));
    let valid = g.input(TensorDesc::new(vec![rows], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, hc, ne], DType::F32));
    g.push(Op::PleGate {
        key,
        query,
        value,
        hc_scale: Some(hc_scale),
        valid: Some(valid),
        dst,
        rows: rows as u32,
        hc: hc as u32,
        n_embd: ne as u32,
        copysign: true,
    });
    let k = vec![0.0f32; rows * hc * ne];
    let q = vec![1.0f32; rows * hc * ne];
    let v = [1.5f32, -2.0, 3.0, 4.0];
    let hs = [0.25f32, -0.5, 1.0, 0.0];
    let valid_v = [1.0f32, 0.0];
    let raw = run_cpu_graph(
        &g,
        &[
            (key, f32_bytes(&k)),
            (query, f32_bytes(&q)),
            (value, f32_bytes(&v)),
            (hc_scale, f32_bytes(&hs)),
            (valid, f32_bytes(&valid_v)),
        ],
        &[(dst, rows * hc * ne * 4)],
    );
    let out = bytemuck::cast_slice::<u8, f32>(&raw[0]);
    let g0 = 1.0 / (1.0 + (-1.0e-3f32).exp());
    assert!((out[0] - 1.5 * (g0 + 0.25)).abs() < 1e-6);
    assert!((out[1] - (-2.0) * (g0 - 0.5)).abs() < 1e-6);
    assert!((out[2] - 1.5 * (g0 + 1.0)).abs() < 1e-6);
    assert!((out[3] - (-2.0) * g0).abs() < 1e-6);
    assert_eq!(&out[4..8], &[0.0, 0.0, 0.0, 0.0]);
}

/// `Op::AttnRes` normalizes each checkpoint and `cur` by RMSNorm, scores with `score_w`,
/// softmaxes across sources, and blends the raw vectors (including when `dst` aliases `cur`).
#[test]
fn attn_res_blends_raw_checkpoints_with_rms_scored_softmax() {
    let (rows, n_ckpt, ne, eps) = (2usize, 2usize, 4usize, 1e-5f32);
    let bank_vals = vec![
        1.0, -2.0, 0.5, 1.5, // ckpt 0, row 0
        -1.0, 0.5, 2.0, -0.5, // ckpt 0, row 1
        0.25, 0.5, -1.0, 2.0, // ckpt 1, row 0
        1.5, -1.5, 0.25, 0.75, // ckpt 1, row 1
    ];
    let cur_vals = vec![
        0.5, 1.0, -1.5, 0.25, // row 0
        -0.5, 2.0, 0.5, -1.0, // row 1
    ];
    let score_w_vals = vec![0.4f32, -0.3, 0.7, 0.2];

    for alias_cur in [false, true] {
        let mut g = Graph::default();
        let bank = g.input(TensorDesc::new(vec![n_ckpt, rows, ne], DType::F32));
        let cur = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let score_w = g.weight(TensorDesc::new(vec![ne], DType::F32));
        let dst = if alias_cur {
            cur
        } else {
            g.output(TensorDesc::new(vec![rows, ne], DType::F32))
        };
        g.push(Op::AttnRes {
            bank,
            cur,
            score_w,
            dst,
            rows: rows as u32,
            n_ckpt: n_ckpt as u32,
            n_embd: ne as u32,
            eps,
        });
        let be = CpuBackend::new();
        let plan = be.compile(&g).expect("compile");
        let bank_buf = be
            .alloc(bank_vals.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(bank_buf.as_ref(), &f32_bytes(&bank_vals))
            .unwrap();
        let cur_buf = be
            .alloc(cur_vals.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(cur_buf.as_ref(), &f32_bytes(&cur_vals)).unwrap();
        let w_buf = be
            .alloc(score_w_vals.len() * 4, BufferUsage::Weights)
            .unwrap();
        be.upload(w_buf.as_ref(), &f32_bytes(&score_w_vals))
            .unwrap();
        let out_buf = (!alias_cur).then(|| {
            be.alloc(rows * ne * 4, BufferUsage::Activations)
                .expect("alloc")
        });
        let mut b = Bindings::new();
        b.bind(bank, bank_buf.as_ref());
        b.bind(cur, cur_buf.as_ref());
        b.bind(score_w, w_buf.as_ref());
        if let Some(ob) = out_buf.as_ref() {
            b.bind(dst, ob.as_ref());
        }
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut raw = vec![0u8; rows * ne * 4];
        be.download(
            out_buf.as_deref().unwrap_or_else(|| cur_buf.as_ref()),
            &mut raw,
        )
        .unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&raw);
        for t in 0..rows {
            let mut scores = vec![0.0f64; n_ckpt + 1];
            for (s, sc) in scores.iter_mut().enumerate() {
                let v = if s < n_ckpt {
                    &bank_vals[(s * rows + t) * ne..(s * rows + t) * ne + ne]
                } else {
                    &cur_vals[t * ne..t * ne + ne]
                };
                let ss: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / ne as f64;
                let inv_rms = 1.0 / (ss + eps as f64).sqrt();
                *sc = v
                    .iter()
                    .zip(&score_w_vals)
                    .map(|(&x, &w)| (x as f64 * inv_rms) * w as f64)
                    .sum();
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for i in 0..ne {
                let mut want = 0.0f64;
                for s in 0..n_ckpt {
                    want += bank_vals[(s * rows + t) * ne + i] as f64 * (exps[s] / sum);
                }
                want += cur_vals[t * ne + i] as f64 * (exps[n_ckpt] / sum);
                let g = got[t * ne + i] as f64;
                assert!(
                    (g - want).abs() < 1e-6,
                    "alias={alias_cur} row={t} col={i}: got {g}, want {want}"
                );
            }
        }
    }
}
