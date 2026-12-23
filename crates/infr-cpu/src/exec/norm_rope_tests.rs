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

#[test]
fn strided_rope_is_refused() {
    let (g, bound, dst) = strided_head_op(true);
    let got = refusal_of(&g, &bound, dst);
    assert!(got.contains("strided x is not supported"), "{got}");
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
    });
    let ds_buf = upload(&dst_init[..dim]);
    let mut bind_s = Bindings::new();
    bind_s.bind(xs, xb.as_ref());
    bind_s.bind(ws, wb.as_ref());
    bind_s.bind(ds, ds_buf.as_ref());
    let plan_s = be.compile(&g_short).unwrap();
    assert!(be.execute(plan_s.as_ref(), &bind_s).is_err());
}
