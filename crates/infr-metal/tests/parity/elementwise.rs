//! Add, scale, softcap and copy.

use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn add_parity() {
    let n = 4096usize;
    let mut g = Graph::new();
    let a = g.input(TensorDesc::new(vec![n], DType::F32));
    let b = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Add {
        a,
        b,
        dst,
        n: n as u32,
    });
    let bound = vec![
        (a, f32_bytes(&rand_f32(n, 1))),
        (b, f32_bytes(&rand_f32(n, 2))),
    ];
    assert_parity(&g, &bound, dst, n, 0.0);
}

// Broadcast bias add (Qwen2/2.5 q/k/v `Wx + b`): `dst[r*n+c] = x[r*n+c] + bias[c]`. `bias` is a
// bound weight; `n=7` (not a 64-wide-workgroup multiple) exercises the `% n` broadcast + the tail.
// Exact (both backends do f32 x + f32 bias), so tol 0.
#[test]
#[ignore = "requires a Metal GPU"]
fn add_bias_parity() {
    let (rows, n) = (5usize, 7usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, n], DType::F32));
    let bias = g.weight(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, n], DType::F32));
    g.push(Op::AddBias {
        x,
        bias,
        dst,
        rows: rows as u32,
        n: n as u32,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * n, 71))),
        (bias, f32_bytes(&rand_f32(n, 72))),
    ];
    assert_parity(&g, &bound, dst, rows * n, 0.0);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn scale_parity() {
    let n = 4096usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Scale {
        x,
        dst,
        s: 0.125,
        n: n as u32,
    });
    let bound = vec![(x, f32_bytes(&rand_f32(n, 3)))];
    assert_parity(&g, &bound, dst, n, 0.0);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn softcap_parity() {
    let n = 4096usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Softcap {
        x,
        dst,
        cap: 30.0,
        n: n as u32,
    });
    // scale inputs up so tanh saturation is exercised
    let xs: Vec<f32> = rand_f32(n, 4).iter().map(|v| v * 60.0).collect();
    let bound = vec![(x, f32_bytes(&xs))];
    assert_parity(&g, &bound, dst, n, 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn copy_parity() {
    let n = 4096usize;
    let (src_off, dst_off, cnt) = (1000usize, 64usize, 2048usize);
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![n], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Copy {
        src,
        src_off: src_off as u32,
        dst,
        dst_off: dst_off as u32,
        n: cnt as u32,
    });
    let bound = vec![(src, f32_bytes(&rand_f32(n, 5)))];
    assert_parity(&g, &bound, dst, n, 0.0);
}
