use super::*;
use infr_core::tensor::TensorDesc;

/// With `general.alignment` below 4 an F32 or I32 tensor can start at an address that is
/// not 4-aligned; reading it must decode, not panic in a cast.
#[test]
fn misaligned_tensor_bytes_decode() {
    let want = [1.5f32, -2.0, 3.25];
    let mut buf = vec![0u8; size_of_val(&want) + 4];
    let start = (1..4)
        .find(|&o| !(buf.as_ptr() as usize + o).is_multiple_of(4))
        .unwrap();
    let end = start + size_of_val(&want);
    for (i, v) in want.iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::F32), want);
    assert_eq!(&*f32_row(&buf[start..end]), &want[..]);
    assert_eq!(dequant_cache_prefix(&buf[start..end], DType::F32, 3), want);
    for (i, v) in [7i32, -1, 3].iter().enumerate() {
        buf[start + 4 * i..start + 4 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(bytes_to_f32(&buf[start..end], DType::I32), [7.0, -1.0, 3.0]);

    let f16_vals: Vec<half::f16> = want.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut f16_buf = vec![0u8; f16_vals.len() * 2 + 4];
    let f16_start = (1..=2)
        .find(|&o| !(f16_buf.as_ptr() as usize + o).is_multiple_of(2))
        .unwrap();
    for (i, v) in f16_vals.iter().enumerate() {
        f16_buf[f16_start + 2 * i..f16_start + 2 * (i + 1)].copy_from_slice(&v.to_le_bytes());
    }
    let f16_want: Vec<f32> = f16_vals.iter().map(|v| v.to_f32()).collect();
    assert_eq!(
        dequant_cache_prefix(
            &f16_buf[f16_start..f16_start + f16_vals.len() * 2],
            DType::F16,
            f16_vals.len()
        ),
        f16_want
    );
}

/// Run `g` with every one of `bound` bound to the backend's smallest buffer, what an empty
/// tensor gets: it holds no whole block.
fn run_with_minimum_buffers(g: &infr_core::graph::Graph, bound: &[TensorId]) {
    let be = CpuBackend::new();
    let buffers: Vec<_> = bound
        .iter()
        .map(|_| be.alloc(0, BufferUsage::Activations).unwrap())
        .collect();
    let mut b = Bindings::new();
    for (&id, buffer) in bound.iter().zip(&buffers) {
        b.bind(id, buffer.as_ref());
    }
    be.execute(be.compile(g).unwrap().as_ref(), &b).unwrap();
}

#[test]
fn an_empty_quantized_input_is_read_as_empty() {
    let mut g = infr_core::graph::Graph::new();
    let x = g.input(TensorDesc::new(vec![0, 32], DType::Q4_0));
    let dst = g.internal(TensorDesc::new(vec![0], DType::F32));
    g.push(Op::Scale {
        x,
        dst,
        s: 2.0,
        n: 0,
    });
    run_with_minimum_buffers(&g, &[x]);
}

#[test]
fn an_empty_quantized_weight_is_read_as_empty() {
    let mut g = infr_core::graph::Graph::new();
    let x = g.input(TensorDesc::new(vec![0, 32], DType::F32));
    let vec = g.weight(TensorDesc::new(vec![0], DType::Q4_0));
    let dst = g.internal(TensorDesc::new(vec![0, 32], DType::F32));
    g.push(Op::MulVec {
        x,
        vec,
        dst,
        rows: 0,
        n: 32,
    });
    run_with_minimum_buffers(&g, &[x, vec]);
}
