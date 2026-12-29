#![cfg(not(target_os = "macos"))]
//! GPU parity for the strided and bias-prologue `QkNormRope`, `Rope` and `WriteKv`
//! builds, compared bit-for-bit against the packed unfused equivalent on the same device.

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_vulkan::VulkanBackend;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn pattern(seed: usize, i: usize) -> f32 {
    ((seed * 37 + i * 13 + i * i * 7) % 97) as f32 / 16.0 - 3.0
}

/// Per-pair RoPE frequency divisors, none of them one past the first pair.
fn freq_factors(hd: usize) -> Vec<f32> {
    (0..hd / 2).map(|p| 1.0 + p as f32 * 0.25).collect()
}

/// Run `g` over `bound` inputs and `reads` buffers (allocating a zero buffer for a read id not
/// already in `bound`), returning each read buffer's bytes in order.
fn run_graph(
    be: &VulkanBackend,
    g: &Graph,
    bound: &[(TensorId, Vec<u8>, BufferUsage)],
    reads: &[(TensorId, usize, BufferUsage)],
) -> Vec<Vec<u8>> {
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes, usage) in bound {
        let b = be.alloc(bytes.len(), *usage).expect("alloc input");
        be.upload(b.as_ref(), bytes).expect("upload input");
        bufs.push((*id, b));
    }
    for &(id, nbytes, usage) in reads {
        if bufs.iter().any(|(tid, _)| *tid == id) {
            continue;
        }
        let b = be.alloc(nbytes, usage).expect("alloc output");
        be.upload(b.as_ref(), &vec![0u8; nbytes])
            .expect("zero output");
        bufs.push((id, b));
    }
    let mut binding = Bindings::new();
    for (id, b) in &bufs {
        binding.bind(*id, b.as_ref());
    }
    let plan = be.compile(g).expect("compile");
    be.execute(plan.as_ref(), &binding).expect("execute");
    reads
        .iter()
        .map(|&(id, nbytes, _)| {
            let b = bufs.iter().find(|(tid, _)| *tid == id).unwrap().1.as_ref();
            let mut raw = vec![0u8; nbytes];
            be.download(b, &mut raw).expect("download");
            raw
        })
        .collect()
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn strided_and_bias_rope_match_packed_on_gpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nh, hd) = (2usize, 2usize, 64usize);
    let stride = 3 * nh * hd;
    let x_off = nh * hd;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(1, i)).collect();
    let bias: Vec<f32> = (0..nh * hd).map(|i| pattern(2, i)).collect();
    let pos = vec![3i32; rows];
    let mut packed = vec![0f32; rows * nh * hd];
    let mut packed_b = vec![0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            for i in 0..hd {
                let v = src[r * stride + x_off + h * hd + i];
                packed[(r * nh + h) * hd + i] = v;
                packed_b[(r * nh + h) * hd + i] = v + bias[h * hd + i];
            }
        }
    }
    let run = |strided: bool, with_bias: bool, data: &[f32]| -> Vec<u8> {
        let mut g = Graph::new();
        let n = if strided {
            rows * stride
        } else {
            rows * nh * hd
        };
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let p = g.input(TensorDesc::new(vec![rows], DType::I32));
        let b = with_bias.then(|| g.weight(TensorDesc::new(vec![nh * hd], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F16));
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
            bias: b,
            neox: false,
            backward: false,
        });
        let mut bound = vec![
            (x, f32_bytes(data), BufferUsage::Activations),
            (p, i32_bytes(&pos), BufferUsage::Activations),
        ];
        if let Some(b) = b {
            bound.push((b, f32_bytes(&bias), BufferUsage::Weights));
        }
        run_graph(
            &be,
            &g,
            &bound,
            &[(dst, rows * nh * hd * 2, BufferUsage::Readback)],
        )[0]
        .clone()
    };
    assert_eq!(
        run(true, false, &src),
        run(false, false, &packed),
        "strided Rope must match packed on GPU"
    );
    assert_eq!(
        run(true, true, &src),
        run(false, false, &packed_b),
        "bias Rope must match AddBias then Rope on GPU"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn strided_qk_norm_rope_matches_packed_on_gpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nh, hd) = (2usize, 2usize, 64usize);
    let stride = 3 * nh * hd;
    let x_off = nh * hd;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(3, i)).collect();
    let weight: Vec<f32> = (0..hd).map(|i| 0.5 + pattern(4, i).abs() * 0.25).collect();
    let factors = freq_factors(hd);
    let pos = vec![3i32; rows];
    let mut packed = vec![0f32; rows * nh * hd];
    for r in 0..rows {
        for h in 0..nh {
            for i in 0..hd {
                packed[(r * nh + h) * hd + i] = src[r * stride + x_off + h * hd + i];
            }
        }
    }
    let run = |strided: bool, with_ff: bool, data: &[f32]| -> Vec<u8> {
        let mut g = Graph::new();
        let n = if strided {
            rows * stride
        } else {
            rows * nh * hd
        };
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let p = g.input(TensorDesc::new(vec![rows], DType::I32));
        let f = with_ff.then(|| g.weight(TensorDesc::new(vec![hd / 2], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        g.push(Op::QkNormRope {
            x,
            weight: w,
            positions: p,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: f,
            x_stride: if strided { stride as u32 } else { 0 },
            x_off: if strided { x_off as u32 } else { 0 },
            x_head_stride: if strided { hd as u32 } else { 0 },
        });
        let mut bound = vec![
            (x, f32_bytes(data), BufferUsage::Activations),
            (w, f32_bytes(&weight), BufferUsage::Weights),
            (p, i32_bytes(&pos), BufferUsage::Activations),
        ];
        if let Some(f) = f {
            bound.push((f, f32_bytes(&factors), BufferUsage::Weights));
        }
        run_graph(
            &be,
            &g,
            &bound,
            &[(dst, rows * nh * hd * 2, BufferUsage::Readback)],
        )[0]
        .clone()
    };
    for with_ff in [false, true] {
        assert_eq!(
            run(true, with_ff, &src),
            run(false, with_ff, &packed),
            "strided QkNormRope ff={with_ff} must match packed on GPU"
        );
    }
    assert_ne!(
        run(false, true, &packed),
        run(false, false, &packed),
        "the frequency factors must change the rotation"
    );
}

fn cache_bytes(dt: DType, elems: usize) -> usize {
    match dt {
        DType::F16 => elems * 2,
        DType::Q8_0 => elems + elems / 32 * 2,
        _ => panic!("unsupported cache dtype {dt:?}"),
    }
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn strided_and_bias_write_kv_match_packed_on_gpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, rs, stride, src_off) = (2usize, 64usize, 128usize, 32usize);
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(5, i)).collect();
    let bias: Vec<f32> = (0..rs).map(|i| pattern(6, i)).collect();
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
        let bytes = cache_bytes(dt, rows * rs);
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
            let mut bound = vec![
                (s, f32_bytes(data), BufferUsage::Activations),
                (cache, vec![0u8; bytes], BufferUsage::KvCache),
            ];
            if let Some(b) = b {
                bound.push((b, f32_bytes(&bias), BufferUsage::Weights));
            }
            run_graph(&be, &g, &bound, &[(cache, bytes, BufferUsage::KvCache)])[0].clone()
        };
        assert_eq!(
            run(true, false, &src),
            run(false, false, &packed),
            "strided WriteKv {dt:?} must match packed cache bytes on GPU"
        );
        assert_eq!(
            run(true, true, &src),
            run(false, false, &packed_b),
            "bias WriteKv {dt:?} must match AddBias then store on GPU"
        );
    }
}

/// A fused `Rope(bias, stride) → WriteKv` (the bias+stride prologue folded into the KV
/// write) matches the unfused packed `Rope → WriteKv`, for both f16 and Q8_0 caches.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn bias_strided_rope_write_kv_matches_unfused_on_gpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nh, hd, cap_rows) = (2usize, 2usize, 64usize, 4usize);
    let rs = nh * hd;
    let stride = 3 * rs;
    let x_off = rs;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(7, i)).collect();
    let bias: Vec<f32> = (0..rs).map(|i| pattern(8, i)).collect();
    let pos = vec![1i32; rows];
    let mut packed_b = vec![0f32; rows * rs];
    for r in 0..rows {
        for c in 0..rs {
            packed_b[r * rs + c] = src[r * stride + x_off + c] + bias[c];
        }
    }
    for dt in [DType::F16, DType::Q8_0] {
        let elems = cap_rows * rs;
        let bytes = cache_bytes(dt, elems);
        let run = |strided_bias: bool, data: &[f32]| -> Vec<u8> {
            let mut g = Graph::new();
            let n = if strided_bias {
                rows * stride
            } else {
                rows * rs
            };
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let p = g.input(TensorDesc::new(vec![rows], DType::I32));
            let b = strided_bias.then(|| g.weight(TensorDesc::new(vec![rs], DType::F32)));
            let k16 = g.internal(TensorDesc::new(vec![rows * rs], DType::F16));
            let cache = g.input(TensorDesc::new(vec![elems], dt));
            g.push(Op::Rope {
                x,
                positions: p,
                dst: k16,
                rows: rows as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                freq_factors: None,
                x_stride: if strided_bias { stride as u32 } else { 0 },
                x_off: if strided_bias { x_off as u32 } else { 0 },
                bias: b,
                neox: false,
                backward: false,
            });
            g.push(Op::WriteKv {
                src: k16,
                cache,
                rows: rows as u32,
                row_stride: rs as u32,
                pos: 1,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            let mut bound = vec![
                (x, f32_bytes(data), BufferUsage::Activations),
                (p, i32_bytes(&pos), BufferUsage::Activations),
                (cache, vec![0u8; bytes], BufferUsage::KvCache),
            ];
            if let Some(b) = b {
                bound.push((b, f32_bytes(&bias), BufferUsage::Weights));
            }
            run_graph(&be, &g, &bound, &[(cache, bytes, BufferUsage::KvCache)])[0].clone()
        };
        assert_eq!(
            run(true, &src),
            run(false, &packed_b),
            "bias+strided fused Rope→WriteKv {dt:?} must match packed unfused"
        );
    }
}

/// A fused `QkNormRope(x_stride, x_off) → WriteKv` matches the unfused packed
/// `QkNormRope → WriteKv`, for both f16 and Q8_0 caches.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn strided_qk_norm_rope_write_kv_matches_unfused_on_gpu() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, nh, hd, cap_rows) = (2usize, 2usize, 64usize, 4usize);
    let rs = nh * hd;
    let stride = 3 * rs;
    let x_off = rs;
    let src: Vec<f32> = (0..rows * stride).map(|i| pattern(9, i)).collect();
    let weight: Vec<f32> = (0..hd).map(|i| 0.5 + pattern(10, i).abs() * 0.25).collect();
    let factors = freq_factors(hd);
    let pos = vec![1i32; rows];
    let mut packed = vec![0f32; rows * rs];
    for r in 0..rows {
        for c in 0..rs {
            packed[r * rs + c] = src[r * stride + x_off + c];
        }
    }
    for dt in [DType::F16, DType::Q8_0] {
        let elems = cap_rows * rs;
        let bytes = cache_bytes(dt, elems);
        let run = |strided: bool, with_ff: bool, data: &[f32]| -> Vec<u8> {
            let mut g = Graph::new();
            let n = if strided { rows * stride } else { rows * rs };
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let p = g.input(TensorDesc::new(vec![rows], DType::I32));
            let f = with_ff.then(|| g.weight(TensorDesc::new(vec![hd / 2], DType::F32)));
            let k16 = g.internal(TensorDesc::new(vec![rows * rs], DType::F16));
            let cache = g.input(TensorDesc::new(vec![elems], dt));
            g.push(Op::QkNormRope {
                x,
                weight: w,
                positions: p,
                dst: k16,
                rows: rows as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: f,
                x_stride: if strided { stride as u32 } else { 0 },
                x_off: if strided { x_off as u32 } else { 0 },
                x_head_stride: if strided { hd as u32 } else { 0 },
            });
            g.push(Op::WriteKv {
                src: k16,
                cache,
                rows: rows as u32,
                row_stride: rs as u32,
                pos: 1,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            let mut bound = vec![
                (x, f32_bytes(data), BufferUsage::Activations),
                (w, f32_bytes(&weight), BufferUsage::Weights),
                (p, i32_bytes(&pos), BufferUsage::Activations),
                (cache, vec![0u8; bytes], BufferUsage::KvCache),
            ];
            if let Some(f) = f {
                bound.push((f, f32_bytes(&factors), BufferUsage::Weights));
            }
            run_graph(&be, &g, &bound, &[(cache, bytes, BufferUsage::KvCache)])[0].clone()
        };
        for with_ff in [false, true] {
            assert_eq!(
                run(true, with_ff, &src),
                run(false, with_ff, &packed),
                "strided fused QkNormRope→WriteKv {dt:?} ff={with_ff} must match packed unfused"
            );
        }
        assert_ne!(
            run(false, true, &packed),
            run(false, false, &packed),
            "{dt:?}: the frequency factors must change the written row"
        );
    }
}
