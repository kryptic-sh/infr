use super::*;
use infr_core::tensor::TensorDesc;

/// `Op::SoftmaxLinear` computes `exp(x·t − max) / z` per row and projects it onto the f16
/// weight: the same numbers as an `Op::Softmax` (from the row max and Z) followed by an
/// `Op::Linear` on the same weight, and a `scale_buf` overrides the baked `scale`.
#[test]
fn softmax_linear_matches_softmax_then_linear() {
    use half::f16;
    let be = CpuBackend::new();
    let upload = |bytes: &[u8]| {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rows, vocab, ne) = (3usize, 64usize, 8usize);
    let seed = |i: usize| ((i as u32).wrapping_mul(2654435761) >> 16) as i16 as f32 / 32768.0;
    let x: Vec<f32> = (0..rows * vocab).map(|i| seed(i) * 4.0).collect();
    let w16: Vec<u16> = (0..ne * vocab)
        .map(|i| f16::from_f32(seed(i + 17) * 0.5).to_bits())
        .collect();
    let w_bytes: Vec<u8> = w16.iter().flat_map(|b| b.to_le_bytes()).collect();
    let (t, baked) = (1.75f32, 0.5f32);

    // A fused graph, and the reference `Softmax` (scaled by `t`) + `Linear` chain.
    let mut fused = Graph::new();
    let fx = fused.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let fw = fused.weight(TensorDesc::new(vec![ne, vocab], DType::F16));
    let fmax = fused.input(TensorDesc::new(vec![rows], DType::F32));
    let fz = fused.input(TensorDesc::new(vec![rows], DType::F32));
    let fsb = fused.input(TensorDesc::new(vec![1], DType::F32));
    let fdst = fused.output(TensorDesc::new(vec![rows, ne], DType::F32));
    fused.push(Op::SoftmaxLinear {
        x: fx,
        weight: fw,
        max: fmax,
        z: fz,
        dst: fdst,
        scale: baked,
        scale_buf: Some(fsb),
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
    });

    // The row max and Z of `x * t` in the reference's own order.
    let mut max = vec![0f32; rows];
    let mut z = vec![0f32; rows];
    for r in 0..rows {
        let row = &x[r * vocab..(r + 1) * vocab];
        let m = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * t));
        let mut e = vec![0f32; vocab];
        for (ev, &v) in e.iter_mut().zip(row) {
            *ev = v * t - m;
        }
        infr_core::math::exp_slice(&mut e);
        max[r] = m;
        z[r] = e.iter().sum();
    }

    let mut plain = Graph::new();
    let px = plain.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let pw = plain.weight(TensorDesc::new(vec![ne, vocab], DType::F16));
    let pprobs = plain.internal(TensorDesc::new(vec![rows, vocab], DType::F32));
    let pdst = plain.output(TensorDesc::new(vec![rows, ne], DType::F32));
    plain.push(Op::Softmax {
        x: px,
        dst: pprobs,
        rows: rows as u32,
        dim: vocab as u32,
        scale: t,
        scale_buf: None,
    });
    plain.push(Op::Linear {
        x: pprobs,
        weight: pw,
        dst: pdst,
        m: rows as u32,
        in_f: vocab as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let xb = upload(bytemuck::cast_slice(&x));
    let wb = upload(&w_bytes);
    let mb = upload(bytemuck::cast_slice(&max));
    let zb = upload(bytemuck::cast_slice(&z));
    let sb = upload(bytemuck::cast_slice(&[t]));
    let dstb = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(fx, xb.as_ref());
    bind.bind(fw, wb.as_ref());
    bind.bind(fmax, mb.as_ref());
    bind.bind(fz, zb.as_ref());
    bind.bind(fsb, sb.as_ref());
    bind.bind(fdst, dstb.as_ref());
    be.execute(be.compile(&fused).unwrap().as_ref(), &bind)
        .unwrap();
    let mut raw = vec![0u8; rows * ne * 4];
    be.download(dstb.as_ref(), &mut raw).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

    let pdstb = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(px, xb.as_ref());
    bind.bind(pw, wb.as_ref());
    bind.bind(pdst, pdstb.as_ref());
    be.execute(be.compile(&plain).unwrap().as_ref(), &bind)
        .unwrap();
    let mut raw = vec![0u8; rows * ne * 4];
    be.download(pdstb.as_ref(), &mut raw).unwrap();
    let want: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

    // `Softmax` multiplies by the reciprocal of its denominator where the fused op divides by
    // `z`: the two agree to a few ULPs of each output.
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * w.abs().max(1e-3),
            "element {i}: fused {g} vs softmax+linear {w}"
        );
    }
}

/// An oversized weight (more elements than `ne × vocab`) is read at the row stride
/// `bytes / (numel / vocab)` — rows `0..ne` of a `[rows, vocab]` layout, as the Vulkan lowering
/// reads them — not at `bytes / ne`: a wrong stride would read past row 0's end (a panic in the
/// dot) or mix the trailing rows into the output.
#[test]
fn softmax_linear_reads_the_first_rows_of_an_oversized_weight() {
    use half::f16;
    let be = CpuBackend::new();
    let upload = |bytes: &[u8]| {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rows, vocab, ne) = (2usize, 16usize, 4usize);
    let extra = 3usize; // trailing rows the op must not read into its output
    let seed = |i: usize| ((i as u32).wrapping_mul(2654435761) >> 16) as i16 as f32 / 32768.0;
    let x: Vec<f32> = (0..rows * vocab).map(|i| seed(i) * 4.0).collect();
    let w16: Vec<u16> = (0..(ne + extra) * vocab)
        .map(|i| f16::from_f32(seed(i + 31) * 0.5).to_bits())
        .collect();
    let w_f32: Vec<f32> = w16.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let w_bytes: Vec<u8> = w16.iter().flat_map(|b| b.to_le_bytes()).collect();
    let (t, max, z) = (1.5f32, vec![0.25f32; rows], vec![2.0f32; rows]);

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![(ne + extra) * vocab], DType::F16));
    let mi = g.input(TensorDesc::new(vec![rows], DType::F32));
    let zi = g.input(TensorDesc::new(vec![rows], DType::F32));
    let di = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::SoftmaxLinear {
        x: xi,
        weight: wi,
        max: mi,
        z: zi,
        dst: di,
        scale: t,
        scale_buf: None,
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
    });
    let (xb, wb, mb, zb) = (
        upload(bytemuck::cast_slice(&x)),
        upload(&w_bytes),
        upload(bytemuck::cast_slice(&max)),
        upload(bytemuck::cast_slice(&z)),
    );
    let db = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(mi, mb.as_ref());
    bind.bind(zi, zb.as_ref());
    bind.bind(di, db.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &bind).unwrap();
    let mut raw = vec![0u8; rows * ne * 4];
    be.download(db.as_ref(), &mut raw).unwrap();
    let got: Vec<f32> = bytemuck::cast_slice(&raw).to_vec();

    for r in 0..rows {
        let p: Vec<f64> = (0..vocab)
            .map(|v| {
                (f64::from(x[r * vocab + v]) * f64::from(t) - f64::from(max[r])).exp()
                    / f64::from(z[r])
            })
            .collect();
        for e in 0..ne {
            let want: f64 = w_f32[e * vocab..(e + 1) * vocab]
                .iter()
                .zip(&p)
                .map(|(&w, &q)| f64::from(w) * q)
                .sum();
            let g = f64::from(got[r * ne + e]);
            assert!(
                (g - want).abs() < 1e-5 + 1e-5 * want.abs(),
                "row {r} out {e}: got {g}, want {want}"
            );
        }
    }
}
