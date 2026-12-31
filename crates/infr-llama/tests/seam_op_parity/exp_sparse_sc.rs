//! `Op::ExpSparseSoft` (the `kernels.exp_sparse_sc` knob): row top-K probabilities and the
//! weighted gather of their embedding rows, held on the CPU reference and Vulkan to the op's
//! definition in f64 and to the dropped-mass error bound.

use super::*;

/// One case: `[rows, vocab]` logits, a row-major f16 `[vocab, ne]` embedding table, the top-K
/// kept and the self-conditioning temperature divisor (`None` = baked into `scale`).
struct Case {
    name: &'static str,
    rows: usize,
    vocab: usize,
    ne: usize,
    k: usize,
    logits: Vec<f32>,
    table: Vec<f32>,
    temp_inv: f32,
    via_scale_buf: bool,
}

/// A row of small noise with `hot` positions raised, the shape of a model's logits.
fn peaked(vocab: usize, salt: usize, hot: &[(usize, f32)]) -> Vec<f32> {
    let mut row = synth(vocab, salt);
    for &(i, v) in hot {
        row[i] = v;
    }
    row
}

fn table(vocab: usize, ne: usize, salt: usize) -> Vec<f32> {
    synth(vocab * ne, salt)
        .into_iter()
        .map(|v| v * 0.5)
        .collect()
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let (vocab, ne) = (256usize, 16usize);
    let hot = [(17usize, 6.0f32), (91, 5.5), (200, 5.0), (3, 4.5)];
    let logits: Vec<f32> = (0..4).flat_map(|r| peaked(vocab, r, &hot)).collect();
    for k in [1usize, 8, 64] {
        v.push(Case {
            name: "peaked rows",
            rows: 4,
            vocab,
            ne,
            k,
            logits: logits.clone(),
            table: table(vocab, ne, 11),
            temp_inv: 1.3,
            via_scale_buf: false,
        });
    }
    v.push(Case {
        name: "temperature through scale_buf",
        rows: 4,
        vocab,
        ne,
        k: 16,
        logits: logits.clone(),
        table: table(vocab, ne, 11),
        temp_inv: 0.4,
        via_scale_buf: true,
    });
    // A negative divisor reverses the order: the kept set must rank the SCALED logit, as the
    // CPU reference does.
    v.push(Case {
        name: "negative temperature",
        rows: 4,
        vocab,
        ne,
        k: 16,
        logits: logits.clone(),
        table: table(vocab, ne, 11),
        temp_inv: -0.7,
        via_scale_buf: false,
    });

    // A short vocabulary, k = vocab: every probability kept, the dense soft-embed exactly.
    let (vocab, ne) = (37usize, 8usize);
    v.push(Case {
        name: "full vocabulary kept",
        rows: 2,
        vocab,
        ne,
        k: vocab,
        logits: (0..2)
            .flat_map(|r| peaked(vocab, r, &[(5, 4.0), (30, 3.5)]))
            .collect(),
        table: table(vocab, ne, 23),
        temp_inv: 1.0,
        via_scale_buf: false,
    });

    // Wide vocabulary past one 256-entry chunk per thread: the radix descent crosses several
    // bytes.
    let (vocab, ne) = (3000usize, 8usize);
    v.push(Case {
        name: "wide row, one hot token",
        rows: 2,
        vocab,
        ne,
        k: 32,
        logits: (0..2)
            .flat_map(|r| peaked(vocab, r, &[(1234, 9.0), (2600, 8.0)]))
            .collect(),
        table: table(vocab, ne, 29),
        temp_inv: 1.0,
        via_scale_buf: false,
    });

    // A flat row: every logit equal, so the top-k set is any k tokens with equal probability;
    // only the dropped mass and the error bound are determined.
    let (vocab, ne) = (64usize, 4usize);
    v.push(Case {
        name: "flat row",
        rows: 1,
        vocab,
        ne,
        k: 5,
        logits: vec![0.25; vocab],
        table: table(vocab, ne, 31),
        temp_inv: 2.0,
        via_scale_buf: false,
    });
    v
}

/// The op's definition in f64 for one row: `(dense_soft, dropped, sparse_soft)` where
/// `sparse_soft` is `None` when the top-K boundary is a tie (which the op may resolve any way).
fn definition(
    row: &[f32],
    temp_inv: f32,
    table: &[f64],
    vocab: usize,
    ne: usize,
    k: usize,
) -> (Vec<f64>, f64, Option<Vec<f64>>) {
    let z: Vec<f64> = row
        .iter()
        .map(|&x| f64::from(x) * f64::from(temp_inv))
        .collect();
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|&v| (v - m).exp()).collect();
    let sum: f64 = e.iter().sum();
    let p: Vec<f64> = e.iter().map(|&v| v / sum).collect();
    let mut dense = vec![0f64; ne];
    for v in 0..vocab {
        for (d, &t) in dense.iter_mut().zip(&table[v * ne..(v + 1) * ne]) {
            *d += p[v] * t;
        }
    }
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
    let kept: f64 = order[..k].iter().map(|&i| p[i]).sum();
    let dropped = (1.0 - kept).max(0.0);
    let tied =
        k < vocab && (z[order[k - 1]] - z[order[k]]).abs() <= 1e-9 * z[order[0]].abs().max(1.0);
    let sparse = (!tied).then(|| {
        let mut soft = vec![0f64; ne];
        for &i in &order[..k] {
            for (d, &t) in soft.iter_mut().zip(&table[i * ne..(i + 1) * ne]) {
                *d += p[i] * t;
            }
        }
        soft
    });
    (dense, dropped, sparse)
}

/// Run the case on `be` and hold every row to: the dropped mass of the definition, the error
/// bound `||sparse - dense||_2 <= dropped · max_v ||table[v]||_2`, and — where the top-K boundary
/// is unambiguous — the f64 sparse soft-embed elementwise within 1e-4 + 1e-3 relative.
fn check(be: &dyn Backend, case: &Case) {
    let Case {
        name,
        rows,
        vocab,
        ne,
        k,
        logits,
        table: table_f32,
        temp_inv,
        via_scale_buf,
    } = case;
    let (name, rows, vocab, ne, k, temp_inv, via_scale_buf) =
        (*name, *rows, *vocab, *ne, *k, *temp_inv, *via_scale_buf);
    let (rows, vocab, ne, k) = (rows, vocab, ne, k);
    assert_eq!(logits.len(), rows * vocab, "{name}: logits shape");
    assert_eq!(table_f32.len(), vocab * ne, "{name}: table shape");
    let f16_bytes: Vec<u8> = table_f32
        .iter()
        .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
        .collect();
    let table_f64: Vec<f64> = table_f32
        .iter()
        .map(|&x| f64::from(half::f16::from_f32(x).to_f32()))
        .collect();
    let max_row_norm = (0..vocab)
        .map(|v| {
            table_f64[v * ne..(v + 1) * ne]
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt()
        })
        .fold(0f64, f64::max);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, vocab], DType::F32));
    let tbl = g.weight(TensorDesc::new(vec![vocab * ne], DType::F16));
    let dst = g.output(f32d(rows * ne));
    let dropped = g.output(f32d(rows));
    let scale_buf = via_scale_buf.then(|| g.input(f32d(1)));
    g.push(Op::ExpSparseSoft {
        x,
        table: tbl,
        dst,
        dst_dropped: Some(dropped),
        scale: if via_scale_buf { 1.0 } else { temp_inv },
        scale_buf,
        rows: rows as u32,
        vocab: vocab as u32,
        ne: ne as u32,
        k: k as u32,
    });

    let upload = |data: &[u8]| {
        let buf = be
            .alloc(data.len(), BufferUsage::Activations)
            .expect("alloc in");
        be.upload(buf.as_ref(), data).unwrap();
        buf
    };
    let xb = upload(bytemuck::cast_slice(&logits[..]));
    let tb = {
        let buf = be
            .alloc(f16_bytes.len(), BufferUsage::Weights)
            .expect("alloc table");
        be.upload(buf.as_ref(), &f16_bytes).unwrap();
        buf
    };
    let sb = via_scale_buf.then(|| upload(&temp_inv.to_le_bytes()));
    let dbuf = be
        .alloc(rows * ne * 4, BufferUsage::Readback)
        .expect("alloc out");
    let rbuf = be
        .alloc(rows * 4, BufferUsage::Readback)
        .expect("alloc dropped");
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref());
    b.bind(tbl, tb.as_ref());
    if let (Some(id), Some(buf)) = (scale_buf, sb.as_ref()) {
        b.bind(id, buf.as_ref());
    }
    b.bind(dst, dbuf.as_ref());
    b.bind(dropped, rbuf.as_ref());
    let plan = be.compile(&g).expect("compile");
    be.execute(plan.as_ref(), &b).expect("execute");
    let mut got = vec![0f32; rows * ne];
    be.download(dbuf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let mut got_dropped = vec![0f32; rows];
    be.download(rbuf.as_ref(), bytemuck::cast_slice_mut(&mut got_dropped))
        .unwrap();

    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let (dense, want_dropped, sparse) = definition(row, temp_inv, &table_f64, vocab, ne, k);
        let what = format!("{} {name}, row {r}", be.name());
        let d = f64::from(got_dropped[r]);
        assert!(
            (d - want_dropped).abs() < 1e-4 + 1e-3 * want_dropped,
            "{what}: dropped {d}, want {want_dropped}"
        );
        assert!(
            (0.0..=1.0).contains(&d),
            "{what}: dropped {d} is not a probability mass"
        );
        let soft: Vec<f64> = got[r * ne..(r + 1) * ne]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let err: Vec<f64> = soft.iter().zip(&dense).map(|(a, b)| a - b).collect();
        let err_norm = err.iter().map(|x| x * x).sum::<f64>().sqrt();
        let bound = want_dropped * max_row_norm;
        assert!(
            err_norm <= bound + 1e-4,
            "{what}: error {err_norm} exceeds dropped {want_dropped} × max row norm \
             {max_row_norm} = {bound}"
        );
        if let Some(want) = sparse {
            for e in 0..ne {
                let (a, w) = (soft[e], want[e]);
                assert!(
                    (a - w).abs() < 1e-4 + 1e-3 * w.abs(),
                    "{what}: soft[{e}] = {a}, want {w}"
                );
            }
        }
    }
}

#[test]
fn exp_sparse_soft_matches_its_definition_on_the_cpu() {
    let cpu = infr_cpu::CpuBackend::new();
    for case in &cases() {
        check(&cpu, case);
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exp_sparse_sc_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    for case in &cases() {
        check(&vk, case);
    }
}
