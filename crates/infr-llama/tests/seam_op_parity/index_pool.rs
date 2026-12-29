//! Pooled sparse-indexer parity tests (`Op::IndexPool` and `Op::IndexPoolSelect`).

use super::*;

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let h: Vec<u16> = vals
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    bytemuck::cast_slice(&h).to_vec()
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

#[expect(
    clippy::too_many_arguments,
    reason = "parity helper mirrors Op::IndexPool operands and dimensions"
)]
fn run_index_pool(
    be: &dyn Backend,
    k_cache_f32: &[f32],
    cap_rows: usize,
    pool_idxs: &[i32],
    ape: &[f32],
    n_pool: usize,
    kpool: usize,
    n_embd: usize,
) -> Vec<f32> {
    let mut g = Graph::new();
    let kc = g.input(TensorDesc::new(vec![cap_rows, 2 * n_embd], DType::F16));
    let pi = g.input(TensorDesc::new(vec![n_pool.max(1), kpool], DType::I32));
    let ap = g.weight(TensorDesc::new(vec![kpool, n_embd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![n_pool.max(1), n_embd], DType::F32));
    g.push(Op::IndexPool {
        k_cache: kc,
        pool_idxs: pi,
        ape: ap,
        dst,
        n_pool: n_pool as u32,
        kpool: kpool as u32,
        n_embd: n_embd as u32,
    });

    let plan = be.compile(&g).expect("compile Op::IndexPool");
    let kc_bytes = f16_bytes(k_cache_f32);
    let pi_bytes = if pool_idxs.is_empty() {
        vec![0u8; 4 * kpool]
    } else {
        i32_bytes(pool_idxs)
    };
    let out_len = n_pool.max(1) * n_embd;

    let b_kc = be
        .alloc(kc_bytes.len(), BufferUsage::KvCache)
        .expect("alloc k_cache");
    let b_pi = be
        .alloc(pi_bytes.len(), BufferUsage::Activations)
        .expect("alloc pool_idxs");
    let b_ap = be
        .alloc(ape.len() * 4, BufferUsage::Weights)
        .expect("alloc ape");
    let b_dst = be
        .alloc(out_len * 4, BufferUsage::Readback)
        .expect("alloc dst");

    be.upload(b_kc.as_ref(), &kc_bytes).unwrap();
    be.upload(b_pi.as_ref(), &pi_bytes).unwrap();
    be.upload(b_ap.as_ref(), bytemuck::cast_slice(ape)).unwrap();

    let mut b = Bindings::new();
    b.bind(kc, b_kc.as_ref());
    b.bind(pi, b_pi.as_ref());
    b.bind(ap, b_ap.as_ref());
    b.bind(dst, b_dst.as_ref());
    be.execute(plan.as_ref(), &b)
        .expect("execute Op::IndexPool");

    let mut out = vec![0f32; out_len];
    be.download(b_dst.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    out.truncate(n_pool * n_embd);
    out
}

fn index_pool_ref(
    k_cache_f32: &[f32],
    pool_idxs: &[i32],
    ape: &[f32],
    n_pool: usize,
    kpool: usize,
    n_embd: usize,
) -> Vec<f64> {
    // Round through f16 to match the F16 cache representation.
    let cache: Vec<f64> = k_cache_f32
        .iter()
        .map(|&v| half::f16::from_f32(v).to_f32() as f64)
        .collect();
    let row_w = 2 * n_embd;
    let mut out = vec![0.0f64; n_pool * n_embd];
    for p in 0..n_pool {
        for c in 0..n_embd {
            let mut m_max = f64::NEG_INFINITY;
            for m in 0..kpool {
                let r = pool_idxs[p * kpool + m] as usize;
                let s = cache[r * row_w + n_embd + c] + ape[m * n_embd + c] as f64;
                m_max = m_max.max(s);
            }
            let mut den = 0.0f64;
            let mut acc = 0.0f64;
            for m in 0..kpool {
                let r = pool_idxs[p * kpool + m] as usize;
                let s = cache[r * row_w + n_embd + c] + ape[m * n_embd + c] as f64;
                let e = (s - m_max).exp();
                den += e;
                acc += e * cache[r * row_w + c];
            }
            out[p * n_embd + c] = if den > 0.0 { acc / den } else { 0.0 };
        }
    }
    out
}

#[test]
fn index_pool_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();

    struct Case {
        name: &'static str,
        n_pool: usize,
        kpool: usize,
        n_embd: usize,
        cap_rows: usize,
    }
    let cases = [
        Case {
            name: "single-slot kpool=1",
            n_pool: 3,
            kpool: 1,
            n_embd: 8,
            cap_rows: 6,
        },
        Case {
            name: "non-contiguous & repeated idxs in wider cache",
            n_pool: 5,
            kpool: 4,
            n_embd: 16,
            cap_rows: 24,
        },
        Case {
            name: "hy_v4_flash wide shape (n_embd=128, kpool=16)",
            n_pool: 32,
            kpool: 16,
            n_embd: 128,
            cap_rows: 520,
        },
        Case {
            name: "large-magnitude gate+ape softmax stability (n_embd=16, kpool=8)",
            n_pool: 4,
            kpool: 8,
            n_embd: 16,
            cap_rows: 16,
        },
    ];

    for (idx, case) in cases.into_iter().enumerate() {
        let Case {
            name,
            n_pool,
            kpool,
            n_embd,
            cap_rows,
        } = case;
        let scale = if idx == 3 { 8.0 } else { 0.05 };
        let ape_scale = if idx == 3 { 6.0 } else { 0.04 };
        let k_cache: Vec<f32> = (0..cap_rows * 2 * n_embd)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * scale)
            .collect();
        let ape: Vec<f32> = (0..kpool * n_embd)
            .map(|i| (((i * 29 + 5) % 53) as f32 - 26.0) * ape_scale)
            .collect();
        let pool_idxs: Vec<i32> = (0..n_pool * kpool)
            .map(|i| ((i * 7 + (i / kpool) * 3) % cap_rows) as i32)
            .collect();

        let ref_out = index_pool_ref(&k_cache, &pool_idxs, &ape, n_pool, kpool, n_embd);
        let cpu_out = run_index_pool(
            &cpu, &k_cache, cap_rows, &pool_idxs, &ape, n_pool, kpool, n_embd,
        );
        let ref_scale = ref_out.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let cpu_err = maxerr64(&cpu_out, &ref_out);
        println!(
            "IndexPool {name}: cpu vs ref max|Δ|={cpu_err:e} (rel={:e})",
            cpu_err / ref_scale
        );
        assert!(
            cpu_err / ref_scale < 1e-5,
            "{name}: CPU IndexPool diverges from ref ({cpu_err:e}, scale {ref_scale:e})"
        );

        if let Some(ref vk) = vk {
            let vk_out = run_index_pool(
                vk, &k_cache, cap_rows, &pool_idxs, &ape, n_pool, kpool, n_embd,
            );
            let vk_err = maxerr(&vk_out, &cpu_out);
            let vk_ref_err = maxerr64(&vk_out, &ref_out);
            println!("IndexPool {name}: vulkan vs cpu max|Δ|={vk_err:e}, vs ref={vk_ref_err:e}");
            assert!(
                (vk_err as f64) / ref_scale < 1e-5 && vk_ref_err / ref_scale < 1e-5,
                "{name}: Vulkan IndexPool diverges (vs cpu {vk_err:e}, vs ref {vk_ref_err:e}, scale {ref_scale:e})"
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "parity helper mirrors Op::IndexPoolSelect operands and dimensions"
)]
fn run_index_pool_select(
    be: &dyn Backend,
    q: &[f32],
    k_pooled: &[f32],
    weights: &[f32],
    pool_mask: &[f32],
    pool_idxs: &[i32],
    tail_idxs: Option<&[i32]>,
    rows: usize,
    kv_len: usize,
    n_pool: usize,
    kpool: usize,
    n_head: usize,
    head_dim: usize,
    n_top_pool: usize,
    scale: f32,
    pos: usize,
) -> Vec<f32> {
    let mut g = Graph::new();
    let t_q = g.input(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
    let t_k = g.input(TensorDesc::new(vec![n_pool, head_dim], DType::F32));
    let t_w = g.input(TensorDesc::new(vec![rows, n_head], DType::F32));
    let t_pm = g.input(TensorDesc::new(vec![rows, n_pool], DType::F32));
    let t_pi = g.input(TensorDesc::new(vec![n_pool, kpool], DType::I32));
    let t_ti = tail_idxs.map(|_| g.input(TensorDesc::new(vec![rows, kpool], DType::I32)));
    let t_dst = g.output(TensorDesc::new(vec![rows, kv_len], DType::F32));
    g.push(Op::IndexPoolSelect {
        q: t_q,
        k_pooled: t_k,
        weights: t_w,
        pool_mask: t_pm,
        pool_idxs: t_pi,
        tail_idxs: t_ti,
        dst: t_dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_pool: n_pool as u32,
        kpool: kpool as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        n_top_pool: n_top_pool as u32,
        scale,
        pos: pos as u32,
    });

    let plan = be.compile(&g).expect("compile Op::IndexPoolSelect");
    let b_q = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();
    let b_k = be
        .alloc(k_pooled.len() * 4, BufferUsage::Activations)
        .unwrap();
    let b_w = be
        .alloc(weights.len() * 4, BufferUsage::Activations)
        .unwrap();
    let b_pm = be
        .alloc(pool_mask.len() * 4, BufferUsage::Activations)
        .unwrap();
    let b_pi = be
        .alloc(pool_idxs.len() * 4, BufferUsage::Activations)
        .unwrap();
    let b_ti = tail_idxs.map(|ts| {
        let buf = be.alloc(ts.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(buf.as_ref(), &i32_bytes(ts)).unwrap();
        buf
    });
    let b_dst = be.alloc(rows * kv_len * 4, BufferUsage::Readback).unwrap();

    be.upload(b_q.as_ref(), bytemuck::cast_slice(q)).unwrap();
    be.upload(b_k.as_ref(), bytemuck::cast_slice(k_pooled))
        .unwrap();
    be.upload(b_w.as_ref(), bytemuck::cast_slice(weights))
        .unwrap();
    be.upload(b_pm.as_ref(), bytemuck::cast_slice(pool_mask))
        .unwrap();
    be.upload(b_pi.as_ref(), &i32_bytes(pool_idxs)).unwrap();

    let mut b = Bindings::new();
    b.bind(t_q, b_q.as_ref());
    b.bind(t_k, b_k.as_ref());
    b.bind(t_w, b_w.as_ref());
    b.bind(t_pm, b_pm.as_ref());
    b.bind(t_pi, b_pi.as_ref());
    if let (Some(id), Some(buf)) = (t_ti, b_ti.as_ref()) {
        b.bind(id, buf.as_ref());
    }
    b.bind(t_dst, b_dst.as_ref());
    be.execute(plan.as_ref(), &b)
        .expect("execute Op::IndexPoolSelect");

    let mut out = vec![0f32; rows * kv_len];
    be.download(b_dst.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    out
}

fn assert_masks_exact(name: &str, got: &[f32], want: &[f32], rows: usize, kv_len: usize) {
    assert_eq!(got.len(), want.len(), "{name}: mask length mismatch");
    for r in 0..rows {
        for c in 0..kv_len {
            let g = got[r * kv_len + c];
            let w = want[r * kv_len + c];
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{name}: row {r} col {c} mismatch: got {g} (0x{:08x}), want {w} (0x{:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
}

#[test]
fn index_pool_select_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();

    // Case 1: short, all-masked, exact tie, and causal clipping without tail_idxs.
    {
        let (rows, kv_len, n_pool, kpool, n_head, head_dim, n_top_pool, pos) =
            (4, 12, 4, 3, 3, 8, 2, 3);
        let scale = 0.25f32;
        let q: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 13 + 3) % 17) as f32 - 8.0) * 0.125)
            .collect();
        // Make pools 1 and 2 identical so they tie exactly on every row.
        let mut k_pooled = vec![0f32; n_pool * head_dim];
        for p in 0..n_pool {
            let src_p = if p == 2 { 1 } else { p };
            for d in 0..head_dim {
                k_pooled[p * head_dim + d] = (((src_p * 7 + d * 5 + 1) % 19) as f32 - 9.0) * 0.125;
            }
        }
        let weights: Vec<f32> = (0..rows * n_head)
            .map(|i| if i % 3 == 0 { -0.5 } else { 0.75 })
            .collect();
        let neg = f32::NEG_INFINITY;
        let pool_mask = vec![
            neg, neg, neg, neg, // row 0: all masked -> all -inf
            0.0, neg, neg, neg, // row 1: 1 finite pool (< n_top_pool)
            neg, 0.0, 0.0, neg, // row 2: exact tie between pools 1 and 2
            0.0, 0.0, 0.0, 0.0, // row 3: all 4 finite, top 2 selected, causal cut at pos+3=6
        ];
        let pool_idxs: Vec<i32> = (0..(n_pool * kpool) as i32).collect();

        let cpu_out = run_index_pool_select(
            &cpu, &q, &k_pooled, &weights, &pool_mask, &pool_idxs, None, rows, kv_len, n_pool,
            kpool, n_head, head_dim, n_top_pool, scale, pos,
        );
        // Row 0 must be completely -inf.
        assert!(cpu_out[..kv_len].iter().all(|&v| v == neg));
        if let Some(ref vk) = vk {
            let vk_out = run_index_pool_select(
                vk, &q, &k_pooled, &weights, &pool_mask, &pool_idxs, None, rows, kv_len, n_pool,
                kpool, n_head, head_dim, n_top_pool, scale, pos,
            );
            assert_masks_exact(
                "short + all-masked + tie (no tail)",
                &vk_out,
                &cpu_out,
                rows,
                kv_len,
            );
        }
    }

    // Case 2: tail + dead-token (causal cut clips both pool cells and tail cells, duplicate tail).
    {
        let (rows, kv_len, n_pool, kpool, n_head, head_dim, n_top_pool, pos) =
            (4, 14, 4, 3, 2, 8, 1, 7);
        let scale = 1.0 / ((n_head * head_dim) as f32).sqrt();
        let q: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 19 + 7) % 23) as f32 - 11.0) * 0.125)
            .collect();
        let k_pooled: Vec<f32> = (0..n_pool * head_dim)
            .map(|i| (((i * 11 + 2) % 29) as f32 - 14.0) * 0.125)
            .collect();
        let weights: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.25)
            .collect();
        let neg = f32::NEG_INFINITY;
        let pool_mask = vec![
            0.0, 0.0, neg, neg, // row 0 (abs 7)
            0.0, 0.0, 0.0, neg, // row 1 (abs 8)
            neg, neg, neg, neg, // row 2 (abs 9): all pools masked, only tail survives
            0.0, 0.0, 0.0, 0.0, // row 3 (abs 10): pool 3 has cells [9,10,11], cell 11 clipped
        ];
        let pool_idxs = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        // Tail includes in-bounds, duplicate, and future-clipped (> pos + row) indices.
        let tail_idxs = vec![
            7, 7, 12, // row 0 (abs 7): 7 kept, 12 clipped
            8, 9, 13, // row 1 (abs 8): 8 kept, 9 & 13 clipped
            9, 9, 10, // row 2 (abs 9): 9 kept, 10 clipped
            10, 11, 12, // row 3 (abs 10): 10 kept, 11 & 12 clipped
        ];

        let cpu_out = run_index_pool_select(
            &cpu,
            &q,
            &k_pooled,
            &weights,
            &pool_mask,
            &pool_idxs,
            Some(&tail_idxs),
            rows,
            kv_len,
            n_pool,
            kpool,
            n_head,
            head_dim,
            n_top_pool,
            scale,
            pos,
        );
        if let Some(ref vk) = vk {
            let vk_out = run_index_pool_select(
                vk,
                &q,
                &k_pooled,
                &weights,
                &pool_mask,
                &pool_idxs,
                Some(&tail_idxs),
                rows,
                kv_len,
                n_pool,
                kpool,
                n_head,
                head_dim,
                n_top_pool,
                scale,
                pos,
            );
            assert_masks_exact(
                "tail + dead-token + causal clip",
                &vk_out,
                &cpu_out,
                rows,
                kv_len,
            );
        }
    }

    // Case 3: wide n_pool=300 (exceeds 256-thread workgroup, awkward head_dim=6, n_head=5)
    // tested both with and without tail_idxs.
    for with_tail in [false, true] {
        let (rows, n_pool, kpool, n_head, head_dim, n_top_pool) = (3, 300, 4, 5, 6, 17);
        let kv_len = n_pool * kpool + 3;
        let pos = kv_len - rows;
        let scale = 1.0 / ((n_head * head_dim) as f32).sqrt();
        let q: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 23 + 5) % 31) as f32 - 15.0) * 0.0625)
            .collect();
        let k_pooled: Vec<f32> = (0..n_pool * head_dim)
            .map(|i| (((i * 17 + 9) % 37) as f32 - 18.0) * 0.0625)
            .collect();
        let weights: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.125)
            .collect();
        let mut pool_mask = vec![0.0f32; rows * n_pool];
        for r in 0..rows {
            for p in 0..n_pool {
                if p > 260 + r * 15 {
                    pool_mask[r * n_pool + p] = f32::NEG_INFINITY;
                }
            }
        }
        let pool_idxs: Vec<i32> = (0..(n_pool * kpool) as i32).collect();
        let tail_vec: Vec<i32> = (0..rows)
            .flat_map(|r| {
                let base = (n_pool * kpool) as i32;
                [base, base + 1, base + 2, (pos + r) as i32]
            })
            .collect();
        let tail_opt = with_tail.then_some(tail_vec.as_slice());

        let cpu_out = run_index_pool_select(
            &cpu, &q, &k_pooled, &weights, &pool_mask, &pool_idxs, tail_opt, rows, kv_len, n_pool,
            kpool, n_head, head_dim, n_top_pool, scale, pos,
        );
        if let Some(ref vk) = vk {
            let vk_out = run_index_pool_select(
                vk, &q, &k_pooled, &weights, &pool_mask, &pool_idxs, tail_opt, rows, kv_len,
                n_pool, kpool, n_head, head_dim, n_top_pool, scale, pos,
            );
            let label = if with_tail {
                "wide n_pool=300 (with tail)"
            } else {
                "wide n_pool=300 (no tail)"
            };
            assert_masks_exact(label, &vk_out, &cpu_out, rows, kv_len);
        }
    }

    // Case 4: boundary n_top_pool == n_pool (selects every finite pool) with tail_idxs.
    {
        let (rows, kv_len, n_pool, kpool, n_head, head_dim, n_top_pool, pos) =
            (2, 12, 5, 2, 2, 8, 5, 9);
        let scale = 0.25f32;
        let q: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 7 + 1) % 13) as f32 - 6.0) * 0.125)
            .collect();
        let k_pooled: Vec<f32> = (0..n_pool * head_dim)
            .map(|i| (((i * 5 + 3) % 11) as f32 - 5.0) * 0.125)
            .collect();
        let weights = vec![0.5f32; rows * n_head];
        let pool_mask = vec![
            0.0,
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let pool_idxs: Vec<i32> = (0..(n_pool * kpool) as i32).collect();
        let tail_idxs = vec![10, 11, 10, 11];

        let cpu_out = run_index_pool_select(
            &cpu,
            &q,
            &k_pooled,
            &weights,
            &pool_mask,
            &pool_idxs,
            Some(&tail_idxs),
            rows,
            kv_len,
            n_pool,
            kpool,
            n_head,
            head_dim,
            n_top_pool,
            scale,
            pos,
        );
        if let Some(ref vk) = vk {
            let vk_out = run_index_pool_select(
                vk,
                &q,
                &k_pooled,
                &weights,
                &pool_mask,
                &pool_idxs,
                Some(&tail_idxs),
                rows,
                kv_len,
                n_pool,
                kpool,
                n_head,
                head_dim,
                n_top_pool,
                scale,
                pos,
            );
            assert_masks_exact(
                "boundary n_top_pool == n_pool",
                &vk_out,
                &cpu_out,
                rows,
                kv_len,
            );
        }
    }
}

/// End-to-end `Op::IndexPool -> Op::RmsNorm -> Op::IndexPoolSelect` (the pooled indexer chain).
#[test]
fn index_pool_then_select_pipeline_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let Some(vk) = gpu() else {
        return;
    };

    let (rows, n_pool, kpool, n_head, head_dim, n_top_pool) = (3, 8, 4, 2, 16, 3);
    let kv_len = n_pool * kpool + 2;
    let cap_rows = kv_len;
    let pos = kv_len - rows;
    let scale = 1.0 / ((n_head * head_dim) as f32).sqrt();

    let k_cache: Vec<f32> = (0..cap_rows * 2 * head_dim)
        .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.05)
        .collect();
    let ape: Vec<f32> = (0..kpool * head_dim)
        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let norm_w: Vec<f32> = (0..head_dim)
        .map(|i| 0.8 + ((i % 5) as f32) * 0.1)
        .collect();
    let pool_idxs: Vec<i32> = (0..(n_pool * kpool) as i32).collect();
    let tail_idxs: Vec<i32> = (0..rows)
        .flat_map(|r| {
            let base = (n_pool * kpool) as i32;
            [base, base + 1, (pos + r) as i32, base]
        })
        .collect();
    let q: Vec<f32> = (0..rows * n_head * head_dim)
        .map(|i| (((i * 41 + 11) % 67) as f32 - 33.0) * 0.06)
        .collect();
    let weights: Vec<f32> = (0..rows * n_head)
        .map(|i| (((i * 13 + 2) % 9) as f32 - 4.0) * 0.2)
        .collect();
    let mut pool_mask = vec![0.0f32; rows * n_pool];
    pool_mask[n_pool - 1] = f32::NEG_INFINITY;

    let run_chain = |be: &dyn Backend| -> Vec<f32> {
        let mut g = Graph::new();
        let t_kc = g.input(TensorDesc::new(vec![cap_rows, 2 * head_dim], DType::F16));
        let t_pi = g.input(TensorDesc::new(vec![n_pool, kpool], DType::I32));
        let t_ap = g.weight(TensorDesc::new(vec![kpool, head_dim], DType::F32));
        let t_nw = g.weight(TensorDesc::new(vec![head_dim], DType::F32));
        let t_q = g.input(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
        let t_w = g.input(TensorDesc::new(vec![rows, n_head], DType::F32));
        let t_pm = g.input(TensorDesc::new(vec![rows, n_pool], DType::F32));
        let t_ti = g.input(TensorDesc::new(vec![rows, kpool], DType::I32));
        let t_pooled = g.internal(TensorDesc::new(vec![n_pool, head_dim], DType::F32));
        let t_dst = g.output(TensorDesc::new(vec![rows, kv_len], DType::F32));

        g.push(Op::IndexPool {
            k_cache: t_kc,
            pool_idxs: t_pi,
            ape: t_ap,
            dst: t_pooled,
            n_pool: n_pool as u32,
            kpool: kpool as u32,
            n_embd: head_dim as u32,
        });
        g.push(Op::RmsNorm {
            x: t_pooled,
            weight: t_nw,
            dst: t_pooled,
            rows: n_pool as u32,
            dim: head_dim as u32,
            eps: 1e-5,
        });
        g.push(Op::IndexPoolSelect {
            q: t_q,
            k_pooled: t_pooled,
            weights: t_w,
            pool_mask: t_pm,
            pool_idxs: t_pi,
            tail_idxs: Some(t_ti),
            dst: t_dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_pool: n_pool as u32,
            kpool: kpool as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            n_top_pool: n_top_pool as u32,
            scale,
            pos: pos as u32,
        });

        let plan = be.compile(&g).expect("compile pipeline");
        let kc_bytes = f16_bytes(&k_cache);
        let b_kc = be.alloc(kc_bytes.len(), BufferUsage::KvCache).unwrap();
        let b_pi = be
            .alloc(pool_idxs.len() * 4, BufferUsage::Activations)
            .unwrap();
        let b_ap = be.alloc(ape.len() * 4, BufferUsage::Weights).unwrap();
        let b_nw = be.alloc(norm_w.len() * 4, BufferUsage::Weights).unwrap();
        let b_q = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();
        let b_w = be
            .alloc(weights.len() * 4, BufferUsage::Activations)
            .unwrap();
        let b_pm = be
            .alloc(pool_mask.len() * 4, BufferUsage::Activations)
            .unwrap();
        let b_ti = be
            .alloc(tail_idxs.len() * 4, BufferUsage::Activations)
            .unwrap();
        let b_dst = be.alloc(rows * kv_len * 4, BufferUsage::Readback).unwrap();

        be.upload(b_kc.as_ref(), &kc_bytes).unwrap();
        be.upload(b_pi.as_ref(), &i32_bytes(&pool_idxs)).unwrap();
        be.upload(b_ap.as_ref(), bytemuck::cast_slice(&ape))
            .unwrap();
        be.upload(b_nw.as_ref(), bytemuck::cast_slice(&norm_w))
            .unwrap();
        be.upload(b_q.as_ref(), bytemuck::cast_slice(&q)).unwrap();
        be.upload(b_w.as_ref(), bytemuck::cast_slice(&weights))
            .unwrap();
        be.upload(b_pm.as_ref(), bytemuck::cast_slice(&pool_mask))
            .unwrap();
        be.upload(b_ti.as_ref(), &i32_bytes(&tail_idxs)).unwrap();

        let mut b = Bindings::new();
        b.bind(t_kc, b_kc.as_ref());
        b.bind(t_pi, b_pi.as_ref());
        b.bind(t_ap, b_ap.as_ref());
        b.bind(t_nw, b_nw.as_ref());
        b.bind(t_q, b_q.as_ref());
        b.bind(t_w, b_w.as_ref());
        b.bind(t_pm, b_pm.as_ref());
        b.bind(t_ti, b_ti.as_ref());
        b.bind(t_dst, b_dst.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute pipeline");

        let mut out = vec![0f32; rows * kv_len];
        be.download(b_dst.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    let cpu_out = run_chain(&cpu);
    let vk_out = run_chain(&vk);
    assert_masks_exact(
        "IndexPool -> RmsNorm -> IndexPoolSelect",
        &vk_out,
        &cpu_out,
        rows,
        kv_len,
    );
}
