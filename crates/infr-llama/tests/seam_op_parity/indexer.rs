//! The lightning indexer and the top-k mask.

use super::*;

// ── Op::LightningIndexer (deepseek32's top-k key selector) ───────────────────────────────────

/// One `lightning_indexer_parity` case.
struct LidxCase {
    name: &'static str,
    rows: usize,
    pos: usize,
    kv_len: usize,
    /// Ring row capacity — the K cache tensor is declared `cap * head_dim` wide, which is where
    /// the backends read `cap_rows` from. `cap < kv_len` is a genuinely wrapped cache.
    cap: usize,
    n_head: usize,
    head_dim: usize,
    top_k: usize,
}

/// `Op::LightningIndexer` — CPU backend vs the from-formula f64 reference
/// [`lightning_indexer_ref`], plus a CPU-vs-Vulkan cross-check when a GPU is present. Indices are
/// discrete, so both comparisons are EXACT equality: there is no tolerance to hide behind.
///
/// The case table moves the axes that decide the answer: several query rows so the causal cut
/// differs per row (and, at `pos = 0`, so the first rows have FEWER eligible keys than `top_k` —
/// the short case); a case where `top_k` exceeds the eligible count outright; the exact-tie pair
/// of [`lidx_key_at`]; a wrapped ring (`cap < kv_len`), which only agrees with the reference if the
/// kernels' `j % cap_rows` lands on the row the writer used; and a wide case whose `kv_len` is not
/// a multiple of the 256-lane Vulkan/Metal workgroup (so the strided key loop runs a partial tail)
/// with an odd `n_head` (the head sum is serial inside a lane, so the head count never divides the
/// workgroup — the axis the workgroup splits is the KEY axis).
#[test]
fn lightning_indexer_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let cases = [
        // pos=0 with top_k=3: row 0 has ONE eligible key, row 1 two, row 2 exactly three — the
        // short case on the first two rows and an exact fit on the third, in one dispatch.
        LidxCase {
            name: "prefill pos=0, causal cut per row (short on rows 0-1)",
            rows: 4,
            pos: 0,
            kv_len: 6,
            cap: 6,
            n_head: 3,
            head_dim: 8,
            top_k: 3,
        },
        // Decode at a position where the exact-tie pair (keys 2 and 5) is BOTH eligible and inside
        // the selected prefix.
        LidxCase {
            name: "decode pos=7, exact-tie pair eligible",
            rows: 1,
            pos: 7,
            kv_len: 8,
            cap: 8,
            n_head: 4,
            head_dim: 8,
            top_k: 6,
        },
        // top_k far past the eligible count: one eligible key, seven slots to fill from the
        // ineligible tail.
        LidxCase {
            name: "top_k 8 over 1 eligible key",
            rows: 1,
            pos: 0,
            kv_len: 8,
            cap: 8,
            n_head: 2,
            head_dim: 8,
            top_k: 8,
        },
        // The production cache shape: allocated for the whole context, only `kv_len` rows in use.
        // `cap != kv_len` is what tells the backends' `cap_rows` derivation apart from `kv_len`.
        LidxCase {
            name: "cache wider than kv_len (cap=32, kv_len=9)",
            rows: 2,
            pos: 7,
            kv_len: 9,
            cap: 32,
            n_head: 3,
            head_dim: 8,
            top_k: 4,
        },
        // kv_len 300 is not a multiple of 256, so the strided key loop runs a partial tail;
        // n_head 5 and head_dim 6 are both awkward widths for the serial inner loops.
        LidxCase {
            name: "wide kv_len=300 (not a workgroup multiple), n_head=5",
            rows: 3,
            pos: 296,
            kv_len: 300,
            cap: 300,
            n_head: 5,
            head_dim: 6,
            top_k: 17,
        },
    ];

    for case in cases {
        let LidxCase {
            name,
            rows,
            pos,
            kv_len,
            cap,
            n_head,
            head_dim,
            top_k,
        } = case;
        let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
        let keys: Vec<Vec<f32>> = (0..kv_len).map(|j| lidx_key_at(j, head_dim)).collect();
        // Cache writer: position j at row j, the layout the op requires (no ring fold — see
        // `Op::LightningIndexer`'s doc). Rows past kv_len stay zeroed and must never be read.
        assert!(cap >= kv_len, "{name}: the op refuses cap_rows < kv_len");
        let mut cache = vec![0f32; cap * head_dim];
        for (j, k) in keys.iter().enumerate() {
            cache[j * head_dim..][..head_dim].copy_from_slice(k);
        }
        // q and w: mixed-sign 1/8ths and 1/4ths. NEGATIVE weights matter — they are what makes the
        // ReLU's placement (inside the head sum, before the weight) observable at all.
        let qi: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) / 8.0)
            .collect();
        let wi: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) / 4.0)
            .collect();

        let mut g = Graph::new();
        let q = g.input(f32d(rows * n_head * head_dim));
        let k_cache = g.input(TensorDesc::new(vec![cap * head_dim], DType::F16));
        let w = g.input(f32d(rows * n_head));
        let dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights: w,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: 1,
        });

        // The cache is f16 (what `WriteKv` produces and what both GPU kernels read), so the shared
        // `run` helper — which uploads f32 — cannot carry it.
        let kf: Vec<u8> = cache
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let runner = |be: &dyn Backend| -> Vec<u32> {
            let plan = be.compile(&g).unwrap();
            let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
            let wb = be.alloc(wi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
            let kb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
            be.upload(kb.as_ref(), &kf).unwrap();
            let ob = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(q, qb.as_ref());
            b.bind(w, wb.as_ref());
            b.bind(k_cache, kb.as_ref());
            b.bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).unwrap();
            let mut bytes = vec![0u8; rows * top_k * 4];
            be.download(ob.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
        };

        let (want, scores) = lightning_indexer_ref(
            &qi, &keys, &wi, rows, n_head, head_dim, kv_len, top_k, scale, pos, 1,
        );
        for (t, sc) in scores.iter().enumerate() {
            assert_scores_separated(sc, (pos + t + 1).min(kv_len), &format!("{name} row {t}"));
        }
        let c = runner(&cpu);
        println!("LightningIndexer {name}: cpu={c:?}\n  ref ={want:?}");
        assert_eq!(
            c, want,
            "LightningIndexer {name}: CPU diverges from reference"
        );

        if let Some(vk) = gpu() {
            let v = runner(&vk);
            println!("LightningIndexer {name}: vulkan={v:?}");
            assert_eq!(v, c, "LightningIndexer {name}: Vulkan diverges from CPU");
        }
    }
}

/// The head-weighted score is a SUM over heads, not a max: a key with one big positive dot must
/// lose to a key that scores moderately in EVERY head. With `n_head = 4` unit queries (head `h`
/// selects component `h`) and unit weights:
///
/// * key 0 = `[9,0,0,0]` — dots `(9,0,0,0)`, so `max` is 9 and the SUM is 9;
/// * key 1 = `[3,3,3,3]` — dots `(3,3,3,3)`, so `max` is 3 and the SUM is 12.
///
/// The right answer ranks key 1 first. A max-over-heads (or any single-head) reduction ranks key 0
/// first, and — the reason this case is spelled out rather than left to the random table — so does
/// a reduction that only ever sees head 0.
#[test]
fn lightning_indexer_head_sum_is_a_sum_not_a_max() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, n_head, head_dim, kv_len, top_k) = (1usize, 4usize, 4usize, 3usize, 3usize);
    // q[h] = e_h, so head h reads component h of the key.
    let mut qi = vec![0f32; rows * n_head * head_dim];
    for h in 0..n_head {
        qi[h * head_dim + h] = 1.0;
    }
    let wi = vec![1.0f32; rows * n_head];
    let keys: Vec<Vec<f32>> = vec![
        vec![9.0, 0.0, 0.0, 0.0], // one big head:  max 9, sum 9
        vec![3.0, 3.0, 3.0, 3.0], // every head:    max 3, sum 12
        vec![0.0, 0.0, 0.0, 0.0], // nothing:       max 0, sum 0
    ];
    let mut cache = vec![0f32; kv_len * head_dim];
    for (j, k) in keys.iter().enumerate() {
        cache[j * head_dim..][..head_dim].copy_from_slice(k);
    }

    let mut g = Graph::new();
    let q = g.input(f32d(rows * n_head * head_dim));
    let k_cache = g.input(TensorDesc::new(vec![kv_len * head_dim], DType::F16));
    let w = g.input(f32d(rows * n_head));
    let dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights: w,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        top_k: top_k as u32,
        scale: 1.0,
        pos: (kv_len - 1) as u32, // every key eligible
        block_ratio: 1,
    });

    let kf: Vec<u8> = cache
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let runner = |be: &dyn Backend| -> Vec<u32> {
        let plan = be.compile(&g).unwrap();
        let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
        let wb = be.alloc(wi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let kb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
        be.upload(kb.as_ref(), &kf).unwrap();
        let ob = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(w, wb.as_ref());
        b.bind(k_cache, kb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut bytes = vec![0u8; rows * top_k * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    };

    let c = runner(&cpu);
    println!("LightningIndexer head-sum: cpu={c:?} (want [1, 0, 2])");
    assert_eq!(c, vec![1, 0, 2], "the head reduction is not a sum");
    if let Some(vk) = gpu() {
        let v = runner(&vk);
        println!("LightningIndexer head-sum: vulkan={v:?}");
        assert_eq!(v, c, "LightningIndexer head-sum: Vulkan diverges from CPU");
    }
}

/// `Op::LightningIndexer::scale` cannot be guarded through this op's output, and this test exists
/// to SAY so rather than let someone add a test that only looks like it does.
///
/// The op emits ranks, and multiplying every per-head weight by one positive constant multiplies
/// every score by that constant, which is order-preserving — so dropping the `1/sqrt(head_dim *
/// n_head)` normaliser, or moving it from the weight onto the score, leaves the selected indices
/// identical. (Verified by injection while writing this: removing the `* scale` from the CPU arm
/// left every case in `lightning_indexer_parity` green.) The field is still carried, and still
/// applied to the WEIGHT rather than the score, because that is where llama.cpp's `ggml_scale` on
/// `indexer_weights` puts it — which is what keeps the intermediate SCORES comparable with the
/// reference during bring-up, and the only thing that could ever make the placement observable is
/// a knife-edge tie that rounding collapses.
///
/// So: this asserts the invariance, not the arithmetic. It goes red only if the op stops being a
/// pure ranking (e.g. if it ever emitted scores), which is exactly when a real scale test would
/// become possible.
#[test]
fn lightning_indexer_scale_cannot_change_the_selection() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, n_head, head_dim, kv_len, top_k, pos) = (2usize, 3usize, 8usize, 9usize, 5usize, 7);
    let keys: Vec<Vec<f32>> = (0..kv_len).map(|j| lidx_key_at(j, head_dim)).collect();
    let mut cache = vec![0f32; kv_len * head_dim];
    for (j, k) in keys.iter().enumerate() {
        cache[j * head_dim..][..head_dim].copy_from_slice(k);
    }
    let qi: Vec<f32> = (0..rows * n_head * head_dim)
        .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) / 8.0)
        .collect();
    let wi: Vec<f32> = (0..rows * n_head)
        .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) / 4.0)
        .collect();
    let kf: Vec<u8> = cache
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
        .collect();

    let select = |scale: f32| -> Vec<u32> {
        let mut g = Graph::new();
        let q = g.input(f32d(rows * n_head * head_dim));
        let k_cache = g.input(TensorDesc::new(vec![kv_len * head_dim], DType::F16));
        let w = g.input(f32d(rows * n_head));
        let dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights: w,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: 1,
        });
        let be: &dyn Backend = &cpu;
        let plan = be.compile(&g).unwrap();
        let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
        let wb = be.alloc(wi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let kb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
        be.upload(kb.as_ref(), &kf).unwrap();
        let ob = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(w, wb.as_ref());
        b.bind(k_cache, kb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut bytes = vec![0u8; rows * top_k * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    };

    let normalised = select(1.0 / ((head_dim * n_head) as f32).sqrt());
    println!("LightningIndexer scale invariance: {normalised:?}");
    assert_eq!(normalised, select(1.0), "scale 1 changed the selection");
    assert_eq!(normalised, select(64.0), "scale 64 changed the selection");
}

// ── Op::TopkMask (the indexer's top-k → the MLA score mask) ──────────────────────────────────

/// `Op::TopkMask` on CPU and Vulkan, driven by a REAL `Op::LightningIndexer` in the same graph.
///
/// Chained rather than fed a hand-made index tensor on purpose: the indices travel as i32 words in
/// an Internal handle (`Op::Argmax`'s carrier convention), and a standalone fixture would have to
/// fake that carrier — which is exactly the part a wrong reading would get wrong. Here the producer
/// and the consumer are the two real ops, and the expected mask is derived from
/// [`lightning_indexer_ref`], which knows nothing about either implementation.
#[test]
fn topk_mask_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // kv_len 300 is not a multiple of the 256-lane Vulkan workgroup, so the mask's fill loop runs a
    // partial tail; `pos` puts the causal cut inside the row so the tail of the selection comes
    // from the ineligible keys (whose mask slots the MLA loop never reads, but which must still be
    // written somewhere legal).
    let (rows, n_head, head_dim, kv_len, top_k, pos) =
        (3usize, 3usize, 8usize, 300usize, 7usize, 294usize);
    let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
    let keys: Vec<Vec<f32>> = (0..kv_len).map(|j| lidx_key_at(j, head_dim)).collect();
    let mut cache = vec![0f32; kv_len * head_dim];
    for (j, k) in keys.iter().enumerate() {
        cache[j * head_dim..][..head_dim].copy_from_slice(k);
    }
    let qi: Vec<f32> = (0..rows * n_head * head_dim)
        .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) / 8.0)
        .collect();
    let wi: Vec<f32> = (0..rows * n_head)
        .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) / 4.0)
        .collect();

    let mut g = Graph::new();
    let q = g.input(f32d(rows * n_head * head_dim));
    let k_cache = g.input(TensorDesc::new(vec![kv_len * head_dim], DType::F16));
    let w = g.input(f32d(rows * n_head));
    let idx = g.internal(TensorDesc::new(vec![rows * top_k], DType::I32));
    let dst = g.output(f32d(rows * kv_len));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights: w,
        dst: idx,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        top_k: top_k as u32,
        scale,
        pos: pos as u32,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        top_k: top_k as u32,
        block_ratio: 1,
        pos: pos as u32,
        select_tail: false,
    });

    let kf: Vec<u8> = cache
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let runner = |be: &dyn Backend| -> Vec<f32> {
        let plan = be.compile(&g).unwrap();
        let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
        let wb = be.alloc(wi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let kb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
        be.upload(kb.as_ref(), &kf).unwrap();
        let ob = be.alloc(rows * kv_len * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(w, wb.as_ref());
        b.bind(k_cache, kb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut bytes = vec![0u8; rows * kv_len * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };

    // Expected mask, from the indexer's own from-formula reference: 0.0 at each selected key,
    // -inf everywhere else.
    let (sel, _) = lightning_indexer_ref(
        &qi, &keys, &wi, rows, n_head, head_dim, kv_len, top_k, scale, pos, 1,
    );
    let mut want = vec![f32::NEG_INFINITY; rows * kv_len];
    for r in 0..rows {
        for s in 0..top_k {
            want[r * kv_len + sel[r * top_k + s] as usize] = 0.0;
        }
    }
    // The check is only meaningful if the mask really is mostly -inf.
    let zeros = want.iter().filter(|v| **v == 0.0).count();
    println!("TopkMask: {zeros} selected slots of {}", rows * kv_len);
    assert_eq!(
        zeros,
        rows * top_k,
        "the reference selection has duplicate indices — the fixture, not the op, is wrong"
    );

    let c = runner(&cpu);
    assert_eq!(c, want, "TopkMask: CPU diverges from the contract");
    if let Some(vk) = gpu() {
        let v = runner(&vk);
        assert_eq!(v, c, "TopkMask: Vulkan diverges from CPU");
    }
}

/// An indexer or top-k mask over no keys is refused on the host rather than run: before the first
/// block completes, V4's LID cache has nothing to score, and the emit skips both ops (and passes
/// the CSA segment no bias). The control (one key, `top_k` 1) runs on both backends.
#[test]
fn lightning_indexer_and_topk_mask_refuse_zero_keys() {
    let lidx = |kv_len: u32, top_k: u32| {
        let mut g = Graph::new();
        let q = g.input(f32d(2 * 8));
        let k_cache = g.input(TensorDesc::new(vec![8], DType::F16));
        let w = g.input(f32d(2));
        let dst = g.output(TensorDesc::new(vec![1], DType::I32));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights: w,
            dst,
            rows: 1,
            kv_len,
            n_head: 2,
            head_dim: 8,
            top_k,
            scale: 0.25,
            pos: 3,
            block_ratio: 4,
        });
        (g, dst)
    };
    let mask = |kv_len: u32, top_k: u32| {
        let mut g = Graph::new();
        let idx = g.input(TensorDesc::new(vec![1], DType::I32));
        let dst = g.output(f32d(1));
        g.push(Op::TopkMask {
            idx,
            dst,
            rows: 1,
            kv_len,
            top_k,
            block_ratio: 1,
            pos: 3,
            select_tail: false,
        });
        (g, dst)
    };
    let cpu = infr_cpu::CpuBackend::new();
    let vk = gpu();
    let mut backends: Vec<(&str, &dyn Backend)> = vec![("cpu", &cpu)];
    if let Some(vk) = &vk {
        backends.push(("vulkan", vk));
    }
    for (name, be) in backends {
        for (what, (g, out)) in [("indexer", lidx(1, 1)), ("mask", mask(1, 1))] {
            assert_eq!(exec_zeroed(be, &g, out), Ok(()), "{name}: {what} control");
        }
        for (what, (g, out)) in [
            ("indexer kv_len 0", lidx(0, 0)),
            ("indexer top_k 0", lidx(1, 0)),
            ("mask kv_len 0", mask(0, 0)),
            ("mask top_k 0", mask(1, 0)),
        ] {
            let err = exec_zeroed(be, &g, out).expect_err(what);
            println!("{name}: {what}: {err}");
            assert!(
                err.contains("selects nothing"),
                "{name}: {what} refused for another reason: {err}"
            );
        }
    }
}

/// `Op::LightningIndexer`'s `block_ratio`: key `j` is eligible for the row at `abs` iff
/// `j < (abs + 1) / block_ratio`, against the f64 definition (exact, indices are discrete) on
/// CPU and Vulkan. The cases put a query on each side of a block boundary, cover `top_k`
/// smaller than the eligible count and equal to every key (the short rows then fill the tail),
/// a row that sees no key at all, and ratio 128. Ratio 1 is `lightning_indexer_parity` above.
#[test]
fn lightning_indexer_block_ratio_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // (name, rows, pos, kv_len, n_head, head_dim, top_k, ratio)
    let cases = [
        // Rows at positions 37..42: 9, 9, 10, 10, 10, 10 eligible — row 2 completes block 9.
        ("prefill across a block, top_k bites", 6, 37, 10, 3, 8, 4, 4),
        ("prefill, top_k every key", 6, 37, 10, 3, 8, 10, 4),
        ("decode completing a block", 1, 39, 10, 4, 8, 3, 4),
        ("decode one short of a block", 1, 38, 10, 4, 8, 9, 4),
        ("no key eligible yet", 3, 0, 1, 2, 8, 1, 4),
        ("ratio 128", 3, 254, 2, 3, 8, 2, 128),
    ];
    let mut ratio_matters = 0;
    for (name, rows, pos, kv_len, n_head, head_dim, top_k, ratio) in cases {
        let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
        let keys: Vec<Vec<f32>> = (0..kv_len).map(|j| lidx_key_at(j, head_dim)).collect();
        let cache: Vec<f32> = keys.concat();
        let qi: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) / 8.0)
            .collect();
        let wi: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) / 4.0)
            .collect();
        let (want, scores) = lightning_indexer_ref(
            &qi, &keys, &wi, rows, n_head, head_dim, kv_len, top_k, scale, pos, ratio,
        );
        for (t, sc) in scores.iter().enumerate() {
            let hi = ((pos + t + 1) / ratio).min(kv_len);
            assert_scores_separated(sc, hi, &format!("{name} row {t}"));
        }
        let (per_token, _) = lightning_indexer_ref(
            &qi, &keys, &wi, rows, n_head, head_dim, kv_len, top_k, scale, pos, 1,
        );
        if per_token != want {
            ratio_matters += 1;
        }

        let mut g = Graph::new();
        let q = g.input(f32d(rows * n_head * head_dim));
        let k_cache = g.input(TensorDesc::new(vec![kv_len * head_dim], DType::F16));
        let w = g.input(f32d(rows * n_head));
        let dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights: w,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: ratio as u32,
        });
        let binds = [
            (
                q,
                bytemuck::cast_slice(&qi).to_vec(),
                BufferUsage::Activations,
            ),
            (
                w,
                bytemuck::cast_slice(&wi).to_vec(),
                BufferUsage::Activations,
            ),
            (k_cache, f16_bytes(&cache), BufferUsage::Activations),
        ];
        let idx =
            |be: &dyn Backend| -> Vec<u32> { bits(&exec_bytes(be, &g, &binds, dst, rows * top_k)) };
        let c = idx(&cpu);
        println!("LightningIndexer ratio {ratio} {name}: cpu={c:?} ref={want:?}");
        assert_eq!(
            c, want,
            "LightningIndexer ratio {ratio} {name}: CPU vs definition"
        );
        if let Some(vk) = gpu() {
            assert_eq!(
                idx(&vk),
                c,
                "LightningIndexer ratio {ratio} {name}: Vulkan vs CPU"
            );
        }
    }
    assert!(
        ratio_matters >= 3,
        "only {ratio_matters} cases select differently with the ratio ignored"
    );
}

/// Block-sparse `Op::TopkMask` (`block_ratio > 1`, both `select_tail = false` and `true`) on CPU
/// and Vulkan — standalone (unfused) and fused into `LightningIndexer → TopkMask`
/// (`lightning_indexer_mask`), checking exact bit equality across block boundaries and partial
/// tails and verifying the fused hot path pays zero extra `topk_mask` dispatch.
#[test]
fn topk_mask_block_sparse_parity() {
    let cpu = infr_cpu::CpuBackend::new();

    // 1. Standalone (unfused) block-sparse TopkMask across partial tails, exact boundaries, and
    //    `n_vis == 0` rows.
    let cases = [
        // (name, rows, kv_len, top_k, block_ratio, pos)
        ("partial_tail_ratio4", 6, 19, 2, 4, 2),
        ("exact_boundary_ratio4", 4, 16, 2, 4, 12),
        ("wide_ratio8_past_kv", 5, 27, 2, 8, 24),
        ("zero_complete_blocks_first_row", 5, 11, 1, 4, 0),
    ];
    for (name, rows, kv_len, top_k, block_ratio, pos) in cases {
        let n_blocks = kv_len / block_ratio;
        let ids: Vec<u32> = (0..rows)
            .flat_map(|r| (0..top_k).map(move |s| ((r * 3 + s * 2 + 1) % n_blocks) as u32))
            .collect();
        let id_bytes: Vec<u8> = bytemuck::cast_slice(&ids).to_vec();

        for select_tail in [false, true] {
            let mut g = Graph::new();
            // `Op::TopkMask` reads raw u32 bit patterns from its index carrier (the `Op::Argmax`
            // / `Op::LightningIndexer` convention), so a host-uploaded input uses `DType::F32`.
            let idx = g.input(TensorDesc::new(vec![rows * top_k], DType::F32));
            let dst = g.output(f32d(rows * kv_len));
            g.push(Op::TopkMask {
                idx,
                dst,
                rows: rows as u32,
                kv_len: kv_len as u32,
                top_k: top_k as u32,
                block_ratio: block_ratio as u32,
                pos: pos as u32,
                select_tail,
            });
            let binds = [(idx, id_bytes.clone(), BufferUsage::Activations)];
            let c = exec_bytes(&cpu, &g, &binds, dst, rows * kv_len);
            if let Some(vk) = gpu() {
                let v = exec_bytes(&vk, &g, &binds, dst, rows * kv_len);
                assert_eq!(
                    v, c,
                    "TopkMask standalone {name} (select_tail={select_tail}): Vulkan vs CPU"
                );
            }
        }
    }

    // 2. Fused `LightningIndexer → TopkMask` with `block_ratio > 1` (both `select_tail = false`
    //    and `true`): verify exact parity AND that `lightning_indexer_mask` runs without a
    //    separate `topk_mask` dispatch.
    for select_tail in [false, true] {
        let (rows, block_ratio, n_blocks, tail, top_k, pos) =
            (5usize, 4usize, 6usize, 3usize, 2usize, 18usize);
        let mask_kv_len = n_blocks * block_ratio + tail;
        let (n_head, head_dim) = (3usize, 8usize);
        let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
        let keys: Vec<Vec<f32>> = (0..n_blocks).map(|j| lidx_key_at(j, head_dim)).collect();
        let cache: Vec<f32> = keys.concat();
        let qi: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 7 + 5) % 13) as f32 - 6.0) / 8.0)
            .collect();
        let wi: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 5 + 3) % 9) as f32 - 4.0) / 4.0)
            .collect();

        let mut g = Graph::new();
        let q = g.input(f32d(rows * n_head * head_dim));
        let k_cache = g.input(TensorDesc::new(vec![n_blocks * head_dim], DType::F16));
        let w = g.input(f32d(rows * n_head));
        let ix = g.internal(TensorDesc::new(vec![rows * top_k], DType::I32));
        let mask = g.output(f32d(rows * mask_kv_len));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights: w,
            dst: ix,
            rows: rows as u32,
            kv_len: n_blocks as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: block_ratio as u32,
        });
        g.push(Op::TopkMask {
            idx: ix,
            dst: mask,
            rows: rows as u32,
            kv_len: mask_kv_len as u32,
            top_k: top_k as u32,
            block_ratio: block_ratio as u32,
            pos: pos as u32,
            select_tail,
        });
        let binds = [
            (
                q,
                bytemuck::cast_slice(&qi).to_vec(),
                BufferUsage::Activations,
            ),
            (
                w,
                bytemuck::cast_slice(&wi).to_vec(),
                BufferUsage::Activations,
            ),
            (k_cache, f16_bytes(&cache), BufferUsage::Activations),
        ];
        #[cfg_attr(
            target_os = "macos",
            allow(unused_variables, reason = "only checked by Vulkan parity helper")
        )]
        let c = exec_bytes(&cpu, &g, &binds, mask, rows * mask_kv_len);
        #[cfg(not(target_os = "macos"))]
        check_fused_topk_mask_vulkan(
            block_ratio,
            select_tail,
            &g,
            &binds,
            mask,
            rows * mask_kv_len,
            &c,
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn check_fused_topk_mask_vulkan(
    block_ratio: usize,
    select_tail: bool,
    g: &Graph,
    binds: &[(TensorId, Vec<u8>, BufferUsage)],
    mask: TensorId,
    out_len: usize,
    c: &[f32],
) {
    if let Some(vk) = gpu() {
        let v = exec_bytes(&vk, g, binds, mask, out_len);
        assert_eq!(
            v, c,
            "fused LightningIndexer+TopkMask (block_ratio={block_ratio}, select_tail={select_tail}): Vulkan vs CPU"
        );
        let built = vk.built_kernel_names();
        assert!(
            built.contains(&"lightning_indexer_mask"),
            "expected fused lightning_indexer_mask to build: {built:?}"
        );
        assert!(
            !built.contains(&"topk_mask"),
            "fused block-sparse TopkMask must not dispatch standalone topk_mask: {built:?}"
        );
    }
}

/// Two-stage `Op::LightningIndexerCand` (source block-max pool with `+1e30` newest-block pin +
/// block-restricted consumer scoring) on CPU and Vulkan across `block_ratio = 1` and `> 1`,
/// partial last blocks, decode and multi-row prefill, `top_k` past allowed keys, and `hi == 0`.
#[test]
fn lightning_indexer_cand_parity() {
    let cpu = infr_cpu::CpuBackend::new();

    // (name, rows, pos, kv_len, n_head, head_dim, top_k, cand_bs, cand_top_k, ratio)
    let cases = [
        ("prefill_ratio1_partial_blk", 5, 11, 18, 3, 8, 5, 4, 2, 1),
        ("decode_ratio1_newest_pin", 1, 17, 18, 4, 8, 4, 4, 2, 1),
        ("prefill_ratio4_partial_blk", 6, 37, 11, 3, 8, 4, 3, 2, 4),
        ("consumer_topk_past_allowed", 3, 14, 15, 2, 8, 9, 4, 1, 1),
        ("hi_zero_row", 3, 0, 5, 2, 8, 2, 2, 2, 4),
    ];

    for (name, rows, pos, kv_len, n_head, head_dim, top_k, cand_bs, cand_top_k, ratio) in cases {
        let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
        // Make earlier keys slightly stronger than later keys so the newest-block `+1e30` pin
        // genuinely overrides raw block maxes on `decode_ratio1_newest_pin`.
        let keys: Vec<Vec<f32>> = (0..kv_len)
            .map(|j| {
                let decay = 1.0 - 0.03 * (j as f32);
                lidx_key_at(j, head_dim)
                    .into_iter()
                    .map(|x| x * decay)
                    .collect()
            })
            .collect();
        let cache: Vec<f32> = keys.concat();
        let qi: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 11 + 3) % 15) as f32 - 7.0) / 8.0)
            .collect();
        let wi: Vec<f32> = (0..rows * n_head)
            .map(|i| (((i * 7 + 2) % 9) as f32 + 1.0) / 8.0)
            .collect();
        let q2i: Vec<f32> = (0..rows * n_head * head_dim)
            .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) / 8.0)
            .collect();

        // Chained graph: source op writes `src_dst` and `cand_buf`, consumer op reads `cand_buf`
        // and writes `con_dst`. Check all three outputs (`src_dst`, `cand_buf`, `con_dst`).
        let mut g = Graph::new();
        let q = g.input(f32d(rows * n_head * head_dim));
        let q2 = g.input(f32d(rows * n_head * head_dim));
        let k_cache = g.input(TensorDesc::new(vec![kv_len * head_dim], DType::F16));
        let w = g.input(f32d(rows * n_head));
        let src_dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
        let cand_buf = g.output(TensorDesc::new(vec![rows * cand_top_k], DType::I32));
        let con_dst = g.output(TensorDesc::new(vec![rows * top_k], DType::I32));
        g.push(Op::LightningIndexerCand {
            q,
            k_cache,
            weights: w,
            dst: src_dst,
            cand_src: None,
            cand_dst: Some(cand_buf),
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            cand_block_size: cand_bs as u32,
            cand_top_k: cand_top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: ratio as u32,
        });
        g.push(Op::LightningIndexerCand {
            q: q2,
            k_cache,
            weights: w,
            dst: con_dst,
            cand_src: Some(cand_buf),
            cand_dst: None,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            top_k: top_k as u32,
            cand_block_size: cand_bs as u32,
            cand_top_k: cand_top_k as u32,
            scale,
            pos: pos as u32,
            block_ratio: ratio as u32,
        });

        let run = |be: &dyn Backend| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let plan = be.compile(&g).unwrap();
            let bq = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(bq.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
            let bq2 = be.alloc(q2i.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(bq2.as_ref(), bytemuck::cast_slice(&q2i)).unwrap();
            let bk = be.alloc(cache.len() * 2, BufferUsage::Activations).unwrap();
            be.upload(bk.as_ref(), &f16_bytes(&cache)).unwrap();
            let bw = be.alloc(wi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(bw.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
            let bs = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
            let bc = be
                .alloc(rows * cand_top_k * 4, BufferUsage::Readback)
                .unwrap();
            let bd = be.alloc(rows * top_k * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(q, bq.as_ref());
            b.bind(q2, bq2.as_ref());
            b.bind(k_cache, bk.as_ref());
            b.bind(w, bw.as_ref());
            b.bind(src_dst, bs.as_ref());
            b.bind(cand_buf, bc.as_ref());
            b.bind(con_dst, bd.as_ref());
            be.execute(plan.as_ref(), &b).unwrap();
            let mut o_src = vec![0u32; rows * top_k];
            let mut o_cand = vec![0u32; rows * cand_top_k];
            let mut o_con = vec![0u32; rows * top_k];
            be.download(bs.as_ref(), bytemuck::cast_slice_mut(&mut o_src))
                .unwrap();
            be.download(bc.as_ref(), bytemuck::cast_slice_mut(&mut o_cand))
                .unwrap();
            be.download(bd.as_ref(), bytemuck::cast_slice_mut(&mut o_con))
                .unwrap();
            (o_src, o_cand, o_con)
        };

        #[cfg_attr(
            target_os = "macos",
            allow(
                unused_variables,
                reason = "cs/cd are only checked by Vulkan parity helper"
            )
        )]
        let (cs, cc, cd) = run(&cpu);
        if name == "decode_ratio1_newest_pin" {
            let newest_blk = ((pos + 1) / ratio - 1) / cand_bs;
            assert_eq!(
                cc[0] as usize, newest_blk,
                "newest visible block {newest_blk} must be pinned first in cand_dst: {cc:?}"
            );
        }
        #[cfg(not(target_os = "macos"))]
        check_lightning_indexer_cand_vulkan(name, &cs, &cc, &cd, run);
    }
}

#[cfg(not(target_os = "macos"))]
fn check_lightning_indexer_cand_vulkan(
    name: &str,
    cs: &[u32],
    cc: &[u32],
    cd: &[u32],
    run: impl FnOnce(&dyn Backend) -> (Vec<u32>, Vec<u32>, Vec<u32>),
) {
    if let Some(vk) = gpu() {
        let (vs, vc, vd) = run(&vk);
        assert_eq!(vs, cs, "LightningIndexerCand {name} src dst: Vulkan vs CPU");
        assert_eq!(
            vc, cc,
            "LightningIndexerCand {name} cand_dst: Vulkan vs CPU"
        );
        assert_eq!(vd, cd, "LightningIndexerCand {name} con dst: Vulkan vs CPU");
        let built = vk.built_kernel_names();
        assert!(
            built.contains(&"lightning_indexer_cand_dst"),
            "expected lightning_indexer_cand_dst to build: {built:?}"
        );
        assert!(
            built.contains(&"lightning_indexer_cand_src"),
            "expected lightning_indexer_cand_src to build: {built:?}"
        );
    }
}

/// `Op::MsaIndexer` and `Op::MsaAttention`: MiniMax M3 block-sparse indexer (block max-pool,
/// local-block forcing, tie-breaking toward lower block index) chained into sparse GQA attention
/// over the selected blocks. Checks exact index equality and attention output parity between
/// Vulkan and CPU across short prefill, local-forced decode, multi-tile blocks (`block_size > 64`),
/// and non-8-multiple head widths.
#[test]
fn msa_indexer_and_attention_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    struct Case {
        name: &'static str,
        rows: usize,
        pos: usize,
        kv_len: usize,
        cap: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        idx_dim: usize,
        block_size: usize,
        top_k: usize,
        local_blocks: usize,
        iq_f16: bool,
    }
    let cases = [
        Case {
            name: "prefill_pos0_short_gqa",
            rows: 4,
            pos: 0,
            kv_len: 10,
            cap: 16,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            idx_dim: 16,
            block_size: 3,
            top_k: 2,
            local_blocks: 1,
            iq_f16: false,
        },
        Case {
            name: "decode_local_force_and_ties_q16",
            rows: 1,
            pos: 19,
            kv_len: 20,
            cap: 24,
            n_head: 6,
            n_kv: 2,
            head_dim: 16,
            idx_dim: 16,
            block_size: 4,
            top_k: 3,
            local_blocks: 2,
            iq_f16: true,
        },
        Case {
            name: "wide_block_size_gt_64_hd64",
            rows: 2,
            pos: 150,
            kv_len: 152,
            cap: 160,
            n_head: 4,
            n_kv: 2,
            head_dim: 64,
            idx_dim: 64,
            block_size: 70,
            top_k: 2,
            local_blocks: 1,
            iq_f16: true,
        },
        Case {
            name: "tail_hd12_no_local_mqa",
            rows: 2,
            pos: 8,
            kv_len: 10,
            cap: 10,
            n_head: 2,
            n_kv: 1,
            head_dim: 12,
            idx_dim: 12,
            block_size: 3,
            top_k: 2,
            local_blocks: 0,
            iq_f16: false,
        },
    ];

    for c in cases {
        let iq_data: Vec<f32> = (0..c.rows * c.n_kv * c.idx_dim)
            .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) / 8.0)
            .collect();
        let mut ik_data = vec![0f32; c.cap * c.idx_dim];
        for j in 0..c.kv_len {
            // Give blocks 0 and 1 identical keys in `decode_local_force_and_ties` so tie-breaking
            // toward the lower block index is exercised directly.
            let src_j = if c.name == "decode_local_force_and_ties_q16" && (4..8).contains(&j) {
                j - 4
            } else {
                j
            };
            for d in 0..c.idx_dim {
                ik_data[j * c.idx_dim + d] = ((((src_j * 7 + d * 5 + 1) % 19) as f32) - 9.0) / 8.0;
            }
        }
        let q_data: Vec<f32> = (0..c.rows * c.n_head * c.head_dim)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) / 16.0)
            .collect();
        let mut k_data = vec![0f32; c.cap * c.n_kv * c.head_dim];
        let mut v_data = vec![0f32; c.cap * c.n_kv * c.head_dim];
        for i in 0..c.kv_len * c.n_kv * c.head_dim {
            k_data[i] = (((i * 5 + 3) % 19) as f32 - 9.0) / 16.0;
            v_data[i] = (((i * 9 + 1) % 17) as f32 - 8.0) / 8.0;
        }
        let scale = 1.0 / (c.head_dim as f32).sqrt();

        let mut g = Graph::new();
        let iq = g.input(TensorDesc::new(
            vec![iq_data.len()],
            if c.iq_f16 { DType::F16 } else { DType::F32 },
        ));
        let ik = g.input(TensorDesc::new(vec![ik_data.len()], DType::F16));
        let q = g.input(TensorDesc::new(vec![q_data.len()], DType::F16));
        let kc = g.input(TensorDesc::new(vec![k_data.len()], DType::F16));
        let vc = g.input(TensorDesc::new(vec![v_data.len()], DType::F16));
        let block_idx = g.output(TensorDesc::new(vec![c.rows * c.n_kv * c.top_k], DType::I32));
        let attn_out = g.output(f32d(c.rows * c.n_head * c.head_dim));
        g.push(Op::MsaIndexer {
            q: iq,
            k_cache: ik,
            dst: block_idx,
            rows: c.rows as u32,
            kv_len: c.kv_len as u32,
            n_head: c.n_kv as u32,
            head_dim: c.idx_dim as u32,
            block_size: c.block_size as u32,
            top_k: c.top_k as u32,
            local_blocks: c.local_blocks as u32,
            pos: c.pos as u32,
        });
        g.push(Op::MsaAttention {
            q,
            k_cache: kc,
            v_cache: vc,
            block_idx,
            dst: attn_out,
            rows: c.rows as u32,
            kv_len: c.kv_len as u32,
            n_head: c.n_head as u32,
            n_kv: c.n_kv as u32,
            head_dim: c.head_dim as u32,
            scale,
            block_size: c.block_size as u32,
            top_k: c.top_k as u32,
            pos: c.pos as u32,
        });

        let run = |be: &dyn Backend| -> (Vec<u32>, Vec<f32>) {
            let plan = be.compile(&g).unwrap();
            let biq = if c.iq_f16 {
                let buf = be
                    .alloc(iq_data.len() * 2, BufferUsage::Activations)
                    .unwrap();
                be.upload(buf.as_ref(), &f16_bytes(&iq_data)).unwrap();
                buf
            } else {
                let buf = be
                    .alloc(iq_data.len() * 4, BufferUsage::Activations)
                    .unwrap();
                be.upload(buf.as_ref(), bytemuck::cast_slice(&iq_data))
                    .unwrap();
                buf
            };
            let bik = be
                .alloc(ik_data.len() * 2, BufferUsage::Activations)
                .unwrap();
            be.upload(bik.as_ref(), &f16_bytes(&ik_data)).unwrap();
            let bq = be
                .alloc(q_data.len() * 2, BufferUsage::Activations)
                .unwrap();
            be.upload(bq.as_ref(), &f16_bytes(&q_data)).unwrap();
            let bk = be
                .alloc(k_data.len() * 2, BufferUsage::Activations)
                .unwrap();
            be.upload(bk.as_ref(), &f16_bytes(&k_data)).unwrap();
            let bv = be
                .alloc(v_data.len() * 2, BufferUsage::Activations)
                .unwrap();
            be.upload(bv.as_ref(), &f16_bytes(&v_data)).unwrap();
            let bidx = be
                .alloc(c.rows * c.n_kv * c.top_k * 4, BufferUsage::Readback)
                .unwrap();
            let bout = be
                .alloc(c.rows * c.n_head * c.head_dim * 4, BufferUsage::Readback)
                .unwrap();
            let mut b = Bindings::new();
            b.bind(iq, biq.as_ref());
            b.bind(ik, bik.as_ref());
            b.bind(q, bq.as_ref());
            b.bind(kc, bk.as_ref());
            b.bind(vc, bv.as_ref());
            b.bind(block_idx, bidx.as_ref());
            b.bind(attn_out, bout.as_ref());
            be.execute(plan.as_ref(), &b).unwrap();
            let mut idx_out = vec![0u32; c.rows * c.n_kv * c.top_k];
            let mut out = vec![0f32; c.rows * c.n_head * c.head_dim];
            be.download(bidx.as_ref(), bytemuck::cast_slice_mut(&mut idx_out))
                .unwrap();
            be.download(bout.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            (idx_out, out)
        };

        #[cfg_attr(
            target_os = "macos",
            allow(unused_variables, reason = "only checked by Vulkan parity helper")
        )]
        let (c_idx, c_out) = run(&cpu);
        #[cfg(not(target_os = "macos"))]
        check_msa_vulkan(c.name, c.iq_f16, &c_idx, &c_out, run);
    }
}

#[cfg(not(target_os = "macos"))]
fn check_msa_vulkan(
    name: &str,
    iq_f16: bool,
    c_idx: &[u32],
    c_out: &[f32],
    run: impl FnOnce(&dyn Backend) -> (Vec<u32>, Vec<f32>),
) {
    if let Some(vk) = gpu() {
        let (v_idx, v_out) = run(&vk);
        assert_eq!(v_idx, c_idx, "MsaIndexer {name}: Vulkan vs CPU");
        let max_diff = c_out
            .iter()
            .zip(&v_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "MsaAttention {name}: Vulkan vs CPU max |diff| {max_diff:e}",
        );
        let built = vk.built_kernel_names();
        let expected_idx = if iq_f16 {
            "msa_indexer_q16"
        } else {
            "msa_indexer"
        };
        assert!(
            built.contains(&expected_idx),
            "expected {expected_idx} to build: {built:?}"
        );
        assert!(
            built.contains(&"msa_attention"),
            "expected msa_attention to build: {built:?}"
        );
    }
}
