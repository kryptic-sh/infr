use super::*;
use crate::tests::f32_bytes;
use infr_core::tensor::TensorDesc;

/// One owned buffer bound to `Op::Mla`'s `k_cache` and to a weight it reads is refused by
/// name: the op holds the cache's lock while it reads `wk_b` and `wv_b`, so the second lock on
/// the same mutex would hang with no message.
#[test]
fn mla_refuses_one_owned_buffer_bound_to_the_cache_and_a_weight() {
    super::watchdog::within(|| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![2, 8], DType::F32));
        let wk_b = g.weight(TensorDesc::new(vec![1, 4, 4], DType::F32));
        let wv_b = g.weight(TensorDesc::new(vec![1, 4, 4], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: 1,
            kv_len: 2,
            n_head: 1,
            q_head_dim: 8,
            kv_lora_rank: 4,
            qk_nope_dim: 4,
            qk_rope_dim: 4,
            v_head_dim: 4,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 1,
            theta: 1e4,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        let be = CpuBackend::new();
        let alloc = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let (qb, shared, wvb, yb) = (alloc(8), alloc(16), alloc(16), alloc(4));
        let mut bind = Bindings::new();
        bind.bind(q, qb.as_ref());
        bind.bind(k_cache, shared.as_ref());
        bind.bind(wk_b, shared.as_ref());
        bind.bind(wv_b, wvb.as_ref());
        bind.bind(dst, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        let msg = be
            .execute(plan.as_ref(), &bind)
            .expect_err("the doubly bound cache was not refused")
            .to_string();
        assert!(
            msg.contains("Op::Mla: k_cache and wk_b are bound to the same owned buffer"),
            "{msg}"
        );
    })
}

/// `Op::AttnTemp` against an f64 reference of `llm_graph_input_attn_temp`'s factor, out of
/// place and in place, on every shared case. Within a few f32 roundings: the factor and the
/// product are each rounded once, and the logarithm is the correctly rounded f32 one.
#[test]
fn attn_temp_matches_the_reference_factor() {
    let be = CpuBackend::new();
    for case in infr_testkit::attn_temp_cases() {
        infr_testkit::check_attn_temp(&be, case, f64::ln, 5e-7);
    }
}

/// A causal prefill `Op::Attention` of `rows` query rows at position `pos` over an f16 K/V
/// cache, through `execute` on `be` inside a rayon pool of `threads` (which sizes the spin
/// pool), returning its `[rows, n_head * head_dim]` output.
fn run_attention(be: CpuBackend, threads: usize, rows: usize, pos: usize) -> Vec<f32> {
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let kv_len = pos + rows;
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
        .collect();
    let kv = |seed: usize| -> Vec<u8> {
        (0..kv_len * nkv * hd)
            .flat_map(|i| {
                let v = ((i * 17 + seed) % 89) as f32 / 30.0 - 1.4;
                half::f16::from_f32(v).to_le_bytes()
            })
            .collect()
    };
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let ki = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (qb, kb, vb) = (up(&f32_bytes(&q)), up(&kv(3)), up(&kv(11)));
    let ob = be
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    b.bind(qi, qb.as_ref());
    b.bind(ki, kb.as_ref());
    b.bind(vi, vb.as_ref());
    b.bind(dst, ob.as_ref());
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap());
    let mut bytes = vec![0u8; rows * nh * hd * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Blocked prefill attention gives the bits of one (row, head) pair per task, the
/// unblocked decomposition, on one thread and on several: a whole number of blocks plus a
/// partial last one, from position 0 and from a later position.
#[test]
fn attention_blocks_match_one_pair_per_task_bitwise() {
    let rows = 2 * ATTN_QUERY_BLOCK + 5;
    for pos in [0usize, 9] {
        let mut per_pair = CpuBackend::new();
        per_pair.attn_query_block = 1;
        let want = run_attention(per_pair, 1, rows, pos);
        assert!(want.iter().all(|v| v.is_finite()), "non-finite output");
        let nonzero = want.iter().filter(|v| **v != 0.0).count();
        assert!(
            nonzero > want.len() / 2,
            "vacuous output: {nonzero} non-zero"
        );
        for threads in [1usize, 8] {
            let got = run_attention(CpuBackend::new(), threads, rows, pos);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "pos={pos} threads={threads} element {i}: {g} vs {w}"
                );
            }
        }
    }
}

/// A cache's bytes at `dt` for `n` values from a fixed pattern: f16 and f32 as they are,
/// Q8_0 as blocks of an f16 scale and 32 signed bytes.
fn kv_bytes(dt: DType, n: usize, seed: usize) -> Vec<u8> {
    let val = |i: usize| ((i * 17 + seed) % 89) as f32 / 30.0 - 1.4;
    match dt {
        DType::F16 => (0..n)
            .flat_map(|i| half::f16::from_f32(val(i)).to_le_bytes())
            .collect(),
        DType::F32 => (0..n).flat_map(|i| val(i).to_le_bytes()).collect(),
        DType::Q8_0 => (0..n / 32)
            .flat_map(|b| {
                let d = half::f16::from_f32(0.02 + (b % 5) as f32 / 100.0).to_le_bytes();
                let qs = (0..32).map(move |j| ((b * 7 + j * 5 + seed) % 255) as u8 as i8 as u8);
                d.into_iter().chain(qs)
            })
            .collect(),
        _ => unreachable!("no test cache at {dt:?}"),
    }
}

/// How an attention test binds its V cache.
#[derive(Clone, Copy)]
enum KvShare {
    /// Its own tensor and buffer.
    Apart,
    /// The K cache's tensor itself (deepseek4's attention reads K rows as V).
    OneTensor,
    /// A tensor of its own bound to the K cache's buffer.
    OneBuffer,
}

/// One `Op::Attention` of `rows` query rows at `pos` over caches of `kdt` and `vdt` holding
/// `cap_rows` rows (the ring a sliding window recycles when that is below the keys read).
fn run_attention_kv(
    be: &CpuBackend,
    (rows, pos): (usize, usize),
    (nh, nkv, hd): (usize, usize, usize),
    (kdt, vdt): (DType, DType),
    cap_rows: Option<usize>,
    window: usize,
    share: KvShare,
) -> Vec<f32> {
    let kv_len = pos + rows;
    let cap_rows = cap_rows.unwrap_or(kv_len);
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
        .collect();
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let ki = g.input(TensorDesc::new(vec![cap_rows * nkv * hd], kdt));
    let vi = match share {
        KvShare::OneTensor => ki,
        _ => g.input(TensorDesc::new(vec![cap_rows * nkv * hd], vdt)),
    };
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: if window > 0 {
            AttnMask::SlidingWindow(window)
        } else {
            AttnMask::Causal
        },
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let n = cap_rows * nkv * hd;
    let (qb, kb) = (up(&f32_bytes(&q)), up(&kv_bytes(kdt, n, 3)));
    // Only a V cache of its own has bytes to upload.
    let vb = matches!(share, KvShare::Apart).then(|| up(&kv_bytes(vdt, n, 11)));
    let ob = be
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let mut b = Bindings::new();
    b.bind(qi, qb.as_ref());
    b.bind(ki, kb.as_ref());
    match share {
        KvShare::Apart => {
            b.bind(vi, vb.as_ref().expect("uploaded above").as_ref());
        }
        KvShare::OneTensor => {}
        KvShare::OneBuffer => {
            b.bind(vi, kb.as_ref());
        }
    }
    b.bind(dst, ob.as_ref());
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap());
    let mut bytes = vec![0u8; rows * nh * hd * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// An f16 or f32 KV cache read in place gives the bits of the same cache widened to f32 first,
/// the other path: decode at lengths off the 4-key and 8-lane strides, prefill, GQA
/// groups of 1, 2 and 4, head sizes with and without a sub-8 tail, a sliding-window ring, and
/// K and V of different dtypes (one side in place, the other materialized).
#[test]
fn attention_reads_kv_in_place_bitwise_like_the_widened_copy() {
    use DType::{F16, F32, Q8_0};
    // (rows, pos), (n_head, n_kv, head_dim), (K dtype, V dtype), ring rows, window
    #[expect(
        clippy::type_complexity,
        reason = "one literal table of cases, its columns named above"
    )]
    let cases: Vec<(
        (usize, usize),
        (usize, usize, usize),
        (DType, DType),
        Option<usize>,
        usize,
    )> = vec![
        ((1, 0), (4, 4, 64), (F16, F16), None, 0),
        ((1, 4), (4, 4, 64), (F16, F16), None, 0),
        ((1, 6), (4, 2, 64), (F16, F16), None, 0),
        ((1, 7), (8, 2, 128), (F16, F16), None, 0),
        ((1, 12), (4, 1, 64), (F16, F16), None, 0),
        ((1, 36), (4, 2, 40), (F16, F16), None, 0),
        ((1, 36), (4, 2, 36), (F16, F16), None, 0),
        ((1, 36), (4, 2, 64), (F16, F32), None, 0),
        ((1, 36), (4, 2, 64), (F16, Q8_0), None, 0),
        ((1, 36), (4, 2, 64), (Q8_0, F16), None, 0),
        ((1, 36), (4, 2, 64), (F32, F32), None, 0),
        ((9, 0), (4, 2, 64), (F16, F16), None, 0),
        ((13, 5), (8, 2, 128), (F16, F16), None, 0),
        ((5, 11), (4, 2, 40), (F16, F32), None, 0),
        // A ring of 12 rows under a window of 5, read after 39 positions.
        ((1, 39), (4, 2, 64), (F16, F16), Some(12), 5),
        ((3, 36), (4, 2, 64), (F16, F16), Some(12), 5),
    ];
    let in_place = CpuBackend::new();
    let mut widened = CpuBackend::new();
    widened.attn_kv_in_place = false;
    let sides = |be: &CpuBackend| {
        be.kv_sides_in_place
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    for (shape, heads, dts, ring, window) in cases {
        let before = (sides(&widened), sides(&in_place));
        let want = run_attention_kv(&widened, shape, heads, dts, ring, window, KvShare::Apart);
        let nonzero = want.iter().filter(|v| **v != 0.0).count();
        assert!(
            want.iter().all(|v| v.is_finite()) && nonzero > want.len() / 2,
            "{shape:?} {heads:?} {dts:?}: vacuous output ({nonzero} non-zero)"
        );
        let got = run_attention_kv(&in_place, shape, heads, dts, ring, window, KvShare::Apart);
        // The switched-off run reads nothing in place; the other reads exactly the sides whose
        // dtype allows it. Without this both runs could materialize and still agree.
        let readable = |dt| usize::from(matches!(dt, F16 | F32));
        assert_eq!(sides(&widened), before.0, "{shape:?} {dts:?}: switched off");
        assert_eq!(
            sides(&in_place) - before.1,
            readable(dts.0) + readable(dts.1),
            "{shape:?} {heads:?} {dts:?}: sides read in place"
        );
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{shape:?} {heads:?} {dts:?} ring {ring:?} window {window} element {i}: \
                 {g} vs {w}"
            );
        }
    }
}

/// One cache serving as K and V, as one tensor or as two tensors on one owned buffer, gives
/// the widened path's bits. One tensor reads in place under one guard; two tensors on one
/// owned buffer are materialized, since holding both guards would deadlock.
#[test]
fn attention_over_one_kv_cache_matches_the_widened_copy_bitwise() {
    // Two guards on one owned buffer would hang the run; `within` turns that into a failure.
    super::watchdog::within(|| {
        let in_place = CpuBackend::new();
        let mut widened = CpuBackend::new();
        widened.attn_kv_in_place = false;
        let sides = |be: &CpuBackend| {
            be.kv_sides_in_place
                .load(std::sync::atomic::Ordering::Relaxed)
        };
        for (dt, share, want_sides) in [
            (DType::F16, KvShare::OneTensor, 1),
            (DType::F32, KvShare::OneTensor, 1),
            (DType::Q8_0, KvShare::OneTensor, 0),
            (DType::F16, KvShare::OneBuffer, 0),
            (DType::F32, KvShare::OneBuffer, 0),
        ] {
            let run = |be: &CpuBackend| {
                run_attention_kv(be, (1, 36), (4, 2, 64), (dt, dt), None, 0, share)
            };
            let want = run(&widened);
            let before = sides(&in_place);
            let got = run(&in_place);
            assert_eq!(sides(&widened), 0, "{dt:?}: switched off");
            assert_eq!(
                sides(&in_place) - before,
                want_sides,
                "{dt:?}: sides in place"
            );
            assert!(want.iter().any(|v| *v != 0.0), "{dt:?}: vacuous output");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{dt:?} element {i}: {g} vs {w}");
            }
        }
    });
}

/// `Op::Attention` refuses owned buffers aliased between `k_cache`/`v_cache` and
/// `comp.cache`/`sinks` with an `Err` instead of self-deadlocking on a non-reentrant mutex.
#[test]
fn attention_rejects_aliased_comp_cache_and_sinks_without_deadlocking() {
    super::watchdog::within(|| {
        use infr_core::graph::CompSegment;
        let be = CpuBackend::new();
        let alloc = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
        let (rows, kv_len, nh, nkv, hd) = (1usize, 2usize, 2usize, 1usize, 4usize);

        // Cases: (alias_with_v, alias_sinks)
        for (alias_v, alias_sinks) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = Graph::new();
            let q = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            let k_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let v_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let comp_cache = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
            let sinks_t = g.weight(TensorDesc::new(vec![nh], DType::F32));
            let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            g.push(Op::Attention {
                q,
                k_cache,
                v_cache,
                dst,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0,
                mask: AttnMask::Causal,
                pos: 0,
                sinks: alias_sinks.then_some(sinks_t),
                key_bias: None,
                comp: (!alias_sinks).then_some(CompSegment {
                    cache: comp_cache,
                    len: 1,
                    ratio: 2,
                    bias: None,
                }),
            });
            let qb = alloc(rows * nh * hd);
            let kb = alloc(kv_len * nkv * hd);
            let vb = alloc(kv_len * nkv * hd);
            let yb = alloc(rows * nh * hd);
            let mut bind = Bindings::new();
            bind.bind(q, qb.as_ref());
            bind.bind(k_cache, kb.as_ref());
            bind.bind(v_cache, vb.as_ref());
            let aliased = if alias_v { vb.as_ref() } else { kb.as_ref() };
            if alias_sinks {
                bind.bind(sinks_t, aliased);
            } else {
                bind.bind(comp_cache, aliased);
            }
            bind.bind(dst, yb.as_ref());
            let plan = be.compile(&g).unwrap();
            let err = be
                .execute(plan.as_ref(), &bind)
                .expect_err("aliased attention buffer must return Err instead of deadlocking");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("Op::Attention") && msg.contains("same owned buffer"),
                "alias_v={alias_v} alias_sinks={alias_sinks}: {msg}"
            );
        }
    });
}

#[test]
fn msa_attention_attends_only_selected_causal_blocks_per_kv_head() {
    let be = CpuBackend::new();
    let mut g = Graph::new();
    // 1 query row at pos=5, kv_len=6, n_head=2, n_kv=2, hd=2, block_size=2 (n_blk=3), top_k=1.
    let q = g.input(TensorDesc::new(vec![1, 4], DType::F32));
    let k = g.input(TensorDesc::new(vec![6, 4], DType::F32));
    let v = g.input(TensorDesc::new(vec![6, 4], DType::F32));
    let bidx = g.input(TensorDesc::new(vec![1, 2], DType::F32));
    let dst = g.output(TensorDesc::new(vec![1, 4], DType::F32));
    g.push(Op::MsaAttention {
        q,
        k_cache: k,
        v_cache: v,
        block_idx: bidx,
        dst,
        rows: 1,
        kv_len: 6,
        n_head: 2,
        n_kv: 2,
        head_dim: 2,
        scale: 1.0,
        block_size: 2,
        top_k: 1,
        pos: 5,
    });
    let plan = be.compile(&g).expect("compile");
    let qb = be.alloc(4 * 4, BufferUsage::Activations).unwrap();
    let kb = be.alloc(6 * 4 * 4, BufferUsage::Activations).unwrap();
    let vb = be.alloc(6 * 4 * 4, BufferUsage::Activations).unwrap();
    let bb = be.alloc(2 * 4, BufferUsage::Activations).unwrap();
    let ob = be.alloc(4 * 4, BufferUsage::Readback).unwrap();
    // Head 0 attends block 0 (keys 0, 1); Head 1 attends block 2 (keys 4, 5).
    be.upload(qb.as_ref(), bytemuck::cast_slice(&[1.0f32, 0.0, 1.0, 0.0]))
        .unwrap();
    let k_vals: Vec<f32> = (0..6)
        .flat_map(|j| [j as f32, 0.0, j as f32, 0.0])
        .collect();
    let v_vals: Vec<f32> = (0..6)
        .flat_map(|j| [(j * 10) as f32, 1.0, (j * 100) as f32, 2.0])
        .collect();
    be.upload(kb.as_ref(), bytemuck::cast_slice(&k_vals))
        .unwrap();
    be.upload(vb.as_ref(), bytemuck::cast_slice(&v_vals))
        .unwrap();
    be.upload(bb.as_ref(), bytemuck::cast_slice(&[0u32, 2u32]))
        .unwrap();
    let mut b = Bindings::new();
    b.bind(q, qb.as_ref())
        .bind(k, kb.as_ref())
        .bind(v, vb.as_ref())
        .bind(bidx, bb.as_ref())
        .bind(dst, ob.as_ref());
    be.execute(plan.as_ref(), &b).expect("execute");
    let mut raw = vec![0u8; 4 * 4];
    be.download(ob.as_ref(), &mut raw).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&raw);
    let e = |x: f32| x.exp();
    let w0 = e(1.0) / (e(0.0) + e(1.0));
    let w1 = e(5.0) / (e(4.0) + e(5.0));
    assert!((got[0] - w0 * 10.0).abs() < 1e-6, "got[0]={}", got[0]);
    assert!((got[1] - 1.0).abs() < 1e-6, "got[1]={}", got[1]);
    assert!(
        (got[2] - ((1.0 - w1) * 400.0 + w1 * 500.0)).abs() < 1e-4,
        "got[2]={}",
        got[2]
    );
    assert!((got[3] - 2.0).abs() < 1e-6, "got[3]={}", got[3]);
}

#[test]
fn bidirectional_swa_attends_symmetric_window() {
    let be = CpuBackend::new();
    let (rows, kv_len, nh, nkv, hd, pos) = (5usize, 7usize, 4usize, 2usize, 4usize, 1usize);
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 19) % 37) as f32 * 0.05 - 0.8)
        .collect();
    let ks: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i * 23 + 3) % 41) as f32 * 0.05 - 0.9)
        .collect();
    let vs: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i * 29 + 7) % 43) as f32 * 0.06 - 1.1)
        .collect();
    let scale = 1.0 / (hd as f32).sqrt();

    for window in [3usize, 4usize] {
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let ki = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
        let vi = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::BidirectionalSwa(window),
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let plan = be.compile(&g).expect("compile");
        let up = |xs: &[f32]| {
            let b = be.alloc(xs.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(xs)).unwrap();
            b
        };
        let (qb, kb, vb) = (up(&q), up(&ks), up(&vs));
        let ob = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(qi, qb.as_ref())
            .bind(ki, kb.as_ref())
            .bind(vi, vb.as_ref())
            .bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut got = vec![0f32; rows * nh * hd];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();

        let half = window / 2;
        let group = nh / nkv;
        for ti in 0..rows {
            let abs = pos + ti;
            let lo = abs.saturating_sub(half);
            let hi = (abs + half + 1).min(kv_len);
            for h in 0..nh {
                let kvh = h / group;
                let qrow = &q[(ti * nh + h) * hd..][..hd];
                let mut scores = Vec::with_capacity(hi - lo);
                let mut mx = f64::NEG_INFINITY;
                for j in lo..hi {
                    let krow = &ks[(j * nkv + kvh) * hd..][..hd];
                    let dot: f64 = qrow
                        .iter()
                        .zip(krow)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let s = dot * f64::from(scale);
                    mx = mx.max(s);
                    scores.push(s);
                }
                let exps: Vec<f64> = scores.into_iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut ref_v = 0.0f64;
                    for (jj, &e) in exps.iter().enumerate() {
                        let j = lo + jj;
                        ref_v += (e / sum) * f64::from(vs[(j * nkv + kvh) * hd + d]);
                    }
                    let g_v = got[(ti * nh + h) * hd + d];
                    assert!(
                        (f64::from(g_v) - ref_v).abs() < 1e-6,
                        "w={window} ti={ti} h={h} d={d}: got={g_v} ref={ref_v}"
                    );
                }
            }
        }
    }
}

/// Grouped GQA/MQA attention (`Attend::attend_group`) matches single-head `Attend::attend`
/// bit-for-bit across panel sizes (`1`, `2`, `3`, `4`, `5`, `6`, `8`, `17`, `20` >
/// `MAX_GROUP_SC_HEADS`, including a 1-head trailing chunk), F16 and F32 caches, odd key counts,
/// sub-8 head-dim tails, sliding-window rings, compressed segments with and without bias, per-head
/// sinks, `key_bias`, and ALiBi slopes.
#[test]
fn grouped_attention_matches_single_head_attend_bitwise() {
    let dots = Dots::resolve::<false>();
    // (nh, nkv, hd, rows, kv_len, cap_rows, pos, mask, use_f16, use_comp, use_sinks, use_kbias)
    let cases = [
        (
            3,
            1,
            36,
            2,
            7,
            7,
            5,
            AttnMask::Causal,
            true,
            false,
            false,
            false,
        ),
        (
            5,
            1,
            40,
            2,
            9,
            9,
            7,
            AttnMask::Causal,
            false,
            false,
            true,
            true,
        ),
        (
            6,
            2,
            64,
            3,
            11,
            11,
            8,
            AttnMask::Causal,
            true,
            true,
            true,
            false,
        ),
        (
            8,
            2,
            36,
            2,
            39,
            12,
            37,
            AttnMask::SlidingWindow(5),
            true,
            true,
            true,
            false,
        ),
        (
            17,
            1,
            36,
            2,
            9,
            9,
            7,
            AttnMask::Causal,
            true,
            true,
            true,
            false,
        ),
        (
            20,
            1,
            36,
            2,
            11,
            11,
            9,
            AttnMask::BidirectionalAlibi {
                max_bias_bits: 8.0f32.to_bits(),
            },
            true,
            false,
            false,
            false,
        ),
    ];
    for (nh, nkv, hd, rows, kv_len, cap_rows, pos, mask, use_f16, use_comp, use_sinks, use_kbias) in
        cases
    {
        let group = nh / nkv;
        let qs: Vec<f32> = (0..rows * nh * hd)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
            .collect();
        let k_f16 = kv_bytes(DType::F16, cap_rows * nkv * hd, 3);
        let v_f16 = kv_bytes(DType::F16, cap_rows * nkv * hd, 11);
        let k_f32: Vec<f32> = (0..cap_rows * nkv * hd)
            .map(|i| ((i * 17 + 3) % 89) as f32 / 30.0 - 1.4)
            .collect();
        let v_f32: Vec<f32> = (0..cap_rows * nkv * hd)
            .map(|i| ((i * 19 + 11) % 83) as f32 / 30.0 - 1.3)
            .collect();
        let (ks, vs) = if use_f16 {
            (attn_kv::KvRows::F16(&k_f16), attn_kv::KvRows::F16(&v_f16))
        } else {
            (
                attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(&k_f32)),
                attn_kv::KvRows::F32(std::borrow::Cow::Borrowed(&v_f32)),
            )
        };
        let sinks: Vec<f32> = (0..nh).map(|h| (h as f32 - 3.0) * 0.15).collect();
        let kbias: Vec<f32> = (0..rows * kv_len)
            .map(|i| if i % 5 == 0 { -0.25 } else { 0.0 })
            .collect();
        let alibi: Vec<f32> = (0..nh).map(|h| 0.5f32.powi((h + 1) as i32)).collect();
        let comp_len = 5usize;
        let comp_bias: Vec<f32> = (0..rows * comp_len)
            .map(|i| if i % 3 == 1 { -0.1 } else { 0.05 })
            .collect();
        let comp_rows = attn_kv::CompRows {
            keys: (0..rows)
                .map(|ti| {
                    (0..comp_len as u32)
                        .filter(|&j| j != (ti as u32 % 4))
                        .collect()
                })
                .collect(),
            slot: (0..comp_len as u32).collect(),
            rows: (0..comp_len * nkv * hd)
                .map(|i| ((i * 29 + 7) % 79) as f32 / 28.0 - 1.2)
                .collect(),
        };
        let comp_keys = (
            comp_rows,
            Some(&comp_bias[..]),
            CompSegment {
                cache: TensorId(0),
                len: comp_len as u32,
                ratio: 2,
                bias: None,
            },
        );
        let attend = Attend {
            dots,
            qs: &qs,
            ks: &ks,
            vs: &vs,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            group,
            scale: 1.0 / (hd as f32).sqrt(),
            pos,
            cap_rows,
            mask,
            alibi_slopes: matches!(mask, AttnMask::BidirectionalAlibi { .. }).then_some(&alibi),
            cs: use_comp.then_some(&comp_keys),
            sk: use_sinks.then_some(&sinks),
            kbias: use_kbias.then_some(&kbias),
        };
        let mut sc_buf = Vec::new();
        for ti in 0..rows {
            for kvh in 0..nkv {
                let h0 = kvh * group;
                let mut want = vec![0f32; group * hd];
                for m in 0..group {
                    attend.attend(ti, h0 + m, &mut want[m * hd..(m + 1) * hd]);
                }
                let mut got = vec![0f32; group * hd];
                attend.attend_group(ti, kvh, h0, group, &mut got, &mut sc_buf);
                assert!(want.iter().any(|&v| v != 0.0), "vacuous test output");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "nh={nh} nkv={nkv} hd={hd} f16={use_f16} comp={use_comp} ti={ti} kvh={kvh} elem={i}: {g} vs {w}"
                    );
                }
            }
        }
    }
}

/// Multi-threaded `Op::Attention` writes disjoint `&mut` output slices from `SendPtr` across
/// workers for single-head `attend` (`group == 1`), grouped `attend_group` (`g_splits == 1`), and
/// a split KV group (`g_splits > 1` on one row), matching single-threaded execution bitwise.
#[test]
fn attention_workers_write_disjoint_single_head_and_grouped_slices() {
    let run_case = |threads: usize,
                    nh: usize,
                    nkv: usize,
                    hd: usize,
                    rows: usize,
                    pos: usize,
                    qblk: usize,
                    kv_dt: DType| {
        let mut be = CpuBackend::new_with(Arc::new(Config::default()));
        be.attn_query_block = qblk;
        let kv_len = pos + rows;
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) / 40.0)
            .collect();
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let ki = g.input(TensorDesc::new(vec![kv_len * nkv * hd], kv_dt));
        let vi = g.input(TensorDesc::new(vec![kv_len * nkv * hd], kv_dt));
        let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let up = |bytes: &[u8]| {
            let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let n_kv_elems = kv_len * nkv * hd;
        let (qb, kb, vb) = (
            up(&f32_bytes(&q)),
            up(&kv_bytes(kv_dt, n_kv_elems, 3)),
            up(&kv_bytes(kv_dt, n_kv_elems, 11)),
        );
        let ob = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let mut bind = Bindings::new();
        bind.bind(qi, qb.as_ref());
        bind.bind(ki, kb.as_ref());
        bind.bind(vi, vb.as_ref());
        bind.bind(dst, ob.as_ref());
        let plan = be.compile(&g).unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| be.execute(plan.as_ref(), &bind).unwrap());
        assert_eq!(be.pool_threads(), Some(threads));
        let mut out = vec![0f32; rows * nh * hd];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    for (nh, nkv, hd, rows, pos, qblk, kv_dt) in [
        // `group == 1`: takes `Attend::attend` inside `attend_group`.
        (2usize, 2usize, 4usize, 2usize, 1usize, 1usize, DType::F16),
        // `group == 3`, `n_blocks * nkv == 4`: takes `attend_group_chunk` with `2 + 1` panel.
        (6, 2, 4, 2, 1, 1, DType::F16),
        // `n_blocks * nkv == 1`, `threads == 2`: splits one KV group across 2 tasks on row 0.
        (6, 1, 4, 1, 2, ATTN_QUERY_BLOCK, DType::F16),
    ] {
        let want = run_case(1, nh, nkv, hd, rows, pos, qblk, kv_dt);
        assert!(want.iter().all(|v| v.is_finite()), "non-finite output");
        assert!(want.iter().any(|&v| v != 0.0), "vacuous test output");
        let got = run_case(2, nh, nkv, hd, rows, pos, qblk, kv_dt);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "nh={nh} nkv={nkv} hd={hd} rows={rows} {kv_dt:?} elem={i}: {g} vs {w}"
            );
        }
    }
}

#[test]
fn attention_reads_misaligned_f32_kv_cache_in_place() {
    let be = CpuBackend::new();
    let (rows, kv_len, nh, nkv, hd, pos) = (2usize, 4usize, 4usize, 2usize, 8usize, 2usize);
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| ((i * 17 + 3) % 41) as f32 * 0.05 - 0.9)
        .collect();
    let k: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i * 23 + 5) % 47) as f32 * 0.05 - 1.0)
        .collect();
    let v: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i * 29 + 11) % 53) as f32 * 0.04 - 0.8)
        .collect();

    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let ki = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
    let vi = g.input(TensorDesc::new(vec![kv_len, nkv * hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let plan = be.compile(&g).expect("compile");

    let qb = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(qb.as_ref(), bytemuck::cast_slice(&q)).unwrap();
    let kb_aligned = be.alloc(k.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(kb_aligned.as_ref(), bytemuck::cast_slice(&k))
        .unwrap();
    let vb_aligned = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(vb_aligned.as_ref(), bytemuck::cast_slice(&v))
        .unwrap();
    let ob = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();

    let mut b_aligned = Bindings::new();
    b_aligned
        .bind(qi, qb.as_ref())
        .bind(ki, kb_aligned.as_ref())
        .bind(vi, vb_aligned.as_ref())
        .bind(dst, ob.as_ref());
    be.execute(plan.as_ref(), &b_aligned).expect("aligned");
    let mut want = vec![0f32; rows * nh * hd];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut want))
        .unwrap();

    let kb_misaligned = CpuBuffer::unaligned_buf(bytemuck::cast_slice(&k));
    let vb_misaligned = CpuBuffer::unaligned_buf(bytemuck::cast_slice(&v));
    assert!(!(kb_misaligned.read().as_ptr() as usize).is_multiple_of(4));
    assert!(!(vb_misaligned.read().as_ptr() as usize).is_multiple_of(4));

    be.kv_sides_in_place
        .store(0, std::sync::atomic::Ordering::Relaxed);
    let mut b_misaligned = Bindings::new();
    b_misaligned
        .bind(qi, qb.as_ref())
        .bind(ki, &kb_misaligned)
        .bind(vi, &vb_misaligned)
        .bind(dst, ob.as_ref());
    be.execute(plan.as_ref(), &b_misaligned)
        .expect("misaligned");
    assert_eq!(
        be.kv_sides_in_place
            .load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    let mut got = vec![0f32; rows * nh * hd];
    be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
