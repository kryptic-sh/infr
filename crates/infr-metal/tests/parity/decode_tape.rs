//! The `attnvec_dyn_*` kernels, which run only on a decode tape, in the step that records it and in
//! every replay: recorded at one position, replayed at another, each against the CPU reference.

use super::*;
use infr_core::budget::kv_fmt_bytes;

const HEADS: usize = 8;
const KV_HEADS: usize = 2;
/// The position the tape is recorded at, and the ones it is replayed at.
const RECORDED: usize = 5;
const LIVE: usize = 150;
const LIVE_IN_THE_SECOND_PASS: usize = 1500;
/// The rows a threadgroup reads before each of its 32 simdgroups takes a second 32 of them.
const PASS_ROWS: usize = 1024;

/// The rows of the cache that a step at `live` reads, and some it must not.
fn cache_rows(live: usize) -> usize {
    live + 50
}

/// The cache bytes `values` (`[rows, KV_HEADS, hd]`) become when the CPU reference writes them.
fn written_cache(dtype: DType, values: &[f32], hd: usize) -> Vec<u8> {
    let cache_rows = values.len() / (KV_HEADS * hd);
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![cache_rows, KV_HEADS, hd], DType::F32));
    let cache = g.input(TensorDesc::new(vec![cache_rows, KV_HEADS, hd], dtype));
    g.push(Op::WriteKv {
        src,
        cache,
        rows: cache_rows as u32,
        row_stride: (KV_HEADS * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let bytes = kv_fmt_bytes(dtype, values.len());
    let bound = vec![(src, f32_bytes(values)), (cache, vec![0u8; bytes])];
    run_readback(&CpuBackend::new(), &g, &bound, cache, bytes)
}

/// The bound tensors of [`decode_graph`].
struct Decode {
    rope_x: TensorId,
    rope_weight: TensorId,
    positions: TensorId,
    q: TensorId,
    k_cache: TensorId,
    v_cache: TensorId,
    dst: TensorId,
}

/// One decode step at `pos`: attention over the first `pos + 1` of `cache_rows` rows, and the
/// `QkNormRope` a tape needs to find the positions buffer.
fn decode_graph(dtype: DType, hd: usize, cache_rows: usize, pos: usize) -> (Graph, Decode) {
    let mut g = Graph::new();
    let rope_x = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let rope_weight = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let roped = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::QkNormRope {
        x: rope_x,
        weight: rope_weight,
        positions,
        dst: roped,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let q = g.input(TensorDesc::new(vec![1, HEADS, hd], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![cache_rows, KV_HEADS, hd], dtype));
    let v_cache = g.input(TensorDesc::new(vec![cache_rows, KV_HEADS, hd], dtype));
    let dst = g.output(TensorDesc::new(vec![1, HEADS, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: 1,
        kv_len: pos as u32 + 1,
        n_head: HEADS as u32,
        n_kv: KV_HEADS as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let ids = Decode {
        rope_x,
        rope_weight,
        positions,
        q,
        k_cache,
        v_cache,
        dst,
    };
    (g, ids)
}

/// What a decode step attends with: the queries `[HEADS, hd]`, and the K and V rows
/// `[cache_rows, KV_HEADS, hd]`.
struct Rows {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Random queries, keys and values: every row up to the live one carries weight, and every head has
/// a query, keys and values of its own. A kernel that skips rows, or reads another head's, is off.
/// The queries are three times the keys' size, so that the scores differ enough to tell heads
/// apart.
fn random_rows(hd: usize, live: usize, seed: u64) -> Rows {
    let len = cache_rows(live) * KV_HEADS * hd;
    let q = rand_f32(HEADS * hd, seed).iter().map(|x| 3.0 * x).collect();
    Rows {
        q,
        k: rand_f32(len, seed + 1),
        v: rand_f32(len, seed + 2),
    }
}

/// [`random_rows`] with the weight on the edge of what a step at `live` may read.
///
/// The key at the live row is a multiple of every head's query, so it takes almost all of the
/// softmax weight, and the row after it holds the same key with the opposite value. A kernel that
/// stops one row early, reads one row too many or keeps the recorded position is then off by about
/// the value's size, where over random rows one key more or less moves little.
/// A key count one too long with the right position changes nothing: the kernels mask by position
/// and use the count only to keep their reads inside the cache.
///
/// Past the first pass a simdgroup rescales what it has summed whenever a larger score arrives. So
/// a `live` there also gets a key one pass earlier, which the same simdgroup reads first: it scores
/// one less than the live key and keeps about a quarter of the weight, with a value of its own.
fn rows_at_the_edge(hd: usize, live: usize, seed: u64) -> Rows {
    let Rows { mut k, mut v, .. } = random_rows(hd, live, seed);
    let direction = rand_f32(hd, seed + 3);
    let signs = rand_f32(hd, seed + 4);
    let mut put = |row: usize, key: f32, value: f32, signs: &[f32]| {
        for i in 0..KV_HEADS * hd {
            k[row * KV_HEADS * hd + i] = key * direction[i % hd];
            v[row * KV_HEADS * hd + i] = value * signs[i % hd].signum();
        }
    };
    put(live, 4.0, 4.0, &signs);
    put(live + 1, 4.0, -4.0, &signs);
    if let Some(earlier) = live.checked_sub(PASS_ROWS) {
        // The score of a key that equals the query.
        let score = direction.iter().map(|x| x * x).sum::<f32>() / (hd as f32).sqrt();
        put(earlier, 4.0 - 1.0 / score, 4.0, &rand_f32(hd, seed + 5));
    }
    let q = direction.iter().copied().cycle().take(HEADS * hd).collect();
    Rows { q, k, v }
}

/// Record a tape at [`RECORDED`], replay it at `live` and compare both steps with the CPU, over
/// [`random_rows`] and over [`rows_at_the_edge`].
fn a_replayed_step_matches_the_cpu(
    test: &str,
    kernel: &'static str,
    dtype: DType,
    hd: usize,
    live: usize,
) {
    let be = MetalBackend::new().expect("metal backend");
    // 32 simdgroups of 32 threads: what the executor asks for at head widths 64 and 128.
    if let Err(why) = be.kernel_fits(kernel, 1024) {
        infr_testkit::not_exercised(test, &why);
        return;
    }
    let seed = 700 + hd as u64;
    for (what, rows) in [
        ("random rows", random_rows(hd, live, seed)),
        ("rows at the edge", rows_at_the_edge(hd, live, seed)),
    ] {
        replay_over(&be, kernel, dtype, hd, live, what, &rows);
    }
}

/// One tape of [`a_replayed_step_matches_the_cpu`], over `rows`.
fn replay_over(
    be: &MetalBackend,
    kernel: &'static str,
    dtype: DType,
    hd: usize,
    live: usize,
    what: &str,
    rows: &Rows,
) {
    let cache_rows = cache_rows(live);
    let inputs = [
        f32_bytes(&rand_f32(hd, 699)),
        f32_bytes(&vec![1.0; hd]),
        f32_bytes(&rows.q),
        written_cache(dtype, &rows.k, hd),
        written_cache(dtype, &rows.v, hd),
    ];
    let bound = |t: &Decode, pos: usize| {
        vec![
            (t.positions, i32_bytes(&[pos as i32])),
            (t.rope_x, inputs[0].clone()),
            (t.rope_weight, inputs[1].clone()),
            (t.q, inputs[2].clone()),
            (t.k_cache, inputs[3].clone()),
            (t.v_cache, inputs[4].clone()),
        ]
    };
    let on_the_cpu = |pos: usize| {
        let (g, t) = decode_graph(dtype, hd, cache_rows, pos);
        run(&CpuBackend::new(), &g, &bound(&t, pos), t.dst, HEADS * hd)
    };

    let (g, t) = decode_graph(dtype, hd, cache_rows, RECORDED);
    let mut buffers: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in bound(&t, RECORDED) {
        let buffer = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(buffer.as_ref(), &bytes).unwrap();
        buffers.push((id, buffer));
    }
    let out = be.alloc(HEADS * hd * 4, BufferUsage::Activations).unwrap();
    let mut binds = Bindings::new();
    for (id, buffer) in &buffers {
        binds.bind(*id, buffer.as_ref());
    }
    binds.bind(t.dst, out.as_ref());
    let plan = be.compile(&g).unwrap();
    let step = || {
        be.observe_dispatches(true);
        be.execute(plan.as_ref(), &binds).unwrap();
        be.sync().unwrap();
        let mut bytes = vec![0u8; HEADS * hd * 4];
        be.download(out.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };

    let recorded = step();
    be.assert_kernel_dispatched(kernel);
    assert_close(
        &on_the_cpu(RECORDED),
        &recorded,
        1e-4,
        &format!("recorded step, {what}"),
    );

    let positions = buffers.iter().find(|(id, _)| *id == t.positions);
    let (_, positions) = positions.expect("the positions are bound");
    be.upload(positions.as_ref(), &i32_bytes(&[live as i32]))
        .unwrap();
    let replayed = step();
    be.assert_kernel_replayed(kernel);
    be.observe_dispatches(false);
    assert_close(
        &on_the_cpu(live),
        &replayed,
        1e-4,
        &format!("replayed step, {what}"),
    );
}

macro_rules! replayed_kernels {
    ($($test:ident: $kernel:literal, $dtype:expr, $hd:literal, $live:expr;)*) => {$(
        #[test]
        #[ignore = "requires a Metal GPU"]
        fn $test() {
            a_replayed_step_matches_the_cpu(stringify!($test), $kernel, $dtype, $hd, $live);
        }
    )*};
}

replayed_kernels! {
    attnvec_dyn_f16kv_hd64_replays_at_the_live_position: "attnvec_dyn_f16kv_hd64", DType::F16, 64, LIVE;
    attnvec_dyn_f16kv_hd128_replays_at_the_live_position: "attnvec_dyn_f16kv_hd128", DType::F16, 128, LIVE;
    attnvec_dyn_q8kv_hd64_replays_at_the_live_position: "attnvec_dyn_q8kv_hd64", DType::Q8_0, 64, LIVE;
    attnvec_dyn_q8kv_hd128_replays_at_the_live_position: "attnvec_dyn_q8kv_hd128", DType::Q8_0, 128, LIVE;
    attnvec_dyn_q4_0kv_hd64_replays_at_the_live_position: "attnvec_dyn_q4_0kv_hd64", DType::Q4_0, 64, LIVE;
    attnvec_dyn_q4_0kv_hd128_replays_at_the_live_position: "attnvec_dyn_q4_0kv_hd128", DType::Q4_0, 128, LIVE;
    attnvec_dyn_iq4nlkv_hd64_replays_at_the_live_position: "attnvec_dyn_iq4nlkv_hd64", DType::Iq4Nl, 64, LIVE;
    attnvec_dyn_iq4nlkv_hd128_replays_at_the_live_position: "attnvec_dyn_iq4nlkv_hd128", DType::Iq4Nl, 128, LIVE;
    attnvec_dyn_f16kv_hd128_replays_in_the_second_pass: "attnvec_dyn_f16kv_hd128", DType::F16, 128, LIVE_IN_THE_SECOND_PASS;
    attnvec_dyn_q8kv_hd64_replays_in_the_second_pass: "attnvec_dyn_q8kv_hd64", DType::Q8_0, 64, LIVE_IN_THE_SECOND_PASS;
}

fn run_attnvec_dyn_split_hd256_replay(
    test: &str,
    cap_rows: usize,
    mask: AttnMask,
    replay_positions: &[usize],
    seed: u64,
) {
    let be = MetalBackend::new().expect("metal backend");
    let split_kern = "attnvec_dyn_split_f16kv_hd256";
    let reduce_kern = "attnvec_split_reduce_f32";
    if let Err(why) = be.kernel_fits(split_kern, 256) {
        infr_testkit::not_exercised(test, &why);
        return;
    }
    if let Err(why) = be.kernel_fits(reduce_kern, 32) {
        infr_testkit::not_exercised(test, &why);
        return;
    }
    let hd = 256usize;
    let nh = 4usize;
    let nkv = 1usize;
    let len = cap_rows * nkv * hd;
    let rope_x = rand_f32(hd, seed);
    let rope_w = vec![1.0f32; hd];
    let q: Vec<f32> = rand_f32(nh * hd, seed + 1)
        .iter()
        .map(|x| 3.0 * x)
        .collect();
    let k = rand_f32(len, seed + 2);
    let v = rand_f32(len, seed + 3);
    let k_bytes = f16_bytes(&k);
    let v_bytes = f16_bytes(&v);

    let build = |pos: usize| {
        let mut g = Graph::new();
        let rx = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
        let rw = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let roped = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
        g.push(Op::QkNormRope {
            x: rx,
            weight: rw,
            positions,
            dst: roped,
            rows: 1,
            n_head: 1,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        let qt = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qt,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: pos as u32 + 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        (g, rx, rw, positions, qt, kc, vc, dst)
    };

    let (g, rx, rw, positions, qt, kc, vc, dst) = build(0);
    let mb_rx = be.alloc(hd * 4, BufferUsage::Activations).unwrap();
    let mb_rw = be.alloc(hd * 4, BufferUsage::Activations).unwrap();
    let mb_p = be.alloc(4, BufferUsage::Activations).unwrap();
    let mb_q = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let mb_k = be.alloc(k_bytes.len(), BufferUsage::Activations).unwrap();
    let mb_v = be.alloc(v_bytes.len(), BufferUsage::Activations).unwrap();
    let mb_out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be.upload(mb_rx.as_ref(), &f32_bytes(&rope_x)).unwrap();
    be.upload(mb_rw.as_ref(), &f32_bytes(&rope_w)).unwrap();
    be.upload(mb_q.as_ref(), &f32_bytes(&q)).unwrap();
    be.upload(mb_k.as_ref(), &k_bytes).unwrap();
    be.upload(mb_v.as_ref(), &v_bytes).unwrap();
    let mut binds = Bindings::new();
    binds.bind(rx, mb_rx.as_ref());
    binds.bind(rw, mb_rw.as_ref());
    binds.bind(positions, mb_p.as_ref());
    binds.bind(qt, mb_q.as_ref());
    binds.bind(kc, mb_k.as_ref());
    binds.bind(vc, mb_v.as_ref());
    binds.bind(dst, mb_out.as_ref());

    let plan = be.compile(&g).unwrap();
    let cpu = CpuBackend::new();
    let tol = 1e-5f32;
    let mut worst = 0.0f32;
    let mut first_fail: Option<String> = None;
    be.observe_dispatches(true);
    for (idx, &pos) in replay_positions.iter().enumerate() {
        be.upload(mb_p.as_ref(), &i32_bytes(&[pos as i32])).unwrap();
        be.execute(plan.as_ref(), &binds).unwrap();
        be.sync().unwrap();
        if idx == 0 {
            be.assert_kernel_dispatched(split_kern);
            be.assert_kernel_dispatched(reduce_kern);
        } else {
            be.assert_kernel_replayed(split_kern);
            be.assert_kernel_replayed(reduce_kern);
        }
        let mut bytes = vec![0u8; nh * hd * 4];
        be.download(mb_out.as_ref(), &mut bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&bytes).to_vec();
        let (cg, crx, crw, cp, cqt, ckc, cvc, cdst) = build(pos);
        let cbound = vec![
            (crx, f32_bytes(&rope_x)),
            (crw, f32_bytes(&rope_w)),
            (cp, i32_bytes(&[pos as i32])),
            (cqt, f32_bytes(&q)),
            (ckc, k_bytes.clone()),
            (cvc, v_bytes.clone()),
        ];
        let want = run(&cpu, &cg, &cbound, cdst, nh * hd);
        let mut case_worst = 0.0f32;
        let mut nonfinite: Option<(usize, f32)> = None;
        let mut worst_elem = (0usize, 0.0f32, 0.0f32);
        for (i, (&w, &m)) in want.iter().zip(&got).enumerate() {
            if !m.is_finite() {
                if nonfinite.is_none() {
                    nonfinite = Some((i, m));
                }
                continue;
            }
            let err = (w - m).abs() / w.abs().max(1.0);
            if err > case_worst {
                case_worst = err;
                worst_elem = (i, w, m);
            }
        }
        worst = worst.max(case_worst);
        if let Some((i, m)) = nonfinite {
            if first_fail.is_none() {
                first_fail = Some(format!(
                    "{test} idx={idx} pos={pos} elem {i} is non-finite ({m})"
                ));
            }
        } else if case_worst > tol && first_fail.is_none() {
            let (i, w, m) = worst_elem;
            first_fail = Some(format!(
                "{test} idx={idx} pos={pos} worst elem {i}: cpu={w} metal={m} rel_err={case_worst:.6e} > {tol:.1e}"
            ));
        }
    }
    be.observe_dispatches(false);
    eprintln!("{test} max_err={worst:.6e}");
    if let Some(msg) = first_fail {
        panic!("{msg}");
    }
}

/// Record the split-KV `hd = 256` decode tape at `pos = 0` (where 7 of the 8 splits are empty) and
/// replay it across block boundaries (`pos = 0, 31, 32, 300`), verifying both the split and reduce
/// kernels dispatch on record, replay on later steps, and match the CPU reference within `1e-5`.
#[test]
#[ignore = "requires a Metal GPU"]
fn attnvec_dyn_split_f16kv_hd256_replays_at_the_live_position() {
    run_attnvec_dyn_split_hd256_replay(
        "attnvec_dyn_split_f16kv_hd256_replays_at_the_live_position",
        320,
        AttnMask::Causal,
        &[0, 0, 31, 32, 300],
        1101,
    );
}

/// Record the split-KV `hd = 256` decode tape on a wrapped sliding-window ring (`window = 2048`,
/// `cap_rows = 2048`) at `pos = 0` and replay across the wrap boundary (`pos = 2047, 2048, 2500`),
/// pinning the dynamic `kvl = abs + 1` and `attn_kv_row` path against the CPU reference.
#[test]
#[ignore = "requires a Metal GPU"]
fn attnvec_dyn_split_f16kv_hd256_replays_on_wrapped_ring() {
    run_attnvec_dyn_split_hd256_replay(
        "attnvec_dyn_split_f16kv_hd256_replays_on_wrapped_ring",
        2048,
        AttnMask::SlidingWindow(2048),
        &[0, 2047, 2048, 2500],
        1120,
    );
}
