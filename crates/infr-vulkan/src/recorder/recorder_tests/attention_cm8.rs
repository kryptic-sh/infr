//! The flash prefill on 8x8x16 cooperative matrices (`attn_flash_cm8`).

use super::*;

/// One op: `(query rows, keys, heads, kv heads, window or 0, ring rows, pushed scale or 0)`, the
/// rows at the end of the context. Each runs at head dims 128 and 256.
type Cm8Shape = (usize, usize, usize, usize, usize, Option<usize>, f32);

/// Rows and keys that divide no tile or block, a window whose edge falls inside a block, wrapped
/// rings, one of an odd row count (its wrap falls between the two keys a lane of the V load takes),
/// fewer rows than a tile, and a pushed scale (gemma-4 pushes 1.0).
const SHAPES: &[Cm8Shape] = &[
    (100, 160, 8, 2, 0, None, 0.0),
    (65, 611, 4, 1, 0, None, 0.0),
    (130, 700, 8, 2, 50, None, 0.0),
    (130, 700, 8, 2, 50, None, 1.0),
    (100, 260, 8, 2, 64, Some(192), 0.0),
    (70, 1536, 4, 1, 1024, Some(1280), 0.0),
    (37, 530, 4, 1, 60, Some(101), 0.0),
    (7, 333, 4, 1, 0, None, 0.0),
];

/// The largest |V| [`inputs`] draws.
const MAX_V: f32 = 0.7;

/// The most an output may be off, over the largest |V|: P's f16 rounding moves it by at most
/// 2^-11 = 4.9e-4, and the f32 scores and sums by about as little again at these sizes.
const BOUND: f64 = 1e-3;

/// A backend with `attn_flash.cm8` on and `gqa_heads` heads a workgroup; `None` without a GPU or
/// on one without the 8x8x16 tile. A device that has the tile must pass the layout probe.
fn cm8_backend(test: &str, gqa_heads: usize, extra: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("attn_flash.cm8", "true");
    tune.pin("attn_nc_fa.gqa_heads", &gqa_heads.to_string());
    for &(k, v) in extra {
        tune.pin(k, v);
    }
    let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be.caps().f16_coopmat_8x8() {
        infr_testkit::not_exercised(test, "no usable 8x8x16 f16 cooperative matrix");
        return None;
    }
    assert!(
        be.attn_cm8_ready(),
        "the device has the 8x8x16 tile and its layout probe refused it"
    );
    Some(be)
}

/// `n` reproducible values in `(-1, 1)`.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut r = rngr::XorShift64::new(seed | 1);
    (0..n).map(|_| r.next_f32() * 2.0 - 1.0).collect()
}

/// Position-ordered f16 Q, K and V. K grows along the keys, so a row's running max keeps moving
/// and a wrong rescale shows.
fn inputs(&(rows, kv, nh, nkv, ..): &Cm8Shape, hd: usize) -> [Vec<f32>; 3] {
    let row = nkv * hd;
    let grow = |i: usize| 0.4 + 0.8 * (i / row) as f32 / kv as f32;
    let k = noise(kv * row, 11);
    [
        r16(&noise(rows * nh * hd, 7)
            .iter()
            .map(|x| x * 0.9)
            .collect::<Vec<_>>()),
        r16(&k
            .iter()
            .enumerate()
            .map(|(i, x)| x * grow(i))
            .collect::<Vec<_>>()),
        r16(&noise(kv * row, 23)
            .iter()
            .map(|x| x * MAX_V)
            .collect::<Vec<_>>()),
    ]
}

/// The attention in f64.
fn reference(s: &Cm8Shape, hd: usize, [q, k, v]: [&[f32]; 3]) -> Vec<f64> {
    let &(rows, kv, nh, nkv, window, _, scale) = s;
    let scale = if scale > 0.0 {
        f64::from(scale)
    } else {
        1.0 / (hd as f64).sqrt()
    };
    let mut out = vec![0f64; rows * nh * hd];
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per_thread = rows.div_ceil(cores);
    std::thread::scope(|t| {
        for (n, out) in out.chunks_mut(per_thread * nh * hd).enumerate() {
            t.spawn(move || {
                for (r, out) in out.chunks_mut(nh * hd).enumerate() {
                    let r = n * per_thread + r;
                    let last = kv - rows + r;
                    let lo = if window > 0 {
                        (last + 1).saturating_sub(window)
                    } else {
                        0
                    };
                    for (h, out) in out.chunks_mut(hd).enumerate() {
                        let q = &q[(r * nh + h) * hd..][..hd];
                        let at = |j: usize| (j * nkv + h / (nh / nkv)) * hd;
                        let dot = |j: usize| -> f64 {
                            let k = &k[at(j)..][..hd];
                            q.iter()
                                .zip(k)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum()
                        };
                        let scores: Vec<f64> = (lo..=last).map(|j| dot(j) * scale).collect();
                        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let sum: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                        for (j, s) in (lo..=last).zip(&scores) {
                            let p = (s - max).exp() / sum;
                            for (o, &v) in out.iter_mut().zip(&v[at(j)..][..hd]) {
                                *o += p * f64::from(v);
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// `src` (position-ordered) in the layout of a cache of `rcap` rows: position `j` at row
/// `j % rcap`, later ones over earlier ones. A row no position reached holds `unwritten`.
fn cache(src: &[f32], row: usize, rcap: usize, unwritten: f32) -> Vec<f32> {
    let mut out = vec![unwritten; rcap * row];
    for (j, src) in src.chunks(row).enumerate() {
        out[(j % rcap) * row..][..row].copy_from_slice(src);
    }
    out
}

/// [`run_kernel`] with `attn_flash_cm8`.
fn run(be: &VulkanBackend, s: &Cm8Shape, hd: usize, ops: [&[f32]; 3]) -> Vec<f32> {
    run_kernel(be, s, hd, ops, s.1 - s.0, true)
}

/// Dispatches `attn_flash_cm8`, or `attn_nc_fa` where `cm8` is off, over position-ordered `q`, `k`
/// and `v`, the first query row at position `pos`, and checks that nothing was written behind the
/// output. Cache rows past the last key hold NaN.
fn run_kernel(
    be: &VulkanBackend,
    s: &Cm8Shape,
    hd: usize,
    [q, k, v]: [&[f32]; 3],
    pos: usize,
    cm8: bool,
) -> Vec<f32> {
    const GUARD: usize = 64;
    let &(rows, kv, nh, nkv, window, ring, scale) = s;
    let (row, rcap) = (nkv * hd, ring.unwrap_or(kv + 64));
    let n = rows * nh * hd;
    let qb = upf16(be, q);
    let kb = upf16(be, &cache(k, row, rcap, f32::NAN));
    let vb = upf16(be, &cache(v, row, rcap, f32::NAN));
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let out = be.alloc((n + GUARD) * 4, BufferUsage::Activations).unwrap();
    be.upload(
        out.as_ref(),
        bytemuck::cast_slice(&vec![sentinel; n + GUARD]),
    )
    .unwrap();
    let rec = be.recorder().unwrap();
    if cm8 {
        rec.attention_prefill_cm8(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            out.as_ref(),
            rows,
            kv,
            nh,
            nkv,
            hd,
            pos,
            window,
            scale,
            rcap * row,
        );
    } else {
        rec.attention_prefill_nc_fa(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            out.as_ref(),
            rows,
            kv,
            nh,
            nkv,
            hd,
            pos,
            window,
            scale,
            rcap * row,
        );
    }
    rec.finish().unwrap();
    let mut got = vec![0f32; n + GUARD];
    be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert!(
        got[n..].iter().all(|x| x.to_bits() == sentinel.to_bits()),
        "{s:?} hd {hd}: wrote past the output"
    );
    got.truncate(n);
    got
}

/// The largest error of `got` over the largest |V|, infinite if any element is not finite.
fn worst_error(got: &[f32], want: &[f64], max_v: f32) -> f64 {
    let errors = got.iter().zip(want).map(|(&g, &w)| {
        if g.is_finite() {
            (f64::from(g) - w).abs()
        } else {
            f64::INFINITY
        }
    });
    errors.fold(0.0, f64::max) / f64::from(max_v)
}

/// Every build agrees with an f64 reference on every shape, gives the same bits three times over,
/// reads no cache row past the last key, and writes nothing past its
/// output.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn cm8_attention_matches_the_host_reference() {
    for gqa in [1, 2, 4] {
        let Some(be) = cm8_backend("cm8_attention_matches_the_host_reference", gqa, &[]) else {
            return;
        };
        for s in SHAPES {
            for hd in [128, 256] {
                let [q, k, v] = inputs(s, hd);
                let ops = [&q[..], &k, &v];
                let got = run(&be, s, hd, ops);
                let err = worst_error(&got, &reference(s, hd, ops), MAX_V);
                println!("cm8 {s:?} hd {hd} heads {gqa}: worst error {err:.2e} of max |V|");
                assert!(err <= BOUND, "{s:?} hd {hd} heads {gqa}: {err:.3e}");
                for _ in 0..2 {
                    let again = run(&be, s, hd, ops);
                    let same = got
                        .iter()
                        .zip(&again)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same, "{s:?} hd {hd} heads {gqa}: two runs differ");
                }
            }
        }
        let built = be.built_kernel_names();
        let heads = if gqa == 1 {
            String::new()
        } else {
            format!("_g{gqa}")
        };
        for hd in [128, 256] {
            let name = format!("attn_flash_cm8_hd{hd}{heads}");
            assert!(
                built.contains(&name.as_str()),
                "{name} never ran: {built:?}"
            );
        }
    }
}

/// One key takes the row's max and has V = 0; all others score the same amount below it, with
/// V = 1, so the output is what their small probabilities add up to. Each is subnormal in f16. At
/// -10 they are a quarter of the row, and a kernel that lets them flush to zero returns 0. At
/// -16.234 each is 1.49 of f16's smallest step: a kernel that rounds them unscaled takes 1 for it
/// and loses a third of the sum, whether or not the driver keeps subnormals.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_flat_tail_of_small_probabilities_reaches_the_output() {
    const NAME: &str = "a_flat_tail_of_small_probabilities_reaches_the_output";
    let Some(be) = cm8_backend(NAME, 1, &[]) else {
        return;
    };
    for (keys, below, tail) in [
        (8192, -10.0, 0.25..0.30),
        (65536, -16.234375, 0.0055..0.0061),
    ] {
        let s: Cm8Shape = (3, keys, 4, 1, 0, None, 1.0);
        for hd in [128, 256] {
            // Q is 1 in dim 0; K's dim 0 is the score.
            let mut q = vec![0f32; 3 * 4 * hd];
            q.iter_mut().step_by(hd).for_each(|x| *x = 1.0);
            let mut k = vec![0f32; keys * hd];
            k.iter_mut().step_by(hd).skip(1).for_each(|x| *x = below);
            let mut v = vec![1f32; keys * hd];
            v[..hd].fill(0.0);
            let ops = [&q[..], &k, &v];
            let want = reference(&s, hd, ops);
            assert!(want.iter().all(|w| tail.contains(w)), "{}", want[0]);
            let err = worst_error(&run(&be, &s, hd, ops), &want, 1.0);
            println!("cm8 flat tail at {below} hd {hd}: worst error {err:.2e}");
            assert!(err <= BOUND, "{below}, hd {hd}: {err:.3e}");
        }
    }
}

/// A key masked for every row of a tile is never read: NaN in V just below the first row's window
/// leaves the output finite and right. ([`run`] already puts NaN in every row past the last key.)
#[test]
#[ignore = "requires a Vulkan GPU"]
fn cm8_never_reads_a_key_masked_for_the_whole_tile() {
    const NAME: &str = "cm8_never_reads_a_key_masked_for_the_whole_tile";
    let Some(be) = cm8_backend(NAME, 2, &[]) else {
        return;
    };
    let s: Cm8Shape = (30, 700, 8, 2, 50, None, 0.0);
    for hd in [128, 256] {
        let [q, mut k, mut v] = inputs(&s, hd);
        let row = 2 * hd;
        // Row 0 sits at position 670, so its window starts at 621; every later row's is higher.
        let first_live = 621;
        let want = reference(&s, hd, [&q, &k, &v]);
        k[(first_live - 40) * row..first_live * row].fill(f32::NAN);
        v[(first_live - 40) * row..first_live * row].fill(f32::NAN);
        let err = worst_error(&run(&be, &s, hd, [&q, &k, &v]), &want, MAX_V);
        assert!(err <= BOUND, "hd {hd}: {err:.3e}");
    }
}

/// Keys past the last query row (`kv_len` beyond `pos + rows`) change nothing: the output is the one
/// over the keys up to that row. Their K and V are large, so one that leaked into a softmax would
/// take it over; they end inside the last query tile, one block and several blocks behind it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn cm8_ignores_the_keys_past_the_last_query_row() {
    const NAME: &str = "cm8_ignores_the_keys_past_the_last_query_row";
    let Some(be) = cm8_backend(NAME, 2, &[]) else {
        return;
    };
    let (rows, live, nh, nkv) = (70usize, 300usize, 8usize, 2usize);
    let s: Cm8Shape = (rows, live, nh, nkv, 0, None, 0.0);
    for hd in [128, 256] {
        let [q, k, v] = inputs(&s, hd);
        let want = reference(&s, hd, [&q, &k, &v]);
        let alone = run(&be, &s, hd, [&q, &k, &v]);
        for past in [1usize, 5, 64, 333] {
            let longer: Cm8Shape = (rows, live + past, nh, nkv, 0, None, 0.0);
            let grown = |x: &[f32]| [x, &vec![50.0; past * nkv * hd]].concat();
            let (k, v) = (grown(&k), grown(&v));
            let got = run_kernel(&be, &longer, hd, [&q, &k, &v], live - rows, true);
            let err = worst_error(&got, &want, MAX_V);
            assert!(err <= BOUND, "hd {hd}, {past} keys past: {err:.3e}");
            let moved = got.iter().zip(&alone).filter(|(a, b)| a != b).count();
            assert_eq!(moved, 0, "hd {hd}, {past} keys past");
        }
    }
}

/// The work bound cuts the dispatch into ranges of its grid, bit-identical to the whole.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_cut_cm8_dispatch_is_bit_identical() {
    const NAME: &str = "a_cut_cm8_dispatch_is_bit_identical";
    let Some(whole) = cm8_backend(NAME, 2, &[("submit.budget_ms", "0")]) else {
        return;
    };
    let tight = [("submit.budget_ms", "1"), ("submit.prior_gflops", "1")];
    let cut = cm8_backend(NAME, 2, &tight).expect("the same device");
    let s: Cm8Shape = (448, 2000, 16, 8, 0, None, 0.0);
    let [q, k, v] = inputs(&s, 128);
    let ops = [&q[..], &k, &v];
    let (want, got) = (run(&whole, &s, 128, ops), run(&cut, &s, 128, ops));
    assert_eq!(whole.work_splits(), 0);
    assert!(cut.segment_cuts().work > 0, "the dispatch was not cut");
    let same = want
        .iter()
        .zip(&got)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same, "the cut dispatch differs");
}

/// At the depth the kernel is for (Qwen3-0.6B's heads, 512 rows behind 16384 keys) its error stays
/// within the same bound: the output and the row sum are folded over 528 blocks there. `attn_nc_fa`
/// runs on the same inputs, so the printed lines say which of the two is closer to the reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn cm8_attention_holds_its_bound_at_depth() {
    const NAME: &str = "cm8_attention_holds_its_bound_at_depth";
    let Some(be) = cm8_backend(NAME, 2, &[]) else {
        return;
    };
    let hd = 128;
    for scale in [0.0, 1.0] {
        let s: Cm8Shape = (512, 16896, 16, 8, 0, None, scale);
        let [q, k, v] = inputs(&s, hd);
        let ops = [&q[..], &k, &v];
        let want = reference(&s, hd, ops);
        for (kernel, cm8) in [("attn_nc_fa", false), ("attn_flash_cm8", true)] {
            let got = run_kernel(&be, &s, hd, ops, s.1 - s.0, cm8);
            let worst = worst_error(&got, &want, MAX_V);
            let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
                let pairs = got.iter().zip(&want);
                pairs.map(|(&g, &w)| f(f64::from(g), w)).sum()
            };
            let rel_l2 = (sum(&|g, w| (g - w).powi(2)) / sum(&|_, w| w * w)).sqrt();
            println!(
                "depth 16896, scale {scale}, {kernel}: worst error {worst:.2e} of max |V|, \
                 relative L2 {rel_l2:.2e}"
            );
            assert!(worst <= BOUND, "{kernel}, scale {scale}: {worst:.3e}");
        }
    }
    let built = be.built_kernel_names();
    for name in ["attn_nc_fa_hd128_g2", "attn_flash_cm8_hd128_g2"] {
        assert!(built.contains(&name), "{name} never ran: {built:?}");
    }
}
