//! Parity tests for GQA-packed split-KV flash attention (`attnflash2_gqa_f16kv_*`).

use super::*;

/// GQA-packed split-KV cooperative flash attention (`attnflash2_gqa_f16kv_hd*` +
/// `attnflash2_gqa_reduce_f32`): checks MHA/GQA ratios (1, 2, 3, 4, 6, 7, 16), all three instantiated
/// head sizes (64, 128, 256), odd/even row counts, aligned and unaligned KV lengths, and both
/// unsplit (asserting reduction does not run) and split-KV dispatches.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_matches_reference() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let cases = [
        // (label, rows, kv_len, nh, nkv, hd, expect_kern, expect_reduce, seed)
        (
            "llama pp2 odd",
            2usize,
            4099usize,
            32usize,
            8usize,
            64usize,
            "attnflash2_gqa_f16kv_hd64",
            true,
            801u64,
        ),
        (
            "hd64 unsplit",
            16,
            8192,
            72,
            12,
            64,
            "attnflash2_gqa_f16kv_hd64",
            false,
            802,
        ),
        (
            "hd128 unsplit",
            16,
            8192,
            72,
            12,
            128,
            "attnflash2_gqa_f16kv_hd128",
            false,
            803,
        ),
        (
            "hd256 unsplit",
            16,
            4096,
            64,
            16,
            256,
            "attnflash2_gqa_f16kv_hd256",
            false,
            804,
        ),
        (
            "llama pp3 split",
            3,
            4101,
            32,
            8,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            805,
        ),
        (
            "llama pp4 split",
            4,
            5120,
            32,
            8,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            807,
        ),
        (
            "llama pp8 split",
            8,
            4101,
            32,
            8,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            810,
        ),
        (
            "llama pp16 split",
            16,
            8192,
            32,
            8,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            813,
        ),
        (
            "qwen pp2 split",
            2,
            4101,
            16,
            8,
            128,
            "attnflash2_gqa_f16kv_hd128",
            true,
            816,
        ),
        (
            "qwen pp4 split",
            4,
            5120,
            16,
            8,
            128,
            "attnflash2_gqa_f16kv_hd128",
            true,
            819,
        ),
        (
            "qwen pp8 split",
            8,
            4099,
            16,
            8,
            128,
            "attnflash2_gqa_f16kv_hd128",
            true,
            822,
        ),
        (
            "qwen pp16 split",
            16,
            8192,
            16,
            8,
            128,
            "attnflash2_gqa_f16kv_hd128",
            true,
            825,
        ),
        (
            "gemma pp2 split",
            2,
            8195,
            4,
            1,
            256,
            "attnflash2_gqa_f16kv_hd256",
            true,
            828,
        ),
        (
            "gemma pp4 split",
            4,
            5122,
            4,
            1,
            256,
            "attnflash2_gqa_f16kv_hd256",
            true,
            831,
        ),
        (
            "gemma pp8 split",
            8,
            4097,
            4,
            1,
            256,
            "attnflash2_gqa_f16kv_hd256",
            true,
            834,
        ),
        (
            "gemma pp16 split",
            16,
            4096,
            4,
            1,
            256,
            "attnflash2_gqa_f16kv_hd256",
            true,
            837,
        ),
        (
            "gqa3 tile straddle",
            4,
            4099,
            9,
            3,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            840,
        ),
        (
            "gqa7 tile straddle",
            4,
            4101,
            14,
            2,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            841,
        ),
        (
            "gqa16 multi tile row",
            4,
            4097,
            32,
            2,
            64,
            "attnflash2_gqa_f16kv_hd64",
            true,
            842,
        ),
        (
            "mha gqa1 hd128",
            4,
            4096,
            8,
            8,
            128,
            "attnflash2_gqa_f16kv_hd128",
            true,
            843,
        ),
    ];
    for (what, rows, kv_len, nh, nkv, hd, expect_kern, expect_reduce, seed) in cases {
        let pos = kv_len - rows;
        let cap_rows = kv_len.next_multiple_of(16);
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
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
        let bound = vec![
            (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
            (kc, f16_bytes(&rand_f32(cap_rows * nkv * hd, seed + 1))),
            (vc, f16_bytes(&rand_f32(cap_rows * nkv * hd, seed + 2))),
        ];
        let out_n = rows * nh * hd;
        let want = run(&cpu, &g, &bound, dst, out_n);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, out_n);
        be.assert_kernel_dispatched(expect_kern);
        let dispatched = be.dispatched_kernel_names();
        if expect_reduce {
            be.assert_kernel_dispatched("attnflash2_gqa_reduce_f32");
        } else {
            assert!(
                !dispatched.contains(&"attnflash2_gqa_reduce_f32"),
                "{what}: unsplit launch unexpectedly dispatched attnflash2_gqa_reduce_f32"
            );
        }
        be.observe_dispatches(false);
        // Tight enough to catch a single wrong key while leaving margin for f32 accumulation.
        assert_close(&want, &got, 5e-5, what);
    }
}

/// Live NaNs in `Q` or in a live `K` row must propagate to the affected output rows (never dropped
/// as empty simdgroups or splits) on both split-KV and unsplit `attnflash2_gqa_f16kv_hd*` paths.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_propagates_live_nans() {
    let be = MetalBackend::new().expect("metal backend");
    for (what, rows, kv_len, nh, nkv, hd, expect_kern, expect_reduce, seed) in [
        (
            "split hd64",
            4usize,
            4100usize,
            32usize,
            8usize,
            64usize,
            "attnflash2_gqa_f16kv_hd64",
            true,
            861u64,
        ),
        (
            "unsplit hd256",
            16,
            4096,
            64,
            16,
            256,
            "attnflash2_gqa_f16kv_hd256",
            false,
            864,
        ),
    ] {
        let pos = kv_len - rows;
        let cap_rows = kv_len.next_multiple_of(16);
        let gqa = nh / nkv;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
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
        let q_clean = rand_f32(rows * nh * hd, seed);
        let k_clean = rand_f32(cap_rows * nkv * hd, seed + 1);
        let v_clean = rand_f32(cap_rows * nkv * hd, seed + 2);

        // 1. NaN in Q[row=1, h=0, d=3]: only (row=1, h=0) must be NaN.
        let mut q_nan = q_clean.clone();
        q_nan[nh * hd + 3] = f32::NAN;
        be.observe_dispatches(true);
        let got_q = run(
            &be,
            &g,
            &[
                (q, f32_bytes(&q_nan)),
                (kc, f16_bytes(&k_clean)),
                (vc, f16_bytes(&v_clean)),
            ],
            dst,
            rows * nh * hd,
        );
        be.assert_kernel_dispatched(expect_kern);
        if expect_reduce {
            be.assert_kernel_dispatched("attnflash2_gqa_reduce_f32");
        } else {
            assert!(
                !be.dispatched_kernel_names()
                    .contains(&"attnflash2_gqa_reduce_f32")
            );
        }
        be.observe_dispatches(false);
        for ti in 0..rows {
            for h in 0..nh {
                let slice = &got_q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                if ti == 1 && h == 0 {
                    assert!(
                        slice.iter().all(|v| v.is_nan()),
                        "{what}: Q NaN dropped in (row=1, h=0)"
                    );
                } else {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "{what}: Q NaN leaked into (row={ti}, h={h})"
                    );
                }
            }
        }

        // 2. NaN in live K[j=10, kvh=0, d=5]: all rows/heads sharing kvh=0 must be NaN; others finite.
        let mut k_nan = k_clean.clone();
        k_nan[(10 * nkv) * hd + 5] = f32::NAN;
        be.observe_dispatches(true);
        let got_k = run(
            &be,
            &g,
            &[
                (q, f32_bytes(&q_clean)),
                (kc, f16_bytes(&k_nan)),
                (vc, f16_bytes(&v_clean)),
            ],
            dst,
            rows * nh * hd,
        );
        be.assert_kernel_dispatched(expect_kern);
        if expect_reduce {
            be.assert_kernel_dispatched("attnflash2_gqa_reduce_f32");
        } else {
            assert!(
                !be.dispatched_kernel_names()
                    .contains(&"attnflash2_gqa_reduce_f32")
            );
        }
        be.observe_dispatches(false);
        for ti in 0..rows {
            for h in 0..nh {
                let slice = &got_k[(ti * nh + h) * hd..(ti * nh + h + 1) * hd];
                if h / gqa == 0 {
                    assert!(
                        slice.iter().all(|v| v.is_nan()),
                        "{what}: live K NaN dropped in (row={ti}, h={h})"
                    );
                } else {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "{what}: live K NaN leaked into (row={ti}, h={h})"
                    );
                }
            }
        }
    }
}

/// On a causal diagonal inside a single GQA tile, a non-finite `V` at a key live only for the
/// newest row must turn only that row non-finite; earlier rows that mask the key must stay finite
/// and match the CPU reference.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_causal_diagonal_isolates_nonfinite_v() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let (rows, kv_len, nh, nkv, hd, pos) = (4usize, 4098usize, 8usize, 4usize, 128usize, 4094usize);
    let cap_rows = kv_len.next_multiple_of(16);
    let gqa = nh / nkv;
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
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
    let q_b = f32_bytes(&rand_f32(rows * nh * hd, 871));
    let k_b = f16_bytes(&rand_f32(cap_rows * nkv * hd, 872));
    let v_base = rand_f32(cap_rows * nkv * hd, 873);
    for plant in [f32::INFINITY, f32::NAN] {
        let mut v_poison = v_base.clone();
        // Poison key 4097 for kvh=0: live only for row 3 (absr=4097), masked for rows 0..=2.
        for d in 0..hd {
            v_poison[(4097 * nkv) * hd + d] = plant;
        }
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_b.clone()),
                (kc, k_b.clone()),
                (vc, f16_bytes(&v_base)),
            ],
            dst,
            rows * nh * hd,
        );
        be.observe_dispatches(true);
        let got = run(
            &be,
            &g,
            &[
                (q, q_b.clone()),
                (kc, k_b.clone()),
                (vc, f16_bytes(&v_poison)),
            ],
            dst,
            rows * nh * hd,
        );
        be.assert_kernel_dispatched("attnflash2_gqa_f16kv_hd128");
        be.observe_dispatches(false);
        for ti in 0..rows {
            for h in 0..nh {
                let off = (ti * nh + h) * hd;
                let slice = &got[off..off + hd];
                if ti == 3 && h / gqa == 0 {
                    assert!(
                        slice.iter().all(|v| !v.is_finite()),
                        "planted {plant}: expected non-finite output for live (row=3, h={h})"
                    );
                } else {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "planted {plant}: non-finite V leaked into masked (row={ti}, h={h})"
                    );
                    // Tight enough to catch a single wrong key while leaving margin for f32 math.
                    assert_close(&want[off..off + hd], slice, 5e-5, "causal diag isolated");
                }
            }
        }
    }
}

/// Exact-sized buffer that fails the 8-row `FlashKernel::Coop` read-fit gate must decline
/// `attnflash2_gqa_f16kv_hd*` (checked by kernel prefix so the test also passes on CI runners
/// where `attnvec_f16kv_hd64` is SHORT and falls back to `attnsplit_f16kv`).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_refuses_short_cache_cap() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let (rows, kv_len, nh, nkv, hd, pos) = (3usize, 4097usize, 32usize, 8usize, 64usize, 4094usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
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
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 881))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 882))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 883))),
    ];
    let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
    be.observe_dispatches(true);
    let got = run(&be, &g, &bound, dst, rows * nh * hd);
    let dispatched = be.dispatched_kernel_names();
    be.observe_dispatches(false);
    assert!(
        !dispatched.iter().any(|k| k.starts_with("attnflash2_gqa_")),
        "short cache cap unexpectedly dispatched GQA flash: {dispatched:?}"
    );
    assert_close(&want, &got, 1e-4, "gqa short cap fallback");
}

/// Live non-finite V (`+Inf`, `NaN`) in a non-final block or first KV split must not leak into
/// rows or KV heads that mask or do not share the poisoned key.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_live_nonfinite_v_does_not_leak() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();

    // Case 1: 8-row gqa=1 shape spanning blocks 128 and 129 (`rows=8, gqa=1, kv_len=4132,
    // pos=4124, V[4127]`) across all three head dimensions, with K[4128..4131] aligned with Q to
    // raise `mnew` on block 129.
    for (hd, kernel, seed) in [
        (64usize, "attnflash2_gqa_f16kv_hd64", 891u64),
        (128usize, "attnflash2_gqa_f16kv_hd128", 892u64),
        (256usize, "attnflash2_gqa_f16kv_hd256", 893u64),
    ] {
        let (rows, kv_len, nh, nkv, pos) = (8usize, 4132usize, 1usize, 1usize, 4124usize);
        let cap_rows = kv_len.next_multiple_of(16);
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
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
        let q_vec = rand_f32(rows * nh * hd, seed);
        let mut k_vec = rand_f32(cap_rows * nkv * hd, seed + 1);
        for key in 4128..4132 {
            for d in 0..hd {
                // Strongly align K[key] with Q row 7 so block 129 raises `mnew` on rows 4..7.
                k_vec[key * hd + d] = q_vec[7 * hd + d] * 4.0;
            }
        }
        let v_base = rand_f32(cap_rows * nkv * hd, seed + 2);
        let q_b = f32_bytes(&q_vec);
        let k_b = f16_bytes(&k_vec);
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_b.clone()),
                (kc, k_b.clone()),
                (vc, f16_bytes(&v_base)),
            ],
            dst,
            rows * nh * hd,
        );
        for plant in [f32::INFINITY, f32::NAN] {
            let mut v_poison = v_base.clone();
            v_poison[4127 * hd..4128 * hd].fill(plant);
            be.observe_dispatches(true);
            let got = run(
                &be,
                &g,
                &[
                    (q, q_b.clone()),
                    (kc, k_b.clone()),
                    (vc, f16_bytes(&v_poison)),
                ],
                dst,
                rows * nh * hd,
            );
            be.assert_kernel_dispatched(kernel);
            be.observe_dispatches(false);
            for ti in 0..rows {
                let off = ti * hd;
                let slice = &got[off..off + hd];
                if ti < 3 {
                    assert!(
                        slice.iter().all(|v| v.is_finite()),
                        "hd={hd} plant={plant}: non-finite V[4127] leaked into row {ti}"
                    );
                    assert_close(&want[off..off + hd], slice, 5e-5, "gqa live nonfinite v");
                } else {
                    assert!(
                        slice.iter().all(|v| !v.is_finite()),
                        "hd={hd} plant={plant}: expected non-finite output for row {ti}"
                    );
                }
            }
        }
    }

    // Case 2: gqa > 1 sharing one 8-row tile (`rows=4, nh=8, nkv=4, gqa=2, hd=128`).
    // Poison V[4130] for kvh=0 only (live for ti=2..3 on kvh=0, masked for ti=0..1 on kvh=0 and
    // untouched on kvh=1..3).
    {
        let (rows, kv_len, nh, nkv, hd, pos) =
            (4usize, 4132usize, 8usize, 4usize, 128usize, 4128usize);
        let cap_rows = kv_len.next_multiple_of(16);
        let gqa = nh / nkv;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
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
        let q_b = f32_bytes(&rand_f32(rows * nh * hd, 894));
        let k_b = f16_bytes(&rand_f32(cap_rows * nkv * hd, 895));
        let v_base = rand_f32(cap_rows * nkv * hd, 896);
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_b.clone()),
                (kc, k_b.clone()),
                (vc, f16_bytes(&v_base)),
            ],
            dst,
            rows * nh * hd,
        );
        for plant in [f32::INFINITY, f32::NAN] {
            let mut v_poison = v_base.clone();
            v_poison[4130 * nkv * hd..4130 * nkv * hd + hd].fill(plant);
            be.observe_dispatches(true);
            let got = run(
                &be,
                &g,
                &[
                    (q, q_b.clone()),
                    (kc, k_b.clone()),
                    (vc, f16_bytes(&v_poison)),
                ],
                dst,
                rows * nh * hd,
            );
            be.assert_kernel_dispatched("attnflash2_gqa_f16kv_hd128");
            be.observe_dispatches(false);
            for ti in 0..rows {
                for h in 0..nh {
                    let off = (ti * nh + h) * hd;
                    let slice = &got[off..off + hd];
                    if h / gqa == 0 && ti >= 2 {
                        assert!(
                            slice.iter().all(|v| !v.is_finite()),
                            "gqa=2 plant={plant}: expected non-finite (row={ti}, h={h})"
                        );
                    } else {
                        assert!(
                            slice.iter().all(|v| v.is_finite()),
                            "gqa=2 plant={plant}: non-finite V leaked into (row={ti}, h={h})"
                        );
                        assert_close(&want[off..off + hd], slice, 5e-5, "gqa=2 live nonfinite v");
                    }
                }
            }
        }
    }

    // Case 3: Poisoned live V[100] in the first of multiple KV splits (`attnflash2_gqa_reduce_f32`)
    // for kvh=0 only (`rows=4, nh=8, nkv=4, hd=128, kv_len=8192, pos=8188`).
    {
        let (rows, kv_len, nh, nkv, hd, pos) =
            (4usize, 8192usize, 8usize, 4usize, 128usize, 8188usize);
        let cap_rows = kv_len.next_multiple_of(16);
        let gqa = nh / nkv;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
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
        let q_b = f32_bytes(&rand_f32(rows * nh * hd, 897));
        let k_b = f16_bytes(&rand_f32(cap_rows * nkv * hd, 898));
        let v_base = rand_f32(cap_rows * nkv * hd, 899);
        let want = run(
            &cpu,
            &g,
            &[
                (q, q_b.clone()),
                (kc, k_b.clone()),
                (vc, f16_bytes(&v_base)),
            ],
            dst,
            rows * nh * hd,
        );
        for plant in [f32::INFINITY, f32::NAN] {
            let mut v_poison = v_base.clone();
            v_poison[100 * nkv * hd..100 * nkv * hd + hd].fill(plant);
            be.observe_dispatches(true);
            let got = run(
                &be,
                &g,
                &[
                    (q, q_b.clone()),
                    (kc, k_b.clone()),
                    (vc, f16_bytes(&v_poison)),
                ],
                dst,
                rows * nh * hd,
            );
            be.assert_kernel_dispatched("attnflash2_gqa_f16kv_hd128");
            be.assert_kernel_dispatched("attnflash2_gqa_reduce_f32");
            be.observe_dispatches(false);
            for ti in 0..rows {
                for h in 0..nh {
                    let off = (ti * nh + h) * hd;
                    let slice = &got[off..off + hd];
                    if h / gqa == 0 {
                        assert!(
                            slice.iter().all(|v| !v.is_finite()),
                            "split0 plant={plant}: expected non-finite (row={ti}, h={h})"
                        );
                    } else {
                        assert!(
                            slice.iter().all(|v| v.is_finite()),
                            "split0 plant={plant}: non-finite V leaked into (row={ti}, h={h})"
                        );
                        assert_close(&want[off..off + hd], slice, 5e-5, "split0 live nonfinite v");
                    }
                }
            }
        }
    }
}

/// On a GQA `hd=64` shape (`rows=8, nh=32, nkv=8, pos=4096`), a wrapped sliding-window ring
/// (`window=512, cap_rows=1024`) must route to cooperative flash (`attnflash2_f16kv_hd64`) and
/// never to GQA split-KV, while a plain causal cache (`window=0, cap_rows = kv_len.next_multiple_of(16)`)
/// must route to `attnflash2_gqa_f16kv_hd64` + `attnflash2_gqa_reduce_f32` and not `attnflash2_f16kv_hd64`.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_split_plain_cache_vs_wrapped_ring_dispatch() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    for (kern, need) in [
        ("attnflash2_f16kv_hd64", 128),
        ("attnflash2_gqa_f16kv_hd64", 128),
        ("attnflash2_gqa_reduce_f32", 32),
    ] {
        if let Err(why) = be.kernel_fits(kern, need) {
            infr_testkit::not_exercised(
                "attention_gqa_split_plain_cache_vs_wrapped_ring_dispatch",
                &why,
            );
            return;
        }
    }
    let (rows, nh, nkv, hd, pos) = (8usize, 32usize, 8usize, 64usize, 4096usize);
    let kv_len = pos + rows;
    let q = f32_bytes(&rand_f32(rows * nh * hd, 991));

    for (what, mask, cap_rows, must_run, must_not_run, tol) in [
        (
            "wrapped SWA ring",
            AttnMask::SlidingWindow(512),
            1024usize,
            &["attnflash2_f16kv_hd64"][..],
            "attnflash2_gqa_f16kv_hd64",
            5e-3f32,
        ),
        (
            "plain causal cache",
            AttnMask::Causal,
            kv_len.next_multiple_of(16),
            &["attnflash2_gqa_f16kv_hd64", "attnflash2_gqa_reduce_f32"][..],
            "attnflash2_f16kv_hd64",
            5e-5f32,
        ),
    ] {
        let k = f16_bytes(&rand_f32(cap_rows * nkv * hd, 992));
        let v = f16_bytes(&rand_f32(cap_rows * nkv * hd, 993));
        let mut g = Graph::new();
        let qt = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qt,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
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
        let bound = vec![(qt, q.clone()), (kc, k), (vc, v)];
        let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, rows * nh * hd);
        for &kern in must_run {
            be.assert_kernel_dispatched(kern);
        }
        assert!(
            !be.dispatched_kernel_names().contains(&must_not_run),
            "{what}: unexpectedly dispatched {must_not_run}"
        );
        be.observe_dispatches(false);
        assert_close(&want, &got, tol, what);
    }
}
