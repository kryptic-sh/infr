//! Attention, its masks and head ops.

use super::quant_synth::quantize_q8_0;
use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_gqa_causal_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (3usize, 6usize, 8usize, 2usize, 64usize, 0usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 41))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 42))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 43))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// rows==1 decode at hd=256 with a SHORT kv_len (< 128): rows*n_head < 128 so it's not a wide
// launch, and kv_len < 128 so neither the vec nor split32 tier applies (split32 is hd<=128
// only) — it routes to the 8-way `attnsplit_f16kv`. Every other hd=256 decode in the engine is
// TAPED (attnvec_dyn_hd256), so this attnsplit path is otherwise unexercised; the MTP head's
// per-draft-step decode is the one real caller (kv_len grows 1,2,3,… as the head accumulates
// its own KV), and it diverged there from kv_len 3 on. GQA (nkv=4) like the qwen35 head.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_decode_hd256_short_kv_parity() {
    for kv_len in [1usize, 2, 3, 5, 8] {
        let (rows, nh, nkv, hd) = (1usize, 16usize, 4usize, 256usize);
        let pos = kv_len - 1;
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
            mask: infr_core::graph::AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let bound = vec![
            (q, f32_bytes(&rand_f32(rows * nh * hd, 71 + kv_len as u64))),
            (
                kc,
                f16_bytes(&rand_f32(kv_len * nkv * hd, 72 + kv_len as u64)),
            ),
            (
                vc,
                f16_bytes(&rand_f32(kv_len * nkv * hd, 73 + kv_len as u64)),
            ),
        ];
        assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
    }
}

// Wide launch, short context (rows*n_head >= 128, kv_len < 128): routes to the lean unsplit
// kernel (`attention_*`), which the small-shape tests above never reach at this width.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_prefill_wide_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 24usize, 8usize, 2usize, 64usize, 7usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 61))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 62))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 63))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// Wide launch, long f16 context: routes to the cooperative flash kernel (`attnflash2_f16kv`).
// Q and P round to f16 in that path (accumulation stays f32), hence the wider tolerance than the
// exact-f32 attention kernels. kv_len is a multiple of its 8-row KV block, so its tail-block reads
// stay inside these exact-sized test buffers and the host's read-fit gate lets it run.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash_matches_reference() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 136usize, 8usize, 2usize, 64usize, 119usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 71))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 72))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 73))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

// Same flash shape at hd = 72 (% 8 but not % 32): routes to the single-simdgroup flash kernel
// (`attnflash_f16kv`), which the hd % 32 == 0 tests above no longer reach (those take the
// cooperative `attnflash2_f16kv`). That kernel loads 16-row KV blocks, so at kv_len 136 it reads
// to row 143: the cache holds those rows (as a runtime cache sized for a longer context does),
// or the host's read-fit gate would route this shape to a clamped kernel instead.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash_hd72_matches_reference() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 136usize, 8usize, 2usize, 72usize, 119usize);
    let cache_rows = kv_len.next_multiple_of(16);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 171))),
        (kc, f16_bytes(&rand_f32(cache_rows * nkv * hd, 172))),
        (vc, f16_bytes(&rand_f32(cache_rows * nkv * hd, 173))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

// The cooperative flash kernel (`attnflash2_f16kv`) at the real model head size (hd = 128), with
// a partial final query tile (rows = 17) and a KV length that lands mid-block (the kernel's
// causal-skip keeps tail reads within 7 rows of the limit).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_hd128_matches_reference() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 136usize, 8usize, 2usize, 128usize, 119usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 181))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 182))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 183))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

fn attention_flash2_four_row_prefill_match(
    kv_len: usize,
    mask: infr_core::graph::AttnMask,
    pos: usize,
    seed: u64,
) {
    let (rows, nh, nkv, hd) = (4usize, 16usize, 8usize, 128usize);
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
        mask,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, seed + 1))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, seed + 2))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

// Four-row deep prefill reuses each K/V tile across the query rows through cooperative flash.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_four_row_prefill_matches_reference() {
    // Causal prefill: rows=4, nh=16, hd=128. kv_len=136 crosses the first C128 chunk
    // and has a non-aligned 8-position tail.
    attention_flash2_four_row_prefill_match(136, infr_core::graph::AttnMask::Causal, 131, 601);

    // Sliding-window masking should clip the same prefill window with its lower bound still in
    // the first C128 chunk.
    let kv_len = 136usize;
    let win = 64usize;
    let pos = 131usize;
    let lo = pos.saturating_sub(win - 1);
    assert!(lo < 128, "lower bound must sit in the first C128 chunk");
    attention_flash2_four_row_prefill_match(
        kv_len,
        infr_core::graph::AttnMask::SlidingWindow(win),
        pos,
        602,
    );
}

// hd=256 (gemma): the cooperative flash instantiation with 8 O fragments per simdgroup.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_hd256_matches_reference() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 136usize, 8usize, 2usize, 256usize, 119usize);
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
        mask: infr_core::graph::AttnMask::SlidingWindow(64),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 401))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 402))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 403))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

// Partial final query tile (rows = 13: one full 8-row tile + one 5-row partial tile) across all
// three cooperative flash head dims, including sliding-window, past-causal tail rows inside the
// loaded 8-key fragment, and 8-row causal/window diagonal masked non-finite V on the
// register-resident `attnflash2_f16kv_hd64` path.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_partial_tile_register_acc_parity() {
    let (rows, kv_len, nh, nkv, pos) = (13usize, 200usize, 16usize, 4usize, 187usize);
    let mtl = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    // Tight bounds (~8x the f16-operand error here) so dropping even one live key fails.
    for (idx, (hd, kernel, mask, tol)) in [
        (
            64usize,
            "attnflash2_f16kv_hd64",
            AttnMask::Causal,
            1.5e-4f32,
        ),
        (
            64usize,
            "attnflash2_f16kv_hd64",
            AttnMask::SlidingWindow(96),
            1.5e-4f32,
        ),
        (
            128usize,
            "attnflash2_f16kv_hd128",
            AttnMask::Causal,
            1e-4f32,
        ),
        (
            256usize,
            "attnflash2_f16kv_hd256",
            AttnMask::Causal,
            1e-4f32,
        ),
    ]
    .into_iter()
    .enumerate()
    {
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
            mask,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let seed = 410 + idx as u64 * 10;
        let bound = vec![
            (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
            (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, seed + 1))),
            (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, seed + 2))),
        ];
        let out_n = rows * nh * hd;
        mtl.observe_dispatches(true);
        let got = run(&mtl, &g, &bound, dst, out_n);
        mtl.assert_kernel_dispatched(kernel);
        mtl.observe_dispatches(false);
        let want = run(&cpu, &g, &bound, dst, out_n);
        assert_close(
            &want,
            &got,
            tol,
            &format!("hd={hd} mask={mask:?} ({kernel})"),
        );
    }

    // Verify masked non-finite V rows cannot contaminate live rows on the hd=64 register path.
    // Using rows = 11, pos = 187 sets hi_max = 198 inside block ic = 192, so Q*K^T actually loads
    // the masked tail keys 198..200 in the same 8-key fragment as the partial tile's live keys.
    let (hd, tail_rows, cache_rows) = (64usize, 11usize, 200usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![tail_rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![tail_rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: tail_rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::SlidingWindow(96),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let q_bytes = f32_bytes(&rand_f32(tail_rows * nh * hd, 450));
    let k_bytes = f16_bytes(&rand_f32(cache_rows * nkv * hd, 451));
    let v_base = rand_f32(cache_rows * nkv * hd, 452);
    let dead: Vec<usize> = (64..92).chain(198..200).collect();
    let make_v = |plant: f32| {
        let mut v = v_base.clone();
        for &row in &dead {
            let start = row * nkv * hd;
            v[start..start + nkv * hd].fill(plant);
        }
        f16_bytes(&v)
    };
    let tail_out_n = tail_rows * nh * hd;
    for plant in [f32::INFINITY, f32::NAN] {
        let bound = vec![
            (q, q_bytes.clone()),
            (kc, k_bytes.clone()),
            (vc, make_v(plant)),
        ];
        mtl.observe_dispatches(true);
        let got = run(&mtl, &g, &bound, dst, tail_out_n);
        mtl.assert_kernel_dispatched("attnflash2_f16kv_hd64");
        mtl.observe_dispatches(false);
        assert!(
            got.iter().all(|x| x.is_finite()),
            "hd=64 partial tile planted {plant}: non-finite output"
        );
        let want = run(&cpu, &g, &bound, dst, tail_out_n);
        assert_close(
            &want,
            &got,
            1.5e-4,
            &format!("hd=64 nonfinite plant={plant}"),
        );
    }
    let a = run(
        &mtl,
        &g,
        &[
            (q, q_bytes.clone()),
            (kc, k_bytes.clone()),
            (vc, make_v(0.5)),
        ],
        dst,
        tail_out_n,
    );
    let b = run(
        &mtl,
        &g,
        &[(q, q_bytes), (kc, k_bytes), (vc, make_v(-0.25))],
        dst,
        tail_out_n,
    );
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "elem {i} non-finite");
        assert_eq!(x.to_bits(), y.to_bits(), "elem {i} moved on dead V change");
    }

    // 8-row diagonal non-finite V isolation on hd=64: each planted key is live for exactly one
    // row in tile 1 and masked for the other seven rows in that same tile.
    let diag_cases = [
        (
            "hd=64 causal diagonal (key 199 live only for row 15)",
            AttnMask::Causal,
            199usize,
            0usize..15,
            15usize,
            460u64,
        ),
        (
            "hd=64 window diagonal (key 129 live only for row 8)",
            AttnMask::SlidingWindow(64),
            129usize,
            9usize..16,
            8usize,
            470u64,
        ),
    ];
    for (what, mask, planted_key, clean_rows, live_row, seed) in diag_cases {
        let (d_rows, d_kv_len, d_pos, d_cache_rows) = (16usize, 200usize, 184usize, 208usize);
        let mut dg = Graph::new();
        let dq = dg.input(TensorDesc::new(vec![d_rows, nh, hd], DType::F32));
        let dkc = dg.input(TensorDesc::new(vec![d_cache_rows, nkv, hd], DType::F16));
        let dvc = dg.input(TensorDesc::new(vec![d_cache_rows, nkv, hd], DType::F16));
        let ddst = dg.output(TensorDesc::new(vec![d_rows, nh, hd], DType::F32));
        dg.push(Op::Attention {
            q: dq,
            k_cache: dkc,
            v_cache: dvc,
            dst: ddst,
            rows: d_rows as u32,
            kv_len: d_kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: d_pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let dq_bytes = f32_bytes(&rand_f32(d_rows * nh * hd, seed));
        let dk_bytes = f16_bytes(&rand_f32(d_cache_rows * nkv * hd, seed + 1));
        let dv_base = rand_f32(d_cache_rows * nkv * hd, seed + 2);
        let make_dv = |plant: f32| {
            let mut v = dv_base.clone();
            let start = planted_key * nkv * hd;
            v[start..start + nkv * hd].fill(plant);
            f16_bytes(&v)
        };
        let d_out_n = d_rows * nh * hd;
        let row_elems = nh * hd;
        for plant in [f32::INFINITY, f32::NAN] {
            let bound = vec![
                (dq, dq_bytes.clone()),
                (dkc, dk_bytes.clone()),
                (dvc, make_dv(plant)),
            ];
            mtl.observe_dispatches(true);
            let got = run(&mtl, &dg, &bound, ddst, d_out_n);
            mtl.assert_kernel_dispatched("attnflash2_f16kv_hd64");
            mtl.observe_dispatches(false);
            let want = run(&cpu, &dg, &bound, ddst, d_out_n);
            for r in clean_rows.clone() {
                let lo = r * row_elems;
                let hi = lo + row_elems;
                assert!(
                    got[lo..hi].iter().all(|x| x.is_finite()),
                    "{what}: planted {plant}, clean row {r} became non-finite"
                );
                assert_close(
                    &want[lo..hi],
                    &got[lo..hi],
                    1.5e-4,
                    &format!("{what} r={r}"),
                );
            }
            let l_lo = live_row * row_elems;
            let l_hi = l_lo + row_elems;
            assert!(
                got[l_lo..l_hi].iter().any(|x| !x.is_finite()),
                "{what}: planted {plant}, live row {live_row} stayed finite"
            );
        }
        let a = run(
            &mtl,
            &dg,
            &[
                (dq, dq_bytes.clone()),
                (dkc, dk_bytes.clone()),
                (dvc, make_dv(0.5)),
            ],
            ddst,
            d_out_n,
        );
        let b = run(
            &mtl,
            &dg,
            &[(dq, dq_bytes), (dkc, dk_bytes), (dvc, make_dv(-0.25))],
            ddst,
            d_out_n,
        );
        for r in clean_rows {
            let lo = r * row_elems;
            let hi = lo + row_elems;
            for (i, (x, y)) in a[lo..hi].iter().zip(&b[lo..hi]).enumerate() {
                assert!(x.is_finite() && y.is_finite(), "{what} r={r} elem {i}");
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{what} r={r} elem {i} moved on masked V change"
                );
            }
        }
    }
}

// hd=256 decode (gemma): the NSG=16 vector flash instantiation, sliding window active (gemma's
// local layers decode with window clipping — the shape the sweep found on the split fallback).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_vec_hd256_sliding_window_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (1usize, 200usize, 4usize, 1usize, 256usize, 199usize);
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
        mask: infr_core::graph::AttnMask::SlidingWindow(96),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 404))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 405))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 406))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// Sliding-window masking through the cooperative flash kernel: the analytic per-row window
// lower bound must match the CPU reference (whole leading KV blocks fall below some rows'
// windows but not others').
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_sliding_window_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (17usize, 136usize, 8usize, 2usize, 128usize, 119usize);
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
        mask: infr_core::graph::AttnMask::SlidingWindow(64),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 191))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 192))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 193))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_wrapped_swa_ring_parity() {
    struct RingCase {
        what: &'static str,
        kernel: &'static str,
        not_kernel: &'static str,
        rows: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        cap_rows: usize,
        seed: u64,
    }
    let cases = [
        RingCase {
            what: "hd256 wrapped partial tile",
            kernel: "attnflash2_f16kv_hd256",
            not_kernel: "attnvec_f16kv_hd256",
            rows: 37,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 520,
            window: 128,
            cap_rows: 256,
            seed: 701,
        },
        RingCase {
            what: "hd128 wrapped",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnvec_f16kv_hd128",
            rows: 17,
            nh: 16,
            nkv: 4,
            hd: 128,
            pos: 520,
            window: 128,
            cap_rows: 256,
            seed: 702,
        },
        RingCase {
            what: "c128 wrapped 4-row",
            kernel: "attnflash2_c128_f16kv_hd128",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 4,
            nh: 64,
            nkv: 16,
            hd: 128,
            pos: 520,
            window: 128,
            cap_rows: 256,
            seed: 703,
        },
        RingCase {
            what: "hd64 wrapped",
            kernel: "attnflash2_f16kv_hd64",
            not_kernel: "attnvec_f16kv_hd64",
            rows: 17,
            nh: 16,
            nkv: 4,
            hd: 64,
            pos: 520,
            window: 128,
            cap_rows: 256,
            seed: 704,
        },
        RingCase {
            what: "hd256 exact-capacity slot reuse",
            kernel: "attnflash2_f16kv_hd256",
            not_kernel: "attnvec_f16kv_hd256",
            rows: 32,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 257,
            window: 96,
            cap_rows: 128,
            seed: 705,
        },
        RingCase {
            what: "hd256 unaligned ring fallback",
            kernel: "attnvec_f16kv_hd256",
            not_kernel: "attnflash2_f16kv_hd256",
            rows: 17,
            nh: 16,
            nkv: 4,
            hd: 256,
            pos: 210,
            window: 64,
            cap_rows: 200,
            seed: 706,
        },
    ];
    let mtl = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    for c in &cases {
        let kv_len = c.pos + c.rows;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![c.rows, c.nh, c.hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![c.cap_rows, c.nkv, c.hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![c.cap_rows, c.nkv, c.hd], DType::F16));
        let dst = g.output(TensorDesc::new(vec![c.rows, c.nh, c.hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: c.rows as u32,
            kv_len: kv_len as u32,
            n_head: c.nh as u32,
            n_kv: c.nkv as u32,
            head_dim: c.hd as u32,
            scale: 1.0 / (c.hd as f32).sqrt(),
            mask: AttnMask::SlidingWindow(c.window),
            pos: c.pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let bound = vec![
            (q, f32_bytes(&rand_f32(c.rows * c.nh * c.hd, c.seed))),
            (
                kc,
                f16_bytes(&rand_f32(c.cap_rows * c.nkv * c.hd, c.seed + 1)),
            ),
            (
                vc,
                f16_bytes(&rand_f32(c.cap_rows * c.nkv * c.hd, c.seed + 2)),
            ),
        ];
        mtl.observe_dispatches(true);
        let got = run(&mtl, &g, &bound, dst, c.rows * c.nh * c.hd);
        mtl.assert_kernel_dispatched(c.kernel);
        let dispatched = mtl.dispatched_kernel_names();
        assert!(
            !dispatched.contains(&c.not_kernel),
            "{}: routing also dispatched {}",
            c.what,
            c.not_kernel
        );
        mtl.observe_dispatches(false);
        let want = run(&cpu, &g, &bound, dst, c.rows * c.nh * c.hd);
        for (i, (w, m)) in want.iter().zip(&got).enumerate() {
            let err = (w - m).abs() / w.abs().max(1.0);
            assert!(
                err <= 1.5e-4,
                "{}: elem {i}: cpu={w} metal={m} rel_err={err} > 1.5e-4",
                c.what
            );
        }
    }

    // Wrapped ring non-finite masked V + finite neutrality checks on hd=256 and hd=64.
    // pos=300, rows=17, window=96, cap_rows=256: live logical keys are 205..317 -> physical
    // slots 205..256 and 0..61. Physical slots 192..205 sit in the wrapped window-floor edge
    // block (ic=192, ic_row=192) and 61..64 sit past the wrapped causal tail (ic=256, ic_row=0).
    for (hd, nh, nkv, kernel, not_kernel, seed) in [
        (
            256usize,
            16usize,
            4usize,
            "attnflash2_f16kv_hd256",
            "attnvec_f16kv_hd256",
            707u64,
        ),
        (
            64usize,
            16usize,
            4usize,
            "attnflash2_f16kv_hd64",
            "attnvec_f16kv_hd64",
            708u64,
        ),
    ] {
        let (rows, pos, window, cap_rows) = (17usize, 300usize, 96usize, 256usize);
        let kv_len = pos + rows;
        let row_elems = nkv * hd;
        let dead: Vec<usize> = (192..205).chain(61..64).collect();
        let make_run = |plant: f32| {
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
                mask: AttnMask::SlidingWindow(window),
                pos: pos as u32,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            let mut v = rand_f32(cap_rows * row_elems, seed + 2);
            for &j in &dead {
                v[j * row_elems..(j + 1) * row_elems].fill(plant);
            }
            let bound = vec![
                (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
                (kc, f16_bytes(&rand_f32(cap_rows * row_elems, seed + 1))),
                (vc, f16_bytes(&v)),
            ];
            (g, bound, dst)
        };
        for plant in [f32::INFINITY, f32::NAN] {
            let (g, bound, dst) = make_run(plant);
            mtl.observe_dispatches(true);
            let got = run(&mtl, &g, &bound, dst, rows * nh * hd);
            mtl.assert_kernel_dispatched(kernel);
            let dispatched = mtl.dispatched_kernel_names();
            assert!(
                !dispatched.contains(&not_kernel),
                "wrapped masked-V hd{hd}: routing also dispatched {not_kernel}"
            );
            mtl.observe_dispatches(false);
            let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
            for (i, (w, m)) in want.iter().zip(&got).enumerate() {
                assert!(
                    m.is_finite(),
                    "wrapped masked-V hd{hd} plant {plant} elem {i}: got {m}"
                );
                let err = (w - m).abs() / w.abs().max(1.0);
                assert!(
                    err <= 1.5e-4,
                    "wrapped masked-V hd{hd} plant {plant} elem {i}: cpu={w} metal={m} err={err} > 1.5e-4"
                );
            }
        }
        let (ga, ba, da) = make_run(0.5);
        let (gb, bb, db) = make_run(-0.25);
        let a = run(&mtl, &ga, &ba, da, rows * nh * hd);
        let b = run(&mtl, &gb, &bb, db, rows * nh * hd);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                x.is_finite() && y.is_finite() && x.to_bits() == y.to_bits(),
                "wrapped masked-V hd{hd} neutrality elem {i}: {x} vs {y}"
            );
        }
    }
}

// ── docs/backlog/masked-v-nan-left.md, Metal flash & vector masked-V guards ──────────────────
// A flash or vector attention kernel's P*V step skips `pw == 0` on edge/diagonal blocks and in
// `attnvec_body` / `attnvec_q_body`, so a non-finite V (`Inf` or `NaN`) under a masked key —
// whether dead for the whole tile, on a window edge inside a 32-key block, past a row's causal
// end, or on the 8-row flash diagonal — never contaminates a live row.

/// One masked-V case: a single `Op::Attention` over a `dt` KV cache holding `cache_rows` rows, plus
/// the key positions dead for every query row.
struct MaskedVCase {
    /// What the case covers, for assertion messages.
    what: &'static str,
    /// The prefill flash pipeline this shape must route to.
    kernel: &'static str,
    /// A sibling kernel the routing must not pick, or the case stops covering `kernel`.
    not_kernel: &'static str,
    rows: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
    mask: AttnMask,
    dt: DType,
    cache_rows: usize,
    dead: Vec<usize>,
    seed: u64,
}

impl MaskedVCase {
    fn cache_elems(&self) -> usize {
        self.cache_rows * self.nkv * self.hd
    }

    /// The bound V cache: random finite values, with every element of each `dead` row set to
    /// `plant` (f16) or every 32-element block scale of it set to `plant` (q8_0, the non-finite
    /// scale a quantized cache can hold).
    fn v_cache(&self, plant: f32) -> Vec<u8> {
        let row = self.nkv * self.hd;
        let mut v = rand_f32(self.cache_elems(), self.seed + 2);
        if self.dt == DType::F16 {
            for &j in &self.dead {
                v[j * row..(j + 1) * row].fill(plant);
            }
            return f16_bytes(&v);
        }
        assert_eq!(self.dt, DType::Q8_0);
        assert_eq!(row % 32, 0, "q8_0 blocks never straddle a row");
        let mut b = quantize_q8_0(&v);
        for &j in &self.dead {
            for blk in 0..row / 32 {
                let off = (j * (row / 32) + blk) * 34;
                b[off..off + 2].copy_from_slice(&half::f16::from_f32(plant).to_le_bytes());
            }
        }
        b
    }

    /// The graph, its bound inputs (`dst` is the `[rows, n_head, head_dim]` output) and a V cache
    /// whose `dead` rows hold `plant`.
    fn graph(&self, plant: f32) -> (Graph, TensorId, Vec<(TensorId, Vec<u8>)>) {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(
            vec![self.rows, self.nh, self.hd],
            DType::F32,
        ));
        let kc = g.input(TensorDesc::new(
            vec![self.cache_rows, self.nkv, self.hd],
            self.dt,
        ));
        let vc = g.input(TensorDesc::new(
            vec![self.cache_rows, self.nkv, self.hd],
            self.dt,
        ));
        let dst = g.output(TensorDesc::new(
            vec![self.rows, self.nh, self.hd],
            DType::F32,
        ));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: self.rows as u32,
            kv_len: self.kv_len as u32,
            n_head: self.nh as u32,
            n_kv: self.nkv as u32,
            head_dim: self.hd as u32,
            scale: 1.0 / (self.hd as f32).sqrt(),
            mask: self.mask,
            pos: self.pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let k = if self.dt == DType::F16 {
            f16_bytes(&rand_f32(self.cache_elems(), self.seed + 1))
        } else {
            quantize_q8_0(&rand_f32(self.cache_elems(), self.seed + 1))
        };
        let bound = vec![
            (
                q,
                f32_bytes(&rand_f32(self.rows * self.nh * self.hd, self.seed)),
            ),
            (kc, k),
            (vc, self.v_cache(plant)),
        ];
        (g, dst, bound)
    }

    fn run_on(&self, be: &dyn Backend, plant: f32) -> Vec<f32> {
        let (g, dst, bound) = self.graph(plant);
        run(be, &g, &bound, dst, self.rows * self.nh * self.hd)
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_prefill_flash_masked_nonfinite_v() {
    let cases = [
        // Single-simdgroup flash (hd 72 has no cooperative instantiation): its 16-row V blocks
        // run past the newest key into the cache's padded rows.
        MaskedVCase {
            what: "attnflash_f16kv hd72 causal",
            kernel: "attnflash_f16kv",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 17,
            kv_len: 136,
            nh: 8,
            nkv: 2,
            hd: 72,
            pos: 119,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 144,
            dead: (136..144).collect(),
            seed: 601,
        },
        // The same kernel's window floor: its first block starts at `lo_min & ~15`, so keys below
        // every row's window are read (and must not be multiplied).
        MaskedVCase {
            what: "attnflash_f16kv hd72 window 30",
            kernel: "attnflash_f16kv",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 17,
            kv_len: 136,
            nh: 8,
            nkv: 2,
            hd: 72,
            pos: 119,
            mask: AttnMask::SlidingWindow(30),
            dt: DType::F16,
            cache_rows: 144,
            dead: (80..90).chain(136..144).collect(),
            seed: 602,
        },
        // Cooperative flash at hd 128, kv_len off an 8-row block boundary: the last 8-key V
        // fragment of the final tile reads keys past every row's causal end.
        MaskedVCase {
            what: "attnflash2_f16kv_hd128 causal",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 134,
            nh: 8,
            nkv: 2,
            hd: 128,
            pos: 117,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 144,
            dead: (134..136).collect(),
            seed: 603,
        },
        // Cooperative flash, whole 64-key blocks below the window floor of every row.
        MaskedVCase {
            what: "attnflash2_f16kv_hd128 window 30",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 134,
            nh: 8,
            nkv: 2,
            hd: 128,
            pos: 117,
            mask: AttnMask::SlidingWindow(30),
            dt: DType::F16,
            cache_rows: 144,
            dead: (64..88).chain(134..136).collect(),
            seed: 604,
        },
        // The C=128 four-row prefill build (a 128-key block over 4 queries).
        MaskedVCase {
            what: "attnflash2_c128_f16kv_hd128 causal",
            kernel: "attnflash2_c128_f16kv_hd128",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 4,
            kv_len: 70,
            nh: 16,
            nkv: 8,
            hd: 128,
            pos: 66,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 80,
            dead: (70..72).collect(),
            seed: 605,
        },
        // The q8_0 cooperative flash: its V tile is dequantized into shared memory, so a dead key
        // is a zero staged instead of a decoded inf/NaN block scale.
        MaskedVCase {
            what: "attnflash2_q8kv_hd128 causal",
            kernel: "attnflash2_q8kv_hd128",
            not_kernel: "attnvec_q8kv_hd128",
            rows: 17,
            kv_len: 140,
            nh: 8,
            nkv: 2,
            hd: 128,
            pos: 117,
            mask: AttnMask::Causal,
            dt: DType::Q8_0,
            cache_rows: 144,
            dead: (134..140).collect(),
            seed: 606,
        },
        // The q8_0 build at hd 64.
        MaskedVCase {
            what: "attnflash2_q8kv_hd64 causal",
            kernel: "attnflash2_q8kv_hd64",
            not_kernel: "attnvec_q8kv_hd64",
            rows: 17,
            kv_len: 140,
            nh: 8,
            nkv: 2,
            hd: 64,
            pos: 117,
            mask: AttnMask::Causal,
            dt: DType::Q8_0,
            cache_rows: 144,
            dead: (134..140).collect(),
            seed: 607,
        },
        // Longer caches, where whole blocks lie between the two edges: those load V unmasked, and
        // the dead keys sit right beside them, in the first and the last block a tile reads.
        MaskedVCase {
            what: "attnflash2_f16kv_hd64 window 200",
            kernel: "attnflash2_f16kv_hd64",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 326,
            nh: 8,
            nkv: 2,
            hd: 64,
            pos: 309,
            mask: AttnMask::SlidingWindow(200),
            dt: DType::F16,
            cache_rows: 336,
            dead: (64..110).chain(326..328).collect(),
            seed: 608,
        },
        MaskedVCase {
            what: "attnflash2_f16kv_hd128 window 200",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 326,
            nh: 8,
            nkv: 2,
            hd: 128,
            pos: 309,
            mask: AttnMask::SlidingWindow(200),
            dt: DType::F16,
            cache_rows: 336,
            dead: (64..110).chain(326..328).collect(),
            seed: 609,
        },
        MaskedVCase {
            what: "attnflash2_f16kv_hd256 window 200",
            kernel: "attnflash2_f16kv_hd256",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 326,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 309,
            mask: AttnMask::SlidingWindow(200),
            dt: DType::F16,
            cache_rows: 336,
            dead: (64..110).chain(326..328).collect(),
            seed: 610,
        },
        MaskedVCase {
            what: "attnflash2_f16kv_hd128 causal, inner blocks",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnflash_f16kv",
            rows: 17,
            kv_len: 326,
            nh: 8,
            nkv: 2,
            hd: 128,
            pos: 309,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 336,
            dead: (326..328).collect(),
            seed: 611,
        },
        MaskedVCase {
            what: "attnflash2_c128_f16kv_hd128 window 300",
            kernel: "attnflash2_c128_f16kv_hd128",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 4,
            kv_len: 454,
            nh: 16,
            nkv: 8,
            hd: 128,
            pos: 450,
            mask: AttnMask::SlidingWindow(300),
            dt: DType::F16,
            cache_rows: 464,
            dead: (128..151).chain(454..456).collect(),
            seed: 612,
        },
        // One query tile whose window floor and newest key each leave exactly one dead key in an
        // otherwise live block: an edge test off by one key, on either side, reads it.
        MaskedVCase {
            what: "attnflash2_f16kv_hd128, one key at each edge",
            kernel: "attnflash2_f16kv_hd128",
            not_kernel: "attnflash_f16kv",
            rows: 8,
            kv_len: 319,
            nh: 16,
            nkv: 2,
            hd: 128,
            pos: 311,
            mask: AttnMask::SlidingWindow(183),
            dt: DType::F16,
            cache_rows: 320,
            dead: vec![128, 319],
            seed: 613,
        },
        MaskedVCase {
            what: "attnflash2_c128_f16kv_hd128, one key at each edge",
            kernel: "attnflash2_c128_f16kv_hd128",
            not_kernel: "attnflash2_f16kv_hd128",
            rows: 4,
            kv_len: 383,
            nh: 16,
            nkv: 8,
            hd: 128,
            pos: 379,
            mask: AttnMask::SlidingWindow(251),
            dt: DType::F16,
            cache_rows: 384,
            dead: vec![128, 383],
            seed: 614,
        },
        // The bidirectional build: the key just below the canvas floor shares an edge block with
        // live keys, interior blocks lie between, and the last 8-key fragment reads past kv_len.
        MaskedVCase {
            what: "attnflash2_canvas_f16kv_hd256 canvas lo 70",
            kernel: "attnflash2_canvas_f16kv_hd256",
            not_kernel: "attention_canvas_f16kv",
            rows: 17,
            kv_len: 326,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 0,
            mask: AttnMask::Canvas { lo: 70 },
            dt: DType::F16,
            cache_rows: 336,
            dead: std::iter::once(69).chain(326..336).collect(),
            seed: 615,
        },
        // GQA-packed split-KV causal flash (hd 64/128 split, hd 256 unsplit): pin routing and mask
        // parity past abs_max (in-block diagonal V isolation is in attention_gqa.rs).
        MaskedVCase {
            what: "attnflash2_gqa_f16kv_hd64 causal split",
            kernel: "attnflash2_gqa_f16kv_hd64",
            not_kernel: "attnflash2_f16kv_hd64",
            rows: 4,
            kv_len: 4100,
            nh: 32,
            nkv: 8,
            hd: 64,
            pos: 4096,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 4112,
            dead: (4100..4104).collect(),
            seed: 616,
        },
        MaskedVCase {
            what: "attnflash2_gqa_f16kv_hd128 causal split",
            kernel: "attnflash2_gqa_f16kv_hd128",
            not_kernel: "attnflash2_c128_f16kv_hd128",
            rows: 4,
            kv_len: 4100,
            nh: 16,
            nkv: 8,
            hd: 128,
            pos: 4096,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 4112,
            dead: (4100..4104).collect(),
            seed: 617,
        },
        MaskedVCase {
            what: "attnflash2_gqa_f16kv_hd256 causal unsplit",
            kernel: "attnflash2_gqa_f16kv_hd256",
            not_kernel: "attnflash2_gqa_reduce_f32",
            rows: 16,
            kv_len: 4097,
            nh: 64,
            nkv: 16,
            hd: 256,
            pos: 4081,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 4112,
            dead: (4097..4104).collect(),
            seed: 618,
        },
    ];
    for c in &cases {
        assert!(!c.dead.is_empty(), "{}: nothing planted", c.what);
        assert!(
            c.dead.iter().all(|&j| j < c.cache_rows),
            "{}: a dead key is past the bound cache",
            c.what
        );
        let mtl = MetalBackend::new().expect("metal backend");
        for plant in [f32::INFINITY, f32::NAN] {
            mtl.observe_dispatches(true);
            let got = c.run_on(&mtl, plant);
            mtl.assert_kernel_dispatched(c.kernel);
            let dispatched = mtl.dispatched_kernel_names();
            assert!(
                !dispatched.contains(&c.not_kernel),
                "{}: routing also dispatched {}",
                c.what,
                c.not_kernel
            );
            mtl.observe_dispatches(false);
            for (i, x) in got.iter().enumerate() {
                assert!(
                    x.is_finite(),
                    "{}: planted {plant}, elem {i} = {x} — a key no row can read multiplied its V \
                     by P = 0",
                    c.what
                );
            }
            // The reference never reads the dead keys, so it is the same output the kernel owes.
            let want = c.run_on(&CpuBackend::new(), plant);
            // GQA uses a tighter tolerance chosen to catch a single wrong key; the older
            // cooperative builds keep the existing bound because their worst error was not
            // re-measured here.
            let tol = if c.kernel.starts_with("attnflash2_gqa_") {
                5e-5
            } else {
                5e-3
            };
            for (i, (w, m)) in want.iter().zip(&got).enumerate() {
                let err = (w - m).abs() / w.abs().max(1.0);
                assert!(
                    err <= tol,
                    "{}: planted {plant}, elem {i}: cpu={w} metal={m} rel_err={err} > {tol}",
                    c.what
                );
            }
        }
        // With finite values there instead — what every existing flash test feeds — changing them
        // must not move a single output bit: a dead key reaches no live row, which is the property
        // that keeps this change live-row neutral.
        let a = c.run_on(&mtl, 0.5);
        let b = c.run_on(&mtl, -0.25);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            // `to_bits` alone would call two NaNs identical; the phase above already requires a
            // finite result, and this keeps this assertion honest on its own.
            assert!(
                x.is_finite() && y.is_finite(),
                "{}: elem {i} is not finite ({x} vs {y})",
                c.what
            );
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{}: elem {i} moved when the dead V rows' finite values changed ({x} vs {y})",
                c.what
            );
        }
    }
}

/// Non-finite V under masked keys at head width 256 (512-thread vector kernels and 128-thread
/// cooperative flash, all runnable on CI):
/// 1. `attnvec_f16kv_hd256` & `attnvec_q8kv_hd256`: window edge inside a 32-key block.
/// 2. `attnvec_f16kv_hd256` & `attnvec_q8kv_hd256`: multi-row past-causal keys inside a block.
/// 3. `attnflash2_f16kv_hd256`: 8-row flash causal diagonal and sliding-window diagonal.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_masked_nonfinite_v_hd256_vec_and_diagonal() {
    struct PartialMaskCase {
        what: &'static str,
        kernel: &'static str,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        mask: AttnMask,
        dt: DType,
        cache_rows: usize,
        planted_keys: Vec<usize>,
        /// Query rows for which every `planted_keys` entry is masked and must remain finite.
        clean_rows: std::ops::Range<usize>,
        seed: u64,
    }

    let cases = [
        // Window edge inside a 32-key block (lo = 150 falls inside ic = 128..160).
        PartialMaskCase {
            what: "attnvec_f16kv_hd256 window edge inside 32-key block",
            kernel: "attnvec_f16kv_hd256",
            rows: 1,
            kv_len: 200,
            nh: 4,
            nkv: 2,
            hd: 256,
            pos: 199,
            mask: AttnMask::SlidingWindow(50),
            dt: DType::F16,
            cache_rows: 208,
            planted_keys: (128..150).collect(),
            clean_rows: 0..1,
            seed: 651,
        },
        PartialMaskCase {
            what: "attnvec_q8kv_hd256 window edge inside 32-key block",
            kernel: "attnvec_q8kv_hd256",
            rows: 1,
            kv_len: 200,
            nh: 4,
            nkv: 2,
            hd: 256,
            pos: 199,
            mask: AttnMask::SlidingWindow(50),
            dt: DType::Q8_0,
            cache_rows: 208,
            planted_keys: (128..150).collect(),
            clean_rows: 0..1,
            seed: 652,
        },
        // Multi-row decode: key 199 is past rows 0..3's causal end (abs = 196..198), inside
        // block ic = 192..224.
        PartialMaskCase {
            what: "attnvec_f16kv_hd256 past-causal rows",
            kernel: "attnvec_f16kv_hd256",
            rows: 4,
            kv_len: 200,
            nh: 4,
            nkv: 2,
            hd: 256,
            pos: 196,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 208,
            planted_keys: vec![199],
            clean_rows: 0..3,
            seed: 653,
        },
        PartialMaskCase {
            what: "attnvec_q8kv_hd256 past-causal rows",
            kernel: "attnvec_q8kv_hd256",
            rows: 4,
            kv_len: 200,
            nh: 4,
            nkv: 2,
            hd: 256,
            pos: 196,
            mask: AttnMask::Causal,
            dt: DType::Q8_0,
            cache_rows: 208,
            planted_keys: vec![199],
            clean_rows: 0..3,
            seed: 654,
        },
        // 8-row flash causal diagonal: tile 1 covers rows 8..16 (abs = 192..199). Key 199 is live
        // for row 15 and masked for rows 8..15 in the same 8-row tile.
        PartialMaskCase {
            what: "attnflash2_f16kv_hd256 8-row causal diagonal",
            kernel: "attnflash2_f16kv_hd256",
            rows: 16,
            kv_len: 200,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 184,
            mask: AttnMask::Causal,
            dt: DType::F16,
            cache_rows: 208,
            planted_keys: vec![199],
            clean_rows: 0..15,
            seed: 655,
        },
        // 8-row flash sliding-window diagonal: tile 1 covers rows 8..16 (abs = 192..199), window
        // 64 gives lo(192) = 129 and lo(193) = 130. Key 129 is live for row 8 and masked for
        // rows 9..15 in the same 8-row tile.
        PartialMaskCase {
            what: "attnflash2_f16kv_hd256 8-row window diagonal",
            kernel: "attnflash2_f16kv_hd256",
            rows: 16,
            kv_len: 200,
            nh: 8,
            nkv: 2,
            hd: 256,
            pos: 184,
            mask: AttnMask::SlidingWindow(64),
            dt: DType::F16,
            cache_rows: 208,
            planted_keys: vec![129],
            clean_rows: 9..16,
            seed: 656,
        },
    ];

    let cpu = CpuBackend::new();
    let mtl = MetalBackend::new().expect("metal backend");
    for c in &cases {
        let mc = MaskedVCase {
            what: c.what,
            kernel: c.kernel,
            not_kernel: "",
            rows: c.rows,
            kv_len: c.kv_len,
            nh: c.nh,
            nkv: c.nkv,
            hd: c.hd,
            pos: c.pos,
            mask: c.mask,
            dt: c.dt,
            cache_rows: c.cache_rows,
            dead: c.planted_keys.clone(),
            seed: c.seed,
        };
        let row_elems = c.nh * c.hd;
        for plant in [f32::INFINITY, f32::NAN] {
            mtl.observe_dispatches(true);
            let got = mc.run_on(&mtl, plant);
            mtl.assert_kernel_dispatched(c.kernel);
            mtl.observe_dispatches(false);
            let want = mc.run_on(&cpu, plant);
            for r in c.clean_rows.clone() {
                let lo = r * row_elems;
                let hi = lo + row_elems;
                for (i, (&w, &m)) in want[lo..hi].iter().zip(&got[lo..hi]).enumerate() {
                    assert!(
                        m.is_finite(),
                        "{}: planted {plant}, row {r} elem {i} = {m} (non-finite under masked V)",
                        c.what
                    );
                    let err = (w - m).abs() / w.abs().max(1.0);
                    assert!(
                        err <= 5e-3,
                        "{}: planted {plant}, row {r} elem {i}: cpu={w} metal={m} rel_err={err}",
                        c.what
                    );
                }
            }
        }
    }
}

// Long-context decode shape (rows=1, kv_len >= 128, hd=128): routes to the VECTOR flash kernel
// (`attnvec_f16kv_hd128`) — 32 simdgroups, 32 KV positions per simdgroup step, log2 merge. The
// kv_len=200 tail lands mid-block, exercising the clamped+masked tail rows.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_long_context_split32_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (1usize, 200usize, 8usize, 2usize, 128usize, 199usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 51))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 52))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 53))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// The 32-way split-KV kernel (`attnsplit32_*`) retained for head sizes without a vec-kernel
// instantiation (hd=96 here): same long-context decode shape as above.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_long_context_split32_hd96_parity() {
    let (rows, kv_len, nh, nkv, hd, pos) = (1usize, 200usize, 8usize, 2usize, 96usize, 199usize);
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 201))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 202))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 203))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// Sliding-window decode at depth through the vector flash kernel: whole leading KV blocks fall
// below the window (the kernel's block-skip), and the window edge lands mid-block.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_vec_sliding_window_parity() {
    let (rows, kv_len, nh, nkv, hd, pos, win) = (
        1usize, 300usize, 8usize, 2usize, 64usize, 299usize, 100usize,
    );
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
        mask: infr_core::graph::AttnMask::SlidingWindow(win),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 211))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 212))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 213))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_sliding_window_parity() {
    let (rows, kv_len, nh, nkv, hd, pos, win) =
        (4usize, 10usize, 4usize, 4usize, 64usize, 2usize, 3usize);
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
        mask: infr_core::graph::AttnMask::SlidingWindow(win),
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 44))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 45))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 46))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

/// LFM3's per-head sigmoid output gate at the 1.7B model's head shape.
#[test]
#[ignore = "requires a Metal GPU"]
fn head_gate_parity() {
    let (rows, nh, hd) = (5usize, 16usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F32));
    let gate = g.input(TensorDesc::new(vec![rows * nh], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows * nh * hd], DType::F32));
    g.push(Op::HeadGate {
        x,
        gate,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 93))),
        (gate, f32_bytes(&rand_f32(rows * nh, 94))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-5);
}

/// `Op::AttnTemp` against an f64 reference of `llm_graph_input_attn_temp`'s factor (not against
/// the CPU), out of place and in place, on every shared case. The device logarithm is MSL's
/// `log`, a few f32 ulps from the reference's f64 one.
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_temp_matches_the_reference_factor() {
    let be = MetalBackend::new().expect("metal");
    for case in infr_testkit::attn_temp_cases() {
        infr_testkit::check_attn_temp(&be, case, f64::ln, 4e-6);
    }
}

// ---- DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`) ----
// Metal's canvas kernels (attention_canvas*/attention_canvas32* in attention.metal, see
// exec/attention.rs's `canvas_lo` routing) checked against the CPU reference — the SAME
// numeric-parity contract every other attention tier in this suite gets. Unlike a bare "doesn't
// return Unsupported" smoke test, this actually exercises the fixed-`[lo, kv_len)`-for-every-row
// math on real hardware whenever one is present (still `#[ignore]`d off CI, like every other GPU
// test here). `lo` here is an arbitrary fixed split (not derived from a real prompt/SWA-window
// pair) — the mask doesn't care, it's just a row-independent bound.

// hd=128: routes to the NSG=32 kernel (attention_canvas32_* — hd <= 128 and the device's
// threadgroup cap fits 1024 threads).
fn canvas_split32_case(test: &str, kernel: &'static str, kv: DType, tol: f32) {
    let (rows, kv_len, nh, nkv, hd, lo) = (32usize, 136usize, 8usize, 2usize, 128usize, 40usize);
    let be = MetalBackend::new().expect("metal backend");
    // A device that cannot take the kernel runs the 8-wide one, which is still compared below.
    let fits = be.kernel_fits(kernel, 1024);
    let cache = |v: &[f32]| {
        if kv == DType::F16 {
            f16_bytes(v)
        } else {
            f32_bytes(v)
        }
    };
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
    let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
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
        mask: infr_core::graph::AttnMask::Canvas { lo },
        // `pos` is unused by Canvas (every row's bound is `[lo, kv_len)` regardless of position)
        // — 0 here matches how the denoise call site sizes it (see `Op::Attention`'s doc).
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 501))),
        (kc, cache(&rand_f32(kv_len * nkv * hd, 502))),
        (vc, cache(&rand_f32(kv_len * nkv * hd, 503))),
    ];
    let out_n = rows * nh * hd;
    let cpu = run(&CpuBackend::new(), &g, &bound, dst, out_n);
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, out_n);
    match fits {
        Ok(()) => be.assert_kernel_dispatched(kernel),
        Err(why) => infr_testkit::not_exercised(test, &why),
    }
    be.observe_dispatches(false);
    assert_close(&cpu, &mtl, tol, kernel);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_canvas_split32_matches_reference() {
    canvas_split32_case(
        "attention_canvas_split32_matches_reference",
        "attention_canvas32_f16kv",
        DType::F16,
        1e-4,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_canvas_split32_f32_matches_reference() {
    canvas_split32_case(
        "attention_canvas_split32_f32_matches_reference",
        "attention_canvas32_f32",
        DType::F32,
        1e-4,
    );
}

// hd=256 (gemma-shaped): hd > 128 excludes the NSG=32 kernel — routes to attention_canvas_f16kv
// (NSG=8, MAXHD=256) instead.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_canvas_split8_hd256_matches_reference() {
    let (rows, kv_len, nh, nkv, hd, lo) = (17usize, 200usize, 4usize, 1usize, 256usize, 60usize);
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
        mask: infr_core::graph::AttnMask::Canvas { lo },
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 511))),
        (kc, f16_bytes(&rand_f32(kv_len * nkv * hd, 512))),
        (vc, f16_bytes(&rand_f32(kv_len * nkv * hd, 513))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 5e-3);
}

/// One bidirectional `head_dim = 256` case for [`attention_canvas_flash2_hd256_matches_reference`].
struct CanvasFlashCase {
    what: &'static str,
    rows: usize,
    nh: usize,
    nkv: usize,
    pos: usize,
    kv_len: usize,
    /// Rows the K/V caches hold (at least `kv_len`).
    cache_rows: usize,
    mask: AttnMask,
    with_sinks: bool,
    /// The kernel the routing must pick.
    kernel: &'static str,
    seed: u64,
}

/// Bidirectional `head_dim = 256` attention (DiffusionGemma's sliding-window canvas layers) on the
/// cooperative flash kernel `attnflash2_canvas_f16kv_hd256`, for every bidirectional mask, with
/// and without sinks: one row and many, partial last query tiles, `kv_len` off the 8- and 64-row
/// block sizes, windows that start mid-block, and interior blocks. Q is rounded to f16 before
/// binding, so the kernel's f16 cast of it is exact and the result must match the CPU reference
/// as tightly as the split kernels do. A cache without the rows the kernel's 8-row K fragments
/// read past `kv_len` falls back to the split kernel.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_canvas_flash2_hd256_matches_reference() {
    const FLASH: &str = "attnflash2_canvas_f16kv_hd256";
    const SPLIT: &str = "attention_canvas_f16kv";
    let case = |what, rows, nh, nkv, pos, kv_len, cache_rows, mask, with_sinks, kernel, seed| {
        CanvasFlashCase {
            what,
            rows,
            nh,
            nkv,
            pos,
            kv_len,
            cache_rows,
            mask,
            with_sinks,
            kernel,
            seed,
        }
    };
    let alibi = AttnMask::BidirectionalAlibi {
        max_bias_bits: 8.0f32.to_bits(),
    };
    let cases = [
        case(
            "canvas, DiffusionGemma shape (128 rows, kv_len 135)",
            128,
            16,
            8,
            7,
            135,
            144,
            AttnMask::Canvas { lo: 40 },
            false,
            FLASH,
            820u64,
        ),
        case(
            "canvas, partial last tile, kv_len 200",
            17,
            8,
            2,
            0,
            200,
            208,
            AttnMask::Canvas { lo: 0 },
            false,
            FLASH,
            823,
        ),
        case(
            "canvas, interior blocks, kv_len 301",
            16,
            8,
            2,
            0,
            301,
            304,
            AttnMask::Canvas { lo: 3 },
            false,
            FLASH,
            826,
        ),
        case(
            "canvas, one row, sinks",
            1,
            128,
            8,
            0,
            70,
            72,
            AttnMask::Canvas { lo: 5 },
            true,
            FLASH,
            829,
        ),
        case(
            "bidirectional swa 50, windows start mid-block",
            100,
            2,
            1,
            13,
            113,
            120,
            AttnMask::BidirectionalSwa(50),
            false,
            FLASH,
            832,
        ),
        case(
            "bidirectional swa 50, sinks",
            24,
            8,
            4,
            40,
            150,
            152,
            AttnMask::BidirectionalSwa(50),
            true,
            FLASH,
            835,
        ),
        case(
            "bidirectional left window 37",
            9,
            16,
            2,
            60,
            150,
            152,
            AttnMask::BidirectionalLeftWindow(37),
            false,
            FLASH,
            838,
        ),
        case(
            "bidirectional alibi, sinks",
            12,
            16,
            16,
            0,
            77,
            80,
            alibi,
            true,
            FLASH,
            841,
        ),
        case(
            "canvas floor at kv_len, sinks: every row is empty",
            16,
            8,
            2,
            0,
            80,
            80,
            AttnMask::Canvas { lo: 80 },
            true,
            FLASH,
            847,
        ),
        case(
            "canvas, cache without the rows past kv_len",
            128,
            16,
            8,
            7,
            135,
            135,
            AttnMask::Canvas { lo: 40 },
            false,
            SPLIT,
            844,
        ),
    ];
    let hd = 256usize;
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let fits = be.kernel_fits(FLASH, 128);
    for c in cases {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![c.rows, c.nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![c.cache_rows, c.nkv, hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![c.cache_rows, c.nkv, hd], DType::F16));
        let sk = c
            .with_sinks
            .then(|| g.weight(TensorDesc::new(vec![c.nh], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![c.rows, c.nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: c.rows as u32,
            kv_len: c.kv_len as u32,
            n_head: c.nh as u32,
            n_kv: c.nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: c.mask,
            pos: c.pos as u32,
            sinks: sk,
            key_bias: None,
            comp: None,
        });
        let q_f16: Vec<f32> = rand_f32(c.rows * c.nh * hd, c.seed)
            .into_iter()
            .map(|x| half::f16::from_f32(x).to_f32())
            .collect();
        let cache_n = c.cache_rows * c.nkv * hd;
        let mut bound = vec![
            (q, f32_bytes(&q_f16)),
            (kc, f16_bytes(&rand_f32(cache_n, c.seed + 1))),
            (vc, f16_bytes(&rand_f32(cache_n, c.seed + 2))),
        ];
        if let Some(sk_id) = sk {
            let sinks: Vec<f32> = (0..c.nh).map(|h| [1.5, -2.0, 0.5, 3.0][h % 4]).collect();
            bound.push((sk_id, f32_bytes(&sinks)));
        }
        let out_n = c.rows * c.nh * hd;
        let want = run(&cpu, &g, &bound, dst, out_n);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, out_n);
        match (&fits, c.kernel) {
            (Err(why), FLASH) => infr_testkit::not_exercised(
                "attention_canvas_flash2_hd256_matches_reference",
                &format!("{}: {why}", c.what),
            ),
            _ => be.assert_kernel_dispatched(c.kernel),
        }
        be.observe_dispatches(false);
        assert_close(&want, &got, 1e-4, c.what);
    }
}

/// `Op::Attention { sinks }` — deepseek4's `attn_sinks`. Two regimes: a DOMINANT sink (which
/// suppresses every real key, so an implementation that left the sink out of the denominator would
/// return the sink-free output) and a NEGLIGIBLE one (which must leave the output alone). The
/// sink-free run is taken on the same graph shape so the comparison isolates the sink.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_sinks_parity() {
    let (rows, nh, nkv, hd) = (4usize, 4usize, 2usize, 64usize);
    let kv_len = rows;
    let n_out = rows * nh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let qi = rand_f32(n_out, 4244);
    let ki = rand_f32(kv_len * nkv * hd, 4245);
    let vi = rand_f32(kv_len * nkv * hd, 4246);

    let build = |with_sinks: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let sk = g.weight(TensorDesc::new(vec![nh], DType::F32));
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
            scale,
            mask: infr_core::graph::AttnMask::Causal,
            pos: 0,
            sinks: with_sinks.then_some(sk),
            key_bias: None,
            comp: None,
        });
        (g, q, kc, vc, sk, dst)
    };
    let bind = |q, kc, vc, sk, sinks: Option<&[f32]>| {
        let mut b = vec![
            (q, f32_bytes(&qi)),
            (kc, f32_bytes(&ki)),
            (vc, f32_bytes(&vi)),
        ];
        if let Some(s) = sinks {
            b.push((sk, f32_bytes(s)));
        }
        b
    };

    let dominant = vec![18.0f32; nh];
    let negligible = vec![-18.0f32; nh];
    for sinks in [&dominant, &negligible] {
        let (g, q, kc, vc, sk, dst) = build(true);
        assert_parity(&g, &bind(q, kc, vc, sk, Some(sinks)), dst, n_out, 1e-4);
    }

    // The dominant sink must actually change the answer, or the test above compares two runs that
    // both ignored it.
    let mtl_be = MetalBackend::new().expect("metal backend");
    let (gs, q, kc, vc, sk, dst) = build(true);
    let with = run(
        &mtl_be,
        &gs,
        &bind(q, kc, vc, sk, Some(&dominant)),
        dst,
        n_out,
    );
    let (gn, q, kc, vc, sk, dst) = build(false);
    let without = run(&mtl_be, &gn, &bind(q, kc, vc, sk, None), dst, n_out);
    let gap = with
        .iter()
        .zip(&without)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, infr_testkit::nan_max);
    assert!(
        gap > 0.05,
        "metal: a sink 18 above every score changed nothing (gap={gap:e}) — it never reached the \
         denominator"
    );
}

/// `Op::Attention { key_bias }` — DeepSeek V4 CSA's top-k score mask, alone AND combined with
/// `sinks` on the SAME op (CSA's actual shape, and the one a two-kernel design would silently get
/// wrong — see `attention_key_bias_matches_f64_reference_and_combines_with_sinks` in
/// `infr-llama`'s `seam_op_parity/attention.rs`, which pins the semantics against an f64 reference;
/// this one only asks whether Metal reproduces the CPU oracle). A `-inf` row on one key must
/// reproduce the same output as dropping that key from the cache outright, matching `key_bias`'s
/// doc.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_key_bias_parity() {
    let (rows, nh, nkv, hd) = (4usize, 4usize, 2usize, 64usize);
    let kv_len = rows;
    let n_out = rows * nh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let qi = rand_f32(n_out, 5244);
    let ki = rand_f32(kv_len * nkv * hd, 5245);
    let vi = rand_f32(kv_len * nkv * hd, 5246);
    // Distinct per-(row, key) bias, moderate magnitude — enough to move the answer without
    // overflowing anything.
    let bias = rand_f32(rows * kv_len, 5247)
        .iter()
        .map(|v| v * 6.0)
        .collect::<Vec<f32>>();
    let sinks = vec![3.0f32, -3.0, 1.5, -1.5];

    let build = |with_bias: bool, with_sinks: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let kb = with_bias.then(|| g.input(TensorDesc::new(vec![rows, kv_len], DType::F32)));
        let sk = g.weight(TensorDesc::new(vec![nh], DType::F32));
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
            scale,
            mask: infr_core::graph::AttnMask::Causal,
            pos: 0,
            sinks: with_sinks.then_some(sk),
            key_bias: kb,
            comp: None,
        });
        (g, q, kc, vc, kb, sk, dst)
    };
    let bind = |q, kc, vc, kb: Option<TensorId>, sk, with_sinks: bool| {
        let mut b = vec![
            (q, f32_bytes(&qi)),
            (kc, f32_bytes(&ki)),
            (vc, f32_bytes(&vi)),
        ];
        if let Some(id) = kb {
            b.push((id, f32_bytes(&bias)));
        }
        if with_sinks {
            b.push((sk, f32_bytes(&sinks)));
        }
        b
    };

    for (with_bias, with_sinks) in [(true, false), (false, true), (true, true)] {
        let (g, q, kc, vc, kb, sk, dst) = build(with_bias, with_sinks);
        assert_parity(&g, &bind(q, kc, vc, kb, sk, with_sinks), dst, n_out, 1e-4);
    }

    // The bias must actually change the answer — otherwise the parity check above compares two
    // runs that both ignored it.
    let mtl_be = MetalBackend::new().expect("metal backend");
    let (gb, q, kc, vc, kb, sk, dst) = build(true, false);
    let with_bias = run(&mtl_be, &gb, &bind(q, kc, vc, kb, sk, false), dst, n_out);
    let (gn, q, kc, vc, kb, sk, dst) = build(false, false);
    let without_bias = run(&mtl_be, &gn, &bind(q, kc, vc, kb, sk, false), dst, n_out);
    let gap = with_bias
        .iter()
        .zip(&without_bias)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, infr_testkit::nan_max);
    assert!(
        gap > 0.05,
        "metal: key_bias changed nothing (gap={gap:e}) — it never reached the score"
    );
}

/// A `-inf` bias row is equivalent to the masked key not being in the cache at all — same
/// equivalence `attention_key_bias_removes_the_masked_keys` checks on CPU/Vulkan, here against the
/// CPU oracle instead of an f64 reference. Single query row placed at the last position of its own
/// cache (`pos = kv_len - 1`), so ordinary `Causal` attends the whole cache.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_key_bias_removes_the_masked_keys_parity() {
    let (nh, nkv, hd) = (4usize, 2usize, 32usize);
    let scale = 1.0 / (hd as f32).sqrt();
    // Key 1 — the one the mask removes — is scaled up so it dominates the softmax.
    let keys: Vec<Vec<f32>> = (0..3)
        .map(|j| {
            let s = if j == 1 { 4.0 } else { 1.0 };
            rand_f32(nkv * hd, 6250 + j as u64)
                .iter()
                .map(|v| v * s)
                .collect()
        })
        .collect();
    let vals: Vec<Vec<f32>> = (0..3)
        .map(|j| rand_f32(nkv * hd, 6260 + j as u64))
        .collect();
    let qv = rand_f32(nh * hd, 6270);

    let run_case = |be: &dyn Backend,
                    cache_keys: &[Vec<f32>],
                    cache_vals: &[Vec<f32>],
                    bias: Option<&[f32]>|
     -> Vec<f32> {
        let kv_len = cache_keys.len();
        let n_out = nh * hd;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
        let kb = bias.map(|_| g.input(TensorDesc::new(vec![kv_len], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![nh, hd], DType::F32));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: infr_core::graph::AttnMask::Causal,
            pos: (kv_len - 1) as u32,
            sinks: None,
            key_bias: kb,
            comp: None,
        });
        let mut b = vec![
            (q, f32_bytes(&qv)),
            (kc, f32_bytes(&cache_keys.concat())),
            (vc, f32_bytes(&cache_vals.concat())),
        ];
        if let (Some(id), Some(bv)) = (kb, bias) {
            b.push((id, f32_bytes(bv)));
        }
        run(be, &g, &b, dst, n_out)
    };

    let ninf = f32::NEG_INFINITY;
    let mtl_be = MetalBackend::new().expect("metal backend");

    // Every key in turn, and `masked_j == 0` is the one this backend can actually fail. Metal's
    // attention is the ONLINE formulation — a running max seeded at `-INFINITY` — so an all-`-inf`
    // prefix makes `exp(m - mnew)` compute `exp(-inf - -inf)`, i.e. NaN, poisoning the row's
    // accumulators even after a selected key arrives. The CPU arm takes the row max in a separate
    // pass and Vulkan seeds its per-tile max at a finite `-3.0e38`, so neither can reproduce it;
    // this test is the only place it is observable.
    for masked_j in 0..3usize {
        let bias3: Vec<f32> = (0..3)
            .map(|j| if j == masked_j { ninf } else { 0.0 })
            .collect();
        let kept: Vec<usize> = (0..3).filter(|&j| j != masked_j).collect();
        let kept_keys: Vec<Vec<f32>> = kept.iter().map(|&j| keys[j].clone()).collect();
        let kept_vals: Vec<Vec<f32>> = kept.iter().map(|&j| vals[j].clone()).collect();

        let masked = run_case(&mtl_be, &keys, &vals, Some(&bias3));
        assert!(
            masked.iter().all(|v| v.is_finite()),
            "metal: masking key {masked_j} produced a non-finite output — the running-max softmax \
             hit `exp(-inf - -inf)` on an all-masked prefix\n  got={masked:?}"
        );
        let subset = run_case(&mtl_be, &kept_keys, &kept_vals, None);
        assert_close(
            &subset,
            &masked,
            1e-4,
            &format!("metal key_bias masked-vs-subset (j={masked_j})"),
        );

        let unmasked = run_case(&mtl_be, &keys, &vals, None);
        let gap = masked
            .iter()
            .zip(&unmasked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, infr_testkit::nan_max);
        assert!(
            gap > 0.05,
            "metal: masking key {masked_j} changed nothing — key_bias is not reaching the kernel \
             (gap={gap:e})"
        );
    }
}

/// A `QkNormRope → WriteKv` pair fused into the f16 K cache (`kv_write` fusion) feeds a causal
/// prefill attention: the fused kernel writes rows `pos..pos+rows`, the standalone WriteKv is
/// skipped, and the attention output matches the CPU's unfused graph.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_reads_fused_kv_write_parity() {
    let (rows, pos, nh, nkv, hd) = (3usize, 2usize, 8usize, 2usize, 64usize);
    let kv_len = pos + rows;
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kx = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F32));
    let vx = g.input(TensorDesc::new(vec![rows, nkv, hd], DType::F32));
    let knw = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![rows], DType::I32));
    let k16 = g.internal(TensorDesc::new(vec![rows, nkv * hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::QkNormRope {
        x: kx,
        weight: knw,
        positions,
        dst: k16,
        rows: rows as u32,
        n_head: nkv as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::WriteKv {
        src: k16,
        cache: kc,
        rows: rows as u32,
        row_stride: (nkv * hd) as u32,
        pos: pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vx,
        cache: vc,
        rows: rows as u32,
        row_stride: (nkv * hd) as u32,
        pos: pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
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
        mask: infr_core::graph::AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let posv: Vec<i32> = (0..rows as i32).map(|i| pos as i32 + i).collect();
    let zero_cache = f16_bytes(&vec![0f32; kv_len * nkv * hd]);
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, 81))),
        (kx, f32_bytes(&rand_f32(rows * nkv * hd, 82))),
        (vx, f32_bytes(&rand_f32(rows * nkv * hd, 83))),
        (knw, f32_bytes(&rand_f32(hd, 84))),
        (positions, i32_bytes(&posv)),
        (kc, zero_cache.clone()),
        (vc, zero_cache),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 2e-3);
}

// ---- head_dim = 512 (Gemma 4 / DiffusionGemma global layers, DeepSeek V4 / V4.1) ----

/// Causal `head_dim = 512` across decode (8-way split-KV `attnsplit_hd512_*` on both F16 and F32
/// caches), wide short prefill (plain `attention_f16kv` with `MAX_DPL = 16`), and wide long
/// prefill (`attnsplit_hd512_f16kv`).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_causal_hd512_decode_and_prefill_parity() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let cases = [
        // Decode (rows=1, kv_len=200): routes to attnsplit_hd512_f16kv.
        (
            "hd512 decode f16",
            1usize,
            200usize,
            8usize,
            2usize,
            199usize,
            DType::F16,
            "attnsplit_hd512_f16kv",
            701u64,
        ),
        // Decode over F32 cache: routes to attnsplit_hd512_f32.
        (
            "hd512 decode f32",
            1,
            200,
            8,
            2,
            199,
            DType::F32,
            "attnsplit_hd512_f32",
            704,
        ),
        // Wide short prefill (rows*nh = 128, kv_len < 128): routes to plain attention_f16kv.
        (
            "hd512 wide short prefill f16",
            16,
            24,
            8,
            2,
            8,
            DType::F16,
            "attention_f16kv",
            707,
        ),
        // Wide long prefill (rows*nh = 128, kv_len >= 128): routes to attnsplit_hd512_f16kv.
        (
            "hd512 wide long prefill f16",
            16,
            136,
            8,
            2,
            120,
            DType::F16,
            "attnsplit_hd512_f16kv",
            710,
        ),
    ];
    for (what, rows, kv_len, nh, nkv, pos, kv, expected_kern, seed) in cases {
        let hd = 512usize;
        let cache = |v: &[f32]| {
            if kv == DType::F16 {
                f16_bytes(v)
            } else {
                f32_bytes(v)
            }
        };
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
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
            (kc, cache(&rand_f32(kv_len * nkv * hd, seed + 1))),
            (vc, cache(&rand_f32(kv_len * nkv * hd, seed + 2))),
        ];
        let out_n = rows * nh * hd;
        let want = run(&cpu, &g, &bound, dst, out_n);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, out_n);
        be.assert_kernel_dispatched(expected_kern);
        be.observe_dispatches(false);
        assert_close(&want, &got, 1e-4, what);
    }
}

/// Bidirectional `head_dim = 512` (`AttnMask::Canvas` — DiffusionGemma's global layers — over F16
/// and F32 caches, plus `BidirectionalSwa`, `BidirectionalAlibi`, `BidirectionalLeftWindow`, and
/// per-head sinks): routes `rows < 4`, `kv_len < 512`, and F32 caches to
/// `attention_canvas_hd512_*`, and `rows >= 4 && kv_len >= 512` on F16 caches (including exact
/// tiles `rows = 4` and partial tails `rows = 10, 17`) to the 4-query-row tiled
/// `attention_canvas_hd512_q4_f16kv`, matching the CPU reference.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_bidir_hd512_matches_reference() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let cases = [
        (
            "hd512 canvas f16 rows=1 kv_len=136",
            1usize,
            136usize,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_f16kv",
            720u64,
        ),
        (
            "hd512 canvas f16 rows=4 kv_len=136 stays on 8-split",
            4,
            136,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_f16kv",
            721,
        ),
        (
            "hd512 canvas f16 rows=17 kv_len=136 stays on 8-split",
            17,
            136,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_f16kv",
            722,
        ),
        (
            "hd512 canvas f16 rows=1 kv_len=512",
            1,
            512,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_f16kv",
            723,
        ),
        (
            "hd512 canvas f16 rows=4 kv_len=512",
            4,
            512,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            724,
        ),
        (
            "hd512 canvas f16 rows=10 tail kv_len=520",
            10,
            520,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            725,
        ),
        (
            "hd512 canvas f16 rows=17 kv_len=520",
            17,
            520,
            AttnMask::Canvas { lo: 40 },
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            726,
        ),
        (
            "hd512 canvas f32 rows=17 kv_len=512",
            17,
            512,
            AttnMask::Canvas { lo: 40 },
            DType::F32,
            false,
            "attention_canvas_hd512_f32",
            727,
        ),
        (
            "hd512 bidir swa f16 rows=1 kv_len=512",
            1,
            512,
            AttnMask::BidirectionalSwa(32),
            DType::F16,
            false,
            "attention_canvas_hd512_f16kv",
            728,
        ),
        (
            "hd512 bidir swa f16 rows=4 kv_len=512",
            4,
            512,
            AttnMask::BidirectionalSwa(32),
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            729,
        ),
        (
            "hd512 bidir swa f16 rows=10 tail kv_len=520",
            10,
            520,
            AttnMask::BidirectionalSwa(32),
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            730,
        ),
        (
            "hd512 bidir swa f16 rows=17 kv_len=520",
            17,
            520,
            AttnMask::BidirectionalSwa(32),
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            731,
        ),
        (
            "hd512 bidir alibi+sinks f16 rows=10 kv_len=512",
            10,
            512,
            AttnMask::BidirectionalAlibi {
                max_bias_bits: 8.0f32.to_bits(),
            },
            DType::F16,
            true,
            "attention_canvas_hd512_q4_f16kv",
            732,
        ),
        (
            "hd512 bidir left window f16 rows=10 kv_len=512",
            10,
            512,
            AttnMask::BidirectionalLeftWindow(48),
            DType::F16,
            false,
            "attention_canvas_hd512_q4_f16kv",
            733,
        ),
    ];
    let (nh, nkv, hd) = (4usize, 1usize, 512usize);
    for (what, rows, kv_len, mask, kv, with_sinks, expected_kern, seed) in cases {
        let cache = |v: &[f32]| {
            if kv == DType::F16 {
                f16_bytes(v)
            } else {
                f32_bytes(v)
            }
        };
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
        let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], kv));
        let sk = with_sinks.then(|| g.weight(TensorDesc::new(vec![nh], DType::F32)));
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
            mask,
            pos: 0,
            sinks: sk,
            key_bias: None,
            comp: None,
        });
        let mut bound = vec![
            (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
            (kc, cache(&rand_f32(kv_len * nkv * hd, seed + 1))),
            (vc, cache(&rand_f32(kv_len * nkv * hd, seed + 2))),
        ];
        if let Some(sk_id) = sk {
            bound.push((sk_id, f32_bytes(&[1.5, -2.0, 0.5, 3.0])));
        }
        let out_n = rows * nh * hd;
        let want = run(&cpu, &g, &bound, dst, out_n);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, out_n);
        be.assert_kernel_dispatched(expected_kern);
        be.observe_dispatches(false);
        assert_close(&want, &got, 1e-4, what);
    }
}

/// `head_dim > 512` is still cleanly refused with `Error::Unsupported` on both causal and
/// bidirectional attention (shader `MAX_HD` / `MAXHD` cap is 512).
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_hd_above_512_is_refused() {
    let be = MetalBackend::new().expect("metal backend");
    for (what, mask) in [
        ("causal", AttnMask::Causal),
        ("canvas", AttnMask::Canvas { lo: 0 }),
    ] {
        let (rows, kv_len, nh, nkv, hd) = (2usize, 4usize, 2usize, 1usize, 544usize);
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
            mask,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let q_buf = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let k_buf = be
            .alloc(kv_len * nkv * hd * 2, BufferUsage::Activations)
            .unwrap();
        let v_buf = be
            .alloc(kv_len * nkv * hd * 2, BufferUsage::Activations)
            .unwrap();
        let d_buf = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let mut binds = Bindings::new();
        binds.bind(q, q_buf.as_ref());
        binds.bind(kc, k_buf.as_ref());
        binds.bind(vc, v_buf.as_ref());
        binds.bind(dst, d_buf.as_ref());
        let plan = be.compile(&g).unwrap();
        let err = be
            .execute(plan.as_ref(), &binds)
            .expect_err(&format!("{what}: hd=544 must be refused"));
        assert!(
            matches!(err, infr_core::Error::Unsupported(_)),
            "{what}: expected Error::Unsupported, got {err:?}"
        );
    }
}

/// Deep-tail precision and large-V interior MMA overflow checks for `2^15`-scaled `half` P in
/// cooperative `attnflash2` (`hd = 64` register-O path and `hd = 128` threadgroup-O path):
///
/// 1. **32,768-key long tail at ~17.5 nats:** one dominant key at `j = 0` (`V = 0`) and 32,767
///    tail keys (`V = +1`). Unscaled `half` drops every tail key below `2^-25` to `0`, losing
///    `~8.22e-4` of `O`. With `2^15` scaling (`FLASH2_P_EXP_BIAS = 15.0f`), each tail weight is
///    `~8.22e-4` in normal `half`, so the tolerance `5e-5` cleanly separates scaled from unscaled.
/// 2. **`|V| = 8.0` on an interior block (`ic = 0`):** `32768 * 8 = 262144 > 65504`, so if
///    `half8x8 * half8x8 -> float8x8` formed products in `half` instead of `f32`, the output would
///    overflow to `inf`/`NaN`.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_flash2_deep_tail_and_large_v_parity() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    // rows > 16 keeps kv_len = 32768 on attnflash2_f16kv_hd* rather than attnflash2_gqa_f16kv_hd*.
    let (rows, nh, nkv) = (17usize, 8usize, 1usize);
    let run_case = |hd: usize, kernel: &str, kv_len: usize, dom_k: f32, v0: f32, v_tail: f32| {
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
            pos: (kv_len - rows) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let mut q_data = vec![0.0f32; rows * nh * hd];
        for r in 0..rows * nh {
            q_data[r * hd] = 1.0;
        }
        let mut k_data = vec![0.0f32; kv_len * nkv * hd];
        k_data[0] = dom_k;
        let mut v_data = vec![v_tail; kv_len * nkv * hd];
        v_data[..hd].fill(v0);
        let bound = vec![
            (q, f32_bytes(&q_data)),
            (kc, f16_bytes(&k_data)),
            (vc, f16_bytes(&v_data)),
        ];
        let want = run(&cpu, &g, &bound, dst, rows * nh * hd);
        be.observe_dispatches(true);
        let got = run(&be, &g, &bound, dst, rows * nh * hd);
        be.assert_kernel_dispatched(kernel);
        be.observe_dispatches(false);
        (want, got)
    };
    for (hd, kernel, dom_k_tail, dom_k_large) in [
        (64usize, "attnflash2_f16kv_hd64", 140.0f32, 8.0f32),
        (128usize, "attnflash2_f16kv_hd128", 198.0f32, 11.0f32),
    ] {
        let (want, got) = run_case(hd, kernel, 32768, dom_k_tail, 0.0, 1.0);
        let max_err = want
            .iter()
            .zip(&got)
            .map(|(&w, &m)| {
                assert!(m.is_finite(), "tail hd={hd}: non-finite metal output {m}");
                (w - m).abs()
            })
            .fold(0.0f32, f32::max);
        eprintln!("attention_flash2_deep_tail hd={hd} max_err={max_err:.6e}");
        assert!(max_err <= 5e-5, "tail hd={hd}: {max_err:.6e} > 5e-5");

        let (want, got) = run_case(hd, kernel, 256, dom_k_large, 8.0, -4.0);
        let max_rel = want
            .iter()
            .zip(&got)
            .map(|(&w, &m)| {
                assert!(m.is_finite(), "large_v hd={hd}: non-finite output {m}");
                (w - m).abs() / w.abs().max(1.0)
            })
            .fold(0.0f32, f32::max);
        eprintln!("attention_flash2_large_v hd={hd} max_rel={max_rel:.6e}");
        assert!(max_rel <= 1e-4, "large_v hd={hd}: {max_rel:.6e} > 1e-4");
    }
}
