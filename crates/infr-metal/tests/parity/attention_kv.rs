//! The KV-cache writes and attention over a quantized KV cache.

use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_f16_parity() {
    // WriteKv casts f32 rows into an f16 cache at row `pos`. Both backends must produce identical
    // f16 bytes.
    let (rows, row_stride, max_ctx, pos) = (2usize, 256usize, 8usize, 3usize);
    let cache_elems = max_ctx * row_stride;
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![rows, row_stride], DType::F32));
    let cache = g.input(TensorDesc::new(vec![cache_elems], DType::F16));
    g.push(Op::WriteKv {
        src,
        cache,
        rows: rows as u32,
        row_stride: row_stride as u32,
        pos: pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let bound = vec![
        (src, f32_bytes(&rand_f32(rows * row_stride, 40))),
        (cache, vec![0u8; cache_elems * 2]),
    ];
    let cpu = run_readback(&CpuBackend::new(), &g, &bound, cache, cache_elems * 2);
    let mtl = run_readback(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &bound,
        cache,
        cache_elems * 2,
    );
    assert_eq!(cpu, mtl, "WriteKv f16 cache bytes must be identical");
}

fn f16_vals(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_bits(u16::from_le_bytes(*c)).to_f32())
        .collect()
}

/// Rope/QkNormRope → WriteKv fusion (`kernels` fusion): the rope kernel writes the f16 K cache
/// row directly, the standalone WriteKv is not dispatched, and the cache matches the CPU's unfused
/// write.
fn kv_write_fusion_case(qk_norm: bool, rows: usize, pos: usize, seed: u64) {
    let (nh, hd) = (2usize, 64usize);
    let cache_rows = 16usize;
    let row_stride = nh * hd;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, row_stride], DType::F32));
    let positions = g.input(TensorDesc::new(vec![rows], DType::I32));
    let k16 = g.internal(TensorDesc::new(vec![rows, row_stride], DType::F16));
    let cache = g.input(TensorDesc::new(vec![cache_rows * row_stride], DType::F16));
    let weight = qk_norm.then(|| g.weight(TensorDesc::new(vec![hd], DType::F32)));
    if qk_norm {
        g.push(Op::QkNormRope {
            x,
            weight: weight.expect("qk_norm weight"),
            positions,
            dst: k16,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
    } else {
        g.push(Op::Rope {
            x,
            positions,
            dst: k16,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        });
    }
    g.push(Op::WriteKv {
        src: k16,
        cache,
        rows: rows as u32,
        row_stride: row_stride as u32,
        pos: pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let posv: Vec<i32> = (0..rows as i32).map(|i| pos as i32 + i).collect();
    let mut bound = vec![
        (x, f32_bytes(&rand_f32(rows * row_stride, seed))),
        (positions, i32_bytes(&posv)),
        (cache, f16_bytes(&vec![0.25f32; cache_rows * row_stride])),
    ];
    if let Some(w) = weight {
        bound.push((w, f32_bytes(&rand_f32(hd, seed + 1))));
    }
    let cache_bytes = cache_rows * row_stride * 2;
    let cpu = run_readback(&CpuBackend::new(), &g, &bound, cache, cache_bytes);
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run_readback(&be, &g, &bound, cache, cache_bytes);
    let names = be.dispatched_kernel_names();
    be.observe_dispatches(false);
    if qk_norm {
        assert!(
            names
                .iter()
                .any(|n| *n == "qknormrope_f32" || *n == "qknormrope_wide_f32"),
            "the fused qk-norm rope kernel did not run: {names:?}"
        );
    } else {
        assert!(
            names.contains(&"rope_f32"),
            "the fused rope kernel did not run: {names:?}"
        );
    }
    assert!(
        !names.iter().any(|n| n.starts_with("writekv")),
        "a fused pair still dispatched standalone WriteKv: {names:?}"
    );
    let what = format!("fused kv write qk_norm={qk_norm} rows={rows}");
    assert_close(&f16_vals(&cpu), &f16_vals(&mtl), 2e-3, &what);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn qknormrope_kv_write_fusion_parity() {
    for rows in [1usize, 3, 5] {
        kv_write_fusion_case(true, rows, 2, 70 + rows as u64);
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rope_kv_write_fusion_parity() {
    for rows in [1usize, 5] {
        kv_write_fusion_case(false, rows, 2, 90 + rows as u64);
    }
}

// Q8_0 KV cache (INFR_KV_TYPE_K/V=q8_0): the quantization on write must be BYTE-identical
// between the CPU reference and the Metal kernel (d = amax/127 as f16, q = rint(x/d)).
#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_q8_parity() {
    let (rows, row_stride, max_ctx, pos) = (2usize, 256usize, 8usize, 3usize);
    let cache_bytes = max_ctx * row_stride / 32 * 34;
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![rows, row_stride], DType::F32));
    let cache = g.input(TensorDesc::new(vec![max_ctx * row_stride], DType::Q8_0));
    g.push(Op::WriteKv {
        src,
        cache,
        rows: rows as u32,
        row_stride: row_stride as u32,
        pos: pos as u32,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    let bound = vec![
        (src, f32_bytes(&rand_f32(rows * row_stride, 44))),
        (cache, vec![0u8; cache_bytes]),
    ];
    let cpu = run_readback(&CpuBackend::new(), &g, &bound, cache, cache_bytes);
    let mtl = run_readback(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &bound,
        cache,
        cache_bytes,
    );
    assert_eq!(cpu, mtl, "WriteKv q8 cache bytes must be identical");
}

// Attention over a Q8_0 cache: WriteKv quantizes, Attention dequantizes on read. Both routes:
// the scalar fallback (prefill shape) and the rows==1 vector kernel (decode at depth).
fn q8_attention_test(rows: usize, kv_len: usize, hd: usize, pos: usize, tol: f32, seed: u64) {
    let (nh, nkv) = (8usize, 2usize);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::Q8_0));
    let vc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::Q8_0));
    let ksrc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
    let vsrc = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let row = (nkv * hd) as u32;
    g.push(Op::WriteKv {
        src: ksrc,
        cache: kc,
        rows: kv_len as u32,
        row_stride: row,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vsrc,
        cache: vc,
        rows: kv_len as u32,
        row_stride: row,
        pos: 0,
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
    let nkv_elems = kv_len * nkv * hd;
    let bound = vec![
        (q, f32_bytes(&rand_f32(rows * nh * hd, seed))),
        (kc, vec![0u8; nkv_elems / 32 * 34]),
        (vc, vec![0u8; nkv_elems / 32 * 34]),
        (ksrc, f32_bytes(&rand_f32(nkv_elems, seed + 1))),
        (vsrc, f32_bytes(&rand_f32(nkv_elems, seed + 2))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, tol);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_q8_scalar_parity() {
    q8_attention_test(3, 6, 64, 3, 1e-4, 240);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attention_q8_vec_parity() {
    q8_attention_test(1, 200, 128, 199, 1e-4, 250);
}

// Wide q8 launch: routes to the cooperative q8 flash (dequant-staged KV tiles). Q rounds to f16
// on this path (the flash trade), hence the flash-class tolerance.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_q8_flash_parity() {
    q8_attention_test(17, 136, 128, 119, 5e-3, 260);
}

// hd=256 q8 decode (gemma + a q8_0 KV cache): the NSG=16 q8 vector instantiation.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_q8_vec_hd256_parity() {
    q8_attention_test(1, 200, 256, 199, 1e-4, 270);
}

// ── Decoupled quant KV (mainline block quants q4_0/q4_1/q5_0/q5_1/iq4_nl, dense bf16, TurboQuant
// turbo2/3/4, dense f32). WriteKv quantizes into the compact cache; Attention expands each
// quantized/bf16 side into a transient f16 scratch (f32 reads natively via attention_f32) and runs
// the standard f16 attention over it — the ported Vulkan dequant→f16 prepass. Parity is against the
// CPU oracle, which dequants to f32 and runs f32 SDPA; the tolerances cover the extra f16-scratch
// attention rounding (looser than the q8 native-read path, which accumulates in float). Each
// quantize/dequant kernel is a bit-for-bit port of the CPU reference so only the attention
// precision differs, not the stored quant values. K stays f16 in the common decoupled shape
// (high-precision K, quantized V — llama's guidance); coupled quant/quant is also covered.

/// KV cache sizing — the SEAM's sizer, not a local restatement of it, so a cache this suite
/// allocates is exactly the cache the runner would (this used to be a hand-copied table that had
/// already lost the Q8_0 arm).
use infr_core::budget::kv_fmt_bytes as kv_bytes;

/// Heads in the quant-KV attention cases: `KVQ_NKV` KV heads, each shared by a group of query
/// heads.
const KVQ_NH: usize = 8;
const KVQ_NKV: usize = 2;

/// A quant-KV attention graph over `q` (`[rows, KVQ_NH, hd]`) and `k`/`v` (`[cache_rows, KVQ_NKV,
/// hd]` f32, quantized into the caches by `WriteKv`), attending the first `kv_len` cache rows.
/// Returns the graph, its bound inputs and the output id.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per axis of the parity case"
)]
fn kvquant_attention_graph(
    kdt: DType,
    vdt: DType,
    rows: usize,
    cache_rows: usize,
    kv_len: usize,
    hd: usize,
    pos: usize,
    q_data: &[f32],
    k_data: &[f32],
    v_data: &[f32],
) -> (Graph, Vec<(TensorId, Vec<u8>)>, TensorId) {
    let (nh, nkv) = (KVQ_NH, KVQ_NKV);
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let kc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], kdt));
    let vc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], vdt));
    let ksrc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F32));
    let vsrc = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let row = (nkv * hd) as u32;
    g.push(Op::WriteKv {
        src: ksrc,
        cache: kc,
        rows: cache_rows as u32,
        row_stride: row,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: vsrc,
        cache: vc,
        rows: cache_rows as u32,
        row_stride: row,
        pos: 0,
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
    let nkv_elems = cache_rows * nkv * hd;
    let bound = vec![
        (q, f32_bytes(q_data)),
        (kc, vec![0u8; kv_bytes(kdt, nkv_elems)]),
        (vc, vec![0u8; kv_bytes(vdt, nkv_elems)]),
        (ksrc, f32_bytes(k_data)),
        (vsrc, f32_bytes(v_data)),
    ];
    (g, bound, dst)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one argument per axis of the parity case"
)]
fn kvquant_attention_test(
    kdt: DType,
    vdt: DType,
    rows: usize,
    kv_len: usize,
    hd: usize,
    pos: usize,
    tol: f32,
    seed: u64,
) {
    let nkv_elems = kv_len * KVQ_NKV * hd;
    let (g, bound, dst) = kvquant_attention_graph(
        kdt,
        vdt,
        rows,
        kv_len,
        kv_len,
        hd,
        pos,
        &rand_f32(rows * KVQ_NH * hd, seed),
        &rand_f32(nkv_elems, seed + 1),
        &rand_f32(nkv_elems, seed + 2),
    );
    assert_parity(&g, &bound, dst, rows * KVQ_NH * hd, tol);
}

/// V magnitude of the dominant newest key in [`kvquant_newest_key_is_attended`]; every other V
/// lies in `rand_f32`'s [-1, 1].
const DOMINANT_V: f32 = 4.0;

/// Mask check for the rows == 1 decode shape that the parity cases above cannot make: at kv_len 200
/// their output is a ~0.04 average over 200 random V rows, so one key more or less moves it by
/// about 0.01, inside their quantization tolerances. Here the newest key (row `kv_len - 1`) is
/// built to take almost all the softmax weight (K = a multiple of the shared query, V = random
/// signs times `DOMINANT_V`, spread so the WHT-rotated turbo formats store it as well as any row),
/// and the same cache is attended at `kv_len` and at `kv_len - 1`. Correct masking puts the first
/// output near ±`DOMINANT_V` and the second inside [-1, 1], so their mean absolute difference is
/// around `DOMINANT_V`. A kernel that drops the newest key leaves both near the random average,
/// and one that reads a key past the newest puts the dominant key into both; either way that mean
/// falls to about the 0.01 one ordinary key moves it, far below the `DOMINANT_V / 4` asserted,
/// which leaves room for any quantization error without a measured tolerance.
fn kvquant_newest_key_is_attended(kdt: DType, vdt: DType, kv_len: usize, hd: usize, seed: u64) {
    let (nh, nkv) = (KVQ_NH, KVQ_NKV);
    let u = rand_f32(hd, seed);
    let q: Vec<f32> = u.iter().copied().cycle().take(nh * hd).collect();
    let mut k = rand_f32(kv_len * nkv * hd, seed + 1);
    let mut v = rand_f32(kv_len * nkv * hd, seed + 2);
    let signs = rand_f32(hd, seed + 3);
    let last = (kv_len - 1) * nkv * hd;
    for h in 0..nkv {
        for d in 0..hd {
            k[last + h * hd + d] = 4.0 * u[d];
            v[last + h * hd + d] = DOMINANT_V.copysign(signs[d]);
        }
    }
    let be = MetalBackend::new().expect("metal backend");
    let attend = |len: usize| {
        let (g, bound, dst) =
            kvquant_attention_graph(kdt, vdt, 1, kv_len, len, hd, len - 1, &q, &k, &v);
        run(&be, &g, &bound, dst, nh * hd)
    };
    let full = attend(kv_len);
    let short = attend(kv_len - 1);
    let mean_diff = full
        .iter()
        .zip(&short)
        .map(|(f, s)| (f - s).abs())
        .sum::<f32>()
        / full.len() as f32;
    assert!(
        mean_diff > DOMINANT_V / 4.0,
        "{kdt:?}/{vdt:?}: attending kv_len {kv_len} vs {} moved the output by {mean_diff} on \
         average — the newest key is not attended exactly once",
        kv_len - 1
    );
}

// Block quants, decoupled (K=f16 native, V=quant prepassed) at the rows==1 vector-flash decode
// shape, and coupled (quant/quant) at the scalar prefill shape. Both routes read the f16 scratch.
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_q4_0_parity() {
    kvquant_attention_test(DType::F16, DType::Q4_0, 1, 200, 128, 199, 6e-3, 300);
    kvquant_newest_key_is_attended(DType::F16, DType::Q4_0, 200, 128, 301);
    kvquant_attention_test(DType::Q4_0, DType::Q4_0, 3, 6, 64, 3, 6e-3, 305);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_q4_1_parity() {
    kvquant_attention_test(DType::F16, DType::Q4_1, 1, 200, 128, 199, 6e-3, 310);
    kvquant_attention_test(DType::Q4_1, DType::Q4_1, 3, 6, 64, 3, 6e-3, 315);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_q5_0_parity() {
    kvquant_attention_test(DType::F16, DType::Q5_0, 1, 200, 128, 199, 6e-3, 320);
    kvquant_newest_key_is_attended(DType::F16, DType::Q5_0, 200, 128, 321);
    kvquant_attention_test(DType::Q5_0, DType::Q5_0, 3, 6, 64, 3, 6e-3, 325);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_q5_1_parity() {
    kvquant_attention_test(DType::F16, DType::Q5_1, 1, 200, 128, 199, 6e-3, 330);
    kvquant_attention_test(DType::Q5_1, DType::Q5_1, 3, 6, 64, 3, 6e-3, 335);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_iq4_nl_parity() {
    kvquant_attention_test(DType::F16, DType::Iq4Nl, 1, 200, 128, 199, 6e-3, 340);
    kvquant_attention_test(DType::Iq4Nl, DType::Iq4Nl, 3, 6, 64, 3, 6e-3, 345);
}

// Coupled quant/quant at DEPTH: the existing coupled cases run at kv_len=6, which never
// exercises the prepass scratch indexing past the first blocks or the decode-shape read at a
// deep position. kv_len=2048 at both the rows==1 decode shape and an 8-row prefill shape pins
// the block arithmetic at real conversation depth (found relevant while investigating an e2e
// recall gap on coupled iq4_nl — the kernels are clean at depth; the gap is 4-bit-loss-on-
// both-sides × f16-attention precision compounding, which these tolerances bound).
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_deep_coupled_parity() {
    for (kdt, vdt, seed) in [
        (DType::Q4_0, DType::Q4_0, 360),
        (DType::Q4_1, DType::Q4_1, 362),
        (DType::Q5_0, DType::Q5_0, 364),
        (DType::Q5_1, DType::Q5_1, 366),
        (DType::Iq4Nl, DType::Iq4Nl, 368),
    ] {
        kvquant_attention_test(kdt, vdt, 1, 2048, 128, 2047, 6e-3, seed);
        kvquant_attention_test(kdt, vdt, 8, 2048, 128, 2040, 6e-3, seed + 1);
    }
}

// Dense bf16 (near-lossless top-16-bits store, dequant <<16 → f16). Decoupled + coupled.
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_bf16_parity() {
    kvquant_attention_test(DType::F16, DType::Bf16, 1, 200, 128, 199, 5e-3, 350);
    kvquant_attention_test(DType::Bf16, DType::Bf16, 3, 6, 64, 3, 5e-3, 355);
}

// Dense f32: the native f32 attention path (no prepass) — coupled f32/f32 (the Metal clamp forbids
// a mixed f32/other request). Both backends run f32 SDPA, so a tight tolerance.
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_f32_parity() {
    kvquant_attention_test(DType::F32, DType::F32, 1, 200, 128, 199, 1e-3, 360);
    kvquant_attention_test(DType::F32, DType::F32, 3, 6, 64, 3, 1e-3, 365);
}

// TurboQuant (WHT-rotated, 128-elem blocks = head_dim slices, so hd must be a multiple of 128).
// Coupled turbo/turbo at the vector shape + K=f16/V=turbo at the scalar shape. The inverse-WHT
// dequant plus f16-scratch storage widen the tolerance vs the block quants.
#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_turbo2_parity() {
    kvquant_attention_test(DType::Turbo2, DType::Turbo2, 1, 200, 128, 199, 1.2e-2, 370);
    kvquant_newest_key_is_attended(DType::Turbo2, DType::Turbo2, 200, 128, 371);
    kvquant_attention_test(DType::F16, DType::Turbo2, 3, 6, 128, 3, 1.2e-2, 375);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_turbo3_parity() {
    kvquant_attention_test(DType::Turbo3, DType::Turbo3, 1, 200, 128, 199, 1.2e-2, 380);
    kvquant_newest_key_is_attended(DType::Turbo3, DType::Turbo3, 200, 128, 381);
    kvquant_attention_test(DType::F16, DType::Turbo3, 3, 6, 128, 3, 1.2e-2, 385);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn attn_kv_turbo4_parity() {
    kvquant_attention_test(DType::Turbo4, DType::Turbo4, 1, 200, 128, 199, 1.2e-2, 390);
    kvquant_newest_key_is_attended(DType::Turbo4, DType::Turbo4, 200, 128, 391);
    kvquant_attention_test(DType::F16, DType::Turbo4, 3, 6, 128, 3, 1.2e-2, 395);
}

/// `Op::Attention` with ONE cache bound to both `k_cache` and `v_cache` — how deepseek4 stores its
/// K=V row (`build_attn_mha(q, k_all, k_all, …)`). The Metal run must match the CPU oracle on the
/// same aliased graph, and must equal its own two-cache run bit for bit, since the bytes read are
/// the same. The sinks build is the family V4 takes; `infr-llama`'s
/// `attention_reads_one_cache_as_both_k_and_v` covers the other tiers on CPU and Vulkan.
#[test]
#[ignore = "requires a Metal GPU"]
fn attention_one_cache_as_k_and_v_parity() {
    let (rows, nh, hd) = (3usize, 2usize, 64usize);
    let kv_len = rows;
    let n_out = rows * nh * hd;
    let qi = rand_f32(n_out, 4301);
    let kvi = rand_f32(kv_len * hd, 4302);
    let sinks = vec![0.5f32, 1.5];
    let build = |alias: bool| {
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv_len, 1, hd], DType::F32));
        let vc = if alias {
            kc
        } else {
            g.input(TensorDesc::new(vec![kv_len, 1, hd], DType::F32))
        };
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
            n_kv: 1,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: infr_core::graph::AttnMask::Causal,
            pos: 0,
            sinks: Some(sk),
            key_bias: None,
            comp: None,
        });
        let mut bound = vec![
            (q, f32_bytes(&qi)),
            (kc, f32_bytes(&kvi)),
            (sk, f32_bytes(&sinks)),
        ];
        if !alias {
            bound.push((vc, f32_bytes(&kvi)));
        }
        (g, bound, dst)
    };
    let (g, bound, dst) = build(true);
    assert_parity(&g, &bound, dst, n_out, 1e-4);
    let mtl_be = MetalBackend::new().expect("metal backend");
    let one = run(&mtl_be, &g, &bound, dst, n_out);
    let (g2, bound2, dst2) = build(false);
    let two = run(&mtl_be, &g2, &bound2, dst2, n_out);
    assert_eq!(
        one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        two.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "metal: one cache bound to both sides differs from two equal caches"
    );
}
