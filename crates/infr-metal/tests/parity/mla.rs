//! MLA attention.

use super::*;

// MLA parity — exercises the `mla_f16kv` Metal kernel (no freq_factors). Tiny dims so the
// reference is trivially verifiable by hand (same synthetic data as `mla_parity` in
// seam_op_parity/mla.rs): rows=2, n_head=2, kv_lora=3, qk_nope=2, qk_rope=2, v_head=2.
#[test]
#[ignore = "requires a Metal GPU"]
fn mla_parity() {
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (2usize, 2usize, 3usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 5
    let q_head_dim = qk_nope + qk_rope; // 4
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows * nh * q_head_dim], DType::F32));
    // F16 KV cache — the Metal kernel reads `device const half*`, one half per element.
    let k_cache = g.input(TensorDesc::new(vec![rows * key_len], DType::F16));
    let wk_b = g.weight(TensorDesc::new(vec![nh * kv_lora * qk_nope], DType::F32));
    let wv_b = g.weight(TensorDesc::new(vec![nh * kv_lora * vhd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows * nh * vhd], DType::F32));
    let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt(); // 0.5
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: rows as u32,
        kv_len: rows as u32, // attend to all rows
        n_head: nh as u32,
        q_head_dim: q_head_dim as u32,
        kv_lora_rank: kv_lora as u32,
        qk_nope_dim: qk_nope as u32,
        qk_rope_dim: qk_rope as u32,
        v_head_dim: vhd as u32,
        scale,
        mask: infr_core::graph::AttnMask::Causal,
        pos: 0,
        theta: 10000.0,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    });
    // Q: row-major [row, head, q_head_dim], values 1..=16.
    let qi: Vec<f32> = (1..=((rows * nh * q_head_dim) as i32))
        .map(|x| x as f32)
        .collect();
    // K cache rows: latent=[10,11,12], k_pe_raw=[1,2] per row.
    let ki: Vec<f32> = (0..rows * key_len)
        .map(|i| {
            let col = i % key_len;
            if col < kv_lora {
                (10 + col) as f32
            } else {
                (1 + (col - kv_lora)) as f32
            }
        })
        .collect();
    // wk_b[h][latent_idx][nope_idx] i-fast: h=0 maps nope0->latent0, nope1->latent1; h=1 maps
    // nope0->latent1, nope1->latent2.
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let s = kv_lora * qk_nope; // per-head stride
    wk[0] = 1.0;
    wk[qk_nope + 1] = 1.0;
    wk[s + qk_nope] = 1.0;
    wk[s + 2 * qk_nope + 1] = 1.0;
    // wv_b[h][a][o]: identity per head.
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        let off = h * kv_lora * vhd;
        for a in 0..kv_lora.min(vhd) {
            wv[off + a * vhd + a] = 1.0;
        }
    }
    let bound = vec![
        (q, f32_bytes(&qi)),
        (k_cache, f16_bytes(&ki)),
        (wk_b, f32_bytes(&wk)),
        (wv_b, f32_bytes(&wv)),
    ];
    assert_parity(&g, &bound, dst, rows * nh * vhd, 1e-3);
}

// MLA ff parity — exercises the `mla_f16kv_ff` Metal kernel (freq_factors bound): the q_pe rope
// angle is divided by the per-pair divisor ff (a real YaRN-style divisor). Identical synthetic
// data to `mla_parity`; ff = [0.5] halves the single qk_rope/2=1 pair's angle.
#[test]
#[ignore = "requires a Metal GPU"]
fn mla_ff_parity() {
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (2usize, 2usize, 3usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 5
    let q_head_dim = qk_nope + qk_rope; // 4
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows * nh * q_head_dim], DType::F32));
    // F16 KV cache — the Metal kernel reads `device const half*`, one half per element.
    let k_cache = g.input(TensorDesc::new(vec![rows * key_len], DType::F16));
    let wk_b = g.weight(TensorDesc::new(vec![nh * kv_lora * qk_nope], DType::F32));
    let wv_b = g.weight(TensorDesc::new(vec![nh * kv_lora * vhd], DType::F32));
    // freq_factors: one divisor per rope pair (qk_rope/2 = 1 pair here).
    let ff = g.input(TensorDesc::new(vec![qk_rope / 2], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows * nh * vhd], DType::F32));
    let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt(); // 0.5
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: rows as u32,
        kv_len: rows as u32, // attend to all rows
        n_head: nh as u32,
        q_head_dim: q_head_dim as u32,
        kv_lora_rank: kv_lora as u32,
        qk_nope_dim: qk_nope as u32,
        qk_rope_dim: qk_rope as u32,
        v_head_dim: vhd as u32,
        scale,
        mask: infr_core::graph::AttnMask::Causal,
        pos: 0,
        theta: 10000.0,
        freq_factors: Some(ff),
        key_bias: None,
        sinks: None,
    });
    // Q: row-major [row, head, q_head_dim], values 1..=16.
    let qi: Vec<f32> = (1..=((rows * nh * q_head_dim) as i32))
        .map(|x| x as f32)
        .collect();
    // K cache rows: latent=[10,11,12], k_pe_raw=[1,2] per row.
    let ki: Vec<f32> = (0..rows * key_len)
        .map(|i| {
            let col = i % key_len;
            if col < kv_lora {
                (10 + col) as f32
            } else {
                (1 + (col - kv_lora)) as f32
            }
        })
        .collect();
    // wk_b[h][latent_idx][nope_idx] i-fast: h=0 maps nope0->latent0, nope1->latent1; h=1 maps
    // nope0->latent1, nope1->latent2.
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let s = kv_lora * qk_nope; // per-head stride
    wk[0] = 1.0;
    wk[qk_nope + 1] = 1.0;
    wk[s + qk_nope] = 1.0;
    wk[s + 2 * qk_nope + 1] = 1.0;
    // wv_b[h][a][o]: identity per head.
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        let off = h * kv_lora * vhd;
        for a in 0..kv_lora.min(vhd) {
            wv[off + a * vhd + a] = 1.0;
        }
    }
    // Divisor 0.5 halves the rope angle — a real YaRN-style divisor.
    let bound = vec![
        (q, f32_bytes(&qi)),
        (k_cache, f16_bytes(&ki)),
        (wk_b, f32_bytes(&wk)),
        (wv_b, f32_bytes(&wv)),
        (ff, f32_bytes(&[0.5f32])),
    ];
    assert_parity(&g, &bound, dst, rows * nh * vhd, 1e-3);
}

/// One `mla_mask_ring_parity` case.
struct MlaCase {
    name: &'static str,
    rows: usize,
    pos: u32,
    kv_len: usize,
    /// Ring row capacity — the K cache tensor is declared `cap * key_len` wide, which is where
    /// both backends read `cache_cap_rows` from. `cap < kv_len` is a genuinely WRAPPED cache, so
    /// `mla_f16kv_one`'s `(lo + jj) % cap` has to fold.
    cap: usize,
    mask: infr_core::graph::AttnMask,
}

/// `mla_f16kv` over the axes `mla_parity` never moves: a WRAPPED ring cache (`cap < kv_len`),
/// `AttnMask::SlidingWindow`, `AttnMask::Canvas` and a non-zero `pos` — the gap recorded as
/// Same case table, same dims and same synthetic data as
/// `infr-llama`'s `mla_mask_ring_parity` and `infr-vulkan`'s
/// `mla_ring_and_mask_matches_cpu_reference`, so a Metal-only divergence is identifiable by case.
///
/// This one compares against the CPU arm (the file's `assert_parity` convention) rather than
/// against a from-semantics reference; the CPU arm's own mask and ring arithmetic is what
/// `mla_mask_ring_parity` pins semantically, so the chain closes there.
///
/// `Canvas { lo > 0 }` is covered by the last two cases: `MlaParams.canvas_lo` carries the bound
/// and `mla_f16kv_one`'s `mask_type == 2` arm reads it. Before that field existed the arm
/// hardcoded `lo = 0u`, which the `lo = 0` case cannot tell apart — on the Vulkan twin of this
/// table the same `lo = 2, kv_len = 5` case measured max_err 6.3e-2 against 1.8e-7 at `lo = 0`.
#[test]
#[ignore = "requires a Metal GPU"]
fn mla_mask_ring_parity() {
    // key_len = kv_lora + qk_rope is EVEN so this table also runs on Vulkan, whose f16 cache is
    // read as u32-packed f16 PAIRS.
    let (nh, kv_lora, qk_nope, qk_rope, vhd) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 6
    let q_head_dim = qk_nope + qk_rope; // 4
    let scale = 1.0 / (q_head_dim as f32).sqrt();
    let theta = 10000.0f32;
    // One-hot wk_b/wv_b in the READ convention both kernels use (`i` / `a` the FAST dim).
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        for i in 0..qk_nope {
            wk[h * kv_lora * qk_nope + i + ((h + i) % kv_lora) * qk_nope] = 1.0;
        }
        for o in 0..vhd {
            wv[h * kv_lora * vhd + (h + o) % kv_lora + o * kv_lora] = 1.0;
        }
    }
    // One distinct key per absolute position. Values are 1/16ths, so the f16 cache round-trip is
    // EXACT; and they are O(1), which keeps the softmax SOFT — under a near-one-hot softmax the
    // output is just the winning key's V, and adding or dropping a LOSING key (what an off-by-one
    // in `lo`/`hi` does) would leave the output unchanged.
    let key_at = |j: usize| -> Vec<f32> {
        (0..key_len)
            .map(|d| ((j * 7 + d * 3) % 13) as f32 / 16.0 + 0.125)
            .collect()
    };
    let q_at = |i: usize| ((i * 5 + 3) % 11) as f32 / 8.0 - 0.5;
    // Which ABSOLUTE positions a query at `abs` may attend to — from what each mask MEANS, used
    // here only to check each case stays inside what the ring can still hold.
    let attends = |mask: infr_core::graph::AttnMask, abs: usize, kv_len: usize| match mask {
        infr_core::graph::AttnMask::Causal => 0..(abs + 1).min(kv_len),
        infr_core::graph::AttnMask::SlidingWindow(w) => {
            (abs + 1).saturating_sub(w)..(abs + 1).min(kv_len)
        }
        infr_core::graph::AttnMask::Canvas { lo } => lo..kv_len,
        infr_core::graph::AttnMask::BidirectionalSwa(w) => {
            let half = w / 2;
            let lo = abs.saturating_sub(half);
            let hi = (abs + half + 1).min(kv_len);
            lo.min(hi)..hi
        }
        infr_core::graph::AttnMask::BidirectionalLeftWindow(w) => {
            let lo = if w > 0 { abs.saturating_sub(w - 1) } else { 0 };
            lo.min(kv_len)..kv_len
        }
        infr_core::graph::AttnMask::BidirectionalAlibi { .. } => 0..kv_len,
    };

    let cases = [
        MlaCase {
            name: "causal pos=0, no wrap",
            rows: 2,
            pos: 0,
            kv_len: 2,
            cap: 2,
            mask: infr_core::graph::AttnMask::Causal,
        },
        MlaCase {
            name: "causal pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: infr_core::graph::AttnMask::Causal,
        },
        MlaCase {
            name: "sliding window w=3, pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: infr_core::graph::AttnMask::SlidingWindow(3),
        },
        // cap=5 over 14 positions is two full laps plus four rows, and the abs=12 row attends
        // 9..13 → rows 4,0,1,2: `lo` and `hi-1` land on OPPOSITE sides of the wrap boundary,
        // which a single lap starting at row 0 would not have caught.
        MlaCase {
            name: "sliding window w=4, wrapped ring (lo/hi straddle)",
            rows: 2,
            pos: 12,
            kv_len: 14,
            cap: 5,
            mask: infr_core::graph::AttnMask::SlidingWindow(4),
        },
        MlaCase {
            name: "sliding window w=cap=5, wrapped ring",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask: infr_core::graph::AttnMask::SlidingWindow(5),
        },
        MlaCase {
            name: "canvas lo=0, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: infr_core::graph::AttnMask::Canvas { lo: 0 },
        },
        // Canvas ignores `abs` entirely: both rows attend 2..5 even though their causal bounds
        // differ, and `pos` still moves the internal q_pe rope.
        MlaCase {
            name: "canvas lo=2, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: infr_core::graph::AttnMask::Canvas { lo: 2 },
        },
        // A bounded canvas span over a WRAPPED ring: 9..14 is five positions in a cap=5 ring, rows
        // 4,0,1,2,3 — `lo` and `hi-1` on opposite sides of the wrap boundary. This is the only
        // span shape well defined over a wrap (a causal query would attend rows the ring has
        // already overwritten).
        MlaCase {
            name: "canvas lo=9, wrapped ring (straddles)",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask: infr_core::graph::AttnMask::Canvas { lo: 9 },
        },
    ];

    for c in cases {
        // Ring writer: absolute position j lands in row j % cap, ascending, so a row reached more
        // than once keeps the LATER position.
        let mut cache = vec![0f32; c.cap * key_len];
        for j in 0..c.kv_len {
            cache[(j % c.cap) * key_len..][..key_len].copy_from_slice(&key_at(j));
        }
        // A ring holds only the last `cap` positions. If an attended position's row was reused by
        // a LATER one, the cache no longer holds that position's key at all and the case is
        // asking a question with no answer — catch that here, not as a mystery rel_err.
        for ti in 0..c.rows {
            let abs = c.pos as usize + ti;
            for j in attends(c.mask, abs, c.kv_len) {
                let last = (0..c.kv_len)
                    .rfind(|p| p % c.cap == j % c.cap)
                    .expect("attended position is inside 0..kv_len");
                assert_eq!(
                    last, j,
                    "{}: attended position {j} was overwritten by {last} in the ring — the case \
                     attends a wider span than cap={} holds",
                    c.name, c.cap
                );
            }
        }
        let qi: Vec<f32> = (0..c.rows * nh * q_head_dim).map(q_at).collect();

        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![c.rows * nh * q_head_dim], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![c.cap * key_len], DType::F16));
        let wk_b = g.weight(TensorDesc::new(vec![nh * kv_lora * qk_nope], DType::F32));
        let wv_b = g.weight(TensorDesc::new(vec![nh * kv_lora * vhd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![c.rows * nh * vhd], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: c.rows as u32,
            kv_len: c.kv_len as u32,
            n_head: nh as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: vhd as u32,
            scale,
            mask: c.mask,
            pos: c.pos,
            theta,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        let bound = vec![
            (q, f32_bytes(&qi)),
            (k_cache, f16_bytes(&cache)),
            (wk_b, f32_bytes(&wk)),
            (wv_b, f32_bytes(&wv)),
        ];
        println!("MLA metal case: {}", c.name);
        assert_parity(&g, &bound, dst, c.rows * nh * vhd, 1e-3);
    }
}
