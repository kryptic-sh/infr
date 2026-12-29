//! Multi-head latent attention and its key bias.

use super::*;

/// MLA (Multi-head Latent Attention) parity: CPU backend vs a hand-written f32 reference that
/// replicates the absorbed-form math (rope q_pe, absorb q_nope via wk_b, SDPA, wv_b output).
/// Small synthetic dims — no GGUF, no model load — so this runs in every CI and catches
/// regressions in the kernel independently of the graph builder.
#[test]
fn mla_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // Tiny dims so the reference is trivially verifiable by hand.
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (2usize, 2usize, 3usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 5
    let q_head_dim = qk_nope + qk_rope; // 4

    let mut g = Graph::new();
    // Q: [rows, nh, q_head_dim] — each row has nh heads of [nope(2)|rope(2)].
    let q = g.input(f32d(rows * nh * q_head_dim));
    // K cache: [kv_len, key_len] — kv_len rows of key_len=5 elements each (latent 3 + rope 2).
    // V = first kv_lora=3 columns of each K row (aliased).
    let k_cache = g.input(f32d(rows * key_len)); // kv_len = rows (simple case)
    // wk_b: [nh, kv_lora, qk_nope] = [2, 3, 2]
    let wk_b = g.weight(f32d(nh * kv_lora * qk_nope));
    // wv_b: [nh, kv_lora, vhd] = [2, 3, 2]
    let wv_b = g.weight(f32d(nh * kv_lora * vhd));
    let dst = g.output(f32d(rows * nh * vhd));
    let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt(); // 1/sqrt(4) = 0.5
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
        mask: AttnMask::Causal,
        pos: 0,
        theta: 10000.0,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    });

    // Synthetic inputs — small tenths, so the scores stay within a few units of each other and
    // the softmax weights every key: a one-hot softmax would hide a wrong scale.
    // Q: row 0 head 0 = [.1,.2,.3,.4] (nope=[.1,.2], pe_raw=[.3,.4]), head 1 = [.5,.6,.7,.8]
    //    row 1 head 0 = [.9,1.0,1.1,1.2], head 1 = [1.3,1.4,1.5,1.6]
    let qi: Vec<f32> = (1..=((rows * nh * q_head_dim) as i32))
        .map(|x| x as f32 * 0.1)
        .collect();
    // K cache rows DIFFER, so the output depends on the attention weights (identical rows make
    // V the same for every key, and any weights at all average to it):
    //   row 0 = [1.0,1.1,1.2, 0.1,0.2] (latent, k_pe_raw), row 1 = [-0.5,0.3,0.9, -0.4,0.6]
    let ki: Vec<f32> = vec![1.0, 1.1, 1.2, 0.1, 0.2, -0.5, 0.3, 0.9, -0.4, 0.6];
    assert_eq!(ki.len(), rows * key_len);
    // wk_b[h][a_idx][nope_idx]: lay out as [nh][kv_lora][qk_nope] row-major within each head.
    // wk_b[h=0] = [[1,0], [0,1], [0,0]]  — maps nope[0]→latent[0], nope[1]→latent[1]
    // wk_b[h=1] = [[0,0], [1,0], [0,1]]  — maps nope[0]→latent[1], nope[1]→latent[2]
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let s = kv_lora * qk_nope; // stride per head
    wk[0] = 1.0; // h=0, latent 0 ← nope 0
    wk[qk_nope + 1] = 1.0; // h=0, latent 1 ← nope 1
    wk[s + qk_nope] = 1.0; // h=1, latent 1 ← nope 0
    wk[s + 2 * qk_nope + 1] = 1.0; // h=1, latent 2 ← nope 1
    // wv_b[h][a_idx][o_idx]: identity for h=0, shifted for h=1.
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        let off = h * kv_lora * vhd;
        for a in 0..kv_lora.min(vhd) {
            wv[off + a * vhd + a] = 1.0; // wv_b[h][a][a] = 1
        }
    }
    let ins = [(q, &qi[..]), (k_cache, &ki[..])];
    let ws = [(wk_b, &wk[..]), (wv_b, &wv[..])];
    let c = run(&cpu, &g, &ins, &ws, dst, rows * nh * vhd);

    // Hand-written reference: for each (row, head), absorb q_nope → dot K → softmax → wv_b.
    let theta: f32 = 10000.0;
    let hf = qk_rope / 2;
    let mut ref_out = vec![0f32; rows * nh * vhd];
    for ti in 0..rows {
        let abs = ti; // pos=0, causal
        for h in 0..nh {
            // Extract q for this (row, head).
            let q_off = (ti * nh + h) * q_head_dim;
            let q_nope = &qi[q_off..q_off + qk_nope];
            let q_pe_raw = &qi[q_off + qk_nope..q_off + q_head_dim];
            // Absorb: q_full[0..kv_lora] = wk_b[h]^T @ q_nope
            let wk_off = h * kv_lora * qk_nope;
            let mut q_full = vec![0f32; key_len];
            for j in 0..kv_lora {
                let mut s = 0f32;
                for i in 0..qk_nope {
                    s += wk[wk_off + i + j * qk_nope] * q_nope[i];
                }
                q_full[j] = s;
            }
            // Rope q_pe
            for p in 0..hf {
                let (i0, i1) = (2 * p, 2 * p + 1);
                let ang = abs as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                let (s, c) = (ang.sin(), ang.cos());
                q_full[kv_lora + i0] = q_pe_raw[i0] * c - q_pe_raw[i1] * s;
                q_full[kv_lora + i1] = q_pe_raw[i0] * s + q_pe_raw[i1] * c;
            }
            // SDPA: attend to positions [0..abs] (causal).
            let n_keys = abs + 1;
            let mut sc = vec![0f32; n_keys];
            let mut mx = f32::NEG_INFINITY;
            for (jj, scj) in sc.iter_mut().enumerate().take(n_keys) {
                let kb = jj * key_len;
                *scj = dot_ref(&q_full, &ki[kb..kb + key_len]) * scale;
                mx = mx.max(*scj);
            }
            let mut l = 0f32;
            for &s in &sc {
                l += (s - mx).exp();
            }
            // Accumulate wv_b[h] @ V[j] into output for this head.
            for (jj, &s) in sc.iter().enumerate().take(n_keys) {
                let p = (s - mx).exp() / l;
                let kb = jj * key_len;
                let wv_off = h * kv_lora * vhd;
                for o_idx in 0..vhd {
                    let mut vs = 0f32;
                    for a in 0..kv_lora {
                        vs += wv[wv_off + a + o_idx * kv_lora] * ki[kb + a];
                    }
                    ref_out[(ti * nh + h) * vhd + o_idx] += p * vs;
                }
            }
        }
    }
    // Compare.
    let err = maxerr(&c, &ref_out);
    assert!(err < 1e-4, "MLA parity diverges: max_err={err:e}");
}

/// f32 dot product (avoids pulling in the full crate::kernels::dot).
fn dot_ref(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Which ABSOLUTE positions a query at absolute position `abs` may attend to, given `kv_len`
/// cached positions. Stated from what each [`AttnMask`] MEANS (see its doc), NOT from any
/// backend's expression for it — `mla_mask_ring_parity` is only worth running because the
/// reference and the kernel reach the same range by different routes.
///
/// Note `hi` is clamped to `kv_len` on the causal/window arms: a query may not attend past the end
/// of what has been cached. The CPU `Op::Mla` arm omits that clamp (it takes `hi = abs + 1`
/// outright); the two agree for every `abs < kv_len`, which is all the graph builder ever emits
/// (`kv_len = start_pos + batch`, `pos = start_pos`).
fn mla_attends(mask: AttnMask, abs: usize, kv_len: usize) -> std::ops::Range<usize> {
    match mask {
        // Every earlier position plus its own.
        AttnMask::Causal => 0..(abs + 1).min(kv_len),
        // The `w` most recent positions, its own included.
        AttnMask::SlidingWindow(w) => (abs + 1).saturating_sub(w)..(abs + 1).min(kv_len),
        // One fixed span for EVERY row — `abs` is not consulted at all.
        AttnMask::Canvas { lo } => lo..kv_len,
        // Symmetric bidirectional sliding-window attention around `abs`.
        AttnMask::BidirectionalSwa(w) => {
            let half = w / 2;
            let lo = abs.saturating_sub(half);
            let hi = (abs + half + 1).min(kv_len);
            lo.min(hi)..hi
        }
        AttnMask::BidirectionalAlibi { .. } | AttnMask::BidirectionalLeftWindow(_) => {
            unreachable!("Op::Mla refuses {mask:?}")
        }
    }
}

/// Hand-written f32 reference for one `Op::Mla` dispatch.
///
/// `keys[j]` is the logical `key_len`-wide key for ABSOLUTE position `j`. The reference never
/// computes a cache ROW index — that is the whole point: the kernel reaches its key through
/// `j % cap_rows` into the ring buffer, this reaches it through the absolute position, and they
/// agree only if the kernel's modulus lands on the row the ring writer actually used.
///
/// The absorb/rope/softmax/output arithmetic still follows the same index formulas the CPU arm
/// uses for `wk_b`/`wv_b` (this reference is not an independent oracle for
/// weight ORIENTATION). Masking and ring addressing are the parts it derives independently.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn mla_ref(
    qi: &[f32],
    keys: &[Vec<f32>],
    wk: &[f32],
    wv: &[f32],
    rows: usize,
    nh: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    vhd: usize,
    kv_len: usize,
    scale: f32,
    theta: f32,
    mask: AttnMask,
    pos: usize,
) -> Vec<f32> {
    let key_len = kv_lora + qk_rope;
    let q_head_dim = qk_nope + qk_rope;
    let hf = qk_rope / 2;
    let mut out = vec![0f32; rows * nh * vhd];
    for ti in 0..rows {
        let abs = pos + ti;
        for h in 0..nh {
            let q_off = (ti * nh + h) * q_head_dim;
            let q_nope = &qi[q_off..q_off + qk_nope];
            let q_pe_raw = &qi[q_off + qk_nope..q_off + q_head_dim];
            // q_full[0..kv_lora] = wk_b[h]^T @ q_nope
            let wk_off = h * kv_lora * qk_nope;
            let mut q_full = vec![0f32; key_len];
            for (j, qf) in q_full.iter_mut().enumerate().take(kv_lora) {
                let mut s = 0f32;
                for i in 0..qk_nope {
                    s += wk[wk_off + i + j * qk_nope] * q_nope[i];
                }
                *qf = s;
            }
            // Rope q_pe at the query's ABSOLUTE position.
            for p in 0..hf {
                let (i0, i1) = (2 * p, 2 * p + 1);
                let ang = abs as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                let (s, c) = (ang.sin(), ang.cos());
                q_full[kv_lora + i0] = q_pe_raw[i0] * c - q_pe_raw[i1] * s;
                q_full[kv_lora + i1] = q_pe_raw[i0] * s + q_pe_raw[i1] * c;
            }
            let span = mla_attends(mask, abs, kv_len);
            let sc: Vec<f32> = span
                .clone()
                .map(|j| dot_ref(&q_full, &keys[j]) * scale)
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = sc.iter().map(|&s| (s - mx).exp()).sum();
            for (j, &s) in span.zip(&sc) {
                let p = (s - mx).exp() / l;
                let wv_off = h * kv_lora * vhd;
                for o_idx in 0..vhd {
                    let mut vs = 0f32;
                    for a in 0..kv_lora {
                        vs += wv[wv_off + a + o_idx * kv_lora] * keys[j][a];
                    }
                    out[(ti * nh + h) * vhd + o_idx] += p * vs;
                }
            }
        }
    }
    out
}

/// One `mla_mask_ring_parity` case: a mask, a query batch and a ring capacity.
struct MlaCase {
    name: &'static str,
    rows: usize,
    pos: usize,
    kv_len: usize,
    /// Ring row capacity — the K cache tensor is declared `cap * key_len` wide, which is where the
    /// CPU arm reads `cap_rows` from. `cap < kv_len` is a genuinely wrapped cache.
    cap: usize,
    mask: AttnMask,
}

/// `Op::Mla` over the axes `mla_parity` never moves: a WRAPPED ring cache (`cap_rows < kv_len`),
/// `AttnMask::SlidingWindow`, `AttnMask::Canvas`, and a non-zero `pos`.
///
/// The cache is filled by an explicit ring WRITER (position `j` → row `j % cap`, ascending, so a
/// row reached twice keeps the later position), and [`mla_ref`] then reads keys by absolute
/// position. Kernel and reference therefore only agree if the kernel's `(lo + jj) % cap_rows`
/// resolves to the same row the writer used, which is what makes the wrap cases informative.
#[test]
fn mla_mask_ring_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // Tiny dims, hand-checkable on failure. `kv_lora + qk_rope` is EVEN so the same case table
    // transfers to `infr-vulkan`'s `mla_ring_and_mask_matches_cpu_reference`, whose f16 cache is
    // read as u32-packed f16 PAIRS (`mla.comp`'s `kread2`) — an odd key_len would put a row's last
    // element in a half-word past the end of the buffer.
    let (nh, kv_lora, qk_nope, qk_rope, vhd) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 6
    let q_head_dim = qk_nope + qk_rope; // 4
    let scale = 1.0 / (q_head_dim as f32).sqrt();
    let theta = 10000.0f32;

    // One-hot wk_b/wv_b in the READ convention both kernels use (`i` / `a` the FAST dim): head h
    // absorbs q_nope dim `i` into latent slot `(h+i) % kv_lora`, and reads latent slot `(h+o) %
    // kv_lora` back out into output dim `o`. Distinct per output dim on purpose — `mla_parity`'s
    // `wv[off + a*vhd + a] = 1` is one-hot in the WRITE convention, which the read convention
    // collapses onto latent slot 0 for BOTH output dims, so its every output pair came out equal.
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
    // One distinct key per absolute position, all O(1): with scores this small the softmax stays
    // SOFT, so every attended key moves the output. Under a near-one-hot softmax (what large
    // values give) the result is just the winning key's V, and dropping or adding a LOSING key —
    // exactly what an off-by-one in `lo`/`hi` does — would leave the output unchanged.
    let key_at = |j: usize| -> Vec<f32> {
        (0..key_len)
            .map(|d| ((j * 7 + d * 3) % 13) as f32 / 16.0 + 0.125)
            .collect()
    };
    let q_at = |i: usize| ((i * 5 + 3) % 11) as f32 / 8.0 - 0.5;

    let cases = [
        // The `mla_parity` shape, restated here as the baseline the wrap/mask cases move away from.
        MlaCase {
            name: "causal pos=0, no wrap",
            rows: 2,
            pos: 0,
            kv_len: 2,
            cap: 2,
            mask: AttnMask::Causal,
        },
        MlaCase {
            name: "causal pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: AttnMask::Causal,
        },
        MlaCase {
            name: "sliding window w=3, pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: AttnMask::SlidingWindow(3),
        },
        // cap=5 over 14 positions is two full laps plus four rows, and the abs=12 row attends
        // 9..13 → rows 4,0,1,2: `lo` and `hi-1` sit on OPPOSITE sides of the wrap boundary, which
        // the single lap starting at row 0 would not have caught.
        MlaCase {
            name: "sliding window w=4, wrapped ring (lo/hi straddle)",
            rows: 2,
            pos: 12,
            kv_len: 14,
            cap: 5,
            mask: AttnMask::SlidingWindow(4),
        },
        // Window exactly the ring capacity: every row is read once, starting mid-ring.
        MlaCase {
            name: "sliding window w=cap=5, wrapped ring",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask: AttnMask::SlidingWindow(5),
        },
        MlaCase {
            name: "canvas lo=0, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: AttnMask::Canvas { lo: 0 },
        },
        // Canvas ignores `abs` entirely: both rows attend 2..5 even though their causal bounds
        // differ, and `pos` still moves the internal q_pe rope.
        MlaCase {
            name: "canvas lo=2, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask: AttnMask::Canvas { lo: 2 },
        },
        MlaCase {
            name: "canvas lo=9, wrapped ring (straddles)",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask: AttnMask::Canvas { lo: 9 },
        },
    ];

    for case in cases {
        let MlaCase {
            name,
            rows,
            pos,
            kv_len,
            cap,
            mask,
        } = case;
        // Ring writer: absolute position j lands in row j % cap, written in ascending order.
        let keys: Vec<Vec<f32>> = (0..kv_len).map(key_at).collect();
        let mut cache = vec![0f32; cap * key_len];
        for (j, k) in keys.iter().enumerate() {
            cache[(j % cap) * key_len..][..key_len].copy_from_slice(k);
        }
        // A ring only holds the last `cap` positions. If an attended position's row was reused by
        // a LATER position, the cache no longer holds the key the reference expects and the case
        // is asking a question with no answer — catch that here rather than in a max_err.
        for ti in 0..rows {
            let abs = pos + ti;
            for j in mla_attends(mask, abs, kv_len) {
                let last = (0..kv_len)
                    .rfind(|p| p % cap == j % cap)
                    .expect("attended position is inside 0..kv_len");
                assert_eq!(
                    last, j,
                    "{name}: attended position {j} was overwritten by {last} in the ring — \
                     the case attends a wider span than cap={cap} holds"
                );
            }
        }
        let qi: Vec<f32> = (0..rows * nh * q_head_dim).map(q_at).collect();

        let mut g = Graph::new();
        let q = g.input(f32d(rows * nh * q_head_dim));
        let k_cache = g.input(f32d(cap * key_len));
        let wk_b = g.weight(f32d(nh * kv_lora * qk_nope));
        let wv_b = g.weight(f32d(nh * kv_lora * vhd));
        let dst = g.output(f32d(rows * nh * vhd));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: vhd as u32,
            scale,
            mask,
            pos: pos as u32,
            theta,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        let ins = [(q, &qi[..]), (k_cache, &cache[..])];
        let ws = [(wk_b, &wk[..]), (wv_b, &wv[..])];
        let got = run(&cpu, &g, &ins, &ws, dst, rows * nh * vhd);
        let want = mla_ref(
            &qi, &keys, &wk, &wv, rows, nh, kv_lora, qk_nope, qk_rope, vhd, kv_len, scale, theta,
            mask, pos,
        );
        let err = maxerr(&got, &want);
        println!("MLA {name}: max_err={err:e}\n  got ={got:?}\n  want={want:?}");
        assert!(err < 1e-5, "MLA {name} diverges: max_err={err:e}");
    }
}

// ── Op::Mla's optional top-k score mask ──────────────────────────────────────────────────────

/// `Op::Mla::key_bias` really removes the masked keys, on CPU and Vulkan.
///
/// Two runs of the SAME dispatch: one over `kv_len = 3` keys with a bias that `-inf`s key 1, and
/// one over a 2-key cache holding only keys 0 and 2 (at their own positions, via a `Canvas` span
/// that would otherwise attend everything). Masking a key must be exactly equivalent to the key
/// not being there — `exp(-inf - max) == 0` contributes nothing to either the softmax denominator
/// or the V accumulation.
///
/// It also asserts the masked run DIFFERS from the unmasked one over the same three keys: without
/// that, a `key_bias` the kernel silently ignored would pass the first half by construction.
#[test]
fn mla_key_bias_removes_the_masked_keys() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (2usize, 2usize, 4usize, 2usize, 2usize, 3usize);
    let key_len = kv_lora + qk_rope;
    let q_head_dim = qk_nope + qk_rope;
    let (theta, scale) = (10000.0f32, 1.0 / (q_head_dim as f32).sqrt());
    let qi = synth(rows * nh * q_head_dim, 5);
    let wk = synth(nh * kv_lora * qk_nope, 6);
    let wv = synth(nh * kv_lora * vhd, 7);
    // Three logical keys; the middle one is the one the mask removes.
    // Key 1 — the one the mask removes — is scaled up so it DOMINATES the softmax: removing a key
    // that barely contributed would make "the output changed" a tolerance argument instead of an
    // observation.
    let keys: Vec<Vec<f32>> = (0..3)
        .map(|j| {
            let s = if j == 1 { 4.0 } else { 1.0 };
            synth(key_len, 40 + j).iter().map(|v| v * s).collect()
        })
        .collect();

    // `keep` selects which of `keys` the cache holds; `bias` is the per-(row, key) mask (empty =
    // no mask). Both runs use a Canvas mask over the whole cache so every row sees every key —
    // the ONLY thing that removes a key is the bias.
    let run_mla = |be: &dyn Backend, cache_keys: &[Vec<f32>], bias: Option<&[f32]>| -> Vec<f32> {
        let kv_len = cache_keys.len();
        let mut g = Graph::new();
        let q = g.input(f32d(rows * nh * q_head_dim));
        let k_cache = g.input(TensorDesc::new(vec![kv_len * key_len], DType::F16));
        let wk_b = g.weight(f32d(nh * kv_lora * qk_nope));
        let wv_b = g.weight(f32d(nh * kv_lora * vhd));
        let kb = bias.map(|_| g.input(f32d(rows * kv_len)));
        let dst = g.output(f32d(rows * nh * vhd));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: vhd as u32,
            scale,
            mask: AttnMask::Canvas { lo: 0 },
            pos: 0,
            theta,
            freq_factors: None,
            key_bias: kb,
            sinks: None,
        });
        let flat: Vec<f32> = cache_keys.iter().flatten().copied().collect();
        let kf: Vec<u8> = flat
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let plan = be.compile(&g).unwrap();
        let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
        let kcb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
        be.upload(kcb.as_ref(), &kf).unwrap();
        let wkb = be.alloc(wk.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wkb.as_ref(), bytemuck::cast_slice(&wk)).unwrap();
        let wvb = be.alloc(wv.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wvb.as_ref(), bytemuck::cast_slice(&wv)).unwrap();
        let ob = be
            .alloc(rows * nh * vhd * 4, BufferUsage::Readback)
            .unwrap();
        let mut b = Bindings::new();
        b.bind(q, qb.as_ref());
        b.bind(k_cache, kcb.as_ref());
        b.bind(wk_b, wkb.as_ref());
        b.bind(wv_b, wvb.as_ref());
        b.bind(dst, ob.as_ref());
        let bb = bias.map(|bv| {
            let buf = be.alloc(bv.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(buf.as_ref(), bytemuck::cast_slice(bv)).unwrap();
            buf
        });
        if let (Some(id), Some(buf)) = (kb, bb.as_ref()) {
            b.bind(id, buf.as_ref());
        }
        be.execute(plan.as_ref(), &b).unwrap();
        let mut bytes = vec![0u8; rows * nh * vhd * 4];
        be.download(ob.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };

    // Mask key 1 out of the 3-key cache; the 2-key cache is the same computation with key 1 absent.
    let ninf = f32::NEG_INFINITY;
    let bias3: Vec<f32> = (0..rows).flat_map(|_| [0.0, ninf, 0.0]).collect();
    let kept: Vec<Vec<f32>> = vec![keys[0].clone(), keys[2].clone()];
    for (name, be) in [("cpu", &cpu as &dyn Backend)]
        .into_iter()
        .chain(gpu().iter().map(|vk| ("vulkan", vk as &dyn Backend)))
    {
        let masked = run_mla(be, &keys, Some(&bias3));
        let subset = run_mla(be, &kept, None);
        let e = maxerr(&masked, &subset);
        println!("Mla key_bias {name}: masked-vs-subset max_err={e:e}");
        assert!(
            e < 1e-4,
            "Mla {name}: a -inf-masked key still influenced the output (max_err={e:e})\n  \
             masked={masked:?}\n  subset={subset:?}"
        );
        let unmasked = run_mla(be, &keys, None);
        let d = maxerr(&masked, &unmasked);
        println!("Mla key_bias {name}: masked-vs-unmasked max|Δ|={d:e}");
        assert!(
            d > 1e-3,
            "Mla {name}: masking a key changed nothing — key_bias is not reaching the kernel"
        );
    }
}

/// `Op::Mla` with `-DSINKS` (`sinks: Some(_)`) and `-DNO_ROPE` (`theta == 0.0`), both separately
/// and together (plus with `key_bias`), across prefill (`rows = 4`) and decode (`rows = 1`), on
/// both the subgroup single-pass tier (`mla_sg*`) and the scalar two-pass tier (`mla*`).
#[cfg(not(target_os = "macos"))]
#[test]
fn mla_sinks_and_norope_match_cpu_across_prefill_and_decode() {
    let Some(vk_sg) = gpu() else {
        return;
    };
    let mut cfg_scalar = infr_core::config::Config::default();
    cfg_scalar
        .kernels
        .vulkan
        .tune
        .pin("mla.sg_enabled", "false");
    let vk_scalar = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg_scalar))
        .expect("vulkan scalar mla backend");
    let cpu = infr_cpu::CpuBackend::new();

    let (nh, kv_lora, qk_nope, qk_rope, vhd) = (4usize, 16usize, 8usize, 8usize, 8usize);
    let key_len = kv_lora + qk_rope;
    let q_head_dim = qk_nope + qk_rope;
    let kv_len = 24usize;
    let scale = 1.0 / (q_head_dim as f32).sqrt();

    let wk = synth(nh * kv_lora * qk_nope, 101);
    let wv = synth(nh * kv_lora * vhd, 102);
    let k_flat = synth(kv_len * key_len, 103);
    let kf: Vec<u8> = k_flat
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    // Non-trivial per-head sinks: dominant positive, moderate positive, negative, and near-zero.
    let sinks_vals = vec![4.5f32, 0.75, -3.0, 2.0];

    let run_case = |be: &dyn Backend,
                    rows: usize,
                    pos: usize,
                    theta: f32,
                    use_sinks: bool,
                    use_bias: bool|
     -> Vec<f32> {
        let qi = synth(rows * nh * q_head_dim, 200 + rows);
        let mut g = Graph::new();
        let q = g.input(f32d(rows * nh * q_head_dim));
        let k_cache = g.input(TensorDesc::new(vec![kv_len * key_len], DType::F16));
        let wk_b = g.weight(f32d(nh * kv_lora * qk_nope));
        let wv_b = g.weight(f32d(nh * kv_lora * vhd));
        let sk = use_sinks.then(|| g.weight(f32d(nh)));
        let kb = use_bias.then(|| g.input(f32d(rows * kv_len)));
        let dst = g.output(f32d(rows * nh * vhd));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: vhd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: pos as u32,
            theta,
            freq_factors: None,
            key_bias: kb,
            sinks: sk,
        });
        let plan = be.compile(&g).expect("compile mla");
        let qb = be.alloc(qi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(qb.as_ref(), bytemuck::cast_slice(&qi)).unwrap();
        let kcb = be.alloc(kf.len(), BufferUsage::KvCache).unwrap();
        be.upload(kcb.as_ref(), &kf).unwrap();
        let wkb = be.alloc(wk.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wkb.as_ref(), bytemuck::cast_slice(&wk)).unwrap();
        let wvb = be.alloc(wv.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wvb.as_ref(), bytemuck::cast_slice(&wv)).unwrap();
        let skb = sk.map(|_| {
            let b = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&sinks_vals))
                .unwrap();
            b
        });
        let kbb = kb.map(|_| {
            let bias: Vec<f32> = (0..rows * kv_len)
                .map(|i| if i % 3 == 1 { f32::NEG_INFINITY } else { 0.0 })
                .collect();
            let b = be.alloc(bias.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&bias)).unwrap();
            b
        });
        let ob = be
            .alloc(rows * nh * vhd * 4, BufferUsage::Readback)
            .unwrap();
        let mut binds = Bindings::new();
        binds.bind(q, qb.as_ref());
        binds.bind(k_cache, kcb.as_ref());
        binds.bind(wk_b, wkb.as_ref());
        binds.bind(wv_b, wvb.as_ref());
        if let (Some(id), Some(buf)) = (sk, skb.as_ref()) {
            binds.bind(id, buf.as_ref());
        }
        if let (Some(id), Some(buf)) = (kb, kbb.as_ref()) {
            binds.bind(id, buf.as_ref());
        }
        binds.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &binds).expect("execute mla");
        let mut out = vec![0f32; rows * nh * vhd];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    for (label, rows, pos) in [
        ("decode", 1usize, kv_len - 1),
        ("prefill", 4usize, kv_len - 4),
    ] {
        let cpu_plain = run_case(&cpu, rows, pos, 10000.0, false, false);
        let cpu_sinks = run_case(&cpu, rows, pos, 10000.0, true, false);
        let cpu_norope = run_case(&cpu, rows, pos, 0.0, false, false);
        let cpu_both = run_case(&cpu, rows, pos, 0.0, true, false);
        let cpu_both_bias = run_case(&cpu, rows, pos, 0.0, true, true);

        // Well-posedness: sinks and no-rope each materially alter the output.
        assert!(
            maxerr(&cpu_plain, &cpu_sinks) > 1e-2,
            "Mla {label}: sinks did not move CPU output"
        );
        assert!(
            maxerr(&cpu_plain, &cpu_norope) > 1e-2,
            "Mla {label}: theta==0.0 did not move CPU output"
        );
        assert!(
            maxerr(&cpu_norope, &cpu_both) > 1e-2,
            "Mla {label}: sinks on norope did not move CPU output"
        );

        for (tier, vk) in [("mla_sg", &vk_sg), ("mla_scalar", &vk_scalar)] {
            for (name, theta, use_sinks, use_bias, want) in [
                ("sinks", 10000.0, true, false, &cpu_sinks),
                ("norope", 0.0, false, false, &cpu_norope),
                ("norope+sinks", 0.0, true, false, &cpu_both),
                ("norope+sinks+bias", 0.0, true, true, &cpu_both_bias),
            ] {
                let got = run_case(vk, rows, pos, theta, use_sinks, use_bias);
                let e = maxerr(&got, want);
                println!("Mla {label} {tier} {name}: max_err={e:e}");
                assert!(
                    e < 5e-4,
                    "Mla {label} {tier} {name}: Vulkan vs CPU max_err={e:e}"
                );
            }
        }
    }
    let built = vk_sg.built_kernel_names();
    assert!(
        built.contains(&"mla_sg_sinks")
            && built.contains(&"mla_sg_norope")
            && built.contains(&"mla_sg_norope_sinks")
            && built.contains(&"mla_sg_norope_bias_sinks"),
        "expected fast mla_sg sinks/norope kernels, got {built:?}"
    );
}
