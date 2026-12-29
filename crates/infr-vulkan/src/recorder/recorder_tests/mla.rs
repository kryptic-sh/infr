//! MLA.

use super::*;

/// MLA (DeepSeek V2/V3 absorbed form) on the REAL Vulkan path, vs a CPU reference — the
/// smallest possible dispatch of `recorder.mla` (no model, no seam), on the DeepSeek-sized
/// shape `mla_parity` in infr-llama/tests/seam_op_parity/mla.rs uses. This is the regression test
/// for the "logical device has been lost" hang the kernel caused on RDNA3 (see the .comp's
/// header).
///
/// Run against BOTH tiers. They are separate SPIR-V with separate reductions and separate
/// softmax structure (`mla.comp`'s `-DMLA_SG`), and the shipped default only ever dispatches
/// one of them — so a scalar-only regression would otherwise sit unexecuted behind a knob
/// nothing exercises, which is the same thing as not having a fallback.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_matches_cpu_reference() {
    for sg in [true, false] {
        mla_matches_cpu_reference_at(sg);
    }
}

fn mla_matches_cpu_reference_at(sg: bool) {
    let be = be_with(|c| {
        c.tune
            .pin("mla.sg_enabled", if sg { "true" } else { "false" })
    });
    // Seam-family shape (rows=1 decode, ring cap=12) but with TWO attended keys (pos=1, causal)
    // so the absorbed-query scores actually shape the softmax — at kv_len=1 softmax is trivial
    // and the output is independent of q, which hid the wk_b transposition bug for months.
    // Exercises the ring-buffer path with cap > kv_len and the full shared-memory arrays.
    let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
        (1usize, 16usize, 512usize, 128usize, 64usize, 128usize);
    let cap_rows = 12usize; // ring capacity — bigger than kv_len
    let kv_len = 2usize; // attended keys dispatched (pos=1 causal → keys 0..=1)
    let key_len = kv_lora + qk_rope; // 576
    let q_head_dim = qk_nope + qk_rope; // 192
    let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt();
    let theta = 10000.0_f32;
    // Synthetic identity-ish wk_b/wv_b: wk_b[h] maps nope dims onto distinct latent slots,
    // wv_b[h] is a shifted identity — the CPU reference reproduces the same math.
    let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
    let s = kv_lora * qk_nope;
    for h in 0..nh {
        for a in 0..qk_nope {
            let slot = (h + 3 * a) % kv_lora;
            wk[h * s + slot * qk_nope + a] = 1.0;
        }
    }
    let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
    for h in 0..nh {
        let off = h * kv_lora * vhd;
        for a in 0..kv_lora.min(vhd) {
            wv[off + a * vhd + a] = 1.0;
        }
    }
    // Small, signed inputs, so the two keys' scores land within a few units of each other and
    // the softmax actually weighs them. With inputs in the thousands the scores sit orders of
    // magnitude apart, the softmax is a hard argmax, and the output is the winner's V whatever
    // the scores are — a kernel that mis-scaled every score then passed at an error of 0.
    let qi: Vec<f32> = (0..rows * nh * q_head_dim)
        .map(|i| ((i % 17) as f32 - 8.0) / 2.0)
        .collect();
    // Random-but-deterministic K rows (xorshift, multiples of 1/1024 below 1 in magnitude, so
    // the f16 cache cast is exact): a fixed column pattern makes every key row a constant
    // shift of the others, which once made the output invariant to a transposed wk_b. Random
    // rows make the scores, and hence the output, genuinely depend on the absorbed query.
    let mut rng = rngr::XorShift32::new(0x1234_5678);
    let mut ki = Vec::with_capacity(cap_rows * key_len);
    for _ in 0..cap_rows * key_len {
        ki.push(((rng.next_u32() % 1999) as f32 - 999.0) / 1024.0);
    }
    let bq = upf32(&be, &qi);
    let bwk = upf32(&be, &wk);
    let bwv = upf32(&be, &wv);
    // k_cache: allocate a REAL cache buffer and write it via rec.copy (the same f16 WriteKv
    // path the seam uses) INSIDE the same recorder as the mla — reproducing the real graph's
    // store→read hazard sequence.
    let s = kv_lora * qk_nope;
    let bk = be
        .alloc(cap_rows * key_len * 2, BufferUsage::KvCache)
        .unwrap();
    let ksrc = upf16(&be, &ki);
    let bo = be
        .alloc(rows * nh * vhd * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, cap_rows * key_len * 2);
    rec.mla(
        bq.as_ref(),
        bk.as_ref(),
        bwk.as_ref(),
        bwv.as_ref(),
        bo.as_ref(),
        rows as u32,
        kv_len as u32, // two DIFFERENT keys so the absorbed-query scores matter (kv_len=1 makes
        // softmax trivial and would hide a transposed wk_b)
        nh as u32,
        q_head_dim as u32,
        kv_lora as u32,
        qk_nope as u32,
        qk_rope as u32,
        vhd as u32,
        scale,
        1, // pos — causal: attends keys 0..=1
        0, // mask_type: causal
        0, // window
        theta,
        Some(&*be.rope_freq_table(theta, qk_rope).unwrap()),
        cap_rows as u32, // cache_cap_rows — ring capacity > kv_len
        0,               // canvas_lo — unused by the causal mask
        None,            // freq_factors — no YaRN divisors in the reference test
        None,            // key_bias — deepseek2 attends every causally-eligible key
        None,            // sinks — no attention sinks in the reference test
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; rows * nh * vhd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    // CPU reference: absorb → rope → SDPA → wv_b (see seam_op_parity/mla.rs mla_parity).
    let mut want = vec![0f32; rows * nh * vhd];
    for t in 0..rows {
        let abs_pos = 1u32; // pos = 1
        for h in 0..nh {
            let q_off = (t * nh + h) * q_head_dim;
            let mut q_full = vec![0f32; key_len];
            for j in 0..kv_lora {
                let mut acc = 0.0f32;
                for i in 0..qk_nope {
                    acc += wk[h * s + i + j * qk_nope] * qi[q_off + i];
                }
                q_full[j] = acc;
            }
            for p in 0..qk_rope / 2 {
                let ang = abs_pos as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                let (i0, i1) = (2 * p, 2 * p + 1);
                let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
            }
            let mut vacc = vec![0f32; kv_lora];
            let mut sumw = 0.0f32;
            // Two-pass with the true lmax (max over attended keys) for exact parity.
            let lo = 0usize;
            let hi = (abs_pos as usize + 1).min(kv_len);
            let mut lmax = f32::NEG_INFINITY;
            let mut scores = Vec::new();
            for j in lo..hi {
                let mut d = 0.0f32;
                for di in 0..key_len {
                    d += q_full[di] * ki[j * key_len + di];
                }
                d *= scale;
                lmax = lmax.max(d);
                scores.push(d);
            }
            for (jj, &d) in scores.iter().enumerate() {
                let p = (d - lmax).exp();
                sumw += p;
                for di in 0..kv_lora {
                    vacc[di] += p * ki[(lo + jj) * key_len + di];
                }
            }
            let inv = 1.0 / sumw.max(1e-20);
            for d in 0..vhd {
                let mut acc = 0.0f32;
                for i in 0..kv_lora {
                    acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                }
                want[t * nh * vhd + h * vhd + d] = acc;
            }
        }
    }
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    let tier = if sg { "mla_sg" } else { "mla" };
    println!("mla vulkan {tier} max_err={err:e}");
    assert!(err < 1e-4, "MLA vulkan {tier} diverges: max_err={err:e}");
}

/// One `mla_ring_and_mask_matches_cpu_reference` case.
struct MlaCase {
    name: &'static str,
    rows: usize,
    pos: u32,
    kv_len: usize,
    /// Ring row capacity. `cap < kv_len` is a genuinely WRAPPED cache, so `mla.comp`'s
    /// `(lo + jj) % cap` has to fold rather than being the identity it is at `cap >= kv_len`.
    cap: usize,
    /// 0 = causal, 1 = sliding window, 2 = canvas (see `mla.comp`'s `pc.mask_type`).
    mask_type: u32,
    window: u32,
    /// `AttnMask::Canvas { lo }`'s lower bound — read on `mask_type == 2` only.
    canvas_lo: u32,
}

/// `mla.comp` over the axes `mla_matches_cpu_reference` never moves: a WRAPPED ring cache
/// (`cache_cap_rows < kv_len`), `mask_type` 1 (sliding window) and 2 (canvas), and a `pos`
/// past the first.
///
/// The cache is filled by an explicit ring WRITER (absolute position `j` → row `j % cap`,
/// ascending), and the reference below reads keys by ABSOLUTE POSITION, never computing a row
/// index. Kernel and reference therefore agree only if the kernel's `(lo + jj) % cap` resolves
/// to the row the writer used — which is what makes the wrapped cases informative rather than
/// a restatement of the shader's own expression.
///
/// Dims are tiny (and mirror `infr-llama`'s `mla_mask_ring_parity` case for case) so a failure
/// is hand-checkable; `mla_matches_cpu_reference` above keeps the DeepSeek-sized dispatch that
/// guards the shared-memory/lane layout.
///
/// Run against BOTH tiers, for the reason `mla_matches_cpu_reference` gives.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_ring_and_mask_matches_cpu_reference() {
    for sg in [true, false] {
        mla_ring_and_mask_matches_cpu_reference_at(sg);
    }
}

fn mla_ring_and_mask_matches_cpu_reference_at(sg: bool) {
    let be = be_with(|c| {
        c.tune
            .pin("mla.sg_enabled", if sg { "true" } else { "false" })
    });
    // key_len = kv_lora + qk_rope must be EVEN: `kread2` addresses the f16 cache as u32-packed
    // PAIRS, so an odd row width would put a row's last element in a half-word past the end of
    // the allocation.
    let (nh, kv_lora, qk_nope, qk_rope, vhd) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let key_len = kv_lora + qk_rope; // 6
    let q_head_dim = qk_nope + qk_rope; // 4
    let scale = 1.0 / (q_head_dim as f32).sqrt();
    let theta = 10000.0f32;
    // One-hot wk_b/wv_b in the READ convention the shader uses (`i` / `a` the FAST dim).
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
    // One distinct key per absolute position. Values are 1/16ths, so the f16 cache round-trip
    // is EXACT and the tolerance is measuring the kernel, not the cast. They are also all
    // O(1), which keeps the softmax SOFT — under the near-one-hot softmax that large values
    // give, the output is just the winning key's V and adding or dropping a LOSING key (what
    // an off-by-one in `lo`/`hi` does) would leave the output unchanged.
    let key_at = |j: usize| -> Vec<f32> {
        (0..key_len)
            .map(|d| ((j * 7 + d * 3) % 13) as f32 / 16.0 + 0.125)
            .collect()
    };
    let q_at = |i: usize| ((i * 5 + 3) % 11) as f32 / 8.0 - 0.5;
    // Which ABSOLUTE positions a query at `abs` may attend to — stated from what each mask
    // MEANS, not from the shader's expression for it.
    let attends = |c: &MlaCase, abs: usize| {
        match c.mask_type {
            // Every earlier position plus its own.
            0 => 0..(abs + 1).min(c.kv_len),
            // The `window` most recent positions, its own included.
            1 => (abs + 1).saturating_sub(c.window as usize)..(abs + 1).min(c.kv_len),
            // One fixed span for EVERY row — `abs` is not consulted at all.
            _ => c.canvas_lo as usize..c.kv_len,
        }
    };

    let cases = [
        MlaCase {
            name: "causal pos=0, no wrap",
            rows: 2,
            pos: 0,
            kv_len: 2,
            cap: 2,
            mask_type: 0,
            window: 0,
            canvas_lo: 0,
        },
        MlaCase {
            name: "causal pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 0,
            window: 0,
            canvas_lo: 0,
        },
        MlaCase {
            name: "sliding window w=3, pos=3, no wrap",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 1,
            window: 3,
            canvas_lo: 0,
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
            mask_type: 1,
            window: 4,
            canvas_lo: 0,
        },
        MlaCase {
            name: "sliding window w=cap=5, wrapped ring",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask_type: 1,
            window: 5,
            canvas_lo: 0,
        },
        MlaCase {
            name: "canvas lo=0, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 2,
            window: 0,
            canvas_lo: 0,
        },
        // Canvas ignores `abs` entirely: both rows attend 2..5 even though their causal bounds
        // differ, and `pos` still moves the internal q_pe rope. `lo = 0` cannot see the
        // `pc.canvas_lo` field at all — the hardcoded `lo = 0u` this replaces passed that case.
        MlaCase {
            name: "canvas lo=2, pos=3",
            rows: 2,
            pos: 3,
            kv_len: 5,
            cap: 8,
            mask_type: 2,
            window: 0,
            canvas_lo: 2,
        },
        // A bounded canvas span over a WRAPPED ring: 9..14 is five positions in a cap=5 ring,
        // rows 4,0,1,2,3 — `lo` and `hi-1` on opposite sides of the wrap boundary. This is the
        // only span shape well defined over a wrap (a causal query would attend rows the
        // ring has already overwritten).
        MlaCase {
            name: "canvas lo=9, wrapped ring (straddles)",
            rows: 1,
            pos: 13,
            kv_len: 14,
            cap: 5,
            mask_type: 2,
            window: 0,
            canvas_lo: 9,
        },
    ];

    for c in cases {
        // Ring writer: absolute position j lands in row j % cap, ascending.
        let keys: Vec<Vec<f32>> = (0..c.kv_len).map(key_at).collect();
        let mut cache = vec![0f32; c.cap * key_len];
        for (j, k) in keys.iter().enumerate() {
            cache[(j % c.cap) * key_len..][..key_len].copy_from_slice(k);
        }
        // A ring holds only the last `cap` positions. If an attended position's row was reused
        // by a LATER one, the cache no longer holds the key the reference expects and the case
        // is asking a question with no answer — catch that here, not as a mystery max_err.
        for ti in 0..c.rows {
            let abs = c.pos as usize + ti;
            for j in attends(&c, abs) {
                let last = (0..c.kv_len)
                    .rfind(|p| p % c.cap == j % c.cap)
                    .expect("attended position is inside 0..kv_len");
                assert_eq!(
                    last, j,
                    "{}: attended position {j} was overwritten by {last} in the ring — the \
                     case attends a wider span than cap={} holds",
                    c.name, c.cap
                );
            }
        }
        let qi: Vec<f32> = (0..c.rows * nh * q_head_dim).map(q_at).collect();

        let bq = upf32(&be, &qi);
        let bwk = upf32(&be, &wk);
        let bwv = upf32(&be, &wv);
        let ksrc = upf16(&be, &cache);
        let bk = be.alloc(c.cap * key_len * 2, BufferUsage::KvCache).unwrap();
        let bo = be
            .alloc(c.rows * nh * vhd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        // Write the cache through `rec.copy` inside the SAME recorder as the mla, reproducing
        // the real graph's store→read hazard sequence (as `mla_matches_cpu_reference` does).
        rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, c.cap * key_len * 2);
        rec.mla(
            bq.as_ref(),
            bk.as_ref(),
            bwk.as_ref(),
            bwv.as_ref(),
            bo.as_ref(),
            c.rows as u32,
            c.kv_len as u32,
            nh as u32,
            q_head_dim as u32,
            kv_lora as u32,
            qk_nope as u32,
            qk_rope as u32,
            vhd as u32,
            scale,
            c.pos,
            c.mask_type,
            c.window,
            theta,
            Some(&*be.rope_freq_table(theta, qk_rope).unwrap()),
            c.cap as u32,
            c.canvas_lo,
            None,
            None,
            None,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; c.rows * nh * vhd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);

        // CPU reference: absorb → rope → SDPA over the attended ABSOLUTE positions → wv_b.
        let mut want = vec![0f32; c.rows * nh * vhd];
        for ti in 0..c.rows {
            let abs = c.pos as usize + ti;
            for h in 0..nh {
                let q_off = (ti * nh + h) * q_head_dim;
                let mut q_full = vec![0f32; key_len];
                for (j, qf) in q_full.iter_mut().enumerate().take(kv_lora) {
                    let mut acc = 0.0f32;
                    for i in 0..qk_nope {
                        acc += wk[h * kv_lora * qk_nope + i + j * qk_nope] * qi[q_off + i];
                    }
                    *qf = acc;
                }
                for p in 0..qk_rope / 2 {
                    let ang = abs as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                    let (i0, i1) = (2 * p, 2 * p + 1);
                    let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                    q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                    q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
                }
                let span = attends(&c, abs);
                let sc: Vec<f32> = span
                    .clone()
                    .map(|j| keys[j].iter().zip(&q_full).map(|(k, q)| k * q).sum::<f32>() * scale)
                    .collect();
                let lmax = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut vacc = vec![0f32; kv_lora];
                let mut sumw = 0.0f32;
                for (j, &d) in span.zip(&sc) {
                    let p = (d - lmax).exp();
                    sumw += p;
                    for (di, v) in vacc.iter_mut().enumerate() {
                        *v += p * keys[j][di];
                    }
                }
                let inv = 1.0 / sumw.max(1e-20);
                for d in 0..vhd {
                    let mut acc = 0.0f32;
                    for i in 0..kv_lora {
                        acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                    }
                    want[(ti * nh + h) * vhd + d] = acc;
                }
            }
        }
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        let tier = if sg { "mla_sg" } else { "mla" };
        println!(
            "mla vulkan {tier} {}: max_err={err:e}\n  got ={got:?}\n  want={want:?}",
            c.name
        );
        assert!(
            err < 1e-4,
            "MLA vulkan {tier} {} diverges: max_err={err:e}",
            c.name
        );
    }
}

/// `Recorder::mla` lays a head per `x` and a row per `y`, so the work bound can cut between any
/// two rows; with a side past the split point it takes `dispatch_wide`'s layout, and the shader
/// recovers the same (row, head) pairs from either, to the bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_grid_is_heads_by_rows_until_a_side_passes_the_split_point() {
    let (rows, nh, lora, nope, rope) = (4usize, 2usize, 8usize, 8usize, 8usize);
    let (key_len, qhd, kv_len) = (lora + rope, nope + rope, 6usize);
    let be = be_with(|_| {});
    let values = |n: usize| -> Vec<f32> { (0..n).map(|i| (i % 13) as f32 / 16.0).collect() };
    let q = upf32(&be, &values(rows * nh * qhd));
    let k = upf16(&be, &values(kv_len * key_len));
    let wk = upf32(&be, &values(nh * lora * nope));
    let wv = upf32(&be, &values(nh * lora * qhd));
    let rf = be.rope_freq_table(1e4, rope).unwrap();
    let run = |split| {
        let out = nan_buffer(&be, rows * nh * qhd * 4, BufferUsage::Readback);
        let (_, grids) = record_counting_grids(&be, split, |rec| {
            rec.mla(
                q.as_ref(),
                k.as_ref(),
                wk.as_ref(),
                wv.as_ref(),
                out.as_ref(),
                rows as u32,
                kv_len as u32,
                nh as u32,
                qhd as u32,
                lora as u32,
                nope as u32,
                rope as u32,
                qhd as u32,
                0.25,
                (kv_len - rows) as u32,
                0,
                0,
                1e4,
                Some(&*rf),
                kv_len as u32,
                0,
                None,
                None,
                None,
            );
        });
        let grids: Vec<[u32; 3]> = grids.into_iter().map(|(_, grid)| grid).collect();
        let bits: Vec<u32> = download_f32(&be, out.as_ref(), rows * nh * qhd)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        (grids, bits)
    };
    let (grid, by_rows) = run(None);
    assert_eq!(grid, [[nh as u32, rows as u32, 1]]);
    // Four rows are past a split point of three, so the eight groups go three to a row.
    let (grid, wide) = run(Some(3));
    assert_eq!(grid, [wide_grid((rows * nh) as u32, Some(3))]);
    assert!(by_rows.iter().all(|&b| f32::from_bits(b).is_finite()));
    assert_eq!(by_rows, wide);
}
