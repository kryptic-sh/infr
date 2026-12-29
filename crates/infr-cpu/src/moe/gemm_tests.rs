use super::*;
use crate::kernels::{vec_dot_hi, vec_dot_q4k, vec_dot_q5k, vec_dot_q6k};
use crate::quant::{Q8, quantize_q8};
use crate::repack::{MAX_TILE_TOKENS, packed_min_tokens};
use crate::synth::det_quant_rows;

/// Each task list covers every output row of every bucket exactly once, in 8-aligned chunks
/// of at most [`GEMM_TASK_ROWS`] rows, each bucket's chunks in row order; the buckets in
/// expert order, or largest first with equal ones in expert order.
#[test]
fn gemm_tasks_cover_every_row_once_in_either_order() {
    let counts = [3usize, 50, 1, 50, 0, 7];
    let out_f = 150usize;
    for (largest_first, want) in [
        (false, vec![0, 1, 2, 3, 4, 5]),
        (true, vec![1, 3, 5, 0, 2, 4]),
    ] {
        let tasks = gemm_tasks(&counts, out_f, largest_first);
        let mut seen = vec![vec![0u8; out_f]; counts.len()];
        for &(b, o0, o1) in &tasks {
            let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
            assert!(o0.is_multiple_of(8) && o0 < o1 && o1 - o0 <= GEMM_TASK_ROWS);
            for s in &mut seen[b][o0..o1] {
                *s += 1;
            }
        }
        assert!(seen.iter().flatten().all(|&n| n == 1), "{seen:?}");
        let mut runs: Vec<usize> = tasks.iter().map(|&(b, ..)| b as usize).collect();
        runs.dedup();
        assert_eq!(runs, want, "largest_first={largest_first}");
        for w in tasks.windows(2) {
            if w[0].0 == w[1].0 {
                assert_eq!(w[0].2, w[1].1, "a bucket's chunks run in row order");
            }
        }
    }
}

/// An expert bank's GEMM gives the same bits under every token blocking, every count of held
/// rows and every packed token tile as unblocked at the narrowest tile
/// ([`ExpertBlocking::NONE`], whose bits the tests below hold to the single-token kernels),
/// at every x86-64 tier the host has, on every route that holds rows:
/// the packed GEMM (Q4_K, Q5_K, and Q6_K at its threshold) and the cached Q4_K pack at AVX-512
/// VNNI, and the decode-once kernels (Q6_K from AVX2, Q4_K and Q8_0 below AVX-512, Q5_0 below
/// VNNI). The blockings take one token at a time, sizes that do not divide the bucket, and the
/// whole bucket; the held rows one group, two, and more than the o-range has. The o-range
/// starts past the first 8-row group and ends in a partial one, and the activations carry
/// sparse parts. `expert_route` must pick the route a table of the rules written here gives,
/// and each call must report blocking on that route exactly where its bucket is past one
/// token block.
#[cfg(target_arch = "x86_64")]
#[test]
fn expert_gemm_range_is_bit_identical_under_every_blocking() {
    use crate::quant::{Q8x32, quantize_q8_32};
    use crate::simd::with_tier;
    use crate::synth::{spiky_row, synth_weights};
    use infr_core::simd::SimdTier;
    let out_f = 44usize;
    let (o0, o1) = (8usize, out_f);
    let plain = |r: usize, in_f: usize| -> Vec<f32> {
        (0..in_f)
            .map(|i| (((i * 29 + r * 13) % 97) as f32 - 48.0) / 31.0)
            .collect()
    };
    let has_avx2 = is_x86_feature_detected!("avx2");
    let mut ran = 0usize;
    for tier in SimdTier::ALL.into_iter().filter(|t| t.supported()) {
        let (avx2, avx512, vnni) = (
            tier >= SimdTier::Avx2,
            tier >= SimdTier::Avx512,
            tier >= SimdTier::Avx512Vnni,
        );
        for (dt, kind, in_f, pack) in [
            (DType::Q4K, ActsKind::Super, 768usize, false),
            (DType::Q4K, ActsKind::Super, 768, true),
            (DType::Q5K, ActsKind::Super, 768, false),
            (DType::Q6K, ActsKind::Super, 768, false),
            (DType::Q8_0, ActsKind::Super, 768, false),
            (DType::Q5_0, ActsKind::Blk32, 288, false),
            (DType::Q8_0, ActsKind::Blk32, 288, false),
        ] {
            if pack && !has_avx2 {
                continue;
            }
            let w = synth_weights(dt, out_f, in_f, 0x5d, &[(1.0, 1.0), (-0.5, 2.0)]);
            // SAFETY: AVX2 checked above.
            let q4k_pack = pack.then(|| unsafe { crate::repack::q4k_pack(&w, in_f, out_f) });
            for count in [2usize, 19] {
                let (q8s, q832): (Vec<Q8>, Vec<Q8x32>) = match kind {
                    ActsKind::Super => (
                        (0..count)
                            .map(|r| quantize_q8(&spiky_row(r, in_f)))
                            .collect(),
                        Vec::new(),
                    ),
                    _ => (
                        Vec::new(),
                        (0..count)
                            .map(|r| quantize_q8_32(&plain(r, in_f)))
                            .collect(),
                    ),
                };
                let acts = match kind {
                    ActsKind::Super => ExpertActs::Super(&q8s),
                    _ => ExpertActs::Blk32(&q832),
                };
                // The route, from the rules: the packed GEMM at VNNI (Q6_K from its threshold,
                // Q4_K on its pack where it has one), the decode-once kernels of Q6_K from
                // AVX2, Q4_K and Q8_0 below AVX-512, and Q5_0 below VNNI.
                let want_route = match (kind, dt) {
                    (ActsKind::Super, DType::Q4K) if vnni && pack => ExpertRoute::PackedCached,
                    (ActsKind::Super, DType::Q4K | DType::Q5K) if vnni => ExpertRoute::Packed,
                    (ActsKind::Super, DType::Q6K)
                        if vnni && count >= crate::repack::Q6K_PACKED_MIN_TOKENS =>
                    {
                        ExpertRoute::Packed
                    }
                    (ActsKind::Super, DType::Q4K | DType::Q8_0) if avx2 && !avx512 => {
                        ExpertRoute::DecodeOnce(dt)
                    }
                    (ActsKind::Super, DType::Q6K) if avx2 => ExpertRoute::DecodeOnce(dt),
                    (ActsKind::Blk32, DType::Q5_0) if avx2 && !vnni => ExpertRoute::DecodeOnce(dt),
                    _ => ExpertRoute::Fixed,
                };
                let (route, _) = with_tier(tier, || {
                    expert_route::<true>(dt, kind, in_f, count, q4k_pack.is_some())
                });
                let at = format!("{dt:?} pack={pack} {tier:?} count={count}");
                assert_eq!(route, want_route, "{at}: route");
                let gemm = |blk: ExpertBlocking, tile: PackedTile| {
                    let mut out_t = vec![f32::NAN; (o1 - o0) * count];
                    let (blocked, _) = with_tier(tier, || {
                        expert_gemm_range::<true>(
                            &w,
                            dt,
                            in_f,
                            out_f,
                            &acts,
                            q4k_pack.as_ref(),
                            blk,
                            tile,
                            o0,
                            o1,
                            &mut out_t,
                        )
                    });
                    (out_t, blocked)
                };
                let (want, blocked) = gemm(ExpertBlocking::NONE, PackedTile::T4);
                assert_eq!(blocked, ExpertRoute::Fixed, "{at}: unblocked");
                let blockings = [1usize, 2, 3, 5, 7, count].into_iter().flat_map(|t| {
                    [8usize, 16, 64].map(|h| ExpertBlocking {
                        tokens: t,
                        held_rows: h,
                    })
                });
                for (blk, tile) in std::iter::once(ExpertBlocking::NONE)
                    .chain(blockings)
                    .flat_map(|b| PackedTile::ALL.map(|t| (b, t)))
                {
                    let (tokens, held_rows) = (blk.tokens, blk.held_rows);
                    let (got, blocked) = gemm(blk, tile);
                    let at = format!("{at} tokens={tokens} held={held_rows} tile={tile}");
                    let want_blocked = if count > tokens {
                        want_route
                    } else {
                        ExpertRoute::Fixed
                    };
                    assert_eq!(blocked, want_blocked, "{at}: the route it ran blocked on");
                    ran += usize::from(blocked != ExpertRoute::Fixed);
                    for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "{at}: row {} token {}: got {g}, unblocked {e}",
                            o0 + i / count,
                            i % count
                        );
                    }
                }
            }
        }
    }
    assert!(ran > 0, "no call ran blocked");
}

/// An expert bank's GEMM on `Q8` activations (Q4_K, Q5_K, Q6_K, Q8_0) gives, on every
/// element, the one-row dense kernel plus the sparse part by the reference sparse dot
/// (`vec_dot_hi_reference`), at bucket sizes 1, 2, 5 and 19 (both sides of
/// the packed thresholds) and an o-range that starts past the first 8-row tile and ends in a
/// partial one, on rows of every spike pattern (`synth::spike_patterns`).
#[test]
fn expert_gemm_range_adds_the_reference_sparse_dot_bitwise() {
    use crate::kernels::{vec_dot_hi_reference, vec_dot_q8_any};
    use crate::synth::{spiky_row, synth_weights};
    let (in_f, out_f) = (768usize, 28usize);
    let mut split = 0usize;
    for dt in [DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8_0] {
        let w = synth_weights(dt, out_f, in_f, 0x3c, &[(1.0, 1.0), (-0.5, 2.0)]);
        let bpr = w.len() / out_f;
        for count in [1usize, 2, 5, 19] {
            let q8s: Vec<Q8> = (0..count)
                .map(|r| quantize_q8(&spiky_row(r, in_f)))
                .collect();
            let (o0, o1) = (8, out_f);
            let mut out_t = vec![f32::NAN; (o1 - o0) * count];
            expert_gemm_range::<false>(
                &w,
                dt,
                in_f,
                out_f,
                &ExpertActs::Super(&q8s),
                None,
                ExpertBlocking::NONE,
                PackedTile::T8,
                o0,
                o1,
                &mut out_t,
            );
            for o in o0..o1 {
                let row = &w[o * bpr..(o + 1) * bpr];
                for (r, q8) in q8s.iter().enumerate() {
                    let dense = vec_dot_q8_any::<false>(dt, row, q8, in_f);
                    let want = if q8.hi.is_empty() {
                        dense
                    } else {
                        split += 1;
                        dense + vec_dot_hi_reference::<false>(dt, row, q8, in_f)
                    };
                    let got = out_t[(o - o0) * count + r];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dt:?} count={count} o={o} r={r}: got {got}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// An expert bank's GEMM on `Q8x32` activations (`Q5_0`, and `Q8_0` at a non-256-multiple width)
/// gives, on every element, the dense `blk32` kernel plus `vec_dot_hi_32_reference`, at bucket
/// sizes 1, 2, 5 and 19 and an o-range starting past the first 8-row tile and ending in a partial
/// one, on spiky rows.
#[test]
fn expert_gemm_range_blk32_adds_the_reference_sparse_dot_bitwise() {
    use crate::kernels::{vec_dot_hi_32_reference, vec_dot_q5_0_32_batch, vec_dot_q8_0_32_batch};
    use crate::quant::{Q8x32, quantize_q8_32};
    use crate::synth::{spiky_row, synth_weights};
    let (in_f, out_f) = (640usize, 28usize);
    let mut split = 0usize;
    for dt in [DType::Q5_0, DType::Q8_0] {
        let w = synth_weights(dt, out_f, in_f, 0x4d, &[(1.0, 1.0), (-0.5, 2.0)]);
        let bpr = w.len() / out_f;
        for count in [1usize, 2, 5, 19] {
            let q8s: Vec<Q8x32> = (0..count)
                .map(|r| quantize_q8_32(&spiky_row(r, in_f)))
                .collect();
            let (o0, o1) = (8, out_f);
            let mut out_t = vec![f32::NAN; (o1 - o0) * count];
            expert_gemm_range::<false>(
                &w,
                dt,
                in_f,
                out_f,
                &ExpertActs::Blk32(&q8s),
                None,
                ExpertBlocking::NONE,
                PackedTile::T8,
                o0,
                o1,
                &mut out_t,
            );
            for o in o0..o1 {
                let row = &w[o * bpr..(o + 1) * bpr];
                for (r, q8) in q8s.iter().enumerate() {
                    let mut dense = [0f32; 1];
                    match dt {
                        DType::Q5_0 => {
                            vec_dot_q5_0_32_batch::<false>(
                                row,
                                std::slice::from_ref(q8),
                                in_f,
                                &mut dense,
                            );
                        }
                        DType::Q8_0 => {
                            vec_dot_q8_0_32_batch::<false>(
                                row,
                                std::slice::from_ref(q8),
                                in_f,
                                &mut dense,
                            );
                        }
                        _ => unreachable!(),
                    }
                    let want = if q8.hi.is_empty() {
                        dense[0]
                    } else {
                        split += 1;
                        dense[0] + vec_dot_hi_32_reference::<false>(dt, row, q8, in_f)
                    };
                    let got = out_t[(o - o0) * count + r];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dt:?} count={count} o={o} r={r}: got {got}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// An expert bank's K-quant GEMM gives the single-token kernel's bits for every bucket size
/// and packed token tile, on both sides of each dtype's packed threshold
/// (`packed_min_tokens`) — a bucket of one routed token is common — and for an o-range that
/// starts past the first 8-row tile and ends in a partial one. Every third row splits
/// (`Q8::hi`): its value is the dense kernel's plus `vec_dot_hi`.
#[test]
fn expert_gemm_range_matches_the_single_token_kernels_bitwise() {
    let (in_f, out_f) = (512usize, 28usize);
    let nb = in_f / 256;
    let mut split = 0usize;
    for (dt, blk, d_offs) in [
        (DType::Q4K, 144usize, &[0usize, 2][..]),
        (DType::Q5K, 176, &[0, 2]),
        (DType::Q6K, 210, &[208]),
    ] {
        let w = det_quant_rows(out_f, nb, blk, d_offs, 7 + blk as u64);
        let bpr = w.len() / out_f;
        let min = packed_min_tokens(dt);
        // Past one and two of the widest tiles; both counts leave a remainder at every width.
        let mut counts = vec![1, min, MAX_TILE_TOKENS + 3, 2 * MAX_TILE_TOKENS + 1];
        if min > 1 {
            counts.push(min - 1);
        }
        for (count, tile) in counts
            .into_iter()
            .flat_map(|c| PackedTile::ALL.map(|t| (c, t)))
        {
            let q8s: Vec<Q8> = (0..count)
                .map(|r| {
                    // Every third row carries first-token spikes, so it splits.
                    let x: Vec<f32> = (0..in_f)
                        .map(|i| match (r % 3, i) {
                            (1, 5) => 900.0,
                            (1, 300) => -350.0,
                            _ => (((i + 31 * r) * 29 % 97) as f32 - 48.0) / 13.0,
                        })
                        .collect();
                    quantize_q8(&x)
                })
                .collect();
            let (o0, o1) = (8, out_f);
            let mut out_t = vec![f32::NAN; (o1 - o0) * count];
            expert_gemm_range::<false>(
                &w,
                dt,
                in_f,
                out_f,
                &ExpertActs::Super(&q8s),
                None,
                ExpertBlocking::NONE,
                tile,
                o0,
                o1,
                &mut out_t,
            );
            for o in o0..o1 {
                let row = &w[o * bpr..(o + 1) * bpr];
                for (r, q8) in q8s.iter().enumerate() {
                    let dense = match dt {
                        DType::Q4K => vec_dot_q4k::<false>(row, q8, in_f),
                        DType::Q5K => vec_dot_q5k::<false>(row, q8, in_f),
                        _ => vec_dot_q6k::<false>(row, q8, in_f),
                    };
                    let want = if q8.hi.is_empty() {
                        dense
                    } else {
                        split += 1;
                        dense + vec_dot_hi(dt, row, q8, in_f)
                    };
                    let got = out_t[(o - o0) * count + r];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dt:?} count={count} tile={tile} o={o} r={r}: got {got}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// `super_blocked` refuses a packed route at a tier below the one its GEMM needs, whatever chose
/// the route.
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "super_blocked: a packed route needs")]
fn super_blocked_refuses_a_packed_route_without_vnni() {
    crate::simd::with_tier(infr_core::simd::SimdTier::Scalar, || {
        super_blocked::<true>(
            ExpertRoute::Packed,
            &[],
            DType::Q4K,
            256,
            8,
            &[],
            None,
            ExpertBlocking::NONE,
            PackedTile::ALL[0],
            0,
            0,
            &mut [],
            &|_, _| {},
        );
    });
}
