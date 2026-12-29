use super::*;
use crate::kernels::{vec_dot_q4k, vec_dot_q5k, vec_dot_q6k};
use crate::synth::det_quant_rows;
use crate::tests::f32_bytes;
use infr_core::tensor::TensorDesc;

/// `linear_packed` refuses a tier below the one its GEMM needs, whatever its caller checked.
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "linear_packed: the packed GEMM needs")]
fn linear_packed_refuses_a_tier_without_vnni() {
    let be = CpuBackend::new();
    crate::simd::with_tier(infr_core::simd::SimdTier::Scalar, || {
        be.linear_packed::<true>(DType::Q4K, &[], 256, 8, &[], &mut [], None);
    });
}

/// The packed prefill Linear writes the row-major output directly, with an `out_f % 8` tail
/// on the per-row kernels: every element must be the single-token kernel's bits, for every
/// dtype it takes, every token tile (`kernels.cpu.packed_tile`, unset and each width), a
/// token count that is not a whole number of any width's tiles, and a scratch group reused
/// across calls of different widths (it must not leak the previous call's rows).
#[cfg(target_arch = "x86_64")]
#[test]
fn linear_packed_matches_the_single_token_kernels_bitwise() {
    let (out_f, m) = (20usize, 2 * repack::MAX_TILE_TOKENS + 1);
    assert!(out_f % 8 != 0);
    assert!(
        repack::PackedTile::ALL
            .iter()
            .all(|t| m > t.tokens() && m % t.tokens() != 0)
    );
    for tile in std::iter::once(None).chain(repack::PackedTile::ALL.map(Some)) {
        // One backend per tile, so its pool threads' scratch groups serve every call below.
        let mut cfg = Config::default();
        cfg.kernels.cpu.packed_tile = tile;
        let be = CpuBackend::new_with(Arc::new(cfg));
        for (dt, in_f) in [
            (DType::Q4K, 512usize),
            (DType::Q4K, 256),
            (DType::Q4K, 768),
            (DType::Q5K, 512),
            (DType::Q5K, 256),
            (DType::Q6K, 512),
        ] {
            if !linear_packed_ok::<false>(dt, in_f, out_f, m) {
                // Only AVX-512 VNNI hosts take this route; others run the per-row kernels,
                // which `linear_prefill_matches_the_single_token_kernels_bitwise` covers.
                infr_testkit::note_skip(&"linear_packed: this CPU lacks AVX-512BW + AVX-512 VNNI");
                return;
            }
            let nb = in_f / 256;
            let w = match dt {
                DType::Q4K => det_quant_rows(out_f, nb, 144, &[0, 2], in_f as u64),
                DType::Q5K => det_quant_rows(out_f, nb, 176, &[0, 2], in_f as u64),
                _ => det_quant_rows(out_f, nb, 210, &[208], in_f as u64),
            };
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
                .collect();
            let q8s: Vec<Q8> = x.chunks(in_f).map(quantize_q8).collect();
            let mut out = vec![f32::NAN; m * out_f];
            be.linear_packed::<false>(dt, &w, in_f, out_f, &q8s, &mut out, None);
            let bpr = w.len() / out_f;
            for o in 0..out_f {
                let row = &w[o * bpr..(o + 1) * bpr];
                for (r, q8) in q8s.iter().enumerate() {
                    let want = match dt {
                        DType::Q4K => vec_dot_q4k::<false>(row, q8, in_f),
                        DType::Q5K => vec_dot_q5k::<false>(row, q8, in_f),
                        _ => vec_dot_q6k::<false>(row, q8, in_f),
                    };
                    let got = out[r * out_f + o];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{dt:?} in_f={in_f} tile {tile:?} o={o} r={r}: got {got}, want {want}"
                    );
                }
            }
        }
    }
}

/// A prefill `Op::Linear` of `m` tokens through `execute`, returning its `[m, out_f]` output.
fn run_linear(dt: DType, w: &[u8], x: &[f32], m: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    run_linear_on(&CpuBackend::new(), dt, w, x, m, in_f, out_f)
}

/// [`run_linear`] on `be`.
fn run_linear_on(
    be: &CpuBackend,
    dt: DType,
    w: &[u8],
    x: &[f32],
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Vec<f32> {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let up = |bytes: &[u8]| {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (xb, wb) = (up(&f32_bytes(x)), up(w));
    let ob = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(xi, xb.as_ref());
    b.bind(wi, wb.as_ref());
    b.bind(dst, ob.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap();
    let mut bytes = vec![0u8; m * out_f * 4];
    be.download(ob.as_ref(), &mut bytes).unwrap();
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Every `Op::Linear` route that adds a sparse activation part (one row; the batch kernels,
/// tiles and packed GEMM with their row-major and o-major adds) gives, on every element, the
/// one-row dense kernel plus the sparse part dotted by the reference sparse dot
/// (`vec_dot_hi_reference`), for every format that takes `Q8` activations, at 1, 2, 5 and 19
/// rows, on rows of every spike pattern (`synth::spike_patterns`) and some with none.
#[test]
fn linear_routes_add_the_reference_sparse_dot_bitwise() {
    use crate::kernels::{vec_dot_hi_reference, vec_dot_q8_any};
    use crate::synth::{Q8_DTYPES, spiky_row, synth_weights};
    let (in_f, out_f) = (768usize, 19usize);
    let row = |r: usize| -> Vec<f32> {
        if r % 4 == 3 {
            (0..in_f)
                .map(|i| ((i * 7 + r) % 23) as f32 / 9.0 - 1.2)
                .collect()
        } else {
            spiky_row(r, in_f)
        }
    };
    let mut split = 0usize;
    for dt in Q8_DTYPES {
        let w = synth_weights(
            dt,
            out_f,
            in_f,
            0x7a,
            &[(1.0, 1.0), (-0.5, 2.0), (3.0, 0.0)],
        );
        let bpr = w.len() / out_f;
        for m in [1usize, 2, 5, 19] {
            let xs: Vec<Vec<f32>> = (0..m).map(row).collect();
            let got = run_linear(dt, &w, &xs.concat(), m, in_f, out_f);
            for (r, x) in xs.iter().enumerate() {
                let q8 = quantize_q8(x);
                for o in 0..out_f {
                    let wr = &w[o * bpr..(o + 1) * bpr];
                    let dense = vec_dot_q8_any::<false>(dt, wr, &q8, in_f);
                    let want = if q8.hi.is_empty() {
                        dense
                    } else {
                        split += 1;
                        dense + vec_dot_hi_reference::<false>(dt, wr, &q8, in_f)
                    };
                    let g = got[r * out_f + o];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{dt:?} m={m} row {r} o={o}: got {g}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// Every `Op::Linear` route on `Q8x32` activations (one row, prefill batch, and Q5_0 decode-once)
/// gives, on every element, the dense `blk32` kernel plus `vec_dot_hi_32_reference`, for every
/// format that takes `Q8x32` activations (`Q8_0` at non-256-multiple width included), at 1, 2, 5
/// and 19 rows, mixing spiky and ordinary rows.
#[test]
fn linear_blk32_routes_add_the_reference_sparse_dot_bitwise() {
    use crate::kernels::vec_dot_hi_32_reference;
    use crate::synth::{Q8_32_DTYPES, spiky_row, synth_weights};
    let (in_f, out_f) = (640usize, 19usize);
    let row = |r: usize| -> Vec<f32> {
        if r % 4 == 3 {
            (0..in_f)
                .map(|i| ((i * 7 + r) % 23) as f32 / 9.0 - 1.2)
                .collect()
        } else {
            spiky_row(r, in_f)
        }
    };
    let mut split = 0usize;
    for dt in Q8_32_DTYPES {
        let kernel = blk32_batch::<false>(dt, in_f).expect("blk32 dtype");
        let w = synth_weights(
            dt,
            out_f,
            in_f,
            0x8b,
            &[(1.0, 1.0), (-0.5, 2.0), (3.0, 0.0)],
        );
        let bpr = w.len() / out_f;
        for m in [1usize, 2, 5, 19] {
            let xs: Vec<Vec<f32>> = (0..m).map(row).collect();
            let got = run_linear(dt, &w, &xs.concat(), m, in_f, out_f);
            for (r, x) in xs.iter().enumerate() {
                let q8 = quantize_q8_32(x);
                for o in 0..out_f {
                    let wr = &w[o * bpr..(o + 1) * bpr];
                    let mut dense = [0f32; 1];
                    kernel(wr, std::slice::from_ref(&q8), in_f, &mut dense);
                    let want = if q8.hi.is_empty() {
                        dense[0]
                    } else {
                        split += 1;
                        dense[0] + vec_dot_hi_32_reference::<false>(dt, wr, &q8, in_f)
                    };
                    let g = got[r * out_f + o];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{dt:?} m={m} row {r} o={o}: got {g}, want {want}"
                    );
                }
            }
        }
    }
    assert!(split > 0, "no row split");
}

/// Prefill `Op::Linear` on K-quant weights gives the single-token kernel's bits on every
/// element, whichever route this host takes: the packed GEMM (AVX-512 VNNI) or the per-row
/// batch kernels (any other CPU), and on both sides of each dtype's packed threshold
/// (`repack::packed_min_tokens`). On a VNNI host it also checks that each count takes the
/// route its threshold says. The thresholds' values are measurements, recorded where they
/// are defined; this test follows whatever they are set to.
#[test]
fn linear_prefill_matches_the_single_token_kernels_bitwise() {
    let (in_f, out_f) = (512usize, 20usize);
    let nb = in_f / 256;
    for (dt, blk, d_offs) in [
        (DType::Q4K, 144usize, &[0usize, 2][..]),
        (DType::Q5K, 176, &[0, 2]),
        (DType::Q6K, 210, &[208]),
    ] {
        let min = repack::packed_min_tokens(dt);
        let w = det_quant_rows(out_f, nb, blk, d_offs, blk as u64);
        // Below the threshold (when there is a below: prefill starts at two tokens), at it,
        // and past a whole number of the widest GEMM tiles.
        let mut counts = vec![min.max(2), 2 * repack::MAX_TILE_TOKENS + 1];
        if min > 2 {
            counts.push(min - 1);
        }
        for m in counts {
            let packed = linear_packed_ok::<false>(dt, in_f, out_f, m);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") {
                assert_eq!(packed, m >= min, "{dt:?} m={m}: wrong route");
            } else {
                eprintln!("{dt:?} m={m}: no AVX-512 VNNI, per-row kernels only");
            }
            let x: Vec<f32> = (0..m * in_f)
                .map(|i| ((i * 29 % 97) as f32 - 48.0) / 13.0)
                .collect();
            let got = run_linear(dt, &w, &x, m, in_f, out_f);
            let bpr = w.len() / out_f;
            for (r, xr) in x.chunks(in_f).enumerate() {
                let q8 = quantize_q8(xr);
                for o in 0..out_f {
                    let row = &w[o * bpr..(o + 1) * bpr];
                    let want = match dt {
                        DType::Q4K => vec_dot_q4k::<false>(row, &q8, in_f),
                        DType::Q5K => vec_dot_q5k::<false>(row, &q8, in_f),
                        _ => vec_dot_q6k::<false>(row, &q8, in_f),
                    };
                    let g = got[r * out_f + o];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "{dt:?} m={m} packed={packed} o={o} r={r}: got {g}, want {want}"
                    );
                }
            }
        }
    }
}

/// Whether a prefill `Op::Linear` of `m` tokens over a `dt` weight of `in_f` inputs and
/// `out_f` rows runs on the decode-once kernels (`CpuBackend::linear_rows`), at the tier this
/// process runs at (so under `INFR_CPU_MAX_TIER` too), written from the route's rules rather
/// than its code: not on the packed GEMM, Q4_K only where its tiles do not take it, and Q8_0
/// only below AVX-512 (`q8_0_decodes_once`).
fn decodes_once(dt: DType, in_f: usize, out_f: usize, m: usize, per_row: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let packed = !per_row
            && matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K)
            && out_f >= 8
            && in_f.is_multiple_of(256)
            && m >= repack::packed_min_tokens(dt)
            && simd::vnni::<true>();
        simd::avx2::<true>()
            && !packed
            && match dt {
                DType::Q8_0 => in_f.is_multiple_of(256) && !simd::avx512::<true>(),
                DType::Q6K => in_f.is_multiple_of(256),
                DType::Q5_0 => in_f.is_multiple_of(32),
                DType::Q4K => in_f.is_multiple_of(256) && (!simd::avx512::<true>() || out_f < 2),
                _ => false,
            }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dt, in_f, out_f, m, per_row);
        false
    }
}

/// The prefill `Op::Linear` gives the same bits under every cache blocking
/// (`kernels.cpu.prefill_*`, [`prefill`]) as under a fixed one (a task per eight rows, every token
/// in one block, one span), on every route: the packed GEMM where the host has AVX-512 VNNI, and on
/// every host the per-row int8 kernels on both activation layouts (Q8_0 also at a sub-256 `in_f`),
/// the 8-row Q4_K kernel, the per-row Q5_K and Q6_K kernels (a host with the packed GEMM is pinned
/// off it with `per_row_only`), the float dots, and the Q6_K count below its packed threshold.
/// Where the host has them, the decode-once kernels (`kernels::rows`: Q5_0, Q6_K, and Q8_0 and Q4_K
/// below AVX-512) take their formats, and the test checks each weight took the route it should. The
/// blockings include odd sizes, one token and one row at a time, blocks that do not divide the
/// token count, sizes far past the shape (which would wrap the task arithmetic and leave output
/// rows unwritten without the caps), and the automatic one. On the packed dtypes every blocking
/// also runs at every packed token tile (`kernels.cpu.packed_tile`, unset and each width), against
/// the fixed blocking at the narrowest. Activations carry sparse parts, and the weight has a row
/// tail past its last full group.
#[test]
fn linear_prefill_is_bit_identical_under_every_blocking() {
    use crate::synth::{Q8_DTYPES, spiky_row, synth_weights};
    let out_f = 37usize;
    let blockings: [(Option<usize>, Option<usize>, Option<usize>); 11] = [
        (Some(3), Some(2), Some(13)),
        (Some(5), Some(7), None),
        (None, Some(1), None),
        (Some(16), Some(5), Some(11)),
        (Some(24), Some(3), Some(7)),
        (Some(1), Some(1), Some(1)),
        (Some(1000), Some(4), Some(9)),
        (Some(40), Some(23), Some(2)),
        (Some(8), Some(6), None),
        (Some(1 << 62), Some(usize::MAX), Some(usize::MAX)),
        (None, None, None),
    ];
    use infr_core::simd::{SimdTier, SimdTierGuard};
    // The host's widest tier, then AVX2 where the host has more: the decode-once routes
    // differ between them (Q8_0's, Q4_K's), and `INFR_CPU_MAX_TIER` does not reach a backend
    // built from its own config. `SimdTierGuard` serializes this test against any concurrent
    // test in the binary that builds a backend or inspects the ceiling, and restores `None` on
    // drop. It cannot move to a binary of its own: it reads the backend's `#[cfg(test)]` fields
    // (`per_row_only`, `decoded_linears`).
    let _guard = SimdTierGuard::new();
    let ceiling_held = |tier: Option<SimdTier>| {
        if let Some(t) = tier {
            assert_eq!(infr_core::simd::active(), t, "the ceiling did not hold");
        }
    };
    let mut tiers: Vec<Option<SimdTier>> = vec![None];
    if cfg!(target_arch = "x86_64")
        && SimdTier::Avx2.supported()
        && infr_core::simd::active() > SimdTier::Avx2
    {
        tiers.push(Some(SimdTier::Avx2));
    }
    let backend = |tier: Option<SimdTier>,
                   b: (Option<usize>, Option<usize>, Option<usize>),
                   tile: Option<repack::PackedTile>,
                   per_row: bool| {
        let mut cfg = Config::default();
        cfg.kernels.cpu.max_tier = tier;
        cfg.kernels.cpu.packed_tile = tile;
        (
            cfg.kernels.cpu.prefill_rows,
            cfg.kernels.cpu.prefill_tokens,
            cfg.kernels.cpu.prefill_span_tokens,
        ) = b;
        let be = CpuBackend::new_with(Arc::new(cfg));
        ceiling_held(tier);
        be.per_row_only
            .store(per_row, std::sync::atomic::Ordering::Relaxed);
        be
    };
    // Three super-blocks a row, so a change in the order they are summed in shows.
    let mut cases: Vec<(DType, usize)> = Q8_DTYPES.iter().map(|&d| (d, 768)).collect();
    cases.extend(
        [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Iq4Nl,
            DType::Mxfp4,
            DType::Q2_0,
            DType::Pq2_0,
            DType::Ptq1_0,
            DType::Q1_0,
            DType::Pq1_0,
            DType::Nvfp4,
        ]
        .map(|d| (d, 512)),
    );
    cases.extend([(DType::Q8_0, 544), (DType::Q4_0, 544)]);
    let float = |dt: DType, in_f: usize| -> Vec<u8> {
        let v = (0..out_f * in_f).map(|i| ((i * 13 % 31) as f32 - 15.0) / 17.0);
        match dt {
            DType::F32 => v.flat_map(f32::to_le_bytes).collect(),
            DType::F16 => v
                .flat_map(|x| half::f16::from_f32(x).to_le_bytes())
                .collect(),
            _ => v
                .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
                .collect(),
        }
    };
    let mut floats = vec![
        (DType::F32, 512usize),
        (DType::F16, 512),
        (DType::Bf16, 512),
    ];
    cases.append(&mut floats);
    for (tier, (dt, in_f)) in tiers
        .iter()
        .flat_map(|&t| cases.iter().map(move |&c| (t, c)))
    {
        let w = if matches!(dt, DType::F32 | DType::F16 | DType::Bf16) {
            float(dt, in_f)
        } else {
            synth_weights(dt, out_f, in_f, 0x3c, &[(1.0, 1.0), (-0.5, 2.0)])
        };
        // Four tokens make the absurd blocking's task arithmetic wrap without the caps.
        let counts: &[usize] = if dt == DType::Q6K {
            &[2, 4, 29]
        } else {
            &[4, 29]
        };
        // The packed dtypes also run pinned to the per-row routes, and at every token tile.
        let packed_dt = matches!(dt, DType::Q4K | DType::Q5K | DType::Q6K);
        let pins: &[bool] = if packed_dt { &[false, true] } else { &[false] };
        let tiles: Vec<Option<repack::PackedTile>> = if packed_dt {
            std::iter::once(None)
                .chain(repack::PackedTile::ALL.map(Some))
                .collect()
        } else {
            vec![None]
        };
        for (&m, &per_row) in counts.iter().flat_map(|m| pins.iter().map(move |p| (m, p))) {
            let x: Vec<f32> = (0..m).flat_map(|r| spiky_row(r, in_f)).collect();
            let fixed = backend(
                tier,
                (Some(8), Some(usize::MAX), Some(usize::MAX)),
                Some(repack::PackedTile::T4),
                per_row,
            );
            let want = run_linear_on(&fixed, dt, &w, &x, m, in_f, out_f);
            ceiling_held(tier);
            drop(fixed);
            let decoded = decodes_once(dt, in_f, out_f, m, per_row);
            for (b, tile) in blockings
                .into_iter()
                .flat_map(|b| tiles.iter().map(move |&t| (b, t)))
            {
                // One backend (and its pool) alive at a time.
                let be = backend(tier, b, tile, per_row);
                let got = run_linear_on(&be, dt, &w, &x, m, in_f, out_f);
                ceiling_held(tier);
                let ran = be
                    .decoded_linears
                    .load(std::sync::atomic::Ordering::Relaxed);
                assert_eq!(
                    ran > 0,
                    decoded,
                    "{dt:?} in_f={in_f} m={m} per_row={per_row} tier {tier:?}: \
                     decode-once route ran {ran}x"
                );
                for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "{dt:?} in_f={in_f} m={m} per_row={per_row} tier {tier:?} \
                         blocking {b:?} tile {tile:?}: token {} row {}: got {g}, fixed {e}",
                        i / out_f,
                        i % out_f
                    );
                }
            }
        }
    }
}

/// Run one `Op::Linear` of `m` tokens whose weight is declared `[rows, in_f]`, its tensors all
/// zero.
fn run_zeroed_linear(
    dt: DType,
    m: usize,
    in_f: usize,
    rows: usize,
    out_f: usize,
) -> infr_core::error::Result<()> {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![rows, in_f], dt));
    g.label(w, "blk.0.ffn_up.weight");
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let be = CpuBackend::new();
    let (block, block_bytes) = infr_core::decode_spec::block_layout(dt);
    let wn = rows * in_f / block * block_bytes;
    let buf = |n| be.alloc(n, BufferUsage::Activations).unwrap();
    let (xb, wb, yb) = (buf(m * in_f * 4), buf(wn), buf(m * out_f * 4));
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref());
    b.bind(w, wb.as_ref());
    b.bind(dst, yb.as_ref());
    let plan = be.compile(&g)?;
    be.execute(plan.as_ref(), &b)
}

/// A prefill of no tokens has an empty output on every route: the float one, the native 32-block
/// one and the Q4_K one.
#[test]
fn a_linear_of_no_tokens_runs() {
    for (dt, in_f) in [(DType::F32, 32), (DType::Q8_0, 32), (DType::Q4K, 256)] {
        run_zeroed_linear(dt, 0, in_f, 8, 8).unwrap();
    }
}

/// An empty weight gives the row size nothing to be worked out from, so it is refused by name
/// rather than dividing by zero.
#[test]
fn a_linear_with_an_empty_weight_is_refused() {
    for (m, in_f, rows) in [(1, 0, 4), (2, 0, 4), (1, 32, 0), (2, 32, 0)] {
        let err = run_zeroed_linear(DType::F32, m, in_f, rows, rows)
            .expect_err("an empty weight ran")
            .to_string();
        assert!(
            err.contains("blk.0.ffn_up.weight") && err.contains("empty"),
            "m={m} in_f={in_f} rows={rows}: {err}"
        );
    }
}
