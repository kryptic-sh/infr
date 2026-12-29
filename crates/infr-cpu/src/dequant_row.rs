//! f32 dot of a quantized weight row against f32 activations, bit-identical to
//! `dot(&bytes_to_f32(row, dt), x)` but without materializing the dequantized row.
//!
//! The f32-activation expert GEMM (`ExpertActs::Raw`: banks with no int8 kernel, such as Q2_K and
//! Q3_K, and every bank in reference mode) dots every routed expert's rows for every token, and
//! decoding each row through `bytes_to_f32` there would cost a decode into the factored form and a
//! second expansion pass, each with its own allocations: the dominant cost of a CPU MoE decode.
//! Every weight quant (both the affine formats with a factored form and the per-block
//! codebook/ternary/FP4 formats) instead decodes here a span at a time on the stack to the same
//! bits through `infr_gguf::dequant`'s shared block decoders ([`decode_span`]), and the dot keeps
//! [`Dots::dot`]'s lane order.
use crate::bytes_to_f32;
use crate::kernels::{Dots, dot_scalar, fma_twin};
use infr_core::tensor::DType;
use infr_gguf::dequant::{
    dequant_affine_into, dequant_codebook_into, has_factored_form, is_block_codebook_quant,
};

/// Elements decoded per step: one K-quant super-block, or eight 32-element blocks.
const SPAN: usize = 256;

/// `col[r] = dot(dequant(row), x_r)` for every activation row `x_r` of `xin` (`[col.len(),
/// in_f]` row-major) — the same bits as `dot(&bytes_to_f32(row, dt), x_r)`, without materializing
/// the dequantized row. Every per-block weight quant (affine, IQ, TQ, FP4, and 1/2-bit) decodes
/// one [`SPAN`] at a time into a stack buffer and feeds it straight into each row's accumulators;
/// any non-block dtype (such as `I2S`) takes that reference expression directly. `accs` is
/// caller-owned scratch, reused across calls so a range of output rows allocates it once.
///
/// Why it is the same sum: [`Dots::dot`] keeps 8 lanes, lane `i % 8` accumulating element `i` by FMA in
/// increasing `i`, then folds the lanes with `iter().sum()` and finishes an `n % 8` tail serially.
/// Every span here is a whole number of quant blocks (each a multiple of 16 elements), so walking
/// the spans in order hands each lane the same FMAs in the same order, the lanes are folded by the
/// same expression, and there is no tail.
///
/// Like [`Dots::dot`] it runs the FMA compilation `dots` selects: the same expression, so the
/// same bits.
pub fn dequant_dot_rows(
    dots: Dots,
    row: &[u8],
    dt: DType,
    xin: &[f32],
    in_f: usize,
    col: &mut [f32],
    accs: &mut Vec<[f32; 8]>,
) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
    if dots.fma() {
        // SAFETY: `Dots` selects FMA only after `simd::fma` found AVX2, FMA and F16C.
        return unsafe { dequant_dot_rows_fma(row, dt, xin, in_f, col, accs) };
    }
    let _ = dots;
    dequant_dot_rows_scalar(row, dt, xin, in_f, col, accs)
}

/// [`dequant_dot_rows`] without its FMA tier, for `kernels::tier_tests`' benchmark.
#[cfg(test)]
pub fn with_scalar_dot(
    row: &[u8],
    dt: DType,
    xin: &[f32],
    in_f: usize,
    col: &mut [f32],
    accs: &mut Vec<[f32; 8]>,
) {
    dequant_dot_rows_scalar(row, dt, xin, in_f, col, accs)
}

fma_twin! {
    /// [`dequant_dot_rows`]'s definition.
    fn dequant_dot_rows_scalar / dequant_dot_rows_fma (
        row: &[u8],
        dt: DType,
        xin: &[f32],
        in_f: usize,
        col: &mut [f32],
        accs: &mut Vec<[f32; 8]>,
    ) {
        if col.is_empty() {
            return;
        }
        if !(has_factored_form(dt) || is_block_codebook_quant(dt)) {
            let wf = bytes_to_f32(row, dt);
            for (r, dst) in col.iter_mut().enumerate() {
                *dst = dot_scalar(&wf, &xin[r * in_f..r * in_f + in_f]);
            }
            return;
        }
        let (qpb, bpb) = infr_core::decode_spec::block_layout(dt);
        assert!(
            row.len().is_multiple_of(bpb) && row.len() / bpb * qpb == in_f,
            "dequant_dot_rows: {} bytes of {dt:?} do not hold a row of {in_f} elements",
            row.len(),
        );
        assert!(
            xin.len() >= col.len() * in_f,
            "dequant_dot_rows: {} activations for {} rows of {in_f}",
            xin.len(),
            col.len()
        );
        accs.clear();
        accs.resize(col.len(), [0f32; 8]);
        let mut w = [0f32; SPAN];
        for (si, span) in row.chunks(SPAN / qpb * bpb).enumerate() {
            let n = span.len() / bpb * qpb;
            decode_span(span, dt, &mut w[..n]);
            let e0 = si * SPAN;
            for (r, acc) in accs.iter_mut().enumerate() {
                let x = &xin[r * in_f + e0..r * in_f + e0 + n];
                // `n` is a multiple of 8 (see the doc), so the 8-chunks cover the span exactly. Fixed
                // `[f32; 8]` chunks index without bounds checks, which keeps this one FMA vector.
                let (wc, xc) = (w[..n].as_chunks::<8>().0, x.as_chunks::<8>().0);
                // On a local copy: `acc` lives in caller-owned heap scratch, and accumulating through
                // the reference left the lanes in memory, a measurably slower decode.
                let mut a = *acc;
                for (wv, xv) in wc.iter().zip(xc) {
                    for j in 0..8 {
                        a[j] = wv[j].mul_add(xv[j], a[j]);
                    }
                }
                *acc = a;
            }
        }
        for (dst, acc) in col.iter_mut().zip(accs.iter()) {
            *dst = acc.iter().sum();
        }
    }
}

/// Dequantize whole blocks of `dt` (`span` holds `out.len()` elements' worth) into `out`.
///
/// Every affine format routes through `infr_gguf::dequant::dequant_affine_into` (sharing the
/// canonical bit layouts with `factor_block`) and every per-block codebook/ternary/FP4 format
/// routes through `infr_gguf::dequant::dequant_codebook_into` — the exact decoders `bytes_to_f32`
/// itself uses, so they match bit for bit by construction.
fn decode_span(span: &[u8], dt: DType, out: &mut [f32]) {
    if has_factored_form(dt) {
        dequant_affine_into(dt, span, out);
    } else if is_block_codebook_quant(dt) {
        dequant_codebook_into(dt, span, out);
    } else {
        unreachable!("decode_span: {dt:?} has no block decoder");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every affine format `dequant_dot_rows` decodes via factored form.
    const AFFINE: [DType; 10] = [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_0,
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
    ];

    /// Every per-block codebook/ternary/FP4 format `dequant_dot_rows` decodes via
    /// `dequant_codebook_into` — `is_block_codebook_quant`'s set, spelled out so a format
    /// leaving or joining it shows up here.
    const CODEBOOK: [DType; 18] = [
        DType::Iq1S,
        DType::Iq1M,
        DType::Iq2Xxs,
        DType::Iq2Xs,
        DType::Iq2S,
        DType::Iq3Xxs,
        DType::Iq3S,
        DType::Iq4Nl,
        DType::Iq4Xs,
        DType::Tq1_0,
        DType::Tq2_0,
        DType::Ptq1_0,
        DType::Q2_0,
        DType::Pq2_0,
        DType::Q1_0,
        DType::Pq1_0,
        DType::Mxfp4,
        DType::Nvfp4,
    ];

    /// Advances `seed` one step of `rngr::Lcg64` and returns the new state; the callers keep their
    /// seeds as plain `u64`.
    fn lcg(seed: &mut u64) -> u64 {
        *seed = rngr::Lcg64::new(*seed).next_u64();
        *seed
    }

    /// Byte offsets of each block's f16 scale fields (for formats that store plain LE f16 scales).
    fn f16_fields(dt: DType) -> &'static [usize] {
        match dt {
            DType::Q4_0
            | DType::Q5_0
            | DType::Q8_0
            | DType::Iq1S
            | DType::Iq2Xxs
            | DType::Iq2Xs
            | DType::Iq2S
            | DType::Iq3Xxs
            | DType::Iq3S
            | DType::Iq4Nl
            | DType::Iq4Xs
            | DType::Q2_0
            | DType::Pq2_0
            | DType::Q1_0
            | DType::Pq1_0 => &[0],
            DType::Q4_1 | DType::Q5_1 | DType::Q4K | DType::Q5K => &[0, 2],
            DType::Ptq1_0 => &[26],
            DType::Tq1_0 => &[52],
            DType::Tq2_0 => &[64],
            DType::Q2K => &[80, 82],
            DType::Q3K => &[108],
            DType::Q6K => &[208],
            DType::Iq1M | DType::Mxfp4 | DType::Nvfp4 => &[],
            other => unreachable!("{other:?} is not a block quant"),
        }
    }

    /// Random bytes for `nblk` blocks of `dt` with every scale field set to a finite,
    /// mixed-sign realistically sized value — or, with `specials`, one block in four given an
    /// awkward scale (zero, negative zero, an f16/E8M0/UE4M3 subnormal, max, inf, NaN) instead.
    fn blocks(dt: DType, nblk: usize, seed: u64, specials: bool) -> Vec<u8> {
        let (_, bpb) = infr_core::decode_spec::block_layout(dt);
        let mut s = seed;
        let mut b: Vec<u8> = (0..nblk * bpb).map(|_| (lcg(&mut s) >> 33) as u8).collect();
        let odd = [
            0.0f32,
            -0.0,
            1.5e-6,
            -1.5e-6,
            65504.0,
            -65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for blk in b.chunks_exact_mut(bpb) {
            for &off in f16_fields(dt) {
                let v = if specials && lcg(&mut s).is_multiple_of(4) {
                    odd[(lcg(&mut s) >> 33) as usize % odd.len()]
                } else {
                    ((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.05
                };
                blk[off..off + 2].copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            match dt {
                DType::Iq1M => {
                    let v = if specials && lcg(&mut s).is_multiple_of(4) {
                        odd[(lcg(&mut s) >> 33) as usize % odd.len()]
                    } else {
                        ((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.05
                    };
                    let d_bits = half::f16::from_f32(v).to_bits();
                    // Pack d_bits' 4 nibbles into the top 4 bits of scales[0..4] (u16 LE at 48..56).
                    for i in 0..4 {
                        let off = 48 + 2 * i;
                        let mut sc = u16::from_le_bytes([blk[off], blk[off + 1]]) & 0x0FFF;
                        sc |= ((d_bits >> (4 * i)) & 0xF) << 12;
                        blk[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                    }
                }
                DType::Mxfp4 => {
                    blk[0] = if specials && lcg(&mut s).is_multiple_of(4) {
                        [0u8, 1, 2, 128, 254, 255][(lcg(&mut s) >> 33) as usize % 6]
                    } else {
                        120 + ((lcg(&mut s) >> 33) as u8 % 16)
                    };
                }
                DType::Nvfp4 => {
                    for sc in &mut blk[0..4] {
                        *sc = if specials && lcg(&mut s).is_multiple_of(4) {
                            [0u8, 1, 0x7E, 0x7F, 0xFF][(lcg(&mut s) >> 33) as usize % 5]
                        } else {
                            0x20 + ((lcg(&mut s) >> 33) as u8 % 0x40)
                        };
                    }
                }
                _ => {}
            }
        }
        b
    }

    fn xs(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                let raw = (lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32;
                match i % 13 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => -f32::from_bits(1 + ((lcg(&mut s) >> 40) as u32 % 4096)),
                    _ => raw * 2.0 - 1.0,
                }
            })
            .collect()
    }

    /// Run the fused dot on `row` for `count` activation rows and compare each output to
    /// `dot(&bytes_to_f32(row), x_r)`, bit for bit; returns how many outputs were finite.
    fn check_dot(
        dt: DType,
        row: &[u8],
        in_f: usize,
        count: usize,
        seed: u64,
        label: &str,
    ) -> usize {
        let wf = bytes_to_f32(row, dt);
        let x = xs(count * in_f, seed);
        let mut got_uncapped = vec![0f32; count];
        let mut got_capped = vec![0f32; count];
        let mut got_scalar = vec![0f32; count];
        let mut accs = Vec::new();
        let dots_uncapped = Dots::resolve::<false>();
        let dots_capped = Dots::resolve::<true>();
        dequant_dot_rows(
            dots_uncapped,
            row,
            dt,
            &x,
            in_f,
            &mut got_uncapped,
            &mut accs,
        );
        dequant_dot_rows(dots_capped, row, dt, &x, in_f, &mut got_capped, &mut accs);
        with_scalar_dot(row, dt, &x, in_f, &mut got_scalar, &mut accs);
        let mut finite = 0;
        for r in 0..count {
            let xr = &x[r * in_f..r * in_f + in_f];
            let want_scalar = dot_scalar(&wf, xr);
            let want_simd = dots_uncapped.dot(&wf, xr);
            for (tag, g) in [
                ("uncapped", got_uncapped[r]),
                ("capped", got_capped[r]),
                ("scalar", got_scalar[r]),
            ] {
                assert!(
                    (g.to_bits() == want_scalar.to_bits() && g.to_bits() == want_simd.to_bits())
                        || (g.is_nan() && want_scalar.is_nan() && want_simd.is_nan()),
                    "{dt:?} {label} ({tag}) in_f {in_f} row {r}/{count}: {g} vs scalar {want_scalar} / simd {want_simd}"
                );
            }
            finite += got_uncapped[r].is_finite() as usize;
        }
        finite
    }

    /// `AFFINE` + `CODEBOOK` stays in lockstep with `WEIGHT_QUANTS`.
    #[test]
    fn affine_plus_codebook_covers_all_weight_quants() {
        assert_eq!(
            AFFINE.len() + CODEBOOK.len(),
            infr_core::decode_spec::WEIGHT_QUANTS.len()
        );
        for &dt in infr_core::decode_spec::WEIGHT_QUANTS {
            assert!(
                AFFINE.contains(&dt) ^ CODEBOOK.contains(&dt),
                "{dt:?} must be in exactly one of AFFINE or CODEBOOK"
            );
            assert!(
                has_factored_form(dt) || is_block_codebook_quant(dt),
                "{dt:?} missing from dequant_dot_rows block path"
            );
        }
    }

    /// The decoded span is the reference's bit for bit (NaN payloads included) for every affine
    /// and per-block codebook format, on finite scales and on the awkward ones.
    #[test]
    fn decode_span_matches_bytes_to_f32_bitwise() {
        for dt in AFFINE.into_iter().chain(CODEBOOK) {
            let (qpb, _) = infr_core::decode_spec::block_layout(dt);
            for seed in 0..32u64 {
                let nblk = SPAN / qpb;
                let row = blocks(dt, nblk, seed * 7919 + 1, seed % 2 == 1);
                let want = bytes_to_f32(&row, dt);
                let mut got = vec![f32::from_bits(0x7fc0_dead); SPAN];
                decode_span(&row, dt, &mut got);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "{dt:?} seed {seed} element {i}: {g} vs reference {w}"
                    );
                }
            }
        }
    }

    /// The fused dot is `dot(&bytes_to_f32(row), x)` to the bit for every affine and codebook
    /// weight format, for one activation row (decode) and multi-row batches, over odd block counts
    /// (ending mid-span for `qpb < 256` and spanning multiple 256-element spans), with mixed
    /// negative/positive/subnormal/zero inputs. Finite scales, so a decoder slip shows as a
    /// numeric mismatch rather than hiding in a NaN.
    #[test]
    fn dequant_dot_rows_matches_reference_dot_bitwise() {
        for dt in AFFINE.into_iter().chain(CODEBOOK) {
            let (qpb, _) = infr_core::decode_spec::block_layout(dt);
            let (mut compared, mut finite) = (0, 0);
            let odd_nblks: &[usize] = match qpb {
                32 => &[1, 3, 5, 7, 9, 17],
                64 => &[1, 3, 5, 9],
                128 => &[1, 3, 5],
                _ => &[1, 3, 5],
            };
            for (si, &nblk) in odd_nblks.iter().enumerate() {
                for rep in 0..4u64 {
                    let seed = (si as u64 * 100 + rep) * 104729 + 11;
                    let row = blocks(dt, nblk, seed, false);
                    for count in [1usize, 3, 5] {
                        let act_seed = seed * 31 + count as u64;
                        finite += check_dot(dt, &row, nblk * qpb, count, act_seed, "finite");
                        compared += count;
                    }
                }
            }
            assert_eq!(
                finite, compared,
                "{dt:?}: a finite-scale dot came out non-finite"
            );
        }
    }

    /// The same comparison on rows whose blocks carry non-finite and degenerate scales (NaN
    /// matches NaN here), plus a non-block fallback dtype (`I2S`), which takes `bytes_to_f32`.
    #[test]
    fn dequant_dot_rows_matches_reference_on_odd_scales_and_fallback_dtypes() {
        for dt in AFFINE.into_iter().chain(CODEBOOK) {
            let (qpb, _) = infr_core::decode_spec::block_layout(dt);
            for seed in 0..12u64 {
                let nblk = 1 + (seed as usize * 2 % 7);
                let row = blocks(dt, nblk, seed * 6007 + 5, true);
                check_dot(dt, &row, nblk * qpb, 2, seed, "odd scales");
            }
        }
        // `I2S` carries a trailing tensor-wide f32 scale after packed groups of 128 elements.
        let mut s = 9u64;
        let in_f = 256usize;
        let mut row: Vec<u8> = (0..in_f / 4).map(|_| (lcg(&mut s) >> 33) as u8).collect();
        row.extend_from_slice(&(-0.375f32).to_le_bytes());
        check_dot(DType::I2S, &row, in_f, 3, 17, "fallback i2_s");
    }

    /// No activation rows: nothing to compute, and nothing is decoded or written.
    #[test]
    fn dequant_dot_rows_with_no_rows_is_a_no_op() {
        let mut accs = vec![[1f32; 8]; 3];
        dequant_dot_rows(
            Dots::resolve::<false>(),
            &[0u8; 3],
            DType::Q4K,
            &[],
            256,
            &mut [],
            &mut accs,
        );
        assert_eq!(accs.len(), 3, "scratch untouched");
    }
}
