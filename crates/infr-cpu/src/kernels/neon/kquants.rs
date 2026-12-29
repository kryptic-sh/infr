//! NEON `dotprod` kernels for `Q3_K`, `Q2_K`, and `IQ4_XS` (one-row and batch).
//!
//! Each computes its scalar kernel's value bit for bit: weight codes are unpacked to signed bytes
//! (`Q3_K` as `q3 - 4` in `-4..=3`, `Q2_K` as `0..=3`, `IQ4_XS` via `KVALUES_IQ4NL` lookup),
//! `dots16` or `dots32` computes the exact per-sub-block integer dot products via `vdotq_s32`,
//! and the integer scale arithmetic and float epilogue follow the scalar kernel's exact order.

use super::*;

// ─── Q3_K ──────────────────────────────────────────────────────────────────────────────────────

/// Unpack a Q3_K super-block's 256 codes minus 4 (`-4..=3`) in element order: low 2 bits from
/// `qs` (`&blk[32..96]`), high bit from `hmask` (`&blk[0..32]`). Subtracting 4 directly gives
/// `Σ (q3 - 4)·x = Σ q3·x - 4·Σ x`, matching the scalar kernel's `iprod - 4 * bsums16`.
#[inline]
#[target_feature(enable = "neon")]
fn q3k_codes(blk: &[u8], out: &mut [i8]) {
    let hmask = &blk[0..32];
    let qs = &blk[32..96];
    let hm0 = ld_u8(hmask, 0);
    let hm1 = ld_u8(hmask, 16);
    let mask3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    for n in 0..2usize {
        let mut q0 = ld_u8(qs, n * 32);
        let mut q1 = ld_u8(qs, n * 32 + 16);
        for j in 0..4usize {
            let m = vdupq_n_u8(1u8 << (n * 4 + j));
            let low0 = vandq_u8(q0, mask3);
            let low1 = vandq_u8(q1, mask3);
            let sub0 = vbicq_u8(four, vtstq_u8(hm0, m));
            let sub1 = vbicq_u8(four, vtstq_u8(hm1, m));
            let base = n * 128 + j * 32;
            st_s8(
                out,
                base,
                vsubq_s8(vreinterpretq_s8_u8(low0), vreinterpretq_s8_u8(sub0)),
            );
            st_s8(
                out,
                base + 16,
                vsubq_s8(vreinterpretq_s8_u8(low1), vreinterpretq_s8_u8(sub1)),
            );
            q0 = vshrq_n_u8::<2>(q0);
            q1 = vshrq_n_u8::<2>(q1);
        }
    }
}

/// A Q3_K super-block's term on its sixteen sub-block dots `p` of `q3 - 4` (each within
/// ±16·4·128 = ±8,192, so `isum` stays within ±16·32·8,192 < 2^23: exact, no wrap).
#[inline]
fn q3k_block(sc: &[i16; 16], d: f32, q8: &Q8, b: usize, p: &[i32; 16]) -> f32 {
    let mut isum = 0i32;
    for sub in 0..16 {
        isum += sc[sub] as i32 * p[sub];
    }
    d * q8.d[b] * isum as f32
}

/// `vec_dot_q3k` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q3k(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    let mut w = [0i8; Q3K_QK];
    for b in 0..in_f / Q3K_QK {
        let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
        let sc = q3k_scales(&blk[96..Q3K_D]);
        let d = rdf16(&blk[Q3K_D..Q3K_D + 2]);
        q3k_codes(blk, &mut w);
        let [p] = dots16::<1>(&w, [act(q8, b)]);
        sumf += q3k_block(&sc, d, q8, b, &p);
    }
    sumf
}

/// `N` activation rows against a Q3_K row whose codes are decoded in `w` and scales in `meta`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q3k_tile<const N: usize>(meta: &[(f32, [i16; 16])], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for (b, &(d, sc)) in meta.iter().enumerate() {
        let p = dots16::<N>(&w[b * Q3K_QK..b * Q3K_QK + Q3K_QK], q.map(|q| act(q, b)));
        for t in 0..N {
            sumf[t] += q3k_block(&sc, d, q[t], b, &p[t]);
        }
    }
    sumf
}

/// `vec_dot_q3k_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q3k_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q3K_QK;
    let mut w = vec![0i8; nb * Q3K_QK];
    let mut meta = Vec::with_capacity(nb);
    for b in 0..nb {
        let blk = &row[b * Q3K_BYTES..b * Q3K_BYTES + Q3K_BYTES];
        q3k_codes(blk, &mut w[b * Q3K_QK..b * Q3K_QK + Q3K_QK]);
        meta.push((rdf16(&blk[Q3K_D..Q3K_D + 2]), q3k_scales(&blk[96..Q3K_D])));
    }
    tiled!(q8s, out, q3k_tile(&meta, &w));
}

// ─── Q2_K ──────────────────────────────────────────────────────────────────────────────────────

/// Unpack a Q2_K super-block's 256 2-bit codes (`0..=3`) in element order from `qs` (`&blk[16..80]`).
#[inline]
#[target_feature(enable = "neon")]
fn q2k_codes(qs: &[u8], out: &mut [i8]) {
    let mask3 = vdupq_n_u8(3);
    for n in 0..2usize {
        let mut q0 = ld_u8(qs, n * 32);
        let mut q1 = ld_u8(qs, n * 32 + 16);
        for j in 0..4usize {
            let base = n * 128 + j * 32;
            st_s8(out, base, vreinterpretq_s8_u8(vandq_u8(q0, mask3)));
            st_s8(out, base + 16, vreinterpretq_s8_u8(vandq_u8(q1, mask3)));
            q0 = vshrq_n_u8::<2>(q0);
            q1 = vshrq_n_u8::<2>(q1);
        }
    }
}

/// A Q2_K super-block's term on its sixteen sub-block dots `iprod` (each within ±16·3·128 =
/// ±6,144, so `sd` stays within ±16·15·6,144 < 2^21: exact, no wrap).
#[inline]
fn q2k_block(blk: &[u8], d: f32, dmin: f32, q8: &Q8, b: usize, iprod: &[i32; 16]) -> f32 {
    let scales = &blk[0..16];
    let (mut sd, mut sm) = (0i32, 0i32);
    for is in 0..16 {
        let sc = scales[is];
        sd += (sc & 0xF) as i32 * iprod[is];
        sm += (sc >> 4) as i32 * q8.bsums16[b * 16 + is];
    }
    q8.d[b] * (d * sd as f32 - dmin * sm as f32)
}

/// `vec_dot_q2k` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q2k(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    let mut w = [0i8; Q2K_QK];
    for b in 0..in_f / Q2K_QK {
        let blk = &row[b * Q2K_BYTES..b * Q2K_BYTES + Q2K_BYTES];
        let d = rdf16(&blk[Q2K_D..Q2K_D + 2]);
        let dmin = rdf16(&blk[Q2K_MIN..Q2K_MIN + 2]);
        q2k_codes(&blk[16..Q2K_D], &mut w);
        let [iprod] = dots16::<1>(&w, [act(q8, b)]);
        sumf += q2k_block(blk, d, dmin, q8, b, &iprod);
    }
    sumf
}

/// `N` activation rows against a Q2_K row whose codes are decoded in `w` and `(d, dmin)` in `dm`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q2k_tile<const N: usize>(row: &[u8], dm: &[(f32, f32)], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for (b, &(d, dmin)) in dm.iter().enumerate() {
        let iprod = dots16::<N>(&w[b * Q2K_QK..b * Q2K_QK + Q2K_QK], q.map(|q| act(q, b)));
        let blk = &row[b * Q2K_BYTES..b * Q2K_BYTES + Q2K_BYTES];
        for t in 0..N {
            sumf[t] += q2k_block(blk, d, dmin, q[t], b, &iprod[t]);
        }
    }
    sumf
}

/// `vec_dot_q2k_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q2k_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q2K_QK;
    let mut w = vec![0i8; nb * Q2K_QK];
    let mut dm = Vec::with_capacity(nb);
    for b in 0..nb {
        let blk = &row[b * Q2K_BYTES..b * Q2K_BYTES + Q2K_BYTES];
        q2k_codes(&blk[16..Q2K_D], &mut w[b * Q2K_QK..b * Q2K_QK + Q2K_QK]);
        dm.push((
            rdf16(&blk[Q2K_D..Q2K_D + 2]),
            rdf16(&blk[Q2K_MIN..Q2K_MIN + 2]),
        ));
    }
    tiled!(q8s, out, q2k_tile(row, &dm, &w));
}

// ─── IQ4_XS ────────────────────────────────────────────────────────────────────────────────────

/// Unpack an IQ4_XS super-block's 128 nibble bytes into 256 signed codebook weights via
/// `KVALUES_IQ4NL`.
#[inline]
#[target_feature(enable = "neon")]
fn iq4xs_codes(qs: &[u8], table: int8x16_t, out: &mut [i8]) {
    let mask = vdupq_n_u8(0x0F);
    for ib in 0..8usize {
        let n = ld_u8(qs, ib * 16);
        st_s8(out, ib * 32, vqtbl1q_s8(table, vandq_u8(n, mask)));
        st_s8(out, ib * 32 + 16, vqtbl1q_s8(table, vshrq_n_u8::<4>(n)));
    }
}

/// An IQ4_XS super-block's term on its eight sub-block dots `dot` (each within ±32·127·128 <
/// 2^19, so `isum` stays within ±8·32·2^19 = ±2^27: exact, no wrap).
#[inline]
fn iq4xs_block(d: f32, ls: &[i32; 8], q8: &Q8, b: usize, dot: &[i32; 8]) -> f32 {
    let mut isum = 0i32;
    for ib in 0..8 {
        isum += ls[ib] * dot[ib];
    }
    d * q8.d[b] * isum as f32
}

/// `vec_dot_iq4xs` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_iq4xs(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let table = ld_s8(&KVALUES_IQ4NL, 0);
    let mut sumf = 0f32;
    let mut w = [0i8; IQ4XS_QK];
    for b in 0..in_f / IQ4XS_QK {
        let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
        let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let ls: [i32; 8] = std::array::from_fn(|ib| iq4xs_ls_minus_32(scales_h, scales_l, ib));
        iq4xs_codes(&blk[8..IQ4XS_BYTES], table, &mut w);
        let [dot] = dots32::<1>(&w, [act(q8, b)]);
        sumf += iq4xs_block(d, &ls, q8, b, &dot);
    }
    sumf
}

/// `N` activation rows against an IQ4_XS row whose codes are decoded in `w` and scales in `meta`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn iq4xs_tile<const N: usize>(meta: &[(f32, [i32; 8])], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for (b, &(d, ls)) in meta.iter().enumerate() {
        let dot = dots32::<N>(
            &w[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK],
            q.map(|q| act(q, b)),
        );
        for t in 0..N {
            sumf[t] += iq4xs_block(d, &ls, q[t], b, &dot[t]);
        }
    }
    sumf
}

/// `vec_dot_iq4xs_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_iq4xs_batch(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / IQ4XS_QK;
    let table = ld_s8(&KVALUES_IQ4NL, 0);
    let mut w = vec![0i8; nb * IQ4XS_QK];
    let mut meta = Vec::with_capacity(nb);
    for b in 0..nb {
        let blk = &row[b * IQ4XS_BYTES..b * IQ4XS_BYTES + IQ4XS_BYTES];
        let d = rdf16(&blk[IQ4XS_D..IQ4XS_D + 2]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let ls: [i32; 8] = std::array::from_fn(|ib| iq4xs_ls_minus_32(scales_h, scales_l, ib));
        iq4xs_codes(
            &blk[8..IQ4XS_BYTES],
            table,
            &mut w[b * IQ4XS_QK..b * IQ4XS_QK + IQ4XS_QK],
        );
        meta.push((d, ls));
    }
    tiled!(q8s, out, iq4xs_tile(&meta, &w));
}
