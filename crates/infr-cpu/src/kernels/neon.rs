//! The NEON kernels of the aarch64 `dotprod` tier ([`crate::simd::dotprod`]): Q4_K (one-row,
//! batch, and 2-/8-row multi-row tiles), Q5_K, Q6_K, Q8_0, Q3_K, Q2_K, IQ4_XS (one-row and batch),
//! the native-32-block and FP4 batch kernels (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4,
//! NVFP4), the ternary and 1/2-bit formats (`ternary`), the grid-codebook formats (`iquant`), and
//! the baseline NEON float dots (`dots`).
//!
//! Each computes its family's scalar kernel's value bit for bit, by one shape: the weight codes
//! become signed bytes (Q4_K/Q4_0/Q4_1 nibbles as `0..=15`, Q5_K/Q5_0/Q5_1 codes as `0..=31`,
//! Q6_K codes as `q - 32`, Q8_0 bytes and IQ4_NL codebook entries as they are), `sdot`
//! (`vdotq_s32`: signed bytes, four products per i32 lane) gives each sub-block's integer dot,
//! and the integer scale arithmetic and the float epilogue are the scalar kernel's own lines,
//! run on those integers in the scalar kernel's order. Integer sums are exact in any order as
//! long as nothing wraps; each helper states its bound. Q6_K dots `q - 32` instead of `q`, which
//! gives `Σ q·x − 32·Σ x`, the integer its scalar kernel forms from two sums, directly.
//!
//! What is not vectorized: the per-block float epilogue (a handful of scalar operations per
//! block, the scalar kernel's own) and the 6-bit scale unpacking (`k4`). The sparse part of a
//! split activation (`Q8::hi`) is not these kernels' business: `vec_dot_hi` adds it outside them
//! at every tier.
//!
//! The single-row batch kernels decode the weight row once and dot it against [`TILE`]
//! activation rows at a time, so each weight load serves that many `sdot`s. The Q4_K 2- and
//! 8-row tiles decode their weight rows once and share each activation sub-block load across all
//! weight rows in the tile while sharing each weight sub-block load across the activation tile,
//! deferring the horizontal sum to once per `(weight row, activation row, super-block)` via
//! `vmlaq_n_s32`.

use super::*;
use std::arch::aarch64::*;

pub(super) mod dots;

/// Activation rows a batch kernel dots against each weight load.
const TILE: usize = 4;

/// The 16 bytes of `s` at `off`, every one of them bounds-checked.
#[inline]
#[target_feature(enable = "neon")]
fn ld_s8(s: &[i8], off: usize) -> int8x16_t {
    let c: &[i8; 16] = s[off..off + 16]
        .try_into()
        .expect("the slice has the array's length");
    // SAFETY: `c` is 16 readable bytes.
    unsafe { vld1q_s8(c.as_ptr()) }
}

/// The 16 bytes of `s` at `off`, every one of them bounds-checked.
#[inline]
#[target_feature(enable = "neon")]
fn ld_u8(s: &[u8], off: usize) -> uint8x16_t {
    let c: &[u8; 16] = s[off..off + 16]
        .try_into()
        .expect("the slice has the array's length");
    // SAFETY: `c` is 16 readable bytes.
    unsafe { vld1q_u8(c.as_ptr()) }
}

/// Store `v` to the 16 bytes of `s` at `off`, every one of them bounds-checked.
#[inline]
#[target_feature(enable = "neon")]
fn st_s8(s: &mut [i8], off: usize, v: int8x16_t) {
    let c: &mut [i8; 16] = (&mut s[off..off + 16])
        .try_into()
        .expect("the slice has the array's length");
    // SAFETY: `c` is 16 writable bytes.
    unsafe { vst1q_s8(c.as_mut_ptr(), v) }
}

/// The lane sums of `v[0]`, `v[1]`, `v[2]` and `v[3]`, in that order.
#[inline]
#[target_feature(enable = "neon")]
fn hsum4(v: [int32x4_t; 4]) -> [i32; 4] {
    // `vpaddq_s32(a, b)` is `[a0+a1, a2+a3, b0+b1, b2+b3]`, so two rounds give each vector's sum.
    let s = vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]));
    let mut out = [0i32; 4];
    // SAFETY: `out` is 4 writable i32s; lane 0 is stored to `out[0]`.
    unsafe { vst1q_s32(out.as_mut_ptr(), s) };
    out
}

/// For each of `N` activation super-blocks `a[t]`, the dot of the 256 weight codes `w` with it
/// over each 32-element sub-block: `out[t][s] = Σ_{i<32} w[32s+i]·a[t][32s+i]`. A product is at
/// most 2^14 in magnitude, so a lane (8 products) and a sub-block's sum (32) stay within ±2^19:
/// nothing wraps.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dots32<const N: usize>(w: &[i8], a: [&[i8]; N]) -> [[i32; 8]; N] {
    let w: &[i8; 256] = w.try_into().expect("the slice has the array's length");
    let a: [&[i8; 256]; N] = a.map(|a| a.try_into().expect("the slice has the array's length"));
    let mut out = [[0i32; 8]; N];
    for q in 0..2 {
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        #[expect(
            clippy::needless_range_loop,
            reason = "`j` is the sub-block: it places the loads as well as the accumulators"
        )]
        for j in 0..4 {
            let off = (4 * q + j) * 32;
            let (w0, w1) = (ld_s8(w, off), ld_s8(w, off + 16));
            for t in 0..N {
                let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(a[t], off));
                acc[t][j] = vdotq_s32(lo, w1, ld_s8(a[t], off + 16));
            }
        }
        for t in 0..N {
            out[t][4 * q..4 * q + 4].copy_from_slice(&hsum4(acc[t]));
        }
    }
    out
}

/// [`dots32`] over 16-element sub-blocks: `out[t][s] = Σ_{i<16} w[16s+i]·a[t][16s+i]`, within
/// ±2^18.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dots16<const N: usize>(w: &[i8], a: [&[i8]; N]) -> [[i32; 16]; N] {
    let w: &[i8; 256] = w.try_into().expect("the slice has the array's length");
    let a: [&[i8; 256]; N] = a.map(|a| a.try_into().expect("the slice has the array's length"));
    let mut out = [[0i32; 16]; N];
    for q in 0..4 {
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        #[expect(
            clippy::needless_range_loop,
            reason = "`j` is the sub-block: it places the loads as well as the accumulators"
        )]
        for j in 0..4 {
            let off = (4 * q + j) * 16;
            let wv = ld_s8(w, off);
            for t in 0..N {
                acc[t][j] = vdotq_s32(vdupq_n_s32(0), wv, ld_s8(a[t], off));
            }
        }
        for t in 0..N {
            out[t][4 * q..4 * q + 4].copy_from_slice(&hsum4(acc[t]));
        }
    }
    out
}

/// Activation `q8`'s codes for super-block `b`.
#[inline]
fn act(q8: &Q8, b: usize) -> &[i8] {
    &q8.qs[b * 256..b * 256 + 256]
}

/// `out[r]` for every activation row of `q8s`: `$tile::<TILE>($args.., rows)` over the rows
/// [`TILE`] at a time, then `$tile::<1>` over the rest.
macro_rules! tiled {
    ($q8s:expr, $out:expr, $tile:ident($($arg:expr),*)) => {{
        let (q8s, out): (&[Q8], &mut [f32]) = ($q8s, $out);
        let mut r = 0;
        while r + TILE <= q8s.len() {
            let v = $tile::<TILE>($($arg,)* std::array::from_fn(|t| &q8s[r + t]));
            out[r..r + TILE].copy_from_slice(&v);
            r += TILE;
        }
        while r < q8s.len() {
            out[r] = $tile::<1>($($arg,)* [&q8s[r]])[0];
            r += 1;
        }
    }};
}

mod iquant;
mod kquants;
mod ternary;

pub(super) use iquant::{iquant_dot_groups, iquant_dot_groups_delta};
pub(super) use kquants::{
    vec_dot_iq4xs, vec_dot_iq4xs_batch, vec_dot_q2k, vec_dot_q2k_batch, vec_dot_q3k,
    vec_dot_q3k_batch,
};
pub(super) use ternary::{
    vec_dot_ptq1_0_batch, vec_dot_q1_0_batch, vec_dot_q2_0_batch, vec_dot_tq1_0_batch,
    vec_dot_tq2_0_batch,
};

// ─── Q4_K ──────────────────────────────────────────────────────────────────────────────────────

/// A Q4_K block's 128 nibble bytes as its 256 codes in element order (`0..=15` each): sub-block
/// `2k` is the low nibbles of bytes `32k..32k+32`, sub-block `2k+1` their high nibbles.
#[inline]
#[target_feature(enable = "neon")]
fn q4k_codes(qs: &[u8], out: &mut [i8]) {
    let mask = vdupq_n_u8(0x0F);
    for k in 0..4 {
        for h in 0..2 {
            let n = ld_u8(qs, 32 * k + 16 * h);
            st_s8(out, 64 * k + 16 * h, vreinterpretq_s8_u8(vandq_u8(n, mask)));
            st_s8(
                out,
                64 * k + 32 + 16 * h,
                vreinterpretq_s8_u8(vshrq_n_u8::<4>(n)),
            );
        }
    }
}

/// A Q4_K super-block's scales, unpacked once per weight row: `d`, `dmin`, and the eight
/// 6-bit sub-block scales and mins (`k4`, `0..=63`).
#[derive(Clone, Copy)]
struct Q4kScales {
    d: f32,
    dmin: f32,
    sc: [i32; 8],
    m: [i32; 8],
}

impl Q4kScales {
    /// The scales of the Q4_K block `blk` (its first 16 bytes are read).
    #[inline]
    fn of(blk: &[u8]) -> Self {
        let scales = &blk[4..16];
        Self {
            d: rdf16(&blk[Q4K_D..Q4K_D + 2]),
            dmin: rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]),
            sc: std::array::from_fn(|s| k4(s, scales).0 as i32),
            m: std::array::from_fn(|s| k4(s, scales).1 as i32),
        }
    }
}

/// A Q4_K super-block's term, the scalar kernel's lines on its eight sub-block dots `iprod`
/// (each within ±32·15·128 < 2^16, so `sd` and `sm` stay within ±8·63·2^16 < 2^25).
#[inline]
fn q4k_block(k: &Q4kScales, q8: &Q8, b: usize, iprod: &[i32; 8]) -> f32 {
    let (mut sd, mut sm) = (0i32, 0i32);
    for s in 0..8usize {
        sd += k.sc[s] * iprod[s];
        sm += k.m[s] * q8.bsums[b * 8 + s];
    }
    q8.d[b] * (k.d * sd as f32 - k.dmin * sm as f32)
}

/// `vec_dot_q4k` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4k(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    let mut w = [0i8; Q4K_QK];
    for b in 0..in_f / Q4K_QK {
        let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
        q4k_codes(&blk[16..Q4K_BYTES], &mut w);
        let [iprod] = dots32::<1>(&w, [act(q8, b)]);
        sumf += q4k_block(&Q4kScales::of(blk), q8, b, &iprod);
    }
    sumf
}

/// `N` activation rows against a Q4_K row whose codes are decoded in `w` and whose blocks'
/// scales are `ks`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q4k_tile<const N: usize>(ks: &[Q4kScales], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for (b, k) in ks.iter().enumerate() {
        let iprod = dots32::<N>(&w[b * Q4K_QK..b * Q4K_QK + Q4K_QK], q.map(|q| act(q, b)));
        for t in 0..N {
            sumf[t] += q4k_block(k, q[t], b, &iprod[t]);
        }
    }
    sumf
}

/// Decode one Q4_K weight row's codes (`nb * 256` bytes, `0..=15`) and per-block scales.
#[inline]
#[target_feature(enable = "neon")]
fn q4k_decode(row: &[u8], nb: usize) -> (Vec<i8>, Vec<Q4kScales>) {
    let mut w = vec![0i8; nb * Q4K_QK];
    let mut ks = Vec::with_capacity(nb);
    for b in 0..nb {
        let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
        q4k_codes(&blk[16..Q4K_BYTES], &mut w[b * Q4K_QK..b * Q4K_QK + Q4K_QK]);
        ks.push(Q4kScales::of(blk));
    }
    (w, ks)
}

/// `vec_dot_q4k_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4k_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q4K_QK;
    let (w, ks) = q4k_decode(row, nb);
    tiled!(q8s, out, q4k_tile(&ks, &w));
}

/// `R` decoded Q4_K weight rows against `N` activation rows, sharing each activation sub-block
/// load across all `R` weight rows and each weight sub-block load across all `N` activation rows.
///
/// The sub-block scale multiplication (`vmlaq_n_s32`) is folded into one `int32x4_t` accumulator
/// per `(weight row, activation row)` across the 8 sub-blocks, deferring the horizontal sum to
/// once per super-block. Each lane of `sub` is within ±8·15·128 = ±15,360, multiplied by
/// `sc <= 63` gives ±967,680, and summed over 8 sub-blocks stays within ±7.8×10^6 (total sum
/// across 4 lanes within ±3.1×10^7 << `i32::MAX`): integer arithmetic is exact and bit-identical
/// to `q4k_block`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q4k_multi_tile<const R: usize, const N: usize>(
    ks: [&[Q4kScales]; R],
    w: [&[i8]; R],
    q: [&Q8; N],
) -> [[f32; N]; R] {
    let nb = ks[0].len();
    let mut sumf = [[0f32; N]; R];
    for b in 0..nb {
        let a: [&[i8]; N] = q.map(|q| act(q, b));
        let mut sd_v = [[vdupq_n_s32(0); N]; R];
        let mut sm = [[0i32; N]; R];
        for s in 0..8usize {
            let off = s * 32;
            let a_lo: [int8x16_t; N] = std::array::from_fn(|t| ld_s8(a[t], off));
            let a_hi: [int8x16_t; N] = std::array::from_fn(|t| ld_s8(a[t], off + 16));
            let bsum: [i32; N] = std::array::from_fn(|t| q[t].bsums[b * 8 + s]);
            for i in 0..R {
                let w_blk = &w[i][b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let w0 = ld_s8(w_blk, off);
                let w1 = ld_s8(w_blk, off + 16);
                let sc = ks[i][b].sc[s];
                let m = ks[i][b].m[s];
                for t in 0..N {
                    let lo = vdotq_s32(vdupq_n_s32(0), w0, a_lo[t]);
                    let sub = vdotq_s32(lo, w1, a_hi[t]);
                    sd_v[i][t] = vmlaq_n_s32(sd_v[i][t], sub, sc);
                    sm[i][t] += m * bsum[t];
                }
            }
        }
        for i in 0..R {
            let k = &ks[i][b];
            for t in 0..N {
                let sd = vaddvq_s32(sd_v[i][t]);
                sumf[i][t] += q[t].d[b] * (k.d * sd as f32 - k.dmin * sm[i][t] as f32);
            }
        }
    }
    sumf
}

/// `vec_dot_q4k_batch2` at the `dotprod` tier: real 2-row tile (2 weight rows × 4 activation rows
/// = 8 accumulators).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4k_batch2(
    row_a: &[u8],
    row_b: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let nb = in_f / Q4K_QK;
    let (wa, ksa) = q4k_decode(row_a, nb);
    let (wb, ksb) = q4k_decode(row_b, nb);
    let ks = [ksa.as_slice(), ksb.as_slice()];
    let w = [wa.as_slice(), wb.as_slice()];
    let mut r = 0;
    while r + TILE <= q8s.len() {
        let v = q4k_multi_tile::<2, TILE>(ks, w, std::array::from_fn(|t| &q8s[r + t]));
        out_a[r..r + TILE].copy_from_slice(&v[0]);
        out_b[r..r + TILE].copy_from_slice(&v[1]);
        r += TILE;
    }
    while r < q8s.len() {
        let v = q4k_multi_tile::<2, 1>(ks, w, [&q8s[r]]);
        out_a[r] = v[0][0];
        out_b[r] = v[1][0];
        r += 1;
    }
}

/// `vec_dot_q4k_batch8` at the `dotprod` tier: real 8-row tile (8 weight rows × 2 activation rows
/// = 16 accumulators, fitting in 32 NEON registers without spills).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4k_batch8(rows: [&[u8]; 8], q8s: &[Q8], in_f: usize, outs: [&mut [f32]; 8]) {
    const ACT_TILE: usize = 2;
    let nb = in_f / Q4K_QK;
    let decoded: [(Vec<i8>, Vec<Q4kScales>); 8] = rows.map(|row| q4k_decode(row, nb));
    let ks: [&[Q4kScales]; 8] = std::array::from_fn(|i| decoded[i].1.as_slice());
    let w: [&[i8]; 8] = std::array::from_fn(|i| decoded[i].0.as_slice());
    let mut r = 0;
    while r + ACT_TILE <= q8s.len() {
        let v = q4k_multi_tile::<8, ACT_TILE>(ks, w, std::array::from_fn(|t| &q8s[r + t]));
        for i in 0..8 {
            outs[i][r..r + ACT_TILE].copy_from_slice(&v[i]);
        }
        r += ACT_TILE;
    }
    while r < q8s.len() {
        let v = q4k_multi_tile::<8, 1>(ks, w, [&q8s[r]]);
        for i in 0..8 {
            outs[i][r] = v[i][0];
        }
        r += 1;
    }
}

// ─── Q5_K ──────────────────────────────────────────────────────────────────────────────────────

const _: () = assert!(Q5K_QK == Q4K_QK && Q5K_D == Q4K_D && Q5K_MIN == Q4K_MIN);

/// A Q5_K block's 256 codes in element order (`0..=31` each): sub-block `2k` takes the low
/// nibbles of `ql[32k..32k+32]` plus bit `2k` of `qh`, sub-block `2k+1` takes the high nibbles
/// plus bit `2k+1` of `qh`.
#[inline]
#[target_feature(enable = "neon")]
fn q5k_codes(blk: &[u8], out: &mut [i8]) {
    let qh = &blk[16..48];
    let ql = &blk[48..Q5K_BYTES];
    let mask = vdupq_n_u8(0x0F);
    let bit4 = vdupq_n_u8(0x10);
    let qh0 = ld_u8(qh, 0);
    let qh1 = ld_u8(qh, 16);
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for k in 0..4 {
        let u1v = vdupq_n_u8(u1);
        let u2v = vdupq_n_u8(u2);
        for (h, qhv) in [(0usize, qh0), (1, qh1)] {
            let n = ld_u8(ql, 32 * k + 16 * h);
            let hi_e = vandq_u8(vtstq_u8(qhv, u1v), bit4);
            let hi_o = vandq_u8(vtstq_u8(qhv, u2v), bit4);
            st_s8(
                out,
                64 * k + 16 * h,
                vreinterpretq_s8_u8(vorrq_u8(vandq_u8(n, mask), hi_e)),
            );
            st_s8(
                out,
                64 * k + 32 + 16 * h,
                vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(n), hi_o)),
            );
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// `vec_dot_q5k` at the `dotprod` tier. Each sub-block dot stays within ±32·31·128 < 2^17, so
/// `sd` in [`q4k_block`] stays within ±8·63·2^17 < 2^26 (exact, no wrap).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q5k(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    let mut w = [0i8; Q5K_QK];
    for b in 0..in_f / Q5K_QK {
        let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
        q5k_codes(blk, &mut w);
        let [iprod] = dots32::<1>(&w, [act(q8, b)]);
        sumf += q4k_block(&Q4kScales::of(blk), q8, b, &iprod);
    }
    sumf
}

/// `vec_dot_q5k_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q5k_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q5K_QK;
    let mut w = vec![0i8; nb * Q5K_QK];
    let mut ks = Vec::with_capacity(nb);
    for b in 0..nb {
        let blk = &row[b * Q5K_BYTES..b * Q5K_BYTES + Q5K_BYTES];
        q5k_codes(blk, &mut w[b * Q5K_QK..b * Q5K_QK + Q5K_QK]);
        ks.push(Q4kScales::of(blk));
    }
    tiled!(q8s, out, q4k_tile(&ks, &w));
}

// ─── Q6_K ──────────────────────────────────────────────────────────────────────────────────────

/// A Q6_K block's codes, less 32, in element order (`-32..=31` each). Element `half·128 +
/// 32k + l` (`l < 32`) takes its low four bits from `ql[half·64 + l]` (k = 0, 2) or
/// `ql[half·64 + 32 + l]` (k = 1, 3), the low nibble for k < 2 and the high one above, and its
/// top two bits from bits `2k..2k+2` of `qh[half·32 + l]`: the scalar kernel's `q1..q4`.
#[inline]
#[target_feature(enable = "neon")]
fn q6k_codes(blk: &[u8], out: &mut [i8]) {
    let (ql, qh) = (&blk[0..128], &blk[128..192]);
    let (m0f, m30, k32) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x30), vdupq_n_u8(32));
    for half in 0..2 {
        for c in 0..2 {
            let a = ld_u8(ql, half * 64 + 16 * c);
            let b = ld_u8(ql, half * 64 + 32 + 16 * c);
            let h = ld_u8(qh, half * 32 + 16 * c);
            // `(h & 3) << 4`, `((h >> 2) & 3) << 4`, `((h >> 4) & 3) << 4`, `((h >> 6) & 3) << 4`.
            let q = [
                vorrq_u8(vandq_u8(a, m0f), vandq_u8(vshlq_n_u8::<4>(h), m30)),
                vorrq_u8(vandq_u8(b, m0f), vandq_u8(vshlq_n_u8::<2>(h), m30)),
                vorrq_u8(vshrq_n_u8::<4>(a), vandq_u8(h, m30)),
                vorrq_u8(vshrq_n_u8::<4>(b), vandq_u8(vshrq_n_u8::<2>(h), m30)),
            ];
            for (k, q) in q.into_iter().enumerate() {
                // `q - 32` wraps for q < 32, and the wrapped byte read as signed is `q - 32`.
                let v = vreinterpretq_s8_u8(vsubq_u8(q, k32));
                st_s8(out, half * 128 + 32 * k + 16 * c, v);
            }
        }
    }
}

/// A Q6_K super-block's term, the scalar kernel's lines on its sixteen sub-block dots `p` of
/// `q - 32` (each `sumi − 32·bsum`, within ±16·32·128 = 2^16, so `isum` stays within
/// ±16·128·2^16 = 2^27).
#[inline]
fn q6k_block(blk: &[u8], q8: &Q8, b: usize, p: &[i32; 16]) -> f32 {
    let (scales, d) = (&blk[192..Q6K_D], rdf16(&blk[Q6K_D..Q6K_D + 2]));
    let mut isum = 0i32;
    for sub in 0..16 {
        isum += scales[sub] as i8 as i32 * p[sub];
    }
    d * q8.d[b] * isum as f32
}

/// `vec_dot_q6k` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q6k(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    let mut w = [0i8; Q6K_QK];
    for b in 0..in_f / Q6K_QK {
        let blk = &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES];
        q6k_codes(blk, &mut w);
        let [p] = dots16::<1>(&w, [act(q8, b)]);
        sumf += q6k_block(blk, q8, b, &p);
    }
    sumf
}

/// `N` activation rows against a Q6_K row whose codes are decoded in `w`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q6k_tile<const N: usize>(row: &[u8], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for b in 0..w.len() / Q6K_QK {
        let p = dots16::<N>(&w[b * Q6K_QK..b * Q6K_QK + Q6K_QK], q.map(|q| act(q, b)));
        for t in 0..N {
            sumf[t] += q6k_block(
                &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES],
                q[t],
                b,
                &p[t],
            );
        }
    }
    sumf
}

/// `vec_dot_q6k_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q6k_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q6K_QK;
    let mut w = vec![0i8; nb * Q6K_QK];
    for b in 0..nb {
        q6k_codes(
            &row[b * Q6K_BYTES..b * Q6K_BYTES + Q6K_BYTES],
            &mut w[b * Q6K_QK..b * Q6K_QK + Q6K_QK],
        );
    }
    tiled!(q8s, out, q6k_tile(row, &w));
}

// ─── Q8_0 ──────────────────────────────────────────────────────────────────────────────────────

/// The Q8_0 blocks of super-block `b` of `row`: eight blocks, the 256 elements of one
/// activation super-block.
#[inline]
fn q8_0_blocks(row: &[u8], b: usize) -> &[u8] {
    &row[b * 8 * Q8_0_BYTES..(b + 1) * 8 * Q8_0_BYTES]
}

/// The weight scales `d_w` of super-block `blocks`' eight Q8_0 blocks, as f32 (exact).
#[inline]
fn q8_0_scales(blocks: &[u8]) -> [f32; 8] {
    std::array::from_fn(|s| rdf16(&blocks[s * Q8_0_BYTES + Q8_0_D..s * Q8_0_BYTES + Q8_0_D + 2]))
}

/// A super-block's term of a Q8_0 dot, the scalar kernel's lines: `sumf += d8·d_w·iprod` for
/// each of its eight blocks in order (`iprod[s]` within ±32·2^14 = 2^19).
#[inline]
fn q8_0_block(d_w: &[f32; 8], d8: f32, iprod: &[i32; 8], mut sumf: f32) -> f32 {
    for s in 0..8 {
        sumf += d8 * d_w[s] * iprod[s] as f32;
    }
    sumf
}

/// `vec_dot_q8_0` at the `dotprod` tier: each block's codes are dotted where they lie.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q8_0(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let mut sumf = 0f32;
    for b in 0..in_f / 256 {
        let blocks = q8_0_blocks(row, b);
        let a = act(q8, b);
        let mut acc = [vdupq_n_s32(0); 8];
        #[expect(
            clippy::needless_range_loop,
            reason = "`s` is the sub-block: it places the loads as well as the accumulator"
        )]
        for s in 0..8 {
            let at = s * Q8_0_BYTES + 2;
            let w0 = vreinterpretq_s8_u8(ld_u8(blocks, at));
            let w1 = vreinterpretq_s8_u8(ld_u8(blocks, at + 16));
            let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(a, 32 * s));
            acc[s] = vdotq_s32(lo, w1, ld_s8(a, 32 * s + 16));
        }
        let mut iprod = [0i32; 8];
        iprod[..4].copy_from_slice(&hsum4([acc[0], acc[1], acc[2], acc[3]]));
        iprod[4..].copy_from_slice(&hsum4([acc[4], acc[5], acc[6], acc[7]]));
        sumf = q8_0_block(&q8_0_scales(blocks), q8.d[b], &iprod, sumf);
    }
    sumf
}

/// `N` activation rows against a Q8_0 row whose codes are gathered in `w` and whose
/// super-blocks' weight scales are `dw`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_tile<const N: usize>(dw: &[[f32; 8]], w: &[i8], q: [&Q8; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for (b, d_w) in dw.iter().enumerate() {
        let iprod = dots32::<N>(&w[b * 256..b * 256 + 256], q.map(|q| act(q, b)));
        for t in 0..N {
            sumf[t] = q8_0_block(d_w, q[t].d[b], &iprod[t], sumf[t]);
        }
    }
    sumf
}

/// `vec_dot_q8_0_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q8_0_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let nb = in_f / 256;
    let mut w = vec![0i8; nb * 256];
    let blocks = row[..nb * 8 * Q8_0_BYTES].as_chunks::<Q8_0_BYTES>().0;
    for (blk, codes) in blocks.iter().zip(w.as_chunks_mut::<Q8_0_QK>().0) {
        for (c, &x) in codes.iter_mut().zip(&blk[2..]) {
            *c = x as i8;
        }
    }
    let dw: Vec<[f32; 8]> = (0..nb).map(|b| q8_0_scales(q8_0_blocks(row, b))).collect();
    tiled!(q8s, out, q8_0_tile(&dw, &w));
}

// ─── Native 32-element blocks (Q4_0, Q4_1, Q5_0, Q5_1, narrow Q8_0, IQ4_NL) ────────────────────

/// `N` `Q8x32` activation rows against `nb` decoded 32-element weight blocks in `w`, applying
/// `epilogue(b, q[t], iprod, sumf[t])` strictly in block order `0..nb`. Each block's `iprod`
/// stays within ±32·128·128 = ±2^19 (exact, no wrap).
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn blk32_tile<const N: usize>(
    w: &[i8],
    nb: usize,
    q: [&Q8x32; N],
    epilogue: impl Fn(usize, &Q8x32, i32, f32) -> f32,
) -> [f32; N] {
    let mut sumf = [0f32; N];
    let quads = nb / 4;
    for b4 in 0..quads {
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        #[expect(
            clippy::needless_range_loop,
            reason = "`j` is the block within the quad: it places the loads as well as the accumulators"
        )]
        for j in 0..4 {
            let off = (4 * b4 + j) * 32;
            let (w0, w1) = (ld_s8(w, off), ld_s8(w, off + 16));
            for t in 0..N {
                let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(&q[t].qs, off));
                acc[t][j] = vdotq_s32(lo, w1, ld_s8(&q[t].qs, off + 16));
            }
        }
        for t in 0..N {
            let iprods = hsum4(acc[t]);
            for (j, &iprod) in iprods.iter().enumerate() {
                sumf[t] = epilogue(4 * b4 + j, q[t], iprod, sumf[t]);
            }
        }
    }
    for b in quads * 4..nb {
        let off = b * 32;
        let (w0, w1) = (ld_s8(w, off), ld_s8(w, off + 16));
        for t in 0..N {
            let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(&q[t].qs, off));
            let acc = vdotq_s32(lo, w1, ld_s8(&q[t].qs, off + 16));
            sumf[t] = epilogue(b, q[t], vaddvq_s32(acc), sumf[t]);
        }
    }
    sumf
}

/// Run [`blk32_tile`] over `q8s`, [`TILE`] activation rows at a time and then 1 at a time.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn blk32_dot_tiled(
    w: &[i8],
    nb: usize,
    q8s: &[Q8x32],
    out: &mut [f32],
    epilogue: impl Fn(usize, &Q8x32, i32, f32) -> f32 + Copy,
) {
    let mut r = 0;
    while r + TILE <= q8s.len() {
        let v = blk32_tile::<TILE>(w, nb, std::array::from_fn(|t| &q8s[r + t]), epilogue);
        out[r..r + TILE].copy_from_slice(&v);
        r += TILE;
    }
    while r < q8s.len() {
        out[r] = blk32_tile::<1>(w, nb, [&q8s[r]], epilogue)[0];
        r += 1;
    }
}

/// Unpack one 32-element Q5_0/Q5_1 block's 5-bit codes (`0..=31`) from its 32-bit `qh` mask and
/// 16 packed-nibble `qs` bytes into `out[0..32]`.
#[inline]
#[target_feature(enable = "neon")]
fn q5_32_codes(qh: u32, qs: &[u8], out: &mut [i8]) {
    const IDX_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const IDX_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let qh_bytes = vreinterpretq_u8_u32(vdupq_n_u32(qh));
    let b01 = vqtbl1q_u8(qh_bytes, ld_u8(&IDX_LO, 0));
    let b23 = vqtbl1q_u8(qh_bytes, ld_u8(&IDX_HI, 0));
    let bits = ld_u8(&BIT_MASK, 0);
    let bit4 = vdupq_n_u8(0x10);
    let mask = vdupq_n_u8(0x0F);
    let hi_lo = vandq_u8(vtstq_u8(b01, bits), bit4);
    let hi_hi = vandq_u8(vtstq_u8(b23, bits), bit4);
    let n = ld_u8(qs, 0);
    st_s8(
        out,
        0,
        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(n, mask), hi_lo)),
    );
    st_s8(
        out,
        16,
        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(n), hi_hi)),
    );
}

/// `vec_dot_q4_0_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4_0_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q4_0_QK;
    let mut w = vec![0i8; nb * Q4_0_QK];
    let mut d_arr = vec![0f32; nb];
    let mask = vdupq_n_u8(0x0F);
    for b in 0..nb {
        let blk = &row[b * Q4_0_BYTES..b * Q4_0_BYTES + Q4_0_BYTES];
        d_arr[b] = rdf16(&blk[Q4_0_D..Q4_0_D + 2]);
        let n = ld_u8(&blk[2..Q4_0_BYTES], 0);
        st_s8(&mut w, b * Q4_0_QK, vreinterpretq_s8_u8(vandq_u8(n, mask)));
        st_s8(
            &mut w,
            b * Q4_0_QK + 16,
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(n)),
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + d_arr[b] * q.d[b] * (iprod as f32 - 8.0 * q.bsum[b] as f32)
    });
}

/// `vec_dot_q4_1_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q4_1_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q4_1_QK;
    let mut w = vec![0i8; nb * Q4_1_QK];
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    let mask = vdupq_n_u8(0x0F);
    for b in 0..nb {
        let blk = &row[b * Q4_1_BYTES..b * Q4_1_BYTES + Q4_1_BYTES];
        d_arr[b] = rdf16(&blk[Q4_1_D..Q4_1_D + 2]);
        m_arr[b] = rdf16(&blk[Q4_1_MIN..Q4_1_MIN + 2]);
        let n = ld_u8(&blk[4..Q4_1_BYTES], 0);
        st_s8(&mut w, b * Q4_1_QK, vreinterpretq_s8_u8(vandq_u8(n, mask)));
        st_s8(
            &mut w,
            b * Q4_1_QK + 16,
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(n)),
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + q.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q.bsum[b] as f32)
    });
}

/// `vec_dot_q5_0_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q5_0_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q5_0_QK;
    let mut w = vec![0i8; nb * Q5_0_QK];
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * Q5_0_BYTES..b * Q5_0_BYTES + Q5_0_BYTES];
        d_arr[b] = rdf16(&blk[Q5_0_D..Q5_0_D + 2]);
        let qh = u32::from_le_bytes(
            blk[2..6]
                .try_into()
                .expect("the slice has the array's length"),
        );
        q5_32_codes(
            qh,
            &blk[6..Q5_0_BYTES],
            &mut w[b * Q5_0_QK..b * Q5_0_QK + Q5_0_QK],
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + d_arr[b] * q.d[b] * (iprod as f32 - 16.0 * q.bsum[b] as f32)
    });
}

/// `vec_dot_q5_1_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q5_1_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q5_1_QK;
    let mut w = vec![0i8; nb * Q5_1_QK];
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * Q5_1_BYTES..b * Q5_1_BYTES + Q5_1_BYTES];
        d_arr[b] = rdf16(&blk[Q5_1_D..Q5_1_D + 2]);
        m_arr[b] = rdf16(&blk[Q5_1_MIN..Q5_1_MIN + 2]);
        let qh = u32::from_le_bytes(
            blk[4..8]
                .try_into()
                .expect("the slice has the array's length"),
        );
        q5_32_codes(
            qh,
            &blk[8..Q5_1_BYTES],
            &mut w[b * Q5_1_QK..b * Q5_1_QK + Q5_1_QK],
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + q.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q.bsum[b] as f32)
    });
}

/// `vec_dot_q8_0_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_q8_0_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / Q8_0_QK;
    let mut w = vec![0i8; nb * Q8_0_QK];
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * Q8_0_BYTES..b * Q8_0_BYTES + Q8_0_BYTES];
        d_arr[b] = rdf16(&blk[Q8_0_D..Q8_0_D + 2]);
        st_s8(&mut w, b * Q8_0_QK, vreinterpretq_s8_u8(ld_u8(blk, 2)));
        st_s8(
            &mut w,
            b * Q8_0_QK + 16,
            vreinterpretq_s8_u8(ld_u8(blk, 18)),
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + d_arr[b] * q.d[b] * iprod as f32
    });
}

/// `vec_dot_iq4nl_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_iq4nl_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / IQ4NL_QK;
    let mut w = vec![0i8; nb * IQ4NL_QK];
    let mut d_arr = vec![0f32; nb];
    let table = ld_s8(&KVALUES_IQ4NL, 0);
    let mask = vdupq_n_u8(0x0F);
    for b in 0..nb {
        let blk = &row[b * IQ4NL_BYTES..b * IQ4NL_BYTES + IQ4NL_BYTES];
        d_arr[b] = rdf16(&blk[IQ4NL_D..IQ4NL_D + 2]);
        let n = ld_u8(&blk[2..IQ4NL_BYTES], 0);
        st_s8(&mut w, b * IQ4NL_QK, vqtbl1q_s8(table, vandq_u8(n, mask)));
        st_s8(
            &mut w,
            b * IQ4NL_QK + 16,
            vqtbl1q_s8(table, vshrq_n_u8::<4>(n)),
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + d_arr[b] * q.d[b] * iprod as f32
    });
}

/// `vec_dot_mxfp4_32_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_mxfp4_32_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / MXFP4_QK;
    let mut w = vec![0i8; nb * MXFP4_QK];
    let mut d_arr = vec![0f32; nb];
    let table = ld_s8(&KVALUES_MXFP4, 0);
    let mask = vdupq_n_u8(0x0F);
    for b in 0..nb {
        let blk = &row[b * MXFP4_BYTES..b * MXFP4_BYTES + MXFP4_BYTES];
        d_arr[b] = e8m0_to_fp32_half(blk[MXFP4_D]);
        let n = ld_u8(&blk[1..MXFP4_BYTES], 0);
        st_s8(&mut w, b * MXFP4_QK, vqtbl1q_s8(table, vandq_u8(n, mask)));
        st_s8(
            &mut w,
            b * MXFP4_QK + 16,
            vqtbl1q_s8(table, vshrq_n_u8::<4>(n)),
        );
    }
    blk32_dot_tiled(&w, nb, q8s, out, |b, q, iprod, sumf| {
        sumf + d_arr[b] * q.d[b] * iprod as f32
    });
}

/// `N` `Q8x32` activation rows against `nb` decoded 64-element NVFP4 blocks in `w` and `nb * 4`
/// UE4M3 sub-block scales in `d_arr`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn nvfp4_tile<const N: usize>(w: &[i8], d_arr: &[f32], nb: usize, q: [&Q8x32; N]) -> [f32; N] {
    let mut sumf = [0f32; N];
    for b in 0..nb {
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        #[expect(
            clippy::needless_range_loop,
            reason = "`s` is the sub-block: it places the loads as well as the accumulators"
        )]
        for s in 0..4usize {
            let off = b * NVFP4_QK + s * 16;
            let wv = ld_s8(w, off);
            for t in 0..N {
                acc[t][s] = vdotq_s32(vdupq_n_s32(0), wv, ld_s8(&q[t].qs, off));
            }
        }
        for t in 0..N {
            let iprods = hsum4(acc[t]);
            for (s, &iprod) in iprods.iter().enumerate() {
                let act_blk = 2 * b + s / 2;
                sumf[t] += d_arr[b * 4 + s] * q[t].d[act_blk] * iprod as f32;
            }
        }
    }
    sumf
}

/// `vec_dot_nvfp4_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(super) fn vec_dot_nvfp4_batch(row: &[u8], q8s: &[Q8x32], in_f: usize, out: &mut [f32]) {
    let nb = in_f / NVFP4_QK;
    let mut w = vec![0i8; nb * NVFP4_QK];
    let mut d_arr = vec![0f32; nb * 4];
    let table = ld_s8(&KVALUES_MXFP4, 0);
    let mask8 = vdup_n_u8(0x0F);
    for b in 0..nb {
        let blk = &row[b * NVFP4_BYTES..b * NVFP4_BYTES + NVFP4_BYTES];
        for s in 0..4usize {
            d_arr[b * 4 + s] = ue4m3_to_fp32(blk[NVFP4_D + s]);
            let c8: &[u8; 8] = blk[4 + s * 8..4 + s * 8 + 8]
                .try_into()
                .expect("the slice has the array's length");
            // SAFETY: `c8` is 8 readable bytes.
            let raw = unsafe { vld1_u8(c8.as_ptr()) };
            let codes = vcombine_u8(vand_u8(raw, mask8), vshr_n_u8::<4>(raw));
            st_s8(&mut w, b * NVFP4_QK + s * 16, vqtbl1q_s8(table, codes));
        }
    }
    let mut r = 0;
    while r + TILE <= q8s.len() {
        let v = nvfp4_tile::<TILE>(&w, &d_arr, nb, std::array::from_fn(|t| &q8s[r + t]));
        out[r..r + TILE].copy_from_slice(&v);
        r += TILE;
    }
    while r < q8s.len() {
        out[r] = nvfp4_tile::<1>(&w, &d_arr, nb, [&q8s[r]])[0];
        r += 1;
    }
}
