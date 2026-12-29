//! NEON `dotprod` kernels for the ternary and 1/2-bit formats: `TQ2_0`, `TQ1_0`, `PTQ1_0`,
//! `Q1_0`, `PQ1_0`, `Q2_0`, and `PQ2_0`.
//!
//! Every kernel unpacks weight codes in registers with zero heap allocation and accumulates
//! each block's float epilogue in the scalar kernel's exact order, giving bit-identical output.

use super::*;

/// Multiply 16 bytes by 3 modulo 256 in parallel.
#[inline]
#[target_feature(enable = "neon")]
fn tq1_mul3(x: uint8x16_t) -> uint8x16_t {
    vaddq_u8(x, vaddq_u8(x, x))
}

/// Multiply 8 bytes by 3 modulo 256 in parallel.
#[inline]
#[target_feature(enable = "neon")]
fn tq1_mul3_8(x: uint8x8_t) -> uint8x8_t {
    vadd_u8(x, vadd_u8(x, x))
}

/// Convert 16 bytes `x = (b * 3^n) mod 256` directly into signed ternary weights
/// `(((x as u16 * 3) >> 8) - 1) ∈ {-1, 0, +1}`.
#[inline]
#[target_feature(enable = "neon")]
fn tq1_digits_m1(x: uint8x16_t) -> int8x16_t {
    // `vcgeq_u8` yields 0xFF (-1 as i8) when true, 0 when false.
    // Summing >= 86 and >= 171 gives {0, -1, -2}; subtracting from -1 gives {-1, 0, +1}.
    let c86 = vreinterpretq_s8_u8(vcgeq_u8(x, vdupq_n_u8(86)));
    let c171 = vreinterpretq_s8_u8(vcgeq_u8(x, vdupq_n_u8(171)));
    vsubq_s8(vdupq_n_s8(-1), vaddq_s8(c86, c171))
}

/// Load 8 bytes from `s` at `off`, bounds-checked.
#[inline]
#[target_feature(enable = "neon")]
fn ld_u8_8(s: &[u8], off: usize) -> uint8x8_t {
    let c: &[u8; 8] = s[off..off + 8]
        .try_into()
        .expect("the slice has the array's length");
    // SAFETY: `c` is 8 readable bytes.
    unsafe { vld1_u8(c.as_ptr()) }
}

/// Dot 16 `int8x16_t` weight vectors (one 256-element super-block, `|w| <= 2`) against `q8s`
/// for super-block `b`, updating `out[r] += d * q8s[r].d[b] * iprod as f32`. Each lane holds at
/// most 64·2·128 = 16,384 (exact, no wrap).
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot256_block_tiled(w: &[int8x16_t; 16], d: f32, b: usize, q8s: &[Q8], out: &mut [f32]) {
    let mut r = 0;
    while r + TILE <= q8s.len() {
        let a: [&[i8]; TILE] = std::array::from_fn(|t| act(&q8s[r + t], b));
        let mut acc = [vdupq_n_s32(0); TILE];
        for (k, &wk) in w.iter().enumerate() {
            let off = k * 16;
            for t in 0..TILE {
                acc[t] = vdotq_s32(acc[t], wk, ld_s8(a[t], off));
            }
        }
        let iprods = hsum4(acc);
        for t in 0..TILE {
            out[r + t] += d * q8s[r + t].d[b] * iprods[t] as f32;
        }
        r += TILE;
    }
    while r < q8s.len() {
        let a = act(&q8s[r], b);
        let mut acc = vdupq_n_s32(0);
        for (k, &wk) in w.iter().enumerate() {
            acc = vdotq_s32(acc, wk, ld_s8(a, k * 16));
        }
        out[r] += d * q8s[r].d[b] * vaddvq_s32(acc) as f32;
        r += 1;
    }
}

// ─── TQ2_0 ─────────────────────────────────────────────────────────────────────────────────────

/// `vec_dot_tq2_0_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_tq2_0_batch(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / TQ2_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    let mask3 = vdupq_n_u8(3);
    let ones = vdupq_n_s8(1);
    for b in 0..nb {
        let blk = &row[b * TQ2_0_BYTES..b * TQ2_0_BYTES + TQ2_0_BYTES];
        let d = rdf16(&blk[TQ2_0_D..TQ2_0_D + 2]);
        let mut w = [vdupq_n_s8(0); 16];
        for chunk in 0..2usize {
            let mut q0 = ld_u8(blk, chunk * 32);
            let mut q1 = ld_u8(blk, chunk * 32 + 16);
            for l in 0..4usize {
                let dst = chunk * 8 + l * 2;
                w[dst] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask3)), ones);
                w[dst + 1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask3)), ones);
                q0 = vshrq_n_u8::<2>(q0);
                q1 = vshrq_n_u8::<2>(q1);
            }
        }
        dot256_block_tiled(&w, d, b, q8s, out);
    }
}

// ─── TQ1_0 ─────────────────────────────────────────────────────────────────────────────────────

/// `vec_dot_tq1_0_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_tq1_0_batch(
    row: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / TQ1_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * TQ1_0_BYTES..b * TQ1_0_BYTES + TQ1_0_BYTES];
        let d = rdf16(&blk[TQ1_0_D..TQ1_0_D + 2]);

        let x0_lo = ld_u8(blk, 0);
        let x0_hi = ld_u8(blk, 16);
        let x1_lo = tq1_mul3(x0_lo);
        let x1_hi = tq1_mul3(x0_hi);
        let x2_lo = tq1_mul3(x1_lo);
        let x2_hi = tq1_mul3(x1_hi);
        let x3_lo = tq1_mul3(x2_lo);
        let x3_hi = tq1_mul3(x2_hi);
        let x4_lo = tq1_mul3(x3_lo);
        let x4_hi = tq1_mul3(x3_hi);

        let e0 = ld_u8(blk, 32);
        let e1 = tq1_mul3(e0);
        let e2 = tq1_mul3(e1);
        let e3 = tq1_mul3(e2);
        let e4 = tq1_mul3(e3);

        let h0 = [blk[48], blk[49], blk[50], blk[51]];
        let h1 = h0.map(|v| v.wrapping_mul(3));
        let h2 = h1.map(|v| v.wrapping_mul(3));
        let h3 = h2.map(|v| v.wrapping_mul(3));
        let h_bytes = [
            h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3],
            h3[0], h3[1], h3[2], h3[3],
        ];
        let h_all = ld_u8(&h_bytes, 0);

        let pre = [
            x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi, x3_lo, x3_hi, x4_lo, x4_hi, e0, e1, e2, e3,
            e4, h_all,
        ];
        let w = pre.map(|v| tq1_digits_m1(v));
        dot256_block_tiled(&w, d, b, q8s, out);
    }
}

// ─── PTQ1_0 ────────────────────────────────────────────────────────────────────────────────────

/// Dot `subs` (2 or 4) 32-element sub-blocks in `w` against `q8s` for block `b`, accumulating
/// `out[r] += d * Σ_{sub} q8.d[subs*b + sub] * iprod[sub] as f32` in exact scalar order.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8x32_subs_tiled(w: &[[int8x16_t; 2]], d: f32, b: usize, q8s: &[Q8x32], out: &mut [f32]) {
    let subs = w.len();
    debug_assert!(subs == 2 || subs == 4);
    let mut r = 0;
    while r + TILE <= q8s.len() {
        let mut acc = [[vdupq_n_s32(0); 4]; TILE];
        for (sub, &[w0, w1]) in w.iter().enumerate() {
            let off = (subs * b + sub) * 32;
            for t in 0..TILE {
                let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(&q8s[r + t].qs, off));
                acc[t][sub] = vdotq_s32(lo, w1, ld_s8(&q8s[r + t].qs, off + 16));
            }
        }
        for t in 0..TILE {
            let iprods = hsum4(acc[t]);
            let q8 = &q8s[r + t];
            let mut sumi = 0f32;
            for (sub, &iprod) in iprods[..subs].iter().enumerate() {
                sumi += q8.d[subs * b + sub] * iprod as f32;
            }
            out[r + t] += d * sumi;
        }
        r += TILE;
    }
    while r < q8s.len() {
        let q8 = &q8s[r];
        let mut acc = [vdupq_n_s32(0); 4];
        for (sub, &[w0, w1]) in w.iter().enumerate() {
            let off = (subs * b + sub) * 32;
            let lo = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(&q8.qs, off));
            acc[sub] = vdotq_s32(lo, w1, ld_s8(&q8.qs, off + 16));
        }
        let iprods = hsum4(acc);
        let mut sumi = 0f32;
        for (sub, &iprod) in iprods[..subs].iter().enumerate() {
            sumi += q8.d[subs * b + sub] * iprod as f32;
        }
        out[r] += d * sumi;
        r += 1;
    }
}

/// `vec_dot_ptq1_0_batch` at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_ptq1_0_batch(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / PTQ1_0_QK;
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * PTQ1_0_BYTES..b * PTQ1_0_BYTES + PTQ1_0_BYTES];
        let d = rdf16(&blk[26..28]);

        let e0 = ld_u8(blk, 0);
        let e1 = tq1_mul3(e0);
        let e2 = tq1_mul3(e1);
        let e3 = tq1_mul3(e2);
        let e4 = tq1_mul3(e3);

        let f0 = ld_u8_8(blk, 16);
        let f1 = tq1_mul3_8(f0);
        let f2 = tq1_mul3_8(f1);
        let f3 = tq1_mul3_8(f2);
        let f4 = tq1_mul3_8(f3);

        let [b0, b1] = [blk[24], blk[25]];
        let (c0, c1) = (b0.wrapping_mul(3), b1.wrapping_mul(3));
        let (d0, d1) = (c0.wrapping_mul(3), c1.wrapping_mul(3));
        let (e0h, e1h) = (d0.wrapping_mul(3), d1.wrapping_mul(3));
        let h_bytes = [b0, b1, c0, c1, d0, d1, e0h, e1h];
        let h_all = ld_u8_8(&h_bytes, 0);

        let w = [
            [tq1_digits_m1(e0), tq1_digits_m1(e1)],
            [tq1_digits_m1(e2), tq1_digits_m1(e3)],
            [tq1_digits_m1(e4), tq1_digits_m1(vcombine_u8(f0, f1))],
            [
                tq1_digits_m1(vcombine_u8(f2, f3)),
                tq1_digits_m1(vcombine_u8(f4, h_all)),
            ],
        ];
        dot_q8x32_subs_tiled(&w, d, b, q8s, out);
    }
}

// ─── Q1_0 & PQ1_0 ──────────────────────────────────────────────────────────────────────────────

/// Unpack 32 LSB-first sign bits into two `int8x16_t` vectors of `{-1, +1}`.
#[inline]
#[target_feature(enable = "neon")]
fn q1_0_unpack_32(bits: u32) -> [int8x16_t; 2] {
    const IDX_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const IDX_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bytes = vreinterpretq_u8_u32(vdupq_n_u32(bits));
    let b01 = vqtbl1q_u8(bytes, ld_u8(&IDX_LO, 0));
    let b23 = vqtbl1q_u8(bytes, ld_u8(&IDX_HI, 0));
    let mask = ld_u8(&BIT_MASK, 0);
    let pos1 = vdupq_n_s8(1);
    let neg1 = vdupq_n_s8(-1);
    [
        vbslq_s8(vtstq_u8(b01, mask), pos1, neg1),
        vbslq_s8(vtstq_u8(b23, mask), pos1, neg1),
    ]
}

/// `vec_dot_q1_0_batch` at the `dotprod` tier (`QK = 128` for `Q1_0`, `QK = 64` for `PQ1_0`).
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q1_0_batch<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q1_0_block_bytes(QK);
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        let d = rdf16(blk);
        let mut w = [[vdupq_n_s8(0); 2]; 4];
        for (sub, dst) in w[..subs].iter_mut().enumerate() {
            let bits = u32::from_le_bytes(
                blk[2 + sub * 4..2 + sub * 4 + 4]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            *dst = q1_0_unpack_32(bits);
        }
        dot_q8x32_subs_tiled(&w[..subs], d, b, q8s, out);
    }
}

// ─── Q2_0 & PQ2_0 ──────────────────────────────────────────────────────────────────────────────

/// Unpack 16 packed `Q2_0`/`PQ2_0` bytes (64 2-bit codes, 4 per byte LSB-first) into four
/// `int8x16_t` vectors of `0..=3` codes in linear element order `0..64`.
#[inline]
#[target_feature(enable = "neon")]
fn q2_0_unpack_64(raw: uint8x16_t) -> [int8x16_t; 4] {
    let mask3 = vdupq_n_u8(3);
    let c0 = vandq_u8(raw, mask3);
    let c1 = vandq_u8(vshrq_n_u8::<2>(raw), mask3);
    let c2 = vandq_u8(vshrq_n_u8::<4>(raw), mask3);
    let c3 = vshrq_n_u8::<6>(raw);
    let p01_lo = vreinterpretq_u16_u8(vzip1q_u8(c0, c1));
    let p23_lo = vreinterpretq_u16_u8(vzip1q_u8(c2, c3));
    let p01_hi = vreinterpretq_u16_u8(vzip2q_u8(c0, c1));
    let p23_hi = vreinterpretq_u16_u8(vzip2q_u8(c2, c3));
    [
        vreinterpretq_s8_u16(vzip1q_u16(p01_lo, p23_lo)),
        vreinterpretq_s8_u16(vzip2q_u16(p01_lo, p23_lo)),
        vreinterpretq_s8_u16(vzip1q_u16(p01_hi, p23_hi)),
        vreinterpretq_s8_u16(vzip2q_u16(p01_hi, p23_hi)),
    ]
}

/// `vec_dot_q2_0_batch` at the `dotprod` tier (`QK = 64` for `Q2_0`, `QK = 128` for `PQ2_0`).
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn vec_dot_q2_0_batch<const QK: usize>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / QK;
    let subs = QK / 32;
    let bpr = q2_0_block_bytes(QK);
    out[..q8s.len()].fill(0.0);
    if q8s.is_empty() {
        return;
    }
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        let d = rdf16(&blk[0..2]);
        for pair in 0..subs / 2 {
            let [w0, w1, w2, w3] = q2_0_unpack_64(ld_u8(blk, 2 + pair * 16));
            let s0 = subs * b + 2 * pair;
            let s1 = s0 + 1;
            let off0 = s0 * 32;
            let off1 = s1 * 32;
            let mut r = 0;
            while r + TILE <= q8s.len() {
                let mut acc0 = [vdupq_n_s32(0); TILE];
                let mut acc1 = [vdupq_n_s32(0); TILE];
                for t in 0..TILE {
                    let qs = &q8s[r + t].qs;
                    let lo0 = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(qs, off0));
                    acc0[t] = vdotq_s32(lo0, w1, ld_s8(qs, off0 + 16));
                    let lo1 = vdotq_s32(vdupq_n_s32(0), w2, ld_s8(qs, off1));
                    acc1[t] = vdotq_s32(lo1, w3, ld_s8(qs, off1 + 16));
                }
                let ip0 = hsum4(acc0);
                let ip1 = hsum4(acc1);
                for t in 0..TILE {
                    let q8 = &q8s[r + t];
                    out[r + t] += d * q8.d[s0] * (ip0[t] as f32 - q8.bsum[s0] as f32);
                    out[r + t] += d * q8.d[s1] * (ip1[t] as f32 - q8.bsum[s1] as f32);
                }
                r += TILE;
            }
            while r < q8s.len() {
                let q8 = &q8s[r];
                let lo0 = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(&q8.qs, off0));
                let ip0 = vaddvq_s32(vdotq_s32(lo0, w1, ld_s8(&q8.qs, off0 + 16)));
                out[r] += d * q8.d[s0] * (ip0 as f32 - q8.bsum[s0] as f32);
                let lo1 = vdotq_s32(vdupq_n_s32(0), w2, ld_s8(&q8.qs, off1));
                let ip1 = vaddvq_s32(vdotq_s32(lo1, w3, ld_s8(&q8.qs, off1 + 16)));
                out[r] += d * q8.d[s1] * (ip1 as f32 - q8.bsum[s1] as f32);
                r += 1;
            }
        }
    }
}
