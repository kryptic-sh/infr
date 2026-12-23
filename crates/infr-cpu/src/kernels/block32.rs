//! Native 32-block int8 batch kernels: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and the 8-row tile.

use super::*;

/// Batched Q8_0 dot at native 32-block granularity: `y = d_w·qw` exactly (no min term — the i8 sign
/// already encodes it, see `dequant_block`'s Q8_0 case), so `Σy·x = d_w·Σ(qw·x) ≈ d_w·d8·Σ(qw·q8)`.
/// The weight row's per-block `d_w` is read once, then dotted against every one of the `count` token
/// activations — same amortization as the other `_batch` kernels, just without an f32 intermediate.
/// Dispatches to the best SIMD path available at runtime (avx512bw → avx2 → scalar) — this is
/// DiffusionGemma's `down` projection kernel (`n_ff_exp=704` isn't a multiple of 256, so it can't use
/// the K-quant/Q8_0-256 batch path), previously the single largest scalar hot loop in the MoE
/// arm (measured via `prof.prof_ops`'s per-stage MoeFfn breakdown).
/// AVX512-VNNI variant of [`vec_dot_q8_0_32_batch_avx512bw`]: dpbusd fuses the maddubs+madd pair
/// (sign trick unchanged: `dpbusd(|qw|, sign(q8,qw))`; |qw| ≤128 × |q8| ≤127 never saturated the
/// i16 chain either, so this is bit-identical — same per-4-byte i32 group sums, same hadd and the
/// same two SEPARATE f32 adds per pair as the scalar oracle).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let pairs = nb / 2;
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let qw0 = load256(row, b0 * bpr + 2);
            let qw1 = load256(row, b1 * bpr + 2);
            let qx_z = load512(&q8.qs, b0 * Q8_0_QK);
            let qx0 = _mm512_castsi512_si256(qx_z);
            let qx1 = _mm512_extracti64x4_epi64::<1>(qx_z);
            let qw_abs0 = _mm256_abs_epi8(qw0);
            let qw_abs1 = _mm256_abs_epi8(qw1);
            let qx_s0 = _mm256_sign_epi8(qx0, qw0);
            let qx_s1 = _mm256_sign_epi8(qx1, qw1);
            let qw_a_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qw_abs0), qw_abs1);
            let qx_s_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qx_s0), qx_s1);
            let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qw_a_z, qx_s_z);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
            sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let qw = load256(row, b * bpr + 2);
            let q8v = load256(&q8.qs, b * Q8_0_QK);
            let qw_abs = _mm256_abs_epi8(qw);
            let qx_signed = _mm256_sign_epi8(q8v, qw);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qw_abs, qx_signed);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q8_0_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    // Native 32-block weight: `nb = in_f / 32` covers the whole row only when 32-aligned. This
    // guard is the 32-block sibling of the `in_f % 256` asserts on the K-quant kernels — it turns
    // a mis-route (e.g. a non-32-multiple `in_f`, or a wrongly-dispatched dtype) into a loud debug
    // panic instead of a silent truncated dot (the Q8_0-on-256-block bug class).
    debug_assert_eq!(
        in_f % Q8_0_QK,
        0,
        "vec_dot_q8_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_q8_0_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx512::<CAP>() {
            // SAFETY: avx512bw detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_q8_0_32_batch_avx512bw(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_q8_0_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_q8_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Scalar fallback for `vec_dot_q8_0_32_batch`; also used on non-x86 targets, and the exactness
/// oracle the SIMD kernels below are tested against.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q8_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES; // f16 d (2B) + 32 × i8 qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let qw = &row[b * bpr + 2..b * bpr + bpr];
            let q8b = &q8.qs[b * Q8_0_QK..b * Q8_0_QK + Q8_0_QK];
            let mut iprod = 0i32;
            for i in 0..Q8_0_QK {
                iprod += qw[i] as i8 as i32 * q8b[i] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// AVX2 kernel for `vec_dot_q8_0_32_batch`: one native 32-element Q8_0 block per iteration. Same
/// sign trick as `vec_dot_q8_0_avx2` (`maddubs(abs(qw), sign(qw)·qx)`), just scaled per-block instead
/// of per-256-superblock (each native block carries its own `d_w`, and the activation's own `d[b]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let qw = load256(row, b * bpr + 2);
            let q8v = load256(&q8.qs, b * Q8_0_QK);
            let qw_abs = _mm256_abs_epi8(qw);
            let qx_signed = _mm256_sign_epi8(q8v, qw);
            let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
            let sum32 = _mm256_madd_epi16(prod, ones);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// AVX-512BW kernel for `vec_dot_q8_0_32_batch`: TWO native 32-element blocks per iteration (64
/// elems / zmm), mirroring `vec_dot_q8_0_avx512bw`'s pairing trick — sign trick applied at ymm level,
/// then packed into a zmm for one `maddubs512 → madd512` pass. `nb` is even for every shape this
/// crate has seen (e.g. DiffusionGemma's 22), but an odd tail block is handled scalarly for safety.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q8_0_32_batch_avx512bw(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q8_0_QK;
    let bpr = Q8_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q8_0_32_batch_avx512bw",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q8_0_QK),
        false,
        out,
    );
    let ones512 = _mm512_set1_epi16(1i16);
    let ones256 = _mm256_set1_epi16(1i16);
    let pairs = nb / 2;
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q8_0_D..b * bpr + Q8_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let qw0 = load256(row, b0 * bpr + 2);
            let qw1 = load256(row, b1 * bpr + 2);
            // b0/b1 activation bytes are contiguous (`Q8x32::qs` is laid out `[b*32..b*32+32]`).
            let qx_z = load512(&q8.qs, b0 * Q8_0_QK);
            let qx0 = _mm512_castsi512_si256(qx_z);
            let qx1 = _mm512_extracti64x4_epi64::<1>(qx_z);
            let qw_abs0 = _mm256_abs_epi8(qw0);
            let qw_abs1 = _mm256_abs_epi8(qw1);
            let qx_s0 = _mm256_sign_epi8(qx0, qw0);
            let qx_s1 = _mm256_sign_epi8(qx1, qw1);
            let qw_a_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qw_abs0), qw_abs1);
            let qx_s_z = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(qx_s0), qx_s1);
            let prod = _mm512_maddubs_epi16(qw_a_z, qx_s_z);
            let sum32_z = _mm512_madd_epi16(prod, ones512);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            // Two SEPARATE f32 adds (not `sumf += a + b`) — matches the scalar oracle's per-block
            // sequential accumulation order exactly (f32 addition isn't associative).
            sumf += d_arr[b0] * q8.d[b0] * iprod0 as f32;
            sumf += d_arr[b1] * q8.d[b1] * iprod1 as f32;
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let qw = load256(row, b * bpr + 2);
            let q8v = load256(&q8.qs, b * Q8_0_QK);
            let qw_abs = _mm256_abs_epi8(qw);
            let qx_signed = _mm256_sign_epi8(q8v, qw);
            let prod = _mm256_maddubs_epi16(qw_abs, qx_signed);
            let sum32 = _mm256_madd_epi16(prod, ones256);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * iprod as f32;
        }
        out[r] = sumf;
    }
}

/// Batched Q5_0 dot at native 32-block granularity: `y = d_w·(code−16)`, `code ∈ 0..31` (4 nibble
/// bits from `qs` + 1 high bit from `qh`, per `dequant_block`'s Q5_0 case) — so
/// `Σy·x = d_w·(Σcode·x − 16·Σx) ≈ d_w·d8·(Σcode·q8 − 16·bsum)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q5_0_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q5_0_QK,
        0,
        "vec_dot_q5_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(k) = rows::Q5_0Rows::<CAP>::new(in_f) {
        return k.batch(row, q8s, out);
    }
    vec_dot_q5_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Interleaved-x8 tile over native 32-element blocks (AVX512-VNNI) for the MoE `down`
/// projections — the interleaved Q4_K pack's structure (`repack::Q4kPackGroup`) at Q8_0/Q5_0's
/// own block size.
/// Weights become UNSIGNED for dpbusd: Q5_0's 5-bit codes already are (0..31; the −16 rides the
/// `−16·bsum` term); Q8_0's signed bytes are biased `+128` at repack and the exact integer
/// correction `−128·bsum[b]` is applied per block — both integer-exact, so results stay
/// bit-identical to the scalar oracles (same per-block f32 expression and order).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
unsafe fn vec_dot_q32_batch8_ilv_vnni(
    rows: [&[u8]; 8],
    q8s: &[Q8x32],
    in_f: usize,
    outs: [&mut [f32]; 8],
    q5: bool, // false = Q8_0 (bias +128), true = Q5_0 (codes, −16·bsum)
) {
    use std::arch::x86_64::*;
    let (qk, d_at) = if q5 {
        (Q5_0_QK, Q5_0_D)
    } else {
        (Q8_0_QK, Q8_0_D)
    };
    let nb = in_f / qk;
    let bias = _mm_set1_epi8(-128i8); // +128 == xor 0x80 on u8 lanes

    // ── repack: per row, unsigned block bytes; then interleave 8-byte groups across rows ──
    // ilv[b*256 + g*64 + i*8 .. +8] = row i, block b, byte group g.
    let mut d_w: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0f32; nb]);
    // PERM-ordered per-block f32 weight-scale vector (see the q4k ilv kernel's d_vec).
    let mut d_vec = vec![_mm256_setzero_ps(); nb];
    let mut ilv = vec![0u8; nb * 256];
    {
        // One length for both formats' codes.
        const { assert!(Q5_0_QK == Q8_0_QK) };
        let bpr = if q5 { Q5_0_BYTES } else { Q8_0_BYTES };
        let mut tmp = [[0u8; Q8_0_QK]; 8];
        for b in 0..nb {
            for i in 0..8 {
                let blk = &rows[i][b * bpr..b * bpr + bpr];
                d_w[i][b] = rdf16(&blk[d_at..d_at + 2]);
                if q5 {
                    let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
                    let qs = &blk[6..Q5_0_BYTES];
                    for j in 0..16 {
                        let xh0 = ((qh >> j) << 4) & 0x10;
                        let xh1 = (qh >> (j + 12)) & 0x10;
                        tmp[i][j] = (qs[j] as u32 & 0x0F | xh0) as u8;
                        tmp[i][j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
                    }
                } else {
                    // Q8_0: bias the signed bytes to unsigned (two 16-byte xors).
                    let q = &blk[2..Q8_0_BYTES];
                    let v0 = load128(q, 0);
                    let v1 = load128(q, 16);
                    _mm_storeu_si128(tmp[i].as_mut_ptr() as *mut __m128i, _mm_xor_si128(v0, bias));
                    _mm_storeu_si128(
                        tmp[i][16..].as_mut_ptr() as *mut __m128i,
                        _mm_xor_si128(v1, bias),
                    );
                }
            }
            for g in 0..4usize {
                let dst = &mut ilv[b * 256 + g * 64..b * 256 + g * 64 + 64];
                for i in 0..8 {
                    dst[i * 8..i * 8 + 8].copy_from_slice(&tmp[i][g * 8..g * 8 + 8]);
                }
            }
            const PERM: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];
            d_vec[b] = _mm256_setr_ps(
                d_w[PERM[0]][b],
                d_w[PERM[1]][b],
                d_w[PERM[2]][b],
                d_w[PERM[3]][b],
                d_w[PERM[4]][b],
                d_w[PERM[5]][b],
                d_w[PERM[6]][b],
                d_w[PERM[7]][b],
            );
        }
    }

    let sub = if q5 { 16i32 } else { 128i32 }; // per-block bsum multiplier to subtract
    let [o0, o1, o2, o3, o4, o5, o6, o7] = outs;
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf_v = _mm256_setzero_ps();
        for b in 0..nb {
            let mut acc = _mm512_setzero_si512();
            let q8b = &q8.qs[b * qk..b * qk + qk];
            for g in 0..4usize {
                let w = load512(&ilv, b * 256 + g * 64);
                let a = _mm512_set1_epi64((q8b[g * 8..].as_ptr() as *const i64).read_unaligned());
                acc = _mm512_dpbusd_epi32(acc, w, a);
            }
            let lo = _mm512_castsi512_si256(acc);
            let hi = _mm512_extracti64x4_epi64::<1>(acc);
            let sums_perm = _mm256_hadd_epi32(lo, hi);
            // Same expression as the scalar oracles, 8 rows wide (no FMA — each mul/add rounds
            // separately, matching the scalar `d_w * q8.d * iprod` left-assoc sequence): Q8_0 has
            // no bsum term of its own (the −128·bsum was the bias correction, folded into
            // `corr`); Q5_0's −16·bsum likewise.
            let corr = _mm256_set1_epi32(sub * q8.bsum[b]);
            let iprod_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(sums_perm, corr));
            let scale = _mm256_mul_ps(d_vec[b], _mm256_set1_ps(q8.d[b]));
            sumf_v = _mm256_add_ps(sumf_v, _mm256_mul_ps(scale, iprod_f));
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), sumf_v);
        o0[r] = lanes[0];
        o1[r] = lanes[1];
        o4[r] = lanes[2];
        o5[r] = lanes[3];
        o2[r] = lanes[4];
        o3[r] = lanes[5];
        o6[r] = lanes[6];
        o7[r] = lanes[7];
    }
}

/// 8-row tile dispatcher for the native-32-block dots (Q8_0/Q5_0): the interleaved VNNI kernel
/// on capable hardware, else 8x the per-row batch kernel.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q32_batch8<const CAP: bool>(
    rows: [&[u8]; 8],
    q8s: &[Q8x32],
    in_f: usize,
    outs: [&mut [f32]; 8],
    q5: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            return unsafe { vec_dot_q32_batch8_ilv_vnni(rows, q8s, in_f, outs, q5) };
        }
    }
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let [mut_o0, mut_o1, mut_o2, mut_o3, mut_o4, mut_o5, mut_o6, mut_o7] = outs;
    let per = |row: &[u8], out: &mut [f32]| {
        if q5 {
            vec_dot_q5_0_32_batch::<CAP>(row, q8s, in_f, out);
        } else {
            vec_dot_q8_0_32_batch::<CAP>(row, q8s, in_f, out);
        }
    };
    per(r0, mut_o0);
    per(r1, mut_o1);
    per(r2, mut_o2);
    per(r3, mut_o3);
    per(r4, mut_o4);
    per(r5, mut_o5);
    per(r6, mut_o6);
    per(r7, mut_o7);
}

/// Expand one weight row's Q5_0 codes (5-bit, 0..31, the UNSIGNED pre-`−16` values) into a
/// flat `[nb*32]` u8 buffer (`dec.codes`, with each block's scale in `dec.d`) ONCE per row
/// — the scalar kernel re-decoded nibble+high-bit per (activation-row, block), which
/// multiplied the decode cost by the batch size. Shared by the SIMD kernels; layout
/// `flat[b*32 + j]` = code j of block b (j 0..15 = lo nibbles, 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn q5_0_expand_codes(row: &[u8], nb: usize, dec: &mut rows::Q5_0Dec) {
    let bpr = Q5_0_BYTES;
    dec.codes.resize(nb * Q5_0_QK, 0);
    dec.d.resize(nb, 0.0);
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        dec.d[b] = rdf16(&blk[Q5_0_D..Q5_0_D + 2]);
        let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
        let qs = &blk[6..Q5_0_BYTES];
        let f = &mut dec.codes[b * Q5_0_QK..b * Q5_0_QK + Q5_0_QK];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            f[j] = (qs[j] as u32 & 0x0F | xh0) as u8;
            f[j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
        }
    }
}

/// The AVX2 per-token dots of [`vec_dot_q5_0_32_batch`] over a row
/// [`q5_0_expand_codes`] decoded.
///
/// # Safety
/// The CPU must have `avx2`, and `dec` must be a whole decoded row.
///
/// One `maddubs(code_u8, q8_s8)` block dot per (row, block) — codes ≤31 × |q8| ≤127 can't
/// saturate the i16 pair sums. Bit-identical to the scalar oracle (integer dot exact; the
/// per-block f32 accumulation expression and order are unchanged).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5_0_32_dec_avx2(dec: &rows::Q5_0Dec, q8s: &[Q8x32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = dec.nb();
    assert_q8x32_batch_bounds(
        "vec_dot_q5_0_32_dec_avx2",
        &[],
        0,
        q8s,
        nb.saturating_mul(Q5_0_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr) = (&dec.codes, &dec.d);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let code = load256(flat, b * Q5_0_QK);
            let q8v = load256(&q8.qs, b * Q5_0_QK);
            let prod = _mm256_maddubs_epi16(code, q8v);
            let sum32 = _mm256_madd_epi16(prod, ones);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// The AVX-512 VNNI per-token dots of [`vec_dot_q5_0_32_batch`] over a row
/// [`q5_0_expand_codes`] decoded.
///
/// # Safety
/// The CPU must have `avx512bw,avx512vnni,avx512vl`, and `dec` must be a whole decoded row.
///
/// Two blocks per zmm, `dpbusd` in place of the maddubs+madd pair (see the AVX2 variant's
/// bit-identity note; the two per-block f32 adds stay SEPARATE and in scalar order).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5_0_32_dec_vnni(dec: &rows::Q5_0Dec, q8s: &[Q8x32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = dec.nb();
    assert_q8x32_batch_bounds(
        "vec_dot_q5_0_32_dec_vnni",
        &[],
        0,
        q8s,
        nb.saturating_mul(Q5_0_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr) = (&dec.codes, &dec.d);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let code_z = load512(flat, b0 * Q5_0_QK);
            let qx_z = load512(&q8.qs, b0 * Q5_0_QK);
            let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            sumf += d_arr[b0] * q8.d[b0] * (iprod0 as f32 - 16.0 * q8.bsum[b0] as f32);
            sumf += d_arr[b1] * q8.d[b1] * (iprod1 as f32 - 16.0 * q8.bsum[b1] as f32);
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let code = load256(flat, b * Q5_0_QK);
            let q8v = load256(&q8.qs, b * Q5_0_QK);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_q5_0_32_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q5_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q5_0_QK;
    let bpr = Q5_0_BYTES; // f16 d (2B) + u32 qh (4B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q5_0_D..b * bpr + Q5_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
            let qs = &blk[6..Q5_0_BYTES];
            let q8b = &q8.qs[b * Q5_0_QK..b * Q5_0_QK + Q5_0_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let code0 = ((qs[j] as u32 & 0x0F) | xh0) as i32;
                let code1 = ((qs[j] as u32 >> 4) | xh1) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 16.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Batched Q4_0 dot at native 32-block granularity: `y = d_w·(code−8)`, `code ∈ 0..15` (4 nibble
/// bits from `qs`, per `dequant_block`'s Q4_0 case) — so
/// `Σy·x = d_w·(Σcode·x − 8·Σx) ≈ d_w·d8·(Σcode·q8 − 8·bsum)`. Q4_0 is [`vec_dot_q5_0_32_batch`]
/// without the 5th (`qh`) bit and with offset 8 not 16; block stride is 18 bytes not 22.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q4_0_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q4_0_QK,
        0,
        "vec_dot_q4_0_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_q4_0_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_q4_0_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_q4_0_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q4_0 codes (4-bit, 0..15, the UNSIGNED pre-`−8` values) into a flat
/// `[nb*32]` u8 buffer ONCE per row (mirrors [`q5_0_expand_codes`] without the `qh` high bit).
/// Shared by the SIMD kernels; layout `flat[b*32 + j]` = code j of block b (j 0..15 = lo nibbles,
/// 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q4_0_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<u8>, Vec<f32>) {
    let mut flat = vec![0u8; nb * Q4_0_QK];
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[Q4_0_D..Q4_0_D + 2]);
        let qs = &blk[2..Q4_0_BYTES];
        let f = &mut flat[b * Q4_0_QK..b * Q4_0_QK + Q4_0_QK];
        for j in 0..16 {
            f[j] = qs[j] & 0x0F;
            f[j + 16] = qs[j] >> 4;
        }
    }
    (flat, d_arr)
}

/// AVX2 kernel for `vec_dot_q4_0_32_batch`: codes pre-expanded once (see [`q4_0_expand_codes`]),
/// then one `maddubs(code_u8, q8_s8)` block dot per (row, block) — codes ≤15 × |q8| ≤127 can't
/// saturate the i16 pair sums. Bit-identical to the scalar oracle (integer dot exact; the
/// per-block f32 accumulation expression and order are unchanged). Mirrors
/// [`vec_dot_q5_0_32_dec_avx2`] with offset 8 instead of 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4_0_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_0_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_0_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr) = q4_0_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let code = load256(&flat, b * Q4_0_QK);
            let q8v = load256(&q8.qs, b * Q4_0_QK);
            let prod = _mm256_maddubs_epi16(code, q8v);
            let sum32 = _mm256_madd_epi16(prod, ones);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// AVX512-VNNI kernel for `vec_dot_q4_0_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair (see the AVX2 variant's bit-identity note; the two per-block f32 adds stay
/// SEPARATE and in scalar order). Mirrors [`vec_dot_q5_0_32_dec_vnni`] with offset 8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4_0_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_0_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_0_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr) = q4_0_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let code_z = load512(&flat, b0 * Q4_0_QK);
            let qx_z = load512(&q8.qs, b0 * Q4_0_QK);
            let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            sumf += d_arr[b0] * q8.d[b0] * (iprod0 as f32 - 8.0 * q8.bsum[b0] as f32);
            sumf += d_arr[b1] * q8.d[b1] * (iprod1 as f32 - 8.0 * q8.bsum[b1] as f32);
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let code = load256(&flat, b * Q4_0_QK);
            let q8v = load256(&q8.qs, b * Q4_0_QK);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
            let iprod = hadd_i32_ymm(sum32);
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_q4_0_32_batch` (also the non-x86 path).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q4_0_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q4_0_QK;
    let bpr = Q4_0_BYTES; // f16 d (2B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q4_0_D..b * bpr + Q4_0_D + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[2..Q4_0_BYTES];
            let q8b = &q8.qs[b * Q4_0_QK..b * Q4_0_QK + Q4_0_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let code0 = (qs[j] & 0x0F) as i32;
                let code1 = (qs[j] >> 4) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += d_arr[b] * q8.d[b] * (iprod as f32 - 8.0 * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Batched Q4_1 dot at native 32-block granularity. Q4_1 is the AFFINE sibling of Q4_0: same
/// 32-weight block and nibble layout, but `y = d_w·q4 + m_w` (`q4 ∈ 0..15`, NO −8 offset; a
/// separate per-block f16 `m` min is added). Per activation block (`a_i ≈ as·qa_i`, `Q8x32` carries
/// `as` and `bsum = Σqa_i`):
/// `Σy·x = Σ(d_w·q4_i + m_w)·a_i = as·( d_w·Σ(q4_i·qa_i) + m_w·Σqa_i ) = as·( d_w·iprod + m_w·bsum )`.
/// Block stride is 20 bytes (`[f16 d][f16 m][u8 qs[16]]`), not Q4_0's 18. Reuses the same `Q8x32`
/// activation as Q4_0 unchanged; `iprod` is the identical `maddubs/dpbusd` unsigned·signed dot.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q4_1_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q4_1_QK,
        0,
        "vec_dot_q4_1_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_q4_1_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_q4_1_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_q4_1_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q4_1 codes (4-bit, 0..15) into a flat `[nb*32]` u8 buffer ONCE per row
/// (mirrors [`q4_0_expand_codes`] with the affine layout: `d` AND `m` per block, block stride 20,
/// `qs` starting at byte 4). Returns `(flat, d_arr, m_arr)`; `flat[b*32 + j]` = code j of block b
/// (j 0..15 = lo nibbles, 16..31 = hi).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q4_1_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut flat = vec![0u8; nb * Q4_1_QK];
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[Q4_1_D..Q4_1_D + 2]);
        m_arr[b] = rdf16(&blk[Q4_1_MIN..Q4_1_MIN + 2]);
        let qs = &blk[4..Q4_1_BYTES];
        let f = &mut flat[b * Q4_1_QK..b * Q4_1_QK + Q4_1_QK];
        for j in 0..16 {
            f[j] = qs[j] & 0x0F;
            f[j + 16] = qs[j] >> 4;
        }
    }
    (flat, d_arr, m_arr)
}

/// AVX2 kernel for `vec_dot_q4_1_32_batch`: codes pre-expanded once, one `maddubs(code_u8, q8_s8)`
/// block dot per (row, block) — codes ≤15 × |q8| ≤127 can't saturate the i16 pair sums.
/// Bit-identical to the scalar oracle (integer dot exact; the affine per-block f32 accumulation
/// expression `as·(d·iprod + m·bsum)` and order are unchanged). Mirrors [`vec_dot_q4_0_32_batch_avx2`]
/// with `+m·bsum` in place of `−8·bsum`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4_1_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_1_QK;
    let bpr = Q4_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_1_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_1_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr, m_arr) = q4_1_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let code = load256(&flat, b * Q4_1_QK);
            let q8v = load256(&q8.qs, b * Q4_1_QK);
            let prod = _mm256_maddubs_epi16(code, q8v);
            let sum32 = _mm256_madd_epi16(prod, ones);
            let iprod = hadd_i32_ymm(sum32);
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// AVX512-VNNI kernel for `vec_dot_q4_1_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair (see the AVX2 variant's bit-identity note; the two per-block f32 adds stay
/// SEPARATE and in scalar order). Mirrors [`vec_dot_q4_0_32_batch_vnni`] with the affine form.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4_1_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q4_1_QK;
    let bpr = Q4_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q4_1_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q4_1_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr, m_arr) = q4_1_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let code_z = load512(&flat, b0 * Q4_1_QK);
            let qx_z = load512(&q8.qs, b0 * Q4_1_QK);
            let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            sumf += q8.d[b0] * (d_arr[b0] * iprod0 as f32 + m_arr[b0] * q8.bsum[b0] as f32);
            sumf += q8.d[b1] * (d_arr[b1] * iprod1 as f32 + m_arr[b1] * q8.bsum[b1] as f32);
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let code = load256(&flat, b * Q4_1_QK);
            let q8v = load256(&q8.qs, b * Q4_1_QK);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
            let iprod = hadd_i32_ymm(sum32);
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_q4_1_32_batch` (also the non-x86 path). Affine: `as·(d·iprod + m·bsum)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q4_1_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q4_1_QK;
    let bpr = Q4_1_BYTES; // f16 d (2B) + f16 m (2B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q4_1_D..b * bpr + Q4_1_D + 2]);
        m_arr[b] = rdf16(&row[b * bpr + Q4_1_MIN..b * bpr + Q4_1_MIN + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qs = &blk[4..Q4_1_BYTES];
            let q8b = &q8.qs[b * Q4_1_QK..b * Q4_1_QK + Q4_1_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let code0 = (qs[j] & 0x0F) as i32;
                let code1 = (qs[j] >> 4) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Batched Q5_1 dot at native 32-block granularity. Q5_1 is the AFFINE sibling of Q5_0: the same
/// 32-weight, 5-bit block (4 nibble bits from `qs` + 1 high bit from `qh`, `code ∈ 0..31`), but
/// `y = d_w·q5 + m_w` (like Q4_1's `+m`, NOT Q5_0's `−16` offset; a separate per-block f16 `m` min
/// is added). Per activation block (`a_i ≈ as·qa_i`, `Q8x32` carries `as` and `bsum = Σqa_i`):
/// `Σy·x = Σ(d_w·q5_i + m_w)·a_i = as·( d_w·Σ(q5_i·qa_i) + m_w·Σqa_i ) = as·( d_w·iprod + m_w·bsum )`.
/// Block stride is 24 bytes (`[f16 d][f16 m][u8 qh[4]][u8 qs[16]]`); the `qh` 5th-bit assembly is
/// identical to [`vec_dot_q5_0_32_batch`] (per `dequant_block`'s Q5_1 case). Reuses the same `Q8x32`
/// activation unchanged; `iprod` is the identical `maddubs/dpbusd` unsigned·signed dot.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn vec_dot_q5_1_32_batch<const CAP: bool>(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q5_1_QK,
        0,
        "vec_dot_q5_1_32_batch: in_f must be a multiple of 32"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAP>() {
            // SAFETY: features detected at runtime; pointer bounds checked by slice indexing.
            return unsafe { vec_dot_q5_1_32_batch_vnni(row, q8s, in_f, out) };
        }
        if crate::simd::avx2::<CAP>() {
            return unsafe { vec_dot_q5_1_32_batch_avx2(row, q8s, in_f, out) };
        }
    }
    vec_dot_q5_1_32_batch_scalar(row, q8s, in_f, out);
}

/// Expand one weight row's Q5_1 codes (5-bit, 0..31, the UNSIGNED values) into a flat `[nb*32]` u8
/// buffer ONCE per row — the affine analogue of [`q5_0_expand_codes`] (`d` AND `m` per block, block
/// stride 24, `qh` at byte 4, `qs` at byte 8). Returns `(flat, d_arr, m_arr)`; `flat[b*32 + j]` =
/// code j of block b (j 0..15 = lo nibbles + `xh0` high bit, 16..31 = hi nibbles + `xh1` high bit).
#[cfg(target_arch = "x86_64")] // only the x86 SIMD kernels call this — dead code on aarch64
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn q5_1_expand_codes(row: &[u8], nb: usize, bpr: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut flat = vec![0u8; nb * Q5_1_QK];
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        let blk = &row[b * bpr..b * bpr + bpr];
        d_arr[b] = rdf16(&blk[Q5_1_D..Q5_1_D + 2]);
        m_arr[b] = rdf16(&blk[Q5_1_MIN..Q5_1_MIN + 2]);
        let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
        let qs = &blk[8..Q5_1_BYTES];
        let f = &mut flat[b * Q5_1_QK..b * Q5_1_QK + Q5_1_QK];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            f[j] = (qs[j] as u32 & 0x0F | xh0) as u8;
            f[j + 16] = (qs[j] as u32 >> 4 | xh1) as u8;
        }
    }
    (flat, d_arr, m_arr)
}

/// AVX2 kernel for `vec_dot_q5_1_32_batch`: codes pre-expanded once, one `maddubs(code_u8, q8_s8)`
/// block dot per (row, block) — codes ≤31 × |q8| ≤127 can't saturate the i16 pair sums.
/// Bit-identical to the scalar oracle (integer dot exact; the affine per-block f32 accumulation
/// expression `as·(d·iprod + m·bsum)` and order are unchanged). Mirrors
/// [`vec_dot_q5_0_32_dec_avx2`] with `+m·bsum` in place of `−16·bsum`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5_1_32_batch_avx2(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q5_1_32_batch_avx2",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q5_1_QK),
        true,
        out,
    );
    let ones = _mm256_set1_epi16(1i16);
    let (flat, d_arr, m_arr) = q5_1_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let code = load256(&flat, b * Q5_1_QK);
            let q8v = load256(&q8.qs, b * Q5_1_QK);
            let prod = _mm256_maddubs_epi16(code, q8v);
            let sum32 = _mm256_madd_epi16(prod, ones);
            let iprod = hadd_i32_ymm(sum32);
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// AVX512-VNNI kernel for `vec_dot_q5_1_32_batch`: two blocks per zmm, `dpbusd` in place of the
/// maddubs+madd pair (see the AVX2 variant's bit-identity note; the two per-block f32 adds stay
/// SEPARATE and in scalar order). Mirrors [`vec_dot_q5_0_32_dec_vnni`] with the affine form.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q5_1_32_batch_vnni(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES;
    assert_q8x32_batch_bounds(
        "vec_dot_q5_1_32_batch_vnni",
        row,
        nb.saturating_mul(bpr),
        q8s,
        nb.saturating_mul(Q5_1_QK),
        true,
        out,
    );
    let pairs = nb / 2;
    let (flat, d_arr, m_arr) = q5_1_expand_codes(row, nb, bpr);
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for k in 0..pairs {
            let (b0, b1) = (2 * k, 2 * k + 1);
            let code_z = load512(&flat, b0 * Q5_1_QK);
            let qx_z = load512(&q8.qs, b0 * Q5_1_QK);
            let sum32_z = _mm512_dpbusd_epi32(_mm512_setzero_si512(), code_z, qx_z);
            let lo_ymm = _mm512_castsi512_si256(sum32_z);
            let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32_z);
            let iprod0 = hadd_i32_ymm(lo_ymm);
            let iprod1 = hadd_i32_ymm(hi_ymm);
            sumf += q8.d[b0] * (d_arr[b0] * iprod0 as f32 + m_arr[b0] * q8.bsum[b0] as f32);
            sumf += q8.d[b1] * (d_arr[b1] * iprod1 as f32 + m_arr[b1] * q8.bsum[b1] as f32);
        }
        if nb % 2 == 1 {
            let b = nb - 1;
            let code = load256(&flat, b * Q5_1_QK);
            let q8v = load256(&q8.qs, b * Q5_1_QK);
            let sum32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), code, q8v);
            let iprod = hadd_i32_ymm(sum32);
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}

/// Scalar oracle for `vec_dot_q5_1_32_batch` (also the non-x86 path). Affine `as·(d·iprod + m·bsum)`
/// with Q5_0's 5-bit (4 nibble + 1 high) code assembly.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q5_1_32_batch_scalar(
    row: &[u8],
    q8s: &[Q8x32],
    in_f: usize,
    out: &mut [f32],
) {
    let nb = in_f / Q5_1_QK;
    let bpr = Q5_1_BYTES; // f16 d (2B) + f16 m (2B) + u32 qh (4B) + 16 × packed-nibble qs
    let mut d_arr = vec![0f32; nb];
    let mut m_arr = vec![0f32; nb];
    for b in 0..nb {
        d_arr[b] = rdf16(&row[b * bpr + Q5_1_D..b * bpr + Q5_1_D + 2]);
        m_arr[b] = rdf16(&row[b * bpr + Q5_1_MIN..b * bpr + Q5_1_MIN + 2]);
    }
    for (r, q8) in q8s.iter().enumerate() {
        let mut sumf = 0f32;
        for b in 0..nb {
            let blk = &row[b * bpr..b * bpr + bpr];
            let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
            let qs = &blk[8..Q5_1_BYTES];
            let q8b = &q8.qs[b * Q5_1_QK..b * Q5_1_QK + Q5_1_QK];
            let mut iprod = 0i32;
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let code0 = ((qs[j] as u32 & 0x0F) | xh0) as i32;
                let code1 = ((qs[j] as u32 >> 4) | xh1) as i32;
                iprod += code0 * q8b[j] as i32 + code1 * q8b[j + 16] as i32;
            }
            sumf += q8.d[b] * (d_arr[b] * iprod as f32 + m_arr[b] * q8.bsum[b] as f32);
        }
        out[r] = sumf;
    }
}
