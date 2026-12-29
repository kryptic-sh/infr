//! Q4_K dot kernels: one-row and batch variants at every SIMD tier.

use super::*;

// What the kernels below load at once fits the pieces they cut it from, as far as the block
// layout decides their lengths (the load helpers only `debug_assert!` it).
const _: () = assert!(Q4K_BYTES - 16 >= 128);
const _: () = assert!(Q4K_QK >= 256);

/// `Σ weight·x` for one Q4_K row (144 bytes / 256 elems) against the Q8 activation. Weight value is
/// `d·sc_s·q4 − dmin·m_s` over 8 sub-blocks of 32; dispatches to the best SIMD path available at
/// runtime (avx512bw → avx2 → scalar). The `sm` term uses `q8.bsums` (precomputed in `quantize_q8`)
/// instead of re-summing q8 values per row.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q4k<const CAPPED: bool>(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % Q4K_QK,
        0,
        "vec_dot_q4k: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. The `assert!`s at the kernel's top bound the
            // one load whose length is known only at run time (`q8.bsums`); the rest load from
            // range-checked sub-slices. The load widths rest on the `const` assertions at the top
            // of this file.
            return unsafe { vec_dot_q4k_avx512bw(row, q8, in_f) };
        }
        if crate::simd::avxvnni::<CAPPED>() {
            // SAFETY: the check licenses AVX2 and AVX-VNNI. The kernel loads only from
            // range-checked sub-slices. The load widths rest on the `const` assertions at the top
            // of this file.
            return unsafe { vec_dot_q4k_avxvnni(row, q8, in_f) };
        }
        if crate::simd::avx2::<CAPPED>() {
            // SAFETY: the check licenses AVX2. The kernel loads only from range-checked sub-slices.
            // The load widths rest on the `const` assertions at the top of this file.
            return unsafe { vec_dot_q4k_avx2(row, q8, in_f) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q4k(row, q8, in_f) };
    }
    vec_dot_q4k_scalar(row, q8, in_f)
}

/// Scalar fallback for `vec_dot_q4k`; also used on non-x86 targets. Uses `q8.bsums` for `isum`.
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q4k_scalar(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    let nb = in_f / Q4K_QK;
    let mut sumf = 0f32;
    for b in 0..nb {
        let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
        let d = rdf16(&blk[Q4K_D..Q4K_D + 2]);
        let dmin = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
        let scales = &blk[4..16];
        let qs = &blk[16..Q4K_BYTES];
        let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
        let (mut sd, mut sm) = (0i32, 0i32);
        for s in 0..8usize {
            let (sc, m) = k4(s, scales);
            let (half, hi) = (s / 2, s % 2 == 1);
            let qbyte = &qs[half * 32..half * 32 + 32];
            let q8s = &q8b[s * 32..s * 32 + 32];
            let mut iprod = 0i32;
            for l in 0..32 {
                let q4 = if hi {
                    (qbyte[l] >> 4) as i32
                } else {
                    (qbyte[l] & 0xF) as i32
                };
                iprod += q4 * q8s[l] as i32;
            }
            // isum = Σ q8s — precomputed in Q8::bsums, avoids re-summing per weight row.
            let isum = q8.bsums[b * 8 + s];
            sd += sc as i32 * iprod;
            sm += m as i32 * isum;
        }
        sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
    }
    sumf
}

/// AVX2 kernel for `vec_dot_q4k`: one 32-element sub-block per iteration with 256-bit SIMD.
/// Nibbles are unpacked with `_mm256_maddubs_epi16` (unsigned×signed → i16 pair-sum) then widened
/// to i32 via `_mm256_madd_epi16`. `isum` comes from `q8.bsums`, not the inner loop.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_avx2(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q4K_QK;
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let ones = _mm256_set1_epi16(1i16);
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            let d = rdf16(&blk[Q4K_D..Q4K_D + 2]);
            let dmin = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
            let scales = &blk[4..16];
            let qs = &blk[16..Q4K_BYTES];
            let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            let (mut sd, mut sm) = (0i32, 0i32);
            for s in 0..8usize {
                let (sc, m) = k4(s, scales);
                let hi = s % 2 == 1;
                let half = s / 2;
                // 32-byte nibble chunk shared by sub-blocks `2*half` (lo) and `2*half+1` (hi).
                let nibbles = load256(qs, half * 32);
                // Unpack nibbles: low or high 4 bits of each byte → u8 values 0–15.
                let q4 = if hi {
                    _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo)
                } else {
                    _mm256_and_si256(nibbles, mask_lo)
                };
                // Load 32 signed Q8 bytes for this sub-block.
                let q8v = load256(q8b, s * 32);
                // maddubs: a=u8 (q4, 0–15), b=i8 (q8) → 16×i16 pair-sums. No i16 overflow:
                // max pair = 15·127 + 15·127 = 3810 < 32767.
                let prod = _mm256_maddubs_epi16(q4, q8v);
                // madd with 1: widen 16×i16 → 8×i32 (pairs summed).
                let sum32 = _mm256_madd_epi16(prod, ones);
                let iprod = hadd_i32_ymm(sum32);
                let isum = q8.bsums[b * 8 + s];
                sd += sc as i32 * iprod;
                sm += m as i32 * isum;
            }
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `vec_dot_q4k`: fuses the AVX2 `maddubs`+`madd` pair into
/// `_mm256_dpbusd_avx_epi32` (unsigned 4-bit codes `0..=15` × signed `i8` activations).
///
/// # Safety
/// The CPU must have AVX2 and AVX-VNNI. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row or the activation's codes), and the other fields are
/// indexed with checks. The load widths rest on the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_avxvnni(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q4K_QK;
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let zero = _mm256_setzero_si256();
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            let d = rdf16(&blk[Q4K_D..Q4K_D + 2]);
            let dmin = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
            let scales = &blk[4..16];
            let qs = &blk[16..Q4K_BYTES];
            let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            let (mut sd, mut sm) = (0i32, 0i32);
            for s in 0..8usize {
                let (sc, m) = k4(s, scales);
                let hi = s % 2 == 1;
                let half = s / 2;
                let nibbles = load256(qs, half * 32);
                let q4 = if hi {
                    _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo)
                } else {
                    _mm256_and_si256(nibbles, mask_lo)
                };
                let q8v = load256(q8b, s * 32);
                let sum32 = _mm256_dpbusd_avx_epi32(zero, q4, q8v);
                let iprod = hadd_i32_ymm(sum32);
                let isum = q8.bsums[b * 8 + s];
                sd += sc as i32 * iprod;
                sm += m as i32 * isum;
            }
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

/// All eight 6-bit `(scale, min)` pairs of a Q4_K/Q5_K super-block's 12 scale bytes at once, as
/// little-endian byte lanes: byte `s` of the first word is `k4(s, scales).0`, of the second
/// `k4(s, scales).1`. llama.cpp's `utmp`/`kmask` unpacking, word-wide instead of a field per
/// call.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn k4_all(scales: &[u8]) -> (u64, u64) {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let w = |i: usize| {
        u32::from_le_bytes(
            scales[4 * i..4 * i + 4]
                .try_into()
                .expect("the slice has the array's length"),
        )
    };
    let (u0, u1, u2) = (w(0), w(1), w(2));
    let sc_lo = u0 & KMASK1;
    let sc_hi = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    let m_lo = u1 & KMASK1;
    let m_hi = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    (
        sc_lo as u64 | (sc_hi as u64) << 32,
        m_lo as u64 | (m_hi as u64) << 32,
    )
}

/// AVX-512BW kernel for `vec_dot_q4k`: two sub-blocks per step, with the scales folded into the
/// widening multiply, so a super-block costs two horizontal sums (the scaled dots and the
/// activation-sum term) and none per sub-block.
///
/// Per step the 32-byte nibble chunk serving sub-blocks `2k` (low nibbles) and `2k + 1` (high)
/// becomes one zmm against the 64 contiguous Q8 bytes; `maddubs` gives i16 pair sums (at most
/// `2·15·127`), and `madd` against the sub-blocks' scales broadcast per half (at most 63) widens
/// them to i32 already scaled. So the accumulator holds `Σ sc·iprod` lane-split, and one
/// `reduce_add` per super-block gives `sd` — integers, exact in any order, so the f32 expression
/// and with it the result are the scalar kernel's bit for bit. Decode streams every weight row
/// through this once per token, which is why it takes no horizontal sum per sub-block.
///
/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: the `assert!`s at the top bound
/// `q8.bsums`, the one load whose length is known only at run time; the other loads are inside
/// range-checked sub-slices, their widths resting on the `const` assertions at the top of this
/// file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_avx512bw(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    use std::arch::x86_64::*;
    let nb = in_f / Q4K_QK;
    assert!(
        row.len() >= nb * Q4K_BYTES,
        "vec_dot_q4k: row shorter than {nb} blocks"
    );
    // `vec_dot_q4k`'s `unsafe` call relies on these: `q8.bsums` is loaded from the whole array.
    assert!(q8.qs.len() >= nb * Q4K_QK && q8.bsums.len() >= nb * 8 && q8.d.len() >= nb);
    let mut sumf = 0f32;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    // i16 lanes 0..16 pick scale 2k, lanes 16..32 scale 2k + 1: the zmm halves' sub-blocks.
    let pick: [__m512i; 4] = std::array::from_fn(|k| {
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi16(2 * k as i16)),
            _mm256_set1_epi16(2 * k as i16 + 1),
        )
    });
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives, and it has the
    // CPU features of the functions it calls.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            let d = rdf16(&blk[Q4K_D..Q4K_D + 2]);
            let dmin = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
            let scales = &blk[4..16];
            let qs = &blk[16..Q4K_BYTES];
            let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            let (sc8, m8) = k4_all(scales);
            let sc_v = _mm512_castsi128_si512(_mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc8 as i64)));
            let sm = hadd_i32_ymm(_mm256_mullo_epi32(
                _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(m8 as i64)),
                load256(&q8.bsums, b * 8),
            ));
            let mut acc = _mm512_setzero_si512();
            for (k, pick_k) in pick.iter().enumerate() {
                let nibbles = load256(qs, k * 32);
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                let q4_zmm = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo_nib), hi_nib);
                let prod = _mm512_maddubs_epi16(q4_zmm, load512(q8b, k * 64));
                let scale = _mm512_permutexvar_epi16(*pick_k, sc_v);
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(prod, scale));
            }
            let sd = _mm512_reduce_add_epi32(acc);
            sumf += q8.d[b] * (d * sd as f32 - dmin * sm as f32);
        }
    }
    sumf
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn vec_dot_q4k_batch_scalar(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    let m = q8s.len();
    let nb = in_f / Q4K_QK;

    // Decode weight row once: per-block d/dmin/sc/m, expanded nibbles (0–15).
    let mut d_arr = vec![0f32; nb];
    let mut dmin_arr = vec![0f32; nb];
    let mut sc_arr = vec![0u32; nb * 8];
    let mut m_arr = vec![0u32; nb * 8];
    let mut q4_flat = vec![0u8; nb * Q4K_QK]; // one byte per element, value 0–15

    for b in 0..nb {
        let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
        d_arr[b] = rdf16(&blk[Q4K_D..Q4K_D + 2]);
        dmin_arr[b] = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
        let scales = &blk[4..16];
        let qs = &blk[16..Q4K_BYTES];
        for s in 0..8usize {
            let (sc, mv) = k4(s, scales);
            sc_arr[b * 8 + s] = sc;
            m_arr[b * 8 + s] = mv;
            let hi = s % 2 == 1;
            let half = s / 2;
            let qbyte = &qs[half * 32..half * 32 + 32];
            let flat = &mut q4_flat[b * Q4K_QK + s * 32..b * Q4K_QK + s * 32 + 32];
            for l in 0..32 {
                flat[l] = if hi { qbyte[l] >> 4 } else { qbyte[l] & 0xF };
            }
        }
    }

    // Per-token dot using pre-expanded data (identical order to scalar single-token).
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let (mut sd, mut sm) = (0i32, 0i32);
            for s in 0..8usize {
                let mut iprod = 0i32;
                let fb = &q4_flat[b * Q4K_QK + s * 32..b * Q4K_QK + s * 32 + 32];
                let q8b = &q8.qs[b * Q4K_QK + s * 32..b * Q4K_QK + s * 32 + 32];
                for l in 0..32 {
                    iprod += fb[l] as i32 * q8b[l] as i32;
                }
                sd += sc_arr[b * 8 + s] as i32 * iprod;
                sm += m_arr[b * 8 + s] as i32 * q8.bsums[b * 8 + s];
            }
            sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
        }
        out[r] = sumf;
    }
}

/// Decode one Q4_K weight row into `dec`, sized for `nb` super-blocks: per-block `d`/`dmin`, the
/// eight `sc`/`m` sub-block scales, and nibble-expanded `q4_flat` in the pair-interleaved layout
/// `flat[b*256 + k*64 .. +64] = [lo_nib(sub-block 2k) (32 B), hi_nib(sub-block 2k+1) (32 B)]`,
/// directly loadable as a ymm/zmm per pair `k`. This is the exact decode the AVX2/AVX512BW/VNNI
/// Q4_K batch kernels shared verbatim — factored out so the nibble-unpack lives in one place.
/// Bit-identical by construction: only integer/f16 decode, no float reduction.
///
/// # Safety
/// The CPU must have AVX2. No length is the caller's duty: every load is inside a range-checked
/// sub-slice (of the weight row, the activation's codes or a buffer built here) or a fixed array,
/// and the other fields are indexed with checks. The load widths rest on the `const` assertions at
/// the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn q4k_decode_row(row: &[u8], nb: usize, dec: &mut rows::Q4kDec) {
    use std::arch::x86_64::*;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    dec.d.resize(nb, 0.0);
    dec.dmin.resize(nb, 0.0);
    dec.sc.resize(nb, [0; 8]);
    dec.m.resize(nb, [0; 8]);
    dec.q4.resize(nb * Q4K_QK, 0);
    let rows::Q4kDec {
        d: d_arr,
        dmin: dmin_arr,
        sc: sc_arr,
        m: m_arr,
        q4: q4_flat,
    } = dec;
    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte piece `flat`, at `k * 64` or `k * 64 + 32` with `k < 4`. The CPU
    // features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk = &row[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            d_arr[b] = rdf16(&blk[Q4K_D..Q4K_D + 2]);
            dmin_arr[b] = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
            let scales = &blk[4..16];
            let qs = &blk[16..Q4K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales);
                sc_arr[b][s] = sc;
                m_arr[b][s] = mv;
            }
            // Unpack 4 nibble pairs with SIMD, store lo then hi in contiguous slots.
            let flat = &mut q4_flat[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            for k in 0..4usize {
                let nibbles = load256(qs, k * 32);
                // sub-block 2k
                let lo_nib = _mm256_and_si256(nibbles, mask_lo);
                // sub-block 2k+1
                let hi_nib = _mm256_and_si256(_mm256_srli_epi16(nibbles, 4), mask_lo);
                _mm256_storeu_si256(flat[k * 64..].as_mut_ptr() as *mut __m256i, lo_nib);
                _mm256_storeu_si256(flat[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi_nib);
            }
        }
    }
}

/// The AVX2 per-token dots of [`vec_dot_q4k_batch`] over a row [`q4k_decode_row`] decoded.
///
/// # Safety
/// The CPU must have `avx2`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_dec_avx2(dec: &rows::Q4kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    let ones = _mm256_set1_epi16(1i16);
    let (d_arr, dmin_arr, sc_arr, m_arr, q4_flat) = (&dec.d, &dec.dmin, &dec.sc, &dec.m, &dec.q4);

    // Per-token dots: load pre-expanded q4 ymm + q8 ymm, maddubs → madd → hadd.
    // Accumulation order identical to single-token AVX2 kernel → bit-identical result.
    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q4_flat[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                for s in 0..8usize {
                    let q4 = load256(flat, s * 32);
                    let q8v = load256(q8b, s * 32);
                    let prod = _mm256_maddubs_epi16(q4, q8v);
                    let sum32 = _mm256_madd_epi16(prod, ones);
                    let iprod = hadd_i32_ymm(sum32);
                    let isum = q8.bsums[b * 8 + s];
                    sd += sc_arr[b][s] as i32 * iprod;
                    sm += m_arr[b][s] as i32 * isum;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// The 256-bit AVX-VNNI per-token dots of [`vec_dot_q4k_batch`] over a row [`q4k_decode_row`]
/// decoded.
///
/// # Safety
/// The CPU must have `avx2,avxvnni`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_dec_avxvnni(dec: &rows::Q4kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    let zero = _mm256_setzero_si256();
    let (d_arr, dmin_arr, sc_arr, m_arr, q4_flat) = (&dec.d, &dec.dmin, &dec.sc, &dec.m, &dec.q4);

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q4_flat[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                for s in 0..8usize {
                    let q4 = load256(flat, s * 32);
                    let q8v = load256(q8b, s * 32);
                    let sum32 = _mm256_dpbusd_avx_epi32(zero, q4, q8v);
                    let iprod = hadd_i32_ymm(sum32);
                    let isum = q8.bsums[b * 8 + s];
                    sd += sc_arr[b][s] as i32 * iprod;
                    sm += m_arr[b][s] as i32 * isum;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// The AVX-512BW per-token dots of [`vec_dot_q4k_batch`] over a row [`q4k_decode_row`] decoded.
///
/// # Safety
/// The CPU must have `avx512bw`, and `dec` must be a whole decoded row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_dec_avx512bw(dec: &rows::Q4kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    let ones512 = _mm512_set1_epi16(1i16);
    let (d_arr, dmin_arr, sc_arr, m_arr, q4_flat) = (&dec.d, &dec.dmin, &dec.sc, &dec.m, &dec.q4);

    // Per-token: one zmm load per pair (64 pre-expanded bytes) + one zmm q8 load.
    // maddubs512 → madd512 → split ymm → hadd×2. Identical to single-token avx512bw kernel.
    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q4_flat[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                for k in 0..4usize {
                    let (sc_e, m_e) = (sc_arr[b][2 * k], m_arr[b][2 * k]);
                    let (sc_o, m_o) = (sc_arr[b][2 * k + 1], m_arr[b][2 * k + 1]);
                    // flat[k*64..k*64+64]: lower 256 = sub-block 2k, upper 256 = sub-block 2k+1
                    let q4_zmm = load512(flat, k * 64);
                    let q8_zmm = load512(q8b, k * 64);
                    let prod = _mm512_maddubs_epi16(q4_zmm, q8_zmm);
                    let sum32 = _mm512_madd_epi16(prod, ones512);
                    let lo_ymm = _mm512_castsi512_si256(sum32);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                    let iprod_e = hadd_i32_ymm(lo_ymm);
                    let iprod_o = hadd_i32_ymm(hi_ymm);
                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];
                    sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                    sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// The AVX-512 VNNI per-token dots of [`vec_dot_q4k_batch`] over a row [`q4k_decode_row`] decoded.
///
/// # Safety
/// The CPU must have `avx512bw,avx512vnni`, and `dec` must be a whole decoded row.
///
/// `_mm512_dpbusd_epi32` fuses the AVX-512BW form's maddubs+madd pair into ONE u8×s8→i32
/// dot-accumulate. Bit-identical — the i32 lanes hold the same per-4-byte-group sums the madd
/// chain produced (q4 nibbles ≤15 × |q8| ≤127 never saturated maddubs' i16 either), and the
/// hadd/scale order is unchanged.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_dec_vnni(dec: &rows::Q4kDec, q8s: &[Q8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = dec.nb();
    let (d_arr, dmin_arr, sc_arr, m_arr, q4_flat) = (&dec.d, &dec.dmin, &dec.sc, &dec.m, &dec.q4);

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = 0f32;
            for b in 0..nb {
                let (mut sd, mut sm) = (0i32, 0i32);
                let flat = &q4_flat[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                for k in 0..4usize {
                    let (sc_e, m_e) = (sc_arr[b][2 * k], m_arr[b][2 * k]);
                    let (sc_o, m_o) = (sc_arr[b][2 * k + 1], m_arr[b][2 * k + 1]);
                    let q4_zmm = load512(flat, k * 64);
                    let q8_zmm = load512(q8b, k * 64);
                    let sum32 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q4_zmm, q8_zmm);
                    let lo_ymm = _mm512_castsi512_si256(sum32);
                    let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                    let iprod_e = hadd_i32_ymm(lo_ymm);
                    let iprod_o = hadd_i32_ymm(hi_ymm);
                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];
                    sd += sc_e as i32 * iprod_e + sc_o as i32 * iprod_o;
                    sm += m_e as i32 * isum_e + m_o as i32 * isum_o;
                }
                sumf += q8.d[b] * (d_arr[b] * sd as f32 - dmin_arr[b] * sm as f32);
            }
            out[r] = sumf;
        }
    }
}

/// Batch Q4_K dot: `out[r] = vec_dot_q4k(row, &q8s[r], in_f)` for all r, bit-identical to
/// the single-token kernel. The weight row is decoded ONCE; per-token work is the integer dot only.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q4k_batch<const CAPPED: bool>(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % Q4K_QK,
        0,
        "vec_dot_q4k_batch: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    if let Some(k) = rows::Q4kRows::<CAPPED>::new(in_f) {
        return k.batch(row, q8s, out);
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q4k_batch(row, q8s, in_f, out) };
    }
    vec_dot_q4k_batch_scalar(row, q8s, in_f, out);
}

/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: every load is inside a
/// range-checked sub-slice (of the weight row, the activation's codes or a buffer built here) or a
/// fixed array, and the other fields are indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_batch2_avx512bw(
    row_a: &[u8],
    row_b: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q4K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let ones512 = _mm512_set1_epi16(1i16);

    // Pre-expand both weight rows.
    let mut d_a = vec![0f32; nb];
    let mut dmin_a = vec![0f32; nb];
    let mut sc_a = vec![[0u32; 8]; nb];
    let mut m_a = vec![[0u32; 8]; nb];
    let mut flat_a = vec![0u8; nb * Q4K_QK];

    let mut d_b = vec![0f32; nb];
    let mut dmin_b = vec![0f32; nb];
    let mut sc_b = vec![[0u32; 8]; nb];
    let mut m_b = vec![[0u32; 8]; nb];
    let mut flat_b = vec![0u8; nb * Q4K_QK];

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte pieces `fa` and `fb`, at `k * 64` or `k * 64 + 32` with `k < 4`. The
    // CPU features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            // Row A
            let blk_a = &row_a[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            d_a[b] = rdf16(&blk_a[Q4K_D..Q4K_D + 2]);
            dmin_a[b] = rdf16(&blk_a[Q4K_MIN..Q4K_MIN + 2]);
            let scales_a = &blk_a[4..16];
            let qs_a = &blk_a[16..Q4K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales_a);
                sc_a[b][s] = sc;
                m_a[b][s] = mv;
            }
            let fa = &mut flat_a[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            for k in 0..4usize {
                let nibs = load256(qs_a, k * 32);
                let lo = _mm256_and_si256(nibs, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                _mm256_storeu_si256(fa[k * 64..].as_mut_ptr() as *mut __m256i, lo);
                _mm256_storeu_si256(fa[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
            }

            // Row B
            let blk_b = &row_b[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            d_b[b] = rdf16(&blk_b[Q4K_D..Q4K_D + 2]);
            dmin_b[b] = rdf16(&blk_b[Q4K_MIN..Q4K_MIN + 2]);
            let scales_b = &blk_b[4..16];
            let qs_b = &blk_b[16..Q4K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales_b);
                sc_b[b][s] = sc;
                m_b[b][s] = mv;
            }
            let fb = &mut flat_b[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            for k in 0..4usize {
                let nibs = load256(qs_b, k * 32);
                let lo = _mm256_and_si256(nibs, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                _mm256_storeu_si256(fb[k * 64..].as_mut_ptr() as *mut __m256i, lo);
                _mm256_storeu_si256(fb[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
            }
        }

        // Per-token: load q8 ONCE per block per pair k; compute both row A and row B dots.
    }

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf_a = 0f32;
            let mut sumf_b = 0f32;
            for b in 0..nb {
                let (mut sd_a, mut sm_a) = (0i32, 0i32);
                let (mut sd_b, mut sm_b) = (0i32, 0i32);
                let fa = &flat_a[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let fb = &flat_b[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];

                for k in 0..4usize {
                    let (sca_e, ma_e) = (sc_a[b][2 * k], m_a[b][2 * k]);
                    let (sca_o, ma_o) = (sc_a[b][2 * k + 1], m_a[b][2 * k + 1]);
                    let (scb_e, mb_e) = (sc_b[b][2 * k], m_b[b][2 * k]);
                    let (scb_o, mb_o) = (sc_b[b][2 * k + 1], m_b[b][2 * k + 1]);

                    // Load q8 ONCE for this pair (shared by both row A and row B).
                    let q8_zmm = load512(q8b, k * 64);

                    // Row A dot
                    let qa_zmm = load512(fa, k * 64);
                    let prod_a = _mm512_maddubs_epi16(qa_zmm, q8_zmm);
                    let sum32_a = _mm512_madd_epi16(prod_a, ones512);
                    let lo_a = _mm512_castsi512_si256(sum32_a);
                    let hi_a = _mm512_extracti64x4_epi64::<1>(sum32_a);

                    // Row B dot (q8_zmm reused, no reload)
                    let qb_zmm = load512(fb, k * 64);
                    let prod_b = _mm512_maddubs_epi16(qb_zmm, q8_zmm);
                    let sum32_b = _mm512_madd_epi16(prod_b, ones512);
                    let lo_b = _mm512_castsi512_si256(sum32_b);
                    let hi_b = _mm512_extracti64x4_epi64::<1>(sum32_b);

                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];

                    sd_a += sca_e as i32 * hadd_i32_ymm(lo_a) + sca_o as i32 * hadd_i32_ymm(hi_a);
                    sm_a += ma_e as i32 * isum_e + ma_o as i32 * isum_o;

                    sd_b += scb_e as i32 * hadd_i32_ymm(lo_b) + scb_o as i32 * hadd_i32_ymm(hi_b);
                    sm_b += mb_e as i32 * isum_e + mb_o as i32 * isum_o;
                }
                sumf_a += q8.d[b] * (d_a[b] * sd_a as f32 - dmin_a[b] * sm_a as f32);
                sumf_b += q8.d[b] * (d_b[b] * sd_b as f32 - dmin_b[b] * sm_b as f32);
            }
            out_a[r] = sumf_a;
            out_b[r] = sumf_b;
        }
    }
}

/// AVX512-VNNI variant of [`vec_dot_q4k_batch2_avx512bw`] (2-row tile, q8 loaded once per pair,
/// dpbusd replacing maddubs+madd — see [`vec_dot_q4k_dec_vnni`]'s bit-identity note).
///
/// # Safety
/// The CPU must have AVX-512BW and AVX-512 VNNI. No length is the caller's duty: every load is
/// inside a range-checked sub-slice (of the weight row, the activation's codes or a buffer built
/// here) or a fixed array, and the other fields are indexed with checks. The load widths rest on
/// the `const` assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_batch2_vnni(
    row_a: &[u8],
    row_b: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q4K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);

    let mut d_a = vec![0f32; nb];
    let mut dmin_a = vec![0f32; nb];
    let mut sc_a = vec![[0u32; 8]; nb];
    let mut m_a = vec![[0u32; 8]; nb];
    let mut flat_a = vec![0u8; nb * Q4K_QK];

    let mut d_b = vec![0f32; nb];
    let mut dmin_b = vec![0f32; nb];
    let mut sc_b = vec![[0u32; 8]; nb];
    let mut m_b = vec![[0u32; 8]; nb];
    let mut flat_b = vec![0u8; nb * Q4K_QK];

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte pieces `fa` and `fb`, at `k * 64` or `k * 64 + 32` with `k < 4`. The
    // CPU features the calls need are among this fn's.
    unsafe {
        for b in 0..nb {
            let blk_a = &row_a[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            d_a[b] = rdf16(&blk_a[Q4K_D..Q4K_D + 2]);
            dmin_a[b] = rdf16(&blk_a[Q4K_MIN..Q4K_MIN + 2]);
            let scales_a = &blk_a[4..16];
            let qs_a = &blk_a[16..Q4K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales_a);
                sc_a[b][s] = sc;
                m_a[b][s] = mv;
            }
            let fa = &mut flat_a[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            for k in 0..4usize {
                let nibs = load256(qs_a, k * 32);
                let lo = _mm256_and_si256(nibs, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                _mm256_storeu_si256(fa[k * 64..].as_mut_ptr() as *mut __m256i, lo);
                _mm256_storeu_si256(fa[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
            }

            let blk_b = &row_b[b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
            d_b[b] = rdf16(&blk_b[Q4K_D..Q4K_D + 2]);
            dmin_b[b] = rdf16(&blk_b[Q4K_MIN..Q4K_MIN + 2]);
            let scales_b = &blk_b[4..16];
            let qs_b = &blk_b[16..Q4K_BYTES];
            for s in 0..8usize {
                let (sc, mv) = k4(s, scales_b);
                sc_b[b][s] = sc;
                m_b[b][s] = mv;
            }
            let fb = &mut flat_b[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
            for k in 0..4usize {
                let nibs = load256(qs_b, k * 32);
                let lo = _mm256_and_si256(nibs, mask_lo);
                let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                _mm256_storeu_si256(fb[k * 64..].as_mut_ptr() as *mut __m256i, lo);
                _mm256_storeu_si256(fb[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
            }
        }
    }

    // SAFETY: Each load is inside a range-checked 256-byte piece of the decoded codes or of the
    // activation; the widths rest on the assertion on `Q4K_QK` above. The CPU features the calls
    // need are among this fn's.
    unsafe {
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf_a = 0f32;
            let mut sumf_b = 0f32;
            for b in 0..nb {
                let (mut sd_a, mut sm_a) = (0i32, 0i32);
                let (mut sd_b, mut sm_b) = (0i32, 0i32);
                let fa = &flat_a[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let fb = &flat_b[b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];

                for k in 0..4usize {
                    let (sca_e, ma_e) = (sc_a[b][2 * k], m_a[b][2 * k]);
                    let (sca_o, ma_o) = (sc_a[b][2 * k + 1], m_a[b][2 * k + 1]);
                    let (scb_e, mb_e) = (sc_b[b][2 * k], m_b[b][2 * k]);
                    let (scb_o, mb_o) = (sc_b[b][2 * k + 1], m_b[b][2 * k + 1]);

                    let q8_zmm = load512(q8b, k * 64);

                    let qa_zmm = load512(fa, k * 64);
                    let sum32_a = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qa_zmm, q8_zmm);
                    let lo_a = _mm512_castsi512_si256(sum32_a);
                    let hi_a = _mm512_extracti64x4_epi64::<1>(sum32_a);

                    let qb_zmm = load512(fb, k * 64);
                    let sum32_b = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qb_zmm, q8_zmm);
                    let lo_b = _mm512_castsi512_si256(sum32_b);
                    let hi_b = _mm512_extracti64x4_epi64::<1>(sum32_b);

                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];

                    sd_a += sca_e as i32 * hadd_i32_ymm(lo_a) + sca_o as i32 * hadd_i32_ymm(hi_a);
                    sm_a += ma_e as i32 * isum_e + ma_o as i32 * isum_o;

                    sd_b += scb_e as i32 * hadd_i32_ymm(lo_b) + scb_o as i32 * hadd_i32_ymm(hi_b);
                    sm_b += mb_e as i32 * isum_e + mb_o as i32 * isum_o;
                }
                sumf_a += q8.d[b] * (d_a[b] * sd_a as f32 - dmin_a[b] * sm_a as f32);
                sumf_b += q8.d[b] * (d_b[b] * sd_b as f32 - dmin_b[b] * sm_b as f32);
            }
            out_a[r] = sumf_a;
            out_b[r] = sumf_b;
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q4k_batch2<const CAPPED: bool>(
    row_a: &[u8],
    row_b: &[u8],
    q8s: &[Q8],
    in_f: usize,
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    debug_assert_eq!(
        in_f % Q4K_QK,
        0,
        "vec_dot_q4k_batch2: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::vnni::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW and VNNI. The kernel loads only from
            // range-checked sub-slices of the two rows, its own decoded buffers and the
            // activations' codes, and indexes the outputs with checks. The load widths rest on the
            // `const` assertions at the top of this file.
            return unsafe { vec_dot_q4k_batch2_vnni(row_a, row_b, q8s, in_f, out_a, out_b) };
        }
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW; lengths as on the VNNI arm.
            return unsafe { vec_dot_q4k_batch2_avx512bw(row_a, row_b, q8s, in_f, out_a, out_b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q4k_batch2(row_a, row_b, q8s, in_f, out_a, out_b) };
    }
    // Scalar fallback: call single-row batch twice (still unpack once per row).
    vec_dot_q4k_batch::<CAPPED>(row_a, q8s, in_f, out_a);
    vec_dot_q4k_batch::<CAPPED>(row_b, q8s, in_f, out_b);
}

/// # Safety
/// The CPU must have AVX-512BW. No length is the caller's duty: rows are cut with checked slicing,
/// the decoded buffers are allocated here at `Q4K_QK` bytes a block and loaded at offsets inside
/// their block, and the rest is sliced or indexed with checks. The load widths rest on the `const`
/// assertions at the top of this file.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) unsafe fn vec_dot_q4k_batch8_avx512bw(
    rows: [&[u8]; 8],
    q8s: &[Q8],
    in_f: usize,
    outs: [&mut [f32]; 8],
) {
    use std::arch::x86_64::*;
    let m = q8s.len();
    let nb = in_f / Q4K_QK;
    let mask_lo = _mm256_set1_epi8(0x0F_u8 as i8);
    let ones512 = _mm512_set1_epi16(1i16);

    // Pre-expand all 8 weight rows once. Layout identical to the single-row AVX-512BW
    // batch kernel: flat[i][b*256 + k*64 .. +64] = [lo_nib 32B, hi_nib 32B] for pair k.
    let mut flats: [Vec<u8>; 8] = std::array::from_fn(|_| vec![0u8; nb * Q4K_QK]);
    let mut d_arr: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0f32; nb]);
    let mut dmin_arr: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0f32; nb]);
    let mut sc_arr: [Vec<[u32; 8]>; 8] = std::array::from_fn(|_| vec![[0u32; 8]; nb]);
    let mut m_arr: [Vec<[u32; 8]>; 8] = std::array::from_fn(|_| vec![[0u32; 8]; nb]);

    // SAFETY: Every load is in bounds for the reasons this fn's # Safety gives. Each store writes
    // 32 bytes of the 256-byte piece `f`, at `k * 64` or `k * 64 + 32` with `k < 4`. The CPU
    // features the calls need are among this fn's.
    unsafe {
        for i in 0..8 {
            for b in 0..nb {
                let blk = &rows[i][b * Q4K_BYTES..b * Q4K_BYTES + Q4K_BYTES];
                d_arr[i][b] = rdf16(&blk[Q4K_D..Q4K_D + 2]);
                dmin_arr[i][b] = rdf16(&blk[Q4K_MIN..Q4K_MIN + 2]);
                let scales = &blk[4..16];
                let qs = &blk[16..Q4K_BYTES];
                for s in 0..8usize {
                    let (sc, mv) = k4(s, scales);
                    sc_arr[i][b][s] = sc;
                    m_arr[i][b][s] = mv;
                }
                let f = &mut flats[i][b * Q4K_QK..b * Q4K_QK + Q4K_QK];
                for k in 0..4usize {
                    let nibs = load256(qs, k * 32);
                    let lo = _mm256_and_si256(nibs, mask_lo);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(nibs, 4), mask_lo);
                    _mm256_storeu_si256(f[k * 64..].as_mut_ptr() as *mut __m256i, lo);
                    _mm256_storeu_si256(f[k * 64 + 32..].as_mut_ptr() as *mut __m256i, hi);
                }
            }
        }
    }

    // Destructure outs so we can write to 8 independent &mut [f32] without aliasing.
    let [o0, o1, o2, o3, o4, o5, o6, o7] = outs;

    // SAFETY: Each load is inside a range-checked piece of the activation's codes or of `flats`,
    // allocated here at `Q4K_QK` bytes a block; the widths rest on the assertion on `Q4K_QK` above.
    // The CPU features the calls need are among this fn's.
    unsafe {
        // Per-token dot: for each token r, load the Q8 activation zmm ONCE per (b, k) pair
        // and reuse it across all 8 weight rows — 8× the FMAs per activation load.
        for r in 0..m {
            let q8 = &q8s[r];
            let mut sumf = [0f32; 8];

            for b in 0..nb {
                // ── Deferred-hadd accumulation ──────────────────────────────────────────
                // Instead of hadd_i32_ymm inside the k loop (8 rows × 2 hadd × 4 k = 64
                // hadd calls/block, all on port 5), we accumulate scaled ymm vectors and
                // hadd once per row after all k-pairs are done (16 hadd calls/block).
                //
                // Bit-identical: hadd(Σ_k scale[k]·v[k]) = Σ_k scale[k]·hadd(v[k])
                // because hadd is a linear sum and integer mullo is exact (no overflow for
                // our value ranges: sc≤63, per-element sum≤4×15×127 ≈ 7620 → product ≤ ~480k
                // → fits i32; 8-element accumulation ≤ ~3.8M → fits i32).
                //
                // acc_lo[i] = Σ_k ( sc_e[k] × lo_ymm[k] )   — 8 × i32 lanes
                // acc_hi[i] = Σ_k ( sc_o[k] × hi_ymm[k] )   — 8 × i32 lanes
                // sd_i     = hadd(acc_lo[i]) + hadd(acc_hi[i])
                let mut acc_lo = [_mm256_setzero_si256(); 8];
                let mut acc_hi = [_mm256_setzero_si256(); 8];
                let mut sm = [0i32; 8];
                let q8b = &q8.qs[b * Q4K_QK..b * Q4K_QK + Q4K_QK];

                for k in 0..4usize {
                    // ── ONE activation load for pair k, shared by all 8 weight rows ──
                    let q8_zmm = load512(q8b, k * 64);
                    let isum_e = q8.bsums[b * 8 + 2 * k];
                    let isum_o = q8.bsums[b * 8 + 2 * k + 1];

                    // ── 8 weight row dots against the shared q8_zmm ──
                    for i in 0..8usize {
                        let (sc_e, ma_e) = (sc_arr[i][b][2 * k], m_arr[i][b][2 * k]);
                        let (sc_o, ma_o) = (sc_arr[i][b][2 * k + 1], m_arr[i][b][2 * k + 1]);
                        let qi_zmm = load512(&flats[i], b * Q4K_QK + k * 64);
                        let prod = _mm512_maddubs_epi16(qi_zmm, q8_zmm);
                        let sum32 = _mm512_madd_epi16(prod, ones512);
                        let lo_ymm = _mm512_castsi512_si256(sum32);
                        let hi_ymm = _mm512_extracti64x4_epi64::<1>(sum32);
                        // Scale each 8×i32 sub-block by its per-sub-block scale and
                        // accumulate into ymm registers — no hadd in the hot path.
                        acc_lo[i] = _mm256_add_epi32(
                            acc_lo[i],
                            _mm256_mullo_epi32(lo_ymm, _mm256_set1_epi32(sc_e as i32)),
                        );
                        acc_hi[i] = _mm256_add_epi32(
                            acc_hi[i],
                            _mm256_mullo_epi32(hi_ymm, _mm256_set1_epi32(sc_o as i32)),
                        );
                        sm[i] += ma_e as i32 * isum_e + ma_o as i32 * isum_o;
                    }
                }
                // ── 2 hadd per row per block (vs 8 in eager version) ──────────────────
                for i in 0..8 {
                    let sd_i = hadd_i32_ymm(acc_lo[i]) + hadd_i32_ymm(acc_hi[i]);
                    sumf[i] +=
                        q8.d[b] * (d_arr[i][b] * sd_i as f32 - dmin_arr[i][b] * sm[i] as f32);
                }
            }
            o0[r] = sumf[0];
            o1[r] = sumf[1];
            o2[r] = sumf[2];
            o3[r] = sumf[3];
            o4[r] = sumf[4];
            o5[r] = sumf[5];
            o6[r] = sumf[6];
            o7[r] = sumf[7];
        }
    }
}

/// Batch Q4_K 8-row tile: `outs[i][r] = vec_dot_q4k(rows[i], &q8s[r], in_f)` for all i,r.
/// Bit-identical to the single-token kernel. This is the 8-row path for CPUs without AVX-512
/// VNNI; with it, every caller takes the packed GEMM (`repack::q4k_pack_and_gemm_group`). On
/// AVX-512BW machines the Q8 activation is loaded once per (block, nibble-pair) and dotted
/// against all 8 weight rows — 8× activation reuse over single-row, 4× over 2-row. Falls back to
/// 8× `vec_dot_q4k_batch` on older CPUs.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_q4k_batch8<const CAPPED: bool>(
    rows: [&[u8]; 8],
    q8s: &[Q8],
    in_f: usize,
    outs: [&mut [f32]; 8],
) {
    debug_assert_eq!(
        in_f % Q4K_QK,
        0,
        "vec_dot_q4k_batch8: in_f must be a multiple of 256"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::avx512::<CAPPED>() {
            // SAFETY: the check licenses AVX-512BW. The kernel cuts the rows with checked slicing
            // and loads from buffers it allocates at `Q4K_QK` bytes a block, and from sub-slices of
            // the activations' codes. The load widths rest on the `const` assertions at the top of
            // this file.
            return unsafe { vec_dot_q4k_batch8_avx512bw(rows, q8s, in_f, outs) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::dotprod::<CAPPED>() {
        // SAFETY: the check licenses NEON and the dot-product extension on this CPU.
        return unsafe { neon::vec_dot_q4k_batch8(rows, q8s, in_f, outs) };
    }
    // Fallback: call the per-row batch kernel (avx2/scalar dispatch) for each of the 8 rows.
    let [row0, row1, row2, row3, row4, row5, row6, row7] = rows;
    let [out0, out1, out2, out3, out4, out5, out6, out7] = outs;
    vec_dot_q4k_batch::<CAPPED>(row0, q8s, in_f, out0);
    vec_dot_q4k_batch::<CAPPED>(row1, q8s, in_f, out1);
    vec_dot_q4k_batch::<CAPPED>(row2, q8s, in_f, out2);
    vec_dot_q4k_batch::<CAPPED>(row3, q8s, in_f, out3);
    vec_dot_q4k_batch::<CAPPED>(row4, q8s, in_f, out4);
    vec_dot_q4k_batch::<CAPPED>(row5, q8s, in_f, out5);
    vec_dot_q4k_batch::<CAPPED>(row6, q8s, in_f, out6);
    vec_dot_q4k_batch::<CAPPED>(row7, q8s, in_f, out7);
}
