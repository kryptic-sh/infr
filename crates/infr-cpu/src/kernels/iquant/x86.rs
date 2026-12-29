//! `x86_64` SIMD group-dot kernels (AVX2, AVX-VNNI, AVX-512 VNNI) for expanded `IQ1`/`IQ2`/`IQ3`
//! weight rows (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).

use super::*;

/// Bounds-checks `weights`, `dls`, optional `deltas`, `q8s`, and `out` before `unsafe` SIMD loops
/// execute unchecked wide loads.
#[inline]
fn assert_iquant_bounds(
    op: &str,
    weights: &[i8],
    dls: &[f32],
    deltas: Option<&[f32]>,
    q8s: &[Q8],
    nb: usize,
    out: &[f32],
) {
    let need_w = nb.saturating_mul(256);
    let need_g = nb.saturating_mul(32);
    assert!(
        weights.len() >= need_w,
        "{op}: weights has {} elems, need {need_w}",
        weights.len()
    );
    assert!(
        dls.len() >= need_g,
        "{op}: dls has {} elems, need {need_g}",
        dls.len()
    );
    if let Some(deltas) = deltas {
        assert!(
            deltas.len() >= need_g,
            "{op}: deltas has {} elems, need {need_g}",
            deltas.len()
        );
    }
    assert_q8_batch_bounds(op, q8s, nb, false, out);
}

/// Tile `q8s` in 4-row, 2-row, and 1-row groups so each weight load is reused across up to 4
/// activation tokens while keeping each token's `f32` accumulation order identical to scalar.
macro_rules! tile_iquant {
    ($q8s:expr, $out:expr, $tile:ident($($arg:expr),+)) => {{
        let mut r = 0usize;
        while r + 4 <= $q8s.len() {
            let res = $tile::<4>(
                $($arg),+,
                [&$q8s[r], &$q8s[r + 1], &$q8s[r + 2], &$q8s[r + 3]],
            );
            $out[r..r + 4].copy_from_slice(&res);
            r += 4;
        }
        while r + 2 <= $q8s.len() {
            let res = $tile::<2>($($arg),+, [&$q8s[r], &$q8s[r + 1]]);
            $out[r..r + 2].copy_from_slice(&res);
            r += 2;
        }
        if r < $q8s.len() {
            $out[r] = $tile::<1>($($arg),+, [&$q8s[r]])[0];
        }
    }};
}

/// `N`-token AVX2 tile for [`iquant_dot_groups_avx2`].
///
/// Uses `maddubs_epi16(abs(a), sign(w, a))` instead of `abs(w)/sign(a, w)`: activations can hit
/// `i8::MIN` (`-128`), where `abs(a) = 128u8` is exact and `sign(w, a) = -w` never wraps because
/// all expanded `IQ1`/`IQ2`/`IQ3` grid weights satisfy `|w| <= 62` (`<= 127`). Every adjacent
/// pair sum is bounded by `2 * 128 * 127 = 32512 < i16::MAX`, so `maddubs_epi16` never saturates.
///
/// # Safety
/// The CPU must support AVX2, and `weights`, `dls`, and every `q[t]` must cover `nb` super-blocks.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iquant_groups_tile_avx2<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1i16);
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX2 and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q4 in 0..8usize {
                let off = q4 * 32;
                let g0 = q4 * 4;
                let w = load256(wb, off);
                for t in 0..N {
                    let a = load256(act[t], off);
                    let a_abs = _mm256_abs_epi8(a);
                    let w_signed = _mm256_sign_epi8(w, a);
                    let prod = _mm256_maddubs_epi16(a_abs, w_signed);
                    let sum32 = _mm256_madd_epi16(prod, ones16);
                    let h = _mm256_hadd_epi32(sum32, sum32);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(h);
                    let mut ip = [0i32; 4];
                    _mm_storeu_si128(
                        ip.as_mut_ptr().cast::<__m128i>(),
                        _mm256_castsi256_si128(packed),
                    );
                    block_sum[t] += db[g0] * ip[0] as f32;
                    block_sum[t] += db[g0 + 1] * ip[1] as f32;
                    block_sum[t] += db[g0 + 2] * ip[2] as f32;
                    block_sum[t] += db[g0 + 3] * ip[3] as f32;
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// AVX2 kernel for `iquant_dot_groups` (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`, `IQ3_XXS`).
///
/// # Safety
/// The CPU must support AVX2, and all `weights` elements must lie in `[-127, 127]` (every
/// expanded `IQ*` grid weight lies in `[-62, 62]`). Bounds are checked inside.
#[target_feature(enable = "avx2")]
pub unsafe fn iquant_dot_groups_avx2(
    weights: &[i8],
    dls: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds("iquant_dot_groups_avx2", weights, dls, None, q8s, nb, out);
    // SAFETY: Bounds checked above and AVX2 is enabled by this function's `#[target_feature]`.
    unsafe {
        tile_iquant!(q8s, out, iquant_groups_tile_avx2(weights, dls, nb));
    }
}

/// `N`-token AVX2 tile for [`iquant_dot_groups_delta_avx2`].
///
/// # Safety
/// The CPU must support AVX2, and `weights`, `dls`, `deltas`, and every `q[t]` must cover `nb`
/// super-blocks.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iquant_delta_tile_avx2<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let ones_u8 = _mm256_set1_epi8(1i8);
    let ones16 = _mm256_set1_epi16(1i16);
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX2 and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let del = &deltas[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q4 in 0..8usize {
                let off = q4 * 32;
                let g0 = q4 * 4;
                let w = load256(wb, off);
                for t in 0..N {
                    let a = load256(act[t], off);
                    let a_abs = _mm256_abs_epi8(a);
                    let w_signed = _mm256_sign_epi8(w, a);
                    let ip4 = _mm256_madd_epi16(_mm256_maddubs_epi16(a_abs, w_signed), ones16);
                    let as4 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, a), ones16);
                    let combined = _mm256_hadd_epi32(ip4, as4);
                    let mut buf = [0i32; 8];
                    _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), combined);
                    block_sum[t] += db[g0] * (buf[0] as f32 + del[g0] * buf[2] as f32);
                    block_sum[t] += db[g0 + 1] * (buf[1] as f32 + del[g0 + 1] * buf[3] as f32);
                    block_sum[t] += db[g0 + 2] * (buf[4] as f32 + del[g0 + 2] * buf[6] as f32);
                    block_sum[t] += db[g0 + 3] * (buf[5] as f32 + del[g0 + 3] * buf[7] as f32);
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// AVX2 kernel for `iquant_dot_groups_delta` (`IQ1_S`, `IQ1_M`).
///
/// # Safety
/// The CPU must support AVX2, and all `weights` elements must lie in `[-127, 127]`. Bounds are
/// checked inside.
#[target_feature(enable = "avx2")]
pub unsafe fn iquant_dot_groups_delta_avx2(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds(
        "iquant_dot_groups_delta_avx2",
        weights,
        dls,
        Some(deltas),
        q8s,
        nb,
        out,
    );
    // SAFETY: Bounds checked above and AVX2 is enabled by this function's `#[target_feature]`.
    unsafe {
        tile_iquant!(q8s, out, iquant_delta_tile_avx2(weights, dls, deltas, nb));
    }
}

/// `N`-token 256-bit AVX-VNNI tile for [`iquant_dot_groups_avxvnni`].
///
/// Shifts signed `i8` weights to unsigned `u8` via `w ^ 0x80` (`w + 128`), then computes
/// `dpbusd(w_u8, a) - (dpbusd(1, a) << 7)`, which is exact in `i32` for every `w, a in [-128, 127]`
/// with no 16-bit saturation.
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI, and `weights`, `dls`, and every `q[t]` must cover `nb`
/// super-blocks.
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn iquant_groups_tile_avxvnni<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let sign_bit = _mm256_set1_epi8(i8::MIN);
    let ones_u8 = _mm256_set1_epi8(1i8);
    let zero = _mm256_setzero_si256();
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX2, AVX-VNNI, and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q4 in 0..8usize {
                let off = q4 * 32;
                let g0 = q4 * 4;
                let w_u8 = _mm256_xor_si256(load256(wb, off), sign_bit);
                for t in 0..N {
                    let a = load256(act[t], off);
                    let dot_u = _mm256_dpbusd_avx_epi32(zero, w_u8, a);
                    let as4 = _mm256_dpbusd_avx_epi32(zero, ones_u8, a);
                    let ip4 = _mm256_sub_epi32(dot_u, _mm256_slli_epi32(as4, 7));
                    let h = _mm256_hadd_epi32(ip4, ip4);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(h);
                    let mut ip = [0i32; 4];
                    _mm_storeu_si128(
                        ip.as_mut_ptr().cast::<__m128i>(),
                        _mm256_castsi256_si128(packed),
                    );
                    block_sum[t] += db[g0] * ip[0] as f32;
                    block_sum[t] += db[g0 + 1] * ip[1] as f32;
                    block_sum[t] += db[g0 + 2] * ip[2] as f32;
                    block_sum[t] += db[g0 + 3] * ip[3] as f32;
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `iquant_dot_groups` (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`,
/// `IQ3_XXS`).
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI. Bounds are checked inside.
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn iquant_dot_groups_avxvnni(
    weights: &[i8],
    dls: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds(
        "iquant_dot_groups_avxvnni",
        weights,
        dls,
        None,
        q8s,
        nb,
        out,
    );
    // SAFETY: Bounds checked above and AVX2 + AVX-VNNI are enabled by `#[target_feature]`.
    unsafe {
        tile_iquant!(q8s, out, iquant_groups_tile_avxvnni(weights, dls, nb));
    }
}

/// `N`-token 256-bit AVX-VNNI tile for [`iquant_dot_groups_delta_avxvnni`].
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI, and `weights`, `dls`, `deltas`, and every `q[t]` must
/// cover `nb` super-blocks.
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn iquant_delta_tile_avxvnni<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let sign_bit = _mm256_set1_epi8(i8::MIN);
    let ones_u8 = _mm256_set1_epi8(1i8);
    let zero = _mm256_setzero_si256();
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX2, AVX-VNNI, and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let del = &deltas[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q4 in 0..8usize {
                let off = q4 * 32;
                let g0 = q4 * 4;
                let w_u8 = _mm256_xor_si256(load256(wb, off), sign_bit);
                for t in 0..N {
                    let a = load256(act[t], off);
                    let dot_u = _mm256_dpbusd_avx_epi32(zero, w_u8, a);
                    let as4 = _mm256_dpbusd_avx_epi32(zero, ones_u8, a);
                    let ip4 = _mm256_sub_epi32(dot_u, _mm256_slli_epi32(as4, 7));
                    let combined = _mm256_hadd_epi32(ip4, as4);
                    let mut buf = [0i32; 8];
                    _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), combined);
                    block_sum[t] += db[g0] * (buf[0] as f32 + del[g0] * buf[2] as f32);
                    block_sum[t] += db[g0 + 1] * (buf[1] as f32 + del[g0 + 1] * buf[3] as f32);
                    block_sum[t] += db[g0 + 2] * (buf[4] as f32 + del[g0 + 2] * buf[6] as f32);
                    block_sum[t] += db[g0 + 3] * (buf[5] as f32 + del[g0 + 3] * buf[7] as f32);
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// 256-bit AVX-VNNI kernel for `iquant_dot_groups_delta` (`IQ1_S`, `IQ1_M`).
///
/// # Safety
/// The CPU must support AVX2 and AVX-VNNI. Bounds are checked inside.
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn iquant_dot_groups_delta_avxvnni(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds(
        "iquant_dot_groups_delta_avxvnni",
        weights,
        dls,
        Some(deltas),
        q8s,
        nb,
        out,
    );
    // SAFETY: Bounds checked above and AVX2 + AVX-VNNI are enabled by `#[target_feature]`.
    unsafe {
        tile_iquant!(
            q8s,
            out,
            iquant_delta_tile_avxvnni(weights, dls, deltas, nb)
        );
    }
}

/// `N`-token AVX-512 VNNI tile for [`iquant_dot_groups_vnni`]: 64 elements (8 groups of 8) per
/// zmm step, using `w ^ 0x80` + `vpdpbusd` with no ymm splitting or 16-bit saturation.
///
/// # Safety
/// The CPU must support AVX-512BW, AVX-512 VNNI and AVX-512VL, and `weights`, `dls`, and every
/// `q[t]` must cover `nb` super-blocks.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[inline]
unsafe fn iquant_groups_tile_vnni<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi8(i8::MIN);
    let ones_u8 = _mm512_set1_epi8(1i8);
    let zero = _mm512_setzero_si512();
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX-512 VNNI and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q8_idx in 0..4usize {
                let off = q8_idx * 64;
                let g0 = q8_idx * 8;
                let w_u8 = _mm512_xor_si512(load512(wb, off), sign_bit);
                for t in 0..N {
                    let a = load512(act[t], off);
                    let dot_u = _mm512_dpbusd_epi32(zero, w_u8, a);
                    let as4 = _mm512_dpbusd_epi32(zero, ones_u8, a);
                    let ip4 = _mm512_sub_epi32(dot_u, _mm512_slli_epi32(as4, 7));
                    let mut ip_buf = [0i32; 16];
                    _mm512_storeu_si512(ip_buf.as_mut_ptr().cast::<__m512i>(), ip4);
                    for k in 0..8usize {
                        let ip = ip_buf[2 * k] + ip_buf[2 * k + 1];
                        block_sum[t] += db[g0 + k] * ip as f32;
                    }
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// AVX-512 VNNI kernel for `iquant_dot_groups` (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`, `IQ3_XXS`).
///
/// # Safety
/// The CPU must support AVX-512BW, AVX-512 VNNI and AVX-512VL. Bounds are checked inside.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
pub unsafe fn iquant_dot_groups_vnni(
    weights: &[i8],
    dls: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds("iquant_dot_groups_vnni", weights, dls, None, q8s, nb, out);
    // SAFETY: Bounds checked above and AVX-512 VNNI is enabled by `#[target_feature]`.
    unsafe {
        tile_iquant!(q8s, out, iquant_groups_tile_vnni(weights, dls, nb));
    }
}

/// `N`-token AVX-512 VNNI tile for [`iquant_dot_groups_delta_vnni`]: 64 elements (8 groups of 8)
/// per zmm step.
///
/// # Safety
/// The CPU must support AVX-512BW, AVX-512 VNNI and AVX-512VL, and `weights`, `dls`, `deltas`,
/// and every `q[t]` must cover `nb` super-blocks.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
#[inline]
unsafe fn iquant_delta_tile_vnni<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi8(i8::MIN);
    let ones_u8 = _mm512_set1_epi8(1i8);
    let zero = _mm512_setzero_si512();
    let mut sumf = [0f32; N];
    // SAFETY: Caller guarantees AVX-512 VNNI and bounds for `nb` super-blocks.
    unsafe {
        for b in 0..nb {
            let wb = &weights[b * 256..b * 256 + 256];
            let db = &dls[b * 32..b * 32 + 32];
            let del = &deltas[b * 32..b * 32 + 32];
            let act: [&[i8]; N] = q.map(|q8| &q8.qs[b * 256..b * 256 + 256]);
            let mut block_sum = [0f32; N];
            for q8_idx in 0..4usize {
                let off = q8_idx * 64;
                let g0 = q8_idx * 8;
                let w_u8 = _mm512_xor_si512(load512(wb, off), sign_bit);
                for t in 0..N {
                    let a = load512(act[t], off);
                    let dot_u = _mm512_dpbusd_epi32(zero, w_u8, a);
                    let as4 = _mm512_dpbusd_epi32(zero, ones_u8, a);
                    let ip4 = _mm512_sub_epi32(dot_u, _mm512_slli_epi32(as4, 7));
                    let mut ip_buf = [0i32; 16];
                    let mut as_buf = [0i32; 16];
                    _mm512_storeu_si512(ip_buf.as_mut_ptr().cast::<__m512i>(), ip4);
                    _mm512_storeu_si512(as_buf.as_mut_ptr().cast::<__m512i>(), as4);
                    for k in 0..8usize {
                        let ip = ip_buf[2 * k] + ip_buf[2 * k + 1];
                        let asum = as_buf[2 * k] + as_buf[2 * k + 1];
                        let g = g0 + k;
                        block_sum[t] += db[g] * (ip as f32 + del[g] * asum as f32);
                    }
                }
            }
            for t in 0..N {
                sumf[t] += q[t].d[b] * block_sum[t];
            }
        }
    }
    sumf
}

/// AVX-512 VNNI kernel for `iquant_dot_groups_delta` (`IQ1_S`, `IQ1_M`).
///
/// # Safety
/// The CPU must support AVX-512BW, AVX-512 VNNI and AVX-512VL. Bounds are checked inside.
#[target_feature(enable = "avx512bw,avx512vnni,avx512vl")]
pub unsafe fn iquant_dot_groups_delta_vnni(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    assert_iquant_bounds(
        "iquant_dot_groups_delta_vnni",
        weights,
        dls,
        Some(deltas),
        q8s,
        nb,
        out,
    );
    // SAFETY: Bounds checked above and AVX-512 VNNI is enabled by `#[target_feature]`.
    unsafe {
        tile_iquant!(q8s, out, iquant_delta_tile_vnni(weights, dls, deltas, nb));
    }
}
