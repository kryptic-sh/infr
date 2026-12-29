//! NEON `dotprod` kernels for the expanded grid-codebook formats (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`,
//! `IQ3_S`, `IQ3_XXS`, `IQ1_S`, `IQ1_M`).
//!
//! Each format expands its weight row to signed `i8` values and per-8-element `dl` scales (plus
//! per-8 `delta` for `IQ1_S`/`IQ1_M`) once, then dots 32 groups of 8 elements per 256-element
//! super-block against `Q8` activations using `vdotq_s32` + `vpaddq_s32` (four 8-element groups
//! per reduction) in exact scalar group order.

use super::*;

/// Store four `i32` lanes of `v` into an array.
#[inline]
#[target_feature(enable = "neon")]
fn st_s32_4(v: int32x4_t) -> [i32; 4] {
    let mut out = [0i32; 4];
    // SAFETY: `out` is 4 writable `i32`s.
    unsafe { vst1q_s32(out.as_mut_ptr(), v) };
    out
}

/// `N` activation rows against expanded `weights` (`nb * 256` signed `i8`) and per-8-group `dls`
/// (`nb * 32` `f32`), matching the scalar group order `g = 0..32` bit-identically.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn iquant_groups_tile<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    let mut sumf = [0f32; N];
    for b in 0..nb {
        let wb = &weights[b * 256..b * 256 + 256];
        let db = &dls[b * 32..b * 32 + 32];
        let a: [&[i8]; N] = q.map(|q| act(q, b));
        let mut block_sum = [0f32; N];
        // 8 quads of 32 elements = 32 groups of 8 elements.
        for q4 in 0..8usize {
            let off = q4 * 32;
            let w0 = ld_s8(wb, off);
            let w1 = ld_s8(wb, off + 16);
            let g0 = q4 * 4;
            for t in 0..N {
                let d0 = vdotq_s32(vdupq_n_s32(0), w0, ld_s8(a[t], off));
                let d1 = vdotq_s32(vdupq_n_s32(0), w1, ld_s8(a[t], off + 16));
                let ip = st_s32_4(vpaddq_s32(d0, d1));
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
    sumf
}

/// Batched grid-codebook dot (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_S`, `IQ3_XXS`) at the `dotprod`
/// tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn iquant_dot_groups(
    weights: &[i8],
    dls: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    tiled!(q8s, out, iquant_groups_tile(weights, dls, nb));
}

/// `N` activation rows against expanded `weights` (`nb * 256` signed `i8`), per-8-group `dls`,
/// and per-8-group `deltas` (`IQ1_S`, `IQ1_M`), matching the scalar group order `g = 0..32`
/// bit-identically.
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn iquant_delta_tile<const N: usize>(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    nb: usize,
    q: [&Q8; N],
) -> [f32; N] {
    let ones = vdupq_n_s8(1);
    let mut sumf = [0f32; N];
    for b in 0..nb {
        let wb = &weights[b * 256..b * 256 + 256];
        let db = &dls[b * 32..b * 32 + 32];
        let del = &deltas[b * 32..b * 32 + 32];
        let a: [&[i8]; N] = q.map(|q| act(q, b));
        let mut block_sum = [0f32; N];
        for q4 in 0..8usize {
            let off = q4 * 32;
            let w0 = ld_s8(wb, off);
            let w1 = ld_s8(wb, off + 16);
            let g0 = q4 * 4;
            for t in 0..N {
                let a0 = ld_s8(a[t], off);
                let a1 = ld_s8(a[t], off + 16);
                let d0 = vdotq_s32(vdupq_n_s32(0), w0, a0);
                let d1 = vdotq_s32(vdupq_n_s32(0), w1, a1);
                let s0 = vdotq_s32(vdupq_n_s32(0), ones, a0);
                let s1 = vdotq_s32(vdupq_n_s32(0), ones, a1);
                let ip = st_s32_4(vpaddq_s32(d0, d1));
                let asum = st_s32_4(vpaddq_s32(s0, s1));
                for k in 0..4usize {
                    let g = g0 + k;
                    block_sum[t] += db[g] * (ip[k] as f32 + del[g] * asum[k] as f32);
                }
            }
        }
        for t in 0..N {
            sumf[t] += q[t].d[b] * block_sum[t];
        }
    }
    sumf
}

/// Batched grid-codebook dot with fractional `delta` (`IQ1_S`, `IQ1_M`) at the `dotprod` tier.
#[target_feature(enable = "neon,dotprod")]
pub(in crate::kernels) fn iquant_dot_groups_delta(
    weights: &[i8],
    dls: &[f32],
    deltas: &[f32],
    q8s: &[Q8],
    nb: usize,
    out: &mut [f32],
) {
    tiled!(q8s, out, iquant_delta_tile(weights, dls, deltas, nb));
}
