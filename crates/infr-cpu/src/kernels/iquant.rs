//! IQ1_S, IQ1_M, IQ2_* and IQ3_* dot kernels: row expansion, one-row and batch forms.

use super::*;

/// Expand a whole IQ2_S weight row (82 bytes / 256 elems per super-block) to signed `i8` codebook
/// weights ONCE, alongside the per-16-element `dl` scales — mirrors `dequant_block(DType::Iq2S)`
/// exactly. IQ2_S is a GRID-codebook quant: each group of 8 weights is a 10-bit index into
/// `IQ2S_GRID` (each entry packs 8 signed i8), then sign-flipped per `KMASK_IQ2XS` from a per-group
/// sign byte. The grid gather can't be SIMD-vectorized, so the expansion is scalar here and the
/// caller runs the int dot against the Q8 activation (amortising this decode across all `m` tokens,
/// like `vec_dot_q6k_batch` decodes its row once). `weights[b*256 + g*8 + k]` and `dls[b*32 + g]`
/// are in the SAME element order the dequant writes: groups iterate `ib32` (0..8) then `l` (0..4),
/// 8 elements each. `in_f` must be a multiple of 256.
pub(super) fn iq2s_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    use infr_core::iquant_grids::{IQ2S_GRID, KMASK_IQ2XS};
    let nb = in_f / IQ2S_QK;
    let mut weights = vec![0i8; nb * IQ2S_QK];
    let mut dls = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ2S_BYTES..b * IQ2S_BYTES + IQ2S_BYTES];
        let d = rdf16(&blk[IQ2S_D..IQ2S_D + 2]);
        let qs_all = &blk[2..66]; // 64 bytes: [0..32] grid-idx low bytes, [32..64] sign bytes
        let qh = &blk[66..74]; // 8 bytes: 2-bit high index bits, one byte per ib32
        let scales = &blk[74..IQ2S_BYTES]; // 8 bytes: two 4-bit scales per byte
        for ib32 in 0..8usize {
            let sc = scales[ib32];
            let db0 = d * (0.5 + (sc & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qh_byte = qh[ib32];
            for l in 0..4usize {
                let g = ib32 * 4 + l; // group index within block (0..32)
                let qs_byte = qs_all[ib32 * 4 + l];
                let sign_byte = qs_all[ib32 * 4 + l + 32];
                let hi = ((qh_byte as u32).wrapping_shl((8 - 2 * l) as u32)) & 0x300;
                let grid_idx = (qs_byte as usize) | (hi as usize);
                let grid_u64 = IQ2S_GRID[grid_idx];
                let dl = if l < 2 { db0 } else { db1 };
                dls[b * 32 + g] = dl;
                let dst = &mut weights[b * IQ2S_QK + g * 8..b * IQ2S_QK + g * 8 + 8];
                for k in 0..8usize {
                    let gv = ((grid_u64 >> (8 * k)) & 0xFF) as i8;
                    // Negate per KMASK_IQ2XS[k], matching `apply_signs` in dequant/iquant.rs.
                    dst[k] = if sign_byte & KMASK_IQ2XS[k] != 0 {
                        gv.wrapping_neg()
                    } else {
                        gv
                    };
                }
            }
        }
    }
    (weights, dls)
}

/// `Σ weight·x` for one IQ2_S row against the Q8 activation. Expands the grid-codebook weight row to
/// signed i8 once (`iq2s_expand_row`), then per group of 8 runs an integer dot scaled by the per-16
/// `dl`; the block's `dl·iprod` terms accumulate in an f32 running sum, then ONE multiply by the
/// super-block activation scale `q8.d[b]`. No offset/min/bsum term — grid weights are already signed
/// and zero-centred. Same per-sub-block→super-block accumulation shape as `vec_dot_iq4xs`, minus the
/// SIMD dot (the grid gather is inherently scalar). `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2s(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ2S_QK,
        0,
        "vec_dot_iq2s: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ2S_QK;
    let (weights, dls) = iq2s_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ2S_QK..b * IQ2S_QK + IQ2S_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ2S_QK + g * 8..b * IQ2S_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * iprod as f32;
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ2_S row against `m` Q8 activations (`out[r]`). Expands the
/// grid-codebook weight row to signed i8 ONCE (`iq2s_expand_row`), then reuses it across all `m`
/// token activations — the amortisation the single-token path can't do. Bit-identical accumulation
/// to `vec_dot_iq2s` (same group order, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2s_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ2S_QK,
        0,
        "vec_dot_iq2s_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ2S_QK;
    let (weights, dls) = iq2s_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ2S_QK..b * IQ2S_QK + IQ2S_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ2S_QK + g * 8..b * IQ2S_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * iprod as f32;
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ2_XXS weight row (66 bytes / 256 elems per super-block) to signed `i8` codebook
/// weights ONCE, alongside the per-32-element `db` scales — mirrors `dequant_block(DType::Iq2Xxs)`
/// exactly. IQ2_XXS is a GRID-codebook quant: each super-block is 8 sub-blocks of 32; for sub-block
/// `ib32` two LE32 words `aux0`/`aux1` are read from `qs[ib32*8..]` — `aux0` holds four 8-bit indices
/// into the 256-entry `IQ2XXS_GRID` (each entry packs 8 signed i8), `aux1` holds four 7-bit sign
/// indices (bits 0..27) plus the 4-bit scale magnitude (bits 28..31). Per-32 scale
/// `db = d * (0.5 + (aux1>>28)) * 0.25`, and each group of 8 is sign-flipped per `KMASK_IQ2XS` from
/// `KSIGNS_IQ2XS[sign_idx]`. The grid gather can't be SIMD-vectorized, so the expansion is scalar and
/// the caller runs the int dot against the Q8 activation, amortising this decode across all `m`
/// tokens. `weights[b*256 + g*8 + k]` and `dls[b*32 + g]` are in the SAME element order the dequant
/// writes (`outoff` progression: groups iterate `ib32` (0..8) then `l` (0..4), 8 elements each);
/// `dls[g]` is the group's `db` (same `db` for the 4 groups-of-8 inside each 32-sub-block). `in_f`
/// must be a multiple of 256.
pub(super) fn iq2xxs_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    use infr_core::iquant_grids::{IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let nb = in_f / IQ2XXS_QK;
    let mut weights = vec![0i8; nb * IQ2XXS_QK];
    let mut dls = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ2XXS_BYTES..b * IQ2XXS_BYTES + IQ2XXS_BYTES];
        let d = rdf16(&blk[IQ2XXS_D..IQ2XXS_D + 2]);
        let qs = &blk[2..66]; // 64 bytes: 8 sub-blocks × (aux0[4] grid idx + aux1[4] sign+scale)
        for ib32 in 0..8usize {
            let off = ib32 * 8;
            let aux0 = u32::from_le_bytes(
                qs[off..off + 4]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            let aux1 = u32::from_le_bytes(
                qs[off + 4..off + 8]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let aux0_bytes = aux0.to_le_bytes();
            #[expect(
                clippy::needless_range_loop,
                reason = "`l` also numbers the group and picks its sign bits out of `aux1`"
            )]
            for l in 0..4usize {
                let g = ib32 * 4 + l; // group index within block (0..32)
                let grid_idx = aux0_bytes[l] as usize; // 8-bit → IQ2XXS_GRID[256]
                let sign_idx = ((aux1 >> (7 * l)) & 127) as usize;
                let grid_u64 = IQ2XXS_GRID[grid_idx];
                let sign_byte = KSIGNS_IQ2XS[sign_idx];
                dls[b * 32 + g] = db;
                let dst = &mut weights[b * IQ2XXS_QK + g * 8..b * IQ2XXS_QK + g * 8 + 8];
                for k in 0..8usize {
                    let gv = ((grid_u64 >> (8 * k)) & 0xFF) as i8;
                    // Negate per KMASK_IQ2XS[k], matching `apply_signs` in dequant/iquant.rs.
                    dst[k] = if sign_byte & KMASK_IQ2XS[k] != 0 {
                        gv.wrapping_neg()
                    } else {
                        gv
                    };
                }
            }
        }
    }
    (weights, dls)
}

/// `Σ weight·x` for one IQ2_XXS row against the Q8 activation. Expands the grid-codebook weight row
/// to signed i8 once (`iq2xxs_expand_row`), then per group of 8 runs an integer dot scaled by the
/// per-32 `db`; the block's `db·iprod` terms accumulate in an f32 running sum, then ONE multiply by
/// the super-block activation scale `q8.d[b]`. No offset/min/bsum term — grid weights are already
/// signed and zero-centred. Same per-group→super-block accumulation shape as `vec_dot_iq2s` (the
/// grid gather is inherently scalar). `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2xxs(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ2XXS_QK,
        0,
        "vec_dot_iq2xxs: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ2XXS_QK;
    let (weights, dls) = iq2xxs_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ2XXS_QK..b * IQ2XXS_QK + IQ2XXS_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ2XXS_QK + g * 8..b * IQ2XXS_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * iprod as f32;
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ2_XXS row against `m` Q8 activations (`out[r]`). Expands the
/// grid-codebook weight row to signed i8 ONCE (`iq2xxs_expand_row`), then reuses it across all `m`
/// token activations — the amortisation the single-token path can't do. Bit-identical accumulation
/// to `vec_dot_iq2xxs` (same group order, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2xxs_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ2XXS_QK,
        0,
        "vec_dot_iq2xxs_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ2XXS_QK;
    let (weights, dls) = iq2xxs_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ2XXS_QK..b * IQ2XXS_QK + IQ2XXS_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ2XXS_QK + g * 8..b * IQ2XXS_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * iprod as f32;
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ1_S weight row (50 bytes / 256 elems per super-block) to signed `i8` grid
/// weights ONCE — mirrors `dequant_block(DType::Iq1S)` (dequant/iquant.rs) EXACTLY. IQ1_S is a
/// grid-codebook quant with a per-32 fractional `delta` that is NOT part of the signed codebook, so
/// unlike IQ2_XXS it can't be folded into the i8 weights: this fn stores the raw signed grid value
/// (`g_j`, delta NOT baked in) plus the per-8-group `dl` scale and `delta` offset (both constant
/// across the 4 groups-of-8 inside a sub-block, i.e. per-32). Block = 50 bytes: `[f16 d]` (2),
/// `[u8 qs[32]]`, `[u8 qh[16]]` (= 8 × `u16` LE). 8 sub-blocks (`ib`); per sub-block
/// `dl = d*(2*((qh>>12)&7)+1)`, `delta = ±IQ1S_DELTA` per the `0x8000` bit; each of the 4 groups
/// (`l`) reads an 11-bit grid index `qs[l] | (((qh>>3l)&7)<<8)` into the 2048-entry `IQ1S_GRID`
/// (each entry packs 8 signed i8). `weights[b*256 + g*8 + k]`, `dls[b*32 + g]`, `deltas[b*32 + g]`
/// are in the SAME `outoff` element order the dequant writes. `in_f` must be a multiple of 256.
pub(super) fn iq1s_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    use infr_core::iquant_grids::IQ1S_GRID;
    use infr_gguf::dequant::IQ1S_DELTA;
    let nb = in_f / IQ1S_QK;
    let mut weights = vec![0i8; nb * IQ1S_QK];
    let mut dls = vec![0f32; nb * 32];
    let mut deltas = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ1S_BYTES..b * IQ1S_BYTES + IQ1S_BYTES];
        let d = rdf16(&blk[IQ1S_D..IQ1S_D + 2]);
        let qs = &blk[2..34]; // 32 bytes
        let qh_raw = &blk[34..IQ1S_BYTES]; // 16 bytes = 8 × u16 LE
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        for ib in 0..8usize {
            let qh = u16::from_le_bytes(
                qh_raw[2 * ib..2 * ib + 2]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            // Per-32 scale & delta (constant across the 4 groups-of-8 in this sub-block).
            let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4usize {
                let g = ib * 4 + l; // group index within block (0..32); outoff == g*8
                let grid_idx = qs[qs_off + l] as usize | (((qh >> (3 * l)) & 7) as usize) << 8;
                let grid_u64 = IQ1S_GRID[grid_idx];
                dls[b * 32 + g] = dl;
                deltas[b * 32 + g] = delta;
                let dst = &mut weights[b * IQ1S_QK + outoff..b * IQ1S_QK + outoff + 8];
                for (j, dj) in dst.iter_mut().enumerate() {
                    // Raw signed grid i8 — delta is applied at dot time, NOT baked in.
                    *dj = ((grid_u64 >> (8 * j)) & 0xFF) as i8;
                }
                outoff += 8;
            }
            qs_off += 4;
        }
    }
    (weights, dls, deltas)
}

/// `Σ weight·x` for one IQ1_S row against the Q8 activation. Expands the grid row to signed i8 once
/// (`iq1s_expand_row`), then per group of 8 forms `iprod = Σ grid·qa` AND `asum = Σ qa` (the
/// activation sum), accumulating `dl·(iprod + delta·asum)` in an f32 block sum — the delta split of
/// `Σ dl·(grid+delta)·(as·qa) = dl·as·(iprod + delta·asum)`, since the fractional `delta` can't be
/// folded into the i8 grid. ONE multiply by the super-block activation scale `q8.d[b]` per 256.
/// `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq1s(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ1S_QK,
        0,
        "vec_dot_iq1s: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ1S_QK;
    let (weights, dls, deltas) = iq1s_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ1S_QK..b * IQ1S_QK + IQ1S_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ1S_QK + g * 8..b * IQ1S_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            let mut asum = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
                asum += a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * (iprod as f32 + deltas[b * 32 + g] * asum as f32);
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ1_S row against `m` Q8 activations (`out[r]`). Expands the grid
/// row to signed i8 ONCE (`iq1s_expand_row`), then reuses it across all `m` token activations — the
/// amortisation the single-token path can't do. Bit-identical accumulation to `vec_dot_iq1s` (same
/// group order, same `iprod`/`asum` split, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq1s_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ1S_QK,
        0,
        "vec_dot_iq1s_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ1S_QK;
    let (weights, dls, deltas) = iq1s_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ1S_QK..b * IQ1S_QK + IQ1S_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ1S_QK + g * 8..b * IQ1S_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                let mut asum = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                    asum += a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * (iprod as f32 + deltas[b * 32 + g] * asum as f32);
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ1_M weight row (56 bytes / 256 elems per super-block) to signed `i8` grid
/// weights ONCE — mirrors `dequant_block(DType::Iq1M)` (dequant/iquant.rs) EXACTLY. IQ1_M shares
/// the IQ1_S grid codebook + fractional `delta` (`y = dl·(grid + delta)`, delta NOT part of the
/// signed codebook, so it can't be folded into the i8 weights). It differs from IQ1_S in three
/// ways: (1) NO separate `d` field — `d` is a f16 packed into the high nibble of each of the four
/// `u16` scale words; (2) the `dl` scale varies PER-16 within a sub-block (`dl1` for groups l=0,1
/// vs `dl2` for l=2,3), not per-32; (3) the `delta` sign varies PER-8 (per group), from two `qh`
/// bytes. Block = 56 bytes: `[u8 qs[32]]` (32), `[u8 qh[16]]` (16), `[u8 scales[8]]` (8 = 4 × `u16`
/// LE). 8 sub-blocks (`ib`); per sub-block `dl1/dl2 = d*(2*((sc[ib/2] >> (6*(ib%2)(+3))) & 7) +
/// 1)`, `qh0 = qh[qh_off]`, `qh1 = qh[qh_off+1]`; each of the 4 groups (`l`) reads an 11-bit grid
/// index `qs[qs_off+l] | ((qh<<(8|4)) & 0x700)` into the 2048-entry `IQ1S_GRID` (each entry packs 8
/// signed i8) and a per-8 `delta = ±IQ1S_DELTA` per the `0x08`/`0x80` bit. `weights[b*256 + g*8 +
/// k]`, `dls[b*32 + g]`, `deltas[b*32 + g]` are in the SAME `outoff` element order the dequant
/// writes (`g == ib*4 + l`). `in_f` must be a multiple of 256.
pub(super) fn iq1m_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    use infr_core::iquant_grids::IQ1S_GRID;
    use infr_gguf::dequant::IQ1S_DELTA;
    let nb = in_f / IQ1M_QK;
    let mut weights = vec![0i8; nb * IQ1M_QK];
    let mut dls = vec![0f32; nb * 32];
    let mut deltas = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ1M_BYTES..b * IQ1M_BYTES + IQ1M_BYTES];
        let qs = &blk[0..32]; // 32 bytes
        let qh = &blk[32..48]; // 16 bytes
        let scales_raw = &blk[IQ1M_D..IQ1M_BYTES]; // 8 bytes = 4 × u16 LE
        let sc = [
            u16::from_le_bytes(
                scales_raw[0..2]
                    .try_into()
                    .expect("the slice has the array's length"),
            ),
            u16::from_le_bytes(
                scales_raw[2..4]
                    .try_into()
                    .expect("the slice has the array's length"),
            ),
            u16::from_le_bytes(
                scales_raw[4..6]
                    .try_into()
                    .expect("the slice has the array's length"),
            ),
            u16::from_le_bytes(
                scales_raw[6..8]
                    .try_into()
                    .expect("the slice has the array's length"),
            ),
        ];
        // `d` is a f16 packed into the high nibble of each scale word.
        let d_bits: u16 =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = half::f16::from_bits(d_bits).to_f32();
        let mut outoff = 0usize;
        let mut qs_off = 0usize;
        let mut qh_off = 0usize;
        for ib in 0..8usize {
            // Per-16 scales: dl1 for groups l=0,1; dl2 for l=2,3.
            let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as f32 + 1.0);
            let dl2 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as f32 + 1.0);
            let qh0 = qh[qh_off];
            let qh1 = qh[qh_off + 1];
            // Per-8 grid indices (8-bit qs + 3 high bits from qh, mask 0x700).
            let idx = [
                qs[qs_off] as usize | (((qh0 as usize) << 8) & 0x700),
                qs[qs_off + 1] as usize | (((qh0 as usize) << 4) & 0x700),
                qs[qs_off + 2] as usize | (((qh1 as usize) << 8) & 0x700),
                qs[qs_off + 3] as usize | (((qh1 as usize) << 4) & 0x700),
            ];
            // Per-8 delta sign from qh bits 0x08/0x80.
            let delta = [
                if qh0 & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh0 & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh1 & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh1 & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..4usize {
                let g = ib * 4 + l; // group index within block (0..32); outoff == g*8
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid_u64 = IQ1S_GRID[idx[l]];
                dls[b * 32 + g] = dl;
                deltas[b * 32 + g] = delta[l];
                let dst = &mut weights[b * IQ1M_QK + outoff..b * IQ1M_QK + outoff + 8];
                for (j, dj) in dst.iter_mut().enumerate() {
                    // Raw signed grid i8 — delta is applied at dot time, NOT baked in.
                    *dj = ((grid_u64 >> (8 * j)) & 0xFF) as i8;
                }
                outoff += 8;
            }
            qs_off += 4;
            qh_off += 2;
        }
    }
    (weights, dls, deltas)
}

/// `Σ weight·x` for one IQ1_M row against the Q8 activation. Expands the grid row to signed i8 once
/// (`iq1m_expand_row`), then per group of 8 forms `iprod = Σ grid·qa` AND `asum = Σ qa`, accumulating
/// `dl·(iprod + delta·asum)` in an f32 block sum — the delta split of
/// `Σ dl·(grid+delta)·(as·qa) = dl·as·(iprod + delta·asum)`, since the fractional `delta` can't be
/// folded into the i8 grid. ONE multiply by the super-block activation scale `q8.d[b]` per 256.
/// Bit-identical accumulation to `vec_dot_iq1s`. `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq1m(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ1M_QK,
        0,
        "vec_dot_iq1m: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ1M_QK;
    let (weights, dls, deltas) = iq1m_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ1M_QK..b * IQ1M_QK + IQ1M_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ1M_QK + g * 8..b * IQ1M_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            let mut asum = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
                asum += a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * (iprod as f32 + deltas[b * 32 + g] * asum as f32);
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ1_M row against `m` Q8 activations (`out[r]`). Expands the grid row
/// to signed i8 ONCE (`iq1m_expand_row`), then reuses it across all `m` token activations — the
/// amortisation the single-token path can't do. Bit-identical accumulation to `vec_dot_iq1m` (same
/// group order, same `iprod`/`asum` split, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq1m_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ1M_QK,
        0,
        "vec_dot_iq1m_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ1M_QK;
    let (weights, dls, deltas) = iq1m_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ1M_QK..b * IQ1M_QK + IQ1M_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ1M_QK + g * 8..b * IQ1M_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                let mut asum = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                    asum += a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * (iprod as f32 + deltas[b * 32 + g] * asum as f32);
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ2_XS weight row (74 bytes / 256 elems per super-block) to signed `i8` codebook
/// weights ONCE, alongside the per-16-element `dl` scales — mirrors `dequant_block(DType::Iq2Xs)`
/// exactly. IQ2_XS is a GRID-codebook quant: each super-block is 8 sub-blocks of 32; sub-block
/// `ib32` carries a scale byte `scales[ib32]` giving `db0 = d*(0.5 + (sc & 0xf))*0.25` and
/// `db1 = d*(0.5 + (sc >> 4))*0.25`. Each sub-block is 4 groups of 8 (`l in 0..4`); group `l` reads
/// a `u16` `qs16` from `qs[(ib32*4 + l)*2..]` whose low 9 bits (`qs16 & 511`) index the 512-entry
/// `IQ2XS_GRID` (each entry packs 8 signed i8) and whose high 7 bits (`qs16 >> 9`) index the
/// 128-entry `KSIGNS_IQ2XS` sign table; the group scale is `dl = if l < 2 { db0 } else { db1 }`
/// (per-16). Each group of 8 is sign-flipped per `KMASK_IQ2XS`. The grid gather can't be
/// SIMD-vectorized, so the expansion is scalar and the caller runs the int dot against the Q8
/// activation, amortising this decode across all `m` tokens. `weights[b*256 + g*8 + k]` and
/// `dls[b*32 + g]` are in the SAME element order the dequant writes (`outoff` progression: groups
/// iterate `ib32` (0..8) then `l` (0..4), 8 elements each). `in_f` must be a multiple of 256.
pub(super) fn iq2xs_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    use infr_core::iquant_grids::{IQ2XS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let nb = in_f / IQ2XS_QK;
    let mut weights = vec![0i8; nb * IQ2XS_QK];
    let mut dls = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ2XS_BYTES..b * IQ2XS_BYTES + IQ2XS_BYTES];
        let d = rdf16(&blk[IQ2XS_D..IQ2XS_D + 2]);
        let qs_raw = &blk[2..66]; // 64 bytes: 32 u16 LE grid-idx + 7-bit sign-idx entries
        let scales = &blk[66..IQ2XS_BYTES]; // 8 bytes: two 4-bit scales per sub-block
        #[expect(
            clippy::needless_range_loop,
            reason = "`ib32` also places the sub-block in `qs_raw`, `weights` and `dls`"
        )]
        for ib32 in 0..8usize {
            let sc = scales[ib32];
            let db0 = d * (0.5 + (sc & 0xf) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            for l in 0..4usize {
                let g = ib32 * 4 + l; // group index within block (0..32)
                let qoff = (ib32 * 4 + l) * 2;
                let qs16 = u16::from_le_bytes(
                    qs_raw[qoff..qoff + 2]
                        .try_into()
                        .expect("the slice has the array's length"),
                );
                let grid_idx = (qs16 & 511) as usize; // 9-bit → IQ2XS_GRID[512]
                let sign_idx = (qs16 >> 9) as usize; // 7-bit → KSIGNS_IQ2XS[128]
                let grid_u64 = IQ2XS_GRID[grid_idx];
                let sign_byte = KSIGNS_IQ2XS[sign_idx];
                let dl = if l < 2 { db0 } else { db1 };
                dls[b * 32 + g] = dl;
                let dst = &mut weights[b * IQ2XS_QK + g * 8..b * IQ2XS_QK + g * 8 + 8];
                for k in 0..8usize {
                    let gv = ((grid_u64 >> (8 * k)) & 0xFF) as i8;
                    // Negate per KMASK_IQ2XS[k], matching `apply_signs` in dequant/iquant.rs.
                    dst[k] = if sign_byte & KMASK_IQ2XS[k] != 0 {
                        gv.wrapping_neg()
                    } else {
                        gv
                    };
                }
            }
        }
    }
    (weights, dls)
}

/// `Σ weight·x` for one IQ2_XS row against the Q8 activation. Expands the grid-codebook weight row
/// to signed i8 once (`iq2xs_expand_row`), then per group of 8 runs an integer dot scaled by the
/// per-16 `dl`; the block's `dl·iprod` terms accumulate in an f32 running sum, then ONE multiply by
/// the super-block activation scale `q8.d[b]`. No offset/min/bsum term — grid weights are already
/// signed and zero-centred. Same per-group→super-block accumulation shape as `vec_dot_iq2s` (the
/// grid gather is inherently scalar). `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2xs(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ2XS_QK,
        0,
        "vec_dot_iq2xs: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ2XS_QK;
    let (weights, dls) = iq2xs_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ2XS_QK..b * IQ2XS_QK + IQ2XS_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ2XS_QK + g * 8..b * IQ2XS_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * iprod as f32;
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ2_XS row against `m` Q8 activations (`out[r]`). Expands the
/// grid-codebook weight row to signed i8 ONCE (`iq2xs_expand_row`), then reuses it across all `m`
/// token activations — the amortisation the single-token path can't do. Bit-identical accumulation
/// to `vec_dot_iq2xs` (same group order, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq2xs_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ2XS_QK,
        0,
        "vec_dot_iq2xs_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ2XS_QK;
    let (weights, dls) = iq2xs_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ2XS_QK..b * IQ2XS_QK + IQ2XS_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ2XS_QK + g * 8..b * IQ2XS_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * iprod as f32;
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ3_S weight row (110 bytes / 256 elems per super-block) to signed `i8` codebook
/// weights ONCE, alongside the per-32-element `db` scales — mirrors `dequant_block(DType::Iq3S)`
/// exactly. IQ3_S is a GRID-codebook quant like IQ2_S, but each group of 8 weights is TWO 9-bit
/// indices into the 512-entry `IQ3S_GRID` (each entry packs 4 signed i8): `g1` fills elements 0..3,
/// `g2` fills 4..7, then a per-group sign byte flips them via `KMASK_IQ2XS` (sign_off 0 for g1, 4 for
/// g2 — the two-half split of `apply_signs` in dequant/iquant.rs). The 9th index bit comes from
/// `qh`. The grid gather can't be SIMD-vectorized, so the expansion is scalar and the caller runs
/// the int dot against the Q8 activation, amortising this decode across all `m` tokens.
/// `weights[b*256 + g*8 + k]` and `dls[b*32 + g]` are in the SAME element order the dequant writes
/// (`outoff` progression: pair 0..4 → two 32-groups → l 0..4, 8 elems each); `dls[g]` is the
/// group's `db` (same for the 4 groups-of-8 inside each 32-group). `in_f` must be a multiple of
/// 256.
pub(super) fn iq3s_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    use infr_core::iquant_grids::{IQ3S_GRID, KMASK_IQ2XS};
    let nb = in_f / IQ3S_QK;
    let mut weights = vec![0i8; nb * IQ3S_QK];
    let mut dls = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ3S_BYTES..b * IQ3S_BYTES + IQ3S_BYTES];
        let d = rdf16(&blk[IQ3S_D..IQ3S_D + 2]);
        let qs = &blk[2..66]; // 64 bytes: grid-idx low bytes
        let qh = &blk[66..74]; // 8 bytes: 9th grid-idx bit per group
        let signs = &blk[74..106]; // 32 bytes: per-group sign masks
        let scales = &blk[106..IQ3S_BYTES]; // 4 bytes: two 4-bit scales per byte
        let mut outoff = 0usize; // element offset within block (0..256)
        let mut qs_off = 0usize;
        let mut signs_off = 0usize;
        let mut qh_off = 0usize;
        // 4 pairs → each pair is two 32-element groups (db1 from low nibble, db2 from high).
        for &scale in &scales[..4] {
            let db1 = d * (1.0 + 2.0 * (scale & 0xf) as f32);
            let db2 = d * (1.0 + 2.0 * (scale >> 4) as f32);
            for (qh_byte, db) in [(qh[qh_off], db1), (qh[qh_off + 1], db2)] {
                for l in 0..4usize {
                    let g1_idx = qs[qs_off + 2 * l] as usize
                        | (((qh_byte as u32).wrapping_shl((8 - 2 * l) as u32)) & 256) as usize;
                    let g2_idx = qs[qs_off + 2 * l + 1] as usize
                        | (((qh_byte as u32).wrapping_shl((7 - 2 * l) as u32)) & 256) as usize;
                    let g1 = IQ3S_GRID[g1_idx] as u64;
                    let g2 = IQ3S_GRID[g2_idx] as u64;
                    let sb = signs[signs_off + l];
                    let wo = b * IQ3S_QK + outoff;
                    // g1 → elems 0..3 (sign_off 0), g2 → elems 4..7 (sign_off 4).
                    for k in 0..4usize {
                        let gv = ((g1 >> (8 * k)) & 0xFF) as i8;
                        weights[wo + k] = if sb & KMASK_IQ2XS[k] != 0 {
                            gv.wrapping_neg()
                        } else {
                            gv
                        };
                    }
                    for k in 0..4usize {
                        let gv = ((g2 >> (8 * k)) & 0xFF) as i8;
                        weights[wo + 4 + k] = if sb & KMASK_IQ2XS[k + 4] != 0 {
                            gv.wrapping_neg()
                        } else {
                            gv
                        };
                    }
                    dls[b * 32 + outoff / 8] = db;
                    outoff += 8;
                }
                qs_off += 8;
                signs_off += 4;
            }
            qh_off += 2;
        }
    }
    (weights, dls)
}

/// `Σ weight·x` for one IQ3_S row against the Q8 activation. Expands the grid-codebook weight row to
/// signed i8 once (`iq3s_expand_row`), then per group of 8 runs an integer dot scaled by the per-32
/// `dl`; the block's `dl·iprod` terms accumulate in an f32 running sum, then ONE multiply by the
/// super-block activation scale `q8.d[b]`. No offset/min/bsum term — grid weights are already signed
/// and zero-centred. Identical accumulation shape to `vec_dot_iq2s`. `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq3s(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ3S_QK,
        0,
        "vec_dot_iq3s: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ3S_QK;
    let (weights, dls) = iq3s_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ3S_QK..b * IQ3S_QK + IQ3S_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ3S_QK + g * 8..b * IQ3S_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * iprod as f32;
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ3_S row against `m` Q8 activations (`out[r]`). Expands the
/// grid-codebook weight row to signed i8 ONCE (`iq3s_expand_row`), then reuses it across all `m`
/// token activations — the amortisation the single-token path can't do. Bit-identical accumulation
/// to `vec_dot_iq3s` (same group order, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq3s_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ3S_QK,
        0,
        "vec_dot_iq3s_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ3S_QK;
    let (weights, dls) = iq3s_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ3S_QK..b * IQ3S_QK + IQ3S_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ3S_QK + g * 8..b * IQ3S_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * iprod as f32;
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}

/// Expand a whole IQ3_XXS weight row (98 bytes / 256 elems per super-block) to signed `i8` codebook
/// weights ONCE, alongside the per-32-element `db` scales — mirrors `dequant_block(DType::Iq3Xxs)`
/// exactly. IQ3_XXS is a GRID-codebook quant like IQ3_S but SIMPLER (no `qh` high bits): each group
/// of 8 weights is TWO 8-bit indices into the 256-entry `IQ3XXS_GRID` (each entry packs 4 signed i8):
/// `g1` fills elements 0..3, `g2` fills 4..7. Signs and the per-32 scale ride together in the
/// `scales_and_signs` `aux32` words: the top nibble (`aux32 >> 28`) is the scale (`db = d*(0.5+s)*0.5`)
/// and each of the four 7-bit fields indexes `KSIGNS_IQ2XS` for a group's sign byte (flipping via
/// `KMASK_IQ2XS`, offset 0 for g1's four elems, 4 for g2's — the two-half split of `apply_signs` in
/// dequant/iquant.rs). The grid gather can't be SIMD-vectorized, so the expansion is scalar and the
/// caller runs the int dot against the Q8 activation, amortising this decode across all `m` tokens.
/// `weights[b*256 + g*8 + k]` and `dls[b*32 + g]` are in the SAME element order the dequant writes
/// (`outoff` progression: ib32 0..8 → l 0..4, 8 elems each); `dls[g]` is the group's `db` (same for
/// the 4 groups-of-8 inside each 32-sub-block). `in_f` must be a multiple of 256.
pub(super) fn iq3xxs_expand_row(row: &[u8], in_f: usize) -> (Vec<i8>, Vec<f32>) {
    use infr_core::iquant_grids::{IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
    let nb = in_f / IQ3XXS_QK;
    let mut weights = vec![0i8; nb * IQ3XXS_QK];
    let mut dls = vec![0f32; nb * 32];
    for b in 0..nb {
        let blk = &row[b * IQ3XXS_BYTES..b * IQ3XXS_BYTES + IQ3XXS_BYTES];
        let d = rdf16(&blk[IQ3XXS_D..IQ3XXS_D + 2]);
        let qs = &blk[2..66]; // 64 bytes: grid indices (two per group of 8)
        let sas = &blk[66..IQ3XXS_BYTES]; // 32 bytes: scales-and-signs (8 × u32)
        let mut outoff = 0usize; // element offset within block (0..256)
        let mut qs_off = 0usize;
        for ib32 in 0..8usize {
            let aux32 = u32::from_le_bytes(
                sas[4 * ib32..4 * ib32 + 4]
                    .try_into()
                    .expect("the slice has the array's length"),
            );
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4usize {
                let sign_idx = ((aux32 >> (7 * l)) & 127) as usize;
                let sb = KSIGNS_IQ2XS[sign_idx];
                let g1 = IQ3XXS_GRID[qs[qs_off + 2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[qs[qs_off + 2 * l + 1] as usize] as u64;
                let wo = b * IQ3XXS_QK + outoff;
                // g1 → elems 0..3 (sign_off 0), g2 → elems 4..7 (sign_off 4).
                for k in 0..4usize {
                    let gv = ((g1 >> (8 * k)) & 0xFF) as i8;
                    weights[wo + k] = if sb & KMASK_IQ2XS[k] != 0 {
                        gv.wrapping_neg()
                    } else {
                        gv
                    };
                }
                for k in 0..4usize {
                    let gv = ((g2 >> (8 * k)) & 0xFF) as i8;
                    weights[wo + 4 + k] = if sb & KMASK_IQ2XS[k + 4] != 0 {
                        gv.wrapping_neg()
                    } else {
                        gv
                    };
                }
                dls[b * 32 + outoff / 8] = db;
                outoff += 8;
            }
            qs_off += 8;
        }
    }
    (weights, dls)
}

/// `Σ weight·x` for one IQ3_XXS row against the Q8 activation. Expands the grid-codebook weight row to
/// signed i8 once (`iq3xxs_expand_row`), then per group of 8 runs an integer dot scaled by the per-32
/// `dl`; the block's `dl·iprod` terms accumulate in an f32 running sum, then ONE multiply by the
/// super-block activation scale `q8.d[b]`. No offset/min/bsum term — grid weights are already signed
/// and zero-centred. Identical accumulation shape to `vec_dot_iq3s`. `in_f` must be a multiple of 256.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq3xxs(row: &[u8], q8: &Q8, in_f: usize) -> f32 {
    debug_assert_eq!(
        in_f % IQ3XXS_QK,
        0,
        "vec_dot_iq3xxs: in_f must be a multiple of 256"
    );
    let nb = in_f / IQ3XXS_QK;
    let (weights, dls) = iq3xxs_expand_row(row, in_f);
    let mut sumf = 0f32;
    for b in 0..nb {
        let q8b = &q8.qs[b * IQ3XXS_QK..b * IQ3XXS_QK + IQ3XXS_QK];
        let mut block_sum = 0f32;
        for g in 0..32usize {
            let w = &weights[b * IQ3XXS_QK + g * 8..b * IQ3XXS_QK + g * 8 + 8];
            let a = &q8b[g * 8..g * 8 + 8];
            let mut iprod = 0i32;
            for k in 0..8usize {
                iprod += w[k] as i32 * a[k] as i32;
            }
            block_sum += dls[b * 32 + g] * iprod as f32;
        }
        sumf += q8.d[b] * block_sum;
    }
    sumf
}

/// Batched `Σ weight·x` for one IQ3_XXS row against `m` Q8 activations (`out[r]`). Expands the
/// grid-codebook weight row to signed i8 ONCE (`iq3xxs_expand_row`), then reuses it across all `m`
/// token activations — the amortisation the single-token path can't do. Bit-identical accumulation
/// to `vec_dot_iq3xxs` (same group order, same f32 epilogue), so batch and single agree to the bit.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn vec_dot_iq3xxs_batch(row: &[u8], q8s: &[Q8], in_f: usize, out: &mut [f32]) {
    debug_assert_eq!(
        in_f % IQ3XXS_QK,
        0,
        "vec_dot_iq3xxs_batch: in_f must be a multiple of 256"
    );
    let m = q8s.len();
    let nb = in_f / IQ3XXS_QK;
    let (weights, dls) = iq3xxs_expand_row(row, in_f);
    for r in 0..m {
        let q8 = &q8s[r];
        let mut sumf = 0f32;
        for b in 0..nb {
            let q8b = &q8.qs[b * IQ3XXS_QK..b * IQ3XXS_QK + IQ3XXS_QK];
            let mut block_sum = 0f32;
            for g in 0..32usize {
                let w = &weights[b * IQ3XXS_QK + g * 8..b * IQ3XXS_QK + g * 8 + 8];
                let a = &q8b[g * 8..g * 8 + 8];
                let mut iprod = 0i32;
                for k in 0..8usize {
                    iprod += w[k] as i32 * a[k] as i32;
                }
                block_sum += dls[b * 32 + g] * iprod as f32;
            }
            sumf += q8.d[b] * block_sum;
        }
        out[r] = sumf;
    }
}
