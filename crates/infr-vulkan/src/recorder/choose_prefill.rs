//! The recorder's prefill attention choosers: the flash and non-flash builds and the tiles they
//! fit in shared memory. They record nothing.

use super::*;

/// Shared memory a `bm`-row coopmat flash prefill tile needs: the default builds' bound
/// ([`crate::FLASH_SHARED_PER_ROW`] = 972 B a row → 31,104 B at `BM=32`, 62,208 B at `BM=64`), or
/// the `-DSTAGE` / `-DDEQUANT` builds' 908 B a row plus their 4,096 B `KVstg` slab (33,152 B at
/// `BM=32`, 62,208 B at `BM=64`).
pub const fn flash_tile_shared_bytes(bm: u32, staged: bool) -> u32 {
    if staged {
        FLASH_STAGE_SHARED_PER_ROW * bm + FLASH_STAGE_SLAB_BYTES
    } else {
        bm * crate::FLASH_SHARED_PER_ROW
    }
}

/// Whether a `bm`-row coopmat flash prefill tile (unstaged or `-DSTAGE`/`-DDEQUANT`) fits in
/// `max_shared` bytes of shared memory.
pub const fn flash_tile_fits(max_shared: u32, bm: u32, staged: bool) -> bool {
    max_shared >= flash_tile_shared_bytes(bm, staged)
}

/// Minimum shared memory (bytes) required by the default coopmat flash prefill path (the smallest
/// unstaged tile, `BM = 32`: `32 * FLASH_SHARED_PER_ROW = 31_104` B). Devices below this skip
/// coopmat flash prefill at the adapter gate.
pub const fn flash_min_shared_bytes() -> u32 {
    flash_tile_shared_bytes(32, false)
}

/// Effective staging mode for a device with `max_shared` bytes of shared memory:
/// - `FlashStage::Off` stays `Off`.
/// - `FlashStage::Stage` (f16 K/V) falls back to `Off` when even the 32-row staged tile
///   (33,152 B) exceeds `max_shared` and the unstaged 32-row tile (31,104 B) fits.
/// - `FlashStage::Dequant(_)` stays as-is here because its K/V buffers are quantized blocks
///   (falling back to `Off` requires the adapter's f16 dequant prepass, which `flash_dequant_fmt`
///   gates on `flash_tile_fits(max_shared, 32, true)`); a direct recorder call whose staged tile
///   does not fit fails cleanly in `attention_prefill_flash`.
pub const fn resolve_flash_stage(max_shared: u32, stage: FlashStage) -> FlashStage {
    match stage {
        FlashStage::Stage
            if !flash_tile_fits(max_shared, 32, true) && flash_tile_fits(max_shared, 32, false) =>
        {
            FlashStage::Off
        }
        other => other,
    }
}

/// Shared memory a `bm`-row `attn_flash_own` tile needs ([`crate::FLASH_OWN_SHARED_PER_ROW`] a
/// row): the loop-carried O accumulators hold no `Os` slab.
pub const fn flash_own_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_SHARED_PER_ROW
}

/// The query-row tile of the hd=256 coopmat flash build (`attn_flash_own_bm16_hd256`).
pub const FLASH_HD256_BM: u32 = 16;

/// Shared memory the hd=256 coopmat flash tile needs: the same
/// [`crate::FLASH_OWN_SHARED_PER_ROW`] a row as `attn_flash_own` (`HD` splits across the same two
/// column bands, `WARPS_N = 2`), so `BM = 16` holds 9,408 B and fits every 32 KiB device while
/// the hd<=128 shared-O builds keep their `Os` slab.
pub const fn flash_hd256_tile_shared_bytes() -> u32 {
    flash_own_tile_shared_bytes(FLASH_HD256_BM)
}

/// Shared memory the hd=256 dequant-in-flash tile (`attn_flash_own_bm16_hd256_deq_*`) needs:
/// `attn_flash_own`'s `BM = 16` tile without its per-subgroup `Vt` slab (`BM * 64` B) plus the
/// 4,096 B `KVstg` staging slab (`16 * 524 + 4096 = 12,480` B — fits every 32 KiB device).
pub const fn flash_hd256_deq_shared_bytes() -> u32 {
    FLASH_HD256_BM * (crate::FLASH_OWN_SHARED_PER_ROW - 64) + FLASH_STAGE_SLAB_BYTES
}

/// Shared memory a `br`-row register-O flash tile (`attn_flash_reg`) needs.
pub fn flash_reg_tile_shared_bytes(br: u32) -> u32 {
    br * crate::FLASH_REG_SHARED_PER_ROW
}

/// The query-row tile `attention_prefill_flash` takes for `n` rows at head dim `hd` on a device
/// with `shared` bytes of shared memory, or `None` when no tile for the chosen family fits
/// `shared` (or `hd` has no tile):
/// - `hd == 256`: always 16 for the dedicated `attn_flash_own_bm16_hd256` builds — unstaged needs
///   `flash_hd256_tile_shared_bytes()` (9,408 B), and staged dequant-in-flash (`-DSTAGE -DDEQUANT`)
///   needs `flash_hd256_deq_shared_bytes()` (12,480 B).
/// - `row_own` (`attn_flash_own`, unstaged): 16 for `n <= 16` (9,408 B), 64 for `n >= 64` when
///   `!force_bm32` and 37,632 B fits, else 32 if 18,816 B fits.
/// - `staged` (`-DSTAGE` / `-DDEQUANT`): 64 for `n >= 64` when `!force_bm32` and 62,208 B fits,
///   else 32 if 33,152 B fits (rejects 32 KB devices).
/// - Default unstaged (`attn_flash` / `attn_flash_partial` / `attn_flash_warp`): 64 for `n >= 64`
///   when `!force_bm32` and 62,208 B fits, else 32 if 31,104 B fits.
pub fn flash_bm_checked(
    hd: usize,
    shared: u32,
    n: usize,
    force_bm32: bool,
    row_own: bool,
    staged: bool,
) -> Option<u32> {
    if hd == crate::recorder::ATTN_FLASH_HD256_MAX_HD {
        let need = if staged {
            flash_hd256_deq_shared_bytes()
        } else {
            flash_hd256_tile_shared_bytes()
        };
        return (shared >= need).then_some(FLASH_HD256_BM);
    }
    if hd > crate::recorder::ATTN_FLASH_MAX_HD {
        return None;
    }
    if row_own && !staged {
        if n <= 16 {
            return (shared >= flash_own_tile_shared_bytes(16)).then_some(16);
        }
        if !force_bm32 && n >= 64 && shared >= flash_own_tile_shared_bytes(64) {
            return Some(64);
        }
        return (shared >= flash_own_tile_shared_bytes(32)).then_some(32);
    }
    if !force_bm32 && n >= 64 && flash_tile_fits(shared, 64, staged) {
        Some(64)
    } else if flash_tile_fits(shared, 32, staged) {
        Some(32)
    } else {
        None
    }
}

/// The unstaged query-row tile height for `n` rows on a device with `shared` bytes of shared
/// memory: 16 for small `attn_flash_own` (`row_own`) prefills (`n <= 16`), 64 where the 64-row
/// tile fits, the rows fill it and `attn_flash.force_bm32` is off, else 32. `row_own` is the
/// `attn_flash_own` build's smaller tile (no `Os` slab, and the only unfolded family with a
/// 16-row build). For staged/dequant builds and explicit shared-memory refusal, use
/// [`flash_bm_checked`].
#[cfg(test)]
pub fn flash_bm(shared: u32, n: usize, force_bm32: bool, row_own: bool) -> u32 {
    flash_bm_checked(128, shared, n, force_bm32, row_own, false).unwrap_or(if row_own && n <= 16 {
        16
    } else {
        32
    })
}

/// Shared memory a `bm`-row GQA-folded `attn_flash_own` tile needs
/// ([`crate::FLASH_OWN_FOLD_SHARED_PER_ROW`] a row): identical to the unfolded accumulator-O
/// build because Q is staged through `Ps` in `BN`-column passes before the KV loop.
pub fn flash_fold_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_FOLD_SHARED_PER_ROW
}

/// The GQA-folded flash prefill's tile and split count for a prefill of `rows` query rows over
/// `nh`/`nkv` heads at `kv_len` keys, on a device with `shared` bytes of shared memory and
/// `compute_units` compute units (0 = unknown), or `None` where the fold does not apply: the
/// switch off, 64+ rows (a full unfolded tile already), a span under the flash floor, a head
/// group the tile cannot hold, insufficient shared memory, or a grid too small to cover the device
/// even at the fold's split ceiling.
///
/// The tile is the largest build (`64`, `32`, or `16`) that the folded rows `rows * g` (with
/// `g = nh/nkv`) fill, that fits shared memory (and obeys `attn_flash.force_bm32`), whose head
/// group divides it, and whose folded grid can cover `compute_units` under the fold's split
/// ceiling: when `bm = 64` shrinks the grid too far on a high-GQA / low-`nkv` layer, the pick
/// steps down to `bm = 32` or `bm = 16` so the folded grid fills the device instead of declining.
/// The split count comes from [`crate::tuning::AttnSplit::fold_count`], because the fold shrinks
/// the plain grid to one workgroup a (query tile, KV head).
pub fn flash_fold_plan(
    tuning: &crate::tuning::Tuning,
    shared: u32,
    compute_units: u32,
    rows: usize,
    nh: usize,
    nkv: usize,
    kv_len: usize,
) -> Option<(u32, u32)> {
    if !tuning.flash_gqa_fold
        || !(2..64).contains(&rows)
        || kv_len < tuning.flash_min_kv_deep
        || nkv == 0
    {
        return None;
    }
    let g = nh.checked_div(nkv)?;
    // A tile row alternates heads of one token only when the group divides the tile; and a
    // single-head group has nothing to fold.
    if g < 2 || !nh.is_multiple_of(nkv) {
        return None;
    }
    let folded = rows.checked_mul(g)?;
    for (bm, min_folded) in [(64u32, 64usize), (32, 32), (16, 8)] {
        if folded < min_folded
            || (bm == 64 && tuning.flash_force_bm32)
            || shared < flash_fold_tile_shared_bytes(bm)
            || g > bm as usize
            || !(bm as usize).is_multiple_of(g)
        {
            continue;
        }
        let tpt = bm / g as u32;
        let base_wg = (rows as u32).div_ceil(tpt) * nkv as u32;
        let n_splits = tuning.flash.fold_count(
            base_wg,
            kv_len as u32,
            compute_units,
            tuning.flash_fold_max_splits,
            tuning.flash_fold_kv_per_split,
        );
        if compute_units == 0 || base_wg.saturating_mul(n_splits) >= compute_units {
            return Some((bm, n_splits));
        }
    }
    None
}

/// The flash prefill partial `attention_prefill_flash` dispatches for the plain build `plain`: its
/// `attn_flash.fresh_acc` twin where that switch is on and the build has one, else `plain`.
pub(super) fn flash_kernel(
    t: &crate::tuning::Tuning,
    plain: (&'static str, &'static [u32]),
) -> (&'static str, &'static [u32]) {
    if t.flash_fresh_acc {
        crate::kernels::attn_flash_fresh_acc_spv(plain.0).unwrap_or(plain)
    } else {
        plain
    }
}

/// The name [`flash_kernel`] gives the plain build `plain`.
#[cfg(test)]
pub fn flash_kernel_name(t: &crate::tuning::Tuning, plain: &'static str) -> &'static str {
    flash_kernel(t, (plain, &[])).0
}

/// Whether the hd=128 coopmat flash prefill may take the register-tiled warp builds: the tuning
/// parameter `attn_flash.warp`. The adapter's fold plan (which sizes the partials scratch) and the
/// recorder's build pick both read it, so the two cannot disagree.
pub fn flash_warp_on(t: &crate::tuning::Tuning) -> bool {
    t.flash_warp
}

/// The non-flash coopmat attention prefill's Q·Kᵀ build: the 8-warp BN=256 `attn_qk_warp` under
/// `attn_nonfa.qk_warp`, else the 4-warp `attn_qk`.
pub(super) fn nonfa_qk_warp(t: &crate::tuning::Tuning) -> bool {
    t.nonfa_qk_warp
}

/// The non-flash coopmat attention prefill's P·V build: the 8-warp BN=128 `attn_pv_warp` at a
/// head dim that is a multiple of 128 under `attn_nonfa.pv_warp`, else the 4-warp `attn_pv`,
/// which also takes every other head dim.
pub(super) fn nonfa_pv_warp(t: &crate::tuning::Tuning, hd: u32) -> bool {
    hd.is_multiple_of(128) && t.nonfa_pv_warp
}

/// The build `attention_prefill_flash{,_reg}` routes `intended` to for `n` rows on a device
/// with `shared` bytes of shared memory and `attn_flash.force_bm32` at `force_bm32`, by the
/// recorder's own tile picks ([`flash_bm`], [`flash_reg_br`]). `intended` names the build on
/// a 64 KB device; a `_br64` register-O name is a forced tile and kept.
#[cfg(test)]
pub fn flash_routed_build(intended: &str, shared: u32, n: usize, force_bm32: bool) -> String {
    if let Some(plain) = intended.strip_suffix("_fa") {
        format!("{}_fa", flash_routed_build(plain, shared, n, force_bm32))
    } else if intended.ends_with("_hd256") {
        // The hd=256 build exists only at BM=16, whatever the shared limit.
        intended.to_string()
    } else if intended == "attn_flash_sg" || intended == "attn_flash_sg_hd64" {
        intended.to_string()
    } else if let Some(rest) = intended.strip_prefix("attn_flash_reg") {
        if rest.starts_with("_br64") || flash_reg_br(shared) == 128 {
            intended.to_string()
        } else {
            format!("attn_flash_reg_br64{rest}")
        }
    } else {
        let base = intended.replace("_bm32", "").replace("_bm16", "");
        let row_own = base.starts_with("attn_flash_own");
        match flash_bm(shared, n, force_bm32, row_own) {
            64 => base,
            16 => format!("{base}_bm16"),
            _ => {
                if let Some(stem) = base.strip_suffix("_bda") {
                    format!("{stem}_bm32_bda")
                } else {
                    format!("{base}_bm32")
                }
            }
        }
    }
}

/// The query-row tile `attention_prefill_flash_reg` takes on a device with `shared` bytes of
/// shared memory: 128 where it fits, else 64 (with no check that 64 fits).
pub fn flash_reg_br(shared: u32) -> u32 {
    if shared >= flash_reg_tile_shared_bytes(128) {
        128
    } else {
        64
    }
}
