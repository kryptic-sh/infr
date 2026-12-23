//! The recorder's prefill attention choosers: the flash and non-flash builds and the tiles they
//! fit in shared memory. They record nothing.

use super::*;

/// Shared memory a `bm`-row coopmat flash prefill tile needs: the default builds' bound
/// ([`crate::FLASH_SHARED_PER_ROW`] a row), or the `-DSTAGE` builds' 908 a row plus their slab.
pub(crate) fn flash_tile_shared_bytes(bm: u32, staged: bool) -> u32 {
    if staged {
        908 * bm + FLASH_STAGE_SLAB_BYTES
    } else {
        bm * crate::FLASH_SHARED_PER_ROW
    }
}

/// Shared memory a `bm`-row `attn_flash_own` tile needs ([`crate::FLASH_OWN_SHARED_PER_ROW`] a
/// row): the loop-carried O accumulators hold no `Os` slab.
pub(crate) fn flash_own_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_SHARED_PER_ROW
}

/// Shared memory a `br`-row register-O flash tile (`attn_flash_reg`) needs.
pub(crate) fn flash_reg_tile_shared_bytes(br: u32) -> u32 {
    br * crate::FLASH_REG_SHARED_PER_ROW
}

/// The query-row tile `attention_prefill_flash` takes for `n` rows on a device with `shared`
/// bytes of shared memory: 16 for small `attn_flash_own` (`row_own`) prefills (`n <= 16`), 64
/// where the 64-row tile fits, the rows fill it and `attn_flash.force_bm32` is off, else 32 (with
/// no check that 32 fits: docs/backlog.md B-FLASH-STAGE-32K). `row_own` is the `attn_flash_own`
/// build's smaller tile (no `Os` slab, and the only unfolded family with a 16-row build).
pub(crate) fn flash_bm(shared: u32, n: usize, force_bm32: bool, row_own: bool) -> u32 {
    if row_own && n <= 16 {
        return 16;
    }
    let need = if row_own {
        flash_own_tile_shared_bytes(64)
    } else {
        flash_tile_shared_bytes(64, false)
    };
    if !force_bm32 && shared >= need && n >= 64 {
        64
    } else {
        32
    }
}

/// Shared memory a `bm`-row GQA-folded `attn_flash_own` tile needs
/// ([`crate::FLASH_OWN_FOLD_SHARED_PER_ROW`] a row): identical to the unfolded accumulator-O
/// build because Q is staged through `Ps` in `BN`-column passes before the KV loop.
pub(crate) fn flash_fold_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_FOLD_SHARED_PER_ROW
}

/// The GQA-folded flash prefill's tile and split count for a prefill of `rows` query rows over
/// `nh`/`nkv` heads at `kv_len` keys, on a device with `shared` bytes of shared memory and
/// `compute_units` compute units (0 = unknown), or `None` where the fold does not apply: the
/// switch off, 64+ rows (a full unfolded tile already), a span under the flash floor, a head
/// group the tile cannot hold, insufficient shared memory, or a grid too small to cover the device
/// even at the fold's split ceiling.
///
/// The tile is the build the folded rows fill: `rows * g` (with `g = nh/nkv`) reaching 64 takes
/// the 64-row build unless `attn_flash.force_bm32` or the shared-memory limit holds it to 32;
/// 32 and 8+ folded rows take the 32- and 16-row builds when they fit shared memory. The split
/// count comes from [`crate::tuning::AttnSplit::fold_count`], because the fold shrinks the plain
/// grid to one workgroup a (query tile, KV head).
pub(crate) fn flash_fold_plan(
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
    let bm =
        if folded >= 64 && !tuning.flash_force_bm32 && shared >= flash_fold_tile_shared_bytes(64) {
            64
        } else if folded >= 32 && shared >= flash_fold_tile_shared_bytes(32) {
            32
        } else if folded >= 8 && shared >= flash_fold_tile_shared_bytes(16) {
            16
        } else {
            return None;
        };
    if g > bm as usize || !(bm as usize).is_multiple_of(g) {
        return None;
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
    if compute_units > 0 && base_wg * n_splits < compute_units {
        return None;
    }
    Some((bm, n_splits))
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
pub(crate) fn flash_kernel_name(t: &crate::tuning::Tuning, plain: &'static str) -> &'static str {
    flash_kernel(t, (plain, &[])).0
}

/// Whether the hd=128 coopmat flash prefill may take the register-tiled warp builds: the tuning
/// parameter `attn_flash.warp`. The adapter's fold plan (which sizes the partials scratch) and the
/// recorder's build pick both read it, so the two cannot disagree.
pub(crate) fn flash_warp_on(t: &crate::tuning::Tuning) -> bool {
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
pub(crate) fn flash_routed_build(
    intended: &str,
    shared: u32,
    n: usize,
    force_bm32: bool,
) -> String {
    if let Some(plain) = intended.strip_suffix("_fa") {
        format!("{}_fa", flash_routed_build(plain, shared, n, force_bm32))
    } else if intended == "attn_flash_sg" {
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
pub(crate) fn flash_reg_br(shared: u32) -> u32 {
    if shared >= flash_reg_tile_shared_bytes(128) {
        128
    } else {
        64
    }
}
