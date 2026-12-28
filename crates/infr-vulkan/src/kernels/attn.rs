//! The attention kernels: flash, the no-combine prefill, MLA, the rows-batched and decode
//! partials, and what chooses among them.

use super::*;
use crate::tuning::ladder::{Ladder, Schedule};

/// SPIR-V for the non-coopmat shared-memory fma flash-attention prefill (the "nc_fa" tier, see
/// `attn_nc_fa.comp`): fused QK^T → online softmax → PV for devices without a usable f16 coopmat
/// (adapter/lower/attention/route.rs `nc_fa_ok`). One build per head-dim ceiling, each in two P·V
/// loop shapes: `pv_unroll8` (`attn_nc_fa.pv_unroll8`) takes the loop unrolled `PV_UNROLL` keys at
/// a time, else the `-DPV_FULL_UNROLL` twin whose plain loop the driver may unroll whole.
/// `gqa_heads` is the heads of one kv group a workgroup takes (`attn_nc_fa.gqa_heads`, already
/// narrowed by [`attn_gqa_heads`]): 1 is the one-head build, 2 and 4 the `-DGQA_G` `_g2`/`_g4`
/// twins. `rows` is the row tile (`attn_nc_fa.rows`, already narrowed by [`attn_nc_fa_rows`]): 64
/// takes the `-DROWS64` `_r64` twin of a GQA build of hd <= 256, which only exists there. Returns
/// the smallest head build that fits `hd` as `(kernel_cache_name, spv, BM row tile)`, where a
/// workgroup covers BM / `gqa_heads` query rows of each of its heads; `None` for hd > 512, a
/// `gqa_heads` other than 1, 2 or 4, or a `rows` of 64 without such a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_nc_fa_spv(
    hd: usize,
    pv_unroll8: bool,
    gqa_heads: usize,
    rows: usize,
) -> Option<(&'static str, &'static [u32], usize)> {
    macro_rules! spv {
        ($name:literal, $bm:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice(), $bm)
        }};
    }
    Some(match (hd, pv_unroll8, gqa_heads, rows) {
        (..=128, true, 2, 64) => spv!("attn_nc_fa_hd128_g2_r64", 64),
        (..=128, false, 2, 64) => spv!("attn_nc_fa_hd128_pvfull_g2_r64", 64),
        (..=256, true, 2, 64) => spv!("attn_nc_fa_hd256_g2_r64", 64),
        (..=256, false, 2, 64) => spv!("attn_nc_fa_hd256_pvfull_g2_r64", 64),
        (..=128, true, 4, 64) => spv!("attn_nc_fa_hd128_g4_r64", 64),
        (..=128, false, 4, 64) => spv!("attn_nc_fa_hd128_pvfull_g4_r64", 64),
        (..=256, true, 4, 64) => spv!("attn_nc_fa_hd256_g4_r64", 64),
        (..=256, false, 4, 64) => spv!("attn_nc_fa_hd256_pvfull_g4_r64", 64),
        (_, _, _, 64) => return None,
        (..=128, true, 1, _) => spv!("attn_nc_fa_hd128", 32),
        (..=128, false, 1, _) => spv!("attn_nc_fa_hd128_pvfull", 32),
        (..=256, true, 1, _) => spv!("attn_nc_fa_hd256", 32),
        (..=256, false, 1, _) => spv!("attn_nc_fa_hd256_pvfull", 32),
        (..=512, true, 1, _) => spv!("attn_nc_fa_hd512", 16),
        (..=512, false, 1, _) => spv!("attn_nc_fa_hd512_pvfull", 16),
        (..=128, true, 2, _) => spv!("attn_nc_fa_hd128_g2", 32),
        (..=128, false, 2, _) => spv!("attn_nc_fa_hd128_pvfull_g2", 32),
        (..=256, true, 2, _) => spv!("attn_nc_fa_hd256_g2", 32),
        (..=256, false, 2, _) => spv!("attn_nc_fa_hd256_pvfull_g2", 32),
        (..=512, true, 2, _) => spv!("attn_nc_fa_hd512_g2", 16),
        (..=512, false, 2, _) => spv!("attn_nc_fa_hd512_pvfull_g2", 16),
        (..=128, true, 4, _) => spv!("attn_nc_fa_hd128_g4", 32),
        (..=128, false, 4, _) => spv!("attn_nc_fa_hd128_pvfull_g4", 32),
        (..=256, true, 4, _) => spv!("attn_nc_fa_hd256_g4", 32),
        (..=256, false, 4, _) => spv!("attn_nc_fa_hd256_pvfull_g4", 32),
        (..=512, true, 4, _) => spv!("attn_nc_fa_hd512_g4", 16),
        (..=512, false, 4, _) => spv!("attn_nc_fa_hd512_pvfull_g4", 16),
        _ => return None,
    })
}
/// SPIR-V for the 576/512 latent-attention non-coopmat flash builds (`attn_nc_fa.comp` with
/// `-DUNEQUAL_KV -DHD_K_MAX=576u -DHD_V_MAX=512u -DV_STRIDE_MAX=576u`). Returns `(name, spv,
/// BM = 16)`. `sinks` always takes the one-head `-DSINKS` build; otherwise `gqa_heads` (1, 2, or
/// 4) picks the matching `-DGQA_G` build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_nc_fa_hd576_512_spv(
    gqa_heads: usize,
    sinks: bool,
) -> (&'static str, &'static [u32], usize) {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice(), 16)
        }};
    }
    if sinks {
        return spv!("attn_nc_fa_hd576_512_sinks");
    }
    match gqa_heads {
        4 => spv!("attn_nc_fa_hd576_512_g4"),
        2 => spv!("attn_nc_fa_hd576_512_g2"),
        _ => spv!("attn_nc_fa_hd576_512"),
    }
}

/// Shared memory, in bytes, of the 576/512 `attn_nc_fa` builds (`BM=16`, `Q_ONCE` off, `QS_PITCH =
/// QP4 = 9`, `SM_T = 16`): `15,936` B, fitting every 32 KiB Vulkan device.
pub const MLA_NC_FA_SHARED_BYTES: u32 = nc_fa_shared_bytes(16, 576, false) as u32;

/// SPIR-V for the `-DSINKS` build of `attn_nc_fa` (one-head tile, `pv_unroll8 = true`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_nc_fa_sinks_spv(hd: usize) -> Option<(&'static str, &'static [u32], usize)> {
    macro_rules! spv {
        ($name:literal, $bm:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice(), $bm)
        }};
    }
    Some(match hd {
        ..=128 => spv!("attn_nc_fa_hd128_sinks", 32),
        129..=256 => spv!("attn_nc_fa_hd256_sinks", 32),
        257..=512 => spv!("attn_nc_fa_hd512_sinks", 16),
        _ => return None,
    })
}

/// SPIR-V for the `-DBIDIR` build of `attn_nc_fa` (bidirectional Canvas / SWA / ALiBi,
/// one-head tile, `pv_unroll8 = true`). `tiled` (from [`attn_nc_fa_bidir_tiled`]) takes the
/// wider Canvas tile where one is built: `_r32` (32 rows) over hd 257..=512; `hd` up to 256 has
/// no tiled build (a 64-row hd=256 tile loses, see `attn_nc_fa.canvas_tile`) and always takes its
/// base tile. Returns `(kernel_cache_name, spv, BM row tile)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_nc_fa_bidir_spv(
    hd: usize,
    tiled: bool,
) -> Option<(&'static str, &'static [u32], usize)> {
    macro_rules! spv {
        ($name:literal, $bm:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice(), $bm)
        }};
    }
    Some(match (hd, tiled) {
        (257..=512, true) => spv!("attn_nc_fa_bidir_hd512_r32", 32),
        (..=128, _) => spv!("attn_nc_fa_bidir_hd128", 32),
        (129..=256, _) => spv!("attn_nc_fa_bidir_hd256", 32),
        (257..=512, false) => spv!("attn_nc_fa_bidir_hd512", 16),
        _ => return None,
    })
}

/// The 8x8x16 cooperative-matrix flash prefill (`attn_flash_cm8.comp`) for head dim `hd` with
/// `gqa_heads` heads of one kv group a workgroup, as `(kernel_cache_name, spv, query rows a
/// workgroup holds over all its heads)`; `None` for any head dim but 128 and 256, or a
/// `gqa_heads` other than 1, 2 or 4.
pub fn attn_flash_cm8_spv(
    hd: usize,
    gqa_heads: usize,
) -> Option<(&'static str, &'static [u32], usize)> {
    Some(match (hd, gqa_heads) {
        (128, 1) => ("attn_flash_cm8_hd128", attn_flash_cm8_hd128_spv(), 64),
        (128, 2) => ("attn_flash_cm8_hd128_g2", attn_flash_cm8_hd128_g2_spv(), 64),
        (128, 4) => ("attn_flash_cm8_hd128_g4", attn_flash_cm8_hd128_g4_spv(), 64),
        (256, 1) => ("attn_flash_cm8_hd256", attn_flash_cm8_hd256_spv(), 32),
        (256, 2) => ("attn_flash_cm8_hd256_g2", attn_flash_cm8_hd256_g2_spv(), 32),
        (256, 4) => ("attn_flash_cm8_hd256_g4", attn_flash_cm8_hd256_g4_spv(), 32),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the `attn_flash_cm8` builds of head dim `hd`: the query tile (`Qs`),
/// the f16 K/V block (`KVs`), the probabilities (`Ps`), the softmax partials (`redm`, `reds`) and
/// the per-row state (`rowv`). `None` for a head dim [`attn_flash_cm8_spv`] has no build for, whose
/// own test reads the sizes back out of the SPIR-V.
pub const fn flash_cm8_shared_bytes(hd: usize) -> Option<u32> {
    const UVEC4: usize = 4 * std::mem::size_of::<u32>(); // 8 f16 values
    const F32: usize = std::mem::size_of::<f32>();
    // Tile rows, keys a block, dims a staged chunk (the shader's `BM`, `BN` and `C`).
    let (bm, bn, c) = match hd {
        128 => (64, 32, 128),
        256 => (32, 64, 64),
        _ => return None,
    };
    // The shader derives its `PARTS` from the subgroups; its `parts_guard` holds the two equal.
    let parts = bn / 8;
    let tiles = (bm * hd / 8 + bn * c / 8 + bm * bn / 8) * UVEC4;
    Some((tiles + (2 * bm * parts + bm) * F32) as u32)
}

/// Whether `attn_flash_cm8` has a build for head dim `hd` and a device with `max_shared` bytes of
/// shared memory can run it. Where it cannot, `attn_nc_fa` takes the prefill.
pub fn flash_cm8_admits(hd: usize, max_shared: u32) -> bool {
    flash_cm8_shared_bytes(hd).is_some_and(|need| max_shared >= need)
}

/// Shared memory, in bytes, of the tiled bidirectional `attn_nc_fa_bidir_hd512_r32` build
/// (`BM=32`, no `Q_ONCE`): within the 32 KiB every Vulkan device guarantees.
pub const NC_FA_BIDIR_R32_SHARED_BYTES: u32 = nc_fa_shared_bytes(32, 512, false) as u32;

/// Whether a bidirectional `attn_nc_fa` launch takes the wider Canvas tile build
/// ([`attn_nc_fa_bidir_spv`]'s `tiled`): the host asks for it (`want`, the tuning's
/// `attn_nc_fa.canvas_tile`), the mask is Canvas (`canvas`), a tiled build exists for `hd`
/// (257..=512), the launch has a whole tiled tile's rows (`rows`), and the device's shared
/// memory (`max_shared`) holds the build. The Canvas mask gives every row the same key range, so
/// the tile's rows share one staged K/V stream and fold at the same blocks as the base tile;
/// other bidirectional masks keep the base tile.
pub fn attn_nc_fa_bidir_tiled(
    want: bool,
    canvas: bool,
    hd: usize,
    rows: usize,
    max_shared: u32,
) -> bool {
    if !(257..=512).contains(&hd) {
        return false;
    }
    want && canvas && rows >= 32 && max_shared >= NC_FA_BIDIR_R32_SHARED_BYTES
}

/// Shared memory, in bytes, of the `attn_nc_fa` build with a `bm`-row tile, head-dim ceiling
/// `hd_max` and `q_once` (the shader's `Q_ONCE`, which stages the whole query tile instead of
/// a `KC`-dim chunk per block): the query tile, the f16 K/V block (`KVs`), the score tile
/// (`Ss`), the softmax partials (`redm`, `reds`) and the per-row state (`mrow`, `lrow`, `corr`).
/// `nc_fa_rows64_shared_matches_shader` reads the declarations back out of the shader.
pub(super) const fn nc_fa_shared_bytes(bm: usize, hd_max: usize, q_once: bool) -> usize {
    const BN: usize = 64;
    const UVEC2: usize = 2 * std::mem::size_of::<u32>(); // 4 f16 values
    const QP4: usize = 32 / 4 + 1; // `QP4` of attn_nc_fa.comp: KC / 4 + 1
    const VP4: usize = 64 / 4; // `VP4`: VC / 4
    const SP: usize = BN + 4; // `SP`

    // `Q_ONCE`, and so `QS_PITCH`, of attn_nc_fa.comp.
    let qs = if q_once { hd_max / 4 } else { QP4 };
    // `BM_ONE`, and `SM_T`: THREADS / BM_ONE.
    let sm_t = 256 / if hd_max > 256 { 16 } else { 32 };
    (bm * qs + BN * VP4) * UVEC2 + (bm * SP + 2 * bm * sm_t + 3 * bm) * std::mem::size_of::<f32>()
}

/// Shared memory, in bytes, of the largest `-DROWS64` `attn_nc_fa` build (hd<=128 and hd<=256, the
/// only head dims it is built for). A device whose `maxComputeSharedMemorySize` is below it cannot
/// build them.
pub const NC_FA_ROWS64_SHARED_BYTES: u32 = {
    let (a, b) = (
        nc_fa_shared_bytes(64, 128, true),
        nc_fa_shared_bytes(64, 256, false),
    );
    (if a > b { a } else { b }) as u32
};

/// The row tile (`attn_nc_fa.rows`) a layer takes when the parameter asks for `want`: 64 only for
/// a GQA tile (`gqa_heads` after [`attn_gqa_heads`] is 2 or 4) of head dim at most 256 on a device
/// whose `max_shared` covers [`NC_FA_ROWS64_SHARED_BYTES`], else 32. A one-head 64-row tile would
/// span two one-head tiles' window bases, and the hd=512 build keeps its 16-row tile.
pub fn attn_nc_fa_rows(want: usize, gqa_heads: usize, hd: usize, max_shared: u32) -> usize {
    if want >= 64 && gqa_heads >= 2 && hd <= 256 && max_shared >= NC_FA_ROWS64_SHARED_BYTES {
        64
    } else {
        32
    }
}
/// The query heads an attention workgroup shares (`attn_nc_fa.gqa_heads` for [`attn_nc_fa_spv`],
/// `attn_split.decode_gqa_heads` for [`attn_decode_kernel`]) for a layer of `nh` query heads over
/// `nkv` kv heads when the parameter asks for `want`: the largest of 4, 2 and 1 that is at most
/// `want` and divides the heads per kv head, so a workgroup's heads always read one kv head. MHA
/// (`nh == nkv`) and an odd heads-per-kv count take 1.
pub fn attn_gqa_heads(want: usize, nh: usize, nkv: usize) -> usize {
    let hpk = nh.checked_div(nkv).unwrap_or(1).max(1);
    [4, 2]
        .into_iter()
        .find(|&g| g <= want && hpk.is_multiple_of(g))
        .unwrap_or(1)
}

// Levers 2 & 5 (kv-decode-perf-levers): shmem-staged coopMatLoad prefill variants (opt-in).
const ATTN_FLASH_PARTIAL_STAGE_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_stage.spv"));
const ATTN_FLASH_PARTIAL_STAGE_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_stage_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q4_0.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q4_0_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q4_1.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q4_1_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q5_0.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q5_0_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q5_1.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q5_1_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_iq4_nl.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_iq4_nl_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q8_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q8_0.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q8_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q8_0_bm32.spv"
));
// Loop-carried O, rescale through a per-subgroup scratch (no Os slab).
const ATTN_FLASH_OWN_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own.spv"));
const ATTN_FLASH_OWN_BM32_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_bm32.spv"));
const ATTN_FLASH_OWN_BM16_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_bm16.spv"));
const ATTN_FLASH_OWN_HD256_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_bm16_hd256.spv"));
const ATTN_FLASH_OWN_HD576_512_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd576_512.spv"
));
const ATTN_FLASH_OWN_HD576_512_HFOLD_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd576_512_hfold.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_Q4_0_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_q4_0.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_Q4_1_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_q4_1.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_Q5_0_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_q5_0.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_Q5_1_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_q5_1.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_IQ4_NL_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_iq4_nl.spv"
));
const ATTN_FLASH_OWN_HD256_DEQ_Q8_0_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_bm16_hd256_deq_q8_0.spv"
));
// The GQA fold (a tile row is a (token, query head) pair) over the accumulator-O
// build; off by default behind `attn_flash.gqa_fold`.
const ATTN_FLASH_OWN_FOLD_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold.spv"));
const ATTN_FLASH_OWN_FOLD_BM32_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_bm32.spv"));
const ATTN_FLASH_OWN_FOLD_BM16_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_bm16.spv"));
const ATTN_FLASH_OWN_FOLD_HD64_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_hd64.spv"));
const ATTN_FLASH_OWN_FOLD_BM32_HD64_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_fold_bm32_hd64.spv"
));
const ATTN_FLASH_OWN_FOLD_BM16_HD64_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_fold_bm16_hd64.spv"
));
const ATTN_FLASH_OWN_FOLD_HD256_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_hd256.spv"));
const ATTN_FLASH_OWN_FOLD_BM32_HD256_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_fold_bm32_hd256.spv"
));
const ATTN_FLASH_OWN_FOLD_BM16_HD256_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_own_fold_bm16_hd256.spv"
));
// Lever 2 on the warp kernel: dequant-in-flash builds that keep the register-tiled warp path.
const ATTN_FLASH_WARP_DEQ_Q4_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q4_0.spv"));
const ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q4_0_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q4_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q4_1.spv"));
const ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q4_1_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q5_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q5_0.spv"));
const ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q5_0_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q5_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q5_1.spv"));
const ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q5_1_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_IQ4_NL_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_iq4_nl.spv"));
const ATTN_FLASH_WARP_DEQ_IQ4_NL_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_iq4_nl_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q8_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q8_0.spv"));
const ATTN_FLASH_WARP_DEQ_Q8_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q8_0_bm32.spv"
));
static ATTN_FLASH_PARTIAL_STAGE_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_STAGE_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q8_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q8_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_BM16_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD576_512_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_Q4_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_Q4_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_Q5_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_Q5_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_IQ4_NL_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_HD256_DEQ_Q8_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM16_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_HD64_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM32_HD64_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM16_HD64_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_HD256_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM32_HD256_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM16_HD256_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_IQ4_NL_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_IQ4_NL_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q8_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q8_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
/// Lever 5 (`attn_flash.stage`): f16-staged coopMatLoad build of the flash partial. Stages the K/V
/// tile into a 32-wide `KVstg` shmem slab (reused K→V) and `coopMatLoad`s from shmem. `bm32` picks
/// the small-tile twin.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_partial_stage_spv(bm32: bool) -> (&'static str, &'static [u32]) {
    if bm32 {
        (
            "attn_flash_partial_stage_bm32",
            ATTN_FLASH_PARTIAL_STAGE_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_STAGE_BM32_SPV_BYTES)),
        )
    } else {
        (
            "attn_flash_partial_stage",
            ATTN_FLASH_PARTIAL_STAGE_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_STAGE_SPV_BYTES)),
        )
    }
}
/// Lever 2 (`attn_flash.dequant`): dequant-in-flash build for a quantized KV cache — decodes the
/// GGUF block cache to f16 in the stage (native_decode `dqblk`), skipping the dequant_kv_f16
/// prepass. `None` for a format without a build. `bm32` picks the small-tile twin.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_partial_deq_spv(
    dt: infr_core::DType,
    bm32: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
    let (name, spv): (&'static str, &'static [u32]) = match (dt, bm32) {
        (Q4_0, false) => (
            "attn_flash_partial_deq_q4_0",
            ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV_BYTES)),
        ),
        (Q4_0, true) => (
            "attn_flash_partial_deq_q4_0_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV_BYTES)),
        ),
        (Q4_1, false) => (
            "attn_flash_partial_deq_q4_1",
            ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV_BYTES)),
        ),
        (Q4_1, true) => (
            "attn_flash_partial_deq_q4_1_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV_BYTES)),
        ),
        (Q5_0, false) => (
            "attn_flash_partial_deq_q5_0",
            ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV_BYTES)),
        ),
        (Q5_0, true) => (
            "attn_flash_partial_deq_q5_0_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV_BYTES)),
        ),
        (Q5_1, false) => (
            "attn_flash_partial_deq_q5_1",
            ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV_BYTES)),
        ),
        (Q5_1, true) => (
            "attn_flash_partial_deq_q5_1_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV_BYTES)),
        ),
        (Iq4Nl, false) => (
            "attn_flash_partial_deq_iq4_nl",
            ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_SPV_BYTES)),
        ),
        (Iq4Nl, true) => (
            "attn_flash_partial_deq_iq4_nl_bm32",
            ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_IQ4_NL_BM32_SPV_BYTES)),
        ),
        (Q8_0, false) => (
            "attn_flash_partial_deq_q8_0",
            ATTN_FLASH_PARTIAL_DEQ_Q8_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q8_0_SPV_BYTES)),
        ),
        (Q8_0, true) => (
            "attn_flash_partial_deq_q8_0_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q8_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q8_0_BM32_SPV_BYTES)),
        ),
        _ => return None,
    };
    Some((name, spv))
}
/// The warp flash partial with O in loop-carried accumulators (`attn_flash.row_own`).
/// Same arithmetic and split boundaries as [`attn_flash_warp_spv`], so the output is
/// bit-identical; it holds no `Os` slab. `bm` picks the 16-, 32- or 64-row build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_bm16",
            ATTN_FLASH_OWN_BM16_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_BM16_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_bm32",
            ATTN_FLASH_OWN_BM32_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_BM32_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own",
            ATTN_FLASH_OWN_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// The hd=256 coopmat flash prefill (`attn_flash_own_bm16_hd256`): the accumulator-O build at
/// `BM=16` with `HD_TILE=256` (`attn_flash.row_own`'s arithmetic, hd 256 only). Same split layout
/// and combine as [`attn_flash_own_spv`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_hd256_spv() -> (&'static str, &'static [u32]) {
    (
        "attn_flash_own_bm16_hd256",
        ATTN_FLASH_OWN_HD256_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_SPV_BYTES)),
    )
}
/// The 576/512 latent-attention coopmat flash core (`attn_flash_own_bm16_hd576_512`): `BM=16`,
/// `WARPS_N=4`, key width 576, value/output width 512 read at row stride 576 from the shared
/// latent KV cache, split over keys with `attn_flash_combine`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_hd576_512_spv() -> (&'static str, &'static [u32]) {
    (
        "attn_flash_own_bm16_hd576_512",
        ATTN_FLASH_OWN_HD576_512_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_HD576_512_SPV_BYTES)),
    )
}
/// Head-folded twin of [`attn_flash_own_hd576_512_spv`] (`attn_flash_own_bm16_hd576_512_hfold`):
/// packs 16 consecutive query heads of one token into the `BM=16` tile over the shared latent KV
/// cache for low-row / decode MLA.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_hd576_512_hfold_spv() -> (&'static str, &'static [u32]) {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    (
        "attn_flash_own_bm16_hd576_512_hfold",
        S.get_or_init(|| spv_words(ATTN_FLASH_OWN_HD576_512_HFOLD_SPV_BYTES))
            .as_slice(),
    )
}
/// In-flash KV dequantization at hd=256 (`attn_flash.dequant`): decodes the quantized GGUF block
/// cache (Q4_0/Q4_1/Q5_0/Q5_1) in the 32-wide `KVstg` slab inside `attn_flash_own` (`BM=16`,
/// `HD_TILE=256`), skipping the `dequant_kv_f16` prepass. `None` for a format without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_hd256_deq_spv(
    dt: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
    let (name, spv): (&'static str, &'static [u32]) = match dt {
        Q4_0 => (
            "attn_flash_own_bm16_hd256_deq_q4_0",
            ATTN_FLASH_OWN_HD256_DEQ_Q4_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_Q4_0_SPV_BYTES)),
        ),
        Q4_1 => (
            "attn_flash_own_bm16_hd256_deq_q4_1",
            ATTN_FLASH_OWN_HD256_DEQ_Q4_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_Q4_1_SPV_BYTES)),
        ),
        Q5_0 => (
            "attn_flash_own_bm16_hd256_deq_q5_0",
            ATTN_FLASH_OWN_HD256_DEQ_Q5_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_Q5_0_SPV_BYTES)),
        ),
        Q5_1 => (
            "attn_flash_own_bm16_hd256_deq_q5_1",
            ATTN_FLASH_OWN_HD256_DEQ_Q5_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_Q5_1_SPV_BYTES)),
        ),
        Iq4Nl => (
            "attn_flash_own_bm16_hd256_deq_iq4_nl",
            ATTN_FLASH_OWN_HD256_DEQ_IQ4_NL_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_IQ4_NL_SPV_BYTES)),
        ),
        Q8_0 => (
            "attn_flash_own_bm16_hd256_deq_q8_0",
            ATTN_FLASH_OWN_HD256_DEQ_Q8_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_HD256_DEQ_Q8_0_SPV_BYTES)),
        ),
        _ => return None,
    };
    Some((name, spv))
}
/// The GQA-folded flash prefill (a tile row is a (token, query head) pair), selected
/// by `attn_flash.gqa_fold`. Same kernel and split layout as [`attn_flash_own_spv`]; `bm` picks
/// the 16-, 32- or 64-row build (hd=128).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_fold_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_fold_bm16",
            ATTN_FLASH_OWN_FOLD_BM16_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM16_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_fold_bm32",
            ATTN_FLASH_OWN_FOLD_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM32_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own_fold",
            ATTN_FLASH_OWN_FOLD_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// The hd=64 GQA-folded flash prefill (`attn_flash.gqa_fold` at `HD_TILE=64`); `bm` picks the
/// 16-, 32- or 64-row build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_fold_hd64_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_fold_bm16_hd64",
            ATTN_FLASH_OWN_FOLD_BM16_HD64_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM16_HD64_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_fold_bm32_hd64",
            ATTN_FLASH_OWN_FOLD_BM32_HD64_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM32_HD64_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own_fold_hd64",
            ATTN_FLASH_OWN_FOLD_HD64_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_HD64_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// The hd=256 GQA-folded flash prefill (`attn_flash.gqa_fold` at `HD_TILE=256`); `bm` picks the
/// 16-, 32- or 64-row build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_own_fold_hd256_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_fold_bm16_hd256",
            ATTN_FLASH_OWN_FOLD_BM16_HD256_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM16_HD256_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_fold_bm32_hd256",
            ATTN_FLASH_OWN_FOLD_BM32_HD256_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM32_HD256_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own_fold_hd256",
            ATTN_FLASH_OWN_FOLD_HD256_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_HD256_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// The `attn_flash.fresh_acc` twin of the flash prefill build `plain`: its name and SPIR-V
/// (`-DFRESH_ACC`: each KV block's P.V sums in a zeroed accumulator tile added into the running O
/// in f32), or `None` for a build without one (the staged and dequant-in-flash builds, the
/// non-warp partials and the hd-general `attn_flash`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_fresh_acc_spv(plain: &str) -> Option<(&'static str, &'static [u32])> {
    macro_rules! twin {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    Some(match plain {
        "attn_flash_sg" => twin!("attn_flash_sg_fa"),
        "attn_flash_sg_hd64" => twin!("attn_flash_sg_hd64_fa"),
        "attn_flash_own" => twin!("attn_flash_own_fa"),
        "attn_flash_own_bm32" => twin!("attn_flash_own_bm32_fa"),
        "attn_flash_own_bm16" => twin!("attn_flash_own_bm16_fa"),
        "attn_flash_own_bm16_hd256" => twin!("attn_flash_own_bm16_hd256_fa"),
        "attn_flash_own_fold" => twin!("attn_flash_own_fold_fa"),
        "attn_flash_own_fold_bm32" => twin!("attn_flash_own_fold_bm32_fa"),
        "attn_flash_own_fold_bm16" => twin!("attn_flash_own_fold_bm16_fa"),
        "attn_flash_own_fold_hd64" => twin!("attn_flash_own_fold_hd64_fa"),
        "attn_flash_own_fold_bm32_hd64" => twin!("attn_flash_own_fold_bm32_hd64_fa"),
        "attn_flash_own_fold_bm16_hd64" => twin!("attn_flash_own_fold_bm16_hd64_fa"),
        "attn_flash_own_fold_hd256" => twin!("attn_flash_own_fold_hd256_fa"),
        "attn_flash_own_fold_bm32_hd256" => twin!("attn_flash_own_fold_bm32_hd256_fa"),
        "attn_flash_own_fold_bm16_hd256" => twin!("attn_flash_own_fold_bm16_hd256_fa"),
        "attn_flash_warp" => twin!("attn_flash_warp_fa"),
        "attn_flash_warp_bm32" => twin!("attn_flash_warp_bm32_fa"),
        "attn_flash_warp_bda" => twin!("attn_flash_warp_bda_fa"),
        "attn_flash_warp_bm32_bda" => twin!("attn_flash_warp_bm32_bda_fa"),
        _ => return None,
    })
}
/// Whether the opt-in `VK_NV_cooperative_matrix2` flash partial (`attn_flash_cm2*`) may dispatch:
/// `attn_flash.coopmat2` on a device that passed the coopmat2 gate and has the 16x16x16 f16
/// cooperative-matrix tier the flash prefill runs on.
pub fn flash_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.coopmat2 && caps.f16_coopmat() && tuning.flash_coopmat2
}

/// Whether `attn_flash_cm2` has a build for symmetric head dimension `hd` (`64`, `128`, `256`,
/// or `512`) and the opt-in `attn_flash.coopmat2` gate is satisfied.
pub fn flash_coopmat2_hd_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    hd: usize,
) -> bool {
    flash_coopmat2_ok(caps, tuning) && matches!(hd, 64 | 128 | 256 | 512)
}

/// SPIR-V (kernel-cache name, words, and query-row tile `BR`) for `attn_flash_cm2.comp` at
/// symmetric head dimension `hd` (`64`, `128`, `256`, or `512`).
pub fn attn_flash_cm2_spv_for_hd(hd: usize) -> Option<(&'static str, &'static [u32], u32)> {
    macro_rules! v {
        ($name:literal, $br:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s, $br)
        }};
    }
    Some(match hd {
        64 => v!("attn_flash_cm2_hd64", 64),
        128 => ("attn_flash_cm2", attn_flash_cm2_spv(), 64),
        256 => v!("attn_flash_cm2_hd256", 64),
        512 => v!("attn_flash_cm2_hd512", 32),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for `attn_flash_cm2.comp` MLA `576/512` (`BR = 32`).
pub fn attn_flash_cm2_hd576_512_spv() -> (&'static str, &'static [u32]) {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    let s = S
        .get_or_init(|| {
            spv_words(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/attn_flash_cm2_hd576_512.spv"
            )))
        })
        .as_slice();
    ("attn_flash_cm2_hd576_512", s)
}
/// Lever 2 on the WARP kernel (`attn_flash.dequant`): dequant-in-flash build that KEEPS the fast
/// register-tiled warp path — decodes the quantized GGUF block cache (Q4_0/Q4_1/Q5_0/Q5_1) to f16
/// in the QK/PV stage (native_decode `dqblk`), skipping the dequant_kv_f16 prepass without dropping
/// to the ~2x-slower `attn_flash_partial`. `None` for a format without a build. `bm32` picks the
/// small-tile twin (small-m deep-kv split tiles / `attn_flash.force_bm32` coverage).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_flash_warp_deq_spv(
    dt: infr_core::DType,
    bm32: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0};
    let (name, spv): (&'static str, &'static [u32]) = match (dt, bm32) {
        (Q4_0, false) => (
            "attn_flash_warp_deq_q4_0",
            ATTN_FLASH_WARP_DEQ_Q4_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_0_SPV_BYTES)),
        ),
        (Q4_0, true) => (
            "attn_flash_warp_deq_q4_0_bm32",
            ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV_BYTES)),
        ),
        (Q4_1, false) => (
            "attn_flash_warp_deq_q4_1",
            ATTN_FLASH_WARP_DEQ_Q4_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_1_SPV_BYTES)),
        ),
        (Q4_1, true) => (
            "attn_flash_warp_deq_q4_1_bm32",
            ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV_BYTES)),
        ),
        (Q5_0, false) => (
            "attn_flash_warp_deq_q5_0",
            ATTN_FLASH_WARP_DEQ_Q5_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_0_SPV_BYTES)),
        ),
        (Q5_0, true) => (
            "attn_flash_warp_deq_q5_0_bm32",
            ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV_BYTES)),
        ),
        (Q5_1, false) => (
            "attn_flash_warp_deq_q5_1",
            ATTN_FLASH_WARP_DEQ_Q5_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_1_SPV_BYTES)),
        ),
        (Q5_1, true) => (
            "attn_flash_warp_deq_q5_1_bm32",
            ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV_BYTES)),
        ),
        (Iq4Nl, false) => (
            "attn_flash_warp_deq_iq4_nl",
            ATTN_FLASH_WARP_DEQ_IQ4_NL_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_IQ4_NL_SPV_BYTES)),
        ),
        (Iq4Nl, true) => (
            "attn_flash_warp_deq_iq4_nl_bm32",
            ATTN_FLASH_WARP_DEQ_IQ4_NL_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_IQ4_NL_BM32_SPV_BYTES)),
        ),
        (Q8_0, false) => (
            "attn_flash_warp_deq_q8_0",
            ATTN_FLASH_WARP_DEQ_Q8_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q8_0_SPV_BYTES)),
        ),
        (Q8_0, true) => (
            "attn_flash_warp_deq_q8_0_bm32",
            ATTN_FLASH_WARP_DEQ_Q8_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q8_0_BM32_SPV_BYTES)),
        ),
        _ => return None,
    };
    Some((name, spv))
}
/// Whether `Recorder::mla` takes the subgroup single-pass tier. Two conditions, both explicit:
///
/// * `caps` reports subgroup size control (`subgroup_min > 0 && subgroup_max >= 4`) — the tier
///   specializes `P_SG` / `P_WARPS` via `params.glsl` over a 128-lane workgroup (`P_WG_X = 128`).
/// * The tuning parameter `mla.sg_enabled` = false forces the scalar two-pass builds.
///
/// False on any count degrades to the plain `mla*` builds, which need no subgroup capability
/// at all. NOT a bit-identical A/B: the tier's online softmax sums the same terms in a different
/// order.
pub fn mla_sg_tier(t: &crate::tuning::Tuning, caps: &infr_core::backend::Capabilities) -> bool {
    t.mla_sg_enabled && caps.subgroup_min > 0 && caps.subgroup_max >= 4
}

/// RoPE mode for [`mla_kernel`]: plain RoPE, YaRN frequency divisors (`-DFREQ_FACTORS`), or
/// unroped (`-DNO_ROPE`, `theta == 0.0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlaRope {
    Plain,
    FreqFactors,
    NoRope,
}

/// Name + SPIR-V for MLA attention (`mla.comp`) — absorbed-form latent attention.
///
/// Four axes: `sg` (`-DMLA_SG` subgroup single-pass vs scalar two-pass), `rope` (`Plain`,
/// `-DFREQ_FACTORS`, or `-DNO_ROPE`), `bias` (`-DKEY_BIAS`), and `sinks` (`-DSINKS`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn mla_kernel(
    sg: bool,
    rope: MlaRope,
    bias: bool,
    sinks: bool,
) -> (&'static str, &'static [u32]) {
    macro_rules! mla_build {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    match (sg, rope, bias, sinks) {
        (false, MlaRope::Plain, false, false) => mla_build!("mla"),
        (false, MlaRope::FreqFactors, false, false) => mla_build!("mla_ff"),
        (false, MlaRope::Plain, true, false) => mla_build!("mla_bias"),
        (false, MlaRope::FreqFactors, true, false) => mla_build!("mla_ff_bias"),
        (false, MlaRope::Plain, false, true) => mla_build!("mla_sinks"),
        (false, MlaRope::FreqFactors, false, true) => mla_build!("mla_ff_sinks"),
        (false, MlaRope::Plain, true, true) => mla_build!("mla_bias_sinks"),
        (false, MlaRope::FreqFactors, true, true) => mla_build!("mla_ff_bias_sinks"),
        (false, MlaRope::NoRope, false, false) => mla_build!("mla_norope"),
        (false, MlaRope::NoRope, true, false) => mla_build!("mla_norope_bias"),
        (false, MlaRope::NoRope, false, true) => mla_build!("mla_norope_sinks"),
        (false, MlaRope::NoRope, true, true) => mla_build!("mla_norope_bias_sinks"),
        (true, MlaRope::Plain, false, false) => mla_build!("mla_sg"),
        (true, MlaRope::FreqFactors, false, false) => mla_build!("mla_sg_ff"),
        (true, MlaRope::Plain, true, false) => mla_build!("mla_sg_bias"),
        (true, MlaRope::FreqFactors, true, false) => mla_build!("mla_sg_ff_bias"),
        (true, MlaRope::Plain, false, true) => mla_build!("mla_sg_sinks"),
        (true, MlaRope::FreqFactors, false, true) => mla_build!("mla_sg_ff_sinks"),
        (true, MlaRope::Plain, true, true) => mla_build!("mla_sg_bias_sinks"),
        (true, MlaRope::FreqFactors, true, true) => mla_build!("mla_sg_ff_bias_sinks"),
        (true, MlaRope::NoRope, false, false) => mla_build!("mla_sg_norope"),
        (true, MlaRope::NoRope, true, false) => mla_build!("mla_sg_norope_bias"),
        (true, MlaRope::NoRope, false, true) => mla_build!("mla_sg_norope_sinks"),
        (true, MlaRope::NoRope, true, true) => mla_build!("mla_sg_norope_bias_sinks"),
    }
}

/// Name + SPIR-V for absorbed-query MLA core (`mla.comp` built with `-DABSORBED`): reads a
/// pre-absorbed, pre-roped query `[rows, n_head, kv_lora_rank + qk_rope_dim]` and writes the
/// latent attention output `[rows, n_head, kv_lora_rank]`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn mla_absorbed_kernel(sg: bool, bias: bool, sinks: bool) -> (&'static str, &'static [u32]) {
    macro_rules! mla_abs_build {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    match (sg, bias, sinks) {
        (false, false, false) => mla_abs_build!("mla_abs"),
        (false, true, false) => mla_abs_build!("mla_abs_bias"),
        (false, false, true) => mla_abs_build!("mla_abs_sinks"),
        (false, true, true) => mla_abs_build!("mla_abs_bias_sinks"),
        (true, false, false) => mla_abs_build!("mla_sg_abs"),
        (true, true, false) => mla_abs_build!("mla_sg_abs_bias"),
        (true, false, true) => mla_abs_build!("mla_sg_abs_sinks"),
        (true, true, true) => mla_abs_build!("mla_sg_abs_bias_sinks"),
    }
}

/// Name + SPIR-V for `mla_q_rope.comp`: copies or rotates `q_pe` into the rotary tail of the
/// absorbed query buffer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn mla_q_rope_kernel(rope: MlaRope) -> (&'static str, &'static [u32]) {
    macro_rules! mla_q_rope_build {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    match rope {
        MlaRope::Plain => mla_q_rope_build!("mla_q_rope"),
        MlaRope::FreqFactors => mla_q_rope_build!("mla_q_rope_ff"),
        MlaRope::NoRope => mla_q_rope_build!("mla_q_rope_norope"),
    }
}

/// `attn_split.hd_spec = false` — select the `-DNO_HD_SPEC`
/// attn_partial variants (general loops only).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_hd_spec_disabled(tuning: &crate::tuning::Tuning) -> bool {
    !tuning.attn_split_hd_spec
}

/// The rows-batched split-K pass-1 build taking `gqa_heads` query heads of one kv head per
/// workgroup (1, 2 or 4, already narrowed by [`attn_mrows_gqa_heads`]) in the bound or the
/// device-address (`bda`) form, for a `subgroup` of 16 or 32 lanes (`attn_mrows.subgroup`) and
/// head dim `hd` (<= 128 or 129..=256). `None` for any other `gqa_heads`, `subgroup` or `hd`.
pub fn attn_mrows_kernel(
    gqa_heads: usize,
    bda: bool,
    subgroup: u32,
    hd: usize,
) -> Option<(&'static str, &'static [u32])> {
    if hd == 0 || hd > crate::recorder::ATTN_MROWS_MAX_HD {
        return None;
    }
    let hd256 = hd > 128;
    Some(match (hd256, subgroup, gqa_heads, bda) {
        (false, 32, 1, false) => ("attn_partial_mrows_c256", attn_partial_mrows_c256_spv()),
        (false, 32, 1, true) => (
            "attn_partial_mrows_c256_bda",
            attn_partial_mrows_c256_bda_spv(),
        ),
        (false, 32, 2, false) => (
            "attn_partial_mrows_c256_g2",
            attn_partial_mrows_c256_g2_spv(),
        ),
        (false, 32, 2, true) => (
            "attn_partial_mrows_c256_g2_bda",
            attn_partial_mrows_c256_g2_bda_spv(),
        ),
        (false, 32, 4, false) => (
            "attn_partial_mrows_c256_g4",
            attn_partial_mrows_c256_g4_spv(),
        ),
        (false, 32, 4, true) => (
            "attn_partial_mrows_c256_g4_bda",
            attn_partial_mrows_c256_g4_bda_spv(),
        ),
        (false, 16, 1, false) => (
            "attn_partial_mrows_c256_sg16",
            attn_partial_mrows_c256_sg16_spv(),
        ),
        (false, 16, 1, true) => (
            "attn_partial_mrows_c256_bda_sg16",
            attn_partial_mrows_c256_bda_sg16_spv(),
        ),
        (false, 16, 2, false) => (
            "attn_partial_mrows_c256_g2_sg16",
            attn_partial_mrows_c256_g2_sg16_spv(),
        ),
        (false, 16, 2, true) => (
            "attn_partial_mrows_c256_g2_bda_sg16",
            attn_partial_mrows_c256_g2_bda_sg16_spv(),
        ),
        (false, 16, 4, false) => (
            "attn_partial_mrows_c256_g4_sg16",
            attn_partial_mrows_c256_g4_sg16_spv(),
        ),
        (false, 16, 4, true) => (
            "attn_partial_mrows_c256_g4_bda_sg16",
            attn_partial_mrows_c256_g4_bda_sg16_spv(),
        ),
        (true, 32, 1, false) => (
            "attn_partial_mrows_c256_hd256",
            attn_partial_mrows_c256_hd256_spv(),
        ),
        (true, 32, 1, true) => (
            "attn_partial_mrows_c256_hd256_bda",
            attn_partial_mrows_c256_hd256_bda_spv(),
        ),
        (true, 32, 2, false) => (
            "attn_partial_mrows_c256_hd256_g2",
            attn_partial_mrows_c256_hd256_g2_spv(),
        ),
        (true, 32, 2, true) => (
            "attn_partial_mrows_c256_hd256_g2_bda",
            attn_partial_mrows_c256_hd256_g2_bda_spv(),
        ),
        (true, 32, 4, false) => (
            "attn_partial_mrows_c256_hd256_g4",
            attn_partial_mrows_c256_hd256_g4_spv(),
        ),
        (true, 32, 4, true) => (
            "attn_partial_mrows_c256_hd256_g4_bda",
            attn_partial_mrows_c256_hd256_g4_bda_spv(),
        ),
        (true, 16, 1, false) => (
            "attn_partial_mrows_c256_hd256_sg16",
            attn_partial_mrows_c256_hd256_sg16_spv(),
        ),
        (true, 16, 1, true) => (
            "attn_partial_mrows_c256_hd256_bda_sg16",
            attn_partial_mrows_c256_hd256_bda_sg16_spv(),
        ),
        (true, 16, 2, false) => (
            "attn_partial_mrows_c256_hd256_g2_sg16",
            attn_partial_mrows_c256_hd256_g2_sg16_spv(),
        ),
        (true, 16, 2, true) => (
            "attn_partial_mrows_c256_hd256_g2_bda_sg16",
            attn_partial_mrows_c256_hd256_g2_bda_sg16_spv(),
        ),
        (true, 16, 4, false) => (
            "attn_partial_mrows_c256_hd256_g4_sg16",
            attn_partial_mrows_c256_hd256_g4_sg16_spv(),
        ),
        (true, 16, 4, true) => (
            "attn_partial_mrows_c256_hd256_g4_bda_sg16",
            attn_partial_mrows_c256_hd256_g4_bda_sg16_spv(),
        ),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the `-DSC_MAX=ATTN_MROWS_CHUNK` rows-batched builds taking
/// `gqa_heads` heads at `subgroup` lanes for head dim `hd` (<= 128 or 129..=256): per (head, row)
/// slot the score staging (`sc`), the reduction lanes (`red`) and the V partials of every subgroup
/// but the first (`vsh`), of which a 64-invocation workgroup has `64 / subgroup - 1`.
/// `attn_mrows_shared_matches_shader` reads the declarations back out of the shader.
pub const fn attn_mrows_shared_bytes(gqa_heads: usize, subgroup: u32, hd: usize) -> u32 {
    const RB: usize = 4;
    const SC: usize = crate::adapter::ATTN_MROWS_CHUNK;
    const WG: usize = 64;
    const F32: usize = std::mem::size_of::<f32>();
    const VEC4: usize = 4 * F32;
    let extra_subgroups = WG / subgroup as usize - 1;
    let hd4_max = if hd > 128 { 64 } else { 32 };
    (gqa_heads * RB * (SC * F32 + WG * F32 + extra_subgroups * hd4_max * VEC4)) as u32
}

/// The heads of one kv group a rows-batched attention workgroup takes (`attn_mrows.gqa_heads`)
/// for a layer of `nh` heads over `nkv` kv heads and head dim `hd`: [`attn_gqa_heads`]'s
/// narrowing, further narrowed to the largest count whose `subgroup`-lane build fits `max_shared`
/// bytes of shared memory.
pub fn attn_mrows_gqa_heads(
    want: usize,
    nh: usize,
    nkv: usize,
    max_shared: u32,
    subgroup: u32,
    hd: usize,
) -> usize {
    let mut g = attn_gqa_heads(want, nh, nkv);
    while g > 1 && attn_mrows_shared_bytes(g, subgroup, hd) > max_shared {
        g /= 2;
    }
    g
}

/// Threads per workgroup of the standard `attn_decode.comp` builds (its default `local_size_x`;
/// the `-DG4_ROWSPLIT` builds use 128).
pub const ATTN_DECODE_WG: u32 = 64;

/// Specialization parameters for a split-K pass-1 kernel (`attn_decode*` or `attn_partial*`).
/// The `-DG4_ROWSPLIT` builds run 4 pinned 32-lane subgroups (`P_WG_X = 128`); every other
/// pass-1 build uses the caller's subgroup width and workgroup-capped warp count.
pub fn attn_decode_kernel_params(
    kernel: &str,
    default_sg: u32,
    default_warps: u32,
) -> crate::spec::KernelParams {
    if matches!(
        kernel,
        "attn_decode_g4_rowsplit" | "attn_decode_g4_rowsplit_dynac"
    ) {
        crate::spec::KernelParams::multi(32, 4)
    } else {
        crate::spec::KernelParams::multi(default_sg, default_warps)
    }
}

/// Lanes that share one key's dot product in every `attn_decode.comp` build: the whole subgroup
/// the pass is pinned to (`requiredSubgroupSize`, which the split-K pass 1 also pins its
/// `attn_partial` fallback to), reduced by a plain (never clustered) `subgroupAdd`.
pub const ATTN_DECODE_DSW: u32 = 32;

/// The decode-only split-K pass-1 build for `(hd, swa, dynac)` with `gqa_heads` query heads per
/// workgroup, or `None` when no member of the family covers the shape (the caller then keeps its
/// general `attn_partial` selection).
///
/// `swa` is `window > 0`: those builds carry BOTH the window mask floor and the ring-row modulo,
/// so they are correct on a ring cache and on a full-context one. `hd` must be exactly 128, 256 or
/// 512 — every other head dim keeps `attn_partial`'s runtime `hd4` loops. `gqa_heads` 2 and 4
/// (the `-DGQA_G` builds, see [`attn_decode_gqa_heads`]) exist for hd 128 without a window only.
/// `short` (`attn_decode.short_pipeline`, asked for this head dim) takes the `-DQK_SHORT` twin
/// where there is one: hd 256, and hd 128 with two heads. `g4_rowsplit`
/// (`attn_decode.g4_rowsplit`) takes the 4×SIMD32 two-phase row-split builds
/// (`attn_decode_g4_rowsplit{,_dynac}`) for `(128, false, _, 4)`.
pub fn attn_decode_kernel(
    hd: usize,
    swa: bool,
    dynac: bool,
    gqa_heads: usize,
    short: bool,
    g4_rowsplit: bool,
) -> Option<(&'static str, &'static [u32])> {
    if g4_rowsplit && hd == 128 && !swa && gqa_heads == 4 {
        return Some(if dynac {
            (
                "attn_decode_g4_rowsplit_dynac",
                attn_decode_g4_rowsplit_dynac_spv(),
            )
        } else {
            ("attn_decode_g4_rowsplit", attn_decode_g4_rowsplit_spv())
        });
    }
    if short && let Some(build) = attn_decode_short_kernel(hd, swa, dynac, gqa_heads) {
        return Some(build);
    }
    Some(match (hd, swa, dynac, gqa_heads) {
        (64, false, false, 1) => ("attn_decode_hd64", attn_decode_hd64_spv()),
        (64, false, true, 1) => ("attn_decode_hd64_dynac", attn_decode_hd64_dynac_spv()),
        (64, false, false, 2) => ("attn_decode_hd64_g2", attn_decode_hd64_g2_spv()),
        (64, false, true, 2) => ("attn_decode_hd64_g2_dynac", attn_decode_hd64_g2_dynac_spv()),
        (64, false, false, 4) => ("attn_decode_hd64_g4", attn_decode_hd64_g4_spv()),
        (64, false, true, 4) => ("attn_decode_hd64_g4_dynac", attn_decode_hd64_g4_dynac_spv()),
        (64, false, false, 8) => ("attn_decode_hd64_g8", attn_decode_hd64_g8_spv()),
        (64, false, true, 8) => ("attn_decode_hd64_g8_dynac", attn_decode_hd64_g8_dynac_spv()),
        (64, true, false, 1) => ("attn_decode_hd64_swa", attn_decode_hd64_swa_spv()),
        (64, true, true, 1) => (
            "attn_decode_hd64_swa_dynac",
            attn_decode_hd64_swa_dynac_spv(),
        ),
        (128, false, false, 1) => ("attn_decode", attn_decode_spv()),
        (128, false, true, 1) => ("attn_decode_dynac", attn_decode_dynac_spv()),
        (128, false, false, 2) => ("attn_decode_g2", attn_decode_g2_spv()),
        (128, false, true, 2) => ("attn_decode_g2_dynac", attn_decode_g2_dynac_spv()),
        (128, false, false, 4) => ("attn_decode_g4", attn_decode_g4_spv()),
        (128, false, true, 4) => ("attn_decode_g4_dynac", attn_decode_g4_dynac_spv()),
        (128, true, false, 1) => ("attn_decode_swa", attn_decode_swa_spv()),
        (128, true, true, 1) => ("attn_decode_swa_dynac", attn_decode_swa_dynac_spv()),
        (256, false, false, 1) => ("attn_decode_hd256", attn_decode_hd256_spv()),
        (256, false, true, 1) => ("attn_decode_hd256_dynac", attn_decode_hd256_dynac_spv()),
        (256, true, false, 1) => ("attn_decode_hd256_swa", attn_decode_hd256_swa_spv()),
        (256, true, true, 1) => (
            "attn_decode_hd256_swa_dynac",
            attn_decode_hd256_swa_dynac_spv(),
        ),
        (512, false, false, 1) => ("attn_decode_hd512", attn_decode_hd512_spv()),
        (512, false, true, 1) => ("attn_decode_hd512_dynac", attn_decode_hd512_dynac_spv()),
        (512, true, false, 1) => ("attn_decode_hd512_swa", attn_decode_hd512_swa_spv()),
        (512, true, true, 1) => (
            "attn_decode_hd512_swa_dynac",
            attn_decode_hd512_swa_dynac_spv(),
        ),
        _ => return None,
    })
}

/// The `-DQK_SHORT` twin of the build [`attn_decode_kernel`] takes for the shape, or `None` where
/// none is built.
fn attn_decode_short_kernel(
    hd: usize,
    swa: bool,
    dynac: bool,
    gqa_heads: usize,
) -> Option<(&'static str, &'static [u32])> {
    Some(match (hd, swa, dynac, gqa_heads) {
        (128, false, false, 2) => ("attn_decode_g2_short", attn_decode_g2_short_spv()),
        (128, false, true, 2) => (
            "attn_decode_g2_dynac_short",
            attn_decode_g2_dynac_short_spv(),
        ),
        (256, false, false, 1) => ("attn_decode_hd256_short", attn_decode_hd256_short_spv()),
        (256, false, true, 1) => (
            "attn_decode_hd256_dynac_short",
            attn_decode_hd256_dynac_short_spv(),
        ),
        (256, true, false, 1) => (
            "attn_decode_hd256_swa_short",
            attn_decode_hd256_swa_short_spv(),
        ),
        (256, true, true, 1) => (
            "attn_decode_hd256_swa_dynac_short",
            attn_decode_hd256_swa_dynac_short_spv(),
        ),
        _ => return None,
    })
}

/// The query heads one `attn_decode` workgroup takes for a layer of `nh` heads over `nkv` kv heads
/// when `attn_split.decode_gqa_heads` is `want`: its step for the layer's K/V size, narrowed to a
/// count that divides the heads per kv head. Only hd 64 (up to 8) and hd 128 (up to 4) without a
/// window have the `-DGQA_G` builds, so every other shape takes 1. When `g4_rowsplit`
/// (`attn_decode.g4_rowsplit`) is set at hd 128 without a window, any grouped step (`>= 2`) is
/// raised to 4 before narrowing by [`attn_gqa_heads`], leaving 1-head steps, 2:1 layers, windowed
/// layers, and hd 64 untouched. `kv_bytes` is the layer's K and V together ([`decode_kv_bytes`]);
/// `llc_bytes` is `device.llc_bytes`, 0 when it is not known — a fixed value still forces, but a
/// ladder does not group against a figure that is not there.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the decode-group decision"
)]
pub fn attn_decode_gqa_heads(
    want: &Schedule,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
    kv_bytes: u64,
    llc_bytes: u64,
    g4_rowsplit: bool,
) -> usize {
    if (hd != 64 && hd != 128) || window != 0 {
        return 1;
    }
    let ladder = if hd == 64 {
        &DECODE_GQA_HD64_LADDER
    } else {
        &DECODE_GQA_LADDER
    };
    let heads = match want {
        Schedule::Fixed(v) => *v,
        _ if llc_bytes == 0 => 1,
        _ => want.eval(ladder, kv_bytes, llc_bytes),
    };
    let cap = usize::try_from(heads).unwrap_or(usize::MAX);
    if hd == 64 {
        let hpk = nh.checked_div(nkv).unwrap_or(1).max(1);
        [8, 4, 2]
            .into_iter()
            .find(|&g| g <= cap && hpk.is_multiple_of(g))
            .unwrap_or(1)
    } else {
        let cap = if g4_rowsplit && cap >= 2 {
            cap.max(4)
        } else {
            cap
        };
        attn_gqa_heads(cap, nh, nkv)
    }
}

/// The G=4 threshold of the built-in decode ladder, in multiples of `device.llc_bytes`. The
/// 9060 XT's Qwen3-8B measurement is the deepest cell there at four caches' worth of K/V a
/// layer, and four heads a workgroup wins it (`docs/perf/vulkan-long-context.md`).
pub const DECODE_GQA_G4_AT_LLC: u64 = 4;

/// The built-in ladder `attn_split.decode_gqa_heads = auto` runs for `hd == 128`: one query head
/// a workgroup while a layer's K and V fit `device.llc_bytes`, two from one cache's worth, four
/// from [`DECODE_GQA_G4_AT_LLC`]. A device's row can replace it with its own ladder.
pub const DECODE_GQA_LADDER: Ladder =
    Ladder::from_steps(&[(0, 1), (1000, 2), (DECODE_GQA_G4_AT_LLC * 1000, 4)]);

/// The built-in ladder `attn_split.decode_gqa_heads = auto` runs for `hd == 64` (`DHD4 = 16`):
/// each workgroup uses 16 of 32 lanes and 5 KB LDS at `GQA_G = 2`, so grouping 2 query heads per
/// KV head wins even while a single layer's K/V fits inside LLC (stepping to 4 past
/// [`DECODE_GQA_G4_AT_LLC`]).
pub const DECODE_GQA_HD64_LADDER: Ladder =
    Ladder::from_steps(&[(0, 2), (DECODE_GQA_G4_AT_LLC * 1000, 4)]);

/// The bytes a decode layer's K and V caches hold at `kv_len`: both tensors, `nkv * hd` elements
/// a row at `element` bytes each (2 for f16, 1 for a Q8_0 cache; Q8's scales are ignored). The
/// Q8 figure is unused until a grouped Q8 build exists: the grouped replay pass returns before
/// it reaches this, so a Q8 cache never groups.
pub fn decode_kv_bytes(kv_len: usize, nkv: usize, hd: usize, element: u8) -> u64 {
    2 * (kv_len as u64) * (nkv as u64) * (hd as u64) * u64::from(element)
}

/// One decode attention's group decision as a replay tape recorded it, so the adapter can tell
/// when the live depth has moved a layer into another ladder band and the tape must be recorded
/// again ([`attn_decode_gqa_heads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeGqa {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub window: usize,
    /// Bytes an element of this layer's K/V cache takes (2 f16, 1 Q8).
    pub element: u8,
    /// The query heads a workgroup takes, as recorded.
    pub heads: usize,
}

/// (kernel name, SPIR-V) for the mainline-INLINE split-K decode partial pass (`attn_partial`,
/// `-DKMAINLINE -DVMAINLINE -DFMT_* -DKV_BDA`) of the low-bit block quant `dt`. `nohd` selects the
/// `-DNO_HD_SPEC` A/B twin (`attn_split.hd_spec = false`). Covers the formats with a coalesced inline vec4
/// decoder (q4_0/q4_1/q5_0/q5_1); iq4_nl (codebook gather) + other prepass dtypes keep the
/// dequant→f16 path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_partial_ml_kernel(dt: infr_core::DType, nohd: bool) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, nohd) {
        (Q4_0, false) => ("attn_partial_ml_q4_0_bda", attn_partial_ml_q4_0_bda_spv()),
        (Q4_0, true) => (
            "attn_partial_ml_q4_0_nohd_bda",
            attn_partial_ml_q4_0_nohd_bda_spv(),
        ),
        (Q4_1, false) => ("attn_partial_ml_q4_1_bda", attn_partial_ml_q4_1_bda_spv()),
        (Q4_1, true) => (
            "attn_partial_ml_q4_1_nohd_bda",
            attn_partial_ml_q4_1_nohd_bda_spv(),
        ),
        (Q5_0, false) => ("attn_partial_ml_q5_0_bda", attn_partial_ml_q5_0_bda_spv()),
        (Q5_0, true) => (
            "attn_partial_ml_q5_0_nohd_bda",
            attn_partial_ml_q5_0_nohd_bda_spv(),
        ),
        (Q5_1, false) => ("attn_partial_ml_q5_1_bda", attn_partial_ml_q5_1_bda_spv()),
        (Q5_1, true) => (
            "attn_partial_ml_q5_1_nohd_bda",
            attn_partial_ml_q5_1_nohd_bda_spv(),
        ),
        (Iq4Nl, false) => (
            "attn_partial_ml_iq4_nl_bda",
            attn_partial_ml_iq4_nl_bda_spv(),
        ),
        (Iq4Nl, true) => (
            "attn_partial_ml_iq4_nl_nohd_bda",
            attn_partial_ml_iq4_nl_nohd_bda_spv(),
        ),
        _ => unreachable!("attn_partial_ml_kernel for non-inline-decode KV dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the record-once decode replay (`-DUSE_PARAMS -DSELF_CHUNK`)
/// mainline-inline split-K partial pass (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, BDA-only).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn attn_partial_dynac_ml_kernel(
    dt: infr_core::DType,
    nohd: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, nohd) {
        (Q4_0, false) => (
            "attn_partial_dynac_ml_q4_0_bda",
            attn_partial_dynac_ml_q4_0_bda_spv(),
        ),
        (Q4_0, true) => (
            "attn_partial_dynac_ml_q4_0_nohd_bda",
            attn_partial_dynac_ml_q4_0_nohd_bda_spv(),
        ),
        (Q4_1, false) => (
            "attn_partial_dynac_ml_q4_1_bda",
            attn_partial_dynac_ml_q4_1_bda_spv(),
        ),
        (Q4_1, true) => (
            "attn_partial_dynac_ml_q4_1_nohd_bda",
            attn_partial_dynac_ml_q4_1_nohd_bda_spv(),
        ),
        (Q5_0, false) => (
            "attn_partial_dynac_ml_q5_0_bda",
            attn_partial_dynac_ml_q5_0_bda_spv(),
        ),
        (Q5_0, true) => (
            "attn_partial_dynac_ml_q5_0_nohd_bda",
            attn_partial_dynac_ml_q5_0_nohd_bda_spv(),
        ),
        (Q5_1, false) => (
            "attn_partial_dynac_ml_q5_1_bda",
            attn_partial_dynac_ml_q5_1_bda_spv(),
        ),
        (Q5_1, true) => (
            "attn_partial_dynac_ml_q5_1_nohd_bda",
            attn_partial_dynac_ml_q5_1_nohd_bda_spv(),
        ),
        (Iq4Nl, false) => (
            "attn_partial_dynac_ml_iq4_nl_bda",
            attn_partial_dynac_ml_iq4_nl_bda_spv(),
        ),
        (Iq4Nl, true) => (
            "attn_partial_dynac_ml_iq4_nl_nohd_bda",
            attn_partial_dynac_ml_iq4_nl_nohd_bda_spv(),
        ),
        _ => unreachable!("attn_partial_dynac_ml_kernel for non-replay-inline KV dtype {dt:?}"),
    }
}
