//! The recorder's GEMM and GEMV kernel choosers: the free functions that turn a tuning set, a
//! dtype and a shape into the kernel build, tile or row count a dispatch takes. They read the
//! tuning and record nothing.

use super::*;
use crate::precision::Int8Reading;
use infr_core::emulate::order::{Int8Order, Lanes, ReduceOrder, Term};

/// Whether `matmul_native_off` takes the wide BN=256 warp tile instead of narrow BN=128,
/// governed by `gemm_warp.wide_min_grid` (default 128).
pub fn gemm_warp_use_wide_off(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid
}

/// Dense warp-GEMM (`matmul_native_f16a` / `matmul_native_f32a`) tile selection, governed by
/// `gemm_warp.{wide_tile, wide_min_grid, bm32_max_m, bm16_max_m}` (a `max_m` of 0 turns its tier
/// off). Returns `(use_wide, small_bm, bm16)`.
pub fn gemm_warp_tile_choice(t: &crate::tuning::Tuning, m: usize, n: usize) -> (bool, bool, bool) {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    let use_wide =
        n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid && t.gemm_warp_wide_tile;
    let small_bm = !use_wide && t.gemm_warp_bm32_max_m > 0 && m <= t.gemm_warp_bm32_max_m;
    let bm16 = small_bm && t.gemm_warp_bm16_max_m > 0 && m <= t.gemm_warp_bm16_max_m;
    (use_wide, small_bm, bm16)
}

/// Whether the A_GLOBAL warp tile [`gemm_warp_tile_choice`] picks for `(dtype, m, n)` is the plain
/// BM=64 n128 tile — the one family with the `-DSOFTCAP` epilogue builds (no wide tile, no
/// BM=16/32 row tile, and the n128 tile exists for `dtype`). A tier gate asks this before choosing
/// the kernel and [`Recorder::matmul_native_f16a`] asserts it before recording a softcap, so
/// neither can drift from the tile choice.
pub fn gemm_warp_softcap_tile(
    t: &crate::tuning::Tuning,
    dtype: infr_core::DType,
    m: usize,
    n: usize,
) -> bool {
    let (use_wide, small_bm, bm16) = gemm_warp_tile_choice(t, m, n);
    let n128 = n.is_multiple_of(128);
    let bm16 = (bm16 && n128)
        .then(|| crate::kernels::native_gemm_warp_n128_ag_bm16_kernel_name(dtype))
        .flatten();
    let bm32 = small_bm
        .then(|| {
            if n128 {
                crate::kernels::native_gemm_warp_n128_ag_bm32_kernel_name(dtype)
            } else {
                crate::kernels::native_gemm_warp_n64_ag_bm32_kernel_name(dtype)
            }
        })
        .flatten();
    n128 && !use_wide
        && bm16.is_none()
        && bm32.is_none()
        && crate::kernels::native_gemm_warp_n128_ag_kernel_name(dtype).is_some()
}

/// Rows-per-workgroup for the multi-output-row decode GEMV, or `None` to keep the RM=1 path.
/// The RM variant packs RM output rows into one workgroup (RM× the in-flight weight streams per
/// wave) to feed enough MLP at low `out_f`, where the RM=1 grid (out_f workgroups) is too shallow
/// to hide DRAM latency — the big GEMVs (lm_head/gate+up, out_f ≥ ~16k) already saturate on RM=1
/// so they stay there. Only Q4_K/Q6_K have RM builds
/// ([`crate::kernels::native_rm_streamed_build_spv`]). Tunable for A/B through the `gemv_rm.*`
/// tuning parameters (`gemv_rm.enabled = false` forces the RM=1 path, `gemv_rm.rows` = 2|4 the
/// factor, `gemv_rm.min_out`/`max_out` the out_f gate).
///
/// `t` is the backend's resolved tuning set, borrowed — a field read per GEMV, never a lookup.
pub(super) fn native_rm_choice(
    dtype: infr_core::DType,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    if !matches!(dtype, Q4K | Q6K) || !t.gemv_rm_enabled {
        return None;
    }
    let max_out = t.gemv_rm_max_out;
    // Below ~2k outputs the RM=1 grid is already shallow; halving it starves the machine (k/v,
    // out_f=1024, regressed in the cold A/B), so those stay on RM=1.
    let min_out = t.gemv_rm_min_out;
    if out_f > max_out || out_f < min_out {
        return None;
    }
    let rm = t.gemv_rm_rows;
    (rm == 2 || rm == 4).then_some(rm)
}

/// NUM_ROWS for the reassociation-tolerant subgroup decode GEMV (`native_gemv_sg.comp`), or
/// `None` to keep the bit-identical tree/RM path. The subgroup form (one subgroup of
/// `gemv_sg.width` lanes per workgroup, subgroupAdd, NR output rows) keeps `gemv_sg.width`×NR
/// weight-load requests in flight per workgroup — the extra MLP that the shallow low-out_f
/// projection grid (q/k/v/o/down) needs to saturate DRAM. It REORDERS the accumulation (not
/// bit-identical), so it is gated to the latency-starved projection BAND ONLY: the big lm_head
/// / gate+up GEMVs (out_f ≥ ~16k) already saturate on the tree kernel and subgroupAdd measured
/// a ~20% occupancy regression there. Q6_K ONLY (see below) — no Q4_K SG build exists. Tuning:
/// `gemv_sg.enabled = false` forces the tree/RM path; `gemv_sg.rows`=2|4|8 sets NR;
/// `gemv_sg.min_out`/`max_out` set the band.
pub(super) fn native_sg_choice(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    // Q6_K ONLY: the heavier Q6_K decode (210-byte super-blocks, more unpack ALU) is where the
    // subgroup form with subgroupAdd's lower register/barrier overhead nets out. SG regressed
    // against the tree/RM kernel on Q4_K; it has not been measured against the `gemv.variant`
    // builds (no Q4_K SG build ships, though the shader takes any `FMT_*`). Q6_K also loses
    // below out_f≈2048 (attn_v, out_f=1024: grid too shallow) and above the band (lm_head,
    // out_f=151936: already peak on the tree kernel + subgroupAdd occupancy regression) — so the
    // band is the out_f≈4096 Q6_K projections (ffn_down / o). Default NR=2 (best at every winning
    // shape).
    if !matches!(dtype, Q6K) || !t.gemv_sg_enabled {
        return None;
    }
    // The lanes stride 32-elem sub-blocks; in_f must be a multiple of 32 (all projections are).
    if !in_f.is_multiple_of(32) {
        return None;
    }
    let min_out = t.gemv_sg_min_out;
    let max_out = t.gemv_sg_max_out;
    if out_f < min_out || out_f > max_out {
        return None;
    }
    let nr = t.gemv_sg_rows;
    matches!(nr, 2 | 4 | 8).then_some(nr)
}

/// NUM_ROWS for the reassociation-tolerant subgroup id-indexed decode GEMV
/// (`native_gemv_id_multi_sg.comp`), or `None` to keep the tree id kernel. Same projection-band
/// discipline as [`native_sg_choice`], but covers BOTH Q6_K (Qwen3-30B expert down, out_f≈2048 —
/// the largest SG win of all decode shapes) AND Q5_K (Qwen3.6-A3B UD-quant stores most expert downs
/// as Q5_K at the same out_f≈2048 shape; A/B-confirmed a win — Q4_K idm already saturates and stays
/// on the tree). Kept independent of `native_sg_choice` so the byte-identical dense SG path is
/// untouched. Tuning: `gemv_id_sg.enabled = false` forces the tree id path (id-only escape);
/// `gemv_sg.enabled = false` disables BOTH the dense and id SG routes; `gemv_id_sg.min_out` /
/// `max_out` / `rows` set this route's own band and NR.
pub(super) fn native_id_sg_choice(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    if !t.gemv_id_sg_enabled || !t.gemv_sg_enabled {
        return None;
    }
    // Heavy K-quant decodes only (Q6_K/Q5_K): the extra unpack ALU is where wave32 + subgroupAdd's
    // lower register/barrier overhead nets out. Q4_K's tree id kernel already saturates (SG regressed).
    //
    // IQ3_S joins on the SAME band and the same NR=2 default: its expert DOWN projection is exactly
    // the out_f≈2048 shape the band was cut for, and the grid codebook makes it the heaviest unpack
    // of the set. NR rows/workgroup also amortizes `grid_init()`'s per-workgroup LDS staging of the
    // codebook, which the one-row-per-workgroup tree kernel pays in full for every output row —
    // measured on Qwen3.6-35B-A3B-UD-IQ3_S tg64: native_idm_iq3s 42.0 → 34.8ms, tg128 135.6 → 137.5.
    //
    // IQ2_S is deliberately NOT here. Its expert gate/up is the mirrored shape (in_f=2048,
    // out_f=512), and out_f=512 both falls under this band AND is where the SG route loses badly:
    // forced on (MINOUT=512), native_idm_iq2s went 49.8 → 117.2ms (NR=2) / 85.8ms (NR=4) / 86.8ms
    // (NR=8), dragging tg128 136 → 121-127. A 32-lane workgroup has to stage the same 8 KB table
    // with half the tree kernel's threads, and 8 KB of LDS on a single-wave workgroup collapses
    // occupancy — the staging amortization NR buys never pays that back. Eliminating the staging
    // (codebook in an L2-resident BUFFER instead of per-workgroup LDS) is the real fix for the
    // gate/up shape and is NOT what this tier does; ablating grid_init() outright measured
    // native_idm_iq2s 49.8 → 23.3ms, i.e. ~50ms of a 505ms decode still on the table.
    if !matches!(dtype, Q6K | Q5K | Iq3S | Mxfp4 | Nvfp4) {
        return None;
    }
    // wave32 lanes stride 32-elem sub-blocks; in_f must be a multiple of 32 (all projections are).
    if !in_f.is_multiple_of(32) {
        return None;
    }
    if out_f < t.gemv_id_sg_min_out || out_f > t.gemv_id_sg_max_out {
        return None;
    }
    let nr = t.gemv_id_sg_rows;
    matches!(nr, 2 | 4 | 8).then_some(nr)
}

/// The precision a 1-warp K-quant GEMV declares for its activation format: the f32 activations
/// as they are, or quant_q8's plain int8 codes.
pub(super) fn kq_warp_math(act: crate::kernels::KqWarpAct) -> Precision {
    match act {
        crate::kernels::KqWarpAct::F32 => om::F32_LINEAR,
        crate::kernels::KqWarpAct::ExpInt8 => om::int8(Q8_PLAIN),
    }
}

/// Does the int8 dp4a multi-row GEMV take its four-outputs-per-workgroup build (`-DOUTS4`) for
/// activation rows of width `in_f`? A discrete GPU takes it below 2048 wide, where the
/// two-output layout leaves lanes of the workgroup idle; an integrated GPU at every width, where
/// it measured faster at every LFM3-1.7B decode shape on the RDNA2 iGPU (the per-op timings are
/// in the CHANGELOG and `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`, "Int8 decode GEMV
/// for the small k/v projections").
pub(super) fn mmv_o4(in_f: usize, o4: MmvO4) -> bool {
    in_f < o4.max_in_f || o4.all_widths
}

/// When [`mmv_o4`] takes the four-outputs build (`mmv_mrow.o4_max_in_f` and
/// `mmv_mrow.o4_all_widths`, the latter on by default on an integrated GPU), whether up to four
/// rows take the four-row build (`mmv_mrow.m4`), whether its Q4_K builds take their
/// packed-metadata twin (`mmv_mrow.q4k_packed_meta`), and whether one row takes a one-row build
/// (`mmv_mrow.m1_decode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmvO4 {
    /// Below this input width.
    pub max_in_f: usize,
    /// At every width.
    pub all_widths: bool,
    /// Up to four rows take the `-DMRV=4` build (`mmv_mrow.m4`); off keeps the eight-row build.
    pub m4: bool,
    /// The Q4_K builds read each super-block header with one 16-byte load.
    pub q4k_packed_meta: bool,
    /// A one-row dispatch takes its one-row build (`mmv_mrow.m1_decode`), where the format has one
    /// and `mmv_mrow.m4` is on.
    pub m1_decode: bool,
}

impl MmvO4 {
    pub(crate) fn of(t: &crate::tuning::Tuning) -> Self {
        Self {
            max_in_f: t.mmv_o4_max_in_f,
            all_widths: t.mmv_o4_all_widths,
            m4: t.mmv_mrow_m4,
            q4k_packed_meta: t.mmv_q4k_packed_meta,
            m1_decode: t.mmv_m1_decode,
        }
    }
}

/// The int8 dp4a multi-row GEMV build [`Recorder::linear_mmv_mrow_at`] dispatches for `rows`
/// activation rows of width `in_f` under `o4`'s `mmv_mrow.*` layout knobs (`o4_max_in_f`,
/// `o4_all_widths`, `m4`, `q4k_packed_meta`, `m1_decode`; see [`mmv_o4`]), with or without the
/// fused residual: `(kernel name, SPIR-V, outputs per workgroup)`. `None` when no
/// such build exists, so a tier gate that asks this before choosing the kernel can never pick a
/// variant the recorder would then fail to find — the variant tables are sparse (a residual twin
/// covers every layout and row tier, but only for the dtypes with builds of their own).
pub fn mmv_mrow_variant(
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    res: bool,
    o4: MmvO4,
) -> Option<(&'static str, &'static [u32], u32)> {
    if rows > MMV_MROW_ROWS {
        if o4.q4k_packed_meta
            && let Some((n, s)) = crate::kernels::native_mmv_mrow_m16_packed_meta_spv(dtype, res)
        {
            return Some((n, s, 2));
        }
        return crate::kernels::native_mmv_mrow_m16_spv(dtype, res).map(|(n, s)| (n, s, 2));
    }
    let packed_meta = o4.q4k_packed_meta;
    let m1_decode = o4.m1_decode;
    let m4 = rows <= MMV_MROW_M4_ROWS && o4.m4;
    let o4 = mmv_o4(in_f, o4);
    // One row, in a build without code for the others; same lanes, same order.
    if rows == 1
        && m4
        && m1_decode
        && let Some((n, s)) = crate::kernels::native_mmv_mrow_m1_spv(dtype, o4, packed_meta, res)
    {
        return Some((n, s, if o4 { 4 } else { 2 }));
    }
    // Q4_K and Q5_K builds have a packed-metadata twin: same dots, same lanes, one 16-byte header
    // load instead of the six or eight byte reads of `d`, `dmin` and the sub-block's scale bytes.
    // `mmv_mrow.q4k_packed_meta` A/Bs the pair.
    if packed_meta
        && let Some((n, s)) = crate::kernels::native_mmv_mrow_packed_meta_spv(dtype, o4, m4, res)
    {
        return Some((n, s, if o4 { 4 } else { 2 }));
    }
    crate::kernels::native_mmv_mrow_variant_spv(dtype, o4, m4, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

/// The kernel's part of the order the build [`mmv_mrow_variant`] picks for `dtype` sums in, `outs`
/// being its outputs per workgroup, and whether its block term takes a weight minimum off. The
/// four-output build sums each output over 16 lanes and the two-output one, the 16-row builds
/// among them, over 64; Q6_K scales its two halves before the accumulate. `None` for the formats
/// not modelled. The precision table states the same orders per stem, read from the shader.
pub fn mmv_mrow_order(dtype: infr_core::DType, outs: u32) -> Option<(Int8Order, bool)> {
    use infr_core::DType::{Pq2_0, Q2_0, Q4_0, Q4K, Q5_0, Q6K, Q8_0};
    let (term, min) = match dtype {
        Q4_0 | Q5_0 | Q8_0 | Q2_0 | Pq2_0 => (Term::ScaledThenMinusMin, false),
        Q4K => (Term::ScaledThenMinusMin, true),
        Q6K => (Term::HalvesThenScale, false),
        _ => return None,
    };
    let lanes = Lanes::Strided(if outs == 4 { 16 } else { 64 });
    Some((Int8Order { lanes, term }, min))
}

/// What the recorder declares beside the precision of a [`mmv_mrow_variant`] build on a device
/// with `reading`: [`mmv_mrow_order`] with the form the device computes its term in.
pub fn mmv_mrow_declared(
    reading: &Int8Reading,
    dtype: infr_core::DType,
    outs: u32,
) -> Option<ReduceOrder> {
    let (order, min) = mmv_mrow_order(dtype, outs)?;
    reading.declare(order, min)
}

/// The FUSE_QUANT (`mmv_mw.fuse_quant`) twin of [`mmv_mrow_variant`] for a single decode row —
/// the build [`Recorder::linear_mmv_mrow_fuseq`] dispatches. Only a few dtypes have one; `None`
/// sends the caller to the separate-`quant_q8` route.
pub fn mmv_mrow_fuseq_variant(
    dtype: infr_core::DType,
    in_f: usize,
    res: bool,
    o4: MmvO4,
) -> Option<(&'static str, &'static [u32], u32)> {
    let packed_meta = o4.q4k_packed_meta;
    let o4 = mmv_o4(in_f, o4);
    if packed_meta
        && let Some((n, s)) =
            crate::kernels::native_mmv_mrow_variant_fuseq_packed_meta_spv(dtype, o4, true, res)
    {
        return Some((n, s, if o4 { 4 } else { 2 }));
    }
    crate::kernels::native_mmv_mrow_variant_fuseq_spv(dtype, o4, true, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

/// Whether the f16 projection GEMM (`matmul_proj_at`) takes the 8-warp BN=256
/// `native_gemm_warp_f16` over the 64x64 `native_gemm_f16`: an output width of whole 256-column
/// tiles and at least `gemm_proj.warp_min_m` rows.
pub(super) fn gemm_proj_warp(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    m >= t.gemm_proj_warp_min_m && n.is_multiple_of(256)
}

/// The f16 projection GEMM kernel `matmul_proj_at` dispatches for `m` rows over `n` columns: the
/// tile [`gemm_proj_warp`] picks, in its `gemm.coopmat_fresh_acc` twin where that switch is
/// on.
pub(super) fn gemm_proj_kernel(t: &crate::tuning::Tuning, m: usize, n: usize) -> &'static str {
    match (gemm_proj_warp(t, m, n), t.gemm_coopmat_fresh_acc) {
        (true, false) => "native_gemm_warp_f16",
        (true, true) => "native_gemm_warp_f16_fa",
        (false, false) => "native_gemm_f16",
        (false, true) => "native_gemm_f16_fa",
    }
}

/// Rows per workgroup of the fp32 K-quant decode GEMV (`native_gemv_kq_fma`) on a device with `cu`
/// compute units: `gemv_kq_fma.rows` when it names 4 or 8, else the heuristic. A workgroup runs
/// `nr/4 * in_f/256` items over 8 slots; 8 rows only when that fills the last pass clearly better
/// than 4 and still leaves `gemv_kq_fma.min_wg_per_cu` workgroups per compute unit.
pub fn kq_fma_gemv_rows(t: &crate::tuning::Tuning, cu: usize, in_f: usize, out_f: usize) -> usize {
    if matches!(t.gemv_kq_fma_rows, 4 | 8) {
        return t.gemv_kq_fma_rows;
    }
    let cu = cu.max(1);
    let fill = |nr: usize| {
        let items = nr / 4 * (in_f / 256).max(1);
        items as f64 / (items.div_ceil(8) * 8) as f64
    };
    let wgs8 = out_f.div_ceil(8);
    if fill(8) >= fill(4) * 1.1 && wgs8 >= t.gemv_kq_fma_min_wg_per_cu * cu {
        8
    } else {
        4
    }
}

/// log2 of the threads per output of the one-row `native_gemv_f32_mo` GEMV: `gemv_f32.mo_tpo_log2`
/// when set, else 64 threads, or 32 when a row is too short to give each thread two vec4s.
pub(super) fn f32_mo_tpo_log2(t: &crate::tuning::Tuning, in_f: usize) -> u32 {
    t.gemv_f32_mo_tpo_log2
        .unwrap_or(if in_f / 4 >= 128 { 6 } else { 5 })
}

/// Which f32 GEMV build `linear_f32_at` dispatches for `rows` × `in_f` when 16-byte aligned.
pub(super) fn f32_gemv_kernel_name(
    t: &crate::tuning::Tuning,
    rows: usize,
    in_f: usize,
) -> &'static str {
    let v4 = in_f.is_multiple_of(4) && t.gemv_f32_v4;
    let mrow = rows > 1 && t.gemv_f32_mrow;
    if rows == 1 && v4 && t.gemv_kq_fma {
        "native_gemv_f32_mo"
    } else if rows == 1 && v4 {
        "native_gemv_f32_v4"
    } else if mrow && v4 && rows <= 4 {
        "native_gemv_f32_mrow4_v4"
    } else if mrow && v4 {
        "native_gemv_f32_mrow8_v4"
    } else if mrow {
        "native_gemv_f32_mrow8"
    } else {
        "native_gemv_f32"
    }
}
