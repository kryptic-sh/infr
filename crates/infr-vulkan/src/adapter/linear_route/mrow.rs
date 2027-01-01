//! Which multi-row GEMV takes a `Linear`, and the chunked int8 one past its bands.

use super::nc_tier::NcTier;
use super::*;

/// The multi-row GEMV arm a `Linear` takes, or `None` when the tiled GEMMs take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) enum MrowArm {
    /// `linear_mmv_mrow_at`: activations quantized to int8, the dp4a dot over the raw weight blocks.
    Int8,
    /// `linear_native_mrow_at`: the f32 dequantising GEMV.
    F32,
}

/// [`MrowArm`] for a `Linear` on `t`'s device at `[m, in_f] x [out_f, in_f]ᵀ` with a `dt` weight:
/// the row bands ([`mrow_bands`], governed by `mmv_mrow.narrow_max_m`, `mmv_mrow.max_m`,
/// `mmv_mrow.wide_out_f_max`, and `mmv_mrow.m16_wide_out_f_max`) and the int8 kernel's own gates —
/// the packed int8 dot, `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`, the builds
/// and switches, and which dtype set `Graph::mtp_verify` picks. `None` takes the tiled tier.
pub(in crate::adapter) fn mrow_arm(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<MrowArm> {
    mrow_arm_from(t, graph, dt, m, in_f, out_f, t.tuning.mmv_mrow_min_m)
}

/// [`mrow_arm`] with the int8 kernel's row floor given as `min_m` instead of `mmv_mrow.min_m`.
fn mrow_arm_from(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    min_m: usize,
) -> Option<MrowArm> {
    let i8_dot = t.tuning.int8_dot_active(t.caps);
    let mmv_gate = i8_dot
        && t.tuning.mmv_mrow_enabled
        && m >= min_m
        && in_f * out_f >= t.tuning.mmv_mrow_min_elems
        && out_f < t.tuning.mmv_mrow_max_out_f
        && crate::kernels::native_mmv_mrow_kernel_name(dt).is_some()
        && mrow_int8_dtype_ok(t.tuning, dt, graph.mtp_verify)
        && !(graph.mtp_verify && t.tuning.mmv_mw_moe_float && graph.has_routed_experts())
        && t.vk.mmv
        && !t.demote_int8_mrow;
    let mrow_tier = infr_core::tier::linear_tier(
        m,
        out_f,
        &mrow_bands(
            t.tuning.mmv_mrow_wide_out_f_max,
            t.tuning.mmv_mrow_m16_wide_out_f_max,
            t.tuning.mmv_mrow_narrow_max_m,
            t.tuning.mmv_mrow_max_m,
        ),
    );
    let in_band = |b: usize| mrow_tier == infr_core::tier::LinearTier::MultiRow { band: b };
    let int8_mrow16 = in_band(MROW16_BAND)
        && mmv_gate
        && crate::kernels::native_mmv_mrow_m16_kernel_name(dt).is_some()
        && t.tuning.mmv_mrow_m16;
    let f32_mrow16 = in_band(MROW16_BAND)
        && (!i8_dot || t.demote_int8_mrow)
        && !mmv_gate
        && crate::kernels::native_mrow_m16_kernel_name(dt).is_some()
        && t.tuning.mmv_mrow_m16;
    if (in_band(MROW_BAND) || int8_mrow16 || f32_mrow16)
        && in_f.is_multiple_of(32)
        && crate::kernels::native_mrow_kernel_name(dt).is_some()
        && t.vk.mrow
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
    {
        if mmv_gate {
            Some(MrowArm::Int8)
        } else {
            Some(MrowArm::F32)
        }
    } else {
        None
    }
}

/// Whether an MTP verify batch on a routed-expert graph with `mmv_mw.moe_float` on must stay off
/// the tiled GEMM tier (whose non-coopmat arm routes `m = 9..=16` to the int8 `mmq` tile while
/// one-row decode runs the float GEMVs). Keeping such batches on the per-row f32 dequant GEMV
/// avoids the float-decode / int8-verify mismatch.
pub(in crate::adapter) fn moe_verify_keep_float(
    tuning: &crate::tuning::Tuning,
    graph: &Graph,
    m: usize,
) -> bool {
    graph.mtp_verify
        && tuning.mmv_mw_moe_float
        && graph.has_routed_experts()
        && m <= MROW_BANDS[MROW16_BAND].max_m
}

/// Whether an untiled int8 `Linear` ([`untiled_int8_chunk`]) of weight `dt` runs on two activation
/// codes, as the tiled GEMMs of its phase do under `gemm.mmq_lo`: with one, it would be the
/// coarsest step of a two-code prefill. Only a format with a two-code row-tile build can.
pub(in crate::adapter) fn untiled_int8_two_code(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
) -> bool {
    t.gemm_mmq_lo(dt) && crate::kernels::native_mmv_mrow_row_tiles_lo_spv(dt).is_some()
}

/// The chunk of rows in which the int8 multi-row GEMV serves a `dt` `Linear` of `m` rows the
/// tiled tier cannot take and the multi-row bands stop short of (`m` past the band maximum), or
/// `None` to leave it on the per-row f32 dequant GEMV. Only `out_f % 64 != 0` can take it:
/// [`mrow_arm_from`] already requires `in_f % 32 == 0`. Taken only where `mmv_mrow.untiled_int8`
/// is on and [`mrow_arm`] gives a full chunk the int8 arm. Such a `Linear` then no longer mixes an
/// int8 prefill phase without a cooperative matrix tier, and [`prefill_is_f32_only`] reads this same
/// rule so the fp32 K-quant tile's demotion takes it together with the in-band int8 arm; another
/// `Linear` of the phase can still run an f32 kernel. A coopmat phase stays f16-operand mixed
/// whatever this returns, which is why the parameter is on only for the device classes measured.
///
/// The rows go in one dispatch per chunk of the returned count, the last one the remainder; a format
/// with a row-tile build takes them all in one dispatch of 16-row tiles instead, whatever the count,
/// but has to pass the same test (`Recorder::linear_mmv_mrow_chunked_at`). The remainder takes
/// the int8 arm whatever `mmv_mrow.min_m` says: that floor is for the rows a band is worth
/// choosing for, and a tail of a longer batch is not that choice. A one-row tail is judged as the
/// two-row band, whose builds serve one row too (the bands start at two rows). The
/// activation, scale and output strides of a whole chunk must be a multiple of
/// [`STORAGE_OFFSET_ALIGN`], and a shape that misses that stays on the per-row GEMV. The row-tile
/// build binds every row at once and has no such offsets, but its shapes pass the same check.
///
/// [`prefill_is_f32_only`]: super::f32_prefill::prefill_is_f32_only
pub(in crate::adapter) fn untiled_int8_chunk(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<usize> {
    let chunk = t.tuning.mmv_mrow_max_m.min(MROW_BANDS[MROW16_BAND].max_m);
    let tiled_shape = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let aligned = [chunk * in_f, chunk * (in_f / 32) * 2, chunk * out_f * 4]
        .iter()
        .all(|bytes| bytes.is_multiple_of(STORAGE_OFFSET_ALIGN));
    let int8_at = |rows: usize, min_m: usize| {
        mrow_arm_from(t, graph, dt, rows, in_f, out_f, min_m) == Some(MrowArm::Int8)
    };
    (t.tuning.mmv_mrow_untiled_int8
        && m > chunk
        && !tiled_shape
        && aligned
        && int8_at(chunk, t.tuning.mmv_mrow_min_m)
        && (m.is_multiple_of(chunk) || int8_at((m % chunk).max(2), 1)))
    .then_some(chunk)
}
