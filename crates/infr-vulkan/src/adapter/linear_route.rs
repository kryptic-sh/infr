//! The adapter's `Op::Linear` routes: the non-coopmat tier a device takes (`NcTier`), the
//! quantized and float linear lowerings built on it, the int8 activation helpers they share, and
//! the route an `Op::DeltaNet` takes.

use super::*;

mod coopmat_gemm;
mod f32_prefill;
mod float;
mod float_cm8;
mod kq_fma;
mod mrow;
mod nc_gemm;
mod nc_tier;
mod q8;
mod quantized;
mod recurrent;
mod tiled;

/// One `Op::Linear` as its lowering unpacked it: what the op names and where it records. `w` is the
/// weight in the form the callee reads it.
#[derive(Clone, Copy)]
pub(super) struct LinearCall<'a, 'r, W> {
    pub(super) be_: &'a VulkanBackend,
    pub(super) graph: &'a Graph,
    pub(super) dt: infr_core::DType,
    pub(super) w: W,
    pub(super) w_off: usize,
    pub(super) x: &'a TensorId,
    pub(super) xb: &'a dyn Buffer,
    pub(super) y: &'a dyn Buffer,
    pub(super) dst: &'a TensorId,
    pub(super) m: usize,
    pub(super) in_f: usize,
    pub(super) out_f: usize,
    pub(super) rec: &'a Recorder<'r>,
    pub(super) memo_prev: Option<MmvMemo>,
    /// The cap of an absorbed in-place `Op::Softcap` to fold into the matmul epilogue
    /// (`FusionCfg::softcap`), or `None`. Only the A_GLOBAL n128 warp-tile route has the
    /// `-DSOFTCAP` build; every other route ignores it and the caller records the standalone op.
    pub(super) softcap: Option<f32>,
}

impl<'a, 'r, W> LinearCall<'a, 'r, W> {
    /// The same call, reading the weight as `w`.
    pub(super) fn with_weight<V>(self, w: V) -> LinearCall<'a, 'r, V> {
        let LinearCall {
            be_,
            graph,
            dt,
            w_off,
            x,
            xb,
            y,
            dst,
            m,
            in_f,
            out_f,
            rec,
            memo_prev,
            softcap,
            w: _,
        } = self;
        LinearCall {
            be_,
            graph,
            dt,
            w,
            w_off,
            x,
            xb,
            y,
            dst,
            m,
            in_f,
            out_f,
            rec,
            memo_prev,
            softcap,
        }
    }
}

pub(super) use coopmat_gemm::{cm8_gemm_ok, coopmat_gemm_fused};
pub(super) use f32_prefill::mrow_tier_of;
pub use float::sc_softmax_linear_plan;
pub(super) use float::{
    f16_fused_add_native_ok, f16_native_gemv_choice, f32_small_mrow_ok, float_linear,
};
pub(super) use float_cm8::float_cm8_ok;
pub(super) use kq_fma::{KqFmaFill, fma_wide_plan};
pub(super) use mrow::{
    MrowArm, moe_verify_keep_float, mrow_arm, untiled_int8_chunk, untiled_int8_two_code,
};
#[cfg(test)]
pub(super) use nc_gemm::lo_form;
pub(super) use nc_gemm::{dp4a_kq_ok, mmq_wide_ok, nc_prefill_gemm};
pub(super) use nc_tier::{NcGemm, NcTier, gemm_route_caps, nc_gemm_choice};
pub(super) use q8::{
    Q8_LO_TAGS_VERIFY, Q8_TAGS_DECODE, Q8_TAGS_MMQ, Q8_TAGS_VERIFY, Q8Act, alloc_q8_lo_pooled,
    alloc_q8_pooled, quant_q8_pooled,
};
pub(super) use quantized::{
    Q8Consumer, QuantWeight, decode_linear_uses_q8_memo, decode_linear_uses_q8_memo_for,
    linear_q8_consumer_for, next_linear_q8_consumer, next_linear_q8_consumer_at, quant_linear,
};
pub(super) use recurrent::{
    DeltaNetRoute, KdaRoute, deltanet_q8_kernel_ok, deltanet_route, kda_route,
};
pub(in crate::adapter) use tiled::with_padded_dst;

#[cfg(test)]
pub(super) use f32_prefill::{kq_f32_prefill, moe_prefill_runs_int8, prefill_is_f32_only};
#[cfg(test)]
pub(super) use float::{F16NativeGemv, f16_native_gemv_sg_ok};
#[cfg(test)]
pub(super) use kq_fma::{kq_fma_plan, kq_fma_split_plan};
