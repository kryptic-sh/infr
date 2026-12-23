//! The adapter's `Op::Linear` routes: the non-coopmat tier a device takes (`NcTier`), the
//! quantized and float linear lowerings built on it, the int8 activation helpers they share, and
//! the route an `Op::DeltaNet` takes.

use super::*;

mod coopmat_gemm;
mod f32_prefill;
mod float;
mod kq_fma;
mod mrow;
mod nc_gemm;
mod nc_tier;
mod q8;
mod quantized;
mod recurrent;
mod tiled;

pub(super) use float::float_linear;
pub(super) use q8::{quant_q8_pooled, Q8_TAGS_DECODE};
pub(super) use quantized::{quant_linear, QuantWeight};
pub(super) use recurrent::{deltanet_route, DeltaNetRoute};

#[cfg(test)]
pub(super) use f32_prefill::{
    kq_f32_prefill, moe_prefill_runs_int8, mrow_tier_of, prefill_is_f32_only,
};
#[cfg(test)]
pub(super) use kq_fma::{kq_fma_plan, kq_fma_split_plan, KqFmaFill};
#[cfg(test)]
pub(super) use mrow::{mrow_arm, untiled_int8_chunk, MrowArm};
#[cfg(test)]
pub(super) use nc_gemm::{dp4a_kq_ok, mmq_wide_ok};
#[cfg(test)]
pub(super) use nc_tier::{gemm_route_caps, nc_gemm_choice, NcGemm, NcTier};
