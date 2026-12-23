//! MoE math: the activation representation of its GEMMs, the router's selection ([`routing`])
//! and the expert GEMM ([`gemm`]).

mod gemm;
mod routing;

use crate::quant::{Q8x32, Q8};
pub(crate) use gemm::{
    expert_gemm_range, gemm_tasks, stage_blocking, with_block_scratch, ExpertBlocking, ExpertRoute,
};
use infr_core::decode_spec::block_layout;
use infr_core::tensor::DType;
pub(crate) use routing::{router_logits, router_probs, selection_scores, top_experts};

/// Activation batch for [`expert_gemm_range`] — the representation the weight dtype dictates
/// (see [`expert_acts_kind`]). The staged `Op::MoeFfn` pipeline builds these ONCE per stage
/// (each distinct hidden row quantized a single time, then cloned per routed pair) and every
/// o-range task borrows a bucket's slice.
pub(crate) enum ExpertActs<'a> {
    /// 256-super-block int8 (`quantize_q8`): Q4K/Q6K/Q8_0/Q5K weights with `in_f % 256 == 0`.
    Super(&'a [Q8]),
    /// 32-block int8 (`quantize_q8_32`): Q8_0/Q5_0 weights at misaligned `in_f % 32 == 0`
    /// (e.g. DiffusionGemma's down `in_f = 704`).
    Blk32(&'a [Q8x32]),
    /// Row-major f32 `[count, in_f]`: f16/bf16/f32 weights, the dequant fallback, and every bank
    /// in reference mode (`int8_ok == false`). `min_corr`: an emulated reference's correction of
    /// each row's min term (`emulation::LinearEmu::min_corrections`), added to every output.
    Raw {
        x: &'a [f32],
        min_corr: Option<&'a [f32]>,
    },
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ActsKind {
    Super,
    Blk32,
    Raw,
}

/// Which activation representation an expert bank of this `(dtype, in_f)` uses — the SAME
/// dispatch order the old `expert_matvec_batch` fast paths had, so every (weights, activations)
/// pairing lands on the identical kernel.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn expert_acts_kind(dt: DType, in_f: usize, int8_ok: bool) -> ActsKind {
    if int8_ok
        && matches!(dt, DType::Q4K | DType::Q6K | DType::Q8_0 | DType::Q5K)
        && in_f.is_multiple_of(256)
    {
        ActsKind::Super
    } else if int8_ok
        && matches!(dt, DType::Q8_0 | DType::Q5_0)
        && in_f.is_multiple_of(block_layout(dt).0)
    {
        ActsKind::Blk32
    } else {
        ActsKind::Raw
    }
}
